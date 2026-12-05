# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DP entry kernel a8w4_quant_ag_tp: per-row FP8 quantization of this rank's rows fused with their all-gather.
Design: kernels.md, 3.1 A (DP entry) and 2.4 (cross-rank sync)."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import T

from .common_tp import (
    _DROP,
    _EPOCH_BITS,
    ERR_ENTRY,
    SYS,
    _abs_bits_max,
    _address,
    _ballot_any,
    _clamp240,
    _entry,
    _flag_peers,
    _fp8_byte,
    _lanes_max,
    _load,
    _loop,
    _pack_bytes,
    _row_scale,
    _rsrc,
    _store,
    _uniform,
    _uniform_if,
    _wave0_wait,
    tp_name,
)

ERR_TIMEOUT = ERR_ENTRY
NAME = tp_name("a8w4_quant_ag_tp", "ar")
NWG_MAX = 256
META = 128  # inbox row: the FP8 row, then the scale, ids and weights (a word each)
WIDTH_MAX = (META // 4 - 1) // 2


def inbox_bytes(H, rows):
    return rows * (H + META)


def flag_words(WORLD):
    return NWG_MAX * WORLD


def grid(m):
    return min(NWG_MAX, -(-m // 4))


# From this row scale up the one-correction quotient is exact (checked exhaustively); below it IEEE divisions.
SCALE_MIN = 2.0**-60


def _scale_odd(scale):
    return _ballot_any(
        (scale < SCALE_MIN) | (scale > 3.0e38) | (scale != scale)  # noqa: PLR0124
    )


# Bitwise compile_stream_prep's quantization (correctly rounded quotient, clamp +-240, RNE, -0 -> +0): DP equals AR.
def _fp8_words(values, scale, recip, odd):
    fast = []
    for i in range(0, len(values), 4):
        q = []
        for v in values[i : i + 4]:
            q0 = v * recip
            residual = fx.Float32(fx.fma(-q0, scale, v))
            q.append(_clamp240(fx.Float32(fx.fma(residual, recip, q0))))
        low = fx.Int32(rocdl.cvt_pk_fp8_f32(T.i32, q[0], q[1], fx.Int32(0), False))
        word = fx.Uint32(rocdl.cvt_pk_fp8_f32(T.i32, q[2], q[3], low, True))
        mag = word & fx.Uint32(0x7F7F7F7F)
        # -0 -> +0: a byte keeps its sign bit only when its magnitude is not zero.
        keep = (mag + fx.Uint32(0x7F7F7F7F)) & fx.Uint32(0x80808080)
        fast.append(mag | (word & keep))
    return _uniform_if(
        odd,
        lambda: [
            _pack_bytes([_fp8_byte(v / scale) for v in values[i : i + 4]])
            for i in range(0, len(values), 4)
        ],
        fast,
    )


@functools.cache
def compile_quant_ag_tp(*, WORLD, H, WIDTH):
    """Launcher (x, ids, tw, xq, xs, ido, two, tab, epoch, err, m, rank, limit, nwg, stream): all ranks' m rows of
    x BF16 [m, H], ids int32 / tw f32 [m, WIDTH] -> xq FP8 [WORLD * m, H] (the bytes of compile_stream_prep), xs f32
    [WORLD * m], ido / two [WORLD * m, WIDTH], rank r's rows at r * m. WORLD 2 or 4, H % 1024 == 0,
    WORLD * m * (H + META) < 2**31; tab int64 [2, WORLD] (as int32) inbox / flags, epoch int32 [NWG_MAX],
    nwg = grid(m). Reusing the inbox in the next call relies on this call's reduce-scatter exit hearing from every
    peer (m >= 1)."""
    assert WORLD in (2, 4), WORLD
    assert H % 1024 == 0, H
    assert 1 <= WIDTH <= WIDTH_MAX, WIDTH
    REC = H + META
    CHUNKS = H // 1024
    MW = 1 + 2 * WIDTH

    def body(
        p_x,
        p_ids,
        p_tw,
        p_xq,
        p_xs,
        p_ido,
        p_two,
        p_tab,
        p_epoch,
        p_err,
        m,
        rank,
        limit,
        nwg,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        w = fx.Int32(gpu.block_id("x"))
        M = m * WORLD
        quads = (m + 3) // 4
        tab = _rsrc(_address(p_tab), 2 * WORLD * 8)
        rec_bytes = M * REC
        flag_bytes = flag_words(WORLD) * 4
        peers = [(rank + k) & (WORLD - 1) for k in range(1, WORLD)]
        peer_inbox = [_rsrc(_entry(tab, WORLD, 0, p), rec_bytes) for p in peers]
        peer_flags = [_rsrc(_entry(tab, WORLD, 1, p), flag_bytes) for p in peers]
        own_inbox = _rsrc(_entry(tab, WORLD, 0, rank), rec_bytes)
        own_flags = _rsrc(_entry(tab, WORLD, 1, rank), flag_bytes)
        x_rsrc = _rsrc(_address(p_x), m * (2 * H))
        ids_rsrc = _rsrc(_address(p_ids), m * (WIDTH * 4))
        tw_rsrc = _rsrc(_address(p_tw), m * (WIDTH * 4))
        xq_rsrc = _rsrc(_address(p_xq), M * H)
        xs_rsrc = _rsrc(_address(p_xs), M * 4)
        ido_rsrc = _rsrc(_address(p_ido), M * (WIDTH * 4))
        two_rsrc = _rsrc(_address(p_two), M * (WIDTH * 4))
        ep_rsrc = _rsrc(_address(p_epoch), NWG_MAX * 4)
        err_rsrc = _rsrc(_address(p_err), 4)
        epoch = fx.Int32(_uniform(_load(ep_rsrc, w * 4, 0, 1)[0])) + 1
        want = epoch & _EPOCH_BITS

        def columns(ok):
            cols = []
            for c in range(CHUNKS):
                cols.append((c * 1024 + lane * 16, ok))
            return cols

        def store_meta(g, ok, word):
            _store(xs_rsrc, [word], (ok & (lane == 0)).select(g * 4, fx.Int32(_DROP)))
            _store(
                ido_rsrc,
                [word],
                (ok & (lane >= 1) & (lane <= WIDTH)).select(
                    (g * WIDTH + lane - 1) * 4, fx.Int32(_DROP)
                ),
            )
            _store(
                two_rsrc,
                [word],
                (ok & (lane > WIDTH) & (lane < MW)).select(
                    (g * WIDTH + lane - (1 + WIDTH)) * 4, fx.Int32(_DROP)
                ),
            )

        def push(q):
            r = q * 4 + wave
            ok = r < m
            g = rank * m + r
            cols = columns(ok)
            raw = []
            for col, live in cols:
                at = r * (2 * H) + col * 2
                raw.append(
                    _load(x_rsrc, live.select(at, fx.Int32(_DROP)), 0, 4)
                    + _load(x_rsrc, live.select(at + 16, fx.Int32(_DROP)), 0, 4)
                )
            id_word = _load(
                ids_rsrc,
                (ok & (lane >= 1) & (lane <= WIDTH)).select(
                    (r * WIDTH + lane - 1) * 4, fx.Int32(_DROP)
                ),
                0,
                1,
            )[0]
            tw_word = _load(
                tw_rsrc,
                (ok & (lane > WIDTH) & (lane < MW)).select(
                    (r * WIDTH + lane - (1 + WIDTH)) * 4, fx.Int32(_DROP)
                ),
                0,
                1,
            )[0]
            values = []
            for words in raw:
                chunk = []
                for word in words:
                    chunk.append((word << 16).bitcast(fx.Float32))
                    chunk.append((word & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32))
                values.append(chunk)
            peak = _lanes_max(
                _abs_bits_max([v for chunk in values for v in chunk]),
                (32, 16, 8, 4, 2, 1),
            )
            scale = _row_scale(peak.bitcast(fx.Float32))
            recip = fx.Float32(1.0) / scale
            odd = _scale_odd(scale)
            for (col, live), chunk in zip(cols, values):
                words = _fp8_words(chunk, scale, recip, odd)
                _store(xq_rsrc, words, live.select(g * H + col, fx.Int32(_DROP)))
                for inbox in peer_inbox:
                    _store(
                        inbox, words, live.select(g * REC + col, fx.Int32(_DROP)), SYS
                    )
            meta = (lane == 0).select(
                scale.bitcast(fx.Uint32), (lane <= WIDTH).select(id_word, tw_word)
            )
            store_meta(g, ok, meta)
            for inbox in peer_inbox:
                _store(
                    inbox,
                    [meta],
                    (ok & (lane < MW)).select(g * REC + H + lane * 4, fx.Int32(_DROP)),
                    SYS,
                )

        def wait():
            peer = (lane < WORLD) & (lane != rank)

            def pending():
                seen = fx.Int32(
                    _load(
                        own_flags,
                        peer.select((w * WORLD + lane) * 4, fx.Int32(_DROP)),
                        0,
                        1,
                        aux=SYS,
                    )[0]
                )
                return _ballot_any(peer & (seen != want))

            _wave0_wait(
                pending, limit, err_rsrc, p_err, lane, wave, ERR_TIMEOUT, gave_up=False
            )

        def copy(q):
            r = q * 4 + wave
            ok = r < m
            cols = columns(ok)
            rows = []
            for s in peers:
                g = s * m + r
                got = [
                    (
                        _load(
                            own_inbox,
                            live.select(g * REC + col, fx.Int32(_DROP)),
                            0,
                            4,
                            aux=SYS,
                        ),
                        live.select(g * H + col, fx.Int32(_DROP)),
                    )
                    for col, live in cols
                ]
                meta = _load(
                    own_inbox,
                    (ok & (lane < MW)).select(g * REC + H + lane * 4, fx.Int32(_DROP)),
                    0,
                    1,
                    aux=SYS,
                )[0]
                rows.append((g, got, meta))
            for g, got, meta in rows:
                for words, at in got:
                    _store(xq_rsrc, words, at)
                store_meta(g, ok, meta)

        _loop(w, quads, nwg, push)
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        _flag_peers(
            peer_flags,
            [want],
            lambda p: (tid == 0).select((w * WORLD + rank) * 4, fx.Int32(_DROP)),
        )
        wait()
        _loop(w, quads, nwg, copy)
        _store(ep_rsrc, [epoch], (tid == 0).select(w * 4, fx.Int32(_DROP)))

    @flyc.kernel(name=NAME, known_block_size=[256, 1, 1])
    def a8w4_quant_ag_tp(
        p_x: fx.Pointer,
        p_ids: fx.Pointer,
        p_tw: fx.Pointer,
        p_xq: fx.Pointer,
        p_xs: fx.Pointer,
        p_ido: fx.Pointer,
        p_two: fx.Pointer,
        p_tab: fx.Pointer,
        p_epoch: fx.Pointer,
        p_err: fx.Pointer,
        m: fx.Int32,
        rank: fx.Int32,
        limit: fx.Int32,
        nwg: fx.Int32,
    ):
        body(
            p_x,
            p_ids,
            p_tw,
            p_xq,
            p_xs,
            p_ido,
            p_two,
            p_tab,
            p_epoch,
            p_err,
            m,
            rank,
            limit,
            nwg,
        )

    @flyc.jit
    def launch(
        p_x: fx.Pointer,
        p_ids: fx.Pointer,
        p_tw: fx.Pointer,
        p_xq: fx.Pointer,
        p_xs: fx.Pointer,
        p_ido: fx.Pointer,
        p_two: fx.Pointer,
        p_tab: fx.Pointer,
        p_epoch: fx.Pointer,
        p_err: fx.Pointer,
        m: fx.Int32,
        rank: fx.Int32,
        limit: fx.Int32,
        nwg: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        a8w4_quant_ag_tp(
            p_x,
            p_ids,
            p_tw,
            p_xq,
            p_xs,
            p_ido,
            p_two,
            p_tab,
            p_epoch,
            p_err,
            m,
            rank,
            limit,
            nwg,
        ).launch(grid=(nwg, 1, 1), block=(256, 1, 1), stream=stream)

    return launch
