# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Cross-rank kernels (kernels.md 3.5 B-C, 3.1 A, 2.4): route + cross-rank sum a8w4_route_sum_tp[_rs], the reduction
after Down a8w4_[route_]sum_tile_tp[_rs] and the DP entry a8w4_quant_ag_tp."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import T

from .common import (
    _DROP,
    _EPOCH_BITS,
    DESTS,
    ERR_ENTRY,
    ERR_REDUCE,
    ERR_SUM,
    OWN_HOME,
    OWN_TILE,
    POISON,
    SYS,
    _abs_bits_max,
    _address,
    _ballot_any,
    _clamp240,
    _entry,
    _flag_peers,
    _fp8_byte,
    _home,
    _keep,
    _lanes_max,
    _load,
    _loop,
    _pack64,
    _pack_bytes,
    _pick,
    _report_timeout,
    _route_row,
    _row_scale,
    _rsrc,
    _s_load,
    _spin,
    _store,
    _sum_bf16,
    _uniform,
    _uniform_if,
    _wave0_wait,
    _when,
    tp_name,
)

SENTINEL = -1  # 0xFFFFFFFF: two sentinel half-words
_UNIT_BYTES = 64 * 16


def inbox_words(UNITS, WORLD):
    return 2 * WORLD * UNITS * (_UNIT_BYTES // 4)


def landing_words(UNITS):
    return 2 * UNITS * (_UNIT_BYTES // 4)


def route_sum_name(DEST):
    return tp_name("a8w4_route_sum_tp", DEST)


def _missing(words):
    ones = fx.Uint32(0xFFFFFFFF)
    hit = None
    for w in words:
        h = ((w | fx.Uint32(0xFFFF0000)) == ones) | ((w | fx.Uint32(0xFFFF)) == ones)
        hit = h if hit is None else hit | h
    return hit


def _canonical(words):
    out = []
    for w in words:
        w = ((w | fx.Uint32(0xFFFF0000)) == fx.Uint32(0xFFFFFFFF)).select(
            w ^ fx.Uint32(0x8000), w
        )
        w = ((w | fx.Uint32(0xFFFF)) == fx.Uint32(0xFFFFFFFF)).select(
            w ^ fx.Uint32(0x80000000), w
        )
        out.append(w)
    return out


@functools.cache
def compile_sum_tp(*, WORLD, H, TOPK, UNITS, DEST):
    """Launcher (loc, src, out, tab, parity, err, M, rank, limit, nwg, stream): out = the sum over WORLD (2 or 4)
    ranks of their BF16 route sums sum_k src[loc[t, k]] (loc int32 [M, TOPK], < 0: no route), rounded once.
    H % 512 == 0; out BF16 [M, H] ("dp": this rank's [M / WORLD, H]); tab int64 [2, WORLD] (as int32) inbox / landing
    addresses; parity int32 [UNITS] (zeroed once); err int32 [1]; limit in LIMIT_TICKS; nwg = ceil(M * H / 2048).
    Each rank owns a unit per call (ar: M * H >= 512 * WORLD); M * H <= 512 * UNITS."""
    assert WORLD in (2, 4), WORLD
    assert H % 512 == 0, H
    assert 0 < TOPK <= 64, TOPK
    assert DEST in DESTS, DEST
    CB = H // 512
    ROW = 2 * H
    INBOX = inbox_words(UNITS, WORLD) * 4
    LANDING = landing_words(UNITS) * 4
    TABLES = 2 if DEST == "ar" else 1
    ONES = [fx.Uint32(0xFFFFFFFF)] * 4

    def body(p_loc, p_src, p_out, p_tab, p_parity, p_err, M, rank, limit):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        u = _uniform(fx.Int32(gpu.block_id("x")) * 4 + (tid >> 6))

        def unit():
            t = u // CB
            col2 = (u - t * CB) * 1024 + lane * 16
            pack = u * _UNIT_BYTES + lane * 16
            state = [_s_load(p_parity, u), _s_load(p_err, 0)]
            for q in range(0, 2 * WORLD * TABLES, 4):
                row = _s_load(p_tab, q, count=4)
                state += [fx.Int32(row[i]) for i in range(4)]
            src_base = _address(p_src)
            mine = fx.Int32(
                _load(
                    _rsrc(_address(p_loc), M * (TOPK * 4)),
                    (lane < TOPK).select(t * (TOPK * 4) + lane * 4, fx.Int32(_DROP)),
                    0,
                    1,
                )[0]
            )
            rows = []
            for k in range(TOPK):
                loc = fx.Int32(
                    rocdl.readlane(
                        fx.Int32.ir_type, mine.ir_value(), fx.Int32(k).ir_value()
                    )
                )
                rows.append(_route_row(src_base, loc, None, col2, ROW))
            _keep(state)
            partial = _sum_bf16(rows)
            # Sentinel-free (0xFFFF -> 0x7FFF) as sent and as every rank adds it: no pack looks missing, sums match.
            sent = _canonical(partial)
            buf, err = state[0], state[1]
            bases = [
                _pack64(fx.Uint32(state[2 + 2 * i]), fx.Uint32(state[3 + 2 * i]))
                for i in range(WORLD * TABLES)
            ]
            own_inbox = _rsrc(_pick(bases[:WORLD], rank), INBOX)
            wait_limit = (err != fx.Int32(0)).select(fx.Int32(0), limit)

            def slot(s):
                return (buf * WORLD + s) * (UNITS * _UNIT_BYTES) + pack

            def receive():
                def poll():
                    words, miss = [], None
                    for s in range(WORLD):
                        got = _load(
                            own_inbox,
                            (rank != s).select(slot(s), fx.Int32(_DROP)),
                            0,
                            4,
                            aux=SYS,
                        )
                        words += got
                        m = _missing(got)
                        miss = m if miss is None else miss | m
                    return _ballot_any(miss), words

                late, words = _spin(poll, wait_limit, carry=4 * WORLD, cast=fx.Uint32)
                for s in range(WORLD):
                    _store(
                        own_inbox,
                        ONES,
                        (rank != s).select(slot(s), fx.Int32(_DROP)),
                        SYS,
                    )
                _report_timeout(late & (lane == 0), p_err, ERR_SUM)
                return [
                    [(rank == s).select(w, g) for w, g in zip(sent, words[4 * s :])]
                    for s in range(WORLD)
                ]

            if DEST == "ar":
                owner = u & (WORLD - 1)
                landing = [_rsrc(b, LANDING) for b in bases[WORLD:]]
                own_landing = _rsrc(_pick(bases[WORLD:], rank), LANDING)
                at = buf * (UNITS * _UNIT_BYTES) + pack
                out = _rsrc(_address(p_out), M * ROW)

                def as_owner():
                    total = _canonical(_sum_bf16(receive()))
                    _store(out, total, t * ROW + col2)
                    for p in range(WORLD):
                        _store(
                            landing[p],
                            total,
                            (rank != p).select(at, fx.Int32(_DROP)),
                            SYS,
                        )

                def as_peer():
                    _store(
                        _rsrc(_pick(bases[:WORLD], owner), INBOX), sent, slot(rank), SYS
                    )

                    def poll():
                        got = _load(own_landing, at, 0, 4, aux=SYS)
                        return _ballot_any(_missing(got)), got

                    late, got = _spin(poll, wait_limit, carry=4, cast=fx.Uint32)
                    _store(own_landing, ONES, at, SYS)
                    _store(out, got, t * ROW + col2)
                    _report_timeout(late & (lane == 0), p_err, ERR_SUM)

                _when(owner == rank, as_owner)
                _when(owner != rank, as_peer)
            else:
                owner = _home(t, M, WORLD)
                local = M >> (WORLD.bit_length() - 1)

                def as_owner():
                    total = _sum_bf16(receive())
                    _store(
                        _rsrc(_address(p_out), local * ROW),
                        total,
                        (t - rank * local) * ROW + col2,
                    )

                def as_peer():
                    _store(
                        _rsrc(_pick(bases[:WORLD], owner), INBOX), sent, slot(rank), SYS
                    )

                _when(owner == rank, as_owner)
                _when(owner != rank, as_peer)
            _store(
                _rsrc(_address(p_parity), UNITS * 4),
                [buf ^ fx.Int32(1)],
                (lane == 0).select(u * 4, fx.Int32(_DROP)),
            )

        _when(u < M * CB, unit)

    @flyc.kernel(name=route_sum_name(DEST), known_block_size=[256, 1, 1])
    def a8w4_sum_tp(
        p_loc: fx.Pointer,
        p_src: fx.Pointer,
        p_out: fx.Pointer,
        p_tab: fx.Pointer,
        p_parity: fx.Pointer,
        p_err: fx.Pointer,
        M: fx.Int32,
        rank: fx.Int32,
        limit: fx.Int32,
    ):
        body(p_loc, p_src, p_out, p_tab, p_parity, p_err, M, rank, limit)

    @flyc.jit
    def launch(
        p_loc: fx.Pointer,
        p_src: fx.Pointer,
        p_out: fx.Pointer,
        p_tab: fx.Pointer,
        p_parity: fx.Pointer,
        p_err: fx.Pointer,
        M: fx.Int32,
        rank: fx.Int32,
        limit: fx.Int32,
        nwg: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        a8w4_sum_tp(p_loc, p_src, p_out, p_tab, p_parity, p_err, M, rank, limit).launch(
            grid=(nwg, 1, 1), block=(256, 1, 1), stream=stream
        )

    return launch


def reduce_name(TOPK, DEST):
    return tp_name("a8w4_route_sum_tile_tp" if TOPK else "a8w4_sum_tile_tp", DEST)


@functools.cache
def compile_tp_reduce(*, WORLD, H, TOPK, TT, OWNER=OWN_TILE):
    """Launcher (loc, src, out, tab, epoch, err, M, rank, slots, limit, nwg, stream): out = the sum over WORLD (2 or 4)
    ranks of their BF16 partials, rounded once, bitwise equal on every rank. TOPK > 0: partial = sum_k src[loc[t, k]]
    (BF16 routes by sorted row, loc int32 [M, TOPK], < 0: none); TOPK == 0: partial = src BF16 [M, H] (may be out).
    H % 512 == 0, TT tokens per tile (1, 2 or 4); tab int64 [3, WORLD] (as int32) landing / inbox / flags; epoch
    int32 [slots], slots >= tiles; err int32 [1]; limit in LIMIT_TICKS; nwg workgroups of 256 threads.
    OWN_HOME ("dp"): out is this rank's [M / WORLD, H]; the owners do not broadcast."""
    assert WORLD in (2, 4), WORLD
    assert H % 512 == 0, H
    assert TT in (1, 2, 4), TT
    assert 0 <= TOPK <= 64, TOPK
    assert OWNER in (OWN_TILE, OWN_HOME), OWNER
    AG = OWNER == OWN_TILE
    ROW = 2 * H  # bytes of a BF16 row
    CH = H // 512  # 512-column chunks of a row
    ITEMS = TT * CH  # (token, chunk) items of a tile
    IPW = -(-ITEMS // 4)  # items per wave

    def body(p_loc, p_src, p_out, p_tab, p_epoch, p_err, M, rank, slots, limit, nwg):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        first = fx.Int32(gpu.block_id("x"))
        if OWNER == OWN_TILE:
            tiles = (M + (TT - 1)) // TT
            rps = (tiles + (WORLD - 1)) // WORLD * TT
        else:
            home = M // WORLD
            tpr = (home + (TT - 1)) // TT
            tiles = tpr * WORLD
            rps = tpr * TT
        out_bytes = M * ROW
        inbox_bytes = rps * ((WORLD - 1) * ROW)
        flag_bytes = slots * ((WORLD + 1) * 4)
        ag0 = slots * WORLD
        tab = _rsrc(_address(p_tab), 3 * WORLD * 8)
        landing = [_rsrc(_entry(tab, WORLD, 0, p), out_bytes) for p in range(WORLD)]
        inbox_addr = [_entry(tab, WORLD, 1, p) for p in range(WORLD)]
        flags = [_rsrc(_entry(tab, WORLD, 2, p), flag_bytes) for p in range(WORLD)]
        own_landing = _rsrc(_entry(tab, WORLD, 0, rank), out_bytes)
        own_inbox = _rsrc(_entry(tab, WORLD, 1, rank), inbox_bytes)
        own_flags = _rsrc(_entry(tab, WORLD, 2, rank), flag_bytes)
        out_rsrc = _rsrc(_address(p_out), out_bytes if AG else home * ROW)
        ep_rsrc = _rsrc(_address(p_epoch), slots * 4)
        err_rsrc = _rsrc(_address(p_err), 4)
        src_base = _address(p_src)
        if TOPK > 0:
            loc_rsrc = _rsrc(_address(p_loc), M * (TOPK * 4))
        else:
            src_rsrc = _rsrc(src_base, out_bytes)

        def place(tile):
            owner = _uniform(tile % WORLD)
            t0 = owner * home + (tile // WORLD) * TT
            return owner, t0, owner * home + home

        def item(t0, j, end):
            idx = wave + 4 * j
            token = t0 + idx // CH
            col = (idx % CH) * 512 + lane * 8
            ok = token < end
            if 4 * j + 3 >= ITEMS:
                ok = ok & (idx < ITEMS)
            return token, col * 2, ok

        def wait(poll):
            return _wave0_wait(poll, limit, err_rsrc, p_err, lane, wave, ERR_REDUCE)

        def epoch_of(tile):
            return fx.Int32(_uniform(_load(ep_rsrc, tile * 4, 0, 1)[0])) + 1

        def tile_body(tile):
            if OWNER == OWN_TILE:
                t0 = tile * TT
                owner = _uniform(tile % WORLD)
                end = M
                base = (tile // WORLD) * TT - t0
            else:
                owner, t0, end = place(tile)
                base = (tile // WORLD) * TT - t0
            epoch = epoch_of(tile)

            items = []
            for j in range(IPW):
                token, col2, ok = item(t0, j, end)
                if TOPK > 0:
                    mine = fx.Int32(
                        _load(
                            loc_rsrc,
                            (ok & (lane < TOPK)).select(
                                token * (TOPK * 4) + lane * 4, fx.Int32(_DROP)
                            ),
                            0,
                            1,
                        )[0]
                    )
                    rows = []
                    for k in range(TOPK):
                        loc = fx.Int32(
                            rocdl.readlane(
                                fx.Int32.ir_type,
                                mine.ir_value(),
                                fx.Int32(k).ir_value(),
                            )
                        )
                        rows.append(_route_row(src_base, loc, ok, col2, ROW))
                    partial = _sum_bf16(rows)
                else:
                    partial = _load(
                        src_rsrc, ok.select(token * ROW + col2, fx.Int32(_DROP)), 0, 4
                    )
                items.append((partial, token, col2, ok))
                rocdl.sched_barrier(0)

            def owner_part():
                peer = (lane < WORLD) & (lane != rank)

                def pending():
                    seen = fx.Int32(
                        _load(
                            own_flags,
                            peer.select((tile * WORLD + lane) * 4, fx.Int32(_DROP)),
                            0,
                            1,
                            aux=SYS,
                        )[0]
                    )
                    return _ballot_any(peer & (seen != epoch))

                # Only wave 0 knows whether the wait gave up: then thread 0 poisons the AG flags.
                poison = (wait(pending) != 0).select(fx.Int32(POISON), fx.Int32(0))
                for partial, token, col2, ok in items:
                    parts = []
                    for s in range(WORLD):
                        region = (s + (WORLD - 1) - rank) & (WORLD - 1)
                        row = region * rps + base + token
                        got = _load(
                            own_inbox,
                            (ok & (rank != s)).select(
                                row * ROW + col2, fx.Int32(_DROP)
                            ),
                            0,
                            4,
                            aux=SYS,
                        )
                        parts.append(
                            [(rank == s).select(w, g) for w, g in zip(partial, got)]
                        )
                    total = _sum_bf16(parts)
                    row_out = token if AG else token - owner * home
                    _store(
                        out_rsrc,
                        total,
                        ok.select(row_out * ROW + col2, fx.Int32(_DROP)),
                    )
                    if AG:
                        for p in range(WORLD):
                            _store(
                                landing[p],
                                total,
                                (ok & (rank != p)).select(
                                    token * ROW + col2, fx.Int32(_DROP)
                                ),
                                SYS,
                            )
                    rocdl.sched_barrier(0)
                rocdl.s_waitcnt(vmcnt=0)
                gpu.barrier()
                ag = (epoch & _EPOCH_BITS) | poison
                _flag_peers(
                    flags,
                    [ag],
                    lambda p: ((tid == 0) & (rank != p)).select(
                        (ag0 + tile) * 4, fx.Int32(_DROP)
                    ),
                )
                _store(ep_rsrc, [epoch], (tid == 0).select(tile * 4, fx.Int32(_DROP)))

            def peer_part():
                address = inbox_addr[0]
                for p in range(1, WORLD):
                    address = (owner == p).select(inbox_addr[p], address)
                owner_inbox = _rsrc(address, inbox_bytes)
                region = (rank + (WORLD - 1) - owner) & (WORLD - 1)
                for partial, token, col2, ok in items:
                    row = region * rps + base + token
                    _store(
                        owner_inbox,
                        partial,
                        ok.select(row * ROW + col2, fx.Int32(_DROP)),
                        SYS,
                    )
                rocdl.s_waitcnt(vmcnt=0)
                gpu.barrier()
                _flag_peers(
                    flags,
                    [epoch],
                    lambda p: ((tid == 0) & (owner == p)).select(
                        (tile * WORLD + rank) * 4, fx.Int32(_DROP)
                    ),
                )

            _when(owner == rank, owner_part)
            _when(owner != rank, peer_part)

        def copy_body(tile):
            if OWNER == OWN_HOME:
                owner, home_t0, home_end = place(tile)

            def copy():
                if OWNER == OWN_TILE:
                    t0, end = tile * TT, M
                else:
                    t0, end = home_t0, home_end
                epoch = epoch_of(tile)
                want = epoch & _EPOCH_BITS

                def pending():
                    seen = fx.Int32(
                        _load(own_flags, (ag0 + tile) * 4, 0, 1, aux=SYS)[0]
                    )
                    _report_timeout(
                        (lane == 0) & (seen == (want | POISON)), p_err, ERR_REDUCE
                    )
                    return _ballot_any((seen & _EPOCH_BITS) != want)

                wait(pending)
                rows = []
                for j in range(IPW if AG else 0):
                    token, col2, ok = item(t0, j, end)
                    offset = ok.select(token * ROW + col2, fx.Int32(_DROP))
                    rows.append((_load(own_landing, offset, 0, 4, aux=SYS), offset))
                for words, offset in rows:
                    _store(out_rsrc, words, offset)
                _store(ep_rsrc, [epoch], (tid == 0).select(tile * 4, fx.Int32(_DROP)))

            if OWNER == OWN_TILE:
                owner = _uniform(tile % WORLD)
            _when(owner != rank, copy)

        _loop(first, tiles, nwg, tile_body)
        _loop(first, tiles, nwg, copy_body)

    @flyc.kernel(
        name=reduce_name(TOPK, "dp" if OWNER == OWN_HOME else "ar"),
        known_block_size=[256, 1, 1],
    )
    def kernel(
        p_loc: fx.Pointer,
        p_src: fx.Pointer,
        p_out: fx.Pointer,
        p_tab: fx.Pointer,
        p_epoch: fx.Pointer,
        p_err: fx.Pointer,
        M: fx.Int32,
        rank: fx.Int32,
        slots: fx.Int32,
        limit: fx.Int32,
        nwg: fx.Int32,
    ):
        body(p_loc, p_src, p_out, p_tab, p_epoch, p_err, M, rank, slots, limit, nwg)

    @flyc.jit
    def launch(
        p_loc: fx.Pointer,
        p_src: fx.Pointer,
        p_out: fx.Pointer,
        p_tab: fx.Pointer,
        p_epoch: fx.Pointer,
        p_err: fx.Pointer,
        M: fx.Int32,
        rank: fx.Int32,
        slots: fx.Int32,
        limit: fx.Int32,
        nwg: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        kernel(
            p_loc, p_src, p_out, p_tab, p_epoch, p_err, M, rank, slots, limit, nwg
        ).launch(grid=(nwg, 1, 1), block=(256, 1, 1), stream=stream)

    return launch


AG_NAME = tp_name("a8w4_quant_ag_tp", "ar")
AG_NWG_MAX = 256
AG_META = 128  # inbox row: the FP8 row, then the scale, ids and weights (a word each)
AG_WIDTH_MAX = (AG_META // 4 - 1) // 2


def ag_inbox_bytes(H, rows):
    return rows * (H + AG_META)


def ag_flag_words(WORLD):
    return AG_NWG_MAX * WORLD


def ag_grid(m):
    return min(AG_NWG_MAX, -(-m // 4))


# From this row scale up the one-correction quotient is exact (checked exhaustively); below it IEEE divisions.
AG_SCALE_MIN = 2.0**-60


def _ag_scale_odd(scale):
    return _ballot_any(
        (scale < AG_SCALE_MIN) | (scale > 3.0e38) | (scale != scale)  # noqa: PLR0124
    )


# Bitwise compile_stream_prep's quantization (correctly rounded quotient, clamp +-240, RNE, -0 -> +0): DP equals AR.
def _ag_fp8_words(values, scale, recip, odd):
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
    WORLD * m * (H + AG_META) < 2**31; tab int64 [2, WORLD] (as int32) inbox / flags, epoch int32 [AG_NWG_MAX],
    nwg = ag_grid(m). Reusing the inbox in the next call relies on this call's reduce-scatter exit hearing from
    every peer (m >= 1)."""
    assert WORLD in (2, 4), WORLD
    assert H % 1024 == 0, H
    assert 1 <= WIDTH <= AG_WIDTH_MAX, WIDTH
    REC = H + AG_META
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
        flag_bytes = ag_flag_words(WORLD) * 4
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
        ep_rsrc = _rsrc(_address(p_epoch), AG_NWG_MAX * 4)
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
            odd = _ag_scale_odd(scale)
            for (col, live), chunk in zip(cols, values):
                words = _ag_fp8_words(chunk, scale, recip, odd)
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
                pending, limit, err_rsrc, p_err, lane, wave, ERR_ENTRY, gave_up=False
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

    @flyc.kernel(name=AG_NAME, known_block_size=[256, 1, 1])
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
