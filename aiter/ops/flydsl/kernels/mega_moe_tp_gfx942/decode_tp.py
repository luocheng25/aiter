# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Decode Down kernels whose epilogue exchanges the f32 partials across ranks (a8w4_down_decode[_pq][_mixed]_tp[_rs]).
Design: kernels.md, 3.5 A (decode exchange), 3.4 A-B and 2.4."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import gpu

from ..communication_ops_utils import (
    load_i32_global_system,
    store_i32_global_system_monotonic,
)
from ..moe_gemm_2stage.gfx9_fp8 import common as fxh
from .a8w4 import decode_a8w4 as dec
from .common_tp import (
    DESTS,
    ERR_DECODE,
    _ballot_any,
    _home,
    _keep,
    _pack64,
    _pick,
    _report_timeout,
    _s_load,
    _spin,
    _when,
    tp_name,
)

ERR_TIMEOUT = ERR_DECODE
SENTINEL = -1  # 0xFFFFFFFF
MAX_M = 32


def inbox_words(N, WORLD):
    return 2 * WORLD * MAX_M * N


def down_name(DEST, PAIRED=False, MIXED=False):
    pq = "_pq" if PAIRED else ""
    return tp_name("a8w4_down_decode" + pq + ("_mixed" if MIXED else "") + "_tp", DEST)


def mixed_name(DEST):
    return tp_name("a8w4_down_decode_mixed_tp", DEST)


def _exchange_state(blk, WORLD, p_tab, p_parity, p_err):
    words = [_s_load(p_parity, blk), _s_load(p_err, 0)]
    for q in range(0, 2 * WORLD, 4):
        row = _s_load(p_tab, q, count=4)
        words += [fx.Int32(row[i]) for i in range(4)]
    return words


def _exchange_send(
    partial,
    lane,
    jj,
    token,
    M,
    p_tab,
    p_parity,
    p_err,
    rank,
    NB,
    BLKS,
    WORLD,
    DEST,
    OWN=False,
):
    blk = token * NB + jj
    state = _exchange_state(blk, WORLD, p_tab, p_parity, p_err)
    y = None if partial is None else partial()
    _keep(state)
    buf, err = state[0], state[1]
    bases = [
        _pack64(fx.Uint32(state[2 + 2 * s]), fx.Uint32(state[3 + 2 * s]))
        for s in range(WORLD)
    ]
    src = lane // 16
    c = lane % 16
    peer = (src < WORLD) & (src != rank)
    if DEST == "ar":
        send, recv, writes = peer, peer, lane < 16
    else:
        home = _home(token, M, WORLD)
        send = peer & (src == home)
        recv = peer & (rank == home)
        writes = (lane < 16) & (rank == home)
    if OWN:
        send = send | (src == rank)
    slot_rank = (src < WORLD).select(src, rank)

    def word(base, s):
        return base + fx.Int64((((buf * WORLD + s) * BLKS + blk) * 16 + c) * 4)

    if y is not None:
        bits = y.bitcast(fx.Int32)
        # A computed sentinel is sent as 0x7FFFFFFF (also NaN): the data is its own flag.
        bits = (bits == fx.Int32(SENTINEL)).select(fx.Int32(0x7FFFFFFF), bits)
        _when(
            send,
            lambda: store_i32_global_system_monotonic(
                word(_pick(bases, slot_rank), rank), bits
            ),
        )
    return blk, y, buf, err, bases, src, c, recv, writes, slot_rank, word


def _exchange_recv(
    sent, lane, jj, token, p_out, p_parity, p_err, rank, limit, N, WORLD, OWN=False
):
    blk, y, buf, err, bases, src, c, recv, writes, slot_rank, word = sent
    if OWN:
        recv = recv | (src == rank)
    own = word(_pick(bases, rank), slot_rank)

    def poll():
        seen = fx.Int32(load_i32_global_system(own))
        return _ballot_any(recv & (seen == fx.Int32(SENTINEL))), [seen]

    late, (seen,) = _spin(
        poll, (err != fx.Int32(0)).select(fx.Int32(0), limit), carry=1
    )
    _when(recv, lambda: store_i32_global_system_monotonic(own, fx.Int32(SENTINEL)))

    total = None
    for s in range(WORLD):
        v = fx.Int32(gpu.shuffle_idx(seen, fx.Int32(16 * s) + c, 64)).bitcast(
            fx.Float32
        )
        if not OWN:
            v = (rank == fx.Int32(s)).select(y, v)
        total = v if total is None else total + v

    def store_out():
        out = fx.make_view(
            fxh._as_ptr(p_out, fx.BFloat16) + fx.Int64(token) * N, fx.make_layout(N, 1)
        )
        out[jj * 16 + c] = fxh._f32_to_bf16(total)

    def flip():
        fx.recast_iter(fx.Int32, fxh._as_ptr(p_parity))[blk] = buf ^ fx.Int32(1)

    _when(writes, store_out)
    _when(lane == 0, flip)
    _report_timeout(late & (lane == 0), p_err, ERR_TIMEOUT)


def _exchange(
    partial,
    lane,
    jj,
    token,
    M,
    p_out,
    p_tab,
    p_parity,
    p_err,
    rank,
    limit,
    N,
    NB,
    BLKS,
    WORLD,
    DEST,
):
    sent = _exchange_send(
        partial, lane, jj, token, M, p_tab, p_parity, p_err, rank, NB, BLKS, WORLD, DEST
    )
    _exchange_recv(sent, lane, jj, token, p_out, p_parity, p_err, rank, limit, N, WORLD)


def _exchange_pair(partial, tid, j, token, *args):
    def wave():
        sub = dec._wave_index(tid)
        lane = tid % 64
        _exchange(
            lambda: partial(sub * 16 + lane % 16), lane, 2 * j + sub, token, *args
        )

    _when(tid < 128, wave)


def _exchange_pair_deferred(partial, tid, j, token, M, *args):
    p_out, p_tab, p_parity, p_err, rank, limit, N, NB, BLKS, WORLD, DEST = args
    assert DEST == "ar", DEST
    send_args = (p_tab, p_parity, p_err, rank, NB, BLKS, WORLD, DEST)
    recv_args = (p_out, p_parity, p_err, rank, limit, N, WORLD)

    def wave():
        sub = dec._wave_index(tid)
        lane = tid % 64
        jj = 2 * j + sub

        def part():
            return partial(sub * 16 + lane % 16)

        odd = (token % 2) == fx.Int32(1)
        even = (token % 2) == fx.Int32(0)
        paired = (token + 1) < M

        def lead():
            _exchange_send(part, lane, jj, token, M, *send_args, OWN=True)

        def finish():
            mine = _exchange_send(part, lane, jj, token, M, *send_args)
            prev = _exchange_send(None, lane, jj, token - 1, M, *send_args)
            # Flips token - 1's parity only once its lead's word arrived: the lead read the same parity (same buffer).
            _exchange_recv(prev, lane, jj, token - 1, *recv_args, OWN=True)
            _exchange_recv(mine, lane, jj, token, *recv_args)

        def alone():
            _exchange(part, lane, jj, token, M, *args)

        _when(even & paired, lead)
        _when(odd, finish)
        _when(even & (token + 1 >= M), alone)

    _when(tid < 128, wave)


@functools.cache
def compile_down_decode_tp(
    *,
    N,
    K,
    TOPK,
    WAVES,
    WORLD,
    PAIRED,
    DEST="ar",
    MIXED=None,
    K_REAL=None,
):
    """Launcher (mid, mid_scale, topk_ids, topk_weight, w, w_delta, w_scale, out, M, tab, parity, err, rank, limit,
    stream): the decode Down of M <= MAX_M tokens whose epilogue sums the f32 partials over WORLD (2 or 4) ranks into
    out BF16 [M, N] ("dp": only a token's home rank writes its row). Single-slot: quantizes its f32 mid rows itself,
    one wave per routing column (WAVES == TOPK; mid_scale unread); PAIRED: slot pairs of row_quant_decode's mid and
    mid_scale; MIXED = (E, KP), PAIRED only: the shared expert in the last column and wave (shared_w, shared_scale
    after w_scale). K_REAL: real K of a zero-padded K; parity int32 [MAX_M * N / 16]."""
    assert WORLD in (2, 4), WORLD  # lanes 16 s + c of one wave cover the ranks
    assert DEST in DESTS, DEST
    assert (
        N % (16 if PAIRED else 32) == 0 and K % 64 == 0
    ), f"unsupported Down decode shape N={N} K={K}"
    assert MIXED is None or PAIRED
    mixed = MIXED is not None
    NB = N // 16
    tail = (N, NB, MAX_M * NB, WORLD, DEST)
    if PAIRED:
        if mixed:
            assert dec.down_decode_pq_mixed_fits(
                K, TOPK, WAVES
            ), f"unsupported mixed slot-pair Down shape K={K} TOPK={TOPK} WAVES={WAVES}"
        else:
            assert K // 16 <= 64 * WAVES
        PREFETCH = dec.down_decode_pq_prefetch(K, TOPK - mixed, WAVES - mixed)
        Storage = dec.down_decode_pq_storage(K, TOPK, WAVES, mixed)
        grid_x = NB
    else:
        assert WAVES == TOPK and dec.down_decode_mixed_fits(
            K, TOPK
        ), f"unsupported Down decode shape K={K} TOPK={TOPK} WAVES={WAVES}"
        PREFETCH = dec.down_decode_mixed_prefetch(K, False)
        Storage = dec.down_decode_mixed_storage(K, TOPK, False)
        grid_x = N // 32

    def body(
        p_mid,
        p_mid_scale,
        p_ids,
        p_topk_weight,
        p_weight,
        p_w_delta,
        p_w_scale,
        p_out,
        M,
        state,
        shared=(),
    ):
        if PAIRED:
            tid, j, token, part_base = dec.down_decode_pq_partials(
                N,
                K,
                TOPK,
                WAVES,
                PREFETCH,
                Storage,
                p_mid,
                p_mid_scale,
                p_ids,
                p_topk_weight,
                p_weight,
                p_w_delta,
                p_w_scale,
                *((MIXED, *shared) if mixed else ()),
                **({} if K_REAL is None else {"K_REAL": K_REAL}),
            )
            gpu.barrier()
            if mixed:
                total = lambda: dec.down_decode_pq_mixed_sum(WAVES, part_base, tid % 16)
            else:
                total = lambda: dec.down_decode_pq_sum(WAVES, part_base, tid % 16)
            _when(
                tid < 64,
                lambda: _exchange(
                    total,
                    tid,
                    j,
                    token,
                    M,
                    p_out,
                    *state,
                    *tail,
                ),
            )
        else:
            tid, j, token, part_base = dec.down_decode_mixed_partials(
                N,
                K,
                K,
                TOPK,
                0,
                False,
                PREFETCH,
                Storage,
                p_mid,
                p_ids,
                p_topk_weight,
                p_weight,
                p_w_delta,
                p_w_scale,
                p_weight,
                p_w_scale,
                K_REAL,
            )
            gpu.barrier()
            _exchange_pair(
                lambda c: dec.down_decode_mixed_sum(TOPK, part_base, c),
                tid,
                j,
                token,
                M,
                p_out,
                *state,
                *tail,
            )

    SP = fx.Pointer if mixed else fx.Constexpr

    @flyc.kernel(name=down_name(DEST, PAIRED, mixed))
    def a8w4_down_decode_tp(
        p_mid: fx.Pointer,
        p_mid_scale: fx.Pointer,
        p_ids: fx.Pointer,
        p_topk_weight: fx.Pointer,
        p_weight: fx.Pointer,
        p_w_delta: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_out: fx.Pointer,
        M: fx.Int32,
        p_tab: fx.Pointer,
        p_parity: fx.Pointer,
        p_err: fx.Pointer,
        rank: fx.Int32,
        limit: fx.Int32,
        p_shared: SP = None,
        p_shared_scale: SP = None,
    ):
        body(
            p_mid,
            p_mid_scale,
            p_ids,
            p_topk_weight,
            p_weight,
            p_w_delta,
            p_w_scale,
            p_out,
            M,
            (p_tab, p_parity, p_err, rank, limit),
            (p_shared, p_shared_scale),
        )

    if mixed:

        @flyc.jit
        def launch_mixed(
            p_mid: fx.Pointer,
            p_mid_scale: fx.Pointer,
            p_ids: fx.Pointer,
            p_topk_weight: fx.Pointer,
            p_weight: fx.Pointer,
            p_w_delta: fx.Pointer,
            p_w_scale: fx.Pointer,
            p_shared: fx.Pointer,
            p_shared_scale: fx.Pointer,
            p_out: fx.Pointer,
            M: fx.Int32,
            p_tab: fx.Pointer,
            p_parity: fx.Pointer,
            p_err: fx.Pointer,
            rank: fx.Int32,
            limit: fx.Int32,
            stream: fx.Stream,
        ):
            CompilationContext.get_current()
            a8w4_down_decode_tp(
                p_mid,
                p_mid_scale,
                p_ids,
                p_topk_weight,
                p_weight,
                p_w_delta,
                p_w_scale,
                p_out,
                M,
                p_tab,
                p_parity,
                p_err,
                rank,
                limit,
                p_shared,
                p_shared_scale,
            ).launch(grid=(grid_x, M, 1), block=(64 * WAVES, 1, 1), stream=stream)

        return launch_mixed

    @flyc.jit
    def launch(
        p_mid: fx.Pointer,
        p_mid_scale: fx.Pointer,
        p_ids: fx.Pointer,
        p_topk_weight: fx.Pointer,
        p_weight: fx.Pointer,
        p_w_delta: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_out: fx.Pointer,
        M: fx.Int32,
        p_tab: fx.Pointer,
        p_parity: fx.Pointer,
        p_err: fx.Pointer,
        rank: fx.Int32,
        limit: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        a8w4_down_decode_tp(
            p_mid,
            p_mid_scale,
            p_ids,
            p_topk_weight,
            p_weight,
            p_w_delta,
            p_w_scale,
            p_out,
            M,
            p_tab,
            p_parity,
            p_err,
            rank,
            limit,
        ).launch(grid=(grid_x, M, 1), block=(64 * WAVES, 1, 1), stream=stream)

    return launch


@functools.cache
def compile_down_decode_mixed_tp(*, N, K, KP, TOPK, E, WORLD, DEST="ar", DEFER=False):
    """Launcher (mid, topk_ids, topk_weight, w, w_delta, w_scale, shared_w, shared_scale, out, M, tab, parity, err,
    rank, limit, stream): the mixed decode Down (shared FP8 expert = last TOPK column) with compile_down_decode_tp's
    exchange. DEFER ("ar"): even tokens only send; the next token receives both."""
    assert WORLD in (2, 4), WORLD
    assert DEST in DESTS, DEST
    assert not DEFER or (DEST == "ar" and TOPK >= 2), (DEST, TOPK)
    assert (
        N % 32 == 0 and KP % 64 == 0 and KP >= K and dec.down_decode_mixed_fits(K, TOPK)
    ), f"unsupported mixed Down decode shape N={N} K={K} KP={KP} TOPK={TOPK}"
    NB = N // 16
    tail = (N, NB, MAX_M * NB, WORLD, DEST)
    _, WAVES = dec._down_mixed_waves(K, TOPK, True)
    PREFETCH = dec.down_decode_mixed_prefetch(K, True)
    Storage = dec.down_decode_mixed_storage(K, TOPK, True)
    exchange = _exchange_pair_deferred if DEFER else _exchange_pair

    @flyc.kernel(name=mixed_name(DEST))
    def a8w4_down_decode_mixed_tp(
        p_mid: fx.Pointer,
        p_ids: fx.Pointer,
        p_topk_weight: fx.Pointer,
        p_weight: fx.Pointer,
        p_w_delta: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_shared: fx.Pointer,
        p_shared_scale: fx.Pointer,
        p_out: fx.Pointer,
        M: fx.Int32,
        p_tab: fx.Pointer,
        p_parity: fx.Pointer,
        p_err: fx.Pointer,
        rank: fx.Int32,
        limit: fx.Int32,
    ):
        tid, j, token, part_base = dec.down_decode_mixed_partials(
            N,
            K,
            KP,
            TOPK,
            E,
            True,
            PREFETCH,
            Storage,
            p_mid,
            p_ids,
            p_topk_weight,
            p_weight,
            p_w_delta,
            p_w_scale,
            p_shared,
            p_shared_scale,
        )
        gpu.barrier()
        exchange(
            lambda c: dec.down_decode_mixed_sum(TOPK, part_base, c),
            tid,
            j,
            token,
            M,
            p_out,
            p_tab,
            p_parity,
            p_err,
            rank,
            limit,
            *tail,
        )

    @flyc.jit
    def launch(
        p_mid: fx.Pointer,
        p_ids: fx.Pointer,
        p_topk_weight: fx.Pointer,
        p_weight: fx.Pointer,
        p_w_delta: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_shared: fx.Pointer,
        p_shared_scale: fx.Pointer,
        p_out: fx.Pointer,
        M: fx.Int32,
        p_tab: fx.Pointer,
        p_parity: fx.Pointer,
        p_err: fx.Pointer,
        rank: fx.Int32,
        limit: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        a8w4_down_decode_mixed_tp(
            p_mid,
            p_ids,
            p_topk_weight,
            p_weight,
            p_w_delta,
            p_w_scale,
            p_shared,
            p_shared_scale,
            p_out,
            M,
            p_tab,
            p_parity,
            p_err,
            rank,
            limit,
        ).launch(grid=(N // 32, M, 1), block=(64 * WAVES, 1, 1), stream=stream)

    return launch
