# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Shared FP8 expert kernels of the folded path: shared_fold_mid and the Down GEMM (4 / 8-wave tile, persistent
ping-pong). Design: ../kernels.md, 3.6 (shared expert)."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw

from aiter.ops.flydsl.kernels.moe_gemm_2stage.gfx9_fp8 import common as fxh

from . import common_a8w4 as a8w4
from .decode_a8w4 import (
    _FAST_DIV_MAX,
    _FAST_DIV_MIN,
    _LOG2E,
    _abs_max,
    _fp8_words,
    _fp8_words_fast,
    _global_ptr,
    _row_scale,
    _wave_max,
)
from .stream_a8w4 import (
    _DROP,
    _address,
    _bf16_pair,
    _f32,
    _lds_barrier,
    _lds_base,
    _lds_load4,
    _lds_store,
    _load,
    _mfma,
    _pack64,
    _rsrc,
    _uniform,
    _uniform_if,
    _zeros,
)

# DPP controls: quad_perm [1, 0, 3, 2], quad_perm [2, 3, 0, 1], row_half_mirror, row_mirror.
_ROW_DPP = (0xB1, 0x4E, 0x141, 0x140)


def mid_row_lanes(I):
    """Lanes per row of compile_shared_mid for many rows: 8 up to I 320, else 16 (few rows take 64)."""
    return 8 if I // 8 <= 40 else 16


def _row_max(value, lanes):
    if lanes == 64:
        return _wave_max(value)
    for ctrl in _ROW_DPP[: 3 if lanes == 8 else 4]:
        bits = value.bitcast(fx.Int32)
        moved = fx.rocdl.update_dpp(
            fx.Int32.ir_type, _raw(bits), _raw(bits), ctrl, 0xF, 0xF, False
        )
        value = fx.maxnumf(value, fx.Int32(moved).bitcast(fx.Float32))
    return value


def _row_fp8_words(values, amax, scale):
    inv = fx.Float32(1.0) / scale
    fast = _fp8_words_fast(values, scale, inv, 2)
    n = len(values) // 4
    fast = [fx.Uint32(fast[i]) for i in range(n)]
    off = (amax >= fx.Float32(_FAST_DIV_MAX)) | (
        (amax < fx.Float32(_FAST_DIV_MIN)) & (amax != 0.0)
    )
    redo = fx.Int64(rocdl.ballot(T.i64, _raw(off))) != fx.Int64(0)

    def ieee():
        words = _fp8_words(values, scale)
        return [fx.Uint32(words[i]) for i in range(n)]

    return _uniform_if(redo, ieee, fast)


def compile_shared_mid(*, I, KP, COLS, E, LANES, SWIGLU_LIMIT=0.0):
    """Launcher (gate_up, topk_ids, topk_weight, q, scale, loc, rows, base, stream): gate_up BF16 [rows, 2I] (gate, then
    up) -> q FP8 [rows, KP] (columns [I, KP) zero) and scale f32 [rows] of h = SiLU(g) * u, with SWIGLU_LIMIT L > 0
    g = min(g, L) and u clamped to [-L, L], quantized as quant_a8w4 and scaled by the shared weight topk_weight[t, -1];
    q = scale = 0 for a token without the shared expert (topk_ids[t, 0] < 0 or topk_ids[t, -1] != E). Column -1 of loc
    int32 [rows, COLS]: base + t where live, else -1. LANES lanes per row."""
    assert I % 8 == 0 and KP % 8 == 0 and KP >= I, f"unsupported I={I} KP={KP}"
    assert COLS >= 2
    PIECES = I // 8
    G = LANES
    assert G in (8, 16, 64), f"unsupported LANES={LANES}"
    PER_LANE = (PIECES + G - 1) // G
    PAD = (KP - I) // 8  # zero pieces of 8 bytes past the row's I columns
    PAD_PER_LANE = (PAD + G - 1) // G
    WAVES = 4
    ROWS = WAVES * (64 // G)  # rows per workgroup
    HALF = I // 2  # Uint32 words of the gate half of a row

    @flyc.kernel(name=a8w4.swiglu_kernel_name("a8w4_shared_mid", SWIGLU_LIMIT))
    def a8w4_shared_mid(
        p_in: fx.Pointer,
        p_ids: fx.Pointer,
        p_weight: fx.Pointer,
        p_q: fx.Pointer,
        p_scale: fx.Pointer,
        p_loc: fx.Pointer,
        rows: fx.Int32,
        base: fx.Int32,
    ):
        tid = gpu.thread_idx.x
        lane_r = tid % G
        row = gpu.block_idx.x * ROWS + tid // G
        if row < rows:
            ids = fx.recast_iter(fx.Int32, fxh._as_ptr(p_ids))
            tws = fx.recast_iter(fx.Float32, fxh._as_ptr(p_weight))
            live = (ids[row * COLS] >= 0) & (ids[row * COLS + (COLS - 1)] == E)
            weight = live.select(tws[row * COLS + (COLS - 1)], fx.Float32(0.0))
            src = _global_ptr(p_in, fx.Uint32, 16) + fx.Int64(row) * I
            pieces, values = [], []
            for k in range_constexpr(PER_LANE):
                piece = lane_r + G * k
                if const_expr(G * (k + 1) > PIECES):
                    piece = (piece < PIECES).select(piece, fx.Int32(PIECES - 1))
                pieces.append(piece)
                gate_words = fx.ptr_load(
                    src + piece * 4, result_type=Vec.make_type(4, fx.Uint32)
                )
                up_words = fx.ptr_load(
                    src + (HALF + piece * 4), result_type=Vec.make_type(4, fx.Uint32)
                )
                for w in range_constexpr(4):
                    gw, uw = fx.Uint32(gate_words[w]), fx.Uint32(up_words[w])
                    halves = (
                        ((gw << 16), (uw << 16)),
                        (gw & fx.Uint32(0xFFFF0000), uw & fx.Uint32(0xFFFF0000)),
                    )
                    for g_bits, u_bits in halves:
                        gate, up = a8w4.swiglu_clamp(
                            g_bits.bitcast(fx.Float32),
                            u_bits.bitcast(fx.Float32),
                            SWIGLU_LIMIT,
                        )
                        tmp = rocdl.exp2(T.f32, _raw(gate * (-_LOG2E)))
                        h = (gate * rocdl.rcp(T.f32, 1.0 + tmp)) * up
                        values.append(live.select(h, fx.Float32(0.0)))
            amax = _row_max(_abs_max(values), G)
            scale = _row_scale(amax)
            if const_expr(G == 64):
                words = _fp8_words(values, scale)
            else:
                words = _row_fp8_words(values, amax, scale)
            dst = _global_ptr(p_q, fx.Uint32, 8) + fx.Int64(row) * (KP // 4)
            for k in range_constexpr(PER_LANE):
                stored = Vec.from_elements([words[2 * k], words[2 * k + 1]], fx.Uint32)
                if const_expr(G * (k + 1) <= PIECES):
                    fx.ptr_store(stored, dst + pieces[k] * 2)
                else:
                    if lane_r + G * k < PIECES:
                        fx.ptr_store(stored, dst + pieces[k] * 2)
            for k in range_constexpr(PAD_PER_LANE):
                if lane_r + G * k < PAD:
                    fx.ptr_store(
                        Vec.from_elements([fx.Uint32(0), fx.Uint32(0)], fx.Uint32),
                        dst + (PIECES + lane_r + G * k) * 2,
                    )
            if lane_r == 0:
                scale_out = fx.make_view(
                    fxh._as_ptr(p_scale, fx.Float32) + fx.Int64(row),
                    fx.make_layout(1, 1),
                )
                scale_out[0] = scale * weight
                loc_out = fx.make_view(
                    fxh._as_ptr(p_loc, fx.Int32) + fx.Int64(row * COLS + (COLS - 1)),
                    fx.make_layout(1, 1),
                )
                loc_out[0] = live.select(base + row, fx.Int32(-1))

    @flyc.jit
    def launch(
        p_in: fx.Pointer,
        p_ids: fx.Pointer,
        p_weight: fx.Pointer,
        p_q: fx.Pointer,
        p_scale: fx.Pointer,
        p_loc: fx.Pointer,
        rows: fx.Int32,
        base: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        a8w4_shared_mid(p_in, p_ids, p_weight, p_q, p_scale, p_loc, rows, base).launch(
            grid=((rows + ROWS - 1) // ROWS, 1, 1),
            block=(64 * WAVES, 1, 1),
            stream=stream,
        )

    return launch


def _store_dwordx4(rsrc, words, voffset, aux, soffset=0):
    rocdl.raw_ptr_buffer_store(
        Vec.from_elements(list(words), fx.Uint32).bitcast(fx.Int32).ir_value(),
        rsrc,
        fx.Int32(voffset).ir_value(),
        fx.Int32(soffset).ir_value(),
        aux=ir.IntegerAttr.get(fx.Int32.ir_type, aux),
    )


def compile_shared_down(*, N, K, KP, PAIRS=4, OUT_AUX=0, WAVES=4, LDS_ACTS=False):
    """Launcher (a, a_scale, w, w_scale, out, M, stream) of the shared Down GEMM: out BF16 [M, N] = RNE((a[:, :K] @
    w[:, :K].T * a_scale) * w_scale.T), bit for bit the preshuffle GEMM's. a FP8 [M, KP] (row stride KP), a_scale
    f32 [M], w FP8 [N, KP] in shuffle_weight(layout=(16, 16)), w_scale f32 [N]; K, KP % 64 == 0, N % (32 * WAVES *
    PAIRS) == 0; rows past M are neither read nor written. OUT_AUX: the stores' cache policy bits. PAIRS 0 builds
    compile_shared_down_pp."""
    if PAIRS == 0:
        return compile_shared_down_pp(N=N, K=K, KP=KP, OUT_AUX=OUT_AUX)
    assert K % 64 == 0 and KP % 64 == 0 and 0 < K <= KP, f"unsupported K={K} KP={KP}"
    S = 4  # 16-row sub-blocks of the workgroup's 64 rows
    BM = 16 * S
    KB = K // 64
    BLOCK_BYTES = 16 * KP  # one 16-row block of the shuffled weight
    NG = 32 * WAVES * PAIRS
    assert N % NG == 0, f"N={N} must be a multiple of {NG}"
    PP = 1  # pairs of channel factors in flight
    NB = PAIRS * KB  # 64-K blocks of a wave
    LOOK = (
        KB if K <= 384 else 3 if LDS_ACTS else 4
    )  # 64-K blocks of weights issued ahead
    # VALU instructions of one epilogue sub-block: 2 multiplies per value, 5 per value pair (round, pack), 1 address.
    EPI_VALU = 8 * 2 + 4 * 5 + 1
    THREADS = 64 * WAVES
    A_STRIDE = K + 16  # 16-byte reads of 16 rows spread over the banks
    ACT_LDS = BM * A_STRIDE
    WCH = NG // 4  # 16-byte chunks of the workgroup's channel factors
    CH = K // 16  # 16-byte chunks of a row
    TOTAL = BM * CH  # 16-byte chunks of the block's rows
    assert (
        ACT_LDS + WCH * 16 <= a8w4.LDS_BYTES
    ), f"Down needs {ACT_LDS + WCH * 16} B of LDS"

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def a8w4_shared_down(
        p_a: fx.Pointer,
        p_a_scale: fx.Pointer,
        p_w: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_out: fx.Pointer,
        M: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        group = fx.Int32(gpu.block_id("x"))
        row0 = fx.Int32(gpu.block_id("y")) * BM
        rows = M - row0
        # Descriptors start at the block's first row: a row past M has a byte offset past the range (0 / dropped).
        a_rsrc = _rsrc(_address(p_a) + fx.Int64(row0) * KP, fx.Int64(rows) * KP)
        as_rsrc = _rsrc(_address(p_a_scale) + fx.Int64(row0) * 4, fx.Int64(rows) * 4)
        out_rsrc = _rsrc(
            _address(p_out) + fx.Int64(row0) * (2 * N), fx.Int64(rows) * (2 * N)
        )
        w_rsrc = _rsrc(_address(p_w), N * KP)
        quad = lane >> 4
        j = lane & 15
        rb_wave = (group * WAVES + wave) * (2 * PAIRS)
        # MFMA row j of chain t = pair column 8 (j >> 2) + 4 t + (j & 3): lane 16 q + j stores 8 adjacent columns.
        w_voff = (
            (j >> 3) * BLOCK_BYTES + quad * 256 + (((j >> 2) & 1) * 8 + (j & 3)) * 16
        )

        def load_w(u, kb):
            base = (rb_wave + 2 * u) * BLOCK_BYTES + kb * 1024
            return [_load(w_rsrc, w_voff + 64 * t, base, 4) for t in range(2)]

        def load_ws(u):
            at = ws_lds + ((wave * PAIRS + u) * 32 + quad * 8) * 4
            words = [_lds_load4(at + 16 * h) for h in range_constexpr(2)]
            return [_f32(x[i]) for x in words for i in range_constexpr(4)]

        lds = _lds_base(ACT_LDS + WCH * 16)
        ws_lds = lds + ACT_LDS
        wsg_rsrc = _rsrc(_address(p_w_scale) + fx.Int64(group) * (NG * 4), NG * 4)
        staged = []
        for i in range_constexpr((TOTAL + THREADS - 1) // THREADS):
            c = tid + THREADS * i
            r = c // CH
            col = c - r * CH
            if const_expr(THREADS * (i + 1) <= TOTAL):
                staged.append(
                    (
                        lds + r * A_STRIDE + col * 16,
                        _load(a_rsrc, r * KP + col * 16, 0, 4),
                    )
                )
            else:
                # Lanes past the rows load nothing and write the unread 16 bytes at the end of a row (stride K + 16).
                live = c < TOTAL
                off = live.select(r * KP + col * 16, fx.Int32(_DROP))
                pad = lds + (c & (BM - 1)) * A_STRIDE + K
                staged.append(
                    (
                        live.select(lds + r * A_STRIDE + col * 16, pad),
                        _load(a_rsrc, off, 0, 4),
                    )
                )
        ws_tail = []
        for i in range_constexpr((WCH + THREADS - 1) // THREADS):
            c = tid + THREADS * i
            if const_expr(THREADS * (i + 1) <= WCH):
                staged.append((ws_lds + c * 16, _load(wsg_rsrc, c * 16, 0, 4)))
            else:
                off = (c < WCH).select(c * 16, fx.Int32(_DROP))
                ws_tail.append((c, _load(wsg_rsrc, off, 0, 4)))
        row_scale = [
            _f32(_load(as_rsrc, (s * 16 + j) * 4, 0, 1)[0]) for s in range_constexpr(S)
        ]
        weights = {g: load_w(*divmod(g, KB)) for g in range(min(LOOK, NB))}
        for i in range_constexpr(len(staged)):
            _lds_store(staged[i][0], staged[i][1])
        for i in range_constexpr(len(ws_tail)):
            c, words = ws_tail[i]
            if c < WCH:
                _lds_store(ws_lds + c * 16, words)
        _lds_barrier()
        a_rd = lds + j * A_STRIDE + quad * 16

        def read_act(s, kb):
            x = _lds_load4(a_rd + s * (16 * A_STRIDE) + kb * 64)
            return (_pack64(x[0], x[1]), _pack64(x[2], x[3]))

        acts = []
        if const_expr(not LDS_ACTS):
            for s in range_constexpr(S):
                acts.append([read_act(s, kb) for kb in range_constexpr(KB)])
        factors = {u: load_ws(u) for u in range(PP)}
        out_voff = j * (2 * N) + quad * 16

        def epilogue(acc, ws, u, subs):
            col = (rb_wave + 2 * u) * 32
            for s in subs:
                vals = [
                    (acc[t][s][v] * row_scale[s]) * ws[4 * t + v]
                    for t in range_constexpr(2)
                    for v in range_constexpr(4)
                ]
                words = [
                    _bf16_pair(vals[2 * i], vals[2 * i + 1]) for i in range_constexpr(4)
                ]
                _store_dwordx4(
                    out_rsrc, words, out_voff + s * (16 * 2 * N) + col, OUT_AUX
                )

        # Pair u - 1's epilogue sub-block s rides in 64-K block epi_at[s] of pair u, behind that block's weight loads.
        epi_at = [min(s + 1, KB - 1) for s in range(S)]
        pending = None
        if const_expr(LDS_ACTS):
            b_next = [read_act(s, 0) for s in range_constexpr(S)]
        for u in range_constexpr(PAIRS):
            if const_expr(u + PP < PAIRS):
                factors[u + PP] = load_ws(u + PP)
            acc = [[_zeros() for _ in range(S)] for _ in range(2)]
            for kb in range_constexpr(KB):
                g = u * KB + kb
                if const_expr(g + LOOK < NB):
                    weights[g + LOOK] = load_w(*divmod(g + LOOK, KB))
                ops = [
                    (_pack64(x[0], x[1]), _pack64(x[2], x[3])) for x in weights.pop(g)
                ]
                if const_expr(LDS_ACTS):
                    b = b_next
                    if const_expr(g + 1 < NB):
                        b_next = [read_act(s, (g + 1) % KB) for s in range_constexpr(S)]
                else:
                    b = [acts[s][kb] for s in range_constexpr(S)]
                for c in range_constexpr(2):
                    for t in range_constexpr(2):
                        for s in range_constexpr(S):
                            acc[t][s] = _mfma(ops[t][c], b[s][c], acc[t][s])
                subs = (
                    [s for s in range(S) if epi_at[s] == kb]
                    if pending is not None
                    else []
                )
                if const_expr(subs):
                    epilogue(*pending, subs)
                    if const_expr(K > 384):
                        for i in range_constexpr(4 * S):
                            rocdl.sched_group_barrier(0x008, 1, 0)  # one MFMA
                            rocdl.sched_group_barrier(
                                0x002, 3 if i < EPI_VALU - 2 * 4 * S else 2, 0
                            )  # then VALU
                rocdl.sched_barrier(0)
            pending = (acc, factors.pop(u), u)
        epilogue(*pending, range(S))

    @flyc.jit
    def launch(
        p_a: fx.Pointer,
        p_a_scale: fx.Pointer,
        p_w: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_out: fx.Pointer,
        M: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        a8w4_shared_down(
            p_a,
            p_a_scale,
            p_w,
            p_w_scale,
            p_out,
            M,
            value_attrs={"llvm.passthrough": [["target-features", "-packed-fp32-ops"]]},
        ).launch(
            grid=(N // NG, (M + BM - 1) // BM, 1),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch


def _stage_end():
    rocdl.sched_barrier(0)
    # Raw s_barrier: gpu.barrier's fences would also wait for the weight loads issued two stages ahead.
    rocdl.s_barrier()
    rocdl.sched_barrier(0)


def _priority(value):
    rocdl.sched_barrier(0)
    rocdl.s_setprio(value)
    rocdl.sched_barrier(0)


def _interleave(mfma, valu):
    for i in range_constexpr(mfma):
        rocdl.sched_group_barrier(0x008, 1, 0)
        n = 3 if i < valu - 2 * mfma else 2
        if const_expr(n > 0 and 2 * i < valu):
            rocdl.sched_group_barrier(0x002, n, 0)


def shared_down_pp_plan(K):
    KB = K // 64
    NH = 1024 // 64  # compile_shared_down_pp's NG columns per tile in 64-column tiles
    NS = NH * KB // 2
    blocks = [[divmod(2 * i + g, KB) for g in range(2)] for i in range(NS)]
    for per_stage in (1, 2) if K > 384 else (2,):
        epi, wrap = {}, {}
        for h in range(NH):
            done = (KB * h + KB - 1) // 2  # stage of the column tile's last block
            for n, (p, s) in enumerate((p, s) for p in range(2) for s in range(2)):
                st = done + 1 + n // per_stage
                (epi if st < NS else wrap).setdefault(st % NS, []).append((h, p, s))
        if _pp_plan_ok(KB, NH, NS, epi, wrap):
            break
    else:
        return None
    acts = {}
    act_db = (
        KB if K <= 384 else 4
    )  # 64-K blocks of the next tile's activations in registers of their own
    db = [(kb, s) for kb in range(act_db) for s in range(2)]
    for n, (kb, s) in enumerate(db):
        acts.setdefault(NS - 3 - len(db) + n, []).append((kb, s, True))
    at = None
    for kb in range(act_db, KB):
        free = (
            ((NH - 1) * KB + kb) // 2 + 1 - NS
        )  # the memory phase after the last MFMA that reads kb (- NS)
        at = free if at is None else max(free, at + 1)
        if at > kb // 2 - 1:
            at = free
        for s in range(2):
            acts.setdefault(at % NS, []).append((kb, s, at < 0))
    return KB, NH, NS, blocks, epi, wrap, acts


def _pp_plan_ok(KB, NH, NS, epi, wrap):
    # Only the last column tile's epilogue wraps into the next tile; each tile's ends before tile h + 2 (two sets).
    return (
        NS % 2 == 0
        and all(h == NH - 1 for v in wrap.values() for h, _, _ in v)
        and max(wrap) + 1 < NS
        and all(
            st < (KB * (h + 2)) // 2
            for st, v in epi.items()
            for h, _, _ in v
            if h + 2 < NH
        )
    )


def shared_down_pp_supported(N, K):
    """Whether compile_shared_down_pp builds for N (% 1024) and K (% 64, 256 .. 576)."""
    return (
        N % 1024 == 0
        and K % 64 == 0
        and 0 < K <= 576
        and shared_down_pp_plan(K) is not None
    )


def compile_shared_down_pp(*, N, K, KP, OUT_AUX=0):
    """Launcher (a, a_scale, w, w_scale, out, M, stream): compile_shared_down's GEMM (same operands, same bits) on
    8 waves in two ping-pong groups, persistent (one workgroup per CU), each weight block shared by 256 rows
    through LDS; N % 1024 == 0."""
    assert K % 64 == 0 and KP % 64 == 0 and 0 < K <= KP, f"unsupported K={K} KP={KP}"
    NG = 1024  # columns per tile
    AHEAD = 2  # stages a weight load is issued ahead of its LDS write
    BM = 256
    THREADS = 512
    NCG = N // NG  # column groups
    CUS = fxh.get_cu_num()
    CUSF = max(NCG, CUS - CUS % NCG)  # most persistent workgroups
    VALU_EPI = 8 * 2 + 4 * 5
    assert shared_down_pp_supported(N, K), f"unsupported N={N} K={K}"
    KB, NH, NS, blocks, epi, wrap, act_plan = shared_down_pp_plan(K)
    assert NS > AHEAD + 1
    tail = list(epi.get(NS - 1, []))
    late = [(kb, s) for v in act_plan.values() for kb, s, nxt in v if not nxt]
    assert all(i <= kb // 2 for i, v in act_plan.items() for kb, _, nxt in v if not nxt)
    carried = [(kb, s) for kb in range(KB) for s in range(2) if (kb, s) not in late]
    BLOCK_BYTES = 16 * KP
    TILE = 4096
    SLOT = 2 * TILE
    W_LDS = 2 * SLOT
    WCH = NG // 4  # 16-byte chunks of the column group's channel factors
    assert W_LDS + 16 * WCH <= a8w4.LDS_BYTES
    # The prologue's loads in the order of first use (loads retire in order).
    first_need = [(-1 if s == 0 else 2 * (s - 1), 0, "w", s) for s in range(AHEAD + 1)]
    first_need += [
        (2 * (kb // 2) + 1, 1, "a", kb) for kb in sorted({kb for kb, _ in carried})
    ]
    first_need = [x[2:] for x in sorted(first_need)]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def a8w4_shared_down_pp(
        p_a: fx.Pointer,
        p_a_scale: fx.Pointer,
        p_w: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_out: fx.Pointer,
        M: fx.Int32,
        G: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        group = _uniform(tid >> 8)
        gw = wave & 3
        wg = fx.Int32(gpu.block_id("x"))
        cg = wg % NCG
        n0 = cg * NG
        row_step = (G // NCG) * BM  # rows between the workgroup's tiles
        n_tiles = ((M + BM - 1) // BM) * NCG
        q = lane >> 4
        j = lane & 15
        w_rsrc = _rsrc(
            _address(p_w) + fx.Int64(cg) * (NG // 16 * BLOCK_BYTES),
            NG // 16 * BLOCK_BYTES,
        )
        ws_rsrc = _rsrc(_address(p_w_scale) + fx.Int64(n0) * 4, NG * 4)

        def rows_of(row0):
            rows = M - row0
            return (rows > 0).select(rows, fx.Int32(0))

        def a_rsrc_of(row0):
            return _rsrc(
                _address(p_a) + fx.Int64(row0) * KP, fx.Int64(rows_of(row0)) * KP
            )

        def out_rsrc_of(row0, live):
            nbytes = fx.Int64(rows_of(row0)) * (2 * N) - fx.Int64(n0) * 2
            return _rsrc(
                _address(p_out) + fx.Int64(row0) * (2 * N) + fx.Int64(n0) * 2,
                live.select(nbytes, fx.Int64(0)),
            )

        lds = _lds_base(W_LDS + 16 * WCH)
        ws_lds = lds + W_LDS
        w_voff = gw * BLOCK_BYTES + lane * 16
        w_wr = (
            lds
            + group * TILE
            + (2 * (gw >> 1) + ((j >> 2) & 1)) * 1024
            + (16 * q + 8 * (gw & 1) + 4 * (j >> 3) + (j & 3)) * 16
        )
        w_rd = lds + lane * 16
        a_voff = [(32 * wave + 16 * s + j) * KP + q * 16 for s in range(2)]
        out_voff = [(32 * wave + 16 * s + j) * (2 * N) + q * 16 for s in range(2)]
        rs_voff = [(32 * wave + 16 * s + j) * 4 for s in range(2)]

        def load_w(i):
            (h0, kb0), (h1, kb1) = blocks[i % NS]
            off0 = 4 * h0 * BLOCK_BYTES + kb0 * 1024
            off1 = 4 * h1 * BLOCK_BYTES + kb1 * 1024
            return Vec.from_elements(
                _load(w_rsrc, w_voff, off0 + group * (off1 - off0), 4), fx.Uint32
            )

        def load_act(rsrc, s, kb):
            # Row in the range-checked VGPR offset, static K offset in the SGPR one: rows past M read 0.
            return Vec.from_elements(_load(rsrc, a_voff[s], kb * 64, 4), fx.Uint32)

        def read_w(i):
            out = []
            for g in range_constexpr(2):
                base = w_rd + (i % 2) * SLOT + g * TILE
                words = [
                    [_lds_load4(base + (2 * p + t) * 1024) for t in range(2)]
                    for p in range(2)
                ]
                out.append(
                    [
                        [(_pack64(x[0], x[1]), _pack64(x[2], x[3])) for x in w2]
                        for w2 in words
                    ]
                )
            return out

        def read_factors(h, p):
            at = ws_lds + (64 * h + 32 * p + 8 * q) * 4
            words = [_lds_load4(at + 16 * e) for e in range(2)]
            return [_f32(x[i]) for x in words for i in range(4)]

        def epilogue_words(acc, ws, s, row_scale):
            vals = [
                (acc[t][s][v] * row_scale[s]) * ws[4 * t + v]
                for t in range(2)
                for v in range(4)
            ]
            return [_bf16_pair(vals[2 * i], vals[2 * i + 1]) for i in range(4)]

        def store(rsrc, words, h, p, s):
            # Row in the VGPR offset, static column offset in the SGPR one: rows past M are dropped.
            _store_dwordx4(rsrc, words, out_voff[s], OUT_AUX, (64 * h + 32 * p) * 2)

        row0_first = (wg // NCG) * BM
        a_first = a_rsrc_of(row0_first)
        ws_staged = []
        for i in range_constexpr((WCH + THREADS - 1) // THREADS):
            c = tid + THREADS * i
            if const_expr(THREADS * (i + 1) > WCH):
                c = (c < WCH).select(c, fx.Int32(WCH - 1))
            ws_staged.append((ws_lds + c * 16, _load(ws_rsrc, c * 16, 0, 4)))
        staged = {}
        acts0 = {}
        for n in range_constexpr(len(first_need)):
            kind, idx = first_need[n]
            if const_expr(kind == "w"):
                staged[idx] = load_w(idx)
            else:
                for s in range_constexpr(2):
                    if const_expr((idx, s) in carried):
                        acts0[(s, idx)] = load_act(a_first, s, idx)
        _lds_store(w_wr, staged.pop(0))
        for i in range_constexpr(len(ws_staged)):
            _lds_store(ws_staged[i][0], ws_staged[i][1])
        _lds_barrier()
        if group == 1:
            _stage_end()

        state = [acts0[(s, kb)] for kb, s in carried]
        state += [_zeros() for _ in range(8)]
        state += [fx.Float32(0.0), fx.Float32(0.0)]
        state += [staged[s] for s in range(1, AHEAD + 1)]
        state += [_zeros().bitcast(fx.Uint32) for _ in tail]

        for tile_, st in range(wg, n_tiles, G, init=state):
            tile = fx.Int32(tile_)
            row0 = (tile // NCG) * BM
            first = tile < G
            a_cur = a_rsrc_of(row0)
            a_next = a_rsrc_of(row0 + row_step)
            as_cur = _rsrc(
                _address(p_a_scale) + fx.Int64(row0) * 4, fx.Int64(rows_of(row0)) * 4
            )
            out_cur = out_rsrc_of(row0, tile >= 0)
            out_prev = out_rsrc_of(first.select(row0, row0 - row_step), tile >= G)
            n_ear = len(carried)
            acts = {}
            for n in range_constexpr(len(carried)):
                kb, s = carried[n]
                acts[(s, kb)] = Vec(st[n]).bitcast(fx.Uint32)
            prev_acc = [
                [
                    [Vec(st[n_ear + 4 * p + 2 * t + s]) for s in range(2)]
                    for t in range(2)
                ]
                for p in range(2)
            ]
            prev_rs = [fx.Float32(st[n_ear + 8 + s]) for s in range(2)]
            staged = {
                s: Vec(st[n_ear + 10 + s - 1]).bitcast(fx.Uint32)
                for s in range(1, AHEAD + 1)
            }
            acts_next = {}
            row_scale = None
            acc = [None, None]
            done = {}
            pending = []
            for n in range_constexpr(len(tail)):
                x = Vec(st[n_ear + 10 + AHEAD + n]).bitcast(fx.Uint32)
                pending.append((out_prev, [x[e] for e in range(4)], *tail[n]))
            for i in range_constexpr(NS):
                for n in range_constexpr(len(pending)):
                    rsrc, words, h, p, s = pending[n]
                    store(rsrc, words, h, p, s)
                pending = []
                _lds_store(w_wr + ((i + 1) % 2) * SLOT, staged.pop(i + 1))
                staged[i + 1 + AHEAD] = load_w(i + 1 + AHEAD)
                if const_expr(i == 0):
                    row_scale = [
                        _f32(_load(as_cur, rs_voff[s], 0, 1)[0]) for s in range(2)
                    ]
                for kb, s, nxt in act_plan.get(i, []):
                    if const_expr(nxt):
                        acts_next[(s, kb)] = load_act(
                            a_next, s, kb
                        )  # the next tile's activations
                    else:
                        acts[(s, kb)] = load_act(
                            a_cur, s, kb
                        )  # this tile's late activations
                bw = read_w(i)
                hps = epi.get(i, []) + wrap.get(i, [])
                factors = {
                    (h, p): read_factors(h, p)
                    for h, p in sorted({(h, p) for h, p, _ in hps})
                }
                # Not the write alone: W(i + 1) written and W(i) read before the other group rewrites the slot.
                rocdl.s_waitcnt(lgkmcnt=0)
                _stage_end()
                _priority(3)
                for g in range_constexpr(2):
                    h, kb = blocks[i][g]
                    if const_expr(kb == 0):
                        acc[h % 2] = [
                            [[_zeros() for _ in range(2)] for _ in range(2)]
                            for _ in range(2)
                        ]
                    cur = acc[h % 2]
                    for c in range_constexpr(2):
                        for p in range_constexpr(2):
                            for t in range_constexpr(2):
                                for s in range_constexpr(2):
                                    x = acts[(s, kb)]
                                    b = _pack64(x[2 * c], x[2 * c + 1])
                                    cur[p][t][s] = _mfma(
                                        bw[g][p][t][c], b, cur[p][t][s]
                                    )
                    if const_expr(kb == KB - 1):
                        done[h] = cur
                for n in range_constexpr(len(epi.get(i, []))):
                    h, p, s = epi[i][n]
                    words = epilogue_words(done[h][p], factors[(h, p)], s, row_scale)
                    pending.append((out_cur, words, h, p, s))
                for n in range_constexpr(len(wrap.get(i, []))):
                    h, p, s = wrap[i][n]
                    words = epilogue_words(prev_acc[p], factors[(h, p)], s, prev_rs)
                    pending.append((out_prev, words, h, p, s))
                if const_expr(hps):
                    _interleave(32, VALU_EPI * len(hps))
                _priority(0)
                _stage_end()
            last = done[NH - 1]
            new_state = [acts_next[(s, kb)] for kb, s in carried]
            new_state += [
                last[p][t][s] for p in range(2) for t in range(2) for s in range(2)
            ]
            new_state += row_scale
            new_state += [staged[NS + s] for s in range(1, AHEAD + 1)]
            new_state += [
                Vec.from_elements(pending[n][1], fx.Uint32) for n in range(len(tail))
            ]
            results = yield new_state

        n_ear = len(carried)
        last_tile = wg + ((n_tiles - 1 - wg) // G) * G
        out_last = out_rsrc_of((last_tile // NCG) * BM, last_tile >= 0)
        fin_acc = [
            [
                [Vec(results[n_ear + 4 * p + 2 * t + s]) for s in range(2)]
                for t in range(2)
            ]
            for p in range(2)
        ]
        fin_rs = [fx.Float32(results[n_ear + 8 + s]) for s in range(2)]
        for n in range_constexpr(len(tail)):
            x = Vec(results[n_ear + 10 + AHEAD + n]).bitcast(fx.Uint32)
            store(out_last, [x[e] for e in range(4)], *tail[n])
        for p in range_constexpr(2):
            ws = read_factors(NH - 1, p)
            for s in range_constexpr(2):
                store(out_last, epilogue_words(fin_acc[p], ws, s, fin_rs), NH - 1, p, s)
        if group == 0:
            _stage_end()

    @flyc.jit
    def launch(
        p_a: fx.Pointer,
        p_a_scale: fx.Pointer,
        p_w: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_out: fx.Pointer,
        M: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        n_tiles = ((M + BM - 1) // BM) * NCG
        G = (n_tiles < CUSF).select(n_tiles, fx.Int32(CUSF))
        a8w4_shared_down_pp(
            p_a,
            p_a_scale,
            p_w,
            p_w_scale,
            p_out,
            M,
            G,
            value_attrs={"llvm.passthrough": [["target-features", "-packed-fp32-ops"]]},
        ).launch(
            grid=(G, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch
