# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Shared FP8 expert kernel of the folded path: shared_fold_mid. Design: ../kernels.md, 3.6 (shared expert)."""

import flydsl.compiler as flyc
import flydsl.expr as fx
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
from .stream_a8w4 import _uniform_if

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
