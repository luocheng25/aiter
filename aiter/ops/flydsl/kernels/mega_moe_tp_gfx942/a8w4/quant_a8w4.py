# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Per-row FP8 quantization kernel (row_quant_fp8, labelled a8w4_row_quant_fp8): BF16 / f32 rows -> FP8 + scale.
Design: ../kernels.md, 2.3 (row quantization) and 3.3."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import rocdl as rocdl_dialect
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw

from aiter.ops.flydsl.kernels.moe_gemm_2stage.gfx9_fp8 import common as fxh

_ESIZE = {"bf16": 2, "f32": 4}
_SMALL_SCALE = 2.0**-64


def _lanes_per_row(chunks):
    lanes = 64
    while lanes > 4 and (chunks % lanes or chunks // lanes < 4):
        lanes //= 2
    return lanes


def _buffer_rsrc(ptr, nbytes):
    view = fx.make_view(
        fx.recast_iter(fx.Uint8, fxh._as_ptr(ptr)), fx.make_layout(1, 1)
    )
    tensor = fx.rocdl.make_buffer_tensor(view, max_size=False, num_records_bytes=nbytes)
    return fx.rocdl.get_buffer_rsrc(fx.get_iter(tensor))


def _store(rsrc, value, offset, aux=0):
    rocdl_dialect.RawPtrBufferStoreOp(
        _raw(value),
        rsrc,
        offset.ir_value(),
        fx.Int32(0).ir_value(),
        aux=ir.IntegerAttr.get(fx.Int32.ir_type, aux),
    )


def _pack_fp8x4(q):
    packed = rocdl.cvt_pk_fp8_f32(T.i32, q[0], q[1], fx.Int32(0), False)
    packed = fx.Uint32(rocdl.cvt_pk_fp8_f32(T.i32, q[2], q[3], packed, True))
    low = packed & fx.Uint32(0x7F7F7F7F)
    # 0x80 (-0, NaN in FNUZ) -> 0: bit 7 of low + 0x7F is set iff the byte's low 7 bits are not all zero.
    return ((low + fx.Uint32(0x7F7F7F7F)) & packed) | low


def compile_row_quant_fp8(cols, in_dtype):
    """Launcher (x, q, scale, rows, stream): x in_dtype ("bf16" or "f32") [rows, cols], finite -> q FP8 E4M3FNUZ
    [rows, cols] and scale f32 [rows] = amax / 240 (1 for an all-zero row), q bitwise torch's RNE(x / scale);
    cols % 64 == 0."""
    assert cols % 64 == 0, f"cols={cols} must be a multiple of 64"
    esize = _ESIZE[in_dtype]
    per_chunk = 16 // esize
    chunks = cols // per_chunk
    lanes = _lanes_per_row(chunks)
    steps = chunks // lanes
    rows_per_block = 256 // lanes
    shuffles = [lanes >> (i + 1) for i in range(lanes.bit_length() - 1)]

    @flyc.kernel
    def row_quant_fp8(
        p_in: fx.Pointer,
        p_out: fx.Pointer,
        p_scale: fx.Pointer,
        rows: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_idx.x)
        sub = tid % lanes
        row = fx.Int32(gpu.block_idx.x) * rows_per_block + tid // lanes
        in_rsrc = _buffer_rsrc(p_in, fx.Int64(rows) * (cols * esize))
        out_rsrc = _buffer_rsrc(p_out, fx.Int64(rows) * cols)
        scale_rsrc = _buffer_rsrc(p_scale, fx.Int64(rows) * 4)
        in_base = row * (cols * esize) + sub * 16
        values = []
        for c in range_constexpr(steps):
            raw = Vec(
                rocdl_dialect.RawPtrBufferLoadOp(
                    ir.VectorType.get([4], fx.Int32.ir_type),
                    in_rsrc,
                    (in_base + c * (lanes * 16)).ir_value(),
                    fx.Int32(0).ir_value(),
                    aux=ir.IntegerAttr.get(fx.Int32.ir_type, 0),
                ).result
            ).bitcast(fx.Uint32)
            for j in range_constexpr(4):
                word = raw[j]
                if const_expr(in_dtype == "bf16"):
                    values.append((word << 16).bitcast(fx.Float32))
                    values.append((word & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32))
                else:
                    values.append(word.bitcast(fx.Float32))
        amax = abs(values[0])
        for j in range_constexpr(1, steps * per_chunk):
            amax = fx.maxnumf(amax, abs(values[j]))
        for i in range_constexpr(len(shuffles)):
            amax = fx.maxnumf(amax, amax.shuffle_xor(shuffles[i], 64))
        scale = amax / 240.0
        scale = (scale == 0.0).select(fx.Float32(1.0), scale)
        out_base = row * cols + sub * per_chunk
        _store(scale_rsrc, scale, (sub == 0).select(row * 4, fx.Int32(0x7FFFFFFF)))

        def emit(quotient):
            for c in range_constexpr(steps):
                dwords = []
                for w in range_constexpr(per_chunk // 4):
                    first = c * per_chunk + 4 * w
                    q = [quotient(values[first + i]) for i in range_constexpr(4)]
                    dwords.append(_pack_fp8x4(q))
                offset = out_base + c * (lanes * per_chunk)
                if const_expr(per_chunk == 8):
                    _store(out_rsrc, Vec.from_elements(dwords, fx.Uint32), offset)
                else:
                    _store(out_rsrc, dwords[0], offset)

        if scale >= fx.Float32(_SMALL_SCALE):
            y = 1.0 / scale

            def markstein(x):
                q = x * y
                q = fx.Float32(fx.fma(fx.fma(-q, scale, x), y, q))
                return fx.Float32(fx.fma(fx.fma(-q, scale, x), y, q))

            emit(markstein)
        else:
            emit(lambda x: x / scale)

    @flyc.jit
    def launch(
        p_in: fx.Pointer,
        p_out: fx.Pointer,
        p_scale: fx.Pointer,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        row_quant_fp8(p_in, p_out, p_scale, rows).launch(
            grid=((rows + rows_per_block - 1) // rows_per_block, 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    return launch
