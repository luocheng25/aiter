# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Private MXFP4 weight layout, FP4 -> FP8 decode and buffer helpers of the A8W4 kernels.
Design: ../kernels.md, 2.1 (weight format and decode)."""

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import rocdl as rocdl_dialect
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw

from aiter.ops.flydsl.kernels.moe_gemm_2stage.gfx9_fp8 import common as fxh
from aiter.ops.flydsl.kernels.moe_gemm_2stage.gfx9_fp8.common import BufferTensor

# Layout per expert of N rows x K (prepare_moe_a8w4_ptpc_weight): q uint8 [N/16, K/64, 4, 16, 8], lane 16b + r reads
# K 16b..16b+15 of row r, dword c = K 8c..8c+7, byte i = k_i | k_(i+4) << 4; d uint8 [N/16, ceil(K/256), 2, 16, 4] =
# 8 * min(cmax - code, MAX_DELTA) of 32-K group 2kb + h at [kb // 4, h, r, kb % 4]; s f32 [N] = 2**(cmax - 132).
W_BLOCK_BYTES = 512
D_BLOCK_BYTES = 128
MAX_DELTA = 11


def delta_dwords(k):
    return (k // 64 + 3) // 4


def weight_bytes(n, k):
    return n * k // 2


def delta_bytes(n, k):
    return n // 16 * delta_dwords(k) * D_BLOCK_BYTES


def _perm(hi, lo, sel):
    return fx.Uint32(fx.rocdl.perm_b32(fx.Uint32(hi), fx.Uint32(lo), fx.Uint32(sel)))


def fp8_lut(deltas, selector):
    d = _perm(deltas, deltas, selector)
    lo = (fx.Uint32(0x6C686080) - d) & fx.Uint32(0xFFFFFF00)
    hi = fx.Uint32(0x7C787470) - d
    return lo, hi


def fp4x8_to_fp8(raw, lut):
    lo, hi = lut
    raw = fx.Uint32(raw)
    sign = fx.Uint32(0x80808080)
    mag = fx.Uint32(0x07070707)
    even = ((raw << 4) & sign) | _perm(hi, lo, raw & mag)
    odd = (raw & sign) | _perm(hi, lo, (raw >> 4) & mag)
    return Vec.from_elements([even, odd], fx.Uint32).bitcast(fx.Float8E4M3FNUZ)


XCDS = 4  # workgroup L of a launch runs on XCD L % XCDS
LDS_BYTES = 64 * 1024


def expert_bytes(p, expert, nbytes, masked=False):
    base = fx.recast_iter(fx.Uint8, fxh._as_ptr(p))
    if not masked:
        return fx.rocdl.make_buffer_tensor(
            fx.make_view(base + fx.Int64(expert) * nbytes, fx.make_layout(nbytes, 1)),
            max_size=False,
            num_records_bytes=nbytes,
        )
    # Zero-extend the id: sign-extending makes LLVM wait for this load before the loads issued ahead of the view.
    offset = fx.Int64(fx.Uint32(expert)) * nbytes
    records = (fx.Int32(expert) >= 0).select(fx.Int64(nbytes), fx.Int64(0))
    return fx.rocdl.make_buffer_tensor(
        fx.make_view(base + offset, fx.make_layout(nbytes, 1)),
        max_size=False,
        num_records_bytes=records,
    )


def load_dwordx2(buffer, voffset_bytes, soffset_bytes):
    packet = BufferTensor(fx.make_view(fx.get_iter(buffer), fx.make_layout(8, 1)))
    return packet.load(
        voffset_bytes=voffset_bytes, soffset_bytes=soffset_bytes
    ).bitcast(fx.Uint32)


def load_dword(buffer, voffset_bytes, soffset_bytes):
    resource = fx.rocdl.get_buffer_rsrc(fx.get_iter(buffer))
    value = rocdl_dialect.RawPtrBufferLoadOp(
        fx.Int32.ir_type,
        resource,
        voffset_bytes.ir_value(),
        soffset_bytes.ir_value(),
        aux=ir.IntegerAttr.get(fx.Int32.ir_type, 0),
    ).result
    return Vec.from_elements([fx.Uint32(value)], fx.Uint32)


def store_vector(buffer, vector, voffset_bytes, soffset_bytes):
    resource = fx.rocdl.get_buffer_rsrc(fx.get_iter(buffer))
    rocdl_dialect.RawPtrBufferStoreOp(
        _raw(vector),
        resource,
        voffset_bytes.ir_value(),
        soffset_bytes.ir_value(),
        aux=ir.IntegerAttr.get(fx.Int32.ir_type, 0),
    )


def chunk_block(p_desc, pos):
    desc = fx.recast_iter(fx.Int32, fxh._as_ptr(p_desc))
    block = fx.Int32(desc[fx.Int32(pos) + 8])
    return fx.Int32(pos) < fx.Int32(desc[4]), block


def swiglu_clamp(gate, up, limit):
    if limit <= 0:
        return gate, up
    top = fx.Float32(limit)
    return fx.minnumf(gate, top), fx.minnumf(fx.maxnumf(up, fx.Float32(-limit)), top)


def swiglu_kernel_name(base, limit):
    return f"{base}_swiglu" if limit > 0 else None


def lane_offsets(tid, K):
    lane = tid % 64
    wave = tid // 64
    KB = K // 64
    KQ = delta_dwords(K)
    w_off = lane * 8 + wave * (KB * W_BLOCK_BYTES)
    d_off = (lane // 32) * 64 + (lane % 16) * 4 + wave * (KQ * D_BLOCK_BYTES)
    return fx.Int32(w_off), fx.Int32(d_off)
