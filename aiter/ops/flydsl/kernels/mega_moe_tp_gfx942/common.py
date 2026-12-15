# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Helpers of all kernels (MXFP4 layout and decode, buffer / LDS access, FP8 row quantization, cross-rank sync) and
mid kernels row_quant_fp8, a8w4_shared_mid. Design: kernels.md 2.1, 2.3, 2.4, 3.6."""

import dataclasses
import inspect

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm, scf
from flydsl._mlir.dialects import rocdl as rocdl_dialect
from flydsl.expr import arith as farith
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw

from ..communication_ops_utils import atomic_or_global_at, memrealtime
from ..moe_gemm_2stage.gfx9_fp8 import common as fxh
from ..moe_gemm_2stage.gfx9_fp8.common import BufferTensor

# Layout per expert of N rows x K (prepare_moe_a8w4_ptpc_weight): q uint8 [N/16, K/64, 4, 16, 8], lane 16b + r reads
# K 16b..16b+15 of row r, dword c = K 8c..8c+7, byte i = k_i | k_(i+4) << 4; d uint8 [N/16, ceil(K/256), 2, 16, 4] =
# 8 * min(cmax - code, MAX_DELTA) of 32-K group 2kb + h at [kb // 4, h, r, kb % 4]; s f32 [N] = 2**(cmax - 132).
W_BLOCK_BYTES = 512
D_BLOCK_BYTES = 128
MAX_DELTA = 11
# The 16-byte layout of Pro's w2 (w2_w16, K % 128 == 0): q uint8 [N/16, K/128, 4, 16, 16], lane 16g + r reads K 32g..32g+31
# of row r (one E8M0 group), dword c = K 8c..8c+7 with the byte order above; d uint8 [N/16, ceil(K/512), 4, 16, 4] =
# 8 * min(cmax - code, MAX_DELTA) of group g of 128-K block 4kd + b at [kd, g, r, b]; s as above.
W16_BLOCK_BYTES = 1024
W16_D_BLOCK_BYTES = 256


def delta_dwords(k):
    return (k // 64 + 3) // 4


def delta_dwords_w16(k):
    return (k // 128 + 3) // 4


def weight_bytes(n, k):
    return n * k // 2


def delta_bytes(n, k):
    return n // 16 * delta_dwords(k) * D_BLOCK_BYTES


def delta_bytes_w16(n, k):
    return n // 16 * delta_dwords_w16(k) * W16_D_BLOCK_BYTES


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


def _load_packet(buffer, dwords, voffset_bytes, soffset_bytes, aux):
    resource = fx.rocdl.get_buffer_rsrc(fx.get_iter(buffer))
    value = rocdl_dialect.RawPtrBufferLoadOp(
        ir.VectorType.get([dwords], fx.Uint32.ir_type),
        resource,
        voffset_bytes.ir_value(),
        soffset_bytes.ir_value(),
        aux=ir.IntegerAttr.get(fx.Int32.ir_type, aux),
    ).result
    return Vec(value).bitcast(fx.Uint32)


def load_dwordx2(buffer, voffset_bytes, soffset_bytes, aux=0):
    if aux:
        return _load_packet(buffer, 2, voffset_bytes, soffset_bytes, aux)
    packet = BufferTensor(fx.make_view(fx.get_iter(buffer), fx.make_layout(8, 1)))
    return packet.load(
        voffset_bytes=voffset_bytes, soffset_bytes=soffset_bytes
    ).bitcast(fx.Uint32)


def load_dwordx4(buffer, voffset_bytes, soffset_bytes, aux=0):
    if aux:
        return _load_packet(buffer, 4, voffset_bytes, soffset_bytes, aux)
    packet = BufferTensor(fx.make_view(fx.get_iter(buffer), fx.make_layout(16, 1)))
    return packet.load(
        voffset_bytes=voffset_bytes, soffset_bytes=soffset_bytes
    ).bitcast(fx.Uint32)


def load_dword(buffer, voffset_bytes, soffset_bytes, aux=0):
    resource = fx.rocdl.get_buffer_rsrc(fx.get_iter(buffer))
    value = rocdl_dialect.RawPtrBufferLoadOp(
        fx.Int32.ir_type,
        resource,
        voffset_bytes.ir_value(),
        soffset_bytes.ir_value(),
        aux=ir.IntegerAttr.get(fx.Int32.ir_type, aux),
    ).result
    return Vec.from_elements([fx.Uint32(value)], fx.Uint32)


def store_vector(buffer, vector, voffset_bytes, soffset_bytes, aux=0):
    resource = fx.rocdl.get_buffer_rsrc(fx.get_iter(buffer))
    rocdl_dialect.RawPtrBufferStoreOp(
        _raw(vector),
        resource,
        voffset_bytes.ir_value(),
        soffset_bytes.ir_value(),
        aux=ir.IntegerAttr.get(fx.Int32.ir_type, aux),
    )


def swiglu_clamp(gate, up, limit):
    if limit <= 0:
        return gate, up
    top = fx.Float32(limit)
    return fx.minnumf(gate, top), fx.minnumf(fx.maxnumf(up, fx.Float32(-limit)), top)


def lane_offsets(tid, K):
    lane = tid % 64
    wave = tid // 64
    KB = K // 64
    KQ = delta_dwords(K)
    w_off = lane * 8 + wave * (KB * W_BLOCK_BYTES)
    d_off = (lane // 32) * 64 + (lane % 16) * 4 + wave * (KQ * D_BLOCK_BYTES)
    return fx.Int32(w_off), fx.Int32(d_off)


_DROP = 0x7FFFFF00  # past every buffer: loads return 0, stores are dropped


def _address(p):
    return fx.Int64(fx.ptrtoint(p))


def _rsrc(address, nbytes):
    # Raw descriptor of a 64-bit address (flags 0x27000 as fx.rocdl.make_buffer_ptr's on CDNA).
    pointer = llvm.inttoptr(ir.Type.parse("!llvm.ptr"), fx.Int64(address).ir_value())
    return rocdl.make_buffer_rsrc(
        ir.Type.parse("!llvm.ptr<8>"),
        pointer,
        fx.Int16(0).ir_value(),
        fx.Int64(nbytes).ir_value(),
        fx.Int32(0x27000).ir_value(),
    )


def _load(rsrc, voffset, soffset, dwords, aux=0):
    if dwords == 1:
        value = rocdl.raw_ptr_buffer_load(
            fx.Int32.ir_type,
            rsrc,
            fx.Int32(voffset).ir_value(),
            fx.Int32(soffset).ir_value(),
            aux=aux,
        )
        return [fx.Uint32(value)]
    value = rocdl.raw_ptr_buffer_load(
        ir.VectorType.get([dwords], fx.Int32.ir_type),
        rsrc,
        fx.Int32(voffset).ir_value(),
        fx.Int32(soffset).ir_value(),
        aux=aux,
    )
    vec = Vec(value).bitcast(fx.Uint32)
    return [vec[i] for i in range(dwords)]


def _store(rsrc, words, voffset, aux=0):
    words = list(words)
    value = (
        fx.Int32(words[0])
        if len(words) == 1
        else Vec.from_elements(words, fx.Uint32).bitcast(fx.Int32)
    )
    rocdl.raw_ptr_buffer_store(
        value.ir_value(),
        rsrc,
        fx.Int32(voffset).ir_value(),
        fx.Int32(0).ir_value(),
        aux=ir.IntegerAttr.get(fx.Int32.ir_type, aux),
    )


def _load_if(rsrc, ok, voffset, dwords, aux=0):
    # Masked-off lanes read 0 (offset _DROP); the mask is an argument before the offset to keep the op order.
    return _load(rsrc, ok.select(voffset, fx.Int32(_DROP)), 0, dwords, aux=aux)


def _store_if(rsrc, words, ok, voffset, aux=0):
    _store(rsrc, words, ok.select(voffset, fx.Int32(_DROP)), aux)


def _uniform(value):
    return fx.Int32(rocdl.readfirstlane(fx.Int32.ir_type, fx.Int32(value).ir_value()))


def _bpermute(address, value):
    return fx.Int32(rocdl.ds_bpermute(T.i32, _raw(address), _raw(value)))


def _swap_halves(vals, is_up, partner):
    gate, up = [], []
    for k in range(4):
        keep = is_up.select(vals[4 + k], vals[k])
        send = is_up.select(vals[k], vals[4 + k])
        got = _bpermute(partner, send.bitcast(fx.Int32)).bitcast(fx.Float32)
        gate.append(is_up.select(got, keep))
        up.append(is_up.select(keep, got))
    return gate, up


def _pack64(lo, hi):
    return Vec.from_elements([lo, hi], fx.Uint32).bitcast(fx.Int64)[0]


def _decode(raw, lut):
    lo, hi = lut
    sign = fx.Uint32(0x80808080)
    mag = fx.Uint32(0x07070707)
    even = ((raw << 4) & sign) | _perm(hi, lo, raw & mag)
    odd = (raw & sign) | _perm(hi, lo, (raw >> 4) & mag)
    return _pack64(even, odd)


def _decode_pair(raw, lut):
    lo, hi = lut
    sign = fx.Uint32(0x80808080)
    mag = fx.Uint32(0x07070707)
    wide = Vec.from_elements(list(raw), fx.Uint32).bitcast(fx.Uint64)[0]
    right = Vec.from_elements([wide >> 4], fx.Uint64).bitcast(fx.Uint32)
    left = Vec.from_elements([wide << 4], fx.Uint64).bitcast(fx.Uint32)
    ops = []
    for c in range(2):
        r = fx.Uint32(raw[c])
        even = (fx.Uint32(left[c]) & sign) | _perm(hi, lo, r & mag)
        odd = (r & sign) | _perm(hi, lo, fx.Uint32(right[c]) & mag)
        ops.append(_pack64(even, odd))
    return ops


def _nibbles(raw):
    # 2 dwords -> per dword (raw, raw << 4, raw >> 4): one 64-bit shift each way (_decode_word masks off the crossing bits)
    wide = Vec.from_elements(list(raw), fx.Uint32).bitcast(fx.Uint64)[0]
    right = Vec.from_elements([wide >> 4], fx.Uint64).bitcast(fx.Uint32)
    left = Vec.from_elements([wide << 4], fx.Uint64).bitcast(fx.Uint32)
    return [(fx.Uint32(raw[c]), fx.Uint32(left[c]), fx.Uint32(right[c])) for c in range(2)]


def _decode_word(nib, lut):
    # one dword of _nibbles -> its 8 FP8 bytes in K order (even, odd words)
    r, left, right = nib
    lo, hi = lut
    sign = fx.Uint32(0x80808080)
    mag = fx.Uint32(0x07070707)
    return [(left & sign) | _perm(hi, lo, r & mag), (r & sign) | _perm(hi, lo, right & mag)]


def _decode_words(raw, lut):
    # 2 dwords of the MXFP4 layouts (K 16 c .. 16 c + 15 of a row) -> 16 FP8 bytes in K order (_decode_pair's bits).
    return [w for nib in _nibbles(raw) for w in _decode_word(nib, lut)]


def _mfma(a, b, acc):
    return Vec(rocdl.mfma_f32_16x16x32_fp8_fp8(T.f32x4, [a, b, acc, 0, 0, 0]))


def _fp8_raw(q):
    q = q.maximumf(fx.Float32(-240.0)).minimumf(fx.Float32(240.0))
    return fx.Uint32(
        rocdl.cvt_pk_fp8_f32(T.i32, q, fx.Float32(0.0), fx.Int32(0), False)
    ) & fx.Uint32(0xFF)


def _fp8_byte(q):
    byte = _fp8_raw(q)
    return (byte == fx.Uint32(0x80)).select(fx.Uint32(0), byte)


def _clamp240(q):
    return fx.Float32(
        farith.minnumf(farith.maxnumf(q, fx.Float32(-240.0)), fx.Float32(240.0))
    )


def _uniform_if(cond, then_fn, else_words):
    loc = ir.Location.unknown()
    if_op = scf.IfOp(_raw(cond), [T.i32] * len(else_words), has_else=True, loc=loc)
    with ir.InsertionPoint(if_op.regions[0].blocks[0]):
        scf.YieldOp([fx.Uint32(w).ir_value() for w in then_fn()], loc=loc)
    if len(if_op.regions[1].blocks) == 0:
        if_op.regions[1].blocks.append(*[])
    with ir.InsertionPoint(if_op.regions[1].blocks[0]):
        scf.YieldOp([fx.Uint32(w).ir_value() for w in else_words], loc=loc)
    return [fx.Uint32(r) for r in if_op.results]


def _if_words(cond, then_fn, else_fn, n):
    # scf.if yielding n i32 words, each side traced only in its region (_uniform_if computes its else words before).
    loc = ir.Location.unknown()
    if_op = scf.IfOp(_raw(cond), [T.i32] * n, has_else=True, loc=loc)
    with ir.InsertionPoint(if_op.regions[0].blocks[0]):
        scf.YieldOp([fx.Uint32(w).ir_value() for w in then_fn()], loc=loc)
    if len(if_op.regions[1].blocks) == 0:
        if_op.regions[1].blocks.append(*[])
    with ir.InsertionPoint(if_op.regions[1].blocks[0]):
        scf.YieldOp([fx.Uint32(w).ir_value() for w in else_fn()], loc=loc)
    return [fx.Uint32(r) for r in if_op.results]


def _atomic_umax(address, value):
    # Device-scope atomic max of an unsigned word (no cache bits; device atomics are performed past the XCDs' L2s, one
    # value for all of them); system scope would expand to a compare-and-swap loop (host memory has no native max).
    pointer = llvm.inttoptr(ir.Type.parse("!llvm.ptr<1>"), fx.Int64(address).ir_value())
    llvm.AtomicRMWOp(
        llvm.AtomicBinOp.umax,
        pointer,
        fx.Int32(value).ir_value(),
        llvm.AtomicOrdering.monotonic,
        syncscope="agent",
        alignment=4,
    )


def _pack_bytes(bytes4):
    word = bytes4[0]
    for v in range(1, 4):
        word = word | (bytes4[v] << (8 * v))
    return word


def _umax(a, b):
    return (a > b).select(a, b)


def _abs_bits_max(values):
    # |v| bits order as unsigned integers; NaN beats Inf, so a NaN propagates.
    peak = values[0].bitcast(fx.Uint32) & fx.Uint32(0x7FFFFFFF)
    for v in values[1:]:
        peak = _umax(peak, v.bitcast(fx.Uint32) & fx.Uint32(0x7FFFFFFF))
    return peak


def _maxnum_word(values):
    # row_quant_fp8's abs-max (maxnum: a NaN loses to any number) as a word that combines by unsigned max (lanes,
    # atomics; 0 is the identity): 0 if every value is NaN, else the bits of max |v| plus one.
    peak = abs(values[0])
    for v in values[1:]:
        peak = fx.maxnumf(peak, abs(v))
    bits = peak.bitcast(fx.Uint32) & fx.Uint32(0x7FFFFFFF)
    return (bits > fx.Uint32(0x7F800000)).select(fx.Uint32(0), bits + fx.Uint32(1))


def _maxnum_of_word(word):
    # The abs-max of combined _maxnum_words; all NaN: the default quiet NaN (row_quant_fp8's of such a row).
    return (word == fx.Uint32(0)).select(fx.Uint32(0x7FC00000), word - fx.Uint32(1)).bitcast(fx.Float32)


def _lanes_max(peak, steps):
    for step in steps:
        other = (
            fx.Float32(peak.bitcast(fx.Float32))
            .shuffle_xor(step, 64)
            .bitcast(fx.Uint32)
        )
        peak = _umax(peak, other)
    return peak


def _bf16_pair(lo, hi):
    words = []
    for value in (lo, hi):
        bits = value.bitcast(fx.Uint32)
        words.append(bits + fx.Uint32(0x7FFF) + ((bits >> 16) & fx.Uint32(1)))
    return _perm(words[1], words[0], fx.Uint32(0x07060302))


FP8_MAX = 240.0
_LOG2E = 1.4426950408889634


def _silu_mul(gate, up):
    tmp = rocdl.exp2(T.f32, _raw(gate * (-_LOG2E)))
    return (gate * rocdl.rcp(T.f32, 1.0 + tmp)) * up


@dataclasses.dataclass(frozen=True)
class Act:
    """A Gate/Up activation, ACTS[ACT] of the Gate/Up generators' ACT: a channel's mid = act(*clamp(gate, up, limit)) in
    f32 (limit 0: clamp passes them on), with a limit the kernels named base + suffix (kernel_name). The VALU counts
    the hand-scheduled epilogues weigh their units by: clamp_valu (with a limit), act_valu, and lm_valu, gateup_lm IL's
    unit of one mid value (its scale products, clamp and act)."""

    clamp: object
    act: object
    suffix: str
    clamp_valu: int
    act_valu: int
    lm_valu: int

    def kernel_name(self, base, limit):
        """The symbol of kernel base with this activation (None: the kernel function's name)."""
        return base + self.suffix if limit > 0 else None


# SwiGLU: SiLU(min(gate, L)) * clamp(up, -L, L) (v_min, v_med3; v_exp and v_rcp of 6)
ACTS = {"swiglu": Act(swiglu_clamp, _silu_mul, "_swiglu", 2, 6, 13)}


def _div_fixup(q, den, num):
    # v_div_fixup_f32: q, or the IEEE quotient's special case of num / den (NaN, inf, zero operands)
    return fx.Float32(llvm.call_intrinsic(T.f32, "llvm.amdgcn.div.fixup.f32", [_raw(q), _raw(den), _raw(num)], [], []))


def _div_240(a):
    # Bitwise a / 240.0 (IEEE) for every a of BF16 precision (tools/l29_divcheck.py, l29_divgpu.py): the product by
    # RN(1 / 240), one FMA correction, div_fixup -- 4 VALU, not the 10 of the IEEE sequence.
    r = fx.Float32(1.0 / 240.0)
    q0 = a * r
    q1 = fx.math.fma(fx.math.fma(-q0, fx.Float32(240.0), a), r, q0)
    return _div_fixup(q1, fx.Float32(240.0), a)


def _recip(s):
    # Bitwise 1.0 / s (IEEE) below 2**126, for s = a / 240 of BF16 a or 1 (l29_divcheck.py, l29_divgpu.py): v_rcp_f32
    # and one Newton step, div_fixup.
    y0 = fx.Float32(rocdl.rcp(T.f32, _raw(s)))
    y1 = fx.math.fma(fx.math.fma(-s, y0, fx.Float32(1.0)), y0, y0)
    return _div_fixup(y1, s, fx.Float32(1.0))


def _global_ptr(p, elem, align):
    return fx.recast_iter(
        fx.PointerType.get(elem.ir_type, fx.AddressSpace.Global, align), fxh._as_ptr(p)
    )


def _wave_max(value):
    # DPP controls: quad_perm xor 1, quad_perm xor 2, row_ror 4, row_ror 8.
    for ctrl in (0xB1, 0x4E, 0x124, 0x128):
        bits = value.bitcast(fx.Int32)
        moved = fx.rocdl.update_dpp(
            fx.Int32.ir_type, _raw(bits), _raw(bits), ctrl, 0xF, 0xF, False
        )
        value = fx.maxnumf(value, fx.Int32(moved).bitcast(fx.Float32))
    bits = value.bitcast(fx.Int32)
    rows = [
        fx.Int32(rocdl.readlane(T.i32, _raw(bits), 16 * r)).bitcast(fx.Float32)
        for r in range_constexpr(4)
    ]
    return fx.maxnumf(fx.maxnumf(rows[0], rows[1]), fx.maxnumf(rows[2], rows[3]))


def _abs_max(values):
    amax = abs(values[0])
    for v in range_constexpr(1, len(values)):
        amax = fx.maxnumf(amax, abs(values[v]))
    return amax


def _row_scale(amax):
    scale = amax / FP8_MAX
    return (scale == 0.0).select(fx.Float32(1.0), scale)


def _quant(value, scale):
    return fx.minnumf(
        fx.maxnumf(value / scale, fx.Float32(-FP8_MAX)), fx.Float32(FP8_MAX)
    )


def _fp8_pair_q(q0, q1):
    packed = fx.Uint32(rocdl.cvt_pk_fp8_f32(T.i32, q0, q1, fx.Int32(0), False))
    mag = packed & fx.Uint32(0x7F7F)
    keep = (mag + fx.Uint32(0x7F7F)) & fx.Uint32(0x8080)
    return mag | (packed & keep)


def _fp8_pair(v0, v1, scale):
    return _fp8_pair_q(_quant(v0, scale), _quant(v1, scale))


def _fp8_words(values, scale):
    return Vec.from_elements(
        [
            _fp8_pair(values[4 * w], values[4 * w + 1], scale)
            | (_fp8_pair(values[4 * w + 2], values[4 * w + 3], scale) << 16)
            for w in range_constexpr(len(values) // 4)
        ],
        fx.Uint32,
    )


# From this row abs-max up every quotient that reaches the FP8 grid has a normal residual: the fast path is exact.
_FAST_DIV_MIN = 2.0**-60
_FAST_DIV_MAX = 2.0**127


def _fast_div_ok(amax):
    return (amax < _FAST_DIV_MAX) & ((amax >= _FAST_DIV_MIN) | (amax == 0.0))


def _quant_fast(value, scale, inv, steps):
    q = value * inv
    for _ in range(steps):
        q = fx.math.fma(fx.math.fma(-q, scale, value), inv, q)
    return fx.minnumf(fx.maxnumf(q, fx.Float32(-FP8_MAX)), fx.Float32(FP8_MAX))


def _quantizer(scale, steps=None):
    # Per-value FP8 quotient: IEEE division, or the reciprocal with steps FMA corrections (rows of _fast_div_ok).
    if steps is None:
        return lambda v: _quant(v, scale)
    inv = fx.Float32(1.0) / scale
    return lambda v: _quant_fast(v, scale, inv, steps)


def _fp8_word_q(q0, q1, q2, q3):
    lo = rocdl.cvt_pk_fp8_f32(T.i32, q0, q1, fx.Int32(0), False)
    packed = fx.Uint32(rocdl.cvt_pk_fp8_f32(T.i32, q2, q3, lo, True))
    mag = packed & fx.Uint32(0x7F7F7F7F)
    # -0 -> +0 (0x80 is NaN in FNUZ): one fix for the four bytes, as magnitude + 0x7F stays below 0x100.
    keep = (mag + fx.Uint32(0x7F7F7F7F)) & fx.Uint32(0x80808080)
    return mag | (packed & keep)


def _store_at(rsrc, value, voffset, soffset, aux=0):
    # One buffer store of value (any width: a dword, an i8) at voffset + soffset.
    rocdl_dialect.RawPtrBufferStoreOp(
        _raw(value), rsrc, fx.Int32(voffset).ir_value(), fx.Int32(soffset).ir_value(),
        aux=ir.IntegerAttr.get(fx.Int32.ir_type, aux),
    )


def _fp8_words_fast(values, quant):
    q = [quant(v) for v in values]
    return Vec.from_elements(
        [
            _fp8_word_q(q[4 * w], q[4 * w + 1], q[4 * w + 2], q[4 * w + 3])
            for w in range_constexpr(len(values) // 4)
        ],
        fx.Uint32,
    )


SYS = 17  # sc0 | sc1 (system scope): stores write through, loads bypass the caches
ERR_REDUCE, ERR_DECODE, ERR_SUM, ERR_ENTRY = 1, 2, 4, 8  # err bit per kernel family
POISON = 1 << 30  # AG flag bit: the owner gave up waiting; the low bits hold the epoch
_EPOCH_BITS = POISON - 1
_LIMIT_SHIFT = 10  # limit unit: 1024 ticks of the 100 MHz timer
LIMIT_TICKS = 1 << _LIMIT_SHIFT
OWN_TILE, OWN_HOME = 0, 1
DESTS = ("ar", "dp")  # result on every rank / on the token's home rank only
WORLDS = (2, 4, 8)  # the ranks the cross-rank kernels take (powers of 2: peer (rank + k) & (WORLD - 1))


def tp_name(base, dest, tail=""):
    """Kernel symbol of a cross-rank kernel, also its last_path label: base, the collective ("_ar" for dest "ar",
    "_rs" for "dp"), tail."""
    assert dest in DESTS and base.startswith("a8w4"), (base, dest)
    return base + ("_rs" if dest == "dp" else "_ar") + tail


def _tiles(M, TT, WORLD, OWNER):
    # (tiles, inbox rows per source rank, home rows, tiles per rank); OWN_HOME tiles each home's rows apart.
    if OWNER == OWN_TILE:
        tiles = (M + (TT - 1)) // TT
        return tiles, (tiles + (WORLD - 1)) // WORLD * TT, None, None
    home = M // WORLD
    tpr = (home + (TT - 1)) // TT
    return tpr * WORLD, tpr * TT, home, tpr


def _when(cond, fn, else_fn=None):
    # Raw scf.if: FlyDSL's AST rewriter does not convert control flow in closures outside the kernel function.
    loc = ir.Location.unknown()
    if_op = scf.IfOp(_raw(cond), [], has_else=else_fn is not None, loc=loc)
    with ir.InsertionPoint(if_op.regions[0].blocks[0]):
        fn()
        scf.YieldOp([], loc=loc)
    if else_fn is not None:
        with ir.InsertionPoint(if_op.regions[1].blocks[0]):
            else_fn()
            scf.YieldOp([], loc=loc)


def _when_int(cond, fn):
    loc = ir.Location.unknown()
    if_op = scf.IfOp(_raw(cond), [fx.Int32.ir_type], has_else=True, loc=loc)
    with ir.InsertionPoint(if_op.regions[0].blocks[0]):
        scf.YieldOp([fx.Int32(fn()).ir_value()], loc=loc)
    with ir.InsertionPoint(if_op.regions[1].blocks[0]):
        scf.YieldOp([fx.Int32(0).ir_value()], loc=loc)
    return fx.Int32(if_op.results[0])


def _loop(lb, ub, step, fn):
    loc = ir.Location.unknown()
    for_op = scf.ForOp(
        fx.Int32(lb).ir_value(),
        fx.Int32(ub).ir_value(),
        fx.Int32(step).ir_value(),
        loc=loc,
    )
    with ir.InsertionPoint(for_op.body):
        fn(fx.Int32(for_op.induction_variable))
        scf.YieldOp([], loc=loc)


def _loop_carry(lb, ub, step, init, fn):
    loc = ir.Location.unknown()
    for_op = scf.ForOp(
        fx.Int32(lb).ir_value(),
        fx.Int32(ub).ir_value(),
        fx.Int32(step).ir_value(),
        [fx.Int32(v).ir_value() for v in init],
        loc=loc,
    )
    with ir.InsertionPoint(for_op.body):
        state = [fx.Int32(v) for v in for_op.inner_iter_args]
        out = fn(fx.Int32(for_op.induction_variable), state)
        scf.YieldOp([fx.Int32(v).ir_value() for v in out], loc=loc)
    return [fx.Int32(v) for v in for_op.results]


def _ballot_any(cond):
    return fx.Int64(rocdl.ballot(T.i64, _raw(cond))) != fx.Int64(0)


def _spin(poll, limit, carry=0, cast=fx.Int32):
    loc = ir.Location.unknown()
    i32 = fx.Int32.ir_type
    n = carry + 1
    start = memrealtime()
    zero = fx.Int32(0).ir_value()
    loop = scf.WhileOp([i32] * n, [zero] * n, loc=loc)
    loop.regions[0].blocks.append(*([i32] * n), arg_locs=[loc] * n)
    loop.regions[1].blocks.append(*([i32] * n), arg_locs=[loc] * n)
    after = loop.regions[1].blocks[0]
    with ir.InsertionPoint(loop.regions[0].blocks[0]):
        pending, values = poll() if carry else (poll(), [])
        elapsed = (memrealtime() - start) >> _LIMIT_SHIFT
        go = pending & (elapsed < fx.Int64(limit))
        scf.ConditionOp(
            _raw(go),
            [pending.select(fx.Int32(1), fx.Int32(0)).ir_value()]
            + [fx.Int32(v).ir_value() for v in values],
            loc=loc,
        )
    with ir.InsertionPoint(after):
        rocdl.s_sleep(2)
        scf.YieldOp(list(after.arguments), loc=loc)
    late = fx.Int32(loop.results[0]) != 0
    if not carry:
        return late
    return late, [cast(loop.results[i]) for i in range(1, n)]


def _report_timeout(cond, p_err, bit):
    _when(cond, lambda: atomic_or_global_at(_address(p_err), bit))


def _wave0_wait(poll, limit, err_rsrc, p_err, lane, wave, bit, gave_up=True):
    def wave0():
        failed = fx.Int32(_load(err_rsrc, 0, 0, 1, aux=SYS)[0]) != 0
        late = _spin(poll, failed.select(fx.Int32(0), limit))
        _report_timeout(late & (lane == 0), p_err, bit)
        return late.select(fx.Int32(1), fx.Int32(0)) if gave_up else fx.Int32(0)

    # Only wave 0 gets the gave-up result; every wave passes the barrier after the wait.
    result = _when_int(wave == 0, wave0)
    gpu.barrier()
    return result


def _flag_peers(flags, words, at):
    # Release: the payload's stores complete (vmcnt 0) and the workgroup meets before words() and any flag.
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    words = words()
    for p, f in enumerate(flags):
        _store(f, words, at(p), SYS)


def _peers_pending(own_flags, slot, want, lane, rank, WORLD):
    peer = (lane < WORLD) & (lane != rank)

    def pending():
        seen = fx.Int32(
            _load_if(own_flags, peer, (slot * WORLD + lane) * 4, 1, aux=SYS)[0]
        )
        return _ballot_any(peer & (seen != want))

    return pending


def _ag_pending(own_flags, ag0, slot, want, p_err, lane, live=None):
    # The owner sets the AG flag of slot to want, or to want | POISON when it gave up (reported here).
    def pending():
        at = (ag0 + slot) * 4
        if live is None:
            seen = fx.Int32(_load(own_flags, at, 0, 1, aux=SYS)[0])
        else:
            seen = fx.Int32(_load_if(own_flags, live, at, 1, aux=SYS)[0])
        report = lane == 0 if live is None else live
        _report_timeout(report & (seen == (want | POISON)), p_err, ERR_REDUCE)
        late = (seen & _EPOCH_BITS) != want
        return _ballot_any(late if live is None else live & late)

    return pending


def _ld64(rsrc, offset, aux=0):
    w = _load(rsrc, offset, 0, 2, aux=aux)
    return _pack64(fx.Uint32(_uniform(w[0])), fx.Uint32(_uniform(w[1])))


def _entry(tab, world, row, p):
    return _ld64(tab, (row * world + p) * 8)


def _route_row(src_base, loc, ok, col2, ROW, aux=0):
    live = loc >= 0 if ok is None else ok & (loc >= 0)
    # One row per descriptor from a 64-bit base: routes may exceed the 2 GiB voffset range.
    row = _rsrc(src_base + fx.Int64(live.select(loc, 0)) * ROW, ROW)
    return _load_if(row, live, col2, 4, aux=aux)


def _lane_rows(src_base, locs, first, n, ok, col2, ROW, aux=0):
    rows = []
    for k in range(first, first + n):
        loc = fx.Int32(
            rocdl.readlane(fx.Int32.ir_type, locs.ir_value(), fx.Int32(k).ir_value())
        )
        rows.append(_route_row(src_base, loc, ok, col2, ROW, aux))
    return rows


def _token_rows(src_base, loc_rsrc, ok, lane, token, col2, TOPK, ROW):
    live = lane < TOPK if ok is None else ok & (lane < TOPK)
    locs = fx.Int32(_load_if(loc_rsrc, live, token * (TOPK * 4) + lane * 4, 1)[0])
    return _lane_rows(src_base, locs, 0, TOPK, ok, col2, ROW)


def _f32_pairs(words):
    values = []
    for word in words:
        values.append((word << 16).bitcast(fx.Float32))
        values.append((word & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32))
    return values


def _sum_bf16(rows, scales=None):
    total = None
    for words, bits in zip(rows, scales or [None] * len(rows)):
        scale = None if bits is None else bits.bitcast(fx.Float32)
        values = _f32_pairs(words)
        if total is None:
            total = values if scale is None else [v * scale for v in values]
        elif scale is None:
            total = [a + b for a, b in zip(total, values)]
        else:
            total = [fx.Float32(fx.fma(v, scale, t)) for v, t in zip(values, total)]
    return [_bf16_pair(total[2 * i], total[2 * i + 1]) for i in range(4)]


def _s_load(p, offset, count=1):
    ptr = rocdl.make_buffer_ptr(fxh._as_ptr(p, fx.Int32))
    return rocdl.s_buffer_load(ptr, offset, count=count)


def _keep(values, reg="s"):
    # Empty asm reading the values (reg: their register class, "s" / "v") pins what computes them here: LLVM would
    # sink it to their first uses (latencies add up).
    operands = [v.ir_value() for v in values]
    llvm.inline_asm(
        None, operands, "", ",".join([reg] * len(operands)), has_side_effects=True
    )


def _pick(values, idx):
    v = values[0]
    for s in range(1, len(values)):
        v = (idx == fx.Int32(s)).select(values[s], v)
    return v


def _home(token, M, WORLD):
    local = M >> (WORLD.bit_length() - 1)
    home = fx.Int32(0)
    for s in range(1, WORLD):
        home = home + (token >= local * s).select(fx.Int32(1), fx.Int32(0))
    return home


_ESIZE = {"bf16": 2, "f32": 4}
_SMALL_SCALE = 2.0**-64


def _lanes_per_row(chunks):
    lanes = 64
    while lanes > 4 and (chunks % lanes or chunks // lanes < 4):
        lanes //= 2
    return lanes


def _buffer_view(p, elem, nbytes=None, size=1):
    view = fx.make_view(fx.recast_iter(elem, fxh._as_ptr(p)), fx.make_layout(size, 1))
    return fx.rocdl.make_buffer_tensor(view, max_size=False, num_records_bytes=nbytes)


def _buffer_rsrc(ptr, nbytes):
    return fx.rocdl.get_buffer_rsrc(fx.get_iter(_buffer_view(ptr, fx.Uint8, nbytes)))


def _markstein(scale):
    # Quotient x / scale by the reciprocal and two corrections: row_quant_fp8's from _SMALL_SCALE up (IEEE division
    # below); every kernel that must match its bits takes it from here.
    y = 1.0 / scale

    def quotient(x):
        q = x * y
        q = fx.Float32(fx.fma(fx.fma(-q, scale, x), y, q))
        return fx.Float32(fx.fma(fx.fma(-q, scale, x), y, q))

    return quotient


def _vstore(rsrc, value, offset, aux=0):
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


def launcher(kernel, grid, block, extra=(), derived=None, attrs=None, packed_fp32=True):
    """The @flyc.jit launcher of a @flyc.kernel. Its parameters: the kernel's runtime ones (Constexpr ones keep their
    defaults) in the kernel's order less those in `derived`, then the Int32 ones named in `extra`, then stream.
    grid(a) and derived {name: f(a)} (evaluated in order) read the arguments by name; attrs: the kernel's value_attrs;
    packed_fp32=False: no packed FP32 VALU (v_pk_* never issues beside an MFMA), as attribute plus compile hint.
    Relies on FlyDSL 0.5.3 internals: the private KernelFunction._sig; @flyc.jit taking the launcher's parameters from
    inspect.signature (honors __signature__) and keeping its attributes through the AST rewrite (replaces __code__ in
    place, else functools.update_wrapper); the trace calling the launcher by keyword. On a FlyDSL upgrade check that
    every kernel still gets the same arguments, grid and block and compiles to the same ISA as on 0.5.3.
    """
    P, sig, derived = inspect.Parameter, kernel._sig.parameters, derived or {}
    names = [n for n, p in sig.items() if p.annotation is not fx.Constexpr]
    assert set(derived) <= set(names), (derived, names)
    params = [sig[n].replace(default=P.empty) for n in names if n not in derived]
    params += [P(n, P.POSITIONAL_OR_KEYWORD, annotation=fx.Int32) for n in extra]
    params.append(P("stream", P.POSITIONAL_OR_KEYWORD, annotation=fx.Stream))

    def value_attrs():
        va = dict(attrs or {})
        if not packed_fp32:
            va["llvm.target_features"] = ir.Attribute.parse(
                '#llvm.target_features<["-packed-fp32-ops"]>'
            )
        return va or None

    def launch(**a):
        for name, f in derived.items():
            a[name] = f(a)
        kernel(**{n: a[n] for n in names}, value_attrs=value_attrs()).launch(
            grid=grid(a), block=block, stream=a["stream"]
        )

    launch.__signature__ = inspect.Signature(params)
    launch = flyc.jit(launch)
    if not packed_fp32:
        launch.compile_hints["target_features"] = "-packed-fp32-ops"
    return launch


@flyc.jit
def sorted_blocks(M, task_num, TOPK, E):
    # Blocks to launch: at most one non-empty sorted block per route when M * TOPK <= E.
    if M * TOPK <= E:
        task_num = M * TOPK
    return task_num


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
        _vstore(scale_rsrc, scale, (sub == 0).select(row * 4, fx.Int32(0x7FFFFFFF)))

        def emit(quotient):
            for c in range_constexpr(steps):
                dwords = []
                for w in range_constexpr(per_chunk // 4):
                    first = c * per_chunk + 4 * w
                    q = [quotient(values[first + i]) for i in range_constexpr(4)]
                    dwords.append(_pack_fp8x4(q))
                offset = out_base + c * (lanes * per_chunk)
                if const_expr(per_chunk == 8):
                    _vstore(out_rsrc, Vec.from_elements(dwords, fx.Uint32), offset)
                else:
                    _vstore(out_rsrc, dwords[0], offset)

        if scale >= fx.Float32(_SMALL_SCALE):
            emit(_markstein(scale))
        else:
            emit(lambda x: x / scale)

    return launcher(
        row_quant_fp8,
        lambda a: ((a["rows"] + rows_per_block - 1) // rows_per_block, 1, 1),
        (256, 1, 1),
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
    fast = _fp8_words_fast(values, _quantizer(scale, 2))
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


def compile_shared_mid(*, I, KP, COLS, E, LANES, SWIGLU_LIMIT=0.0, ACT="swiglu"):
    """Launcher (gate_up, topk_ids, topk_weight, q, scale, loc, rows, base, stream): gate_up BF16 [rows, 2I] (gate, then
    up) -> q FP8 [rows, KP] (columns [I, KP) zero) and scale f32 [rows] of h = ACTS[ACT]'s mid (SwiGLU: SiLU(g) * u,
    with SWIGLU_LIMIT L > 0 g = min(g, L) and u clamped to [-L, L]), quantized as row_quant_fp8 and scaled by the
    shared weight topk_weight[t, -1]; q = scale = 0 for a token without the shared expert (topk_ids[t, 0] < 0 or
    topk_ids[t, -1] != E). Column -1 of loc int32 [rows, COLS]: base + t where live, else -1. LANES lanes per row.
    """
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
    act_clamp, act_fn = ACTS[ACT].clamp, ACTS[ACT].act

    @flyc.kernel(name=ACTS[ACT].kernel_name("a8w4_shared_mid", SWIGLU_LIMIT))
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
                        gate, up = act_clamp(
                            g_bits.bitcast(fx.Float32),
                            u_bits.bitcast(fx.Float32),
                            SWIGLU_LIMIT,
                        )
                        h = act_fn(gate, up)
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

    return launcher(
        a8w4_shared_mid,
        lambda a: ((a["rows"] + ROWS - 1) // ROWS, 1, 1),
        (64 * WAVES, 1, 1),
    )
