# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Stream-tier kernels: the prep (sort + quantize x), Gate/Up a8w4_gateup[_quant]_stream_bmB and Down
a8w4_down_stream_bmB[_tp]. Design: ../kernels.md, 3.1 B, 3.2 B and 3.4 C."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm, scf
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import arith as farith
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw

from . import common_a8w4 as a8w4
from .decode_a8w4 import _fast_div_ok, _fp8_word_q, _quant_fast

_DROP = 0x7FFFFF00  # past every buffer: loads return 0, stores are dropped
_LOG2_EXP1 = -1.4426950408889634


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


def _uniform(value):
    return fx.Int32(rocdl.readfirstlane(fx.Int32.ir_type, fx.Int32(value).ir_value()))


def _atomic_add_bf16x2(address, word):
    pointer = llvm.inttoptr(ir.Type.parse("!llvm.ptr<1>"), fx.Int64(address).ir_value())
    pair = Vec.from_elements([fx.Int32(word)], fx.Int32).bitcast(fx.BFloat16)
    llvm.AtomicRMWOp(
        llvm.AtomicBinOp.fadd,
        pointer,
        _raw(pair),
        llvm.AtomicOrdering.monotonic,
        syncscope="agent",
        alignment=4,
    )


def _if(cond, then_fn, else_fn=None):
    # Raw scf.IfOp: FlyDSL lowers a dynamic if only in the AST of a @flyc.kernel / @flyc.jit function.
    loc = ir.Location.unknown()
    if_op = scf.IfOp(_raw(cond), [], has_else=else_fn is not None, loc=loc)
    with ir.InsertionPoint(if_op.regions[0].blocks[0]):
        then_fn()
        scf.YieldOp([], loc=loc)
    if else_fn is not None:
        if len(if_op.regions[1].blocks) == 0:
            if_op.regions[1].blocks.append(*[])
        with ir.InsertionPoint(if_op.regions[1].blocks[0]):
            else_fn()
            scf.YieldOp([], loc=loc)


def _f32(word):
    return fx.Uint32(word).bitcast(fx.Float32)


def _pack64(lo, hi):
    return Vec.from_elements([lo, hi], fx.Uint32).bitcast(fx.Int64)[0]


def _decode(raw, lut):
    lo, hi = lut
    sign = fx.Uint32(0x80808080)
    mag = fx.Uint32(0x07070707)
    even = ((raw << 4) & sign) | a8w4._perm(hi, lo, raw & mag)
    odd = (raw & sign) | a8w4._perm(hi, lo, (raw >> 4) & mag)
    return _pack64(even, odd)


def _decode_row(raw, lut):
    lo, hi = lut
    sign = fx.Uint32(0x80808080)
    mag = fx.Uint32(0x07070707)
    wide = Vec.from_elements(list(raw), fx.Uint32).bitcast(fx.Uint64)[0]
    right = Vec.from_elements([wide >> 4], fx.Uint64).bitcast(fx.Uint32)
    left = Vec.from_elements([wide << 4], fx.Uint64).bitcast(fx.Uint32)
    ops = []
    for c in range(2):
        r = fx.Uint32(raw[c])
        even = (fx.Uint32(left[c]) & sign) | a8w4._perm(hi, lo, r & mag)
        odd = (r & sign) | a8w4._perm(hi, lo, fx.Uint32(right[c]) & mag)
        ops.append(_pack64(even, odd))
    return ops


def _mfma(a, b, acc):
    return Vec(
        rocdl.mfma_f32_16x16x32_fp8_fp8(
            ir.VectorType.get([4], fx.Float32.ir_type), [a, b, acc, 0, 0, 0]
        )
    )


def _zeros():
    return Vec.filled(4, 0.0, fx.Float32)


def _no_packed_fp32():
    return {
        "llvm.target_features": ir.Attribute.parse(
            '#llvm.target_features<["-packed-fp32-ops"]>'
        )
    }


def _lds(address):
    return llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), fx.Int32(address).ir_value())


def _lds_base(nbytes):
    storage = fx.SharedAllocator().allocate(fx.Array[fx.Int8, nbytes, 16]).peek()
    return fx.Int32(fx.ptrtoint(fx.get_iter(storage.view(fx.make_layout(nbytes, 1)))))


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


_BRACKET = 2.0**-20  # relative bracket of the reciprocal quotient (error < 3 ulp)


def _fp8_bytes(values, scale):
    # Exact bytes: where v * rcp(scale) * (1 -+ _BRACKET) round alike, else the wave redoes IEEE divisions.
    y = fx.Float32(rocdl.rcp(T.f32, _raw(scale)))
    y_lo, y_hi = y * (1.0 - _BRACKET), y * (1.0 + _BRACKET)
    miss = (scale < 2.0**-126) | (scale > 3.0e38) | (scale != scale)  # noqa: PLR0124
    fast = []
    for v in values:
        pair = fx.Uint32(
            rocdl.cvt_pk_fp8_f32(
                T.i32, _clamp240(v * y_lo), _clamp240(v * y_hi), fx.Int32(0), False
            )
        )
        byte = pair & fx.Uint32(0xFF)
        miss = miss | (byte != ((pair >> 8) & fx.Uint32(0xFF)))
        fast.append(byte)
    redo = fx.Int64(rocdl.ballot(T.i64, _raw(miss))) != fx.Int64(0)
    exact = _uniform_if(redo, lambda: [_fp8_raw(v / scale) for v in values], fast)
    return [(b == fx.Uint32(0x80)).select(fx.Uint32(0), b) for b in exact]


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
    return a8w4._perm(words[1], words[0], fx.Uint32(0x07060302))


def _lds_store(address, words):
    words = list(words)
    value = (
        fx.Int32(words[0])
        if len(words) == 1
        else Vec.from_elements(words, fx.Uint32).bitcast(fx.Int32)
    )
    llvm.store(value.ir_value(), _lds(address), alignment=4 * len(words))


def _lds_load4(address):
    return Vec(
        llvm.load(ir.VectorType.get([4], fx.Int32.ir_type), _lds(address), alignment=16)
    ).bitcast(fx.Uint32)


def _lds_load2(address):
    return Vec(
        llvm.load(ir.VectorType.get([2], fx.Int32.ir_type), _lds(address), alignment=8)
    ).bitcast(fx.Uint32)


_LUT_LDS = 16 * 8


def _lut_table(lut_lds, lane):
    # Every wave writes the whole (identical) table and reads its own writes, in order: no barrier.
    d = fx.Uint32((lane & 15) * 8) * fx.Uint32(0x01010101)
    lo = (fx.Uint32(0x6C686080) - d) & fx.Uint32(0xFFFFFF00)
    hi = fx.Uint32(0x7C787470) - d
    _lds_store(lut_lds + (lane & 15) * 8, [lo, hi])


def _lut_at(lut_lds, deltas, j):
    byte = (fx.Uint32(deltas) >> (8 * j)) & fx.Uint32(0xFF)
    pair = Vec(
        llvm.load(
            ir.VectorType.get([2], fx.Int32.ir_type),
            _lds(lut_lds + fx.Int32(byte)),
            alignment=8,
        )
    ).bitcast(fx.Uint32)
    return pair[0], pair[1]


def _lds_barrier():
    # Raw s_waitcnt(lgkmcnt=0) + s_barrier: gpu.barrier's fences would also wait for the weight loads in flight.
    rocdl.s_waitcnt(lgkmcnt=0)
    rocdl.s_barrier()


def _row_scale(peak):
    scale = peak / 240.0
    return (scale == 0.0).select(fx.Float32(1.0), scale)


class _Block:
    def __init__(self, position, token, slot, expert):
        self.position, self.token, self.slot, self.expert = (
            position,
            token,
            slot,
            expert,
        )


def _first(block, subs):
    # A plain function: FlyDSL's AST rewriter treats a method call in a dynamic if as mutating its receiver.
    return _Block(
        block.position[:subs], block.token[:subs], block.slot[:subs], block.expert
    )


def _block_head(
    blk, block_m, M, lane, p_sorted_ids, p_sorted_experts, p_num_valid, rows
):
    # Real rows of an expert precede its padding: the live sub-blocks are a prefix.
    num_valid = _uniform(fx.Int32(_load(_rsrc(_address(p_num_valid), 4), 0, 0, 1)[0]))
    expert = _uniform(
        fx.Int32(
            _load(
                _rsrc(_address(p_sorted_experts), rows // block_m * 4), blk * 4, 0, 1
            )[0]
        )
    )
    sorted_rsrc = _rsrc(_address(p_sorted_ids), rows * 4)
    position = [blk * block_m + 16 * s + (lane & 15) for s in range(block_m // 16)]
    ids = [_load(sorted_rsrc, p * 4, 0, 1)[0] for p in position]
    token = [fx.Int32(i & fx.Uint32(0xFFFFFF)) for i in ids]
    slot = [fx.Int32((i >> 24) & fx.Uint32(0xFF)) for i in ids]
    count = fx.Int32(0)
    for t in token:
        head = fx.Int32(
            rocdl.readlane(fx.Int32.ir_type, t.ir_value(), fx.Int32(0).ir_value())
        )
        count = count + (head < M).select(fx.Int32(1), fx.Int32(0))
    live = (blk * block_m < num_valid).select(count, fx.Int32(0))
    return live, _Block(position, token, slot, expert)


def compile_a8w4_gateup_stream(
    *,
    N,
    K,
    TOPK,
    BLOCK_M,
    G=4,
    W=1,
    PREFETCH=(6, 4),
    QUANT=False,
    SHARE=True,
    E,
    SYNC=1,
    W_AUX=0,
    SWIGLU_LIMIT=0.0,
    ACT_STEPS=1,
    LUT_LDS=True,
    I_REAL=None,
):
    """Streaming Gate/Up launcher (x, w, w_delta, out, sorted_ids, sorted_expert_ids, num_valid_ids, w_scale,
    x_scale, out_scale, M, task_num, stream): per route SiLU(gate) * up (SWIGLU_LIMIT > 0 clamps gate, up) of x FP8
    [M, K], K = H (% 64), N = 2I (gate rows first, I % (16 G W) == 0), BLOCK_M (16 / 32 / 64)-row sorted blocks,
    w / w_delta in the common_a8w4 layout, w_scale f32 [E, N], x_scale f32 [M]. out f32 [M, TOPK, I]; QUANT
    (W = I / (16 G)): out FP8 [M * TOPK, I], out_scale f32 [M * TOPK] as quant_a8w4. I_REAL: real I of zero-padded
    weights (padded channels of out stored as 0). SHARE (W > 1): the block's activations go through an LDS
    ring of 2 * SYNC 64-K steps."""
    I = N // 2
    NB = I // 16 if I_REAL is None else -(-I_REAL // 16)
    PB = I // 16 - NB
    assert 0 <= PB <= NB, f"I_REAL={I_REAL} with I={I}"
    if QUANT:
        W = NB // G
    assert NB % (G * W) == 0, f"I={I} must be a multiple of {16 * G * W}" + (
        "" if I_REAL is None else f" (real blocks: I_REAL={I_REAL})"
    )
    assert K % 64 == 0, f"K={K} must be a multiple of 64"
    assert BLOCK_M in (16, 32, 64), f"BLOCK_M={BLOCK_M} must be 16, 32 or 64"
    KB, KQ = K // 64, a8w4.delta_dwords(K)
    W_BYTES, D_BYTES = a8w4.weight_bytes(N, K), a8w4.delta_bytes(N, K)
    UP = I // 16
    SHARE = SHARE and W > 1
    SLOT = BLOCK_M * 64
    ACT_STEPS = ACT_STEPS if SHARE else 1
    if ACT_STEPS > 1:
        assert (
            ACT_STEPS & (ACT_STEPS - 1) == 0 and KB % ACT_STEPS == 0
        ), f"K={K} with ACT_STEPS={ACT_STEPS}"
        SYNC = ACT_STEPS
        LOADER = ACT_STEPS * SLOT // (64 * W)
        assert (
            LOADER * 64 * W == ACT_STEPS * SLOT
        ), f"BLOCK_M={BLOCK_M}, W={W}: {ACT_STEPS} steps per load"
        LOADERS = W
    else:
        LOADER = max(4, 1 << (-(-SLOT // (64 * W)) - 1).bit_length())
        LOADERS = SLOT // (64 * LOADER)
    assert (
        not SHARE or LOADER in (4, 8, 16) or (ACT_STEPS > 1 and LOADER in (32, 64))
    ), f"BLOCK_M={BLOCK_M} with W={W} waves: {LOADER} bytes per lane"
    assert SYNC <= min(
        PREFETCH
    ), f"SYNC={SYNC}: the activations of step k + SYNC must be in flight at step k"
    RING = 2 * SYNC
    ACT_LDS = RING * SLOT + (64 * LOADER if LOADERS < W else 0) if SHARE else 0

    def silu_mul(S, block, acc, rbs, chan_off, expert, M, p_w_scale, p_x_scale):
        ws_rsrc = _rsrc(_address(p_w_scale) + fx.Int64(expert) * (N * 4), N * 4)
        xs_rsrc = _rsrc(_address(p_x_scale), M * 4)
        x_scale = [_f32(_load(xs_rsrc, t * 4, 0, 1)[0]) for t in block.token]
        channels = [rbs[j] * 16 + chan_off for j in range(G)]
        values = []
        for j in range(G):
            gate_scale = [_f32(v) for v in _load(ws_rsrc, channels[j] * 4, 0, 4)]
            up_scale = [_f32(v) for v in _load(ws_rsrc, (channels[j] + I) * 4, 0, 4)]
            per_sub = []
            for s in range(S):
                gate, up = acc[j][s], acc[G + j][s]
                row = []
                for v in range(4):
                    g = gate[v] * gate_scale[v] * x_scale[s]
                    u = up[v] * up_scale[v] * x_scale[s]
                    g, u = a8w4.swiglu_clamp(g, u, SWIGLU_LIMIT)
                    t = rocdl.exp2(T.f32, _raw(g * _LOG2_EXP1))
                    row.append(fx.Float32((g * rocdl.rcp(T.f32, 1.0 + t)) * u))
                per_sub.append(row)
            values.append(per_sub)
        return channels, values

    def store_f32(S, block, rbs, channels, values, M, p_out):
        out_rsrc = _rsrc(_address(p_out), M * (TOPK * I * 4))
        for j in range(G):
            for s in range(S):
                token = block.token[s]
                offset = ((token * TOPK + block.slot[s]) * I + channels[j]) * 4
                offset = (token < M).select(offset, fx.Int32(_DROP))
                _store(
                    out_rsrc,
                    Vec.from_elements(values[j][s], fx.Float32).bitcast(fx.Uint32),
                    offset,
                )
                if PB:
                    # The owner of real block NB - PB + i zeroes padded block NB + i (the Down reads them as 0).
                    pad = (rbs[j] >= NB - PB).select(offset + PB * 64, fx.Int32(_DROP))
                    _store(out_rsrc, [fx.Uint32(0)] * 4, pad)

    def store_fp8(
        S, block, rbs, channels, values, lane, wave, M, amax_lds, p_out, p_out_scale
    ):
        out_rsrc = _rsrc(_address(p_out), M * (TOPK * I))
        scale_rsrc = _rsrc(_address(p_out_scale), M * (TOPK * 4))
        row_lane = lane & 15
        for s in range(S):
            peak = _lanes_max(
                _abs_bits_max([values[j][s][v] for j in range(G) for v in range(4)]),
                (16, 32),
            )
            llvm.store(
                fx.Int32(peak).ir_value(),
                _lds(amax_lds + ((s * 16 + row_lane) * W + wave) * 4),
                alignment=4,
            )
        gpu.barrier()
        for s in range(S):
            slots = [
                fx.Uint32(
                    llvm.load(
                        fx.Int32.ir_type,
                        _lds(amax_lds + ((s * 16 + row_lane) * W + w) * 4),
                        alignment=4,
                    )
                )
                for w in range(W)
            ]
            peak = slots[0]
            for other in slots[1:]:
                peak = _umax(peak, other)
            scale = _row_scale(peak.bitcast(fx.Float32))
            token = block.token[s]
            route = token * TOPK + block.slot[s]
            live = token < M
            q = _fp8_bytes([values[j][s][v] for j in range(G) for v in range(4)], scale)
            for j in range(G):
                word = _pack_bytes(q[4 * j : 4 * j + 4])
                offset = live.select(route * I + channels[j], fx.Int32(_DROP))
                _store(out_rsrc, [word], offset)
                if PB:
                    pad = (rbs[j] >= NB - PB).select(offset + PB * 16, fx.Int32(_DROP))
                    _store(out_rsrc, [fx.Uint32(0)], pad)
            first = live & (lane < 16) & (wave == 0)
            _store(
                scale_rsrc,
                [scale.bitcast(fx.Uint32)],
                first.select(route * 4, fx.Int32(_DROP)),
            )

    def body(
        S,
        lut_lds,
        act_lds,
        amax_lds,
        block,
        lane,
        wave,
        group,
        M,
        p_x,
        p_w,
        p_d,
        p_out,
        p_w_scale,
        p_x_scale,
        p_out_scale,
    ):
        expert = block.expert
        w_rsrc = _rsrc(_address(p_w) + fx.Int64(expert) * W_BYTES, W_BYTES)
        d_rsrc = _rsrc(_address(p_d) + fx.Int64(expert) * D_BYTES, D_BYTES)
        x_rsrc = _rsrc(_address(p_x), M * K)
        base = (group * W + wave) * G
        rbs = [base + j for j in range(G)]
        up_lane = (lane >> 3) & 1
        w_voff = (
            (lane >> 4) * 128
            + (lane & 7) * 16
            + up_lane * (UP * KB * a8w4.W_BLOCK_BYTES)
        )
        d_voff = (
            (lane >> 5) * 64 + (lane & 7) * 8 + up_lane * (UP * KQ * a8w4.D_BLOCK_BYTES)
        )

        def load_w(kb):
            w = [
                _load(w_rsrc, w_voff, (rb * KB + kb) * a8w4.W_BLOCK_BYTES, 4, W_AUX)
                for rb in rbs
            ]
            d = None
            if kb % 4 == 0:
                d = [
                    _load(
                        d_rsrc,
                        d_voff,
                        (rb * KQ + kb // 4) * a8w4.D_BLOCK_BYTES,
                        2,
                        W_AUX,
                    )
                    for rb in rbs
                ]
            return w, d

        if SHARE and ACT_STEPS > 1:
            span_log2 = (ACT_STEPS * 64).bit_length() - 1
            chunk = min(LOADER, 16)
            parts = []
            for q in range(max(LOADER // 16, 1)):
                idx = ((q * W + wave) * 64 + lane) * chunk
                ld_sub = idx >> (span_log2 + 4)
                ld_row = (idx >> span_log2) & 15
                off = idx & ((1 << span_log2) - 1)
                within = off & 63
                token = block.token[0]
                for s in range(1, S):
                    token = (ld_sub == s).select(block.token[s], token)
                token = fx.Int32(
                    rocdl.ds_bpermute(T.i32, _raw(ld_row * 4), _raw(token))
                )
                ld_voff = (ld_sub < S).select(token * K + off, fx.Int32(_DROP))
                ld_lds = (
                    act_lds
                    + (off >> 6) * SLOT
                    + ld_sub * 1024
                    + ld_row * 64
                    + (((within >> 4) ^ ((ld_row >> 1) & 3)) << 4)
                    + (within & 15)
                )
                parts.append((ld_voff, ld_lds))
            row = lane & 15
            rd_lds = act_lds + row * 64 + (((lane >> 4) ^ ((row >> 1) & 3)) << 4)

            def load_a(kb):
                return [_load(x_rsrc, v, kb * 64, chunk // 4) for v, _ in parts]

            def write_a(kb, loads):
                for (_, address), words in zip(parts, loads):
                    _lds_store(address + (kb % RING) * SLOT, words)

            def read_a(kb):
                xs = [
                    _lds_load4(rd_lds + (kb % RING) * SLOT + s * 1024) for s in range(S)
                ]
                return [(_pack64(x[0], x[1]), _pack64(x[2], x[3])) for x in xs]

        elif SHARE:
            # Ring slot [sub-block][row][64 B], row t's 16-byte chunks XOR-swizzled by (t >> 1) & 3 (writers, readers).
            within = (wave * (64 * LOADER) + lane * LOADER) & 1023
            ld_sub = (wave * (64 * LOADER)) >> 10
            ld_row = within >> 6
            ld_chunk = (within >> 4) & 3
            token = block.token[0]
            for s in range(1, S):
                token = (ld_sub == s).select(block.token[s], token)
            token = fx.Int32(rocdl.ds_bpermute(T.i32, _raw(ld_row * 4), _raw(token)))
            ld_voff = (ld_sub < S).select(token * K + (within & 63), fx.Int32(_DROP))
            ld_lds = (
                act_lds
                + ld_sub * 1024
                + ld_row * 64
                + ((ld_chunk ^ ((ld_row >> 1) & 3)) << 4)
                + (within & 15)
            )
            ld_slots = [ld_lds + p * SLOT for p in range(RING)]
            if LOADERS < W:
                scratch = act_lds + RING * SLOT + lane * LOADER
                ld_slots = [(wave < LOADERS).select(a, scratch) for a in ld_slots]
            row = lane & 15
            rd_lds = act_lds + row * 64 + (((lane >> 4) ^ ((row >> 1) & 3)) << 4)

            def load_a(kb):
                return _load(x_rsrc, ld_voff, kb * 64, LOADER // 4)

            def write_a(kb, words):
                _lds_store(ld_slots[kb % RING], words)

            def read_a(kb):
                xs = [
                    _lds_load4(rd_lds + (kb % RING) * SLOT + s * 1024) for s in range(S)
                ]
                return [(_pack64(x[0], x[1]), _pack64(x[2], x[3])) for x in xs]

        else:
            a_voff = [t * K + (lane >> 4) * 16 for t in block.token]

            def load_a(kb):
                return [_load(x_rsrc, v, kb * 64, 4) for v in a_voff]

            def read_a(kb):
                return None

        # Activations go first in each step: waiting for them never waits for later weights (vmcnt order).
        P = min(PREFETCH[0] if S == 1 else PREFETCH[1], KB)
        if ACT_STEPS > 1:
            acts = {
                kb: load_a(kb) for kb in range(0, min(2 * ACT_STEPS, KB), ACT_STEPS)
            }
        else:
            acts = {kb: load_a(kb) for kb in range(P)}
        stages = [load_w(kb) for kb in range(P)]
        if SHARE:
            for kb in range(0, min(SYNC, KB), ACT_STEPS):
                write_a(kb, acts.pop(kb))
            _lds_barrier()
        acc = [[[_zeros() for _ in range(S)] for _ in range(2)] for _ in rbs]
        deltas = None

        def decode(kb, j, p):
            w, d = stages[kb]
            lut_deltas = (d if d is not None else deltas)[j][p]
            if LUT_LDS:
                lut = _lut_at(lut_lds, lut_deltas, kb % 4)
            else:
                lut = a8w4.fp8_lut(lut_deltas, fx.Uint32((kb % 4) * 0x01010101))
            return _decode_row(w[j][2 * p : 2 * p + 2], lut)

        AHEAD = S == 4 and len(rbs) == 1
        ahead = None
        for kb in range(KB):
            if ACT_STEPS > 1:
                if kb % ACT_STEPS == 0 and kb + 2 * ACT_STEPS < KB:
                    acts[kb + 2 * ACT_STEPS] = load_a(kb + 2 * ACT_STEPS)
                if kb + P < KB:
                    stages.append(load_w(kb + P))
            elif kb + P < KB:
                acts[kb + P] = load_a(kb + P)
                stages.append(load_w(kb + P))
            d = stages[kb][1]
            if d is not None:
                deltas = d
            if AHEAD:
                ops = ahead if kb else [decode(kb, 0, p) for p in range(2)]
                if kb + 1 < KB:
                    ahead = [decode(kb + 1, 0, p) for p in range(2)]
            if SHARE:
                # Step k + SYNC goes into the slot of step k - SYNC, read before the last barrier.
                if ACT_STEPS == 1 and kb + SYNC < KB:
                    write_a(kb + SYNC, acts.pop(kb + SYNC))
                b = read_a(kb)
            else:
                b = [(_pack64(x[0], x[1]), _pack64(x[2], x[3])) for x in acts.pop(kb)]
            for j in range(len(rbs)):
                for p in range(2):
                    row = ops[p] if AHEAD else decode(kb, j, p)
                    for s in range(S):
                        for c in range(2):
                            acc[j][p][s] = _mfma(row[c], b[s][c], acc[j][p][s])
            stages[kb] = None
            if ACT_STEPS > 1 and (kb + 1) % ACT_STEPS == 0 and kb + 1 < KB:
                # The next group goes into the slots of the previous one, read before the last barrier.
                write_a(kb + 1, acts.pop(kb + 1))
            if SHARE and kb + 1 < KB and (kb + 1) % SYNC == 0:
                _lds_barrier()
            if AHEAD:
                for _ in range(4 * S):
                    rocdl.sched_group_barrier(0x008, 1, 0)
                    rocdl.sched_group_barrier(0x002, 3, 0)
            rocdl.sched_barrier(0)

        # MFMA row R of chain p is channel 2(R & 7) + p of the gate (R < 8) or up block; lanes l, l ^ 32 swap halves.
        is_up = lane >= 32
        partner = (lane ^ 32) * 4
        gate_up = [[None] * S for _ in range(2 * G)]
        for j in range(G):
            for s in range(S):
                even, odd = acc[j][0][s], acc[j][1][s]
                vals = [x for v in range(4) for x in (even[v], odd[v])]
                gate, up = [], []
                for k in range(4):
                    keep = is_up.select(vals[4 + k], vals[k])
                    send = is_up.select(vals[k], vals[4 + k])
                    got = fx.Int32(
                        rocdl.ds_bpermute(
                            T.i32, _raw(partner), _raw(send.bitcast(fx.Int32))
                        )
                    ).bitcast(fx.Float32)
                    gate.append(is_up.select(got, keep))
                    up.append(is_up.select(keep, got))
                gate_up[j][s], gate_up[G + j][s] = gate, up
        chan_off = ((lane >> 4) & 1) * 8 + (lane >> 5) * 4
        channels, values = silu_mul(
            S, block, gate_up, rbs, chan_off, expert, M, p_w_scale, p_x_scale
        )
        if QUANT:
            store_fp8(
                S,
                block,
                rbs,
                channels,
                values,
                lane,
                wave,
                M,
                amax_lds,
                p_out,
                p_out_scale,
            )
        else:
            store_f32(S, block, rbs, channels, values, M, p_out)

    @flyc.kernel(
        known_block_size=[64 * W, 1, 1],
        name=a8w4.swiglu_kernel_name("a8w4_gateup_stream", SWIGLU_LIMIT),
    )
    def a8w4_gateup_stream(
        p_x: fx.Pointer,
        p_w: fx.Pointer,
        p_d: fx.Pointer,
        p_out: fx.Pointer,
        p_sorted_ids: fx.Pointer,
        p_sorted_experts: fx.Pointer,
        p_num_valid: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_x_scale: fx.Pointer,
        p_out_scale: fx.Pointer,
        M: fx.Int32,
        rows: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        group = fx.Int32(gpu.block_id("x"))
        blk = fx.Int32(gpu.block_id("y"))
        lut_bytes = _LUT_LDS if LUT_LDS else 0
        lds_bytes = lut_bytes + ACT_LDS + (BLOCK_M * W * 4 if QUANT else 0)
        lds = _lds_base(lds_bytes) if lds_bytes else None
        lut_lds = lds
        if const_expr(LUT_LDS):
            _lut_table(lut_lds, lane)
        act_lds = lds + lut_bytes if SHARE else None
        amax_lds = lds + lut_bytes + ACT_LDS if QUANT else None
        live, block = _block_head(
            blk, BLOCK_M, M, lane, p_sorted_ids, p_sorted_experts, p_num_valid, rows
        )
        for subs in range_constexpr(1, BLOCK_M // 16 + 1):
            if live == subs:
                body(
                    subs,
                    lut_lds,
                    act_lds,
                    amax_lds,
                    _first(block, subs),
                    lane,
                    wave,
                    group,
                    M,
                    p_x,
                    p_w,
                    p_d,
                    p_out,
                    p_w_scale,
                    p_x_scale,
                    p_out_scale,
                )

    @flyc.jit
    def launch(
        p_x: fx.Pointer,
        p_w: fx.Pointer,
        p_d: fx.Pointer,
        p_out: fx.Pointer,
        p_sorted_ids: fx.Pointer,
        p_sorted_experts: fx.Pointer,
        p_num_valid: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_x_scale: fx.Pointer,
        p_out_scale: fx.Pointer,
        M: fx.Int32,
        task_num: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        rows = task_num * BLOCK_M
        if M * TOPK <= E:
            task_num = M * TOPK
        a8w4_gateup_stream(
            p_x,
            p_w,
            p_d,
            p_out,
            p_sorted_ids,
            p_sorted_experts,
            p_num_valid,
            p_w_scale,
            p_x_scale,
            p_out_scale,
            M,
            rows,
        ).launch(grid=(NB // (G * W), task_num, 1), block=(64 * W, 1, 1), stream=stream)

    return launch


# Sorting: 256 routes per piece, 4096 per histogram round, at most 64 sorting workgroups (more pieces each).
_PREP_PIECE = 256
_PREP_ROUND = 4096
_PREP_SORT_WGS = 64


def stream_prep_sizes(M, TOPK, E, BM):
    """(sorting workgroups, sorted-row capacity, block capacity) of compile_stream_prep for M tokens."""
    routes = M * TOPK
    blocks = (routes + min(E, routes) * (BM - 1)) // BM
    pieces = -(-routes // _PREP_PIECE)
    span = max(1, -(-pieces // _PREP_SORT_WGS))
    return -(-pieces // span), blocks * BM, blocks


def _lds_word(address):
    return fx.Int32(llvm.load(fx.Int32.ir_type, _lds(address), alignment=4))


def _lds_put(address, value):
    llvm.store(fx.Int32(value).ir_value(), _lds(address), alignment=4)


def _lds_inc(address):
    return fx.Int32(
        llvm.AtomicRMWOp(
            llvm.AtomicBinOp.add,
            _lds(address),
            fx.Int32(1).ir_value(),
            llvm.AtomicOrdering.monotonic,
            syncscope="workgroup",
            alignment=4,
        ).result
    )


def compile_stream_prep(*, H, TOPK, E, BM, ZERO=False, SHARED=False, QUANT=True):
    """Launcher of the stream / prefill front end (topk_ids int32 [M, TOPK], topk_weight f32 [M, TOPK], x BF16 [M, H],
    sorted_ids, sorted_weights, sorted_expert_ids, num_valid int32 [2], loc_ids int32 [M, TOPK], xq FP8 [M, H], xs f32
    [M], out BF16 [M, H], M, sorting workgroups, rows, stream; stream_prep_sizes): moe_sorting of BM-row blocks in
    aiter's format (token | slot << 24; every route kept, repeated ids too; experts padded to whole blocks with token
    M, weight 0; num_valid = [padded rows, M]; the order within an expert is not deterministic), x quantized per row
    (H % 512 == 0), with ZERO out zeroed. SHARED: the last column is never sorted (loc -1).
    QUANT False: sort only."""
    assert H % 512 == 0, f"H={H} must be a multiple of 512"
    assert BM & (BM - 1) == 0, f"BM={BM} must be a power of two"
    assert QUANT or not ZERO
    chunks = H // 512
    LOG_BM = BM.bit_length() - 1
    EPT = -(-E // 256)  # consecutive experts per thread in the scan
    ES = 256 * EPT
    CNT, BEF, CUR = 0, ES + 64, 2 * (ES + 64)
    WTOT = 3 * (ES + 64)
    ZERO_ROUNDS = -(-2 * (ES + 64) // 256)
    LDS_WORDS = max(WTOT + 4, 256 * ZERO_ROUNDS)

    def round_ids(base, tid, ids_rsrc):
        return [
            w
            for u in range(_PREP_ROUND // 1024)
            for w in _load(ids_rsrc, (base + (tid + 256 * u) * 4) * 4, 0, 4)
        ]

    def count(lds, base, tid, lane, R, start, words, before):
        for u in range(_PREP_ROUND // 1024):
            for v in range(4):
                i = base + (tid + 256 * u) * 4 + v
                e = fx.Int32(words[4 * u + v])
                ok = (i < R) & (e >= 0) & (e < E)
                if const_expr(SHARED):
                    ok = ok & (i % TOPK != TOPK - 1)
                _lds_inc(lds + ok.select(CNT + e, CNT + ES + lane) * 4)
                if before:
                    _lds_inc(
                        lds + (ok & (i < start)).select(BEF + e, BEF + ES + lane) * 4
                    )

    def histogram(lds, base, tid, lane, R, start, words):
        _if(
            base < start,
            lambda: count(lds, base, tid, lane, R, start, words, True),
            lambda: count(lds, base, tid, lane, R, start, words, False),
        )

    def scan(lds, tid, lane, wave):
        counts = [_lds_word(lds + (CNT + tid * EPT + k) * 4) for k in range(EPT)]
        padded = [((c + (BM - 1)) >> LOG_BM) << LOG_BM for c in counts]
        local = padded[0]
        for p in padded[1:]:
            local = local + p
        incl = local
        for d in (1, 2, 4, 8, 16, 32):
            other = fx.Int32(rocdl.ds_bpermute(T.i32, _raw((lane - d) * 4), _raw(incl)))
            incl = incl + (lane >= d).select(other, fx.Int32(0))
        _lds_put(lds + (lane == 63).select(WTOT + wave, CNT + ES + lane) * 4, incl)
        gpu.barrier()
        totals = [_lds_word(lds + (WTOT + w) * 4) for w in range(4)]
        offset = incl - local
        for w in range(3):
            offset = offset + (wave > w).select(totals[w], fx.Int32(0))
        offsets = []
        for k in range(EPT):
            offsets.append(offset)
            offset = offset + padded[k]
            e = tid * EPT + k
            _lds_put(lds + (CUR + e) * 4, offsets[k] + _lds_word(lds + (BEF + e) * 4))
        return counts, padded, offsets, totals[0] + totals[1] + totals[2] + totals[3]

    def scatter(lds, lane, R, i, ids, weights, sid_rsrc, sw_rsrc, loc_rsrc):
        e = fx.Int32(ids)
        ok = (i < R) & (e >= 0) & (e < E)
        if const_expr(SHARED):
            ok = ok & (i % TOPK != TOPK - 1)
        pos = _lds_inc(lds + ok.select(CUR + e, CUR + ES + lane) * 4)
        token = i // TOPK
        row = ok.select(pos * 4, fx.Int32(_DROP))
        _store(sid_rsrc, [fx.Uint32(token | ((i - token * TOPK) << 24))], row)
        _store(sw_rsrc, [fx.Uint32(weights)], row)
        _store(
            loc_rsrc,
            [fx.Uint32(ok.select(pos, fx.Int32(-1)))],
            (i < R).select(i * 4, fx.Int32(_DROP)),
        )

    def quant(q, lane, wave, M, p_x, p_xq, p_xs, p_out):
        row = q * 4 + wave
        live = row < M
        in_rsrc = _rsrc(_address(p_x), M * (H * 2))
        values = []
        for c in range(chunks):
            for word in _load(
                in_rsrc,
                live.select(row * (H * 2) + (c * 64 + lane) * 16, fx.Int32(_DROP)),
                0,
                4,
            ):
                values.append((word << 16).bitcast(fx.Float32))
                values.append((word & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32))
        amax = _lanes_max(_abs_bits_max(values), (32, 16, 8, 4, 2, 1)).bitcast(
            fx.Float32
        )
        scale = _row_scale(amax)
        inv = fx.Float32(1.0) / scale
        quads = [values[k : k + 4] for k in range(0, len(values), 4)]
        fast = [
            _fp8_word_q(*[_quant_fast(v, scale, inv, 1) for v in quad])
            for quad in quads
        ]
        slow = fx.Int64(rocdl.ballot(T.i64, _raw(_fast_div_ok(amax)))) == fx.Int64(0)
        words = _uniform_if(
            slow,
            lambda: [
                _pack_bytes([_fp8_byte(v / scale) for v in quad]) for quad in quads
            ],
            fast,
        )
        out_rsrc = _rsrc(_address(p_xq), M * H)
        zero_rsrc = _rsrc(_address(p_out), M * (H * 2))
        for c in range(chunks):
            _store(
                out_rsrc,
                words[2 * c : 2 * c + 2],
                live.select(row * H + (c * 64 + lane) * 8, fx.Int32(_DROP)),
            )
            if ZERO:
                _store(
                    zero_rsrc,
                    [fx.Uint32(0)] * 4,
                    live.select(row * (H * 2) + (c * 64 + lane) * 16, fx.Int32(_DROP)),
                )
        _store(
            _rsrc(_address(p_xs), M * 4),
            [scale.bitcast(fx.Uint32)],
            (live & (lane == 0)).select(row * 4, fx.Int32(_DROP)),
        )

    @flyc.kernel(known_block_size=[256, 1, 1])
    def a8w4_stream_prep(
        p_ids: fx.Pointer,
        p_w: fx.Pointer,
        p_x: fx.Pointer,
        p_sid: fx.Pointer,
        p_sw: fx.Pointer,
        p_se: fx.Pointer,
        p_nv: fx.Pointer,
        p_loc: fx.Pointer,
        p_xq: fx.Pointer,
        p_xs: fx.Pointer,
        p_out: fx.Pointer,
        M: fx.Int32,
        n_sort: fx.Int32,
        rows: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        wg = fx.Int32(gpu.block_id("x"))
        lds = _lds_base(LDS_WORDS * 4)
        if wg < n_sort:
            R = M * TOPK
            span = ((R + (_PREP_PIECE - 1)) // _PREP_PIECE + n_sort - 1) // n_sort
            start = wg * span * _PREP_PIECE
            ids_rsrc = _rsrc(_address(p_ids), (R * 4 + 15) & -16)
            w_rsrc = _rsrc(_address(p_w), (R * 4 + 15) & -16)
            sid_rsrc = _rsrc(_address(p_sid), rows * 4)
            sw_rsrc = _rsrc(_address(p_sw), rows * 4)
            se_rsrc = _rsrc(_address(p_se), (rows >> LOG_BM) * 4)
            loc_rsrc = _rsrc(_address(p_loc), R * 4)
            first = [
                _load(ids_rsrc, (start + tid) * 4, 0, 1)[0],
                _load(w_rsrc, (start + tid) * 4, 0, 1)[0],
            ]
            for j in range_constexpr(ZERO_ROUNDS):
                _lds_put(lds + (tid + 256 * j) * 4, 0)
            gpu.barrier()
            for base, ids in range(
                fx.Int32(0), R, fx.Int32(_PREP_ROUND), init=round_ids(0, tid, ids_rsrc)
            ):
                ahead = round_ids(fx.Int32(base) + _PREP_ROUND, tid, ids_rsrc)
                histogram(lds, fx.Int32(base), tid, lane, R, start, list(ids))
                counted = yield ahead  # noqa: F841
            gpu.barrier()
            counts, padded, offsets, total = scan(lds, tid, lane, wave)
            gpu.barrier()
            for u, own in range(fx.Int32(0), span, fx.Int32(1), init=first):
                i = start + fx.Int32(u) * _PREP_PIECE + tid
                ahead = (i + _PREP_PIECE) * 4
                following = [
                    _load(ids_rsrc, ahead, 0, 1)[0],
                    _load(w_rsrc, ahead, 0, 1)[0],
                ]
                scatter(lds, lane, R, i, own[0], own[1], sid_rsrc, sw_rsrc, loc_rsrc)
                placed = yield following  # noqa: F841
            for k in range_constexpr(EPT):
                expert = tid * EPT + k
                owned = (expert < E) & (expert - (expert // n_sort) * n_sort == wg)
                b0 = offsets[k] >> LOG_BM
                b1 = b0 + owned.select(padded[k] >> LOG_BM, fx.Int32(0))
                for b in range(b0, b1):
                    _store(se_rsrc, [fx.Uint32(expert)], b * 4)
                p0 = offsets[k] + counts[k]
                p1 = owned.select(offsets[k] + padded[k], p0)
                p4 = (p0 + 3) & -4
                p4 = (p4 < p1).select(p4, p1)
                for p in range(p0, p4):
                    _store(sid_rsrc, [fx.Uint32(M)], p * 4)
                    _store(sw_rsrc, [fx.Uint32(0)], p * 4)
                for p in range(p4, p1, fx.Int32(4)):
                    _store(sid_rsrc, [fx.Uint32(M)] * 4, p * 4)
                    _store(sw_rsrc, [fx.Uint32(0)] * 4, p * 4)
            _store(
                _rsrc(_address(p_nv), 8),
                [fx.Uint32(total), fx.Uint32(M)],
                ((wg == 0) & (tid == 0)).select(fx.Int32(0), fx.Int32(_DROP)),
            )
        else:
            quant(wg - n_sort, lane, wave, M, p_x, p_xq, p_xs, p_out)

    @flyc.jit
    def launch(
        p_ids: fx.Pointer,
        p_w: fx.Pointer,
        p_x: fx.Pointer,
        p_sid: fx.Pointer,
        p_sw: fx.Pointer,
        p_se: fx.Pointer,
        p_nv: fx.Pointer,
        p_loc: fx.Pointer,
        p_xq: fx.Pointer,
        p_xs: fx.Pointer,
        p_out: fx.Pointer,
        M: fx.Int32,
        n_sort: fx.Int32,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        a8w4_stream_prep(
            p_ids,
            p_w,
            p_x,
            p_sid,
            p_sw,
            p_se,
            p_nv,
            p_loc,
            p_xq,
            p_xs,
            p_out,
            M,
            n_sort,
            rows,
        ).launch(
            grid=(n_sort + (M + 3) // 4 if QUANT else n_sort, 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    return launch


# (BLOCK_M, W, K) of the atomic shared Down taking the split layout (_down_layout): one more workgroup per CU.
_LAYOUTS = {(64, 4, 320)}


def _down_layout(K, BLOCK_M, W, SHARE, ATOMIC, LDS_ACTS):
    return (
        bool(SHARE and W > 1 and ATOMIC and not LDS_ACTS)
        and (BLOCK_M, W, K) in _LAYOUTS
    )


def _down_row_bytes(K, K_REAL):
    return K - 32 if K_REAL is not None and K - K_REAL >= 32 else K


def down_stream_lds(K, BLOCK_M, W=1, SHARE=True, R=16, ATOMIC=False, LDS_ACTS=False):
    """LDS bytes of compile_a8w4_down_stream with these arguments."""
    split = _down_layout(K, BLOCK_M, W, SHARE, ATOMIC, LDS_ACTS)
    if not (SHARE and W > 1):
        return _LUT_LDS + W * 1024
    rows = BLOCK_M - 16 if split else BLOCK_M
    return _LUT_LDS + W * R * 64 + rows * (K + 16) + (8 * BLOCK_M if split else 0)


def compile_a8w4_down_stream(
    *,
    N,
    K,
    TOPK,
    BLOCK_M,
    R=16,
    W=1,
    PREFETCH=4,
    SHARE=True,
    E,
    ATOMIC=False,
    LDS_ACTS=False,
    W_AUX=0,
    PIPE=False,
    TP=None,
    K_REAL=None,
):
    """Streaming Down launcher (x, w, w_delta, out, sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids,
    w_scale, x_scale, M, task_num, stream): x FP8 [M, TOPK, K] (K = padded I, % 64), N = H (% 16 R W, R even <= 16),
    w / w_delta common_a8w4, w_scale f32 [E, N], x_scale f32 [M, TOPK]; out BF16 [task_num * BLOCK_M, N] by sorted
    row (padding rows untouched), or ATOMIC: added with BF16x2 atomics into out BF16 [M, N] (zeroed by the caller).
    SHARE (W > 1): the block's rows loaded once into LDS (LDS_ACTS: read from there at every 64-K step). K_REAL: real
    K of a zero-padded K. TP (a DownTP, W == 4): the Down_tp compute role; loc, out, ctr, tab, epoch, err, rank,
    tpq, limit follow task_num."""
    assert K % 64 == 0, f"Down K={K} must be a multiple of 64"
    assert N % (16 * R * W) == 0, f"Down N={N} must be a multiple of {16 * R * W}"
    assert BLOCK_M in (16, 32, 64), f"BLOCK_M={BLOCK_M} must be 16, 32 or 64"
    assert (
        R <= 16
    ), "one 16-byte load per lane stages at most 16 blocks of channel factors"
    assert R % 2 == 0, "the 16-byte weight loads cover pairs of 16-row blocks"
    KB, KQ = K // 64, a8w4.delta_dwords(K)
    KL = _down_row_bytes(K, K_REAL)
    TAIL = KL < K
    assert not TAIL or K - K_REAL < 64, f"K={K} with K_REAL={K_REAL}"
    P = min(PREFETCH, R)
    PAIRS = R // 2
    PP = max(min(P // 2, PAIRS - 1), 1)
    W_BYTES, D_BYTES = a8w4.weight_bytes(N, K), a8w4.delta_bytes(N, K)
    SHARE = SHARE and W > 1
    LATE_SWAP = KQ >= 3 and not SHARE
    REGION = R * 64 if SHARE else 1024
    LDS_ACTS = LDS_ACTS and SHARE
    KP = K + 16  # LDS row stride: 16-byte reads of 16 rows hit distinct banks
    SUBS = BLOCK_M // 16
    SPLIT = _down_layout(K, BLOCK_M, W, SHARE, ATOMIC, LDS_ACTS)
    PIPE = PIPE and PP == 1 and PAIRS >= 2 and KQ > 1
    DA = PP + 1 if PIPE else PP
    ACT_SUBS = SUBS - 1 if SPLIT else SUBS
    ACT_LDS = ACT_SUBS * 16 * KP if SHARE else 0
    PAD_MASK = 16 * (1 << (ACT_SUBS.bit_length() - 1)) - 1
    TABLE = SPLIT
    LDS = _LUT_LDS + W * REGION + ACT_LDS + (8 * BLOCK_M if TABLE else 0)
    assert LDS == down_stream_lds(K, BLOCK_M, W, SHARE, R, ATOMIC, LDS_ACTS)
    assert LDS <= a8w4.LDS_BYTES, f"Down needs {LDS} B of LDS (K={K})"
    LDS_ACTS = LDS_ACTS or SPLIT
    ROUTE_AUX = 0
    if TP is not None:
        GPB = N // TP.NSPLIT // (16 * R * W)
        assert W == 4, "the reduce / owner workgroups of TP run four waves"
        assert GPB * TP.NSPLIT * 16 * R * W == N, (N, TP.NSPLIT, R, W)
        assert TP.COPY == int(ATOMIC) and TP.H == N, TP
        assert TP.COPY or TP.TOPK in (TOPK, TOPK + 1), (TP.TOPK, TOPK)
        assert not (TP.PRO or TP.LAS or TP.WPE), TP
        ROUTE_AUX = TP.ROUTE_AUX

    def _tail_act(x_rsrc, r, lane):
        x = _load(
            x_rsrc, r * K + ((lane >> 4) & 1) * 16 + (lane >> 5) * 8, (KB - 1) * 64, 2
        )
        return _pack64(x[0], x[1])

    def body(
        S,
        lut_lds,
        scale_lds,
        act_lds,
        block,
        lane,
        wave,
        group,
        M,
        rows,
        p_x,
        p_w,
        p_d,
        p_out,
        p_sorted_weights,
        p_w_scale,
        p_x_scale,
    ):
        expert = block.expert
        w_rsrc = _rsrc(_address(p_w) + fx.Int64(expert) * W_BYTES, W_BYTES)
        d_rsrc = _rsrc(_address(p_d) + fx.Int64(expert) * D_BYTES, D_BYTES)
        ws_rsrc = _rsrc(_address(p_w_scale) + fx.Int64(expert) * (N * 4), N * 4)
        x_rsrc = _rsrc(_address(p_x), M * (TOPK * K))
        xs_rsrc = _rsrc(_address(p_x_scale), M * (TOPK * 4))
        sw_rsrc = _rsrc(_address(p_sorted_weights), rows * 4)
        out_rsrc = _rsrc(_address(p_out), rows * (N * 2))
        rb0 = (group * W + wave) * R
        second = (lane >> 3) & 1
        w_voff = (
            (lane >> 4) * 128 + (lane & 7) * 16 + second * (KB * a8w4.W_BLOCK_BYTES)
        )
        d_voff = (lane >> 5) * 64 + (lane & 7) * 8 + second * (KQ * a8w4.D_BLOCK_BYTES)
        # Lanes 16b + i and 16(b ^ 1) + i share delta dwords: one load serves two K groups, swapped across 16 lanes.
        odd = (lane >> 4) & 1
        d_voff_pair = d_voff + odd * a8w4.D_BLOCK_BYTES
        if TAIL:
            w_voff_tail = w_voff - (lane >> 5) * 256
            hi_half = lane >= 32

        def load_w(u, kb):
            return _load(
                w_rsrc,
                w_voff_tail if TAIL and kb == KB - 1 else w_voff,
                ((rb0 + 2 * u) * KB + kb) * a8w4.W_BLOCK_BYTES,
                4,
                W_AUX,
            )

        def load_d(u):
            return [
                _load(
                    d_rsrc,
                    d_voff_pair if q + 1 < KQ else d_voff,
                    ((rb0 + 2 * u) * KQ + q) * a8w4.D_BLOCK_BYTES,
                    2,
                    W_AUX,
                )
                for q in range(0, KQ, 2)
            ]

        def resolve(loads):
            groups = []
            for i, words in enumerate(loads):
                if 2 * i + 1 < KQ:
                    other = [
                        fx.Float32(word.bitcast(fx.Float32))
                        .shuffle_xor(16, 64)
                        .bitcast(fx.Uint32)
                        for word in words
                    ]
                    groups.append(
                        [(odd == 0).select(w, o) for w, o in zip(words, other)]
                    )
                    groups.append(
                        [(odd == 0).select(o, w) for w, o in zip(words, other)]
                    )
                else:
                    groups.append(list(words))
            if TAIL:
                last = groups[KQ - 1]
                other = [
                    fx.Float32(word.bitcast(fx.Float32))
                    .shuffle_xor(32, 64)
                    .bitcast(fx.Uint32)
                    for word in last
                ]
                groups.append([hi_half.select(o, w) for w, o in zip(last, other)])
            return groups

        route = [t * TOPK + s for t, s in zip(block.token, block.slot)]
        region = scale_lds + wave * REGION
        if SHARE:
            # Activation rows go before the weights: waiting for them never waits for weights (vmcnt order).
            chunks = KL // 16
            LS = min(S, ACT_SUBS)
            total = LS * 16 * chunks
            pending = []
            for j in range(-(-total // (W * 64))):
                i = wave * 64 + lane + j * (W * 64)
                sub = i // (16 * chunks)
                row = (i // chunks) & 15
                chunk = i - (i // chunks) * chunks
                src = fx.Int32(0)
                for s in range(LS):
                    other = fx.Int32(
                        rocdl.ds_bpermute(T.i32, _raw(row * 4), _raw(route[s]))
                    )
                    src = (sub == s).select(other, src)
                live = i < total
                words = _load(
                    x_rsrc, live.select(src * K + chunk * 16, fx.Int32(_DROP)), 0, 4
                )
                # A lane past the rows writes into the unread 16 bytes at the end of a row (stride KP = K + 16).
                pad = act_lds + ((wave * 64 + lane) & PAD_MASK) * KP + K
                pending.append(
                    (
                        live.select(
                            act_lds + sub * (16 * KP) + row * KP + chunk * 16, pad
                        ),
                        words,
                    )
                )
        extra = []
        for r in route[ACT_SUBS:]:
            words = [
                _load(x_rsrc, r * K + (lane >> 4) * 16, kb * 64, 4)
                for kb in range(KB - int(TAIL))
            ]
            extra.append([(_pack64(x[0], x[1]), _pack64(x[2], x[3])) for x in words])
            if TAIL:
                extra[-1].append(_tail_act(x_rsrc, r, lane))
        row_scale = []
        for r, p in zip(route, block.position):
            a_scale = _f32(_load(xs_rsrc, r * 4, 0, 1)[0])
            row_scale.append(a_scale * _f32(_load(sw_rsrc, p * 4, 0, 1)[0]))
        if TABLE:
            table = act_lds + ACT_LDS
            for s, (token, scale) in enumerate(zip(block.token, row_scale)):
                row = table + (s * 16 + (lane & 15)) * 4
                _lds_store(row, [(token < M).select(token * (2 * N), fx.Int32(-1))])
                _lds_store(row + BLOCK_M * 4, [scale.bitcast(fx.Uint32)])
        factors = _load(
            ws_rsrc,
            (lane * 16 < R * 64).select(rb0 * 64 + lane * 16, fx.Int32(_DROP)),
            0,
            4,
        )
        delta_loads = {u: load_d(u) for u in range(DA)} if PIPE else {}
        weights = {u: [load_w(u, kb) for kb in range(KB)] for u in range(PP)}
        if not PIPE:
            delta_loads = {u: load_d(u) for u in range(PP)}
        factor_slot = region + lane * 16
        if SHARE:
            factor_slot = (lane * 16 < R * 64).select(
                factor_slot, act_lds + ((wave * 64 + lane) & PAD_MASK) * KP + K
            )
        llvm.store(
            Vec.from_elements(factors, fx.Uint32).bitcast(fx.Int32).ir_value(),
            _lds(factor_slot),
            alignment=16,
        )
        acts = []
        if SHARE:
            for address, words in pending:
                _lds_store(address, words)
            _lds_barrier()
            act_rd = act_lds + (lane & 15) * KP + (lane >> 4) * 16
            if TAIL:
                act_rd_tail = act_rd - (lane >> 5) * 24

            def read_act(s, kb):
                if TAIL and kb == KB - 1:
                    x = _lds_load2(act_rd_tail + s * (16 * KP) + kb * 64)
                    return _pack64(x[0], x[1])
                x = _lds_load4(act_rd + s * (16 * KP) + kb * 64)
                return _pack64(x[0], x[1]), _pack64(x[2], x[3])

            if not LDS_ACTS:
                acts = [[read_act(s, kb) for kb in range(KB)] for s in range(S)]
        else:
            for r in route:
                words = [
                    _load(x_rsrc, r * K + (lane >> 4) * 16, kb * 64, 4)
                    for kb in range(KB - int(TAIL))
                ]
                acts.append([(_pack64(x[0], x[1]), _pack64(x[2], x[3])) for x in words])
                if TAIL:
                    acts[-1].append(_tail_act(x_rsrc, r, lane))
        if ATOMIC:
            src = [((lane >> 4) * 4 + v) * 4 for v in range(4)]
            lane_bytes = (rb0 * 16 + (lane & 15) * 2) * 2

            def rows_of(s):
                at = table + (s * 16 + (lane >> 4) * 4) * 4
                offs = _lds_load4(at)
                facs = _lds_load4(at + BLOCK_M * 4)
                return (
                    [fx.Int32(offs[v]) + lane_bytes for v in range(4)],
                    [_f32(facs[v]) for v in range(4)],
                )

            row_off, row_factor = [], []
            for s in range(0 if TABLE else S):
                token = block.token[s]
                own = (token < M).select(token * (2 * N), fx.Int32(-1))
                row_off.append(
                    [
                        fx.Int32(rocdl.ds_bpermute(T.i32, _raw(src[v]), _raw(own)))
                        + lane_bytes
                        for v in range(4)
                    ]
                )
                row_factor.append(
                    [
                        fx.Uint32(
                            rocdl.ds_bpermute(
                                T.i32,
                                _raw(src[v]),
                                _raw(row_scale[s].bitcast(fx.Uint32)),
                            )
                        ).bitcast(fx.Float32)
                        for v in range(4)
                    ]
                )
            full = [
                fx.Int32(
                    rocdl.readlane(
                        fx.Int32.ir_type, t.ir_value(), fx.Int32(15).ir_value()
                    )
                )
                < M
                for t in block.token
            ]
            out_base = _address(p_out)
        deltas = {0: resolve(delta_loads.pop(0))}
        for u in range(PAIRS):
            ahead = u + PP < PAIRS
            if u + DA < PAIRS:
                delta_loads[u + DA] = load_d(u + DA)
            if ahead:
                weights[u + PP] = []
            if u + 1 < PAIRS and not LATE_SWAP:
                deltas[u + 1] = resolve(delta_loads.pop(u + 1))
            w = weights.pop(u)
            d = deltas.pop(u)
            # Chains [p][c] (row p, MMA c of a 64-K block), summed at the end, keep the unpaired bits; ATOMIC: [p][0].
            acc = [
                [[_zeros() for _ in range(S)] for _ in range(1 if ATOMIC else 2)]
                for _ in range(2)
            ]
            for kb in range(KB):
                if ahead:
                    weights[u + PP].append(load_w(u + PP, kb))
                wk = w[kb]
                b = (
                    [read_act(s, kb) for s in range(min(S, ACT_SUBS))]
                    + [x[kb] for x in extra]
                    if LDS_ACTS
                    else [acts[s][kb] for s in range(S)]
                )
                if TAIL and kb == KB - 1:
                    for p in range(2):
                        lut = _lut_at(lut_lds, d[KQ][p], kb % 4)
                        op = _decode(hi_half.select(wk[2 * p + 1], wk[2 * p]), lut)
                        for s in range(S):
                            if ATOMIC:
                                acc[p][0][s] = _mfma(b[s], op, acc[p][0][s])
                            else:
                                acc[p][0][s] = _mfma(op, b[s], acc[p][0][s])
                    continue
                if ATOMIC:
                    ops = [
                        _decode_row(
                            wk[2 * p : 2 * p + 2],
                            _lut_at(lut_lds, d[kb // 4][p], kb % 4),
                        )
                        for p in range(2)
                    ]
                    for c in range(2):
                        for p in range(2):
                            for s in range(S):
                                acc[p][0][s] = _mfma(b[s][c], ops[p][c], acc[p][0][s])
                    continue
                for p in range(2):
                    lut = _lut_at(lut_lds, d[kb // 4][p], kb % 4)
                    ops = _decode_row(wk[2 * p : 2 * p + 2], lut)
                    for c in range(2):
                        for s in range(S):
                            acc[p][c][s] = _mfma(ops[c], b[s][c], acc[p][c][s])
            if u + 1 < PAIRS and LATE_SWAP:
                deltas[u + 1] = resolve(delta_loads.pop(u + 1))
            if ATOMIC:
                ws = Vec(
                    llvm.load(
                        ir.VectorType.get([2], fx.Float32.ir_type),
                        _lds(region + (u * 32 + (lane & 15) * 2) * 4),
                        alignment=8,
                    )
                )

                def add_rows(s, predicated, u=u, ws=ws, acc=acc):
                    offs, facs = rows_of(s) if TABLE else (row_off[s], row_factor[s])
                    for v in range(4):
                        pair = (
                            Vec.from_elements(
                                [acc[0][0][s][v], acc[1][0][s][v]], fx.Float32
                            )
                            * ws
                        )
                        pair = pair * Vec.from_elements([facs[v], facs[v]], fx.Float32)
                        word = _bf16_pair(pair[0], pair[1])
                        address = out_base + fx.Int64(fx.Uint32(offs[v])) + u * 64

                        def add(address=address, word=word):
                            _atomic_add_bf16x2(address, word)

                        if predicated:
                            _if(offs[v] >= lane_bytes, add)
                        else:
                            add()

                for s in range(S):
                    _if(
                        full[s],
                        lambda s=s: add_rows(s, False),
                        lambda s=s: add_rows(s, True),
                    )
                rocdl.sched_barrier(0)
                continue
            ws = [
                Vec(
                    llvm.load(
                        ir.VectorType.get([4], fx.Float32.ir_type),
                        _lds(region + (u * 32 + (lane >> 4) * 8 + 4 * h) * 4),
                        alignment=16,
                    )
                )
                for h in range(2)
            ]
            channel = (rb0 + 2 * u) * 16 + (lane >> 4) * 8
            for s in range(S):
                values = []
                for v in range(4):
                    for p in range(2):
                        total = acc[p][0][s][v] + acc[p][1][s][v]
                        values.append(
                            (total * ws[v // 2][2 * (v % 2) + p]) * row_scale[s]
                        )
                offset = (block.position[s] * N + channel) * 2
                offset = (block.token[s] < M).select(offset, fx.Int32(_DROP))
                _store(
                    out_rsrc,
                    [_bf16_pair(values[2 * v], values[2 * v + 1]) for v in range(4)],
                    offset,
                    ROUTE_AUX,
                )
            rocdl.sched_barrier(0)

    def run(subs, lut_lds, scale_lds, act_lds, block, lane, *rest):
        body(subs, lut_lds, scale_lds, act_lds, _first(block, subs), lane, *rest)

    @flyc.kernel(known_block_size=[64 * W, 1, 1])
    def a8w4_down_stream(
        p_x: fx.Pointer,
        p_w: fx.Pointer,
        p_d: fx.Pointer,
        p_out: fx.Pointer,
        p_sorted_ids: fx.Pointer,
        p_sorted_weights: fx.Pointer,
        p_sorted_experts: fx.Pointer,
        p_num_valid: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_x_scale: fx.Pointer,
        M: fx.Int32,
        rows: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        group = fx.Int32(gpu.block_id("x"))
        blk = fx.Int32(gpu.block_id("y"))
        lut_lds = _lds_base(LDS)
        scale_lds = lut_lds + _LUT_LDS
        _lut_table(lut_lds, lane)
        act_lds = scale_lds + W * REGION
        live, block = _block_head(
            blk, BLOCK_M, M, lane, p_sorted_ids, p_sorted_experts, p_num_valid, rows
        )
        for subs in range_constexpr(1, BLOCK_M // 16 + 1):
            if live == subs:
                run(
                    subs,
                    lut_lds,
                    scale_lds,
                    act_lds,
                    block,
                    lane,
                    wave,
                    group,
                    M,
                    rows,
                    p_x,
                    p_w,
                    p_d,
                    p_out,
                    p_sorted_weights,
                    p_w_scale,
                    p_x_scale,
                )

    @flyc.jit
    def launch(
        p_x: fx.Pointer,
        p_w: fx.Pointer,
        p_d: fx.Pointer,
        p_out: fx.Pointer,
        p_sorted_ids: fx.Pointer,
        p_sorted_weights: fx.Pointer,
        p_sorted_experts: fx.Pointer,
        p_num_valid: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_x_scale: fx.Pointer,
        M: fx.Int32,
        task_num: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        rows = task_num * BLOCK_M
        if M * TOPK <= E:
            task_num = M * TOPK
        a8w4_down_stream(
            p_x,
            p_w,
            p_d,
            p_out,
            p_sorted_ids,
            p_sorted_weights,
            p_sorted_experts,
            p_num_valid,
            p_w_scale,
            p_x_scale,
            M,
            rows,
            value_attrs=_no_packed_fp32(),
        ).launch(
            grid=(N // (16 * R * W), task_num, 1), block=(64 * W, 1, 1), stream=stream
        )

    launch.compile_hints["target_features"] = "-packed-fp32-ops"
    if TP is None:
        return launch

    @flyc.kernel(known_block_size=[64 * W, 1, 1], name=TP.down_name("stream", BLOCK_M))
    def a8w4_down_stream_tp(
        p_x: fx.Pointer,
        p_w: fx.Pointer,
        p_d: fx.Pointer,
        p_out: fx.Pointer,
        p_sorted_ids: fx.Pointer,
        p_sorted_weights: fx.Pointer,
        p_sorted_experts: fx.Pointer,
        p_num_valid: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_x_scale: fx.Pointer,
        M: fx.Int32,
        rows: fx.Int32,
        p_loc: fx.Pointer,
        p_final: fx.Pointer,
        p_ctr: fx.Pointer,
        p_tab: fx.Pointer,
        p_epoch: fx.Pointer,
        p_err: fx.Pointer,
        rank: fx.Int32,
        tpq: fx.Int32,
        limit: fx.Int32,
        task_pad: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        role, idx, part = TP.roles(fx.Int32(gpu.block_id("x")), task_pad)
        blk = idx // GPB
        group = part * GPB + (idx - blk * GPB)
        lut_lds = _lds_base(LDS)
        scale_lds = lut_lds + _LUT_LDS
        _lut_table(lut_lds, lane)
        act_lds = scale_lds + W * REGION
        live, block = _block_head(
            blk, BLOCK_M, M, lane, p_sorted_ids, p_sorted_experts, p_num_valid, rows
        )
        # Role 0: compute (down_tp.ROLE_COMPUTE).
        live = (role == 0).select(live, fx.Int32(0))
        for subs in range_constexpr(1, BLOCK_M // 16 + 1):
            if live == subs:
                run(
                    subs,
                    lut_lds,
                    scale_lds,
                    act_lds,
                    block,
                    lane,
                    wave,
                    group,
                    M,
                    rows,
                    p_x,
                    p_w,
                    p_d,
                    p_out,
                    p_sorted_weights,
                    p_w_scale,
                    p_x_scale,
                )
        TP.finish(
            role,
            idx,
            part,
            TP.args(
                p_loc=p_loc,
                p_routes=p_out,
                p_out=p_final,
                p_ctr=p_ctr,
                p_tab=p_tab,
                p_epoch=p_epoch,
                p_err=p_err,
                M=M,
                rank=rank,
                tpq=tpq,
                limit=limit,
                task_pad=task_pad,
            ),
        )

    @flyc.jit
    def launch_tp(
        p_x: fx.Pointer,
        p_w: fx.Pointer,
        p_d: fx.Pointer,
        p_out: fx.Pointer,
        p_sorted_ids: fx.Pointer,
        p_sorted_weights: fx.Pointer,
        p_sorted_experts: fx.Pointer,
        p_num_valid: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_x_scale: fx.Pointer,
        M: fx.Int32,
        task_num: fx.Int32,
        p_loc: fx.Pointer,
        p_final: fx.Pointer,
        p_ctr: fx.Pointer,
        p_tab: fx.Pointer,
        p_epoch: fx.Pointer,
        p_err: fx.Pointer,
        rank: fx.Int32,
        tpq: fx.Int32,
        limit: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        rows = task_num * BLOCK_M
        if M * TOPK <= E:
            task_num = M * TOPK
        # Compute workgroups per column block: whole XCD rounds (the block bases stay multiples of the XCD count).
        task_pad = (task_num * GPB + (a8w4.XCDS - 1)) // a8w4.XCDS * a8w4.XCDS
        a8w4_down_stream_tp(
            p_x,
            p_w,
            p_d,
            p_out,
            p_sorted_ids,
            p_sorted_weights,
            p_sorted_experts,
            p_num_valid,
            p_w_scale,
            p_x_scale,
            M,
            rows,
            p_loc,
            p_final,
            p_ctr,
            p_tab,
            p_epoch,
            p_err,
            rank,
            tpq,
            limit,
            task_pad,
            value_attrs=_no_packed_fp32(),
        ).launch(grid=(TP.grid(task_pad), 1, 1), block=(64 * W, 1, 1), stream=stream)

    launch_tp.compile_hints["target_features"] = "-packed-fp32-ops"
    return launch_tp
