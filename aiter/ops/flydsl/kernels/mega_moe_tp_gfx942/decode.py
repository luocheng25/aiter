# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Decode-tier kernels (#1-#3), design in kernels.md 3.2 A, 3.3, 3.4 A-B, 3.5 A and 2.2: Gate/Up a8w4_gateup_decode,
a8w4_row_quant and the Down a8w4_down_decode[_pq][_mixed]_tp[_rs]."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw

from ..communication_ops_utils import (
    load_i32_global_system,
    store_i32_global_system_monotonic,
)
from ..moe_gemm_2stage.gfx9_fp8 import common as fxh
from .common import (
    _LOG2E,
    D_BLOCK_BYTES,
    DESTS,
    ERR_DECODE,
    LDS_BYTES,
    MAX_DELTA,
    W_BLOCK_BYTES,
    _abs_max,
    _address,
    _ballot_any,
    _decode,
    _fast_div_ok,
    _fp8_pair,
    _fp8_word_q,
    _fp8_words,
    _fp8_words_fast,
    _global_ptr,
    _home,
    _keep,
    _load,
    _pack64,
    _perm,
    _pick,
    _quant,
    _quant_fast,
    _report_timeout,
    _row_scale,
    _rsrc,
    _s_load,
    _spin,
    _wave_max,
    _when,
    delta_bytes,
    delta_dwords,
    expert_bytes,
    load_dwordx2,
    swiglu_clamp,
    swiglu_kernel_name,
    tp_name,
    weight_bytes,
)

_LUT_BYTES = 8 * (MAX_DELTA + 1)


GATEUP_PREFETCH_PAIRS = 6


DOWN_PQ_PREFETCH_BLOCKS = 6  # issued before staging the rows; then one per block used


def _down_pq_waves(TOPK):
    return min((TOPK + 1) // 2, 3)


def _down_pq_fits(K, TOPK, WAVES):
    rows = 2 * WAVES * (((TOPK + 1) // 2 + WAVES - 1) // WAVES)
    lds = (rows + 1) * K + WAVES * 32 * 4
    return K % 64 == 0 and K // 16 <= 64 * WAVES and lds + _LUT_BYTES <= LDS_BYTES


def _lds_ptr(base, byte_off, elem, align):
    p = fx.add_offset(base, fx.make_int_tuple(byte_off))
    return fx.recast_iter(
        fx.PointerType.get(elem.ir_type, fx.AddressSpace.Shared, align), p
    )


def _lds_load(base, byte_off, elem, n, align):
    return fx.ptr_load(
        _lds_ptr(base, byte_off, elem, align), result_type=Vec.make_type(n, elem)
    )


def _lds_store(base, byte_off, vec, elem, align):
    fx.ptr_store(vec, _lds_ptr(base, byte_off, elem, align))


def _tree_sum(values):
    if len(values) == 1:
        return values[0]
    half = (len(values) + 1) // 2
    return _tree_sum(values[:half]) + _tree_sum(values[half:])


@flyc.jit
def _lut_table_init(base, tid):
    if tid <= MAX_DELTA:
        d = fx.Uint32(tid * 8) * fx.Uint32(0x01010101)
        lo = (fx.Uint32(0x6C686080) - d) & fx.Uint32(0xFFFFFF00)
        hi = fx.Uint32(0x7C787470) - d
        _lds_store(base, tid * 8, Vec.from_elements([lo, hi], fx.Uint32), fx.Uint32, 8)


def _lut_at(base, deltas, shift):
    d = (fx.Uint32(deltas) >> shift) & fx.Uint32(0xFF)
    pair = _lds_load(base, fx.Int32(d), fx.Uint32, 2, 8)
    return pair[0], pair[1]


def _load_dwordx4(buffer, voffset_bytes, soffset_bytes):
    packet = fxh.BufferTensor(fx.make_view(fx.get_iter(buffer), fx.make_layout(16, 1)))
    return packet.load(
        voffset_bytes=voffset_bytes, soffset_bytes=soffset_bytes
    ).bitcast(fx.Uint32)


def _all_bytes(p, unit):
    # The range ends unit bytes below 2**32: a masked route's 32-bit offsets (expert -1) read 0 without memory access.
    return fx.rocdl.make_buffer_tensor(
        fx.make_view(fx.recast_iter(fx.Uint8, fxh._as_ptr(p)), fx.make_layout(1, 1)),
        max_size=False,
        num_records_bytes=(1 << 32) - unit,
    )


def _decode_block(raw, lut):
    lo, hi = lut
    sign = fx.Uint32(0x80808080)
    mag = fx.Uint32(0x07070707)
    wide = Vec(raw).bitcast(fx.Uint64)[0]
    right = Vec.from_elements([wide >> 4], fx.Uint64).bitcast(fx.Uint32)
    left = Vec.from_elements([wide << 4], fx.Uint64).bitcast(fx.Uint32)
    ops = []
    for c in range_constexpr(2):
        r = fx.Uint32(raw[c])
        even = (fx.Uint32(left[c]) & sign) | _perm(hi, lo, r & mag)
        odd = (r & sign) | _perm(hi, lo, fx.Uint32(right[c]) & mag)
        ops.append(Vec.from_elements([even, odd], fx.Uint32).bitcast(fx.Int64)[0])
    return ops


def _mfma(a, b, acc):
    return fx.rocdl.mfma_f32_16x16x32_fp8_fp8(T.f32x4, [a, b, acc, 0, 0, 0])


def _wave_index(tid):
    return fx.Int32(rocdl.readfirstlane(T.i32, _raw(tid // 64)))


def _row_block_pair_offsets(lane, KB, KQ):
    n = lane % 16
    half = n // 8
    pair = n % 8
    w = half * (KB * W_BLOCK_BYTES) + (lane // 16) * 128 + pair * 16
    d = half * (KQ * D_BLOCK_BYTES) + (lane // 32) * 64 + pair * 8
    s = half * 64 + pair * 8
    return fx.Int32(w), fx.Int32(d), fx.Int32(s)


def _row_block_pair_mfmas(xop, raw, deltas, lut_base, shift, accs):
    ops = [
        _decode_block(
            Vec.from_elements([raw[2 * h], raw[2 * h + 1]], fx.Uint32),
            _lut_at(lut_base, deltas[h], shift),
        )
        for h in range_constexpr(2)
    ]
    for c in range_constexpr(2):
        for h in range_constexpr(2):
            accs[h] = _mfma(xop[c], ops[h][c], accs[h])
    return accs


def _pair_channel(lane, h):
    return (lane // 8) * 16 + (lane % 8) * 2 + h


def down_decode_pq_prefetch(K, TOPK, WAVES):
    ROUNDS = ((TOPK + 1) // 2 + WAVES - 1) // WAVES
    return min(ROUNDS * (K // 64), DOWN_PQ_PREFETCH_BLOCKS)


def _decode_tail(K, K_REAL):
    if K_REAL is None or K - K_REAL < 32:
        return False
    assert K - K_REAL < 64, f"K={K} with K_REAL={K_REAL}"
    return True


def _tail_deltas(pair, hi, xor):
    out = []
    for h in range_constexpr(2):
        own = fx.Uint32(pair[h])
        other = (
            fx.Float32(own.bitcast(fx.Float32)).shuffle_xor(xor, 64).bitcast(fx.Uint32)
        )
        out.append(hi.select(other, own))
    return out


def _tail_mfmas(xop, raw, deltas, hi, lut_base, shift, accs):
    for h in range_constexpr(2):
        word = hi.select(fx.Uint32(raw[2 * h + 1]), fx.Uint32(raw[2 * h]))
        op = _decode(fx.Uint32(word), _lut_at(lut_base, deltas[h], shift))
        accs[h] = _mfma(xop, op, accs[h])
    return accs


def down_decode_pq_storage(K, TOPK, WAVES, MIXED=False):
    PAIRS = (TOPK - MIXED + 1) // 2
    ROUNDS = (PAIRS + WAVES - MIXED - 1) // (WAVES - MIXED)
    ROWS = 2 * (WAVES - MIXED) * ROUNDS + MIXED

    @fx.struct
    class SharedStorage:
        mq: fx.Array[fx.Uint8, (ROWS + 1) * K, 16]
        part: fx.Array[fx.Float32, WAVES * 32, 16]
        lut: fx.Array[fx.Uint8, _LUT_BYTES, 16]

    return SharedStorage


def down_decode_pq_mixed_fits(K, TOPK, WAVES):
    if TOPK < 2 or WAVES < 2:
        return False
    WR = WAVES - 1
    rows = 2 * WR * ((TOPK // 2 + WR - 1) // WR) + 1
    lds = (rows + 1) * K + WAVES * 32 * 4
    return _down_pq_fits(K, TOPK - 1, WR) and lds + _LUT_BYTES <= LDS_BYTES


@flyc.jit
def down_decode_pq_partials(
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
    MIXED=None,
    p_shared=None,
    p_shared_scale=None,
    K_REAL=None,
):
    """Slot-pair body of the decode Down: each wave's f32 partials of the workgroup's 16 channels into LDS; returns
    (tid, j, token, part_base) for down_decode_pq_sum after a barrier. MIXED = (E, KP): the shared expert in the last
    column and wave (p_shared FP8 [N, KP] in 16 x 64 blocks, p_shared_scale f32 [N])."""
    RT = TOPK - (MIXED is not None)
    WR = WAVES - (MIXED is not None)
    KB = K // 64
    KQ = delta_dwords(K)
    PAIRS = (RT + 1) // 2
    ROUNDS = (PAIRS + WR - 1) // WR
    ROWS = 2 * WR * ROUNDS  # staged intermediate rows, followed by one all-zero row
    PIECES = K // 16  # 16-byte pieces of an FP8 row
    PIECE_LOADS = (PIECES + 31) // 32
    W_BYTES = weight_bytes(N, K)
    D_BYTES = delta_bytes(N, K)
    TAIL = _decode_tail(K, K_REAL)

    tid = gpu.thread_idx.x
    lane = tid % 64
    wave = _wave_index(tid)
    j = gpu.block_idx.x
    token = gpu.block_idx.y

    lds = fx.SharedAllocator().allocate(Storage).peek()
    mq_base = fx.recast_iter(fx.Uint8, lds.mq.ptr)
    part_base = fx.recast_iter(fx.Uint8, lds.part.ptr)
    lut_base = fx.recast_iter(fx.Uint8, lds.lut.ptr)
    # Every wave writes the LUT and the zero row itself (same bytes, same place) and reads only those and its own
    # rows: no barrier before the MFMAs.
    _lut_table_init(lut_base, lane)
    for u in range_constexpr((PIECES + 63) // 64):
        piece = lane + 64 * u
        zero = fx.full(2, 0, fx.Int64)
        if const_expr(64 * (u + 1) <= PIECES):
            _lds_store(mq_base, ROWS * K + piece * 16, zero, fx.Int64, 16)
        else:
            if piece < PIECES:
                _lds_store(mq_base, ROWS * K + piece * 16, zero, fx.Int64, 16)

    def routed():
        ids = fx.recast_iter(fx.Int32, fxh._as_ptr(p_ids))
        tws = fx.recast_iter(fx.Float32, fxh._as_ptr(p_topk_weight))
        upper = lane >= 32
        slots, valid = [], []
        for r in range_constexpr(ROUNDS):
            for s in range_constexpr(2):
                slot = (wave + WR * r) * 2 + s
                ok = slot < RT
                slots.append(ok.select(slot, fx.Int32(RT - 1)))
                valid.append(ok)
        experts = [
            fx.Int32(rocdl.readfirstlane(T.i32, _raw(ids[token * TOPK + slots[q]])))
            for q in range_constexpr(2 * ROUNDS)
        ]
        weights = [tws[token * TOPK + slots[q]] for q in range_constexpr(2 * ROUNDS)]
        pieces, row_scale = [], []
        for r in range_constexpr(ROUNDS):
            lane_slot = upper.select(slots[2 * r + 1], slots[2 * r])
            row = _global_ptr(p_mid, fx.Int64, 16) + fx.Int64(
                token * TOPK + lane_slot
            ) * (K // 8)
            for u in range_constexpr(PIECE_LOADS):
                chunk = lane % 32 + 32 * u
                if const_expr(32 * (u + 1) > PIECES):
                    chunk = (chunk < PIECES).select(chunk, fx.Int32(PIECES - 1))
                pieces.append(
                    fx.ptr_load(row + chunk * 2, result_type=Vec.make_type(2, fx.Int64))
                )
            for s in range_constexpr(2):
                row_scale.append(
                    fx.recast_iter(fx.Float32, fxh._as_ptr(p_mid_scale))[
                        token * TOPK + slots[2 * r + s]
                    ]
                )
        w_all = _all_bytes(p_weight, W_BYTES)
        d_all = _all_bytes(p_w_delta, D_BYTES)
        s_all = _all_bytes(p_w_scale, N * 4)
        w_lane = fx.Int32((lane % 32) * 16)
        d_lane = fx.Int32(((lane % 32) // 16) * 64 + (lane % 8) * 8)
        s_lane = fx.Int32((lane % 8) * 8)
        w_lane_tail = w_lane
        if const_expr(TAIL):
            sub = (lane // 16) % 2
            odd = sub == 1
            w_lane_tail = w_lane - sub * 256
        lane_experts = [
            upper.select(experts[2 * r + 1], experts[2 * r])
            for r in range_constexpr(ROUNDS)
        ]
        raws = [[] for _ in range_constexpr(ROUNDS)]
        deltas = [[] for _ in range_constexpr(ROUNDS)]

        def issue(step):
            r, i = divmod(step, KB)
            if const_expr(i % 4 == 0):
                deltas[r].append(
                    load_dwordx2(
                        d_all,
                        lane_experts[r] * D_BYTES + d_lane,
                        fx.Int32((j * KQ + i // 4) * D_BLOCK_BYTES),
                    )
                )
            raws[r].append(
                _load_dwordx4(
                    w_all,
                    lane_experts[r] * W_BYTES
                    + (w_lane_tail if TAIL and i == KB - 1 else w_lane),
                    fx.Int32((j * KB + i) * W_BLOCK_BYTES),
                )
            )

        for step in range_constexpr(PREFETCH):
            issue(step)
        chan_scale = []
        for r in range_constexpr(ROUNDS):
            for s in range_constexpr(2):
                ws = load_dwordx2(s_all, s_lane, experts[2 * r + s] * (N * 4) + j * 64)
                chan_scale.append(
                    [fx.Uint32(ws[h]).bitcast(fx.Float32) for h in range_constexpr(2)]
                )
        rocdl.sched_barrier(0)

        for r in range_constexpr(ROUNDS):
            for u in range_constexpr(PIECE_LOADS):
                chunk = lane % 32 + 32 * u
                dst = ((wave * ROUNDS + r) * 2 + lane // 32) * K + chunk * 16
                if const_expr(32 * (u + 1) <= PIECES):
                    _lds_store(mq_base, dst, pieces[r * PIECE_LOADS + u], fx.Int64, 16)
                else:
                    if chunk < PIECES:
                        _lds_store(
                            mq_base, dst, pieces[r * PIECE_LOADS + u], fx.Int64, 16
                        )
        _wave_fence()

        # A operand: the slot's activation where l % 2 is the slot's half, else zero: rows 0 / 8 sum the lower slot,
        # rows 1 / 9 the upper one.
        b = (lane % 32) // 8
        keep = (lane % 2) == (lane // 32)
        vals = [fx.Float32(0.0), fx.Float32(0.0)]
        for r in range_constexpr(ROUNDS):
            a_off = keep.select(
                ((wave * ROUNDS + r) * 2 + lane // 32) * K + b * 16, ROWS * K + b * 16
            )
            accs = [fx.full(4, 0.0, fx.Float32), fx.full(4, 0.0, fx.Float32)]
            for i in range_constexpr(KB):
                step = r * KB + i
                if const_expr(0 < step and step + PREFETCH - 1 < ROUNDS * KB):
                    issue(step + PREFETCH - 1)
                if const_expr(TAIL and i == KB - 1):
                    xt = _lds_load(mq_base, a_off + i * 64 - sub * 24, fx.Int64, 1, 8)
                    accs = _tail_mfmas(
                        xt[0],
                        raws[r][i],
                        _tail_deltas(deltas[r][i // 4], odd, 16),
                        odd,
                        lut_base,
                        fx.Uint32(8 * (i % 4)),
                        accs,
                    )
                else:
                    xop = _lds_load(mq_base, a_off + i * 64, fx.Int64, 2, 16)
                    ops = [
                        _decode_block(
                            Vec.from_elements(
                                [raws[r][i][2 * h], raws[r][i][2 * h + 1]], fx.Uint32
                            ),
                            _lut_at(
                                lut_base, deltas[r][i // 4][h], fx.Uint32(8 * (i % 4))
                            ),
                        )
                        for h in range_constexpr(2)
                    ]
                    for c in range_constexpr(2):
                        for h in range_constexpr(2):
                            accs[h] = _mfma(xop[c], ops[h][c], accs[h])
            for h in range_constexpr(2):
                acc = Vec(accs[h])
                for s in range_constexpr(2):
                    q = 2 * r + s
                    contrib = acc[s] * chan_scale[q][h] * row_scale[q] * weights[q]
                    # A masked route adds nothing, whatever its routing weight (its loads above read 0).
                    live = valid[q] & (experts[q] >= 0)
                    vals[h] = vals[h] + live.select(contrib, fx.Float32(0.0))

        # Columns 0..7 from row 0 / 1 (lane n), columns 8..15 from row 8 / 9 (lane 32 + n).
        if (lane < 8) | ((lane >= 40) & (lane < 48)):
            for h in range_constexpr(2):
                _lds_store(
                    part_base,
                    ((wave * 2 + h) * 16 + lane % 16) * 4,
                    Vec.from_elements([vals[h]], fx.Float32),
                    fx.Float32,
                    4,
                )

    def shared_wave():
        E, KP = MIXED
        KBP = KP // 64
        S_BLOCK = 2 * W_BLOCK_BYTES  # one 16-row x 64-K FP8 block
        X_LOADS = (PIECES + 63) // 64  # 16-byte pieces of the row per lane
        x_base = (ROWS + 1) * K  # the row in LDS, after the zero row
        x_row = _global_ptr(p_mid, fx.Int64, 16) + fx.Int64(token * TOPK + RT) * (
            K // 8
        )
        x_pieces = []
        for u in range_constexpr(X_LOADS):
            chunk = lane + 64 * u
            if const_expr(64 * (u + 1) > PIECES):
                chunk = (chunk < PIECES).select(chunk, fx.Int32(PIECES - 1))
            x_pieces.append(
                fx.ptr_load(x_row + chunk * 2, result_type=Vec.make_type(2, fx.Int64))
            )
        w_rsrc = _rsrc(_address(p_shared), fx.Int64(N * KP))
        s_rsrc = _rsrc(_address(p_shared_scale), fx.Int64(N * 4))
        raws = [
            _load(w_rsrc, lane * 16, (j * KBP + i) * S_BLOCK, 4)
            for i in range_constexpr(KB)
        ]
        factor = _load(s_rsrc, (lane % 16) * 4, j * 64, 1)[0].bitcast(fx.Float32)
        ids = fx.recast_iter(fx.Int32, fxh._as_ptr(p_ids))
        expert = ids[token * TOPK + RT]
        first = ids[token * TOPK]
        weight = fx.recast_iter(fx.Float32, fxh._as_ptr(p_topk_weight))[
            token * TOPK + RT
        ]
        row_scale = fx.recast_iter(fx.Float32, fxh._as_ptr(p_mid_scale))[
            token * TOPK + RT
        ]
        rocdl.sched_barrier(0)
        for u in range_constexpr(X_LOADS):
            chunk = lane + 64 * u
            dst = x_base + chunk * 16
            if const_expr(64 * (u + 1) <= PIECES):
                _lds_store(mq_base, dst, x_pieces[u], fx.Int64, 16)
            else:
                if chunk < PIECES:
                    _lds_store(mq_base, dst, x_pieces[u], fx.Int64, 16)
        _wave_fence()
        acc = fx.full(4, 0.0, fx.Float32)
        for i in range_constexpr(KB):
            xop = _lds_load(
                mq_base, x_base + i * 64 + (lane // 16) * 16, fx.Int64, 2, 16
            )
            w = Vec.from_elements(raws[i], fx.Uint32).bitcast(fx.Int64)
            for c in range_constexpr(2):
                acc = _mfma(xop[c], w[c], acc)
        live = (expert == E) & (first >= 0)
        total = live.select(Vec(acc)[0] * factor * row_scale * weight, fx.Float32(0.0))
        if lane < 16:
            _lds_store(
                part_base,
                (WR * 32 + lane) * 4,
                Vec.from_elements([total], fx.Float32),
                fx.Float32,
                4,
            )

    if const_expr(MIXED is None):
        routed()
    else:
        if wave == WR:
            shared_wave()
        else:
            routed()
    return tid, j, token, part_base


def down_decode_pq_sum(WAVES, part_base, c):
    col = (c & 1) * 16 + c // 2
    parts = [
        _lds_load(part_base, (w * 32 + col) * 4, fx.Float32, 1, 4)[0]
        + _lds_load(part_base, (w * 32 + col + 8) * 4, fx.Float32, 1, 4)[0]
        for w in range_constexpr(WAVES)
    ]
    return _tree_sum(parts)


def down_decode_pq_mixed_sum(WAVES, part_base, c):
    shared = _lds_load(part_base, ((WAVES - 1) * 32 + c) * 4, fx.Float32, 1, 4)[0]
    return down_decode_pq_sum(WAVES - 1, part_base, c) + shared


def compile_a8w4_row_quant(*, COLS):
    """Launcher (x, q, scale, rows, stream): x f32 [rows, COLS] -> q FP8 [rows, COLS] and scale f32 [rows], the bytes
    of row_quant_fp8 (one wave per row)."""
    VEC = 4  # elements per 16-byte input piece
    assert COLS % VEC == 0, f"unsupported row quantization COLS={COLS}"
    PIECES = COLS // VEC
    ROWS = 4  # waves (rows) per workgroup
    STRIDE = 64  # pieces between a thread's loads
    LOADS = (PIECES + STRIDE - 1) // STRIDE
    STEPS = 2  # FMA corrections of _quant_fast (exact at the FP8 level)

    @flyc.kernel
    def a8w4_row_quant(
        p_in: fx.Pointer, p_q: fx.Pointer, p_scale: fx.Pointer, rows: fx.Int32
    ):
        tid = gpu.thread_idx.x
        lane = tid % 64
        first, writer = lane, lane == 0
        row = gpu.block_idx.x * ROWS + _wave_index(tid)
        if row < rows:
            src = _global_ptr(p_in, fx.Uint32, 16) + fx.Int64(row) * COLS
            pieces, values = [], []
            for m in range_constexpr(LOADS):
                piece = first + STRIDE * m
                if const_expr(STRIDE * (m + 1) > PIECES):
                    piece = (piece < PIECES).select(
                        piece, fx.Int32(PIECES - 1)
                    )  # duplicates leave amax unchanged
                pieces.append(piece)
                words = fx.ptr_load(
                    src + piece * 4, result_type=Vec.make_type(4, fx.Uint32)
                )
                vals = []
                for w in range_constexpr(4):
                    word = fx.Uint32(words[w])
                    vals.append(word.bitcast(fx.Float32))
                values.append(vals)
            amax = _wave_max(_abs_max([v for vals in values for v in vals]))
            scale = _row_scale(amax)
            dst = _global_ptr(p_q, fx.Uint32, VEC) + fx.Int64(row) * (COLS // 4)
            if _fast_div_ok(amax):
                inv = fx.Float32(1.0) / scale
                for m in range_constexpr(LOADS):
                    stored = _fp8_words_fast(values[m], scale, inv, STEPS)
                    if const_expr(STRIDE * (m + 1) <= PIECES):
                        fx.ptr_store(stored, dst + pieces[m] * (VEC // 4))
                    else:
                        if first + STRIDE * m < PIECES:
                            fx.ptr_store(stored, dst + pieces[m] * (VEC // 4))
            else:
                for m in range_constexpr(LOADS):
                    stored = _fp8_words(values[m], scale)
                    if const_expr(STRIDE * (m + 1) <= PIECES):
                        fx.ptr_store(stored, dst + pieces[m] * (VEC // 4))
                    else:
                        if first + STRIDE * m < PIECES:
                            fx.ptr_store(stored, dst + pieces[m] * (VEC // 4))
            if writer:
                scale_out = fx.make_view(
                    fxh._as_ptr(p_scale, fx.Float32) + fx.Int64(row),
                    fx.make_layout(1, 1),
                )
                scale_out[0] = scale

    @flyc.jit
    def launch(
        p_in: fx.Pointer,
        p_q: fx.Pointer,
        p_scale: fx.Pointer,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        a8w4_row_quant(p_in, p_q, p_scale, rows).launch(
            grid=((rows + ROWS - 1) // ROWS, 1, 1),
            block=(64 * ROWS, 1, 1),
            stream=stream,
        )

    return launch


def _silu_mul(gate, up):
    tmp = rocdl.exp2(T.f32, _raw(gate * (-_LOG2E)))
    return (gate * rocdl.rcp(T.f32, 1.0 + tmp)) * up


def _fp8_pair_q(q0, q1):
    packed = fx.Uint32(rocdl.cvt_pk_fp8_f32(T.i32, q0, q1, fx.Int32(0), False))
    mag = packed & fx.Uint32(0x7F7F)
    keep = (mag + fx.Uint32(0x7F7F)) & fx.Uint32(0x8080)
    return mag | (packed & keep)


def _fp8_pair_fast(v0, v1, scale, inv, steps):
    return _fp8_pair_q(
        _quant_fast(v0, scale, inv, steps), _quant_fast(v1, scale, inv, steps)
    )


def _row_amax_scale(values):
    amax = _wave_max(_abs_max(values))
    return amax, _row_scale(amax)


def _stage_row(mq_base, base, lane, values, pair_of):
    count = len(values)
    padded = values + ([fx.Float32(0.0)] if count % 2 else [])
    for u in range(0, count, 2):
        pair = pair_of(padded[u], padded[u + 1])
        _lds_store(
            mq_base,
            base + lane + 64 * u,
            Vec.from_elements([pair.to(fx.Uint8)], fx.Uint8),
            fx.Uint8,
            1,
        )
        if u + 1 < count:
            _lds_store(
                mq_base,
                base + lane + 64 * (u + 1),
                Vec.from_elements([(pair >> 8).to(fx.Uint8)], fx.Uint8),
                fx.Uint8,
                1,
            )


def _stage_row_ieee(mq_base, base, lane, values, scale):
    _stage_row(mq_base, base, lane, values, lambda v0, v1: _fp8_pair(v0, v1, scale))


def _stage_row_fast(mq_base, base, lane, values, scale, steps):
    inv = fx.Float32(1.0) / scale
    _stage_row(
        mq_base,
        base,
        lane,
        values,
        lambda v0, v1: _fp8_pair_fast(v0, v1, scale, inv, steps),
    )


@flyc.jit
def _lds_store_if(base, byte_off, vec, ok):
    if ok:
        _lds_store(base, byte_off, vec, fx.Uint16, 2)


def _stage_x(xq_base, tid, values, quant, stride, total):
    def store(m, half):
        off = (tid + stride * m) * 2
        vec = Vec.from_elements([half.to(fx.Uint16)], fx.Uint16)
        if stride * (m + 1) <= total:
            _lds_store(xq_base, off, vec, fx.Uint16, 2)
        else:
            _lds_store_if(xq_base, off, vec, tid + stride * m < total)

    q = [quant(v) for v in values]
    pairs = len(values) // 2
    m = 0
    while m + 1 < pairs:
        word = _fp8_word_q(q[2 * m], q[2 * m + 1], q[2 * m + 2], q[2 * m + 3])
        store(m, word)
        store(m + 1, word >> 16)
        m += 2
    for r in range(m, pairs):
        store(r, _fp8_pair_q(q[2 * r], q[2 * r + 1]))


def _stage_x_ieee(xq_base, tid, values, scale, stride, total):
    _stage_x(xq_base, tid, values, lambda v: _quant(v, scale), stride, total)


def _stage_x_fast(xq_base, tid, values, scale, steps, stride, total):
    inv = fx.Float32(1.0) / scale
    _stage_x(
        xq_base, tid, values, lambda v: _quant_fast(v, scale, inv, steps), stride, total
    )


def _wave_fence():
    # Lanes of this wave read LDS bytes other lanes wrote: a wavefront fence keeps the reads after the writes (no
    # instruction).
    fx.memory_fence(
        syncscope=rocdl.SyncScope.Wavefront, ordering=fx.AtomicOrdering.AcqRel
    )


def down_decode_mixed_fits(K, TOPK):
    return (
        K % 64 == 0
        and 2 <= TOPK <= 16
        and TOPK * (K + 32 * 4 + _LUT_BYTES) <= LDS_BYTES
    )


def _never():
    # Constant false once traced: the variant without a shared expert folds the shared branches away.
    return fx.Int32(1) == fx.Int32(0)


def compile_a8w4_gateup_decode_mixed(
    *,
    N,
    K,
    TOPK,
    E=None,
    SWIGLU_LIMIT=0.0,
    SHARED=True,
    PREQUANT=False,
    BLOCKS=1,
    I_REAL=None,
):
    """Decode Gate/Up launcher: out f32 [M, TOPK, I] = SiLU(gate) * up per route (SWIGLU_LIMIT > 0 clamps gate, up),
    grid (I / (16 BLOCKS), M * SLOTS). N = 2I (gate rows first, I % 16 == 0), K = H (% 512); w / w_delta in the
    A8W4 layout, w_scale f32 [E, N]; topk_ids int32 [M, TOPK] (-1: masked, out row 0). Launcher (x, x_scale,
    topk_ids, w, w_delta, w_scale, out, M, stream), x BF16 [M, K] quantized in the kernel, x_scale unused. SHARED:
    the shared FP8 expert (id E; live where the last id is E and the first is not -1) in the last column, launcher
    (x, topk_ids, w, w_delta, w_scale, shared_w, shared_scale, out, M, stream), shared_w FP8 [N, K] as
    shuffle_weight(layout=(16, 16)), shared_scale f32 [N]; PREQUANT: x FP8 [M, K] and x_scale f32 [M] after x.
    I_REAL: the real I of zero-padded weights (padded channels stored as 0)."""
    I = N // 2
    assert (
        I % 16 == 0 and K % 512 == 0 and TOPK >= (2 if SHARED else 1)
    ), f"unsupported {'mixed ' if SHARED else ''}Gate/Up decode shape N={N} K={K} TOPK={TOPK}"
    assert BLOCKS in (1, 2) and (I // 16) % BLOCKS == 0
    assert not SHARED or (BLOCKS == 1 and E is not None)
    assert SHARED or not PREQUANT
    E = 0 if E is None else E  # traced in the folded-away shared branches only
    R = TOPK - 1 if SHARED else TOPK  # routed columns
    SLOTS = TOPK + 1 if SHARED else TOPK  # grid rows per token
    KB = K // 64
    KQ = delta_dwords(K)
    KB_HALF = KB // 2
    PAIRS = KB_HALF // 2
    NJ = I // 16
    PAD = I_REAL is not None and I_REAL < I
    assert not PAD or (
        not SHARED and I_REAL % (16 * BLOCKS) == 0
    ), f"unsupported real I {I_REAL}"
    NJ_RUN = I_REAL // 16 if PAD else NJ  # the grid's channel blocks
    THREADS = 256 * BLOCKS
    X_PAIRS = K // 2  # bf16 pairs of a token row
    X_DWORDS = (
        X_PAIRS + THREADS - 1
    ) // THREADS  # of them per thread (pairs tid + THREADS m)
    X_CHUNKS = K // 16  # 16-byte pieces of an FP8 row
    X_LOADS = (
        X_CHUNKS + THREADS - 1
    ) // THREADS  # of them per thread (pieces tid + THREADS u)
    W_BYTES = weight_bytes(N, K)
    D_BYTES = delta_bytes(N, K)
    S_BLOCK = 2 * W_BLOCK_BYTES  # one 16-row x 64-K FP8 block
    S_UP = NJ * KB * S_BLOCK  # from a gate row's block to the same up row's block
    PREFETCH = PAIRS if PREQUANT else min(PAIRS, GATEUP_PREFETCH_PAIRS)

    @fx.struct
    class SharedStorage:
        xq: fx.Array[fx.Uint8, K, 16]
        part: fx.Array[fx.Float32, 128 * BLOCKS, 16]
        red: fx.Array[fx.Float32, 4 * BLOCKS, 16]
        lut: fx.Array[fx.Uint8, _LUT_BYTES, 16]

    # Pointers a variant reads come first (one scalar load): the shared weight / scales in p_aux0 / p_aux1,
    # PREQUANT's x_scale after M.
    X_SCALE = fx.Pointer if SHARED and PREQUANT else fx.Constexpr

    @flyc.kernel(name=swiglu_kernel_name("a8w4_gateup_decode", SWIGLU_LIMIT))
    def a8w4_gateup_decode(
        p_x: fx.Pointer,
        p_ids: fx.Pointer,
        p_weight: fx.Pointer,
        p_w_delta: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_out: fx.Pointer,
        p_aux0: fx.Pointer,
        p_aux1: fx.Pointer,
        M: fx.Int32,
        p_aux2: X_SCALE = None,
    ):
        if const_expr(SHARED):
            p_shared, p_shared_scale = p_aux0, p_aux1
            p_x_scale = p_aux2 if PREQUANT else p_aux0  # unread without PREQUANT
        else:
            p_shared, p_shared_scale = (
                p_weight,
                p_w_scale,
            )  # traced in the folded-away shared branches only
        tid = gpu.thread_idx.x
        lane = tid % 64
        wave = _wave_index(tid)
        j = fx.Int32(gpu.block_idx.x)
        y = fx.Int32(gpu.block_idx.y)
        token = y // SLOTS
        s = y - token * SLOTS
        shared = (s >= R) if SHARED else _never()
        half = s - R
        jb, w4 = j, wave
        if const_expr(BLOCKS > 1):
            jb = j * BLOCKS + wave // 4
            w4 = wave % 4

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        xq_base = fx.recast_iter(fx.Uint8, lds.xq.ptr)
        part_base = fx.recast_iter(fx.Uint8, lds.part.ptr)
        red_base = fx.recast_iter(fx.Uint8, lds.red.ptr)
        lut_base = fx.recast_iter(fx.Uint8, lds.lut.ptr)
        _lut_table_init(lut_base, tid)

        if const_expr(PREQUANT):
            x_prow = _global_ptr(p_x, fx.Int64, 16) + fx.Int64(token) * (K // 8)
            x_pieces = []
            for u in range_constexpr(X_LOADS):
                piece = tid
                if const_expr(u > 0):
                    piece = tid + THREADS * u
                x_piece = fx.full(2, 0, fx.Int64)
                if piece < X_CHUNKS:
                    x_piece = fx.ptr_load(
                        x_prow + piece * 2, result_type=Vec.make_type(2, fx.Int64)
                    )
                x_pieces.append(x_piece)
            scale = fx.recast_iter(fx.Float32, fxh._as_ptr(p_x_scale))[token]
        else:
            x_row = fx.make_view(
                _global_ptr(p_x, fx.Uint32, 4) + fx.Int64(token) * (K // 2),
                fx.make_layout(K // 2, 1),
            )
            xbits = []
            for m in range_constexpr(X_DWORDS):
                if const_expr(THREADS * (m + 1) <= X_PAIRS):
                    xbits.append(fx.Uint32(x_row[tid + THREADS * m]))
                else:
                    bits = fx.Uint32(0)
                    if tid + THREADS * m < X_PAIRS:
                        bits = fx.Uint32(x_row[tid + THREADS * m])
                    xbits.append(bits)
        ids = fx.recast_iter(fx.Int32, fxh._as_ptr(p_ids))
        row = token * TOPK
        # Per route kind: routed codes (id zero-extended, see expert_bytes) or shared FP8 rows; 0 bytes when masked.
        w_addr = fx.Int64(0)
        w_records = fx.Int64(0)
        d_addr = fx.Int64(0)
        d_records = fx.Int64(0)
        f_addr = fx.Int64(0)
        alive = fx.Int32(0)
        if shared:
            expert = ids[row + R]
            first = ids[row]
            ok = (expert == E) & (first >= 0)
            w_addr = _address(p_shared)
            w_records = ok.select(fx.Int64(N * K), fx.Int64(0))
            f_addr = _address(p_shared_scale) + fx.Int64(j * 16 + half * 8) * 4
            alive = ok.select(fx.Int32(1), fx.Int32(0))
        else:
            expert = ids[token * TOPK + s]
            ok = expert >= 0
            expert64 = fx.Int64(fx.Uint32(expert))
            w_addr = _address(p_weight) + expert64 * W_BYTES
            w_records = ok.select(fx.Int64(W_BYTES), fx.Int64(0))
            d_addr = _address(p_w_delta) + expert64 * D_BYTES
            d_records = ok.select(fx.Int64(D_BYTES), fx.Int64(0))
            f_addr = (
                _address(p_w_scale) + (expert64 * N + fx.Int64(j * (16 * BLOCKS))) * 4
            )
            alive = ok.select(fx.Int32(1), fx.Int32(0))
        live = alive != 0
        w_rsrc = _rsrc(w_addr, w_records)
        d_rsrc = _rsrc(d_addr, d_records)
        rb = (w4 & 1) * NJ + jb
        kb0 = (w4 >> 1) * KB_HALF
        n = lane % 16
        w_voff = shared.select(
            (n >= 8).select(fx.Int32(S_UP), fx.Int32(0))
            + (lane // 16) * 256
            + (n % 8) * 16,
            lane * 16,
        )
        w_soff = shared.select(
            (j * KB + wave * PAIRS) * S_BLOCK + half * 128,
            (rb * KB + kb0) * W_BLOCK_BYTES,
        )
        d_voff = fx.Int32(((lane % 32) // 16) * 64 + (lane % 8) * 8)
        d_soff = (rb * KQ + kb0 // 4) * D_BLOCK_BYTES
        # Each delta load right before the pairs it covers (else scheduled after every weight load); PREFETCH pairs
        # first, then one per pair used.
        raws, deltas = [], []

        def issue(p, raws, deltas):
            if const_expr(p % 2 == 0):
                rocdl.sched_barrier(0)
                if const_expr(deltas is not None):
                    deltas.append(
                        _load(d_rsrc, d_voff, d_soff + (p // 2) * D_BLOCK_BYTES, 2)
                    )
            raws.append(_load(w_rsrc, w_voff, w_soff + p * S_BLOCK, 4))

        for p in range_constexpr(PREFETCH):
            issue(p, raws, deltas)
        rocdl.sched_barrier(0)
        ws_gate = fx.Float32(0.0)
        ws_up = fx.Float32(0.0)
        if (fx.Int32(tid) < shared.select(fx.Int32(8), fx.Int32(16 * BLOCKS))) & live:
            f_rsrc = _rsrc(f_addr, N * 4)
            ws_gate = _load(f_rsrc, tid * 4, 0, 1)[0].bitcast(fx.Float32)
            ws_up = _load(f_rsrc, tid * 4, I * 4, 1)[0].bitcast(fx.Float32)
        rocdl.sched_barrier(0)

        if const_expr(PREQUANT):
            for u in range_constexpr(X_LOADS):
                piece = tid
                if const_expr(u > 0):
                    piece = tid + THREADS * u
                if piece < X_CHUNKS:
                    _lds_store(xq_base, piece * 16, x_pieces[u], fx.Int64, 16)
            gpu.barrier()
        else:
            values = []
            for bits in xbits:
                values.append((bits << 16).bitcast(fx.Float32))
                values.append((bits & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32))
            amax = _wave_max(_abs_max(values))
            if lane == 0:
                _lds_store(
                    red_base,
                    wave * 4,
                    Vec.from_elements([amax], fx.Float32),
                    fx.Float32,
                    4,
                )
            gpu.barrier()
            red = _lds_load(red_base, 0, fx.Float32, 4, 16)
            row_max = fx.maxnumf(fx.maxnumf(red[0], red[1]), fx.maxnumf(red[2], red[3]))
            for q in range_constexpr(1, BLOCKS):
                more = _lds_load(red_base, 16 * q, fx.Float32, 4, 16)
                row_max = fx.maxnumf(
                    row_max,
                    fx.maxnumf(
                        fx.maxnumf(more[0], more[1]), fx.maxnumf(more[2], more[3])
                    ),
                )
            scale = _row_scale(row_max)
            # One correction suffices for BF16 values (exact at the FP8 level, checked exhaustively).
            if _fast_div_ok(row_max):
                _stage_x_fast(xq_base, tid, values, scale, 1, THREADS, X_PAIRS)
            else:
                _stage_x_ieee(xq_base, tid, values, scale, THREADS, X_PAIRS)
            gpu.barrier()

        accs = [fx.full(4, 0.0, fx.Float32), fx.full(4, 0.0, fx.Float32)]
        if shared:
            g_off = (lane // 16) * 16
            s_raws = list(raws)
            for p in range_constexpr(PAIRS):
                if const_expr(0 < p and p + PREFETCH - 1 < PAIRS):
                    issue(p + PREFETCH - 1, s_raws, None)
                xop = _lds_load(
                    xq_base, (wave * PAIRS + p) * 64 + g_off, fx.Int64, 2, 16
                )
                weight = Vec.from_elements(s_raws[p], fx.Uint32).bitcast(fx.Int64)
                for c in range_constexpr(2):
                    accs[0] = _mfma(xop[c], weight[c], accs[0])
        else:
            x_off = (lane // 32) * 64 + ((lane % 32) // 8) * 16
            d_shift = fx.Uint32((lane // 32) * 8)
            r_raws, r_deltas = list(raws), list(deltas)
            for p in range_constexpr(PAIRS):
                if const_expr(0 < p and p + PREFETCH - 1 < PAIRS):
                    issue(p + PREFETCH - 1, r_raws, r_deltas)
                xop = _lds_load(xq_base, (kb0 + 2 * p) * 64 + x_off, fx.Int64, 2, 16)
                shift = d_shift + fx.Uint32(16 * (p % 2))
                ops = [
                    _decode_block(
                        Vec.from_elements(
                            [r_raws[p][2 * h], r_raws[p][2 * h + 1]], fx.Uint32
                        ),
                        _lut_at(lut_base, r_deltas[p // 2][h], shift),
                    )
                    for h in range_constexpr(2)
                ]
                for c in range_constexpr(2):
                    for h in range_constexpr(2):
                        accs[h] = _mfma(xop[c], ops[h][c], accs[h])

        if shared:
            if lane < 16:
                _lds_store(
                    part_base,
                    (wave * 16 + lane) * 4,
                    Vec.from_elements([Vec(accs[0])[0]], fx.Float32),
                    fx.Float32,
                    4,
                )
        else:
            if (lane < 8) | ((lane >= 40) & (lane < 48)):
                for h in range_constexpr(2):
                    _lds_store(
                        part_base,
                        ((wave * 2 + h) * 16 + lane % 16) * 4,
                        Vec.from_elements([Vec(accs[h])[0]], fx.Float32),
                        fx.Float32,
                        4,
                    )
        gpu.barrier()
        if shared:
            if tid < 8:
                gate = _tree_sum(
                    [
                        _lds_load(part_base, (w * 16 + tid) * 4, fx.Float32, 1, 4)[0]
                        for w in range_constexpr(4)
                    ]
                )
                up = _tree_sum(
                    [
                        _lds_load(part_base, (w * 16 + 8 + tid) * 4, fx.Float32, 1, 4)[
                            0
                        ]
                        for w in range_constexpr(4)
                    ]
                )
                gate, up = swiglu_clamp(
                    gate * ws_gate * scale, up * ws_up * scale, SWIGLU_LIMIT
                )
                out = fx.make_view(
                    fxh._as_ptr(p_out, fx.Float32) + fx.Int64(row + R) * I,
                    fx.make_layout(I, 1),
                )
                out[j * 16 + half * 8 + tid] = _silu_mul(gate, up)
        else:
            if tid < 16 * BLOCKS:
                t, base = tid, 0
                if const_expr(BLOCKS > 1):
                    t = tid % 16
                    base = (tid // 16) * 4 * 32
                pcol = base + (t & 1) * 16 + t // 2
                parts = [
                    _lds_load(part_base, (w * 32 + pcol) * 4, fx.Float32, 1, 4)[0]
                    + _lds_load(part_base, (w * 32 + pcol + 8) * 4, fx.Float32, 1, 4)[0]
                    for w in range_constexpr(4)
                ]
                gate = (parts[0] + parts[2]) * ws_gate * scale
                up = (parts[1] + parts[3]) * ws_up * scale
                gate, up = swiglu_clamp(gate, up, SWIGLU_LIMIT)
                out = fx.make_view(
                    fxh._as_ptr(p_out, fx.Float32) + fx.Int64(row + s) * I,
                    fx.make_layout(I, 1),
                )
                out[j * (16 * BLOCKS) + tid] = _silu_mul(gate, up)
        if const_expr(PAD):
            # The route's padded channels, read by the Down as zeros: stored by the last real block's workgroup.
            pad_row = fx.make_view(
                fxh._as_ptr(p_out, fx.Float32) + fx.Int64(row + s) * I,
                fx.make_layout(I, 1),
            )
            first_pad = 16 * BLOCKS
            if (
                (j == NJ_RUN // BLOCKS - 1)
                & (fx.Int32(tid) >= first_pad)
                & (fx.Int32(tid) < first_pad + I - I_REAL)
            ):
                pad_row[fx.Int32(tid) + (I_REAL - first_pad)] = fx.Float32(0.0)

    if SHARED and PREQUANT:

        @flyc.jit
        def launch(
            p_x: fx.Pointer,
            p_x_scale: fx.Pointer,
            p_ids: fx.Pointer,
            p_weight: fx.Pointer,
            p_w_delta: fx.Pointer,
            p_w_scale: fx.Pointer,
            p_shared: fx.Pointer,
            p_shared_scale: fx.Pointer,
            p_out: fx.Pointer,
            M: fx.Int32,
            stream: fx.Stream,
        ):
            CompilationContext.get_current()
            a8w4_gateup_decode(
                p_x,
                p_ids,
                p_weight,
                p_w_delta,
                p_w_scale,
                p_out,
                p_shared,
                p_shared_scale,
                M,
                p_x_scale,
            ).launch(grid=(NJ, M * SLOTS, 1), block=(256, 1, 1), stream=stream)

    elif SHARED:

        @flyc.jit
        def launch(
            p_x: fx.Pointer,
            p_ids: fx.Pointer,
            p_weight: fx.Pointer,
            p_w_delta: fx.Pointer,
            p_w_scale: fx.Pointer,
            p_shared: fx.Pointer,
            p_shared_scale: fx.Pointer,
            p_out: fx.Pointer,
            M: fx.Int32,
            stream: fx.Stream,
        ):
            CompilationContext.get_current()
            a8w4_gateup_decode(
                p_x,
                p_ids,
                p_weight,
                p_w_delta,
                p_w_scale,
                p_out,
                p_shared,
                p_shared_scale,
                M,
            ).launch(grid=(NJ, M * SLOTS, 1), block=(256, 1, 1), stream=stream)

    else:

        @flyc.jit
        def launch(
            p_x: fx.Pointer,
            p_x_scale: fx.Pointer,
            p_ids: fx.Pointer,
            p_weight: fx.Pointer,
            p_w_delta: fx.Pointer,
            p_w_scale: fx.Pointer,
            p_out: fx.Pointer,
            M: fx.Int32,
            stream: fx.Stream,
        ):
            CompilationContext.get_current()
            a8w4_gateup_decode(
                p_x,
                p_ids,
                p_weight,
                p_w_delta,
                p_w_scale,
                p_out,
                p_x_scale,
                p_out,  # unread
                M,
            ).launch(
                grid=(NJ_RUN // BLOCKS, M * SLOTS, 1),
                block=(THREADS, 1, 1),
                stream=stream,
            )

    return launch


def _down_mixed_waves(K, TOPK, SHARED):
    SPLIT = SHARED and (TOPK + 1) % 4 == 0 and down_decode_mixed_fits(K, TOPK + 1)
    return SPLIT, TOPK + 1 if SPLIT else TOPK


def down_decode_mixed_prefetch(K, SHARED):
    KB = K // 64
    return min(KB, KB if SHARED else 3)


def down_decode_mixed_storage(K, TOPK, SHARED=True):
    _, WAVES = _down_mixed_waves(K, TOPK, SHARED)

    @fx.struct
    class SharedStorage:
        mq: fx.Array[fx.Uint8, WAVES * K, 16]
        part: fx.Array[fx.Float32, TOPK * 32, 16]
        lut: fx.Array[fx.Uint8, WAVES * _LUT_BYTES, 16]

    return SharedStorage


@flyc.jit
def down_decode_mixed_partials(
    N,
    K,
    KP,
    TOPK,
    E,
    SHARED,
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
    K_REAL=None,
):
    """Body of the decode Down that quantizes its f32 mid rows itself: one wave per routing column, 32 channels of
    a token per workgroup, partials into LDS; returns (tid, j, token, part_base) for down_decode_mixed_sum (after a
    barrier). SHARED: last column = the shared FP8 expert (p_shared, p_shared_scale)."""
    KB = K // 64
    KBP = KP // 64
    KQ = delta_dwords(K)
    R = TOPK - 1 if SHARED else TOPK  # routed columns
    W_BYTES = weight_bytes(N, K)
    D_BYTES = delta_bytes(N, K)
    S_BLOCK = 2 * W_BLOCK_BYTES
    SPLIT, _ = _down_mixed_waves(K, TOPK, SHARED)
    TAIL = _decode_tail(K, K_REAL)

    tid = gpu.thread_idx.x
    lane = tid % 64
    wave = _wave_index(tid)
    j = gpu.block_idx.x  # 16-row blocks 2 j and 2 j + 1
    token = gpu.block_idx.y

    lds = fx.SharedAllocator().allocate(Storage).peek()
    mq_base = fx.recast_iter(fx.Uint8, lds.mq.ptr)
    part_base = fx.recast_iter(fx.Uint8, lds.part.ptr)
    lut_base = fx.add_offset(
        fx.recast_iter(fx.Uint8, lds.lut.ptr),
        fx.make_int_tuple(wave * _LUT_BYTES),
    )
    _lut_table_init(lut_base, lane)

    ids = fx.recast_iter(fx.Int32, fxh._as_ptr(p_ids))
    tws = fx.recast_iter(fx.Float32, fxh._as_ptr(p_topk_weight))
    row = token * TOPK
    col = wave
    if const_expr(SPLIT):
        col = (wave < R).select(wave, fx.Int32(R))
    expert = ids[row + col]
    weight = tws[row + col]
    first = ids[row]
    x_off = (lane // 16) * 16
    # Each branch loads its own row: code common to both would be hoisted above the branch and delay the weight loads.
    shared = ((wave >= R) if SPLIT else (wave == R)) if SHARED else _never()
    if shared:
        mid = fx.make_view(
            fxh._as_ptr(p_mid, fx.Float32) + fx.Int64(row + R) * K,
            fx.make_layout(K, 1),
        )
        mids = [mid[lane + 64 * u] for u in range_constexpr(KB)]
        live = (expert == E) & (first >= 0)
        w_rsrc = _rsrc(_address(p_shared), live.select(fx.Int64(N * KP), fx.Int64(0)))
        s_rsrc = _rsrc(
            _address(p_shared_scale), live.select(fx.Int64(N * 4), fx.Int64(0))
        )
        blocks = [0, 1]
        row_blocks = [2 * j + b for b in blocks]
        stage = R * K
        if const_expr(SPLIT):
            blocks = [wave - R]
            row_blocks = [fx.Int32(2 * j) + blocks[0]]
            stage = wave * K
        raws = [[] for _ in blocks]

        def issue_shared(i):
            for b in range_constexpr(len(blocks)):
                raws[b].append(
                    _load(
                        w_rsrc,
                        lane * 16,
                        (row_blocks[b] * KBP + i) * S_BLOCK,
                        4,
                    )
                )

        for i in range_constexpr(PREFETCH):
            issue_shared(i)
        factors = [
            _load(s_rsrc, (lane % 16) * 4, row_blocks[b] * 64, 1)[0].bitcast(fx.Float32)
            for b in range_constexpr(len(blocks))
        ]
        rocdl.sched_barrier(0)
        amax, row_scale = _row_amax_scale(mids)
        if _fast_div_ok(amax):
            _stage_row_fast(mq_base, stage, lane, mids, row_scale, 2)
        else:
            _stage_row_ieee(mq_base, stage, lane, mids, row_scale)
        _wave_fence()
        accs = [fx.full(4, 0.0, fx.Float32) for _ in blocks]
        for i in range_constexpr(KB):
            if const_expr(0 < i and i + PREFETCH - 1 < KB):
                issue_shared(i + PREFETCH - 1)
            xop = _lds_load(mq_base, stage + i * 64 + x_off, fx.Int64, 2, 16)
            for b in range_constexpr(len(blocks)):
                w = Vec.from_elements(raws[b][i], fx.Uint32).bitcast(fx.Int64)
                for c in range_constexpr(2):
                    accs[b] = _mfma(xop[c], w[c], accs[b])
        totals = [
            live.select(
                Vec(accs[b])[0] * factors[b] * row_scale * weight, fx.Float32(0.0)
            )
            for b in range_constexpr(len(blocks))
        ]
        if lane < 16:
            for b in range_constexpr(len(blocks)):
                _lds_store(
                    part_base,
                    (R * 32 + blocks[b] * 16 + lane) * 4,
                    Vec.from_elements([totals[b]], fx.Float32),
                    fx.Float32,
                    4,
                )
    else:
        base = wave * K
        mid = fx.make_view(
            fxh._as_ptr(p_mid, fx.Float32) + fx.Int64(row + wave) * K,
            fx.make_layout(K, 1),
        )
        mids = [mid[lane + 64 * u] for u in range_constexpr(KB)]
        w_buf = expert_bytes(p_weight, expert, W_BYTES, masked=True)
        d_buf = expert_bytes(p_w_delta, expert, D_BYTES, masked=True)
        w_voff, d_voff, s_voff = _row_block_pair_offsets(lane, KB, KQ)
        w_voff_tail = w_voff
        if const_expr(TAIL):
            hi_half = lane >= 32
            w_voff_tail = w_voff - (lane // 32) * 256
            x_off_tail = x_off - (lane // 32) * 24
        # Each delta load right before the blocks it covers; PREFETCH blocks first, then one per block used.
        raws, deltas = [], []

        def issue_routed(i):
            if const_expr(i % 4 == 0):
                deltas.append(
                    load_dwordx2(
                        d_buf,
                        d_voff,
                        fx.Int32((2 * j * KQ + i // 4) * D_BLOCK_BYTES),
                    )
                )
            raws.append(
                _load_dwordx4(
                    w_buf,
                    w_voff_tail if TAIL and i == KB - 1 else w_voff,
                    fx.Int32((2 * j * KB + i) * W_BLOCK_BYTES),
                )
            )

        for i in range_constexpr(PREFETCH):
            issue_routed(i)
        s_buf = expert_bytes(p_w_scale, expert, N * 4, masked=True)
        factors = load_dwordx2(s_buf, s_voff, fx.Int32(j * 128))
        rocdl.sched_barrier(0)
        amax, row_scale = _row_amax_scale(mids)
        if _fast_div_ok(amax):
            _stage_row_fast(mq_base, base, lane, mids, row_scale, 2)
        else:
            _stage_row_ieee(mq_base, base, lane, mids, row_scale)
        _wave_fence()
        accs = [fx.full(4, 0.0, fx.Float32), fx.full(4, 0.0, fx.Float32)]
        for i in range_constexpr(KB):
            if const_expr(0 < i and i + PREFETCH - 1 < KB):
                issue_routed(i + PREFETCH - 1)
            if const_expr(TAIL and i == KB - 1):
                xt = _lds_load(mq_base, base + i * 64 + x_off_tail, fx.Int64, 1, 8)
                accs = _tail_mfmas(
                    xt[0],
                    raws[i],
                    _tail_deltas(deltas[i // 4], hi_half, 32),
                    hi_half,
                    lut_base,
                    fx.Uint32(8 * (i % 4)),
                    accs,
                )
            else:
                xop = _lds_load(mq_base, base + i * 64 + x_off, fx.Int64, 2, 16)
                accs = _row_block_pair_mfmas(
                    xop, raws[i], deltas[i // 4], lut_base, fx.Uint32(8 * (i % 4)), accs
                )
        # A masked route adds nothing, whatever its routing weight (it read no weights above).
        totals = [
            (expert >= 0).select(
                Vec(accs[h])[0]
                * fx.Uint32(factors[h]).bitcast(fx.Float32)
                * row_scale
                * weight,
                fx.Float32(0.0),
            )
            for h in range_constexpr(2)
        ]
        if lane < 16:
            for h in range_constexpr(2):
                _lds_store(
                    part_base,
                    (wave * 32 + _pair_channel(lane, h)) * 4,
                    Vec.from_elements([totals[h]], fx.Float32),
                    fx.Float32,
                    4,
                )
    return tid, j, token, part_base


def down_decode_mixed_sum(TOPK, part_base, c):
    parts = [
        _lds_load(part_base, (w * 32 + c) * 4, fx.Float32, 1, 4)[0]
        for w in range_constexpr(TOPK)
    ]
    return _tree_sum(parts)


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
    _report_timeout(late & (lane == 0), p_err, ERR_DECODE)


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
        sub = _wave_index(tid)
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
        sub = _wave_index(tid)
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
            assert down_decode_pq_mixed_fits(
                K, TOPK, WAVES
            ), f"unsupported mixed slot-pair Down shape K={K} TOPK={TOPK} WAVES={WAVES}"
        else:
            assert K // 16 <= 64 * WAVES
        PREFETCH = down_decode_pq_prefetch(K, TOPK - mixed, WAVES - mixed)
        Storage = down_decode_pq_storage(K, TOPK, WAVES, mixed)
        grid_x = NB
    else:
        assert WAVES == TOPK and down_decode_mixed_fits(
            K, TOPK
        ), f"unsupported Down decode shape K={K} TOPK={TOPK} WAVES={WAVES}"
        PREFETCH = down_decode_mixed_prefetch(K, False)
        Storage = down_decode_mixed_storage(K, TOPK, False)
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
            tid, j, token, part_base = down_decode_pq_partials(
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
                total = lambda: down_decode_pq_mixed_sum(WAVES, part_base, tid % 16)
            else:
                total = lambda: down_decode_pq_sum(WAVES, part_base, tid % 16)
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
            tid, j, token, part_base = down_decode_mixed_partials(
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
                lambda c: down_decode_mixed_sum(TOPK, part_base, c),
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
        N % 32 == 0 and KP % 64 == 0 and KP >= K and down_decode_mixed_fits(K, TOPK)
    ), f"unsupported mixed Down decode shape N={N} K={K} KP={KP} TOPK={TOPK}"
    NB = N // 16
    tail = (N, NB, MAX_M * NB, WORLD, DEST)
    _, WAVES = _down_mixed_waves(K, TOPK, True)
    PREFETCH = down_decode_mixed_prefetch(K, True)
    Storage = down_decode_mixed_storage(K, TOPK, True)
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
        tid, j, token, part_base = down_decode_mixed_partials(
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
            lambda c: down_decode_mixed_sum(TOPK, part_base, c),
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
