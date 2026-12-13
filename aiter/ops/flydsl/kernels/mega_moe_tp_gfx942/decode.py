# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Decode-tier kernels (#1-#3), design in kernels.md 3.2 A, 3.3, 3.4 A-B, 3.5 A and 2.2: Gate/Up a8w4_gateup_decode,
a8w4_row_quant, the Down a8w4_down_decode[_pq][_mixed]_{ar,rs} and both in one launch, a8w4_decode_fused_ar (on the
H-split w2, a8w4_decode_fused_h_{ar,rs})."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import scf
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw

from ..communication_ops_utils import (
    _to_ptr_global,
    load_i32_global_system,
    memrealtime,
    store_i32_global_system_monotonic,
)
from ..moe_gemm_2stage.gfx9_fp8 import common as fxh
from .common import (
    _DROP,
    _EPOCH_BITS,
    _LIMIT_SHIFT,
    D_BLOCK_BYTES,
    DESTS,
    ERR_DECODE,
    ERR_ENTRY,
    LDS_BYTES,
    MAX_DELTA,
    SYS,
    W16_BLOCK_BYTES,
    W16_D_BLOCK_BYTES,
    W_BLOCK_BYTES,
    _abs_max,
    _address,
    _ballot_any,
    _buffer_view,
    _decode,
    _decode_pair,
    _entry,
    _fast_div_ok,
    _flag_peers,
    _fp8_pair_q,
    _fp8_word_q,
    _fp8_words,
    _fp8_words_fast,
    _global_ptr,
    _home,
    _keep,
    _load,
    _load_if,
    _mfma,
    _pack64,
    _perm,
    _pick,
    _quantizer,
    _report_timeout,
    _row_scale,
    _rsrc,
    _s_load,
    _silu_mul,
    _spin,
    _store_if,
    _wave0_wait,
    _wave_max,
    _when,
    delta_bytes,
    delta_bytes_w16,
    delta_dwords,
    delta_dwords_w16,
    expert_bytes,
    launcher,
    load_dword,
    load_dwordx2,
    load_dwordx4,
    swiglu_clamp,
    swiglu_kernel_name,
    tp_name,
    weight_bytes,
)
from .cross_rank import AG_META, ag_decode_flag0, ag_flag_words, ag_push

_LUT_BYTES = 8 * (MAX_DELTA + 1)
GATEUP_AG_NAME = "a8w4_gateup_decode_ag"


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


def _put_f32(base, index, value):
    _lds_store(base, index * 4, Vec.from_elements([value], fx.Float32), fx.Float32, 4)


def _get_f32(base, index):
    return _lds_load(base, index * 4, fx.Float32, 1, 4)[0]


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


def _all_bytes(p, unit):
    # The range ends unit bytes below 2**32: a masked route's 32-bit offsets (expert -1) read 0 without memory access.
    return _buffer_view(p, fx.Uint8, (1 << 32) - unit)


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
        _decode_pair([raw[2 * h], raw[2 * h + 1]], _lut_at(lut_base, deltas[h], shift))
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


def _down_storage(mq_bytes, parts, lut_bytes):
    @fx.struct
    class SharedStorage:
        mq: fx.Array[fx.Uint8, mq_bytes, 16]
        part: fx.Array[fx.Float32, parts, 16]
        lut: fx.Array[fx.Uint8, lut_bytes, 16]

    return SharedStorage


def _down_prologue(Storage, lut_stride=0):
    tid = gpu.thread_idx.x
    lane = tid % 64
    wave = _wave_index(tid)
    j = gpu.block_idx.x
    token = gpu.block_idx.y
    lds = fx.SharedAllocator().allocate(Storage).peek()
    mq_base = fx.recast_iter(fx.Uint8, lds.mq.ptr)
    part_base = fx.recast_iter(fx.Uint8, lds.part.ptr)
    lut_base = fx.recast_iter(fx.Uint8, lds.lut.ptr)
    if lut_stride:
        lut_base = fx.add_offset(lut_base, fx.make_int_tuple(wave * lut_stride))
    return tid, lane, wave, j, token, mq_base, part_base, lut_base


def _down_hooked(hooks, lut_stride):
    # _down_prologue's values from compile_decode_fused's hooks.
    tid = hooks.tid
    lane = tid % 64
    wave = _wave_index(tid)
    mq_base, part_base, lut_base = hooks.lds
    lut_base = fx.add_offset(lut_base, fx.make_int_tuple(wave * lut_stride))
    return tid, lane, wave, hooks.j, hooks.token, mq_base, part_base, lut_base


def down_decode_pq_storage(K, TOPK, WAVES, MIXED=False):
    PAIRS = (TOPK - MIXED + 1) // 2
    ROUNDS = (PAIRS + WAVES - MIXED - 1) // (WAVES - MIXED)
    ROWS = 2 * (WAVES - MIXED) * ROUNDS + MIXED
    return _down_storage((ROWS + 1) * K, WAVES * 32, _LUT_BYTES)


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

    tid, lane, wave, j, token, mq_base, part_base, lut_base = _down_prologue(Storage)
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
                load_dwordx4(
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
                    shift = fx.Uint32(8 * (i % 4))
                    accs = _row_block_pair_mfmas(
                        xop, raws[r][i], deltas[r][i // 4], lut_base, shift, accs
                    )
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
                _put_f32(part_base, (wave * 2 + h) * 16 + lane % 16, vals[h])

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
            _put_f32(part_base, WR * 32 + lane, total)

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
        _get_f32(part_base, w * 32 + col) + _get_f32(part_base, w * 32 + col + 8)
        for w in range_constexpr(WAVES)
    ]
    return _tree_sum(parts)


def down_decode_pq_mixed_sum(WAVES, part_base, c):
    shared = _get_f32(part_base, (WAVES - 1) * 32 + c)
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
                quant = _quantizer(scale, STEPS)
                for m in range_constexpr(LOADS):
                    stored = _fp8_words_fast(values[m], quant)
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

    return launcher(
        a8w4_row_quant,
        lambda a: ((a["rows"] + ROWS - 1) // ROWS, 1, 1),
        (64 * ROWS, 1, 1),
    )


def _row_amax_scale(values):
    amax = _wave_max(_abs_max(values))
    return amax, _row_scale(amax)


def _stage_row(mq_base, base, lane, values, quant):
    count = len(values)
    padded = values + ([fx.Float32(0.0)] if count % 2 else [])
    for u in range(0, count, 2):
        pair = _fp8_pair_q(quant(padded[u]), quant(padded[u + 1]))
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


def _hook(hooks, name, *args):
    # A hook called by name: a method call on a local inside a traced branch would be carried through the scf.if.
    return getattr(hooks, name)(*args)


def _never():
    # Constant false once traced: the variant without a shared expert folds the shared branches away.
    return fx.Int32(1) == fx.Int32(0)


def _gateup_decode_parts(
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
    W_AUX=0,
    W16=False,
    AG=0,
):
    # compile_a8w4_gateup_decode_mixed's (SharedStorage, body, grid x, grid rows per token, threads): body(kernel
    # arguments, hooks=None) is its kernel's work. hooks (compile_decode_fused; W16, SHARED, BLOCKS 1): tid, j, y and
    # lds (xq, part, red, lut bases) given; begin(token, s, j) after the table, put(row, channel, value) for the mid's
    # stores, end() last; with AG (compile_decode_fused_h "dp"): rotate, and after begin want, flag_bytes and flag_at
    # (the task's entry flag), push_flags(flags, tid, x) for the pushers' flags, put_route(meta, lane, token, lead) in
    # place of ids_out / tw_out.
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
    assert not AG or (
        SHARED
        and not PREQUANT
        and AG in (2, 4, 8)
        and K % 1024 == 0
        and NJ_RUN >= AG
        and 1 + 2 * TOPK <= AG_META // 4
    ), f"unsupported fused-entry Gate/Up decode AG={AG} K={K} I={I} TOPK={TOPK}"
    STAGED = PREQUANT or AG  # x arrives as FP8 rows and scales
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
    PREFETCH = PAIRS if STAGED else min(PAIRS, GATEUP_PREFETCH_PAIRS)
    if W16:
        assert BLOCKS == 1 and not PAD, "the 16-byte layout: one block, no padding"
        KC = K // 128
        # 128-K blocks of a routed wave: gate and up rows over its K quarter.
        KCQ = KC // 4
        KD = delta_dwords_w16(K)
        # Delta dwords a wave's K quarter touches; local block i's byte is i % 4 of dword i // 4 once realigned.
        NDW = max(((w + 1) * KCQ - 1) // 4 - w * KCQ // 4 + 1 for w in range(4))
        D_BYTES = delta_bytes_w16(N, K)
        UP16 = NJ * KC * W16_BLOCK_BYTES
        UPD16 = NJ * KD * W16_D_BLOCK_BYTES
        # Loads issued before quantizing x in the kernel, the rest of PREFETCH right after (fewer registers there).
        PRE16 = PREFETCH if STAGED else min(PREFETCH, 4)

    @fx.struct
    class SharedStorage:
        xq: fx.Array[fx.Uint8, K, 16]
        part: fx.Array[fx.Float32, 128 * BLOCKS, 16]
        red: fx.Array[fx.Float32, 4 * BLOCKS, 16]
        lut: fx.Array[fx.Uint8, _LUT_BYTES, 16]
    if AG:
        REC = K + AG_META
        MW = 1 + 2 * TOPK
        FLAG_BYTES = (ag_flag_words(AG) + AG) * 4
        EPOCH_AT = epoch_index(K)

    @flyc.jit
    def body(
        p_x,
        p_ids,
        p_weight,
        p_w_delta,
        p_w_scale,
        p_out,
        p_aux0,
        p_aux1,
        M,
        p_aux2=None,
        p_tw=None,
        p_ido=None,
        p_two=None,
        p_tab=None,
        p_epoch=None,
        p_err=None,
        m=None,
        rank=None,
        limit=None,
        hooks=None,
    ):
        if const_expr(SHARED):
            p_shared, p_shared_scale = p_aux0, p_aux1
            p_x_scale = p_aux2 if PREQUANT else p_aux0  # unread without PREQUANT
        else:
            p_shared, p_shared_scale = (
                p_weight,
                p_w_scale,
            )  # traced in the folded-away shared branches only
        if const_expr(hooks is None):
            tid = gpu.thread_idx.x
        else:
            tid = hooks.tid
        lane = tid % 64
        wave = _wave_index(tid)
        if const_expr(hooks is None):
            j = fx.Int32(gpu.block_idx.x)
            y = fx.Int32(gpu.block_idx.y)
        else:
            j, y = hooks.j, hooks.y
        token = y // SLOTS
        s = y - token * SLOTS
        if const_expr(AG and (hooks is None or hooks.rotate)):
            # This rank's tokens first (their rows land first); rank r's rows sit at r * m of the batch and inbox.
            token = token + rank * m
            token = (token >= M).select(token - M, token)
        shared = (s >= R) if SHARED else _never()
        half = s - R
        jb, w4 = j, wave
        if const_expr(BLOCKS > 1):
            jb = j * BLOCKS + wave // 4
            w4 = wave % 4

        if const_expr(hooks is None):
            lds = fx.SharedAllocator().allocate(SharedStorage).peek()
            xq_base = fx.recast_iter(fx.Uint8, lds.xq.ptr)
            part_base = fx.recast_iter(fx.Uint8, lds.part.ptr)
            red_base = fx.recast_iter(fx.Uint8, lds.red.ptr)
            lut_base = fx.recast_iter(fx.Uint8, lds.lut.ptr)
        else:
            xq_base, part_base, red_base, lut_base = hooks.lds
        _lut_table_init(lut_base, tid)
        if const_expr(hooks is not None):
            hooks.begin(token, s, j)

        if const_expr(AG):
            tid32 = fx.Int32(tid)
            lane32 = tid32 & 63
            tab = _rsrc(_address(p_tab), 2 * AG * 8)
            if const_expr(hooks is None):
                want = (fx.Int32(_s_load(p_epoch, EPOCH_AT)) + 1) & _EPOCH_BITS
            else:
                want = hooks.want

            def push():
                # Push first, never wait before: every rank's rows go out whatever the peers do.
                dst = (rank + j) & (AG - 1)
                ag_push(
                    _rsrc(_address(p_x), m * (2 * K)),
                    _rsrc(_address(p_ids), m * (TOPK * 4)),
                    _rsrc(_address(p_tw), m * (TOPK * 4)),
                    _rsrc(_entry(tab, AG, 0, dst), M * REC),
                    m,
                    rank,
                    lane32,
                    wave,
                    K,
                    TOPK,
                )
                if const_expr(hooks is None):
                    _flag_peers(
                        [_rsrc(_entry(tab, AG, 1, dst), FLAG_BYTES)],
                        lambda: [want],
                        lambda p: (tid32 == 0).select(
                            (rank + ag_decode_flag0(AG)) * 4, fx.Int32(_DROP)
                        ),
                    )
                else:
                    hooks.push_flags(_rsrc(_entry(tab, AG, 1, dst), hooks.flag_bytes), tid32, j)

            _when((y == 0) & (j < AG), push)
            if const_expr(hooks is None):
                own_flags = _rsrc(_entry(tab, AG, 1, rank), FLAG_BYTES)
                flag_at = (token // m + ag_decode_flag0(AG)) * 4
            else:
                own_flags = _rsrc(_entry(tab, AG, 1, rank), hooks.flag_bytes)
                flag_at = hooks.flag_at

            def pending():
                seen = fx.Int32(_load(own_flags, flag_at, 0, 1, aux=SYS)[0])
                return _ballot_any(seen != want)

            err_rsrc = _rsrc(_address(p_err), 4)
            _wave0_wait(
                pending, limit, err_rsrc, p_err, lane32, wave, ERR_ENTRY, gave_up=False
            )
            own_inbox = _rsrc(_entry(tab, AG, 0, rank), M * REC)
            meta = fx.Int32(
                _load_if(own_inbox, lane32 < MW, token * REC + K + lane32 * 4, 1, aux=SYS)[0]
            )
            x_pieces = []
            for u in range_constexpr(X_LOADS):
                piece = tid32 + THREADS * u
                words = _load_if(
                    own_inbox, piece < X_CHUNKS, token * REC + piece * 16, 4, aux=SYS
                )
                x_pieces.append(Vec.from_elements(words, fx.Uint32).bitcast(fx.Int64))

            def meta_word(i):
                return fx.Int32(
                    rocdl.readlane(fx.Int32.ir_type, meta.ir_value(), fx.Int32(i).ir_value())
                )

            scale = meta_word(0).bitcast(fx.Float32)
            ag_first, ag_last, ag_route = meta_word(1), meta_word(1 + R), meta_word(1 + s)
            if const_expr(hooks is not None):
                _hook(hooks, "put_route", meta, lane32, token, (j == 0) & (s == 0))
            if const_expr(hooks is None):
                # The token's routing for the Down (slot 0, x 0): lanes 1 .. TOPK ids, then the weights.
                lead = (j == 0) & (s == 0)
                _store_if(
                    _rsrc(_address(p_ido), M * (TOPK * 4)),
                    [meta],
                    lead & (lane32 >= 1) & (lane32 <= TOPK),
                    (token * TOPK + lane32 - 1) * 4,
                )
                _store_if(
                    _rsrc(_address(p_two), M * (TOPK * 4)),
                    [meta],
                    lead & (lane32 > TOPK) & (lane32 < MW),
                    (token * TOPK + lane32 - (1 + TOPK)) * 4,
                )
        elif const_expr(PREQUANT):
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
            if const_expr(AG):
                expert = ag_last
                first = ag_first
            else:
                expert = ids[row + R]
                first = ids[row]
            ok = (expert == E) & (first >= 0)
            w_addr = _address(p_shared)
            w_records = ok.select(fx.Int64(N * K), fx.Int64(0))
            f_addr = _address(p_shared_scale) + fx.Int64(j * 16 + half * 8) * 4
            alive = ok.select(fx.Int32(1), fx.Int32(0))
        else:
            if const_expr(AG):
                expert = ag_route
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
                        _load(
                            d_rsrc,
                            d_voff,
                            d_soff + (p // 2) * D_BLOCK_BYTES,
                            2,
                            W_AUX,
                        )
                    )
            raws.append(_load(w_rsrc, w_voff, w_soff + p * S_BLOCK, 4, W_AUX))

        if const_expr(W16):
            # Routed load u: 128-K block kc0 + u // 2 of the gate (u even) or up rows; shared: as issue().
            kc0 = w4 * KCQ
            w16_base = (jb * KC + kc0) * W16_BLOCK_BYTES
            w_soff_s = (j * KB + wave * PAIRS) * S_BLOCK + half * 128
            d16_soff = (jb * KD + kc0 // 4) * W16_D_BLOCK_BYTES
            dws = [[None] * NDW for _ in range_constexpr(2)]

            def issue16(u, raws, either):
                # Block 4q decodes with delta dwords q and q + 1 (realigned): both issued before its weights.
                if const_expr(u % 8 == 0):
                    rocdl.sched_barrier(0)
                    for q in range_constexpr(u // 8 + int(u > 0), min(u // 8 + 2, NDW)):
                        for key in range_constexpr(2):
                            d_off = d16_soff + key * UPD16 + q * W16_D_BLOCK_BYTES
                            dws[key][q] = _load(d_rsrc, lane * 4, d_off, 1, W_AUX)[0]
                soff = w16_base + (u % 2) * UP16 + (u // 2) * W16_BLOCK_BYTES
                if const_expr(either):
                    soff = shared.select(w_soff_s + u * S_BLOCK, soff)
                raws.append(_load(w_rsrc, w_voff, soff, 4, W_AUX))

            for u in range_constexpr(PRE16):
                issue16(u, raws, True)
        else:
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

        if const_expr(STAGED):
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
                _put_f32(red_base, wave, amax)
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
                _stage_x(xq_base, tid, values, _quantizer(scale, 1), THREADS, X_PAIRS)
            else:
                _stage_x(xq_base, tid, values, _quantizer(scale), THREADS, X_PAIRS)
            gpu.barrier()

        accs = [fx.full(4, 0.0, fx.Float32), fx.full(4, 0.0, fx.Float32)]
        if const_expr(W16):
            for u in range_constexpr(PRE16, PREFETCH):
                issue16(u, raws, True)
            rocdl.sched_barrier(0)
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
        elif const_expr(W16):
            # Delta bytes realigned to the wave's first block (kc0 % 4 is wave-uniform): block i = byte i % 4.
            sel = fx.Uint32(0x03020100) + fx.Uint32(kc0 % 4) * fx.Uint32(0x01010101)
            # Lane group g: K 128 kc + 32g .. + 31 of the broadcast row (MMA c takes its 8c..8c + 7).
            x16 = kc0 * 128 + (lane // 16) * 32
            r_raws = list(raws)
            for i in range_constexpr(KCQ):
                if const_expr(0 < i):
                    for u in range_constexpr(
                        2 * i + PREFETCH - 2, min(2 * i + PREFETCH, 2 * KCQ)
                    ):
                        issue16(u, r_raws, False)
                if const_expr(i % 4 == 0):
                    q = i // 4
                    deltas16 = [
                        _perm(dws[key][min(q + 1, NDW - 1)], dws[key][q], sel)
                        for key in range_constexpr(2)
                    ]
                halves = [
                    _lds_load(xq_base, x16 + i * 128 + 16 * h, fx.Int64, 2, 16)
                    for h in range_constexpr(2)
                ]
                ops = []
                for key in range_constexpr(2):
                    lut = _lut_at(lut_base, deltas16[key], fx.Uint32(8 * (i % 4)))
                    raw = r_raws[2 * i + key]
                    ops.append(
                        _decode_pair([raw[0], raw[1]], lut)
                        + _decode_pair([raw[2], raw[3]], lut)
                    )
                for c in range_constexpr(4):
                    for key in range_constexpr(2):
                        accs[key] = _mfma(halves[c // 2][c % 2], ops[key][c], accs[key])
                rocdl.sched_barrier(0)
        else:
            x_off = (lane // 32) * 64 + ((lane % 32) // 8) * 16
            d_shift = fx.Uint32((lane // 32) * 8)
            r_raws, r_deltas = list(raws), list(deltas)
            for p in range_constexpr(PAIRS):
                if const_expr(0 < p and p + PREFETCH - 1 < PAIRS):
                    issue(p + PREFETCH - 1, r_raws, r_deltas)
                xop = _lds_load(xq_base, (kb0 + 2 * p) * 64 + x_off, fx.Int64, 2, 16)
                shift = d_shift + fx.Uint32(16 * (p % 2))
                accs = _row_block_pair_mfmas(
                    xop, r_raws[p], r_deltas[p // 2], lut_base, shift, accs
                )

        if shared:
            if lane < 16:
                _put_f32(part_base, wave * 16 + lane, Vec(accs[0])[0])
        elif const_expr(W16):
            # Row 0 of key k: the gate (k 0) / up partial of channel `lane` over this wave's K quarter.
            if lane < 16:
                for key in range_constexpr(2):
                    _put_f32(part_base, (w4 * 2 + key) * 16 + lane, Vec(accs[key])[0])
        else:
            if (lane < 8) | ((lane >= 40) & (lane < 48)):
                for h in range_constexpr(2):
                    _put_f32(
                        part_base, (wave * 2 + h) * 16 + lane % 16, Vec(accs[h])[0]
                    )
        gpu.barrier()
        if shared:
            if tid < 8:
                gate = _tree_sum(
                    [_get_f32(part_base, w * 16 + tid) for w in range_constexpr(4)]
                )
                up = _tree_sum(
                    [_get_f32(part_base, w * 16 + 8 + tid) for w in range_constexpr(4)]
                )
                gate, up = swiglu_clamp(
                    gate * ws_gate * scale, up * ws_up * scale, SWIGLU_LIMIT
                )
                if const_expr(hooks is None):
                    out = fx.make_view(
                        fxh._as_ptr(p_out, fx.Float32) + fx.Int64(row + R) * I,
                        fx.make_layout(I, 1),
                    )
                    out[j * 16 + half * 8 + tid] = _silu_mul(gate, up)
                else:
                    _hook(hooks, "put", row + R, j * 16 + half * 8 + tid, _silu_mul(gate, up))
        elif const_expr(W16):
            if tid < 16:
                gate = _tree_sum(
                    [_get_f32(part_base, w * 32 + tid) for w in range_constexpr(4)]
                )
                up = _tree_sum(
                    [_get_f32(part_base, w * 32 + 16 + tid) for w in range_constexpr(4)]
                )
                gate, up = swiglu_clamp(
                    gate * ws_gate * scale, up * ws_up * scale, SWIGLU_LIMIT
                )
                if const_expr(hooks is None):
                    out = fx.make_view(
                        fxh._as_ptr(p_out, fx.Float32) + fx.Int64(row + s) * I,
                        fx.make_layout(I, 1),
                    )
                    out[j * 16 + tid] = _silu_mul(gate, up)
                else:
                    _hook(hooks, "put", row + s, j * 16 + tid, _silu_mul(gate, up))
        else:
            if tid < 16 * BLOCKS:
                t, base = tid, 0
                if const_expr(BLOCKS > 1):
                    t = tid % 16
                    base = (tid // 16) * 4 * 32
                pcol = base + (t & 1) * 16 + t // 2
                parts = [
                    _get_f32(part_base, w * 32 + pcol)
                    + _get_f32(part_base, w * 32 + pcol + 8)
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
        if const_expr(hooks is not None):
            hooks.end()

    return SharedStorage, body, NJ_RUN // BLOCKS, SLOTS, THREADS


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
    W_AUX=0,
    W16=False,
    AG=0,
):
    """Decode Gate/Up launcher (x, topk_ids, w, w_delta, w_scale, out, aux0, aux1, M, [x_scale,] stream): out f32
    [M, TOPK, I] = SiLU(gate) * up per route (SWIGLU_LIMIT > 0 clamps gate, up), grid (I / (16 BLOCKS), M * SLOTS).
    N = 2I (gate rows first, I % 16 == 0), K = H (% 512); x BF16 [M, K] quantized in the kernel; w / w_delta in the
    A8W4 layout, w_scale f32 [E, N]; topk_ids int32 [M, TOPK] (-1: masked, out row 0); aux0, aux1 unread. SHARED:
    the shared FP8 expert (id E; live where the last id is E and the first is not -1) in the last column, aux0 =
    shared_w FP8 [N, K] as shuffle_weight(layout=(16, 16)), aux1 = shared_scale f32 [N]; PREQUANT: x FP8 [M, K]
    with x_scale f32 [M] (only then an argument). I_REAL: the real I of zero-padded weights (padded channels stored
    as 0). W_AUX: the weight loads' cache policy bits (2: non-temporal). W16 (BLOCKS 1, no I_REAL): w / w_delta in
    the 16-byte layout of common.py.
    AG = WORLD (SHARED, not PREQUANT; kernels.md 3.2 A): the ag_rs entry fused in, launcher (x, topk_ids, w, w_delta,
    w_scale, out, aux0, aux1, M, topk_weight, ids_out, tw_out, tab, parity, err, m, rank, limit, stream): x BF16
    [m, K] and topk_ids / topk_weight [m, TOPK] are this rank's rows (M = AG m); workgroups x < AG of row 0 push them
    to rank (rank + x) % AG's quant_ag inbox (compile_quant_ag's bytes, tab = Workspace.qtab) and set its flag word
    ag_decode_flag0 + rank to parity[epoch_index(K)] + 1 (the "dp" Down with EPOCH counts the calls); every
    workgroup waits for its token's flag (limit, ERR_ENTRY in err), reads the row from this rank's inbox, and those of
    slot 0, x 0 store the token's routing into ids_out / tw_out [M, TOPK] for the Down.
    """
    _, body, grid_x, SLOTS, THREADS = _gateup_decode_parts(
        N=N,
        K=K,
        TOPK=TOPK,
        E=E,
        SWIGLU_LIMIT=SWIGLU_LIMIT,
        SHARED=SHARED,
        PREQUANT=PREQUANT,
        BLOCKS=BLOCKS,
        I_REAL=I_REAL,
        W_AUX=W_AUX,
        W16=W16,
        AG=AG,
    )
    # Pointers a variant reads come first (one scalar load): the shared weight / scales in p_aux0 / p_aux1,
    # PREQUANT's x_scale after M.
    X_SCALE = fx.Pointer if SHARED and PREQUANT else fx.Constexpr
    AGP = fx.Pointer if AG else fx.Constexpr
    AGI = fx.Int32 if AG else fx.Constexpr
    name = swiglu_kernel_name(GATEUP_AG_NAME if AG else "a8w4_gateup_decode", SWIGLU_LIMIT)
    if AG:
        name = name or GATEUP_AG_NAME

    @flyc.kernel(name=name)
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
        p_tw: AGP = None,
        p_ido: AGP = None,
        p_two: AGP = None,
        p_tab: AGP = None,
        p_epoch: AGP = None,
        p_err: AGP = None,
        m: AGI = None,
        rank: AGI = None,
        limit: AGI = None,
    ):
        body(
            p_x,
            p_ids,
            p_weight,
            p_w_delta,
            p_w_scale,
            p_out,
            p_aux0,
            p_aux1,
            M,
            p_aux2,
            p_tw,
            p_ido,
            p_two,
            p_tab,
            p_epoch,
            p_err,
            m,
            rank,
            limit,
        )

    return launcher(
        a8w4_gateup_decode,
        lambda a: (grid_x, a["M"] * SLOTS, 1),
        (THREADS, 1, 1),
    )


def _down_mixed_waves(K, TOPK, SHARED):
    SPLIT = SHARED and (TOPK + 1) % 4 == 0 and down_decode_mixed_fits(K, TOPK + 1)
    return SPLIT, TOPK + 1 if SPLIT else TOPK


def down_decode_mixed_prefetch(K, SHARED):
    KB = K // 64
    return min(KB, KB if SHARED else 3)


def down_decode_mixed_storage(K, TOPK, SHARED=True):
    _, WAVES = _down_mixed_waves(K, TOPK, SHARED)
    return _down_storage(WAVES * K, TOPK * 32, WAVES * _LUT_BYTES)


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
    W_AUX=0,
    W16=False,
    hooks=None,
    W2H=0,
    PRE=False,
):
    """Body of the decode Down that quantizes its f32 mid rows itself: one wave per routing column, 32 channels of
    a token per workgroup, partials into LDS; returns (tid, j, token, part_base) for down_decode_mixed_sum (after a
    barrier). SHARED: last column = the shared FP8 expert (p_shared, p_shared_scale). W_AUX: the weight loads' cache
    policy bits. W16 (SHARED, K % 128 == 0): the routed weights in the 16-byte layout (common.py), all loads issued
    first. hooks (compile_decode_fused; 8-byte layout): tid, j, token and lds (mq, part, lut bases) given, p_mid
    unread: mids(row, lane) returns this lane's values of mid row `row` after the wave's weight loads are issued; with
    a route(col, lane, wave) (every wave calls it) the column's (expert, weight, first id) come from it, p_ids and
    p_topk_weight unread.
    W2H = WORLD (compile_decode_fused_h; hooks, SHARED, K % 512 == 64): the routed weights are w2h (16-byte layout of
    WORLD x K in down_lm G128's K order: every slice's full 128-K blocks, then the slices' 64-K tails, two a block)
    and K is slice hooks.z of it: its full blocks and its tail's half, all loads issued first. PRE (W2H): the routed
    waves decode those weights before mids() (held in VGPRs); outputs bitwise unchanged."""
    KB = K // 64
    KBP = KP // 64
    KQ = delta_dwords(K)
    R = TOPK - 1 if SHARED else TOPK  # routed columns
    W_BYTES = weight_bytes(N, K)
    D_BYTES = delta_bytes(N, K)
    S_BLOCK = 2 * W_BLOCK_BYTES
    SPLIT, _ = _down_mixed_waves(K, TOPK, SHARED)
    TAIL = _decode_tail(K, K_REAL)

    assert hooks is None or not W16
    assert not W2H or (hooks is not None and SHARED and K % 512 == 64), (W2H, K)
    assert W2H or not PRE
    # j: 16-row blocks 2 j and 2 j + 1
    if const_expr(hooks is None):
        tid, lane, wave, j, token, mq_base, part_base, lut_base = _down_prologue(
            Storage, _LUT_BYTES
        )
    else:
        tid, lane, wave, j, token, mq_base, part_base, lut_base = _down_hooked(
            hooks, _LUT_BYTES
        )
    _lut_table_init(lut_base, lane)

    route = None if hooks is None else getattr(hooks, "route", None)
    if const_expr(route is None):
        ids = fx.recast_iter(fx.Int32, fxh._as_ptr(p_ids))
        tws = fx.recast_iter(fx.Float32, fxh._as_ptr(p_topk_weight))
    row = token * TOPK
    col = wave
    if const_expr(SPLIT):
        col = (wave < R).select(wave, fx.Int32(R))
    if const_expr(route is None):
        expert = ids[row + col]
        weight = tws[row + col]
        first = ids[row]
    else:
        expert, weight, first = route(col, lane, wave)
    x_off = (lane // 16) * 16
    # Each branch loads its own row: code common to both would be hoisted above the branch and delay the weight loads.
    shared = ((wave >= R) if SPLIT else (wave == R)) if SHARED else _never()
    if shared:
        if const_expr(hooks is None):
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
                        W_AUX,
                    )
                )

        for i in range_constexpr(PREFETCH):
            issue_shared(i)
        factors = [
            _load(s_rsrc, (lane % 16) * 4, row_blocks[b] * 64, 1)[0].bitcast(fx.Float32)
            for b in range_constexpr(len(blocks))
        ]
        rocdl.sched_barrier(0)
        if const_expr(hooks is not None):
            mids = _hook(hooks, "mids", row + R, lane)
        amax, row_scale = _row_amax_scale(mids)
        if _fast_div_ok(amax):
            _stage_row(mq_base, stage, lane, mids, _quantizer(row_scale, 2))
        else:
            _stage_row(mq_base, stage, lane, mids, _quantizer(row_scale))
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
                _put_f32(part_base, R * 32 + blocks[b] * 16 + lane, totals[b])
    elif const_expr(W2H):
        base = wave * K
        NF = K // 128
        KT = W2H * K
        NKC, KDW = KT // 128, delta_dwords_w16(KT)
        z = hooks.z
        w_buf = expert_bytes(p_weight, expert, weight_bytes(N, KT), masked=True)
        d_buf = expert_bytes(p_w_delta, expert, delta_bytes_w16(N, KT), masked=True)
        g = lane // 16
        # Slice z's tail is half z % 2 of 128-K block kt: lane group g takes K 16g .. 16g + 15 of it, 8 bytes of lane
        # t_lane (its 32-K group's).
        kt = W2H * NF + z // 2
        t_lane = (2 * (z % 2) + g // 2) * 16 + lane % 16
        raws, tails, dfull, dtail = [[], []], [], [[], []], []
        for b in range_constexpr(2):
            rb = 2 * j + b
            for q in range_constexpr(NF // 4):
                d_off = (rb * KDW + NF // 4 * z + q) * W16_D_BLOCK_BYTES
                dfull[b].append(load_dword(d_buf, fx.Int32(lane * 4), fx.Int32(d_off), W_AUX)[0])
            for k in range_constexpr(NF):
                w_off = (rb * NKC + NF * z + k) * W16_BLOCK_BYTES
                raws[b].append(load_dwordx4(w_buf, fx.Int32(lane * 16), fx.Int32(w_off), W_AUX))
            d_off = (rb * KDW + kt // 4) * W16_D_BLOCK_BYTES
            dtail.append(load_dword(d_buf, fx.Int32(t_lane * 4), fx.Int32(d_off), W_AUX)[0])
            t_voff = fx.Int32(t_lane * 16 + (g % 2) * 8)
            tails.append(load_dwordx2(w_buf, t_voff, fx.Int32((rb * NKC + kt) * W16_BLOCK_BYTES), W_AUX))
        s_buf = expert_bytes(p_w_scale, expert, N * 4, masked=True)
        factors = [
            load_dword(s_buf, fx.Int32((lane % 16) * 4), fx.Int32((2 * j + b) * 64))[0]
            for b in range_constexpr(2)
        ]

        def decoded(b, k):
            # Block b's MFMA operands of 128-K block k of the slice (k == NF: its tail's half).
            if const_expr(k < NF):
                lut = _lut_at(lut_base, dfull[b][k // 4], fx.Uint32(8 * (k % 4)))
                raw = raws[b][k]
                ops = _decode_pair([raw[0], raw[1]], lut) + _decode_pair([raw[2], raw[3]], lut)
            else:
                lut = _lut_at(lut_base, dtail[b], fx.Uint32(8) * fx.Uint32(kt % 4))
                ops = _decode_pair([tails[b][0], tails[b][1]], lut)
            return ops

        rocdl.sched_barrier(0)
        pre = [[], []]
        if const_expr(PRE):
            # The LUT reads follow the other lanes' LUT stores (a fence); the asm keeps the decode ahead of mids().
            _wave_fence()
            for k in range_constexpr(NF + 1):
                for b in range_constexpr(2):
                    pre[b].append(decoded(b, k))
            _keep([op for ops_b in pre for ops in ops_b for op in ops], "v")
            rocdl.sched_barrier(0)
        mids = _hook(hooks, "mids", row + wave, lane)
        amax, row_scale = _row_amax_scale(mids)
        if _fast_div_ok(amax):
            _stage_row(mq_base, base, lane, mids, _quantizer(row_scale, 2))
        else:
            _stage_row(mq_base, base, lane, mids, _quantizer(row_scale))
        _wave_fence()
        x16 = base + g * 32
        accs = [fx.full(4, 0.0, fx.Float32), fx.full(4, 0.0, fx.Float32)]
        for k in range_constexpr(NF + 1):
            if const_expr(k < NF):
                halves = [
                    _lds_load(mq_base, x16 + k * 128 + 16 * h, fx.Int64, 2, 16)
                    for h in range_constexpr(2)
                ]
                xop = [halves[c // 2][c % 2] for c in range_constexpr(4)]
            else:
                xt = _lds_load(mq_base, base + NF * 128 + g * 16, fx.Int64, 2, 16)
                xop = [xt[0], xt[1]]
            for b in range_constexpr(2):
                if const_expr(PRE):
                    ops = pre[b][k]
                else:
                    ops = decoded(b, k)
                for c in range_constexpr(len(xop)):
                    accs[b] = _mfma(xop[c], ops[c], accs[b])
        # A masked route adds nothing, whatever its routing weight (it read no weights above).
        totals = [
            (expert >= 0).select(
                Vec(accs[b])[0]
                * fx.Uint32(factors[b]).bitcast(fx.Float32)
                * row_scale
                * weight,
                fx.Float32(0.0),
            )
            for b in range_constexpr(2)
        ]
        if lane < 16:
            for b in range_constexpr(2):
                _put_f32(part_base, wave * 32 + b * 16 + lane, totals[b])
    elif const_expr(W16):
        base = wave * K
        mid = fx.make_view(
            fxh._as_ptr(p_mid, fx.Float32) + fx.Int64(row + wave) * K,
            fx.make_layout(K, 1),
        )
        mids = [mid[lane + 64 * u] for u in range_constexpr(KB)]
        KC = K // 128
        KD = delta_dwords_w16(K)
        w_buf = expert_bytes(p_weight, expert, W_BYTES, masked=True)
        d_buf = expert_bytes(p_w_delta, expert, delta_bytes_w16(N, K), masked=True)
        w16_voff, d16_voff = fx.Int32(lane * 16), fx.Int32(lane * 4)
        # Block b's lane 16g + i: row i of 16-row block 2j + b, K 32g..32g+31 of each 128-K block; all issued here.
        raws, deltas = [[], []], [[], []]
        for kc in range_constexpr(KC):
            for b in range_constexpr(2):
                if const_expr(kc % 4 == 0):
                    d_off = ((2 * j + b) * KD + kc // 4) * W16_D_BLOCK_BYTES
                    deltas[b].append(
                        load_dword(d_buf, d16_voff, fx.Int32(d_off), W_AUX)[0]
                    )
                w_off = ((2 * j + b) * KC + kc) * W16_BLOCK_BYTES
                raws[b].append(load_dwordx4(w_buf, w16_voff, fx.Int32(w_off), W_AUX))
        s_buf = expert_bytes(p_w_scale, expert, N * 4, masked=True)
        factors = [
            load_dword(s_buf, fx.Int32((lane % 16) * 4), fx.Int32((2 * j + b) * 64))[0]
            for b in range_constexpr(2)
        ]
        rocdl.sched_barrier(0)
        amax, row_scale = _row_amax_scale(mids)
        if _fast_div_ok(amax):
            _stage_row(mq_base, base, lane, mids, _quantizer(row_scale, 2))
        else:
            _stage_row(mq_base, base, lane, mids, _quantizer(row_scale))
        _wave_fence()
        x16 = base + (lane // 16) * 32
        accs = [fx.full(4, 0.0, fx.Float32), fx.full(4, 0.0, fx.Float32)]
        for kc in range_constexpr(KC):
            halves = [
                _lds_load(mq_base, x16 + kc * 128 + 16 * h, fx.Int64, 2, 16)
                for h in range_constexpr(2)
            ]
            xop = [halves[c // 2][c % 2] for c in range_constexpr(4)]
            ops = []
            for b in range_constexpr(2):
                lut = _lut_at(lut_base, deltas[b][kc // 4], fx.Uint32(8 * (kc % 4)))
                raw = raws[b][kc]
                ops.append(
                    _decode_pair([raw[0], raw[1]], lut)
                    + _decode_pair([raw[2], raw[3]], lut)
                )
            for c in range_constexpr(4):
                for b in range_constexpr(2):
                    accs[b] = _mfma(xop[c], ops[b][c], accs[b])
        # A masked route adds nothing, whatever its routing weight (it read no weights above).
        totals = [
            (expert >= 0).select(
                Vec(accs[b])[0]
                * fx.Uint32(factors[b]).bitcast(fx.Float32)
                * row_scale
                * weight,
                fx.Float32(0.0),
            )
            for b in range_constexpr(2)
        ]
        if lane < 16:
            for b in range_constexpr(2):
                _put_f32(part_base, wave * 32 + b * 16 + lane, totals[b])
    else:
        base = wave * K
        if const_expr(hooks is None):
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
                        W_AUX,
                    )
                )
            raws.append(
                load_dwordx4(
                    w_buf,
                    w_voff_tail if TAIL and i == KB - 1 else w_voff,
                    fx.Int32((2 * j * KB + i) * W_BLOCK_BYTES),
                    W_AUX,
                )
            )

        for i in range_constexpr(PREFETCH):
            issue_routed(i)
        s_buf = expert_bytes(p_w_scale, expert, N * 4, masked=True)
        factors = load_dwordx2(s_buf, s_voff, fx.Int32(j * 128))
        rocdl.sched_barrier(0)
        if const_expr(hooks is not None):
            mids = _hook(hooks, "mids", row + wave, lane)
        amax, row_scale = _row_amax_scale(mids)
        if _fast_div_ok(amax):
            _stage_row(mq_base, base, lane, mids, _quantizer(row_scale, 2))
        else:
            _stage_row(mq_base, base, lane, mids, _quantizer(row_scale))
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
                _put_f32(part_base, wave * 32 + _pair_channel(lane, h), totals[h])
    return tid, j, token, part_base


def down_decode_mixed_sum(TOPK, part_base, c):
    parts = [_get_f32(part_base, w * 32 + c) for w in range_constexpr(TOPK)]
    return _tree_sum(parts)


SENTINEL = -1  # 0xFFFFFFFF
MAX_M = 32


def inbox_words(N, WORLD):
    return 2 * WORLD * MAX_M * N


def epoch_index(N):
    # The fused entry's call counter in the parity array, after the blocks' parities: the "dp" Down with EPOCH adds 1.
    return MAX_M * (N // 16)


def down_name(DEST, PAIRED=False, MIXED=False):
    pq = "_pq" if PAIRED else ""
    return tp_name("a8w4_down_decode" + pq + ("_mixed" if MIXED else ""), DEST)


def _exchange_state(blk, WORLD, p_tab, p_parity, p_err):
    words = [_s_load(p_parity, blk), _s_load(p_err, 0)]
    for q in range(0, 2 * WORLD, 4):
        row = _s_load(p_tab, q, count=4)
        words += [fx.Int32(row[i]) for i in range(4)]
    return words


def _exchange(partial, lane, jj, token, M, p_out, sync, tail):
    p_tab, p_parity, p_err, rank, limit = sync
    N, NB, BLKS, WORLD, DEST, EPOCH = tail
    # Sources per lane: lane 16 g + c sends to and polls ranks g, g + 4, ...
    R = max(1, WORLD // 4)
    blk = token * NB + jj
    state = _exchange_state(blk, WORLD, p_tab, p_parity, p_err)
    y = partial()
    _keep(state)
    buf, err = state[0], state[1]
    bases = [
        _pack64(fx.Uint32(state[2 + 2 * s]), fx.Uint32(state[3 + 2 * s]))
        for s in range(WORLD)
    ]
    src = lane // 16
    c = lane % 16
    srcs = [src] + [src + fx.Int32(4 * k) for k in range(1, R)]
    peers = [(s < WORLD) & (s != rank) for s in srcs]
    if DEST == "ar":
        sends, recvs, writes = peers, peers, lane < 16
    else:
        home = _home(token, M, WORLD)
        sends = [p & (s == home) for p, s in zip(peers, srcs)]
        recvs = [p & (rank == home) for p in peers]
        writes = (lane < 16) & (rank == home)
    slot_ranks = [(s < WORLD).select(s, rank) for s in srcs]

    def word(base, s):
        return base + fx.Int64((((buf * WORLD + s) * BLKS + blk) * 16 + c) * 4)

    def peer_base(k):
        if R == 1:
            return _pick(bases, slot_ranks[0])
        return _pick(bases[4 * k : 4 * k + 4], src)

    bits = y.bitcast(fx.Int32)
    # A computed sentinel is sent as 0x7FFFFFFF (also NaN): the data is its own flag.
    bits = (bits == fx.Int32(SENTINEL)).select(fx.Int32(0x7FFFFFFF), bits)
    for k in range(R):
        _when(
            sends[k],
            lambda k=k: store_i32_global_system_monotonic(
                word(peer_base(k), rank), bits
            ),
        )
    mine = _pick(bases, rank)
    owns = [word(mine, s) for s in slot_ranks]

    def poll():
        seen = [fx.Int32(load_i32_global_system(o)) for o in owns]
        pending = None
        for r, s in zip(recvs, seen):
            p = r & (s == fx.Int32(SENTINEL))
            pending = p if pending is None else pending | p
        return _ballot_any(pending), seen

    late, seen = _spin(poll, (err != fx.Int32(0)).select(fx.Int32(0), limit), carry=R)
    for r, o in zip(recvs, owns):
        _when(r, lambda o=o: store_i32_global_system_monotonic(o, fx.Int32(SENTINEL)))

    # Rank order 0..WORLD-1 in f32 on every rank: rank s's partial sits in lane 16 (s % 4) + c of seen[s // 4].
    total = None
    for s in range(WORLD):
        v = fx.Int32(
            gpu.shuffle_idx(seen[s // 4], fx.Int32(16 * (s % 4)) + c, 64)
        ).bitcast(fx.Float32)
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
    if EPOCH:

        def bump():
            counter = fx.recast_iter(fx.Int32, fxh._as_ptr(p_parity))
            counter[BLKS] = counter[BLKS] + fx.Int32(1)

        _when((blk == 0) & (lane == 0), bump)


def _exchange_mixed(TOPK, args, M, p_out, sync, tail, W_AUX=0, W16=False):
    if W16:
        tid, j, token, part_base = down_decode_mixed_partials(
            *args, W_AUX=W_AUX, W16=True
        )
    elif W_AUX:
        tid, j, token, part_base = down_decode_mixed_partials(*args, W_AUX=W_AUX)
    else:
        tid, j, token, part_base = down_decode_mixed_partials(*args)
    gpu.barrier()

    def wave():
        sub = _wave_index(tid)
        lane = tid % 64

        def partial():
            return down_decode_mixed_sum(TOPK, part_base, sub * 16 + lane % 16)

        _exchange(partial, lane, 2 * j + sub, token, M, p_out, sync, tail)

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
    EPOCH=False,
):
    """Launcher (mid, mid_scale, topk_ids, topk_weight, w, w_delta, w_scale, out, M, tab, parity, err, rank, limit,
    [shared_w, shared_scale,] stream): the decode Down of M <= MAX_M tokens whose epilogue sums the f32 partials over
    WORLD (2, 4 or 8) ranks into out BF16 [M, N] ("dp": only a token's home rank writes its row). Single-slot: quantizes
    its f32 mid rows itself, one wave per routing column (WAVES == TOPK; mid_scale unread); PAIRED: slot pairs of
    row_quant_decode's mid and mid_scale; MIXED = (E, KP), PAIRED only: the shared expert in the last column and wave
    (shared_w, shared_scale: MIXED only). K_REAL: real K of a zero-padded K; parity int32 [MAX_M * N / 16] (EPOCH,
    "dp" only: one more word, epoch_index(N), counting the calls for the fused entry's Gate/Up).
    """
    assert WORLD in (2, 4, 8), WORLD  # lanes 16 g + c of one wave cover ranks g, g + 4
    assert DEST in DESTS, DEST
    assert not EPOCH or DEST == "dp", DEST
    assert (
        N % (16 if PAIRED else 32) == 0 and K % 64 == 0
    ), f"unsupported Down decode shape N={N} K={K}"
    assert MIXED is None or PAIRED
    mixed = MIXED is not None
    NB = N // 16
    tail = (N, NB, MAX_M * NB, WORLD, DEST, EPOCH)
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
        MIX = (N, K, K, TOPK, 0, False, PREFETCH, Storage)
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
        sync,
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
                tid < 64, lambda: _exchange(total, tid, j, token, M, p_out, sync, tail)
            )
        else:
            ptrs = (p_mid, p_ids, p_topk_weight, p_weight, p_w_delta, p_w_scale)
            args = (*MIX, *ptrs, p_weight, p_w_scale, K_REAL)
            _exchange_mixed(TOPK, args, M, p_out, sync, tail)

    SP = fx.Pointer if mixed else fx.Constexpr

    @flyc.kernel(name=down_name(DEST, PAIRED, mixed))
    def kernel(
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

    return launcher(kernel, lambda a: (grid_x, a["M"], 1), (64 * WAVES, 1, 1))


@functools.cache
def compile_down_decode_mixed_tp(
    *, N, K, KP, TOPK, E, WORLD, DEST="ar", W_AUX=0, W16=False, EPOCH=False
):
    """Launcher (mid, topk_ids, topk_weight, w, w_delta, w_scale, shared_w, shared_scale, out, M, tab, parity, err,
    rank, limit, stream): the mixed decode Down (shared FP8 expert = last TOPK column) with compile_down_decode_tp's
    exchange (and EPOCH); W_AUX: the weight loads' cache policy bits (2: non-temporal); W16: w / w_delta in the
    16-byte layout."""
    assert WORLD in (2, 4, 8), WORLD
    assert DEST in DESTS, DEST
    assert not EPOCH or DEST == "dp", DEST
    assert (
        N % 32 == 0 and KP % 64 == 0 and KP >= K and down_decode_mixed_fits(K, TOPK)
    ), f"unsupported mixed Down decode shape N={N} K={K} KP={KP} TOPK={TOPK}"
    assert not W16 or K % 128 == 0, f"the 16-byte layout needs K % 128 == 0, got {K}"
    NB = N // 16
    tail = (N, NB, MAX_M * NB, WORLD, DEST, EPOCH)
    _, WAVES = _down_mixed_waves(K, TOPK, True)
    PREFETCH = down_decode_mixed_prefetch(K, True)
    Storage = down_decode_mixed_storage(K, TOPK, True)
    MIX = (N, K, KP, TOPK, E, True, PREFETCH, Storage)

    @flyc.kernel(name=down_name(DEST, MIXED=True))
    def kernel(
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
        ptrs = (p_mid, p_ids, p_topk_weight, p_weight, p_w_delta, p_w_scale)
        args = (*MIX, *ptrs, p_shared, p_shared_scale)
        sync = (p_tab, p_parity, p_err, rank, limit)
        _exchange_mixed(TOPK, args, M, p_out, sync, tail, W_AUX, W16)

    return launcher(kernel, lambda a: (N // 32, a["M"], 1), (64 * WAVES, 1, 1))


FUSED_NAME = "a8w4_decode_fused_ar"


def fused_landing_words(TOPK, I):
    # compile_decode_fused's mid landing: [2 (parity), MAX_M * TOPK rows, I] f32, SENTINEL where empty.
    return 2 * MAX_M * TOPK * I


def fused_parity_words(TOPK, I, H):
    # compile_decode_fused's parity words: one per Gate/Up task (MAX_M tokens x TOPK + 1 rows x I / 16), one per Down
    # workgroup (MAX_M x H / 32); compile_decode_fused_h's too (its H / 32 Down workgroups a token).
    return MAX_M * (TOPK + 1) * (I // 16), MAX_M * (H // 32)


FUSED_H_NAME = "a8w4_decode_fused_h_ar"


def fused_h_name(DEST, AG=0):
    # compile_decode_fused_h's symbol and label: FUSED_H_NAME ("ar"), a8w4_decode_fused_h[_ag]_rs ("dp"; AG: the entry
    # fused in).
    return tp_name("a8w4_decode_fused_h" + ("_ag" if AG else ""), DEST)


def fused_h_landing_words(TOPK, I, WORLD):
    # compile_decode_fused_h's mid landing: [2 (parity), WORLD (source rank), MAX_M * TOPK rows, I] f32, then (the "dp"
    # entry, AG) the tokens' routing [2 (parity), MAX_M, 2 TOPK] (ids + 1, weights); SENTINEL where empty.
    return 2 * WORLD * MAX_M * TOPK * I + 2 * MAX_M * 2 * TOPK


def fused_h_exit_words(H, WORLD):
    # compile_decode_fused_h's exit slots: [2 (parity), WORLD (source rank), MAX_M, H / WORLD / 16, WORLD (slice), 16]
    # f32, SENTINEL where empty.
    return 2 * WORLD * MAX_M * H


# compile_decode_fused_h AG's entry flags in every rank's flag buffer: word p * (MAX_M / WORLD) + i = row i of rank p's
# m rows landed (the value: its call counter of that row).
FUSED_FLAG_BYTES = MAX_M * 4


def fused_entry_words(TOPK, I, WORLD):
    # compile_decode_fused_h AG's call counters (0 at first): per Gate/Up task of a source row (rank p, row i < MAX_M /
    # WORLD; TOPK + 1 rows x I / 16 channel blocks), then per pusher x (into rank rank + x) and row i.
    return MAX_M * (TOPK + 1) * (I // 16), MAX_M


def _fused_pair(token, m, WORLD):
    # (source rank, row) of a token of an ag_rs batch of m rows a rank, as one index.
    src = token // m
    return src * (MAX_M // WORLD) + token - src * m


def _spin_from(init, poll, limit, sleep=1):
    # Spin from already loaded words until none is SENTINEL (wave ballot) or `limit` passes; poll() reloads them.
    # Returns (words, still pending).
    loc = ir.Location.unknown()
    i32 = fx.Int32.ir_type
    n = len(init)
    start = memrealtime()
    loop = scf.WhileOp([i32] * n, [fx.Int32(v).ir_value() for v in init], loc=loc)
    loop.regions[0].blocks.append(*([i32] * n), arg_locs=[loc] * n)
    loop.regions[1].blocks.append(*([i32] * n), arg_locs=[loc] * n)
    before, after = loop.regions[0].blocks[0], loop.regions[1].blocks[0]

    def pending(vals):
        p = None
        for v in vals:
            q = v == fx.Int32(SENTINEL)
            p = q if p is None else p | q
        return _ballot_any(p)

    with ir.InsertionPoint(before):
        vals = [fx.Int32(a) for a in before.arguments]
        elapsed = (memrealtime() - start) >> _LIMIT_SHIFT
        go = pending(vals) & (elapsed < fx.Int64(limit))
        scf.ConditionOp(_raw(go), [v.ir_value() for v in vals], loc=loc)
    with ir.InsertionPoint(after):
        rocdl.s_sleep(sleep)
        scf.YieldOp([fx.Int32(v).ir_value() for v in poll()], loc=loc)
    out = [fx.Int32(r) for r in loop.results]
    return out, pending(out)


def _flip(p_par, at, par):
    fx.recast_iter(fx.Int32, fxh._as_ptr(p_par))[at] = par ^ fx.Int32(1)


class _GateUpLand:
    # compile_decode_fused's Gate/Up hooks (_gateup_decode_parts): the mid's values go to the landing [par, row, I]
    # (data is the flag; a computed SENTINEL goes as 0x7FFFFFFF, also NaN) and the other parity's same words back to
    # SENTINEL (read by the previous call: done, kernels run in order); par = the task's gpar word (by token, slot,
    # channel block), flipped by end(). entry = (p_ecnt, p_pcnt, m, rank, WORLD) (compile_decode_fused_h AG): the flag
    # value a task waits for is its call counter of its token's source row (rank p, row i) + 1; pushers flag rows i < m
    # with their own counters of row i + 1 (no counter is shared within a call: later workgroups would read it bumped).
    rotate = False

    def __init__(self, tid, j, y, lds, land, p_gpar, NJ, SLOTS, LROWS, I, entry=None):
        self.tid, self.j, self.y, self.lds = tid, j, y, lds
        self._land, self._gpar, self._nj, self._slots, self._lrows, self._i = land, p_gpar, NJ, SLOTS, LROWS, I
        self._entry = entry
        self.flag_bytes = FUSED_FLAG_BYTES

    def begin(self, token, s, j):
        self._blk = (token * self._slots + s) * self._nj + j
        self._par = fx.Int32(_s_load(self._gpar, self._blk))
        if self._entry is None:
            _keep([self._par])
            return
        p_ecnt, _, m, _, WORLD = self._entry
        pair = _fused_pair(token, m, WORLD)
        self._cblk = (pair * self._slots + s) * self._nj + j
        self._cnt = fx.Int32(_s_load(p_ecnt, self._cblk))
        _keep([self._par, self._cnt])
        self.want = (self._cnt + 1) & _EPOCH_BITS
        self.flag_at = pair * 4

    def push_flags(self, flags, tid, x):
        # Pusher x (into rank (rank + x)'s inbox): lane i < m flags row i of this rank with its counter (x, i) + 1.
        _, p_pcnt, m, rank, WORLD = self._entry
        rows = MAX_M // WORLD
        live = tid < m
        cnt = _rsrc(_address(p_pcnt), WORLD * rows * 4)
        seen = fx.Int32(_load_if(cnt, live, (x * rows + tid) * 4, 1)[0]) + 1
        _flag_peers(
            [flags], lambda: [seen & _EPOCH_BITS], lambda p: live.select((rank * rows + tid) * 4, fx.Int32(_DROP))
        )
        _store_if(cnt, [seen], live, (x * rows + tid) * 4)

    def put_route(self, meta, lane, token, lead):
        # The token's lead task (slot 0, x 0): its routing from the inbox record (lanes 1 .. 2 TOPK: ids, then weights)
        # to the routing words after the landing [par, token] as ids + 1 and weight bits (data is the flag), the other
        # parity's back to SENTINEL.
        W = 2 * (self._slots - 1)
        base = self._land + fx.Int64(2 * self._lrows * self._i) * 4

        def word(par):
            return base + fx.Int64((par * MAX_M + token) * W + lane - 1) * 4

        def store():
            bits = (lane <= W // 2).select(meta + 1, meta)
            bits = (bits == fx.Int32(SENTINEL)).select(fx.Int32(0x7FFFFFFF), bits)
            store_i32_global_system_monotonic(word(self._par), bits)
            store_i32_global_system_monotonic(word(self._par ^ fx.Int32(1)), fx.Int32(SENTINEL))

        _when(lead & (lane >= 1) & (lane <= W), store)

    def _word(self, par, row, ch):
        return self._land + fx.Int64((par * self._lrows + row) * self._i + ch) * 4

    def put(self, row, ch, value):
        bits = value.bitcast(fx.Int32)
        bits = (bits == fx.Int32(SENTINEL)).select(fx.Int32(0x7FFFFFFF), bits)
        store_i32_global_system_monotonic(self._word(self._par, row, ch), bits)
        other = self._par ^ fx.Int32(1)
        store_i32_global_system_monotonic(self._word(other, row, ch), fx.Int32(SENTINEL))

    def end(self):
        _when(self.tid == 0, lambda: _flip(self._gpar, self._blk, self._par))
        if self._entry is not None:
            ecnt = fx.recast_iter(fx.Int32, fxh._as_ptr(self._entry[0]))

            def bump():
                ecnt[self._cblk] = self._cnt + 1

            _when(self.tid == 0, bump)


class _GateUpPush(_GateUpLand):
    # compile_decode_fused_h's Gate/Up hooks: this rank's landing words of the other parity, every source's, back to
    # SENTINEL (read by the previous call reaching the token: done), then the value (as _GateUpLand's) to every rank's
    # landing [par, rank, row, I] (land: this rank's landing; tab: int64 [WORLD] every rank's, as int32); entry: as
    # _GateUpLand's (its routing words after this rank's landing).
    def __init__(self, tid, j, y, lds, land, tab, p_gpar, NJ, SLOTS, LROWS, I, WORLD, rank, entry=None):
        super().__init__(tid, j, y, lds, land, p_gpar, NJ, SLOTS, WORLD * LROWS, I, entry)
        self._tab, self._world, self._rank, self._rows = tab, WORLD, rank, LROWS

    def begin(self, token, s, j):
        super().begin(token, s, j)
        words = []
        for q in range(0, 2 * self._world, 4):
            row = _s_load(self._tab, q, count=4)
            words += [fx.Int32(row[i]) for i in range(4)]
        _keep(words)
        self._bases = [_pack64(fx.Uint32(words[2 * d]), fx.Uint32(words[2 * d + 1])) for d in range(self._world)]

    def put(self, row, ch, value):
        bits = value.bitcast(fx.Int32)
        bits = (bits == fx.Int32(SENTINEL)).select(fx.Int32(0x7FFFFFFF), bits)
        other = self._par ^ fx.Int32(1)
        for q in range(self._world):
            store_i32_global_system_monotonic(self._word(other, q * self._rows + row, ch), fx.Int32(SENTINEL))
        at = fx.Int64(((self._par * self._world + self._rank) * self._rows + row) * self._i + ch) * 4
        for d in range(self._world):
            store_i32_global_system_monotonic(self._bases[d] + at, bits)


class _DownLand:
    # compile_decode_fused's Down hooks (down_decode_mixed_partials): mid row r polled at rows + r K f32 (system scope,
    # one word a lane until none is SENTINEL, then the row), bounded by limit (ERR_DECODE); z: compile_decode_fused_h's
    # slice of K. route (AG: the token's routing words at that address, 2 TOPK: ids + 1, weights) makes route() poll
    # them (data is the flag) instead of reading topk_ids / topk_weight.
    def __init__(self, tid, j, token, lds, rows, K, limit, p_err, z=None, route=None):
        self.tid, self.j, self.token, self.lds, self.z = tid, j, token, lds, z
        self._rows, self._k, self._limit, self._err = rows, K, limit, p_err
        self._route_at = route
        if route is not None:
            self.route = self._route

    def _route(self, col, lane, wave):
        at, TOPK = self._route_at
        rsrc = _rsrc(at, 2 * TOPK * 4)

        def poll():
            return [fx.Int32(_load_if(rsrc, lane < 2 * TOPK, lane * 4, 1, aux=SYS)[0])]

        words, late = _spin_from(poll(), poll, self._limit)
        _report_timeout(late & (lane == 0), self._err, ERR_DECODE)

        def word(i):
            return fx.Int32(rocdl.readlane(fx.Int32.ir_type, words[0].ir_value(), fx.Int32(i).ir_value()))

        return word(col) - 1, word(TOPK + col).bitcast(fx.Float32), word(0) - 1

    def mids(self, row, lane):
        K = self._k
        rsrc = _rsrc(self._rows + fx.Int64(row) * (K * 4), K * 4)

        def poll():
            return [fx.Int32(_load(rsrc, lane * 4, u * 256, 1, aux=SYS)[0]) for u in range(K // 64)]

        def poll0():
            return [fx.Int32(_load(rsrc, lane * 4, 0, 1, aux=SYS)[0])]

        _spin_from(poll0(), poll0, self._limit, sleep=4)
        words, late = _spin_from(poll(), poll, self._limit)
        _report_timeout(late & (lane == 0), self._err, ERR_DECODE)
        return [fx.Uint32(w).bitcast(fx.Float32) for w in words]


def _fused_regions(sizes, at=0):
    offs = []
    for n in sizes:
        offs.append(at)
        at += -(-n // 16) * 16
    return offs, at


@functools.cache
def compile_decode_fused(*, H, I, KP, TOPK, E, WORLD, SWIGLU_LIMIT=0.0, GUW=1, GU_W_AUX=0, DOWN_W_AUX=0):
    """Launcher (x, topk_ids, topk_weight, w1, w1_delta, w1_scale, shared_w1, shared_w1_scale, w2, w2_delta, w2_scale,
    shared_w2, shared_w2_scale, out, M, tab, parity, err, rank, limit, land, gpar, dpar, stream): the ar decode layer
    with the shared FP8 expert (last TOPK column) in one launch of 512-thread workgroups, kernels.md 3.2 A: workgroups
    [0, NG) run compile_a8w4_gateup_decode_mixed(W16, SHARED) tasks, GUW each (GUW 1: waves 4-7 end at once; NG =
    M (TOPK + 1) (I / 16) / GUW), their mid rows into land (int32 [fused_landing_words(TOPK, I)], SENTINEL at first;
    this rank only, no peer reads it); workgroups [NG, NG + M H / 32) the Down of compile_down_decode_mixed_tp (8-byte
    w2, WAVES TOPK + 1 == 8) with its exchange (ar; tab, parity, out: as there): weight loads first, then each wave polls
    its mid row in land. gpar / dpar int32 [fused_parity_words(TOPK, I, H)] (0 at first): one parity word per Gate/Up
    task and per Down workgroup, each flipped by its own work in every call reaching its token, so writer and readers
    of a row agree. Outputs bitwise the two kernels'. Deadlock-free by launch order: a Gate/Up task never waits and
    has a lower workgroup id than every Down."""
    LROWS = MAX_M * TOPK
    _, gu_body, NJ, SLOTS, THREADS = _gateup_decode_parts(
        N=2 * I, K=H, TOPK=TOPK, E=E, SWIGLU_LIMIT=SWIGLU_LIMIT, SHARED=True, W_AUX=GU_W_AUX, W16=True
    )
    SPLIT, WAVES = _down_mixed_waves(I, TOPK, True)
    assert THREADS == 256 and SPLIT and WAVES == 8, (I, TOPK)
    assert GUW in (1, 2) and (NJ * SLOTS) % GUW == 0 and H % 32 == 0 and KP % 64 == 0 and KP >= I, (GUW, H, KP)
    PREFETCH = down_decode_mixed_prefetch(I, True)
    DStorage = down_decode_mixed_storage(I, TOPK, True)
    MIX = (H, I, KP, TOPK, E, True, PREFETCH, DStorage)
    NJD, NB = H // 32, H // 16
    tail = (H, NB, MAX_M * NB, WORLD, "ar", False)
    TASKS = NJ * SLOTS // GUW
    # A workgroup runs Gate/Up tasks or a Down, never both: their LDS regions both from offset 0 of one buffer.
    GU_OFF, GU_BYTES = _fused_regions([H, 128 * 4, 4 * 4, _LUT_BYTES])
    DN_OFF, DN_BYTES = _fused_regions([WAVES * I, TOPK * 32 * 4, WAVES * _LUT_BYTES])

    @fx.struct
    class FusedStorage:
        buf: fx.Array[fx.Uint8, max(GUW * GU_BYTES, DN_BYTES), 16]

    @flyc.kernel(name=FUSED_NAME)
    def kernel(
        p_x: fx.Pointer,
        p_ids: fx.Pointer,
        p_tw: fx.Pointer,
        p_w1: fx.Pointer,
        p_w1_delta: fx.Pointer,
        p_w1_scale: fx.Pointer,
        p_shared_w1: fx.Pointer,
        p_shared_w1_scale: fx.Pointer,
        p_w2: fx.Pointer,
        p_w2_delta: fx.Pointer,
        p_w2_scale: fx.Pointer,
        p_shared_w2: fx.Pointer,
        p_shared_w2_scale: fx.Pointer,
        p_out: fx.Pointer,
        M: fx.Int32,
        p_tab: fx.Pointer,
        p_parity: fx.Pointer,
        p_err: fx.Pointer,
        rank: fx.Int32,
        limit: fx.Int32,
        p_land: fx.Pointer,
        p_gpar: fx.Pointer,
        p_dpar: fx.Pointer,
    ):
        b = fx.Int32(gpu.block_idx.x)
        tid = fx.Int32(gpu.thread_idx.x)
        lds = fx.SharedAllocator().allocate(FusedStorage).peek()
        buf = fx.recast_iter(fx.Uint8, lds.buf.ptr)
        land = _address(p_land)

        def at(off):
            return fx.add_offset(buf, fx.make_int_tuple(off))

        def gateup():
            h = _wave_index(tid) // 4

            def run():
                t = GUW * b + h
                bases = [at(h * GU_BYTES + o) for o in GU_OFF] if GUW > 1 else [at(o) for o in GU_OFF]
                hooks = _GateUpLand(tid - h * 256, t % NJ, t // NJ, bases, land, p_gpar, NJ, SLOTS, LROWS, I)
                gu_body(
                    p_x, p_ids, p_w1, p_w1_delta, p_w1_scale, p_land, p_shared_w1, p_shared_w1_scale, M, hooks=hooks
                )

            if const_expr(GUW == 2):
                run()
            else:
                _when(h == 0, run)

        def down():
            d = b - M * TASKS
            j0 = d % NJD
            par = fx.Int32(_s_load(p_dpar, d))
            rows = land + fx.Int64(par * (LROWS * I)) * 4
            hooks = _DownLand(tid, j0, d // NJD, [at(o) for o in DN_OFF], rows, I, limit, p_err)
            ptrs = (p_land, p_ids, p_tw, p_w2, p_w2_delta, p_w2_scale, p_shared_w2, p_shared_w2_scale)
            _, j, token, part_base = down_decode_mixed_partials(*MIX, *ptrs, W_AUX=DOWN_W_AUX, hooks=hooks)
            gpu.barrier()

            def wave():
                sub = _wave_index(tid)
                lane = tid % 64

                def partial():
                    return down_decode_mixed_sum(TOPK, part_base, sub * 16 + lane % 16)

                sync = (p_tab, p_parity, p_err, rank, limit)
                _exchange(partial, lane, 2 * j + sub, token, M, p_out, sync, tail)

            _when(tid < 128, wave)
            _when(tid == 0, lambda: _flip(p_dpar, d, par))

        _when(b < M * TASKS, gateup, down)

    return launcher(kernel, lambda a: (a["M"] * (TASKS + NJD), 1, 1), (512, 1, 1))


def _exit_quarters(partial, lane, jj, token, z, par, p_out, p_xtab, p_err, rank, limit, N, WORLD):
    # Lane 16 g + c sends y = partial() (column jj 16 + c of this rank's N, slice z) to rank g's slot [par, rank, token,
    # jj, z, c] and takes slice g of rank z's column from its own slot [par, z, token, jj, g, c] (this workgroup's y
    # where z == g == rank), resets it, sums the slices in order (the rank order of the TP exchange) and (g 0) stores
    # BF16 out[token, z N + jj 16 + c].
    NB = N // 16
    words = [_s_load(p_err, 0)]
    for q in range(0, 2 * WORLD, 4):
        row = _s_load(p_xtab, q, count=4)
        words += [fx.Int32(row[i]) for i in range(4)]
    y = partial()
    _keep(words)
    err = words[0]
    bases = [_pack64(fx.Uint32(words[1 + 2 * d]), fx.Uint32(words[2 + 2 * d])) for d in range(WORLD)]
    g, c = lane // 16, lane % 16

    def slot(src, q):
        return fx.Int64(((((par * WORLD + src) * MAX_M + token) * NB + jj) * WORLD + q) * 16 + c) * 4

    other = (g != rank) | (z != rank)
    bits = y.bitcast(fx.Int32)
    bits = (bits == fx.Int32(SENTINEL)).select(fx.Int32(0x7FFFFFFF), bits)
    _when(other, lambda: store_i32_global_system_monotonic(_pick(bases, g) + slot(rank, z), bits))
    own = _pick(bases, rank) + slot(z, g)

    def poll():
        v = fx.Int32(load_i32_global_system(own))
        return _ballot_any(other & (v == fx.Int32(SENTINEL))), [v]

    late, seen = _spin(poll, (fx.Int32(err) != fx.Int32(0)).select(fx.Int32(0), limit), carry=1)
    _when(other, lambda: store_i32_global_system_monotonic(own, fx.Int32(SENTINEL)))
    mine = other.select(seen[0], y.bitcast(fx.Int32))
    total = None
    for q in range(WORLD):
        v = fx.Int32(gpu.shuffle_idx(mine, fx.Int32(16 * q) + c, 64)).bitcast(fx.Float32)
        total = v if total is None else total + v

    def store_out():
        out = fx.make_view(
            fxh._as_ptr(p_out, fx.BFloat16) + fx.Int64(token) * (WORLD * N), fx.make_layout(WORLD * N, 1)
        )
        out[z * N + jj * 16 + c] = fxh._f32_to_bf16(total)

    _when(g == 0, store_out)
    _report_timeout(late & (lane == 0), p_err, ERR_DECODE)


def _exit_home(partial, lane, jj, token, z, par, p_out, p_xtab, p_err, rank, limit, N, WORLD, M):
    # _exit_quarters for a token of the ag_rs batch (M = WORLD m rows, token t's home rank t // m): only lane group
    # g = home sends y to the home's slot [par, rank, token, jj, z, c]; only the home rank's workgroups take, reset and
    # sum the 4 slices (in order) and store out[token, z N + jj 16 + c]: the other ranks never wait here.
    NB = N // 16
    words = [_s_load(p_err, 0)]
    for q in range(0, 2 * WORLD, 4):
        row = _s_load(p_xtab, q, count=4)
        words += [fx.Int32(row[i]) for i in range(4)]
    y = partial()
    _keep(words)
    err = words[0]
    bases = [_pack64(fx.Uint32(words[1 + 2 * d]), fx.Uint32(words[2 + 2 * d])) for d in range(WORLD)]
    g, c = lane // 16, lane % 16
    home = _home(token, M, WORLD)

    def slot(src, q):
        return fx.Int64(((((par * WORLD + src) * MAX_M + token) * NB + jj) * WORLD + q) * 16 + c) * 4

    other = (g != rank) | (z != rank)
    bits = y.bitcast(fx.Int32)
    bits = (bits == fx.Int32(SENTINEL)).select(fx.Int32(0x7FFFFFFF), bits)
    send = (g == home) & ((home != rank) | (z != rank))
    _when(send, lambda: store_i32_global_system_monotonic(_pick(bases, g) + slot(rank, z), bits))

    def take():
        own = _pick(bases, rank) + slot(z, g)

        def poll():
            v = fx.Int32(load_i32_global_system(own))
            return _ballot_any(other & (v == fx.Int32(SENTINEL))), [v]

        late, seen = _spin(poll, (fx.Int32(err) != fx.Int32(0)).select(fx.Int32(0), limit), carry=1)
        _when(other, lambda: store_i32_global_system_monotonic(own, fx.Int32(SENTINEL)))
        mine = other.select(seen[0], y.bitcast(fx.Int32))
        total = None
        for q in range(WORLD):
            v = fx.Int32(gpu.shuffle_idx(mine, fx.Int32(16 * q) + c, 64)).bitcast(fx.Float32)
            total = v if total is None else total + v

        def store_out():
            out = fx.make_view(
                fxh._as_ptr(p_out, fx.BFloat16) + fx.Int64(token) * (WORLD * N), fx.make_layout(WORLD * N, 1)
            )
            out[z * N + jj * 16 + c] = fxh._f32_to_bf16(total)

        _when(g == 0, store_out)
        _report_timeout(late & (lane == 0), p_err, ERR_DECODE)

    _when(home == rank, take)


@functools.cache
def compile_decode_fused_h(
    *, H, I, KP, TOPK, E, WORLD, SWIGLU_LIMIT=0.0, GUW=1, GU_W_AUX=0, DOWN_W_AUX=0, DEST="ar", PREQUANT=False, AG=0,
    PRE=False,
):
    """Launcher (x, topk_ids, topk_weight, w1, w1_delta, w1_scale, shared_w1, shared_w1_scale, w2h, w2h_delta,
    w2h_scale, shared_w2h, shared_w2h_scale, out, M, land, ltab, xtab, err, rank, limit, gpar, dpar, stream): the ar
    decode layer with the shared FP8 expert (last TOPK column) on the H-split w2 in one launch of 512-thread
    workgroups, kernels.md 3.2 A: workgroups [0, NG) run compile_decode_fused's Gate/Up tasks (GUW each) whose mid
    rows go to every rank's landing (int32 [fused_h_landing_words(TOPK, I, WORLD)] each, SENTINEL at first; land: this
    rank's, ltab: int64 [WORLD] every rank's, as int32); workgroup NG + (t (H / WORLD / 32) + j) WORLD + z the Down of
    token t, columns 32 j .. 32 j + 31 of this rank's rows rank H / WORLD .., K slice z (rank z's I): weight loads
    first, then each wave polls its mid row of rank z in land; its 32 partials go to every rank's exit slots (xtab:
    int64 [WORLD] every rank's int32 [fused_h_exit_words(H, WORLD)], SENTINEL at first), each rank summing the 4 slices
    of rank z's columns in slice order into out BF16 [M, H] (every rank). w2h: this rank's rows of the routed w2 over
    every rank's I (_convert of WORLD I in down_lm G128's K order, 16-byte layout: [E, ...], w2h_scale f32 [E, H /
    WORLD]); shared_w2h FP8 [WORLD, H / WORLD, KP] / shared_w2h_scale f32 [WORLD, H / WORLD]: slice z = rank z's
    shared w2 rows (shuffle_weight's layout, as compile_down_decode_mixed_tp reads them). gpar / dpar int32
    [fused_parity_words(TOPK, I, H)] (0 at first), as compile_decode_fused's. Outputs bitwise compile_decode_fused's
    on the TP w2 of the same weights (the mid quantized per row of each rank's I as there) where every 32-K group's
    E8M0 code is within MAX_DELTA of its w2h row's largest. Deadlock-free by launch order: a Gate/Up task never
    waits, a Down waits on Gate/Up tasks (lower ids) and on the slices of its (j, t) (adjacent ids). PRE ("ar"): the
    Down's routed waves decode their weights before polling the mid row (same outputs, more VGPRs).
    DEST "dp" (the ag_rs decode tier; symbol fused_h_name("dp")): x / topk_ids / topk_weight are every rank's M = WORLD
    m rows (quant_ag's), token t's slices go to its home rank t // m only, which alone sums them into out (its tokens'
    rows of [M, H]); outputs bitwise the ag_rs decode tier's two kernels. PREQUANT: x FP8 [M, H] with x_scale f32 [M]
    (one more launch argument after dpar). AG = WORLD ("dp", not PREQUANT): the ag_rs entry fused in as
    compile_a8w4_gateup_decode_mixed AG's (x, topk_ids, topk_weight: this rank's m rows; M = AG m; four more launch
    arguments after dpar: etab int64 [2, WORLD] as int32 -- every rank's quant_ag inbox and entry flags
    (FUSED_FLAG_BYTES, 0 at first) --, ecnt / pcnt int32 [fused_entry_words(TOPK, I, WORLD)] (0 at first), m), but
    each flag word is one source row's (rank p, row i) and holds a call counter of that row: per Gate/Up task and per
    pusher, each bumped by its own work in every call reaching that row; a token's lead task (slot 0, x 0) puts its
    routing after this rank's landing (parity as the mid rows'), which the token's Down workgroups poll before their
    weight loads. A Gate/Up task then waits for its row's entry flag; the pushers (the first AG tasks) push first."""
    assert DEST in DESTS, DEST
    assert not AG or (AG == WORLD and DEST == "dp" and not PREQUANT), (AG, WORLD, DEST, PREQUANT)
    assert not PRE or DEST == "ar", (PRE, DEST)
    LROWS = MAX_M * TOPK
    _, gu_body, NJ, SLOTS, THREADS = _gateup_decode_parts(
        N=2 * I, K=H, TOPK=TOPK, E=E, SWIGLU_LIMIT=SWIGLU_LIMIT, SHARED=True, PREQUANT=PREQUANT, W_AUX=GU_W_AUX,
        W16=True, AG=AG
    )
    SPLIT, WAVES = _down_mixed_waves(I, TOPK, True)
    N = H // WORLD
    assert THREADS == 256 and SPLIT and WAVES == 8, (I, TOPK)
    assert WORLD == 4 and I % 512 == 64 and N % 32 == 0 and KP % 64 == 0 and KP >= I, (WORLD, I, H, KP)
    assert GUW in (1, 2) and (NJ * SLOTS) % GUW == 0, GUW
    PREFETCH = down_decode_mixed_prefetch(I, True)
    DStorage = down_decode_mixed_storage(I, TOPK, True)
    MIX = (N, I, KP, TOPK, E, True, PREFETCH, DStorage)
    NJD = N // 32
    TASKS = NJ * SLOTS // GUW
    GU_OFF, GU_BYTES = _fused_regions([H, 128 * 4, 4 * 4, _LUT_BYTES])
    DN_OFF, DN_BYTES = _fused_regions([WAVES * I, TOPK * 32 * 4, WAVES * _LUT_BYTES])

    @fx.struct
    class FusedStorage:
        buf: fx.Array[fx.Uint8, max(GUW * GU_BYTES, DN_BYTES), 16]

    XS = fx.Pointer if PREQUANT else fx.Constexpr
    AGP = fx.Pointer if AG else fx.Constexpr
    AGI = fx.Int32 if AG else fx.Constexpr

    @flyc.kernel(name=fused_h_name(DEST, AG))
    def kernel(
        p_x: fx.Pointer,
        p_ids: fx.Pointer,
        p_tw: fx.Pointer,
        p_w1: fx.Pointer,
        p_w1_delta: fx.Pointer,
        p_w1_scale: fx.Pointer,
        p_shared_w1: fx.Pointer,
        p_shared_w1_scale: fx.Pointer,
        p_w2h: fx.Pointer,
        p_w2h_delta: fx.Pointer,
        p_w2h_scale: fx.Pointer,
        p_shared_w2h: fx.Pointer,
        p_shared_w2h_scale: fx.Pointer,
        p_out: fx.Pointer,
        M: fx.Int32,
        p_land: fx.Pointer,
        p_ltab: fx.Pointer,
        p_xtab: fx.Pointer,
        p_err: fx.Pointer,
        rank: fx.Int32,
        limit: fx.Int32,
        p_gpar: fx.Pointer,
        p_dpar: fx.Pointer,
        p_xs: XS = None,
        p_etab: AGP = None,
        p_ecnt: AGP = None,
        p_pcnt: AGP = None,
        m: AGI = None,
    ):
        b = fx.Int32(gpu.block_idx.x)
        tid = fx.Int32(gpu.thread_idx.x)
        lds = fx.SharedAllocator().allocate(FusedStorage).peek()
        buf = fx.recast_iter(fx.Uint8, lds.buf.ptr)
        land = _address(p_land)

        def at(off):
            return fx.add_offset(buf, fx.make_int_tuple(off))

        def gateup():
            h = _wave_index(tid) // 4

            def run():
                t = GUW * b + h
                bases = [at(h * GU_BYTES + o) for o in GU_OFF] if GUW > 1 else [at(o) for o in GU_OFF]
                entry = (p_ecnt, p_pcnt, m, rank, WORLD) if AG else None
                hooks = _GateUpPush(
                    tid - h * 256, t % NJ, t // NJ, bases, land, p_ltab, p_gpar, NJ, SLOTS, LROWS, I, WORLD, rank,
                    entry
                )
                head = (p_x, p_ids, p_w1, p_w1_delta, p_w1_scale, p_land, p_shared_w1, p_shared_w1_scale, M)
                if const_expr(AG):
                    gu_body(*head, None, p_tw, None, None, p_etab, None, p_err, m, rank, limit, hooks=hooks)
                elif const_expr(PREQUANT):
                    gu_body(*head, p_xs, hooks=hooks)
                else:
                    gu_body(*head, hooks=hooks)

            if const_expr(GUW == 2):
                run()
            else:
                _when(h == 0, run)

        def down():
            # The slices of a column block are adjacent workgroups: a wait in their exit is on resident ones.
            d = b - M * TASKS
            z = d % WORLD
            rest = d // WORLD
            par = fx.Int32(_s_load(p_dpar, d))
            rows = land + fx.Int64((par * WORLD + z) * (LROWS * I)) * 4
            route = None
            if const_expr(AG):
                route = (land + fx.Int64(2 * WORLD * LROWS * I + (par * MAX_M + rest // NJD) * 2 * TOPK) * 4, TOPK)
            hooks = _DownLand(
                tid, rest % NJD, rest // NJD, [at(o) for o in DN_OFF], rows, I, limit, p_err, z=z, route=route
            )
            shared = (
                _to_ptr_global(_address(p_shared_w2h) + fx.Int64(z) * (N * KP), fx.Uint8, 16),
                _to_ptr_global(_address(p_shared_w2h_scale) + fx.Int64(z) * (N * 4), fx.Uint8, 16),
            )
            ptrs = (p_land, p_ids, p_tw, p_w2h, p_w2h_delta, p_w2h_scale, *shared)
            _, j, token, part_base = down_decode_mixed_partials(
                *MIX, *ptrs, W_AUX=DOWN_W_AUX, hooks=hooks, W2H=WORLD, PRE=PRE
            )
            gpu.barrier()

            def wave():
                sub = _wave_index(tid)
                lane = tid % 64
                def partial():
                    return down_decode_mixed_sum(TOPK, part_base, sub * 16 + lane % 16)

                tail = (partial, lane, 2 * j + sub, token, z, par, p_out, p_xtab, p_err, rank, limit, N, WORLD)
                if const_expr(DEST == "dp"):
                    _exit_home(*tail, M)
                else:
                    _exit_quarters(*tail)

            _when(tid < 128, wave)
            _when(tid == 0, lambda: _flip(p_dpar, d, par))

        _when(b < M * TASKS, gateup, down)

    return launcher(kernel, lambda a: (a["M"] * (TASKS + NJD * WORLD), 1, 1), (512, 1, 1))


def fused_compile_arms(zt):
    """tools' compile checks: {label: (compile_decode_fused kwargs, placeholder launch args)} of the layer's variants
    (zt(dtype) -> a pointer argument)."""
    import torch

    u8, f32, i32, fp8, bf16 = torch.uint8, torch.float32, torch.int32, torch.float8_e4m3fnuz, torch.bfloat16
    ds = {"H": 5120, "I": 576, "KP": 640, "TOPK": 7, "E": 384, "WORLD": 4, "SWIGLU_LIMIT": 10.0, "GU_W_AUX": 2,
          "DOWN_W_AUX": 2}
    head = [zt(bf16), zt(i32), zt(f32), zt(u8), zt(u8), zt(f32), zt(fp8), zt(f32), zt(u8), zt(u8), zt(f32), zt(fp8),
            zt(f32), zt(bf16), 4, zt(i32), zt(i32), zt(i32), 0, 50000, zt(i32), zt(i32), zt(i32)]
    return {"fused_ar1": ({**ds, "GUW": 1}, head), "fused_ar2": ({**ds, "GUW": 2}, head)}


def fused_h_compile_arms(zt):
    """tools' compile checks: {label: (compile_decode_fused_h kwargs, placeholder launch args)} of the layer's variants
    (zt(dtype) -> a pointer argument)."""
    import torch

    u8, f32, i32, fp8, bf16 = torch.uint8, torch.float32, torch.int32, torch.float8_e4m3fnuz, torch.bfloat16
    ds = {"H": 5120, "I": 576, "KP": 640, "TOPK": 7, "E": 384, "WORLD": 4, "SWIGLU_LIMIT": 10.0, "GU_W_AUX": 2,
          "DOWN_W_AUX": 2}
    head = [zt(bf16), zt(i32), zt(f32), zt(u8), zt(u8), zt(f32), zt(fp8), zt(f32), zt(u8), zt(u8), zt(f32), zt(fp8),
            zt(f32), zt(bf16), 4, zt(i32), zt(i32), zt(i32), zt(i32), 0, 50000, zt(i32), zt(i32)]
    dp = [zt(fp8), *head[1:], zt(f32)]
    ag = [*head, zt(i32), zt(i32), zt(i32), 1]
    return {
        "fused_h_ar1": ({**ds, "GUW": 1}, head),
        "fused_h_ar1_pre": ({**ds, "GUW": 1, "PRE": True}, head),
        "fused_h_ar2": ({**ds, "GUW": 2}, head),
        "fused_h_rs1": ({**ds, "GUW": 1, "DEST": "dp", "PREQUANT": True}, dp),
        "fused_h_rs2": ({**ds, "GUW": 2, "DEST": "dp", "PREQUANT": True}, dp),
        "fused_h_ag1": ({**ds, "GUW": 1, "DEST": "dp", "AG": 4}, ag),
        "fused_h_ag2": ({**ds, "GUW": 2, "DEST": "dp", "AG": 4}, ag),
    }
