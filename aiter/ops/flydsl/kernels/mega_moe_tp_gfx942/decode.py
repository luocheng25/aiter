# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The TP layout's decode-tier kernels, design in kernels.md 3.2 A, 3.4 A, 3.5 A and 2.1: Gate/Up a8w4_gateup_decode
and the Down a8w4_down_decode_mixed_ar; the Gate/Up's parts also build the w2h family's decode kernel
(w2h/decode.py)."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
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
    ACTS,
    ERR_DECODE,
    ERR_ENTRY,
    LDS_BYTES,
    MAX_DELTA,
    SYS,
    W16_BLOCK_BYTES,
    W16_D_BLOCK_BYTES,
    W_BLOCK_BYTES,
    WORLDS,
    _abs_max,
    _address,
    _ballot_any,
    _decode_pair,
    _entry,
    _fast_div_ok,
    _fp8_pair_q,
    _fp8_word_q,
    _global_ptr,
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
    _spin,
    _wave0_wait,
    _wave_max,
    _when,
    delta_bytes_w16,
    delta_dwords_w16,
    expert_bytes,
    launcher,
    load_dword,
    load_dwordx4,
    tp_name,
    weight_bytes,
)
from .cross_rank import (
    AG_CHUNK,
    AG_META,
    AG_WIDTH_MAX,
    ag_push,
)

_LUT_BYTES = 8 * (MAX_DELTA + 1)


GATEUP_PREFETCH_PAIRS = 6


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


def _wave_index(tid):
    return fx.Int32(rocdl.readfirstlane(T.i32, _raw(tid // 64)))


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


MIXED_COLS_MAX = 16  # routing columns of the mixed decode Down: a wave each, 1024 threads a workgroup


def down_decode_mixed_fits(K, TOPK):
    return (
        K % 64 == 0
        and 2 <= TOPK <= MIXED_COLS_MAX
        and TOPK * (K + 32 * 4 + _LUT_BYTES) <= LDS_BYTES
    )


def _hook(hooks, name, *args):
    # A hook called by name: a method call on a local inside a traced branch would be carried through the scf.if.
    return getattr(hooks, name)(*args)


def _gateup_decode_parts(*, N, K, TOPK, E, SWIGLU_LIMIT=0.0, ACT="swiglu", W_AUX=0, AG=0):
    # compile_a8w4_gateup_decode_mixed's (SharedStorage, body, grid x, grid rows per token, threads): body(kernel
    # arguments, hooks=None) is its kernel's work, w / w_delta in the 16-byte layout. hooks (w2h/decode.compile_decode):
    # tid, j, y and lds (xq, part, red, lut bases) given; begin(token, s, j) after the table, put(row, channel, value)
    # for the mid's stores, end() last; with AG (hooks only: its ag_rs mode, the entry fused in) after begin want,
    # flag_bytes and flag_at (the task's entry flag), push_flags(flags, tid, x) for the pushers' flags,
    # put_route(meta, lane, token, lead) for the token's routing.
    I = N // 2
    assert (
        I % 16 == 0 and K % 512 == 0 and TOPK >= 2
    ), f"unsupported mixed Gate/Up decode shape N={N} K={K} TOPK={TOPK}"
    R = TOPK - 1  # routed columns
    SLOTS = TOPK + 1  # grid rows per token
    KB = K // 64
    KB_HALF = KB // 2
    PAIRS = KB_HALF // 2
    NJ = I // 16
    assert not AG or (
        AG in WORLDS
        and K % AG_CHUNK == 0
        and NJ >= AG
        and TOPK <= AG_WIDTH_MAX
    ), f"unsupported fused-entry Gate/Up decode AG={AG} K={K} I={I} TOPK={TOPK}"
    STAGED = bool(AG)  # x arrives as FP8 rows and scales
    act_clamp, act_fn = ACTS[ACT].clamp, ACTS[ACT].act
    THREADS = 256
    X_PAIRS = K // 2  # bf16 pairs of a token row
    X_DWORDS = (
        X_PAIRS + THREADS - 1
    ) // THREADS  # of them per thread (pairs tid + THREADS m)
    X_CHUNKS = K // 16  # 16-byte pieces of an FP8 row
    X_LOADS = (
        X_CHUNKS + THREADS - 1
    ) // THREADS  # of them per thread (pieces tid + THREADS u)
    W_BYTES = weight_bytes(N, K)
    S_BLOCK = 2 * W_BLOCK_BYTES  # one 16-row x 64-K FP8 block
    S_UP = NJ * KB * S_BLOCK  # from a gate row's block to the same up row's block
    PREFETCH = PAIRS if STAGED else min(PAIRS, GATEUP_PREFETCH_PAIRS)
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
        part: fx.Array[fx.Float32, 128, 16]
        red: fx.Array[fx.Float32, 4, 16]
        lut: fx.Array[fx.Uint8, _LUT_BYTES, 16]
    if AG:
        REC = K + AG_META
        MW = 1 + 2 * TOPK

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
        p_tw=None,
        p_tab=None,
        p_err=None,
        m=None,
        rank=None,
        limit=None,
        hooks=None,
    ):
        p_shared, p_shared_scale = p_aux0, p_aux1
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
        shared = s >= R
        half = s - R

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
                hooks.push_flags(_rsrc(_entry(tab, AG, 1, dst), hooks.flag_bytes), tid32, j)

            _when((y == 0) & (j < AG), push)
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
            _hook(hooks, "put_route", meta, lane32, token, (j == 0) & (s == 0))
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
            f_addr = _address(p_w_scale) + (expert64 * N + fx.Int64(j * 16)) * 4
            alive = ok.select(fx.Int32(1), fx.Int32(0))
        live = alive != 0
        w_rsrc = _rsrc(w_addr, w_records)
        d_rsrc = _rsrc(d_addr, d_records)
        rb = (wave & 1) * NJ + j
        kb0 = (wave >> 1) * KB_HALF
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
        # PREFETCH pairs first, then one per pair used.
        raws = []

        def issue(p, raws):
            # The shared rows' pair p.
            if const_expr(p % 2 == 0):
                rocdl.sched_barrier(0)
            raws.append(_load(w_rsrc, w_voff, w_soff + p * S_BLOCK, 4, W_AUX))

        # Routed load u: 128-K block kc0 + u // 2 of the gate (u even) or up rows; shared: as issue().
        kc0 = wave * KCQ
        w16_base = (j * KC + kc0) * W16_BLOCK_BYTES
        w_soff_s = (j * KB + wave * PAIRS) * S_BLOCK + half * 128
        d16_soff = (j * KD + kc0 // 4) * W16_D_BLOCK_BYTES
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
        rocdl.sched_barrier(0)
        ws_gate = fx.Float32(0.0)
        ws_up = fx.Float32(0.0)
        if (fx.Int32(tid) < shared.select(fx.Int32(8), fx.Int32(16))) & live:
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
            scale = _row_scale(row_max)
            # One correction suffices for BF16 values (exact at the FP8 level, checked exhaustively).
            if _fast_div_ok(row_max):
                _stage_x(xq_base, tid, values, _quantizer(scale, 1), THREADS, X_PAIRS)
            else:
                _stage_x(xq_base, tid, values, _quantizer(scale), THREADS, X_PAIRS)
            gpu.barrier()

        accs = [fx.full(4, 0.0, fx.Float32), fx.full(4, 0.0, fx.Float32)]
        for u in range_constexpr(PRE16, PREFETCH):
            issue16(u, raws, True)
        rocdl.sched_barrier(0)
        if shared:
            g_off = (lane // 16) * 16
            s_raws = list(raws)
            for p in range_constexpr(PAIRS):
                if const_expr(0 < p and p + PREFETCH - 1 < PAIRS):
                    issue(p + PREFETCH - 1, s_raws)
                xop = _lds_load(
                    xq_base, (wave * PAIRS + p) * 64 + g_off, fx.Int64, 2, 16
                )
                weight = Vec.from_elements(s_raws[p], fx.Uint32).bitcast(fx.Int64)
                for c in range_constexpr(2):
                    accs[0] = _mfma(xop[c], weight[c], accs[0])
        else:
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

        if shared:
            if lane < 16:
                _put_f32(part_base, wave * 16 + lane, Vec(accs[0])[0])
        else:
            # Row 0 of key k: the gate (k 0) / up partial of channel `lane` over this wave's K quarter.
            if lane < 16:
                for key in range_constexpr(2):
                    _put_f32(part_base, (wave * 2 + key) * 16 + lane, Vec(accs[key])[0])
        gpu.barrier()
        if shared:
            if tid < 8:
                gate = _tree_sum(
                    [_get_f32(part_base, w * 16 + tid) for w in range_constexpr(4)]
                )
                up = _tree_sum(
                    [_get_f32(part_base, w * 16 + 8 + tid) for w in range_constexpr(4)]
                )
                gate, up = act_clamp(
                    gate * ws_gate * scale, up * ws_up * scale, SWIGLU_LIMIT
                )
                if const_expr(hooks is None):
                    out = fx.make_view(
                        fxh._as_ptr(p_out, fx.Float32) + fx.Int64(row + R) * I,
                        fx.make_layout(I, 1),
                    )
                    out[j * 16 + half * 8 + tid] = act_fn(gate, up)
                else:
                    _hook(hooks, "put", row + R, j * 16 + half * 8 + tid, act_fn(gate, up))
        else:
            if tid < 16:
                gate = _tree_sum(
                    [_get_f32(part_base, w * 32 + tid) for w in range_constexpr(4)]
                )
                up = _tree_sum(
                    [_get_f32(part_base, w * 32 + 16 + tid) for w in range_constexpr(4)]
                )
                gate, up = act_clamp(
                    gate * ws_gate * scale, up * ws_up * scale, SWIGLU_LIMIT
                )
                if const_expr(hooks is None):
                    out = fx.make_view(
                        fxh._as_ptr(p_out, fx.Float32) + fx.Int64(row + s) * I,
                        fx.make_layout(I, 1),
                    )
                    out[j * 16 + tid] = act_fn(gate, up)
                else:
                    _hook(hooks, "put", row + s, j * 16 + tid, act_fn(gate, up))
        if const_expr(hooks is not None):
            hooks.end()

    return SharedStorage, body, NJ, SLOTS, THREADS


def compile_a8w4_gateup_decode_mixed(
    *,
    N,
    K,
    TOPK,
    E,
    SWIGLU_LIMIT=0.0,
    ACT="swiglu",
    W_AUX=0,
):
    """Decode Gate/Up launcher (x, topk_ids, w, w_delta, w_scale, out, aux0, aux1, M, stream): out f32 [M, TOPK, I] =
    the common.ACTS[ACT] mid (SwiGLU: SiLU(gate) * up, SWIGLU_LIMIT > 0 clamps gate, up) per route, grid (I / 16,
    M * SLOTS).
    N = 2I (gate rows first, I % 16 == 0), K = H (% 512); x BF16 [M, K] quantized in the kernel; w / w_delta in the
    16-byte layout of common.py, w_scale f32 [E, N]; topk_ids int32 [M, TOPK] (-1: masked, out row 0); the shared FP8
    expert (id E; live where the last id is E and the first is not -1) in the last column, aux0 = shared_w FP8 [N, K]
    as shuffle_weight(layout=(16, 16)), aux1 = shared_scale f32 [N]. W_AUX: the weight loads' cache policy bits (2:
    non-temporal).
    """
    _, body, grid_x, SLOTS, THREADS = _gateup_decode_parts(
        N=N,
        K=K,
        TOPK=TOPK,
        E=E,
        SWIGLU_LIMIT=SWIGLU_LIMIT,
        ACT=ACT,
        W_AUX=W_AUX,
    )
    name = ACTS[ACT].kernel_name("a8w4_gateup_decode", SWIGLU_LIMIT)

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
        )

    return launcher(
        a8w4_gateup_decode,
        lambda a: (grid_x, a["M"] * SLOTS, 1),
        (THREADS, 1, 1),
    )


def _down_mixed_waves(K, TOPK):
    SPLIT = (TOPK + 1) % 4 == 0 and down_decode_mixed_fits(K, TOPK + 1)
    return SPLIT, TOPK + 1 if SPLIT else TOPK


def down_decode_mixed_storage(K, TOPK):
    _, WAVES = _down_mixed_waves(K, TOPK)
    return _down_storage(WAVES * K, TOPK * 32, WAVES * _LUT_BYTES)


@flyc.jit
def down_decode_mixed_partials(
    N,
    K,
    KP,
    TOPK,
    E,
    Storage,
    p_mid,
    p_ids,
    p_topk_weight,
    p_weight,
    p_w_delta,
    p_w_scale,
    p_shared,
    p_shared_scale,
    W_AUX=0,
):
    """Body of the decode Down that quantizes its f32 mid rows itself: one wave per routing column, 32 channels of
    a token per workgroup, partials into LDS; returns (tid, j, token, part_base) for down_decode_mixed_sum (after a
    barrier). The last column: the shared FP8 expert (p_shared, p_shared_scale). W_AUX: the weight loads' cache
    policy bits. The routed weights in the 16-byte layout (common.py; K % 128 == 0), all loads issued first."""
    KB = K // 64
    KBP = KP // 64
    R = TOPK - 1  # routed columns
    W_BYTES = weight_bytes(N, K)
    S_BLOCK = 2 * W_BLOCK_BYTES
    SPLIT, _ = _down_mixed_waves(K, TOPK)

    # j: 16-row blocks 2 j and 2 j + 1
    tid, lane, wave, j, token, mq_base, part_base, lut_base = _down_prologue(
        Storage, _LUT_BYTES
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
    shared = (wave >= R) if SPLIT else (wave == R)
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
                        W_AUX,
                    )
                )

        for i in range_constexpr(KB):
            issue_shared(i)
        factors = [
            _load(s_rsrc, (lane % 16) * 4, row_blocks[b] * 64, 1)[0].bitcast(fx.Float32)
            for b in range_constexpr(len(blocks))
        ]
        rocdl.sched_barrier(0)
        amax, row_scale = _row_amax_scale(mids)
        if _fast_div_ok(amax):
            _stage_row(mq_base, stage, lane, mids, _quantizer(row_scale, 2))
        else:
            _stage_row(mq_base, stage, lane, mids, _quantizer(row_scale))
        _wave_fence()
        accs = [fx.full(4, 0.0, fx.Float32) for _ in blocks]
        for i in range_constexpr(KB):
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
    else:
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
    return tid, j, token, part_base


def down_decode_mixed_sum(TOPK, part_base, c):
    parts = [_get_f32(part_base, w * 32 + c) for w in range_constexpr(TOPK)]
    return _tree_sum(parts)


SENTINEL = -1  # 0xFFFFFFFF
MAX_M = 32


def inbox_words(N, WORLD):
    return 2 * WORLD * MAX_M * N


def epoch_index(N):
    # The parity array's words after the blocks' parities (Workspace.add_tp: one more, unused).
    return MAX_M * (N // 16)


DOWN_NAME = tp_name("a8w4_down_decode_mixed", "ar")


def _exchange_state(blk, WORLD, p_tab, p_parity, p_err):
    words = [_s_load(p_parity, blk), _s_load(p_err, 0)]
    for q in range(0, 2 * WORLD, 4):
        row = _s_load(p_tab, q, count=4)
        words += [fx.Int32(row[i]) for i in range(4)]
    return words


def _exchange(partial, lane, jj, token, M, p_out, sync, tail):
    p_tab, p_parity, p_err, rank, limit = sync
    N, NB, BLKS, WORLD = tail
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
    sends, recvs, writes = peers, peers, lane < 16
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


def _exchange_mixed(TOPK, args, M, p_out, sync, tail, W_AUX=0):
    tid, j, token, part_base = down_decode_mixed_partials(*args, W_AUX=W_AUX)
    gpu.barrier()

    def wave():
        sub = _wave_index(tid)
        lane = tid % 64

        def partial():
            return down_decode_mixed_sum(TOPK, part_base, sub * 16 + lane % 16)

        _exchange(partial, lane, 2 * j + sub, token, M, p_out, sync, tail)

    _when(tid < 128, wave)


@functools.cache
def compile_down_decode_mixed_tp(*, N, K, KP, TOPK, E, WORLD, W_AUX=0):
    """Launcher (mid, topk_ids, topk_weight, w, w_delta, w_scale, shared_w, shared_scale, out, M, tab, parity, err,
    rank, limit, stream): the mixed decode Down (shared FP8 expert = last TOPK column, a wave per column quantizing its
    f32 mid row) of M <= MAX_M tokens, the f32 partials summed over WORLD ranks into out BF16 [M, N] on every rank;
    parity int32 [MAX_M * N / 16]; W_AUX: the weight loads' cache policy bits (2: non-temporal); w / w_delta in the
    16-byte layout."""
    assert WORLD in WORLDS, WORLD
    assert (
        N % 32 == 0 and KP % 64 == 0 and KP >= K and down_decode_mixed_fits(K, TOPK)
    ), f"unsupported mixed Down decode shape N={N} K={K} KP={KP} TOPK={TOPK}"
    assert K % 128 == 0, f"the 16-byte layout needs K % 128 == 0, got {K}"
    NB = N // 16
    tail = (N, NB, MAX_M * NB, WORLD)
    _, WAVES = _down_mixed_waves(K, TOPK)
    Storage = down_decode_mixed_storage(K, TOPK)
    MIX = (N, K, KP, TOPK, E, Storage)

    @flyc.kernel(name=DOWN_NAME)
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
        _exchange_mixed(TOPK, args, M, p_out, sync, tail, W_AUX)

    return launcher(kernel, lambda a: (N // 32, a["M"], 1), (64 * WAVES, 1, 1))


