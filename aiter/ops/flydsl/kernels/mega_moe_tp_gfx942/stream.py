# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The stream tier's prep (sort + quantize x; the prefill's deterministic sort too) and the block and LDS helpers of
the stream kernels. Design: kernels.md 3.1 B."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw

from .common import (
    _DROP,
    _abs_bits_max,
    _address,
    _bpermute,
    _fast_div_ok,
    _fp8_byte,
    _fp8_word_q,
    _lanes_max,
    _load,
    _load_if,
    _loop_carry,
    _pack_bytes,
    _quantizer,
    _row_scale,
    _rsrc,
    _store,
    _store_if,
    _uniform,
    _uniform_if,
    _when,
    launcher,
)


def _f32(word):
    return fx.Uint32(word).bitcast(fx.Float32)


def _zeros():
    return Vec.filled(4, 0.0, fx.Float32)


def _lds(address):
    return llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), fx.Int32(address).ir_value())


def _lds_base(nbytes):
    storage = fx.SharedAllocator().allocate(fx.Array[fx.Int8, nbytes, 16]).peek()
    return fx.Int32(fx.ptrtoint(fx.get_iter(storage.view(fx.make_layout(nbytes, 1)))))


def _lds_store(address, words):
    words = list(words)
    value = (
        fx.Int32(words[0])
        if len(words) == 1
        else Vec.from_elements(words, fx.Uint32).bitcast(fx.Int32)
    )
    llvm.store(value.ir_value(), _lds(address), alignment=4 * len(words))


def _lds_vec(address, n, elem=fx.Uint32):
    raw = fx.Float32 if elem is fx.Float32 else fx.Int32
    vec = Vec(
        llvm.load(ir.VectorType.get([n], raw.ir_type), _lds(address), alignment=4 * n)
    )
    return vec if elem is raw else vec.bitcast(elem)


_LUT_LDS = 16 * 8


def _lut_table(lut_lds, lane):
    # Every wave writes the whole (identical) table and reads its own writes, in order: no barrier.
    d = fx.Uint32((lane & 15) * 8) * fx.Uint32(0x01010101)
    lo = (fx.Uint32(0x6C686080) - d) & fx.Uint32(0xFFFFFF00)
    hi = fx.Uint32(0x7C787470) - d
    _lds_store(lut_lds + (lane & 15) * 8, [lo, hi])


def _lut_at(lut_lds, deltas, j):
    byte = (fx.Uint32(deltas) >> (8 * j)) & fx.Uint32(0xFF)
    pair = _lds_vec(lut_lds + fx.Int32(byte), 2)
    return pair[0], pair[1]


def _lds_barrier():
    # LDS-only barrier: wait for this wave's LDS traffic, then s_barrier; global loads in flight keep going.
    rocdl.s_waitcnt(lgkmcnt=0)
    rocdl.s_barrier()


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


def _xcd_shared(group, blk, M, BM, G, X):
    # Launch (channel group, block) -> the one it computes: the ceil(M / BM) shared blocks (sorted first) all re-read
    # the same weight slice per channel group, so their G * sb launch ids (x-fastest, dealt round robin over X XCDs)
    # take the pairs group-major in XCD order: a slice's re-reads share one or two XCDs' L2.
    sb = (M + (BM - 1)) // BM
    t = sb * G
    lin = group + blk * G
    j = lin // X
    k = lin - j * X
    r = t - (t // X) * X
    v = k * (t // X) + (k < r).select(k, r) + j
    head = blk < sb
    return head.select(v // sb, group), head.select(v - (v // sb) * sb, blk)


def _xcd_routed(group, blk, M, BM, G, C, X, shared):
    # Launch (channel group, block) -> the one it computes: the routed blocks (past the ceil(M / BM) shared ones
    # with shared) in chunks of C, all G groups of a chunk on one XCD -- launch ids x-fastest, dealt round robin over
    # X XCDs, the grid's routed blocks whole rounds of X C (_routed_rows) -- so an expert's blocks share an L2.
    sb = (M + (BM - 1)) // BM if shared else fx.Int32(0)
    S = C * G
    u = group + (blk - sb) * G
    j = u // X
    k = u - j * X
    v = ((j // S) * X + k) * S + (j - (j // S) * S)
    routed = blk >= sb
    return routed.select(v - (v // G) * G, group), routed.select(sb + v // G, blk)


def _routed_rows(blocks, M, BM, C, X, shared):
    # Grid blocks with _xcd_routed: the routed ones padded to whole rounds of X C (padding blocks are dead; traced
    # launch values: no negative numerators, blocks >= the shared ones).
    sb = (M + (BM - 1)) // BM if shared else 0
    return sb + (blocks - sb + (X * C - 1)) // (X * C) * (X * C)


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


# gateup_s's qsync words a sorted block: its arrival count (a 128 B line), then two halves of 64 row abs-max words.
QSYNC_WORDS = 160


# Sorting: 256 routes per piece, 4096 per histogram round, at most 64 sorting workgroups (more pieces each).
_PREP_PIECE = 256
_PREP_ROUND = 4096
_PREP_SORT_WGS = 64
PREP_CHUNK = 512  # columns of a row of x a wave of the sort quantizes at a time (64 lanes x 8)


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


def compile_stream_prep(
    *,
    H,
    TOPK,
    E,
    BM,
    SHARED=False,
    QUANT=True,
    LOCAL_SHARED=False,
    FUSED=False,
    DET=False,
    SPLIT=0,
):
    """Launcher of the stream / prefill front end (topk_ids int32 [M, TOPK], topk_weight f32 [M, TOPK], x BF16 [M, H],
    sorted_ids, sorted_weights, sorted_expert_ids, num_valid int32 [2], loc_ids int32 [M, TOPK], xq FP8 [M, H], xs f32
    [M], out (unread), M, sorting workgroups, rows, stream; stream_prep_sizes): moe_sorting of BM-row blocks in
    aiter's format (token | slot << 24; every route kept, repeated ids too; experts padded to whole blocks with token
    M, weight 0; num_valid = [padded rows, M]; the order within an expert is not deterministic), x quantized per row
    (H % 512 == 0). SHARED: the last column is never sorted (loc -1; LOCAL_SHARED: loc's last
    column is left alone, another stream writes it). FUSED (SHARED): the last column as the first ceil(M / BM)
    blocks, of expert E: token t at sorted row t with weight topk_weight[t, -1] where the shared expert is live (the
    first id >= 0, the last E), else 0; loc[t, -1] = t where live, else -1; the routed blocks follow (rows: their
    capacity plus these). QUANT False: sort only. DET: the order within an expert is the routes' (token, slot) order,
    the same on every rank (each 256-route piece ranked by wave counts and an in-wave lane scan, not LDS atomics)."""
    assert H % PREP_CHUNK == 0, f"H={H} must be a multiple of {PREP_CHUNK}"
    assert BM & (BM - 1) == 0, f"BM={BM} must be a power of two"
    assert SHARED or not LOCAL_SHARED
    assert SHARED or not FUSED
    assert not (FUSED and LOCAL_SHARED)
    # SPLIT (DET, not QUANT; L8): 1 -- each sorting workgroup counts only its own pieces' routes per expert into xq
    # (int32 [n_sort, 256 EPT]); 2 -- the sort taking those counts (every workgroup's sums, those before its pieces)
    # instead of counting every route itself (one launch of 1 before it).
    assert SPLIT == 0 or (DET and not QUANT and not FUSED), (SPLIT, DET, QUANT, FUSED)
    chunks = H // PREP_CHUNK
    LOG_BM = BM.bit_length() - 1
    EPT = -(-E // 256)  # consecutive experts per thread in the scan
    ES = 256 * EPT
    CNT, BEF, CUR = 0, ES + 64, 2 * (ES + 64)
    WTOT = 3 * (ES + 64)
    ZERO_ROUNDS = -(-2 * (ES + 64) // 256)
    LDS_WORDS = max(WTOT + 4, 256 * ZERO_ROUNDS)
    if DET:
        WC = LDS_WORDS  # DET: each wave's count of a piece's routes per expert [4][ES], then 64 dummy words
        WC_ROUNDS = -(-(4 * ES + 64) // 256)
        LDS_WORDS = WC + 256 * WC_ROUNDS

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
        _when(
            base < start,
            lambda: count(lds, base, tid, lane, R, start, words, True),
            lambda: count(lds, base, tid, lane, R, start, words, False),
        )

    def wave_scan(lane, local):
        incl = local
        for d in (1, 2, 4, 8, 16, 32):
            other = _bpermute((lane - d) * 4, incl)
            incl = incl + (lane >= d).select(other, fx.Int32(0))
        return incl

    def scan(lds, tid, lane, wave, shift):
        counts = [_lds_word(lds + (CNT + tid * EPT + k) * 4) for k in range(EPT)]
        padded = [((c + (BM - 1)) >> LOG_BM) << LOG_BM for c in counts]
        local = padded[0]
        for p in padded[1:]:
            local = local + p
        incl = wave_scan(lane, local)
        _lds_put(lds + (lane == 63).select(WTOT + wave, CNT + ES + lane) * 4, incl)
        gpu.barrier()
        totals = [_lds_word(lds + (WTOT + w) * 4) for w in range(4)]
        offset = incl - local
        if FUSED:
            offset = offset + shift
        for w in range(3):
            offset = offset + (wave > w).select(totals[w], fx.Int32(0))
        offsets = []
        for k in range(EPT):
            offsets.append(offset)
            offset = offset + padded[k]
            e = tid * EPT + k
            _lds_put(lds + (CUR + e) * 4, offsets[k] + _lds_word(lds + (BEF + e) * 4))
        total = totals[0] + totals[1] + totals[2] + totals[3]
        return counts, padded, offsets, total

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
        keep = i < R
        if const_expr(LOCAL_SHARED or FUSED):
            keep = keep & (i % TOPK != TOPK - 1)
        _store_if(loc_rsrc, [fx.Uint32(ok.select(pos, fx.Int32(-1)))], keep, i * 4)

    def scatter_det(lds, lane, wave, R, i, ids, weights, sid_rsrc, sw_rsrc, loc_rsrc):
        # The piece's routes ranked in thread order: earlier waves' counts of the expert, then the lanes below.
        e = fx.Int32(ids)
        ok = (i < R) & (e >= 0) & (e < E)
        if const_expr(SHARED):
            ok = ok & (i % TOPK != TOPK - 1)
        key = ok.select(e, fx.Int32(-1))
        safe = ok.select(e, fx.Int32(0))
        _lds_inc(lds + ok.select(WC + wave * ES + e, WC + 4 * ES + lane) * 4)
        gpu.barrier()
        counts = [_lds_word(lds + (WC + w * ES + safe) * 4) for w in range(4)]
        before, after, mine = fx.Int32(0), fx.Int32(0), fx.Int32(0)
        for w in range(4):
            before = before + (wave > w).select(counts[w], fx.Int32(0))
            after = after + (wave < w).select(counts[w], fx.Int32(0))
            mine = mine + (wave == w).select(counts[w], fx.Int32(0))
        def lower(j, st):
            other = fx.Int32(rocdl.readlane(fx.Int32.ir_type, key.ir_value(), j.ir_value()))
            return [st[0] + ((other == key) & (lane > j)).select(fx.Int32(1), fx.Int32(0))]

        rank = _loop_carry(0, 64, 1, [fx.Int32(0)], lower)[0]
        pos = _lds_word(lds + (CUR + safe) * 4) + before + rank
        token = i // TOPK
        row = ok.select(pos * 4, fx.Int32(_DROP))
        _store(sid_rsrc, [fx.Uint32(token | ((i - token * TOPK) << 24))], row)
        _store(sw_rsrc, [fx.Uint32(weights)], row)
        keep = i < R
        if const_expr(LOCAL_SHARED or FUSED):
            keep = keep & (i % TOPK != TOPK - 1)
        _store_if(loc_rsrc, [fx.Uint32(ok.select(pos, fx.Int32(-1)))], keep, i * 4)
        last = ok & (rank == mine - 1) & (after == 0)
        gpu.barrier()
        _lds_put(lds + last.select(CUR + safe, WC + 4 * ES + lane) * 4, pos + 1)
        _lds_put(lds + ok.select(WC + wave * ES + safe, WC + 4 * ES + lane) * 4, fx.Int32(0))
        gpu.barrier()

    def count_only(tid, lane, wg, lds, p_ids, p_cnt, M, n_sort):
        # SPLIT 1: this workgroup's pieces' routes per expert -> cnt[wg, :]
        R = M * TOPK
        span = ((R + (_PREP_PIECE - 1)) // _PREP_PIECE + n_sort - 1) // n_sort
        start = wg * span * _PREP_PIECE
        ids_rsrc = _rsrc(_address(p_ids), (R * 4 + 15) & -16)
        for j in range_constexpr(-(-(ES + 64) // 256)):
            _lds_put(lds + (CNT + tid + 256 * j) * 4, 0)
        gpu.barrier()

        def piece(u, own):
            i = start + u * _PREP_PIECE + tid
            following = fx.Int32(_load(ids_rsrc, (i + _PREP_PIECE) * 4, 0, 1)[0])
            e = own[0]
            ok = (i < R) & (e >= 0) & (e < E)
            if const_expr(SHARED):
                ok = ok & (i % TOPK != TOPK - 1)
            _lds_inc(lds + ok.select(CNT + e, CNT + ES + lane) * 4)
            return [following]

        _loop_carry(0, span, 1, [fx.Int32(_load(ids_rsrc, (start + tid) * 4, 0, 1)[0])], piece)
        gpu.barrier()
        cnt_rsrc = _rsrc(_address(p_cnt), n_sort * (ES * 4))
        for j in range_constexpr(ES // 256):
            e = tid + 256 * j
            _store(cnt_rsrc, [fx.Uint32(_lds_word(lds + (CNT + e) * 4))], (wg * ES + e) * 4)

    def shared_rows(k, tid, M, sb_rows, ids_rsrc, w_rsrc, sid_rsrc, sw_rsrc, se_rsrc, loc_rsrc):
        # Sorted row p of the shared blocks: token p (padding: M), its weight where live, loc's last column.
        p = k * 256 + tid
        real = p < M
        last = p * TOPK + (TOPK - 1)
        first_id = fx.Int32(_load_if(ids_rsrc, real, p * TOPK * 4, 1)[0])
        last_id = fx.Int32(_load_if(ids_rsrc, real, last * 4, 1)[0])
        weight = _load_if(w_rsrc, real, last * 4, 1)[0]
        live = real & (first_id >= 0) & (last_id == E)
        inside = p < sb_rows
        token = real.select(p | ((TOPK - 1) << 24), M)
        _store_if(sid_rsrc, [fx.Uint32(token)], inside, p * 4)
        _store_if(sw_rsrc, [live.select(weight, fx.Uint32(0))], inside, p * 4)
        _store_if(loc_rsrc, [fx.Uint32(live.select(p, fx.Int32(-1)))], real, last * 4)
        head = inside & ((p & (BM - 1)) == 0)
        _store_if(se_rsrc, [fx.Uint32(E)], head, (p >> LOG_BM) * 4)

    def quant(q, lane, wave, M, p_x, p_xq, p_xs):
        row = q * 4 + wave
        live = row < M
        in_rsrc = _rsrc(_address(p_x), M * (H * 2))
        values = []
        for c in range(chunks):
            for word in _load_if(
                in_rsrc, live, row * (H * 2) + (c * 64 + lane) * 16, 4
            ):
                values.append((word << 16).bitcast(fx.Float32))
                values.append((word & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32))
        amax = _lanes_max(_abs_bits_max(values), (32, 16, 8, 4, 2, 1)).bitcast(
            fx.Float32
        )
        scale = _row_scale(amax)
        quantize = _quantizer(scale, 1)
        quads = [values[k : k + 4] for k in range(0, len(values), 4)]
        fast = [_fp8_word_q(*[quantize(v) for v in quad]) for quad in quads]
        slow = fx.Int64(rocdl.ballot(T.i64, _raw(_fast_div_ok(amax)))) == fx.Int64(0)
        words = _uniform_if(
            slow,
            lambda: [
                _pack_bytes([_fp8_byte(v / scale) for v in quad]) for quad in quads
            ],
            fast,
        )
        out_rsrc = _rsrc(_address(p_xq), M * H)
        for c in range(chunks):
            _store_if(
                out_rsrc, words[2 * c : 2 * c + 2], live, row * H + (c * 64 + lane) * 8
            )
        _store_if(
            _rsrc(_address(p_xs), M * 4),
            [scale.bitcast(fx.Uint32)],
            live & (lane == 0),
            row * 4,
        )

    KNAME = {0: "a8w4_stream_prep_det", 1: "a8w4_stream_sort_det_count", 2: "a8w4_stream_sort_det_split"}[SPLIT]

    @flyc.kernel(known_block_size=[256, 1, 1], **({"name": KNAME} if DET else {}))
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
        p_out: fx.Pointer,  # unread: keeps the kernel argument layout
        M: fx.Int32,
        n_sort: fx.Int32,
        rows: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        wg = fx.Int32(gpu.block_id("x"))
        lds = _lds_base(LDS_WORDS * 4)
        sb_rows = None
        if const_expr(FUSED):
            sb_rows = ((M + (BM - 1)) >> LOG_BM) << LOG_BM
        if const_expr(SPLIT == 1):
            count_only(tid, lane, wg, lds, p_ids, p_xq, M, n_sort)
        elif wg < n_sort:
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
            if const_expr(DET):
                for j in range_constexpr(WC_ROUNDS):
                    _lds_put(lds + (WC + tid + 256 * j) * 4, 0)
            gpu.barrier()
            if const_expr(SPLIT == 2):
                # every sorting workgroup's counts of this thread's experts: all of them, those before this one's
                cnt_rsrc = _rsrc(_address(p_xq), n_sort * (ES * 4))
                tot, bef = [fx.Int32(0)] * EPT, [fx.Int32(0)] * EPT
                for w in range_constexpr(_PREP_SORT_WGS):
                    got = _load_if(cnt_rsrc, n_sort > w, (w * ES + tid * EPT) * 4, EPT)
                    for k in range_constexpr(EPT):
                        c = fx.Int32(got[k])
                        tot[k] = tot[k] + c
                        bef[k] = bef[k] + (wg > w).select(c, fx.Int32(0))
                for k in range_constexpr(EPT):
                    _lds_put(lds + (CNT + tid * EPT + k) * 4, tot[k])
                    _lds_put(lds + (BEF + tid * EPT + k) * 4, bef[k])
            else:
                for base, ids in range(
                    fx.Int32(0), R, fx.Int32(_PREP_ROUND), init=round_ids(0, tid, ids_rsrc)
                ):
                    ahead = round_ids(fx.Int32(base) + _PREP_ROUND, tid, ids_rsrc)
                    histogram(lds, fx.Int32(base), tid, lane, R, start, list(ids))
                    counted = yield ahead  # noqa: F841
            gpu.barrier()
            counts, padded, offsets, total = scan(lds, tid, lane, wave, sb_rows)
            gpu.barrier()
            for u, own in range(fx.Int32(0), span, fx.Int32(1), init=first):
                i = start + fx.Int32(u) * _PREP_PIECE + tid
                ahead = (i + _PREP_PIECE) * 4
                following = [
                    _load(ids_rsrc, ahead, 0, 1)[0],
                    _load(w_rsrc, ahead, 0, 1)[0],
                ]
                if const_expr(DET):
                    scatter_det(lds, lane, wave, R, i, own[0], own[1], sid_rsrc, sw_rsrc, loc_rsrc)
                else:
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
            valid = total
            if const_expr(FUSED):
                valid = total + sb_rows
            _store_if(
                _rsrc(_address(p_nv), 8),
                [fx.Uint32(valid), fx.Uint32(M)],
                (wg == 0) & (tid == 0),
                fx.Int32(0),
            )
        else:
            if const_expr(FUSED):
                R2 = M * TOPK
                rows_args = (
                    tid,
                    M,
                    sb_rows,
                    _rsrc(_address(p_ids), (R2 * 4 + 15) & -16),
                    _rsrc(_address(p_w), (R2 * 4 + 15) & -16),
                    _rsrc(_address(p_sid), rows * 4),
                    _rsrc(_address(p_sw), rows * 4),
                    _rsrc(_address(p_se), (rows >> LOG_BM) * 4),
                    _rsrc(_address(p_loc), R2 * 4),
                )
                if const_expr(QUANT):
                    q = wg - n_sort
                    nq = (M + 3) // 4
                    _when(
                        q < nq,
                        lambda: quant(q, lane, wave, M, p_x, p_xq, p_xs),
                        lambda: shared_rows(q - nq, *rows_args),
                    )
                else:
                    shared_rows(wg - n_sort, *rows_args)
            else:
                quant(wg - n_sort, lane, wave, M, p_x, p_xq, p_xs)

    def grid(a):
        wgs = a["n_sort"] + (a["M"] + 3) // 4 if QUANT else a["n_sort"]
        if FUSED:
            wgs = wgs + ((a["M"] + (BM - 1)) // BM * BM + 255) // 256
        return (wgs, 1, 1)

    return launcher(a8w4_stream_prep, grid, (256, 1, 1))
