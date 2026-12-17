# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""a8w4_down_stream_h_rs_bm{B}_sh_g128 / _ar_bm{B}_sh: the stream Down H (kernels.md 3.4 C, 3.5 E, F): each sorted
block's rows of every rank's landing slot (the stream Gate/Up's 1 x 128 quantized mid, xfer.compile_send CS; ar: its
per-row quantized mid by route) times this rank's H / W columns of w2h over the whole K, the route rows scaled by their
weights."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Vector as Vec

from .common import (
    _DROP,
    _EPOCH_BITS,
    ERR_ENTRY,
    LDS_BYTES,
    SYS,
    W16_BLOCK_BYTES,
    W16_D_BLOCK_BYTES,
    _address,
    _ballot_any,
    _bf16_pair,
    _bpermute,
    _decode_pair,
    _load,
    _load_if,
    _mfma,
    _pack64,
    _pick,
    _report_timeout,
    _rsrc,
    _s_load,
    _spin,
    _store,
    _uniform,
    _wave0_wait,
    _when,
    delta_bytes_w16,
    delta_dwords_w16,
    launcher,
    sorted_blocks,
    weight_bytes,
)
from .stream import (
    _LUT_LDS,
    _block_head,
    _f32,
    _first,
    _lds_barrier,
    _lds_base,
    _lds_store,
    _lds_vec,
    _lut_at,
    _lut_table,
    _routed_rows,
    _xcd_routed,
    _xcd_shared,
    _zeros,
)
from .spec import AR_SENTINEL, CHB_S
from .xfer import CH_MAX

W_AUX = 2  # cache policy bits of the routed weight loads


def kernel_name(BM, MODE="ag_rs"):
    """Symbol and last_path label of compile_down_s (the benchmark takes its 1 x 128 reference by the
    a8w4_down_stream_h start and _g128 end, ar's per-row one where the name does not end so)."""
    return f"a8w4_down_stream_h_{'ar' if MODE == 'ar' else 'rs'}_bm{BM}_sh" + ("" if MODE == "ar" else "_g128")


def lds_bytes(spec, BM, MODE="ag_rs"):
    """LDS bytes of compile_down_s's blocks of BM rows."""
    return _LUT_LDS + BM * (spec.AROWB if MODE == "ar" else spec.SROWB) + 16


@functools.cache
def compile_down_s(spec, *, BM, DOWN_H, RXCD=0, AUX=0, MODE="ag_rs"):
    """Launcher (land, w, w_delta, out, sorted_ids, sorted_weights, sorted_expert_ids, num_valid, w_scale, M, flags,
    epoch, err, rank, slot, limit, cs, shared_w, shared_scale, task_num, stream) of the stream tier's Down H (spec:
    Spec) on sorted blocks of BM (16 / 32 / 64) rows: land uint8 [W, slot bytes], slot q rank q's I slice of the mid by
    compact row (sorted block b's valid rows at cs[b] .., entry.compile_entry_sort's; spec.SROWB bytes a row,
    compile_gateup_s's); w / w_delta / w_scale f32 [E, HN] w2h (this rank's HN = H / W rows over the whole K = W I in
    the 16-byte layout of
    common.py, K in weights.w2_k_order) -> out BF16 [task_num BM, HN] by sorted row (padding rows untouched):
    sorted_weight x channel factor x the f32 sum, in slice then group order, of each group's dot product x the row's
    group scale (acc = fma(dot, scale, acc), the first a product). DOWN_H = (waves, R, LA): a workgroup's waves, each R
    16-column blocks (HN a multiple of 16 R waves), weight loads in flight a wave in 64-K steps (routed: LA // 2 units).
    A block first waits until every other rank's flag of the chunk (CHB_S blocks) of its next block (its own when last)
    is this call's epoch (flags[q CH_MAX + chunk], epoch[0]: xfer.compile_send's; at most limit, then ERR_ENTRY in err):
    the SDMA lands a queue's chunks in order, and a block's last landing line may hold the next block's first bytes.
    Blocks of expert E take shared_w ([W] x weights.shared_stream_w2 of each slice [HN, I], the 8-byte order) and
    shared_scale f32 [W, HN] (each group's dot product x its scale x the slice's channel factor; their loads' cache
    policy bits AUX),
    launched first (stream._xcd_shared); RXCD > 0: the routed blocks in XCD chunks of RXCD sorted blocks.
    MODE "ar" (the ar stream tier, kernels.md 3.4 C, 3.5 F; flags and cs unread; compile_stream_prep FUSED's sort): land
    is the landing every rank's compile_gateup_s ar writes, uint8 [2 parities, W slots of slot bytes] (epoch[0]: this
    call's parity), route (token, slot)'s row at token COLS + slot of each slot, spec.AROWB bytes: I FP8 then the row's
    f32 scale; a slice's rows loaded with system scope and re-read until no data word is AR_SENTINEL (at most
    limit -- none once err is set --, then ERR_ENTRY in err); each slice's dot product (its units in one f32 chain) x
    the row's scale (acc = fma(dot, scale, acc), the first a product)."""
    AR = MODE == "ar"
    assert MODE in ("ag_rs", "ar"), MODE
    W, R, LA = DOWN_H
    WORLD, N, K, NF, T, TOPK, E, XCDS = spec.W, spec.HN, spec.I, spec.NF, spec.T, spec.COLS, spec.E, spec.XCDS
    assert K % 64 == 0 and (T == 0 or WORLD % 2 == 0), (K, WORLD)
    assert N % (16 * R * W) == 0 and R % 2 == 0, (N, R, W)
    assert BM in (16, 32, 64), BM
    KB = K // 64
    PAIRS = R // 2
    UNITS = NF + (T > 0)  # a slice's units: its full groups, then (T) its tail
    KP = spec.AROWB if AR else spec.SROWB  # LDS row stride = a landing row
    LDS = lds_bytes(spec, BM, MODE)
    assert LDS <= LDS_BYTES, LDS
    G = N // (16 * R * W)
    NKC, KDW = spec.KBLK, delta_dwords_w16(WORLD * K)
    LAG = max(1, LA // 2)
    ar = {}  # ar: the call's landing parity offset, wait limit and err pointer (set before the bodies)

    def kc_of(q, j):
        # w2h's 128-K block of slice q's unit j (j < NF: its full group j; NF: the tail block it shares)
        return NF * q + j if j < NF else WORLD * NF + q // 2

    def ar_pieces(S, block, lane, wave, M):
        # ar: the offset in a slot of each 16-byte piece the lane loads (rows by route), -1: none
        out = []
        for j in range(-(-(S * 16 * KP // 16) // (W * 64))):
            i = wave * 64 + lane + j * (W * 64)
            r = i // (KP // 16)
            at = (r & 15) * 4
            token = _pick([_bpermute(at, block.token[s]) for s in range(S)], r >> 4)
            slot = _pick([_bpermute(at, block.slot[s]) for s in range(S)], r >> 4)
            ok = (i < S * 16 * (KP // 16)) & (token < M)
            out.append(ok.select((token * TOPK + slot) * KP + (i - r * (KP // 16)) * 16, fx.Int32(-1)))
        return out

    def ar_fill(got, q, land, slot, pieces, act_lds, dummy, lane):
        # ar: re-read the slice's pieces holding a sentinel word until none does, into LDS again (the Gate/Up writes
        # every byte of a row: no word of a loaded piece is padding)
        def missing(vals):
            hit = None
            for off, v in zip(pieces, vals):
                for w in range(4):
                    h = (off >= 0) & (v[w] == fx.Uint32(AR_SENTINEL))
                    hit = h if hit is None else hit | h
            return hit

        def again():
            def poll():
                # every round's pieces into LDS: the last round's are complete
                vals = [_load_if(land, off >= 0, q * slot + off, 4, aux=SYS) for off in pieces]
                for (i, ok, _), v in zip(got, vals):
                    _lds_store(ok.select(act_lds + i * 16, dummy), v)
                return _ballot_any(missing(vals))

            _report_timeout(_spin(poll, ar["limit"]) & (lane == 0), ar["err"], ERR_ENTRY)

        _when(_ballot_any(missing([v for _, _, v in got])), again)

    def body(S, lut_lds, act_lds, dummy, block, lane, wave, group, M, rows, blk, first, valid, p_land, p_w, p_d,
             p_out, p_sorted_weights, p_w_scale, slot):
        # The routed blocks: lane 16 g + i holds channels 4 g .. 4 g + 3 of block b of a pair, row i of sub-block s.
        expert = block.expert
        wb, db = weight_bytes(N, WORLD * K), delta_bytes_w16(N, WORLD * K)
        w_rsrc = _rsrc(_address(p_w) + fx.Int64(expert) * wb, wb)
        d_rsrc = _rsrc(_address(p_d) + fx.Int64(expert) * db, db)
        ws_rsrc = _rsrc(_address(p_w_scale) + fx.Int64(expert) * (N * 4), N * 4)
        land = _rsrc(_address(p_land) + ar["off"], slot * WORLD) if AR else _rsrc(_address(p_land), slot * WORLD)
        sw_rsrc = _rsrc(_address(p_sorted_weights), rows * 4)
        out_rsrc = _rsrc(_address(p_out), rows * (N * 2))
        rb0 = (group * W + wave) * R
        g, r16 = lane >> 4, lane & 15
        # A tail unit (half h = q % 2 of its block): lane 16 g + i takes K 16 g .. 16 g + 15 of the half = bytes
        # 8 (g % 2) .. of the piece of lane 16 (2 h + g // 2) + i, with that lane's delta dword.
        t_voff = [((2 * h + (g >> 1)) * 16 + r16) * 16 + (g & 1) * 8 for h in range(2)]
        t_doff = [((2 * h + (g >> 1)) * 16 + r16) * 4 for h in range(2)]

        # The weight loads in (slice, pair, unit) order, LAG ahead of their use: [block of the pair] words.
        order = [(q, u, j) for q in range(WORLD) for u in range(PAIRS) for j in range(UNITS)]
        pend = {}

        def issue(i):
            if i < len(order):
                q, u, j = order[i]
                base = [((rb0 + 2 * u + b) * NKC + kc_of(q, j)) * W16_BLOCK_BYTES for b in range(2)]
                if j < NF:
                    pend[i] = [_load(w_rsrc, lane * 16, base[b], 4, W_AUX) for b in range(2)]
                else:
                    pend[i] = [_load(w_rsrc, t_voff[q % 2], base[b], 2, W_AUX) for b in range(2)]

        def take(i):
            issue(i + LAG)
            return pend.pop(i)

        def load_d(q, u):
            # {kd: [block of the pair] dword} of slice q's full groups (the lane's own), "t": its tail's
            kds = sorted({kc_of(q, j) // 4 for j in range(NF)})
            d = {kd: [_load(d_rsrc, lane * 4, ((rb0 + 2 * u + b) * KDW + kd) * W16_D_BLOCK_BYTES, 1, W_AUX)[0]
                      for b in range(2)] for kd in kds}
            if T:
                kt = kc_of(q, NF) // 4
                d["t"] = [_load(d_rsrc, t_doff[q % 2], ((rb0 + 2 * u + b) * KDW + kt) * W16_D_BLOCK_BYTES, 1, W_AUX)[0]
                          for b in range(2)]
            return d

        # Slice q's valid rows of the block (contiguous in its slot) -> LDS, 16-byte pieces over the workgroup.
        pieces = S * 16 * KP // 16
        have = valid * (KP // 16)
        routed = ar_pieces(S, block, lane, wave, M) if AR else None

        def act_loads(q):
            got = []
            for j in range(-(-pieces // (W * 64))):
                i = wave * 64 + lane + j * (W * 64)
                if AR:
                    ok = routed[j] >= 0
                    got.append((i, ok, _load_if(land, ok, q * slot + routed[j], 4, aux=SYS)))
                    continue
                ok = i < have
                got.append((i, ok, _load_if(land, ok, q * slot + first * KP + i * 16, 4)))
            return got

        def act_store(got):
            for i, ok, words in got:
                _lds_store(ok.select(act_lds + i * 16, dummy), words)

        act_row = act_lds + r16 * KP

        def read_act(s, j):
            # row 16 s + i: unit j's K of the lane (a full group: 32 g .. 32 g + 31; the tail: 16 g .. 16 g + 15)
            at = act_row + s * (16 * KP) + 128 * j + (g * 32 if j < NF else g * 16)
            words = []
            for h in range(2 if j < NF else 1):
                y = _lds_vec(at + 16 * h, 4)
                words += [y[e] for e in range(4)]
            return [_pack64(words[2 * c], words[2 * c + 1]) for c in range(len(words) // 2)]

        def group_scale(s, j):
            # group j's scale of row 16 s + i of the slice
            return _lds_vec(act_lds + (s * 16 + r16) * KP + K + 4 * j, 1, fx.Float32)[0]

        def merge(u, b, s, pv, sv):
            av = acc[u][b][s]
            if av is None:
                acc[u][b][s] = Vec.from_elements([pv[e] * sv for e in range(4)], fx.Float32)
            else:
                acc[u][b][s] = Vec.from_elements([fx.Float32(fx.fma(pv[e], sv, av[e])) for e in range(4)], fx.Float32)

        nxt = act_loads(0)
        cf = None
        dl = [load_d(0, u) for u in range(PAIRS)]
        for i in range(LAG):
            issue(i)
        acc = [[[None] * S for _ in range(2)] for _ in range(PAIRS)]
        i = 0
        for q in range(WORLD):
            cur = nxt
            if q > 0:
                gpu.barrier()  # every wave is done reading slice q - 1 from LDS
            act_store(cur)
            if AR:
                ar_fill(cur, q, land, slot, routed, act_lds, dummy, lane)
            _lds_barrier()
            if q + 1 < WORLD:
                nxt = act_loads(q + 1)
            deltas = dl
            if q + 1 < WORLD:
                dl = [load_d(q + 1, u) for u in range(PAIRS)]
            else:  # the channel factors (one per row of w2h) for the epilogue, in the last slice's shadow
                cf = [[_load(ws_rsrc, g * 16, (rb0 + 2 * u + b) * 64, 4) for b in range(2)] for u in range(PAIRS)]
            for u in range(PAIRS):
                chain = [[None] * S for _ in range(2)]  # ar: the slice's units in one MFMA chain
                for j in range(UNITS):
                    wk = take(i)
                    i += 1
                    kc = kc_of(q, j)
                    x = [read_act(s, j) for s in range(S)]
                    ops = []
                    for b in range(2):
                        lut = _lut_at(lut_lds, deltas[u][kc // 4][b] if j < NF else deltas[u]["t"][b], kc % 4)
                        ops.append([o for c in range(0, len(wk[b]), 2) for o in _decode_pair(wk[b][c : c + 2], lut)])
                    if AR:
                        for c in range(len(ops[0])):
                            for b in range(2):
                                for s in range(S):
                                    src = _zeros() if chain[b][s] is None else chain[b][s]
                                    chain[b][s] = _mfma(ops[b][c], x[s][c], src)
                        continue
                    part = [[None] * S for _ in range(2)]
                    for c in range(len(ops[0])):
                        for b in range(2):
                            for s in range(S):
                                part[b][s] = _mfma(ops[b][c], x[s][c], _zeros() if c == 0 else part[b][s])
                    for b in range(2):
                        for s in range(S):
                            merge(u, b, s, part[b][s], group_scale(s, j))
                if AR:
                    rs = [_lds_vec(act_lds + (s * 16 + r16) * KP + K, 1, fx.Float32)[0] for s in range(S)]
                    for b in range(2):
                        for s in range(S):
                            merge(u, b, s, chain[b][s], rs[s])
        sw = [_f32(_load(sw_rsrc, block.position[s] * 4, 0, 1)[0]) for s in range(S)]
        for u in range(PAIRS):
            for b in range(2):
                channel = (rb0 + 2 * u + b) * 16 + g * 4
                f = [_f32(cf[u][b][v]) for v in range(4)]
                for s in range(S):
                    values = [acc[u][b][s][v] * f[v] * sw[s] for v in range(4)]
                    offset = (block.position[s] * N + channel) * 2
                    offset = (block.token[s] < M).select(offset, fx.Int32(_DROP))
                    _store(out_rsrc, [_bf16_pair(values[0], values[1]), _bf16_pair(values[2], values[3])], offset)

    def body_shared(S, lut_lds, act_lds, dummy, block, lane, wave, group, M, rows, blk, first, valid, p_land, p_w,
                    p_d, p_out, p_sorted_weights, p_w_scale, slot):
        # The shared blocks: lane 16 g + i holds elements v of blocks p = channels 8 g + 2 v + p of the pair, a partial
        # per 128-K group (64-K steps 2 j, 2 j + 1; the tail: step 2 NF), x its scale x the slice's channel factors
        # (read from memory a slice ahead).
        w_rsrc = _rsrc(_address(p_w), WORLD * N * K)
        ws_rsrc = _rsrc(_address(p_w_scale), WORLD * N * 4)
        land = _rsrc(_address(p_land) + ar["off"], slot * WORLD) if AR else _rsrc(_address(p_land), slot * WORLD)
        sw_rsrc = _rsrc(_address(p_sorted_weights), rows * 4)
        out_rsrc = _rsrc(_address(p_out), rows * (N * 2))
        rb0 = (group * W + wave) * R
        pair0 = (group * W + wave) * PAIRS
        g, r16 = lane >> 4, lane & 15
        order = [(q, u, kb) for q in range(WORLD) for u in range(PAIRS) for kb in range(KB)]
        pend = {}

        def issue(i):
            if i < len(order):
                q, u, kb = order[i]
                off = q * (N * K) + ((pair0 + u) * KB + kb) * 2048
                pend[i] = [_load(w_rsrc, lane * 16, off + x * 1024, 4, AUX) for x in range(2)]

        def take(i):
            issue(i + LA)
            return pend.pop(i)

        def factors(q, u):
            return [_load(ws_rsrc, g * 32 + 16 * h, (q * N + (rb0 + 2 * u) * 16) * 4, 4) for h in range(2)]

        pieces = S * 16 * KP // 16
        have = valid * (KP // 16)
        routed = ar_pieces(S, block, lane, wave, M) if AR else None

        def act_loads(q):
            got = []
            for j in range(-(-pieces // (W * 64))):
                i = wave * 64 + lane + j * (W * 64)
                if AR:
                    ok = routed[j] >= 0
                    got.append((i, ok, _load_if(land, ok, q * slot + routed[j], 4, aux=SYS)))
                    continue
                ok = i < have
                got.append((i, ok, _load_if(land, ok, q * slot + first * KP + i * 16, 4)))
            return got

        def act_store(got):
            for i, ok, words in got:
                _lds_store(ok.select(act_lds + i * 16, dummy), words)

        act_rd = act_lds + r16 * KP + g * 16

        def read_act(s, kb):
            x = _lds_vec(act_rd + s * (16 * KP) + kb * 64, 4)
            return _pack64(x[0], x[1]), _pack64(x[2], x[3])

        def group_scale(s, j):
            return _lds_vec(act_lds + (s * 16 + r16) * KP + K + 4 * j, 1, fx.Float32)[0]

        def merge(u, p, s, pv, mv):
            tv = tot[u][p][s]
            if tv is None:
                tot[u][p][s] = Vec.from_elements([pv[v] * mv[v] for v in range(4)], fx.Float32)
            else:
                tot[u][p][s] = Vec.from_elements(
                    [fx.Float32(fx.fma(pv[v], mv[v], tv[v])) for v in range(4)], fx.Float32
                )

        nxt = act_loads(0)
        for i in range(LA):
            issue(i)
        tot = [[[None] * S for _ in range(2)] for _ in range(PAIRS)]
        i = 0
        for q in range(WORLD):
            cur = nxt
            if q > 0:
                gpu.barrier()  # every wave is done reading slice q - 1 from LDS
            act_store(cur)
            if AR:
                ar_fill(cur, q, land, slot, routed, act_lds, dummy, lane)
            _lds_barrier()
            if q + 1 < WORLD:
                nxt = act_loads(q + 1)
            fq = [factors(q, u) for u in range(PAIRS)]
            for u in range(PAIRS):
                ws = [[_f32(w) for w in h] for h in fq[u]]
                chain = [[None] * S for _ in range(2)]  # ar: the slice's units in one MFMA chain
                for j in range(UNITS):
                    part = chain if AR else [[None] * S for _ in range(2)]
                    for kb in ([2 * j, 2 * j + 1] if j < NF else [2 * NF]):
                        wk = take(i)
                        i += 1
                        b = [read_act(s, kb) for s in range(S)]
                        for p in range(2):
                            ops = [_pack64(wk[p][0], wk[p][1]), _pack64(wk[p][2], wk[p][3])]
                            for c in range(2):
                                for s in range(S):
                                    src = _zeros() if part[p][s] is None else part[p][s]
                                    part[p][s] = _mfma(ops[c], b[s][c], src)
                    if AR:
                        continue
                    for p in range(2):
                        f = [ws[v // 2][2 * (v % 2) + p] for v in range(4)]
                        for s in range(S):
                            sv = group_scale(s, j)
                            merge(u, p, s, part[p][s], [f[v] * sv for v in range(4)])
                if AR:
                    rs = [_lds_vec(act_lds + (s * 16 + r16) * KP + K, 1, fx.Float32)[0] for s in range(S)]
                    for p in range(2):
                        f = [ws[v // 2][2 * (v % 2) + p] for v in range(4)]
                        for s in range(S):
                            merge(u, p, s, chain[p][s], [f[v] * rs[s] for v in range(4)])
        sw = [_f32(_load(sw_rsrc, block.position[s] * 4, 0, 1)[0]) for s in range(S)]
        for u in range(PAIRS):
            channel = (rb0 + 2 * u) * 16 + g * 8
            for s in range(S):
                values = []
                for v in range(4):
                    for p in range(2):
                        values.append(tot[u][p][s][v] * sw[s])
                offset = (block.position[s] * N + channel) * 2
                offset = (block.token[s] < M).select(offset, fx.Int32(_DROP))
                _store(out_rsrc, [_bf16_pair(values[2 * v], values[2 * v + 1]) for v in range(4)], offset)

    def run(subs, *args, shared=False):
        lut_lds, act_lds, dummy, block, *rest = args
        (body_shared if shared else body)(subs, lut_lds, act_lds, dummy, _first(block, subs), *rest)

    @flyc.kernel(known_block_size=[64 * W, 1, 1], name=kernel_name(BM, MODE))
    def a8w4_down_stream_h(
        p_land: fx.Pointer,
        p_w: fx.Pointer,
        p_d: fx.Pointer,
        p_out: fx.Pointer,
        p_sorted_ids: fx.Pointer,
        p_sorted_weights: fx.Pointer,
        p_sorted_experts: fx.Pointer,
        p_num_valid: fx.Pointer,
        p_w_scale: fx.Pointer,
        M: fx.Int32,
        p_flags: fx.Pointer,
        p_epoch: fx.Pointer,
        p_err: fx.Pointer,
        rank: fx.Int32,
        slot: fx.Int32,
        limit: fx.Int32,
        p_cs: fx.Pointer,
        rows: fx.Int32,
        p_sw: fx.Pointer,
        p_ss: fx.Pointer,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        group = fx.Int32(gpu.block_id("x"))
        blk = fx.Int32(gpu.block_id("y"))
        if const_expr(RXCD):
            group, blk = _xcd_routed(group, blk, M, BM, G, RXCD, XCDS, True)
        group, blk = _xcd_shared(group, blk, M, BM, G, XCDS)
        lut_lds = _lds_base(LDS)
        _lut_table(lut_lds, lane)
        act_lds = lut_lds + _LUT_LDS
        dummy = act_lds + BM * KP
        live, block = _block_head(blk, BM, M, lane, p_sorted_ids, p_sorted_experts, p_num_valid, rows)
        if const_expr(AR):
            # the landing's parity of this call; no wait once some wait gave up
            err = _rsrc(_address(p_err), 4)
            ar["off"] = fx.Int64(fx.Int32(_s_load(p_epoch, 0))) * fx.Int64(slot * WORLD)
            failed = fx.Int32(_load(err, 0, 0, 1, aux=SYS)[0]) != 0
            ar["limit"], ar["err"] = failed.select(fx.Int32(0), limit), p_err
            first = valid = fx.Int32(0)
        else:
            blocks = (_uniform(fx.Int32(_load(_rsrc(_address(p_num_valid), 4), 0, 0, 1)[0])) + (BM - 1)) // BM
            cs = _rsrc(_address(p_cs), (rows // BM + 1) * 4)
            first = _uniform(fx.Int32(_load(cs, blk * 4, 0, 1)[0]))
            valid = _uniform(fx.Int32(_load(cs, blk * 4 + 4, 0, 1)[0])) - first
            # Every other rank's chunk of the next block (this one's when last) landed: one wait a live workgroup.
            flags = _rsrc(_address(p_flags), WORLD * CH_MAX * 4)
            want = fx.Int32(_uniform(_load(_rsrc(_address(p_epoch), 4), 0, 0, 1, aux=SYS)[0]))
            nxt_blk = blk + 1
            chunk = (nxt_blk < blocks).select(nxt_blk, blk) // CHB_S
            peer = (lane < WORLD) & (lane != rank)

            def pending():
                seen = fx.Int32(_load_if(flags, peer, (lane * CH_MAX + chunk) * 4, 1, aux=SYS)[0])
                return _ballot_any(peer & (((seen - want) & _EPOCH_BITS) > (_EPOCH_BITS >> 1)))

            err = _rsrc(_address(p_err), 4)
            _when(live > 0, lambda: _wave0_wait(pending, limit, err, p_err, lane, wave, ERR_ENTRY, gave_up=False))
        args = (lut_lds, act_lds, dummy, block, lane, wave, group, M, rows, blk, first, valid, p_land)
        tail = (p_out, p_sorted_weights)
        routed = block.expert != E
        for subs in range_constexpr(1, BM // 16 + 1):
            if (live == subs) & routed:
                run(subs, *args, p_w, p_d, *tail, p_w_scale, slot)
            if (live == subs) & (block.expert == E):
                run(subs, *args, p_sw, p_sw, *tail, p_ss, slot, shared=True)

    def blocks(a):
        return sorted_blocks(a["M"], a["task_num"], TOPK, E)

    def grid(a):
        if RXCD:
            return (G, _routed_rows(blocks(a), a["M"], BM, RXCD, XCDS, True), 1)
        return (G, blocks(a), 1)

    return launcher(
        a8w4_down_stream_h,
        grid,
        (64 * W, 1, 1),
        extra=("task_num",),
        derived={"rows": lambda a: a["task_num"] * BM},
        packed_fp32=False,
    )
