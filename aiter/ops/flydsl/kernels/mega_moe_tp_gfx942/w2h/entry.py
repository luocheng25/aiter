# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""a8w4_w2h_quant_ag[_head]_sort_det: the w2h family's stream entry (kernels.md 3.1 A, B): quant_ag's push workgroups
and the deterministic sort with compact block starts in one launch (stream.compile_stream_prep DET / FUSED's sort with
the entry, on any of the family's world sizes: the sorting workgroups wait for the routes in loads of at most 4
words)."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl

from ...communication_ops_utils import atomic_add_global_at
from ..common import (
    _DROP,
    _EPOCH_BITS,
    ERR_ENTRY,
    SYS,
    _address,
    _ballot_any,
    _bpermute,
    _entry,
    _load,
    _load_if,
    _loop,
    _loop_carry,
    _rsrc,
    _store,
    _store_if,
    _uniform,
    _wave0_wait,
    _when,
    launcher,
)
from ..cross_rank import AG_CHUNK, AG_EPOCH_WORDS, AG_SDONE, AG_SORT_GEN, ag_entry_flag_words, ag_route_flag0
from ..cross_rank import ag_name, quant_ag_body
from ..stream import _PREP_PIECE, _PREP_ROUND, PREP_CHUNK, _lds_base, _lds_inc, _lds_put, _lds_word


def kernel_name(HEAD=None):
    """Symbol and last_path label of compile_entry_sort."""
    return ag_name(False, HEAD is not None).replace("a8w4_", "a8w4_w2h_", 1) + "_sort_det"


def _sort_arrive(WORLD, p_tab, p_epoch, p_err, rank, limit, nwg, j, n_sort):
    # A sorting workgroup j of the n_sort (< AG_SORT_GEN) of the quant_ag_body SORT entry (nwg <= AG_SORT_NWG push
    # workgroups): wait (wave 0, bounded, ERR_ENTRY) until every push workgroup's routes landed here (R[w][s] at its
    # epoch + 1), the route flags of a push workgroup read 4 words a load (WORLD 8: two), then arrive once (j 0 tops
    # the generation up to AG_SORT_GEN).
    tid = fx.Int32(gpu.thread_id("x"))
    lane = tid & 63
    wave = _uniform(tid >> 6)
    tab = _rsrc(_address(p_tab), 2 * WORLD * 8)
    own_flags = _rsrc(_entry(tab, WORLD, 1, rank), ag_entry_flag_words(WORLD) * 4)
    ep_rsrc = _rsrc(_address(p_epoch), AG_EPOCH_WORDS * 4)
    err_rsrc = _rsrc(_address(p_err), 4)
    live = lane < nwg
    want = (fx.Int32(_load_if(ep_rsrc, live, lane * 4, 1, aux=SYS)[0]) + 1) & _EPOCH_BITS
    flags = (ag_route_flag0(WORLD) + lane * WORLD) * 4

    def pending():
        seen = []
        for q in range(0, WORLD, 4):
            seen += _load_if(own_flags, live, flags if q == 0 else flags + 4 * q, min(4, WORLD - q), aux=SYS)
        late = fx.Int32(seen[0]) != want
        for s in range(1, WORLD):
            late = late | (fx.Int32(seen[s]) != want)
        return _ballot_any(live & late)

    _wave0_wait(pending, limit, err_rsrc, p_err, lane, wave, ERR_ENTRY, gave_up=False)
    step = (j == 0).select(fx.Int32(AG_SORT_GEN + 1) - n_sort, fx.Int32(1))
    _when(
        tid == 0,
        lambda: atomic_add_global_at(_address(p_epoch) + fx.Int64(AG_SDONE * 4), step),
    )


@functools.cache
def compile_entry_sort(spec, *, BM, HEAD=None):
    """Launcher (ids, w, x, sorted_ids, sorted_weights, sorted_expert_ids, num_valid, loc, xq, xs, out, M, n_sort, rows,
    x_local, ids_local, tw_local, tab, epoch, err, m, rank, limit, nwg, cs, cnt, chunks, stream) of the stream tier's
    entry (spec: Spec; H % 1024): stream.compile_stream_prep DET, FUSED, SHARED, not QUANT with quant_ag's push
    workgroups (spec.W, HEAD) and the compact block starts in its launch (stream.stream_prep_sizes; ids / w / xq / xs
    this rank's entry inbox, Workspace.entry_views, the routing spec.COLS wide; nwg = cross_rank.ag_grid(m, <=
    AG_SORT_NWG) push workgroups first): every rank's rows of x BF16 [m, H] quantized and their routing gathered into
    the inbox (quant_ag; HEAD: only the rows' first HEAD 1024-byte chunks sent to the peers), the routes sorted into
    blocks of BM rows in (token, slot) order within an expert, the shared expert's column as the first ceil(M / BM)
    blocks (expert E), cs int32 [blocks + 1] the compact block starts; the first sorting workgroup zeroes the mid
    all-gather's chunk counters cnt int32 [chunks] once every rank's routes landed (every rank's previous call is past
    its Y: every queue's POLLs of it done; xfer.compile_send CS)."""
    WORLD, H, TOPK, E = spec.W, spec.H, spec.COLS, spec.E
    assert H % PREP_CHUNK == 0 and H % AG_CHUNK == 0 and BM in (16, 32, 64), (H, BM)
    RAUX = SYS  # the routes: written by other workgroups of this launch
    LOG_BM = BM.bit_length() - 1
    EPT = -(-E // 256)  # consecutive experts per thread in the scan
    ES = 256 * EPT
    CNT, BEF, CUR = 0, ES + 64, 2 * (ES + 64)
    WTOT = 3 * (ES + 64)
    ZERO_ROUNDS = -(-2 * (ES + 64) // 256)
    LDS_WORDS = max(WTOT + 8, 256 * ZERO_ROUNDS)  # the valid rows' wave totals too
    WC = LDS_WORDS  # each wave's count of a piece's routes per expert [4][ES], then 64 dummy words
    WC_ROUNDS = -(-(4 * ES + 64) // 256)
    LDS_WORDS = WC + 256 * WC_ROUNDS

    def round_ids(base, tid, ids_rsrc):
        return [
            w
            for u in range(_PREP_ROUND // 1024)
            for w in _load(ids_rsrc, (base + (tid + 256 * u) * 4) * 4, 0, 4, aux=RAUX)
        ]

    def count(lds, base, tid, lane, R, start, words, before):
        for u in range(_PREP_ROUND // 1024):
            for v in range(4):
                i = base + (tid + 256 * u) * 4 + v
                e = fx.Int32(words[4 * u + v])
                ok = (i < R) & (e >= 0) & (e < E)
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

    def scan(lds, tid, lane, wave, shift, M):
        counts = [_lds_word(lds + (CNT + tid * EPT + k) * 4) for k in range(EPT)]
        padded = [((c + (BM - 1)) >> LOG_BM) << LOG_BM for c in counts]
        local = padded[0]
        for p in padded[1:]:
            local = local + p
        incl = wave_scan(lane, local)
        _lds_put(lds + (lane == 63).select(WTOT + wave, CNT + ES + lane) * 4, incl)
        # the valid rows' scan too: the routed experts' compact rows after the M shared ones
        ulocal = counts[0]
        for c in counts[1:]:
            ulocal = ulocal + c
        uincl = wave_scan(lane, ulocal)
        _lds_put(lds + (lane == 63).select(WTOT + 4 + wave, CNT + ES + lane) * 4, uincl)
        gpu.barrier()
        totals = [_lds_word(lds + (WTOT + w) * 4) for w in range(4)]
        utotals = [_lds_word(lds + (WTOT + 4 + w) * 4) for w in range(4)]
        ustart = uincl - ulocal + M
        for w in range(3):
            ustart = ustart + (wave > w).select(utotals[w], fx.Int32(0))
        starts = []
        for k in range(EPT):
            starts.append(ustart)
            ustart = ustart + counts[k]
        starts.append(utotals[0] + utotals[1] + utotals[2] + utotals[3] + M)
        offset = incl - local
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
        return counts, padded, offsets, total, starts

    def scatter_det(lds, lane, wave, R, i, ids, weights, sid_rsrc, sw_rsrc, loc_rsrc):
        # The piece's routes ranked in thread order: earlier waves' counts of the expert, then the lanes below.
        e = fx.Int32(ids)
        ok = (i < R) & (e >= 0) & (e < E)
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
        keep = keep & (i % TOPK != TOPK - 1)
        _store_if(loc_rsrc, [fx.Uint32(ok.select(pos, fx.Int32(-1)))], keep, i * 4)
        last = ok & (rank == mine - 1) & (after == 0)
        gpu.barrier()
        _lds_put(lds + last.select(CUR + safe, WC + 4 * ES + lane) * 4, pos + 1)
        _lds_put(lds + ok.select(WC + wave * ES + safe, WC + 4 * ES + lane) * 4, fx.Int32(0))
        gpu.barrier()

    def shared_rows(k, tid, M, sb_rows, ids_rsrc, w_rsrc, sid_rsrc, sw_rsrc, se_rsrc, loc_rsrc, cs_rsrc):
        # Sorted row p of the shared blocks: token p (padding: M), its weight where live, loc's last column.
        p = k * 256 + tid
        real = p < M
        last = p * TOPK + (TOPK - 1)
        first_id = fx.Int32(_load_if(ids_rsrc, real, p * TOPK * 4, 1, aux=RAUX)[0])
        last_id = fx.Int32(_load_if(ids_rsrc, real, last * 4, 1, aux=RAUX)[0])
        weight = _load_if(w_rsrc, real, last * 4, 1, aux=RAUX)[0]
        live = real & (first_id >= 0) & (last_id == E)
        inside = p < sb_rows
        token = real.select(p | ((TOPK - 1) << 24), M)
        _store_if(sid_rsrc, [fx.Uint32(token)], inside, p * 4)
        _store_if(sw_rsrc, [live.select(weight, fx.Uint32(0))], inside, p * 4)
        _store_if(loc_rsrc, [fx.Uint32(live.select(p, fx.Int32(-1)))], real, last * 4)
        head = inside & ((p & (BM - 1)) == 0)
        _store_if(se_rsrc, [fx.Uint32(E)], head, (p >> LOG_BM) * 4)
        _store_if(cs_rsrc, [fx.Uint32(p)], head, (p >> LOG_BM) * 4)

    push = quant_ag_body(WORLD=WORLD, H=H, WIDTH=TOPK, HEAD=HEAD, SORT=True)

    @flyc.kernel(known_block_size=[256, 1, 1], name=kernel_name(HEAD))
    def a8w4_w2h_entry_sort(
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
        p_out: fx.Pointer,  # unread: keeps the kernel argument layout of stream.compile_stream_prep
        M: fx.Int32,
        n_sort: fx.Int32,
        rows: fx.Int32,
        p_xl: fx.Pointer,
        p_idl: fx.Pointer,
        p_twl: fx.Pointer,
        p_tab: fx.Pointer,
        p_epoch: fx.Pointer,
        p_err: fx.Pointer,
        m: fx.Int32,
        rank: fx.Int32,
        limit: fx.Int32,
        nwg: fx.Int32,
        p_cs: fx.Pointer,
        p_cnt: fx.Pointer,
        chunks: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        wg = fx.Int32(gpu.block_id("x"))
        # The push workgroups launch first; the sorting, then the shared-row ones (n_like) are numbered from 0.
        n_like = n_sort + ((((M + (BM - 1)) >> LOG_BM) << LOG_BM) + 255) // 256
        entry_sync = (WORLD, p_tab, p_epoch, p_err, rank, limit, nwg)
        wg = (wg < nwg).select(wg + n_like, wg - nwg)
        lds = _lds_base(LDS_WORDS * 4)
        cs_rsrc = _rsrc(_address(p_cs), ((rows >> LOG_BM) + 1) * 4)
        sb_rows = ((M + (BM - 1)) >> LOG_BM) << LOG_BM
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
            _sort_arrive(*entry_sync, wg, n_like)
            cnt = _rsrc(_address(p_cnt), chunks * 4)
            zero = lambda c: _store_if(cnt, [fx.Uint32(0)], c >= 0, c * 4, SYS)  # noqa: E731
            _when(wg == 0, lambda: _loop(tid, chunks, 256, zero))
            first = [
                _load(ids_rsrc, (start + tid) * 4, 0, 1, aux=RAUX)[0],
                _load(w_rsrc, (start + tid) * 4, 0, 1, aux=RAUX)[0],
            ]
            for j in range_constexpr(ZERO_ROUNDS):
                _lds_put(lds + (tid + 256 * j) * 4, 0)
            for j in range_constexpr(WC_ROUNDS):
                _lds_put(lds + (WC + tid + 256 * j) * 4, 0)
            gpu.barrier()
            for base, ids in range(
                fx.Int32(0), R, fx.Int32(_PREP_ROUND), init=round_ids(0, tid, ids_rsrc)
            ):
                ahead = round_ids(fx.Int32(base) + _PREP_ROUND, tid, ids_rsrc)
                histogram(lds, fx.Int32(base), tid, lane, R, start, list(ids))
                counted = yield ahead  # noqa: F841
            gpu.barrier()
            counts, padded, offsets, total, starts = scan(lds, tid, lane, wave, sb_rows, M)
            gpu.barrier()
            for u, own in range(fx.Int32(0), span, fx.Int32(1), init=first):
                i = start + fx.Int32(u) * _PREP_PIECE + tid
                ahead = (i + _PREP_PIECE) * 4
                following = [
                    _load(ids_rsrc, ahead, 0, 1, aux=RAUX)[0],
                    _load(w_rsrc, ahead, 0, 1, aux=RAUX)[0],
                ]
                scatter_det(lds, lane, wave, R, i, own[0], own[1], sid_rsrc, sw_rsrc, loc_rsrc)
                placed = yield following  # noqa: F841
            for k in range_constexpr(EPT):
                expert = tid * EPT + k
                owned = (expert < E) & (expert - (expert // n_sort) * n_sort == wg)
                b0 = offsets[k] >> LOG_BM
                b1 = b0 + owned.select(padded[k] >> LOG_BM, fx.Int32(0))
                for b in range(b0, b1):
                    _store(se_rsrc, [fx.Uint32(expert)], b * 4)
                    _store(cs_rsrc, [fx.Uint32(starts[k] + (b - b0) * BM)], b * 4)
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
            valid = total + sb_rows
            _store_if(
                _rsrc(_address(p_nv), 8),
                [fx.Uint32(valid), fx.Uint32(M)],
                (wg == 0) & (tid == 0),
                fx.Int32(0),
            )
            _store_if(cs_rsrc, [fx.Uint32(starts[EPT])], (wg == 0) & (tid == 0), (valid >> LOG_BM) * 4)
        else:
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
                cs_rsrc,
            )
            k = wg - n_sort

            def rows_after_routes():
                _sort_arrive(*entry_sync, wg, n_like)
                shared_rows(k, *rows_args)

            entry = (p_xl, p_idl, p_twl, p_xq, p_xs, p_ids, p_w, p_tab, p_epoch, p_err, m, rank, limit, nwg)
            _when(k < n_like - n_sort, rows_after_routes, lambda: push(*entry, wg - n_like))

    def grid(a):
        wgs = a["n_sort"] + ((a["M"] + (BM - 1)) // BM * BM + 255) // 256
        return (wgs + a["nwg"], 1, 1)

    return launcher(a8w4_w2h_entry_sort, grid, (256, 1, 1))
