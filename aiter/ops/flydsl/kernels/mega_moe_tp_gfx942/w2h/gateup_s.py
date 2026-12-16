# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""a8w4_w2h_gateup_bm{B}_sh[_ag]_q[_ar]: the w2h family's stream Gate/Up (kernels.md 3.2 B, 3.5 E2, E3): sorted blocks
of B rows streaming their expert's w1 (16-byte layout; the shared expert's blocks fused in), the mid quantized per
1 x 128 group of this rank's I slice into its landing slot by compact row, counted per chunk for xfer.compile_send (CS);
ar: per row into every rank's landing by route."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl

from ...communication_ops_utils import atomic_add_global_at
from ..common import (
    ACTS,
    _DROP,
    _EPOCH_BITS,
    _SMALL_SCALE,
    ERR_ENTRY,
    SYS,
    W16_BLOCK_BYTES,
    W16_D_BLOCK_BYTES,
    _address,
    _atomic_umax,
    _ballot_any,
    _bpermute,
    _decode_pair,
    _entry,
    _flag_peers,
    _if_words,
    _lanes_max,
    _load,
    _load_if,
    _loop,
    _markstein,
    _maxnum_of_word,
    _maxnum_word,
    _mfma,
    _pack64,
    _pack_fp8x4,
    _pick,
    _report_timeout,
    _row_scale,
    _rsrc,
    _s_load,
    _spin,
    _store,
    _store_if,
    _umax,
    _uniform,
    _wave0_wait,
    _when,
    delta_bytes_w16,
    delta_dwords_w16,
    fp8_lut,
    launcher,
    sorted_blocks,
    weight_bytes,
)
from ..cross_rank import AG_CHUNK, AG_STREAM_WORDS, ag_stream_flag0
from ..stream import (
    _LUT_LDS,
    QSYNC_WORDS,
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
    ar_ptab_words,
)
from . import xfer
from .spec import CHB_S

GROUP_WAVES = 8  # blocks of 64 rows, no tail group: a workgroup's waves, a 1 x 128 group (16 gate / up channels a wave)
PAIR_WAVES = 4  # else: 64 channels a workgroup, a group over a pair of workgroups
PREFETCH = 5  # weight steps in flight
W_AUX = 2  # cache policy bits of the routed weight loads
ACT_BYTES = 16  # activation bytes a lane loads a step at most
EU_WAVES = {16: 6, 32: 5, 64: 4}  # the occupancy the registers must allow, by block rows
AG_PUSHERS = 8  # the fused entry's pushing workgroups at most
AG_PUSH_ROWS = 2  # rows a pushing wave has in flight


def kernel_name(BM, HEAD=None, MODE="ag_rs"):
    """Symbol and last_path label of compile_gateup_s."""
    return f"a8w4_w2h_gateup_bm{BM}_sh" + "_ag" * (HEAD is not None) + "_q" + "_ar" * (MODE == "ar")


@functools.cache
def compile_gateup_s(spec, *, BM, HEAD=None, RXCD=0, AUX=0, MODE="ag_rs"):
    """Launcher (x, w, w_delta, land, sorted_ids, sorted_expert_ids, num_valid, w_scale, x_scale, M, shared_w,
    shared_scale, [tab, epoch, err, m, rank, limit,] cnt, qsync, qerr, qlimit, cs, desc, stab, sepoch, srank, srows,
    task_num, stream) of the stream
    tier's Gate/Up (spec: Spec; w1_w16; H % 1024 with HEAD): the common.ACTS[spec.ACT] mid of each route of x FP8
    [M, H] (x_scale f32 [M]) in sorted blocks of BM (16 / 32 / 64) rows (compile_stream_prep DET / CSTART / FUSED's);
    w / w_delta / w_scale f32 [E, 2I]: this rank's I slice of w1 in the 16-byte layout of common.py (gate rows first);
    blocks of expert E the shared expert's (shared_w: weights.shared_stream_w1 W16, shared_scale f32 [2I], their loads'
    cache policy bits AUX). Each block's mid is quantized per 1 x 128 group (the last one T wide when spec.T) as
    row_quant_fp8 quantizes a row, into land, this rank's landing slot uint8 [rows, spec.SROWB] by compact row (sorted
    block b's valid rows at cs[b] ..: I FP8, then the row's spec.NG f32 group scales, group k's at byte I + 4 k),
    written through. BM 64 without a tail group (spec.T 0): workgroup k of a block (spec.NG of them, GROUP_WAVES
    waves) is its group k's channels and takes the group's row abs-max itself; else (BM 16 / 32, BM 64 with spec.T 64):
    a workgroup is 64 channels of a block (I / 64 of them, PAIR_WAVES waves), group k's row abs-max taken
    over workgroups 2 k, 2 k + 1 (an unpaired tail group's alone) through qsync int32 [task_num NF QSYNC_WORDS] (zero
    when allocated, then only this kernel's; a pair waits for each other at most qlimit, then ERR_ENTRY in qerr). Each
    workgroup adds 1 to its block's chunk counter cnt[b // CHB_S] once its stores are done (entry.compile_entry_sort
    zeroed them); one more workgroup, launched first, submits the mid all-gather's packets (xfer.send_stream: desc,
    stab = Workspace.htab, its epoch sepoch, srank, srows rows a slot, qerr, qlimit). HEAD (the fused entry,
    kernels.md 3.2 B): x is this rank's quant_ag inbox (Workspace.entry_views, tab = Workspace.qtab) after quant_ag
    HEAD, which wrote this rank's m rows at rank m, every rank's scales and the first HEAD 1024 K-bytes of every rank's
    rows; min(AG_PUSHERS, 64 / W) workgroups send the rest of this rank's rows to every peer and flag each chunk with
    epoch[0]; the blocks wait for a chunk's flags before loading it (limit, ERR_ENTRY in err). RXCD > 0: the routed
    blocks in XCD chunks of RXCD sorted blocks (stream._xcd_routed).
    MODE "ar" (the ar stream tier, kernels.md 3.5 E3; no HEAD; compile_stream_prep FUSED's sort): launcher (x, ..., M,
    shared_w, shared_scale, qs, qsync, qerr, qlimit, ptab, ppar, qpar, task_num, stream); a workgroup is 64 channels of
    a block (I / 64 of them, PAIR_WAVES waves), the rows' abs-max taken over the block's workgroups through qsync int32
    [task_num QSYNC_WORDS] (as above), each row quantized as row_quant_fp8 quantizes it into land, this rank's slot of
    its own landing (spec.AROWB-byte rows: route (token, slot)'s at row token COLS + slot, I FP8 then the row's f32
    scale and 12 zero bytes), and every peer's (ptab int64 [W - 1] as int32, stream.ar_ptab_words: each peer's address
    of this rank's slot, rank + 1 + k's at k), all qpar x ppar[0] bytes past those addresses (the call's parity), with
    system scope and no flag (the data is the flag: stream.AR_SENTINEL until written; a workgroup's 64 channels of a row
    one 64-byte run); qs unread."""
    AR = MODE == "ar"
    assert MODE in ("ag_rs", "ar") and (HEAD is None or not AR), (MODE, HEAD)
    I, K, TOPK, E, NF, T = spec.I, spec.H, spec.COLS, spec.E, spec.NF, spec.T
    N, ROWB = 2 * I, spec.SROWB
    act_clamp, act_fn = ACTS[spec.ACT].clamp, ACTS[spec.ACT].act
    LIMIT, XCDS = spec.LIMIT, spec.XCDS
    NB = I // 16
    assert T in (0, 64) and K % 128 == 0 and BM in (16, 32, 64), (I, K, BM)
    KB = K // 64
    W_BYTES = weight_bytes(N, K)
    UP = I // 16
    SLOT = BM * 64
    wide = BM == 64  # 64-K steps two at a time, the LUT in registers
    # BM 64 with a tail group (T 64): 64 channels a workgroup too (a group of it computed twice: 11 % more waves)
    W = GROUP_WAVES if wide and not T and not AR else PAIR_WAVES
    PAIRED = W == PAIR_WAVES and not AR
    # the ring's steps are those of 4 waves (a loader thread's bytes halve with 8)
    ACT_STEPS = max(ACT_BYTES * PAIR_WAVES // BM, 2 if wide else 1)
    LUT_LDS = not wide
    assert ACT_STEPS > 1 and ACT_STEPS & (ACT_STEPS - 1) == 0 and KB % ACT_STEPS == 0, (K, ACT_STEPS)
    SYNC = ACT_STEPS
    LOADER = ACT_STEPS * SLOT // (64 * W)
    assert LOADER * 64 * W == ACT_STEPS * SLOT and LOADER in (4, 8, 16, 32, 64), (BM, LOADER)
    assert SYNC <= PREFETCH and SYNC % 2 == 0, SYNC
    RING = 2 * SYNC
    ACT_LDS = RING * SLOT
    KC, KD = K // 128, delta_dwords_w16(K)
    D_BYTES = delta_bytes_w16(N, K)
    UP16 = UP * KC * W16_BLOCK_BYTES
    UPD16 = UP * KD * W16_D_BLOCK_BYTES
    # workgroups a block: a 1 x 128 group each (8 16-channel blocks, the tail group's 4 twice), or 64 channels each (a
    # group pair's 2 k, 2 k + 1; T: the last one alone; ar: the row's)
    G = NB // W if PAIRED or AR else spec.NG
    assert BM // 16 <= W and NB == 8 * NF + T // 16 and G <= 16, (BM, NB, NF, T)
    assert not (PAIRED or AR) or NB % W == 0, (NB, W)
    if AR:
        PEERS, AROWB = spec.W - 1, spec.AROWB
        assert ACT_LDS >= BM * (W * 4 + 64), (ACT_LDS, BM)  # the rows' peaks, then the 64-byte runs
    AG = spec.W if HEAD is not None else 0
    NP = 0
    if AG:
        assert K % AG_CHUNK == 0, K
        NP = min(AG_PUSHERS, 64 // AG)
        assert NP >= 1, NP
    PROWS = 0 if AR else -(-(NP + 1) // G)  # grid rows of the pushers and the send workgroup (NP)
    if AG:
        CH = K // 1024
        AG_FROM = HEAD
        assert 0 <= AG_FROM < CH, AG_FROM
        F0 = ag_stream_flag0(AG)
        assert CH * AG * NP <= AG_STREAM_WORDS
        FLAG_BYTES = (F0 + AG_STREAM_WORDS) * 4

    def ag_push(j, lane, wave, tid, m, rank, tab, want):
        # Pusher j: this rank's rows [j RP, (j + 1) RP) chunk by chunk to every peer; each chunk then flagged.
        M = m * AG
        RP = (m + (NP - 1)) // NP
        r0 = j * RP
        r1 = r0 + RP
        r1 = (r1 < m).select(r1, m)
        own = _rsrc(_entry(tab, AG, 0, rank), M * K)
        peers = [(rank + k) & (AG - 1) for k in range(1, AG)]
        peer_xq = [_rsrc(_entry(tab, AG, 0, p), M * K) for p in peers]
        peer_flags = [_rsrc(_entry(tab, AG, 1, p), FLAG_BYTES) for p in peers]
        n_it = (RP + (W * AG_PUSH_ROWS - 1)) // (W * AG_PUSH_ROWS)
        for c in range(AG_FROM, CH):

            def rows(i, c=c):
                got = []
                for b in range(AG_PUSH_ROWS):
                    r = r0 + (i * AG_PUSH_ROWS + b) * W + wave
                    ok = r < r1
                    at = (rank * m + r) * K + c * 1024 + lane * 16
                    got.append((_load_if(own, ok, at, 4), ok, at))
                for words, ok, at in got:
                    for px in peer_xq:
                        _store_if(px, words, ok, at, SYS)

            _loop(0, n_it, 1, rows)
            flag = (F0 + (c * AG + rank) * NP + j) * 4
            _flag_peers(
                peer_flags,
                lambda: [want],
                lambda p, flag=flag: (tid == 0).select(flag, fx.Int32(_DROP)),
            )

    def pair_of(group):
        # (group k of the workgroup's 64 channels, whether it shares it with another workgroup: None when all do)
        k = group >> 1
        return k, (k < NF if T else None)

    def q_sync(qargs, blk, group):
        # This block's group pair's arrival count, read before the main loop (it changes only within this call's
        # generation; an unpaired workgroup never reads its pair's).
        k, paired = pair_of(group)
        if T:
            k = paired.select(k, fx.Int32(NF - 1))
        sync = _rsrc(_address(qargs[2]), qargs[5] * (NF * QSYNC_WORDS * 4))
        return sync, _load(sync, (blk * NF + k) * (QSYNC_WORDS * 4), 0, 1, aux=SYS)[0]

    def q_rows_pair(S, values, block, channel, lane, wave, group, M, act_lds, qargs, qs):
        # The rows' abs-max of each 1 x 128 group over its pair of workgroups (_maxnum_word, atomic max into this
        # generation's half of the pair's words), one arrival each, then this workgroup's channels quantized as
        # row_quant_fp8 quantizes a whole row. A generation adds 16 to the count (the lead 2 k adds 15, 2 k + 1 adds 1),
        # so count & ~15 is its start and bit 4 its half; the lead zeroes the other half for the next one. An unpaired
        # workgroup (the tail group's) takes its own abs-max.
        p_q, p_qs, p_qsync, p_qerr, qlimit, blocks, blk = qargs[:7]
        sync, seen0 = qs
        t = lane & 15
        count = fx.Uint32(_uniform(seen0))
        base = count & fx.Uint32(0xFFFFFFF0)
        half = fx.Int32((count >> 4) & fx.Uint32(1))
        k, paired = pair_of(group)
        at = (blk * NF + (paired.select(k, fx.Int32(NF - 1)) if T else k)) * QSYNC_WORDS

        def lead():
            return (group & 1) == 0

        rows_at = at + 32 + half * 64
        peaks = [_lanes_max(_maxnum_word(values[s]), (16, 32)) for s in range(S)]
        # The activation ring is free once every wave is past this barrier.
        _lds_barrier()
        for s in range(S):
            _lds_store(act_lds + ((s * 16 + t) * W + wave) * 4, [peaks[s]])
        _lds_barrier()
        local = []  # every wave: each row's word over this workgroup's 64 channels
        for s in range(S):
            parts = _lds_vec(act_lds + (s * 16 + t) * (W * 4), W)
            peak = parts[0]
            for w in range(1, W):
                peak = _umax(peak, parts[w])
            local.append(peak)

        def merge():
            # Wave s < S: rows 16 s .. 16 s + 15; its atomics complete before the workgroup's arrival (by wave 0, after
            # a barrier when S > 1).
            peak = _pick(local, wave)
            row_at = _address(p_qsync) + fx.Int64((rows_at + wave * 16 + t) * 4)
            live = (lane < 16) & (_pick(block.token, wave) < M)
            _when(live, lambda: _atomic_umax(row_at, peak))
            rocdl.s_waitcnt(vmcnt=0)

        _when((wave < S) & paired if T else wave < S, merge)
        if S > 1:
            gpu.barrier()
        step = lead().select(fx.Int32(15), fx.Int32(1))
        arrive = (wave == 0) & (lane == 0)
        if T:
            arrive = arrive & paired
        _when(arrive, lambda: atomic_add_global_at(_address(p_qsync) + fx.Int64(at * 4), step))

        def pending():
            seen = fx.Uint32(_uniform(fx.Int32(_load(sync, at * 4, 0, 1, aux=SYS)[0])))
            if T:
                return paired & ((seen - base) < fx.Uint32(16))
            return (seen - base) < fx.Uint32(16)

        err = _rsrc(_address(p_qerr), 4)
        _wave0_wait(pending, qlimit, err, p_qerr, lane, wave, ERR_ENTRY, gave_up=False)
        if T:
            amax = [paired.select(fx.Uint32(_load_if(sync, paired, (rows_at + 16 * s + t) * 4, 1, aux=SYS)[0]),
                                  local[s]) for s in range(S)]
        else:
            amax = [_load(sync, (rows_at + 16 * s + t) * 4, 0, 1, aux=SYS)[0] for s in range(S)]
        q_rsrc = _rsrc(_address(p_q), blocks * (BM * ROWB))
        first = _uniform(fx.Int32(_load(_rsrc(_address(qargs[7]), (blocks + 1) * 4), blk * 4, 0, 1)[0]))
        for s in range(S):
            scale = _row_scale(_maxnum_of_word(amax[s]))
            fast = _markstein(scale)
            small = scale < fx.Float32(_SMALL_SCALE)

            def exact(s=s, scale=scale, fast=fast, small=small):
                return [_pack_fp8x4([small.select(x / scale, fast(x)) for x in values[s]])]

            word = _if_words(
                _ballot_any(small), exact, lambda s=s, fast=fast: [_pack_fp8x4([fast(x) for x in values[s]])], 1
            )[0]
            # written through: the SDMA reads them from memory
            live = block.token[s] < M
            writer = lead() & (wave == 0) & (lane < 16) & live
            land_at = (first + 16 * s + t) * ROWB
            _store(q_rsrc, [word], live.select(land_at + channel, fx.Int32(_DROP)), SYS)
            s_at = land_at + I + 4 * (group >> 1)
            _store(q_rsrc, [scale.bitcast(fx.Uint32)], writer.select(s_at, fx.Int32(_DROP)), SYS)
        _when(
            (lead() & paired if T else lead()) & (wave == 0),
            lambda: _store(sync, [fx.Uint32(0)], (at + 96 - half * 64 + lane) * 4, SYS),
        )
        # The block's chunk counts this workgroup once every wave's landing stores are done (the SDMA copies after
        # them); one atomic a workgroup (one a wave contends on the chunk's counter).
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        cnt_at = _address(p_qs) + fx.Int64((blk // CHB_S) * 4)
        _when((wave == 0) & (lane == 0), lambda: atomic_add_global_at(cnt_at, 1))

    def q_rows_group(S, values, block, channel, lane, wave, group, M, act_lds, qargs):
        # The rows' abs-max of the workgroup's group over its waves (_maxnum_word, combined by unsigned max), then its
        # channels quantized as row_quant_fp8 quantizes a whole row.
        p_q, p_qs, _, _, _, blocks, blk, p_cs = qargs
        t = lane & 15
        peaks = [_lanes_max(_maxnum_word(values[s]), (16, 32)) for s in range(S)]
        # The activation ring is free once every wave is past this barrier.
        _lds_barrier()
        for s in range(S):
            _lds_store(act_lds + ((s * 16 + t) * W + wave) * 4, [peaks[s]])
        _lds_barrier()
        amax = []
        for s in range(S):
            parts = _lds_vec(act_lds + (s * 16 + t) * (W * 4), W)
            peak = parts[0]
            for w in range(1, W):
                peak = _umax(peak, parts[w])
            amax.append(peak)
        q_rsrc = _rsrc(_address(p_q), blocks * (BM * ROWB))
        first = _uniform(fx.Int32(_load(_rsrc(_address(p_cs), (blocks + 1) * 4), blk * 4, 0, 1)[0]))
        for s in range(S):
            scale = _row_scale(_maxnum_of_word(amax[s]))
            fast = _markstein(scale)
            small = scale < fx.Float32(_SMALL_SCALE)

            def exact(s=s, scale=scale, fast=fast, small=small):
                return [_pack_fp8x4([small.select(x / scale, fast(x)) for x in values[s]])]

            word = _if_words(
                _ballot_any(small), exact, lambda s=s, fast=fast: [_pack_fp8x4([fast(x) for x in values[s]])], 1
            )[0]
            # written through: the SDMA reads them from memory
            live = block.token[s] < M
            writer = (wave == 0) & (lane < 16) & live
            land_at = (first + 16 * s + t) * ROWB
            _store(q_rsrc, [word], live.select(land_at + channel, fx.Int32(_DROP)), SYS)
            s_at = land_at + I + 4 * group
            _store(q_rsrc, [scale.bitcast(fx.Uint32)], writer.select(s_at, fx.Int32(_DROP)), SYS)
        # The block's chunk counts this workgroup once every wave's landing stores are done (the SDMA copies after
        # them); one atomic a workgroup (one a wave contends on the chunk's counter).
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        cnt_at = _address(p_qs) + fx.Int64((blk // CHB_S) * 4)
        _when((wave == 0) & (lane == 0), lambda: atomic_add_global_at(cnt_at, 1))

    def q_sync_ar(qargs, blk):
        # ar: this block's arrival count, read before the main loop (it changes only within this call's generation).
        sync = _rsrc(_address(qargs[2]), qargs[5] * (QSYNC_WORDS * 4))
        return sync, _load(sync, blk * (QSYNC_WORDS * 4), 0, 1, aux=SYS)[0]

    def q_rows_ar(S, values, block, channel, lane, wave, group, M, act_lds, qargs, qs):
        # ar: the rows' abs-max over the block's G workgroups (_maxnum_word, atomic max into this generation's half of
        # the block's words), one arrival each, then this workgroup's channels quantized as row_quant_fp8 quantizes the
        # whole row. A generation adds 16 to the count (workgroup 0, the lead, tops up), so count & ~15 is its start
        # and bit 4 its half; the lead zeroes the other half for the next one.
        p_q, _, p_qsync, p_qerr, qlimit, _, blk, p_ptab, p_ppar, qpar = qargs
        sync, seen0 = qs
        t = lane & 15
        count = fx.Uint32(_uniform(seen0))
        base = count & fx.Uint32(0xFFFFFFF0)
        half = fx.Int32((count >> 4) & fx.Uint32(1))
        at = blk * QSYNC_WORDS
        rows_at = at + 32 + half * 64
        peaks = [_lanes_max(_maxnum_word(values[s]), (16, 32)) for s in range(S)]
        # The activation ring is free once every wave is past this barrier.
        _lds_barrier()
        for s in range(S):
            _lds_store(act_lds + ((s * 16 + t) * W + wave) * 4, [peaks[s]])
        _lds_barrier()

        def merge():
            # Wave s < S: rows 16 s .. 16 s + 15; its atomics complete before the workgroup's arrival (by wave 0, after
            # a barrier when S > 1).
            parts = _lds_vec(act_lds + (wave * 16 + t) * (W * 4), W)
            peak = parts[0]
            for w in range(1, W):
                peak = _umax(peak, parts[w])
            row_at = _address(p_qsync) + fx.Int64((rows_at + wave * 16 + t) * 4)
            live = (lane < 16) & (_pick(block.token, wave) < M)
            _when(live, lambda: _atomic_umax(row_at, peak))
            rocdl.s_waitcnt(vmcnt=0)

        _when(wave < S, merge)
        if S > 1:
            gpu.barrier()
        step = (group == 0).select(fx.Int32(17 - G), fx.Int32(1))
        _when((wave == 0) & (lane == 0), lambda: atomic_add_global_at(_address(p_qsync) + fx.Int64(at * 4), step))

        def pending():
            seen = fx.Uint32(_uniform(fx.Int32(_load(sync, at * 4, 0, 1, aux=SYS)[0])))
            return (seen - base) < fx.Uint32(16)

        err = _rsrc(_address(p_qerr), 4)
        _wave0_wait(pending, qlimit, err, p_qerr, lane, wave, ERR_ENTRY, gave_up=False)
        amax = [_load(sync, (rows_at + 16 * s + t) * 4, 0, 1, aux=SYS)[0] for s in range(S)]
        # this call's parity of this rank's slot in every landing: its own first, then the peers'
        span = M * (TOPK * AROWB)
        poff = fx.Int64(fx.Int32(_s_load(p_ppar, 0))) * fx.Int64(qpar)
        tab = [w for q in range(0, ar_ptab_words(PEERS + 1), 4) for w in _s_load(p_ptab, q, count=4)]
        lands = [_rsrc(_address(p_q) + poff, span)]
        lands += [_rsrc(_pack64(fx.Uint32(tab[2 * k]), fx.Uint32(tab[2 * k + 1])) + poff, span) for k in range(PEERS)]
        staged = []
        for s in range(S):
            scale = _row_scale(_maxnum_of_word(amax[s]))
            fast = _markstein(scale)
            small = scale < fx.Float32(_SMALL_SCALE)

            def exact(s=s, scale=scale, fast=fast, small=small):
                return [_pack_fp8x4([small.select(x / scale, fast(x)) for x in values[s]])]

            word = _if_words(
                _ballot_any(small), exact, lambda s=s, fast=fast: [_pack_fp8x4([fast(x) for x in values[s]])], 1
            )[0]
            # the row's last 16 bytes now (one lane a row: the scale, then zeros), the FP8 words below as 64-byte runs
            token = block.token[s]
            live = token < M
            writer = (group == 0) & (wave == 0) & (lane < 16) & live
            s_at = writer.select((token * TOPK + block.slot[s]) * AROWB + I, fx.Int32(_DROP))
            for land in lands:
                _store(land, [scale.bitcast(fx.Uint32)] + [fx.Uint32(0)] * 3, s_at, SYS)
            staged.append(word)
        _when((group == 0) & (wave == 0), lambda: _store(sync, [fx.Uint32(0)], (at + 96 - half * 64 + lane) * 4, SYS))
        # The workgroup's 64 channels of each row through LDS (past the peaks): wave s % W stores sub-block s, 4 lanes
        # a row of 16 bytes each, to every landing.
        stage = act_lds + BM * (W * 4)
        for s in range(S):
            _lds_store(stage + (s * 16 + t) * 64 + (channel - group * 64), [staged[s]])
        _lds_barrier()
        r, piece = lane >> 2, lane & 3
        for s in range(S):

            def put(s=s):
                words = _lds_vec(stage + (s * 16 + r) * 64 + piece * 16, 4)
                token = _bpermute(r * 4, block.token[s])
                at = (token * TOPK + _bpermute(r * 4, block.slot[s])) * AROWB + group * 64 + piece * 16
                at = (token < M).select(at, fx.Int32(_DROP))
                for land in lands:
                    _store(land, [words[e] for e in range(4)], at, SYS)

            _when(wave == s % W, put)

    def body(S, lut_lds, act_lds, block, lane, wave, group, M, ptrs, shared=False, ag=None, qargs=None):
        p_x, p_w, p_d, p_out, p_w_scale, p_x_scale = ptrs
        qs = q_sync(qargs, qargs[6], group) if PAIRED else q_sync_ar(qargs, qargs[6]) if AR else None
        expert = block.expert
        w_rsrc = _rsrc(_address(p_w) + fx.Int64(expert) * W_BYTES, W_BYTES)
        d_rsrc = _rsrc(_address(p_d) + fx.Int64(expert) * D_BYTES, D_BYTES)
        if shared:
            w_rsrc = _rsrc(_address(p_w), N * K)
        x_rsrc = _rsrc(_address(p_x), M * K)
        rb = group * W + wave

        # Load u (one per 64-K step): 128-K block u // 2 of the gate (u even) or up rows; lane 16g + i: row i, K 32g ..
        # 32g + 31 of the block.
        def load_w(u):
            kc, key = u // 2, u % 2
            w_off = (rb * KC + kc) * W16_BLOCK_BYTES + key * UP16
            w = _load(w_rsrc, lane * 16, w_off, 4, W_AUX)
            d = None
            if kc % 4 == 0:
                d_off = (rb * KD + kc // 4) * W16_D_BLOCK_BYTES + key * UPD16
                d = _load(d_rsrc, lane * 4, d_off, 1, W_AUX)[0]
            return w, d

        if shared:
            # Step kb: chains p = 0, 1 (16 FP8 bytes of the lane each), the routed operands after decoding; cached
            # (every shared block reads the same weights).
            def load_w(kb):
                off = (rb * KB + kb) * 2048
                return [_load(w_rsrc, lane * 16, off + p * 1024, 4, AUX) for p in range(2)], None

        # Ring slot [sub-block][row][64 B], row t's 16-byte chunks XOR-swizzled by (t >> 1) & 3 (writers, readers).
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
            token = _bpermute(ld_row * 4, token)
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

        def load_a(kb):
            aux = SYS if AG else 0
            return [_load(x_rsrc, v, kb * 64, chunk // 4, aux) for v, _ in parts]

        def write_a(kb, loads):
            for (_, address), words in zip(parts, loads):
                _lds_store(address + (kb % RING) * SLOT, words)

        row = lane & 15
        # Step 2kc + h, lane group g: 16-byte chunk 2(g % 2) + h of ring slot 2kc + g // 2 (K 128kc + 32g + 16h), MMA
        # c = 2h, 2h + 1; slots 2kc, 2kc + 1 share a barrier interval (SYNC even).
        rd16 = [
            act_lds + (lane >> 5) * SLOT + row * 64 + (((((lane >> 4) & 1) * 2 + h) ^ ((row >> 1) & 3)) << 4)
            for h in range(2)
        ]

        def read_a(kb):
            base = rd16[kb % 2] + ((kb - kb % 2) % RING) * SLOT
            xs = [_lds_vec(base + s * 1024, 4) for s in range(S)]
            return [(_pack64(x[0], x[1]), _pack64(x[2], x[3])) for x in xs]

        # Activations go first in each step: waiting for them never waits for later weights (vmcnt order).
        P = min(PREFETCH, KB)
        # Shared steps load twice the routed bytes: as many bytes in flight from fewer steps ahead.
        PW = min(P, 2) if shared else P
        if AG:
            # Fused entry: chunk c's flags (lane: source lane // NP, pusher lane % NP) are read one chunk ahead and
            # waited for before its first activation load; the weights go first (they wait for nothing).
            ag_flags, ag_want, ag_limit, ag_err, ag_rank = ag
            ag_live = (lane < AG * NP) & (lane // NP != ag_rank)

            def ag_flag(c):
                at = (F0 + c * (AG * NP) + lane) * 4
                return fx.Int32(_load_if(ag_flags, ag_live, at, 1, aux=SYS)[0])

            def ag_pending(seen):
                return _ballot_any(ag_live & (seen != ag_want))

            def ag_spin(c):
                late = _spin(lambda: ag_pending(ag_flag(c)), ag_limit)
                _report_timeout(late & (lane == 0), ag_err, ERR_ENTRY)

            ag_seen = {AG_FROM: ag_flag(AG_FROM)}
            plain_load_a = load_a

            def load_a(kb):
                if kb % 16 == 0 and kb // 16 >= AG_FROM:
                    c = kb // 16
                    _when(ag_pending(ag_seen.pop(c)), lambda: ag_spin(c))
                    if c + 1 < CH:
                        ag_seen[c + 1] = ag_flag(c + 1)
                return plain_load_a(kb)

            stages = [load_w(kb) for kb in range(PW)]
        acts = {kb: load_a(kb) for kb in range(0, min(2 * ACT_STEPS, KB), ACT_STEPS)}
        if not AG:
            stages = [load_w(kb) for kb in range(PW)]
        for kb in range(0, min(SYNC, KB), ACT_STEPS):
            write_a(kb, acts.pop(kb))
        _lds_barrier()
        acc = [[_zeros() for _ in range(S)] for _ in range(2)]
        deltas16, luts16 = [None, None], [None, None]

        # Step 2kc + h of key p: words 2h, 2h + 1 of block kc; one table per key and block, taken at h = 0.
        def decode(kb, p):
            kc, h = kb // 2, kb % 2
            w, d = stages[2 * kc + p]
            if h == 0:
                if d is not None:
                    deltas16[p] = d
                if LUT_LDS:
                    luts16[p] = _lut_at(lut_lds, deltas16[p], kc % 4)
                else:
                    sel = fx.Uint32((kc % 4) * 0x01010101)
                    luts16[p] = fp8_lut(deltas16[p], sel)
            return _decode_pair(w[2 * h : 2 * h + 2], luts16[p])

        if shared:

            def decode(kb, p):
                w = stages[kb][0][p]
                return [_pack64(w[0], w[1]), _pack64(w[2], w[3])]

        AHEAD = S == 4
        ahead = None
        for kb in range(KB):
            if kb % ACT_STEPS == 0 and kb + 2 * ACT_STEPS < KB:
                acts[kb + 2 * ACT_STEPS] = load_a(kb + 2 * ACT_STEPS)
            if kb + PW < KB:
                stages.append(load_w(kb + PW))
            if AHEAD:
                ops = ahead if kb else [decode(kb, p) for p in range(2)]
                if kb + 1 < KB:
                    ahead = [decode(kb + 1, p) for p in range(2)]
            b = read_a(kb)
            if AHEAD:
                # Sub-block outer: each sub-block's activations die after its 4 MMAs (block 64 at 4 waves / SIMD).
                for s in range(S):
                    for p in range(2):
                        for c in range(2):
                            acc[p][s] = _mfma(ops[p][c], b[s][c], acc[p][s])
            else:
                for p in range(2):
                    row = decode(kb, p)
                    for s in range(S):
                        for c in range(2):
                            acc[p][s] = _mfma(row[c], b[s][c], acc[p][s])
            if kb % 2:
                stages[kb - 1] = stages[kb] = None
            if (kb + 1) % ACT_STEPS == 0 and kb + 1 < KB:
                # The next group goes into the slots of the previous one, read before the last barrier.
                write_a(kb + 1, acts.pop(kb + 1))
            if kb + 1 < KB and (kb + 1) % SYNC == 0:
                _lds_barrier()
            if AHEAD:
                for _ in range(4 * S):
                    rocdl.sched_group_barrier(0x008, 1, 0)
                    rocdl.sched_group_barrier(0x002, 3, 0)
            rocdl.sched_barrier(0)

        # Key p's MFMA row 4q + v (lane 16q + t) is channel 4q + v of the gate (p 0) / up block.
        gates = [[acc[0][s][v] for v in range(4)] for s in range(S)]
        ups = [[acc[1][s][v] for v in range(4)] for s in range(S)]
        chan_off = (lane >> 4) * 4
        ws_base = _address(p_w_scale)
        if not shared:
            ws_base = ws_base + fx.Int64(expert) * (N * 4)
        ws_rsrc = _rsrc(ws_base, N * 4)
        xs_rsrc = _rsrc(_address(p_x_scale), M * 4)
        x_scale = [_f32(_load(xs_rsrc, t * 4, 0, 1)[0]) for t in block.token]
        channel = rb * 16 + chan_off
        gate_scale = [_f32(v) for v in _load(ws_rsrc, channel * 4, 0, 4)]
        up_scale = [_f32(v) for v in _load(ws_rsrc, (channel + I) * 4, 0, 4)]
        values = []
        for s in range(S):
            row = []
            for v in range(4):
                g = gates[s][v] * gate_scale[v] * x_scale[s]
                u = ups[s][v] * up_scale[v] * x_scale[s]
                g, u = act_clamp(g, u, LIMIT)
                row.append(fx.Float32(act_fn(g, u)))
            values.append(row)
        if AR:
            q_rows_ar(S, values, block, channel, lane, wave, group, M, act_lds, qargs, qs)
        elif PAIRED:
            q_rows_pair(S, values, block, channel, lane, wave, group, M, act_lds, qargs, qs)
        else:
            q_rows_group(S, values, block, channel, lane, wave, group, M, act_lds, qargs)

    AGP = fx.Pointer if AG else fx.Constexpr
    AGI = fx.Int32 if AG else fx.Constexpr
    DPP, DPI = (fx.Constexpr, fx.Constexpr) if AR else (fx.Pointer, fx.Int32)  # ag_rs: the send's, compact starts
    ARP, ARI = (fx.Pointer, fx.Int32) if AR else (fx.Constexpr, fx.Constexpr)

    @flyc.kernel(known_block_size=[64 * W, 1, 1], name=kernel_name(BM, HEAD, MODE))
    def a8w4_w2h_gateup(
        p_x: fx.Pointer,
        p_w: fx.Pointer,
        p_d: fx.Pointer,
        p_out: fx.Pointer,
        p_sorted_ids: fx.Pointer,
        p_sorted_experts: fx.Pointer,
        p_num_valid: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_x_scale: fx.Pointer,
        p_unused: fx.Pointer,  # unread: keeps the kernel argument layout of stream.compile_a8w4_gateup_stream
        M: fx.Int32,
        rows: fx.Int32,
        p_sw: fx.Pointer,
        p_ss: fx.Pointer,
        p_tab: AGP = None,
        p_epoch: AGP = None,
        p_err: AGP = None,
        m: AGI = None,
        rank: AGI = None,
        limit: AGI = None,
        p_qs: fx.Pointer = None,
        p_qsync: fx.Pointer = None,
        p_qerr: fx.Pointer = None,
        qlimit: fx.Int32 = None,
        p_qcs: DPP = None,
        p_desc: DPP = None,
        p_stab: DPP = None,
        p_sepoch: DPP = None,
        srank: DPI = None,
        srows: DPI = None,
        p_ptab: ARP = None,
        p_ppar: ARP = None,
        qpar: ARI = None,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        group = fx.Int32(gpu.block_id("x"))
        blk = fx.Int32(gpu.block_id("y"))
        if const_expr(PROWS):
            pusher = group + blk * G
            _when(
                (blk < PROWS) & (pusher == NP),
                lambda: xfer.send_stream(spec, BM, W, G, p_desc, p_num_valid, p_qs, p_stab, p_sepoch, p_qerr, srank,
                                         srows, qlimit, p_qcs),
            )
        ag = None
        if const_expr(AG):
            tab = _rsrc(_address(p_tab), 2 * AG * 8)
            want = fx.Int32(_s_load(p_epoch, 0)) & _EPOCH_BITS
            _when(
                (blk < PROWS) & (pusher < NP),
                lambda: ag_push(pusher, lane, wave, tid, m, rank, tab, want),
            )
            failed = fx.Int32(_load(_rsrc(_address(p_err), 4), 0, 0, 1, aux=SYS)[0])
            ag = (
                _rsrc(_entry(tab, AG, 1, rank), FLAG_BYTES),
                want,
                (failed != fx.Int32(0)).select(fx.Int32(0), limit),
                p_err,
                rank,
            )
        if const_expr(PROWS):
            blk = blk - PROWS
        if const_expr(RXCD):
            group, blk = _xcd_routed(group, blk, M, BM, G, RXCD, XCDS, True)
        group, blk = _xcd_shared(group, blk, M, BM, G, XCDS)
        lut_bytes = _LUT_LDS if LUT_LDS else 0
        lds = _lds_base(lut_bytes + ACT_LDS)
        if const_expr(LUT_LDS):
            _lut_table(lds, lane)
        act_lds = lds + lut_bytes
        live, block = _block_head(blk, BM, M, lane, p_sorted_ids, p_sorted_experts, p_num_valid, rows)
        if const_expr(PROWS):
            live = (fx.Int32(gpu.block_id("y")) < PROWS).select(fx.Int32(0), live)
        ptrs = (p_x, p_w, p_d, p_out, p_w_scale, p_x_scale)
        qargs = (p_out, p_qs, p_qsync, p_qerr, qlimit, rows // BM, blk, p_qcs)
        if const_expr(AR):
            qargs = (*qargs[:7], p_ptab, p_ppar, qpar)
        ptrs_s = (p_x, p_sw, p_sw, p_out, p_ss, p_x_scale)
        routed = block.expert != E
        for subs in range_constexpr(1, BM // 16 + 1):
            if (live == subs) & routed:
                body(subs, lds, act_lds, _first(block, subs), lane, wave, group, M, ptrs, ag=ag, qargs=qargs)
            if (live == subs) & (block.expert == E):
                body(subs, lds, act_lds, _first(block, subs), lane, wave, group, M, ptrs_s, True, ag=ag, qargs=qargs)

    def grid(a):
        blocks = sorted_blocks(a["M"], a["task_num"], TOPK, E)
        if RXCD:
            blocks = _routed_rows(blocks, a["M"], BM, RXCD, XCDS, True)
        return (G, blocks + PROWS if PROWS else blocks, 1)

    return launcher(
        a8w4_w2h_gateup,
        grid,
        (64 * W, 1, 1),
        extra=("task_num",),
        derived={"p_unused": lambda a: a["p_x_scale"], "rows": lambda a: a["task_num"] * BM},
        attrs={"rocdl.waves_per_eu": EU_WAVES[BM]},
    )
