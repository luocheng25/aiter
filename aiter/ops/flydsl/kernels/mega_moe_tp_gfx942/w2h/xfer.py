# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""SDMA transfers of the w2h family (kernels.md 3.5 D, E): x_send (this rank's x rows into every peer's entry
inbox, in the order of x_order: their least routed expert, with the tables gateup_lm takes them by), send (the mid
all-gather: each chunk of sorted blocks once the Gate/Up counted it; the stream tier's, send_stream, inside its
Gate/Up), push (route sums to their home ranks).
One workgroup of Spec.THREADS threads: wave k < W - 1 writes the packets of the SDMA queue to rank + 1 + k
(Workspace.add_xag); flags: flag_words."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu, rocdl

from ...communication_ops_utils import atomic_or_global_at
from .. import sdma
from ..common import _EPOCH_BITS, ERR_ENTRY, SYS, _address, _bpermute, _entry, _load, _load_if, _loop, _rsrc, _spin
from ..common import _store_if, _uniform, _when, _when_int, launcher
from ..stream import _lds_base, _lds_inc, _lds_put, _lds_word
from .spec import CHB, CHB_S, WORLDS

ROWS = 64  # rows of a sorted block
CH_MAX = 1024  # chunk counters / flags per source rank
PUSH_GROUPS = 8  # column groups with a flag each (compile_push GROUP)
XORDER_NAME = "a8w4_xag_order"
XO_WAVES, XO_KEYS = 16, 512  # compile_x_order: waves, counters (least expert 0 .. E)
E_MAX = XO_KEYS - 2  # experts compile_x_order takes


# A rank's flags (Workspace.add_xag's gflags, int32 [flag_words(WORLD)]) by source rank src: [src CH_MAX + c] chunk c of
# src's mid landed (ag_send), done_flag(WORLD) + src all of it; push_flag(WORLD, g) + src src's route sums of column
# group g of this rank's tokens (push); xag_flag(WORLD) + src x_tag(epoch, rows of src's x landed here so far) (x_send).
def done_flag(WORLD):
    return WORLD * CH_MAX


def push_flag(WORLD, g):
    return done_flag(WORLD) + WORLD * (1 + g)


def xag_flag(WORLD):
    return push_flag(WORLD, PUSH_GROUPS)


def flag_words(WORLD):
    return xag_flag(WORLD) + WORLD


def chunks_max(rows, chb):
    """Chunks of rows sorted rows (a multiple of ROWS) at chb blocks a chunk."""
    return -(-(rows // ROWS) // chb)


def _poll(addr, value, interval):
    # sdma.poll with another interval (POLL_REGMEM DW5: interval [15:0], retry count [27:16], 0xFFF: no limit).
    words = sdma.poll(addr, value)
    return words[:5] + [interval | (0xFFF << 16)]


def _epoch(p_epoch):
    return fx.Int32(_uniform(_load(_rsrc(_address(p_epoch), 4), 0, 0, 1, aux=SYS)[0]))


def x_tag(epoch, rows):
    """An xag_flag value: rows (< 2**20) of an epoch's x landed; read as the wrapping difference to x_tag(epoch, 0)."""
    return (epoch << 20) + rows


def _idle_wait(ring, wptr, p_err, first, limit):
    # The queue idle (the previous call's packets done), at most limit (then ERR_ENTRY): 1 when it gave up.
    failed = fx.Int32(_load(_rsrc(_address(p_err), 4), 0, 0, 1, aux=SYS)[0]) != 0
    late = _spin(lambda: ring.done() != fx.Int32(wptr), failed.select(fx.Int32(0), limit))
    _when(late & first, lambda: atomic_or_global_at(_address(p_err), ERR_ENTRY))
    return late.select(fx.Int32(1), fx.Int32(0))


XSEND_NAME = "a8w4_w2h_xsend"
SEND_NAME = "a8w4_w2h_send"
PUSH_NAME = "a8w4_w2h_push"
PER = 3  # ring slots of a send chunk: POLL, COPY, FENCE
POLL_IV = 4  # a POLL every 4 x 16 engine clocks
# The stream send's chunks but its last: a POLL every 256 x 16 engine clocks (a queue's POLLs slow the Gate/Up's weight
# loads while it runs; the last chunk lands as the Gate/Up ends).
POLL_IV_EARLY = 256


def _queue(spec, desc):
    # (lane, wave, lane 0, whether this wave sends, its queue k, the ring, its write pointer)
    assert spec.W in WORLDS, spec.W
    tid = fx.Int32(gpu.thread_id("x"))
    lane = tid & 63
    wave = _uniform(tid >> 6)
    sending = wave < spec.W - 1
    k = sending.select(wave, fx.Int32(0))
    ring = sdma.Ring(_address(desc), k, lane, spec.W - 1)
    return tid, lane, lane == 0, sending, k, ring, ring.wptr()


@functools.cache
def compile_x_send(spec):
    """Launcher (desc, src, qtab, tab, epoch, err, rank, m, limit, stream), one workgroup, once this rank's m rows of x
    are quantized in src (FP8 [m, H], SDMA-readable; compile_x_order's order): queue k (to rank + 1 + k; idle,
    else waits up to limit, then ERR_ENTRY in err) gets per chunk c of spec.XROWS rows COPY them -> this rank's slot
    of the peer's entry inbox (qtab int64 [2, W] as int32, row 0: every rank's inbox, xq [W m, H] first), FENCE the
    peer's flags[xag_flag(W) + rank] = x_tag(e, its rows so far) (e = epoch[0] + 1: this call's, send's
    later; tab: send's, row 1 every rank's flags); then the ring's done. compile_send appends after these packets."""
    CROWS, H, WORLD = spec.XROWS, spec.H, spec.W
    assert 0 < CROWS * H <= sdma.CHUNK, (CROWS, H)

    def body(p_desc, p_src, p_qtab, p_tab, p_epoch, p_err, rank, m, limit):
        _, lane, first, sending, k, ring, wptr = _queue(spec, p_desc)
        want = (_epoch(p_epoch) + 1) & _EPOCH_BITS
        n_chunks = (m + (CROWS - 1)) // CROWS
        qtab = _rsrc(_address(p_qtab), 2 * WORLD * 8)
        tab = _rsrc(_address(p_tab), 2 * WORLD * 8)

        def submit():
            peer = (rank + 1 + k) & (WORLD - 1)
            src = _address(p_src)
            dst = _entry(qtab, WORLD, 0, peer) + fx.Int64(rank) * fx.Int64(m) * H
            flag = _entry(tab, WORLD, 1, peer) + fx.Int64(xag_flag(WORLD) * 4) + fx.Int64(rank * 4)
            used = (2 * n_chunks + 1) * sdma.SLOT
            nbytes = (used + 63) & ~63
            offset, pad, new = ring.place(wptr, nbytes)
            ring.pad(wptr, pad)

            def chunk(c):
                rows = m - c * CROWS
                rows = (rows < CROWS).select(rows, fx.Int32(CROWS))
                at = offset + c * (2 * sdma.SLOT)
                off = fx.Int64(c) * (CROWS * H)
                ring.store(at, sdma.copy_linear(src + off, dst + off, rows * H) + sdma.nops(1))
                ring.store(at + sdma.SLOT, sdma.fence(flag, x_tag(want, c * CROWS + rows)) + sdma.nops(4))

            _loop(lane, n_chunks, 64, chunk)
            ring.store(offset + 2 * n_chunks * sdma.SLOT, sdma.fence(ring.done_address, fx.Int32(new)) + sdma.nops(4),
                       first)
            ring.store(offset + used, sdma.nops(8), first & (nbytes != used))
            ring.commit(new)

        busy = _when_int(sending, lambda: _idle_wait(ring, wptr, p_err, first, limit))
        _when(sending & (busy == 0), submit)

    @flyc.kernel(name=XSEND_NAME, known_block_size=[spec.THREADS, 1, 1])
    def kernel(
        p_desc: fx.Pointer,
        p_src: fx.Pointer,
        p_qtab: fx.Pointer,
        p_tab: fx.Pointer,
        p_epoch: fx.Pointer,
        p_err: fx.Pointer,
        rank: fx.Int32,
        m: fx.Int32,
        limit: fx.Int32,
    ):
        body(p_desc, p_src, p_qtab, p_tab, p_epoch, p_err, rank, m, limit)

    return launcher(kernel, lambda a: (1, 1, 1), (spec.THREADS, 1, 1))


def _send_packets(spec, ring, wptr, lane, first, k, rank, rows, tab, want, blocks, n_chunks, p_cnt, BM=64, p_cs=None,
                  NB=None):
    # Queue k's packets of the mid all-gather (compile_send; send_stream: blocks of BM rows, compact rows by p_cs, NB
    # counts a block).
    WORLD, CS = spec.W, p_cs is not None
    (CB, ROWB), NB = ((CHB_S, spec.SROWB) if CS else (CHB, spec.ROWB)), NB or spec.NG
    CH_BYTES = CB * BM * ROWB
    assert BM in (16, 32, 64) and (CS or BM == 64) and 0 < CH_BYTES <= sdma.CHUNK, (BM, CS, CH_BYTES)
    peer = (rank + 1 + k) & (WORLD - 1)
    slot = fx.Int64(rank) * fx.Int64(rows) * ROWB
    src = _entry(tab, WORLD, 0, rank) + slot
    dst = _entry(tab, WORLD, 0, peer) + slot
    flags = _entry(tab, WORLD, 1, peer)
    total = n_chunks * PER
    used = (total + 2) * sdma.SLOT
    nbytes = (used + 63) & ~63
    offset, pad, new = ring.place(wptr, nbytes)
    ring.pad(wptr, pad)
    cnt_at = _address(p_cnt)

    def chunk(c):
        nb = blocks - c * CB
        nb = (nb < CB).select(nb, fx.Int32(CB))
        at = offset + c * (PER * sdma.SLOT)
        iv = (c == n_chunks - 1).select(fx.Int32(POLL_IV), fx.Int32(POLL_IV_EARLY)) if CS else POLL_IV
        ring.store(at, _poll(cnt_at + fx.Int64(c * 4), nb * NB, iv) + sdma.nops(2))
        off, size = fx.Int64(c) * CH_BYTES, nb * (BM * ROWB)
        if CS:
            cs = _rsrc(_address(p_cs), (blocks + 1) * 4)
            r0 = fx.Int32(_load(cs, c * (CB * 4), 0, 1)[0])
            r1 = fx.Int32(_load(cs, (c * CB + nb) * 4, 0, 1)[0])
            off, size = fx.Int64(r0) * ROWB, (r1 - r0) * ROWB
        ring.store(at + sdma.SLOT, sdma.copy_linear(src + off, dst + off, size) + sdma.nops(1))
        flag = flags + fx.Int64((rank * CH_MAX + c) * 4)
        ring.store(at + 2 * sdma.SLOT, sdma.fence(flag, want) + sdma.nops(4))

    _loop(lane, n_chunks, 64, chunk)
    tail = sdma.fence(flags + fx.Int64((done_flag(WORLD) + rank) * 4), want) + sdma.nops(4)
    tail += sdma.fence(ring.done_address, fx.Int32(new)) + sdma.nops(4)
    ring.store(offset + total * sdma.SLOT, tail, first)
    ring.store(offset + used, sdma.nops(8), first & (nbytes != used))
    ring.commit(new)


@functools.cache
def compile_send(spec):
    """Launcher (desc, num_valid, cnt, tab, epoch, err, rank, rows, limit, stream) of the prefill mid all-gather, one
    workgroup after compile_x_send's packets and before the Gate/Up (which adds spec.NG to a chunk's counter per sorted
    block it completes): epoch[0] += 1 (e); the chunk counters cnt int32 [chunks] zeroed; queue k (to rank + 1 + k)
    gets per chunk c of CHB (spec.py) sorted blocks of 64 rows (ceil(num_valid / 64) blocks): POLL cnt[c] == NG x its
    blocks, COPY their rows (spec.ROWB bytes each) of this rank's slot -> the peer's slot of this rank, FENCE the
    peer's flags[rank * CH_MAX + c] = e; then the peer's flags[done_flag(W) + rank] = e and the ring's
    done. tab int64 [2, W] as int32: every rank's landing [W slots of rows x ROWB] and flags. err, limit: not read."""
    WORLD = spec.W

    def body(p_desc, p_nv, p_cnt, p_tab, p_epoch, rank, rows):
        tid, lane, first, sending, k, ring, wptr = _queue(spec, p_desc)
        want = (_epoch(p_epoch) + 1) & _EPOCH_BITS
        nv = _uniform(fx.Int32(_load(_rsrc(_address(p_nv), 4), 0, 0, 1)[0]))
        blocks = (nv + 63) // 64
        n_chunks = (blocks + (CHB - 1)) // CHB
        tab = _rsrc(_address(p_tab), 2 * WORLD * 8)
        # The counters zeroed before the Gate/Up (the previous call's POLLs: done, compile_x_send waited for that).
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        cnt = _rsrc(_address(p_cnt), n_chunks * 4)
        _loop(tid, n_chunks, spec.THREADS, lambda c: _store_if(cnt, [fx.Uint32(0)], c >= 0, c * 4, SYS))
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        _when(sending, lambda: _send_packets(spec, ring, wptr, lane, first, k, rank, rows, tab, want, blocks, n_chunks,
                                             p_cnt))
        _store_if(_rsrc(_address(p_epoch), 4), [fx.Uint32(want)], tid == 0, 0, SYS)

    @flyc.kernel(name=SEND_NAME, known_block_size=[spec.THREADS, 1, 1])
    def kernel(
        p_desc: fx.Pointer,
        p_nv: fx.Pointer,
        p_cnt: fx.Pointer,
        p_tab: fx.Pointer,
        p_epoch: fx.Pointer,
        p_err: fx.Pointer,
        rank: fx.Int32,
        rows: fx.Int32,
        limit: fx.Int32,
    ):
        body(p_desc, p_nv, p_cnt, p_tab, p_epoch, rank, rows)

    return launcher(kernel, lambda a: (1, 1, 1), (spec.THREADS, 1, 1))


def send_stream(spec, BM, waves, per_block, p_desc, p_nv, p_cnt, p_tab, p_epoch, p_err, rank, rows, limit, p_cs):
    """The stream tier's mid all-gather inside a kernel (gateup_s's send workgroup of `waves` waves, after
    entry.compile_entry_sort, which zeroed the chunk counters cnt): epoch[0] += 1 (e); wave w writes the packets of
    queues w, w + waves, .. < W - 1 (to rank + 1 + k; each idle first: the previous call's packets done, else it waits
    up to limit, then ERR_ENTRY in err): per chunk c of CHB_S sorted blocks of BM rows (ceil(num_valid / BM) blocks)
    POLL cnt[c] == per_block (the Gate/Up's workgroups a block) x its blocks (every POLL_IV_EARLY but the last
    chunk's), COPY its compact rows cs[c CHB_S] .. cs[min((c + 1) CHB_S, blocks)] - 1 (spec.SROWB bytes each) of this
    rank's slot -> the peer's slot of this rank, FENCE the peer's flags[rank * CH_MAX + c] = e; then the peer's
    flags[done_flag(W) + rank] = e and the ring's done. tab int64 [2, W] as int32: every rank's landing [W slots
    of rows x SROWB] and flags."""
    WORLD = spec.W
    tid = fx.Int32(gpu.thread_id("x"))
    lane = tid & 63
    wave = _uniform(tid >> 6)
    first = lane == 0
    want = (_epoch(p_epoch) + 1) & _EPOCH_BITS
    nv = _uniform(fx.Int32(_load(_rsrc(_address(p_nv), 4), 0, 0, 1)[0]))
    blocks = (nv + (BM - 1)) // BM
    n_chunks = (blocks + (CHB_S - 1)) // CHB_S
    tab = _rsrc(_address(p_tab), 2 * WORLD * 8)
    for j in range(-(-(WORLD - 1) // waves)):
        sending = wave + j * waves < WORLD - 1
        k = sending.select(wave + j * waves, fx.Int32(0))
        ring = sdma.Ring(_address(p_desc), k, lane, WORLD - 1)
        wptr = ring.wptr()
        busy = _when_int(sending, lambda ring=ring, wptr=wptr: _idle_wait(ring, wptr, p_err, first, limit))
        _when(
            sending & (busy == 0),
            lambda k=k, ring=ring, wptr=wptr: _send_packets(
                spec, ring, wptr, lane, first, k, rank, rows, tab, want, blocks, n_chunks, p_cnt, BM, p_cs, per_block
            ),
        )
    gpu.barrier()  # every wave read the epoch before it moves on
    _store_if(_rsrc(_address(p_epoch), 4), [fx.Uint32(want)], tid == 0, 0, SYS)


@functools.cache
def compile_push(spec, *, GROUP=0):
    """Launcher (desc, src, tab, epoch, rank, nbytes, stride, off, stream), one workgroup after the route sums of column
    group GROUP (src: [W, nbytes] bytes, block p the sums of rank p's tokens, written through): queue k (after the
    all-gather's packets) gets COPY src block p -> off bytes into rank p's landing block of this rank (stride bytes
    apart; tab int64 [3, W] as int32: row 1 every rank's landing, row 2 its flags), in pieces of at most sdma.CHUNK,
    FENCE p's flags[push_flag(W, GROUP) + rank] = epoch[0] (this call's, send's), the ring's done
    (hsplit.compile_y waits for them)."""
    assert 0 <= GROUP < PUSH_GROUPS, GROUP
    WORLD = spec.W

    def body(p_desc, p_src, p_tab, p_epoch, rank, nbytes, stride, off):
        _, lane, first, sending, k, ring, wptr = _queue(spec, p_desc)
        want = _epoch(p_epoch)
        tab = _rsrc(_address(p_tab), 3 * WORLD * 8)

        def submit():
            peer = (rank + 1 + k) & (WORLD - 1)
            src = _address(p_src) + fx.Int64(peer) * fx.Int64(nbytes)
            dst = _entry(tab, WORLD, 1, peer) + fx.Int64(rank) * fx.Int64(stride) + fx.Int64(off)
            flags = _entry(tab, WORLD, 2, peer)
            ncp = (nbytes + (sdma.CHUNK - 1)) >> sdma.CHUNK_SHIFT
            used = (ncp + 2) * sdma.SLOT
            size = (used + 63) & ~63
            offset, pad, new = ring.place(wptr, size)
            ring.pad(wptr, pad)

            def piece(i):
                n = nbytes - i * sdma.CHUNK
                n = (n < sdma.CHUNK).select(n, fx.Int32(sdma.CHUNK))
                at = fx.Int64(i) * sdma.CHUNK
                ring.store(offset + i * sdma.SLOT, sdma.copy_linear(src + at, dst + at, n) + sdma.nops(1))

            _loop(lane, ncp, 64, piece)
            tail = sdma.fence(flags + fx.Int64((push_flag(WORLD, GROUP) + rank) * 4), want) + sdma.nops(4)
            tail += sdma.fence(ring.done_address, fx.Int32(new)) + sdma.nops(4)
            ring.store(offset + ncp * sdma.SLOT, tail, first)
            ring.store(offset + used, sdma.nops(8), first & (size != used))
            ring.commit(new)

        _when(sending, submit)

    @flyc.kernel(name=PUSH_NAME + (f"_g{GROUP}" if GROUP else ""), known_block_size=[spec.THREADS, 1, 1])
    def kernel(p_desc: fx.Pointer, p_src: fx.Pointer, p_tab: fx.Pointer, p_epoch: fx.Pointer, rank: fx.Int32,
               nbytes: fx.Int32, stride: fx.Int32, off: fx.Int32):
        body(p_desc, p_src, p_tab, p_epoch, rank, nbytes, stride, off)

    return launcher(kernel, lambda a: (1, 1, 1), (spec.THREADS, 1, 1))


@functools.cache
def compile_x_order(*, WORLD, TOPK, COLS, E, U=4):
    """Launcher (ids, perm, tab, rank, m, stream), one workgroup of 1024 threads before compile_x_send (the H-split's):
    this rank's m tokens (ids int32 [m, COLS], the first TOPK routed, -1 masked) by their least routed expert (E: none;
    in any order within one) -> perm int64 [m] (row j of the order: token perm[j]); into every rank's tables (tab int64
    [2, WORLD] as int32: every rank's xrow int32 [WORLD m], xneed int32 [WORLD, E]), written through: xrow[rank m + t]
    = rank m + (t's row in the order) on the others, rank m + t here; xneed[rank][e] = this rank's tokens of least
    expert <= e on the others. The entry's quant_ag (after it) publishes them with its flags. U tokens a thread a
    round."""
    assert E <= E_MAX and TOPK < COLS, (E, TOPK, COLS)
    NT = 64 * XO_WAVES

    def body(p_ids, p_perm, p_tab, rank, m):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        cnt_at = _lds_base(XO_KEYS * 4 + 128)  # tokens per least expert, then the next row of each
        wt_at = cnt_at + XO_KEYS * 4  # the key scan's wave totals
        dummy = wt_at + 64
        ids = _rsrc(_address(p_ids), m * (COLS * 4))
        perm = _rsrc(_address(p_perm), m * 8)
        tab = _rsrc(_address(p_tab), 2 * WORLD * 8)
        mine = tid < XO_KEYS
        _lds_put(mine.select(cnt_at + tid * 4, dummy), 0)
        gpu.barrier()

        def keys(i):
            # this thread's tokens of round i, whether each is < m, and its counter
            out = []
            for u in range(U):
                t = (i * U + u) * NT + tid
                ok = t < m
                k = fx.Int32(E)
                for j in range(TOPK):
                    v = fx.Int32(_load_if(ids, ok, (t * COLS + j) * 4, 1)[0])
                    k = ((v >= 0) & (v < k)).select(v, k)
                out.append((t, ok, ok.select(cnt_at + k * 4, dummy)))
            return out

        rounds = (m + (NT * U - 1)) // (NT * U)
        _loop(0, rounds, 1, lambda i: [_lds_inc(at) for _, _, at in keys(i)])
        gpu.barrier()
        # thread k (< XO_KEYS): key k's first row (exclusive scan of the counts); the counter becomes the next row
        tot = _lds_word(mine.select(cnt_at + tid * 4, dummy))
        incl = tot
        for d in (1, 2, 4, 8, 16, 32):
            other = _bpermute(((lane - d) & 63) * 4, incl)
            incl = incl + (lane >= d).select(other, fx.Int32(0))
        _lds_put((lane == 63).select(wt_at + wave * 4, dummy), incl)
        gpu.barrier()
        first = incl - tot
        for w in range(XO_KEYS // 64):
            first = first + (wave > w).select(_lds_word(wt_at + w * 4), fx.Int32(0))
        for p in range(WORLD):
            need = _rsrc(_entry(tab, WORLD, 1, fx.Int32(p)), WORLD * E * 4)
            _store_if(need, [first + tot], mine & (tid < E) & (rank != p), (rank * E + tid) * 4, SYS)
        _lds_put(mine.select(cnt_at + tid * 4, dummy), first)
        gpu.barrier()
        rows = [_rsrc(_entry(tab, WORLD, 0, fx.Int32(p)), WORLD * m * 4) for p in range(WORLD)]

        def place(i):
            for t, ok, at in keys(i):
                pos = _lds_inc(at)
                _store_if(perm, [fx.Uint32(t), fx.Uint32(0)], ok, pos * 8)
                for p in range(WORLD):
                    _store_if(rows[p], [rank * m + (rank == p).select(t, pos)], ok, (rank * m + t) * 4, SYS)

        _loop(0, rounds, 1, place)
        rocdl.s_waitcnt(vmcnt=0)

    @flyc.kernel(name=XORDER_NAME, known_block_size=[NT, 1, 1])
    def kernel(p_ids: fx.Pointer, p_perm: fx.Pointer, p_tab: fx.Pointer, rank: fx.Int32, m: fx.Int32):
        body(p_ids, p_perm, p_tab, rank, m)

    return launcher(kernel, lambda a: (1, 1, 1), (NT, 1, 1))
