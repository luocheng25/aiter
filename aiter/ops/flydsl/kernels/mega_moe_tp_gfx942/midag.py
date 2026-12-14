# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The mid all-gather of the H-split Down (kernels.md 3.5 E): every rank's mid quarter, by sorted row (the sorted
blocks are the same on every rank), to the other ranks by SDMA while the Gate/Up quantizes it (gateup_lm, the stream
Gate/Up's QLAND: each block's stores counted in its chunk of CHB sorted blocks). ag_send (before the Gate/Up) has one SDMA queue per peer POLL each
chunk's count, COPY its rows into the peer's landing slot of this rank and FENCE the peer's chunk flag, then its done
flag; push sends the route sums to their home ranks on the same queues, ag_wait waits for the peers' push flags.
x_send ahead of them sends this rank's quantized x rows into the peers' entry inboxes (x_wait: until they landed;
x_order: in the order of their least routed expert, with the tables gateup_lm takes them by).
Landing: Workspace.add_midag (land [WORLD, rows, ROWB] bytes, this rank's slot its own rows); x_send / x_wait alone:
Workspace.add_xag (the queues and flags, no landing)."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu, rocdl

from ..communication_ops_utils import atomic_or_global_at
from . import sdma
from .common import (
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
    _rsrc,
    _spin,
    _store_if,
    _uniform,
    _when,
    _when_int,
    launcher,
)
from .stream import _lds_base, _lds_inc, _lds_put, _lds_word

ROWS = 64  # rows of a sorted block
CH_MAX = 1024  # chunk counters / flags per source rank
DONE = 4 * CH_MAX  # flags: [src * CH_MAX + c] chunk c of rank src landed, DONE + src: all of src's
PUSHED = DONE + 4  # PUSHED + 4 g + src: rank src's route sums of column group g of this rank's tokens landed
PUSH_GROUPS = 8  # column groups with a flag each (compile_push GROUP)
XAG = PUSHED + 4 * PUSH_GROUPS  # XAG + src: x_tag(epoch, rows of rank src's x landed here so far), compile_x_send
FLAG_WORDS = XAG + 4
PER = 3  # ring slots per chunk: POLL, COPY, FENCE
SEND_NAME = "a8w4_midag_send"
WAIT_NAME = "a8w4_midag_wait"
PUSH_NAME = "a8w4_hsplit_push"
XSEND_NAME = "a8w4_xag_send"
XWAIT_NAME = "a8w4_xag_wait"
XORDER_NAME = "a8w4_xag_order"
XO_WAVES, XO_KEYS = 16, 512  # compile_x_order: waves, counters (least expert 0 .. E)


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
    """An XAG flag value: rows (< 2**20) of an epoch's x landed; read as the wrapping difference to x_tag(epoch, 0)."""
    return (epoch << 20) + rows


def _idle_wait(ring, wptr, p_err, first, limit):
    # The queue idle (the previous call's packets done), at most limit (then ERR_ENTRY): 1 when it gave up.
    failed = fx.Int32(_load(_rsrc(_address(p_err), 4), 0, 0, 1, aux=SYS)[0]) != 0
    late = _spin(lambda: ring.done() != fx.Int32(wptr), failed.select(fx.Int32(0), limit))
    _when(late & first, lambda: atomic_or_global_at(_address(p_err), ERR_ENTRY))
    return late.select(fx.Int32(1), fx.Int32(0))


@functools.cache
def compile_x_send(*, WORLD, H, CROWS, BUMP=0):
    """Launcher (desc, src, qtab, tab, epoch, err, rank, m, limit, stream), one workgroup of 256 threads, once this
    rank's m rows of x are quantized in src (FP8 [m, H], SDMA-readable: uncached; this rank's slot of the entry inbox,
    or the rows in compile_x_order's order): wave k of queue k of desc (to rank + 1 + k, idle, else waits up to limit)
    submits per chunk c of CROWS rows COPY them -> this rank's slot of the peer's inbox (qtab int64 [2, WORLD] as
    int32: row 0 every rank's inbox, xq [WORLD m, H] first), FENCE the peer's flags[XAG + rank] = x_tag(e, its rows so
    far) (e = epoch[0] + 1: this call's, ag_send's later; tab: ag_send's, only its row 1 read: every rank's flags); then
    the ring's done. compile_ag_send(IDLE=False) appends after these packets. BUMP 1 (no ag_send in the call): epoch[0]
    = e here."""
    assert WORLD == 4 and 0 < CROWS * H <= sdma.CHUNK, (WORLD, CROWS, H)
    PEERS = WORLD - 1

    def body(p_desc, p_src, p_qtab, p_tab, p_epoch, p_err, rank, m, limit):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        first = lane == 0
        want = (_epoch(p_epoch) + 1) & _EPOCH_BITS
        n_chunks = (m + (CROWS - 1)) // CROWS
        qtab = _rsrc(_address(p_qtab), 2 * WORLD * 8)
        tab = _rsrc(_address(p_tab), 2 * WORLD * 8)
        sending = wave < PEERS
        k = sending.select(wave, fx.Int32(0))
        ring = sdma.Ring(_address(p_desc), k, lane, PEERS)
        wptr = ring.wptr()

        def submit():
            peer = (rank + 1 + k) & (WORLD - 1)
            src = _address(p_src)
            dst = _entry(qtab, WORLD, 0, peer) + fx.Int64(rank) * fx.Int64(m) * H
            flag = _entry(tab, WORLD, 1, peer) + fx.Int64(XAG * 4) + fx.Int64(rank * 4)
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
            tail = sdma.fence(ring.done_address, fx.Int32(new)) + sdma.nops(4)
            ring.store(offset + 2 * n_chunks * sdma.SLOT, tail, first)
            ring.store(offset + used, sdma.nops(8), first & (nbytes != used))
            ring.commit(new)

        busy = _when_int(sending, lambda: _idle_wait(ring, wptr, p_err, first, limit))
        _when(sending & (busy == 0), submit)
        if BUMP:
            _store_if(_rsrc(_address(p_epoch), 4), [fx.Uint32(want)], tid == 0, 0, SYS)

    @flyc.kernel(name=XSEND_NAME, known_block_size=[256, 1, 1])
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

    return launcher(kernel, lambda a: (1, 1, 1), (256, 1, 1))


@functools.cache
def compile_x_wait(*, WORLD):
    """Launcher (flags, epoch, err, rank, m, limit, stream), one wave after this call's ag_send (or BUMP x_send): until
    every other rank's m rows of x landed here (flags[XAG + src] >= x_tag(epoch[0], m)), at most limit (then ERR_ENTRY
    in err)."""

    @flyc.kernel(name=XWAIT_NAME, known_block_size=[64, 1, 1])
    def kernel(p_flags: fx.Pointer, p_epoch: fx.Pointer, p_err: fx.Pointer, rank: fx.Int32, m: fx.Int32,
               limit: fx.Int32):
        lane = fx.Int32(gpu.thread_id("x")) & 63
        base = x_tag(_epoch(p_epoch), 0)
        flags = _rsrc(_address(p_flags), FLAG_WORDS * 4)
        peer = (lane < WORLD) & (lane != rank)

        def pending():
            seen = fx.Int32(_load_if(flags, peer, (XAG + lane) * 4, 1, aux=SYS)[0])
            return _ballot_any(peer & ((seen - base) < m))

        late = _spin(pending, limit)
        _when(late & (lane == 0), lambda: atomic_or_global_at(_address(p_err), ERR_ENTRY))

    return launcher(kernel, lambda a: (1, 1, 1), (64, 1, 1))


@functools.cache
def compile_x_order(*, WORLD, TOPK, COLS, E, U=4):
    """Launcher (ids, perm, tab, rank, m, stream), one workgroup of 1024 threads before compile_x_send (the H-split's):
    this rank's m tokens (ids int32 [m, COLS], the first TOPK routed, -1 masked) by their least routed expert (E: none;
    in any order within one) -> perm int64 [m] (row j of the order: token perm[j]); into every rank's tables (tab int64
    [2, WORLD] as int32: every rank's xrow int32 [WORLD m], xneed int32 [WORLD, E]), written through: xrow[rank m + t]
    = rank m + (t's row in the order) on the others, rank m + t here; xneed[rank][e] = this rank's tokens of least
    expert <= e on the others. The entry's quant_ag (after it) publishes them with its flags. U tokens a thread a
    round."""
    assert E < XO_KEYS - 1 and TOPK < COLS, (E, TOPK, COLS)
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


@functools.cache
def compile_ag_send(*, WORLD, ROWB, CHB, NB, IV=4, IDLE=True, BM=ROWS, CS=False):
    """Launcher (desc, num_valid, cnt, tab, epoch, err, rank, rows, limit, stream), one workgroup of 256 threads before
    the Gate/Up (it adds NB to a chunk's counter per sorted block): epoch[0] += 1 (e); the chunk counters cnt int32
    [chunks] zeroed (BM 64: cnt[CH_MAX + b] per block too, read by nothing); wave k of queue k of desc (sdma.SdmaQueues to rank + 1 +
    k, idle, else waits up to limit) submits per chunk c of CHB sorted blocks (blocks: ceil(num_valid / 64)): POLL
    cnt[c] == NB x its blocks (every IV x 16 engine clocks), COPY its rows (ROWB bytes each) of this rank's slot -> the
    peer's slot of this rank, FENCE the peer's flags[rank * CH_MAX + c] = e; then the peer's flags[DONE + rank] = e and
    the ring's done. tab int64 [2, WORLD] (as int32): every rank's land and flags; rows: the slots' row capacity. BM:
    rows of a sorted block (the stream tier's H-split: 32 or 64). CS (the stream tier's H-split): one more launch
    argument cs after limit (stream.compile_stream_prep CSTART's): chunk c copies the compact rows cs[c CHB] ..
    cs[min((c + 1) CHB, blocks)] - 1 (the blocks' valid rows) instead of the blocks' rows."""
    assert WORLD == 4, WORLD
    PEERS = WORLD - 1
    CH_BYTES = CHB * BM * ROWB
    assert 0 < CH_BYTES <= sdma.CHUNK, CH_BYTES

    def body(p_desc, p_nv, p_cnt, p_tab, p_epoch, p_err, rank, rows, limit, p_cs=None):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        first = lane == 0
        want = (_epoch(p_epoch) + 1) & _EPOCH_BITS
        nv = _uniform(fx.Int32(_load(_rsrc(_address(p_nv), 4), 0, 0, 1)[0]))
        blocks = (nv + (BM - 1)) // BM
        n_chunks = (blocks + (CHB - 1)) // CHB
        tab = _rsrc(_address(p_tab), 2 * WORLD * 8)
        sending = wave < PEERS
        k = sending.select(wave, fx.Int32(0))
        ring = sdma.Ring(_address(p_desc), k, lane, PEERS)
        wptr = ring.wptr()

        # Each sending wave: its queue idle (the previous call's packets done) before the counters are reset (IDLE
        # False: compile_x_send checked that in this call, its packets go first).
        busy = fx.Int32(0)
        if IDLE:
            busy = _when_int(sending, lambda: _idle_wait(ring, wptr, p_err, first, limit))
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        cnt = _rsrc(_address(p_cnt), (CH_MAX + blocks) * 4)
        _loop(tid, n_chunks, 256, lambda c: _store_if(cnt, [fx.Uint32(0)], c >= 0, c * 4, SYS))
        if BM == ROWS:  # per-block counters: no reader left (kept: a8w4_midag_send's ISA)
            _loop(tid, blocks, 256, lambda b: _store_if(cnt, [fx.Uint32(0)], b >= 0, (CH_MAX + b) * 4, SYS))
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()

        def submit():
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
                nb = blocks - c * CHB
                nb = (nb < CHB).select(nb, fx.Int32(CHB))
                at = offset + c * (PER * sdma.SLOT)
                ring.store(at, _poll(cnt_at + fx.Int64(c * 4), nb * NB, IV) + sdma.nops(2))
                off = fx.Int64(c) * CH_BYTES
                nbytes = nb * (BM * ROWB)
                if CS:
                    cs = _rsrc(_address(p_cs), (blocks + 1) * 4)
                    r0 = fx.Int32(_load(cs, c * (CHB * 4), 0, 1)[0])
                    r1 = fx.Int32(_load(cs, (c * CHB + nb) * 4, 0, 1)[0])
                    off, nbytes = fx.Int64(r0) * ROWB, (r1 - r0) * ROWB
                copy = sdma.copy_linear(src + off, dst + off, nbytes)
                ring.store(at + sdma.SLOT, copy + sdma.nops(1))
                flag = sdma.fence(flags + fx.Int64((rank * CH_MAX + c) * 4), want) + sdma.nops(4)
                ring.store(at + 2 * sdma.SLOT, flag)

            _loop(lane, n_chunks, 64, chunk)
            tail = sdma.fence(flags + fx.Int64((DONE + rank) * 4), want) + sdma.nops(4)
            tail += sdma.fence(ring.done_address, fx.Int32(new)) + sdma.nops(4)
            ring.store(offset + total * sdma.SLOT, tail, first)
            ring.store(offset + used, sdma.nops(8), first & (nbytes != used))
            ring.commit(new)

        _when(sending & (busy == 0), submit)
        _store_if(_rsrc(_address(p_epoch), 4), [fx.Uint32(want)], tid == 0, 0, SYS)

    CS_PTR = fx.Pointer if CS else fx.Constexpr

    @flyc.kernel(name=SEND_NAME + (f"_bm{BM}_cs" if CS else ""), known_block_size=[256, 1, 1])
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
        p_cs: CS_PTR = None,
    ):
        body(p_desc, p_nv, p_cnt, p_tab, p_epoch, p_err, rank, rows, limit, p_cs)

    return launcher(kernel, lambda a: (1, 1, 1), (256, 1, 1))


@functools.cache
def compile_ag_wait(*, WORLD, AT=DONE):
    """Launcher (flags, epoch, err, rank, limit, stream), one wave: until every other rank's done flag
    flags[AT + src] (AT: DONE, PUSHED) is this call's epoch (ag_send's), at most limit (then ERR_ENTRY in err)."""

    name = WAIT_NAME + ("" if AT == DONE else "_push") + (f"_g{(AT - PUSHED) // 4}" if AT >= PUSHED + 4 else "")

    @flyc.kernel(name=name, known_block_size=[64, 1, 1])
    def kernel(
        p_flags: fx.Pointer,
        p_epoch: fx.Pointer,
        p_err: fx.Pointer,
        rank: fx.Int32,
        limit: fx.Int32,
    ):
        lane = fx.Int32(gpu.thread_id("x")) & 63
        want = _epoch(p_epoch)
        flags = _rsrc(_address(p_flags), FLAG_WORDS * 4)
        peer = (lane < WORLD) & (lane != rank)

        def pending():
            seen = fx.Int32(_load_if(flags, peer, (AT + lane) * 4, 1, aux=SYS)[0])
            return _ballot_any(peer & (((seen - want) & _EPOCH_BITS) > (_EPOCH_BITS >> 1)))

        late = _spin(pending, limit)
        _when(late & (lane == 0), lambda: atomic_or_global_at(_address(p_err), ERR_ENTRY))

    return launcher(kernel, lambda a: (1, 1, 1), (64, 1, 1))


@functools.cache
def compile_push(*, WORLD, BYTES, STRIDE, OFF=0, GROUP=0):
    """Launcher (desc, src, tab, epoch, rank, stream), one workgroup of 256 threads after the H-split's route sums
    (src: [WORLD, BYTES] bytes, block h the sums of rank h's tokens, written through): wave k appends to queue k of
    desc (to rank + 1 + k, after the all-gather's packets) COPY src block p -> rank p's landing block of this rank
    (STRIDE bytes apart; tab int64 [3, WORLD] as int32: row 1 every rank's landing, row 2 its flags), FENCE p's
    flags[PUSHED + 4 GROUP + rank] = epoch[0] (this call's, ag_send's), the ring's done. compile_ag_wait(AT=PUSHED +
    4 GROUP) waits for them. OFF: the blocks land OFF bytes into rank's block (the H-split's column group GROUP)."""
    assert 0 <= GROUP < PUSH_GROUPS and WORLD <= 4, (GROUP, WORLD)
    PEERS = WORLD - 1
    NCP = -(-BYTES // sdma.CHUNK)  # COPY packets of a block

    def body(p_desc, p_src, p_tab, p_epoch, rank):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        first = lane == 0
        want = _epoch(p_epoch)
        tab = _rsrc(_address(p_tab), 3 * WORLD * 8)
        sending = wave < PEERS
        k = sending.select(wave, fx.Int32(0))
        ring = sdma.Ring(_address(p_desc), k, lane, PEERS)
        wptr = ring.wptr()

        def submit():
            peer = (rank + 1 + k) & (WORLD - 1)
            src = _address(p_src) + fx.Int64(peer) * BYTES
            dst = _entry(tab, WORLD, 1, peer) + fx.Int64(rank) * STRIDE + OFF
            flags = _entry(tab, WORLD, 2, peer)
            used = (NCP + 2) * sdma.SLOT
            nbytes = (used + 63) & ~63
            offset, pad, new = ring.place(wptr, fx.Int32(nbytes))
            ring.pad(wptr, pad)
            for i in range(NCP):
                n = min(sdma.CHUNK, BYTES - i * sdma.CHUNK)
                off = fx.Int64(i * sdma.CHUNK)
                ring.store(offset + i * sdma.SLOT, sdma.copy_linear(src + off, dst + off, fx.Int32(n)) + sdma.nops(1),
                           first)
            at = flags + fx.Int64((PUSHED + 4 * GROUP + rank) * 4)
            tail = sdma.fence(at, want) + sdma.nops(4)
            tail += sdma.fence(ring.done_address, fx.Int32(new)) + sdma.nops(4)
            ring.store(offset + NCP * sdma.SLOT, tail, first)
            if nbytes != used:
                ring.store(offset + used, sdma.nops(8), first)
            ring.commit(new)

        _when(sending, submit)

    @flyc.kernel(name=PUSH_NAME + (f"_g{GROUP}" if GROUP else ""), known_block_size=[256, 1, 1])
    def kernel(p_desc: fx.Pointer, p_src: fx.Pointer, p_tab: fx.Pointer, p_epoch: fx.Pointer, rank: fx.Int32):
        body(p_desc, p_src, p_tab, p_epoch, rank)

    return launcher(kernel, lambda a: (1, 1, 1), (256, 1, 1))
