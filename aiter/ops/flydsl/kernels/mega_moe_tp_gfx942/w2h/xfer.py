# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""SDMA transfers of the w2h family (kernels.md 3.5 E, E2): x_send (this rank's x rows into every peer's entry
inbox), send (the mid all-gather: each chunk of sorted blocks once the Gate/Up counted it; the stream tier's,
send_stream, inside its Gate/Up), push (route sums to their home ranks).
One workgroup of Spec.THREADS threads: wave k < W - 1 writes the packets of the SDMA queue to rank + 1 + k
(Workspace.add_xag); flags: midag.flag_words."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu, rocdl

from .. import sdma
from ..common import _EPOCH_BITS, SYS, _address, _entry, _load, _loop, _rsrc, _store_if, _uniform, _when
from ..common import _when_int, launcher
from ..midag import CH_MAX, PUSH_GROUPS, _epoch, _idle_wait, _poll, done_flag, push_flag, x_tag, xag_flag
from .spec import CHB, CHB_S, WORLDS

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
    are quantized in src (FP8 [m, H], SDMA-readable; midag.compile_x_order's order): queue k (to rank + 1 + k; idle,
    else waits up to limit, then ERR_ENTRY in err) gets per chunk c of spec.XROWS rows COPY them -> this rank's slot
    of the peer's entry inbox (qtab int64 [2, W] as int32, row 0: every rank's inbox, xq [W m, H] first), FENCE the
    peer's flags[midag.xag_flag(W) + rank] = midag.x_tag(e, its rows so far) (e = epoch[0] + 1: this call's, send's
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
    peer's flags[rank * midag.CH_MAX + c] = e; then the peer's flags[midag.done_flag(W) + rank] = e and the ring's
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
    rank's slot -> the peer's slot of this rank, FENCE the peer's flags[rank * midag.CH_MAX + c] = e; then the peer's
    flags[midag.done_flag(W) + rank] = e and the ring's done. tab int64 [2, W] as int32: every rank's landing [W slots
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
    FENCE p's flags[midag.push_flag(W, GROUP) + rank] = epoch[0] (this call's, send's), the ring's done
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
