# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The mid all-gather of the H-split Down (kernels.md 3.5 E): every rank's mid quarter, by sorted row (the sorted
blocks are the same on every rank), to the other ranks by SDMA while the Gate/Up quantizes it (QOUT: each block's
waves count it in its chunk of CHB sorted blocks). ag_send (before the Gate/Up) has one SDMA queue per peer POLL each
chunk's count, COPY its rows into the peer's landing slot of this rank and FENCE the peer's chunk flag, then its done
flag; push sends the route sums to their home ranks on the same queues, ag_wait waits for the peers' push flags.
Landing: Workspace.add_midag (land [WORLD, rows, ROWB] bytes, this rank's slot its own rows)."""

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

ROWS = 64  # rows of a sorted block
CH_MAX = 1024  # chunk counters / flags per source rank
DONE = 4 * CH_MAX  # flags: [src * CH_MAX + c] chunk c of rank src landed, DONE + src: all of src's
PUSHED = DONE + 4  # PUSHED + 4 g + src: rank src's route sums of column group g of this rank's tokens landed
PUSH_GROUPS = 8  # column groups with a flag each (compile_push GROUP)
FLAG_WORDS = PUSHED + 4 * PUSH_GROUPS
PER = 3  # ring slots per chunk: POLL, COPY, FENCE
SEND_NAME = "a8w4_midag_send"
WAIT_NAME = "a8w4_midag_wait"
PUSH_NAME = "a8w4_hsplit_push"


def chunks_max(rows, chb):
    """Chunks of rows sorted rows (a multiple of ROWS) at chb blocks a chunk."""
    return -(-(rows // ROWS) // chb)


def _poll(addr, value, interval):
    # sdma.poll with another interval (POLL_REGMEM DW5: interval [15:0], retry count [27:16], 0xFFF: no limit).
    words = sdma.poll(addr, value)
    return words[:5] + [interval | (0xFFF << 16)]


def _epoch(p_epoch):
    return fx.Int32(_uniform(_load(_rsrc(_address(p_epoch), 4), 0, 0, 1, aux=SYS)[0]))


@functools.cache
def compile_ag_send(*, WORLD, ROWB, CHB, NB, IV=4):
    """Launcher (desc, num_valid, cnt, tab, epoch, err, rank, rows, limit, stream), one workgroup of 256 threads before
    the Gate/Up (QOUT: NB counts per sorted block): epoch[0] += 1 (e); the chunk counters cnt int32 [chunks]
    and the Gate/Up's block counters cnt[CH_MAX + b] zeroed; wave k of queue k of desc (sdma.SdmaQueues to rank + 1 +
    k, idle, else waits up to limit) submits per chunk c of CHB sorted blocks (blocks: ceil(num_valid / 64)): POLL
    cnt[c] == NB x its blocks (every IV x 16 engine clocks), COPY its rows (ROWB bytes each) of this rank's slot -> the
    peer's slot of this rank, FENCE the peer's flags[rank * CH_MAX + c] = e; then the peer's flags[DONE + rank] = e and
    the ring's done. tab int64 [2, WORLD] (as int32): every rank's land and flags; rows: the slots' row capacity."""
    assert WORLD == 4, WORLD
    PEERS = WORLD - 1
    CH_BYTES = CHB * ROWS * ROWB
    assert 0 < CH_BYTES <= sdma.CHUNK, CH_BYTES

    def body(p_desc, p_nv, p_cnt, p_tab, p_epoch, p_err, rank, rows, limit):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        first = lane == 0
        want = (_epoch(p_epoch) + 1) & _EPOCH_BITS
        nv = _uniform(fx.Int32(_load(_rsrc(_address(p_nv), 4), 0, 0, 1)[0]))
        blocks = (nv + (ROWS - 1)) // ROWS
        n_chunks = (blocks + (CHB - 1)) // CHB
        err_rsrc = _rsrc(_address(p_err), 4)
        tab = _rsrc(_address(p_tab), 2 * WORLD * 8)
        sending = wave < PEERS
        k = sending.select(wave, fx.Int32(0))
        ring = sdma.Ring(_address(p_desc), k, lane, PEERS)
        wptr = ring.wptr()

        # Each sending wave: its queue idle (the previous call's packets done) before the counters are reset.
        def idle():
            failed = fx.Int32(_load(err_rsrc, 0, 0, 1, aux=SYS)[0]) != 0
            late = _spin(lambda: ring.done() != fx.Int32(wptr), failed.select(fx.Int32(0), limit))
            _when(late & first, lambda: atomic_or_global_at(_address(p_err), ERR_ENTRY))
            return late.select(fx.Int32(1), fx.Int32(0))

        busy = _when_int(sending, idle)
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        cnt = _rsrc(_address(p_cnt), (CH_MAX + blocks) * 4)
        _loop(tid, n_chunks, 256, lambda c: _store_if(cnt, [fx.Uint32(0)], c >= 0, c * 4, SYS))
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
                copy = sdma.copy_linear(src + off, dst + off, nb * (ROWS * ROWB))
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

    @flyc.kernel(name=SEND_NAME, known_block_size=[256, 1, 1])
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
        body(p_desc, p_nv, p_cnt, p_tab, p_epoch, p_err, rank, rows, limit)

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
