# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host side of MegaMoeTPGfx942, shared per communicator (kernels.md 2.4): Comm, the TP group's communicator, and
Workspace, the fused sums' symmetric buffers."""

import collections

import torch
import torch.distributed as dist

from . import cross_rank, decode, down_tp, hsplit, midag, sdma, stream

_AR_SENTINEL_I32 = stream.AR_SENTINEL - (1 << 32)  # as an int32 fill value

# decode.compile_decode_fused_h's state of one DEST (Workspace.add_dhsplit): its heap, mid landing and exit slots, their
# tables (every rank's address, int64 [world] as int32) and the Gate/Up and Down parity words.
DecodeH = collections.namedtuple("DecodeH", "heap land exit ltab xtab gpar dpar")
# The w2h family decode kernel's entry state of one (topk, inter) (Workspace.add_w2h_decode): its heap, entry flags,
# etab (every rank's quant_ag inbox and flags, int64 [2, world] as int32) and call counters ecnt / pcnt.
DecodeEntry = collections.namedtuple("DecodeEntry", "heap flags etab ecnt pcnt")
# The w2h family's ar stream state of one (topk, inter) (Workspace.add_w2h_ar): add_har's, its heap, landing, exit
# inbox, ptab, xtab and parities.
StreamAR = collections.namedtuple("StreamAR", "heap land box ptab xtab lpar upar")


class Comm:
    """A TP group's communicator (group, its gloo cpu_group)."""

    def __init__(self, group, cpu_group, device):
        if cpu_group is None:
            ranks = (
                dist.get_process_group_ranks(group)
                if group is not None
                else list(range(dist.get_world_size()))
            )
            cpu_group = self._own_cpu_group = dist.new_group(
                ranks=ranks, backend="gloo"
            )
        else:
            self._own_cpu_group = None
        self.group, self.cpu_group, self.device = group, cpu_group, device
        self.world = dist.get_world_size(group=group)

    def close(self):
        if self._own_cpu_group is not None:
            dist.barrier(group=self._own_cpu_group)  # collective: every rank is done with the group
            dist.destroy_process_group(self._own_cpu_group)
            self._own_cpu_group = None


_SHARED: dict = {}  # key -> [object, references]


def acquire(key, make):
    """The object shared under key with one more reference; make() creates it for the first one (collective)."""
    if key not in _SHARED:
        _SHARED[key] = [make(), 0]
    _SHARED[key][1] += 1
    return _SHARED[key][0]


def release(key):
    """Drops a reference of acquire; the last one closes the object (collective)."""
    entry = _SHARED.get(key)
    if entry is None:
        return
    entry[1] -= 1
    if entry[1] <= 0:
        del _SHARED[key]
        entry[0].close()


def _table(heap, *bufs):
    # Every rank's address of each buffer: int64 [len(bufs), world], viewed as int32.
    return torch.stack([heap.p2p_table(t) for t in bufs]).view(torch.int32)


class Workspace:
    """Symmetric (hipIpc, uncached) buffers of reduce_flag, Down_tp, the decode Down, moesum_lamport (batches of up to
    mid_m rows; add_tp: the TP-layout w2's tiers), the decode tier's whole-layer kernel (add_dhsplit,
    add_dhsplit_entry; the w2h family's: add_w2h_decode), the ar stream H-split (add_har; the w2h family's:
    add_w2h_ar), quant_ag (add_entry), the SDMA x all-gather (add_xag) and
    the H-splits' (add_gcnt, add_midag,
    add_hland, add_push, add_xorder: built by their first batch) for one communicator, H and m_max. Creation, the
    add_* methods, reset and close are collective over the communicator's gloo group; a buffer built on first use is
    never built inside CUDA graph capture (_heap raises)."""

    def __init__(self, comm, rank, world, H, m_max, *, mid_m):
        self.comm, self.rank, self.world = comm, rank, world
        self.H, self.m_max, self.mid_m = H, m_max, mid_m
        self.qheap = self.qinbox = self.qflags = self.qtab = self.qepoch = None
        self.gheap = self.gland = self.gflags = self.gcnt = self.gtab = self.gepoch = None
        self.glheap = self.grows = self.growb = self.gsdma = self.gcheap = None
        self.gpheap = self.gpush = self.gptab = None
        self.dh = {}  # DEST ("ar" / "dp") -> DecodeH (add_dhsplit)
        self.dentry = {}  # (topk, inter) -> DecodeEntry (add_w2h_decode)
        self.har = {}  # (topk, inter) -> StreamAR (add_w2h_ar)
        self.dheheap = self.dheflags = self.dhetab = self.dhecnt = self.dhpcnt = None
        self.arheap = self.arland = self.arbox = self.arptab = self.arxtab = self.arlpar = self.arupar = None
        self.heap = self.landing = self.inbox = self.flags = self.flags2 = self.tab = self.tab2 = None  # add_tp
        self.epoch = self.epoch2 = self.ctr = self.dinbox = self.dtab = self.parity = None
        self.minbox = self.mland = self.mtab = self.mparity = None

        # reduce_flag's tiles (a token each) and inbox rows per source rank; down_tp owners keep their own partials.
        self.slots = world * -(-m_max // world)
        local = -(-m_max // world)
        self.tpq = world * -(-local // min(down_tp.TILE_TOKENS))
        self.slots2 = down_tp.NSPLIT_MAX * self.tpq
        self.munits = max(1, mid_m * (H // 512))

    def add_tp(self):
        """Collective: the TP-layout w2's tiers' buffers (reduce_flag, Down_tp, the decode Down, moesum_lamport), once;
        a no-op when they exist. The w2h layers' tiers read none of them."""
        if self.heap is not None:
            return
        world, H, m_max = self.world, self.H, self.m_max
        rps = -(-m_max // world)
        rps2 = max(
            (-(-m_max // tt) + world - 1) // world * tt for tt in down_tp.TILE_TOKENS
        )
        i32, bf16, dev = torch.int32, torch.bfloat16, self.comm.device
        self.heap, bufs = self._heap(
            ((m_max, H), bf16, None),
            ((max((world - 1) * rps, world * rps2), H), bf16, None),
            ((self.slots * (world + 1),), i32, None),
            ((self.slots2 * (world + 1),), i32, None),
            ((decode.inbox_words(H, world),), i32, decode.SENTINEL),
            ((cross_rank.inbox_words(self.munits, world),), i32, cross_rank.SENTINEL),
            ((cross_rank.landing_words(self.munits),), i32, cross_rank.SENTINEL),
        )
        self.landing, self.inbox, self.flags, self.flags2 = bufs[:4]
        self.dinbox, self.minbox, self.mland = bufs[4:]
        self.tab = _table(self.heap, self.landing, self.inbox, self.flags)
        self.epoch = torch.zeros(self.slots, dtype=i32, device=dev)
        self.tab2 = _table(self.heap, self.landing, self.inbox, self.flags2)
        self.epoch2 = torch.zeros(self.slots2, dtype=i32, device=dev)
        self.ctr = torch.zeros(down_tp.NSPLIT_MAX, dtype=i32, device=dev)
        self.dtab = self.heap.p2p_table(self.dinbox).view(torch.int32)
        self.parity = torch.zeros(
            decode.epoch_index(H) + 1, dtype=i32, device=dev
        )
        self.mtab = _table(self.heap, self.minbox, self.mland)
        self.mparity = torch.zeros(self.munits, dtype=i32, device=dev)

    def _heap(self, *bufs, memory="uncached"):
        # Collective: a symmetric heap of (shape, dtype, fill or None) buffers, filled before the handles are
        # published (from then on a peer may write into them). Not while capturing: the fill, the synchronize and the
        # handles' exchange cannot be recorded -- every rank raises here, before any collective of it.
        from ...communication_ops_host_utils import IpcSymmetricHeap

        with torch.cuda.device(self.comm.device):
            capturing = torch.cuda.is_current_stream_capturing()
        if capturing:
            raise RuntimeError(
                "MegaMoeTPGfx942: this batch's first use of a workspace buffer (collective, synchronizing) is inside "
                "CUDA graph capture; run the batch size eagerly first (prepare(), or the warm-up before capture)"
            )
        heap = IpcSymmetricHeap(
            rank=self.rank,
            world_size=self.world,
            device=self.comm.device,
            group=self.comm.cpu_group,
            memory=memory,
        )
        made, error = [], None
        try:
            made = [heap.create_tensor(shape, dtype) for shape, dtype, _ in bufs]
            for t, (_, _, fill) in zip(made, bufs):
                if fill is not None:
                    t.fill_(fill)
            torch.cuda.synchronize(self.comm.device)
        except Exception as exc:  # noqa: BLE001
            error = exc
        heap.publish(error)
        return heap, made

    def add_entry(self):
        """Collective: quant_ag's buffers, once (the inbox within 32-bit offsets: the layer's constructor checks it);
        a no-op when they exist."""
        if self.qinbox is not None:
            return
        nbytes = cross_rank.ag_inbox_bytes(self.H, self.m_max)
        assert nbytes < 2**31, nbytes
        flag_words = (cross_rank.ag_entry_flag_words(self.world),)
        # flags zeroed before publishing: every flag's first wait is for epoch 1
        heap, (inbox, flags) = self._heap(
            ((nbytes,), torch.uint8, None), (flag_words, torch.int32, 0)
        )
        self.qtab = _table(heap, inbox, flags)
        self.qepoch = torch.zeros(
            cross_rank.AG_EPOCH_WORDS, dtype=torch.int32, device=self.comm.device
        )
        self.qheap, self.qinbox, self.qflags = heap, inbox, flags

    def add_dhsplit(self, topk, inter, dest):
        """Collective: decode.compile_decode_fused_h's state of DEST dest ("ar" / "dp"; "w2h": the w2h family's decode
        kernel's, w2h/decode.compile_decode, in the "dp" layout; ("w2h_ar", topk, inter): its ar mode's), once, on a
        heap of its own
        (uncached; peers write into both) -> dh[dest]: land int32 [decode.fused_h_landing_words] and exit int32
        [decode.fused_h_exit_words] (SENTINEL), ltab / xtab and the parity words gpar / dpar (0); the existing one for
        the same topk and inter. One per DEST: both kernels flip the parity words of the tokens they reach, but only
        "dp" writes (and resets) the routing words after the landing -- on one state an "ar" call between two "dp"
        ones would leave the second's routing words of its parity holding the first's, read before its own land; "w2h"
        apart from "dp" as its Down workgroups number their parity words otherwise."""
        words = decode.fused_h_landing_words(topk, inter, self.world)
        if dest in self.dh:
            assert self.dh[dest].land.numel() == words, (self.dh[dest].land.numel(), words)
            return self.dh[dest]
        xwords = decode.fused_h_exit_words(self.H, self.world)
        heap, (land, xslots) = self._heap(
            ((words,), torch.int32, decode.SENTINEL), ((xwords,), torch.int32, decode.SENTINEL)
        )
        dev = self.comm.device
        g, d = (torch.zeros(n, dtype=torch.int32, device=dev) for n in decode.fused_parity_words(topk, inter, self.H))
        tabs = (heap.p2p_table(t).view(torch.int32) for t in (land, xslots))
        self.dh[dest] = DecodeH(heap, land, xslots, *tabs, g, d)
        return self.dh[dest]

    def add_dhsplit_entry(self, topk, inter):
        """Collective (after add_entry and add_dhsplit): decode.compile_decode_fused_h AG's entry flags dheflags
        (decode.FUSED_FLAG_BYTES, 0) on a heap of its own, dhetab int64 [2, world] as int32 (every rank's quant_ag inbox,
        dheflags) and its call counters dhecnt / dhpcnt (decode.fused_entry_words: Gate/Up tasks, pushers; 0), once; a
        no-op when they exist."""
        if self.dheflags is not None:
            return
        heap, (flags,) = self._heap(((decode.FUSED_FLAG_BYTES // 4,), torch.int32, 0))
        self.dhetab = torch.stack([self.qtab.view(torch.int64)[0], heap.p2p_table(flags)]).view(torch.int32)
        dev = self.comm.device
        self.dhecnt, self.dhpcnt = (
            torch.zeros(n, dtype=torch.int32, device=dev) for n in decode.fused_entry_words(topk, inter, self.world)
        )
        self.dheheap, self.dheflags = heap, flags

    def add_w2h_decode(self, topk, inter):
        """Collective (after add_entry): the state of the w2h family's decode kernel (w2h/decode.compile_decode) of
        topk routing columns and inter, once per (topk, inter): add_dhsplit's of DEST ("w2h", topk, inter) (the "dp"
        layout) and, on a heap of its own, the entry flags and call counters as add_dhsplit_entry's -- not those: the
        decode kernels of the workspace's other layers (DeepSeek-V4.1-Flash's and its MTP layer's) number their Gate/Up
        tasks' counters by their own topk -> (DecodeH, DecodeEntry); the existing ones for the same topk and inter."""
        key = (topk, inter)
        dh = self.add_dhsplit(topk, inter, ("w2h", *key))
        if key not in self.dentry:
            heap, (flags,) = self._heap(((decode.FUSED_FLAG_BYTES // 4,), torch.int32, 0))
            etab = torch.stack([self.qtab.view(torch.int64)[0], heap.p2p_table(flags)]).view(torch.int32)
            dev, words = self.comm.device, decode.fused_entry_words(topk, inter, self.world)
            cnt = (torch.zeros(n, dtype=torch.int32, device=dev) for n in words)
            self.dentry[key] = DecodeEntry(heap, flags, etab, *cnt)
        return dh, self.dentry[key]

    def add_har(self, rows, rowb, units):
        """Collective: the ar stream H-split's state (stream.compile_a8w4_gateup_stream QPUSH, hsplit.compile_cat_lamport),
        once, on a heap of its own (uncached; peers write into both): arland uint8 [2 parities, world slots of rows x
        rowb bytes] (stream.AR_SENTINEL) and arbox int32 [hsplit.cat_inbox_words(units, world)] (all ones); arptab int64
        [stream.ar_ptab_words / 2] as int32 (each peer's address of this rank's slot, rank + 1 + k's at k), arxtab
        (every rank's arbox, int64 [world] as int32), arlpar int32 [2] (the landing's parity, its exit's arrivals) and
        arupar int32 [units] (the exit units' parities), zero; a no-op when they exist (for the same sizes)."""
        if self.arland is not None:
            assert self.arland.shape == (2, self.world, rows * rowb), (self.arland.shape, rows, rowb)
            assert self.arupar.numel() == units, (self.arupar.numel(), units)
            return
        heap, (land, box) = self._heap(
            ((2 * self.world * rows * rowb // 4,), torch.int32, _AR_SENTINEL_I32),
            ((hsplit.cat_inbox_words(units, self.world),), torch.int32, -1),
        )
        dev, slot = self.comm.device, rows * rowb
        bases = heap.p2p_table(land)
        ptab = torch.zeros(stream.ar_ptab_words(self.world) // 2, dtype=torch.int64, device=dev)
        for k in range(self.world - 1):
            ptab[k] = bases[(self.rank + 1 + k) % self.world] + self.rank * slot
        self.arptab = ptab.view(torch.int32)
        self.arxtab = heap.p2p_table(box).view(torch.int32)
        self.arlpar = torch.zeros(2, dtype=torch.int32, device=dev)
        self.arupar = torch.zeros(units, dtype=torch.int32, device=dev)
        self.arheap, self.arland, self.arbox = heap, land.view(torch.uint8).view(2, self.world, slot), box

    def add_w2h_ar(self, topk, inter, rows, rowb, units):
        """Collective: the w2h family's ar stream state (w2h/gateup_s and down_s MODE "ar", hsplit.compile_cat_lamport)
        of topk routing columns and inter, once per (topk, inter) -- the workspace's other ar layers
        (DeepSeek-V4.1-Flash's and its MTP layer's) land their rows by their own topk --, as add_har's (rows of rowb
        bytes a slot, units exit units) on a heap of its own -> StreamAR; the existing one for the same topk and inter
        (for the same sizes)."""
        key = (topk, inter)
        if key in self.har:
            har = self.har[key]
            assert har.land.shape == (2, self.world, rows * rowb), (har.land.shape, rows, rowb)
            assert har.upar.numel() == units, (har.upar.numel(), units)
            return har
        heap, (land, box) = self._heap(
            ((2 * self.world * rows * rowb // 4,), torch.int32, _AR_SENTINEL_I32),
            ((hsplit.cat_inbox_words(units, self.world),), torch.int32, -1),
        )
        dev, slot = self.comm.device, rows * rowb
        bases = heap.p2p_table(land)
        ptab = torch.zeros(stream.ar_ptab_words(self.world) // 2, dtype=torch.int64, device=dev)
        for k in range(self.world - 1):
            ptab[k] = bases[(self.rank + 1 + k) % self.world] + self.rank * slot
        xtab = heap.p2p_table(box).view(torch.int32)
        lpar, upar = torch.zeros(2, dtype=torch.int32, device=dev), torch.zeros(units, dtype=torch.int32, device=dev)
        land = land.view(torch.uint8).view(2, self.world, slot)
        self.har[key] = StreamAR(heap, land, box, ptab.view(torch.int32), xtab, lpar, upar)
        return self.har[key]

    def add_xag(self):
        """Collective: the SDMA queues and flags of the H-splits (midag.py), once: gflags (midag.flag_words), gepoch,
        gtab int64 [2, world] as int32 (row 1: every rank's gflags; row 0: add_midag's gland, 0 until then) and gsdma:
        an SDMA queue to each other rank (rank + 1 + k); a no-op when they exist."""
        if self.gheap is not None:
            return
        i32, dev = torch.int32, self.comm.device
        heap, (flags,) = self._heap(((midag.flag_words(self.world),), i32, 0))
        ftab = heap.p2p_table(flags)
        self.gheap, self.gflags = heap, flags
        self.gtab = torch.stack([torch.zeros_like(ftab), ftab]).view(i32)
        self.gepoch = torch.zeros(1, dtype=i32, device=dev)
        ids = [None] * self.world
        dist.all_gather_object(ids, sdma.kfd_gpu_id(dev.index), group=self.comm.cpu_group)
        peers = [ids[(self.rank + 1 + k) % self.world] for k in range(self.world - 1)]
        self.gsdma = sdma.SdmaQueues(dev, sdma.push_engines(ids[self.rank], peers))
        torch.cuda.synchronize(dev)
        dist.barrier(group=self.comm.cpu_group)

    def add_gcnt(self, words):
        """Collective: the H-splits' counters gcnt int32 [words] (each chunk's, then the prefill H-split's blocks';
        zero, ag_send zeroes a call's), on a heap of their own, once; a no-op when they exist."""
        if self.gcnt is not None:
            assert self.gcnt.numel() >= words, (self.gcnt.numel(), words)
            return
        self.gcheap, (self.gcnt,) = self._heap(((words,), torch.int32, 0))

    def add_midag(self, rows, rowb):
        """Collective: the prefill H-split's mid all-gather (midag.py), once: add_xag's and add_gcnt's (CH_MAX + rows /
        ROWS words), then on a heap of its own, for up to rows sorted rows of rowb bytes, gland uint8 [world, rows,
        rowb] (slot r: rank r's rows): row 0 of gtab (and of gptab) every rank's gland; a no-op when it exists."""
        if self.gland is not None:
            assert self.grows >= rows and self.growb >= rowb, (self.grows, rows, self.growb, rowb)
            return
        self.add_xag()
        self.add_gcnt(midag.CH_MAX + rows // midag.ROWS)
        # land zeroed once: the bytes no Gate/Up writes (padding rows, past a row's scale) stay 0, not stale memory.
        heap, (land,) = self._heap(((self.world, rows, rowb), torch.uint8, 0))
        table = heap.p2p_table(land)
        # In place: launches recorded before (x_send's, push's; in CUDA graphs too) keep their tables.
        self.gtab.view(torch.int64)[0].copy_(table)
        if self.gptab is not None:
            self.gptab.view(torch.int64)[0].copy_(table)
        self.glheap, self.gland = heap, land
        self.grows, self.growb = rows, rowb
        torch.cuda.synchronize(self.comm.device)
        dist.barrier(group=self.comm.cpu_group)

    def add_push(self, nbytes):
        """Collective (after add_xag): the H-splits' push landing gpush uint8 [world, nbytes] (block r: rank r's route
        sums of this rank's tokens) and gptab int64 [3, world] as int32 (every rank's gland -- 0 until add_midag --,
        gpush, gflags; compile_push reads rows 1 and 2), once."""
        if self.gpush is not None:
            assert self.gpush.shape[1] >= nbytes, (self.gpush.shape, nbytes)
            return
        heap, (push,) = self._heap(((self.world, nbytes), torch.uint8, None))
        self.gpheap, self.gpush = heap, push
        ptab, ftab = heap.p2p_table(push), self.gheap.p2p_table(self.gflags)
        land = self.glheap.p2p_table(self.gland) if self.gland is not None else torch.zeros_like(ptab)
        self.gptab = torch.stack([land, ptab, ftab]).view(torch.int32)

    def add_hland(self, nbytes):
        """Collective (after add_xag): the stream tier's H-split landing hland uint8 [world, nbytes] (slot r: rank r's
        quarter of the mid) in fine-grained memory (the Down's re-reads stay in L2), htab (every rank's hland, gflags),
        once (the layers of a workspace ask for one size); a no-op when it exists."""
        if getattr(self, "hland", None) is not None:
            assert self.hland.shape[1] >= nbytes, (self.hland.shape, nbytes)
            return
        heap, (land,) = self._heap(((self.world, nbytes), torch.uint8, 0), memory="finegrained")
        self.hheap, self.hland = heap, land
        self.htab = torch.stack([heap.p2p_table(land), self.gheap.p2p_table(self.gflags)]).view(torch.int32)

    def add_xorder(self, experts):
        """Collective: the H-split's x all-gather in arrival order (midag.compile_x_order), once: xrow int32 [m_max]
        (every token's row of the entry inbox), xneed int32 [world, experts] (per source rank its tokens of least expert
        <= e), xtab (every rank's xrow, xneed), xstage uint8 [m_max / world, H] (this rank's rows in that order, the
        SDMA's source) and xperm int64 [m_max / world] (the order; kept: a call's own would be freed before its gather
        ran, its block free to the side stream's writes)."""
        if getattr(self, "xheap", None) is not None:
            assert self.xneed.shape[1] == experts, (self.xneed.shape, experts)
            return
        heap, (xrow, xneed, xstage) = self._heap(
            ((self.m_max,), torch.int32, 0),
            ((self.world, experts), torch.int32, 0),
            ((self.m_max // self.world, self.H), torch.uint8, None),
        )
        self.xheap, self.xrow, self.xneed, self.xstage = heap, xrow, xneed, xstage
        self.xtab = _table(heap, xrow, xneed)
        self.xperm = torch.empty((self.m_max // self.world,), dtype=torch.int64, device=self.comm.device)

    def entry_views(self, M, width):
        """quant_ag DIRECT's outputs in this rank's entry inbox: xq FP8 [M, H], xs f32 [M], ids int32 / weights f32
        [M, width], one region after the other."""
        inbox, xs0 = self.qinbox, M * self.H
        ids0 = xs0 + M * 4
        tw0 = ids0 + M * width * 4
        return (
            inbox[:xs0].view(torch.float8_e4m3fnuz).view(M, self.H),
            inbox[xs0:ids0].view(torch.float32),
            inbox[ids0:tw0].view(torch.int32).view(M, width),
            inbox[tw0 : tw0 + M * width * 4].view(torch.float32).view(M, width),
        )

    def reset(self):
        """Collective: back to the initial flags, epochs, counters, parities and sentinels, between two barriers so
        that no kernel of any rank runs meanwhile."""
        torch.cuda.synchronize(self.comm.device)
        dist.barrier(group=self.comm.cpu_group)
        if self.heap is not None:
            self.flags.zero_()
            self.epoch.zero_()
            self.flags2.zero_()
            self.epoch2.zero_()
            self.ctr.zero_()
            self.dinbox.fill_(decode.SENTINEL)
            self.parity.zero_()
            self.minbox.fill_(cross_rank.SENTINEL)
            self.mland.fill_(cross_rank.SENTINEL)
            self.mparity.zero_()
        for dh in self.dh.values():
            dh.land.fill_(decode.SENTINEL)
            dh.exit.fill_(decode.SENTINEL)
            dh.gpar.zero_()
            dh.dpar.zero_()
        if self.dheflags is not None:
            self.dheflags.zero_()
            self.dhecnt.zero_()
            self.dhpcnt.zero_()
        for e in self.dentry.values():
            e.flags.zero_()
            e.ecnt.zero_()
            e.pcnt.zero_()
        if self.arland is not None:
            self.arland.view(torch.int32).fill_(_AR_SENTINEL_I32)
            self.arbox.fill_(-1)
            self.arlpar.zero_()
            self.arupar.zero_()
        for har in self.har.values():
            har.land.view(torch.int32).fill_(_AR_SENTINEL_I32)
            har.box.fill_(-1)
            har.lpar.zero_()
            har.upar.zero_()
        if self.qinbox is not None:
            self.qflags.zero_()
            self.qepoch.zero_()
        if self.gheap is not None:
            self.gflags.zero_()
            self.gepoch.zero_()
        if self.gcnt is not None:
            self.gcnt.zero_()
        torch.cuda.synchronize(self.comm.device)
        dist.barrier(group=self.comm.cpu_group)

    def close(self):
        """Collective."""
        if self.heap is not None:
            self.heap.close()
        for dh in self.dh.values():
            dh.heap.close()
        self.dh = {}
        if self.dheheap is not None:
            self.dheheap.close()
            self.dheheap = self.dheflags = self.dhetab = self.dhecnt = self.dhpcnt = None
        for e in self.dentry.values():
            e.heap.close()
        self.dentry = {}
        if self.arheap is not None:
            self.arheap.close()
            self.arheap = self.arland = self.arbox = self.arptab = self.arxtab = self.arlpar = self.arupar = None
        for har in self.har.values():
            har.heap.close()
        self.har = {}
        if self.qheap is not None:
            self.qheap.close()
        if self.gpheap is not None:
            self.gpheap.close()
            self.gpheap = self.gpush = self.gptab = None
        if getattr(self, "xheap", None) is not None:
            self.xheap.close()
            self.xheap = self.xrow = self.xneed = self.xstage = self.xtab = self.xperm = None
        if self.gheap is not None:
            # The queues only once every rank's kernels are done (no packet left to run).
            torch.cuda.synchronize(self.comm.device)
            dist.barrier(group=self.comm.cpu_group)
            self.gsdma.close()
            for heap in (self.glheap, self.gcheap):
                if heap is not None:
                    heap.close()
            self.gheap.close()
            if getattr(self, "hheap", None) is not None:
                self.hheap.close()
                self.hheap = self.hland = self.htab = None
        self.qheap = self.qinbox = self.qflags = self.qtab = self.qepoch = None
        self.gheap = self.gland = self.gflags = self.gcnt = self.gtab = self.gepoch = None
        self.glheap = self.grows = self.growb = self.gsdma = self.gcheap = None
        self.heap = self.landing = self.inbox = self.flags = self.tab = self.epoch = None
        self.flags2 = self.tab2 = self.epoch2 = self.ctr = None
        self.dinbox = self.dtab = self.parity = None
        self.minbox = self.mland = self.mtab = self.mparity = None
