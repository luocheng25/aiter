# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Symmetric workspace of MegaMoeTPGfx942's fused cross-rank sums (Workspace), shared per communicator, H and m_max.
Design: kernels.md, 2.4 (cross-rank sync)."""

import warnings

import torch
import torch.distributed as dist

from . import decode_tp, down_tp, quant_ag_tp, sum_tp


def tile_tokens(m, H):
    """Tokens per tp_reduce tile of an m-row batch: both the workspace sizes and the layer's launches use it."""
    if m < 1024:
        return 1
    return 4 if H <= 1280 else 2 if H <= 2560 else 1


class Workspace:
    """Symmetric (hipIpc, uncached) buffers of tp_reduce, down_tp, decode_tp, sum_tp (batches of up to mid_m rows) and
    quant_ag_tp (add_entry) for one communicator, H and m_max. Creation, add_entry, reset, close and the first
    sdma_table are collective over the communicator's gloo group."""

    def __init__(self, comm, rank, world, H, m_max, *, mid_m):
        from ...communication_ops_host_utils import IpcSymmetricHeap

        self.H, self.m_max = H, m_max
        self.qheap = self.qinbox = self.qflags = self.qtab = self.qepoch = None

        # Sized for both owner maps (tile i -> rank i % world, OWN_HOME); down_tp owners keep their own partials.
        tiers = [(m, tile_tokens(m, H)) for m in {min(m_max, 1023), m_max}]
        self.slots = max(world * -(-m // (world * tt)) for m, tt in tiers)
        rps = max((-(-m // tt) + world - 1) // world * tt for m, tt in tiers)
        local = -(-m_max // world)
        self.tpq = world * -(-local // min(down_tp.TILE_TOKENS))
        self.slots2 = down_tp.NSPLIT_MAX * self.tpq
        rps2 = max(
            (-(-m_max // tt) + world - 1) // world * tt for tt in down_tp.TILE_TOKENS
        )
        self.mid_m = mid_m
        self.munits = max(1, self.mid_m * (H // 512))
        self.comm, self.refs = comm, 0
        self.heap = IpcSymmetricHeap(
            rank=rank,
            world_size=world,
            device=comm.device,
            group=comm.cpu_group,
            memory="uncached",
        )
        error = None
        try:
            self.landing = self.heap.create_tensor((m_max, H), torch.bfloat16)
            self.inbox = self.heap.create_tensor(
                (max((world - 1) * rps, world * rps2), H), torch.bfloat16
            )
            self.flags = self.heap.create_tensor(
                (self.slots * (world + 1),), torch.int32
            )
            self.flags2 = self.heap.create_tensor(
                (down_tp.flag_words(self.slots2, world),), torch.int32
            )
            self.dinbox = self.heap.create_tensor(
                (decode_tp.inbox_words(H, world),), torch.int32
            )
            self.minbox = self.heap.create_tensor(
                (sum_tp.inbox_words(self.munits, world),), torch.int32
            )
            self.mland = self.heap.create_tensor(
                (sum_tp.landing_words(self.munits),), torch.int32
            )
            # Filled before the handles are published: from then on a peer may write into them.
            self.dinbox.fill_(decode_tp.SENTINEL)
            self.minbox.fill_(sum_tp.SENTINEL)
            self.mland.fill_(sum_tp.SENTINEL)
            torch.cuda.synchronize(comm.device)
        except Exception as exc:  # noqa: BLE001
            error = exc
        self.heap.publish(error)
        self.tab = torch.stack(
            [self.heap.p2p_table(t) for t in (self.landing, self.inbox, self.flags)]
        ).view(torch.int32)
        self.epoch = torch.zeros(self.slots, dtype=torch.int32, device=comm.device)
        self._tab2 = torch.stack(
            [self.heap.p2p_table(t) for t in (self.landing, self.inbox, self.flags2)]
        )
        self.tab2 = self._tab2.view(torch.int32)
        self.epoch2 = torch.zeros(self.slots2, dtype=torch.int32, device=comm.device)
        self.ctr = torch.zeros(down_tp.CTR_WORDS, dtype=torch.int32, device=comm.device)
        self.rank, self.world = rank, world
        self.sdma, self.tab3, self._sdma_tried = None, None, False
        self.dtab = self.heap.p2p_table(self.dinbox).view(torch.int32)
        self.parity = torch.zeros(
            decode_tp.MAX_M * (H // 16), dtype=torch.int32, device=comm.device
        )
        self.mtab = torch.stack(
            [self.heap.p2p_table(t) for t in (self.minbox, self.mland)]
        ).view(torch.int32)
        self.mparity = torch.zeros(self.munits, dtype=torch.int32, device=comm.device)

    def add_entry(self):
        """Collective: quant_ag_tp's buffers, once; a no-op when they exist or the inbox would pass 32-bit offsets."""
        from ...communication_ops_host_utils import IpcSymmetricHeap

        nbytes = quant_ag_tp.inbox_bytes(self.H, self.m_max)
        if self.qinbox is not None or nbytes >= 2**31:
            return
        heap = IpcSymmetricHeap(
            rank=self.rank,
            world_size=self.world,
            device=self.comm.device,
            group=self.comm.cpu_group,
            memory="uncached",
        )
        error = inbox = flags = None
        try:
            inbox = heap.create_tensor((nbytes,), torch.uint8)
            flags = heap.create_tensor(
                (quant_ag_tp.flag_words(self.world),), torch.int32
            )
        except Exception as exc:  # noqa: BLE001
            error = exc
        heap.publish(error)
        self.qtab = torch.stack([heap.p2p_table(t) for t in (inbox, flags)]).view(
            torch.int32
        )
        self.qepoch = torch.zeros(
            quant_ag_tp.NWG_MAX, dtype=torch.int32, device=self.comm.device
        )
        self.qheap, self.qinbox, self.qflags = heap, inbox, flags

    def sdma_table(self):
        """tab2 plus this device's SDMA queue descriptor row (pushes to rank + 1) if every rank has its queue, else
        None; the first call acquires them (collective, not while capturing a graph)."""
        if not self._sdma_tried and not torch.cuda.is_current_stream_capturing():
            self._sdma_tried = True
            self.sdma = _acquire_sdma(self.comm, self.rank, self.world)
            if self.sdma is not None:
                row = torch.zeros(
                    self.world, dtype=torch.int64, device=self.comm.device
                )
                row[0] = self.sdma.desc.data_ptr()
                self.tab3 = torch.cat([self._tab2, row[None]]).view(torch.int32)
        return self.tab3

    def reset(self):
        """Collective: back to the initial flags, epochs, counters, parities and sentinels (and a fresh SDMA queue),
        between two barriers so that no kernel of any rank runs meanwhile."""
        torch.cuda.synchronize(self.comm.device)
        dist.barrier(group=self.comm.cpu_group)
        if self.sdma is not None:
            self.sdma.recreate()
        self.flags.zero_()
        self.epoch.zero_()
        self.flags2.zero_()
        self.epoch2.zero_()
        self.ctr.zero_()
        self.dinbox.fill_(decode_tp.SENTINEL)
        self.parity.zero_()
        self.minbox.fill_(sum_tp.SENTINEL)
        self.mland.fill_(sum_tp.SENTINEL)
        self.mparity.zero_()
        if self.qinbox is not None:
            self.qflags.zero_()
            self.qepoch.zero_()
        torch.cuda.synchronize(self.comm.device)
        dist.barrier(group=self.comm.cpu_group)

    def close(self):
        """Collective."""
        if self.sdma is not None:
            from . import sdma

            torch.cuda.synchronize(self.comm.device)
            sdma.release(self.sdma)
            self.sdma = None
        self.heap.close()
        if self.qheap is not None:
            self.qheap.close()
        self.qheap = self.qinbox = self.qflags = self.qtab = self.qepoch = None
        self.landing = self.inbox = self.flags = self.tab = self.epoch = None
        self.flags2 = self._tab2 = self.tab2 = self.tab3 = self.epoch2 = self.ctr = None
        self.dinbox = self.dtab = self.parity = None
        self.minbox = self.mland = self.mtab = self.mparity = None


def _acquire_sdma(comm, rank, world):
    from . import sdma

    try:
        gpu_id = sdma.kfd_gpu_id(comm.device)
    except Exception:  # noqa: BLE001
        gpu_id = 0
    ids = [None] * world
    dist.all_gather_object(ids, gpu_id, group=comm.cpu_group)
    queues, error = None, None
    try:
        engine = sdma.push_engine(gpu_id, ids[(rank + 1) % world])
        queues = sdma.acquire(comm.device, engine)
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
    errors = [None] * world
    dist.all_gather_object(errors, error, group=comm.cpu_group)
    failed = [e for e in errors if e is not None]
    if not failed:
        return queues
    if queues is not None:
        sdma.release(queues)
    warnings.warn(
        f"MegaMoeTPGfx942: no SDMA queues ({failed[0]}): the batches take the path without token chunks"
    )
    return None


_WORKSPACES: dict = {}


def acquire(comm_key, comm, rank, world, H, m_max, **sizes):
    """(key, the shared Workspace of (comm_key, H, m_max)) with one more reference; creates it if needed (collective)
    with sizes, Workspace's keyword arguments, which only then take effect."""
    key = (comm_key, H, m_max)
    ws = _WORKSPACES.get(key)
    if ws is None:
        ws = _WORKSPACES[key] = Workspace(comm, rank, world, H, m_max, **sizes)
    ws.refs += 1
    return key, ws


def release(key):
    """Drops a reference of acquire; the last one closes the workspace (collective)."""
    ws = _WORKSPACES.get(key)
    if ws is None:
        return
    ws.refs -= 1
    if ws.refs <= 0:
        del _WORKSPACES[key]
        ws.close()
