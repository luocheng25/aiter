# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Host side of ``MegaMoeTPGfx942`` (``aiter.ops.flydsl.mega_moe_tp_gfx942``): the buffers of its fused cross-rank
sums (``Workspace``), allocated once per (communicator, hidden size, batch bound ``m_max``) and shared by the layers
of that key (``acquire`` / ``release``: reference counts, one registry ``_WORKSPACES``), and the token chunks' SDMA
queue (``Workspace.sdma_table``). ``tile_tokens``: tp_reduce's tokens per tile, for the workspace's sizes and the
layer's tp_reduce launches alike.

The sizes that depend on the layer module's settings (which tests replace) come from the layer module, as ``acquire``'s
``sizes`` (they take effect when it creates the workspace): ``mid_m`` (sum_tp's rows, its ``_mid_rows``:
``FUSED_MIN_BYTES`` and TUNE's ``ar.mid_max_m``), ``decode_rows`` (decode_tp's rows, ``DECODE_TP_MAX_M``) and
``trace_wgs`` (DownTP.TRACE's workgroups, ``TRACE_WGS``). This module does not import the layer module.
"""

import warnings

import torch
import torch.distributed as dist

from . import decode_tp, down_tp, quant_ag_tp, sum_tp


def tile_tokens(m, H):
    """Tokens per tile of tp_reduce for an m-row batch of hidden size H: one below 1024 rows, else about 10 KB
    of BF16 per tile (one tile per workgroup: larger tiles hold more VGPRs, fewer workgroups in flight; paired
    timing on MI308X at 4096-32768 rows, against 4-token tiles: TP4 1.1-1.9 %, DeepSeek-V4.1 TP4 1.5-1.9 % faster,
    TP2 within 0.3 %)."""
    if m < 1024:
        return 1
    return 4 if H <= 1280 else 2 if H <= 2560 else 1


class Workspace:
    """Buffers of the fused sums (their module docstrings) of one communicator, hidden size and batch bound
    ``m_max``. tp_reduce: symmetric ``landing`` / ``inbox`` / ``flags`` (hipIpc, uncached, zeroed), their address
    table ``tab`` and this rank's ``epoch``; down_tp: ``landing`` / ``inbox`` and its own symmetric ``flags2``, their
    table ``tab2``, this rank's ``epoch2`` and block counters ``ctr`` (room for the token chunks in ``flags2`` and
    ``ctr``); decode_tp: the symmetric ``dinbox`` (uncached, 0xFF), its address table ``dtab`` and this rank's
    ``parity``; sum_tp (batches of at most ``mid_m`` rows): the symmetric ``minbox`` / ``mland`` (uncached, 0xFF) of
    ``munits`` units, their address table ``mtab`` and this rank's ``mparity``; quant_ag_tp (``add_entry``, ag_rs
    instances with a shared expert): the symmetric ``qinbox`` / ``qflags`` (uncached, zeroed) of their own heap
    ``qheap``, their address table ``qtab`` and this rank's ``qepoch``. ``sdma_table`` (the token chunks' SDMA
    pushes, down_tp rule 12) acquires this device's SDMA queue on first use. Creation, ``add_entry``, ``close`` and the
    first ``sdma_table`` are collective over the communicator's gloo group.
    """

    def __init__(self, comm, rank, world, H, m_max, *, mid_m, decode_rows, trace_wgs):
        from ...communication_ops_host_utils import IpcSymmetricHeap

        self.H, self.m_max = H, m_max
        self.qheap = self.qinbox = self.qflags = self.qtab = self.qepoch = None

        # The largest batch of each tile size bounds the tiles and the inbox rows of that size, with the home-rank
        # owner map too (ag_rs, tp_reduce.OWN_HOME: tiles of each rank's ceil(m / world) tokens).
        tiers = [(m, tile_tokens(m, H)) for m in {min(m_max, 1023), m_max}]
        self.slots = max(world * -(-m // (world * tt)) for m, tt in tiers)
        # Rows per owner rank: an owner's share of the tiles (tile i -> rank i % world), in tokens; the same bound
        # for OWN_HOME (ceil(ceil(m / tt) / world) == ceil(ceil(m / world) / tt)).
        rps = max((-(-m // tt) + world - 1) // world * tt for m, tt in tiers)
        # down_tp: tiles of its smallest tile size bound the slots, with the home-rank owner map too (ag_rs,
        # down_tp.OWN_HOME: tiles of each rank's ceil(m_max / world) tokens); an owner keeps its own partials in its
        # inbox.
        local = -(-m_max // world)
        self.tpq = world * -(-local // min(down_tp.TILE_TOKENS))
        self.slots2 = down_tp.NSPLIT_MAX * self.tpq
        rps2 = max(
            (-(-m_max // tt) + world - 1) // world * tt for tt in down_tp.TILE_TOKENS
        )
        # sum_tp: batches of at most mid_m rows (0: none; the layer module's _mid_rows).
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
                (down_tp.flag_words(self.slots2, world, True),), torch.int32
            )
            self.dinbox = self.heap.create_tensor(
                (decode_tp.inbox_words(H, world, decode_rows),), torch.int32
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
        # Raises on every rank if one failed (and closes the heap collectively).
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
        self.ctr = torch.zeros(
            down_tp.ctr_words(True) + 4 * trace_wgs,
            dtype=torch.int32,
            device=comm.device,
        )
        self.rank, self.world = rank, world
        self.sdma, self.tab3, self._sdma_tried = None, None, False
        self.dtab = self.heap.p2p_table(self.dinbox).view(torch.int32)
        self.parity = torch.zeros(
            decode_rows * (H // 16), dtype=torch.int32, device=comm.device
        )
        self.mtab = torch.stack(
            [self.heap.p2p_table(t) for t in (self.minbox, self.mland)]
        ).view(torch.int32)
        self.mparity = torch.zeros(self.munits, dtype=torch.int32, device=comm.device)

    def add_entry(self):
        """Collective: quant_ag_tp's buffers for batches of up to ``m_max`` rows, once (no-op when they exist or the
        inbox would pass 32-bit offsets). A heap of their own: a failure (raised on every rank) closes only it.
        """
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
        """``tab2`` with a fourth row (``down_tp`` rule 12: the address of ``sdma.SdmaQueues.desc`` of this device's
        SDMA queue of the pushes to peer ``(rank + 1) % world``, ``_acquire_sdma``) if every rank has its queue, else
        None (with a warning). The first call acquires them (collective, not while capturing a CUDA graph: None
        then)."""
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
        """Collective: zero the flags, epochs, counters and parities, refill the decode and sum_tp inboxes and
        recreate the SDMA queue once no kernel of any rank runs, before any rank launches again.
        """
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
        """Collective (``IpcSymmetricHeap.close``)."""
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
    """Collective: this device's SDMA queue of the pushes to peer ``(rank + 1) % world`` (``sdma.acquire``, on
    ``sdma.push_engine``) if every rank got its own, else None (with a warning)."""
    from . import sdma

    try:
        gpu_id = sdma.kfd_gpu_id(comm.device)
    except Exception:  # noqa: BLE001
        gpu_id = 0  # sdma.acquire below fails the same way and reports it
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
    """(key, the ``Workspace`` of (``comm_key``, ``H``, ``m_max``)) with one more reference (``release``); if there
    is none, creates it (collective) with ``sizes``, ``Workspace``'s keyword arguments, which take effect only then.
    """
    key = (comm_key, H, m_max)
    ws = _WORKSPACES.get(key)
    if ws is None:
        ws = _WORKSPACES[key] = Workspace(comm, rank, world, H, m_max, **sizes)
    ws.refs += 1
    return key, ws


def release(key):
    """Drops a reference of ``acquire``; the last one closes the workspace (collective)."""
    ws = _WORKSPACES.get(key)
    if ws is None:
        return
    ws.refs -= 1
    if ws.refs <= 0:
        del _WORKSPACES[key]
        ws.close()
