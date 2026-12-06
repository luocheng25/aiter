# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host side of MegaMoeTPGfx942, shared per communicator (kernels.md 2.4): Comm, the collectives no kernel fuses
(aiter's custom ones, else RCCL), and Workspace, the fused sums' symmetric buffers."""

import math

import torch
import torch.distributed as dist

from . import cross_rank, decode, down_tp

AR_RCCL_MIN_BYTES = {2: 6 << 20, 4: 13 << 20}
AG_RCCL_MIN_BYTES = {4: 6 << 20}


def _align_ipc_pool_seq(cpu_group):
    from aiter.dist.device_communicators.custom_all_reduce import IPCBufferPool

    # CustomAllreduce keys its store exchange on this counter: ranks with different values hang (TP2 + TP4 layers).
    seq = torch.tensor([IPCBufferPool._pool_seq], dtype=torch.int64)
    dist.all_reduce(seq, op=dist.ReduceOp.MAX, group=cpu_group)
    IPCBufferPool._pool_seq = int(seq.item())


class Comm:
    """A TP group's communicator (group, its gloo cpu_group, aiter's CustomAllreduce ca); last / last_ag: latest ops."""

    def __init__(self, group, cpu_group, device):
        from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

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
        self.group, self.cpu_group, self.device, self.refs = group, cpu_group, device, 0
        self.world = dist.get_world_size(group=group)
        _align_ipc_pool_seq(cpu_group)
        ca = CustomAllreduce(group=cpu_group, device=device)
        self.ca = None if ca.disabled else ca
        self.last = self.last_ag = None

    def uses_custom(self, y):
        nbytes = y.numel() * y.element_size()
        return (
            self.ca is not None
            and nbytes < AR_RCCL_MIN_BYTES.get(self.world, math.inf)
            and self.ca.should_custom_ar(y)
        )

    def all_reduce(self, y):
        """Sum of y over the group: a new tensor (custom all-reduce) or y itself (RCCL, in place); sets last."""
        if self.uses_custom(y):
            self.last = "custom_all_reduce"
            return self.ca.custom_all_reduce(y)
        self.last = "rccl_all_reduce"
        dist.all_reduce(y, group=self.group)
        return y

    def all_gather(self, x, topk_ids, topk_weights):
        """x BF16 [m, H], topk_ids int32 / topk_weights f32 [m, K] (contiguous, the same m on every rank) of every
        rank -> new tensors [world * m, ...], rank r's rows at r * m; sets last_ag."""
        world, m = self.world, x.shape[0]
        if self.ca is not None and x.numel() * x.element_size() < AG_RCCL_MIN_BYTES.get(
            world, math.inf
        ):
            # None on every rank alike where one launch cannot take them (no rank goes to RCCL alone).
            got = self.ca.custom_all_gatherv([x, topk_ids, topk_weights])
            if got is not None:
                self.last_ag = "custom_all_gather"
                return tuple(got)
        xs = x.new_empty((world * m, x.shape[1]))
        dist.all_gather_into_tensor(xs, x, group=self.group)
        got = (
            self.ca.custom_all_gatherv([topk_ids, topk_weights])
            if self.ca is not None
            else None
        )
        if got is None:
            k = topk_ids.shape[1]
            packed = torch.cat([topk_ids, topk_weights.view(torch.int32)], dim=1)
            every = packed.new_empty((world * m, 2 * k))
            dist.all_gather_into_tensor(every, packed, group=self.group)
            got = (
                every[:, :k].contiguous(),
                every[:, k:].contiguous().view(torch.float32),
            )
        self.last_ag = "rccl_all_gather"
        return (xs, *got)

    def close(self):
        if self.ca is not None:
            # Collective: no peer may still read this rank's buffers when they are freed.
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.cpu_group)
            self.ca.close()
            self.ca = None
        if self._own_cpu_group is not None:
            dist.destroy_process_group(self._own_cpu_group)
            self._own_cpu_group = None


_COMMS: dict = {}


def acquire_comm(group, cpu_group, device):
    """(key, the shared Comm of (group, cpu_group, device)), one more reference; created if needed (collective)."""
    key = (id(group), id(cpu_group), device.index)
    comm = _COMMS.get(key)
    if comm is None:
        comm = _COMMS[key] = Comm(group, cpu_group, device)
    comm.refs += 1
    return key, comm


def release_comm(key):
    """Drops a reference of acquire_comm; the last one closes the Comm (collective)."""
    comm = _COMMS.get(key)
    if comm is None:
        return
    comm.refs -= 1
    if comm.refs <= 0:
        comm.close()
        del _COMMS[key]


def tile_tokens(m, H):
    """Tokens per reduce_flag tile of an m-row batch: both the workspace sizes and the layer's launches use it."""
    if m < 1024:
        return 1
    return 4 if H <= 1280 else 2 if H <= 2560 else 1


class Workspace:
    """Symmetric (hipIpc, uncached) buffers of reduce_flag, Down_tp, the decode Down, moesum_lamport (batches of up to
    mid_m rows) and quant_ag (add_entry) for one communicator, H and m_max. Creation, add_entry, reset and close are
    collective over the communicator's gloo group."""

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
                (self.slots2 * (world + 1),), torch.int32
            )
            self.dinbox = self.heap.create_tensor(
                (decode.inbox_words(H, world),), torch.int32
            )
            self.minbox = self.heap.create_tensor(
                (cross_rank.inbox_words(self.munits, world),), torch.int32
            )
            self.mland = self.heap.create_tensor(
                (cross_rank.landing_words(self.munits),), torch.int32
            )
            # Filled before the handles are published: from then on a peer may write into them.
            self.dinbox.fill_(decode.SENTINEL)
            self.minbox.fill_(cross_rank.SENTINEL)
            self.mland.fill_(cross_rank.SENTINEL)
            torch.cuda.synchronize(comm.device)
        except Exception as exc:  # noqa: BLE001
            error = exc
        self.heap.publish(error)
        self.tab = torch.stack(
            [self.heap.p2p_table(t) for t in (self.landing, self.inbox, self.flags)]
        ).view(torch.int32)
        self.epoch = torch.zeros(self.slots, dtype=torch.int32, device=comm.device)
        self.tab2 = torch.stack(
            [self.heap.p2p_table(t) for t in (self.landing, self.inbox, self.flags2)]
        ).view(torch.int32)
        self.epoch2 = torch.zeros(self.slots2, dtype=torch.int32, device=comm.device)
        self.ctr = torch.zeros(
            down_tp.NSPLIT_MAX, dtype=torch.int32, device=comm.device
        )
        self.rank, self.world = rank, world
        self.dtab = self.heap.p2p_table(self.dinbox).view(torch.int32)
        self.parity = torch.zeros(
            decode.MAX_M * (H // 16), dtype=torch.int32, device=comm.device
        )
        self.mtab = torch.stack(
            [self.heap.p2p_table(t) for t in (self.minbox, self.mland)]
        ).view(torch.int32)
        self.mparity = torch.zeros(self.munits, dtype=torch.int32, device=comm.device)

    def add_entry(self):
        """Collective: quant_ag's buffers, once; a no-op when they exist or the inbox would pass 32-bit offsets."""
        from ...communication_ops_host_utils import IpcSymmetricHeap

        nbytes = cross_rank.ag_inbox_bytes(self.H, self.m_max)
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
                (cross_rank.ag_flag_words(self.world),), torch.int32
            )
        except Exception as exc:  # noqa: BLE001
            error = exc
        heap.publish(error)
        self.qtab = torch.stack([heap.p2p_table(t) for t in (inbox, flags)]).view(
            torch.int32
        )
        self.qepoch = torch.zeros(
            cross_rank.AG_NWG_MAX, dtype=torch.int32, device=self.comm.device
        )
        self.qheap, self.qinbox, self.qflags = heap, inbox, flags

    def reset(self):
        """Collective: back to the initial flags, epochs, counters, parities and sentinels, between two barriers so
        that no kernel of any rank runs meanwhile."""
        torch.cuda.synchronize(self.comm.device)
        dist.barrier(group=self.comm.cpu_group)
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
        if self.qinbox is not None:
            self.qflags.zero_()
            self.qepoch.zero_()
        torch.cuda.synchronize(self.comm.device)
        dist.barrier(group=self.comm.cpu_group)

    def close(self):
        """Collective."""
        self.heap.close()
        if self.qheap is not None:
            self.qheap.close()
        self.qheap = self.qinbox = self.qflags = self.qtab = self.qepoch = None
        self.landing = self.inbox = self.flags = self.tab = self.epoch = None
        self.flags2 = self.tab2 = self.epoch2 = self.ctr = None
        self.dinbox = self.dtab = self.parity = None
        self.minbox = self.mland = self.mtab = self.mparity = None


_WORKSPACES: dict = {}


def acquire_workspace(comm_key, comm, rank, world, H, m_max, **sizes):
    """(key, the shared Workspace of (comm_key, H, m_max)) with one more reference; creates it if needed (collective)
    with sizes, Workspace's keyword arguments, which only then take effect."""
    key = (comm_key, H, m_max)
    ws = _WORKSPACES.get(key)
    if ws is None:
        ws = _WORKSPACES[key] = Workspace(comm, rank, world, H, m_max, **sizes)
    ws.refs += 1
    return key, ws


def release_workspace(key):
    """Drops a reference of acquire_workspace; the last one closes the workspace (collective)."""
    ws = _WORKSPACES.get(key)
    if ws is None:
        return
    ws.refs -= 1
    if ws.refs <= 0:
        del _WORKSPACES[key]
        ws.close()
