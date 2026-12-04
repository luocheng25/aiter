# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Communicator of MegaMoeTPGfx942 (Comm, shared per group, cpu_group and device): the collectives no kernel fuses,
aiter's custom ones below AR_ / AG_RCCL_MIN_BYTES, else RCCL."""

import math

import torch
import torch.distributed as dist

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


def acquire(group, cpu_group, device):
    """(key, the shared Comm of (group, cpu_group, device)), one more reference; created if needed (collective)."""
    key = (id(group), id(cpu_group), device.index)
    comm = _COMMS.get(key)
    if comm is None:
        comm = _COMMS[key] = Comm(group, cpu_group, device)
    comm.refs += 1
    return key, comm


def release(key):
    """Drops a reference of acquire; the last one closes the Comm (collective)."""
    comm = _COMMS.get(key)
    if comm is None:
        return
    comm.refs -= 1
    if comm.refs <= 0:
        comm.close()
        del _COMMS[key]
