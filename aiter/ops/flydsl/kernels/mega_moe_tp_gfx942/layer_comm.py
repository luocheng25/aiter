# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Host side of ``MegaMoeTPGfx942`` (``aiter.ops.flydsl.mega_moe_tp_gfx942``): its communicator (``Comm``: a gloo
group and aiter's ``CustomAllreduce``), one per (``group``, ``cpu_group``, device) and shared by the layers of that key
(``acquire`` / ``release``: reference counts, one registry ``_COMMS``). It runs the collectives that no kernel fuses:
the ar mode's all-reduce of the BF16 partials (``Comm.all_reduce``), the ag_rs mode's all-gather of the rows and their
routing (``Comm.all_gather``) and its reduce-scatter that sums in rank order (``Comm.reduce_scatter_ordered``), each
on aiter's custom collective where it takes the tensors, else on RCCL (the all-reduce from ``AR_RCCL_MIN_BYTES``, the
all-gather of x from ``AG_RCCL_MIN_BYTES`` bytes on).

``Comm`` reads the two thresholds from this module on every call. The layer module re-exports them (the same dicts,
for the tests' imports): to patch a threshold, patch it here (``layer_comm.AR_RCCL_MIN_BYTES = ...``); rebinding the
layer module's name does not reach ``Comm`` (changing a dict's items in place does, through either name). This module
does not import the layer module.
"""

import math

import torch
import torch.distributed as dist

# The all-reduce of the BF16 partials: aiter's custom all-reduce below AR_RCCL_MIN_BYTES[world_size] bytes (where its
# should_custom_ar accepts the tensor), RCCL from there on; other TP sizes take the custom all-reduce wherever it
# accepts. Cold paired timing on MI308X (CA / RCCL us): TP2 5 MiB 136 / 143, 6.25 MiB 173 / 173, 7.5 MiB 202 / 200;
# TP4 11.25 MiB 168 / 168, 12.5 MiB 187 / 188, 13.75 MiB 201 / 198.
AR_RCCL_MIN_BYTES = {2: 6 << 20, 4: 13 << 20}
# ag_rs: the all-gather takes one custom_all_gatherv of x and the routing below AG_RCCL_MIN_BYTES[world_size] bytes of
# x per rank, RCCL for x from there on (the routing still through the custom gather). Other TP sizes take the custom
# all-gather wherever it accepts. Cold paired timing on idle MI308X, TP4 H5120 (custom / RCCL us): all-gather at M_r
# 576 / 614 / 640 171 / 173, 184 / 183, 192 / 188 (DeepSeek x: M_r <= 614 custom).
AG_RCCL_MIN_BYTES = {4: 6 << 20}


def _align_ipc_pool_seq(cpu_group):
    """Make the per-process ``IPCBufferPool`` sequence number equal on every rank of ``cpu_group`` (collective).

    The custom all-reduce keys its store exchange on that counter, which only advances in the processes that
    create a pool. A rank that already joined another group's pool (TP2 and TP4 layers in one process) would
    otherwise wait on other keys than its peers and hang.
    """
    from aiter.dist.device_communicators.custom_all_reduce import IPCBufferPool

    seq = torch.tensor([IPCBufferPool._pool_seq], dtype=torch.int64)
    dist.all_reduce(seq, op=dist.ReduceOp.MAX, group=cpu_group)
    IPCBufferPool._pool_seq = int(seq.item())


class Comm:
    """A TP group's communicator (``acquire``): ``group`` (RCCL), the gloo group ``cpu_group`` of its ranks (passed,
    or created and owned: collective over the default group) and aiter's ``CustomAllreduce`` ``ca`` (None where aiter
    disables it). ``refs``: the layers that hold it; ``last`` / ``last_ag`` / ``last_rs``: the collective the latest
    ``all_reduce`` / ``all_gather`` / ``reduce_scatter_ordered`` took."""

    def __init__(self, group, cpu_group, device):
        from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

        if cpu_group is None:
            ranks = (
                dist.get_process_group_ranks(group)
                if group is not None
                else list(range(dist.get_world_size()))
            )
            # Collective over the default group, as torch.distributed.new_group (every rank of the job enters).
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
        self.last = None
        self.last_ag = self.last_rs = None

    def uses_custom(self, y):
        """Whether ``all_reduce(y)`` takes the custom all-reduce (see AR_RCCL_MIN_BYTES), else RCCL."""
        nbytes = y.numel() * y.element_size()
        return (
            self.ca is not None
            and nbytes < AR_RCCL_MIN_BYTES.get(self.world, math.inf)
            and self.ca.should_custom_ar(y)
        )

    def all_reduce(self, y):
        """Sum of ``y`` over the group: a new tensor (custom all-reduce) or ``y`` itself (RCCL, in place), whichever
        ``uses_custom`` picks. ``last`` names the one used."""
        if self.uses_custom(y):
            self.last = "custom_all_reduce"
            return self.ca.custom_all_reduce(y)
        self.last = "rccl_all_reduce"
        dist.all_reduce(y, group=self.group)
        return y

    def all_gather(self, x, topk_ids, topk_weights):
        """Every rank's rows of x [m, H] BF16, topk_ids [m, K] int32 and topk_weights [m, K] float32 (contiguous, the
        same m on every rank) -> three new tensors [world * m, ...], rank r's rows at r * m (see AG_RCCL_MIN_BYTES).
        ``last_ag`` names the collective that gathered x ("custom_all_gather" / "rccl_all_gather").
        """
        world, m = self.world, x.shape[0]
        if self.ca is not None and x.numel() * x.element_size() < AG_RCCL_MIN_BYTES.get(
            world, math.inf
        ):
            # None (on every rank alike) where one launch cannot take them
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

    def reduce_scatter_ordered(self, part, out):
        """out [m, H] = the sum over the ranks of their rows [rank * m, (rank + 1) * m) of part [world * m, H] (BF16,
        contiguous) -> out, each element summed in f32 in rank order and rounded once at every size (the ag_rs
        layer's batches whose sum no kernel fuses): the custom reduce-scatter wherever its ``should_custom_rs``
        accepts ``part``, else an RCCL all-to-all of the ranks' rows and the sum on this rank. ``last_rs`` names the
        collective ("custom_reduce_scatter" / "rccl_all_to_all").
        """
        if self.ca is not None and self.ca.should_custom_rs(part, 0):
            self.ca.custom_reduce_scatter(part, out, 0)
            self.last_rs = "custom_reduce_scatter"
            return out
        m = out.shape[0]
        rows = torch.empty_like(part)
        dist.all_to_all_single(rows, part, group=self.group)
        acc = rows[:m].float()
        for s in range(1, self.world):
            acc += rows[s * m : (s + 1) * m].float()
        out.copy_(acc)
        self.last_rs = "rccl_all_to_all"
        return out

    def close(self):
        """Collective: no peer may still read this rank's buffers when they are freed."""
        if self.ca is not None:
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.cpu_group)
            self.ca.close()
            self.ca = None
        if self._own_cpu_group is not None:
            dist.destroy_process_group(self._own_cpu_group)
            self._own_cpu_group = None


_COMMS: dict = {}


def acquire(group, cpu_group, device):
    """(key, the ``Comm`` of (``group``, ``cpu_group``, ``device``)) with one more reference (``release``); if there
    is none, creates it (collective)."""
    key = (id(group), id(cpu_group), device.index)
    comm = _COMMS.get(key)
    if comm is None:
        comm = _COMMS[key] = Comm(group, cpu_group, device)
    comm.refs += 1
    return key, comm


def release(key):
    """Drops a reference of ``acquire``; the last one closes the communicator (collective) and drops it from the
    registry."""
    comm = _COMMS.get(key)
    if comm is None:
        return
    comm.refs -= 1
    if comm.refs <= 0:
        comm.close()
        del _COMMS[key]
