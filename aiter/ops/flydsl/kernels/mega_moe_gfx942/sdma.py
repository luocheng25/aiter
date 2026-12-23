# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""SDMA queues fed by kernels: a KFD user-mode queue per peer, on the copy engine KFD
recommends for the xGMI link to it. A kernel writes the packets (POLL: wait until a
count in memory has a value; COPY; FENCE: write a word once everything before it landed)
and rings the doorbell, so a copy starts when its rows are ready, beside the GEMMs and
without the host. MORI's queues (mega_moe_tp's) take puts and signals only: no packet
that waits for a count, and no public access to the ring.

A queue has a ring of RING_BYTES, one packet per 32-byte slot (the rest NOPs), and a
page with its write pointer (WPTR), the engine's read pointer (RPTR) and DONE, where the
last FENCE of a call's packets writes the low dword of the write pointer past them: the
queue is idle once DONE equals it. Both are uncached memory of the queue's GPU.
"""

import ctypes
import fcntl
import os
import weakref

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import rocdl
from flydsl.expr.typing import Vector as Vec

from ..communication_ops_utils import load_i64_acquire, load_i64_global, memrealtime
from .atomic import _sys_load_at
from .hw import CM_SYS, _sleep, _u, kernel_launcher
from .mem import _store, buffer_rsrc_at, raw_store

RING_BYTES, PAGE_BYTES = 1 << 16, 4096
WPTR, RPTR, DONE = 0, 64, 128  # byte offsets in the page
SLOT = 32
COPY_BYTES = 1 << 22  # per COPY packet (its count field)
_DROP = 0x7FFFFF00  # past every buffer resource here: the store is dropped


# ---- packets (i32 words) -------------------------------------------------------------


def _lo(address):
    return fx.Int32(fx.Int64(address))


def _hi(address):
    return fx.Int32(fx.Int64(address) >> 32)


def copy_packet(src, dst, num_bytes):
    """COPY_LINEAR of ``num_bytes`` (1 .. COPY_BYTES)."""
    return [1, fx.Int32(num_bytes) - 1, 0, _lo(src), _hi(src), _lo(dst), _hi(dst)]


def fence_packet(address, value):
    """The i32 at ``address`` = value, once every packet before it completed."""
    return [5, _lo(address), _hi(address), value]


def poll_packet(address, value):
    """POLL_REGMEM: the queue goes on once the i32 at ``address`` equals ``value``."""
    # op 8, function 3 (==), memory; retried forever, every 4 cycles
    header = (8 | 3 << 28 | 1 << 31) - (1 << 32)
    return [header, _lo(address), _hi(address), value, -1, 4 | 0xFFF << 16]


def put_packet(ring, at, words):
    """A packet into the slot at byte offset ``at`` (per lane) of the ring."""
    words = [fx.Int32(w) for w in words + [0] * (8 - len(words))]
    for i in range(0, 8, 4):
        half = Vec.from_elements(words[i : i + 4], fx.Int32)
        raw_store(half.ir_value(), ring, at + i * 4, aux=CM_SYS)


def copy_packets(num_bytes):
    """COPY packets of an i64 byte count."""
    return fx.Int32((num_bytes + (COPY_BYTES - 1)) >> (COPY_BYTES.bit_length() - 1))


@flyc.jit
def put_copies(ring, at, src, dst, num_bytes):
    """The COPY packets of ``num_bytes`` (i64), a slot each from byte offset ``at``."""
    for c in range(0, copy_packets(num_bytes), 1):
        moved = fx.Int64(fx.Int32(c)) * COPY_BYTES
        left = num_bytes - moved
        size = (left < COPY_BYTES).select(left, fx.Int64(COPY_BYTES))
        put_packet(
            ring, at + fx.Int32(c) * SLOT, copy_packet(src + moved, dst + moved, size)
        )


# ---- a queue in a kernel -------------------------------------------------------------


def open_queue(table, k):
    """(ring, page, doorbell, DONE's address, write pointer) of queue ``k`` (wave
    uniform) of ``table`` (``SdmaQueues.table``): buffer resources, i64 values."""
    row = table + fx.Int64(k) * 32
    ring, page, bell = (load_i64_global(row + 8 * i) for i in range(3))
    return (
        buffer_rsrc_at(ring, RING_BYTES),
        buffer_rsrc_at(page, PAGE_BYTES),
        buffer_rsrc_at(bell, 8),
        page + DONE,
        fx.Int64(load_i64_acquire(page + WPTR)),
    )


@flyc.jit
def reserve(ring, wptr, slots, lane):
    """Room for ``slots`` slots (wave uniform) past ``wptr`` -> (their byte offset in the
    ring, the write pointer past them). They do not wrap: NOPs fill the ring's end if it
    is too short, and a last slot an odd count leaves (submissions stay 64-byte
    aligned)."""
    num_bytes = ((slots + 1) & -2) * SLOT
    head = fx.Int32(wptr) & (RING_BYTES - 1)
    wraps = head + num_bytes > RING_BYTES
    skip = wraps.select(RING_BYTES - head, fx.Int32(0))
    start = wraps.select(fx.Int32(0), head)
    nop = Vec.filled(4, 0, fx.Int32).ir_value()
    for i in range(lane, skip >> 4, 64):
        raw_store(nop, ring, head + fx.Int32(i) * 16, aux=CM_SYS)
    if (lane == 0) & ((slots & 1) != 0):
        put_packet(ring, start + slots * SLOT, [0])
    return start, wptr + fx.Int64(skip + num_bytes)


def submit(page, bell, wptr, lane):
    """Publish the packets up to ``wptr``: the write pointer, then the doorbell (lane 0),
    each after the stores before it landed."""
    value = Vec.from_elements([_lo(wptr), _hi(wptr)], fx.Int32).ir_value()
    for rsrc, offset in ((page, WPTR), (bell, 0)):
        rocdl.s_waitcnt(vmcnt=0)
        at = (lane == 0).select(fx.Int32(offset), fx.Int32(_DROP))
        raw_store(value, rsrc, at, aux=CM_SYS)
    rocdl.s_waitcnt(vmcnt=0)


def compile_read_peers(NPES):
    """out[p] = the i32 rank p holds at ``tab[p]`` (its address here)."""

    def sdma_read_peers_kernel(pPeers: fx.Pointer, pOut: fx.Pointer):
        lane = fx.Int32(fx.thread_idx.x)
        if lane < NPES:
            peer = load_i64_global(fx.Int64(fx.ptrtoint(pPeers)) + fx.Int64(lane) * 8)
            _store(pOut, lane, _sys_load_at(peer))

    return kernel_launcher(sdma_read_peers_kernel, threads=64, grid=1)


def compile_queue_check(queues):
    """ok[k] = 1 if queue k ran a FENCE within a second (100 MHz ticks): KFD takes a
    queue on an engine that never runs it, and every later wait is unbounded."""

    def sdma_queue_check_kernel(pQueues: fx.Pointer, pOk: fx.Pointer):
        tid = fx.Int32(fx.thread_idx.x)
        lane, k = tid % 64, _u(tid // 64)
        ring, page, bell, done, wptr = open_queue(fx.Int64(fx.ptrtoint(pQueues)), k)
        at, end = reserve(ring, wptr, fx.Int32(1), lane)
        if lane == 0:
            put_packet(ring, at, fence_packet(done, _lo(end)))
        submit(page, bell, end, lane)
        start = memrealtime()
        waited = fx.Int64(0)
        while (_sys_load_at(done) != _lo(end)) & (waited < 100_000_000):
            _sleep(2)
            waited = memrealtime() - start
        if lane == 0:
            ok = (_sys_load_at(done) == _lo(end)).select(fx.Int32(1), fx.Int32(0))
            _store(pOk, k, ok)

    return kernel_launcher(sdma_queue_check_kernel, threads=64 * queues, grid=1)


# ---- host ----------------------------------------------------------------------------


class _PointerInfo(ctypes.Structure):
    """hsa_amd_pointer_info_t, up to the agent that owns the memory."""

    _fields_ = [("size", ctypes.c_uint32), ("type", ctypes.c_uint32)]
    _fields_ += [
        (n, ctypes.c_uint64) for n in ("agent_base", "host_base", "bytes", "user")
    ]
    _fields_ += [("agent", ctypes.c_uint64)]


class _UncachedMemory:
    """Uncached memory of ``device`` from the HSA runtime this process runs on, an own
    mapping per allocation: KFD takes a queue's ring and page only at the start of a
    mapping of their size, and HIP cuts small allocations out of a larger one."""

    def __init__(self, device):
        for name in ("libhsa-runtime64.so.1", "libhsa-runtime64.so"):
            try:
                self.hsa = ctypes.CDLL(name, mode=os.RTLD_NOLOAD)
                break
            except OSError:
                continue
        else:
            raise RuntimeError("SDMA queues: the HSA runtime is not loaded")
        # the device's agent owns the memory of a tensor there
        info = _PointerInfo(size=ctypes.sizeof(_PointerInfo))
        here = torch.zeros(1, device=device)
        self._call(
            "hsa_amd_pointer_info",
            ctypes.c_void_p(here.data_ptr()),
            ctypes.byref(info),
            None,
            None,
            None,
        )
        pools = []

        @ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p)
        def visit(pool, _):
            # segment, global flags, runtime allocation allowed
            values = []
            for attribute in (0, 1, 5):
                v = ctypes.c_uint32(0)
                self._call(
                    "hsa_amd_memory_pool_get_info",
                    ctypes.c_uint64(pool),
                    attribute,
                    ctypes.byref(v),
                )
                values.append(v.value)
            segment, flags, can_allocate = values
            if segment == 0 and flags & 4 and can_allocate:  # global, coarse-grained
                pools.append(pool)
            return 0

        self._call(
            "hsa_amd_agent_iterate_memory_pools",
            ctypes.c_uint64(info.agent),
            visit,
            None,
        )
        if not pools:
            raise RuntimeError(f"SDMA queues: no memory pool of {device}")
        self.pool = pools[0]

    def _call(self, name, *args):
        status = getattr(self.hsa, name)(*args)
        if status != 0:
            raise RuntimeError(f"SDMA queues: {name} failed (status {status:#x})")

    def alloc(self, num_bytes):
        address = ctypes.c_void_p()
        self._call(
            "hsa_amd_memory_pool_allocate",
            ctypes.c_uint64(self.pool),
            ctypes.c_size_t(num_bytes),
            ctypes.c_uint32(1 << 3),  # HSA_AMD_MEMORY_POOL_UNCACHED_FLAG
            ctypes.byref(address),
        )
        self._call(
            "hsa_amd_memory_fill",
            address,
            ctypes.c_uint32(0),
            ctypes.c_size_t(num_bytes // 4),
        )
        return address.value

    def free(self, address):
        self._call("hsa_amd_memory_pool_free", ctypes.c_void_p(address))


class _CreateQueue(ctypes.Structure):
    """struct kfd_ioctl_create_queue_args."""

    _fields_ = [
        (n, ctypes.c_uint64) for n in ("ring", "wptr", "rptr", "doorbell_offset")
    ]
    _fields_ += [
        (n, ctypes.c_uint32)
        for n in ("ring_size", "gpu_id", "type", "percentage", "priority", "queue_id")
    ]
    _fields_ += [(n, ctypes.c_uint64) for n in ("eop", "eop_size", "save")]
    _fields_ += [
        (n, ctypes.c_uint32) for n in ("save_size", "ctl_stack", "engine", "pad")
    ]


def _iowr(number, size):
    return 3 << 30 | size << 16 | ord("K") << 8 | number


_CREATE_QUEUE = _iowr(0x02, ctypes.sizeof(_CreateQueue))
_DESTROY_QUEUE = _iowr(0x03, 8)
_SDMA_BY_ENGINE = 4  # KFD_IOC_QUEUE_TYPE_SDMA_BY_ENG_ID


def _kfd_fd():
    """This process's /dev/kfd descriptor (ROCr's)."""
    for name in os.listdir("/proc/self/fd"):
        try:
            if os.readlink(f"/proc/self/fd/{name}") == "/dev/kfd":
                return int(name)
        except OSError:
            continue
    raise RuntimeError("SDMA queues: this process has not opened /dev/kfd")


def _doorbell(offset):
    """The address of the doorbell at the /dev/kfd ``offset``: ROCr mapped the
    device's doorbell page with its first queue."""
    page = offset & ~0x1FFF
    with open("/proc/self/maps") as f:
        for line in f:
            parts = line.split()
            if parts[-1] == "/dev/kfd" and int(parts[2], 16) == page:
                return int(parts[0].split("-")[0], 16) + (offset & 0x1FFF)
    raise RuntimeError("SDMA queues: the device's doorbell page is not mapped")


def topology_node(device):
    """The KFD topology node of ``device``."""
    from ...comm_collectives_host_shared import kfd_node_of_device

    node = kfd_node_of_device(device.index)
    if node is None:
        raise RuntimeError(f"SDMA queues: no KFD topology node for {device}")
    return node


def link_engines(node, peers):
    """The SDMA engine KFD recommends for the link from ``node`` to each of ``peers``
    (topology nodes). No other: on MI300X an engine outside every recommendation takes a
    queue and never runs it."""
    from ...comm_collectives_host_shared import kfd_links

    masks = {}
    for src, dst, props in kfd_links():
        if src == node:
            mask = props.get("recommended_sdma_engine_id_mask", 0)
            masks[dst] = masks.get(dst, 0) | mask
    engines = []
    for peer in peers:
        free = [
            e for e in range(32) if masks.get(peer, 0) >> e & 1 and e not in engines
        ]
        if not free:
            raise RuntimeError(
                f"SDMA queues: KFD recommends no free engine for the link from node "
                f"{node} to {peer} (recommended_sdma_engine_id_mask: {masks})"
            )
        engines.append(free[0])
    return engines


def _destroy(device, kfd, memory, queues):
    torch.cuda.synchronize(device)
    for queue_id, *buffers in queues:
        args = (ctypes.c_uint32 * 2)(queue_id, 0)
        fcntl.ioctl(kfd, _DESTROY_QUEUE, args, True)
        for address in buffers:
            memory.free(address)


class SdmaQueues:
    """A queue of ``device`` on each of ``engines``; ``table``: int64 [queues][4], a
    queue's ring, page and doorbell addresses (``open_queue``). They go with the
    instance, whose calls have ended by then. A kernel must have run on the device
    before."""

    def __init__(self, device, engines):
        from ...comm_collectives_host_shared import _KFD_NODES

        gpu_id = int((_KFD_NODES / f"{topology_node(device)}/gpu_id").read_text())
        kfd, memory, rows, queues = _kfd_fd(), _UncachedMemory(device), [], []
        free = weakref.finalize(self, _destroy, device, kfd, memory, queues)
        free.atexit = False  # at exit KFD drops the process's queues itself
        for engine in engines:
            ring, page = memory.alloc(RING_BYTES), memory.alloc(PAGE_BYTES)
            args = _CreateQueue(
                ring=ring,
                wptr=page + WPTR,
                rptr=page + RPTR,
                ring_size=RING_BYTES,
                gpu_id=gpu_id,
                type=_SDMA_BY_ENGINE,
                percentage=100,
                priority=15,
                engine=engine,
            )
            try:
                fcntl.ioctl(kfd, _CREATE_QUEUE, args, True)
            except OSError as err:
                raise RuntimeError(
                    f"SDMA queues: KFD made no queue on engine {engine}: {err}"
                ) from err
            queues.append((args.queue_id, ring, page))
            rows.append([ring, page, _doorbell(args.doorbell_offset), 0])
        self.table = torch.tensor(rows, dtype=torch.int64, device=device)
