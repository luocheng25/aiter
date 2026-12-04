# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kernel-driven SDMA copies: a user-mode SDMA queue (KFD ioctl) whose packets a kernel writes and submits.
Design: kernels.md, 3.5 E (token chunks + SDMA)."""

import ctypes
import fcntl
import os
import struct

import flydsl.expr as fx
import torch
from flydsl.expr import rocdl

from .common_tp import (
    _DROP,
    SYS,
    _ld64,
    _load,
    _loop,
    _rsrc,
    _uniform,
)
from .common_tp import _store as _raw_store

RING_BYTES = 1 << 16
PAGE_BYTES = 4096
WPTR, RPTR, DONE = 0, 64, 128
NOP = 0
XGMI_ENGINES = (2, 4, 6)  # odd ids are fused off on MI308X: their doorbell hangs
DESC_BYTES = 32
DESC_ROWS = len(XGMI_ENGINES)


def _i32(v):
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >> 31 else v


def _lo(a):
    return _i32(a) if isinstance(a, int) else fx.Int32(fx.Int64(a))


def _hi(a):
    return _i32(a >> 32) if isinstance(a, int) else fx.Int32(fx.Int64(a) >> 32)


def poll(addr, value, mask=0xFFFFFFFF):
    """POLL_REGMEM: wait until *addr & mask == value, no retry limit; 6 dwords."""
    header = 8 | (3 << 28) | (1 << 31)
    return [
        _i32(header),
        _lo(addr),
        _hi(addr),
        value,
        _i32(mask),
        4 | (0xFFF << 16),
    ]


def copy2d(src, dst, pitch, width, rows):
    """COPY_LINEAR_SUBWIN_LARGE: rows (>= 1) rows of width bytes, pitch bytes apart in src and dst; 20 dwords."""
    pm1 = fx.Int32(pitch) - 1
    return [
        1 | (36 << 8),
        _lo(src),
        _hi(src),
        0,
        0,
        0,
        pm1,
        0,
        0,
        _lo(dst),
        _hi(dst),
        0,
        0,
        0,
        pm1,
        0,
        0,
        fx.Int32(width) - 1,
        fx.Int32(rows) - 1,
        0,
    ]


def fence(addr, value):
    """FENCE: store value at addr once the previous packets are complete; 4 dwords."""
    return [5, _lo(addr), _hi(addr), value]


def select(cond, words, other):
    assert len(words) == len(other)
    return [cond.select(fx.Int32(a), fx.Int32(b)) for a, b in zip(words, other)]


def nops(n):
    return [NOP] * n


def place(wptr, nbytes):
    """(ring offset, NOP padding, new write pointer) of an nbytes submission (64-byte multiple, <= RING_BYTES // 2)."""
    start = fx.Int32(wptr) & (RING_BYTES - 1)
    wraps = (start + nbytes) > RING_BYTES
    pad = wraps.select(RING_BYTES - start, fx.Int32(0))
    return wraps.select(fx.Int32(0), start), pad, wptr + fx.Int64(pad + nbytes)


def _store(rsrc, words, voffset):
    _raw_store(rsrc, [fx.Uint32(fx.Int32(w)) for w in words], voffset, SYS)


def _w64(v):
    v = fx.Int64(v)
    return [fx.Int32(v), fx.Int32(v >> 32)]


class Ring:
    """One wave's view of the queue whose SdmaQueues.desc row 0 is at desc."""

    def __init__(self, desc, lane):
        table = _rsrc(desc, DESC_ROWS * DESC_BYTES)
        self.ring_address = _ld64(table, 0)
        self.page_address = _ld64(table, 8)
        self.ring = _rsrc(self.ring_address, RING_BYTES)
        self.page = _rsrc(self.page_address, PAGE_BYTES)
        self.bell = _rsrc(_ld64(table, 16), 8)
        self.done_address = self.page_address + DONE
        self.lane = lane

    def wptr(self):
        return _ld64(self.page, WPTR, SYS)

    def done(self):
        return fx.Int32(_uniform(_load(self.page, DONE, 0, 1, aux=SYS)[0]))

    def pad(self, wptr, pad):
        start = fx.Int32(wptr) & (RING_BYTES - 1)
        _loop(
            self.lane,
            pad >> 4,
            64,
            lambda i: _store(self.ring, nops(4), start + i * 16),
        )

    def store(self, offset, words, live=None):
        assert len(words) % 4 == 0, len(words)
        for i in range(0, len(words), 4):
            at = offset + 4 * i
            _store(
                self.ring,
                words[i : i + 4],
                at if live is None else live.select(at, fx.Int32(_DROP)),
            )

    def commit(self, new_wptr):
        first = self.lane == 0
        # Release to the engine: packets, write pointer, doorbell, each after vmcnt(0), all system scope.
        rocdl.s_waitcnt(vmcnt=0)
        _store(self.page, _w64(new_wptr), first.select(fx.Int32(WPTR), fx.Int32(_DROP)))
        rocdl.s_waitcnt(vmcnt=0)
        _store(self.bell, _w64(new_wptr), first.select(fx.Int32(0), fx.Int32(_DROP)))
        rocdl.s_waitcnt(vmcnt=0)


_KFD_CREATE_QUEUE = (3 << 30) | (96 << 16) | (0x4B << 8) | 0x02
_KFD_DESTROY_QUEUE = (3 << 30) | (8 << 16) | (0x4B << 8) | 0x03
_CQ_FMT = "<QQQQIIIIIIQQQIIII"
_QUEUE_TYPE_SDMA_BY_ENG_ID = 4
_TOPOLOGY = "/sys/class/kfd/kfd/topology/nodes"
_POOL_EXECUTABLE, _POOL_UNCACHED = 1 << 2, 1 << 3
_AGENT_INFO_DEVICE, _AGENT_INFO_BDFID, _AGENT_INFO_DOMAIN = 17, 0xA006, 0xA00F

_AGENT_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p)
_POOL_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p)
_LIBS = {}


def _runtime(name, sonames):
    # The runtime torch already loaded (RTLD_NOLOAD): a second copy would be another runtime.
    lib = _LIBS.get(name)
    if lib is None:
        for soname in sonames:
            try:
                lib = ctypes.CDLL(soname, mode=os.RTLD_NOLOAD)
                break
            except OSError:
                continue
        if lib is None:
            raise RuntimeError(
                f"SDMA queues: {name} runtime not loaded in this process"
            )
        _LIBS[name] = lib
    return lib


def _hip():
    return _runtime("hip", ("libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"))


def _hsa():
    hsa = _runtime("hsa", ("libhsa-runtime64.so.1", "libhsa-runtime64.so"))
    if getattr(hsa, "_sdma_typed", False):
        return hsa
    hsa._sdma_typed = True
    hsa.hsa_iterate_agents.argtypes = [_AGENT_CB, ctypes.c_void_p]
    hsa.hsa_agent_get_info.argtypes = [ctypes.c_uint64, ctypes.c_int, ctypes.c_void_p]
    hsa.hsa_amd_agent_iterate_memory_pools.argtypes = [
        ctypes.c_uint64,
        _POOL_CB,
        ctypes.c_void_p,
    ]
    hsa.hsa_amd_memory_pool_get_info.argtypes = [
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    hsa.hsa_amd_memory_pool_allocate.argtypes = [
        ctypes.c_uint64,
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    hsa.hsa_amd_memory_pool_free.argtypes = [ctypes.c_void_p]
    hsa.hsa_amd_memory_fill.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_size_t,
    ]
    return hsa


def _check_hsa(what, status):
    if status != 0:
        raise RuntimeError(f"SDMA queues: {what} failed (hsa_status {status:#x})")


def _kfd_fd():
    for name in os.listdir("/proc/self/fd"):
        try:
            if os.readlink(f"/proc/self/fd/{name}") == "/dev/kfd":
                return int(name)
        except OSError:
            continue
    raise RuntimeError("SDMA queues: no /dev/kfd descriptor in this process")


def _bdf(index):
    buf = ctypes.create_string_buffer(64)
    hip = _hip()
    hip.hipDeviceGetPCIBusId.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    if hip.hipDeviceGetPCIBusId(buf, 64, index) != 0:
        raise RuntimeError(f"SDMA queues: hipDeviceGetPCIBusId({index}) failed")
    dom, bus, rest = buf.value.decode().split(":")
    dev, fn = rest.split(".")
    return int(dom, 16), (int(bus, 16) << 8) | (int(dev, 16) << 3) | int(fn, 16)


def _kfd_node(key):
    for n in os.listdir(_TOPOLOGY):
        try:
            with open(f"{_TOPOLOGY}/{n}/gpu_id") as f:
                gpu_id = int(f.read().strip() or 0)
            props = {}
            with open(f"{_TOPOLOGY}/{n}/properties") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) == 2:
                        props[parts[0]] = int(parts[1])
        except (OSError, ValueError):
            continue
        if gpu_id and (props.get("domain", 0), props.get("location_id")) == key:
            return gpu_id, props.get("num_sdma_xgmi_engines", 0)
    raise RuntimeError(f"SDMA queues: no KFD node at PCI location {key}")


def _props(path):
    props = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2:
                props[parts[0]] = int(parts[1])
    return props


def recommended(gpu_id, peer_gpu_id):
    nodes = {}
    for n in os.listdir(_TOPOLOGY):
        try:
            with open(f"{_TOPOLOGY}/{n}/gpu_id") as f:
                nodes[int(f.read().strip() or 0)] = n
        except (OSError, ValueError):
            continue
    src, dst = nodes.get(gpu_id), nodes.get(peer_gpu_id)
    if not gpu_id or src is None or dst is None:
        return frozenset()
    links = f"{_TOPOLOGY}/{src}/io_links"
    for link in sorted(os.listdir(links)):
        try:
            props = _props(f"{links}/{link}/properties")
        except (OSError, ValueError):
            continue
        if str(props.get("node_to")) == dst:
            mask = props.get("recommended_sdma_engine_id_mask", 0)
            return frozenset(e & ~1 for e in range(2, 8) if mask >> e & 1)
    return frozenset()


def push_engine(gpu_id, peer_gpu_id):
    """Engine of the pushes into peer_gpu_id's memory: the first XGMI_ENGINES one KFD recommends, else the first."""
    rec = recommended(gpu_id, peer_gpu_id)
    return next((e for e in XGMI_ENGINES if e in rec), XGMI_ENGINES[0])


def kfd_gpu_id(device):
    return _kfd_node(_bdf(device.index))[0]


def _agent_pool(key):
    hsa, agents, pools = _hsa(), [], []

    def visit_agent(agent, _data):
        kind, bdf, dom = ctypes.c_uint32(), ctypes.c_uint32(), ctypes.c_uint32()
        if (
            hsa.hsa_agent_get_info(agent, _AGENT_INFO_DEVICE, ctypes.byref(kind)) == 0
            and kind.value == 1
        ):
            hsa.hsa_agent_get_info(agent, _AGENT_INFO_BDFID, ctypes.byref(bdf))
            hsa.hsa_agent_get_info(agent, _AGENT_INFO_DOMAIN, ctypes.byref(dom))
            if (dom.value, bdf.value) == key:
                agents.append(agent)
        return 0

    def visit_pool(pool, _data):
        segment, flags, alloc = ctypes.c_uint32(), ctypes.c_uint32(), ctypes.c_bool()
        hsa.hsa_amd_memory_pool_get_info(pool, 0, ctypes.byref(segment))
        hsa.hsa_amd_memory_pool_get_info(pool, 1, ctypes.byref(flags))
        hsa.hsa_amd_memory_pool_get_info(pool, 5, ctypes.byref(alloc))
        # Global segment, coarse-grained, allocatable.
        if segment.value == 0 and flags.value & 4 and alloc.value:
            pools.append(pool)
        return 0

    agent_cb, pool_cb = _AGENT_CB(visit_agent), _POOL_CB(visit_pool)
    _check_hsa("hsa_iterate_agents", hsa.hsa_iterate_agents(agent_cb, None))
    if not agents:
        raise RuntimeError(f"SDMA queues: no HSA agent at PCI location {key}")
    _check_hsa(
        "hsa_amd_agent_iterate_memory_pools",
        hsa.hsa_amd_agent_iterate_memory_pools(agents[0], pool_cb, None),
    )
    if not pools:
        raise RuntimeError("SDMA queues: no coarse-grained VRAM pool")
    return agents[0], pools[0]


def _mapping_at(offset):
    with open("/proc/self/maps") as f:
        for line in f:
            parts = line.split()
            if (
                len(parts) >= 6
                and parts[5] == "/dev/kfd"
                and int(parts[2], 16) == offset
            ):
                return int(parts[0].split("-")[0], 16)
    return 0


class _Queue:
    def __init__(self, kfd, gpu_id, pool, engine):
        hsa = _hsa()
        self.kfd, self.engine, self.ring, self.page, self.qid = (
            kfd,
            engine,
            None,
            None,
            None,
        )
        try:
            self.ring = self._alloc(hsa, pool, RING_BYTES)
            self.page = self._alloc(hsa, pool, PAGE_BYTES)
            args = bytearray(
                struct.pack(
                    _CQ_FMT,
                    self.ring,
                    self.page + WPTR,
                    self.page + RPTR,
                    0,
                    RING_BYTES,
                    gpu_id,
                    _QUEUE_TYPE_SDMA_BY_ENG_ID,
                    100,
                    15,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    engine,
                    0,
                )
            )
            fcntl.ioctl(kfd, _KFD_CREATE_QUEUE, args, True)
            fields = struct.unpack(_CQ_FMT, args)
            self.qid = fields[9]
            offset = fields[3]
            frame = _mapping_at(offset & ~0x1FFF)
            if not frame:
                raise RuntimeError(
                    f"SDMA queues: doorbell page {offset & ~0x1FFF:#x} not mapped (no ROCr queue on the device yet)"
                )
            self.doorbell = frame + (offset & 0x1FFF)
        except Exception:
            self.destroy()
            raise

    @staticmethod
    def _alloc(hsa, pool, nbytes):
        ptr = ctypes.c_void_p()
        _check_hsa(
            "hsa_amd_memory_pool_allocate",
            hsa.hsa_amd_memory_pool_allocate(
                pool, nbytes, _POOL_EXECUTABLE | _POOL_UNCACHED, ctypes.byref(ptr)
            ),
        )
        _check_hsa("hsa_amd_memory_fill", hsa.hsa_amd_memory_fill(ptr, 0, nbytes // 4))
        return ptr.value

    def destroy(self):
        hsa = _hsa()
        if self.qid is not None:
            fcntl.ioctl(
                self.kfd,
                _KFD_DESTROY_QUEUE,
                bytearray(struct.pack("<II", self.qid, 0)),
                True,
            )
            self.qid = None
        for name in ("ring", "page"):
            ptr = getattr(self, name)
            if ptr:
                hsa.hsa_amd_memory_pool_free(ctypes.c_void_p(ptr))
                setattr(self, name, None)


class SdmaQueues:
    """User-mode SDMA queue of CUDA device device on engine; its doorbell page is ROCr's, so the device must have run a
    kernel. desc int64 [DESC_ROWS, 4] on the device, row 0 = (ring, pointer page, doorbell, 0). One kernel at a time
    writes it, each sequence from an idle queue; recreate / close only while unused."""

    def __init__(self, device, engine):
        self.device, self.engine = device, engine
        key = _bdf(device.index)
        self.gpu_id, xgmi = _kfd_node(key)
        if engine not in XGMI_ENGINES or engine >= 2 + xgmi:
            raise RuntimeError(
                f"SDMA queues: engine {engine} is not an xGMI engine (2 .. {1 + xgmi})"
            )
        _, self.pool = _agent_pool(key)
        self.kfd = _kfd_fd()
        self.queue = None
        self.desc = torch.zeros(
            DESC_ROWS, DESC_BYTES // 8, dtype=torch.int64, device=device
        )
        self._create()

    def _create(self):
        q = self.queue = _Queue(self.kfd, self.gpu_id, self.pool, self.engine)
        self.desc[0].copy_(
            torch.tensor([q.ring, q.page, q.doorbell, 0], dtype=torch.int64)
        )
        torch.cuda.synchronize(self.device)

    def recreate(self):
        """A fresh, empty queue rewritten into desc in place: captured CUDA graphs stay valid."""
        self.close()
        self._create()

    def close(self):
        queue, self.queue = self.queue, None
        if queue is not None:
            queue.destroy()


_SHARED: dict = {}


def acquire(device, engine):
    """The SdmaQueues of CUDA device device on engine, shared by the callers (release)."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (index, engine)
    entry = _SHARED.get(key)
    if entry is None:
        entry = _SHARED[key] = [SdmaQueues(torch.device("cuda", index), engine), 0]
    entry[1] += 1
    return entry[0]


def release(queues):
    """Drops a reference of acquire; the last one destroys the queue (no kernel may use it any more)."""
    for key, entry in list(_SHARED.items()):
        if entry[0] is queues:
            entry[1] -= 1
            if entry[1] == 0:
                del _SHARED[key]
                queues.close()
            return
