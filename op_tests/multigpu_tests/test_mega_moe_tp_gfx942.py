# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""MegaMoeTPGfx942 on gfx942: tests (pytest; -m basic: the fast subset; fixed inputs, a golden row per checked output
in $MF_GOLDEN_OUT) and benchmark (python <file> [--cases ...]; $MF_CASES, $MF_SEED, $MF_REFS: the last section)."""

import argparse
import collections
import copy
import dataclasses
import hashlib
import importlib
import importlib.abc
import importlib.util
import itertools
import json
import multiprocessing
import os
import queue
import re
import resource
import socket
import statistics
import sys
import time
import traceback
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

SEED = int(os.environ.get("MF_SEED", "0"))
Shape = collections.namedtuple("Shape", "world H E topk I mode ds blocks", defaults=[0])
SHAPES = {
    "tp2": Shape(2, 2560, 513, 11, 320, "ar", False),
    "tp4": Shape(4, 2560, 513, 11, 160, "ar", False),
    "ds_layer_tp4": Shape(4, 5120, 384, 6, 576, "ar", True),
    "mtp_layer_tp4": Shape(4, 5120, 128, 3, 576, "ar", True, 32),
    "ds_dp4": Shape(4, 5120, 384, 6, 576, "ag_rs", True),
    "mtp_dp4": Shape(4, 5120, 128, 3, 576, "ag_rs", True, 32),
    "pro_layer_tp8": Shape(8, 7168, 384, 6, 384, "ar", True, 128),
    "pro_dp8": Shape(8, 7168, 384, 6, 384, "ag_rs", True, 128),
}
SHAPE_INDEX = {name: i for i, name in enumerate(SHAPES)}
WEIGHTS_OF = {"ds_dp4": "ds_layer_tp4", "mtp_dp4": "mtp_layer_tp4", "pro_dp8": "pro_layer_tp8"}
DP_OF = {ar: dp for dp, ar in WEIGHTS_OF.items()}
AR_TOKENS = {"ds_layer_tp4": 256, "mtp_layer_tp4": 8192, "pro_layer_tp8": 256}
LIMIT, ROUTED_SCALING = 10.0, 1.5
MAX_TOKENS, POOL_MIN, POOL_MAX = 1 << 15, 4, 8
FP8_MAX, FP8_OCP_MAX = 240.0, 448.0
CALC_DIFF_MAX, MAX_ERR_RATIO = 1e-3, 0.045
E2M1 = [s * v for s in (1.0, -1.0) for v in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)]
START_TIMEOUT, JOB_TIMEOUT, GRACE = 300, 900, 30
WARMUP, ITERS, GROUPS = 3, 30, 4
FLUSH_BYTES, IDLE_US = 512 << 20, 200
DEFAULT_GROUPS, LATER = ("mtp_layer_tp4", "pro_layer_tp8"), ("mtp_layer_tp4", "mtp_dp4", "pro_dp8")
PARTS = {"DAR": "a8w4_decode_ar>shared_mixed", "DRS": "a8w4_decode_rs>shared_mixed"} | {
    f"HAR{b}": f"a8w4_stream_prep>a8w4_gateup_stream_h_ar_bm{b}_sh_q>a8w4_down_stream_h_ar_bm{b}_sh>"
    "a8w4_hsplit_cat_lamport" for b in (16, 32, 64)} | {
    f"WS{b}": f"a8w4_quant_ag_stream{h}_sort_det>a8w4_gateup_stream_h_rs_bm{b}_sh{a}_q>a8w4_down_stream_h_rs_bm{b}"
    "_sh_g128>a8w4_route_sum_h_s>a8w4_sum_push>a8w4_hsplit_y_s" for b, h, a in ((16, "", ""), (32, "", ""),
                                                                                (64, "_head", "_ag"))} | {
    "WP": "a8w4_row_quant_fp8>a8w4_xag_order>a8w4_xag_sdma>a8w4_quant_ag_pq_head>shared_local_fork>"
    "shared_local_gemm_gateup>shared_local_mid>a8w4_stream_sort_det_count>a8w4_stream_sort_det>a8w4_midag_sdma>"
    "a8w4_gateup_lm128_rs_g128>a8w4_lm_tiles>shared_local_after>shared_local_gemm_down"} | {
    k + "4" * (lm == 256): f"a8w4_down_lm{lm}_rs_bn256_{c}>a8w4_route_sum_h_wt_rs_c0>a8w4_sum_push>a8w4_down_lm{lm}"
    f"_rs_bn{cb}_{c1}>a8w4_route_sum_h_wt_rs_c{c0}>a8w4_sum_push_g1>shared_join>a8w4_hsplit_y>hsplit_y"
    for k, cb, c, c1, c0 in (("WPD", 128, "c03", "c61", 768), ("WFD", 256, "c04", "c41", 1024)) for lm in (128, 256)}
ROWS = """
ds_layer_tp4   1:bg:DAR 7:bglz:DAR 13:g:DAR 37:bglz:HAR16 101:bg:HAR32 201::HAR32 611::HAR32 1500:bg:HAR64
ds_layer_tp4   2817:bg:HAR64.HAR64 8192:b:HAR64.HAR64.HAR64
ds_dp4         3:bgdz:DRS 11:bgz:WS16 37:b:WS32 250:G3:WS32 701:bgz:WS64 2049:bG701z:WP.WFD 4097:bz:WP.WFD4
mtp_layer_tp4  1:b:DAR 7:blz:DAR 29:bglz:HAR16 61::HAR32 201::HAR32 333::HAR32 1195::HAR64 4096::HAR64
mtp_layer_tp4  4097:g:HAR64.HAR64
mtp_dp4        3:bgdz:DRS 23::WS16 37::WS16 53::WS32 129::WS32 517:bgz:WS64 1201:bgz:WP.WFD 1537::WP.WFD4
pro_layer_tp8  2:bgl:DAR 5:gz:DAR 11:g:DAR 77:bglz:HAR16 133:gl:HAR16 201:b:HAR32 611::HAR32 1500:b:HAR64
pro_layer_tp8  2817:bg:HAR64.HAR64 8192:b:HAR64.HAR64.HAR64
pro_dp8        1:bgdz:DRS 7:b:WS16 23::WS16 101:b:WS32 353:bgz:WS64 577:bgz:WP.WPD 2049:b:WP.WPD4
"""
ROWS = [(s, int(m), f, ">".join(PARTS[k] for k in p.split("."))) for s, *rs in map(str.split, ROWS.strip().splitlines())
        for m, f, p in (r.split(":") for r in rs)]
ROWS = [r for rs in itertools.zip_longest(*([r for r in ROWS if r[0] == s] for s in dict.fromkeys(r[0] for r in ROWS)))
        for r in rs if r]
PATH_OF = {(s, m): p for s, m, _, p in ROWS}
GRAPH_PATH = {("ds_layer_tp4", 13): PARTS["HAR16"], ("pro_layer_tp8", 11): PARTS["HAR16"]}
BOUNDS = {"ds_layer_tp4": ((1, 16, 64, 136, 256, 832, 2816), (1, 9, 64, 136, 256, 832, 2816)),
          "pro_layer_tp8": ((2, 12, 128, 136, 256, 832, 2816), (2, 9, 128, 136, 256, 832, 2816)),
          "ds_dp4": ((4, 16, 64, 400, 1120, 4096),) * 2, "mtp_layer_tp4": ((1, 12, 42, 85, 256, 554, 4096),) * 2,
          "mtp_dp4": ((4, 32, 42, 64, 213, 960, 1536),) * 2, "pro_dp8": ((2, 16, 32, 200, 576, 1152),) * 2}
PEER = {("ds_layer_tp4", 17): (12, 12), ("ds_layer_tp4", 4): (2, 2), ("ds_dp4", 1): (10, 10), ("ds_dp4", 401): (8, 9)}
PEER |= {("ds_dp4", 2049): (8, 8), ("ds_dp4", 256): (8, 8), ("ds_dp4", 5): (8, 8), ("ds_layer_tp4+l", 17): (12, 12)}
PEER |= {("mtp_dp4", 1): (8, 10), ("pro_layer_tp8", 5): (2, 2), ("pro_layer_tp8", 13): (12, 12)}
PEER |= {("pro_layer_tp8", 2817): (12, 12), ("pro_dp8", 1): (8, 10), ("pro_dp8", 10): (8, 8), ("pro_dp8", 2049): (8, 8)}


def parse_case(name):
    hit = re.fullmatch(r"(.+)_[mg](\d+)", name)
    assert hit and hit[1] in SHAPES, f"unknown shape in case {name!r}"
    return hit[1], int(hit[2])


def make_weights(experts, hidden, inter, *, seed, device):
    import aiter
    gen = torch.Generator(device=device).manual_seed(seed)
    mx = aiter.get_torch_quant(aiter.QuantType.per_1x32)
    parts = collections.defaultdict(list)
    for _ in range(experts):
        for name, (n, k) in (("w1", (2 * inter, hidden)), ("w2", (hidden, inter))):
            v = torch.randn((n, k), generator=gen, device=device) * k**-0.5
            q, s = mx(v.to(torch.bfloat16), quant_dtype=torch.float4_e2m1fn_x2)
            parts[name].append(q.view(torch.uint8))
            parts[name + "_scale"].append(s.view(torch.uint8).reshape(n, k // 32))
    fp4, e8m0 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu
    out = {n: torch.stack(t) for n, t in parts.items()}
    return {n: t.view(e8m0 if "scale" in n else fp4) for n, t in out.items()}


def to_megamoe_layout(w):
    from aiter.ops.shuffle import shuffle_weight
    from aiter.utility.fp4_utils import e8m0_shuffle
    out = {n: shuffle_weight(w[n], layout=(16, 16)) for n in ("w1", "w2")}
    out.update({n: e8m0_shuffle(w[n].flatten(0, 1)) for n in ("w1_scale", "w2_scale")})
    return out


def _fp8(v, blocks):
    if not blocks:
        amax = v.abs().amax(dim=1, keepdim=True)
        scale = amax / torch.full_like(amax, FP8_OCP_MAX)
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        return (v / scale).to(torch.float8_e4m3fn), scale
    n, k = v.shape
    b = v.reshape(n // blocks, blocks, k // blocks, blocks)
    mant, e = torch.frexp(b.abs().amax(dim=(1, 3), keepdim=True) / FP8_OCP_MAX)
    e = e - (mant == 0.5).to(e.dtype)
    q = (b / torch.exp2(e.float())).to(torch.float8_e4m3fn).reshape(n, k)
    codes = (e + 127).to(torch.uint8).reshape(n // blocks, k // blocks)
    return q, codes.view(torch.float8_e8m0fnu)


def make_shared_weights(hidden, inter, *, seed, device, blocks=0):
    gen = torch.Generator(device=device).manual_seed(seed)
    dims = ((2 * inter, hidden), (hidden, inter))
    v = [torch.randn(d, generator=gen, device=device) * d[1] ** -0.5 for d in dims]
    return tuple(t for x in v for t in _fp8(x.bfloat16().float(), blocks))


def shared_kwargs(shared):
    return dict(zip(("shared_w1", "shared_w1_scale", "shared_w2", "shared_w2_scale"), shared or ()))


def make_inputs(shape, tokens, *, seed, device):
    s = SHAPES[shape]
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((tokens, s.H), generator=gen, device=device).to(torch.bfloat16)
    scores = torch.rand((tokens, s.E), generator=gen, device=device)
    ids = scores.sort(dim=-1, descending=True, stable=True).indices[:, : s.topk]  # ties: the lower id, every run
    weights = torch.softmax(torch.randn((tokens, s.topk), generator=gen, device=device), dim=-1)
    ids = torch.cat([ids, torch.full_like(ids[:, :1], s.E)], dim=1).to(torch.int32)
    tw = torch.cat([weights * ROUTED_SCALING, torch.ones_like(weights[:, :1])], dim=1)
    return x, tw.float().contiguous(), ids.contiguous()


def dequant_mxfp4(q, scale):
    b = q.view(torch.uint8)
    nib = torch.stack([b & 0xF, b >> 4], dim=-1).flatten(-2).long()
    value = torch.tensor(E2M1, dtype=torch.float32, device=b.device)[nib]
    factor = torch.exp2(scale.view(torch.uint8).to(torch.float64) - 127).float()
    return value * factor.repeat_interleave(32, dim=-1)


def dequant_fp8(w, scale):
    if scale.dtype == torch.float32:
        return w.float() * scale.reshape(-1, 1)
    factor = torch.exp2(scale.view(torch.uint8).double() - 127).float()
    b = w.shape[0] // scale.shape[0]
    return w.float() * factor.repeat_interleave(b, 0).repeat_interleave(b, 1)


def quant_rows_fp8(t):
    t = t.float()
    amax = t.abs().amax(dim=-1, keepdim=True)
    scale = amax / torch.full_like(amax, FP8_MAX)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    return (t / scale).to(torch.float8_e4m3fnuz).float() * scale


def quant_groups_fp8(t):
    return torch.cat([quant_rows_fp8(g) for g in t.split(128, dim=-1)], dim=-1)


def _swiglu(h):
    gate, up = h.chunk(2, dim=-1)
    return torch.nn.functional.silu(gate.clamp(max=LIMIT)) * up.clamp(min=-LIMIT, max=LIMIT)


def _mid(path):
    if any(k.startswith("a8w4_down_stream_h") and k.endswith("_g128") for k in re.split(r"[>|]", path)):
        return "f32g"
    return "bf16g" if "a8w4_down_lm" in path else "row"


def reference(x, w1, s1, w2, s2, topk_weight, topk_ids, mid="row"):
    """FP32 MoE of routed experts, the intermediate in FP8 per row ("row"), per 1 x 128 group ("f32g") or so after
    BF16 ("bf16", "bf16g")."""
    xa, rows = quant_rows_fp8(x), {}
    act = x.new_zeros((*topk_ids.shape, w1.shape[1] // 2), dtype=torch.float32)
    for e in topk_ids[topk_ids >= 0].unique().tolist():
        t, s = rows[e] = (topk_ids == e).nonzero(as_tuple=True)
        act[t, s] = _swiglu(xa[t] @ dequant_mxfp4(w1[e], s1[e]).T)
    act = act.bfloat16().float() if mid.startswith("bf16") else act
    act = quant_groups_fp8(act) if mid.endswith("g") else quant_rows_fp8(act)
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for e, (t, s) in rows.items():
        y = act[t, s] @ dequant_mxfp4(w2[e], s2[e]).T
        out.index_add_(0, t, y * topk_weight[t, s].float().unsqueeze(-1))
    return out


def check(out, ref):
    """Acceptance: finite, calc_diff <= CALC_DIFF_MAX, max|out - ref| <= MAX_ERR_RATIO max|ref|."""
    o, r = out.double(), ref.double()
    if not bool(torch.isfinite(o).all()):
        return {"ok": False, "calc_diff": float("inf"), "err_ratio": float("inf")}
    den = (o * o + r * r).sum()
    diff = 0.0 if den == 0 else (1 - 2 * (o * r).sum() / den).item()
    err = (o - r).abs().max().item() if o.numel() else 0.0
    top = r.abs().max().item() if r.numel() else 0.0
    ratio = err / top if top else (0.0 if err == 0 else float("inf"))
    return {"ok": diff <= CALC_DIFF_MAX and ratio <= MAX_ERR_RATIO, "calc_diff": diff, "err_ratio": ratio}


def new_layer(state, shape, weights, comm=None, **cfg):
    from aiter.ops.flydsl.mega_moe_tp_gfx942 import MegaMoeTPConfig, MegaMoeTPGfx942
    s = SHAPES[shape]
    args = {"rank": state.rank, "world_size": s.world, "model_dim": s.H, "topk": s.topk, "inter_dim": s.I}
    args |= {"experts": s.E, "comm_mode": s.mode, "swiglu_limit": LIMIT if s.ds else None}
    group, cpu = comm or state.tp[s.world]
    cfg = MegaMoeTPConfig(**{**args, "max_local_tokens": MAX_TOKENS // s.world, **cfg})
    return MegaMoeTPGfx942(cfg, **weights, group=group, device=state.device, cpu_group=cpu)


class Pool:
    """run(job, **kw): _job_<job>(state, **kw) on every rank (GPU r) -> their results; a failed job kills the pool."""

    def __init__(self, world=None):
        self.world, self.procs, self.seq = world or min(POOL_MAX, torch.cuda.device_count()), [], 0

    def start(self):
        if not self.procs:
            ctx = multiprocessing.get_context("spawn")
            self.tasks, self.results = [ctx.Queue() for _ in range(self.world)], ctx.Queue()
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            for r in range(self.world):
                args = (r, self.world, port, self.tasks[r], self.results, os.getpid())
                self.procs.append(ctx.Process(target=_worker_main, args=args))
                self.procs[-1].start()
            self.gfx = self._collect("ready", START_TIMEOUT)[0]
        return self.gfx

    def run(self, job, timeout=JOB_TIMEOUT, **kw):
        self.start()
        self.seq += 1
        for q in self.tasks:
            q.put((self.seq, job, kw))
        return self._collect(self.seq, timeout)

    def _collect(self, seq, timeout):
        got, errors, deadline = {}, {}, time.monotonic() + timeout
        while len(got) + len(errors) < self.world and time.monotonic() < deadline:
            try:
                s, rank, ok, payload = self.results.get(timeout=1.0)
            except queue.Empty:
                if any(not p.is_alive() for p in self.procs):
                    deadline = min(deadline, time.monotonic() + GRACE)
                continue
            if s == seq:
                (got if ok else errors)[rank] = payload
            if errors:
                deadline = min(deadline, time.monotonic() + GRACE)
        if errors or len(got) < self.world:
            silent = sorted(set(range(self.world)) - set(got) - set(errors))
            self.kill()
            tbs = "".join(f"\n--- rank {r} ---\n{tb}" for r, tb in sorted(errors.items()))
            raise RuntimeError(f"pool job {seq!r} failed; no answer from ranks {silent}{tbs}")
        return [got[r] for r in range(self.world)]

    def kill(self):
        for p in self.procs:
            p.kill()
            p.join(10)
        self.procs = []

    def close(self):
        for q in self.tasks if self.procs else ():
            q.put(None)
        for p in self.procs:
            p.join(120)
        self.kill()


def _worker_main(rank, world, port, tasks, results, ppid):
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))  # a GPU fault's core dump: tens of GB in cwd (the tree)
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
        if cache := os.environ.get("FLYDSL_RUNTIME_CACHE_DIR"):
            os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = os.path.join(cache, f"rank{rank}")
            os.makedirs(os.environ["FLYDSL_RUNTIME_CACHE_DIR"], exist_ok=True)
        torch.cuda.set_device(rank)
        dist.init_process_group("nccl", rank=rank, world_size=world)
        state = Rank(rank, world, torch.device("cuda", rank))
        results.put(("ready", rank, True, state.gfx))
    except BaseException:  # noqa: BLE001
        results.put(("ready", rank, False, traceback.format_exc()))
        return
    while True:
        try:
            item = tasks.get(timeout=10)
        except queue.Empty:
            if os.getppid() != ppid:
                return
            continue
        if item is None:
            break
        seq, job, kw = item
        try:
            results.put((seq, rank, True, globals()[f"_job_{job}"](state, **kw)))
        except BaseException:  # noqa: BLE001
            results.put((seq, rank, False, traceback.format_exc()))
    state.release()
    if state.mori is not None:
        state.mori.shmem_finalize()
    dist.destroy_process_group()


class Rank:
    def __init__(self, rank, world, device):
        from aiter.jit.utils.chip_info import get_gfx_runtime
        self.rank, self.world, self.device, self.gfx, self.tp = rank, world, device, get_gfx_runtime(), {}
        for size in (s for s in (2, 4, 8) if s <= world):
            ranks = list(range(size))
            self.tp[size] = (None if size == world else dist.new_group(ranks), dist.new_group(ranks, backend="gloo"))
        self.layers, self.bench, self.mori, self.seed = {}, None, None, 0

    def member(self, shape):
        return self.rank < SHAPES[shape].world

    def weights(self, shape, variant=0):
        s = SHAPES[shape]
        seed = self.seed * 1000 + 100 * SHAPE_INDEX[WEIGHTS_OF.get(shape, shape)] + self.rank + 50 * variant
        raw = make_weights(s.E, s.H, s.I, seed=seed, device=self.device)
        return raw, make_shared_weights(s.H, s.I, seed=seed + 7, device=self.device, blocks=s.blocks)

    def inputs(self, shape, M, g, share=True):
        seed = self.seed * 1000 + 500 + 37 * SHAPE_INDEX[shape] + 4 * M + g
        x, tw, ids = make_inputs(shape, M, seed=seed, device=self.device)
        for t in (x, tw, ids) if share else ():
            dist.broadcast(t, src=0, group=self.tp[SHAPES[shape].world][0])
        return x, tw, ids

    def settle(self, shape):
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.tp[SHAPES[shape].world][1])

    def release(self):
        if self.bench is not None:
            self.bench.pop("align").close()
            for layer in itertools.chain(*self.bench.pop("arms").values()):
                layer.close()
            self.bench = None
        for key in sorted(self.layers):
            self.layers.pop(key)[0].close()
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()


def identical(t, group):
    t0 = t.contiguous().clone()
    dist.broadcast(t0, src=0, group=group)
    same = torch.tensor([int(torch.equal(t0, t))], dtype=torch.int32, device=t.device)
    dist.all_reduce(same, op=dist.ReduceOp.MIN, group=group)
    return bool(same.item())


def _shared_ref(shape, shared, inputs, mid="row"):
    (x, tw, ids), s = inputs, SHAPES[shape]
    h = quant_rows_fp8(x) @ dequant_fp8(*shared[:2]).T
    y = (quant_groups_fp8 if mid == "f32g" else quant_rows_fp8)(_swiglu(h)) @ dequant_fp8(*shared[2:]).T
    return y * torch.where((ids[:, 0] >= 0) & (ids[:, -1] == s.E), tw[:, -1].float(), 0.0).unsqueeze(-1)


def group_reference(state, shape, raw, shared, inputs, mid="row"):
    (x, tw, ids), s = inputs, SHAPES[shape]
    out = reference(x, raw["w1"], raw["w1_scale"], raw["w2"], raw["w2_scale"], tw[:, : s.topk], ids[:, : s.topk], mid)
    out += _shared_ref(shape, shared, inputs, mid)
    dist.all_reduce(out, group=state.tp[s.world][0])
    return out


@pytest.fixture(scope="session")
def pool():
    if torch.cuda.device_count() < POOL_MIN:
        pytest.skip(f"needs {POOL_MIN} GPUs, found {torch.cuda.device_count()}")
    p = Pool()
    try:
        if p.start() != "gfx942":
            pytest.skip(f"MegaMoeTPGfx942 runs on gfx942 only (found {p.gfx})")
        yield p
    finally:
        p.close()


def _run(pool, job, of, **kw):
    world = SHAPES[of].world
    if world > pool.world:
        pytest.skip(f"{of} needs {world} GPUs, the pool {pool.world}")
    results = pool.run(job, **kw)
    assert all(r is None for r in results[world:]), "a rank outside the group answered"
    return [{**r, "rank": rank} for rank, p in enumerate(results[:world]) for r in (p if isinstance(p, list) else [p])]


def _digest(t):
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:20]


def golden(key, rows, ar):
    """$MF_GOLDEN_OUT (mf): a JSONL row per checked output, its bytes' hash and errors to the reference; ar (the
    ranks' outputs asserted bitwise equal): one row, else one per rank (key + /rank<r>)."""
    if not (out := os.environ.get("MF_GOLDEN_OUT")):
        return
    with open(os.path.join(out, f"golden-{os.getpid()}.jsonl"), "a", encoding="utf-8") as f:
        for part in [rows] if ar else [[r] for r in rows]:
            assert len({r["hash"] for r in part}) == 1, (key, part)
            err = {k: max(r[k] for r in part) for k in ("calc_diff", "err_ratio")}
            name = key if ar else f"{key}/rank{part[0]['rank']}"
            f.write(json.dumps({"key": name, "hash": part[0]["hash"], "err": err}) + "\n")


def _comm(state, shape):
    world = SHAPES[shape].world
    return (None, None) if shape in DEFAULT_GROUPS and world == state.world else state.tp[world]


def _layer(state, key):
    """(layer, routed, shared weights) of a shape built once; "<ar shape>+l": on its DP layer's weights (sglang)."""
    if key not in state.layers:
        shape = key.removesuffix("+l")
        if key != shape:
            lender, raw, shared = _layer(state, DP_OF[shape])
            weights = {"weights_from": lender, "w2h_only": True}
            layer = new_layer(state, shape, weights, max_local_tokens=AR_TOKENS[shape])
        else:
            raw, shared = state.weights(shape, variant=int(shape in LATER))
            layer = new_layer(state, shape, {**to_megamoe_layout(raw), **shared_kwargs(shared)}, _comm(state, shape))
            if shape in LATER:
                raw, shared = state.weights(shape)
                layer.set_weights(**to_megamoe_layout(raw), **shared_kwargs(shared))
        state.layers[key] = (layer, raw, shared)
    return state.layers[key]


def _batch(state, shape, M, g, masked=False):
    s, dp = SHAPES[shape], SHAPES[shape].mode == "ag_rs"
    x, tw, ids = state.inputs(shape, s.world * M if dp else M, g)
    if masked and ids.shape[0] >= 3:
        ids = ids.clone()
        ids[-1], ids[0, 0], ids[ids.shape[0] // 2, -1] = -1, -1, -1
    full = (x, tw.bfloat16().float(), ids)
    return full, tuple(t[state.rank * M : (state.rank + 1) * M] for t in full) if dp else full


def _verify(state, key, M, full, y, layer=None, path=None):
    (cached, raw, shared), shape = _layer(state, key), key.removesuffix("+l")
    layer, s = layer or cached, SHAPES[shape]
    path = path or ">".join(layer.last_path)
    ref = group_reference(state, shape, raw, shared, full, _mid(path))
    ref = ref[state.rank * M : (state.rank + 1) * M] if s.mode == "ag_rs" else ref
    same = identical(y, state.tp[s.world][0]) if s.mode == "ar" else True
    return {**check(y, ref), "identical": same, "path": path, "err": layer.poll_errors(), "hash": _digest(y)}


def _garbage(state, shape, layer, args, y):
    def page_end(t):
        n = t.numel() * t.element_size()
        buf = torch.empty(n + 8192, dtype=torch.uint8, device=t.device)
        off = -(buf.data_ptr() + n) % 4096
        return buf[off : off + n].view(t.dtype).view(t.shape).copy_(t)
    state.settle(shape)
    for name, byte in (("qinbox", 0x80), ("gland", 0xFF), ("gpush", 0xFF), ("gstage", 0xFF), ("hland", 0xFF)):
        if getattr(layer._ws, name, None) is not None:
            getattr(layer._ws, name).view(torch.uint8).fill_(byte)
    torch.full((1 << 30,), 0xFF, dtype=torch.uint8, device=state.device)
    state.settle(shape)
    return torch.equal(layer.forward(args[0], page_end(args[1]), page_end(args[2])), y)


def _borrow(state, shape, M):
    raw, shared = state.weights(DP_OF[shape])
    lender = new_layer(state, DP_OF[shape], {**to_megamoe_layout(raw), **shared_kwargs(shared)})
    layer = new_layer(state, shape, {"weights_from": lender, "w2h_only": True}, max_local_tokens=AR_TOKENS[shape])
    try:
        args = _batch(state, shape, M, 1, masked=True)[1]
        want, held = _layer(state, shape)[0].forward(*args).clone(), ("_weights", "_w2", "_sw2s", "_sw2d")
        same = [torch.equal(layer.forward(*args), want), all(getattr(layer, a) is getattr(lender, a) for a in held)]
        raw, shared = state.weights(DP_OF[shape], variant=1)
        lender.set_weights(**to_megamoe_layout(raw), **shared_kwargs(shared))
        same += [layer._weights is not lender._weights, torch.equal(layer.forward(*args), want)]
        lender.close()
        return all(same) and torch.equal(layer.forward(*args), want) and not layer.poll_errors()
    finally:
        layer.close()
        lender.close()


def _capture(dev, calls, warm=True):
    cur, graph = torch.cuda.current_stream(dev), torch.cuda.CUDAGraph()
    if warm:
        side = torch.cuda.Stream(device=dev)
        side.wait_stream(cur)
        with torch.cuda.stream(side):
            for call in calls:
                call()
        cur.wait_stream(side)
        torch.cuda.synchronize(dev)
    with torch.cuda.graph(graph):
        outs = [call() for call in calls]
    return graph, outs


def _graph(state, shape, M, first=0):
    (layer, raw, shared), s, dev = _layer(state, shape), SHAPES[shape], state.device
    if first:
        layer = new_layer(state, shape, {**to_megamoe_layout(raw), **shared_kwargs(shared)}, max_local_tokens=M)
    def capture(m, warm=True):
        static = [t.clone() for t in _batch(state, shape, m, 0)[1]]
        out = torch.empty_like(static[0])
        if warm:
            layer.prepare([-(-m // s.world) if s.mode == "ar" else m])
        return _capture(dev, [lambda: layer.forward(*static, out=out)], warm)[0], m, static, out, layer.last_path
    try:
        graphs, refused, rows = [], None, []
        if first:
            graphs.append(capture(first))
            try:
                capture(M, warm=False)
            except RuntimeError as e:
                refused = "inside CUDA graph capture" in str(e)
        graphs.append(capture(M))
        for graph, m, static, out, path in graphs:
            for g in (1, 2):
                full, args = _batch(state, shape, m, g)
                for t, v in zip(static, args):
                    t.copy_(v)
                graph.replay()
                rows.append({**_verify(state, shape, m, full, out, layer, ">".join(path)), "M": m, "g": g})
            graph.reset()
        static, out = graphs[-1][2:4]
        bits, err = torch.equal(layer.forward(*static), out), layer.poll_errors()
        return {"rows": rows, "eager": ">".join(layer.last_path), "bits": bits, "refused": refused, "err": err}
    finally:
        if first:
            layer.close()


def _job_basic(state, shape, M, flags):
    if not state.member(shape):
        return None
    layer, s, ar = _layer(state, shape)[0], SHAPES[shape], SHAPES[shape].mode == "ar"
    full, (x, tw, ids) = _batch(state, shape, M, 0, masked=True)
    y = layer.forward(x, tw, ids).clone()
    row, n, w = _verify(state, shape, M, full, y), x.shape[0], ids.shape[1]
    row["held"] = [a for a in ("shared_w2", "shared_w2_scale") if getattr(layer._weights, a) is not None]
    ids2, tw2 = torch.cat([ids, ids], 1).long(), torch.cat([tw, tw], 1).bfloat16()
    out = x.new_full((n * s.H + 1,), float("nan"))[int(ar) : int(ar) + n * s.H].view(n, s.H)
    y2 = layer.forward(x, tw2[:, :w], ids2[:, :w], out=out)
    row |= {"returned": y2 is out, "same": torch.equal(y, y2), "copied": not ar or "output_copy" in layer.last_path}
    row["pad"] = len(full[2]) < 3 or not (ar or state.rank == s.world - 1) or bool((y[-1] == 0).all())
    if "z" in flags:
        row["garbage"] = _garbage(state, shape, layer, (x, tw, ids), y)
    if "d" in flags:
        x1, tw1, ids1 = state.inputs(shape, s.world * M, 1)
        mine = slice(state.rank * M, (state.rank + 1) * M)
        want = _layer(state, WEIGHTS_OF[shape])[0].forward(x1, tw1, ids1)[mine]
        row["dp"] = torch.equal(layer.forward(x1[mine], tw1[mine], ids1[mine]), want)
    if "l" in flags:
        row["borrow"] = _borrow(state, shape, M)
    if re.search("[gG]", flags):
        row["graph"] = _graph(state, shape, M, int(re.search(r"G(\d+)|$", flags)[1] or 0))
    return {**row, "err": row["err"] | layer.poll_errors()}


@pytest.mark.parametrize("shape,M,flags,path", [pytest.param(*r, id=f"{r[0]}_m{r[1]}", marks=[pytest.mark.basic] * (
    "b" in r[2])) for r in ROWS])
def test_basic(pool, shape, M, flags, path):
    """ROWS (shape M:columns:path), one per kernel set: path, FP32 acceptance, ar ranks equal, call 2 (int64 ids, BF16
    weights, out) bitwise call 1, padding 0. Columns: b -m basic, z workspace garbage, d DP decode bitwise ar, l
    weights_from (also after the lender's set_weights / close), g CUDA graph, G<n> on a new layer after capturing n."""
    res, ar = _run(pool, "basic", shape, shape=shape, M=M, flags=flags), SHAPES[shape].mode == "ar"
    for r in res:
        assert r["err"] == 0 and r["path"] == path and r["ok"] and r["identical"] and r["pad"], r
        assert r["same"] and r["returned"] and r["copied"] and not r["held"], r
        assert all(r.get(k, True) for k in ("garbage", "dp", "borrow")), r
        if "graph" in r:
            gr = r["graph"]
            assert gr["err"] == 0 and gr["refused"] is ("G" in flags or None), r
            for x in gr["rows"]:
                want = GRAPH_PATH.get((shape, x["M"])) or PATH_OF[shape, x["M"]]
                assert x["ok"] and x["identical"] and x["err"] == 0 and x["path"] == want, r
            assert gr["eager"] == path and (gr["bits"] or (shape, M) in GRAPH_PATH), r
    golden(f"test_basic[{shape}_m{M}]", res, ar)
    for rows in zip(*([{**x, "rank": r["rank"]} for x in r["graph"]["rows"]] for r in res if "graph" in r)):
        golden(f"test_basic[{shape}_m{M}]/graph/m{rows[0]['M']}/g{rows[0]['g']}", rows, ar)


def _signature(path):
    labels = [re.sub(r"_head|_ag(?=_|$)", "", re.sub(r"_(bm|bn|c|g)\d+", "", re.sub(r"lm\d+", "lm", k))) for k in path]
    folded = True
    while folded:
        runs = ((i, n) for n in range(1, len(labels) // 2 + 1) for i in range(len(labels) - 2 * n + 1))
        hit = next(((i, n) for i, n in runs if labels[i : i + n] == labels[i + n : i + 2 * n]), None)
        if folded := hit is not None:
            del labels[hit[0] + hit[1] : hit[0] + 2 * hit[1]]
    return tuple(labels)


@pytest.mark.basic
def test_tables():
    """CPU: each kernel set (eager, captured) has a ROWS row; they change at BOUNDS (ar M, ag_rs M_r), the paths on
    both sides the rows'; path budget; 32-bit offset limits; tables or shapes breaking a rule or premise raise."""
    from aiter.ops.flydsl import mega_moe_tp_gfx942 as L
    from aiter.ops.flydsl.kernels.mega_moe_tp_gfx942 import plan
    D, R, T, Prefill, Stream = plan.Decode, plan.R, plan.Table, plan.Prefill, plan.Stream
    def _model(shape):
        s = SHAPES[shape]
        return next(x for x in L.MODELS if x.shape == (s.world, s.H, s.E, s.topk, s.I, s.ds))
    def _plan(shape, M, graph=False):
        s = SHAPES[shape]
        return plan.plan(_model(shape), s.mode, M * (s.world if s.mode == "ag_rs" else 1), graph=graph, mlt=MAX_TOKENS)
    def _spec(p):
        steps = frozenset((t.role, t.label, t.kw) for t in p.steps if t.role != "chunk")
        return steps, min(2, sum(t.role == "chunk" for t in p.steps))
    rows = {}
    for shape, M, flags, path in ROWS:
        for graph in (False, True)[: 1 + bool(re.search("[gG]", flags))]:
            p = _plan(shape, M, graph)
            assert ">".join(p.path) == (GRAPH_PATH.get((shape, M), path) if graph else path), (shape, M, graph, p.path)
            rows.setdefault((shape, _spec(p)), ">".join(p.path))
    for shape, points in BOUNDS.items():
        s, sigs = SHAPES[shape], collections.defaultdict(set)
        for graph, want in zip((False, True), points):
            plans = [_plan(shape, m, graph) for m in range(1, MAX_TOKENS // (s.world if s.mode == "ag_rs" else 1) + 1)]
            specs = [_spec(p) for p in plans]
            assert [m for m in range(1, len(specs)) if specs[m - 1] != specs[m]] == list(want), (shape, graph)
            for m in {1, *want, *(b + 1 for b in want)}:
                hit = rows.get((shape, specs[m - 1]))
                assert hit == ">".join(plans[m - 1].path), (shape, graph, m, hit or "no test_basic row")
            for p in dict(zip(specs, plans)).values():
                sigs[next((t for t in ("decode", "prefill") if p.tier.startswith(t)), "stream")].add(_signature(p.path))
        assert all(len(found) <= 2 for found in sigs.values()), (shape, sigs)
    def ok(name, mlt):
        cfg = dict(zip(("world_size", "model_dim", "experts", "topk", "inter_dim"), _model(name).shape))
        return L.MegaMoeTPGfx942._hsplit_ok(SimpleNamespace(cfg=SimpleNamespace(**cfg, max_local_tokens=mlt)))
    assert ok("ds_dp4", 33946) and not ok("ds_dp4", 33947) and ok("mtp_dp4", 102300) and ok("pro_dp8", 36792)
    ds, mtp, pro, rep = _model("ds_layer_tp4"), _model("mtp_layer_tp4"), _model("pro_layer_tp8"), dataclasses.replace
    two, pf, hs16, hs = (6, D()), mtp.ag_rs.rows[-1][1], Stream(16, (4, 2, 4)), Stream(32, (4, 2, 4))
    ag, hp, pr = {"modes": ("ag_rs",), "ar": None}, Prefill(2, ((128, 6), (128, 1))), pro.ag_rs.rows
    last = [{"ag_rs": T((*pr[:-1], (None, rep(hp, **kw))))} for kw in ({"P": 3}, {"groups": ((128, 7),)})]
    srow = [{"ag_rs": T((pr[0], (pr[1][0], rep(hs, **kw)), *pr[2:]))} for kw in ({"block": 48}, {"head": 7})]
    broken = [
        (mtp, {"act": "geglu"}, "act one of common.ACTS ('swiglu',)"),
        (ds, {"experts": 512}, "prefill: at most xfer.E_MAX (510) experts"),
        (ds, {"world": 2, "hidden": 2560}, "world one of (4, 8)"),
        (ds, {"topk": 15}, "ag_rs: at most entry.AG_WIDTH_MAX (15) routing columns"),
        (mtp, {**ag, "hidden": 3584, "ag_rs": T(((4, D()), (None, hp)))}, "ag_rs: H a multiple of entry.AG_CHUNK"),
        (mtp, {**ag, "world": 16, "hidden": 20480, "ag_rs": T(((1, D()), (None, pf)))}, "world one of common.WORLDS"),
        (mtp, {**ag, "world": 2, "hidden": 768, "ag_rs": T(((4, D()), (None, rep(hp, groups=((128, 2), (128, 1))))))},
         "H a multiple of entry.PREP_CHUNK (512)"),
        (mtp, {"ar": None}, "a table for each of the comm modes"),
        (mtp, {"ar": T((two, two))}, "Decode rows by increasing bound"),
        (ds, {"ag_rs": T(((9, D()),))}, "at most decode.MAX_M"),
        (ds, {"ar": T(((16, D()),), graph_hi=16)}, "within an ar table's decode rows"),
        (mtp, {"ar": T((two, (64, hs16), (128, D())))}, "then Stream rows"),
        (mtp, {"ar": T((two,), chunks=True)}, "chunks past an ar table's last row, a Stream one"),
        (mtp, {"ag_rs": T(((4, D()), (64, pf), (128, hs16)))}, "then Prefill rows (the last bound: None)"),
        (mtp, {"ag_rs": T(((4, D()), (64, pf)))}, "past the last row chunks, else the last row's bound None"),
        (pro, {"ar": T(((2, D()), (None, hp)))}, "Prefill on the ag_rs table"),
        (pro, last[0], "Prefill: P 2 / 4, wgs"),
        (pro, last[1], "Prefill's column groups"),
        (pro, {"ag_rs": T((*pr[:-1], (None, rep(hp, groups=((256, 3), (128, 2))))))}, "Prefill's column groups"),
        (pro, {"inter": 416}, "I a multiple of 64"),
        (pro, srow[0], "Stream: block 16 / 32 / 64"),
        (pro, {"ag_rs": T((pr[0], (pr[1][0], rep(hs, down_h=(8, 2, 8))), *pr[2:]))}, "Stream's down_h"),
        (pro, srow[1], "Stream's head"),
        (ds, {"ar": T((*ds.ar.rows[:2], (R(1), rep(hs, head=0))), chunks=True)}, "Stream's head on ag_rs"),
        (pro, {"inter": 1024}, "Stream: a block's landing rows in LDS"),
        (pro, {**ag, "inter": 1088, "ag_rs": T(pr[:3] + pr[-1:])}, "stream: I at most 1024"),
        (pro, {"ag_rs": T(((2, D(pre=True)), *pr[1:]))}, "Decode's pre on ar only"),
        (pro, {"ag_rs": T(((5, D()), *pr[1:]))}, "at most decode.MAX_M (32) rows"),
        (pro, {"inter": 64}, "decode: I / 16 >= world"),
        (pro, {**ag, "inter": 9216, "ag_rs": T(pr[:1] + pr[-1:])}, "decode: its LDS within common.LDS_BYTES (65536)"),
    ]
    for model, change, rule in broken:
        with pytest.raises(ValueError, match=re.escape(rule)):
            dataclasses.replace(model, **change)


def _job_errors(state):
    from aiter import ActivationType
    from aiter.ops.flydsl.mega_moe_tp_gfx942 import MegaMoeTPGfx942
    other, failures = dist.new_group([0, 2], backend="gloo"), []
    if own := next((s for s in DEFAULT_GROUPS if SHAPES[s].world == state.world), None):
        args, layer = _batch(state, own, 7, 0)[1], _layer(state, own)[0]
        comm, want, path = layer._comm, layer.forward(*args).clone(), layer.last_path
        ok, err = comm._own_cpu_group is not None, layer.poll_errors()
        state.layers.pop(own)[0].close()
        ok, layer = ok and comm._own_cpu_group is None, _layer(state, own)[0]
        ok = ok and torch.equal(layer.forward(*args), want) and layer.last_path == path and layer._comm is not comm
        if not ok or layer._comm._own_cpu_group is None or err | layer.poll_errors():
            failures.append(f"{own}: its own gloo group not closed with the layer, or other outputs")
    if not state.member("ds_layer_tp4"):
        return failures
    (D, dr, shared), (P, _, _) = _layer(state, "ds_layer_tp4"), _layer(state, "ds_dp4")
    MA, MD = (_layer(state, s)[0] for s in ("mtp_layer_tp4", "mtp_dp4"))
    before = D.forward(*(batch := _batch(state, "ds_layer_tp4", 9, 0)[1])).clone()
    if state.rank == 0:
        wd, dev, u8, V, TE = to_megamoe_layout(dr), state.device, torch.uint8, ValueError, TypeError
        (x, tw, ids), (xd, twd, idsd) = (state.inputs(s, 8, 0, False) for s in ("ds_layer_tp4", "ds_dp4"))
        nan_w1, nan_codes, nan_tail = shared[0].clone(), wd["w1_scale"].clone(), wd["w2_scale"].clone()
        nan_w1.view(u8)[0, 0], nan_codes.view(u8)[:], nan_tail.view(u8)[-32:] = 0x7F, 255, 255
        b32, b128, w1_b128 = (torch.full(n, 127, dtype=u8, device=dev) for n in ((160, 18), (40, 5), (9, 40)))
        big = [t[:1].expand(MAX_TOKENS + 1, -1).contiguous() for t in (x, tw, ids)]
        def new(**kw):
            weights = {**wd, **shared_kwargs(shared)}
            cfg = {k: kw.pop(k) for k in list(kw) if k not in weights}
            return new_layer(state, "ds_layer_tp4", {**weights, **kw}, **cfg)
        def borrow(lender, cfg=None, **kw):
            group, cpu = state.tp[lender.cfg.world_size]
            kw = {"weights_from": lender, "group": group, "cpu_group": cpu, "device": dev, **kw}
            return MegaMoeTPGfx942(dataclasses.replace(lender.cfg, **(cfg or {})), **kw)
        elsewhere = copy.copy(D)
        elsewhere._comm = SimpleNamespace(group=other)
        cases = [
            (V, "comm_mode", partial(new, comm_mode="a2a")), (V, "unsupported layer", partial(new, experts=512)),
            (V, "unsupported layer", lambda: new_layer(state, "tp4", wd)),
            (V, "DeepSeek-V4.1-Flash TP4 (4, 5120, 384, 6, 576, True) -> ar / ag_rs",
             partial(new, world_size=2, inter_dim=1152)),
            (V, "activation", partial(new, activation=ActivationType.Gelu)),
            (V, "gfx950", partial(new, act_dtype="fp8")), (V, "w1", partial(new, w1=wd["w1"][:, :-16])),
            (V, "swiglu_limit", partial(new, swiglu_limit=-1.0)), (V, "rank", partial(new, rank=1)),
            (TE, "w2", partial(new, w2=wd["w2"].view(torch.int8))),
            (V, "needs all of", partial(new, shared_w2_scale=None)), (V, "255", partial(new, w1_scale=nan_codes)),
            (V, "255", partial(new, w2_scale=nan_tail)), (V, "one format", partial(new, shared_w2_scale=b32)),
            (V, "multiples of 128", partial(new, shared_w2_scale=b128)),
            (V, "one format", partial(new, shared_w1_scale=w1_b128, shared_w2_scale=b32)),
            (V, "(128x128 blocks), got", partial(new, shared_w2_scale=b32[:, 1:])),
            (V, "NaN elements", partial(new, shared_w1=nan_w1)),
            (V, "max_local_tokens 33947", partial(new, comm_mode="ag_rs", max_local_tokens=33947)),
            (V, "past 32-bit byte offsets (at most 102300)", partial(new, comm_mode="ag_rs", max_local_tokens=102301)),
            (V, "keep that", lambda: D.set_weights(**wd)), (V, "x must be", lambda: D.forward(x.float(), tw, ids)),
            (V, "contiguous", lambda: D.forward(x.t().contiguous().t(), tw, ids)),
            (V, "x is on", lambda: D.forward(x.cpu(), tw, ids)), (V, "max_local_tokens", lambda: D.forward(*big)),
            (V, "topk", lambda: D.forward(xd, twd[:, :-1], idsd[:, :-1])),
            (V, "out", lambda: D.forward(x, tw, ids, out=x.float())),
            (V, "tail", lambda: D.forward(x, tw, ids, tail=1)),
            (TE, "topk_ids", lambda: P.forward(xd, twd, idsd.float())),
            (V, "out", lambda: P.forward(xd, twd, idsd, out=xd.new_empty((32, 5120)))),
            (TE, "are required", lambda: new_layer(state, "ds_layer_tp4", {})),
            (V, "pass no weights", lambda: borrow(P, {"comm_mode": "ar"}, w1=wd["w1"])),
            (V, "must be an open", lambda: borrow(D, weights_from=object())),
            (V, "another layer", lambda: borrow(D, {"experts": 128, "topk": 3})),
            (V, "another process group", lambda: borrow(elsewhere)),
            (V, "weights_from is on", lambda: borrow(D, device=torch.device("cuda", 1))),
            (V, "holds no _shared_full", lambda: borrow(D, {"comm_mode": "ag_rs"})),
        ]
        for i, (exc, text, call) in enumerate(cases):
            try:
                call()
                failures.append(f"case {i} ({text}): no error")
            except Exception as e:  # noqa: BLE001
                if not isinstance(e, exc) or text not in str(e):
                    failures.append(f"case {i} ({text}): {e!r}")
        ar = dict(zip(("group", "cpu_group"), _comm(state, "mtp_layer_tp4")))
        for lender, cfg, groups in ((MA, {}, ar), (MD, {}, {}), (MD, {"comm_mode": "ar"}, ar)):
            borrow(lender, cfg, w2h_only=True, **groups).close()
        for layer, (x0, tw0, ids0) in ((D, (x, tw, ids)), (P, (xd, twd, idsd))):
            if layer.forward(x0[:0], tw0[:0], ids0[:0]).shape != (0, x0.shape[1]) or layer.last_path:
                failures.append(f"empty batch: {layer.last_path}")
    if not torch.equal(D.forward(*batch), before):
        failures.append("the layer computes otherwise after the rejected calls")
    return failures


def _job_peer(state, key, M):
    from aiter.ops.flydsl import mega_moe_tp_gfx942 as mod
    shape = key.removesuffix("+l")
    if not state.member(shape):
        return None
    layer, last, saved = _layer(state, key)[0], state.rank == SHAPES[shape].world - 1, (mod.WAIT_S, mod.FIRST_WAIT_S)
    def checked(g, delay=0.0):
        full, args = _batch(state, shape, M, g)
        state.settle(shape)
        time.sleep(delay if last else 0.0)
        return _verify(state, key, M, full, layer.forward(*args))
    res = {"warm": checked(0)}
    if shape in WEIGHTS_OF:
        _layer(state, WEIGHTS_OF[shape])[0].forward(*_batch(state, shape, M, 1)[0])
    res |= {"late": checked(1, 0.5), "raised": ""}
    args = _batch(state, shape, M, 2)[1]
    mod.WAIT_S = mod.FIRST_WAIT_S = 0.05
    try:
        state.settle(shape)
        began = time.perf_counter()
        if not last:
            layer.forward(*args)
            torch.cuda.synchronize(state.device)
        res["took"], res["bits"] = time.perf_counter() - began, layer.poll_errors()
        try:
            layer.check_errors()
        except RuntimeError as e:
            res["raised"] = str(e)
        state.settle(shape)
        if last:
            layer.forward(*args)
            torch.cuda.synchronize(state.device)
            layer.clear_errors()
        state.settle(shape)
    finally:
        mod.WAIT_S, mod.FIRST_WAIT_S = saved
    layer.reset()
    return {**res, "reset": checked(3)}


@pytest.mark.parametrize("case", ["args", *(f"peer:{k}:{m}" for k, m in PEER)])
def test_errors(pool, case):
    """Rejected arguments (rank 0 alone, before any collective; the layers then compute as before), a layer's own gloo
    group closed with it, a rank missing a call (the others' waits give up with PEER's bits, reset restores)."""
    if case == "args":
        assert not any(got := pool.run("errors")), "\n".join(itertools.chain(*got))
        return
    key, M = case.split(":")[1], int(case.split(":")[2])
    shape, (need, may) = key.removesuffix("+l"), PEER[key, M]
    res = _run(pool, "peer", shape, key=key, M=M)
    for r in res:
        for v in (r["warm"], r["late"], r["reset"]):
            assert v["err"] == 0 and v["path"] == r["warm"]["path"] != "" and v["ok"] and v["identical"], r
        if r["rank"] == SHAPES[shape].world - 1:
            assert r["bits"] == 0 and not r["raised"], r
        else:
            assert r["bits"] & need == need and not r["bits"] & ~may and "gave up" in r["raised"] and r["took"] < 5, r
    for call in ("warm", "late", "reset"):
        golden(f"test_errors[{case}]/{call}", [{**r[call], "rank": r["rank"]} for r in res], SHAPES[shape].mode == "ar")


# ==== Benchmark (python <this file> [--cases ...]): after the last test ==============================================
# CASES (SPEC 2): <ar shape>_m<M> eager M 1 .. 16384, <ar shape>_g<M> CUDA graph M 1 .. 128 and 136, <dp shape>_m<M_r>
# eager M_r 1 .. 4096 and ds_dp4_m8192; $MF_CASES (comma-separated) or --cases: only these; weights and inputs from
# $MF_SEED. Eager: each call after a 512 MiB flush, an idle gap (2 x the slowest arm's host issue time, at least
# IDLE_US) and the ranks' alignment; graph: one graph of GRAPH_LAYERS layers of the shape, each on its own weights
# (cold), replayed after the same, its time / GRAPH_LAYERS. Per call (replay) the slowest rank, the median of ITERS over
# GROUPS input groups. Every timed output checked (FP32 acceptance; ours and pr9: ar ranks bitwise equal, ag_rs a second
# call bitwise), else FAIL. MF_REFS=1: the references, alternating call by call (replay by replay) with ours: pr9 (PR
# #9's MegaMoeTPGfx942 from $MEGA_TP_PR9_SRC: Flash / MTP), ep_routed (tingqli's EP MegaMoEGfx942 from $MEGA_TP_EP_SRC,
# x per token, DP cases: its fastest path of small_M / main / hybrid passing the FP32 acceptance after SELECT_ITERS
# calls each) and ep (ep_routed + our shared expert chain); MF_REF impl=ref_best: the faster passing one of pr9 and ep.
BENCH_AR, BENCH_DP = ("ds_layer_tp4", "mtp_layer_tp4", "pro_layer_tp8"), ("ds_dp4", "mtp_dp4", "pro_dp8")
CASES = [f"{s}_m{1 << i}" for s in BENCH_AR for i in range(15)]
CASES += [f"{s}_g{m}" for s in BENCH_AR for m in (*(1 << i for i in range(8)), 136)]
CASES += [f"{s}_m{1 << i}" for s in BENCH_DP for i in range(13)] + ["ds_dp4_m8192"]
BENCH_ORDER = ("ds_layer_tp4", "ds_dp4", "mtp_layer_tp4", "mtp_dp4", "pro_layer_tp8", "pro_dp8")
GRAPH_LAYERS, SELECT_ITERS, SMALL_M_MAX, SETUP_TIMEOUT, CASE_TIMEOUT = 8, 8, 512, 3600, 1800
REFS = {"pr9": ("MEGA_TP_PR9_SRC", r"mega_moe_tp_gfx942|kernels\.mega_moe_tp_gfx942(\.\w+)*"),
        "ep": ("MEGA_TP_EP_SRC", r"kernels\.mega_moe_gfx942(\.\w+)*")}
PR9_SHAPES = ("ds_layer_tp4", "mtp_layer_tp4", "ds_dp4", "mtp_dp4")


def _cycles_per_us(device):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    torch.cuda._sleep(1000)
    start.record()
    torch.cuda._sleep(1_000_000)
    end.record()
    torch.cuda.synchronize(device)
    return 1_000_000 / (start.elapsed_time(end) * 1e3)


def host_us(fn, cycles):
    times = []
    for i in range(5):
        torch.cuda._sleep(int(20_000 * cycles))
        began = time.perf_counter()
        fn(i % GROUPS)
        times.append((time.perf_counter() - began) * 1e6)
        torch.cuda.synchronize()
    return statistics.median(times)


def _job_side_streams(state):
    """The first launches (HIP binds a stream to a hardware queue): main, side stream; ms of 1 ms on both at once."""
    from aiter.ops.flydsl.mega_moe_tp_gfx942 import _side_stream
    dev = state.device
    main, cycles, side = torch.cuda.current_stream(dev), _cycles_per_us(dev), _side_stream(dev)
    with torch.cuda.stream(side):
        torch.cuda._sleep(1000)
    torch.cuda.synchronize(dev)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record(main)
    torch.cuda._sleep(int(1000 * cycles))
    side.wait_event(start)
    with torch.cuda.stream(side):
        torch.cuda._sleep(int(1000 * cycles))
    main.wait_stream(side)
    end.record(main)
    torch.cuda.synchronize(dev)
    return round(start.elapsed_time(end), 2)


class TreeLoader(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """<package>.<name> from src (another tree's aiter/ops/flydsl): the modules `own` matches and those differing from
    this tree's from src (aiter.ops.flydsl. -> package), the others aliases of this tree's identical modules."""

    def __init__(self, package, src, tree, own):
        self.package, self.src, self.tree, self.own, self.aliases, self.specs = package, src, tree, own, {}, {}

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.package and not fullname.startswith(self.package + "."):
            return None
        rel = fullname[len(self.package) + 1 :]
        base = self.src.joinpath(*rel.split(".")) if rel else self.src
        if (base / "__init__.py").is_file():
            return importlib.util.spec_from_file_location(
                fullname, base / "__init__.py", loader=self, submodule_search_locations=[str(base)])
        file, mine = base.with_suffix(".py"), self.tree.joinpath(*rel.split(".")).with_suffix(".py")
        if not file.is_file():
            return None
        if mine.is_file() and mine.read_bytes() == file.read_bytes() and not re.fullmatch(self.own, rel):
            self.aliases[fullname] = "aiter.ops.flydsl." + rel
        return importlib.util.spec_from_file_location(fullname, file, loader=self)

    def create_module(self, spec):
        if spec.name not in self.aliases:
            return None
        module = importlib.import_module(self.aliases[spec.name])
        self.specs[spec.name] = module.__spec__
        return module

    def exec_module(self, module):
        name = module.__spec__.name
        if name in self.aliases:
            module.__spec__ = self.specs[name]
        elif name != self.package:
            text = Path(module.__spec__.origin).read_text(encoding="utf-8")
            src = re.sub(r"\baiter\.ops\.flydsl\.", self.package + ".", text)
            exec(compile(src, module.__spec__.origin, "exec"), module.__dict__)  # noqa: S102


def ref_module(ref, name):
    """aiter.ops.flydsl.<name> of reference tree `ref` ($REFS[ref][0]) under the package _mega_ref_<ref>."""
    import aiter.ops.flydsl as tree
    package, (env, own) = f"_mega_ref_{ref}", REFS[ref]
    if not any(isinstance(f, TreeLoader) and f.package == package for f in sys.meta_path):
        src = Path(os.environ[env]) / "aiter" / "ops" / "flydsl"
        sys.meta_path.insert(0, TreeLoader(package, src, Path(tree.__file__).parent, own))
    return importlib.import_module(f"{package}.{name}")


def tree_layer(state, shape, mod, raw, shared):
    """This rank's layer of a shape from `mod`, a MegaMoeTPGfx942 module of another tree (ref_module, TreeLoader)."""
    s, (group, cpu) = SHAPES[shape], state.tp[SHAPES[shape].world]
    cfg = mod.MegaMoeTPConfig(rank=state.rank, world_size=s.world, model_dim=s.H, topk=s.topk, inter_dim=s.I,
                              experts=s.E, comm_mode=s.mode, swiglu_limit=LIMIT, max_local_tokens=MAX_TOKENS // s.world)
    weights = {**to_megamoe_layout(raw), **shared_kwargs(shared)}
    return mod.MegaMoeTPGfx942(cfg, **weights, group=group, device=state.device, cpu_group=cpu)


def _ep_setup(state, shape, raw):
    """tingqli's EP layer on this rank's E / world experts at full I (the ranks' TP slices put together), its layer
    table taking the shape; MORI shmem initialized once per process -> (layer, routes module, small_M tokens, full)."""
    import mori.shmem as ms
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4
    s = SHAPES[shape]
    (group, cpu), e, full = state.tp[s.world], s.E // s.world, {}
    for name in ("w1", "w1_scale", "w2", "w2_scale"):
        t = raw[name].view(torch.uint8)
        got = [torch.empty_like(t[:e]) for _ in range(s.world)]
        dist.all_to_all(got, list(t.reshape(s.world, e, *t.shape[1:]).unbind(0)), group=group)
        half = t.shape[1] // 2
        full[name] = torch.cat([g[:, :half] for g in got] + [g[:, half:] for g in got], 1) if name[1] == "1" else \
            torch.cat(got, 2)
    if state.mori is None:
        os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", "8G")
        uid = [ms.shmem_get_unique_id() if state.rank == 0 else None]
        dist.broadcast_object_list(uid, src=0, group=cpu)
        ms.shmem_init_attr(ms.MORI_SHMEM_INIT_WITH_UNIQUEID, state.rank, s.world, uid[0])
        state.mori = ms
    pkg = "kernels.mega_moe_gfx942"
    ref_module("ep", f"{pkg}.protocol").LAYERS[s.H, s.I * s.world] = (s.E, (s.topk,))
    Mega, routes = ref_module("ep", f"{pkg}.mega_moe").MegaMoEGfx942, ref_module("ep", f"{pkg}.routes")
    fp4, e8m0 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu
    w = Mega.prepare_weights(shuffle_weight_a16w4(full["w1"].view(fp4), 16, False),
                             shuffle_scale_a16w4(full["w1_scale"].flatten(0, 1).view(e8m0), e, False),
                             shuffle_weight_a16w4(full["w2"].view(fp4), 16, False),
                             shuffle_scale_a16w4(full["w2_scale"].flatten(0, 1).view(e8m0), e, False))
    kw = dict(zip(("w1", "w1_scale", "w2", "w2_scale"), w), rank=state.rank, world_size=s.world, model_dim=s.H)
    kw |= {"inter_dim": s.I * s.world, "experts": s.E, "topk": s.topk, "max_tok_per_rank": MAX_TOKENS // s.world}
    small = SMALL_M_MAX
    while True:
        try:
            mega = Mega(**kw, swiglu_limit=LIMIT, small_m_mtprs=(small,) if small else (), x_quant="per_token")
            return mega, routes, small, full
        except ValueError:
            if not small:
                raise
            small //= 2


def _job_bench_setup(state, shape, seed, graph, refs):
    """This rank's arms of a shape's cases: ours (graph: GRAPH_LAYERS layers, each on its own weights), with refs pr9 on
    the same weights and on DP shapes ep."""
    state.release()
    if not state.member(shape):
        return None
    began, s, info = time.time(), SHAPES[shape], {}
    state.seed = seed
    weights = [state.weights(shape, variant=v) for v in range(GRAPH_LAYERS if graph else 1)]
    arms = {"ours": [new_layer(state, shape, {**to_megamoe_layout(r), **shared_kwargs(sh)}) for r, sh in weights]}
    if refs and shape in PR9_SHAPES:
        arms["pr9"] = [tree_layer(state, shape, ref_module("pr9", "mega_moe_tp_gfx942"), r, sh) for r, sh in weights]
    bench_state(state, shape, arms, weights)
    if refs and s.mode == "ag_rs":
        try:
            state.bench["ep"] = _ep_setup(state, shape, weights[0][0])
            info["ep"] = f"policy={state.bench['ep'][0].route_policy} small_M<={state.bench['ep'][2]}"
        except Exception as e:  # noqa: BLE001
            info["ep"] = f"unavailable: {e!r}"[:400]
    return {"took": round(time.time() - began, 1), "cycles_per_us": round(state.bench["cycles"], 1), **info}


def bench_state(state, shape, arms, weights):
    """state.bench of the arms ({name: layers}) on `weights`: the ranks' aligning all-reduce, the flush buffer."""
    from aiter.dist.device_communicators import custom_all_reduce as car
    dev, cpu = state.device, state.tp[SHAPES[shape].world][1]
    seq = torch.tensor([car.IPCBufferPool._pool_seq], dtype=torch.int64)
    dist.all_reduce(seq, op=dist.ReduceOp.MAX, group=cpu)
    car.IPCBufferPool._pool_seq = int(seq.item())
    ca, tiny = car.CustomAllreduce(group=cpu, device=dev), torch.ones(64, dtype=torch.bfloat16, device=dev)
    assert not ca.disabled, "custom all-reduce disabled"
    state.bench = {"align": ca, "barrier": lambda: ca.custom_all_reduce(tiny), "cycles": _cycles_per_us(dev),
                   "flush": torch.empty(FLUSH_BYTES // 4, device=dev), "arms": arms, "weights": weights, "ep": None}


def _shared_chain(layer, args, M):
    """ep's shared expert on this rank's rows: our layer's whole shared expert, our kernels (row quant, GEMMs, mid)."""
    from aiter.ops.flydsl import mega_moe_tp_gfx942 as L
    from aiter.ops.flydsl.kernels.mega_moe_tp_gfx942 import common
    (w1, s1, w2, s2), dev, H, cols = layer._shared_full, layer.device, layer.cfg.model_dim, layer.cfg.topk + 1
    xq, xs = torch.empty((M, H), dtype=torch.float8_e4m3fnuz, device=dev), torch.empty(M, device=dev)
    gate_up = torch.empty((M, w1.shape[0]), dtype=torch.bfloat16, device=dev)
    mq, msc = torch.empty((M, w2.shape[1]), dtype=torch.float8_e4m3fnuz, device=dev), torch.empty((M, 1), device=dev)
    loc, out = torch.empty((M, cols), dtype=torch.int32, device=dev), torch.empty((M, H), dtype=torch.bfloat16,
                                                                                    device=dev)
    quant = L._kernel(common.compile_row_quant_fp8, dev.index, H, "bf16")
    mid = L._kernel(common.compile_shared_mid, dev.index, I=w1.shape[0] // 2, KP=w2.shape[1], COLS=cols,
                    E=layer.cfg.experts, SWIGLU_LIMIT=LIMIT, ACT=layer._model.act, LANES=64)

    def chain(g):
        x, tw, ids = args[g]
        layer._launch("q", quant, x, xq, xs, M)
        L._shared_gemm(xq, w1, xs.view(M, 1), s1, gate_up, L._shared_chunk(M, H))
        layer._launch("mid", mid, gate_up, ids, tw, mq, msc, loc, M, 0)
        L._shared_gemm(mq, w2, msc, s2, out)
        return out
    return chain


def _ep_reference(state, shape, full, inputs, shared=None):
    """FP32 reference of ep_routed (with this rank's shared expert slice: ep) on the whole batch: this rank's experts
    at full I, the intermediate per 1 x 128 group of the full I, summed over the ranks."""
    ids, s, parts = inputs[2], SHAPES[shape], []
    k, e = ids[:, : s.topk] - state.rank * (s.E // s.world), s.E // s.world
    local, w = torch.where((k >= 0) & (k < e), k, -1), (full["w1"], full["w1_scale"], full["w2"], full["w2_scale"])
    for r in range(0, ids.shape[0], 2048):  # rows apart: the full I's intermediates in bounded memory
        rows = tuple(t[r : r + 2048] for t in inputs)
        y = reference(rows[0], *w, rows[1][:, : s.topk], local[r : r + 2048], "f32g")
        parts.append(y if shared is None else y + _shared_ref(shape, shared, rows))
    out = torch.cat(parts)
    dist.all_reduce(out, group=state.tp[s.world][0])
    return out


def _timed(state, shape, arms, n, kept=None):
    """n rounds, each arm once a round in rotating order: flush, idle gap, the ranks' alignment, a timed call ->
    ({arm: per call the slowest rank's us}, host us, idle us); kept[arm][g]: the output of a call on group g."""
    b, (group, cpu), names = state.bench, state.tp[SHAPES[shape].world], list(arms)
    host = {a: host_us(lambda g, f=f: (b["barrier"](), f(g)), b["cycles"]) for a, f in arms.items()}
    idle = torch.tensor([max(IDLE_US, 2 * max(host.values()))], dtype=torch.float64)
    dist.all_reduce(idle, op=dist.ReduceOp.MAX, group=cpu)
    state.settle(shape)
    events = {a: [] for a in names}
    for i in range(n):
        for a in names[i % len(names) :] + names[: i % len(names)]:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            b["flush"].zero_()
            torch.cuda._sleep(int(idle.item() * b["cycles"]))
            b["barrier"]()
            start.record()
            y = arms[a](i % GROUPS)
            end.record()
            if kept is not None:
                kept[a][i % GROUPS] = y if a == "ours" else y.clone()
            events[a].append((start, end))
    torch.cuda.synchronize(state.device)
    t = torch.tensor([[x.elapsed_time(y) * 1e3 for x, y in events[a]] for a in names], device=state.device).double()
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
    return dict(zip(names, t.tolist())), host, idle.item()


def _gave_up(state, shape, arms):
    """{arm: error bits} of the arms (name: layers) whose waits on a peer gave up on any rank, their layers reset (the
    next calls valid again)."""
    group = state.tp[SHAPES[shape].world][0]
    bits = torch.tensor([max(f.poll_errors() for f in layers) for layers in arms.values()], device=state.device)
    dist.all_reduce(bits, op=dist.ReduceOp.MAX, group=group)
    out = {a: int(x) for a, x in zip(arms, bits.tolist()) if x}
    for a in out:
        for f in arms[a]:
            f.reset()
    return out


def _warm(state, shape, arms, warmup):
    for i in range(warmup):
        for f in arms.values():
            state.bench["barrier"]()
            f(i % GROUPS)
        state.settle(shape)


def _job_bench(state, case, warmup, iters):
    """One case on state.bench's arms (every arm but pr9 / ep / ep_routed: this layer, e.g. two trees' in tools/ab.py).
    Bytes per call: the weights the batch selects in each arm's layout (ours: the 8-byte A8W4 one; pr9 and ep: their
    tensors'), the shared expert's, x read and y written."""
    shape, M = parse_case(case)
    if not state.member(shape):
        return None
    b, s, dev, graph = state.bench, SHAPES[shape], state.device, bool(re.fullmatch(r".+_g\d+", case))
    group, dp, n = state.tp[s.world][0], s.mode == "ag_rs", GRAPH_LAYERS if graph else 1
    rows = s.world * M if dp else M
    mine = slice(state.rank * M, (state.rank + 1) * M) if dp else slice(0, M)
    fulls = [state.inputs(shape, rows, g) for g in range(GROUPS)]
    args = [tuple(t[mine] for t in full) for full in fulls]
    arms, outs, paths, info, graphs, statics = {}, {}, {}, {}, [], {}
    for name, layers in b["arms"].items():
        if graph:
            static = statics[name] = [[t.clone() for t in args[l % GROUPS]] for l in range(n)]
            o = outs[name] = [torch.empty_like(t[0]) for t in static]
            for layer in layers:
                layer.prepare([-(-M // s.world)])
            calls = [lambda l=l, f=f, st=static, o=o: f.forward(*st[l], out=o[l]) for l, f in enumerate(layers)]
            graphs.append(_capture(dev, calls)[0])
            arms[name], paths[name] = (lambda g, gr=graphs[-1]: gr.replay()), ">".join(layers[0].last_path)
        else:
            arms[name] = lambda g, f=layers[0]: f.forward(*args[g])
    _warm(state, shape, arms, warmup)
    gave_up = _gave_up(state, shape, b["arms"])
    for a in gave_up:
        arms.pop(a)
    if b["ep"] is not None:
        mega, routes, small, full = b["ep"]
        eargs = [(x, tw[:, : s.topk].contiguous(), ids[:, : s.topk].contiguous()) for x, tw, ids in args]
        cands = {p: (lambda g, p=p: mega.forward(*eargs[g], route=p)) for p in (routes.MAIN, routes.HYBRID)}
        if M <= small:
            cands[routes.SMALL_M] = lambda g: mega.forward_small_m(*eargs[g], max_tokens=M)
        _warm(state, shape, cands, warmup)
        kept = {p: [None] * GROUPS for p in cands}
        sel, want = _timed(state, shape, cands, SELECT_ITERS, kept)[0], _ep_reference(state, shape, full, fulls[0])
        bad = torch.tensor([float(not check(kept[p][0], want[mine])["ok"]) for p in cands], device=dev)
        dist.all_reduce(bad, op=dist.ReduceOp.MAX, group=group)
        good = [p for p, x in zip(cands, bad.tolist()) if not x]
        info["ep_select"] = " ".join(f"{p}={statistics.median(v):.1f}{'!' * (p not in good)}" for p, v in sel.items())
        if good:
            path = min(good, key=lambda p: statistics.median(sel[p]))
            chain = _shared_chain(b["arms"]["ours"][0], args, M)
            arms["ep_routed"], arms["ep"] = cands[path], lambda g: cands[path](g) + chain(g)
            paths["ep_routed"] = paths["ep"] = path
            _warm(state, shape, {"ep": arms["ep"]}, warmup)
    for name, layers in b["arms"].items():
        paths.setdefault(name, ">".join(layers[0].last_path))
    kept = None if graph else {a: [None] * GROUPS for a in arms}
    t, host, idle = _timed(state, shape, arms, iters, kept) if arms else ({}, {}, 0.0)
    info |= {"host_us": {a: round(v) for a, v in host.items()}, "idle_us": round(idle)} if not graph else {}
    checks = [(a, l, l % GROUPS, outs[a][l]) for a in arms for l in range(n)] if graph else \
        [(a, 0, g, kept[a][g]) for a in arms for g in range(GROUPS)]
    refs, flags = {}, {a: [0.0] * 5 for a in arms}
    for a, l, g, y in checks:
        if a.startswith("ep"):
            key = (a, g)
            if key not in refs:
                shared = b["weights"][0][1] if a == "ep" else None
                refs[key] = _ep_reference(state, shape, b["ep"][3], fulls[g], shared)[mine]
        else:
            key = (("bf16" if "prefill" in paths[a] else "row") if a == "pr9" else _mid(paths[a]), l, g)
            if key not in refs:
                refs[key] = group_reference(state, shape, *b["weights"][l], fulls[g], key[0])[mine]
        r, same = check(y, refs[key]), True
        if a in b["arms"]:
            same = identical(y, group) if not dp else graph or torch.equal(arms[a](g), y)
        new = (not r["ok"], not same, r["calc_diff"], r["err_ratio"], 0)
        flags[a] = [max(f, float(v)) for f, v in zip(flags[a], new)]
    late = _gave_up(state, shape, {a: f for a, f in b["arms"].items() if a in arms})
    for a, bits in late.items():
        flags[a][4] = bits
    gave_up |= late
    worst = torch.tensor([v for a in arms for v in flags[a]], dtype=torch.float64, device=dev)
    dist.all_reduce(worst, op=dist.ReduceOp.MAX, group=group)
    flags = dict(zip(arms, worst.view(len(arms), 5).tolist()))
    ip, io = -(-s.I // 64) * 64, M * s.H * 4
    picked = [full[2][:, : s.topk].unique().numel() for full in fulls]
    expert = sum(r * (k // 2 + (k // 64 + 3) // 4 * 8 + 4) for r, k in ((2 * ip, s.H), (s.H, ip)))
    per = {a: (expert, 2 * ip * (s.H + 4) + s.H * (-(-ip // 128) * 128 + 4)) for a in arms}
    if "pr9" in arms:
        w = b["arms"]["pr9"][0]._weights
        sizes = {k: v.nbytes for k, v in vars(w).items() if torch.is_tensor(v)}
        shared = sum(v for k, v in sizes.items() if k.startswith("shared_"))
        per["pr9"] = ((sum(sizes.values()) - shared) / w.experts, shared)
    if "ep" in arms:
        ew = sum(b["ep"][0]._W[k].nbytes for k in ("w1", "w1_scale", "w2", "w2_scale")) / (s.E // s.world) / s.world
        per["ep_routed"] = (ew, 0)
        per["ep"] = (ew, sum(x.nbytes for x in b["arms"]["ours"][0]._shared_full))
    flops = 6 * rows * s.H * (s.topk + 1) * s.I
    res = {a: {"us": float("nan"), "p10": float("nan"), "p90": float("nan"), "ok": False, "all": [], "same": False,
               "calc_diff": float("nan"), "err_ratio": float("nan"), "error_flag": bits, "path": paths.get(a, ""),
               "flops": flops, "bytes": 0} for a, bits in gave_up.items() if a not in t}
    for a, v in t.items():
        bad, differs, diff, ratio, bits = flags[a]
        us = [x / n for x in v]
        q = statistics.quantiles(us, n=10, method="inclusive")
        res[a] = {"us": statistics.median(us), "p10": q[0], "p90": q[-1], "ok": not (bad or differs or bits), "all": us,
                  "same": not differs, "calc_diff": diff, "err_ratio": ratio, "error_flag": int(bits), "path": paths[a],
                  "flops": flops * s.topk // (s.topk + 1) if a == "ep_routed" else flops,
                  "bytes": statistics.mean(c * per[a][0] + per[a][1] + io for c in picked)}
    for gr in graphs:
        gr.reset()
    return {"arms": res, "info": info | ({"graph": f"{n} layers"} if graph else {})}


def bench_main(argv=None):
    parser = argparse.ArgumentParser(description="MegaMoeTPGfx942 benchmark")
    parser.add_argument("--cases", nargs="+", default=CASES, help="<shape>_m<M> (eager), <ar shape>_g<M> (CUDA graph)")
    parser.add_argument("--iters", type=int, default=ITERS)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    args = parser.parse_args(argv)
    cases = [c for c in os.environ.get("MF_CASES", "").split(",") if c] or args.cases
    refs = os.environ.get("MF_REFS") == "1"
    key = {c: (bool(re.fullmatch(r".+_g\d+", c)), *parse_case(c)) for c in cases}
    if any(k[1] not in BENCH_ORDER or k[0] and SHAPES[k[1]].mode != "ar" for k in key.values()):
        parser.error("cases: <shape>_m<M> (eager), <ar shape>_g<M> (CUDA graph)")
    if refs and (missing := [env for env, _ in REFS.values() if not os.environ.get(env)]):
        parser.error(f"MF_REFS=1 needs the reference trees: {missing}")
    began, failures, setup, mori, p = time.time(), [], None, None, Pool()
    print(f"INFO seed={SEED} warmup={args.warmup} iters={args.iters} groups={GROUPS} graph_layers={GRAPH_LAYERS} "
          f"refs={refs} cases={len(key)}", flush=True)
    try:
        for case in sorted(key, key=lambda c: (BENCH_ORDER.index(key[c][1]), key[c][0], key[c][2])):
            graph, shape, _ = key[case]
            s, t0 = SHAPES[shape], time.time()
            if s.world > p.world:
                print(f"INFO case={case} skipped ({p.world} GPUs)", flush=True)
                continue
            try:
                ep_world = s.world if refs and s.mode == "ag_rs" else None
                if ep_world and mori not in (None, ep_world):
                    p.close()
                    p, setup, mori = Pool(), None, None
                if not p.procs:
                    if p.start() != "gfx942":
                        raise SystemExit(f"MegaMoeTPGfx942 runs on gfx942 only (found {p.gfx})")
                    beside = max(p.run("side_streams"))
                    print(f"INFO side stream: ms of 1 ms beside 1 ms on the main stream (slowest rank) {beside}")
                    if beside > 1.5:
                        raise SystemExit("the side stream runs behind the main stream")
                if (shape, graph) != setup:
                    got = p.run("bench_setup", SETUP_TIMEOUT, shape=shape, seed=SEED, graph=graph, refs=refs)[0]
                    setup, mori = (shape, graph), ep_world or mori
                    print(f"INFO setup shape={shape} graph={graph} {got}", flush=True)
                r = p.run("bench", CASE_TIMEOUT, case=case, warmup=args.warmup, iters=args.iters)[0]
            except RuntimeError as e:
                failures.append(case)
                setup, mori = None, None
                print(f"FAIL case={case} pool job failed (pool restarted): {str(e)[-3000:]}", flush=True)
                continue
            report(case, r, failures, time.time() - t0)
        p.close()
    finally:
        p.kill()
    print(f"INFO done in {time.time() - began:.0f}s failures={failures}", flush=True)
    if failures:
        raise SystemExit(1)


def report(case, r, failures, took):
    arms = r["arms"]
    ours = arms["ours"]

    def line(a):
        return f"value={arms[a]['us']:.2f} unit=us flops={arms[a]['flops']} bytes={arms[a]['bytes']:.0f}"

    if ours["ok"]:
        print(f"MF_METRIC case={case} {line('ours')}")
    else:
        failures.append(case)
    best = min((a for a in ("pr9", "ep") if a in arms and arms[a]["ok"]), key=lambda a: arms[a]["us"], default=None)
    if best:
        print(f"MF_REF case={case} impl=ref_best {line(best)} best={best} ratio={ours['us'] / arms[best]['us']:.3f}")
        for a in ("pr9", "ep", "ep_routed"):
            if a in arms:
                print(f"MF_REF case={case} impl={a} {line(a)} ok={int(arms[a]['ok'])}")
    for a, v in arms.items():
        bad = "FAIL" if a == "ours" and not v["ok"] else "INFO"
        print(f"{bad} case={case} impl={a} us={v['us']:.2f} p10={v['p10']:.2f} p90={v['p90']:.2f} ok={int(v['ok'])} "
              f"same={int(v['same'])} calc_diff={v['calc_diff']:.2e} err_ratio={v['err_ratio']:.2%} "
              f"error_flag={v['error_flag']} path={v['path']}")
    print(f"INFO case={case} {r['info']} took={took:.0f}s", flush=True)


if __name__ == "__main__":
    bench_main()
