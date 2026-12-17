# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""MegaMoeTPGfx942 on gfx942: tests (pytest; -m basic: the fast subset) and benchmark (python <file> --cases ...)."""

import argparse
import collections
import copy
import dataclasses
import itertools
import multiprocessing
import os
import queue
import re
import socket
import statistics
import time
import traceback
from functools import partial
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
WARMUP, ITERS, GROUPS, GRAPH_REPLAYS = 3, 30, 4, 120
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
mtp_layer_tp4  1:b:DAR 7:blz:DAR 29:bglz:HAR16 61::HAR32 201::HAR32 333::HAR32 1195::HAR64 4097:g:HAR64.HAR64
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
BENCH = ["ds_layer_tp4_m1", "ds_layer_tp4_m16", "ds_layer_tp4_m256", "ds_dp4_m1", "ds_dp4_m4096"]
BENCH += ["mtp_layer_tp4_m1", "mtp_layer_tp4_m64", "mtp_dp4_m1", *(f"pro_layer_tp8_m{1 << i}" for i in range(9))]
BENCH += [f"pro_dp8_m{m}" for m in (1, 2, 8, 32, 512, 4096)] + ["ds_layer_tp4_g1", "ds_layer_tp4_g136"]
BENCH += [f"pro_layer_tp8_g{m}" for m in (1, 8, 16, 64, 136)]
BENCH_ORDER = ("ds_layer_tp4", "ds_dp4", "mtp_layer_tp4", "mtp_dp4", "pro_layer_tp8", "pro_dp8")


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
    ids = torch.rand((tokens, s.E), generator=gen, device=device).topk(s.topk, dim=-1).indices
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
    """FP32 MoE of routed experts, the intermediate in FP8 per row, per 1 x 128 group ("f32g") or so after BF16."""
    xa, rows = quant_rows_fp8(x), {}
    act = x.new_zeros((*topk_ids.shape, w1.shape[1] // 2), dtype=torch.float32)
    for e in topk_ids[topk_ids >= 0].unique().tolist():
        t, s = rows[e] = (topk_ids == e).nonzero(as_tuple=True)
        act[t, s] = _swiglu(xa[t] @ dequant_mxfp4(w1[e], s1[e]).T)
    act = act.bfloat16().float() if mid == "bf16g" else act
    act = quant_rows_fp8(act) if mid == "row" else quant_groups_fp8(act)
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
        self.layers, self.bench, self.mori = {}, None, None

    def member(self, shape):
        return self.rank < SHAPES[shape].world

    def weights(self, shape, variant=0):
        s = SHAPES[shape]
        seed = SEED * 1000 + 100 * SHAPE_INDEX[WEIGHTS_OF.get(shape, shape)] + self.rank + 50 * variant
        raw = make_weights(s.E, s.H, s.I, seed=seed, device=self.device)
        return raw, make_shared_weights(s.H, s.I, seed=seed + 7, device=self.device, blocks=s.blocks)

    def inputs(self, shape, M, g, share=True):
        seed = SEED * 1000 + 500 + 37 * SHAPE_INDEX[shape] + 4 * M + g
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


def group_reference(state, shape, raw, shared, inputs, mid="row"):
    (x, tw, ids), s = inputs, SHAPES[shape]
    out = reference(x, raw["w1"], raw["w1_scale"], raw["w2"], raw["w2_scale"], tw[:, : s.topk], ids[:, : s.topk], mid)
    h = quant_rows_fp8(x) @ dequant_fp8(*shared[:2]).T
    y = (quant_groups_fp8 if mid == "f32g" else quant_rows_fp8)(_swiglu(h)) @ dequant_fp8(*shared[2:]).T
    out += y * torch.where((ids[:, 0] >= 0) & (ids[:, -1] == s.E), tw[:, -1].float(), 0.0).unsqueeze(-1)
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
    return {**check(y, ref), "identical": same, "path": path, "err": layer.poll_errors()}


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
                rows.append({**_verify(state, shape, m, full, out, layer, ">".join(path)), "M": m})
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
    for r in _run(pool, "basic", shape, shape=shape, M=M, flags=flags):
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
        (ds, {"topk": 15}, "ag_rs: at most cross_rank.AG_WIDTH_MAX (15) routing columns"),
        (mtp, {**ag, "hidden": 3584, "ag_rs": T(((4, D()), (None, hp)))}, "ag_rs: H a multiple of cross_rank.AG_CHUNK"),
        (mtp, {**ag, "world": 16, "hidden": 20480, "ag_rs": T(((1, D()), (None, pf)))}, "world one of common.WORLDS"),
        (mtp, {**ag, "world": 2, "hidden": 768, "ag_rs": T(((4, D()), (None, rep(hp, groups=((128, 2), (128, 1))))))},
         "H a multiple of stream.PREP_CHUNK (512)"),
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
    for r in _run(pool, "peer", shape, key=key, M=M):
        for v in (r["warm"], r["late"], r["reset"]):
            assert v["err"] == 0 and v["path"] == r["warm"]["path"] != "" and v["ok"] and v["identical"], r
        if r["rank"] == SHAPES[shape].world - 1:
            assert r["bits"] == 0 and not r["raised"], r
        else:
            assert r["bits"] & need == need and not r["bits"] & ~may and "gave up" in r["raised"] and r["took"] < 5, r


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


def _job_bench_setup(state, shape):
    from aiter.dist.device_communicators import custom_all_reduce as car
    state.release()
    if not state.member(shape):
        return None
    began, dev, cpu = time.time(), state.device, state.tp[SHAPES[shape].world][1]
    raw, shared = state.weights(shape)
    state.layers[shape] = new_layer(state, shape, {**to_megamoe_layout(raw), **shared_kwargs(shared)}), raw, shared
    seq = torch.tensor([car.IPCBufferPool._pool_seq], dtype=torch.int64)
    dist.all_reduce(seq, op=dist.ReduceOp.MAX, group=cpu)
    car.IPCBufferPool._pool_seq = int(seq.item())
    ca, tiny = car.CustomAllreduce(group=cpu, device=dev), torch.ones(64, dtype=torch.bfloat16, device=dev)
    assert not ca.disabled, "custom all-reduce disabled"
    state.bench = {"align": ca, "barrier": lambda: ca.custom_all_reduce(tiny), "cycles": _cycles_per_us(dev)}
    state.bench["flush"] = torch.empty(FLUSH_BYTES // 4, device=dev)
    return {"took": round(time.time() - began, 1), "cycles_per_us": round(state.bench["cycles"], 1)}


def _job_bench(state, case, warmup, iters):
    """Eager: each call after a 512 MiB flush, an idle gap and the ranks' alignment; graph: GROUPS calls replayed back
    to back. Outputs checked; median of the slowest rank; bytes: weights in the 8-byte A8W4 layout, x and y."""
    shape, M = parse_case(case)
    if not state.member(shape):
        return None
    (layer, raw, shared), s, b, dev = state.layers[shape], SHAPES[shape], state.bench, state.device
    mine = slice(state.rank * M, (state.rank + 1) * M) if s.mode == "ag_rs" else slice(0, M)
    fulls = [state.inputs(shape, s.world * M if s.mode == "ag_rs" else M, g) for g in range(GROUPS)]
    args = [tuple(t[mine] for t in full) for full in fulls]
    call = lambda g: layer.forward(*args[g])
    outs, graph, group = [None] * GROUPS, re.fullmatch(r".+_g\d+", case), state.tp[s.world][0]
    def aligned(g):
        b["barrier"]()
        outs[g] = call(g)
    if graph:
        layer.prepare([-(-M // s.world)])
        iters = GRAPH_REPLAYS
    state.settle(shape)
    for i in range(warmup * (GROUPS if graph else 1)):
        aligned(i % GROUPS)
        if not graph or i % GROUPS == GROUPS - 1:
            state.settle(shape)
    events = [[torch.cuda.Event(enable_timing=True) for _ in range(2)] for _ in range(iters)]
    if graph:
        graph, outs = _capture(dev, [lambda g=g: call(g) for g in range(GROUPS)])
        state.settle(shape)
        for _ in range(2):
            b["barrier"]()
            graph.replay()
        state.settle(shape)
        b["barrier"]()
        for _ in range(2):
            graph.replay()
        for start, end in events:
            start.record()
            graph.replay()
            end.record()
        path, again, info = ">".join(layer.last_path), None, f"graph={GROUPS}x{GRAPH_REPLAYS}"
    else:
        path, host = ">".join(layer.last_path), host_us(aligned, b["cycles"])
        idle = torch.tensor([max(IDLE_US, 2 * host)], dtype=torch.float64)
        dist.all_reduce(idle, op=dist.ReduceOp.MAX, group=state.tp[s.world][1])
        state.settle(shape)
        for i, (start, end) in enumerate(events):
            b["flush"].zero_()
            torch.cuda._sleep(int(idle.item() * b["cycles"]))
            b["barrier"]()
            start.record()
            outs[i % GROUPS] = call(i % GROUPS)
            end.record()
        again, info = call if s.mode == "ag_rs" else None, f"host_us={host:.0f} idle_us={idle.item():.0f}"
    torch.cuda.synchronize(dev)
    flags = [0.0] * 5
    for g, full in enumerate(fulls):
        y = outs[g].clone()
        r = check(y, group_reference(state, shape, raw, shared, full, _mid(path))[mine])
        same = torch.equal(again(g), y) if again else identical(y, group)
        flags = [max(a, float(v)) for a, v in zip(flags, (not r["ok"], not same, r["calc_diff"], r["err_ratio"], 0))]
    flags[4] = max(layer.error_flag().abs().max().item(), layer.poll_errors())
    us = [a.elapsed_time(e) * 1e3 / (GROUPS if graph else 1) for a, e in events]
    worst = torch.tensor(us + flags, dtype=torch.float64, device=dev)
    dist.all_reduce(worst, op=dist.ReduceOp.MAX, group=group)
    *worst, bad, differs, diff, ratio, bits = worst.tolist()
    q, ip = statistics.quantiles(worst, n=10, method="inclusive"), -(-s.I // 64) * 64
    if graph:
        graph.reset()
    expert = sum(n * (k // 2 + (k // 64 + 3) // 4 * 8 + 4) for n, k in ((2 * ip, s.H), (s.H, ip)))
    weights = [f[2][:, : s.topk].unique().numel() * expert + 2 * ip * (s.H + 4) + s.H * (-(-ip // 128) * 128 + 4)
               for f in fulls]
    return {"us": statistics.median(worst), "p10": q[0], "p90": q[-1], "ok": not bad, "same": not differs,
            "calc_diff": diff, "err_ratio": ratio, "error_flag": int(bits), "path": path, "info": info,
            "flops": 6 * fulls[0][0].shape[0] * s.H * (s.topk + 1) * s.I, "bytes": statistics.mean(
                w + M * s.H * 4 for w in weights)}


def bench_main(argv=None):
    parser = argparse.ArgumentParser(description="MegaMoeTPGfx942 benchmark")
    parser.add_argument("--cases", nargs="+", default=BENCH, help="<shape>_m<M> (eager), <ar shape>_g<M> (CUDA graph)")
    parser.add_argument("--iters", type=int, default=ITERS)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    args = parser.parse_args(argv)
    key = {c: (bool(re.fullmatch(r".+_g\d+", c)), *parse_case(c)) for c in args.cases}
    if any(k[1] not in BENCH_ORDER or k[0] and SHAPES[k[1]].mode != "ar" for k in key.values()):
        parser.error("cases: <shape>_m<M> (eager), <ar shape>_g<M> (CUDA graph)")
    began, failures, shape = time.time(), [], None
    print(f"INFO seed={SEED} warmup={args.warmup} iters={args.iters} groups={GROUPS} cases={len(key)}", flush=True)
    p = Pool()
    try:
        if p.start() != "gfx942":
            raise SystemExit(f"MegaMoeTPGfx942 runs on gfx942 only (found {p.gfx})")
        beside = max(p.run("side_streams"))
        print(f"INFO side stream: ms of 1 ms beside 1 ms on the main stream (slowest rank) {beside}", flush=True)
        if beside > 1.5:
            raise SystemExit("the side stream runs behind the main stream")
        for case in sorted(key, key=lambda c: (key[c][0], BENCH_ORDER.index(key[c][1]), key[c][2])):
            if SHAPES[key[case][1]].world > p.world:
                print(f"INFO case={case} skipped ({p.world} GPUs)", flush=True)
                continue
            if key[case][1] != shape:
                shape = key[case][1]
                print(f"INFO setup shape={shape} {p.run('bench_setup', shape=shape)[0]}", flush=True)
            t0, r = time.time(), p.run("bench", case=case, warmup=args.warmup, iters=args.iters)[0]
            if r["ok"] and r["same"] and not r["error_flag"]:
                print(f"MF_METRIC case={case} value={r['us']:.2f} unit=us flops={r['flops']} bytes={r['bytes']:.0f}")
            else:
                failures.append(case)
            print(f"{'FAIL' if failures[-1:] == [case] else 'INFO'} case={case} path={r['path']} p10={r['p10']:.2f} "
                  f"p90={r['p90']:.2f} calc_diff={r['calc_diff']:.2e} err_ratio={r['err_ratio']:.2%} same={r['same']} "
                  f"error_flag={r['error_flag']} {r['info']} took={time.time() - t0:.0f}s", flush=True)
        p.close()
    finally:
        p.kill()
    print(f"INFO done in {time.time() - began:.0f}s failures={failures}", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    bench_main()
