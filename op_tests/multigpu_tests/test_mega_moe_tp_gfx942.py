# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Tests and benchmark of MegaMoeTPGfx942 (aiter/ops/flydsl/mega_moe_tp_gfx942.py) on gfx942, on its supported shapes.

Region 1, basic tests (``pytest <file> -m basic``): every path of the layer, one row each (PATHS; the TP8 shapes' paths
again). Region 2, other tests (``-m "not basic"``): the other rows of PATHS (the MTP layer's, the tiers' bounds), then
what no shape covers. Region 3, the benchmark (``python <file>``): 101 cases (the 66 SPEC ones and ds_dp4 M_r 1280
first) against a8w4_ptpc, then
the DeepSeek-V4-Pro cases (DP8 also against ROCm/aiter#8530's EP8 MegaMoEGfx942), then CUDA graph cases (sglang's
decode), then the w2h_only layers' (W2H_ONLY). Every rank of a group gets the same inputs and its own weight slice; the
reference is independent FP32 torch summed over the group; min(8, GPUs) pool processes run it (rank r: GPU r; the TP8
rows skip on fewer than 8).
"""

import argparse
import collections
import dataclasses
import importlib
import importlib.abc
import importlib.util
import itertools
import multiprocessing
import os
import queue
import re
import socket
import statistics
import sys
import time
import traceback
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

SEED = int(os.environ.get("MF_SEED", "0"))
# world, hidden, routed experts, topk, per-rank inter_dim, comm_mode (ag_rs: every rank passes its own M_r tokens);
# Qwen3.8-Flash-Next TP2 / TP4: expert 512, its fused shared one, in every last slot; ds: DeepSeek-V4.1-Flash TP4 and
# its MTP layer, DeepSeek-V4-Pro TP8: + an FP8 shared expert E in a last column, SwiGLU limit; blocks: its scales E8M0
# per blocks x blocks block (0: f32 per row).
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
WEIGHTS_OF = {  # the ar layer's
    "ds_dp4": "ds_layer_tp4",
    "mtp_dp4": "mtp_layer_tp4",
    "pro_dp8": "pro_layer_tp8",
}
LIMIT, ROUTED_SCALING = 10.0, 1.5
MAX_TOKENS, POOL_MIN, POOL_MAX = 1 << 15, 4, 8
FP8_MAX, FP8_OCP_MAX = 240.0, 448.0
CALC_DIFF_MAX, MAX_ERR_RATIO = 1e-3, 0.045
E2M1 = [s * v for s in (1.0, -1.0) for v in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)]
START_TIMEOUT, JOB_TIMEOUT, GRACE = 300, 900, 30


def parse_case(name):
    """(shape, M) of a case <shape>_m<M>, or of a CUDA graph one <shape>_g<M> (graph_case, Region 3); shape: one of
    SHAPES or of W2H_ONLY (its layer w2h_only)."""
    hit = re.fullmatch(r"(.+)_[mg](\d+)", name)
    assert hit and (hit[1] in SHAPES or hit[1] in W2H_ONLY), f"unknown shape in case {name!r}"
    return hit[1], int(hit[2])


def graph_case(name):
    return re.fullmatch(r".+_g\d+", name) is not None


def weight_seed(shape, rank, variant=0):
    index = SHAPE_INDEX[WEIGHTS_OF.get(shape, shape)]
    return SEED * 1000 + 100 * index + rank + 50 * variant


def input_seed(shape, M, g):
    return SEED * 1000 + 500 + 37 * SHAPE_INDEX[shape] + 4 * M + g


# ==== Weights, inputs and the independent FP32 reference (torch only, no kernel under test) ==========================
def make_weights(experts, hidden, inter, *, seed, device):
    """Random BF16 weights (std 1/sqrt(K)) quantized per expert to standard MXFP4; w1's rows: gate, then up."""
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
    """Standard MXFP4 -> the MegaMoeTP layout (shuffle_weight(16, 16), e8m0_shuffle)."""
    from aiter.ops.shuffle import shuffle_weight
    from aiter.utility.fp4_utils import e8m0_shuffle

    out = {n: shuffle_weight(w[n], layout=(16, 16)) for n in ("w1", "w2")}
    out.update({n: e8m0_shuffle(w[n].flatten(0, 1)) for n in ("w1_scale", "w2_scale")})
    return out


def _fp8(v, blocks):
    """f32 [N, K] -> E4M3FN (RNE), scales: f32 amax / 448 per row (1 for 0), ``blocks``: E8M0 per blocks x blocks."""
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
    """A rank's slice of a random FP8 shared expert (_fp8 of BF16, std 1/sqrt(K)): w1 [2I, H], scales, w2, scales."""
    gen = torch.Generator(device=device).manual_seed(seed)
    dims = ((2 * inter, hidden), (hidden, inter))
    v = [torch.randn(d, generator=gen, device=device) * d[1] ** -0.5 for d in dims]
    return tuple(t for x in v for t in _fp8(x.bfloat16().float(), blocks))


def shared_kwargs(shared):
    names = ("shared_w1", "shared_w1_scale", "shared_w2", "shared_w2_scale")
    return {} if shared is None else dict(zip(names, shared))


def make_inputs(shape, tokens, *, seed, device):
    """(x BF16 [M, H] ~ N(0, 1), topk_weight, topk_ids). Qwen3.8: [M, topk], expert E - 1 in every last slot weighted
    sigmoid(randn), the others distinct uniform in [0, E - 1) weighted by the softmax of random logits. DeepSeek-V4.1:
    [M, topk + 1], that softmax times ROUTED_SCALING, then expert E weighted 1."""
    s = SHAPES[shape]
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((tokens, s.H), generator=gen, device=device).to(torch.bfloat16)
    k, n = (s.topk, s.E) if s.ds else (s.topk - 1, s.E - 1)
    ids = torch.rand((tokens, n), generator=gen, device=device).topk(k, dim=-1).indices
    logits = torch.randn((tokens, k), generator=gen, device=device)
    weights = torch.softmax(logits, dim=-1)
    if s.ds:
        last, weights = torch.ones_like(weights[:, :1]), weights * ROUTED_SCALING
    else:
        last = torch.sigmoid(torch.randn((tokens, 1), generator=gen, device=device))
    ids = torch.cat([ids, torch.full_like(ids[:, :1], n)], dim=1).to(torch.int32)
    return x, torch.cat([weights, last], dim=1).float().contiguous(), ids.contiguous()


def dequant_mxfp4(q, scale):
    """Standard MXFP4 [..., N, K/2] + E8M0 [..., N, K/32] -> exact float32 [..., N, K]."""
    b = q.view(torch.uint8)
    nib = torch.stack([b & 0xF, b >> 4], dim=-1).flatten(-2).long()
    value = torch.tensor(E2M1, dtype=torch.float32, device=b.device)[nib]
    factor = torch.exp2(scale.view(torch.uint8).to(torch.float64) - 127).float()
    return value * factor.repeat_interleave(32, dim=-1)


def dequant_fp8(w, scale):
    """FP8 [N, K] with float32 per-row or E8M0 square block scales -> exact float32."""
    if scale.dtype == torch.float32:
        return w.float() * scale.reshape(-1, 1)
    factor = torch.exp2(scale.view(torch.uint8).double() - 127).float()
    b = w.shape[0] // scale.shape[0]
    return w.float() * factor.repeat_interleave(b, 0).repeat_interleave(b, 1)


def quant_rows_fp8(t):
    """Rows to FP8 E4M3FNUZ and back: scale = amax / 240 (1 for 0), RNE(x / scale), IEEE divisions."""
    t = t.float()
    amax = t.abs().amax(dim=-1, keepdim=True)
    scale = amax / torch.full_like(amax, FP8_MAX)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    return (t / scale).to(torch.float8_e4m3fnuz).float() * scale


def quant_groups_fp8(t, group):
    """quant_rows_fp8 of each row's groups of ``group`` columns (EP_REF quantizes x and the intermediate so)."""
    return quant_rows_fp8(t.reshape(*t.shape[:-1], -1, group)).reshape(t.shape)


def _swiglu(h, limit):
    """SiLU(gate) * up of [rows, 2I]; a SwiGLU limit L > 0 clamps gate <= L, |up| <= L first."""
    gate, up = h.chunk(2, dim=-1)
    if limit > 0:
        gate, up = gate.clamp(max=limit), up.clamp(min=-limit, max=limit)
    return torch.nn.functional.silu(gate) * up


def reference(x, w1, s1, w2, s2, topk_weight, topk_ids, limit=0.0, mid="row"):
    """Independent FP32 MoE of one rank's routed experts -> float32 [M, H]: FP8 per-token input, _swiglu quantized to
    FP8 per (token, slot) row from its f32 values ("row"), its BF16 rounding ("bf16") or not ("none"), the routing
    weights after Down, summed per token in expert order; "g128": the input and _swiglu per 1 x 128 group instead.
    Id -1 masks a route."""
    xa, rows = (quant_groups_fp8(x, 128) if mid == "g128" else quant_rows_fp8(x)), {}
    act = x.new_zeros((*topk_ids.shape, w1.shape[1] // 2), dtype=torch.float32)
    for e in topk_ids[topk_ids >= 0].unique().tolist():
        t, s = rows[e] = (topk_ids == e).nonzero(as_tuple=True)
        act[t, s] = _swiglu(xa[t] @ dequant_mxfp4(w1[e], s1[e]).T, limit)
    if mid == "g128":
        act = quant_groups_fp8(act, 128)
    elif mid != "none":
        act = quant_rows_fp8(act.bfloat16().float() if mid == "bf16" else act)
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for e, (t, s) in rows.items():
        y = act[t, s] @ dequant_mxfp4(w2[e], s2[e]).T
        out.index_add_(0, t, y * topk_weight[t, s].float().unsqueeze(-1))
    return out


def reference_rank(shape, raw, shared, x, topk_weight, topk_ids, mid="row"):
    """This rank's FP32 share of the output: ``reference`` of its routed experts plus its shared expert slice, weighted
    by ATOM's rule: the last column's weight where ids[0] >= 0 and ids[-1] is E."""
    s = SHAPES[shape]
    k, limit = s.topk, LIMIT if s.ds else 0.0
    w = (raw["w1"], raw["w1_scale"], raw["w2"], raw["w2_scale"])
    out = reference(x, *w, topk_weight[:, :k], topk_ids[:, :k], limit, mid)
    if shared is not None:
        h = quant_rows_fp8(x) @ dequant_fp8(*shared[:2]).T
        y = quant_rows_fp8(_swiglu(h, limit)) @ dequant_fp8(*shared[2:]).T
        live = (topk_ids[:, 0] >= 0) & (topk_ids[:, -1] == s.E)
        out += y * torch.where(live, topk_weight[:, -1].float(), 0.0).unsqueeze(-1)
    return out


def check(out, ref):
    """Acceptance: finite, calc_diff <= CALC_DIFF_MAX (float64), max|out - ref| <= MAX_ERR_RATIO max|ref|."""
    o, r = out.double(), ref.double()
    if not bool(torch.isfinite(o).all()):
        return {"ok": False, "calc_diff": float("inf"), "err_ratio": float("inf")}
    den = (o * o + r * r).sum()
    diff = 0.0 if den == 0 else (1 - 2 * (o * r).sum() / den).item()
    err = (o - r).abs().max().item() if o.numel() else 0.0
    top = r.abs().max().item() if r.numel() else 0.0
    ratio = err / top if top else (0.0 if err == 0 else float("inf"))
    ok = diff <= CALC_DIFF_MAX and ratio <= MAX_ERR_RATIO
    return {"ok": ok, "calc_diff": diff, "err_ratio": ratio}


def new_layer(state, shape, weights, comm=None, **cfg):
    """This rank's MegaMoeTPGfx942 of a shape (comm: (group, cpu_group), default its TP groups; cfg: config fields)."""
    from aiter.ops.flydsl.mega_moe_tp_gfx942 import MegaMoeTPConfig, MegaMoeTPGfx942

    s, limit = SHAPES[shape], LIMIT if SHAPES[shape].ds else None
    args = {"rank": state.rank, "world_size": s.world, "model_dim": s.H, "topk": s.topk}
    args |= {"inter_dim": s.I, "experts": s.E, "comm_mode": s.mode}
    args |= {"swiglu_limit": limit, "max_local_tokens": MAX_TOKENS // s.world, **cfg}
    group, cpu = comm or state.tp[s.world]
    kw = {"group": group, "device": state.device, "cpu_group": cpu}
    return MegaMoeTPGfx942(MegaMoeTPConfig(**args), **weights, **kw)


# ==== Worker pool: min(POOL_MAX, GPUs) processes, rank r on GPU r, kept for the session ===============================
class Pool:
    """``run(job, **kw)``: ``_job_<job>(state, **kw)`` on every rank, the per-rank results. A failed job (exception,
    dead or silent rank) kills the pool and raises with the ranks' tracebacks."""

    def __init__(self, world=None):
        world = world or min(POOL_MAX, torch.cuda.device_count())
        self.world, self.procs, self.seq = world, [], 0

    def start(self):
        if not self.procs:
            ctx = multiprocessing.get_context("spawn")
            self.tasks = [ctx.Queue() for _ in range(self.world)]
            self.results = ctx.Queue()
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
            if errors:  # the others may wait on the failed rank in a collective
                deadline = min(deadline, time.monotonic() + GRACE)
        if errors or len(got) < self.world:
            silent = sorted(set(range(self.world)) - set(got) - set(errors))
            self.kill()
            lines = [f"pool job {seq!r} failed; no answer from ranks {silent}"]
            lines += [f"--- rank {r} ---\n{tb}" for r, tb in sorted(errors.items())]
            raise RuntimeError("\n".join(lines))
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
        cache = os.environ.get("FLYDSL_RUNTIME_CACHE_DIR")
        if cache:  # one cache per rank: the ranks compile the same kernels concurrently
            os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = os.path.join(cache, f"rank{rank}")
            os.makedirs(os.environ["FLYDSL_RUNTIME_CACHE_DIR"], exist_ok=True)
        torch.cuda.set_device(rank)
        # No device_id: with an eagerly initialized default group, torch makes the non-members of every new
        # sub-group (gloo ones too) enter an NCCL split that the members of a gloo group never join (hang).
        dist.init_process_group("nccl", rank=rank, world_size=world)
        state = Rank(rank, world, torch.device("cuda", rank))
        results.put(("ready", rank, True, state.gfx))
    except BaseException:  # noqa: BLE001 (reported to the parent)
        results.put(("ready", rank, False, traceback.format_exc()))
        return
    while True:
        try:
            item = tasks.get(timeout=10)
        except queue.Empty:
            if os.getppid() != ppid:  # orphaned
                return
            continue
        if item is None:
            break
        seq, job, kw = item
        try:
            results.put((seq, rank, True, globals()[f"_job_{job}"](state, **kw)))
        except BaseException:  # noqa: BLE001 (reported to the parent)
            results.put((seq, rank, False, traceback.format_exc()))
    state.release()
    if state.mori is not None:
        state.mori.shmem_finalize()
    dist.destroy_process_group()


class Rank:
    """Per-process state: the TP groups, the layers (with their reference weights) by shape, benchmark state, MORI
    shmem once EP_REF ran."""

    def __init__(self, rank, world, device):
        from aiter.jit.utils.chip_info import get_gfx_runtime

        self.rank, self.world, self.device = rank, world, device
        self.gfx = get_gfx_runtime()
        # size -> (RCCL group, gloo group) of ranks [0, size); created by every rank in the same order (collective)
        self.tp = {}
        for size in (s for s in (2, 4, 8) if s <= world):
            ranks = list(range(size))
            group = None if size == world else dist.new_group(ranks)
            self.tp[size] = (group, dist.new_group(ranks, backend="gloo"))
        self.layers, self.bench, self.mori = {}, None, None

    def member(self, shape):
        return self.rank < SHAPES[shape].world

    def weights(self, shape, variant=0):
        """This rank's slice of the shape's weights: (routed standard MXFP4, shared or None)."""
        s, seed = SHAPES[shape], weight_seed(shape, self.rank, variant)
        raw = make_weights(s.E, s.H, s.I, seed=seed, device=self.device)
        if not s.ds:
            return raw, None
        kw = {"seed": seed + 7, "device": self.device, "blocks": s.blocks}
        return raw, make_shared_weights(s.H, s.I, **kw)

    def build(self, shape):
        """(layer, routed weights, shared weights or None) of this rank (collective)."""
        raw, shared = self.weights(shape)
        weights = {**to_megamoe_layout(raw), **shared_kwargs(shared)}
        return new_layer(self, shape, weights), raw, shared

    def inputs(self, shape, M, g, share=True):
        """Input group g of M rows of a shape; ``share``: rank 0's on every rank of the group (collective)."""
        seed = input_seed(shape, M, g)
        x, tw, ids = make_inputs(shape, M, seed=seed, device=self.device)
        for t in (x, tw, ids) if share else ():
            dist.broadcast(t, src=0, group=self.tp[SHAPES[shape].world][0])
        return x, tw, ids

    def release(self):
        """Collective over each group this rank uses: free the benchmark state and every layer."""
        if self.bench is not None:
            self.bench.pop("comm").close()
            self.bench = None
        for shape in sorted(self.layers):
            self.layers.pop(shape)[0].close()
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()


def identical(t, group):
    """Whether t is bitwise the same on every rank of the group (collective)."""
    t0 = t.contiguous().clone()
    dist.broadcast(t0, src=0, group=group)
    same = torch.tensor([int(torch.equal(t0, t))], dtype=torch.int32, device=t.device)
    dist.all_reduce(same, op=dist.ReduceOp.MIN, group=group)
    return bool(same.item())


def group_reference(state, shape, raw, shared, inputs, mid="row"):
    """The FP32 reference of a whole batch: ``reference_rank`` summed over the group (collective)."""
    ref = reference_rank(shape, raw, shared, *inputs, mid=mid)
    dist.all_reduce(ref, group=state.tp[SHAPES[shape].world][0])
    return ref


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


def _skip_wide(pool, shape):
    if SHAPES[_base(shape)].world > pool.world:
        pytest.skip(f"{shape} needs {SHAPES[_base(shape)].world} GPUs, the pool {pool.world}")


# Built on the default groups (None) when their world is the pool's: covers the layer's own gloo group.
ON_DEFAULT_GROUPS = ("mtp_layer_tp4", "pro_layer_tp8")
# Layers with only the H-split w2 (MegaMoeTPGfx942(w2h_only=True), README 3.1): name -> the shape whose weights,
# inputs and reference they take (rows, graph, waits and garbage as that shape's; built on other weights, then
# set_weights: _layer; basic rows also compare its output and that the layer holds no TP-layout w2).
W2H_ONLY = {"ds_w2h_tp4": "ds_layer_tp4", "ds_w2h_dp4": "ds_dp4"}
# sglang's ar instance of DeepSeek-V4.1 (max_local_tokens AR_TOKENS: decode and short batches, M <= 1024): name -> the
# layer whose converted weights it takes (MegaMoeTPGfx942(weights_from=...), README 2: no conversion, no copy; with
# its w2h_only), or None: its own (no shared Down rows in w2_scale: no batch reaches shared_in_downtp_min_m). Rows,
# inputs and reference as ds_layer_tp4's; basic rows also compare its output (bitwise) and that it holds only the
# lender's weight tensors. ds_w2h_borrow_dp_tp4: sglang's pair with both instances w2h_only (the ar one on the ag_rs
# one's weights).
AR_TOKENS = 256
AR_SMALL = {"ds_ar256_tp4": None, "ds_borrow_tp4": "ds_dp4", "ds_w2h_borrow_tp4": "ds_w2h_tp4"}
AR_SMALL |= {"ds_w2h_borrow_dp_tp4": "ds_w2h_dp4"}


def _base(shape):
    return "ds_layer_tp4" if shape in AR_SMALL else W2H_ONLY.get(shape, shape)


def _layer(state, shape):
    """This rank's (layer, routed weights, shared weights) of a shape, built once (collective). ON_DEFAULT_GROUPS:
    see there; mtp_layer_tp4 and W2H_ONLY: built on other weights, then set_weights (W2H_ONLY: every rank's w2 and
    shared w2 rows exchanged again). W2H_ONLY: its shape's weights, w2h_only (a constructor keyword, with them);
    AR_SMALL: see there (a lender's weights are its shape's)."""
    if shape in AR_SMALL and AR_SMALL[shape] and shape not in state.layers:
        lender, raw, shared = _layer(state, AR_SMALL[shape])
        kw = {"weights_from": lender, "w2h_only": lender._w2h_only}
        state.layers[shape] = (new_layer(state, _base(shape), kw, max_local_tokens=AR_TOKENS), raw, shared)
    if shape not in state.layers:
        later = shape == "mtp_layer_tp4" or shape in W2H_ONLY
        default = shape in ON_DEFAULT_GROUPS and SHAPES[shape].world == state.world
        raw, shared = state.weights(_base(shape), variant=int(later))
        weights = {**to_megamoe_layout(raw), **shared_kwargs(shared)}
        if shape in W2H_ONLY:
            weights["w2h_only"] = True
        cfg = {"max_local_tokens": AR_TOKENS} if shape in AR_SMALL else {}
        layer = new_layer(state, _base(shape), weights, comm=(None, None) if default else None, **cfg)
        if later:
            raw, shared = state.weights(_base(shape))
            layer.set_weights(**to_megamoe_layout(raw), **shared_kwargs(shared))
        state.layers[shape] = (layer, raw, shared)
    return state.layers[shape]


def _batch(state, shape, M, g, masked=False):
    """Input group g of case (shape, M) with BF16-exact routing weights: (the whole batch -- ag_rs world * M_r rows --,
    the layer's arguments: ag_rs this rank's rows). ``masked`` (from 3 rows on): ids -1 for the last token (padding),
    the first token's first route and a middle token's last column."""
    s, dp = SHAPES[_base(shape)], SHAPES[_base(shape)].mode == "ag_rs"
    x, tw, ids = state.inputs(_base(shape), s.world * M if dp else M, g)
    if masked and ids.shape[0] >= 3:
        ids = ids.clone()
        ids[-1], ids[0, 0], ids[ids.shape[0] // 2, -1] = -1, -1, -1
    full = (x, tw.bfloat16().float(), ids)
    mine = tuple(t[state.rank * M : (state.rank + 1) * M] for t in full)
    return full, mine if dp else full


def _quant_slice_groups(t):
    """quant_rows_fp8 of each row's 1 x 128 groups of the rank's I slice, the last group narrower (128 x 4 + 64 for
    576)."""
    return torch.cat([quant_rows_fp8(g) for g in t.split(128, dim=-1)], dim=-1)


def _reference_g(x, w1, s1, w2, s2, topk_weight, topk_ids, limit, bf16=True):
    """``reference`` whose _swiglu is quantized per 1 x 128 group of the rank's slice (_quant_slice_groups): from its
    BF16 rounding, M6's H-split intermediate (HSPLIT_G128), or (``bf16`` False) from its f32 values."""
    xa, rows = quant_rows_fp8(x), {}
    act = x.new_zeros((*topk_ids.shape, w1.shape[1] // 2), dtype=torch.float32)
    for e in topk_ids[topk_ids >= 0].unique().tolist():
        t, s = rows[e] = (topk_ids == e).nonzero(as_tuple=True)
        act[t, s] = _swiglu(xa[t] @ dequant_mxfp4(w1[e], s1[e]).T, limit)
    act = _quant_slice_groups(act.bfloat16().float() if bf16 else act)
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for e, (t, s) in rows.items():
        y = act[t, s] @ dequant_mxfp4(w2[e], s2[e]).T
        out.index_add_(0, t, y * topk_weight[t, s].float().unsqueeze(-1))
    return out


def _group_reference(state, shape, raw, shared, inputs, mid):
    """group_reference, also of mid "bf16g" (_reference_g; its shared expert as reference_rank's) and "f32g" (the
    stream tier's H-split's: _reference_g of the f32 intermediate, the shared expert's quantized so too). Collective."""
    if mid not in ("bf16g", "f32g"):
        return group_reference(state, shape, raw, shared, inputs, mid)
    s, (x, topk_weight, topk_ids) = SHAPES[shape], inputs
    k, limit = s.topk, LIMIT if s.ds else 0.0
    w = (raw["w1"], raw["w1_scale"], raw["w2"], raw["w2_scale"])
    ref = _reference_g(x, *w, topk_weight[:, :k], topk_ids[:, :k], limit, bf16=mid == "bf16g")
    if shared is not None:
        h = quant_rows_fp8(x) @ dequant_fp8(*shared[:2]).T
        quant = _quant_slice_groups if mid == "f32g" else quant_rows_fp8
        y = quant(_swiglu(h, limit)) @ dequant_fp8(*shared[2:]).T
        live = (topk_ids[:, 0] >= 0) & (topk_ids[:, -1] == s.E)
        ref += y * torch.where(live, topk_weight[:, -1].float(), 0.0).unsqueeze(-1)
    dist.all_reduce(ref, group=state.tp[s.world][0])
    return ref


def _stream_g128(path):
    """Whether path ran the stream tier's H-split Down on a mid per 1 x 128 group: its label
    a8w4_down_stream_h_bm{BM}[_sh]_g128."""
    return any(k.startswith("a8w4_down_stream_h") and k.endswith("_g128") for k in path.split(">"))


def _mid(shape, M, path):
    """The reference's intermediate of PATHS row (shape, M) that ran path: the H-split's (its Down a8w4_down_lm) is per
    1 x 128 group of each rank's slice ("bf16g") while the layer's HSPLIT_G128 is on (M6), the stream tier's H-split's
    so from its f32 values ("f32g") where its Down says so (_stream_g128), else the row's column."""
    from aiter.ops.flydsl import mega_moe_tp_gfx942 as L

    q = PATH_OF[shape, M][1]
    if _stream_g128(path):
        return "f32g"
    return "bf16g" if q == "bf16" and "a8w4_down_lm" in path and L.HSPLIT_G128 else q


def _verify(state, shape, M, full, y):
    """(Row of y, this rank's output of the batch ``full`` of PATHS row (shape, M): acceptance against the row's
    reference (ag_rs: this rank's rows), ar: y the same on every rank, the layer's path and error bits; the
    reference). Collective."""
    (layer, raw, shared), s = _layer(state, shape), SHAPES[_base(shape)]
    path, err = ">".join(layer.last_path), layer.poll_errors()
    ref = _group_reference(state, _base(shape), raw, shared, full, _mid(shape, M, path))
    ref = ref[state.rank * M : (state.rank + 1) * M] if s.mode == "ag_rs" else ref
    same = identical(y, state.tp[s.world][0]) if s.mode == "ar" else True
    return {**check(y, ref), "identical": same, "path": path, "err": err}, ref


def _rows(results, shape):
    """A job's per-rank results (dicts or lists of them) of the shape's group, each row with its rank."""
    world = SHAPES[_base(shape)].world
    assert all(r is None for r in results[world:]), "a rank outside the group answered"
    parts = [p if isinstance(p, list) else [p] for p in results[:world]]
    return [{**r, "rank": rank} for rank, part in enumerate(parts) for r in part]


# ==== Region 1: basic tests (-m basic): every path of the layer, one row each ========================================
# PATHS (README 3.1): shape, M (ag_rs: M_r), the reference's mid quantization (prefill: BF16), layer.last_path joined by
# ">" ({X}: PARTS[X], "-": none). Basic: the first row of each path (the first M of its range; ds 2: the whole-layer
# decode kernel's first, one Gate/Up task a workgroup; ds 1: the two kernels below it; ds_w2h 1: the w2h_only layer's
# kernel, one Gate/Up task a workgroup), the TP8 shapes' apart, and the first row of each AR_SMALL layer (sglang's ar
# instance: its own weights, borrowed from the ag_rs layer, w2h_only borrowed from the ar and the ag_rs w2h_only
# layer). Rows alternate between shapes (tier jumps; an ar and an ag_rs layer share a group; a borrowed layer's calls
# between its lender's; ds_dp4 256 before ds_w2h_dp4 5, on one workspace: the default layer builds the stream H-split
# landing for its R 54, the w2h_only layer's first stream batch a larger one for R 70, dp_w2h_stream_max_rows). A row
# runs twice on masked routing: plain, then int64 ids and BF16 weights as column views into a NaN-filled out (ar: 2
# bytes off).
# Checks: path, no wait gave up, the reference, ar ranks bitwise equal, call 2 bitwise call 1, the padding token 0,
# out returned; W2H_ONLY and AR_SMALL rows: the output bitwise
# their shape's layer's too (w2h_only, of W2H_ONLY or borrowed: where that one decodes or runs the same path; the ar
# layers' stream H-split within the acceptance of it, its sums in another order: ds_w2h 17 / 65 / 833 its blocks of
# 16 / 32 / 64, 2817 the first batch it runs in two chunks, ds_w2h_borrow_dp 17 / 136 on the ag_rs layer's weights), a
# borrowed layer's weight tensors all its lender's; W2H_ONLY rows: the layer holding no TP-layout w2 (routed or shared)
# nor the TP stream tier's shared w2 (what w2h_only saves) but the shared w1 the stream H-splits read.
PARTS = {
    "AG": "a8w4_quant_ag>a8w4_stream_sort",
    "AGS": "a8w4_quant_ag_sort",
    "AGL": "a8w4_row_quant_fp8>a8w4_quant_ag_pq>shared_local_fork>shared_local_gemm_gateup>shared_local_mid>"
    "shared_local_gemm_down>a8w4_stream_sort",
    "SG": "shared_fold_gemm_gateup>shared_fold_mid>shared_fold_gemm_down",
    "FOLD": "shared_fork>shared_fold_gemm_gateup>shared_fold_mid>shared_fold_gemm_down>a8w4_row_quant_fp8",
    "PF": "a8w4_gateup_prefill_bm64_bn128_tk128>a8w4_row_quant_fp8>a8w4_down_prefill_bm64_ar",
    "PF_RS": "a8w4_gateup_prefill_bm64_bn128_tk128>a8w4_row_quant_fp8>a8w4_down_prefill_bm64_rs",
    "HSX": "a8w4_row_quant_fp8>a8w4_xag_order>a8w4_xag_send>a8w4_quant_ag_pq_head>shared_local_fork>"
    "shared_local_gemm_gateup>shared_local_mid",
    "HS": "a8w4_stream_sort_det_count>a8w4_stream_sort_det>a8w4_midag_send>a8w4_gateup_lm128_g128>a8w4_lm_tiles>"
    "shared_local_after>shared_local_gemm_down",
    "HSS": "a8w4_route_sum_h_s>a8w4_hsplit_push>a8w4_hsplit_y_s",
    "HS16": "a8w4_midag_send_bm16_cs>a8w4_gateup_stream_bm16_sh_q_h>a8w4_down_stream_h_bm16_sh_g128>"
    "a8w4_route_sum_h_s>a8w4_hsplit_push>a8w4_hsplit_y_s",
    "HAR16": "a8w4_stream_prep>a8w4_gateup_stream_bm16_sh_q_h_ar>a8w4_down_stream_h_bm16_sh_ar>a8w4_hsplit_cat_lamport",
    "HAR32": "a8w4_stream_prep>a8w4_gateup_stream_bm32_sh_q_h_ar>a8w4_down_stream_h_bm32_sh_ar>a8w4_hsplit_cat_lamport",
    "HAR64": "a8w4_stream_prep>a8w4_gateup_stream_bm64_sh_q_h_ar>a8w4_down_stream_h_bm64_sh_ar>a8w4_hsplit_cat_lamport",
}
PATHS = """
ds_layer_tp4   1     row   a8w4_gateup_decode>a8w4_down_decode_mixed_ar>shared_mixed
ds_w2h_tp4     1     row   a8w4_decode_fused_h_ar>shared_mixed
ds_layer_tp4   2     row   a8w4_decode_fused_ar>shared_mixed
ds_borrow_tp4  2     row   a8w4_decode_fused_ar>shared_mixed
mtp_layer_tp4  6     row   a8w4_gateup_decode>a8w4_down_decode_mixed_ar>shared_mixed
ds_dp4         1     row   a8w4_gateup_decode_ag>a8w4_down_decode_mixed_rs>shared_mixed
ds_w2h_dp4     1     row   a8w4_decode_fused_h_ag_rs>shared_mixed
ds_w2h_borrow_dp_tp4 4 row  a8w4_decode_fused_h_ar>shared_mixed
mtp_dp4        1     row   a8w4_quant_ag>a8w4_gateup_decode>a8w4_down_decode_mixed_rs>shared_mixed
ds_layer_tp4   3     row   a8w4_decode_fused_ar>shared_mixed
ds_layer_tp4   4     row   a8w4_decode_fused_ar>shared_mixed
ds_layer_tp4   6     row   a8w4_decode_fused_ar>shared_mixed
ds_layer_tp4   7     row   a8w4_gateup_decode>a8w4_down_decode_mixed_ar>shared_mixed
ds_layer_tp4   9     row   a8w4_gateup_decode>a8w4_down_decode_mixed_ar>shared_mixed
ds_layer_tp4   10    row   a8w4_gateup_decode>a8w4_down_decode_mixed_ar>shared_mixed
ds_layer_tp4   12    row   a8w4_gateup_decode>a8w4_down_decode_mixed_ar>shared_mixed
ds_layer_tp4   13    row   a8w4_gateup_decode>a8w4_down_decode_mixed_ar>shared_mixed
ds_layer_tp4   16    row   a8w4_gateup_decode>a8w4_down_decode_mixed_ar>shared_mixed
ds_borrow_tp4  1     row   a8w4_gateup_decode>a8w4_down_decode_mixed_ar>shared_mixed
ds_borrow_tp4  13    row   a8w4_gateup_decode>a8w4_down_decode_mixed_ar>shared_mixed
ds_w2h_tp4     2     row   a8w4_decode_fused_h_ar>shared_mixed
ds_w2h_tp4     3     row   a8w4_decode_fused_h_ar>shared_mixed
ds_w2h_tp4     4     row   a8w4_decode_fused_h_ar>shared_mixed
ds_w2h_tp4     8     row   a8w4_decode_fused_h_ar>shared_mixed
ds_w2h_tp4     9     row   a8w4_decode_fused_h_ar>shared_mixed
ds_w2h_tp4     10    row   a8w4_decode_fused_h_ar>shared_mixed
ds_w2h_tp4     16    row   a8w4_decode_fused_h_ar>shared_mixed
ds_w2h_borrow_tp4 4  row   a8w4_decode_fused_h_ar>shared_mixed
ds_w2h_borrow_tp4 16 row   a8w4_decode_fused_h_ar>shared_mixed
ds_w2h_borrow_dp_tp4 13 row a8w4_decode_fused_h_ar>shared_mixed
ds_dp4         2     row   a8w4_gateup_decode_ag>a8w4_down_decode_mixed_rs>shared_mixed
ds_dp4         3     row   a8w4_quant_ag>a8w4_gateup_decode>a8w4_down_decode_mixed_rs>shared_mixed
ds_dp4         4     row   a8w4_quant_ag>a8w4_gateup_decode>a8w4_down_decode_mixed_rs>shared_mixed
ds_w2h_dp4     2     row   a8w4_decode_fused_h_ag_rs>shared_mixed
ds_w2h_dp4     3     row   a8w4_decode_fused_h_ag_rs>shared_mixed
ds_w2h_dp4     4     row   a8w4_decode_fused_h_ag_rs>shared_mixed
ds_layer_tp4   17    row   a8w4_stream_prep>a8w4_gateup_stream_bm16_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm16_sh>a8w4_moesum_ar_lamport
ds_borrow_tp4  17    row   a8w4_stream_prep>a8w4_gateup_stream_bm16_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm16_sh>a8w4_moesum_ar_lamport
ds_w2h_tp4     17    row   {HAR16}
ds_w2h_borrow_dp_tp4 17 row {HAR16}
mtp_layer_tp4  7     row   a8w4_stream_prep>a8w4_gateup_stream_bm16>{FOLD}>a8w4_down_stream_bm16>shared_join>a8w4_moesum_ar_lamport
ds_dp4         5     row   {AG}>a8w4_gateup_stream_bm16_sh_q>a8w4_down_stream_bm16_sh>a8w4_moesum_rs_lamport
ds_dp4         256   row   a8w4_quant_ag_sort_det>a8w4_midag_send_bm32_cs>a8w4_gateup_stream_bm32_sh_q_h>a8w4_down_stream_h_bm32_sh_g128>{HSS}
ds_w2h_dp4     5     row   a8w4_quant_ag_sort_det>{HS16}
mtp_dp4        2     row   {AG}>a8w4_gateup_stream_bm16>{FOLD}>a8w4_down_stream_bm16>shared_join>a8w4_moesum_rs_lamport
ds_dp4         16    row   {AGS}>a8w4_gateup_stream_bm16_sh_q>a8w4_down_stream_bm16_sh>a8w4_moesum_rs_lamport
ds_w2h_dp4     16    row   a8w4_quant_ag_sort_det>{HS16}
ds_dp4         17    row   {AGS}>a8w4_gateup_stream_bm32_sh_q>a8w4_down_stream_bm32_sh>a8w4_moesum_rs_lamport
ds_dp4         26    row   {AGS}>a8w4_gateup_stream_bm32_sh_q>a8w4_down_stream_bm32_sh>a8w4_moesum_rs_flag
mtp_dp4        26    row   {AG}>a8w4_gateup_stream_bm16>{FOLD}>a8w4_down_stream_bm16>shared_join>a8w4_moesum_rs_flag
ds_dp4         65    row   {AGS}>a8w4_gateup_stream_bm32_sh_q>a8w4_down_stream_bm32_sh>a8w4_moesum_rs_flag
ds_dp4         128   row   {AGS}>a8w4_gateup_stream_bm32_sh_q>a8w4_down_stream_bm32_sh>a8w4_moesum_rs_flag
ds_dp4         193   row   {AGS}>a8w4_gateup_stream_bm32_sh_q>a8w4_down_stream_bm32_sh>a8w4_moesum_rs_flag
ds_w2h_dp4     17    row   a8w4_quant_ag_sort_det>a8w4_midag_send_bm32_cs>a8w4_gateup_stream_bm32_sh_q_h>a8w4_down_stream_h_bm32_sh_g128>{HSS}
ds_w2h_dp4     255   row   a8w4_quant_ag_sort_det>a8w4_midag_send_bm32_cs>a8w4_gateup_stream_bm32_sh_q_h>a8w4_down_stream_h_bm32_sh_g128>{HSS}
ds_w2h_dp4     256   row   a8w4_quant_ag_sort_det>a8w4_midag_send_bm32_cs>a8w4_gateup_stream_bm32_sh_q_h>a8w4_down_stream_h_bm32_sh_g128>{HSS}
mtp_dp4        129   row   {AG}>a8w4_gateup_stream_bm32>{FOLD}>a8w4_down_stream_bm32>shared_join>a8w4_moesum_rs_flag
mtp_dp4        299   row   {AG}>a8w4_gateup_stream_bm64>{FOLD}>a8w4_down_stream_bm64>shared_join>a8w4_moesum_rs_flag
ds_dp4         401   row   a8w4_quant_ag_head_sort_det>a8w4_midag_send_bm64_cs>a8w4_gateup_stream_bm64_sh_ag_q_h>a8w4_down_stream_h_bm64_sh_g128>{HSS}
ds_dp4         704   row   a8w4_quant_ag_head_sort_det>a8w4_midag_send_bm64_cs>a8w4_gateup_stream_bm64_sh_ag_q_h>a8w4_down_stream_h_bm64_sh_g128>{HSS}
ds_layer_tp4   65    row   a8w4_stream_prep>a8w4_gateup_stream_bm32_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm32_sh>a8w4_moesum_ar_lamport
ds_w2h_tp4     65    row   {HAR32}
ds_layer_tp4   257   row   a8w4_stream_prep>a8w4_gateup_stream_bm32_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm32_sh>a8w4_moesum_ar_lamport
ds_layer_tp4   512   row   a8w4_stream_prep>a8w4_gateup_stream_bm32_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm32_sh>a8w4_moesum_ar_lamport
ds_borrow_tp4  136   row   a8w4_stream_prep>a8w4_gateup_stream_bm32_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm32_sh>a8w4_moesum_ar_lamport
mtp_layer_tp4  513   row   a8w4_stream_prep>a8w4_gateup_stream_bm32>{FOLD}>a8w4_down_stream_bm32>shared_join>a8w4_moesum_ar_lamport
ds_layer_tp4   513   row   a8w4_stream_prep>a8w4_gateup_stream_bm32_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm32_ar_sh>a8w4_down_ar_gather
mtp_layer_tp4  1025  row   a8w4_stream_prep>a8w4_gateup_stream_bm32>{FOLD}>shared_join>a8w4_down_stream_bm32_ar>a8w4_down_ar_gather
mtp_layer_tp4  1195  row   a8w4_stream_prep>a8w4_gateup_stream_bm64>{FOLD}>shared_join>a8w4_down_stream_bm64_ar>a8w4_down_ar_gather
ds_layer_tp4   833   row   a8w4_stream_prep>a8w4_gateup_stream_bm64_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm64_ar_sh>a8w4_down_ar_gather
ds_ar256_tp4   1024  row   a8w4_stream_prep>a8w4_gateup_stream_bm64_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm64_ar_sh>a8w4_down_ar_gather
ds_borrow_tp4  1024  row   a8w4_stream_prep>a8w4_gateup_stream_bm64_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm64_ar_sh>a8w4_down_ar_gather
ds_w2h_borrow_tp4 1  row   a8w4_decode_fused_h_ar>shared_mixed
ds_w2h_tp4     833   row   {HAR64}
ds_layer_tp4   2816  row   a8w4_stream_prep>a8w4_gateup_stream_bm64_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm64_ar_sh>a8w4_down_ar_gather
ds_w2h_tp4     2816  row   {HAR64}
ds_w2h_tp4     2817  row   {HAR64}>{HAR64}
ds_w2h_tp4     64    row   {HAR16}
ds_w2h_tp4     136   row   {HAR32}
ds_w2h_borrow_dp_tp4 136 row {HAR32}
ds_w2h_tp4     512   row   {HAR32}
ds_w2h_tp4     832   row   {HAR32}
ds_w2h_tp4     1024  row   {HAR64}
ds_dp4         705   row   a8w4_quant_ag_head_sort_det>a8w4_midag_send_bm64_cs>a8w4_gateup_stream_bm64_sh_ag_q_h>a8w4_down_stream_h_bm64_sh_g128>{HSS}
ds_dp4         864   row   a8w4_quant_ag_head_sort_det>a8w4_midag_send_bm64_cs>a8w4_gateup_stream_bm64_sh_ag_q_h>a8w4_down_stream_h_bm64_sh_g128>{HSS}
ds_w2h_dp4     864   row   a8w4_quant_ag_head_sort_det>a8w4_midag_send_bm64_cs>a8w4_gateup_stream_bm64_sh_ag_q_h>a8w4_down_stream_h_bm64_sh_g128>{HSS}
ds_w2h_dp4     865   row   a8w4_quant_ag_head_sort_det>a8w4_midag_send_bm64_cs>a8w4_gateup_stream_bm64_sh_ag_q_h>a8w4_down_stream_h_bm64_sh_g128>{HSS}
ds_w2h_dp4     1120  row   a8w4_quant_ag_head_sort_det>a8w4_midag_send_bm64_cs>a8w4_gateup_stream_bm64_sh_ag_q_h>a8w4_down_stream_h_bm64_sh_g128>{HSS}
ds_dp4         1409  bf16  {HSX}>{HS}>a8w4_down_lm128_h_c04>a8w4_route_sum_h_wt_rs_c0>a8w4_hsplit_push>a8w4_down_lm128_h_c41>a8w4_route_sum_h_wt_rs_c1024>a8w4_hsplit_push_g1>shared_join>a8w4_hsplit_y>hsplit_y
ds_dp4         1536  bf16  {HSX}>{HS}>a8w4_down_lm128_h_c04>a8w4_route_sum_h_wt_rs_c0>a8w4_hsplit_push>a8w4_down_lm128_h_c41>a8w4_route_sum_h_wt_rs_c1024>a8w4_hsplit_push_g1>shared_join>a8w4_hsplit_y>hsplit_y
ds_dp4         2049  bf16  {HSX}>{HS}>a8w4_down_lm128_h_c04>a8w4_route_sum_h_wt_rs_c0>a8w4_hsplit_push>a8w4_down_lm128_h_c41>a8w4_route_sum_h_wt_rs_c1024>a8w4_hsplit_push_g1>shared_join>a8w4_hsplit_y>hsplit_y
ds_dp4         4097  bf16  {HSX}>{HS}>a8w4_down_lm256_h_c04>a8w4_route_sum_h_wt_rs_c0>a8w4_hsplit_push>a8w4_down_lm256_h_c41>a8w4_route_sum_h_wt_rs_c1024>a8w4_hsplit_push_g1>shared_join>a8w4_hsplit_y>hsplit_y
ds_dp4         4096  bf16  {HSX}>{HS}>a8w4_down_lm128_h_c04>a8w4_route_sum_h_wt_rs_c0>a8w4_hsplit_push>a8w4_down_lm128_h_c41>a8w4_route_sum_h_wt_rs_c1024>a8w4_hsplit_push_g1>shared_join>a8w4_hsplit_y>hsplit_y
ds_dp4         2048  bf16  {HSX}>{HS}>a8w4_down_lm128_h_c04>a8w4_route_sum_h_wt_rs_c0>a8w4_hsplit_push>a8w4_down_lm128_h_c41>a8w4_route_sum_h_wt_rs_c1024>a8w4_hsplit_push_g1>shared_join>a8w4_hsplit_y>hsplit_y
ds_dp4         1535  bf16  {HSX}>{HS}>a8w4_down_lm128_h_c04>a8w4_route_sum_h_wt_rs_c0>a8w4_hsplit_push>a8w4_down_lm128_h_c41>a8w4_route_sum_h_wt_rs_c1024>a8w4_hsplit_push_g1>shared_join>a8w4_hsplit_y>hsplit_y
ds_w2h_dp4     1121  bf16  {HSX}>{HS}>a8w4_down_lm128_h_c04>a8w4_route_sum_h_wt_rs_c0>a8w4_hsplit_push>a8w4_down_lm128_h_c41>a8w4_route_sum_h_wt_rs_c1024>a8w4_hsplit_push_g1>shared_join>a8w4_hsplit_y>hsplit_y
ds_w2h_dp4     1408  bf16  {HSX}>{HS}>a8w4_down_lm128_h_c04>a8w4_route_sum_h_wt_rs_c0>a8w4_hsplit_push>a8w4_down_lm128_h_c41>a8w4_route_sum_h_wt_rs_c1024>a8w4_hsplit_push_g1>shared_join>a8w4_hsplit_y>hsplit_y
ds_w2h_dp4     1409  bf16  {HSX}>{HS}>a8w4_down_lm128_h_c04>a8w4_route_sum_h_wt_rs_c0>a8w4_hsplit_push>a8w4_down_lm128_h_c41>a8w4_route_sum_h_wt_rs_c1024>a8w4_hsplit_push_g1>shared_join>a8w4_hsplit_y>hsplit_y
ds_dp4         865   bf16  a8w4_row_quant_fp8>a8w4_xag_send>a8w4_quant_ag_pq_head>shared_local_fork>shared_local_gemm_gateup>shared_local_mid>shared_local_gemm_down>a8w4_stream_sort>a8w4_xag_wait>a8w4_gateup_prefill_bm64_bn128_tk128>a8w4_row_quant_fp8>shared_join>a8w4_down_prefill_bm64_rs>a8w4_down_rs_wait
ds_dp4         1408  bf16  a8w4_row_quant_fp8>a8w4_xag_send>a8w4_quant_ag_pq_head>shared_local_fork>shared_local_gemm_gateup>shared_local_mid>shared_local_gemm_down>a8w4_stream_sort>a8w4_xag_wait>a8w4_gateup_prefill_bm64_bn128_tk128>a8w4_row_quant_fp8>shared_join>a8w4_down_prefill_bm64_rs>a8w4_down_rs_wait
mtp_dp4        342   bf16  {AG}>{SG}>{PF_RS}>a8w4_down_rs_wait
ds_layer_tp4   2817  bf16  a8w4_stream_prep>{SG}>{PF}>a8w4_down_ar_gather
mtp_layer_tp4  1366  bf16  a8w4_stream_prep>{SG}>{PF}>a8w4_down_ar_gather
ds_layer_tp4   8192  bf16  a8w4_stream_prep>shared_fold_gemm_gateup>shared_fold_mid>a8w4_gateup_prefill_bm64_bn128_tk128>a8w4_row_quant_fp8>a8w4_down_prefill_bm64_ar_sc>a8w4_down_ar_gather
ds_layer_tp4   0     row   -
ds_dp4         0     row   -
pro_layer_tp8  1     row   a8w4_gateup_decode>a8w4_down_decode_mixed_ar>shared_mixed
pro_dp8        1     row   a8w4_gateup_decode_ag>a8w4_down_decode_mixed_rs>shared_mixed
pro_layer_tp8  5     row   a8w4_gateup_decode>a8w4_down_decode_mixed_ar>shared_mixed
pro_dp8        3     row   {AG}>a8w4_gateup_stream_bm16_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm16_sh>a8w4_moesum_rs_lamport
pro_layer_tp8  23    row   a8w4_stream_prep>a8w4_gateup_stream_bm16_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm16_sh>a8w4_moesum_ar_lamport
pro_dp8        7     row   {AG}>a8w4_gateup_stream_bm32_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm32_sh>a8w4_moesum_rs_lamport
pro_layer_tp8  49    row   a8w4_stream_prep>a8w4_gateup_stream_bm32_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm32_sh>a8w4_moesum_ar_lamport
pro_dp8        10    row   {AG}>a8w4_gateup_stream_bm32_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm32_sh>a8w4_moesum_rs_flag
pro_layer_tp8  257   row   a8w4_stream_prep>a8w4_gateup_stream_bm32>{FOLD}>a8w4_down_stream_bm32>shared_join>a8w4_moesum_ar_lamport
pro_dp8        33    row   {AG}>a8w4_gateup_stream_bm32>{FOLD}>a8w4_down_stream_bm32>shared_join>a8w4_moesum_rs_flag
pro_layer_tp8  833   row   a8w4_stream_prep>a8w4_gateup_stream_bm64_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm64_ar_sh>a8w4_down_ar_gather
pro_dp8        201   row   {AG}>a8w4_gateup_stream_bm64_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm64_sh>a8w4_moesum_rs_flag
pro_layer_tp8  1025  row   a8w4_stream_prep>a8w4_gateup_stream_bm64_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm64_ar_sh>a8w4_down_ar_gather
pro_dp8        353   bf16  {AGL}>a8w4_gateup_prefill_bm64_bn128_tk128>a8w4_row_quant_fp8>shared_join>a8w4_down_prefill_bm64_rs>a8w4_down_rs_wait
pro_layer_tp8  1793  row   a8w4_stream_prep>a8w4_gateup_stream_bm64_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm64_ar_sh>a8w4_down_ar_gather
pro_layer_tp8  3585  bf16  a8w4_stream_prep>{SG}>{PF}>a8w4_down_ar_gather
pro_dp8        2     row   a8w4_gateup_decode_ag>a8w4_down_decode_mixed_rs>shared_mixed
pro_layer_tp8  22    row   a8w4_gateup_decode>a8w4_down_decode_mixed_ar>shared_mixed
pro_dp8        6     row   {AG}>a8w4_gateup_stream_bm16_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm16_sh>a8w4_moesum_rs_lamport
pro_layer_tp8  48    row   a8w4_stream_prep>a8w4_gateup_stream_bm16_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm16_sh>a8w4_moesum_ar_lamport
pro_dp8        32    row   {AG}>a8w4_gateup_stream_bm32_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm32_sh>a8w4_moesum_rs_flag
pro_layer_tp8  256   row   a8w4_stream_prep>a8w4_gateup_stream_bm32_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm32_sh>a8w4_moesum_ar_lamport
pro_dp8        104   row   {AG}>a8w4_gateup_stream_bm32>{FOLD}>a8w4_down_stream_bm32>shared_join>a8w4_moesum_rs_flag
pro_dp8        200   row   {AG}>a8w4_gateup_stream_bm32_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm32_sh>a8w4_moesum_rs_flag
pro_layer_tp8  832   row   a8w4_stream_prep>a8w4_gateup_stream_bm32>{FOLD}>a8w4_down_stream_bm32>shared_join>a8w4_moesum_ar_lamport
pro_dp8        105   row   {AG}>a8w4_gateup_stream_bm32_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm32_sh>a8w4_moesum_rs_flag
pro_dp8        352   row   {AG}>a8w4_gateup_stream_bm64_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm64_sh>a8w4_moesum_rs_flag
pro_layer_tp8  3584  row   a8w4_stream_prep>a8w4_gateup_stream_bm64_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm64_ar_sh>a8w4_down_ar_gather
pro_dp8        2048  bf16  {AGL}>a8w4_gateup_prefill_bm64_bn128_tk128>a8w4_row_quant_fp8>shared_join>a8w4_down_prefill_bm64_rs>a8w4_down_rs_wait
pro_layer_tp8  8192  bf16  a8w4_stream_prep>shared_fold_gemm_gateup>shared_fold_mid>a8w4_gateup_prefill_bm64_bn128_tk128>a8w4_row_quant_fp8>a8w4_down_prefill_bm64_ar_sc>a8w4_down_ar_gather
pro_layer_tp8  16384 bf16  a8w4_stream_prep>shared_fold_gemm_gateup>shared_fold_mid>a8w4_gateup_prefill_bm64_bn128_tk128>a8w4_row_quant_fp8>a8w4_down_prefill_bm64_ar_sc>a8w4_down_ar_gather
"""
BASIC = [line.split() for line in PATHS.strip().splitlines()]
BASIC = [(s, int(m), "" if p == "-" else p.format(**PARTS), q) for s, m, q, p in BASIC]
PATH_OF = {(s, m): (p, q) for s, m, p, q in BASIC}
FIRST = {
    (p, SHAPES[_base(s)].mode, SHAPES[_base(s)].world > 4): (s, m) for s, m, p, _ in reversed(BASIC)
}.values()
FIRST = {*FIRST, *{s: (s, m) for s, m, _, _ in reversed(BASIC) if s in AR_SMALL}.values()}
ROWS = [(r, f"{r[0]}_m{r[1]}", [pytest.mark.basic] * (r[:2] in FIRST)) for r in BASIC]


def _lent(lender, layer):
    """Whether every converted weight tensor of ``layer`` is one of ``lender``'s (MegaMoeTPGfx942(weights_from=))."""

    def held(x):
        ts = [getattr(x._weights, f.name) for f in dataclasses.fields(x._weights)]
        ts += [t for a in ("_shared_full", "_sw2s", "_w2h", "_w2h_g", "_sw2h") for t in getattr(x, a) or ()]
        return {t.data_ptr() for t in ts if isinstance(t, torch.Tensor)}

    mine = held(layer)
    return bool(mine) and mine <= held(lender)


def _job_basic(state, shape, M):
    if not state.member(_base(shape)):
        return None
    layer, s, ar = _layer(state, shape)[0], SHAPES[_base(shape)], SHAPES[_base(shape)].mode == "ar"
    full, (x, tw, ids) = _batch(state, shape, M, 0, masked=True)
    y = layer.forward(x, tw, ids).clone()
    row = _verify(state, shape, M, full, y)[0] if M else {}
    path, n, w = ">".join(layer.last_path), x.shape[0], ids.shape[1]
    if shape in W2H_ONLY or shape in AR_SMALL:  # bitwise its shape's layer (the TP w2, its own weights); w2h_only
        # (W2H_ONLY or borrowed): where that one decodes or runs the same path (on the TP w2 else; ar: within the
        # acceptance of it, the stream H-split summing in another order)
        base = _layer(state, _base(shape))[0]
        y0, other = base.forward(x, tw, ids), ">".join(base.last_path)
        tp_path = layer._w2h_only and other != path and not other.endswith("shared_mixed")
        row["base"] = torch.equal(y, y0) or (tp_path and (not ar or check(y, y0.float())["ok"]))
    if shape in W2H_ONLY:  # holding none of the arrays only the TP tiers read
        tp_only = ("w2", "w2_delta", "w2_scale", "shared_w2", "shared_w2_scale", "shared_w2_s")
        row["held"] = [a for a in tp_only if getattr(layer._weights, a) is not None]
    if AR_SMALL.get(shape):  # weights_from: no weight tensor of its own
        row["base"] = row["base"] and _lent(_layer(state, AR_SMALL[shape])[0], layer)
    ids2, tw2 = torch.cat([ids, ids], 1).long(), torch.cat([tw, tw], 1).bfloat16()
    buf = x.new_full((n * s.H + 1,), float("nan"))
    out = buf[int(ar) : int(ar) + n * s.H].view(n, s.H)
    y2 = layer.forward(x, tw2[:, :w], ids2[:, :w], out=out)
    row |= {"path": path, "err": layer.poll_errors(), "returned": y2 is out}
    row["copied"] = not ar or n == 0 or "output_copy" in layer.last_path
    if M == 0:
        return {**row, "ok": y.shape == (0, s.H), "identical": 1, "same": 1, "pad": 1}
    same = torch.equal(y, y2)
    padding = full[2].shape[0] >= 3 and (ar or state.rank == s.world - 1)
    return {**row, "same": same, "pad": not padding or (y[-1] == 0).all().item()}


@pytest.mark.parametrize(
    "shape,M,path", [pytest.param(*r[:3], id=i, marks=k) for r, i, k in ROWS]
)
def test_basic(pool, shape, M, path):
    _skip_wide(pool, shape)
    for r in _rows(pool.run("basic", shape=shape, M=M), shape):
        assert r["err"] == 0, f"a wait on a peer gave up, outputs invalid: {r}"
        assert r["path"] == path, f"rank {r['rank']}: {r['path']}\nwant {path}"
        assert r["ok"] and r["identical"] and r["same"] and r["pad"], r
        assert r["returned"] and r["copied"] and r.get("base", True) and not r.get("held"), r


# Workspace garbage (basic): the DP prefill paths -- Down_tp (865), the H-split's BM128 (1536) and BM256 (4097) Down --,
# the stream tier's H-split (401: the entry's deterministic sort, compact rows, chunk counts; ds_w2h_dp4 5: blocks of
# 16) and the whole-layer decode kernels (ds 4, ds_w2h 4 and ds_w2h_dp4 4: on the H-split w2; their mid landings, exit
# slots, parities and the ag_rs one's entry flags and counters are protocol state, as the decode exchange's inbox: not
# filled), the w2h_only layer's ar stream H-split (ds_w2h 17: its landing, exit inbox and parities protocol state too;
# the sort, route rows and FP8 x from the allocator) re-run on the same batch once every rank is idle and their
# persistent buffers (the entry inbox: FP8 NaN, the mid landings -- prefill and stream --, the push landing, the route
# sums' stage, Down_tp's landing and inbox: 0xFF) and a freed 1 GiB of 0xFF in the caching allocator hold garbage:
# output bitwise the first call's (no byte read that the call did not write), no wait gave up.
GARBAGE = (("ds_dp4", 865), ("ds_dp4", 1536), ("ds_dp4", 4097), ("ds_dp4", 401), ("ds_layer_tp4", 4))
GARBAGE += (("ds_w2h_tp4", 4), ("ds_w2h_tp4", 17), ("ds_w2h_dp4", 4), ("ds_w2h_dp4", 5))


def _job_garbage(state, shape, M):
    if not state.member(_base(shape)):
        return None
    layer, cpu = _layer(state, shape)[0], state.tp[SHAPES[_base(shape)].world][1]
    x, tw, ids = _batch(state, shape, M, 1, masked=True)[1]
    y1 = layer.forward(x, tw, ids).clone()
    torch.cuda.synchronize(state.device)
    dist.barrier(group=cpu)
    ws = layer._ws
    bufs = [(ws.qinbox, 0x80), (ws.gland, 0xFF), (getattr(ws, "gpush", None), 0xFF), (ws.landing, 0xFF),
            (ws.inbox, 0xFF), (getattr(layer, "_hs_stage", None), 0xFF), (getattr(ws, "hland", None), 0xFF)]
    for buf, byte in bufs:
        if buf is not None:
            buf.view(torch.uint8).fill_(byte)
    junk = torch.full((1 << 30,), 0xFF, dtype=torch.uint8, device=state.device)
    del junk
    torch.cuda.synchronize(state.device)
    dist.barrier(group=cpu)
    y2 = layer.forward(x, tw, ids)
    return {"same": torch.equal(y1, y2), "err": layer.poll_errors(), "path": ">".join(layer.last_path)}


@pytest.mark.basic
@pytest.mark.parametrize("shape,M", GARBAGE, ids=[f"{s}_m{m}" for s, m in GARBAGE])
def test_workspace_garbage(pool, shape, M):
    _skip_wide(pool, shape)
    for r in _rows(pool.run("garbage", shape=shape, M=M), shape):
        assert r["err"] == 0 and r["same"], r


# ==== Region 2: other tests (-m "not basic"): the other rows of PATHS (above) and what no shape covers ================
# The other PATHS rows, checked as above (basic takes a path's first row; the bench checks no path, call 2, padding):
# the MTP layer's, mtp 6 (the mixed decode's last),
# the last batch of each Pro range (the bounds are inclusive: the decode's M 22 and mixed Down work, R 0.75 / 13 / 25,
# the stream caps R 56 / 44): pro_layer_tp8 22 / 48 / 832 / 3584, pro_dp8 2 / 6 / 200 / 352; the shared expert's
# fused / folded bounds (stream_fused_shared, by W * M_r; Pro folds 257-832): pro_layer_tp8 256, pro_dp8 32 / 104 / 105;
# Pro's persistent Gate/Up (16-byte w1, from 98304 routes: M 16384, M_r 2048): pro_layer_tp8 16384, pro_dp8 2048;
# DeepSeek-V4.1's decode and stream ends (M 16 / 2816, M_r 4 / 864: the stream H-split's R 54; 704 / 705, the sides
# of R 44, the end on a layer without it: both the H-split here, HSPLIT_CAP_STREAM takes the other layer), M 9 / 10 /
# 12 / 13 (eagerly decode: the rows GRAPH captures on both sides of decode_max_m_graph), its whole-layer decode kernel's
# (decode_fused: M 3 the last of one Gate/Up task a workgroup, 4 / 6 the first / last of two, 7 the two kernels again),
# its fused entry's last batch and the quant_ag decode's first (dp_decode_ag: M_r 2 / 3), its w2h_only layer's
# (decode_w2h: M 2 / 3 the last of one Gate/Up task a workgroup / the first of two, 8 / 9 the last of two / one again,
# 4, 10 / 16 the decode tier's eagerly (GRAPH captures 10 / 16 on the stream tier), its ar stream H-split's block ends
# 64 / 832, 136 sglang's largest decode batch, 512, 1024 and 2816 the stream tier's last, one chunk), its w2h_only ag_rs
# layer's (M_r 2-4: its decode kernel with the entry, two / one Gate/Up tasks a workgroup; 16 / 17 the stream H-split's
# blocks of 16 / 32, 255 / 256 / 864 the other layer's tiers' bounds, 865 / 1120 past them up to
# dp_w2h_stream_max_rows, 1121 / 1408 / 1409 the prefill H-split from there on: each also bitwise ds_dp4's where that
# one decodes or runs the same path), sglang's pair of w2h_only instances (ds_w2h_borrow_dp_tp4: 13 eagerly decode,
# GRAPH captures it on the stream tier; 17 / 136 the ar stream H-split's blocks of 16 / 32 on the ag_rs layer's weights
# and shared w2 rows),
# its block-64 stream (ds 833, ds_dp4 401), ds_dp4 193 and its stream tier fused throughout (stream_fused_shared): ds
# 257 / 512 (512: moesum_lamport's last), ds_dp4 65 / 128; the H-split's rows past its basic one (1409): ds_dp4 1536,
# 2048 (sglang pads its batches to multiples of 256 rows) and 2049 (the H-split batch of GRAPH, PEER, DP_RULE and the
# 1 x 128 guard), the last batch of BM 128: 4096 (HSPLIT_P), and 1535 (with 1536: the sides of its bound before M16);
# then Down_tp's first and last batches 865 (basic) / 1408 (dp_hsplit): the layer leaves the H-split between two calls.
# --- 2.1 rejected arguments: shapes and the benchmark pass valid ones only -------------------------------------------
# Rank 0 alone: each raises with its text before any collective (else it would hang); the layers then still compute.
def _job_errors(state):
    from functools import partial
    from types import SimpleNamespace

    from aiter import ActivationType
    from aiter.ops.flydsl.mega_moe_tp_gfx942 import MegaMoeTPGfx942

    names = ("ds_layer_tp4", "ds_dp4", "ds_w2h_tp4", "mtp_layer_tp4")
    if not state.member(names[0]):
        return []
    (D, dr, shared), (P, _, _), (Wh, _, _), (_, mr, msh) = (_layer(state, s) for s in names)
    other = dist.new_group([0, 2], backend="gloo")  # every rank: a group of rank 0 and 2 only
    if state.rank != 0:
        return []
    wd, wm = to_megamoe_layout(dr), {**to_megamoe_layout(mr), **shared_kwargs(msh)}
    (x, tw, ids), (xd, twd, idsd) = (state.inputs(s, 8, 0, False) for s in names[:2])
    nan_w1, nan_codes = shared[0].clone(), wd["w1_scale"].clone()
    nan_w1.view(torch.uint8)[0, 0], nan_codes.view(torch.uint8)[:] = 0x7F, 255
    # code 255 in the last expert's last 32 rows of w2_scale alone: the last of its check's chunks (CONVERT_CHUNK_BYTES)
    nan_tail = wd["w2_scale"].clone()
    nan_tail.view(torch.uint8)[-32:] = 255
    blocks = torch.full((160, 18), 127, dtype=torch.uint8, device=state.device)
    # 128x128 block scales of shared_w2's 576 columns: not a multiple of 128
    blocks128 = torch.full((40, 5), 127, dtype=torch.uint8, device=state.device)
    # shared_w1 [1152, 5120] takes 128x128 blocks: with shared_w2's 32x32 ones, two formats
    w1_b128 = torch.full((9, 40), 127, dtype=torch.uint8, device=state.device)
    big = [t[:1].expand(MAX_TOKENS + 1, -1).contiguous() for t in (x, tw, ids)]
    V, TE = ValueError, TypeError

    def new(shape, weights, **kw):  # the shape's layer; kw: weights replaced, config
        cfg = {k: kw.pop(k) for k in list(kw) if k not in weights}
        return new_layer(state, shape, {**weights, **kw}, **cfg)

    def borrow(lender, cfg=None, **kw):  # weights_from: the lender's config but cfg, its group and device but kw
        group, cpu = state.tp[lender.cfg.world_size]
        kw = {"weights_from": lender, "group": group, "cpu_group": cpu, "device": state.device, **kw}
        return MegaMoeTPGfx942(dataclasses.replace(lender.cfg, **(cfg or {})), **kw)

    def elsewhere(lender):  # borrow from a lender on another group of ranks (no layer of MODELS spans fewer than 4):
        comm, lender._comm = lender._comm, SimpleNamespace(group=other)  # its communicator's group as `other`
        try:
            return borrow(lender)
        finally:
            lender._comm = comm

    ws = {**wd, **shared_kwargs(shared)}
    sh = partial(new, "ds_layer_tp4", ws)
    cases = [  # exception type, text of its message, call
        (V, "comm_mode", lambda: sh(comm_mode="a2a")),
        (V, "unsupported layer", lambda: sh(experts=512)),
        # Qwen3.8-Flash-Next TP4 (SHAPES' tp4, routed experts only): no model layer of MODELS any more
        (V, "unsupported layer", lambda: new_layer(state, "tp4", wd)),
        (V, "DeepSeek-V4.1-Flash TP4 (4, 5120, 384, 6, 576, True) -> ar / ag_rs",
         lambda: sh(world_size=2, inter_dim=1152)),
        (V, "activation", lambda: sh(activation=ActivationType.Gelu)),
        (V, "gfx950", lambda: sh(act_dtype="fp8")),
        (V, "swiglu_limit", lambda: sh(swiglu_limit=-1.0)),
        (V, "rank", lambda: sh(rank=1)),
        (V, "w1", lambda: sh(w1=wd["w1"][:, :-16])),
        (TE, "w2", lambda: sh(w2=wd["w2"].view(torch.int8))),
        (V, "255", lambda: sh(w1_scale=nan_codes)),
        (V, "255", lambda: sh(w2_scale=nan_tail)),
        (V, "needs all of", lambda: sh(shared_w2_scale=None)),
        (V, "one format", lambda: sh(shared_w2_scale=blocks)),
        (V, "multiples of 128", lambda: sh(shared_w2_scale=blocks128)),
        (V, "one format", lambda: sh(shared_w1_scale=w1_b128, shared_w2_scale=blocks)),
        (V, "(128x128 blocks), got", lambda: sh(shared_w2_scale=blocks[:, 1:])),
        (V, "NaN elements", lambda: sh(shared_w1=nan_w1)),
        (V, "keep that", lambda: D.set_weights(**wd)),
        (V, "x must be", lambda: D.forward(x.float(), tw, ids)),
        (V, "contiguous", lambda: D.forward(x.t().contiguous().t(), tw, ids)),
        (V, "x is on", lambda: D.forward(x.cpu(), tw, ids)),
        (V, "topk", lambda: D.forward(xd, twd[:, :-1], idsd[:, :-1])),
        (V, "max_local_tokens", lambda: D.forward(*big)),
        (V, "out", lambda: D.forward(x, tw, ids, out=x.float())),
        (V, "tail", lambda: D.forward(x, tw, ids, tail=object())),
        (TE, "topk_ids", lambda: P.forward(xd, twd, idsd.float())),
        (V, "out", lambda: P.forward(xd, twd, idsd, out=xd.new_empty((32, 5120)))),
        # w2h_only (a constructor keyword: with the weights): the layers of decode_w2h only, the ag_rs ones within the
        # H-split's 32-bit offsets
        (V, "max_local_tokens 33947",
         lambda: new_layer(state, "ds_dp4", {**ws, "w2h_only": True}, max_local_tokens=33947)),
        (V, "w2h_only is for", lambda: new_layer(state, "mtp_layer_tp4", {**wm, "w2h_only": True})),
        # ag_rs: the entry inbox of world_size x max_local_tokens rows within 32-bit offsets (the documented limit)
        (V, "past 32-bit byte offsets (at most 102300)",
         lambda: new_layer(state, "ds_dp4", ws, max_local_tokens=102301)),
        # weights_from (AR_SMALL): another instance of the same layer, group, device and w2h_only holding what it reads
        (TE, "are required", lambda: new_layer(state, "ds_layer_tp4", {})),
        (V, "pass no weights", lambda: borrow(P, {"comm_mode": "ar"}, w1=wd["w1"])),
        (V, "must be an open", lambda: borrow(D, weights_from=object())),
        (V, "another layer", lambda: borrow(D, {"experts": 128, "topk": 3})),
        (V, "another process group", lambda: elsewhere(D)),
        (V, "weights_from is on", lambda: borrow(D, device=torch.device("cuda", 1))),
        (V, "different w2 layouts", lambda: borrow(D, w2h_only=True)),
        (V, "different w2 layouts", lambda: borrow(Wh)),
        (V, "holds no _shared_full", lambda: borrow(D, {"comm_mode": "ag_rs"})),
        # an ar layer whose largest batch (4 x 2048 rows) just reaches shared_in_downtp_min_m (8192)
        (V, "shared Down rows", lambda: borrow(P, {"comm_mode": "ar", "max_local_tokens": 2048})),
    ]
    failures = []
    for i, (exc, text, call) in enumerate(cases):
        try:
            call()
            failures.append(f"case {i} ({text}): no error")
        except Exception as e:  # noqa: BLE001
            if not isinstance(e, exc) or text not in str(e):
                failures.append(f"case {i} ({text}): {e!r}")
    return failures


def test_rejected_arguments(pool):
    failures = pool.run("errors")[0]
    assert not failures, "\n".join(failures)
    for shape, M in (("ds_layer_tp4", 4), ("ds_w2h_tp4", 4), ("ds_borrow_tp4", 2)):
        test_basic(pool, shape, M, PATH_OF[shape, M][0])


# --- 2.2 CUDA graph capture and replay: shapes and the benchmark run eagerly ----------------------------------------
# One batch per fused exit, captured after prepare() and replayed on two other input groups (ds 2 / 4: the whole-layer
# decode kernel, one / two Gate/Up tasks a workgroup, its parities carried from call to call); ds_dp4 401 / 864 (first
# and last M_r of dp_stream_ag): the stream Gate/Up pushes the rows and waits on flags of an epoch read on the device;
# ds_dp4 2049 (dp_hsplit): the SDMA all-gather and pushes, their packets written and doorbells rung by kernels; ds_dp4
# 865 / 1408 (dp_xag_min_m; Down_tp's first and last): Down_tp's x all-gathered by SDMA, whose send bumps the epoch
# itself, and waited for (x_wait), the shared expert local on the side stream. ds_dp4 128 (dp_entry_sort,
# dp_stream_qout): the sort in the entry's launch and the Gate/Up's mid quantization, their arrival counts carried from
# call to call; ds_dp4 256: the stream tier's H-split with blocks of 32 (401 / 864: of 64). ds_w2h 1 / 4: the w2h_only
# layer's kernel, one / two Gate/Up tasks a workgroup (its landing and exit slots of every rank, parities carried);
# ds_w2h 10 / 16 / 17: its ar stream H-split inside capture (the mid stores into every rank's landing of the call's
# parity, the exit's inbox parities carried; 10 / 16 eagerly decode, PATHS); ds_w2h_dp4 1 / 3: its ag_rs one with the
# entry, two / one Gate/Up tasks a workgroup (the entry's per-row flags and per-task counters carried); ds_w2h_dp4 5:
# its stream tier's H-split with blocks of 16, sorted in the entry's launch. ds 9 / 10 (ds_w2h 9 / 10): the last
# decode and the first stream batch inside capture (tune.decode_max_m_graph, decode_w2h_max_m_graph; eagerly both
# decode, PATHS), ds 12 / 13 stream ones too: GRAPH_PATH holds the captured path where it is not the row's of PATHS.
# ds_borrow 2 / 13: sglang's ar instance on the ag_rs layer's weights (weights_from), the whole-layer decode kernel and
# the stream tier; ds_w2h_borrow_dp 13: its w2h_only pair, captured on the ar stream H-split (its workspace's landing
# of 1024 rows). ds 833 / 2817: the streamed / prefill Down_tp, its exit gathering the owners' sums (down_ar_gather).
# Then the last batch eagerly on its second group: the path of PATHS, the output bitwise the replay's (but for
# GRAPH_PATH's other tier).
GRAPH = [("ds_layer_tp4", 2), ("ds_layer_tp4", 4), ("ds_layer_tp4", 17)]
GRAPH += [("ds_layer_tp4", 9), ("ds_layer_tp4", 10), ("ds_layer_tp4", 12), ("ds_layer_tp4", 13)]
GRAPH += [("ds_w2h_tp4", 1), ("ds_w2h_tp4", 4), ("ds_w2h_tp4", 9), ("ds_w2h_tp4", 10), ("ds_w2h_tp4", 16)]
GRAPH += [("ds_w2h_tp4", 17)]
GRAPH += [("ds_w2h_dp4", 1), ("ds_w2h_dp4", 3), ("ds_w2h_dp4", 5)]
GRAPH += [("ds_borrow_tp4", 2), ("ds_borrow_tp4", 13)]
GRAPH += [("ds_w2h_borrow_dp_tp4", 13)]
GRAPH += [("ds_layer_tp4", 833), ("ds_layer_tp4", 2817), ("ds_dp4", 1)]
GRAPH += [("mtp_dp4", 1), ("ds_dp4", 865)]
GRAPH += [("pro_layer_tp8", m) for m in (1, 5, 23, 1025, 3585)]
GRAPH += [("pro_dp8", 1), ("pro_dp8", 353)]
GRAPH += [("ds_dp4", 401), ("ds_dp4", 864), ("ds_dp4", 2049), ("ds_dp4", 1408)]
GRAPH += [("ds_dp4", 128), ("ds_dp4", 256)]
# GRAPH_FIRST (shape, M_r, max_local_tokens, M_r before): a layer of its own captures its first H-split batch after a
# batch of another tier was captured (2049 after Down_tp with the SDMA x: its queues and flags only; 256, the stream
# tier's H-split, after 128: none of its buffers). The H-split's buffers are built by its first batch, collectively: a
# capture before any eager run of it raises on every rank, before any of its collectives; prepare() builds them, then
# both graphs replay right (the first one's tables updated in place).
GRAPH_FIRST = [("ds_dp4", 2049, 2049, 1408), ("ds_dp4", 256, 256, 128)]
# GRAPH_GROW (shape, M_r, max_local_tokens, the w2h_only layer's M_r): a default layer and a w2h_only one of their own
# share a workspace; the default one captures a stream H-split batch on its landing (R 54), then the w2h_only one's
# first stream batch (up to R 70, dp_w2h_stream_max_rows) builds a larger landing (Workspace.add_hland) and every free
# small block of the caching allocator is taken and filled with ones: the graph still replays right (it keeps the old
# landing and its pointer table until close; a freed table would send the SDMA to stale addresses).
GRAPH_GROW = [("ds_dp4", 256, 1120, 1120)]
GRAPH_PATH = {
    ("ds_layer_tp4", 13): "a8w4_stream_prep>a8w4_gateup_stream_bm16_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm16_sh>"
    "a8w4_moesum_ar_lamport",
    ("ds_borrow_tp4", 13): "a8w4_stream_prep>a8w4_gateup_stream_bm16_sh>a8w4_row_quant_fp8>a8w4_down_stream_bm16_sh>"
    "a8w4_moesum_ar_lamport",
    ("ds_w2h_tp4", 10): PARTS["HAR16"],
    ("ds_w2h_tp4", 16): PARTS["HAR16"],
    ("ds_w2h_borrow_dp_tp4", 13): PARTS["HAR16"],
}
GRAPH_PATH |= {("ds_layer_tp4", m): GRAPH_PATH["ds_layer_tp4", 13] for m in (10, 12)}


def _job_graph(state, shape, M, tokens=0, first=0, grow=0):
    if not state.member(_base(shape)):
        return None
    (layer, raw, shared), s, dev = _layer(state, shape), SHAPES[_base(shape)], state.device
    weights = {**to_megamoe_layout(raw), **shared_kwargs(shared)}
    if tokens:
        layer = new_layer(state, shape, weights, max_local_tokens=tokens)
    w2h, dirty, grew = None, None, None

    def capture(m, warm=True):
        static = [t.clone() for t in _batch(state, shape, m, 0)[1]]
        out = torch.empty_like(static[0])
        if warm:
            layer.prepare([-(-m // s.world) if s.mode == "ar" else m])
            side = torch.cuda.Stream(device=dev)  # a warm-up on a side stream, as capture wants
            side.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(side):
                layer.forward(*static, out=out)
            torch.cuda.current_stream(dev).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            layer.forward(*static, out=out)
        return graph, m, static, out, ">".join(layer.last_path)

    try:
        graphs, refused = [], None
        if first:
            graphs.append(capture(first))
            try:
                capture(M, warm=False)
            except RuntimeError as e:
                refused = "inside CUDA graph capture" in str(e)
        graphs.append(capture(M))
        if grow:  # GRAPH_GROW: a w2h_only layer's larger landing on this workspace, then free small blocks dirtied
            w2h = new_layer(state, shape, {**weights, "w2h_only": True}, max_local_tokens=tokens)
            before = layer._ws.hland.shape[1]
            w2h.forward(*_batch(state, shape, grow, 0)[1])
            torch.cuda.synchronize(dev)
            grew = w2h._ws is layer._ws and layer._ws.hland.shape[1] > before and not w2h.poll_errors()
            stats = torch.cuda.memory_stats(dev)
            free = stats["reserved_bytes.small_pool.current"] - stats["allocated_bytes.small_pool.current"]
            dirty = [torch.full((64,), -1, dtype=torch.int64, device=dev) for _ in range(free // 512 + 64)]
        rows = []
        for graph, m, static, out, path in graphs:
            for g in (1, 2):
                full, args = _batch(state, shape, m, g)
                for t, v in zip(static, args):
                    t.copy_(v)
                graph.replay()
                if tokens:  # the reference of this layer's path
                    ref = _group_reference(state, shape, raw, shared, full, _mid(shape, m, path))
                    row = {**check(out, ref[state.rank * m : (state.rank + 1) * m]), "identical": True, "path": path}
                    row["err"] = layer.poll_errors()
                else:
                    row = _verify(state, shape, m, full, out)[0]
                rows.append({**row, "M": m, "refused": refused, **({"grew": grew} if grow else {})})
            graph.reset()
        # then the last batch eagerly on its last group: the eager path, bitwise the replay where capture keeps it
        static, out = graphs[-1][2:4]
        y = layer.forward(*static).clone()
        err = rows[-1]["err"] | layer.poll_errors()
        rows[-1] |= {"eager": ">".join(layer.last_path), "bits": torch.equal(y, out), "err": err}
        return rows
    finally:
        del dirty
        if w2h is not None:
            w2h.close()
        if tokens:
            layer.close()


@pytest.mark.parametrize(
    "shape,M,tokens,first,grow",
    [(s, m, 0, 0, 0) for s, m in GRAPH] + [(*f, 0) for f in GRAPH_FIRST]
    + [(s, m, t, 0, g) for s, m, t, g in GRAPH_GROW],
    ids=[f"{s}_m{m}" for s, m in GRAPH] + [f"{s}_m{m}_t{t}_after{f}" for s, m, t, f in GRAPH_FIRST]
    + [f"{s}_m{m}_t{t}_grow{g}" for s, m, t, g in GRAPH_GROW],
)
def test_cuda_graph(pool, shape, M, tokens, first, grow):
    _skip_wide(pool, shape)
    for r in _rows(pool.run("graph", shape=shape, M=M, tokens=tokens, first=first, grow=grow), shape):
        eager = PATH_OF[shape, r["M"]][0]
        path = GRAPH_PATH.get((shape, r["M"])) or eager
        assert r["err"] == 0 and r["path"] == path and r["ok"] and r["identical"], r
        assert r["refused"] is (True if first else None) and r.get("grew") is (True if grow else None), r
        if "eager" in r:
            assert r["eager"] == eager and (r["bits"] or path != eager), r


# --- 2.3 waits on peers: shapes and the benchmark start every rank together and never time out ----------------------
# Per fused exit: the last rank starts 0.5 s late (right sums, no error bits); then, waits cut to 50 ms, it skips a
# call: the others give up in time with PEER's error bits (need, may; 1 reduce_flag / Down_tp, 2 decode,
# 4 moesum_lamport, 8 the ag_rs entry) and check_errors() raises; its own call then returns; reset() restores
# right sums. ds_layer_tp4 4: the whole-layer decode kernel (its Down waits on its own Gate/Up's mid, then the
# exchange); ds_layer_tp4 2817: the prefill Down_tp (its exit gathering the owners' sums);
# ds_w2h_tp4 4: the w2h_only layer's (its Down on every rank's mid slice, its exit on every rank's
# partials); ds_w2h_tp4 17: its ar stream H-split (the Down H on every rank's mid rows, reported as the entry, its exit
# on every rank's columns, as moesum_lamport). ds_dp4 401: the stream Gate/Up's waits on the pushed rows (dp_stream_ag)
# report as the entry too; ds_dp4 2049: the H-split's (the all-gathered mid, the pushed route sums) as well; ds_dp4
# 1408: Down_tp's wait for the x rows all-gathered by SDMA (x_wait) too; ds_dp4 256: the stream tier's H-split (its
# entry's sort waiting on the routes, the Down on the all-gathered mid, Y on the pushed sums) with blocks of 32 and
# whole rows from the entry; ds_w2h_dp4 5: the same with blocks of 16 on a w2h_only layer; ds_w2h_dp4 1: that layer's
# decode kernel (its Gate/Up on the entry's flags, its Down on every rank's mid slice, home's exit on every rank's
# partials: the entry and decode bits).
PEER = {("ds_layer_tp4", 17): (4, 4), ("ds_layer_tp4", 4): (2, 2)}
PEER |= {("ds_layer_tp4", 2817): (1, 1), ("ds_dp4", 1): (8, 10)}
PEER |= {("pro_layer_tp8", 5): (2, 2), ("pro_layer_tp8", 23): (4, 4)}
PEER |= {("pro_layer_tp8", 3585): (1, 1), ("pro_dp8", 1): (8, 10)}
PEER |= {("pro_dp8", 10): (8, 9)}
PEER |= {("ds_dp4", 401): (8, 9), ("ds_dp4", 2049): (8, 8), ("ds_dp4", 1408): (8, 9)}
PEER |= {("ds_dp4", 256): (8, 8), ("ds_w2h_tp4", 4): (2, 2), ("ds_w2h_dp4", 1): (10, 10), ("ds_w2h_dp4", 5): (8, 8)}
PEER |= {("ds_w2h_tp4", 17): (12, 12)}


def _job_peer(state, shape, M):
    from aiter.ops.flydsl import mega_moe_tp_gfx942 as mod

    if not state.member(_base(shape)):
        return None
    layer, world, dev = _layer(state, shape)[0], SHAPES[_base(shape)].world, state.device
    last, saved = state.rank == world - 1, (mod.WAIT_S, mod.FIRST_WAIT_S)

    def sync():
        torch.cuda.synchronize(dev)
        dist.barrier(group=state.tp[world][1])

    def checked(g, delay=0.0):  # every rank starts together, the last ``delay`` s later
        full, args = _batch(state, shape, M, g)
        sync()
        time.sleep(delay if last else 0.0)
        return _verify(state, shape, M, full, layer.forward(*args))[0]

    res = {"warm": checked(0), "late": checked(1, 0.5), "raised": ""}
    args = _batch(state, shape, M, 2)[1]
    mod.WAIT_S = mod.FIRST_WAIT_S = 0.05
    try:
        sync()
        began = time.perf_counter()
        if not last:  # the last rank skips this call
            layer.forward(*args)
            torch.cuda.synchronize(dev)
        res["took"], res["bits"] = time.perf_counter() - began, layer.poll_errors()
        try:
            layer.check_errors()
        except RuntimeError as e:
            res["raised"] = str(e)
        sync()
        if last:  # its own call after the others gave up
            layer.forward(*args)
            torch.cuda.synchronize(dev)
            layer.clear_errors()
        sync()
    finally:
        mod.WAIT_S, mod.FIRST_WAIT_S = saved
    layer.reset()
    return {**res, "reset": checked(3)}


@pytest.mark.parametrize("shape,M", PEER, ids=[f"{s}_m{m}" for s, m in PEER])
def test_peer_waits_and_timeouts(pool, shape, M):
    _skip_wide(pool, shape)
    (need, may), path, world = PEER[shape, M], PATH_OF[shape, M][0], SHAPES[_base(shape)].world
    for r in _rows(pool.run("peer", shape=shape, M=M), shape):
        for v in (r["warm"], r["late"], r["reset"]):
            assert v["err"] == 0 and v["path"] == path and v["ok"] and v["identical"], r
        if r["rank"] == world - 1:  # it skipped the call
            assert r["bits"] == 0 and not r["raised"], r
        else:
            assert r["bits"] & need == need and not r["bits"] & ~may, r
            assert "gave up" in r["raised"] and r["took"] < 5.0, r


# --- 2.4 the BF16 intermediate's precision: the prefill references round it as the kernels do (the tolerance can't) --
# References only, DeepSeek-V4.1-Flash TP4 M 4096 (ds_layer_tp4's first prefill case in the bench): the relative L2
# error to no quantization ("none") of "bf16" is <= 1.05 x that of "row", and the two references differ.
def _job_guard(state, shape, M):
    if not state.member(shape):
        return None
    _, raw, shared = _layer(state, shape)
    full, refs = state.inputs(shape, M, 0), {}
    for q in ("none", "row", "bf16"):
        refs[q] = group_reference(state, shape, raw, shared, full, q).double()
    none = refs["none"]
    rel = {q: ((refs[q] - none).norm() / none.norm()).item() for q in refs}
    return {**rel, "differs": not torch.equal(refs["row"], refs["bf16"])}


def test_mid_precision_guard(pool):
    r = pool.run("guard", shape="ds_layer_tp4", M=4096)[0]
    print(f"ds_layer_tp4_m4096 relative L2 to 'none': row {r['row']:.4%}, bf16 {r['bf16']:.4%}")
    assert r["differs"] and r["bf16"] <= 1.05 * r["row"], r


# --- 2.4b the H-split's 32-bit offsets: a max_local_tokens whose sorted-row capacity puts its landing or route sums ---
# past 2**31 bytes (ds_dp4: from 33947 rows per rank; the route sums [rows, H / 4] BF16 bind first) keeps the layer on
# Down_tp: M_r 2049 (an H-split row of PATHS) takes Down_tp's path and passes the acceptance; its x all-gather by SDMA
# (dp_xag_min_m) grows the workspace by less than HSPLIT_CAP_GROW bytes (its queues' flags: no H-split landing, ~2 GiB).
# HSPLIT_NONE: a layer whose max_local_tokens stays below dp_hsplit's first M_r (1409) likewise takes no landing on its
# SDMA x batches (M_r 1408: PATHS' last Down_tp row); HSPLIT_LAZY: nor does one that reaches it, before its first
# H-split batch. Last column: the H-split w2 copy set_weights builds -- "h" w2h, read by the prefill H-split and the
# stream tier's (dp_stream_hsplit, M_r >= 256) alike -- only for a layer whose max_local_tokens reaches either, none past
# the 32-bit cap; the TP w2 arrays keep storages of their own, and w2h's FP4 codes are as many bytes as the TP w2's (one
# more copy of the matrix: H / world rows x the whole I against H rows x this rank's I slice; _w2_bytes).
# HSPLIT_SMALL: layers below dp_hsplit's first M_r on a stream-tier batch (PATHS' path): max_local_tokens 255 builds no
# copy (M_r 193), 256 builds w2h for the stream tier's H-split (M_r 256); neither takes the prefill H-split's landing
# ("land").
HSPLIT_CAP = ("ds_dp4", 2049, 33947, "")
HSPLIT_NONE = ("ds_dp4", 1408, 1408, "h")
HSPLIT_LAZY = ("ds_dp4", 1408, 2049, "h")
HSPLIT_SMALL = (("ds_dp4", 193, 255, ""), ("ds_dp4", 256, 256, "h"))
HSPLIT_CAP_GROW = 1 << 20
# HSPLIT_CAP's layer around its stream tier's end (M_r, the reference's mid, path): no H-split there either
# (dp_stream_hsplit), so the tier keeps R 44 (dp_stream_hsplit_max_rows bounds the H-split's batches only): M_r 401
# keeps the TP stream path, its entry's sort not the deterministic one, and the block-64 Down_tp; 705 (the stream
# H-split on a layer with it) is a prefill batch, Down_tp with the SDMA x (PATHS' 865 row).
HSPLIT_CAP_STREAM = (
    (
        401,
        "row",
        "a8w4_quant_ag_head_sort>a8w4_gateup_stream_bm64_sh_ag_q>a8w4_down_stream_bm64_rs_sh>a8w4_down_rs_wait",
    ),
    (705, "bf16", PATH_OF["ds_dp4", 865][0]),
)


def _ws_bytes(ws):
    return sum(t.untyped_storage().nbytes() for t in vars(ws).values() if isinstance(t, torch.Tensor))


def _w2_bytes(layer):
    # (the TP w2 arrays' bytes, the bytes of the storages holding them, the TP w2's and w2h's FP4 codes' bytes)
    w = layer._weights
    tp = (w.w2, w.w2_delta, w.w2_scale)
    held = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tp}
    w2h = layer._w2h_g if layer._w2h_g is not None else layer._w2h
    codes = 0 if w2h is None else w2h[0].numel() * w2h[0].element_size()
    return sum(t.numel() * t.element_size() for t in tp), sum(held.values()), w.w2.numel() * w.w2.element_size(), codes


def _job_hsplit_cap(state, shape, M, tokens):
    if not state.member(shape):
        return None
    _, raw, shared = _layer(state, shape)
    big = new_layer(state, shape, {**to_megamoe_layout(raw), **shared_kwargs(shared)}, max_local_tokens=tokens)
    try:
        full, args = _batch(state, shape, M, 0)
        before = _ws_bytes(big._ws)
        y = big.forward(*args)
        # this layer's own path picks the reference (_verify reads the pool layer's path)
        ref = _group_reference(state, shape, raw, shared, full, _mid(shape, M, ">".join(big.last_path)))
        row = {**check(y, ref[state.rank * M : (state.rank + 1) * M]), "identical": True}
        grew = _ws_bytes(big._ws) - before
        w2 = "h" * (big._w2h_g is not None or big._w2h is not None)
        land = big._ws.gland is not None
        tp, held, codes, codes_h = _w2_bytes(big)
        rows = [{**row, "path": ">".join(big.last_path), "err": big.poll_errors(), "grew": grew, "w2": w2, "land": land,
                 "w2_tp": tp, "w2_held": held, "w2_codes": codes, "w2h_codes": codes_h}]
        if tokens == HSPLIT_CAP[2]:
            for m, mid, _ in HSPLIT_CAP_STREAM:
                full, args = _batch(state, shape, m, 0)
                y = big.forward(*args)
                ref = _group_reference(state, shape, raw, shared, full, mid)[state.rank * m : (state.rank + 1) * m]
                rows.append({**check(y, ref), "path": ">".join(big.last_path), "err": big.poll_errors(), "stream": m})
        return rows
    finally:
        big.close()


def test_hsplit_capacity_falls_back(pool):
    for shape, M, tokens, w2 in (HSPLIT_CAP, HSPLIT_NONE, HSPLIT_LAZY, *HSPLIT_SMALL):
        _skip_wide(pool, shape)
        for r in _rows(pool.run("hsplit_cap", shape=shape, M=M, tokens=tokens), shape):
            assert r["err"] == 0 and r["ok"], r
            if r.get("stream"):
                assert r["path"] == {m: p for m, _, p in HSPLIT_CAP_STREAM}[r["stream"]], r
                continue
            assert r["w2_held"] == r["w2_tp"] and r["w2h_codes"] == r["w2_codes"] * ("h" in w2), r
            if (shape, M, tokens, w2) in HSPLIT_SMALL:
                assert r["path"] == PATH_OF[shape, M][0] and r["w2"] == w2 and not r["land"], r
                continue
            assert "a8w4_down_prefill_bm64_rs" in r["path"] and "a8w4_midag_send" not in r["path"], r
            assert "a8w4_xag_send" in r["path"] and r["grew"] < HSPLIT_CAP_GROW and r["w2"] == w2, r


# --- 2.4c the H-split's 1 x 128 intermediate (HSPLIT_G128), ds_dp4 M_r 2049 (an H-split batch): its reference's
# relative L2 error to no quantization ("none") is <= that of the per-row one ("bf16"), and the two differ; with the
# shared expert off (its column -1: the home rank's whole-I shared is not the references' per-slice one), the layer's
# output is G128_NEAR times nearer (calc_diff) the 1 x 128 reference than the per-row one: the tolerance passes both.
# M_r 512, the stream tier's H-split (its Down a8w4_down_stream_h..._g128): the output likewise G128_NEAR times nearer
# "f32g" than "row", the shared expert on (a route of the rank's slice there, grouped by "f32g" too).
G128_NEAR = 10.0
G128_GUARD = {2049: ("bf16", "bf16g"), 512: ("row", "f32g")}  # M_r: (the per-row reference's mid, the 1 x 128 one's)


def _job_guard_g128(state, shape, M):
    if not state.member(shape):
        return None
    layer, raw, shared = _layer(state, shape)
    row_q, group_q = G128_GUARD[M]
    batch, rel = _batch(state, shape, M, 0)[0], {}
    if group_q == "bf16g":
        refs = {q: _group_reference(state, shape, raw, shared, batch, q).double() for q in ("none", row_q, group_q)}
        none = refs["none"]
        rel = {q: ((refs[q] - none).norm() / none.norm()).item() for q in refs}
        rel["differs"] = not torch.equal(refs[row_q], refs[group_q])
        x, tw, ids = batch
        batch = (x, tw, torch.cat([ids[:, :-1], torch.full_like(ids[:, -1:], -1)], dim=1))
    rows = slice(state.rank * M, (state.rank + 1) * M)
    y = layer.forward(*(t[rows] for t in batch))
    path, err = ">".join(layer.last_path), layer.poll_errors()
    near = {}
    for q in (row_q, group_q):
        near[f"near_{q}"] = check(y, _group_reference(state, shape, raw, shared, batch, q)[rows])["calc_diff"]
    return {**rel, **near, "path": path, "err": err}


def test_hsplit_g128_precision_guard(pool):
    rows = _rows(pool.run("guard_g128", shape="ds_dp4", M=2049), "ds_dp4")
    r = rows[0]
    print(f"ds_dp4_m2049 relative L2 to 'none': bf16 {r['bf16']:.4%}, bf16g {r['bf16g']:.4%}")
    assert r["differs"] and r["bf16g"] <= r["bf16"], r
    for r in rows:
        print(f"rank {r['rank']} calc_diff to bf16 {r['near_bf16']:.3e}, to bf16g {r['near_bf16g']:.3e}")
        assert r["err"] == 0 and "a8w4_down_lm" in r["path"], r
        assert r["near_bf16g"] * G128_NEAR <= r["near_bf16"], r
    for r in _rows(pool.run("guard_g128", shape="ds_dp4", M=512), "ds_dp4"):
        print(f"ds_dp4_m512 rank {r['rank']} calc_diff to row {r['near_row']:.3e}, to f32g {r['near_f32g']:.3e}")
        assert r["err"] == 0 and _stream_g128(r["path"]), r
        assert r["near_f32g"] * G128_NEAR <= r["near_row"], r


# --- 2.5 the ag_rs entry's quantization and sum order, bitwise: the tolerance passes another one ---------------------
# A DP shape has its ar layer's weights (WEIGHTS_OF): on the decode, moesum_lamport and reduce_flag paths (DP_RULE's
# first part) its rows are bitwise the ar layer's (M_r > 1 on _hard_rows, non-finite outputs left out); on the prefill
# path (its second part, the home ranks sum column blocks) the output is the f32 sum in rank order 0..W-1 of the ranks'
# partials (the layer with only that rank's weights live, the others zero), rounded to BF16 once. pro_dp8: the same on
# 8 ranks (the decode exchange's lanes poll two ranks each; M_r 33: the folded shared expert and reduce_flag against the
# ar layer's folded one and moesum_lamport; M_r 128: its blocks of 32 and reduce_flag against the ar layer's blocks of
# 64 and streamed Down_tp, the ag_rs layer's own block bounds); its prefill row's home rank (ds_dp4's too: the tune's
# dp_shared_local) adds the whole shared expert of its own rows (kernels.md 3.6), so the row and the sum of its
# live-rank parts pass the acceptance against the FP32 reference instead (DP_LOCAL_SHARED). mtp_dp4: its prefill row
# only (its layer folds the shared expert: the rank-order sum, bitwise). The decode tier at M_r 1 only: on _hard_rows
# its all-+-inf row comes out finite on both layers but not bitwise the same (quant_ag or the fused entry alike).
# ds_dp4 401 / 704: the block-64 stream's H-split (dp_stream_ag, dp_stream_hsplit: another sum order than the ar
# layer's, checked as the prefill rows), whose Gate/Up pushes the rows past their first 1 KiB; ds_dp4 865: Down_tp (x
# all-gathered by SDMA); ds_dp4 2049: the H-split (dp_hsplit); both H-splits' w2 re-exchanged by every set_weights
# (each rank's H quarter over all I). ds_dp4 128: the stream tier's blocks of 32 in XCD chunks (dp_stream_xcd_chunk)
# after an entry of 32 workgroups (dp_entry_wgs: up to 64) with the sort in its launch (dp_entry_sort), the mid
# quantized in the Gate/Up (dp_stream_qout).
DP_RULE = {  # shape: ({M_r: the PATHS row (M) of its path}, the prefill rows' M_r)
    "ds_dp4": ({1: 1, 5: 5, 32: 26, 128: 128}, (401, 704, 865, 2049)),
    "mtp_dp4": ({}, (342,)),
    "pro_dp8": ({1: 1, 4: 3, 32: 10, 33: 33, 128: 10}, (353,)),
}
DP_LOCAL_SHARED = {"pro_dp8", "ds_dp4"}


def _hard_rows(x):
    """x scaled per row by e^(3 N(0, 1)), the same on every rank; row 7 i: 0, -0, +-3e38, 1e-38 (BF16 subnormal),
    +-inf, NaN, then peaks 2e-16 / 2.1e-16 (240 * 2^-60: the entry's IEEE division) and 15 / 3
    (FP8 ties)."""
    gen = torch.Generator().manual_seed(SEED + x.shape[0])
    scale = torch.exp(torch.randn(x.shape[0], 1, generator=gen) * 3)
    y = x.float() * scale.to(x.device)
    peaks = (0.0, -0.0, 3e38, 1e-38, float("inf"), float("nan"))
    for i, v in enumerate(peaks + (2.0e-16, 2.1e-16, 15.0, 3.0)):
        r = (i * 7) % x.shape[0]
        y[r] = y[r] / y[r].abs().max() * v if i >= len(peaks) else v
        if i < len(peaks) and v > 1:
            y[r, ::3] = -v
    return y.to(torch.bfloat16)


def _job_dp_rule(state, shape):
    if not state.member(shape):
        return None
    (dp, raw, shared), ar = _layer(state, shape), _layer(state, WEIGHTS_OF[shape])[0]
    (same_rows, homes), world, rows = DP_RULE[shape], SHAPES[shape].world, []
    for m in same_rows:
        x, tw, ids = state.inputs(shape, world * m, 1)
        full = (_hard_rows(x) if m > 1 else x, tw, ids)
        mine = slice(state.rank * m, (state.rank + 1) * m)
        y = dp.forward(*(t[mine] for t in full)).clone()
        path, want = ">".join(dp.last_path), ar.forward(*full)[mine]
        keep = torch.isfinite(want).all(1)
        same = torch.equal(y[keep], want[keep])
        rows.append({"M": m, "path": path, "kept": int(keep.sum()), "same": same})
    real = {**to_megamoe_layout(raw), **shared_kwargs(shared)}
    zero = {k: t.view(torch.uint8).mul(0).view(t.dtype) for k, t in real.items()}
    zero |= {k: torch.ones_like(t) for k, t in real.items() if t.dtype == torch.float32}
    for home in homes:
        full, args = _batch(state, shape, home, 2)
        y, path = dp.forward(*args).clone(), ">".join(dp.last_path)
        parts = []  # zero: MXFP4 / FP8 codes 0 (whatever scale), unit per-row scales
        try:
            for live in range(world):
                dp.set_weights(**(real if live == state.rank else zero))
                parts.append(dp.forward(*args).float())
        finally:
            dp.set_weights(**real)
        total = sum(parts[1:], parts[0])
        if shape in DP_LOCAL_SHARED:
            q = _mid(shape, home, path)
            ref = _group_reference(state, shape, raw, shared, full, q)
            ref = ref[state.rank * home : (state.rank + 1) * home]
            same = check(y, ref)["ok"] and check(total, ref)["ok"]
        else:
            same = torch.equal(y, total.bfloat16())
        rows.append({"M": home, "path": path, "kept": home, "same": same})
    return [{**r, "err": dp.poll_errors() | ar.poll_errors()} for r in rows]


@pytest.mark.parametrize("shape", DP_RULE)
def test_dp_entry_and_sum_order(pool, shape):
    _skip_wide(pool, shape)
    (same_rows, homes), world = DP_RULE[shape], SHAPES[shape].world
    rows = _rows(pool.run("dp_rule", shape=shape), shape)
    want = {m: PATH_OF[shape, n][0] for m, n in [*same_rows.items(), *((h, h) for h in homes)]}
    for r in rows:
        assert r["err"] == 0 and r["path"] == want[r["M"]] and r["same"], r
    for m in same_rows:  # the inf / NaN / 3e38 rows aside
        assert sum(r["kept"] for r in rows if r["M"] == m) >= world * m - 3, rows


# --- 2.6 the whole-layer decode kernel, bitwise: the tolerance passes another kernel's bits --------------------------
# ds M 2 / 3 (decode_fused: one Gate/Up task a workgroup) and 4 / 6 (two), two input groups each: the layer's output
# is bitwise that of the two kernels it replaces (_fused_tasks stubbed to 0, as at M 1 / 7). test_dp_entry_and_sum_order
# reaches M 4 only (ar M = 4 M_r).
FUSED_BITS_M = (2, 3, 4, 6)


def _job_fused_bits(state):
    if not state.member("ds_layer_tp4"):
        return None
    layer, rows = _layer(state, "ds_layer_tp4")[0], []
    for M, g in itertools.product(FUSED_BITS_M, (1, 2)):
        args = _batch(state, "ds_layer_tp4", M, g, masked=True)[1]
        y, fused = layer.forward(*args).clone(), ">".join(layer.last_path)
        layer._fused_tasks = lambda *_: 0
        try:
            two, path = layer.forward(*args).clone(), ">".join(layer.last_path)
        finally:
            del layer._fused_tasks
        rows.append({"M": M, "paths": (fused, path), "same": torch.equal(y, two), "err": layer.poll_errors()})
    return rows


def test_decode_fused_bitwise(pool):
    _skip_wide(pool, "ds_layer_tp4")
    want = (PATH_OF["ds_layer_tp4", 2][0], PATH_OF["ds_layer_tp4", 1][0])
    rows = _rows(pool.run("fused_bits"), "ds_layer_tp4")
    assert len(rows) == 4 * 2 * len(FUSED_BITS_M), rows
    for r in rows:
        assert r["err"] == 0 and r["paths"] == want and r["same"], r


# --- 2.7 weights_from across calls: the shapes' layers take their weights once and stay open ------------------------
# sglang's ar instance (ds_borrow_tp4) on a fresh ag_rs layer's weights, M 2 (the whole-layer decode kernel) and 17
# (the stream tier): its output stays bitwise the own-weights layer's (ds_layer_tp4) after the lender's set_weights on
# other weights (the lender's tensors then all new) and after the lender's close: it keeps the tensors it took.
BORROW_CALLS_M = (2, 17)


def _job_borrow_calls(state):
    if not state.member("ds_dp4"):
        return None
    raw, shared = state.weights("ds_dp4")
    lender = new_layer(state, "ds_dp4", {**to_megamoe_layout(raw), **shared_kwargs(shared)})
    layer = new_layer(state, "ds_layer_tp4", {"weights_from": lender}, max_local_tokens=AR_TOKENS)
    try:
        args = [_batch(state, "ds_borrow_tp4", M, 1, masked=True)[1] for M in BORROW_CALLS_M]
        want = [_layer(state, "ds_layer_tp4")[0].forward(*a).clone() for a in args]
        same = [torch.equal(layer.forward(*a), y) for a, y in zip(args, want)]
        lent = _lent(lender, layer)
        raw1, shared1 = state.weights("ds_dp4", variant=1)
        lender.set_weights(**to_megamoe_layout(raw1), **shared_kwargs(shared1))
        moved = not _lent(lender, layer)
        same += [torch.equal(layer.forward(*a), y) for a, y in zip(args, want)]
        lender.close()
        same += [torch.equal(layer.forward(*a), y) for a, y in zip(args, want)]
        return {"lent": lent, "moved": moved, "same": same, "err": layer.poll_errors()}
    finally:
        layer.close()
        lender.close()


def test_borrowed_weights_outlive_lender(pool):
    _skip_wide(pool, "ds_dp4")
    for r in _rows(pool.run("borrow_calls"), "ds_dp4"):
        assert r["err"] == 0 and r["lent"] and r["moved"] and r["same"] == [True] * 3 * len(BORROW_CALLS_M), r


# --- 2.8 a communicator's own gloo group across close: the shapes' layers stay open until the pool exits -------------
# The ON_DEFAULT_GROUPS layer spanning the pool (no cpu_group: its communicator made its own gloo group) runs a batch
# and closes mid-session: the last instance on that communicator, so every rank waits on the group, then destroys it.
# The layer built again the same way (a new own group) gives the same bits; every rank answering: no close hung.
OWN_GROUP_M = 7


def _job_own_group(state, shape):
    args = _batch(state, shape, OWN_GROUP_M, 0)[1]
    layer = _layer(state, shape)[0]
    comm, want, path = layer._comm, layer.forward(*args).clone(), ">".join(layer.last_path)
    own, err = comm._own_cpu_group is not None, layer.poll_errors()
    state.layers.pop(shape)[0].close()
    closed = comm._own_cpu_group is None
    layer = _layer(state, shape)[0]
    same = torch.equal(layer.forward(*args), want) and ">".join(layer.last_path) == path
    own = own and layer._comm is not comm and layer._comm._own_cpu_group is not None
    return {"own": own, "closed": closed, "same": same, "err": err | layer.poll_errors()}


def test_own_gloo_group_close(pool):
    shape = next((s for s in ON_DEFAULT_GROUPS if SHAPES[s].world == pool.world), None)
    if shape is None:
        pytest.skip(f"no layer of ON_DEFAULT_GROUPS spans the pool's {pool.world} GPUs")
    for r in _rows(pool.run("own_group", shape=shape), shape):
        assert r["err"] == 0 and r["own"] and r["closed"] and r["same"], r


# ==== Region 3: benchmark (python <this file> [--cases ...]), after the last test ====================================
# Baseline (mf's baseline column): the layer of mega-tp-a8w4-slim M6 (14e8de3085) plus this benchmark, frozen by the
# commit that adds this benchmark; the layer is called as
# MegaMoeTPGfx942.forward. Reference (MF_REF impl a8w4_ptpc, every case): moe-a8w4-roofline M32's (f495a13d7)
# single-GPU flydsl_moe_a8w4_ptpc from $MEGA_TP_REF_SRC (an aiter tree at that commit, TreeLoader) with frozen
# collectives (RefComm): ar the op, then an all-reduce; ag_rs an all-gather, the op on every rank's rows, then a
# reduce-scatter. Cases: {tp2, tp4, ds_layer_tp4} x M in {1, 2, 4, ..., 32768, 48} (ar), ds_dp4 x M_r in {1, 2, 4, ...,
# 8192, 12} (ag_rs) -- the 66 SPEC cases -- and ds_dp4 M_r 1280 (sglang's padded prefill rows; Down_tp below the
# H-split's M_r 1409), then ds_layer_tp4 M 1280 (its streamed Down_tp tier, M 1025-1536, between
# the powers of 2), mtp_layer_tp4 x M in {1, 2, 4, ..., 32768} and mtp_dp4 x M_r in {1, 2, 4, ..., 8192}, then the MTP
# tiers between the powers of 2: mtp_layer_tp4 M 1152 (streamed blocks of 32 with Down_tp, M 1025-1194) and 1280 (blocks
# of 64 with Down_tp, M 1195-1365), mtp_dp4 M_r 320 (eight-wave streamed blocks of 64, M_r 299-341): 101 cases, run in
# this order (a setup per run of one shape's cases); then DeepSeek-V4-Pro on 8 GPUs (skipped on fewer): pro_layer_tp8 x
# M in {1, 2, 4, ..., 32768, 1280 (its streamed Down_tp tier, M 1025-1536)} and pro_dp8 x M_r in {1, 2, 4, ..., 4096}.
# On pro_dp8 also EP_REF (printed after a8w4_ptpc's MF_REF, so not mf's column): ROCm/aiter#8530's MegaMoEGfx942 a8w4
# over EP8 (tingqli:tq/mega-gfx942-dsv41 at fca78a10d, from $MEGA_TP_REF8530_SRC, an aiter tree at that commit, with
# this layer added to its whitelists in memory), on the same rows, routing (the routed columns: it has no shared
# expert) and weights (a rank's 48 experts at full I: the TP ranks' slices put together, the same bytes); each of its
# paths (main, large_M, small_M up to EP_SMALL_M tokens per rank) alternates with the others call by call, the fastest
# one is reported; its outputs are checked against the reference of its quantization (x and the intermediate per 1 x 128
# group, "g128": the TP slices of I hold whole groups) without the shared expert. Cold-cache protocol: before
# every timed call a 512 MiB flush, an idle gap longer than any implementation's host issue time and a 128-byte custom
# all-reduce aligning the ranks; one call = forward with its cross-rank sum; per call the slowest rank; median of ITERS
# calls over GROUPS input groups; the implementations alternate call by call. Every timed output of every rank must pass
# the acceptance against the FP32 reference ("row"; H-split: "bf16g"; the stream tier's H-split with its Down labeled
# _g128: "f32g"), ar bitwise the same on every rank, ag_rs a second call bitwise the first (the references' Down adds
# atomically: exempt), else FAIL. flops per rank and call: 6 * rows * H * (topk + 1 with a shared expert) * I; bytes:
# the weights of the experts the batch selects and of the shared expert (the op's layout), x read and y written. Side
# streams: HIP binds a stream at its first launch to the least used of GPU_MAX_HW_QUEUES (4) hardware queues, so one
# first launched after others (RCCL's, ...) may share the main stream's and run behind it (a8w4_ptpc's shared_fork 2-22%
# slower after the 100 cases than alone); each worker therefore launches on ours' and a8w4_ptpc's side streams first,
# right after the main stream, and checks they run beside it.
# CUDA graph cases (GRAPH_TOKENS, after the others: ds_layer_tp4_g<M>, M 1-136, as sglang's decode runs the ar instance
# under CUDA graph): ours (after prepare()), then a8w4_ptpc, each on its own -- WARMUP eager calls on every input group,
# its GROUPS calls (call g on input group g, its own routing) captured into one graph (a8w4_ptpc's custom all-reduce
# copies in; where a rank cannot capture a8w4_ptpc: no MF_REF), replayed back to back (no flush, idle gap or alignment
# between replays) after an alignment, two untimed, then GRAPH_REPLAYS timed, the graph freed --; per call: the median
# over those of the slowest rank's replay time / GROUPS (bursts of slow replays spread the medians of 30 by up to 9%, of
# 120 by up to 2%); flops and bytes as the eager case of that M. The last replay's outputs pass the acceptance as the
# eager ones (ar: bitwise the same on every rank), no error bits; INFO shows the captured paths (inside capture ds and
# ds_w2h M 10-16 take the stream tier: TUNE's decode_max_m_graph, decode_w2h_max_m_graph). --kernels skips them. Added
# after those, their order kept: ds_layer_tp4 M 10 / 12, then the w2h_only ar layer's.
# The w2h_only layers' cases (W2H_ONLY, last: sglang's instances built w2h_only hold no TP-layout w2): each on its
# shape's weights and inputs, so with that shape's reference, a8w4_ptpc, flops and bytes; ds_w2h_tp4 under CUDA graph as
# above, M 1 (its decode kernel, w2h decoded before the mid arrives: PRE), 8 (that kernel without PRE), 64 / 136 (the ar
# stream H-split, blocks of 16 / 32); ds_w2h_dp4 eagerly as ds_dp4's, M_r 4 (the DP whole-layer decode kernel), 64 /
# 1024 (the stream tier's H-split, M_r 5-1120 on such a layer: blocks of 32 / 64), 4096 (the large-M H-split).
# --kernels (off by default): after a case's timing, KERNEL_CALLS more calls of ours and a8w4_ptpc each with the same
# protocol under torch.profiler: per GPU op the slowest rank's median device time with kernel_cost's FLOPs, HBM and
# XGMI bytes against PEAK_* (spec) and REACH_* (measured here; XGMI per link) (MF_KERNEL lines, not metrics; a table).
OURS, REF = "mega_moe_tp_gfx942", "a8w4_ptpc"
BENCH_SHAPES = ("tp2", "tp4", "ds_layer_tp4", "ds_dp4")
TOKENS = {s: sorted({1 << i for i in range(16)} | {48}) for s in BENCH_SHAPES[:3]}
TOKENS["ds_dp4"] = sorted({1 << i for i in range(14)} | {12, 1280})
CASES = [f"{s}_m{m}" for s in BENCH_SHAPES for m in TOKENS[s]]
CASES += ["ds_layer_tp4_m1280", *(f"mtp_layer_tp4_m{1 << i}" for i in range(16))]
CASES += [f"mtp_dp4_m{1 << i}" for i in range(14)]
CASES += ["mtp_layer_tp4_m1152", "mtp_layer_tp4_m1280", "mtp_dp4_m320"]
CASES += [f"pro_layer_tp8_m{m}" for m in sorted({1 << i for i in range(16)} | {1280})]
CASES += [f"pro_dp8_m{1 << i}" for i in range(13)]
# the CUDA graph cases, after the others (ds_layer_tp4's M 10 / 12 after its first ones: their order kept)
GRAPH_TOKENS = {"ds_layer_tp4": (1, 2, 4, 8, 13, 16, 32, 64, 136, 10, 12), "ds_w2h_tp4": (1, 8, 64, 136)}
CASES += [f"{s}_g{m}" for s, ms in GRAPH_TOKENS.items() for m in ms]
CASES += [f"ds_w2h_dp4_m{m}" for m in (4, 64, 1024, 4096)]  # last: the w2h_only ag_rs layer's
WARMUP, ITERS, GROUPS = 3, 30, 4
GRAPH_REPLAYS = 120  # timed replays of a CUDA graph case
FLUSH_BYTES, IDLE_US = 512 << 20, 200
KERNEL_CALLS = 10
# MI300X spec: FP8 dense (1216 SIMD x 1024 FLOP/clk x 2.1 GHz), HBM
PEAK_TFLOPS, PEAK_TBPS = 2614.9, 5.3
# reachable here (2026-12-07, mf runs 150135-629c / 150535-18cf, hybrid-eval's ceil.py): FP8 _scaled_mm (hipBLASLt) at
# its fastest (8192^3), HBM read (sum of 4 GiB), XGMI per link (8-GPU RCCL all_to_all of 1 GiB: egress / 7; 4 GPUs: 46)
REACH_TFLOPS, REACH_TBPS, REACH_XGMI_GBPS = 1135.0, 4.55, 41.6
# a8w4_ptpc's collectives: the all-reduce custom below REF_AR_RCCL_MIN_BYTES (where should_custom_ar takes the tensor),
# RCCL from there on; the all-gather one custom_all_gatherv of x and the routing below REF_AG_RCCL_MIN_BYTES of x (where
# it takes them), else RCCL for x and the custom gather (RCCL where it declines) for the routing; the reduce-scatter
# custom below REF_RS_RCCL_MIN_BYTES (where should_custom_rs takes the partials), RCCL from there on. 8 ranks, as 2 / 4:
# where the two measured level, this protocol on 8x MI300X with Pro's tensors (custom / RCCL us): AR 52 MiB (52.5 MiB:
# 377 / 376), AG 3 MiB (3.17 MiB: 130 / 131), RS 33 MiB (33.25 MiB: 159 / 159).
REF_AR_RCCL_MIN_BYTES = {2: 6 << 20, 4: 13 << 20, 8: 52 << 20}
REF_AG_RCCL_MIN_BYTES = {4: 6 << 20, 8: 3 << 20}
REF_RS_RCCL_MIN_BYTES = {4: 26 << 20, 8: 33 << 20}
REF_ENV, REF_PACKAGE = "MEGA_TP_REF_SRC", "_mega_tp_ref"
# the reference's own modules (aiter.ops.flydsl.<name>), always the reference tree's: the op and its A8W4 kernels
REF_OWN = re.compile(r"moe_a8w4|kernels\.moe_gemm_2stage\.gfx9_fp8\.\w+_a8w4")
REF_LOADED = []
EP_ENV, EP_PACKAGE = "MEGA_TP_REF8530_SRC", "_mega_moe_8530"
EP_REF = "mega_moe_gfx942_8530_ep8_noshared"
EP_OWN = re.compile(r"kernels\.mega_moe_gfx942(\.[\w.]+)?")
EP_LAYER = (7168, 3072, 384)  # (H, I, experts) added to its whitelists
EP_SMALL_M, EP_HEAP = 128, "16G"
EP_LOADED = []


class TreeLoader(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Imports ``<package>.<name>`` (src: another aiter tree's aiter/ops/flydsl): ``own``'s modules, packages and
    modules differing from this tree's from src's file (``aiter.ops.flydsl.`` in it -> ``package``), the others
    as aliases of this tree's byte-identical modules (sharing their state)."""

    def __init__(self, package, src, tree, own=REF_OWN):
        self.package, self.src, self.tree = package, Path(src), Path(tree)
        self.own, self.aliases, self.specs = own, {}, {}

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.package and not fullname.startswith(self.package + "."):
            return None
        rel = fullname[len(self.package) + 1 :]
        base = self.src.joinpath(*rel.split(".")) if rel else self.src
        spec = importlib.util.spec_from_file_location
        if (base / "__init__.py").is_file():
            init, places = base / "__init__.py", [str(base)]
            return spec(fullname, init, loader=self, submodule_search_locations=places)
        file = base.with_suffix(".py")
        if not file.is_file():
            return None
        tree = self.tree.joinpath(*rel.split(".")).with_suffix(".py")
        same = tree.is_file() and tree.read_bytes() == file.read_bytes()
        if same and not self.own.fullmatch(rel):
            self.aliases[fullname] = "aiter.ops.flydsl." + rel
        return spec(fullname, file, loader=self)

    def create_module(self, spec):
        if spec.name not in self.aliases:
            return None
        module = importlib.import_module(self.aliases[spec.name])
        self.specs[spec.name] = module.__spec__
        return module

    def exec_module(self, module):
        name = module.__spec__.name
        if name in self.aliases:  # the import system replaced the tree module's spec
            module.__spec__ = self.specs[name]
        elif name != self.package:
            file = module.__spec__.origin
            text = Path(file).read_text(encoding="utf-8")
            src = re.sub(r"\baiter\.ops\.flydsl\.", self.package + ".", text)
            exec(compile(src, file, "exec"), module.__dict__)  # noqa: S102 (src's file)


def load_ref():
    """(moe_a8w4 of $MEGA_TP_REF_SRC, imported once per process; its own modules, each that tree's file)."""
    if not REF_LOADED:
        import aiter.ops.flydsl as tree

        src = Path(os.environ[REF_ENV]) / "aiter" / "ops" / "flydsl"
        loader = TreeLoader(REF_PACKAGE, src, Path(tree.__file__).parent)
        sys.meta_path.insert(0, loader)
        mod, own = importlib.import_module(f"{REF_PACKAGE}.moe_a8w4"), []
        # Pro's hidden size gets a8w4_ptpc's decode tier as its other hidden sizes from 4096 on do, up to DECODE_MAX_M
        # tokens (user 12-07): its Gate/Up decode takes K % 512 == 0, but it lets only hidden <= 4096 and the
        # DECODE_WIDE_HIDDEN ones (5120) in, so Pro's TP8 M <= 7 would skip its decode kernels
        fits = mod._decode_gateup_fits
        mod._decode_gateup_fits = lambda H: fits(H) or H == 7168
        for full in sorted(n for n in sys.modules if n.startswith(REF_PACKAGE + ".")):
            rel = full[len(REF_PACKAGE) + 1 :]
            if REF_OWN.fullmatch(rel):
                origin = Path(sys.modules[full].__file__).resolve()
                assert origin.is_relative_to(src.resolve()), (full, origin)
                own.append(rel.rsplit(".", 1)[-1])
        assert "moe_a8w4" in own and len(own) > 1, own
        REF_LOADED.append((mod, f"{mod.__file__} own={','.join(own)}"))
    return REF_LOADED[0]


def as_blocks32(shared):
    """The shared expert with E8M0 128x128 block scales as 32x32 ones (a8w4_ptpc takes those; the same factors)."""
    if shared is None or shared[1].dtype == torch.float32:
        return shared
    if shared[0].shape[0] == 32 * shared[1].shape[0]:
        return shared

    def blocks32(s):
        codes = s.view(torch.uint8).repeat_interleave(4, 0).repeat_interleave(4, 1)
        return codes.view(s.dtype)

    return shared[0], blocks32(shared[1]), shared[2], blocks32(shared[3])


def load_8530():
    """MegaMoEGfx942 of $MEGA_TP_REF8530_SRC as EP_PACKAGE, imported once per process, EP_LAYER added in memory to its
    whitelists (mega_moe._LAYERS, large_m.host._LAYERS); or why it cannot load (a string).
    """
    if not EP_LOADED:
        try:
            import aiter.ops.flydsl as tree

            src = Path(os.environ[EP_ENV]) / "aiter" / "ops" / "flydsl"
            loader = TreeLoader(EP_PACKAGE, src, Path(tree.__file__).parent, EP_OWN)
            sys.meta_path.insert(0, loader)
            pkg = f"{EP_PACKAGE}.kernels.mega_moe_gfx942"
            mega = importlib.import_module(f"{pkg}.mega_moe")
            large = importlib.import_module(f"{pkg}.large_m.host")
            mega._LAYERS[EP_LAYER] = (6,)
            large._LAYERS = (*large._LAYERS, EP_LAYER)
            EP_LOADED.append(mega.MegaMoEGfx942)
        except Exception as e:  # noqa: BLE001 (reported)
            EP_LOADED.append(f"cannot load: {type(e).__name__}: {e}")
    return EP_LOADED[0]


def ep_weights(state, shape, raw):
    """This rank's E / world experts at full I for EP_REF: the TP ranks' MXFP4 slices of them put together (gate rows,
    up rows, Down's K in rank order), in its preshuffle (shuffle_weight_a16w4 / shuffle_scale_a16w4, gate_up off).
    Collective over the shape's group."""
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

    s = SHAPES[shape]
    group, e = state.tp[s.world][0], s.E // s.world
    full = {}
    for name in ("w1", "w1_scale", "w2", "w2_scale"):
        t = raw[name].view(torch.uint8)
        sent = list(t.reshape(s.world, e, *t.shape[1:]).unbind(0))
        got = [torch.empty_like(sent[0]) for _ in range(s.world)]
        dist.all_to_all(got, sent, group=group)
        if name.startswith("w1"):
            half = t.shape[1] // 2
            gate, up = [g[:, :half] for g in got], [g[:, half:] for g in got]
            full[name] = torch.cat(gate + up, 1)
        else:
            full[name] = torch.cat(got, 2)
    fp4, e8m0 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu
    return (
        shuffle_weight_a16w4(full["w1"].view(fp4), 16, False),
        shuffle_scale_a16w4(full["w1_scale"].flatten(0, 1).view(e8m0), e, False),
        shuffle_weight_a16w4(full["w2"].view(fp4), 16, False),
        shuffle_scale_a16w4(full["w2_scale"].flatten(0, 1).view(e8m0), e, False),
    )


def ep_setup(state, shape, raw):
    """EP_REF on this rank: {"main": instance, "large": instance (large_M and small_M)}, or why not (a string).
    Collective over the shape's group (MORI shmem initialized once per process)."""
    Mega = load_8530()
    if isinstance(Mega, str):
        return Mega
    s = SHAPES[shape]
    try:
        import mori.shmem as ms

        if state.mori is None:
            os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", EP_HEAP)
            uid = [ms.shmem_get_unique_id() if state.rank == 0 else None]
            dist.broadcast_object_list(uid, src=0, group=state.tp[s.world][1])
            ms.shmem_init_attr(
                ms.MORI_SHMEM_INIT_WITH_UNIQUEID, state.rank, s.world, uid[0]
            )
            state.mori = ms
        w = Mega.prepare_weights(*ep_weights(state, shape, raw))
        names = ("w1", "w1_scale", "w2", "w2_scale")
        kw = dict(zip(names, w), rank=state.rank, world_size=s.world, quant="a8w4")
        kw.update(model_dim=s.H, inter_dim=s.I * s.world, experts=s.E, topk=s.topk)
        kw.update(max_tok_per_rank=MAX_TOKENS // s.world, swiglu_limit=LIMIT)
        main = Mega(**kw)
        small = {"small_m_mtprs": (EP_SMALL_M,), "small_m_enabled": True}
        large = Mega(**kw, **small, large_m_enabled=True)
    except Exception as e:  # noqa: BLE001 (reported)
        return f"{type(e).__name__}: {e}"
    return {"main": main, "large": large}


class RefComm:
    """a8w4_ptpc's collectives (REF_*_RCCL_MIN_BYTES) on aiter's CustomAllreduce of the TP group, whose 128-byte
    all-reduce aligns the ranks before a timed call. ``path``: the last call's."""

    def __init__(self, group, cpu_group, device, world):
        from aiter.dist.device_communicators import custom_all_reduce as car

        self.group, self.cpu_group, self.world = group, cpu_group, world
        # The pool's store keys use a per-process counter; align it, as the ranks made different pools before.
        seq = torch.tensor([car.IPCBufferPool._pool_seq], dtype=torch.int64)
        dist.all_reduce(seq, op=dist.ReduceOp.MAX, group=cpu_group)
        car.IPCBufferPool._pool_seq = int(seq.item())
        self.ca = car.CustomAllreduce(group=cpu_group, device=device)
        assert not self.ca.disabled, "custom all-reduce disabled"
        self.tiny = torch.ones(64, dtype=torch.bfloat16, device=device)
        self.path, self.device = [[], []], device

    def all_reduce(self, y):
        small = y.numel() * y.element_size() < REF_AR_RCCL_MIN_BYTES[self.world]
        if small and self.ca.should_custom_ar(y):
            self.path[1] = ["custom_all_reduce"]
            return self.ca.custom_all_reduce(y)
        self.path[1] = ["rccl_all_reduce"]
        dist.all_reduce(y, group=self.group)
        return y

    def all_gather(self, x, tw, ids):
        m, world = x.shape[0], self.world
        if x.numel() * x.element_size() < REF_AG_RCCL_MIN_BYTES[world]:
            got = self.ca.custom_all_gatherv([x, ids, tw])
            if got is not None:
                self.path[0] = ["custom_all_gather"]
                return got[0], got[2], got[1]
        xs = x.new_empty((world * m, x.shape[1]))
        dist.all_gather_into_tensor(xs, x, group=self.group)
        got = self.ca.custom_all_gatherv([ids, tw])
        if got is None:
            k = ids.shape[1]
            every = ids.new_empty((world * m, 2 * k))
            packed = torch.cat([ids, tw.view(torch.int32)], dim=1)
            dist.all_gather_into_tensor(every, packed, group=self.group)
            got = every[:, :k].contiguous(), every[:, k:].contiguous().view(tw.dtype)
        self.path[0] = ["rccl_all_gather"]
        return xs, got[1], got[0]

    def reduce_scatter(self, part, out):
        small = part.numel() * part.element_size() < REF_RS_RCCL_MIN_BYTES[self.world]
        if small and self.ca.should_custom_rs(part, 0):
            self.ca.custom_reduce_scatter(part, out, 0)
            self.path[1] = ["custom_reduce_scatter"]
        else:
            dist.reduce_scatter_tensor(out, part, group=self.group)
            self.path[1] = ["rccl_reduce_scatter"]
        return out

    def barrier(self):
        self.ca.custom_all_reduce(self.tiny)

    def close(self):
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.cpu_group)
        self.ca.close()


def host_us(fn, cycles):
    """Median host time to issue one call, with the GPU idle long enough that the queue never pushes back."""
    times = []
    for i in range(5):
        torch.cuda._sleep(int(20_000 * cycles))
        began = time.perf_counter()
        fn(i % GROUPS)
        times.append((time.perf_counter() - began) * 1e6)
        torch.cuda.synchronize()
    return statistics.median(times)


def _cycles_per_us(device):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    torch.cuda._sleep(1000)
    start.record()
    torch.cuda._sleep(1_000_000)
    end.record()
    torch.cuda.synchronize(device)
    return 1_000_000 / (start.elapsed_time(end) * 1e3)


def _job_side_streams(state):
    """The first launches of the process (see the side streams above): the main stream's, then ours' and a8w4_ptpc's
    side streams'; -> each side stream's ms for a 1 ms sleep on it beside one on the main stream (2: behind it).
    """
    from aiter.ops.flydsl.mega_moe_tp_gfx942 import _side_stream

    dev = state.device
    main, cycles = torch.cuda.current_stream(dev), _cycles_per_us(dev)
    sides = {OURS: _side_stream(dev), REF: load_ref()[0]._side_stream(dev)}
    for side in sides.values():
        with torch.cuda.stream(side):
            torch.cuda._sleep(1000)
    beside = {}
    for impl, side in sides.items():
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
        beside[impl] = round(start.elapsed_time(end), 2)
    return beside


def _job_bench_setup(state, shape):
    state.release()
    if not state.member(_base(shape)):
        return None
    ref_op, ref_info = load_ref()
    began, s = time.time(), SHAPES[_base(shape)]
    if shape in W2H_ONLY:  # its shape's weights, the layer w2h_only
        raw, shared = state.weights(_base(shape))
        weights = {**to_megamoe_layout(raw), **shared_kwargs(shared), "w2h_only": True}
        state.layers[shape] = (new_layer(state, _base(shape), weights), raw, shared)
    else:
        state.layers[shape] = state.build(shape)
    _, raw, shared = state.layers[shape]
    w = (raw["w1"], raw["w1_scale"], raw["w2"], raw["w2_scale"])
    bench = {"shape": shape, "comm": RefComm(*state.tp[s.world], state.device, s.world)}
    shared32 = as_blocks32(shared)  # a8w4_ptpc takes 32x32 block scales
    bench["ref"] = ref_op.prepare_moe_a8w4_ptpc_weight(*w, **shared_kwargs(shared32))
    if shape == "pro_dp8":  # EP_REF's comparison, when its tree is given
        unset = f"{EP_ENV} unset"
        bench["ep"] = ep_setup(state, shape, raw) if os.environ.get(EP_ENV) else unset
    bench["flush"] = torch.empty(FLUSH_BYTES // 4, device=state.device)
    state.bench = bench | {"cycles": _cycles_per_us(state.device)}
    took, cycles = round(time.time() - began, 1), round(state.bench["cycles"], 1)
    info = {"took": took, "ref": ref_info, "cycles_per_us": cycles}
    if "ep" in bench:
        ep = bench["ep"]
        info[EP_REF] = sorted(ep) if isinstance(ep, dict) else f"not run: {ep}"
    return info


def _bench_calls(state, case):
    """(the case's GROUPS input groups of the whole batch, this rank's rows of them, {implementation: its call of group
    g}) on this rank (collective; bench_setup has run). W2H_ONLY: its shape's inputs."""
    shape, M = parse_case(case)
    bench, ref_op = state.bench, load_ref()[0]
    assert bench is not None and bench["shape"] == shape, "bench_setup has not run"
    s, dev, layer = SHAPES[_base(shape)], state.device, state.layers[shape][0]
    comm, dp, limit = bench["comm"], s.mode == "ag_rs", LIMIT if s.ds else 0.0
    rows = s.world * M if dp else M
    mine = slice(state.rank * M, (state.rank + 1) * M) if dp else slice(0, M)
    fulls = [state.inputs(_base(shape), rows, g) for g in range(GROUPS)]
    args = [tuple(t[mine] for t in full) for full in fulls]
    parts = [torch.empty((rows, s.H), dtype=torch.bfloat16, device=dev) for _ in fulls]
    outs = [torch.empty((M, s.H), dtype=torch.bfloat16, device=dev) for _ in fulls]

    def ref(g):
        x, tw, ids = comm.all_gather(*args[g]) if dp else fulls[g]
        kw = {"output": parts[g], "swiglu_limit": limit}
        ref_op.flydsl_moe_a8w4_ptpc(x, bench["ref"], tw, ids, **kw)
        if dp:
            return comm.reduce_scatter(parts[g], outs[g])
        return comm.all_reduce(parts[g])

    impls = {OURS: lambda g: layer.forward(*args[g]), REF: ref}
    ep = bench.get("ep")
    if isinstance(ep, dict):  # EP_REF: the routed columns of the same rows

        def cols(t):
            return t[:, : s.topk].contiguous()

        eargs = [(x, cols(tw), cols(ids)) for x, tw, ids in args]
        small = ep["large"].forward_small_m
        impls[f"{EP_REF}:main"] = lambda g: ep["main"].forward(*eargs[g])
        impls[f"{EP_REF}:large"] = lambda g: ep["large"].forward(*eargs[g])
        if M <= EP_SMALL_M:
            impls[f"{EP_REF}:small"] = lambda g: small(*eargs[g], max_tokens=M)
    return fulls, mine, impls


def _job_bench(state, case, warmup, iters):
    shape, M = parse_case(case)
    base = _base(shape)  # W2H_ONLY: its shape's inputs, weights and reference
    if not state.member(base):
        return None
    fulls, mine, impls = _bench_calls(state, case)
    bench, ref_op = state.bench, load_ref()[0]
    s, dev = SHAPES[base], state.device
    layer, raw, shared = state.layers[shape]
    group, cpu = state.tp[s.world]
    comm, dp = bench["comm"], s.mode == "ag_rs"
    last, paths = {n: [None] * GROUPS for n in impls}, {}

    def aligned(impl, g):  # one call after the ranks' alignment, its output kept
        comm.barrier()
        last[impl][g] = impls[impl](g)

    dist.barrier(group=cpu)
    for i in range(warmup):
        for impl in impls:
            aligned(impl, i % GROUPS)
            path = [*comm.path[0], *ref_op.last_path, *comm.path[1]]
            if impl != REF:
                path = layer.last_path if impl == OURS else [impl.split(":")[1]]
            paths.setdefault(impl, ">".join(path))
        torch.cuda.synchronize(dev)
        dist.barrier(group=cpu)
    host = {n: host_us(lambda g, n=n: aligned(n, g), bench["cycles"]) for n in impls}
    idle = torch.tensor([max(IDLE_US, 2 * max(host.values()))], dtype=torch.float64)
    dist.all_reduce(idle, op=dist.ReduceOp.MAX, group=cpu)
    idle_us = float(idle.item())
    torch.cuda.synchronize(dev)
    dist.barrier(group=cpu)
    events = {impl: [] for impl in impls}
    for i in range(iters):
        for impl, fn in impls.items():
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            bench["flush"].zero_()
            torch.cuda._sleep(int(idle_us * bench["cycles"]))
            comm.barrier()
            start.record()
            last[impl][i % GROUPS] = fn(i % GROUPS)
            end.record()
            if impl.startswith(EP_REF):  # a view its next call rewrites
                last[impl][i % GROUPS] = last[impl][i % GROUPS].clone()
            events[impl].append((start, end))
    torch.cuda.synchronize(dev)
    # every timed output: against the FP32 reference; ar: bitwise the same on every rank; ag_rs: a second call's bits
    flags = {impl: [0.0] * 5 for impl in impls}  # failed, not same, diff, ratio, bits
    # Ours' H-split (_mid's rule: its Down a8w4_down_lm, HSPLIT_G128 on) quantizes the intermediate per 1 x 128 group
    # of each rank's slice (M6), the stream tier's H-split so from its f32 values where its Down is labeled _g128
    # (_stream_g128): checked against those references ("bf16g", "f32g") as in the tests, not the per-row one, which
    # models another quantization and eats into the same tolerance; the other paths and implementations keep theirs.
    # paths[OURS]: the warmup's, the same on every rank (the layer picks the H-split by the whole batch's M), so every
    # rank runs the same collective references.
    from aiter.ops.flydsl import mega_moe_tp_gfx942 as L

    g128 = "a8w4_down_lm" in paths[OURS] and L.HSPLIT_G128
    mid = "f32g" if _stream_g128(paths[OURS]) else "bf16g" if g128 else None
    for g, full in enumerate(fulls):
        want = group_reference(state, base, raw, shared, full)[mine]
        ours = want
        if mid:
            ours = _group_reference(state, base, raw, shared, full, mid)[mine]
        routed = None  # EP_REF's: its quantization, no shared expert
        if len(impls) > 2:
            routed = group_reference(state, base, raw, None, full, "g128")[mine]
        for impl, fn in impls.items():
            y = last[impl][g].clone()
            ref = ours if impl == OURS else want
            r = check(y, routed if impl.startswith(EP_REF) else ref)
            same = torch.equal(fn(g), y) if dp else identical(y, group)
            new = (not r["ok"], not same, r["calc_diff"], r["err_ratio"], 0)
            flags[impl] = [max(a, float(b)) for a, b in zip(flags[impl], new)]
    flags[OURS][4] = max(layer.error_flag().abs().max().item(), layer.poll_errors())
    res = {}
    for impl, pairs in events.items():
        us = [a.elapsed_time(b) * 1e3 for a, b in pairs]
        local = torch.tensor(us, dtype=torch.float64, device=dev)
        every = [torch.empty_like(local) for _ in range(s.world)]
        dist.all_gather(every, local, group=group)
        worst = torch.stack(every).max(0).values.tolist()
        worse = torch.tensor(flags[impl], dtype=torch.float64, device=dev)
        dist.all_reduce(worse, op=dist.ReduceOp.MAX, group=group)  # the worst rank's
        bad, differs, diff, ratio, bits = worse.tolist()
        st = res[impl] = {"us": statistics.median(worst), "path": paths[impl]}
        q = statistics.quantiles(worst, n=10, method="inclusive")
        st |= {"p10": q[0], "p90": q[-1], "ok": not bad, "same": not differs}
        st |= {"calc_diff": diff, "err_ratio": ratio, "error_flag": int(bits)}
        st["host_us"] = host[impl]
    flops, nbytes = _bench_cost(state, base, M, fulls)
    return {"flops": flops, "bytes": nbytes, "idle_us": idle_us, "impls": res}


def _bench_cost(state, shape, M, fulls):
    """(flops, bytes) per rank and call of a case on its input groups ``fulls`` (the header's; bench_setup has run)."""
    s, ref = SHAPES[shape], state.bench["ref"]
    rows = s.world * M if s.mode == "ag_rs" else M
    sizes = {n: t.nbytes for n, t in vars(ref).items() if torch.is_tensor(t)}
    shared_bytes = sum(b for n, b in sizes.items() if n.startswith("shared_"))
    per_expert = (sum(sizes.values()) - shared_bytes) / ref.experts
    picked = [full[2][:, : s.topk].unique().numel() for full in fulls]
    io = M * s.H * 4  # x read, y written (BF16)
    nbytes = statistics.mean(n * per_expert + shared_bytes + io for n in picked)
    return 6 * rows * s.H * (s.topk + int(s.ds)) * s.I, nbytes


def _job_bench_graph(state, case, warmup, replays):
    """A CUDA graph case (the header's), ours then a8w4_ptpc, each on its own: ``warmup`` eager calls on every input
    group (ours after prepare()), its GROUPS calls (input group g: call g) captured into one graph and replayed back to
    back, the last replay's outputs checked, the graph freed. -> per-call times, checks and captured paths."""
    from aiter.ops.flydsl import mega_moe_tp_gfx942 as L

    shape, M = parse_case(case)
    base = _base(shape)  # W2H_ONLY: its shape's inputs, weights and reference
    if not state.member(base):
        return None
    fulls, mine, impls = _bench_calls(state, case)
    bench, ref_op = state.bench, load_ref()[0]
    s, dev = SHAPES[base], state.device
    layer, raw, shared = state.layers[shape]
    group, cpu = state.tp[s.world]
    comm, cur = bench["comm"], torch.cuda.current_stream(dev)
    assert s.mode == "ar" and list(impls) == [OURS, REF], "CUDA graph cases: ar shapes, ours and a8w4_ptpc"
    flops, nbytes = _bench_cost(state, base, M, fulls)
    res, wants, side = {}, {}, torch.cuda.Stream(device=dev)

    def settle():
        torch.cuda.synchronize(dev)
        dist.barrier(group=cpu)

    def path(impl):
        return ">".join(layer.last_path if impl == OURS else [*comm.path[0], *ref_op.last_path, *comm.path[1]])

    layer.prepare([-(-M // s.world)])
    for impl, call in impls.items():
        settle()
        for _ in range(warmup):
            for g in range(GROUPS):
                comm.barrier()
                call(g)
            settle()
        graph, ys, seen, why = torch.cuda.CUDAGraph(), [], set(), None
        try:
            side.wait_stream(cur)
            with torch.cuda.stream(side):  # a warm-up on a side stream, as capture wants
                for g in range(GROUPS):
                    call(g)
            cur.wait_stream(side)
            torch.cuda.synchronize(dev)
            with torch.cuda.graph(graph):
                for g in range(GROUPS):
                    ys.append(call(g))
                    seen.add(path(impl))
        except Exception as e:  # noqa: BLE001 (reported)
            why = f"{type(e).__name__}: {e}"[:200]
        torch.cuda.synchronize(dev)
        whys = [None] * s.world
        dist.all_gather_object(whys, why, group=cpu)
        if any(whys):  # no rank replays a graph another rank could not capture
            res[impl] = {"why": "; ".join(f"rank {r}: {w}" for r, w in enumerate(whys) if w)}
            if impl == OURS:
                break
            continue
        settle()
        for _ in range(2):
            comm.barrier()
            graph.replay()
        events = [[torch.cuda.Event(enable_timing=True) for _ in range(2)] for _ in range(replays)]
        settle()
        comm.barrier()
        for _ in range(2):  # untimed: the first replays after the alignment
            graph.replay()
        for start, end in events:  # back to back: no flush, idle gap or alignment between replays
            start.record()
            graph.replay()
            end.record()
        torch.cuda.synchronize(dev)
        # the last replay's outputs: against the FP32 reference (ours': _job_bench's rule), bitwise equal on every rank
        flags, paths = [0.0] * 4, "|".join(sorted(seen))  # failed, not same, diff, ratio
        g128 = impl == OURS and "a8w4_down_lm" in paths and L.HSPLIT_G128
        mid = "f32g" if impl == OURS and _stream_g128(paths) else "bf16g" if g128 else None
        for g, full in enumerate(fulls):
            if g not in wants:
                wants[g] = group_reference(state, base, raw, shared, full)[mine]
            r = check(ys[g], _group_reference(state, base, raw, shared, full, mid)[mine] if mid else wants[g])
            new = (not r["ok"], not identical(ys[g], group), r["calc_diff"], r["err_ratio"])
            flags = [max(a, float(b)) for a, b in zip(flags, new)]
        bits = max(layer.error_flag().abs().max().item(), layer.poll_errors()) if impl == OURS else 0
        local = torch.tensor([a.elapsed_time(b) * 1e3 / GROUPS for a, b in events], dtype=torch.float64, device=dev)
        every = [torch.empty_like(local) for _ in range(s.world)]
        dist.all_gather(every, local, group=group)
        worst = torch.stack(every).max(0).values.tolist()
        worse = torch.tensor([*flags, bits], dtype=torch.float64, device=dev)
        dist.all_reduce(worse, op=dist.ReduceOp.MAX, group=group)  # the worst rank's
        bad, differs, diff, ratio, err = worse.tolist()
        q = statistics.quantiles(worst, n=10, method="inclusive")
        res[impl] = {"us": statistics.median(worst), "p10": q[0], "p90": q[-1], "ok": not bad, "same": not differs}
        res[impl] |= {"calc_diff": diff, "err_ratio": ratio, "error_flag": int(err), "path": paths}
        del ys
        graph.reset()
    return {"flops": flops, "bytes": nbytes, "calls": GROUPS, "replays": replays, "impls": res}


def _job_kernels(state, case, idle_us):
    """--kernels: KERNEL_CALLS calls of ours and a8w4_ptpc each, alternating, with _job_bench's protocol (idle_us: its
    gap) under torch.profiler (device activity). A call's GPU ops: those starting between its idle sleep and the next
    sleep, less the alignment's (first) and the next flush's (last), whose op sequences are recorded first between
    sleeps; an op is its name and its occurrence in the call. -> {impl: {"ops": {(name, occurrence): (median time,
    median start after the call's first op, share of the calls where it runs beside another op)} of the ops in every
    call, "span": median first start to last end, "sum": median sum, "dropped": ops not in every call}, "routing": the
    case's, for kernel_cost}.
    """
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile

    shape = _base(parse_case(case)[0])
    if not state.member(shape):
        return None
    fulls, _, impls = _bench_calls(state, case)
    bench, s, dev = state.bench, SHAPES[shape], state.device
    steps = [bench["comm"].barrier] * 3 + [bench["flush"].zero_] * 3
    torch.cuda.synchronize(dev)
    dist.barrier(group=state.tp[s.world][1])
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for step in steps:
            torch.cuda._sleep(1000)
            step()
        for i in range(KERNEL_CALLS):
            for impl in (OURS, REF):
                bench["flush"].zero_()
                torch.cuda._sleep(int(idle_us * bench["cycles"]))
                bench["comm"].barrier()
                impls[impl](i % GROUPS)
        torch.cuda._sleep(1000)
        torch.cuda.synchronize(dev)
    ops = sorted(
        (e.start_ns() / 1e3, e.end_ns() / 1e3, e.name())
        for e in prof.profiler.kineto_results.events()
        if e.device_type() != DeviceType.CPU
    )
    cuts = [i for i, op in enumerate(ops) if "spin_kernel" in op[2]]
    wins = [ops[a + 1 : b] for a, b in itertools.pairwise(cuts)]
    assert len(wins) == len(steps) + 2 * KERNEL_CALLS, f"{len(wins)} sleep windows"
    align, flush = [op[2] for op in wins[0]], [op[2] for op in wins[3]]
    out = {}
    for k, impl in enumerate((OURS, REF)):
        per, calls = collections.defaultdict(list), wins[len(steps) + k :: 2]
        spans, sums = [], []
        for w in calls:
            w = w[len(align) :] if [op[2] for op in w[: len(align)]] == align else w
            w = w[: -len(flush)] if [op[2] for op in w[-len(flush) :]] == flush else w
            seen = collections.Counter()
            for j, (start, end, name) in enumerate(w):
                beside = any(
                    min(end, b) - max(start, a) > 0.5 for a, b, _ in w[:j] + w[j + 1 :]
                )
                per[name, seen[name]].append((end - start, start - w[0][0], beside))
                seen[name] += 1
            spans.append(max(op[1] for op in w) - w[0][0] if w else 0.0)
            sums.append(sum(op[1] - op[0] for op in w))
        out[impl] = {
            "ops": {
                key: (
                    *(statistics.median(x[i] for x in got) for i in (0, 1)),
                    statistics.mean(x[2] for x in got),
                )
                for key, got in per.items()
                if len(got) == len(calls)
            },
            "span": statistics.median(spans),
            "sum": statistics.median(sums),
            "dropped": sum(len(got) != len(calls) for got in per.values()),
        }
    w, ids = bench["ref"], [full[2][:, : s.topk] for full in fulls]
    size = {n: t.nbytes for n, t in vars(w).items() if torch.is_tensor(t)}
    out["routing"] = {
        "rows": fulls[0][0].shape[0],
        "routes": statistics.mean(int((t >= 0).sum()) for t in ids),
        "picked": statistics.mean(t[t >= 0].unique().numel() for t in ids),
        "w1": sum(size[n] for n in ("w1", "w1_delta", "w1_scale")) / w.experts,
        "w2": sum(size[n] for n in ("w2", "w2_delta", "w2_scale")) / w.experts,
        "sw1": size.get("shared_w1", 0) + size.get("shared_w1_scale", 0),
        "sw2": size.get("shared_w2", 0) + size.get("shared_w2_scale", 0),
        "ip": w.inter_padded,
        "kp": 0 if w.shared_w2 is None else w.shared_w2.shape[1],
    }
    return out


def report(case, r, failures):
    ours, ref = r["impls"][OURS], r["impls"][REF]
    tail = f"unit=us flops={r['flops']} bytes={r['bytes']:.0f}"
    if ours["ok"] and ours["same"] and not ours["error_flag"]:
        print(f"MF_METRIC case={case} value={ours['us']:.2f} {tail}", flush=True)
    else:
        failures.append(case)
        print(f"FAIL case={case} impl={OURS} {ours}", flush=True)
    # ag_rs: the reference's streaming Down adds atomically, its second call may differ
    ok = ref["ok"] and (ref["same"] or SHAPES[_base(parse_case(case)[0])].mode == "ag_rs")
    if not ok:
        failures.append(f"{case}:{REF}")
        print(f"FAIL case={case} impl={REF} {ref}", flush=True)
    ratio = f"ratio={ours['us'] / ref['us']:.3f}" + ("" if ok else " ok=0")
    print(f"MF_REF case={case} impl={REF} value={ref['us']:.2f} {tail} {ratio}")
    eps = {n: st for n, st in r["impls"].items() if n.startswith(EP_REF)}
    if eps:  # its fastest path that passes (atomic adds: a second call may differ)
        good = {n: st for n, st in eps.items() if st["ok"]} or eps
        name = min(good, key=lambda n: good[n]["us"])
        ep = eps[name]
        if not ep["ok"]:
            failures.append(f"{case}:{EP_REF}")
            print(f"FAIL case={case} impl={name} {ep}", flush=True)
        ratio = f"ratio={ours['us'] / ep['us']:.3f}" + ("" if ep["ok"] else " ok=0")
        value = f"value={ep['us']:.2f} {tail} {ratio} path={name.split(':')[1]}"
        print(f"MF_REF case={case} impl={EP_REF} {value}")
    times = " ".join(
        f"{n}={st['us']:.2f}us(p10={st['p10']:.2f},p90={st['p90']:.2f},host={st['host_us']:.0f})"
        for n, st in r["impls"].items()
    )
    print(
        f"INFO case={case} path={ours['path']} {times} calc_diff={ours['calc_diff']:.2e} "
        f"err_ratio={ours['err_ratio']:.2%} idle_us={r['idle_us']:.0f} path_{REF}={ref['path']}",
        flush=True,
    )


def report_graph(case, r, failures):
    """report() of a CUDA graph case (no host time, no idle gap); MF_REF where every rank captured a8w4_ptpc."""
    ours, ref = r["impls"].get(OURS, {}), r["impls"].get(REF, {})
    tail = f"unit=us flops={r['flops']} bytes={r['bytes']:.0f}"
    if "us" in ours and ours["ok"] and ours["same"] and not ours["error_flag"]:
        print(f"MF_METRIC case={case} value={ours['us']:.2f} {tail}", flush=True)
    else:
        failures.append(case)
        print(f"FAIL case={case} impl={OURS} {ours}", flush=True)
    if "us" in ref:
        ok = ref["ok"] and ref["same"]
        if not ok:
            failures.append(f"{case}:{REF}")
            print(f"FAIL case={case} impl={REF} {ref}", flush=True)
        ratio = (f"ratio={ours['us'] / ref['us']:.3f}" if "us" in ours else "") + ("" if ok else " ok=0")
        print(f"MF_REF case={case} impl={REF} value={ref['us']:.2f} {tail} {ratio}")
    times = " ".join(
        f"{n}={st['us']:.2f}us(p10={st['p10']:.2f},p90={st['p90']:.2f})" for n, st in r["impls"].items() if "us" in st
    )
    nan = float("nan")
    print(
        f"INFO case={case} path={ours.get('path', '-')} {times} calc_diff={ours.get('calc_diff', nan):.2e} "
        f"err_ratio={ours.get('err_ratio', nan):.2%} graph={r['calls']}x{r['replays']} "
        f"path_{REF}={ref['path'] if 'us' in ref else 'not captured (' + ref.get('why', '-') + ')'}",
        flush=True,
    )


def kernel_label(name):
    """A GPU kernel's symbol without its namespaces, template arguments and parameters."""
    base = re.sub(r"<.*", "", re.sub(r"\(.*", "", name.removeprefix("void "))).strip()
    return base.rsplit("::", 1)[-1].replace(" ", "_") or "?"


def kernel_cost(names, i, c, impl):
    """(FLOPs, HBM bytes, XGMI bytes, note) of op i of a call's ops ``names`` (labels, in order of start) on one rank,
    by the label's prefix, from the case's routing ``c`` (_job_kernels' "routing" with the shape's fields); impl
    "ours" or a8w4_ptpc (one kernel family and weight layout, kernels.md). Terms: ``rows`` every rank computes (ag_rs:
    all ranks' tokens), R routes (token, routed slot) among them, n experts they pick, S rows with a shared expert,
    ``mine`` the output rows of this rank; weights as stored (an expert's w1 [2I, H] / w2 [H, I]: FP4 codes + deltas +
    f32 channel factors; the shared expert's: FP8 + f32 row scales), activations FP8, x / outputs / routes BF16, mid
    f32 (prefill BF16); each tensor once (re-reads hit L2 / MALL: a lower bound); FLOPs at the real I. HBM bytes of a
    cross-rank op include what its peers read from or write into this GPU. XGMI: the bytes this rank receives (as many
    as it sends). note: "wait" = waits on peers inside (a fused cross-rank sum), "~" = approximate (sorting, atomics,
    staging copies, collectives: their algorithm), "?" = not modelled (0)."""
    a, W, H, I, ip, kp = names[i], c["world"], c["H"], c["I"], c["ip"], c["kp"]
    rows, R, n, cols = c["rows"], c["routes"], c["picked"], c["topk"] + int(c["ds"])
    S, dp, ours = rows if c["ds"] else 0, c["mode"] == "ag_rs", impl == "ours"
    mine = rows // W if dp else rows
    gateup = next((k for k in names if "gateup" in k), "")
    tier = next((t for t in ("prefill", "stream", "decode") if t in gateup), "")
    front = names.index(gateup) if gateup else len(names)  # ops before the Gate/Up
    rccl = any("nccl" in k for k in names[:front])  # a8w4_ptpc gathers x with RCCL
    # ours' decode runs the shared expert as one more route of its Gate/Up and Down
    mixed = ours and tier == "decode" and c["ds"]
    # mid: its rows, bytes per element
    q, qb = R + mixed * S, 2 if tier == "prefill" else 4
    # the ranks' sum by owner tile: the partials of the others' tiles sent to them (AR: the sums sent back)
    sums = (2 - dp) * (W - 1) * rows // W * H * 2
    if "gateup" in a:
        # routed Gate/Up, 2 * routes * 2I * H: weights, x (ours' AR decode: BF16, quantized inside), mid written
        x = rows * 2 * H if ours and tier == "decode" and not dp else rows * (H + 4)
        b = n * c["w1"] + mixed * c["sw1"] + x + q * ip * qb
        return 4 * q * I * H, b, 0, ""
    if a.startswith("a8w4_down") and a.endswith(("_gather", "_wait")):
        # after Down_tp: copy the rows the other ranks summed from this rank's landing (DP: wait for the owners)
        return (
            0,
            0 if a.endswith("_wait") else 2 * (W - 1) * rows // W * H * 2,
            0,
            "wait",
        )
    if a.startswith("a8w4_down"):
        # routed Down, 2 * routes * H * I: weights, mid read (FP8 rows + scales; ours' unpaired decode: f32), output:
        b = (
            n * c["w2"]
            + mixed * c["sw2"]
            + q * (ip + 4 if tier != "decode" or "_pq" in a else ip * 4)
        )
        f = 2 * q * H * I
        if tier == "decode" and ours:
            # its slots' and the ranks' f32 partials summed (exchange), BF16 out
            return f, b + mine * H * 2, (W - 1) * mine * H * 4, "wait"
        if tier == "decode":
            # its slots summed onto the shared expert's output
            return f, b + rows * H * 2 * (1 + c["ds"]), 0, ""
        if a.endswith(("_ar", "_rs")):
            # Down_tp: routes written and summed per token, the ranks' sum by owner tile
            return f, b + (2 * R + S) * H * 2 + rows // W * H * 2 + sums, sums, "wait ~"
        if ours and c["ds"] or tier == "prefill":
            # routes by sorted row, summed by the next op
            return f, b + R * H * 2, 0, ""
        # BF16 atomic adds into the output (counted once)
        return f, b + rows * H * 2, 0, "~"
    if a.startswith("a8w4_route_sum"):
        # each token's routes (and shared row) summed: routes, loc read, out written
        return 0, (R + S) * H * 2 + rows * cols * 4 + rows * H * 2, 0, ""
    if a.startswith(("a8w4_moesum", "a8w4_ar_flag")):
        # moesum: the routes summed, then (lamport / flag) the ranks' sum by owner tile; ar_flag: of out
        b = (
            rows * H * 2
            if a.startswith("a8w4_ar_flag")
            else (R + S) * H * 2 + rows * cols * 4
        )
        return 0, b + sums + mine * H * 2, sums, "wait ~"
    if a.startswith("a8w4_quant_ag"):
        # DP entry: this rank's x and routing read, every rank's FP8 rows + scales + routing written here
        row = H + 4 + 8 * cols
        return 0, mine * (2 * H + 8 * cols) + rows * row, (W - 1) * mine * row, "wait ~"
    if a.startswith("a8w4_stream_prep"):
        # the routes sorted, x quantized (not after quant_ag), Qwen's out zeroed (its Down adds atomically)
        quant = not any(k.startswith("a8w4_quant_ag") for k in names[:front])
        b = rows * cols * 12 + R * 8 + quant * rows * (3 * H + 4)
        return 0, b + (not c["ds"]) * rows * H * 2, 0, "~"
    if a.startswith(("a8w4_row_quant", "row_quant")):
        # rows to FP8 + a scale each: x (before the Gate/Up; "plan": with a8w4_ptpc's dedup plan), else mid
        if i < front:
            return 0, rows * (3 * H + 4), 0, "~" * ("plan" in a)
        return 0, q * (ip * qb + ip + 4), 0, ""
    if a.startswith("a8w4_shared_mid"):
        # SwiGLU of the shared Gate/Up's BF16 rows -> FP8 rows + scales for its Down (+ loc's last column)
        return 0, rows * (4 * ip + 12 + kp + 8), 0, ""
    if a.startswith(("kernel_gemm", "a8w4_shared_down")):
        # the shared expert's GEMMs (aiter's preshuffle FP8 GEMM; a8w4_ptpc's Down kernel), in row chunks
        down = "a8w4_shared_mid" in " ".join(names[:i])
        part = [
            j
            for j, k in enumerate(names)
            if k == a and ("a8w4_shared_mid" in " ".join(names[:j])) == down
        ]
        m = rows / len(part)
        if down:
            return 2 * m * H * I, c["sw2"] + m * (kp + 4 + 2 * H), 0, ""
        return 4 * m * I * H, c["sw1"] + m * (H + 4 + 4 * ip), 0, ""
    if a.startswith("Memcpy"):
        # a8w4_ptpc's inputs staged for a custom collective: the gather's (x unless RCCL took it, the routing),
        # else the sum's partials
        group = [
            j for j, k in enumerate(names) if k == a and (j < front) == (i < front)
        ]
        b = mine * (2 * H * (not rccl) + 8 * cols) if i < front else rows * H * 2
        return 0, 2 * b / len(group), 0, "~"
    if re.search(r"nccl|reduce|gather|scatter", a, re.IGNORECASE):
        # a8w4_ptpc's collectives. Before the Gate/Up the all-gather of x and the routing (RCCL: x; then the custom
        # one: the routing): its own read, every rank's written, its own read by the peers
        if i < front:
            src = mine * (
                2 * H * (not rccl or "nccl" in a) + 8 * cols * ("nccl" not in a)
            )
            return 0, (2 * W) * src, (W - 1) * src, "~"
        b = rows * H * 2
        if dp:
            # reduce-scatter: the partials read (and by the peers), this rank's rows written
            return 0, b + mine * H * 2 + (W - 1) * b // W, (W - 1) * b // W, "~"
        # all-reduce: one-shot reads every peer's partial, two-shot / ring: reduce-scatter + all-gather
        one = "1stage" in a or "lamport" in a.lower() and "twoshot" not in a.lower()
        xg = (W - 1) * b if one else 2 * (W - 1) * b // W
        return 0, 2 * b + xg, xg, "~"
    return 0, 0, 0, "?"


def report_kernels(case, results, r):
    """MF_KERNEL lines (not metrics) and a table of a case's --kernels results: per op (rank 0's order of starts) the
    slowest rank's median time (r0, at: rank 0's time and start after the call's first op), kernel_cost's FLOPs and
    bytes against PEAK_* (pct_*) and REACH_* (reach_*; XGMI per link: its bytes over the world - 1 links), "overlap"
    where rank 0's op runs beside another (a side stream: they share the GPU); e2e: the case's timed median, span /
    sum: a call's first op start to last op end / op times (all: the slowest rank's)."""
    s = SHAPES[_base(parse_case(case)[0])]
    ranks = [x for x in results if x is not None]
    c = {**s._asdict(), **ranks[0]["routing"]}
    table = []
    for impl, label in ((OURS, "ours"), (REF, REF)):
        got = [x[impl] for x in ranks]
        keys = sorted(got[0]["ops"], key=lambda key: got[0]["ops"][key][1])
        keys = [key for key in keys if all(key in g["ops"] for g in got)]
        names = [kernel_label(key[0]) for key in keys]
        us = [max(g["ops"][key][0] for g in got) for key in keys]
        total, odd = sum(us), max(g["dropped"] + len(g["ops"]) for g in got) - len(keys)
        table.append(
            f"INFO kernels case={case} impl={label} e2e={r['impls'][impl]['us']:.1f}us "
            f"span={max(g['span'] for g in got):.1f}us sum={max(g['sum'] for g in got):.1f}us ops={len(keys)} "
            f"(+{odd} not in every call / rank) peaks (%): FP8 {PEAK_TFLOPS} TFLOPS, HBM {PEAK_TBPS} TB/s; "
            f"reach (%r): FP8 {REACH_TFLOPS} TFLOPS, HBM {REACH_TBPS} TB/s, XGMI {REACH_XGMI_GBPS} GB/s per link"
        )
        table.append(
            f"  {'idx':>3} {'kernel':40} {'us':>8} {'r0 us':>8} {'at':>7} {'TFLOPS':>7} {'%FP8':>5} {'%rFP8':>5} "
            f"{'TB/s':>6} {'%HBM':>5} {'%rHBM':>5} {'XGMI MB':>8} {'GB/s/l':>6} {'%rXGMI':>6} {'share':>5}  note"
        )
        for i, (key, name, t) in enumerate(zip(keys, names, us)):
            flops, nbytes, xgmi, note = kernel_cost(names, i, c, label)
            r0, at, beside = got[0]["ops"][key]
            note = " ".join(filter(None, (note, "overlap" * (beside >= 0.5))))
            tf, tb = flops / t / 1e6, nbytes / t / 1e6
            link = xgmi / (c["world"] - 1) / t / 1e3  # GB/s per link
            pf, pb = 100 * tf / PEAK_TFLOPS, 100 * tb / PEAK_TBPS
            rf, rb = 100 * tf / REACH_TFLOPS, 100 * tb / REACH_TBPS
            rx = 100 * link / REACH_XGMI_GBPS
            print(
                f"MF_KERNEL case={case} impl={label} idx={i} kernel={name} us={t:.2f} flops={flops:.0f} "
                f"bytes={nbytes:.0f} tflops={tf:.2f} pct_flops={pf:.2f} reach_flops={rf:.2f} tbps={tb:.3f} "
                f"pct_bw={pb:.2f} reach_bw={rb:.2f} share={100 * t / total:.1f} xgmi={xgmi:.0f} "
                f"xgmi_gbps={link:.2f} reach_xgmi={rx:.2f} note={note.replace(' ', ',') or '-'}"
            )
            table.append(
                f"  {i:>3} {name[:40]:40} {t:8.2f} {r0:8.2f} {at:7.1f} {tf:7.1f} {pf:5.1f} {rf:5.1f} {tb:6.3f} "
                f"{pb:5.1f} {rb:5.1f} {xgmi / 2**20:8.2f} {link:6.1f} {rx:6.1f} {100 * t / total:5.1f}  {note}"
            )
    print("\n".join(table), flush=True)


def bench_main(argv=None):
    parser = argparse.ArgumentParser(description="MegaMoeTPGfx942 benchmark, Region 3")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--iters", type=int, default=ITERS)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument(
        "--kernels", action="store_true", help="per-kernel device times (see above)"
    )
    args = parser.parse_args(argv)
    if not os.environ.get(REF_ENV):
        parser.error(f"{REF_ENV} must name an aiter tree at moe-a8w4-roofline M32")
    began, failures = time.time(), []
    rules = (REF_AR_RCCL_MIN_BYTES, REF_AG_RCCL_MIN_BYTES, REF_RS_RCCL_MIN_BYTES)
    print(
        f"INFO seed={SEED} warmup={args.warmup} iters={args.iters} groups={GROUPS} "
        f"ref_src={os.environ[REF_ENV]} ref_rccl_min_bytes(ar,ag,rs)={rules} "
        f"ref8530_src={os.environ.get(EP_ENV, '')} cases={len(args.cases)}",
        flush=True,
    )
    p = Pool()
    try:
        if p.start() != "gfx942":
            raise SystemExit(f"MegaMoeTPGfx942 runs on gfx942 only (found {p.gfx})")
        beside = p.run("side_streams")
        worst = {n: max(b[n] for b in beside) for n in beside[0]}
        print(
            f"INFO side streams, ms of 1 ms beside 1 ms on the main stream (slowest rank): {worst}",
            flush=True,
        )
        if max(worst.values()) > 1.5:
            raise SystemExit(
                "a side stream runs behind the main stream (see the side streams above)"
            )
        shape = None
        # in CASES order, a setup per run of one shape's cases
        for case in sorted(args.cases, key=CASES.index):
            if SHAPES[_base(parse_case(case)[0])].world > p.world:
                print(f"INFO case={case} skipped ({p.world} GPUs)", flush=True)
                continue
            if parse_case(case)[0] != shape:
                shape = parse_case(case)[0]
                setup = p.run("bench_setup", shape=shape)[0]
                print(f"INFO setup shape={shape} {setup}", flush=True)
            t0 = time.time()
            if graph_case(case):
                r = p.run("bench_graph", case=case, warmup=args.warmup, replays=GRAPH_REPLAYS)[0]
                report_graph(case, r, failures)
            else:
                r = p.run("bench", case=case, warmup=args.warmup, iters=args.iters)[0]
                report(case, r, failures)
                if args.kernels:
                    k = p.run("kernels", case=case, idle_us=r["idle_us"])
                    report_kernels(case, k, r)
            print(f"INFO case={case} took={time.time() - t0:.0f}s", flush=True)
        p.close()
    finally:
        p.kill()
    print(f"INFO done in {time.time() - began:.0f}s failures={failures}", flush=True)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    bench_main()
