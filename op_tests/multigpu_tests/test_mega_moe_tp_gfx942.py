# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Tests and benchmark of ``MegaMoeTPGfx942`` (aiter/ops/flydsl/mega_moe_tp_gfx942.py), gfx942, ``comm_mode="ar"``
and, in the DP section, ``comm_mode="ag_rs"``.

One file, three regions (the DP mode's tests in their own section after region 2, its 15 benchmark cases after the
51 AR cases):

1. basic tests (``pytest <file> -m basic``): one case per path of the layer (tier x fused communication) and shape;
   run first after every change.
2. other coverage (``pytest <file> -m "not basic"``): what the basic tests and the benchmark cannot cover; every
   test says why.
3. benchmark (``python <file> [--cases ...]``, after the last test): the SPEC cases {tp2, tp4, ds_layer_tp4} x M in
   {1, 2, 4, ..., 32768} + {48}; cold-cache protocol, slowest rank; prints ``MF_METRIC`` / ``MF_REF``.

Shapes: tp2 / tp4 are Qwen3.8-Flash-Next (513 MXFP4 experts, the last one its fused shared expert in the last of 11
slots); ds_layer_tp4 is a DeepSeek-V4.1-Flash layer (384 MXFP4 experts, topk 6, and the FP8 shared expert as expert
E in a 7th routing column, SwiGLU limit 10); mtp_layer_tp4 is its MTP layer (128 experts, topk 3 + the shared
expert; other coverage only); ds_dp4 is the ds_layer_tp4 layer in ``comm_mode="ag_rs"`` (DP4 attention + TP4 MoE:
every rank passes its own M_r tokens and gets their output; see the DP section).

Every rank of a TP group gets the same input rows and routing (generated on rank 0 and broadcast; asserted bitwise
identical) and its own weight slice (independent random weights per rank). The reference is independent FP32 torch:
per rank the exact MXFP4 / FP8 dequantization, FP8 per-token activations and FP8 per-(token, slot) intermediate
activations (scale = amax / 240, of the f32 values; the tests' reference of a call that recorded a BF16 intermediate,
``_mid_quant``, quantizes the routed experts' BF16 rounding instead), the shared expert weighted by ATOM's rule,
summed over the ranks of the group.
Acceptance: finite, calc_diff <= 1e-3 and max|y - ref| <= 4.5% max|ref|; the outputs of all ranks are bitwise
identical.

Multi-GPU runs go through a pool of 4 spawned worker processes (rank r on GPU r, world group + TP2 sub-group),
started once per session; a test sends a job (``_job_<name>``) to every rank and checks the returned results.
"""

import argparse
import importlib
import importlib.abc
import importlib.util
import itertools
import json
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
SHAPES = {
    # world, hidden, routed experts, routed topk, real per-rank inter_dim, routing ("qwen": make_inputs, "layer":
    # make_layer_inputs), FP8 shared expert (expert E in a last routing column), swiglu_limit
    "tp2": {
        "world": 2,
        "H": 2560,
        "E": 513,
        "topk": 11,
        "I": 320,
        "routing": "qwen",
        "shared": False,
        "limit": None,
    },  # Qwen3.8-Flash-Next TP2
    "tp4": {
        "world": 4,
        "H": 2560,
        "E": 513,
        "topk": 11,
        "I": 160,
        "routing": "qwen",
        "shared": False,
        "limit": None,
    },  # Qwen3.8-Flash-Next TP4
    "ds_layer_tp4": {
        "world": 4,
        "H": 5120,
        "E": 384,
        "topk": 6,
        "I": 576,
        "routing": "layer",
        "shared": True,
        "limit": 10.0,
    },  # DeepSeek-V4.1-Flash TP4 (E385 / topk 7 with the shared expert)
    "mtp_layer_tp4": {
        "world": 4,
        "H": 5120,
        "E": 128,
        "topk": 3,
        "I": 576,
        "routing": "layer",
        "shared": True,
        "limit": 10.0,
    },  # DeepSeek-V4.1-Flash MTP layer TP4 (other coverage only)
    "ds_dp4": {
        "world": 4,
        "H": 5120,
        "E": 384,
        "topk": 6,
        "I": 576,
        "routing": "layer",
        "shared": True,
        "limit": 10.0,
        "mode": "ag_rs",
    },  # DeepSeek-V4.1-Flash DP4 + TP4: comm_mode ag_rs, M_r tokens per rank (max_local_tokens: M_r)
}
SHAPE_INDEX = {name: i for i, name in enumerate(SHAPES)}
SHARED_ARGS = ("shared_w1", "shared_w1_scale", "shared_w2", "shared_w2_scale")
MAX_TOKENS = 1 << 15
POOL_WORLD = 4

FP8_MAX = 240.0
FP8_OCP_MAX = 448.0
CALC_DIFF_MAX = 1e-3
MAX_ERR_RATIO = 0.045
LAYER_ROUTED_SCALING = 1.5
_E2M1 = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)
CA, RCCL = "custom_all_reduce", "rccl_all_reduce"

START_TIMEOUT, JOB_TIMEOUT, GRACE = 300, 600, 30


def parse_case(name):
    shape, m = name.rsplit("_m", 1)
    if shape not in SHAPES:
        raise ValueError(f"unknown shape in case {name!r}")
    return shape, int(m)


def weight_seed(shape, rank, variant=0):
    return SEED * 1000 + 100 * SHAPE_INDEX[shape] + rank + 50 * variant


def input_seed(shape, M, g):
    return SEED * 1000 + 500 + 37 * SHAPE_INDEX[shape] + 4 * M + g


# Path checks. A forward's path (layer.last_path joined by ">") holds the single-GPU op's kernels (moe_op.last_path:
# with a shared expert also its "shared_*" steps or "*_shared" kernels) and then the communication. The tests pin a
# known first Gate/Up kernel (a8w4_gateup*), whether a shared expert ran, exactly one communication segment -- one
# all-reduce at the end (CA / RCCL), or fused communication kernels and no all-reduce (the word "tp" in their
# "_"-separated names, e.g. a8w4_down_decode_tp, a8w4_route_sum_tp, a8w4_down_tp_gather) --, and against the rules of
# the op and of the layer (_want) the tier family of that Gate/Up kernel and the fused kernels in order. Not pinned:
# the Gate/Up kernel within its tier and the other kernels (the op's dispatch within a tier) and which all-reduce an M
# takes (2.2 tests the all-reduce rule on the communicator itself).
GATEUP_PREFIX, TP_WORD, SHARED_WORD, FUSED_COMM = "a8w4_gateup", "tp", "shared", "fused"
# Every Gate/Up kernel name of moe_op: decode (plan / pre-quantized / deduplicated / mixed with the shared expert),
# streaming (block_m; quant: the intermediate quantized inside) and prefill (block_m x block_n x tile_k).
GATEUP_KERNEL = re.compile(
    r"a8w4_gateup_(decode(_plan)?(_pq|_dd|_mixed)?|(quant_)?stream_bm\d+|prefill_bm\d+_bn\d+_tk\d+)"
)


def gateup_tier(path):
    """The dispatch tier of a path: its first Gate/Up kernel (None without one)."""
    return next((k for k in path.split(">") if k.startswith(GATEUP_PREFIX)), None)


def comm_kind(path):
    """The communication segment of a path: CA / RCCL (one all-reduce, last, and no fused communication kernel),
    FUSED_COMM (fused communication kernels and no all-reduce), None otherwise (none, both, several,
    misplaced)."""
    kernels = path.split(">")
    ars = [k for k in kernels if k in (CA, RCCL)]
    if any(TP_WORD in k.split("_") for k in kernels):
        return None if ars else FUSED_COMM
    return ars[0] if ars == kernels[-1:] else None


def has_shared(path):
    """Whether a shared expert ran: a step or kernel with the word "shared" in its "_"-separated name."""
    return any(SHARED_WORD in k.split("_") for k in path.split(">"))


def _known_path(path):
    """A path of this implementation: a known Gate/Up kernel (tier) and exactly one communication segment."""
    tier = gateup_tier(path)
    return (
        tier is not None
        and GATEUP_KERNEL.fullmatch(tier) is not None
        and comm_kind(path) is not None
    )


def tier_family(path):
    """The tier family of a path's first Gate/Up kernel: "decode", "stream" or "prefill" (moe_op._routed_tier's
    names), None without one."""
    tier = gateup_tier(path)
    if tier is None:
        return None
    if tier.startswith(f"{GATEUP_PREFIX}_decode"):
        return "decode"
    return "stream" if "stream" in tier.split("_") else "prefill"


def tp_kernels(path):
    """The fused communication kernels of a path (the word "tp"), in order."""
    return tuple(k for k in path.split(">") if TP_WORD in k.split("_"))


def _got(path):
    """What a path shows of the rules (_want): (tier family, fused communication kernels)."""
    return tier_family(path), tp_kernels(path)


# The fused kernels whose labels the renaming of the TP kernels changed (each kernel's label is its symbol, named in
# its module by tp_reduce.tp_name): by (kernel, comm_mode), the label the rules (_want) give it; _on_rules takes no
# other label at its position (2.20: the labels before the renaming are off the rules).
TP_LABELS = {
    # tp_reduce without a Down_tp: summing the route rows, or copying the atomic streaming Down's sums
    ("route_sum_tile", "ar"): "a8w4_route_sum_tile_tp",
    ("route_sum_tile", "ag_rs"): "a8w4_route_sum_tile_tp_rs",
    ("sum_tile", "ar"): "a8w4_sum_tile_tp",
    ("sum_tile", "ag_rs"): "a8w4_sum_tile_tp_rs",
    # down_tp's gather after a Down_tp: ar copies the owners' rows, ag_rs only waits until the owners have read this
    # rank's partials, TP2's token chunks add the peer's partials
    ("gather", "ar"): "a8w4_down_tp_gather",
    ("gather", "ag_rs"): "a8w4_down_tp_wait_rs",
    ("pair_sum", "ar"): "a8w4_down_tp_pair_sum",
    # the shared expert's pair decode: the mixed Gate/Up, then the slot-pair Down with the shared expert's wave
    ("pair_decode", "ar"): "a8w4_down_decode_pq_mixed_tp",
    ("pair_decode", "ag_rs"): "a8w4_down_decode_pq_mixed_tp_rs",
}


def _on_rules(got, want):
    """Whether what a path shows of the rules (``_got``) is what they give (``_want``): the tier family and the fused
    kernels in order, label by label."""
    (tier, kernels), (want_tier, wants) = got, want
    return tier == want_tier and tuple(kernels) == tuple(wants)


# =====================================================================================================================
# Weights, inputs and the independent FP32 reference (torch only, no kernel under test)
# =====================================================================================================================
def make_weights(experts, hidden, inter, *, seed, device="cuda"):
    """Random BF16 MoE weights (generated expert by expert), quantized to standard MXFP4.

    Returns ``w1`` float4_e2m1fn_x2 [E, 2I, H/2] (rows [0, I) gate, [I, 2I) up), ``w1_scale`` float8_e8m0fnu
    [E, 2I, H/32], ``w2`` [E, H, I/2], ``w2_scale`` [E, H, I/32]. Standard deviations: w1 1/sqrt(H), w2 1/sqrt(I).
    """
    import aiter

    gen = torch.Generator(device=device).manual_seed(seed)
    mx = aiter.get_torch_quant(aiter.QuantType.per_1x32)
    h, i = hidden, inter
    out = {
        "w1": torch.empty((experts, 2 * i, h // 2), dtype=torch.uint8, device=device),
        "w1_scale": torch.empty(
            (experts, 2 * i, h // 32), dtype=torch.uint8, device=device
        ),
        "w2": torch.empty((experts, h, i // 2), dtype=torch.uint8, device=device),
        "w2_scale": torch.empty(
            (experts, h, i // 32), dtype=torch.uint8, device=device
        ),
    }
    for e in range(experts):
        v1 = torch.randn((2 * i, h), generator=gen, device=device) * h**-0.5
        v2 = torch.randn((h, i), generator=gen, device=device) * i**-0.5
        for name, value in (("w1", v1), ("w2", v2)):
            q, s = mx(value.to(torch.bfloat16), quant_dtype=torch.float4_e2m1fn_x2)
            out[name][e].copy_(q.view(torch.uint8))
            out[f"{name}_scale"][e].copy_(
                s.view(torch.uint8).reshape(out[f"{name}_scale"][e].shape)
            )
    for name in ("w1", "w2"):
        out[name] = out[name].view(torch.float4_e2m1fn_x2)
        out[f"{name}_scale"] = out[f"{name}_scale"].view(torch.float8_e8m0fnu)
    return out


def to_megamoe_layout(w):
    """Standard MXFP4 weights -> the ``MegaMoeTP`` layout: ``shuffle_weight(16, 16)`` and ``e8m0_shuffle`` of the
    [E * rows, groups] scales."""
    from aiter.ops.shuffle import shuffle_weight
    from aiter.utility import fp4_utils

    out = {}
    for name in ("w1", "w2"):
        s = w[f"{name}_scale"]
        out[name] = shuffle_weight(w[name], layout=(16, 16))
        out[f"{name}_scale"] = fp4_utils.e8m0_shuffle(
            s.reshape(s.shape[0] * s.shape[1], s.shape[2])
        )
    return out


def _fp8_rows(v):
    """float32 [N, K] -> E4M3FN [N, K] and float32 [N, 1] scales amax / 448 per row (1 for a zero row), RNE: the
    per-row format of FP4PTPC checkpoints."""
    amax = v.abs().amax(dim=1, keepdim=True)
    scale = amax / torch.full_like(amax, FP8_OCP_MAX)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    return (v / scale).to(torch.float8_e4m3fn), scale


def make_shared_weights(hidden, inter, *, seed, device="cuda"):
    """One rank's slice of a random shared expert: ``(shared_w1, shared_w1_scale, shared_w2, shared_w2_scale)``,
    float8_e4m3fn [2I, H] (rows [0, I) gate, [I, 2I) up) and [H, I] with float32 [N, 1] per-row scales (``_fp8_rows``)
    of BF16 weights with standard deviations 1/sqrt(H) (w1) and 1/sqrt(I) (w2)."""
    gen = torch.Generator(device=device).manual_seed(seed)
    v1 = torch.randn((2 * inter, hidden), generator=gen, device=device) * hidden**-0.5
    v2 = torch.randn((hidden, inter), generator=gen, device=device) * inter**-0.5
    v1, v2 = v1.to(torch.bfloat16).float(), v2.to(torch.bfloat16).float()
    return (*_fp8_rows(v1), *_fp8_rows(v2))


def shared_kwargs(shared):
    """The ``shared_*`` keyword arguments of a shared expert tuple (none for None)."""
    return {} if shared is None else dict(zip(SHARED_ARGS, shared))


def make_inputs(tokens, hidden, experts, topk, *, seed, device="cuda"):
    """Qwen3.8 routing: ``(x, topk_weight, topk_ids)``, x BF16 [M, H] ~ N(0, 1), routing [M, topk].

    The last expert (E-1) is the fused shared expert, always in a token's last slot; the other topk-1 are uniform
    without repetition in [0, E-1), weighted by the softmax of topk-1 random logits, the shared one by sigmoid(randn).
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((tokens, hidden), generator=gen, device=device).to(torch.bfloat16)
    routed = (
        torch.rand((tokens, experts - 1), generator=gen, device=device)
        .topk(topk - 1, dim=-1)
        .indices
    )
    last = torch.full((tokens, 1), experts - 1, dtype=routed.dtype, device=device)
    ids = torch.cat([routed, last], dim=1).to(torch.int32).contiguous()
    logits = torch.randn((tokens, topk - 1), generator=gen, device=device)
    shared_w = torch.sigmoid(torch.randn((tokens, 1), generator=gen, device=device))
    weights = (
        torch.cat([torch.softmax(logits, dim=-1), shared_w], dim=1).float().contiguous()
    )
    return x, weights, ids


def make_layer_inputs(tokens, hidden, experts, topk, *, seed, device="cuda"):
    """DeepSeek-V4.1 routing with a shared expert: ``(x, topk_weight, topk_ids)``, x BF16 [M, H] ~ N(0, 1), routing
    [M, topk + 1] (ids int32, weights float32): topk distinct uniform routed experts in [0, E) weighted by the softmax
    of topk random logits times LAYER_ROUTED_SCALING, then the shared expert E with weight 1 (ATOM's convention).
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((tokens, hidden), generator=gen, device=device).to(torch.bfloat16)
    ids = (
        torch.rand((tokens, experts), generator=gen, device=device)
        .topk(topk, dim=-1)
        .indices
    )
    logits = torch.randn((tokens, topk), generator=gen, device=device)
    routed = torch.softmax(logits, dim=-1) * LAYER_ROUTED_SCALING
    ids = torch.cat([ids, torch.full_like(ids[:, :1], experts)], dim=1)
    weights = torch.cat([routed, torch.ones_like(routed[:, :1])], dim=1)
    return x, weights.float().contiguous(), ids.to(torch.int32).contiguous()


def dequant_mxfp4(q, scale):
    """Standard MXFP4 [..., N, K/2] + E8M0 [..., N, K/32] -> exact float32 [..., N, K]."""
    b = q.view(torch.uint8)
    nib = torch.stack([b & 0xF, b >> 4], dim=-1).flatten(-2).long()
    value = torch.tensor(_E2M1, dtype=torch.float32, device=b.device)[nib]
    factor = torch.exp2(scale.view(torch.uint8).to(torch.float64) - 127).float()
    return (value.unflatten(-1, (-1, 32)) * factor.unsqueeze(-1)).flatten(-2)


def dequant_fp8(w, scale):
    """FP8 [N, K] (E4M3FN or E4M3FNUZ) with float32 per-row scales ([N] / [N, 1]) or E8M0 scales of 32x32 blocks ->
    the exact float32 [N, K]."""
    v = w.float()
    if scale.dtype == torch.float32:
        return v * scale.reshape(-1, 1)
    factor = torch.exp2(scale.view(torch.uint8).double() - 127).float()
    return v * factor.repeat_interleave(32, 0).repeat_interleave(32, 1)


def quant_rows_fp8(t):
    """Quantize each row (last dim) to FP8 E4M3FNUZ and back: scale = amax / 240, q = RNE(x / scale), both IEEE
    f32 divisions (an all-zero row takes scale 1). Divides by a same-shape tensor: ``tensor / python scalar``
    becomes a multiplication by the reciprocal (up to 1 ulp off)."""
    t = t.float()
    amax = t.abs().amax(dim=-1, keepdim=True)
    scale = amax / torch.full_like(amax, FP8_MAX)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    return (t / scale).to(torch.float8_e4m3fnuz).float() * scale


def reference(
    x, w1, w1_scale, w2, w2_scale, topk_weight, topk_ids, *, swiglu_limit=0.0
):
    """Independent FP32 MoE of one rank's routed experts -> float32 [M, H].

    Standard MXFP4 weights (``make_weights``), FP8 per-token input and FP8 per-(token, slot) intermediate,
    SiLU(gate) * up, routing weights applied after Down and summed per token. ``swiglu_limit`` L > 0 is the
    DeepSeek-V4.1 SwiGLU clamp on the f32 gate / up: gate = min(gate, L), up = clamp(up, -L, L). An id of -1 masks
    its route.
    """
    M, H = x.shape
    E, n1 = w1.shape[0], w1.shape[1]
    I, topk = n1 // 2, topk_ids.shape[1]  # noqa: E741,RUF100
    xa = quant_rows_fp8(x)
    flat = topk_ids.reshape(-1).long()
    # Masked routes sort last, as expert E, which the groups leave out.
    flat = torch.where(flat < 0, E, flat)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=E + 1).tolist()[:E]
    tokens, slots = order // topk, order % topk
    groups, start = [], 0
    for e, n in enumerate(counts):
        if n:
            groups.append((e, tokens[start : start + n], slots[start : start + n]))
        start += n
    mid = torch.zeros((M, topk, I), dtype=torch.float32, device=x.device)
    for e, t, s in groups:
        h = xa[t] @ dequant_mxfp4(w1[e], w1_scale[e]).T
        gate, up = h[:, :I], h[:, I:]
        if swiglu_limit > 0:
            gate = gate.clamp(max=swiglu_limit)
            up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
        mid[t, s] = torch.nn.functional.silu(gate) * up
    mid = quant_rows_fp8(mid)
    out = torch.zeros((M, H), dtype=torch.float32, device=x.device)
    for e, t, s in groups:
        y = mid[t, s] @ dequant_mxfp4(w2[e], w2_scale[e]).T
        out.index_add_(0, t, y * topk_weight[t, s].float().unsqueeze(-1))
    return out


def reference_shared(x, w1, w1_scale, w2, w2_scale, *, swiglu_limit=0.0):
    """Independent FP32 shared expert of one rank's slice -> float32 [M, H] before its routing weight: the input
    quantized per row to FP8 (``quant_rows_fp8``), the exactly dequantized FP8 weights, the SwiGLU limit as in
    ``reference``, SiLU(gate) * up quantized per row, Down."""
    inter = w1.shape[0] // 2
    h = quant_rows_fp8(x) @ dequant_fp8(w1, w1_scale).T
    gate, up = h[:, :inter], h[:, inter:]
    if swiglu_limit > 0:
        gate = gate.clamp(max=swiglu_limit)
        up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
    mid = quant_rows_fp8(torch.nn.functional.silu(gate) * up)
    return mid @ dequant_fp8(w2, w2_scale).T


def shared_route_weight(topk_weight, topk_ids, experts):
    """The shared expert's weight per token (ATOM's rule): the last column's weight where the first id is >= 0 and the
    last id is the shared expert's (E), else 0."""
    live = (topk_ids[:, 0] >= 0) & (topk_ids[:, -1] == experts)
    return torch.where(live, topk_weight[:, -1].float(), 0.0)


def reference_rank(shape, raw, shared, x, topk_weight, topk_ids):
    """This rank's FP32 share of the layer's output (summed over the group by the caller): ``reference`` of its routed
    experts on the first topk routing columns, plus ``reference_shared`` of its shared expert slice times
    ``shared_route_weight``."""
    s = SHAPES[shape]
    k, limit = s["topk"], s["limit"] or 0.0
    out = reference(
        x,
        raw["w1"],
        raw["w1_scale"],
        raw["w2"],
        raw["w2_scale"],
        topk_weight[:, :k],
        topk_ids[:, :k],
        swiglu_limit=limit,
    )
    if shared is not None:
        weight = shared_route_weight(topk_weight, topk_ids, s["E"])
        out += reference_shared(x, *shared, swiglu_limit=limit) * weight.unsqueeze(-1)
    return out


def calc_diff(x, y):
    """1 - 2 sum(xy) / sum(x^2 + y^2) in float64; 0 when both are all zero."""
    x, y = x.double(), y.double()
    denominator = (x * x + y * y).sum()
    if denominator == 0:
        return 0.0
    return (1 - 2 * (x * y).sum() / denominator).item()


def check(out, ref):
    """Acceptance: finite, calc_diff <= 1e-3 and max|out - ref| <= 4.5% max|ref|."""
    o, r = out.float(), ref.float()
    if not bool(torch.isfinite(o).all()):
        return {
            "ok": False,
            "reason": "output contains NaN/Inf",
            "calc_diff": float("inf"),
            "err_ratio": float("inf"),
        }
    from aiter.test_common import checkAllclose

    diff = calc_diff(o, r)
    err = (o - r).abs().max().item() if o.numel() else 0.0
    top = r.abs().max().item() if r.numel() else 0.0
    ratio = err / top if top else (0.0 if err == 0 else float("inf"))
    # |out - ref| <= 4.5% max|ref| per element, i.e. the err_ratio bound, through Aiter's checker (mismatch fraction)
    mismatch = (
        checkAllclose(o / top, r / top, rtol=0.0, atol=MAX_ERR_RATIO, printLog=False)
        if top
        else 0.0
    )
    return {
        "ok": diff <= CALC_DIFF_MAX and ratio <= MAX_ERR_RATIO and mismatch == 0,
        "calc_diff": diff,
        "max_err": err,
        "max_ref": top,
        "err_ratio": ratio,
    }


def config_args(shape, rank, **kw):
    """The ``MegaMoeTPConfig`` fields of a shape (``kw`` overrides them)."""
    s = SHAPES[shape]
    args = {
        "rank": rank,
        "world_size": s["world"],
        "model_dim": s["H"],
        "inter_dim": s["I"],
        "experts": s["E"],
        "topk": s["topk"],
        "max_local_tokens": MAX_TOKENS // s["world"],
        "comm_mode": s.get("mode", "ar"),
        "swiglu_limit": s["limit"],
    }
    args.update(kw)
    return args


def make_config(shape, rank, **kw):
    from aiter.ops.flydsl.mega_moe_tp_gfx942 import MegaMoeTPConfig

    return MegaMoeTPConfig(**config_args(shape, rank, **kw))


# =====================================================================================================================
# Worker pool: POOL_WORLD processes, rank r on GPU r, kept for the session
# =====================================================================================================================
def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class _Pool:
    """``run(job, **kw)`` runs ``_job_<job>(state, **kw)`` on every rank and returns the per-rank results. A failed
    job (exception, dead or silent rank) kills the pool and raises with every rank's traceback; the next ``run``
    starts a new pool."""

    def __init__(self, world=POOL_WORLD):
        self.world, self.procs, self.gfx, self.seq = world, [], None, 0

    def start(self):
        if self.procs:
            return self.gfx
        ctx = multiprocessing.get_context("spawn")
        self.tasks = [ctx.Queue() for _ in range(self.world)]
        self.results = ctx.Queue()
        port = _free_port()
        self.procs = [
            ctx.Process(
                target=_worker_main,
                name=f"mega_moe_tp_gfx942_rank{r}",
                args=(r, self.world, port, self.tasks[r], self.results, os.getpid()),
            )
            for r in range(self.world)
        ]
        for p in self.procs:
            p.start()
        self.gfx = self._collect("ready", START_TIMEOUT)[0]
        return self.gfx

    def run(self, job, timeout=JOB_TIMEOUT, **kw):
        self.start()
        self.seq += 1
        for q in self.tasks:
            q.put((self.seq, job, kw))
        return self._collect(self.seq, timeout)

    def _collect(self, seq, timeout):
        got, errors = {}, {}
        deadline = time.monotonic() + timeout
        while len(got) + len(errors) < self.world and time.monotonic() < deadline:
            try:
                s, rank, status, payload = self.results.get(timeout=1.0)
            except queue.Empty:
                if any(not p.is_alive() for p in self.procs):
                    deadline = min(deadline, time.monotonic() + GRACE)
                continue
            if s != seq:
                continue
            (got if status == "ok" else errors)[rank] = payload
            if errors:  # the others may wait on the failed rank in a collective
                deadline = min(deadline, time.monotonic() + GRACE)
        if errors or len(got) < self.world:
            dead = [r for r, p in enumerate(self.procs) if not p.is_alive()]
            silent = sorted(set(range(self.world)) - set(got) - set(errors))
            self.kill()
            lines = [
                f"pool job {seq!r} failed: dead ranks {dead}, no answer from {silent}"
            ]
            lines += [f"--- rank {r} ---\n{tb}" for r, tb in sorted(errors.items())]
            raise RuntimeError("\n".join(lines))
        return [got[r] for r in range(self.world)]

    def kill(self):
        for p in self.procs:
            if p.is_alive():
                p.kill()
        for p in self.procs:
            p.join(10)
        self.procs = []

    def close(self):
        if not self.procs:
            return
        for q in self.tasks:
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
        device = torch.device("cuda", rank)
        # No device_id: with an eagerly initialized default group, torch makes the non-members of every new
        # sub-group (gloo ones too) enter an NCCL split that the members of a gloo group never join (hang).
        dist.init_process_group("nccl", rank=rank, world_size=world)
        state = _Rank(rank, world, device)
    except BaseException:  # noqa: BLE001 (reported to the parent)
        results.put(("ready", rank, "error", traceback.format_exc()))
        return
    results.put(("ready", rank, "ok", state.gfx))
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
            results.put((seq, rank, "ok", globals()[f"_job_{job}"](state, **kw)))
        except BaseException:  # noqa: BLE001 (reported to the parent)
            results.put((seq, rank, "error", traceback.format_exc()))
    state.close()
    dist.destroy_process_group()


class _Rank:
    """Per-process state: TP groups, one layer (with its reference weights) per shape, benchmark state."""

    def __init__(self, rank, world, device):
        import aiter  # noqa: F401
        from aiter.jit.utils.chip_info import get_gfx_runtime

        self.rank, self.world, self.device = rank, world, device
        self.gfx = get_gfx_runtime()
        # size -> (RCCL group, gloo group) of ranks [0, size); created by every rank in the same order (collective)
        self.tp = {}
        for size in sorted({2, world}):
            ranks = list(range(size))
            self.tp[size] = (
                None if size == world else dist.new_group(ranks),
                dist.new_group(ranks, backend="gloo"),
            )
        self.layers = {}
        self.bench = None

    def member(self, shape):
        return self.rank < SHAPES[shape]["world"]

    def weights(self, shape, variant=0):
        """This rank's slice of the shape's weights: (routed standard MXFP4 dict, shared expert tuple or None)."""
        s = SHAPES[shape]
        seed = weight_seed(shape, self.rank, variant)
        raw = make_weights(s["E"], s["H"], s["I"], seed=seed, device=self.device)
        shared = None
        if s["shared"]:
            shared = make_shared_weights(
                s["H"], s["I"], seed=seed + 7, device=self.device
            )
        return raw, shared

    def build(self, shape, variant=0):
        """(layer, routed weights, shared weights or None) of this rank (collective over the shape's group)."""
        from aiter.ops.flydsl.mega_moe_tp_gfx942 import MegaMoeTPGfx942

        raw, shared = self.weights(shape, variant)
        group, cpu = self.tp[SHAPES[shape]["world"]]
        layer = MegaMoeTPGfx942(
            make_config(shape, self.rank),
            **to_megamoe_layout(raw),
            **shared_kwargs(shared),
            group=group,
            device=self.device,
            cpu_group=cpu,
        )
        return layer, raw, shared

    def get(self, shape):
        assert self.member(shape), f"rank {self.rank} is not in {shape}"
        if shape not in self.layers:
            self.layers[shape] = self.build(shape)
        return self.layers[shape]

    def inputs(self, shape, M, g, share=True):
        """Input group g of case (shape, M). ``share``: every rank of the group takes rank 0's copy (collective):
        ranks may break topk ties of the random routing differently, and the layer replicates the input.
        """
        s = SHAPES[shape]
        make = make_layer_inputs if s["routing"] == "layer" else make_inputs
        x, tw, ids = make(
            M,
            s["H"],
            s["E"],
            s["topk"],
            seed=input_seed(shape, M, g),
            device=self.device,
        )
        if share:
            for t in (x, tw, ids):
                dist.broadcast(t, src=0, group=self.tp[s["world"]][0])
        return x, tw, ids

    def release(self):
        """Collective over each group this rank uses: free the benchmark state and every layer."""
        if self.bench is not None:
            bench, self.bench = self.bench, None
            if bench["m7"] is not None:
                bench["m7"].close()
            bench["ar"].close()
        for shape in sorted(self.layers):
            self.layers.pop(shape)[0].close()
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()

    def close(self):
        self.release()


def _identical(t, group):
    """Whether t is bitwise the same on every rank of the group (collective)."""
    t0 = t.contiguous().clone()
    dist.broadcast(t0, src=0, group=group)
    same = torch.tensor([int(torch.equal(t0, t))], dtype=torch.int32, device=t.device)
    dist.all_reduce(same, op=dist.ReduceOp.MIN, group=group)
    return bool(same.item())


def _group_reference(state, shape, raw, shared, inputs):
    """The FP32 reference of the layer: ``reference_rank`` summed over the shape's group (collective)."""
    ref = reference_rank(shape, raw, shared, *inputs)
    dist.all_reduce(ref, group=state.tp[SHAPES[shape]["world"]][0])
    return ref


def _reference_mid(
    x,
    w1,
    w1_scale,
    w2,
    w2_scale,
    topk_weight,
    topk_ids,
    *,
    swiglu_limit=0.0,
    mid_quant,
):
    """``reference`` (a copy: the benchmark's takes no mode) with the intermediate -- each route's f32 SiLU(gate) * up
    -- quantized to FP8 per (token, slot) row from the values ``mid_quant`` names, as moe-a8w4-roofline M32's
    ``reference(mid_quant=)``:
      "row": the f32 values, ``quant_rows_fp8(mid)``, as the op quantizes its f32 intermediate: ``reference``'s bits
        (test_reference_mid_quant_precision checks the copy);
      "bf16": the values rounded to BF16 (round to nearest even), ``quant_rows_fp8(mid.to(torch.bfloat16).float())``,
        as a call whose Gate/Up writes the intermediate in BF16 for the row quantization or the Down to quantize per
        row (the same algorithm on BF16 inputs; the op's ``last_mid_quant`` "bf16");
      "none": not quantized, Down on the f32 values: the unquantized truth that test_reference_mid_quant_precision
        measures the other two against; it models no call.
    """
    if mid_quant not in ("row", "bf16", "none"):
        raise ValueError(f"mid_quant is 'row', 'bf16' or 'none', not {mid_quant!r}")
    M, H = x.shape
    E, n1 = w1.shape[0], w1.shape[1]
    I, topk = n1 // 2, topk_ids.shape[1]  # noqa: E741,RUF100
    xa = quant_rows_fp8(x)
    flat = topk_ids.reshape(-1).long()
    # Masked routes sort last, as expert E, which the groups leave out.
    flat = torch.where(flat < 0, E, flat)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=E + 1).tolist()[:E]
    tokens, slots = order // topk, order % topk
    groups, start = [], 0
    for e, n in enumerate(counts):
        if n:
            groups.append((e, tokens[start : start + n], slots[start : start + n]))
        start += n
    mid = torch.zeros((M, topk, I), dtype=torch.float32, device=x.device)
    for e, t, s in groups:
        h = xa[t] @ dequant_mxfp4(w1[e], w1_scale[e]).T
        gate, up = h[:, :I], h[:, I:]
        if swiglu_limit > 0:
            gate = gate.clamp(max=swiglu_limit)
            up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
        mid[t, s] = torch.nn.functional.silu(gate) * up
    if mid_quant == "row":
        mid = quant_rows_fp8(mid)
    elif mid_quant == "bf16":
        mid = quant_rows_fp8(mid.to(torch.bfloat16).float())
    out = torch.zeros((M, H), dtype=torch.float32, device=x.device)
    for e, t, s in groups:
        y = mid[t, s] @ dequant_mxfp4(w2[e], w2_scale[e]).T
        out.index_add_(0, t, y * topk_weight[t, s].float().unsqueeze(-1))
    return out


def _reference_rank_mid(shape, raw, shared, x, topk_weight, topk_ids, *, mid_quant):
    """``reference_rank`` (a copy) with its routed experts' intermediate quantized as ``mid_quant`` names
    (``_reference_mid``); a shared expert's slice per row as there (``reference_shared``: the op's ``last_mid_quant``
    names the routed experts' intermediate only). "row" gives reference_rank's bits (test_reference_mid_quant_precision
    checks the copy)."""
    s = SHAPES[shape]
    k, limit = s["topk"], s["limit"] or 0.0
    out = _reference_mid(
        x,
        raw["w1"],
        raw["w1_scale"],
        raw["w2"],
        raw["w2_scale"],
        topk_weight[:, :k],
        topk_ids[:, :k],
        swiglu_limit=limit,
        mid_quant=mid_quant,
    )
    if shared is not None:
        weight = shared_route_weight(topk_weight, topk_ids, s["E"])
        out += reference_shared(x, *shared, swiglu_limit=limit) * weight.unsqueeze(-1)
    return out


def _mid_quant():
    """The intermediate quantization the op's last call recorded, the mode of the reference that grades it
    (``mid_quant`` of _verify, _verify_case, _dp_verify, _group_reference_mq): the op module's ``last_mid_quant``
    (_a8w4_op(); "bf16": its Gate/Up wrote the routed experts' intermediate in BF16 to be quantized per row, "row":
    the f32 one quantized per row, as moe-a8w4-roofline M32 records it), "row" where the op records none (every call
    quantizes the f32 intermediate). Never derived from the shapes. The record is the module's, overwritten by any
    later call of the op (another layer's, a warmup's): read right after the graded call, for a CUDA graph's replays
    after its capture."""
    return getattr(_a8w4_op(), "last_mid_quant", "row")


def _group_reference_mq(state, shape, raw, shared, inputs, mid_quant):
    """The FP32 reference of the layer for a call that recorded the intermediate quantization ``mid_quant``
    (_mid_quant): "row" is ``_group_reference`` itself (the same function, arguments and collective, so a grading of
    such a call is bitwise as before the op recorded a mode); another mode ``_reference_rank_mid`` of it -- the routed
    experts' intermediate in that mode, a shared expert's still per row (DeepSeek-V4.1: routed "bf16", shared per
    row) -- summed over the shape's group the same way (collective: one all_reduce either way).
    """
    if mid_quant == "row":
        return _group_reference(state, shape, raw, shared, inputs)
    ref = _reference_rank_mid(shape, raw, shared, *inputs, mid_quant=mid_quant)
    dist.all_reduce(ref, group=state.tp[SHAPES[shape]["world"]][0])
    return ref


def _verify(state, shape, raw, shared, inputs, y, *, mid_quant):
    """Check this rank's output y against the FP32 reference summed over the group, of the intermediate quantization
    its call recorded (``mid_quant``, _mid_quant right after the call; _group_reference_mq); bitwise identity of y and
    of the inputs over the group (collective)."""
    group = state.tp[SHAPES[shape]["world"]][0]
    res = check(y, _group_reference_mq(state, shape, raw, shared, inputs, mid_quant))
    res["mid_quant"] = mid_quant
    res["identical"] = _identical(y, group)
    res["inputs_identical"] = all(_identical(t, group) for t in inputs)
    return res


# Cases (shape, M) of either comm_mode, the shape's (SHAPES' "mode", else "ar"); of an ag_rs shape M is M_r, the rows
# of every rank, and the layer runs on the whole batch of world * M_r rows (the DP section).
COMM_MODES = ("ar", "ag_rs")


def _comm_mode(shape):
    """The comm_mode of a shape's layer."""
    return SHAPES[shape].get("mode", "ar")


def _local_rows(state, shape, full):
    """The layer's arguments of a batch in the shape's comm_mode: the batch (ar), this rank's rows of it
    [rank * M_r, (rank + 1) * M_r) (ag_rs; contiguous views)."""
    if _comm_mode(shape) == "ar":
        return full
    m = full[0].shape[0] // SHAPES[shape]["world"]
    return tuple(t[state.rank * m : (state.rank + 1) * m] for t in full)


def _batch(state, shape, M, g):
    """Input group g of case (shape, M): (the layer's arguments, _local_rows; the batch, M rows or ag_rs
    world * M_r, generated on rank 0 and broadcast)."""
    rows = M if _comm_mode(shape) == "ar" else SHAPES[shape]["world"] * M
    full = state.inputs(shape, rows, g)
    return _local_rows(state, shape, full), full


def _verify_case(state, shape, raw, shared, full, y, *, mid_quant):
    """This rank's output y of a case on the batch ``full`` checked in its comm_mode (_verify, _dp_verify), against the
    reference of the intermediate quantization its call recorded (``mid_quant``)."""
    if _comm_mode(shape) == "ar":
        return _verify(state, shape, raw, shared, full, y, mid_quant=mid_quant)
    return _dp_verify(state, raw, shared, full, y, shape, mid_quant=mid_quant)


def _want_case(layer, shape, M):
    """_want of case (shape, M) in its comm_mode (ag_rs: of world * M_r rows)."""
    if _comm_mode(shape) == "ar":
        return _want(layer, M)
    return _want(layer, SHAPES[shape]["world"] * M, dp=True)


def _known_case_path(path, shape):
    """_known_path, in the ag_rs mode _dp_known_path (with the shape's shared expert or without), of a path."""
    if _comm_mode(shape) == "ar":
        return _known_path(path)
    return _dp_known_path(path, SHAPES[shape]["shared"])


def _assert_cases(rows, shape):
    """Rows of cases of one shape (with path, want, got): verified in its comm_mode (_assert_verified,
    _assert_dp_verified) and on the rules' paths (_assert_paths, _assert_dp_paths) with its shared expert or
    without."""
    if _comm_mode(shape) == "ar":
        _assert_verified(rows)
        _assert_paths(rows, SHAPES[shape]["shared"])
    else:
        _assert_dp_verified(rows)
        _assert_dp_paths(rows, SHAPES[shape]["shared"])


# The layer module's tuning, read and changed by the tests through _get_tune / _set_tune only, by the field names of
# its per-shape LayerTune (mod.TUNE[(world size, hidden size)]): "decode_max_m", "stream_pipe", "stream_slim",
# "mid_bf16", "ar_<field>" / "dp_<field>" for its ar / dp parts (ArTune / DpTune); module-wide "shared_gemm"
# (SHARED_GEMM, by the GEMM's (N, K)) and "unpad" (UNPAD_I). The layer reads TUNE anew at every use, so replacing it
# takes effect at the next call.
TUNE_MODULE = {"shared_gemm": "SHARED_GEMM", "unpad": "UNPAD_I"}


def _tune_fields(t):
    """The per-shape fields of the LayerTune ``t`` by _get_tune's names."""
    import dataclasses

    top = ("decode_max_m", "stream_pipe", "stream_slim", "mid_bf16")
    got = {f: getattr(t, f) for f in top}
    for part in ("ar", "dp"):
        sub = getattr(t, part)
        got.update(
            {f"{part}_{f.name}": getattr(sub, f.name) for f in dataclasses.fields(sub)}
        )
    return got


def _get_tune(mod, key):
    """Every field (_tune_fields' names, TUNE_MODULE's) of shape ``key`` = (world size, hidden size) in the module (a
    shape without an entry: LayerTune()'s)."""
    t = mod.TUNE.get(key) or mod.LayerTune()
    return dict(
        _tune_fields(t), **{f: getattr(mod, name) for f, name in TUNE_MODULE.items()}
    )


def _put_tune(mod, key, fields):
    """Shape ``key``'s ``fields`` (_tune_fields' names) set to their values: a new LayerTune in a new TUNE."""
    import dataclasses

    t = mod.TUNE.get(key) or mod.LayerTune()
    top = {f: v for f, v in fields.items() if not f.startswith(("ar_", "dp_"))}
    parts = {
        part: dataclasses.replace(
            getattr(t, part),
            **{f[3:]: v for f, v in fields.items() if f.startswith(part + "_")},
        )
        for part in ("ar", "dp")
    }
    mod.TUNE = {**mod.TUNE, key: dataclasses.replace(t, **top, **parts)}


def _set_tune(mod, key, **fields):
    """A context in which the layer module ``mod``'s tuning fields (_get_tune's names) of shape ``key`` (None: of every
    shape with an entry in TUNE) take the given values -- a callable: of the field's value --, restored on exit (the
    module's TUNE and TUNE_MODULE objects themselves, never changed in place)."""
    import contextlib

    module = {f: v for f, v in fields.items() if f in TUNE_MODULE}
    shaped = {f: v for f, v in fields.items() if f not in TUNE_MODULE}
    unknown = set(shaped) - set(_tune_fields(mod.LayerTune()))
    assert not unknown, f"no such tuning fields: {sorted(unknown)}"

    def value(v, old):
        return v(old) if callable(v) else v

    @contextlib.contextmanager
    def ctx():
        saved = {n: getattr(mod, n) for n in ["TUNE", *TUNE_MODULE.values()]}
        try:
            for k in sorted(mod.TUNE) if key is None else [key]:
                old = _get_tune(mod, k)
                _put_tune(mod, k, {f: value(v, old[f]) for f, v in shaped.items()})
            for f, v in module.items():
                setattr(mod, TUNE_MODULE[f], value(v, getattr(mod, TUNE_MODULE[f])))
            yield
        finally:
            for n, v in saved.items():
                setattr(mod, n, v)

    return ctx()


def _strip_fields(entry, names):
    """A tuning entry without the DownTP fields ``names``: a dict of fields, a DownSpec / ChunkSpec (its ``fields``),
    or pairs (largest batch, entry) of either."""
    import dataclasses

    if entry is None:
        return None
    if isinstance(entry, dict):
        return {k: v for k, v in entry.items() if k not in names}
    if isinstance(entry, tuple) and entry and isinstance(entry[0], tuple):
        return tuple((up_to, _strip_fields(e, names)) for up_to, e in entry)
    assert dataclasses.is_dataclass(entry), f"not a tuning entry: {entry!r}"
    return dataclasses.replace(entry, fields=_strip_fields(entry.fields, names))


def _chunk_count(layer, M):
    """The token chunks of the ar prefill Down_tp of an M-row batch (one one-shot Down each), at least 1: the starts of
    ``layer._chunks(M)``, the ones its hooks pass as ``moe_op._TPHooks.prefill_chunks``.
    """
    starts, _ = layer._chunks(M)
    return max(1, len(starts))


def _timeouts(rows):
    """Rows whose job read nonzero sticky watchdog bits (``err``: after its calls, before its checks; or ``bits``)."""
    return [r for r in rows if r.get("err") or r.get("bits")]


def _assert_no_timeouts(rows):
    """No wait of a fused kernel gave up in the calls of ``rows``. Checked first: after a timeout the outputs are invalid
    by design (tp_reduce rule 5), so a wrong or unrepeatable output there is reported as the timeout it is (e.g. two
    multi-GPU jobs on the same GPUs, each spinning on CUs the other's peers need), not as a precision or repeatability
    failure; the tests that time out on purpose (2.13) read their bits themselves."""
    bad = _timeouts(rows)
    assert not bad, "peer wait timed out, outputs invalid:\n" + "\n".join(
        f"rank {r.get('rank')} M={r.get('M')}: err={r.get('err') or r.get('bits'):#x} path {r.get('path')}"
        for r in bad
    )


def _a8w4_op():
    """The A8W4 op module the layer itself calls: the layer module's ``moe_op``
    (aiter/ops/flydsl/kernels/mega_moe_tp_gfx942/a8w4/moe_op.py). The tests read the op's rules and constants and set
    its globals (DEBUG_CHECKS, _option_probes' launchers) on this very module object, never on another import of its
    file."""
    from aiter.ops.flydsl import mega_moe_tp_gfx942 as tp

    return tp.moe_op


def _want_op(layer, M, dp=False):
    """What the rules of the op (moe_op) and of the layer give an M-row batch of ``layer`` (dp: the ag_rs mode,
    M = world * M_r) from its first Gate/Up kernel on: (the tier family of that kernel, the fused communication
    kernels after it in order), from the modules' constants and dispatch functions (TUNE's decode_max_m,
    DECODE_TP_MAX_M, FUSED_MIN_*, STREAM_ROUTES_MIN_I, the workspace's mid_m, TUNE's ar.prefill / ar.stream /
    ar.chunks, the op's tier rules) and the labels of TP_LABELS. Building the hooks launches nothing; the first batch
    past an ar.chunks limit acquires the SDMA queue (collective: every rank of the group evaluates it at the same
    point).
    """
    from aiter.ops.flydsl import mega_moe_tp_gfx942 as tp

    op = _a8w4_op()
    w, topk = layer._weights, layer.cfg.topk
    H, I, E = w.hidden, w.inter_padded, w.experts
    dmax = layer._decode_tier_max_m()
    # in the ag_rs mode the home rows (a 16-byte aligned tensor, the layer's)
    rs, home = ("_rs", torch.empty(8, device=layer.device)) if dp else ("", None)
    cm = "ag_rs" if dp else "ar"
    mode = None
    if layer._shared:
        # the op's shared modes (moe_op._moe_shared, _shared_mode): the mixed decode, the mixed Gate/Up with the
        # slot-pair Down (pair), else folded on _fold_tier's tier
        mode = _shared_mode(layer, M)
        tier = "decode" if mode == "mixed" else op._fold_tier(M, w, topk, dmax)
    else:
        tier = op._routed_tier(M, H, I, topk, E, dmax)
    if tier == "decode":
        if not layer._decode_fuses(M):
            return tier, ()
        if mode == "mixed":
            return tier, (f"a8w4_down_decode_mixed_tp{rs}",)
        if mode == "pair":
            return tier, (TP_LABELS["pair_decode", cm],)
        pairs = op._slot_pair_offsets_fit(w) and op._decode_fits(H, I, topk, True)
        wide = H in op.DECODE_WIDE_HIDDEN and M >= op.DECODE_WIDE_DEDUP_MIN_M
        first = min(op.DECODE_PREQUANT_MIN_M, tp.DECODE_TP_PREQUANT_MIN_M)
        # the fold adds the shared expert in the slot-pair Down at any M
        pq = mode == "fold" or (pairs and (wide or M >= first))
        name = "a8w4_down_decode" + ("_pq" if pq else "")
        return tier, (name + ("_shared" if mode == "fold" else "") + f"_tp{rs}",)
    bm = op._stream_block_m(M, topk, E, H) if tier == "stream" else 64
    # the streaming Down's atomics (the layer's route rows, _TPHooks.stream_routes, from STREAM_ROUTES_MIN_I on)
    atomic = tier == "stream" and not layer._stream_routes()
    if layer._fuses(M):
        if tier == "stream":
            down, kind = layer._stream_down(M, [], home), "stream"
        else:
            down, kind = layer._prefill_down(M, [], home), "prefill"
        if down is None:
            # tp_reduce: summing the route rows, or copying the atomic streaming Down's sums
            return tier, (TP_LABELS["sum_tile" if atomic else "route_sum_tile", cm],)
        # token chunks (the layer's ar.chunks): one one-shot Down per chunk
        chunks = _chunk_count(layer, M) if kind == "prefill" and not dp else 1
        # then down_tp's gather (in token chunks: the sum of both ranks' partials)
        second = TP_LABELS["pair_sum" if chunks > 1 else "gather", cm]
        return tier, (f"a8w4_down_{kind}_bm{bm}_tp{rs}",) * chunks + (second,)
    if layer._mid_fuses(M) and not atomic:
        return tier, (f"a8w4_route_sum_tp{rs}",)
    return tier, ()


def _want(layer, M, dp=False):
    """What the rules give an M-row batch of ``layer`` (dp: the ag_rs mode, M = world * M_r): _want_op's (tier
    family, fused communication kernels), in the ag_rs mode after the fused entry (``a8w4_quant_ag_tp``: the rows
    gathered quantized) where the layer's rule (``_entry_fuses``) takes it, else the layer all-gathers its input (no
    fused entry). Evaluating the rule launches nothing."""
    tier, kernels = _want_op(layer, M, dp)
    # the routing's width (a shared expert's column last) and a 16-byte aligned output (the layer's partial sums)
    width = layer.cfg.topk + (1 if layer._shared else 0)
    if dp and layer._entry_fuses(M, width, torch.empty(8, device=layer.device)):
        kernels = ("a8w4_quant_ag_tp",) + kernels
    return tier, kernels


def _want_mid_quant(layer, want):
    """The intermediate quantization the layer's table and rules give a batch whose _want (or _want_op) is ``want``:
    "bf16" on the prefill tier with its prefill Down_tp (the tier family "prefill" and an a8w4_down_prefill_*_tp kernel:
    the layer passes moe_op._TPHooks.prefill_mid with prefill_down only) where the shape's LayerTune.mid_bf16 holds
    (_get_tune), else "row". From the table and the rules, never from the op's record (_mid_quant): a call that dropped
    the BF16 intermediate where the table asks for it, took it where it does not, or whose record was read off another
    module than the layer's op fails _assert_mid_quant."""
    from aiter.ops.flydsl import mega_moe_tp_gfx942 as mod

    tier, kernels = want
    down = any(re.fullmatch(r"a8w4_down_prefill_bm\d+_tp(_rs)?", k) for k in kernels)
    on = _get_tune(mod, (layer.cfg.world_size, layer.cfg.model_dim))["mid_bf16"]
    return "bf16" if tier == "prefill" and down and on else "row"


def _job_check(state, shape, tokens):
    """forward + verify of input group 0 for each M in tokens; the path and what the rules give it (_want); the
    layer's watchdog bits after the call (``err``); the intermediate quantization the call recorded (_mid_quant), whose
    reference grades it, and the one the layer's table and rules give it (_want_mid_quant).
    """
    if not state.member(shape):
        return None
    layer, raw, shared = state.get(shape)
    rows = []
    for M in tokens:
        inputs = state.inputs(shape, M, 0)
        y = layer.forward(*inputs)
        path = ">".join(layer.last_path)
        mq = _mid_quant()
        row = dict(
            M=M,
            path=path,
            err=layer.poll_errors(),
            want=_want(layer, M),
            got=_got(path),
            **_verify(state, shape, raw, shared, inputs, y, mid_quant=mq),
        )
        rows.append(dict(row, want_mid_quant=_want_mid_quant(layer, row["want"])))
    return rows


def _member_rows(results, shape):
    rows = []
    for rank, part in enumerate(results):
        if rank < SHAPES[shape]["world"]:
            assert part is not None, f"rank {rank} of {shape} returned nothing"
            rows += [dict(r, rank=rank) for r in part]
        else:
            assert part is None, f"rank {rank} is not in {shape}"
    return rows


def _assert_verified(rows):
    _assert_no_timeouts(rows)
    bad = [
        r for r in rows if not (r["ok"] and r["identical"] and r["inputs_identical"])
    ]
    assert not bad, "wrong or rank-dependent outputs:\n" + "\n".join(map(str, bad))


def _assert_paths(rows, shared):
    """Every row's path (_job_check): a known one, with the shared expert or without, and what the rules give its M
    (_want: the tier family and the fused communication kernels)."""
    bad = [
        r
        for r in rows
        if not (
            _known_path(r["path"])
            and has_shared(r["path"]) == shared
            and _on_rules(r["got"], r["want"])
        )
    ]
    assert not bad, f"paths off the rules (shared expert {shared}):\n" + "\n".join(
        f"rank {r['rank']} M={r['M']}: want {r['want']}, got {r['got']}, path {r['path']}"
        for r in bad
    )


def _assert_mid_quant(rows):
    """Every row's call (_job_check, _job_dp_check) recorded the intermediate quantization the layer's table and rules
    give its batch (_want_mid_quant): the grading follows the record, so it alone would pass a call off the table.
    """
    bad = [r for r in rows if r["mid_quant"] != r["want_mid_quant"]]
    assert not bad, "intermediate quantization off the table:\n" + "\n".join(
        f"rank {r['rank']} M={r['M']}: want {r['want_mid_quant']!r}, recorded {r['mid_quant']!r}, path {r['path']}"
        for r in bad
    )


@pytest.fixture(scope="session")
def pool():
    if torch.cuda.device_count() < POOL_WORLD:
        pytest.skip(f"needs {POOL_WORLD} GPUs, found {torch.cuda.device_count()}")
    p = _Pool()
    try:
        gfx = p.start()
        if gfx != "gfx942":
            pytest.skip(f"MegaMoeTPGfx942 runs on gfx942 only (found {gfx})")
        yield p
    finally:
        p.close()


# =====================================================================================================================
# Region 1: basic tests (-m basic): one case per path of this layer x shape -- the decode tier with the sum in the
# Down decode kernel (per route, by slot pair on pre-quantized rows, the mixed routed + shared decode -- from two rows
# on with the exchange deferred --, the mixed Gate/Up with the slot-pair Down computing the shared expert's Down), the
# streaming tier with the custom all-reduce, with sum_tp (DeepSeek-V4.1 TP4 from its decode_max_m's 6 rows on, the
# shared expert on a side stream), with tp_reduce (copying after the atomic streaming Down) and with the sum streamed
# out of the Down (down_tp), the prefill tier with down_tp (TP2 from ar.chunks' 8192 rows on in token chunks with
# the one-shot SDMA sum). Each checks the output against the FP32 reference and the path (_assert_paths): the tier
# family and the fused communication kernels the rules give that M (_want; each case's comment names today's),
# whether the shared expert ran and exactly one communication segment; and the intermediate quantization the call
# recorded (_assert_mid_quant: the one the layer's table and rules give it, _want_mid_quant -- the prefill tier's BF16
# intermediate where the shape's LayerTune.mid_bf16 holds, the f32 one quantized per row elsewhere).
# =====================================================================================================================
# the mixed Gate/Up (the shared expert in the last column) launches under the per-route Gate/Up's name: one decode
# Gate/Up kernel family (decode_a8w4.compile_a8w4_gateup_decode_mixed with / without SHARED)
DEC, PQ, DD, MIX = (
    "a8w4_gateup_decode",
    "a8w4_gateup_decode_pq",
    "a8w4_gateup_decode_dd",
    "a8w4_gateup_decode",
)
ST16, ST32, ST64 = (f"a8w4_gateup_stream_bm{b}" for b in (16, 32, 64))
ST32Q, ST64Q = (f"a8w4_gateup_quant_stream_bm{b}" for b in (32, 64))
PF = "a8w4_gateup_prefill_bm64_bn128_tk128"

BASIC = [
    # decode tier: the sum in the Down decode kernel (decode_tp)
    ("tp2", 1),  # a8w4_down_decode_tp: one workgroup per route
    ("tp4", 8),  # a8w4_down_decode_pq_tp: Down on pre-quantized rows, by slot pair
    ("tp2", 6),  # the same at TP2's decode tier limit (decode_max_m)
    ("ds_layer_tp4", 1),  # a8w4_down_decode_mixed_tp: routed + shared in two kernels
    ("ds_layer_tp4", 2),  # the same with the exchange of token pairs deferred (DEFER)
    (
        "ds_layer_tp4",
        4,
    ),  # pair: a8w4_gateup_decode (mixed) > a8w4_row_quant_decode > a8w4_down_decode_pq_mixed_tp
    (
        "ds_layer_tp4",
        8,
    ),  # past the decode tier (6): a8w4_down_stream_bm16 > a8w4_route_sum_tp, the shared GEMMs on a side stream
    # streaming tier: weights streamed once per expert block
    ("tp2", 256),  # the custom all-reduce after the atomic streaming Down
    ("ds_layer_tp4", 64),  # a8w4_route_sum_tp: the route sum and the sum in one kernel
    ("tp4", 256),  # a8w4_sum_tile_tp copying the atomic streaming Down's sums
    (
        "tp4",
        1024,
    ),  # a8w4_gateup_stream_bm32 > a8w4_row_quant_fp8 > a8w4_down_stream_bm32_tp > a8w4_down_tp_gather
    (
        "tp4",
        2048,
    ),  # block 64: the intermediate quantized in a8w4_gateup_quant_stream_bm64
    ("ds_layer_tp4", 1280),  # a8w4_down_stream_bm32_tp, the shared expert folded in
    # prefill tier: sorted 64-row blocks, a8w4_down_prefill_bm64_tp > a8w4_down_tp_gather
    ("tp2", 4096),  # below ar.chunks' token chunks (M 2048 streams)
    ("tp4", 4096),  # blocks of 64 from the start (TILE_K 128)
    ("ds_layer_tp4", 2048),  # the shared expert's GEMMs ahead of the routed ones
    ("tp2", 8192),  # 2 token chunks (a8w4_chunk_blocks), SDMA, a8w4_down_tp_pair_sum
]


@pytest.mark.basic
@pytest.mark.parametrize("shape,M", BASIC, ids=[f"{s}_m{m}" for s, m in BASIC])
def test_basic(pool, shape, M):
    rows = _member_rows(pool.run("check", shape=shape, tokens=[M]), shape)
    _assert_verified(rows)
    _assert_paths(rows, SHAPES[shape]["shared"])
    _assert_mid_quant(rows)


# =====================================================================================================================
# Region 2: other coverage (-m "not basic"). Not here: full-precision checks of the 51 SPEC cases -- the benchmark
# verifies every timed output against the reference (and the cross-rank identity) and fails otherwise --, and the op's
# dispatch within a tier (the streaming block size, which Gate/Up or Down kernel of the tier; the rules pin the tier
# family only). This layer's own dispatch -- the op's decode tier limit (TUNE's decode_max_m) and the batches each fused
# kernel takes -- is tested on both sides of each boundary in 2.12 (D.10 in the ag_rs mode), the all-reduce rule in 2.2.
# =====================================================================================================================
# --- 2.1 DeepSeek-V4.1's MTP layer ----------------------------------------------------------------------------------
# Why: the benchmark and the basic tests take the SPEC shapes only; the MTP layer (128 routed experts, topk 3 + the
# shared expert) reaches shared-expert paths at other M than ds_layer_tp4: the mixed routed + shared decode still at
# 4 rows, and at 1280 rows the block-64 streaming Gate/Up after the shared expert's GEMMs with the prefill Down and
# the sum streamed out of it (ds_layer_tp4 streams with blocks 16 / 32 and their streaming Down only); at 2048 rows
# the prefill tier, whose Gate/Up writes the BF16 intermediate of the (4, 5120) entry it shares with ds_layer_tp4
# (LayerTune.mid_bf16); each call with the intermediate quantization the table and rules give it (_assert_mid_quant).
MTP_TOKENS = (4, 1280, 2048)


def test_mtp_layer(pool):
    shape = "mtp_layer_tp4"
    rows = _member_rows(pool.run("check", shape=shape, tokens=list(MTP_TOKENS)), shape)
    _assert_verified(rows)
    _assert_paths(rows, True)
    _assert_mid_quant(rows)


# --- 2.2 the all-reduce rule ------------------------------------------------------------------------------------
# Why: which all-reduce a forward takes is pinned nowhere else (fusing the communication changes it). Here the
# layer's communicator itself sums BF16 [rows, 2560] tensors on both sides of AR_RCCL_MIN_BYTES (TP2 and TP4): the
# custom all-reduce below, RCCL from there on, both exact (sums of small integers).
def _ar_rows(world, hidden):
    """(rows, expected all-reduce) on both sides of the RCCL threshold of a TP size, BF16 rows of ``hidden``."""
    from aiter.ops.flydsl.mega_moe_tp_gfx942 import AR_RCCL_MIN_BYTES

    # the first row count at or above the threshold
    first = -(-AR_RCCL_MIN_BYTES[world] // (2 * hidden))
    return ((first - 1, CA), (first, RCCL))


def _job_ar_rule(state, shape):
    if not state.member(shape):
        return None
    s, dev = SHAPES[shape], state.device
    comm, w = state.get(shape)[0]._comm, s["world"]
    rows = []
    for M, kind in _ar_rows(w, s["H"]):
        gen = torch.Generator(device=dev).manual_seed(SEED + M)
        base = torch.randint(-8, 9, (M, s["H"]), generator=gen, device=dev)
        y = (base * (state.rank + 1)).to(torch.bfloat16)
        uses_custom = comm.uses_custom(y)
        out = comm.all_reduce(y)
        torch.cuda.synchronize(dev)
        exact = torch.equal(out, (base * (w * (w + 1) // 2)).to(torch.bfloat16))
        rows.append(
            {
                "M": M,
                "want": kind,
                "last": comm.last,
                "uses_custom": uses_custom,
                "bytes": y.numel() * 2,
                "exact": exact,
            }
        )
    return rows


@pytest.mark.parametrize("shape", ["tp2", "tp4"])
def test_all_reduce_rule(pool, shape):
    for rank, rows in enumerate(pool.run("ar_rule", shape=shape)):
        if rank >= SHAPES[shape]["world"]:
            assert rows is None
            continue
        for r in rows:
            assert (
                r["last"] == r["want"]
                and r["uses_custom"] == (r["want"] == CA)
                and r["exact"]
            ), f"rank {rank}: {r}"


# --- 2.3 out=, M = 0 (and D.6: the ag_rs mode's) ---------------------------------------------------------------
# Why: the benchmark and the basic tests never pass ``out`` and never send M = 0. ``out`` (NaN-filled) must hold the
# output and be returned whichever exit runs: TP4 8 rows (the sum in the Down decode kernel), 64 (the custom
# all-reduce returns a new tensor, copied back) and 4096 (the prefill Down's sum, tp_reduce), DeepSeek-V4.1 TP4 64 rows
# (sum_tp, shared expert); ag_rs M_r 1 (decode: this rank's rows copied into it), 8 (sum_tp), 300 (tp_reduce) and
# 1024 (the prefill Down's sum), which store the sums straight into it. M = 0 (ag_rs: M_r = 0 on every rank) returns
# an empty output, launches nothing and communicates nothing.
OUT_ARG_CASES = {
    "ar": (("tp4", 8), ("tp4", 64), ("tp4", 4096), ("ds_layer_tp4", 64)),
    "ag_rs": (("ds_dp4", 1), ("ds_dp4", 8), ("ds_dp4", 300), ("ds_dp4", 1024)),
}
# the shapes that run M = 0 (ag_rs: M_r = 0)
OUT_ARG_EMPTY = {"ar": ("tp4", "ds_layer_tp4"), "ag_rs": ("ds_dp4",)}


def _job_out_arg(state, mode):
    rows, empty = [], []
    for shape, M in OUT_ARG_CASES[mode]:
        layer, raw, shared = state.get(shape)
        args, full = _batch(state, shape, M, 1)
        out = torch.full(
            (M, SHAPES[shape]["H"]),
            float("nan"),
            dtype=torch.bfloat16,
            device=state.device,
        )
        y = layer.forward(*args, out=out)
        mq = _mid_quant()
        rows.append(
            dict(
                shape=shape,
                M=M,
                path=">".join(layer.last_path),
                err=layer.poll_errors(),
                returned_out=y is out,
                **_verify_case(state, shape, raw, shared, full, out, mid_quant=mq),
            )
        )
    for shape in OUT_ARG_EMPTY[mode]:
        s, layer = SHAPES[shape], state.get(shape)[0]
        width = s["topk"] + int(s["shared"])
        y = layer.forward(
            torch.empty((0, s["H"]), dtype=torch.bfloat16, device=state.device),
            torch.empty((0, width), dtype=torch.float32, device=state.device),
            torch.empty((0, width), dtype=torch.int32, device=state.device),
        )
        empty.append((shape, tuple(y.shape), tuple(layer.last_path)))
    return {"rows": rows, "empty": empty}


@pytest.mark.parametrize("mode", COMM_MODES)
def test_out_argument_and_empty_batch(pool, mode):
    for rank, res in enumerate(pool.run("out_arg", mode=mode)):
        (_assert_verified if mode == "ar" else _assert_dp_verified)(res["rows"])
        assert [(r["shape"], r["M"]) for r in res["rows"]] == list(OUT_ARG_CASES[mode])
        for r in res["rows"]:
            assert r["returned_out"] and _known_case_path(
                r["path"], r["shape"]
            ), f"rank {rank}: forward(out=...) did not return out or ran an unknown path: {r}"
        assert res["empty"] == [
            (shape, (0, SHAPES[shape]["H"]), ()) for shape in OUT_ARG_EMPTY[mode]
        ], res["empty"]


# --- 2.4 repeated calls across tiers, reset, error flags --------------------------------------------------------
# Why: the benchmark repeats one case at a time and the basic tests call each case once; here one instance jumps
# between decode / streaming / prefill (cached plans and buffers of the op; with the shared expert also its side
# stream; the cross-rank state of the fused communication kernels -- epochs, inboxes, parities -- from one kernel
# and batch size to another), calls reset() in between, and the watchdog API (check_errors / poll_errors /
# error_flag) is read afterwards.
REPEAT = {
    "tp2": (1, 2048, 48, 4096, 16, 256, 1),
    "ds_layer_tp4": (1, 2048, 8, 64, 4),
}


def _job_repeat(state):
    res = {}
    for shape, tokens in REPEAT.items():
        if not state.member(shape):
            continue
        layer, raw, shared = state.get(shape)
        rows = []
        for M in tokens:
            for g in (0, 1):
                inputs = state.inputs(shape, M, g)
                y = layer.forward(*inputs)
                mq = _mid_quant()
                rows.append(
                    dict(
                        M=M,
                        g=g,
                        path=">".join(layer.last_path),
                        err=layer.poll_errors(),
                        **_verify(state, shape, raw, shared, inputs, y, mid_quant=mq),
                    )
                )
            layer.reset()
        layer.check_errors()
        res[shape] = {
            "rows": rows,
            "poll": layer.poll_errors(),
            "flag": int(layer.error_flag().abs().max().item()),
        }
    return res


def test_repeated_calls_and_reset(pool):
    for rank, res in enumerate(pool.run("repeat")):
        assert sorted(res) == sorted(s for s in REPEAT if rank < SHAPES[s]["world"])
        for shape, r in res.items():
            _assert_verified(r["rows"])
            assert all(_known_path(x["path"]) for x in r["rows"]), r["rows"]
            assert (
                r["poll"] == 0 and r["flag"] == 0
            ), f"rank {rank} {shape}: error flags {r}"


# --- 2.5 layers interleaved: TP2 / TP4 groups, and ar / ag_rs layers (D.4) ---------------------------------------
# Why: the benchmark and the basic tests run one shape after another; a server keeps several layers in one process.
# Here ranks 0 and 1 interleave forwards of a TP2 layer and of two TP4 layers (which share one communicator) while
# ranks 2 and 3 run only the TP4 ones ("tp2_tp4"); and a ds_layer_tp4 (ar) and a ds_dp4 (ag_rs) instance alternate
# on the same group, sharing one communicator, as an MTP layer in AR next to DP main layers ("ar_ag_rs"): the fused
# sums of both modes (decode, sum_tp, the prefill Down's) and the ag_rs mode's fused entry (a8w4_quant_ag_tp) in
# between. Each output checked in its layer's comm_mode.
ALTERNATE = {
    "tp2_tp4": (
        ("tp2", 8),
        ("tp4", 64),
        ("ds_layer_tp4", 16),
        ("tp2", 4096),
        ("tp4", 1),
        ("ds_layer_tp4", 48),
        ("tp2", 1),
    ),
    "ar_ag_rs": (
        ("ds_layer_tp4", 16),
        ("ds_dp4", 4),
        ("ds_layer_tp4", 2048),
        ("ds_dp4", 1024),
        ("ds_dp4", 1),
        ("ds_layer_tp4", 1),
    ),
}


def _job_alternate(state, order):
    rows = []
    for shape, M in ALTERNATE[order]:
        if not state.member(shape):
            continue
        layer, raw, shared = state.get(shape)
        args, full = _batch(state, shape, M, 3)
        y = layer.forward(*args)
        mq = _mid_quant()
        rows.append(
            dict(
                shape=shape,
                M=M,
                path=">".join(layer.last_path),
                err=layer.poll_errors(),
                **_verify_case(state, shape, raw, shared, full, y, mid_quant=mq),
            )
        )
    return rows


@pytest.mark.parametrize("order", list(ALTERNATE))
def test_layers_interleaved(pool, order):
    for rank, rows in enumerate(pool.run("alternate", order=order)):
        expect = [(s, m) for s, m in ALTERNATE[order] if rank < SHAPES[s]["world"]]
        assert [(r["shape"], r["M"]) for r in rows] == expect
        ar = [r for r in rows if _comm_mode(r["shape"]) == "ar"]
        dp = [r for r in rows if _comm_mode(r["shape"]) == "ag_rs"]
        _assert_verified(ar)
        _assert_dp_verified(dp)
        assert all(_known_case_path(r["path"], r["shape"]) for r in rows), (rank, rows)


# --- 2.6 set_weights --------------------------------------------------------------------------------------------
# Why: the benchmark and the basic tests construct each layer once with one set of weights; set_weights converts
# another layer's weights in place (routed experts, and the shared expert's) and must switch every later forward to
# them (and back).
SET_WEIGHTS = {"tp4": (16, 256), "ds_layer_tp4": (4, 64)}


def _job_set_weights(state):
    res = {}
    for shape, tokens in SET_WEIGHTS.items():
        layer, raw, shared = state.get(shape)
        raw2, shared2 = state.weights(shape, variant=1)
        rows = []
        try:
            layer.set_weights(**to_megamoe_layout(raw2), **shared_kwargs(shared2))
            for M in tokens:
                inputs = state.inputs(shape, M, 2)
                y = layer.forward(*inputs)
                mq = _mid_quant()
                rows.append(
                    dict(
                        weights=2,
                        M=M,
                        path=">".join(layer.last_path),
                        err=layer.poll_errors(),
                        **_verify(state, shape, raw2, shared2, inputs, y, mid_quant=mq),
                    )
                )
        finally:
            layer.set_weights(**to_megamoe_layout(raw), **shared_kwargs(shared))
        inputs = state.inputs(shape, tokens[0], 2)
        y = layer.forward(*inputs)
        mq = _mid_quant()
        rows.append(
            dict(
                weights=1,
                M=tokens[0],
                path=">".join(layer.last_path),
                err=layer.poll_errors(),
                **_verify(state, shape, raw, shared, inputs, y, mid_quant=mq),
            )
        )
        res[shape] = rows
    return res


def test_set_weights(pool):
    for res in pool.run("set_weights"):
        assert sorted(res) == sorted(SET_WEIGHTS)
        for shape, rows in res.items():
            _assert_verified(rows)
            assert [r["weights"] for r in rows] == [2] * len(SET_WEIGHTS[shape]) + [1]
            assert all(has_shared(r["path"]) == SHAPES[shape]["shared"] for r in rows)


# --- 2.7 CUDA graph capture and replay (and D.5: the ag_rs mode's) ------------------------------------------------
# Why: the benchmark and the basic tests run eagerly; serving captures the decode batches in CUDA graphs. After
# prepare(), forward is captured once (static input / output buffers) and replayed on two other input groups, once
# per exit: the sum in the Down decode kernel (TP2 6; DeepSeek-V4.1 TP4 1, the mixed decode, 2, the same with the
# exchange deferred, and 4, the mixed Gate/Up with the slot-pair Down), the custom all-reduce (TP4 64), sum_tp
# (DeepSeek-V4.1 TP4 8 and 64, the shared expert on its side stream), the sum streamed out of the streaming Down
# (TP4 2048) and of the prefill Down (TP2 4096, DeepSeek-V4.1 TP4 2048; TP2 8192 in token chunks with the one-shot
# SDMA sum, the queues acquired by prepare()); ag_rs (prepare([M_r])) M_r 1 (decode: the sum in the Down decode
# kernel), 16 (sum_tp), 64 (tp_reduce) and 1024 (the prefill Down's sum), each after the fused entry
# (a8w4_quant_ag_tp, its epochs advanced by the kernel). The captured path is the one the rules give (_want).
GRAPH_CASES = [
    ("tp2", 6),
    ("tp4", 64),
    ("tp4", 2048),
    ("tp2", 4096),
    ("tp2", 8192),
    ("ds_layer_tp4", 1),
    ("ds_layer_tp4", 2),
    ("ds_layer_tp4", 4),
    ("ds_layer_tp4", 8),
    ("ds_layer_tp4", 64),
    ("ds_layer_tp4", 2048),
    ("ds_dp4", 1),
    ("ds_dp4", 16),
    ("ds_dp4", 64),
    ("ds_dp4", 1024),
]


def _job_graph(state, shape, M):
    if not state.member(shape):
        return None
    layer, raw, shared = state.get(shape)
    dev = state.device
    # local tokens: ar the batch's share of a rank, ag_rs M_r
    local = -(-M // SHAPES[shape]["world"]) if _comm_mode(shape) == "ar" else M
    layer.prepare([local])
    xs, tws, idss = (t.clone() for t in _batch(state, shape, M, 0)[0])
    ys = torch.empty_like(xs)
    side = torch.cuda.Stream(device=dev)
    side.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(side):
        layer.forward(xs, tws, idss, out=ys)
    torch.cuda.current_stream(dev).wait_stream(side)
    torch.cuda.synchronize(dev)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        layer.forward(xs, tws, idss, out=ys)
    path = ">".join(layer.last_path)
    # the replays run the captured kernels: the capture's dispatch, and its record
    mq = _mid_quant()
    want = _want_case(layer, shape, M)
    rows = []
    for g in (1, 2):
        args, full = _batch(state, shape, M, g)
        for static, t in zip((xs, tws, idss), args):
            static.copy_(t)
        graph.replay()
        torch.cuda.synchronize(dev)
        rows.append(
            dict(
                M=M,
                g=g,
                path=path,
                err=layer.poll_errors(),
                want=want,
                got=_got(path),
                **_verify_case(state, shape, raw, shared, full, ys, mid_quant=mq),
            )
        )
    graph.reset()
    return rows


@pytest.mark.parametrize(
    "shape,M", GRAPH_CASES, ids=[f"{s}_m{m}" for s, m in GRAPH_CASES]
)
def test_cuda_graph(pool, shape, M):
    rows = _member_rows(pool.run("graph", shape=shape, M=M), shape)
    _assert_cases(rows, shape)


# --- 2.8 default communicators ----------------------------------------------------------------------------------
# Why: the benchmark and the other tests pass explicit TP / gloo groups; with group=None and cpu_group=None the
# layer uses the default group and creates its gloo group itself (collective), sums over them (8 and 48 rows) and
# close() releases both.
DEFAULT_COMM_TOKENS = (8, 48)


def _job_default_comm(state):
    from aiter.ops.flydsl.mega_moe_tp_gfx942 import MegaMoeTPGfx942

    shape = "tp4"
    _, raw, _ = state.get(shape)
    layer = MegaMoeTPGfx942(
        make_config(shape, state.rank), **to_megamoe_layout(raw), device=state.device
    )
    try:
        rows = []
        for M in DEFAULT_COMM_TOKENS:
            inputs = state.inputs(shape, M, 0)
            y = layer.forward(*inputs)
            mq = _mid_quant()
            rows.append(
                dict(
                    M=M,
                    path=">".join(layer.last_path),
                    err=layer.poll_errors(),
                    **_verify(state, shape, raw, None, inputs, y, mid_quant=mq),
                )
            )
        return rows
    finally:
        layer.close()


def test_default_communicators(pool):
    for rows in pool.run("default_comm"):
        _assert_verified(rows)
        assert [r["M"] for r in rows] == list(DEFAULT_COMM_TOKENS), rows
        assert all(_known_path(r["path"]) for r in rows), rows


# --- 2.9 rejected configurations and arguments (and D.7: the ag_rs mode's) --------------------------------------
# Why: the benchmark and the basic tests pass valid arguments only. Every rank constructs the TP4 and DeepSeek-V4.1
# layers (collective), then rank 0 alone: every check raises before any collective (constructor checks before the
# communicator; set_weights checks before converting; forward checks before launching). With a shared expert: a
# partial set, an argument that is no tensor, no FP8 / two FP8 formats, two scale formats, scales of another shape
# or dtype, other shapes than [2I, H] / [H, I], another device, NaN elements / E8M0 codes / scales; set_weights that
# adds or drops the shared expert; a routing of the routed width only. ag_rs: rank 0 alone calls forward with each
# wrong argument (a rank waiting in a collective would hang the job); then with moe_op.DEBUG_CHECKS every rank calls
# forward and the last one passes one token more: every rank raises (the counts are compared over the gloo group);
# afterwards the layer still runs.
def _error_cases(state):
    """The ar mode's cases (name, call, exception type, text of its message) on rank 0, None on the others."""
    import aiter.ops.flydsl.mega_moe_tp_gfx942 as mod
    from aiter import ActivationType

    shape, ds = "tp4", "ds_layer_tp4"
    layer, raw, _ = state.get(shape)
    ds_layer, ds_raw, ds_shared = state.get(ds)
    if state.rank != 0:
        return None
    s, dev = SHAPES[shape], state.device
    w, wd = to_megamoe_layout(raw), to_megamoe_layout(ds_raw)
    group, cpu = state.tp[s["world"]]
    x, tw, ids = state.inputs(shape, 8, 0, share=False)
    xd, twd, idsd = state.inputs(ds, 8, 0, share=False)
    rows = MAX_TOKENS + 1
    big = (
        torch.zeros((rows, s["H"]), dtype=torch.bfloat16, device=dev),
        tw[:1].expand(rows, -1).contiguous(),
        ids[:1].expand(rows, -1).contiguous(),
    )

    def build(cfg=None, **weights):
        return mod.MegaMoeTPGfx942(
            make_config(shape, **{"rank": 0, **(cfg or {})}),
            **dict(w, **weights),
            group=group,
            device=dev,
            cpu_group=cpu,
        )

    def build_ds(**shared):
        return mod.MegaMoeTPGfx942(
            make_config(ds, 0),
            **wd,
            **dict(shared_kwargs(ds_shared), **shared),
            group=group,
            device=dev,
            cpu_group=cpu,
        )

    def on_gfx950():
        real = mod.get_gfx_runtime
        mod.get_gfx_runtime = lambda: "gfx950"
        try:
            return build()
        finally:
            mod.get_gfx_runtime = real

    w1s, s1s, w2s, s2s = ds_shared
    H, inter = SHAPES[ds]["H"], SHAPES[ds]["I"]

    def blocks(rows_, cols, code=127):
        return torch.full(
            (rows_ // 32, cols // 32), code, dtype=torch.uint8, device=dev
        )

    nan_w1 = w1s.clone()
    nan_w1.view(torch.uint8)[0, 0] = 0x7F
    inf_s1 = s1s.clone()
    inf_s1[0] = float("inf")
    cases = [
        ("not gfx942", on_gfx950, ValueError, "gfx942"),
        (
            "comm_mode unknown",
            lambda: build({"comm_mode": "a2a"}),
            ValueError,
            "comm_mode",
        ),
        (
            "activation Gelu",
            lambda: build({"activation": ActivationType.Gelu}),
            ValueError,
            "activation",
        ),
        (
            "gfx950 act_dtype",
            lambda: build({"act_dtype": "fp8"}),
            ValueError,
            "gfx950",
        ),
        ("gfx950 lb_min", lambda: build({"lb_min": 1}), ValueError, "gfx950"),
        (
            "comm_dtype unknown",
            lambda: build({"comm_dtype": "int8"}),
            ValueError,
            "comm_dtype",
        ),
        (
            "ar_gather fp8",
            lambda: build({"ar_gather": "fp8"}),
            ValueError,
            "ar_gather",
        ),
        (
            "swiglu_limit < 0",
            lambda: build({"swiglu_limit": -1.0}),
            ValueError,
            "swiglu_limit",
        ),
        ("rank mismatch", lambda: build({"rank": 1}), ValueError, "rank"),
        ("w1 shape", lambda: build(w1=w["w1"][:, :-16]), ValueError, "w1"),
        ("w2 dtype", lambda: build(w2=w["w2"].view(torch.int8)), TypeError, "w2"),
        (
            "w1_scale shape",
            lambda: build(w1_scale=w["w1_scale"][:-256]),
            ValueError,
            "scale",
        ),
        (
            "w1_scale E8M0 NaN code",
            lambda: build(
                w1_scale=w["w1_scale"]
                .view(torch.uint8)
                .clone()
                .fill_(255)
                .view(w["w1_scale"].dtype)
            ),
            ValueError,
            "255",
        ),
        (
            "model_dim not a multiple of 512",
            lambda: build({"model_dim": s["H"] + 256}),
            ValueError,
            "model_dim",
        ),
        (
            "max_local_tokens < 1",
            lambda: build({"max_local_tokens": 0}),
            ValueError,
            "max_local_tokens",
        ),
        (
            "shared: a partial set",
            lambda: build_ds(shared_w2_scale=None),
            ValueError,
            "needs all of",
        ),
        (
            "shared: no tensor",
            lambda: build_ds(shared_w1=[0.0]),
            TypeError,
            "must be a tensor",
        ),
        (
            "shared: uint8 weight",
            lambda: build_ds(shared_w1=w1s.view(torch.uint8)),
            ValueError,
            "float8_e4m3fn",
        ),
        (
            "shared: E4M3FN and E4M3FNUZ",
            lambda: build_ds(shared_w2=w2s.view(torch.float8_e4m3fnuz)),
            ValueError,
            "one FP8 format",
        ),
        (
            "shared: per-row and 32x32 block scales",
            lambda: build_ds(shared_w2_scale=blocks(H, inter)),
            ValueError,
            "one format",
        ),
        (
            "shared: per-row scale shape",
            lambda: build_ds(shared_w1_scale=s1s[:-1]),
            ValueError,
            "per-row float32 scales",
        ),
        (
            "shared: block scale shape",
            lambda: build_ds(
                shared_w1_scale=blocks(2 * inter, H)[:-1],
                shared_w2_scale=blocks(H, inter),
            ),
            ValueError,
            "32x32 blocks",
        ),
        (
            "shared: bfloat16 scales",
            lambda: build_ds(
                shared_w1_scale=s1s.bfloat16(), shared_w2_scale=s2s.bfloat16()
            ),
            ValueError,
            "must be float32 per-row scales",
        ),
        (
            "shared: w1 rows",
            lambda: build_ds(shared_w1=w1s[:-32], shared_w1_scale=s1s[:-32]),
            ValueError,
            "shapes must match",
        ),
        (
            "shared: on the CPU",
            lambda: build_ds(shared_w2_scale=s2s.cpu()),
            ValueError,
            "is on cpu",
        ),
        (
            "shared: NaN element",
            lambda: build_ds(shared_w1=nan_w1),
            ValueError,
            "NaN elements",
        ),
        (
            "shared: non-finite per-row scale",
            lambda: build_ds(shared_w1_scale=inf_s1),
            ValueError,
            "non-finite",
        ),
        (
            "shared: E8M0 NaN code",
            lambda: build_ds(
                shared_w1_scale=blocks(2 * inter, H, 255),
                shared_w2_scale=blocks(H, inter),
            ),
            ValueError,
            "255",
        ),
        (
            "set_weights adds a shared expert",
            lambda: layer.set_weights(
                **w,
                **shared_kwargs(
                    make_shared_weights(s["H"], s["I"], seed=SEED + 9, device=dev)
                ),
            ),
            ValueError,
            "keep that",
        ),
        (
            "set_weights drops the shared expert",
            lambda: ds_layer.set_weights(**wd),
            ValueError,
            "keep that",
        ),
        ("x dtype", lambda: layer.forward(x.float(), tw, ids), ValueError, "x must be"),
        (
            "x hidden",
            lambda: layer.forward(x[:, :-512], tw, ids),
            ValueError,
            "x must be",
        ),
        (
            "topk shape",
            lambda: layer.forward(x, tw[:, :-1], ids[:, :-1]),
            ValueError,
            "topk",
        ),
        (
            "shared: routing without the shared column",
            lambda: ds_layer.forward(xd, twd[:, :-1], idsd[:, :-1]),
            ValueError,
            "topk",
        ),
        (
            "rows > max_local_tokens x world",
            lambda: layer.forward(*big),
            ValueError,
            "max_local_tokens",
        ),
        (
            "out dtype",
            lambda: layer.forward(x, tw, ids, out=x.float()),
            ValueError,
            "out",
        ),
        (
            "forward tail",
            lambda: layer.forward(x, tw, ids, tail=object()),
            ValueError,
            "tail",
        ),
        ("prepare tail", lambda: layer.prepare(1, tail=True), ValueError, "tail"),
    ]
    return cases


def _job_errors(state, mode):
    """Rank 0's failures among the cases of a comm_mode (_error_cases, _dp_error_cases): each case must raise its
    exception type with its text; None on the other ranks."""
    import aiter.ops.flydsl.mega_moe_tp_gfx942 as mod

    cases = (_error_cases if mode == "ar" else _dp_error_cases)(state)
    if cases is None:
        return None
    failures = []
    for name, fn, exc, text in cases:
        try:
            made = fn()
        except exc as e:
            if text not in str(e):
                failures.append(f"{name}: message {str(e)!r} does not mention {text!r}")
        except Exception as e:  # noqa: BLE001
            failures.append(f"{name}: raised {type(e).__name__}: {e}")
        else:
            if isinstance(made, mod.MegaMoeTPGfx942):
                made.close()
            failures.append(f"{name}: no error")
    return failures


@pytest.mark.parametrize("mode", COMM_MODES)
def test_rejected_arguments(pool, mode):
    failures = pool.run("errors", mode=mode)[0]
    assert not failures, "\n".join(failures)
    if mode == "ar":
        # the rejected set_weights calls left the layers' weights in place
        for shape in ("tp4", "ds_layer_tp4"):
            rows = _member_rows(pool.run("check", shape=shape, tokens=[8]), shape)
            _assert_verified(rows)
        return
    # ranks disagreeing on M_r: every rank raises, then the layer still runs
    for rank, msg in enumerate(pool.run("dp_mismatch")):
        assert msg is not None and "same M_r" in msg, (rank, msg)
    rows = _rank_rows(pool.run("dp_check", tokens=[4]))
    _assert_dp_verified(rows)


# --- 2.10 the path checks themselves (CPU only; and D.8: the ag_rs mode's) -----------------------------------------
# Why: the benchmark does not check paths, and the tests above only see the paths this code takes (a known Gate/Up
# kernel, one communication segment at the end, the shared expert's steps); checks that accepted anything would pass
# them all. Their verdicts on fused communication kernels, on the shared expert's steps and on broken paths (no /
# several / misplaced all-reduces, no / an unknown Gate/Up), and what _got reads off a path for the rules (the tier
# family, the fused kernels in order), are pinned here; in the ag_rs mode dp_comm's verdicts on fused communication
# kernels (the "_rs" names), on RCCL's reduce-scatter (rejected: its ring adds in BF16 hop by hop, not the f32 sum in
# rank order) and on broken paths (no / several / misplaced all-gathers or reduce-scatters, an all-reduce, no
# Gate/Up). 2.20: the renamed kernels' labels (TP_LABELS) in every check.
@pytest.mark.parametrize("mode", COMM_MODES)
def test_path_checks(mode):
    shared_gemms = "shared_fold_gemm_gateup>shared_fold_mid>shared_fold_gemm_down"
    ds_mixed = f"{MIX}>a8w4_down_decode_mixed>shared_mixed"
    ds_prefill = f"a8w4_stream_prep>{shared_gemms}>{PF}>a8w4_row_quant_fp8>a8w4_down_prefill_bm64>sorted_sum"
    if mode == "ag_rs":
        side = (
            f"a8w4_row_quant_decode>{PQ}>shared_fork>shared_split>a8w4_row_quant_decode>shared_join>"
            "a8w4_down_decode_pq_shared"
        )
        checks = (dp_comm, _dp_known_path)
        cases = [  # path, dp_comm, _dp_known_path
            (f"{AG_CA}>{ds_mixed}>{RS_CA}", (AG_CA, RS_CA), True),
            (f"{AG_RCCL}>{ds_prefill}>{RS_A2A}", (AG_RCCL, RS_A2A), True),
            (
                f"{AG_RCCL}>{ds_prefill}>{RS_RCCL}",
                None,
                False,
            ),  # RCCL's ring reduce-scatter
            (f"{AG_RCCL}>{side}>{RS_CA}", (AG_RCCL, RS_CA), True),
            (f"a8w4_row_quant_fp8>{AG_CA}>{side}>{RS_CA}", (AG_CA, RS_CA), True),
            (f"{AG_CA}>{ds_prefill}_tp", (AG_CA, FUSED_COMM), True),  # sorted_sum_tp
            (f"a8w4_quant_ag_tp>{side}_tp", (FUSED_COMM, FUSED_COMM), True),
            (
                f"{AG_CA}>{side}_tp_rs",
                (AG_CA, FUSED_COMM),
                True,
            ),  # decode_tp, DEST "dp"
            (f"{AG_CA}>{ST16}>a8w4_down_stream_bm16>{RS_CA}", (AG_CA, RS_CA), False),
            (f"{AG_CA}>{ds_mixed}", None, False),  # no reduce-scatter
            (f"{ds_mixed}>{RS_CA}", None, False),  # no all-gather
            (f"{AG_CA}>{ds_mixed}>{CA}", None, False),  # an all-reduce
            (f"{AG_CA}>{ds_mixed}>{RS_CA}>{RCCL}", None, False),
            (f"{AG_CA}>{AG_RCCL}>{ds_mixed}>{RS_CA}", None, False),
            (f"{AG_CA}>{ds_mixed}>{RS_CA}>{RS_A2A}", None, False),
            (f"{ds_mixed}>{AG_CA}>{RS_CA}", None, False),  # all-gather after Gate/Up
            (f"{AG_CA}>{RS_CA}>{ds_mixed}", None, False),  # reduce-scatter before it
            (f"{AG_CA}>a8w4_down_decode>{RS_CA}", None, False),  # no Gate/Up
            (f"a8w4_quant_stp>{ds_mixed}>{RS_CA}", None, False),  # no word "tp"
            (f"{ds_mixed}>{CA}", None, False),  # the ar mode's path
        ]
    else:
        qwen_decode = "a8w4_gateup_decode>a8w4_down_decode"
        qwen_prefill = f"moe_sorting_opus>a8w4_row_quant_fp8>{PF}>a8w4_row_quant_fp8>a8w4_down_prefill_bm64>sorted_sum"
        ds_side = (
            f"a8w4_row_quant_decode>{PQ}>shared_fork>{shared_gemms}>a8w4_row_quant_decode>shared_join>"
            "a8w4_down_decode_pq_shared"
        )
        fused = "a8w4_gateup_decode>a8w4_down_decode_tp"
        # tp_reduce copying the atomic streaming Down's sums
        copy = TP_LABELS["sum_tile", "ar"]
        stream_fused = (
            f"a8w4_stream_prep>{ST16}>a8w4_row_quant_fp8>a8w4_down_stream_bm16>{copy}"
        )
        checks = (comm_kind, _known_path, has_shared)
        cases = [  # path, comm_kind, _known_path, has_shared
            (f"{qwen_decode}>{CA}", CA, True, False),
            (f"{qwen_prefill}>{RCCL}", RCCL, True, False),
            (f"{ds_mixed}>{CA}", CA, True, True),
            (f"{ds_side}>{CA}", CA, True, True),
            (f"{ds_prefill}>{RCCL}", RCCL, True, True),
            (fused, FUSED_COMM, True, False),
            (stream_fused, FUSED_COMM, True, False),
            (f"{ds_prefill}_tp", FUSED_COMM, True, True),  # sorted_sum_tp
            (qwen_decode, None, False, False),  # no communication
            (f"{fused}>{CA}", None, False, False),  # fused and an all-reduce
            (f"{qwen_decode}>{RCCL}>{RCCL}", None, False, False),
            (
                f"a8w4_gateup_decode>{CA}>a8w4_down_decode",
                None,
                False,
                False,
            ),  # not last
            (
                "a8w4_gateup_decode>a8w4_down_decode_stp",
                None,
                False,
                False,
            ),  # no word "tp"
            (f"a8w4_down_decode>{CA}", CA, False, False),  # no Gate/Up kernel
            (
                f"a8w4_gateup_decode_v2>a8w4_down_decode>{CA}",
                CA,
                False,
                False,
            ),  # unknown
            (f"{qwen_decode}_unshared>{CA}", CA, True, False),  # no word "shared"
        ]
    wrong = [
        (p, *(f(p) for f in checks))
        for p, *want in cases
        if [f(p) for f in checks] != want
    ]
    assert not wrong, wrong
    if mode == "ag_rs":
        assert comm_kind(f"{AG_CA}>{ds_mixed}>{RS_CA}") is None
        assert _got(f"{AG_CA}>{side}_tp_rs") == (
            "decode",
            ("a8w4_down_decode_pq_shared_tp_rs",),
        )
        return
    # the first Gate/Up kernel, also behind sorting / quantization / the shared expert's GEMMs
    assert gateup_tier(qwen_prefill) == gateup_tier(ds_prefill) == PF
    assert gateup_tier(ds_side) == PQ and gateup_tier(fused) == DEC
    tiers = (DEC, PQ, DD, MIX, ST16, ST32, ST64, ST32Q, ST64Q, PF)
    assert all(GATEUP_KERNEL.fullmatch(t) for t in tiers), tiers
    # the tier family of each Gate/Up kernel, and what _got reads off a path
    families = ["decode"] * 4 + ["stream"] * 5 + ["prefill"]
    assert [tier_family(f"{t}>{CA}") for t in tiers] == families
    assert tier_family(f"a8w4_down_decode>{CA}") is None
    assert _got(fused) == ("decode", ("a8w4_down_decode_tp",))
    assert _got(stream_fused) == ("stream", (copy,))
    assert _got(f"{ds_prefill}_tp") == ("prefill", ("sorted_sum_tp",))
    assert _got(f"{qwen_prefill}>{RCCL}") == ("prefill", ())


# --- 2.11 real shared experts: DeepSeek-V4.1-Flash layers 2 and 37, TP4 ------------------------------------------
# Why: the basic tests and the benchmark grade random per-row FP8 weights against a reference with this op's own
# quantization. Here the official FP8 shared experts with E8M0 scales of 32x32 blocks, sliced for TP4 along I (rank r:
# w1 / w3 rows and w2 columns [576 r, 576 r + 576)), run through the whole layer -- every rank's slice, then the
# all-reduce -- on inputs N(0, 1) and N(0, 1) with 4 outlier channels times 50 (M 64, seeds 731-733, SwiGLU limit 10;
# 8 routed experts with routing weight 0, so the output is the shared expert's). The relative L2 error against the FP32
# expert on the same block weights (x and the intermediate not quantized; the ranks' terms summed) is at most 1.5
# times that of the model's own quantization (x and the intermediate in FP8 with one UE8M0 scale per 32, as
# DeepSeek-V4.1 runs it). Reads the checkpoint at AITER_MEGA_MOE_TP_DSV41_DIR (default
# /models/DeepSeek-V4.1-Flash-1017-partial); skipped without it.
DSV41_DIR = os.environ.get(
    "AITER_MEGA_MOE_TP_DSV41_DIR", "/models/DeepSeek-V4.1-Flash-1017-partial"
)
DSV41_LAYERS = ("layers.2", "layers.37")
DSV41_TOKENS, DSV41_EXPERTS, DSV41_TOPK = 64, 8, 2


def _dsv41_files(layer):
    """{tensor name: safetensors file} of a layer's shared expert in DSV41_DIR (pytest.skip without them)."""
    index = Path(DSV41_DIR) / "model.safetensors.index.json"
    if not index.exists():
        pytest.skip(f"{index} not found (DeepSeek-V4.1-Flash checkpoint)")
    weight_map = json.loads(index.read_text())["weight_map"]
    names = [
        f"{layer}.ffn.shared_experts.{m}.{k}"
        for m in ("w1", "w3", "w2")
        for k in ("weight", "scale")
    ]
    files = {n: weight_map.get(n) for n in names}
    missing = [
        n for n, f in files.items() if f is None or not (Path(DSV41_DIR) / f).exists()
    ]
    if missing:
        pytest.skip(f"{DSV41_DIR}: missing {missing}")
    return {n: str(Path(DSV41_DIR) / f) for n, f in files.items()}


def _dsv41_slice(files, layer, rank, world, inter):
    """This rank's TP slice of a layer's official shared expert on the CPU: (shared_w1 [2I, H] = w1 rows then w3 rows,
    its E8M0 [2I/32, H/32] block scales, shared_w2 [H, I], [H/32, I/32])."""
    from safetensors import safe_open

    out = {}
    for name, path in files.items():
        block = 32 if name.endswith(".scale") else 1  # a scale covers 32 rows / columns
        down = ".w2." in name  # w2 [H, I]: sliced along its columns
        with safe_open(path, "pt", device="cpu") as f:
            t = f.get_slice(name)
            assert t.get_shape()[int(down)] * block == world * inter, (
                name,
                t.get_shape(),
            )
            part = slice(rank * inter // block, (rank + 1) * inter // block)
            out[name] = (t[:, part] if down else t[part]).contiguous()
    p = f"{layer}.ffn.shared_experts."
    return (
        torch.cat([out[p + "w1.weight"], out[p + "w3.weight"]]),
        torch.cat([out[p + "w1.scale"], out[p + "w3.scale"]]),
        out[p + "w2.weight"],
        out[p + "w2.scale"],
    )


def _rel_l2(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


def _quant_1x32(t):
    """The model's activation quantization: FP8 E4M3FN with one UE8M0 scale per 32 elements, 2**ceil(log2(amax /
    448)) (exact from the binary exponent), RNE; dequantized, float32."""
    rows, cols = t.shape
    b = t.float().view(rows, cols // 32, 32)
    amax = b.abs().amax(dim=-1, keepdim=True).double()
    m, e = torch.frexp(
        torch.where(amax > 0, amax, torch.full_like(amax, FP8_OCP_MAX)) / FP8_OCP_MAX
    )
    scale = torch.exp2((e - (m == 0.5).to(e.dtype)).double()).float()
    return ((b / scale).to(torch.float8_e4m3fn).float() * scale).view(rows, cols)


def _shared_fp32(x, w1, w2, limit, quant=None):
    """A shared expert slice in float32 on dequantized weights; ``quant`` quantizes x and the intermediate (None:
    not)."""
    inter = w1.shape[0] // 2
    xa = x.float() if quant is None else quant(x)
    h = xa @ w1.T
    gate, up = h[:, :inter].clamp(max=limit), h[:, inter:].clamp(-limit, limit)
    mid = torch.nn.functional.silu(gate) * up
    return (mid if quant is None else quant(mid)) @ w2.T


def _job_real_shared(state, layer, files):
    from aiter.ops.flydsl.mega_moe_tp_gfx942 import MegaMoeTPGfx942

    shape = "ds_layer_tp4"
    s, dev, rank = SHAPES[shape], state.device, state.rank
    group, cpu = state.tp[s["world"]]
    E, topk, M, limit = DSV41_EXPERTS, DSV41_TOPK, DSV41_TOKENS, s["limit"]
    shared = tuple(
        t.to(dev) for t in _dsv41_slice(files, layer, rank, s["world"], s["I"])
    )
    w1, w2 = dequant_fp8(*shared[:2]), dequant_fp8(*shared[2:])
    raw = make_weights(E, s["H"], s["I"], seed=730 + rank, device=dev)
    tp = MegaMoeTPGfx942(
        make_config(shape, rank, experts=E, topk=topk),
        **to_megamoe_layout(raw),
        **shared_kwargs(shared),
        group=group,
        device=dev,
        cpu_group=cpu,
    )
    ids = torch.arange(topk + 1, dtype=torch.int32, device=dev).repeat(M, 1)
    ids[:, -1] = E
    weight = torch.zeros((M, topk + 1), dtype=torch.float32, device=dev)
    weight[:, -1] = 1.0
    rows = []
    try:
        for kind, seed in itertools.product(("gauss", "outliers"), range(3)):
            gen = torch.Generator(device=dev).manual_seed(731 + seed)
            x = torch.randn((M, s["H"]), generator=gen, device=dev)
            if kind == "outliers":
                channels = torch.randperm(s["H"], generator=gen, device=dev)[:4]
                x[:, channels] *= 50
            x = x.to(torch.bfloat16)
            dist.broadcast(x, src=0, group=group)
            y = tp.forward(x, weight, ids)
            path = ">".join(tp.last_path)
            exact = _shared_fp32(x, w1, w2, limit)
            model = _shared_fp32(x, w1, w2, limit, _quant_1x32)
            for t in (exact, model):
                dist.all_reduce(t, group=group)
            rows.append(
                {
                    "kind": kind,
                    "seed": seed,
                    "path": path,
                    "ours": _rel_l2(y, exact),
                    "model": _rel_l2(model, exact),
                    "identical": _identical(y, group),
                }
            )
    finally:
        tp.close()
    return rows


@pytest.mark.parametrize("layer", DSV41_LAYERS)
def test_real_shared_experts_tp4(pool, layer):
    pytest.importorskip("safetensors")
    files = _dsv41_files(layer)
    results = pool.run("real_shared", layer=layer, files=files)
    for rank, rows in enumerate(results):
        assert len(rows) == 6, rows
        for r in rows:
            if rank == 0:
                print(
                    f"{layer} {r['kind']} seed {r['seed']}: relative L2 ours {r['ours']:.4e}, model "
                    f"{r['model']:.4e}, ours / model {r['ours'] / r['model']:.3f}"
                )
            assert r["identical"] and has_shared(r["path"]), (rank, r)
            assert comm_kind(r["path"]) is not None, (rank, r)
            assert r["ours"] <= 1.5 * r["model"], (rank, r)


# --- 2.12 this layer's dispatch boundaries (and D.10: the ag_rs mode's) -------------------------------------------
# Why: the benchmark and the basic tests take M in powers of two (and 48; ag_rs M_r and 12), and no boundary of this
# layer's dispatch lies between two of them on both sides. Here every M where the rules (_want; ag_rs of world * M_r
# rows) change below BOUNDARY_MAX_M runs on both sides (M - 1 and M; ag_rs each called twice) against the FP32
# reference and the rules: the op's decode tier limit (TUNE's decode_max_m),
# the fused decode's limits (DECODE_TP_MAX_M, DECODE_TP_PREQUANT_MIN_M; DeepSeek-V4.1's mixed decode ends at an odd M,
# its exchange deferred but for the last token), sum_tp's rows (TP4 only, ar.mid_max_m, the workspace's mid_m),
# tp_reduce and the sum streamed out of the Down (FUSED_MIN_M, FUSED_MIN_BYTES, ar.prefill, ar.stream; ag_rs with
# the home-rank owners), TP2's token chunks (ar.chunks), the ag_rs mode's fused entry (_entry_fuses) and the
# op's tier boundaries where the fused kernels change (the streaming block size aside: the op's dispatch within the
# tier); each call with the intermediate quantization the table and rules give it (_assert_mid_quant: the BF16
# intermediate from the prefill tier's first M on where the shape's LayerTune.mid_bf16 holds). The boundaries come from
# the modules' constants and TUNE, so changing a limit moves the cases with it.
BOUNDARY_MAX_M = {"tp2": 8192, "tp4": 4096, "ds_layer_tp4": 2048, "ds_dp4": 512}


def _boundaries(layer, hi, dp=False):
    """The batch sizes 2..hi where the rules (_want) change, the streaming block size aside (dp: M_r, of world * M_r
    rows)."""
    world = layer.cfg.world_size

    def rule(m):
        tier, kernels = _want(layer, world * m if dp else m, dp)
        return tier, tuple(re.sub(r"_bm\d+", "", k) for k in kernels)

    found, prev = [], rule(1)
    for m in range(2, hi + 1):
        cur = rule(m)
        if cur != prev:
            found.append(m)
        prev = cur
    return found


def _job_boundaries(state, shape):
    if not state.member(shape):
        return None
    layer = state.get(shape)[0]
    dp = _comm_mode(shape) == "ag_rs"
    bounds = _boundaries(layer, BOUNDARY_MAX_M[shape], dp)
    tokens = sorted({m for b in bounds for m in (b - 1, b)})
    return _job_dp_check(state, tokens) if dp else _job_check(state, shape, tokens)


@pytest.mark.parametrize("shape", list(BOUNDARY_MAX_M))
def test_dispatch_boundaries(pool, shape):
    rows = _member_rows(pool.run("boundaries", shape=shape), shape)
    assert len({r["M"] for r in rows}) >= 4, rows
    _assert_cases(rows, shape)
    _assert_mid_quant(rows)


# --- 2.13 waits on peers: a late rank, a rank that skips a call, reset(), prepare()'s retry (and D.12: ag_rs) -------
# Why: the benchmark and the basic tests start every rank's fused kernels together and never time out. Here each fused
# kernel -- the sum in the Down decode kernel (decode_tp; TP4 8), sum_tp (DeepSeek-V4.1 TP4 64), tp_reduce (TP4 256),
# the sum streamed out of the streaming Down (TP4 1024) and of the prefill Down (TP2 4096, below ar.chunks' token
# chunks; TP2 8192 in token chunks with the one-shot SDMA sum, whose queue waits for the peer) -- waits for a rank
# that starts 0.5 s late (right sums, no error bits); with the wait bound cut to 50 ms, for a rank that skips the
# call: the others give up within the bound with their kernel's error bit (_timeout_bit), check_errors() raises once
# and clears it, the skipping rank's call after that is right or has its error bit too (not after sum_tp: an owner
# that gave up still publishes its sum, which the late rank reads without waiting -- sum_tp rule 3), and reset()
# (recreating the SDMA queues) restores right sums. prepare() resets every rank and warms up again when one rank's
# watchdog reports an error, and raises on every rank when it reports one again. ag_rs: the fused entry
# (a8w4_quant_ag_tp) before the decode exit (M_r 1) and tp_reduce's (256) the same way, every rank starting each call
# together: the others give up with the entry's error bit (quant_ag_tp.ERR_TIMEOUT; besides it only their exit's) and
# the skipping rank's call after that returns within the bound (its output unchecked: the others summed partials of
# its previous rows).
PEER_WAIT_CASES = (
    ("tp4", 8),
    ("ds_layer_tp4", 64),
    ("tp4", 256),
    ("tp4", 1024),
    ("tp2", 4096),
    ("tp2", 8192),
    ("ds_dp4", 1),
    ("ds_dp4", 256),
)


def _timeout_bit(kernels):
    """The error bit (ERR_TIMEOUT) of a wait that gave up in these fused kernels (_want's), by the whole label:
    sum_tp's for its kernel (a8w4_route_sum_tp[_rs]), decode_tp's for a Down decode kernel, else tp_reduce's
    (tp_reduce's kernels; down_tp sets tp_reduce's): the word "sum" is in other labels too (route_sum_tile,
    sum_tile, pair_sum)."""
    from aiter.ops.flydsl.kernels.mega_moe_tp_gfx942 import decode_tp, sum_tp, tp_reduce

    labels = set(kernels)
    if labels & {"a8w4_route_sum_tp", "a8w4_route_sum_tp_rs"}:
        return sum_tp.ERR_TIMEOUT
    if any("decode" in n.split("_") for n in labels):
        return decode_tp.ERR_TIMEOUT
    return tp_reduce.ERR_TIMEOUT


def _job_peer_wait(state, shape, M):
    from aiter.ops.flydsl import mega_moe_tp_gfx942 as mod
    from aiter.ops.flydsl.kernels.mega_moe_tp_gfx942 import quant_ag_tp, sum_tp

    op = _a8w4_op()
    if not state.member(shape):
        return None
    layer, raw, shared = state.get(shape)
    W, dev = SHAPES[shape]["world"], state.device
    dp = _comm_mode(shape) == "ag_rs"
    cpu = state.tp[W][1]
    laggard = state.rank == W - 1
    want = _want_case(layer, shape, M)

    def verified(step, g, late=None):
        # every rank starts the call together (ag_rs: every call; late: the laggard 0.5 s after the others)
        args, full = _batch(state, shape, M, g)
        if dp or late is not None:
            torch.cuda.synchronize(dev)
            dist.barrier(group=cpu)
            if late:
                time.sleep(0.5)
        y = layer.forward(*args)
        path = ">".join(layer.last_path)
        mq = _mid_quant()
        res = _verify_case(state, shape, raw, shared, full, y, mid_quant=mq)
        return dict(step=step, M=M, path=path, want=want, got=_got(path), **res)

    def raised(fn):
        try:
            fn()
        except RuntimeError as e:
            return str(e)
        return None

    rows = [verified("warm", 0)]
    res = {"exit_bit": _timeout_bit(want[1])}
    if dp:
        res["entry_bit"] = quant_ag_tp.ERR_TIMEOUT
    else:
        res["late_call_checked"] = res["exit_bit"] != sum_tp.ERR_TIMEOUT
    # a rank 0.5 s late, within the wait bound
    rows.append(verified("late", 1, late=laggard))
    res["late_bits"] = layer.poll_errors()
    # a rank that skips the call (wait bound 50 ms), then calls after the others gave up; its reference (collective,
    # so before the call) of the intermediate quantization the late call of this M recorded
    args, full = _batch(state, shape, M, 2)
    res["late_mid_quant"] = late_mq = rows[-1]["mid_quant"]
    ref = None if dp else _group_reference_mq(state, shape, raw, shared, full, late_mq)
    torch.cuda.synchronize(dev)
    dist.barrier(group=cpu)
    saved = mod.WAIT_S, mod.FIRST_WAIT_S, op.DEBUG_CHECKS
    mod.WAIT_S = mod.FIRST_WAIT_S = 0.05
    if dp:  # DEBUG_CHECKS' M_r check is a collective the skipping rank would not join
        op.DEBUG_CHECKS = False
    try:
        began = time.perf_counter()
        if not laggard:
            layer.forward(*args)
        torch.cuda.synchronize(dev)
        res["took"] = time.perf_counter() - began
        res["bits"] = layer.poll_errors()
        res["raised"] = raised(layer.check_errors)
        res["cleared"] = layer.poll_errors()
        dist.barrier(group=cpu)
        if laggard and dp:
            began = time.perf_counter()
            layer.forward(*args)
            torch.cuda.synchronize(dev)
            res["took"] = time.perf_counter() - began
        elif laggard:
            y = layer.forward(*args)
            res["skip_mid_quant"] = _mid_quant()
            res["skip_ok"] = check(y, ref)["ok"]
            res["skip_bits"] = layer.poll_errors()
            res["skip_raised"] = raised(layer.check_errors)
    finally:
        mod.WAIT_S, mod.FIRST_WAIT_S, op.DEBUG_CHECKS = saved
    layer.reset()
    rows += [verified("reset", g) for g in (0, 3)]
    res["reset_bits"] = layer.poll_errors()
    if dp:
        return dict(res, rows=rows)
    # prepare(): one rank's watchdog reports an error (the warmup itself runs clean: a real sticky bit would make that
    # rank's waits give up early) once -> every rank resets and warms up again; twice -> RuntimeError on every rank
    local = -(-M // W)

    def failing(times):
        left = [times]

        def poll():
            left[0] -= 1
            return 1 if left[0] >= 0 else type(layer).poll_errors(layer)

        return poll

    for name, times in (("retry", 1), ("stuck", 2)):
        if laggard:
            layer.poll_errors = failing(times)
        try:
            res[name] = raised(lambda: layer.prepare([local]))
        finally:
            if laggard:
                del layer.poll_errors
        res[f"{name}_bits"] = layer.poll_errors()
    layer.reset()
    rows.append(verified("after prepare", 1))
    res["final_bits"] = layer.poll_errors()
    return dict(res, rows=rows)


@pytest.mark.parametrize(
    "shape,M", PEER_WAIT_CASES, ids=[f"{s}_m{m}" for s, m in PEER_WAIT_CASES]
)
def test_peer_waits_and_timeouts(pool, shape, M):
    W = SHAPES[shape]["world"]
    dp = _comm_mode(shape) == "ag_rs"
    for rank, res in enumerate(pool.run("peer_wait", shape=shape, M=M)):
        if rank >= W:
            assert res is None
            continue
        rows = [dict(r, rank=rank) for r in res["rows"]]
        _assert_cases(rows, shape)
        assert rows[0]["want"][1], f"{shape} M={M} fuses no communication: {rows[0]}"
        assert res["late_bits"] == 0, f"rank {rank}: error bits after a late peer {res}"
        assert res["cleared"] == res["reset_bits"] == 0, res
        if dp:  # the fused entry first; every rank's call returns within the bound
            assert rows[0]["got"][1][0] == "a8w4_quant_ag_tp", rows[0]
            assert res["took"] < 5.0, res
        if (
            rank == W - 1
        ):  # skipped; ar: its late call is right or flagged (not sum_tp's)
            assert res["bits"] == 0 and res["raised"] is None, res
            if not dp:
                assert (
                    res["skip_ok"] or res["skip_bits"] or not res["late_call_checked"]
                ), res
                assert (res["skip_raised"] is not None) == bool(res["skip_bits"]), res
                # graded against the reference of the mode it recorded
                assert res["skip_mid_quant"] == res["late_mid_quant"], res
        elif dp:  # the entry's bit; besides it only the exit's
            either = res["entry_bit"] | res["exit_bit"]
            assert res["bits"] & res["entry_bit"] and not res["bits"] & ~either, res
            assert res["raised"] and "gave up" in res["raised"], res
        else:
            assert res["bits"] == res["exit_bit"] and res["took"] < 5.0, res
            assert res["raised"] and "gave up" in res["raised"], res
        if not dp:
            assert (
                res["retry"] is None and res["retry_bits"] == res["stuck_bits"] == 0
            ), res
            assert res["stuck"] and "timed out" in res["stuck"], res
            assert res["final_bits"] == 0, res


# --- 2.14 TP2's token chunks ----------------------------------------------------------------------------------------
# Why: the benchmark takes TP2's token chunks (ar.chunks) at multiples of 8192 rows only and always chunked; 2.12
# tests the first chunked M. Here M 8192 and 9999 (its split rounded to a tile: chunks of 7792 and 2207 tokens; only
# the first chunk's Gate/Up persistent, moe_op._prefill_chunks) and 32768 (both chunks' Gate/Up persistent) take
# the rules' path (one one-shot Down per chunk, then the sum of both ranks' partials) with right sums, and each is
# bitwise the same as the path without chunks (ar.chunks None: the rules' path then, one prefill Down whose owners
# sum and the gather of their rows), as itself again after that path (the modes share down_tp's flags, epochs and
# block counters) and after reset() (the SDMA queues recreated), with no error bits.
CHUNK_TOKENS = (8192, 9999, 32768)


def _job_chunks(state):
    from aiter.ops.flydsl import mega_moe_tp_gfx942 as mod

    shape = "tp2"
    if not state.member(shape):
        return None
    layer, raw, shared = state.get(shape)
    rows = []
    for M in CHUNK_TOKENS:
        inputs = state.inputs(shape, M, 1)
        want = _want(layer, M)
        y = layer.forward(*inputs).clone()
        path = ">".join(layer.last_path)
        mq = _mid_quant()
        with _set_tune(mod, None, ar_chunks=None):
            plain_want = _want(layer, M)
            plain = layer.forward(*inputs).clone()
            plain_path = ">".join(layer.last_path)
            plain_mq = _mid_quant()
        again = layer.forward(*inputs).clone()
        err = layer.poll_errors()  # the calls before reset(), which clears the bits
        layer.reset()
        after = layer.forward(*inputs)
        rows.append(
            dict(
                M=M,
                path=path,
                err=err,
                want=want,
                got=_got(path),
                plain=_got(plain_path),
                plain_want=plain_want,
                plain_mid_quant=plain_mq,
                same=all(torch.equal(y, t) for t in (plain, again, after)),
                bits=layer.poll_errors(),
                **_verify(state, shape, raw, shared, inputs, y, mid_quant=mq),
            )
        )
    return rows


def test_tp2_token_chunks(pool):
    rows = _member_rows(pool.run("chunks"), "tp2")
    _assert_verified(rows)
    _assert_paths(rows, SHAPES["tp2"]["shared"])
    for r in rows:
        assert len(r["got"][1]) > len(r["plain"][1]) == 2, f"not chunked: {r}"
        # the path without chunks: the rules' with ar.chunks None, one prefill Down_tp and its gather
        assert _on_rules(r["plain"], r["plain_want"]), f"chunked without chunks: {r}"
        assert len(r["plain_want"][1]) == 2, r
        # the same intermediate quantization with chunks and without (and so the same bits)
        assert r["plain_mid_quant"] == r["mid_quant"], r
        assert r["same"] and r["bits"] == 0, r


# --- 2.15 the shared expert's decode modes (and D.14: the ag_rs mode's) -------------------------------------------
# Why: a decode batch with a shared expert takes one of three modes (moe_op._moe_shared): the mixed decode (routed +
# shared in two kernels), in a TP layer past its work limit the mixed Gate/Up, the intermediate quantized per row and
# the slot-pair Down that computes the shared expert in one more wave (pair, up to DECODE_SHARED_PAIR_TP_MAX_M
# tokens), else the shared expert folded into the slot-pair Down with its GEMMs on a side stream (fold). The basic
# tests and 2.12's boundaries tell the modes apart by the Down kernel's label alone (pair _pq_mixed_tp, fold
# _pq_shared_tp) on Gaussian routing, and the benchmark only times them. Here the batches of _shared_mode_tokens --
# every M on both sides of a mode change on the layer's decode tier (_shared_mode, from the op's rules and the layer's
# decode_max_m; with DeepSeek-V4.1 TP4's limit at 6: 3 / 4, its MTP layer 6, all mixed; ag_rs of world * M_r
# rows: M_r 1, pair) and the last M of a mode that changes nowhere on it (a tier of one mode) -- run on Gaussian
# routing and on routing with a padding token (-1 everywhere: output 0), a masked first route (its shared expert
# dropped too), a masked shared column and masked middle routes (ag_rs: rank 1's last row padding, rank 0's first
# route, rank 2's shared column and rank 3's middle routes masked, each M_r twice: the same bits), against the FP32
# reference and the rules; its steps must be the mode's (SHARED_MODE_STEPS: mixed and pair without the side stream,
# only pair with the row quantization, fold with it), and the modes run must be the ones the rules give the tier (no
# mode is required: a lower tier limit leaves fewer).
SHARED_MODE_SHAPES = ("ds_layer_tp4", "mtp_layer_tp4", "ds_dp4")
# mode -> (steps the path has, steps it has not)
SHARED_MODE_STEPS = {
    "mixed": ((MIX, "shared_mixed"), ("shared_fork", "a8w4_row_quant_decode")),
    "pair": (
        (MIX, "a8w4_row_quant_decode", "shared_mixed"),
        ("shared_fork", "shared_fold_gemm_gateup", "shared_fold_gemm_down"),
    ),
    "fold": (
        ("shared_fork", "shared_fold_gemm_gateup", "shared_fold_gemm_down"),
        (MIX, "shared_mixed"),
    ),
}


def _shared_mode(layer, M):
    """The mode the op's rules (moe_op._moe_shared) give an M-row decode batch of a layer with a shared expert:
    "mixed", "pair" or "fold"."""
    op = _a8w4_op()
    w, topk = layer._weights, layer.cfg.topk
    dmax = layer._decode_tier_max_m()
    if op._mixed_decode(M, w, topk, dmax):
        return "mixed"
    hooks = op._TPHooks(decode_down=layer._decode_fuses(M) or None, decode_max_m=dmax)
    if op._mixed_pair_decode(M, w, topk, hooks):
        return "pair"
    return "fold"


def _shared_mode_tokens(layer, dp=False):
    """The batch sizes (dp: M_r, of world * M_r rows) to run on the decode tier, each with the mode _shared_mode
    gives it -- both sides of each change of mode, and the last batch of a mode that changes nowhere (a tier of one
    mode), so that every mode of the tier runs -- and the modes it gives the whole tier: ({M: mode}, modes).
    """
    per = layer.cfg.world_size if dp else 1
    last = layer._decode_tier_max_m() // per
    modes = {m: _shared_mode(layer, m * per) for m in range(1, last + 1)}
    tokens = {
        m for i in range(2, last + 1) if modes[i] != modes[i - 1] for m in (i - 1, i)
    }
    for mode in set(modes.values()) - {modes[m] for m in tokens}:
        tokens.add(max(m for m, got in modes.items() if got == mode))
    return {m: modes[m] for m in sorted(tokens)}, sorted(set(modes.values()))


def _pad_routing(ids):
    """A copy of ids with the last token padding, the first one's first route, the middle one's shared column (the
    last) and the second one's middle routes masked (-1)."""
    ids = ids.clone()
    M = ids.shape[0]
    ids[0, 0] = -1
    ids[M // 2, -1] = -1
    if M > 2:
        ids[1, 2:4] = -1
    ids[-1] = -1
    return ids


def _dp_pad_routing(ids, m):
    """A copy of a whole batch's ids (ag_rs, M_r = m) with rank 1's last row padding, rank 0's first route, rank 2's
    shared column and rank 3's middle routes masked (-1), and the padding rows' mask."""
    ids = ids.clone()
    pad = torch.zeros(ids.shape[0], dtype=torch.bool, device=ids.device)
    pad[2 * m - 1] = True
    ids[0, 0] = -1
    ids[2 * m, -1] = -1
    ids[3 * m, 2:4] = -1
    ids[pad] = -1
    return ids, pad


def _job_shared_modes(state, shape):
    if not state.member(shape):
        return None
    layer, raw, shared = state.get(shape)
    dp = _comm_mode(shape) == "ag_rs"
    tokens, tier_modes = _shared_mode_tokens(layer, dp)

    def padded_routing(ids, M):
        """(the routing with its padding and masked routes, the padding rows' mask)"""
        if dp:
            return _dp_pad_routing(ids, M)
        pad = torch.zeros(ids.shape[0], dtype=torch.bool, device=ids.device)
        pad[-1] = True
        return _pad_routing(ids), pad

    rows = []
    for M, mode in tokens.items():
        x, tw, ids = _batch(state, shape, M, 2)[1]
        for padded in (False, True):
            ids_m, pad = padded_routing(ids, M) if padded else (ids, None)
            full = (x, tw, ids_m)
            args = _local_rows(state, shape, full)
            y = layer.forward(*args).clone()
            path = ">".join(layer.last_path)
            mq = _mid_quant()
            again = layer.forward(*args) if dp else None
            row = {
                "M": M,
                "padded": padded,
                "mode": mode,
                "tier_modes": tier_modes,
                "path": path,
                "err": layer.poll_errors(),
                "want": _want_case(layer, shape, M),
                "got": _got(path),
            }
            if dp:
                row["repeatable"] = torch.equal(y, again)
            mine = _local_rows(state, shape, (pad,))[0] if padded else None
            row["pad_zero"] = not padded or bool((y[mine] == 0).all())
            res = _verify_case(state, shape, raw, shared, full, y, mid_quant=mq)
            rows.append(dict(row, **res))
    return rows


def _assert_tier_modes(rows):
    """Rows ran, and their modes are the ones the rules give the decode tier (_shared_mode_tokens), every one."""
    tiers = {tuple(r["tier_modes"]) for r in rows}
    assert len(tiers) == 1, f"no rows, or the ranks' tiers differ: {tiers}"
    (tier,) = tiers
    ran = {r["mode"] for r in rows}
    assert ran == set(tier), f"modes run {sorted(ran)}, the tier's {tier}:\n{rows}"


def _assert_mode_steps(rows):
    """Every row's path has its mode's steps (SHARED_MODE_STEPS) and its padding rows are 0."""
    bad = []
    for r in rows:
        steps = set(r["path"].split(">"))
        need, never = SHARED_MODE_STEPS[r["mode"]]
        if not (set(need) <= steps and not steps & set(never) and r["pad_zero"]):
            bad.append(r)
    assert not bad, "steps off the mode:\n" + "\n".join(map(str, bad))


@pytest.mark.parametrize("shape", SHARED_MODE_SHAPES)
def test_shared_decode_modes(pool, shape):
    rows = _member_rows(pool.run("shared_modes", shape=shape), shape)
    _assert_tier_modes(rows)
    _assert_cases(rows, shape)
    _assert_mode_steps(rows)


# --- 2.16 this layer's kernel options (and D.15: the ag_rs mode's) ------------------------------------------------
# Why: the TP layer gives the op kernel options through its hooks that change no kernel name: the streaming Down's
# delta dwords issued two block pairs ahead (TUNE's stream_pipe) and its slim LDS of 32-row shared blocks (stream_slim;
# DeepSeek-V4.1 K 576, Qwen TP2 K 320), the prefill Down_tp's column widths and prologue (ar.prefill_tune's CW / PG;
# ag_rs dp.prefill_tune's by batch, PG up to M_r 2048), the folded shared expert's GEMM tiles (SHARED_GEMM) and Qwen
# TP4's zero padding skipped (UNPAD_I: I 160 of 192). The basic tests and the benchmark check only the tolerance and
# the kernel names, and none of these tables' first batches lies between two of their M on both sides (ag_rs: at
# other M_r, of world * M_r rows). Here each M runs twice on the same inputs, with the options (each launcher's option
# recorded: _option_probes) and with all of them off (_options_off, the kernels without them): the options where the
# tables give them (OPTION_TOKENS) and on both sides of each table's first batch (_option_edges; ag_rs also of
# dp.prefill_tune's PG limit), none off, the same bits off (the padded intermediate's
# zeros add nothing to the decode Down; DeepSeek-V4.1's streaming Down writes route rows, OPTION_ROUTES; the atomic
# streaming Down of Qwen TP2 / TP4 adds in a varying order: within the tolerance there, Qwen TP2's SLIM at K 320
# included), both against the FP32 reference, no error bits; I % 64 == 0 never skips padding; the op's entry with
# default hooks (OPTION_SINGLE: _TPHooks(), the single-GPU op's path) takes none of them.
OPTION_TOKENS = {
    # M -> options besides the padding's: the op's streaming Down with sum_tp (bm16, bm32), the summed streaming Down
    # (bm32; this layer's rule reads the activations from LDS at K % 256 == 0 only, so at K 576 SLIM does) and the
    # prefill Down_tp
    "ds_layer_tp4": {
        256: {"pipe"},
        1024: {"pipe", "slim"},
        1280: {"pipe", "slim"},
        1600: {"cw", "pg"},
    },
    "tp2": {1024: {"slim"}},
    # the decode tier, the streaming tier from bm16 (the op's atomic Down) to bm64; bm32 (640): the light Gate/Up and
    # a8w4_row_quant_fp8 (STREAM_UNPAD_QUANT_MIN_BM)
    "tp4": dict.fromkeys((*range(1, 11), 16, 512, 640, 1536), frozenset()),
    # M_r -> options: the op's streaming Down (sum_tp, tp_reduce) and the prefill Down_tp
    "ds_dp4": {64: {"pipe"}, 256: {"pipe", "slim"}, 400: {"cw", "pg"}},
}
# the shapes whose streaming Down writes route rows (the layer's STREAM_ROUTES_MIN_I): the same bits off at every tier
OPTION_ROUTES = ("ds_layer_tp4", "ds_dp4")
OPTION_SINGLE = {"ds_layer_tp4": (1280, 16384), "tp4": (8, 256), "tp2": (1024,)}
# the options whose first batches the shapes run on both sides (_option_edges)
OPTION_EDGES = {"ds_layer_tp4": {"sg1152"}, "ds_dp4": {"sg1152", "pg"}}
PAD_MARKS = ("unpad", "k_real")


def _option_probes(marks):
    """A context in which the launchers and helpers that take the hooks' options add to ``marks`` the ones a forward
    takes: "pipe", "slim" (as compiled: shared 32-row blocks), "cw", "pg", f"sg{N}" (SHARED_GEMM's tile for a GEMM of
    N columns), f"unpad{I}" and f"k_real{I}"."""
    import contextlib

    from aiter.ops.flydsl import mega_moe_tp_gfx942 as tp
    from aiter.ops.flydsl.kernels.mega_moe_tp_gfx942 import decode_tp, down_tp

    op = _a8w4_op()
    real = {
        (op, "_stream_down_kernel"): op._stream_down_kernel,
        (down_tp, "compile_down_stream_tp"): down_tp.compile_down_stream_tp,
        (down_tp, "compile_down_tp"): down_tp.compile_down_tp,
        (decode_tp, "compile_down_decode_tp"): decode_tp.compile_down_decode_tp,
        (op, "_shared_gemm"): op._shared_gemm,
        (op, "_unpad_inter"): op._unpad_inter,
    }

    def note(pipe=False, slim=False, k_real=None):
        marks.update(
            [m for m, on in (("pipe", pipe), ("slim", slim)) if on]
            + ([f"k_real{k_real}"] if k_real else [])
        )

    def stream_down(N, K, topk, block_m, *a, **kw):
        note(
            kw.get("pipe", False),
            kw.get("slim", False)
            and block_m == 32
            and op._stream_down_shared(N, K, block_m),
            kw.get("k_real"),
        )
        return real[op, "_stream_down_kernel"](N, K, topk, block_m, *a, **kw)

    def stream_down_tp(**kw):
        # slim: activations from LDS where this layer's own rule for the block's tile (SLIM off) holds them in VGPRs:
        # its derivation (_stream_down_tp_params, the single-GPU op's with this layer's overrides; its values:
        # test_stream_down_tp_params)
        K, bm = kw["K"], kw["BLOCK_M"]
        lds = tp._stream_down_tp_params(kw["N"], K, bm, slim=False)["LDS_ACTS"]
        note(kw.get("PIPE"), kw["LDS_ACTS"] and not lds, kw.get("K_REAL"))
        return real[down_tp, "compile_down_stream_tp"](**kw)

    def down_prefill_tp(**kw):
        marks.update(m for m, on in (("cw", kw["tp"].CW), ("pg", kw["tp"].PG)) if on)
        return real[down_tp, "compile_down_tp"](**kw)

    def down_decode_tp(**kw):
        note(k_real=kw.get("K_REAL"))
        return real[decode_tp, "compile_down_decode_tp"](**kw)

    def shared_gemm(xq, wq, x_scale, w_scale, out, chunk=None, pick=None):
        if pick is not None and pick(xq.shape[0], wq.shape[0], xq.shape[1]):
            marks.add(f"sg{wq.shape[0]}")
        return real[op, "_shared_gemm"](xq, wq, x_scale, w_scale, out, chunk, pick)

    def unpad(weight, hooks):
        inter = real[op, "_unpad_inter"](weight, hooks)
        if inter is not None:
            marks.add(f"unpad{inter}")
        return inter

    probes = (stream_down, stream_down_tp, down_prefill_tp, down_decode_tp)
    probes += (shared_gemm, unpad)

    @contextlib.contextmanager
    def ctx():
        try:
            for (mod, name), probe in zip(real, probes):
                setattr(mod, name, probe)
            yield marks
        finally:
            for (mod, name), fn in real.items():
                setattr(mod, name, fn)

    return ctx()


def _options_off():
    """A context with the layer's options of _option_probes off (_set_tune, every shape): stream_pipe, stream_slim,
    the prefill Down_tp's CW and PG (ar_prefill_tune), dp_prefill_tune, shared_gemm (SHARED_GEMM) and unpad
    (UNPAD_I)."""
    from aiter.ops.flydsl import mega_moe_tp_gfx942 as mod

    return _set_tune(
        mod,
        None,
        stream_pipe=False,
        stream_slim=False,
        ar_prefill_tune=lambda v: _strip_fields(v, ("CW", "PG")),
        dp_prefill_tune=None,
        shared_gemm={},
        unpad=False,
    )


def _ceil_div(a, b):
    return -(-a // b)


def _option_edges(layer, dp=False):
    """(option, M without it, M with it; dp: M_r) at the first batch of each entry of SHARED_GEMM for this layer's
    GEMMs and, dp, where dp.prefill_tune's PG changes."""
    from aiter.ops.flydsl import mega_moe_tp_gfx942 as mod

    w, cfg = layer._weights, layer.cfg
    tune = _get_tune(mod, (cfg.world_size, w.hidden))
    per = cfg.world_size if dp else 1
    edges = []
    for wq in (w.shared_w1, w.shared_w2) if layer._shared else ():
        for m, _ in tune["shared_gemm"].get(tuple(wq.shape), ()):
            first = _ceil_div(m, per)
            edges.append((f"sg{wq.shape[0]}", first - 1, first))
    spec = (tune["dp_prefill_tune"] or ()) if dp else ()
    for (up_to, a), (_, b) in itertools.pairwise(spec):
        if bool(a.get("PG")) != bool(b.get("PG")):
            last = up_to // per
            edges.append(
                ("pg", last, last + 1) if b.get("PG") else ("pg", last + 1, last)
            )
    return edges


def _job_tp_options(state, shape):
    op = _a8w4_op()
    if not state.member(shape):
        return None
    layer, raw, shared = state.get(shape)
    dp = _comm_mode(shape) == "ag_rs"
    group, w = state.tp[SHAPES[shape]["world"]][0], layer._weights
    edges = _option_edges(layer, dp)
    tokens = set(OPTION_TOKENS[shape]) | {m for _, a, b in edges for m in (a, b)}
    rows = [{"kind": "edges", "edges": edges}]
    for M in sorted(tokens):
        args, full = _batch(state, shape, M, 3)
        on, off = set(), set()
        layer._seen.clear()  # a first call's wait bound: either run may compile
        with _option_probes(on):
            y = layer.forward(*args).clone()
        path = ">".join(layer.last_path)
        mq = _mid_quant()
        want = _want_case(layer, shape, M)
        layer._seen.clear()
        with _options_off(), _option_probes(off):
            y_off = layer.forward(*args)
        path_off = ">".join(layer.last_path)
        mq_off = _mid_quant()
        # the references of the modes the two calls recorded (one when they agree)
        refs = {
            m: _group_reference_mq(state, shape, raw, shared, full, m)
            for m in dict.fromkeys((mq, mq_off))
        }
        if dp:  # this rank's rows
            refs = {
                m: t[state.rank * M : (state.rank + 1) * M] for m, t in refs.items()
            }
        row = {
            "kind": "case",
            "M": M,
            "path": path,
            "path_off": path_off,
            "want": want,
            "got": _got(path),
            "on": sorted(on),
            "off": sorted(off),
            "mid_quant": mq,
            "mid_quant_off": mq_off,
            "same": torch.equal(y, y_off),
            "ok_off": check(y_off, refs[mq_off])["ok"],
        }
        if not dp:  # (ag_rs: every rank's own rows)
            row["identical"] = _identical(y, group)
        row["inputs_identical"] = all(_identical(t, group) for t in full)
        rows.append(dict(row, **check(y, refs[mq])))
    for M in OPTION_SINGLE.get(shape, ()):
        x, tw, ids = state.inputs(shape, M, 3)
        marks = set()
        with _option_probes(marks):
            op._flydsl_moe_a8w4_ptpc_tp(
                x,
                w,
                tw.float().contiguous(),
                ids.int().contiguous(),
                output=torch.empty_like(x),
                swiglu_limit=layer._limit,
                hooks=op._TPHooks(),
            )
        rows.append({"kind": "single", "M": M, "marks": sorted(marks)})
    torch.cuda.synchronize(state.device)
    padded = w.inter if w.inter < w.inter_padded else None
    rows.append({"kind": "end", "bits": layer.poll_errors(), "padded": padded})
    return rows


def _assert_options(cases, tokens, edges, padded, same_tiers):
    """The options of _job_tp_options' cases: those of ``tokens`` (the padding's aside) and of ``edges``, the
    padding's (``padded``: the real I, else none), none off; the same bits off on ``same_tiers`` (None: every tier),
    within the tolerance off."""
    by_m = {(r["rank"], r["M"]): r for r in cases}
    pads = {f"{p}{padded}" for p in PAD_MARKS} if padded else set()
    bad = []
    for r in cases:
        on = set(r["on"])
        rest = {m for m in on if not m.startswith(PAD_MARKS)}
        same = r["same"] or (same_tiers is not None and r["got"][0] not in same_tiers)
        if (
            r["off"]
            or not r["ok_off"]
            or not same
            or on - rest != pads
            or (r["M"] in tokens and rest != tokens[r["M"]])
        ):
            bad.append(r)
    for rank in sorted({r["rank"] for r in cases}):
        for opt, without, with_ in edges:
            a, b = by_m[rank, without], by_m[rank, with_]
            if opt in a["on"] or opt not in b["on"]:
                bad.append({"edge": (opt, without, with_), "rows": (a, b)})
    assert not bad, "options off the tables:\n" + "\n".join(map(str, bad))


@pytest.mark.parametrize("shape", list(OPTION_TOKENS))
def test_tp_options(pool, shape):
    rows = _member_rows(pool.run("tp_options", timeout=1800, shape=shape), shape)
    cases = [r for r in rows if r["kind"] == "case"]
    end = [r for r in rows if r["kind"] == "end"]
    _assert_no_timeouts(end)
    _assert_cases(cases, shape)
    edges = next(r["edges"] for r in rows if r["kind"] == "edges")
    padded = end[0]["padded"]
    assert len(end) == SHAPES[shape]["world"], end
    assert all(r["bits"] == 0 for r in end), end
    assert (padded is not None) == (SHAPES[shape]["I"] % 64 != 0), end
    # Qwen's atomic streaming Down: within the tolerance only (the decode tier: the same bits)
    tiers = None if shape in OPTION_ROUTES else ("decode",)
    _assert_options(cases, OPTION_TOKENS[shape], edges, padded, tiers)
    if shape in OPTION_EDGES:
        assert {e[0] for e in edges} == OPTION_EDGES[shape], edges
    if padded:
        # blocks of 32: the light Gate/Up and the row quantization, the fused one with the padding
        r = next(r for r in cases if r["M"] == 640)
        assert gateup_tier(r["path"]) == ST32 and gateup_tier(r["path_off"]) == ST32Q, r
        assert "a8w4_row_quant_fp8" in r["path"].split(">"), r
    single = [r for r in rows if r["kind"] == "single"]
    assert len(single) == SHAPES[shape]["world"] * len(
        OPTION_SINGLE.get(shape, ())
    ), single
    assert not any(r["marks"] for r in single), single


# Why: the streamed Down_tp's tile options (SHARE, PREFETCH, W_AUX, LDS_ACTS) change neither a kernel name nor the
# bits, so the basic tests and the benchmark would pass with other ones, and the probe above takes this layer's
# derivation (_stream_down_tp_params) as its baseline. Here (CPU only) the derivation at the hidden size and padded I
# of the layers with a streamed Down_tp, blocks of 16 / 32 / 64, SLIM off and on: SHARE, PREFETCH and W_AUX are the
# single-GPU op's (moe_op._stream_down_params, the rows' table never in LDS) and there are no other options (four
# waves: not the op's eight-wave tile, STREAM_TP_EIGHT), LDS_ACTS is this layer's rule (blocks of 32 at K % 256 == 0,
# or SLIM on a shared tile), which on purpose holds the activations in VGPRs where the op's reads them from LDS
# (STREAM_TP_OWN_LDS).
STREAM_TP_SHAPES = ("tp2", "tp4", "ds_layer_tp4")
# (K, block_m) of the op's eight-wave tile: blocks of 64 from K 512 on
STREAM_TP_EIGHT = {(576, 64)}
# (K, block_m, SLIM) where the op reads the activations from LDS and this layer does not: Qwen TP4's K 192 and
# DeepSeek-V4.1's K 576 (with SLIM on a shared tile of 32 both read them from LDS)
STREAM_TP_OWN_LDS = {
    (192, 32, False),
    (192, 64, False),
    (192, 64, True),
    (576, 32, False),
    (576, 64, False),
    (576, 64, True),
}


def test_stream_down_tp_params():
    from aiter.ops.flydsl import mega_moe_tp_gfx942 as tp

    op = _a8w4_op()
    eight, own = set(), set()
    for shape in STREAM_TP_SHAPES:
        N, K = SHAPES[shape]["H"], _ceil_div(SHAPES[shape]["I"], 64) * 64
        for bm, slim in itertools.product((16, 32, 64), (False, True)):
            ref = op._stream_down_params(N, K, bm, slim=slim)
            got = tp._stream_down_tp_params(N, K, bm, slim)
            case = (shape, bm, slim, got, ref)
            assert set(got) == {"SHARE", "PREFETCH", "W_AUX", "LDS_ACTS"}, case
            assert got["SHARE"] == ref["shared"], case
            assert got["PREFETCH"] == ref["PREFETCH"], case
            assert got["W_AUX"] == ref["W_AUX"], case
            lds = bool(op.STREAM_DOWN_LDS_ACTS) and K % 256 == 0
            assert got["LDS_ACTS"] == (
                bm == 32 and ((slim and got["SHARE"]) or lds)
            ), case
            if ref["eight"]:
                eight.add((K, bm))
            if ref["LDS_ACTS"] != got["LDS_ACTS"]:
                own.add((K, bm, slim))
    assert eight == STREAM_TP_EIGHT, eight
    assert own == STREAM_TP_OWN_LDS, own


# --- 2.17 the fused kernels' spec and name checks (CPU only) --------------------------------------------------------
# Why: only valid column widths (ar.prefill_tune's CW) reach the kernels the other tests run. down_tp.DownTP rejects
# widths that do not tile H in NSPLIT blocks of 512 columns or that come with the one-shot Down (OS) or the copying
# owners (COPY), the gather of the one-shot Downs (TP2's token chunks) and the streaming Down_tp reject any widths.
def test_column_width_checks():
    import dataclasses

    from aiter.ops.flydsl.kernels.mega_moe_tp_gfx942 import down_tp

    spec = down_tp.DownTP(
        WORLD=4, H=5120, TOPK=7, TT=4, NSPLIT=5, NX=32, NY=16, CW=(3, 3, 2, 1, 1)
    )
    assert spec.CW == (3, 3, 2, 1, 1)
    for bad in (
        {"CW": (3, 3, 2, 2)},
        {"CW": (3, 3, 2, 1, 2)},
        {"CW": (4, 3, 2, 1, 0)},
        {"OS": 1},
        {"COPY": 1},
    ):
        with pytest.raises(AssertionError):
            dataclasses.replace(spec, **bad)
    with pytest.raises(AssertionError):
        down_tp.compile_tp_gather(
            WORLD=2, H=2560, TT=8, NSPLIT=5, OS=1, CW=(1, 1, 1, 1, 1)
        )
    with pytest.raises(AssertionError):
        down_tp.compile_down_stream_tp(
            N=5120,
            K=576,
            TOPK=6,
            BLOCK_M=32,
            E=384,
            ATOMIC=False,
            R=8,
            SHARE=True,
            PREFETCH=2,
            LDS_ACTS=False,
            W_AUX=0,
            tp=spec,
        )


# Why: the layer's tables give every block of a DownTP reduce workgroups and the last block its own counts (NXT / NYT;
# 0 no longer stands for NX / NY), the fused kernels two or four ranks (TP8 is not fused) and the streaming Down_tp
# none of the prefill Down's PRO / LAS / WPE, so no other test builds the specs that must fail: DownTP rejects NXT 0,
# NYT 0 with owner workgroups in the other blocks and eight ranks, the streaming Down_tp PRO, LAS and WPE (the same
# spec without them builds its launcher); tp_reduce.tp_name, which names every TP kernel, rejects names without the
# word "tp" (the path checks' mark of a fused kernel) and destinations other than "ar" / "dp".
def test_spec_and_name_checks():
    import dataclasses

    from aiter.ops.flydsl.kernels.mega_moe_tp_gfx942 import down_tp, tp_reduce

    spec = down_tp.DownTP(WORLD=4, H=5120, TOPK=7, TT=4, NSPLIT=5, NX=32, NY=16)
    for bad in ({"NXT": 0}, {"NYT": 0}, {"WORLD": 8}):
        with pytest.raises(AssertionError):
            dataclasses.replace(spec, **bad)
    stream = {
        "N": 5120,
        "K": 576,
        "TOPK": 6,
        "BLOCK_M": 32,
        "E": 384,
        "ATOMIC": False,
        "R": 8,
        "SHARE": True,
        "PREFETCH": 2,
        "LDS_ACTS": False,
        "W_AUX": 0,
    }
    assert down_tp.compile_down_stream_tp(**stream, tp=spec) is not None
    for field, value in (("PRO", 1), ("LAS", 1), ("WPE", 2)):
        with pytest.raises(AssertionError):
            down_tp.compile_down_stream_tp(
                **stream, tp=dataclasses.replace(spec, **{field: value})
            )
    assert (
        tp_reduce.tp_name("a8w4_route_sum_tile_tp", "dp") == "a8w4_route_sum_tile_tp_rs"
    )
    for base, dest in (("a8w4_route_sum", "ar"), ("a8w4_route_sum_tp", "ar2")):
        with pytest.raises(AssertionError):
            tp_reduce.tp_name(base, dest)


# --- 2.18 the prefill Down_tp's route-row arithmetic (DownTP.RTA / XS; and D.16: the ag_rs mode's) ----------------
# Why: RTA (route rows rounded to BF16 to nearest, ties away) and XS (the reduce workgroups apply the route rows' row
# scales) change no kernel name, and the basic tests and the benchmark run the prefill Down_tp with ar.prefill's
# fields only, against the FP32 reference's tolerance: they would pass with both off, ignored by the kernel, or with
# dp.prefill_fields' XS (ag_rs only) taken by an ar layer. Per case one prefill batch, twice with the tables' fields
# and twice with RTA / XS off (_route_rows_off), on the same inputs: the fields the Down is compiled with
# (ROUTE_ROWS: RTA and XS for Qwen, RTA alone for DeepSeek-V4.1 TP4, where XS costs one wave per SIMD; none off),
# other bits than off, both against the FP32 reference and bitwise the same on every rank and twice, the precision
# of the fields within ROUTE_ROWS_SLACK of off's, no error bits. ag_rs, where dp.prefill_fields adds XS to DeepSeek-V4.1
# TP4's RTA and the tokens' home ranks own the sums (OWN_HOME): M_r 1024 of ds_dp4 and of the tp4 layer in the ag_rs
# mode (its weights, a layer of its own; no other test runs a Qwen layer in that mode), RTA and XS on (both shapes),
# against this rank's rows of the FP32 reference and the same bits twice.
ROUTE_ROWS = {
    # case: (comm_mode, shape, M (ag_rs: M_r), the (RTA, XS) the prefill Down_tp takes)
    "tp2": ("ar", "tp2", 4096, (1, 1)),
    "tp4": ("ar", "tp4", 4096, (1, 1)),
    "ds_layer_tp4": ("ar", "ds_layer_tp4", 2048, (1, 0)),
    "ds_dp4": ("ag_rs", "ds_dp4", 1024, (1, 1)),
    "tp4_ag_rs": ("ag_rs", "tp4", 1024, (1, 1)),
}
# calc_diff at most this factor of off's; err_ratio at most off's plus this (0.39 percentage points)
ROUTE_ROWS_SLACK = (1.05, 2.0**-8)


def _route_rows_off():
    """A context with RTA and XS dropped from ar_prefill's fields and dp_prefill_fields empty, every shape
    (_set_tune)."""
    from aiter.ops.flydsl import mega_moe_tp_gfx942 as mod

    return _set_tune(
        mod,
        None,
        ar_prefill=lambda v: _strip_fields(v, ("RTA", "XS")),
        dp_prefill_fields={},
    )


def _route_row_runs(layer, args, ref_of):
    """Two calls of ``layer`` on ``args`` with the tables' fields ("on") and two with _route_rows_off ("off"): per
    variant a row (the (RTA, XS) of every prefill Down_tp compiled, the path, the check of the first call against
    ``ref_of`` of the intermediate quantization it recorded (_mid_quant; collective), the same bits twice, other bits
    than the other variant) and its first output.
    """
    import contextlib

    from aiter.ops.flydsl.kernels.mega_moe_tp_gfx942 import down_tp

    real, specs, outs, rows = down_tp.compile_down_tp, [], {}, []

    def probe(**kw):
        specs.append(kw["tp"])
        return real(**kw)

    for variant in ("on", "off"):
        specs.clear()
        layer._seen.clear()  # a first call's wait bound: either variant may compile
        down_tp.compile_down_tp = probe
        try:
            with _route_rows_off() if variant == "off" else contextlib.nullcontext():
                y = layer.forward(*args).clone()
                mq = _mid_quant()
                again = layer.forward(*args)
        finally:
            down_tp.compile_down_tp = real
        outs[variant] = y
        rows.append(
            dict(
                variant=variant,
                fields=sorted({(s.RTA, s.XS) for s in specs}),
                calls=len(specs),
                path=">".join(layer.last_path),
                repeatable=torch.equal(y, again),
                mid_quant=mq,
                **check(y, ref_of(mq)),
            )
        )
    for r in rows:
        r["differs"] = not torch.equal(outs["on"], outs["off"])
        r["bits"] = layer.poll_errors()
    return rows, outs


def _assert_route_rows(rows, want, kernel):
    """_route_row_runs' rows: every call compiles its prefill Down_tp (``kernel``) with ``want`` (RTA, XS) on and with
    neither off; the same bits twice, other bits on than off, on's precision within ROUTE_ROWS_SLACK of off's, no
    error bits."""
    by = {(r["rank"], r.get("case"), r["variant"]): r for r in rows}
    bad = []
    for (rank, case, variant), r in by.items():
        off = by[rank, case, "off"]
        if not (
            r["fields"] == [want if variant == "on" else (0, 0)]
            and r["calls"] >= 2  # one Down_tp compile (cached) per call at least
            and any(re.fullmatch(kernel, k) for k in r["path"].split(">"))
            and r["repeatable"]
            and r["differs"]
            and r["bits"] == 0
            and r["calc_diff"] <= off["calc_diff"] * ROUTE_ROWS_SLACK[0]
            and r["err_ratio"] <= off["err_ratio"] + ROUTE_ROWS_SLACK[1]
        ):
            bad.append(r)
    assert not bad, "route-row arithmetic off the tables:\n" + "\n".join(map(str, bad))


def _job_route_rows(state, case):
    from aiter.ops.flydsl.mega_moe_tp_gfx942 import MegaMoeTPGfx942

    mode, shape, M, _ = ROUTE_ROWS[case]
    if not state.member(shape):
        return None
    world = SHAPES[shape]["world"]
    group, cpu = state.tp[world]
    own = None
    if mode == _comm_mode(shape):
        layer, raw, shared = state.get(shape)
    else:  # a layer of the shape in the ag_rs mode
        raw, shared = state.weights(shape)
        own = layer = MegaMoeTPGfx942(
            make_config(shape, state.rank, comm_mode=mode, max_local_tokens=M),
            **to_megamoe_layout(raw),
            **shared_kwargs(shared),
            group=group,
            device=state.device,
            cpu_group=cpu,
        )
    try:
        dp = mode == "ag_rs"
        full = state.inputs(shape, world * M if dp else M, 1)
        mine = slice(state.rank * M, (state.rank + 1) * M) if dp else slice(None)
        # this rank's rows of the reference of each intermediate quantization a call records (_mid_quant), each
        # computed once (collective: every rank's calls record the same): "row" ahead of the calls, another one when
        # a call first records it
        refs = {}

        def ref_of(mq):
            if mq not in refs:
                ref = _group_reference_mq(state, shape, raw, shared, full, mq)
                refs[mq] = ref[mine]
            return refs[mq]

        ref_of("row")
        same = all(_identical(t, group) for t in full)
        args = tuple(t[mine] for t in full) if dp else full
        rows, outs = _route_row_runs(layer, args, ref_of)
        if dp:  # every rank's own rows
            return [dict(r, M=M, inputs_identical=same) for r in rows]
        return [
            dict(
                r,
                M=M,
                identical=_identical(outs[r["variant"]], group),
                inputs_identical=same,
            )
            for r in rows
        ]
    finally:
        if own is not None:
            own.close()


@pytest.mark.parametrize("case", list(ROUTE_ROWS))
def test_route_row_arithmetic(pool, case):
    mode, shape, _, want = ROUTE_ROWS[case]
    rows = _member_rows(pool.run("route_rows", timeout=1800, case=case), shape)
    assert len(rows) == 2 * SHAPES[shape]["world"], rows  # on and off, every rank
    if mode == "ag_rs":
        _assert_dp_verified(rows)
        _assert_route_rows(rows, want, r"a8w4_down_prefill_bm\d+_tp_rs")
    else:
        _assert_verified(rows)
        _assert_route_rows(rows, want, r"a8w4_down_prefill_bm\d+_tp")


# --- 2.19 the prefill Down_tp's store order and prologue (DownTP.LAS / PRO) -----------------------------------------
# Why: ar.prefill_tune's LAS (K < 512: block n-1's route stores after block n's compute stage) and PRO (the first
# weight blocks' loads ahead of the activations' gather) change neither a kernel name nor the bits; the basic tests and
# the benchmark check the tolerance only, and 2.16 turns off CW / PG alone. Here Qwen TP2 (LAS) and TP4 (PRO and LAS)
# at M 4096, the prefill Down_tp, run twice on the same inputs, with ar.prefill_tune and with LAS / PRO off: the same
# path, the same bits, against the FP32 reference, no error bits.
STORE_ORDER_TOKENS = 4096
STORE_ORDER_FIELDS = ("LAS", "PRO")


def _job_store_order(state, shape):
    from aiter.ops.flydsl import mega_moe_tp_gfx942 as mod

    if not state.member(shape):
        return None
    layer, raw, shared = state.get(shape)
    M = STORE_ORDER_TOKENS
    spec = _get_tune(mod, (SHAPES[shape]["world"], SHAPES[shape]["H"]))
    spec = spec["ar_prefill_tune"]
    if not isinstance(spec, dict):
        spec = next(f for up_to, f in spec if up_to is None or M <= up_to)
    inputs = state.inputs(shape, M, 3)
    layer._seen.clear()  # a first call's wait bound: either run may compile
    y = layer.forward(*inputs).clone()
    path = ">".join(layer.last_path)
    mq = _mid_quant()
    layer._seen.clear()
    with _set_tune(
        mod, None, ar_prefill_tune=lambda v: _strip_fields(v, STORE_ORDER_FIELDS)
    ):
        y_off = layer.forward(*inputs)
    mq_off = _mid_quant()
    return [
        dict(
            M=M,
            path=path,
            path_off=">".join(layer.last_path),
            want=_want(layer, M),
            got=_got(path),
            fields=sorted(set(spec) & set(STORE_ORDER_FIELDS)),
            mid_quant_off=mq_off,
            same=torch.equal(y, y_off),
            bits=layer.poll_errors(),
            **_verify(state, shape, raw, shared, inputs, y, mid_quant=mq),
        )
    ]


@pytest.mark.parametrize("shape", ("tp2", "tp4"))
def test_store_order(pool, shape):
    rows = _member_rows(pool.run("store_order", shape=shape), shape)
    _assert_verified(rows)
    _assert_paths(rows, SHAPES[shape]["shared"])
    for r in rows:
        assert "LAS" in r["fields"] and r["path_off"] == r["path"], r
        assert re.search(r"a8w4_down_prefill_bm\d+_tp", r["path"]), r
        # the same intermediate quantization with LAS / PRO and without (and so the same bits)
        assert r["mid_quant_off"] == r["mid_quant"], r
        assert r["same"] and r["bits"] == 0, r


# --- 2.20 the renamed fused kernels' labels in the path checks (CPU only) -----------------------------------------
# Why: the renaming of the TP kernels gave the five kernels that shared the label a8w4_tp_reduce, and the pair decode
# (labelled as the fold), labels of their own (TP_LABELS, each the kernel's symbol); the tests above see only the
# labels of the paths they run, never one of before the renaming, and the waits that give up (2.13) in some of them
# only. Real paths of those kernels (the ag_rs mode's included): with the new label, comm_kind / dp_comm, _known_path
# / _dp_known_path and has_shared give the verdicts of a fused path (every label has the word "tp"; the pair decode's
# shared expert shows in its shared_mixed step, not in its label), _got reads the label and _on_rules takes it; with
# the label before the renaming (RETIRED_LABELS) at its place the path is off the rules; the nine labels differ; and
# _timeout_bit gives each the error bit of its kernel's module (sum_tp's for a8w4_route_sum_tp only, though "sum" is
# in three new labels).
RENAMED_PATHS = {
    # (kernel, comm_mode): (its path with "{k}" for its label, the tier family, the fused kernels, the shared expert)
    ("route_sum_tile", "ar"): (
        (
            f"a8w4_stream_prep>{ST16}>shared_fork>shared_fold_gemm_gateup>shared_fold_mid>shared_fold_gemm_down>"
            "a8w4_row_quant_fp8>a8w4_down_stream_bm16>shared_join>{k}"
        ),
        "stream",
        ("{k}",),
        True,
    ),
    ("route_sum_tile", "ag_rs"): (
        (
            f"a8w4_quant_ag_tp>a8w4_stream_sort>{ST16}>shared_fork>shared_fold_gemm_gateup>shared_fold_mid>"
            "shared_fold_gemm_down>a8w4_row_quant_fp8>a8w4_down_stream_bm16>shared_join>{k}"
        ),
        "stream",
        ("a8w4_quant_ag_tp", "{k}"),
        True,
    ),
    ("sum_tile", "ar"): (
        f"a8w4_stream_prep>{ST16}>a8w4_row_quant_fp8>a8w4_down_stream_bm16>{{k}}",
        "stream",
        ("{k}",),
        False,
    ),
    ("sum_tile", "ag_rs"): (
        f"custom_all_gather>a8w4_stream_prep>{ST16}>a8w4_row_quant_fp8>a8w4_down_stream_bm16>{{k}}",
        "stream",
        ("{k}",),
        False,
    ),
    ("gather", "ar"): (
        f"a8w4_stream_prep>{PF}>a8w4_row_quant_fp8>a8w4_down_prefill_bm64_tp>{{k}}",
        "prefill",
        ("a8w4_down_prefill_bm64_tp", "{k}"),
        False,
    ),
    ("gather", "ag_rs"): (
        (
            "a8w4_quant_ag_tp>a8w4_stream_sort>shared_fold_gemm_gateup>shared_fold_mid>shared_fold_gemm_down>"
            f"{PF}>a8w4_row_quant_fp8>a8w4_down_prefill_bm64_tp_rs>{{k}}"
        ),
        "prefill",
        ("a8w4_quant_ag_tp", "a8w4_down_prefill_bm64_tp_rs", "{k}"),
        True,
    ),
    ("pair_sum", "ar"): (
        (
            f"moe_sorting_opus>a8w4_row_quant_fp8>a8w4_chunk_blocks>{PF}>a8w4_row_quant_fp8>"
            f"a8w4_down_prefill_bm64_tp>{PF}>a8w4_row_quant_fp8>a8w4_down_prefill_bm64_tp>{{k}}"
        ),
        "prefill",
        ("a8w4_down_prefill_bm64_tp", "a8w4_down_prefill_bm64_tp", "{k}"),
        False,
    ),
    ("pair_decode", "ar"): (
        f"{MIX}>a8w4_row_quant_decode>{{k}}>shared_mixed",
        "decode",
        ("{k}",),
        True,
    ),
    ("pair_decode", "ag_rs"): (
        f"a8w4_quant_ag_tp>{MIX}>a8w4_row_quant_decode>{{k}}>shared_mixed",
        "decode",
        ("a8w4_quant_ag_tp", "{k}"),
        True,
    ),
}


# the labels before the renaming: one for the five kernels of tp_reduce.py and down_tp.py, the fold's for the pair decode
RETIRED_LABELS = {
    ("route_sum_tile", "ar"): "a8w4_tp_reduce",
    ("route_sum_tile", "ag_rs"): "a8w4_tp_reduce_rs",
    ("sum_tile", "ar"): "a8w4_tp_reduce",
    ("sum_tile", "ag_rs"): "a8w4_tp_reduce_rs",
    ("gather", "ar"): "a8w4_tp_reduce",
    ("gather", "ag_rs"): "a8w4_tp_reduce",
    ("pair_sum", "ar"): "a8w4_tp_reduce",
    ("pair_decode", "ar"): "a8w4_down_decode_pq_shared_tp",
    ("pair_decode", "ag_rs"): "a8w4_down_decode_pq_shared_tp_rs",
}


def test_renamed_labels():
    from aiter.ops.flydsl.kernels.mega_moe_tp_gfx942 import decode_tp, sum_tp, tp_reduce

    assert set(RENAMED_PATHS) == set(TP_LABELS) == set(RETIRED_LABELS)
    assert len(set(TP_LABELS.values())) == len(TP_LABELS), TP_LABELS
    bad = []
    for (kernel, mode), (path, tier, fused, shared) in RENAMED_PATHS.items():
        label = TP_LABELS[kernel, mode]
        # the rules at the kernel's position
        want = (tier, tuple(label if f == "{k}" else f for f in fused))
        p = path.format(k=label)
        if mode == "ar":
            verdicts = (comm_kind(p), _known_path(p), has_shared(p))
            ok = verdicts == (FUSED_COMM, True, shared)
        else:
            entry = FUSED_COMM if fused[0] == "a8w4_quant_ag_tp" else AG_CA
            verdicts = (dp_comm(p), _dp_known_path(p, shared))
            ok = verdicts == ((entry, FUSED_COMM), True)
        if not (ok and _got(p) == want and _on_rules(_got(p), want)):
            bad.append((kernel, mode, p, verdicts, _got(p), want))
        # the label before the renaming at the kernel's position
        old = path.format(k=RETIRED_LABELS[kernel, mode])
        if _on_rules(_got(old), want):
            bad.append((kernel, mode, "takes", old))
    assert not bad, "\n".join(map(str, bad))
    # the pair decode's label alone holds no shared expert (its shared_mixed step does)
    assert not has_shared(TP_LABELS["pair_decode", "ar"])
    # _on_rules: the tier family, the number of kernels, the label at each position
    route = TP_LABELS["route_sum_tile", "ar"]
    assert _on_rules(("stream", (route,)), ("stream", (route,)))
    assert not _on_rules(("prefill", (route,)), ("stream", (route,)))
    assert not _on_rules(("stream", (route, route)), ("stream", (route,)))
    assert not _on_rules(("stream", ("a8w4_route_sum_tp",)), ("stream", (route,)))
    assert not _on_rules(
        ("decode", ("a8w4_down_decode_tp",)), ("decode", ("a8w4_down_decode_pq_tp",))
    )
    # _timeout_bit by the whole label
    bits = {
        (label,): (
            decode_tp.ERR_TIMEOUT if kernel == "pair_decode" else tp_reduce.ERR_TIMEOUT
        )
        for (kernel, _), label in TP_LABELS.items()
    }
    bits.update(
        {
            (
                "a8w4_quant_ag_tp",
                TP_LABELS["sum_tile", "ag_rs"],
            ): tp_reduce.ERR_TIMEOUT,
            (
                "a8w4_down_stream_bm32_tp",
                TP_LABELS["gather", "ar"],
            ): tp_reduce.ERR_TIMEOUT,
            (
                "a8w4_quant_ag_tp",
                TP_LABELS["pair_decode", "ag_rs"],
            ): decode_tp.ERR_TIMEOUT,
            ("a8w4_down_decode_mixed_tp_rs",): decode_tp.ERR_TIMEOUT,
            ("a8w4_route_sum_tp",): sum_tp.ERR_TIMEOUT,
            ("a8w4_quant_ag_tp", "a8w4_route_sum_tp_rs"): sum_tp.ERR_TIMEOUT,
        }
    )
    wrong = {k: (_timeout_bit(k), b) for k, b in bits.items() if _timeout_bit(k) != b}
    assert not wrong, wrong
    assert len({decode_tp.ERR_TIMEOUT, sum_tp.ERR_TIMEOUT, tp_reduce.ERR_TIMEOUT}) == 3


# --- 2.21 paths no other test takes: DeepSeek-V4.1 TP2 (ar), Qwen3.8 TP2 and the MTP layer in the ag_rs mode ------
# Why: legal configurations reach these fused paths, but neither the benchmark's nor the other tests' shapes take them
# (the layer's tables hold three shapes, the others take the rules' defaults): tp_reduce summing the route rows where
# no Down_tp streams the sum (ar: DeepSeek-V4.1 TP2, whose padded I 1152 writes route rows and streams at every M past
# its decode tier), tp_reduce copying the atomic streaming Down's sums for the tokens' home ranks (ag_rs with padded I
# below STREAM_ROUTES_MIN_I: Qwen3.8 TP2 from M_r 205, FUSED_MIN_BYTES), the Down decode kernel's DEST "dp" (Qwen3.8
# TP2 M_r 1, per route; M_r 2, by slot pair on pre-quantized rows; the MTP layer's mixed decode, M_r 1) and the shared
# expert folded into the slot-pair Down on the decode tier (DeepSeek-V4.1 TP2 past the pair's work limit: M 6 after
# the per-route Gate/Up, M 8 after the expert-deduplicated one, DECODE_WIDE_DEDUP_MIN_M). The shapes (EXTRA_SHAPES)
# join SHAPES at run time (_extra_shapes; the benchmark's SHAPES stays as it is). Each case against the FP32 reference
# and the rules (_want), bitwise the same on every rank (ar) or twice (ag_rs; not after the atomic streaming Down),
# with the steps of the shared expert's mode on the decode tier, and with the fused kernel and Gate/Up kernel the case
# is here for (EXTRA_CASES), so that a change of the rules that moves a case off its path fails here.
EXTRA_SHAPES = {
    "ds_layer_tp2": {
        "world": 2,
        "H": 5120,
        "E": 384,
        "topk": 6,
        "I": 1152,
        "routing": "layer",
        "shared": True,
        "limit": 10.0,
    },  # DeepSeek-V4.1-Flash TP2
    "tp2_dp2": {
        "world": 2,
        "H": 2560,
        "E": 513,
        "topk": 11,
        "I": 320,
        "routing": "qwen",
        "shared": False,
        "limit": None,
        "mode": "ag_rs",
    },  # Qwen3.8-Flash-Next DP2 + TP2: comm_mode ag_rs
    "mtp_dp4": {
        "world": 4,
        "H": 5120,
        "E": 128,
        "topk": 3,
        "I": 576,
        "routing": "layer",
        "shared": True,
        "limit": 10.0,
        "mode": "ag_rs",
    },  # DeepSeek-V4.1-Flash MTP layer DP4 + TP4: comm_mode ag_rs
}
EXTRA_CASES = (
    # shape, M (ag_rs: M_r), the fused kernel the case is here for (its label), its Gate/Up kernel (None: any)
    ("ds_layer_tp2", 205, TP_LABELS["route_sum_tile", "ar"], None),
    ("ds_layer_tp2", 6, "a8w4_down_decode_pq_shared_tp", PQ),
    ("ds_layer_tp2", 8, "a8w4_down_decode_pq_shared_tp", DD),
    ("tp2_dp2", 205, TP_LABELS["sum_tile", "ag_rs"], None),
    ("tp2_dp2", 1, "a8w4_down_decode_tp_rs", None),
    ("tp2_dp2", 2, "a8w4_down_decode_pq_tp_rs", None),
    ("mtp_dp4", 1, "a8w4_down_decode_mixed_tp_rs", None),
)


def _extra_shapes():
    """Add EXTRA_SHAPES to SHAPES (and to SHAPE_INDEX, for their seeds) in this process, once."""
    for name, spec in EXTRA_SHAPES.items():
        if name not in SHAPES:
            SHAPES[name] = spec
            SHAPE_INDEX[name] = len(SHAPE_INDEX)


def _job_extra(state, shape, M):
    _extra_shapes()
    if not state.member(shape):
        return None
    layer, raw, shared = state.get(shape)
    dp = _comm_mode(shape) == "ag_rs"
    args, full = _batch(state, shape, M, 0)
    y = layer.forward(*args).clone()
    path = ">".join(layer.last_path)
    mq = _mid_quant()
    again = layer.forward(*args) if dp else None
    want = _want_case(layer, shape, M)
    batch = SHAPES[shape]["world"] * M if dp else M
    row = {
        "M": M,
        "path": path,
        "err": layer.poll_errors(),
        "want": want,
        "got": _got(path),
        "mode": _shared_mode(layer, batch) if layer._shared else None,
    }
    if dp:
        row["repeatable"] = torch.equal(y, again)
        # the atomic streaming Down's sums (BF16 atomics) differ from call to call
        row["atomic"] = want[0] == "stream" and not layer._stream_routes()
    res = _verify_case(state, shape, raw, shared, full, y, mid_quant=mq)
    return [dict(row, **res)]


@pytest.mark.parametrize(
    "shape,M,kernel,gateup",
    EXTRA_CASES,
    ids=[f"{s}_m{m}" for s, m, *_ in EXTRA_CASES],
)
def test_extra_paths(pool, shape, M, kernel, gateup):
    _extra_shapes()
    rows = _member_rows(pool.run("extra", shape=shape, M=M), shape)
    _assert_cases(rows, shape)
    for r in rows:
        assert r["want"][1][-1] == kernel, f"the rules moved {shape} M={M} off: {r}"
        assert gateup is None or gateup_tier(r["path"]) == gateup, r
    decode = [r for r in rows if r["mode"] is not None and r["got"][0] == "decode"]
    _assert_mode_steps([dict(r, pad_zero=True) for r in decode])


# --- 2.22 the checks' verdict on a wait that gave up (CPU only; and D.17: the ag_rs mode's) -------------------------
# Why: the benchmark and the other tests run each pool on GPUs of its own, where no wait gives up (2.13 times out on
# purpose and reads its bits itself), so the checks never see a row whose job read watchdog bits. After a wait gave up
# the outputs are invalid by design (e.g. two multi-GPU jobs on the same GPUs spin on each other's CUs until WAIT_S):
# _assert_verified and _assert_dp_verified (_assert_cases through them) fail such a row first, as the timeout with its
# bits (``err``, or a job's own ``bits``), right outputs or not; rows without bits keep the verdicts as before, no
# looser (wrong, rank-dependent or unrepeatable outputs fail as such).
def test_timeout_verdicts():
    right = {"path": "p", "ok": True, "identical": True, "inputs_identical": True}
    cases = (
        (_assert_verified, dict(right, M=8, rank=1), "tp4"),
        (_assert_dp_verified, dict(right, M=4, rank=3, repeatable=True), "ds_dp4"),
    )
    for verdict, row, shape in cases:
        verdict([row, dict(row, err=0, bits=0)])
        wrong = dict(row, ok=False, identical=False, repeatable=False)
        checks = (verdict, lambda rows, shape=shape: _assert_cases(rows, shape))
        for r, bits, check_rows in itertools.product(
            (row, wrong), ({"err": 9}, {"bits": 1}), checks
        ):
            with pytest.raises(AssertionError, match="^peer wait timed out") as e:
                check_rows([row, dict(r, **bits)])
            shown = f"rank {r['rank']} M={r['M']}: err={max(bits.values()):#x}"
            assert shown in str(e.value), e.value
    with pytest.raises(AssertionError, match="^wrong or rank-dependent outputs"):
        _assert_verified([dict(cases[0][1], err=0, identical=False)])
    with pytest.raises(AssertionError, match="^wrong or unrepeatable outputs"):
        _assert_dp_verified([dict(cases[1][1], err=0, repeatable=False)])


# --- 2.23 the ar mode's routing and out as the op takes them ------------------------------------------------------
# Why: the ar mode hands the caller's routing and out to the op unchanged, and the basic tests and the benchmark pass
# contiguous int32 ids and float32 weights with every route live, into a new output. Masked routes run elsewhere only
# on the decode tier with a shared expert (2.15) and in the ag_rs mode (D.3), which converts the routing itself before
# its all-gather (D.9) and stores its sums straight into out. Here one M per exit of the ar mode (AR_ROUTING_TOKENS:
# Qwen3.8 TP2's decode per route and by slot pair, the atomic streaming Down with the custom all-reduce, the streamed
# and the prefill Down_tp, the token chunks sorted by aiter's moe_sorting; DeepSeek-V4.1 TP4's mixed decode, sum_tp
# after the folded shared expert, the streamed and the prefill Down_tp) runs on routing with a padding token, a masked
# first route, masked middle routes and a masked last column (_pad_routing; the weights rounded to BF16): against the
# FP32 reference and the rules, the padding token's output 0. Then the same values as int64 ids with BF16 weights and
# as column views of wider buffers (the op converts both at its entry), and into an out 2 bytes past a 4-byte boundary
# between NaN sentinels (the op computes into an aligned buffer and copies it, output_copy): each bitwise the first
# call's output (after the atomic streaming Down, which adds in a varying order, within the reference's tolerance),
# the sentinels still NaN, no error bits; the M of a shape take as many exits.
AR_ROUTING_TOKENS = {
    "tp2": (2, 4, 64, 1024, 4096, 8192),
    "ds_layer_tp4": (3, 64, 1280, 2048),
}
# NaN sentinels on each side of the out off a 4-byte boundary (an odd count: 2 bytes past one)
AR_ROUTING_SENTINELS = 9


def _ar_routing_same(got, first, ref, atomic):
    """Whether a variant's output ``got`` is the first call's ``first``: bitwise, or within the reference's tolerance
    after the atomic streaming Down (``atomic``)."""
    return check(got, ref)["ok"] if atomic else torch.equal(got, first)


def _job_ar_routing(state, shape):
    if not state.member(shape):
        return None
    layer, raw, shared = state.get(shape)
    group = state.tp[SHAPES[shape]["world"]][0]
    H, n = SHAPES[shape]["H"], AR_ROUTING_SENTINELS
    rows = []
    for M in AR_ROUTING_TOKENS[shape]:
        x, tw, ids = _batch(state, shape, M, 3)[1]
        tw16, ids = tw.to(torch.bfloat16), _pad_routing(ids)
        full = (x, tw16.float(), ids)
        y = layer.forward(*full).clone()
        path = ">".join(layer.last_path)
        mq = _mid_quant()
        want = _want(layer, M)
        ref = _group_reference_mq(state, shape, raw, shared, full, mq)
        atomic = want[0] == "stream" and not layer._stream_routes()
        width = ids.shape[1]
        wide_tw, wide_ids = torch.cat([full[1]] * 2, dim=1), torch.cat([ids] * 2, dim=1)
        variants = {
            "int64 ids, bf16 weights": (x, tw16, ids.long()),
            "column views": (x, wide_tw[:, :width], wide_ids[:, :width]),
        }
        # each variant's intermediate quantization (_mid_quant): the first call's, whose reference grades them too
        same, modes = {}, {}
        for name, args in variants.items():
            got = layer.forward(*args)
            modes[name] = _mid_quant()
            same[name] = _ar_routing_same(got, y, ref, atomic)
        buf = torch.full(
            (M * H + 2 * n,), float("nan"), dtype=torch.bfloat16, device=state.device
        )
        out = buf[n : n + M * H].view(M, H)
        returned = layer.forward(*full, out=out) is out
        modes["out off a 4-byte boundary"] = _mid_quant()
        same["out off a 4-byte boundary"] = (
            returned
            and out.data_ptr() % 4 == 2
            and "output_copy" in layer.last_path
            and bool(buf[:n].isnan().all())
            and bool(buf[n + M * H :].isnan().all())
            and _ar_routing_same(out, y, ref, atomic)
        )
        rows.append(
            dict(
                M=M,
                path=path,
                err=layer.poll_errors(),
                want=want,
                got=_got(path),
                pad_zero=bool((y[-1] == 0).all()),
                same=same,
                mid_quant=mq,
                variant_mid_quant=modes,
                **check(y, ref),
                identical=_identical(y, group),
                inputs_identical=all(_identical(t, group) for t in full),
            )
        )
    return rows


@pytest.mark.parametrize("shape", list(AR_ROUTING_TOKENS))
def test_ar_routing_and_out(pool, shape):
    rows = _member_rows(pool.run("ar_routing", shape=shape), shape)
    _assert_cases(rows, shape)
    bad = [r for r in rows if not (r["pad_zero"] and all(r["same"].values()))]
    assert not bad, "padding not 0, or a variant off the first call:\n" + "\n".join(
        map(str, bad)
    )
    # the variants graded against the first call's reference recorded its intermediate quantization
    bad = [r for r in rows if set(r["variant_mid_quant"].values()) != {r["mid_quant"]}]
    assert not bad, "a variant's mid_quant off the first call's:\n" + "\n".join(
        map(str, bad)
    )
    exits = {(r["got"], comm_kind(r["path"])) for r in rows if r["rank"] == 0}
    assert len(exits) == len(AR_ROUTING_TOKENS[shape]), sorted(exits)


# --- 2.24 hidden sizes outside the layer's tables: the op's limits by shape ----------------------------------------
# Why: the layer takes any model_dim % 512 == 0 and inter_dim % 32 == 0 (shapes without a TUNE entry take the rules'
# defaults), but the benchmark and the other tests run hidden sizes 2560 and 5120 only, where the op's limits by shape
# do not bind: from hidden 4096 on the decode tier ends at DECODE_MAX_M tokens (5120: DECODE_WIDE_MAX_M), the decode
# Gate/Up takes no hidden size above 4096 but 5120 (a batch within the decode tier's tokens then takes the tier its
# rows per expert give it past the decode tier: so few rows stream, at any padded I), and a padded I whose 64-row FP8
# tile does not fit in the prefill Down's LDS (above 1024) streams where the rows per expert would take the prefill
# kernels. Here layers (OFF_TABLE_SHAPES, joined to SHAPES at run time after EXTRA_SHAPES): TP2 of hidden 4096 with
# padded I 1088 at M 7 (the decode tier's last) and 300 (75 rows per expert, streaming), TP2 of hidden 4608 at M 7
# (streaming), and of hidden 6144 with padded I 1536: TP2 at M 1 and 7 (the first and last batch within the decode
# tier's tokens) and 8 (past them), TP4 with a shared expert at M 1 and 7 (folded, on the routed experts' streaming
# tier: _fold_tier); against the FP32 reference and the rules (_want, the tier pinned per case), bitwise the same on
# every rank.
OFF_TABLE_SHAPES = {
    "h4096_tp2": {
        "world": 2,
        "H": 4096,
        "E": 16,
        "topk": 4,
        "I": 1088,
        "routing": "qwen",
        "shared": False,
        "limit": None,
    },
    "h4608_tp2": {
        "world": 2,
        "H": 4608,
        "E": 16,
        "topk": 4,
        "I": 64,
        "routing": "qwen",
        "shared": False,
        "limit": None,
    },
    "h6144_tp2": {
        "world": 2,
        "H": 6144,
        "E": 16,
        "topk": 4,
        "I": 1536,
        "routing": "qwen",
        "shared": False,
        "limit": None,
    },
    "h6144_shared_tp4": {
        "world": 4,
        "H": 6144,
        "E": 16,
        "topk": 4,
        "I": 1536,
        "routing": "layer",
        "shared": True,
        "limit": 10.0,
    },
}
# shape, M, the tier the op's rules give it
OFF_TABLE_CASES = (
    ("h4096_tp2", 7, "decode"),
    ("h4096_tp2", 300, "stream"),
    ("h4608_tp2", 7, "stream"),
    ("h6144_tp2", 1, "stream"),
    ("h6144_tp2", 7, "stream"),
    ("h6144_tp2", 8, "stream"),
    ("h6144_shared_tp4", 1, "stream"),
    ("h6144_shared_tp4", 7, "stream"),
)


def _off_table_shapes():
    """Add OFF_TABLE_SHAPES to SHAPES (and to SHAPE_INDEX, for their seeds) in this process, once, after EXTRA_SHAPES
    (whose seeds stay as they are)."""
    _extra_shapes()
    for name, spec in OFF_TABLE_SHAPES.items():
        if name not in SHAPES:
            SHAPES[name] = spec
            SHAPE_INDEX[name] = len(SHAPE_INDEX)


def _job_off_table(state, shape, M):
    _off_table_shapes()
    return _job_extra(state, shape, M)


@pytest.mark.parametrize(
    "shape,M,tier",
    OFF_TABLE_CASES,
    ids=[f"{s}_m{m}" for s, m, _ in OFF_TABLE_CASES],
)
def test_off_table_shapes(pool, shape, M, tier):
    _off_table_shapes()
    rows = _member_rows(pool.run("off_table", shape=shape, M=M), shape)
    _assert_cases(rows, shape)
    assert all(r["want"][0] == tier for r in rows), f"not the {tier} tier: {rows}"


# --- 2.25 the folded shared expert's GEMMs in row chunks (CPU only) -------------------------------------------------
# Why: the op launches the folded shared expert's GEMMs once per chunk of rows -- the Gate/Up past
# SHARED_GEMM_CHUNK_BYTES of input (_shared_chunk: 40960 rows at hidden 5120), both past the preshuffle GEMM's
# gemm_kernels.PRESHUFFLE_M_MAX (65536) rows --, more rows than any batch of the benchmark (32768) or of the other
# tests. Here fake launchers record what _shared_gemm (a chunk given and the default one; pick's tiles, a pick giving
# None and none) and _shared_down (per chunk its own kernel or the preshuffle GEMM, as _shared_down_config gives that
# chunk's rows) launch: row views of the operands, at most a chunk each, covering the rows once and in order, the
# weights and their scales whole, each chunk with the tiles of its rows (pick's, else _shared_gemm_tiles) or its
# kernel; the calls return nothing.
def test_shared_gemm_row_chunks(monkeypatch):
    from aiter.ops.flydsl import gemm_kernels

    op = _a8w4_op()
    max_rows = gemm_kernels.PRESHUFFLE_M_MAX
    N, K, inter, KP = 8, 16, 16, 32
    launches = []

    def gemm(xq, wq, x_scale, w_scale, out, tile_m, tile_n, tile_k, xcd_swizzle=0):
        launches.append(
            (xq, wq, x_scale, w_scale, out, (tile_m, tile_n, tile_k, xcd_swizzle))
        )

    def run_compiled(kernel, mq, m_scale, wq, w_scale, out, M, stream):
        assert M == mq.shape[0]
        launches.append((mq, wq, m_scale, w_scale, out, kernel))

    def down_config(M, N, K):
        # odd rows: the preshuffle GEMM; even rows: the shared Down kernel, with and without its WAVES
        return None if M % 2 else ((4, 2) if M > 64 else (10, 2, 8))

    def pick_tiles(M, N, K):
        return 16, 32, 128, 2

    def pick_none(M, N, K):
        return None

    monkeypatch.setattr(gemm_kernels, "flydsl_preshuffle_gemm_a8", gemm)
    monkeypatch.setattr(op, "_run_compiled", run_compiled)
    monkeypatch.setattr(op, "_arg", lambda t: t)
    monkeypatch.setattr(op, "current_stream_arg", lambda device: None)
    monkeypatch.setattr(op, "_shared_down_kernel", lambda *config: config)
    monkeypatch.setattr(op, "_shared_down_config", down_config)

    def operands(M, cols):
        return (
            torch.zeros((M, cols), dtype=torch.uint8),
            torch.zeros((N, cols), dtype=torch.uint8),
            torch.zeros((M, 1), dtype=torch.float32),
            torch.zeros((N, 1), dtype=torch.float32),
            torch.zeros((M, N), dtype=torch.bfloat16),
        )

    def gemm_launch(rows, cols, pick):
        tiles = pick and pick(rows, N, cols)
        return tiles or (*op._shared_gemm_tiles(rows, N, cols), 0)

    def down_launch(rows, pick):
        config = down_config(rows, N, inter)
        if config is None:
            return gemm_launch(rows, KP, pick)
        return (N, inter, KP, *config[:2], None, *config[2:])

    def check(case, args, chunk, want, *params):
        x, w, xs, ws, out = args
        r = 0
        for a, wq, a_scale, w_scale, o, got in launches:
            rows = a.shape[0]
            assert 0 < rows <= chunk and wq is w and w_scale is ws, (case, r)
            assert (a_scale.shape[0], o.shape[0]) == (rows, rows), (case, r)
            got_ptrs = [t.data_ptr() for t in (a, a_scale, o)]
            assert got_ptrs == [t[r:].data_ptr() for t in (x, xs, out)], (case, r)
            assert got == want(rows, *params), (case, r, got)
            r += rows
        assert r == x.shape[0], (case, r)
        launches.clear()

    for M, chunk, pick in (
        (10, 4, pick_tiles),
        (10, 4, None),
        (2 * max_rows + 7, None, None),
        (max_rows + 1, None, pick_none),
    ):
        args = operands(M, K)
        assert op._shared_gemm(*args, chunk, pick) is None
        check(("gemm", M, chunk), args, chunk or max_rows, gemm_launch, K, pick)
    for M, pick in itertools.product(
        (2 * max_rows + 3, max_rows + 64), (None, pick_tiles)
    ):
        args = operands(M, KP)
        assert op._shared_down(*args, inter, pick) is None
        check(("down", M, pick), args, max_rows, down_launch, pick)


# --- 2.26 the reference's intermediate quantization modes (torch only) ----------------------------------------------
# Why: every grading takes the reference of the intermediate quantization its call recorded (_mid_quant,
# _group_reference_mq: "row", the f32 intermediate quantized per row; "bf16", its BF16 rounding quantized per row,
# routed experts only), within the tolerance. So the basic tests and the benchmark show that the kernels follow the
# mode, not whether the mode itself lost precision (a less precise mode moves the reference along with the kernels),
# nor that _reference_mid / _reference_rank_mid stayed copies of the benchmark's reference / reference_rank. Here, on
# the benchmark's M 4096 case of Qwen3.8 TP2 / TP4 (their first prefill case) and of DeepSeek-V4.1 TP4 (routed "bf16",
# its shared expert per row), with the benchmark's weights and inputs at MF_SEED 0, 1 and 2, every rank of the group
# its own slice: the relative L2 error of the "bf16" reference against the unquantized one ("none") is at most 1.05
# times that of "row" -- rounding to BF16 (8 significant bits) before FP8 E4M3 (4) moves a value by at most 2**-8 of
# it, a sixteenth of FP8's own bound, which adds about 1/256 of FP8's rounding variance (moe-a8w4-roofline M32: ratio
# 1.0021-1.0028 single-GPU) --, the two references differ, and each rank's "row" share is reference_rank's bits.
def _job_mid_quant_precision(state, shape, seeds, M):
    """Per seed of ``seeds`` (the benchmark's MF_SEED): this rank's slice of the benchmark's weights and its input
    group 0 of M rows (the module's SEED set to the seed meanwhile: ``weight_seed`` / ``input_seed`` as the benchmark
    takes them), the references of "none", "row" and "bf16" summed over the group (_group_reference_mq; collective),
    their relative L2 errors against "none", whether "bf16" differs from "row" and whether this rank's
    ``_reference_rank_mid`` "row" share is ``reference_rank``'s bits."""
    global SEED
    if not state.member(shape):
        return None
    rows, saved = [], SEED
    try:
        for seed in seeds:
            SEED = seed
            raw, shared = state.weights(shape)
            inputs = state.inputs(shape, M, 0)
            share = _reference_rank_mid(shape, raw, shared, *inputs, mid_quant="row")
            copied = torch.equal(share, reference_rank(shape, raw, shared, *inputs))
            refs = {
                mq: _group_reference_mq(state, shape, raw, shared, inputs, mq)
                for mq in ("none", "row", "bf16")
            }
            rows.append(
                {
                    "seed": seed,
                    "copied": copied,
                    "differs": not torch.equal(refs["bf16"], refs["row"]),
                    "l2_row": _rel_l2(refs["row"], refs["none"]),
                    "l2_bf16": _rel_l2(refs["bf16"], refs["none"]),
                }
            )
    finally:
        SEED = saved
    return rows


@pytest.mark.parametrize("shape", ["tp2", "tp4", "ds_layer_tp4"])
def test_reference_mid_quant_precision(pool, shape):
    seeds, max_ratio = (0, 1, 2), 1.05
    rows = _member_rows(
        pool.run("mid_quant_precision", shape=shape, seeds=seeds, M=4096), shape
    )
    world = SHAPES[shape]["world"]
    assert [(r["rank"], r["seed"]) for r in rows] == [
        (rank, s) for rank in range(world) for s in seeds
    ], rows
    for r in rows:
        if r["rank"] == 0:  # the group's sums: the same on every rank
            print(
                f"{shape}_m4096 seed {r['seed']}: relative L2 against 'none': row {r['l2_row']:.4%}, bf16 "
                f"{r['l2_bf16']:.4%}, bf16 / row {r['l2_bf16'] / r['l2_row']:.4f}"
            )
        assert r["copied"], f"_reference_rank_mid 'row' is not reference_rank: {r}"
        assert r["differs"], f"the 'bf16' reference is the 'row' one: {r}"
        assert r["l2_bf16"] <= max_ratio * r["l2_row"], f"'bf16' less precise: {r}"


# --- 2.27 the prefill Gate/Up's BF16 intermediate (LayerTune.mid_bf16; gemm1_a8w4 MID_BF16) ------------------------
# Why: on the prefill tier of a shape whose LayerTune.mid_bf16 holds, the Gate/Up writes SiLU(gate) * up in BF16
# (MID_BF16: rounded to nearest even by integer arithmetic, NaN as 0x7FC0) and the row quantization reads it. The basic
# tests and the benchmark grade the layer's output within a tolerance that an intermediate one BF16 ulp off (a tie
# rounded away from zero, say) never reaches, give no NaN, and run each batch with the table's mid_bf16 only: never the
# same batch's f32 intermediate, nor both Gate/Up launchers in one process (their cache keys). Here per Gate/Up variant
# of Qwen3.8 -- 4 waves (TP2 M 4096), persistent (TP4 M 8192), token chunks (TP2 M 8192: the first chunk's persistent,
# the second's 4 waves) -- and of DeepSeek-V4.1 TP4 (SwiGLU limit 10, the shared expert folded) -- 4 waves (M 2048),
# persistent (M 16384) -- one batch with +inf in the first and the last token's row (their activation scale inf: every
# intermediate value of theirs NaN, or through a SwiGLU limit's NaN-ignoring min / max a clamped one) runs with
# mid_bf16, without it (the f32 intermediate) and with it again (the switch set for each run, _set_tune, whatever the
# table holds): the BF16 intermediate is the f32 one's .to(torch.bfloat16) bit for bit, NaN as 0x7FC0 (torch's
# conversion on the GPU keeps a NaN's sign), with ties of both parities among the tokens of every chunk, and NaN
# without a SwiGLU limit; with one, the middle token at 16 times its row (the same FP8 codes, its activation scale 16x:
# about a quarter of its gate values and half of its up values past the limit) has values at limit * SiLU(limit) (gate
# and up both clamped) and none past it. The op records "bf16" / "row" and each output passes the FP32 reference of
# its record (the inf tokens and the 16x one left out: its output dwarfs the others', the tolerance being relative to
# max|ref|); the Gate/Up launchers with mid_bf16 and without are distinct (separate cache keys), and the third run
# takes the first one's and repeats its bits.
MID_BF16_CASES = {
    # case: (shape, M, the Gate/Up launches' (PERSIST, CHUNKED) in launch order)
    "tp2_m4096": ("tp2", 4096, ((False, False),)),
    "tp4_m8192": ("tp4", 8192, ((True, False),)),
    "tp2_m8192": ("tp2", 8192, ((True, True), (False, True))),
    "ds_layer_tp4_m2048": ("ds_layer_tp4", 2048, ((False, False),)),
    "ds_layer_tp4_m16384": ("ds_layer_tp4", 16384, ((True, False),)),
}


def _mid_bf16_run(layer, inputs, key, on):
    """One forward of ``layer`` on ``inputs`` with mid_bf16 ``on`` for the shape ``key`` (_set_tune): its output,
    the intermediate quantization it recorded (_mid_quant), its path, its Gate/Up launchers ((PERSIST, CHUNKED,
    mid_bf16, the launcher's id) per launch, as moe_op._gateup_kernel got and gave them) and the intermediate they
    wrote (the prefill Gate/Up launches' ``mid``)."""
    from aiter.ops.flydsl import mega_moe_tp_gfx942 as mod

    op = _a8w4_op()
    real_gateup, real_launch = op._gateup_kernel, op._launch
    launchers, mids = [], []

    def gateup(*args, **kw):
        kernel = real_gateup(*args, **kw)
        flags = [kw.get(f, False) for f in ("persist", "chunked", "mid_bf16")]
        launchers.append((*flags, id(kernel)))
        return kernel

    def launch(name, kernel, *args):
        if name == PF:
            mids.append(args[3])  # xq, w1, w1_delta, mid, ...
        return real_launch(name, kernel, *args)

    layer._seen.clear()  # a first call's wait bound: the run may compile
    op._gateup_kernel, op._launch = gateup, launch
    try:
        with _set_tune(mod, key, mid_bf16=on):
            y = layer.forward(*inputs).clone()
    finally:
        op._gateup_kernel, op._launch = real_gateup, real_launch
    mq = _mid_quant()
    torch.cuda.synchronize(layer.device)
    assert mids and all(m is mids[0] for m in mids), "not one intermediate per call"
    return y, mq, ">".join(layer.last_path), launchers, mids[0]


def _job_mid_bf16(state, case):
    import math

    shape, M, _ = MID_BF16_CASES[case]
    if not state.member(shape):
        return None
    layer, raw, shared = state.get(shape)
    group = state.tp[SHAPES[shape]["world"]][0]
    key = (SHAPES[shape]["world"], SHAPES[shape]["H"])
    limit = SHAPES[shape]["limit"]
    clean = state.inputs(shape, M, 3)
    edge, big = [0, M - 1], M // 2
    x = clean[0].clone()
    x[edge, 0] = float("inf")
    keep = torch.ones(M, dtype=torch.bool, device=state.device)
    keep[edge] = False
    if limit:
        # the 16x token (exact in BF16): its gate / up values 16x, a quarter / half of them past the limit
        x[big] *= 16
        keep[big] = False
    inputs = (x, *clean[1:])
    want = _want(layer, M)
    runs = {}
    for variant in ("bf16", "f32", "again"):
        runs[variant] = _mid_bf16_run(layer, inputs, key, variant != "f32")
    on, f32, again = (runs[v][4] for v in ("bf16", "f32", "again"))
    word = f32.view(torch.int32)
    nan = torch.isnan(f32)
    tie = ((word & 0xFFFF) == 0x8000) & ~nan
    odd = ((word >> 16) & 1) == 1
    # the token ranges of the chunks (one without chunks)
    starts = [*layer._chunks(M)[0]] or [0]
    spans = list(zip(starts, [*starts[1:], M]))
    # NaN as MID_BF16's 0x7FC0: torch's conversion on the GPU keeps a NaN's sign (0xFFC0 from the f32 Gate/Up's
    # 0xFFC00000)
    ref_bits = f32.to(torch.bfloat16).view(torch.int16)
    ref_bits = torch.where(nan, torch.full_like(ref_bits, 0x7FC0), ref_bits)
    differ = on.view(torch.int16) != ref_bits
    where = differ.nonzero()[:4].tolist()
    # with a SwiGLU limit, the 16x token's values at limit * SiLU(limit) and past it (relative margins 1e-6: the
    # kernel's SiLU and torch's may differ by an ulp)
    capped = None
    if limit:
        bound = limit * limit / (1 + math.exp(-limit))
        v = f32[big].abs()
        capped = (
            int((v >= bound * (1 - 1e-6)).sum()),
            int((v > bound * (1 + 1e-6)).sum()),
        )
    rows = [
        {
            "kind": "mid",
            "dtypes": [str(t.dtype) for t in (on, f32, again)],
            "same": not bool(differ.any()),
            # the values that differ: how many, of them NaN / ties in f32, the first ones (f32, BF16, expected)
            "differ": (
                int(differ.sum()),
                int((differ & nan).sum()),
                int((differ & tie).sum()),
            ),
            "examples": [
                (
                    f"{int(word[tuple(i)]) & 0xFFFFFFFF:08x}",
                    f"{int(on.view(torch.int16)[tuple(i)]) & 0xFFFF:04x}",
                    f"{int(ref_bits[tuple(i)]) & 0xFFFF:04x}",
                )
                for i in where
            ],
            "again": torch.equal(on.view(torch.int16), again.view(torch.int16))
            and torch.equal(
                runs["bf16"][0].view(torch.int16), runs["again"][0].view(torch.int16)
            ),
            "chunks": [
                {
                    "tokens": (a, b),
                    "nan": int(nan[a:b].sum()),
                    "even_ties": int((tie & ~odd)[a:b].sum()),
                    "odd_ties": int((tie & odd)[a:b].sum()),
                }
                for a, b in spans
            ],
            "capped": capped,
        }
    ]
    # the reference of each record, computed once (collective: every rank's runs record the same)
    refs = {}
    for variant, (y, mq, path, launchers, _) in runs.items():
        if mq not in refs:
            refs[mq] = _group_reference_mq(state, shape, raw, shared, clean, mq)
        rows.append(
            dict(
                kind="run",
                variant=variant,
                M=M,
                path=path,
                want=want,
                got=_got(path),
                mid_quant=mq,
                launchers=launchers,
                identical=_identical(y[keep], group),
                inputs_identical=all(_identical(t, group) for t in inputs),
                **check(y[keep], refs[mq][keep]),
            )
        )
    bits = layer.poll_errors()
    return [dict(r, bits=bits) for r in rows]


@pytest.mark.parametrize("case", list(MID_BF16_CASES))
def test_prefill_mid_bf16(pool, case):
    shape, _, gateups = MID_BF16_CASES[case]
    rows = _member_rows(pool.run("mid_bf16", timeout=1800, case=case), shape)
    runs = [r for r in rows if r["kind"] == "run"]
    _assert_no_timeouts(rows)
    _assert_verified(runs)
    _assert_paths(runs, SHAPES[shape]["shared"])
    for r in runs:
        on = r["variant"] != "f32"
        # the record follows the switch; the case's Gate/Up variants, every launch with the switch's MID_BF16
        assert r["mid_quant"] == ("bf16" if on else "row"), r
        assert [g[:3] for g in r["launchers"]] == [(*g, on) for g in gateups], r
    for rank in range(SHAPES[shape]["world"]):
        ids = {
            r["variant"]: {g[3] for g in r["launchers"]}
            for r in runs
            if r["rank"] == rank
        }
        # a launcher per cache key: the f32 ones not the BF16 ones, which the third run takes again
        assert not ids["bf16"] & ids["f32"] and ids["again"] == ids["bf16"], ids
    limit = SHAPES[shape]["limit"]
    for m in (r for r in rows if r["kind"] == "mid"):
        if m["rank"] == 0:
            print(
                f"{case}: per chunk (tokens, NaN values, even / odd ties): "
                + ", ".join(
                    f"{c['tokens']} {c['nan']} {c['even_ties']} / {c['odd_ties']}"
                    for c in m["chunks"]
                )
                + (
                    f"; the 16x token's values at / past limit * SiLU(limit): {m['capped']}"
                    if m["capped"]
                    else ""
                )
            )
        assert m["dtypes"] == ["torch.bfloat16", "torch.float32", "torch.bfloat16"], m
        assert m["same"], f"BF16 mid != the f32 mid's .to(bf16), NaN 0x7FC0: {m}"
        assert m["again"], f"mid_bf16 again gave other bits: {m}"
        # ties of both parities among every chunk's tokens (one chunk per Gate/Up launch), and NaN without a SwiGLU
        # limit (with one the inf tokens' values come out clamped)
        assert len(m["chunks"]) == len(gateups), m
        assert all(
            (c["nan"] or limit) and c["even_ties"] and c["odd_ties"]
            for c in m["chunks"]
        ), m
        # with a SwiGLU limit, the 16x token: values at limit * SiLU(limit) (gate and up both clamped), none past it
        assert (m["capped"] is not None) == bool(limit), m
        if limit:
            at, past = m["capped"]
            assert at and not past, f"the SwiGLU limit not in effect: {m}"


# --- 2.28 Qwen3.8 TP4's prefill Down_tp column blocks past M 8192 (ar.prefill_tune NSPLIT / CW) -------------------
# Why: from M 8193 on, TP4's prefill Down_tp takes four column blocks of 2 / 1 / 1 / 1 * 512 columns instead of five
# of 512 (_DOWN_TUNE_TP4_WIDE): it changes no kernel name and must not change the bits (every column's sums are the
# same); the basic tests (M 4096) and the benchmark (within the tolerance) would pass with the entry ignored, taken at
# another batch or changing the bits; 2.16 strips CW / PG at other batches (its TP4 ones decode or stream), 2.19
# LAS / PRO at M 4096. Here TP4 at the table's last batch without the entry (8192) and its first with it (8193), each
# twice on the same inputs: with the table, and with NSPLIT / CW stripped from ar.prefill_tune (five blocks of 512,
# the rest of the entry kept): every Down_tp compiled with COLUMN_BLOCKS' (NSPLIT, CW), five blocks stripped, the
# same path, the same intermediate quantization and the same bits, against the FP32 reference, no error bits.
COLUMN_BLOCKS = {8192: (5, ()), 8193: (4, (2, 1, 1, 1))}


def _job_column_blocks(state):
    import contextlib

    from aiter.ops.flydsl import mega_moe_tp_gfx942 as mod
    from aiter.ops.flydsl.kernels.mega_moe_tp_gfx942 import down_tp

    shape = "tp4"
    if not state.member(shape):
        return None
    layer, raw, shared = state.get(shape)
    key = (SHAPES[shape]["world"], SHAPES[shape]["H"])
    real, specs, rows = down_tp.compile_down_tp, [], []

    def probe(**kw):
        specs.append((kw["tp"].NSPLIT, tuple(kw["tp"].CW)))
        return real(**kw)

    for M in COLUMN_BLOCKS:
        inputs = state.inputs(shape, M, 3)
        runs = {}
        for variant in ("table", "five"):
            ctx = (
                _set_tune(
                    mod,
                    key,
                    ar_prefill_tune=lambda v: _strip_fields(v, ("NSPLIT", "CW")),
                )
                if variant == "five"
                else contextlib.nullcontext()
            )
            specs.clear()
            layer._seen.clear()  # a first call's wait bound: either run may compile
            down_tp.compile_down_tp = probe
            try:
                with ctx:
                    y = layer.forward(*inputs).clone()
            finally:
                down_tp.compile_down_tp = real
            mq = _mid_quant()
            runs[variant] = (y, sorted(set(specs)), ">".join(layer.last_path), mq)
        (y, blocks, path, mq), (y5, blocks5, path5, mq5) = runs["table"], runs["five"]
        rows.append(
            dict(
                M=M,
                path=path,
                want=_want(layer, M),
                got=_got(path),
                blocks=blocks,
                blocks_off=blocks5,
                path_off=path5,
                mid_quant_off=mq5,
                same=torch.equal(y, y5),
                bits=layer.poll_errors(),
                **_verify(state, shape, raw, shared, inputs, y, mid_quant=mq),
            )
        )
    return rows


def test_tp4_column_blocks(pool):
    rows = _member_rows(pool.run("column_blocks", timeout=1800), "tp4")
    _assert_verified(rows)
    _assert_paths(rows, SHAPES["tp4"]["shared"])
    assert sorted({r["M"] for r in rows}) == sorted(COLUMN_BLOCKS), rows
    for r in rows:
        assert re.search(r"a8w4_down_prefill_bm\d+_tp", r["path"]), r
        assert r["blocks"] == [COLUMN_BLOCKS[r["M"]]], r
        assert r["blocks_off"] == [(5, ())] and r["path_off"] == r["path"], r
        assert r["mid_quant_off"] == r["mid_quant"], r
        assert r["same"] and r["bits"] == 0, r


# =====================================================================================================================
# DP section: comm_mode="ag_rs" (DP4 attention + TP4 MoE), shape ds_dp4. Every rank passes its own M_r tokens (the
# same M_r on every rank); the layer gathers all world * M_r rows (rank r's at [r * M_r, (r + 1) * M_r)), runs this
# rank's slice of the layer on them and reduce-scatters the partial sums back to the tokens' ranks. Inputs: the whole
# batch generated on rank 0 and broadcast (``_Rank.inputs`` of world * M_r rows), every rank passes its rows. Each
# rank checks its output against its rows of the FP32 reference summed over the group (the acceptance of region 1);
# the outputs differ across ranks, so instead of their cross-rank identity a second call on the same inputs must give
# bitwise the same output. D.1 holds the basic tests (-m basic), the rest is other coverage; the tests that mirror
# region 2's run there for both comm_modes (2.3 D.6, 2.5 D.4, 2.7 D.5, 2.9 D.7, 2.10 D.8, 2.12 D.10, 2.13 D.12,
# 2.15 D.14, 2.16 D.15, 2.18 D.16, 2.22 D.17). Pinned: a Gate/Up kernel
# ran, the shared expert ran, and the communication (dp_comm): before the first Gate/Up kernel one all-gather or a
# fused communication kernel (the rows gathered quantized), after it fused communication kernels (the word "tp" in
# their names, as in region 1) or one reduce-scatter that sums in rank order (never RCCL's ring reduce-scatter), no
# all-reduce; in D.1 and the merged tests also the tier family and the fused kernels the rules give that M (_want, as
# in region 1, the fused entry by the layer's own rule). Not pinned here: which all-gather an M_r takes, and the
# ordered reduce-scatter (on no forward path of ds_dp4): D.2 tests both on the communicator.
# =====================================================================================================================
DP_SHAPE = "ds_dp4"
AG_CA, AG_RCCL = "custom_all_gather", "rccl_all_gather"
RS_CA, RS_RCCL = "custom_reduce_scatter", "rccl_reduce_scatter"
RS_A2A = "rccl_all_to_all"


def dp_comm(path):
    """The communication of an ag_rs path: (entry, exit), None when broken. entry: the one all-gather (AG_CA /
    AG_RCCL), before the first Gate/Up kernel, or FUSED_COMM for no all-gather and a fused communication kernel (the
    word "tp") up to the first Gate/Up kernel; exit: the one reduce-scatter that sums in rank order (RS_CA / RS_A2A),
    after the first Gate/Up kernel, or FUSED_COMM for none and a fused communication kernel after it. None too with
    an all-reduce, with RCCL's reduce-scatter (its ring adds in BF16 hop by hop) and without a Gate/Up kernel.
    """
    kernels = path.split(">")
    first = next(
        (i for i, k in enumerate(kernels) if k.startswith(GATEUP_PREFIX)), None
    )
    if first is None or any(k in (CA, RCCL, RS_RCCL) for k in kernels):
        return None
    fused = [TP_WORD in k.split("_") for k in kernels]
    ags = [i for i, k in enumerate(kernels) if k in (AG_CA, AG_RCCL)]
    rss = [i for i, k in enumerate(kernels) if k in (RS_CA, RS_A2A)]
    if ags:
        entry = kernels[ags[0]] if ags == ags[:1] and ags[0] < first else None
    else:
        entry = FUSED_COMM if any(fused[: first + 1]) else None
    if rss:
        exit_ = kernels[rss[0]] if rss == rss[:1] and rss[0] > first else None
    else:
        exit_ = FUSED_COMM if any(fused[first + 1 :]) else None
    return None if entry is None or exit_ is None else (entry, exit_)


def _dp_known_path(path, shared=True):
    """A path of the ag_rs mode: a Gate/Up kernel, the shared expert's steps (``shared``: with one, else none) and its
    communication (dp_comm)."""
    return (
        gateup_tier(path) is not None
        and has_shared(path) == shared
        and dp_comm(path) is not None
    )


def _dp_full(state, m, g):
    """Input group g of the DP case M_r = m: the whole batch, world * m rows (generated on rank 0 and broadcast)."""
    return state.inputs(DP_SHAPE, SHAPES[DP_SHAPE]["world"] * m, g)


def _dp_mine(state, full):
    """This rank's rows [rank * M_r, (rank + 1) * M_r) of a whole batch (contiguous views)."""
    m = full[0].shape[0] // SHAPES[DP_SHAPE]["world"]
    return tuple(t[state.rank * m : (state.rank + 1) * m] for t in full)


def _dp_reference(state, raw, shared, full):
    """This rank's rows of the FP32 reference of the whole batch (``reference_rank`` summed over the group;
    collective)."""
    m = full[0].shape[0] // SHAPES[DP_SHAPE]["world"]
    ref = _group_reference(state, DP_SHAPE, raw, shared, full)
    return ref[state.rank * m : (state.rank + 1) * m]


def _dp_verify(state, raw, shared, full, y, shape=DP_SHAPE, *, mid_quant):
    """Check this rank's output y against its rows of the reference (``_dp_reference`` of an ag_rs shape, of the
    intermediate quantization its call recorded: ``mid_quant``, _group_reference_mq); whether the whole batch is
    bitwise the same on every rank (collective)."""
    world = SHAPES[shape]["world"]
    m = full[0].shape[0] // world
    ref = _group_reference_mq(state, shape, raw, shared, full, mid_quant)
    res = check(y, ref[state.rank * m : (state.rank + 1) * m])
    res["mid_quant"] = mid_quant
    res["inputs_identical"] = all(_identical(t, state.tp[world][0]) for t in full)
    return res


def _rank_rows(results):
    return [dict(r, rank=rank) for rank, part in enumerate(results) for r in part]


def _assert_dp_verified(rows):
    """Rows of the ag_rs mode: no wait gave up (_assert_no_timeouts), right against the reference, the whole batch the
    same on every rank and, where a row has it, the same bits twice (but after the atomic streaming Down: its BF16
    atomics add in a varying order).
    """
    _assert_no_timeouts(rows)
    bad = [
        r
        for r in rows
        if not (
            r["ok"]
            and r["inputs_identical"]
            and (r.get("repeatable", True) or r.get("atomic", False))
        )
    ]
    assert not bad, "wrong or unrepeatable outputs:\n" + "\n".join(map(str, bad))


# --- D.1 basic tests (-m basic): one M_r per path, each called twice: 1 (decode: the sum in the Down decode kernel),
# 4 (streaming: sum_tp), 32 (streaming: tp_reduce) and 2048 (prefill on 8192 rows: the sum streamed out of the Down);
# each call with the intermediate quantization the table and rules give it (_assert_mid_quant, as in region 1).
DP_BASIC = (1, 4, 32, 2048)


def _job_dp_check(state, tokens):
    layer, raw, shared = state.get(DP_SHAPE)
    world, rows = SHAPES[DP_SHAPE]["world"], []
    for m in tokens:
        full = _dp_full(state, m, 0)
        y = layer.forward(*_dp_mine(state, full)).clone()
        path = ">".join(layer.last_path)
        mq = _mid_quant()
        again = layer.forward(*_dp_mine(state, full))
        row = dict(
            M=m,
            path=path,
            # the watchdog bits of both calls (an again that gave up is no repeatability failure)
            err=layer.poll_errors(),
            want=_want(layer, world * m, dp=True),
            got=_got(path),
            repeatable=torch.equal(y, again),
            **_dp_verify(state, raw, shared, full, y, mid_quant=mq),
        )
        rows.append(dict(row, want_mid_quant=_want_mid_quant(layer, row["want"])))
    return rows


def _assert_dp_paths(rows, shared=True):
    """Every row's path (_job_dp_check): an ag_rs path with the shared expert (``shared``, else without), and what the
    rules give its M_r."""
    bad = [
        r
        for r in rows
        if not (_dp_known_path(r["path"], shared) and _on_rules(r["got"], r["want"]))
    ]
    assert not bad, "paths off the rules:\n" + "\n".join(
        f"rank {r['rank']} M_r={r['M']}: want {r['want']}, got {r['got']}, path {r['path']}"
        for r in bad
    )


@pytest.mark.basic
@pytest.mark.parametrize("m", DP_BASIC, ids=[f"{DP_SHAPE}_m{m}" for m in DP_BASIC])
def test_dp_basic(pool, m):
    rows = _rank_rows(pool.run("dp_check", tokens=[m]))
    _assert_dp_verified(rows)
    _assert_dp_paths(rows)
    _assert_mid_quant(rows)


# --- D.2 the all-gather / reduce-scatter rule ---------------------------------------------------------------------
# Why: neither the all-gather (every M_r of ds_dp4 takes the fused entry, a8w4_quant_ag_tp; the all-gather serves
# where _entry_fuses does not, e.g. with AITER_MEGA_MOE_TP_DP_ENTRY=0) nor the reduce-scatter that sums in rank order
# (reduce_scatter_ordered: every M_r fuses its sum) is on a forward path of ds_dp4, so neither the basic tests nor the
# benchmark run them. The layer's communicator gathers BF16 x [M_r, 5120] with
# int32 / float32 routing on both sides of AG_RCCL_MIN_BYTES (custom below, RCCL from there on) and reduce-scatters
# random BF16 partials [4 M_r, 5120] (exponents spread over 2^-16..2^16, so that the order of the sum shows): the
# custom reduce-scatter where its should_custom_rs takes them (M_r 614, 615), else an all-to-all and the sum on this
# rank (M_r 2048: past its size cap); with the custom communicator off (as where aiter disables it: RCCL, the routing
# packed into one gather; the all-to-all) at M_r 8. The gather exact; the reduce-scatter bitwise the f32 sum of the
# ranks' partials in rank order 0..3, rounded to BF16 once (the DP sum rule).
def _dp_rule_cases(world, hidden):
    """(M_r, all-gather) on both sides of the all-gather threshold of a TP size, BF16 rows of ``hidden``."""
    from aiter.ops.flydsl.mega_moe_tp_gfx942 import AG_RCCL_MIN_BYTES

    # the first M_r whose x reaches the threshold
    ag = -(-AG_RCCL_MIN_BYTES[world] // (2 * hidden))
    return [(ag - 1, AG_CA), (ag, AG_RCCL)]


# M_r whose partials the custom reduce-scatter does not take (should_custom_rs: AITER_CUSTOM_RS_MAX_SIZE, 64 MiB)
DP_RS_A2A_TOKENS = 2048


def _job_dp_comm_rule(state):
    s, dev, rank = SHAPES[DP_SHAPE], state.device, state.rank
    comm, world, H = state.get(DP_SHAPE)[0]._comm, s["world"], s["H"]
    group = state.tp[world][0]
    width = s["topk"] + 1

    def rows_of(r, m):
        gen = torch.Generator(device=dev).manual_seed(SEED + 7919 * r + m)
        x = torch.randint(-8, 9, (m, H), generator=gen, device=dev)
        ids = torch.randint(
            -1, s["E"] + 1, (m, width), generator=gen, device=dev, dtype=torch.int32
        )
        tw = torch.randn((m, width), generator=gen, device=dev)
        return x.to(torch.bfloat16), ids, tw

    def partials(m):
        """This rank's partials [world * m, H] and the rule's sum of its rows (f32, rank order, rounded once)."""
        gen = torch.Generator(device=dev).manual_seed(SEED + 7919 * rank + m + 1)
        exp = torch.randint(-16, 17, (world * m, H), generator=gen, device=dev)
        part = torch.randn((world * m, H), generator=gen, device=dev) * torch.exp2(
            exp.float()
        )
        part = part.to(torch.bfloat16)
        parts = [torch.empty_like(part) for _ in range(world)]
        dist.all_gather(parts, part, group=group)
        mine = slice(rank * m, (rank + 1) * m)
        acc = parts[0][mine].float()
        for p in parts[1:]:
            acc += p[mine].float()
        return part, acc.to(torch.bfloat16)

    cases = [(m, ag, True) for m, ag in _dp_rule_cases(world, H)] + [
        (DP_RS_A2A_TOKENS, AG_RCCL, True),
        (8, AG_RCCL, False),
    ]
    rows = []
    for m, ag, custom in cases:
        part, total = partials(m)
        saved = comm.ca
        if not custom:
            comm.ca = None
        try:
            rs = RS_A2A
            if comm.ca is not None and comm.ca.should_custom_rs(part, 0):
                rs = RS_CA
            got = comm.all_gather(*rows_of(rank, m))
            want = [torch.cat(t) for t in zip(*(rows_of(r, m) for r in range(world)))]
            out = torch.empty((m, H), dtype=torch.bfloat16, device=dev)
            comm.reduce_scatter_ordered(part, out)
            torch.cuda.synchronize(dev)
        finally:
            comm.ca = saved
        rows.append(
            {
                "M_r": m,
                "custom": custom,
                "want": (ag, rs),
                "got": (comm.last_ag, comm.last_rs),
                "gather_exact": all(torch.equal(a, b) for a, b in zip(got, want)),
                "rs_exact": torch.equal(out, total),
            }
        )
    return rows


def test_dp_all_gather_reduce_scatter_rule(pool):
    for rank, rows in enumerate(pool.run("dp_comm_rule")):
        # both reduce-scatters of reduce_scatter_ordered ran
        assert {r["got"][1] for r in rows} == {RS_CA, RS_A2A}, rows
        for r in rows:
            assert (
                r["got"] == r["want"] and r["gather_exact"] and r["rs_exact"]
            ), f"rank {rank}: {r}"


# --- D.3 padding rows -------------------------------------------------------------------------------------------
# Why: the benchmark and the basic tests send real tokens only. Serving pads every rank to the same M_r with rows
# routed to -1 in every column (output 0, no shared expert) and may mask a token's first route (its shared expert
# dropped as well, its other routes kept). Rank r pads its last 0, 1, M_r / 2, M_r rows (the last rank only padding,
# random x in every padding row) and masks the first route of its first real row; M_r 2 (8 rows, past the decode
# tier: sum_tp; padding on the decode tier: 2.15), 300 (streaming: tp_reduce), 1024 (prefill: the sum streamed out of
# the Down).
DP_PAD_TOKENS = (2, 300, 1024)


def _dp_pad(full, m):
    """Pad a whole batch in place as above; returns the padding rows' mask."""
    x, _, ids = full
    pad = torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
    for r, n in enumerate((0, 1, m // 2, m)):
        pad[r * m + m - n : (r + 1) * m] = True
        if n < m:
            ids[r * m, 0] = -1
    ids[pad] = -1
    return pad


def _job_dp_padding(state):
    layer, raw, shared = state.get(DP_SHAPE)
    rows = []
    for m in DP_PAD_TOKENS:
        full = _dp_full(state, m, 1)
        pad = _dp_mine(state, (_dp_pad(full, m),))[0]
        y = layer.forward(*_dp_mine(state, full))
        mq = _mid_quant()
        rows.append(
            dict(
                M=m,
                path=">".join(layer.last_path),
                pads=int(pad.sum()),
                pad_zero=bool((y[pad] == 0).all()),
                err=layer.poll_errors(),
                **_dp_verify(state, raw, shared, full, y, mid_quant=mq),
            )
        )
    return rows


def test_dp_padding_rows(pool):
    rows = _rank_rows(pool.run("dp_padding"))
    _assert_dp_verified(rows)
    for r in rows:
        pads = (0, 1, r["M"] // 2, r["M"])[r["rank"]]
        assert r["pads"] == pads and r["pad_zero"] and _dp_known_path(r["path"]), r


# --- D.7 rejected arguments, ranks disagreeing on M_r: see 2.9 (its ag_rs mode) ------------------------------
def _dp_error_cases(state):
    """The ag_rs mode's cases (name, call, exception type, text of its message) on rank 0, None on the others."""
    layer = state.get(DP_SHAPE)[0]
    if state.rank != 0:
        return None
    s, dev = SHAPES[DP_SHAPE], state.device
    m, H = 8, s["H"]
    x, tw, ids = state.inputs(DP_SHAPE, m, 0, share=False)
    big_m = MAX_TOKENS // s["world"] + 1
    big = (
        torch.zeros((big_m, H), dtype=torch.bfloat16, device=dev),
        tw[:1].expand(big_m, -1).contiguous(),
        ids[:1].expand(big_m, -1).contiguous(),
    )
    cases = [
        ("x dtype", lambda: layer.forward(x.float(), tw, ids), ValueError, "x must be"),
        (
            "x hidden",
            lambda: layer.forward(x[:, :-512].contiguous(), tw, ids),
            ValueError,
            "x must be",
        ),
        (
            "x not contiguous",
            lambda: layer.forward(x.t().contiguous().t(), tw, ids),
            ValueError,
            "x must be",
        ),
        (
            "routing without the shared column",
            lambda: layer.forward(x, tw[:, :-1], ids[:, :-1]),
            ValueError,
            "topk",
        ),
        (
            "routing rows",
            lambda: layer.forward(x, tw[:-1], ids[:-1]),
            ValueError,
            "topk",
        ),
        (
            "ids float",
            lambda: layer.forward(x, tw, ids.float()),
            TypeError,
            "topk_ids",
        ),
        (
            "weights int",
            lambda: layer.forward(x, tw.to(torch.int32), ids),
            TypeError,
            "topk_weights",
        ),
        (
            "x on the CPU",
            lambda: layer.forward(x.cpu(), tw, ids),
            ValueError,
            "is on cpu",
        ),
        (
            "ids on the CPU",
            lambda: layer.forward(x, tw, ids.cpu()),
            ValueError,
            "is on cpu",
        ),
        (
            "M_r > max_local_tokens",
            lambda: layer.forward(*big),
            ValueError,
            "max_local_tokens",
        ),
        (
            "out of the whole batch",
            lambda: layer.forward(
                x,
                tw,
                ids,
                out=torch.empty((s["world"] * m, H), dtype=torch.bfloat16, device=dev),
            ),
            ValueError,
            "out",
        ),
        (
            "out dtype",
            lambda: layer.forward(x, tw, ids, out=x.float()),
            ValueError,
            "out",
        ),
        (
            "out not contiguous",
            lambda: layer.forward(
                x,
                tw,
                ids,
                out=torch.empty((H, m), dtype=torch.bfloat16, device=dev).t(),
            ),
            ValueError,
            "out",
        ),
        (
            "out on the CPU",
            lambda: layer.forward(
                x, tw, ids, out=torch.empty((m, H), dtype=torch.bfloat16)
            ),
            ValueError,
            "out",
        ),
        (
            "forward tail",
            lambda: layer.forward(x, tw, ids, tail=object()),
            ValueError,
            "tail",
        ),
    ]
    return cases


def _job_dp_mismatch(state):
    op = _a8w4_op()
    layer = state.get(DP_SHAPE)[0]
    m = 4 + int(state.rank == SHAPES[DP_SHAPE]["world"] - 1)
    x, tw, ids = state.inputs(DP_SHAPE, m, 0, share=False)
    saved, op.DEBUG_CHECKS = op.DEBUG_CHECKS, True
    try:
        layer.forward(x, tw, ids)
    except ValueError as e:
        return str(e)
    finally:
        op.DEBUG_CHECKS = saved
    return None


# --- D.9 routing dtypes and strides -------------------------------------------------------------------------------
# Why: the benchmark and the tests above pass contiguous int32 ids and float32 weights only. Callers may pass int64
# ids, BF16 weights or column views of a wider buffer; the ag_rs mode converts the routing to contiguous int32 /
# float32 before its all-gather (the ar mode hands it to the op unchanged, which converts it at its entry: 2.23). Each
# variant must give bitwise the output of the contiguous int32 / float32 routing of the same values (M_r 8).
DP_DTYPE_TOKENS = 8


def _job_dp_routing_dtypes(state):
    layer = state.get(DP_SHAPE)[0]
    x, tw, ids = _dp_mine(state, _dp_full(state, DP_DTYPE_TOKENS, 2))
    tw16, width = tw.to(torch.bfloat16), ids.shape[1]
    want = layer.forward(x, tw16.float(), ids)
    wide_tw = torch.cat([tw16.float(), tw16.float()], dim=1)
    wide_ids = torch.cat([ids, ids], dim=1)
    variants = {
        "int64 ids, bf16 weights": (tw16, ids.long()),
        "column views": (wide_tw[:, :width], wide_ids[:, :width]),
    }
    return {
        name: torch.equal(layer.forward(x, w, i), want)
        for name, (w, i) in variants.items()
    }


def test_dp_routing_dtypes(pool):
    for rank, res in enumerate(pool.run("dp_routing_dtypes")):
        assert len(res) == 2 and all(res.values()), (rank, res)


# --- D.11 the sum rule, bitwise -----------------------------------------------------------------------------------
# Why: the basic tests, the benchmark and the tests above check the outputs against the FP32 reference within its
# tolerance, which sums in another order pass too. The rule of the ag_rs mode: every token's output is its home
# rank's sum of the ranks' partials in float32, in rank order 0..world-1, rounded to BF16 once, for every M_r (never
# RCCL's ring reduce-scatter, which adds in BF16 hop by hop). One M_r per fused exit -- 1 (decode), 4 and 25 (sum_tp,
# 25 its largest), 300 (tp_reduce) and 700 (the prefill Down_tp) --: the output must equal bitwise that sum of the
# partials the exit adds. sum_tp and tp_reduce add every rank's single-GPU op output on the whole batch with the
# layer's route rows (its BF16 partial: moe_op._flydsl_moe_a8w4_ptpc_tp with _TPHooks.stream_routes alone, whose
# last reduction is the op's a8w4_route_sum; the op's own streaming Down adds atomically). The prefill Down_tp's
# reduce workgroups sum the route rows into the partials themselves, and its DownTP may round or scale those rows
# otherwise than the single-GPU op's Down: there the partials are those in this rank's down_tp inbox, read right
# after the call (OWN_HOME: BF16 [world, rps, H], rps = ceil(M_r / TT) * TT with the TT of the DownTP the Down was
# compiled with; sender s's partials of this rank's tokens in region (s - rank - 1) % world, its own in region
# world - 1). The decode tier sums its float32 partials inside the Down decode kernel, so there the output must
# equal bitwise this rank's rows of an ar layer on the same weights and batch (whose decode sum follows the same
# order). No error bits, no RCCL reduce-scatter.
DP_RULE_TOKENS = (1, 4, 25, 300, 700)


def _job_dp_sum_rule(state):
    from aiter.ops.flydsl.kernels.mega_moe_tp_gfx942 import down_tp
    from aiter.ops.flydsl.mega_moe_tp_gfx942 import MegaMoeTPGfx942

    op = _a8w4_op()
    layer, raw, shared = state.get(DP_SHAPE)
    world, dev = SHAPES[DP_SHAPE]["world"], state.device
    group, cpu = state.tp[world]
    ar = MegaMoeTPGfx942(
        make_config("ds_layer_tp4", state.rank),
        **to_megamoe_layout(raw),
        **shared_kwargs(shared),
        group=group,
        device=dev,
        cpu_group=cpu,
    )
    compile_down_tp, specs = down_tp.compile_down_tp, []

    def probe(**kw):  # the DownTP the prefill Down_tp is compiled with
        specs.append(kw["tp"])
        return compile_down_tp(**kw)

    def rank_order_sum(parts):
        acc = parts[0].float()
        for p in parts[1:]:
            acc += p.float()
        return acc.to(torch.bfloat16)

    rows = []
    try:
        for m in DP_RULE_TOKENS:
            full = _dp_full(state, m, 1)
            x, tw, ids = full
            specs.clear()
            down_tp.compile_down_tp = probe
            try:
                y = layer.forward(*_dp_mine(state, full)).clone()
            finally:
                down_tp.compile_down_tp = compile_down_tp
            path = ">".join(layer.last_path)
            # before the calls below (the ar layer's, the op's), which record their own
            mq = _mid_quant()
            mine = slice(state.rank * m, (state.rank + 1) * m)
            tier = _want(layer, world * m, dp=True)[0]
            if any(
                re.fullmatch(r"a8w4_down_prefill_bm\d+_tp_rs", k)
                for k in layer.last_path
            ):
                # before any other call: the next one's partials land in the inbox
                assert len(specs) == 1, (path, specs)
                H, tt = x.shape[1], specs[0].TT
                rps = -(-m // tt) * tt
                box = layer._ws.inbox.view(-1)[: world * rps * H].view(world, rps, H)
                regions = [(s - state.rank - 1) % world for s in range(world)]
                ref, want = "inbox", rank_order_sum([box[i, :m] for i in regions])
            elif tier == "decode":
                ref, want = "ar", ar.forward(*full)[mine]
            else:
                part = torch.empty_like(x)
                op._flydsl_moe_a8w4_ptpc_tp(
                    x,
                    layer._weights,
                    tw.float().contiguous(),
                    ids.int().contiguous(),
                    output=part,
                    swiglu_limit=layer._limit,
                    hooks=op._TPHooks(stream_routes=True),
                )
                parts = [torch.empty_like(part) for _ in range(world)]
                dist.all_gather(parts, part, group=group)
                ref, want = "op", rank_order_sum([p[mine] for p in parts])
            rows.append(
                dict(
                    M=m,
                    tier=tier,
                    ref=ref,
                    path=path,
                    rule=torch.equal(y, want),
                    bits=layer.poll_errors() | ar.poll_errors(),
                    **_dp_verify(state, raw, shared, full, y, mid_quant=mq),
                )
            )
    finally:
        ar.close()
    return rows


def test_dp_sum_rule(pool):
    rows = _rank_rows(pool.run("dp_sum_rule"))
    _assert_dp_verified(rows)
    assert {r["tier"] for r in rows} == {"decode", "stream", "prefill"}, rows
    bad = [
        r
        for r in rows
        if not (r["rule"] and r["bits"] == 0 and RS_RCCL not in r["path"].split(">"))
    ]
    assert not bad, "off the sum rule:\n" + "\n".join(map(str, bad))


# --- D.13 the fused entry's rows, bitwise ---------------------------------------------------------------------------
# Why: the benchmark's and the tests' rows are Gaussian, and the tests above check outputs within the FP32 reference's
# tolerance (D.11 bitwise, on such rows only): none has a row whose scale takes quant_ag_tp's IEEE division (below
# SCALE_MIN, huge or NaN) or one dense in FP8 rounding ties, where a one-ulp slip of its corrected quotient shows.
# Here the rows a8w4_quant_ag_tp gathers on every rank (each rank's rows quantized by itself, with their routing) must
# be bitwise the op's input quantization of the whole batch (moe_op._quantize, the op's own entry) and its
# routing, with no error bits: rows of 0, -0, huge, tiny, inf and NaN peaks, rows peaking on both sides of
# 240 * SCALE_MIN and at mantissas 1.875 and 1.5 (some 300 quotients a row on FP8 rounding ties, some 50 within one
# f32 ulp of one), the rest at scales spread over e^(3 N(0, 1)); M_r 1, 5 and 1100 (more than one row quad per
# workgroup).
DP_ENTRY_TOKENS = (1, 5, 1100)


def _job_dp_entry_bitwise(state):
    op = _a8w4_op()
    layer = state.get(DP_SHAPE)[0]
    world, dev = SHAPES[DP_SHAPE]["world"], state.device
    cpu = state.tp[world][1]
    rows = []
    for m in DP_ENTRY_TOKENS:
        M = world * m
        x, tw, ids = _dp_full(state, m, 0)
        # the same on every rank: rank 0's batch and a CPU generator
        gen = torch.Generator().manual_seed(SEED + m)
        x = (x.float() * torch.exp(torch.randn(M, 1, generator=gen) * 3).to(dev)).to(
            torch.bfloat16
        )
        peaks = (0.0, -0.0, 3.0e38, 1.0e-38, float("inf"), float("nan"))
        # Gaussian rows scaled to a peak: both sides of 240 * SCALE_MIN; mantissas 1.875 (exact FP8 ties) and 1.5
        scaled = (2.0e-16, 2.1e-16, 15.0, 3.0)
        base = x.float()
        for i, v in enumerate(peaks + scaled):
            r = (i * 7) % M
            if i >= len(peaks):
                x[r] = (base[r] / base[r].abs().max() * v).to(torch.bfloat16)
                continue
            x[r] = v
            if v > 1:
                x[r, ::3] = -v
        ids32, tw32 = ids.to(torch.int32).contiguous(), tw.float().contiguous()
        mine = slice(state.rank * m, (state.rank + 1) * m)
        # no exit between these calls: a rank refills its peers' inboxes once every peer's call ended (rule 3)
        torch.cuda.synchronize(dev)
        dist.barrier(group=cpu)
        xq, xs, ido, two = layer._quant_gather(M, x[mine], ids32[mine], tw32[mine])
        ref_q, ref_s = op._quantize(x, M, layer.cfg.model_dim, "bf16")
        rows.append(
            {
                "M": m,
                "q": torch.equal(xq.view(torch.uint8), ref_q.view(torch.uint8)),
                "s": torch.equal(xs.view(torch.int32), ref_s.view(torch.int32)),
                "ids": torch.equal(ido, ids32),
                "tw": torch.equal(two.view(torch.int32), tw32.view(torch.int32)),
                "bits": layer.poll_errors(),
            }
        )
    torch.cuda.synchronize(dev)
    dist.barrier(group=cpu)
    return rows


def test_dp_entry_bitwise(pool):
    rows = _rank_rows(pool.run("dp_entry_bitwise"))
    assert len(rows) == POOL_WORLD * len(DP_ENTRY_TOKENS), rows
    _assert_no_timeouts(rows)
    bad = [
        r
        for r in rows
        if not (r["q"] and r["s"] and r["ids"] and r["tw"] and r["bits"] == 0)
    ]
    assert not bad, "entry rows off the op's quantization:\n" + "\n".join(map(str, bad))


# =====================================================================================================================
# Region 3: benchmark (python <this file> [--cases ...]) -- after the last test
#
# The 51 SPEC cases {tp2, tp4, ds_layer_tp4} x M in {1, 2, 4, ..., 32768} + {48}. Cold-cache protocol: before every
# timed call a 512 MiB flush, an idle gap longer than any implementation's host issue time and a 128-byte custom
# all-reduce aligning the ranks; one call = forward + its cross-rank sum; per call the slowest rank; median of ITERS
# calls over GROUPS input groups. The implementations alternate call by call in one process:
#   mega_moe_tp_gfx942 (MF_METRIC): this implementation;
#   mega_tp_m7 (MF_REF, tp2 / tp4, the first MF_REF of those cases): M7's MegaMoeTPGfx942 (fused communication),
#       loaded from $MEGA_TP_M7_SRC (an aiter tree at tag mega-tp-a8w4-M7) by _TreeLoader;
#   a8w4_shared_ar (MF_REF, every case): the reference single-GPU op, flydsl_moe_a8w4_ptpc of moe-a8w4-roofline M32
#       (f495a13d7), loaded from $MEGA_TP_REF_SRC (an aiter tree at that commit) by _TreeLoader (its moe_a8w4 and
#       gfx9_fp8 A8W4 kernel modules always that tree's, never this tree's), and an all-reduce with the rule frozen in
#       REF_AR_RCCL_MIN_BYTES (the faster of aiter's custom all-reduce and RCCL; not imported from the
#       implementation).
# Every timed output passes the acceptance check against the FP32 reference and is bitwise identical over the ranks.
# flops per rank and call: tp2 / tp4 6 M topk H I, ds_layer_tp4 6 M H (topk I + I) (I the real per-rank inter_dim);
# bytes per rank and call: the selected experts' weights (ds_layer_tp4: and the shared expert's) in each
# implementation's own layout, x read and y written.
# =====================================================================================================================
OURS, M7, REF = "mega_moe_tp_gfx942", "mega_tp_m7", "a8w4_shared_ar"
BENCH_SHAPES = ("tp2", "tp4", "ds_layer_tp4")
M7_SHAPES = ("tp2", "tp4")
TOKENS = sorted({1 << i for i in range(16)} | {48})
CASES = [f"{shape}_m{M}" for shape in BENCH_SHAPES for M in TOKENS]
WARMUP, ITERS, GROUPS = 3, 30, 4
FLUSH_BYTES, IDLE_US = 512 << 20, 200
HBM_BYTES_PER_S, FP8_FLOPS = 5.3e12, 606e12  # MI308X
# a8w4_shared_ar's all-reduce: custom below these bytes (where should_custom_ar accepts), RCCL from there on.
REF_AR_RCCL_MIN_BYTES = {2: 6 << 20, 4: 13 << 20}
M7_ENV, M7_PACKAGE = "MEGA_TP_M7_SRC", "_mega_tp_m7"
# M7's own modules (aiter.ops.flydsl.<name>, and everything under the prefixes): always loaded from M7's files.
M7_OWN = (
    "mega_moe_tp_gfx942",
    "moe_a8w4",
    "mega_moe_tp",
    "communication_ops_host_utils",
)
M7_OWN_PREFIXES = ("kernels.moe_a8w4.", "kernels.mega_moe_tp_gfx942.")
# a8w4_shared_ar / a8w4_shared_agrs's single-GPU op, from an aiter tree at moe-a8w4-roofline M32 (f495a13d7). Its own
# modules (aiter.ops.flydsl.<name>), always loaded from that tree's files: the op (REF_OWN) and its gfx9_fp8 A8W4
# kernel modules (REF_OWN_KERNELS).
REF_ENV, REF_PACKAGE = "MEGA_TP_REF_SRC", "_mega_tp_ref"
REF_OWN = ("moe_a8w4",)
REF_OWN_KERNELS = re.compile(r"kernels\.moe_gemm_2stage\.gfx9_fp8\.\w+_a8w4")


def _m7_own(name):
    return name in M7_OWN or name.startswith(M7_OWN_PREFIXES)


def _ref_own(name):
    return name in REF_OWN or REF_OWN_KERNELS.fullmatch(name) is not None


class _TreeLoader(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Imports ``<package>.<name>`` from ``<src>/aiter/ops/flydsl/<name>`` of another aiter tree (M7's, the reference
    op's): the modules ``own(name)`` accepts, packages and modules whose file differs from the tree's (or that the
    tree lacks) are loaded from ``src``'s file with ``aiter.ops.flydsl.`` in their source pointing to ``package``
    (packages are always ``src``'s: an alias would attach ``src``'s submodules to the tree's package; the root package
    is left empty); every other module is an alias of the tree's byte-identical module (gfx9_fp8 common / moe_reduce,
    tensor_shim, communication utils, ...), sharing its state. Imports from outside aiter.ops.flydsl (aiter.dist's
    CustomAllreduce, aiter.fused_moe's moe_sorting, ...) are the tree's.
    """

    def __init__(self, package, src, tree, own):
        self.package, self.own = package, own
        self.src, self.tree, self.aliases, self.specs = Path(src), Path(tree), {}, {}

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.package and not fullname.startswith(self.package + "."):
            return None
        rel = fullname[len(self.package) + 1 :]
        base = self.src.joinpath(*rel.split(".")) if rel else self.src
        if (base / "__init__.py").is_file():
            return importlib.util.spec_from_file_location(
                fullname,
                base / "__init__.py",
                loader=self,
                submodule_search_locations=[str(base)],
            )
        file = base.with_suffix(".py")
        if not file.is_file():
            return None
        tree = self.tree.joinpath(*rel.split(".")).with_suffix(".py")
        own = self.own(rel)
        if not own and tree.is_file() and tree.read_bytes() == file.read_bytes():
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
        if name in self.aliases:  # the import system replaced the tree module's spec
            module.__spec__ = self.specs[name]
            return
        if name == self.package:
            return
        file = module.__spec__.origin
        src = re.sub(
            r"\baiter\.ops\.flydsl\.",
            self.package + ".",
            Path(file).read_text(encoding="utf-8"),
        )
        exec(compile(src, file, "exec"), module.__dict__)  # noqa: S102 (src's file)


_TREES = {}


def _load_tree(env, package, own, name, what):
    """``<package>.<name>`` (imported once per process) from the aiter tree at ``$env`` (``what``) by a _TreeLoader
    with ``own``; returns it, the own modules imported with it ({name: file}, each asserted to be that tree's file,
    not an alias of this tree's module) and a SHA-256 over their names and bytes (the first 16 hex digits).
    """
    if package not in _TREES:
        import hashlib

        src = os.environ.get(env)
        if not src:
            raise RuntimeError(f"{env} is not set ({what})")
        import aiter.ops.flydsl as tree

        flydsl = Path(src) / "aiter" / "ops" / "flydsl"
        loader = _TreeLoader(package, flydsl, Path(tree.__file__).parent, own)
        sys.meta_path.insert(0, loader)
        mod = importlib.import_module(f"{package}.{name}")
        root, files, digest = flydsl.resolve(), {}, hashlib.sha256()
        for full in sorted(n for n in sys.modules if n.startswith(package + ".")):
            module, rel = sys.modules[full], full[len(package) + 1 :]
            if own(rel):
                origin = Path(module.__file__).resolve()
                mine = module.__name__ == full and origin.is_relative_to(root)
                assert mine, (full, origin)
                files[rel] = origin
                digest.update(rel.encode() + b"\0" + origin.read_bytes())
        _TREES[package] = mod, files, digest.hexdigest()[:16]
    return _TREES[package]


def _load_m7():
    """M7's ``mega_moe_tp_gfx942`` module (once per process), from ``$MEGA_TP_M7_SRC`` (see _TreeLoader)."""
    mod, files, _ = _load_tree(
        M7_ENV,
        M7_PACKAGE,
        _m7_own,
        "mega_moe_tp_gfx942",
        "an aiter tree at mega-tp-a8w4-M7",
    )
    assert {"mega_moe_tp_gfx942", "moe_a8w4"} <= files.keys(), sorted(files)
    return mod


def _load_ref():
    """The reference single-GPU op of a8w4_shared_ar / a8w4_shared_agrs (once per process): moe-a8w4-roofline M32's
    ``moe_a8w4`` module (flydsl_moe_a8w4_ptpc, prepare_moe_a8w4_ptpc_weight, last_path) from ``$MEGA_TP_REF_SRC``
    (see _TreeLoader), and a description of its own modules (the op and the gfx9_fp8 A8W4 kernel modules it
    imported, all that tree's files)."""
    mod, files, digest = _load_tree(
        REF_ENV,
        REF_PACKAGE,
        _ref_own,
        "moe_a8w4",
        "an aiter tree at moe-a8w4-roofline M32, f495a13d7",
    )
    kernels = sorted(n.rsplit(".", 1)[1] for n in files if REF_OWN_KERNELS.fullmatch(n))
    assert "moe_a8w4" in files and kernels, sorted(files)
    return mod, f"{mod.__file__} own={len(files)} ({','.join(kernels)}) sha256={digest}"


class _RefAR:
    """a8w4_shared_ar's all-reduce: aiter's CustomAllreduce below REF_AR_RCCL_MIN_BYTES[world] bytes where its
    should_custom_ar accepts the tensor, RCCL otherwise. Its 128-byte custom all-reduce also aligns the ranks before
    every timed call."""

    def __init__(self, group, cpu_group, device, world):
        from aiter.dist.device_communicators.custom_all_reduce import (
            CustomAllreduce,
            IPCBufferPool,
        )

        self.group, self.cpu_group, self.device = group, cpu_group, device
        self.min_rccl = REF_AR_RCCL_MIN_BYTES[world]
        # The pool's store keys use a per-process counter; align it, as the ranks made different pools before.
        seq = torch.tensor([IPCBufferPool._pool_seq], dtype=torch.int64)
        dist.all_reduce(seq, op=dist.ReduceOp.MAX, group=cpu_group)
        IPCBufferPool._pool_seq = int(seq.item())
        self.ca = CustomAllreduce(group=cpu_group, device=device)
        assert not self.ca.disabled, "custom all-reduce disabled"
        self.tiny = torch.ones(64, dtype=torch.bfloat16, device=device)
        self.last = None

    def __call__(self, y):
        if y.numel() * y.element_size() < self.min_rccl and self.ca.should_custom_ar(y):
            self.last = CA
            return self.ca.custom_all_reduce(y)
        self.last = RCCL
        dist.all_reduce(y, group=self.group)
        return y

    def barrier(self):
        self.ca.custom_all_reduce(self.tiny)

    def close(self):
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.cpu_group)
        self.ca.close()


def _weight_bytes(weights):
    """(bytes per routed expert, bytes of the shared expert) of a prepared weight object, from its tensor fields
    (``shared_*``: the shared expert)."""
    routed = shared = 0
    for name, t in vars(weights).items():
        if isinstance(t, torch.Tensor):
            if name.startswith("shared_"):
                shared += t.numel() * t.element_size()
            else:
                routed += t.numel() * t.element_size()
    return routed / weights.experts, shared


def _cycles_per_us():
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
        enable_timing=True
    )
    torch.cuda._sleep(1000)
    start.record()
    torch.cuda._sleep(1_000_000)
    end.record()
    torch.cuda.synchronize()
    return 1_000_000 / (start.elapsed_time(end) * 1e3)


def _host_us(fn, cycles_per_us):
    """Median host time to issue one call, with the GPU idle long enough that the queue never pushes back."""
    times = []
    for i in range(5):
        torch.cuda._sleep(int(20_000 * cycles_per_us))
        began = time.perf_counter()
        fn(i % GROUPS)
        times.append((time.perf_counter() - began) * 1e6)
        torch.cuda.synchronize()
    return statistics.median(times)


def _q(values, q):
    v = sorted(values)
    return v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))]


def _job_bench_setup(state, shape):
    state.release()
    if not state.member(shape):
        return None
    ref_op, ref_info = _load_ref()

    began = time.time()
    s = SHAPES[shape]
    state.layers[shape] = state.build(shape)
    _, raw, shared = state.layers[shape]
    group, cpu = state.tp[s["world"]]
    bench = state.bench = {
        "shape": shape,
        "m7": None,
        "ar": _RefAR(group, cpu, state.device, s["world"]),
        "ref": ref_op.prepare_moe_a8w4_ptpc_weight(
            raw["w1"],
            raw["w1_scale"],
            raw["w2"],
            raw["w2_scale"],
            **shared_kwargs(shared),
        ),
        "cycles": _cycles_per_us(),
        "flush": torch.empty(
            FLUSH_BYTES // 4, dtype=torch.float32, device=state.device
        ),
    }
    m7_file = ""
    if shape in M7_SHAPES:
        m7 = _load_m7()
        bench["m7"] = m7.MegaMoeTPGfx942(
            m7.MegaMoeTPConfig(**config_args(shape, state.rank)),
            **to_megamoe_layout(raw),
            group=group,
            device=state.device,
            cpu_group=cpu,
        )
        m7_file = m7.__file__
    torch.cuda.synchronize(state.device)
    return {
        "took": round(time.time() - began, 1),
        "m7": m7_file,
        "ref": ref_info,
        "cycles_per_us": round(bench["cycles"], 1),
    }


def _job_bench(state, case, warmup, iters):
    shape, M = parse_case(case)
    if not state.member(shape):
        return None
    bench = state.bench
    if bench is None or bench["shape"] != shape:
        raise RuntimeError(f"bench_setup({shape!r}) has not run")
    ref_op = _load_ref()[0]

    s, dev = SHAPES[shape], state.device
    layer, raw, shared = state.layers[shape]
    group, cpu = state.tp[s["world"]]
    ar, m7, ref_w, H, k = bench["ar"], bench["m7"], bench["ref"], s["H"], s["topk"]
    groups = [state.inputs(shape, M, g) for g in range(GROUPS)]
    bufs = [
        torch.empty((M, H), dtype=torch.bfloat16, device=dev) for _ in range(GROUPS)
    ]

    def ref(g):
        x, tw, ids = groups[g]
        ref_op.flydsl_moe_a8w4_ptpc(
            x, ref_w, tw, ids, output=bufs[g], swiglu_limit=s["limit"] or 0.0
        )
        return ar(bufs[g])

    impls, weights = {OURS: lambda g: layer.forward(*groups[g])}, {OURS: layer._weights}
    if m7 is not None:
        impls[M7], weights[M7] = (lambda g: m7.forward(*groups[g])), m7._weights
    impls[REF], weights[REF] = ref, ref_w

    def path_of(impl):
        if impl == OURS:
            return ">".join(layer.last_path)
        if impl == M7:
            return ">".join(m7.last_path)
        return ">".join([*ref_op.last_path, ar.last])

    last, paths = {n: [None] * GROUPS for n in impls}, {}
    dist.barrier(group=cpu)
    for i in range(warmup):
        for impl, fn in impls.items():
            ar.barrier()
            last[impl][i % GROUPS] = fn(i % GROUPS)
            paths.setdefault(impl, path_of(impl))
        torch.cuda.synchronize(dev)
        dist.barrier(group=cpu)
    host = {
        impl: _host_us(
            lambda g, fn=fn, impl=impl: (
                ar.barrier(),
                last[impl].__setitem__(g, fn(g)),
            ),
            bench["cycles"],
        )
        for impl, fn in impls.items()
    }
    idle = torch.tensor([max(IDLE_US, 2 * max(host.values()))], dtype=torch.float64)
    dist.all_reduce(idle, op=dist.ReduceOp.MAX, group=cpu)
    idle_us = float(idle.item())
    sleep_cycles = int(idle_us * bench["cycles"])
    torch.cuda.synchronize(dev)
    dist.barrier(group=cpu)
    events = {impl: [] for impl in impls}
    for i in range(iters):
        g = i % GROUPS
        for impl, fn in impls.items():
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            bench["flush"].zero_()
            torch.cuda._sleep(sleep_cycles)
            ar.barrier()
            start.record()
            last[impl][g] = fn(g)
            end.record()
            events[impl].append((start, end))
    torch.cuda.synchronize(dev)

    res = {}
    for impl, pairs in events.items():
        mine = torch.tensor(
            [a.elapsed_time(b) * 1e3 for a, b in pairs], dtype=torch.float64, device=dev
        )
        every = [torch.empty_like(mine) for _ in range(s["world"])]
        dist.all_gather(every, mine, group=group)
        worst = torch.stack(every).max(0).values.tolist()
        per_expert, shared_bytes = _weight_bytes(weights[impl])
        res[impl] = {
            "us": statistics.median(worst),
            "p10": _q(worst, 0.1),
            "p90": _q(worst, 0.9),
            "rank0_us": statistics.median(every[0].tolist()),
            "path": paths[impl],
            "host_us": host[impl],
            "ok": True,
            "identical": True,
            "inputs_identical": True,
            "calc_diff": 0.0,
            "err_ratio": 0.0,
            "error_flag": 0,
            "bytes": statistics.mean(
                ids[:, :k].unique().numel() * per_expert + shared_bytes + M * H * 2 * 2
                for _, _, ids in groups
            ),
        }
    for impl, obj in ((OURS, layer), (M7, m7)):
        if impl in res:
            res[impl]["error_flag"] = max(
                int(obj.error_flag().abs().max().item()), int(obj.poll_errors())
            )
    # every timed output: the FP32 reference summed over the group, bitwise identity over the ranks
    for g, inputs in enumerate(groups):
        ref_y = _group_reference(state, shape, raw, shared, inputs)
        same_inputs = all(_identical(t, group) for t in inputs)
        for impl in impls:
            st, r = res[impl], check(last[impl][g], ref_y)
            st["ok"] = st["ok"] and bool(r["ok"])
            st["calc_diff"] = max(st["calc_diff"], r["calc_diff"])
            st["err_ratio"] = max(st["err_ratio"], r["err_ratio"])
            st["identical"] = st["identical"] and _identical(last[impl][g], group)
            st["inputs_identical"] = st["inputs_identical"] and same_inputs
        del ref_y
    inter = (k + 1) * s["I"] if s["shared"] else k * s["I"]
    return {
        "case": case,
        "flops": 6 * M * H * inter,
        "idle_us": idle_us,
        "impls": res,
    }


def _report(case, r, failures):
    shape, M = parse_case(case)
    s, flops, impls = SHAPES[shape], r["flops"], r["impls"]
    ours = impls[OURS]

    def good(st):
        return (
            st["ok"]
            and st["identical"]
            and st["inputs_identical"]
            and not st["error_flag"]
        )

    def util(st):
        t = st["us"] * 1e-6
        bw, fl = st["bytes"] / t, flops / t
        return (
            f"{bw / 1e12:.2f}TB/s({bw / HBM_BYTES_PER_S * 100:.1f}%),"
            f"{fl / 1e12:.1f}TFLOPS({fl / FP8_FLOPS * 100:.1f}%)"
        )

    if good(ours):
        print(
            f"MF_METRIC case={case} value={ours['us']:.2f} unit=us flops={flops} bytes={ours['bytes']:.0f}",
            flush=True,
        )
    else:
        failures.append(case)
        print(f"FAIL case={case} impl={OURS} {ours}", flush=True)
    for impl in (M7, REF):  # mf keeps the first MF_REF impl of a case: M7 first
        if impl not in impls:
            continue
        st, extra = impls[impl], ""
        if not good(st):
            extra = " ok=0"
            failures.append(f"{case}:{impl}")
            print(f"FAIL case={case} impl={impl} {st}", flush=True)
        print(
            f"MF_REF case={case} impl={impl} value={st['us']:.2f} unit=us flops={flops} bytes={st['bytes']:.0f} "
            f"ratio={ours['us'] / st['us']:.3f}{extra}",
            flush=True,
        )
    w = s["world"]
    # bytes a rank sends (and receives) in a ring-equivalent all-reduce
    xgmi = 2 * (w - 1) / w * M * s["H"] * 2
    times = " ".join(
        f"{impl}={st['us']:.2f}us(p10={st['p10']:.2f},p90={st['p90']:.2f},rank0={st['rank0_us']:.2f},"
        f"{util(st)})"
        for impl, st in impls.items()
    )
    ratios = " ".join(
        f"ratio_{impl}={ours['us'] / st['us']:.3f}"
        for impl, st in impls.items()
        if impl != OURS
    )
    refs = " ".join(
        f"path_{impl}={st['path']}" for impl, st in impls.items() if impl != OURS
    )
    host = ",".join(f"{impl}:{st['host_us']:.0f}" for impl, st in impls.items())
    print(
        f"INFO case={case} I={s['I']} path={ours['path']} {times} {ratios} "
        f"check=calc_diff:{ours['calc_diff']:.2e},err_ratio:{ours['err_ratio'] * 100:.2f}%,"
        f"identical:{int(ours['identical'])},inputs_identical:{int(ours['inputs_identical'])},"
        f"error_flag:{ours['error_flag']} xgmi_bytes={xgmi:.0f} xgmi_GBps={xgmi / ours['us'] / 1e3:.1f} "
        f"host_us={host} idle_us={r['idle_us']:.0f} {refs}",
        flush=True,
    )


# --- DP cases: ds_dp4 (comm_mode ag_rs) x M_r in {1, 2, 4, ..., 8192} + {12}, after the 51 AR cases -------------------
# The same protocol; one call = forward of this rank's M_r tokens (all-gather, the layer on all world * M_r rows,
# reduce-scatter), per call the slowest rank. Inputs: the whole batch (world * M_r real tokens) generated on rank 0 and
# broadcast, rank r passes its rows [r * M_r, (r + 1) * M_r). The implementations alternate call by call:
#   mega_moe_tp_gfx942 (MF_METRIC): this implementation, comm_mode ag_rs;
#   a8w4_shared_agrs (MF_REF, the only one): a8w4_shared_ar's single-GPU op (moe-a8w4-roofline M32's
#       flydsl_moe_a8w4_ptpc, from $MEGA_TP_REF_SRC) on the gathered rows between an all-gather
#       and a reduce-scatter with the rules frozen in REF_AG_RCCL_MIN_BYTES / REF_RS_RCCL_MIN_BYTES (the faster of
#       aiter's custom collectives and RCCL; not imported from the implementation).
# Every timed output passes the acceptance check against this rank's rows of the FP32 reference (the group's sum over
# the whole batch); this implementation's second call on each input group gives bitwise the same output (the
# reference's is printed on the INFO line, not required: the reference's single-GPU op adds atomically in its
# streaming tier, moe-a8w4-roofline's streaming Down at 16-1536 rows per rank). flops per rank and call:
# 6 (world M_r) H (topk I + I); bytes per rank and call: the weights of the experts the whole batch selects and the
# shared expert's in each implementation's own layout, x_local read and y written.
DP_REF = "a8w4_shared_agrs"
DP_TOKENS = sorted({1 << i for i in range(14)} | {12})
DP_CASES = [f"{DP_SHAPE}_m{m}" for m in DP_TOKENS]
# a8w4_shared_agrs's all-gather: one custom_all_gatherv of x and the routing below these bytes of x per rank (where it
# takes them), else RCCL for x and the custom gather (RCCL where it declines) for the routing; its reduce-scatter:
# custom below these bytes of partials (where should_custom_rs accepts), RCCL from there on.
REF_AG_RCCL_MIN_BYTES = {4: 6 << 20}
REF_RS_RCCL_MIN_BYTES = {4: 26 << 20}


class _RefAGRS(_RefAR):
    """a8w4_shared_agrs's collectives on ``_RefAR``'s custom communicator (whose 128-byte all-reduce also aligns the
    ranks before every timed call)."""

    def __init__(self, group, cpu_group, device, world):
        super().__init__(group, cpu_group, device, world)
        self.world = world
        self.min_rccl_ag = REF_AG_RCCL_MIN_BYTES[world]
        self.min_rccl_rs = REF_RS_RCCL_MIN_BYTES[world]
        self.last_ag = self.last_rs = None

    def all_gather(self, x, ids, tw):
        m, world = x.shape[0], self.world
        if x.numel() * x.element_size() < self.min_rccl_ag:
            got = self.ca.custom_all_gatherv([x, ids, tw])
            if got is not None:
                self.last_ag = AG_CA
                return tuple(got)
        xs = x.new_empty((world * m, x.shape[1]))
        dist.all_gather_into_tensor(xs, x, group=self.group)
        got = self.ca.custom_all_gatherv([ids, tw])
        if got is None:
            k = ids.shape[1]
            every = ids.new_empty((world * m, 2 * k))
            packed = torch.cat([ids, tw.view(torch.int32)], dim=1)
            dist.all_gather_into_tensor(every, packed, group=self.group)
            got = (
                every[:, :k].contiguous(),
                every[:, k:].contiguous().view(torch.float32),
            )
        self.last_ag = AG_RCCL
        return (xs, *got)

    def reduce_scatter(self, part, out):
        nbytes = part.numel() * part.element_size()
        if nbytes < self.min_rccl_rs and self.ca.should_custom_rs(part, 0):
            self.ca.custom_reduce_scatter(part, out, 0)
            self.last_rs = RS_CA
        else:
            dist.reduce_scatter_tensor(out, part, group=self.group)
            self.last_rs = RS_RCCL
        return out


def _job_bench_dp_setup(state):
    state.release()
    if not state.member(DP_SHAPE):
        return None
    ref_op, ref_info = _load_ref()

    began = time.time()
    s = SHAPES[DP_SHAPE]
    state.layers[DP_SHAPE] = state.build(DP_SHAPE)
    _, raw, shared = state.layers[DP_SHAPE]
    group, cpu = state.tp[s["world"]]
    bench = state.bench = {
        "shape": DP_SHAPE,
        "m7": None,
        "ar": _RefAGRS(group, cpu, state.device, s["world"]),
        "ref": ref_op.prepare_moe_a8w4_ptpc_weight(
            raw["w1"],
            raw["w1_scale"],
            raw["w2"],
            raw["w2_scale"],
            **shared_kwargs(shared),
        ),
        "cycles": _cycles_per_us(),
        "flush": torch.empty(
            FLUSH_BYTES // 4, dtype=torch.float32, device=state.device
        ),
    }
    torch.cuda.synchronize(state.device)
    return {
        "took": round(time.time() - began, 1),
        "ref": ref_info,
        "cycles_per_us": round(bench["cycles"], 1),
    }


def _job_bench_dp(state, case, warmup, iters):
    shape, m = parse_case(case)
    if not state.member(shape):
        return None
    bench = state.bench
    if shape != DP_SHAPE or bench is None or bench["shape"] != shape:
        raise RuntimeError(f"bench_dp_setup has not run for {case!r}")
    ref_op = _load_ref()[0]

    s, dev = SHAPES[shape], state.device
    layer, raw, shared = state.layers[shape]
    group, cpu = state.tp[s["world"]]
    comm, ref_w, H, k, world = bench["ar"], bench["ref"], s["H"], s["topk"], s["world"]
    fulls = [_dp_full(state, m, g) for g in range(GROUPS)]
    groups = [_dp_mine(state, full) for full in fulls]
    parts = [
        torch.empty((world * m, H), dtype=torch.bfloat16, device=dev)
        for _ in range(GROUPS)
    ]
    outs = [
        torch.empty((m, H), dtype=torch.bfloat16, device=dev) for _ in range(GROUPS)
    ]

    def ref(g):
        x, tw, ids = groups[g]
        xs, ids_all, tw_all = comm.all_gather(x, ids, tw)
        ref_op.flydsl_moe_a8w4_ptpc(
            xs,
            ref_w,
            tw_all,
            ids_all,
            output=parts[g],
            swiglu_limit=s["limit"] or 0.0,
        )
        return comm.reduce_scatter(parts[g], outs[g])

    impls = {OURS: lambda g: layer.forward(*groups[g]), DP_REF: ref}
    weights = {OURS: layer._weights, DP_REF: ref_w}

    def path_of(impl):
        if impl == OURS:
            return ">".join(layer.last_path)
        return ">".join([comm.last_ag, *ref_op.last_path, comm.last_rs])

    last, paths = {n: [None] * GROUPS for n in impls}, {}
    dist.barrier(group=cpu)
    for i in range(warmup):
        for impl, fn in impls.items():
            comm.barrier()
            last[impl][i % GROUPS] = fn(i % GROUPS)
            paths.setdefault(impl, path_of(impl))
        torch.cuda.synchronize(dev)
        dist.barrier(group=cpu)
    host = {
        impl: _host_us(
            lambda g, fn=fn, impl=impl: (
                comm.barrier(),
                last[impl].__setitem__(g, fn(g)),
            ),
            bench["cycles"],
        )
        for impl, fn in impls.items()
    }
    idle = torch.tensor([max(IDLE_US, 2 * max(host.values()))], dtype=torch.float64)
    dist.all_reduce(idle, op=dist.ReduceOp.MAX, group=cpu)
    idle_us = float(idle.item())
    sleep_cycles = int(idle_us * bench["cycles"])
    torch.cuda.synchronize(dev)
    dist.barrier(group=cpu)
    events = {impl: [] for impl in impls}
    for i in range(iters):
        g = i % GROUPS
        for impl, fn in impls.items():
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            bench["flush"].zero_()
            torch.cuda._sleep(sleep_cycles)
            comm.barrier()
            start.record()
            last[impl][g] = fn(g)
            end.record()
            events[impl].append((start, end))
    torch.cuda.synchronize(dev)

    res = {}
    for impl, pairs in events.items():
        mine = torch.tensor(
            [a.elapsed_time(b) * 1e3 for a, b in pairs], dtype=torch.float64, device=dev
        )
        every = [torch.empty_like(mine) for _ in range(world)]
        dist.all_gather(every, mine, group=group)
        worst = torch.stack(every).max(0).values.tolist()
        per_expert, shared_bytes = _weight_bytes(weights[impl])
        res[impl] = {
            "us": statistics.median(worst),
            "p10": _q(worst, 0.1),
            "p90": _q(worst, 0.9),
            "rank0_us": statistics.median(every[0].tolist()),
            "path": paths[impl],
            "host_us": host[impl],
            "ok": True,
            "repeatable": True,
            "inputs_identical": True,
            "calc_diff": 0.0,
            "err_ratio": 0.0,
            "error_flag": 0,
            "bytes": statistics.mean(
                ids[:, :k].unique().numel() * per_expert + shared_bytes + m * H * 2 * 2
                for _, _, ids in fulls
            ),
        }
    res[OURS]["error_flag"] = max(
        int(layer.error_flag().abs().max().item()), int(layer.poll_errors())
    )
    # every timed output: this rank's rows of the FP32 reference; then a second call on the same inputs
    for g, full in enumerate(fulls):
        ref_y = _dp_reference(state, raw, shared, full)
        same_inputs = all(_identical(t, group) for t in full)
        for impl, fn in impls.items():
            st, y = res[impl], last[impl][g].clone()
            r = check(y, ref_y)
            st["ok"] = st["ok"] and bool(r["ok"])
            st["calc_diff"] = max(st["calc_diff"], r["calc_diff"])
            st["err_ratio"] = max(st["err_ratio"], r["err_ratio"])
            st["inputs_identical"] = st["inputs_identical"] and same_inputs
            st["repeatable"] = st["repeatable"] and torch.equal(fn(g), y)
        del ref_y
    return {
        "case": case,
        "flops": 6 * world * m * H * (k + 1) * s["I"],
        "idle_us": idle_us,
        "impls": res,
    }


def _report_dp(case, r, failures):
    shape, m = parse_case(case)
    s, flops, impls = SHAPES[shape], r["flops"], r["impls"]
    ours, ref = impls[OURS], impls[DP_REF]

    def good(st, repeatable=True):
        return (
            st["ok"]
            and (st["repeatable"] or not repeatable)
            and st["inputs_identical"]
            and not st["error_flag"]
        )

    def util(st):
        t = st["us"] * 1e-6
        bw, fl = st["bytes"] / t, flops / t
        return (
            f"{bw / 1e12:.2f}TB/s({bw / HBM_BYTES_PER_S * 100:.1f}%),"
            f"{fl / 1e12:.1f}TFLOPS({fl / FP8_FLOPS * 100:.1f}%)"
        )

    if good(ours):
        print(
            f"MF_METRIC case={case} value={ours['us']:.2f} unit=us flops={flops} bytes={ours['bytes']:.0f}",
            flush=True,
        )
    else:
        failures.append(case)
        print(f"FAIL case={case} impl={OURS} {ours}", flush=True)
    extra = ""
    if not good(ref, repeatable=False):
        extra = " ok=0"
        failures.append(f"{case}:{DP_REF}")
        print(f"FAIL case={case} impl={DP_REF} {ref}", flush=True)
    print(
        f"MF_REF case={case} impl={DP_REF} value={ref['us']:.2f} unit=us flops={flops} bytes={ref['bytes']:.0f} "
        f"ratio={ours['us'] / ref['us']:.3f}{extra}",
        flush=True,
    )
    w = s["world"]
    # bytes a rank sends (and receives): the all-gather of x and the reduce-scatter of the partials, BF16
    xgmi = 2 * (w - 1) * m * s["H"] * 2
    times = " ".join(
        f"{impl}={st['us']:.2f}us(p10={st['p10']:.2f},p90={st['p90']:.2f},rank0={st['rank0_us']:.2f},"
        f"{util(st)})"
        for impl, st in impls.items()
    )
    host = ",".join(f"{impl}:{st['host_us']:.0f}" for impl, st in impls.items())
    print(
        f"INFO case={case} I={s['I']} path={ours['path']} {times} ratio_{DP_REF}={ours['us'] / ref['us']:.3f} "
        f"check=calc_diff:{ours['calc_diff']:.2e},err_ratio:{ours['err_ratio'] * 100:.2f}%,"
        f"repeatable:{int(ours['repeatable'])},inputs_identical:{int(ours['inputs_identical'])},"
        f"error_flag:{ours['error_flag']} xgmi_bytes={xgmi:.0f} xgmi_GBps={xgmi / ours['us'] / 1e3:.1f} "
        f"host_us={host} idle_us={r['idle_us']:.0f} path_{DP_REF}={ref['path']} "
        f"repeatable_{DP_REF}={int(ref['repeatable'])}",
        flush=True,
    )


def _bench_main(argv=None):
    parser = argparse.ArgumentParser(
        description="MegaMoeTPGfx942 benchmark: SPEC cases, cold-cache protocol, slowest rank; references "
        f"{M7} (tp2 / tp4, from ${M7_ENV}), {REF} and {DP_REF} ({DP_SHAPE}, comm_mode ag_rs; their single-GPU op "
        f"from ${REF_ENV})"
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=CASES + DP_CASES,
        default=CASES + DP_CASES,
        metavar="CASE",
    )
    parser.add_argument("--iters", type=int, default=ITERS)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    args = parser.parse_args(argv)
    if args.warmup < 1 or args.iters < 1:
        parser.error("--warmup and --iters must be >= 1")
    if not os.environ.get(M7_ENV) and any(
        parse_case(c)[0] in M7_SHAPES for c in args.cases
    ):
        parser.error(f"{M7_ENV} must name M7's aiter tree for the {M7} reference")
    if not os.environ.get(REF_ENV):
        parser.error(
            f"{REF_ENV} must name an aiter tree at moe-a8w4-roofline M32 (f495a13d7) for the {REF} / {DP_REF} "
            "references"
        )
    began = time.time()
    print(
        f"INFO seed={SEED} warmup={args.warmup} iters={args.iters} groups={GROUPS} flush_bytes={FLUSH_BYTES} "
        f"m7_src={os.environ.get(M7_ENV, '')} ref_src={os.environ.get(REF_ENV, '')} "
        f"ref_ar_rccl_min_bytes={REF_AR_RCCL_MIN_BYTES} cases={len(args.cases)}",
        flush=True,
    )
    failures = []
    p = _Pool()
    try:
        gfx = p.start()
        if gfx != "gfx942":
            raise SystemExit(f"MegaMoeTPGfx942 runs on gfx942 only (found {gfx})")
        for shape in BENCH_SHAPES:
            names = [c for c in args.cases if parse_case(c)[0] == shape]
            if not names:
                continue
            setup = p.run("bench_setup", shape=shape)[0]
            print(f"INFO setup shape={shape} {setup}", flush=True)
            for case in names:
                t0 = time.time()
                _report(
                    case,
                    p.run("bench", case=case, warmup=args.warmup, iters=args.iters)[0],
                    failures,
                )
                print(f"INFO case={case} took={time.time() - t0:.0f}s", flush=True)
        dp_names = [c for c in args.cases if c in DP_CASES]
        if dp_names:
            print(
                f"INFO dp ref={DP_REF} ref_ag_rccl_min_bytes={REF_AG_RCCL_MIN_BYTES} "
                f"ref_rs_rccl_min_bytes={REF_RS_RCCL_MIN_BYTES} cases={len(dp_names)}",
                flush=True,
            )
            setup = p.run("bench_dp_setup")[0]
            print(f"INFO setup shape={DP_SHAPE} {setup}", flush=True)
            for case in dp_names:
                t0 = time.time()
                _report_dp(
                    case,
                    p.run("bench_dp", case=case, warmup=args.warmup, iters=args.iters)[
                        0
                    ],
                    failures,
                )
                print(f"INFO case={case} took={time.time() - t0:.0f}s", flush=True)
        p.close()
    finally:
        p.kill()
    print(f"INFO done in {time.time() - began:.0f}s failures={failures}", flush=True)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    _bench_main()
