# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Tensor-parallel A8W4 MoE layer for gfx942 with the interface of ``MegaMoeTP``: usage, paths and design in
kernels/mega_moe_tp_gfx942/README.md, the kernels in its kernels.md."""

from __future__ import annotations

import dataclasses
import functools
import math

import torch
import torch.distributed as dist

from aiter import ActivationType
from aiter.jit.utils.chip_info import get_gfx_runtime

from .kernels.mega_moe_tp_gfx942 import (
    common,
    cross_rank,
    gateup_lm,
    host,
    plan,
    stream,
)
from .kernels.mega_moe_tp_gfx942.exec import Executor
from .kernels.mega_moe_tp_gfx942.plan import Decode, Prefill, R, Stream, Table
from .kernels.mega_moe_tp_gfx942.weights import (
    SHARED_NAMES,
    _to_w16_layout,
    convert_experts,
    prepare_moe_a8w4_ptpc_weight,
    scratch_pool,
    shared_slice_rows,
    shared_stream_w2,
    unshuffle_codes,
    unshuffle_experts,
    w2_k_order,
    whole_shared,
)
from .kernels.moe_gemm_2stage.gfx9_fp8.common import _TORCH_TO_FX
from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg
from .mega_moe_tp import MegaMoeTPConfig

__all__ = ["MegaMoeTPConfig", "MegaMoeTPGfx942", "mega_moe_tp_gfx942_supported"]

COMM_MODES = ("ar", "ag_rs")
# MegaMoeTPConfig.activation -> the Gate/Up activation of common.ACTS it is (ModelLayer.act)
ACTIVATIONS = {ActivationType.Silu: "swiglu"}
# Wait bounds of the fused kernels in seconds: every forward, and an instance's first forward of a batch size.
WAIT_S = 10.0
FIRST_WAIT_S = 300.0
_TIMER_HZ = 100e6  # s_memrealtime on gfx942

# Dispatch and kernel options (README 3.1, kernels.md 1.4 and section 3); tuned for the layers of MODELS only.
SHARED_GEMM_CHUNK_BYTES = 40960 * 5120
# The ag_rs mid quantized per 1 x 128 group of each rank's I slice ([128] x 4 + [64] for I 576; its
# prefill Down merges the group scales in its K loop over w2h reordered by K group, weights.w2_k_order). HSPLIT_G128:
# always on (no per-row H-split mid any more), kept for readers of the flag.
HSPLIT_G128 = True


# The kernels address activations, the intermediate and its quantization with 32-bit byte offsets.
_MAX_BYTES = 1 << 31
# The GPU's smallest page: bytes on the page of a tensor's last byte are mapped.
_PAGE = 4096


# The shared expert's preshuffle GEMM tiles by (N, K): (from M rows, (tile_m, tile_n, tile_k)), increasing; the whole
# shared experts (_SharedLocal) of Pro by its N 6144 / 7168, of DeepSeek-V4.1 by its N 4608 / 5120 (its Down's K 2304
# is not 512-aligned: from 0 rows).
SHARED_GEMM = {
    (4608, 5120): ((1024, (128, 192, 128)),),
    (5120, 2304): ((0, (64, 128, 128)), (1024, (128, 128, 128))),
    (6144, 7168): ((1024, (128, 192, 128)),),
    (7168, 3072): ((1024, (128, 192, 128)),),
}


@dataclasses.dataclass(frozen=True)
class Serving:
    """How sglang runs a model layer in one comm mode: its instance's ``max_local_tokens`` and the largest batch --
    ar: M, ag_rs: M_r -- it runs eagerly and under CUDA graph (None: none captured)."""

    max_local_tokens: int
    max_m: int
    graph_max_m: int | None = None


@dataclasses.dataclass(frozen=True)
class ModelLayer:
    """A row of ``MODELS``: a model layer's name, ``MegaMoeTPConfig`` shape (``world_size``, ``model_dim``, routed
    ``experts``, ``topk``, this rank's ``inter_dim``), whether it has an FP8 shared expert, its comm modes, how sglang
    runs it by comm mode (empty: unknown), its kernel hooks and its tier table of each comm mode (``plan.Table``, the
    tiers of kernels.md 1.1; checked by ``plan.check`` here)."""

    name: str
    world: int
    hidden: int
    experts: int
    topk: int
    inter: int
    shared: bool
    modes: tuple
    serving: dict
    # The device's XCDs (MI300X 8, MI308X 4) for the kernels that deal work out by XCD (the stream tier's shared and
    # routed blocks, the prefill's gateup_lm and down_lm items; gateup_lm: a power of two, at most
    # gateup_lm.XCDS_MAX).
    xcds: int = common.XCDS
    act: str = "swiglu"  # the Gate/Up kernels' activation (common.ACTS; the config's by ACTIVATIONS)
    ar: Table | None = None
    ag_rs: Table | None = None

    def __post_init__(self):
        plan.check(self)

    @property
    def shape(self):
        """(world_size, model_dim, experts, topk, inter_dim, a shared expert)."""
        return (self.world, self.hidden, self.experts, self.topk, self.inter, self.shared)


# The model layers (README 1), supported in their comm modes at any batch within max_local_tokens; any other layer is
# rejected. The rows of one (world_size, model_dim) share a workspace (host.Workspace). serving, what sglang runs:
# DeepSeek-V4.1-Flash on 8x MI325X as two 4-GPU instances (luocheng25/sglang deepseek_v4.1_mi325, scheme C; both
# layers w2h), prefill (attention CP4) on the ag_rs layer, decode (attention TP4) on an ar layer on its weights
# (weights_from); DeepSeek-V4-Pro's decode on an ar layer too (serving), on its ag_rs layer's weights; the deployment of
# its MTP layer and the rest of DeepSeek-V4-Pro's is unknown.
MODELS = (
    # Fitted on 4x MI300X (kernels.md 1.4); H-split columns: H / world 1280 = 5 blocks of 256 (column groups 4 / 1).
    ModelLayer("DeepSeek-V4.1-Flash TP4", 4, 5120, 384, 6, 576, True, ("ar", "ag_rs"), serving={
        "ar": Serving(max_local_tokens=256, max_m=256, graph_max_m=136),
        "ag_rs": Serving(max_local_tokens=8192, max_m=4096),
    }, xcds=8, ar=Table((
        # the whole-layer decode kernel (kernels.md 3.2 B), at M 1 w2h decoded before the mid
        # arrives (pre)
        (1, Decode(pre=True)),
        (16, Decode()),
        # the ar stream tier (kernels.md 3.5 F); blocks of 32 up to M 136 with 64 Down H
        # columns a wave
        (R(1), Stream(16, (4, 2, 4))),
        (136, Stream(32, (4, 4, 4))),
        (256, Stream(32, (4, 2, 4))),
        (R(13), Stream(32, (4, 2, 4), rxcd=4)),
        (R(44), Stream(64, (8, 2, 8), rxcd=4)),
    ), graph_hi=9, chunks=True), ag_rs=Table((
        # kernels.md 3.2 B, 3.5 E, D: its whole-layer decode kernel, its stream tier
        # (blocks of 16 / 32 / 64, past M_r 64 the routed blocks in XCD chunks, blocks of 64 with the entry's head up
        # to R 70), its prefill (H / world 1280 in column groups of 4 blocks of 256 and 1; Down row tiles of 128 rows,
        # past M_r 4096 of 256)
        (4, Decode()),
        (R(1), Stream(16, (4, 2, 4))),
        (64, Stream(32, (4, 2, 4))),
        (R(25), Stream(32, (4, 2, 4), rxcd=4)),
        (R(70), Stream(64, (8, 2, 8), rxcd=4, head=1)),
        (4096, Prefill(2, ((256, 4), (256, 1)), wgs=64)),
        (None, Prefill(4, ((256, 4), (256, 1)), wgs=64)),
    ))),
    # Its MTP layer: ar (kernels.md 3.2 B, 3.5 F; on 4x MI300X): its whole-layer decode
    # kernel up to M 12 (at M 1 pre), its stream tier (blocks of 16, of 32 past R 1, in XCD chunks past R 2, of 64 past
    # R 13), past R 96 in chunks of it; ag_rs (fitted on 4x
    # MI300X; kernels.md 3.2 B, 3.5 E, D): its whole-layer decode kernel up to M_r 4, its
    # stream tier (H / world 1280 Down H columns; past M_r 64 the routed blocks in XCD chunks, past R 20 blocks of 64
    # with the entry's head), past R 90 its prefill (1280 columns in groups of 4 blocks of 256 and 1; Down row tiles of
    # 128 rows, past M_r 1536 of 256).
    ModelLayer("DeepSeek-V4.1-Flash MTP TP4", 4, 5120, 128, 3, 576, True, ("ar", "ag_rs"), serving={}, ar=Table((
        (1, Decode(pre=True)),
        (12, Decode()),
        (R(1), Stream(16, (4, 2, 4))),
        (R(2), Stream(32, (4, 2, 4))),
        (R(13), Stream(32, (4, 2, 4), rxcd=4)),
        (R(96), Stream(64, (8, 2, 8), rxcd=4)),
    ), chunks=True), ag_rs=Table((
        (4, Decode()),
        (R(4), Stream(16, (4, 2, 4))),
        (64, Stream(32, (4, 2, 4))),
        (R(20), Stream(32, (4, 2, 4), rxcd=4)),
        (R(90), Stream(64, (8, 2, 8), rxcd=4, head=1)),
        (1536, Prefill(2, ((256, 4), (256, 1)), wgs=64)),
        (None, Prefill(4, ((256, 4), (256, 1)), wgs=64)),
    ))),
    # Fitted on 8x MI300X (kernels.md 1.4); H / world = 896 = 7 x 128 Down H columns. ar (kernels.md
    # 3.2 B, 3.5 F; the exit's units of 128 columns): its whole-layer decode kernel up to M 12 (up to M 2 pre;
    # inside CUDA graph capture up to M 9), its stream tier (blocks of 16 up to M 136 -- sglang's largest batch under
    # CUDA graph --, of 32 up to R 13, of 64 up to R 44; the routed blocks in XCD chunks of 4 / 2 / 4), past R 44 in
    # chunks of it.
    ModelLayer("DeepSeek-V4-Pro TP8", 8, 7168, 384, 6, 384, True, ("ar", "ag_rs"), serving={
        "ar": Serving(max_local_tokens=256, max_m=256, graph_max_m=136),
    }, xcds=8, ar=Table((
        (2, Decode(pre=True)),
        (12, Decode()),
        (136, Stream(16, (4, 2, 4), rxcd=4)),
        (R(13), Stream(32, (4, 2, 4), rxcd=2)),
        (R(44), Stream(64, (4, 2, 4), rxcd=4)),
    ), graph_hi=9, chunks=True), ag_rs=Table((
        # kernels.md 3.2 B, 3.5 E, D: its whole-layer decode kernel, its stream tier
        # (H / world = 896 Down H columns in workgroups of 128; past M_r 32 the routed blocks in XCD chunks), past
        # M_r 576 its prefill (896 columns in groups of 3 blocks of 256 and 1 of 128; Down row tiles of 128 rows, past
        # M_r 1152 of 256)
        (2, Decode()),
        (32, Stream(16, (4, 2, 4))),
        (R(25), Stream(32, (4, 2, 4), rxcd=4)),
        (576, Stream(64, (4, 2, 4), rxcd=4, head=1)),
        (1152, Prefill(2, ((256, 3), (128, 1)))),
        (None, Prefill(4, ((256, 3), (128, 1)))),
    ))),
)


def mega_moe_tp_gfx942_supported(gfx: str | None = None) -> bool:
    """Whether this device (or ``gfx``) runs ``MegaMoeTPGfx942``: gfx942."""
    return (get_gfx_runtime() if gfx is None else gfx) == "gfx942"


def _model_of(cfg, shared):
    # The row of MODELS of this layer (shared: with a shared expert) and activation, else ValueError listing them.
    shape = (cfg.world_size, cfg.model_dim, cfg.experts, cfg.topk, cfg.inter_dim, shared)
    act = ACTIVATIONS[cfg.activation]
    for model in MODELS:
        if model.shape == shape and model.act == act and cfg.comm_mode in model.modes:
            return model
    listed = "; ".join(f"{m.name} {m.shape} -> {' / '.join(m.modes)}, {m.act}" for m in MODELS)
    raise ValueError(
        f"MegaMoeTPGfx942: unsupported layer world_size={cfg.world_size}, model_dim={cfg.model_dim}, "
        f"experts={cfg.experts}, topk={cfg.topk}, inter_dim={cfg.inter_dim}, shared expert={shared}, "
        f"comm_mode={cfg.comm_mode!r}, activation {act}; supported model layers: name (world_size, model_dim, experts, "
        f"topk, inter_dim, shared expert) -> comm modes, activation: {listed}"
    )


def _check_config(cfg):
    if cfg.comm_mode not in COMM_MODES:
        raise ValueError(
            f"MegaMoeTPGfx942: unknown comm_mode {cfg.comm_mode!r} (one of {COMM_MODES})"
        )
    acts = {m.act for m in MODELS}
    if ACTIVATIONS.get(cfg.activation) not in acts:
        known = " / ".join(a.name for a, act in ACTIVATIONS.items() if act in acts)
        raise ValueError(f"MegaMoeTPGfx942: unsupported activation {cfg.activation} (only {known})")
    gfx950 = {
        "schedule": (cfg.schedule, "dynamic"),
        "act_dtype": (cfg.act_dtype, "fp4"),
        "lb_min": (cfg.lb_min, None),
        "lb_mt": (cfg.lb_mt, None),
        "lb_mt_small": (cfg.lb_mt_small, None),
        "lb_small_max": (cfg.lb_small_max, None),
        "lb_npp": (cfg.lb_npp, None),
        "lb_q": (cfg.lb_q, None),
        "bigm_min_tokens": (cfg.bigm_min_tokens, None),
        "beta": (cfg.beta, None),
        "linear_beta": (cfg.linear_beta, None),
    }
    for field, (value, default) in gfx950.items():
        if value != default:
            raise ValueError(
                f"MegaMoeTPGfx942: {field}={value!r} is a gfx950 MegaMoeTP option (leave {default!r})"
            )
    if cfg.comm_dtype not in ("fp8", "bf16"):
        raise ValueError(f"MegaMoeTPGfx942: unknown comm_dtype {cfg.comm_dtype!r}")
    if cfg.ar_gather not in ("auto", "bf16"):
        raise ValueError(
            f"MegaMoeTPGfx942: ar_gather={cfg.ar_gather!r} (the all-reduce is BF16: 'auto' or 'bf16')"
        )
    if cfg.max_local_tokens < 1:
        raise ValueError(
            f"MegaMoeTPGfx942: max_local_tokens {cfg.max_local_tokens} < 1"
        )
    limit = cfg.swiglu_limit
    if limit is None or limit == math.inf:
        return 0.0
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError(
            f"MegaMoeTPGfx942: swiglu_limit must be > 0 and finite, or None / inf, got {limit!r}"
        )
    return float(limit)


def _check_weight(name, w, shape):
    if w.dtype not in (torch.float4_e2m1fn_x2, torch.uint8):
        raise TypeError(
            f"MegaMoeTPGfx942: {name} must be float4_e2m1fn_x2 or uint8, got {w.dtype}"
        )
    if tuple(w.shape) != shape:
        raise ValueError(
            f"MegaMoeTPGfx942: {name} must have shape {shape}, got {tuple(w.shape)}"
        )


def _check_scale(s, experts, rows, groups):  # an e8m0_shuffle'd scale's shape
    m = experts * rows
    sm, sn = -(-m // 256) * 256, -(-groups // 8) * 8
    if s.dim() != 2 or tuple(s.shape) != (sm, sn):
        raise ValueError(
            f"expected an e8m0_shuffle'd scale of shape ({sm}, {sn}), got {tuple(s.shape)}"
        )


def _group_ranks(group):
    return dist.get_process_group_ranks(dist.group.WORLD if group is None else group)


def _wait_limit(seconds):
    return max(1, math.ceil(seconds * _TIMER_HZ / common.LIMIT_TICKS))


@functools.cache
def _kernel(compile_fn, device, *args, **kw):
    # One launcher per configuration and device: a compiled handle runs on one GPU.
    return compile_fn(*args, **kw)


@functools.cache
def _cu_count(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


def _arg(t):
    # Pointers typed by dtype as the gfx9_fp8 launchers pass them (uint8 and FP8 as Uint8).
    return ptr_arg(t, _TORCH_TO_FX.get(t.dtype))


def _prep_routes(t):
    # A routing tensor stream_prep reads in 16-byte pieces from its start (its bounds rounded up to 16 bytes): t, or
    # where the last piece runs onto the next page (t off 16-byte alignment, e.g. a caller's row slice ending at its
    # allocation's end; that page may be unmapped), a copy with the slack.
    n = t.numel() * t.element_size()
    end, pad = t.data_ptr() + n, -n % 16
    if (end - 1) // _PAGE == (end + pad - 1) // _PAGE:
        return t
    buf = t.new_empty(t.numel() + pad // t.element_size())
    return buf[: t.numel()].view(t.shape).copy_(t)


@functools.cache
def _side_stream(device):
    return torch.cuda.Stream(device=device)


def _shared_gemm_tiles(M, N, K):
    if K >= 2048:
        if M <= 64 or (M <= 128 and N <= 640):
            return 16, 64, 512
        if M <= 256:
            return 32, 64, 512
        if 1024 < M <= 1152 or (1152 < M <= 1408 and N % 192):
            return (48, 192, 256) if N % 192 == 0 else (48, 128, 256)
        return (64, 128, 512) if M <= 512 else (64, 128, 256)
    if M <= 48:
        return 16, 32, 128
    return (32, 64, 128) if M <= 192 else (64, 128, 128)


def _shared_chunk(M, hidden):
    from aiter.ops.flydsl.gemm_kernels import PRESHUFFLE_M_MAX

    chunks = -(-M // max(1, SHARED_GEMM_CHUNK_BYTES // hidden))
    return min(PRESHUFFLE_M_MAX, -(-M // max(1, chunks)))


def _shared_gemm(xq, wq, x_scale, w_scale, out, chunk=None):
    # out = BF16 (xq @ wq.T) * x_scale * w_scale.T with aiter's FlyDSL preshuffle FP8 GEMM, in row chunks.
    from aiter.ops.flydsl.gemm_kernels import (
        PRESHUFFLE_M_MAX,
        flydsl_preshuffle_gemm_a8,
    )

    M, K = xq.shape
    chunk = chunk or PRESHUFFLE_M_MAX
    if M > chunk:
        for r in range(0, M, chunk):
            part = slice(r, min(r + chunk, M))
            _shared_gemm(xq[part], wq, x_scale[part], w_scale, out[part])
        return
    N = wq.shape[0]
    tuned = next((c for m, c in reversed(SHARED_GEMM.get((N, K), ())) if M >= m), None)
    tile_m, tile_n, tile_k = tuned or _shared_gemm_tiles(M, N, K)
    # The A tile's one 16-byte load per thread must not reach rows past tile_m (the other LDS stage).
    assert tile_m * tile_k >= (128 if tile_n == 32 else 256) * 16
    flydsl_preshuffle_gemm_a8(xq, wq, x_scale, w_scale, out, tile_m, tile_n, tile_k)


class _SharedLocal:
    # The ag_rs prefill tier (plan.Prefill, local): the whole shared expert on this rank's M_r rows
    # (kernels.md 3.6), on a side stream from before the entry on: created before quant_ag (records the dependency),
    # launch -- before the front end -- allocates routes (the sorted rows, then M_r shared rows) and loc and issues the
    # chain: loc's last column -1, row quant of x, Gate/Up GEMM, shared_local_mid (loc's last column of this rank's
    # tokens: the LOCAL_SHARED stream_sort leaves the column alone), Down GEMM (deferred: issued by down(), after the
    # current stream's work so far); join makes the current stream wait for it (before the kernel reading it).
    def __init__(self, layer, c, x, ids, tw):
        self.layer, self.c, self.x, self.ids, self.tw = layer, c, x, ids, tw  # c: the plan's cursor (its local steps)
        self.current = torch.cuda.current_stream(layer.device)
        self.side = _side_stream(layer.device)
        self.ready = torch.cuda.Event()
        self.ready.record(self.current)
        self.routes = None
        self.down_args = None  # (mq, ms, rows): the Down GEMM not issued yet
        self.xq = None  # this rank's rows quantized by the entry (quantized()), else here

    def quantized(self, xq, xs):
        # This rank's rows as the entry quantized them on the current stream: the chain starts after that.
        self.xq = (xq, xs)
        self.ready.record(self.current)

    def launch(self, M, block_m):
        layer, c, (w1, s1, w2, s2) = self.layer, self.c, self.layer._shared_full
        (m, H), cols, dev = self.x.shape, self.ids.shape[1], self.x.device
        E = layer._weights.experts
        _, rows, _ = stream.stream_prep_sizes(M, cols - 1, E, block_m)
        self.routes = torch.empty((rows + m, H), dtype=torch.bfloat16, device=dev)
        loc = torch.empty((M, cols), dtype=torch.int32, device=dev)
        self.side.wait_event(self.ready)
        layer._path.append(c.take("local_fork").label)
        with torch.cuda.stream(self.side):
            loc[:, -1].fill_(-1)
            if self.xq is None:
                xq, xs = layer._quantize(self.x, m, H, "bf16", c.take("local_quant").label)
            else:
                xq, xs = self.xq
            gate_up = torch.empty((m, w1.shape[0]), dtype=torch.bfloat16, device=dev)
            _shared_gemm(xq, w1, xs.view(m, 1), s1, gate_up, _shared_chunk(m, H))
            layer._path.append(c.take("local_gateup").label)
            kp = w2.shape[1]
            mq = torch.empty((m, kp), dtype=torch.float8_e4m3fnuz, device=dev)
            ms = torch.empty((m, 1), dtype=torch.float32, device=dev)
            mid = _kernel(
                common.compile_shared_mid,
                dev.index,
                I=w1.shape[0] // 2,
                KP=kp,
                COLS=cols,
                E=E,
                SWIGLU_LIMIT=layer._limit,
                ACT=layer._model.act,
                LANES=64,
            )
            home = loc[layer.cfg.rank * m :]
            args = (gate_up, self.ids, self.tw, mq, ms, home, m, rows)
            layer._launch(c.take("local_mid").label, mid, *args)
        self.down_args = (mq, ms, rows)
        if c.next == "local_down":
            self.down()
        # routes and loc come from the current stream's pool and it waits for the side stream (join) before its
        # kernels that read them: recording them on the side stream would only hold the large routes block back
        # from the next call (two of them alive at once).
        for t in (self.x, self.ids, self.tw):
            t.record_stream(self.side)
        return loc

    def down(self):
        # The chain's Down GEMM on the side stream (local_after first: also after the current stream's work so far).
        (mq, ms, rows), (_, _, w2, s2), c = self.down_args, self.layer._shared_full, self.c
        if c.next == "local_after":
            done = torch.cuda.Event()
            done.record(self.current)
            self.side.wait_event(done)
            self.layer._path.append(c.take("local_after").label)
        with torch.cuda.stream(self.side):
            _shared_gemm(mq, w2, ms, s2, self.routes[rows:])
        self.layer._path.append(c.take("local_down").label)

    def join(self):
        self.current.wait_stream(self.side)
        self.layer._path.append(self.c.take("local_join").label)


class MegaMoeTPGfx942:
    """One rank of a tensor-parallel MoE layer on gfx942 with ``MegaMoeTP``'s interface, for the layers of
    ``MODELS``: every rank holds every expert and its slice of ``inter_dim``; the ranks' partial outputs are summed
    in f32 in rank order and rounded to BF16 once, fused into the last kernels (over hipIpc symmetric memory).

    ``comm_mode="ar"``: every rank passes the same rows and routing and gets the whole output, bitwise the same on
    every rank. ``comm_mode="ag_rs"`` (data-parallel attention in front): every rank passes its own M_r tokens (the
    same M_r on every rank) and gets their output. The constructor, ``forward``, ``prepare``, ``reset`` and ``close``
    are collectives: every rank calls them the same number of times in the same order; ``set_weights`` too where an
    ag_rs layer runs its shared expert whole on each rank (its table's local prefill rows: Pro, DeepSeek-V4.1).
    """

    def __init__(
        self,
        cfg: MegaMoeTPConfig,
        *,
        w1: torch.Tensor | None = None,
        w1_scale: torch.Tensor | None = None,
        w2: torch.Tensor | None = None,
        w2_scale: torch.Tensor | None = None,
        shared_w1: torch.Tensor | None = None,
        shared_w1_scale: torch.Tensor | None = None,
        shared_w2: torch.Tensor | None = None,
        shared_w2_scale: torch.Tensor | None = None,
        group=None,
        device: torch.device | None = None,
        cpu_group=None,
        w2h_only: bool = False,
        weights_from: MegaMoeTPGfx942 | None = None,
    ):
        """``cfg``: a layer of ``MODELS`` (``inter_dim``: this rank's slice), activation Silu, ``swiglu_limit`` L
        (None / inf: off; else SiLU(gate.clamp(max=L)) * up.clamp(-L, L), the shared expert's too), the gfx950 fields
        at their defaults; the collectives are BF16 whatever ``comm_dtype`` says. ``w1``, ``w1_scale``, ``w2``,
        ``w2_scale`` (required) and ``shared_*``: as ``set_weights``; a shared expert takes the last routing column.
        ``group``: the TP process group (None: the default group); ``cpu_group``: a gloo group of its ranks (None:
        created with ``torch.distributed.new_group``, so every rank of the job must construct its layer at the same
        point); ``device``: default the current CUDA device. The instances of one (group, cpu_group, device) share
        a communicator, and with one ``model_dim`` and ``max_local_tokens`` the fused sums' buffers. Every layer of
        ``MODELS`` runs the tiers of kernels.md 1.1 in both comm modes: it keeps ``w2`` as w2h (this rank's
        ``model_dim / world_size`` rows over every rank's ``inter_dim``; README 2, 3.1: an ar layer's batches past its
        stream tier in chunks of it), exchanged by its ``set_weights`` (collective); an ar one's workspace holds its
        decode tier's state and its stream tier's landing and exit inbox. ``w2h_only``: accepted and ignored (kept for
        the callers that pass it; every layer keeps ``w2`` as w2h only).

        ``weights_from`` (no weights given then): another open instance of the same layer -- the same ``world_size``,
        ``rank``, ``model_dim``, ``inter_dim``, ``experts`` and ``topk``, the ranks of ``group`` and ``device`` -- whose
        converted weights this one reads too, without converting or copying them (e.g. the ar
        instance of a model's layer from its ag_rs one, README 2); the workspace stays its own. Either instance's
        ``set_weights`` gives it weights of its own; ``close`` of one leaves the other's.

        Raises ValueError off gfx942, for an unknown ``comm_mode`` or activation, a gfx950 field, a bad
        ``swiglu_limit``, a layer outside ``MODELS``, an ag_rs layer whose ``max_local_tokens`` takes the H-split's
        route sums past their 32-bit offsets (its largest batch, at most ``forward``'s: at most 33946 for
        DeepSeek-V4.1-Flash TP4), a cfg rank /
        world_size other than the group's, and an ag_rs layer whose entry inbox -- ``world_size`` x
        ``max_local_tokens`` rows of ``model_dim`` + 128 bytes -- reaches 2**31 bytes (``max_local_tokens`` at most
        102300 for DeepSeek-V4.1-Flash TP4 and its MTP layer, 36792 for DeepSeek-V4-Pro TP8); and as ``set_weights``.
        With ``weights_from``: ValueError for weights given too, a closed instance or another layer, group or device,
        and for converted weights it does not hold that this layer's batches read (an ag_rs layer's whole shared
        expert from an ar one, an ar layer's stream tier's shared w2 rows from an ag_rs one whose batches all take its
        decode tier); TypeError for no weights and no ``weights_from``.
        """
        if not mega_moe_tp_gfx942_supported():
            raise ValueError("MegaMoeTPGfx942: needs gfx942")
        self._limit = _check_config(cfg)
        shared = (shared_w1, shared_w1_scale, shared_w2, shared_w2_scale)
        routed = (w1, w1_scale, w2, w2_scale)
        if weights_from is not None:
            if any(t is not None for t in routed + shared):
                raise ValueError("MegaMoeTPGfx942: weights_from reads another instance's weights: pass no weights")
            if not isinstance(weights_from, MegaMoeTPGfx942) or weights_from._weights is None:
                raise ValueError("MegaMoeTPGfx942: weights_from must be an open MegaMoeTPGfx942 (not closed)")
            has_shared = weights_from._shared
        elif any(t is None for t in routed):
            raise TypeError("MegaMoeTPGfx942: w1, w1_scale, w2 and w2_scale are required (or weights_from)")
        else:
            has_shared = any(t is not None for t in shared)
        self._model = _model_of(cfg, has_shared)
        rank, world = dist.get_rank(group=group), dist.get_world_size(group=group)
        if (cfg.rank, cfg.world_size) != (rank, world):
            raise ValueError(
                f"MegaMoeTPGfx942: cfg rank / world_size {cfg.rank} / {cfg.world_size} do not match the "
                f"group ({rank} / {world})"
            )
        # ag_rs: quant_ag's inbox (host.Workspace.add_entry) of every rank's rows within 32-bit byte offsets
        inbox = cross_rank.ag_inbox_bytes(cfg.model_dim, world * cfg.max_local_tokens)
        if cfg.comm_mode == "ag_rs" and inbox >= _MAX_BYTES:
            most = (_MAX_BYTES - 1) // cross_rank.ag_inbox_bytes(cfg.model_dim, world)
            raise ValueError(
                f"MegaMoeTPGfx942: max_local_tokens {cfg.max_local_tokens} takes the ag_rs entry's inbox ({world} x "
                f"max_local_tokens rows of {cfg.model_dim} + {cross_rank.AG_META} bytes) past 32-bit byte offsets "
                f"(at most {most})"
            )
        device = torch.device(device if device is not None else "cuda")
        if device.index is None:
            device = torch.device(device.type, torch.cuda.current_device())
        self.cfg, self.device = cfg, device
        self._exec = Executor(self)  # the tiers' executor: w2 as w2h, whatever w2h_only says
        if cfg.comm_mode == "ag_rs" and not self._hsplit_ok():
            raise ValueError(
                f"MegaMoeTPGfx942: max_local_tokens {cfg.max_local_tokens} takes the H-split's route sums (the Down "
                f"output's rows of model_dim / world_size) past 32-bit byte offsets ({self._model.name})"
            )
        if weights_from is not None:
            self._check_lender(weights_from, group)
        self._weights = self._shared = self._comm = None
        self._shared_full = self._shared_rows = None
        self._w2 = self._hsplit_rows = None
        self._sw2s = None  # the stream tier's H-split Down's shared rows (_gather_shared; its routed w2: _w2)
        self._sw2d = None  # w2h: the shared expert's w2 rows of this rank's H / world from every rank
        # Kernels (and the shared expert's steps) of the most recent forward in launch order.
        self.last_path: tuple[str, ...] = ()
        self._path = []
        self._graph_tier = False  # prepare(): run ar batches on their CUDA graph capture tier (the table's graph_hi)
        self._plans = {}  # plan.plan by (M, graph)
        self._window = plan.graph_window(self._model, cfg.comm_mode)
        self._stream_end = plan.stream_end(self._model, cfg.comm_mode)  # a stream batch's rows at most (ag_rs: W * M_r)
        if weights_from is not None:
            self._borrow(weights_from)
        else:
            self.set_weights(
                w1=w1,
                w1_scale=w1_scale,
                w2=w2,
                w2_scale=w2_scale,
                **dict(zip(SHARED_NAMES, shared)),
            )
        self._comm_key, self._ws = (id(group), id(cpu_group), device.index), None
        self._comm = host.acquire(
            self._comm_key, lambda: host.Comm(group, cpu_group, device)
        )
        try:
            H, m_max = cfg.model_dim, cfg.max_local_tokens * world
            self._ws_key = (self._comm_key, H, m_max)
            self._ws = host.acquire(
                self._ws_key,
                lambda: host.Workspace(self._comm, rank, world, H, m_max),
            )
            if cfg.comm_mode == "ag_rs":
                self._ws.add_entry()
            self._exec.workspace()
            if self._shared_rows is not None:
                self._gather_shared()
            if self._hsplit_rows is not None:
                self._hsplit_weights()
        except Exception:
            self.close()
            raise
        # Sticky watchdog bits of this instance's fused launches (error_flag).
        self._err = torch.zeros(1, dtype=torch.int32, device=device)
        # Batch sizes this instance ran fused: they wait WAIT_S, else FIRST_WAIT_S.
        self._seen: set = set()

    def set_weights(
        self,
        *,
        w1: torch.Tensor,
        w1_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        shared_w1: torch.Tensor | None = None,
        shared_w1_scale: torch.Tensor | None = None,
        shared_w2: torch.Tensor | None = None,
        shared_w2_scale: torch.Tensor | None = None,
    ) -> None:
        """Run the next forwards on another set of this rank's weights of the layer's shape, converted here once.

        ``w1`` [E, 2I, H/2] (gate rows, then up rows) and ``w2`` [E, H, I/2]: MXFP4 (``float4_e2m1fn_x2`` or uint8)
        in the ``MegaMoeTP`` layout (``shuffle_weight(layout=(16, 16))``), ``w1_scale`` / ``w2_scale`` their E8M0
        scales of 32-K groups after ``e8m0_shuffle``; I is zero-padded to a multiple of 64. ``shared_*``: all four
        exactly when the layer was constructed with a shared expert: FP8 (``float8_e4m3fn`` or
        ``float8_e4m3fnuz``) ``shared_w1`` [2I, H] and ``shared_w2`` [H, I] with float32 per-row scales ([N] or
        [N, 1]) or E8M0 scales of 32x32 blocks ([N/32, K/32]) or 128x128 blocks ([N/128, K/128], N and K multiples
        of 128), folded to per-row scales. The previous weights are released first; the routed experts are converted
        a chunk at a time (``weights.CONVERT_CHUNK_BYTES``), their temporaries in a private allocator pool released
        right after. An ag_rs layer with local prefill rows (Pro, DeepSeek-V4.1) also gathers every rank's shared slice
        into the whole shared expert; every layer exchanges ``w2``'s rows (w2h) and, for its table's decode rows and ar
        stream rows, the shared expert's w2 rows too with every rank: collective. ``w2`` and the shared expert's ``w2``
        are not kept in any other layout.

        Raises TypeError for routed weights of another dtype or a shared argument that is no tensor; ValueError for
        other shapes or another device than the layer's, adding or dropping the shared expert, a partial shared set,
        other shared dtypes or mixed scale formats, NaN shared elements or scales and the E8M0 code 255.
        """
        E, H, inter = self.cfg.experts, self.cfg.model_dim, self.cfg.inter_dim
        _check_weight("w1", w1, (E, 2 * inter, H // 2))
        _check_weight("w2", w2, (E, H, inter // 2))
        shared = (shared_w1, shared_w1_scale, shared_w2, shared_w2_scale)
        has_shared = any(t is not None for t in shared)
        if self._shared is not None and has_shared != self._shared:
            raise ValueError(
                f"MegaMoeTPGfx942: the layer was constructed {'with' if self._shared else 'without'} a shared "
                f"expert (routing width topk{' + 1' if self._shared else ''}); set_weights must keep that"
            )
        named = [("w1", w1), ("w1_scale", w1_scale), ("w2", w2), ("w2_scale", w2_scale)]
        named += [
            (n, t) for n, t in zip(SHARED_NAMES, shared) if isinstance(t, torch.Tensor)
        ]
        for name, t in named:
            if t.device != self.device:
                raise ValueError(
                    f"MegaMoeTPGfx942: {name} is on {t.device}, expected {self.device}"
                )
        _check_scale(w1_scale, E, 2 * inter, H // 32)
        _check_scale(w2_scale, E, H, inter // 32)
        with torch.no_grad():
            self._weights = self._shared_full = self._shared_rows = None
            self._w2 = self._hsplit_rows = None
            self._sw2s = self._sw2d = None
            self._weights = prepare_moe_a8w4_ptpc_weight(
                w1,
                w1_scale,
                w2,
                w2_scale,
                **dict(zip(SHARED_NAMES, shared)),
                shared_stream=plan.has_fused(self._model, self.cfg.comm_mode),
                shuffled=True,
            )
            if has_shared and self._holds()["_shared_full"]:
                self._shared_rows = shared_slice_rows(*shared)
            self._hsplit_rows = (w2, w2_scale)  # converted by _hsplit_weights (collective)
        self._shared = has_shared
        if self._shared_rows is not None and self._comm is not None:
            self._gather_shared()
        if self._hsplit_rows is not None and self._comm is not None:
            self._hsplit_weights()

    def _holds(self):
        # The converted arrays besides _weights the layer's batches read, on set_weights' conditions (_gather_shared:
        # _shared_full, _sw2s; _hsplit_weights: the rest, an ar layer's _sw2s for its stream tier):
        # weights_from borrows these.
        local = plan.first(self._model, self.cfg.comm_mode, "local") is not None
        ar = self._exec.ar_streams
        return {
            "_shared_full": local,
            "_sw2s": (local and self._stream_hsplits()) or ar,
            "_w2": True,
            "_sw2d": self._exec.decodes,
        }

    def _check_lender(self, other, group):
        # weights_from's checks of the layer, before any collective (the same on every rank).
        keys = ("world_size", "rank", "model_dim", "inter_dim", "experts", "topk")
        mine, theirs = (tuple(getattr(c, k) for k in keys) for c in (self.cfg, other.cfg))
        if mine != theirs:
            raise ValueError(
                f"MegaMoeTPGfx942: weights_from is another layer: {keys} {mine}, weights_from's {theirs}"
            )
        if other._comm is None or _group_ranks(group) != _group_ranks(other._comm.group):
            raise ValueError(
                f"MegaMoeTPGfx942: weights_from runs on another process group (ranks {_group_ranks(group)} here)"
            )
        if self.device != other.device:
            raise ValueError(f"MegaMoeTPGfx942: weights_from is on {other.device}, this layer on {self.device}")

    def _borrow(self, other):
        # weights_from: the converted weights of `other` this layer's batches read, the same tensors (none converted or
        # copied, no collective).
        self._shared = other._shared
        w, holds = other._weights, self._holds()
        lacks = [name for name, on in holds.items() if on and getattr(other, name) is None]
        if lacks:
            raise ValueError(
                f"MegaMoeTPGfx942: weights_from ({other.cfg.comm_mode}, max_local_tokens "
                f"{other.cfg.max_local_tokens}) holds no {', '.join(lacks)}, which batches of this layer "
                f"({self.cfg.comm_mode}, max_local_tokens {self.cfg.max_local_tokens}) read"
            )
        self._weights = w
        for name, on in holds.items():
            setattr(self, name, getattr(other, name) if on else None)

    def _hsplit_ok(self):
        # Whether an ag_rs layer's largest batch (max_local_tokens, at most forward's: _check_args) keeps the H-split's
        # route sums within the kernels' 32-bit offsets: route_sum and Y read the Down output, the batch's sorted rows
        # of H / world BF16 columns, at 32-bit offsets (else rejected; kernels.md 1.6).
        cfg, world = self.cfg, self.cfg.world_size
        ip = -(-cfg.inter_dim // 64) * 64
        most = (_MAX_BYTES - 1) // max(cfg.topk * ip * 4, cfg.model_dim * 2) // world  # forward's M_r at most
        rows = stream.stream_prep_sizes(min(cfg.max_local_tokens, most) * world, cfg.topk, cfg.experts, 64)[1]
        return rows * (cfg.model_dim // world) * 2 < _MAX_BYTES

    def _stream_hsplits(self):
        # Whether some batch of this layer runs the ag_rs stream tier's H-split (on its table's plan.Stream rows):
        # set_weights builds its shared rows only then.
        cfg, end = self.cfg, plan.decode_end(self._model, self.cfg.comm_mode)
        rows = getattr(self._model, cfg.comm_mode).rows
        h = any(isinstance(r, plan.Stream) for _, r in rows)
        return h and cfg.comm_mode == "ag_rs" and cfg.world_size * cfg.max_local_tokens > end

    def _midag_rows(self):
        # The prefill H-split landing's rows a slot (its block counters' too): the sorted rows of max_local_tokens of
        # the largest of the workspace's ag_rs layers (_ws_mates).
        M = self.cfg.max_local_tokens * self.cfg.world_size
        return max(stream.stream_prep_sizes(M, m.topk, m.experts, 64)[1] for m in self._ws_mates())

    def _ws_mates(self):
        # The MODELS rows whose ag_rs layers may share this layer's workspace (its world_size and model_dim): the
        # H-splits' buffers there (first built by any of them) hold the largest of theirs (DeepSeek-V4.1-Flash and
        # its MTP layer's).
        cfg = self.cfg
        return [m for m in MODELS if (m.world, m.hidden) == (cfg.world_size, cfg.model_dim) and "ag_rs" in m.modes]

    def _midag_ws(self):
        # The prefill H-split's SDMA workspace (Workspace.add_midag: collective, on its first batch) -> the landing's
        # row capacity.
        w, cap = self._weights, self._midag_rows()
        self._ws.add_midag(cap, gateup_lm.land_row_bytes(w.inter_padded))
        return cap

    def _hsplit_weights(self):
        # Collective: the H-split Downs' w2 of this rank, its rows
        # rank x H / world .. over the whole I (every rank's slice in rank order): each rank sends every other its rows'
        # slice; in the 16-byte layout, K in weights.w2_k_order (the full 128-K groups, then the 64-K tails; reordered
        # before the conversion, so a 128-K block of the layout is 128 K of that order), read by the prefill's down_lm,
        # the stream tier's Down H and the decode kernel alike. Exchanged and converted a chunk of experts at a time
        # (convert_experts: each chunk's all-to-alls, the same chunks on every rank). Also the shared expert's w2 rows
        # rank x H / world .. of every rank (_sw2d: the decode kernels'; an ar layer's _sw2s: its stream tier's), in
        # place of the converted shared w2 (dropped from _weights here, with or without _sw2d).
        (w2, s2), self._hsplit_rows = self._hsplit_rows, None
        cfg, group = self.cfg, self._comm.group
        world, H, E, k2 = cfg.world_size, cfg.model_dim, cfg.experts, cfg.inter_dim // 2
        hn = H // world
        with torch.no_grad():
            self._w2 = None
            holds = self._holds()
            ar = holds["_sw2s"] and cfg.comm_mode == "ar"  # the ar stream H-split's shared rows: from these rows too
            if holds["_sw2d"] or ar:
                w, rows = self._weights, []
                for t in (w.shared_w2.view(torch.uint8), w.shared_w2_scale):
                    send = t.reshape(H, -1).contiguous()
                    recv = torch.empty_like(send)
                    dist.all_to_all_single(recv, send, group=group)
                    rows.append(recv.view(world, hn, -1))
                    del send
                if holds["_sw2d"]:
                    self._sw2d = (rows[0].view(torch.float8_e4m3fnuz), rows[1].view(world, hn))
                if ar:
                    # the ar stream H-split's Down H: the same rows unshuffled, in the stream Down's shared layout (an
                    # ag_rs layer's: _gather_shared)
                    kp, ip = rows[0].shape[2], w.inter_padded
                    plain = unshuffle_experts(rows[0], 0, world, hn, kp)[:, :, :ip].view(torch.float8_e4m3fnuz)
                    self._sw2s = (
                        torch.cat([shared_stream_w2(plain[p].contiguous()) for p in range(world)]),
                        rows[1].reshape(-1).float().contiguous(),
                    )
                    del plain
                del w, rows
            drop = dict.fromkeys(("shared_w2", "shared_w2_scale"))
            self._weights = dataclasses.replace(self._weights, **drop)
            order = torch.tensor(w2_k_order(world, cfg.inter_dim), device=self.device)

            def load(a, b):
                # experts [a, b) of this rank's rows over every rank's I slice (FP4 bytes, E8M0 codes)
                got = []
                for t in (unshuffle_experts(w2, a, b, H, k2), unshuffle_codes(s2, a, b, H, k2 // 16)):
                    send = torch.cat([t[:, p * hn : (p + 1) * hn].reshape(-1) for p in range(world)])
                    recv = torch.empty_like(send)
                    dist.all_to_all_single(recv, send, group=group)
                    got.append(torch.cat(list(recv.view(world, b - a, hn, -1)), dim=2))
                # 64-K units: 32 FP4 bytes, 2 codes
                return [t.view(b - a, hn, order.numel(), -1)[:, :, order].reshape(b - a, hn, -1) for t in got]

            pool = scratch_pool(self.device)
            self._w2 = convert_experts(load, E, hn, world * k2, _to_w16_layout, self.device, pool=pool)

    def _gather_shared(self):
        # Collective: every rank's shared slice, in rank order -> the whole shared expert (local prefill rows).
        world, group = self.cfg.world_size, self._comm.group
        rows, self._shared_rows, parts = self._shared_rows, None, []
        with torch.no_grad():
            for t in rows:
                src = t.contiguous().view(torch.uint8).reshape(-1)
                every = src.new_empty(world * src.numel())
                dist.all_gather_into_tensor(every, src, group=group)
                parts.append(
                    [r.view(t.dtype).view(t.shape) for r in every.chunk(world)]
                )
            self._shared_full = whole_shared(list(zip(*parts)))
            if self._stream_hsplits():
                # the stream tier's H-split Down: this rank's H / world rows of every rank's shared w2 slice with its
                # per-row scales, in the stream Down's shared layout, [world, ...]
                hn = self.cfg.model_dim // world
                rows = slice(self.cfg.rank * hn, (self.cfg.rank + 1) * hn)
                self._sw2s = (
                    torch.cat([shared_stream_w2(q[rows].contiguous()) for q in parts[2]]),
                    torch.cat([t.float().reshape(-1)[rows] for t in parts[3]]).contiguous(),
                )

    def forward(
        self,
        x_local: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        out: torch.Tensor | None = None,
        tail=None,
        bf16: bool = False,
    ) -> torch.Tensor:
        """ar: ``x_local`` [M, H] BF16 with its routing ``topk_weights`` / ``topk_ids`` [M, topk] ([M, topk + 1] with
        a shared expert, its id E in the last column), the same on every rank -> the layer's output [M, H] BF16.
        ag_rs: this rank's M_r tokens and their routing (pad a shorter batch with rows routed to -1: they get 0) ->
        their output [M_r, H] BF16. ``out``: a contiguous BF16 tensor of the output's shape to write and return.

        Routed ids lie in [0, E) or are -1 (masked); the shared expert counts with its weight where the row's first
        id is >= 0 and its last id is E. A wait of a fused kernel on a peer gives up after ``WAIT_S`` seconds
        (``FIRST_WAIT_S`` on this instance's first forward of a batch size), sets ``error_flag()`` and goes on.
        ar inside CUDA graph capture: batches past their table's ``graph_hi`` (DeepSeek-V4.1: M 10-16, DeepSeek-V4-Pro:
        M 10-12) take the stream tier, not the decode tier eager calls take; their outputs agree within the acceptance,
        not bitwise.

        Raises, before any collective: ValueError for a ``tail``, an x that is no contiguous BF16 [M, H], routing of
        another shape, inputs or ``out`` on another device, more rows per rank than ``max_local_tokens``, an ``out``
        that is no contiguous BF16 of the output's shape and a batch past 32-bit byte offsets; TypeError for ids other
        than int32 / int64 or weights that are not floating; RuntimeError inside CUDA graph capture for a batch that
        would build workspace buffers (the H-splits' first batch: run the batch size eagerly first).
        """
        cfg = self.cfg
        m = self._check_args(x_local, topk_weights, topk_ids, out, tail)
        if m == 0:
            self.last_path = ()
            return torch.empty_like(x_local) if out is None else out
        self._path = []
        ids = topk_ids.to(torch.int32).contiguous()
        tw = topk_weights.to(torch.float32).contiguous()
        M = m if cfg.comm_mode == "ar" else cfg.world_size * m
        # The batch's plan (plan.py): its tier's steps, run by the executor (exec.py).
        c = plan.Cursor(self._plan(M))
        if cfg.comm_mode == "ar":
            part = torch.empty_like(x_local) if out is None else out
            # The kernels store the output in 4-byte words: an output off a 4-byte boundary takes one more copy.
            dst = part if part.data_ptr() % 4 == 0 else torch.empty_like(part)
            self._exec.run(c, x_local, tw, ids, dst)
            assert c.done(), c.plan
            if dst is not part:
                part.copy_(dst)
                self._path.append("output_copy")
            self._seen.add(m)
            self.last_path = tuple(self._path)
            return part
        home = torch.empty_like(x_local) if out is None else out
        self._exec.run(c, x_local, tw, ids, home)
        assert c.done(), c.plan
        self._seen.add(M)
        self.last_path = tuple(self._path)
        return home

    __call__ = forward

    def _check_args(self, x, tw, ids, out, tail):
        cfg, dev, H = self.cfg, self.device, self.cfg.model_dim
        if tail is not None:
            raise ValueError("MegaMoeTPGfx942: no fused tail (gfx950 ag_rs only)")
        if (
            x.dim() != 2
            or x.shape[1] != H
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
        ):
            raise ValueError(
                f"MegaMoeTPGfx942: x must be a contiguous bfloat16 [M, {H}] tensor, got {x.dtype} "
                f"{tuple(x.shape)}"
            )
        m, width = x.shape[0], self._width()
        if tuple(ids.shape) != (m, width) or tuple(tw.shape) != (m, width):
            what = " (topk routed columns, then the shared expert's)"
            raise ValueError(
                f"MegaMoeTPGfx942: topk_ids / topk_weights must be [{m}, {width}]{what if self._shared else ''}, "
                f"got {tuple(ids.shape)} / {tuple(tw.shape)}"
            )
        if ids.dtype not in (torch.int32, torch.int64) or not tw.is_floating_point():
            raise TypeError(
                f"MegaMoeTPGfx942: topk_ids must be int32 / int64 and topk_weights floating, got "
                f"{ids.dtype} / {tw.dtype}"
            )
        for name, t in (
            ("x", x),
            ("topk_weights", tw),
            ("topk_ids", ids),
            ("out", out),
        ):
            if t is not None and t.device != dev:
                raise ValueError(
                    f"MegaMoeTPGfx942: {name} is on {t.device}, the layer on {dev}"
                )
        world = cfg.world_size
        M = m * world if cfg.comm_mode == "ag_rs" else m
        if -(-M // world) > cfg.max_local_tokens:
            raise ValueError(
                f"MegaMoeTPGfx942: {M} rows exceed max_local_tokens {cfg.max_local_tokens} x world_size {world}"
            )
        if out is not None and (
            out.dtype != torch.bfloat16
            or tuple(out.shape) != (m, H)
            or not out.is_contiguous()
        ):
            raise ValueError(
                f"MegaMoeTPGfx942: out must be a contiguous bfloat16 [{m}, {H}] tensor"
            )
        if max(M * cfg.topk * self._weights.inter_padded * 4, M * H * 2) >= _MAX_BYTES:
            raise ValueError(
                f"MegaMoeTPGfx942: M={M} is too large: M * topk * I_padded * 4 and M * H * 2 must be below 2**31"
            )
        return m

    def _width(self):
        return self.cfg.topk + 1  # the routed columns, then the shared expert's

    def _limit_of(self, M):
        # The `limit` launch argument of an M-row batch's waits.
        return _wait_limit(WAIT_S if M in self._seen else FIRST_WAIT_S)

    def _launch(self, name, kernel, *args):
        args = (_arg(a) if isinstance(a, torch.Tensor) else a for a in args)
        _run_compiled(kernel, *args, current_stream_arg(self.device))
        self._path.append(name)

    def _q_sync(self, blocks, attr="_qsyncs"):
        # The stream Gate/Up's qsync words of `blocks` sorted blocks (stream.QSYNC_WORDS each, carried from call to
        # call): zero when allocated, grown by doubling; the old ones are kept (a captured graph keeps the address).
        # attr "_qsyncs_g": the stream H-split's group pairs' words (ag_rs), apart from the row ones (ar).
        held = getattr(self, attr, None)
        if held is None:
            held = []
            setattr(self, attr, held)
        words = blocks * stream.QSYNC_WORDS
        if not held or held[-1].numel() < words:
            n = max(words, 2 * held[-1].numel()) if held else words
            held.append(torch.zeros((n,), dtype=torch.int32, device=self.device))
        return held[-1]

    def _plan(self, M):
        # An M-row batch's plan.plan, kept by (M, graph); graph: ar inside CUDA graph capture or prepare()'s warm-up of
        # it, asked only in the table's graph window.
        lo, hi = self._window
        graph = lo < M <= hi and (self._graph_tier or torch.cuda.is_current_stream_capturing())
        p = self._plans.get((M, graph))
        if p is None:
            mlt = self.cfg.max_local_tokens
            p = self._plans[M, graph] = plan.plan(self._model, self.cfg.comm_mode, M, graph=graph, mlt=mlt)
        return p

    def _quantize(self, x, rows, cols, dtype, name, out=None):
        # Per-row FP8 of x [rows, cols] of dtype "bf16" or "f32" (compile_row_quant_fp8's); name: its label.
        if out is None:
            q = torch.empty(
                (rows, cols), dtype=torch.float8_e4m3fnuz, device=self.device
            )
            s = torch.empty((rows,), dtype=torch.float32, device=self.device)
        else:
            q, s = out
        dev = self.device.index
        kernel = _kernel(common.compile_row_quant_fp8, dev, cols, dtype)
        self._launch(name, kernel, x, q, s, rows)
        return q, s

    def _prep(self, c, x, tw, ids, out, xs, loc_ids=None, counts=None):
        # c's prep step: sort the routes into blocks of BM rows and quantize x (xs given: x is FP8 already); the shared
        # expert's column is never sorted (loc_ids given: nor written, _SharedLocal; FUSED: the first ceil(M / BM)
        # blocks, of expert E; DET: the deterministic sort). counts: the plan's prep_count step before it, the
        # deterministic sort in two launches. -> (BM, FUSED, sort, loc_ids, xq, xs)
        st = c.take("prep")
        kw = dict(st.kw)
        block_m, fused, det = kw["BM"], kw["FUSED"], kw["DET"]
        w = self._weights
        M, H = x.shape
        cols, E, dev = ids.shape[1], w.experts, self.device
        if self.cfg.comm_mode == "ar":  # the caller's routing (an ag_rs layer's: its own gathered buffers)
            ids, tw = _prep_routes(ids), _prep_routes(tw)
        n_sort = stream.stream_prep_sizes(M, cols, E, block_m)[0]
        _, rows, blocks = stream.stream_prep_sizes(M, cols - 1, E, block_m)
        if fused:
            rows, blocks = rows + -(-M // block_m) * block_m, blocks + -(-M // block_m)
        i32 = torch.int32
        sort = (
            torch.empty((rows,), dtype=i32, device=dev),
            torch.empty((rows,), dtype=torch.float32, device=dev),
            torch.empty((blocks,), dtype=i32, device=dev),
            torch.empty((2,), dtype=i32, device=dev),
        )
        local = loc_ids is not None
        if not local:
            loc_ids = torch.empty((M, cols), dtype=i32, device=dev)
        quant = xs is None
        if quant:
            xq = torch.empty((M, H), dtype=torch.float8_e4m3fnuz, device=dev)
            xs = torch.empty((M,), dtype=torch.float32, device=dev)
        else:
            xq = x
        kw = dict(
            H=H,
            TOPK=cols,
            E=E,
            BM=block_m,
            SHARED=self._shared,
            QUANT=quant,
            **({"LOCAL_SHARED": True} if local else {}),
            **({"FUSED": True} if fused else {}),
            **({"DET": True} if det else {}),
        )
        name = st.label
        args = (ids, tw, x, *sort, loc_ids, xq, xs, out, M, n_sort, rows)
        if counts is not None:
            # the deterministic sort as two launches: the sorting workgroups' counts per expert first (SPLIT 1, into
            # cnt), then the sort summing them (SPLIT 2) instead of every workgroup counting every route
            es = 256 * -(-E // 256)
            if getattr(self, "_sort_cnt", None) is None or self._sort_cnt.numel() < n_sort * es:
                self._sort_cnt = torch.empty((stream._PREP_SORT_WGS * es,), dtype=torch.int32, device=dev)
            cnt = self._sort_cnt
            count = _kernel(stream.compile_stream_prep, dev.index, **kw, SPLIT=1)
            self._launch(counts.label, count, ids, tw, x, *sort, loc_ids, cnt, xs, out, M, n_sort, rows)
            prep = _kernel(stream.compile_stream_prep, dev.index, **kw, SPLIT=2)
            self._launch(name, prep, ids, tw, x, *sort, loc_ids, cnt, xs, out, M, n_sort, rows)
            return block_m, fused, sort, loc_ids, xq, xs
        prep = _kernel(stream.compile_stream_prep, dev.index, **kw)
        self._launch(name, prep, *args)
        return block_m, fused, sort, loc_ids, xq, xs

    def _balanced_batch(self, start, m):
        # Rows [start, start + m) of the warm-up batch: x 0, token i's slot j on expert (i * topk + j) % experts.
        cfg, dev = self.cfg, self.device
        x = torch.zeros((m, cfg.model_dim), dtype=torch.bfloat16, device=dev)
        ids = (
            torch.arange(start, start + m, device=dev)[:, None] * cfg.topk
            + torch.arange(cfg.topk, device=dev)
        ) % cfg.experts
        tw = torch.full((m, cfg.topk), 1.0 / cfg.topk, dtype=torch.float32, device=dev)
        ids = torch.cat([ids, torch.full_like(ids[:, :1], cfg.experts)], dim=1)
        tw = torch.cat([tw, torch.ones_like(tw[:, :1])], dim=1)
        return x, tw, ids.to(torch.int32)

    def prepare(
        self,
        local_tokens,
        tail: bool = False,
        tail_bf16: bool = False,
        warmup: bool = True,
    ) -> None:
        """Collective, before serving or CUDA graph capture: compile and run once every kernel of the batches of
        these local token counts (ar: every M with ceil(M / world_size) in ``local_tokens``, on both tiers where
        capture changes it -- its table's ``graph_hi``; ag_rs: every M_r in it), building the workspace buffers
        their tiers take on a first batch (the H-splits'), then check every rank's watchdog, ``reset()`` and retry
        once on a timeout. Raises ValueError for a fused tail and RuntimeError when the warm-up launches time out
        twice.
        """
        if tail or tail_bf16:
            raise ValueError("MegaMoeTPGfx942: no fused tail (gfx950 ag_rs only)")
        if not warmup:
            return
        cfg = self.cfg
        ts = [local_tokens] if isinstance(local_tokens, int) else list(local_tokens)
        tp = cfg.world_size
        if cfg.comm_mode == "ag_rs":
            batches = [(cfg.rank * t, t) for t in sorted({t for t in ts if t > 0})]
        else:
            ms = {m for t in ts for m in range((t - 1) * tp + 1, t * tp + 1) if m > 0}
            batches = [(0, m) for m in sorted(ms)]
        # ar: the batches that leave the decode tier inside CUDA graph capture, once more on the stream tier
        lo, hi = self._window
        graph = [(s, m) for s, m in batches if lo < m <= hi]
        for _ in range(2):
            for start, m in batches:
                self.forward(*self._balanced_batch(start, m))
            self._graph_tier = True
            try:
                for start, m in graph:
                    self.forward(*self._balanced_batch(start, m))
            finally:
                self._graph_tier = False
            torch.cuda.synchronize(self.device)
            errs = [None] * tp
            dist.all_gather_object(errs, self.poll_errors(), group=self._comm.cpu_group)
            if not any(errs):
                return
            self.reset()
        raise RuntimeError(
            f"MegaMoeTPGfx942.prepare: warmup launches timed out (error bits per rank: {errs})"
        )

    @property
    def max_local_tokens(self) -> int:
        """``cfg.max_local_tokens``: the most rows per rank of a forward (ar: ceil(M / world_size), ag_rs: M_r)."""
        return self.cfg.max_local_tokens

    def tail_ok(self, local_tokens: int) -> bool:
        """Whether forward(tail=...) runs for this local token count: never (no fused tail)."""
        return False

    def error_flag(self) -> torch.Tensor:
        """The sticky watchdog bits as a device tensor (no sync): nonzero once a fused wait gave up (2 the decode tier, 4
        the ar stream tier's exit, 8 the other waits: the ag_rs entry, the H-splits' landings and transfers); the
        outputs since are invalid.
        """
        return self._err

    def poll_errors(self) -> int:
        """``error_flag()`` on the host (synchronizes)."""
        return int(self._err.item())

    def check_errors(self) -> None:
        """Raise RuntimeError (and clear the bits) if a wait gave up since the last check."""
        bits = self.poll_errors()
        if bits:
            self.clear_errors()
            raise RuntimeError(
                f"MegaMoeTPGfx942: a wait on a peer gave up (error bits {bits:#x}): outputs since the last check "
                "are invalid; reset() (collective) before the next forward"
            )

    def clear_errors(self) -> None:
        """Clear this instance's error bits."""
        self._err.zero_()

    def reset(self) -> None:
        """Collective: restart the cross-rank state shared by the instances of the workspace (after a timeout) and
        clear this instance's error bits."""
        if self._ws is not None:
            self._ws.reset()
        self.clear_errors()

    def close(self) -> None:
        """Collective: release the weights and this instance's share of the workspace and communicator."""
        self._weights = self._shared_full = self._shared_rows = None
        self._w2 = self._sw2s = self._sw2d = None
        if self._ws is not None:
            host.release(self._ws_key)
            self._ws = None
        if self._comm is not None:
            host.release(self._comm_key)
            self._comm = None
