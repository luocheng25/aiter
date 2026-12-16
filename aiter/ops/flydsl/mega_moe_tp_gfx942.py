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
    decode,
    down_lm,
    down_tp,
    gateup_lm,
    host,
    hsplit,
    midag,
    plan,
    stream,
)
from .kernels.mega_moe_tp_gfx942.plan import Decode, HDecode, HPrefill, HStream, Prefill, R, Stream, Table
from .kernels.mega_moe_tp_gfx942.prefill import compile_a8w4_gemm1, compile_a8w4_gemm2
from .kernels.mega_moe_tp_gfx942.w2h import exec as w2h_exec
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
    w2h_k_order,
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
STREAM_DOWN_PREFETCH = 4
STREAM_DOWN_PREFETCH_SMALL = 2
STREAM_DOWN_W_AUX_H5120 = 2
STREAM_GATEUP_PREFETCH = 5
STREAM_GATEUP_W_AUX = 2
STREAM_GATEUP_SHARED_WAVES = {16: 7, 32: 5, 64: 4}
STREAM_GATEUP_ACT_BYTES_H5120 = 16
GATHER_ITEMS = 4
GATHER_FROM = 2048
SHARED_GEMM_CHUNK_BYTES = 40960 * 5120
SHARED_MID_WAVE_ROW_MAX_M = 512
# M5 (kernels.md 3.5 E): the ag_rs prefill tier's H-split Down (ModelLayer.w2h; its tables' prefill h rows): the mid
# all-gather's landing in SDMA chunks of HSPLIT_CHB sorted blocks.
HSPLIT_CHB = 64
# M6 (kernels.md 3.5 E): the H-splits' mid quantized per 1 x 128 group of each rank's I slice ([128] x 4 + [64] for I
# 576) -- the Gate/Up quantizes in its epilogue into 64-row blocks of 64 x (I + 4 groups) bytes, down_lm merges the
# group scales in its K loop over w2h reordered by K group (weights.w2h_k_order).
# HSPLIT_G128: always on (no per-row H-split mid any more), kept for readers of the flag.
HSPLIT_G128 = True
# The H-split's Gate/Up gateup_lm (kernels.md 3.2 E): row tiles of 2 sorted blocks x 128-column groups in sorted
# order, XCD chunks of HSPLIT_GU_XCD_CH items; 16-byte w1 and at most gateup_lm.E_MAX experts.
HSPLIT_GU_XCD_CH = 40
# M8 (kernels.md 3.5 E2): the ag_rs stream tier's H-split (ModelLayer.w2h; its Gate/Up quantizes the mid per 1 x 128
# group of the rank's I slice, its Down H reads w2h -- its down_h: the table row's): the mid all-gather's SDMA chunks
# of that many sorted blocks (a FENCE a chunk serializes its queue), by block rows.
STREAM_HSPLIT_CHB = {16: 32, 32: 32, 64: 32}


# The kernels address activations, the intermediate and its quantization with 32-bit byte offsets.
_MAX_BYTES = 1 << 31
# The GPU's smallest page: bytes on the page of a tensor's last byte are mapped.
_PAGE = 4096


def _tp_fields(NSPLIT, NX, NY, TT, **fields):
    # plan.Stream / plan.Prefill's tp: a Down_tp's DownTP fields but WORLD, H, TOPK and OWNER, as (name, value) pairs
    return tuple({"NSPLIT": NSPLIT, "NX": NX, "NY": NY, "TT": TT, **fields}.items())


# The shared expert's preshuffle GEMM tiles by (N, K): (from M rows, (tile_m, tile_n, tile_k)), increasing; the whole
# shared experts (_SharedLocal) of Pro by its N 6144 / 7168, of DeepSeek-V4.1 by its N 4608 / 5120 (its Down's K 2304
# is not 512-aligned: from 0 rows).
SHARED_GEMM = {
    (1152, 5120): ((4096, (64, 192, 256)),),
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
    runs it by comm mode (empty: unknown), its kernel hooks and its tier table of each comm mode (``plan.Table``;
    checked by ``plan.check`` here)."""

    name: str
    world: int
    hidden: int
    experts: int
    topk: int
    inter: int
    shared: bool
    modes: tuple
    serving: dict
    # w2 only as the H-split w2h (this rank's H / world rows over every rank's I: _hsplit_weights), whatever
    # MegaMoeTPGfx942's w2h_only says, no TP-layout copy; a comm mode outside w2h_modes reads it by the H-split kernels:
    # the whole-layer decode kernel, then the stream H-split (the tables' h / h_ar rows: kernels.md 3.5 E2 / E3), ag_rs
    # past it the prefill H-split (its h rows: M5) on the local shared expert.
    w2h: bool = False
    # The comm modes whose tables' w2h rows (plan.HDecode / HStream / HPrefill) run the w2h family
    # (kernels/mega_moe_tp_gfx942/w2h, kernels.md 1.7) on w2 as w2h (as w2h does; a TP-layout w2 too only for the
    # other rows of such a table: MegaMoeTPGfx942._tp_w2): DeepSeek-V4.1-Flash's and its MTP layer's ("ar", "ag_rs"),
    # Pro's ("ag_rs",), every row of their tables the family's.
    w2h_modes: tuple = ()
    # The device's XCDs (MI300X 8, MI308X 4) for the kernels that deal work out by XCD: the prefill tier's, the
    # streamed Down_tp and the stream tier's with the fused shared expert (gateup_lm: a power of two, at most
    # gateup_lm.XCDS_MAX).
    xcds: int = common.XCDS
    w1_w16: bool = False  # w1 in the 16-byte layout of common.py (the Gate/Up of Pro and DeepSeek-V4.1, MTP too)
    w2_w16: bool = False  # w2 in that layout (Pro's Down)
    decode_w_aux: tuple = (0, 0)  # cache policy bits of the decode Gate/Up's and mixed Down's weight loads
    # (block rows, waves per EU) of the stream Gate/Up with the fused shared expert where STREAM_GATEUP_SHARED_WAVES
    # does not fit (DeepSeek-V4.1's 16-byte block 16: 7 waves spill).
    stream_gateup_waves: tuple = ()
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
# (weights_from); the deployment of its MTP layer and of DeepSeek-V4-Pro is unknown.
MODELS = (
    # Fitted on 4x MI300X (kernels.md 1.4); H-split columns: H / world 1280 = 5 blocks of 256 (column groups 4 / 1).
    ModelLayer("DeepSeek-V4.1-Flash TP4", 4, 5120, 384, 6, 576, True, ("ar", "ag_rs"), serving={
        "ar": Serving(max_local_tokens=256, max_m=256, graph_max_m=136),
        "ag_rs": Serving(max_local_tokens=8192, max_m=4096),
    }, w2h=True, w2h_modes=("ar", "ag_rs"), xcds=8, w1_w16=True, decode_w_aux=(2, 2), stream_gateup_waves=((16, 6),),
       ar=Table((
        # the w2h family's whole-layer decode kernel (w2h_modes; kernels.md 3.2 A), at M 1 w2h decoded before the mid
        # arrives (pre)
        (1, HDecode(pre=True)),
        (16, HDecode()),
        # the w2h family's ar stream tier (w2h_modes; kernels.md 3.5 E3); blocks of 32 up to M 136 with 64 Down H
        # columns a wave
        (R(1), HStream(16, (4, 2, 4))),
        (136, HStream(32, (4, 4, 4))),
        (256, HStream(32, (4, 2, 4))),
        (R(13), HStream(32, (4, 2, 4), rxcd=4)),
        (R(44), HStream(64, (8, 2, 8), rxcd=4)),
    ), graph_hi=9, chunks=True), ag_rs=Table((
        # the w2h family (w2h_modes; kernels.md 3.2 A, 3.5 E2, E): its whole-layer decode kernel, its stream tier
        # (blocks of 16 / 32 / 64, past M_r 64 the routed blocks in XCD chunks, blocks of 64 with the entry's head up
        # to R 70), its prefill (H / world 1280 in column groups of 4 blocks of 256 and 1; Down row tiles of 128 rows,
        # past M_r 4096 of 256)
        (4, HDecode()),
        (R(1), HStream(16, (4, 2, 4))),
        (64, HStream(32, (4, 2, 4))),
        (R(25), HStream(32, (4, 2, 4), rxcd=4)),
        (R(70), HStream(64, (8, 2, 8), rxcd=4, head=1)),
        (4096, HPrefill(2, ((256, 4), (256, 1)), wgs=64)),
        (None, HPrefill(4, ((256, 4), (256, 1)), wgs=64)),
    ))),
    # Its MTP layer: ar the w2h family (w2h_modes; kernels.md 3.2 A, 3.5 E3; on 4x MI300X): its whole-layer decode
    # kernel up to M 12 (at M 1 pre), its stream tier (blocks of 16, of 32 past R 1, in XCD chunks past R 2, of 64 past
    # R 13), past R 96 in chunks of it; ag_rs (fitted on 4x
    # MI300X) the w2h family (w2h_modes; kernels.md 3.2 A, 3.5 E2, E): its whole-layer decode kernel up to M_r 4, its
    # stream tier (H / world 1280 Down H columns; past M_r 64 the routed blocks in XCD chunks, past R 20 blocks of 64
    # with the entry's head), past R 90 its prefill (1280 columns in groups of 4 blocks of 256 and 1; Down row tiles of
    # 128 rows, past M_r 1536 of 256).
    ModelLayer("DeepSeek-V4.1-Flash MTP TP4", 4, 5120, 128, 3, 576, True, ("ar", "ag_rs"), serving={}, w1_w16=True,
               w2h_modes=("ar", "ag_rs"), ar=Table((
        (1, HDecode(pre=True)),
        (12, HDecode()),
        (R(1), HStream(16, (4, 2, 4))),
        (R(2), HStream(32, (4, 2, 4))),
        (R(13), HStream(32, (4, 2, 4), rxcd=4)),
        (R(96), HStream(64, (8, 2, 8), rxcd=4)),
    ), chunks=True), ag_rs=Table((
        (4, HDecode()),
        (R(4), HStream(16, (4, 2, 4))),
        (64, HStream(32, (4, 2, 4))),
        (R(20), HStream(32, (4, 2, 4), rxcd=4)),
        (R(90), HStream(64, (8, 2, 8), rxcd=4, head=1)),
        (1536, HPrefill(2, ((256, 4), (256, 1)), wgs=64)),
        (None, HPrefill(4, ((256, 4), (256, 1)), wgs=64)),
    ))),
    # Fitted on 8x MI300X (kernels.md 1.4); column blocks of 1024 or 512 (H 7168 = 14 x 512; the streamed Down_tp
    # takes equal widths).
    ModelLayer("DeepSeek-V4-Pro TP8", 8, 7168, 384, 6, 384, True, ("ar", "ag_rs"), serving={}, xcds=8, w1_w16=True,
               w2_w16=True, decode_w_aux=(2, 2), w2h_modes=("ag_rs",), ar=Table((
        (22, Decode()),
        (R(0.75), Stream(16)),
        (256, Stream(32)),
        (R(13), Stream(32, shared="fold")),
        (R(56), Stream(64, down="tp", tp=_tp_fields(7, 32, 16, 8, NXT=256, NYT=128))),
        # from M 8192 the folded shared Down as Down_tp's C_s tasks (kernels.md 3.6)
        (8191, Prefill(tp=_tp_fields(14, 32, 16, 4, GX=8, GY=4, AX=4, AY=8))),
        (8192, Prefill(shared="c_s", tp=_tp_fields(14, 32, 16, 4, GX=8, GY=4, AX=4, AY=8))),
        (None, Prefill(shared="c_s", tp=_tp_fields(14, 48, 24, 4, GX=8, GY=4))),
    )), ag_rs=Table((
        # the w2h family (w2h_modes; kernels.md 3.2 A, 3.5 E2, E): its whole-layer decode kernel, its stream tier
        # (H / world = 896 Down H columns in workgroups of 128; past M_r 32 the routed blocks in XCD chunks), past
        # M_r 576 its prefill (896 columns in groups of 3 blocks of 256 and 1 of 128; Down row tiles of 128 rows, past
        # M_r 1152 of 256)
        (2, HDecode()),
        (32, HStream(16, (4, 2, 4))),
        (R(25), HStream(32, (4, 2, 4), rxcd=4)),
        (576, HStream(64, (4, 2, 4), rxcd=4, head=1)),
        (1152, HPrefill(2, ((256, 3), (128, 1)))),
        (None, HPrefill(4, ((256, 3), (128, 1)))),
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


def _stream_down_shared(N, K, block_m):
    return (
        block_m >= 32
        and N % 512 == 0
        and stream.down_stream_lds(K, block_m, W=4, R=8)
        <= common.LDS_BYTES
    )


def _stream_down_params(N, K, block_m):
    # (four waves of 8 row blocks share the activation rows in LDS, eight waves of 4 in their place, the options).
    shared = _stream_down_shared(N, K, block_m)
    eight = shared and block_m == 64 and K >= 512
    small = block_m == 32 and K >= 512
    lds_acts = eight or small or (shared and block_m == 32)
    prefetch = STREAM_DOWN_PREFETCH if block_m == 64 else STREAM_DOWN_PREFETCH_SMALL
    return shared, eight, {"PREFETCH": prefetch, "W_AUX": STREAM_DOWN_W_AUX_H5120, "LDS_ACTS": lds_acts}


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
def _stream_gateup_kernel(
    N,
    K,
    topk,
    block_m,
    experts,
    limit,
    act,
    device,
    *,
    w16=False,
    shared=False,
    aux=0,
    xcds=0,
    ag=0,
    ag_from=0,
    eu_waves=0,
    rxcd=0,
    qout=False,
    qland=None,
    qpush=None,
):
    waves = 4  # a workgroup's
    steps = max(STREAM_GATEUP_ACT_BYTES_H5120 * waves // block_m, 1)
    wide = block_m == 64 and K % 128 == 0
    tile = {"W": waves, "ACT_STEPS": max(steps, 2) if wide else steps, "LUT_LDS": not wide}
    if w16:
        tile["W16"] = True
    if shared:
        # The routed-only kernel's occupancy (its registers; LDS at block 64).
        tile.update(SHARED=True, WAVES_PER_EU=eu_waves or STREAM_GATEUP_SHARED_WAVES[block_m])
        if aux:
            tile["SHARED_AUX"] = aux
        if xcds:
            tile["XCDS"] = xcds
    if ag:
        tile.update(AG=ag, AG_FROM=ag_from)
    if rxcd:
        tile["RXCD"] = rxcd
    if qout:
        tile["QOUT"] = True
    if qland is not None:
        tile["QLAND"] = qland
    if qpush is not None:
        tile["QPUSH"] = qpush
    return stream.compile_a8w4_gateup_stream(
        N=N,
        K=K,
        TOPK=topk,
        BLOCK_M=block_m,
        E=experts,
        PREFETCH=STREAM_GATEUP_PREFETCH,
        W_AUX=STREAM_GATEUP_W_AUX,
        SWIGLU_LIMIT=limit,
        ACT=act,
        **tile,
    )


@functools.cache
def _stream_down_kernel(
    N,
    K,
    topk,
    block_m,
    experts,
    device,
    tp,
    xcds=common.XCDS,
    w16=False,
    shared=False,
    aux=0,
):
    shared_lds, eight, options = _stream_down_params(N, K, block_m)
    tile = dict(R=4, W=8) if eight else dict(R=8, W=4) if shared_lds else {}  # noqa: C408
    if tp is not None:
        # Down_tp: four waves of 8 row blocks; LDS_ACTS on block 32 only.
        tile = {"R": 8, "W": 4, "SHARE": shared_lds, "TP": tp}
        options["LDS_ACTS"] = shared_lds and block_m == 32
        if xcds != common.XCDS:
            options["XCDS"] = xcds
    if w16:
        options["W16"] = True
    if shared:
        options["SHARED"] = True
        if aux:
            options["SHARED_AUX"] = aux
        if tp is None and xcds != common.XCDS:
            # the fused shared blocks taken XCD by XCD (the Down, not Down_tp: compile_a8w4_down_stream)
            options["XCDS"] = xcds
    return stream.compile_a8w4_down_stream(
        N=N,
        K=K,
        TOPK=topk,
        BLOCK_M=block_m,
        E=experts,
        **options,
        **tile,
    )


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


class _SharedFold:
    # The shared expert as one more route of the routed experts' last reduction (kernels.md 3.6): its Gate/Up GEMM,
    # shared_fold_mid and Down GEMM write M rows of the routes buffer from the routed path's FP8 input. With a side
    # stream: start records the dependency on the current stream, fork issues the chain there (after the routed
    # Gate/Up launch), join makes the current stream wait for it (before the kernel that reads its rows); else start
    # issues it. c: the plan's cursor (the fold steps' labels).
    def __init__(self, layer, tw, ids, side, c):
        self.layer, self.tw, self.ids, self.side, self.c = layer, tw, ids, side, c
        self.current = torch.cuda.current_stream(layer.device)
        self.pending = None
        self.c_out = None  # (q, scale) views: shared_fold_mid writes there, the Down runs in Down_tp (C_s)

    def _chain(self, xq, xs, out, loc, base):
        layer, w = self.layer, self.layer._weights
        M, H = xq.shape
        dev = xq.device
        gate_up = torch.empty(
            (M, w.shared_w1.shape[0]), dtype=torch.bfloat16, device=dev
        )
        gemm = (xq, w.shared_w1, xs.view(M, 1), w.shared_w1_scale, gate_up)
        _shared_gemm(*gemm, _shared_chunk(M, H))
        layer._path.append(self.c.take("fold_gateup").label)
        kp = w.shared_w2.shape[1]
        if self.c_out is None:
            mq = torch.empty((M, kp), dtype=torch.float8_e4m3fnuz, device=dev)
            ms = torch.empty((M, 1), dtype=torch.float32, device=dev)
        else:
            mq, ms = self.c_out
            kp = mq.shape[1]  # Down_tp's K (the GEMM's is padded to 128)
        lanes = (
            64
            if M <= SHARED_MID_WAVE_ROW_MAX_M
            else common.mid_row_lanes(w.inter_padded)
        )
        mid = _kernel(
            common.compile_shared_mid,
            dev.index,
            I=w.inter_padded,
            KP=kp,
            COLS=self.ids.shape[1],
            E=w.experts,
            SWIGLU_LIMIT=layer._limit,
            ACT=layer._model.act,
            LANES=lanes,
        )
        name = self.c.take("fold_mid").label
        layer._launch(name, mid, gate_up, self.ids, self.tw, mq, ms, loc, M, base)
        if self.c_out is not None:
            return
        _shared_gemm(mq, w.shared_w2, ms, w.shared_w2_scale, out)
        layer._path.append(self.c.take("fold_down").label)

    def start(self, xq, xs, out, loc, base):
        if self.side is None:
            self._chain(xq, xs, out, loc, base)
            return
        ready = torch.cuda.Event()
        ready.record(self.current)
        self.pending = (ready, xq, xs, out, loc, base)

    def fork(self):
        if self.pending is None:
            return
        ready, *args = self.pending
        self.pending = None
        self.side.wait_event(ready)
        self.layer._path.append(self.c.take("fold_fork").label)
        with torch.cuda.stream(self.side):
            self._chain(*args)
        for t in (*args[:4], self.tw, self.ids):
            t.record_stream(self.side)

    def join(self):
        self.fork()
        if self.side is not None:
            self.current.wait_stream(self.side)
            self.layer._path.append(self.c.take("fold_join").label)


class _SharedLocal:
    # The ag_rs prefill tier (plan.Prefill local): the whole shared expert on this rank's M_r rows (kernels.md 3.6),
    # on a side stream from before the entry on: created before quant_ag (records the dependency), launch -- before the
    # front end -- allocates routes (the sorted rows, then M_r shared rows) and loc and issues the chain: loc's last
    # column -1, row quant of x, Gate/Up GEMM, shared_local_mid (loc's last column of this rank's tokens: the
    # LOCAL_SHARED stream_sort leaves the column alone), Down GEMM (deferred: issued by down(), after the current
    # stream's work so far); join makes the current stream wait for it (before the kernel reading it).
    def __init__(self, layer, c, x, ids, tw):
        self.layer, self.c, self.x, self.ids, self.tw = layer, c, x, ids, tw  # c: the plan's cursor (its local steps)
        self.current = torch.cuda.current_stream(layer.device)
        self.side = _side_stream(layer.device)
        self.ready = torch.cuda.Event()
        self.ready.record(self.current)
        self.routes = None
        self.down_args = None  # (mq, ms, rows): the Down GEMM not issued yet
        self.xq = None  # this rank's rows quantized by the entry (the plan's preq), else here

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
        a communicator, and with one ``model_dim`` and ``max_local_tokens`` the fused sums' buffers. The layers with
        ``ModelLayer.w2h`` (DeepSeek-V4.1-Flash TP4) keep ``w2`` only as the H-split w2h (this rank's ``model_dim /
        world_size`` rows over every rank's ``inter_dim``), no TP-layout copy, read by every tier (README 2, 3.1: an ar
        layer's decode tier the w2h family's kernel, past it the stream tier's, the w2h family's, its batches past its
        stream tier in chunks of it; an ag_rs layer's tiers the w2h family's, as below); their ``set_weights`` is
        collective. An instance whose comm mode its ``ModelLayer.w2h_modes`` holds (both layers of DeepSeek-V4.1-Flash
        TP4 and of its MTP layer, the ag_rs one of DeepSeek-V4-Pro TP8) keeps ``w2`` as w2h, for its table's w2h family
        rows (kernels.md 1.7), exchanged by its ``set_weights`` (collective); an ar one's workspace holds its decode
        tier's state and its stream tier's landing and exit inbox; a TP-layout copy, and the workspace buffers of the
        TP-layout tiers, only for rows of its table that are not the family's (those five: none). ``w2h_only``: no
        effect on these (kept for the callers that pass it), ValueError on the other layers.

        ``weights_from`` (no weights given then): another open instance of the same layer -- the same ``world_size``,
        ``rank``, ``model_dim``, ``inter_dim``, ``experts`` and ``topk``, the ranks of ``group`` and ``device`` -- whose
        converted weights this one reads too, without converting or copying them (e.g. the ar
        instance of a model's layer from its ag_rs one, README 2); the workspace stays its own. Either instance's
        ``set_weights`` gives it weights of its own; ``close`` of one leaves the other's.

        Raises ValueError off gfx942, for an unknown ``comm_mode`` or activation, a gfx950 field, a bad
        ``swiglu_limit``, a layer outside ``MODELS``, ``w2h_only`` on a layer without ``ModelLayer.w2h``, an ag_rs layer
        with it whose ``max_local_tokens`` takes the H-split past its 32-bit offsets (at most 33946 for
        DeepSeek-V4.1-Flash TP4), a cfg rank /
        world_size other than the group's, and an ag_rs layer whose entry inbox -- ``world_size`` x
        ``max_local_tokens`` rows of ``model_dim`` + 128 bytes -- reaches 2**31 bytes (``max_local_tokens`` at most
        102300 for DeepSeek-V4.1-Flash TP4 and its MTP layer, 36792 for DeepSeek-V4-Pro TP8); and as ``set_weights``.
        With ``weights_from``: ValueError for weights given too, a closed instance or another layer, group or device,
        and for converted weights it does not hold that this layer's batches read (an ag_rs layer's whole shared
        expert from an ar one, an ar layer's TP-layout ``w2`` from a w2h family one -- the ar layer of Pro from its
        ag_rs one -- and its shared rows of ``w2_scale`` -- batches of its table's c_s prefill
        rows (Pro: from 8192 rows) -- from an ag_rs one); TypeError for no weights and no ``weights_from``.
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
        self._w2h_only = self._model.w2h  # whatever w2h_only says
        # the w2h family's tiers (ModelLayer.w2h_modes): w2 as w2h too
        self._w2h_exec = w2h_exec.Executor(self) if cfg.comm_mode in self._model.w2h_modes else None
        if w2h_only and not self._w2h_only and self._w2h_exec is None:
            raise ValueError(
                f"MegaMoeTPGfx942: w2h_only is for the layers with ModelLayer.w2h (DeepSeek-V4.1 TP4), got "
                f"comm_mode={cfg.comm_mode!r} for {self._model.name}: the other layers read the TP-layout w2"
            )
        if self._w2h_only and cfg.comm_mode == "ag_rs" and not self._hsplit_ok():
            raise ValueError(
                f"MegaMoeTPGfx942: max_local_tokens {cfg.max_local_tokens} takes the H-split's landing and route sums "
                f"past 32-bit byte offsets ({self._model.name}: w2 only as the H-split's, ModelLayer.w2h)"
            )
        if weights_from is not None:
            self._check_lender(weights_from, group)
        self._weights = self._shared = self._comm = None
        self._shared_full = self._shared_rows = None
        self._w2h = self._w2h_g = self._hsplit_rows = None
        self._sw2s = None  # the stream tier's H-split Down's shared rows (_gather_shared; its routed w2: _w2h_g)
        self._sw2h = None  # w2h: the shared expert's w2 rows of this rank's H / world from every rank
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
        self._comm_key, self._ws, self._dh = (id(group), id(cpu_group), device.index), None, None
        self._comm = host.acquire(
            self._comm_key, lambda: host.Comm(group, cpu_group, device)
        )
        try:
            H, m_max = cfg.model_dim, cfg.max_local_tokens * world
            # The model layers of one (world, H) share the workspace: sized for their largest moesum_lamport batch.
            mid_m = min(m_max, max(plan.lamport_end(m) for m in MODELS if (m.world, m.hidden) == (world, H)))
            self._ws_key = (self._comm_key, H, m_max)
            self._ws = host.acquire(
                self._ws_key,
                lambda: host.Workspace(self._comm, rank, world, H, m_max, mid_m=mid_m),
            )
            if self._tp_w2():
                self._ws.add_tp()  # the buffers of the TP-layout w2's tiers, which the w2h tiers never read
            if cfg.comm_mode == "ag_rs":
                self._ws.add_entry()
            if self._w2h_exec is not None:
                self._w2h_exec.workspace()
            if self._w2h_only and self._w2h_exec is None:
                # the decode tier's whole-layer kernel: the state of its DEST, shared by the workspace's layers of it
                dest = "dp" if cfg.comm_mode == "ag_rs" else "ar"
                self._dh = self._ws.add_dhsplit(self._width(), self._weights.inter_padded, dest)
                if cfg.comm_mode == "ag_rs":
                    self._ws.add_dhsplit_entry(self._width(), self._weights.inter_padded)
                else:
                    # the ar stream H-split's landing and exit inbox: a chunk's rows (its table's last stream row)
                    tokens = min(m_max, self._stream_end)
                    rows, rowb = tokens * self._width(), stream.ar_land_row_bytes(self._weights.inter_padded)
                    self._ws.add_har(rows, rowb, tokens * (H // world // hsplit.CAT_UNIT_COLS))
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
        into the whole shared expert, a layer with ``ModelLayer.w2h`` (DeepSeek-V4.1) exchanges ``w2``'s rows and the
        shared expert's w2 rows with every rank, one of ``ModelLayer.w2h_modes`` (Pro ag_rs, both MTP layers) ``w2``'s
        rows and, for its table's w2h decode rows and ar stream rows, the shared expert's w2 rows too: collective.
        ``w2`` and the shared expert's ``w2`` stay in the TP layout only on layers some of whose table rows read it (not
        the w2h layers, nor Pro ag_rs and the MTP layers, every row of whose tables is the w2h family's).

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
            self._w2h = self._w2h_g = self._hsplit_rows = None
            self._sw2s = self._sw2h = None
            tp = self._tp_w2()  # the TP-layout w2 and what only its tiers read
            self._weights = prepare_moe_a8w4_ptpc_weight(
                w1,
                w1_scale,
                w2,
                w2_scale,
                **dict(zip(SHARED_NAMES, shared)),
                w2_w16=self._model.w2_w16,
                w1_w16=self._model.w1_w16,
                shared_c=self._shared_tail(),
                shared_stream=plan.has_fused(self._model, self.cfg.comm_mode),
                routed_w2=tp,
                shuffled=True,
            )
            if has_shared and self._holds()["_shared_full"]:
                self._shared_rows = shared_slice_rows(*shared)
            if self._w2h_only or self._w2h_exec is not None:
                self._hsplit_rows = (w2, w2_scale)  # converted by _hsplit_weights (collective)
        self._shared = has_shared
        if self._shared_rows is not None and self._comm is not None:
            self._gather_shared()
        if self._hsplit_rows is not None and self._comm is not None:
            self._hsplit_weights()

    def _shared_tail(self):
        # Whether w2_scale carries the folded shared Down's rows (Down_tp's C_s, prefill SHARED_C): a layer some of
        # whose batches (M <= world x max_local_tokens) reach its table's c_s rows.
        cfg, low = self.cfg, plan.first(self._model, self.cfg.comm_mode, "c_s")
        return low is not None and low <= cfg.world_size * cfg.max_local_tokens

    def _tp_w2(self):
        # Whether some batch of this layer reads the TP-layout w2 (set_weights converts it, the workspace holds its
        # tiers' buffers: add_tp): a row of its table that is not the w2h family's (plan.HDecode / HStream / HPrefill),
        # on a layer without ModelLayer.w2h (whose tiers all read w2h).
        rows = getattr(self._model, self.cfg.comm_mode).rows
        return not self._w2h_only and not all(isinstance(row, (HDecode, HStream, HPrefill)) for _, row in rows)

    def _holds(self):
        # The converted arrays besides _weights the layer's batches read, on set_weights' conditions (_gather_shared:
        # _shared_full, _sw2s; _hsplit_weights: the rest, an ar layer's _sw2s -- w2h, or its stream tier the w2h
        # family's): weights_from borrows these.
        local = plan.first(self._model, self.cfg.comm_mode, "local") is not None
        ar = self.cfg.comm_mode == "ar" and (self._w2h_only or self._w2h_exec is not None and self._w2h_exec.ar_streams)
        return {
            "_shared_full": local,
            "_sw2s": (local and self._stream_hsplits()) or ar,
            "_w2h_g": self._w2h_only or self._w2h_exec is not None,
            "_sw2h": self._w2h_only or (self._w2h_exec is not None and self._w2h_exec.decodes),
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
        if self._tp_w2() and w.w2 is None:
            lacks.append("TP-layout w2")
        if self._shared_tail() and (w.w2_scale is None or w.w2_scale.shape[0] == w.experts):
            lacks.append("w2_scale's shared Down rows")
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
        # Whether the sorted rows of max_local_tokens keep the H-split's landing [world, rows, its row bytes] and route
        # sums [rows, H / world] within the kernels' 32-bit offsets (a w2h ag_rs layer: else rejected).
        cfg, world = self.cfg, self.cfg.world_size
        rows = stream.stream_prep_sizes(cfg.max_local_tokens * world, cfg.topk, cfg.experts, 64)[1]
        return rows * max(world * gateup_lm.land_row_bytes(cfg.inter_dim), cfg.model_dim // world * 2) < _MAX_BYTES

    def _stream_hsplits(self):
        # Whether some batch of this layer runs the ag_rs stream tier's H-split (a w2h layer's batches past its decode
        # tier; a w2h family layer's, ModelLayer.w2h_modes, on its table's plan.HStream rows): set_weights builds its
        # shared rows only then.
        cfg, end = self.cfg, plan.decode_end(self._model, self.cfg.comm_mode)
        rows = getattr(self._model, cfg.comm_mode).rows
        h = self._w2h_only or self._w2h_exec is not None and any(isinstance(r, plan.HStream) for _, r in rows)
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
        # Collective (a w2h layer, ModelLayer.w2h, or one of the w2h family, w2h_modes): the H-split Downs' w2 of this
        # rank, its rows rank x H / world .. over the whole I (every rank's slice in rank order): each rank sends every
        # other its rows' slice; in the 16-byte layout, K in weights.w2h_k_order (the full 128-K groups, then the 64-K
        # tails; reordered before the conversion, so a 128-K block of the layout is 128 K of that order), read by the
        # prefill H-split's down_lm, the stream tier's Down H and the decode kernel alike. Exchanged and
        # converted a chunk of experts at a time (convert_experts: each chunk's all-to-alls, the same chunks on every
        # rank). Also the shared expert's w2 rows rank x H / world .. of every rank (_sw2h: the decode kernels'; an ar
        # layer's _sw2s: its stream tier's), in
        # place of its TP-layout ones (a layer reading no TP-layout w2: a w2h layer, the w2h family's Pro ag_rs and MTP
        # layers -- whose TP-layout shared w2 goes with or without _sw2h) or besides them.
        (w2, s2), self._hsplit_rows = self._hsplit_rows, None
        cfg, group = self.cfg, self._comm.group
        world, H, E, k2 = cfg.world_size, cfg.model_dim, cfg.experts, cfg.inter_dim // 2
        hn = H // world
        with torch.no_grad():
            self._w2h_g = None
            holds = self._holds()
            ar = holds["_sw2s"] and cfg.comm_mode == "ar"  # the ar stream H-split's shared rows: from these rows too
            if holds["_sw2h"] or ar:
                w, rows = self._weights, []
                for t in (w.shared_w2.view(torch.uint8), w.shared_w2_scale):
                    send = t.reshape(H, -1).contiguous()
                    recv = torch.empty_like(send)
                    dist.all_to_all_single(recv, send, group=group)
                    rows.append(recv.view(world, hn, -1))
                    del send
                if holds["_sw2h"]:
                    self._sw2h = (rows[0].view(torch.float8_e4m3fnuz), rows[1].view(world, hn))
                if ar:
                    # the ar stream H-split's Down H: the same rows unshuffled, in the stream Down's shared layout (an
                    # ag_rs layer's: _gather_shared)
                    kp, ip = rows[0].shape[2], w.inter_padded
                    plain = unshuffle_experts(rows[0], 0, world, hn, kp)[:, :, :ip].view(torch.float8_e4m3fnuz)
                    self._sw2s = (
                        torch.cat([shared_stream_w2(plain[p].contiguous(), False) for p in range(world)]),
                        rows[1].reshape(-1).float().contiguous(),
                    )
                    del plain
                del w, rows
            if not self._tp_w2():
                drop = dict.fromkeys(("shared_w2", "shared_w2_scale", "shared_w2_s"))
                self._weights = dataclasses.replace(self._weights, **drop)
            order = torch.tensor(w2h_k_order(world, cfg.inter_dim), device=self.device)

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
            self._w2h_g = convert_experts(load, E, hn, world * k2, _to_w16_layout, self.device, pool=pool)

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
                    torch.cat([shared_stream_w2(q[rows].contiguous(), False) for q in parts[2]]),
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
        ar inside CUDA graph capture: batches past their table's ``graph_hi`` (DeepSeek-V4.1: M 10-16) take the
        stream tier, not the decode tier eager calls take; their outputs agree within the acceptance, not bitwise.

        Raises, before any collective: ValueError for a ``tail``, an x that is no contiguous BF16 [M, H], routing of
        another shape, inputs or ``out`` on another device, more rows per rank than ``max_local_tokens``, an ``out``
        that is no contiguous BF16 of the output's shape and a batch past 32-bit byte offsets; TypeError for ids other
        than int32 / int64 or weights that are not floating; RuntimeError inside CUDA graph capture for a batch that
        would build workspace buffers (the H-splits' first batch: run the batch size eagerly first).
        """
        cfg, dev, H = self.cfg, self.device, self.cfg.model_dim
        m = self._check_args(x_local, topk_weights, topk_ids, out, tail)
        if m == 0:
            self.last_path = ()
            return torch.empty_like(x_local) if out is None else out
        self._path = []
        ids = topk_ids.to(torch.int32).contiguous()
        tw = topk_weights.to(torch.float32).contiguous()
        M = m if cfg.comm_mode == "ar" else cfg.world_size * m
        # The batch's plan (plan.py): its tier's steps.
        c = plan.Cursor(self._plan(M))
        tier = c.plan.tier
        if cfg.comm_mode == "ar":
            part = torch.empty_like(x_local) if out is None else out
            # The kernels store the output in 4-byte words: an output off a 4-byte boundary takes one more copy.
            dst = part if part.data_ptr() % 4 == 0 else torch.empty_like(part)
            if tier == "decode":
                self._decode(c, M, x_local, tw, ids, dst)
            elif tier == "stream":
                self._stream(c, x_local, tw, ids, dst)
            elif tier == "stream_ar":
                self._stream_ar(c, x_local, tw, ids, dst)
            elif tier.endswith("_w2h"):  # the w2h family (ModelLayer.w2h_modes)
                self._w2h_exec.run(c, x_local, tw, ids, dst)
            else:
                self._prefill(c, x_local, tw, ids, dst)
            assert c.done(), c.plan
            if dst is not part:
                part.copy_(dst)
                self._path.append("output_copy")
            self._seen.add(m)
            self.last_path = tuple(self._path)
            return part
        home = torch.empty_like(x_local) if out is None else out
        if tier.endswith("_w2h"):  # the w2h family (ModelLayer.w2h_modes)
            self._w2h_exec.run(c, x_local, tw, ids, home)
            assert c.done(), c.plan
            self._seen.add(M)
            self.last_path = tuple(self._path)
            return home
        if tier == "decode":
            part = self._decode(c, M, x_local, tw, ids, home=home)
            assert c.done(), c.plan
            self._seen.add(M)
            self.last_path = tuple(self._path)
            # The decode Down stores this rank's tokens' sums into their rows of part.
            mine = part[cfg.rank * m : (cfg.rank + 1) * m]
            return mine if out is None else out.copy_(mine)
        # The prefill tier's whole shared expert of this rank's rows (local) on the side stream, from the entry on.
        local = _SharedLocal(self, c, x_local, ids, tw) if c.plan.row.shared == "local" else None
        x, xs, ids, tw, pending = self._quant_gather(c, M, x_local, ids, tw, local)
        part = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
        if tier == "stream":
            self._stream(c, x, tw, ids, part, home, xs)
        elif tier == "stream_h":
            self._stream_h(c, x, tw, ids, part, home, xs, pending)
        elif tier == "prefill":
            self._prefill(c, x, tw, ids, part, home, xs, local)
        else:
            self._prefill_hsplit(c, x, tw, ids, part, home, xs, local)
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
        # The stream Gate/Up's QOUT words of `blocks` sorted blocks (stream.QSYNC_WORDS each, carried from call to
        # call): zero when allocated, grown by doubling; the old ones are kept (a captured graph keeps the address).
        # attr "_qsyncs_g": the stream H-split's group pairs' words (QLAND), apart from the row ones.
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

    def _decode(self, c, M, x, tw, ids, out=None, home=None):
        # The decode tier's steps of c (plan.Decode) -> out [M, H] (ag_rs, home given: allocated here, each token's
        # sum in its home rank's rows). x, tw, ids: this rank's rows where the Gate/Up takes the entry (ag_rs), else
        # the batch's (ag_rs: gathered by the plan's quant_ag first).
        cfg, w, ws = self.cfg, self._weights, self._ws
        xs = None
        if c.next == "quant_ag":
            x, xs, ids, tw, _ = self._quant_gather(c, M, x, ids, tw)
        if out is None:
            out = torch.empty((M, cfg.model_dim), dtype=torch.bfloat16, device=self.device)
        m, H = x.shape
        cols, I, dev = ids.shape[1], w.inter_padded, self.device.index
        dest = "ar" if home is None else "dp"
        w1, w2 = (w.w1, w.w1_delta, w.w1_scale), (w.w2, w.w2_delta, w.w2_scale)
        gu_aux, down_aux = self._model.decode_w_aux
        if c.next == "decode_fused_h":
            # ag_rs (home): the entry fused in (x, ids, tw are this rank's rows); each token's sum on its home rank
            st, dp = c.take("decode_fused_h"), {} if home is None else {"DEST": "dp", "AG": cfg.world_size}
            kw = dict(st.kw)
            launch = _kernel(
                decode.compile_decode_fused_h,
                dev,
                H=H,
                I=I,
                KP=self._sw2h[0].shape[2],
                TOPK=cols,
                E=w.experts,
                WORLD=cfg.world_size,
                SWIGLU_LIMIT=self._limit,
                ACT=self._model.act,
                GUW=kw["GUW"],
                GU_W_AUX=gu_aux,
                DOWN_W_AUX=down_aux,
                **dp,
                **({"PRE": True} if kw["PRE"] else {}),
            )
            sw1, err, dh = (w.shared_w1, w.shared_w1_scale), (self._err, cfg.rank, self._limit_of(M)), self._dh
            state = (dh.land, dh.ltab, dh.xtab, *err, dh.gpar, dh.dpar)
            if home is not None:
                state += (ws.dhetab, ws.dhecnt, ws.dhpcnt, m)
            self._launch(st.label, launch, x, ids, tw, *w1, *sw1, *self._w2h_g, *self._sw2h, out, M, *state)
            self._path.append(c.take("mark").label)
            return out
        st = c.take("gateup_decode")
        kw = dict(st.kw)  # PREQUANT (quant_ag's rows), AG (the entry fused in)
        assert kw["PREQUANT"] == (xs is not None), kw
        entry = "AG" in kw
        tail = (out, M, ws.dtab, ws.parity, self._err, cfg.rank, self._limit_of(M))
        mid = torch.empty((M, cols, I), dtype=torch.float32, device=self.device)
        # The shared expert (the last column) runs as one more route in both kernels.
        sw1, kp = (w.shared_w1, w.shared_w1_scale), w.shared_w2.shape[1]
        sw2 = (w.shared_w2, w.shared_w2_scale)
        gateup = {"E": w.experts, "PREQUANT": kw["PREQUANT"]}
        if gu_aux:
            gateup["W_AUX"] = gu_aux
        if w.w1_w16:
            gateup["W16"] = True
        if entry:
            gateup["AG"] = kw["AG"]
        launch = _kernel(
            decode.compile_a8w4_gateup_decode_mixed,
            dev,
            N=2 * I,
            K=H,
            TOPK=cols,
            SWIGLU_LIMIT=self._limit,
            ACT=self._model.act,
            **gateup,
        )
        if entry:
            ido = torch.empty((M, cols), dtype=torch.int32, device=self.device)
            two = torch.empty((M, cols), dtype=torch.float32, device=self.device)
            sync = (ws.qtab, ws.parity, self._err, m, cfg.rank, self._limit_of(M))
            args = (x, ids, *w1, mid, *sw1, M, tw, ido, two, *sync)
            self._launch(st.label, launch, *args)
            ids, tw = ido, two
        else:
            x_scale = () if xs is None else (xs,)  # PREQUANT only
            self._launch(st.label, launch, x, ids, *w1, mid, *sw1, M, *x_scale)
        st = c.take("down_decode")  # EPOCH: the entry's call count
        aux = {"W_AUX": down_aux} if down_aux else {}
        if w.w2_w16:
            aux["W16"] = True
        size = {"N": H, "K": I, "TOPK": cols, "WORLD": cfg.world_size, "DEST": dest, **dict(st.kw)}
        launch = decode.compile_down_decode_mixed_tp(
            KP=kp, E=w.experts, **size, **aux
        )
        self._launch(st.label, launch, mid, ids, tw, *w2, *sw2, *tail)
        self._path.append(c.take("mark").label)
        return out

    def _prep(self, c, x, tw, ids, out, xs, loc_ids=None, entry=None, counts=None):
        # c's prep step: sort the routes into blocks of BM rows and quantize x (xs given: x is FP8 already); the shared
        # expert's column is never sorted (loc_ids given: nor written, _SharedLocal; FUSED: the first ceil(M / BM)
        # blocks, of expert E; DET / CSTART: the deterministic sort, compact block starts). entry: _quant_gather's
        # deferred quant_ag, in this launch (stream.compile_stream_prep ENTRY); counts: the plan's prep_count step
        # before it, the deterministic sort in two launches. -> (BM, FUSED, sort, loc_ids, xq, xs)
        st = c.take("prep")
        kw = dict(st.kw)
        block_m, fused, det, cstart = kw["BM"], kw["FUSED"], kw["DET"], kw["CSTART"]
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
            **({"CSTART": True} if cstart else {}),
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
        cs = ()
        if cstart:
            # the sorted blocks' compact starts (CSTART), kept for the H-split's Gate/Up, SDMA and Down
            self._cs = torch.empty((blocks + 1,), dtype=i32, device=dev)
            cs = (self._cs,)
        if entry is not None:
            (world, head), more = entry
            assert fused and not quant and det == cstart, "the entry's sort: the DP stream tier's (H-split: DET + CSTART)"
            assert n_sort + -(-(-(-M // block_m) * block_m) // 256) < cross_rank.AG_SORT_GEN, (n_sort, M)
            prep = _kernel(stream.compile_stream_prep, dev.index, **kw, ENTRY=(world, head))
            self._launch(name, prep, *args, *more, *cs)
            return block_m, fused, sort, loc_ids, xq, xs
        args = (*args, *cs)
        prep = _kernel(stream.compile_stream_prep, dev.index, **kw)
        self._launch(name, prep, *args)
        return block_m, fused, sort, loc_ids, xq, xs

    def _stream(self, c, x, tw, ids, out, home=None, xs=None):
        # The TP stream tier's steps of c (plan.Stream lamport / flag / tp: the TP-layout w2) of x (xs given: FP8 rows,
        # the ag_rs entry's) into out (ag_rs: this rank's tokens' sums into home).
        cfg, w, ws = self.cfg, self._weights, self._ws
        M, H = x.shape
        topk, E, I, dev = cfg.topk, w.experts, w.inter_padded, self.device
        # Fused shared expert (FUSED): the last column of mid, blocks of expert E in both kernels; else _SharedFold.
        block_m, fused, sort, loc_ids, xq, xs = self._prep(c, x, tw, ids, out, xs)
        cols = topk + int(fused)
        task_num = sort[2].numel()
        rows = task_num * block_m
        fold = None if fused else _SharedFold(self, tw, ids, _side_stream(dev), c)
        routes = torch.empty(
            (rows + (M if fold else 0), H), dtype=torch.bfloat16, device=dev
        )
        if fold:
            fold.start(xq, xs, routes[rows:], loc_ids, rows)
        sw2 = (w.shared_w2_s, w.shared_w2_scale) if fused else ()
        limit = self._limit_of(M)
        mid = torch.empty((M, cols, I), dtype=torch.float32, device=dev)
        aux, _ = self._stream_gateup(c, block_m, fused, xq, xs, mid, sort, M, limit)
        if fold:
            fold.fork()
        mq, ms = self._quantize(mid, M * cols, I, "f32", c.take("row_quant").label)
        down = (mq, w.w2, w.w2_delta, routes, *sort, w.w2_scale)
        if c.next == "fold_join":
            fold.join()  # the streamed Down_tp reads its rows
        st = c.take("down_tp" if c.next == "down_tp" else "down_stream")
        spec = dict(st.kw)["TP"] if st.role == "down_tp" else None  # the streamed Down_tp's DownTP
        kernel = _stream_down_kernel(
            H,
            I,
            cols,
            block_m,
            E,
            dev.index,
            spec,
            self._model.xcds,
            w.w2_w16,
            fused,
            aux,
        )
        if spec is not None:
            # The streamed Down_tp: the Down with the cross-rank sum of each column block, then the gather (ag_rs:
            # the wait for this rank's tokens' sums in home).
            dst = out if home is None else home
            sync = (ws.ctr, ws.tab2, ws.epoch2, self._err, cfg.rank, ws.tpq, limit)
            self._launch(
                st.label, kernel, *down, ms, M, loc_ids, dst, *sync, *sw2, task_num
            )
            self._gather(M, spec, dst, limit, c.take("gather").label)
            return True
        self._launch(st.label, kernel, *down, ms, M, *sw2, task_num)
        if fold:
            fold.join()
        dest = "ar" if home is None else "dp"
        target = out if home is None else home
        if c.next == "reduce_flag":
            # ag_rs: reduce_flag, each token's partials and routes summed by its home rank.
            world = cfg.world_size
            launch = cross_rank.compile_reduce_flag(WORLD=world, H=H, TOPK=loc_ids.shape[1])
            sync = (ws.tab, ws.epoch, self._err, M, cfg.rank, ws.slots, limit, M // world * world)
            self._launch(c.take("reduce_flag").label, launch, loc_ids, routes, target, *sync)
            return True
        if M <= ws.mid_m:
            # moesum_lamport: the route sum and the cross-rank sum in one kernel.
            launch = cross_rank.compile_moesum_lamport(
                WORLD=cfg.world_size,
                H=H,
                TOPK=loc_ids.shape[1],
                UNITS=ws.munits,
                DEST=dest,
            )
            nwg = -(-M * (H // 512) // 4)
            sync = (ws.mtab, ws.mparity, self._err, M, cfg.rank, limit, nwg)
            name = c.take("moesum").label
            self._launch(name, launch, loc_ids, routes, target, *sync)
            return True
        raise AssertionError("routes written by sorted row need a fused sum")

    def _stream_gateup(self, c, block_m, fused, xq, xs, mid, sort, M, limit, quant=(), qland=None):
        # The stream Gate/Up (c's gateup_stream step: aux, rxcd and ag_from, ag_rs: the rows' all-gather fused in but
        # for their first head chunks) of xq's sorted rows into mid; quant, qland: the stream H-split's QLAND. -> (aux,
        # rxcd)
        cfg, w, ws, model = self.cfg, self._weights, self._ws, self._model
        H, E, I, dev = cfg.model_dim, w.experts, w.inter_padded, self.device
        st = c.take("gateup_stream")
        kw = dict(st.kw)
        aux, rxcd, head = kw["aux"], kw["rxcd"], kw["ag_from"]
        cols, eu_waves = cfg.topk + int(fused), dict(model.stream_gateup_waves).get(block_m, 0) if fused else 0
        gateup = _stream_gateup_kernel(
            2 * I, H, cols, block_m, E, self._limit, model.act, dev.index, w16=w.w1_w16, shared=fused, aux=aux,
            xcds=model.xcds if fused else 0, ag=cfg.world_size if head is not None else 0, ag_from=head or 0,
            eu_waves=eu_waves, rxcd=rxcd, qout=qland is not None, qland=qland,
        )
        sw1 = (w.shared_w1_s, w.shared_w1_scale) if fused else ()
        args = (xq, w.w1, w.w1_delta, mid, sort[0], sort[2], sort[3], w.w1_scale, xs)
        entry = ()
        if head is not None:
            # the fused entry: only the Gate/Up reads x (the fused shared expert)
            entry = (ws.qtab, ws.qepoch, self._err, M // cfg.world_size, cfg.rank, limit)
        self._launch(st.label, gateup, *args, M, *sw1, *entry, *quant, sort[2].numel())
        return aux, rxcd

    def _stream_h(self, c, x, tw, ids, out, home, xs, entry):
        # A w2h ag_rs layer's stream tier (plan.Stream's h; kernels.md 3.5 E2): the deterministic sort with compact
        # block starts (entry: _quant_gather's quant_ag in its launch), the Gate/Up quantizing the mid per 1 x 128
        # group of the I slice into this rank's landing slot (QLAND) the SDMA sends on, then _stream_hsplit.
        I, M = self._weights.inter_padded, x.shape[0]
        block_m, fused, sort, loc_ids, xq, xs = self._prep(c, x, tw, ids, out, xs, entry=entry)
        limit = self._limit_of(M)
        land = self._stream_hsplit_send(c, M, block_m, sort, limit)
        qsync = self._q_sync(sort[2].numel() * (I // 128), "_qsyncs_g")
        quant = (self._ws.gcnt, qsync, self._err, limit, self._cs)
        qland = (stream.land_row_bytes(I), STREAM_HSPLIT_CHB[block_m])
        aux, rxcd = self._stream_gateup(c, block_m, fused, xq, xs, land, sort, M, limit, quant, qland)
        self._stream_hsplit(c, M, block_m, sort, loc_ids, home, limit, aux, rxcd)

    def _stream_hsplit_send(self, c, M, block_m, sort, limit):
        # The stream tier's H-split (kernels.md 3.5 E2), before its Gate/Up: ag_send (BM, CS) has an SDMA queue to
        # each other rank POLL each chunk's count (the Gate/Up's workgroups of its blocks), COPY its compact rows of
        # this rank's landing slot to theirs, FENCE their chunk flag. -> this rank's slot (the Gate/Up's out). Its
        # queues, flags, counters and landing on its first batch (not the prefill H-split's landing).
        cfg, ws, dev, I = self.cfg, self._ws, self.device, self._weights.inter_padded
        ws.add_xag()
        ws.add_gcnt(midag.CH_MAX + self._midag_rows() // midag.ROWS)
        rowb, cap = stream.land_row_bytes(I), self._stream_hsplit_rows()
        ws.add_hland(cap * rowb)
        chunks = -(-sort[2].numel() // STREAM_HSPLIT_CHB[block_m])
        assert M * self._width() <= cap and chunks <= midag.CH_MAX, (cap, chunks)
        send = _kernel(
            midag.compile_ag_send, dev.index, WORLD=cfg.world_size, ROWB=rowb, CHB=STREAM_HSPLIT_CHB[block_m],
            NB=I // 16 // 4, BM=block_m, CS=True,
        )
        args = (ws.gsdma.desc, sort[3], ws.gcnt, ws.htab, ws.gepoch, self._err, cfg.rank, cap, limit, self._cs)
        self._launch(c.take("hsplit_send").label, send, *args)  # the kernel's symbol
        return ws.hland.view(-1)[cfg.rank * cap * rowb :]

    def _stream_hsplit_rows(self):
        # The stream H-split landing's rows a slot: every route row (and the fused shared one) of the stream tier's
        # largest batch (its table's last stream row) of up to max_local_tokens a rank.
        cfg = self.cfg
        return min(cfg.max_local_tokens * cfg.world_size, self._stream_end) * self._width()

    def _stream_hsplit(self, c, M, block_m, sort, loc, home, limit, aux, rxcd):
        # After the H-split's Gate/Up: the Down of this rank's H / world columns over the whole K (every rank's
        # quarter of the mid from the landing, each block once its chunks landed; the routed rows' w2h, the shared
        # ones' _sw2s), the other ranks' tokens' route sums (X), pushed by SDMA to their home ranks, then Y: this
        # rank's tokens' sums + the pushed ones (the fused shared expert is a route of both).
        cfg, w, ws, dev, model = self.cfg, self._weights, self._ws, self.device, self._model
        world, rank, H, I = cfg.world_size, cfg.rank, cfg.model_dim, w.inter_padded
        hn, m, cols = H // world, M // world, loc.shape[1]
        task_num = sort[2].numel()
        rowb = stream.land_row_bytes(I)
        st = c.take("down_stream_h")
        waves, r, la = dict(st.kw)["down_h"]
        down = _kernel(
            stream.compile_a8w4_down_stream_h,
            dev.index,
            N=hn,
            K=I,
            WORLD=world,
            TOPK=cols,
            BLOCK_M=block_m,
            E=w.experts,
            R=r,
            W=waves,
            LA=la,
            CHB=STREAM_HSPLIT_CHB[block_m],
            CH_MAX=midag.CH_MAX,
            W_AUX=STREAM_DOWN_W_AUX_H5120,
            XCDS=model.xcds,
            SHARED=True,
            SHARED_AUX=aux,
            RXCD=rxcd,
            ROWB=rowb,
        )
        routes = torch.empty((task_num * block_m, hn), dtype=torch.bfloat16, device=dev)
        w2h = self._w2h_g
        args = (ws.hland, w2h[0], w2h[1], routes, *sort, w2h[2], M, ws.gflags, ws.gepoch, self._err, rank,
                self._stream_hsplit_rows() * rowb, limit, self._cs, *self._sw2s, task_num)
        self._launch(st.label, down, *args)
        ws.add_push(cfg.max_local_tokens * hn * 2)
        need = cfg.max_local_tokens * world * hn
        if getattr(self, "_hs_stage", None) is None or self._hs_stage.numel() < need:
            self._hs_stage = torch.empty((need,), dtype=torch.bfloat16, device=dev)
        stage = self._hs_stage[: M * hn].view(M, hn)
        wgs = 4 * _cu_count(dev)
        rs = _kernel(hsplit.compile_route_sum, dev.index, N=hn, TOPK=cols, COLS=cols, WGS=wgs, WORLD=world, TW=False)
        self._launch(c.take("route_sum").label, rs, routes, loc, routes, stage, M, rank)
        push = _kernel(
            midag.compile_push, dev.index, WORLD=world, BYTES=m * hn * 2, STRIDE=ws.gpush.shape[1], OFF=0, GROUP=0
        )
        self._launch(c.take("push").label, push, ws.gsdma.desc, stage, ws.gptab, ws.gepoch, rank)
        y = _kernel(
            hsplit.compile_y, dev.index, WORLD=world, NP=hn, STRIDE=ws.gpush.shape[1],
            GROUPS=((0, hn, 0, midag.push_flag(world, 0)),), TOPK=cols, COLS=cols, TW=False, SH=False, WGS=wgs,
        )
        args = (ws.gpush, home, home, ws.gflags, ws.gepoch, self._err, routes, loc, routes, M, rank, limit)
        self._launch(c.take("y").label, y, *args)

    def _stream_ar(self, c, x, tw, ids, out):
        # A w2h ar layer's stream tier (plan.Stream's h_ar; kernels.md 3.5 E3): c's chunks of the batch's rows (past
        # its table's last row, equal chunks of at most that many), each one H-split.
        limit = self._limit_of(x.shape[0])
        while c.next == "chunk":
            part = slice(*dict(c.take("chunk").kw)["rows"])
            self._stream_ar_batch(c, x[part], tw[part], ids[part], out[part], limit)

    def _stream_ar_batch(self, c, x, tw, ids, out, limit):
        # Every rank sorts all M rows; its Gate/Up quantizes its I slice's mid per row (row_quant_fp8's bits) into
        # every rank's landing (QPUSH, by route); the Down H takes the whole K of its H / world columns (w2h, the
        # shared rows _sw2s) as the rows land; the exit sums each token's routes and concatenates the ranks' columns.
        cfg, w, ws, model, dev = self.cfg, self._weights, self._ws, self._model, self.device
        M, H = x.shape
        world, rank, I, E = cfg.world_size, cfg.rank, w.inter_padded, w.experts
        hn, cols = H // world, self._width()
        block_m, _, sort, loc, xq, xs = self._prep(c, x, tw, ids, out, None)
        task_num = sort[2].numel()
        st = c.take("gateup_stream")
        kw = dict(st.kw)
        aux, rxcd = kw["aux"], kw["rxcd"]
        rowb, slot = stream.ar_land_row_bytes(I), ws.arland.shape[2]
        gateup = _stream_gateup_kernel(
            2 * I,
            H,
            cols,
            block_m,
            E,
            self._limit,
            model.act,
            dev.index,
            w16=w.w1_w16,
            shared=True,
            aux=aux,
            xcds=model.xcds,
            eu_waves=dict(model.stream_gateup_waves).get(block_m, 0),
            rxcd=rxcd,
            qout=True,
            qpush=(rowb, world),
        )
        qsync = self._q_sync(task_num)
        args = (xq, w.w1, w.w1_delta, ws.arland[0, rank], sort[0], sort[2], sort[3], w.w1_scale, xs, M)
        quant = (qsync, qsync, self._err, limit, ws.arptab, ws.arlpar, world * slot)
        self._launch(st.label, gateup, *args, w.shared_w1_s, w.shared_w1_scale, *quant, task_num)
        st = c.take("down_stream_h")
        waves, r, la = dict(st.kw)["down_h"]
        down = _kernel(
            stream.compile_a8w4_down_stream_h,
            dev.index,
            N=hn,
            K=I,
            WORLD=world,
            TOPK=cols,
            BLOCK_M=block_m,
            E=E,
            R=r,
            W=waves,
            LA=la,
            CHB=1,
            CH_MAX=1,
            W_AUX=STREAM_DOWN_W_AUX_H5120,
            XCDS=model.xcds,
            SHARED=True,
            SHARED_AUX=aux,
            RXCD=rxcd,
            AR=True,
        )
        routes = torch.empty((task_num * block_m, hn), dtype=torch.bfloat16, device=dev)
        w2h, par = self._w2h_g, ws.arlpar
        args = (ws.arland, w2h[0], w2h[1], routes, *sort, w2h[2], M, par, par, self._err, rank, slot, limit, sort[2])
        self._launch(st.label, down, *args, *self._sw2s, task_num)
        exit_ = _kernel(
            hsplit.compile_cat_lamport, dev.index, WORLD=world, NP=hn, COLS=cols, UNITS=ws.arupar.numel(), ROWB=rowb
        )
        sync = (ws.arxtab, ws.arupar, self._err, M, rank, limit, ws.arland, par, slot)
        self._launch(c.take("cat").label, exit_, loc, routes, out, *sync)

    def _prefill(self, c, x, tw, ids, out, home=None, xs=None, local=None):
        # The TP prefill tier's steps of c (plan.Prefill tp) of x (xs given: FP8 rows, the ag_rs entry's) into out
        # (ag_rs: this rank's tokens' sums into home): the sort, Gate/Up, row quant, Down_tp and its gather; the shared
        # expert local (ag_rs, _SharedLocal: launched before the sort) or folded (its chain after the sort; SHARED_C:
        # its Down as more compute tasks of Down_tp, kernels.md 3.6).
        cfg, w, ws, model = self.cfg, self._weights, self._ws, self._model
        M, H = x.shape
        topk, E, I, dev = cfg.topk, w.experts, w.inter_padded, self.device
        limit = self._limit_of(M)
        loc_ids = local.launch(M, 64) if local else None
        _, _, sort, loc_ids, xq, xs = self._prep(c, x, tw, ids, out, xs, loc_ids)
        grid = sort[2].numel()
        rows = grid * 64
        down = dict(c.peek("down_prefill").kw)  # XCD_CHUNK, TP, SHARED_C (C_s: its rows laid out by XCD_CHUNK)
        sc = down["SHARED_C"]
        if local:
            routes = local.routes
        else:
            fold, base, extra = _SharedFold(self, tw, ids, None, c), rows, M
            if sc:
                # Shared rows from the padded routed blocks' end, whole blocks (Down_tp's C_s output rows).
                per = model.xcds * max(down["XCD_CHUNK"], 1)
                base, extra = -(-grid // per) * per * 64, -(-M // 64) * 64
                fp8, f32 = torch.float8_e4m3fnuz, torch.float32
                a2 = torch.empty((M * (topk + 1), I), dtype=fp8, device=dev)
                s2 = torch.empty((M * (topk + 1),), dtype=f32, device=dev)
                fold.c_out = (a2[M * topk :], s2[M * topk :])
            routes = torch.empty((base + extra, H), dtype=torch.bfloat16, device=dev)
            fold.start(xq, xs, routes[base:], loc_ids, base)
        mid = torch.empty((M * topk, I), dtype=torch.bfloat16, device=dev)
        xcds = {} if model.xcds == common.XCDS else {"XCDS": model.xcds}
        w1_16 = {"W16": True} if w.w1_w16 else {}
        st = c.take("gateup_prefill")  # XCD_CHUNK, PERSIST
        gateup = _kernel(
            compile_a8w4_gemm1, dev.index, N=2 * I, K=H, TOPK=topk, E=E, SWIGLU_LIMIT=self._limit, ACT=model.act,
            **dict(st.kw), **xcds, **w1_16,
        )
        self._launch(st.label, gateup, xq, w.w1, w.w1_delta, mid, *sort, w.w1_scale, xs, M, grid)
        quant = (a2[: M * topk], s2[: M * topk]) if sc else None
        mq, ms = self._quantize(mid, M * topk, I, "bf16", c.take("row_quant").label, quant)
        if local:
            local.join()
        w16 = {"W16": True} if w.w2_w16 else {}
        if sc:
            w16["SHARED_C"] = True
            mq, ms = a2, s2
        spec = down["TP"]
        launch = _kernel(
            compile_a8w4_gemm2, dev.index, N=H, K=I, TOPK=topk, E=E, XCD_CHUNK=down["XCD_CHUNK"], TP=spec,
            **xcds, **w16,
        )
        dst = out if home is None else home
        args = (mq, w.w2, w.w2_delta, routes, *sort, w.w2_scale, ms, loc_ids, M)
        sync = (dst, ws.ctr, ws.tab2, ws.epoch2, self._err, cfg.rank, ws.tpq, limit)
        self._launch(c.take("down_prefill").label, launch, *args, *sync, grid)
        self._gather(M, spec, dst, limit, c.take("gather").label)

    def _prefill_hsplit(self, c, x, tw, ids, out, home, xs, local):
        # M5 (plan.Prefill h; kernels.md 3.5 E), x all-gathered by SDMA before it (_quant_gather, by expert order):
        # ag_send (an SDMA queue to each other rank POLLs the chunk counts, COPYs this rank's rows of its landing slot
        # to theirs, FENCEs their flags), gateup_lm quantizing this rank's I slice of the mid into the slot (items of
        # two sorted blocks of an expert x one 128-column group in sorted order, each once its expert's x rows landed;
        # FP8 and 1 x 128 group scales), counting the chunks; per column group down_lm (every landed row, the whole K,
        # this rank's H / world columns: routes' first rows as [rows, H / world]), the route sums of the other ranks'
        # tokens (route_sum), pushed by SDMA to their home ranks (compile_push); then the home's output in one launch
        # (Y): this rank's sums of its tokens, then every other rank's columns as they land, each + the shared expert's
        # rows (L36: its Down GEMM issued once lm_tiles completed, the wait for the chain before Y).
        cfg, w, ws, dev, model = self.cfg, self._weights, self._ws, self.device, self._model
        world, rank, topk, E, I, H = cfg.world_size, cfg.rank, cfg.topk, w.experts, w.inter_padded, cfg.model_dim
        M = x.shape[0]
        hn, m, limit = H // world, M // world, self._limit_of(M)
        loc = local.launch(M, 64)
        _, _, sort, loc, xq, xs = self._prep(c, x, tw, ids, out, xs, loc, counts=c.take("prep_count"))
        routes, grid = local.routes, sort[2].numel()
        rows = grid * 64
        self._midag_ws()
        rowb = gateup_lm.land_row_bytes(I)
        assert ws.growb >= rowb and ws.grows % 64 == 0, (ws.growb, rowb, ws.grows)
        assert midag.chunks_max(ws.grows, HSPLIT_CHB) <= midag.CH_MAX, ws.grows
        send = _kernel(
            midag.compile_ag_send, dev.index, WORLD=world, ROWB=rowb, CHB=HSPLIT_CHB, NB=-(-I // 128), IDLE=False
        )
        args = (ws.gsdma.desc, sort[3], ws.gcnt, ws.gtab, ws.gepoch, self._err)
        self._launch(c.take("hsplit_send").label, send, *args, rank, ws.grows, limit)
        land = ws.gland.view(-1)[rank * ws.grows * rowb :]
        cus = _cu_count(dev)
        gateup = _kernel(
            gateup_lm.compile_a8w4_gateup_lm,
            dev.index,
            N=2 * I,
            K=H,
            TOPK=topk,
            E=E,
            SWIGLU_LIMIT=self._limit,
            ACT=model.act,
            CHB=HSPLIT_CHB,
            XCD_CH=HSPLIT_GU_XCD_CH,
            XCDS=model.xcds,
            CUS=cus,
            WORLD=world,
        )
        # the XCD queues' ticket counters: zero once here, the kernel leaves them zero
        if getattr(self, "_gu_tick", None) is None:
            self._gu_tick = torch.zeros((gateup_lm.TICK_WORDS,), dtype=torch.int32, device=dev)
        gu = (xq, w.w1, w.w1_delta, land, ws.gcnt, sort[0], sort[2], sort[3], w.w1_scale, xs, self._gu_tick, ws.xrow,
              ws.xneed, ws.gflags, ws.gepoch, self._err, M, rank, limit)
        self._launch(c.take("gateup_lm").label, gateup, *gu)
        tiles = torch.empty((grid,), dtype=torch.int32, device=dev)
        n_tiles = torch.empty((1,), dtype=torch.int32, device=dev)
        st = c.take("lm_tiles")
        P = dict(st.kw)["P"]  # down_lm's row tiles of 64 x P rows
        lmt = _kernel(hsplit.compile_lm_tiles, dev.index, E=E, P=P)
        self._launch(st.label, lmt, sort[2], sort[3], tiles, n_tiles)
        local.down()
        cout = routes[:rows].view(-1)[: rows * hn].view(rows, hn)
        w2h = self._w2h_g
        sync = (ws.gflags, ws.gepoch, self._err)
        ws.add_push(cfg.max_local_tokens * hn * 2)
        # Column groups (c's down_lm steps, column blocks of down_lm.BN): a group's C, the other ranks' route sums
        # (stage [M, its columns], written through: block h the sums of rank h's tokens), their push -- under the next
        # group's C; after the last push one Y: this rank's tokens' sums of all its columns + shared, then every
        # group's other ranks' blocks + shared as its push lands (L30: the slowest rank's chain is the exit).
        shared = routes[rows : rows + m]
        # The route sums' stage outlives the call: this rank's pushes may still read it when the call returns (the
        # peers wait for them, this rank does not); the next call writes it only after every peer's next Gate/Up.
        need = cfg.max_local_tokens * world * hn
        if getattr(self, "_hs_stage", None) is None or self._hs_stage.numel() < need:
            self._hs_stage = torch.empty((need,), dtype=torch.bfloat16, device=dev)
        landed, off = [], 0
        while c.next == "down_lm":
            st = c.take("down_lm")
            kw = dict(st.kw)  # CB0, NCB, the row's down_lm options, EXTRA / TRIM
            gi, col0, cols = len(landed), kw["CB0"] * down_lm.BN, kw["NCB"] * down_lm.BN
            lm = _kernel(
                down_lm.compile_a8w4_down_lm,
                dev.index,
                N=hn,
                K=world * I,
                P=P,
                XCDS=model.xcds,
                CUS=cus,
                WORLD=world,
                CHB=HSPLIT_CHB,
                CH_MAX=midag.CH_MAX,
                **kw,
            )
            args = (ws.gland, w2h[0], w2h[1], cout, sort[0], sort[2], w2h[2], tiles, n_tiles, *sync, M, rank, ws.grows)
            self._launch(st.label, lm, *args, limit)
            stage = self._hs_stage[M * col0 : M * (col0 + cols)].view(M, cols)
            rs = _kernel(
                hsplit.compile_route_sum, dev.index, N=cols, TOPK=topk, COLS=loc.shape[1], WGS=4 * cus, WORLD=world,
                PITCH=hn, COL0=col0,
            )
            self._launch(c.take("route_sum").label, rs, cout, loc, tw, stage, M, rank)
            nb = m * cols * 2
            push = _kernel(
                midag.compile_push, dev.index, WORLD=world, BYTES=nb, STRIDE=ws.gpush.shape[1], OFF=off, GROUP=gi
            )
            self._launch(c.take("push").label, push, ws.gsdma.desc, stage, ws.gptab, ws.gepoch, rank)
            landed.append((gi, off, col0, cols))
            off += nb
        y = _kernel(
            hsplit.compile_y, dev.index, WORLD=world, NP=hn, STRIDE=ws.gpush.shape[1],
            GROUPS=tuple((col0, cols, off, midag.push_flag(world, gi)) for gi, off, col0, cols in landed), TOPK=topk,
            COLS=loc.shape[1], WGS=4 * cus
        )
        # The side stream writes routes' shared rows and loc's last column; before Y the current stream reads neither
        # (X: loc's routed slots only), so Y is where it waits for the chain.
        local.join()
        args = (ws.gpush, shared, home, ws.gflags, ws.gepoch, self._err, cout, loc, tw, M, rank, limit)
        self._launch(c.take("y").label, y, *args)
        self._path.append(c.take("mark").label)

    def _gather(self, M, spec, out, limit, name):
        # After a streamed Down_tp: copy the rows the other ranks summed (OWN_HOME: wait for the owners only); name:
        # the plan's label.
        cfg, ws = self.cfg, self._ws
        if spec.OWNER == common.OWN_HOME:
            tiles = cfg.world_size * -(-(M // cfg.world_size) // spec.TT)
        else:
            tiles = -(-M // spec.TT)
        items = spec.NSPLIT * tiles
        per_wg = GATHER_ITEMS if items >= GATHER_FROM else 1
        gather = down_tp.compile_tp_gather(
            WORLD=cfg.world_size,
            H=cfg.model_dim,
            TT=spec.TT,
            NSPLIT=spec.NSPLIT,
            G=per_wg,
            OWNER=spec.OWNER,
            CW=spec.CW,
        )
        sync = (ws.epoch2, ws.ctr, self._err, M, cfg.rank, ws.tpq, limit)
        grid = -(-items // per_wg)
        self._launch(name, gather, out, ws.tab2, *sync, grid)

    def _quant_gather(self, c, M, x_local, ids, tw, local=None):
        # quant_ag, c's entry: every rank's rows quantized as the tiers quantize x, with their routing, on every rank
        # (its step's WGS: written by every rank straight into this rank's inbox on that many WGs; PREQ, with the
        # _SharedLocal: this rank's rows quantized into its slot first (own_quant), for the shared chain too; HEAD: only
        # the rows' first HEAD 1024-byte chunks sent, the stream Gate/Up sends the rest; after x_order / x_send, the
        # prefill H-split's batch: the rows sent by SDMA, HEAD 0). An "entry" step: launched with the stream tier's sort
        # (_prep).
        cfg, ws, dev = self.cfg, self._ws, self.device
        m, width = x_local.shape[0], ids.shape[1]
        st = c.take("entry") if c.next == "entry" else c.peek("quant_ag")
        kw = dict(st.kw)
        wgs, head, preq = kw.get("WGS", 0), kw.get("HEAD"), kw.get("PREQ", False)
        if wgs:
            xq, xs, ido, two = ws.entry_views(M, width)
        else:
            xq = torch.empty(
                (M, cfg.model_dim), dtype=torch.float8_e4m3fnuz, device=dev
            )
            xs = torch.empty((M,), dtype=torch.float32, device=dev)
            ido = torch.empty((M, width), dtype=torch.int32, device=dev)
            two = torch.empty((M, width), dtype=torch.float32, device=dev)
        if preq:
            own = slice(cfg.rank * m, (cfg.rank + 1) * m)
            out = (xq[own], xs[own])
            local.quantized(*self._quantize(x_local, m, cfg.model_dim, "bf16", c.take("own_quant").label, out))
        if preq and c.next == "x_order":
            # this rank's rows to every peer by SDMA in their order of x_order (staged), quant_ag sends their scales and
            # routing (and publishes x_order's tables); the H-split's landing, queues and flags on its first batch only
            self._midag_ws()
            ws.add_xorder(self._weights.experts)
            perm = ws.xperm[:m]
            order = _kernel(midag.compile_x_order, dev.index, WORLD=cfg.world_size, TOPK=cfg.topk, COLS=width,
                            E=self._weights.experts)
            self._launch(c.take("x_order").label, order, ids, perm, ws.xtab, cfg.rank, m)
            rows, src = xq[cfg.rank * m : (cfg.rank + 1) * m].view(torch.int64), ws.xstage[:m]
            torch.index_select(rows, 0, perm, out=src.view(torch.int64))
            send = _kernel(
                midag.compile_x_send, dev.index, WORLD=cfg.world_size, H=cfg.model_dim, CROWS=plan.HSPLIT_XAG_ROWS
            )
            args = (ws.gsdma.desc, src, ws.qtab, ws.gtab, ws.gepoch, self._err, cfg.rank, m, self._limit_of(M))
            self._launch(c.take("x_send").label, send, *args)
        grid = cross_rank.ag_grid(m, *([wgs] if wgs else []))
        sync = (cfg.rank, self._limit_of(M), grid)
        if st.role == "entry":
            # launched as the stream tier's sort's first workgroups (_prep): the DIRECT entry, its routes first
            assert wgs and not preq and grid <= cross_rank.AG_SORT_NWG, (wgs, preq, grid)
            more = (x_local, ids, tw, ws.qtab, ws.qepoch, self._err, m, *sync)
            return xq, xs, ido, two, ((cfg.world_size, head), more)
        launch = cross_rank.compile_quant_ag(
            WORLD=cfg.world_size,
            H=cfg.model_dim,
            WIDTH=width,
            **({"DIRECT": True} if wgs else {}),
            **({"PREQ": True} if preq else {}),
            **({"HEAD": head} if head is not None else {}),
        )
        args = (x_local, ids, tw, xq, xs, ido, two, ws.qtab, ws.qepoch, self._err, m)
        self._launch(c.take("quant_ag").label, launch, *args, *sync)
        return xq, xs, ido, two, None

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
        """The sticky watchdog bits as a device tensor (no sync): nonzero once a fused wait gave up (1 reduce_flag /
        Down_tp, 2 decode, 4 moesum_lamport, 8 the ag_rs entry); the outputs since are invalid.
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
        self._w2h = self._w2h_g = self._sw2s = self._sw2h = None
        if self._ws is not None:
            host.release(self._ws_key)
            self._ws = self._dh = None
        if self._comm is not None:
            host.release(self._comm_key)
            self._comm = None
