# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Tensor-parallel MoE layer for gfx942 with the interface of ``MegaMoeTP`` (``comm_mode="ar"`` and ``"ag_rs"``).

It runs the layers of ``SUPPORTED`` only, those ``TUNE`` is tuned for: Qwen3.8 TP2 / TP4 (``comm_mode="ar"``),
DeepSeek-V4.1 TP4 and its MTP layer (both modes); the constructor rejects any other shape.

Experts are replicated over the TP group and ``inter_dim`` is sharded: every rank runs its slice of the layer with the
A8W4 op (``moe_op._flydsl_moe_a8w4_ptpc_tp``: FP8 per-token activations, MXFP4 routed experts, an optional FP8 shared
expert), whose hooks (``moe_op._TPHooks``, ``_hooks``) fuse the sum of the ranks' partial outputs into its last
kernels: over hipIpc symmetric memory, in f32 in rank order, rounded to BF16 once. Where the sum runs, by batch (the
paths and their kernels: ``kernels/mega_moe_tp_gfx942/README.md``):

* the op's decode tier (up to TUNE's ``decode_max_m`` rows): in the Down decode kernel (``decode_tp``);
* DeepSeek-V4.1's batches past it up to ``ar.mid_max_m`` rows (ag_rs: below ``FUSED_MIN_BYTES``): in the op's route
  sum (``sum_tp``);
* the other batches from ``FUSED_MIN_BYTES[world_size]`` bytes of BF16 output on: in workgroups of the prefill Down
  (``ar.prefill``) or of the streaming Down (``ar.stream``) that sum each column block while the next ones compute
  (``down_tp``), then a gather kernel; else (Qwen3.8 TP4 up to 384 rows) in ``tp_reduce`` after the op's atomic
  streaming Down. Qwen3.8 TP2 batches from ``ar.chunks`` rows run the prefill tier in token chunks, whose partials
  this device's SDMA queue (``sdma``) pushes to the peer while the next chunk computes;
* otherwise (Qwen3.8's other batches): an all-reduce of the BF16 partials after the op (``layer_comm``).

``comm_mode="ar"``: every rank gets the same rows and routing and returns the whole output, bitwise the same on every
rank. ``comm_mode="ag_rs"`` (data-parallel attention in front; the layers with a shared expert): every rank passes its
own M_r tokens (the same M_r on every rank) and gets their output. ``quant_ag_tp`` quantizes every rank's own rows as
the op does and stores them with their routing on every rank (rank r's rows at [r * M_r, (r + 1) * M_r)); the op runs
on all M = world_size * M_r rows without quantizing them again (``_TPHooks.x_scale``), and every batch's sum is fused
as above (the stream path in ``tp_reduce``) with each token's home rank as its owner, which alone stores it (the
reduce-scatter; the kernels' names end in ``_rs``). Without ``quant_ag_tp``'s buffers (``Workspace.add_entry``: a
``max_local_tokens`` past their 32-bit offsets) ``layer_comm`` gathers the BF16 rows and the op quantizes them.

The fused sums' buffers (``layer_workspace.Workspace``) are allocated once per (communicator, ``model_dim``,
``max_local_tokens``) and shared by those instances; the SDMA queue once per device, on the first batch in token
chunks (a batch captured into a CUDA graph before then takes the path without chunks, and so does every batch, with a
warning, without a queue on every rank). Both modes are deterministic, but for the streaming Down that adds its routes
with BF16 atomics (padded I below ``STREAM_ROUTES_MIN_I``: Qwen3.8), as in the single-GPU op.

Weights: the routed experts come in the ``MegaMoeTP`` layout (MXFP4, ``shuffle_weight(16, 16)`` + ``e8m0_shuffle``)
and are unshuffled and converted once (constructor / ``set_weights``) by ``moe_op.prepare_moe_a8w4_ptpc_weight``;
``inter_dim`` is zero-padded to a multiple of 64. The optional shared expert (all four of ``shared_w1``,
``shared_w1_scale``, ``shared_w2``, ``shared_w2_scale`` or none; fixed at construction) is this rank's TP slice of it:
FP8 (``float8_e4m3fn`` or ``float8_e4m3fnuz``) ``shared_w1`` [2 * inter_dim, model_dim] (this rank's gate rows, then
its up rows) and ``shared_w2`` [model_dim, inter_dim], with float32 per-row scales ([N] or [N, 1]) or E8M0 scales of
32x32 blocks ([N / 32, K / 32]).

Routing (ATOM's convention, as the single-GPU op): ``cfg.experts`` / ``cfg.topk`` are the routed experts' E / topk.
``topk_ids`` / ``topk_weights`` are [M, topk], with a shared expert [M, topk + 1], the last column holding its id E.
Routed ids lie in [0, E) or are -1 (a masked route); a row's shared expert counts with its last-column weight when its
first id is >= 0 and its last id is E, else with weight 0.

Contract (as ``MegaMoeTP``):

* ``forward`` is a collective: every rank calls it the same number of times, in the same order, with the same
  input and routing (ar) or the same number of local tokens M_r (ag_rs; pad a shorter batch with rows whose
  ``topk_ids`` are all -1: such a row gets 0, and a first id of -1 also drops the row's shared expert).
* ``prepare(local_tokens)`` before CUDA graph capture: it compiles and runs every kernel these batches launch,
  then checks every rank's watchdog (``reset()`` and retry once on a timeout, else raise).
* A wait of a fused kernel on a peer gives up after ``WAIT_S`` seconds (``FIRST_WAIT_S`` on an instance's first
  forward of a batch size, which may still be compiling on a peer), sets a sticky bit and goes on: that launch's
  output is invalid, never a hang. ``error_flag()`` is that bit as a device tensor (no sync); ``check_errors()``
  synchronizes and raises; ``reset()`` (collective) restarts the cross-rank state (device-side epochs, flags,
  counters, inboxes and parities shared by the instances of the workspace), which a timed-out launch leaves
  inconsistent.
* ``activation`` must be ``Silu``; a finite ``swiglu_limit`` L > 0 computes
  ``SiLU(gate.clamp(max=L)) * up.clamp(-L, L)`` (DeepSeek-V4.1), the shared expert's too. The collectives are BF16
  (the ag_rs routing int32 / float32) whatever ``comm_dtype`` says; the gfx950 fields (``schedule``, ``act_dtype``,
  ``lb_*``, ``bigm_min_tokens``, Situ betas, ``ar_gather="fp8"``) and the fused tail are rejected.

Errors: the constructor raises ValueError off gfx942, for an unknown ``comm_mode``, for the rejected config fields
above, for a layer outside ``SUPPORTED`` (its shape, shared expert and ``comm_mode``) and for a cfg rank / world_size
other than the group's. The constructor and ``set_weights`` raise TypeError for routed weights of another dtype,
ValueError for other shapes or another device than the layer's, pass the shared expert's errors of
``prepare_moe_a8w4_ptpc_weight`` on (ValueError for a partial set, other dtypes, shapes or devices, mixed scale
formats, NaN elements or scales and the E8M0 code 255; TypeError for an argument that is no tensor), and
``set_weights`` raises ValueError when it would add or drop the shared expert. ``forward`` raises ValueError for a
tail, an x that is no bfloat16 [M, model_dim], routing of another shape than [M, topk] ([M, topk + 1] with a shared
expert), more than ``max_local_tokens * world_size`` rows and an ``out`` that is no contiguous bfloat16
[M, model_dim]; the single-GPU op's checks follow (TypeError for routing of other dtypes, ValueError for a
non-contiguous x). In the ag_rs mode it checks everything before the first collective: ValueError for a tail, an x
that is no contiguous bfloat16 [M_r, model_dim], routing of another shape than [M_r, topk] ([M_r, topk + 1]), inputs
on another device than the layer's, M_r > ``max_local_tokens`` and an ``out`` that is no contiguous bfloat16
[M_r, model_dim]; TypeError for ids other than int32 / int64 or weights that are not floating. ``prepare`` raises
RuntimeError when the warmup launches time out twice.
"""

from __future__ import annotations

import dataclasses
import functools
import math

import torch
import torch.distributed as dist

from aiter import ActivationType
from aiter.jit.utils.chip_info import get_gfx_runtime

from .kernels.mega_moe_tp_gfx942 import (
    decode_tp,
    down_tp,
    layer_comm,
    layer_workspace,
    quant_ag_tp,
    sum_tp,
    tp_reduce,
)
from .kernels.mega_moe_tp_gfx942.a8w4 import chunks_a8w4, moe_op
from .mega_moe_tp import MegaMoeTPConfig

__all__ = ["MegaMoeTPConfig", "MegaMoeTPGfx942", "mega_moe_tp_gfx942_supported"]

COMM_MODES = ("ar", "ag_rs")


def mega_moe_tp_gfx942_supported(gfx: str | None = None) -> bool:
    """Whether this device runs ``MegaMoeTPGfx942`` (gfx942)."""
    return (get_gfx_runtime() if gfx is None else gfx) == "gfx942"


# ---------------------------------------------------------------------------------------------------------------
# MegaMoeTP weight layout -> standard MXFP4
# ---------------------------------------------------------------------------------------------------------------
def _unshuffle_weight(w, rows, cols_bytes):
    """Inverse of ``shuffle_weight(layout=(16, 16))`` for packed FP4: [E, rows, cols_bytes] uint8."""
    E = w.shape[0]
    t = w.view(torch.uint8).reshape(E, rows // 16, cols_bytes // 16, 16, 16)
    return t.permute(0, 1, 3, 2, 4).reshape(E, rows, cols_bytes)


def _unshuffle_scale(s, experts, rows, groups):
    """Inverse of ``e8m0_shuffle`` (``shuffle_scale``) of an [experts * rows, groups] E8M0 tensor (padded to
    [ceil256, ceil8]) -> [experts, rows, groups] uint8."""
    m = experts * rows
    sm, sn = -(-m // 256) * 256, -(-groups // 8) * 8
    if s.dim() != 2 or tuple(s.shape) != (sm, sn):
        raise ValueError(
            f"expected an e8m0_shuffle'd scale of shape ({sm}, {sn}), got {tuple(s.shape)}"
        )
    t = (
        s.view(torch.uint8)
        .reshape(sm // 32, sn // 8, 4, 16, 2, 2)
        .permute(0, 5, 3, 1, 4, 2)
        .reshape(sm, sn)
    )
    return t[:m, :groups].reshape(experts, rows, groups)


def _check_weight(name, w, shape):
    if w.dtype not in (torch.float4_e2m1fn_x2, torch.uint8):
        raise TypeError(
            f"MegaMoeTPGfx942: {name} must be float4_e2m1fn_x2 or uint8, got {w.dtype}"
        )
    if tuple(w.shape) != shape:
        raise ValueError(
            f"MegaMoeTPGfx942: {name} must have shape {shape}, got {tuple(w.shape)}"
        )


# ---------------------------------------------------------------------------------------------------------------
# fused cross-rank sum (its symmetric buffers: layer_workspace, one per communicator, hidden size and batch bound)
# ---------------------------------------------------------------------------------------------------------------
# Batches of at least FUSED_MIN_BYTES[world] bytes of BF16 output fuse the cross-rank sum into the last kernel; smaller
# ones keep the all-reduce, one cross-GPU trip instead of two (TP2: fused faster from 2.6 MB, the all-reduce to 1.3 MB).
FUSED_MIN_BYTES = {2: 2 << 20, 4: 1 << 20}
# Decode batches of at most DECODE_TP_MAX_M rows (decode_tp's inbox) sum across the ranks in the Down decode kernel
# (TP2 32 rows 0.97x the time with the all-reduce); TUNE's decode_max_m ends the decode tier earlier.
DECODE_TP_MAX_M = decode_tp.MAX_M
# From DECODE_TP_PREQUANT_MIN_M rows on the fused Down is the slot-pair kernel on pre-quantized rows (TP2 3 rows 0.98x
# the single-slot kernel's time, 2 rows 1.11x).
DECODE_TP_PREQUANT_MIN_M = 3
# From DECODE_TP_DEFER_MIN_M rows on the fused mixed Down (comm_mode "ar") defers the blocks of every even token to the
# next token's workgroups (decode_tp DEFER), so that fewer workgroups wait for the peers (ds_layer_tp4 2 rows 0.983x).
DECODE_TP_DEFER_MIN_M = 2
# Past the decode tier DeepSeek-V4.1's batches up to TUNE's ar.mid_max_m rows (ag_rs: below FUSED_MIN_BYTES) sum across
# the ranks in the op's route sum (sum_tp, ``_mid_rows``): 0.97-0.99x the time with the all-reduce, and in ar up to
# 1024 rows 0.98-0.99x that of the fused Down. Qwen3.8 (the atomic streaming Down, no route sum) keeps the all-reduce.
#
# TUNE's decode_max_m: the op's decode tier ends at that many rows (``moe_op._TPHooks.decode_max_m``, both modes): with
# I sharded the streaming tier overtakes the fused decode kernels earlier than in the single-GPU op (Qwen3.8 TP2 M8
# 0.94x the time).
# TUNE's stream_pipe: the layer's streaming Down kernels load the delta dwords two block pairs ahead (``PIPE``,
# ``moe_op._TPHooks.stream_pipe``; DeepSeek-V4.1 0.99x the time). TUNE's stream_slim: those with shared blocks of 32
# rows read the activations from LDS at every 64-K step (``LDS_ACTS``, ``moe_op._TPHooks.stream_slim``): DeepSeek-V4.1
# TP4 2 -> 3 workgroups per CU, 0.96x the time.
#
# Zero-padded weights (I % 64 != 0: Qwen3.8 TP4, I 160 padded to 192): the decode and streaming tiers skip the padding
# (``moe_op._unpad_inter``; streaming M16-512 0.90-0.96x the time), the prefill tier does not.
# From this padded I on (DeepSeek-V4.1) the layer's streaming Down writes the route rows for the fused sums instead of
# adding them with BF16 atomics (``moe_op._TPHooks.stream_routes``): the same bits at every call. Below it (Qwen3.8)
# the atomic Down's outputs may differ in the last bits between calls.
STREAM_ROUTES_MIN_I = 512


# The tuning of the layers by shape: TUNE[(world size, hidden size)], one LayerTune each (``_tune_of``; every layer of
# SUPPORTED has its entry); the comments around it say what each field does. Every use reads TUNE anew (a workspace
# takes ar.mid_max_m once, when it is created: ``_mid_rows``).
@dataclasses.dataclass(frozen=True)
class DownSpec:
    """A streamed Down_tp (``down_tp.DownTP``, ``_down_tp``): column blocks, reduce workgroups, owner workgroups per
    block, tokens per tile and other DownTP fields."""

    NSPLIT: int
    NX: int
    NY: int
    TT: int
    fields: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class ChunkSpec:
    """The token chunks of the ar prefill Down_tp (``_chunks``): from ``min_m`` rows on, split points as fractions of
    M, DownTP fields of the one-shot Down."""

    min_m: int
    fracs: tuple
    fields: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class ArTune:
    """comm_mode "ar": the prefill Down_tp (``prefill``, a DownSpec; ``prefill_tune``, DownTP fields of its compute
    schedule), the streaming tier's Down_tp (``stream``, a DownSpec), the token chunks (``chunks``) and the batches
    on sum_tp (up to ``mid_max_m`` rows). ``prefill``, ``prefill_tune`` and ``stream`` may also be pairs (largest
    batch, value) in increasing order, the first one the batch fits (None: any; ``_by_batch``).
    """

    prefill: object = None
    prefill_tune: object = None
    stream: object = None
    chunks: ChunkSpec | None = None
    mid_max_m: int = 0


@dataclasses.dataclass(frozen=True)
class DpTune:
    """comm_mode "ag_rs": DownTP fields over those of the ar prefill Down_tp, ``prefill_fields`` (that change its
    bits) and ``prefill_tune`` (fields or pairs as ``ArTune``'s, the batch: world * M_r rows).
    """

    prefill_fields: dict = dataclasses.field(default_factory=dict)
    prefill_tune: object = None


@dataclasses.dataclass(frozen=True)
class LayerTune:
    """The tuning of one shape: the op's decode tier limit (``decode_max_m``), the streaming Down's ``stream_pipe`` /
    ``stream_slim`` (``moe_op._TPHooks``) and the modes' parts.
    """

    decode_max_m: int
    stream_pipe: bool = False
    stream_slim: bool = False
    ar: ArTune = dataclasses.field(default_factory=ArTune)
    dp: DpTune = dataclasses.field(default_factory=DpTune)


# ar.prefill: the streamed Down of a fused prefill batch (down_tp), a DownSpec or pairs (largest batch, DownSpec) in
# increasing order, the first one the batch fits (TP2 0.87-0.90x the time of the single-GPU Down and tp_reduce). Its
# route rows rounded ties away and XS (the reduce workgroups apply the row scales) give other bits than the single-GPU
# Down, the same on every rank and run.
#
# ar.prefill_tune: DownTP fields of that Down's compute schedule (PRO / LAS / PG / WPE, CW, ROUTE_AUX: the same bits;
# down_tp.DownTP), or pairs as there. Qwen3.8 TP4 past M 8192 takes SYS_NT route rows and four column blocks of 2 / 1 /
# 1 / 1 * 512 columns (each sorted block's activations gathered four times instead of five: M 32768 0.987x the time).
_DOWN_TUNE_TP4 = {"PRO": 1, "LAS": 1, "WPE": 4}
_DOWN_TUNE_TP4_WIDE = {"NSPLIT": 4, "CW": (2, 1, 1, 1)}
# ar.stream: the same for the fused batches on the stream path (the streaming Down's own column blocks, DownTP.COPY set
# by the caller); none up to 384 rows at Qwen3.8 TP4 (M256 1.05x the time of the Down and tp_reduce). ag_rs streams
# none: its stream path ends in tp_reduce.
_STREAM_TIER_TP = DownSpec(5, 16, 8, 8, {"UX": 1, "NXT": 128, "NYT": 64})
_STREAM_TIER_H5120 = DownSpec(5, 16, 8, 8, {"NXT": 128, "NYT": 64})
# The DownTP fields of the ag_rs layer (down_tp module docstring, Owners).
_HOME_OWNERS = {"OWNER": down_tp.OWN_HOME}
# dp.prefill_tune: DownTP fields over those of ar.prefill / ar.prefill_tune for the ag_rs prefill Down, or pairs as
# there (the batch: world * M_r rows). Without the all-gather a column block's sum takes less time: fewer, wider blocks
# before the narrow last one (0.99x the time of five blocks of 1024 columns).
_DOWN_TUNE_DP4 = {"NSPLIT": 4, "CW": (4, 3, 2, 1)}
# dp.prefill_fields: DownTP fields over those of ar.prefill for the ag_rs prefill Down that change its bits (XS).
#
# The folded shared expert's FP8 GEMMs (moe_op._shared_gemm) by (N, K): pairs (from M rows, (tile_m, tile_n, tile_k))
# in increasing order, the last one the batch reaches (none: moe_op._shared_gemm_tiles; the batch: every row the layer
# computes). DeepSeek-V4.1 TP4's Gate/Up 64 x 192 x 256 from M 4096: 0.91-0.97x the GEMM's time, the same bits.
SHARED_GEMM = {(1152, 5120): ((4096, (64, 192, 256)),)}
# Items (tiles of a column block) per workgroup of the gather kernel (down_tp.compile_tp_gather, G) of a call with at
# least GATHER_FROM items, else 1 (0.5-1.0 % faster at M 8192-32768).
GATHER_ITEMS = 4
GATHER_FROM = 2048
# ar.chunks: token chunks of the prefill tier with the one-shot cross-rank sum (down_tp rules 11-12), a ChunkSpec (from
# M rows, split points as fractions of M, DownTP fields of the one-shot Down): chunk c's Gate/Up, quantization and Down
# run while every rank's SDMA queue (sdma.push_engine) pushes chunk c - 1's partials into the peer's landing, and the
# gather sums both ranks'. Only with an SDMA queue on every rank (Qwen3.8 TP2 M 8192-32768 0.91-0.96x the time
# without chunks; NX 96: the one-shot Down has no owner workgroups).
#
# The prefill tier's Gate/Up writes its intermediate in BF16 for the prefill Down_tp (moe_op._moe_routed, round to
# nearest even): half the bytes for the row quantization (0.66-0.80x its time), as accurate as per-row FP8 of the f32
# intermediate (the test file's precision guard).
TUNE = {
    (2, 2560): LayerTune(
        decode_max_m=6,
        stream_slim=True,
        ar=ArTune(
            prefill=DownSpec(5, 32, 16, 8, {"UX": 1, "XS": 1}),
            prefill_tune={"LAS": 1, "WPE": 3},
            stream=_STREAM_TIER_TP,
            chunks=ChunkSpec(8192, (0.78,), {"NX": 96}),
        ),
    ),
    (4, 2560): LayerTune(
        decode_max_m=10,
        ar=ArTune(
            prefill=DownSpec(5, 64, 32, 8, {"UX": 1, "XS": 1}),
            prefill_tune=(
                (8192, _DOWN_TUNE_TP4),
                (
                    None,
                    {
                        **_DOWN_TUNE_TP4,
                        "ROUTE_AUX": down_tp.SYS_NT,
                        **_DOWN_TUNE_TP4_WIDE,
                    },
                ),
            ),
            stream=((384, None), (None, _STREAM_TIER_TP)),
        ),
    ),
    (4, 5120): LayerTune(
        decode_max_m=6,
        stream_pipe=True,
        stream_slim=True,
        ar=ArTune(
            prefill=DownSpec(5, 32, 16, 4, {"GX": 8, "GY": 4}),
            prefill_tune={"PG": 1, "CW": (3, 3, 2, 1, 1)},
            stream=_STREAM_TIER_H5120,
            mid_max_m=1024,
        ),
        dp=DpTune(
            prefill_fields={"XS": 1},
            prefill_tune=(
                (8192, {**_DOWN_TUNE_DP4, "PG": 1}),
                (None, {**_DOWN_TUNE_DP4, "PG": 0}),
            ),
        ),
    ),
}


def _by_batch(spec, M):
    """A field of TUNE for an M-row batch: of pairs (largest batch, value), the first one M fits."""
    if isinstance(spec, tuple) and spec and isinstance(spec[0], tuple):
        return next((t for up_to, t in spec if up_to is None or M <= up_to), None)
    return spec


def _tune_of(world, H):
    """The LayerTune of the shape (world size, hidden size) in TUNE as it is now."""
    return TUNE[(world, H)]


def _shared_gemm_cfg(M, N, K):
    """``moe_op._TPHooks.shared_gemm`` of the layers: SHARED_GEMM's config for the GEMM, None if it has none."""
    return next((c for m, c in reversed(SHARED_GEMM.get((N, K), ())) if M >= m), None)


def _down_tp(world, H, topk, M, spec, tune=None, **over):
    """The ``down_tp.DownTP`` of an M-row batch of a shape from ``spec`` (a DownSpec of TUNE, or pairs: ``_by_batch``)
    with the fields of ``tune`` (TUNE's fields or pairs) and ``over`` (more fields, ``NSPLIT`` too) over its own; None
    if the batch does not stream (no spec for it)."""
    s = _by_batch(spec, M)
    if s is None:
        return None
    tune = _by_batch(tune, M) or {}
    return down_tp.DownTP(
        WORLD=world,
        H=H,
        TOPK=topk,
        TT=s.TT,
        NX=s.NX,
        NY=s.NY,
        **{"NSPLIT": s.NSPLIT, **tune, **s.fields, **over},
    )


def _dest(home_out):
    """Where the fused sums of a batch go, (destination, owner fields, output -> where to store): comm_mode "ar"
    (``home_out`` None) ("ar", {}, the output itself), every rank storing every token's sum; ag_rs ("dp",
    ``_HOME_OWNERS``, ``home_out``): the tokens' home ranks own their sums and store them into ``home_out`` ([M /
    world_size, H]) only (the kernels' ``DEST`` "dp", ``OWNER`` = ``OWN_HOME``, ``AG`` = 0), the reduce-scatter.
    """
    if home_out is None:
        return "ar", {}, lambda out: out
    return "dp", _HOME_OWNERS, lambda out: home_out


def _stream_down_tp_params(N, K, block_m, slim):
    """``SHARE`` / ``PREFETCH`` / ``LDS_ACTS`` / ``W_AUX`` of ``down_tp.compile_down_stream_tp`` (the streamed Down_tp
    of hidden size ``N``, K and blocks of ``block_m`` rows; ``slim``: TUNE's stream_slim): the single-GPU op's
    derivation (``moe_op._stream_down_params``) with two overrides of this layer's.
    """
    p = moe_op._stream_down_params(N, K, block_m, slim=slim)
    # (1) No eight-wave tile: compile_down_stream_tp runs four waves of 8 row blocks, which share the block's rows
    # through LDS where the op's four-wave tile does (SHARE).
    shared = p["shared"]
    # (2) LDS_ACTS by this layer's rule: shared blocks of 32 rows with slim (the op's rule reads the activations from
    # LDS at more K, which this layer does not take).
    lds_acts = slim and shared and block_m == 32
    return {
        "SHARE": shared,
        "PREFETCH": p["PREFETCH"],
        "LDS_ACTS": lds_acts,
        "W_AUX": p["W_AUX"],
    }


# Wait bounds of the fused kernels in seconds: every forward, and an instance's first forward of a batch size.
WAIT_S = 10.0
FIRST_WAIT_S = 300.0
# s_memrealtime frequency on gfx942.
_TIMER_HZ = 100e6


def _chunk_starts(M, unit, fracs):
    """First tokens of the token chunks of an M-row batch (``ar.chunks``): 0, then each split point rounded to
    a multiple of ``unit`` (empty chunks dropped)."""
    starts = [0]
    for f in fracs:
        first = round(M * f / unit) * unit
        if starts[-1] < first < M:
            starts.append(first)
    return tuple(starts)


def _wait_limit(seconds):
    """The ``limit`` launch argument of tp_reduce for a wait bound in seconds."""
    return max(1, math.ceil(seconds * _TIMER_HZ / tp_reduce.LIMIT_TICKS))


def _mid_rows(world, H, m_max):
    """``mid_m`` of ``layer_workspace.Workspace``, sum_tp's rows (the comment on TUNE's ar.mid_max_m): up to
    ar.mid_max_m rows (DeepSeek-V4.1's layers; it covers their ag_rs batches below FUSED_MIN_BYTES too). A workspace
    takes it once, when it is created (``layer_workspace.acquire``)."""
    return min(m_max, _tune_of(world, H).ar.mid_max_m)


# ---------------------------------------------------------------------------------------------------------------
# the layer
# ---------------------------------------------------------------------------------------------------------------
# The layers this implementation runs (those of TUNE and the tests): (world_size, model_dim, experts, topk, this rank's
# inter_dim, a shared expert) -> the comm modes. The constructor rejects any other (``_check_supported``).
SUPPORTED = {
    (2, 2560, 513, 11, 320, False): ("ar",),  # Qwen3.8 TP2
    (4, 2560, 513, 11, 160, False): ("ar",),  # Qwen3.8 TP4
    (4, 5120, 384, 6, 576, True): ("ar", "ag_rs"),  # DeepSeek-V4.1 TP4
    (4, 5120, 128, 3, 576, True): ("ar", "ag_rs"),  # DeepSeek-V4.1's MTP layer TP4
}


def _check_supported(cfg: MegaMoeTPConfig, shared: bool) -> None:
    """Reject a layer outside SUPPORTED (``shared``: whether it has a shared expert)."""
    key = (cfg.world_size, cfg.model_dim, cfg.experts, cfg.topk, cfg.inter_dim, shared)
    if cfg.comm_mode in SUPPORTED.get(key, ()):
        return
    listed = "; ".join(f"{k} -> {' / '.join(v)}" for k, v in SUPPORTED.items())
    raise ValueError(
        f"MegaMoeTPGfx942: unsupported layer world_size={cfg.world_size}, model_dim={cfg.model_dim}, "
        f"experts={cfg.experts}, topk={cfg.topk}, inter_dim={cfg.inter_dim}, shared expert={shared}, "
        f"comm_mode={cfg.comm_mode!r}; supported shapes (world_size, model_dim, experts, topk, inter_dim, "
        f"shared expert) -> comm modes: {listed}"
    )


def _check_config(cfg: MegaMoeTPConfig) -> float:
    """Reject what this implementation does not run; returns the SwiGLU limit (0.0: off)."""
    if cfg.comm_mode not in COMM_MODES:
        raise ValueError(
            f"MegaMoeTPGfx942: unknown comm_mode {cfg.comm_mode!r} (one of {COMM_MODES})"
        )
    if cfg.activation != ActivationType.Silu:
        raise ValueError(
            f"MegaMoeTPGfx942: unsupported activation {cfg.activation} (only Silu)"
        )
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


_SHARED_NAMES = ("shared_w1", "shared_w1_scale", "shared_w2", "shared_w2_scale")


class MegaMoeTPGfx942:
    """One TP MoE layer on gfx942 (see the module docstring)."""

    def __init__(
        self,
        cfg: MegaMoeTPConfig,
        *,
        w1: torch.Tensor,
        w1_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        shared_w1: torch.Tensor | None = None,
        shared_w1_scale: torch.Tensor | None = None,
        shared_w2: torch.Tensor | None = None,
        shared_w2_scale: torch.Tensor | None = None,
        group=None,
        device: torch.device | None = None,
        cpu_group=None,
    ):
        """``shared_*``: this rank's slice of an optional shared expert (all four or none; see the module docstring),
        which then takes the last routing column. ``group``: the TP process group (RCCL; None: the default group).
        ``cpu_group``: a gloo group of the same ranks for the custom all-reduce; None: created with
        ``torch.distributed.new_group``, so every rank of the job must construct its layer at the same point (pass it
        when only the TP group's ranks construct). The instances of one (group, cpu_group, device) share one
        communicator, and those of one communicator, ``model_dim`` and ``max_local_tokens`` the fused sum's buffers
        (collective when first created / allocated).
        """
        if not mega_moe_tp_gfx942_supported():
            raise ValueError("MegaMoeTPGfx942: needs gfx942")
        self._limit = _check_config(cfg)
        shared = (shared_w1, shared_w1_scale, shared_w2, shared_w2_scale)
        _check_supported(cfg, any(t is not None for t in shared))
        rank, world = dist.get_rank(group=group), dist.get_world_size(group=group)
        if (cfg.rank, cfg.world_size) != (rank, world):
            raise ValueError(
                f"MegaMoeTPGfx942: cfg rank / world_size {cfg.rank} / {cfg.world_size} do not match the "
                f"group ({rank} / {world})"
            )
        device = torch.device(device if device is not None else "cuda")
        if device.index is None:
            device = torch.device(device.type, torch.cuda.current_device())
        self.cfg, self.device = cfg, device
        self._group = group
        self._weights = None
        # Whether the layer has a shared expert (fixed by the constructor's weights).
        self._shared = None
        # Kernels of the most recent forward in launch order (moe_op.last_path; a fused kernel by its symbol,
        # common_tp.tp_name). ar: fused, the last one is "a8w4_sum_tile_tp" (tp_reduce),
        # "a8w4_down_tp_gather" / "a8w4_down_tp_pair_sum" (after "a8w4_down_{prefill,stream}_bm<block_m>_tp",
        # down_tp), "a8w4_route_sum_tp" (sum_tp) or "a8w4_down_decode[_pq[_mixed]|_mixed]_tp" (decode_tp;
        # the shared expert's mixed decode, pair included, then its step "shared_mixed"); else the all-reduce follows
        # ("custom_all_reduce" / "rccl_all_reduce"). ag_rs: its all-gather first ("a8w4_quant_ag_tp"; without its
        # buffers "custom_all_gather" / "rccl_all_gather"), then the kernels, the same names ending in "_rs"
        # (tp_reduce's "a8w4_route_sum_tile_tp_rs", down_tp's second kernel "a8w4_down_tp_wait_rs"). Tests check the
        # dispatch with it.
        self.last_path: tuple[str, ...] = ()
        self.set_weights(
            w1=w1,
            w1_scale=w1_scale,
            w2=w2,
            w2_scale=w2_scale,
            shared_w1=shared_w1,
            shared_w1_scale=shared_w1_scale,
            shared_w2=shared_w2,
            shared_w2_scale=shared_w2_scale,
        )
        self._comm_key, self._comm = layer_comm.acquire(group, cpu_group, device)
        self._ws_key, self._ws = None, None
        try:
            m_max = cfg.max_local_tokens * world
            self._ws_key, self._ws = layer_workspace.acquire(
                self._comm_key,
                self._comm,
                rank,
                world,
                cfg.model_dim,
                m_max,
                mid_m=_mid_rows(world, cfg.model_dim, m_max),
            )
            # quant_ag_tp's buffers: the ag_rs layers (a shared expert) gather their rows quantized (_quant_gather).
            if cfg.comm_mode == "ag_rs":
                self._ws.add_entry()
        except Exception:
            if self._ws_key is not None:
                layer_workspace.release(self._ws_key)
                self._ws_key, self._ws = None, None
            layer_comm.release(self._comm_key)
            self._comm = None
            raise
        # Sticky watchdog bits of this instance's fused launches (tp_reduce.ERR_TIMEOUT, decode_tp.ERR_TIMEOUT,
        # sum_tp.ERR_TIMEOUT, quant_ag_tp.ERR_TIMEOUT).
        self._err = torch.zeros(1, dtype=torch.int32, device=device)
        # Batch sizes this instance ran fused (their next forwards wait WAIT_S, not FIRST_WAIT_S).
        self._seen: set = set()
        # The token chunks' descriptors (_chunk_desc) by (batch size, split, sorted blocks).
        self._chunk_descs: dict = {}

    # -- weights ------------------------------------------------------------------------------------------------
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
        """Run the next forwards on another layer's weights of the same shape (converted here, once), with a shared
        expert exactly when the layer was constructed with one. The previous weights are released first: after an
        error the layer holds none until the next successful call."""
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
        named = [
            ("w1", w1),
            ("w1_scale", w1_scale),
            ("w2", w2),
            ("w2_scale", w2_scale),
        ] + [
            (n, t) for n, t in zip(_SHARED_NAMES, shared) if isinstance(t, torch.Tensor)
        ]
        for name, t in named:
            if t.device != self.device:
                raise ValueError(
                    f"MegaMoeTPGfx942: {name} is on {t.device}, expected {self.device}"
                )
        with torch.no_grad():
            q1 = _unshuffle_weight(w1, 2 * inter, H // 2)
            c1 = _unshuffle_scale(w1_scale, E, 2 * inter, H // 32)
            q2 = _unshuffle_weight(w2, H, inter // 2)
            c2 = _unshuffle_scale(w2_scale, E, H, inter // 32)
            self._weights = None
            self._weights = moe_op.prepare_moe_a8w4_ptpc_weight(
                q1,
                c1,
                q2,
                c2,
                shared_w1=shared_w1,
                shared_w1_scale=shared_w1_scale,
                shared_w2=shared_w2,
                shared_w2_scale=shared_w2_scale,
            )
        self._shared = has_shared

    # -- forward ------------------------------------------------------------------------------------------------
    def forward(
        self,
        x_local: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        out: torch.Tensor | None = None,
        tail=None,
        bf16: bool = False,
    ) -> torch.Tensor:
        """x [M, H] BF16, replicated on every rank, with its routing (topk_weights / topk_ids [M, topk], with a shared
        expert [M, topk + 1] ending in its id E; see the module docstring) -> y [M, H] BF16, the whole layer's
        output, identical on every rank (``out`` if given, else a new tensor).

        ag_rs: x_local [M_r, H] BF16 holds this rank's own tokens (the same M_r on every rank, padding rows routed to
        -1) with their routing [M_r, topk] ([M_r, topk + 1]) -> their output [M_r, H] BF16 (``out`` if given).
        """
        if tail is not None:
            raise ValueError("MegaMoeTPGfx942: no fused tail (gfx950 ag_rs only)")
        if self.cfg.comm_mode == "ag_rs":
            return self._forward_ag_rs(x_local, topk_weights, topk_ids, out)
        cfg = self.cfg
        if (
            x_local.dim() != 2
            or x_local.shape[1] != cfg.model_dim
            or x_local.dtype != torch.bfloat16
        ):
            raise ValueError(
                f"MegaMoeTPGfx942: x must be bfloat16 [M, {cfg.model_dim}], got {x_local.dtype} "
                f"{tuple(x_local.shape)}"
            )
        M = x_local.shape[0]
        width = cfg.topk + 1 if self._shared else cfg.topk
        if tuple(topk_ids.shape) != (M, width) or tuple(topk_weights.shape) != (
            M,
            width,
        ):
            what = (
                " (topk routed columns, then the shared expert's)"
                if self._shared
                else ""
            )
            raise ValueError(
                f"MegaMoeTPGfx942: topk_ids / topk_weights must be [{M}, {width}]{what}, got "
                f"{tuple(topk_ids.shape)} / {tuple(topk_weights.shape)}"
            )
        if -(-M // cfg.world_size) > cfg.max_local_tokens:
            raise ValueError(
                f"MegaMoeTPGfx942: {M} rows exceed max_local_tokens {cfg.max_local_tokens} x "
                f"world_size {cfg.world_size}"
            )
        if out is not None and (
            out.dtype != torch.bfloat16
            or tuple(out.shape) != (M, cfg.model_dim)
            or not out.is_contiguous()
        ):
            raise ValueError(
                f"MegaMoeTPGfx942: out must be a contiguous bfloat16 [{M}, {cfg.model_dim}] tensor"
            )
        part = (
            out
            if out is not None
            else torch.empty(
                (M, cfg.model_dim), dtype=torch.bfloat16, device=self.device
            )
        )
        if M == 0:
            self.last_path = ()
            return part
        fused = []
        moe_op._flydsl_moe_a8w4_ptpc_tp(
            x_local,
            self._weights,
            topk_weights,
            topk_ids,
            output=part,
            swiglu_limit=self._limit,
            hooks=self._hooks(M, fused),
        )
        if fused:
            self._seen.add(M)
            self.last_path = tuple(moe_op.last_path)
            return part
        y = self._comm.all_reduce(part)
        self.last_path = (*moe_op.last_path, self._comm.last)
        if out is not None and y is not out:
            out.copy_(y)
            return out
        return y

    __call__ = forward

    def _forward_ag_rs(self, x_local, topk_weights, topk_ids, out):
        """``forward`` of comm_mode ag_rs: all-gather, the op on every rank's rows, reduce-scatter (fused into the
        last kernels, module docstring). It checks everything before the first collective, so that a rank that raises
        leaves no peer waiting in one.
        """
        cfg, dev = self.cfg, self.device
        if (
            x_local.dim() != 2
            or x_local.shape[1] != cfg.model_dim
            or x_local.dtype != torch.bfloat16
            or not x_local.is_contiguous()
        ):
            raise ValueError(
                f"MegaMoeTPGfx942: x must be a contiguous bfloat16 [M_r, {cfg.model_dim}] tensor (ag_rs), got "
                f"{x_local.dtype} {tuple(x_local.shape)}"
            )
        m = x_local.shape[0]
        width = cfg.topk + 1 if self._shared else cfg.topk
        if tuple(topk_ids.shape) != (m, width) or tuple(topk_weights.shape) != (
            m,
            width,
        ):
            what = (
                " (topk routed columns, then the shared expert's)"
                if self._shared
                else ""
            )
            raise ValueError(
                f"MegaMoeTPGfx942: topk_ids / topk_weights must be [{m}, {width}]{what}, got "
                f"{tuple(topk_ids.shape)} / {tuple(topk_weights.shape)}"
            )
        if (
            topk_ids.dtype not in (torch.int32, torch.int64)
            or not topk_weights.is_floating_point()
        ):
            raise TypeError(
                f"MegaMoeTPGfx942: topk_ids must be int32 / int64 and topk_weights floating, got "
                f"{topk_ids.dtype} / {topk_weights.dtype}"
            )
        for name, t in (
            ("x", x_local),
            ("topk_weights", topk_weights),
            ("topk_ids", topk_ids),
        ):
            if t.device != dev:
                raise ValueError(
                    f"MegaMoeTPGfx942: {name} is on {t.device}, the layer on {dev}"
                )
        if m > cfg.max_local_tokens:
            raise ValueError(
                f"MegaMoeTPGfx942: M_r {m} exceeds max_local_tokens {cfg.max_local_tokens}"
            )
        if out is not None and (
            out.dtype != torch.bfloat16
            or tuple(out.shape) != (m, cfg.model_dim)
            or not out.is_contiguous()
            or out.device != dev
        ):
            raise ValueError(
                f"MegaMoeTPGfx942: out must be a contiguous bfloat16 [{m}, {cfg.model_dim}] tensor on {dev}"
            )
        comm = self._comm
        if out is None:
            out = torch.empty((m, cfg.model_dim), dtype=torch.bfloat16, device=dev)
            given = False
        else:
            given = True
        if m == 0:
            self.last_path = ()
            return out
        M = cfg.world_size * m
        ids32 = topk_ids.to(torch.int32).contiguous()
        tw32 = topk_weights.to(torch.float32).contiguous()
        part = torch.empty((M, cfg.model_dim), dtype=torch.bfloat16, device=dev)
        if self._ws.qinbox is not None:
            xs, x_scale, ids, tw = self._quant_gather(M, x_local, ids32, tw32)
            entry = quant_ag_tp.NAME
        else:
            # No quant_ag_tp buffers (Workspace.add_entry): the all-gather, then the op quantizes the rows.
            xs, ids, tw = comm.all_gather(x_local, ids32, tw32)
            x_scale, entry = None, comm.last_ag
        # The Down kernels store this rank's tokens' sums into out, the decode Down into part's rows of them.
        fused, decoded = [], []
        moe_op._flydsl_moe_a8w4_ptpc_tp(
            xs,
            self._weights,
            tw,
            ids,
            output=part,
            swiglu_limit=self._limit,
            hooks=self._hooks(M, fused, out, decoded, x_scale),
        )
        # Every batch of the ag_rs layers fuses its sum (module docstring).
        assert fused or decoded, f"MegaMoeTPGfx942: ag_rs batch of {M} rows not fused"
        self._seen.add(M)
        self.last_path = (entry, *moe_op.last_path)
        if not decoded:
            return out
        mine = part[cfg.rank * m : (cfg.rank + 1) * m]
        if not given:
            return mine
        out.copy_(mine)
        return out

    def _quant_gather(self, M, x_local, ids, tw):
        """quant_ag_tp (``a8w4_quant_ag_tp``): every rank's rows quantized as the op quantizes its input, with their
        int32 / float32 routing, on every rank: (FP8 [M, H], f32 [M] scales, ids, weights).
        """
        cfg, ws, dev = self.cfg, self._ws, self.device
        m, width = x_local.shape[0], ids.shape[1]
        xq = torch.empty((M, cfg.model_dim), dtype=torch.float8_e4m3fnuz, device=dev)
        xs = torch.empty((M,), dtype=torch.float32, device=dev)
        ido = torch.empty((M, width), dtype=torch.int32, device=dev)
        two = torch.empty((M, width), dtype=torch.float32, device=dev)
        moe_op._launch(
            quant_ag_tp.NAME,
            quant_ag_tp.compile_quant_ag_tp(
                WORLD=cfg.world_size, H=cfg.model_dim, WIDTH=width
            ),
            x_local,
            ids,
            tw,
            xq,
            xs,
            ido,
            two,
            ws.qtab,
            ws.qepoch,
            self._err,
            m,
            cfg.rank,
            self._limit_of(M),
            quant_ag_tp.grid(m),
        )
        return xq, xs, ido, two

    def _balanced_batch(self, start, m):
        """Rows [start, start + m) of the warm-up batch: x 0, token i's slot j routed to expert
        (i * topk + j) % experts (distinct within a token), the shared expert E last with weight 1.
        """
        cfg, dev = self.cfg, self.device
        x = torch.zeros((m, cfg.model_dim), dtype=torch.bfloat16, device=dev)
        ids = (
            torch.arange(start, start + m, device=dev)[:, None] * cfg.topk
            + torch.arange(cfg.topk, device=dev)
        ) % cfg.experts
        tw = torch.full((m, cfg.topk), 1.0 / cfg.topk, dtype=torch.float32, device=dev)
        if self._shared:
            ids = torch.cat([ids, torch.full_like(ids[:, :1], cfg.experts)], dim=1)
            tw = torch.cat([tw, torch.ones_like(tw[:, :1])], dim=1)
        return x, tw, ids.to(torch.int32)

    def _hooks(self, M, fused, home_out=None, decoded=None, x_scale=None):
        """The ``moe_op._TPHooks`` of an M-row batch in either mode (the hooks that fuse the sum append M to
        ``fused``). ag_rs: ``home_out`` ([M / world_size, H], ``_dest``) takes this rank's tokens' sums, the decode
        Down appends to ``decoded`` and writes them into the op's output (decode_tp ``DEST`` "dp"), ``x_scale``: the
        row scales of the rows the entry quantized (``_quant_gather``)."""
        fuses = self._fuses(M)
        reduce = (
            self._reducer(M, fused, home_out)
            if fuses
            else self._mid_reducer(M, fused, home_out) if self._mid_fuses(M) else None
        )
        down, chunks = self._prefill(M, fused, home_out) if fuses else (None, None)
        return moe_op._TPHooks(
            reduce=reduce,
            prefill_down=down,
            prefill_chunks=chunks,
            stream_down=self._stream_down(M, fused, home_out) if fuses else None,
            decode_down=(
                (
                    self._decode_down(M, fused)
                    if decoded is None
                    else self._decode_down(M, decoded, "dp")
                )
                if self._decode_fuses(M)
                else None
            ),
            stream_routes=self._stream_routes(),
            decode_max_m=self._tune().decode_max_m,
            x_scale=x_scale,
            stream_pipe=self._stream_pipe(),
            stream_slim=self._stream_slim(),
            shared_gemm=_shared_gemm_cfg,
        )

    def _tune(self):
        """This layer's LayerTune (``_tune_of``), read anew at every use."""
        return _tune_of(self.cfg.world_size, self.cfg.model_dim)

    def _fuses(self, M):
        """Whether an M-row batch fuses the cross-rank sum into its last kernel (ar: past ``ar.mid_max_m`` too)."""
        cfg = self.cfg
        return M * cfg.model_dim * 2 >= FUSED_MIN_BYTES[cfg.world_size] and (
            cfg.comm_mode == "ag_rs" or M > self._tune().ar.mid_max_m
        )

    def _decode_fuses(self, M):
        """Whether an M-row batch on the decode path sums across the ranks in its Down kernel."""
        return M <= DECODE_TP_MAX_M

    def _mid_fuses(self, M):
        """Whether an M-row batch below the fused Down (``_fuses``) sums across the ranks in its last reduction
        (sum_tp) on the streaming path (``_mid_rows``: DeepSeek-V4.1's layers, whose rows give every rank a unit,
        sum_tp rule 2)."""
        return M <= self._ws.mid_m

    def _mid_reducer(self, M, fused, home_out=None):
        """The ``reduce`` hook (``moe_op._TPHooks``) of the batches of ``_mid_fuses``: sum_tp in place of the op's
        route sum and the all-reduce (appends to ``fused``). ``home_out`` (ag_rs, [M / world_size, H], ``_dest``): the
        tokens' home ranks own their sums and store them there only (sum_tp's ``DEST`` "dp",
        ``a8w4_route_sum_tp_rs``), the reduce-scatter.
        """
        cfg, ws = self.cfg, self._ws
        limit = self._limit_of(M)
        nwg = -(-M * (cfg.model_dim // 512) // 4)
        dest, _, target = _dest(home_out)

        def reduce(output, loc_ids, routes):
            launch = sum_tp.compile_sum_tp(
                WORLD=cfg.world_size,
                H=cfg.model_dim,
                TOPK=loc_ids.shape[1],
                UNITS=ws.munits,
                DEST=dest,
            )
            moe_op._launch(
                sum_tp.route_sum_name(dest),
                launch,
                loc_ids,
                routes,
                target(output),
                ws.mtab,
                ws.mparity,
                self._err,
                M,
                cfg.rank,
                limit,
                nwg,
            )
            fused.append(M)

        return reduce

    def _decode_down(self, M, fused, dest="ar"):
        """The ``decode_down`` hook (``moe_op._TPHooks``): decode_tp in place of the Down decode kernel and the
        all-reduce (appends to ``fused``); from DECODE_TP_PREQUANT_MIN_M rows on the slot-pair kernel, on rows it
        quantizes itself if the op passes the single-slot kernel's inputs. The shared expert's mixed decode takes its
        mixed Down (``_mixed``; with "ar" from DECODE_TP_DEFER_MIN_M rows on with deferred blocks) or, on rows the op
        quantized (shared "pair"), the slot-pair kernel with the shared expert's FP8 Down in one more wave
        (``_pq_mixed``). Labels: the kernels' symbols (``decode_tp.down_name`` / ``mixed_name``). ``dest``: decode_tp's
        ``DEST`` ("dp", ag_rs: the kernel writes only this rank's tokens' rows of the op's output, the reduce-scatter).
        """
        cfg, ws = self.cfg, self._ws
        limit = self._limit_of(M)
        H = cfg.model_dim

        def down(
            paired, mid, mid_scale, topk_ids, topk_weight, weights, output, *, shared
        ):
            cols = topk_ids.shape[1]
            tail = (output, M, ws.dtab, ws.parity, self._err, cfg.rank, limit)
            if shared == "mixed":
                launch = decode_tp.compile_down_decode_mixed_tp(
                    N=H,
                    K=weights.inter_padded,
                    KP=weights.shared_w2.shape[1],
                    TOPK=cols,
                    E=weights.experts,
                    WORLD=cfg.world_size,
                    DEST=dest,
                    DEFER=dest == "ar" and M >= DECODE_TP_DEFER_MIN_M,
                )
                moe_op._launch(
                    decode_tp.mixed_name(dest),
                    launch,
                    mid,
                    topk_ids,
                    topk_weight,
                    weights.w2,
                    weights.w2_delta,
                    weights.w2_scale,
                    weights.shared_w2,
                    weights.shared_w2_scale,
                    *tail,
                )
                fused.append(M)
                return
            if shared == "pair":
                launch = decode_tp.compile_down_decode_tp(
                    N=H,
                    K=weights.inter_padded,
                    TOPK=cols,
                    WAVES=moe_op._decode_waves(cols - 1, True) + 1,
                    WORLD=cfg.world_size,
                    PAIRED=True,
                    DEST=dest,
                    MIXED=(weights.experts, weights.shared_w2.shape[1]),
                )
                moe_op._launch(
                    decode_tp.down_name(dest, PAIRED=True, MIXED=True),
                    launch,
                    mid,
                    mid_scale,
                    topk_ids,
                    topk_weight,
                    weights.w2,
                    weights.w2_delta,
                    weights.w2_scale,
                    weights.shared_w2,
                    weights.shared_w2_scale,
                    *tail,
                )
                fused.append(M)
                return
            I = weights.inter_padded
            if not paired and M >= DECODE_TP_PREQUANT_MIN_M:
                mid, mid_scale = moe_op._quantize_decode(mid, M * cols, I)
                paired = True
            launch = decode_tp.compile_down_decode_tp(
                N=H,
                K=I,
                TOPK=cols,
                WAVES=moe_op._decode_waves(cols, paired),
                WORLD=cfg.world_size,
                PAIRED=paired,
                DEST=dest,
                K_REAL=moe_op._unpad_inter(weights),
            )
            moe_op._launch(
                decode_tp.down_name(dest, PAIRED=paired),
                launch,
                mid,
                mid_scale,
                topk_ids,
                topk_weight,
                weights.w2,
                weights.w2_delta,
                weights.w2_scale,
                *tail,
            )
            fused.append(M)

        return down

    def _width(self):
        """Columns of the routing (and of ``loc_ids``): the routed experts, then a shared expert's."""
        return self.cfg.topk + (1 if self._shared else 0)

    def _limit_of(self, key):
        """The ``limit`` launch argument of a batch's waits by its key in ``_seen`` (M; token chunks: (M, starts)):
        WAIT_S once this instance ran it fused, else FIRST_WAIT_S."""
        return _wait_limit(WAIT_S if key in self._seen else FIRST_WAIT_S)

    def _gather(self, M, spec, output, limit, starts=()):
        """The second kernel after a streamed Down (``down_tp.compile_tp_gather``, ``spec.gather_name()``): copy the
        rows the other ranks summed into ``output`` (``down_tp.OWN_HOME``: only wait until the owners have read this
        rank's partials); after the one-shot Downs of token chunks (``spec.OS``, chunk c from token ``starts[c]`` on):
        add the peer's pushed partials to this rank's (down_tp rule 12).
        """
        cfg, ws = self.cfg, self._ws
        if spec.OWNER == down_tp.OWN_HOME:
            tiles = cfg.world_size * -(-(M // cfg.world_size) // spec.TT)
        else:
            tiles = -(-M // spec.TT)
        items = spec.NSPLIT * tiles
        per_wg = GATHER_ITEMS if items >= GATHER_FROM else 1
        one_shot, extra = {}, ()
        if spec.OS:
            # The first tile of every later chunk (unused ones past the last tile), then the chunks.
            firsts = [s // spec.TT for s in starts[1:]]
            one_shot = {"OS": 1}
            extra = (
                *firsts,
                *[tiles] * (down_tp.MAX_CHUNKS - 1 - len(firsts)),
                len(starts),
            )
        gather = down_tp.compile_tp_gather(
            WORLD=cfg.world_size,
            H=cfg.model_dim,
            TT=spec.TT,
            NSPLIT=spec.NSPLIT,
            G=per_wg,
            OWNER=spec.OWNER,
            CW=spec.CW,
            **one_shot,
        )
        moe_op._launch(
            spec.gather_name(),
            gather,
            output,
            ws.tab3 if spec.OS else ws.tab2,
            ws.epoch2,
            ws.ctr,
            self._err,
            M,
            cfg.rank,
            ws.tpq,
            limit,
            -(-items // per_wg),
            *extra,
        )

    def _chunks(self, M, spec):
        """The token chunks of an ar batch (``ar.chunks``: TP2 shapes): (first token of every chunk, the one-shot
        ``spec``), or ((), ``spec``) if the batch takes the path without chunks (or not every rank has its SDMA queue,
        ``Workspace.sdma_table``). ``spec``: the batch's prefill Down_tp (``_prefill_spec``).
        """
        cfg, ws = self.cfg, self._ws
        entry = self._tune().ar.chunks
        if entry is None or M < entry.min_m or ws.sdma_table() is None:
            return (), spec
        starts = _chunk_starts(M, cfg.world_size * spec.TT, entry.fracs)
        spec = dataclasses.replace(spec, NY=0, NYT=0, OS=1, **entry.fields)
        return starts, spec

    def _prefill_spec(self, M, home_out=None):
        """The ``down_tp.DownTP`` of the prefill Down_tp of an M-row batch (``ar.prefill`` with ``ar.prefill_tune``;
        with ``home_out``, ``_dest``'s owners and ``dp.prefill_fields`` / ``dp.prefill_tune`` over them).
        """
        cfg, t = self.cfg, self._tune()
        dest, owners, _ = _dest(home_out)
        over = (
            {}
            if dest == "ar"
            else {
                **owners,
                **t.dp.prefill_fields,
                **(_by_batch(t.dp.prefill_tune, M) or {}),
            }
        )
        return _down_tp(
            cfg.world_size,
            cfg.model_dim,
            self._width(),
            M,
            t.ar.prefill,
            t.ar.prefill_tune,
            **over,
        )

    def _prefill(self, M, fused, home_out=None):
        """The ``prefill_down`` and ``prefill_chunks`` hooks (``moe_op._TPHooks``): the prefill Down with the cross-rank
        sum streamed out of it (down_tp), then ``a8w4_down_tp_gather`` copying the other ranks' rows (appends to
        ``fused``). ``home_out`` (ag_rs, [M / world_size, H], ``_dest``): the owners are the tokens' home ranks and
        store the sums of their own tokens there only (``down_tp.OWN_HOME``, ``AG`` = 0; ``a8w4_down_tp_wait_rs`` only
        waits), the reduce-scatter. In token chunks (ar, ``ar.chunks``; ``prefill_chunks`` (starts, desc), else None):
        one one-shot Down per chunk (``DownTP.OS``), then ``a8w4_down_tp_pair_sum`` summing both ranks' partials
        (``compile_tp_gather(OS=1)``). Labels: the kernels' symbols (``DownTP.down_name`` / ``gather_name``).
        """
        cfg, ws = self.cfg, self._ws
        dest, _, target = _dest(home_out)
        spec = self._prefill_spec(M, home_out)
        starts = ()
        if dest == "ar":
            starts, spec = self._chunks(M, spec)
        key = (M, starts) if starts else M
        limit = self._limit_of(key)
        tab = ws.tab3 if starts else ws.tab2

        def down(
            mid,
            mid_scale,
            routing,
            loc_ids,
            routes,
            output,
            weights,
            grid,
            *,
            topk,
            block_m,
            xcd_chunk,
            c=0,
        ):
            launch = down_tp.compile_down_tp(
                N=cfg.model_dim,
                K=weights.inter_padded,
                TOPK=topk,
                BLOCK_TILE_SIZE_M=block_m,
                E=weights.experts,
                # The prefill Down's activation staging rule (moe_op._prefill_two_pass) at this hidden split.
                TWO_PASS=moe_op._prefill_two_pass(
                    M, topk, weights.experts, block_m, spec.NSPLIT
                ),
                XCD_CHUNK=xcd_chunk,
                tp=spec,
            )
            dst = target(output)
            moe_op._launch(
                spec.down_name("prefill", block_m),
                launch,
                mid,
                weights.w2,
                weights.w2_delta,
                routes,
                *routing,
                weights.w2_scale,
                mid_scale,
                loc_ids,
                dst,
                ws.ctr,
                tab,
                ws.epoch2,
                self._err,
                M,
                cfg.rank,
                ws.tpq,
                limit,
                grid,
            )
            if c < len(starts) - 1:
                return
            self._gather(M, spec, dst, limit, starts)
            fused.append(M)
            if starts:
                self._seen.add(key)

        if not starts:
            return down, None
        return down, (starts, functools.partial(self._chunk_desc, M, starts))

    def _chunk_desc(self, M, starts, grid):
        """The chunk descriptors of ``moe_op._TPHooks.prefill_chunks`` for a call of ``grid`` sorted blocks
        (int32 [chunks, ``chunks_a8w4.desc_row_words(grid)``], ``a8w4/chunks_a8w4.py``; cached per batch size,
        split and grid; the host sets the tokens and indices, the sort's block lists the rest).
        """
        desc = self._chunk_descs.get((M, starts, grid))
        if desc is None:
            words = chunks_a8w4.desc_row_words(grid)
            desc = torch.zeros(
                (len(starts), words), dtype=torch.int32, device=self.device
            )
            for c, (lo, hi) in enumerate(zip(starts, (*starts[1:], M))):
                desc[c, 1].fill_(lo)
                desc[c, 2].fill_(hi)
                desc[c, 3].fill_(c)
            self._chunk_descs[(M, starts, grid)] = desc
        return desc

    def _stream_routes(self):
        """``moe_op._TPHooks.stream_routes`` of this layer (``STREAM_ROUTES_MIN_I``)."""
        return self._weights.inter_padded >= STREAM_ROUTES_MIN_I

    def _stream_pipe(self):
        """``moe_op._TPHooks.stream_pipe`` of this layer (``stream_pipe``)."""
        return self._tune().stream_pipe

    def _stream_slim(self):
        """``moe_op._TPHooks.stream_slim`` of this layer (``stream_slim``)."""
        return self._tune().stream_slim

    def _stream_down(self, M, fused, home_out=None):
        """The ``stream_down`` hook (``moe_op._TPHooks``): the streaming Down kernel with the cross-rank sum
        streamed out of it (down_tp, four waves of 8 row blocks), then ``a8w4_down_tp_gather`` copying
        the other ranks' rows (appends to ``fused``; labels ``DownTP.down_name`` / ``gather_name``); None if the batch
        does not stream (``ar.stream``) and with ``home_out`` (``_dest`` "dp", ag_rs: the stream path ends in
        tp_reduce, ``_reducer``).
        """
        cfg, ws = self.cfg, self._ws
        world, H, width = cfg.world_size, cfg.model_dim, self._width()
        if (
            _dest(home_out)[0] == "dp"
            or _down_tp(world, H, width, M, self._tune().ar.stream) is None
        ):
            return None
        limit = self._limit_of(M)

        def down(
            mid,
            mid_scale,
            routing,
            loc_ids,
            routes,
            output,
            weights,
            block_m,
            task_num,
            *,
            topk,
        ):
            K = weights.inter_padded
            # The atomic Down (no routes buffer) adds the routes onto output: the owners read its rows (COPY).
            atomic = routes is None
            tp = _down_tp(world, H, width, M, self._tune().ar.stream, COPY=int(atomic))
            launch = down_tp.compile_down_stream_tp(
                N=H,
                K=K,
                TOPK=topk,
                BLOCK_M=block_m,
                E=weights.experts,
                **_stream_down_tp_params(H, K, block_m, self._stream_slim()),
                tp=tp,
                PIPE=self._stream_pipe(),
                K_REAL=moe_op._unpad_inter(weights),
            )
            moe_op._launch(
                tp.down_name("stream", block_m),
                launch,
                mid,
                weights.w2,
                weights.w2_delta,
                output if atomic else routes,
                *routing,
                weights.w2_scale,
                mid_scale,
                M,
                task_num,
                loc_ids,
                output,
                ws.ctr,
                ws.tab2,
                ws.epoch2,
                self._err,
                cfg.rank,
                ws.tpq,
                limit,
            )
            self._gather(M, tp, output, limit)
            fused.append(M)

        return down

    def _reducer(self, M, fused, home_out=None):
        """The ``reduce`` hook (``moe_op._TPHooks``): tp_reduce in place of the op's last reduction (appends to
        ``fused``; label ``tp_reduce.reduce_name``). ``home_out``: as ``_prefill``'s (``_dest``: ``OWN_HOME``,
        ``AG`` = 0; the kernel names end in ``_rs``).
        """
        cfg, ws = self.cfg, self._ws
        world = cfg.world_size
        tt = layer_workspace.tile_tokens(M, cfg.model_dim)
        limit = self._limit_of(M)
        dest, over, target = _dest(home_out)
        tiles = -(-M // tt) if dest == "ar" else world * -(-(M // world) // tt)

        def reduce(output, loc_ids, routes):
            topk = 0 if loc_ids is None else loc_ids.shape[1]
            launch = tp_reduce.compile_tp_reduce(
                WORLD=world, H=cfg.model_dim, TOPK=topk, TT=tt, **over
            )
            moe_op._launch(
                tp_reduce.reduce_name(topk, dest),
                launch,
                ws.epoch if loc_ids is None else loc_ids,
                output if routes is None else routes,
                target(output),
                ws.tab,
                ws.epoch,
                self._err,
                M,
                cfg.rank,
                ws.slots,
                limit,
                tiles,
            )
            fused.append(M)

        return reduce

    def prepare(
        self,
        local_tokens,
        tail: bool = False,
        tail_bf16: bool = False,
        warmup: bool = True,
    ) -> None:
        """Collective: compile and run once every kernel of the batches of these local token counts (ar: every
        replicated batch M with ceil(M / world_size) in ``local_tokens``; ag_rs: every M_r in ``local_tokens``), so
        that serving and CUDA graph capture compile nothing; then check every rank's watchdog: on a timeout
        ``reset()`` and retry once, else raise.
        """
        if tail or tail_bf16:
            raise ValueError("MegaMoeTPGfx942: no fused tail (gfx950 ag_rs only)")
        if not warmup:
            return
        cfg = self.cfg
        ts = [local_tokens] if isinstance(local_tokens, int) else list(local_tokens)
        tp = cfg.world_size
        if cfg.comm_mode == "ag_rs":
            # this rank's rows of the warm-up batch of tp * t rows
            batches = [(cfg.rank * t, t) for t in sorted({t for t in ts if t > 0})]
        else:
            batches = [
                (0, m)
                for m in sorted(
                    {
                        m
                        for t in ts
                        for m in range((t - 1) * tp + 1, t * tp + 1)
                        if m > 0
                    }
                )
            ]
        for _ in range(2):
            for start, m in batches:
                self.forward(*self._balanced_batch(start, m))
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
        return self.cfg.max_local_tokens

    def tail_ok(self, local_tokens: int) -> bool:
        """forward(tail=...) runs for this local token count: never (no fused tail)."""
        return False

    # -- errors / lifetime --------------------------------------------------------------------------------------
    def error_flag(self) -> torch.Tensor:
        """Sticky watchdog bits (nonzero: a wait of a fused launch gave up; ``tp_reduce.ERR_TIMEOUT`` = 1,
        ``decode_tp.ERR_TIMEOUT`` = 2, ``sum_tp.ERR_TIMEOUT`` = 4, ``quant_ag_tp.ERR_TIMEOUT`` = 8) as a device tensor
        (no sync).
        """
        return self._err

    def poll_errors(self) -> int:
        """Nonzero if a wait inside a fused launch gave up (a peer never arrived); synchronizes."""
        return int(self._err.item())

    def check_errors(self) -> None:
        """Raise RuntimeError (and clear) if a wait gave up since the last check."""
        bits = self.poll_errors()
        if bits:
            self.clear_errors()
            raise RuntimeError(
                f"MegaMoeTPGfx942: a wait on a peer gave up (error bits {bits:#x}): outputs since the last check "
                "are invalid; reset() (collective) before the next forward"
            )

    def clear_errors(self) -> None:
        self._err.zero_()

    def reset(self) -> None:
        """Collective: restart the cross-rank state (after a timeout / desync) and clear this instance's errors."""
        if self._ws is not None:
            self._ws.reset()
        self.clear_errors()

    def close(self) -> None:
        """Collective: release the weights and this instance's share of the fused sum's buffers and of the
        communicator (unusable afterwards)."""
        self._weights = None
        if self._ws is not None:
            layer_workspace.release(self._ws_key)
            self._ws = None
        if self._comm is not None:
            layer_comm.release(self._comm_key)
            self._comm = None
