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
    stream,
)
from .kernels.mega_moe_tp_gfx942.prefill import compile_a8w4_gemm1, compile_a8w4_gemm2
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
    whole_shared,
)
from .kernels.moe_gemm_2stage.gfx9_fp8.common import _TORCH_TO_FX
from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg
from .mega_moe_tp import MegaMoeTPConfig

__all__ = ["MegaMoeTPConfig", "MegaMoeTPGfx942", "mega_moe_tp_gfx942_supported"]

COMM_MODES = ("ar", "ag_rs")
# Wait bounds of the fused kernels in seconds: every forward, and an instance's first forward of a batch size.
WAIT_S = 10.0
FIRST_WAIT_S = 300.0
_TIMER_HZ = 100e6  # s_memrealtime on gfx942

# Dispatch and kernel options (README 3.1, kernels.md 1.4 and section 3); tuned for the layers of MODELS only.
FUSED_MIN_BYTES = {2: 2 << 20, 4: 1 << 20, 8: 1 << 20}
DECODE_TP_PREQUANT_MIN_M = 3
DECODE_SHARED_MIXED_TP_MAX_WORK = 10368
STREAM_ROUTES_MIN_I = 512
STREAM_MAX_ROWS = 44
STREAM_BM32_ROWS = 28
STREAM_DOWN_PREFETCH = 4
STREAM_DOWN_PREFETCH_SMALL = 2
STREAM_DOWN_W_AUX = 0
STREAM_DOWN_W_AUX_H5120 = 2
STREAM_GATEUP_SYNC = 2
STREAM_GATEUP_PREFETCH = 5
STREAM_GATEUP_W_AUX = 2
STREAM_GATEUP_SHARED_WAVES = {16: 7, 32: 5, 64: 4}
STREAM_SHARED_SPREAD = 0  # fused shared blocks' launch order: 0 first, 1 interleaved, 2 last
STREAM_SHARED_NT_MAX_BLOCKS = 8  # fused shared weight loads non-temporal up to this many shared blocks, else cached
STREAM_SHARED_XCD = True  # fused shared blocks' Gate/Up launches taken XCD by XCD (tune.xcds): slices share an L2
STREAM_SHARED_XCD_DOWN = True  # the same for the fused shared blocks of the Down (not Down_tp)
STREAM_TP_XCD = True  # tune.dp_stream_xcd_chunk also for the streamed Down_tp's compute workgroups
STREAM_GATEUP_ACT_BYTES_H5120 = 16
GATEUP_XCD_CHUNK_H5120 = 1
DOWN_XCD_CHUNK_H5120 = 4
XCD_MIN_ROUTES_H5120 = 16384
GATEUP_PERSIST_MIN_ROUTES = 65536
GATEUP_FEW_WAVES_MIN_E = 256
GATEUP_FEW_WAVES_MIN_ROUTES = 98304
GATHER_ITEMS = 4
GATHER_FROM = 2048
SHARED_GEMM_CHUNK_BYTES = 40960 * 5120
SHARED_MID_WAVE_ROW_MAX_M = 512
# M5 (kernels.md 3.5 E): the ag_rs prefill tier's H-split Down (tune.dp_hsplit): down_lm row tiles of 64 HSPLIT_P
# rows over K = world x I and this rank's H / world columns, the mid all-gather's rows of HSPLIT_ROWB bytes (I FP8 +
# the row's f32 scale of this rank's quarter) in SDMA chunks of HSPLIT_CHB sorted blocks.
HSPLIT_P = ((16384, 2), (None, 4))
HSPLIT_ROWB = 592
HSPLIT_CHB = 64
# Column blocks (of 256 columns) of the Down's launches by the batch's rows: a group's push runs under the next's C,
# the last group's push is the tail (one launch less beats a smaller first group: L8 e1).
HSPLIT_GROUPS = ((None, (4, 1)),)
HSPLIT_XCD_CH = 40  # down_lm's XCD_CH
# Whole rounds (L8): the last group (one column block) keeps whole rounds of the CUs' workgroups, its other tiles' items
# appended to the group before (down_lm TRIM / EXTRA), both with XCD_CH = CUs per XCD (an XCD's chunks whole rounds).
HSPLIT_BALANCE = True
# The deterministic sort (the H-split's) as two launches: each sorting workgroup counts its own pieces' routes, then
# the sort sums those counts instead of every workgroup counting every route (L8: 4096 / 8192 sort 55 / 219 -> 27 /
# 153 us in the layer).
DET_SORT_SPLIT = True
# M6 (kernels.md 3.5 E): the H-split's mid quantized per 1 x 128 group of each rank's I slice ([128] x 4 + [64] for I
# 576) -- the Gate/Up quantizes in its epilogue (prefill G128: no BF16 mid, no second pass) into 64-row blocks of
# 64 x (I + 4 groups) bytes, down_lm G128 (GBLOCK) merges the group scales in its K loop over w2h reordered by K group,
# route_sum's rscale 1; HSPLIT_G128_DOWN: down_lm's options by batch. False: M5's per-row quantization (row_quant_fp8's,
# bitwise M20's mid); set_weights builds the w2h order of the setting then (HSPLIT_BOTH: both, for A/B runs).
HSPLIT_G128 = True
HSPLIT_BOTH = False
HSPLIT_G128_DOWN = ((16384, {"SX2": 1, "CPRIO": 0}), (None, {"PF": 1, "EPI_NEXT": 0, "SX2": 1, "CPRIO": 0}))
# The G128 Gate/Up as gateup_lm (kernels.md 3.2 E): row tiles of 2 sorted blocks x 128-column groups in sorted order,
# the same landing and chunk counts (ag_send NB: the groups of a block); XCD chunks of HSPLIT_GU_XCD_CH items.
HSPLIT_GU_LM = True
HSPLIT_GU_XCD_CH = 40
# M8 (kernels.md 3.1 A): the H-split batches' x all-gathered by SDMA (midag.compile_x_send on the mid all-gather's
# queues, chunks of HSPLIT_XAG_ROWS rows) instead of quant_ag's CU stores: this rank's rows quantized first, quant_ag
# sends only their scales and routing (HEAD 0, on HSPLIT_XAG_WGS workgroups). 1: the Gate/Up after every peer's rows
# landed (compile_x_wait); 2 (gateup_lm): the rows sent by their least routed expert (compile_x_order), the Gate/Up
# from the sort on, each item once its expert's rows landed (gateup_lm XRDY). 0: quant_ag sends the rows.
HSPLIT_XAG = 2
HSPLIT_XAG_ROWS = 768
HSPLIT_XAG_WGS = 64
# L36 (kernels.md 3.6 B): the H-split's shared-local Down GEMM issued once lm_tiles completed (an event: it dispatches
# with Down C0, not between the Gate/Up and C0) and the wait for the chain before Y, the only kernel reading its rows.
# False: M7's (the GEMM after its mid, the wait before the Down loop).
HSPLIT_SH_LATE = True
# M8 (kernels.md 3.5 E2): the stream tier's H-split (tune.dp_stream_hsplit; HSPLIT_G128: its Gate/Up quantizes the
# mid per 1 x 128 group of the rank's I slice, its Down H reads w2h): the mid all-gather's SDMA chunks of that many
# sorted blocks (a FENCE a chunk serializes its queue), and the H-split Down's (waves, 16-row column blocks a wave,
# weight loads in flight a wave), by block rows (16: a w2h_only ag_rs layer's smallest stream batches only).
STREAM_HSPLIT_CHB = {16: 32, 32: 32, 64: 32}
STREAM_HSPLIT_DOWN = {16: (4, 2, 4), 32: (4, 2, 4), 64: (8, 2, 8)}
# M21 (kernels.md 3.5 E3): a w2h_only layer's ar stream tier as the H-split -- the Gate/Up's FP8 mid (row scales of
# its I slice, row_quant_fp8's bits) by route into every rank's landing by CU stores, the Down H's (waves, 16-row column
# blocks a wave, weight loads in flight a wave) by block rows (by batch: _by_batch), the exit concatenating the ranks'
# columns. Blocks of 32 up to M 136: 64 columns a wave (half the workgroups read each landing row; graph / eager 1-1.5%
# faster at M 80-136, 0.5-1% slower at 256-512).
STREAM_HSPLIT_AR_DOWN = {16: (4, 2, 4), 32: ((136, (4, 4, 4)), (None, (4, 2, 4))), 64: (8, 2, 8)}


def _g128_order(world, iq):
    # down_lm G128's K order in 64-K units: each quarter's full 128-K groups, then the quarters' 64-K tails
    nf, q64 = iq // 128, iq // 64
    order = [q * q64 + 2 * j + h for q in range(world) for j in range(nf) for h in range(2)]
    return order + [q * q64 + 2 * nf for q in range(world)]


# The kernels address activations, the intermediate and its quantization with 32-bit byte offsets.
_MAX_BYTES = 1 << 31


@dataclasses.dataclass(frozen=True)
class LayerTune:
    """A model layer's dispatch tuning (``ModelLayer.tune``): a field given as pairs (largest batch or None, value)
    takes the first one M fits."""

    decode_max_m: int  # at most decode.MAX_M
    prefill: object  # Down_tp fields (_down_fields); ag_rs: dp_prefill's over them
    # ar inside CUDA graph capture (and prepare()'s warm-up of those batches): the decode tier up to this M instead
    # (at most decode_max_m; None: decode_max_m); the stream tier past it (kernels.md 1.4).
    decode_max_m_graph: int | None = None
    # The same for a w2h_only layer (its decode and stream tiers read w2h; None: decode_max_m_graph).
    decode_w2h_max_m_graph: int | None = None
    stream: object = None  # the ar stream tier's Down_tp fields (None: none)
    dp_prefill: object = dataclasses.field(default_factory=dict)
    mid_max_m: int = 0  # ar: moesum_lamport up to this M
    stream_max_rows: int = STREAM_MAX_ROWS
    stream_bm_rows: tuple = (12, STREAM_BM32_ROWS)  # routes per expert up to which the stream sorts by 16 / 32 rows
    stream_slim: bool = False
    decode_mixed_max_work: int = DECODE_SHARED_MIXED_TP_MAX_WORK  # M * topk * I
    dp_stream_max_rows: int | None = None  # ag_rs (None: stream_max_rows)
    dp_stream_bm_rows: tuple | None = None  # ag_rs (None: stream_bm_rows)
    decode_w_aux: tuple = (0, 0)  # cache policy bits of the decode Gate/Up's and mixed Down's weight loads
    xcds: int = common.XCDS  # the device's XCDs the prefill / streamed Down_tp kernels deal work to
    w2_w16: bool = False  # w2 in the 16-byte layout of common.py (Pro's Down)
    w1_w16: bool = False  # w1 in that layout (the Gate/Up of Pro and DeepSeek-V4.1)
    # (block rows, waves per EU) of the stream Gate/Up with the fused shared expert where STREAM_GATEUP_SHARED_WAVES
    # does not fit (DeepSeek-V4.1's 16-byte block 16: 7 waves spill).
    stream_gateup_waves: tuple = ()
    # ag_rs prefill tier's Down_tp path, by the batch's rows: the persistent Gate/Up (None: _gateup_persist's rule).
    dp_gateup_persist: object = None
    # The 4-wave (non-persistent) Gate/Up's XCD chunk of sorted blocks, H >= 5120 (None: GATEUP_XCD_CHUNK_H5120).
    gateup_xcd_chunk: object = None
    # ag_rs prefill tier's Down_tp: a sorted block with at most 16 valid rows computes 16 (else 32 or 64; Q16).
    dp_down_q16: bool = False
    dp_shared_local: bool = False  # ag_rs prefill: the shared expert whole, own rows
    # ag_rs prefill with dp_shared_local, by the batch's rows (W * M_r): this rank's rows quantized once, before the
    # entry (quant_ag PREQ), for both the entry and the shared chain.
    dp_shared_preq: object = False
    dp_entry_wgs: object = 0  # ag_rs past decode, by the batch's rows: DIRECT quant_ag on <= this many WGs
    # ag_rs stream tier with the fused shared expert and a DIRECT entry, by the batch's rows: the sort in the entry's
    # launch (stream.compile_stream_prep ENTRY: the routes pushed first, sorted while the rows go out; on
    # dp_stream_hsplit's batches their deterministic sort, DET + CSTART).
    dp_entry_sort: object = False
    # ag_rs decode tier (a shared expert): the entry fused into the Gate/Up, no quant_ag (pairs by batch: _by_batch)
    dp_decode_ag: object = False
    # ar decode tier with the mixed Down (a shared expert, 16-byte w1, 8-byte w2), by the batch's rows: the whole layer
    # in one kernel (decode.compile_decode_fused) whose workgroups take that many Gate/Up tasks (1 / 2; False: the two
    # kernels).
    decode_fused: object = False
    # A w2h_only layer's (MegaMoeTPGfx942(w2h_only=True)) decode tier, by the batch's rows: the whole layer in one
    # kernel on the H-split w2 (decode.compile_decode_fused_h; ag_rs: its "dp" variant) whose workgroups take that many
    # Gate/Up tasks (1 / 2); False: no w2h_only layer.
    decode_w2h: object = False
    # A w2h_only ar layer's decode tier, by the batch's rows: that kernel's Down decodes its w2h before its mid rows
    # arrive (compile_decode_fused_h PRE).
    decode_w2h_pre: object = False
    # A w2h_only ag_rs layer's decode tier, by the batch's rows: the entry fused into that kernel (AG), else quant_ag
    # first (PREQUANT).
    dp_decode_w2h_ag: object = False
    shared_in_downtp_min_m: int = 0  # ar prefill from this M (0: never): the folded shared Down as Down_tp's C_s
    # The stream tier's shared expert as blocks of the routed kernels, by the batch's rows (ag_rs: W * M_r, as ar:
    # the ranks' rows stay bitwise the ar layer's).
    stream_fused_shared: object = False
    # ag_rs stream tier with the fused shared expert, by the batch's rows: None, or the entry's row all-gather fused
    # into the Gate/Up but for the rows' first that many 1024-byte chunks (quant_ag HEAD sends those, the scales and
    # the routing).
    dp_stream_ag: object = None
    # ag_rs stream tier past FUSED_MIN_BYTES, by the batch's rows: the cross-rank sum streamed in the Down (Down_tp,
    # OWN_HOME; a dict: more DownTP fields over stream's) instead of Down -> reduce_flag (None / False).
    dp_stream_tp: object = None
    # ag_rs stream tier, by the batch's rows: the routed blocks of the stream Gate/Up and Down (the streamed Down_tp's
    # compute workgroups too: STREAM_TP_XCD) in XCD chunks of that many sorted blocks, a chunk's channel groups on one
    # XCD, so that an expert's blocks share an L2 (0: launch order).
    dp_stream_xcd_chunk: object = 0
    # ag_rs stream tier with the fused shared expert, by the batch's rows: the Gate/Up quantizes its mid itself (FP8 +
    # row scale, row_quant_fp8's bits; the channel-group workgroups of a sorted block share the rows' abs-max), no
    # f32 mid round trip and no row_quant_fp8.
    dp_stream_qout: object = False
    # ag_rs prefill tier with dp_shared_local, by the batch's rows: the H-split Down (M5, _prefill_hsplit) instead of
    # Down_tp: the Gate/Up's FP8 mid by sorted row all-gathered by SDMA while it runs, every rank the whole K of its
    # H / world columns, its route sums pushed to the tokens' home ranks (w2 exchanged once, _hsplit_weights, by a
    # layer whose world x max_local_tokens reaches an open tier; the landing built by the first such batch).
    dp_hsplit: object = False
    # ag_rs prefill tier with dp_shared_local, Down_tp batches from this many rows (0: none): x all-gathered by SDMA as
    # the H-split's (HSPLIT_XAG 1: the Gate/Up after every peer's rows landed).
    dp_xag_min_m: int = 0
    # ag_rs stream tier with dp_stream_qout, by the batch's rows: the H-split (kernels.md 3.5 E2): the Gate/Up's FP8 mid
    # all-gathered by SDMA while it runs, every rank the whole K of its H / world columns, the route sums pushed to the
    # tokens' home ranks (w2 exchanged once, _hsplit_weights, by a layer reaching an open tier; its landing built by
    # the first such batch). Tied to dp_hsplit's 32-bit check (_hsplit_ok).
    dp_stream_hsplit: object = False
    # ag_rs: the stream tier's routes per expert at most on dp_stream_hsplit's batches (None: as the others'): their
    # Down is the H-split's, not capped by _stream_max_rows (the TP stream Down's); a layer without the H-split keeps
    # the others' bound.
    dp_stream_hsplit_max_rows: int | None = None
    # A w2h_only ag_rs layer: the stream tier's routes per expert at most, every stream batch on the H-split (None:
    # dp_stream_hsplit_max_rows); past it the prefill H-split, whatever dp_hsplit says.
    dp_w2h_stream_max_rows: int | None = None
    # A w2h_only ag_rs layer's stream tier, by the batch's rows: its H-split's deterministic sort in the entry's launch
    # (dp_entry_sort there).
    dp_w2h_entry_sort: object = False


def _down_fields(NSPLIT, NX, NY, TT, **fields):
    # A Down_tp's DownTP fields but WORLD, H and TOPK.
    return {"NSPLIT": NSPLIT, "NX": NX, "NY": NY, "TT": TT, **fields}


_STREAM_TIER_TP = _down_fields(5, 16, 8, 8, UX=1, NXT=128, NYT=64)
_PREFILL_TP4 = _down_fields(5, 64, 32, 8, UX=1, XS=1)
_PREFILL_TP4_LARGE = _down_fields(
    4, 64, 32, 8, UX=1, XS=1, CW=(2, 1, 1, 1), ROUTE_AUX=down_tp.SYS_NT
)
_HOME_OWNERS = {"OWNER": common.OWN_HOME}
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
    runs it by comm mode (empty: unknown) and its tuning."""

    name: str
    world: int
    hidden: int
    experts: int
    topk: int
    inter: int
    shared: bool
    modes: tuple
    serving: dict
    tune: LayerTune

    @property
    def shape(self):
        """(world_size, model_dim, experts, topk, inter_dim, a shared expert)."""
        return (self.world, self.hidden, self.experts, self.topk, self.inter, self.shared)


# The model layers (README 1), supported in their comm modes at any batch within max_local_tokens; any other layer is
# rejected. The rows of one (world_size, model_dim) share a workspace (host.Workspace). serving, what sglang runs:
# DeepSeek-V4.1-Flash on 8x MI325X as two 4-GPU instances (luocheng25/sglang deepseek_v4.1_mi325, scheme C; both
# layers w2h_only), prefill (attention CP4) on the ag_rs layer, decode (attention TP4) on an ar layer on its weights
# (weights_from); the deployment of its MTP layer and of DeepSeek-V4-Pro is unknown.
MODELS = (
    # Fitted on 4x MI300X (kernels.md 1.4); column blocks of 512 (H 5120 = 10 x 512).
    ModelLayer("DeepSeek-V4.1-Flash TP4", 4, 5120, 384, 6, 576, True, ("ar", "ag_rs"), serving={
        "ar": Serving(max_local_tokens=256, max_m=256, graph_max_m=136),
        "ag_rs": Serving(max_local_tokens=8192, max_m=4096),
    }, tune=LayerTune(
        decode_max_m=16,
        # In CUDA graph capture the stream tier from M 10, as a w2h_only layer's (kernels.md 1.4: inside a decode step,
        # between an attention stand-in and its all-reduce, the MoE at M 10 / 11 / 12 takes 0.93 / 0.89 / 0.88 of the
        # decode tier's time; at M 9 0.97, but 1.06 on a flushed cache); eagerly decode up to 16: its host issue is half
        # the stream tier's (back to back M13 1.2-1.3x).
        decode_max_m_graph=9,
        # w2h_only: its stream tier (the H-split) from M 10 in capture (same window against its decode tier, graph 4
        # calls back to back / aligned / cold: M9 0.955 / 0.973 / 1.033, M10 0.890 / 0.901 / 0.967, M12 0.867 / 0.943 /
        # 0.983).
        decode_w2h_max_m_graph=9,
        prefill=(
            (8192, _down_fields(10, 32, 16, 4, GX=8, GY=4, AX=4, AY=8)),
            (None, _down_fields(10, 32, 16, 4, GX=8, GY=4)),
        ),
        stream=_down_fields(10, 16, 8, 8, NXT=128, NYT=64),
        dp_prefill=(
            (8192, {"XS": 1, "NSPLIT": 10, "NXT": 64, "NYT": 32}),
            (None, {"XS": 1, "NSPLIT": 10, "NX": 64, "NY": 32}),
        ),
        mid_max_m=512,
        stream_bm_rows=(1, 13),
        stream_slim=True,
        decode_mixed_max_work=16 * 6 * 576,
        dp_stream_bm_rows=(1, 25),
        decode_w_aux=(2, 2),
        xcds=8,
        w1_w16=True,
        stream_gateup_waves=((16, 6),),
        # The persistent 16-byte Gate/Up on Down_tp's batches from M_r 1696 (W * M_r > 6780), which only a layer without
        # the H-split reaches (dp_hsplit's batches start at M_r 1409): the 4-wave one is not slower anywhere in M_r
        # 1249-2048 (uniform and Zipf 0.7 routing: bench 0.953-0.999, back to back 0.973-1.015 of it), so the bound is
        # not a crossover; past 2048 unmeasured (kernels.md 1.4).
        dp_gateup_persist=((6780, False), (None, True)),
        # 4 blocks an XCD chunk: an expert's 2nd block shares the XCD's L2 with its 1st (1024: W reads 2.02 -> 1.81 GB)
        gateup_xcd_chunk=4,
        # Down_tp: 16-row tiles for blocks of <= 16 valid rows (M_r 1024 / 2048: back to back 0.995, energy 0.996)
        dp_down_q16=True,
        dp_shared_local=True,
        dp_shared_preq=((8192, True), (16384, False), (None, True)),
        # The stream tier's entry on 64 WGs (no side-stream shared there; quantizing this rank's rows, not XGMI, bounds
        # it: L40 same window against 16, M_r 128 / 256 / 401 / 512 / 704 bench 0.997 / 0.994 / 0.992 / 0.991 / 0.992,
        # back to back 0.998 / 0.996 / 0.988 / 0.993 / 0.995); 16 past it, the CUs left to the side-stream shared (the
        # SDMA x entry of dp_xag_min_m takes HSPLIT_XAG_WGS).
        dp_entry_wgs=((3456, 64), (None, 16)),
        # The stream tier's sort in its entry's launch, off the critical path, M_r 16-864 (L40 same window against
        # A71, 4 rounds, M_r 16-512: bench 0.977-0.994, back to back and energy 0.976-0.995; M_r 8 back to back is host
        # bound and bimodal); from M_r 256 the H-split's deterministic sort (DET + CSTART) in it (L43).
        dp_entry_sort=((60, False), (3456, True), (None, False)),
        shared_in_downtp_min_m=8192,
        dp_decode_ag=((8, True), (None, False)),
        decode_fused=((1, False), (3, 1), (6, 2), (None, False)),
        # w2h_only: one Gate/Up task a workgroup up to M 2 and past 8, two at M 3-8 (graph, same window against the
        # default layer: kernels.md 3.2 A).
        decode_w2h=((2, 1), (8, 2), (None, 1)),
        # w2h_only ar: the Down's weights decoded before its mid rows arrive, at M 1 only (in a decode step's context
        # its MoE 1.056 -> 1.030 of the default layer's; slower at M 2-8: kernels.md 3.2 A).
        decode_w2h_pre=((1, True), (None, False)),
        dp_decode_w2h_ag=True,
        stream_fused_shared=True,
        dp_stream_ag=((1600, None), (None, 1)),
        # The stream tier's cross-rank sum in its Down from M_r 401 (block 64; L21 same window against Down ->
        # reduce_flag: M_r 448 / 512 / 640 bench 0.953 / 0.926 / 0.917, back to back 0.982 / 0.981 / 0.976, energy
        # 0.984 / 0.975 / 0.974; M_r 256 / 384 not faster: 1.017 / 0.975 bench, 1.031 / 0.998 back to back).
        dp_stream_tp=((1600, None), (None, {"NSPLIT": 5, "TT": 4, "NX": 32, "NY": 16, "NXT": 128, "NYT": 64})),
        # The stream tier's routed blocks in XCD chunks of 4 from M_r 65 (W * M_r > 256; L26 same window, skewed
        # routing: Zipf 0.7 M_r 256 / 512 bench 0.979 / 0.981, back to back 0.975 / 0.973, energy 0.974 / 0.968;
        # uniform M_r 128-512 bench 0.996-1.001, back to back 0.987-0.993; M_r 64 back to back 1.007: off).
        dp_stream_xcd_chunk=((256, 0), (None, 4)),
        # The stream tier's mid quantized in its Gate/Up (kernels.md 3.2 B; FP8 and scales row_quant_fp8's bits; same
        # window against M7, M_r 8-512: bench 0.998-1.004, back to back M_r 128 / 256 / 512 0.992 / 0.983 / 0.989,
        # energy 0.986 / 0.972 / 0.980).
        dp_stream_qout=True,
        # The stream tier's H-split (kernels.md 3.5 E2) from M_r 256 (same window against the TP stream path, M_r
        # 400 / 401 / 512 / 704: bench 0.962 / 0.966 / 0.969 / 0.977, back to back 0.966 / 0.964 / 0.968 / 0.952, dynamic
        # energy -14.3 / -13.5 / -6.8 / -7.6 uJ a token; M_r 256 against A71: bench 0.967, back to back 0.988; M_r 128
        # slower: 1.02-1.04 / 1.02-1.03).
        dp_stream_hsplit=((1020, False), (None, True)),
        # The stream tier's H-split up to R 54 (M_r 864; R 44, M_r 704, on a layer without it): past it Down_tp with
        # the SDMA x is faster (kernels.md 1.4).
        dp_stream_hsplit_max_rows=54,
        # A w2h_only layer's up to R 70 (M_r 1120), its entry past M_r 864 as at 864: against the prefill H-split, the
        # faster one at M_r 1024 (uniform / Zipf 0.7) and 1152 (Zipf 0.7), the slower one at 1088 / 1152 (uniform)
        # (kernels.md 1.4).
        dp_w2h_stream_max_rows=70,
        # Its sort in the entry's launch from M_r 5 (same window against the separate sort, M_r 5 / 8 / 12 / 15: bench
        # uniform 0.968 / 0.976 / 0.981 / 0.978, Zipf 0.7 0.960 / 0.968 / 0.972 / 0.976; back to back 0.95-0.96 at M_r
        # 5 / 8, within its noise at 12 / 15).
        dp_w2h_entry_sort=True,
        # The H-split from M_r 1409 (M 5636): the worst losses under uniform and Zipf 0.7 routing about even (user
        # 12-13, kernels.md 1.4): uniform, Down_tp below it at worst at M_r 1408 (bench 7.5%, back to back 3.3% slower
        # than the H-split); Zipf 0.7, the H-split from it at worst near M_r 1409-1440 (slower by 4.4% bench, 9.3% back
        # to back).
        dp_hsplit=((5632, False), (None, True)),
        # Every Down_tp batch's x all-gathered by SDMA (M_r 768-992: bench 0.960-0.965, back to back 0.950-0.964).
        dp_xag_min_m=1,
    )),
    # Its MTP layer (fitted on MI308X): stream_max_rows 32 sends M >= 1366 (4096 routes) to the prefill tier.
    ModelLayer("DeepSeek-V4.1-Flash MTP TP4", 4, 5120, 128, 3, 576, True, ("ar", "ag_rs"), serving={}, tune=LayerTune(
        decode_max_m=6,
        prefill=_down_fields(5, 32, 16, 4, GX=8, GY=4, CW=(3, 3, 2, 1, 1)),
        stream=_down_fields(5, 16, 8, 8, NXT=128, NYT=64),
        dp_prefill={"XS": 1, "NSPLIT": 4, "CW": (4, 3, 2, 1)},
        mid_max_m=1024,
        stream_max_rows=32,
        stream_slim=True,
    )),
    # Fitted on 8x MI300X (kernels.md 1.4); column blocks of 1024 or 512 (H 7168 = 14 x 512; the streamed Down_tp
    # takes equal widths).
    ModelLayer("DeepSeek-V4-Pro TP8", 8, 7168, 384, 6, 384, True, ("ar", "ag_rs"), serving={}, tune=LayerTune(
        decode_max_m=22,
        prefill=(
            (8192, _down_fields(14, 32, 16, 4, GX=8, GY=4, AX=4, AY=8)),
            (None, _down_fields(14, 48, 24, 4, GX=8, GY=4)),
        ),
        stream=_down_fields(7, 32, 16, 8, NXT=256, NYT=128),
        dp_prefill={"XS": 1, "NSPLIT": 7, "NX": 64, "NY": 32},
        mid_max_m=832,
        stream_max_rows=56,
        stream_bm_rows=(0.75, 13),
        stream_slim=True,
        decode_mixed_max_work=22 * 6 * 384,
        dp_stream_max_rows=44,
        dp_stream_bm_rows=(0.75, 25),
        decode_w_aux=(2, 2),
        xcds=8,
        w2_w16=True,
        w1_w16=True,
        dp_shared_local=True,
        dp_shared_preq=((16384, True), (None, False)),
        dp_entry_wgs=16,
        dp_decode_ag=True,
        shared_in_downtp_min_m=8192,
        stream_fused_shared=((256, True), (832, False), (None, True)),
    )),
)


def mega_moe_tp_gfx942_supported(gfx: str | None = None) -> bool:
    """Whether this device (or ``gfx``) runs ``MegaMoeTPGfx942``: gfx942."""
    return (get_gfx_runtime() if gfx is None else gfx) == "gfx942"


def _model_of(cfg, shared):
    # The row of MODELS of this layer (shared: with a shared expert), else ValueError listing them.
    shape = (cfg.world_size, cfg.model_dim, cfg.experts, cfg.topk, cfg.inter_dim, shared)
    for model in MODELS:
        if model.shape == shape and cfg.comm_mode in model.modes:
            return model
    listed = "; ".join(f"{m.name} {m.shape} -> {' / '.join(m.modes)}" for m in MODELS)
    raise ValueError(
        f"MegaMoeTPGfx942: unsupported layer world_size={cfg.world_size}, model_dim={cfg.model_dim}, "
        f"experts={cfg.experts}, topk={cfg.topk}, inter_dim={cfg.inter_dim}, shared expert={shared}, "
        f"comm_mode={cfg.comm_mode!r}; supported model layers: name (world_size, model_dim, experts, topk, "
        f"inter_dim, shared expert) -> comm modes: {listed}"
    )


def _check_config(cfg):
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


def _by_batch(spec, M):
    if isinstance(spec, tuple) and spec and isinstance(spec[0], tuple):
        return next((t for up_to, t in spec if up_to is None or M <= up_to), None)
    return spec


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


def _unpad_inter(w):
    # The real I of zero-padded weights: the decode and streaming kernels skip the padding (the prefill ones do not).
    return w.inter if w.inter < w.inter_padded else None


def _stream_down_shared(N, K, block_m):
    return (
        block_m >= 32
        and N % 512 == 0
        and stream.down_stream_lds(K, block_m, W=4, R=8, ATOMIC=True)
        <= common.LDS_BYTES
    )


def _stream_down_params(N, K, block_m, slim):
    # (four waves of 8 row blocks share the activation rows in LDS, eight waves of 4 in their place, the options).
    shared = _stream_down_shared(N, K, block_m)
    eight = shared and block_m == 64 and K >= 512
    small = K <= 256 if block_m == 64 else block_m == 32 and not 256 < K < 512
    lds_acts = eight or small or (slim and shared and block_m == 32)
    prefetch = STREAM_DOWN_PREFETCH if block_m == 64 else STREAM_DOWN_PREFETCH_SMALL
    w_aux = STREAM_DOWN_W_AUX_H5120 if N >= 5120 else STREAM_DOWN_W_AUX
    return shared, eight, {"PREFETCH": prefetch, "W_AUX": w_aux, "LDS_ACTS": lds_acts}


def _stream_max_rows(hidden, inter, rows):
    if inter >= 512:
        shared = _stream_down_shared(hidden, inter, 64)
        return min(rows, STREAM_MAX_ROWS if shared else STREAM_BM32_ROWS)
    return rows


def _stream_block_m(tokens, topk, experts, bounds):
    rows = tokens * topk / experts
    if rows <= bounds[0]:
        return 16
    return 32 if rows <= bounds[1] else 64


@functools.cache
def _stream_gateup_kernel(
    N,
    K,
    topk,
    block_m,
    experts,
    limit,
    device,
    *,
    inter=None,
    w16=False,
    shared=False,
    spread=False,
    aux=0,
    xcds=0,
    ag=0,
    ag_from=0,
    waves=0,
    rxcd=0,
    qout=False,
    qland=None,
    qpush=None,
):
    W = 4
    steps = max(STREAM_GATEUP_ACT_BYTES_H5120 * W // block_m, 1) if K >= 5120 else 1
    wide = block_m == 64 and K % 128 == 0
    tile = {"W": W, "ACT_STEPS": max(steps, 2) if wide else steps, "LUT_LDS": not wide}
    if inter is not None and inter < N // 2 and tile["ACT_STEPS"] == 1:
        # Waves over the real 16-row blocks only: the fewest from the padded W on that divide them.
        blocks = -(-inter // 16)
        w = next((w for w in range(W, 2 * W + 1) if blocks % w == 0), None)
        if w is not None:
            tile.update(W=w, I_REAL=inter)
    if w16:
        tile["W16"] = True
    if shared:
        # The routed-only kernel's occupancy (its registers; LDS at block 64).
        tile.update(SHARED=True, WAVES_PER_EU=waves or STREAM_GATEUP_SHARED_WAVES[block_m])
        if spread:
            tile["SPREAD"] = spread
        if aux:
            tile["SHARED_AUX"] = aux
        if xcds and not spread:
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
        SYNC=STREAM_GATEUP_SYNC,
        W_AUX=STREAM_GATEUP_W_AUX,
        SWIGLU_LIMIT=limit,
        **tile,
    )


@functools.cache
def _stream_down_kernel(
    N,
    K,
    topk,
    block_m,
    experts,
    atomic,
    device,
    slim,
    k_real,
    tp,
    xcds=common.XCDS,
    w16=False,
    shared=False,
    spread=False,
    aux=0,
    xcd=False,
    rxcd=0,
):
    shared_lds, eight, options = _stream_down_params(N, K, block_m, slim)
    tile = dict(R=4, W=8) if eight else dict(R=8, W=4) if shared_lds else {}  # noqa: C408
    if tp is not None:
        # Down_tp: four waves of 8 row blocks; LDS_ACTS on slim's block 32 only.
        tile = {"R": 8, "W": 4, "SHARE": shared_lds, "TP": tp}
        options["LDS_ACTS"] = slim and shared_lds and block_m == 32
        if xcds != common.XCDS:
            options["XCDS"] = xcds
    if w16:
        options["W16"] = True
    if shared:
        options["SHARED"] = True
        if spread:
            options["SPREAD"] = spread
        if aux:
            options["SHARED_AUX"] = aux
        if xcd and tp is None and not spread:
            options["SHARED_XCD"] = True
            if xcds != common.XCDS:
                options["XCDS"] = xcds
    if rxcd:
        options["RXCD"] = rxcd
        if xcds != common.XCDS:
            options["XCDS"] = xcds
    return stream.compile_a8w4_down_stream(
        N=N,
        K=K,
        TOPK=topk,
        BLOCK_M=block_m,
        E=experts,
        ATOMIC=atomic,
        **options,
        **tile,
        K_REAL=k_real,
    )


def _xcd_chunk(chunk, hidden, routes):
    return chunk if hidden >= 5120 and routes >= XCD_MIN_ROUTES_H5120 else 0


def _gateup_persist(hidden, inter, experts, routes):
    return hidden % 512 == 0 and (
        hidden >= 5120
        and experts >= GATEUP_FEW_WAVES_MIN_E
        and routes >= GATEUP_FEW_WAVES_MIN_ROUTES
        or 2560 <= hidden < 4096
        and routes >= GATEUP_PERSIST_MIN_ROUTES
    )


def _gateup_block_pairs(blocks, device):
    # Two 16-channel blocks per workgroup where that keeps the busiest CU's share (the blocks per CU round up even).
    return -(-blocks // _cu_count(device)) % 2 == 0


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
    # Gate/Up launch), join makes the current stream wait for it (before the kernel that reads its rows).
    def __init__(self, layer, tw, ids, side):
        self.layer, self.tw, self.ids, self.side = layer, tw, ids, side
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
        layer._path.append("shared_fold_gemm_gateup")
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
            LANES=lanes,
        )
        layer._launch(
            "shared_fold_mid", mid, gate_up, self.ids, self.tw, mq, ms, loc, M, base
        )
        if self.c_out is not None:
            return
        _shared_gemm(mq, w.shared_w2, ms, w.shared_w2_scale, out)
        layer._path.append("shared_fold_gemm_down")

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
        self.layer._path.append("shared_fork")
        with torch.cuda.stream(self.side):
            self._chain(*args)
        for t in (*args[:4], self.tw, self.ids):
            t.record_stream(self.side)

    def join(self):
        self.fork()
        if self.side is not None:
            self.current.wait_stream(self.side)
            self.layer._path.append("shared_join")


class _SharedLocal:
    # The ag_rs prefill tier (tune.dp_shared_local): the whole shared expert on this rank's M_r rows (kernels.md 3.6),
    # on a side stream from before the entry on: created before quant_ag (records the dependency), launch -- before the
    # front end -- allocates routes (the sorted rows, then M_r shared rows) and loc and issues the chain: loc's last
    # column -1, row quant of x, Gate/Up GEMM, shared_local_mid (loc's last column of this rank's tokens: the
    # LOCAL_SHARED stream_sort leaves the column alone), Down GEMM (deferred: issued by down(), after the current
    # stream's work so far); join makes the current stream wait for it (before the kernel reading it).
    def __init__(self, layer, x, ids, tw):
        self.layer, self.x, self.ids, self.tw = layer, x, ids, tw
        self.current = torch.cuda.current_stream(layer.device)
        self.side = _side_stream(layer.device)
        self.ready = torch.cuda.Event()
        self.ready.record(self.current)
        self.routes = None
        self.down_args = None  # (mq, ms, rows): the Down GEMM not issued yet
        self.xq = None  # this rank's rows quantized by the entry (tune.dp_shared_preq), else here

    def quantized(self, xq, xs):
        # This rank's rows as the entry quantized them on the current stream: the chain starts after that.
        self.xq = (xq, xs)
        self.ready.record(self.current)

    def launch(self, M, block_m, defer=False):
        # defer: the Down GEMM not issued here but by down()
        layer, (w1, s1, w2, s2) = self.layer, self.layer._shared_full
        (m, H), cols, dev = self.x.shape, self.ids.shape[1], self.x.device
        E = layer._weights.experts
        _, rows, _ = stream.stream_prep_sizes(M, cols - 1, E, block_m)
        self.routes = torch.empty((rows + m, H), dtype=torch.bfloat16, device=dev)
        loc = torch.empty((M, cols), dtype=torch.int32, device=dev)
        self.side.wait_event(self.ready)
        layer._path.append("shared_local_fork")
        with torch.cuda.stream(self.side):
            loc[:, -1].fill_(-1)
            if self.xq is None:
                xq, xs = layer._quantize(self.x, m, H, "bf16")
            else:
                xq, xs = self.xq
            gate_up = torch.empty((m, w1.shape[0]), dtype=torch.bfloat16, device=dev)
            _shared_gemm(xq, w1, xs.view(m, 1), s1, gate_up, _shared_chunk(m, H))
            layer._path.append("shared_local_gemm_gateup")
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
                LANES=64,
            )
            home = loc[layer.cfg.rank * m :]
            args = (gate_up, self.ids, self.tw, mq, ms, home, m, rows)
            layer._launch("shared_local_mid", mid, *args)
        self.down_args = (mq, ms, rows)
        if not defer:
            self.down()
        # routes and loc come from the current stream's pool and it waits for the side stream (join) before its
        # kernels that read them: recording them on the side stream would only hold the large routes block back
        # from the next call (two of them alive at once).
        for t in (self.x, self.ids, self.tw):
            t.record_stream(self.side)
        return loc

    def down(self, after=False):
        # The chain's Down GEMM on the side stream, once; after: also after the current stream's work so far.
        if self.down_args is None:
            return
        (mq, ms, rows), (_, _, w2, s2) = self.down_args, self.layer._shared_full
        self.down_args = None
        if after:
            done = torch.cuda.Event()
            done.record(self.current)
            self.side.wait_event(done)
            self.layer._path.append("shared_local_after")
        with torch.cuda.stream(self.side):
            _shared_gemm(mq, w2, ms, s2, self.routes[rows:])
        self.layer._path.append("shared_local_gemm_down")

    def fork(self):
        pass

    def join(self):
        self.down()
        self.current.wait_stream(self.side)
        self.layer._path.append("shared_join")


class MegaMoeTPGfx942:
    """One rank of a tensor-parallel MoE layer on gfx942 with ``MegaMoeTP``'s interface, for the layers of
    ``MODELS``: every rank holds every expert and its slice of ``inter_dim``; the ranks' partial outputs are summed
    in f32 in rank order and rounded to BF16 once, fused into the last kernels (over hipIpc symmetric memory) from
    ``FUSED_MIN_BYTES`` of output on, else by an all-reduce after them.

    ``comm_mode="ar"``: every rank passes the same rows and routing and gets the whole output, bitwise the same on
    every rank. ``comm_mode="ag_rs"`` (data-parallel attention in front): every rank passes its own M_r tokens (the
    same M_r on every rank) and gets their output. The constructor, ``forward``, ``prepare``, ``reset`` and ``close``
    are collectives: every rank calls them the same number of times in the same order; ``set_weights`` too where an
    ag_rs layer runs its shared expert whole on each rank (``LayerTune.dp_shared_local``: Pro, DeepSeek-V4.1).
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
        a communicator, and with one ``model_dim`` and ``max_local_tokens`` the fused sums' buffers. ``w2h_only``
        (the layers with ``LayerTune.decode_w2h``: DeepSeek-V4.1 TP4): ``w2`` kept only as the H-split w2h (this rank's
        ``model_dim / world_size`` rows over every rank's ``inter_dim``), no TP-layout copy, read by every tier (README
        2, 3.1: the decode tier's whole-layer kernel, past it the stream tier's H-split; an ar layer's batches past its
        stream tier in chunks of it, an ag_rs layer's on the prefill H-split); ``set_weights`` is collective and an ar
        layer's workspace holds its stream H-split's landing and exit inbox.

        ``weights_from`` (no weights given then): another open instance of the same layer -- the same ``world_size``,
        ``rank``, ``model_dim``, ``inter_dim``, ``experts`` and ``topk``, the ranks of ``group``, ``device`` and
        ``w2h_only`` -- whose converted weights this one reads too, without converting or copying them (e.g. the ar
        instance of a model's layer from its ag_rs one, README 2); the workspace stays its own. Either instance's
        ``set_weights`` gives it weights of its own; ``close`` of one leaves the other's.

        Raises ValueError off gfx942, for an unknown ``comm_mode`` or activation, a gfx950 field, a bad
        ``swiglu_limit``, a layer outside ``MODELS``, ``w2h_only`` on a layer without ``decode_w2h`` (another model)
        or an ag_rs one whose ``max_local_tokens`` takes the H-split past its 32-bit offsets, and a cfg rank /
        world_size other than the group's; and as ``set_weights``. With ``weights_from``: ValueError for weights given
        too, a closed instance or another layer, group, device or ``w2h_only``, and for converted weights it does not
        hold that this layer's batches read (an ag_rs layer's whole shared expert or H-split w2 from an ar one, an ar
        layer's shared rows of ``w2_scale`` -- batches of ``LayerTune.shared_in_downtp_min_m`` rows -- from an ag_rs
        one); TypeError for no weights and no ``weights_from``.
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
        device = torch.device(device if device is not None else "cuda")
        if device.index is None:
            device = torch.device(device.type, torch.cuda.current_device())
        self.cfg, self.device = cfg, device
        self._w2h_only = bool(w2h_only)
        tune = self._tune()
        # ag_rs: every tier on the H-split (the local shared expert, the stream tier's fused one quantizing its mid)
        dp = HSPLIT_G128 and tune.dp_shared_local and bool(tune.stream_fused_shared) and bool(tune.dp_stream_qout)
        if self._w2h_only and not (
            has_shared and tune.decode_w2h and tune.w1_w16 and not tune.w2_w16 and (cfg.comm_mode == "ar" or dp)
        ):
            raise ValueError(
                f"MegaMoeTPGfx942: w2h_only is for the layers with LayerTune.decode_w2h (DeepSeek-V4.1 TP4), got "
                f"comm_mode={cfg.comm_mode!r} for {self._model.name}: the other layers read the TP-layout w2"
            )
        if self._w2h_only and cfg.comm_mode == "ag_rs" and not self._hsplit_ok():
            raise ValueError(
                f"MegaMoeTPGfx942(w2h_only=True): max_local_tokens {cfg.max_local_tokens} takes the H-split's landing "
                "and route sums past 32-bit byte offsets (the TP-layout w2's tiers, which this layer does not hold, "
                "would run there)"
            )
        if weights_from is not None:
            self._check_lender(weights_from, group)
        self._weights = self._shared = self._comm = None
        self._shared_full = self._shared_rows = None
        self._w2h = self._w2h_g = self._hsplit_rows = None
        self._sw2s = None  # the stream tier's H-split Down's shared rows (_gather_shared; its routed w2: _w2h_g)
        self._sw2h = None  # w2h_only: the shared expert's w2 rows of this rank's H / world from every rank
        self._xag = 0  # this forward's x all-gather by SDMA (HSPLIT_XAG's mode; 0: none)
        # Kernels (and the shared expert's steps) of the most recent forward in launch order.
        self.last_path: tuple[str, ...] = ()
        self._path = []
        self._graph_tier = False  # prepare(): run ar batches on their CUDA graph capture tier (tune.decode_max_m_graph)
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
            # The model layers of one (world, H) share the workspace: sized for their largest mid_max_m.
            mid_m = min(m_max, max(m.tune.mid_max_m for m in MODELS if (m.world, m.hidden) == (world, H)))
            self._ws_key = (self._comm_key, H, m_max)
            self._ws = host.acquire(
                self._ws_key,
                lambda: host.Workspace(self._comm, rank, world, H, m_max, mid_m=mid_m),
            )
            if cfg.comm_mode == "ag_rs":
                self._ws.add_entry()
            if self._fused_decode_layer():
                self._ws.add_dfused(self._width(), self._weights.inter_padded)
            if self._w2h_only:
                self._ws.add_dhsplit(self._width(), self._weights.inter_padded)
                if cfg.comm_mode == "ag_rs":
                    self._ws.add_dhsplit_entry(self._width(), self._weights.inter_padded)
                else:
                    rows, rowb = self._ar_tokens() * self._width(), stream.ar_land_row_bytes(self._weights.inter_padded)
                    self._ws.add_har(rows, rowb, self._ar_tokens() * (H // world // hsplit.CAT_UNIT_COLS))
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
        right after. An ag_rs layer with ``LayerTune.dp_shared_local`` (Pro, DeepSeek-V4.1) also gathers every rank's
        shared slice into the whole shared expert, a layer with the H-split w2 (an ag_rs one reaching an H-split tier,
        or ``w2h_only``) exchanges ``w2``'s rows (``w2h_only``: and the shared expert's w2 rows) with every rank:
        collective.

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
            tp = not self._w2h_only  # the TP-layout w2 and what only its tiers read
            self._weights = prepare_moe_a8w4_ptpc_weight(
                w1,
                w1_scale,
                w2,
                w2_scale,
                **dict(zip(SHARED_NAMES, shared)),
                w2_w16=self._tune().w2_w16,
                w1_w16=self._tune().w1_w16,
                shared_c=self._shared_tail(),
                shared_stream=bool(self._tune().stream_fused_shared),
                routed_w2=tp,
                shuffled=True,
            )
            local = self.cfg.comm_mode == "ag_rs" and self._tune().dp_shared_local
            if has_shared and local:
                self._shared_rows = shared_slice_rows(*shared)
            if self._hsplits() or self._stream_hsplits() or self._w2h_only:
                self._hsplit_rows = (w2, w2_scale)  # converted by _hsplit_weights (collective)
        self._shared = has_shared
        if self._shared_rows is not None and self._comm is not None:
            self._gather_shared()
        if self._hsplit_rows is not None and self._comm is not None:
            self._hsplit_weights()

    def _shared_tail(self):
        # Whether w2_scale carries the folded shared Down's rows (Down_tp's C_s, prefill SHARED_C): an ar layer with
        # the TP-layout w2 some of whose batches (M <= world x max_local_tokens) reach shared_in_downtp_min_m.
        cfg, low = self.cfg, self._tune().shared_in_downtp_min_m
        tp = cfg.comm_mode == "ar" and not self._w2h_only
        return tp and 0 < low <= cfg.world_size * cfg.max_local_tokens

    def _holds(self):
        # The converted arrays besides _weights the layer's batches read, on set_weights' conditions (_gather_shared:
        # _shared_full, _sw2s; _hsplit_weights: the rest, a w2h_only ar layer's _sw2s): weights_from borrows these.
        local = self._shared and self.cfg.comm_mode == "ag_rs" and self._tune().dp_shared_local
        hsplit, stream_hsplit = self._hsplits(), self._stream_hsplits()
        return {
            "_shared_full": local,
            "_sw2s": (local and stream_hsplit) or (self._w2h_only and self.cfg.comm_mode == "ar"),
            "_w2h": hsplit and (not HSPLIT_G128 or HSPLIT_BOTH),
            "_w2h_g": (hsplit or stream_hsplit or self._w2h_only) and (HSPLIT_G128 or HSPLIT_BOTH or self._w2h_only),
            "_sw2h": self._w2h_only,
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
        if self._w2h_only != other._w2h_only:
            raise ValueError(
                f"MegaMoeTPGfx942: weights_from has w2h_only={other._w2h_only}, this layer {self._w2h_only}: they "
                "hold different w2 layouts"
            )

    def _borrow(self, other):
        # weights_from: the converted weights of `other` this layer's batches read, the same tensors (none converted or
        # copied, no collective).
        self._shared = other._shared
        w, holds = other._weights, self._holds()
        lacks = [name for name, on in holds.items() if on and getattr(other, name) is None]
        if self._shared_tail() and w.w2_scale.shape[0] == w.experts:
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
        # An ag_rs layer with the local shared expert and tune.dp_hsplit whose sorted rows of max_local_tokens keep
        # the H-split's landing [world, rows, HSPLIT_ROWB] and route sums [rows, H / world] within the kernels' 32-bit
        # offsets: else Down_tp throughout, and no stream-tier H-split either.
        cfg, t = self.cfg, self._tune()
        tiers = t.dp_hsplit if isinstance(t.dp_hsplit, tuple) else ((None, t.dp_hsplit),)
        world = cfg.world_size
        rows = stream.stream_prep_sizes(cfg.max_local_tokens * world, cfg.topk, cfg.experts, 64)[1]
        fits = rows * max(world * HSPLIT_ROWB, cfg.model_dim // world * 2) < _MAX_BYTES
        return cfg.comm_mode == "ag_rs" and t.dp_shared_local and any(f for _, f in tiers) and fits

    def _reaches(self, spec):
        # Whether a batch of this layer (M <= world x max_local_tokens) falls into an open tier of spec (the tune's by
        # batch: a tier from the M past the bound before it).
        m_max = self.cfg.world_size * self.cfg.max_local_tokens
        tiers = spec if isinstance(spec, tuple) and spec and isinstance(spec[0], tuple) else ((None, spec),)
        lows = [0] + [up for up, _ in tiers[:-1]]
        return any(bool(on) and low < m_max for low, (_, on) in zip(lows, tiers))

    def _hsplits(self):
        # Whether some batch of this layer runs the prefill H-split Down (tune.dp_hsplit): set_weights builds its
        # w2h (and the batch its landing) only then.
        return self._hsplit_ok() and self._reaches(self._tune().dp_hsplit)

    def _stream_hsplits(self):
        # Whether some batch of this layer runs the stream tier's H-split (tune.dp_stream_hsplit; it reads w2h in
        # down_lm G128's order, so none while HSPLIT_G128 is off; a w2h_only ag_rs layer: every stream batch):
        # set_weights builds its w2h and shared rows only then.
        t, cfg = self._tune(), self.cfg
        if self._w2h_only:
            return cfg.comm_mode == "ag_rs" and cfg.world_size * cfg.max_local_tokens > t.decode_max_m
        return (
            HSPLIT_G128
            and self._hsplit_ok()
            and bool(t.stream_fused_shared)
            and self._reaches(t.dp_stream_hsplit)
        )

    def _stream_hsplit_of(self, M):
        # Whether an M-row ag_rs stream-tier batch with the fused shared expert runs the H-split (the tune's
        # dp_stream_hsplit over dp_stream_qout; a w2h_only layer: every such batch): its own deterministic sort
        # (CSTART), never the entry's (dp_entry_sort).
        t = self._tune()
        if self._w2h_only:
            return self._sw2s is not None and self._w2h_g is not None and bool(_by_batch(t.dp_stream_qout, M))
        return (
            self._sw2s is not None
            and self._w2h_g is not None
            and self._fuses(M)
            and bool(_by_batch(t.dp_stream_qout, M))
            and bool(_by_batch(t.dp_stream_hsplit, M))
        )

    def _hsplit_of(self, M):
        # Whether an M-row prefill-tier batch with the local shared expert runs the H-split (tune.dp_hsplit; a
        # w2h_only layer: every such batch).
        w2h = self._w2h_g if HSPLIT_G128 else self._w2h
        return w2h is not None and (self._w2h_only or bool(_by_batch(self._tune().dp_hsplit, M)))

    def _hsplit_lm(self):
        # Whether the H-split's Gate/Up is gateup_lm (HSPLIT_GU_LM; else prefill's persistent one).
        w = self._weights
        return HSPLIT_GU_LM and HSPLIT_G128 and w.w1_w16 and w.experts <= gateup_lm.E_MAX

    def _x_wait(self, M, limit):
        # Until every peer's rows of x landed (HSPLIT_XAG 1; compile_x_send's).
        cfg, ws = self.cfg, self._ws
        wait = _kernel(midag.compile_x_wait, self.device.index, WORLD=cfg.world_size)
        self._launch(midag.XWAIT_NAME, wait, ws.gflags, ws.gepoch, self._err, cfg.rank, M // cfg.world_size, limit)

    def _midag_rows(self):
        # The prefill H-split landing's rows a slot (its block counters' too): the sorted rows of max_local_tokens.
        cfg = self.cfg
        return stream.stream_prep_sizes(cfg.max_local_tokens * cfg.world_size, cfg.topk, self._weights.experts, 64)[1]

    def _midag_ws(self):
        # The prefill H-split's SDMA workspace (Workspace.add_midag: collective, on its first batch) -> the landing's
        # row capacity.
        w, cap = self._weights, self._midag_rows()
        g_rowb = w.inter_padded + 4 * (-(-w.inter_padded // 128))
        self._ws.add_midag(cap, max(HSPLIT_ROWB, g_rowb) if self._w2h_g is not None else HSPLIT_ROWB)
        return cap

    def _hsplit_weights(self):
        # Collective (the H-splits some batch of the layer runs, or w2h_only): the H-split Downs' w2 of this rank, its
        # rows rank x H / world .. over the whole I (every rank's slice in rank order): each rank sends every other its
        # rows' slice; in the 16-byte layout, HSPLIT_G128 (w2h_only: always): K in down_lm G128's order (_g128_order:
        # the full 128-K groups, then the 64-K tails; reordered before the conversion, so a 128-K block of the layout
        # is 128 K of that order), read by the prefill H-split's down_lm, the stream tier's Down H (only in that order)
        # and w2h_only's decode kernel alike. Exchanged and converted a chunk of experts at a time (convert_experts:
        # each chunk's all-to-alls, the same chunks on every rank). w2h_only: also the shared expert's w2 rows rank x
        # H / world .. of every rank (_sw2h), in place of its TP-layout ones.
        (w2, s2), self._hsplit_rows = self._hsplit_rows, None
        cfg, group = self.cfg, self._comm.group
        world, H, E, k2 = cfg.world_size, cfg.model_dim, cfg.experts, cfg.inter_dim // 2
        hn = H // world
        with torch.no_grad():
            self._w2h = self._w2h_g = None
            if self._w2h_only:
                w, rows = self._weights, []
                for t in (w.shared_w2.view(torch.uint8), w.shared_w2_scale):
                    send = t.reshape(H, -1).contiguous()
                    recv = torch.empty_like(send)
                    dist.all_to_all_single(recv, send, group=group)
                    rows.append(recv.view(world, hn, -1))
                    del send
                self._sw2h = (rows[0].view(torch.float8_e4m3fnuz), rows[1].view(world, hn))
                if cfg.comm_mode == "ar":
                    # the ar stream H-split's Down H: the same rows unshuffled, in the stream Down's shared layout (an
                    # ag_rs layer's: _gather_shared)
                    kp, ip = rows[0].shape[2], w.inter_padded
                    plain = unshuffle_experts(rows[0], 0, world, hn, kp)[:, :, :ip].view(torch.float8_e4m3fnuz)
                    self._sw2s = (
                        torch.cat([shared_stream_w2(plain[p].contiguous(), False) for p in range(world)]),
                        rows[1].reshape(-1).float().contiguous(),
                    )
                    del plain
                self._weights = dataclasses.replace(w, shared_w2=None, shared_w2_scale=None, shared_w2_s=None)
                del w, rows
            order = torch.tensor(_g128_order(world, cfg.inter_dim), device=self.device)

            def load(a, b, g128):
                # experts [a, b) of this rank's rows over every rank's I slice (FP4 bytes, E8M0 codes)
                got = []
                for t in (unshuffle_experts(w2, a, b, H, k2), unshuffle_codes(s2, a, b, H, k2 // 16)):
                    send = torch.cat([t[:, p * hn : (p + 1) * hn].reshape(-1) for p in range(world)])
                    recv = torch.empty_like(send)
                    dist.all_to_all_single(recv, send, group=group)
                    got.append(torch.cat(list(recv.view(world, b - a, hn, -1)), dim=2))
                if g128:  # 64-K units: 32 FP4 bytes, 2 codes
                    got = [t.view(b - a, hn, order.numel(), -1)[:, :, order].reshape(b - a, hn, -1) for t in got]
                return got

            pool = scratch_pool(self.device)

            def convert(g128):
                load_g = functools.partial(load, g128=g128)
                return convert_experts(load_g, E, hn, world * k2, _to_w16_layout, self.device, pool=pool)

            if self._hsplits() and (not HSPLIT_G128 or HSPLIT_BOTH):
                self._w2h = convert(False)
            if HSPLIT_G128 or HSPLIT_BOTH or self._w2h_only:
                self._w2h_g = convert(True)

    def _gather_shared(self):
        # Collective: every rank's shared slice, in rank order -> the whole shared expert (tune.dp_shared_local).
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
        ar inside CUDA graph capture: batches past ``LayerTune.decode_max_m_graph`` (a ``w2h_only`` layer's
        ``decode_w2h_max_m_graph``; DeepSeek-V4.1: M 10-16 both) take the stream tier, not the decode tier eager calls
        take; their outputs agree within the acceptance, not bitwise. A ``w2h_only`` ar layer's stream tier (and
        batches past it) agree with the default layer's within the acceptance (another summation order); its decode
        tier is bitwise the default layer's.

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
        self._xag = 0
        ids = topk_ids.to(torch.int32).contiguous()
        tw = topk_weights.to(torch.float32).contiguous()
        if cfg.comm_mode == "ar":
            part = torch.empty_like(x_local) if out is None else out
            # The streaming Down's BF16x2 atomics need an output at a 4-byte boundary: else one more copy.
            dst = part if part.data_ptr() % 4 == 0 else torch.empty_like(part)
            fused = self._run(x_local, tw, ids, dst)
            if dst is not part:
                part.copy_(dst)
                self._path.append("output_copy")
            if fused:
                self._seen.add(m)
                self.last_path = tuple(self._path)
                return part
            y = self._comm.all_reduce(part)
            self.last_path = (*self._path, self._comm.last)
            return y if out is None or y is out else out.copy_(y)
        M = cfg.world_size * m
        home = torch.empty_like(x_local) if out is None else out
        t, local = self._tune(), None
        # The prefill tier: the whole shared expert of this rank's rows on the side stream, from here on.
        prefill = M > t.decode_max_m and not self._streams(M, True)
        if self._shared_full is not None and t.dp_shared_local and prefill:
            local = _SharedLocal(self, x_local, ids, tw)
        # The decode tier's entry fused into its Gate/Up (a w2h_only layer's: into its whole-layer kernel): it takes
        # this rank's rows and gathers every rank's.
        entry = (
            self._ws.qinbox is not None
            and self._shared
            and M <= t.decode_max_m
            and bool(_by_batch(t.dp_decode_w2h_ag if self._w2h_only else t.dp_decode_ag, M))
        )
        # The stream tier's row all-gather fused into its Gate/Up (the fused shared expert only: nothing else reads x)
        # but for the rows' first head chunks.
        head, me = _by_batch(t.dp_stream_ag, M), self._entry_rows(M)
        ag = (
            self._ws.qinbox is not None
            and head is not None
            and (_by_batch(t.dp_entry_wgs, me) or 0) > 0
            and M > t.decode_max_m
            and self._streams(M, True)
            and self._fused_shared(M)
        )
        # The stream tier's sort in the entry's launch: quant_ag runs as the sort's first workgroups (_prep); on the
        # stream H-split's batches its deterministic sort (DET + CSTART; a w2h_only layer: dp_w2h_entry_sort).
        sort_in = (
            self._ws.qinbox is not None
            and (_by_batch(t.dp_entry_wgs, me) or 0) > 0
            and M > t.decode_max_m
            and self._streams(M, True)
            and self._fused_shared(M)
            and bool(_by_batch(t.dp_w2h_entry_sort, M) if self._w2h_only else _by_batch(t.dp_entry_sort, me))
        )
        pending = None
        if entry:
            x, xs = x_local, None
        elif self._ws.qinbox is not None:
            x, xs, ids, tw, pending = self._quant_gather(
                M, x_local, ids, tw, local, head if ag else None, sort_in
            )
        else:
            x, ids, tw = self._comm.all_gather(x_local, ids, tw)
            xs = None
            self._path.append(self._comm.last_ag)
        part = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
        if entry:
            self._decode(x, tw, ids, part, home, xs, entry=True)
        else:
            self._run(x, tw, ids, part, home, xs, local, (m, head) if ag else None, pending)
        self._seen.add(M)
        self.last_path = tuple(self._path)
        if M > self._tune().decode_max_m:
            return home
        # The decode Down stores this rank's tokens' sums into their rows of part.
        mine = part[cfg.rank * m : (cfg.rank + 1) * m]
        return mine if out is None else out.copy_(mine)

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

    def _tune(self):
        return self._model.tune

    def _width(self):
        return self.cfg.topk + (1 if self._shared else 0)

    def _fuses(self, M):
        # Whether the batch fuses the cross-rank sum into its last kernels (ar: past mid_max_m too).
        cfg = self.cfg
        return M * cfg.model_dim * 2 >= FUSED_MIN_BYTES[cfg.world_size] and (
            cfg.comm_mode == "ag_rs" or M > self._tune().mid_max_m
        )

    def _fused_decode_layer(self):
        # Whether some ar decode batch of this layer runs the whole-layer kernel (tune): its state built with the layer.
        w, spec = self._weights, self._tune().decode_fused
        specs = [v for _, v in spec] if isinstance(spec, tuple) else [spec]
        tp = self.cfg.comm_mode == "ar" and not self._w2h_only
        return bool(tp and self._shared and w.w1_w16 and not w.w2_w16 and any(specs))

    def _fused_tasks(self, M, home, paired):
        # Gate/Up tasks a workgroup of the decode tier's whole-layer kernel takes for an M-row batch (0: two kernels).
        if home is not None or paired or self._ws.dland is None or not self._fused_decode_layer():
            return 0
        return int(_by_batch(self._tune().decode_fused, M) or 0)

    def _limit_of(self, M):
        # The `limit` launch argument of an M-row batch's waits.
        return _wait_limit(WAIT_S if M in self._seen else FIRST_WAIT_S)

    def _launch(self, name, kernel, *args):
        args = (_arg(a) if isinstance(a, torch.Tensor) else a for a in args)
        _run_compiled(kernel, *args, current_stream_arg(self.device))
        self._path.append(name)

    def _run(self, x, tw, ids, out, home=None, xs=None, local=None, ag=None, entry=None):
        # This rank's MoE of x (FP8 rows with their scales xs: ag_rs) into out, with the ranks' sum fused into the
        # last kernels (ag_rs: this rank's tokens' sums into home, but on the decode tier); False: not summed. local: a
        # _SharedLocal (the prefill tier's shared expert, whole on this rank's rows), else folded. ag: (rows per rank,
        # chunks quant_ag HEAD sent) of a stream-tier batch whose Gate/Up sends the rest of this rank's rows. entry:
        # the quant_ag of _quant_gather(sort=True), launched with the stream tier's sort (_prep).
        M = x.shape[0]
        if self._decodes(M):
            self._decode(x, tw, ids, out, home, xs)
            return True
        if self._w2h_only and self.cfg.comm_mode == "ar":
            return self._stream_ar(x, tw, ids, out)
        stream = self._streams(M, home is not None)
        fold = local
        # The stream tier's fused shared expert: blocks of the routed kernels (no side-stream chain).
        fused = stream and self._fused_shared(M)
        if self._shared and local is None and not fused:
            side = _side_stream(self.device) if stream else None
            fold = _SharedFold(self, tw, ids, side)
        if stream:
            return self._stream(x, tw, ids, out, home, xs, fold, ag, entry)
        assert entry is None, "the entry's sort: the stream tier only"
        self._prefill(x, tw, ids, out, home, xs, fold)
        return True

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

    def _fused_shared(self, M):
        # Whether an M-row stream-tier batch runs the shared expert fused into the routed kernels (tune).
        return bool(self._shared and _by_batch(self._tune().stream_fused_shared, M))

    def _graph_max_m(self):
        # The ar decode tier's last M inside CUDA graph capture (tune.decode_max_m_graph; w2h_only:
        # decode_w2h_max_m_graph, else that), None: no other bound.
        t = self._tune()
        if self._w2h_only and t.decode_w2h_max_m_graph is not None:
            return t.decode_w2h_max_m_graph
        return t.decode_max_m_graph

    def _decodes(self, M):
        # Whether an M-row batch runs the decode tier (tune.decode_max_m; ar inside CUDA graph capture or
        # prepare()'s warm-up of it, _graph_max_m).
        t, bound = self._tune(), self._graph_max_m()
        if M > t.decode_max_m:
            return False
        if bound is None or M <= bound or self.cfg.comm_mode != "ar":
            return True
        return not (self._graph_tier or torch.cuda.is_current_stream_capturing())

    def _streams(self, M, dp):
        # Whether an M-row batch past the decode tier runs the stream tier (else prefill); dp: ag_rs.
        return M * self.cfg.topk <= self._stream_rows(M, dp) * self._weights.experts

    def _stream_rows(self, M, dp):
        # The stream tier's routes per expert at most for an M-row batch (tune; dp: ag_rs): dp_stream_hsplit_max_rows
        # on the stream H-split's batches (a w2h_only layer's: dp_w2h_stream_max_rows), else capped by _stream_max_rows.
        t = self._tune()
        if dp and t.dp_stream_hsplit_max_rows and self._fused_shared(M) and self._stream_hsplit_of(M):
            return (self._w2h_only and t.dp_w2h_stream_max_rows) or t.dp_stream_hsplit_max_rows
        rows = t.stream_max_rows
        if dp and t.dp_stream_max_rows is not None:
            rows = t.dp_stream_max_rows
        return _stream_max_rows(self.cfg.model_dim, self._weights.inter_padded, rows)

    def _entry_rows(self, M):
        # The rows an ag_rs batch reads the entry fields (dp_entry_wgs, dp_entry_sort but on a w2h_only layer) at: a
        # w2h_only layer's stream batch past the other layers' stream tier (dp_stream_hsplit_max_rows) takes that
        # tier's last batch's entry.
        t = self._tune()
        if self._w2h_only and t.dp_w2h_stream_max_rows and M > t.decode_max_m and self._streams(M, True):
            return min(M, t.dp_stream_hsplit_max_rows * self._weights.experts // self.cfg.topk)
        return M

    def _quantize(self, x, rows, cols, dtype=None, out=None):
        # Per-row FP8 of x [rows, cols]; dtype None: the decode tier's kernel of the f32 intermediate (same bits).
        if out is None:
            q = torch.empty(
                (rows, cols), dtype=torch.float8_e4m3fnuz, device=self.device
            )
            s = torch.empty((rows,), dtype=torch.float32, device=self.device)
        else:
            q, s = out
        dev = self.device.index
        if dtype is None:
            kernel = _kernel(decode.compile_a8w4_row_quant, dev, COLS=cols)
            self._launch("a8w4_row_quant_decode", kernel, x, q, s, rows)
        else:
            kernel = _kernel(common.compile_row_quant_fp8, dev, cols, dtype)
            self._launch("a8w4_row_quant_fp8", kernel, x, q, s, rows)
        return q, s

    def _decode(self, x, tw, ids, out, home, xs, entry=False):
        # entry: x, tw, ids are this rank's rows; the Gate/Up gathers every rank's (quant_ag fused in).
        cfg, w, ws, shared, t = self.cfg, self._weights, self._ws, self._shared, self._tune()
        M, H = x.shape
        m, M = M, M * cfg.world_size if entry else M
        cols, I, dev = ids.shape[1], w.inter_padded, self.device.index
        dest = "ar" if home is None else "dp"
        w1, w2 = (w.w1, w.w1_delta, w.w1_scale), (w.w2, w.w2_delta, w.w2_scale)
        tail = (out, M, ws.dtab, ws.parity, self._err, cfg.rank, self._limit_of(M))
        paired = shared and M * (cols - 1) * I > t.decode_mixed_max_work
        if self._w2h_only:
            # ag_rs (home): the entry fused in (entry: x, ids, tw are this rank's rows) or every rank's rows from
            # quant_ag (FP8 with their scales); each token's sum on its home rank
            assert (home is None) == (xs is None and not entry) and not paired, "w2h_only: the decode tier's rows"
            gu_aux, down_aux = t.decode_w_aux
            dp = {} if home is None else {"DEST": "dp", **({"AG": cfg.world_size} if entry else {"PREQUANT": True})}
            pre = home is None and bool(_by_batch(t.decode_w2h_pre, M))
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
                GUW=int(_by_batch(t.decode_w2h, M)),
                GU_W_AUX=gu_aux,
                DOWN_W_AUX=down_aux,
                **dp,
                **({"PRE": True} if pre else {}),
            )
            sw1, err = (w.shared_w1, w.shared_w1_scale), (self._err, cfg.rank, self._limit_of(M))
            state = (ws.dhland, ws.dhltab, ws.dhxtab, *err, ws.dhgpar, ws.dhdpar)
            if entry:
                state += (ws.dhetab, ws.dhecnt, ws.dhpcnt, m)
            elif xs is not None:
                state += (xs,)
            name = decode.fused_h_name(dest, entry)
            self._launch(name, launch, x, ids, tw, *w1, *sw1, *self._w2h_g, *self._sw2h, out, M, *state)
            self._path.append("shared_mixed")
            return
        tasks = self._fused_tasks(M, home, paired)
        if tasks:
            gu_aux, down_aux = t.decode_w_aux
            launch = _kernel(
                decode.compile_decode_fused,
                dev,
                H=H,
                I=I,
                KP=w.shared_w2.shape[1],
                TOPK=cols,
                E=w.experts,
                WORLD=cfg.world_size,
                SWIGLU_LIMIT=self._limit,
                GUW=tasks,
                GU_W_AUX=gu_aux,
                DOWN_W_AUX=down_aux,
            )
            sw1, sw2 = (w.shared_w1, w.shared_w1_scale), (w.shared_w2, w.shared_w2_scale)
            state = (ws.dland, ws.dgpar, ws.ddpar)
            self._launch(decode.FUSED_NAME, launch, x, ids, tw, *w1, *sw1, *w2, *sw2, *tail, *state)
            self._path.append("shared_mixed")
            return
        mid = torch.empty((M, cols, I), dtype=torch.float32, device=self.device)
        size = {"N": H, "K": I, "TOPK": cols, "WORLD": cfg.world_size, "DEST": dest}
        if entry:
            size["EPOCH"] = True
        gu_aux, down_aux = t.decode_w_aux
        if shared:
            # The shared expert (the last column) runs as one more route in both kernels.
            sw1, kp = (w.shared_w1, w.shared_w1_scale), w.shared_w2.shape[1]
            sw2 = (w.shared_w2, w.shared_w2_scale)
            gateup = {"E": w.experts, "PREQUANT": xs is not None}
            if gu_aux:
                gateup["W_AUX"] = gu_aux
            waves = decode._down_pq_waves(cols - 1) + 1
            down = {"WAVES": waves, "MIXED": (w.experts, kp)}
        else:
            # Placeholders: the Gate/Up's shared pointers are unread; the Down takes none.
            sw1, sw2, unpad = (tw, mid), (), _unpad_inter(w)
            pairs = _gateup_block_pairs(M * cols * ((unpad or I) // 16), dev)
            gateup = {"PREQUANT": False, "BLOCKS": 2 if pairs else 1, "I_REAL": unpad}
            paired = M >= DECODE_TP_PREQUANT_MIN_M
            waves = decode._down_pq_waves(cols) if paired else cols
            down = {"WAVES": waves, "K_REAL": unpad}
        if w.w1_w16:
            gateup["W16"] = True
        if entry:
            gateup["AG"] = cfg.world_size
        launch = _kernel(
            decode.compile_a8w4_gateup_decode_mixed,
            dev,
            N=2 * I,
            K=H,
            TOPK=cols,
            SWIGLU_LIMIT=self._limit,
            SHARED=shared,
            **gateup,
        )
        if entry:
            ido = torch.empty((M, cols), dtype=torch.int32, device=self.device)
            two = torch.empty((M, cols), dtype=torch.float32, device=self.device)
            sync = (ws.qtab, ws.parity, self._err, m, cfg.rank, self._limit_of(M))
            args = (x, ids, *w1, mid, *sw1, M, tw, ido, two, *sync)
            self._launch(decode.GATEUP_AG_NAME, launch, *args)
            ids, tw = ido, two
        else:
            x_scale = () if xs is None else (xs,)  # PREQUANT only
            self._launch("a8w4_gateup_decode", launch, x, ids, *w1, mid, *sw1, M, *x_scale)
        if shared and not paired:
            aux = {"W_AUX": down_aux} if down_aux else {}
            if w.w2_w16:
                aux["W16"] = True
            launch = decode.compile_down_decode_mixed_tp(
                KP=kp, E=w.experts, **size, **aux
            )
            name = decode.down_name(dest, MIXED=True)
            self._launch(name, launch, mid, ids, tw, *w2, *sw2, *tail)
        else:
            assert not w.w2_w16, "single-slot / slot-pair decode Down: 8-byte w2"
            mq, ms = self._quantize(mid, M * cols, I) if paired else (mid, tw)
            launch = decode.compile_down_decode_tp(PAIRED=paired, **size, **down)
            name = decode.down_name(dest, paired, shared)
            self._launch(name, launch, mq, ms, ids, tw, *w2, *tail, *sw2)
        if shared:
            self._path.append("shared_mixed")

    def _prep(self, x, tw, ids, block_m, out, zero, xs, loc_ids=None, fused=False, det=False, cstart=False, entry=None):
        # Sort the routes into blocks of block_m rows and quantize x (xs given: x is FP8 already), zero out
        # (the atomic Down's); a shared expert's column is never sorted (loc_ids given: nor written, _SharedLocal;
        # fused: the first ceil(M / block_m) blocks, of expert E). entry: _quant_gather's deferred quant_ag, in this
        # launch (stream.compile_stream_prep ENTRY); cstart (det: the stream H-split's) and entry exclude each other.
        w = self._weights
        M, H = x.shape
        cols, E, dev = ids.shape[1], w.experts, self.device
        n_sort, rows, blocks = stream.stream_prep_sizes(M, cols, E, block_m)
        if self._shared:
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
            ZERO=zero,
            SHARED=self._shared,
            QUANT=quant,
            **({"LOCAL_SHARED": True} if local else {}),
            **({"FUSED": True} if fused else {}),
            **({"DET": True} if det else {}),
            **({"CSTART": True} if cstart else {}),
        )
        name = ("a8w4_stream_prep" if quant else "a8w4_stream_sort") + ("_det" if det else "")
        args = (ids, tw, x, *sort, loc_ids, xq, xs, out, M, n_sort, rows)
        if det and DET_SORT_SPLIT and not quant and not fused:
            # the sorting workgroups' counts per expert first (SPLIT 1, into cnt), then the sort taking them
            es = 256 * -(-E // 256)
            if getattr(self, "_sort_cnt", None) is None or self._sort_cnt.numel() < n_sort * es:
                self._sort_cnt = torch.empty((stream._PREP_SORT_WGS * es,), dtype=torch.int32, device=dev)
            cnt = self._sort_cnt
            count = _kernel(stream.compile_stream_prep, dev.index, **kw, SPLIT=1)
            self._launch(name + "_count", count, ids, tw, x, *sort, loc_ids, cnt, xs, out, M, n_sort, rows)
            prep = _kernel(stream.compile_stream_prep, dev.index, **kw, SPLIT=2)
            self._launch(name, prep, ids, tw, x, *sort, loc_ids, cnt, xs, out, M, n_sort, rows)
            return sort, loc_ids, xq, xs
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
            self._launch(stream.entry_name(head, det), prep, *args, *more, *cs)
            return sort, loc_ids, xq, xs
        args = (*args, *cs)
        prep = _kernel(stream.compile_stream_prep, dev.index, **kw)
        self._launch(name, prep, *args)
        return sort, loc_ids, xq, xs

    def _stream(self, x, tw, ids, out, home, xs, fold, ag=None, entry=None):
        cfg, w, ws, t = self.cfg, self._weights, self._ws, self._tune()
        M, H = x.shape
        topk, E, I, dev = cfg.topk, w.experts, w.inter_padded, self.device
        bounds = t.stream_bm_rows
        if home is not None and t.dp_stream_bm_rows is not None:
            bounds = t.dp_stream_bm_rows
        block_m = _stream_block_m(M, topk, E, bounds)
        rxcd = _by_batch(t.dp_stream_xcd_chunk, M) if home is not None else 0
        # Below STREAM_ROUTES_MIN_I the Down adds the routes into out with BF16 atomics (not bitwise repeatable); with a
        # shared expert it writes them by sorted row for the summing kernel, which adds the shared row too.
        atomic = I < STREAM_ROUTES_MIN_I and not self._shared
        # Fused shared expert (tune.stream_fused_shared): the last column of mid, blocks of expert E in both kernels.
        fused = self._fused_shared(M)
        spread = int(STREAM_SHARED_SPREAD) if fused else 0
        # Few shared blocks stream their weights like the routed ones; many re-read them from the caches.
        aux = 2 if fused and -(-M // block_m) <= STREAM_SHARED_NT_MAX_BLOCKS else 0
        cols = topk + int(fused)
        # ag_rs with the fused shared expert (tune.dp_stream_qout): the Gate/Up writes the FP8 mid and its row scales.
        qout = home is not None and fused and not atomic and bool(_by_batch(t.dp_stream_qout, M))
        # The H-split (tune.dp_stream_hsplit, kernels.md 3.5 E2): the deterministic sort with compact block starts,
        # the mid quantized per 1 x 128 group of the I slice into the landing (QLAND).
        hs = qout and self._stream_hsplit_of(M)
        sort, loc_ids, xq, xs = self._prep(
            x, tw, ids, block_m, out, atomic, xs, fused=fused, det=hs, cstart=hs, entry=entry
        )
        task_num = sort[2].numel()
        rows = task_num * block_m
        routes = None
        if not atomic and not hs:
            routes = torch.empty(
                (rows + (M if fold else 0), H), dtype=torch.bfloat16, device=dev
            )
        if fold:
            fold.start(xq, xs, routes[rows:], loc_ids, rows)
        unpad = _unpad_inter(w)
        gateup = _stream_gateup_kernel(
            2 * I,
            H,
            cols,
            block_m,
            E,
            self._limit,
            dev.index,
            inter=unpad,
            w16=w.w1_w16,
            shared=fused,
            spread=spread,
            aux=aux,
            xcds=self._tune().xcds if fused and STREAM_SHARED_XCD else 0,
            ag=cfg.world_size if ag else 0,
            ag_from=ag[1] if ag else 0,
            waves=dict(t.stream_gateup_waves).get(block_m, 0) if fused else 0,
            rxcd=rxcd,
            qout=qout,
            qland=(stream.land_row_bytes(I), STREAM_HSPLIT_CHB[block_m]) if hs else None,
        )
        sh = "_sh" if fused else ""
        sw1 = (w.shared_w1_s, w.shared_w1_scale) if fused else ()
        sw2 = (w.shared_w2_s, w.shared_w2_scale) if fused else ()
        limit, fuses = self._limit_of(M), self._fuses(M)
        if hs:
            # this rank's landing slot by compact row (the Gate/Up quantizes into it, the SDMA sends it on)
            land = self._stream_hsplit_send(M, block_m, sort, limit)
            qsync = self._q_sync(task_num * (I // 128), "_qsyncs_g")
            quant = (self._ws.gcnt, qsync, self._err, limit, self._cs)
            mid = land
        elif qout:
            mq = torch.empty((M * cols, I), dtype=torch.float8_e4m3fnuz, device=dev)
            ms = torch.empty((M * cols,), dtype=torch.float32, device=dev)
            quant = (ms, self._q_sync(task_num), self._err, limit)
            mid = mq
        else:
            mid = torch.empty((M, cols, I), dtype=torch.float32, device=dev)
            quant = ()
        args = (xq, w.w1, w.w1_delta, mid, sort[0], sort[2], sort[3], w.w1_scale, xs)
        name = f"a8w4_gateup_stream_bm{block_m}{sh}"
        entry = ()
        if ag:
            assert fused and not fold, "the fused entry: only the Gate/Up reads x"
            entry = (ws.qtab, ws.qepoch, self._err, ag[0], cfg.rank, limit)
            name += "_ag"
        if qout:
            name += "_q"
        if hs:
            name += "_h"
        self._launch(name, gateup, *args, M, *sw1, *entry, *quant, task_num)
        if fold:
            fold.fork()
        if not qout:
            mq, ms = self._quantize(mid, M * cols, I, "f32")
        if hs:
            self._stream_hsplit(M, block_m, sort, loc_ids, home, limit, aux, rxcd)
            return True
        down = (mq, w.w2, w.w2_delta, out if atomic else routes, *sort, w.w2_scale)
        spec = None
        if fuses and home is None:
            spec = self._down_tp(t.stream, M, COPY=int(atomic))
        elif fuses and _by_batch(t.dp_stream_tp, M):
            # ag_rs (tune.dp_stream_tp): the cross-rank sum in the Down too, owned by the tokens' home ranks.
            over = _by_batch(t.dp_stream_tp, M)
            over = {**_HOME_OWNERS, **(over if isinstance(over, dict) else {})}
            spec = self._down_tp(t.stream, M, COPY=int(atomic), **over)
        kernel = _stream_down_kernel(
            H,
            I,
            cols,
            block_m,
            E,
            atomic,
            dev.index,
            t.stream_slim,
            unpad,
            spec,
            t.xcds,
            w.w2_w16,
            fused,
            spread,
            aux,
            fused and STREAM_SHARED_XCD_DOWN,
            rxcd=rxcd if spec is None or STREAM_TP_XCD else 0,
        )
        if spec is not None:
            # The streamed Down_tp: the Down with the cross-rank sum of each column block, then the gather (ag_rs:
            # the wait for this rank's tokens' sums in home).
            if fold:
                fold.join()
            dst = out if home is None else home
            sync = (ws.ctr, ws.tab2, ws.epoch2, self._err, cfg.rank, ws.tpq, limit)
            name = spec.down_name("stream", block_m) + sh
            self._launch(
                name, kernel, *down, ms, M, loc_ids, dst, *sync, *sw2, task_num
            )
            self._gather(M, spec, dst, limit)
            return True
        name = f"a8w4_down_stream_bm{block_m}{sh}"
        self._launch(name, kernel, *down, ms, M, *sw2, task_num)
        if fold:
            fold.join()
        dest = "ar" if home is None else "dp"
        target = out if home is None else home
        if fuses:
            # reduce_flag: each tile's partials (and routes) summed by its owner rank.
            tt = host.tile_tokens(M, H)
            topk_r = 0 if atomic else loc_ids.shape[1]
            world = cfg.world_size
            tiles = -(-M // tt) if home is None else world * -(-(M // world) // tt)
            owners = {} if home is None else _HOME_OWNERS
            launch = cross_rank.compile_reduce_flag(
                WORLD=world, H=H, TOPK=topk_r, TT=tt, **owners
            )
            first = (ws.epoch, out) if atomic else (loc_ids, routes)
            sync = (ws.tab, ws.epoch, self._err, M, cfg.rank, ws.slots, limit, tiles)
            name = cross_rank.reduce_flag_name(topk_r, dest)
            self._launch(name, launch, *first, target, *sync)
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
            name = cross_rank.moesum_lamport_name(dest)
            self._launch(name, launch, loc_ids, routes, target, *sync)
            return True
        assert atomic, "routes written by sorted row need a fused sum"
        return False

    def _stream_hsplit_send(self, M, block_m, sort, limit):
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
        self._launch(midag.SEND_NAME + f"_bm{block_m}_cs", send, *args)  # the kernel's symbol
        return ws.hland.view(-1)[cfg.rank * cap * rowb :]

    def _stream_hsplit_rows(self):
        # The stream H-split landing's rows a slot: every route row (and the fused shared one) of the stream tier's
        # largest H-split batch (_stream_rows) of up to max_local_tokens a rank.
        cfg, w, t = self.cfg, self._weights, self._tune()
        rows = (self._w2h_only and t.dp_w2h_stream_max_rows) or t.dp_stream_hsplit_max_rows or _stream_max_rows(
            cfg.model_dim, w.inter_padded, t.dp_stream_max_rows or t.stream_max_rows
        )
        m = min(cfg.max_local_tokens * cfg.world_size, rows * w.experts // cfg.topk)
        return m * self._width()

    def _stream_hsplit(self, M, block_m, sort, loc, home, limit, aux, rxcd):
        # After the H-split's Gate/Up: the Down of this rank's H / world columns over the whole K (every rank's
        # quarter of the mid from the landing, each block once its chunks landed; the routed rows' w2h, the shared
        # ones' _sw2s), the other ranks' tokens' route sums (X), pushed by SDMA to their home ranks, then Y: this
        # rank's tokens' sums + the pushed ones (the fused shared expert is a route of both).
        cfg, w, ws, dev, t = self.cfg, self._weights, self._ws, self.device, self._tune()
        world, rank, H, I = cfg.world_size, cfg.rank, cfg.model_dim, w.inter_padded
        hn, m, cols = H // world, M // world, loc.shape[1]
        task_num = sort[2].numel()
        rowb = stream.land_row_bytes(I)
        waves, r, la = STREAM_HSPLIT_DOWN[block_m]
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
            XCDS=t.xcds,
            SHARED=True,
            SHARED_AUX=aux,
            SHARED_XCD=STREAM_SHARED_XCD_DOWN,
            RXCD=rxcd,
            ROWB=rowb,
        )
        routes = torch.empty((task_num * block_m, hn), dtype=torch.bfloat16, device=dev)
        w2h = self._w2h_g
        args = (ws.hland, w2h[0], w2h[1], routes, *sort, w2h[2], M, ws.gflags, ws.gepoch, self._err, rank,
                self._stream_hsplit_rows() * rowb, limit, self._cs, *self._sw2s, task_num)
        self._launch(f"a8w4_down_stream_h_bm{block_m}_sh_g128", down, *args)
        ws.add_push(cfg.max_local_tokens * hn * 2)
        need = cfg.max_local_tokens * world * hn
        if getattr(self, "_hs_stage", None) is None or self._hs_stage.numel() < need:
            self._hs_stage = torch.empty((need,), dtype=torch.bfloat16, device=dev)
        stage = self._hs_stage[: M * hn].view(M, hn)
        rs = _kernel(hsplit.compile_route_sum, dev.index, N=hn, TOPK=cols, COLS=cols, RS=False, TW=False)
        self._launch(hsplit.ROUTE_SUM_NAME + "_s", rs, routes, loc, routes, routes, stage, M, rank)
        push = _kernel(
            midag.compile_push, dev.index, WORLD=world, BYTES=m * hn * 2, STRIDE=ws.gpush.shape[1], OFF=0, GROUP=0
        )
        self._launch(midag.PUSH_NAME, push, ws.gsdma.desc, stage, ws.gptab, ws.gepoch, rank)
        y = _kernel(
            hsplit.compile_y, dev.index, WORLD=world, NP=hn, STRIDE=ws.gpush.shape[1],
            GROUPS=((0, hn, 0, midag.PUSHED),), TOPK=cols, COLS=cols, RS=False, TW=False, SH=False,
            WGS=4 * _cu_count(dev),
        )
        args = (ws.gpush, home, home, ws.gflags, ws.gepoch, self._err, routes, loc, routes, routes, M, rank, limit)
        self._launch(hsplit.Y_NAME + "_s", y, *args)

    def _ar_tokens(self):
        # The rows of a w2h_only layer's ar stream H-split batch at most (its landing and exit inbox, add_har): the
        # stream tier's last batch, or the layer's rows if fewer; _stream_ar runs larger batches in chunks.
        cfg, w = self.cfg, self._weights
        rows = _stream_max_rows(cfg.model_dim, w.inter_padded, self._tune().stream_max_rows)
        return min(cfg.max_local_tokens * cfg.world_size, rows * w.experts // cfg.topk)

    def _stream_ar(self, x, tw, ids, out):
        # A w2h_only ar layer past the decode tier: the ar stream H-split (kernels.md 3.5 E3), a batch past _ar_tokens
        # in equal chunks of at most that many rows.
        M, cap = x.shape[0], self._ar_tokens()
        chunks = -(-M // cap)
        step, limit = -(-M // chunks), self._limit_of(M)
        for r in range(0, M, step):
            part = slice(r, min(M, r + step))
            self._stream_ar_batch(x[part], tw[part], ids[part], out[part], limit)
        return True

    def _stream_ar_batch(self, x, tw, ids, out, limit):
        # Every rank sorts all M rows; its Gate/Up quantizes its I slice's mid per row (row_quant_fp8's bits) into
        # every rank's landing (QPUSH, by route); the Down H takes the whole K of its H / world columns (w2h, the
        # shared rows _sw2s) as the rows land; the exit sums each token's routes and concatenates the ranks' columns.
        cfg, w, ws, t, dev = self.cfg, self._weights, self._ws, self._tune(), self.device
        M, H = x.shape
        world, rank, I, E = cfg.world_size, cfg.rank, w.inter_padded, w.experts
        hn, cols = H // world, self._width()
        block_m = _stream_block_m(M, cfg.topk, E, t.stream_bm_rows)
        sort, loc, xq, xs = self._prep(x, tw, ids, block_m, out, False, None, fused=True)
        task_num = sort[2].numel()
        aux = 2 if -(-M // block_m) <= STREAM_SHARED_NT_MAX_BLOCKS else 0
        rxcd = _by_batch(t.dp_stream_xcd_chunk, M)
        rowb, slot = stream.ar_land_row_bytes(I), ws.arland.shape[2]
        gateup = _stream_gateup_kernel(
            2 * I,
            H,
            cols,
            block_m,
            E,
            self._limit,
            dev.index,
            inter=_unpad_inter(w),
            w16=w.w1_w16,
            shared=True,
            spread=int(STREAM_SHARED_SPREAD),
            aux=aux,
            xcds=t.xcds if STREAM_SHARED_XCD else 0,
            waves=dict(t.stream_gateup_waves).get(block_m, 0),
            rxcd=rxcd,
            qout=True,
            qpush=(rowb, world),
        )
        qsync = self._q_sync(task_num)
        args = (xq, w.w1, w.w1_delta, ws.arland[0, rank], sort[0], sort[2], sort[3], w.w1_scale, xs, M)
        quant = (qsync, qsync, self._err, limit, ws.arptab, ws.arlpar, world * slot)
        name = f"a8w4_gateup_stream_bm{block_m}_sh_q_h_ar"
        self._launch(name, gateup, *args, w.shared_w1_s, w.shared_w1_scale, *quant, task_num)
        waves, r, la = _by_batch(STREAM_HSPLIT_AR_DOWN[block_m], M)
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
            XCDS=t.xcds,
            SHARED=True,
            SHARED_AUX=aux,
            SHARED_XCD=STREAM_SHARED_XCD_DOWN,
            RXCD=rxcd,
            AR=True,
        )
        routes = torch.empty((task_num * block_m, hn), dtype=torch.bfloat16, device=dev)
        w2h, par = self._w2h_g, ws.arlpar
        args = (ws.arland, w2h[0], w2h[1], routes, *sort, w2h[2], M, par, par, self._err, rank, slot, limit, sort[2])
        self._launch(f"a8w4_down_stream_h_bm{block_m}_sh_ar", down, *args, *self._sw2s, task_num)
        exit_ = _kernel(
            hsplit.compile_cat_lamport, dev.index, WORLD=world, NP=hn, COLS=cols, UNITS=ws.arupar.numel(), ROWB=rowb
        )
        sync = (ws.arxtab, ws.arupar, self._err, M, rank, limit, ws.arland, par, slot)
        self._launch(hsplit.CAT_NAME, exit_, loc, routes, out, *sync)

    def _prefill(self, x, tw, ids, out, home, xs, fold):
        cfg, w, ws, t = self.cfg, self._weights, self._ws, self._tune()
        M, H = x.shape
        topk, E, I, dev = cfg.topk, w.experts, w.inter_padded, self.device
        over = {} if home is None else {**_HOME_OWNERS, **_by_batch(t.dp_prefill, M)}
        spec = self._down_tp(t.prefill, M, **over)
        limit = self._limit_of(M)
        local = isinstance(fold, _SharedLocal)
        # C_s: the folded shared Down as more compute tasks of Down_tp (kernels.md 3.6).
        sc = fold is not None and not local and home is None
        sc = sc and 0 < t.shared_in_downtp_min_m <= M
        hsplit = home is not None and local and self._hsplit_of(M)
        loc_ids = fold.launch(M, 64, hsplit and HSPLIT_SH_LATE) if local else None
        sort, loc_ids, xq, xs = self._prep(x, tw, ids, 64, out, False, xs, loc_ids, det=hsplit)
        grid = sort[2].numel()
        rows = grid * 64
        chunk = _xcd_chunk(DOWN_XCD_CHUNK_H5120, H, M * topk)
        if local:
            routes = fold.routes
        else:
            base, extra = rows, (M if fold else 0)
            if sc:
                # Shared rows from the padded routed blocks' end, whole blocks (Down_tp's C_s output rows).
                per = t.xcds * max(chunk, 1)
                base, extra = -(-grid // per) * per * 64, -(-M // 64) * 64
                fp8, f32 = torch.float8_e4m3fnuz, torch.float32
                a2 = torch.empty((M * (topk + 1), I), dtype=fp8, device=dev)
                s2 = torch.empty((M * (topk + 1),), dtype=f32, device=dev)
                fold.c_out = (a2[M * topk :], s2[M * topk :])
            routes = torch.empty((base + extra, H), dtype=torch.bfloat16, device=dev)
            if fold:
                fold.start(xq, xs, routes[base:], loc_ids, base)
        if hsplit:
            self._prefill_hsplit(M, xq, xs, sort, loc_ids, tw, routes, home, fold, limit)
            return
        mid = torch.empty((M * topk, I), dtype=torch.bfloat16, device=dev)
        persist = _gateup_persist(H, I, E, M * topk)
        if home is not None and t.dp_gateup_persist is not None:
            persist = bool(_by_batch(t.dp_gateup_persist, M))
        xcds = {} if t.xcds == common.XCDS else {"XCDS": t.xcds}
        w1_16 = {"W16": True} if w.w1_w16 else {}
        gateup = _kernel(
            compile_a8w4_gemm1,
            dev.index,
            N=2 * I,
            K=H,
            TOPK=topk,
            E=E,
            SWIGLU_LIMIT=self._limit,
            XCD_CHUNK=(
                0 if persist else _xcd_chunk(t.gateup_xcd_chunk or GATEUP_XCD_CHUNK_H5120, H, M * topk)
            ),
            PERSIST=int(persist),
            **xcds,
            **w1_16,
        )
        name = "a8w4_gateup_prefill_bm64_bn128_tk128"
        if self._xag:
            self._x_wait(M, limit)
        self._launch(
            name, gateup, xq, w.w1, w.w1_delta, mid, *sort, w.w1_scale, xs, M, grid
        )
        if fold:
            fold.fork()
        quant = (a2[: M * topk], s2[: M * topk]) if sc else None
        mq, ms = self._quantize(mid, M * topk, I, "bf16", quant)
        if fold:
            fold.join()
        w16 = {"W16": True} if w.w2_w16 else {}
        if home is not None and t.dp_down_q16:
            w16["Q16"] = 1
        if sc:
            w16["SHARED_C"] = True
            mq, ms = a2, s2
        launch = _kernel(
            compile_a8w4_gemm2,
            dev.index,
            N=H,
            K=I,
            TOPK=topk,
            E=E,
            XCD_CHUNK=chunk,
            TP=spec,
            **xcds,
            **w16,
        )
        dst = out if home is None else home
        args = (mq, w.w2, w.w2_delta, routes, *sort, w.w2_scale, ms, loc_ids, M)
        sync = (dst, ws.ctr, ws.tab2, ws.epoch2, self._err, cfg.rank, ws.tpq, limit)
        name = spec.down_name("prefill", 64) + ("_sc" if sc else "")
        self._launch(name, launch, *args, *sync, grid)
        self._gather(M, spec, dst, limit)

    def _prefill_hsplit(self, M, xq, xs, sort, loc, tw, routes, home, fold, limit):
        # M5 (tune.dp_hsplit; kernels.md 3.5 E), x all-gathered by SDMA before it (_quant_gather, HSPLIT_XAG):
        # ag_send (an SDMA queue to each other rank POLLs the chunk counts, COPYs this rank's rows of its landing slot
        # to theirs, FENCEs their flags), the Gate/Up quantizing this rank's I slice of the mid into the slot, counting
        # the chunks: gateup_lm (HSPLIT_GU_LM: items of two sorted blocks of an expert x one 128-column group in sorted
        # order, HSPLIT_XAG 2: each once its expert's x rows landed; FP8 and 1 x 128 group scales), else the
        # persistent Gate/Up (QOUT: per 1 x 128 group in its epilogue, HSPLIT_G128; else BF16 by sorted row, the group
        # counting a block's last item quantizing the block per row: row_quant_fp8's FP8 and f32 scale), after x_wait
        # where HSPLIT_XAG is 1; per column group down_lm (every landed row, the whole K, this rank's H / world
        # columns: routes' first rows as [rows, H / world]), the route sums of the other ranks' tokens (route_sum; per
        # row: on the rows' scales), pushed by SDMA to their home ranks (compile_push); then the home's output in one
        # launch (Y): this rank's sums of its tokens, then every other rank's columns as they land, each + the shared
        # expert's rows.
        cfg, w, ws, dev, t = self.cfg, self._weights, self._ws, self.device, self._tune()
        world, rank, topk, E, I, H = cfg.world_size, cfg.rank, cfg.topk, w.experts, w.inter_padded, cfg.model_dim
        hn, m = H // world, M // world
        grid = sort[2].numel()
        rows = grid * 64
        cap = self._midag_ws()
        g128 = HSPLIT_G128
        g_rowb = I + 4 * (-(-I // 128))
        assert (self._w2h_g if g128 else self._w2h) is not None, "set_weights built the other HSPLIT_G128 order"
        rowb = g_rowb if g128 else HSPLIT_ROWB
        assert ws.growb >= rowb and (not g128 or ws.grows % 64 == 0), (ws.growb, rowb, ws.grows)
        assert midag.chunks_max(ws.grows, HSPLIT_CHB) <= midag.CH_MAX, ws.grows
        lm = self._hsplit_lm()
        send = _kernel(
            midag.compile_ag_send,
            dev.index,
            WORLD=world,
            ROWB=rowb,
            CHB=HSPLIT_CHB,
            NB=-(-I // 128) if lm else (2 * I // 128 if g128 else 4),
            IDLE=not self._xag,
        )
        args = (ws.gsdma.desc, sort[3], ws.gcnt, ws.gtab, ws.gepoch, self._err)
        self._launch(midag.SEND_NAME, send, *args, rank, ws.grows, limit)
        if self._xag == 1:
            self._x_wait(M, limit)
        land = ws.gland.view(-1)[rank * ws.grows * rowb :]
        if lm:
            cus = _cu_count(dev)
            assert gateup_lm.items_per_wg(2 * I, grid, HSPLIT_GU_XCD_CH, t.xcds, cus) <= gateup_lm.TW_MAX, grid
            gateup = _kernel(
                gateup_lm.compile_a8w4_gateup_lm,
                dev.index,
                N=2 * I,
                K=H,
                TOPK=topk,
                E=E,
                SWIGLU_LIMIT=self._limit,
                CHB=HSPLIT_CHB,
                XCD_CH=HSPLIT_GU_XCD_CH,
                XCDS=t.xcds,
                CUS=cus,
                **({"XRDY": 1, "WORLD": world} if self._xag == 2 else {}),
            )
            # the XCD queues' ticket counters: zero once here, the kernel leaves them zero
            if getattr(self, "_gu_tick", None) is None:
                self._gu_tick = torch.zeros((gateup_lm.TICK_WORDS,), dtype=torch.int32, device=dev)
            gu = (xq, w.w1, w.w1_delta, land, ws.gcnt, sort[0], sort[2], sort[3], w.w1_scale, xs, self._gu_tick, M)
            if self._xag == 2:
                gu = (*gu[:-1], ws.xrow, ws.xneed, ws.gflags, ws.gepoch, self._err, M, rank, limit)
            label = gateup_lm.kernel_name()
        else:
            gateup = _kernel(
                compile_a8w4_gemm1,
                dev.index,
                N=2 * I,
                K=H,
                TOPK=topk,
                E=E,
                SWIGLU_LIMIT=self._limit,
                PERSIST=1,
                COUNT=HSPLIT_CHB,
                QOUT=rowb,
                QOFF=midag.CH_MAX,
                **({} if t.xcds == common.XCDS else {"XCDS": t.xcds}),
                **({"W16": True} if w.w1_w16 else {}),
                **({"G128": 1} if g128 else {}),
            )
            mid = torch.empty((64, I) if g128 else (rows, I), dtype=torch.bfloat16, device=dev)
            gu = (xq, w.w1, w.w1_delta, mid, sort[0], ws.gcnt, *sort[2:], w.w1_scale, xs, land, self._err, M,
                  grid, limit)
            label = "a8w4_gateup_prefill_bm64_bn128_tk128_q"
        self._launch(label, gateup, *gu)
        tiles = torch.empty((grid,), dtype=torch.int32, device=dev)
        n_tiles = torch.empty((1,), dtype=torch.int32, device=dev)
        P = _by_batch(HSPLIT_P, M)
        lmt = _kernel(hsplit.compile_lm_tiles, dev.index, E=E, P=P)
        self._launch(hsplit.LM_TILES_NAME, lmt, sort[2], sort[3], tiles, n_tiles)
        if HSPLIT_SH_LATE:
            fold.down(after=True)
        c = routes[:rows].view(-1)[: rows * hn].view(rows, hn)
        if getattr(self, "_hs_rs", None) is None or self._hs_rs.numel() < cap:
            self._hs_rs = torch.empty((cap,), dtype=torch.float32, device=dev)
        w2h = self._w2h_g if g128 else self._w2h
        sync = (ws.gflags, ws.gepoch, self._err, self._hs_rs)
        rscale = self._hs_rs
        if g128:
            if getattr(self, "_hs_ones", None) is None or self._hs_ones.numel() < cap:
                self._hs_ones = torch.ones((cap,), dtype=torch.float32, device=dev)
            rscale = self._hs_ones
        ws.add_push(cfg.max_local_tokens * hn * 2)
        # Column groups (HSPLIT_GROUPS column blocks of 256 each): a group's C, the other ranks' route sums (stage
        # [M, its columns], written through: block h the sums of rank h's tokens), their push -- under the next
        # group's C; after the last push one Y: this rank's tokens' sums of all its columns + shared, then every
        # group's other ranks' blocks + shared as its push lands (L30: the slowest rank's chain is the exit).
        groups, cb0 = [], 0
        for ncb in _by_batch(HSPLIT_GROUPS, M):
            groups.append((cb0, ncb))
            cb0 += ncb
        assert cb0 * 256 == hn and len(groups) <= midag.PUSH_GROUPS, (groups, hn)
        if not HSPLIT_SH_LATE:
            fold.join()
        shared = routes[rows : rows + m]
        # The route sums' stage outlives the call: this rank's pushes may still read it when the call returns (the
        # peers wait for them, this rank does not); the next call writes it only after every peer's next Gate/Up.
        need = cfg.max_local_tokens * world * hn
        if getattr(self, "_hs_stage", None) is None or self._hs_stage.numel() < need:
            self._hs_stage = torch.empty((need,), dtype=torch.bfloat16, device=dev)
        landed, off = [], 0
        bal = HSPLIT_BALANCE and len(groups) > 1 and groups[-1][1] == 1
        for gi, (cb0, ncb) in enumerate(groups):
            one = len(groups) == 1
            whole = {}
            if bal and gi == len(groups) - 2:
                whole = {"EXTRA": groups[-1][0]}
            elif bal and gi == len(groups) - 1:
                whole = {"TRIM": True}
            lm = _kernel(
                down_lm.compile_a8w4_down_lm,
                dev.index,
                N=hn,
                K=world * I,
                P=P,
                XCDS=t.xcds,
                CUS=_cu_count(dev),
                XCD_CH=_cu_count(dev) // t.xcds if bal else HSPLIT_XCD_CH,
                ROWB=I if g128 else HSPLIT_ROWB,
                WORLD=world,
                CHB=HSPLIT_CHB,
                CH_MAX=midag.CH_MAX,
                **({} if one else {"CB0": cb0, "NCB": ncb}),
                **({"G128": 1, "GBLOCK": 1, **_by_batch(HSPLIT_G128_DOWN, M)} if g128 else {}),
                **whole,
            )
            args = (ws.gland, w2h[0], w2h[1], c, sort[0], sort[2], w2h[2], tiles, n_tiles, *sync, M, rank, ws.grows)
            self._launch(f"a8w4_down_lm{64 * P}_h" + ("" if one else f"_c{cb0}{ncb}"), lm, *args, limit)
            cols = ncb * 256
            stage = self._hs_stage[M * cb0 * 256 : M * (cb0 * 256 + cols)].view(M, cols)
            sub = {} if one else {"PITCH": hn, "COL0": cb0 * 256}
            rs = _kernel(hsplit.compile_route_sum, dev.index, N=cols, TOPK=topk, COLS=loc.shape[1], RS=not g128, **sub)
            name = hsplit.ROUTE_SUM_NAME + "_wt_rs" + ("" if one else f"_c{cb0 * 256}")
            self._launch(name, rs, c, loc, rscale, tw, stage, M, rank)
            nb = m * cols * 2
            push = _kernel(
                midag.compile_push, dev.index, WORLD=world, BYTES=nb, STRIDE=ws.gpush.shape[1], OFF=off, GROUP=gi
            )
            self._launch(midag.PUSH_NAME + (f"_g{gi}" if gi else ""), push, ws.gsdma.desc, stage, ws.gptab, ws.gepoch,
                         rank)
            landed.append((gi, off, cb0 * 256, cols))
            off += nb
        y = _kernel(
            hsplit.compile_y, dev.index, WORLD=world, NP=hn, STRIDE=ws.gpush.shape[1],
            GROUPS=tuple((col0, cols, off, midag.PUSHED + 4 * gi) for gi, off, col0, cols in landed), TOPK=topk,
            COLS=loc.shape[1], RS=not g128, WGS=4 * _cu_count(dev)
        )
        # The side stream writes routes' shared rows and loc's last column; before Y the current stream reads neither
        # (X: loc's routed slots only), so Y is where it waits for the chain.
        if HSPLIT_SH_LATE:
            fold.join()
        args = (ws.gpush, shared, home, ws.gflags, ws.gepoch, self._err, c, loc, rscale, tw, M, rank, limit)
        self._launch(hsplit.Y_NAME, y, *args)
        self._path.append("hsplit_y")

    def _down_tp(self, tiers, M, **over):
        # The Down_tp of a tune field for an M-row batch, over: more fields (None: the field has none).
        fields, cfg = _by_batch(tiers, M), self.cfg
        if fields is None:
            return None
        return down_tp.DownTP(
            WORLD=cfg.world_size, H=cfg.model_dim, TOPK=self._width(), **fields | over
        )

    def _gather(self, M, spec, out, limit):
        # After a streamed Down_tp: copy the rows the other ranks summed (OWN_HOME: wait for the owners only).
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
        self._launch(spec.gather_name(), gather, out, ws.tab2, *sync, grid)

    def _quant_gather(self, M, x_local, ids, tw, local=None, head=None, sort=False):
        # quant_ag: every rank's rows quantized as the tiers quantize x, with their routing, on every rank (the tune's
        # dp_entry_wgs past the decode tier: written by every rank straight into this rank's inbox on that many WGs;
        # dp_shared_preq with a _SharedLocal: this rank's rows quantized into its slot first, for the shared chain too;
        # head: only the rows' first head 1024-byte chunks sent, the stream Gate/Up sends the rest; HSPLIT_XAG on an
        # H-split batch: the rows sent by SDMA, quant_ag sends no chunk).
        cfg, ws, dev, t = self.cfg, self._ws, self.device, self._tune()
        m, width = x_local.shape[0], ids.shape[1]
        wgs = (_by_batch(t.dp_entry_wgs, self._entry_rows(M)) or 0) if M > t.decode_max_m else 0
        xag, hsplit = 0, local is not None and self._hsplit_of(M)
        if HSPLIT_XAG and wgs and local is not None and (hsplit or 0 < t.dp_xag_min_m <= M):
            xag = 2 if HSPLIT_XAG == 2 and hsplit and self._hsplit_lm() else 1
        preq = bool(wgs and local is not None and (xag or _by_batch(t.dp_shared_preq, M)))
        assert wgs or head is None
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
            local.quantized(*self._quantize(x_local, m, cfg.model_dim, "bf16", out))
        if xag:
            # this rank's rows to every peer by SDMA (2: in their order of x_order, staged), quant_ag sends their scales
            # and routing (and publishes x_order's tables); the SDMA queues and flags (Workspace.add_xag), the
            # H-split's landing on its first batch only
            if hsplit:
                self._midag_ws()
            else:
                ws.add_xag()
            src = xq[cfg.rank * m : (cfg.rank + 1) * m]
            if xag == 2:
                ws.add_xorder(self._weights.experts)
                perm = ws.xperm[:m]
                order = _kernel(midag.compile_x_order, dev.index, WORLD=cfg.world_size, TOPK=cfg.topk, COLS=width,
                                E=self._weights.experts)
                self._launch(midag.XORDER_NAME, order, ids, perm, ws.xtab, cfg.rank, m)
                rows, src = src.view(torch.int64), ws.xstage[:m]
                torch.index_select(rows, 0, perm, out=src.view(torch.int64))
            send = _kernel(midag.compile_x_send, dev.index, WORLD=cfg.world_size, H=cfg.model_dim,
                           CROWS=HSPLIT_XAG_ROWS, BUMP=int(not hsplit))
            args = (ws.gsdma.desc, src, ws.qtab, ws.gtab, ws.gepoch, self._err, cfg.rank, m, self._limit_of(M))
            self._launch(midag.XSEND_NAME, send, *args)
            head, wgs, self._xag = 0, HSPLIT_XAG_WGS, xag
        grid = cross_rank.ag_grid(m, *([wgs] if wgs else []))
        sync = (cfg.rank, self._limit_of(M), grid)
        if sort:
            # launched as the stream tier's sort's first workgroups (_prep): the DIRECT entry, its routes first
            assert wgs and not preq and not xag and grid <= cross_rank.AG_SORT_NWG, (wgs, preq, xag, grid)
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
        self._launch(cross_rank.ag_name(preq, head is not None), launch, *args, *sync)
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
        if self._shared:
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
        capture changes it -- ``LayerTune.decode_max_m_graph``; ag_rs: every M_r in it), building the workspace buffers
        their tiers take on a first batch (the H-splits'), then check every rank's watchdog, ``reset()`` and retry
        once on a timeout. Raises ValueError for a fused tail and RuntimeError when the warm-up launches time out
        twice.
        """
        if tail or tail_bf16:
            raise ValueError("MegaMoeTPGfx942: no fused tail (gfx950 ag_rs only)")
        if not warmup:
            return
        cfg, tune = self.cfg, self._tune()
        ts = [local_tokens] if isinstance(local_tokens, int) else list(local_tokens)
        tp = cfg.world_size
        if cfg.comm_mode == "ag_rs":
            batches = [(cfg.rank * t, t) for t in sorted({t for t in ts if t > 0})]
        else:
            ms = {m for t in ts for m in range((t - 1) * tp + 1, t * tp + 1) if m > 0}
            batches = [(0, m) for m in sorted(ms)]
        # ar: the batches that leave the decode tier inside CUDA graph capture, once more on the stream tier
        lo = self._graph_max_m() if cfg.comm_mode == "ar" else None
        graph = [(s, m) for s, m in batches if lo is not None and lo < m <= tune.decode_max_m]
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
            self._ws = None
        if self._comm is not None:
            host.release(self._comm_key)
            self._comm = None
