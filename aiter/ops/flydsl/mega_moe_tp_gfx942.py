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
    decode_tp,
    down_tp,
    layer_comm,
    layer_workspace,
    quant_ag_tp,
    sum_tp,
    tp_reduce,
)
from .kernels.mega_moe_tp_gfx942.a8w4 import (
    chunks_a8w4,
    decode_a8w4,
    shared_a8w4,
    stream_a8w4,
)
from .kernels.mega_moe_tp_gfx942.a8w4 import common_a8w4 as layout
from .kernels.mega_moe_tp_gfx942.a8w4.gemm1_a8w4 import compile_a8w4_gemm1
from .kernels.mega_moe_tp_gfx942.a8w4.quant_a8w4 import compile_row_quant_fp8
from .kernels.mega_moe_tp_gfx942.a8w4.weights import (
    SHARED_NAMES,
    prepare_moe_a8w4_ptpc_weight,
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

# Dispatch and kernel options (README 3.1, kernels.md 1.4 and section 3); tuned for the layers of SUPPORTED only.
FUSED_MIN_BYTES = {2: 2 << 20, 4: 1 << 20}
DECODE_TP_PREQUANT_MIN_M = 3
DECODE_TP_DEFER_MIN_M = 2
DECODE_SHARED_MIXED_TP_MAX_WORK = 10368
STREAM_ROUTES_MIN_I = 512
STREAM_MAX_ROWS = 44
STREAM_MAX_ROWS_FUSED_QUANT = 56
STREAM_BM32_ROWS = 28
STREAM_MAX_ROWS_H5120 = 24
STREAM_H5120_MIN_ROUTES = 4096
STREAM_UNPAD_QUANT_MIN_BM = 64
STREAM_DOWN_PREFETCH = 4
STREAM_DOWN_PREFETCH_SMALL = 2
STREAM_DOWN_W_AUX = 0
STREAM_DOWN_W_AUX_H5120 = 2
STREAM_GATEUP_SYNC = 2
STREAM_GATEUP_PREFETCH = 5
STREAM_GATEUP_W_AUX = 2
STREAM_GATEUP_ACT_BYTES_H5120 = 16
GATEUP_XCD_CHUNK_H5120 = 1
DOWN_XCD_CHUNK_H5120 = 4
XCD_MIN_ROUTES_H5120 = 16384
GATEUP_PERSIST_MIN_ROUTES = 65536
GATEUP_FEW_WAVES_MIN_E = 256
GATEUP_FEW_WAVES_MIN_ROUTES = 98304
DOWN_TWO_PASS_MIN_WGS = 80
GATHER_ITEMS = 4
GATHER_FROM = 2048
SHARED_GEMM_CHUNK_BYTES = 40960 * 5120
SHARED_DOWN_MIN_M = 1024
SHARED_MID_WAVE_ROW_MAX_M = 512
# The kernels address activations, the intermediate and its quantization with 32-bit byte offsets.
_MAX_BYTES = 1 << 31


@dataclasses.dataclass(frozen=True)
class DownSpec:
    NSPLIT: int
    NX: int
    NY: int
    TT: int
    fields: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class ChunkSpec:
    min_m: int
    fracs: tuple
    fields: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class ArTune:
    prefill: object = None
    prefill_tune: object = None
    stream: object = None
    chunks: ChunkSpec | None = None
    mid_max_m: int = 0


@dataclasses.dataclass(frozen=True)
class DpTune:
    prefill_fields: dict = dataclasses.field(default_factory=dict)
    prefill_tune: object = None


@dataclasses.dataclass(frozen=True)
class LayerTune:
    decode_max_m: int  # at most decode_tp.MAX_M
    stream_pipe: bool = False
    stream_slim: bool = False
    ar: ArTune = dataclasses.field(default_factory=ArTune)
    dp: DpTune = dataclasses.field(default_factory=DpTune)


_DOWN_TUNE_TP4 = {"PRO": 1, "LAS": 1, "WPE": 4}
_DOWN_TUNE_TP4_WIDE = {"NSPLIT": 4, "CW": (2, 1, 1, 1)}
_STREAM_TIER_TP = DownSpec(5, 16, 8, 8, {"UX": 1, "NXT": 128, "NYT": 64})
_STREAM_TIER_H5120 = DownSpec(5, 16, 8, 8, {"NXT": 128, "NYT": 64})
_HOME_OWNERS = {"OWNER": down_tp.OWN_HOME}
_DOWN_TUNE_DP4 = {"NSPLIT": 4, "CW": (4, 3, 2, 1)}
# The folded shared expert's preshuffle GEMM tiles by (N, K): (from M rows, (tile_m, tile_n, tile_k)), increasing.
SHARED_GEMM = {(1152, 5120): ((4096, (64, 192, 256)),)}
# TUNE[(world size, hidden size)]: a field given as pairs (largest batch or None, value) takes the first one M fits.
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
# (world_size, model_dim, experts, topk, this rank's inter_dim, a shared expert) -> comm modes; others are rejected.
SUPPORTED = {
    (2, 2560, 513, 11, 320, False): ("ar",),  # Qwen3.8 TP2
    (4, 2560, 513, 11, 160, False): ("ar",),  # Qwen3.8 TP4
    (4, 5120, 384, 6, 576, True): ("ar", "ag_rs"),  # DeepSeek-V4.1 TP4
    (4, 5120, 128, 3, 576, True): ("ar", "ag_rs"),  # DeepSeek-V4.1's MTP layer TP4
}


def mega_moe_tp_gfx942_supported(gfx: str | None = None) -> bool:
    """Whether this device (or ``gfx``) runs ``MegaMoeTPGfx942``: gfx942."""
    return (get_gfx_runtime() if gfx is None else gfx) == "gfx942"


def _check_supported(cfg, shared):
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


def _unshuffle_weight(
    w, rows, cols_bytes
):  # inverse of shuffle_weight(layout=(16, 16))
    t = w.view(torch.uint8).reshape(w.shape[0], rows // 16, cols_bytes // 16, 16, 16)
    return t.permute(0, 1, 3, 2, 4).reshape(w.shape[0], rows, cols_bytes)


def _unshuffle_scale(s, experts, rows, groups):  # inverse of e8m0_shuffle
    m = experts * rows
    sm, sn = -(-m // 256) * 256, -(-groups // 8) * 8
    if s.dim() != 2 or tuple(s.shape) != (sm, sn):
        raise ValueError(
            f"expected an e8m0_shuffle'd scale of shape ({sm}, {sn}), got {tuple(s.shape)}"
        )
    t = s.view(torch.uint8).reshape(sm // 32, sn // 8, 4, 16, 2, 2)
    t = t.permute(0, 5, 3, 1, 4, 2).reshape(sm, sn)
    return t[:m, :groups].reshape(experts, rows, groups)


def _by_batch(spec, M):
    if isinstance(spec, tuple) and spec and isinstance(spec[0], tuple):
        return next((t for up_to, t in spec if up_to is None or M <= up_to), None)
    return spec


def _down_tp(world, H, topk, M, spec, tune=None, **over):
    s = _by_batch(spec, M)
    if s is None:
        return None
    fields = {"NSPLIT": s.NSPLIT, **(_by_batch(tune, M) or {}), **s.fields, **over}
    return down_tp.DownTP(
        WORLD=world, H=H, TOPK=topk, TT=s.TT, NX=s.NX, NY=s.NY, **fields
    )


def _chunk_starts(M, unit, fracs):
    starts = [0]
    for f in fracs:
        first = round(M * f / unit) * unit
        if starts[-1] < first < M:
            starts.append(first)
    return tuple(starts)


def _wait_limit(seconds):
    return max(1, math.ceil(seconds * _TIMER_HZ / tp_reduce.LIMIT_TICKS))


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


def _stream_fused_quant(inter, block_m, hidden):
    return block_m > 16 and hidden < 4096 and 8 * (inter // 64) * (block_m // 16) <= 96


def _stream_quant(inter, block_m, hidden, real=None):
    if real is not None and real < inter and block_m < STREAM_UNPAD_QUANT_MIN_BM:
        return False
    return _stream_fused_quant(inter, block_m, hidden)


def _stream_down_shared(N, K, block_m):
    return (
        block_m >= 32
        and N % 512 == 0
        and stream_a8w4.down_stream_lds(K, block_m, W=4, R=8, ATOMIC=True)
        <= layout.LDS_BYTES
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


def _stream_max_rows(hidden, inter, routes):
    if hidden >= 5120 and routes >= STREAM_H5120_MIN_ROUTES:
        rows = STREAM_MAX_ROWS_H5120
    elif _stream_fused_quant(inter, 64, hidden):
        rows = STREAM_MAX_ROWS_FUSED_QUANT
    else:
        rows = STREAM_MAX_ROWS
    if inter >= 512:
        shared = _stream_down_shared(hidden, inter, 64)
        return min(rows, STREAM_MAX_ROWS if shared else STREAM_BM32_ROWS)
    return rows


def _stream_block_m(tokens, topk, experts):
    rows = tokens * topk / experts
    if rows <= 12:
        return 16
    return 32 if rows <= STREAM_BM32_ROWS else 64


def _stream_gateup_unpad(tile, inter):
    # The light waves over the real 16-row blocks only: the fewest waves from the padded W on that divide them.
    if tile.get("QUANT") or tile["ACT_STEPS"] > 1:
        return None
    blocks = -(-inter // 16)
    for w in range(tile["W"], 2 * tile["W"] + 1):
        if blocks % w == 0:
            return dict(tile, W=w, I_REAL=inter)
    return None


@functools.cache
def _stream_gateup_kernel(N, K, topk, block_m, experts, limit, device, *, inter=None):
    wide = block_m == 64 and K % 128 == 0
    if _stream_quant(N // 2, block_m, K, inter):
        G = N // 2 // 64
        tile = dict(G=G, PREFETCH=(4, 3), QUANT=True, SHARE=G <= 4)  # noqa: C408
        if wide and G <= 4:
            tile.update(ACT_STEPS=2, LUT_LDS=False)
    else:
        W = 8 if block_m > 16 and (N // 2) % 128 == 0 else 4
        steps = max(STREAM_GATEUP_ACT_BYTES_H5120 * W // block_m, 1) if K >= 5120 else 1
        tile = dict(  # noqa: C408
            G=1,
            W=W,
            PREFETCH=(STREAM_GATEUP_PREFETCH, STREAM_GATEUP_PREFETCH),
            SYNC=STREAM_GATEUP_SYNC,
            ACT_STEPS=max(steps, 2) if wide else steps,
            LUT_LDS=not wide,
        )
    if inter is not None and inter < N // 2:
        tile = _stream_gateup_unpad(tile, inter) or tile
    return stream_a8w4.compile_a8w4_gateup_stream(
        N=N,
        K=K,
        TOPK=topk,
        BLOCK_M=block_m,
        E=experts,
        W_AUX=STREAM_GATEUP_W_AUX,
        SWIGLU_LIMIT=limit,
        **tile,
    )


@functools.cache
def _stream_down_kernel(
    N, K, topk, block_m, experts, atomic, device, pipe, slim, k_real
):
    shared, eight, options = _stream_down_params(N, K, block_m, slim)
    tile = dict(R=4, W=8) if eight else dict(R=8, W=4) if shared else {}  # noqa: C408
    return stream_a8w4.compile_a8w4_down_stream(
        N=N,
        K=K,
        TOPK=topk,
        BLOCK_M=block_m,
        E=experts,
        ATOMIC=atomic,
        **options,
        **tile,
        **({"PIPE": True} if pipe else {}),
        **({} if k_real is None else {"K_REAL": k_real}),
    )


def _prefill_two_pass(tokens, topk, experts, block_m, nsplit):
    blocks = min(tokens * topk, experts * -(-tokens * topk // (experts * block_m)))
    return blocks * nsplit > DOWN_TWO_PASS_MIN_WGS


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


_SIDE_STREAMS = {}


def _side_stream(device):
    stream = _SIDE_STREAMS.get(device.index)
    if stream is None:
        stream = _SIDE_STREAMS[device.index] = torch.cuda.Stream(device=device)
    return stream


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


def _shared_down_config(M, N, K):
    # (PAIRS, OUT_AUX[, WAVES]) of shared_a8w4.compile_shared_down, or None: the preshuffle GEMM.
    if M < SHARED_DOWN_MIN_M:
        return None
    cus = _cu_count(torch.cuda.current_device())
    if M < 8192:
        best = None
        for config, cols, cost in (
            ((4, 2), 1024, 4),
            ((10, 2), 1280, 4),
            ((4, 2, 4), 512, 5),
        ):
            blocks = -(-M // 64) * (N // cols)
            slots = -(-blocks // cus) * cus
            if best is None or slots * cols * cost < best[1] * best[2] * best[3]:
                best = (config, slots, cols, cost, blocks)
        return None if best[4] * 4 * 8 < best[1] * best[3] * 5 else best[0]
    if shared_a8w4.shared_down_pp_supported(N, K):
        tiles = -(-M // 256) * (N // 1024)
        wgs = min(tiles, cus - cus % (N // 1024))
        if tiles >= 2 * cus and tiles * 8 >= -(-tiles // wgs) * wgs * 7:
            return 0, 2
    return (10 if M <= 16384 else 20), 2


def _shared_down(mq, wq, m_scale, w_scale, out, inter):
    # The shared Down GEMM over the useful K (inter) in chunks; the same bits as the preshuffle GEMM.
    from aiter.ops.flydsl.gemm_kernels import PRESHUFFLE_M_MAX

    M, KP = mq.shape
    N = wq.shape[0]
    if M > PRESHUFFLE_M_MAX:
        for r in range(0, M, PRESHUFFLE_M_MAX):
            c = slice(r, min(r + PRESHUFFLE_M_MAX, M))
            _shared_down(mq[c], wq, m_scale[c], w_scale, out[c], inter)
        return
    config = _shared_down_config(M, N, inter)
    if config is None:
        _shared_gemm(mq, wq, m_scale, w_scale, out)
        return
    pairs, aux, *waves = config
    if not waves:
        waves = [8 if inter > 384 and pairs == 4 and N % 1024 == 0 else 4]
    wide = {"WAVES": 8, "LDS_ACTS": True} if waves[0] == 8 else {}
    kernel = _kernel(
        shared_a8w4.compile_shared_down,
        mq.device.index,
        N=N,
        K=inter,
        KP=KP,
        PAIRS=pairs,
        OUT_AUX=aux,
        **wide,
    )
    args = (mq, m_scale, wq, w_scale, out)
    _run_compiled(kernel, *map(_arg, args), M, current_stream_arg(mq.device))


class _SharedFold:
    # The shared expert as one more route of the routed experts' last reduction (kernels.md 3.6): its Gate/Up GEMM,
    # shared_fold_mid and Down GEMM write M rows of the routes buffer from the routed path's FP8 input. With a side
    # stream: start records the dependency on the current stream, fork issues the chain there (after the routed
    # Gate/Up launch), join makes the current stream wait for it (before the kernel that reads its rows).
    def __init__(self, layer, tw, ids, side):
        self.layer, self.tw, self.ids, self.side = layer, tw, ids, side
        self.current = torch.cuda.current_stream(layer.device)
        self.pending = None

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
        mq = torch.empty((M, kp), dtype=torch.float8_e4m3fnuz, device=dev)
        ms = torch.empty((M, 1), dtype=torch.float32, device=dev)
        lanes = (
            64
            if M <= SHARED_MID_WAVE_ROW_MAX_M
            else shared_a8w4.mid_row_lanes(w.inter_padded)
        )
        mid = _kernel(
            shared_a8w4.compile_shared_mid,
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
        down = (mq, w.shared_w2, ms, w.shared_w2_scale, out)
        _shared_down(*down, w.shared_w1.shape[0] // 2)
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


class MegaMoeTPGfx942:
    """One rank of a tensor-parallel MoE layer on gfx942 with ``MegaMoeTP``'s interface, for the layers of
    ``SUPPORTED``: every rank holds every expert and its slice of ``inter_dim``; the ranks' partial outputs are summed
    in f32 in rank order and rounded to BF16 once, fused into the last kernels (over hipIpc symmetric memory) from
    ``FUSED_MIN_BYTES`` of output on, else by an all-reduce after them.

    ``comm_mode="ar"``: every rank passes the same rows and routing and gets the whole output, bitwise the same on
    every rank. ``comm_mode="ag_rs"`` (data-parallel attention in front): every rank passes its own M_r tokens (the
    same M_r on every rank) and gets their output. The constructor, ``forward``, ``prepare``, ``reset`` and ``close``
    are collectives: every rank calls them the same number of times in the same order.
    """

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
        """``cfg``: a layer of ``SUPPORTED`` (``inter_dim``: this rank's slice), activation Silu, ``swiglu_limit`` L
        (None / inf: off; else SiLU(gate.clamp(max=L)) * up.clamp(-L, L), the shared expert's too), the gfx950 fields
        at their defaults; the collectives are BF16 whatever ``comm_dtype`` says. ``w1``, ``w1_scale``, ``w2``,
        ``w2_scale`` and ``shared_*``: as ``set_weights``; a shared expert takes the last routing column.
        ``group``: the TP process group (None: the default group); ``cpu_group``: a gloo group of its ranks (None:
        created with ``torch.distributed.new_group``, so every rank of the job must construct its layer at the same
        point); ``device``: default the current CUDA device. The instances of one (group, cpu_group, device) share
        a communicator, and with one ``model_dim`` and ``max_local_tokens`` the fused sums' buffers.

        Raises ValueError off gfx942, for an unknown ``comm_mode`` or activation, a gfx950 field, a bad
        ``swiglu_limit``, a layer outside ``SUPPORTED`` and a cfg rank / world_size other than the group's; and as
        ``set_weights``.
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
        self._weights = self._shared = None
        # Kernels (and the shared expert's steps) of the most recent forward in launch order.
        self.last_path: tuple[str, ...] = ()
        self._path = []
        self.set_weights(
            w1=w1,
            w1_scale=w1_scale,
            w2=w2,
            w2_scale=w2_scale,
            **dict(zip(SHARED_NAMES, shared)),
        )
        self._comm_key, self._comm = layer_comm.acquire(group, cpu_group, device)
        self._ws_key, self._ws = None, None
        try:
            m_max = cfg.max_local_tokens * world
            mid_m = min(m_max, TUNE[(world, cfg.model_dim)].ar.mid_max_m)
            self._ws_key, self._ws = layer_workspace.acquire(
                self._comm_key,
                self._comm,
                rank,
                world,
                cfg.model_dim,
                m_max,
                mid_m=mid_m,
            )
            if cfg.comm_mode == "ag_rs":
                self._ws.add_entry()
        except Exception:
            if self._ws_key is not None:
                layer_workspace.release(self._ws_key)
                self._ws_key, self._ws = None, None
            layer_comm.release(self._comm_key)
            self._comm = None
            raise
        # Sticky watchdog bits of this instance's fused launches (error_flag).
        self._err = torch.zeros(1, dtype=torch.int32, device=device)
        # Batch sizes (token chunks: (M, starts)) this instance ran fused: they wait WAIT_S, else FIRST_WAIT_S.
        self._seen: set = set()
        self._chunk_descs: dict = {}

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
        [N, 1]) or E8M0 scales of 32x32 blocks ([N/32, K/32]). The previous weights are released first.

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
        with torch.no_grad():
            q1 = _unshuffle_weight(w1, 2 * inter, H // 2)
            c1 = _unshuffle_scale(w1_scale, E, 2 * inter, H // 32)
            q2 = _unshuffle_weight(w2, H, inter // 2)
            c2 = _unshuffle_scale(w2_scale, E, H, inter // 32)
            self._weights = None
            self._weights = prepare_moe_a8w4_ptpc_weight(
                q1, c1, q2, c2, **dict(zip(SHARED_NAMES, shared))
            )
        self._shared = has_shared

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

        Raises, before any collective: ValueError for a ``tail``, an x that is no contiguous BF16 [M, H], routing of
        another shape, inputs or ``out`` on another device, more rows per rank than ``max_local_tokens``, an ``out``
        that is no contiguous BF16 of the output's shape and a batch past 32-bit byte offsets; TypeError for ids
        other than int32 / int64 or weights that are not floating.
        """
        cfg, dev, H = self.cfg, self.device, self.cfg.model_dim
        m = self._check_args(x_local, topk_weights, topk_ids, out, tail)
        if m == 0:
            self.last_path = ()
            if out is None:
                return torch.empty((0, H), dtype=torch.bfloat16, device=dev)
            return out
        self._path = []
        ids = topk_ids.to(torch.int32).contiguous()
        tw = topk_weights.to(torch.float32).contiguous()
        if cfg.comm_mode == "ar":
            part = out
            if out is None:
                part = torch.empty((m, H), dtype=torch.bfloat16, device=dev)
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
            if out is not None and y is not out:
                out.copy_(y)
                return out
            return y
        M = cfg.world_size * m
        home = out
        if out is None:
            home = torch.empty((m, H), dtype=torch.bfloat16, device=dev)
        if self._ws.qinbox is not None:
            x, xs, ids, tw = self._quant_gather(M, x_local, ids, tw)
        else:
            x, ids, tw = self._comm.all_gather(x_local, ids, tw)
            xs = None
            self._path.append(self._comm.last_ag)
        part = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
        self._run(x, tw, ids, part, home, xs)
        self._seen.add(M)
        self.last_path = tuple(self._path)
        if M > self._tune().decode_max_m:
            return home
        # The decode Down stores this rank's tokens' sums into their rows of part.
        mine = part[cfg.rank * m : (cfg.rank + 1) * m]
        if out is None:
            return mine
        out.copy_(mine)
        return out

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
        return TUNE[(self.cfg.world_size, self.cfg.model_dim)]

    def _width(self):
        return self.cfg.topk + (1 if self._shared else 0)

    def _fuses(self, M):
        # Whether the batch fuses the cross-rank sum into its last kernels (ar: past ar.mid_max_m too).
        cfg = self.cfg
        return M * cfg.model_dim * 2 >= FUSED_MIN_BYTES[cfg.world_size] and (
            cfg.comm_mode == "ag_rs" or M > self._tune().ar.mid_max_m
        )

    def _limit_of(self, key):
        # The `limit` launch argument of a batch's waits (key: M; token chunks: (M, starts)).
        return _wait_limit(WAIT_S if key in self._seen else FIRST_WAIT_S)

    def _launch(self, name, kernel, *args):
        args = (_arg(a) if isinstance(a, torch.Tensor) else a for a in args)
        _run_compiled(kernel, *args, current_stream_arg(self.device))
        self._path.append(name)

    def _run(self, x, tw, ids, out, home=None, xs=None):
        # This rank's MoE of x (FP8 rows with their scales xs: ag_rs) into out, with the ranks' sum fused into the
        # last kernels (ag_rs: this rank's tokens' sums into home, but on the decode tier); False: not summed.
        w, M = self._weights, x.shape[0]
        if M <= self._tune().decode_max_m:
            self._decode(x, tw, ids, out, home, xs)
            return True
        routes = M * self.cfg.topk
        stream = (
            routes <= _stream_max_rows(x.shape[1], w.inter_padded, routes) * w.experts
        )
        fold = None
        if self._shared:
            side = _side_stream(self.device) if stream else None
            fold = _SharedFold(self, tw, ids, side)
        if stream:
            return self._stream(x, tw, ids, out, home, xs, fold)
        self._prefill(x, tw, ids, out, home, xs, fold)
        return True

    def _quantize(self, x, rows, cols, dtype=None, out=None):
        # Per-row FP8 of x [rows, cols]; dtype None: the decode tier's kernel of the f32 intermediate (same bits).
        q, s = out or (
            torch.empty((rows, cols), dtype=torch.float8_e4m3fnuz, device=self.device),
            torch.empty((rows,), dtype=torch.float32, device=self.device),
        )
        dev = self.device.index
        if dtype is None:
            kernel = _kernel(decode_a8w4.compile_a8w4_row_quant, dev, COLS=cols)
            self._launch("a8w4_row_quant_decode", kernel, x, q, s, rows)
        else:
            kernel = _kernel(compile_row_quant_fp8, dev, cols, dtype)
            self._launch("a8w4_row_quant_fp8", kernel, x, q, s, rows)
        return q, s

    def _decode(self, x, tw, ids, out, home, xs):
        cfg, w, ws = self.cfg, self._weights, self._ws
        M, H = x.shape
        cols, I, dev = ids.shape[1], w.inter_padded, self.device.index
        dest = "ar" if home is None else "dp"
        mid = torch.empty((M, cols, I), dtype=torch.float32, device=self.device)
        w1, w2 = (w.w1, w.w1_delta, w.w1_scale), (w.w2, w.w2_delta, w.w2_scale)
        tail = (out, M, ws.dtab, ws.parity, self._err, cfg.rank, self._limit_of(M))
        if not self._shared:
            unpad = _unpad_inter(w)
            pairs = _gateup_block_pairs(M * cols * ((unpad or I) // 16), dev)
            gateup = _kernel(
                decode_a8w4.compile_a8w4_gateup_decode_mixed,
                dev,
                N=2 * I,
                K=H,
                TOPK=cols,
                SWIGLU_LIMIT=self._limit,
                SHARED=False,
                PREQUANT=False,
                BLOCKS=2 if pairs else 1,
                **({} if unpad is None else {"I_REAL": unpad}),
            )
            self._launch("a8w4_gateup_decode", gateup, x, tw, ids, *w1, mid, M)
            paired = M >= DECODE_TP_PREQUANT_MIN_M
            mq, ms = self._quantize(mid, M * cols, I) if paired else (mid, tw)
            down = decode_tp.compile_down_decode_tp(
                N=H,
                K=I,
                TOPK=cols,
                WAVES=decode_a8w4._down_pq_waves(cols) if paired else cols,
                WORLD=cfg.world_size,
                PAIRED=paired,
                DEST=dest,
                K_REAL=unpad,
            )
            name = decode_tp.down_name(dest, PAIRED=paired)
            self._launch(name, down, mq, ms, ids, tw, *w2, *tail)
            return
        # The shared expert (the last column) runs as one more route in both kernels.
        gateup = _kernel(
            decode_a8w4.compile_a8w4_gateup_decode_mixed,
            dev,
            N=2 * I,
            K=H,
            TOPK=cols,
            E=w.experts,
            SWIGLU_LIMIT=self._limit,
            SHARED=True,
            **({} if xs is None else {"PREQUANT": True}),
        )
        rows = (x,) if xs is None else (x, xs)
        shared1, shared2 = (w.shared_w1, w.shared_w1_scale), (
            w.shared_w2,
            w.shared_w2_scale,
        )
        self._launch("a8w4_gateup_decode", gateup, *rows, ids, *w1, *shared1, mid, M)
        if M * (cols - 1) * I <= DECODE_SHARED_MIXED_TP_MAX_WORK:
            down = decode_tp.compile_down_decode_mixed_tp(
                N=H,
                K=I,
                KP=w.shared_w2.shape[1],
                TOPK=cols,
                E=w.experts,
                WORLD=cfg.world_size,
                DEST=dest,
                DEFER=dest == "ar" and M >= DECODE_TP_DEFER_MIN_M,
            )
            name = decode_tp.mixed_name(dest)
            self._launch(name, down, mid, ids, tw, *w2, *shared2, *tail)
        else:
            mq, ms = self._quantize(mid, M * cols, I)
            down = decode_tp.compile_down_decode_tp(
                N=H,
                K=I,
                TOPK=cols,
                WAVES=decode_a8w4._down_pq_waves(cols - 1) + 1,
                WORLD=cfg.world_size,
                PAIRED=True,
                DEST=dest,
                MIXED=(w.experts, w.shared_w2.shape[1]),
            )
            name = decode_tp.down_name(dest, PAIRED=True, MIXED=True)
            self._launch(name, down, mq, ms, ids, tw, *w2, *shared2, *tail)
        self._path.append("shared_mixed")

    def _prep(self, x, tw, ids, block_m, out, zero, xs):
        # Sort the routes into blocks of block_m rows and quantize x (xs given: x is FP8 already), zero out
        # (the atomic Down's); a shared expert's column is never sorted.
        w = self._weights
        M, H = x.shape
        cols, E, dev = ids.shape[1], w.experts, self.device
        n_sort, rows, blocks = stream_a8w4.stream_prep_sizes(M, cols, E, block_m)
        if self._shared:
            _, rows, blocks = stream_a8w4.stream_prep_sizes(M, cols - 1, E, block_m)
        i32 = torch.int32
        sort = (
            torch.empty((rows,), dtype=i32, device=dev),
            torch.empty((rows,), dtype=torch.float32, device=dev),
            torch.empty((blocks,), dtype=i32, device=dev),
            torch.empty((2,), dtype=i32, device=dev),
        )
        loc_ids = torch.empty((M, cols), dtype=i32, device=dev)
        quant = xs is None
        if quant:
            xq = torch.empty((M, H), dtype=torch.float8_e4m3fnuz, device=dev)
            xs = torch.empty((M,), dtype=torch.float32, device=dev)
        else:
            xq = x
        prep = _kernel(
            stream_a8w4.compile_stream_prep,
            dev.index,
            H=H,
            TOPK=cols,
            E=E,
            BM=block_m,
            ZERO=zero,
            SHARED=self._shared,
            **({} if quant else {"QUANT": False}),
        )
        name = "a8w4_stream_prep" if quant else "a8w4_stream_sort"
        args = (ids, tw, x, *sort, loc_ids, xq, xs, out, M, n_sort, rows)
        self._launch(name, prep, *args)
        return sort, loc_ids, xq, xs

    def _stream(self, x, tw, ids, out, home, xs, fold):
        cfg, w, ws, t = self.cfg, self._weights, self._ws, self._tune()
        M, H = x.shape
        topk, E, I, dev = cfg.topk, w.experts, w.inter_padded, self.device
        block_m = _stream_block_m(M, topk, E)
        # Below STREAM_ROUTES_MIN_I the Down adds the routes into out with BF16 atomics (not bitwise repeatable).
        atomic = I < STREAM_ROUTES_MIN_I
        sort, loc_ids, xq, xs = self._prep(x, tw, ids, block_m, out, atomic, xs)
        task_num = sort[2].numel()
        rows = task_num * block_m
        routes = None
        if not atomic:
            routes = torch.empty(
                (rows + (M if fold else 0), H), dtype=torch.bfloat16, device=dev
            )
        if fold:
            fold.start(xq, xs, routes[rows:], loc_ids, rows)
        unpad = _unpad_inter(w)
        gateup = _stream_gateup_kernel(
            2 * I,
            H,
            topk,
            block_m,
            E,
            self._limit,
            dev.index,
            **({} if unpad is None else {"inter": unpad}),
        )
        w1 = (w.w1, w.w1_delta)
        blocks = (sort[0], sort[2], sort[3], w.w1_scale, xs)
        if _stream_quant(I, block_m, H, unpad):
            mq = torch.empty((M * topk, I), dtype=torch.float8_e4m3fnuz, device=dev)
            ms = torch.empty((M * topk,), dtype=torch.float32, device=dev)
            name = f"a8w4_gateup_quant_stream_bm{block_m}"
            self._launch(name, gateup, xq, *w1, mq, *blocks, ms, M, task_num)
        else:
            mid = torch.empty((M, topk, I), dtype=torch.float32, device=dev)
            name = f"a8w4_gateup_stream_bm{block_m}"
            self._launch(name, gateup, xq, *w1, mid, *blocks, xs, M, task_num)
            if fold:
                fold.fork()
            mq, ms = self._quantize(mid, M * topk, I, "f32")
        limit, fuses = self._limit_of(M), self._fuses(M)
        down = (mq, w.w2, w.w2_delta, out if atomic else routes, *sort, w.w2_scale)
        spec = None
        if fuses and home is None:
            spec = _down_tp(
                cfg.world_size, H, self._width(), M, t.ar.stream, COPY=int(atomic)
            )
        if spec is not None:
            # The streamed Down_tp: the Down with the cross-rank sum of each column block, then the gather.
            if fold:
                fold.join()
            shared, _, options = _stream_down_params(H, I, block_m, t.stream_slim)
            launch = down_tp.compile_down_stream_tp(
                N=H,
                K=I,
                TOPK=topk,
                BLOCK_M=block_m,
                E=E,
                SHARE=shared,
                PREFETCH=options["PREFETCH"],
                LDS_ACTS=t.stream_slim and shared and block_m == 32,
                W_AUX=options["W_AUX"],
                tp=spec,
                PIPE=t.stream_pipe,
                K_REAL=unpad,
            )
            sync = (ws.ctr, ws.tab2, ws.epoch2, self._err, cfg.rank, ws.tpq, limit)
            name = spec.down_name("stream", block_m)
            self._launch(name, launch, *down, ms, M, task_num, loc_ids, out, *sync)
            self._gather(M, spec, out, limit)
            return True
        kernel = _stream_down_kernel(
            H,
            I,
            topk,
            block_m,
            E,
            atomic,
            dev.index,
            t.stream_pipe,
            t.stream_slim,
            unpad,
        )
        self._launch(f"a8w4_down_stream_bm{block_m}", kernel, *down, ms, M, task_num)
        if fold:
            fold.join()
        dest = "ar" if home is None else "dp"
        target = out if home is None else home
        if fuses:
            # tp_reduce: each tile's partials (and routes) summed by its owner rank.
            tt = layer_workspace.tile_tokens(M, H)
            topk_r = 0 if atomic else loc_ids.shape[1]
            world = cfg.world_size
            tiles = -(-M // tt) if home is None else world * -(-(M // world) // tt)
            owners = {} if home is None else _HOME_OWNERS
            launch = tp_reduce.compile_tp_reduce(
                WORLD=world, H=H, TOPK=topk_r, TT=tt, **owners
            )
            first = (ws.epoch, out) if atomic else (loc_ids, routes)
            sync = (ws.tab, ws.epoch, self._err, M, cfg.rank, ws.slots, limit, tiles)
            name = tp_reduce.reduce_name(topk_r, dest)
            self._launch(name, launch, *first, target, *sync)
            return True
        if M <= ws.mid_m:
            # sum_tp: the route sum and the cross-rank sum in one kernel.
            launch = sum_tp.compile_sum_tp(
                WORLD=cfg.world_size,
                H=H,
                TOPK=loc_ids.shape[1],
                UNITS=ws.munits,
                DEST=dest,
            )
            nwg = -(-M * (H // 512) // 4)
            sync = (ws.mtab, ws.mparity, self._err, M, cfg.rank, limit, nwg)
            name = sum_tp.route_sum_name(dest)
            self._launch(name, launch, loc_ids, routes, target, *sync)
            return True
        assert atomic, "routes written by sorted row need a fused sum"
        return False

    def _prefill(self, x, tw, ids, out, home, xs, fold):
        cfg, w, ws = self.cfg, self._weights, self._ws
        M, H = x.shape
        cols, topk, E, I, dev = (
            ids.shape[1],
            cfg.topk,
            w.experts,
            w.inter_padded,
            self.device,
        )
        spec = self._prefill_spec(M, home)
        starts = ()
        if home is None:
            starts, spec = self._chunks(M, spec)
        key = (M, starts) if starts else M
        limit = self._limit_of(key)
        if starts:
            # Token chunks: aiter's moe_sorting keeps the token order within an expert, which their block lists need.
            from aiter.fused_moe import moe_sorting

            sort = moe_sorting(ids, tw, E, H, torch.bfloat16, 64, accumulate=False)[:4]
            self._path.append("moe_sorting_opus")
            loc_ids = torch.full((M, cols), -1, dtype=torch.int32, device=dev)
            xq, xs = self._quantize(x, M, H, "bf16")
        else:
            sort, loc_ids, xq, xs = self._prep(x, tw, ids, 64, out, False, xs)
        grid = sort[2].numel()
        rows = grid * 64
        routes = torch.empty(
            (rows + (M if fold else 0), H), dtype=torch.bfloat16, device=dev
        )
        if fold:
            fold.start(xq, xs, routes[rows:], loc_ids, rows)
        mid = torch.empty((M * topk, I), dtype=torch.bfloat16, device=dev)
        mq = torch.empty((M * topk, I), dtype=torch.float8_e4m3fnuz, device=dev)
        ms = torch.empty((M * topk,), dtype=torch.float32, device=dev)
        if starts:
            desc = self._chunk_desc(M, starts, grid)
            build = chunks_a8w4.compile_chunk_blocks(
                CHUNKS=len(starts),
                K=-(-grid // (64 * chunks_a8w4.WAVES)),
                BM=64,
                ROW=desc.shape[1],
            )
            self._launch("a8w4_chunk_blocks", build, sort[0], sort[3], desc)
        dst = out if home is None else home
        sync = (dst, ws.ctr, ws.tab3 if starts else ws.tab2, ws.epoch2, self._err, M)
        sync += (cfg.rank, ws.tpq, limit)
        # Per chunk (one without chunks): its Gate/Up, the quantization of its routes onwards, its Down.
        for c, (first, end) in enumerate(zip(starts or (0,), (*starts[1:], M))):
            if starts:
                bound = chunks_a8w4.chunk_bound(end - first, topk, 64, E, grid)
                part = (*sort[:3], desc[c])
            else:
                bound, part = grid, sort
            persist = _gateup_persist(H, I, E, (end - first) * topk)
            gateup = _kernel(
                compile_a8w4_gemm1,
                dev.index,
                N=2 * I,
                K=H,
                TOPK=topk,
                E=E,
                SWIGLU_LIMIT=self._limit,
                XCD_CHUNK=(
                    0 if persist else _xcd_chunk(GATEUP_XCD_CHUNK_H5120, H, M * topk)
                ),
                PERSIST=int(persist),
                **({"CHUNKED": True} if starts else {}),
            )
            name = "a8w4_gateup_prefill_bm64_bn128_tk128"
            self._launch(
                name, gateup, xq, w.w1, w.w1_delta, mid, *part, w.w1_scale, xs, M, bound
            )
            if fold:
                fold.fork()
            r0 = first * topk
            self._quantize(mid[r0:], M * topk - r0, I, "bf16", out=(mq[r0:], ms[r0:]))
            if fold:
                fold.join()
            launch = down_tp.compile_down_tp(
                N=H,
                K=I,
                TOPK=topk,
                BLOCK_TILE_SIZE_M=64,
                E=E,
                TWO_PASS=_prefill_two_pass(M, topk, E, 64, spec.NSPLIT),
                XCD_CHUNK=_xcd_chunk(DOWN_XCD_CHUNK_H5120, H, M * topk),
                tp=spec,
            )
            args = (mq, w.w2, w.w2_delta, routes, *part, w.w2_scale, ms, loc_ids)
            self._launch(spec.down_name("prefill", 64), launch, *args, *sync, bound)
        self._gather(M, spec, dst, limit, starts)
        if starts:
            self._seen.add(key)

    def _prefill_spec(self, M, home):
        # The prefill Down_tp (ar.prefill / prefill_tune; ag_rs: the home owners and dp's fields over them).
        cfg, t = self.cfg, self._tune()
        over = {}
        if home is not None:
            over = {**_HOME_OWNERS, **t.dp.prefill_fields}
            over.update(_by_batch(t.dp.prefill_tune, M) or {})
        return _down_tp(
            cfg.world_size,
            cfg.model_dim,
            self._width(),
            M,
            t.ar.prefill,
            t.ar.prefill_tune,
            **over,
        )

    def _chunks(self, M, spec):
        # ar.chunks: (the chunks' first tokens, the one-shot spec), or ((), spec) without them (or an SDMA queue).
        entry = self._tune().ar.chunks
        if entry is None or M < entry.min_m or self._ws.sdma_table() is None:
            return (), spec
        starts = _chunk_starts(M, self.cfg.world_size * spec.TT, entry.fracs)
        return starts, dataclasses.replace(spec, NY=0, NYT=0, OS=1, **entry.fields)

    def _chunk_desc(self, M, starts, grid):
        # The chunks' descriptors (chunks_a8w4.py): the host sets their tokens and index, the sort the rest.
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

    def _gather(self, M, spec, out, limit, starts=()):
        # After a streamed Down_tp: copy the rows the other ranks summed (OWN_HOME: wait for the owners only);
        # after the one-shot Downs of token chunks (spec.OS): add the peer's pushed partials to this rank's.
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
            unused = [tiles] * (down_tp.MAX_CHUNKS - 1 - len(firsts))
            extra = (*firsts, *unused, len(starts))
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
        tab = ws.tab3 if spec.OS else ws.tab2
        sync = (ws.epoch2, ws.ctr, self._err, M, cfg.rank, ws.tpq, limit)
        grid = -(-items // per_wg)
        self._launch(spec.gather_name(), gather, out, tab, *sync, grid, *extra)

    def _quant_gather(self, M, x_local, ids, tw):
        # quant_ag_tp: every rank's rows quantized as the tiers quantize x, with their routing, on every rank.
        cfg, ws, dev = self.cfg, self._ws, self.device
        m, width = x_local.shape[0], ids.shape[1]
        xq = torch.empty((M, cfg.model_dim), dtype=torch.float8_e4m3fnuz, device=dev)
        xs = torch.empty((M,), dtype=torch.float32, device=dev)
        ido = torch.empty((M, width), dtype=torch.int32, device=dev)
        two = torch.empty((M, width), dtype=torch.float32, device=dev)
        launch = quant_ag_tp.compile_quant_ag_tp(
            WORLD=cfg.world_size, H=cfg.model_dim, WIDTH=width
        )
        args = (x_local, ids, tw, xq, xs, ido, two, ws.qtab, ws.qepoch, self._err, m)
        sync = (cfg.rank, self._limit_of(M), quant_ag_tp.grid(m))
        self._launch(quant_ag_tp.NAME, launch, *args, *sync)
        return xq, xs, ido, two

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
        these local token counts (ar: every M with ceil(M / world_size) in ``local_tokens``; ag_rs: every M_r in
        it), then check every rank's watchdog, ``reset()`` and retry once on a timeout. Raises ValueError for a fused
        tail and RuntimeError when the warm-up launches time out twice.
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
        """``cfg.max_local_tokens``: the most rows per rank of a forward (ar: ceil(M / world_size), ag_rs: M_r)."""
        return self.cfg.max_local_tokens

    def tail_ok(self, local_tokens: int) -> bool:
        """Whether forward(tail=...) runs for this local token count: never (no fused tail)."""
        return False

    def error_flag(self) -> torch.Tensor:
        """The sticky watchdog bits as a device tensor (no sync): nonzero once a fused wait gave up (1 tp_reduce /
        Down_tp, 2 decode, 4 sum_tp, 8 the ag_rs entry); the outputs since are invalid.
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
        self._weights = None
        if self._ws is not None:
            layer_workspace.release(self._ws_key)
            self._ws = None
        if self._comm is not None:
            layer_comm.release(self._comm_key)
            self._comm = None
