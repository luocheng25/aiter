# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Weights of ``MegaMoeTPGfx942``: standard MXFP4 experts and an optional FP8 shared expert, converted once into the
A8W4 layout of ``common.py`` (kernels.md 2.1 and 3.6)."""

import contextlib
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .common import MAX_DELTA, delta_dwords, delta_dwords_w16

_PAD_I = 64
_E8M0_DTYPES = (torch.uint8, getattr(torch, "float8_e8m0fnu", torch.uint8))
_E8M0_NAN = 255
_FP8_FORMATS = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
_E4M3FN_MAX = 448.0
_SCALE_BLOCKS = (32, 128)  # square blocks of the shared expert's E8M0 scales
SHARED_NAMES = ("shared_w1", "shared_w1_scale", "shared_w2", "shared_w2_scale")
# The routed experts converted this many bytes of FP4 codes a step (convert_experts; kernels.md 2.1).
CONVERT_CHUNK_BYTES = 16 << 20


@dataclass(frozen=True)
class MoeA8W4PtpcWeight:
    w1: torch.Tensor
    w1_delta: torch.Tensor
    w1_scale: torch.Tensor
    w2: torch.Tensor
    w2_delta: torch.Tensor
    w2_scale: torch.Tensor
    experts: int
    hidden: int
    inter: int
    inter_padded: int
    shared_w1: torch.Tensor | None = None
    shared_w1_scale: torch.Tensor | None = None
    shared_w2: torch.Tensor | None = None
    shared_w2_scale: torch.Tensor | None = None
    w2_w16: bool = False
    w1_w16: bool = False
    shared_w1_s: torch.Tensor | None = None  # shared_stream_w1
    shared_w2_s: torch.Tensor | None = None  # shared_stream_w2


def _to_fd2_layout(q: torch.Tensor, codes: torch.Tensor):
    n, half_k = q.shape
    k = half_k * 2
    kb = k // 64
    kq = delta_dwords(k)
    codes = codes.to(torch.int32)
    cmax = codes.amax(dim=-1)
    diff = cmax[:, None] - codes
    nib = torch.stack([q & 0xF, q >> 4], dim=-1).view(n, k // 32, 32)
    # -0 is stored as +0; groups more than MAX_DELTA codes below the row maximum flush to 0.
    nib = nib.masked_fill(nib == 8, 0).masked_fill((diff > MAX_DELTA)[..., None], 0)
    nib = nib.view(n, k // 8, 8)
    out_q = (nib[..., :4] | (nib[..., 4:] << 4)).view(n // 16, 16, kb, 4, 8)
    out_q = out_q.permute(0, 2, 3, 1, 4).reshape(-1)
    delta = (diff.clamp(max=MAX_DELTA) * 8).to(torch.uint8).view(n, kb, 2)
    delta = F.pad(delta, (0, 0, 0, kq * 4 - kb))
    out_d = delta.view(n // 16, 16, kq, 4, 2).permute(0, 2, 4, 1, 3).reshape(-1)
    scale = torch.ldexp(torch.ones_like(cmax, dtype=torch.float64), cmax - 132)
    return out_q.contiguous(), out_d.contiguous(), scale.float().contiguous()


def _to_w16_layout(q: torch.Tensor, codes: torch.Tensor):
    n, half_k = q.shape
    k = half_k * 2
    kc, kd = k // 128, delta_dwords_w16(k)
    codes = codes.to(torch.int32)
    cmax = codes.amax(dim=-1)
    diff = cmax[:, None] - codes
    nib = torch.stack([q & 0xF, q >> 4], dim=-1).view(n, k // 32, 32)
    nib = nib.masked_fill(nib == 8, 0).masked_fill((diff > MAX_DELTA)[..., None], 0)
    nib = nib.view(n, k // 8, 8)
    out_q = (nib[..., :4] | (nib[..., 4:] << 4)).view(n // 16, 16, k // 32, 16)
    out_q = out_q.permute(0, 2, 1, 3).reshape(-1)
    delta = (diff.clamp(max=MAX_DELTA) * 8).to(torch.uint8).view(n, kc, 4)
    delta = F.pad(delta, (0, 0, 0, kd * 4 - kc))
    out_d = delta.view(n // 16, 16, kd, 4, 4).permute(0, 2, 4, 1, 3).reshape(-1)
    scale = torch.ldexp(torch.ones_like(cmax, dtype=torch.float64), cmax - 132)
    return out_q.contiguous(), out_d.contiguous(), scale.float().contiguous()


def scratch_pool(device):
    """A private caching-allocator pool for ``scratch`` blocks on a CUDA ``device`` (None without
    ``torch.cuda.MemPool``): its memory goes back to the device once the pool and its tensors are dead."""
    device = torch.device(device)
    if device.type != "cuda" or not hasattr(torch.cuda, "MemPool") or not hasattr(torch.cuda, "use_mem_pool"):
        return None
    return torch.cuda.MemPool()


@contextlib.contextmanager
def scratch(device, pool=None):
    """Tensors allocated inside on ``device`` come from ``pool`` (default: a ``scratch_pool`` of the block's own):
    temporaries that leave no cached blocks behind for later long-lived tensors to be carved from (those must be
    allocated outside). The blocks of one conversion share a pool, so it allocates and frees device memory once."""
    pool = scratch_pool(device) if pool is None else pool
    if pool is None:
        yield
        return
    with torch.cuda.use_mem_pool(pool, device=torch.device(device)):
        yield


def unshuffle_experts(w, e0, e1, rows, cols):
    """Experts [e0, e1) of ``shuffle_weight(layout=(16, 16))`` bytes [E, rows, cols] (the MegaMoeTP layout),
    unshuffled: a uint8 [e1 - e0, rows, cols] copy."""
    t = w.view(torch.uint8)[e0:e1].reshape(e1 - e0, rows // 16, cols // 16, 16, 16)
    return t.permute(0, 1, 3, 2, 4).reshape(e1 - e0, rows, cols)


def unshuffle_codes(s, e0, e1, rows, groups):
    """The rows of experts [e0, e1) (``rows`` each, a multiple of 32) of an ``e8m0_shuffle``'d scale [E x rows padded,
    groups padded], unshuffled: a uint8 [e1 - e0, rows, groups] copy."""
    assert rows % 32 == 0, rows
    sm, sn = s.shape
    t = s.view(torch.uint8).reshape(sm // 32, sn // 8, 4, 16, 2, 2)[e0 * rows // 32 : e1 * rows // 32]
    return t.permute(0, 5, 3, 1, 4, 2).reshape(-1, sn)[:, :groups].reshape(e1 - e0, rows, groups)


def convert_experts(load, experts, rows, half_k, layout=_to_fd2_layout, device=None, chunk=None, pool=None):
    """``layout``'s arrays (FP4 codes, exponent deltas, channel factors) [E, ...] of ``experts`` experts of ``rows``
    rows (a multiple of 16) whose experts [e0, e1) ``load(e0, e1)`` returns unshuffled: (uint8 [e1 - e0, rows,
    half_k], E8M0 codes uint8 [e1 - e0, rows, half_k / 16]). Converted ``chunk`` experts at a time (default:
    ``CONVERT_CHUNK_BYTES`` of FP4 codes) into the arrays, allocated on ``device`` first; the loads and the steps'
    temporaries live in ``scratch`` (``pool``). Bitwise one conversion of all experts at once (a 16-row block never
    spans two experts)."""
    assert rows % 16 == 0, rows
    u8 = torch.uint8
    probe = layout(torch.zeros((16, half_k), dtype=u8), torch.zeros((16, half_k // 16), dtype=u8))
    outs = tuple(torch.empty((experts, t.numel() // 16 * rows), dtype=t.dtype, device=device) for t in probe)
    step = chunk or max(1, CONVERT_CHUNK_BYTES // (rows * half_k))
    with scratch(device, pool):
        for e0 in range(0, experts, step):
            e1 = min(e0 + step, experts)
            q, codes = load(e0, e1)
            parts = layout(q.reshape(-1, half_k), codes.reshape(-1, half_k // 16))
            for out, part in zip(outs, parts):
                out[e0:e1].view(-1).copy_(part)
            del q, codes, parts
    return outs


def _convert(q, codes, chunk=None, layout=_to_fd2_layout):
    # q uint8 [E, N, K/2] and codes [E, N, K/32] -> convert_experts' arrays.
    E, n, half_k = q.shape
    return convert_experts(lambda a, b: (q[a:b], codes[a:b]), E, n, half_k, layout, q.device, chunk)


def _check_codes(codes, experts, rows, groups, device, pool=None):
    # The E8M0 codes codes(e0, e1) of every expert, a chunk at a time: ValueError for 255 (NaN).
    step = max(1, CONVERT_CHUNK_BYTES // (rows * groups))
    with scratch(device, pool):
        nan = torch.zeros((), dtype=torch.bool, device=device)
        for e0 in range(0, experts, step):
            nan |= (codes(e0, min(e0 + step, experts)) == _E8M0_NAN).any()
        found = bool(nan)
        del nan
    if found:
        raise ValueError("E8M0 scale code 255 (NaN) is not supported")


def _experts(w, scale, rows, cols, shuffled):
    # (q(e0, e1), codes(e0, e1)): experts [e0, e1) of a routed weight's FP4 bytes [E, rows, cols] and its E8M0 codes
    # [E, rows, cols / 16], unshuffled (shuffled: from the MegaMoeTP layout).
    if shuffled:
        return (
            lambda a, b: unshuffle_experts(w, a, b, rows, cols),
            lambda a, b: unshuffle_codes(scale, a, b, rows, cols // 16),
        )
    q, c = w.view(torch.uint8), scale.view(torch.uint8)
    return (lambda a, b: q[a:b]), (lambda a, b: c[a:b])


def _shared_scale_format(name, w, scale):
    rows, cols = w.shape
    shape = tuple(scale.shape)
    if scale.dtype == torch.float32:
        if shape not in ((rows,), (rows, 1)):
            raise ValueError(
                f"{name}_scale: per-row float32 scales of a [{rows}, {cols}] weight are [{rows}] or [{rows}, 1], "
                f"got {list(shape)}"
            )
        return "row"
    if scale.dtype in _E8M0_DTYPES:
        for block in _SCALE_BLOCKS:
            if shape == (-(-rows // block), -(-cols // block)):
                if rows % block or cols % block:
                    raise ValueError(
                        f"{name}_scale: E8M0 scales of {block}x{block} blocks need both weight dimensions to be "
                        f"multiples of {block}, got [{rows}, {cols}]"
                    )
                return block
        raise ValueError(
            f"{name}_scale: E8M0 scales of a [{rows}, {cols}] weight are [{-(-rows // 32)}, {-(-cols // 32)}] "
            f"(32x32 blocks) or [{-(-rows // 128)}, {-(-cols // 128)}] (128x128 blocks), got {list(shape)}"
        )
    raise ValueError(
        f"{name}_scale must be float32 per-row scales ([N] or [N, 1]) or E8M0 scales of 32x32 or 128x128 blocks "
        f"([N/32, K/32] or [N/128, K/128], float8_e8m0fnu or uint8), got {scale.dtype} {list(shape)}"
    )


def _shared_inputs(tensors, hidden, inter):
    given = [t is not None for t in tensors]
    if not any(given):
        return None
    if not all(given):
        missing = [n for n, g in zip(SHARED_NAMES, given) if not g]
        raise ValueError(
            f"a shared expert needs all of {', '.join(SHARED_NAMES)}; missing {', '.join(missing)}"
        )
    w1, s1, w2, s2 = tensors
    for name, t in zip(SHARED_NAMES, tensors):
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{name} must be a tensor, got {type(t).__name__}")
    for name, w in (("shared_w1", w1), ("shared_w2", w2)):
        if w.dtype not in _FP8_FORMATS or w.dim() != 2:
            raise ValueError(
                f"{name} must be a 2-D float8_e4m3fn (the checkpoint's OCP E4M3) or float8_e4m3fnuz tensor, got "
                f"{w.dtype} {list(w.shape)}"
            )
    if w1.dtype != w2.dtype:
        raise ValueError(
            f"shared_w1 and shared_w2 must have one FP8 format, got {w1.dtype} and {w2.dtype}"
        )
    formats = {
        _shared_scale_format("shared_w1", w1, s1),
        _shared_scale_format("shared_w2", w2, s2),
    }
    if len(formats) != 1:
        raise ValueError(
            "shared_w1_scale and shared_w2_scale must have one format (both per-row float32, both E8M0 32x32 "
            f"blocks or both E8M0 128x128 blocks), got {s1.dtype} {list(s1.shape)} and {s2.dtype} {list(s2.shape)}"
        )
    want1, want2 = (2 * inter, hidden), (hidden, inter)
    if tuple(w1.shape) != want1 or tuple(w2.shape) != want2:
        raise ValueError(
            f"shared expert shapes must match the routed experts' H = {hidden} and I = {inter}: shared_w1 [2I, H] = "
            f"{list(want1)} (gate rows, then up rows) and shared_w2 [H, I] = {list(want2)}, got "
            f"{list(w1.shape)} and {list(w2.shape)}"
        )
    return formats.pop()


def _e4m3fn_to_fnuz(bits):
    # The same bits are half the value in E4M3FNUZ (the caller doubles the scale); -0 (0x80, NaN there) becomes +0.
    return bits.masked_fill(bits == 0x80, 0).view(torch.float8_e4m3fnuz)


def _fold_blocks(w, codes):
    factor = torch.exp2(codes.float() - 127)
    factor = factor.repeat_interleave(32, 0).repeat_interleave(32, 1)
    return _fold_rows(w.float() * factor)


def _fold_rows(v):
    # Per row: s = 2**ceil(log2(max|v| / 448)) (1 for an all-zero row), elements RNE(v / s) in E4M3FN.
    amax = v.abs().amax(dim=1).double()
    a = torch.where(amax > 0, amax, torch.full_like(amax, _E4M3FN_MAX))
    k = torch.ceil(torch.log2(a / _E4M3FN_MAX))
    # log2 is rounded: step to the smallest k with a <= 448 * 2**k (exact in float64).
    k = torch.where(a > _E4M3FN_MAX * torch.exp2(k), k + 1, k)
    k = torch.where(a <= _E4M3FN_MAX * torch.exp2(k - 1), k - 1, k)
    scale = torch.exp2(k).float()
    return (v / scale[:, None]).to(torch.float8_e4m3fn), scale


def _shared_rows(name, w, scale, fmt):
    w = w.contiguous()
    bits = w.view(torch.uint8)
    fnuz = w.dtype == torch.float8_e4m3fnuz
    nan = (bits == 0x80) if fnuz else ((bits & 0x7F) == 0x7F)
    if bool(nan.any()):
        raise ValueError(f"{name} holds NaN elements")
    if fmt == "row":
        s = scale.reshape(-1).float()
        if not bool(torch.isfinite(s).all()):
            raise ValueError(f"{name}_scale holds non-finite scales")
        if fnuz:
            return w, s.contiguous()
        return _e4m3fn_to_fnuz(bits), (s * 2).contiguous()
    codes = scale.contiguous().view(torch.uint8)
    if bool((codes == _E8M0_NAN).any()):
        raise ValueError(f"{name}_scale: E8M0 code 255 (NaN) is not supported")
    if fmt > 32:  # each 128x128 block's code on its 32x32 blocks: the same factors
        codes = codes.repeat_interleave(fmt // 32, 0).repeat_interleave(fmt // 32, 1)
    folded, s = _fold_blocks(w, codes)
    return _e4m3fn_to_fnuz(folded.view(torch.uint8)), s * 2


def _prepare_shared(tensors, fmt, inter, inter_padded, shared_c=False, stream=None):
    from aiter.ops.shuffle import shuffle_weight

    w1, s1, w2, s2 = tensors
    q1, t1 = _shared_rows("shared_w1", w1, s1, fmt)
    q2, t2 = _shared_rows("shared_w2", w2, s2, fmt)
    pad = inter_padded - inter
    if pad:
        b1 = q1.view(torch.uint8)
        z = b1.new_zeros((pad, b1.shape[1]))
        q1 = torch.cat([b1[:inter], z, b1[inter:], z]).view(torch.float8_e4m3fnuz)
        one = t1.new_ones(pad)
        t1 = torch.cat([t1[:inter], one, t1[inter:], one])
        q2 = F.pad(q2.view(torch.uint8), (0, pad)).view(torch.float8_e4m3fnuz)
    # The (16, 16) shuffle of an FP8 [N, K] (K % 64 == 0) is also the mixed decode kernels' 16-row x 64-K blocks.
    out = (
        shuffle_weight(q1.contiguous(), layout=(16, 16)),
        t1.reshape(-1, 1).contiguous(),
        shuffle_weight(q2.contiguous(), layout=(16, 16), pad_k_to=128),
        t2.reshape(-1, 1).contiguous(),
    )
    if shared_c:
        out = (*out, shared_w2_c(q2, t2))
    if stream is not None:
        out = (*out, shared_stream_w1(q1, stream[0]), shared_stream_w2(q2, stream[1]))
    return out


def _gather(q, ch, kk):
    return q.view(torch.uint8)[ch, kk].contiguous().view(-1)


def shared_stream_w1(q1, w16):
    """Shared w1 FP8 [2I, H] -> uint8 [I/16, H/64, 2, 64, 16] for the stream Gate/Up's shared blocks
    (stream.compile_a8w4_gateup_stream SHARED): 16-row block rb, 64-K step kb, chain p, lane 16g + r: the routed
    layout's decoded operand of that lane. 8-byte: row r is channel 2(r & 7) + p of the gate (r < 8) / up block, K
    64kb + 16g + (0..15); W16: channel r of the gate (p 0) / up block, K 128(kb // 2) + 32g + 16(kb % 2) + (0..15)."""
    n, k = q1.shape
    inter, dev = n // 2, q1.device
    rb = torch.arange(inter // 16, device=dev).view(-1, 1, 1, 1, 1, 1)
    kb = torch.arange(k // 64, device=dev).view(1, -1, 1, 1, 1, 1)
    p = torch.arange(2, device=dev).view(1, 1, -1, 1, 1, 1)
    g = torch.arange(4, device=dev).view(1, 1, 1, -1, 1, 1)
    r = torch.arange(16, device=dev).view(1, 1, 1, 1, -1, 1)
    byte = torch.arange(16, device=dev).view(1, 1, 1, 1, 1, -1)
    if w16:
        ch = p * inter + rb * 16 + r
        kk = 128 * (kb // 2) + 32 * g + 16 * (kb % 2) + byte
    else:
        ch = (r >= 8) * inter + rb * 16 + 2 * (r & 7) + p
        kk = 64 * kb + 16 * g + byte
    return _gather(q1, ch, kk)


def shared_stream_w2(q2, w16):
    """Shared w2 FP8 [H, K] (K = I padded) -> uint8 [H/32, K/64, 2, 64, 16] for the stream Down's shared blocks
    (stream.compile_a8w4_down_stream SHARED): 32-row pair P, load kb, half x, lane 16g + r: the routed layout's
    decoded operand. 8-byte: chain x, row r is channel 32P + 8(r // 4) + 2(r % 4) + x, K 64kb + 16g + (0..15); W16:
    block kb % 2 of the pair, row r is its channel r, K 128(kb // 2) + 32g + 16x + (0..15)."""
    n, k = q2.shape
    dev = q2.device
    pr = torch.arange(n // 32, device=dev).view(-1, 1, 1, 1, 1, 1)
    kb = torch.arange(k // 64, device=dev).view(1, -1, 1, 1, 1, 1)
    x = torch.arange(2, device=dev).view(1, 1, -1, 1, 1, 1)
    g = torch.arange(4, device=dev).view(1, 1, 1, -1, 1, 1)
    r = torch.arange(16, device=dev).view(1, 1, 1, 1, -1, 1)
    byte = torch.arange(16, device=dev).view(1, 1, 1, 1, 1, -1)
    if w16:
        ch = 32 * pr + 16 * (kb % 2) + r
        kk = 128 * (kb // 2) + 32 * g + 16 * x + byte
    else:
        ch = 32 * pr + 8 * (r // 4) + 2 * (r % 4) + x
        kk = 64 * kb + 16 * g + byte
    return _gather(q2, ch, kk)


def shared_w2_c(q2, t2):
    """Shared w2 FP8 [N, K] and its float32 [N] factors -> float32 [1 + K / 4, N] rows for w2_scale's end (the prefill
    Down's C_s, prefill.compile_a8w4_gemm2 SHARED_C, W16; K % 128 == 0): the factors, then the bytes [N/16, K/128, 2, 4,
    16, 16], half h of 128-K step j, lane 16g + r of 16-row block R holds K 128j + 32g + 16h .. +15 of row 16R + r.
    """
    n, k = q2.shape
    q = q2.view(torch.uint8).view(n // 16, 16, k // 128, 4, 2, 16)
    q = q.permute(0, 2, 4, 3, 1, 5)
    q = q.contiguous().view(-1).view(torch.float32)
    return torch.cat([t2.reshape(1, n).float(), q.view(-1, n)])


def shared_slice_rows(shared_w1, shared_w1_scale, shared_w2, shared_w2_scale):
    """A rank's (checked) shared expert slice as ``set_weights`` takes it -> E4M3FNUZ rows with float32 per-row
    scales, unpadded: (w1 [2I, H], s1 [2I], w2 [H, I], s2 [H]), the folding of ``prepare_moe_a8w4_ptpc_weight``.
    """
    tensors = (shared_w1, shared_w1_scale, shared_w2, shared_w2_scale)
    fmt = _shared_inputs(tensors, shared_w1.shape[1], shared_w2.shape[1])
    q1, t1 = _shared_rows("shared_w1", shared_w1, shared_w1_scale, fmt)
    q2, t2 = _shared_rows("shared_w2", shared_w2, shared_w2_scale, fmt)
    return q1, t1, q2, t2


def whole_shared(parts):
    """Every rank's ``shared_slice_rows`` in rank order -> the whole shared expert (I_s = the slices' I summed) as
    ``prepare_moe_a8w4_ptpc_weight`` lays a slice out: w1 [2 I_s, H] (the ranks' gate rows, then their up rows), w2
    [H, I_s] (K padded to 128) refolded to one power-of-two scale per row (power-of-two slice scales, as E8M0 blocks
    fold to: exact but for elements shifted into E4M3FN's subnormals; other per-row float32 ratios round once more),
    float32 [N, 1] scales."""
    from aiter.ops.shuffle import shuffle_weight

    inter = parts[0][2].shape[1]
    gate = [q.view(torch.uint8)[:inter] for q, _, _, _ in parts]
    up = [q.view(torch.uint8)[inter:] for q, _, _, _ in parts]
    q1 = torch.cat(gate + up).view(torch.float8_e4m3fnuz)
    t1 = torch.cat(
        [t[:inter] for _, t, _, _ in parts] + [t[inter:] for _, t, _, _ in parts]
    )
    v = torch.cat([q.float() * t[:, None] for _, _, q, t in parts], dim=1)
    folded, t2 = _fold_rows(v)
    q2 = _e4m3fn_to_fnuz(folded.view(torch.uint8))
    return (
        shuffle_weight(q1.contiguous(), layout=(16, 16)),
        t1.reshape(-1, 1).contiguous(),
        shuffle_weight(q2.contiguous(), layout=(16, 16), pad_k_to=128),
        (t2 * 2).reshape(-1, 1).contiguous(),
    )


def prepare_moe_a8w4_ptpc_weight(
    w1,
    w1_scale,
    w2,
    w2_scale,
    *,
    shared_w1=None,
    shared_w1_scale=None,
    shared_w2=None,
    shared_w2_scale=None,
    w2_w16=False,
    w1_w16=False,
    shared_c=False,
    shared_stream=False,
    routed_w2=True,
    shuffled=False,
) -> MoeA8W4PtpcWeight:
    """Convert standard MXFP4 MoE weights (and an optional FP8 shared expert) to the A8W4 layout, once.

    Routed experts (checked by the caller: these shapes, one GPU, H % 512 == 0, I % 32 == 0): ``w1`` [E, 2I, H/2]
    FP4x2 (rows [0, I) gate, [I, 2I) up; low nibble = even K), ``w1_scale`` [E, 2I, H/32] E8M0, ``w2`` [E, H, I/2],
    ``w2_scale`` [E, H, I/32], FP4 as ``float4_e2m1fn_x2`` or uint8, E8M0 as ``float8_e8m0fnu`` or uint8; ``shuffled``:
    in the MegaMoeTP layout instead (each expert's ``shuffle_weight(layout=(16, 16))``, the scales ``e8m0_shuffle``'d
    [E·N rounded up to 256, K/32 rounded up to 8], 2I and H multiples of 32). Converted a chunk of experts at a time
    (``convert_experts``): the outputs and a few chunks' temporaries at most.
    Shared expert (all four or none): FP8 ``shared_w1`` [2I, H] (gate rows, then up rows) and ``shared_w2`` [H, I],
    both ``float8_e4m3fn`` or both ``float8_e4m3fnuz`` (its scales taken as already doubled), with float32 per-row
    scales ([N] or [N, 1]) or, for both, E8M0 scales of 32x32 blocks ([N/32, K/32]) or of 128x128 blocks
    ([N/128, K/128], N and K multiples of 128), folded to one power-of-two scale per row.

    Returns ``MoeA8W4PtpcWeight``: ``w1`` / ``w2`` uint8 FP4 codes [E, bytes], ``w1_delta`` / ``w2_delta`` uint8
    [E, bytes], ``w1_scale`` / ``w2_scale`` float32 [E, N] per-channel factors, I zero-padded to ``inter_padded`` (a
    multiple of 64; exact); the shared expert as E4M3FNUZ in ``shuffle_weight(layout=(16, 16))`` (``shared_w2`` K
    padded to 128) with float32 [N, 1] scales, or None. Each 32-K group is decoded relative to its row's largest E8M0
    code; groups more than ``common.MAX_DELTA`` codes below it become zero. ``w2_w16``: ``w2`` / ``w2_delta`` in the
    16-byte layout of ``common.py`` (needs I % 128 == 0); ``w1_w16``: ``w1`` / ``w1_delta`` in it. ``shared_c`` (with a
    shared expert, ``w2_w16``): ``w2_scale`` [E + 1 + I_padded / 4, N], rows past E ``shared_w2_c``.
    ``shared_stream`` (with a shared expert): ``shared_w1_s`` / ``shared_w2_s`` for the fused stream kernels
    (``shared_stream_w1`` / ``shared_stream_w2`` in the routed layouts). ``routed_w2`` False: ``w2`` / ``w2_delta`` /
    ``w2_scale`` None (the caller lays ``w2`` out itself).

    Raises ValueError for an E8M0 code 255 (NaN), a partial shared set, other shared shapes, dtypes or scale formats,
    mixed scale formats and NaN shared elements or scales; TypeError for a shared argument that is no tensor.
    """
    E, n1, half_h = w1.shape
    I, H = n1 // 2, half_h * 2
    dev = w1.device
    shared = (shared_w1, shared_w1_scale, shared_w2, shared_w2_scale)
    shared_format = _shared_inputs(shared, H, I)
    q1, c1 = _experts(w1, w1_scale, n1, half_h, shuffled)
    q2, c2 = _experts(w2, w2_scale, H, I // 2, shuffled)
    pool = scratch_pool(dev)
    _check_codes(c1, E, n1, H // 32, dev, pool)
    _check_codes(c2, E, H, I // 32, dev, pool)
    ip = -(-I // _PAD_I) * _PAD_I
    pad = ip - I

    def load1(a, b):
        q, c = q1(a, b), c1(a, b)
        if pad:
            zq, zc = q.new_zeros(b - a, pad, H // 2), c.new_full((b - a, pad, H // 32), 127)
            q, c = torch.cat([q[:, :I], zq, q[:, I:], zq], 1), torch.cat([c[:, :I], zc, c[:, I:], zc], 1)
        return q, c

    def load2(a, b):
        q, c = q2(a, b), c2(a, b)
        return (F.pad(q, (0, pad // 2)), F.pad(c, (0, pad // 32))) if pad else (q, c)

    shared_c = shared_c and shared_format is not None
    assert w2_w16 or not shared_c, "shared_c: the prefill C_s reads the 16-byte layout (w2_w16)"
    stream = (w1_w16, w2_w16) if shared_stream and shared_format is not None else None
    shared = (
        ()
        if shared_format is None
        else _prepare_shared(shared, shared_format, I, ip, shared_c, stream)
    )
    stream_s = {}
    if stream is not None:
        *shared, s1, s2 = shared
        stream_s = {"shared_w1_s": s1, "shared_w2_s": s2}
    layout1 = _to_w16_layout if w1_w16 else _to_fd2_layout
    w1q, w1d, w1s = convert_experts(load1, E, 2 * ip, half_h, layout1, dev, pool=pool)
    if not routed_w2:
        w2 = (None, None, None)
    else:
        assert ip % 128 == 0 or not w2_w16, f"the 16-byte w2 layout needs I % 128 == 0, got {ip}"
        w2 = convert_experts(load2, E, H, ip // 2, _to_w16_layout if w2_w16 else _to_fd2_layout, dev, pool=pool)
    del pool
    w2q, w2d, w2s = w2
    assert routed_w2 or not shared_c, "shared_c: rows of w2_scale"
    if shared_c:
        *shared, tail = shared
        w2s = torch.cat([w2s, tail])
    return MoeA8W4PtpcWeight(
        w1q,
        w1d,
        w1s,
        w2q,
        w2d,
        w2s,
        E,
        H,
        I,
        ip,
        *shared,
        w2_w16=w2_w16,
        w1_w16=w1_w16,
        **stream_s,
    )


def w2h_k_order(world, inter):
    """The w2h family's K order of w2h (this rank's H / world rows over every rank's ``inter`` slice, kernels.md 2.1)
    in 64-K units: every rank's full 128-K groups in rank order, then -- ``inter`` % 128 == 64 -- the ranks' 64-K tail
    groups (rank 2 t's and 2 t + 1's in 128-K block t of the tail); the identity when ``inter`` % 128 == 0."""
    assert inter % 64 == 0 and (inter % 128 == 0 or world % 2 == 0), (world, inter)
    nf, units = inter // 128, inter // 64
    order = [q * units + 2 * j + h for q in range(world) for j in range(nf) for h in range(2)]
    return order + [q * units + 2 * nf for q in range(world) if inter % 128]
