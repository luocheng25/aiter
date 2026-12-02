# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx942 four-wave A8W4 Down for MoE prefill: FP8 activations x MXFP4 weights, one sorted block of BM routes by
the hidden dimension (1/NSPLIT of it) per workgroup, 64 hidden columns at a time.

Source: the default prefill Down kernel of ``gemm2.py`` with MXFP4 weights. The compute stage of a block, its
priority and its MFMA / VALU / VMEM interleave follow ``gemm2_8x1`` (``priority``, ``schedule_pack``).

Tile: the workgroup gathers its block's BM x K FP8 activation rows A (by sorted id) into LDS, in one pass, or in two
of whole 64-K blocks for K > 512 when the tile exceeds 32 KiB (K = 576: 5 + 4 blocks, 20 KiB instead of 36, so that
two workgroups fit per CU), and reads them into registers once (``frag_act``, the MMA's B operand, resident to the
end); the LDS then holds the output double buffer C[2] (bm x 64 BF16 each). The workgroup walks its part of the
hidden dimension in 64-column blocks n; wave w reads columns 16w .. 16w+15 of each block in the ``common_a8w4``
layout into one of two register slots (per lane KB = K/64 weight dwordx2 W(n, kb), KQ delta dwords D(n, q), one
dwordx4 of channel factors S(n)), decodes them to FP8 (``frag_w``, the A operand) and runs MFMA 16x16x32 FP8 into its
C fragment acc(n) (bm/16 tiles of 4 f32 per lane; two fragments, ``fragC[n % 2]``). Epilogue of a block: x channel
factor, x row scale (activation scale x routing weight, one VGPR per 16-row tile), RNE to BF16, through C[n % 2] to
the block's rows by sorted position (``sorted_sum`` adds a token's routes). Each workgroup also stores the sorted
row of every valid route of its block into ``loc`` [M, LOC_TOPK] (the sort's own inverse output costs more). When
row BM/2 of the block is padding the body runs on bm = BM/2 rows (a second specialization of the same schedule).
With ``ATOMIC`` the output is the BF16 [M, N] result, zeroed by the caller, and no ``loc`` is stored: the store stage
adds each row of a block's tile into its token's output row with BF16x2 atomics (lane l of wave w takes the channel
pair l % 32 of rows 8i + 2w + l // 32, i < bm/8, from C by 32-bit LDS reads, so one global_atomic_pk_add_bf16 adds two
whole 128-byte row segments); a padding row (its gathered activations and row scale are 0, so its values are +-0) adds
into valid row r % P of the P valid rows, which lead the block, so that every atomic is unconditional (rule 6).
Packed FP32 VALU ops are disabled (``-packed-fp32-ops``, as in ``gemm2_8x1``): a v_pk_* op never issues beside an
MFMA (thread trace at K = 192: 0 of 169 140; with them the schedule below is 4% slower there), and the row scale takes
one VGPR per tile instead of a C fragment.

QUANT_A (prefill without the separate row quantization): the input is the Gate/Up's BF16 intermediate (``gemm1_a8w4``
MID_BF16) and the workgroup quantizes its block's rows itself while gathering them, with the bytes of ``quant_a8w4``'s
row quantization of BF16 rows (each value exactly an f32 by a shift; ``scale = amax / 240``, the reciprocal and two
FMA corrections, FP8 E4M3FNUZ, ``-0`` stored as +0), so A in LDS, and everything after it, is bit for bit that of the
FP8 rows ``quant_a8w4`` makes of the same intermediate. Row r of the block belongs to the QA_LANES = 256 / BM
consecutive lanes ``QA_LANES r ..`` (one wave holds whole rows): lane ``sub`` of them loads the 16-byte pieces
``sub + QA_LANES j`` of the row (8 values each, QA_PIECES of them; one row segment of 16 QA_LANES bytes per load), the
row's abs-max meets in DPP maxima, and each piece is written as two FP8 dwords (one ds_write_b64) into A's swizzled
layout. Each row scale (the quantization scale x the routing weight, the product of the FP8 path) goes through LDS
after A (RS, 4 BM bytes) to the epilogue's lanes. A wave whose first row is padding (valid rows lead a block) loads
nothing and writes zeros. The gather runs at s_setprio QA_PRIO, above the compute stages (QA_COMPUTE_PRIO; 3 in the
other Downs) of the CU's other workgroups: the BF16 rows (2 bytes an element instead of 1) lengthen the workgroup's
prologue, which the other workgroups of the CU do not cover (their blocks are latency bound), and their weight loads
and atomics would otherwise go first. Measured against the atomic FP8 Down after a8w4_row_quant_fp8 (same process,
Qwen TP2 / TP4 M4096-32768): the ``ATOMIC`` Down +1.3-3.4% / -0.2-0.9%, less than the row quantization it replaces
(M32768: 7.3% / 6.3% of the atomic Down's time); an f32 intermediate (4 bytes an element) took +6.0% / +3.7% at
M32768. The VALU of the quantization itself costs nothing measurable.

Schedule: grid (NSPLIT, sorted blocks): NSPLIT > 1 splits the hidden dimension over NSPLIT workgroups per sorted
block (each gathers the block's activations again), so few sorted blocks still fill the machine. XCD_CHUNK > 0: a
1-D grid ordered as in ``a8w4_gemm1`` (chunks of XCD_CHUNK consecutive sorted blocks, all their parts, dealt to the
XCDs in turn, so that blocks of one expert share its weights in L2).

K step: the compute stage of block n (weights in slot s = n % 2, s_setprio 3, with QUANT_A QA_COMPUTE_PRIO) is KB
steps, each fenced by sched_barrier, plus a head and a tail; sched_group_barrier issues each MFMA of a step, then one
of the step's loads (while any is left), late: in step WRITE_AT the LDS writes of the BF16 tile after the first MFMAs,
then the MFMA's share of the step's VALU::

    step   MFMA (bm/8)              VALU                                     VMEM -> slot 1 - s     LDS write
    head   -                        decode W(n, 0)                           -                      -
    k      acc(n) += W(n, k) A(k)   decode W(n, k+1); late: tiles EPI_AT[k]  LOAD_AT[k] of n+1      late, k = WRITE_AT:
                                    of the epilogue of acc(n-1)                                     acc(n-1) -> C[1-s]
    tail   -                        acc(n) x S(n)                            -                      -

then (s_setprio 0) without late epilogue the epilogue of acc(n) -> C[s]; s_barrier; store stage: C -> routes of
block n-1 (late) or n (ds_read_b128 + buffer_store_dwordx4 with the cache policy bits ``OUT_AUX``). With ``ATOMIC``
and no late epilogue the store stage of block n-1 (C[1-s]) rides in the steps of block n instead, rows STORE_AT[k] in
step k: their 32-bit LDS reads after the step's first MFMA, one atomic after each of the step's last MFMAs::

    step   MFMA (bm/8)              VALU                         VMEM -> slot 1 - s     LDS read      VMEM write
    k      acc(n) += W(n, k) A(k)   decode W(n, k+1); row offset  LOAD_AT[k] of n+1      C[1-s] rows   atomics of
                                    + column per atomic                                  STORE_AT[k]   STORE_AT[k]

and the last block's tile goes out after the loop (with a late epilogue, K >= 512, the atomics replace the stores of
the store stage after the s_barrier). Prologue: gather A, all loads of block 0. Late epilogue (K >= 512, 10-12%
faster there than right after the block): acc(n-1) lives one block longer (+15-21 VGPRs); at K = 256 that costs a
wave per SIMD (4 -> 3), at K = 320 it measured 1-1.5% slower and at K = 192 the same, so smaller K keep the epilogue
right after the block.

Naming: n = 64-column block of the hidden dimension (n0: the part's first), k / kb = 64-K step / block, s = slot;
``load_g2r`` (global -> VGPR), ``write_r2s`` (VGPR -> C), ``store_s2g`` (C -> routes, or with ``ATOMIC`` added into
the output; ``store_rows`` some rows of it); LOAD_ORDER / LOAD_AT, EPI_AT and WRITE_AT are the trace-time tables of the
loads, epilogue tiles and the BF16 tile's LDS write per step, STORE_AT the rows of the atomic store stage per step;
``row_off`` the output byte offset of each of the lane's rows (its token's row plus its channel pair);
QUANT_A: ``quant_gather_g2s`` (BF16 rows -> FP8 A and RS), QA_LANES lanes per row, QA_PIECES 16-byte pieces per lane,
RS_BASE the byte offset of RS, QA_PRIO / QA_COMPUTE_PRIO the s_setprio of the gather / of the compute stages.

Pipeline rules, to keep when editing the kernel body:

1. Prefetch distance one block: block n+1's loads go into slot 1 - s during block n's steps, in LOAD_ORDER (each
   delta dword ahead of the weights it decodes, the channel factors last) spread over the KB steps, so the waits of
   block n+1 retire loads issued 0.7-1 block of MFMAs earlier. Issuing them batched at the stage head (all waves at
   once) brought the memory stalls back (thread trace at K = 576: 2.4% -> 12.8% of a wave's span).
2. The sched_barrier of every step keeps LLVM from hoisting the next block's decode and MFMAs across the stage and
   sinking its loads to the stage end (the tree before M20: waits 1-4 MFMAs after a load, VMEM stall 8.9%).
3. C[2]: a block's BF16 tile is written before an s_barrier and read (store stage) after it; C[b] is written again
   two blocks later, after the next s_barrier, when every wave has read it. The late write sits in step WRITE_AT (the
   step after the last epilogue tile, at most the last) so that its LDS writes retire under the remaining MFMAs
   instead of in the s_waitcnt lgkmcnt(0) ahead of the s_barrier (K >= 512: 2% faster than at the stage tail).
4. The schedule orders instructions only: each accumulator's MFMA chain and the epilogue's operations (x S, x row
   scale, RNE) keep their order by data dependence, so the output is bit-identical to any other order.
5. decode W(n, 0) stays in the stage head: moved into block n-1's last step (under its MFMAs) it shortens the
   distance of the loads it waits for by a step and measured 0.6-2.1% slower (K = 192 worst).
6. ``ATOMIC``: every atomic is unconditional, in straight-line code. LLVM's wait insertion merges the paths of a branch
   at the shortest distance, so an atomic skipped on one path (a padding row) drops all of them from its vmcnt count;
   the hardware counts them in order, and the next block's first wait then waited for the atomics just issued
   (thread trace at K = 192: s_waitcnt vmcnt(4) instead of vmcnt(12), ~1500 cycles per two blocks).
7. ``ATOMIC`` without late epilogue: block n-1's tile in C[1-s] is read during block n's steps, before the s_barrier
   that ends block n, and C[1-s] is written again by block n+1's epilogue after it. The atomics are the store stage's
   throughput limit (thread trace: VMEM issue stalls lead); spread over the steps they stall one wave at a time
   while the others issue MFMAs (Qwen TP2 / TP4 M4096-32768: the call 1-1.5% faster than as a burst at the head).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import rocdl as rocdl_dialect
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw

from . import common as fxh
from . import common_a8w4 as a8w4
from .quant_a8w4 import _SMALL_SCALE, _buffer_rsrc, _pack_fp8x4, _store
from .stream_a8w4 import _atomic_add_bf16x2

# Larger K stages the activation tile in two passes when it exceeds 32 KiB (see compile_a8w4_gemm2).
A_TWO_PASS_MIN_K = 512
# DPP controls of the QUANT_A row abs-max over QA_LANES consecutive lanes: quad_perm xor 1, quad_perm xor 2,
# row_half_mirror (the other quad of 8 lanes), row_mirror (the other 8 of 16).
_QA_DPP = (0xB1, 0x4E, 0x141, 0x140)
# s_setprio of the QUANT_A gather and of the QUANT_A Down's compute stages (other Downs: 3; the rest at 0): the gather
# above the compute stages of the CU's other workgroups, whose weight loads and atomics would otherwise go first
# (atomic Down, same process, Qwen TP2 / TP4 M32768, rows of an f32 intermediate: the Down 2.1% / 1.6% faster than with
# the gather at 2 under compute stages at 3; with BF16 rows the whole call measured the same at 3 / 3 and 2 / 3).
QA_PRIO = 3
QA_COMPUTE_PRIO = 2


def _dpp_max(value, ctrl):
    """``max(value, value of the lane that DPP control ctrl selects)`` (non-negative f32)."""
    # Raw DPP move: FlyDSL 0.5.3 has no typed DPP operand (as decode_a8w4._wave_max).
    bits = value.bitcast(fx.Int32)
    moved = fx.rocdl.update_dpp(
        fx.Int32.ir_type, _raw(bits), _raw(bits), ctrl, 0xF, 0xF, False
    )
    return fx.maxnumf(value, fx.Int32(moved).bitcast(fx.Float32))


def _lds_store_at(ptr, value, elem, align):
    """Store the vector ``value`` of ``elem`` through the LDS pointer ``ptr`` (any element type)."""
    fx.ptr_store(
        value,
        fx.recast_iter(
            fx.PointerType.get(elem.ir_type, fx.AddressSpace.Shared, align), ptr
        ),
    )


def _lds_load_at(ptr, elem, align):
    """One ``elem`` loaded through the LDS pointer ``ptr`` (any element type)."""
    return fx.ptr_load(
        fx.recast_iter(
            fx.PointerType.get(elem.ir_type, fx.AddressSpace.Shared, align), ptr
        ),
        result_type=Vec.make_type(1, elem),
    )[0]


def compile_a8w4_gemm2(
    *,
    N,
    K,
    TOPK,
    BLOCK_TILE_SIZE_M=64,
    E=None,
    NSPLIT=1,
    TWO_PASS=True,
    XCD_CHUNK=0,
    LOC_TOPK=None,
    OUT_AUX=0,
    ATOMIC=False,
    QUANT_A=False,
):
    """Build the A8W4 Down launcher.

    ``N`` = hidden (``N % 256 == 0``), ``K`` = I (``K % 64 == 0``; pad I in the weights);
    ``BLOCK_TILE_SIZE_M * K`` must be a multiple of 4096 and at most 64 KiB.
    Launch arguments: x FP8 [M, TOPK, K], w and w_delta (``common_a8w4`` layout, uint8),
    out BF16 [task_num * BLOCK_TILE_SIZE_M, N] by sorted row, sorted_ids, sorted_weights,
    sorted_expert_ids, num_valid_ids, w_scale f32 [E, N], x_scale f32 [M, TOPK], loc int32 [M, TOPK]
    (receives the sorted row of each valid route; entries of routes the sort dropped keep their
    value), then M, task_num, stream. ``TWO_PASS=False`` keeps the one-pass activation staging for any K.
    ``XCD_CHUNK`` > 0: a 1-D grid ordered as in ``a8w4_gemm1`` (chunks of ``XCD_CHUNK`` consecutive sorted blocks,
    all their hidden-dimension parts, dealt to the XCDs in turn, so blocks of one expert share its weights in L2).
    ``LOC_TOPK`` (default ``TOPK``): the columns of ``loc``, [M, LOC_TOPK] (a fused shared expert's column after the
    routed ones, which this kernel leaves alone).
    ``OUT_AUX``: the cache policy bits of the BF16 output stores (0: the default policy; 2: non-temporal).
    ``ATOMIC``: out is the BF16 [M, N] output, zeroed by the caller, and each route is added into its token's row
    with agent-scope BF16x2 atomics (the sum is not bit-reproducible); loc is left alone (``OUT_AUX`` must be 0).
    ``QUANT_A``: x is the BF16 intermediate [M, TOPK, K] (``gemm1_a8w4`` MID_BF16; M * TOPK * K * 2 < 2**31 bytes),
    which the kernel quantizes per row itself with the bytes of ``quant_a8w4.compile_row_quant_fp8(K, "bf16")`` (the
    module docstring); x_scale (an f32 pointer) is not read. One-pass staging only (``K <= A_TWO_PASS_MIN_K`` or
    ``TWO_PASS=False``), ``K % (8 * 256 / BLOCK_TILE_SIZE_M) == 0``. With ``ATOMIC`` too, A and the row scales are the
    same bytes; only the sum into out differs (atomic, not bit-reproducible).
    Not cached here: ``aiter.ops.flydsl.moe_a8w4`` caches the launcher per device.
    """
    BM = BLOCK_TILE_SIZE_M
    LOC_TOPK = TOPK if LOC_TOPK is None else LOC_TOPK
    assert LOC_TOPK >= TOPK
    assert not (ATOMIC and OUT_AUX), "the atomic Down takes no cache policy bits"
    assert (N // 64) % (
        2 * NSPLIT
    ) == 0, f"Down N={N} must split into {NSPLIT} parts of an even number of 64 rows"
    assert K % 64 == 0, f"Down K={K} must be a multiple of 64"
    assert N % 256 == 0, f"Down N={N} must be a multiple of 256"
    assert 16 <= BM <= 256 and BM % 16 == 0
    assert BM * K <= 64 * 1024, f"Down A tile needs {BM * K} B of LDS"
    assert (
        BM * K % (256 * 16) == 0
    ), f"Down A gather needs BLOCK_TILE_SIZE_M * K={BM * K} % 4096 == 0"
    KB = K // 64
    # The BM x K activation tile goes through LDS in one pass, or for K > A_TWO_PASS_MIN_K with BM * K above 32 KiB in
    # two passes of whole 64-column blocks (K = 576: 5 + 4 blocks, 20 KiB of LDS instead of 36 KiB, two workgroups per
    # CU instead of one); each pass's fragments are read before the next pass overwrites the LDS.
    one_pass = not TWO_PASS or K <= A_TWO_PASS_MIN_K or BM * K <= 32 * 1024
    A_BLOCKS = [KB] if one_pass else [-(-KB // 2), KB // 2]
    A_COLS = [64 * b for b in A_BLOCKS]
    A_K0 = [64 * sum(A_BLOCKS[:p]) for p in range(len(A_BLOCKS))]
    A_PART = [p for p, b in enumerate(A_BLOCKS) for _ in range(b)]
    assert all(
        BM * c % (256 * 16) == 0 for c in A_COLS
    ), f"Down A gather passes {A_COLS} need BM * cols % 4096 == 0"
    # QUANT_A: QA_LANES consecutive lanes per row of the block (whole rows per wave), QA_PIECES 16-byte pieces of 8 BF16
    # values per lane, the row scales RS (f32 [BM]) at byte RS_BASE of the LDS, after A.
    QA_LANES = 256 // BM
    QA_PIECES = K // (8 * QA_LANES)
    RS_BASE = BM * max(A_COLS)
    if QUANT_A:
        assert one_pass, f"QUANT_A stages A in one pass (K={K})"
        assert 256 % BM == 0 and QA_LANES <= 16 and K % (8 * QA_LANES) == 0, (BM, K)
    KQ = a8w4.delta_dwords(K)
    W_BYTES = a8w4.weight_bytes(N, K)
    D_BYTES = a8w4.delta_bytes(N, K)
    fp8 = fx.Float8E4M3FNUZ
    flyobj = fxh.FlyObjCache()
    CHUNK = XCD_CHUNK * NSPLIT  # workgroups of one XCD chunk
    # Loads of a block in issue order (each delta dword ahead of the weights it decodes, the channel factors last),
    # and the ones that step k of the previous block's compute stage issues.
    LOAD_ORDER = []
    for kb in range(KB):
        if kb % 4 == 0:
            LOAD_ORDER.append(("d", kb // 4))
        LOAD_ORDER.append(("w", kb))
    LOAD_ORDER.append(("s", 0))
    LOAD_AT = [
        LOAD_ORDER[k * len(LOAD_ORDER) // KB : (k + 1) * len(LOAD_ORDER) // KB]
        for k in range(KB)
    ]
    # Epilogue of block n-1 in the steps of block n from K = 512 on (see the module docstring), the 16-row tiles spread
    # evenly: EPI_AT[bm][k] = the tiles that step k computes; WRITE_AT[bm]: the step after the last tile (or the last
    # step), which writes the BF16 tile to C, so that its LDS writes retire before the stage's s_barrier.
    LATE_EPILOGUE = K >= 512
    EPI_AT = {
        bm: [
            [t for t in range(bm // 16) if t * KB // (bm // 16) == k] for k in range(KB)
        ]
        for bm in (BM, BM // 2)
    }
    WRITE_AT = {
        bm: min(KB - 1, 1 + max([k for k in range(KB) if at[k]], default=-1))
        for bm, at in EPI_AT.items()
    }
    # VALU ops of one 64-K decode and of one epilogue tile (4 x row scale, 4 x 2 RNE, 2 v_perm): the shares of the
    # sched_group_barrier pattern.
    DECODE_VALU = 20
    EPILOGUE_TILE_VALU = 14

    def _part(part):
        """This workgroup's part of the hidden dimension (grid x without XCD_CHUNK)."""
        return part if XCD_CHUNK > 0 else fx.Int32(fx.gpu.block_idx.x)

    # LDS: A, then the output double buffer C[2] in the same bytes; QUANT_A also the row scales RS after A.
    if QUANT_A:

        @fx.union
        class SharedStorage:
            A: fx.Array[fp8, BM * max(A_COLS)]
            C: fx.Array[fx.BFloat16, 2 * BM * 64]
            RS: fx.Array[fx.Uint8, RS_BASE + 4 * BM]

    else:

        @fx.union
        class SharedStorage:
            A: fx.Array[fp8, BM * max(A_COLS)]
            C: fx.Array[fx.BFloat16, 2 * BM * 64]

    def _rne_bits(value):
        bits = value.bitcast(fx.Uint32)
        return bits + ((bits >> 16) & fx.Uint32(1)) + fx.Uint32(0x7FFF)

    def _pack_bf16_rne(values):
        # Finite f32 -> BF16 round-to-nearest-even; one v_perm keeps the high halves of a pair.
        words = [
            a8w4._perm(
                _rne_bits(values[2 * i + 1]), _rne_bits(values[2 * i]), 0x07060302
            )
            for i in range_constexpr(values.numel // 2)
        ]
        return Vec.from_elements(words, fx.Uint32).bitcast(fx.BFloat16)

    @flyc.kernel
    def a8w4_down_prefill(
        p_input: fx.Pointer,
        p_weight: fx.Pointer,
        p_w_delta: fx.Pointer,
        p_output: fx.Pointer,
        p_sorted_ids: fx.Pointer,
        p_sorted_weights: fx.Pointer,
        p_sorted_expert_ids: fx.Pointer,
        p_num_valid_ids: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_a_scale: fx.Pointer,
        p_loc: fx.Pointer,
        M: fx.Int32,
    ):
        # The cache holds IR of one trace, and a launcher can be traced again.
        flyobj.clear_all()
        tid = fx.gpu.thread_idx.x
        if const_expr(XCD_CHUNK > 0):
            wg = fx.Int32(fx.gpu.block_idx.x)
            step = wg // a8w4.XCDS
            work = ((step // CHUNK) * a8w4.XCDS + wg % a8w4.XCDS) * CHUNK + step % CHUNK
            part = work % NSPLIT
            e_idx = work // NSPLIT
        else:
            e_idx = fx.gpu.block_idx.y
            part = e_idx  # unused: _part reads grid x
        max_valid_id = fxh.view_as_torch_tensor(p_num_valid_ids, (1,), fx.Int32)[0]

        if e_idx * BM < max_valid_id:
            arg_p_input = fxh.view_as_torch_tensor(p_input, (M, TOPK, K), fp8)
            if const_expr(not ATOMIC):
                arg_p_output = fxh.view_as_torch_tensor(
                    fxh._as_ptr(p_output, fx.BFloat16) + fx.Int64(e_idx) * (BM * N),
                    (BM, N),
                )
            arg_p_sorted_ids = fxh.view_as_torch_tensor(
                fxh._as_ptr(p_sorted_ids) + e_idx * BM, (BM,), fx.Int32
            )
            arg_p_sorted_weights = fxh.view_as_torch_tensor(
                fxh._as_ptr(p_sorted_weights) + e_idx * BM, (BM,), fx.Float32
            )
            expert_id = fxh.view_as_torch_tensor(p_sorted_expert_ids, (1,), fx.Int32)[
                e_idx
            ]
            w_buf = a8w4.expert_bytes(p_weight, expert_id, W_BYTES)
            d_buf = a8w4.expert_bytes(p_w_delta, expert_id, D_BYTES)
            if const_expr(not ATOMIC):
                arg_p_output = fx.rocdl.make_buffer_tensor(arg_p_output, max_size=False)

            BLOCK_N = 64
            BLOCK_K = 64
            swz = fx.SwizzleType.get(3, 4, 3)

            lds = fx.SharedAllocator().allocate(SharedStorage)

            def lds_A(cols):
                return lds.A.peek().view(
                    fx.make_composed_layout(fx.static(swz), fxh.torch_layout(BM, cols))
                )

            ldsA0 = lds_A(A_COLS[0])

            arg_p_input = fx.rocdl.make_buffer_tensor(
                arg_p_input,
                max_size=False,
                num_records_bytes=fx.Int64(M) * (TOPK * K),
            )
            cp_atom = flyobj.get_buffer_copy_atom(arg_p_input.dtype, 128)

            def flatten_A(x):
                x = fx.select(x, [1, 0])
                return fx.group(x, 0, -1)

            def gather_A(part, k0):
                """Columns [k0, k0 + width of ``part``) of the block's BM activation rows -> ``part``, then a barrier."""
                cp_ldsA0 = flatten_A(part)
                cp_rows = flatten_A(
                    fxh.make_1d_coord_tensor(part, 0, fx.get_iter(arg_p_sorted_ids))
                )
                cp_cols = flatten_A(
                    fxh.make_1d_coord_tensor(part, 1, fx.make_int_tuple(k0))
                )
                for dst, row, col in fxh.all_copy_atoms(
                    cp_ldsA0, cp_rows, cp_cols, atom_bits=128, num_threads=256
                ):
                    sorted_id = row[0].bitcast(fx.Uint32)
                    atom_A = fxh.atom_tensor(
                        arg_p_input,
                        (sorted_id & 0xFFFFFF, sorted_id >> 24, col[0]),
                        128,
                    )
                    fx.copy(cp_atom, atom_A, dst)
                fx.gpu.barrier()

            # QUANT_A: A's bytes through a plain pointer (the swizzle is ldsA0's layout), RS after them.
            ldsA_ptr = lds.A.peek().ptr

            def quant_gather_g2s():
                """QUANT_A: the block's BM BF16 intermediate rows quantized per row (``quant_a8w4``'s bytes) -> A in
                ldsA0's layout, their row scales (quantization scale x routing weight) -> RS, then a barrier.
                """
                # The gather is on the critical path of the workgroup (its MFMAs wait for A) while the other
                # workgroups of the CU run their blocks: priority QA_PRIO for its loads and VALU, above their compute
                # stages (QA_COMPUTE_PRIO; routes Down with f32 rows, Qwen TP4 / TP2 M32768: the Down 2.5% / 1.9%
                # faster at 2 than at priority 0). Block 0's loads after it go at 0: kept at QA_PRIO the atomic Down
                # measured up to 1.2% slower.
                rocdl.s_setprio(QA_PRIO)
                row = fx.Int32(tid) // QA_LANES
                sub = fx.Int32(tid) % QA_LANES
                sid = arg_p_sorted_ids[row].bitcast(fx.Uint32)
                token = fx.Int32(sid & fx.Uint32(0xFFFFFF))
                rs_ptr = ldsA_ptr + RS_BASE + row * 4
                # Piece j of the lane: columns 8 (sub + QA_LANES j) .. +7, two FP8 dwords of A.
                a_ptrs = [
                    ldsA_ptr + ldsA0.layout(row, 8 * (sub + QA_LANES * j))
                    for j in range_constexpr(QA_PIECES)
                ]
                # Raw readfirstlane (as the half-block branch): valid rows lead a block, so a wave whose first row
                # is padding holds padding rows only and takes the scalar branch that writes zeros.
                lead = fx.Int32(rocdl.readfirstlane(T.i32, token))
                if lead < M:
                    # Raw 16-byte buffer loads at a per-lane byte offset (quant_a8w4's); padding rows (token M)
                    # read zeros past the end.
                    in_rsrc = _buffer_rsrc(p_input, fx.Int64(M) * (TOPK * K * 2))
                    base = (token * TOPK + fx.Int32(sid >> 24)) * (K * 2) + sub * 16
                    values = []
                    for j in range_constexpr(QA_PIECES):
                        raw = Vec(
                            rocdl_dialect.RawPtrBufferLoadOp(
                                ir.VectorType.get([4], fx.Int32.ir_type),
                                in_rsrc,
                                (base + j * (16 * QA_LANES)).ir_value(),
                                fx.Int32(0).ir_value(),
                                aux=ir.IntegerAttr.get(fx.Int32.ir_type, 0),
                            ).result
                        ).bitcast(fx.Uint32)
                        for i in range_constexpr(4):
                            # BF16 -> f32 exactly: the low value by a shift, the high one by a mask.
                            values.append((raw[i] << 16).bitcast(fx.Float32))
                            values.append(
                                (raw[i] & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32)
                            )
                    amax = abs(values[0])
                    for v in range_constexpr(1, len(values)):
                        amax = fx.maxnumf(amax, abs(values[v]))
                    for d in range_constexpr(QA_LANES.bit_length() - 1):
                        amax = _dpp_max(amax, _QA_DPP[d])
                    scale = amax / 240.0
                    scale = (scale == 0.0).select(fx.Float32(1.0), scale)
                    _lds_store_at(
                        rs_ptr,
                        Vec.from_elements(
                            [scale * arg_p_sorted_weights[row]], fx.Float32
                        ),
                        fx.Float32,
                        4,
                    )

                    def emit(quotient):
                        for j in range_constexpr(QA_PIECES):
                            dwords = []
                            for w in range_constexpr(2):
                                q = [
                                    quotient(values[8 * j + 4 * w + i])
                                    for i in range_constexpr(4)
                                ]
                                dwords.append(_pack_fp8x4(q))
                            _lds_store_at(
                                a_ptrs[j],
                                Vec.from_elements(dwords, fx.Uint32),
                                fx.Uint32,
                                8,
                            )

                    if scale >= fx.Float32(_SMALL_SCALE):
                        y = 1.0 / scale

                        def markstein(x):
                            q = x * y
                            q = fx.Float32(fx.fma(fx.fma(-q, scale, x), y, q))
                            return fx.Float32(fx.fma(fx.fma(-q, scale, x), y, q))

                        emit(markstein)
                    else:
                        emit(lambda x: x / scale)
                else:
                    for j in range_constexpr(QA_PIECES):
                        _lds_store_at(
                            a_ptrs[j],
                            Vec.from_elements([fx.Uint32(0)] * 2, fx.Uint32),
                            fx.Uint32,
                            8,
                        )
                    _lds_store_at(
                        rs_ptr,
                        Vec.from_elements([fx.Float32(0.0)], fx.Float32),
                        fx.Float32,
                        4,
                    )
                fx.gpu.barrier()
                rocdl.s_setprio(0)

            if const_expr(QUANT_A):
                quant_gather_g2s()
            else:
                gather_A(ldsA0, 0)

            nBN = N // BLOCK_N // NSPLIT
            # First 64-row block of this workgroup's part of the hidden dimension.
            n0 = _part(part) * nBN if NSPLIT > 1 else 0
            # The second mode (tokens, the MMA's N) broadcasts the per-channel scale with stride 0 and spans
            # one whole N tile (16): FlyDSL >= 0.5.1 rejects a fragment view whose extent is not a multiple
            # of the tile.
            arg_w_scale = fx.flat_divide(
                fx.make_view(
                    fxh._as_ptr(p_w_scale) + expert_id * N,
                    fx.make_layout((N, 16), (1, 0)),
                ),
                (BLOCK_N, 16),
            )
            # Activation scales by route (token * TOPK + slot); padding rows (token >= M) read 0 past the end.
            arg_a_scale_flat = fx.rocdl.make_buffer_tensor(
                fx.make_view(
                    fx.recast_iter(fx.Float32, fxh._as_ptr(p_a_scale)),
                    fx.make_layout(M * TOPK, 1),
                ),
                max_size=False,
                num_records_bytes=fx.Int64(M) * TOPK * 4,
            )

            def body(bm, ops):
                # Computes the first bm sorted rows; ops is a fresh builder cache per variant.
                ldsA = fx.flat_divide(ldsA0, (bm, BLOCK_K))
                layoutC = fx.make_composed_layout(
                    fx.static(swz), fx.make_ordered_layout((bm, BLOCK_N, 2), (1, 0, 2))
                )
                layoutCt = fx.make_composed_layout(
                    fx.static(swz), fx.make_ordered_layout((BLOCK_N, bm, 2), (0, 1, 2))
                )
                ldsC = lds.C.peek().view(layoutC)
                ldsCt = lds.C.peek().view(layoutCt)
                mm = ops.create_thr_mma(fp8, (4, 1, 1))

                c_fake_tensor = fx.make_view(
                    fx.get_iter(arg_p_input),
                    fx.make_ordered_layout((BLOCK_N, bm), (0, 1)),
                )
                fragC = [
                    mm.make_fragment_C(c_fake_tensor),
                    mm.make_fragment_C(c_fake_tensor),
                ]
                fragC_bf16 = fx.make_fragment_like(fragC[0], fx.BFloat16)

                frag_act = [
                    ops.load_tiled_mma_fragB(
                        mm, ldsA, [None, None, 0, None], copy_atom_bits=128
                    )
                ]
                for p in range_constexpr(1, len(A_COLS)):
                    fx.gpu.barrier()  # Every wave has read the previous part before it is overwritten.
                    part = lds_A(A_COLS[p])
                    gather_A(part, A_K0[p])
                    frag_act.append(
                        ops.load_tiled_mma_fragB(
                            mm,
                            fx.flat_divide(part, (bm, BLOCK_K)),
                            [None, None, 0, None],
                            copy_atom_bits=128,
                        )
                    )
                if const_expr(QUANT_A):
                    # The row scales from RS, read ahead of the barrier: RS shares its bytes with C.
                    qa_lane = fx.Int32(tid) % 64
                    rs_rows = [
                        _lds_load_at(
                            ldsA_ptr + RS_BASE + (qa_lane % 16 + t * 16) * 4,
                            fx.Float32,
                            4,
                        )
                        for t in range_constexpr(bm // 16)
                    ]
                fx.gpu.barrier()  # Finish reading ldsA before ldsC reuses its storage.

                # One row scale (activation scale x routing weight) per 16-row MMA tile, as every value of a lane's
                # C fragment in tile t belongs to token 16 t + lane % 16.
                lane = fx.Int32(tid) % 64
                row_scale = []
                for t in range_constexpr(bm // 16):
                    if const_expr(QUANT_A):
                        row_scale.append(rs_rows[t])
                    else:
                        row = lane % 16 + t * 16
                        sorted_id = arg_p_sorted_ids[row].bitcast(fx.Uint32)
                        a_sc = arg_a_scale_flat[
                            fx.Int32(sorted_id & 0xFFFFFF) * TOPK
                            + fx.Int32(sorted_id >> 24)
                        ]
                        row_scale.append(a_sc * arg_p_sorted_weights[row])

                # Decoded FP8 weight operand of one 64-row block: (8, 1, 2, KB).
                w_fake = fx.make_view(
                    fx.get_iter(arg_p_input),
                    fx.make_layout((BLOCK_N, BLOCK_K, KB), (K, 1, BLOCK_K)),
                )
                frag_w = mm.make_fragment_A(w_fake)
                w_voff, d_voff = a8w4.lane_offsets(tid, K)
                w_regs = [
                    [
                        fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Uint32)
                        for _ in range(KB)
                    ]
                    for _ in range(2)
                ]
                d_regs = [
                    [
                        fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Uint32)
                        for _ in range(KQ)
                    ]
                    for _ in range(2)
                ]
                frag_pc_scales = [None, None]

                def load_g2r(n, slot, loads):
                    """VMEM loads of block n into ``slot``: ("d", q) delta dword q, ("w", kb) the weights of 64-K
                    block kb, ("s", 0) the channel factors."""
                    rb = (n0 + n) * (BLOCK_N // 16)
                    for i in range_constexpr(len(loads)):
                        kind, j = loads[i]
                        if const_expr(kind == "w"):
                            w_regs[slot][j].store(
                                a8w4.load_dwordx2(
                                    w_buf,
                                    w_voff,
                                    fx.Int32((rb * KB + j) * a8w4.W_BLOCK_BYTES),
                                )
                            )
                        elif const_expr(kind == "d"):
                            d_regs[slot][j].store(
                                a8w4.load_dword(
                                    d_buf,
                                    d_voff,
                                    fx.Int32((rb * KQ + j) * a8w4.D_BLOCK_BYTES),
                                )
                            )
                        elif const_expr(frag_pc_scales[slot] is None):
                            frag_pc_scales[slot] = ops.load_tiled_mma_fragC(
                                mm,
                                arg_w_scale,
                                [None, None, n0 + n, 0],
                                copy_atom_bits=128,
                            )
                        else:
                            ops.load_tiled_mma_fragC(
                                mm,
                                arg_w_scale,
                                [None, None, n0 + n, 0],
                                frag_pc_scales[slot],
                            )

                def decode(slot, kb):
                    """FP4 -> FP8 of the weights of 64-K block kb in ``slot`` (DECODE_VALU ops)."""
                    lut = a8w4.fp8_lut(
                        d_regs[slot][kb // 4].load()[0],
                        fx.Uint32((kb % 4) * 0x01010101),
                    )
                    raw = w_regs[slot][kb].load()
                    for c in range_constexpr(2):
                        frag_w[None, 0, c, kb].store(a8w4.fp4x8_to_fp8(raw[c], lut))

                tcopyLDS, cp_ldsc = ops.get_tiled_copy_coalesced_mn(
                    ldsC[None, None, 0],
                    copy_atom_bits=32 if ATOMIC else 128,
                    num_threads=256,
                )
                thrv_ldsC = tcopyLDS.partition_S(ldsC)
                copy_atom_ = ops.get_universal_copy_atom(fragC_bf16.dtype, 64)
                tcopy = ops.get_tiled_mma_copy(copy_atom_, mm, "C")
                fragC_bf16r = ops.get_retile(tcopy, fragC_bf16)
                thrv_ldsCt = ops.get_partition_D(tcopy, ldsCt)

                def epilogue_tile(acc, t):
                    """Row scale and RNE BF16 of 16-row tile t of a C fragment (channel factor applied) into
                    fragC_bf16 (EPILOGUE_TILE_VALU ops)."""
                    vals = acc[None, 0, t].load()
                    fragC_bf16[None, 0, t].store(
                        _pack_bf16_rne(
                            Vec.from_elements(
                                [vals[v] * row_scale[t] for v in range_constexpr(4)],
                                fx.Float32,
                            )
                        )
                    )

                def write_r2s(buf):
                    fx.copy(copy_atom_, fragC_bf16r, thrv_ldsCt[None, None, None, buf])

                if const_expr(ATOMIC):
                    # Store stage of the atomic Down: lane l of wave w reads the channel pair l % 32 of rows
                    # 8 i + 2 w + l // 32 (i < bm / 8) from C, so that one atomic adds two whole 128-byte row segments.
                    # Per row: the byte offset of its token's row plus the lane's pair, computed once; the block's
                    # columns join it per atomic. Every atomic runs unconditionally: a skipped atomic on one path of a
                    # branch makes LLVM's merged vmcnt count miss all of them, and the next block's first wait then
                    # waits for the atomics just issued. A padding row (its gathered activations and row scale are 0,
                    # so its values are +-0) adds into valid row r % P of the P valid rows (they lead the block).
                    fragOut = fx.make_fragment_like(thrv_ldsC[None, None, None, 0])
                    out_base = fx.Int64(fx.ptrtoint(p_output))
                    lane_pair = (fx.Int32(tid) % 32) * 4
                    # P: the valid rows of the bm, counted 64 at a time (lane l takes row 64 c + l).
                    lane = fx.Int32(tid) % 64
                    valid = fx.Int32(0)
                    for c in range_constexpr(-(-bm // 64)):
                        in_rows = lane + 64 * c < bm
                        sid = arg_p_sorted_ids[
                            in_rows.select(lane + 64 * c, fx.Int32(0))
                        ].bitcast(fx.Uint32)
                        row_ok = in_rows & (fx.Int32(sid & 0xFFFFFF) < M)
                        # Raw ballot: FlyDSL 0.5.3 has no typed wave vote (see stream_a8w4._fp8_bytes).
                        valid = valid + fx.Int32(
                            fx.math.ctpop(fx.Int64(rocdl.ballot(T.i64, row_ok))).to(
                                fx.Int32
                            )
                        )
                    valid = (valid > 0).select(valid, fx.Int32(1))
                    row_off = []
                    for i in range_constexpr(bm // 8):
                        row = fx.Int32(tid) // 32 + 8 * i
                        row = (row < valid).select(row, row % valid)
                        sid = arg_p_sorted_ids[row].bitcast(fx.Uint32)
                        row_off.append(fx.Int32(sid & 0xFFFFFF) * (N * 2) + lane_pair)

                    def store_rows(n, buf, rows):
                        """LDS reads, then atomics, of rows ``rows`` (i < bm / 8) of block n's tile in C[buf]."""
                        for i in rows:
                            fx.copy(
                                cp_ldsc,
                                thrv_ldsC[None, i, None, buf],
                                fragOut[None, i, None],
                            )
                        # The block's column bytes join each row's 32-bit offset per atomic (one VALU add): a
                        # loop-variant offset keeps LLVM from hoisting a 64-bit address per row out of the loop (two
                        # VGPRs each, a wave per SIMD at K 320), and the zero-extended offset of the kernel argument's
                        # base gives the saddr form.
                        col = fx.Int32((n0 + n) * (BLOCK_N * 2))
                        for i in rows:
                            _atomic_add_bf16x2(
                                out_base + fx.Int64(fx.Uint32(row_off[i] + col)),
                                fragOut[None, i, None].load().bitcast(fx.Uint32)[0],
                            )

                    def store_s2g(n, buf):
                        store_rows(n, buf, list(range(bm // 8)))

                else:
                    out_tiles = fx.flat_divide(arg_p_output, (bm, BLOCK_N))
                    cp_atom_out_128b = fx.make_copy_atom(
                        fx.rocdl.BufferCopy(128, OUT_AUX), fx.BFloat16
                    )
                    thrv_out = tcopyLDS.partition_D(out_tiles)
                    fragOut = fx.make_fragment_like(thrv_ldsC[None, None, None, 0])

                    def store_s2g(n, buf):
                        fx.copy(cp_ldsc, thrv_ldsC[None, None, None, buf], fragOut)
                        fx.copy(
                            cp_atom_out_128b,
                            fragOut,
                            thrv_out[None, None, None, 0, n0 + n],
                        )

                # MFMAs of one 64-K step: bm/16 tiles x two K halves.
                num_mfma = bm // 8
                epi_at = EPI_AT[bm]
                # Rows (i < bm / 8) of the atomic store stage per 64-K step, spread evenly.
                STORE_AT = [
                    [i for i in range(bm // 8) if i * KB // (bm // 8) == k]
                    for k in range(KB)
                ]

                # LDS writes of one wave's BF16 C tile.
                num_c = bm // 32

                def interleave(num_valu, num_vmem, write=False, num_st=0):
                    """sched_group_barrier pattern of a 64-K step: each MFMA, one of its num_vmem loads while
                    any is left, then its share of its num_valu VALU ops; ``write``: the C tile's LDS writes
                    after the first MFMAs; ``num_st``: the LDS reads of that many rows of the stored tile after the
                    first MFMA and their atomics after the last ones."""
                    for j in range_constexpr(num_mfma):
                        rocdl.sched_group_barrier(0x008, 1, 0)  # MFMA
                        if const_expr(j < num_vmem):
                            rocdl.sched_group_barrier(0x020, 1, 0)  # VMEM read
                        if const_expr(num_st > 0 and j == 0):
                            rocdl.sched_group_barrier(0x100, num_st, 0)  # DS read
                        if const_expr(num_mfma - num_st <= j):
                            rocdl.sched_group_barrier(0x040, 1, 0)  # VMEM write
                        if const_expr(write and 1 <= j <= num_c):
                            rocdl.sched_group_barrier(0x200, 1, 0)  # DS write
                        share = (
                            num_valu * (j + 1) // num_mfma - num_valu * j // num_mfma
                        )
                        if const_expr(share > 0):
                            rocdl.sched_group_barrier(0x002, share, 0)  # VALU

                def compute_block(slot, load_n=None, prev=LATE_EPILOGUE, store=None):
                    """Compute stage of the block in ``slot`` into fragC[slot] (the K step table of the module
                    docstring): with ``load_n`` the loads of block load_n go into the other slot, with ``prev`` (late
                    epilogue) the epilogue of fragC[1 - slot] (the previous block) rides in the steps and its BF16 tile
                    goes to C[1 - slot] in step WRITE_AT; with ``store`` = (n, buf) (atomic Down) the store stage of
                    block n's tile in C[buf] rides in the steps, rows STORE_AT[k] in step k.
                    """
                    acc = fragC[slot]
                    rocdl.sched_barrier(0)
                    rocdl.s_setprio(QA_COMPUTE_PRIO if QUANT_A else 3)
                    decode(slot, 0)
                    acc.fill(0)
                    for k in range_constexpr(KB):
                        rocdl.sched_barrier(0)
                        num_valu = 0
                        if const_expr(k + 1 < KB):
                            decode(slot, k + 1)
                            num_valu += DECODE_VALU
                        if const_expr(prev):
                            for i in range_constexpr(len(epi_at[k])):
                                epilogue_tile(fragC[1 - slot], epi_at[k][i])
                            num_valu += EPILOGUE_TILE_VALU * len(epi_at[k])
                        num_vmem = 0
                        if const_expr(load_n is not None):
                            # VMEM of block load_n
                            load_g2r(load_n, 1 - slot, LOAD_AT[k])
                            num_vmem = len(LOAD_AT[k])
                        act = frag_act[A_PART[k]][
                            None, None, None, k - A_K0[A_PART[k]] // BLOCK_K
                        ]
                        num_st = 0
                        if const_expr(store is not None):
                            store_rows(store[0], store[1], STORE_AT[k])
                            num_st = len(STORE_AT[k])
                        fx.gemm(mm, acc, frag_w[None, None, None, k], act, acc)
                        write = prev and k == WRITE_AT[bm]
                        if const_expr(write):
                            write_r2s(1 - slot)
                        interleave(num_valu, num_vmem, write, num_st)
                    rocdl.sched_barrier(0)
                    for fc, fpc in fxh.all_elements(acc, frag_pc_scales[slot]):
                        fc.store(fc.load() * fpc.load())
                    rocdl.s_setprio(0)
                    rocdl.sched_barrier(0)

                def epilogue(slot):
                    """Epilogue of the block in ``slot`` right after it: BF16 of fragC[slot] -> C[slot]."""
                    for t in range_constexpr(bm // 16):
                        epilogue_tile(fragC[slot], t)
                    write_r2s(slot)

                def block(n, slot, load_n=None):
                    """Block n >= 1 (weights in ``slot``) and the store stage of block n-1 (from C[1 - slot])."""
                    if const_expr(LATE_EPILOGUE):
                        compute_block(slot, load_n)
                        fx.gpu.barrier()
                        store_s2g(n - 1, 1 - slot)
                    elif const_expr(ATOMIC):
                        compute_block(slot, load_n, store=(n - 1, 1 - slot))
                        epilogue(slot)
                        fx.gpu.barrier()
                    else:
                        store_s2g(n - 1, 1 - slot)
                        compute_block(slot, load_n)
                        epilogue(slot)
                        fx.gpu.barrier()

                # ======== Prologue: all loads of block 0, its compute stage ========
                load_g2r(0, 0, LOAD_ORDER)  # VMEM of block 0
                compute_block(0, 1, prev=False)
                if const_expr(not LATE_EPILOGUE):
                    epilogue(0)
                    fx.gpu.barrier()
                # ======== Main loop: blocks 1 .. nBN - 2, two per iteration ========
                for n, state in range(1, nBN - 1, 2, init=[]):
                    block(n, 1, n + 1)
                    block(n + 1, 0, n + 2)
                # ======== Last block, then its store (late epilogue: its epilogue first) ========
                block(nBN - 1, 1)
                if const_expr(LATE_EPILOGUE):
                    rocdl.sched_barrier(0)
                    epilogue(1)
                    fx.gpu.barrier()
                store_s2g(nBN - 1, 1)

            if const_expr(BM % 64 == 0):
                # Valid rows lead a sorted block: when row BM/2 is padding, BM/2 rows suffice. Raw
                # readfirstlane: FlyDSL 0.5.3 has no typed wave-uniform broadcast (fx.gpu offers only the
                # shuffle family, whose result is a VGPR); a scalar condition keeps the branch uniform.
                half_id = fx.Int32(
                    rocdl.readfirstlane(T.i32, arg_p_sorted_ids[BM // 2])
                )
                if (half_id & 0xFFFFFF) >= M:
                    body(BM // 2, fxh.FlyObjCache())
                else:
                    body(BM, fxh.FlyObjCache())
            else:
                body(BM, flyobj)

            # Sorted row of each valid route (padding rows store nothing). Stored after the main loop:
            # at the start the store made the whole kernel ~30% slower (Qwen TP2). The atomic Down needs none.
            if const_expr(not ATOMIC):
                row = fx.Int32(tid) % BM
                sid = arg_p_sorted_ids[row].bitcast(fx.Uint32)
                token = fx.Int32(sid & fx.Uint32(0xFFFFFF))
                route = (token * LOC_TOPK + fx.Int32(sid >> 24)) * 4
                past = fx.Int32(0x7FFF0000)
                first = fx.Int32(tid) < BM
                if const_expr(NSPLIT > 1):
                    first = (_part(part) == 0).select(fx.Int32(tid), fx.Int32(BM)) < BM
                _store(
                    _buffer_rsrc(p_loc, fx.Int64(M) * (LOC_TOPK * 4)),
                    fx.Int32(e_idx) * BM + row,
                    first.select((token < M).select(route, past), past),
                )

    @flyc.jit
    def launch(
        p_input: fx.Pointer,
        p_weight: fx.Pointer,
        p_w_delta: fx.Pointer,
        p_output: fx.Pointer,
        p_sorted_ids: fx.Pointer,
        p_sorted_weights: fx.Pointer,
        p_sorted_expert_ids: fx.Pointer,
        p_num_valid_ids: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_a_scale: fx.Pointer,
        p_loc: fx.Pointer,
        M: fx.Int32,
        task_num: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        if const_expr(E is not None) and M * TOPK <= E:
            task_num = M * TOPK
        # FlyDSL 0.5.3 has no typed per-kernel target-feature option: the raw #llvm.target_features attribute
        # (plus the launcher's compile hint below) turns packed FP32 VALU ops off for this kernel only.
        features = ir.Attribute.parse('#llvm.target_features<["-packed-fp32-ops"]>')
        if const_expr(XCD_CHUNK > 0):
            per = a8w4.XCDS * XCD_CHUNK
            grid = ((task_num + (per - 1)) // per * (a8w4.XCDS * CHUNK), 1, 1)
        else:
            grid = (NSPLIT, task_num, 1)
        a8w4_down_prefill(
            p_input,
            p_weight,
            p_w_delta,
            p_output,
            p_sorted_ids,
            p_sorted_weights,
            p_sorted_expert_ids,
            p_num_valid_ids,
            p_w_scale,
            p_a_scale,
            p_loc,
            M,
            value_attrs={"llvm.target_features": features},
        ).launch(grid=grid, block=(256, 1, 1), stream=stream)

    launch.compile_hints["target_features"] = "-packed-fp32-ops"
    return launch
