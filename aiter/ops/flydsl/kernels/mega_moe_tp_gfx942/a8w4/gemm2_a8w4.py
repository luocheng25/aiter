# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Prefill Down kernel a8w4_down_prefill_bm64_tp[_rs] (the compute role of Down_tp): FP8 activations x MXFP4 weights.
Design: ../kernels.md, 3.4 D (prefill Down) and 3.5 D (Down_tp)."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels.moe_gemm_2stage.gfx9_fp8 import common as fxh

from . import common_a8w4 as a8w4
from .quant_a8w4 import _buffer_rsrc, _store

A_TWO_PASS_MIN_K = 512


def compile_a8w4_gemm2(
    *,
    N,
    K,
    TOPK,
    BLOCK_TILE_SIZE_M=64,
    E,
    NSPLIT=1,
    TWO_PASS=True,
    XCD_CHUNK=0,
    TP,
    CHUNKED=False,
):
    """Prefill Down launcher of down_tp.compile_down_tp (TP: its DownTP). N = H (% 256), K = I (% 64, zero-padded
    weights), BLOCK_TILE_SIZE_M % 64 == 0 with BLOCK_TILE_SIZE_M * K <= 64 KiB. Launch arguments: x FP8 [M, TOPK, K],
    w / w_delta (common_a8w4 layout), routes BF16 [task_num * BM, N] by sorted row, sorted_ids, sorted_weights,
    sorted_expert_ids, num_valid_ids, w_scale f32 [E, N], x_scale f32 [M, TOPK], loc int32 [M, TP.TOPK] (the sorted row
    of each valid route; other entries kept), out, ctr, tab, epoch, err, M, rank, tpq, limit, task_num, stream.
    CHUNKED: num_valid_ids is a chunk descriptor row, task_num its chunk_bound."""
    BM = BLOCK_TILE_SIZE_M
    LOC_TOPK = TP.TOPK
    assert LOC_TOPK >= TOPK
    assert (N // 64) % (
        2 * NSPLIT
    ) == 0, f"Down N={N} must split into {NSPLIT} parts of an even number of 64 rows"
    assert K % 64 == 0, f"Down K={K} must be a multiple of 64"
    assert N % 256 == 0, f"Down N={N} must be a multiple of 256"
    assert 64 <= BM <= 256 and BM % 64 == 0
    assert BM * K <= 64 * 1024, f"Down A tile needs {BM * K} B of LDS"
    assert (
        BM * K % (256 * 16) == 0
    ), f"Down A gather needs BLOCK_TILE_SIZE_M * K={BM * K} % 4096 == 0"
    KB = K // 64
    # Two passes (K > A_TWO_PASS_MIN_K, BM * K > 32 KiB): a pass's fragments are read before the next overwrites LDS.
    one_pass = not TWO_PASS or K <= A_TWO_PASS_MIN_K or BM * K <= 32 * 1024
    A_BLOCKS = [KB] if one_pass else [-(-KB // 2), KB // 2]
    A_COLS = [64 * b for b in A_BLOCKS]
    A_K0 = [64 * sum(A_BLOCKS[:p]) for p in range(len(A_BLOCKS))]
    A_PART = [p for p, b in enumerate(A_BLOCKS) for _ in range(b)]
    assert all(
        BM * c % (256 * 16) == 0 for c in A_COLS
    ), f"Down A gather passes {A_COLS} need BM * cols % 4096 == 0"
    KQ = a8w4.delta_dwords(K)
    W_BYTES = a8w4.weight_bytes(N, K)
    D_BYTES = a8w4.delta_bytes(N, K)
    fp8 = fx.Float8E4M3FNUZ
    flyobj = fxh.FlyObjCache()
    EARLY = TP.PRO
    PG = TP.PG
    assert not (EARLY and PG), TP
    XS = TP.XS
    # vmcnt counts loads and stores in issue order: LAS issues block n-1's route stores after block n+1's loads.
    LAS = TP.LAS
    STORE_AUX = TP.ROUTE_AUX
    # Block n+1's loads in issue order (each delta dword before the weights it decodes, channel factors last), spread
    # over block n's steps.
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
    # K >= 512: block n-1's epilogue tiles ride in block n's steps (EPI_AT), its BF16 tile's LDS write in step WRITE_AT.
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
    # VALU ops of one 64-K decode / one epilogue tile (row scale, RTA, v_perm): the sched_group_barrier shares.
    DECODE_VALU = 20
    EPILOGUE_TILE_VALU = (0 if XS else 4) + 4 + 2

    def _chunk_tokens(p_desc):
        desc = fxh.view_as_torch_tensor(p_desc, (4,), fx.Int32)
        return {
            "t_lo": fx.Int32(desc[1]),
            "t_hi": fx.Int32(desc[2]),
            "chunk": fx.Int32(desc[3]),
        }

    def _pack_bf16_rta(values):
        # Finite f32 -> BF16 round to nearest, ties away from zero (RTA): one add per value.
        words = [
            a8w4._perm(
                values[2 * i + 1].bitcast(fx.Uint32) + fx.Uint32(0x8000),
                values[2 * i].bitcast(fx.Uint32) + fx.Uint32(0x8000),
                0x07060302,
            )
            for i in range_constexpr(values.numel // 2)
        ]
        return Vec.from_elements(words, fx.Uint32).bitcast(fx.BFloat16)

    @flyc.kernel(name=TP.down_name("prefill", BLOCK_TILE_SIZE_M))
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
        p_out: fx.Pointer,
        p_ctr: fx.Pointer,
        p_tab: fx.Pointer,
        p_epoch: fx.Pointer,
        p_err: fx.Pointer,
        rank: fx.Int32,
        tpq: fx.Int32,
        limit: fx.Int32,
        task_pad: fx.Int32,
    ):
        # The cache holds IR of one trace, and a launcher can be traced again.
        flyobj.clear_all()
        tid = fx.gpu.thread_idx.x
        role, idx, part = TP.roles(fx.Int32(fx.gpu.block_idx.x), task_pad)
        if const_expr(XCD_CHUNK > 0):
            step = idx // a8w4.XCDS
            e_idx = (
                (step // XCD_CHUNK) * a8w4.XCDS + idx % a8w4.XCDS
            ) * XCD_CHUNK + step % XCD_CHUNK
        else:
            e_idx = idx
        if const_expr(CHUNKED):
            # The reduce / owner workgroups read position 0 (their idx may pass the chunk's bound).
            pos = (role == 0).select(e_idx, fx.Int32(0))
            active, e_idx = a8w4.chunk_block(p_num_valid_ids, pos)
        else:
            max_valid_id = fxh.view_as_torch_tensor(p_num_valid_ids, (1,), fx.Int32)[0]
            active = e_idx * BM < max_valid_id
        active = (role == 0) & active  # role 0: compute (down_tp.ROLE_COMPUTE)

        if active:
            arg_p_input = fxh.view_as_torch_tensor(p_input, (M, TOPK, K), fp8)
            arg_p_output = fxh.view_as_torch_tensor(
                fxh._as_ptr(p_output, fx.BFloat16) + fx.Int64(e_idx) * (BM * N), (BM, N)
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
            arg_p_output = fx.rocdl.make_buffer_tensor(arg_p_output, max_size=False)

            BLOCK_N = 64
            BLOCK_K = 64
            swz = fx.SwizzleType.get(3, 4, 3)

            @fx.union
            class SharedStorage:
                A: fx.Array[fp8, BM * max(A_COLS)]
                C: fx.Array[fx.BFloat16, 2 * BM * BLOCK_N]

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

            def gather_issue(part, k0):
                cp_ldsA0 = flatten_A(part)
                cp_rows = flatten_A(
                    fxh.make_1d_coord_tensor(part, 0, fx.get_iter(arg_p_sorted_ids))
                )
                cp_cols = flatten_A(
                    fxh.make_1d_coord_tensor(part, 1, fx.make_int_tuple(k0))
                )
                staged = []
                for dst, row, col in fxh.all_copy_atoms(
                    cp_ldsA0, cp_rows, cp_cols, atom_bits=128, num_threads=256
                ):
                    sorted_id = row[0].bitcast(fx.Uint32)
                    atom_A = fxh.atom_tensor(
                        arg_p_input,
                        (sorted_id & 0xFFFFFF, sorted_id >> 24, col[0]),
                        128,
                    )
                    regs = fx.make_fragment_like(dst)
                    fx.copy(cp_atom, atom_A, regs)
                    staged.append((dst, regs))
                return staged

            def gather_store(staged):
                lds_atom = flyobj.get_universal_copy_atom(fp8, 128)
                for dst, regs in staged:
                    fx.copy(lds_atom, regs, dst)
                fx.gpu.barrier()

            if const_expr(PG):
                half_sid = arg_p_sorted_ids[BM // 2]
                staged_A = [gather_issue(ldsA0, 0)] + [
                    gather_issue(lds_A(A_COLS[p]), A_K0[p])
                    for p in range(1, len(A_COLS))
                ]
                gather_store(staged_A[0])
            elif const_expr(not EARLY):
                gather_A(ldsA0, 0)

            if const_expr(TP.CW):
                nBN = TP._width_of(part) * (512 // BLOCK_N)
                n0 = TP._col0(part) // BLOCK_N
            else:
                nBN = N // BLOCK_N // NSPLIT
                n0 = part * nBN if NSPLIT > 1 else 0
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

            def weight_state(ops, mm):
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

                return w_regs, d_regs, frag_pc_scales, load_g2r

            if const_expr(EARLY):
                mm_early = flyobj.create_thr_mma(fp8, (4, 1, 1))
                early_w = weight_state(flyobj, mm_early)
                early_w[3](0, 0, LOAD_ORDER)
                early_w[3](1, 1, LOAD_ORDER)
                loc_sid = arg_p_sorted_ids[fx.Int32(tid) % BM]
                gather_A(ldsA0, 0)

            def body(bm, ops):
                ldsA = fx.flat_divide(ldsA0, (bm, BLOCK_K))
                layoutC = fx.make_composed_layout(
                    fx.static(swz), fx.make_ordered_layout((bm, BLOCK_N, 2), (1, 0, 2))
                )
                layoutCt = fx.make_composed_layout(
                    fx.static(swz), fx.make_ordered_layout((BLOCK_N, bm, 2), (0, 1, 2))
                )
                ldsC = lds.C.peek().view(layoutC)
                ldsCt = lds.C.peek().view(layoutCt)
                mm = mm_early if EARLY else ops.create_thr_mma(fp8, (4, 1, 1))

                c_fake_tensor = fx.make_view(
                    fx.get_iter(arg_p_input),
                    fx.make_ordered_layout((BLOCK_N, bm), (0, 1)),
                )
                fragC = [
                    mm.make_fragment_C(c_fake_tensor),
                    mm.make_fragment_C(c_fake_tensor),
                ]
                fragC_bf16 = fx.make_fragment_like(fragC[0], fx.BFloat16)

                def load_act():
                    frag_act = [
                        ops.load_tiled_mma_fragB(
                            mm, ldsA, [None, None, 0, None], copy_atom_bits=128
                        )
                    ]
                    for p in range_constexpr(1, len(A_COLS)):
                        fx.gpu.barrier()  # Every wave has read the previous part before it is overwritten.
                        part = lds_A(A_COLS[p])
                        if const_expr(PG):
                            gather_store(staged_A[p])
                        else:
                            gather_A(part, A_K0[p])
                        frag_act.append(
                            ops.load_tiled_mma_fragB(
                                mm,
                                fx.flat_divide(part, (bm, BLOCK_K)),
                                [None, None, 0, None],
                                copy_atom_bits=128,
                            )
                        )
                    fx.gpu.barrier()  # Finish reading ldsA before ldsC reuses its storage.
                    return frag_act

                def load_row_scales():
                    lane = fx.Int32(tid) % 64
                    row_scale = []
                    for t in range_constexpr(bm // 16):
                        row = lane % 16 + t * 16
                        sorted_id = arg_p_sorted_ids[row].bitcast(fx.Uint32)
                        a_sc = arg_a_scale_flat[
                            fx.Int32(sorted_id & 0xFFFFFF) * TOPK
                            + fx.Int32(sorted_id >> 24)
                        ]
                        row_scale.append(a_sc * arg_p_sorted_weights[row])
                    return row_scale

                row_scale = None
                if const_expr(PG):
                    pg_w = weight_state(ops, mm)
                    if const_expr(not XS):
                        row_scale = load_row_scales()
                    pg_w[3](0, 0, LOAD_ORDER)
                    frag_act = load_act()
                elif const_expr(EARLY):
                    if const_expr(not XS):
                        row_scale = load_row_scales()
                    frag_act = load_act()
                else:
                    frag_act = load_act()
                    if const_expr(not XS):
                        row_scale = load_row_scales()

                w_fake = fx.make_view(
                    fx.get_iter(arg_p_input),
                    fx.make_layout((BLOCK_N, BLOCK_K, KB), (K, 1, BLOCK_K)),
                )
                frag_w = mm.make_fragment_A(w_fake)
                w_regs, d_regs, frag_pc_scales, load_g2r = (
                    early_w if EARLY else (pg_w if PG else weight_state(ops, mm))
                )

                def decode(slot, kb):
                    lut = a8w4.fp8_lut(
                        d_regs[slot][kb // 4].load()[0],
                        fx.Uint32((kb % 4) * 0x01010101),
                    )
                    raw = w_regs[slot][kb].load()
                    for c in range_constexpr(2):
                        frag_w[None, 0, c, kb].store(a8w4.fp4x8_to_fp8(raw[c], lut))

                tcopyLDS, cp_ldsc = ops.get_tiled_copy_coalesced_mn(
                    ldsC[None, None, 0], copy_atom_bits=128, num_threads=256
                )
                thrv_ldsC = tcopyLDS.partition_S(ldsC)
                copy_atom_ = ops.get_universal_copy_atom(fragC_bf16.dtype, 64)
                tcopy = ops.get_tiled_mma_copy(copy_atom_, mm, "C")
                fragC_bf16r = ops.get_retile(tcopy, fragC_bf16)
                thrv_ldsCt = ops.get_partition_D(tcopy, ldsCt)

                def epilogue_tile(acc, t):
                    vals = acc[None, 0, t].load()
                    pack = _pack_bf16_rta
                    if const_expr(XS):
                        fragC_bf16[None, 0, t].store(pack(vals))
                    else:
                        fragC_bf16[None, 0, t].store(
                            pack(
                                Vec.from_elements(
                                    [
                                        vals[v] * row_scale[t]
                                        for v in range_constexpr(4)
                                    ],
                                    fx.Float32,
                                )
                            )
                        )

                def write_r2s(buf):
                    fx.copy(copy_atom_, fragC_bf16r, thrv_ldsCt[None, None, None, buf])

                out_tiles = fx.flat_divide(arg_p_output, (bm, BLOCK_N))
                cp_atom_out_128b = fx.make_copy_atom(
                    fx.rocdl.BufferCopy(128, STORE_AUX), fx.BFloat16
                )
                thrv_out = tcopyLDS.partition_D(out_tiles)
                fragOut = fx.make_fragment_like(thrv_ldsC[None, None, None, 0])

                def store_s2g(n, buf):
                    fx.copy(cp_ldsc, thrv_ldsC[None, None, None, buf], fragOut)
                    fx.copy(
                        cp_atom_out_128b, fragOut, thrv_out[None, None, None, 0, n0 + n]
                    )

                num_mfma = bm // 8
                epi_at = EPI_AT[bm]

                num_c = bm // 32

                def interleave(num_valu, num_vmem, write=False):
                    for j in range_constexpr(num_mfma):
                        rocdl.sched_group_barrier(0x008, 1, 0)  # MFMA
                        if const_expr(j < num_vmem):
                            rocdl.sched_group_barrier(0x020, 1, 0)  # VMEM read
                        if const_expr(write and 1 <= j <= num_c):
                            rocdl.sched_group_barrier(0x200, 1, 0)  # DS write
                        share = (
                            num_valu * (j + 1) // num_mfma - num_valu * j // num_mfma
                        )
                        if const_expr(share > 0):
                            rocdl.sched_group_barrier(0x002, share, 0)  # VALU

                def compute_block(slot, load_n=None, prev=LATE_EPILOGUE):
                    acc = fragC[slot]
                    rocdl.sched_barrier(0)
                    rocdl.s_setprio(3)
                    # Stays in the stage head: in the previous block's last step it would wait for younger loads.
                    decode(slot, 0)
                    acc.fill(0)
                    for k in range_constexpr(KB):
                        # Per-step sched_barrier: else LLVM hoists decodes / MFMAs and sinks the loads to the stage end.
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
                            load_g2r(load_n, 1 - slot, LOAD_AT[k])
                            num_vmem = len(LOAD_AT[k])
                        act = frag_act[A_PART[k]][
                            None, None, None, k - A_K0[A_PART[k]] // BLOCK_K
                        ]
                        fx.gemm(mm, acc, frag_w[None, None, None, k], act, acc)
                        write = prev and k == WRITE_AT[bm]
                        if const_expr(write):
                            write_r2s(1 - slot)
                        interleave(num_valu, num_vmem, write)
                    rocdl.sched_barrier(0)
                    for fc, fpc in fxh.all_elements(acc, frag_pc_scales[slot]):
                        fc.store(fc.load() * fpc.load())
                    rocdl.s_setprio(0)
                    rocdl.sched_barrier(0)

                def epilogue(slot):
                    for t in range_constexpr(bm // 16):
                        epilogue_tile(fragC[slot], t)
                    write_r2s(slot)

                # C[slot] is written before an s_barrier and read by store_s2g after it; rewritten two blocks later.
                def block(n, slot, load_n=None):
                    if const_expr(LATE_EPILOGUE):
                        compute_block(slot, load_n)
                        fx.gpu.barrier()
                        store_s2g(n - 1, 1 - slot)
                    elif const_expr(LAS):
                        compute_block(slot, load_n)
                        store_s2g(n - 1, 1 - slot)
                        epilogue(slot)
                        fx.gpu.barrier()
                    else:
                        store_s2g(n - 1, 1 - slot)
                        compute_block(slot, load_n)
                        epilogue(slot)
                        fx.gpu.barrier()

                if const_expr(not (EARLY or PG)):
                    load_g2r(0, 0, LOAD_ORDER)
                compute_block(0, None if EARLY else 1, prev=False)
                if const_expr(not LATE_EPILOGUE):
                    epilogue(0)
                    fx.gpu.barrier()
                for n, state in range(1, nBN - 1, 2, init=[]):
                    block(n, 1, n + 1)
                    block(n + 1, 0, n + 2)
                block(nBN - 1, 1)
                if const_expr(LATE_EPILOGUE):
                    rocdl.sched_barrier(0)
                    epilogue(1)
                    fx.gpu.barrier()
                store_s2g(nBN - 1, 1)

            # Valid rows lead a sorted block: when row BM/2 is padding, BM/2 rows suffice.
            half_id = fx.Int32(
                rocdl.readfirstlane(
                    T.i32, half_sid if PG else arg_p_sorted_ids[BM // 2]
                )
            )
            if (half_id & 0xFFFFFF) >= M:
                body(BM // 2, fxh.FlyObjCache())
            else:
                body(BM, fxh.FlyObjCache())

            # Sorted row of each valid route (padding rows store nothing), after the main loop: earlier, its store would
            # delay every later wait for loads (vmcnt order).
            row = fx.Int32(tid) % BM
            sid = (loc_sid if EARLY else arg_p_sorted_ids[row]).bitcast(fx.Uint32)
            token = fx.Int32(sid & fx.Uint32(0xFFFFFF))
            route = (token * LOC_TOPK + fx.Int32(sid >> 24)) * 4
            past = fx.Int32(0x7FFF0000)
            first = fx.Int32(tid) < BM
            if const_expr(NSPLIT > 1):
                first = (part == 0).select(fx.Int32(tid), fx.Int32(BM)) < BM
            _store(
                _buffer_rsrc(p_loc, fx.Int64(M) * (LOC_TOPK * 4)),
                fx.Int32(e_idx) * BM + row,
                first.select((token < M).select(route, past), past),
                TP.ROUTE_AUX,
            )

        TP.finish(
            role,
            idx,
            part,
            TP.args(
                p_loc=p_loc,
                p_routes=p_output,
                p_out=p_out,
                p_ctr=p_ctr,
                p_tab=p_tab,
                p_epoch=p_epoch,
                p_err=p_err,
                M=M,
                rank=rank,
                tpq=tpq,
                limit=limit,
                task_pad=task_pad,
                **(_chunk_tokens(p_num_valid_ids) if CHUNKED else {}),
                **(
                    {
                        "p_a_scale": p_a_scale,
                        "p_weights": p_sorted_weights,
                        "topk": TOPK,
                    }
                    if XS
                    else {}
                ),
            ),
        )

    @flyc.jit
    def launch_tp(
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
        p_out: fx.Pointer,
        p_ctr: fx.Pointer,
        p_tab: fx.Pointer,
        p_epoch: fx.Pointer,
        p_err: fx.Pointer,
        M: fx.Int32,
        rank: fx.Int32,
        tpq: fx.Int32,
        limit: fx.Int32,
        task_num: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        # Packed FP32 VALU off (v_pk_* never issues beside an MFMA): this attribute plus the launcher's compile hint.
        features = ir.Attribute.parse('#llvm.target_features<["-packed-fp32-ops"]>')
        # Compute workgroups per stage: whole XCD chunks (the stage bases stay multiples of the XCD count).
        per = a8w4.XCDS * max(XCD_CHUNK, 1)
        task_pad = (task_num + (per - 1)) // per * per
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
            p_out,
            p_ctr,
            p_tab,
            p_epoch,
            p_err,
            rank,
            tpq,
            limit,
            task_pad,
            value_attrs={"llvm.target_features": features},
        ).launch(grid=(TP.grid(task_pad), 1, 1), block=(256, 1, 1), stream=stream)

    launch_tp.compile_hints["target_features"] = "-packed-fp32-ops"
    if TP.WPE:
        launch_tp.compile_hints["waves_per_eu"] = TP.WPE
    return launch_tp
