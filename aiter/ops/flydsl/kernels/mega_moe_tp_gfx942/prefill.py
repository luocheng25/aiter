# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Prefill-tier kernels (kernels.md 3.2 C-D, 3.4 D, 3.5 D): Gate/Up a8w4_gateup_prefill (4-wave tile, persistent
8-wave ping-pong), Down a8w4_down_prefill_bm64_tp[_rs] (the compute role of Down_tp)."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw

from ..moe_gemm_2stage.gfx9_fp8 import common as fxh
from ..moe_gemm_2stage.gfx9_fp8.common import make_gemm_helpers
from .common import (
    D_BLOCK_BYTES,
    W_BLOCK_BYTES,
    XCDS,
    _buffer_rsrc,
    _perm,
    _vstore,
    delta_bytes,
    delta_dwords,
    expert_bytes,
    fp4x8_to_fp8,
    fp8_lut,
    lane_offsets,
    load_dword,
    load_dwordx2,
    store_vector,
    swiglu_clamp,
    swiglu_kernel_name,
    weight_bytes,
)

PT_AHEAD = 2  # K tiles a load is issued ahead (about 32 loads in flight per CU)
PT_CHUNK = 4  # sorted blocks per XCD chunk (a power of 2)


def _stage_end():
    rocdl.sched_barrier(0)
    rocdl.s_barrier()
    rocdl.sched_barrier(0)


def _sgpr_pin(value):
    # Empty asm with side effects: no instruction, but what is computed from the value stays after this point.
    return fx.Int32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [fx.Int32(value).ir_value()],
            "",
            "=s,0",
            has_side_effects=True,
        )
    )


def _pin(value):
    # Empty asm: producers stay before this point, readers after (else LLVM sinks MFMA chains / decodes past barriers).
    raw = _raw(value)
    out = llvm.inline_asm(raw.type, [raw], "", "=v,0", has_side_effects=True)
    return Vec(out) if isinstance(value, Vec) else type(value)(out)


def _pt_slots(counts, n_mfma):
    total = sum(counts)
    slot, done, j = [], 0, 0
    for cnt in counts:
        while j < n_mfma - 1 and done + cnt > (total * (j + 1)) // n_mfma + 2:
            j += 1
        slot.append(j)
        done += cnt
    return slot


def _priority(value):
    rocdl.sched_barrier(0)
    rocdl.s_setprio(value)
    rocdl.sched_barrier(0)


def _bf16_rne_bits(value):
    # torch's .to(bfloat16) bits: RNE by the rounding bias, NaN as 0x7FC0 (gfx942 has no f32 -> BF16 instruction).
    bits = value.bitcast(fx.Uint32)
    rounded = bits + ((bits >> 16) & fx.Uint32(1)) + fx.Uint32(0x7FFF)
    return fx.isnan(value).select(fx.Uint32(0x7FC00000), rounded)


def _bf16_pair(hi_bits, lo_bits):
    return _perm(hi_bits, lo_bits, 0x07060302)


def _pt_w_loads(tile):
    return 2 + int(tile % 2 == 0)


def _pt_vmcnt(num_tiles, a_loads, mid_events, post_events, ahead):
    # Must match the VMEM instructions each memory stage issues (one event each): stage k waits for A(k+1), W(k+1).
    events, last = 0, {}

    def issue(tile):
        nonlocal events
        events += a_loads + _pt_w_loads(tile % num_tiles)
        last[tile] = events - 1

    for tile in range(ahead - 1):
        issue(tile)
    events += 2
    issue(ahead - 1)
    waits = []
    for g in range(3 * num_tiles):
        k = g % num_tiles
        waits.append(events - 1 - last[g + 1])
        events += mid_events.get(k, 0)
        issue(g + ahead)
        events += post_events.get(k, 0)
    per = waits[num_tiles : 2 * num_tiles]
    assert per == waits[:num_tiles] == waits[2 * num_tiles :], "items must wait alike"
    return per


def compile_a8w4_gemm1(
    *,
    N,
    K,
    TOPK,
    E,
    SWIGLU_LIMIT=0.0,
    XCD_CHUNK=0,
    PERSIST=0,
):
    """Prefill Gate/Up launcher (BM 64 x BN 128, TILE_K 128): out BF16 [M, TOPK, I] = SiLU(gate) * up per route
    (torch's RNE bits; SWIGLU_LIMIT > 0 clamps gate, up). N = 2I (gate rows first, I % 64 == 0), K = H (% 256),
    64-row sorted blocks. Launch arguments: x FP8 [M, K], w / w_delta (A8W4 layout), out (M * TOPK * I * 2 <
    2**31), sorted_ids, sorted_weights (unused), sorted_expert_ids, num_valid_ids, w_scale f32 [E, N], x_scale f32
    [M], M, task_num, stream. XCD_CHUNK > 0: chunks of sorted blocks dealt to the XCDs; PERSIST: the persistent
    ping-pong (K % 512 == 0, K >= 2560)."""
    BM, BN, TILE_K = 64, 128, 128
    assert (N // 2) % (BN // 2) == 0, f"I={N // 2} must be a multiple of {BN // 2}"
    assert K % (2 * TILE_K) == 0, f"K={K} needs an even number of {TILE_K}-wide tiles"
    a_lds_size = BM * TILE_K
    if PERSIST:
        assert (
            K % (4 * TILE_K) == 0 and K >= 20 * TILE_K
        ), "PERSIST needs K % 512 == 0, K >= 2560"
        XCD_CHUNK = 0  # its own XCD chunks (PT_CHUNK)

    KB = K // 64
    KQ = delta_dwords(K)
    KB_PER_TILE = TILE_K // 64
    A_AHEAD = 2 if K <= 2560 else 1  # two A slots up to K 2560 (larger K spills)
    WAVES_PER_EU = 4  # pinned occupancy: 128 VGPRs
    W_BYTES = weight_bytes(N, K)
    D_BYTES = delta_bytes(N, K)
    fp8 = fx.Float8E4M3FNUZ
    NUM_N_BLOCKS = (N + BN - 1) // BN
    CHUNK = XCD_CHUNK * NUM_N_BLOCKS  # workgroups of one XCD chunk

    @fx.struct
    class GemmBuffers:
        a_ping: fx.Array[fp8, a_lds_size, 16]
        a_pong: fx.Array[fp8, a_lds_size, 16]

    @fx.union
    class SharedStorage:
        sorted_lds: fx.Array[fx.Int32, 256, 16]
        gemm: GemmBuffers

    TensorWithIndex, _read_sorted_index, _ = make_gemm_helpers(K, fp8, BM, TOPK)

    def _chan_base(lane):
        return ((lane // 16) % 2) * 8 + (lane // 32) * 4

    def _store_silu_bf16(
        gate_frag, up_frag, tid, blk_n, contiguous_n, asc_idx, M, p_output
    ):
        log2_exp1 = -1.4426950408889634
        I = N // 2
        lane = tid % 64
        wave = tid // 64
        oob = M * (TOPK * I * 2)  # out: BF16 [M, TOPK, I]
        out = fx.rocdl.make_buffer_tensor(
            fx.make_view(
                fx.recast_iter(fx.BFloat16, fxh._as_ptr(p_output)), fx.make_layout(1, 1)
            ),
            max_size=False,
            num_records_bytes=fx.Int64(oob),
        )
        channel = blk_n * contiguous_n + wave * 16 + _chan_base(lane)
        m_reps = fx.size(fx.get_shape(gate_frag)[1]).to_py_value()
        n_reps = fx.size(fx.get_shape(gate_frag)[2]).to_py_value()
        for n in range_constexpr(n_reps):
            sorted_id = asc_idx[0, n]
            token = sorted_id & 0xFFFFFF
            slot = (sorted_id >> 24) & 0xFF
            row_bytes = (token * TOPK + slot) * (I * 2)
            for m in range_constexpr(m_reps):
                gate = gate_frag[None, m, n].load()
                up = up_frag[None, m, n].load()
                acc = []
                for j in range_constexpr(gate.numel):
                    tmp = rocdl.exp2(T.f32, _raw(gate[j] * log2_exp1))
                    acc.append((gate[j] * rocdl.rcp(T.f32, 1.0 + tmp)) * up[j])
                offset = row_bytes + (channel + m * 64) * 2
                # Padding rows carry token id >= M: redirect them past the buffer end.
                offset = (token < M).select(offset, oob)
                bits = [_bf16_rne_bits(v) for v in acc]
                vec = Vec.from_elements(
                    [
                        _bf16_pair(bits[2 * i + 1], bits[2 * i])
                        for i in range_constexpr(len(acc) // 2)
                    ],
                    fx.Uint32,
                )
                store_vector(out, vec, offset, fx.Int32(0))

    def _unpair(c_even, c_odd, tid):
        # Row 4G + v of MFMA p = channel 8 (G % 2) + 2v + p of the gate (G < 2) or up block; l, l ^ 32 swap halves.
        lane = tid % 64
        is_up = lane >= 32
        partner = (lane ^ 32) * 4
        m_reps = fx.size(fx.get_shape(c_even)[1]).to_py_value()
        n_reps = fx.size(fx.get_shape(c_even)[2]).to_py_value()
        for m in range_constexpr(m_reps):
            for n in range_constexpr(n_reps):
                ev = c_even[None, m, n].load()
                od = c_odd[None, m, n].load()
                vals = [ev[0], od[0], ev[1], od[1], ev[2], od[2], ev[3], od[3]]
                gate, up = [], []
                for k in range_constexpr(4):
                    keep = is_up.select(vals[4 + k], vals[k])
                    send = is_up.select(vals[k], vals[4 + k])
                    got = rocdl.ds_bpermute(
                        T.i32, _raw(partner), _raw(send.bitcast(fx.Int32))
                    )
                    got = fx.Int32(got).bitcast(fx.Float32)
                    gate.append(is_up.select(got, keep))
                    up.append(is_up.select(keep, got))
                c_even[None, m, n].store(Vec.from_elements(gate, fx.Float32))
                c_odd[None, m, n].store(Vec.from_elements(up, fx.Float32))

    def _make_1x4_tiled_mma():
        mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, fp8))
        k_perm = fx.make_layout((8, 4, 2), (1, 16, 8))
        tiled_mma = fx.make_tiled_mma(
            mma_atom,
            fx.make_layout((4, 1, 1), (1, 0, 0)),
            fx.make_tile(None, None, k_perm),
        )
        return mma_atom, tiled_mma

    @flyc.jit
    def gemm_1x4(TILE_M, TILE_N, blk_n: int, arg_p_input: fx.Tensor, w_buf, d_buf, lds):
        tid = gpu.thread_idx.x
        contiguous_n = TILE_N // 2

        a_tensor = fx.rocdl.make_buffer_tensor(arg_p_input, max_size=False)
        mma_atom, tiled_mma = _make_1x4_tiled_mma()

        buf_cp_atom_r = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fp8)
        _val_per_thr = 16
        _thrs_k = TILE_K // _val_per_thr
        _thrs_m = 256 // _thrs_k
        TILE_M_LD = -(-TILE_M // _thrs_m) * _thrs_m
        a_size_buf = fx.rocdl.make_buffer_tensor(
            fx.make_view(
                fx.get_iter(arg_p_input), fx.make_layout((TILE_M_LD, K), (K, 1))
            ),
            max_size=False,
        )
        a_tile = fx.flat_divide(a_size_buf, fx.make_tile(TILE_M_LD, TILE_K))[
            None, None, 0, None
        ]
        g2r_tv_layout = fx.make_layout(
            ((_thrs_k, _thrs_m), (1, _val_per_thr)),
            ((_thrs_m * _val_per_thr, 1), (1, _thrs_m)),
        )
        a_mem_cp_g2r = fx.make_tiled_copy(
            buf_cp_atom_r, g2r_tv_layout, fx.make_tile(_thrs_m, TILE_K)
        )
        _m_per_wave = _thrs_m // 4
        tiled_copy_sortid_a = fx.make_tiled_copy(
            fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32),
            fx.make_layout(((_thrs_k, _m_per_wave, 4), 1), ((0, 1, _m_per_wave), 0)),
            fx.make_tile(_thrs_m),
        )
        a_index_frag = _read_sorted_index(
            tiled_copy_sortid_a, tid, lds.sorted_lds, index_size=TILE_M_LD
        )
        a_idx = TensorWithIndex(
            a_tensor, TILE_M_LD, TILE_K, a_index_frag, a_mem_cp_g2r, tid
        )
        a_mem_thr = a_mem_cp_g2r.get_slice(tid).partition_S(a_tile)
        a_cp_frag = [
            fx.make_fragment_like(a_mem_thr[None, None, None, 0])
            for _ in range(A_AHEAD)
        ]

        # All indices must be captured before a_ping reuses sorted_lds.
        gpu.barrier()

        swz = fx.SwizzleType.get(3, 4, 3)

        def _tile_view(buf, rows):
            return fx.make_view(
                buf.ptr,
                fx.make_composed_layout(
                    fx.static(swz), fx.make_ordered_layout((rows, TILE_K), order=(1, 0))
                ),
            )

        a_ping = _tile_view(lds.gemm.a_ping, TILE_M_LD)
        a_pong = _tile_view(lds.gemm.a_pong, TILE_M_LD)
        uni_cp_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fp8)
        a_r2s = fx.make_tiled_copy(
            uni_cp_atom, g2r_tv_layout, fx.make_tile(_thrs_m, TILE_K)
        )
        a_lds_w = [
            a_r2s.get_slice(tid).partition_D(a_ping),
            a_r2s.get_slice(tid).partition_D(a_pong),
        ]
        a_cp_frag_retile = [a_r2s.get_slice(tid).retile(frag) for frag in a_cp_frag]

        # K permuted per 128-K step (a LUT per lane and step): MMA K 64h + 16g + 8c + v sits at 32g + 16h + 8c + v.
        k_shape = (8, 2, 4, 2, TILE_K // 128)
        k_stride = (1, 8, 32, 16, 128)

        def _read_view(buf):
            return fx.make_view(
                buf.ptr,
                fx.make_composed_layout(
                    fx.static(swz),
                    fx.make_layout((TILE_M, k_shape), (TILE_K, k_stride)),
                ),
            )

        a_lds_r = [
            fx.make_tiled_copy_B(uni_cp_atom, tiled_mma)
            .get_slice(tid)
            .partition_S(_read_view(lds.gemm.a_ping)),
            fx.make_tiled_copy_B(uni_cp_atom, tiled_mma)
            .get_slice(tid)
            .partition_S(_read_view(lds.gemm.a_pong)),
        ]
        a_frag = tiled_mma.make_fragment_B(_tile_view(lds.gemm.a_ping, TILE_M))
        a_frag_retile = (
            fx.make_tiled_copy_B(uni_cp_atom, tiled_mma).get_slice(tid).retile(a_frag)
        )

        w_fake = fx.make_view(
            fx.get_iter(arg_p_input),
            fx.make_layout((contiguous_n, TILE_K), (TILE_K, 1)),
        )
        w_frag = [tiled_mma.make_fragment_A(w_fake), tiled_mma.make_fragment_A(w_fake)]

        c_fake_buf = fx.rocdl.make_buffer_tensor(
            fx.make_view(
                fx.get_iter(arg_p_input),
                fx.make_layout((contiguous_n, TILE_M), (TILE_M, 1)),
            ),
            max_size=False,
        )
        c_fake = fx.flat_divide(c_fake_buf, fx.make_tile(contiguous_n, TILE_M))[
            None, None, 0, 0
        ]
        c_even = tiled_mma.make_fragment_C(c_fake)
        c_odd = tiled_mma.make_fragment_C(c_fake)
        c_even.fill(0)
        c_odd.fill(0)

        num_tiles = K // TILE_K
        _m_reps = fx.size(fx.get_shape(c_even)[1]).to_py_value()
        _n_reps = fx.size(fx.get_shape(c_even)[2]).to_py_value()
        k_iters = KB_PER_TILE

        lane = tid % 64
        lane_group = lane // 16
        wave = tid // 64
        up_lane = (lane % 16) // 8
        w_voff = fx.Int32(
            (lane_group // 2) * W_BLOCK_BYTES
            + (lane_group % 2) * 256
            + (lane % 8) * 16
            + up_lane * ((N // 32) * KB * W_BLOCK_BYTES)
            + wave * (KB * W_BLOCK_BYTES)
        )
        d_voff = fx.Int32(
            (lane_group % 2) * 64
            + (lane % 8) * 8
            + up_lane * ((N // 32) * KQ * D_BLOCK_BYTES)
            + wave * (KQ * D_BLOCK_BYTES)
        )
        lut_sel = [fx.Uint32((lane_group // 2 + 2 * v) * 0x01010101) for v in range(2)]
        lut_regs = [
            [
                fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Uint32)
                for _ in range(_m_reps)
            ]
            for _ in range(2)
        ]
        w_regs = [
            [
                [
                    fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Uint32)
                    for _ in range(k_iters)
                ]
                for _ in range(_m_reps)
            ]
            for _ in range(2)
        ]
        d_regs = [
            [
                fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Uint32)
                for _ in range(_m_reps)
            ]
            for _ in range(2)
        ]

        def load16(buffer, voff, soff):
            packet = fxh.BufferTensor(
                fx.make_view(fx.get_iter(buffer), fx.make_layout(16, 1))
            )
            return packet.load(voffset_bytes=voff, soffset_bytes=soff).bitcast(
                fx.Uint32
            )

        def row_block16(m):
            return blk_n * (contiguous_n // 16) + m * 4

        def load_weights(slot, k_tile):
            kb0 = k_tile * KB_PER_TILE
            for m in range_constexpr(_m_reps):
                rb = row_block16(m)
                for ki in range_constexpr(k_iters):
                    w_regs[slot][m][ki].store(
                        load16(
                            w_buf,
                            w_voff,
                            fx.Int32(
                                (rb * KB + kb0 + ki - ki % 2) * W_BLOCK_BYTES
                                + (ki % 2) * 128
                            ),
                        )
                    )
                if const_expr(KB_PER_TILE == 2 and slot == 1):
                    d_regs[1][m].store(d_regs[0][m].load())
                else:
                    d_regs[slot][m].store(
                        load_dwordx2(
                            d_buf,
                            d_voff,
                            fx.Int32((rb * KQ + kb0 // 4) * D_BLOCK_BYTES),
                        )
                    )

        def decode_weights(slot, parity, ki):
            step_parity = ((parity * KB_PER_TILE + ki) // 2) % 2
            for m in range_constexpr(_m_reps):
                if const_expr(ki % 2 == 0):
                    deltas = d_regs[slot][m].load()
                    luts = [fp8_lut(deltas[p], lut_sel[step_parity]) for p in range(2)]
                    for p in range_constexpr(2):
                        lut_regs[p][m].store(
                            Vec.from_elements(list(luts[p]), fx.Uint32)
                        )
                else:
                    luts = []
                    for p in range_constexpr(2):
                        held = lut_regs[p][m].load()
                        luts.append((held[0], held[1]))
                raw = w_regs[slot][m][ki].load()
                for p in range_constexpr(2):
                    for c in range_constexpr(2):
                        w_frag[p][None, m, (c, ki)].store(
                            fp4x8_to_fp8(raw[2 * p + c], luts[p])
                        )

        mfma_per_ki = 4 * _m_reps * _n_reps
        dsrd_per_ki = TILE_M // 16

        def valu_for(ki):
            return 2 * _m_reps * (20 if (ki + 1) % 2 == 0 else 16)

        a_vmem_cnt = TILE_M_LD * TILE_K // (256 * 16)
        w_vmem_cnt = [
            _m_reps * (k_iters + 1),
            _m_reps * (k_iters + int(KB_PER_TILE != 2)),
        ]

        def hot_loop_scheduler(issue_a, has_next, n_w):
            valu = 0x002
            n_a = a_vmem_cnt * int(issue_a)
            n_dswr = a_vmem_cnt * int(has_next)
            rocdl.sched_dsrd(dsrd_per_ki)
            for ki in range_constexpr(k_iters):
                last = ki + 1 == k_iters
                valu_per_ki = valu_for(ki)
                for j in range_constexpr(mfma_per_ki):
                    rocdl.sched_mfma(1)
                    if const_expr((ki == 0 and j < n_a) or (last and j < n_w)):
                        rocdl.sched_vmem(1)
                    if const_expr(not last or has_next):
                        cnt = (valu_per_ki * (j + 1)) // mfma_per_ki - (
                            valu_per_ki * j
                        ) // mfma_per_ki
                        if const_expr(cnt > 0):
                            rocdl.sched_group_barrier(valu, cnt, 0)
                    if const_expr(not last and j % 2 == 1 and j // 2 < dsrd_per_ki):
                        rocdl.sched_dsrd(1)
                    if const_expr(last and j >= mfma_per_ki - n_dswr):
                        rocdl.sched_dswr(1)

        def pipeline_stage(read_i, k_cur, k_next, has_next, ahead=None):
            # W(k + 2) reuses this tile's weight slot: issued once its last block is decoded.
            write_i = read_i ^ 1
            issue_a = (ahead is not None) if A_AHEAD == 2 else has_next
            if const_expr(issue_a):
                if const_expr(A_AHEAD == 2):
                    a_idx.copy(buf_cp_atom_r, ahead, a_cp_frag[read_i])
                else:
                    a_idx.copy(buf_cp_atom_r, k_next, a_cp_frag[0])
            for ki in range_constexpr(k_iters):
                fx.copy(
                    uni_cp_atom,
                    a_lds_r[read_i][None, None, ki],
                    a_frag_retile[None, None, ki],
                )
                if const_expr(ki > 0):
                    decode_weights(read_i, read_i, ki)
                if const_expr(ki + 1 == k_iters and ahead is not None):
                    load_weights(read_i, ahead)
                for n in range_constexpr(_n_reps):
                    for m in range_constexpr(_m_reps):
                        for k in range_constexpr(2):
                            fx.mma_atom_call(
                                mma_atom,
                                c_even[None, m, n],
                                w_frag[0][None, m, (k, ki)],
                                a_frag[None, n, (k, ki)],
                                c_even[None, m, n],
                            )
                            fx.mma_atom_call(
                                mma_atom,
                                c_odd[None, m, n],
                                w_frag[1][None, m, (k, ki)],
                                a_frag[None, n, (k, ki)],
                                c_odd[None, m, n],
                            )
            if const_expr(has_next):
                decode_weights(write_i, write_i, 0)
                fx.copy(
                    uni_cp_atom, a_cp_frag_retile[write_i % A_AHEAD], a_lds_w[write_i]
                )
            hot_loop_scheduler(
                issue_a, has_next, w_vmem_cnt[read_i] if ahead is not None else 0
            )
            rocdl.sched_barrier(0)
            gpu.barrier()

        a_idx.copy(buf_cp_atom_r, fx.Int32(0), a_cp_frag[0])
        load_weights(0, fx.Int32(0))
        rocdl.s_waitcnt(vmcnt=0)
        load_weights(1, fx.Int32(1))
        fx.copy(uni_cp_atom, a_cp_frag_retile[0], a_lds_w[0])
        if const_expr(A_AHEAD == 2):
            a_idx.copy(buf_cp_atom_r, fx.Int32(1), a_cp_frag[1])
        decode_weights(0, 0, 0)
        gpu.barrier()

        acc_init = [c_even.load(), c_odd.load()]
        results = acc_init
        for iv, state in range(0, num_tiles // 2 - 1, 1, init=acc_init):
            c_even.store(state[0])
            c_odd.store(state[1])
            kb = fx.Int32(iv * 2)
            pipeline_stage(0, kb, kb + 1, True, kb + 2)
            pipeline_stage(1, kb + 1, kb + 2, True, kb + 3)
            results = yield [c_even.load(), c_odd.load()]
        c_even.store(results[0])
        c_odd.store(results[1])
        kb = fx.Int32(num_tiles - 2)
        pipeline_stage(0, kb, kb + 1, True)
        pipeline_stage(1, kb + 1, fx.Int32(0), False)
        return c_even, c_odd

    def _apply_dequant(
        c_gate_frag,
        c_up_frag,
        tid,
        expert_id,
        blk_n,
        contiguous_n,
        asc_idx,
        M,
        p_w_scale,
        p_a_scale,
    ):
        m_reps = fx.size(fx.get_shape(c_gate_frag)[1]).to_py_value()
        n_reps = fx.size(fx.get_shape(c_gate_frag)[2]).to_py_value()
        scale_gate = fx.make_view(
            fxh._as_ptr(p_w_scale) + expert_id * N + blk_n * contiguous_n,
            fx.make_layout(contiguous_n, 1),
        )
        scale_up = fx.make_view(
            fxh._as_ptr(p_w_scale) + expert_id * N + N // 2 + blk_n * contiguous_n,
            fx.make_layout(contiguous_n, 1),
        )
        cp_atom_scale = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        scale_copy = fx.make_tiled_copy(
            cp_atom_scale,
            fx.make_layout(((16, (2, 2), 4), 4), ((0, (8, 4), 16), 1)),
            fx.make_tile(64),
        )
        sg_thr = scale_copy.get_slice(tid).partition_S(scale_gate)
        su_thr = scale_copy.get_slice(tid).partition_S(scale_up)
        gate_scale = fx.make_fragment_like(sg_thr)
        up_scale = fx.make_fragment_like(su_thr)
        fx.copy(cp_atom_scale, sg_thr, gate_scale)
        fx.copy(cp_atom_scale, su_thr, up_scale)

        a_scale_tensor = fx.rocdl.make_buffer_tensor(
            fx.make_view(
                fx.recast_iter(fx.Float32, fxh._as_ptr(p_a_scale)), fx.make_layout(M, 1)
            ),
            max_size=False,
        )
        a_sc_n = [
            a_scale_tensor[asc_idx[0, n] & 0xFFFFFF] for n in range_constexpr(n_reps)
        ]
        for m in range_constexpr(m_reps):
            sg_v = gate_scale[None, m].load()
            su_v = up_scale[None, m].load()
            for n in range_constexpr(n_reps):
                a_sc = a_sc_n[n]
                cg = c_gate_frag[None, m, n].load()
                cu = c_up_frag[None, m, n].load()
                cg_items = []
                cu_items = []
                for v in range_constexpr(4):
                    g, u = swiglu_clamp(
                        cg[v] * sg_v[v] * a_sc, cu[v] * su_v[v] * a_sc, SWIGLU_LIMIT
                    )
                    cg_items.append(g)
                    cu_items.append(u)
                c_gate_frag[None, m, n].store(Vec.from_elements(cg_items, fx.Float32))
                c_up_frag[None, m, n].store(Vec.from_elements(cu_items, fx.Float32))

    # Persistent ping-pong (PERSIST). Stage comments: LR = LDS -> VGPR, DMA = global -> VGPR, r->s = VGPR -> LDS.
    PT_A_SLOTS, PT_W_SLOTS, PT_UNROLL = 2, 4, 4
    PT_HEAD = 16  # leading K tiles carrying the previous item's epilogue and metadata
    PT_CUS = fxh.get_cu_num() if PERSIST else XCDS
    PT_WGS = PT_CUS - PT_CUS % XCDS
    PT_SPX = 2 * PT_WGS // XCDS  # group streams per XCD
    pt_chunk = PT_CHUNK
    NT = NUM_N_BLOCKS
    pt_ahead = PT_AHEAD
    PT_EPI_COMP = {}
    for _n in range(4):
        for _s, _ops in (
            (0, [("send", None)]),
            (1, [("pick", None), ("deq", 0), ("deq", 1)]),
            (2, [("deq", 2), ("deq", 3), ("silu", 0), ("silu", 1)]),
            (3, [("silu", 2), ("silu", 3)]),
        ):
            PT_EPI_COMP.setdefault(3 * _n + _s, []).extend(
                (op, _n, ch) for op, ch in _ops
            )
    PT_EPI_SWAP = {3 * n + 1: n for n in range(4)}
    PT_EPI_STORE = {3 * n + 5: n for n in range(4)}
    # Metadata units by step (tail T0-T3: -4..-1): VMEM after the tile loads (late), LDS before the reads (pre), VALU.
    PT_META_LATE = {2: ["ids_nxt"], 3: ["e2"], 6: ["ids_all"], 9: ["asc_all"]}
    PT_META_PRE = {-4: ["bcast_ids"], -3: ["bcast_asc"]}
    PT_META_COMP = {
        8: [("as_all", 2)],
        12: [("gather", 6)],
        -4: [("rows01", 16)],
        -3: [("rows23", 16)],
    }
    PT_META_LOADS = {"e2": 1, "ids_nxt": 2, "ids_all": 1, "asc_all": 1}

    assert (
        pt_chunk > 0 and pt_chunk & (pt_chunk - 1) == 0
    ), "PT_CHUNK must be a power of 2"

    def _pt_block(lb, xcd):
        return (
            (lb >> (pt_chunk.bit_length() - 1)) * (XCDS * pt_chunk)
            + xcd * pt_chunk
            + (lb & (pt_chunk - 1))
        )

    def _pt_next(lb, n):
        n2 = n + PT_SPX % NT
        wrap = n2 >= NT
        return (
            lb + PT_SPX // NT + wrap.select(fx.Int32(1), fx.Int32(0)),
            wrap.select(n2 - NT, n2),
        )

    @flyc.jit
    def gemm_pt(
        group,
        gtid,
        q,
        xcd,
        n_items,
        arg_p_input: fx.Tensor,
        a_base,
        M,
        task_num,
        p_output,
        p_w_scale,
        p_a_scale,
        p_weight,
        p_w_delta,
        p_sorted_ids,
        p_sorted_expert_ids,
    ):
        TILE_M = BM
        contiguous_n = BN // 2
        I = N // 2
        a_tensor = fx.rocdl.make_buffer_tensor(arg_p_input, max_size=False)
        mma_atom, tiled_mma = _make_1x4_tiled_mma()
        buf_cp_atom_r = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fp8)
        uni_cp_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fp8)
        _val_per_thr = 16
        _thrs_k = TILE_K // _val_per_thr
        _thrs_m = 256 // _thrs_k
        A_PASSES = TILE_M // _thrs_m
        g2r_tv_layout = fx.make_layout(
            ((_thrs_k, _thrs_m), (1, _val_per_thr)),
            ((_thrs_m * _val_per_thr, 1), (1, _thrs_m)),
        )
        a_size_buf = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.get_iter(arg_p_input), fx.make_layout((TILE_M, K), (K, 1))),
            max_size=False,
        )
        a_tile = fx.flat_divide(a_size_buf, fx.make_tile(TILE_M, TILE_K))[
            None, None, 0, None
        ]
        a_mem_cp_g2r = fx.make_tiled_copy(
            buf_cp_atom_r, g2r_tv_layout, fx.make_tile(_thrs_m, TILE_K)
        )
        a_mem_thr = a_mem_cp_g2r.get_slice(gtid).partition_S(a_tile)
        a_stage = [
            fx.make_fragment_like(a_mem_thr[None, None, None, 0])
            for _ in range(PT_A_SLOTS)
        ]
        a_lane_row = gtid // _thrs_k
        a_lane_k = (gtid % _thrs_k) * _val_per_thr
        a_packet = fxh.BufferTensor(
            fx.make_view(fx.get_iter(a_tensor), fx.make_layout(16, 1))
        )
        lane = gtid % 64
        lane_group = lane // 16
        wave = gtid // 64
        ids_buf = fx.rocdl.make_buffer_tensor(
            fx.make_view(
                fx.recast_iter(fx.Int32, fxh._as_ptr(p_sorted_ids)),
                fx.make_layout(1, 1),
            ),
            max_size=False,
            num_records_bytes=fx.Int64(task_num) * (BM * 4),
        )
        eid_buf = fx.rocdl.make_buffer_tensor(
            fx.make_view(
                fx.recast_iter(fx.Int32, fxh._as_ptr(p_sorted_expert_ids)),
                fx.make_layout(1, 1),
            ),
            max_size=False,
            num_records_bytes=fx.Int64(task_num) * 4,
        )
        gather_ids_voff = [
            fx.Int32((a_lane_row + _thrs_m * j) * 4) for j in range(A_PASSES)
        ]
        all_ids_voff = [fx.Int32(lane * 4)]
        bcast_addr = [fx.Int32((lane % 16 + 16 * n) * 4) for n in range(BM // 16)]
        zero_voff = fx.Int32(0)

        swz = fx.SwizzleType.get(3, 4, 3)

        def _tile_view(ptr, rows):
            return fx.make_view(
                ptr,
                fx.make_composed_layout(
                    fx.static(swz), fx.make_ordered_layout((rows, TILE_K), order=(1, 0))
                ),
            )

        k_shape = (8, 2, 4, 2, TILE_K // 128)
        k_stride = (1, 8, 32, 16, 128)

        def _read_view(ptr):
            return fx.make_view(
                ptr,
                fx.make_composed_layout(
                    fx.static(swz),
                    fx.make_layout((TILE_M, k_shape), (TILE_K, k_stride)),
                ),
            )

        a_bufs = [a_base, a_base + a_lds_size]
        a_r2s = fx.make_tiled_copy(
            uni_cp_atom, g2r_tv_layout, fx.make_tile(_thrs_m, TILE_K)
        )
        a_lds_w = [
            a_r2s.get_slice(gtid).partition_D(_tile_view(p, TILE_M)) for p in a_bufs
        ]
        a_stage_r2s = [a_r2s.get_slice(gtid).retile(frag) for frag in a_stage]
        a_lds_r = [
            fx.make_tiled_copy_B(uni_cp_atom, tiled_mma)
            .get_slice(gtid)
            .partition_S(_read_view(p))
            for p in a_bufs
        ]
        a_frag = tiled_mma.make_fragment_B(_tile_view(a_bufs[0], TILE_M))
        a_frag_retile = (
            fx.make_tiled_copy_B(uni_cp_atom, tiled_mma).get_slice(gtid).retile(a_frag)
        )

        w_fake = fx.make_view(
            fx.get_iter(arg_p_input),
            fx.make_layout((contiguous_n, TILE_K), (TILE_K, 1)),
        )
        # Decoded weights per [set][p]: tile k's block 0 in set k % 2 (decoded a stage ahead), block 1 in set 0.
        w_frags = [
            [tiled_mma.make_fragment_A(w_fake), tiled_mma.make_fragment_A(w_fake)]
            for _ in range(2)
        ]
        c_fake_buf = fx.rocdl.make_buffer_tensor(
            fx.make_view(
                fx.get_iter(arg_p_input),
                fx.make_layout((contiguous_n, TILE_M), (1, contiguous_n)),
            ),
            max_size=False,
        )
        c_fake = fx.flat_divide(c_fake_buf, fx.make_tile(contiguous_n, TILE_M))[
            None, None, 0, 0
        ]
        c_even = tiled_mma.make_fragment_C(c_fake)
        c_odd = tiled_mma.make_fragment_C(c_fake)
        c_even.fill(0)
        c_odd.fill(0)

        num_tiles = K // TILE_K
        _m_reps = fx.size(fx.get_shape(c_even)[1]).to_py_value()
        _n_reps = fx.size(fx.get_shape(c_even)[2]).to_py_value()
        k_iters = KB_PER_TILE
        assert _m_reps == 1, "PERSIST: one 16-row gate / up block per wave (BN 128)"

        row_pair = lane % 8
        up_lane = (lane % 16) // 8
        w_voff = fx.Int32(
            (lane_group // 2) * W_BLOCK_BYTES
            + (lane_group % 2) * 256
            + row_pair * 16
            + up_lane * ((N // 32) * KB * W_BLOCK_BYTES)
            + wave * (KB * W_BLOCK_BYTES)
        )
        d_voff = fx.Int32(
            (lane_group % 2) * 64
            + row_pair * 8
            + up_lane * ((N // 32) * KQ * D_BLOCK_BYTES)
            + wave * (KQ * D_BLOCK_BYTES)
        )
        chan_lane = wave * 16 + _chan_base(lane)
        is_up = lane >= 32
        partner = fx.Int32((lane ^ 32) * 4)
        lut_sel = [fx.Uint32((lane_group // 2 + 2 * v) * 0x01010101) for v in range(2)]
        lut_regs = [
            fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Uint32) for _ in range(2)
        ]
        w_regs = [
            [
                fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Uint32)
                for _ in range(k_iters)
            ]
            for _ in range(PT_W_SLOTS)
        ]
        d_regs = [
            fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Uint32)
            for _ in range(PT_W_SLOTS)
        ]

        def load16(buffer, voff, soff):
            packet = fxh.BufferTensor(
                fx.make_view(fx.get_iter(buffer), fx.make_layout(16, 1))
            )
            return packet.load(voffset_bytes=voff, soffset_bytes=soff).bitcast(
                fx.Uint32
            )

        def load_a_g2r(slot, k_off, voff, packet):
            for j in range_constexpr(A_PASSES):
                a_stage[slot][None, j, 0].store(
                    packet.load(voffset_bytes=voff[j], soffset_bytes=k_off)
                )

        def load_w_g2r(slot, w_base, d_base, k_tile, wb, db):
            kb0 = k_tile * KB_PER_TILE
            for ki in range_constexpr(k_iters):
                w_regs[slot][ki].store(
                    load16(
                        wb,
                        w_voff,
                        w_base + (kb0 + ki - ki % 2) * W_BLOCK_BYTES + (ki % 2) * 128,
                    )
                )
            if const_expr(slot % 2 == 0):
                d_regs[slot].store(
                    load_dwordx2(db, d_voff, d_base + (kb0 // 4) * D_BLOCK_BYTES)
                )

        def decode_w(slot, ki):
            if const_expr(ki % 2 == 0):
                deltas = d_regs[slot - slot % 2].load()
                luts = [fp8_lut(deltas[p], lut_sel[slot % 2]) for p in range(2)]
                for p in range_constexpr(2):
                    lut_regs[p].store(Vec.from_elements(list(luts[p]), fx.Uint32))
            else:
                luts = []
                for p in range_constexpr(2):
                    held = lut_regs[p].load()
                    luts.append((held[0], held[1]))
            raw = w_regs[slot][ki].load()
            for p in range_constexpr(2):
                for c in range_constexpr(2):
                    w_frags[0][p][None, 0, (c, ki)].store(
                        fp4x8_to_fp8(raw[2 * p + c], luts[p])
                    )

        def decode_units(slot, ki, wset):
            units = []
            sign = fx.Uint32(0x80808080)
            mag = fx.Uint32(0x07070707)
            half = {}
            if const_expr(ki % 2 == 0):
                for p in range_constexpr(2):

                    def lut(p=p):
                        deltas = d_regs[slot - slot % 2].load()
                        lo, hi = fp8_lut(deltas[p], lut_sel[slot % 2])
                        lut_regs[p].store(Vec.from_elements([lo, hi], fx.Uint32))

                    units.append((lut, 4))
            for p in range_constexpr(2):
                for c in range_constexpr(2):

                    def even(p=p, c=c):
                        held = lut_regs[p].load()
                        raw = fx.Uint32(w_regs[slot][ki].load()[2 * p + c])
                        half[(p, c)] = ((raw << 4) & sign) | _perm(
                            held[1], held[0], raw & mag
                        )

                    def odd(p=p, c=c):
                        held = lut_regs[p].load()
                        raw = fx.Uint32(w_regs[slot][ki].load()[2 * p + c])
                        o = (raw & sign) | _perm(held[1], held[0], (raw >> 4) & mag)
                        w_frags[wset][p][None, 0, (c, ki)].store(
                            Vec.from_elements([half[(p, c)], o], fx.Uint32).bitcast(fp8)
                        )

                    units += [(even, 4), (odd, 4)]
            return units

        k_outer = num_tiles == PT_HEAD + PT_UNROLL

        def emit_stage(wset, units, n_first):
            if const_expr(k_outer):
                mm = [
                    (ki, n, k)
                    for ki in range(k_iters)
                    for k in range(2)
                    for n in range(_n_reps)
                ]
            else:
                mm = [
                    (ki, n, k)
                    for ki in range(k_iters)
                    for n in range(_n_reps)
                    for k in range(2)
                ]
            n_mfma = 2 * len(mm)
            slot = _pt_slots([u[1] for u in units], n_mfma)
            assert all(
                s < n_mfma // 2 - 1 for s in slot[:n_first]
            ), "block 1's decode must precede block 1"
            for i in range_constexpr(len(mm)):
                ki, n, k = mm[i]
                for p in range_constexpr(2):
                    fx.mma_atom_call(
                        mma_atom,
                        (c_even, c_odd)[p][None, 0, n],
                        w_frags[wset if ki == 0 else 0][p][None, 0, (k, ki)],
                        a_frag[None, n, (k, ki)],
                        (c_even, c_odd)[p][None, 0, n],
                    )
                    for u in range_constexpr(len(units)):
                        if const_expr(slot[u] == 2 * i + p):
                            units[u][0]()
            total = sum(u[1] for u in units)
            return [
                (total * (j + 1)) // n_mfma - (total * j) // n_mfma
                for j in range(n_mfma)
            ]

        n_dswr = A_PASSES  # ds_write_b128 of one staged A tile per lane
        vmcnt = _pt_vmcnt(
            num_tiles,
            A_PASSES,
            {num_tiles - 1: 2},
            {
                k: int(k in PT_EPI_STORE)
                + sum(PT_META_LOADS[m] for m in PT_META_LATE.get(k, []))
                + sum(PT_META_LOADS[m] for m in PT_META_LATE.get(k - num_tiles, []))
                for k in range(num_tiles)
            },
            pt_ahead,
        )
        assert num_tiles >= PT_HEAD + PT_UNROLL and max(PT_EPI_STORE) < PT_HEAD
        assert max(PT_META_LATE) < PT_HEAD - 1
        assert all(
            vmcnt[k] == vmcnt[PT_HEAD + (k - PT_HEAD) % PT_UNROLL]
            for k in range(PT_HEAD, num_tiles - PT_UNROLL)
        ), "loop-body vmcnt budgets must repeat every PT_UNROLL tiles"

        oob = M * (TOPK * I * 2)  # out: BF16 [M, TOPK, I]
        log2_exp1 = -1.4426950408889634
        as_buf = fx.rocdl.make_buffer_tensor(
            fx.make_view(
                fx.recast_iter(fx.Float32, fxh._as_ptr(p_a_scale)), fx.make_layout(M, 1)
            ),
            max_size=False,
        )
        sc_regs = [
            fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32) for _ in range(2)
        ]
        c_prev = [fx.make_fragment_like(c_even), fx.make_fragment_like(c_odd)]

        def ws_packet_of(expert):
            ws_buf = fx.rocdl.make_buffer_tensor(
                fx.make_view(fxh._as_ptr(p_w_scale) + expert * N, fx.make_layout(N, 1)),
                max_size=False,
                num_records_bytes=N * 4,
            )
            return fxh.BufferTensor(
                fx.make_view(fx.get_iter(ws_buf), fx.make_layout(4, 1))
            )

        def load_scales(packet, n_tile):
            voff = fx.Int32(chan_lane * 4)
            sc_regs[0].store(
                packet.load(
                    voffset_bytes=voff,
                    soffset_bytes=fx.Int32(n_tile * (contiguous_n * 4)),
                )
            )
            sc_regs[1].store(
                packet.load(
                    voffset_bytes=voff,
                    soffset_bytes=fx.Int32((I + n_tile * contiguous_n) * 4),
                )
            )

        def load_ids(block, voffs):
            soff = fx.Int32(block * (BM * 4))
            return [
                fx.Int32(load_dword(ids_buf, voffs[i], soff)[0])
                for i in range_constexpr(len(voffs))
            ]

        def load_expert(block):
            return fx.Int32(load_dword(eid_buf, zero_voff, fx.Int32(block * 4))[0])

        def uniform(value):
            return fx.Int32(rocdl.readfirstlane(T.i32, _raw(fx.Int32(value))))

        def gather_voff(ids):
            # A gather offsets of an item's rows; a padding row (token >= M) reads past the activations: 0.
            return [
                fx.Int32((ids[j] & 0xFFFFFF) * K + a_lane_k) for j in range(A_PASSES)
            ]

        def epi_row(sid):
            token = sid & 0xFFFFFF
            slot = (sid >> 24) & 0xFF
            row = (token * TOPK + slot) * (I * 2) + chan_lane * 2
            # Padding rows (token >= M) store past the buffer end, where the range check drops them.
            return fx.Int32((token < M).select(row, oob))

        def epi_swap(ep, n):
            for kk in range_constexpr(4):
                ep[("got", n, kk)] = fx.Int32(
                    rocdl.ds_bpermute(
                        T.i32,
                        _raw(partner),
                        _raw(ep[("send", n, kk)].bitcast(fx.Int32)),
                    )
                ).bitcast(fx.Float32)

        def epi_units(ep, ops):
            units = []
            for op, n, ch in ops:
                if const_expr(op == "send"):

                    def send(n=n):
                        ev = c_prev[0][None, 0, n].load()
                        od = c_prev[1][None, 0, n].load()
                        vals = [ev[0], od[0], ev[1], od[1], ev[2], od[2], ev[3], od[3]]
                        for kk in range_constexpr(4):
                            ep[("keep", n, kk)] = is_up.select(vals[4 + kk], vals[kk])
                            ep[("send", n, kk)] = is_up.select(vals[kk], vals[4 + kk])

                    units.append((send, 8))
                elif const_expr(op == "pick"):

                    def pick(n=n):
                        for kk in range_constexpr(4):
                            kp, g = ep[("keep", n, kk)], ep[("got", n, kk)]
                            ep[("g0", n, kk)] = is_up.select(g, kp)
                            ep[("u0", n, kk)] = is_up.select(kp, g)

                    units.append((pick, 8))
                elif const_expr(op == "deq"):

                    def deq(n=n, ch=ch):
                        sg = sc_regs[0].load()
                        su = sc_regs[1].load()
                        ep[("g", n, ch)], ep[("u", n, ch)] = swiglu_clamp(
                            ep[("g0", n, ch)] * sg[ch] * ep["a_sc"][n],
                            ep[("u0", n, ch)] * su[ch] * ep["a_sc"][n],
                            SWIGLU_LIMIT,
                        )

                    # 4 v_mul (+ v_min, v_med3 with the SwiGLU limit)
                    units.append((deq, 6 if SWIGLU_LIMIT > 0 else 4))
                else:

                    def silu(n=n, ch=ch):
                        g, u = ep[("g", n, ch)], ep[("u", n, ch)]
                        tmp = rocdl.exp2(T.f32, _raw(g * log2_exp1))
                        ep[("o", n, ch)] = (g * rocdl.rcp(T.f32, 1.0 + tmp)) * u
                        ep[("b", n, ch)] = _bf16_rne_bits(ep[("o", n, ch)])
                        if const_expr(ch % 2 == 1):
                            ep[("w", n, ch // 2)] = _bf16_pair(
                                ep[("b", n, ch)], ep[("b", n, ch - 1)]
                            )

                    # 2 of them TRANS (v_exp, v_rcp), + 4 (RNE) + 1 a pair (v_perm)
                    units.append((silu, 6 + 4 + ch % 2))
            return units

        def epi_store(ep, out_buf, n_tile, n):
            vec = Vec.from_elements([ep[("w", n, i)] for i in range(2)], fx.Uint32)
            store_vector(
                out_buf,
                vec,
                ep["st_voff"][n],
                fx.Int32(n_tile * (contiguous_n * 2)),
            )

        def step(t, kt, k, it, comp_units=(), mid=None, post=None, pre=None, late=None):
            buf, nbuf = t % 2, (t + 1) % 2
            # Memory stage (priority 0): no VALU, it runs beside the other group's MFMAs.
            _priority(0)
            if const_expr(pre is not None):
                pre()  # LDS: the previous item's accumulator swap or the metadata broadcasts
            for ki in range_constexpr(k_iters):
                fx.copy(
                    uni_cp_atom,
                    a_lds_r[buf][None, None, ki],
                    a_frag_retile[None, None, ki],
                )  # LR A(k)
            rocdl.s_waitcnt(vmcnt=vmcnt[k])  # A(k+1), W(k+1) landed
            fx.copy(uni_cp_atom, a_stage_r2s[nbuf], a_lds_w[nbuf])  # A(k+1) -> LDS
            if const_expr(mid is not None):
                mid()  # VMEM: the item's channel factors (last tile)
            a_slot = (t + pt_ahead) % PT_A_SLOTS
            if const_expr(k + pt_ahead < num_tiles):
                w_base, d_base = it["w_base"], it["d_base"]
                load_a_g2r(
                    a_slot, kt + pt_ahead * TILE_K, it["a_voff"], a_packet
                )  # DMA A(k+2) into a slot already written to LDS
                load_w_g2r(
                    (t + pt_ahead) % PT_W_SLOTS,
                    w_base,
                    d_base,
                    (k + pt_ahead) if k < PT_HEAD else (kt // TILE_K + pt_ahead),
                    it["w_buf"],
                    it["d_buf"],
                )  # DMA W(k+2)
            else:
                k3 = k + pt_ahead - num_tiles
                nx = it["next"]
                load_a_g2r(
                    a_slot, fx.Int32(k3 * TILE_K), nx["a_voff"], nx["a_packet"]
                )  # DMA A(k3) of the next item
                load_w_g2r(
                    k3 % PT_W_SLOTS,
                    nx["w_base"],
                    nx["d_base"],
                    k3,
                    nx["w_buf"],
                    nx["d_buf"],
                )  # DMA W(next, k3)
            if const_expr(late is not None):
                late()  # VMEM: metadata after the tile loads
            if const_expr(post is not None):
                post()  # VMEM: the previous item's stores
            _stage_end()
            _priority(3)
            rocdl.s_waitcnt(lgkmcnt=n_dswr)  # LR A(k) (and the swap) landed
            dec1 = decode_units(t % PT_W_SLOTS, 1, 0)  # W(k,1), read by block 1
            dec0 = decode_units(
                (t + 1) % PT_W_SLOTS, 0, (t + 1) % 2
            )  # W(k+1,0), for the next stage
            pattern = emit_stage(
                t % 2, dec1 + dec0 + list(comp_units), len(dec1)
            )  # C += W(k,0) A(k,0) + W(k,1) A(k,1)
            for cnt in pattern:
                rocdl.sched_group_barrier(0x008, 1, 0)
                if const_expr(cnt > 0):
                    # VALU or TRANS: v_exp / v_rcp are no VALU to the scheduling groups
                    rocdl.sched_group_barrier(0x402, cnt, 0)
            rocdl.sched_barrier(0)
            for acc in (c_even, c_odd):
                for n in range_constexpr(_n_reps):
                    acc[None, 0, n].store(_pin(acc[None, 0, n].load()))
            for p in range_constexpr(2):
                for c in range_constexpr(2):
                    w_next = (
                        w_frags[(t + 1) % 2][p][None, 0, (c, 0)]
                        .load()
                        .bitcast(fx.Uint32)
                    )
                    w_frags[(t + 1) % 2][p][None, 0, (c, 0)].store(
                        _pin(w_next).bitcast(fp8)
                    )
            rocdl.s_waitcnt(lgkmcnt=0)  # the A(k+1) LDS write lands before the barrier
            _priority(0)
            _stage_end()

        def n_offsets(n_tile):
            rb = n_tile * (contiguous_n // 16)
            return fx.Int32(rb * KB * W_BLOCK_BYTES), fx.Int32(rb * KQ * D_BLOCK_BYTES)

        lb0 = q // NT
        n0 = q - lb0 * NT
        b0 = _pt_block(lb0, xcd)
        has1 = n_items > 1
        lb1, n1 = _pt_next(lb0, n0)
        lb1, n1 = has1.select(lb1, lb0), has1.select(n1, n0)
        b1 = _pt_block(lb1, xcd)
        e0 = uniform(load_expert(b0))
        e1 = uniform(load_expert(b1))
        a_voff0 = gather_voff(load_ids(b0, gather_ids_voff))
        w_buf0 = expert_bytes(p_weight, e0, W_BYTES)
        d_buf0 = expert_bytes(p_w_delta, e0, D_BYTES)
        wb0, db0 = n_offsets(n0)
        load_a_g2r(0, fx.Int32(0), a_voff0, a_packet)
        load_w_g2r(0, wb0, db0, 0, w_buf0, d_buf0)
        rocdl.s_waitcnt(vmcnt=0)
        fx.copy(uni_cp_atom, a_stage_r2s[0], a_lds_w[0])
        load_scales(
            ws_packet_of(e0), n0
        )  # stands in for the factors of the (absent) previous item
        load_a_g2r(1, fx.Int32(TILE_K), a_voff0, a_packet)
        load_w_g2r(1, wb0, db0, 1, w_buf0, d_buf0)
        decode_w(0, 0)
        rocdl.s_waitcnt(lgkmcnt=0)
        _stage_end()
        # Stagger: group 1 runs a stage behind group 0 (its memory stage under group 0's compute).
        if group == 1:
            _stage_end()

        def item_meta(meta, ids_epi, b_cur, b_nxt, b_nxt2):
            def rows(h):
                for n in range_constexpr(2 * h, 2 * h + 2):
                    meta[("st", n)] = _pin(epi_row(ids_epi[n]))

            def e2():
                meta["e_raw2"] = load_expert(b_nxt2)

            def ids_nxt():
                meta["ids_nxt"] = load_ids(b_nxt, gather_ids_voff)

            def gather():
                meta["a_voff_nxt"] = [_pin(v) for v in gather_voff(meta["ids_nxt"])]

            def ids_all():
                meta["ids_all"] = load_ids(b_cur, all_ids_voff)[0]

            def as_all():
                meta["as_all"] = _pin(fx.Int32((meta["ids_all"] & 0xFFFFFF) * 4))

            def asc_all():
                meta["asc_all"] = fx.Int32(
                    load_dword(as_buf, meta["as_all"], fx.Int32(0))[0]
                )

            def bpermute(value, n):
                return fx.Int32(
                    rocdl.ds_bpermute(T.i32, _raw(bcast_addr[n]), _raw(value))
                )

            def bcast_ids():
                for n in range_constexpr(_n_reps):
                    ids_epi[n] = bpermute(meta["ids_all"], n)

            def bcast_asc():
                for n in range_constexpr(_n_reps):
                    meta[("asc", n)] = bpermute(meta["asc_all"], n).bitcast(fx.Float32)

            return {
                "ids_all": ids_all,
                "as_all": as_all,
                "asc_all": asc_all,
                "bcast_ids": bcast_ids,
                "bcast_asc": bcast_asc,
                "e2": e2,
                "ids_nxt": ids_nxt,
                "gather": gather,
                "rows01": functools.partial(rows, 0),
                "rows23": functools.partial(rows, 1),
            }

        def hooks(fns, names):
            if const_expr(not names):
                return None

            def run():
                for name in names:
                    fns[name]()

            return run

        def build_next(it, meta, has_next, e_nxt, n_nxt):
            # Pinned to the tail's first memory stage: LLVM would compute the next item's buffers at the item start.
            e_n = _sgpr_pin(has_next.select(e_nxt, fx.Int32(-1)))
            nw_base, nd_base = n_offsets(_sgpr_pin(n_nxt))
            it["next"] = {
                "a_voff": meta["a_voff_nxt"],
                "w_base": nw_base,
                "d_base": nd_base,
                # The stream's last item prefetches nothing: its next-item loads go through 0-byte views.
                "a_packet": fxh.BufferTensor(
                    fx.make_view(
                        fx.get_iter(
                            fx.rocdl.make_buffer_tensor(
                                arg_p_input,
                                max_size=False,
                                num_records_bytes=(e_n >= 0).select(
                                    fx.Int64(M) * K, fx.Int64(0)
                                ),
                            )
                        ),
                        fx.make_layout(16, 1),
                    )
                ),
                "w_buf": expert_bytes(p_weight, e_n, W_BYTES, masked=True),
                "d_buf": expert_bytes(p_w_delta, e_n, D_BYTES, masked=True),
            }

        n_body = (num_tiles - PT_HEAD - PT_UNROLL) // PT_UNROLL
        init = [c_even.load(), c_odd.load()] + a_voff0
        init += [fx.Int32(oob) for _ in range(_n_reps)]
        init += [fx.Float32(0.0) for _ in range(_n_reps)]
        init += [e0, e1, b0, n0, lb1, b1, n1, n0]
        results = init
        for j, st in range(0, n_items, 1, init=init):
            c_prev[0].store(st[0])
            c_prev[1].store(st[1])
            c_even.fill(0)
            c_odd.fill(0)
            a_voff = [fx.Int32(st[2 + i]) for i in range(A_PASSES)]
            o = 2 + A_PASSES
            ep = {
                "st_voff": [fx.Int32(st[o + n]) for n in range(_n_reps)],
                "a_sc": [fx.Float32(st[o + _n_reps + n]) for n in range(_n_reps)],
            }
            o += 2 * _n_reps
            e_cur, e_nxt, b_cur, n_cur, lb_nxt, b_nxt, n_nxt, n_prev = [
                fx.Int32(st[o + i]) for i in range(8)
            ]
            jj = fx.Int32(j)
            has_next = jj + 1 < n_items
            has_next2 = jj + 2 < n_items
            lb_nxt2, n_nxt2 = _pt_next(lb_nxt, n_nxt)
            lb_nxt2 = has_next2.select(lb_nxt2, lb_nxt)
            n_nxt2 = has_next2.select(n_nxt2, n_nxt)
            b_nxt2 = _pt_block(lb_nxt2, xcd)
            ids_epi = [None] * _n_reps
            # Before the first item there is nothing to store: a 0-byte view drops the stores.
            out_buf = fx.rocdl.make_buffer_tensor(
                fx.make_view(
                    fx.recast_iter(fx.BFloat16, fxh._as_ptr(p_output)),
                    fx.make_layout(1, 1),
                ),
                max_size=False,
                num_records_bytes=(jj > 0).select(fx.Int64(oob), fx.Int64(0)),
            )
            meta = {}
            meta_fn = item_meta(meta, ids_epi, b_cur, b_nxt, b_nxt2)

            w_base, d_base = n_offsets(n_cur)
            it = {
                "a_voff": a_voff,
                "w_base": w_base,
                "d_base": d_base,
                "w_buf": expert_bytes(p_weight, e_cur, W_BYTES),
                "d_buf": expert_bytes(p_w_delta, e_cur, D_BYTES),
            }
            for k in range_constexpr(PT_HEAD):
                comp = epi_units(ep, PT_EPI_COMP.get(k, []))
                comp += [(meta_fn[name], cnt) for name, cnt in PT_META_COMP.get(k, [])]
                late = hooks(meta_fn, PT_META_LATE.get(k, []))
                post = (
                    functools.partial(epi_store, ep, out_buf, n_prev, PT_EPI_STORE[k])
                    if k in PT_EPI_STORE
                    else None
                )
                pre = (
                    functools.partial(epi_swap, ep, PT_EPI_SWAP[k])
                    if k in PT_EPI_SWAP
                    else None
                )
                assert k not in PT_META_PRE
                step(
                    k % PT_UNROLL,
                    fx.Int32(k * TILE_K),
                    k,
                    it,
                    comp,
                    post=post,
                    pre=pre,
                    late=late,
                )
            if const_expr(n_body > 0):
                kstate0 = [c_even.load(), c_odd.load()]
                kres = kstate0
                for iv, kstate in range(0, n_body, 1, init=kstate0):
                    c_even.store(kstate[0])
                    c_odd.store(kstate[1])
                    kb = fx.Int32((PT_HEAD + iv * PT_UNROLL) * TILE_K)
                    for t in range_constexpr(PT_UNROLL):
                        step(t, kb + t * TILE_K, PT_HEAD + t, it)
                    kres = yield [c_even.load(), c_odd.load()]
                c_even.store(kres[0])
                c_odd.store(kres[1])
            next_t0 = functools.partial(build_next, it, meta, has_next, e_nxt, n_nxt)
            for t in range_constexpr(PT_UNROLL):
                k = num_tiles - PT_UNROLL + t
                tk = t - PT_UNROLL
                late_t = hooks(meta_fn, PT_META_LATE.get(tk, []))
                pre_t = hooks(meta_fn, PT_META_PRE.get(tk, []))
                if const_expr(t == 0):
                    late_t = (
                        next_t0
                        if late_t is None
                        else (lambda f=late_t, g=next_t0: (g(), f()))
                    )
                step(
                    t,
                    fx.Int32(k * TILE_K),
                    k,
                    it,
                    [(meta_fn[name], cnt) for name, cnt in PT_META_COMP.get(tk, [])],
                    mid=(
                        functools.partial(load_scales, ws_packet_of(e_cur), n_cur)
                        if k == num_tiles - 1
                        else None
                    ),
                    late=late_t,
                    pre=pre_t,
                )
            nstate = [c_even.load(), c_odd.load()] + meta["a_voff_nxt"]
            nstate += [meta[("st", n)] for n in range(_n_reps)]
            nstate += [meta[("asc", n)] for n in range(_n_reps)]
            nstate += [
                e_nxt,
                uniform(meta["e_raw2"]),
                b_nxt,
                n_nxt,
                lb_nxt2,
                b_nxt2,
                n_nxt2,
                n_cur,
            ]
            results = yield nstate
        # Group 0 pairs group 1's stagger barrier, then both groups finish the last item.
        if group == 0:
            _stage_end()
        c_prev[0].store(results[0])
        c_prev[1].store(results[1])
        o = 2 + A_PASSES
        ep = {
            "st_voff": [fx.Int32(results[o + n]) for n in range(_n_reps)],
            "a_sc": [fx.Float32(results[o + _n_reps + n]) for n in range(_n_reps)],
        }
        n_last = fx.Int32(results[o + 2 * _n_reps + 7])
        rocdl.s_waitcnt(vmcnt=0)
        out_last = fx.rocdl.make_buffer_tensor(
            fx.make_view(
                fx.recast_iter(fx.BFloat16, fxh._as_ptr(p_output)), fx.make_layout(1, 1)
            ),
            max_size=False,
            num_records_bytes=fx.Int64(oob),
        )
        for n in range_constexpr(_n_reps):
            epi_units(ep, [("send", n, None)])[0][0]()
            epi_swap(ep, n)
            for unit, _ in epi_units(
                ep,
                [("pick", n, None)]
                + [("deq", n, ch) for ch in range(4)]
                + [("silu", n, ch) for ch in range(4)],
            ):
                unit()
            epi_store(ep, out_last, n_last, n)

    PT_LDS_GROUP = 2 * a_lds_size  # one group's A ping + pong

    @fx.struct
    class PTBuffers:
        a: fx.Array[fp8, 2 * PT_LDS_GROUP, 16]

    @fx.union
    class PTStorage:
        sorted_lds: fx.Array[fx.Int32, 2 * BM, 16]
        gemm: PTBuffers

    @flyc.kernel(name=swiglu_kernel_name("a8w4_gateup_prefill_pt", SWIGLU_LIMIT))
    def a8w4_gateup_prefill_pt(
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
        M: fx.Int32,
        task_num: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_idx.x)
        group = fx.Int32(rocdl.readfirstlane(T.i32, _raw(tid // 256)))
        gtid = tid % 256
        wg = fx.Int32(gpu.block_idx.x)
        xcd = wg % XCDS
        q = (wg // XCDS) * 2 + group
        num_valid_buf = fx.make_view(
            fx.recast_iter(fx.Int32, fxh._as_ptr(p_num_valid_ids)), fx.make_layout(1, 1)
        )
        num_valid = fx.Int32(rocdl.readfirstlane(T.i32, _raw(num_valid_buf[0])))
        n_blocks = (num_valid + (BM - 1)) // BM
        n_blocks = (n_blocks < task_num).select(n_blocks, task_num)
        per = pt_chunk * XCDS
        full = n_blocks // per
        part = n_blocks - full * per - xcd * pt_chunk
        part = (part < 0).select(fx.Int32(0), part)
        part = (part > pt_chunk).select(fx.Int32(pt_chunk), part)
        xcd_items = (full * pt_chunk + part) * NT
        n_items = (xcd_items > q).select(
            (xcd_items - q + (PT_SPX - 1)) // PT_SPX, fx.Int32(0)
        )
        if n_items > 0:
            in_ptr = fx.recast_iter(fp8, fxh._as_ptr(p_input))
            arg_p_input = fx.make_view(in_ptr, fx.make_layout((M, K), (K, 1)))
            lds = fx.SharedAllocator().allocate(PTStorage)
            lds.sorted_lds = lds.sorted_lds.peek()
            lds.gemm = lds.gemm.peek()
            a_base = lds.gemm.a.ptr + group * PT_LDS_GROUP
            gemm_pt(
                group,
                gtid,
                q,
                xcd,
                n_items,
                arg_p_input,
                a_base,
                M,
                task_num,
                p_output,
                p_w_scale,
                p_a_scale,
                p_weight,
                p_w_delta,
                p_sorted_ids,
                p_sorted_expert_ids,
            )

    @flyc.jit
    def launch_pt(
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
        M: fx.Int32,
        task_num: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        features = ir.Attribute.parse('#llvm.target_features<["-packed-fp32-ops"]>')
        a8w4_gateup_prefill_pt(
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
            M,
            task_num,
            value_attrs={
                "rocdl.waves_per_eu": 2,
                "llvm.target_features": features,
            },
        ).launch(grid=(PT_WGS, 1, 1), block=(512, 1, 1), stream=stream)

    if PERSIST:
        launch_pt.compile_hints["target_features"] = "-packed-fp32-ops"
        return launch_pt

    @flyc.kernel(name=swiglu_kernel_name("a8w4_gateup_prefill", SWIGLU_LIMIT))
    def a8w4_gateup_prefill(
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
        M: fx.Int32,
    ):
        tid = gpu.thread_idx.x
        if const_expr(XCD_CHUNK > 0):
            wg = fx.Int32(gpu.block_idx.x)
            step = wg // XCDS
            work = ((step // CHUNK) * XCDS + wg % XCDS) * CHUNK + step % CHUNK
            blk_n = work % NUM_N_BLOCKS
            e_idx = work // NUM_N_BLOCKS
        else:
            blk_n = gpu.block_idx.x
            e_idx = gpu.block_idx.y

        in_ptr = fx.recast_iter(fp8, fxh._as_ptr(p_input))
        arg_p_input = fx.make_view(in_ptr, fx.make_layout((M, K), (K, 1)))
        num_valid_buf = fx.make_view(
            fx.recast_iter(fx.Int32, fxh._as_ptr(p_num_valid_ids)), fx.make_layout(1, 1)
        )
        max_valid_id = num_valid_buf[0]
        live = e_idx * BM < max_valid_id
        if live:
            lds = fx.SharedAllocator().allocate(SharedStorage)
            lds.sorted_lds = lds.sorted_lds.peek()
            lds.gemm = lds.gemm.peek()
            arg_p_sorted_ids = fx.make_view(
                fx.recast_iter(fx.Int32, fxh._as_ptr(p_sorted_ids) + e_idx * BM),
                fx.make_layout(BM, 1),
            )
            expert_id = fx.recast_iter(fx.Int32, fxh._as_ptr(p_sorted_expert_ids))[
                e_idx
            ]
            contiguous_n = BN // 2
            w_buf = expert_bytes(p_weight, expert_id, W_BYTES)
            d_buf = expert_bytes(p_w_delta, expert_id, D_BYTES)

            sorted_ids_buf = fx.rocdl.make_buffer_tensor(
                arg_p_sorted_ids, max_size=False
            )
            if tid < BM:
                lds_view = fx.make_view(lds.sorted_lds.ptr, fx.make_layout(BM, 1))
                lds_view[tid] = sorted_ids_buf[tid]
            gpu.barrier()

            # Capture scatter indices before a_ping reuses sorted_lds.
            asc_index_copy = fx.make_tiled_copy(
                fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32),
                fx.make_layout(((16, 4, 4), 1), ((1, 0, 0), 0)),
                fx.make_tile(16),
            )
            asc_lds = fx.make_view(lds.sorted_lds.ptr, fx.make_layout(BM, 1))
            asc_thr = asc_index_copy.get_slice(tid).partition_S(asc_lds)
            asc_idx = fx.make_fragment_like(asc_thr)
            fx.copy(
                fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32), asc_thr, asc_idx
            )

            def run(tile_m):
                c_gate_frag, c_up_frag = gemm_1x4(
                    tile_m, BN, blk_n, arg_p_input, w_buf, d_buf, lds
                )
                _unpair(c_gate_frag, c_up_frag, tid)
                _apply_dequant(
                    c_gate_frag,
                    c_up_frag,
                    tid,
                    expert_id,
                    blk_n,
                    contiguous_n,
                    asc_idx,
                    M,
                    p_w_scale,
                    p_a_scale,
                )
                _store_silu_bf16(
                    c_gate_frag,
                    c_up_frag,
                    tid,
                    blk_n,
                    contiguous_n,
                    asc_idx,
                    M,
                    p_output,
                )

            ids = fx.make_view(lds.sorted_lds.ptr, fx.make_layout(BM, 1))

            def padding(row):
                return (fx.Int32(rocdl.readfirstlane(T.i32, ids[row])) & 0xFFFFFF) >= M

            # Valid rows lead a sorted block: compute only the rows up to the first padding row.
            if padding(32):
                if padding(16):
                    run(16)
                else:
                    run(32)
            else:
                if padding(48):
                    run(48)
                else:
                    run(64)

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
        M: fx.Int32,
        task_num: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        num_n_blocks = fxh.div_up(N, BN)
        if M * TOPK <= E:
            task_num = M * TOPK
        if const_expr(XCD_CHUNK > 0):
            per = XCDS * XCD_CHUNK
            grid = ((task_num + (per - 1)) // per * (XCDS * CHUNK), 1, 1)
        else:
            grid = (num_n_blocks, task_num, 1)
        a8w4_gateup_prefill(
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
            M,
            value_attrs={"rocdl.waves_per_eu": WAVES_PER_EU},
        ).launch(grid=grid, block=(256, 1, 1), stream=stream)

    return launch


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
):
    """Prefill Down launcher of down_tp.compile_down_tp (TP: its DownTP). N = H (% 256), K = I (% 64, zero-padded
    weights), BLOCK_TILE_SIZE_M % 64 == 0 with BLOCK_TILE_SIZE_M * K <= 64 KiB. Launch arguments: x FP8 [M, TOPK, K],
    w / w_delta (A8W4 layout), routes BF16 [task_num * BM, N] by sorted row, sorted_ids, sorted_weights,
    sorted_expert_ids, num_valid_ids, w_scale f32 [E, N], x_scale f32 [M, TOPK], loc int32 [M, TP.TOPK] (the sorted row
    of each valid route; other entries kept), out, ctr, tab, epoch, err, M, rank, tpq, limit, task_num,
    stream."""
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
    KQ = delta_dwords(K)
    W_BYTES = weight_bytes(N, K)
    D_BYTES = delta_bytes(N, K)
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

    def _pack_bf16_rta(values):
        # Finite f32 -> BF16 round to nearest, ties away from zero (RTA): one add per value.
        words = [
            _perm(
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
            step = idx // XCDS
            e_idx = (
                (step // XCD_CHUNK) * XCDS + idx % XCDS
            ) * XCD_CHUNK + step % XCD_CHUNK
        else:
            e_idx = idx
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
            w_buf = expert_bytes(p_weight, expert_id, W_BYTES)
            d_buf = expert_bytes(p_w_delta, expert_id, D_BYTES)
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
                w_voff, d_voff = lane_offsets(tid, K)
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
                                load_dwordx2(
                                    w_buf,
                                    w_voff,
                                    fx.Int32((rb * KB + j) * W_BLOCK_BYTES),
                                )
                            )
                        elif const_expr(kind == "d"):
                            d_regs[slot][j].store(
                                load_dword(
                                    d_buf,
                                    d_voff,
                                    fx.Int32((rb * KQ + j) * D_BLOCK_BYTES),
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
                    lut = fp8_lut(
                        d_regs[slot][kb // 4].load()[0],
                        fx.Uint32((kb % 4) * 0x01010101),
                    )
                    raw = w_regs[slot][kb].load()
                    for c in range_constexpr(2):
                        frag_w[None, 0, c, kb].store(fp4x8_to_fp8(raw[c], lut))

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
            _vstore(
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
        per = XCDS * max(XCD_CHUNK, 1)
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
