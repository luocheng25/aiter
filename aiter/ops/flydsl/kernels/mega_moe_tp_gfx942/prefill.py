# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Prefill-tier kernels (kernels.md 3.2 C-D, 3.4 D, 3.5 D): Gate/Up a8w4_gateup_prefill (4-wave tile, persistent
8-wave ping-pong), Down a8w4_down_prefill_bm64_{ar,rs} (the compute role of Down_tp)."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw

from ..communication_ops_utils import atomic_add_global_at, atomic_or_global_at
from ..moe_gemm_2stage.gfx9_fp8 import common as fxh
from ..moe_gemm_2stage.gfx9_fp8.common import make_gemm_helpers
from .stream import _lds, _lds_put, _lds_word
from .common import (
    ERR_ENTRY,
    _DROP,
    _SMALL_SCALE,
    D_BLOCK_BYTES,
    SYS,
    W16_BLOCK_BYTES,
    W16_D_BLOCK_BYTES,
    W_BLOCK_BYTES,
    XCDS,
    _address,
    _bpermute,
    _buffer_rsrc,
    _buffer_view,
    _load,
    _pack_fp8x4,
    _perm,
    _rsrc,
    _silu_mul,
    _spin,
    _store_at,
    _swap_halves,
    _uniform,
    _vstore,
    _when,
    delta_bytes,
    delta_bytes_w16,
    delta_dwords,
    delta_dwords_w16,
    expert_bytes,
    fp4x8_to_fp8,
    fp8_lut,
    lane_offsets,
    launcher,
    load_dword,
    load_dwordx2,
    load_dwordx4,
    sorted_blocks,
    store_vector,
    swiglu_clamp,
    swiglu_kernel_name,
    weight_bytes,
)

PT_AHEAD = 2  # K tiles a load is issued ahead (about 32 loads in flight per CU)
PT_CHUNK = 4  # sorted blocks per XCD chunk (a power of 2)
CS_AHEAD_8B = 3  # the 8-byte C_s: K steps its FP8 weight loads run ahead (flat over blocks)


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


def _pt_w_loads(tile, w16=False):
    if w16:
        return 2 + 2 * int(tile % 4 == 0)
    return 2 + int(tile % 2 == 0)


def _rmem(elem, n, *dims):
    if not dims:
        return fx.make_rmem_tensor(fx.make_layout(n, 1), elem)
    return [_rmem(elem, n, *dims[1:]) for _ in range(dims[0])]


G128_CLAMP = 2.0**126  # G128: the largest reciprocal of a group's scale (a tiny amax's codes 0, not NaN)


def _fp8_dword(words, y):
    # G128: the FP8 dword of the 4 BF16 values of words (2 dwords, low halves first) x y (the reciprocal of the
    # group's scale), RN -- one multiply a value, as torch's (x * (1 / scale)).to(float8_e4m3fnuz)
    out = []
    for w in words:
        w = fx.Uint32(w)
        for x in ((w << 16).bitcast(fx.Float32), (w & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32)):
            out.append(x * y)
    return _pack_fp8x4(out)


def _lds_f32x4(address):
    vec = Vec(llvm.load(ir.VectorType.get([4], fx.Float32.ir_type), _lds(address), alignment=16))
    return [fx.Float32(vec[i]) for i in range(4)]


def _requant_load(src, row0, lane, I):
    # QOUT: the BF16 mid words of _requant_rows' rows (issued apart from their use: a block's passes load together)
    sub = lane & 7
    row = row0 + (lane >> 3)
    return [_load(src, row * (I * 2) + sub * 16, c * 128, 4, aux=SYS) for c in range(I // 64)]


def _requant_rows(raw, dst, row0, lane, I, ROWB):
    # QOUT: one wave, the 8 sorted rows row0 + lane // 8 of the BF16 mid (raw: their words, _requant_load) -> FP8 +
    # f32 scale into rows of ROWB bytes (dst), compile_row_quant_fp8's math and lane layout (8 lanes a row, 16-byte
    # pieces sub, sub + 8, ..): bitwise its output.
    sub = lane & 7
    row = row0 + (lane >> 3)
    vals = []
    for words in raw:
        for w in words:
            vals += [(w << 16).bitcast(fx.Float32), (w & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32)]
    amax = abs(vals[0])
    for v in vals[1:]:
        amax = fx.maxnumf(amax, abs(v))
    for step in (4, 2, 1):
        amax = fx.maxnumf(amax, amax.shuffle_xor(step, 64))
    scale = amax / 240.0
    scale = (scale == 0.0).select(fx.Float32(1.0), scale)
    _store_at(dst, scale, (sub == 0).select(row * ROWB + I, fx.Int32(0x7FFFFFF0)), 0)

    # x / scale by the reciprocal (Markstein); a tiny scale's row (row_quant's division) through it too, both operands
    # times 2**96 (exact, the same quotient): one code path, not a second (division) copy of the whole requantization.
    f = (scale < fx.Float32(_SMALL_SCALE)).select(fx.Float32(2.0**96), fx.Float32(1.0))
    s = scale * f
    y = 1.0 / s

    def quot(x):
        x = x * f
        q = x * y
        q = fx.Float32(fx.fma(fx.fma(-q, s, x), y, q))
        return fx.Float32(fx.fma(fx.fma(-q, s, x), y, q))

    for c in range(I // 64):
        dwords = [_pack_fp8x4([quot(vals[8 * c + 4 * w + i]) for i in range(4)]) for w in range(2)]
        _store_at(dst, Vec.from_elements(dwords, fx.Uint32), row * ROWB + sub * 8, c * 64)


def _pt_vmcnt(num_tiles, a_loads, mid_events, post_events, ahead, w16=False):
    # Must match the VMEM instructions each memory stage issues (one event each): stage k waits for A(k+1), W(k+1).
    events, last = 0, {}

    def issue(tile):
        nonlocal events
        events += a_loads + _pt_w_loads(tile % num_tiles, w16)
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
    XCDS=XCDS,
    W16=False,
    QOUT=0,
    COUNT=64,
    QOFF=1024,
    G128=0,
):
    """Prefill Gate/Up launcher (BM 64 x BN 128, TILE_K 128): out BF16 [M, TOPK, I] = SiLU(gate) * up per route
    (torch's RNE bits; SWIGLU_LIMIT > 0 clamps gate, up). N = 2I (gate rows first, I % 64 == 0), K = H (% 256),
    64-row sorted blocks. Launch arguments: x FP8 [M, K], w / w_delta (A8W4 layout), out (M * TOPK * I * 2 <
    2**31), sorted_ids, sorted_weights (unused), sorted_expert_ids, num_valid_ids, w_scale f32 [E, N], x_scale f32
    [M], M, task_num, stream. XCD_CHUNK > 0: chunks of sorted blocks dealt to the XCDs; PERSIST: the persistent
    ping-pong (K % 512 == 0, K >= 2560); XCDS: the device's XCDs (workgroup L runs on XCD L % XCDS). W16: w /
    w_delta in the 16-byte layout of common.py. QOUT ROWB (PERSIST; the H-split Down's mid, midag.py, M5): out is BF16
    [task_num * 64, I] by sorted row (written through; padding rows unwritten) and sorted_weights int32 counters: each
    item counted in sorted_weights[QOFF + block] (in the next item's tail: its stores are complete); the group that ran
    a block's last N tile quantizes the block's 64 rows once all NT are counted (read in a later item's tail; the
    group's LDS slot tells its waves) as compile_row_quant_fp8 does (FP8 of amax / 240 per row, bitwise) into the extra
    argument land uint8 [task_num * 64, ROWB] (FP8 of I, f32 scale at byte I; then err int32 [1], and limit after
    task_num: a wait for a block's counts gives up past it with ERR_ENTRY in err), each of its waves then adding 1 to
    the chunk counter sorted_weights[block // COUNT] (4 a block) in the next item's T4 (its stores complete by then --
    no drain at the item end). A fixed group a block (not the last to count): no feedback onto slow groups.
    G128 (QOUT = I + 4 groups, W16; M6, the H-split's 1 x 128 landing for down_lm G128 GBLOCK): no BF16 mid (out
    unused) and no block counts: the two groups of a workgroup run the two N tiles of a 128-column group
    at once (_pt_tile; NT odd: two blocks' lone last tiles), each epilogue (the next item's head) taking the group's
    amax of a token over both groups' lanes through LDS -- scale = amax / 240 of the BF16 values (0: 1), FP8 =
    RN(x * min(1 / scale, G128_CLAMP)) -- into land's 64-row blocks of 64 x QOUT bytes (the block's FP8 rows of I
    bytes, then its f32 scales [group][64 rows], rows r and r + 32 adjacent); each group counts an item in
    sorted_weights[block // COUNT] at the next item's T1 (NT a block)."""
    if G128:
        NG = -(-(N // 2) // 128)
        assert PERSIST and COUNT and W16 and QOUT == N // 2 + 4 * NG and (N // 2) % 64 == 0, (QOUT, N, W16)
    else:
        assert not QOUT or (PERSIST and COUNT and QOUT >= N // 2 + 4 and QOUT % 16 == 0 and (N // 2) % 64 == 0), QOUT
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
    if W16:
        # A K tile is one 128-K block: lane 16g + i reads row i's K 32g..32g + 31, the MMA K order of the tile.
        KC, KD = K // TILE_K, delta_dwords_w16(K)
        D_BYTES = delta_bytes_w16(N, K)
        # Gate row block -> the same channels' up block.
        UP16 = (N // 32) * KC * W16_BLOCK_BYTES
        UPD16 = (N // 32) * KD * W16_D_BLOCK_BYTES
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
        if W16:
            return (lane // 16) * 4
        return ((lane // 16) % 2) * 8 + (lane // 32) * 4

    def _store_silu_bf16(
        gate_frag, up_frag, tid, blk_n, contiguous_n, asc_idx, M, p_output
    ):
        I = N // 2
        lane = tid % 64
        wave = tid // 64
        oob = M * (TOPK * I * 2)  # out: BF16 [M, TOPK, I]
        out = _buffer_view(p_output, fx.BFloat16, fx.Int64(oob))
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
                acc = [_silu_mul(gate[j], up[j]) for j in range_constexpr(gate.numel)]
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
                gate, up = _swap_halves(vals, is_up, partner)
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

    def _lds_view(ptr, rows, read=False):
        # Swizzled A tile; read: the MMA's K order, permuted per 128-K step (a LUT per lane and step): MMA K
        # 64h + 16g + 8c + v sits at 32g + 16h + 8c + v.
        swz = fx.static(fx.SwizzleType.get(3, 4, 3))
        if read:
            k_shape = (8, 2, 4, 2, TILE_K // 128)
            layout = fx.make_layout((rows, k_shape), (TILE_K, (1, 8, 32, 16, 128)))
        else:
            layout = fx.make_ordered_layout((rows, TILE_K), order=(1, 0))
        return fx.make_view(ptr, fx.make_composed_layout(swz, layout))

    def _mma_frags(tiled_mma, x, cols, rows, sets, c_stride):
        # Fragments shaped by fake views of x: decoded weights [set][p], the even / odd accumulators (zeroed).
        w_fake = fx.make_view(
            fx.get_iter(x), fx.make_layout((cols, TILE_K), (TILE_K, 1))
        )
        w_frags = [
            [tiled_mma.make_fragment_A(w_fake) for _ in range(2)] for _ in range(sets)
        ]
        c_fake_buf = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.get_iter(x), fx.make_layout((cols, rows), c_stride)),
            max_size=False,
        )
        c_fake = fx.flat_divide(c_fake_buf, fx.make_tile(cols, rows))[None, None, 0, 0]
        accs = [tiled_mma.make_fragment_C(c_fake) for _ in range(2)]
        for acc in accs:
            acc.fill(0)
        return w_frags, accs[0], accs[1]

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

        a_ping = _lds_view(lds.gemm.a_ping.ptr, TILE_M_LD)
        a_pong = _lds_view(lds.gemm.a_pong.ptr, TILE_M_LD)
        uni_cp_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fp8)
        a_r2s = fx.make_tiled_copy(
            uni_cp_atom, g2r_tv_layout, fx.make_tile(_thrs_m, TILE_K)
        )
        a_lds_w = [
            a_r2s.get_slice(tid).partition_D(a_ping),
            a_r2s.get_slice(tid).partition_D(a_pong),
        ]
        a_cp_frag_retile = [a_r2s.get_slice(tid).retile(frag) for frag in a_cp_frag]
        a_lds_r = [
            fx.make_tiled_copy_B(uni_cp_atom, tiled_mma)
            .get_slice(tid)
            .partition_S(_lds_view(lds.gemm.a_ping.ptr, TILE_M, read=True)),
            fx.make_tiled_copy_B(uni_cp_atom, tiled_mma)
            .get_slice(tid)
            .partition_S(_lds_view(lds.gemm.a_pong.ptr, TILE_M, read=True)),
        ]
        a_frag = tiled_mma.make_fragment_B(_lds_view(lds.gemm.a_ping.ptr, TILE_M))
        a_frag_retile = (
            fx.make_tiled_copy_B(uni_cp_atom, tiled_mma).get_slice(tid).retile(a_frag)
        )

        (w_frag,), c_even, c_odd = _mma_frags(
            tiled_mma, arg_p_input, contiguous_n, TILE_M, 1, (TILE_M, 1)
        )

        num_tiles = K // TILE_K
        _m_reps = fx.size(fx.get_shape(c_even)[1]).to_py_value()
        _n_reps = fx.size(fx.get_shape(c_even)[2]).to_py_value()
        k_iters = KB_PER_TILE

        lane = tid % 64
        lane_group = lane // 16
        wave = tid // 64
        up_lane = (lane % 16) // 8
        if const_expr(W16):
            w_voff = fx.Int32(lane * 16 + wave * (KC * W16_BLOCK_BYTES))
            d_voff = fx.Int32(lane * 4 + wave * (KD * W16_D_BLOCK_BYTES))
        else:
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
        lut_regs = _rmem(fx.Uint32, 2, 2, _m_reps)
        # W16: [slot][m][gate / up]
        w_regs = _rmem(fx.Uint32, 4, 2, _m_reps, k_iters)
        if const_expr(W16):
            d_regs = _rmem(fx.Uint32, 1, 2, _m_reps, 2)
        else:
            d_regs = _rmem(fx.Uint32, 2, 2, _m_reps)

        def row_block16(m):
            return blk_n * (contiguous_n // 16) + m * 4

        def load_weights(slot, k_tile):
            if const_expr(W16):
                for m in range_constexpr(_m_reps):
                    rb = row_block16(m)
                    for key in range_constexpr(2):
                        w_regs[slot][m][key].store(
                            load_dwordx4(
                                w_buf,
                                w_voff,
                                fx.Int32(
                                    (rb * KC + k_tile) * W16_BLOCK_BYTES + key * UP16
                                ),
                            )
                        )
                    # One delta dword per key covers 4 K tiles: read at even tiles, the odd one copies it.
                    for key in range_constexpr(2):
                        if const_expr(slot == 1):
                            d_regs[1][m][key].store(d_regs[0][m][key].load())
                        else:
                            d_off = (rb * KD + k_tile // 4) * W16_D_BLOCK_BYTES
                            d_regs[0][m][key].store(
                                load_dword(d_buf, d_voff, fx.Int32(d_off + key * UPD16))
                            )
            else:
                kb0 = k_tile * KB_PER_TILE
                for m in range_constexpr(_m_reps):
                    rb = row_block16(m)
                    for ki in range_constexpr(k_iters):
                        w_regs[slot][m][ki].store(
                            load_dwordx4(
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

        def decode_weights(slot, parity, ki, tile=0):
            if const_expr(W16):
                # The table of K tile `tile`: byte tile % 4 of the dword; MMA (c, ki) takes word 2 ki + c.
                for m in range_constexpr(_m_reps):
                    if const_expr(ki % 2 == 0):
                        sel = fx.Uint32(tile % 4) * fx.Uint32(0x01010101)
                        for key in range_constexpr(2):
                            lo, hi = fp8_lut(d_regs[slot][m][key].load()[0], sel)
                            lut_regs[key][m].store(
                                Vec.from_elements([lo, hi], fx.Uint32)
                            )
                    for key in range_constexpr(2):
                        held = lut_regs[key][m].load()
                        raw = w_regs[slot][m][key].load()
                        for c in range_constexpr(2):
                            w_frag[key][None, m, (c, ki)].store(
                                fp4x8_to_fp8(raw[2 * ki + c], (held[0], held[1]))
                            )
            else:
                step_parity = ((parity * KB_PER_TILE + ki) // 2) % 2
                for m in range_constexpr(_m_reps):
                    if const_expr(ki % 2 == 0):
                        deltas = d_regs[slot][m].load()
                        luts = [
                            fp8_lut(deltas[p], lut_sel[step_parity]) for p in range(2)
                        ]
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
        if const_expr(W16):
            w_vmem_cnt = [4 * _m_reps, 2 * _m_reps]
        # 64 rows, two A slots: no global loads in a stage's first half (> 128 VGPRs: LLVM reverts it to source order).
        late_vmem = TILE_M == 64 and A_AHEAD == 2

        def hot_loop_scheduler(issue_a, has_next, n_w):
            valu = 0x002
            n_a = a_vmem_cnt * int(issue_a and (late_vmem or not W16))
            n_dswr = a_vmem_cnt * int(has_next)
            last0 = (k_iters - 1) * mfma_per_ki
            if const_expr(late_vmem):
                n_wq = min(n_w, _m_reps * k_iters)
                tail = last0 + mfma_per_ki // 2
                at = [last0 + i for i in range_constexpr(n_wq)]
                at += [tail + i for i in range_constexpr(n_w - n_wq)]
                at += [tail + i for i in range_constexpr(n_a)]
            else:
                at = [i for i in range_constexpr(n_a)]
                at += [last0 + i for i in range_constexpr(n_w)]
            vmem = [at.count(g) for g in range_constexpr(k_iters * mfma_per_ki)]
            rocdl.sched_dsrd(dsrd_per_ki)
            for ki in range_constexpr(k_iters):
                last = ki + 1 == k_iters
                valu_per_ki = valu_for(ki)
                for j in range_constexpr(mfma_per_ki):
                    rocdl.sched_mfma(1)
                    if const_expr(vmem[ki * mfma_per_ki + j] > 0):
                        rocdl.sched_vmem(vmem[ki * mfma_per_ki + j])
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

            def load_a():
                if const_expr(issue_a):
                    if const_expr(A_AHEAD == 2):
                        a_idx.copy(buf_cp_atom_r, ahead, a_cp_frag[read_i])
                    else:
                        a_idx.copy(buf_cp_atom_r, k_next, a_cp_frag[0])

            if const_expr(not late_vmem):
                load_a()
                if const_expr(W16):
                    # A(k + 1) first in the stage: its LDS write ends the stage (else the solver may issue it last).
                    rocdl.sched_barrier(0)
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
                if const_expr(ki + 1 == k_iters and late_vmem):
                    load_a()  # after the W loads: the VMEM groups take loads in program order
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
                decode_weights(write_i, write_i, 0, k_next)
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
            (
                fx.make_layout(((16, 4, 4), 4), ((0, 4, 16), 1))
                if W16
                else fx.make_layout(((16, (2, 2), 4), 4), ((0, (8, 4), 16), 1))
            ),
            fx.make_tile(64),
        )
        sg_thr = scale_copy.get_slice(tid).partition_S(scale_gate)
        su_thr = scale_copy.get_slice(tid).partition_S(scale_up)
        gate_scale = fx.make_fragment_like(sg_thr)
        up_scale = fx.make_fragment_like(su_thr)
        fx.copy(cp_atom_scale, sg_thr, gate_scale)
        fx.copy(cp_atom_scale, su_thr, up_scale)

        a_scale_tensor = _buffer_view(p_a_scale, fx.Float32, size=M)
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
            if W16:
                # Gate and up of a channel share a lane: no select / exchange.
                _ops = [o for o in _ops if o[0] not in ("send", "pick")]
            PT_EPI_COMP.setdefault(3 * _n + _s, []).extend(
                (op, _n, ch) for op, ch in _ops
            )
    PT_EPI_SWAP = {} if W16 else {3 * n + 1: n for n in range(4)}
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
    PT_G_WRITE, PT_G_READ, PT_G_STORE = {}, {}, {}
    G_ROW, G_AREA = 144, 16 * 144  # G128: LDS bytes of a token's parts, of a rep's 16 tokens
    if G128:
        # The two groups of a workgroup run the two N tiles of a 128-column group at once (their streams' items are
        # neighbours: _pt_tile); per 16-token rep n of the previous item: dequantization and SiLU (3n, 3n + 1), each
        # lane's |max| of its 4 values (3n + 1) into LDS (3n + 2: [rep][token][32 lanes of both groups]), read back two
        # steps on (3n + 4: the other group is a stage behind), the group's amax, scale and the FP8 dword (3n + 4),
        # the stores (3n + 5: the dword, the scale; none in the head's last step); T1: the group's count of the item
        # (gtid 0, after every wave's T0 wait; not accounted, as ccnt).
        PT_EPI_COMP = {}
        for _n in range(4):
            for _s, _ops in (
                (0, [("deq", 0), ("deq", 1), ("deq", 2), ("deq", 3), ("silu", 0), ("silu", 1)]),
                (1, [("silu", 2), ("silu", 3), ("gpart", None)]),
                (4, [("gscale", None), ("gq", 0)]),
            ):
                PT_EPI_COMP.setdefault(3 * _n + _s, []).extend((op, _n, ch) for op, ch in _ops)
        PT_EPI_STORE = {}
        PT_G_WRITE = {3 * n + 2: n for n in range(4)}
        # A token's 32 parts in a row of G_ROW bytes (padded: a b128 read of 16 tokens' rows hits every bank twice)
        PT_G_READ = {3 * n + 4: n for n in range(4)}
        PT_G_STORE = {3 * n + 5: n for n in range(4)}
        PT_META_LATE[-3] = PT_META_LATE.get(-3, []) + ["gcnt"]
        PT_META_LOADS["gcnt"] = 0
    elif QOUT:
        # T0: the previous item's count (wave 0) and a read of the group's pending block's count; T2: the verdict into
        # LDS, read in T3; T4 of the next item: the chunk count of the block quantized at an item's end (not
        # accounted: an issued one is waited for one step early).
        PT_META_LATE[-4] = PT_META_LATE.get(-4, []) + ["bcnt"]
        PT_META_PRE[-2] = PT_META_PRE.get(-2, []) + ["bslot"]
        PT_META_PRE[-1] = PT_META_PRE.get(-1, []) + ["bread"]
        PT_META_LOADS["bcnt"] = 2
        PT_META_LATE[4] = PT_META_LATE.get(4, []) + ["ccnt"]
        PT_META_LOADS["ccnt"] = 0

    assert (
        pt_chunk > 0 and pt_chunk & (pt_chunk - 1) == 0
    ), "PT_CHUNK must be a power of 2"

    def _pt_block(lb, xcd):
        return (
            (lb >> (pt_chunk.bit_length() - 1)) * (XCDS * pt_chunk)
            + xcd * pt_chunk
            + (lb & (pt_chunk - 1))
        )

    def _pt_tile(i):
        # G128: XCD-local item i -> (local block, N tile): block pairs of 2 NT items -- the first block's tiles, its
        # last tile (NT odd), the second block's last tile, then its other tiles -- so items 2m, 2m + 1 (the two
        # groups of a workgroup) are a 128-column group, or two lone last tiles
        pair, r = i // (2 * NT), i % (2 * NT)
        if const_expr(NT % 2 == 0):
            second = r >= NT
            return pair * 2 + second.select(fx.Int32(1), fx.Int32(0)), second.select(r - NT, r)
        first = r < NT
        lone2 = r == NT
        n = first.select(r, lone2.select(fx.Int32(NT - 1), r - (NT + 1)))
        return pair * 2 + first.select(fx.Int32(0), fx.Int32(1)), n

    def _pt_index(lb, n):
        # G128: the inverse of _pt_tile
        if const_expr(NT % 2 == 0):
            return (lb >> 1) * (2 * NT) + (lb & 1) * NT + n
        odd = (lb & 1) == 1
        r = odd.select((n == NT - 1).select(fx.Int32(NT), n + (NT + 1)), n)
        return (lb >> 1) * (2 * NT) + r

    def _pt_next(lb, n, last=None):
        if const_expr(G128):
            # (a phantom: the XCD's last item again -- its blocks past the valid ones hold no expert)
            i = _pt_index(lb, n) + PT_SPX
            return _pt_tile((i > last).select(last, i))
        n2 = n + PT_SPX % NT
        wrap = n2 >= NT
        return (
            lb + PT_SPX // NT + wrap.select(fx.Int32(1), fx.Int32(0)),
            wrap.select(n2 - NT, n2),
        )

    def _pt_items(n_blocks, xcd, q):
        # G128: the group stream q's items on XCD xcd (its chunks of pt_chunk sorted blocks) -- both groups the even
        # stream's count (the odd stream's extra item, past the XCD's items: a phantom, stores dropped) -- whether this
        # stream's last item is that phantom, the XCD's last item.
        per = pt_chunk * XCDS
        full = n_blocks // per
        part = n_blocks - full * per - xcd * pt_chunk
        part = (part < 0).select(fx.Int32(0), part)
        part = (part > pt_chunk).select(fx.Int32(pt_chunk), part)
        xcd_items = (full * pt_chunk + part) * NT
        q0 = q - (q & 1)
        n_items = (xcd_items > q0).select((xcd_items - q0 + (PT_SPX - 1)) // PT_SPX, fx.Int32(0))
        return n_items, q + (n_items - 1) * PT_SPX >= xcd_items, xcd_items - 1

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
        p_cnt=None,
        p_land=None,
        hs_lds=None,
        p_err=None,
        limit=None,
        g_phantom=None,
        g_last=None,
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
        ids_buf = _buffer_view(p_sorted_ids, fx.Int32, fx.Int64(task_num) * (BM * 4))
        eid_buf = _buffer_view(p_sorted_expert_ids, fx.Int32, fx.Int64(task_num) * 4)
        gather_ids_voff = [
            fx.Int32((a_lane_row + _thrs_m * j) * 4) for j in range(A_PASSES)
        ]
        all_ids_voff = [fx.Int32(lane * 4)]
        bcast_addr = [fx.Int32((lane % 16 + 16 * n) * 4) for n in range(BM // 16)]
        zero_voff = fx.Int32(0)
        a_bufs = [a_base, a_base + a_lds_size]
        a_r2s = fx.make_tiled_copy(
            uni_cp_atom, g2r_tv_layout, fx.make_tile(_thrs_m, TILE_K)
        )
        a_lds_w = [
            a_r2s.get_slice(gtid).partition_D(_lds_view(p, TILE_M)) for p in a_bufs
        ]
        a_stage_r2s = [a_r2s.get_slice(gtid).retile(frag) for frag in a_stage]
        a_lds_r = [
            fx.make_tiled_copy_B(uni_cp_atom, tiled_mma)
            .get_slice(gtid)
            .partition_S(_lds_view(p, TILE_M, read=True))
            for p in a_bufs
        ]
        a_frag = tiled_mma.make_fragment_B(_lds_view(a_bufs[0], TILE_M))
        a_frag_retile = (
            fx.make_tiled_copy_B(uni_cp_atom, tiled_mma).get_slice(gtid).retile(a_frag)
        )

        # Decoded weights per [set][p]: tile k's block 0 in set k % 2 (decoded a stage ahead), block 1 in set 0.
        w_frags, c_even, c_odd = _mma_frags(
            tiled_mma, arg_p_input, contiguous_n, TILE_M, 2, (1, contiguous_n)
        )

        num_tiles = K // TILE_K
        _m_reps = fx.size(fx.get_shape(c_even)[1]).to_py_value()
        _n_reps = fx.size(fx.get_shape(c_even)[2]).to_py_value()
        k_iters = KB_PER_TILE
        assert _m_reps == 1, "PERSIST: one 16-row gate / up block per wave (BN 128)"

        row_pair = lane % 8
        up_lane = (lane % 16) // 8
        if const_expr(W16):
            w_voff = fx.Int32(lane * 16 + wave * (KC * W16_BLOCK_BYTES))
            d_voff = fx.Int32(lane * 4 + wave * (KD * W16_D_BLOCK_BYTES))
        else:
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
        lut_regs = _rmem(fx.Uint32, 2, 2)
        # W16: [slot][gate / up]
        w_regs = _rmem(fx.Uint32, 4, PT_W_SLOTS, k_iters)
        if const_expr(W16):
            # [loaded, in use][gate / up]: tiles 4j + 1..3 decode with dword j while dword j + 1 loads.
            d_regs = _rmem(fx.Uint32, 1, 2, 2)
        else:
            d_regs = _rmem(fx.Uint32, 2, PT_W_SLOTS)

        def load_a_g2r(slot, k_off, voff, packet):
            for j in range_constexpr(A_PASSES):
                a_stage[slot][None, j, 0].store(
                    packet.load(voffset_bytes=voff[j], soffset_bytes=k_off)
                )

        def load_w_g2r(slot, w_base, d_base, k_tile, wb, db):
            if const_expr(W16):
                for key in range_constexpr(2):
                    w_off = w_base + key * UP16 + k_tile * W16_BLOCK_BYTES
                    w_regs[slot][key].store(load_dwordx4(wb, w_voff, w_off))
                # Slot k % 4 (as K tile k % 4): slot 0 starts a delta dword's 4 tiles.
                if const_expr(slot == 0):
                    for key in range_constexpr(2):
                        d_off = d_base + key * UPD16 + (k_tile // 4) * W16_D_BLOCK_BYTES
                        d_regs[0][key].store(load_dword(db, d_voff, d_off))
            else:
                kb0 = k_tile * KB_PER_TILE
                for ki in range_constexpr(k_iters):
                    w_regs[slot][ki].store(
                        load_dwordx4(
                            wb,
                            w_voff,
                            w_base
                            + (kb0 + ki - ki % 2) * W_BLOCK_BYTES
                            + (ki % 2) * 128,
                        )
                    )
                if const_expr(slot % 2 == 0):
                    d_regs[slot].store(
                        load_dwordx2(db, d_voff, d_base + (kb0 // 4) * D_BLOCK_BYTES)
                    )

        def delta16(slot, p):
            # Slot 0's table reads the dword just loaded and keeps it for slots 1-3.
            if const_expr(slot == 0):
                d_regs[1][p].store(d_regs[0][p].load())
            return d_regs[1][p].load()[0]

        def table16(slot, p):
            return fp8_lut(delta16(slot, p), fx.Uint32(slot * 0x01010101))

        def decode_w(slot, ki):
            if const_expr(W16):
                if const_expr(ki % 2 == 0):
                    for p in range_constexpr(2):
                        lo, hi = table16(slot, p)
                        lut_regs[p].store(Vec.from_elements([lo, hi], fx.Uint32))
                for p in range_constexpr(2):
                    held = lut_regs[p].load()
                    raw = w_regs[slot][p].load()
                    for c in range_constexpr(2):
                        w_frags[0][p][None, 0, (c, ki)].store(
                            fp4x8_to_fp8(raw[2 * ki + c], (held[0], held[1]))
                        )
            else:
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
                        if const_expr(W16):
                            lo, hi = table16(slot, p)
                        else:
                            deltas = d_regs[slot - slot % 2].load()
                            lo, hi = fp8_lut(deltas[p], lut_sel[slot % 2])
                        lut_regs[p].store(Vec.from_elements([lo, hi], fx.Uint32))

                    units.append((lut, 4))
            for p in range_constexpr(2):
                for c in range_constexpr(2):

                    def word(p=p, c=c):
                        # MMA (c, ki): W16 key p's word 2 ki + c, else pair row p's word of half ki.
                        if const_expr(W16):
                            return fx.Uint32(w_regs[slot][p].load()[2 * ki + c])
                        return fx.Uint32(w_regs[slot][ki].load()[2 * p + c])

                    def even(p=p, c=c):
                        held = lut_regs[p].load()
                        raw = word(p, c)
                        half[(p, c)] = ((raw << 4) & sign) | _perm(
                            held[1], held[0], raw & mag
                        )

                    def odd(p=p, c=c):
                        held = lut_regs[p].load()
                        raw = word(p, c)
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
                + 2 * int(G128 and k in PT_G_STORE)
                + sum(PT_META_LOADS[m] for m in PT_META_LATE.get(k, []))
                + sum(PT_META_LOADS[m] for m in PT_META_LATE.get(k - num_tiles, []))
                for k in range(num_tiles)
            },
            pt_ahead,
            W16,
        )
        assert num_tiles >= PT_HEAD + PT_UNROLL and max(PT_EPI_STORE or PT_G_STORE) < PT_HEAD
        assert max(PT_META_LATE) < PT_HEAD - 1
        assert all(
            vmcnt[k] == vmcnt[PT_HEAD + (k - PT_HEAD) % PT_UNROLL]
            for k in range(PT_HEAD, num_tiles - PT_UNROLL)
        ), "loop-body vmcnt budgets must repeat every PT_UNROLL tiles"

        oob = M * (TOPK * I * 2)  # out: BF16 [M, TOPK, I]
        if const_expr(QOUT > 0):
            oob = task_num * (BM * I * 2)  # out: BF16 [task_num * 64, I] by sorted row
        as_buf = _buffer_view(p_a_scale, fx.Float32, size=M)
        sc_regs = _rmem(fx.Float32, 4, 2)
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

        def gather_voff(ids):
            # A gather offsets of an item's rows; a padding row (token >= M) reads past the activations: 0.
            return [
                fx.Int32((ids[j] & 0xFFFFFF) * K + a_lane_k) for j in range(A_PASSES)
            ]

        def epi_row(sid, n=None, block=None):
            token = sid & 0xFFFFFF
            slot = (sid >> 24) & 0xFF
            row = (token * TOPK + slot) * (I * 2) + chan_lane * 2
            if const_expr(QOUT > 0):
                row = (block * BM + 16 * n + lane % 16) * (I * 2) + chan_lane * 2
            # Padding rows (token >= M) store past the buffer end, where the range check drops them.
            return fx.Int32((token < M).select(row, oob))

        def epi_swap(ep, n):
            for kk in range_constexpr(4):
                send = ep[("send", n, kk)].bitcast(fx.Int32)
                ep[("got", n, kk)] = _bpermute(partner, send).bitcast(fx.Float32)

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
                        if const_expr(W16):
                            g0 = c_prev[0][None, 0, n].load()[ch]
                            u0 = c_prev[1][None, 0, n].load()[ch]
                        else:
                            g0, u0 = ep[("g0", n, ch)], ep[("u0", n, ch)]
                        ep[("g", n, ch)], ep[("u", n, ch)] = swiglu_clamp(
                            g0 * sg[ch] * ep["a_sc"][n],
                            u0 * su[ch] * ep["a_sc"][n],
                            SWIGLU_LIMIT,
                        )

                    # 4 v_mul (+ v_min, v_med3 with the SwiGLU limit)
                    units.append((deq, 6 if SWIGLU_LIMIT > 0 else 4))
                elif const_expr(op == "gpart"):

                    def gpart(n=n):
                        # G128: the lane's |max| of rep n's 4 BF16 values
                        vals = []
                        for i in range_constexpr(2):
                            w = fx.Uint32(ep[("w", n, i)])
                            vals += [(w << 16).bitcast(fx.Float32), (w & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32)]
                        m = abs(vals[0])
                        for v in vals[1:]:
                            m = fx.maxnumf(m, abs(v))
                        ep[("gm", n)] = m

                    units.append((gpart, 6))
                elif const_expr(op == "gscale"):

                    def gscale(n=n):
                        # G128: the token's amax over this group's 16 lanes and (a 128-column group) the other
                        # group's, its scale and reciprocal
                        parts = ep[("gp", n)]
                        m = [None, None]
                        for g_ in range_constexpr(2):
                            m[g_] = parts[16 * g_]
                            for v in parts[16 * g_ + 1 : 16 * g_ + 16]:
                                m[g_] = fx.maxnumf(m[g_], v)
                        amax = ep["g_lone"].select(ep["g_g0"].select(m[0], m[1]), fx.maxnumf(m[0], m[1]))
                        scale = amax / 240.0
                        scale = (scale == 0.0).select(fx.Float32(1.0), scale)
                        ep[("q", n)] = (scale, fx.minnumf(1.0 / scale, fx.Float32(G128_CLAMP)))

                    units.append((gscale, 28))
                elif const_expr(op == "gq"):

                    def gq(n=n):
                        # G128: the FP8 dword of rep n's 4 values
                        ep[("fq", n)] = _fp8_dword([ep[("w", n, 0)], ep[("w", n, 1)]], ep[("q", n)][1])

                    units.append((gq, 15))
                else:

                    def silu(n=n, ch=ch):
                        ep[("o", n, ch)] = _silu_mul(ep[("g", n, ch)], ep[("u", n, ch)])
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
                SYS if QOUT else 0,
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
            if const_expr(W16):
                return (
                    fx.Int32(rb * KC * W16_BLOCK_BYTES),
                    fx.Int32(rb * KD * W16_D_BLOCK_BYTES),
                )
            return fx.Int32(rb * KB * W_BLOCK_BYTES), fx.Int32(rb * KQ * D_BLOCK_BYTES)

        if const_expr(G128):
            lb0, n0 = _pt_tile((q > g_last).select(g_last, q))
        else:
            lb0 = q // NT
            n0 = q - lb0 * NT
        b0 = _pt_block(lb0, xcd)
        has1 = n_items > 1
        lb1, n1 = _pt_next(lb0, n0, g_last)
        lb1, n1 = has1.select(lb1, lb0), has1.select(n1, n0)
        b1 = _pt_block(lb1, xcd)
        e0 = _uniform(load_expert(b0))
        e1 = _uniform(load_expert(b1))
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

        def requant_block(blk, count=True):
            # QOUT: this group's quantization of sorted block blk (wave w: rows 16 w .. 16 w + 15), then (count) each
            # wave's count in the block's chunk counter once its stores are complete.
            scr = _rsrc(_address(p_output), task_num * (BM * I * 2))
            land = _rsrc(_address(p_land), task_num * (BM * QOUT))
            raws = [_requant_load(scr, blk * BM + 16 * wave + 8 * half, lane, I) for half in range(2)]
            for half in range_constexpr(2):
                _requant_rows(raws[half], land, blk * BM + 16 * wave + 8 * half, lane, I, QOUT)
            if const_expr(count):
                rocdl.s_waitcnt(vmcnt=0)
                chunk_count(blk, lane == 0)

        def chunk_count(blk, live):
            _when(live, lambda: atomic_add_global_at(cnt0 + fx.Int64((blk // COUNT) * 4), 1))

        def bcount_at(blk):
            return (QOFF + blk) * 4

        def wait_requant(blk):
            # QOUT: until block blk's NT counts are in (other groups' items: they never wait for this one), at most
            # limit (none once err is set; then ERR_ENTRY in err: its rows quantized as they are), then its
            # quantization.
            cnt = _rsrc(_address(p_cnt), (QOFF + task_num) * 4)
            failed = fx.Int32(_load(_rsrc(_address(p_err), 4), 0, 0, 1, aux=SYS)[0]) != 0

            def pending():
                seen = fx.Int32(_load(cnt, bcount_at(blk), 0, 1, aux=SYS)[0])
                return seen != NT

            late = _spin(pending, failed.select(fx.Int32(0), limit))
            _when(late & (gtid == 0), lambda: atomic_or_global_at(_address(p_err), ERR_ENTRY))
            requant_block(blk)

        def item_meta(meta, ids_epi, b_cur, b_nxt, b_nxt2, b_prev=None, live=None, pend=None, cpend=None):
            def rows(h):
                for n in range_constexpr(2 * h, 2 * h + 2):
                    meta[("st", n)] = _pin(epi_row(ids_epi[n], n, b_cur))

            def bcnt():
                # QOUT: the previous item's count in its block's counter (its stores are complete by now), then the
                # count of the group's pending block (read in T2).
                _when(live & (gtid == 0), lambda: atomic_add_global_at(cnt0 + fx.Int64(bcount_at(b_prev)), 1))
                cnt = _rsrc(_address(p_cnt), (QOFF + task_num) * 4)
                meta["pc"] = fx.Int32(_load(cnt, (pend >= 0).select(bcount_at(pend), fx.Int32(0)), 0, 1, aux=SYS)[0])

            def ccnt():
                # QOUT: each wave's chunk count of the block it quantized at the previous item's end (its stores are
                # complete: this step waited for loads issued after them)
                chunk_count(cpend, (lane == 0) & (cpend >= 0))

            def bslot():
                ready = (pend >= 0) & (meta["pc"] == NT)
                _when(gtid == 0, lambda: _lds_put(hs_lds + group * 4, ready.select(pend, fx.Int32(-1))))

            def bread():
                meta["rq"] = _uniform(_lds_word(hs_lds + group * 4))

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

            def bcast_ids():
                for n in range_constexpr(_n_reps):
                    ids_epi[n] = _bpermute(bcast_addr[n], meta["ids_all"])

            def bcast_asc():
                for n in range_constexpr(_n_reps):
                    meta[("asc", n)] = _bpermute(
                        bcast_addr[n], meta["asc_all"]
                    ).bitcast(fx.Float32)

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
                "bcnt": bcnt,
                "bslot": bslot,
                "ccnt": ccnt,
                "bread": bread,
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
        if const_expr(G128):
            cnt0 = _address(p_cnt)
            # Lane offsets: its part into LDS (rep area of 2 KiB: token lane % 16 x 32 parts, part 16 group + 4 wave +
            # lane // 16), the token's 32 parts read back; FP8 bytes of rep 0 in a landing block; the token's scale
            # (wave 0, lanes 0-15).
            g_tok = lane % 16
            g_lds_w = hs_lds + g_tok * G_ROW + (group * 16 + wave * 4 + lane // 16) * 4
            g_lds_r = hs_lds + g_tok * G_ROW
            GBLK = BM * QOUT
            g_voff = fx.Int32(g_tok * I + chan_lane)
            g_svoff = ((wave == 0) & (lane < 16)).select(fx.Int32(g_tok * 8), fx.Int32(_DROP))
            # The previous item's block
            init += [b0]
        elif const_expr(QOUT > 0):
            cnt0 = _address(p_cnt)
            # The previous item's block; the group's pending block to quantize; the block quantized at the previous
            # item's end, its chunk count due (-1: none).
            init += [b0, fx.Int32(-1), fx.Int32(-1)]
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
            b_prev = fx.Int32(st[o + 8]) if QOUT > 0 else None
            pend = _uniform(fx.Int32(st[o + 9])) if QOUT > 0 and not G128 else None
            cpend = _uniform(fx.Int32(st[o + 10])) if QOUT > 0 and not G128 else None
            jj = fx.Int32(j)
            has_next = jj + 1 < n_items
            has_next2 = jj + 2 < n_items
            lb_nxt2, n_nxt2 = _pt_next(lb_nxt, n_nxt, g_last)
            lb_nxt2 = has_next2.select(lb_nxt2, lb_nxt)
            n_nxt2 = has_next2.select(n_nxt2, n_nxt)
            b_nxt2 = _pt_block(lb_nxt2, xcd)
            ids_epi = [None] * _n_reps
            # Before the first item there is nothing to store: a 0-byte view drops the stores.
            out_buf = _buffer_view(
                p_output, fx.BFloat16, (jj > 0).select(fx.Int64(oob), fx.Int64(0))
            )
            meta = {}
            meta_fn = item_meta(meta, ids_epi, b_cur, b_nxt, b_nxt2, b_prev, jj > 0, pend, cpend)
            if const_expr(G128):
                # The previous item's FP8 and (group 0 of a 128-column group; each group of a lone last tile) its
                # scales into its landing block; before the first item: nothing.
                g_live = jj > 0
                g_lone = (n_prev == NT - 1) if NT % 2 else (n_prev < 0)
                g_g0 = group == 0
                g_blk = _address(p_land) + fx.Int64(b_prev) * GBLK
                g_rs = [
                    _rsrc(g_blk, g_live.select(fx.Int64(GBLK), fx.Int64(0))),
                    _rsrc(g_blk, (g_live & (g_g0 | g_lone)).select(fx.Int64(GBLK), fx.Int64(0))),
                ]
                ep["g_lone"], ep["g_g0"] = g_lone, g_g0

                def g_write(n, ep=ep):
                    _lds_put(g_lds_w + n * G_AREA, ep[("gm", n)].bitcast(fx.Int32))
                    rocdl.s_waitcnt(lgkmcnt=0)  # the part in before this stage's barrier

                def g_read(n, ep=ep):
                    ep[("gp", n)] = [v for i in range(8) for v in _lds_f32x4(g_lds_r + n * G_AREA + 16 * i)]

                def g_store(n, ep=ep, g_rs=g_rs, n_prev=n_prev):
                    _store_at(g_rs[0], ep[("fq", n)], g_voff, fx.Int32(16 * n * I) + n_prev * (BN // 2))
                    srow = BM * I + 128 * (n % 2) + 4 * (n // 2)
                    _store_at(g_rs[1], ep[("q", n)][0], g_svoff, fx.Int32(srow) + (n_prev >> 1) * (BM * 4))

                def gcnt(g_live=g_live, b_prev=b_prev):
                    # the group's count of the previous item (every wave's stores complete: their T0 waits)
                    _when(
                        g_live & (gtid == 0),
                        lambda: atomic_add_global_at(cnt0 + fx.Int64((b_prev // COUNT) * 4), 1),
                    )

                meta_fn["gcnt"] = gcnt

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
                if const_expr(G128):
                    post = functools.partial(g_store, PT_G_STORE[k]) if k in PT_G_STORE else None
                    if const_expr(k in PT_G_WRITE):
                        pre = functools.partial(g_write, PT_G_WRITE[k])
                    if const_expr(k in PT_G_READ):
                        pre = functools.partial(g_read, PT_G_READ[k])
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
                _uniform(meta["e_raw2"]),
                b_nxt,
                n_nxt,
                lb_nxt2,
                b_nxt2,
                n_nxt2,
                n_cur,
            ]
            if const_expr(G128):
                nstate += [b_cur]
            elif const_expr(QOUT > 0):
                # The pending block, all counted: quantized (its chunk count in the next item's T4). The previous item's
                # block becomes pending when this group ran its last N tile (the rare one still pending then: waited
                # for and quantized first).
                rq = meta["rq"]
                _when(rq >= 0, lambda: requant_block(rq, False))
                left = (rq >= 0).select(fx.Int32(-1), pend)
                mine = (jj > 0) & (n_prev == NT - 1)
                _when(mine & (left >= 0), lambda: wait_requant(left))
                nstate += [b_cur, mine.select(b_prev, left), rq]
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
        out_last = _buffer_view(p_output, fx.BFloat16, fx.Int64(oob))
        for n in range_constexpr(_n_reps):
            if const_expr(W16):
                for unit, _ in epi_units(
                    ep,
                    [("deq", n, ch) for ch in range(4)]
                    + [("silu", n, ch) for ch in range(4)],
                ):
                    unit()
            else:
                epi_units(ep, [("send", n, None)])[0][0]()
                epi_swap(ep, n)
                for unit, _ in epi_units(
                    ep,
                    [("pick", n, None)]
                    + [("deq", n, ch) for ch in range(4)]
                    + [("silu", n, ch) for ch in range(4)],
                ):
                    unit()
            if const_expr(not G128):
                epi_store(ep, out_last, n_last, n)
        if const_expr(G128):
            # The last item (both groups at once: as many items, a phantom's stores dropped), rep by rep through the
            # LDS parts, then the group's count.
            b_last = fx.Int32(results[o + 2 * _n_reps + 8])
            live = g_phantom == 0
            ep["g_lone"] = (n_last == NT - 1) if NT % 2 else (n_last < 0)
            ep["g_g0"] = group == 0
            g_blk = _address(p_land) + fx.Int64(b_last) * GBLK
            g_last = [
                _rsrc(g_blk, live.select(fx.Int64(GBLK), fx.Int64(0))),
                _rsrc(g_blk, (live & (ep["g_g0"] | ep["g_lone"])).select(fx.Int64(GBLK), fx.Int64(0))),
            ]
            for n in range_constexpr(_n_reps):
                epi_units(ep, [("gpart", n, None)])[0][0]()
                _lds_put(g_lds_w + n * G_AREA, ep[("gm", n)].bitcast(fx.Int32))
                rocdl.s_waitcnt(lgkmcnt=0)
                gpu.barrier()
                ep[("gp", n)] = [v for i in range(8) for v in _lds_f32x4(g_lds_r + n * G_AREA + 16 * i)]
                rocdl.s_waitcnt(lgkmcnt=0)
                for unit, _ in epi_units(ep, [("gscale", n, None), ("gq", n, 0)]):
                    unit()
                _store_at(g_last[0], ep[("fq", n)], g_voff, fx.Int32(16 * n * I) + n_last * (BN // 2))
                srow = BM * I + 128 * (n % 2) + 4 * (n // 2)
                _store_at(g_last[1], ep[("q", n)][0], g_svoff, fx.Int32(srow) + (n_last >> 1) * (BM * 4))
            rocdl.s_waitcnt(vmcnt=0)
            gpu.barrier()
            _when(live & (gtid == 0), lambda: atomic_add_global_at(cnt0 + fx.Int64((b_last // COUNT) * 4), 1))
        elif const_expr(QOUT > 0):
            # The last item counted (every wave's stores complete), then the pending block and the last item's when this
            # group ran its block's last N tile: each quantized once all its counts are in.
            b_last = fx.Int32(results[o + 2 * _n_reps + 8])
            left = _uniform(fx.Int32(results[o + 2 * _n_reps + 9]))
            rocdl.s_waitcnt(vmcnt=0)
            cp = _uniform(fx.Int32(results[o + 2 * _n_reps + 10]))
            chunk_count(cp, (lane == 0) & (cp >= 0))
            gpu.barrier()
            _when(gtid == 0, lambda: atomic_add_global_at(cnt0 + fx.Int64(bcount_at(b_last)), 1))
            _when(left >= 0, lambda: wait_requant(left))
            _when(n_last == NT - 1, lambda: wait_requant(b_last))

    PT_LDS_GROUP = 2 * a_lds_size  # one group's A ping + pong

    @fx.struct
    class PTBuffers:
        a: fx.Array[fp8, 2 * PT_LDS_GROUP, 16]

    @fx.union
    class PTStorage:
        sorted_lds: fx.Array[fx.Int32, 2 * BM, 16]
        gemm: PTBuffers

    @fx.struct
    class PTBuffersQ:
        a: fx.Array[fp8, 2 * PT_LDS_GROUP, 16]
        # QOUT: one int32 per group (the verdict of its last count); G128: per group 16 tokens x 16 lanes' parts
        hs: fx.Array[fx.Int32, G_AREA if G128 else 4, 16]

    @fx.union
    class PTStorageQ:
        sorted_lds: fx.Array[fx.Int32, 2 * BM, 16]
        gemm: PTBuffersQ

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

    @flyc.kernel(
        name=swiglu_kernel_name("a8w4_gateup_prefill_pt_cnt_g128" if G128 else "a8w4_gateup_prefill_pt_cnt_q", SWIGLU_LIMIT)
    )
    def a8w4_gateup_prefill_pt_q(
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
        p_land: fx.Pointer,
        p_err: fx.Pointer,
        M: fx.Int32,
        task_num: fx.Int32,
        limit: fx.Int32,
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
        g_extra = ()
        if const_expr(G128):
            n_items, g_ph, g_last = _pt_items(n_blocks, xcd, q)
            g_extra = (g_ph.select(fx.Int32(1), fx.Int32(0)), g_last)
        if n_items > 0:
            in_ptr = fx.recast_iter(fp8, fxh._as_ptr(p_input))
            arg_p_input = fx.make_view(in_ptr, fx.make_layout((M, K), (K, 1)))
            lds = fx.SharedAllocator().allocate(PTStorageQ)
            lds.sorted_lds = lds.sorted_lds.peek()
            lds.gemm = lds.gemm.peek()
            hs_lds = fx.Int32(fx.ptrtoint(lds.gemm.hs.ptr))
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
                p_sorted_weights,
                p_land,
                hs_lds,
                p_err,
                limit,
                *g_extra,
            )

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
                if const_expr(not W16):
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

    if PERSIST:
        return launcher(
            a8w4_gateup_prefill_pt_q if QOUT else a8w4_gateup_prefill_pt,
            lambda a: (PT_WGS, 1, 1),
            (512, 1, 1),
            attrs={"rocdl.waves_per_eu": 2},
            packed_fp32=False,
        )
    per = XCDS * XCD_CHUNK

    def grid(a):
        blocks = sorted_blocks(a["M"], a["task_num"], TOPK, E)
        if XCD_CHUNK > 0:
            return ((blocks + (per - 1)) // per * (XCDS * CHUNK), 1, 1)
        return (NUM_N_BLOCKS, blocks, 1)

    return launcher(
        a8w4_gateup_prefill,
        grid,
        (256, 1, 1),
        extra=("task_num",),
        attrs={"rocdl.waves_per_eu": WAVES_PER_EU},
    )


A_TWO_PASS_MIN_K = 512


def _thr_mma_w16(wave_m):
    # FP8 16x16x32 MFMAs over K tiles of 128: lane group g takes K 32g + 8c + (0..7) for MMA c (the 16-byte layout).
    atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, fx.Float8E4M3FNUZ))
    k_perm = fx.make_layout((8, 4, 4), (1, 32, 8))
    tiled = fx.make_tiled_mma(
        atom, fx.make_layout((wave_m, 1, 1), (1, wave_m, 0)), (None, None, k_perm)
    )
    return tiled.get_slice(fx.thread_idx.x)


def compile_a8w4_gemm2(
    *,
    N,
    K,
    TOPK,
    BLOCK_TILE_SIZE_M=64,
    E,
    XCD_CHUNK=0,
    TP,
    XCDS=XCDS,
    W16=False,
    SHARED_C=False,
    Q16=0,
):
    """Prefill Down launcher with TP's (a DownTP) streamed cross-rank sum. N = H (% 256), K = I (% 64, zero-padded
    weights), BLOCK_TILE_SIZE_M % 64 == 0 with BLOCK_TILE_SIZE_M * K <= 64 KiB. Launch arguments: x FP8 [M, TOPK, K],
    w / w_delta (A8W4 layout), routes BF16 [task_num * BM, N] by sorted row, sorted_ids, sorted_weights,
    sorted_expert_ids, num_valid_ids, w_scale f32 [E, N], x_scale f32 [M, TOPK], loc int32 [M, TP.TOPK] (the sorted row
    of each valid route; other entries kept), M, out, ctr, tab, epoch, err, rank, tpq, limit, task_num,
    stream. XCDS: the device's XCDs (workgroup L runs on XCD L % XCDS). W16: w / w_delta in the 16-byte layout
    (K % 128 == 0, K <= A_TWO_PASS_MIN_K). SHARED_C (kernels.md 3.6): each column block's compute workgroups past
    pad(task_num) are C_s tasks, ceil(M / BM) of them (padded likewise): shared block j computes token rows j * BM ..
    of the folded shared Down from x rows M * TOPK + t (FP8, K zero-padded) with x_scale[M * TOPK + t] (the shared
    weight included) and B = w_scale's rows past E (row E: the column factors, then the FP8 weight in
    weights.shared_w2_c's order of the layout, read straight), into routes row pad(task_num) * BM + t. A block computes
    BM / 2 rows when its row BM / 2 is padding; Q16: BM / 4 when its row BM / 4 is."""
    BM, NSPLIT = BLOCK_TILE_SIZE_M, TP.NSPLIT
    # Compute workgroups per stage: whole XCD chunks (the stage bases stay multiples of the XCD count).
    per = XCDS * max(XCD_CHUNK, 1)
    assert not SHARED_C or not TP.XS, (SHARED_C, TP.XS)
    # C_s: 16-byte FP8 weight loads per lane and K step (W16: 128 K, else 64 K).
    CS_LOADS = 2 if W16 else 1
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
    one_pass = K <= A_TWO_PASS_MIN_K or BM * K <= 32 * 1024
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
    # MMA K steps (BK values each): W16 steps 128-K blocks, one 16-byte weight load per lane each.
    NK, BK = KB, 64
    if W16:
        assert (
            K % 128 == 0 and one_pass
        ), f"the 16-byte layout's Down needs K % 128 == 0, K={K}"
        NK, BK, KQ = K // 128, 128, delta_dwords_w16(K)
        D_BYTES = delta_bytes_w16(N, K)
    fp8 = fx.Float8E4M3FNUZ
    flyobj = fxh.FlyObjCache()
    XS = TP.XS
    STORE_AUX = TP.ROUTE_AUX
    # Block n+1's loads in issue order (each delta dword before the weights it decodes, channel factors last), spread
    # over block n's steps.
    LOAD_ORDER = []
    for kb in range(NK):
        if kb % 4 == 0:
            LOAD_ORDER.append(("d", kb // 4))
        LOAD_ORDER.append(("w", kb))
    LOAD_ORDER.append(("s", 0))
    LOAD_AT = [
        LOAD_ORDER[k * len(LOAD_ORDER) // NK : (k + 1) * len(LOAD_ORDER) // NK]
        for k in range(NK)
    ]
    # K >= 512: block n-1's epilogue tiles ride in block n's steps (EPI_AT), its BF16 tile's LDS write in step WRITE_AT.
    LATE_EPILOGUE = K >= 512
    EPI_AT = {
        bm: [
            [t for t in range(bm // 16) if t * NK // (bm // 16) == k] for k in range(NK)
        ]
        for bm in (BM, BM // 2) + ((BM // 4,) if Q16 else ())
    }
    WRITE_AT = {
        bm: min(NK - 1, 1 + max([k for k in range(NK) if at[k]], default=-1))
        for bm, at in EPI_AT.items()
    }
    # VALU ops of one K step's decode / one epilogue tile (row scale, RTA, v_perm): the sched_group_barrier shares.
    DECODE_VALU = 36 if W16 else 20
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

    @flyc.kernel(
        name=TP.down_name("prefill", BLOCK_TILE_SIZE_M) + ("_sc" if SHARED_C else "")
    )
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
        if const_expr(SHARED_C):
            s_pad = ((M + (BM - 1)) // BM + (per - 1)) // per * per
            sj = e_idx - (task_pad - s_pad)
            shared = (role == 0) & (sj >= 0) & (sj * BM < M)

        @fx.union
        class SharedStorage:
            A: fx.Array[fp8, BM * max(A_COLS)]
            C: fx.Array[fx.BFloat16, 2 * BM * 64]

        if const_expr(SHARED_C):
            lds_sc = fx.SharedAllocator().allocate(SharedStorage)  # one allocator per kernel

        def c_task(cs):
            # cs: a C_s task (shared block sj); IR objects are not shared between the two tasks' regions.
            flyobj.clear_all()
            la = min(CS_AHEAD_8B, NK - 1) if cs and not W16 else 0
            if const_expr(cs):
                arg_p_input = fxh.view_as_torch_tensor(
                    fxh._as_ptr(p_input, fp8)
                    + (fx.Int64(M) * TOPK + fx.Int64(sj * BM)) * K,
                    (BM, 1, K),
                )
            else:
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
            if const_expr(cs):
                expert_id = fx.Int32(E)
                w_buf = fx.rocdl.make_buffer_tensor(
                    fx.make_view(
                        fx.recast_iter(fx.Uint8, fxh._as_ptr(p_w_scale))
                        + fx.Int64((E + 1) * N * 4),
                        fx.make_layout(N * K, 1),
                    ),
                    max_size=False,
                    num_records_bytes=N * K,
                )
                d_buf = None
            else:
                expert_id = fxh.view_as_torch_tensor(
                    p_sorted_expert_ids, (1,), fx.Int32
                )[e_idx]
                w_buf = expert_bytes(p_weight, expert_id, W_BYTES)
                d_buf = expert_bytes(p_w_delta, expert_id, D_BYTES)
            arg_p_output = fx.rocdl.make_buffer_tensor(arg_p_output, max_size=False)

            BLOCK_N = 64
            BLOCK_K = BK
            swz = fx.SwizzleType.get(3, 4, 3)

            if const_expr(SHARED_C):
                lds = lds_sc
            else:
                lds = fx.SharedAllocator().allocate(SharedStorage)

            def lds_A(cols):
                return lds.A.peek().view(
                    fx.make_composed_layout(fx.static(swz), fxh.torch_layout(BM, cols))
                )

            ldsA0 = lds_A(A_COLS[0])

            arg_p_input = fx.rocdl.make_buffer_tensor(
                arg_p_input,
                max_size=False,
                num_records_bytes=(
                    fx.Int64(M - sj * BM) * K if cs else fx.Int64(M) * (TOPK * K)
                ),
            )
            cp_atom = flyobj.get_buffer_copy_atom(arg_p_input.dtype, 128)

            def flatten_A(x):
                x = fx.select(x, [1, 0])
                return fx.group(x, 0, -1)

            def gather_A(part, k0):
                cp_ldsA0 = flatten_A(part)
                rows0 = fx.make_int_tuple(0) if cs else fx.get_iter(arg_p_sorted_ids)
                cp_rows = flatten_A(fxh.make_1d_coord_tensor(part, 0, rows0))
                cp_cols = flatten_A(
                    fxh.make_1d_coord_tensor(part, 1, fx.make_int_tuple(k0))
                )
                for dst, row, col in fxh.all_copy_atoms(
                    cp_ldsA0, cp_rows, cp_cols, atom_bits=128, num_threads=256
                ):
                    if const_expr(cs):
                        atom_A = fxh.atom_tensor(arg_p_input, (row[0], 0, col[0]), 128)
                    else:
                        sorted_id = row[0].bitcast(fx.Uint32)
                        atom_A = fxh.atom_tensor(
                            arg_p_input,
                            (sorted_id & 0xFFFFFF, sorted_id >> 24, col[0]),
                            128,
                        )
                    fx.copy(cp_atom, atom_A, dst)
                fx.gpu.barrier()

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
            a_rows = TOPK + 1 if cs else TOPK
            arg_a_scale_flat = _buffer_view(
                p_a_scale, fx.Float32, size=M * a_rows, nbytes=fx.Int64(M) * a_rows * 4
            )

            def weight_state(ops, mm):
                if const_expr(cs):
                    # Step j of 16-row block R: CS_LOADS KiB, load h at 1024 h, lane L's 16 bytes at 16 L.
                    lane, wave = fx.Int32(tid) % 64, fx.Int32(tid) // 64
                    w_voff = fx.Int32(
                        lane * 16 + wave * (NK * CS_LOADS * W16_BLOCK_BYTES)
                    )
                    d_voff = None
                    w_regs = _rmem(fx.Uint32, 4, 2, CS_LOADS * NK)
                elif const_expr(W16):
                    lane, wave = fx.Int32(tid) % 64, fx.Int32(tid) // 64
                    w_voff = fx.Int32(lane * 16 + wave * (NK * W16_BLOCK_BYTES))
                    d_voff = fx.Int32(lane * 4 + wave * (KQ * W16_D_BLOCK_BYTES))
                    w_regs = _rmem(fx.Uint32, 4, 2, NK)
                else:
                    w_voff, d_voff = lane_offsets(tid, K)
                    w_regs = _rmem(fx.Uint32, 2, 2, KB)
                d_regs = _rmem(fx.Uint32, 1, 2, KQ)
                frag_pc_scales = [None, None]

                def load_g2r(n, slot, loads):
                    rb = (n0 + n) * (BLOCK_N // 16)
                    for i in range_constexpr(len(loads)):
                        kind, j = loads[i]
                        if const_expr(kind == "w" and cs):
                            for h in range_constexpr(CS_LOADS):
                                w_regs[slot][CS_LOADS * j + h].store(
                                    load_dwordx4(
                                        w_buf,
                                        w_voff,
                                        fx.Int32(
                                            ((rb * NK + j) * CS_LOADS + h)
                                            * W16_BLOCK_BYTES
                                        ),
                                    )
                                )
                        elif const_expr(kind == "d" and cs):
                            pass
                        elif const_expr(kind == "w" and W16):
                            w_regs[slot][j].store(
                                load_dwordx4(
                                    w_buf,
                                    w_voff,
                                    fx.Int32((rb * NK + j) * W16_BLOCK_BYTES),
                                )
                            )
                        elif const_expr(kind == "d" and W16):
                            d_regs[slot][j].store(
                                load_dword(
                                    d_buf,
                                    d_voff,
                                    fx.Int32((rb * KQ + j) * W16_D_BLOCK_BYTES),
                                )
                            )
                        elif const_expr(kind == "w"):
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
                if const_expr(W16):
                    mm = _thr_mma_w16(4)
                else:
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

                def load_act():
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
                    fx.gpu.barrier()  # Finish reading ldsA before ldsC reuses its storage.
                    return frag_act

                def load_row_scales():
                    lane = fx.Int32(tid) % 64
                    row_scale = []
                    for t in range_constexpr(bm // 16):
                        row = lane % 16 + t * 16
                        if const_expr(cs):
                            row_scale.append(
                                arg_a_scale_flat[M * TOPK + sj * BM + row]
                            )
                        else:
                            sorted_id = arg_p_sorted_ids[row].bitcast(fx.Uint32)
                            a_sc = arg_a_scale_flat[
                                fx.Int32(sorted_id & 0xFFFFFF) * TOPK
                                + fx.Int32(sorted_id >> 24)
                            ]
                            row_scale.append(a_sc * arg_p_sorted_weights[row])
                    return row_scale

                row_scale = None
                frag_act = load_act()
                if const_expr(not XS):
                    row_scale = load_row_scales()

                w_fake = fx.make_view(
                    fx.get_iter(arg_p_input),
                    fx.make_layout((BLOCK_N, BLOCK_K, NK), (K, 1, BLOCK_K)),
                )
                frag_w = mm.make_fragment_A(w_fake)
                w_regs, d_regs, frag_pc_scales, load_g2r = weight_state(ops, mm)

                def decode(slot, kb):
                    if const_expr(cs):
                        words = []
                        for h in range_constexpr(CS_LOADS):
                            v = w_regs[slot][CS_LOADS * kb + h].load()
                            words += [v[0], v[1], v[2], v[3]]
                        for c in range_constexpr(BLOCK_K // 32):
                            pair = [words[2 * c], words[2 * c + 1]]
                            frag_w[None, 0, c, kb].store(
                                Vec.from_elements(pair, fx.Uint32).bitcast(fp8)
                            )
                    else:
                        lut = fp8_lut(
                            d_regs[slot][kb // 4].load()[0],
                            fx.Uint32((kb % 4) * 0x01010101),
                        )
                        raw = w_regs[slot][kb].load()
                        for c in range_constexpr(BLOCK_K // 32):
                            frag_w[None, 0, c, kb].store(fp4x8_to_fp8(raw[c], lut))

                # Q16's 16-row tiles: 8-byte pieces (256 threads over 16 x BLOCK_N)
                c_bits = 128 if bm >= 32 else 64
                tcopyLDS, cp_ldsc = ops.get_tiled_copy_coalesced_mn(
                    ldsC[None, None, 0], copy_atom_bits=c_bits, num_threads=256
                )
                thrv_ldsC = tcopyLDS.partition_S(ldsC)
                copy_atom_ = ops.get_universal_copy_atom(fragC_bf16.dtype, 64)
                tcopy = ops.get_tiled_mma_copy(copy_atom_, mm, "C")
                fragC_bf16r = ops.get_retile(tcopy, fragC_bf16)
                thrv_ldsCt = ops.get_partition_D(tcopy, ldsCt)

                def epilogue_tile(acc, t):
                    vals = acc[None, 0, t].load()
                    if const_expr(not XS):
                        vals = [vals[v] * row_scale[t] for v in range_constexpr(4)]
                        vals = Vec.from_elements(vals, fx.Float32)
                    fragC_bf16[None, 0, t].store(_pack_bf16_rta(vals))

                def write_r2s(buf):
                    fx.copy(copy_atom_, fragC_bf16r, thrv_ldsCt[None, None, None, buf])

                out_tiles = fx.flat_divide(arg_p_output, (bm, BLOCK_N))
                cp_atom_out_128b = fx.make_copy_atom(
                    fx.rocdl.BufferCopy(c_bits, STORE_AUX), fx.BFloat16
                )
                thrv_out = tcopyLDS.partition_D(out_tiles)
                fragOut = fx.make_fragment_like(thrv_ldsC[None, None, None, 0])

                def store_s2g(n, buf):
                    fx.copy(cp_ldsc, thrv_ldsC[None, None, None, buf], fragOut)
                    fx.copy(
                        cp_atom_out_128b, fragOut, thrv_out[None, None, None, 0, n0 + n]
                    )

                num_mfma = bm * BLOCK_K // 512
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

                def cs_loads(k, slot, load_n):
                    # The 8-byte C_s: CS_AHEAD_8B steps ahead, this block's, then the next one's first steps (its
                    # double-buffered block-ahead prefetch would hold twice the FP4 path's weights).
                    count = 0
                    if const_expr(k + la < NK):
                        cur = nBN - 1 if load_n is None else load_n - 1
                        load_g2r(cur, slot, [("w", k + la)])
                        count += 1
                    if const_expr(load_n is not None and k >= NK - la):
                        nxt = [("w", k - (NK - la))]
                        if const_expr(k == NK - la):
                            nxt.append(("s", 0))
                        load_g2r(load_n, 1 - slot, nxt)
                        count += len(nxt)
                    return count

                def compute_block(slot, load_n=None, prev=LATE_EPILOGUE):
                    acc = fragC[slot]
                    rocdl.sched_barrier(0)
                    rocdl.s_setprio(3)
                    # Stays in the stage head: in the previous block's last step it would wait for younger loads.
                    decode(slot, 0)
                    acc.fill(0)
                    for k in range_constexpr(NK):
                        # Per-step sched_barrier: else LLVM hoists decodes / MFMAs and sinks the loads to the stage end.
                        rocdl.sched_barrier(0)
                        num_valu = 0
                        if const_expr(k + 1 < NK):
                            decode(slot, k + 1)
                            num_valu += 0 if cs else DECODE_VALU
                        if const_expr(prev):
                            for i in range_constexpr(len(epi_at[k])):
                                epilogue_tile(fragC[1 - slot], epi_at[k][i])
                            num_valu += EPILOGUE_TILE_VALU * len(epi_at[k])
                        num_vmem = 0
                        if const_expr(la):
                            num_vmem = cs_loads(k, slot, load_n)
                        elif const_expr(load_n is not None):
                            load_g2r(load_n, 1 - slot, LOAD_AT[k])
                            num_vmem = len(LOAD_AT[k])
                            if const_expr(cs):
                                num_vmem = sum(
                                    {"w": CS_LOADS, "d": 0}.get(kind, 1)
                                    for kind, _ in LOAD_AT[k]
                                )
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
                    else:
                        store_s2g(n - 1, 1 - slot)
                        compute_block(slot, load_n)
                        epilogue(slot)
                        fx.gpu.barrier()

                if const_expr(la):
                    load_g2r(0, 0, [("w", j) for j in range(la)] + [("s", 0)])
                else:
                    load_g2r(0, 0, LOAD_ORDER)
                compute_block(0, 1, prev=False)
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

            if const_expr(cs):
                body(BM, fxh.FlyObjCache())
                return
            # Valid rows lead a sorted block: when row BM/2 is padding, BM/2 rows suffice (Q16: BM/4 when row BM/4 is).
            half_id = fx.Int32(rocdl.readfirstlane(T.i32, arg_p_sorted_ids[BM // 2]))
            if const_expr(Q16):
                q_id = fx.Int32(rocdl.readfirstlane(T.i32, arg_p_sorted_ids[BM // 4]))
                if (q_id & 0xFFFFFF) >= M:
                    body(BM // 4, fxh.FlyObjCache())
                else:
                    if (half_id & 0xFFFFFF) >= M:
                        body(BM // 2, fxh.FlyObjCache())
                    else:
                        body(BM, fxh.FlyObjCache())
            else:
                if (half_id & 0xFFFFFF) >= M:
                    body(BM // 2, fxh.FlyObjCache())
                else:
                    body(BM, fxh.FlyObjCache())

            # Sorted row of each valid route (padding rows store nothing), after the main loop: earlier, its store would
            # delay every later wait for loads (vmcnt order).
            row = fx.Int32(tid) % BM
            sid = arg_p_sorted_ids[row].bitcast(fx.Uint32)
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

        if active:
            c_task(False)
        if const_expr(SHARED_C):
            if shared:
                c_task(True)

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

    def task_pad_of(a):
        pad = (a["task_num"] + (per - 1)) // per * per
        if SHARED_C:
            pad += ((a["M"] + (BM - 1)) // BM + (per - 1)) // per * per
        return pad

    return launcher(
        a8w4_down_prefill,
        lambda a: (TP.grid(a["task_pad"]), 1, 1),
        (256, 1, 1),
        extra=("task_num",),
        derived={"task_pad": task_pad_of},
        packed_fp32=False,
    )
