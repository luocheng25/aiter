# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Stream-tier kernels: the prep (sort + quantize x), Gate/Up a8w4_gateup_stream_bmB, Down a8w4_down_stream_bmB[_ar] and
the stream H-split's Down H a8w4_down_stream_h_bmB_sh_g128. Design: kernels.md 3.1 B, 3.2 B, 3.4 C and 3.5 E2."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw

from ..communication_ops_utils import atomic_add_global_at
from .common import XCDS as COMMON_XCDS
from .common import (
    _DROP,
    _EPOCH_BITS,
    _SMALL_SCALE,
    D_BLOCK_BYTES,
    ERR_ENTRY,
    LDS_BYTES,
    SYS,
    W16_BLOCK_BYTES,
    W16_D_BLOCK_BYTES,
    W_BLOCK_BYTES,
    XCDS,
    _abs_bits_max,
    _address,
    _atomic_umax,
    _ballot_any,
    _bf16_pair,
    _bpermute,
    _decode,
    _decode_pair,
    _entry,
    _fast_div_ok,
    _flag_peers,
    _fp8_byte,
    _fp8_word_q,
    _if_words,
    _lanes_max,
    _load,
    _load_if,
    _loop,
    _loop_carry,
    _markstein,
    _maxnum_of_word,
    _maxnum_word,
    _mfma,
    _pack64,
    _pack_bytes,
    _pack_fp8x4,
    _pick,
    _quantizer,
    _report_timeout,
    _row_scale,
    _rsrc,
    _s_load,
    _silu_mul,
    _spin,
    _store,
    _store_if,
    _swap_halves,
    _uniform,
    _uniform_if,
    _umax,
    _wave0_wait,
    _when,
    delta_bytes,
    delta_bytes_w16,
    delta_dwords,
    delta_dwords_w16,
    fp8_lut,
    launcher,
    sorted_blocks,
    swiglu_clamp,
    swiglu_kernel_name,
    weight_bytes,
)
from .cross_rank import (
    AG_STREAM_WORDS,
    ag_name,
    ag_sort_arrive,
    ag_stream_flag0,
    quant_ag_body,
)


def _atomic_add_bf16x2(address, word):
    pointer = llvm.inttoptr(ir.Type.parse("!llvm.ptr<1>"), fx.Int64(address).ir_value())
    pair = Vec.from_elements([fx.Int32(word)], fx.Int32).bitcast(fx.BFloat16)
    llvm.AtomicRMWOp(
        llvm.AtomicBinOp.fadd,
        pointer,
        _raw(pair),
        llvm.AtomicOrdering.monotonic,
        syncscope="agent",
        alignment=4,
    )


def _f32(word):
    return fx.Uint32(word).bitcast(fx.Float32)


def _zeros():
    return Vec.filled(4, 0.0, fx.Float32)


def _lds(address):
    return llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), fx.Int32(address).ir_value())


def _lds_base(nbytes):
    storage = fx.SharedAllocator().allocate(fx.Array[fx.Int8, nbytes, 16]).peek()
    return fx.Int32(fx.ptrtoint(fx.get_iter(storage.view(fx.make_layout(nbytes, 1)))))


def _lds_store(address, words):
    words = list(words)
    value = (
        fx.Int32(words[0])
        if len(words) == 1
        else Vec.from_elements(words, fx.Uint32).bitcast(fx.Int32)
    )
    llvm.store(value.ir_value(), _lds(address), alignment=4 * len(words))


def _lds_vec(address, n, elem=fx.Uint32):
    raw = fx.Float32 if elem is fx.Float32 else fx.Int32
    vec = Vec(
        llvm.load(ir.VectorType.get([n], raw.ir_type), _lds(address), alignment=4 * n)
    )
    return vec if elem is raw else vec.bitcast(elem)


_LUT_LDS = 16 * 8


def _lut_table(lut_lds, lane):
    # Every wave writes the whole (identical) table and reads its own writes, in order: no barrier.
    d = fx.Uint32((lane & 15) * 8) * fx.Uint32(0x01010101)
    lo = (fx.Uint32(0x6C686080) - d) & fx.Uint32(0xFFFFFF00)
    hi = fx.Uint32(0x7C787470) - d
    _lds_store(lut_lds + (lane & 15) * 8, [lo, hi])


def _lut_at(lut_lds, deltas, j):
    byte = (fx.Uint32(deltas) >> (8 * j)) & fx.Uint32(0xFF)
    pair = _lds_vec(lut_lds + fx.Int32(byte), 2)
    return pair[0], pair[1]


def _lds_barrier():
    # LDS-only barrier: wait for this wave's LDS traffic, then s_barrier; global loads in flight keep going.
    rocdl.s_waitcnt(lgkmcnt=0)
    rocdl.s_barrier()


class _Block:
    def __init__(self, position, token, slot, expert):
        self.position, self.token, self.slot, self.expert = (
            position,
            token,
            slot,
            expert,
        )


def _first(block, subs):
    # A plain function: FlyDSL's AST rewriter treats a method call in a dynamic if as mutating its receiver.
    return _Block(
        block.position[:subs], block.token[:subs], block.slot[:subs], block.expert
    )


def _spread(blk, rows, M, BM, mode=1):
    # Launch block -> sorted block: the ceil(M / BM) shared blocks (sorted first) every q-th launch block (mode 1)
    # or last (mode 2).
    sb = (M + (BM - 1)) // BM
    if mode == 2:
        cap = rows // BM
        moved = blk + sb
        moved = (moved >= cap).select(moved - cap, moved)
        return (blk < cap).select(moved, blk)
    q = (rows // BM) // sb
    q = (q > 1).select(q, fx.Int32(1))
    k = blk // q
    head = blk < sb * q
    shared = head & (blk - k * q == 0)
    return shared.select(k, head.select(sb + blk - k - 1, blk))


def _xcd_shared(group, blk, M, BM, G, X):
    # Launch (channel group, block) -> the one it computes: the ceil(M / BM) shared blocks (sorted first) all re-read
    # the same weight slice per channel group, so their G * sb launch ids (x-fastest, dealt round robin over X XCDs)
    # take the pairs group-major in XCD order: a slice's re-reads share one or two XCDs' L2.
    sb = (M + (BM - 1)) // BM
    t = sb * G
    lin = group + blk * G
    j = lin // X
    k = lin - j * X
    r = t - (t // X) * X
    v = k * (t // X) + (k < r).select(k, r) + j
    head = blk < sb
    return head.select(v // sb, group), head.select(v - (v // sb) * sb, blk)


def _xcd_routed(group, blk, M, BM, G, C, X, shared):
    # Launch (channel group, block) -> the one it computes: the routed blocks (past the ceil(M / BM) shared ones
    # with shared) in chunks of C, all G groups of a chunk on one XCD -- launch ids x-fastest, dealt round robin over
    # X XCDs, the grid's routed blocks whole rounds of X C (_routed_rows) -- so an expert's blocks share an L2.
    sb = (M + (BM - 1)) // BM if shared else fx.Int32(0)
    S = C * G
    u = group + (blk - sb) * G
    j = u // X
    k = u - j * X
    v = ((j // S) * X + k) * S + (j - (j // S) * S)
    routed = blk >= sb
    return routed.select(v - (v // G) * G, group), routed.select(sb + v // G, blk)


def _xcd_routed_tp(idx, M, BM, GPB, C, X, shared):
    # Down_tp compute index of a column block (task_pad of them; compute WG idx runs on XCD idx % X: its segments'
    # bases are multiples of X) -> the one it computes: past the head round (the shared blocks' rounded up to X),
    # chunks of C blocks (GPB each) on one XCD as _xcd_routed; _routed_pad pads task_pad to whole rounds.
    sb = (M + (BM - 1)) // BM if shared else fx.Int32(0)
    h = (sb * GPB + (X - 1)) // X * X
    S = C * GPB
    u = idx - h
    j = u // X
    k = u - j * X
    v = ((j // S) * X + k) * S + (j - (j // S) * S)
    return (idx >= h).select(h + v, idx)


def _routed_pad(blocks, M, BM, GPB, C, X, shared):
    # task_pad with _xcd_routed_tp: the head round, then whole rounds of X C blocks (padding WGs compute nothing).
    # Traced launch values: no negative numerators (blocks * GPB > h - X).
    sb = (M + (BM - 1)) // BM if shared else 0
    h = (sb * GPB + (X - 1)) // X * X
    per = X * C * GPB
    return h + (blocks * GPB - h + (per - 1)) // per * per


def _routed_rows(blocks, M, BM, C, X, shared):
    # Grid blocks with _xcd_routed: the routed ones padded to whole rounds of X C (padding blocks are dead; traced
    # launch values: no negative numerators, blocks >= the shared ones).
    sb = (M + (BM - 1)) // BM if shared else 0
    return sb + (blocks - sb + (X * C - 1)) // (X * C) * (X * C)


def _block_head(
    blk, block_m, M, lane, p_sorted_ids, p_sorted_experts, p_num_valid, rows
):
    # Real rows of an expert precede its padding: the live sub-blocks are a prefix.
    num_valid = _uniform(fx.Int32(_load(_rsrc(_address(p_num_valid), 4), 0, 0, 1)[0]))
    expert = _uniform(
        fx.Int32(
            _load(
                _rsrc(_address(p_sorted_experts), rows // block_m * 4), blk * 4, 0, 1
            )[0]
        )
    )
    sorted_rsrc = _rsrc(_address(p_sorted_ids), rows * 4)
    position = [blk * block_m + 16 * s + (lane & 15) for s in range(block_m // 16)]
    ids = [_load(sorted_rsrc, p * 4, 0, 1)[0] for p in position]
    token = [fx.Int32(i & fx.Uint32(0xFFFFFF)) for i in ids]
    slot = [fx.Int32((i >> 24) & fx.Uint32(0xFF)) for i in ids]
    count = fx.Int32(0)
    for t in token:
        head = fx.Int32(
            rocdl.readlane(fx.Int32.ir_type, t.ir_value(), fx.Int32(0).ir_value())
        )
        count = count + (head < M).select(fx.Int32(1), fx.Int32(0))
    live = (blk * block_m < num_valid).select(count, fx.Int32(0))
    return live, _Block(position, token, slot, expert)


# QOUT words per sorted block: its arrival count (a 128 B line of its own), then two halves of 64 row abs-max words.
QSYNC_WORDS = 160
# The ar stream H-split's landing bytes nothing wrote yet (QPUSH, the Down H's AR): four FP8 NaN of e4m3fnuz, never a
# quantized mid word (_pack_fp8x4 maps 0x80 to 0) nor a (positive) row scale.
AR_SENTINEL = 0x80808080


def ar_land_row_bytes(K):
    """Bytes of an ar stream H-split landing row (compile_a8w4_gateup_stream QPUSH, compile_a8w4_down_stream_h AR): K
    FP8, then 16 bytes of the row's f32 scale and zeros; an odd multiple of 16 (16-byte LDS reads of 16 rows hit
    distinct banks) for K // 16 even."""
    assert K % 32 == 0, K
    return K + 16


def ar_ptab_words(WORLD):
    """int32 words of compile_a8w4_gateup_stream QPUSH's peer table (an int64 a peer, padded to whole scalar loads)."""
    return 4 * -(-2 * (WORLD - 1) // 4)


def compile_a8w4_gateup_stream(
    *,
    N,
    K,
    TOPK,
    BLOCK_M,
    W,
    E,
    PREFETCH,
    SYNC,
    W_AUX=0,
    SWIGLU_LIMIT=0.0,
    ACT_STEPS=1,
    LUT_LDS=True,
    I_REAL=None,
    W16=False,
    SHARED=False,
    WAVES_PER_EU=None,
    SPREAD=False,
    SHARED_AUX=0,
    XCDS=0,
    AG=0,
    AG_PUSHERS=8,
    AG_FROM=0,
    AG_PUSH_ROWS=2,
    RXCD=0,
    QOUT=False,
    QLAND=None,
    QPUSH=None,
):
    """Streaming Gate/Up launcher (x, w, w_delta, out, sorted_ids, sorted_expert_ids, num_valid_ids, w_scale,
    x_scale, M, [shared_w, shared_scale,] task_num, stream): out f32 [M, TOPK, I] = SiLU(gate) * up per route
    (SWIGLU_LIMIT > 0 clamps gate, up) of x FP8 [M, K], K = H (% 64), N = 2I (gate rows first, I % (16 W) == 0),
    BLOCK_M (16 / 32 / 64)-row sorted blocks, w / w_delta in the A8W4 layout, w_scale f32 [E, N], x_scale f32 [M];
    the W waves of a workgroup share the block's activations through an LDS ring of 2 * SYNC 64-K steps. I_REAL: real
    I of zero-padded weights (padded channels of out stored as 0). W16: w / w_delta in the 16-byte layout of
    common.py (K % 128 == 0, an even SYNC, no I_REAL). SHARED (no I_REAL): blocks of expert E are the shared FP8
    expert's, shared_w in weights.shared_stream_w1's order of this layout, shared_scale f32 [N]. WAVES_PER_EU: the
    occupancy the registers must allow. SPREAD (SHARED): the shared blocks launched interleaved (1) or last (2).
    SHARED_AUX: the shared weight loads' cache policy bits. XCDS (SHARED, no SPREAD): the shared blocks' launch ids
    taken XCD by XCD over that many XCDs (_xcd_shared).
    AG = WORLD (ag_rs, K % 1024 == 0, ACT_STEPS > 1; kernels.md 3.2 B): the entry's row all-gather fused in, launcher
    args (..., [shared_w, shared_scale,] tab, epoch, err, m, rank, limit, task_num, stream): x is this rank's
    quant_ag inbox (Workspace.entry_views, tab = Workspace.qtab) after quant_ag HEAD = AG_FROM, which wrote this
    rank's m rows at rank * m, every rank's scales and the first AG_FROM 1024 K-bytes of every rank's rows;
    min(AG_PUSHERS, 64 / AG) workgroups (grid rows before the blocks', AG_PUSH_ROWS rows per wave in flight) send the
    rest of this rank's rows 1024 K-bytes at a time to every peer and flag each chunk with epoch[0]; the blocks wait
    for a chunk's flags before loading its activations (limit, ERR_ENTRY in err).
    RXCD > 0 (no SPREAD): the routed blocks in XCD chunks of RXCD sorted blocks, every channel group of a chunk on one
    XCD (_xcd_routed; the grid pads the routed blocks to whole rounds).
    QOUT (no I_REAL, W 2 / 4, BLOCK_M <= 16 W; kernels.md 3.2 B): out is FP8 [M, TOPK, I] with launcher args (...,
    qscale, qsync, qerr, qlimit, task_num, stream) after the others: qscale f32 [M * TOPK] and out
    compile_row_quant_fp8's bits of the f32 mid; qsync int32 [task_num * QSYNC_WORDS] zero when allocated, then only
    this kernel's (a block's arrival count, two halves of its rows' _maxnum_words); the channel groups of a block wait
    for one another at most qlimit (ERR_ENTRY in qerr). QLAND = (ROWB, CHB) (QOUT, W16, W 4, I = 128 QNF + 64; the
    stream H-split, kernels.md 3.5 E2): one more launcher argument cs after qlimit (compile_stream_prep CSTART's); out
    is this rank's landing slot instead, uint8 [rows, ROWB] by compact row (sorted block b's valid rows at cs[b] ..: I
    FP8, then the row's QNF + 1 f32 scales of its 1 x 128 groups, group k's at byte I + 4 k; the last group 64 wide),
    qsync QNF x QSYNC_WORDS a block (group k's abs-max shared by workgroups 2 k, 2 k + 1; the last group's workgroup
    alone, no wait), and qscale the chunk counters (int32, midag.compile_ag_send's with BM = BLOCK_M): each workgroup
    adds 1 to its block's chunk (CHB blocks) once its stores are done. QPUSH = (ROWB, WORLD) (QOUT, no QLAND, W16, W 4;
    the ar stream H-split, kernels.md 3.5 E3): launcher args ptab, ppar, qpar after qlimit; out is this rank's slot of
    its own landing (ar_land_row_bytes rows: route (token, slot)'s at row token TOPK + slot, I FP8 then the row's f32
    scale, row_quant_fp8's bits as QOUT), every landing store also to the WORLD - 1 peers' landings (ptab int64 [peer]
    as int32, ar_ptab_words: each peer's address of this rank's slot), all at qpar x ppar[0] bytes past those addresses
    (the call's parity), with system scope and no flag (the data is the flag: AR_SENTINEL until written, every byte of
    a row written: the scale's 16 bytes zero-padded); a workgroup's 64 channels of a row go out as one 64-byte run;
    qscale unread."""
    I = N // 2
    QNF = I // 128
    assert QLAND is None or (QOUT and I % 128 == 64 and QLAND[0] >= I + 4 * (QNF + 1)), (I, QLAND)
    NB = I // 16 if I_REAL is None else -(-I_REAL // 16)
    PB = I // 16 - NB
    assert 0 <= PB <= NB, f"I_REAL={I_REAL} with I={I}"
    assert not (SHARED and PB), f"SHARED with I_REAL={I_REAL}"
    assert not (RXCD and SPREAD), (RXCD, SPREAD)
    X_DEV = XCDS or COMMON_XCDS  # RXCD: the device's XCDs
    assert NB % W == 0, f"I={I} must be a multiple of {16 * W}" + (
        "" if I_REAL is None else f" (real blocks: I_REAL={I_REAL})"
    )
    assert K % 64 == 0, f"K={K} must be a multiple of 64"
    assert BLOCK_M in (16, 32, 64), f"BLOCK_M={BLOCK_M} must be 16, 32 or 64"
    KB, KQ = K // 64, delta_dwords(K)
    W_BYTES, D_BYTES = weight_bytes(N, K), delta_bytes(N, K)
    UP = I // 16
    SLOT = BLOCK_M * 64
    if ACT_STEPS > 1:
        assert (
            ACT_STEPS & (ACT_STEPS - 1) == 0 and KB % ACT_STEPS == 0
        ), f"K={K} with ACT_STEPS={ACT_STEPS}"
        SYNC = ACT_STEPS
        LOADER = ACT_STEPS * SLOT // (64 * W)
        assert (
            LOADER * 64 * W == ACT_STEPS * SLOT
        ), f"BLOCK_M={BLOCK_M}, W={W}: {ACT_STEPS} steps per load"
        LOADERS = W
    else:
        LOADER = max(4, 1 << (-(-SLOT // (64 * W)) - 1).bit_length())
        LOADERS = SLOT // (64 * LOADER)
    assert LOADER in (4, 8, 16) or (
        ACT_STEPS > 1 and LOADER in (32, 64)
    ), f"BLOCK_M={BLOCK_M} with W={W} waves: {LOADER} bytes per lane"
    assert (
        SYNC <= PREFETCH
    ), f"SYNC={SYNC}: the activations of step k + SYNC must be in flight at step k"
    RING = 2 * SYNC
    ACT_LDS = RING * SLOT + (64 * LOADER if LOADERS < W else 0)
    if W16:
        assert K % 128 == 0 and SYNC % 2 == 0 and not PB, (K, SYNC, I_REAL)
        KC, KD = K // 128, delta_dwords_w16(K)
        D_BYTES = delta_bytes_w16(N, K)
        UP16 = UP * KC * W16_BLOCK_BYTES
        UPD16 = UP * KD * W16_D_BLOCK_BYTES
    G = NB // W
    if QOUT:
        # A wave per 16-row sub-block for the atomics; the W partial maxima of a row are one LDS vector; a
        # generation's G arrivals add up to 16.
        assert not PB and BLOCK_M // 16 <= W and W in (2, 4) and G <= 16, (I_REAL, BLOCK_M, W, G)
    if QLAND:
        assert W16 and W == 4 and G == 2 * QNF + 1, (W16, W, G, QNF)  # 64 channels a workgroup: a 128 group is two
    if QPUSH:
        ROWB, PEERS = QPUSH[0], QPUSH[1] - 1
        assert QOUT and not QLAND and W16 and W == 4 and QPUSH[1] in (2, 4, 8), (QOUT, QLAND, W16, W, QPUSH)
        assert I % 16 == 0 and ROWB == I + 16, (ROWB, I)  # the row's last 16 bytes: its scale, then zeros
        assert ACT_LDS >= BLOCK_M * (W * 4 + 64), (ACT_LDS, BLOCK_M)  # the rows' peaks, then the 64-byte runs
    if AG:
        assert AG in (2, 4, 8) and K % 1024 == 0 and ACT_STEPS > 1, (AG, K, ACT_STEPS)
        NP = min(AG_PUSHERS, 64 // AG)
        assert NP >= 1, NP
        PROWS = -(-NP // G)  # grid rows of pushers
        CH = K // 1024
        assert 0 <= AG_FROM < CH, AG_FROM
        F0 = ag_stream_flag0(AG)
        assert CH * AG * NP <= AG_STREAM_WORDS
        FLAG_BYTES = (F0 + AG_STREAM_WORDS) * 4

    def ag_push(j, lane, wave, tid, m, rank, tab, want):
        # Pusher j: this rank's rows [j RP, (j + 1) RP) chunk by chunk to every peer; each chunk then flagged.
        M = m * AG
        RP = (m + (NP - 1)) // NP
        r0 = j * RP
        r1 = r0 + RP
        r1 = (r1 < m).select(r1, m)
        own = _rsrc(_entry(tab, AG, 0, rank), M * K)
        peers = [(rank + k) & (AG - 1) for k in range(1, AG)]
        peer_xq = [_rsrc(_entry(tab, AG, 0, p), M * K) for p in peers]
        peer_flags = [_rsrc(_entry(tab, AG, 1, p), FLAG_BYTES) for p in peers]
        n_it = (RP + (4 * AG_PUSH_ROWS - 1)) // (4 * AG_PUSH_ROWS)
        for c in range(AG_FROM, CH):

            def rows(i, c=c):
                got = []
                for b in range(AG_PUSH_ROWS):
                    r = r0 + (i * AG_PUSH_ROWS + b) * 4 + wave
                    ok = r < r1
                    at = (rank * m + r) * K + c * 1024 + lane * 16
                    got.append((_load_if(own, ok, at, 4), ok, at))
                for words, ok, at in got:
                    for px in peer_xq:
                        _store_if(px, words, ok, at, SYS)

            _loop(0, n_it, 1, rows)
            flag = (F0 + (c * AG + rank) * NP + j) * 4
            _flag_peers(
                peer_flags,
                lambda: [want],
                lambda p, flag=flag: (tid == 0).select(flag, fx.Int32(_DROP)),
            )

    def q_sync(qargs, blk, group):
        # QOUT: this block's arrival count (QLAND: its group pair's), read before the main loop (it changes only within
        # this call's generation; the last group's workgroup never reads its pair's).
        if QLAND:
            k = group >> 1
            k = (k < QNF).select(k, fx.Int32(QNF - 1))
            sync = _rsrc(_address(qargs[2]), qargs[5] * (QNF * QSYNC_WORDS * 4))
            return sync, _load(sync, (blk * QNF + k) * (QSYNC_WORDS * 4), 0, 1, aux=SYS)[0]
        sync = _rsrc(_address(qargs[2]), qargs[5] * (QSYNC_WORDS * 4))
        return sync, _load(sync, blk * (QSYNC_WORDS * 4), 0, 1, aux=SYS)[0]

    def q_rows(S, values, block, channel, lane, wave, group, M, act_lds, qargs, qs):
        # QOUT: the rows' abs-max over the block's G workgroups (_maxnum_word, atomic max into this generation's half
        # of the block's words), one arrival per workgroup, then this workgroup's channels quantized as row_quant_fp8
        # quantizes the whole row. A generation adds 16 to the count (the lead tops up), so count & ~15 is its start
        # and bit 4 its half; the lead zeroes the other half for the next one. QLAND: the same per group pair (the
        # lead 2 k adds 15, 2 k + 1 adds 1); the last group's workgroup takes its own abs-max.
        p_q, p_qs, p_qsync, p_qerr, qlimit, blocks, blk = qargs[:7]  # QLAND: qargs[7] the compact starts
        sync, seen0 = qs
        t = lane & 15
        count = fx.Uint32(_uniform(seen0))
        base = count & fx.Uint32(0xFFFFFFF0)
        half = fx.Int32((count >> 4) & fx.Uint32(1))
        at = blk * QSYNC_WORDS
        paired = None
        if QLAND:
            k = group >> 1
            paired = k < QNF
            at = (blk * QNF + paired.select(k, fx.Int32(QNF - 1))) * QSYNC_WORDS

        def lead():
            # the workgroup that tops up the generation, writes the scale and clears the next half
            return (group & 1) == 0 if QLAND else group == 0

        rows_at = at + 32 + half * 64
        peaks = [_lanes_max(_maxnum_word(values[s]), (16, 32)) for s in range(S)]
        # The activation ring is free once every wave is past this barrier.
        _lds_barrier()
        for s in range(S):
            _lds_store(act_lds + ((s * 16 + t) * W + wave) * 4, [peaks[s]])
        _lds_barrier()
        local = []
        if QLAND:  # every wave: each row's word over this workgroup's 64 channels
            for s in range(S):
                parts = _lds_vec(act_lds + (s * 16 + t) * (W * 4), W)
                peak = parts[0]
                for w in range(1, W):
                    peak = _umax(peak, parts[w])
                local.append(peak)

        def merge():
            # Wave s < S: rows 16 s .. 16 s + 15; its atomics complete before the workgroup's arrival (by wave 0, after
            # a barrier when S > 1).
            if QLAND:
                peak = _pick(local, wave)
            else:
                parts = _lds_vec(act_lds + (wave * 16 + t) * (W * 4), W)
                peak = parts[0]
                for w in range(1, W):
                    peak = _umax(peak, parts[w])
            row_at = _address(p_qsync) + fx.Int64((rows_at + wave * 16 + t) * 4)
            live = (lane < 16) & (_pick(block.token, wave) < M)
            _when(live, lambda: _atomic_umax(row_at, peak))
            rocdl.s_waitcnt(vmcnt=0)

        _when((wave < S) & paired if QLAND else wave < S, merge)
        if S > 1:
            gpu.barrier()
        step = (group == 0).select(fx.Int32(17 - G), fx.Int32(1))
        arrive = (wave == 0) & (lane == 0)
        if QLAND:
            step = lead().select(fx.Int32(15), fx.Int32(1))
            arrive = arrive & paired
        _when(arrive, lambda: atomic_add_global_at(_address(p_qsync) + fx.Int64(at * 4), step))

        def pending():
            seen = fx.Uint32(_uniform(fx.Int32(_load(sync, at * 4, 0, 1, aux=SYS)[0])))
            if QLAND:
                return paired & ((seen - base) < fx.Uint32(16))
            return (seen - base) < fx.Uint32(16)

        err = _rsrc(_address(p_qerr), 4)
        _wave0_wait(pending, qlimit, err, p_qerr, lane, wave, ERR_ENTRY, gave_up=False)
        if QLAND:
            amax = [paired.select(fx.Uint32(_load_if(sync, paired, (rows_at + 16 * s + t) * 4, 1, aux=SYS)[0]),
                                  local[s]) for s in range(S)]
        else:
            amax = [_load(sync, (rows_at + 16 * s + t) * 4, 0, 1, aux=SYS)[0] for s in range(S)]
        q_rsrc = _rsrc(_address(p_q), M * (TOPK * I))
        qs_rsrc = _rsrc(_address(p_qs), M * (TOPK * 4))
        if QLAND:
            q_rsrc = _rsrc(_address(p_q), blocks * (BLOCK_M * QLAND[0]))
            first = _uniform(fx.Int32(_load(_rsrc(_address(qargs[7]), (blocks + 1) * 4), blk * 4, 0, 1)[0]))
        lands, staged = [], []
        if QPUSH:
            # this call's parity of this rank's slot in every landing: its own first, then the peers'
            span = M * (TOPK * ROWB)
            poff = fx.Int64(fx.Int32(_s_load(qargs[9], 0))) * fx.Int64(qargs[10])
            tab = [w for q in range(0, ar_ptab_words(PEERS + 1), 4) for w in _s_load(qargs[8], q, count=4)]
            lands = [_rsrc(_address(p_q) + poff, span)]
            lands += [_rsrc(_pack64(fx.Uint32(tab[2 * k]), fx.Uint32(tab[2 * k + 1])) + poff, span) for k in range(PEERS)]
        for s in range(S):
            scale = _row_scale(_maxnum_of_word(amax[s]))
            fast = _markstein(scale)
            small = scale < fx.Float32(_SMALL_SCALE)

            def exact(s=s, scale=scale, fast=fast, small=small):
                return [_pack_fp8x4([small.select(x / scale, fast(x)) for x in values[s]])]

            word = _if_words(
                _ballot_any(small), exact, lambda s=s, fast=fast: [_pack_fp8x4([fast(x) for x in values[s]])], 1
            )[0]
            token = block.token[s]
            if QLAND:
                # written through: the SDMA reads them from memory
                live = token < M
                writer = lead() & (wave == 0) & (lane < 16) & live
                land_at = (first + 16 * s + t) * QLAND[0]
                _store(q_rsrc, [word], live.select(land_at + channel, fx.Int32(_DROP)), SYS)
                s_at = land_at + I + 4 * (group >> 1)
                _store(q_rsrc, [scale.bitcast(fx.Uint32)], writer.select(s_at, fx.Int32(_DROP)), SYS)
                continue
            if QPUSH:
                # the row's last 16 bytes now (one lane a row: the scale, then zeros), the FP8 words below as 64-byte
                # runs
                live = token < M
                writer = (group == 0) & (wave == 0) & (lane < 16) & live
                s_at = writer.select((token * TOPK + block.slot[s]) * ROWB + I, fx.Int32(_DROP))
                for land in lands:
                    _store(land, [scale.bitcast(fx.Uint32)] + [fx.Uint32(0)] * 3, s_at, SYS)
                staged.append(word)
                continue
            row = token * TOPK + block.slot[s]
            live = token < M
            _store(q_rsrc, [word], live.select(row * I + channel, fx.Int32(_DROP)))
            writer = (group == 0) & (wave == 0) & (lane < 16) & live
            _store(qs_rsrc, [scale.bitcast(fx.Uint32)], writer.select(row * 4, fx.Int32(_DROP)))
        _when(
            (lead() & paired if QLAND else lead()) & (wave == 0),
            lambda: _store(sync, [fx.Uint32(0)], (at + 96 - half * 64 + lane) * 4, SYS),
        )
        if QLAND:
            # The block's chunk counts this workgroup once every wave's landing stores are done (the SDMA copies
            # after them); one atomic a workgroup (one a wave contends on the chunk's counter).
            rocdl.s_waitcnt(vmcnt=0)
            gpu.barrier()
            cnt_at = _address(p_qs) + fx.Int64((blk // QLAND[1]) * 4)
            _when((wave == 0) & (lane == 0), lambda: atomic_add_global_at(cnt_at, 1))
        if QPUSH:
            # The workgroup's 64 channels of each row through LDS (past the peaks): wave s % W stores sub-block s,
            # 4 lanes a row of 16 bytes each, to every landing.
            stage = act_lds + BLOCK_M * (W * 4)
            for s in range(S):
                _lds_store(stage + (s * 16 + t) * 64 + (channel - group * 64), [staged[s]])
            _lds_barrier()
            r, piece = lane >> 2, lane & 3
            for s in range(S):

                def put(s=s):
                    words = _lds_vec(stage + (s * 16 + r) * 64 + piece * 16, 4)
                    token = _bpermute(r * 4, block.token[s])
                    at = (token * TOPK + _bpermute(r * 4, block.slot[s])) * ROWB + group * 64 + piece * 16
                    at = (token < M).select(at, fx.Int32(_DROP))
                    for land in lands:
                        _store(land, [words[e] for e in range(4)], at, SYS)

                _when(wave == s % W, put)

    def body(S, lut_lds, act_lds, block, lane, wave, group, M, ptrs, shared=False, ag=None, qargs=None):
        p_x, p_w, p_d, p_out, p_w_scale, p_x_scale = ptrs
        qs = q_sync(qargs, qargs[6], group) if QOUT else None
        expert = block.expert
        w_rsrc = _rsrc(_address(p_w) + fx.Int64(expert) * W_BYTES, W_BYTES)
        d_rsrc = _rsrc(_address(p_d) + fx.Int64(expert) * D_BYTES, D_BYTES)
        if shared:
            w_rsrc = _rsrc(_address(p_w), N * K)
        x_rsrc = _rsrc(_address(p_x), M * K)
        rb = group * W + wave
        up_lane = (lane >> 3) & 1
        w_voff = (
            (lane >> 4) * 128 + (lane & 7) * 16 + up_lane * (UP * KB * W_BLOCK_BYTES)
        )
        d_voff = (lane >> 5) * 64 + (lane & 7) * 8 + up_lane * (UP * KQ * D_BLOCK_BYTES)

        def load_w(kb):
            w = _load(w_rsrc, w_voff, (rb * KB + kb) * W_BLOCK_BYTES, 4, W_AUX)
            d = None
            if kb % 4 == 0:
                d_off = (rb * KQ + kb // 4) * D_BLOCK_BYTES
                d = _load(d_rsrc, d_voff, d_off, 2, W_AUX)
            return w, d

        if W16:
            # Load u (one per 64-K step): 128-K block u // 2 of the gate (u even) or up rows; lane 16g + i: row i,
            # K 32g..32g + 31 of the block.
            def load_w(u):
                kc, key = u // 2, u % 2
                w_off = (rb * KC + kc) * W16_BLOCK_BYTES + key * UP16
                w = _load(w_rsrc, lane * 16, w_off, 4, W_AUX)
                d = None
                if kc % 4 == 0:
                    d_off = (rb * KD + kc // 4) * W16_D_BLOCK_BYTES + key * UPD16
                    d = _load(d_rsrc, lane * 4, d_off, 1, W_AUX)[0]
                return w, d

        if shared:
            # Step kb: chains p = 0, 1 (16 FP8 bytes of the lane each), the routed operands after decoding; cached
            # (every shared block reads the same weights).
            def load_w(kb):
                off = (rb * KB + kb) * 2048
                return [_load(w_rsrc, lane * 16, off + p * 1024, 4, SHARED_AUX) for p in range(2)], None

        if ACT_STEPS > 1:
            span_log2 = (ACT_STEPS * 64).bit_length() - 1
            chunk = min(LOADER, 16)
            parts = []
            for q in range(max(LOADER // 16, 1)):
                idx = ((q * W + wave) * 64 + lane) * chunk
                ld_sub = idx >> (span_log2 + 4)
                ld_row = (idx >> span_log2) & 15
                off = idx & ((1 << span_log2) - 1)
                within = off & 63
                token = block.token[0]
                for s in range(1, S):
                    token = (ld_sub == s).select(block.token[s], token)
                token = _bpermute(ld_row * 4, token)
                ld_voff = (ld_sub < S).select(token * K + off, fx.Int32(_DROP))
                ld_lds = (
                    act_lds
                    + (off >> 6) * SLOT
                    + ld_sub * 1024
                    + ld_row * 64
                    + (((within >> 4) ^ ((ld_row >> 1) & 3)) << 4)
                    + (within & 15)
                )
                parts.append((ld_voff, ld_lds))

            def load_a(kb):
                aux = SYS if AG else 0
                return [_load(x_rsrc, v, kb * 64, chunk // 4, aux) for v, _ in parts]

            def write_a(kb, loads):
                for (_, address), words in zip(parts, loads):
                    _lds_store(address + (kb % RING) * SLOT, words)

        else:
            # Ring slot [sub-block][row][64 B], row t's 16-byte chunks XOR-swizzled by (t >> 1) & 3 (writers, readers).
            within = (wave * (64 * LOADER) + lane * LOADER) & 1023
            ld_sub = (wave * (64 * LOADER)) >> 10
            ld_row = within >> 6
            ld_chunk = (within >> 4) & 3
            token = block.token[0]
            for s in range(1, S):
                token = (ld_sub == s).select(block.token[s], token)
            token = _bpermute(ld_row * 4, token)
            ld_voff = (ld_sub < S).select(token * K + (within & 63), fx.Int32(_DROP))
            ld_lds = (
                act_lds
                + ld_sub * 1024
                + ld_row * 64
                + ((ld_chunk ^ ((ld_row >> 1) & 3)) << 4)
                + (within & 15)
            )
            ld_slots = [ld_lds + p * SLOT for p in range(RING)]
            if LOADERS < W:
                scratch = act_lds + RING * SLOT + lane * LOADER
                ld_slots = [(wave < LOADERS).select(a, scratch) for a in ld_slots]

            def load_a(kb):
                return _load(x_rsrc, ld_voff, kb * 64, LOADER // 4)

            def write_a(kb, words):
                _lds_store(ld_slots[kb % RING], words)

        row = lane & 15
        rd_lds = act_lds + row * 64 + (((lane >> 4) ^ ((row >> 1) & 3)) << 4)

        def read_a(kb):
            xs = [_lds_vec(rd_lds + (kb % RING) * SLOT + s * 1024, 4) for s in range(S)]
            return [(_pack64(x[0], x[1]), _pack64(x[2], x[3])) for x in xs]

        if W16:
            # Step 2kc + h, lane group g: 16-byte chunk 2(g % 2) + h of ring slot 2kc + g // 2 (K 128kc + 32g + 16h),
            # MMA c = 2h, 2h + 1; slots 2kc, 2kc + 1 share a barrier interval (SYNC even).
            rd16 = [
                act_lds
                + (lane >> 5) * SLOT
                + row * 64
                + (((((lane >> 4) & 1) * 2 + h) ^ ((row >> 1) & 3)) << 4)
                for h in range(2)
            ]

            def read_a(kb):
                base = rd16[kb % 2] + ((kb - kb % 2) % RING) * SLOT
                xs = [_lds_vec(base + s * 1024, 4) for s in range(S)]
                return [(_pack64(x[0], x[1]), _pack64(x[2], x[3])) for x in xs]

        # Activations go first in each step: waiting for them never waits for later weights (vmcnt order).
        P = min(PREFETCH, KB)
        # Shared steps load twice the routed bytes: as many bytes in flight from fewer steps ahead.
        PW = min(P, 2) if shared else P
        if AG:
            # Fused entry: chunk c's flags (lane: source lane // NP, pusher lane % NP) are read one chunk ahead and
            # waited for before its first activation load; the weights go first (they wait for nothing).
            ag_flags, ag_want, ag_limit, ag_err, ag_rank = ag
            ag_live = (lane < AG * NP) & (lane // NP != ag_rank)

            def ag_flag(c):
                at = (F0 + c * (AG * NP) + lane) * 4
                return fx.Int32(_load_if(ag_flags, ag_live, at, 1, aux=SYS)[0])

            def ag_pending(seen):
                return _ballot_any(ag_live & (seen != ag_want))

            def ag_spin(c):
                late = _spin(lambda: ag_pending(ag_flag(c)), ag_limit)
                _report_timeout(late & (lane == 0), ag_err, ERR_ENTRY)

            ag_seen = {AG_FROM: ag_flag(AG_FROM)}
            plain_load_a = load_a

            def load_a(kb):
                if kb % 16 == 0 and kb // 16 >= AG_FROM:
                    c = kb // 16
                    _when(ag_pending(ag_seen.pop(c)), lambda: ag_spin(c))
                    if c + 1 < CH:
                        ag_seen[c + 1] = ag_flag(c + 1)
                return plain_load_a(kb)

            stages = [load_w(kb) for kb in range(PW)]
        if ACT_STEPS > 1:
            acts = {
                kb: load_a(kb) for kb in range(0, min(2 * ACT_STEPS, KB), ACT_STEPS)
            }
        else:
            acts = {kb: load_a(kb) for kb in range(P)}
        if not AG:
            stages = [load_w(kb) for kb in range(PW)]
        for kb in range(0, min(SYNC, KB), ACT_STEPS):
            write_a(kb, acts.pop(kb))
        _lds_barrier()
        acc = [[_zeros() for _ in range(S)] for _ in range(2)]
        deltas = None

        def decode(kb, p):
            w, d = stages[kb]
            lut_deltas = (d if d is not None else deltas)[p]
            if LUT_LDS:
                lut = _lut_at(lut_lds, lut_deltas, kb % 4)
            else:
                lut = fp8_lut(lut_deltas, fx.Uint32((kb % 4) * 0x01010101))
            return _decode_pair(w[2 * p : 2 * p + 2], lut)

        if W16:
            deltas16, luts16 = [None, None], [None, None]

            # Step 2kc + h of key p: words 2h, 2h + 1 of block kc; one table per key and block, taken at h = 0.
            def decode(kb, p):
                kc, h = kb // 2, kb % 2
                w, d = stages[2 * kc + p]
                if h == 0:
                    if d is not None:
                        deltas16[p] = d
                    if LUT_LDS:
                        luts16[p] = _lut_at(lut_lds, deltas16[p], kc % 4)
                    else:
                        sel = fx.Uint32((kc % 4) * 0x01010101)
                        luts16[p] = fp8_lut(deltas16[p], sel)
                return _decode_pair(w[2 * h : 2 * h + 2], luts16[p])

        if shared:

            def decode(kb, p):
                w = stages[kb][0][p]
                return [_pack64(w[0], w[1]), _pack64(w[2], w[3])]

        AHEAD = S == 4
        ahead = None
        for kb in range(KB):
            if ACT_STEPS > 1:
                if kb % ACT_STEPS == 0 and kb + 2 * ACT_STEPS < KB:
                    acts[kb + 2 * ACT_STEPS] = load_a(kb + 2 * ACT_STEPS)
                if kb + PW < KB:
                    stages.append(load_w(kb + PW))
            elif kb + P < KB:
                acts[kb + P] = load_a(kb + P)
                if kb + PW < KB:
                    stages.append(load_w(kb + PW))
            elif kb + PW < KB:
                stages.append(load_w(kb + PW))
            d = stages[kb][1]
            if d is not None and not W16:
                deltas = d
            if AHEAD:
                ops = ahead if kb else [decode(kb, p) for p in range(2)]
                if kb + 1 < KB:
                    ahead = [decode(kb + 1, p) for p in range(2)]
            # Step k + SYNC goes into the slot of step k - SYNC, read before the last barrier.
            if ACT_STEPS == 1 and kb + SYNC < KB:
                write_a(kb + SYNC, acts.pop(kb + SYNC))
            b = read_a(kb)
            if W16 and AHEAD:
                # Sub-block outer: each sub-block's activations die after its 4 MMAs (block 64 at 4 waves / SIMD).
                for s in range(S):
                    for p in range(2):
                        for c in range(2):
                            acc[p][s] = _mfma(ops[p][c], b[s][c], acc[p][s])
            else:
                for p in range(2):
                    row = ops[p] if AHEAD else decode(kb, p)
                    for s in range(S):
                        for c in range(2):
                            acc[p][s] = _mfma(row[c], b[s][c], acc[p][s])
            if not W16:
                stages[kb] = None
            elif kb % 2:
                stages[kb - 1] = stages[kb] = None
            if ACT_STEPS > 1 and (kb + 1) % ACT_STEPS == 0 and kb + 1 < KB:
                # The next group goes into the slots of the previous one, read before the last barrier.
                write_a(kb + 1, acts.pop(kb + 1))
            if kb + 1 < KB and (kb + 1) % SYNC == 0:
                _lds_barrier()
            if AHEAD:
                for _ in range(4 * S):
                    rocdl.sched_group_barrier(0x008, 1, 0)
                    rocdl.sched_group_barrier(0x002, 3, 0)
            rocdl.sched_barrier(0)

        # MFMA row R of chain p is channel 2(R & 7) + p of the gate (R < 8) or up block; lanes l, l ^ 32 swap halves.
        is_up = lane >= 32
        partner = (lane ^ 32) * 4
        gates, ups = [], []
        for s in range(S):
            if W16:
                # Key p's MFMA row 4q + v (lane 16q + t) is channel 4q + v of the gate (p 0) / up block.
                gates.append([acc[0][s][v] for v in range(4)])
                ups.append([acc[1][s][v] for v in range(4)])
                continue
            even, odd = acc[0][s], acc[1][s]
            vals = [x for v in range(4) for x in (even[v], odd[v])]
            gate, up = _swap_halves(vals, is_up, partner)
            gates.append(gate)
            ups.append(up)
        chan_off = ((lane >> 4) & 1) * 8 + (lane >> 5) * 4
        if W16:
            chan_off = (lane >> 4) * 4
        ws_base = _address(p_w_scale)
        if not shared:
            ws_base = ws_base + fx.Int64(expert) * (N * 4)
        ws_rsrc = _rsrc(ws_base, N * 4)
        xs_rsrc = _rsrc(_address(p_x_scale), M * 4)
        x_scale = [_f32(_load(xs_rsrc, t * 4, 0, 1)[0]) for t in block.token]
        channel = rb * 16 + chan_off
        gate_scale = [_f32(v) for v in _load(ws_rsrc, channel * 4, 0, 4)]
        up_scale = [_f32(v) for v in _load(ws_rsrc, (channel + I) * 4, 0, 4)]
        values = []
        for s in range(S):
            row = []
            for v in range(4):
                g = gates[s][v] * gate_scale[v] * x_scale[s]
                u = ups[s][v] * up_scale[v] * x_scale[s]
                g, u = swiglu_clamp(g, u, SWIGLU_LIMIT)
                row.append(fx.Float32(_silu_mul(g, u)))
            values.append(row)
        if QOUT:
            q_rows(S, values, block, channel, lane, wave, group, M, act_lds, qargs, qs)
            return
        out_rsrc = _rsrc(_address(p_out), M * (TOPK * I * 4))
        for s in range(S):
            token = block.token[s]
            offset = ((token * TOPK + block.slot[s]) * I + channel) * 4
            offset = (token < M).select(offset, fx.Int32(_DROP))
            words = Vec.from_elements(values[s], fx.Float32).bitcast(fx.Uint32)
            _store(out_rsrc, words, offset)
            if PB:
                # The owner of real block NB - PB + i zeroes padded block NB + i (the Down reads them as 0).
                pad = (rb >= NB - PB).select(offset + PB * 64, fx.Int32(_DROP))
                _store(out_rsrc, [fx.Uint32(0)] * 4, pad)

    SH_PTR = fx.Pointer if SHARED else fx.Constexpr
    AGP = fx.Pointer if AG else fx.Constexpr
    AGI = fx.Int32 if AG else fx.Constexpr
    QP = fx.Pointer if QOUT else fx.Constexpr
    QI = fx.Int32 if QOUT else fx.Constexpr
    QLP = fx.Pointer if QLAND else fx.Constexpr
    QPP = fx.Pointer if QPUSH else fx.Constexpr
    QPI = fx.Int32 if QPUSH else fx.Constexpr
    NAME = "a8w4_gateup_stream" + ("_sh" if SHARED else "") + ("_ag" if AG else "") + ("_q" if QOUT else "")
    NAME += "_h" if QLAND else ""
    NAME += "_h_ar" if QPUSH else ""

    @flyc.kernel(
        known_block_size=[64 * W, 1, 1],
        name=swiglu_kernel_name(NAME, SWIGLU_LIMIT),
    )
    def a8w4_gateup_stream(
        p_x: fx.Pointer,
        p_w: fx.Pointer,
        p_d: fx.Pointer,
        p_out: fx.Pointer,
        p_sorted_ids: fx.Pointer,
        p_sorted_experts: fx.Pointer,
        p_num_valid: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_x_scale: fx.Pointer,
        p_unused: fx.Pointer,  # unread: keeps the kernel argument layout
        M: fx.Int32,
        rows: fx.Int32,
        p_sw: SH_PTR = None,
        p_ss: SH_PTR = None,
        p_tab: AGP = None,
        p_epoch: AGP = None,
        p_err: AGP = None,
        m: AGI = None,
        rank: AGI = None,
        limit: AGI = None,
        p_qs: QP = None,
        p_qsync: QP = None,
        p_qerr: QP = None,
        qlimit: QI = None,
        p_qcs: QLP = None,
        p_ptab: QPP = None,
        p_ppar: QPP = None,
        qpar: QPI = None,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        group = fx.Int32(gpu.block_id("x"))
        blk = fx.Int32(gpu.block_id("y"))
        ag = None
        if const_expr(AG):
            tab = _rsrc(_address(p_tab), 2 * AG * 8)
            want = fx.Int32(_s_load(p_epoch, 0)) & _EPOCH_BITS
            pusher = group + blk * G
            _when(
                (blk < PROWS) & (pusher < NP),
                lambda: ag_push(pusher, lane, wave, tid, m, rank, tab, want),
            )
            failed = fx.Int32(_load(_rsrc(_address(p_err), 4), 0, 0, 1, aux=SYS)[0])
            ag = (
                _rsrc(_entry(tab, AG, 1, rank), FLAG_BYTES),
                want,
                (failed != fx.Int32(0)).select(fx.Int32(0), limit),
                p_err,
                rank,
            )
            blk = blk - PROWS
        if const_expr(RXCD):
            group, blk = _xcd_routed(group, blk, M, BLOCK_M, G, RXCD, X_DEV, SHARED)
        if const_expr(SHARED and SPREAD):
            blk = _spread(blk, rows, M, BLOCK_M, SPREAD)
        if const_expr(SHARED and XCDS and not SPREAD):
            group, blk = _xcd_shared(group, blk, M, BLOCK_M, NB // W, XCDS)
        lut_bytes = _LUT_LDS if LUT_LDS else 0
        lds = _lds_base(lut_bytes + ACT_LDS)
        if const_expr(LUT_LDS):
            _lut_table(lds, lane)
        act_lds = lds + lut_bytes
        live, block = _block_head(
            blk, BLOCK_M, M, lane, p_sorted_ids, p_sorted_experts, p_num_valid, rows
        )
        if const_expr(AG):
            live = (fx.Int32(gpu.block_id("y")) < PROWS).select(fx.Int32(0), live)
        ptrs = (p_x, p_w, p_d, p_out, p_w_scale, p_x_scale)
        qargs = None
        if const_expr(QOUT):
            qargs = (p_out, p_qs, p_qsync, p_qerr, qlimit, rows // BLOCK_M, blk, p_qcs)
            if const_expr(QPUSH):
                qargs = (*qargs, p_ptab, p_ppar, qpar)
        if const_expr(SHARED):
            ptrs_s = (p_x, p_sw, p_sw, p_out, p_ss, p_x_scale)
            routed = block.expert != E
            for subs in range_constexpr(1, BLOCK_M // 16 + 1):
                if (live == subs) & routed:
                    body(
                        subs,
                        lds,
                        act_lds,
                        _first(block, subs),
                        lane,
                        wave,
                        group,
                        M,
                        ptrs,
                        ag=ag,
                        qargs=qargs,
                    )
                if (live == subs) & (block.expert == E):
                    body(
                        subs,
                        lds,
                        act_lds,
                        _first(block, subs),
                        lane,
                        wave,
                        group,
                        M,
                        ptrs_s,
                        True,
                        ag=ag,
                        qargs=qargs,
                    )
        else:
            for subs in range_constexpr(1, BLOCK_M // 16 + 1):
                if live == subs:
                    body(
                        subs,
                        lds,
                        act_lds,
                        _first(block, subs),
                        lane,
                        wave,
                        group,
                        M,
                        ptrs,
                        ag=ag,
                        qargs=qargs,
                    )

    def grid(a):
        blocks = sorted_blocks(a["M"], a["task_num"], TOPK, E)
        if RXCD:
            blocks = _routed_rows(blocks, a["M"], BLOCK_M, RXCD, X_DEV, SHARED)
        return (NB // W, blocks + PROWS if AG else blocks, 1)

    return launcher(
        a8w4_gateup_stream,
        grid,
        (64 * W, 1, 1),
        extra=("task_num",),
        derived={
            "p_unused": lambda a: a["p_x_scale"],
            "rows": lambda a: a["task_num"] * BLOCK_M,
        },
        attrs={"rocdl.waves_per_eu": WAVES_PER_EU} if WAVES_PER_EU else None,
    )


# Sorting: 256 routes per piece, 4096 per histogram round, at most 64 sorting workgroups (more pieces each).
_PREP_PIECE = 256
_PREP_ROUND = 4096
_PREP_SORT_WGS = 64


def stream_prep_sizes(M, TOPK, E, BM):
    """(sorting workgroups, sorted-row capacity, block capacity) of compile_stream_prep for M tokens."""
    routes = M * TOPK
    blocks = (routes + min(E, routes) * (BM - 1)) // BM
    pieces = -(-routes // _PREP_PIECE)
    span = max(1, -(-pieces // _PREP_SORT_WGS))
    return -(-pieces // span), blocks * BM, blocks


def _lds_word(address):
    return fx.Int32(llvm.load(fx.Int32.ir_type, _lds(address), alignment=4))


def _lds_put(address, value):
    llvm.store(fx.Int32(value).ir_value(), _lds(address), alignment=4)


def _lds_inc(address):
    return fx.Int32(
        llvm.AtomicRMWOp(
            llvm.AtomicBinOp.add,
            _lds(address),
            fx.Int32(1).ir_value(),
            llvm.AtomicOrdering.monotonic,
            syncscope="workgroup",
            alignment=4,
        ).result
    )


def compile_stream_prep(
    *,
    H,
    TOPK,
    E,
    BM,
    ZERO=False,
    SHARED=False,
    QUANT=True,
    LOCAL_SHARED=False,
    FUSED=False,
    DET=False,
    SPLIT=0,
    ENTRY=None,
    CSTART=False,
):
    """Launcher of the stream / prefill front end (topk_ids int32 [M, TOPK], topk_weight f32 [M, TOPK], x BF16 [M, H],
    sorted_ids, sorted_weights, sorted_expert_ids, num_valid int32 [2], loc_ids int32 [M, TOPK], xq FP8 [M, H], xs f32
    [M], out BF16 [M, H], M, sorting workgroups, rows, stream; stream_prep_sizes): moe_sorting of BM-row blocks in
    aiter's format (token | slot << 24; every route kept, repeated ids too; experts padded to whole blocks with token
    M, weight 0; num_valid = [padded rows, M]; the order within an expert is not deterministic), x quantized per row
    (H % 512 == 0), with ZERO out zeroed. SHARED: the last column is never sorted (loc -1; LOCAL_SHARED: loc's last
    column is left alone, another stream writes it). FUSED (SHARED): the last column as the first ceil(M / BM)
    blocks, of expert E: token t at sorted row t with weight topk_weight[t, -1] where the shared expert is live (the
    first id >= 0, the last E), else 0; loc[t, -1] = t where live, else -1; the routed blocks follow (rows: their
    capacity plus these). QUANT False: sort only. DET: the order within an expert is the routes' (token, slot) order,
    the same on every rank (each 256-route piece ranked by wave counts and an in-wave lane scan, not LDS atomics).
    ENTRY = (WORLD, HEAD) (not QUANT, FUSED, SPLIT 0; kernels.md 3.1 A / B): the DP entry fused in -- launcher args
    (..., rows, x, ids_local, tw_local, tab, epoch, err, m, rank, limit, nwg, stream) after the others, ids / w / xq /
    xs being this rank's entry inbox (Workspace.entry_views) and nwg = ag_grid(m, <= AG_SORT_NWG): the first nwg
    workgroups are cross_rank.compile_quant_ag's (DIRECT, HEAD) with the routes first (quant_ag_body SORT), the
    sorting and shared-row workgroups (< AG_SORT_GEN) read the routes once every rank's landed (ag_sort_arrive).
    CSTART (DET, FUSED, SPLIT 0; the stream tier's H-split): one more launch argument cs int32 [blocks + 1] after the
    others: cs[b] = the rows with a token < M (valid) before sorted block b, cs[blocks] = all of them
    (a block's valid rows are its first ones: they are the compact rows cs[b] .. cs[b + 1] - 1)."""
    assert H % 512 == 0, f"H={H} must be a multiple of 512"
    assert not CSTART or (DET and FUSED and SPLIT == 0), (CSTART, DET, FUSED, SPLIT)
    assert BM & (BM - 1) == 0, f"BM={BM} must be a power of two"
    assert QUANT or not ZERO
    assert SHARED or not LOCAL_SHARED
    assert SHARED or not FUSED
    assert not (FUSED and LOCAL_SHARED)
    # SPLIT (DET, not QUANT; L8): 1 -- each sorting workgroup counts only its own pieces' routes per expert into xq
    # (int32 [n_sort, 256 EPT]); 2 -- the sort taking those counts (every workgroup's sums, those before its pieces)
    # instead of counting every route itself (one launch of 1 before it).
    assert SPLIT == 0 or (DET and not QUANT and not FUSED), (SPLIT, DET, QUANT, FUSED)
    assert ENTRY is None or (FUSED and not QUANT and SPLIT == 0), (ENTRY, FUSED, QUANT, SPLIT)
    RAUX = SYS if ENTRY else 0  # the routes: written by other workgroups of this launch (ENTRY)
    chunks = H // 512
    LOG_BM = BM.bit_length() - 1
    EPT = -(-E // 256)  # consecutive experts per thread in the scan
    ES = 256 * EPT
    CNT, BEF, CUR = 0, ES + 64, 2 * (ES + 64)
    WTOT = 3 * (ES + 64)
    ZERO_ROUNDS = -(-2 * (ES + 64) // 256)
    LDS_WORDS = max(WTOT + (8 if CSTART else 4), 256 * ZERO_ROUNDS)  # CSTART: the valid rows' wave totals too
    if DET:
        WC = LDS_WORDS  # DET: each wave's count of a piece's routes per expert [4][ES], then 64 dummy words
        WC_ROUNDS = -(-(4 * ES + 64) // 256)
        LDS_WORDS = WC + 256 * WC_ROUNDS

    def round_ids(base, tid, ids_rsrc):
        return [
            w
            for u in range(_PREP_ROUND // 1024)
            for w in _load(ids_rsrc, (base + (tid + 256 * u) * 4) * 4, 0, 4, aux=RAUX)
        ]

    def count(lds, base, tid, lane, R, start, words, before):
        for u in range(_PREP_ROUND // 1024):
            for v in range(4):
                i = base + (tid + 256 * u) * 4 + v
                e = fx.Int32(words[4 * u + v])
                ok = (i < R) & (e >= 0) & (e < E)
                if const_expr(SHARED):
                    ok = ok & (i % TOPK != TOPK - 1)
                _lds_inc(lds + ok.select(CNT + e, CNT + ES + lane) * 4)
                if before:
                    _lds_inc(
                        lds + (ok & (i < start)).select(BEF + e, BEF + ES + lane) * 4
                    )

    def histogram(lds, base, tid, lane, R, start, words):
        _when(
            base < start,
            lambda: count(lds, base, tid, lane, R, start, words, True),
            lambda: count(lds, base, tid, lane, R, start, words, False),
        )

    def wave_scan(lane, local):
        incl = local
        for d in (1, 2, 4, 8, 16, 32):
            other = _bpermute((lane - d) * 4, incl)
            incl = incl + (lane >= d).select(other, fx.Int32(0))
        return incl

    def scan(lds, tid, lane, wave, shift, M=None):
        counts = [_lds_word(lds + (CNT + tid * EPT + k) * 4) for k in range(EPT)]
        padded = [((c + (BM - 1)) >> LOG_BM) << LOG_BM for c in counts]
        local = padded[0]
        for p in padded[1:]:
            local = local + p
        incl = wave_scan(lane, local)
        _lds_put(lds + (lane == 63).select(WTOT + wave, CNT + ES + lane) * 4, incl)
        if CSTART:
            # the valid rows' scan too: the routed experts' compact rows after the M shared ones
            ulocal = counts[0]
            for c in counts[1:]:
                ulocal = ulocal + c
            uincl = wave_scan(lane, ulocal)
            _lds_put(lds + (lane == 63).select(WTOT + 4 + wave, CNT + ES + lane) * 4, uincl)
        gpu.barrier()
        totals = [_lds_word(lds + (WTOT + w) * 4) for w in range(4)]
        starts = None
        if CSTART:
            utotals = [_lds_word(lds + (WTOT + 4 + w) * 4) for w in range(4)]
            ustart = uincl - ulocal + M
            for w in range(3):
                ustart = ustart + (wave > w).select(utotals[w], fx.Int32(0))
            starts = []
            for k in range(EPT):
                starts.append(ustart)
                ustart = ustart + counts[k]
            starts.append(utotals[0] + utotals[1] + utotals[2] + utotals[3] + M)
        offset = incl - local
        if FUSED:
            offset = offset + shift
        for w in range(3):
            offset = offset + (wave > w).select(totals[w], fx.Int32(0))
        offsets = []
        for k in range(EPT):
            offsets.append(offset)
            offset = offset + padded[k]
            e = tid * EPT + k
            _lds_put(lds + (CUR + e) * 4, offsets[k] + _lds_word(lds + (BEF + e) * 4))
        total = totals[0] + totals[1] + totals[2] + totals[3]
        if CSTART:
            return counts, padded, offsets, total, starts
        return counts, padded, offsets, total

    def scatter(lds, lane, R, i, ids, weights, sid_rsrc, sw_rsrc, loc_rsrc):
        e = fx.Int32(ids)
        ok = (i < R) & (e >= 0) & (e < E)
        if const_expr(SHARED):
            ok = ok & (i % TOPK != TOPK - 1)
        pos = _lds_inc(lds + ok.select(CUR + e, CUR + ES + lane) * 4)
        token = i // TOPK
        row = ok.select(pos * 4, fx.Int32(_DROP))
        _store(sid_rsrc, [fx.Uint32(token | ((i - token * TOPK) << 24))], row)
        _store(sw_rsrc, [fx.Uint32(weights)], row)
        keep = i < R
        if const_expr(LOCAL_SHARED or FUSED):
            keep = keep & (i % TOPK != TOPK - 1)
        _store_if(loc_rsrc, [fx.Uint32(ok.select(pos, fx.Int32(-1)))], keep, i * 4)

    def scatter_det(lds, lane, wave, R, i, ids, weights, sid_rsrc, sw_rsrc, loc_rsrc):
        # The piece's routes ranked in thread order: earlier waves' counts of the expert, then the lanes below.
        e = fx.Int32(ids)
        ok = (i < R) & (e >= 0) & (e < E)
        if const_expr(SHARED):
            ok = ok & (i % TOPK != TOPK - 1)
        key = ok.select(e, fx.Int32(-1))
        safe = ok.select(e, fx.Int32(0))
        _lds_inc(lds + ok.select(WC + wave * ES + e, WC + 4 * ES + lane) * 4)
        gpu.barrier()
        counts = [_lds_word(lds + (WC + w * ES + safe) * 4) for w in range(4)]
        before, after, mine = fx.Int32(0), fx.Int32(0), fx.Int32(0)
        for w in range(4):
            before = before + (wave > w).select(counts[w], fx.Int32(0))
            after = after + (wave < w).select(counts[w], fx.Int32(0))
            mine = mine + (wave == w).select(counts[w], fx.Int32(0))
        def lower(j, st):
            other = fx.Int32(rocdl.readlane(fx.Int32.ir_type, key.ir_value(), j.ir_value()))
            return [st[0] + ((other == key) & (lane > j)).select(fx.Int32(1), fx.Int32(0))]

        rank = _loop_carry(0, 64, 1, [fx.Int32(0)], lower)[0]
        pos = _lds_word(lds + (CUR + safe) * 4) + before + rank
        token = i // TOPK
        row = ok.select(pos * 4, fx.Int32(_DROP))
        _store(sid_rsrc, [fx.Uint32(token | ((i - token * TOPK) << 24))], row)
        _store(sw_rsrc, [fx.Uint32(weights)], row)
        keep = i < R
        if const_expr(LOCAL_SHARED or FUSED):
            keep = keep & (i % TOPK != TOPK - 1)
        _store_if(loc_rsrc, [fx.Uint32(ok.select(pos, fx.Int32(-1)))], keep, i * 4)
        last = ok & (rank == mine - 1) & (after == 0)
        gpu.barrier()
        _lds_put(lds + last.select(CUR + safe, WC + 4 * ES + lane) * 4, pos + 1)
        _lds_put(lds + ok.select(WC + wave * ES + safe, WC + 4 * ES + lane) * 4, fx.Int32(0))
        gpu.barrier()

    def count_only(tid, lane, wg, lds, p_ids, p_cnt, M, n_sort):
        # SPLIT 1: this workgroup's pieces' routes per expert -> cnt[wg, :]
        R = M * TOPK
        span = ((R + (_PREP_PIECE - 1)) // _PREP_PIECE + n_sort - 1) // n_sort
        start = wg * span * _PREP_PIECE
        ids_rsrc = _rsrc(_address(p_ids), (R * 4 + 15) & -16)
        for j in range_constexpr(-(-(ES + 64) // 256)):
            _lds_put(lds + (CNT + tid + 256 * j) * 4, 0)
        gpu.barrier()

        def piece(u, own):
            i = start + u * _PREP_PIECE + tid
            following = fx.Int32(_load(ids_rsrc, (i + _PREP_PIECE) * 4, 0, 1)[0])
            e = own[0]
            ok = (i < R) & (e >= 0) & (e < E)
            if const_expr(SHARED):
                ok = ok & (i % TOPK != TOPK - 1)
            _lds_inc(lds + ok.select(CNT + e, CNT + ES + lane) * 4)
            return [following]

        _loop_carry(0, span, 1, [fx.Int32(_load(ids_rsrc, (start + tid) * 4, 0, 1)[0])], piece)
        gpu.barrier()
        cnt_rsrc = _rsrc(_address(p_cnt), n_sort * (ES * 4))
        for j in range_constexpr(ES // 256):
            e = tid + 256 * j
            _store(cnt_rsrc, [fx.Uint32(_lds_word(lds + (CNT + e) * 4))], (wg * ES + e) * 4)

    def shared_rows(k, tid, M, sb_rows, ids_rsrc, w_rsrc, sid_rsrc, sw_rsrc, se_rsrc, loc_rsrc, cs_rsrc=None):
        # Sorted row p of the shared blocks: token p (padding: M), its weight where live, loc's last column.
        p = k * 256 + tid
        real = p < M
        last = p * TOPK + (TOPK - 1)
        first_id = fx.Int32(_load_if(ids_rsrc, real, p * TOPK * 4, 1, aux=RAUX)[0])
        last_id = fx.Int32(_load_if(ids_rsrc, real, last * 4, 1, aux=RAUX)[0])
        weight = _load_if(w_rsrc, real, last * 4, 1, aux=RAUX)[0]
        live = real & (first_id >= 0) & (last_id == E)
        inside = p < sb_rows
        token = real.select(p | ((TOPK - 1) << 24), M)
        _store_if(sid_rsrc, [fx.Uint32(token)], inside, p * 4)
        _store_if(sw_rsrc, [live.select(weight, fx.Uint32(0))], inside, p * 4)
        _store_if(loc_rsrc, [fx.Uint32(live.select(p, fx.Int32(-1)))], real, last * 4)
        head = inside & ((p & (BM - 1)) == 0)
        _store_if(se_rsrc, [fx.Uint32(E)], head, (p >> LOG_BM) * 4)
        if cs_rsrc is not None:
            _store_if(cs_rsrc, [fx.Uint32(p)], head, (p >> LOG_BM) * 4)

    def quant(q, lane, wave, M, p_x, p_xq, p_xs, p_out):
        row = q * 4 + wave
        live = row < M
        in_rsrc = _rsrc(_address(p_x), M * (H * 2))
        values = []
        for c in range(chunks):
            for word in _load_if(
                in_rsrc, live, row * (H * 2) + (c * 64 + lane) * 16, 4
            ):
                values.append((word << 16).bitcast(fx.Float32))
                values.append((word & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32))
        amax = _lanes_max(_abs_bits_max(values), (32, 16, 8, 4, 2, 1)).bitcast(
            fx.Float32
        )
        scale = _row_scale(amax)
        quantize = _quantizer(scale, 1)
        quads = [values[k : k + 4] for k in range(0, len(values), 4)]
        fast = [_fp8_word_q(*[quantize(v) for v in quad]) for quad in quads]
        slow = fx.Int64(rocdl.ballot(T.i64, _raw(_fast_div_ok(amax)))) == fx.Int64(0)
        words = _uniform_if(
            slow,
            lambda: [
                _pack_bytes([_fp8_byte(v / scale) for v in quad]) for quad in quads
            ],
            fast,
        )
        out_rsrc = _rsrc(_address(p_xq), M * H)
        zero_rsrc = _rsrc(_address(p_out), M * (H * 2))
        for c in range(chunks):
            _store_if(
                out_rsrc, words[2 * c : 2 * c + 2], live, row * H + (c * 64 + lane) * 8
            )
            if ZERO:
                _store_if(
                    zero_rsrc,
                    [fx.Uint32(0)] * 4,
                    live,
                    row * (H * 2) + (c * 64 + lane) * 16,
                )
        _store_if(
            _rsrc(_address(p_xs), M * 4),
            [scale.bitcast(fx.Uint32)],
            live & (lane == 0),
            row * 4,
        )

    KNAME = {0: "a8w4_stream_prep_det", 1: "a8w4_stream_sort_det_count", 2: "a8w4_stream_sort_det_split"}[SPLIT]
    if ENTRY:
        KNAME = entry_name(ENTRY[1], DET)
        push = quant_ag_body(WORLD=ENTRY[0], H=H, WIDTH=TOPK, DIRECT=True, HEAD=ENTRY[1], SORT=True)
    EP = fx.Pointer if ENTRY else fx.Constexpr
    EI = fx.Int32 if ENTRY else fx.Constexpr
    CS_PTR = fx.Pointer if CSTART else fx.Constexpr

    @flyc.kernel(known_block_size=[256, 1, 1], **({"name": KNAME} if DET or ENTRY else {}))
    def a8w4_stream_prep(
        p_ids: fx.Pointer,
        p_w: fx.Pointer,
        p_x: fx.Pointer,
        p_sid: fx.Pointer,
        p_sw: fx.Pointer,
        p_se: fx.Pointer,
        p_nv: fx.Pointer,
        p_loc: fx.Pointer,
        p_xq: fx.Pointer,
        p_xs: fx.Pointer,
        p_out: fx.Pointer,
        M: fx.Int32,
        n_sort: fx.Int32,
        rows: fx.Int32,
        p_xl: EP = None,
        p_idl: EP = None,
        p_twl: EP = None,
        p_tab: EP = None,
        p_epoch: EP = None,
        p_err: EP = None,
        m: EI = None,
        rank: EI = None,
        limit: EI = None,
        nwg: EI = None,
        p_cs: CS_PTR = None,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        wg = fx.Int32(gpu.block_id("x"))
        if const_expr(ENTRY):
            # The push workgroups launch first; the sorting, then the shared-row ones (n_like) are numbered from 0.
            n_like = n_sort + ((((M + (BM - 1)) >> LOG_BM) << LOG_BM) + 255) // 256
            entry_sync = (ENTRY[0], p_tab, p_epoch, p_err, rank, limit, nwg)
            wg = (wg < nwg).select(wg + n_like, wg - nwg)
        lds = _lds_base(LDS_WORDS * 4)
        cs_rsrc = None
        if const_expr(CSTART):
            cs_rsrc = _rsrc(_address(p_cs), ((rows >> LOG_BM) + 1) * 4)
        sb_rows = None
        if const_expr(FUSED):
            sb_rows = ((M + (BM - 1)) >> LOG_BM) << LOG_BM
        if const_expr(SPLIT == 1):
            count_only(tid, lane, wg, lds, p_ids, p_xq, M, n_sort)
        elif wg < n_sort:
            R = M * TOPK
            span = ((R + (_PREP_PIECE - 1)) // _PREP_PIECE + n_sort - 1) // n_sort
            start = wg * span * _PREP_PIECE
            ids_rsrc = _rsrc(_address(p_ids), (R * 4 + 15) & -16)
            w_rsrc = _rsrc(_address(p_w), (R * 4 + 15) & -16)
            sid_rsrc = _rsrc(_address(p_sid), rows * 4)
            sw_rsrc = _rsrc(_address(p_sw), rows * 4)
            se_rsrc = _rsrc(_address(p_se), (rows >> LOG_BM) * 4)
            loc_rsrc = _rsrc(_address(p_loc), R * 4)
            if const_expr(ENTRY):
                ag_sort_arrive(*entry_sync, wg, n_like)
            first = [
                _load(ids_rsrc, (start + tid) * 4, 0, 1, aux=RAUX)[0],
                _load(w_rsrc, (start + tid) * 4, 0, 1, aux=RAUX)[0],
            ]
            for j in range_constexpr(ZERO_ROUNDS):
                _lds_put(lds + (tid + 256 * j) * 4, 0)
            if const_expr(DET):
                for j in range_constexpr(WC_ROUNDS):
                    _lds_put(lds + (WC + tid + 256 * j) * 4, 0)
            gpu.barrier()
            if const_expr(SPLIT == 2):
                # every sorting workgroup's counts of this thread's experts: all of them, those before this one's
                cnt_rsrc = _rsrc(_address(p_xq), n_sort * (ES * 4))
                tot, bef = [fx.Int32(0)] * EPT, [fx.Int32(0)] * EPT
                for w in range_constexpr(_PREP_SORT_WGS):
                    got = _load_if(cnt_rsrc, n_sort > w, (w * ES + tid * EPT) * 4, EPT)
                    for k in range_constexpr(EPT):
                        c = fx.Int32(got[k])
                        tot[k] = tot[k] + c
                        bef[k] = bef[k] + (wg > w).select(c, fx.Int32(0))
                for k in range_constexpr(EPT):
                    _lds_put(lds + (CNT + tid * EPT + k) * 4, tot[k])
                    _lds_put(lds + (BEF + tid * EPT + k) * 4, bef[k])
            else:
                for base, ids in range(
                    fx.Int32(0), R, fx.Int32(_PREP_ROUND), init=round_ids(0, tid, ids_rsrc)
                ):
                    ahead = round_ids(fx.Int32(base) + _PREP_ROUND, tid, ids_rsrc)
                    histogram(lds, fx.Int32(base), tid, lane, R, start, list(ids))
                    counted = yield ahead  # noqa: F841
            gpu.barrier()
            if const_expr(CSTART):
                counts, padded, offsets, total, starts = scan(lds, tid, lane, wave, sb_rows, M)
            else:
                counts, padded, offsets, total = scan(lds, tid, lane, wave, sb_rows)
            gpu.barrier()
            for u, own in range(fx.Int32(0), span, fx.Int32(1), init=first):
                i = start + fx.Int32(u) * _PREP_PIECE + tid
                ahead = (i + _PREP_PIECE) * 4
                following = [
                    _load(ids_rsrc, ahead, 0, 1, aux=RAUX)[0],
                    _load(w_rsrc, ahead, 0, 1, aux=RAUX)[0],
                ]
                if const_expr(DET):
                    scatter_det(lds, lane, wave, R, i, own[0], own[1], sid_rsrc, sw_rsrc, loc_rsrc)
                else:
                    scatter(lds, lane, R, i, own[0], own[1], sid_rsrc, sw_rsrc, loc_rsrc)
                placed = yield following  # noqa: F841
            for k in range_constexpr(EPT):
                expert = tid * EPT + k
                owned = (expert < E) & (expert - (expert // n_sort) * n_sort == wg)
                b0 = offsets[k] >> LOG_BM
                b1 = b0 + owned.select(padded[k] >> LOG_BM, fx.Int32(0))
                for b in range(b0, b1):
                    _store(se_rsrc, [fx.Uint32(expert)], b * 4)
                    if const_expr(CSTART):
                        _store(cs_rsrc, [fx.Uint32(starts[k] + (b - b0) * BM)], b * 4)
                p0 = offsets[k] + counts[k]
                p1 = owned.select(offsets[k] + padded[k], p0)
                p4 = (p0 + 3) & -4
                p4 = (p4 < p1).select(p4, p1)
                for p in range(p0, p4):
                    _store(sid_rsrc, [fx.Uint32(M)], p * 4)
                    _store(sw_rsrc, [fx.Uint32(0)], p * 4)
                for p in range(p4, p1, fx.Int32(4)):
                    _store(sid_rsrc, [fx.Uint32(M)] * 4, p * 4)
                    _store(sw_rsrc, [fx.Uint32(0)] * 4, p * 4)
            valid = total
            if const_expr(FUSED):
                valid = total + sb_rows
            _store_if(
                _rsrc(_address(p_nv), 8),
                [fx.Uint32(valid), fx.Uint32(M)],
                (wg == 0) & (tid == 0),
                fx.Int32(0),
            )
            if const_expr(CSTART):
                _store_if(cs_rsrc, [fx.Uint32(starts[EPT])], (wg == 0) & (tid == 0), (valid >> LOG_BM) * 4)
        else:
            if const_expr(FUSED):
                R2 = M * TOPK
                rows_args = (
                    tid,
                    M,
                    sb_rows,
                    _rsrc(_address(p_ids), (R2 * 4 + 15) & -16),
                    _rsrc(_address(p_w), (R2 * 4 + 15) & -16),
                    _rsrc(_address(p_sid), rows * 4),
                    _rsrc(_address(p_sw), rows * 4),
                    _rsrc(_address(p_se), (rows >> LOG_BM) * 4),
                    _rsrc(_address(p_loc), R2 * 4),
                    cs_rsrc,
                )
                if const_expr(QUANT):
                    q = wg - n_sort
                    nq = (M + 3) // 4
                    _when(
                        q < nq,
                        lambda: quant(q, lane, wave, M, p_x, p_xq, p_xs, p_out),
                        lambda: shared_rows(q - nq, *rows_args),
                    )
                elif const_expr(ENTRY):
                    k = wg - n_sort

                    def rows_after_routes():
                        ag_sort_arrive(*entry_sync, wg, n_like)
                        shared_rows(k, *rows_args)

                    entry = (p_xl, p_idl, p_twl, p_xq, p_xs, p_ids, p_w, p_tab, p_epoch, p_err, m, rank, limit, nwg)
                    _when(k < n_like - n_sort, rows_after_routes, lambda: push(*entry, wg - n_like))
                else:
                    shared_rows(wg - n_sort, *rows_args)
            else:
                quant(wg - n_sort, lane, wave, M, p_x, p_xq, p_xs, p_out)

    def grid(a):
        wgs = a["n_sort"] + (a["M"] + 3) // 4 if QUANT else a["n_sort"]
        if FUSED:
            wgs = wgs + ((a["M"] + (BM - 1)) // BM * BM + 255) // 256
        if ENTRY:
            wgs = wgs + a["nwg"]
        return (wgs, 1, 1)

    return launcher(a8w4_stream_prep, grid, (256, 1, 1))


def entry_name(HEAD=None, DET=False):
    """Kernel symbol and last_path label of compile_stream_prep ENTRY = (WORLD, HEAD) (DET: the deterministic sort)."""
    return ag_name(False, HEAD is not None) + "_sort" + ("_det" if DET else "")


# (BLOCK_M, W, K) of the atomic shared Down taking the split layout (_down_layout): one more workgroup per CU.
_LAYOUTS = {(64, 4, 320)}


def _down_layout(K, BLOCK_M, W, SHARE, ATOMIC, LDS_ACTS):
    return (
        bool(SHARE and W > 1 and ATOMIC and not LDS_ACTS)
        and (BLOCK_M, W, K) in _LAYOUTS
    )


def _down_row_bytes(K, K_REAL):
    return K - 32 if K_REAL is not None and K - K_REAL >= 32 else K


def down_stream_lds(K, BLOCK_M, W=1, SHARE=True, R=16, ATOMIC=False, LDS_ACTS=False):
    """LDS bytes of compile_a8w4_down_stream with these arguments."""
    split = _down_layout(K, BLOCK_M, W, SHARE, ATOMIC, LDS_ACTS)
    if not (SHARE and W > 1):
        return _LUT_LDS + W * 1024
    rows = BLOCK_M - 16 if split else BLOCK_M
    return _LUT_LDS + W * R * 64 + rows * (K + 16) + (8 * BLOCK_M if split else 0)


def compile_a8w4_down_stream(
    *,
    N,
    K,
    TOPK,
    BLOCK_M,
    R=16,
    W=1,
    PREFETCH=4,
    SHARE=True,
    E,
    ATOMIC=False,
    LDS_ACTS=False,
    W_AUX=0,
    TP=None,
    K_REAL=None,
    XCDS=XCDS,
    W16=False,
    SHARED=False,
    SPREAD=False,
    SHARED_AUX=0,
    SHARED_XCD=False,
    RXCD=0,
):
    """Streaming Down launcher (x, w, w_delta, out, sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids,
    w_scale, x_scale, M, [loc, final, ctr, tab, epoch, err, rank, tpq, limit,] [shared_w, shared_scale,] task_num,
    stream): x FP8 [M, TOPK, K]
    (K = padded I, % 64), N = H (% 16 R W, R even <= 16), w / w_delta (A8W4 layout), w_scale f32 [E, N], x_scale f32
    [M, TOPK]; out BF16 [task_num * BLOCK_M, N] by sorted row (padding rows untouched), or ATOMIC: added with BF16x2
    atomics into out BF16 [M, N] (zeroed by the caller). SHARE (W > 1): the block's rows loaded once into LDS
    (LDS_ACTS: read from there at every 64-K step). K_REAL: real K of a zero-padded K. TP (a DownTP, W == 4, COPY ==
    ATOMIC): the Down_tp compute role with loc (TP.TOPK columns), final (the summed out), ctr, tab, epoch, err, rank,
    tpq, limit (TP only); XCDS: the device's XCDs (workgroup L runs on XCD L % XCDS). W16: w / w_delta in the 16-byte
    layout (K % 128 == 0; not ATOMIC, K_REAL or the split layout). SHARED (not ATOMIC or K_REAL): blocks of expert E
    are the shared FP8 expert's, shared_w in weights.shared_stream_w2's order of this layout, shared_scale f32 [N].
    SPREAD (SHARED): the shared blocks launched interleaved (1) or last (2); SHARED_AUX: the shared weight loads' cache
    policy bits; SHARED_XCD (SHARED, no TP or SPREAD): the shared blocks' launch ids taken XCD by XCD (_xcd_shared).
    RXCD > 0 (no SPREAD): the routed blocks in XCD chunks of RXCD sorted blocks (_xcd_routed, as the Gate/Up; TP: of
    each column block's compute workgroups, _xcd_routed_tp, NX / NY multiples of XCDS)."""
    assert K % 64 == 0, f"Down K={K} must be a multiple of 64"
    assert not (RXCD and SPREAD), (RXCD, SPREAD)
    assert not (RXCD and TP is not None) or (TP.NX % XCDS == 0 and TP.NY % XCDS == 0), (RXCD, TP)
    assert N % (16 * R * W) == 0, f"Down N={N} must be a multiple of {16 * R * W}"
    assert BLOCK_M in (16, 32, 64), f"BLOCK_M={BLOCK_M} must be 16, 32 or 64"
    assert (
        R <= 16
    ), "one 16-byte load per lane stages at most 16 blocks of channel factors"
    assert R % 2 == 0, "the 16-byte weight loads cover pairs of 16-row blocks"
    KB, KQ = K // 64, delta_dwords(K)
    KL = _down_row_bytes(K, K_REAL)
    TAIL = KL < K
    assert not TAIL or K - K_REAL < 64, f"K={K} with K_REAL={K_REAL}"
    assert not (SHARED and (ATOMIC or TAIL)), (ATOMIC, K_REAL)
    P = min(PREFETCH, R)
    PAIRS = R // 2
    PP = max(min(P // 2, PAIRS - 1), 1)
    W_BYTES, D_BYTES = weight_bytes(N, K), delta_bytes(N, K)
    SHARE = SHARE and W > 1
    LATE_SWAP = KQ >= 3 and not SHARE
    REGION = R * 64 if SHARE else 1024
    LDS_ACTS = LDS_ACTS and SHARE
    KP = K + 16  # LDS row stride: 16-byte reads of 16 rows hit distinct banks
    SUBS = BLOCK_M // 16
    SPLIT = _down_layout(K, BLOCK_M, W, SHARE, ATOMIC, LDS_ACTS)
    ACT_SUBS = SUBS - 1 if SPLIT else SUBS
    ACT_LDS = ACT_SUBS * 16 * KP if SHARE else 0
    PAD_MASK = 16 * (1 << (ACT_SUBS.bit_length() - 1)) - 1
    TABLE = SPLIT
    LDS = _LUT_LDS + W * REGION + ACT_LDS + (8 * BLOCK_M if TABLE else 0)
    assert LDS == down_stream_lds(K, BLOCK_M, W, SHARE, R, ATOMIC, LDS_ACTS)
    assert LDS <= LDS_BYTES, f"Down needs {LDS} B of LDS (K={K})"
    LDS_ACTS = LDS_ACTS or SPLIT
    if W16:
        assert K % 128 == 0 and not (ATOMIC or TAIL or SPLIT), (K, ATOMIC, K_REAL)
        KC, KD = K // 128, delta_dwords_w16(K)
        D_BYTES = delta_bytes_w16(N, K)
        if TP is not None:
            # One workgroup per CU: at two the streamed Down_tp runs slower (kernels.md 3.4 C).
            LDS = max(LDS, LDS_BYTES // 2 + 512)
    ROUTE_AUX = 0
    if TP is not None:
        GPB = N // TP.NSPLIT // (16 * R * W)
        assert W == 4, "the reduce / owner workgroups of TP run four waves"
        assert GPB * TP.NSPLIT * 16 * R * W == N, (N, TP.NSPLIT, R, W)
        assert TP.COPY == int(ATOMIC) and TP.H == N and not (TP.CW or TP.XS), TP
        assert TP.COPY or TP.TOPK in (TOPK, TOPK + 1), (TP.TOPK, TOPK)
        ROUTE_AUX = TP.ROUTE_AUX

    def _tail_act(x_rsrc, r, lane):
        x = _load(
            x_rsrc, r * K + ((lane >> 4) & 1) * 16 + (lane >> 5) * 8, (KB - 1) * 64, 2
        )
        return _pack64(x[0], x[1])

    def body(
        S,
        lut_lds,
        scale_lds,
        act_lds,
        block,
        lane,
        wave,
        group,
        M,
        rows,
        p_x,
        p_w,
        p_d,
        p_out,
        p_sorted_weights,
        p_w_scale,
        p_x_scale,
        shared=False,
    ):
        expert = block.expert
        w_rsrc = _rsrc(_address(p_w) + fx.Int64(expert) * W_BYTES, W_BYTES)
        d_rsrc = _rsrc(_address(p_d) + fx.Int64(expert) * D_BYTES, D_BYTES)
        ws_rsrc = _rsrc(_address(p_w_scale) + fx.Int64(expert) * (N * 4), N * 4)
        pp = PP
        if shared:
            w_rsrc = _rsrc(_address(p_w), N * K)
            ws_rsrc = _rsrc(_address(p_w_scale), N * 4)
        x_rsrc = _rsrc(_address(p_x), M * (TOPK * K))
        xs_rsrc = _rsrc(_address(p_x_scale), M * (TOPK * 4))
        sw_rsrc = _rsrc(_address(p_sorted_weights), rows * 4)
        out_rsrc = _rsrc(_address(p_out), rows * (N * 2))
        rb0 = (group * W + wave) * R
        if W16:
            # Step kb = 2 kc + b: block 2u + b of the pair, 128-K block kc; lane 16g + i: row i, K 32g..32g+31.
            def load_w(u, kb):
                rb = rb0 + 2 * u + kb % 2
                return _load(
                    w_rsrc, lane * 16, (rb * KC + kb // 2) * W16_BLOCK_BYTES, 4, W_AUX
                )

            def load_d(u):
                return [
                    [
                        _load(
                            d_rsrc,
                            lane * 4,
                            ((rb0 + 2 * u + b) * KD + q) * W16_D_BLOCK_BYTES,
                            1,
                            W_AUX,
                        )[0]
                        for q in range(KD)
                    ]
                    for b in range(2)
                ]

        else:
            second = (lane >> 3) & 1
            w_voff = (lane >> 4) * 128 + (lane & 7) * 16 + second * (KB * W_BLOCK_BYTES)
            d_voff = (lane >> 5) * 64 + (lane & 7) * 8 + second * (KQ * D_BLOCK_BYTES)
            # Lanes 16b + i and 16(b ^ 1) + i share delta dwords: one load serves two K groups, swapped across 16 lanes.
            odd = (lane >> 4) & 1
            d_voff_pair = d_voff + odd * D_BLOCK_BYTES
            if TAIL:
                w_voff_tail = w_voff - (lane >> 5) * 256
                hi_half = lane >= 32

            def load_w(u, kb):
                return _load(
                    w_rsrc,
                    w_voff_tail if TAIL and kb == KB - 1 else w_voff,
                    ((rb0 + 2 * u) * KB + kb) * W_BLOCK_BYTES,
                    4,
                    W_AUX,
                )

            def load_d(u):
                return [
                    _load(
                        d_rsrc,
                        d_voff_pair if q + 1 < KQ else d_voff,
                        ((rb0 + 2 * u) * KQ + q) * D_BLOCK_BYTES,
                        2,
                        W_AUX,
                    )
                    for q in range(0, KQ, 2)
                ]

        if shared:
            # Load kb of pair u: halves x = 0, 1 (16 FP8 bytes of the lane each), the routed operands after decoding;
            # cached (every shared block reads the same weights).
            pair0 = (group * W + wave) * (R // 2)

            def load_w(u, kb):
                off = ((pair0 + u) * KB + kb) * 2048
                return [_load(w_rsrc, lane * 16, off + x * 1024, 4, SHARED_AUX) for x in range(2)]

            def load_d(u):
                return None

        def resolve(loads):
            if loads is None:
                return None
            groups = []
            for i, words in enumerate(loads):
                if 2 * i + 1 < KQ:
                    other = [
                        fx.Float32(word.bitcast(fx.Float32))
                        .shuffle_xor(16, 64)
                        .bitcast(fx.Uint32)
                        for word in words
                    ]
                    groups.append(
                        [(odd == 0).select(w, o) for w, o in zip(words, other)]
                    )
                    groups.append(
                        [(odd == 0).select(o, w) for w, o in zip(words, other)]
                    )
                else:
                    groups.append(list(words))
            if TAIL:
                last = groups[KQ - 1]
                other = [
                    fx.Float32(word.bitcast(fx.Float32))
                    .shuffle_xor(32, 64)
                    .bitcast(fx.Uint32)
                    for word in last
                ]
                groups.append([hi_half.select(o, w) for w, o in zip(last, other)])
            return groups

        route = [t * TOPK + s for t, s in zip(block.token, block.slot)]
        region = scale_lds + wave * REGION
        if SHARE:
            # Activation rows go before the weights: waiting for them never waits for weights (vmcnt order).
            chunks = KL // 16
            LS = min(S, ACT_SUBS)
            total = LS * 16 * chunks
            pending = []
            for j in range(-(-total // (W * 64))):
                i = wave * 64 + lane + j * (W * 64)
                sub = i // (16 * chunks)
                row = (i // chunks) & 15
                chunk = i - (i // chunks) * chunks
                src = fx.Int32(0)
                for s in range(LS):
                    other = _bpermute(row * 4, route[s])
                    src = (sub == s).select(other, src)
                live = i < total
                words = _load_if(x_rsrc, live, src * K + chunk * 16, 4)
                # A lane past the rows writes into the unread 16 bytes at the end of a row (stride KP = K + 16).
                pad = act_lds + ((wave * 64 + lane) & PAD_MASK) * KP + K
                pending.append(
                    (
                        live.select(
                            act_lds + sub * (16 * KP) + row * KP + chunk * 16, pad
                        ),
                        words,
                    )
                )
        extra = []
        for r in route[ACT_SUBS:]:
            words = [
                _load(x_rsrc, r * K + (lane >> 4) * 16, kb * 64, 4)
                for kb in range(KB - int(TAIL))
            ]
            extra.append([(_pack64(x[0], x[1]), _pack64(x[2], x[3])) for x in words])
            if TAIL:
                extra[-1].append(_tail_act(x_rsrc, r, lane))
        row_scale = []
        for r, p in zip(route, block.position):
            a_scale = _f32(_load(xs_rsrc, r * 4, 0, 1)[0])
            row_scale.append(a_scale * _f32(_load(sw_rsrc, p * 4, 0, 1)[0]))
        if TABLE:
            table = act_lds + ACT_LDS
            for s, (token, scale) in enumerate(zip(block.token, row_scale)):
                row = table + (s * 16 + (lane & 15)) * 4
                _lds_store(row, [(token < M).select(token * (2 * N), fx.Int32(-1))])
                _lds_store(row + BLOCK_M * 4, [scale.bitcast(fx.Uint32)])
        factors = _load_if(ws_rsrc, lane * 16 < R * 64, rb0 * 64 + lane * 16, 4)
        pend = {}
        if shared:
            # Loads (u, kb) in order, LA ahead: the routed pairs' bytes in flight (two loads per step here).
            LA = max(2, PP * KB // 2)

            def issue(i):
                if i < PAIRS * KB:
                    pend[i] = load_w(i // KB, i % KB)

            def take(u, kb):
                issue(u * KB + kb + LA)
                return pend.pop(u * KB + kb)

            for i in range(LA):
                issue(i)
            weights, delta_loads = {}, {}
        elif W16:
            delta_loads = {u: load_d(u) for u in range(pp)}
            weights = {u: [load_w(u, kb) for kb in range(KB)] for u in range(pp)}
        else:
            weights = {u: [load_w(u, kb) for kb in range(KB)] for u in range(pp)}
            delta_loads = {u: load_d(u) for u in range(pp)}
        factor_slot = region + lane * 16
        if SHARE:
            factor_slot = (lane * 16 < R * 64).select(
                factor_slot, act_lds + ((wave * 64 + lane) & PAD_MASK) * KP + K
            )
        _lds_store(factor_slot, factors)
        acts = []
        if SHARE:
            for address, words in pending:
                _lds_store(address, words)
            _lds_barrier()
            if W16:
                act_rd = act_lds + (lane & 15) * KP + (lane >> 4) * 32

                # K 128 kc + 32g + 8c + (0..7) of row 16s + i for MMA c of lane 16g + i.
                def read_act(s, kc):
                    ops = []
                    for h in range(2):
                        x = _lds_vec(act_rd + s * (16 * KP) + kc * 128 + h * 16, 4)
                        ops += [_pack64(x[0], x[1]), _pack64(x[2], x[3])]
                    return ops

                if not LDS_ACTS:
                    acts = [[read_act(s, kc) for kc in range(KC)] for s in range(S)]
            else:
                act_rd = act_lds + (lane & 15) * KP + (lane >> 4) * 16
                if TAIL:
                    act_rd_tail = act_rd - (lane >> 5) * 24

                def read_act(s, kb):
                    if TAIL and kb == KB - 1:
                        x = _lds_vec(act_rd_tail + s * (16 * KP) + kb * 64, 2)
                        return _pack64(x[0], x[1])
                    x = _lds_vec(act_rd + s * (16 * KP) + kb * 64, 4)
                    return _pack64(x[0], x[1]), _pack64(x[2], x[3])

                if not LDS_ACTS:
                    acts = [[read_act(s, kb) for kb in range(KB)] for s in range(S)]
        elif W16:
            for r in route:
                words = [
                    _load(x_rsrc, r * K + (lane >> 4) * 32 + h * 16, kc * 128, 4)
                    for kc in range(KC)
                    for h in range(2)
                ]
                acts.append(
                    [
                        [_pack64(x[0], x[1]), _pack64(x[2], x[3])]
                        + [_pack64(y[0], y[1]), _pack64(y[2], y[3])]
                        for x, y in zip(words[0::2], words[1::2])
                    ]
                )
        else:
            for r in route:
                words = [
                    _load(x_rsrc, r * K + (lane >> 4) * 16, kb * 64, 4)
                    for kb in range(KB - int(TAIL))
                ]
                acts.append([(_pack64(x[0], x[1]), _pack64(x[2], x[3])) for x in words])
                if TAIL:
                    acts[-1].append(_tail_act(x_rsrc, r, lane))
        if ATOMIC:
            src = [((lane >> 4) * 4 + v) * 4 for v in range(4)]
            lane_bytes = (rb0 * 16 + (lane & 15) * 2) * 2

            def rows_of(s):
                at = table + (s * 16 + (lane >> 4) * 4) * 4
                offs = _lds_vec(at, 4)
                facs = _lds_vec(at + BLOCK_M * 4, 4)
                return (
                    [fx.Int32(offs[v]) + lane_bytes for v in range(4)],
                    [_f32(facs[v]) for v in range(4)],
                )

            row_off, row_factor = [], []
            for s in range(0 if TABLE else S):
                token = block.token[s]
                own = (token < M).select(token * (2 * N), fx.Int32(-1))
                row_off.append([_bpermute(src[v], own) + lane_bytes for v in range(4)])
                factor = row_scale[s].bitcast(fx.Uint32)
                row_factor.append(
                    [_bpermute(src[v], factor).bitcast(fx.Float32) for v in range(4)]
                )
            full = [
                fx.Int32(
                    rocdl.readlane(
                        fx.Int32.ir_type, t.ir_value(), fx.Int32(15).ir_value()
                    )
                )
                < M
                for t in block.token
            ]
            out_base = _address(p_out)
        if W16:
            for u in range(PAIRS):
                ahead = u + pp < PAIRS and not shared
                if ahead:
                    delta_loads[u + pp] = load_d(u + pp)
                    weights[u + pp] = []
                w = None if shared else weights.pop(u)
                d = None if shared else delta_loads.pop(u)
                acc = [[_zeros() for _ in range(S)] for _ in range(2)]
                for kc in range(KC):
                    if ahead:
                        for b in range(2):
                            weights[u + pp].append(load_w(u + pp, 2 * kc + b))
                    x = (
                        [read_act(s, kc) for s in range(S)]
                        if LDS_ACTS
                        else [acts[s][kc] for s in range(S)]
                    )
                    ops = []
                    for b in range(2):
                        if shared:
                            wk = take(u, 2 * kc + b)
                            ops.append([_pack64(h[2 * i], h[2 * i + 1]) for h in wk for i in range(2)])
                            continue
                        wk = w[2 * kc + b]
                        lut = _lut_at(lut_lds, d[b][kc // 4], kc % 4)
                        ops.append(
                            _decode_pair(wk[0:2], lut) + _decode_pair(wk[2:4], lut)
                        )
                    for c in range(4):
                        for b in range(2):
                            for s in range(S):
                                acc[b][s] = _mfma(ops[b][c], x[s][c], acc[b][s])
                    if shared:
                        # Keeps each step's lookahead loads in place (else hoisted: a pair's loads live at once).
                        rocdl.sched_barrier(0)
                # Lane 16q + t: channels 4q..4q+3 of each block of the pair, sorted row t; block 64 swaps halves
                # between lanes 16q + t and 16(q ^ 1) + t: 8 consecutive channels, one 16-byte store per row.
                ws = [
                    _lds_vec(
                        region + (u * 32 + b * 16 + (lane >> 4) * 4) * 4, 4, fx.Float32
                    )
                    for b in range(2)
                ]
                for s in range(S):
                    words = []
                    for b in range(2):
                        values = [
                            (acc[b][s][v] * ws[b][v]) * row_scale[s] for v in range(4)
                        ]
                        channel = (rb0 + 2 * u + b) * 16 + (lane >> 4) * 4
                        offset = (block.position[s] * N + channel) * 2
                        offset = (block.token[s] < M).select(offset, fx.Int32(_DROP))
                        pair = [
                            _bf16_pair(values[0], values[1]),
                            _bf16_pair(values[2], values[3]),
                        ]
                        if BLOCK_M != 64:
                            _store(out_rsrc, pair, offset, ROUTE_AUX)
                        words.append(pair)
                    if BLOCK_M == 64:
                        odd = ((lane >> 4) & 1) == 1
                        keep = [odd.select(words[1][i], words[0][i]) for i in range(2)]
                        got = [
                            fx.Float32(
                                odd.select(words[0][i], words[1][i]).bitcast(fx.Float32)
                            )
                            .shuffle_xor(16, 64)
                            .bitcast(fx.Uint32)
                            for i in range(2)
                        ]
                        lo = [odd.select(got[i], keep[i]) for i in range(2)]
                        hi = [odd.select(keep[i], got[i]) for i in range(2)]
                        # Even q: block 0's channels 4q..4q + 7; odd q: block 1's 4(q - 1)..4q + 3.
                        channel = (rb0 + 2 * u) * 16 + (lane >> 4) * 4
                        channel = channel + odd.select(fx.Int32(12), fx.Int32(0))
                        offset = (block.position[s] * N + channel) * 2
                        offset = (block.token[s] < M).select(offset, fx.Int32(_DROP))
                        _store(out_rsrc, lo + hi, offset, ROUTE_AUX)
                rocdl.sched_barrier(0)
            return
        deltas = {} if shared else {0: resolve(delta_loads.pop(0))}
        for u in range(PAIRS):
            ahead = u + pp < PAIRS and not shared
            if ahead:
                delta_loads[u + pp] = load_d(u + pp)
                weights[u + pp] = []
            if u + 1 < PAIRS and not LATE_SWAP and not shared:
                deltas[u + 1] = resolve(delta_loads.pop(u + 1))
            w = None if shared else weights.pop(u)
            d = None if shared else deltas.pop(u)
            # Chains [p][c] (row p, MMA c of a 64-K block), summed at the end, keep the unpaired bits; ATOMIC: [p][0].
            acc = [
                [[_zeros() for _ in range(S)] for _ in range(1 if ATOMIC else 2)]
                for _ in range(2)
            ]
            for kb in range(KB):
                if ahead:
                    weights[u + pp].append(load_w(u + pp, kb))
                wk = take(u, kb) if shared else w[kb]
                b = (
                    [read_act(s, kb) for s in range(min(S, ACT_SUBS))]
                    + [x[kb] for x in extra]
                    if LDS_ACTS
                    else [acts[s][kb] for s in range(S)]
                )
                if TAIL and kb == KB - 1:
                    for p in range(2):
                        lut = _lut_at(lut_lds, d[KQ][p], kb % 4)
                        op = _decode(hi_half.select(wk[2 * p + 1], wk[2 * p]), lut)
                        for s in range(S):
                            if ATOMIC:
                                acc[p][0][s] = _mfma(b[s], op, acc[p][0][s])
                            else:
                                acc[p][0][s] = _mfma(op, b[s], acc[p][0][s])
                    continue
                if ATOMIC:
                    ops = [
                        _decode_pair(
                            wk[2 * p : 2 * p + 2],
                            _lut_at(lut_lds, d[kb // 4][p], kb % 4),
                        )
                        for p in range(2)
                    ]
                    for c in range(2):
                        for p in range(2):
                            for s in range(S):
                                acc[p][0][s] = _mfma(b[s][c], ops[p][c], acc[p][0][s])
                    continue
                for p in range(2):
                    if shared:
                        ops = [_pack64(wk[p][0], wk[p][1]), _pack64(wk[p][2], wk[p][3])]
                    else:
                        lut = _lut_at(lut_lds, d[kb // 4][p], kb % 4)
                        ops = _decode_pair(wk[2 * p : 2 * p + 2], lut)
                    for c in range(2):
                        for s in range(S):
                            acc[p][c][s] = _mfma(ops[c], b[s][c], acc[p][c][s])
                if shared:
                    rocdl.sched_barrier(0)
            if u + 1 < PAIRS and LATE_SWAP and not shared:
                deltas[u + 1] = resolve(delta_loads.pop(u + 1))
            if ATOMIC:
                ws = _lds_vec(region + (u * 32 + (lane & 15) * 2) * 4, 2, fx.Float32)

                def add_rows(s, predicated, u=u, ws=ws, acc=acc):
                    offs, facs = rows_of(s) if TABLE else (row_off[s], row_factor[s])
                    for v in range(4):
                        pair = (
                            Vec.from_elements(
                                [acc[0][0][s][v], acc[1][0][s][v]], fx.Float32
                            )
                            * ws
                        )
                        pair = pair * Vec.from_elements([facs[v], facs[v]], fx.Float32)
                        word = _bf16_pair(pair[0], pair[1])
                        address = out_base + fx.Int64(fx.Uint32(offs[v])) + u * 64

                        def add(address=address, word=word):
                            _atomic_add_bf16x2(address, word)

                        if predicated:
                            _when(offs[v] >= lane_bytes, add)
                        else:
                            add()

                for s in range(S):
                    _when(
                        full[s],
                        lambda s=s: add_rows(s, False),
                        lambda s=s: add_rows(s, True),
                    )
                rocdl.sched_barrier(0)
                continue
            ws = [
                _lds_vec(region + (u * 32 + (lane >> 4) * 8 + 4 * h) * 4, 4, fx.Float32)
                for h in range(2)
            ]
            channel = (rb0 + 2 * u) * 16 + (lane >> 4) * 8
            for s in range(S):
                values = []
                for v in range(4):
                    for p in range(2):
                        total = acc[p][0][s][v] + acc[p][1][s][v]
                        values.append(
                            (total * ws[v // 2][2 * (v % 2) + p]) * row_scale[s]
                        )
                offset = (block.position[s] * N + channel) * 2
                offset = (block.token[s] < M).select(offset, fx.Int32(_DROP))
                _store(
                    out_rsrc,
                    [_bf16_pair(values[2 * v], values[2 * v + 1]) for v in range(4)],
                    offset,
                    ROUTE_AUX,
                )
            rocdl.sched_barrier(0)

    def run(subs, lut_lds, scale_lds, act_lds, block, lane, *rest, shared=False):
        body(
            subs,
            lut_lds,
            scale_lds,
            act_lds,
            _first(block, subs),
            lane,
            *rest,
            shared=shared,
        )

    TP_PTR, TP_I32 = (fx.Constexpr,) * 2 if TP is None else (fx.Pointer, fx.Int32)
    SH_PTR = fx.Pointer if SHARED else fx.Constexpr
    NAME = None if TP is None else TP.down_name("stream", BLOCK_M)
    if SHARED:
        NAME = (NAME or "a8w4_down_stream") + "_sh"

    @flyc.kernel(known_block_size=[64 * W, 1, 1], name=NAME)
    def a8w4_down_stream(
        p_x: fx.Pointer,
        p_w: fx.Pointer,
        p_d: fx.Pointer,
        p_out: fx.Pointer,
        p_sorted_ids: fx.Pointer,
        p_sorted_weights: fx.Pointer,
        p_sorted_experts: fx.Pointer,
        p_num_valid: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_x_scale: fx.Pointer,
        M: fx.Int32,
        rows: fx.Int32,
        p_loc: TP_PTR = None,
        p_final: TP_PTR = None,
        p_ctr: TP_PTR = None,
        p_tab: TP_PTR = None,
        p_epoch: TP_PTR = None,
        p_err: TP_PTR = None,
        rank: TP_I32 = None,
        tpq: TP_I32 = None,
        limit: TP_I32 = None,
        task_pad: TP_I32 = None,
        p_sw: SH_PTR = None,
        p_ss: SH_PTR = None,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        if const_expr(TP is None):
            group = fx.Int32(gpu.block_id("x"))
            blk = fx.Int32(gpu.block_id("y"))
            if const_expr(RXCD):
                group, blk = _xcd_routed(group, blk, M, BLOCK_M, N // (16 * R * W), RXCD, XCDS, SHARED)
        else:
            role, idx, part = TP.roles(fx.Int32(gpu.block_id("x")), task_pad)
            ci = _xcd_routed_tp(idx, M, BLOCK_M, GPB, RXCD, XCDS, SHARED) if RXCD else idx
            blk = ci // GPB
            group = part * GPB + (ci - blk * GPB)
        if const_expr(SHARED and SPREAD):
            blk = _spread(blk, rows, M, BLOCK_M, SPREAD)
        if const_expr(SHARED and SHARED_XCD and TP is None and not SPREAD):
            group, blk = _xcd_shared(group, blk, M, BLOCK_M, N // (16 * R * W), XCDS)
        lut_lds = _lds_base(LDS)
        scale_lds = lut_lds + _LUT_LDS
        _lut_table(lut_lds, lane)
        act_lds = scale_lds + W * REGION
        live, block = _block_head(
            blk, BLOCK_M, M, lane, p_sorted_ids, p_sorted_experts, p_num_valid, rows
        )
        if const_expr(TP is not None):
            # Role 0: compute (down_tp.ROLE_COMPUTE).
            live = (role == 0).select(live, fx.Int32(0))
        if const_expr(SHARED):
            routed = block.expert != E
            for subs in range_constexpr(1, BLOCK_M // 16 + 1):
                if (live == subs) & routed:
                    run(
                        subs,
                        lut_lds,
                        scale_lds,
                        act_lds,
                        block,
                        lane,
                        wave,
                        group,
                        M,
                        rows,
                        p_x,
                        p_w,
                        p_d,
                        p_out,
                        p_sorted_weights,
                        p_w_scale,
                        p_x_scale,
                    )
                if (live == subs) & (block.expert == E):
                    run(
                        subs,
                        lut_lds,
                        scale_lds,
                        act_lds,
                        block,
                        lane,
                        wave,
                        group,
                        M,
                        rows,
                        p_x,
                        p_sw,
                        p_sw,
                        p_out,
                        p_sorted_weights,
                        p_ss,
                        p_x_scale,
                        shared=True,
                    )
        else:
            for subs in range_constexpr(1, BLOCK_M // 16 + 1):
                if live == subs:
                    run(
                        subs,
                        lut_lds,
                        scale_lds,
                        act_lds,
                        block,
                        lane,
                        wave,
                        group,
                        M,
                        rows,
                        p_x,
                        p_w,
                        p_d,
                        p_out,
                        p_sorted_weights,
                        p_w_scale,
                        p_x_scale,
                    )
        if const_expr(TP is not None):
            TP.finish(
                role,
                idx,
                part,
                TP.args(
                    p_loc=p_loc,
                    p_routes=p_out,
                    p_out=p_final,
                    p_ctr=p_ctr,
                    p_tab=p_tab,
                    p_epoch=p_epoch,
                    p_err=p_err,
                    M=M,
                    rank=rank,
                    tpq=tpq,
                    limit=limit,
                    task_pad=task_pad,
                ),
            )

    def blocks(a):
        return sorted_blocks(a["M"], a["task_num"], TOPK, E)

    def grid(a):
        if TP is None:
            if RXCD:
                return (N // (16 * R * W), _routed_rows(blocks(a), a["M"], BLOCK_M, RXCD, XCDS, SHARED), 1)
            return (N // (16 * R * W), blocks(a), 1)
        return (TP.grid(a["task_pad"]), 1, 1)

    derived = {"rows": lambda a: a["task_num"] * BLOCK_M}
    if TP is not None:
        # Compute workgroups per column block: whole XCD rounds (the block bases stay multiples of the XCD count).
        derived["task_pad"] = lambda a: (blocks(a) * GPB + (XCDS - 1)) // XCDS * XCDS
        if RXCD:
            derived["task_pad"] = lambda a: _routed_pad(blocks(a), a["M"], BLOCK_M, GPB, RXCD, XCDS, SHARED)
    return launcher(
        a8w4_down_stream,
        grid,
        (64 * W, 1, 1),
        extra=("task_num",),
        derived=derived,
        packed_fp32=False,
    )


def land_row_bytes(K):
    """Bytes of a stream H-split landing row of a K-wide quarter of the mid (compile_a8w4_gateup_stream QLAND,
    compile_a8w4_down_stream_h): K FP8, then its K // 128 + 1 f32 group scales, padded to an odd multiple of 16 (the
    Down H's 16-byte LDS reads of 16 rows hit distinct banks)."""
    pieces = -(-(K + 4 * (K // 128 + 1)) // 16)
    return 16 * (pieces + 1 - pieces % 2)


def down_stream_h_lds(K, BLOCK_M, ROWB=None):
    """LDS bytes of compile_a8w4_down_stream_h with these arguments."""
    return _LUT_LDS + BLOCK_M * (ROWB or land_row_bytes(K)) + 16


def compile_a8w4_down_stream_h(
    *,
    N,
    K,
    WORLD,
    TOPK,
    BLOCK_M,
    E,
    R,
    W,
    CHB,
    CH_MAX,
    LA=8,
    W_AUX=0,
    XCDS=XCDS,
    SHARED=False,
    SHARED_AUX=0,
    SHARED_XCD=False,
    RXCD=0,
    ROWB=None,
    AR=False,
):
    """H-split streaming Down launcher (land, w, w_delta, out, sorted_ids, sorted_weights, sorted_expert_ids,
    num_valid, w_scale, M, flags, epoch, err, rank, slot, limit, cs, [shared_w, shared_scale,] task_num, stream)
    (kernels.md 3.5 E2): land uint8 [WORLD, slot bytes]: slot q rank q's quarter of the mid by compact row (sorted
    block b's valid rows at cs[b] .., compile_stream_prep CSTART's), ROWB bytes a row (default land_row_bytes(K): K FP8,
    then the row's NF + 1 f32 scales of its 1 x 128 groups, NF = K // 128, the last one 64 wide: the Gate/Up's QLAND);
    w / w_delta / w_scale this rank's N rows of every expert over the whole K (WORLD K) in the 16-byte layout of
    common.py, K in down_lm G128's order (quarter q's NF full 128-K groups at blocks NF q .., then the quarters' 64-K
    tails two a block: the prefill H-split's w2h), w_scale f32 [E, N] -> out BF16 [task_num BLOCK_M, N] by sorted row
    (padding rows untouched): sorted_weight x channel factor x the f32 sum, in quarter then group order, of each
    group's dot product x the row's group scale. A block first waits until every other rank's flag of the chunk (CHB
    blocks) of its next block (its own when last) is this call's epoch (flags[q CH_MAX + chunk], epoch[0]:
    midag.compile_ag_send's; at most limit, then ERR_ENTRY in err): the SDMA lands a queue's chunks in order, and a
    block's last landing line may hold the next block's first bytes. SHARED: blocks of expert E take shared_w ([WORLD]
    x weights.shared_stream_w2 of each quarter [N, K]) and shared_scale f32 [WORLD, N] (each group's dot product x its
    scale x the quarter's channel factor); SHARED_XCD / RXCD: compile_a8w4_down_stream's launch orders. LA: weight
    loads in flight a wave in 64-K steps (the routed blocks: LA // 2 128-K units).
    AR (the ar stream H-split, kernels.md 3.5 E3; flags and cs unread): land is the landing every rank's Gate/Up QPUSH
    writes, uint8 [2 parities, WORLD slots of slot bytes] (epoch[0]: this call's parity), route (token, slot)'s row at
    token TOPK + slot of each slot, ROWB (default ar_land_row_bytes(K)) bytes: K FP8 then the row's f32 scale; a
    quarter's rows loaded with system scope and re-read until no data word is AR_SENTINEL (at most limit -- none once err
    is set --, then ERR_ENTRY in err); each quarter's dot product (its groups in one f32 chain) x the row's scale."""
    assert K % 128 == 64 and WORLD % 2 == 0, (K, WORLD)
    assert N % (16 * R * W) == 0 and R % 2 == 0, (N, R, W)
    assert BLOCK_M in (16, 32, 64), BLOCK_M
    KB = K // 64
    PAIRS = R // 2
    NF = K // 128
    if AR:
        ROWB = ROWB or ar_land_row_bytes(K)
    KP = ROWB or land_row_bytes(K)  # LDS row stride = a landing row
    assert KP % 16 == 0 and (KP == K + 16 if AR else KP >= K + 4 * (NF + 1)), (KP, K)
    LDS = down_stream_h_lds(K, BLOCK_M, KP)
    assert LDS <= LDS_BYTES, LDS
    G = N // (16 * R * W)
    NKC, KDW = WORLD * K // 128, delta_dwords_w16(WORLD * K)
    LAG = max(1, LA // 2)
    ar = {}  # AR: the call's landing parity offset, wait limit and err pointer (set before the bodies)

    def kc_of(q, j):
        # w2h's 128-K block of quarter q's unit j (j < NF: its full group j; NF: the tail block it shares)
        return NF * q + j if j < NF else WORLD * NF + q // 2

    def ar_pieces(S, block, lane, wave, M):
        # AR: the offset in a slot of each 16-byte piece the lane loads (rows by route), -1: none
        out = []
        for j in range(-(-(S * 16 * KP // 16) // (W * 64))):
            i = wave * 64 + lane + j * (W * 64)
            r = i // (KP // 16)
            at = (r & 15) * 4
            token = _pick([_bpermute(at, block.token[s]) for s in range(S)], r >> 4)
            slot = _pick([_bpermute(at, block.slot[s]) for s in range(S)], r >> 4)
            ok = (i < S * 16 * (KP // 16)) & (token < M)
            out.append(ok.select((token * TOPK + slot) * KP + (i - r * (KP // 16)) * 16, fx.Int32(-1)))
        return out

    def ar_fill(got, q, land, slot, pieces, act_lds, dummy, lane):
        # AR: re-read the quarter's pieces holding a sentinel word until none does, into LDS again (the Gate/Up
        # writes every byte of a row: no word of a loaded piece is padding)
        def missing(vals):
            hit = None
            for off, v in zip(pieces, vals):
                for w in range(4):
                    h = (off >= 0) & (v[w] == fx.Uint32(AR_SENTINEL))
                    hit = h if hit is None else hit | h
            return hit

        def again():
            def poll():
                # every round's pieces into LDS: the last round's are complete
                vals = [_load_if(land, off >= 0, q * slot + off, 4, aux=SYS) for off in pieces]
                for (i, ok, _), v in zip(got, vals):
                    _lds_store(ok.select(act_lds + i * 16, dummy), v)
                return _ballot_any(missing(vals))

            _report_timeout(_spin(poll, ar["limit"]) & (lane == 0), ar["err"], ERR_ENTRY)

        _when(_ballot_any(missing([v for _, _, v in got])), again)

    def body(S, lut_lds, act_lds, dummy, block, lane, wave, group, M, rows, blk, first, valid, p_land, p_w, p_d,
             p_out, p_sorted_weights, p_w_scale, slot):
        # The routed blocks: lane 16 g + i holds channels 4 g .. 4 g + 3 of block b of a pair, row i of sub-block s.
        expert = block.expert
        wb, db = weight_bytes(N, WORLD * K), delta_bytes_w16(N, WORLD * K)
        w_rsrc = _rsrc(_address(p_w) + fx.Int64(expert) * wb, wb)
        d_rsrc = _rsrc(_address(p_d) + fx.Int64(expert) * db, db)
        ws_rsrc = _rsrc(_address(p_w_scale) + fx.Int64(expert) * (N * 4), N * 4)
        land = _rsrc(_address(p_land) + ar["off"], slot * WORLD) if AR else _rsrc(_address(p_land), slot * WORLD)
        sw_rsrc = _rsrc(_address(p_sorted_weights), rows * 4)
        out_rsrc = _rsrc(_address(p_out), rows * (N * 2))
        rb0 = (group * W + wave) * R
        g, r16 = lane >> 4, lane & 15
        # A tail unit (half h = q % 2 of its block): lane 16 g + i takes K 16 g .. 16 g + 15 of the half = bytes
        # 8 (g % 2) .. of the piece of lane 16 (2 h + g // 2) + i, with that lane's delta dword.
        t_voff = [((2 * h + (g >> 1)) * 16 + r16) * 16 + (g & 1) * 8 for h in range(2)]
        t_doff = [((2 * h + (g >> 1)) * 16 + r16) * 4 for h in range(2)]

        # The weight loads in (quarter, pair, unit) order, LAG ahead of their use: [block of the pair] words.
        order = [(q, u, j) for q in range(WORLD) for u in range(PAIRS) for j in range(NF + 1)]
        pend = {}

        def issue(i):
            if i < len(order):
                q, u, j = order[i]
                base = [((rb0 + 2 * u + b) * NKC + kc_of(q, j)) * W16_BLOCK_BYTES for b in range(2)]
                if j < NF:
                    pend[i] = [_load(w_rsrc, lane * 16, base[b], 4, W_AUX) for b in range(2)]
                else:
                    pend[i] = [_load(w_rsrc, t_voff[q % 2], base[b], 2, W_AUX) for b in range(2)]

        def take(i):
            issue(i + LAG)
            return pend.pop(i)

        def load_d(q, u):
            # {kd: [block of the pair] dword} of quarter q's full groups (the lane's own), "t": its tail's
            kds = sorted({kc_of(q, j) // 4 for j in range(NF)})
            d = {kd: [_load(d_rsrc, lane * 4, ((rb0 + 2 * u + b) * KDW + kd) * W16_D_BLOCK_BYTES, 1, W_AUX)[0]
                      for b in range(2)] for kd in kds}
            kt = kc_of(q, NF) // 4
            d["t"] = [_load(d_rsrc, t_doff[q % 2], ((rb0 + 2 * u + b) * KDW + kt) * W16_D_BLOCK_BYTES, 1, W_AUX)[0]
                      for b in range(2)]
            return d

        # Quarter q's valid rows of the block (contiguous in its slot) -> LDS, 16-byte pieces over the workgroup.
        pieces = S * 16 * KP // 16
        have = valid * (KP // 16)
        routed = ar_pieces(S, block, lane, wave, M) if AR else None

        def act_loads(q):
            got = []
            for j in range(-(-pieces // (W * 64))):
                i = wave * 64 + lane + j * (W * 64)
                if AR:
                    ok = routed[j] >= 0
                    got.append((i, ok, _load_if(land, ok, q * slot + routed[j], 4, aux=SYS)))
                    continue
                ok = i < have
                got.append((i, ok, _load_if(land, ok, q * slot + first * KP + i * 16, 4)))
            return got

        def act_store(got):
            for i, ok, words in got:
                _lds_store(ok.select(act_lds + i * 16, dummy), words)

        act_row = act_lds + r16 * KP

        def read_act(s, j):
            # row 16 s + i: unit j's K of the lane (a full group: 32 g .. 32 g + 31; the tail: 16 g .. 16 g + 15)
            at = act_row + s * (16 * KP) + 128 * j + (g * 32 if j < NF else g * 16)
            words = []
            for h in range(2 if j < NF else 1):
                y = _lds_vec(at + 16 * h, 4)
                words += [y[e] for e in range(4)]
            return [_pack64(words[2 * c], words[2 * c + 1]) for c in range(len(words) // 2)]

        def group_scale(s, j):
            # group j's scale of row 16 s + i of the quarter
            return _lds_vec(act_lds + (s * 16 + r16) * KP + K + 4 * j, 1, fx.Float32)[0]

        def merge(u, b, s, pv, sv):
            av = acc[u][b][s]
            if av is None:
                acc[u][b][s] = Vec.from_elements([pv[e] * sv for e in range(4)], fx.Float32)
            else:
                acc[u][b][s] = Vec.from_elements([fx.Float32(fx.fma(pv[e], sv, av[e])) for e in range(4)], fx.Float32)

        nxt = act_loads(0)
        cf = None
        dl = [load_d(0, u) for u in range(PAIRS)]
        for i in range(LAG):
            issue(i)
        acc = [[[None] * S for _ in range(2)] for _ in range(PAIRS)]
        i = 0
        for q in range(WORLD):
            cur = nxt
            if q > 0:
                gpu.barrier()  # every wave is done reading quarter q - 1 from LDS
            act_store(cur)
            if AR:
                ar_fill(cur, q, land, slot, routed, act_lds, dummy, lane)
            _lds_barrier()
            if q + 1 < WORLD:
                nxt = act_loads(q + 1)
            deltas = dl
            if q + 1 < WORLD:
                dl = [load_d(q + 1, u) for u in range(PAIRS)]
            else:  # the channel factors (one per row of w2h) for the epilogue, in the last quarter's shadow
                cf = [[_load(ws_rsrc, g * 16, (rb0 + 2 * u + b) * 64, 4) for b in range(2)] for u in range(PAIRS)]
            for u in range(PAIRS):
                chain = [[None] * S for _ in range(2)]  # AR: the quarter's groups in one MFMA chain
                for j in range(NF + 1):
                    wk = take(i)
                    i += 1
                    kc = kc_of(q, j)
                    x = [read_act(s, j) for s in range(S)]
                    ops = []
                    for b in range(2):
                        lut = _lut_at(lut_lds, deltas[u][kc // 4][b] if j < NF else deltas[u]["t"][b], kc % 4)
                        ops.append([o for c in range(0, len(wk[b]), 2) for o in _decode_pair(wk[b][c : c + 2], lut)])
                    if AR:
                        for c in range(len(ops[0])):
                            for b in range(2):
                                for s in range(S):
                                    src = _zeros() if chain[b][s] is None else chain[b][s]
                                    chain[b][s] = _mfma(ops[b][c], x[s][c], src)
                        continue
                    part = [[None] * S for _ in range(2)]
                    for c in range(len(ops[0])):
                        for b in range(2):
                            for s in range(S):
                                part[b][s] = _mfma(ops[b][c], x[s][c], _zeros() if c == 0 else part[b][s])
                    for b in range(2):
                        for s in range(S):
                            merge(u, b, s, part[b][s], group_scale(s, j))
                if AR:
                    rs = [_lds_vec(act_lds + (s * 16 + r16) * KP + K, 1, fx.Float32)[0] for s in range(S)]
                    for b in range(2):
                        for s in range(S):
                            merge(u, b, s, chain[b][s], rs[s])
        sw = [_f32(_load(sw_rsrc, block.position[s] * 4, 0, 1)[0]) for s in range(S)]
        for u in range(PAIRS):
            for b in range(2):
                channel = (rb0 + 2 * u + b) * 16 + g * 4
                f = [_f32(cf[u][b][v]) for v in range(4)]
                for s in range(S):
                    values = [acc[u][b][s][v] * f[v] * sw[s] for v in range(4)]
                    offset = (block.position[s] * N + channel) * 2
                    offset = (block.token[s] < M).select(offset, fx.Int32(_DROP))
                    _store(out_rsrc, [_bf16_pair(values[0], values[1]), _bf16_pair(values[2], values[3])], offset)

    def body_shared(S, lut_lds, act_lds, dummy, block, lane, wave, group, M, rows, blk, first, valid, p_land, p_w,
                    p_d, p_out, p_sorted_weights, p_w_scale, slot):
        # The shared blocks: lane 16 g + i holds elements v of blocks p = channels 8 g + 2 v + p of the pair, a partial
        # per 128-K group (64-K steps 2 j, 2 j + 1; the tail: step 2 NF), x its scale x the quarter's channel factors
        # (read from memory a quarter ahead).
        w_rsrc = _rsrc(_address(p_w), WORLD * N * K)
        ws_rsrc = _rsrc(_address(p_w_scale), WORLD * N * 4)
        land = _rsrc(_address(p_land) + ar["off"], slot * WORLD) if AR else _rsrc(_address(p_land), slot * WORLD)
        sw_rsrc = _rsrc(_address(p_sorted_weights), rows * 4)
        out_rsrc = _rsrc(_address(p_out), rows * (N * 2))
        rb0 = (group * W + wave) * R
        pair0 = (group * W + wave) * PAIRS
        g, r16 = lane >> 4, lane & 15
        order = [(q, u, kb) for q in range(WORLD) for u in range(PAIRS) for kb in range(KB)]
        pend = {}

        def issue(i):
            if i < len(order):
                q, u, kb = order[i]
                off = q * (N * K) + ((pair0 + u) * KB + kb) * 2048
                pend[i] = [_load(w_rsrc, lane * 16, off + x * 1024, 4, SHARED_AUX) for x in range(2)]

        def take(i):
            issue(i + LA)
            return pend.pop(i)

        def factors(q, u):
            return [_load(ws_rsrc, g * 32 + 16 * h, (q * N + (rb0 + 2 * u) * 16) * 4, 4) for h in range(2)]

        pieces = S * 16 * KP // 16
        have = valid * (KP // 16)
        routed = ar_pieces(S, block, lane, wave, M) if AR else None

        def act_loads(q):
            got = []
            for j in range(-(-pieces // (W * 64))):
                i = wave * 64 + lane + j * (W * 64)
                if AR:
                    ok = routed[j] >= 0
                    got.append((i, ok, _load_if(land, ok, q * slot + routed[j], 4, aux=SYS)))
                    continue
                ok = i < have
                got.append((i, ok, _load_if(land, ok, q * slot + first * KP + i * 16, 4)))
            return got

        def act_store(got):
            for i, ok, words in got:
                _lds_store(ok.select(act_lds + i * 16, dummy), words)

        act_rd = act_lds + r16 * KP + g * 16

        def read_act(s, kb):
            x = _lds_vec(act_rd + s * (16 * KP) + kb * 64, 4)
            return _pack64(x[0], x[1]), _pack64(x[2], x[3])

        def group_scale(s, j):
            return _lds_vec(act_lds + (s * 16 + r16) * KP + K + 4 * j, 1, fx.Float32)[0]

        def merge(u, p, s, pv, mv):
            tv = tot[u][p][s]
            if tv is None:
                tot[u][p][s] = Vec.from_elements([pv[v] * mv[v] for v in range(4)], fx.Float32)
            else:
                tot[u][p][s] = Vec.from_elements([fx.Float32(fx.fma(pv[v], mv[v], tv[v])) for v in range(4)], fx.Float32)

        nxt = act_loads(0)
        for i in range(LA):
            issue(i)
        tot = [[[None] * S for _ in range(2)] for _ in range(PAIRS)]
        i = 0
        for q in range(WORLD):
            cur = nxt
            if q > 0:
                gpu.barrier()  # every wave is done reading quarter q - 1 from LDS
            act_store(cur)
            if AR:
                ar_fill(cur, q, land, slot, routed, act_lds, dummy, lane)
            _lds_barrier()
            if q + 1 < WORLD:
                nxt = act_loads(q + 1)
            fq = [factors(q, u) for u in range(PAIRS)]
            for u in range(PAIRS):
                ws = [[_f32(w) for w in h] for h in fq[u]]
                chain = [[None] * S for _ in range(2)]  # AR: the quarter's groups in one MFMA chain
                for j in range(NF + 1):
                    part = chain if AR else [[None] * S for _ in range(2)]
                    for kb in ([2 * j, 2 * j + 1] if j < NF else [2 * NF]):
                        wk = take(i)
                        i += 1
                        b = [read_act(s, kb) for s in range(S)]
                        for p in range(2):
                            ops = [_pack64(wk[p][0], wk[p][1]), _pack64(wk[p][2], wk[p][3])]
                            for c in range(2):
                                for s in range(S):
                                    src = _zeros() if part[p][s] is None else part[p][s]
                                    part[p][s] = _mfma(ops[c], b[s][c], src)
                    if AR:
                        continue
                    for p in range(2):
                        f = [ws[v // 2][2 * (v % 2) + p] for v in range(4)]
                        for s in range(S):
                            sv = group_scale(s, j)
                            merge(u, p, s, part[p][s], [f[v] * sv for v in range(4)])
                if AR:
                    rs = [_lds_vec(act_lds + (s * 16 + r16) * KP + K, 1, fx.Float32)[0] for s in range(S)]
                    for p in range(2):
                        f = [ws[v // 2][2 * (v % 2) + p] for v in range(4)]
                        for s in range(S):
                            merge(u, p, s, chain[p][s], [f[v] * rs[s] for v in range(4)])
        sw = [_f32(_load(sw_rsrc, block.position[s] * 4, 0, 1)[0]) for s in range(S)]
        for u in range(PAIRS):
            channel = (rb0 + 2 * u) * 16 + g * 8
            for s in range(S):
                values = []
                for v in range(4):
                    for p in range(2):
                        values.append(tot[u][p][s][v] * sw[s])
                offset = (block.position[s] * N + channel) * 2
                offset = (block.token[s] < M).select(offset, fx.Int32(_DROP))
                _store(out_rsrc, [_bf16_pair(values[2 * v], values[2 * v + 1]) for v in range(4)], offset)

    def run(subs, *args, shared=False):
        lut_lds, act_lds, dummy, block, *rest = args
        (body_shared if shared else body)(subs, lut_lds, act_lds, dummy, _first(block, subs), *rest)

    SH_PTR = fx.Pointer if SHARED else fx.Constexpr

    @flyc.kernel(known_block_size=[64 * W, 1, 1],
                 name=f"a8w4_down_stream_h_bm{BLOCK_M}" + ("_sh" if SHARED else "") + ("_ar" if AR else "_g128"))
    def a8w4_down_stream_h(
        p_land: fx.Pointer,
        p_w: fx.Pointer,
        p_d: fx.Pointer,
        p_out: fx.Pointer,
        p_sorted_ids: fx.Pointer,
        p_sorted_weights: fx.Pointer,
        p_sorted_experts: fx.Pointer,
        p_num_valid: fx.Pointer,
        p_w_scale: fx.Pointer,
        M: fx.Int32,
        p_flags: fx.Pointer,
        p_epoch: fx.Pointer,
        p_err: fx.Pointer,
        rank: fx.Int32,
        slot: fx.Int32,
        limit: fx.Int32,
        p_cs: fx.Pointer,
        rows: fx.Int32,
        p_sw: SH_PTR = None,
        p_ss: SH_PTR = None,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        group = fx.Int32(gpu.block_id("x"))
        blk = fx.Int32(gpu.block_id("y"))
        if const_expr(RXCD):
            group, blk = _xcd_routed(group, blk, M, BLOCK_M, G, RXCD, XCDS, SHARED)
        if const_expr(SHARED and SHARED_XCD):
            group, blk = _xcd_shared(group, blk, M, BLOCK_M, G, XCDS)
        lut_lds = _lds_base(LDS)
        _lut_table(lut_lds, lane)
        act_lds = lut_lds + _LUT_LDS
        dummy = act_lds + BLOCK_M * KP
        live, block = _block_head(blk, BLOCK_M, M, lane, p_sorted_ids, p_sorted_experts, p_num_valid, rows)
        if const_expr(AR):
            # the landing's parity of this call; no wait once some wait gave up
            err = _rsrc(_address(p_err), 4)
            ar["off"] = fx.Int64(fx.Int32(_s_load(p_epoch, 0))) * fx.Int64(slot * WORLD)
            failed = fx.Int32(_load(err, 0, 0, 1, aux=SYS)[0]) != 0
            ar["limit"], ar["err"] = failed.select(fx.Int32(0), limit), p_err
            first = valid = fx.Int32(0)
        else:
            blocks = (_uniform(fx.Int32(_load(_rsrc(_address(p_num_valid), 4), 0, 0, 1)[0])) + (BLOCK_M - 1)) // BLOCK_M
            cs = _rsrc(_address(p_cs), (rows // BLOCK_M + 1) * 4)
            first = _uniform(fx.Int32(_load(cs, blk * 4, 0, 1)[0]))
            valid = _uniform(fx.Int32(_load(cs, blk * 4 + 4, 0, 1)[0])) - first
            # Every other rank's chunk of the next block (this one's when last) landed: one wait a live workgroup.
            flags = _rsrc(_address(p_flags), WORLD * CH_MAX * 4)
            want = fx.Int32(_uniform(_load(_rsrc(_address(p_epoch), 4), 0, 0, 1, aux=SYS)[0]))
            nxt_blk = blk + 1
            chunk = (nxt_blk < blocks).select(nxt_blk, blk) // CHB
            peer = (lane < WORLD) & (lane != rank)

            def pending():
                seen = fx.Int32(_load_if(flags, peer, (lane * CH_MAX + chunk) * 4, 1, aux=SYS)[0])
                return _ballot_any(peer & (((seen - want) & _EPOCH_BITS) > (_EPOCH_BITS >> 1)))

            err = _rsrc(_address(p_err), 4)
            _when(live > 0, lambda: _wave0_wait(pending, limit, err, p_err, lane, wave, ERR_ENTRY, gave_up=False))
        args = (lut_lds, act_lds, dummy, block, lane, wave, group, M, rows, blk, first, valid, p_land)
        tail = (p_out, p_sorted_weights)
        if const_expr(SHARED):
            routed = block.expert != E
            for subs in range_constexpr(1, BLOCK_M // 16 + 1):
                if (live == subs) & routed:
                    run(subs, *args, p_w, p_d, *tail, p_w_scale, slot)
                if (live == subs) & (block.expert == E):
                    run(subs, *args, p_sw, p_sw, *tail, p_ss, slot, shared=True)
        else:
            for subs in range_constexpr(1, BLOCK_M // 16 + 1):
                if live == subs:
                    run(subs, *args, p_w, p_d, *tail, p_w_scale, slot)

    def blocks(a):
        return sorted_blocks(a["M"], a["task_num"], TOPK, E)

    def grid(a):
        if RXCD:
            return (G, _routed_rows(blocks(a), a["M"], BLOCK_M, RXCD, XCDS, SHARED), 1)
        return (G, blocks(a), 1)

    return launcher(
        a8w4_down_stream_h,
        grid,
        (64 * W, 1, 1),
        extra=("task_num",),
        derived={"rows": lambda a: a["task_num"] * BLOCK_M},
        packed_fp32=False,
    )
