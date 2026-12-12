# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""a8w4_gateup_lm<BM>_g128: the H-split's large-row-tile prefill Gate/Up (kernels.md 3.2 E): row tiles of P sorted
blocks of one expert, x streamed through an LDS ring shared by 8 waves, the 1 x 128 quantized mid in the landing
blocks of prefill.compile_a8w4_gemm1(G128), counted per chunk for midag.compile_ag_send."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm, scf
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw

from ..communication_ops_utils import _to_ptr_global, atomic_add_global_at, atomic_or_global_at
from .common import (
    ERR_ENTRY,
    SYS,
    _DROP,
    W16_BLOCK_BYTES,
    W16_D_BLOCK_BYTES,
    _address,
    _ballot_any,
    _bpermute,
    _decode_word,
    _decode_words,
    _div_240,
    _load,
    _load_if,
    _loop,
    _mfma,
    _nibbles,
    _pack64,
    _pack_fp8x4,
    _recip,
    _rsrc,
    _silu_mul,
    _spin,
    _uniform,
    _when,
    delta_bytes_w16,
    delta_dwords_w16,
    fp8_lut,
    launcher,
    swiglu_clamp,
    weight_bytes,
)
from .midag import XAG, x_tag
from .prefill import G128_CLAMP, _bf16_rne_bits, _pin
from .stream import _lds_base, _lds_put, _lds_store, _lds_vec, _lds_word

BNC = 8  # 16-channel blocks of an item, one per wave: 128 channels = one 1 x 128 group
PB = 8192  # bytes of an LDS packet: 64 rows x 128 B of FP8
A_LDS = 2 * PB  # the x ring: two packets
E_SET = 2048  # an item's epilogue table: x scales of its rows (1 KiB), channel factors of its 256 gate / up channels
E_LDS = 2 * E_SET  # two tables (items alternate)
Q_SET = 64 * 8 * 4  # per row of a packet the 8 waves' |x| maxima
Q_LDS = 2 * Q_SET  # two packets in flight (parity)
NW = 10  # words of a wave's raw W block: gate 16 B, up 16 B, gate / up delta dwords
E_MAX = 512  # experts of the tile map (one a thread)
TW_MAX = 1024  # tile words of a workgroup's items
T_LDS = (3 * E_MAX + 16 + TW_MAX) * 4  # tile map: experts' first / last block, tiles before them; wave totals; words
TICK_Q = 16  # DYN: words from one XCD queue's ticket counter to the next (64 B apart)
TICK_WORDS = TICK_Q * 9  # DYN: the 8 queues' ticket counters, then the count of workgroups done taking (zero between
# launches: the last workgroup done resets them)
# DYN, stages of an item (its K block s // P, packet s % P; counted back from its end S) of the next item's ticket:
# taken, resolved (thread 0; a queue out of tickets: the others' in turn), read by every wave with the tile search (two
# ballots), the tile's expert and sorted ids, its x offsets and W descriptors (before the next item's first loads)
TK_END = (12, 9, 8, 7, 6)


def kernel_name(P=2):
    """Symbol of a8w4_gateup_lm<64 P>_g128, also the layer's path label of its launch."""
    return f"a8w4_gateup_lm{64 * P}_g128"


def items_per_wg(N, blocks, XCD_CH=40, XCDS=8, CUS=304):
    """Upper bound of a workgroup's items for a sort of at most `blocks` blocks (must stay <= TW_MAX)."""
    chunks = -(-(-(-(N // 2) // 128) * blocks) // XCD_CH)
    return -(-(-(-chunks // XCDS) * XCD_CH) // (CUS // XCDS))


def _stage_end():
    rocdl.sched_barrier(0)
    rocdl.s_barrier()
    rocdl.sched_barrier(0)


def _prio(value):
    rocdl.sched_barrier(0)
    rocdl.s_setprio(value)
    rocdl.sched_barrier(0)


def _carry(lb, ub, init, fn):
    loc = ir.Location.unknown()
    op = scf.ForOp(fx.Int32(lb).ir_value(), fx.Int32(ub).ir_value(), fx.Int32(1).ir_value(), list(init), loc=loc)
    with ir.InsertionPoint(op.body):
        out = fn(fx.Int32(op.induction_variable), list(op.inner_iter_args))
        scf.YieldOp(list(out), loc=loc)
    return list(op.results)


def _while(init, cond, fn):
    # carried values init: while cond(values) values = fn(values)
    loc = ir.Location.unknown()
    types = [v.type for v in init]
    op = scf.WhileOp(types, list(init), loc=loc)
    op.regions[0].blocks.append(*types, arg_locs=[loc] * len(types))
    op.regions[1].blocks.append(*types, arg_locs=[loc] * len(types))
    with ir.InsertionPoint(op.regions[0].blocks[0]):
        args = list(op.regions[0].blocks[0].arguments)
        scf.ConditionOp(_raw(cond(args)), args, loc=loc)
    with ir.InsertionPoint(op.regions[1].blocks[0]):
        scf.YieldOp(list(fn(list(op.regions[1].blocks[0].arguments))), loc=loc)
    return list(op.results)


def _if_vals(cond, then_fn, else_fn, types):
    loc = ir.Location.unknown()
    op = scf.IfOp(_raw(cond), list(types), has_else=True, loc=loc)
    with ir.InsertionPoint(op.regions[0].blocks[0]):
        scf.YieldOp(list(then_fn()), loc=loc)
    with ir.InsertionPoint(op.regions[1].blocks[0]):
        scf.YieldOp(list(else_fn()), loc=loc)
    return list(op.results)


def _store_s(rsrc, words, voffset, soffset):
    words = list(words)
    value = fx.Int32(words[0]) if len(words) == 1 else Vec.from_elements(words, fx.Uint32).bitcast(fx.Int32)
    rocdl.raw_ptr_buffer_store(
        value.ir_value(),
        rsrc,
        fx.Int32(voffset).ir_value(),
        fx.Int32(soffset).ir_value(),
        aux=ir.IntegerAttr.get(fx.Int32.ir_type, 0),
    )


def _u32s(vals):
    return [fx.Uint32(v).ir_value() for v in vals]


def _spread(counts, n):
    # IL: the MFMA after which each VALU unit is emitted (by its VALU count, evenly over n MFMAs, in order)
    total = max(1, sum(counts))
    out, done = [], 0
    for cnt in counts:
        out.append(min(n - 1, (done * n) // total))
        done += cnt
    return out


def _decode16(raw4, delta, j):
    # One lane's 16 bytes of a 16-byte-layout block (K 32g .. 32g + 31 of a row) -> the 4 MFMA operands (K 8c ..).
    lut = fp8_lut(delta, fx.Uint32(j & 3) * fx.Uint32(0x01010101))
    return _decode_words(raw4[0:2], lut) + _decode_words(raw4[2:4], lut)


def compile_a8w4_gateup_lm(*, N, K, TOPK, E, P=2, SWIGLU_LIMIT=0.0, CHB=64, XCD_CH=40, XCDS=8, CUS=304, PF=2, WPF=None,
                           SKIP=2, IL=None, PK=0, DYN=1, TKS=None, XRDY=0, WORLD=4):
    """Launcher (x, w, w_delta, land, cnt, sorted_ids, sorted_expert_ids, num_valid, w_scale, x_scale, tick, M, stream)
    of a8w4_gateup_lm<64 P>_g128 on CUS persistent workgroups of 512 threads; XRDY 1 (DYN, M8: x arrives while it runs):
    (x, ..., tick, xrow, xneed, flags, epoch, err, M, rank, limit, stream).

    x FP8 [M, K] by token, x_scale f32 [M]; w / w_delta: the 16-byte A8W4 layout of [E, N, K] (N = 2 I: gate rows, then
    up rows; I % 64 == 0, K % 512 == 0); w_scale f32 [E, N]; sorted_ids int32 token | slot << 24 (token >= M: padding
    row), sorted_expert_ids int32 per 64-row sorted block (experts ascending, E <= E_MAX), num_valid int32 [1] (blocks:
    ceil(num_valid / 64)). Tiles: every expert's blocks P at a time in block order (hsplit.compile_lm_tiles's, built
    in every workgroup's LDS); item = tile x 128-column group (NT = ceil(I / 128) a tile, the last one I % 128 wide);
    the items in sorted order, in chunks of XCD_CH dealt to the XCDS XCDs: DYN 1 their queues, workgroup L takes
    tickets of XCD L % XCDS's in order, then of the others' (tick int32 [TICK_WORDS]: zero at the launch, zero again
    at its end); DYN 0 a fixed share each (items_per_wg(...) <= TW_MAX).

    land uint8 [blocks, 64, QOUT] (QOUT = I + 4 NT; the rows of a tile's blocks, every one of them): a block's 64 x I
    FP8 by row, then its f32 scales [NT][64] (row r at 2 (r % 32) + r // 32) -- bitwise those of
    prefill.compile_a8w4_gemm1(G128): mid = BF16 of SiLU(gate) * up (acc * w_scale * x_scale, clamped by
    SWIGLU_LIMIT), scale = amax / 240 of the row's group (0: 1), FP8 = RN(x * min(1 / scale, G128_CLAMP)).
    cnt int32 [chunks]: chunk c of CHB blocks gets 1 per item and block of the item in c (NT x its blocks in all), each
    once the item's stores are complete (ag_send NB = NT).

    SKIP 2: no MFMAs on a wave's channels past I; SKIP 3: also none on a packet past the tile's blocks (a branch per
    stage). PF / WPF: x / W prefetch distance (stages / K blocks; WPF default 1, IL 2); PK: allow packed FP32 VALU.
    IL 1 (default where it applies: P 2, SKIP 2, WPF 2 or default): the VALU in the compute stages, between the MFMAs:
    W block k + 1 decoded in block k's (gate half at packet 0, up half at 1), the previous item's epilogue one 16-row
    block a stage (block b = (r, p): SwiGLU in stage b, its |max| exchange in the memory part of b + 1, the 8 waves'
    maxima read in b + 2, the FP8 and scale in stage b + 2). IL 0: W decoded in the memory stages, the epilogue in two
    phases a packet in the next item's first stages. DYN: the next item's ticket in the stages TKS (default S - TK_END,
    S = 2 NBLK: in the peeled end).

    XRDY: x's rows of rank s land in its inbox slot in midag.compile_x_order's order while this kernel runs, flags[XAG
    + s] counting them (x_tag(epoch[0], rows)); token t's row is xrow int32 [M]; an item of expert e is taken once
    every other rank's count reaches xneed int32 [WORLD, E][s][e] (wave 0 waits, at most limit, then ERR_ENTRY in err;
    loaded into LDS at the start)."""
    if IL is None:
        IL = int(P == 2 and SKIP == 2 and WPF in (None, 2))
    WPF = WPF or (2 if IL else 1)
    assert P in (2, 4) and SKIP in (2, 3) and WPF in (1, 2) and E <= E_MAX and CUS % XCDS == 0, (P, SKIP, WPF, E, CUS)
    assert E_MAX == 64 * 8  # search_wave: 8 experts a lane
    assert not IL or (P == 2 and SKIP == 2 and WPF == 2), (IL, P, SKIP, WPF)
    I = N // 2
    assert I % 64 == 0 and K % 512 == 0, (N, K)
    I16 = I // 16
    NT = -(-I16 // BNC)
    QOUT = I + 4 * NT
    GBLK = 64 * QOUT
    NBLK = K // 128
    KD = delta_dwords_w16(K)
    W_BYTES, D_BYTES = weight_bytes(N, K), delta_bytes_w16(N, K)
    RS = WPF  # raw W blocks in flight: block j loaded at stage (j - RS, 0)
    # The previous item's stores (the epilogue: in stages <= S_ST) are complete past the memory part of stage S_ST + PF
    # + 1: its wait for the x packet loaded after them. Counted at stage (KB_CNT, 0).
    S_ST = 4 * P + 1 if IL else P
    KB_CNT = -(-(S_ST + PF + 2) // P)
    HEAD = KB_CNT + 1  # peeled K blocks at an item's start
    tk_take, tk_resolve, tk_search, tk_tile, tk_ctx = TKS or [NBLK * P - b for b in TK_END]
    TAIL = max(2, RS)  # peeled K blocks at its end (loads for the next item, this item's epilogue table)
    assert not XRDY or (DYN and tk_take >= NBLK * P // 2), (XRDY, DYN, TKS)
    if DYN and tk_take >= NBLK * P // 2:
        TAIL = max(TAIL, NBLK - tk_take // P)  # the next item's ticket in the peeled end
        assert tk_ctx + XRDY < (NBLK - 2) * P, TKS  # its context (XRDY: x rows a stage later) before its first loads
    elif DYN:
        HEAD = max(HEAD, -(-(tk_ctx + 1) // P))  # the next item's ticket in peeled stages
    HEAD += (NBLK - HEAD - TAIL) % RS
    MID = NBLK - HEAD - TAIL
    assert MID > 0 and MID % RS == 0 and PF + 1 <= TAIL * P
    S = NBLK * P
    NA = PF + 1  # x packets in registers at an item's start: its stages 0 .. PF
    NR = RS - 1 if IL else RS  # raw W blocks carried at a K block's start (IL: the next one already decoded)
    NH = 16 if IL else 0  # IL: the decoded W words carried (gate 8, up 8)
    NDYN = 4 if DYN else 0  # DYN: the item loop also carries the next item, its queue, the items done, more to come
    CPX = CUS // XCDS
    KEYS = [(p, r, gu) for p in range(P) for r in range(4) for gu in range(2)]
    QP = A_LDS + E_LDS
    TM = QP + Q_LDS
    XR_AT = TM + T_LDS  # XRDY: xneed [WORLD][E], then the seen counts [WORLD]

    def body(tid, lane, wave, L, lds, ptrs, M, xr=None):
        p_x, p_w, p_d, p_land, p_cnt, p_ids, p_se, p_nv, p_ws, p_xs, p_tk = ptrs
        grp = wave >> 2
        g4, r16 = lane >> 4, lane & 15
        nv = _uniform(fx.Int32(_load(_rsrc(_address(p_nv), 4), 0, 0, 1)[0]))
        nblk = (nv + 63) // 64
        x_rsrc = _rsrc(_address(p_x), M * K)
        xs_rsrc = _rsrc(_address(p_xs), M * 4)
        ids_rsrc = _rsrc(_address(p_ids), nblk * 256)
        se_rsrc = _rsrc(_address(p_se), nblk * 4)
        zero = Vec.filled(4, 0.0, fx.Float32)
        # LDS: row r of a packet at r * 128, 16-byte column c at ((r ^ c) & 7) * 16; a lane of K group g4 reads the
        # columns 2 g4, 2 g4 + 1 (K 32 g4 .. 32 g4 + 31: the K of its W16 word, MFMA c = K 32 g4 + 8 c ..).
        a_row = tid >> 3
        a_col = (tid & 7) * 16
        a_w = lds + a_row * 128 + ((a_row ^ (tid & 7)) & 7) * 16
        a_r = [lds + r16 * 128 + ((r16 ^ (2 * g4 + h)) & 7) * 16 for h in range(2)]

        # Tile map: every expert's first / last sorted block (one writer each), its tiles before it (a scan).
        first_at, last_at, before_at = lds + TM, lds + TM + 4 * E_MAX, lds + TM + 8 * E_MAX
        wtot_at, dummy = lds + TM + 12 * E_MAX, lds + TM + 12 * E_MAX + 32
        tw_at = lds + TM + (3 * E_MAX + 16) * 4
        _lds_put(first_at + tid * 4, 0)
        _lds_put(last_at + tid * 4, -1)
        gpu.barrier()

        def bounds(base):
            b = base + tid * 8
            v = [fx.Int32(_load(se_rsrc, (b + i) * 4, 0, 1)[0]) for i in range(-1, 9)]
            for i in range(8):
                e = v[i + 1]
                ok = b + i < nblk
                head = ok & ((b + i == 0) | (v[i] != e))
                tail = ok & ((b + i + 1 == nblk) | (v[i + 2] != e))
                _lds_put(head.select(first_at + e * 4, dummy), b + i)
                _lds_put(tail.select(last_at + e * 4, dummy), b + i)

        _loop(0, nblk, 512 * 8, bounds)
        gpu.barrier()
        tiles = (_lds_word(last_at + tid * 4) - _lds_word(first_at + tid * 4) + P) // P
        incl = tiles
        for d in (1, 2, 4, 8, 16, 32):
            other = _bpermute(((lane - d) & 63) * 4, incl)
            incl = incl + (lane >= d).select(other, fx.Int32(0))
        _lds_put((lane == 63).select(wtot_at + wave * 4, dummy), incl)
        gpu.barrier()
        totals = [_lds_word(wtot_at + w * 4) for w in range(8)]
        before = incl - tiles
        for w in range(7):
            before = before + (wave > w).select(totals[w], fx.Int32(0))
        _lds_put(before_at + tid * 4, before)
        n_tiles = totals[0]
        for t_ in totals[1:]:
            n_tiles = n_tiles + t_
        n_tiles = _uniform(n_tiles)

        xcd, j0 = L % XCDS, L // XCDS
        n_items = n_tiles * NT
        full = n_items // (XCDS * XCD_CH)

        def q_len(x):
            # items of XCD x's chunks (x, x + XCDS, ...)
            rest = n_items - full * (XCDS * XCD_CH) - x * XCD_CH
            return full * XCD_CH + (rest < 0).select(fx.Int32(0), (rest > XCD_CH).select(fx.Int32(XCD_CH), rest))

        def q_item(x, t):
            # the item of XCD x's t-th
            return ((t // XCD_CH) * XCDS + x) * XCD_CH + t % XCD_CH

        n_x = q_len(xcd)
        n_k = (n_x - j0 + (CPX - 1)) // CPX
        n_k = (n_x > j0).select(n_k, fx.Int32(0))

        def item_of(k):
            return q_item(xcd, j0 + k * CPX)

        gpu.barrier()

        def search(t, e, steps, uni=lambda v: v):
            # steps of the binary search for the last expert with tiles before it <= tile t
            for step in steps:
                e = uni((_lds_word(before_at + (e + step) * 4) <= t).select(e + step, e))
            return e

        STEPS = [E_MAX >> (i + 1) for i in range(E_MAX.bit_length() - 1)]

        def tile_of(t, e, uni=lambda v: v):
            # (first block, blocks) of tile t of expert e: its first block + P (t - its tiles before), min(P, left)
            b0 = uni(_lds_word(first_at + e * 4) + P * (t - _lds_word(before_at + e * 4)))
            left = uni(_lds_word(last_at + e * 4)) - b0 + 1
            return b0, (left < P).select(left, fx.Int32(P))

        def search_wave(t):
            # the same for a wave-uniform t: lane l tests expert 8 l, then lanes 0 .. 7 the 8 of the last block passed
            # (tiles before an expert never decrease: the lanes passing are a prefix)
            def last(ok):
                m = rocdl.ballot(T.i64, _raw(ok))
                return fx.Int32(llvm.call_intrinsic(T.i64, "llvm.ctpop.i64", [m], [], [])) - 1

            e8 = _uniform(last(_lds_word(before_at + lane * 32) <= t) * 8)
            return _uniform(e8 + last((lane < 8) & (_lds_word(before_at + (e8 + (lane & 7)) * 4) <= t)))

        def tile_word(k):
            # one item a thread
            t = item_of(k) // NT
            b0, nb = tile_of(t, search(t, fx.Int32(0), STEPS))
            _lds_put(tw_at + k * 4, b0 | (nb << 24))

        if not DYN:
            _loop(tid, n_k, 512, tile_word)
        if XRDY:
            # every rank's need per expert into LDS; the rows of each source seen landed so far (-1: none yet)
            p_xrow, p_xneed, p_flags, p_epoch, p_err, rank, limit = xr
            xrow_rsrc = _rsrc(_address(p_xrow), M * 4)
            need_rsrc = _rsrc(_address(p_xneed), WORLD * E * 4)
            base = x_tag(_uniform(fx.Int32(_load(_rsrc(_address(p_epoch), 4), 0, 0, 1, aux=SYS)[0])), 0)
            # [e][source] words, read whole by every lane (no per-lane address lives across the item loop)
            xr_need, xr_seen = lds + XR_AT, lds + XR_AT + WORLD * E * 4
            _loop(tid, WORLD * E, 512, lambda i: _lds_put(xr_need + ((i % E) * WORLD + i // E) * 4,
                                                          _load(need_rsrc, i * 4, 0, 1)[0]))
            _lds_put((tid < WORLD).select(xr_seen + tid * 4, dummy), -1)
        gpu.barrier()

        def x_wait(e):
            # wave 0: until every other rank's landed rows reach the need of expert e (the seen counts first)
            def wave0():
                live = (lane < WORLD) & (lane != rank)
                nv, sv = _lds_vec(xr_need + e * (4 * WORLD), WORLD, fx.Int32), _lds_vec(xr_seen, WORLD, fx.Int32)
                need, seen = nv[0], sv[0]
                for src in range(1, WORLD):
                    need, seen = (lane == src).select(nv[src], need), (lane == src).select(sv[src], seen)

                def spin():
                    err = _rsrc(_address(p_err), 4)
                    failed = fx.Int32(_load(err, 0, 0, 1, aux=SYS)[0]) != 0
                    flags = _rsrc(_address(p_flags), (XAG + WORLD) * 4)

                    def poll():
                        got = fx.Int32(_load(flags, live.select(lane * 4, fx.Int32(_DROP)), XAG * 4, 1, aux=SYS)[0])
                        return _ballot_any(live & (got - base < need)), [got - base]

                    late, (got,) = _spin(poll, failed.select(fx.Int32(0), limit), carry=1)
                    _lds_store(xr_seen, [fx.Int32(rocdl.readlane(T.i32, _raw(got), fx.Int32(src).ir_value()))
                                         for src in range(WORLD)])
                    _when(late & (lane == 0), lambda: atomic_or_global_at(_address(p_err), ERR_ENTRY))

                _when(_ballot_any(live & (seen < need)), spin)

            _when(wave == 0, wave0)

        # DYN: tickets. Queue x's counter at word TICK_Q x of tick, the workgroups done taking at TICK_Q XCDS; the
        # resolved (queue, item) of the next ticket for the waves at tk_at (the wave totals, free past the tile map).
        tk = _address(p_tk)
        tk_rsrc = _rsrc(tk, TICK_WORDS * 4)
        tk_at = wtot_at

        def tk_add(x):
            return fx.Int32(atomic_add_global_at(tk + fx.Int64(x * (TICK_Q * 4)), 1))

        def steal(home):
            # thread 0: the queues after home in turn, each with tickets left (a coherent read) taken one -> (queue,
            # item; -1: none left anywhere)
            def step(v):
                q, it, i = fx.Int32(v[0]), fx.Int32(v[1]), fx.Int32(v[2])
                x = (home + i) & (XCDS - 1)
                n = q_len(x)
                seen = fx.Int32(_load(tk_rsrc, x * (TICK_Q * 4), 0, 1, aux=SYS)[0])
                t = fx.Int32(_if_vals(seen < n, lambda: [_raw(tk_add(x))], lambda: [_raw(n)], [T.i32])[0])
                ok = t < n
                return [_raw(ok.select(x, q)), _raw(ok.select(q_item(x, t), it)), _raw(i + 1)]

            init = [_raw(home), _raw(fx.Int32(-1)), _raw(fx.Int32(1))]
            out = _while(init, lambda v: (fx.Int32(v[1]) < 0) & (fx.Int32(v[2]) < XCDS), step)
            return fx.Int32(out[0]), fx.Int32(out[1])

        def resolve(q, t):
            # thread 0: ticket t of queue q -> (queue, item) at tk_at
            got = _if_vals(t < q_len(q), lambda: [_raw(q), _raw(q_item(q, t))],
                           lambda: [_raw(v) for v in steal(q)], [T.i32, T.i32])
            _lds_put(tk_at, got[0])
            _lds_put(tk_at + 4, got[1])

        def ticket_read():
            return _uniform(_lds_word(tk_at)), _uniform(_lds_word(tk_at + 4))

        def finish():
            # thread 0, past its last ticket: the workgroups done; the last resets every counter for the next launch
            def last():
                for x in range(XCDS + 1):
                    fx.atomic_xchg(_to_ptr_global(tk + fx.Int64(x * (TICK_Q * 4))), fx.Int32(0))

            def fn():
                n = fx.Int32(atomic_add_global_at(tk + fx.Int64(XCDS * (TICK_Q * 4)), 1))
                _when(n == CUS - 1, last)

            _when(tid == 0, fn)

        def split(item, word):
            w = _uniform(fx.Int32(word))
            return item - (item // NT) * NT, w & 0xFFFFFF, w >> 24

        def sid_loads(b0):
            return [_load(ids_rsrc, (b0 * 64 + 64 * p + a_row) * 4, 0, 1)[0] for p in range(P)]

        def a_live(nb, sids):
            out = []
            for p in range(P):
                token = fx.Int32(sids[p]) & 0xFFFFFF
                ok = token < M
                out.append((token, ok & (fx.Int32(p) < nb) if p > 0 else ok))
            return out

        def row_loads(nb, sids):
            # XRDY: the packets' rows of x in the inbox
            return [_load_if(xrow_rsrc, ok, token * 4, 1)[0] for token, ok in a_live(nb, sids)]

        def a_offs(nb, sids, rows=None):
            live = a_live(nb, sids)
            rows = [token for token, _ in live] if rows is None else [fx.Int32(r) for r in rows]
            return [ok.select(r * K + a_col, fx.Int32(_DROP)) for (_, ok), r in zip(live, rows)]

        def context(nt, b0, nb, e):
            cb = nt * BNC + wave
            okc = cb < I16
            return dict(
                nb=nb,
                okc=okc,
                w=_rsrc(_address(p_w) + fx.Int64(e) * W_BYTES, W_BYTES),
                d=_rsrc(_address(p_d) + fx.Int64(e) * D_BYTES, D_BYTES),
                wvo=okc.select(lane * 16, fx.Int32(_DROP)),
                dvo=okc.select(lane * 4, fx.Int32(_DROP)),
                wg=cb * (NBLK * W16_BLOCK_BYTES),
                wu=(cb + I16) * (NBLK * W16_BLOCK_BYTES),
                dg=cb * (KD * W16_D_BLOCK_BYTES),
                du=(cb + I16) * (KD * W16_D_BLOCK_BYTES),
                ws=_rsrc(_address(p_ws) + fx.Int64(e) * (N * 4), N * 4),
            )

        def out_of(nt, b0, nb):
            # landing blocks b0 .. b0 + nb - 1 (nb 0: every store dropped); FP8 of packet p's row 16 r + r16 at
            # qvo[p] + 16 r I, its scale (wave 0, K group 0) at svo[p] + its SX2 position
            cb = nt * BNC + wave
            okc = cb < I16
            rs = _rsrc(_address(p_land) + fx.Int64(b0) * GBLK, P * GBLK)
            qvo, svo = [], []
            for p in range(P):
                live = fx.Int32(p) < nb
                qvo.append((live & okc).select(p * GBLK + r16 * I + 16 * cb + 4 * g4, fx.Int32(_DROP)))
                sok = live & (wave == 0) & (g4 == 0)
                svo.append(sok.select(p * GBLK + 64 * I + nt * 256 + r16 * 8, fx.Int32(_DROP)))
            return dict(rs=rs, qvo=qvo, svo=svo, b0=b0, nb=nb)

        def load_w(cx, j):
            g = _load(cx["w"], cx["wvo"], cx["wg"] + j * W16_BLOCK_BYTES, 4)
            u = _load(cx["w"], cx["wvo"], cx["wu"] + j * W16_BLOCK_BYTES, 4)
            dg = _load(cx["d"], cx["dvo"], cx["dg"] + (j >> 2) * W16_D_BLOCK_BYTES, 1)[0]
            du = _load(cx["d"], cx["dvo"], cx["du"] + (j >> 2) * W16_D_BLOCK_BYTES, 1)[0]
            return g + u + [dg, du]

        def decode(raw, gu, j):
            w4, d = (raw[0:4], raw[8]) if gu == 0 else (raw[4:8], raw[9])
            return _decode16(w4, d, j)

        def decode_units(raw, gu, j, out):
            # IL: decode() as VALU units for a compute stage (the LUT, then a word a unit: a dword pair's shifts with
            # its first word), into out[0..7]
            w4, d = (raw[0:4], raw[8]) if gu == 0 else (raw[4:8], raw[9])
            lut, nib = {}, {}

            def table():
                lut["t"] = fp8_lut(d, fx.Uint32(j & 3) * fx.Uint32(0x01010101))

            def word(c):
                def fn():
                    if c % 2 == 0:
                        nib[c // 2] = _nibbles(w4[c : c + 2])
                    out[2 * c : 2 * c + 2] = _decode_word(nib[c // 2][c % 2], lut["t"])
                return fn

            return [(table, 4)] + [(word(c), 8 if c % 2 == 0 else 6) for c in range(4)]

        def ep_tab(old, p):
            # IL, memory part: the epilogue table's x scales of packet p's rows and this lane's channel factors
            tab = old[1]
            return (_lds_vec(tab + (64 * p + 4 * r16) * 4, 4, fx.Float32),
                    _lds_vec(tab + 1024 + (16 * wave + 4 * g4) * 4, 4, fx.Float32),
                    _lds_vec(tab + 1536 + (16 * wave + 4 * g4) * 4, 4, fx.Float32))

        def ep1_units(old, p, r, tv, d):
            # IL, compute part: block (p, r) of the previous item -> BF16 values d["xb"], this lane's |max| d["m"]
            acc = old[0]
            xsv, sg, su = tv
            g, u = acc[(p, r, 0)], acc[(p, r, 1)]
            vals = [None] * 4

            def one(v):
                def fn():
                    xs = xsv[r]
                    gg, uu = swiglu_clamp(g[v] * sg[v] * xs, u[v] * su[v] * xs, SWIGLU_LIMIT)
                    vals[v] = _silu_mul(gg, uu)
                return fn

            def fin():
                xb = [(_bf16_rne_bits(x) & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32) for x in vals]
                m = abs(xb[0])
                for x in xb[1:]:
                    m = fx.maxnumf(m, abs(x))
                d["xb"], d["m"] = xb, m

            return [(one(v), 13) for v in range(4)] + [(fin, 24)]

        def ep_x(p, r, m):
            # IL, memory part: the row's |max| over this wave's 4 lane groups -> LDS
            for sh in (16, 32):
                m = fx.maxnumf(m, _bpermute(((lane ^ sh) & 63) * 4, m.bitcast(fx.Int32)).bitcast(fx.Float32))
            _lds_store(lds + QP + (p % 2) * Q_SET + ((16 * r + r16) * 8 + wave) * 4, [m.bitcast(fx.Uint32)])

        def ep_rd(p, r):
            # IL, memory part: the 8 waves' maxima of the block's rows
            at = lds + QP + (p % 2) * Q_SET + (16 * r + r16) * 32
            return [_lds_vec(at + 16 * h, 4, fx.Float32) for h in range(2)]

        def ep2_units(old, p, r, xb, vecs):
            # IL, compute part: amax over the 8 waves -> scale, FP8 of block (p, r) and their stores
            o = old[2]
            d = {}

            def amax():
                part = [vec[i] for vec in vecs for i in range(4)]
                a = part[0]
                for v in part[1:]:
                    a = fx.maxnumf(a, v)
                scale = _div_240(a)
                d["s"] = (scale == 0.0).select(fx.Float32(1.0), scale)

            def recip():
                d["y"] = fx.minnumf(_recip(d["s"]), fx.Float32(G128_CLAMP))

            def store():
                _store_s(o["rs"], [_pack_fp8x4([v * d["y"] for v in xb])], o["qvo"][p], 16 * r * I)
                _store_s(o["rs"], [d["s"].bitcast(fx.Uint32)], o["svo"][p], (32 * (r % 2) + r // 2) * 4)

            return [(amax, 13), (recip, 5), (store, 10)]

        def load_a(aoff, kb, p):
            return _load(x_rsrc, aoff[p], kb * 128, 4)

        def read_a(slot):
            return [
                [w for h in range(2) for w in _lds_vec(a_r[h] + slot * PB + r * 2048, 4)]
                for r in range(4)
            ]

        def swiglu_vals(old, p):
            # old: the previous item's accumulators, its table, out rows; x scale of row 64 p + 16 r + r16 at
            # table word 64 p + 4 r16 + r, channel factors gate c at word 256 + c, up c at 384 + c.
            acc, tab = old[0], old[1]
            xsv = _lds_vec(tab + (64 * p + 4 * r16) * 4, 4, fx.Float32)
            sg = _lds_vec(tab + 1024 + (16 * wave + 4 * g4) * 4, 4, fx.Float32)
            su = _lds_vec(tab + 1536 + (16 * wave + 4 * g4) * 4, 4, fx.Float32)
            out = []
            for r in range(4):
                g, u = acc[(p, r, 0)], acc[(p, r, 1)]
                xs = xsv[r]
                vals = []
                for v in range(4):
                    gg, uu = swiglu_clamp(g[v] * sg[v] * xs, u[v] * su[v] * xs, SWIGLU_LIMIT)
                    vals.append(_silu_mul(gg, uu))
                out.append(vals)
            return out

        def q_phase1(old, p):
            # packet p's BF16 mid (kept for phase 2), per row this wave's |max| -> LDS
            vals = swiglu_vals(old, p)
            out = []
            for r in range(4):
                xb = [(_bf16_rne_bits(v) & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32) for v in vals[r]]
                m = abs(xb[0])
                for v in xb[1:]:
                    m = fx.maxnumf(m, abs(v))
                for sh in (16, 32):
                    m = fx.maxnumf(m, _bpermute(((lane ^ sh) & 63) * 4, m.bitcast(fx.Int32)).bitcast(fx.Float32))
                _lds_store(lds + QP + (p % 2) * Q_SET + ((16 * r + r16) * 8 + wave) * 4, [m.bitcast(fx.Uint32)])
                out.append(xb)
            return out

        def q_phase2(old, p, xb):
            # the row's amax over the 8 waves (its 128-column group) -> scale, FP8
            o = old[2]
            for r in range(4):
                at = lds + QP + (p % 2) * Q_SET + (16 * r + r16) * 32
                vecs = [_lds_vec(at + 16 * h, 4, fx.Float32) for h in range(2)]
                part = [vec[i] for vec in vecs for i in range(4)]
                amax = part[0]
                for v in part[1:]:
                    amax = fx.maxnumf(amax, v)
                scale = _div_240(amax)
                scale = (scale == 0.0).select(fx.Float32(1.0), scale)
                y = fx.minnumf(_recip(scale), fx.Float32(G128_CLAMP))
                _store_s(o["rs"], [_pack_fp8x4([v * y for v in xb[r]])], o["qvo"][p], 16 * r * I)
                _store_s(o["rs"], [scale.bitcast(fx.Uint32)], o["svo"][p], (32 * (r % 2) + r // 2) * 4)

        def count(o):
            # 1 per block of the item in its chunk (every wave's stores complete)
            cnt = _address(p_cnt)
            _when(tid < o["nb"], lambda: atomic_add_global_at(cnt + fx.Int64(((o["b0"] + tid) // CHB) * 4), 1))

        def etab_load(b0, nt, e_ws):
            # threads 0..64 P - 1: sorted id of the tile's row tid; 256..511: channel factor of item channel tid - 256
            c = tid - 256
            ch = (c & 127) + nt * 128
            ok = (tid >= 256) & (ch < I)
            sid = _load(ids_rsrc, (tid < 64 * P).select((b0 * 64 + tid) * 4, fx.Int32(_DROP)), 0, 1)[0]
            cs = _load(e_ws, ok.select((ch + (c >> 7) * I) * 4, fx.Int32(_DROP)), 0, 1)[0]
            return sid, cs

        def etab_addr(tab):
            rw = tid & 255  # row 64 p + 16 r + r16 -> word 64 p + 4 r16 + r
            xs_at = tab + ((rw & ~63) + 4 * (rw & 15) + ((rw >> 4) & 3)) * 4
            return (tid < 256).select(xs_at, tab + 1024 + (tid - 256) * 4)

        def compute(st, p, first, act, cx, units=()):
            # act: packets with MFMAs (None: all); SKIP 3: packet p > 0 past the tile's blocks branches around its MFMAs;
            # units (IL): VALU work emitted between the MFMAs, kept there by sched_group_barrier (MFMA, then its VALU)
            if units and act is not None and p >= act:
                for fn, _ in units:
                    fn()
                return
            if units:
                hg, hu = st["held"]
                aw = st["aw"]
                order = [(c, r, gu) for c in range(4) for r in range(4) for gu in range(2)]
                slot = _spread([n for _, n in units], len(order))
                cnts = [0] * len(order)
                new = {}
                for i, (c, r, gu) in enumerate(order):
                    if gu == 0:
                        xop = _pack64(aw[r][2 * c], aw[r][2 * c + 1])
                    h = hg if gu == 0 else hu
                    k = (p, r, gu)
                    src = zero if (first and c == 0) else new.get(k, st["acc"].get(k, zero))
                    new[k] = _mfma(_pack64(h[2 * c], h[2 * c + 1]), xop, src)
                    for u, (fn, n) in enumerate(units):
                        if slot[u] == i:
                            fn()
                            cnts[i] += n
                for n in cnts:
                    rocdl.sched_group_barrier(0x008, 1, 0)
                    if n:
                        rocdl.sched_group_barrier(0x402, n, 0)
                st["acc"].update(new)
                return
            if act is None or p < act:
                hg, hu = st["held"]
                aw = st["aw"]
                keys = [(p, r, gu) for r in range(4) for gu in range(2)]

                def run(mfmas):
                    new = {k: st["acc"].get(k, zero) for k in keys}
                    if mfmas:
                        for c in range(4):
                            for r in range(4):
                                xop = _pack64(aw[r][2 * c], aw[r][2 * c + 1])
                                for gu, h in ((0, hg), (1, hu)):
                                    src = zero if (first and c == 0) else new[(p, r, gu)]
                                    new[(p, r, gu)] = _mfma(_pack64(h[2 * c], h[2 * c + 1]), xop, src)
                    return [_raw(new[k]) for k in keys]

                if SKIP == 3 and p > 0:
                    vals = _if_vals(fx.Int32(p) < cx["nb"], lambda: run(True), lambda: run(False), [T.f32x4] * len(keys))
                else:
                    vals = run(True)
                st["acc"].update({k: Vec(v) for k, v in zip(keys, vals)})

        def stage(st, kb, p, cx, aoff, nxt, kn, old=None, tail=None, act=None):
            # kb: this item's K block (int, or the loop's Int32); tail: index of a peeled last block
            first = isinstance(kb, int) and kb == 0
            s_g = kb * P + p if isinstance(kb, int) else None
            last = tail == TAIL - 1 and p == P - 1
            _prio(0)
            if not last:
                _lds_store(a_w + ((p + 1) % 2) * PB, st["a_q"].pop(0))
            st["aw"] = read_a(p % 2)
            # x packet of stage t (issued before the W loads: loads complete in order, a slow W load would hold
            # back the count of every later x packet) = kb P + p + PF + 1 (past S: the next item's)
            if tail is not None and (NBLK - TAIL + tail) * P + p + PF + 1 >= S:
                t = (NBLK - TAIL + tail) * P + p + PF + 1 - S
                st["a_q"].append(load_a(nxt["aoff"], t // P, t % P))
            else:
                st["a_q"].append(load_a(aoff, kb + (p + PF + 1) // P, (p + PF + 1) % P))
            rocdl.sched_barrier(0)
            if p == 0:
                # block kb's W: decoded here (the other group's MFMAs cover the VALU; IL: in block kb - 1's compute
                # stages), then W of block kb + RS (past the end: the next item's)
                if not IL:
                    raw = st["raw"].pop(0)
                    st["held"] = (decode(raw, 0, kb), decode(raw, 1, kb))
                if tail is not None and NBLK - TAIL + tail + RS >= NBLK:
                    st["raw"].append(load_w(nxt["cx"], NBLK - TAIL + tail + RS - NBLK))
                else:
                    st["raw"].append(load_w(cx, kb + RS))
            if DYN:
                # the next item: its ticket, the tile search, the tile's expert / sorted ids, offsets, descriptors
                if s_g == tk_take:
                    kn["t"] = _if_vals(tid == 0, lambda: [_raw(tk_add(kn["q"]))], lambda: [_raw(fx.Int32(0))],
                                       [T.i32])[0]
                elif s_g == tk_resolve:
                    t_k = fx.Int32(kn.pop("t"))
                    _when(tid == 0, lambda: resolve(kn["q"], t_k))
                elif s_g == tk_search:
                    # none left: the next item is this one again, its loads harmless, the loop ends
                    q2, it2 = ticket_read()
                    live = it2 >= 0
                    nxt["q"], nxt["valid"] = q2, live.select(fx.Int32(1), fx.Int32(0))
                    nxt["item"] = live.select(it2, kn["item"])
                    t_n = nxt["item"] // NT
                    e_n = search_wave(t_n)
                    if XRDY:
                        x_wait(e_n)
                    nxt["b0"], nxt["nb"] = tile_of(t_n, e_n, _uniform)
                    nxt["nt"] = nxt["item"] - t_n * NT
                elif s_g == tk_tile:
                    nxt["e"] = _load(se_rsrc, nxt["b0"] * 4, 0, 1)[0]
                    nxt["sids"] = sid_loads(nxt["b0"])
                elif s_g == tk_ctx:
                    nxt["e"] = _uniform(fx.Int32(nxt["e"]))
                    if XRDY:
                        nxt["rows"] = row_loads(nxt["nb"], nxt["sids"])
                    else:
                        nxt["aoff"] = a_offs(nxt["nb"], nxt["sids"])
                    nxt["cx"] = context(nxt["nt"], nxt["b0"], nxt["nb"], nxt["e"])
                elif XRDY and s_g == tk_ctx + 1:
                    nxt["aoff"] = a_offs(nxt["nb"], nxt["sids"], nxt.pop("rows"))
            elif s_g == 0:
                nxt["word"] = _lds_word(tw_at + kn[0] * 4)
            elif s_g == 1:
                nxt["nt"], nxt["b0"], nxt["nb"] = split(kn[1], nxt["word"])
                nxt["e"] = _load(se_rsrc, nxt["b0"] * 4, 0, 1)[0]
                nxt["sids"] = sid_loads(nxt["b0"])
            elif s_g == 2:
                nxt["e"] = _uniform(fx.Int32(nxt["e"]))
                nxt["aoff"] = a_offs(nxt["nb"], nxt["sids"])
                nxt["cx"] = context(nxt["nt"], nxt["b0"], nxt["nb"], nxt["e"])
            if tail == TAIL - 2 and p == 0:  # this item's epilogue table: sorted ids / channel factors, x scales, LDS
                st["e1"] = etab_load(st["b0"], st["nt"], cx["ws"])
            if tail == TAIL - 1 and p == 0:
                sid, cs = st.pop("e1")
                xs = _load(xs_rsrc, (tid < 64 * P).select((fx.Int32(sid) & 0xFFFFFF) * 4, fx.Int32(_DROP)), 0, 1)[0]
                st["e2"] = (tid < 256).select(fx.Int32(xs), fx.Int32(cs))
            if tail == TAIL - 1 and p == 1:
                _lds_store(etab_addr(st["tab"]), [st.pop("e2")])
            if old is not None and IL:
                # the previous item's epilogue, block b = stage s_g: its |max| exchange here at b + 1, the maxima
                # read at b + 2; the table values for this stage's block
                ep = st.setdefault("ep", {})
                if 1 <= s_g <= 4 * P:
                    ep_x((s_g - 1) % P, (s_g - 1) // P, ep[s_g - 1].pop("m"))
                if 2 <= s_g <= 4 * P + 1:
                    ep[s_g - 2]["part"] = ep_rd((s_g - 2) % P, (s_g - 2) // P)
                if s_g < 4 * P:
                    st["tv"] = ep_tab(old, p)
            elif old is not None:
                # the previous item's epilogue: phase 1 of packet p in stage (0, p), its phase 2 a stage later
                if kb == 0 and p > 0 or kb == 1 and p == 0:
                    q_phase2(old, (p - 1) % P, st.pop("qv"))
                if kb == 0:
                    st["qv"] = q_phase1(old, p)
            if old is not None and kb == KB_CNT and p == 0:
                count(old[2])
            rocdl.s_waitcnt(lgkmcnt=0)
            _stage_end()
            _prio(3)
            units = []
            if IL:
                if old is not None and 2 <= s_g <= 4 * P + 1:
                    e2 = st["ep"].pop(s_g - 2)
                    units += ep2_units(old, (s_g - 2) % P, (s_g - 2) // P, e2["xb"], e2["part"])
                if old is not None and s_g < 4 * P:
                    units += ep1_units(old, p, kb, st.pop("tv"), st["ep"].setdefault(s_g, {}))
                # W of K block kb + 1 (past the end: the next item's block 0): its gate half at packet 0, up at 1;
                # none in the K loop of a wave without channels in the item (its held W: the zeros of dropped loads)
                words = [None] * 8
                if act is None:
                    units += decode_units(st["raw"][0], p, kb + 1, words)
            compute(st, p, first, act, cx, units)
            if IL:
                pin = (lambda w: w) if act is not None else _pin
                st.setdefault("held_n", [None] * P)[p] = [pin(w) for w in (words if act is None else st["held"][p])]
                if old is not None and s_g < 4 * P:
                    e1 = st["ep"][s_g]
                    e1["m"], e1["xb"] = _pin(e1["m"]), [_pin(x) for x in e1["xb"]]
                if p == P - 1:
                    st["raw"].pop(0)
                    st["held"] = tuple(st.pop("held_n"))
            _prio(0)
            _stage_end()

        def pack_loop(st):
            out = [_raw(st["acc"][k]) for k in KEYS]
            out += _u32s([w for raw in st["raw"] for w in raw])
            out += _u32s([w for a in st["a_q"] for w in a])
            if IL:
                out += _u32s([w for h in st["held"] for w in h])
            return out

        def unpack_loop(st, vals):
            n = len(KEYS)
            st["acc"] = {k: Vec(v) for k, v in zip(KEYS, vals[:n])}
            w = [fx.Uint32(v) for v in vals[n:]]
            st["raw"] = [w[NW * q : NW * q + NW] for q in range(NR)]
            i = NW * NR
            st["a_q"] = [w[i + 4 * q : i + 4 * q + 4] for q in range(PF)]
            if IL:
                i += 4 * PF
                st["held"] = (w[i : i + 8], w[i + 8 : i + 16])

        def item(k, vals):
            nt, b0, nb, e = [_uniform(fx.Int32(v)) for v in vals[:4]]
            aoff = [fx.Int32(v) for v in vals[4 : 4 + P]]
            i = 4 + P
            w = [fx.Uint32(v) for v in vals[i : i + 4 * NA + NW * NR + NH]]
            st = dict(
                acc={},
                a_q=[w[4 * q : 4 * q + 4] for q in range(NA)],
                raw=[w[4 * NA + NW * q : 4 * NA + NW * q + NW] for q in range(NR)],
                b0=b0,
                nt=nt,
                tab=lds + A_LDS + (k & 1) * E_SET,
            )
            if IL:
                j = 4 * NA + NW * NR
                st["held"] = (w[j : j + 8], w[j + 8 : j + 16])
            i += 4 * NA + NW * NR + NH
            old = unpack_old(vals[i : len(vals) - NDYN], lds + A_LDS + ((k & 1) ^ 1) * E_SET)
            cx = context(nt, b0, nb, e)
            _lds_store(a_w, st["a_q"].pop(0))
            rocdl.s_waitcnt(lgkmcnt=0)
            _stage_end()
            _when(grp == 1, _stage_end)  # group 1 one barrier behind
            if DYN:
                kn = dict(item=_uniform(fx.Int32(vals[-NDYN])), q=_uniform(fx.Int32(vals[1 - NDYN])))
            else:
                k_n = (k + 1 < n_k).select(k + 1, k)  # the last item prefetches itself again (harmless)
                kn = (k_n, item_of(k_n))
            nxt = {}
            for kb in range(HEAD):
                for p in range(P):
                    stage(st, kb, p, cx, aoff, nxt, kn, old)

            def mid_loop(act):
                def mid(it, lv):
                    st2 = dict(b0=b0)
                    unpack_loop(st2, lv)
                    kb0 = HEAD + it * RS
                    for jj in range(RS):
                        for p in range(P):
                            stage(st2, kb0 + jj, p, cx, aoff, nxt, kn, act=act)
                    return pack_loop(st2)

                return _carry(0, MID // RS, pack_loop(st), mid)

            # two K loops: this wave has channels in the item (every packet), or none
            types = [v.type for v in pack_loop(st)]
            unpack_loop(st, _if_vals(cx["okc"], lambda: mid_loop(None), lambda: mid_loop(0), types))
            for t in range(TAIL):
                for p in range(P):
                    stage(st, NBLK - TAIL + t, p, cx, aoff, nxt, kn, tail=t)
            _when(grp == 0, _stage_end)  # realign the groups
            assert len(st["a_q"]) == NA and len(st["raw"]) == NR and not st.get("ep")
            rocdl.s_waitcnt(lgkmcnt=0)
            _stage_end()
            out = [_raw(fx.Int32(nxt[kk])) for kk in ("nt", "b0", "nb", "e")]
            out += [_raw(fx.Int32(v)) for v in nxt["aoff"]]
            out += _u32s([w for a in st["a_q"] for w in a])
            out += _u32s([w for raw in st["raw"] for w in raw])
            if IL:
                out += _u32s([w for h in st["held"] for w in h])
            out += pack_old(st["acc"], (nt, b0, nb))
            if DYN:
                out += [_raw(fx.Int32(v)) for v in (nxt["item"], nxt["q"], k + 1, nxt["valid"])]
            return out

        def pack_old(acc, ctx3):
            return [_raw(acc.get(k, zero)) for k in KEYS] + [_raw(fx.Int32(v)) for v in ctx3]

        def unpack_old(vals, tab):
            n = len(KEYS)
            acc = {k: Vec(v) for k, v in zip(KEYS, vals[:n])}
            nt_o, b0_o, nb_o = [_uniform(fx.Int32(v)) for v in vals[n:]]
            return acc, tab, out_of(nt_o, b0_o, nb_o)

        def run(q0=None, it0=None):
            if DYN:
                t0 = it0 // NT
                e0 = search_wave(t0)
                if XRDY:
                    x_wait(e0)
                    gpu.barrier()
                b00, nb0 = tile_of(t0, e0, _uniform)
                nt0 = it0 - t0 * NT
            else:
                nt0, b00, nb0 = split(item_of(fx.Int32(0)), _lds_word(tw_at))
            e0 = _uniform(fx.Int32(_load(se_rsrc, b00 * 4, 0, 1)[0]))
            sids0 = sid_loads(b00)
            aoff0 = a_offs(nb0, sids0, row_loads(nb0, sids0) if XRDY else None)
            cx0 = context(nt0, b00, nb0, e0)
            raws = [load_w(cx0, j) for j in range(RS)]
            init = [_raw(fx.Int32(v)) for v in (nt0, b00, nb0, e0)] + [_raw(v) for v in aoff0]
            for t in range(NA):
                init += _u32s(load_a(aoff0, t // P, t % P))
            if IL:
                # block 0's W decoded ahead (IL: every block's in the previous block's compute stages)
                held = [w for gu in range(2) for w in decode(raws[0], gu, 0)]
                raws = raws[1:]
            init += _u32s([w for raw in raws for w in raw])
            if IL:
                init += _u32s(held)
            # no previous item: nb 0 drops every store and count
            z = fx.Int32(0)
            init += pack_old({}, (z, z, z))
            if DYN:
                init += [_raw(fx.Int32(v)) for v in (it0, q0, 0, 1)]
                vals = _while(init, lambda v: fx.Int32(v[-1]) != 0, lambda v: item(fx.Int32(v[-2]), v))
                last = fx.Int32(vals[-2]) - 1
            else:
                vals = _carry(0, n_k, init, item)
                last = n_k - 1
            old = unpack_old(vals[4 + P + 4 * NA + NW * NR + NH : len(vals) - NDYN], lds + A_LDS + (last & 1) * E_SET)
            for p in range(P):
                xb = q_phase1(old, p)
                rocdl.s_waitcnt(lgkmcnt=0)
                _stage_end()
                q_phase2(old, p, xb)
            rocdl.s_waitcnt(vmcnt=0)
            _stage_end()
            count(old[2])

        if DYN:
            _when(tid == 0, lambda: resolve(xcd, tk_add(xcd)))
            rocdl.s_waitcnt(lgkmcnt=0)
            gpu.barrier()
            q0, it0 = ticket_read()
            _when(it0 >= 0, lambda: run(q0, it0))
            finish()
        else:
            _when(n_k > 0, run)

    def entry(ptrs, M, xr=None):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        lds = _lds_base(XR_AT + (WORLD * (E + 1) * 4 if XRDY else 0))
        L = fx.Int32(gpu.block_id("x"))
        body(tid, lane, wave, L, lds, ptrs, M, xr)

    if XRDY:

        @flyc.kernel(known_block_size=[512, 1, 1], name=kernel_name(P))
        def a8w4_gateup_lm_xr(
            p_x: fx.Pointer,
            p_w: fx.Pointer,
            p_d: fx.Pointer,
            p_land: fx.Pointer,
            p_cnt: fx.Pointer,
            p_sorted_ids: fx.Pointer,
            p_sorted_experts: fx.Pointer,
            p_num_valid: fx.Pointer,
            p_w_scale: fx.Pointer,
            p_x_scale: fx.Pointer,
            p_tick: fx.Pointer,
            p_xrow: fx.Pointer,
            p_xneed: fx.Pointer,
            p_flags: fx.Pointer,
            p_epoch: fx.Pointer,
            p_err: fx.Pointer,
            M: fx.Int32,
            rank: fx.Int32,
            limit: fx.Int32,
        ):
            ptrs = (p_x, p_w, p_d, p_land, p_cnt, p_sorted_ids, p_sorted_experts, p_num_valid, p_w_scale, p_x_scale,
                    p_tick)
            entry(ptrs, M, (p_xrow, p_xneed, p_flags, p_epoch, p_err, rank, limit))

        return launcher(a8w4_gateup_lm_xr, lambda a: (CUS, 1, 1), (512, 1, 1), packed_fp32=bool(PK))

    @flyc.kernel(known_block_size=[512, 1, 1], name=kernel_name(P))
    def a8w4_gateup_lm(
        p_x: fx.Pointer,
        p_w: fx.Pointer,
        p_d: fx.Pointer,
        p_land: fx.Pointer,
        p_cnt: fx.Pointer,
        p_sorted_ids: fx.Pointer,
        p_sorted_experts: fx.Pointer,
        p_num_valid: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_x_scale: fx.Pointer,
        p_tick: fx.Pointer,
        M: fx.Int32,
    ):
        ptrs = (p_x, p_w, p_d, p_land, p_cnt, p_sorted_ids, p_sorted_experts, p_num_valid, p_w_scale, p_x_scale,
                p_tick)
        entry(ptrs, M)

    return launcher(a8w4_gateup_lm, lambda a: (CUS, 1, 1), (512, 1, 1), packed_fp32=bool(PK))
