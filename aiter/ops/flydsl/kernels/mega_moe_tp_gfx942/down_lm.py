# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""a8w4_down_lm<BM>_h: the H-split Down of the DS DP4 prefill tier (TUNE's dp_hsplit; kernels.md 3.4 E), large row
tiles: hybrid-eval large_M's K loop on the TP4 Down's 8-byte MXFP4 layout, x the mid all-gather's landing."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm, scf
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw

from ..communication_ops_utils import atomic_or_global_at
from .common import (
    _DROP,
    _EPOCH_BITS,
    D_BLOCK_BYTES,
    ERR_ENTRY,
    SYS,
    W_BLOCK_BYTES,
    _address,
    _ballot_any,
    _load,
    _load_if,
    _mfma,
    _pack64,
    _perm,
    _rsrc,
    _spin,
    _uniform,
    _when,
    delta_bytes,
    delta_dwords,
    fp8_lut,
    launcher,
    weight_bytes,
)
from .stream import _lds_base, _lds_store, _lds_vec


def _carry(lb, ub, init, fn):
    # scf.for over [lb, ub) carrying raw values of any type.
    loc = ir.Location.unknown()
    op = scf.ForOp(fx.Int32(lb).ir_value(), fx.Int32(ub).ir_value(), fx.Int32(1).ir_value(), list(init), loc=loc)
    with ir.InsertionPoint(op.body):
        out = fn(fx.Int32(op.induction_variable), list(op.inner_iter_args))
        scf.YieldOp(list(out), loc=loc)
    return list(op.results)


def _if_vals(cond, then_fn, else_fn, types):
    # scf.if with results: both branches return raw values of the given types.
    loc = ir.Location.unknown()
    op = scf.IfOp(_raw(cond), list(types), has_else=True, loc=loc)
    with ir.InsertionPoint(op.regions[0].blocks[0]):
        scf.YieldOp(list(then_fn()), loc=loc)
    with ir.InsertionPoint(op.regions[1].blocks[0]):
        scf.YieldOp(list(else_fn()), loc=loc)
    return list(op.results)


def _pin(value):
    # Empty asm with side effects: the value is computed before this point (LLVM would sink a pure value to its use).
    raw = _raw(value)
    out = llvm.inline_asm(raw.type, [raw], "", "=v,0", has_side_effects=True)
    return Vec(out) if isinstance(value, Vec) else type(value)(out)


def _prio(value):
    rocdl.sched_barrier(0)
    rocdl.s_setprio(value)
    rocdl.sched_barrier(0)


def _rta2(lo, hi):
    # Two finite f32 -> BF16 pair, round to nearest, ties away from zero (prefill's _pack_bf16_rta).
    return _perm(hi.bitcast(fx.Uint32) + fx.Uint32(0x8000), lo.bitcast(fx.Uint32) + fx.Uint32(0x8000), 0x07060302)


def _stage_end():
    rocdl.sched_barrier(0)
    rocdl.s_barrier()
    rocdl.sched_barrier(0)


def _store_s(rsrc, words, voffset, soffset, aux):
    words = list(words)
    value = fx.Int32(words[0]) if len(words) == 1 else Vec.from_elements(words, fx.Uint32).bitcast(fx.Int32)
    rocdl.raw_ptr_buffer_store(
        value.ir_value(),
        rsrc,
        fx.Int32(voffset).ir_value(),
        fx.Int32(soffset).ir_value(),
        aux=ir.IntegerAttr.get(fx.Int32.ir_type, aux),
    )


def _u32s(vals):
    return [fx.Uint32(v).ir_value() for v in vals]


BN = 256  # columns of an item (4 waves x 64)
PB = 8192  # bytes of an LDS packet: 64 rows x 128 B of FP8
B_LDS = 4 * PB  # the K block's W: 256 rows x 128 FP8
A_LDS = 2 * PB  # the x ring: two 64-row packets (also the epilogue staging, 8 waves x 16 rows x 128 B)


def _decode_words(raw, lut):
    # 8 bytes of the 8-byte layout (K 16 g .. 16 g + 15 of a row) -> 16 FP8 bytes in K order (_decode_pair's bits).
    lo, hi = lut
    sign = fx.Uint32(0x80808080)
    mag = fx.Uint32(0x07070707)
    wide = Vec.from_elements(list(raw), fx.Uint32).bitcast(fx.Uint64)[0]
    right = Vec.from_elements([wide >> 4], fx.Uint64).bitcast(fx.Uint32)
    left = Vec.from_elements([wide << 4], fx.Uint64).bitcast(fx.Uint32)
    words = []
    for c in range(2):
        r = fx.Uint32(raw[c])
        even = (fx.Uint32(left[c]) & sign) | _perm(hi, lo, r & mag)
        odd = (r & sign) | _perm(hi, lo, fx.Uint32(right[c]) & mag)
        words += [even, odd]
    return words


def compile_a8w4_down_lm(
    *,
    N,
    K,
    P=4,
    XCD_CH=40,
    XCDS=8,
    CUS=304,
    ROWB=640,
    WORLD=4,
    CHB=64,
    CH_MAX=1024,
    CB0=0,
    NCB=0,
    PF=2,
    EPI_NEXT=1,
    G128=0,
    SX2=0,
    CPRIO=3,
    GBLOCK=0,
    EXTRA=-1,
    TRIM=False,
):
    """Build a8w4_down_lm<64 P>_h, the H-split Down's C; returns launch(land, w, w_delta, out, sorted_ids,
    sorted_expert_ids, w_scale, tiles, n_tiles, flags, epoch, err, rscale, M, rank, rows, limit, stream) (n_tiles int32
    [1] on the device: hsplit.compile_lm_tiles' count; sorted_ids, M unused).

    x is the mid all-gather's landing uint8 [WORLD, rows, ROWB] (midag.py; slot q: rank q's quarter of K by sorted row
    -- the hybrid's a2 layout: a tile's x is contiguous; prefill.compile_a8w4_gemm1 QOUT: FP8 of K q IQ .. + IQ - 1 and
    its f32 scale s_q at byte IQ); w / w_delta: the 8-byte A8W4 layout of [E, N, K]; w_scale f32 [E, N];
    sorted_expert_ids int32 per 64-row sorted block; tiles int32 [n_tiles]: first sorted block | blocks << 24 (1 .. P
    consecutive blocks of one expert). Writes the tiles' rows of out BF16 [rows, N] (by sorted row): out[r, n] =
    bf16_rta(sum_k x[r, k] W_e[n, k] w_scale[e, n]) on the last quarter's scale: the accumulators go from quarter q's
    scale to q + 1's (x s_q / s_q+1) where K crosses into q + 1, rscale f32 [rows] = that s of each row it wrote
    (system scope: the route sum multiplies by it). Before an item's rows are read: until flags[q CH_MAX + c] is
    epoch[0] (ag_send's) for every other rank q and chunk c (CHB sorted blocks) of its rows, at most limit (then
    ERR_ENTRY in err, rows read as they are).

    Item = tile x 256 columns; CUS persistent workgroups, workgroup g (XCD g % XCDS) runs its XCD's items (chunks of
    XCD_CH consecutive items, chunk c on XCD c % XCDS) g // XCDS, + CUS / XCDS, ...; no MFMAs on a tile's packets past
    its blocks. An item's epilogue runs in the next item's first K block (memory part of stage p: its packet p's two
    slices, before the stage's MFMAs overwrite their accumulators; staging in a third LDS area). PF: stages between a
    load and the LDS write of its data (x packets; W pieces: BM 256 2 issued in stage 0 / 1 and decoded in stage 2 / 3,
    BM 128 issued in stage 0, decoded in 1). CB0, NCB > 0: only column blocks CB0 .. CB0 + NCB - 1 (of BN columns) of
    every tile (the H-split's column groups: one launch each, their pushes under the next one). Whole rounds (L8): with
    n_extra = n_tiles % CUS, EXTRA >= 0 appends column block EXTRA of the last n_extra tiles to the items, TRIM leaves
    them out (the one-column-block group after the EXTRA one: its items whole rounds of the CUS workgroups; XCD_CH =
    CUS / XCDS keeps an XCD's chunks whole rounds too).

    PF 1: x one stage less ahead (registers); EPI_NEXT 0: the epilogue at the item's end, staged in the x ring; CPRIO:
    the compute part's s_setprio. G128 (M6; ROWB = IQ = 128 NF + 64): 1 x 128 block scales -- the landing's slots in
    blocks of 64 sorted rows (GBLOCK; else chunks of CHB blocks), each its FP8 rows then their f32 scales group-major
    ([NF + 1 groups][64 rows]); K reordered (w2 the same way): K block kb < WORLD NF is quarter kb // NF's group kb % NF,
    the last WORLD / 2 blocks two 64-K tail groups each (quarters 2 t, 2 t + 1); a unit (1 M slice x 2 N slices over one
    group's K) accumulates into a partial whose elements the next unit's MFMAs retire (acc = fma(partial, s, acc), one
    pinned FMA per MFMA; the hybrid kloop's issue_pairs), scales one stage ahead (SX2: rows r, r + 32 in one 8-byte
    load), a skipped packet's pending unit retired by a select over the candidates at the next K block (retire_tail);
    out = the scaled sums (rscale not written)."""
    assert P in (2, 4) and K % WORLD == 0 and N % BN == 0 and CUS % XCDS == 0, (P, K, N)
    assert not TRIM or NCB == 1, (TRIM, NCB)
    KB64 = K // 64
    NBLK = KB64 // 2  # K blocks of 128
    KQ = delta_dwords(K)
    W_BYTES, D_BYTES = weight_bytes(N, K), delta_bytes(N, K)
    WT_BYTES = 16 * KB64 * W_BLOCK_BYTES  # an expert's weights of one item (16 row groups of 16 W rows)
    DT_BYTES = 16 * KQ * D_BLOCK_BYTES
    NT = NCB if NCB else N // BN  # column blocks of an item's tile in this launch, from CB0
    assert CB0 + NT <= N // BN, (CB0, NT, N)
    S = NBLK * P  # stages of an item: K block kb, packet p
    O_PITCH = N * 2
    STG_LDS = 8 * 2048 if EPI_NEXT else 0  # per wave 16 rows x 128 B
    LDS_BYTES = B_LDS + A_LDS + STG_LDS
    CPX = CUS // XCDS  # workgroups per XCD
    AW = 4  # words of an x packet in registers
    IQ = K // WORLD  # K of a rank's quarter
    BQ = IQ // 16  # 16-byte blocks of a quarter
    # A K128 block crossing a quarter boundary has it 64 bytes in (lane j >= 4 past it): BQ = 4 (mod 8).
    assert IQ % 64 == 0 and BQ % 8 == 4 and ROWB >= IQ + (0 if G128 else 4) and ROWB % 16 == 0, (IQ, ROWB)
    assert 2 * (WORLD - 1) <= 64 and WORLD & (WORLD - 1) == 0, WORLD
    # (K block, K64 half) where quarter q + 1 starts: the accumulators x s_q / s_q+1 before its MFMAs
    RESC = {divmod((IQ // 64) * (q + 1), 2): q for q in range(WORLD - 1)}
    if G128:
        RESC = {}
    GA = 1  # G128: the scales loaded one stage ahead
    if G128:
        assert ROWB == IQ and IQ % 128 == 64 and WORLD % 2 == 0, (ROWB, IQ)
        NF = IQ // 128  # full 128-K groups of a quarter (then its 64-K tail group)
        NFULL = WORLD * NF  # K blocks of one full group each
        assert NBLK == NFULL + WORLD // 2, NBLK
        # M6: the landing in blocks of 64 sorted rows (the Gate/Up's G128 writes a block's FP8 rows, then its
        # scales; the all-gather's chunks are whole blocks: rows of IQ + 4 (NF + 1) bytes on average)
        CH_ROWS = 64 if GBLOCK else CHB * 64
        CHUNK_BYTES = CH_ROWS * (IQ + 4 * (NF + 1))
    # The stages whose memory part loads the scales of a rescale RS_AHEAD stages later (the packet's rows)
    RS_AHEAD = 2
    RS_LOAD = {kb * P + p - RS_AHEAD: (kb, p) for (kb, _), _ in RESC.items() for p in range(P)}
    assert all(s >= 0 for s in RS_LOAD), RS_LOAD
    # K block kb + 1's W pieces q (row group 4 (wave >> 1) + q): issued in stage B_LD[q], decoded into LDS in B_WR[q]
    # (after stage 0's read of block kb: the block's W is held in registers).
    if P == 4:
        B_LD, B_WR = ([0, 0, 1, 1], [2, 2, 3, 3]) if PF >= 2 else ([0, 1, 2, 2], [1, 2, 3, 3])
    else:
        B_LD, B_WR = [0, 0, 0, 0], [1, 1, 1, 1]
    NA = PF + 1  # x packets in registers at an item's start: its stages 0 .. PF
    assert PF in (1, 2) and S % 2 == 0 and S - PF - 3 > 2, S

    def body(tid, lane, wave, L, lds, ptrs, hs):
        p_x, p_w, p_d, p_out, p_se, p_ws, p_tiles, p_nt, p_fl, p_ep, p_err, p_rs = ptrs
        rank, rows_cap, limit = hs
        n_tiles = _uniform(fx.Int32(_load(_rsrc(_address(p_nt), 4), 0, 0, 1)[0]))
        grp, wv = wave >> 2, wave & 3
        g4, r16 = lane >> 4, lane & 15
        # a bound below _DROP (masked rows must stay out of range)
        x_rsrc = _rsrc(_address(p_x), fx.Int32(_DROP - 0x100))
        se_rsrc = _rsrc(_address(p_se), fx.Int32(0x7FFFFFF0))
        tl_rsrc = _rsrc(_address(p_tiles), n_tiles * 4)
        zero = Vec.filled(4, 0.0, fx.Float32)
        # LDS: row r of a 64 x 128 B packet at r * 128, 16-byte column c at ((r ^ c) & 7) * 16 (conflict-free b128).
        odd = wave & 1
        b_w = lds + (16 * (wave >> 1) + r16) * 128 + ((r16 ^ (4 * odd + g4)) & 7) * 16
        b_r = [lds + (16 * wv + r16) * 128 + ((r16 ^ (g4 + 4 * h)) & 7) * 16 for h in range(2)]
        a_row = tid >> 3
        a_w = lds + B_LDS + a_row * 128 + ((a_row ^ (tid & 7)) & 7) * 16
        a_r = [lds + B_LDS + (16 * grp + r16) * 128 + ((r16 ^ (g4 + 4 * h)) & 7) * 16 for h in range(2)]
        # Epilogue staging (past the x ring; EPI_NEXT 0: the x ring): per wave 16 rows x 128 B, 16-byte pieces swizzled.
        stg = lds + (B_LDS + A_LDS if EPI_NEXT else B_LDS) + wave * 2048
        stg_w = [stg + r16 * 128 + (((2 * n + (g4 >> 1)) ^ (r16 & 7)) * 16) + (g4 & 1) * 8 for n in range(4)]
        srow = lane >> 3
        stg_r = stg + srow * 128 + (((lane & 7) ^ srow) * 16)
        o_voff = srow * O_PITCH + (lane & 7) * 16
        w_voff = lane * 8
        d_voff = (lane >> 5) * 64 + r16 * 4
        a_col = (tid & 7) * 16
        want = _uniform(fx.Int32(_load(_rsrc(_address(p_ep), 4), 0, 0, 1, aux=SYS)[0]))
        fl_rsrc = _rsrc(_address(p_fl), (WORLD * CH_MAX + 2 * WORLD) * 4)
        rs_rsrc = _rsrc(_address(p_rs), rows_cap * 4)
        slot = rows_cap * ROWB  # a rank's slot of the landing
        if G128:  # whole chunks
            slot = ((rows_cap + CH_ROWS - 1) // CH_ROWS) * CHUNK_BYTES
        # x: lane offsets of every load (a straddling K block: lanes j >= 4 read the next quarter), the rows' offsets
        # scalar. Padding rows are read as they are (their out rows are never summed).
        a_vo = a_row * ROWB + a_col
        a_vs = a_vo + ((tid & 7) >> 2) * (slot - IQ)
        acc_row = 16 * grp + r16  # the lane's accumulator row (MFMA output token l % 16) of a tile, + 32 r + 64 p
        sc_vo, rs_vo = acc_row * ROWB, acc_row * 4
        if G128:
            a_vt = a_vo + ((tid & 7) >> 2) * (slot - 64)  # a tail block: lanes j >= 4 the next quarter's tail
            sc_vr = [rs_vo + 128 * r for r in range(2)]  # the scale of accumulator row r (+ 32 r) of a packet

        # Items of this XCD: XCD-local index i = g // XCDS + CPX k, chunk i // XCD_CH of the XCD = global chunk
        # (i // XCD_CH) * XCDS + xcd.
        xcd, j0 = L % XCDS, L // XCDS
        n_items = n_tiles * NT
        if const_expr(TRIM):
            n_items = n_items - (n_tiles - (n_tiles // CUS) * CUS)
        if const_expr(EXTRA >= 0):
            n_extra = n_tiles - (n_tiles // CUS) * CUS
            n_items = n_items + n_extra
        full = n_items // (XCDS * XCD_CH)
        rest = n_items - full * (XCDS * XCD_CH) - xcd * XCD_CH
        n_x = full * XCD_CH + (rest < 0).select(fx.Int32(0), (rest > XCD_CH).select(fx.Int32(XCD_CH), rest))
        n_k = (n_x - j0 + (CPX - 1)) // CPX
        n_k = (n_x > j0).select(n_k, fx.Int32(0))

        def item_of(k):
            i = j0 + k * CPX
            return ((i // XCD_CH) * XCDS + xcd) * XCD_CH + i % XCD_CH

        def tile_word(item):
            tile = item // NT
            if const_expr(EXTRA >= 0):
                # an appended item j = item - n_tiles NT: tile n_tiles - n_extra + j
                tile = (item < n_tiles * NT).select(tile, item - n_tiles * (NT - 1) - n_extra)
            return _load(tl_rsrc, fx.Int32(0), tile * 4, 1)[0]

        def split(item, word):
            w = _uniform(fx.Int32(word))
            nt = item - (item // NT) * NT + CB0
            if const_expr(EXTRA >= 0):
                nt = (item < n_tiles * NT).select(nt, fx.Int32(EXTRA))
            return nt, w & 0xFFFFFF, w >> 24

        def context(nt, b0, nb, e):
            return dict(
                nt=nt,
                nb=nb,
                w=_rsrc(_address(p_w) + fx.Int64(e) * W_BYTES + fx.Int64(nt) * WT_BYTES, WT_BYTES),
                d=_rsrc(_address(p_d) + fx.Int64(e) * D_BYTES + fx.Int64(nt) * DT_BYTES, DT_BYTES),
                ws=_rsrc(_address(p_ws) + fx.Int64(e) * (N * 4) + fx.Int64(nt) * (BN * 4), BN * 4),
                # rows past the tile's blocks are out of range: their stores are dropped (nb 0: all)
                out=_rsrc(
                    _address(p_out) + fx.Int64(b0) * (64 * O_PITCH) + fx.Int64(nt) * (BN * 2),
                    (nb > 0).select(nb * (64 * O_PITCH) - (O_PITCH - BN * 2), fx.Int32(0)),
                ),
            )

        def load_a(kb, p, bn):
            # packet p's rows (past the tile's blocks: its first packet's again)
            b0_, nb_ = bn
            row0 = (fx.Int32(p) < nb_).select(b0_ * 64 + 64 * p, b0_ * 64)
            if G128:
                base = (row0 // CH_ROWS) * CHUNK_BYTES + (row0 % CH_ROWS) * IQ
                if kb < NFULL:
                    q, j = divmod(kb, NF)
                    return _load(x_rsrc, a_vo, base + q * slot + 128 * j, 4)
                return _load(x_rsrc, a_vt, base + 2 * (kb - NFULL) * slot + 128 * NF, 4)
            qlo, qhi = (8 * kb) // BQ, (8 * kb + 7) // BQ
            soff = row0 * ROWB + qlo * slot + (8 * kb - BQ * qlo) * 16
            return _load(x_rsrc, a_vs if qhi != qlo else a_vo, soff, 4)

        def put_a(dst, words):
            _lds_store(dst, list(words))

        def scale_loads(b0, nb, kb, p):
            # For the rescale at K block kb of packet p: s_q, s_q+1 of the lane's two accumulator rows of the packet
            # (rows past the tile's blocks: 0).
            q = [rq for (rkb, _), rq in RESC.items() if rkb == kb][0]
            row0 = (fx.Int32(p) < nb).select(b0 * 64 + 64 * p, b0 * 64)  # (past the blocks: unused)
            return [_load(x_rsrc, sc_vo, (row0 + 32 * r) * ROWB + IQ + (q + i) * slot, 1)[0] for i in range(2)
                    for r in range(2)]

        def ratios(b0, nb, kb, p, sc):
            # s_q / s_q+1 of the packet's two accumulator rows (1 without scales); past the last boundary the last
            # quarter's scale into rscale (one lane a row: lane group 0 of the column-0 waves), system scope.
            q = [rq for (rkb, _), rq in RESC.items() if rkb == kb][0]
            f = [fx.Uint32(v).bitcast(fx.Float32) for v in sc]
            out = []
            for r in range(2):
                den = f[2 + r]
                out.append((den == 0.0).select(fx.Float32(1.0), f[r] / den))
            if q == WORLD - 2:
                ok = (wv == 0) & (g4 == 0) & (fx.Int32(p) < nb)
                for r in range(2):
                    _store_s(rs_rsrc, [fx.Uint32(sc[2 + r])], ok.select(rs_vo, fx.Int32(_DROP)),
                             (b0 * 64 + 64 * p + 32 * r) * 4, SYS)
            return out

        def flag_at(b0, nb):
            # Lanes 0 .. 2 (WORLD - 1) - 1 read the flags of the rows' chunks (at most 2) of every other rank.
            c0, c1 = b0 // CHB, (b0 + nb - 1) // CHB
            k = lane % (WORLD - 1)
            c = c0 + lane // (WORLD - 1)
            live = (lane < 2 * (WORLD - 1)) & (c <= c1)
            return live, (((rank + 1 + k) & (WORLD - 1)) * CH_MAX + c) * 4

        def flag_vals(b0, nb):
            live, at = flag_at(b0, nb)
            return _load_if(fl_rsrc, live, at, 1, aux=SYS)[0]

        def flags_wait(b0, nb, seen):
            live, at = flag_at(b0, nb)  # recomputed (scalar inputs): only the loaded words stay live meanwhile

            def behind(v):
                return ((fx.Int32(v) - want) & _EPOCH_BITS) > (_EPOCH_BITS >> 1)

            def slow():
                def poll():
                    return _ballot_any(live & behind(_load_if(fl_rsrc, live, at, 1, aux=SYS)[0]))

                failed = fx.Int32(_load(_rsrc(_address(p_err), 4), 0, 0, 1, aux=SYS)[0]) != 0
                late = _spin(poll, failed.select(fx.Int32(0), limit))
                _when(late & (lane == 0), lambda: atomic_or_global_at(_address(p_err), ERR_ENTRY))

            _when(_ballot_any(live & behind(seen)), slow)

        def load_b(cx, kb, q):
            # Piece q of K block kb: 16 W rows (row group 4 (wave >> 1) + q) x 64 K (chunk 2 kb + odd).
            rg = 4 * (wave >> 1) + q
            w = _load(cx["w"], w_voff, (rg * KB64 + 2 * kb + odd) * W_BLOCK_BYTES, 2)
            d = _load(cx["d"], d_voff, (rg * KQ + kb // 2) * D_BLOCK_BYTES, 1)[0]
            return w + [d]

        def write_b(kb, q, piece):
            dst = b_w + q * PB
            sel = fx.Uint32((2 * (kb % 2) + odd) * 0x01010101)
            _lds_store(dst, _decode_words(piece[:2], fp8_lut(piece[2], sel)))

        def read_held():
            return {(n, h): _lds_vec(b_r[h] + n * PB, 4) for n in range(4) for h in range(2)}

        def read_a(s):
            return {(r, h): _lds_vec(a_r[h] + (s % 2) * PB + r * 4096, 4) for r in range(2) for h in range(2)}

        def op(v, w):
            return _pack64(v[2 * w], v[2 * w + 1])

        def compute(acc, first, p, nb, held, aops, resc=None):
            keys = [(2 * p + r, n) for r in range(2) for n in range(4)]

            def run(mfmas):
                new = {k: acc.get(k, zero) for k in keys}
                if mfmas:
                    for h in range(2):
                        if resc is not None and resc[0] == h:  # into the next quarter's scale
                            for key in keys:
                                rr = resc[1][key[0] - 2 * p]
                                new[key] = Vec.from_elements([new[key][e] * rr for e in range(4)], fx.Float32)
                        for w in range(2):
                            for n in range(4):
                                bop = op(held[(n, h)], w)
                                for r in range(2):
                                    key = (2 * p + r, n)
                                    src = zero if (first and h == 0 and w == 0) else new[key]
                                    new[key] = _mfma(bop, op(aops[(r, h)], w), src)
                return [_raw(new[k]) for k in keys]

            if p == 0:
                vals = run(True)
            else:  # no MFMAs on packets past the tile's blocks
                vals = _if_vals(fx.Int32(p) < nb, lambda: run(True), lambda: run(False), [T.f32x4] * len(keys))
            for k, v in zip(keys, vals):
                acc[k] = Vec(v)

        def g_groups(kb):
            # G128: (quarter, group) of K block kb's halves (a full block: one)
            if kb < NFULL:
                return [divmod(kb, NF)]
            t = kb - NFULL
            return [(2 * t, NF), (2 * t + 1, NF)]

        def g_scales(kb, p, b0, nb):
            # G128: per group of K block kb, the scales of the lane's two accumulator rows of packet p (past the
            # tile's blocks: its first packet's rows)
            row0 = (fx.Int32(p) < nb).select(b0 * 64 + 64 * p, b0 * 64)
            base = (row0 // CH_ROWS) * CHUNK_BYTES + CH_ROWS * IQ + (row0 % CH_ROWS) * 4
            if SX2:  # rows r, r + 32 of a 64-row block adjacent: one 8-byte load a group
                return [[fx.Uint32(v).bitcast(fx.Float32) for v in
                         _load(x_rsrc, acc_row * 8, base + q * slot + j * (CH_ROWS * 4), 2)] for q, j in g_groups(kb)]
            return [[fx.Uint32(_load(x_rsrc, sc_vr[r], base + q * slot + j * (CH_ROWS * 4), 1)[0]).bitcast(fx.Float32)
                     for r in range(2)] for q, j in g_groups(kb)]

        def g_units(kb):
            # G128: a stage's units (M slice r, N pair n2, halves): one group's K each; hybrid order
            halves = [(0, 1)] if kb < NFULL else [(0,), (1,)]
            return [(r, n2, hs) for hs in halves for n2 in range(2) for r in range(2)]

        def g_keys(r, n2, p):
            return [(2 * p + r, 2 * n2 + i) for i in range(2)]

        def set_elem(v, e, x):
            vals = [v[i] for i in range(4)]
            vals[e] = x
            return Vec.from_elements(vals, fx.Float32)

        def g_retire(old, part, s, mul):
            return part * s if mul else fx.Float32(fx.fma(part, s, old))

        def g_stage(acc, gst, kb, p, nb, held, aops, scs):
            # G128: the stage's units; each MFMA of a unit retires (at most) one element of the previous unit
            # (gst: its partial pb, scale sb, target keys, mul: its K block is the item's first -- acc = partial x s).
            units = g_units(kb)
            pkeys, pmul = gst["keys"], gst["mul"]
            touched = list(pkeys or []) + [k for r, n2, _ in units[:-1] for k in g_keys(r, n2, p)]
            last = units[-1]

            def run(mfmas):
                a = {k: acc.get(k, zero) for k in touched}
                if not mfmas:
                    return [_raw(a[k]) for k in touched] + [_raw(t) for t in gst["pb"]] + [_raw(gst["sb"])]
                prev = (gst["pb"], gst["sb"], pkeys, pmul) if pkeys else None
                for r, n2, hs in units:
                    s_u = scs[hs[0] if kb >= NFULL else 0][r]
                    part = [None, None]
                    steps = [(h, w, i) for h in hs for w in range(2) for i in range(2)]
                    for mi, (h, w, i) in enumerate(steps):
                        src = zero if (h == hs[0] and w == 0) else part[i]
                        part[i] = _mfma(op(held[(2 * n2 + i, h)], w), op(aops[(r, h)], w), src)
                        if prev is not None:
                            rocdl.sched_barrier(0)
                            for x in range(8):
                                if x * len(steps) // 8 == mi:
                                    pi, e = divmod(x, 4)
                                    key = prev[2][pi]
                                    v = g_retire(a[key][e], prev[0][pi][e], prev[1], prev[3])
                                    a[key] = set_elem(a[key], e, _pin(v))
                            rocdl.sched_barrier(0)
                    prev = (part, s_u, g_keys(r, n2, p), kb == 0)
                return [_raw(a[k]) for k in touched] + [_raw(t) for t in prev[0]] + [_raw(prev[1])]

            types = [T.f32x4] * (len(touched) + 2) + [T.f32]
            if p == 0:
                vals = run(True)
            else:  # no MFMAs on packets past the tile's blocks (their pending unit: g_tail)
                vals = _if_vals(fx.Int32(p) < nb, lambda: run(True), lambda: run(False), types)
            for k, v in zip(touched, vals):
                acc[k] = Vec(v)
            gst.update(pb=[Vec(vals[-3]), Vec(vals[-2])], sb=fx.Float32(vals[-1]), keys=g_keys(last[0], last[1], p),
                       mul=kb == 0)
        def g_tail(acc, gst, kb, nb):
            # G128: a tile of nb < P blocks -- the pending unit is packet nb - 1's last of K block kb: retired
            # by a select over the candidates (no branch changes an accumulator index), then zeroed.
            cands = [g_keys(1, 1, c) for c in range(P - 1)]
            keys = [k for ks in cands for k in ks]

            def fix():
                a = {k: acc.get(k, zero) for k in keys}
                for c, ks in enumerate(cands):
                    on = nb == c + 1
                    for pi, key in enumerate(ks):
                        vals = []
                        for e in range(4):
                            old = a[key][e]
                            vals.append(on.select(g_retire(old, gst["pb"][pi][e], gst["sb"], kb == 0), old))
                        a[key] = Vec.from_elements(vals, fx.Float32)
                return [_raw(a[k]) for k in keys] + [_raw(zero), _raw(zero)]

            def keep():
                return [_raw(acc.get(k, zero)) for k in keys] + [_raw(t) for t in gst["pb"]]

            vals = _if_vals(nb < P, fix, keep, [T.f32x4] * (len(keys) + 2))
            for k, v in zip(keys, vals):
                acc[k] = Vec(v)
            gst["pb"] = [Vec(vals[-2]), Vec(vals[-1])]

        def g_finish(acc, gst, nb):
            # G128, the item's end: the pending unit (outside any MFMA shadow)
            g_tail(acc, gst, NBLK - 1, nb)
            for pi, key in enumerate(gst["keys"]):
                acc[key] = Vec.from_elements(
                    [g_retire(acc[key][e], gst["pb"][pi][e], gst["sb"], False) for e in range(4)], fx.Float32)

        def epilogue(acc, cs, out, js=None):
            js = list(range(2 * P)) if js is None else js
            for j in js:
                words = []
                for n in range(4):
                    v = acc[(j, n)]
                    vals = [v[e] * cs[n][e] for e in range(4)]
                    words += [_rta2(vals[0], vals[1]), _rta2(vals[2], vals[3])]
                for n in range(4):
                    _lds_store(stg_w[n], words[2 * n : 2 * n + 2])
                row0 = 64 * (j // 2) + 32 * (j % 2) + 16 * grp
                for h in range(2):
                    x = _lds_vec(stg_r + 8 * h * 128, 4)
                    _store_s(out, [x[0], x[1], x[2], x[3]], o_voff, (row0 + 8 * h) * O_PITCH + wv * 128, 0)

        def item(k, vals):
            # vals: this item's (nt, b0, nb, e), x packets of stages 0 .. PF (its first W block is in LDS), the previous
            # item's accumulators, channel factors and out rows.
            nt, b0, nb, e = [_uniform(fx.Int32(v)) for v in vals[:4]]
            a_q = [[fx.Uint32(v) for v in vals[4 + AW * i : 4 + AW * (i + 1)]] for i in range(NA)]
            cx = context(nt, b0, nb, e)
            o = 4 + AW * NA
            sc_q, gst = [], {"pb": None, "sb": None, "keys": None, "mul": False}
            if G128:  # the scales of stages 0 .. GA - 1 (full blocks: one group each)
                sc_q = [[[fx.Float32(v) for v in vals[o + 2 * i : o + 2 * i + 2]]] for i in range(GA)]
                o += 2 * GA
            acc, cs_o, out_o = unpack_old(vals[o:]) if EPI_NEXT else ({}, None, None)
            put_a(a_w, a_q.pop(0))
            rocdl.s_waitcnt(lgkmcnt=0)
            _stage_end()
            _when(grp == 1, _stage_end)  # group 1 one barrier behind
            k_n = (k + 1 < n_k).select(k + 1, k)  # the last item prefetches itself again (harmless)
            item_n = item_of(k_n)
            nxt, b_ld, held, cs = {}, {}, None, None
            sc_ahead = {}  # (kb, p) -> scales loaded RS_AHEAD stages before its rescale

            def g_load(s):
                # G128: the scales of stage s + GA (past S: the next item's)
                u = s + GA
                if u < S:
                    sc_q.append(g_scales(*divmod(u, P), b0, nb))
                else:
                    sc_q.append(g_scales(*divmod(u - S, P), nxt["b0"], nxt["nb"]))

            for s in range(S):
                kb, p = divmod(s, P)
                first, last = kb == 0, kb == NBLK - 1
                scs = sc_q.pop(0) if G128 else None
                # memory part
                _prio(0)
                if s + 1 < S:
                    put_a(a_w + ((s + 1) % 2) * PB, a_q.pop(0))
                if p == 0:
                    held = read_held()
                for q in range(4):
                    if B_WR[q] == p:  # the last block: the next item's first one
                        write_b(0 if last else kb + 1, q, b_ld.pop(q))
                aops = read_a(s)
                if s == 0:
                    nxt["word"] = tile_word(item_n)
                elif s == 1:
                    nxt["nt"], nxt["b0"], nxt["nb"] = split(item_n, nxt["word"])
                    nxt["e"] = _load(se_rsrc, fx.Int32(0), nxt["b0"] * 4, 1)[0]
                elif s == 2:
                    nxt["e"] = _uniform(fx.Int32(nxt["e"]))
                    nxt["cx"] = context(nxt["nt"], nxt["b0"], nxt["nb"], nxt["e"])
                    nxt["fl"] = flag_vals(nxt["b0"], nxt["nb"])
                if s == S - PF - 3:  # the next item's rows landed
                    flags_wait(nxt["b0"], nxt["nb"], nxt["fl"])
                if s in RS_LOAD:  # the scales of a rescale RS_AHEAD stages on
                    sc_ahead[RS_LOAD[s]] = scale_loads(b0, nb, *RS_LOAD[s])
                if G128:
                    g_load(s)
                t = s + PF + 1  # x packet of stage t (past S: the next item's)
                tkb, tp = divmod(t - S if t >= S else t, P)
                a_q.append(load_a(tkb, tp, (nxt["b0"], nxt["nb"]) if t >= S else (b0, nb)))
                for q in range(4):
                    if B_LD[q] == p:  # the last block: the next item's first one
                        b_ld[q] = load_b(nxt["cx"], 0, q) if last else load_b(cx, kb + 1, q)
                if s == S - 1:
                    cs = [_load(cx["ws"], g4 * 16, (64 * wv + 16 * n) * 4, 4) for n in range(4)]
                if first and EPI_NEXT:
                    epilogue(acc, cs_o, out_o, [2 * p, 2 * p + 1])
                rocdl.s_waitcnt(lgkmcnt=0)
                _stage_end()
                # compute part
                _prio(CPRIO)
                resc = None
                for (rkb, rh), rq in RESC.items():
                    if rkb == kb:
                        resc = (rh, ratios(b0, nb, kb, p, sc_ahead.pop((kb, p))))
                if G128:
                    if p == 0 and kb > 0:
                        g_tail(acc, gst, kb - 1, nb)
                    g_stage(acc, gst, kb, p, nb, held, aops, scs)
                else:
                    compute(acc, first, p, nb, held, aops, resc)
                _prio(0)
                _stage_end()
            _when(grp == 0, _stage_end)  # realign the groups
            assert not b_ld and len(a_q) == NA and not sc_ahead and len(sc_q) == (GA if G128 else 0)
            if G128:
                g_finish(acc, gst, nb)
            if not EPI_NEXT:
                epilogue(acc, f32s(cs), cx["out"])
            rocdl.s_waitcnt(lgkmcnt=0)
            _stage_end()
            out = [_raw(fx.Int32(nxt[kk])) for kk in ("nt", "b0", "nb", "e")]
            out += _u32s([w for a in a_q for w in a])
            out += [_raw(v) for sc in sc_q for g in sc for v in g]
            if EPI_NEXT:
                out += pack_old(acc, cs, (nt, b0, nb))
            return out

        def f32s(cs):
            return [[fx.Uint32(c).bitcast(fx.Float32) for c in cw] for cw in cs]

        KEYS = [(j, n) for j in range(2 * P) for n in range(4)]

        def pack_old(acc, cs, ctx3):
            # carried into the next item: accumulators, channel factors (raw words), the out rows' (nt, b0, nb)
            if cs is None:
                cs = [[fx.Uint32(0)] * 4] * 4
            return [_raw(acc.get(k, zero)) for k in KEYS] + _u32s([c for cw in cs for c in cw]) + [
                _raw(fx.Int32(v)) for v in ctx3]

        def unpack_old(vals):
            acc = {k: Vec(v) for k, v in zip(KEYS, vals[: len(KEYS)])}
            cw = [fx.Uint32(v) for v in vals[len(KEYS) : len(KEYS) + 16]]
            nt_o, b0_o, nb_o = [_uniform(fx.Int32(v)) for v in vals[len(KEYS) + 16 :]]
            out = context(nt_o, b0_o, nb_o, fx.Int32(0))["out"]
            return acc, f32s([cw[4 * n : 4 * n + 4] for n in range(4)]), out

        def run():
            item0 = item_of(fx.Int32(0))
            nt0, b00, nb0 = split(item0, tile_word(item0))
            e0 = _uniform(fx.Int32(_load(se_rsrc, fx.Int32(0), b00 * 4, 1)[0]))
            cx0 = context(nt0, b00, nb0, e0)
            for q in range(4):
                write_b(0, q, load_b(cx0, 0, q))
            init = [_raw(fx.Int32(v)) for v in (nt0, b00, nb0, e0)]
            flags_wait(b00, nb0, flag_vals(b00, nb0))
            for t in range(NA):
                tkb, tp = divmod(t, P)
                init += _u32s(load_a(tkb, tp, (b00, nb0)))
            if G128:
                init += [_raw(v) for t in range(GA) for g in g_scales(*divmod(t, P), b00, nb0) for v in g]
            if EPI_NEXT:  # no previous item: nb 0 drops it
                init += pack_old({}, None, (fx.Int32(0), fx.Int32(0), fx.Int32(0)))
            vals = _carry(0, n_k, init, item)
            if EPI_NEXT:  # the last item's epilogue
                acc_l, cs_l, out_l = unpack_old(vals[4 + AW * NA + (2 * GA if G128 else 0) :])
                epilogue(acc_l, cs_l, out_l)

        _when(n_k > 0, run)

    VAR = ("_g" if G128 else "") + ("" if PF == 2 else f"_pf{PF}") + ("" if EPI_NEXT else "_e0") + ("_x2" if SX2 else "")
    VAR += "" if CPRIO == 3 else f"_cp{CPRIO}"

    @flyc.kernel(known_block_size=[512, 1, 1], name=f"a8w4_down_lm{64 * P}_h" + VAR + (f"_c{CB0}{NT}" if NCB else ""))
    def a8w4_down_lm_h(
        p_x: fx.Pointer,
        p_w: fx.Pointer,
        p_d: fx.Pointer,
        p_out: fx.Pointer,
        p_sorted_ids: fx.Pointer,
        p_sorted_experts: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_tiles: fx.Pointer,
        p_ntiles: fx.Pointer,
        p_flags: fx.Pointer,
        p_epoch: fx.Pointer,
        p_err: fx.Pointer,
        p_rscale: fx.Pointer,
        M: fx.Int32,
        rank: fx.Int32,
        rows: fx.Int32,
        limit: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        lds = _lds_base(LDS_BYTES)
        L = fx.Int32(gpu.block_id("x"))
        P_ = (p_x, p_w, p_d, p_out, p_sorted_experts, p_w_scale, p_tiles, p_ntiles, p_flags, p_epoch, p_err, p_rscale)
        body(tid, lane, wave, L, lds, P_, (rank, rows, limit))

    def grid(a):
        return (CUS, 1, 1)

    return launcher(a8w4_down_lm_h, grid, (512, 1, 1), packed_fp32=False)
