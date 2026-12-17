# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""a8w4_down_lm<64 P>_rs: the prefill Down (kernels.md 3.4 E), large row tiles x CB columns of this rank's
H / W over the whole K = W I, x the mid all-gather's landing (xfer.compile_send)."""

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
    ERR_ENTRY,
    SYS,
    W16_BLOCK_BYTES,
    W16_D_BLOCK_BYTES,
    _address,
    _ballot_any,
    _decode_words,
    _load,
    _load_if,
    _mfma,
    _pack64,
    _perm,
    _rsrc,
    _spin,
    _uniform,
    _when,
    delta_bytes_w16,
    delta_dwords_w16,
    fp8_lut,
    launcher,
    weight_bytes,
)
from .stream import _lds_base, _lds_store, _lds_vec
from .spec import CB_CHOICES, CHB
from .xfer import CH_MAX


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


PB = 8192  # bytes of an LDS packet: 64 rows x 128 B of FP8
A_LDS = 2 * PB  # the x ring: two 64-row packets (P 4: also the epilogue staging, 8 waves x 16 rows x CB / 2 B)
WHOLES = ("", "extra", "trim")


def kernel_name(P, CB, CB0, NCB):
    """Symbol of a8w4_down_lm<64 P>_rs, also the layer's path label of its launch."""
    return f"a8w4_down_lm{64 * P}_rs_bn{CB}_c{CB0}{NCB}"


def compile_down_lm(spec, *, P, CB, CB0, NCB, WHOLE=""):
    """Launcher (land, w, w_delta, out, sorted_ids, sorted_expert_ids, w_scale, tiles, n_tiles, flags, epoch, err, M,
    rank, rows, limit, stream) of a8w4_down_lm<64 P>_rs_bn<CB>_c<CB0><NCB> on spec.CUS persistent workgroups of 512
    threads: one column group of the prefill Down (n_tiles int32 [1] on the device: hsplit.compile_lm_tiles' count;
    sorted_ids and M not read).

    land: the mid all-gather's landing uint8 [W, rows / 64 blocks, 64 (I + 4 NG)] (xfer.compile_send; slot q: rank
    q's I slice by sorted row, in blocks of 64 rows: the block's FP8 rows of I bytes, then their f32 scales of its NG
    1 x 128 groups, group-major [NG][64 rows], gateup_lm's; a slot addressed from its 64-bit base); w / w_delta: w2h,
    the 16-byte A8W4 layout of [E, H / W, W I], K in weights.w2_k_order (128-K block kb < W NF: group kb % NF of rank
    slot kb // NF; past those, rank slots 2 t and 2 t + 1's 64-K tail groups, t = kb - W NF); w_scale f32
    [E, H / W]; sorted_expert_ids int32 per 64-row sorted block; tiles int32 [n_tiles]: first sorted block | blocks <<
    24 (1 .. P consecutive blocks of one expert).
    Writes the tiles' rows of out BF16 [rows, H / W] (by sorted row): out[r, n] = bf16_rta(sum_g s_g[r] sum_(k in g)
    x[r, k] W_e[n, k] w_scale[e, n]) over the 1 x 128 groups g, the groups in K order, the first one multiplied, then
    acc = fma(partial, s_g, acc). Before an item's rows are read: until flags[q CH_MAX + c] is epoch[0] (send's) for
    every other rank q and chunk c (CHB sorted blocks) of its rows, at most limit (then ERR_ENTRY in err, rows read as
    they are).

    Item = tile x CB (128 / 256) columns of column blocks CB0 .. CB0 + NCB - 1 (of CB columns); workgroup g (XCD g %
    XCDS) runs its XCD's items (chunks of CUS / XCDS consecutive items, chunk c on XCD c % XCDS) g // XCDS, + CUS /
    XCDS, ...; no MFMAs on a tile's packets past its blocks. WHOLE "extra": with n_extra = n_tiles % CUS, column block
    CB0 + NCB of the last n_extra tiles appended to the items; "trim": those left out (the one-block group after the
    "extra" one: its items whole rounds of the CUS workgroups). P 2: the epilogue of an item in the next item's first K
    block (staging in a third LDS area), x packets 2 stages ahead; P 4: at the item's end (staged in the x ring), x 1
    stage ahead."""
    N, K, WORLD, XCDS, CUS = spec.HN, spec.W * spec.I, spec.W, spec.XCDS, spec.CUS
    PF, EPI_NEXT = (2, 1) if P == 2 else (1, 0)
    assert CB in CB_CHOICES and WHOLE in WHOLES, (CB, WHOLE)
    EXTRA, TRIM = (CB0 + NCB if WHOLE == "extra" else -1), WHOLE == "trim"
    NS = CB // 64  # N16 slices of a wave's columns
    NQ = CB // 128  # W pieces (16 rows x 128 K) a wave loads per K block
    B_LDS = CB * 128  # the K block's W: CB rows x 128 FP8
    RB = 32 * NS  # bytes of a wave's row of output (its NS x 16 columns, BF16)
    assert P in (2, 4) and K % WORLD == 0 and N % 128 == 0 and CUS % XCDS == 0, (P, K, N)
    assert NCB > 0 and (not TRIM or NCB == 1) and (CB0 + NCB + (EXTRA >= 0)) * CB <= N, (TRIM, NCB, CB0, N)
    assert K % 128 == 0, K
    NBLK = K // 128  # K blocks of 128
    KQ = delta_dwords_w16(K)  # delta dwords of a lane: 4 K blocks each
    W_BYTES, D_BYTES = weight_bytes(N, K), delta_bytes_w16(N, K)
    WT_BYTES = CB // 16 * NBLK * W16_BLOCK_BYTES  # an expert's weights of one item (CB / 16 row groups of 16 W rows)
    DT_BYTES = CB // 16 * KQ * W16_D_BLOCK_BYTES
    NT = NCB  # column blocks of an item's tile in this launch, from CB0
    S = NBLK * P  # stages of an item: K block kb, packet p
    O_PITCH = N * 2
    STG_LDS = 8 * 16 * RB if EPI_NEXT else 0  # per wave 16 rows x RB
    LDS_BYTES = B_LDS + A_LDS + STG_LDS
    CPX = CUS // XCDS  # workgroups per XCD
    XCD_CH = CPX  # items of an XCD chunk: an XCD's chunks whole rounds of its workgroups
    AW = 4  # words of an x packet in registers
    IQ = K // WORLD  # K of a rank's slice (FP8 bytes of a landing row)
    assert 2 * (WORLD - 1) <= 64 and WORLD & (WORLD - 1) == 0, WORLD
    GA = 1  # the scales loaded one stage ahead
    NF, TAILK, NG = spec.NF, spec.T, spec.NG  # full 128-K groups of a slice, its tail group's K (0 / 64), groups
    NFULL = WORLD * NF  # K blocks of one full group each
    assert IQ == spec.I and NBLK == spec.KBLK, (IQ, NBLK)
    # the landing in blocks of 64 sorted rows (gateup_lm writes a block's FP8 rows, then its scales; the all-gather's
    # chunks are whole blocks)
    CH_ROWS = 64
    CHUNK_BYTES = CH_ROWS * spec.ROWB
    # K block kb + 1's W pieces q (row group 2 wave + q): issued in stage B_LD[q], decoded into LDS in B_WR[q] (after
    # stage 0's read of block kb: the block's W is held in registers).
    B_LD, B_WR = ([q for q in range(NQ)], [2 + q for q in range(NQ)]) if P == 4 else ([0] * NQ, [1] * NQ)
    NQ = len(B_LD)  # W pieces of a wave per K block
    NA = PF + 1  # x packets in registers at an item's start: its stages 0 .. PF
    assert PF in (1, 2) and S % 2 == 0 and S - PF - 3 > 2, S

    def body(tid, lane, wave, L, lds, ptrs, hs):
        p_x, p_w, p_d, p_out, p_se, p_ws, p_tiles, p_nt, p_fl, p_ep, p_err = ptrs
        rank, rows_cap, limit = hs
        n_tiles = _uniform(fx.Int32(_load(_rsrc(_address(p_nt), 4), 0, 0, 1)[0]))
        grp, wv = wave >> 2, wave & 3
        g4, r16 = lane >> 4, lane & 15
        x_at = _address(p_x)
        se_rsrc = _rsrc(_address(p_se), fx.Int32(0x7FFFFFF0))
        tl_rsrc = _rsrc(_address(p_tiles), n_tiles * 4)
        zero = Vec.filled(4, 0.0, fx.Float32)
        # LDS: row r of a 64 x 128 B packet at r * 128, 16-byte column c at ((r ^ c) & 7) * 16 (conflict-free b128).
        odd = wave & 1
        # W piece q: rows 16 (2 wave + q) + r16, K 32 g4 .. + 31 -> its two 16-byte columns of the LDS block
        b_w = [[lds + (NQ * odd + q) * PB + (16 * (wave >> 1) + r16) * 128 + ((r16 ^ (2 * g4 + j)) & 7) * 16
                for j in range(2)] for q in range(NQ)]
        b_r = [lds + (16 * wv + r16) * 128 + ((r16 ^ (g4 + 4 * h)) & 7) * 16 for h in range(2)]
        a_row = tid >> 3
        a_w = lds + B_LDS + a_row * 128 + ((a_row ^ (tid & 7)) & 7) * 16
        a_r = [lds + B_LDS + (16 * grp + r16) * 128 + ((r16 ^ (g4 + 4 * h)) & 7) * 16 for h in range(2)]
        # Epilogue staging (past the x ring; P 4: the x ring): per wave 16 rows x RB, 16-byte pieces swizzled; read
        # back LPR lanes a row, RPR rows a read.
        LPR = RB // 16
        RPR = 64 // LPR
        stg = lds + (B_LDS + A_LDS if EPI_NEXT else B_LDS) + wave * (16 * RB)
        stg_w = [stg + r16 * RB + (((2 * n + (g4 >> 1)) ^ (r16 & (LPR - 1))) * 16) + (g4 & 1) * 8 for n in range(NS)]
        srow = lane // LPR
        stg_r = stg + srow * RB + (((lane & (LPR - 1)) ^ (srow & (LPR - 1))) * 16)
        o_voff = srow * O_PITCH + (lane & (LPR - 1)) * 16
        w_voff, d_voff = lane * 16, lane * 4
        a_col = (tid & 7) * 16
        want = _uniform(fx.Int32(_load(_rsrc(_address(p_ep), 4), 0, 0, 1, aux=SYS)[0]))
        fl_rsrc = _rsrc(_address(p_fl), (WORLD * CH_MAX + 2 * WORLD) * 4)
        slot = ((rows_cap + CH_ROWS - 1) // CH_ROWS) * CHUNK_BYTES  # a rank's slot of the landing: whole chunks

        def x_rsrc(q):
            # slot q (a tail block: q and q + 1) from its 64-bit base: the landing may exceed 32-bit offsets
            return _rsrc(x_at + fx.Int64(slot) * q, fx.Int32(_DROP - 0x100))
        # x: lane offsets of every load (a tail block: lanes j >= 4 read the next quarter's tail), the rows' offsets
        # scalar. Padding rows are read as they are (their out rows are never summed).
        a_vo = a_row * IQ + a_col
        a_hi = (tid & 7) >> 2  # lanes j >= 4
        acc_row = 16 * grp + r16  # the lane's accumulator row (MFMA output token l % 16) of a tile, + 32 r + 64 p
        a_vt = a_vo + a_hi * (slot - 64) if TAILK else None

        # Items of this XCD: XCD-local index i = g // XCDS + CPX k, chunk i // XCD_CH of the XCD = global chunk
        # (i // XCD_CH) * XCDS + xcd.
        xcd, j0 = L % XCDS, L // XCDS
        n_items = n_tiles * NT
        if TRIM:
            n_items = n_items - (n_tiles - (n_tiles // CUS) * CUS)
        if EXTRA >= 0:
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
            if EXTRA >= 0:
                # an appended item j = item - n_tiles NT: tile n_tiles - n_extra + j
                tile = (item < n_tiles * NT).select(tile, item - n_tiles * (NT - 1) - n_extra)
            return _load(tl_rsrc, fx.Int32(0), tile * 4, 1)[0]

        def split(item, word):
            w = _uniform(fx.Int32(word))
            nt = item - (item // NT) * NT + CB0
            if EXTRA >= 0:
                nt = (item < n_tiles * NT).select(nt, fx.Int32(EXTRA))
            return nt, w & 0xFFFFFF, w >> 24

        def context(nt, b0, nb, e):
            return dict(
                nt=nt,
                nb=nb,
                w=_rsrc(_address(p_w) + fx.Int64(e) * W_BYTES + fx.Int64(nt) * WT_BYTES, WT_BYTES),
                d=_rsrc(_address(p_d) + fx.Int64(e) * D_BYTES + fx.Int64(nt) * DT_BYTES, DT_BYTES),
                ws=_rsrc(_address(p_ws) + fx.Int64(e) * (N * 4) + fx.Int64(nt) * (CB * 4), CB * 4),
                # rows past the tile's blocks are out of range: their stores are dropped (nb 0: all)
                out=_rsrc(
                    _address(p_out) + fx.Int64(b0) * (64 * O_PITCH) + fx.Int64(nt) * (CB * 2),
                    (nb > 0).select(nb * (64 * O_PITCH) - (O_PITCH - CB * 2), fx.Int32(0)),
                ),
            )

        def load_a(kb, p, bn):
            # packet p's rows (past the tile's blocks: its first packet's again)
            b0_, nb_ = bn
            row0 = (fx.Int32(p) < nb_).select(b0_ * 64 + 64 * p, b0_ * 64)
            base = (row0 // CH_ROWS) * CHUNK_BYTES + (row0 % CH_ROWS) * IQ
            if kb < NFULL:
                q, j = divmod(kb, NF)
                return _load(x_rsrc(q), a_vo, base + 128 * j, 4)
            return _load(x_rsrc(2 * (kb - NFULL)), a_vt, base + 128 * NF, 4)

        def put_a(dst, words):
            _lds_store(dst, list(words))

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
            # Piece q of K block kb: 16 W rows (row group NQ wave + q) x 128 K, and the lane's delta dword
            rg = NQ * wave + q
            w = _load(cx["w"], w_voff, (rg * NBLK + kb) * W16_BLOCK_BYTES, 4)
            return w + [_load(cx["d"], d_voff, (rg * KQ + kb // 4) * W16_D_BLOCK_BYTES, 1)[0]]

        def write_b(kb, q, piece):
            lut = fp8_lut(piece[4], fx.Uint32((kb % 4) * 0x01010101))
            for j in range(2):
                _lds_store(b_w[q][j], _decode_words(piece[2 * j : 2 * j + 2], lut))

        def read_held():
            return {(n, h): _lds_vec(b_r[h] + n * PB, 4) for n in range(NS) for h in range(2)}

        def read_a(s):
            return {(r, h): _lds_vec(a_r[h] + (s % 2) * PB + r * 4096, 4) for r in range(2) for h in range(2)}

        def op(v, w):
            return _pack64(v[2 * w], v[2 * w + 1])

        def g_groups(kb):
            # (quarter, group) of K block kb's halves (a full block: one)
            if kb < NFULL:
                return [divmod(kb, NF)]
            t = kb - NFULL
            return [(2 * t, NF), (2 * t + 1, NF)]

        def g_scales(kb, p, b0, nb):
            # per group of K block kb, the scales of the lane's two accumulator rows of packet p (past the tile's
            # blocks: its first packet's rows): rows r, r + 32 of a 64-row block adjacent, one 8-byte load a group
            row0 = (fx.Int32(p) < nb).select(b0 * 64 + 64 * p, b0 * 64)
            base = (row0 // CH_ROWS) * CHUNK_BYTES + CH_ROWS * IQ + (row0 % CH_ROWS) * 4
            return [[fx.Uint32(v).bitcast(fx.Float32) for v in
                     _load(x_rsrc(q), acc_row * 8, base + j * (CH_ROWS * 4), 2)] for q, j in g_groups(kb)]

        def g_units(kb):
            # a stage's units (M slice r, N pair n2, halves): one group's K each; hybrid order
            halves = [(0, 1)] if kb < NFULL else [(0,), (1,)]
            return [(r, n2, hs) for hs in halves for n2 in range(NS // 2) for r in range(2)]

        def g_keys(r, n2, p):
            return [(2 * p + r, 2 * n2 + i) for i in range(2)]

        def set_elem(v, e, x):
            vals = [v[i] for i in range(4)]
            vals[e] = x
            return Vec.from_elements(vals, fx.Float32)

        def g_retire(old, part, s, mul):
            return part * s if mul else fx.Float32(fx.fma(part, s, old))

        def g_stage(acc, gst, kb, p, nb, held, aops, scs):
            # the stage's units; each MFMA of a unit retires (at most) one element of the previous unit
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
            # a tile of nb < P blocks -- the pending unit is packet nb - 1's last of K block kb: retired
            # by a select over the candidates (no branch changes an accumulator index), then zeroed.
            cands = [g_keys(1, NS // 2 - 1, c) for c in range(P - 1)]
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
            # the item's end: the pending unit (outside any MFMA shadow)
            g_tail(acc, gst, NBLK - 1, nb)
            for pi, key in enumerate(gst["keys"]):
                acc[key] = Vec.from_elements(
                    [g_retire(acc[key][e], gst["pb"][pi][e], gst["sb"], False) for e in range(4)], fx.Float32)

        def epilogue(acc, cs, out, js=None):
            js = list(range(2 * P)) if js is None else js
            for j in js:
                words = []
                for n in range(NS):
                    v = acc[(j, n)]
                    vals = [v[e] * cs[n][e] for e in range(4)]
                    words += [_rta2(vals[0], vals[1]), _rta2(vals[2], vals[3])]
                for n in range(NS):
                    _lds_store(stg_w[n], words[2 * n : 2 * n + 2])
                row0 = 64 * (j // 2) + 32 * (j % 2) + 16 * grp
                for h in range(16 // RPR):
                    x = _lds_vec(stg_r + RPR * h * RB, 4)
                    _store_s(out, [x[0], x[1], x[2], x[3]], o_voff, (row0 + RPR * h) * O_PITCH + wv * RB, 0)

        def item(k, vals):
            # vals: this item's (nt, b0, nb, e), x packets of stages 0 .. PF (its first W block is in LDS), the previous
            # item's accumulators, channel factors and out rows.
            nt, b0, nb, e = [_uniform(fx.Int32(v)) for v in vals[:4]]
            a_q = [[fx.Uint32(v) for v in vals[4 + AW * i : 4 + AW * (i + 1)]] for i in range(NA)]
            cx = context(nt, b0, nb, e)
            o = 4 + AW * NA
            gst = {"pb": None, "sb": None, "keys": None, "mul": False}
            # the scales of stages 0 .. GA - 1 (full blocks: one group each)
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

            def g_load(s):
                # the scales of stage s + GA (past S: the next item's)
                u = s + GA
                if u < S:
                    sc_q.append(g_scales(*divmod(u, P), b0, nb))
                else:
                    sc_q.append(g_scales(*divmod(u - S, P), nxt["b0"], nxt["nb"]))

            for s in range(S):
                kb, p = divmod(s, P)
                first, last = kb == 0, kb == NBLK - 1
                scs = sc_q.pop(0)
                # memory part
                _prio(0)
                if s + 1 < S:
                    put_a(a_w + ((s + 1) % 2) * PB, a_q.pop(0))
                if p == 0:
                    held = read_held()
                for q in range(NQ):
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
                g_load(s)
                t = s + PF + 1  # x packet of stage t (past S: the next item's)
                tkb, tp = divmod(t - S if t >= S else t, P)
                a_q.append(load_a(tkb, tp, (nxt["b0"], nxt["nb"]) if t >= S else (b0, nb)))
                for q in range(NQ):
                    if B_LD[q] == p:  # the last block: the next item's first one
                        b_ld[q] = load_b(nxt["cx"], 0, q) if last else load_b(cx, kb + 1, q)
                if s == S - 1:
                    cs = [_load(cx["ws"], g4 * 16, (16 * NS * wv + 16 * n) * 4, 4) for n in range(NS)]
                if first and EPI_NEXT:
                    epilogue(acc, cs_o, out_o, [2 * p, 2 * p + 1])
                rocdl.s_waitcnt(lgkmcnt=0)
                _stage_end()
                # compute part, at priority 0 as well (the symbol's _cp0)
                _prio(0)
                if p == 0 and kb > 0:
                    g_tail(acc, gst, kb - 1, nb)
                g_stage(acc, gst, kb, p, nb, held, aops, scs)
                _prio(0)
                _stage_end()
            _when(grp == 0, _stage_end)  # realign the groups
            assert not b_ld and len(a_q) == NA and len(sc_q) == GA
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

        KEYS = [(j, n) for j in range(2 * P) for n in range(NS)]

        def pack_old(acc, cs, ctx3):
            # carried into the next item: accumulators, channel factors (raw words), the out rows' (nt, b0, nb)
            if cs is None:
                cs = [[fx.Uint32(0)] * 4] * NS
            return [_raw(acc.get(k, zero)) for k in KEYS] + _u32s([c for cw in cs for c in cw]) + [
                _raw(fx.Int32(v)) for v in ctx3]

        def unpack_old(vals):
            acc = {k: Vec(v) for k, v in zip(KEYS, vals[: len(KEYS)])}
            cw = [fx.Uint32(v) for v in vals[len(KEYS) : len(KEYS) + 4 * NS]]
            nt_o, b0_o, nb_o = [_uniform(fx.Int32(v)) for v in vals[len(KEYS) + 4 * NS :]]
            out = context(nt_o, b0_o, nb_o, fx.Int32(0))["out"]
            return acc, f32s([cw[4 * n : 4 * n + 4] for n in range(NS)]), out

        def run():
            item0 = item_of(fx.Int32(0))
            nt0, b00, nb0 = split(item0, tile_word(item0))
            e0 = _uniform(fx.Int32(_load(se_rsrc, fx.Int32(0), b00 * 4, 1)[0]))
            cx0 = context(nt0, b00, nb0, e0)
            for q in range(NQ):
                write_b(0, q, load_b(cx0, 0, q))
            init = [_raw(fx.Int32(v)) for v in (nt0, b00, nb0, e0)]
            flags_wait(b00, nb0, flag_vals(b00, nb0))
            for t in range(NA):
                tkb, tp = divmod(t, P)
                init += _u32s(load_a(tkb, tp, (b00, nb0)))
            init += [_raw(v) for t in range(GA) for g in g_scales(*divmod(t, P), b00, nb0) for v in g]
            if EPI_NEXT:  # no previous item: nb 0 drops it
                init += pack_old({}, None, (fx.Int32(0), fx.Int32(0), fx.Int32(0)))
            vals = _carry(0, n_k, init, item)
            if EPI_NEXT:  # the last item's epilogue
                acc_l, cs_l, out_l = unpack_old(vals[4 + AW * NA + 2 * GA :])
                epilogue(acc_l, cs_l, out_l)

        _when(n_k > 0, run)

    @flyc.kernel(known_block_size=[512, 1, 1], name=kernel_name(P, CB, CB0, NCB))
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
        p_rscale: fx.Pointer,  # unread (the launcher passes w_scale): keeps the kernel argument layout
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
        P_ = (p_x, p_w, p_d, p_out, p_sorted_experts, p_w_scale, p_tiles, p_ntiles, p_flags, p_epoch, p_err)
        body(tid, lane, wave, L, lds, P_, (rank, rows, limit))

    def grid(a):
        return (CUS, 1, 1)

    return launcher(
        a8w4_down_lm_h, grid, (512, 1, 1), derived={"p_rscale": lambda a: a["p_w_scale"]}, packed_fp32=False
    )
