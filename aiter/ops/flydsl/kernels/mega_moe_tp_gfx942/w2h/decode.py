# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The w2h family's decode tier (kernels.md 1.1, 3.2 B): compile_decode, the whole layer in one launch on w2h (ag_rs:
the entry fused in; ar)."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import scf
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw

from ...communication_ops_utils import (
    _to_ptr_global,
    load_i32_global_system,
    memrealtime,
    store_i32_global_system_monotonic,
)
from ...moe_gemm_2stage.gfx9_fp8 import common as fxh
from ..common import (
    _DROP,
    _EPOCH_BITS,
    _LIMIT_SHIFT,
    ERR_DECODE,
    LDS_BYTES,
    SYS,
    W16_BLOCK_BYTES,
    W16_D_BLOCK_BYTES,
    W_BLOCK_BYTES,
    _address,
    _ballot_any,
    _decode_pair,
    _fast_div_ok,
    _flag_peers,
    _home,
    _keep,
    _load,
    _load_if,
    _mfma,
    _pack64,
    _perm,
    _pick,
    _quantizer,
    _report_timeout,
    _rsrc,
    _s_load,
    _spin,
    _store_if,
    _when,
    delta_bytes_w16,
    delta_dwords_w16,
    expert_bytes,
    launcher,
    load_dword,
    load_dwordx2,
    load_dwordx4,
    weight_bytes,
)
from ..decode import (
    _LUT_BYTES,
    MAX_M,
    SENTINEL,
    _gateup_decode_parts,
    _get_f32,
    _hook,
    _lds_load,
    _lut_at,
    _lut_table_init,
    _put_f32,
    _row_amax_scale,
    _stage_row,
    _tree_sum,
    _wave_fence,
    _wave_index,
)

NAME = "a8w4_w2h_decode_ag_rs"
NAME_AR = "a8w4_w2h_decode_ar"
W_AUX = 2  # the weight loads non-temporal: every weight byte is read once a call
THREADS = 256  # a workgroup: a Gate/Up task (decode._gateup_decode_parts' 4 waves) or a Down slice
ROUTED_WAVES = THREADS // 64 - 1  # the Down's waves of the routed columns; the last one: the shared expert's
DOWN_LOAD_VGPRS = 128  # a routed Down wave's weight registers at most (below the Gate/Up task's: it sizes the kernel)


def _down_hooked(hooks, lut_stride):
    # decode._down_prologue's values from compile_decode's hooks.
    tid = hooks.tid
    lane = tid % 64
    wave = _wave_index(tid)
    mq_base, part_base, lut_base = hooks.lds
    lut_base = fx.add_offset(lut_base, fx.make_int_tuple(wave * lut_stride))
    return tid, lane, wave, hooks.j, hooks.token, mq_base, part_base, lut_base


def fused_parity_words(TOPK, I, H):
    # compile_decode's parity words: one per Gate/Up task (MAX_M tokens x TOPK + 1 rows x I / 16), one per Down
    # workgroup (MAX_M x its H / 32 Down workgroups a token).
    return MAX_M * (TOPK + 1) * (I // 16), MAX_M * (H // 32)


def fused_h_landing_words(TOPK, I, WORLD):
    # compile_decode's mid landing: [2 (parity), WORLD (source rank), MAX_M * TOPK rows, I] f32, then (the "dp"
    # entry, AG) the tokens' routing [2 (parity), MAX_M, 2 TOPK] (ids + 1, weights); SENTINEL where empty.
    return 2 * WORLD * MAX_M * TOPK * I + 2 * MAX_M * 2 * TOPK


def fused_h_exit_words(H, WORLD):
    # compile_decode's exit slots: [2 (parity), WORLD (source rank), MAX_M, H / WORLD / 16, WORLD (slice), 16]
    # f32, SENTINEL where empty.
    return 2 * WORLD * MAX_M * H


# compile_decode ag_rs's entry flags in every rank's flag buffer: word p * (MAX_M / WORLD) + i = row i of rank p's
# m rows landed (the value: its call counter of that row).
FUSED_FLAG_BYTES = MAX_M * 4


def fused_entry_words(TOPK, I, WORLD):
    # compile_decode ag_rs's call counters (0 at first): per Gate/Up task of a source row (rank p, row i < MAX_M /
    # WORLD; TOPK + 1 rows x I / 16 channel blocks), then per pusher x (into rank rank + x) and row i.
    return MAX_M * (TOPK + 1) * (I // 16), MAX_M


def _fused_pair(token, m, WORLD):
    # (source rank, row) of a token of an ag_rs batch of m rows a rank, as one index.
    src = token // m
    return src * (MAX_M // WORLD) + token - src * m


def _spin_from(init, poll, limit, sleep=1):
    # Spin from already loaded words until none is SENTINEL (wave ballot) or `limit` passes; poll() reloads them.
    # Returns (words, still pending).
    loc = ir.Location.unknown()
    i32 = fx.Int32.ir_type
    n = len(init)
    start = memrealtime()
    loop = scf.WhileOp([i32] * n, [fx.Int32(v).ir_value() for v in init], loc=loc)
    loop.regions[0].blocks.append(*([i32] * n), arg_locs=[loc] * n)
    loop.regions[1].blocks.append(*([i32] * n), arg_locs=[loc] * n)
    before, after = loop.regions[0].blocks[0], loop.regions[1].blocks[0]

    def pending(vals):
        p = None
        for v in vals:
            q = v == fx.Int32(SENTINEL)
            p = q if p is None else p | q
        return _ballot_any(p)

    with ir.InsertionPoint(before):
        vals = [fx.Int32(a) for a in before.arguments]
        elapsed = (memrealtime() - start) >> _LIMIT_SHIFT
        go = pending(vals) & (elapsed < fx.Int64(limit))
        scf.ConditionOp(_raw(go), [v.ir_value() for v in vals], loc=loc)
    with ir.InsertionPoint(after):
        rocdl.s_sleep(sleep)
        scf.YieldOp([fx.Int32(v).ir_value() for v in poll()], loc=loc)
    out = [fx.Int32(r) for r in loop.results]
    return out, pending(out)


def _flip(p_par, at, par):
    fx.recast_iter(fx.Int32, fxh._as_ptr(p_par))[at] = par ^ fx.Int32(1)


class _GateUpLand:
    # _GateUpPush's base (_gateup_decode_parts' hooks): the mid's values go to the landing [par, row, I]
    # (data is the flag; a computed SENTINEL goes as 0x7FFFFFFF, also NaN) and the other parity's same words back to
    # SENTINEL (read by the previous call: done, kernels run in order); par = the task's gpar word (by token, slot,
    # channel block), flipped by end(). entry = (p_ecnt, p_pcnt, m, rank, WORLD) (compile_decode ag_rs): the flag
    # value a task waits for is its call counter of its token's source row (rank p, row i) + 1; pushers flag rows i < m
    # with their own counters of row i + 1 (no counter is shared within a call: later workgroups would read it bumped).
    def __init__(self, tid, j, y, lds, land, p_gpar, NJ, SLOTS, LROWS, I, entry=None):
        self.tid, self.j, self.y, self.lds = tid, j, y, lds
        self._land, self._gpar, self._nj, self._slots, self._lrows, self._i = land, p_gpar, NJ, SLOTS, LROWS, I
        self._entry = entry
        self.flag_bytes = FUSED_FLAG_BYTES

    def begin(self, token, s, j):
        self._blk = (token * self._slots + s) * self._nj + j
        self._par = fx.Int32(_s_load(self._gpar, self._blk))
        if self._entry is None:
            _keep([self._par])
            return
        p_ecnt, _, m, _, WORLD = self._entry
        pair = _fused_pair(token, m, WORLD)
        self._cblk = (pair * self._slots + s) * self._nj + j
        self._cnt = fx.Int32(_s_load(p_ecnt, self._cblk))
        _keep([self._par, self._cnt])
        self.want = (self._cnt + 1) & _EPOCH_BITS
        self.flag_at = pair * 4

    def push_flags(self, flags, tid, x):
        # Pusher x (into rank (rank + x)'s inbox): lane i < m flags row i of this rank with its counter (x, i) + 1.
        _, p_pcnt, m, rank, WORLD = self._entry
        rows = MAX_M // WORLD
        live = tid < m
        cnt = _rsrc(_address(p_pcnt), WORLD * rows * 4)
        seen = fx.Int32(_load_if(cnt, live, (x * rows + tid) * 4, 1)[0]) + 1
        _flag_peers(
            [flags], lambda: [seen & _EPOCH_BITS], lambda p: live.select((rank * rows + tid) * 4, fx.Int32(_DROP))
        )
        _store_if(cnt, [seen], live, (x * rows + tid) * 4)

    def put_route(self, meta, lane, token, lead):
        # The token's lead task (slot 0, x 0): its routing from the inbox record (lanes 1 .. 2 TOPK: ids, then weights)
        # to the routing words after the landing [par, token] as ids + 1 and weight bits (data is the flag), the other
        # parity's back to SENTINEL.
        W = 2 * (self._slots - 1)
        base = self._land + fx.Int64(2 * self._lrows * self._i) * 4

        def word(par):
            return base + fx.Int64((par * MAX_M + token) * W + lane - 1) * 4

        def store():
            bits = (lane <= W // 2).select(meta + 1, meta)
            bits = (bits == fx.Int32(SENTINEL)).select(fx.Int32(0x7FFFFFFF), bits)
            store_i32_global_system_monotonic(word(self._par), bits)
            store_i32_global_system_monotonic(word(self._par ^ fx.Int32(1)), fx.Int32(SENTINEL))

        _when(lead & (lane >= 1) & (lane <= W), store)

    def _word(self, par, row, ch):
        return self._land + fx.Int64((par * self._lrows + row) * self._i + ch) * 4

    def put(self, row, ch, value):
        bits = value.bitcast(fx.Int32)
        bits = (bits == fx.Int32(SENTINEL)).select(fx.Int32(0x7FFFFFFF), bits)
        store_i32_global_system_monotonic(self._word(self._par, row, ch), bits)
        other = self._par ^ fx.Int32(1)
        store_i32_global_system_monotonic(self._word(other, row, ch), fx.Int32(SENTINEL))

    def end(self):
        _when(self.tid == 0, lambda: _flip(self._gpar, self._blk, self._par))
        if self._entry is not None:
            ecnt = fx.recast_iter(fx.Int32, fxh._as_ptr(self._entry[0]))

            def bump():
                ecnt[self._cblk] = self._cnt + 1

            _when(self.tid == 0, bump)


class _GateUpPush(_GateUpLand):
    # compile_decode's Gate/Up hooks: this rank's landing words of the other parity, every source's, back to
    # SENTINEL (read by the previous call reaching the token: done), then the value (as _GateUpLand's) to every rank's
    # landing [par, rank, row, I] (land: this rank's landing; tab: int64 [WORLD] every rank's, as int32); entry: as
    # _GateUpLand's (its routing words after this rank's landing).
    def __init__(self, tid, j, y, lds, land, tab, p_gpar, NJ, SLOTS, LROWS, I, WORLD, rank, entry=None):
        super().__init__(tid, j, y, lds, land, p_gpar, NJ, SLOTS, WORLD * LROWS, I, entry)
        self._tab, self._world, self._rank, self._rows = tab, WORLD, rank, LROWS

    def begin(self, token, s, j):
        super().begin(token, s, j)
        words = []
        for q in range(0, 2 * self._world, 4):
            row = _s_load(self._tab, q, count=4)
            words += [fx.Int32(row[i]) for i in range(4)]
        _keep(words)
        self._bases = [_pack64(fx.Uint32(words[2 * d]), fx.Uint32(words[2 * d + 1])) for d in range(self._world)]

    def put(self, row, ch, value):
        bits = value.bitcast(fx.Int32)
        bits = (bits == fx.Int32(SENTINEL)).select(fx.Int32(0x7FFFFFFF), bits)
        other = self._par ^ fx.Int32(1)
        for q in range(self._world):
            store_i32_global_system_monotonic(self._word(other, q * self._rows + row, ch), fx.Int32(SENTINEL))
        at = fx.Int64(((self._par * self._world + self._rank) * self._rows + row) * self._i + ch) * 4
        for d in range(self._world):
            store_i32_global_system_monotonic(self._bases[d] + at, bits)


class _DownLand:
    # compile_decode's Down hooks (_down_partials): mid row r polled at rows + r K f32 (system scope, one word a lane
    # until none is SENTINEL, then the row), bounded by limit (ERR_DECODE); z: its slice of K. route (AG: the token's
    # routing words at that address, 2 TOPK: ids + 1, weights) makes route() poll them (data is the flag) instead of
    # reading topk_ids / topk_weight.
    def __init__(self, tid, j, token, lds, rows, K, limit, p_err, z=None, route=None):
        self.tid, self.j, self.token, self.lds, self.z = tid, j, token, lds, z
        self._rows, self._k, self._limit, self._err = rows, K, limit, p_err
        self._route_at = route
        if route is not None:
            self.route = self._route

    def _route(self, col, lane, wave):
        at, TOPK = self._route_at
        rsrc = _rsrc(at, 2 * TOPK * 4)

        def poll():
            return [fx.Int32(_load_if(rsrc, lane < 2 * TOPK, lane * 4, 1, aux=SYS)[0])]

        words, late = _spin_from(poll(), poll, self._limit)
        _report_timeout(late & (lane == 0), self._err, ERR_DECODE)

        def word(i):
            return fx.Int32(rocdl.readlane(fx.Int32.ir_type, words[0].ir_value(), fx.Int32(i).ir_value()))

        return word(col) - 1, word(TOPK + col).bitcast(fx.Float32), word(0) - 1

    def mids(self, row, lane):
        K = self._k
        rsrc = _rsrc(self._rows + fx.Int64(row) * (K * 4), K * 4)

        def poll():
            return [fx.Int32(_load(rsrc, lane * 4, u * 256, 1, aux=SYS)[0]) for u in range(K // 64)]

        def poll0():
            return [fx.Int32(_load(rsrc, lane * 4, 0, 1, aux=SYS)[0])]

        _spin_from(poll0(), poll0, self._limit, sleep=4)
        words, late = _spin_from(poll(), poll, self._limit)
        _report_timeout(late & (lane == 0), self._err, ERR_DECODE)
        return [fx.Uint32(w).bitcast(fx.Float32) for w in words]


def _fused_regions(sizes, at=0):
    offs = []
    for n in sizes:
        offs.append(at)
        at += -(-n // 16) * 16
    return offs, at


def shared_kp(I):
    """K of the shared expert's w2 rows as weights.py lays them out (shuffle_weight's pad_k_to 128)."""
    return -(-I // 128) * 128


def _down_blocks(HN, I, cols):
    # 16-row blocks of w2h (columns) a Down workgroup: 4 where they divide this rank's HN columns and a routed wave's
    # weight registers (its columns' NF 16-byte loads, the tail's 8-byte one, delta dwords and factor of each block, all
    # in flight at once) stay within DOWN_LOAD_VGPRS, else 2.
    NF, T = I // 128, I % 128
    ndw = NF // 4 if NF % 4 == 0 else (NF + 3) // 4 + 1
    per_block = 4 * NF + ndw + 1 + (3 if T else 0)
    return 4 if HN % 64 == 0 and -(-(cols - 1) // ROUTED_WAVES) * 4 * per_block <= DOWN_LOAD_VGPRS else 2


def _lds_bytes(H, I, cols, JB):
    # (the Gate/Up's LDS regions, the Down's): x FP8, partials, row max, LUT / mid rows FP8 (a routed wave slot each,
    # then the shared expert's), partials, a LUT a wave
    stages = ROUTED_WAVES * -(-(cols - 1) // ROUTED_WAVES) + 1
    return [H, 128 * 4, 4 * 4, _LUT_BYTES], [stages * I, cols * 16 * JB * 4, THREADS // 64 * _LUT_BYTES]


def premises(W, H, I, cols):
    """(ok, premise) pairs of compile_decode on a layer of this shape (cols: routing columns, topk + 1), past the w2h
    family's and the ag_rs entry's (w2h/spec.premises, plan._premises)."""
    lds = max(_fused_regions(r)[1] for r in _lds_bytes(H, I, cols, _down_blocks(H // W, I, cols)))
    return (
        (I // 16 >= W, "w2h decode: I / 16 >= world (a pusher a peer)"),
        (lds <= LDS_BYTES, f"w2h decode: its LDS within common.LDS_BYTES ({LDS_BYTES})"),
    )


class _SliceLand(_DownLand):
    # _DownLand whose polls take several routing columns at once: mid_loads(rows, lane) issues the loads of mid rows
    # `rows` of slice z (a word a lane per 64 K, system scope), mids_of(rows, lane, words) spins from them until none is
    # SENTINEL (bounded by limit, ERR_DECODE) -> each row's f32 values, routes(cols, lane) polls the token's routing
    # words once -> (expert, weight, first id) of each column.

    def mid_loads(self, rows, lane):
        K = self._k
        rsrcs = [_rsrc(self._rows + fx.Int64(r) * (K * 4), K * 4) for r in rows]
        return [fx.Int32(_load(rsrc, lane * 4, u * 256, 1, aux=SYS)[0]) for rsrc in rsrcs for u in range(K // 64)]

    def mids_of(self, rows, lane, words):
        words, late = _spin_from(words, lambda: self.mid_loads(rows, lane), self._limit)
        _report_timeout(late & (lane == 0), self._err, ERR_DECODE)
        n, vals = self._k // 64, [fx.Uint32(w).bitcast(fx.Float32) for w in words]
        return [vals[i * n : (i + 1) * n] for i in range(len(rows))]

    def routes(self, cols, lane):
        at, COLS = self._route_at
        rsrc = _rsrc(at, 2 * COLS * 4)

        def poll():
            return [fx.Int32(_load_if(rsrc, lane < 2 * COLS, lane * 4, 1, aux=SYS)[0])]

        words, late = _spin_from(poll(), poll, self._limit)
        _report_timeout(late & (lane == 0), self._err, ERR_DECODE)

        def word(i):
            return fx.Int32(rocdl.readlane(fx.Int32.ir_type, words[0].ir_value(), fx.Int32(i).ir_value()))

        return [(word(c) - 1, word(COLS + c).bitcast(fx.Float32), word(0) - 1) for c in cols]


class _SliceAr(_SliceLand):
    # _SliceLand of the ar mode: routes(cols, lane) reads the caller's topk_ids / topk_weight (COLS a token); mids_of
    # polls the rows' first words, then loads the rows (as _DownLand.mids: less traffic beside the Gate/Up
    # tasks' weight loads), after the weight loads (mid_loads issues none), a row at a time (rows_apart).
    rows_apart = True

    def __init__(self, tid, j, token, lds, rows, K, limit, p_err, z, p_ids, p_tw, COLS):
        super().__init__(tid, j, token, lds, rows, K, limit, p_err, z=z)
        self._ids, self._tw, self._cols = p_ids, p_tw, COLS

    def mid_loads(self, rows, lane):
        return None

    def mids_of(self, rows, lane, words):
        rsrcs = [_rsrc(self._rows + fx.Int64(r) * (self._k * 4), self._k * 4) for r in rows]

        def firsts():
            return [fx.Int32(_load(rsrc, lane * 4, 0, 1, aux=SYS)[0]) for rsrc in rsrcs]

        def loads():
            return _SliceLand.mid_loads(self, rows, lane)

        _spin_from(firsts(), firsts, self._limit, sleep=4)
        words, late = _spin_from(loads(), loads, self._limit)
        _report_timeout(late & (lane == 0), self._err, ERR_DECODE)
        n, vals = self._k // 64, [fx.Uint32(w).bitcast(fx.Float32) for w in words]
        return [vals[i * n : (i + 1) * n] for i in range(len(rows))]

    def routes(self, cols, lane):
        ids = fx.recast_iter(fx.Int32, fxh._as_ptr(self._ids))
        tws = fx.recast_iter(fx.Float32, fxh._as_ptr(self._tw))
        row = self.token * self._cols
        return [(ids[row + c], tws[row + c], ids[row]) for c in cols]


@flyc.jit
def _down_partials(W, HN, I, KP, COLS, E, JB, p_w2h, p_w2h_delta, p_w2h_scale, p_shared, p_shared_scale, hooks,
                   PRE=False):
    # Slice hooks.z of K (rank z's I) of token hooks.token's Down, the JB 16-row blocks of w2h (columns) JB hooks.j ..
    # of this rank's HN: routed column c on wave c % ROUTED_WAVES (the weight loads of all its columns first), the
    # shared expert's on the last wave; each column's mid row quantized per row into LDS, its 16 JB partials at
    # part[16 JB c ..]. PRE: the routed waves decode their weights before the mid rows arrive and quantize all their
    # rows before the MFMA chains; else hooks.rows_apart: each row polled right before its work (same outputs).
    KB, KBP, NF, T = I // 64, KP // 64, I // 128, I % 128
    R = COLS - 1  # routed columns
    NU = -(-R // ROUTED_WAVES)  # routed columns a wave
    S_BLOCK = 2 * W_BLOCK_BYTES
    _, lane, wave, j, token, mq_base, part_base, lut_base = _down_hooked(hooks, _LUT_BYTES)
    _lut_table_init(lut_base, lane)
    row = token * COLS
    if wave == ROUTED_WAVES:
        # The shared expert's weights read whatever the routing says (a token without it adds 0 below).
        w_rsrc = _rsrc(_address(p_shared), fx.Int64(HN * KP))
        s_rsrc = _rsrc(_address(p_shared_scale), fx.Int64(HN * 4))
        stage = ROUTED_WAVES * NU * I
        raws = [[] for _ in range_constexpr(JB)]
        for i in range_constexpr(KB):
            for b in range_constexpr(JB):
                raws[b].append(_load(w_rsrc, lane * 16, ((JB * j + b) * KBP + i) * S_BLOCK, 4, W_AUX))
        factors = [
            _load(s_rsrc, (lane % 16) * 4, (JB * j + b) * 64, 1)[0].bitcast(fx.Float32) for b in range_constexpr(JB)
        ]
        early = _hook(hooks, "mid_loads", [row + R], lane)
        ((expert, weight, first),) = _hook(hooks, "routes", [R], lane)
        live = (expert == E) & (first >= 0)
        rocdl.sched_barrier(0)
        mids = _hook(hooks, "mids_of", [row + R], lane, early)[0]
        amax, row_scale = _row_amax_scale(mids)
        if _fast_div_ok(amax):
            _stage_row(mq_base, stage, lane, mids, _quantizer(row_scale, 2))
        else:
            _stage_row(mq_base, stage, lane, mids, _quantizer(row_scale))
        _wave_fence()
        x_off = (lane // 16) * 16
        accs = [fx.full(4, 0.0, fx.Float32) for _ in range_constexpr(JB)]
        for i in range_constexpr(KB):
            xop = _lds_load(mq_base, stage + i * 64 + x_off, fx.Int64, 2, 16)
            for b in range_constexpr(JB):
                w = Vec.from_elements(raws[b][i], fx.Uint32).bitcast(fx.Int64)
                for c in range_constexpr(2):
                    accs[b] = _mfma(xop[c], w[c], accs[b])
        totals = [
            live.select(Vec(accs[b])[0] * factors[b] * row_scale * weight, fx.Float32(0.0)) for b in range_constexpr(JB)
        ]
        if lane < 16:
            for b in range_constexpr(JB):
                _put_f32(part_base, (R * JB + b) * 16 + lane, totals[b])
    else:
        # w2h: this rank's HN rows over every rank's I in the 16-byte layout, K in weights.w2h_k_order (every slice's
        # full 128-K blocks, then -- T 64 -- the slices' 64-K tails, two a block).
        KT = W * I
        NKC, KDW = KT // 128, delta_dwords_w16(KT)
        z = hooks.z
        g = lane // 16
        # Slice z's full block k is 128-K block NF z + k: its delta byte is byte (NF z + k) % 4 of dword (NF z + k) // 4
        # of the row block; NF % 4 != 0: the dwords from the slice's first, realigned to it before the MFMAs.
        NDW = NF // 4 if NF % 4 == 0 else (NF + 3) // 4 + 1
        if const_expr(NF % 4 == 0):
            dw0 = NF // 4 * z
        else:
            dw0 = (NF * z) // 4
            sel = fx.Uint32(0x03020100) + fx.Uint32((NF * z) % 4) * fx.Uint32(0x01010101)
        if const_expr(T):
            # Slice z's tail is half z % 2 of 128-K block kt: lane group g takes K 16g .. 16g + 15 of it, 8 bytes of
            # lane t_lane (its 32-K group's).
            kt = W * NF + z // 2
            t_lane = (2 * (z % 2) + g // 2) * 16 + lane % 16
        cols = []
        for u in range_constexpr(NU):
            col = wave + ROUTED_WAVES * u
            if const_expr(ROUTED_WAVES * (u + 1) > R):
                col = (col < R).select(col, fx.Int32(R - 1))  # past the routed columns: the last one's, not stored
            cols.append(col)
        mid_rows = [row + col for col in cols]
        # The mid rows' first loads go out with the routing's poll, the weight loads right after it.
        early = _hook(hooks, "mid_loads", mid_rows, lane)
        routes = _hook(hooks, "routes", cols, lane)
        units = []
        for u in range_constexpr(NU):
            col, (expert, weight, _) = cols[u], routes[u]
            w_buf = expert_bytes(p_w2h, expert, weight_bytes(HN, KT), masked=True)
            d_buf = expert_bytes(p_w2h_delta, expert, delta_bytes_w16(HN, KT), masked=True)
            raws, dws, tails, dtail = [[] for _ in range_constexpr(JB)], [[] for _ in range_constexpr(JB)], [], []
            for b in range_constexpr(JB):
                rb = JB * j + b
                for q in range_constexpr(NDW):
                    d_off = (rb * KDW + dw0 + q) * W16_D_BLOCK_BYTES
                    dws[b].append(load_dword(d_buf, fx.Int32(lane * 4), fx.Int32(d_off), W_AUX)[0])
                for k in range_constexpr(NF):
                    w_off = (rb * NKC + NF * z + k) * W16_BLOCK_BYTES
                    raws[b].append(load_dwordx4(w_buf, fx.Int32(lane * 16), fx.Int32(w_off), W_AUX))
                if const_expr(T):
                    d_off = (rb * KDW + kt // 4) * W16_D_BLOCK_BYTES
                    dtail.append(load_dword(d_buf, fx.Int32(t_lane * 4), fx.Int32(d_off), W_AUX)[0])
                    t_voff = fx.Int32(t_lane * 16 + (g % 2) * 8)
                    tails.append(load_dwordx2(w_buf, t_voff, fx.Int32((rb * NKC + kt) * W16_BLOCK_BYTES), W_AUX))
            s_buf = expert_bytes(p_w2h_scale, expert, HN * 4, masked=True)
            factors = [
                load_dword(s_buf, fx.Int32((lane % 16) * 4), fx.Int32((JB * j + b) * 64))[0]
                for b in range_constexpr(JB)
            ]
            units.append((col, expert, weight, raws, dws, tails, dtail, factors))
        rocdl.sched_barrier(0)

        def aligned(dws):
            if const_expr(NF % 4 != 0):
                dws = [
                    [_perm(dws[b][q + 1], dws[b][q], sel) for q in range_constexpr(NDW - 1)]
                    for b in range_constexpr(JB)
                ]
            return dws

        def decoded(raws, dws, tails, dtail, b, k):
            # Block b's MFMA operands of the slice's 128-K block k (k == NF: its tail's half).
            if const_expr(k < NF):
                lut = _lut_at(lut_base, dws[b][k // 4], fx.Uint32(8 * (k % 4)))
                raw = raws[b][k]
                ops = _decode_pair([raw[0], raw[1]], lut) + _decode_pair([raw[2], raw[3]], lut)
            else:
                lut = _lut_at(lut_base, dtail[b], fx.Uint32(8) * fx.Uint32(kt % 4))
                ops = _decode_pair([tails[b][0], tails[b][1]], lut)
            return ops

        if const_expr(PRE):
            # The LUT reads follow the other lanes' LUT stores (a fence); the asm keeps the decode ahead of mids_of.
            _wave_fence()
            pre = [[[decoded(un[3], aligned(un[4]), un[5], un[6], b, k) for k in range_constexpr(NF + (T > 0))]
                    for b in range_constexpr(JB)] for un in units]
            _keep([op for pu in pre for pb in pu for ops in pb for op in ops], "v")
            rocdl.sched_barrier(0)
        apart = getattr(hooks, "rows_apart", False) and not PRE
        if const_expr(not apart):
            mids_all = _hook(hooks, "mids_of", mid_rows, lane, early)
        scales = []
        for u in range_constexpr(NU if PRE else 0):
            mids = mids_all[u]
            amax, row_scale = _row_amax_scale(mids)
            if _fast_div_ok(amax):
                _stage_row(mq_base, (wave + ROUTED_WAVES * u) * I, lane, mids, _quantizer(row_scale, 2))
            else:
                _stage_row(mq_base, (wave + ROUTED_WAVES * u) * I, lane, mids, _quantizer(row_scale))
            scales.append(row_scale)
        if const_expr(PRE):
            _wave_fence()
        for u in range_constexpr(NU):
            col, expert, weight, raws, dws, tails, dtail, factors = units[u]
            base = (wave + ROUTED_WAVES * u) * I
            if const_expr(PRE):
                row_scale = scales[u]
            else:
                mids = _hook(hooks, "mids_of", [mid_rows[u]], lane, None)[0] if apart else mids_all[u]
                amax, row_scale = _row_amax_scale(mids)
                if _fast_div_ok(amax):
                    _stage_row(mq_base, base, lane, mids, _quantizer(row_scale, 2))
                else:
                    _stage_row(mq_base, base, lane, mids, _quantizer(row_scale))
                _wave_fence()
                dws = aligned(dws)
            x16 = base + g * 32
            accs = [fx.full(4, 0.0, fx.Float32) for _ in range_constexpr(JB)]
            for k in range_constexpr(NF + (T > 0)):
                if const_expr(k < NF):
                    halves = [_lds_load(mq_base, x16 + k * 128 + 16 * h, fx.Int64, 2, 16) for h in range_constexpr(2)]
                    xop = [halves[c // 2][c % 2] for c in range_constexpr(4)]
                else:
                    xt = _lds_load(mq_base, base + NF * 128 + g * 16, fx.Int64, 2, 16)
                    xop = [xt[0], xt[1]]
                for b in range_constexpr(JB):
                    ops = pre[u][b][k] if PRE else decoded(raws, dws, tails, dtail, b, k)
                    for c in range_constexpr(len(xop)):
                        accs[b] = _mfma(xop[c], ops[c], accs[b])
            # A masked route adds nothing, whatever its routing weight (it read no weights above).
            totals = [
                (expert >= 0).select(
                    Vec(accs[b])[0] * fx.Uint32(factors[b]).bitcast(fx.Float32) * row_scale * weight, fx.Float32(0.0)
                )
                for b in range_constexpr(JB)
            ]
            store = lane < 16
            if const_expr(ROUTED_WAVES * (u + 1) > R):
                store = store & (wave + ROUTED_WAVES * u < R)
            if store:
                for b in range_constexpr(JB):
                    _put_f32(part_base, (col * JB + b) * 16 + lane, totals[b])


def _exit(partial, lane, jj, token, z, par, p_out, p_xtab, p_err, rank, limit, M, m, HN, W, ar=False):
    # Down workgroup (token, jj // 2, slice z): lane group home % 4 stores y = partial() (columns jj 16 + c of this
    # rank's HN, slice z) into the token's home rank's slot [par, rank, token, jj, z, c] (none where both are this
    # rank); on the home rank only, lane group g takes slices g + 4 k (k < W / 4) of rank z's column from its own slots
    # [par, z, token, jj, g + 4 k, c] (this workgroup's y where the slice and z are this rank), resets them, sums the W
    # slices in order (the TP exchange's rank order) and (g 0) stores BF16 out[token - rank m, z HN + jj 16 + c].
    # ar (the slots and order of the H-split decode kernel's exit it replaced): lane group g sends y to ranks g + 4 k,
    # every rank takes (out[token]).
    NB, R = HN // 16, W // 4
    words = [_s_load(p_err, 0)]
    for q in range(0, 2 * W, 4):
        row = _s_load(p_xtab, q, count=4)
        words += [fx.Int32(row[i]) for i in range(4)]
    y = partial()
    _keep(words)
    err = words[0]
    bases = [_pack64(fx.Uint32(words[1 + 2 * d]), fx.Uint32(words[2 + 2 * d])) for d in range(W)]
    g, c = lane // 16, lane % 16
    if not ar:
        home = _home(token, M, W)

    def slot(src, q):
        return fx.Int64(((((par * W + src) * MAX_M + token) * NB + jj) * W + q) * 16 + c) * 4

    bits = y.bitcast(fx.Int32)
    # A computed sentinel is sent as 0x7FFFFFFF (also NaN): the data is its own flag.
    bits = (bits == fx.Int32(SENTINEL)).select(fx.Int32(0x7FFFFFFF), bits)
    if ar:
        for q in (g + 4 * k for k in range(R)):
            send = (q != rank) | (z != rank)
            _when(send, lambda q=q: store_i32_global_system_monotonic(_pick(bases, q) + slot(rank, z), bits))
    else:
        send = (g == (home & 3)) & ((home != rank) | (z != rank))
        _when(send, lambda: store_i32_global_system_monotonic(_pick(bases, home) + slot(rank, z), bits))

    def take():
        mine = _pick(bases, rank)
        qs = [g + 4 * k for k in range(R)]
        owns = [mine + slot(z, q) for q in qs]
        others = [(q != rank) | (z != rank) for q in qs]

        def poll():
            seen = [fx.Int32(load_i32_global_system(o)) for o in owns]
            pending = None
            for other, v in zip(others, seen):
                p = other & (v == fx.Int32(SENTINEL))
                pending = p if pending is None else pending | p
            return _ballot_any(pending), seen

        late, seen = _spin(poll, (fx.Int32(err) != fx.Int32(0)).select(fx.Int32(0), limit), carry=R)
        for own, other in zip(owns, others):
            _when(other, lambda own=own: store_i32_global_system_monotonic(own, fx.Int32(SENTINEL)))
        held = [other.select(v, y.bitcast(fx.Int32)) for other, v in zip(others, seen)]
        total = None
        for q in range(W):
            v = fx.Int32(gpu.shuffle_idx(held[q // 4], fx.Int32(16 * (q % 4)) + c, 64)).bitcast(fx.Float32)
            total = v if total is None else total + v

        def store_out():
            out = fx.make_view(fxh._as_ptr(p_out, fx.BFloat16) + fx.Int64(token if ar else token - rank * m) * (W * HN),
                               fx.make_layout(W * HN, 1))
            out[z * HN + jj * 16 + c] = fxh._f32_to_bf16(total)

        _when(g == 0, store_out)
        _report_timeout(late & (lane == 0), p_err, ERR_DECODE)

    if ar:
        take()
    else:
        _when(home == rank, take)


@functools.cache
def compile_decode(spec, MODE="ag_rs", PRE=False):
    """Launcher (x, topk_ids, topk_weight, w1, w1_delta, w1_scale, shared_w1, shared_w1_scale, w2h, w2h_delta,
    w2h_scale, shared_w2h, shared_w2h_scale, out, M, land, ltab, xtab, err, rank, limit, gpar, dpar, etab, ecnt, pcnt,
    m, stream) of the ag_rs decode tier of a layer of Spec spec: x BF16 [m, H], topk_ids int32 / topk_weight f32
    [m, COLS] (the shared expert E in the last column) this rank's rows, M = W m <= decode.MAX_M -> out BF16 [m, H],
    their outputs. One launch of THREADS-thread workgroups (kernels.md 3.2 B): workgroup t < M TASKS runs Gate/Up task t
    of decode._gateup_decode_parts(AG = W) (TASKS = (COLS + 1) I / 16): the first W tasks push this rank's rows
    into every rank's entry inbox (etab int64 [2, W] as int32: every rank's quant_ag inbox and entry flags,
    FUSED_FLAG_BYTES; ecnt / pcnt int32 [fused_entry_words], 0 at first), each task waits for its token's
    row and puts the f32 mid of this rank's I slice into every rank's landing (int32 [fused_h_landing_words],
    SENTINEL at first; land this rank's, ltab int64 [W] every rank's, as int32), a token's lead task its routing after
    this rank's landing; workgroup M TASKS + (t NJD + j) W + z the Down of token t, columns 16 JB j .. 16 JB (j + 1) - 1
    of this rank's HN (NJD = HN / (16 JB); JB 16-column blocks of w2h a workgroup: 4 -- 64 columns, Pro -- where they
    divide HN and a routed wave's weight registers stay within DOWN_LOAD_VGPRS, else 2 -- 32 columns, DS with its tail
    group: _down_blocks), K slice z (rank z's I): its weight loads first, then each column's mid row of rank z
    (quantized per row, as the TP-layout decode Down does); the 16 JB partials go to the token's home rank t // m (xtab:
    int64 [W] every rank's int32 [fused_h_exit_words] exit slots, SENTINEL at first), which sums the W slices of
    each of its columns in slice order. w1 / w1_delta / w1_scale: the 16-byte layout; shared_w1 FP8 [2I, H]
    (shuffle_weight's layout), shared_w1_scale f32 [2I]; w2h: this rank's HN rows over every rank's I
    (weights.w2h_k_order, 16-byte layout: [E, ...], w2h_scale f32 [E, HN]); shared_w2h FP8 [W, HN, shared_kp(I)] /
    shared_w2h_scale f32 [W, HN]: slice z = rank z's shared w2 rows of this rank's HN. gpar / dpar int32
    [fused_parity_words] (0 at first): a parity word per Gate/Up task and per Down workgroup, flipped by its work
    in every call. Its own workspace state (host.Workspace.add_w2h_decode, one per COLS and I: add_dhsplit's, its entry
    flags and call counters on a heap of their own, the counters' layout by COLS). Outputs bitwise those of the
    TP-layout decode kernels' ag_rs variants it replaced on the same weights where every 32-K group's E8M0 code is
    within common.MAX_DELTA of its w2h row's largest; deadlock-free by launch order: a Gate/Up task waits on the
    pushers (the first tasks) only, a Down on Gate/Up tasks (lower ids) and, on the home rank, on the slices of its (t,
    j) (adjacent ids).
    MODE "ar" (NAME_AR; no etab, ecnt, pcnt, m): x, topk_ids, topk_weight the batch's M rows, the same on every rank ->
    out BF16 [M, H] on every rank: the Gate/Up tasks (no entry) never wait, the Down reads the caller's routing, every
    rank's exit takes the W slices of rank z's columns (in slice order); its own state a (COLS, I)
    (host.Workspace.add_dhsplit DEST ("w2h_ar", COLS, I)). Outputs bitwise those of the H-split decode kernel it
    replaced. PRE (ar): the Down's routed waves decode w2h before the mid rows arrive and quantize all their rows before
    the MFMAs (same outputs, more VGPRs)."""
    assert MODE in ("ag_rs", "ar") and (MODE == "ar" or not PRE), (MODE, PRE)
    AR = MODE == "ar"
    W, H, I, COLS, HN = spec.W, spec.H, spec.I, spec.COLS, spec.HN
    assert all(ok for ok, _ in premises(W, H, I, COLS)), spec
    LROWS = MAX_M * COLS
    _, gu_body, NJ, SLOTS, GU_THREADS = _gateup_decode_parts(
        N=2 * I, K=H, TOPK=COLS, E=spec.E, SWIGLU_LIMIT=spec.LIMIT, ACT=spec.ACT, W_AUX=W_AUX, AG=0 if AR else W
    )
    assert GU_THREADS == THREADS, GU_THREADS
    JB, KP = _down_blocks(HN, I, COLS), shared_kp(I)
    NJD = HN // (16 * JB)  # Down workgroups a token and slice
    TASKS = NJ * SLOTS
    (GU_OFF, GU_BYTES), (DN_OFF, DN_BYTES) = (_fused_regions(r) for r in _lds_bytes(H, I, COLS, JB))
    DOWN = (W, HN, I, KP, COLS, spec.E, JB)
    EP, EI = (fx.Constexpr, fx.Constexpr) if AR else (fx.Pointer, fx.Int32)  # the entry's arguments (ag_rs)

    @fx.struct
    class Storage:
        buf: fx.Array[fx.Uint8, max(GU_BYTES, DN_BYTES), 16]

    @flyc.kernel(name=NAME_AR if AR else NAME)
    def kernel(
        p_x: fx.Pointer,
        p_ids: fx.Pointer,
        p_tw: fx.Pointer,
        p_w1: fx.Pointer,
        p_w1_delta: fx.Pointer,
        p_w1_scale: fx.Pointer,
        p_shared_w1: fx.Pointer,
        p_shared_w1_scale: fx.Pointer,
        p_w2h: fx.Pointer,
        p_w2h_delta: fx.Pointer,
        p_w2h_scale: fx.Pointer,
        p_shared_w2h: fx.Pointer,
        p_shared_w2h_scale: fx.Pointer,
        p_out: fx.Pointer,
        M: fx.Int32,
        p_land: fx.Pointer,
        p_ltab: fx.Pointer,
        p_xtab: fx.Pointer,
        p_err: fx.Pointer,
        rank: fx.Int32,
        limit: fx.Int32,
        p_gpar: fx.Pointer,
        p_dpar: fx.Pointer,
        p_etab: EP = None,
        p_ecnt: EP = None,
        p_pcnt: EP = None,
        m: EI = None,
    ):
        b = fx.Int32(gpu.block_idx.x)
        tid = fx.Int32(gpu.thread_idx.x)
        lds = fx.SharedAllocator().allocate(Storage).peek()
        buf = fx.recast_iter(fx.Uint8, lds.buf.ptr)
        land = _address(p_land)

        def at(off):
            return fx.add_offset(buf, fx.make_int_tuple(off))

        def gateup():
            entry = None if AR else (p_ecnt, p_pcnt, m, rank, W)
            lds_gu = [at(o) for o in GU_OFF]
            hooks = _GateUpPush(tid, b % NJ, b // NJ, lds_gu, land, p_ltab, p_gpar, NJ, SLOTS, LROWS, I, W, rank, entry)
            head = (p_x, p_ids, p_w1, p_w1_delta, p_w1_scale, p_land, p_shared_w1, p_shared_w1_scale, M)
            if const_expr(AR):
                gu_body(*head, hooks=hooks)
            else:
                gu_body(*head, p_tw, p_etab, p_err, m, rank, limit, hooks=hooks)

        def down():
            # The slices of a column block are adjacent workgroups: the waits in their exit are on resident ones.
            d = b - M * TASKS
            z = d % W
            rest = d // W
            par = fx.Int32(_s_load(p_dpar, d))
            rows = land + fx.Int64((par * W + z) * (LROWS * I)) * 4
            if const_expr(not AR):
                route = (land + fx.Int64(2 * W * LROWS * I + (par * MAX_M + rest // NJD) * 2 * COLS) * 4, COLS)
            lds_down = [at(o) for o in DN_OFF]
            if const_expr(AR):
                hooks = _SliceAr(tid, rest % NJD, rest // NJD, lds_down, rows, I, limit, p_err, z, p_ids, p_tw, COLS)
            else:
                hooks = _SliceLand(tid, rest % NJD, rest // NJD, lds_down, rows, I, limit, p_err, z=z, route=route)
            shared = (
                _to_ptr_global(_address(p_shared_w2h) + fx.Int64(z) * (HN * KP), fx.Uint8, 16),
                _to_ptr_global(_address(p_shared_w2h_scale) + fx.Int64(z) * (HN * 4), fx.Uint8, 16),
            )
            _down_partials(*DOWN, p_w2h, p_w2h_delta, p_w2h_scale, *shared, hooks, PRE=PRE)
            gpu.barrier()

            def wave():
                sub = _wave_index(tid)
                lane = tid % 64

                def partial():
                    # the routing columns' sum in decode.down_decode_mixed_sum's order
                    return _tree_sum([_get_f32(lds_down[1], (w * JB + sub) * 16 + lane % 16) for w in range(COLS)])

                tail = (lane, JB * hooks.j + sub, hooks.token, z, par, p_out, p_xtab, p_err, rank, limit, M, m, HN, W)
                _exit(partial, *tail, ar=AR)

            _when(tid < 64 * JB, wave)
            _when(tid == 0, lambda: _flip(p_dpar, d, par))

        _when(b < M * TASKS, gateup, down)

    return launcher(kernel, lambda a: (a["M"] * (TASKS + NJD * W), 1, 1), (THREADS, 1, 1))
