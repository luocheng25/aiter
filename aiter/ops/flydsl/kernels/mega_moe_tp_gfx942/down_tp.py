# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Down_tp: the cross-rank sum streamed out of the prefill / streaming Down and its gather kernel.
Design: kernels.md, 3.5 D (Down_tp) and 2.4."""

import functools
from dataclasses import dataclass
from typing import ClassVar

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import gpu, rocdl

from ..communication_ops_utils import atomic_add_global_at
from .a8w4.gemm2_a8w4 import compile_a8w4_gemm2
from .a8w4.stream_a8w4 import compile_a8w4_down_stream
from .common_tp import (
    _DROP,
    _EPOCH_BITS,
    ERR_REDUCE,
    OWN_HOME,
    OWN_TILE,
    POISON,
    SYS,
    _address,
    _ballot_any,
    _entry,
    _flag_peers,
    _load,
    _loop,
    _loop_carry,
    _report_timeout,
    _route_row,
    _rsrc,
    _store,
    _sum_bf16,
    _sum_bf16_scaled,
    _uniform,
    _wave0_wait,
    _when,
    tp_name,
)

ERR_TIMEOUT = ERR_REDUCE
ROLE_COMPUTE, ROLE_REDUCE, ROLE_OWNER = 0, 1, 2
SYS_NT = SYS | 2  # SYS + non-temporal: the route stores of large batches
NSPLIT_MAX = 16  # fixed: calls with another NSPLIT find the same flag / epoch slots
TILE_TOKENS = (4, 8)  # the workspace sizes its slots and inbox rows for all of them


def _wait(p_err, limit, poll):
    tid = fx.Int32(gpu.thread_id("x"))
    lane = tid & 63
    wave = _uniform(tid >> 6)
    err_rsrc = _rsrc(_address(p_err), 4)
    return _wave0_wait(poll, limit, err_rsrc, p_err, lane, wave, ERR_TIMEOUT)


@dataclass(frozen=True)
class DownTP:
    """Streamed cross-rank sum of the prefill / streaming Down: compute (C), reduce (X) and owner (Y) workgroups in one
    grid. WORLD 2 / 4 ranks, H, TOPK = loc's columns (a folded shared expert's included), TT tokens per tile, NSPLIT
    column blocks (CW: their widths in 512 columns); NX / NY (NXT / NYT in the last block) X / Y workgroups per block,
    GX / GY tiles per flag group, UX units per X step; ROUTE_AUX: the route stores' cache policy; COPY: the atomic
    Down summed the routes into routes [M, H]; OWNER: OWN_TILE or OWN_HOME (no all-gather); XS: X applies the row
    scales (C rounds route rows RTA). Prefill compute schedule: PRO / PG (prologue loads), LAS (stores after the next
    block), WPE (waves_per_eu)."""

    WORLD: int
    H: int
    TOPK: int
    TT: int
    NSPLIT: int
    NX: int
    NY: int
    NXT: int = 256
    NYT: int = 128
    GX: int = 4
    GY: int = 2
    UX: int = 0
    ROUTE_AUX: int = SYS
    COPY: int = 0
    WPE: int = 0
    PRO: int = 0
    LAS: int = 0
    PG: int = 0
    CW: tuple = ()
    OWNER: int = OWN_TILE
    XS: int = 0
    # Eighths of task_pad before a block's X / Y workgroups: AX <= AY keeps Y(q) after X(q) in every grid.
    AX: ClassVar[int] = 2
    AY: ClassVar[int] = 6

    def __post_init__(self):
        assert self.WORLD in (2, 4), self.WORLD
        if self.CW:
            assert (
                len(self.CW) == self.NSPLIT
                and min(self.CW) >= 1
                and 512 * sum(self.CW) == self.H
                and not self.COPY
            ), (self.CW, self.NSPLIT, self.H, self.COPY)
        else:
            assert self.H % (512 * self.NSPLIT) == 0, (self.H, self.NSPLIT)
        assert self.NSPLIT <= NSPLIT_MAX, self.NSPLIT
        assert self.TT in TILE_TOKENS, self.TT
        assert 1 <= self.TOPK <= 64, self.TOPK
        for n in (self.NX, self.NY, self.NXT, self.NYT):
            assert n % 4 == 0, (self.NX, self.NY, self.NXT, self.NYT)
        assert self.NX > 0 and self.NXT > 0 and (self.NY > 0) == (self.NYT > 0), (
            self.NX,
            self.NXT,
            self.NY,
            self.NYT,
        )
        assert 1 <= self.GX <= 8 and 1 <= self.GY <= 8, (self.GX, self.GY)
        for w in set(self._widths()):
            upw = self._upw(w)
            assert upw * self._rows() <= 64, (self.TT, self.TOPK, self.COPY, w)
            assert self.UX >= 0 and upw % (self.UX or upw) == 0, (self.UX, w)
        assert self.GY * self.WORLD <= 64, (self.GY, self.WORLD)
        assert self.OWNER in (OWN_TILE, OWN_HOME), self.OWNER
        assert self.XS in (0, 1), self.XS
        assert not (self.XS and self.COPY), (self.XS, self.COPY)

    @property
    def AG(self):
        return self.OWNER == OWN_TILE

    @property
    def dest(self):
        return "dp" if self.OWNER == OWN_HOME else "ar"

    def down_name(self, tier, block_m):
        return tp_name(f"a8w4_down_{tier}_bm{block_m}_tp", self.dest)

    def gather_name(self):
        base = "a8w4_down_tp_gather" if self.AG else "a8w4_down_tp_wait"
        return tp_name(base, self.dest)

    def _rows(self):
        return 1 if self.COPY else self.TOPK

    def _upw(self, w=None):
        return -(-self.TT * (w or self.H // self.NSPLIT // 512) // 4)

    def _widths(self):
        return self.CW or (self.H // self.NSPLIT // 512,) * self.NSPLIT

    def _col0(self, q):
        if not self.CW:
            return q * (self.H // self.NSPLIT)
        starts = [512 * sum(self.CW[:s]) for s in range(self.NSPLIT)]
        if isinstance(q, int):
            return starts[q]
        col = fx.Int32(0)
        for s in range(1, self.NSPLIT):
            col = (q >= s).select(fx.Int32(starts[s]), col)
        return col

    def _width_of(self, q):
        w = fx.Int32(self.CW[0])
        for s in range(1, self.NSPLIT):
            w = (q == s).select(fx.Int32(self.CW[s]), w)
        return w

    def _by_width(self, q, fn):
        if not self.CW:
            fn(None)
            return
        width = self._width_of(q)
        for w in sorted(set(self.CW)):
            _when(width == w, lambda w=w: fn(w))

    def _counts(self, q):
        S, NX, NY = self.NSPLIT, self.NX, self.NY
        nxt, nyt = self.NXT, self.NYT
        if isinstance(q, int):
            return (nxt, nyt) if q == S - 1 else (NX, NY)
        last = q == S - 1

        def pick(tail, n):
            return n if tail == n else last.select(fx.Int32(tail), fx.Int32(n))

        return pick(nxt, NX), pick(nyt, NY)

    def segments(self, task_pad):
        S, C, X, Y = self.NSPLIT, ROLE_COMPUTE, ROLE_REDUCE, ROLE_OWNER
        n = self._counts
        a = task_pad * self.AX // 32 * 4
        b = task_pad * self.AY // 32 * 4
        segs = [(C, 0, 0, task_pad)]
        for s in range(1, S):
            segs += [
                (C, s, 0, a),
                (X, s - 1, 0, n(s - 1)[0]),
                (C, s, a, b - a),
                (Y, s - 1, 0, n(s - 1)[1]),
                (C, s, b, task_pad - b),
            ]
        return segs + [(X, S - 1, 0, n(S - 1)[0]), (Y, S - 1, 0, n(S - 1)[1])]

    def grid(self, task_pad):
        nx, ny = self._counts(self.NSPLIT - 1)
        return (
            self.NSPLIT * task_pad + (self.NSPLIT - 1) * (self.NX + self.NY) + nx + ny
        )

    def roles(self, wg, task_pad):
        role, idx, blk = fx.Int32(ROLE_COMPUTE), wg, fx.Int32(0)
        start = fx.Int32(0)
        for r, q, lo, count in self.segments(task_pad):
            here = wg >= start
            role = here.select(fx.Int32(r), role)
            idx = here.select(wg - start + lo, idx)
            blk = here.select(fx.Int32(q), blk)
            start = start + count
        return role, idx, blk

    @staticmethod
    def args(**kw):
        return TPArgs(**kw)

    def finish(self, role, idx, blk, a):
        _when(role == ROLE_COMPUTE, lambda: self._signal(a, blk))
        _when(
            role == ROLE_REDUCE,
            lambda: self._by_width(blk, lambda w: self._reduce(a, blk, idx, w)),
        )
        _when(
            role == ROLE_OWNER,
            lambda: self._by_width(blk, lambda w: self._owner(a, blk, idx, w)),
        )

    def _signal(self, a, part):
        tid = fx.Int32(gpu.thread_id("x"))
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        _when(
            tid == 0,
            lambda: atomic_add_global_at(
                _address(a.p_ctr) + fx.Int64(part * 4),
                1,
                syncscope=fx.rocdl.SyncScope.Agent,
            ),
        )

    def _geometry(self, a):
        W, TT = self.WORLD, self.TT
        ROW = 2 * self.H
        home = tpr = None
        if self.OWNER == OWN_TILE:
            tiles = (a.M + (TT - 1)) // TT
            rps = (tiles + (W - 1)) // W * TT
        else:
            home = a.M // W
            tpr = (home + (TT - 1)) // TT
            tiles = tpr * W
            rps = tpr * TT
        slots = a.tpq * NSPLIT_MAX
        return {
            "ROW": ROW,
            "tiles": tiles,
            "rps": rps,
            "slots": slots,
            "tab": _rsrc(_address(a.p_tab), 3 * W * 8),
            "inbox_bytes": rps * (W * ROW),
            "flag_bytes": slots * ((W + 1) * 4),
            "out_bytes": a.M * ROW,
            "home": home,
            "tpr": tpr,
            "out0": 0 if self.AG else a.rank * home,
            "own_out_bytes": a.M * ROW if self.AG else home * ROW,
        }

    def _owner_of(self, tile):
        return tile % self.WORLD

    def _owned(self, rank, g):
        if self.OWNER == OWN_TILE:
            return (g["tiles"] - rank + (self.WORLD - 1)) // self.WORLD
        return g["tpr"]

    def _owned_tile(self, rank, i):
        return rank + self.WORLD * i

    def _span(self, tile, g, M):
        if self.OWNER == OWN_TILE:
            return tile * self.TT, M, tile // self.WORLD
        owner = tile % self.WORLD
        i = tile // self.WORLD
        return owner * g["home"] + i * self.TT, (owner + 1) * g["home"], i

    def _units(self, t0, q, M, w=None):
        CH = w or self.H // self.NSPLIT // 512
        UNITS = self.TT * CH
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        units = []
        for u in range(-(-UNITS // 4)):
            idx = wave + 4 * u
            token = t0 + idx // CH
            col = self._col0(q) + (idx % CH) * 512 + lane * 8
            ok = token < M
            if 4 * u + 3 >= UNITS:
                ok = ok & (idx < UNITS)
            units.append((token, col * 2, ok))
        return units

    def _reduce(self, a, q, j, w=None):
        W, TT, TOPK, G = self.WORLD, self.TT, self._rows(), self.GX
        CH = w or self.H // self.NSPLIT // 512
        UNITS = TT * CH
        UPW = self._upw(w)
        UX = self.UX or UPW
        STEPS = UPW // UX
        g = self._geometry(a)
        ROW, rps, tab, tiles = g["ROW"], g["rps"], g["tab"], g["tiles"]
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        rank, M = a.rank, a.M
        inbox_addr = [_entry(tab, W, 1, p) for p in range(W)]
        flags = [_rsrc(_entry(tab, W, 2, p), g["flag_bytes"]) for p in range(W)]
        ep_rsrc = _rsrc(_address(a.p_epoch), g["slots"] * 4)
        if not self.COPY:
            loc_rsrc = _rsrc(_address(a.p_loc), M * (TOPK * 4))
        if self.XS:
            TR = a.topk
            sc_rsrc = _rsrc(_address(a.p_a_scale), M * (TR * 4))
            # No bound but _DROP's: read at loc's sorted rows only.
            sw_rsrc = _rsrc(_address(a.p_weights), _DROP)
        ctr_rsrc = _rsrc(_address(a.p_ctr), self.NSPLIT * 4)
        src_base = _address(a.p_routes)
        src_rsrc = _rsrc(src_base, g["out_bytes"]) if self.COPY else None
        cnt = self._counts(q)[0]
        n = (tiles - j + (cnt - 1)) // cnt

        def tile_of(i):
            return j + cnt * i

        def pending():
            at = (lane == 0).select(fx.Int32(0), q * 4)
            seen = fx.Int32(
                _load(ctr_rsrc, (lane < 2).select(at, fx.Int32(_DROP)), 0, 1, aux=SYS)[
                    0
                ]
            )
            return _ballot_any((lane < 2) & (seen < a.task_pad))

        _wait(a.p_err, a.limit, pending)
        lu = lane // TOPK
        lk = lane - lu * TOPK

        def unit(i, u):
            idx = wave + 4 * u
            t0, end, _ = self._span(tile_of(i), g, M)
            token = t0 + idx // CH
            ok = (i < n) & (token < end)
            if 4 * u + 3 >= UNITS:
                ok = ok & (idx < UNITS)
            return token, (self._col0(q) + (idx % CH) * 512 + lane * 8) * 2, ok

        def loc_load(i):
            if self.COPY:
                return fx.Int32(0)
            idx = wave + 4 * lu
            t0, end, _ = self._span(tile_of(i), g, M)
            token = t0 + idx // CH
            ok = (lane < UPW * TOPK) & (i < n) & (token < end) & (idx < UNITS)
            offset = ok.select(token * (TOPK * 4) + lk * 4, fx.Int32(_DROP))
            return fx.Int32(_load(loc_rsrc, offset, 0, 1, aux=SYS)[0])

        def scale_load(i, loc):
            idx = wave + 4 * lu
            t0, end, _ = self._span(tile_of(i), g, M)
            token = t0 + idx // CH
            ok = (lane < UPW * TOPK) & (i < n) & (token < end) & (idx < UNITS)
            ok = ok & (lk < TR) & (loc >= 0)
            drop = fx.Int32(_DROP)
            ms = _load(sc_rsrc, ok.select(token * (TR * 4) + lk * 4, drop), 0, 1)[0]
            sw = _load(sw_rsrc, ok.select(loc * 4, drop), 0, 1)[0]
            return [fx.Int32(ms), fx.Int32(sw)]

        def row_scales(loc, ms, sw):
            routed = ms.bitcast(fx.Float32) * sw.bitcast(fx.Float32)
            scale = (lk < TR).select(routed, fx.Float32(1.0))
            return (loc >= 0).select(scale, fx.Float32(0.0)).bitcast(fx.Int32)

        def lane_word(value, at):
            return fx.Int32(
                rocdl.readlane(
                    fx.Int32.ir_type, value.ir_value(), fx.Int32(at).ir_value()
                )
            )

        def step_loads(i, s, slots):
            words = []
            for u in range(s * UX, (s + 1) * UX):
                token, col2, ok = unit(i, u)
                if self.COPY:
                    words += _load(
                        src_rsrc,
                        ok.select(token * ROW + col2, fx.Int32(_DROP)),
                        0,
                        4,
                        aux=SYS,
                    )
                    continue
                for k in range(TOPK):
                    loc = fx.Int32(
                        rocdl.readlane(
                            fx.Int32.ir_type,
                            slots.ir_value(),
                            fx.Int32(u * TOPK + k).ir_value(),
                        )
                    )
                    words += _route_row(src_base, loc, ok, col2, ROW, SYS)
            return words

        def release(i):
            first = i - i % G
            tile = tile_of(first + tid)
            ok = (tid < G) & (first + tid <= i) & (tile < tiles)
            v = q * a.tpq + tile
            epoch = (
                fx.Int32(_load(ep_rsrc, ok.select(v * 4, fx.Int32(_DROP)), 0, 1)[0]) + 1
            )
            rocdl.s_waitcnt(vmcnt=0)
            gpu.barrier()
            owner = self._owner_of(tile)
            _flag_peers(
                flags,
                [epoch],
                lambda p: (ok & (owner == p)).select(
                    (v * W + rank) * 4, fx.Int32(_DROP)
                ),
            )

        def body(i, state):
            if self.XS:
                words, loc_i, loc_next = state[:-4], state[-4], state[-3]
                scales = row_scales(loc_i, state[-2], state[-1])
            else:
                words, loc_i, loc_next = state[:-2], state[-2], state[-1]
            tile = tile_of(i)
            owner = _uniform(self._owner_of(tile))
            t0, _, i_own = self._span(tile, g, M)
            region = (rank + (W - 1) - owner) & (W - 1)
            base = region * rps + i_own * TT - t0
            address = inbox_addr[0]
            for p in range(1, W):
                address = (owner == p).select(inbox_addr[p], address)
            dest = _rsrc(address, g["inbox_bytes"])
            loc_far = None
            sc_next = []
            for s in range(STEPS):
                rows = [
                    [fx.Uint32(w) for w in words[4 * m : 4 * m + 4]]
                    for m in range(UX * TOPK)
                ]
                if self.COPY:
                    partials = rows
                elif self.XS:
                    partials = [
                        _sum_bf16_scaled(
                            rows[v * TOPK : (v + 1) * TOPK],
                            [
                                lane_word(scales, (s * UX + v) * TOPK + k)
                                for k in range(TOPK)
                            ],
                        )
                        for v in range(UX)
                    ]
                else:
                    partials = [
                        _sum_bf16(rows[v * TOPK : (v + 1) * TOPK]) for v in range(UX)
                    ]
                if s + 1 < STEPS:
                    words = step_loads(i, s + 1, loc_i)  # next step of this tile
                else:
                    if self.XS:
                        sc_next = scale_load(i + 1, loc_next)  # the next tile's scales
                    words = step_loads(
                        i + 1, 0, loc_next
                    )  # first step of the next tile
                    loc_far = loc_load(i + 2)
                for v in range(UX):
                    token, col2, ok = unit(i, s * UX + v)
                    _store(
                        dest,
                        partials[v],
                        ok.select((base + token) * ROW + col2, fx.Int32(_DROP)),
                        SYS,
                    )
            _when((i % G == G - 1) | (i == n - 1), lambda: release(i))
            return words + [loc_next, loc_far] + sc_next

        loc0 = loc_load(fx.Int32(0))
        start = step_loads(fx.Int32(0), 0, loc0) + [loc0, loc_load(fx.Int32(1))]
        if self.XS:
            start += scale_load(fx.Int32(0), loc0)
        # Nothing in flight into the loop: its waits count only the previous iteration's memory operations.
        rocdl.s_waitcnt(vmcnt=0)
        _loop_carry(0, n, 1, start, body)

    def _owner(self, a, q, j, w=None):
        W, TT, G = self.WORLD, self.TT, self.GY
        UPW = self._upw(w)
        g = self._geometry(a)
        ROW, rps, tab = g["ROW"], g["rps"], g["tab"]
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        rank, M = a.rank, a.M
        landing = [_rsrc(_entry(tab, W, 0, p), g["out_bytes"]) for p in range(W)]
        flags = [_rsrc(_entry(tab, W, 2, p), g["flag_bytes"]) for p in range(W)]
        own_inbox = _rsrc(_entry(tab, W, 1, rank), g["inbox_bytes"])
        own_flags = _rsrc(_entry(tab, W, 2, rank), g["flag_bytes"])
        out_rsrc = _rsrc(_address(a.p_out), g["own_out_bytes"])
        ep_rsrc = _rsrc(_address(a.p_epoch), g["slots"] * 4)
        ag0 = g["slots"] * W
        owned = self._owned(rank, g)
        cnt = self._counts(q)[1]
        n = (owned - G * j + (G * cnt - 1)) // (G * cnt)

        def loads(i):
            t0, end, _ = self._span(self._owned_tile(rank, i), g, M)
            parts = []
            for token, col2, ok in self._units(t0, q, end, w):
                for s in range(W):
                    row = ((s + (W - 1) - rank) & (W - 1)) * rps + i * TT - t0 + token
                    parts.append(
                        _load(
                            own_inbox,
                            (ok & (i < owned)).select(
                                row * ROW + col2, fx.Int32(_DROP)
                            ),
                            0,
                            4,
                            aux=SYS,
                        )
                    )
            return parts

        def group(m):
            first = G * (j + cnt * m)
            il = first + lane // W
            ok_l = (lane < G * W) & (il < owned)
            v_l = q * a.tpq + self._owned_tile(rank, il)
            want = (
                fx.Int32(_load(ep_rsrc, ok_l.select(v_l * 4, fx.Int32(_DROP)), 0, 1)[0])
                + 1
            )

            def pending():
                at = ok_l.select((v_l * W + (lane & (W - 1))) * 4, fx.Int32(_DROP))
                seen = fx.Int32(_load(own_flags, at, 0, 1, aux=SYS)[0])
                return _ballot_any(ok_l & (seen != want))

            # Only wave 0 knows whether the wait gave up: it poisons the group's AG flags then.
            poison = (_wait(a.p_err, a.limit, pending) != 0).select(
                fx.Int32(POISON), fx.Int32(0)
            )
            parts = loads(first)
            for k in range(G):
                i = first + k
                t0, end, _ = self._span(self._owned_tile(rank, i), g, M)
                units = self._units(t0, q, end, w)
                totals = [_sum_bf16(parts[u * W : (u + 1) * W]) for u in range(UPW)]
                if k + 1 < G:
                    parts = loads(i + 1)
                for total, (token, col2, ok) in zip(totals, units):
                    ok = ok & (i < owned)
                    offset = token * ROW + col2
                    _store(
                        out_rsrc,
                        total,
                        ok.select(offset - g["out0"] * ROW, fx.Int32(_DROP)),
                    )
                    if not self.AG:
                        continue
                    for p in range(W):
                        _store(
                            landing[p],
                            total,
                            (ok & (rank != p)).select(offset, fx.Int32(_DROP)),
                            SYS,
                        )
            ok = (tid < G) & (first + tid < owned)
            v = q * a.tpq + self._owned_tile(rank, first + tid)
            epoch = (
                fx.Int32(_load(ep_rsrc, ok.select(v * 4, fx.Int32(_DROP)), 0, 1)[0]) + 1
            )
            rocdl.s_waitcnt(vmcnt=0)
            gpu.barrier()
            ag = (epoch & _EPOCH_BITS) | poison
            _flag_peers(
                flags,
                [ag],
                lambda p: (ok & (rank != p)).select((ag0 + v) * 4, fx.Int32(_DROP)),
            )
            _store(ep_rsrc, [epoch], ok.select(v * 4, fx.Int32(_DROP)))

        _loop(0, n, 1, group)


@dataclass
class TPArgs:
    p_loc: object
    p_routes: object
    p_out: object
    p_ctr: object
    p_tab: object
    p_epoch: object
    p_err: object
    M: object
    rank: object
    tpq: object
    limit: object
    task_pad: object
    p_a_scale: object = None
    p_weights: object = None
    topk: object = None


@functools.cache
def compile_down_tp(*, N, K, TOPK, BLOCK_TILE_SIZE_M, E, TWO_PASS, XCD_CHUNK, tp):
    """Prefill Down launcher with tp's streamed sum (gemm2_a8w4.compile_a8w4_gemm2; loc has
    tp.TOPK columns): the prefill Down's arguments up to loc, then out, ctr, tab, epoch, err, M, rank, tpq, limit,
    task_num, stream."""
    return compile_a8w4_gemm2(
        N=N,
        K=K,
        TOPK=TOPK,
        BLOCK_TILE_SIZE_M=BLOCK_TILE_SIZE_M,
        E=E,
        NSPLIT=tp.NSPLIT,
        TWO_PASS=TWO_PASS,
        XCD_CHUNK=XCD_CHUNK,
        TP=tp,
    )


@functools.cache
def compile_down_stream_tp(
    *,
    N,
    K,
    TOPK,
    BLOCK_M,
    E,
    SHARE,
    PREFETCH,
    LDS_ACTS,
    W_AUX,
    tp,
    PIPE=False,
    K_REAL=None,
):
    """Streaming Down launcher with tp's streamed sum (compile_a8w4_down_stream, 4 waves of 8 row blocks): the streaming
    Down's arguments up to task_num, then loc (tp.TOPK columns), out, ctr, tab, epoch, err, rank, tpq, limit, stream.
    tp.COPY: the atomic Down adds the routes into out (zeroed or the shared rows)."""
    assert not (tp.CW or tp.XS), tp
    return compile_a8w4_down_stream(
        N=N,
        K=K,
        TOPK=TOPK,
        BLOCK_M=BLOCK_M,
        R=8,
        W=4,
        PREFETCH=PREFETCH,
        SHARE=SHARE,
        E=E,
        ATOMIC=bool(tp.COPY),
        LDS_ACTS=LDS_ACTS,
        W_AUX=W_AUX,
        PIPE=PIPE,
        TP=tp,
        K_REAL=K_REAL,
    )


@functools.cache
def compile_tp_gather(*, WORLD, H, TT, NSPLIT, G=1, OWNER=OWN_TILE, CW=()):
    """Launcher (out, tab, epoch, ctr, err, M, rank, tpq, limit, nwg, stream) of Down_tp's second kernel: copies the
    rows the other ranks' owners summed from landing into out (OWN_HOME: only waits for them), G items per workgroup,
    nwg = ceil(NSPLIT * tiles / G), and zeroes ctr."""
    assert 1 <= G <= 64, G
    spec = DownTP(
        WORLD=WORLD,
        H=H,
        TOPK=1,
        TT=TT,
        NSPLIT=NSPLIT,
        NX=4,
        NY=4,
        OWNER=OWNER,
        CW=CW,
    )
    AG = spec.AG

    def body(p_out, p_tab, p_epoch, p_ctr, p_err, M, rank, tpq, limit, nwg):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        first = fx.Int32(gpu.block_id("x"))
        a = TPArgs(
            p_loc=None,
            p_routes=None,
            p_out=p_out,
            p_ctr=p_ctr,
            p_tab=p_tab,
            p_epoch=p_epoch,
            p_err=p_err,
            M=M,
            rank=rank,
            tpq=tpq,
            limit=limit,
            task_pad=None,
        )
        g = spec._geometry(a)
        ROW, tiles = g["ROW"], g["tiles"]
        own_landing = _rsrc(_entry(g["tab"], WORLD, 0, rank), g["out_bytes"])
        own_flags = _rsrc(_entry(g["tab"], WORLD, 2, rank), g["flag_bytes"])
        out_rsrc = _rsrc(_address(p_out), g["out_bytes"])
        ep_rsrc = _rsrc(_address(p_epoch), g["slots"] * 4)
        ag0 = g["slots"] * WORLD
        # The streamed Down has ended: its counters restart from zero for the next call.
        _store(
            _rsrc(_address(p_ctr), NSPLIT * 4),
            [fx.Int32(0)],
            ((first == 0) & (tid < NSPLIT)).select(tid * 4, fx.Int32(_DROP)),
            SYS,
        )

        total = NSPLIT * tiles
        drop = fx.Int32(_DROP)

        def item(f):
            q = f // tiles
            tile = f - q * tiles

            def copy():
                v = q * tpq + tile
                epoch = fx.Int32(_uniform(_load(ep_rsrc, v * 4, 0, 1)[0])) + 1
                want = epoch & _EPOCH_BITS

                def pending():
                    seen = fx.Int32(_load(own_flags, (ag0 + v) * 4, 0, 1, aux=SYS)[0])
                    _report_timeout(
                        (lane == 0) & (seen == (want | POISON)), p_err, ERR_TIMEOUT
                    )
                    return _ballot_any((seen & _EPOCH_BITS) != want)

                _wait(p_err, limit, pending)

                def rows_of(w):
                    rows = []
                    t0, end, _ = spec._span(tile, g, M)
                    for token, col2, ok in spec._units(t0, q, end, w):
                        offset = ok.select(token * ROW + col2, drop)
                        rows.append((_load(own_landing, offset, 0, 4, aux=SYS), offset))
                    for words, offset in rows:
                        _store(out_rsrc, words, offset)

                if AG:
                    spec._by_width(q, rows_of)
                _store(ep_rsrc, [epoch], (tid == 0).select(v * 4, drop))

            _when(_uniform(spec._owner_of(tile)) != rank, copy)

        gpb = (tiles + (G - 1)) // G if CW else None

        def group(i):
            if CW:
                qi = i // gpb
                t0g = (i - qi * gpb) * G
                q = qi
                tile = t0g + lane
            else:
                f0 = i * G
                f = f0 + lane
                q = f // tiles
                tile = f - q * tiles
            live = (
                (lane < G)
                & (tile < tiles if CW else f < total)
                & (spec._owner_of(tile) != rank)
            )
            v = q * tpq + tile
            epoch = fx.Int32(_load(ep_rsrc, live.select(v * 4, drop), 0, 1)[0]) + 1
            want = epoch & _EPOCH_BITS

            def pending():
                seen = fx.Int32(
                    _load(own_flags, live.select((ag0 + v) * 4, drop), 0, 1, aux=SYS)[0]
                )
                _report_timeout(live & (seen == (want | POISON)), p_err, ERR_TIMEOUT)
                return _ballot_any(live & ((seen & _EPOCH_BITS) != want))

            _wait(p_err, limit, pending)

            def rows_of(w):
                rows = []
                for k in range(G):
                    if CW:
                        qg, tg = qi, t0g + k
                        mine = tg < tiles
                    else:
                        fg = f0 + k
                        qg = fg // tiles
                        tg = fg - qg * tiles
                        mine = fg < total
                    mine = mine & (spec._owner_of(tg) != rank)
                    t0, end, _ = spec._span(tg, g, M)
                    for token, col2, ok in spec._units(t0, qg, end, w):
                        offset = (ok & mine).select(token * ROW + col2, drop)
                        rows.append((_load(own_landing, offset, 0, 4, aux=SYS), offset))
                for words, offset in rows:
                    _store(out_rsrc, words, offset)

            if AG:
                spec._by_width(q, rows_of)
            _store(ep_rsrc, [epoch], (live & (tid < 64)).select(v * 4, drop))

        if G == 1:
            _loop(first, total, nwg, item)
        else:
            _loop(first, NSPLIT * gpb if CW else (total + (G - 1)) // G, nwg, group)

    @flyc.kernel(name=spec.gather_name(), known_block_size=[256, 1, 1])
    def kernel(
        p_out: fx.Pointer,
        p_tab: fx.Pointer,
        p_epoch: fx.Pointer,
        p_ctr: fx.Pointer,
        p_err: fx.Pointer,
        M: fx.Int32,
        rank: fx.Int32,
        tpq: fx.Int32,
        limit: fx.Int32,
        nwg: fx.Int32,
    ):
        body(p_out, p_tab, p_epoch, p_ctr, p_err, M, rank, tpq, limit, nwg)

    @flyc.jit
    def launch(
        p_out: fx.Pointer,
        p_tab: fx.Pointer,
        p_epoch: fx.Pointer,
        p_ctr: fx.Pointer,
        p_err: fx.Pointer,
        M: fx.Int32,
        rank: fx.Int32,
        tpq: fx.Int32,
        limit: fx.Int32,
        nwg: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        kernel(p_out, p_tab, p_epoch, p_ctr, p_err, M, rank, tpq, limit, nwg).launch(
            grid=(nwg, 1, 1), block=(256, 1, 1), stream=stream
        )

    return launch
