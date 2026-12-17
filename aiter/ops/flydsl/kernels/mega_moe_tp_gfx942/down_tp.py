# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Down_tp: the cross-rank sum streamed out of the prefill / streaming Down and its gather kernel.
Design: kernels.md 3.5 C (Down_tp) and 2.3."""

import functools
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu, rocdl

from ..communication_ops_utils import atomic_add_global_at
from .common import (
    _DROP,
    _EPOCH_BITS,
    ERR_REDUCE,
    POISON,
    SYS,
    _address,
    _ag_pending,
    _ballot_any,
    _entry,
    _flag_peers,
    _lane_rows,
    _load,
    _load_if,
    _loop,
    _loop_carry,
    _pick,
    _rsrc,
    _store,
    _store_if,
    _sum_bf16,
    _tiles,
    _uniform,
    _wave0_wait,
    _when,
    launcher,
    tp_name,
)

ROLE_COMPUTE, ROLE_REDUCE, ROLE_OWNER = 0, 1, 2
NSPLIT_MAX = 16  # fixed: calls with another NSPLIT find the same flag / epoch slots
TILE_TOKENS = (4, 8)  # the workspace sizes its slots and inbox rows for all of them
WORLDS = (4, 8)  # the ranks Down_tp takes


def _wait(p_err, limit, poll):
    tid = fx.Int32(gpu.thread_id("x"))
    lane = tid & 63
    wave = _uniform(tid >> 6)
    err_rsrc = _rsrc(_address(p_err), 4)
    return _wave0_wait(poll, limit, err_rsrc, p_err, lane, wave, ERR_REDUCE)


@dataclass(frozen=True)
class DownTP:
    """Streamed cross-rank sum of the prefill / streaming Down: compute (C), reduce (X) and owner (Y) workgroups in one
    grid. WORLD 4 / 8 ranks, H, TOPK = loc's columns (a folded shared expert's included), TT tokens per tile, NSPLIT
    equal column blocks; NX / NY (NXT / NYT in the last block) X / Y workgroups per block, GX / GY tiles per flag
    group; a tile owned by rank tile % WORLD, its sums all-gathered. The route stores (C) are SYS."""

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
    # Eighths of task_pad before a block's X / Y workgroups: AX <= AY keeps Y(q) after X(q) in every grid.
    AX: int = 2
    AY: int = 6

    def __post_init__(self):
        assert self.WORLD in WORLDS, self.WORLD
        assert 0 <= self.AX <= self.AY <= 8, (self.AX, self.AY)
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
        assert self._upw() * self.TOPK <= 64, (self.TT, self.TOPK)
        assert self.GY * self.WORLD <= 64, (self.GY, self.WORLD)

    def down_name(self, tier, block_m):
        return tp_name(f"a8w4_down_{tier}_bm{block_m}", "ar")

    def gather_name(self):
        return tp_name("a8w4_down", "ar", "_gather")

    def _upw(self):
        return -(-self.TT * (self.H // self.NSPLIT // 512) // 4)

    def _col0(self, q):
        return q * (self.H // self.NSPLIT)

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
        _when(role == ROLE_REDUCE, lambda: self._reduce(a, blk, idx))
        _when(role == ROLE_OWNER, lambda: self._owner(a, blk, idx))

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

    def _geometry(self, M, tpq, p_tab, rank):
        W = self.WORLD
        ROW = 2 * self.H
        tiles, rps = _tiles(M, self.TT, W)
        slots = tpq * NSPLIT_MAX
        return {
            "ROW": ROW,
            "tiles": tiles,
            "rps": rps,
            "slots": slots,
            "tab": _rsrc(_address(p_tab), 3 * W * 8),
            "inbox_bytes": rps * (W * ROW),
            "flag_bytes": slots * ((W + 1) * 4),
            "out_bytes": M * ROW,
            "out0": 0,
            "own_out_bytes": M * ROW,
        }

    def _owner_of(self, tile):
        return tile % self.WORLD

    def _owned(self, rank, g):
        return (g["tiles"] - rank + (self.WORLD - 1)) // self.WORLD

    def _owned_tile(self, rank, i):
        return rank + self.WORLD * i

    def _span(self, tile, g, M):
        return tile * self.TT, M, tile // self.WORLD

    def _units(self, t0, q, M):
        CH = self.H // self.NSPLIT // 512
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

    def _reduce(self, a, q, j):
        W, TT, TOPK, G = self.WORLD, self.TT, self.TOPK, self.GX
        CH = self.H // self.NSPLIT // 512
        UNITS = TT * CH
        UPW = self._upw()
        g = self._geometry(a.M, a.tpq, a.p_tab, a.rank)
        ROW, rps, tab, tiles = g["ROW"], g["rps"], g["tab"], g["tiles"]
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        rank, M = a.rank, a.M
        inbox_addr = [_entry(tab, W, 1, p) for p in range(W)]
        flags = [_rsrc(_entry(tab, W, 2, p), g["flag_bytes"]) for p in range(W)]
        ep_rsrc = _rsrc(_address(a.p_epoch), g["slots"] * 4)
        loc_rsrc = _rsrc(_address(a.p_loc), M * (TOPK * 4))
        ctr_rsrc = _rsrc(_address(a.p_ctr), self.NSPLIT * 4)
        src_base = _address(a.p_routes)
        cnt = self._counts(q)[0]
        n = (tiles - j + (cnt - 1)) // cnt

        def tile_of(i):
            return j + cnt * i

        def pending():
            at = (lane == 0).select(fx.Int32(0), q * 4)
            seen = fx.Int32(_load_if(ctr_rsrc, lane < 2, at, 1, aux=SYS)[0])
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
            idx = wave + 4 * lu
            t0, end, _ = self._span(tile_of(i), g, M)
            token = t0 + idx // CH
            ok = (lane < UPW * TOPK) & (i < n) & (token < end) & (idx < UNITS)
            offset = ok.select(token * (TOPK * 4) + lk * 4, fx.Int32(_DROP))
            return fx.Int32(_load(loc_rsrc, offset, 0, 1, aux=SYS)[0])

        def step_loads(i, slots):
            words = []
            for u in range(UPW):
                _, col2, ok = unit(i, u)
                rows = _lane_rows(src_base, slots, u * TOPK, TOPK, ok, col2, ROW, SYS)
                words += [w for row in rows for w in row]
            return words

        def release(i):
            first = i - i % G
            tile = tile_of(first + tid)
            ok = (tid < G) & (first + tid <= i) & (tile < tiles)
            v = q * a.tpq + tile
            epoch = fx.Int32(_load_if(ep_rsrc, ok, v * 4, 1)[0]) + 1
            _flag_peers(
                flags,
                lambda: [epoch],
                lambda p: (ok & (self._owner_of(tile) == p)).select(
                    (v * W + rank) * 4, fx.Int32(_DROP)
                ),
            )

        def body(i, state):
            words, loc_next = state[:-2], state[-1]
            tile = tile_of(i)
            owner = _uniform(self._owner_of(tile))
            t0, _, i_own = self._span(tile, g, M)
            region = (rank + (W - 1) - owner) & (W - 1)
            base = region * rps + i_own * TT - t0
            dest = _rsrc(_pick(inbox_addr, owner), g["inbox_bytes"])
            rows = [[fx.Uint32(w) for w in words[4 * m : 4 * m + 4]] for m in range(UPW * TOPK)]
            partials = [_sum_bf16(rows[v * TOPK : (v + 1) * TOPK]) for v in range(UPW)]
            words = step_loads(i + 1, loc_next)  # the next tile's routes
            loc_far = loc_load(i + 2)
            for v in range(UPW):
                token, col2, ok = unit(i, v)
                _store_if(dest, partials[v], ok, (base + token) * ROW + col2, SYS)
            _when((i % G == G - 1) | (i == n - 1), lambda: release(i))
            return words + [loc_next, loc_far]

        loc0 = loc_load(fx.Int32(0))
        start = step_loads(fx.Int32(0), loc0) + [loc0, loc_load(fx.Int32(1))]
        # Nothing in flight into the loop: its waits count only the previous iteration's memory operations.
        rocdl.s_waitcnt(vmcnt=0)
        _loop_carry(0, n, 1, start, body)

    def _owner(self, a, q, j):
        W, TT, G = self.WORLD, self.TT, self.GY
        UPW = self._upw()
        g = self._geometry(a.M, a.tpq, a.p_tab, a.rank)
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
            for token, col2, ok in self._units(t0, q, end):
                for s in range(W):
                    row = ((s + (W - 1) - rank) & (W - 1)) * rps + i * TT - t0 + token
                    parts.append(
                        _load_if(
                            own_inbox, ok & (i < owned), row * ROW + col2, 4, aux=SYS
                        )
                    )
            return parts

        def group(m):
            first = G * (j + cnt * m)
            il = first + lane // W
            ok_l = (lane < G * W) & (il < owned)
            v_l = q * a.tpq + self._owned_tile(rank, il)
            want = fx.Int32(_load_if(ep_rsrc, ok_l, v_l * 4, 1)[0]) + 1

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
                units = self._units(t0, q, end)
                totals = [_sum_bf16(parts[u * W : (u + 1) * W]) for u in range(UPW)]
                if k + 1 < G:
                    parts = loads(i + 1)
                for total, (token, col2, ok) in zip(totals, units):
                    ok = ok & (i < owned)
                    offset = token * ROW + col2
                    _store_if(out_rsrc, total, ok, offset - g["out0"] * ROW)
                    for p in range(W):
                        _store_if(landing[p], total, ok & (rank != p), offset, SYS)
            ok = (tid < G) & (first + tid < owned)
            v = q * a.tpq + self._owned_tile(rank, first + tid)
            epoch = fx.Int32(_load_if(ep_rsrc, ok, v * 4, 1)[0]) + 1
            _flag_peers(
                flags,
                lambda: [(epoch & _EPOCH_BITS) | poison],
                lambda p: (ok & (rank != p)).select((ag0 + v) * 4, fx.Int32(_DROP)),
            )
            _store_if(ep_rsrc, [epoch], ok, v * 4)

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


@functools.cache
def compile_tp_gather(*, WORLD, H, TT, NSPLIT, G=1):
    """Launcher (out, tab, epoch, ctr, err, M, rank, tpq, limit, nwg, stream) of Down_tp's second kernel: copies the
    rows the other ranks' owners summed from landing into out, G items per workgroup, nwg = ceil(NSPLIT * tiles / G),
    and zeroes ctr."""
    assert 1 <= G <= 64, G
    spec = DownTP(
        WORLD=WORLD,
        H=H,
        TOPK=1,
        TT=TT,
        NSPLIT=NSPLIT,
        NX=4,
        NY=4,
    )

    def body(p_out, p_tab, p_epoch, p_ctr, p_err, M, rank, tpq, limit, nwg):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        first = fx.Int32(gpu.block_id("x"))
        g = spec._geometry(M, tpq, p_tab, rank)
        ROW, tiles = g["ROW"], g["tiles"]
        own_landing = _rsrc(_entry(g["tab"], WORLD, 0, rank), g["out_bytes"])
        own_flags = _rsrc(_entry(g["tab"], WORLD, 2, rank), g["flag_bytes"])
        out_rsrc = _rsrc(_address(p_out), g["out_bytes"])
        ep_rsrc = _rsrc(_address(p_epoch), g["slots"] * 4)
        ag0 = g["slots"] * WORLD
        # The streamed Down has ended: its counters restart from zero for the next call.
        _store_if(
            _rsrc(_address(p_ctr), NSPLIT * 4),
            [fx.Int32(0)],
            (first == 0) & (tid < NSPLIT),
            tid * 4,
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
                _wait(p_err, limit, _ag_pending(own_flags, ag0, v, want, p_err, lane))

                rows = []
                t0, end, _ = spec._span(tile, g, M)
                for token, col2, ok in spec._units(t0, q, end):
                    offset = ok.select(token * ROW + col2, drop)
                    rows.append((_load(own_landing, offset, 0, 4, aux=SYS), offset))
                for words, offset in rows:
                    _store(out_rsrc, words, offset)
                _store_if(ep_rsrc, [epoch], tid == 0, v * 4)

            _when(_uniform(spec._owner_of(tile)) != rank, copy)

        def group(i):
            f0 = i * G
            f = f0 + lane
            q = f // tiles
            tile = f - q * tiles
            live = (
                (lane < G)
                & (f < total)
                & (spec._owner_of(tile) != rank)
            )
            v = q * tpq + tile
            epoch = fx.Int32(_load_if(ep_rsrc, live, v * 4, 1)[0]) + 1
            want = epoch & _EPOCH_BITS
            _wait(p_err, limit, _ag_pending(own_flags, ag0, v, want, p_err, lane, live))

            rows = []
            for k in range(G):
                fg = f0 + k
                qg = fg // tiles
                tg = fg - qg * tiles
                mine = fg < total
                mine = mine & (spec._owner_of(tg) != rank)
                t0, end, _ = spec._span(tg, g, M)
                for token, col2, ok in spec._units(t0, qg, end):
                    offset = (ok & mine).select(token * ROW + col2, drop)
                    rows.append((_load(own_landing, offset, 0, 4, aux=SYS), offset))
            for words, offset in rows:
                _store(out_rsrc, words, offset)
            _store_if(ep_rsrc, [epoch], live & (tid < 64), v * 4)

        if G == 1:
            _loop(first, total, nwg, item)
        else:
            _loop(first, (total + (G - 1)) // G, nwg, group)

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

    return launcher(kernel, lambda a: (a["nwg"], 1, 1), (256, 1, 1))
