# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Cross-rank reduction after the Down (a8w4_route_sum_tile_tp / a8w4_sum_tile_tp[_rs]), epoch-flag protocol.
Design: kernels.md, 3.5 C (separate reduction after Down) and 2.4 (cross-rank sync)."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import gpu, rocdl

from .common_tp import (
    _DROP,
    _EPOCH_BITS,
    ERR_REDUCE,
    LIMIT_TICKS,  # noqa: F401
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
    _report_timeout,
    _route_row,
    _rsrc,
    _store,
    _sum_bf16,
    _uniform,
    _wave0_wait,
    _when,
    tp_name,
)

ERR_TIMEOUT = ERR_REDUCE


def reduce_name(TOPK, DEST):
    return tp_name("a8w4_route_sum_tile_tp" if TOPK else "a8w4_sum_tile_tp", DEST)


@functools.cache
def compile_tp_reduce(*, WORLD, H, TOPK, TT, OWNER=OWN_TILE):
    """Launcher (loc, src, out, tab, epoch, err, M, rank, slots, limit, nwg, stream): out = the sum over WORLD (2 or 4)
    ranks of their BF16 partials, rounded once, bitwise equal on every rank. TOPK > 0: partial = sum_k src[loc[t, k]]
    (BF16 routes by sorted row, loc int32 [M, TOPK], < 0: none); TOPK == 0: partial = src BF16 [M, H] (may be out).
    H % 512 == 0, TT tokens per tile (1, 2 or 4); tab int64 [3, WORLD] (as int32) landing / inbox / flags; epoch
    int32 [slots], slots >= tiles; err int32 [1]; limit in LIMIT_TICKS; nwg workgroups of 256 threads.
    OWN_HOME ("dp"): out is this rank's [M / WORLD, H]; the owners do not broadcast."""
    assert WORLD in (2, 4), WORLD
    assert H % 512 == 0, H
    assert TT in (1, 2, 4), TT
    assert 0 <= TOPK <= 64, TOPK
    assert OWNER in (OWN_TILE, OWN_HOME), OWNER
    AG = OWNER == OWN_TILE
    ROW = 2 * H  # bytes of a BF16 row
    CH = H // 512  # 512-column chunks of a row
    ITEMS = TT * CH  # (token, chunk) items of a tile
    IPW = -(-ITEMS // 4)  # items per wave

    def body(p_loc, p_src, p_out, p_tab, p_epoch, p_err, M, rank, slots, limit, nwg):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        first = fx.Int32(gpu.block_id("x"))
        if OWNER == OWN_TILE:
            tiles = (M + (TT - 1)) // TT
            rps = (tiles + (WORLD - 1)) // WORLD * TT
        else:
            home = M // WORLD
            tpr = (home + (TT - 1)) // TT
            tiles = tpr * WORLD
            rps = tpr * TT
        out_bytes = M * ROW
        inbox_bytes = rps * ((WORLD - 1) * ROW)
        flag_bytes = slots * ((WORLD + 1) * 4)
        ag0 = slots * WORLD
        tab = _rsrc(_address(p_tab), 3 * WORLD * 8)
        landing = [_rsrc(_entry(tab, WORLD, 0, p), out_bytes) for p in range(WORLD)]
        inbox_addr = [_entry(tab, WORLD, 1, p) for p in range(WORLD)]
        flags = [_rsrc(_entry(tab, WORLD, 2, p), flag_bytes) for p in range(WORLD)]
        own_landing = _rsrc(_entry(tab, WORLD, 0, rank), out_bytes)
        own_inbox = _rsrc(_entry(tab, WORLD, 1, rank), inbox_bytes)
        own_flags = _rsrc(_entry(tab, WORLD, 2, rank), flag_bytes)
        out_rsrc = _rsrc(_address(p_out), out_bytes if AG else home * ROW)
        ep_rsrc = _rsrc(_address(p_epoch), slots * 4)
        err_rsrc = _rsrc(_address(p_err), 4)
        src_base = _address(p_src)
        if TOPK > 0:
            loc_rsrc = _rsrc(_address(p_loc), M * (TOPK * 4))
        else:
            src_rsrc = _rsrc(src_base, out_bytes)

        def place(tile):
            owner = _uniform(tile % WORLD)
            t0 = owner * home + (tile // WORLD) * TT
            return owner, t0, owner * home + home

        def item(t0, j, end):
            idx = wave + 4 * j
            token = t0 + idx // CH
            col = (idx % CH) * 512 + lane * 8
            ok = token < end
            if 4 * j + 3 >= ITEMS:
                ok = ok & (idx < ITEMS)
            return token, col * 2, ok

        def wait(poll):
            return _wave0_wait(poll, limit, err_rsrc, p_err, lane, wave, ERR_TIMEOUT)

        def epoch_of(tile):
            return fx.Int32(_uniform(_load(ep_rsrc, tile * 4, 0, 1)[0])) + 1

        def tile_body(tile):
            if OWNER == OWN_TILE:
                t0 = tile * TT
                owner = _uniform(tile % WORLD)
                end = M
                base = (tile // WORLD) * TT - t0
            else:
                owner, t0, end = place(tile)
                base = (tile // WORLD) * TT - t0
            epoch = epoch_of(tile)

            items = []
            for j in range(IPW):
                token, col2, ok = item(t0, j, end)
                if TOPK > 0:
                    mine = fx.Int32(
                        _load(
                            loc_rsrc,
                            (ok & (lane < TOPK)).select(
                                token * (TOPK * 4) + lane * 4, fx.Int32(_DROP)
                            ),
                            0,
                            1,
                        )[0]
                    )
                    rows = []
                    for k in range(TOPK):
                        loc = fx.Int32(
                            rocdl.readlane(
                                fx.Int32.ir_type,
                                mine.ir_value(),
                                fx.Int32(k).ir_value(),
                            )
                        )
                        rows.append(_route_row(src_base, loc, ok, col2, ROW))
                    partial = _sum_bf16(rows)
                else:
                    partial = _load(
                        src_rsrc, ok.select(token * ROW + col2, fx.Int32(_DROP)), 0, 4
                    )
                items.append((partial, token, col2, ok))
                rocdl.sched_barrier(0)

            def owner_part():
                peer = (lane < WORLD) & (lane != rank)

                def pending():
                    seen = fx.Int32(
                        _load(
                            own_flags,
                            peer.select((tile * WORLD + lane) * 4, fx.Int32(_DROP)),
                            0,
                            1,
                            aux=SYS,
                        )[0]
                    )
                    return _ballot_any(peer & (seen != epoch))

                # Only wave 0 knows whether the wait gave up: then thread 0 poisons the AG flags.
                poison = (wait(pending) != 0).select(fx.Int32(POISON), fx.Int32(0))
                for partial, token, col2, ok in items:
                    parts = []
                    for s in range(WORLD):
                        region = (s + (WORLD - 1) - rank) & (WORLD - 1)
                        row = region * rps + base + token
                        got = _load(
                            own_inbox,
                            (ok & (rank != s)).select(
                                row * ROW + col2, fx.Int32(_DROP)
                            ),
                            0,
                            4,
                            aux=SYS,
                        )
                        parts.append(
                            [(rank == s).select(w, g) for w, g in zip(partial, got)]
                        )
                    total = _sum_bf16(parts)
                    row_out = token if AG else token - owner * home
                    _store(
                        out_rsrc,
                        total,
                        ok.select(row_out * ROW + col2, fx.Int32(_DROP)),
                    )
                    if AG:
                        for p in range(WORLD):
                            _store(
                                landing[p],
                                total,
                                (ok & (rank != p)).select(
                                    token * ROW + col2, fx.Int32(_DROP)
                                ),
                                SYS,
                            )
                    rocdl.sched_barrier(0)
                rocdl.s_waitcnt(vmcnt=0)
                gpu.barrier()
                ag = (epoch & _EPOCH_BITS) | poison
                _flag_peers(
                    flags,
                    [ag],
                    lambda p: ((tid == 0) & (rank != p)).select(
                        (ag0 + tile) * 4, fx.Int32(_DROP)
                    ),
                )
                _store(ep_rsrc, [epoch], (tid == 0).select(tile * 4, fx.Int32(_DROP)))

            def peer_part():
                address = inbox_addr[0]
                for p in range(1, WORLD):
                    address = (owner == p).select(inbox_addr[p], address)
                owner_inbox = _rsrc(address, inbox_bytes)
                region = (rank + (WORLD - 1) - owner) & (WORLD - 1)
                for partial, token, col2, ok in items:
                    row = region * rps + base + token
                    _store(
                        owner_inbox,
                        partial,
                        ok.select(row * ROW + col2, fx.Int32(_DROP)),
                        SYS,
                    )
                rocdl.s_waitcnt(vmcnt=0)
                gpu.barrier()
                _flag_peers(
                    flags,
                    [epoch],
                    lambda p: ((tid == 0) & (owner == p)).select(
                        (tile * WORLD + rank) * 4, fx.Int32(_DROP)
                    ),
                )

            _when(owner == rank, owner_part)
            _when(owner != rank, peer_part)

        def copy_body(tile):
            if OWNER == OWN_HOME:
                owner, home_t0, home_end = place(tile)

            def copy():
                if OWNER == OWN_TILE:
                    t0, end = tile * TT, M
                else:
                    t0, end = home_t0, home_end
                epoch = epoch_of(tile)
                want = epoch & _EPOCH_BITS

                def pending():
                    seen = fx.Int32(
                        _load(own_flags, (ag0 + tile) * 4, 0, 1, aux=SYS)[0]
                    )
                    _report_timeout(
                        (lane == 0) & (seen == (want | POISON)), p_err, ERR_TIMEOUT
                    )
                    return _ballot_any((seen & _EPOCH_BITS) != want)

                wait(pending)
                rows = []
                for j in range(IPW if AG else 0):
                    token, col2, ok = item(t0, j, end)
                    offset = ok.select(token * ROW + col2, fx.Int32(_DROP))
                    rows.append((_load(own_landing, offset, 0, 4, aux=SYS), offset))
                for words, offset in rows:
                    _store(out_rsrc, words, offset)
                _store(ep_rsrc, [epoch], (tid == 0).select(tile * 4, fx.Int32(_DROP)))

            if OWNER == OWN_TILE:
                owner = _uniform(tile % WORLD)
            _when(owner != rank, copy)

        _loop(first, tiles, nwg, tile_body)
        _loop(first, tiles, nwg, copy_body)

    @flyc.kernel(
        name=reduce_name(TOPK, "dp" if OWNER == OWN_HOME else "ar"),
        known_block_size=[256, 1, 1],
    )
    def kernel(
        p_loc: fx.Pointer,
        p_src: fx.Pointer,
        p_out: fx.Pointer,
        p_tab: fx.Pointer,
        p_epoch: fx.Pointer,
        p_err: fx.Pointer,
        M: fx.Int32,
        rank: fx.Int32,
        slots: fx.Int32,
        limit: fx.Int32,
        nwg: fx.Int32,
    ):
        body(p_loc, p_src, p_out, p_tab, p_epoch, p_err, M, rank, slots, limit, nwg)

    @flyc.jit
    def launch(
        p_loc: fx.Pointer,
        p_src: fx.Pointer,
        p_out: fx.Pointer,
        p_tab: fx.Pointer,
        p_epoch: fx.Pointer,
        p_err: fx.Pointer,
        M: fx.Int32,
        rank: fx.Int32,
        slots: fx.Int32,
        limit: fx.Int32,
        nwg: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        kernel(
            p_loc, p_src, p_out, p_tab, p_epoch, p_err, M, rank, slots, limit, nwg
        ).launch(grid=(nwg, 1, 1), block=(256, 1, 1), stream=stream)

    return launch
