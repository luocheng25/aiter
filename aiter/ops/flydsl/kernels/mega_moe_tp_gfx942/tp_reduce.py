# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Cross-rank reduction fused into the last kernel of ``moe_op._flydsl_moe_a8w4_ptpc_tp`` (``MegaMoeTPGfx942``,
M > 32), gfx942.

``compile_tp_reduce`` replaces the route sum of one rank's A8W4 MoE (``a8w4_route_sum``, or nothing after the atomic
streaming Down) **and** the all-reduce after it: every rank enters with the partial output of its slice of the
intermediate dimension and leaves with the sum over the ranks, bitwise equal on every rank. Any M (a masked last
tile); the output is not symmetric memory, so an owner pushes the sums into every peer's ``landing`` and every rank
copies them into its output; route row bases are 64-bit (a prefill's routes can exceed 2 GiB).

Kernel names: ``tp_name`` (``common_tp``) names every TP kernel of this package (the symbol, which ``MegaMoeTPGfx942``
also records in ``moe_op.last_path``): a name with the word "tp", ``_rs`` appended for the destination ``DEST``
"dp". This module's kernel (``reduce_name``): ``a8w4_route_sum_tile_tp`` (SUM mode) or ``a8w4_sum_tile_tp`` (COPY
mode), ``_rs`` with ``OWN_HOME``.

Tile: ``TT`` tokens; tile ``i`` covers tokens ``i * TT ..`` (the last one masked at M) and is owned by rank
``i % WORLD`` (tiles in flight together use every link). A workgroup of 4 waves takes the tiles ``w, w + nwg,
..``; a wave takes the (token, 512-column chunk) items ``wave, wave + 4, ..`` of a tile, 8 columns per lane.

Owners (``OWNER``): ``OWN_TILE`` (the all-reduce layer) as above; ``OWN_HOME`` (data parallelism): the batch is
``M = WORLD * M_r`` tokens, rank r's being ``[r * M_r, (r + 1) * M_r)``, tiled per rank (``tpr = ceil(M_r / TT)``
tiles each: tile ``r + WORLD * i`` holds the tokens ``r * M_r + i * TT ..`` masked at ``(r + 1) * M_r``, inbox row
``i * TT + t``, ``rps = tpr * TT``) and owned by its tokens' rank, the owners interleaved as above. ``AG`` = 0
(``OWN_HOME`` only): the owner stores the sums into its own ``out`` only (BF16 [M_r, H], its tokens), nothing into
``landing``; it still publishes the AG flags (they tell the peers that it has read their partials, rule 3), which
the second loop waits for, copying nothing. As in ``down_tp`` (its Owners).

* partial: SUM mode (``TOPK > 0``): ``sum_k routes[loc[t, k]]`` in f32 in slot order (missing routes add +0),
  rounded to BF16 -- the arithmetic of ``a8w4_route_sum``; COPY mode (``TOPK == 0``): the BF16 row of ``src`` (the
  atomic Down's output, possibly ``out`` itself).
* reduce-scatter (non-owner): the partial goes to the owner's inbox, region ``(rank - owner - 1) % WORLD``, row
  ``(i // WORLD) * TT + t - i * TT``; then ``RS[i][rank] = epoch`` on the owner.
* sum + all-gather (owner): waits for the ``WORLD - 1`` RS flags, adds the BF16 partials of ranks 0 .. WORLD-1 in
  f32 in that order (its own one at its rank's place), rounds to BF16 once, stores the row into its ``out`` and
  every peer's ``landing``, then ``AG[i] = epoch`` on every peer (``POISON`` set if the RS wait gave up, rule 5).
* copy (second loop, the tiles this rank does not own): waits for ``AG[i]``, copies ``landing`` rows into ``out``.

Schedule (one workgroup, per tile of the first loop): items' partials (all ``TOPK`` row loads of an item in flight
together, ``sched_barrier`` between items) -> owner: wait RS, ``WORLD`` inbox loads per item (its own rank's masked
off: that partial is in registers), sum, stores -> ``s_waitcnt vmcnt(0)``, barrier, flags; non-owner: inbox stores
-> ``s_waitcnt vmcnt(0)``, barrier, RS flag. Then
the second loop over the same tiles: wait AG, load all items, store all items.

Naming (int32 index unless noted): ``tab`` int64 [3, WORLD]: per rank the address of ``landing`` (BF16 [M_max,
H]), ``inbox`` (BF16 [(WORLD - 1) * rps, H], ``rps = ceil(tiles / WORLD) * TT``) and ``flags`` (int32
``[slots * (WORLD + 1)]``: ``RS[i][s]`` at ``i * WORLD + s``, ``AG[i]`` at ``slots * WORLD + i``); ``epoch``
int32 [slots] (this rank's, plain device memory); ``err`` int32 [1].

Rules:

1. Epochs live on the device: a tile's epoch is ``epoch[i] + 1``, stored back by the workgroup that took the tile
   once it is done with it. Every rank makes the same calls, so the epochs agree without a host counter (CUDA
   graph replays advance them). Flags hold the last epoch, so they are never cleared between calls.
2. Release: payload stores (system scope, written through), ``s_waitcnt vmcnt(0)``, workgroup barrier, then the
   flag store (system scope). Acquire: wave 0 polls the flag with system-scope loads, workgroup barrier, then
   the payload loads (system scope: past the caches).
3. Reuse across calls: a non-owner overwrites the owner's inbox tile only in a later call, whose RS needs the
   AG of this call, i.e. the owner's inbox loads of this call. The owner overwrites a peer's landing tile only
   after that peer's RS of the later call, i.e. after the peer's kernel of this call (copies included) ended.
4. No deadlock: workgroup ``w`` only waits for workgroup ``w`` of the peers, which takes the same tiles in the same
   order; workgroups are dispatched in order on every XCD, so the lowest unfinished one is always resident.
5. Bounded waits: a wait gives up after ``limit * 1024`` ticks of the 100 MHz timer (``limit`` is a launch
   argument), ORs ``ERR_TIMEOUT`` into ``err`` and goes on: wrong output, never a hang. A wait that finds ``err``
   already set gives up after its first poll (one dead peer costs one timeout, not one per tile). An owner whose
   RS wait gave up still publishes the tile's AG flags, with ``POISON`` set; a copy that finds it ORs
   ``ERR_TIMEOUT`` too, so a rank that comes late (after the others gave up) does not take an incomplete sum
   silently: every rank with a wrong output has the bit. AG flags compare the epoch's low 30 bits.
6. Bitwise equal outputs: only the owner sums a row; every rank stores the owner's BF16 bits.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import gpu, rocdl

# The constants are common_tp's, also attributes of this module (the layer reads tp_reduce.LIMIT_TICKS / OWN_HOME):
# the noqa ones are only re-exported.
from .common_tp import (
    _DROP,
    _EPOCH_BITS,
    _LIMIT_SHIFT,  # noqa: F401
    DESTS,  # noqa: F401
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

# Bit of ``err`` set by a wait of this kernel that gave up, or by a copy of a poisoned tile (down_tp's too).
ERR_TIMEOUT = ERR_REDUCE


def reduce_name(TOPK, DEST):
    """``tp_name`` of ``compile_tp_reduce``'s kernel: ``a8w4_route_sum_tile_tp`` (SUM mode, ``TOPK > 0``) or
    ``a8w4_sum_tile_tp`` (COPY mode) for ``DEST`` ("dp": ``OWN_HOME``)."""
    return tp_name("a8w4_route_sum_tile_tp" if TOPK else "a8w4_sum_tile_tp", DEST)


@functools.cache
def compile_tp_reduce(*, WORLD, H, TOPK, TT, OWNER=OWN_TILE, AG=1):
    """Launcher ``(loc, src, out, tab, epoch, err, M, rank, slots, limit, nwg, stream)`` (module docstring).

    ``WORLD`` ranks (2 or 4), hidden size ``H`` (``% 512 == 0``), ``TT`` tokens per tile (1, 2 or 4).
    ``TOPK > 0``: ``src`` = routes BF16 by sorted row, ``loc`` int32 [M, TOPK] (negative: no route);
    ``TOPK == 0``: ``src`` = the partial BF16 [M, H] (may be ``out``), ``loc`` unused (any int32 tensor).
    ``tab``: int64 [3, WORLD] as int32; ``epoch`` int32 [slots] with ``tiles <= slots`` (``ceil(M / TT)``;
    ``OWN_HOME``: ``WORLD * ceil(M / WORLD / TT)``); ``err`` int32 [1]. ``OWNER`` / ``AG``: the owner map and
    whether the owners send the sums to every rank (module docstring, Owners; ``AG`` = 0: ``out`` BF16 [M / WORLD,
    H], not ``src``). ``limit``: wait bound in units of ``LIMIT_TICKS`` timer ticks. Grid: ``nwg`` workgroups of
    256 threads. Kernel name: ``reduce_name``.
    """
    assert WORLD in (2, 4), WORLD
    assert H % 512 == 0, H
    assert TT in (1, 2, 4), TT
    assert 0 <= TOPK <= 64, TOPK
    assert OWNER in (OWN_TILE, OWN_HOME), OWNER
    assert AG in (0, 1) and (AG or OWNER == OWN_HOME), (AG, OWNER)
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
            """``OWN_HOME``: owner, first token and end of the tokens (exclusive) of ``tile`` (module docstring,
            Owners)."""
            owner = _uniform(tile % WORLD)
            t0 = owner * home + (tile // WORLD) * TT
            return owner, t0, owner * home + home

        def item(t0, j, end):
            """Token, byte offset in a row-major [M, H] BF16 buffer and liveness of this wave's item ``j`` (tokens
            before ``end``)."""
            idx = wave + 4 * j
            token = t0 + idx // CH
            col = (idx % CH) * 512 + lane * 8
            ok = token < end
            if 4 * j + 3 >= ITEMS:
                ok = ok & (idx < ITEMS)
            return token, col * 2, ok

        def wait(poll):
            """Wave 0 polls (bounded, rule 5), then a workgroup barrier; nonzero in wave 0 if it gave up."""
            return _wave0_wait(poll, limit, err_rsrc, p_err, lane, wave, ERR_TIMEOUT)

        def epoch_of(tile):
            return fx.Int32(_uniform(_load(ep_rsrc, tile * 4, 0, 1)[0])) + 1

        def tile_body(tile):
            if OWNER == OWN_TILE:
                t0 = tile * TT
                owner = _uniform(tile % WORLD)
                end = M
                # Inbox row of token t of this tile within a source region.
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

                # Thread 0 (wave 0) poisons the AG flags if a peer's partial is missing (rule 5).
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
                    # AG = 0: out holds this rank's tokens only (from t0 - its first tile's offset).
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
