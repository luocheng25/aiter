# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Cross-rank kernels (kernels.md 3.5 B-C, 3.1 A, 2.4): route + cross-rank sum a8w4_moesum_{ar,rs}_lamport, the
reduction after Down a8w4_[moesum_]{ar,rs}_flag and the DP entry a8w4_quant_ag."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu, rocdl

from ..communication_ops_utils import atomic_add_global_at
from .common import (
    _DROP,
    _EPOCH_BITS,
    DESTS,
    ERR_ENTRY,
    ERR_REDUCE,
    ERR_SUM,
    OWN_HOME,
    OWN_TILE,
    POISON,
    SYS,
    _abs_bits_max,
    _address,
    _ag_pending,
    _ballot_any,
    _entry,
    _f32_pairs,
    _flag_peers,
    _fp8_byte,
    _fp8_word_q,
    _home,
    _keep,
    _lanes_max,
    _load,
    _load_if,
    _loop,
    _pack64,
    _pack_bytes,
    _peers_pending,
    _pick,
    _quant_fast,
    _report_timeout,
    _row_scale,
    _rsrc,
    _s_load,
    _spin,
    _store,
    _store_if,
    _sum_bf16,
    _tiles,
    _token_rows,
    _uniform,
    _uniform_if,
    _wave0_wait,
    _when,
    launcher,
    tp_name,
)

SENTINEL = -1  # 0xFFFFFFFF: two sentinel half-words
_UNIT_BYTES = 64 * 16


def inbox_words(UNITS, WORLD):
    return 2 * WORLD * UNITS * (_UNIT_BYTES // 4)


def landing_words(UNITS):
    return 2 * UNITS * (_UNIT_BYTES // 4)


def moesum_lamport_name(DEST):
    return tp_name("a8w4_moesum", DEST, "_lamport")


def _missing(words):
    ones = fx.Uint32(0xFFFFFFFF)
    hit = None
    for w in words:
        h = ((w | fx.Uint32(0xFFFF0000)) == ones) | ((w | fx.Uint32(0xFFFF)) == ones)
        hit = h if hit is None else hit | h
    return hit


def _canonical(words):
    out = []
    for w in words:
        w = ((w | fx.Uint32(0xFFFF0000)) == fx.Uint32(0xFFFFFFFF)).select(
            w ^ fx.Uint32(0x8000), w
        )
        w = ((w | fx.Uint32(0xFFFF)) == fx.Uint32(0xFFFFFFFF)).select(
            w ^ fx.Uint32(0x80000000), w
        )
        out.append(w)
    return out


@functools.cache
def compile_moesum_lamport(*, WORLD, H, TOPK, UNITS, DEST):
    """Launcher (loc, src, out, tab, parity, err, M, rank, limit, nwg, stream): out = the sum over WORLD (2, 4 or 8)
    ranks of their BF16 route sums sum_k src[loc[t, k]] (loc int32 [M, TOPK], < 0: no route), rounded once.
    H % 512 == 0; out BF16 [M, H] ("dp": this rank's [M / WORLD, H]); tab int64 [2, WORLD] (as int32) inbox / landing
    addresses; parity int32 [UNITS] (zeroed once); err int32 [1]; limit in LIMIT_TICKS; nwg = ceil(M * H / 2048).
    Each rank owns a unit per call (ar: M * H >= 512 * WORLD); M * H <= 512 * UNITS."""
    assert WORLD in (2, 4, 8), WORLD
    assert H % 512 == 0, H
    assert 0 < TOPK <= 64, TOPK
    assert DEST in DESTS, DEST
    CB = H // 512
    ROW = 2 * H
    INBOX = inbox_words(UNITS, WORLD) * 4
    LANDING = landing_words(UNITS) * 4
    TABLES = 2 if DEST == "ar" else 1
    ONES = [fx.Uint32(0xFFFFFFFF)] * 4

    def body(p_loc, p_src, p_out, p_tab, p_parity, p_err, M, rank, limit):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        u = _uniform(fx.Int32(gpu.block_id("x")) * 4 + (tid >> 6))

        def unit():
            t = u // CB
            col2 = (u - t * CB) * 1024 + lane * 16
            pack = u * _UNIT_BYTES + lane * 16
            state = [_s_load(p_parity, u), _s_load(p_err, 0)]
            for q in range(0, 2 * WORLD * TABLES, 4):
                row = _s_load(p_tab, q, count=4)
                state += [fx.Int32(row[i]) for i in range(4)]
            src_base = _address(p_src)
            loc_rsrc = _rsrc(_address(p_loc), M * (TOPK * 4))
            rows = _token_rows(src_base, loc_rsrc, None, lane, t, col2, TOPK, ROW)
            _keep(state)
            partial = _sum_bf16(rows)
            # Sentinel-free (0xFFFF -> 0x7FFF) as sent and as every rank adds it: no pack looks missing, sums match.
            sent = _canonical(partial)
            buf, err = state[0], state[1]
            bases = [
                _pack64(fx.Uint32(state[2 + 2 * i]), fx.Uint32(state[3 + 2 * i]))
                for i in range(WORLD * TABLES)
            ]
            own_inbox = _rsrc(_pick(bases[:WORLD], rank), INBOX)
            wait_limit = (err != fx.Int32(0)).select(fx.Int32(0), limit)

            def slot(s):
                return (buf * WORLD + s) * (UNITS * _UNIT_BYTES) + pack

            def receive():
                def poll():
                    words, miss = [], None
                    for s in range(WORLD):
                        got = _load_if(own_inbox, rank != s, slot(s), 4, aux=SYS)
                        words += got
                        m = _missing(got)
                        miss = m if miss is None else miss | m
                    return _ballot_any(miss), words

                late, words = _spin(poll, wait_limit, carry=4 * WORLD, cast=fx.Uint32)
                for s in range(WORLD):
                    _store_if(own_inbox, ONES, rank != s, slot(s), SYS)
                _report_timeout(late & (lane == 0), p_err, ERR_SUM)
                return [
                    [(rank == s).select(w, g) for w, g in zip(sent, words[4 * s :])]
                    for s in range(WORLD)
                ]

            def send(owner):
                inbox = _rsrc(_pick(bases[:WORLD], owner), INBOX)
                _store(inbox, sent, slot(rank), SYS)

            if DEST == "ar":
                owner = u & (WORLD - 1)
                landing = [_rsrc(b, LANDING) for b in bases[WORLD:]]
                own_landing = _rsrc(_pick(bases[WORLD:], rank), LANDING)
                at = buf * (UNITS * _UNIT_BYTES) + pack
                out = _rsrc(_address(p_out), M * ROW)

                def as_owner():
                    total = _canonical(_sum_bf16(receive()))
                    _store(out, total, t * ROW + col2)
                    for p in range(WORLD):
                        _store_if(landing[p], total, rank != p, at, SYS)

                def as_peer():
                    send(owner)

                    def poll():
                        got = _load(own_landing, at, 0, 4, aux=SYS)
                        return _ballot_any(_missing(got)), got

                    late, got = _spin(poll, wait_limit, carry=4, cast=fx.Uint32)
                    _store(own_landing, ONES, at, SYS)
                    _store(out, got, t * ROW + col2)
                    _report_timeout(late & (lane == 0), p_err, ERR_SUM)

            else:
                owner = _home(t, M, WORLD)
                local = M >> (WORLD.bit_length() - 1)

                def as_owner():
                    total = _sum_bf16(receive())
                    _store(
                        _rsrc(_address(p_out), local * ROW),
                        total,
                        (t - rank * local) * ROW + col2,
                    )

                def as_peer():
                    send(owner)

            _when(owner == rank, as_owner)
            _when(owner != rank, as_peer)
            _store_if(
                _rsrc(_address(p_parity), UNITS * 4),
                [buf ^ fx.Int32(1)],
                lane == 0,
                u * 4,
            )

        _when(u < M * CB, unit)

    @flyc.kernel(name=moesum_lamport_name(DEST), known_block_size=[256, 1, 1])
    def kernel(
        p_loc: fx.Pointer,
        p_src: fx.Pointer,
        p_out: fx.Pointer,
        p_tab: fx.Pointer,
        p_parity: fx.Pointer,
        p_err: fx.Pointer,
        M: fx.Int32,
        rank: fx.Int32,
        limit: fx.Int32,
    ):
        body(p_loc, p_src, p_out, p_tab, p_parity, p_err, M, rank, limit)

    return launcher(kernel, lambda a: (a["nwg"], 1, 1), (256, 1, 1), extra=("nwg",))


def reduce_flag_name(TOPK, DEST):
    return tp_name("a8w4_moesum" if TOPK else "a8w4", DEST, "_flag")


@functools.cache
def compile_reduce_flag(*, WORLD, H, TOPK, TT, OWNER=OWN_TILE):
    """Launcher (loc, src, out, tab, epoch, err, M, rank, slots, limit, nwg, stream): out = the sum over WORLD (2, 4
    or 8) ranks of their BF16 partials, rounded once, bitwise equal on every rank. TOPK > 0: partial = sum_k
    src[loc[t, k]] (BF16 routes by sorted row, loc int32 [M, TOPK], < 0: none); TOPK == 0: partial = src BF16 [M, H]
    (may be out). H % 512 == 0, TT tokens per tile (1, 2 or 4); tab int64 [3, WORLD] (as int32) landing / inbox /
    flags; epoch int32 [slots], slots >= tiles; err int32 [1]; limit in LIMIT_TICKS; nwg workgroups of 256 threads.
    OWN_HOME ("dp"): out is this rank's [M / WORLD, H]; the owners do not broadcast."""
    assert WORLD in (2, 4, 8), WORLD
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
        tiles, rps, home, _ = _tiles(M, TT, WORLD, OWNER)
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
            return _wave0_wait(poll, limit, err_rsrc, p_err, lane, wave, ERR_REDUCE)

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
                    rows = _token_rows(
                        src_base, loc_rsrc, ok, lane, token, col2, TOPK, ROW
                    )
                    partial = _sum_bf16(rows)
                else:
                    partial = _load_if(src_rsrc, ok, token * ROW + col2, 4)
                items.append((partial, token, col2, ok))
                rocdl.sched_barrier(0)

            def owner_part():
                pending = _peers_pending(own_flags, tile, epoch, lane, rank, WORLD)
                # Only wave 0 knows whether the wait gave up: then thread 0 poisons the AG flags.
                poison = (wait(pending) != 0).select(fx.Int32(POISON), fx.Int32(0))
                for partial, token, col2, ok in items:
                    parts = []
                    for s in range(WORLD):
                        region = (s + (WORLD - 1) - rank) & (WORLD - 1)
                        row = region * rps + base + token
                        got = _load_if(
                            own_inbox, ok & (rank != s), row * ROW + col2, 4, aux=SYS
                        )
                        parts.append(
                            [(rank == s).select(w, g) for w, g in zip(partial, got)]
                        )
                    total = _sum_bf16(parts)
                    row_out = token if AG else token - owner * home
                    _store_if(out_rsrc, total, ok, row_out * ROW + col2)
                    if AG:
                        for p in range(WORLD):
                            _store_if(
                                landing[p],
                                total,
                                ok & (rank != p),
                                token * ROW + col2,
                                SYS,
                            )
                    rocdl.sched_barrier(0)
                _flag_peers(
                    flags,
                    lambda: [(epoch & _EPOCH_BITS) | poison],
                    lambda p: ((tid == 0) & (rank != p)).select(
                        (ag0 + tile) * 4, fx.Int32(_DROP)
                    ),
                )
                _store_if(ep_rsrc, [epoch], tid == 0, tile * 4)

            def peer_part():
                owner_inbox = _rsrc(_pick(inbox_addr, owner), inbox_bytes)
                region = (rank + (WORLD - 1) - owner) & (WORLD - 1)
                for partial, token, col2, ok in items:
                    row = region * rps + base + token
                    _store_if(owner_inbox, partial, ok, row * ROW + col2, SYS)
                _flag_peers(
                    flags,
                    lambda: [epoch],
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
                wait(_ag_pending(own_flags, ag0, tile, want, p_err, lane))
                rows = []
                for j in range(IPW if AG else 0):
                    token, col2, ok = item(t0, j, end)
                    offset = ok.select(token * ROW + col2, fx.Int32(_DROP))
                    rows.append((_load(own_landing, offset, 0, 4, aux=SYS), offset))
                for words, offset in rows:
                    _store(out_rsrc, words, offset)
                _store_if(ep_rsrc, [epoch], tid == 0, tile * 4)

            if OWNER == OWN_TILE:
                owner = _uniform(tile % WORLD)
            _when(owner != rank, copy)

        _loop(first, tiles, nwg, tile_body)
        _loop(first, tiles, nwg, copy_body)

    @flyc.kernel(
        name=reduce_flag_name(TOPK, "dp" if OWNER == OWN_HOME else "ar"),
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

    return launcher(kernel, lambda a: (a["nwg"], 1, 1), (256, 1, 1))


def ag_push(x_rsrc, ids_rsrc, tw_rsrc, inbox, m, rank, lane, wave, H, WIDTH):
    """One workgroup: this rank's m rows (x BF16, ids / tw [m, WIDTH]) into an inbox (a peer's or its own) as
    compile_quant_ag's push writes them (not DIRECT): the bytes of compile_stream_prep at row rank * m + r, then the
    scale, ids and weights."""
    REC = H + AG_META
    MW = 1 + 2 * WIDTH

    def push(q):
        r = q * 4 + wave
        ok = r < m
        g = rank * m + r
        cols = [(c * 1024 + lane * 16, ok) for c in range(H // 1024)]
        raw = []
        for col, live in cols:
            at = r * (2 * H) + col * 2
            raw.append(_load_if(x_rsrc, live, at, 4) + _load_if(x_rsrc, live, at + 16, 4))
        id_word = _load_if(
            ids_rsrc, ok & (lane >= 1) & (lane <= WIDTH), (r * WIDTH + lane - 1) * 4, 1
        )[0]
        tw_word = _load_if(
            tw_rsrc,
            ok & (lane > WIDTH) & (lane < MW),
            (r * WIDTH + lane - (1 + WIDTH)) * 4,
            1,
        )[0]
        values = [_f32_pairs(words) for words in raw]
        peak = _lanes_max(
            _abs_bits_max([v for chunk in values for v in chunk]), (32, 16, 8, 4, 2, 1)
        )
        scale = _row_scale(peak.bitcast(fx.Float32))
        recip = fx.Float32(1.0) / scale
        odd = _ag_scale_odd(scale)
        for (col, live), chunk in zip(cols, values):
            words = _ag_fp8_words(chunk, scale, recip, odd)
            _store_if(inbox, words, live, g * REC + col, SYS)
        meta = (lane == 0).select(
            scale.bitcast(fx.Uint32), (lane <= WIDTH).select(id_word, tw_word)
        )
        _store_if(inbox, [meta], ok & (lane < MW), g * REC + H + lane * 4, SYS)

    _loop(0, (m + 3) // 4, 1, push)


AG_NAME = "a8w4_quant_ag"
AG_NWG_MAX = 256
AG_META = 128  # inbox row: the FP8 row, then the scale, ids and weights (a word each)
AG_WIDTH_MAX = (AG_META // 4 - 1) // 2


def ag_inbox_bytes(H, rows):
    return rows * (H + AG_META)


def ag_flag_words(WORLD):
    return AG_NWG_MAX * WORLD


def ag_grid(m, nwg=AG_NWG_MAX):
    return min(nwg, AG_NWG_MAX, -(-m // 4))


def ag_name(PREQ=False, HEAD=False):
    return AG_NAME + ("_pq" if PREQ else "") + ("_head" if HEAD else "")


def ag_decode_flag0(WORLD):
    # The fused decode entry's flag words (word src: source rank src's rows landed) follow quant_ag's.
    return ag_flag_words(WORLD)


# The stream Gate/Up's fused entry (stream.compile_a8w4_gateup_stream AG): flag words [chunk][source][pusher] after
# the decode entry's, at most 8 chunks of 64 (source, pusher) words.
AG_STREAM_WORDS = 8 * 64


def ag_stream_flag0(WORLD):
    return ag_decode_flag0(WORLD) + WORLD


# The sort fused into the entry (stream.compile_stream_prep ENTRY): route flags R[w][source] after the stream ones,
# then the sorting workgroups' arrival count in the epoch buffer (its own 128-byte line), a generation of SORT_GEN.
def ag_route_flag0(WORLD):
    return ag_stream_flag0(WORLD) + AG_STREAM_WORDS


def ag_entry_flag_words(WORLD):
    return ag_route_flag0(WORLD) + AG_NWG_MAX * WORLD


AG_SDONE = AG_NWG_MAX
AG_EPOCH_WORDS = AG_SDONE + 32
AG_SORT_GEN = 128
AG_SORT_NWG = 64


# From this row scale up the one-correction quotient is exact (checked exhaustively); below it IEEE divisions.
AG_SCALE_MIN = 2.0**-60


def _ag_scale_odd(scale):
    return _ballot_any(
        (scale < AG_SCALE_MIN) | (scale > 3.0e38) | (scale != scale)  # noqa: PLR0124
    )


# Bitwise compile_stream_prep's quantization (correctly rounded quotient, clamp +-240, RNE, -0 -> +0): DP equals AR.
def _ag_fp8_words(values, scale, recip, odd):
    fast = [
        _fp8_word_q(*[_quant_fast(v, scale, recip, 1) for v in values[i : i + 4]])
        for i in range(0, len(values), 4)
    ]
    return _uniform_if(
        odd,
        lambda: [
            _pack_bytes([_fp8_byte(v / scale) for v in values[i : i + 4]])
            for i in range(0, len(values), 4)
        ],
        fast,
    )


def quant_ag_body(*, WORLD, H, WIDTH, DIRECT=False, PREQ=False, HEAD=None, SORT=False):
    """compile_quant_ag's workgroup: body(x, ids, tw, xq, xs, ido, two, tab, epoch, err, m, rank, limit, nwg[, w])
    (w: the push workgroup, default the block id). SORT (DIRECT, no PREQ; stream.compile_stream_prep ENTRY): the rows'
    ids and weights first, written through on every rank and flagged R[w][rank] = this call's epoch on every rank
    (this one too: the same kernel's sorting workgroups wait for them, ag_sort_arrive); the epoch stored back only
    once those workgroups arrived (AG_SORT_GEN on the count at AG_SDONE of epoch [AG_EPOCH_WORDS]), so that they read
    every push workgroup's epoch of this call."""
    assert WORLD in (2, 4, 8), WORLD
    assert H % 1024 == 0, H
    assert 1 <= WIDTH <= AG_WIDTH_MAX, WIDTH
    assert DIRECT or not PREQ
    assert DIRECT or HEAD is None
    assert not SORT or (DIRECT and not PREQ), (SORT, DIRECT, PREQ)
    REC = H + AG_META
    CHUNKS = H // 1024
    SENT = CHUNKS if HEAD is None else HEAD
    assert 0 <= SENT <= CHUNKS, HEAD
    MW = 1 + 2 * WIDTH

    def body(
        p_x,
        p_ids,
        p_tw,
        p_xq,
        p_xs,
        p_ido,
        p_two,
        p_tab,
        p_epoch,
        p_err,
        m,
        rank,
        limit,
        nwg,
        w=None,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        if w is None:
            w = fx.Int32(gpu.block_id("x"))
        M = m * WORLD
        quads = (m + 3) // 4
        tab = _rsrc(_address(p_tab), 2 * WORLD * 8)
        rec_bytes = M * (H + 4 * MW) if DIRECT else M * REC
        flag_bytes = (ag_entry_flag_words(WORLD) if SORT else ag_flag_words(WORLD)) * 4
        peers = [(rank + k) & (WORLD - 1) for k in range(1, WORLD)]
        peer_inbox = [_rsrc(_entry(tab, WORLD, 0, p), rec_bytes) for p in peers]
        peer_flags = [_rsrc(_entry(tab, WORLD, 1, p), flag_bytes) for p in peers]
        own_inbox = _rsrc(_entry(tab, WORLD, 0, rank), rec_bytes)
        own_flags = _rsrc(_entry(tab, WORLD, 1, rank), flag_bytes)
        x_rsrc = _rsrc(_address(p_x), m * (2 * H))
        ids_rsrc = _rsrc(_address(p_ids), m * (WIDTH * 4))
        tw_rsrc = _rsrc(_address(p_tw), m * (WIDTH * 4))
        xq_rsrc = _rsrc(_address(p_xq), M * H)
        xs_rsrc = _rsrc(_address(p_xs), M * 4)
        ido_rsrc = _rsrc(_address(p_ido), M * (WIDTH * 4))
        two_rsrc = _rsrc(_address(p_two), M * (WIDTH * 4))
        ep_rsrc = _rsrc(_address(p_epoch), (AG_EPOCH_WORDS if SORT else AG_NWG_MAX) * 4)
        err_rsrc = _rsrc(_address(p_err), 4)
        epoch = fx.Int32(_uniform(_load(ep_rsrc, w * 4, 0, 1)[0])) + 1
        want = epoch & _EPOCH_BITS

        def columns(ok):
            cols = []
            for c in range(CHUNKS):
                cols.append((c * 1024 + lane * 16, ok))
            return cols

        def store_meta(g, ok, word):
            _store_if(xs_rsrc, [word], ok & (lane == 0), g * 4)
            _store_if(
                ido_rsrc,
                [word],
                ok & (lane >= 1) & (lane <= WIDTH),
                (g * WIDTH + lane - 1) * 4,
            )
            _store_if(
                two_rsrc,
                [word],
                ok & (lane > WIDTH) & (lane < MW),
                (g * WIDTH + lane - (1 + WIDTH)) * 4,
            )

        def route_words(r, ok):
            id_word = _load_if(
                ids_rsrc,
                ok & (lane >= 1) & (lane <= WIDTH),
                (r * WIDTH + lane - 1) * 4,
                1,
            )[0]
            tw_word = _load_if(
                tw_rsrc,
                ok & (lane > WIDTH) & (lane < MW),
                (r * WIDTH + lane - (1 + WIDTH)) * 4,
                1,
            )[0]
            return id_word, tw_word

        def meta_at(g):
            # DIRECT: lane 0's scale, lanes 1 .. 2 WIDTH the ids and weights of row g in the inbox's regions
            xs0 = M * H
            ido0 = xs0 + M * 4 - 4
            two0 = ido0 + M * (WIDTH * 4) - WIDTH * 4
            return (lane == 0).select(
                xs0 + g * 4,
                (lane <= WIDTH).select(ido0, two0) + (g * WIDTH + lane) * 4,
            )

        def push(q):
            r = q * 4 + wave
            ok = r < m
            g = rank * m + r
            cols = columns(ok)
            raw = []
            for c, (col, live) in enumerate(cols):
                if PREQ and c >= SENT:
                    continue
                if PREQ:
                    raw.append(_load_if(xq_rsrc, live, g * H + col, 4))
                else:
                    at = r * (2 * H) + col * 2
                    raw.append(
                        _load_if(x_rsrc, live, at, 4)
                        + _load_if(x_rsrc, live, at + 16, 4)
                    )
            if not SORT:
                id_word, tw_word = route_words(r, ok)
            if PREQ:
                for (col, live), words in zip(cols, raw):
                    for inbox in peer_inbox:
                        _store_if(inbox, words, live, g * H + col, SYS)
                scale_bits = _load_if(xs_rsrc, ok & (lane == 0), g * 4, 1)[0]
            else:
                values = [_f32_pairs(words) for words in raw]
                peak = _lanes_max(
                    _abs_bits_max([v for chunk in values for v in chunk]),
                    (32, 16, 8, 4, 2, 1),
                )
                scale = _row_scale(peak.bitcast(fx.Float32))
                recip = fx.Float32(1.0) / scale
                odd = _ag_scale_odd(scale)
                for c, ((col, live), chunk) in enumerate(zip(cols, values)):
                    words = _ag_fp8_words(chunk, scale, recip, odd)
                    _store_if(xq_rsrc, words, live, g * H + col)
                    for inbox in peer_inbox if c < SENT else []:
                        _store_if(
                            inbox, words, live, g * (H if DIRECT else REC) + col, SYS
                        )
                scale_bits = scale.bitcast(fx.Uint32)
            if SORT:
                # SORT: the ids and weights went out in route()
                meta, meta_ok = scale_bits, ok & (lane == 0)
                store_meta(g, meta_ok, meta)
            else:
                meta = (lane == 0).select(
                    scale_bits, (lane <= WIDTH).select(id_word, tw_word)
                )
                meta_ok = ok & (lane < MW)
                store_meta(g, ok, meta)
            at = meta_at(g) if DIRECT else g * REC + H + lane * 4
            for inbox in peer_inbox:
                _store_if(inbox, [meta], meta_ok, at, SYS)

        def route(q):
            # SORT: the quad's ids and weights, written through to every rank's inbox (this one's too)
            r = q * 4 + wave
            ok = r < m
            id_word, tw_word = route_words(r, ok)
            word = (lane <= WIDTH).select(id_word, tw_word)
            at = meta_at(rank * m + r)
            for inbox in [own_inbox] + peer_inbox:
                _store_if(inbox, [word], ok & (lane >= 1) & (lane < MW), at, SYS)

        def copy(q):
            r = q * 4 + wave
            ok = r < m
            cols = columns(ok)
            rows = []
            for s in peers:
                g = s * m + r
                got = [
                    (
                        _load_if(own_inbox, live, g * REC + col, 4, aux=SYS),
                        live.select(g * H + col, fx.Int32(_DROP)),
                    )
                    for col, live in cols
                ]
                meta = _load_if(
                    own_inbox, ok & (lane < MW), g * REC + H + lane * 4, 1, aux=SYS
                )[0]
                rows.append((g, got, meta))
            for g, got, meta in rows:
                for words, at in got:
                    _store(xq_rsrc, words, at)
                store_meta(g, ok, meta)

        if SORT:
            # Read before R[w][rank] goes out: no sorting workgroup of this call arrives before it.
            base = fx.Int32(_uniform(_load(ep_rsrc, AG_SDONE * 4, 0, 1, aux=SYS)[0]))
            _loop(w, quads, nwg, route)
            routed = (ag_route_flag0(WORLD) + w * WORLD + rank) * 4
            _flag_peers(
                peer_flags + [own_flags],
                lambda: [want],
                lambda p: (tid == 0).select(routed, fx.Int32(_DROP)),
            )
        _loop(w, quads, nwg, push)
        _flag_peers(
            peer_flags,
            lambda: [want],
            lambda p: (tid == 0).select((w * WORLD + rank) * 4, fx.Int32(_DROP)),
        )
        pending = _peers_pending(own_flags, w, want, lane, rank, WORLD)
        _wave0_wait(
            pending, limit, err_rsrc, p_err, lane, wave, ERR_ENTRY, gave_up=False
        )
        if not DIRECT:
            _loop(w, quads, nwg, copy)
        if SORT:

            def unsorted():
                seen = fx.Int32(_uniform(_load(ep_rsrc, AG_SDONE * 4, 0, 1, aux=SYS)[0]))
                return fx.Uint32(seen - base) < fx.Uint32(AG_SORT_GEN)

            _wave0_wait(
                unsorted, limit, err_rsrc, p_err, lane, wave, ERR_ENTRY, gave_up=False
            )
        _store_if(ep_rsrc, [epoch], tid == 0, w * 4)

    return body


def ag_sort_arrive(WORLD, p_tab, p_epoch, p_err, rank, limit, nwg, j, n_sort):
    """A sorting workgroup j of the n_sort (< AG_SORT_GEN) of a quant_ag_body SORT entry (nwg <= AG_SORT_NWG push
    workgroups): wait (wave 0, bounded, ERR_ENTRY) until every push workgroup's routes landed here (R[w][s] at its
    epoch + 1, read now: the push workgroups store it back only after this generation arrived), then arrive once
    (j 0 tops the generation up to AG_SORT_GEN)."""
    tid = fx.Int32(gpu.thread_id("x"))
    lane = tid & 63
    wave = _uniform(tid >> 6)
    tab = _rsrc(_address(p_tab), 2 * WORLD * 8)
    own_flags = _rsrc(_entry(tab, WORLD, 1, rank), ag_entry_flag_words(WORLD) * 4)
    ep_rsrc = _rsrc(_address(p_epoch), AG_EPOCH_WORDS * 4)
    err_rsrc = _rsrc(_address(p_err), 4)
    live = lane < nwg
    want = (fx.Int32(_load_if(ep_rsrc, live, lane * 4, 1, aux=SYS)[0]) + 1) & _EPOCH_BITS
    flags = (ag_route_flag0(WORLD) + lane * WORLD) * 4

    def pending():
        seen = _load_if(own_flags, live, flags, WORLD, aux=SYS)
        late = fx.Int32(seen[0]) != want
        for s in range(1, WORLD):
            late = late | (fx.Int32(seen[s]) != want)
        return _ballot_any(live & late)

    _wave0_wait(pending, limit, err_rsrc, p_err, lane, wave, ERR_ENTRY, gave_up=False)
    step = (j == 0).select(fx.Int32(AG_SORT_GEN + 1) - n_sort, fx.Int32(1))
    _when(
        tid == 0,
        lambda: atomic_add_global_at(_address(p_epoch) + fx.Int64(AG_SDONE * 4), step),
    )


@functools.cache
def compile_quant_ag(*, WORLD, H, WIDTH, DIRECT=False, PREQ=False, HEAD=None):
    """Launcher (x, ids, tw, xq, xs, ido, two, tab, epoch, err, m, rank, limit, nwg, stream): all ranks' m rows of
    x BF16 [m, H], ids int32 / tw f32 [m, WIDTH] -> xq FP8 [WORLD * m, H] (the bytes of compile_stream_prep), xs f32
    [WORLD * m], ido / two [WORLD * m, WIDTH], rank r's rows at r * m. WORLD 2, 4 or 8, H % 1024 == 0,
    WORLD * m * (H + AG_META) < 2**31; tab int64 [2, WORLD] (as int32) inbox / flags, epoch int32 [AG_EPOCH_WORDS],
    nwg = ag_grid(m) (the same on every rank). Reusing the inbox in the next call relies on this call's
    reduce-scatter exit hearing from every peer (m >= 1). DIRECT: the outputs are this rank's inbox
    (Workspace.entry_views), every rank writes its rows there on every rank and nothing is copied; the next call's
    writes then rely on this call's last reads of them coming before its reduce-scatter sends (not so on the decode
    tier). PREQ (DIRECT; kernel ag_name(True)): this rank's rows are in its slot of xq / xs already (the same bytes,
    compile_row_quant_fp8) and only sent; x is not read. HEAD (DIRECT; kernel ag_name(PREQ, True)): only the first
    HEAD 1024-byte chunks of each row go to the peers with the scales, ids and weights (the stream Gate/Up's fused
    entry sends the rest); the whole rows stay in this rank's slot."""
    SENT = H // 1024 if HEAD is None else HEAD
    body = quant_ag_body(WORLD=WORLD, H=H, WIDTH=WIDTH, DIRECT=DIRECT, PREQ=PREQ, HEAD=HEAD)

    @flyc.kernel(name=ag_name(PREQ, SENT < H // 1024), known_block_size=[256, 1, 1])
    def kernel(
        p_x: fx.Pointer,
        p_ids: fx.Pointer,
        p_tw: fx.Pointer,
        p_xq: fx.Pointer,
        p_xs: fx.Pointer,
        p_ido: fx.Pointer,
        p_two: fx.Pointer,
        p_tab: fx.Pointer,
        p_epoch: fx.Pointer,
        p_err: fx.Pointer,
        m: fx.Int32,
        rank: fx.Int32,
        limit: fx.Int32,
        nwg: fx.Int32,
    ):
        body(
            p_x,
            p_ids,
            p_tw,
            p_xq,
            p_xs,
            p_ido,
            p_two,
            p_tab,
            p_epoch,
            p_err,
            m,
            rank,
            limit,
            nwg,
        )

    return launcher(kernel, lambda a: (a["nwg"], 1, 1), (256, 1, 1))
