# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Cross-rank kernels (kernels.md 3.1 A, 2.3): the DP entry a8w4_quant_ag (its body also the stream
entry's), and the all-ones sentinel's helpers of the ar stream tier's exit (hsplit.compile_cat_lamport)."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu

from .common import (
    _DROP,
    _EPOCH_BITS,
    ERR_ENTRY,
    SYS,
    WORLDS,
    _abs_bits_max,
    _address,
    _ballot_any,
    _entry,
    _f32_pairs,
    _flag_peers,
    _fp8_byte,
    _fp8_word_q,
    _lanes_max,
    _load,
    _load_if,
    _loop,
    _pack_bytes,
    _peers_pending,
    _quant_fast,
    _row_scale,
    _rsrc,
    _store_if,
    _uniform,
    _uniform_if,
    _wave0_wait,
    launcher,
)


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


def ag_push(x_rsrc, ids_rsrc, tw_rsrc, inbox, m, rank, lane, wave, H, WIDTH):
    """One workgroup: this rank's m rows (x BF16, ids / tw [m, WIDTH]) into an inbox (a peer's or its own) as records
    of H + AG_META bytes (the ag_rs decode entry): the bytes of compile_stream_prep at row rank * m + r,
    then the scale, ids and weights."""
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
AG_WIDTH_MAX = (AG_META // 4 - 1) // 2  # routing columns of a row: 1 + 2 WIDTH words
AG_CHUNK = 1024  # the rows go out in chunks of 64 lanes x 16 bytes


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


# The stream Gate/Up's fused entry (gateup_s HEAD): flag words [chunk][source][pusher] after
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


def quant_ag_body(*, WORLD, H, WIDTH, PREQ=False, HEAD=None, SORT=False):
    """compile_quant_ag's workgroup: body(x, ids, tw, xq, xs, ido, two, tab, epoch, err, m, rank, limit, nwg[, w])
    (w: the push workgroup, default the block id). SORT (no PREQ; entry.compile_entry_sort): the rows' ids and
    weights first, written through on every rank and flagged R[w][rank] = this call's epoch on every rank (this one
    too: the same kernel's sorting workgroups wait for them); the epoch stored back only once those workgroups arrived
    (AG_SORT_GEN on the count at AG_SDONE of epoch [AG_EPOCH_WORDS]), so that they read every push workgroup's epoch
    of this call."""
    assert WORLD in WORLDS, WORLD
    assert H % AG_CHUNK == 0, H
    assert 1 <= WIDTH <= AG_WIDTH_MAX, WIDTH
    assert not SORT or not PREQ, (SORT, PREQ)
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
        rec_bytes = M * (H + 4 * MW)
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
            # lane 0's scale, lanes 1 .. 2 WIDTH the ids and weights of row g in the inbox's regions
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
                            inbox, words, live, g * H + col, SYS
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
            at = meta_at(g)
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
        if SORT:

            def unsorted():
                seen = fx.Int32(_uniform(_load(ep_rsrc, AG_SDONE * 4, 0, 1, aux=SYS)[0]))
                return fx.Uint32(seen - base) < fx.Uint32(AG_SORT_GEN)

            _wave0_wait(
                unsorted, limit, err_rsrc, p_err, lane, wave, ERR_ENTRY, gave_up=False
            )
        _store_if(ep_rsrc, [epoch], tid == 0, w * 4)

    return body


@functools.cache
def compile_quant_ag(*, WORLD, H, WIDTH, PREQ=False, HEAD=None):
    """Launcher (x, ids, tw, xq, xs, ido, two, tab, epoch, err, m, rank, limit, nwg, stream): all ranks' m rows of
    x BF16 [m, H], ids int32 / tw f32 [m, WIDTH] -> xq FP8 [WORLD * m, H] (the bytes of compile_stream_prep), xs f32
    [WORLD * m], ido / two [WORLD * m, WIDTH], rank r's rows at r * m: this rank's inbox (Workspace.entry_views),
    every rank writes its rows there on every rank. WORLD 2, 4 or 8, H % 1024 == 0, WORLD * m * (H + AG_META) <
    2**31; tab int64 [2, WORLD] (as int32) inbox / flags, epoch int32 [AG_EPOCH_WORDS], nwg = ag_grid(m) (the same on
    every rank). The next call's writes rely on this call's last reads of the inbox coming before its reduce-scatter
    sends (m >= 1). PREQ (kernel ag_name(True)): this rank's rows are in its slot of xq / xs already (the same bytes,
    compile_row_quant_fp8) and only sent; x is not read. HEAD (kernel ag_name(PREQ, True)): only the first HEAD
    1024-byte chunks of each row go to the peers with the scales, ids and weights; the whole rows stay in this rank's
    slot."""
    SENT = H // 1024 if HEAD is None else HEAD
    body = quant_ag_body(WORLD=WORLD, H=H, WIDTH=WIDTH, PREQ=PREQ, HEAD=HEAD)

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
