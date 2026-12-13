# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""H-split Down helpers (kernels.md 3.5 E): lm_tiles, the row tiles of down_lm from the sort (on the device, no host
sync); route_sum, this rank's route sums of its H slice for the other ranks' tokens (X); compile_y, the home output
of this rank's tokens: its own route sums, then what the other ranks pushed (Y); compile_cat_lamport, the ar stream
H-split's exit a8w4_hsplit_cat_lamport (kernels.md 3.5 E3)."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu, rocdl

from ..communication_ops_utils import atomic_add_global_at
from . import midag
from .common import (
    _DROP,
    _EPOCH_BITS,
    ERR_ENTRY,
    ERR_SUM,
    SYS,
    _address,
    _ballot_any,
    _bf16_pair,
    _bpermute,
    _keep,
    _load,
    _load_if,
    _loop,
    _pack64,
    _perm,
    _pick,
    _report_timeout,
    _rsrc,
    _s_load,
    _spin,
    _store,
    _store_if,
    _uniform,
    _when,
    launcher,
)
from .cross_rank import _canonical, _missing
from .stream import AR_SENTINEL, _lds_base, _lds_put, _lds_word

ROWS = 64  # rows of a sorted block
LM_TILES_NAME = "a8w4_lm_tiles"
ROUTE_SUM_NAME = "a8w4_route_sum_h"
Y_NAME = "a8w4_hsplit_y"
CAT_NAME = "a8w4_hsplit_cat_lamport"
CAT_UNIT_COLS = 256  # an exit unit: one token's 256 columns of a rank's H / WORLD, 4 BF16 (8 bytes) a lane
CAT_UNIT_BYTES = 2 * CAT_UNIT_COLS


def cat_inbox_words(UNITS, WORLD):
    """int32 words of compile_cat_lamport's inbox: [2 parities, WORLD sources, UNITS units of CAT_UNIT_BYTES]."""
    return 2 * WORLD * UNITS * (CAT_UNIT_BYTES // 4)


@functools.cache
def compile_lm_tiles(*, E, P=4):
    """Launcher (sorted_expert_ids, num_valid, tiles, n_tiles, stream), one workgroup of 256 threads: every expert's
    consecutive 64-row sorted blocks (ceil(num_valid / 64) blocks, experts ascending) P at a time, in block order:
    tiles int32 [i] = first block | blocks << 24, n_tiles int32 [1] their count."""
    EPT = -(-E // 256)
    ES = 256 * EPT
    FIRST, LAST, BEFORE, WTOT, DUMMY = 0, ES, 2 * ES, 3 * ES, 3 * ES + 4

    def body(p_se, p_nv, p_tiles, p_nt):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        lds = _lds_base((3 * ES + 8) * 4)
        nv = _uniform(fx.Int32(_load(_rsrc(_address(p_nv), 4), 0, 0, 1)[0]))
        nb = (nv + (ROWS - 1)) // ROWS
        se = _rsrc(_address(p_se), (nb + 1) * 4)
        for k in range(EPT):
            _lds_put(lds + (FIRST + tid * EPT + k) * 4, 0)
            _lds_put(lds + (LAST + tid * EPT + k) * 4, -1)
        gpu.barrier()

        # An expert's first / last block: the block whose neighbour belongs to another expert (one writer each).
        def bounds(b):
            e = fx.Int32(_load(se, b * 4, 0, 1)[0])
            prev = fx.Int32(_load_if(se, b > 0, (b - 1) * 4, 1)[0])
            nxt = fx.Int32(_load_if(se, b + 1 < nb, (b + 1) * 4, 1)[0])
            head = (b == 0) | (prev != e)
            tail = (b + 1 == nb) | (nxt != e)
            _lds_put(lds + head.select(FIRST + e, DUMMY) * 4, b)
            _lds_put(lds + tail.select(LAST + e, DUMMY) * 4, b)

        _loop(tid, nb, 256, bounds)
        gpu.barrier()
        tiles = []
        for k in range(EPT):
            e = tid * EPT + k
            n = _lds_word(lds + (LAST + e) * 4) - _lds_word(lds + (FIRST + e) * 4) + 1
            tiles.append((n + (P - 1)) // P)
        local = tiles[0]
        for t in tiles[1:]:
            local = local + t
        incl = local
        for d in (1, 2, 4, 8, 16, 32):
            other = _bpermute(((lane - d) & 63) * 4, incl)
            incl = incl + (lane >= d).select(other, fx.Int32(0))
        _lds_put(lds + (lane == 63).select(WTOT + wave, DUMMY) * 4, incl)
        gpu.barrier()
        totals = [_lds_word(lds + (WTOT + w) * 4) for w in range(4)]
        before = incl - local
        for w in range(3):
            before = before + (wave > w).select(totals[w], fx.Int32(0))
        for k in range(EPT):
            _lds_put(lds + (BEFORE + tid * EPT + k) * 4, before)
            before = before + tiles[k]
        gpu.barrier()
        out = _rsrc(_address(p_tiles), nb * 4)

        def place(b):
            e = fx.Int32(_load(se, b * 4, 0, 1)[0])
            pos = b - _lds_word(lds + (FIRST + e) * 4)
            n = _lds_word(lds + (LAST + e) * 4) - _lds_word(lds + (FIRST + e) * 4) + 1
            left = n - pos
            word = b | ((left < P).select(left, fx.Int32(P)) << 24)
            at = _lds_word(lds + (BEFORE + e) * 4) + pos // P
            _store_if(out, [fx.Uint32(word)], pos % P == 0, at * 4)

        _loop(tid, nb, 256, place)
        total = totals[0] + totals[1] + totals[2] + totals[3]
        _store_if(_rsrc(_address(p_nt), 4), [fx.Uint32(total)], tid == 0, fx.Int32(0))

    @flyc.kernel(name=LM_TILES_NAME, known_block_size=[256, 1, 1])
    def kernel(p_se: fx.Pointer, p_nv: fx.Pointer, p_tiles: fx.Pointer, p_nt: fx.Pointer):
        body(p_se, p_nv, p_tiles, p_nt)

    return launcher(kernel, lambda a: (1, 1, 1), (256, 1, 1))


def _rne_words(acc):
    # 8 f32 -> 4 words of BF16 pairs, round to nearest even (finite values)
    words = []
    for j in range(4):
        lo = acc[2 * j].bitcast(fx.Uint32)
        hi = acc[2 * j + 1].bitcast(fx.Uint32)
        lo = lo + fx.Uint32(0x7FFF) + ((lo >> 16) & fx.Uint32(1))
        hi = hi + fx.Uint32(0x7FFF) + ((hi >> 16) & fx.Uint32(1))
        words.append(_perm(hi, lo, 0x07060302))
    return words


def _add_bf16(a, b):
    # BF16 pairs a + b (4 words each): f32 sums rounded to nearest even
    acc = []
    for j in range(4):
        x, y = fx.Uint32(a[j]), fx.Uint32(b[j])
        acc.append((x << 16).bitcast(fx.Float32) + (y << 16).bitcast(fx.Float32))
        acc.append((x & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32) + (y & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32))
    return _rne_words(acc)


def _route_words(routes, loc, ms, tw, t, c, *, TOPK, COLS, NP, COL0, RS, TW=True):
    # token t's route sum of 8 columns COL0 + 8 c ..: slots s < TOPK in order, f32 acc += BF16 x weight -> 4 BF16 words
    # (TW False: the routes carry their weights already)
    acc = [fx.Float32(0.0)] * 8
    for s in range(TOPK):
        r = fx.Int32(_load(loc, (t * COLS + s) * 4, 0, 1)[0])
        w = _load(tw, (t * COLS + s) * 4, 0, 1)[0].bitcast(fx.Float32) if TW else None
        if RS:
            w = w * _load_if(ms, r >= 0, r * 4, 1)[0].bitcast(fx.Float32)
        v = _load_if(routes, r >= 0, r * (NP * 2) + COL0 * 2 + c * 16, 4)
        for j in range(4):
            lo, hi = (v[j] << 16).bitcast(fx.Float32), (v[j] & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32)
            acc[2 * j] = acc[2 * j] + (lo if w is None else lo * w)
            acc[2 * j + 1] = acc[2 * j + 1] + (hi if w is None else hi * w)
    return _rne_words(acc)


def _route_rsrcs(p_r, p_loc, p_ms, p_tw, M, COLS):
    return (_rsrc(_address(p_r), fx.Int32(_DROP - 0x100)), _rsrc(_address(p_loc), M * (COLS * 4)),
            _rsrc(_address(p_ms), fx.Int32(_DROP - 0x100)), _rsrc(_address(p_tw), M * (COLS * 4)))


@functools.cache
def compile_route_sum(*, N, TOPK, COLS, WGS=1216, WORLD=4, PITCH=0, COL0=0, RS=True, TW=True):
    """Launcher (routes, loc, rscale, tw, out, M, rank, stream): the H-split's X for columns COL0 .. COL0 + N - 1 of
    routes (BF16 [rows, PITCH or N] by sorted row, down_lm's; loc int32 [M, COLS], < 0: none) and the other ranks'
    tokens (t // (M / WORLD) != rank): token t's sum over the routed slots s < TOPK of routes[loc[t, s]] x
    rscale[loc[t, s]] (f32 [rows] by sorted row, the row's last quarter scale) x tw[t, s] (f32 sums in slot order,
    rounded to nearest even BF16), 16-byte pieces over WGS workgroups of 256 threads, into out BF16 [M, N] (written
    through: the push's source; rank's own block untouched, compile_y sums those). RS False: rscale not read, as if
    all ones (down_lm G128's routes are scaled already); TW False (RS False): tw not read, as if all ones (the stream
    tier's routes carry their weights)."""
    assert N % 8 == 0 and (TW or not RS), (N, TW, RS)
    CH = N // 8
    NP = PITCH or N

    name = ROUTE_SUM_NAME + ("_wt_rs" if TW else "_s") + (f"_c{COL0}" if PITCH else "")

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(p_r: fx.Pointer, p_loc: fx.Pointer, p_ms: fx.Pointer, p_tw: fx.Pointer, p_out: fx.Pointer,
               M: fx.Int32, rank: fx.Int32):
        g = fx.Int32(gpu.block_id("x")) * 256 + fx.Int32(gpu.thread_id("x"))
        rs = _route_rsrcs(p_r, p_loc, p_ms, p_tw, M, COLS)
        out = _rsrc(_address(p_out), M * (N * 2))
        m = M // WORLD

        def piece(i):
            t = i // CH
            c = i - t * CH
            t = t + (t >= rank * m).select(m, fx.Int32(0))
            words = _route_words(*rs, t, c, TOPK=TOPK, COLS=COLS, NP=NP, COL0=COL0, RS=RS, TW=TW)
            _store(out, words, t * (N * 2) + c * 16, SYS)

        _loop(g, (M - m) * CH, WGS * 256, piece)

    return launcher(kernel, lambda a: (WGS, 1, 1), (256, 1, 1))


@functools.cache
def compile_y(*, WORLD, NP, STRIDE, GROUPS, TOPK, COLS, RS=True, WGS=1216, TW=True, SH=True):
    """Launcher (land, shared, home, flags, epoch, err, routes, loc, rscale, tw, M, rank, limit, stream): the H-split's
    home output of rank's tokens (home, shared BF16 [M / WORLD, WORLD NP]; f32 adds rounded to nearest even), one
    launch after the last push, WGS workgroups of 256 threads: first rank's own NP columns, home[t, rank NP + c] =
    the route sum of global token rank M / WORLD + t (compile_route_sum's, PITCH NP, from column 0) + shared[t, the
    same]; then per column group of GROUPS ((COL0, COLS, OFF, AT) each, in order) wave 0 of every workgroup waits
    until every other rank's flags[AT + src] is this call's epoch (compile_ag_wait's, at most limit, then ERR_ENTRY in
    err) and the workgroup adds what they pushed (compile_push's landing: rank q's block [M / WORLD, COLS] BF16 at
    land + q STRIDE + OFF): home[t, q NP + COL0 + c] = land block q [t, c] + shared[t, q NP + COL0 + c]. TW: as
    compile_route_sum's; SH False: no shared rows (not read; the stream tier's shared expert is a route)."""
    assert WORLD & (WORLD - 1) == 0 and NP % 8 == 0 and all(n % 8 == 0 for _, n, _, _ in GROUPS), (WORLD, GROUPS)
    assert TW or not RS, (TW, RS)
    CHO = NP // 8

    @flyc.kernel(name=Y_NAME + ("" if SH else "_s"), known_block_size=[256, 1, 1])
    def kernel(p_land: fx.Pointer, p_sh: fx.Pointer, p_home: fx.Pointer, p_flags: fx.Pointer, p_epoch: fx.Pointer,
               p_err: fx.Pointer, p_r: fx.Pointer, p_loc: fx.Pointer, p_ms: fx.Pointer, p_tw: fx.Pointer,
               M: fx.Int32, rank: fx.Int32, limit: fx.Int32):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        g = fx.Int32(gpu.block_id("x")) * 256 + tid
        m = M // WORLD
        land = _rsrc(_address(p_land), fx.Int32(WORLD * STRIDE))
        sh = _rsrc(_address(p_sh), m * (WORLD * NP * 2))
        home = _rsrc(_address(p_home), m * (WORLD * NP * 2))
        rs = _route_rsrcs(p_r, p_loc, p_ms, p_tw, M, COLS)

        def own(i):
            t = i // CHO
            c = i - t * CHO
            words = _route_words(*rs, rank * m + t, c, TOPK=TOPK, COLS=COLS, NP=NP, COL0=0, RS=RS, TW=TW)
            hoff = t * (WORLD * NP * 2) + rank * (NP * 2) + c * 16
            _store(home, _add_bf16(words, _load(sh, hoff, 0, 4)) if SH else words, hoff)

        _loop(g, m * CHO, WGS * 256, own)
        flags = _rsrc(_address(p_flags), midag.FLAG_WORDS * 4)
        want = midag._epoch(p_epoch)
        peer = (lane < WORLD) & (lane != rank)
        for col0, cols, off, at in GROUPS:
            CH = cols // 8

            def pending(at=at):
                seen = fx.Int32(_load_if(flags, peer, (at + lane) * 4, 1, aux=SYS)[0])
                return _ballot_any(peer & (((seen - want) & _EPOCH_BITS) > (_EPOCH_BITS >> 1)))

            def wait(pending=pending):
                _report_timeout(_spin(pending, limit) & (lane == 0), p_err, ERR_ENTRY)

            _when(wave == 0, wait)
            gpu.barrier()

            def piece(i, col0=col0, off=off, CH=CH):
                k = i // (m * CH)  # the k-th other rank
                j = i - k * (m * CH)
                q = (rank + 1 + k) & (WORLD - 1)
                t = j // CH
                c = j - t * CH
                v = _load(land, q * STRIDE + off + j * 16, 0, 4, aux=SYS)
                hoff = t * (WORLD * NP * 2) + (q * NP + col0) * 2 + c * 16
                _store(home, _add_bf16(v, _load(sh, hoff, 0, 4)) if SH else v, hoff)

            _loop(g, (WORLD - 1) * m * CH, WGS * 256, piece)

    return launcher(kernel, lambda a: (WGS, 1, 1), (256, 1, 1))


@functools.cache
def compile_cat_lamport(*, WORLD, NP, COLS, UNITS, ROWB):
    """Launcher (loc, routes, out, tab, parity, err, M, rank, limit, land, lpar, slot, stream): the ar stream
    H-split's exit (kernels.md 3.5 E3), out BF16 [M, WORLD NP] on every rank: columns q NP .. q NP + NP - 1 of token t
    rank q's route sum over the slots s < COLS of routes_q[loc[t, s]] (routes BF16 [rows, NP] by sorted row, loc int32
    [M, COLS], < 0: none; f32 adds in slot order, rounded to nearest even once). A wave a unit (token t, CAT_UNIT_COLS
    columns of this rank's NP): its sum (0xFFFF halves -> 0x7FFF: never the sentinel) -> out and every peer's inbox
    slot (parity[u], rank, unit) with system scope; token t's rows of every slot of the landing's parity lpar[0] (uint8
    [2 parities, WORLD slots of slot bytes], ROWB-byte rows at t COLS ..: compile_a8w4_gateup_stream QPUSH's, this
    rank's Down H done with them) back to AR_SENTINEL; then every peer's piece of the unit from this rank's inbox -> out
    (at most limit -- none once err is set --, then ERR_SUM in err), those slots back to the sentinel (all ones), the
    unit's parity flipped. The workgroup arriving last at lpar[1] flips lpar[0] and zeroes lpar[1]. tab int64 [WORLD]
    (as int32): every rank's inbox (cat_inbox_words, all ones when allocated); parity int32 [UNITS], lpar int32 [2]
    (zero when allocated); M NP / CAT_UNIT_COLS <= UNITS."""
    assert WORLD in (2, 4, 8) and NP % CAT_UNIT_COLS == 0 and 0 < COLS <= 64 and ROWB % 16 == 0, (WORLD, NP, COLS)
    CU = NP // CAT_UNIT_COLS
    INBOX = cat_inbox_words(UNITS, WORLD) * 4
    ROW = WORLD * NP * 2
    PIECES = COLS * ROWB // 16  # a token's 16-byte pieces of a landing slot
    ONES = [fx.Uint32(0xFFFFFFFF)] * 2
    SENT = [fx.Uint32(AR_SENTINEL)] * 4

    def unit(u, lane, M, rank, limit, land, slot, p_loc, p_src, p_out, p_tab, p_parity, p_err):
        t = u // CU
        c = u - t * CU
        col = c * CAT_UNIT_COLS + lane * 4
        state = [_s_load(p_parity, u), _s_load(p_err, 0)]
        for q in range(0, 2 * WORLD, 4):
            row = _s_load(p_tab, q, count=4)
            state += [fx.Int32(row[i]) for i in range(4)]
        loc_rsrc = _rsrc(_address(p_loc), M * (COLS * 4))
        locs = fx.Int32(_load_if(loc_rsrc, lane < COLS, t * (COLS * 4) + lane * 4, 1)[0])
        src = _rsrc(_address(p_src), fx.Int32(_DROP - 0x100))
        rows = []
        for s in range(COLS):
            r = fx.Int32(rocdl.readlane(fx.Int32.ir_type, locs.ir_value(), fx.Int32(s).ir_value()))
            rows.append(_load_if(src, r >= 0, r * (NP * 2) + col * 2, 2))
        _keep(state)
        acc = None
        for words in rows:
            vals = []
            for w in words:
                vals += [(w << 16).bitcast(fx.Float32), (w & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32)]
            acc = vals if acc is None else [a + b for a, b in zip(acc, vals)]
        sent = _canonical([_bf16_pair(acc[0], acc[1]), _bf16_pair(acc[2], acc[3])])
        buf, err = state[0], state[1]
        bases = [_pack64(fx.Uint32(state[2 + 2 * i]), fx.Uint32(state[3 + 2 * i])) for i in range(WORLD)]
        out = _rsrc(_address(p_out), M * ROW)
        _store(out, sent, t * ROW + (rank * NP + col) * 2)
        own = _rsrc(_pick(bases, rank), INBOX)
        peers = [(rank + k) & (WORLD - 1) for k in range(1, WORLD)]

        def at(s):
            return ((buf * WORLD + s) * UNITS + u) * CAT_UNIT_BYTES + lane * 8

        for p in peers:
            _store(_rsrc(_pick(bases, p), INBOX), sent, at(rank), SYS)
        for q in range(WORLD):
            for i in range(-(-PIECES // (CU * 64))):
                k = c * 64 + lane + i * (CU * 64)
                _store_if(land, SENT, k < PIECES, q * slot + t * (COLS * ROWB) + k * 16, SYS)

        def poll():
            words, miss = [], None
            for s in peers:
                got = _load(own, at(s), 0, 2, aux=SYS)
                words += got
                m = _missing(got)
                miss = m if miss is None else miss | m
            return _ballot_any(miss), words

        late, words = _spin(poll, (err != fx.Int32(0)).select(fx.Int32(0), limit), carry=2 * (WORLD - 1),
                            cast=fx.Uint32)
        for k, s in enumerate(peers):
            _store(out, words[2 * k : 2 * k + 2], t * ROW + (s * NP + col) * 2)
            _store(own, ONES, at(s), SYS)
        _report_timeout(late & (lane == 0), p_err, ERR_SUM)
        _store_if(_rsrc(_address(p_parity), UNITS * 4), [buf ^ fx.Int32(1)], lane == 0, u * 4)

    @flyc.kernel(name=CAT_NAME, known_block_size=[256, 1, 1])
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
        p_land: fx.Pointer,
        p_lpar: fx.Pointer,
        slot: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        u = _uniform(fx.Int32(gpu.block_id("x")) * 4 + (tid >> 6))
        par = fx.Int32(_s_load(p_lpar, 0))
        land = _rsrc(_address(p_land) + fx.Int64(par) * fx.Int64(slot * WORLD), slot * WORLD)
        args = (p_loc, p_src, p_out, p_tab, p_parity, p_err)
        _when(u < M * CU, lambda: unit(u, lane, M, rank, limit, land, slot, *args))
        # Every workgroup read lpar[0] before it arrives: the last one may flip it.
        gpu.barrier()

        def arrive():
            old = fx.Int32(atomic_add_global_at(_address(p_lpar) + fx.Int64(4), 1))
            flip = [fx.Uint32(par ^ fx.Int32(1)), fx.Uint32(0)]
            _when(old == (M * CU + 3) // 4 - 1, lambda: _store(_rsrc(_address(p_lpar), 8), flip, fx.Int32(0), SYS))

        _when(tid == 0, arrive)

    return launcher(kernel, lambda a: ((a["M"] * CU + 3) // 4, 1, 1), (256, 1, 1))
