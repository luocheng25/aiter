# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""H-split Down helpers (kernels.md 3.5 E): lm_tiles, the row tiles of down_lm from the sort (on the device, no host
sync); route_sum, this rank's route sum of its H slice for every token (X); compile_y, the home output of the route
sums the other ranks pushed (Y)."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu

from .common import (
    _DROP,
    SYS,
    _address,
    _bpermute,
    _load,
    _load_if,
    _loop,
    _perm,
    _rsrc,
    _store,
    _store_if,
    _uniform,
    launcher,
)
from .stream import _lds_base, _lds_put, _lds_word

ROWS = 64  # rows of a sorted block
LM_TILES_NAME = "a8w4_lm_tiles"
ROUTE_SUM_NAME = "a8w4_route_sum_h"
Y_NAME = "a8w4_hsplit_y"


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


@functools.cache
def compile_route_sum(*, N, TOPK, COLS, WGS=1216, WORLD=4, PITCH=0, COL0=0):
    """Launcher (routes, loc, rscale, tw, out, shared, home, M, rank, stream): the H-split's X for columns COL0 ..
    COL0 + N - 1 of routes (BF16 [rows, PITCH or N] by sorted row, down_lm's; loc int32 [M, COLS], < 0: none):
    token t's sum over the routed slots s < TOPK of routes[loc[t, s]] x rscale[loc[t, s]] (f32 [rows] by sorted row,
    the row's last quarter scale) x tw[t, s] (f32 sums, rounded to nearest BF16), 16-byte pieces over WGS workgroups
    of 256 threads, into out BF16 [M, N] (written through: the push's source), but rank's own tokens (t // (M / WORLD)
    = rank) into home BF16 [M / WORLD, WORLD NP] (NP = PITCH or N): home[t - rank M / WORLD, rank NP + COL0 + c] =
    their BF16 sum + shared[the same] (shared BF16 like home; f32 add, rounded to nearest even: torch.add's)."""
    assert N % 8 == 0, N
    CH = N // 8
    NP = PITCH or N

    def body(p_r, p_loc, p_ms, p_tw, p_out, M, rank, p_sh, p_home):
        tid = fx.Int32(gpu.thread_id("x"))
        g = fx.Int32(gpu.block_id("x")) * 256 + tid
        routes = _rsrc(_address(p_r), fx.Int32(_DROP - 0x100))
        loc = _rsrc(_address(p_loc), M * (COLS * 4))
        ms = _rsrc(_address(p_ms), fx.Int32(_DROP - 0x100))
        tw = _rsrc(_address(p_tw), M * (COLS * 4))

        def piece(i):
            t = i // CH
            c = i - (i // CH) * CH
            acc = [fx.Float32(0.0)] * 8
            for s in range(TOPK):
                r = fx.Int32(_load(loc, (t * COLS + s) * 4, 0, 1)[0])
                w = _load(tw, (t * COLS + s) * 4, 0, 1)[0].bitcast(fx.Float32)
                w = w * _load_if(ms, r >= 0, r * 4, 1)[0].bitcast(fx.Float32)
                v = _load_if(routes, r >= 0, r * (NP * 2) + COL0 * 2 + c * 16, 4)
                for j in range(4):
                    acc[2 * j] = acc[2 * j] + (v[j] << 16).bitcast(fx.Float32) * w
                    acc[2 * j + 1] = acc[2 * j + 1] + (v[j] & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32) * w
            words = _rne_words(acc)
            m = M // WORLD
            own = (t >= rank * m) & (t < rank * m + m)
            hoff = (t - rank * m) * (WORLD * NP * 2) + (rank * NP + COL0) * 2 + c * 16
            sh = _load_if(_rsrc(_address(p_sh), m * (WORLD * NP * 2)), own, hoff, 4)
            _store_if(_rsrc(_address(p_out), M * (N * 2)), words, ~own, t * (N * 2) + c * 16, SYS)
            _store_if(_rsrc(_address(p_home), m * (WORLD * NP * 2)), _add_bf16(words, sh), own, hoff)

        _loop(g, M * CH, WGS * 256, piece)

    name = ROUTE_SUM_NAME + "_wt_rs" + (f"_c{COL0}" if PITCH else "") + "_sh"

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(p_r: fx.Pointer, p_loc: fx.Pointer, p_ms: fx.Pointer, p_tw: fx.Pointer, p_out: fx.Pointer,
               p_sh: fx.Pointer, p_home: fx.Pointer, M: fx.Int32, rank: fx.Int32):
        body(p_r, p_loc, p_ms, p_tw, p_out, M, rank, p_sh, p_home)

    return launcher(kernel, lambda a: (WGS, 1, 1), (256, 1, 1))


@functools.cache
def compile_y(*, WORLD, NP, COLS, COL0, STRIDE, OFF, WGS=304):
    """Launcher (land, shared, home, M, rank, stream): the H-split's home output of one column group from the other
    ranks' route sums of this rank's tokens (compile_push's landing: rank q's block [M / WORLD, COLS] BF16 at land +
    q STRIDE + OFF, landed): home[t, q NP + COL0 + c] = land block q [t, c] + shared[t, q NP + COL0 + c] for every
    other rank q (home, shared BF16 [M / WORLD, WORLD NP]; f32 add, rounded to nearest even: torch.add's)."""
    assert COLS % 8 == 0 and WORLD & (WORLD - 1) == 0, (COLS, WORLD)
    CH = COLS // 8

    @flyc.kernel(name=Y_NAME + f"_c{COL0}", known_block_size=[256, 1, 1])
    def kernel(p_land: fx.Pointer, p_sh: fx.Pointer, p_home: fx.Pointer, M: fx.Int32, rank: fx.Int32):
        g = fx.Int32(gpu.block_id("x")) * 256 + fx.Int32(gpu.thread_id("x"))
        m = M // WORLD
        land = _rsrc(_address(p_land), fx.Int32(WORLD * STRIDE))
        sh = _rsrc(_address(p_sh), m * (WORLD * NP * 2))
        home = _rsrc(_address(p_home), m * (WORLD * NP * 2))

        def piece(i):
            k = i // (m * CH)  # the k-th other rank
            j = i - k * (m * CH)
            q = (rank + 1 + k) & (WORLD - 1)
            t = j // CH
            c = j - t * CH
            v = _load(land, q * STRIDE + OFF + j * 16, 0, 4, aux=SYS)
            hoff = t * (WORLD * NP * 2) + (q * NP + COL0) * 2 + c * 16
            _store(home, _add_bf16(v, _load(sh, hoff, 0, 4)), hoff)

        _loop(g, (WORLD - 1) * m * CH, WGS * 256, piece)

    return launcher(kernel, lambda a: (WGS, 1, 1), (256, 1, 1))
