# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Route sum and cross-rank sum in one kernel (a8w4_route_sum_tp[_rs]), data-as-flag protocol.
Design: kernels.md, 3.5 B (route sum + cross-rank sum) and 2.4 (cross-rank sync)."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import gpu, rocdl

from .common_tp import (
    _DROP,
    DESTS,
    ERR_SUM,
    SYS,
    _address,
    _ballot_any,
    _home,
    _keep,
    _load,
    _pack64,
    _pick,
    _report_timeout,
    _route_row,
    _rsrc,
    _s_load,
    _spin,
    _store,
    _sum_bf16,
    _uniform,
    _when,
    tp_name,
)

ERR_TIMEOUT = ERR_SUM
SENTINEL = -1  # 0xFFFFFFFF: two sentinel half-words
_UNIT_BYTES = 64 * 16


def inbox_words(UNITS, WORLD):
    return 2 * WORLD * UNITS * (_UNIT_BYTES // 4)


def landing_words(UNITS):
    return 2 * UNITS * (_UNIT_BYTES // 4)


def route_sum_name(DEST):
    return tp_name("a8w4_route_sum_tp", DEST)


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
def compile_sum_tp(*, WORLD, H, TOPK, UNITS, DEST):
    """Launcher (loc, src, out, tab, parity, err, M, rank, limit, nwg, stream): out = the sum over WORLD (2 or 4)
    ranks of their BF16 route sums sum_k src[loc[t, k]] (loc int32 [M, TOPK], < 0: no route), rounded once.
    H % 512 == 0; out BF16 [M, H] ("dp": this rank's [M / WORLD, H]); tab int64 [2, WORLD] (as int32) inbox / landing
    addresses; parity int32 [UNITS] (zeroed once); err int32 [1]; limit in LIMIT_TICKS; nwg = ceil(M * H / 2048).
    Each rank owns a unit per call (ar: M * H >= 512 * WORLD); M * H <= 512 * UNITS."""
    assert WORLD in (2, 4), WORLD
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
            mine = fx.Int32(
                _load(
                    _rsrc(_address(p_loc), M * (TOPK * 4)),
                    (lane < TOPK).select(t * (TOPK * 4) + lane * 4, fx.Int32(_DROP)),
                    0,
                    1,
                )[0]
            )
            rows = []
            for k in range(TOPK):
                loc = fx.Int32(
                    rocdl.readlane(
                        fx.Int32.ir_type, mine.ir_value(), fx.Int32(k).ir_value()
                    )
                )
                rows.append(_route_row(src_base, loc, None, col2, ROW))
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
                        got = _load(
                            own_inbox,
                            (rank != s).select(slot(s), fx.Int32(_DROP)),
                            0,
                            4,
                            aux=SYS,
                        )
                        words += got
                        m = _missing(got)
                        miss = m if miss is None else miss | m
                    return _ballot_any(miss), words

                late, words = _spin(poll, wait_limit, carry=4 * WORLD, cast=fx.Uint32)
                for s in range(WORLD):
                    _store(
                        own_inbox,
                        ONES,
                        (rank != s).select(slot(s), fx.Int32(_DROP)),
                        SYS,
                    )
                _report_timeout(late & (lane == 0), p_err, ERR_TIMEOUT)
                return [
                    [(rank == s).select(w, g) for w, g in zip(sent, words[4 * s :])]
                    for s in range(WORLD)
                ]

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
                        _store(
                            landing[p],
                            total,
                            (rank != p).select(at, fx.Int32(_DROP)),
                            SYS,
                        )

                def as_peer():
                    _store(
                        _rsrc(_pick(bases[:WORLD], owner), INBOX), sent, slot(rank), SYS
                    )

                    def poll():
                        got = _load(own_landing, at, 0, 4, aux=SYS)
                        return _ballot_any(_missing(got)), got

                    late, got = _spin(poll, wait_limit, carry=4, cast=fx.Uint32)
                    _store(own_landing, ONES, at, SYS)
                    _store(out, got, t * ROW + col2)
                    _report_timeout(late & (lane == 0), p_err, ERR_TIMEOUT)

                _when(owner == rank, as_owner)
                _when(owner != rank, as_peer)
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
                    _store(
                        _rsrc(_pick(bases[:WORLD], owner), INBOX), sent, slot(rank), SYS
                    )

                _when(owner == rank, as_owner)
                _when(owner != rank, as_peer)
            _store(
                _rsrc(_address(p_parity), UNITS * 4),
                [buf ^ fx.Int32(1)],
                (lane == 0).select(u * 4, fx.Int32(_DROP)),
            )

        _when(u < M * CB, unit)

    @flyc.kernel(name=route_sum_name(DEST), known_block_size=[256, 1, 1])
    def a8w4_sum_tp(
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

    @flyc.jit
    def launch(
        p_loc: fx.Pointer,
        p_src: fx.Pointer,
        p_out: fx.Pointer,
        p_tab: fx.Pointer,
        p_parity: fx.Pointer,
        p_err: fx.Pointer,
        M: fx.Int32,
        rank: fx.Int32,
        limit: fx.Int32,
        nwg: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        a8w4_sum_tp(p_loc, p_src, p_out, p_tab, p_parity, p_err, M, rank, limit).launch(
            grid=(nwg, 1, 1), block=(256, 1, 1), stream=stream
        )

    return launch
