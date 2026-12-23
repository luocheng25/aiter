# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The SDMA exchange of the main and hybrid paths (``sdma=True``): x rows and GEMM2's
sums cross the links on the copy engines (``sdma.py``) while the GEMMs run,
instead of by the producers' stores and GEMM2's BF16 atomics into other ranks' memory. A
token's x row goes once to every rank that needs it, and its sum over a rank's experts
comes back as one row.

A task's key is its first block's place in its queue, in units of as many blocks as
leave the rank's queues at most MAX_KEYS keys (``_key``): queues run their tasks in key
order. Per destination a rank orders its tokens twice: by the first key that needs the
token (its x row there) and by the last key that adds to it (its sum row there). A call,
after prep and plan:

1. sort: every token's x and sum row on every rank; their counts per key, to the ranks'
   boards.
2. pack: x -> FP8 once per token, into inbox[me] and outbox[q] of every rank q that
   needs it, in key order. Its first workgroups write the packets of queue q: per key
   POLL packed[q][key], COPY its x rows to q's inbox[me], FENCE q's X_FLAG; then per
   key POLL done[key], COPY the sum rows it finished from acc[q] to q's land[me], FENCE
   q's ROW_FLAG.
3. the mega kernel: a producer sends a route's ids, weight and x row (gu); GEMM1 waits
   for the rows of its key (X_FLAG) and reads x at inbox[gu]; GEMM2 adds into acc[source]
   on its own rank and counts its tile in done[key].
4. sum: out[t] = acc[me][t] + the sums the other ranks return + add_in, each token once
   its rows landed (ROW_FLAG), rounded once. Its first workgroup then waits until this
   rank's queues are idle.
5. reset: acc's rows and the counters of the call zeroed, the epoch advanced.

There is no barrier at the end of a call, and none is needed: a rank writes return
packets only after every other rank's sort (SORT_FLAG), so none leaves a call while
another still reads the counts of its prep and plan; a rank writes into another's
receive rows, inbox, land and board only after its own prep saw the other's flag of the
same call, set when the call before was over there; and what the queues read (outbox,
acc, the counters) changes only once they are idle. X_FLAG and ROW_FLAG hold epoch <<
ROW_SHIFT + the rows landed, compared on the wrapping i32 circle; reset rewrites them, so
that a rank that sends nothing for long does not leave one half a circle behind.
"""

from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ..communication_ops_utils import load_i64_global, spin_until_reached_i32
from . import sdma
from .atomic import (
    SPIN_TIMEOUT_ITERS,
    _atomic_add_at,
    _inv_l1,
    _latomic_add,
    _sys_load_at,
    _sys_store_at,
    spin_ge,
)
from .comm import (
    MAX_KEYS,
    PLAN_TOTAL,
    _addr,
    _scan,
    hybrid_split,
    layout,
    queue_place,
)
from .cvt import _quant_fp8
from .hw import _u, kernel_launcher
from .large_m.util import pack_bf16x2_rne
from .mega import OOB_OFFSET, P2P_AUX
from .mem import _load_i32, _rsrc, _rsrc_of, _store, raw_load, raw_store
from .protocol import EP_SIZES

RANKS = max(EP_SIZES)  # what the board and the counters have room for
ROW_SHIFT = 14  # X_FLAG, ROW_FLAG: at most 2^14 rows from a rank
SORT_THREADS = 256  # tokens per workgroup of the sort
RETURN_KEYS = 2  # keys whose sum rows go home in one COPY

# A rank's board, the i32 words the other ranks write, by offset: X_COUNT and ROW_COUNT
# [RANKS][MAX_KEYS], the x rows source s sends for keys <= k and the sum rows it takes back
# for keys <= k; a word per source, 256 bytes apart from the next flag, SORT_FLAG (its
# counts are there: the epoch), X_FLAG and ROW_FLAG (rows landed).
X_COUNT, ROW_COUNT = 0, RANKS * MAX_KEYS
SORT_FLAG = 2 * RANKS * MAX_KEYS
X_FLAG, ROW_FLAG = SORT_FLAG + 64, SORT_FLAG + 128
BOARD_INTS = SORT_FLAG + 192
# Its own counters: EPOCH, the calls done; PACKED [RANKS][MAX_KEYS], x rows packed per
# destination and key; DONE [MAX_KEYS], GEMM2 tiles done per key; the sort's HIST [2 RANKS
# + 2][MAX_KEYS] and SORTED; X_SENT [RANKS][MAX_KEYS], x rows to rank q for keys <= k.
# reset zeroes PACKED up to X_SENT.
EPOCH, PACKED = 0, 64
DONE = PACKED + RANKS * MAX_KEYS
HIST = DONE + MAX_KEYS
SORTED = HIST + (2 * RANKS + 2) * MAX_KEYS
X_SENT = SORTED + 64
COUNTER_INTS = X_SENT + RANKS * MAX_KEYS


def _reached(address, target):
    """Wait until the i32 the copy engines or a peer write at ``address`` reached
    ``target``."""
    spin_until_reached_i32(address, target, system=True, max_iters=SPIN_TIMEOUT_ITERS)


def _word(ptr, index):
    """The i32 ``index`` of a board or of the counters (uncached memory)."""
    return _sys_load_at(_addr(ptr, index))


def _epoch(a):
    """This call's epoch."""
    return _word(a["pCounters"], EPOCH) + 1


def _key(block, starts, at):
    """The key of the task whose first block is ``block`` on the rank whose queues start
    at the blocks ``starts[at]`` .. and end at ``starts[at + 8]``: its place there in
    units of 2^s blocks, for the least s that leaves the longest queue MAX_KEYS keys."""
    longest = (starts[at + 8] + 7) >> 3
    over = (longest - 1) >> (MAX_KEYS.bit_length() - 1)
    shift = fx.Int32(0)
    # up to 1028 blocks a queue (every route of 8 x 16384 tokens, top-8, to one rank)
    for bit in range_constexpr(5):
        shift = shift + (over >= 1 << bit).select(fx.Int32(1), fx.Int32(0))
    return queue_place(block, starts, at) >> shift


def _load_ranks(ptr, tcap, NPES, place):
    """Row ``place`` (wave uniform) of an i32 [tcap][NPES] table, a value per rank."""
    rsrc = _rsrc_of(ptr, tcap * (NPES * 4))
    rows = [
        Vec(raw_load(T.i32x4, rsrc, place * (NPES * 4) + part * 16))
        for part in range(NPES // 4)
    ]
    return [_u(fx.Int32(rows[q // 4][q % 4])) for q in range(NPES)]


def _store_ranks(ptr, tcap, place, values):
    """``values``, one per rank, into row ``place`` (per lane) of such a table."""
    NPES = len(values)
    rsrc = _rsrc_of(ptr, tcap * (NPES * 4))
    for i in range(0, NPES, 4):
        row = Vec.from_elements(values[i : i + 4], fx.Int32).ir_value()
        raw_store(row, rsrc, place * (NPES * 4) + i * 4)


def x_wait_fn(E_LOCAL, NPES):
    """x_wait(a, block): wave 0 of a GEMM1 task whose first block is ``block`` waits for
    its x rows from the other ranks (``a``: the mega kernel's arguments)."""
    PLAN_QSTART = layout(E_LOCAL, NPES)["PLAN_QSTART"]

    @flyc.jit
    def x_wait(a, block):
        me, board = a["me"], a["pBoard"]
        key = _key(block, a["pPlan"], PLAN_QSTART + me * 9)
        epoch = _epoch(a)
        rows = [_word(board, X_COUNT + s * MAX_KEYS + key) for s in range(NPES)]
        for s in range_constexpr(NPES):
            if (me != s) & (rows[s] > 0):
                _reached(_addr(board, X_FLAG + s), (epoch << ROW_SHIFT) + rows[s])
        _inv_l1()

    return x_wait


def tile_done_fn(E_LOCAL, NPES):
    """tile_done(a, tid, block): the end of a GEMM2 tile of the task whose first block is
    ``block``: once its adds landed, one more tile of its key done."""
    PLAN_QSTART = layout(E_LOCAL, NPES)["PLAN_QSTART"]

    @flyc.jit
    def tile_done(a, tid, block):
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        if tid == 0:
            key = _key(block, a["pPlan"], PLAN_QSTART + a["me"] * 9)
            _atomic_add_at(_addr(a["pCounters"], DONE + key), 1, "one-as")

    return tile_done


def _task_first_block(row, base, total, tail_min, main_only):
    """First block of the task that computes receive row ``row`` of an expert of
    ``total`` rows from ``base`` on: of its large_M tasks (``hybrid_split``: the first
    rows, 256 each) the pair's first; ``tail_min`` None: the main path's own block."""
    block = row >> 7
    if tail_min is None:
        return block
    large, _ = hybrid_split(total, tail_min, main_only)
    within = row - base
    return (within < large * 256).select((base >> 7) + 2 * (within >> 8), block)


def compile_sort(E_LOCAL, NPES, *, topk, info_row_bits, tail_min=None):
    """The tokens' order per destination (a workgroup per SORT_THREADS tokens, a token
    per thread): x_row / sum_row [NPES][tcap] (a token's x / sum row at rank q, -1: none;
    at this rank the token itself), pack_order [tcap] (tokens by the first key any
    other rank needs them at) with pack_rows [tcap][NPES] (key << 24 | x row, -1: not
    sent), sum_order [tcap] (by the last key another rank returns them at) with sum_rows
    [tcap][NPES], and the counts per key. route_idx: the routes' infos (the plan's).
    Every workgroup counts its tokens per (table, key) in LDS, takes a range of each
    global count and, once all have, places its tokens at the key's start + its range +
    their rank in it."""
    o = layout(E_LOCAL, NPES)
    PLAN_BASE, PLAN_QSTART = o["PLAN_BASE"], o["PLAN_QSTART"]
    PLAN_WORDS = PLAN_QSTART + NPES * 9
    # The tables: per destination the last key and the first key, the packing order, the
    # summing order.
    FIRST, PACK, SUM, TABLES = NPES, 2 * NPES, 2 * NPES + 1, 2 * NPES + 2
    WORDS = TABLES * MAX_KEYS
    L_HIST, L_OFFSET, L_TOTAL, L_START = (PLAN_WORDS + i * WORDS for i in range(4))
    NT, WAVES = SORT_THREADS, SORT_THREADS // 64
    row_mask = (1 << info_row_bits) - 1

    @fx.struct
    class Shared:
        words: fx.Array[fx.Int32, PLAN_WORDS + 4 * WORDS, 16]

    def load_words(lds, tid, rsrc, words, to):
        """``words`` i32 of ``rsrc`` -> LDS from ``to`` on, dwordx4 per thread."""
        loads = [
            Vec(raw_load(T.i32x4, rsrc, (tid + j * NT) * 16))
            for j in range_constexpr(-(-words // (4 * NT)))
        ]
        for j, value in enumerate(loads):
            for c in range(4):
                store_below(lds, (tid + j * NT) * 4 + c, words, to, value[c])

    @flyc.jit
    def store_below(lds, i, words, to, value):
        if i < words:
            lds[to + i] = value

    def sdma_sort_kernel(
        pRouteIdx: fx.Pointer,
        pPlan: fx.Pointer,
        pXRow: fx.Pointer,
        pSumRow: fx.Pointer,
        pPackOrder: fx.Pointer,
        pPackRows: fx.Pointer,
        pSumOrder: fx.Pointer,
        pSumRows: fx.Pointer,
        pCounters: fx.Pointer,
        pPeerBoard: fx.Pointer,
        num_tokens: fx.Int32,
        me: fx.Int32,
        tcap: fx.Int32,
        main_only: fx.Int32,
        num_groups: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        wg = fx.Int32(fx.block_idx.x)
        lane, wave = tid % 64, _u(tid // 64)
        lds = fx.SharedAllocator().allocate(Shared).peek().words.ptr
        info_rsrc = _rsrc_of(pRouteIdx, num_tokens * (topk * 4))
        token = wg * NT + tid
        mine = token < num_tokens
        infos = [
            mine.select(_load_i32(info_rsrc, (token * topk + j) * 4), fx.Int32(-1))
            for j in range_constexpr(topk)
        ]
        load_words(lds, tid, _rsrc_of(pPlan, PLAN_WORDS * 4), PLAN_WORDS, 0)
        for j in range_constexpr(-(-WORDS // NT)):
            store_below(lds, tid + j * NT, WORDS, L_HIST, fx.Int32(0))
        gpu.barrier()

        # the token's first and last key at every rank
        first = [fx.Int32(MAX_KEYS)] * NPES
        last = [fx.Int32(-1)] * NPES
        for j in range_constexpr(topk):
            routed = infos[j] >= 0
            info = routed.select(infos[j], fx.Int32(0))
            g = info >> info_row_bits
            dest = g // E_LOCAL
            block = _task_first_block(
                info & row_mask,
                lds[PLAN_BASE + g],
                lds[PLAN_TOTAL + g],
                tail_min,
                main_only,
            )
            key = _key(block, lds, PLAN_QSTART + dest * 9)
            for q in range_constexpr(NPES):
                there = routed & (dest == q)
                first[q] = there.select(fx.min(first[q], key), first[q])
                last[q] = there.select(fx.max(last[q], key), last[q])
        sent = [(me != q) & (last[q] >= 0) for q in range(NPES)]
        pack_key, sum_key = fx.Int32(MAX_KEYS - 1), fx.Int32(0)
        for q in range_constexpr(NPES):
            pack_key = sent[q].select(fx.min(pack_key, first[q]), pack_key)
            sum_key = sent[q].select(fx.max(sum_key, last[q]), sum_key)
        keys = [*last, *first, pack_key, sum_key]
        counted = [*sent, *sent, mine, mine]
        ranks = []
        for j in range_constexpr(TABLES):
            rank = fx.Int32(0)
            if counted[j]:
                rank = _latomic_add(lds, L_HIST + j * MAX_KEYS + keys[j], 1)
            ranks.append(rank)
        gpu.barrier()
        for j in range_constexpr(-(-WORDS // NT)):
            i = tid + j * NT
            if i < WORDS:
                count, offset = lds[L_HIST + i], fx.Int32(0)
                if count > 0:
                    offset = _atomic_add_at(_addr(pCounters, HIST + i), count, "one-as")
                _store(lds, L_OFFSET + i, offset)
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        if tid == 0:
            _atomic_add_at(_addr(pCounters, SORTED), 1, "one-as")
        if wave == 0:
            spin_ge(_addr(pCounters, SORTED), num_groups, "one-as")
        gpu.barrier()
        load_words(lds, tid, _rsrc(_addr(pCounters, HIST), WORDS * 4), WORDS, L_TOTAL)
        gpu.barrier()
        # a wave per table: the keys' starts; workgroup 0 posts the counts
        for r in range_constexpr(-(-TABLES // WAVES)):
            table = wave + r * WAVES
            if table < TABLES:
                at = table * MAX_KEYS + lane
                count = lds[L_TOTAL + at]
                upto = _scan(count, lane)
                _store(lds, L_START + at, upto - count)
                q = table % NPES
                if (wg == 0) & (table < 2 * NPES) & (q != me):
                    board = load_i64_global(_addr(pPeerBoard, q, 8))
                    of_x = table >= FIRST
                    to = of_x.select(fx.Int32(X_COUNT), fx.Int32(ROW_COUNT))
                    word = fx.Int64(to + me * MAX_KEYS + lane)
                    _sys_store_at(board + word * 4, upto)
                    if of_x:
                        own = X_SENT + q * MAX_KEYS + lane
                        _sys_store_at(_addr(pCounters, own), upto)
        if wg == 0:
            rocdl.s_waitcnt(vmcnt=0)
            gpu.barrier()
            if (tid < NPES) & (tid != me):
                epoch = _word(pCounters, EPOCH) + 1
                peer = load_i64_global(_addr(pPeerBoard, tid, 8))
                _sys_store_at(peer + fx.Int64(SORT_FLAG + me) * 4, epoch)
        gpu.barrier()
        if mine:
            place = []
            for j in range_constexpr(TABLES):
                i = j * MAX_KEYS + counted[j].select(keys[j], fx.Int32(0))
                place.append(lds[L_START + i] + lds[L_OFFSET + i] + ranks[j])
            none = fx.Int32(-1)
            packs, sums = [], []
            for q in range_constexpr(NPES):
                x_row = sent[q].select(place[FIRST + q], none)
                packs.append(sent[q].select(first[q] << 24 | x_row, none))
                sums.append((me == q).select(token, sent[q].select(place[q], none)))
                _store(pXRow, q * tcap + token, (me == q).select(token, x_row))
                _store(pSumRow, q * tcap + token, sums[q])
            _store_ranks(pPackRows, tcap, place[PACK], packs)
            _store_ranks(pSumRows, tcap, place[SUM], sums)
            _store(pPackOrder, place[PACK], token)
            _store(pSumOrder, place[SUM], token)

    return kernel_launcher(sdma_sort_kernel, threads=NT, grid="num_groups")


def _up(v, lane):
    """The i32 ``v`` of the lane below (lane 0: 0)."""
    below = fx.Int32(fx.gpu.shuffle_idx(v, fx.max(lane - 1, fx.Int32(0)), 64))
    return (lane > 0).select(below, fx.Int32(0))


def _slots(n, lane):
    """Packets per lane -> (byte offset of the lane's slots, slots of the wave)."""
    upto = _scan(n, lane)
    last = fx.gpu.shuffle_idx(upto, fx.Int32(63), 64)
    return (upto - n) * sdma.SLOT, _u(fx.Int32(last))


def _packet_writers(E_LOCAL, NPES, *, H, tail_min):
    """-> (put_x_rows, put_sum_rows, count_tiles). The first two write a wave's queue's
    packets from ``wptr`` on, a lane per key; ``q``: the arguments ``a``, the ``lane``,
    the queue's ``peer`` rank and that rank's ``board``, the call's ``epoch``, the
    queue's ``ring``, ``page`` and ``bell``."""
    o = layout(E_LOCAL, NPES)
    PLAN_BASE, PLAN_QSTART = o["PLAN_BASE"], o["PLAN_QSTART"]
    SLOT = sdma.SLOT
    scale_bytes = H // 128 * 4

    def here(q, name, row_bytes, row):
        """Row ``row`` of the peer's part of this rank's [NPES][tcap] rows."""
        index = fx.Int64(q.peer) * fx.Int64(q.a["tcap"]) + fx.Int64(row)
        return _addr(q.a[name], 0) + index * row_bytes

    def there(q, name, row_bytes, row):
        """Row ``row`` of this rank's part of the peer's (``name``: the peer table)."""
        index = fx.Int64(q.a["me"]) * fx.Int64(q.a["tcap"]) + fx.Int64(row)
        return load_i64_global(_addr(q.a[name], q.peer, 8)) + index * row_bytes

    def landed(q, flag, rows):
        """The FENCE telling the peer that ``rows`` of this rank's rows are there."""
        address = q.board + fx.Int64(flag + q.a["me"]) * 4
        return sdma.fence_packet(address, (q.epoch << ROW_SHIFT) + rows)

    @flyc.jit
    def put_x_rows(q, wptr):
        """-> the write pointer past them."""
        a, lane, ring, page, bell = q.a, q.lane, q.ring, q.page, q.bell
        upto = _word(a["pCounters"], X_SENT + q.peer * MAX_KEYS + lane)
        before = _up(upto, lane)
        rows = upto - before
        num_bytes = fx.Int64(rows) * H
        copies = sdma.copy_packets(num_bytes)
        # POLL, COPY the rows, COPY the scales, FENCE
        below, slots = _slots((rows > 0).select(copies + 3, fx.Int32(0)), lane)
        end = wptr
        if slots > 0:
            start, end = sdma.reserve(ring, wptr, slots, lane)
            at = start + below
            if rows > 0:
                packed = _addr(a["pCounters"], PACKED + q.peer * MAX_KEYS + lane)
                sdma.put_packet(ring, at, sdma.poll_packet(packed, rows))
                src, dst = here(q, "pOutbox", H, before), there(
                    q, "pPeerInbox", H, before
                )
                sdma.put_copies(ring, at + SLOT, src, dst, num_bytes)
                scales = sdma.copy_packet(
                    here(q, "pOutboxScale", scale_bytes, before),
                    there(q, "pPeerInboxScale", scale_bytes, before),
                    rows * scale_bytes,
                )
                tail = at + (1 + copies) * SLOT
                sdma.put_packet(ring, tail, scales)
                sdma.put_packet(ring, tail + SLOT, landed(q, X_FLAG, upto))
            sdma.submit(page, bell, end, lane)
        return end

    @flyc.jit
    def put_sum_rows(q, wptr, tiles, done):
        """``tiles``: the GEMM2 tiles of the lane's key; ``done``: the queue's DONE."""
        a, lane, ring, page, bell = q.a, q.lane, q.ring, q.page, q.bell
        upto = _word(a["pBoard"], ROW_COUNT + q.peer * MAX_KEYS + lane)
        # The rows of RETURN_KEYS keys go after the last one's POLL.
        before = upto
        for _ in range_constexpr(RETURN_KEYS):
            before = _up(before, lane)
        last_key = lane % RETURN_KEYS == RETURN_KEYS - 1
        rows = last_key.select(upto - before, fx.Int32(0))
        num_bytes = fx.Int64(rows) * (2 * H)
        copies = sdma.copy_packets(num_bytes)
        polls = (tiles > 0).select(fx.Int32(1), fx.Int32(0))
        copied = (rows > 0).select(copies + 1, fx.Int32(0))
        below, slots = _slots(polls + copied, lane)
        start, end = sdma.reserve(ring, wptr, slots + 1, lane)
        at = start + below
        if tiles > 0:
            finished = _addr(a["pCounters"], DONE + lane)
            sdma.put_packet(ring, at, sdma.poll_packet(finished, tiles))
        if rows > 0:
            src = here(q, "pAcc", 2 * H, before)
            dst = there(q, "pPeerLand", 2 * H, before)
            sdma.put_copies(ring, at + polls * SLOT, src, dst, num_bytes)
            tail = at + (polls + copies) * SLOT
            sdma.put_packet(ring, tail, landed(q, ROW_FLAG, upto))
        if lane == 0:
            idle = sdma.fence_packet(done, fx.Int32(end))
            sdma.put_packet(ring, start + slots * SLOT, idle)
        sdma.submit(page, bell, end, lane)

    @flyc.jit
    def count_tiles(a, tid, lds):
        """lds[key] = the GEMM2 tiles of this rank's tasks of that key."""
        plan, me = a["pPlan"], a["me"]
        if tid < MAX_KEYS:
            _store(lds, tid, 0)
        gpu.barrier()
        if tid < E_LOCAL:
            g = me * E_LOCAL + tid
            total, block = plan[PLAN_TOTAL + g], plan[PLAN_BASE + g] >> 7
            large, small = (
                (fx.Int32(0), (total + 127) >> 7)
                if tail_min is None
                else hybrid_split(total, tail_min, a["main_only"])
            )
            starts = PLAN_QSTART + me * 9
            for i in range(0, large, 1):
                key = _key(block + 2 * fx.Int32(i), plan, starts)
                _latomic_add(lds, key, H // 256)
            for j in range(0, small, 1):
                key = _key(block + 2 * large + fx.Int32(j), plan, starts)
                _latomic_add(lds, key, H // 256)
        gpu.barrier()

    return put_x_rows, put_sum_rows, count_tiles


def packet_groups(NPES, H):
    """The workgroups of the pack kernel that write packets, a wave per queue (queue k
    goes to rank (me + 1 + k) % NPES)."""
    return -(-(NPES - 1) // (H // 1024))


def compile_pack(E_LOCAL, NPES, *, H, tail_min=None, quant=True):
    """The first ``packet_groups`` workgroups write the queues' packets: the x rows
    first, in a submission of their own (GEMM1's first tasks wait for them), the sum rows
    once every peer's sort is over. Workgroup i after them packs token pack_order[i]: its
    bf16 row (or, ``quant`` False, its FP8 row and scales) -> the FP8 row and scales in
    inbox[me] at the token and in outbox[q] at its x row there, then packed[q][key] += 1.
    One dispatch: the packets need the sort's counts only, so the first rows leave while
    others are packed."""
    WAVES, WRITERS = H // 1024, packet_groups(NPES, H)
    scale_bytes = H // 128 * 4
    put_x_rows, put_sum_rows, count_tiles = _packet_writers(
        E_LOCAL, NPES, H=H, tail_min=tail_min
    )
    assert H % 1024 == 0 and max(E_LOCAL, MAX_KEYS) <= 64 * WAVES

    @fx.struct
    class Shared:
        words: fx.Array[fx.Int32, MAX_KEYS, 16]

    @flyc.jit
    def write_packets(a, lds, wg):
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % 64
        k = wg * WAVES + _u(tid // 64)
        writes = k < NPES - 1  # the waves past the queues only meet the barriers
        k = fx.min(k, fx.Int32(NPES - 2))
        ring, page, bell, done, wptr = sdma.open_queue(_addr(a["pQueues"], 0), k)
        peer = (a["me"] + 1 + k) & (NPES - 1)
        q = SimpleNamespace(
            a=a,
            lane=lane,
            peer=peer,
            board=load_i64_global(_addr(a["pPeerBoard"], peer, 8)),
            epoch=_epoch(a),
            ring=ring,
            page=page,
            bell=bell,
        )
        if writes:
            wptr = put_x_rows(q, wptr)
        count_tiles(a, tid, lds)
        if writes:
            _reached(_addr(a["pBoard"], SORT_FLAG + peer), q.epoch)
            put_sum_rows(q, wptr, lds[lane], done)

    @flyc.jit
    def pack(a, place):
        tid = fx.Int32(fx.thread_idx.x)
        lane, wave = tid % 64, _u(tid // 64)
        me, tcap = a["me"], a["tcap"]
        token = a["pPackOrder"][place]
        cells = _load_ranks(a["pPackRows"], tcap, NPES, place)
        token = _u(token)
        # 16 columns per lane, 8 lanes per 128-column group
        col = wave * 1024 + lane * 16
        group = wave * 8 + lane // 8
        x = _addr(a["pX"], 0)
        if const_expr(quant):
            x_rsrc = _rsrc(x + fx.Int64(token) * (2 * H), 2 * H)
            values = []
            for i in range_constexpr(2):
                half = Vec(raw_load(T.i32x4, x_rsrc, col * 2 + i * 16))
                half = Vec(half.bitcast(fx.BFloat16)).to(fx.Float32)
                values += [half[e] for e in range(8)]
            words, scale = _quant_fp8(values, 8)
            row = Vec.from_elements(words, fx.Int32).ir_value()
            scale = scale.bitcast(fx.Int32)
        else:
            row = raw_load(T.i32x4, _rsrc(x + fx.Int64(token) * H, H), col)
            scales = _addr(a["pXScale"], 0) + fx.Int64(token) * scale_bytes
            scale = _load_i32(_rsrc(scales, scale_bytes), group * 4)

        def put_row(rows, scales, rank, index, ok):
            """The row and its scales -> row ``index`` of ``rank``'s part, if ``ok``."""
            to = fx.Int64(rank) * fx.Int64(tcap) + fx.Int64(index)
            at = ok.select(col, fx.Int32(OOB_OFFSET))
            raw_store(row, _rsrc(_addr(rows, 0) + to * H, H), at, aux=P2P_AUX)
            at = (ok & (lane % 8 == 0)).select(group * 4, fx.Int32(OOB_OFFSET))
            to_rsrc = _rsrc(_addr(scales, 0) + to * scale_bytes, scale_bytes)
            raw_store(scale.ir_value(), to_rsrc, at, aux=P2P_AUX)

        put_row(a["pRecvA"], a["pRecvScale"], me, token, token >= 0)
        packed = []
        for i in range_constexpr(1, NPES):
            q = (me + i) & (NPES - 1)
            cell = fx.Int32(-1)
            for j in range_constexpr(NPES):
                cell = (q == j).select(cells[j], cell)
            ok = cell >= 0
            x_row = ok.select(cell & 0xFFFFFF, fx.Int32(0))
            put_row(a["pOutbox"], a["pOutboxScale"], q, x_row, ok)
            packed.append((ok, PACKED + q * MAX_KEYS + (cell >> 24 & (MAX_KEYS - 1))))
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        for ok, word in packed:
            if ok & (tid == 0):
                _atomic_add_at(_addr(a["pCounters"], word), 1, "one-as")

    pointers = ("pX", "pXScale", "pPackOrder", "pPackRows", "pRecvA", "pRecvScale")
    pointers += ("pOutbox", "pOutboxScale", "pPeerInbox", "pPeerInboxScale", "pAcc")
    pointers += ("pPeerLand", "pBoard", "pPeerBoard", "pCounters", "pPlan", "pQueues")

    def sdma_pack_kernel(**a):
        wg = fx.Int32(fx.block_idx.x)
        lds = fx.SharedAllocator().allocate(Shared).peek().words.ptr
        if wg < WRITERS:
            write_packets(a, lds, wg)
        else:
            pack(a, wg - WRITERS)

    # The packing needs fewer than 64 VGPRs, 8 waves per SIMD; the packets' code would
    # take 80 and leave every workgroup 6.
    attrs = [["amdgpu-waves-per-eu", "8,8"], ["amdgpu-agpr-alloc", "0"]]
    return kernel_launcher(
        sdma_pack_kernel,
        params=[(n, fx.Pointer) for n in pointers]
        + [(n, fx.Int32) for n in ("me", "tcap", "main_only")],
        threads=64 * WAVES,
        attrs={"llvm.passthrough": attrs},
    )


def compile_sum(NPES, *, H):
    """out[t] = acc[me][t] + the landed rows of t + add_in[t] (an i64 address, 0: none;
    LLVM takes a pointer argument for non-null), summed in FP32 and rounded once to BF16:
    ``num_groups`` persistent workgroups take the tokens in sum_order, the order the rows
    land in; then the first one waits until this rank's queues are idle."""
    WAVES = H // 1024
    row_bytes = 2 * H

    @flyc.jit
    def rows_landed(a, epoch, rows):
        for q in range_constexpr(NPES):
            if (a["me"] != q) & (rows[q] >= 0):
                flag = _addr(a["pBoard"], ROW_FLAG + q)
                _reached(flag, (epoch << ROW_SHIFT) + rows[q] + 1)

    def sdma_sum_kernel(**a):
        tid = fx.Int32(fx.thread_idx.x)
        lane, wave = tid % 64, _u(tid // 64)
        me, tcap, num_groups = a["me"], a["tcap"], a["num_groups"]
        epoch = _epoch(a)
        acc, land, add_in = _addr(a["pAcc"], 0), _addr(a["pLand"], 0), a["add_in"]
        # Every load of a token before the first wait, and a lane's 16 B beside its
        # neighbours' (1 KiB a load): with the lane's 32 B in a row instead, both its
        # loads touch every cache line and the sum reads 2.8 rather than 3.9 TB/s
        # (MI300X).
        cols = [wave * 2048 + c * 1024 + lane * 16 for c in range(2)]
        for i in range(fx.Int32(fx.block_idx.x), a["num_tokens"], num_groups):
            place = fx.Int32(i)
            token = a["pSumOrder"][place]
            rows = _load_ranks(a["pSumRows"], tcap, NPES, place)
            token = _u(token)
            if wave == 0:
                rows_landed(a, epoch, rows)
            # No L1 invalidation: a landed row is read once, here, after its flag, and
            # the kernel started with a clean L1.
            gpu.barrier()
            sources = [(add_in + fx.Int64(token) * row_bytes, add_in != 0)]
            for q in range_constexpr(NPES):
                ok = rows[q] >= 0
                row = fx.Int64(q * tcap) + fx.Int64(ok.select(rows[q], fx.Int32(0)))
                sources.append(((me == q).select(acc, land) + row * row_bytes, ok))
            loads = [
                [
                    raw_load(T.i32x4, rsrc, ok.select(col, fx.Int32(OOB_OFFSET)))
                    for rsrc, ok in ((_rsrc(b, row_bytes), ok) for b, ok in sources)
                ]
                for col in cols
            ]
            out = _addr(a["pOut"], 0) + fx.Int64(token) * row_bytes
            for col, values in zip(cols, loads):
                total = [fx.Float32(0.0)] * 8
                for value in values:
                    f = Vec(Vec(value).bitcast(fx.BFloat16)).to(fx.Float32)
                    total = [total[e] + f[e] for e in range(8)]
                words = pack_bf16x2_rne(total[:4]) + pack_bf16x2_rne(total[4:])
                words = Vec.from_elements(words, fx.Int32)
                raw_store(words.ir_value(), _rsrc(out, row_bytes), col)
        # One poller per queue: with every workgroup of the reset (1216) polling its
        # page the copies still running crawled, and calls took 1.3 to 3 times as long
        # (MI300X).
        if fx.Int32(fx.block_idx.x) == 0:
            for r in range_constexpr(packet_groups(NPES, H)):
                k = r * WAVES + wave
                if k < NPES - 1:
                    page = load_i64_global(_addr(a["pQueues"], k * 4 + 1, 8))
                    _reached(page + sdma.DONE, _sys_load_at(page + sdma.WPTR))

    pointers = ("pOut", "pAcc", "pLand", "pSumOrder", "pSumRows", "pBoard", "pQueues")
    return kernel_launcher(
        sdma_sum_kernel,
        params=[(n, fx.Pointer) for n in (*pointers, "pCounters")]
        + [("add_in", fx.Int64)]
        + [(n, fx.Int32) for n in ("num_tokens", "me", "tcap", "num_groups")],
        threads=64 * WAVES,
        grid="num_groups",
    )


def compile_reset(NPES, *, H):
    """The end of a call, this rank's queues idle: ``num_groups`` persistent workgroups
    zero the rows of acc the call used; workgroup 0 zeroes the counters, sets the flags
    the other ranks' queues wrote (the call's last ones landed: a task or a token waited
    for them) to the call's epoch and advances the epochs."""
    WAVES = H // 1024
    row_bytes = 2 * H

    def sdma_reset_kernel(
        pAcc: fx.Pointer,
        pBoard: fx.Pointer,
        pCounters: fx.Pointer,
        pCalls: fx.Pointer,
        num_tokens: fx.Int32,
        me: fx.Int32,
        tcap: fx.Int32,
        num_groups: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        wg = fx.Int32(fx.block_idx.x)
        lane, wave = tid % 64, _u(tid // 64)
        # source s's rows of acc: its sum rows, or this rank's tokens
        ends, total = [], fx.Int32(0)
        for s in range_constexpr(NPES):
            rows = _u(_word(pBoard, ROW_COUNT + (s + 1) * MAX_KEYS - 1))
            total = total + (me == s).select(num_tokens, rows)
            ends.append(total)
        zeros = Vec.filled(4, 0, fx.Int32).ir_value()
        for i in range(wg, total, num_groups):
            n = fx.Int32(i)
            row = n
            for s in range_constexpr(1, NPES):
                row = (n >= ends[s - 1]).select(s * tcap + n - ends[s - 1], row)
            rsrc = _rsrc(_addr(pAcc, 0) + fx.Int64(row) * row_bytes, row_bytes)
            for c in range_constexpr(2):
                raw_store(zeros, rsrc, wave * 2048 + c * 1024 + lane * 16)
        if wg == 0:
            for j in range(PACKED + tid, X_SENT, 64 * WAVES):
                _sys_store_at(_addr(pCounters, fx.Int32(j)), 0)
            epoch = _word(pCounters, EPOCH) + 1
            if (tid < NPES) & (tid != me):
                for flag in range_constexpr(X_FLAG, ROW_FLAG + 1, ROW_FLAG - X_FLAG):
                    _sys_store_at(_addr(pBoard, flag + tid), epoch << ROW_SHIFT)
            if tid == 0:
                _sys_store_at(_addr(pCounters, EPOCH), epoch)
                _store(pCalls, 0, pCalls[0] + 1)

    return kernel_launcher(sdma_reset_kernel, threads=64 * WAVES, grid="num_groups")
