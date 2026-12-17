# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""MegaMoeTPGfx942's dispatch plans (kernels.md 1.4): a model layer's tier table per comm mode (``ModelLayer.ar`` /
``ModelLayer.ag_rs``), checked when ``MODELS`` is built, and ``plan()``: a batch's steps in launch order -- the
executor's launch point, the ``last_path`` label and the planned kernel options of each. Pure: no tensors, no layer
state."""

import dataclasses
import functools

from . import common, cross_rank, decode, down_tp, stream
from .w2h import decode as w2h_decode
from .w2h import down_lm as w2h_down_lm
from .w2h import down_s as w2h_down_s
from .w2h import entry as w2h_entry
from .w2h import gateup_lm as w2h_gateup_lm
from .w2h import gateup_s as w2h_gateup_s
from .w2h import hsplit
from .w2h import spec as w2h_spec
from .w2h import xfer

# The fused shared expert's weight loads non-temporal (SHARED_AUX 2) up to this many shared blocks, else cached.
SHARED_NT_MAX_BLOCKS = 8
# The TP prefill tier, H >= 5120: from XCD_MIN_ROUTES_H5120 routes its Gate/Up's and Down's sorted blocks dealt to the
# XCDs in chunks of that many (XCD_CHUNK); the Gate/Up persistent on few waves (PERSIST, no XCD chunks) from
# GATEUP_FEW_WAVES_MIN_ROUTES routes of GATEUP_FEW_WAVES_MIN_E experts (H a multiple of 512).
GATEUP_XCD_CHUNK_H5120, DOWN_XCD_CHUNK_H5120, XCD_MIN_ROUTES_H5120 = 1, 4, 16384
GATEUP_FEW_WAVES_MIN_E, GATEUP_FEW_WAVES_MIN_ROUTES = 256, 98304


@dataclasses.dataclass(frozen=True)
class R:
    """A table bound in routes per expert: the largest batch whose M * topk routes are at most rows * experts (ag_rs:
    M = world * M_r)."""

    rows: float


@dataclasses.dataclass(frozen=True)
class Decode:
    """A decode-tier row of the TP layout (ar): decode.compile_a8w4_gateup_decode_mixed, then
    compile_down_decode_mixed_tp (the TP-layout w2)."""

    down = "two"  # not a field (plan._premises' kernel set)


@dataclasses.dataclass(frozen=True)
class HDecode:
    """A decode-tier row of the w2h family (ModelLayer.w2h_modes; kernels.md 1.1, 3.2 B): the whole layer in one
    launch on w2h (w2h/decode.compile_decode; ag_rs: the entry fused in). pre (ar): its Down decodes w2h before its
    mid rows arrive (PRE)."""

    pre: bool = False
    down = "w2h"  # not a field (plan._premises' kernel set)


DECODES = (Decode, HDecode)


@dataclasses.dataclass(frozen=True)
class Stream:
    """A stream-tier row of the TP layout (ar): the routes sorted into blocks of `block` rows (16 / 32 / 64), each
    block's expert weights streamed (stream.py). shared: "fused" (the shared expert as blocks of expert E in the routed
    kernels) or "fold" (its GEMM chain on the side stream, one more route of the exit's sum: _SharedFold). down, the
    Down and the exit: "lamport" (moesum_lamport) or "tp" (the streamed Down_tp of the DownTP fields tp, then its
    gather)."""

    block: int
    shared: str = "fused"
    down: str = "lamport"
    tp: tuple = ()


@dataclasses.dataclass(frozen=True)
class HStream:
    """A stream-tier row of the w2h family (ModelLayer.w2h_modes; kernels.md 1.1, 3.2 D, 3.4 C, 3.5 E, F): ag_rs, the
    entry (quant_ag on wgs workgroups) in the deterministic sort's launch, the routes in sorted blocks of `block` rows
    (16 / 32 / 64) with the shared expert's as blocks of expert E, the mid all-gathered by SDMA, the Down H on w2h; ar,
    stream_prep's sort, the Gate/Up's mid rows stored into every rank's landing, the Down H on w2h and the exit's
    concatenation (hsplit.compile_cat_lamport); down_h: its (waves, 16-column blocks a wave, loads in flight); rxcd: the
    routed blocks in XCD chunks of that many sorted blocks (0: none); head (ag_rs): the entry sends only the rows' first
    head 1024-byte chunks, the Gate/Up the rest (None: all)."""

    block: int
    down_h: tuple
    rxcd: int = 0
    head: int | None = None
    wgs: int = 64
    shared = "fused"  # not a field: always the fused shared expert (plan.has_fused)
    down = "w2h"


STREAMS = (Stream, HStream)


@dataclasses.dataclass(frozen=True)
class Prefill:
    """A prefill-tier row of the TP layout (ar): the routes sorted into blocks of 64 rows, prefill.py's Gate/Up, then
    Down_tp of the DownTP fields tp and its gather. shared: "fold" (_SharedFold, its GEMM chain after the sort) or
    "c_s" (that chain's Down as Down_tp's C_s tasks, kernels.md 3.6)."""

    tp: tuple = ()
    shared: str = "fold"
    down = "tp"  # not a field (plan._premises' kernel set)


@dataclasses.dataclass(frozen=True)
class HPrefill:
    """A prefill-tier row of the w2h family (ModelLayer.w2h_modes, ag_rs; kernels.md 1.1, 3.2 G, 3.4 E, 3.5 D): x
    all-gathered by SDMA, the whole shared expert of this rank's rows local on the side stream (its Down once lm_tiles
    completed), the mid all-gathered by SDMA, down_lm's row tiles of 64 x P rows (P 2 / 4); groups: its column groups
    ((CB, blocks), ...) of this rank's H / world columns, a group's push under the next's Down, the last group one block
    (whole rounds where it has the CB of the one before); wgs: quant_ag's workgroups (the entry sends the scales and
    routing)."""

    P: int
    groups: tuple
    wgs: int = 16
    shared = "local"  # not a field: always the local shared expert (plan.first)
    down = "w2h"


PREFILLS = (Prefill, HPrefill)


@dataclasses.dataclass(frozen=True)
class Table:
    """A model layer's tiers in one comm mode. rows: (bound, recipe) pairs by increasing bound, Decode rows, then
    Stream rows, then Prefill rows, a bound being the row's largest batch (ar: M, ag_rs: M_r; an int or R; None, the
    last row's: any batch); a batch takes the first row it fits, past the last one -- chunks (ar) -- equal chunks of at
    most the last bound, each by its rows. graph_hi (ar): inside CUDA graph capture (and prepare()'s warm-up of it) the
    decode rows end at this M."""

    rows: tuple
    graph_hi: int | None = None
    chunks: bool = False


@dataclasses.dataclass(frozen=True)
class Step:
    """A launch point of a plan: the executor's role, its last_path label ("": none) and the planned kernel options
    ((name, value) pairs)."""

    role: str
    label: str = ""
    kw: tuple = ()


@dataclasses.dataclass(frozen=True)
class Plan:
    """A batch's tier ("decode", "stream", "prefill": plan.Decode, Stream, Prefill, the TP layout's; "decode_w2h",
    "stream_w2h", "prefill_w2h": plan.HDecode, plan.HStream (ar: its chunks too), plan.HPrefill, the w2h family's), its
    table row (chunks: the first chunk's) and its steps in launch order."""

    tier: str
    row: object
    steps: tuple

    @property
    def path(self):
        """The labels of the steps: the layer's last_path of the batch."""
        return tuple(s.label for s in self.steps if s.label)


_MIXED = Step("mark", "shared_mixed")  # the decode kernels' shared expert (a route of theirs)
_QUANT = "a8w4_row_quant_fp8"
# _SharedFold's chain on the side stream (after the routed Gate/Up's launch) and the wait for it
_FORK = (Step("fold_fork", "shared_fork"), Step("fold_gateup", "shared_fold_gemm_gateup"),
         Step("fold_mid", "shared_fold_mid"), Step("fold_down", "shared_fold_gemm_down"))
_JOIN = Step("fold_join", "shared_join")
# _SharedLocal's chain (its Down: local_down) and the wait for it
_LOCAL = (Step("local_fork", "shared_local_fork"), Step("local_gateup", "shared_local_gemm_gateup"),
          Step("local_mid", "shared_local_mid"), Step("local_down", "shared_local_gemm_down"))
_LOCAL_JOIN = Step("local_join", "shared_join")


class Cursor:
    """The executor's walk through a plan's steps: next (the next role, None after the last), take(role) the next step
    (AssertionError for another role: the executor out of step with the plan), peek(role) the next one of that role
    (not taken: its options read ahead of its launch), done() whether all were taken."""

    __slots__ = ("i", "plan")

    def __init__(self, plan):
        self.plan, self.i = plan, 0

    @property
    def next(self):
        steps = self.plan.steps
        return steps[self.i].role if self.i < len(steps) else None

    def take(self, role):
        steps, i = self.plan.steps, self.i
        assert i < len(steps) and steps[i].role == role, (role, i, self.plan)
        self.i = i + 1
        return steps[i]

    def peek(self, role):
        steps, i = self.plan.steps, self.i
        while steps[i].role != role:
            i += 1
        return steps[i]

    def done(self):
        return self.i == len(self.plan.steps)


def bound(b, model, mode):
    """A table bound in its unit (ar: M, ag_rs: M_r): an int as is, an R as its largest batch."""
    if not isinstance(b, R):
        return b
    return _bound(b, model.world if mode == "ag_rs" else 1, model.topk, model.experts)


@functools.cache
def _bound(b, unit, topk, experts):
    n = 0
    while (n + 1) * unit * topk <= b.rows * experts:
        n += 1
    return n


def _end(model, mode, ok):
    # The largest batch's M (ag_rs: world * M_r) of the rows ok takes of the mode's table (0: none).
    t = getattr(model, mode)
    ends = [bound(b, model, mode) for b, row in t.rows if ok(row)] if t is not None else []
    return (model.world if mode == "ag_rs" else 1) * max(ends, default=0)


def decode_end(model, mode):
    """The largest decode batch's M (ag_rs: world * M_r; 0: no decode tier)."""
    return _end(model, mode, lambda row: isinstance(row, DECODES))


def stream_end(model, mode):
    """The largest stream batch's M (ag_rs: world * M_r; 0: none); with the table's chunks, a chunk's at most."""
    return _end(model, mode, lambda row: isinstance(row, STREAMS))


def lamport_end(model):
    """The largest batch's M of a model layer's moesum_lamport rows (both comm modes; 0: none)."""
    return max(_end(model, mode, lambda row: isinstance(row, Stream) and row.down == "lamport") for mode in model.modes)


def has_fused(model, mode=None):
    """Whether a model layer's tables (mode given: that comm mode's) have stream rows with the fused shared expert
    (set_weights' shared_stream: its instance of that mode's)."""
    modes = model.modes if mode is None else (mode,)
    rows = [row for m in modes for _, row in getattr(model, m).rows]
    return any(isinstance(row, STREAMS) and row.shared == "fused" for row in rows)


def first(model, mode, shared):
    """The smallest batch's M (ag_rs: world * M_r) of the mode's table rows with that shared expert (None: none)."""
    last = 0
    for b, row in getattr(model, mode).rows:
        if getattr(row, "shared", None) == shared:
            return (model.world if mode == "ag_rs" else 1) * (last + 1)
        last = bound(b, model, mode)
    return None


def graph_window(model, mode):
    """(lo, hi): the batches lo < M <= hi whose plan depends on CUDA graph capture, an ar table's decode rows past its
    graph_hi ((0, 0): none)."""
    t = getattr(model, mode)
    return (0, 0) if t.graph_hi is None else (t.graph_hi, decode_end(model, mode))


def plan(model, mode, M, *, graph, mlt):
    """The Plan of an M-row batch (ag_rs: M = world * M_r) of a layer of ``model`` (a row of MODELS) in comm mode
    ``mode``: graph, inside CUDA graph capture or prepare()'s warm-up of it; mlt, the layer's max_local_tokens (no
    row depends on it: a batch past the rows' chunks is past the last bound, so within world x mlt)."""
    t = getattr(model, mode)
    row = _row(model, mode, M // model.world if mode == "ag_rs" else M, graph)
    if isinstance(row, Decode):
        return Plan("decode", row, _decode_steps())
    if isinstance(row, HDecode):
        name, kw = w2h_decode.NAME_AR if mode == "ar" else w2h_decode.NAME, (("PRE", True),) if row.pre else ()
        return Plan("decode_w2h", row, (Step("decode", name, kw), _MIXED))
    if isinstance(row, HStream):
        return Plan("stream_w2h", row, _hstream_ar_steps(row, 0, M) if mode == "ar" else _hstream_steps(M, row))
    if isinstance(row, HPrefill):
        return Plan("prefill_w2h", row, _hprefill_steps(row))
    if isinstance(row, Prefill):
        return Plan("prefill", row, _prefill_steps(model, M, row))
    if row is not None:
        return Plan("stream", row, _stream_steps(model, M, row))
    cap = bound(t.rows[-1][0], model, mode)  # chunks: equal chunks of at most the last row's batch
    size = -(-M // -(-M // cap))
    parts = [(lo, min(M, lo + size)) for lo in range(0, M, size)]
    rows = [_row(model, mode, hi - lo, False) for lo, hi in parts]
    steps = (s for (lo, hi), r in zip(parts, rows) for s in _hstream_ar_steps(r, lo, hi))
    return Plan("stream_w2h", rows[0], tuple(steps))


def _row(model, mode, n, graph):
    # The first row n fits (inside capture past graph_hi, not a Decode one), else None (past the chunks' last row).
    t = getattr(model, mode)
    capture = graph and t.graph_hi is not None and n > t.graph_hi
    for b, row in t.rows:
        if (b is None or n <= bound(b, model, mode)) and not (capture and isinstance(row, DECODES)):
            return row
    return None


def _decode_steps():
    return Step("gateup_decode", "a8w4_gateup_decode"), Step("down_decode", decode.DOWN_NAME), _MIXED


def _aux(M, block, fused):
    # SHARED_AUX of the stream kernels: few shared blocks stream their weights like the routed ones (non-temporal).
    return 2 if fused and -(-M // block) <= SHARED_NT_MAX_BLOCKS else 0


def _stream_steps(model, M, row):
    # prep's options: BM, FUSED (the shared expert's blocks), DET; the Gate/Up's: aux
    B, fused = row.block, row.shared == "fused"
    sh, prep = "_sh" * fused, (("BM", B), ("FUSED", fused), ("DET", False))
    gate = Step("gateup_stream", f"a8w4_gateup_stream_bm{B}{sh}", (("aux", _aux(M, B, fused)),))
    fork, join = ((), ()) if fused else (_FORK, (_JOIN,))
    steps = (Step("prep", "a8w4_stream_prep", prep), gate, *fork, Step("row_quant", "a8w4_row_quant_fp8"))
    if row.down == "tp":  # the fold's rows before the Down_tp that reads them
        spec = _down_tp(model, row.tp)
        down = Step("down_tp", spec.down_name("stream", B) + sh, (("TP", spec),))
        return (*steps, *join, down, Step("gather", spec.gather_name()))
    out = Step("moesum", cross_rank.MOESUM_LAMPORT_NAME)
    return (*steps, Step("down_stream", f"a8w4_down_stream_bm{B}{sh}"), *join, out)


def _hstream_steps(M, row):
    # The w2h family's stream tier (Executor._stream): the entry's WGS / HEAD with the deterministic sort's BM in one
    # launch, gateup_s's HEAD / RXCD / AUX (the send inside), down_s's DOWN_H / RXCD / AUX, the route sums, push, Y.
    B, head, aux = row.block, row.head, _aux(M, row.block, True)
    return (
        Step("entry_sort", w2h_entry.kernel_name(head), (("WGS", row.wgs), ("HEAD", head), ("BM", B))),
        Step("gateup_s", w2h_gateup_s.kernel_name(B, head), (("HEAD", head), ("RXCD", row.rxcd), ("AUX", aux))),
        Step("down_s", w2h_down_s.kernel_name(B), (("DOWN_H", row.down_h), ("RXCD", row.rxcd), ("AUX", aux))),
        Step("route_sum", hsplit.ROUTE_SUM_NAME + "_s"),
        Step("push", xfer.PUSH_NAME),
        Step("y", hsplit.Y_NAME + "_s"),
    )


def _hstream_ar_steps(row, lo, hi):
    # The w2h family's ar stream tier (Executor._stream_ar), a chunk: rows lo..hi of the batch; stream_prep's BM (the
    # shared expert's blocks first), gateup_s's RXCD / AUX, down_s's DOWN_H / RXCD / AUX, the exit.
    B, aux = row.block, _aux(hi - lo, row.block, True)
    return (
        Step("chunk", "", (("rows", (lo, hi)),)),
        Step("prep", "a8w4_stream_prep", (("BM", B), ("FUSED", True), ("DET", False))),
        Step("gateup_s", w2h_gateup_s.kernel_name(B, MODE="ar"), (("RXCD", row.rxcd), ("AUX", aux))),
        Step("down_s", w2h_down_s.kernel_name(B, "ar"), (("DOWN_H", row.down_h), ("RXCD", row.rxcd), ("AUX", aux))),
        Step("cat", hsplit.CAT_NAME),
    )


def _down_tp(model, tp):
    # The DownTP of a row's tp fields.
    return down_tp.DownTP(WORLD=model.world, H=model.hidden, TOPK=model.topk + 1, **dict(tp))


def _prefill_steps(model, M, row):
    # The shared expert's chain after the sort (c_s without the Down); the sort; the Gate/Up's XCD_CHUNK / PERSIST, row
    # quant, the Down_tp's XCD_CHUNK / TP / SHARED_C (c_s) and its gather.
    sc = row.shared == "c_s"
    steps = [Step("prep", "a8w4_stream_prep", (("BM", 64), ("FUSED", False), ("DET", False)))]
    routes, wide = M * model.topk, model.hidden >= 5120
    xcd = wide and routes >= XCD_MIN_ROUTES_H5120
    persist = wide and model.hidden % 512 == 0 and model.experts >= GATEUP_FEW_WAVES_MIN_E
    persist = persist and routes >= GATEUP_FEW_WAVES_MIN_ROUTES
    gate = (("XCD_CHUNK", 0 if persist else GATEUP_XCD_CHUNK_H5120 * xcd), ("PERSIST", int(persist)))
    spec = _down_tp(model, row.tp)
    down = (("XCD_CHUNK", DOWN_XCD_CHUNK_H5120 * xcd), ("TP", spec), ("SHARED_C", sc))
    steps += _FORK[1 : 3 + (not sc)]
    steps += [Step("gateup_prefill", "a8w4_gateup_prefill_bm64_bn128_tk128", gate), Step("row_quant", _QUANT)]
    steps += [Step("down_prefill", spec.down_name("prefill", 64) + "_sc" * sc, down)]
    return (*steps, Step("gather", spec.gather_name()))


def _hprefill_steps(row):
    # The w2h family's prefill (Executor._prefill): its entry (own_quant, x_order, x_send, quant_ag's WGS), the shared
    # chain, the deterministic sort, send, gateup_lm, lm_tiles' P; per column group down_lm's CB / CB0 / NCB / WHOLE
    # (the last two groups: "extra", "trim"), its route sums and push; Y.
    steps = [Step("own_quant", _QUANT), Step("x_order", xfer.XORDER_NAME), Step("x_send", xfer.XSEND_NAME)]
    steps += [Step("quant_ag", cross_rank.ag_name(True, True), (("WGS", row.wgs),)), *_LOCAL[:3]]
    steps += [Step("prep_count", "a8w4_stream_sort_det_count")]
    steps += [Step("prep", "a8w4_stream_sort_det", (("BM", 64), ("FUSED", False), ("DET", True)))]
    steps += [Step("send", xfer.SEND_NAME), Step("gateup_lm", w2h_gateup_lm.NAME)]
    steps += [Step("lm_tiles", hsplit.LM_TILES_NAME, (("P", row.P),)), Step("local_after", "shared_local_after")]
    steps += [_LOCAL[3]]
    col0, n = 0, len(row.groups)
    same = row.groups[-2][0] == row.groups[-1][0]  # whole rounds: the last group's block of the CB before it
    for gi, (cb, ncb) in enumerate(row.groups):
        whole = same * ("extra" * (gi == n - 2) + "trim" * (gi == n - 1))
        kw = (("CB", cb), ("CB0", col0 // cb), ("NCB", ncb), ("WHOLE", whole))
        steps += [Step("down_lm", w2h_down_lm.kernel_name(row.P, cb, col0 // cb, ncb), kw)]
        steps += [Step("route_sum", f"{hsplit.ROUTE_SUM_NAME}_wt_rs_c{col0}")]
        steps += [Step("push", xfer.PUSH_NAME + f"_g{gi}" * (gi > 0))]
        col0 += cb * ncb
    return (*steps, _LOCAL_JOIN, Step("y", hsplit.Y_NAME), Step("mark", "hsplit_y"))


def _hprefill_rules(model, mode, row):
    groups, hn = row.groups, model.hidden // model.world
    starts = [sum(cb * n for cb, n in groups[:i]) for i in range(len(groups))]
    blocks = all(cb in w2h_spec.CB_CHOICES and n > 0 and at % cb == 0 for (cb, n), at in zip(groups, starts))
    whole = len(groups) > 1 and groups[-1][1] == 1
    return (
        (mode == "ag_rs" and mode in model.w2h_modes, "HPrefill on the ag_rs table of a ModelLayer.w2h_modes mode"),
        (row.P in (2, 4) and row.wgs > 0, "HPrefill: P 2 / 4, wgs"),
        (blocks and len(groups) <= xfer.PUSH_GROUPS and sum(cb * n for cb, n in groups) == hn and whole,
         "HPrefill's column groups: H / world in (CB 128 / 256, blocks), 2 .. xfer.PUSH_GROUPS, the last one block"),
    )


def _hdecode_rules(model, mode, row):
    return (
        (mode in model.w2h_modes, f"HDecode on the {mode} table of a ModelLayer.w2h_modes mode"),
        (not row.pre or mode == "ar", "HDecode's pre on ar only"),
    )


def _hstream_rules(model, mode, row):
    waves, blocks, la = row.down_h if len(row.down_h) == 3 else (0, 0, 0)
    hn, chunks = model.hidden // model.world, model.hidden // cross_rank.AG_CHUNK
    lds = w2h_down_s.lds_bytes(_spec(model), row.block, mode)
    return (
        (mode in model.w2h_modes, "HStream on the ag_rs table of a ModelLayer.w2h_modes mode (or the ar one)"),
        (row.block in (16, 32, 64) and row.rxcd >= 0 and row.wgs > 0, "HStream: block 16 / 32 / 64, rxcd, wgs"),
        (waves in (4, 8) and blocks % 2 == 0 < blocks and la > 0 and hn % (16 * blocks * waves) == 0,
         "HStream's down_h: 4 / 8 waves of an even number of 16-column blocks dividing H / world, loads in flight"),
        (row.head is None or 0 <= row.head < chunks, "HStream's head: fewer 1024-byte chunks than H has"),
        (row.head is None or mode == "ag_rs", "HStream's head on ag_rs (the entry's) only"),
        (lds <= common.LDS_BYTES, "HStream: a block's landing rows in LDS"),
    )


def _spec(model):
    # The w2h family's Spec of a model layer's shape (its kernels' constants; no device fields).
    return w2h_spec.Spec(W=model.world, H=model.hidden, I=model.inter, E=model.experts, TOPK=model.topk)


def _tp_rows(model, mode):
    # TP-layout rows: on ar tables only (the TP layout has no ag_rs tiers), never on a layer whose w2 is only w2h.
    return (mode == "ar" and not model.w2h, "TP-layout rows (Decode, Stream, Prefill) on ar tables, not ModelLayer.w2h")


def _decode_rules(model, mode, row):
    return (_tp_rows(model, mode),)


def _stream_rules(model, mode, row):
    return (
        _tp_rows(model, mode),
        (row.block in (16, 32, 64) and row.shared in ("fused", "fold"), "block 16 / 32 / 64, shared fused / fold"),
        (row.down in ("lamport", "tp"), "down one of ('lamport', 'tp')"),
        (bool(row.tp) == (row.down == "tp"), "tp (tp)"),
    )


def _prefill_rules(model, mode, row):
    return (
        _tp_rows(model, mode),
        (bool(row.tp), "tp (tp)"),
        (row.shared in ("fold", "c_s"), "shared fold / c_s"),
    )


def _premises(model):
    # The premises of the kernels the tables' rows take, (ok, premise) pairs (the kernels assert them too); check()
    # lists the unmet ones once the tables keep their contracts.
    rows = [row for mode in model.modes for _, row in getattr(model, mode).rows]
    used = {row.down for row in rows}
    hpre = any(isinstance(row, HPrefill) for row in rows)
    hdec = any(isinstance(row, HDecode) for row in rows)
    hstream = any(isinstance(row, HStream) for row in rows)
    hstream_ar = "ar" in model.modes and any(isinstance(row, HStream) for _, row in model.ar.rows)
    W, H, I, ag_rs = model.world, model.hidden, model.inter, "ag_rs" in model.modes
    cols = model.topk + 1  # the routing columns: topk, then the shared expert's
    return (
        (model.act in common.ACTS, f"act one of common.ACTS {tuple(common.ACTS)}"),
        (W in common.WORLDS, f"world one of common.WORLDS {common.WORLDS}"),
        (H % stream.PREP_CHUNK == 0, f"H a multiple of stream.PREP_CHUNK ({stream.PREP_CHUNK})"),
        (not ag_rs or cols <= cross_rank.AG_WIDTH_MAX,
         f"ag_rs: at most cross_rank.AG_WIDTH_MAX ({cross_rank.AG_WIDTH_MAX}) routing columns"),
        (not ag_rs or H % cross_rank.AG_CHUNK == 0,
         f"ag_rs: H a multiple of cross_rank.AG_CHUNK ({cross_rank.AG_CHUNK})"),
        ("two" not in used or cols <= decode.MIXED_COLS_MAX,
         f"two: at most decode.MIXED_COLS_MAX ({decode.MIXED_COLS_MAX}) routing columns"),
        ("tp" not in used or W in down_tp.WORLDS, f"tp: world one of down_tp.WORLDS {down_tp.WORLDS}"),
        *(w2h_spec.premises(W, H, I, model.experts, hpre) if model.w2h_modes else ()),
        *(w2h_decode.premises(W, H, I, cols) if hdec else ()),
        *(w2h_spec.stream_premises(W, H, I) if hstream else ()),
        *(w2h_spec.ar_premises(W, H) if hstream_ar else ()),
    )


def check(model):
    """Raise ValueError where a model layer's tables break their contracts, else where its shape breaks premises of the
    kernels its tables take (listing them; ModelLayer, so on building MODELS)."""
    if not set(model.w2h_modes) <= set(model.modes):
        raise ValueError(f"{model.name}: w2h_modes {model.w2h_modes} among its comm modes {model.modes}")
    for mode in ("ar", "ag_rs"):
        t = getattr(model, mode)
        if (t is None) == (mode in model.modes):
            raise ValueError(f"{model.name}: a table for each of the comm modes {model.modes}, {mode}: {t}")
        if t is None:
            continue
        unit, last, kinds = (model.world if mode == "ag_rs" else 1), 0, (DECODES, STREAMS, PREFILLS)
        for i, (b, row) in enumerate(t.rows):
            hi, kind = bound(b, model, mode), next((k for k in kinds if isinstance(row, k)), None)
            end = b is None and i == len(t.rows) - 1 and kind is PREFILLS
            if kind is None or not (isinstance(hi, int) and hi > last or end):
                rule = "Decode rows by increasing bound, then Stream rows, then Prefill rows (the last bound: None)"
                raise ValueError(f"{model.name} {mode}: row {(b, row)}: {rule}")
            kinds = kinds[kinds.index(kind) :]
            rule_of = {Decode: _decode_rules, HDecode: _hdecode_rules, Stream: _stream_rules, HStream: _hstream_rules,
                       Prefill: _prefill_rules, HPrefill: _hprefill_rules}[type(row)]
            rules = rule_of(model, mode, row)
            if kind is DECODES:
                rules = ((unit * hi <= decode.MAX_M, f"at most decode.MAX_M ({decode.MAX_M}) rows"), *rules)
            for ok, rule in rules:
                if not ok:
                    raise ValueError(f"{model.name} {mode}: row {(b, row)}: {rule}")
            last = hi
        if t.graph_hi is not None and not (mode == "ar" and 0 < t.graph_hi < decode_end(model, mode)):
            raise ValueError(f"{model.name} {mode}: graph_hi {t.graph_hi} within an ar table's decode rows")
        if t.chunks and not (mode == "ar" and isinstance(row, HStream)):
            raise ValueError(f"{model.name} {mode}: chunks past an ar table's last row, an HStream one")
        if t.chunks == (b is None):
            raise ValueError(f"{model.name} {mode}: past the last row chunks, else the last row's bound None")
    unmet = [premise for ok, premise in _premises(model) if not ok]
    if unmet:
        raise ValueError(f"{model.name} {model.shape}: the kernels of its tables need {'; '.join(unmet)}")
