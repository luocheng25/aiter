# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""MegaMoeTPGfx942's dispatch plans (kernels.md 1.4): a model layer's tier table per comm mode (``ModelLayer.ar`` /
``ModelLayer.ag_rs``), checked when ``MODELS`` is built, and ``plan()``: a batch's steps in launch order -- the
executor's launch point, the ``last_path`` label and the planned kernel options of each. Pure: no tensors, no layer
state."""

import dataclasses
import functools

from . import cross_rank, decode, down_tp, hsplit, midag, stream

# The fused shared expert's weight loads non-temporal (SHARED_AUX 2) up to this many shared blocks, else cached.
SHARED_NT_MAX_BLOCKS = 8


@dataclasses.dataclass(frozen=True)
class R:
    """A table bound in routes per expert: the largest batch whose M * topk routes are at most rows * experts (ag_rs:
    M = world * M_r)."""

    rows: float


@dataclasses.dataclass(frozen=True)
class Decode:
    """A decode-tier row. kernel "two": decode.compile_a8w4_gateup_decode_mixed, then compile_down_decode_mixed_tp (the
    TP-layout w2); "fused_h": compile_decode_fused_h, the whole layer on the H-split w2h (the LayerTune.w2h layers
    only). entry (ag_rs): the Gate/Up takes this rank's rows and gathers every rank's (fused_h: always), else
    quant_ag gathers them first. tasks: fused_h's Gate/Up tasks a workgroup (GUW); pre (fused_h, ar): its Down
    decodes w2h before its mid rows arrive (PRE)."""

    kernel: str = "two"
    entry: bool = False
    tasks: int = 1
    pre: bool = False


@dataclasses.dataclass(frozen=True)
class Stream:
    """A stream-tier row: the routes sorted into blocks of `block` rows (16 / 32 / 64), each block's expert weights
    streamed (stream.py). shared: "fused" (the shared expert as blocks of expert E in the routed kernels) or "fold"
    (its GEMM chain on the side stream, one more route of the exit's sum: _SharedFold). down, the Down and the exit:
    "lamport" (moesum_lamport), "flag" (ag_rs: reduce_flag), "tp" (ar: the streamed Down_tp of the DownTP fields tp,
    then its gather), "h" (ag_rs, LayerTune.w2h: the stream H-split, kernels.md 3.5 E2), "h_ar" (ar, w2h: the ar
    stream H-split, its Down H's (waves, column blocks a wave, loads in flight) down_h, 3.5 E3). rxcd (H-splits):
    the routed blocks in XCD chunks of that many sorted blocks. The ag_rs entry: wgs, quant_ag DIRECT on that many
    workgroups (0: not DIRECT); head, it sends only the rows' first head 1024-byte chunks, the Gate/Up the rest;
    sort_in, it runs as the sort's first workgroups (stream_prep ENTRY)."""

    block: int
    shared: str = "fused"
    down: str = "lamport"
    tp: tuple = ()
    rxcd: int = 0
    down_h: tuple = ()
    wgs: int = 0
    head: int | None = None
    sort_in: bool = False


@dataclasses.dataclass(frozen=True)
class Table:
    """A model layer's tiers in one comm mode. rows: (bound, recipe) pairs by increasing bound, Decode rows first, a
    bound being the row's largest batch (ar: M, ag_rs: M_r; an int or R); a batch takes the first row it fits, past
    the last one the tier the layer picks itself (plan's "legacy" step) or, chunks (ar), equal chunks of at most the
    last bound, each by its rows. graph_hi (ar): inside CUDA graph capture (and prepare()'s warm-up of it) the decode
    rows end at this M."""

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
    """A batch's tier ("decode"; "stream", "stream_h", "stream_ar": plan.Stream's TP, h and h_ar downs; "legacy"), its
    table row (None: legacy; chunks: the first chunk's) and its steps in launch order."""

    tier: str
    row: object
    steps: tuple

    @property
    def path(self):
        """The labels of the steps: the layer's last_path of the batch."""
        return tuple(s.label for s in self.steps if s.label)


LEGACY = Plan("legacy", None, (Step("legacy"),))
_MIXED = Step("mark", "shared_mixed")  # the decode kernels' shared expert (a route of theirs)
_TIERS = {"h": "stream_h", "h_ar": "stream_ar"}
# _SharedFold's chain on the side stream (after the routed Gate/Up's launch) and the wait for it
_FORK = (Step("fold_fork", "shared_fork"), Step("fold_gateup", "shared_fold_gemm_gateup"),
         Step("fold_mid", "shared_fold_mid"), Step("fold_down", "shared_fold_gemm_down"))
_JOIN = Step("fold_join", "shared_join")
# the stream H-split's exit: route sums of the other ranks' tokens, pushed home by SDMA, Y
_HSS = (Step("route_sum", hsplit.ROUTE_SUM_NAME + "_s"), Step("push", midag.PUSH_NAME), Step("y", hsplit.Y_NAME + "_s"))


class Cursor:
    """The executor's walk through a plan's steps: next (the next role, None after the last), take(role) the next step
    (AssertionError for another role: the executor out of step with the plan), done() whether all were taken."""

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
    return _end(model, mode, lambda row: isinstance(row, Decode))


def stream_end(model, mode):
    """The largest stream batch's M (ag_rs: world * M_r; 0: none); with the table's chunks, a chunk's at most."""
    return _end(model, mode, lambda row: isinstance(row, Stream))


def lamport_end(model):
    """The largest batch's M of a model layer's moesum_lamport rows (both comm modes; 0: none)."""
    return max(_end(model, mode, lambda row: isinstance(row, Stream) and row.down == "lamport") for mode in model.modes)


def has_fused(model):
    """Whether a model layer's tables have stream rows with the fused shared expert (set_weights' shared_stream)."""
    rows = [row for mode in model.modes for _, row in getattr(model, mode).rows]
    return any(isinstance(row, Stream) and row.shared == "fused" for row in rows)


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
        return Plan("decode", row, _decode_steps(model, mode, row))
    if row is not None:
        return Plan(_TIERS.get(row.down, "stream"), row, _stream_steps(model, mode, M, row))
    if not t.chunks:
        return LEGACY
    cap = bound(t.rows[-1][0], model, mode)  # equal chunks of at most the last row's batch
    size = -(-M // -(-M // cap))
    parts = [(lo, min(M, lo + size)) for lo in range(0, M, size)]
    rows = [_row(model, mode, hi - lo, False) for lo, hi in parts]
    return Plan("stream_ar", rows[0], tuple(s for (lo, hi), r in zip(parts, rows) for s in _ar_steps(r, lo, hi)))


def _row(model, mode, n, graph):
    # The first row n fits (inside capture past graph_hi, not a Decode one), else None.
    t = getattr(model, mode)
    capture = graph and t.graph_hi is not None and n > t.graph_hi
    for b, row in t.rows:
        if n <= bound(b, model, mode) and not (capture and isinstance(row, Decode)):
            return row
    return None


def _decode_steps(model, mode, row):
    dest = "ar" if mode == "ar" else "dp"
    if row.kernel == "fused_h":
        kw = (("GUW", row.tasks), ("PRE", row.pre))
        return Step("decode_fused_h", decode.fused_h_name(dest, row.entry), kw), _MIXED
    entry = (("AG", model.world),) if row.entry else ()
    gather = () if mode == "ar" or row.entry else (Step("quant_ag", cross_rank.ag_name()),)
    label = decode.GATEUP_AG_NAME if row.entry else "a8w4_gateup_decode"
    gateup = Step("gateup_decode", label, (("PREQUANT", bool(gather)), *entry))
    down = Step("down_decode", decode.down_name(dest), (("EPOCH", True),) if row.entry else ())
    return (*gather, gateup, down, _MIXED)


def _aux(M, block, fused):
    # SHARED_AUX of the stream kernels: few shared blocks stream their weights like the routed ones (non-temporal).
    return 2 if fused and -(-M // block) <= SHARED_NT_MAX_BLOCKS else 0


def _stream_steps(model, mode, M, row):
    # prep's options: BM, FUSED (the shared expert's blocks), DET / CSTART (h: the deterministic sort, compact block
    # starts); the Gate/Up's: aux, rxcd, ag_from (head: its fused entry); the ag_rs entry's: WGS, HEAD
    B, fused, h = row.block, row.shared == "fused", row.down == "h"
    if row.down == "h_ar":
        return _ar_steps(row, 0, M)
    sh, prep = "_sh" * fused, (("BM", B), ("FUSED", fused), ("DET", h), ("CSTART", h))
    gate = f"a8w4_gateup_stream_bm{B}{sh}" + "_ag" * (row.head is not None) + "_q_h" * h
    gate = Step("gateup_stream", gate, (("aux", _aux(M, B, fused)), ("rxcd", row.rxcd), ("ag_from", row.head)))
    entry = (("WGS", row.wgs), ("HEAD", row.head))
    if mode == "ar":
        steps = (Step("prep", "a8w4_stream_prep", prep),)
    elif row.sort_in:  # quant_ag in the sort's launch
        steps = (Step("entry", "", entry), Step("prep", stream.entry_name(row.head, h), prep))
    else:
        quant_ag = Step("quant_ag", cross_rank.ag_name(False, row.head is not None), entry)
        steps = (quant_ag, Step("prep", "a8w4_stream_sort" + "_det" * h, prep))
    if h:
        send = Step("hsplit_send", f"{midag.SEND_NAME}_bm{B}_cs")
        return (*steps, send, gate, Step("down_stream_h", f"a8w4_down_stream_h_bm{B}_sh_g128"), *_HSS)
    fork, join = ((), ()) if fused else (_FORK, (_JOIN,))
    steps = (*steps, gate, *fork, Step("row_quant", "a8w4_row_quant_fp8"))
    if row.down == "tp":  # the fold's rows before the Down_tp that reads them
        spec = down_tp.DownTP(WORLD=model.world, H=model.hidden, TOPK=model.topk + 1, **dict(row.tp))
        down = Step("down_tp", spec.down_name("stream", B) + sh, (("tp", row.tp),))
        return (*steps, *join, down, Step("gather", spec.gather_name()))
    if row.down == "lamport":
        out = Step("moesum", cross_rank.moesum_lamport_name("ar" if mode == "ar" else "dp"))
    else:
        out = Step("reduce_flag", cross_rank.REDUCE_FLAG_NAME)
    return (*steps, Step("down_stream", f"a8w4_down_stream_bm{B}{sh}"), *join, out)


def _ar_steps(row, lo, hi):
    # An h_ar chunk: rows lo..hi of the batch.
    B = row.block
    gate = (("aux", _aux(hi - lo, B, True)), ("rxcd", row.rxcd))
    return (
        Step("chunk", "", (("rows", (lo, hi)),)),
        Step("prep", "a8w4_stream_prep", (("BM", B), ("FUSED", True), ("DET", False), ("CSTART", False))),
        Step("gateup_stream", f"a8w4_gateup_stream_bm{B}_sh_q_h_ar", gate),
        Step("down_stream_h", f"a8w4_down_stream_h_bm{B}_sh_ar", (("down_h", row.down_h),)),
        Step("cat", hsplit.CAT_NAME),
    )


def _stream_rules(model, mode, row):
    h, ag_rs = row.down in ("h", "h_ar"), mode == "ag_rs"
    downs = ("lamport", "flag", "h") if ag_rs else ("lamport", "tp", "h_ar")
    return (
        (row.block in (16, 32, 64) and row.shared in ("fused", "fold"), "block 16 / 32 / 64, shared fused / fold"),
        (row.down in downs, f"down one of {downs}"),
        (h == model.tune.w2h and (not h or row.shared == "fused"), "h / h_ar (fused) on w2h layers, TP downs else"),
        (bool(row.tp) == (row.down == "tp") and len(row.down_h) == 3 * (row.down == "h_ar"), "tp (tp), down_h (h_ar)"),
        (not row.rxcd or h, "rxcd on the H-splits"),
        (ag_rs or not (row.wgs or row.head is not None or row.sort_in), "the entry (wgs, head, sort_in) on ag_rs"),
        (row.head is None and not row.sort_in or row.wgs > 0 and row.shared == "fused", "head / sort_in: wgs, fused"),
    )


def check(model):
    """Raise ValueError where a model layer's tables break their contracts (ModelLayer, so on building MODELS)."""
    for mode in ("ar", "ag_rs"):
        t = getattr(model, mode)
        if (t is None) == (mode in model.modes):
            raise ValueError(f"{model.name}: a table for each of the comm modes {model.modes}, {mode}: {t}")
        if t is None:
            continue
        unit, last, decoding = (model.world if mode == "ag_rs" else 1), 0, True
        for b, row in t.rows:
            hi, decoding = bound(b, model, mode), decoding and isinstance(row, Decode)
            kinds = (Decode,) if decoding else (Stream,)
            if not isinstance(row, kinds) or not isinstance(hi, int) or hi <= last:
                rule = "Decode rows by increasing bound, then Stream rows"
                raise ValueError(f"{model.name} {mode}: row {(b, row)}: {rule}")
            fused = row.kernel == "fused_h" if decoding else None
            rules = _stream_rules(model, mode, row) if not decoding else (
                (unit * hi <= decode.MAX_M, f"at most decode.MAX_M ({decode.MAX_M}) rows"),
                (fused == model.tune.w2h and (fused or row.kernel == "two"), "fused_h on w2h layers, two on others"),
                (not row.entry or mode == "ag_rs", "entry on ag_rs only"),
                (not fused or mode == "ar" or row.entry, "fused_h's ag_rs variant with the entry"),
                (row.tasks in (1, 2) and (fused or row.tasks == 1), "tasks 1 / 2 (fused_h)"),
                (not row.pre or (fused and mode == "ar"), "pre on fused_h ar only"),
            )
            for ok, rule in rules:
                if not ok:
                    raise ValueError(f"{model.name} {mode}: row {(b, row)}: {rule}")
            last = hi
        if t.graph_hi is not None and not (mode == "ar" and 0 < t.graph_hi < decode_end(model, mode)):
            raise ValueError(f"{model.name} {mode}: graph_hi {t.graph_hi} within an ar table's decode rows")
        if t.chunks and not (mode == "ar" and isinstance(row, Stream) and row.down == "h_ar"):
            raise ValueError(f"{model.name} {mode}: chunks past an ar table's last row, an h_ar one")
