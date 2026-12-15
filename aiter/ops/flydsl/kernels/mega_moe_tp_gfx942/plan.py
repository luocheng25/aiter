# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""MegaMoeTPGfx942's dispatch plans (kernels.md 1.4): a model layer's tier table per comm mode (``ModelLayer.ar`` /
``ModelLayer.ag_rs``), checked when ``MODELS`` is built, and ``plan()``: a batch's steps in launch order -- the
executor's launch point, the ``last_path`` label and the planned kernel options of each. Pure: no tensors, no layer
state."""

import dataclasses

from . import cross_rank, decode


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
class Table:
    """A model layer's tiers in one comm mode. rows: (bound, recipe) pairs by increasing bound, a bound being the
    row's largest batch (ar: M, ag_rs: M_r; an int or R); a batch takes the first row it fits, past the last one the
    tier the layer picks itself (plan's "legacy" step). graph_hi (ar): inside CUDA graph capture (and prepare()'s
    warm-up of it) the decode rows end at this M."""

    rows: tuple
    graph_hi: int | None = None


@dataclasses.dataclass(frozen=True)
class Step:
    """A launch point of a plan: the executor's role, its last_path label ("": none) and the planned kernel options
    ((name, value) pairs)."""

    role: str
    label: str = ""
    kw: tuple = ()


@dataclasses.dataclass(frozen=True)
class Plan:
    """A batch's tier ("decode", "legacy"), its table row (None: legacy) and its steps in launch order."""

    tier: str
    row: object
    steps: tuple

    @property
    def path(self):
        """The labels of the steps: the layer's last_path of the batch."""
        return tuple(s.label for s in self.steps if s.label)


LEGACY = Plan("legacy", None, (Step("legacy"),))
_MIXED = Step("mark", "shared_mixed")  # the decode kernels' shared expert (a route of theirs)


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
    unit, n = model.world if mode == "ag_rs" else 1, 0
    while (n + 1) * unit * model.topk <= b.rows * model.experts:
        n += 1
    return n


def decode_end(model, mode):
    """The largest decode batch's M (ag_rs: world * M_r; 0: no decode tier)."""
    t = getattr(model, mode)
    ends = [bound(b, model, mode) for b, row in t.rows if isinstance(row, Decode)]
    return (model.world if mode == "ag_rs" else 1) * ends[-1] if ends else 0


def graph_window(model, mode):
    """(lo, hi): the batches lo < M <= hi whose plan depends on CUDA graph capture, an ar table's decode rows past its
    graph_hi ((0, 0): none)."""
    t = getattr(model, mode)
    return (0, 0) if t.graph_hi is None else (t.graph_hi, decode_end(model, mode))


def plan(model, mode, M, *, graph, mlt):
    """The Plan of an M-row batch (ag_rs: M = world * M_r) of a layer of ``model`` (a row of MODELS) in comm mode
    ``mode``: graph, inside CUDA graph capture or prepare()'s warm-up of it; mlt, the layer's max_local_tokens (the
    decode rows do not depend on it)."""
    t = getattr(model, mode)
    n = M // model.world if mode == "ag_rs" else M
    for b, row in t.rows:
        if n <= bound(b, model, mode):
            if graph and t.graph_hi is not None and n > t.graph_hi:
                break
            return Plan("decode", row, _decode_steps(model, mode, row))
    return LEGACY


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


def check(model):
    """Raise ValueError where a model layer's tables break their contracts (ModelLayer, so on building MODELS)."""
    for mode in ("ar", "ag_rs"):
        t = getattr(model, mode)
        if (t is None) == (mode in model.modes):
            raise ValueError(f"{model.name}: a table for each of the comm modes {model.modes}, {mode}: {t}")
        if t is None:
            continue
        unit, last = (model.world if mode == "ag_rs" else 1), 0
        for b, row in t.rows:
            hi = bound(b, model, mode)
            if not isinstance(row, Decode) or not isinstance(hi, int) or hi <= last:
                raise ValueError(f"{model.name} {mode}: row {(b, row)}: Decode rows by increasing bound")
            fused = row.kernel == "fused_h"
            rules = (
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
        if t.graph_hi is not None and not (mode == "ar" and 0 < t.graph_hi < last):
            raise ValueError(f"{model.name} {mode}: graph_hi {t.graph_hi} within an ar table's decode rows")
