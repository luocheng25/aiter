# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import dataclasses

from . import (
    common,
    decode,
    entry,
    prefill,
    stream,
    xfer,
)

SHARED_NT_MAX_BLOCKS = 8


@dataclasses.dataclass(frozen=True)
class R:
    rows: float


@dataclasses.dataclass(frozen=True)
class Decode:
    pre: bool = False


@dataclasses.dataclass(frozen=True)
class Stream:
    block: int
    down_h: tuple
    rxcd: int = 0
    head: int | None = None


@dataclasses.dataclass(frozen=True)
class Prefill:
    P: int
    groups: tuple
    wgs: int = 16


@dataclasses.dataclass(frozen=True)
class Table:
    rows: tuple
    graph_hi: int | None = None
    chunks: bool = False


@dataclasses.dataclass(frozen=True)
class Step:
    role: str
    label: str = ""
    kw: tuple = ()


@dataclasses.dataclass(frozen=True)
class Plan:
    tier: str
    row: object
    steps: tuple

    @property
    def path(self):
        return tuple(s.label for s in self.steps if s.label)


class Cursor:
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


def _unit(model, mode):
    return model.world if mode == "ag_rs" else 1


def bound(b, model, mode):
    return int(b.rows * model.experts) // (_unit(model, mode) * model.topk) if isinstance(b, R) else b


def tier_end(model, mode, kind):
    rows = getattr(model, mode).rows
    return _unit(model, mode) * max((bound(b, model, mode) for b, row in rows if isinstance(row, kind)), default=0)


def model_spec(model):
    return common.Spec(W=model.world, H=model.hidden, I=model.inter, E=model.experts, TOPK=model.topk)


def plan(model, mode, M, *, graph, mlt):
    row = _row(model, mode, M // _unit(model, mode), graph)
    if isinstance(row, Decode):
        name = decode.NAME_AR if mode == "ar" else decode.NAME
        steps = (Step("decode", name, (("PRE", True),) if row.pre else ()), Step("mark", "shared_mixed"))
        return Plan("decode", row, steps)
    if isinstance(row, Stream):
        return Plan("stream", row, _stream_ar_steps(row, 0, M) if mode == "ar" else _stream_steps(M, row))
    if isinstance(row, Prefill):
        return Plan("prefill", row, _prefill_steps(row))
    cap = bound(getattr(model, mode).rows[-1][0], model, mode)
    size = -(-M // -(-M // cap))
    parts = [(lo, min(M, lo + size)) for lo in range(0, M, size)]
    rows = [_row(model, mode, hi - lo, False) for lo, hi in parts]
    return Plan("stream", rows[0], tuple(s for (lo, hi), r in zip(parts, rows) for s in _stream_ar_steps(r, lo, hi)))


def _row(model, mode, n, graph):
    t = getattr(model, mode)
    capture = graph and t.graph_hi is not None and n > t.graph_hi
    for b, row in t.rows:
        if (b is None or n <= bound(b, model, mode)) and not (capture and isinstance(row, Decode)):
            return row


def _aux(M, block):
    return 2 if -(-M // block) <= SHARED_NT_MAX_BLOCKS else 0


def _stream_steps(M, row):
    B, head, aux = row.block, row.head, _aux(M, row.block)
    return (
        Step("entry_sort", entry.kernel_name(head), (("WGS", 64), ("HEAD", head), ("BM", B))),
        Step("gateup_s", stream.gateup_name(B, head), (("HEAD", head), ("RXCD", row.rxcd), ("AUX", aux))),
        Step("down_s", stream.down_name(B), (("DOWN_H", row.down_h), ("RXCD", row.rxcd), ("AUX", aux))),
        Step("route_sum", xfer.ROUTE_SUM_NAME + "_s"),
        Step("push", xfer.PUSH_NAME),
        Step("y", xfer.Y_NAME + "_s"),
    )


def _stream_ar_steps(row, lo, hi):
    B, aux = row.block, _aux(hi - lo, row.block)
    return (
        Step("chunk", "", (("rows", (lo, hi)),)),
        Step("prep", "a8w4_stream_prep", (("BM", B),)),
        Step("gateup_s", stream.gateup_name(B, MODE="ar"), (("RXCD", row.rxcd), ("AUX", aux))),
        Step("down_s", stream.down_name(B, "ar"), (("DOWN_H", row.down_h), ("RXCD", row.rxcd), ("AUX", aux))),
        Step("cat", xfer.CAT_NAME),
    )


def _prefill_steps(row):
    steps = [Step("own_quant", "a8w4_row_quant_fp8"), Step("x_order", xfer.XORDER_NAME),
             Step("x_send", xfer.XSEND_NAME), Step("quant_ag", entry.ag_name(True, True), (("WGS", row.wgs),)),
             Step("local_fork", "shared_local_fork"), Step("local_gateup", "shared_local_gemm_gateup"),
             Step("local_mid", "shared_local_mid"), Step("prep_count", "a8w4_stream_sort_det_count"),
             Step("prep", "a8w4_stream_sort_det"), Step("send", xfer.SEND_NAME), Step("gateup_lm", prefill.GATEUP_NAME),
             Step("lm_tiles", prefill.LM_TILES_NAME, (("P", row.P),)), Step("local_after", "shared_local_after"),
             Step("local_down", "shared_local_gemm_down")]
    col0, groups = 0, row.groups
    same = groups[-2][0] == groups[-1][0]
    for gi, (cb, ncb) in enumerate(groups):
        whole = same * ("extra" * (gi == len(groups) - 2) + "trim" * (gi == len(groups) - 1))
        kw = (("CB", cb), ("CB0", col0 // cb), ("NCB", ncb), ("WHOLE", whole))
        steps += [Step("down_lm", prefill.down_name(row.P, cb, col0 // cb, ncb), kw),
                  Step("route_sum", f"{xfer.ROUTE_SUM_NAME}_wt_rs_c{col0}"),
                  Step("push", xfer.PUSH_NAME + f"_g{gi}" * (gi > 0))]
        col0 += cb * ncb
    return (*steps, Step("local_join", "shared_join"), Step("y", xfer.Y_NAME), Step("mark", "hsplit_y"))


def _rules(model, mode, row, hi):
    hn = model.hidden // model.world
    if isinstance(row, Decode):
        return ((_unit(model, mode) * hi <= decode.MAX_M, f"at most decode.MAX_M ({decode.MAX_M}) rows"),
                (not row.pre or mode == "ar", "Decode's pre on ar only"))
    if isinstance(row, Stream):
        waves, blocks, la = row.down_h if len(row.down_h) == 3 else (0, 0, 0)
        lds = stream.lds_bytes(model_spec(model), row.block, mode)
        return (
            (row.block in (16, 32, 64) and row.rxcd >= 0, "Stream: block 16 / 32 / 64, rxcd"),
            (waves in (4, 8) and blocks % 2 == 0 < blocks and la > 0 and hn % (16 * blocks * waves) == 0,
             "Stream's down_h: 4 / 8 waves of an even number of 16-column blocks dividing H / world, loads in flight"),
            (row.head is None or 0 <= row.head < model.hidden // entry.AG_CHUNK,
             "Stream's head: fewer 1024-byte chunks than H has"),
            (row.head is None or mode == "ag_rs", "Stream's head on ag_rs (the entry's) only"),
            (lds <= common.LDS_BYTES, "Stream: a block's landing rows in LDS"),
        )
    groups = row.groups
    starts = [sum(cb * n for cb, n in groups[:i]) for i in range(len(groups))]
    blocks = all(cb in common.CB_CHOICES and n > 0 and at % cb == 0 for (cb, n), at in zip(groups, starts))
    whole = len(groups) > 1 and groups[-1][1] == 1
    return (
        (mode == "ag_rs", "Prefill on the ag_rs table"),
        (row.P in (2, 4) and row.wgs > 0, "Prefill: P 2 / 4, wgs"),
        (blocks and len(groups) <= xfer.PUSH_GROUPS and sum(cb * n for cb, n in groups) == hn and whole,
         "Prefill's column groups: H / world in (CB 128 / 256, blocks), 2 .. xfer.PUSH_GROUPS, the last one block"),
    )


def _premises(model):
    rows = [row for mode in model.modes for _, row in getattr(model, mode).rows]
    prefills, decodes, streams = (any(isinstance(row, k) for row in rows) for k in (Prefill, Decode, Stream))
    W, H, I, ag_rs, cols = model.world, model.hidden, model.inter, "ag_rs" in model.modes, model.topk + 1
    return (
        (model.act in common.ACTS, f"act one of common.ACTS {tuple(common.ACTS)}"),
        (W in common.WORLDS, f"world one of common.WORLDS {common.WORLDS}"),
        (H % entry.PREP_CHUNK == 0, f"H a multiple of entry.PREP_CHUNK ({entry.PREP_CHUNK})"),
        (not ag_rs or cols <= entry.AG_WIDTH_MAX,
         f"ag_rs: at most entry.AG_WIDTH_MAX ({entry.AG_WIDTH_MAX}) routing columns"),
        (not ag_rs or H % entry.AG_CHUNK == 0,
         f"ag_rs: H a multiple of entry.AG_CHUNK ({entry.AG_CHUNK})"),
        *common.premises(W, H, I, model.experts, prefills),
        *(decode.premises(W, H, I, cols) if decodes else ()),
        *(common.stream_premises(W, H, I) if streams else ()),
    )


def check(model):
    for mode in ("ar", "ag_rs"):
        t = getattr(model, mode)
        if (t is None) == (mode in model.modes):
            raise ValueError(f"{model.name}: a table for each of the comm modes {model.modes}, {mode}: {t}")
        if t is None:
            continue
        last, kinds = 0, (Decode, Stream, Prefill)
        for i, (b, row) in enumerate(t.rows):
            hi, kind = bound(b, model, mode), next((k for k in kinds if isinstance(row, k)), None)
            end = b is None and i == len(t.rows) - 1 and kind is Prefill
            if kind is None or not (isinstance(hi, int) and hi > last or end):
                rule = "Decode rows by increasing bound, then Stream rows, then Prefill rows (the last bound: None)"
                raise ValueError(f"{model.name} {mode}: row {(b, row)}: {rule}")
            kinds = kinds[kinds.index(kind) :]
            for ok, rule in _rules(model, mode, row, hi):
                if not ok:
                    raise ValueError(f"{model.name} {mode}: row {(b, row)}: {rule}")
            last = hi
        if t.graph_hi is not None and not (mode == "ar" and 0 < t.graph_hi < tier_end(model, mode, Decode)):
            raise ValueError(f"{model.name} {mode}: graph_hi {t.graph_hi} within an ar table's decode rows")
        if t.chunks and not (mode == "ar" and isinstance(row, Stream)):
            raise ValueError(f"{model.name} {mode}: chunks past an ar table's last row, a Stream one")
        if t.chunks == (b is None):
            raise ValueError(f"{model.name} {mode}: past the last row chunks, else the last row's bound None")
    unmet = [premise for ok, premise in _premises(model) if not ok]
    if unmet:
        raise ValueError(f"{model.name} {model.shape}: the kernels of its tables need {'; '.join(unmet)}")
