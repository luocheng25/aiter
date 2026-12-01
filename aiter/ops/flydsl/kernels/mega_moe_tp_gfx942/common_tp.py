# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Constants and device helpers shared by the TP kernels of this package (``MegaMoeTPGfx942``), gfx942.

The kernel modules (``tp_reduce``, ``down_tp``, ``decode_tp``, ``sum_tp``, ``quant_ag_tp``, ``sdma``) take these from
here; this is also the package's only module that imports private primitives of the single-GPU streaming kernels
(``stream_a8w4``: raw buffer loads, descriptors, wave-uniform values, the FP8 quantization's pieces), which the kernel
modules import from here under the same names.

Constants: ``SYS`` (system-scope cache policy), ``POISON`` / ``_EPOCH_BITS`` (epoch flags), ``LIMIT_TICKS`` (the unit
of a ``limit`` launch argument), the owner maps ``OWN_TILE`` / ``OWN_HOME``, the destinations ``DESTS`` and the kernel
names (``tp_name``), the bits of ``err`` (``ERR_*``: each kernel module's ``ERR_TIMEOUT``). ``tp_reduce`` re-exports
the constants it used to define (the layer reads ``tp_reduce.LIMIT_TICKS`` / ``OWN_HOME``).

Device helpers (called from the kernels' bodies, so their ops are emitted in place): raw control flow (``_when``,
``_when_int``, ``_loop``, ``_loop_carry``); bounded waits (``tp_reduce`` rule 5: ``_spin``, ``_wave0_wait``,
``_report_timeout``); raw stores and flags (``_store``, ``_flag_peers``); address tables (``_ld64``, ``_entry``);
route rows and their sums (``_route_row``, ``_sum_bf16``, ``_sum_bf16_scaled``); the exchange kernels' scalar loads
and selects (``_s_load``, ``_keep``, ``_pick``, ``_home``).
"""

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import scf
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw

from ..communication_ops_utils import atomic_or_global_at, memrealtime
from ..moe_gemm_2stage.gfx9_fp8 import common as fxh

# The noqa ones: the FP8 quantization's pieces, used by quant_ag_tp only.
from ..moe_gemm_2stage.gfx9_fp8.stream_a8w4 import (
    _DROP,
    _abs_bits_max,  # noqa: F401
    _address,
    _bf16_pair,
    _clamp240,  # noqa: F401
    _fp8_byte,  # noqa: F401
    _lanes_max,  # noqa: F401
    _load,
    _pack64,
    _pack_bytes,  # noqa: F401
    _row_scale,  # noqa: F401
    _rsrc,
    _uniform,
    _uniform_if,  # noqa: F401
)

# Cache policy sc0 | sc1 (system scope): stores are written through to the target's memory, loads go past the
# caches. The typed BufferCopy atom documents only 0 (cached) and 2 (nt) on CDNA3 (flydsl/expr/rocdl/cdna3.py),
# so the cross-rank accesses use the raw buffer ops (``_store``, ``stream_a8w4._load``) with this aux field.
SYS = 17
# Bits of ``err``, one per kernel module (its ``ERR_TIMEOUT``): set by a wait of its kernels that gave up (tp_reduce
# and down_tp, which share theirs: also by a copy of a poisoned tile).
ERR_REDUCE, ERR_DECODE, ERR_SUM, ERR_ENTRY = 1, 2, 4, 8
# AG flag bit of a tile whose owner gave up waiting for a partial (tp_reduce rule 5); the other bits hold the epoch.
POISON = 1 << 30
_EPOCH_BITS = POISON - 1
# Timer ticks (100 MHz) per unit of the ``limit`` launch argument.
_LIMIT_SHIFT = 10
LIMIT_TICKS = 1 << _LIMIT_SHIFT
# Owner maps (tp_reduce and down_tp module docstrings, Owners).
OWN_TILE, OWN_HOME = 0, 1
# Destinations of a TP kernel's result (``DEST``, ``tp_name``): "ar" every rank alike (comm_mode "ar"; quant_ag_tp's
# gathered rows too), "dp" the tokens' home rank only (comm_mode "ag_rs": the reduce-scatter).
DESTS = ("ar", "dp")


def tp_name(base, dest):
    """The symbol of a TP kernel (``@flyc.kernel(name=)``), also its label in ``moe_a8w4.last_path``: ``base``
    (a name with the word "tp"), ``_rs`` appended for ``dest`` "dp"."""
    assert dest in DESTS and "tp" in base.split("_"), (base, dest)
    return base + ("_rs" if dest == "dp" else "")


# ---------------------------------------------------------------------------------------------------------------
# Raw stores and control flow
# ---------------------------------------------------------------------------------------------------------------
def _store(rsrc, words, voffset, aux=0):
    words = list(words)
    value = (
        fx.Int32(words[0])
        if len(words) == 1
        else Vec.from_elements(words, fx.Uint32).bitcast(fx.Int32)
    )
    # Raw buffer store: the typed BufferCopy atom has no system-scope policy on CDNA3 (see SYS).
    rocdl.raw_ptr_buffer_store(
        value.ir_value(),
        rsrc,
        fx.Int32(voffset).ir_value(),
        fx.Int32(0).ir_value(),
        aux=ir.IntegerAttr.get(fx.Int32.ir_type, aux),
    )


def _when(cond, fn):
    """``fn()`` under one scf.if on ``cond``."""
    # Raw scf.if: the body is emitted by a Python closure outside the kernel function, which FlyDSL's AST
    # rewriter does not convert (same as stream._atomic_add_bf16x2_if).
    loc = ir.Location.unknown()
    if_op = scf.IfOp(_raw(cond), [], has_else=False, loc=loc)
    with ir.InsertionPoint(if_op.regions[0].blocks[0]):
        fn()
        scf.YieldOp([], loc=loc)


def _when_int(cond, fn):
    """``fn()`` (an Int32) under one scf.if on ``cond``; 0 where ``cond`` is false."""
    # Raw scf.if with a result: see _when.
    loc = ir.Location.unknown()
    if_op = scf.IfOp(_raw(cond), [fx.Int32.ir_type], has_else=True, loc=loc)
    with ir.InsertionPoint(if_op.regions[0].blocks[0]):
        scf.YieldOp([fx.Int32(fn()).ir_value()], loc=loc)
    with ir.InsertionPoint(if_op.regions[1].blocks[0]):
        scf.YieldOp([fx.Int32(0).ir_value()], loc=loc)
    return fx.Int32(if_op.results[0])


def _loop(lb, ub, step, fn):
    """``fn(i)`` for ``i`` in ``range(lb, ub, step)`` as one scf.for (run-time i32 bounds)."""
    # Raw scf.for: run-time bounds in a closure outside the kernel function (see _when).
    loc = ir.Location.unknown()
    for_op = scf.ForOp(
        fx.Int32(lb).ir_value(),
        fx.Int32(ub).ir_value(),
        fx.Int32(step).ir_value(),
        loc=loc,
    )
    with ir.InsertionPoint(for_op.body):
        fn(fx.Int32(for_op.induction_variable))
        scf.YieldOp([], loc=loc)


def _loop_carry(lb, ub, step, init, fn):
    """``state = fn(i, state)`` for ``i`` in ``range(lb, ub, step)`` as one scf.for carrying ``state`` (a list of
    32-bit values, passed to ``fn`` as Int32); returns the final state."""
    # Raw scf.for with iter_args: run-time bounds in a closure outside the kernel function (see _when).
    loc = ir.Location.unknown()
    for_op = scf.ForOp(
        fx.Int32(lb).ir_value(),
        fx.Int32(ub).ir_value(),
        fx.Int32(step).ir_value(),
        [fx.Int32(v).ir_value() for v in init],
        loc=loc,
    )
    with ir.InsertionPoint(for_op.body):
        state = [fx.Int32(v) for v in for_op.inner_iter_args]
        out = fn(fx.Int32(for_op.induction_variable), state)
        scf.YieldOp([fx.Int32(v).ir_value() for v in out], loc=loc)
    return [fx.Int32(v) for v in for_op.results]


# ---------------------------------------------------------------------------------------------------------------
# Bounded waits (tp_reduce rule 5) and flags
# ---------------------------------------------------------------------------------------------------------------
def _ballot_any(cond):
    return fx.Int64(rocdl.ballot(T.i64, _raw(cond))) != fx.Int64(0)


def _spin(poll, limit, carry=0, cast=fx.Int32):
    """Poll until ``poll()`` is not pending or ``limit * LIMIT_TICKS`` timer ticks have passed. ``carry`` = 0:
    ``poll()`` -> pending (wave-uniform i1), returns whether it gave up (wave-uniform i1); ``carry`` = n:
    ``poll()`` -> (pending, n 32-bit values), returns (gave up, the last values as ``cast``).
    """
    # Raw scf.while: loop-carried values in a closure outside the kernel function (see _when).
    loc = ir.Location.unknown()
    i32 = fx.Int32.ir_type
    n = carry + 1
    start = memrealtime()
    zero = fx.Int32(0).ir_value()
    loop = scf.WhileOp([i32] * n, [zero] * n, loc=loc)
    loop.regions[0].blocks.append(*([i32] * n), arg_locs=[loc] * n)
    loop.regions[1].blocks.append(*([i32] * n), arg_locs=[loc] * n)
    after = loop.regions[1].blocks[0]
    with ir.InsertionPoint(loop.regions[0].blocks[0]):
        pending, values = poll() if carry else (poll(), [])
        elapsed = (memrealtime() - start) >> _LIMIT_SHIFT
        go = pending & (elapsed < fx.Int64(limit))
        scf.ConditionOp(
            _raw(go),
            [pending.select(fx.Int32(1), fx.Int32(0)).ir_value()]
            + [fx.Int32(v).ir_value() for v in values],
            loc=loc,
        )
    with ir.InsertionPoint(after):
        rocdl.s_sleep(2)
        scf.YieldOp(list(after.arguments), loc=loc)
    late = fx.Int32(loop.results[0]) != 0
    if not carry:
        return late
    return late, [cast(loop.results[i]) for i in range(1, n)]


def _report_timeout(cond, p_err, bit):
    """ORs ``bit`` into ``err`` (int32 at ``p_err``) where ``cond`` (computed by the caller before the scf.if)."""
    _when(cond, lambda: atomic_or_global_at(_address(p_err), bit))


def _wave0_wait(poll, limit, err_rsrc, p_err, lane, wave, bit, gave_up=True):
    """Wave 0 polls (``_spin``; bounded by ``limit``, by its first poll if ``err`` is already set; ``bit`` into
    ``err`` if it gave up), then a workgroup barrier; ``gave_up``: nonzero in wave 0 if it gave up (else 0).
    """

    def wave0():
        failed = fx.Int32(_load(err_rsrc, 0, 0, 1, aux=SYS)[0]) != 0
        late = _spin(poll, failed.select(fx.Int32(0), limit))
        _report_timeout(late & (lane == 0), p_err, bit)
        return late.select(fx.Int32(1), fx.Int32(0)) if gave_up else fx.Int32(0)

    result = _when_int(wave == 0, wave0)
    gpu.barrier()
    return result


def _flag_peers(flags, words, at):
    """``words`` into each rank's flags of ``flags`` (system scope), at byte ``at(p)`` for the p-th (``_DROP``:
    none). The caller has released the payload (``s_waitcnt vmcnt(0)``, barrier: tp_reduce rule 2).
    """
    for p, f in enumerate(flags):
        _store(f, words, at(p), SYS)


# ---------------------------------------------------------------------------------------------------------------
# Address tables, route rows and their sums
# ---------------------------------------------------------------------------------------------------------------
def _ld64(rsrc, offset, aux=0):
    """The int64 at byte ``offset`` of ``rsrc`` as a wave-uniform value (``aux``: the loads' cache policy)."""
    w = _load(rsrc, offset, 0, 2, aux=aux)
    return _pack64(fx.Uint32(_uniform(w[0])), fx.Uint32(_uniform(w[1])))


def _entry(tab, world, row, p):
    """Rank ``p``'s address in row ``row`` of the int64 table ``tab`` [rows, world] (wave-uniform)."""
    return _ld64(tab, (row * world + p) * 8)


def _route_row(src_base, loc, ok, col2, ROW, aux=0):
    """This lane's 4 words (8 BF16 columns at byte ``col2``) of route row ``loc`` of the BF16 rows of ``ROW`` bytes
    at ``src_base``; +0 words where ``loc`` < 0 or not ``ok`` (None: no unit mask)."""
    live = loc >= 0 if ok is None else ok & (loc >= 0)
    # One row per descriptor from a 64-bit base: routes may exceed the 2 GiB voffset range.
    row = _rsrc(src_base + fx.Int64(live.select(loc, 0)) * ROW, ROW)
    return _load(row, live.select(col2, fx.Int32(_DROP)), 0, 4, aux=aux)


def _f32_pairs(words):
    values = []
    for word in words:
        values.append((word << 16).bitcast(fx.Float32))
        values.append((word & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32))
    return values


def _sum_bf16(rows):
    """f32 sum of BF16 rows (lists of 4 words: 8 columns) in list order, rounded once -> 4 words."""
    total = None
    for words in rows:
        values = _f32_pairs(words)
        total = values if total is None else [a + b for a, b in zip(total, values)]
    return [_bf16_pair(total[2 * i], total[2 * i + 1]) for i in range(4)]


def _sum_bf16_scaled(rows, scales):
    """``DownTP.XS``: the f32 sum of BF16 rows (lists of 4 words: 8 columns) times their row scales (``scales``: f32
    bits, one per row) in list order, ``acc = fma(scale, row, acc)``, rounded once -> 4 words.
    """
    total = None
    for words, bits in zip(rows, scales):
        scale = bits.bitcast(fx.Float32)
        values = _f32_pairs(words)
        if total is None:
            total = [v * scale for v in values]
        else:
            total = [fx.Float32(fx.fma(v, scale, t)) for v, t in zip(values, total)]
    return [_bf16_pair(total[2 * i], total[2 * i + 1]) for i in range(4)]


# ---------------------------------------------------------------------------------------------------------------
# Scalar loads and selects of the exchange kernels (decode_tp, sum_tp)
# ---------------------------------------------------------------------------------------------------------------
def _s_load(p, offset, count=1):
    """Scalar (SMEM) load of ``count`` (1 or 4) int32 words at word ``offset`` (wave-uniform) of the tensor at ``p``."""
    ptr = rocdl.make_buffer_ptr(fxh._as_ptr(p, fx.Int32))
    return rocdl.s_buffer_load(ptr, offset, count=count)


def _keep(values):
    """Empty side-effecting asm reading the scalar ``values`` (Int32 / Int64): pins the loads producing them before
    this point. LLVM would otherwise sink these loads (no memory effects) to their first use, apart from each other
    and behind the exchange's branches: their latencies would add up in the tail."""
    # Raw llvm.inline_asm: FlyDSL has no opaque use of a value.
    from flydsl._mlir.dialects import llvm

    operands = [v.ir_value() for v in values]
    llvm.inline_asm(
        None, operands, "", ",".join(["s"] * len(operands)), has_side_effects=True
    )


def _pick(values, idx):
    """``values[idx]`` by selects (``idx`` per lane)."""
    v = values[0]
    for s in range(1, len(values)):
        v = (idx == fx.Int32(s)).select(values[s], v)
    return v


def _home(token, M, WORLD):
    """Home rank of ``token`` among ``M = WORLD * M_r`` tokens: ``token // M_r`` (``DEST`` "dp")."""
    local = M >> (WORLD.bit_length() - 1)
    home = fx.Int32(0)
    for s in range(1, WORLD):
        home = home + (token >= local * s).select(fx.Int32(1), fx.Int32(0))
    return home
