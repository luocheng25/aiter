# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Constants and device helpers of the cross-rank kernels: cache policy, error bits, bounded waits, flags, row sums.
Design: kernels.md, 2.4 (cross-rank sync)."""

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import scf
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw

from ..communication_ops_utils import atomic_or_global_at, memrealtime
from ..moe_gemm_2stage.gfx9_fp8 import common as fxh
from .a8w4.stream_a8w4 import (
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

SYS = 17  # sc0 | sc1 (system scope): stores write through, loads bypass the caches
ERR_REDUCE, ERR_DECODE, ERR_SUM, ERR_ENTRY = 1, 2, 4, 8  # err bit per kernel module
POISON = 1 << 30  # AG flag bit: the owner gave up waiting; the low bits hold the epoch
_EPOCH_BITS = POISON - 1
_LIMIT_SHIFT = 10  # limit unit: 1024 ticks of the 100 MHz timer
LIMIT_TICKS = 1 << _LIMIT_SHIFT
OWN_TILE, OWN_HOME = 0, 1
DESTS = ("ar", "dp")  # result on every rank / on the token's home rank only


def tp_name(base, dest):
    """Kernel symbol of a TP kernel, also its last_path label: base, "_rs" appended for dest "dp"."""
    assert dest in DESTS and "tp" in base.split("_"), (base, dest)
    return base + ("_rs" if dest == "dp" else "")


def _store(rsrc, words, voffset, aux=0):
    words = list(words)
    value = (
        fx.Int32(words[0])
        if len(words) == 1
        else Vec.from_elements(words, fx.Uint32).bitcast(fx.Int32)
    )
    rocdl.raw_ptr_buffer_store(
        value.ir_value(),
        rsrc,
        fx.Int32(voffset).ir_value(),
        fx.Int32(0).ir_value(),
        aux=ir.IntegerAttr.get(fx.Int32.ir_type, aux),
    )


def _when(cond, fn):
    # Raw scf.if: FlyDSL's AST rewriter does not convert control flow in closures outside the kernel function.
    loc = ir.Location.unknown()
    if_op = scf.IfOp(_raw(cond), [], has_else=False, loc=loc)
    with ir.InsertionPoint(if_op.regions[0].blocks[0]):
        fn()
        scf.YieldOp([], loc=loc)


def _when_int(cond, fn):
    loc = ir.Location.unknown()
    if_op = scf.IfOp(_raw(cond), [fx.Int32.ir_type], has_else=True, loc=loc)
    with ir.InsertionPoint(if_op.regions[0].blocks[0]):
        scf.YieldOp([fx.Int32(fn()).ir_value()], loc=loc)
    with ir.InsertionPoint(if_op.regions[1].blocks[0]):
        scf.YieldOp([fx.Int32(0).ir_value()], loc=loc)
    return fx.Int32(if_op.results[0])


def _loop(lb, ub, step, fn):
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


def _ballot_any(cond):
    return fx.Int64(rocdl.ballot(T.i64, _raw(cond))) != fx.Int64(0)


def _spin(poll, limit, carry=0, cast=fx.Int32):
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
    _when(cond, lambda: atomic_or_global_at(_address(p_err), bit))


def _wave0_wait(poll, limit, err_rsrc, p_err, lane, wave, bit, gave_up=True):
    def wave0():
        failed = fx.Int32(_load(err_rsrc, 0, 0, 1, aux=SYS)[0]) != 0
        late = _spin(poll, failed.select(fx.Int32(0), limit))
        _report_timeout(late & (lane == 0), p_err, bit)
        return late.select(fx.Int32(1), fx.Int32(0)) if gave_up else fx.Int32(0)

    # Only wave 0 gets the gave-up result; every wave passes the barrier after the wait.
    result = _when_int(wave == 0, wave0)
    gpu.barrier()
    return result


def _flag_peers(flags, words, at):
    # Callers release the payload first: s_waitcnt vmcnt(0), then a workgroup barrier.
    for p, f in enumerate(flags):
        _store(f, words, at(p), SYS)


def _ld64(rsrc, offset, aux=0):
    w = _load(rsrc, offset, 0, 2, aux=aux)
    return _pack64(fx.Uint32(_uniform(w[0])), fx.Uint32(_uniform(w[1])))


def _entry(tab, world, row, p):
    return _ld64(tab, (row * world + p) * 8)


def _route_row(src_base, loc, ok, col2, ROW, aux=0):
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
    total = None
    for words in rows:
        values = _f32_pairs(words)
        total = values if total is None else [a + b for a, b in zip(total, values)]
    return [_bf16_pair(total[2 * i], total[2 * i + 1]) for i in range(4)]


def _sum_bf16_scaled(rows, scales):
    total = None
    for words, bits in zip(rows, scales):
        scale = bits.bitcast(fx.Float32)
        values = _f32_pairs(words)
        if total is None:
            total = [v * scale for v in values]
        else:
            total = [fx.Float32(fx.fma(v, scale, t)) for v, t in zip(values, total)]
    return [_bf16_pair(total[2 * i], total[2 * i + 1]) for i in range(4)]


def _s_load(p, offset, count=1):
    ptr = rocdl.make_buffer_ptr(fxh._as_ptr(p, fx.Int32))
    return rocdl.s_buffer_load(ptr, offset, count=count)


def _keep(values):
    # Empty asm reading the values pins their loads here: LLVM would sink them to their first uses (latencies add up).
    from flydsl._mlir.dialects import llvm

    operands = [v.ir_value() for v in values]
    llvm.inline_asm(
        None, operands, "", ",".join(["s"] * len(operands)), has_side_effects=True
    )


def _pick(values, idx):
    v = values[0]
    for s in range(1, len(values)):
        v = (idx == fx.Int32(s)).select(values[s], v)
    return v


def _home(token, M, WORLD):
    local = M >> (WORLD.bit_length() - 1)
    home = fx.Int32(0)
    for s in range(1, WORLD):
        home = home + (token >= local * s).select(fx.Int32(1), fx.Int32(0))
    return home
