# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""MegaMoeTPGfx942 against hybrid-eval's EP MegaMoEGfx942 (tingqli/aiter tmp/mega-gfx942-hybrid-eval 5377daea3a, a8w4
over MORI, no shared expert; its tree in $MEGA_TP_HYBRID_SRC) on DP cases, alternating call by call with the test
file's protocol: ours, hybrid-eval on its fastest passing path, and hybrid-eval + our shared expert chain serially.
python bench_mega_moe_tp_gfx942.py --cases pro_dp8_m512 ... (one DP shape per process)."""

import argparse
import importlib
import importlib.abc
import importlib.util
import os
import re
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_mega_moe_tp_gfx942 as T

PACKAGE, OWN, ENV = "_mega_moe_hybrid", re.compile(r"kernels\.mega_moe_gfx942(\.[\w.]+)?"), "MEGA_TP_HYBRID_SRC"
LAYERS = {(7168, 3072): (384, (6,))}
ARMS = ("ours", "hybrid", "hybrid+shared")


class TreeLoader(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """<package>.<name> from src (another tree's aiter/ops/flydsl): own modules and those differing from this tree's
    from src (aiter.ops.flydsl. -> package), the others aliases of this tree's identical modules."""

    def __init__(self, package, src, tree):
        self.package, self.src, self.tree, self.aliases, self.specs = package, Path(src), Path(tree), {}, {}

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.package and not fullname.startswith(self.package + "."):
            return None
        rel = fullname[len(self.package) + 1 :]
        base = self.src.joinpath(*rel.split(".")) if rel else self.src
        if (base / "__init__.py").is_file():
            return importlib.util.spec_from_file_location(
                fullname, base / "__init__.py", loader=self, submodule_search_locations=[str(base)])
        file, tree = base.with_suffix(".py"), self.tree.joinpath(*rel.split(".")).with_suffix(".py")
        if not file.is_file():
            return None
        if tree.is_file() and tree.read_bytes() == file.read_bytes() and not OWN.fullmatch(rel):
            self.aliases[fullname] = "aiter.ops.flydsl." + rel
        return importlib.util.spec_from_file_location(fullname, file, loader=self)

    def create_module(self, spec):
        if spec.name not in self.aliases:
            return None
        module = importlib.import_module(self.aliases[spec.name])
        self.specs[spec.name] = module.__spec__
        return module

    def exec_module(self, module):
        name = module.__spec__.name
        if name in self.aliases:
            module.__spec__ = self.specs[name]
        elif name != self.package:
            text = Path(module.__spec__.origin).read_text(encoding="utf-8")
            src = re.sub(r"\baiter\.ops\.flydsl\.", self.package + ".", text)
            exec(compile(src, module.__spec__.origin, "exec"), module.__dict__)  # noqa: S102


def _hybrid():
    import aiter.ops.flydsl as tree

    if PACKAGE not in sys.modules:
        sys.meta_path.insert(0, TreeLoader(PACKAGE, Path(os.environ[ENV]) / "aiter" / "ops" / "flydsl",
                                           Path(tree.__file__).parent))
        importlib.import_module(f"{PACKAGE}.kernels.mega_moe_gfx942.protocol").LAYERS.update(LAYERS)
    pkg = f"{PACKAGE}.kernels.mega_moe_gfx942"
    return importlib.import_module(f"{pkg}.mega_moe").MegaMoEGfx942, importlib.import_module(f"{pkg}.routes")


def _job_hyb_setup(state, shape, small):
    """Ours (the test file's bench setup), hybrid-eval on this rank's E / world experts at full I (the TP slices put
    together) and MORI shmem."""
    import mori.shmem as ms

    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

    info = T._job_bench_setup(state, shape)
    s, raw = T.SHAPES[shape], state.layers[shape][1]
    group, cpu, e = *state.tp[s.world], s.E // s.world
    full = {}
    for name in ("w1", "w1_scale", "w2", "w2_scale"):
        t = raw[name].view(torch.uint8)
        got = [torch.empty_like(t[:e]) for _ in range(s.world)]
        dist.all_to_all(got, list(t.reshape(s.world, e, *t.shape[1:]).unbind(0)), group=group)
        half = t.shape[1] // 2
        full[name] = torch.cat([g[:, :half] for g in got] + [g[:, half:] for g in got], 1) if name[1] == "1" else \
            torch.cat(got, 2)
    if state.mori is None:
        os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", "16G")
        uid = [ms.shmem_get_unique_id() if state.rank == 0 else None]
        dist.broadcast_object_list(uid, src=0, group=cpu)
        ms.shmem_init_attr(ms.MORI_SHMEM_INIT_WITH_UNIQUEID, state.rank, s.world, uid[0])
        state.mori = ms
    Mega, routes = _hybrid()
    fp4, e8m0 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu
    w = Mega.prepare_weights(shuffle_weight_a16w4(full["w1"].view(fp4), 16, False),
                             shuffle_scale_a16w4(full["w1_scale"].flatten(0, 1).view(e8m0), e, False),
                             shuffle_weight_a16w4(full["w2"].view(fp4), 16, False),
                             shuffle_scale_a16w4(full["w2_scale"].flatten(0, 1).view(e8m0), e, False))
    kw = dict(zip(("w1", "w1_scale", "w2", "w2_scale"), w), rank=state.rank, world_size=s.world, model_dim=s.H)
    kw |= {"inter_dim": s.I * s.world, "experts": s.E, "topk": s.topk, "max_tok_per_rank": T.MAX_TOKENS // s.world}
    while True:
        try:
            mega = Mega(**kw, swiglu_limit=T.LIMIT, small_m_mtprs=(small,) if small else (), x_quant="per_token")
            break
        except ValueError:
            if not small:
                raise
            small //= 2
    state.bench |= {"full": full, "hyb": (mega, routes), "small": small}
    return info | {"hybrid": f"policy={mega.route_policy} x_quant={mega.x_quant} small_M<={small}"}


def _job_hyb(state, case, warmup, iters, select_iters):
    """Per call: a 512 MiB flush, an idle gap and the ranks' alignment, the arms rotating; per call the slowest rank;
    every output checked (FP32: ours' as the test file's, hybrid-eval's with its numerics -- x per token, the
    intermediate per 1 x 128 group of the full I --, + our shared expert's; ours a second call bitwise)."""
    from aiter.ops.flydsl import mega_moe_tp_gfx942 as L
    from aiter.ops.flydsl.kernels.mega_moe_tp_gfx942 import common

    shape, M = T.parse_case(case)
    s, b, dev = T.SHAPES[shape], state.bench, state.device
    (layer, raw, shared), (mega, routes), group = state.layers[shape], b["hyb"], state.tp[s.world][0]
    mine = slice(state.rank * M, (state.rank + 1) * M)
    fulls = [state.inputs(shape, s.world * M, g) for g in range(T.GROUPS)]
    args = [tuple(t[mine] for t in full) for full in fulls]
    eargs = [(x, tw[:, : s.topk].contiguous(), ids[:, : s.topk].contiguous()) for x, tw, ids in args]
    w1, s1, w2, s2 = layer._shared_full
    xq, xs = torch.empty((M, s.H), dtype=torch.float8_e4m3fnuz, device=dev), torch.empty(M, device=dev)
    gate_up = torch.empty((M, w1.shape[0]), dtype=torch.bfloat16, device=dev)
    mq, msc = torch.empty((M, w2.shape[1]), dtype=torch.float8_e4m3fnuz, device=dev), torch.empty((M, 1), device=dev)
    loc, sh_out = torch.empty((M, s.topk + 1), dtype=torch.int32, device=dev), torch.empty_like(args[0][0])
    quant = L._kernel(common.compile_row_quant_fp8, dev.index, s.H, "bf16")
    mid = L._kernel(common.compile_shared_mid, dev.index, I=w1.shape[0] // 2, KP=w2.shape[1], COLS=s.topk + 1,
                    E=s.E, SWIGLU_LIMIT=T.LIMIT, ACT=layer._model.act, LANES=64)

    def shared_chain(g):
        x, tw, ids = args[g]
        layer._launch("q", quant, x, xq, xs, M)
        L._shared_gemm(xq, w1, xs.view(M, 1), s1, gate_up, L._shared_chunk(M, s.H))
        layer._launch("mid", mid, gate_up, ids, tw, mq, msc, loc, M, 0)
        L._shared_gemm(mq, w2, msc, s2, sh_out)
        return sh_out

    def hyb(path):
        if path == routes.SMALL_M:
            return lambda g: mega.forward_small_m(*eargs[g], max_tokens=M)
        return lambda g: mega.forward(*eargs[g], route=path)

    def timed(impls, n, last):
        names, events = list(impls), {a: [] for a in impls}
        host = {a: T.host_us(lambda g, f=f: (b["barrier"](), f(g)), b["cycles"]) for a, f in impls.items()}
        idle = torch.tensor([max(T.IDLE_US, 2 * max(host.values()))], dtype=torch.float64)
        dist.all_reduce(idle, op=dist.ReduceOp.MAX, group=state.tp[s.world][1])
        state.settle(shape)
        for i in range(n):
            for a in names[i % len(names) :] + names[: i % len(names)]:
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                b["flush"].zero_()
                torch.cuda._sleep(int(idle.item() * b["cycles"]))
                b["barrier"]()
                start.record()
                y = impls[a](i % T.GROUPS)
                end.record()
                last[a][i % T.GROUPS] = y if a == "ours" else y.clone()
                events[a].append((start, end))
        torch.cuda.synchronize(dev)
        t = torch.tensor([[x.elapsed_time(y) * 1e3 for x, y in events[a]] for a in names], device=dev).double()
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
        return {a: statistics.median(v) for a, v in zip(names, t.tolist())}

    def warm(impls):
        for i in range(warmup):
            for f in impls.values():
                b["barrier"]()
                f(i % T.GROUPS)
            state.settle(shape)

    def ep_ref(g, shared_too=False):
        x, tw, ids = fulls[g]
        e, first = s.E // s.world, state.rank * (s.E // s.world)
        local = torch.where((ids[:, : s.topk] >= first) & (ids[:, : s.topk] < first + e), ids[:, : s.topk] - first, -1)
        w = (b["full"]["w1"], b["full"]["w1_scale"], b["full"]["w2"], b["full"]["w2_scale"])
        out = T.reference(x, *w, tw[:, : s.topk], local, "f32g")
        if shared_too:
            h = T.quant_rows_fp8(x) @ T.dequant_fp8(*shared[:2]).T
            y = T.quant_rows_fp8(T._swiglu(h)) @ T.dequant_fp8(*shared[2:]).T
            out += y * torch.where((ids[:, 0] >= 0) & (ids[:, -1] == s.E), tw[:, -1].float(), 0.0).unsqueeze(-1)
        dist.all_reduce(out, group=group)
        return out[mine]

    cands = {p: hyb(p) for p in (routes.MAIN, routes.HYBRID) + ((routes.SMALL_M,) if M <= b["small"] else ())}
    warm(cands)
    last = {a: [None] * T.GROUPS for a in cands}
    sel, ref0 = timed(cands, select_iters, last), ep_ref(0)
    bad = torch.tensor([float(not T.check(last[p][0], ref0)["ok"]) for p in cands], device=dev)
    dist.all_reduce(bad, op=dist.ReduceOp.MAX, group=group)
    good = [p for p, x in zip(cands, bad.tolist()) if not x] or list(cands)
    path = min(good, key=sel.get)
    impls = {"ours": lambda g: layer.forward(*args[g]), "hybrid": cands[path]}
    impls["hybrid+shared"] = lambda g: cands[path](g) + shared_chain(g)
    warm(impls)
    ours_path, last = ">".join(layer.last_path), {a: [None] * T.GROUPS for a in impls}
    us = timed(impls, iters, last)
    flags = {a: [0.0, 0.0] for a in impls}
    for g, full in enumerate(fulls):
        refs = {"ours": T.group_reference(state, shape, raw, shared, full, T._mid(ours_path))[mine]}
        refs |= {"hybrid": ep_ref(g), "hybrid+shared": ep_ref(g, True)}
        for a, f in impls.items():
            r, y = T.check(last[a][g], refs[a]), last[a][g].clone()
            same = a != "ours" or torch.equal(f(g), y)
            flags[a] = [max(flags[a][0], float(not r["ok"] or not same)), max(flags[a][1], r["err_ratio"])]
    t = torch.tensor([v for a in impls for v in flags[a]] + [float(layer.poll_errors())], device=dev).double()
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
    t = t.tolist()
    ok = {a: not t[2 * i] and (a != "ours" or not t[-1]) for i, a in enumerate(impls)}
    return {"us": us, "ok": ok, "path": path, "select": sel, "policy": mega.route(max_tokens=M), "ours_path": ours_path}


def worker(rank, world, port, tasks, results, ppid):
    T._job_hyb_setup, T._job_hyb = _job_hyb_setup, _job_hyb
    T._worker_main(rank, world, port, tasks, results, ppid)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", nargs="+", default=[f"pro_dp8_m{1 << i}" for i in range(13)])
    ap.add_argument("--small", type=int, default=512, help="hybrid-eval's small_M up to this many tokens a rank")
    ap.add_argument("--iters", type=int, default=T.ITERS)
    ap.add_argument("--warmup", type=int, default=T.WARMUP)
    ap.add_argument("--select-iters", type=int, default=8, help="calls a hybrid-eval path when picking the fastest")
    a = ap.parse_args()
    shapes = {T.parse_case(c)[0] for c in a.cases}
    if len(shapes) != 1 or T.SHAPES[next(iter(shapes))].mode != "ag_rs" or not os.environ.get(ENV):
        ap.error(f"one DP shape per process (MORI shmem is initialized once), and ${ENV}")
    shape, src = shapes.pop(), os.environ[ENV]
    commit = (Path(src) / "COMMIT").read_text().strip() if (Path(src) / "COMMIT").is_file() else "?"
    print(f"INFO hybrid-eval {src} ({commit}) cases={a.cases} small={a.small} iters={a.iters}", flush=True)
    T._worker_main = worker
    began, rows, failures, p = time.time(), [], [], T.Pool()
    try:
        if p.start() != "gfx942":
            raise SystemExit(f"gfx942 only (found {p.gfx})")
        if p.world < T.SHAPES[shape].world:
            raise SystemExit(f"{shape} needs {T.SHAPES[shape].world} GPUs, the pool has {p.world}")
        print(f"INFO side stream {max(p.run('side_streams'))} ms", flush=True)
        print(f"INFO setup {p.run('hyb_setup', timeout=3600, shape=shape, small=a.small)[0]}", flush=True)
        for case in sorted(a.cases, key=lambda c: T.parse_case(c)[1]):
            r = p.run("hyb", timeout=3600, case=case, warmup=a.warmup, iters=a.iters, select_iters=a.select_iters)[0]
            us, ok = r["us"], r["ok"]
            failures += [f"{case}:{arm}" for arm in ARMS if not ok[arm]]
            sel = " ".join(f"{k}={v:.1f}" for k, v in r["select"].items())
            print(f"HYB case={case} ours={us['ours']:.2f} hybrid={us['hybrid']:.2f} hybrid+shared="
                  f"{us['hybrid+shared']:.2f} ours/hybrid={us['ours'] / us['hybrid']:.3f} ours/(hybrid+shared)="
                  f"{us['ours'] / us['hybrid+shared']:.3f} path={r['path']} policy={r['policy']} select=[{sel}] "
                  f"ok={','.join(f'{k}:{int(v)}' for k, v in ok.items())} ours_path={r['ours_path']}", flush=True)
            rows.append((case, r))
        p.close()
    finally:
        p.kill()
    print("| case | ours µs | hybrid-eval µs (path) | hybrid-eval + shared µs | ours ÷ hybrid | ours ÷ (hybrid + shared) |")
    print("|---|---|---|---|---|---|")
    for case, r in rows:
        us = r["us"]
        print(f"| {case} | {us['ours']:.1f} | {us['hybrid']:.1f} ({r['path']}) | {us['hybrid+shared']:.1f} | "
              f"{us['ours'] / us['hybrid']:.3f} | {us['ours'] / us['hybrid+shared']:.3f} |")
    print(f"INFO done in {time.time() - began:.0f}s failures={failures}", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
