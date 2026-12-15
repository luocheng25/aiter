# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The w2h family's executor (kernels.md 1.7): the tiers ``plan.plan`` names ``*_w2h`` of a MegaMoeTPGfx942 layer whose
ModelLayer.w2h_modes holds its comm mode, launched through the layer (its _launch, workspace, weights, error bits and
wait limits). M1: the prefill tier (plan.HPrefill); the decode and stream tiers come with their kernels."""

import importlib

import torch

from .. import cross_rank, hsplit, midag
from . import down_lm, gateup_lm, xfer
from .spec import CHB, Spec, device_premises

_LAYER = "aiter.ops.flydsl.mega_moe_tp_gfx942"


class Executor:
    """The w2h tiers of ``layer`` (a MegaMoeTPGfx942 whose comm mode its ModelLayer.w2h_modes holds). Raises
    ValueError for a device its kernels cannot run on (device_premises)."""

    def __init__(self, layer):
        self.layer, self.lm = layer, importlib.import_module(_LAYER)
        cus, xcds = self.lm._cu_count(layer.device), layer._model.xcds
        unmet = [premise for ok, premise in device_premises(cus, xcds) if not ok]
        if unmet:
            raise ValueError(f"MegaMoeTPGfx942: {layer._model.name} on {cus} CUs / {xcds} XCDs: {'; '.join(unmet)}")
        self._spec = None

    @property
    def spec(self):
        """The layer's Spec (its weights' padded I)."""
        L = self.layer
        if self._spec is None:
            cfg, w = L.cfg, L._weights
            self._spec = Spec(W=cfg.world_size, H=cfg.model_dim, I=w.inter_padded, E=w.experts, TOPK=cfg.topk,
                              ACT=L._model.act, LIMIT=L._limit, CUS=self.lm._cu_count(L.device), XCDS=L._model.xcds)
        return self._spec

    def run(self, c, x, tw, ids, home):
        """The batch of plan cursor c: this rank's M_r rows x BF16 [M_r, H], routing tw f32 / ids int32 [M_r, topk + 1]
        -> home BF16 [M_r, H] (their output)."""
        tier = c.plan.tier
        if tier == "prefill_w2h":
            return self._prefill(c, x, tw, ids, home)
        raise NotImplementedError(f"MegaMoeTPGfx942: the w2h family's {tier} tier")

    def _kernel(self, compile_fn, *args, **kw):
        return self.lm._kernel(compile_fn, self.layer.device.index, *args, **kw)

    def _entry(self, c, x, tw, ids, local):
        # The prefill entry: this rank's rows quantized into its slot of the entry inbox (also the shared chain's),
        # ordered by least routed expert (x_order) and sent by SDMA (x_send); quant_ag sends the scales and routing
        # (HEAD 0) and publishes x_order's tables. -> the inbox views (xq, xs, ids, tw) of the whole batch.
        L, sp = self.layer, self.spec
        cfg, ws, dev = L.cfg, L._ws, L.device
        m, width, H, rank = x.shape[0], ids.shape[1], sp.H, cfg.rank
        M = sp.W * m
        xq, xs, ido, two = ws.entry_views(M, width)
        own = slice(rank * m, (rank + 1) * m)
        local.quantized(*L._quantize(x, m, H, "bf16", c.take("own_quant").label, (xq[own], xs[own])))
        L._midag_ws()  # the landing, queues and flags (collective, the first batch)
        ws.add_xorder(sp.E)
        perm, limit = ws.xperm[:m], L._limit_of(M)
        order = self._kernel(midag.compile_x_order, WORLD=sp.W, TOPK=sp.TOPK, COLS=width, E=sp.E)
        L._launch(c.take("x_order").label, order, ids, perm, ws.xtab, rank, m)
        rows, src = xq[own].view(torch.int64), ws.xstage[:m]
        torch.index_select(rows, 0, perm, out=src.view(torch.int64))
        send = self._kernel(xfer.compile_x_send, sp)
        L._launch(c.take("x_send").label, send, ws.gsdma.desc, src, ws.qtab, ws.gtab, ws.gepoch, L._err, rank, m, limit)
        st = c.take("quant_ag")
        grid = cross_rank.ag_grid(m, dict(st.kw)["WGS"])
        ag = cross_rank.compile_quant_ag(WORLD=sp.W, H=H, WIDTH=width, DIRECT=True, PREQ=True, HEAD=0)
        args = (x, ids, tw, xq, xs, ido, two, ws.qtab, ws.qepoch, L._err, m, rank, limit, grid)
        L._launch(st.label, ag, *args)
        return xq, xs, ido, two

    def _prefill(self, c, x_local, tw, ids, home):
        # plan.HPrefill (kernels.md 3.5 E): the entry (x all-gathered by SDMA in least-expert order); the whole shared
        # expert of this rank's rows on the side stream (_SharedLocal); the deterministic sort; send (an SDMA queue to
        # each peer POLLs the chunk counts, COPYs this rank's rows of its landing slot to theirs, FENCEs their flags);
        # gateup_lm (items of 2 sorted blocks of an expert x one 128-column group in sorted order, each once its
        # expert's x rows landed; FP8 and 1 x 128 group scales into the slot, counting the chunks); per column group
        # down_lm (every landed row, the whole K, this rank's H / W columns: routes' first rows as [rows, H / W]),
        # the route sums of the other ranks' tokens (route_sum), pushed by SDMA to their home ranks (push); Y: this
        # rank's sums of its tokens, then every other rank's columns as they land, each + the shared expert's rows.
        L, sp = self.layer, self.spec
        cfg, ws, w, dev = L.cfg, L._ws, L._weights, L.device
        world, rank, hn = sp.W, cfg.rank, sp.HN
        m = x_local.shape[0]
        M = world * m
        limit = L._limit_of(M)
        local = self.lm._SharedLocal(L, c, x_local, ids, tw)
        xq, xs, ido, two = self._entry(c, x_local, tw, ids, local)
        loc = local.launch(M, 64)
        _, _, sort, loc, xq, xs = L._prep(c, xq, two, ido, home, xs, loc, counts=c.take("prep_count"))
        routes, grid = local.routes, sort[2].numel()
        rows = grid * 64
        assert ws.growb == sp.ROWB and ws.grows % 64 == 0, (ws.growb, sp.ROWB, ws.grows)
        assert midag.chunks_max(ws.grows, CHB) <= midag.CH_MAX, ws.grows
        send = self._kernel(xfer.compile_send, sp)
        L._launch(c.take("send").label, send, ws.gsdma.desc, sort[3], ws.gcnt, ws.gtab, ws.gepoch, L._err, rank,
                  ws.grows, limit)
        land = ws.gland.view(-1)[rank * ws.grows * sp.ROWB :]
        # the XCD queues' ticket counters: zero once here, the kernel leaves them zero
        if getattr(L, "_gu_tick", None) is None:
            L._gu_tick = torch.zeros((gateup_lm.TICK_WORDS,), dtype=torch.int32, device=dev)
        gu = (xq, w.w1, w.w1_delta, land, ws.gcnt, sort[0], sort[2], sort[3], w.w1_scale, xs, L._gu_tick, ws.xrow,
              ws.xneed, ws.gflags, ws.gepoch, L._err, M, rank, limit)
        L._launch(c.take("gateup_lm").label, self._kernel(gateup_lm.compile_gateup_lm, sp), *gu)
        tiles = torch.empty((grid,), dtype=torch.int32, device=dev)
        n_tiles = torch.empty((1,), dtype=torch.int32, device=dev)
        st = c.take("lm_tiles")
        P = dict(st.kw)["P"]  # down_lm's row tiles of 64 x P rows
        L._launch(st.label, self._kernel(hsplit.compile_lm_tiles, E=sp.E, P=P), sort[2], sort[3], tiles, n_tiles)
        local.down()
        cout = routes[:rows].view(-1)[: rows * hn].view(rows, hn)
        w2h, sync = L._w2h_g, (ws.gflags, ws.gepoch, L._err)
        ws.add_push(cfg.max_local_tokens * hn * 2)
        stride = ws.gpush.shape[1]
        # The route sums' stage outlives the call: this rank's pushes may still read it when the call returns (the
        # peers wait for them, this rank does not); the next call writes it only after every peer's next Gate/Up.
        need = cfg.max_local_tokens * world * hn
        if getattr(L, "_hs_stage", None) is None or L._hs_stage.numel() < need:
            L._hs_stage = torch.empty((need,), dtype=torch.bfloat16, device=dev)
        landed, off, cus = [], 0, sp.CUS
        while c.next == "down_lm":
            st = c.take("down_lm")
            kw = dict(st.kw)  # CB, CB0, NCB, WHOLE
            gi, col0, cols = len(landed), kw["CB0"] * kw["CB"], kw["NCB"] * kw["CB"]
            lm = self._kernel(down_lm.compile_down_lm, sp, P=P, **kw)
            args = (ws.gland, w2h[0], w2h[1], cout, sort[0], sort[2], w2h[2], tiles, n_tiles, *sync, M, rank, ws.grows)
            L._launch(st.label, lm, *args, limit)
            stage = L._hs_stage[M * col0 : M * (col0 + cols)].view(M, cols)
            rs = self._kernel(hsplit.compile_route_sum, N=cols, TOPK=sp.TOPK, COLS=loc.shape[1], WGS=4 * cus,
                              WORLD=world, PITCH=hn, COL0=col0)
            L._launch(c.take("route_sum").label, rs, cout, loc, two, stage, M, rank)
            nb = m * cols * 2
            push = self._kernel(xfer.compile_push, sp, GROUP=gi)
            L._launch(c.take("push").label, push, ws.gsdma.desc, stage, ws.gptab, ws.gepoch, rank, nb, stride, off)
            landed.append((gi, off, col0, cols))
            off += nb
        groups = tuple((col0, cols, off, midag.push_flag(world, gi)) for gi, off, col0, cols in landed)
        y = self._kernel(hsplit.compile_y, WORLD=world, NP=hn, STRIDE=stride, GROUPS=groups, TOPK=sp.TOPK,
                         COLS=loc.shape[1], WGS=4 * cus)
        # The side stream writes routes' shared rows and loc's last column; before Y the current stream reads neither
        # (route_sum: loc's routed slots only), so Y is where it waits for the chain.
        local.join()
        args = (ws.gpush, routes[rows : rows + m], home, ws.gflags, ws.gepoch, L._err, cout, loc, two, M, rank, limit)
        L._launch(c.take("y").label, y, *args)
        L._path.append(c.take("mark").label)
        return home
