# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The w2h family's executor (kernels.md 1.7): the tiers ``plan.plan`` names ``*_w2h`` of a MegaMoeTPGfx942 layer whose
ModelLayer.w2h_modes holds its comm mode, launched through the layer (its _launch, workspace, weights, error bits and
wait limits): the decode (plan.HDecode), stream (plan.HStream; ar: in chunks) and prefill (plan.HPrefill) tiers."""

import importlib

import torch

from .. import cross_rank, hsplit, midag, plan, stream
from ..plan import HDecode, HStream
from . import decode, down_lm, down_s, gateup_lm, gateup_s, xfer
from . import entry as w2h_entry
from .spec import CHB, CHB_S, Spec, device_premises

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
        rows = getattr(layer._model, layer.cfg.comm_mode).rows
        self.decodes = any(isinstance(row, HDecode) for _, row in rows)  # its table's decode tier is the family's
        # its ar table's stream tier is the family's
        self.ar_streams = layer.cfg.comm_mode == "ar" and any(isinstance(row, HStream) for _, row in rows)
        self._dh = self._de = self._har = None

    def workspace(self):
        """Collective, once the layer has its workspace (after Workspace.add_entry): the buffers its tiers keep from
        the start -- the decode tier's state (ag_rs: Workspace.add_w2h_decode; ar: add_dhsplit's of DEST ("w2h_ar",
        topk + 1, I), no entry), the ar stream tier's (Workspace.add_w2h_ar: no first-batch collective, so CUDA graph
        capture needs no eager batch first)."""
        L = self.layer
        if self.decodes and L.cfg.comm_mode == "ar":
            key = (L._width(), L._weights.inter_padded)
            self._dh = L._ws.add_dhsplit(*key, ("w2h_ar", *key))
        elif self.decodes:
            # a state of its own: its Down workgroups' parity words are not decode.compile_decode_fused_h's, and the
            # decode kernels of the workspace's other layers count their Gate/Up tasks by their own topk
            self._dh, self._de = L._ws.add_w2h_decode(L._width(), L._weights.inter_padded)
        if self.ar_streams:
            # a chunk's rows (its table's last stream row): the landing's routes, the exit's units of 256 columns
            sp = self.spec
            tokens = min(L.cfg.max_local_tokens * sp.W, L._stream_end)
            units = tokens * (sp.HN // hsplit.CAT_UNIT_COLS)
            self._har = L._ws.add_w2h_ar(sp.COLS, sp.I, tokens * sp.COLS, sp.AROWB, units)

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
        -> home BF16 [M_r, H] (their output); ar: the batch's M rows, the same on every rank -> home [M, H]."""
        tier = c.plan.tier
        if tier == "decode_w2h":
            return self._decode(c, x, tw, ids, home)
        if tier == "stream_w2h":
            return (self._stream_ar if self.layer.cfg.comm_mode == "ar" else self._stream)(c, x, tw, ids, home)
        if tier == "prefill_w2h":
            return self._prefill(c, x, tw, ids, home)
        raise NotImplementedError(f"MegaMoeTPGfx942: the w2h family's {tier} tier")

    def _kernel(self, compile_fn, *args, **kw):
        return self.lm._kernel(compile_fn, self.layer.device.index, *args, **kw)

    def _land_bytes(self):
        # The stream landing's bytes a slot (Workspace.add_hland, built by the first of the workspace's ag_rs layers to
        # need it: the largest of theirs, layer._ws_mates): every route and shared row of each one's largest stream
        # batch; a layer's slot stride is its own.
        L = self.layer
        rows = L.cfg.max_local_tokens * L.cfg.world_size
        return max(min(rows, plan.stream_end(m, "ag_rs")) * (m.topk + 1)
                   * Spec(W=m.world, H=m.hidden, I=m.inter, E=m.experts, TOPK=m.topk).SROWB for m in L._ws_mates())

    def _decode(self, c, x, tw, ids, home):
        # plan.HDecode (kernels.md 3.2 A): the whole layer in one launch (decode.compile_decode): ag_rs this rank's
        # rows in (the entry fused in), their outputs into home; ar the batch's rows, its output into home.
        L, sp = self.layer, self.spec
        cfg, w, dh, e = L.cfg, L._weights, self._dh, self._de
        m, ar = x.shape[0], cfg.comm_mode == "ar"
        M = m if ar else sp.W * m
        assert L._sw2h[0].shape[2] == decode.shared_kp(sp.I), (L._sw2h[0].shape, sp.I)
        st = c.take("decode")
        kernel = self._kernel(decode.compile_decode, sp, **({"MODE": "ar", **dict(st.kw)} if ar else {}))  # PRE
        w1 = (w.w1, w.w1_delta, w.w1_scale, w.shared_w1, w.shared_w1_scale)
        sync = (dh.land, dh.ltab, dh.xtab, L._err, cfg.rank, L._limit_of(M), dh.gpar, dh.dpar)
        entry = () if ar else (e.etab, e.ecnt, e.pcnt, m)
        L._launch(st.label, kernel, x, ids, tw, *w1, *L._w2h_g, *L._sw2h, home, M, *sync, *entry)
        L._path.append(c.take("mark").label)
        return home

    def _stream(self, c, x_local, tw, ids, home):
        # plan.HStream (kernels.md 3.5 E2): the entry (quant_ag DIRECT) in the launch of the deterministic sort with
        # compact block starts (zeroing the chunk counters); gateup_s (the mid per 1 x 128 group into this rank's slot,
        # counting the chunks; its first workgroup submits the send: an SDMA queue to each peer POLLs the chunk counts,
        # COPYs this rank's compact rows of its landing slot to theirs, FENCEs their chunk flags); down_s (every rank's
        # slot, this rank's H / W columns of w2h, the shared expert's blocks on _sw2s: a route of every token, its weight
        # in the route rows);
        # the route sums of the other ranks' tokens (route_sum), pushed by SDMA to their home ranks (push); Y: this
        # rank's sums of its tokens, then every other rank's columns as they land. The workspace's landing, queues,
        # flags and counters on the first batch.
        L, sp = self.layer, self.spec
        cfg, ws, w, dev = L.cfg, L._ws, L._weights, L.device
        world, rank, hn, cols = sp.W, cfg.rank, sp.HN, sp.COLS
        m = x_local.shape[0]
        M = world * m
        limit = L._limit_of(M)
        st = c.take("entry_sort")
        kw = dict(st.kw)  # WGS, HEAD, BM
        block_m, head = kw["BM"], kw["HEAD"]
        xq, xs, ido, two = ws.entry_views(M, cols)
        n_sort = stream.stream_prep_sizes(M, cols, sp.E, block_m)[0]
        _, rows, blocks = stream.stream_prep_sizes(M, cols - 1, sp.E, block_m)
        rows, blocks = rows + -(-M // block_m) * block_m, blocks + -(-M // block_m)  # the shared expert's blocks first
        i32 = torch.int32
        sort = (torch.empty((rows,), dtype=i32, device=dev), torch.empty((rows,), dtype=torch.float32, device=dev),
                torch.empty((blocks,), dtype=i32, device=dev), torch.empty((2,), dtype=i32, device=dev))
        loc = torch.empty((M, cols), dtype=i32, device=dev)
        cs = torch.empty((blocks + 1,), dtype=i32, device=dev)
        ws.add_xag()
        ws.add_gcnt(midag.CH_MAX + L._midag_rows() // midag.ROWS)
        cap = min(cfg.max_local_tokens * world, L._stream_end) * cols  # the landing's rows a slot
        ws.add_hland(self._land_bytes())
        chunks = -(-blocks // CHB_S)
        assert M * cols <= cap and chunks <= midag.CH_MAX, (M, cap, chunks)
        grid = cross_rank.ag_grid(m, kw["WGS"])
        shared_wgs = -(-(-(-M // block_m) * block_m) // 256)
        assert grid <= cross_rank.AG_SORT_NWG and n_sort + shared_wgs < cross_rank.AG_SORT_GEN, (grid, n_sort, M)
        entry = self._kernel(w2h_entry.compile_entry_sort, sp, BM=block_m, HEAD=head)
        args = (ido, two, xq, *sort, loc, xq, xs, home, M, n_sort, rows, x_local, ids, tw, ws.qtab, ws.qepoch, L._err)
        L._launch(st.label, entry, *args, m, rank, limit, grid, cs, ws.gcnt, chunks)
        task_num = blocks
        land = ws.hland.view(-1)[rank * cap * sp.SROWB :]
        st = c.take("gateup_s")
        gu = self._kernel(gateup_s.compile_gateup_s, sp, BM=block_m, **dict(st.kw))  # HEAD, RXCD, AUX
        args = (xq, w.w1, w.w1_delta, land, sort[0], sort[2], sort[3], w.w1_scale, xs, M, w.shared_w1_s,
                w.shared_w1_scale)
        qsync = L._q_sync(task_num * sp.NF, "_qsyncs_g")  # the group pairs' words of blocks of 16 / 32 rows
        ag = () if head is None else (ws.qtab, ws.qepoch, L._err, m, rank, limit)
        send = (ws.gsdma.desc, ws.htab, ws.gepoch, rank, cap)
        L._launch(st.label, gu, *args, *ag, ws.gcnt, qsync, L._err, limit, cs, *send, task_num)
        st = c.take("down_s")
        down = self._kernel(down_s.compile_down_s, sp, BM=block_m, **dict(st.kw))  # DOWN_H, RXCD, AUX
        routes = torch.empty((task_num * block_m, hn), dtype=torch.bfloat16, device=dev)
        w2h = L._w2h_g
        args = (ws.hland, w2h[0], w2h[1], routes, *sort, w2h[2], M, ws.gflags, ws.gepoch, L._err, rank,
                cap * sp.SROWB, limit, cs, *L._sw2s, task_num)
        L._launch(st.label, down, *args)
        ws.add_push(cfg.max_local_tokens * hn * 2)
        need = cfg.max_local_tokens * world * hn
        if getattr(L, "_hs_stage", None) is None or L._hs_stage.numel() < need:
            L._hs_stage = torch.empty((need,), dtype=torch.bfloat16, device=dev)
        stage, wgs, stride = L._hs_stage[: M * hn].view(M, hn), 4 * sp.CUS, ws.gpush.shape[1]
        rs = self._kernel(hsplit.compile_route_sum, N=hn, TOPK=cols, COLS=cols, WGS=wgs, WORLD=world, TW=False)
        L._launch(c.take("route_sum").label, rs, routes, loc, routes, stage, M, rank)
        push = self._kernel(xfer.compile_push, sp, GROUP=0)
        L._launch(c.take("push").label, push, ws.gsdma.desc, stage, ws.gptab, ws.gepoch, rank, m * hn * 2, stride, 0)
        groups = ((0, hn, 0, midag.push_flag(world, 0)),)
        y = self._kernel(hsplit.compile_y, WORLD=world, NP=hn, STRIDE=stride, GROUPS=groups, TOPK=cols, COLS=cols,
                         TW=False, SH=False, WGS=wgs)
        args = (ws.gpush, home, home, ws.gflags, ws.gepoch, L._err, routes, loc, routes, M, rank, limit)
        L._launch(c.take("y").label, y, *args)
        return home

    def _stream_ar(self, c, x, tw, ids, out):
        # plan.HStream on an ar table (kernels.md 3.5 E3): c's chunks of the batch's rows (past its table's last row,
        # equal chunks of at most that many) -> out BF16 [M, H] on every rank. A chunk: stream_prep's sort (the shared
        # expert's blocks first) quantizing x; gateup_s ar (each route's mid row quantized per row into every rank's
        # landing slot of the call's parity, by route); down_s ar (every rank's rows by route as they land, this rank's
        # H / W columns of w2h, the shared blocks on _sw2s); the exit (each token's route sum of this rank's columns
        # to every rank, the landing's rows reset).
        limit = self.layer._limit_of(x.shape[0])
        while c.next == "chunk":
            part = slice(*dict(c.take("chunk").kw)["rows"])
            self._stream_ar_chunk(c, x[part], tw[part], ids[part], out[part], limit)
        return out

    def _stream_ar_chunk(self, c, x, tw, ids, out, limit):
        L, sp, har = self.layer, self.spec, self._har
        w, dev, rank = L._weights, L.device, L.cfg.rank
        M = x.shape[0]
        block_m, _, sort, loc, xq, xs = L._prep(c, x, tw, ids, out, None)
        task_num, slot = sort[2].numel(), har.land.shape[2]
        st = c.take("gateup_s")
        gu = self._kernel(gateup_s.compile_gateup_s, sp, BM=block_m, MODE="ar", **dict(st.kw))  # RXCD, AUX
        qsync = L._q_sync(task_num)  # the blocks' rows' words (stream.QSYNC_WORDS each, carried from call to call)
        args = (xq, w.w1, w.w1_delta, har.land[0, rank], sort[0], sort[2], sort[3], w.w1_scale, xs, M, w.shared_w1_s,
                w.shared_w1_scale)
        L._launch(st.label, gu, *args, qsync, qsync, L._err, limit, har.ptab, har.lpar, sp.W * slot, task_num)
        st = c.take("down_s")
        down = self._kernel(down_s.compile_down_s, sp, BM=block_m, MODE="ar", **dict(st.kw))  # DOWN_H, RXCD, AUX
        routes = torch.empty((task_num * block_m, sp.HN), dtype=torch.bfloat16, device=dev)
        w2h, par = L._w2h_g, har.lpar
        args = (har.land, w2h[0], w2h[1], routes, *sort, w2h[2], M, par, par, L._err, rank, slot, limit, sort[2])
        L._launch(st.label, down, *args, *L._sw2s, task_num)
        cat = self._kernel(hsplit.compile_cat_lamport, WORLD=sp.W, NP=sp.HN, COLS=sp.COLS, UNITS=har.upar.numel(),
                           ROWB=sp.AROWB)
        sync = (har.xtab, har.upar, L._err, M, rank, limit, har.land, par, slot)
        L._launch(c.take("cat").label, cat, loc, routes, out, *sync)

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
        ws.add_xorder(max(m.experts for m in L._ws_mates()))  # its x_order's [W, E] rows within the workspace's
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
        groups = c.plan.row.groups
        # A group's route sums and push before the last on the side stream, beside the next group's Down (its columns
        # of cout disjoint), where the last group is a round of its own (its CB unlike the one before's); with whole
        # rounds the last Down is a trimmed round, too short to hide them: each group's on the current stream.
        beside, last = groups[-2][0] != groups[-1][0], len(groups) - 1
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
            nb = m * cols * 2
            push = self._kernel(xfer.compile_push, sp, GROUP=gi)
            # beside: the current stream waits for the side one's before the last push (one SDMA submitter at a time)
            side = beside and gi < last
            if side:
                done = torch.cuda.Event()
                done.record(local.current)
                local.side.wait_event(done)
            elif beside:
                local.current.wait_stream(local.side)
            with torch.cuda.stream(local.side if side else local.current):
                L._launch(c.take("route_sum").label, rs, cout, loc, two, stage, M, rank)
                L._launch(c.take("push").label, push, ws.gsdma.desc, stage, ws.gptab, ws.gepoch, rank, nb, stride,
                          off)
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
