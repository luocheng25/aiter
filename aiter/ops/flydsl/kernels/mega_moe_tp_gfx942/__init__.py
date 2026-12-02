# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Kernels and host-side helpers of ``MegaMoeTPGfx942`` (``aiter.ops.flydsl.mega_moe_tp_gfx942``), gfx942.

FlyDSL kernels of the fused cross-rank sums (``decode_tp``, ``sum_tp``, ``tp_reduce``, ``down_tp``, ``quant_ag_tp``) and
their shared device helpers (``common_tp``); host side: the layer's symmetric workspace and registry
(``layer_workspace``), its communicator (``layer_comm``) and the SDMA queues (``sdma``).

Subpackage ``a8w4``: the A8W4 MoE op every rank runs (``moe_op``) and its FlyDSL kernels (``*_a8w4``).
"""
