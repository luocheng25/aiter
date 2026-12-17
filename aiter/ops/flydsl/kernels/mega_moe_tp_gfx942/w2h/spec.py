# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The w2h family's shape (kernels.md 1.6): Spec, the constants its kernels derive from it, w2h's K blocks and the
family's premises (plan.check)."""

import dataclasses

from .. import sdma

WORLDS = (4, 8)  # the ranks: an SDMA queue a peer, a wave each (xfer.py)
CB_CHOICES = (128, 256)  # columns of a down_lm item
CHB = 64  # sorted blocks of a prefill mid all-gather chunk (xfer.compile_send, gateup_lm's counts)
CHB_S = 32  # sorted blocks of a stream mid all-gather chunk (xfer.compile_send CS, gateup_s's counts)
XROWS_MAX = 768  # rows of an x all-gather chunk at most (xfer.compile_x_send)
# The ar stream tier's landing bytes nothing wrote yet (gateup_s / down_s MODE "ar"): four FP8 NaN of e4m3fnuz, never a
# quantized mid word (_pack_fp8x4 maps 0x80 to 0) nor a (positive) row scale.
AR_SENTINEL = 0x80808080


def ar_ptab_words(WORLD):
    """int32 words of gateup_s MODE "ar"'s peer table (an int64 a peer, padded to whole scalar loads)."""
    return 4 * -(-2 * (WORLD - 1) // 4)


@dataclasses.dataclass(frozen=True)
class Spec:
    """A layer's shape as the family's kernels take it: W ranks, hidden H, this rank's I (a multiple of 64), E routed
    experts, TOPK routed columns (then the shared expert's), the Gate/Up activation ACT (common.ACTS) with its limit
    LIMIT (0: none), the device's CUS compute units on XCDS XCDs."""

    W: int
    H: int
    I: int  # noqa: E741 (the intermediate size, as everywhere in this package)
    E: int
    TOPK: int
    ACT: str = "swiglu"
    LIMIT: float = 0.0
    CUS: int = 304
    XCDS: int = 8

    @property
    def COLS(self):
        return self.TOPK + 1

    @property
    def HN(self):
        """This rank's columns of H (w2h's rows)."""
        return self.H // self.W

    @property
    def NF(self):
        """Full 128-K groups of a rank's I slice."""
        return self.I // 128

    @property
    def T(self):
        """K of its tail group (0 or 64)."""
        return self.I % 128

    @property
    def NG(self):
        """Its 1 x 128 groups (the tail one 64 wide)."""
        return self.NF + (self.T > 0)

    @property
    def KBLK(self):
        """128-K blocks of w2h: every rank's full groups, then the tail groups two a block."""
        return self.W * self.NF + (self.W // 2 if self.T else 0)

    @property
    def ROWB(self):
        """Bytes of a prefill landing row: I FP8, then NG f32 group scales (gateup_lm.land_row_bytes)."""
        return self.I + 4 * self.NG

    @property
    def SROWB(self):
        """Bytes of a stream landing row: I FP8, then NG f32 group scales, padded to an odd multiple of 16 (16-byte LDS
        reads of 16 rows on distinct banks)."""
        pieces = -(-self.ROWB // 16)
        return 16 * (pieces + 1 - pieces % 2)

    @property
    def AROWB(self):
        """Bytes of an ar stream landing row: I FP8, then 16 bytes of the row's f32 scale and zeros (an odd multiple of
        16, I / 16 being even)."""
        return self.I + 16

    @property
    def XROWS(self):
        """Rows of an x all-gather chunk: a COPY of at most sdma.CHUNK bytes, a multiple of 64."""
        return min(XROWS_MAX, sdma.CHUNK // self.H // 64 * 64)

    @property
    def THREADS(self):
        """Threads of the SDMA kernels: wave k submits to peer rank + 1 + k (k < W - 1)."""
        return 64 * self.W


def k_groups(spec, kb):
    """(rank slot, group) of each half of w2h's 128-K block kb: one full group, or (T 64) two ranks' tail groups."""
    full = spec.W * spec.NF
    if kb < full:
        return [divmod(kb, spec.NF)]
    t = kb - full
    return [(2 * t, spec.NF), (2 * t + 1, spec.NF)]


def premises(W, H, I, E, prefill):  # noqa: E741
    """(ok, premise) pairs of the family's kernels on a layer of this shape (prefill: it has prefill rows)."""
    from .xfer import E_MAX  # xfer imports this module

    return (
        (W in WORLDS, f"w2h: world one of {WORLDS}"),
        (I % 64 == 0 and (I % 128 == 0 or W % 2 == 0), "w2h: I a multiple of 64"),
        (H // W % 128 == 0, "w2h: H / world in 128-column blocks"),
        (not prefill or H % 512 == 0, "w2h prefill: H a multiple of 512"),
        (not prefill or E <= E_MAX, f"w2h prefill: at most xfer.E_MAX ({E_MAX}) experts"),
        (not prefill or 64 * H <= sdma.CHUNK, "w2h prefill: 64 rows of H bytes within sdma.CHUNK"),
    )


def stream_premises(W, H, I):  # noqa: E741
    """(ok, premise) pairs of the family's stream kernels (gateup_s, down_s) on a layer of this shape."""
    return ((I <= 1024, "w2h stream: I at most 1024 (at most 8 workgroups of a 1 x 128 group a block)"),)


def ar_premises(W, H):
    """(ok, premise) pairs of the family's ar stream tier (gateup_s / down_s MODE "ar", hsplit.compile_cat_lamport)."""
    from .hsplit import CAT_UNIT_COLS as unit  # hsplit imports this module (through xfer)

    return ((H // W % unit == 0, f"w2h ar: H / world a multiple of hsplit.CAT_UNIT_COLS ({unit})"),)


def device_premises(cus, xcds):
    """(ok, premise) pairs of the device: gateup_lm's XCD queues and down_lm's XCD chunks."""
    return (
        (xcds in (1, 2, 4, 8) and cus % xcds == 0, "w2h: XCDs a power of two <= 8 dividing the CUs"),
    )


def land_bytes(spec, rows):
    """Bytes of a prefill landing slot of rows sorted rows (a multiple of 64); the kernels address within a slot (two
    for a tail block) with 32-bit offsets."""
    return rows * spec.ROWB
