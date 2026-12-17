"""The Axilrod-Teller-Muto three-body term of D3 and D4 on the CPU, as lane kernels.

The kernels here run through :mod:`xnn.common.cpu_kernels` (translated to C++ loops that OpenMP threads
share). They count the triangles as :mod:`~xnn.common.models.dispersion_fast.atm` does, from the same
center-sorted edge list and its launches (:func:`~xnn.common.models.dispersion_fast.atm.plan_triplets`),
but a program is one edge ``j -> c`` of a center: its lanes walk the later edges ``k -> c`` of that center,
one triangle per lane and step. A lane outside the cutoffs skips the rest of its step, the terms of the
program's own edge are summed in registers and written once, and a thread's adds to the other edges and atoms
go to buffers of its own. :func:`~xnn.common.models.dispersion_fast.lanes_apply` says where they serve, and
:func:`~xnn.common.models.dispersion_fast.lane_threads` on how many threads.

The pair ``C6`` come from a dense ``(N, N)`` matrix, and the gradient kernel returns the derivative with
respect to each of its entries in a matrix of the same shape (one per thread while it runs, freed afterwards
above :data:`KEEP_BYTES`). The factor form
of the GPU kernels (``C6 = f g^T``) enters through the matrix products in :func:`energies` and
:func:`gradients`, so :class:`~xnn.common.models.dispersion_fast.atm._ATMEnergy` serves both devices with the
same derivatives: the gradient kernel's tangent (generated in
:mod:`~xnn.common.models.dispersion_fast.atm_lanes_tangents`) gives the Hessian-vector products of a force
loss, the energy kernel's tangent the derivative with respect to the per-atom cotangents.
"""
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
from torch import Tensor

from ... import cpu_kernels
from . import lane_threads
from .atm import ATMConstants, TripletPlan, _const_tensor, _switch, plan_triplets

#: lanes per program: the later edges a program's lanes take at a time
LANES = 32

#: bytes of per-thread C6-gradient copies a lane kernel keeps for its next call; larger ones are freed
#: after the launch (a launch that large runs for seconds, so allocating them again costs little)
KEEP_BYTES = 64 << 20


@triton.jit
def _lane_forward(vec_ptr, src_ptr, edge_ptr, hi_ptr, center_ptr, spec_ptr, c6_ptr, table_ptr, const_ptr,
                  energy_ptr, N, S, MODE: tl.constexpr, BLOCK: tl.constexpr, HAS_SWITCH: tl.constexpr):
    """Program ``p``: the triangles of edge ``edge[p]`` with the later edges of its center up to ``hi[p]``, a
    third of each energy to every corner (``MODE`` 1, distinct atoms) or to the center (``MODE`` 2)."""
    p = tl.program_id(0)
    ia = tl.load(edge_ptr + p).to(tl.int64)
    hi = tl.load(hi_ptr + p).to(tl.int64)
    c = tl.load(center_ptr + p).to(tl.int64)
    s9 = tl.load(const_ptr + 0)
    alp3 = tl.load(const_ptr + 1)
    cut2 = tl.load(const_ptr + 2)
    cutoff = tl.load(const_ptr + 3)
    width = tl.load(const_ptr + 4)
    eps = tl.load(const_ptr + 5)
    ax = tl.load(vec_ptr + ia * 3 + 0)
    ay = tl.load(vec_ptr + ia * 3 + 1)
    az = tl.load(vec_ptr + ia * 3 + 2)
    xa = ax * ax + ay * ay + az * az
    ja = tl.load(src_ptr + ia).to(tl.int64)
    sc = tl.load(spec_ptr + c).to(tl.int64)
    sj = tl.load(spec_ptr + ja).to(tl.int64)
    c6a = tl.load(c6_ptr + c * N + ja)
    pa = tl.load(table_ptr + sc * S + sj)
    swa, _sa = _switch(tl.sqrt(xa), cutoff, width, HAS_SWITCH)
    for b0 in range(ia + 1, hi, BLOCK):
        ib = b0 + tl.arange(0, BLOCK)
        mb = ib < hi
        bx = tl.load(vec_ptr + ib * 3 + 0, mask=mb, other=0.0)
        by = tl.load(vec_ptr + ib * 3 + 1, mask=mb, other=0.0)
        bz = tl.load(vec_ptr + ib * 3 + 2, mask=mb, other=0.0)
        kb = tl.load(src_ptr + ib, mask=mb, other=0).to(tl.int64)
        dx = ax - bx
        dy = ay - by
        dz = az - bz
        w = dx * dx + dy * dy + dz * dz
        if MODE == 1:
            keep = mb & (kb != ja) & (w <= cut2) & (w > eps)
        else:
            keep = mb & ((ja == c) | (kb == c) | (ja == kb)) & (w <= cut2) & (w > eps)
        yb = bx * bx + by * by + bz * bz
        sk = tl.load(spec_ptr + kb, mask=keep, other=0).to(tl.int64)
        c6b = tl.load(c6_ptr + c * N + kb, mask=keep, other=0.0)
        c6jk = tl.load(c6_ptr + ja * N + kb, mask=keep, other=0.0)
        pb = tl.load(table_ptr + sc * S + sk, mask=keep, other=1.0)
        pjk = tl.load(table_ptr + sj * S + sk, mask=keep, other=1.0)
        swb, _sb = _switch(tl.sqrt(tl.where(keep, yb, 1.0)), cutoff, width, HAS_SWITCH)
        x = tl.where(keep, xa, 1.0)
        y = tl.where(keep, yb, 1.0)
        w = tl.where(keep, w, 1.0)
        prod2 = x * y * w
        prod1 = tl.sqrt(prod2)
        prod3 = prod2 * prod1
        prod5 = prod3 * prod2
        r0 = tl.where(keep, pa * pb * pjk, 1.0)
        t = tl.exp(alp3 * tl.log(r0 / prod1))
        damp = 1.0 / (1.0 + 6.0 * t)
        f1 = x + w - y
        f2 = x - w + y
        f3 = -x + w + y
        ang = 0.375 * f1 * f2 * f3 / prod5 + 1.0 / prod3
        swjk, _sjk = _switch(tl.sqrt(w), cutoff, width, HAS_SWITCH)
        c9 = tl.sqrt(tl.abs(c6a * c6b * c6jk))
        e = s9 * c9 * ang * damp * swa * swb * swjk / 3.0
        tl.atomic_add(energy_ptr + c, tl.sum(tl.where(keep, e, 0.0), axis=0))
        if MODE == 1:
            tl.atomic_add(energy_ptr + ja, tl.sum(tl.where(keep, e, 0.0), axis=0))
            tl.atomic_add(energy_ptr + kb, e, mask=keep)


@triton.jit
def _lane_backward(vec_ptr, src_ptr, edge_ptr, hi_ptr, center_ptr, spec_ptr, c6_ptr, table_ptr, const_ptr,
                   go_ptr, gvec_ptr, gc6_ptr, energy_ptr, N, S, MODE: tl.constexpr, BLOCK: tl.constexpr,
                   HAS_SWITCH: tl.constexpr, ENERGY: tl.constexpr):
    """The triangles of :func:`_lane_forward`: the gradients of ``sum_a go_a E_a`` in the edge vectors and the
    C6 matrix and, with ``ENERGY``, the per-atom energies."""
    p = tl.program_id(0)
    ia = tl.load(edge_ptr + p).to(tl.int64)
    hi = tl.load(hi_ptr + p).to(tl.int64)
    c = tl.load(center_ptr + p).to(tl.int64)
    s9 = tl.load(const_ptr + 0)
    alp3 = tl.load(const_ptr + 1)
    cut2 = tl.load(const_ptr + 2)
    cutoff = tl.load(const_ptr + 3)
    width = tl.load(const_ptr + 4)
    eps = tl.load(const_ptr + 5)
    ax = tl.load(vec_ptr + ia * 3 + 0)
    ay = tl.load(vec_ptr + ia * 3 + 1)
    az = tl.load(vec_ptr + ia * 3 + 2)
    xa = ax * ax + ay * ay + az * az
    ja = tl.load(src_ptr + ia).to(tl.int64)
    sc = tl.load(spec_ptr + c).to(tl.int64)
    sj = tl.load(spec_ptr + ja).to(tl.int64)
    c6a = tl.load(c6_ptr + c * N + ja)
    c6a_safe = tl.where(c6a != 0.0, c6a, 1.0)
    pa = tl.load(table_ptr + sc * S + sj)
    ra = tl.sqrt(xa)
    swa, swa_r = _switch(ra, cutoff, width, HAS_SWITCH)
    go_c = tl.load(go_ptr + c)
    go_j = tl.load(go_ptr + ja)
    for b0 in range(ia + 1, hi, BLOCK):
        ib = b0 + tl.arange(0, BLOCK)
        mb = ib < hi
        bx = tl.load(vec_ptr + ib * 3 + 0, mask=mb, other=0.0)
        by = tl.load(vec_ptr + ib * 3 + 1, mask=mb, other=0.0)
        bz = tl.load(vec_ptr + ib * 3 + 2, mask=mb, other=0.0)
        kb = tl.load(src_ptr + ib, mask=mb, other=0).to(tl.int64)
        dx = ax - bx
        dy = ay - by
        dz = az - bz
        w = dx * dx + dy * dy + dz * dz
        if MODE == 1:
            keep = mb & (kb != ja) & (w <= cut2) & (w > eps)
        else:
            keep = mb & ((ja == c) | (kb == c) | (ja == kb)) & (w <= cut2) & (w > eps)
        yb = bx * bx + by * by + bz * bz
        sk = tl.load(spec_ptr + kb, mask=keep, other=0).to(tl.int64)
        c6b = tl.load(c6_ptr + c * N + kb, mask=keep, other=0.0)
        c6b_safe = tl.where(c6b != 0.0, c6b, 1.0)
        c6jk = tl.load(c6_ptr + ja * N + kb, mask=keep, other=0.0)
        c6jk_safe = tl.where(c6jk != 0.0, c6jk, 1.0)
        pb = tl.load(table_ptr + sc * S + sk, mask=keep, other=1.0)
        pjk = tl.load(table_ptr + sj * S + sk, mask=keep, other=1.0)
        y = tl.where(keep, yb, 1.0)
        rb = tl.sqrt(y)
        swb, swb_r = _switch(rb, cutoff, width, HAS_SWITCH)
        weight = go_c + rb * 0.0
        if MODE == 1:
            weight = weight + go_j + tl.load(go_ptr + kb, mask=keep, other=0.0)
        x = tl.where(keep, xa, 1.0)
        w = tl.where(keep, w, 1.0)
        rjk = tl.sqrt(w)
        prod2 = x * y * w
        prod1 = tl.sqrt(prod2)
        prod3 = prod2 * prod1
        prod5 = prod3 * prod2
        r0 = tl.where(keep, pa * pb * pjk, 1.0)
        t = tl.exp(alp3 * tl.log(r0 / prod1))
        damp = 1.0 / (1.0 + 6.0 * t)
        f1 = x + w - y
        f2 = x - w + y
        f3 = -x + w + y
        nn = f1 * f2 * f3
        ang = 0.375 * nn / prod5 + 1.0 / prod3
        sjk, sjk_r = _switch(rjk, cutoff, width, HAS_SWITCH)
        sab = swa * swb
        sw = sab * sjk
        c9 = tl.sqrt(tl.abs(c6a * c6b * c6jk))
        e0 = s9 * c9 / 3.0 * ang * damp * sw
        base = weight * s9 * c9 / 3.0
        e = weight * e0
        # derivatives in the squared distances x (c-j), y (c-k), w (j-k)
        n_x = f2 * f3 + f1 * f3 - f1 * f2
        n_y = -f2 * f3 + f1 * f3 + f1 * f2
        n_w = f2 * f3 - f1 * f3 + f1 * f2
        ang_x = 0.375 * (n_x / prod5 - 2.5 * nn / (prod5 * x)) - 1.5 / (prod3 * x)
        ang_y = 0.375 * (n_y / prod5 - 2.5 * nn / (prod5 * y)) - 1.5 / (prod3 * y)
        ang_w = 0.375 * (n_w / prod5 - 2.5 * nn / (prod5 * w)) - 1.5 / (prod3 * w)
        d_common = 3.0 * alp3 * t * damp * damp
        sw_x = swa_r / (2.0 * ra) * swb * sjk
        sw_y = swb_r / (2.0 * rb) * swa * sjk
        sw_w = sjk_r / (2.0 * rjk) * sab
        g_x = base * (ang_x * damp * sw + ang * (d_common / x) * sw + ang * damp * sw_x)
        g_y = base * (ang_y * damp * sw + ang * (d_common / y) * sw + ang * damp * sw_y)
        g_w = base * (ang_w * damp * sw + ang * (d_common / w) * sw + ang * damp * sw_w)
        # the two edges (v_jk = v_a - v_b), then C6 through C9 = sqrt(C6 C6 C6): dE / dC6 = E / (2 C6)
        tl.atomic_add(gvec_ptr + ia * 3 + 0, tl.sum(tl.where(keep, 2.0 * (g_x * ax + g_w * dx), 0.0), axis=0))
        tl.atomic_add(gvec_ptr + ia * 3 + 1, tl.sum(tl.where(keep, 2.0 * (g_x * ay + g_w * dy), 0.0), axis=0))
        tl.atomic_add(gvec_ptr + ia * 3 + 2, tl.sum(tl.where(keep, 2.0 * (g_x * az + g_w * dz), 0.0), axis=0))
        tl.atomic_add(gvec_ptr + ib * 3 + 0, 2.0 * (g_y * bx - g_w * dx), mask=keep)
        tl.atomic_add(gvec_ptr + ib * 3 + 1, 2.0 * (g_y * by - g_w * dy), mask=keep)
        tl.atomic_add(gvec_ptr + ib * 3 + 2, 2.0 * (g_y * bz - g_w * dz), mask=keep)
        tl.atomic_add(gc6_ptr + c * N + ja, tl.sum(tl.where(keep, e / (2.0 * c6a_safe), 0.0), axis=0))
        tl.atomic_add(gc6_ptr + c * N + kb, e / (2.0 * c6b_safe), mask=keep)
        tl.atomic_add(gc6_ptr + ja * N + kb, e / (2.0 * c6jk_safe), mask=keep)
        if ENERGY:
            tl.atomic_add(energy_ptr + c, tl.sum(tl.where(keep, e0, 0.0), axis=0))
            if MODE == 1:
                tl.atomic_add(energy_ptr + ja, tl.sum(tl.where(keep, e0, 0.0), axis=0))
                tl.atomic_add(energy_ptr + kb, e0, mask=keep)


@triton.jit
def _lane_forward_f(vec_ptr, src_ptr, edge_ptr, hi_ptr, center_ptr, spec_ptr, fa_ptr, fb_ptr, table_ptr, const_ptr,
                    energy_ptr, K, S, MODE: tl.constexpr, BLOCK: tl.constexpr, HAS_SWITCH: tl.constexpr):
    """:func:`_lane_forward` with the pair C6 from the factor rows, ``C6_xy = sum_k fa_xk fb_yk``."""
    p = tl.program_id(0)
    ia = tl.load(edge_ptr + p).to(tl.int64)
    hi = tl.load(hi_ptr + p).to(tl.int64)
    c = tl.load(center_ptr + p).to(tl.int64)
    s9 = tl.load(const_ptr + 0)
    alp3 = tl.load(const_ptr + 1)
    cut2 = tl.load(const_ptr + 2)
    cutoff = tl.load(const_ptr + 3)
    width = tl.load(const_ptr + 4)
    eps = tl.load(const_ptr + 5)
    ax = tl.load(vec_ptr + ia * 3 + 0)
    ay = tl.load(vec_ptr + ia * 3 + 1)
    az = tl.load(vec_ptr + ia * 3 + 2)
    xa = ax * ax + ay * ay + az * az
    ja = tl.load(src_ptr + ia).to(tl.int64)
    sc = tl.load(spec_ptr + c).to(tl.int64)
    sj = tl.load(spec_ptr + ja).to(tl.int64)
    c6a = xa * 0.0
    for k in range(K):
        c6a += tl.load(fa_ptr + c * K + k) * tl.load(fb_ptr + ja * K + k)
    pa = tl.load(table_ptr + sc * S + sj)
    swa, _sa = _switch(tl.sqrt(xa), cutoff, width, HAS_SWITCH)
    for b0 in range(ia + 1, hi, BLOCK):
        ib = b0 + tl.arange(0, BLOCK)
        mb = ib < hi
        bx = tl.load(vec_ptr + ib * 3 + 0, mask=mb, other=0.0)
        by = tl.load(vec_ptr + ib * 3 + 1, mask=mb, other=0.0)
        bz = tl.load(vec_ptr + ib * 3 + 2, mask=mb, other=0.0)
        kb = tl.load(src_ptr + ib, mask=mb, other=0).to(tl.int64)
        dx = ax - bx
        dy = ay - by
        dz = az - bz
        w = dx * dx + dy * dy + dz * dz
        if MODE == 1:
            keep = mb & (kb != ja) & (w <= cut2) & (w > eps)
        else:
            keep = mb & ((ja == c) | (kb == c) | (ja == kb)) & (w <= cut2) & (w > eps)
        yb = bx * bx + by * by + bz * bz
        sk = tl.load(spec_ptr + kb, mask=keep, other=0).to(tl.int64)
        c6b = yb * 0.0
        c6jk = yb * 0.0
        for k in range(K):
            fbk = tl.load(fb_ptr + kb * K + k, mask=keep, other=0.0)
            c6b += tl.load(fa_ptr + c * K + k) * fbk
            c6jk += tl.load(fa_ptr + ja * K + k) * fbk
        pb = tl.load(table_ptr + sc * S + sk, mask=keep, other=1.0)
        pjk = tl.load(table_ptr + sj * S + sk, mask=keep, other=1.0)
        swb, _sb = _switch(tl.sqrt(tl.where(keep, yb, 1.0)), cutoff, width, HAS_SWITCH)
        x = tl.where(keep, xa, 1.0)
        y = tl.where(keep, yb, 1.0)
        w = tl.where(keep, w, 1.0)
        prod2 = x * y * w
        prod1 = tl.sqrt(prod2)
        prod3 = prod2 * prod1
        prod5 = prod3 * prod2
        r0 = tl.where(keep, pa * pb * pjk, 1.0)
        t = tl.exp(alp3 * tl.log(r0 / prod1))
        damp = 1.0 / (1.0 + 6.0 * t)
        f1 = x + w - y
        f2 = x - w + y
        f3 = -x + w + y
        ang = 0.375 * f1 * f2 * f3 / prod5 + 1.0 / prod3
        swjk, _sjk = _switch(tl.sqrt(w), cutoff, width, HAS_SWITCH)
        c9 = tl.sqrt(tl.abs(c6a * c6b * c6jk))
        e = s9 * c9 * ang * damp * swa * swb * swjk / 3.0
        tl.atomic_add(energy_ptr + c, tl.sum(tl.where(keep, e, 0.0), axis=0))
        if MODE == 1:
            tl.atomic_add(energy_ptr + ja, tl.sum(tl.where(keep, e, 0.0), axis=0))
            tl.atomic_add(energy_ptr + kb, e, mask=keep)


@triton.jit
def _lane_backward_f(vec_ptr, src_ptr, edge_ptr, hi_ptr, center_ptr, spec_ptr, fa_ptr, fb_ptr, table_ptr,
                     const_ptr, go_ptr, gvec_ptr, gfa_ptr, gfb_ptr, energy_ptr, K, S, MODE: tl.constexpr,
                     BLOCK: tl.constexpr, HAS_SWITCH: tl.constexpr, ENERGY: tl.constexpr):
    """:func:`_lane_backward` with the pair C6 from the factor rows: the gradients in the edge vectors and both
    factor matrices and, with ``ENERGY``, the per-atom energies."""
    p = tl.program_id(0)
    ia = tl.load(edge_ptr + p).to(tl.int64)
    hi = tl.load(hi_ptr + p).to(tl.int64)
    c = tl.load(center_ptr + p).to(tl.int64)
    s9 = tl.load(const_ptr + 0)
    alp3 = tl.load(const_ptr + 1)
    cut2 = tl.load(const_ptr + 2)
    cutoff = tl.load(const_ptr + 3)
    width = tl.load(const_ptr + 4)
    eps = tl.load(const_ptr + 5)
    ax = tl.load(vec_ptr + ia * 3 + 0)
    ay = tl.load(vec_ptr + ia * 3 + 1)
    az = tl.load(vec_ptr + ia * 3 + 2)
    xa = ax * ax + ay * ay + az * az
    ja = tl.load(src_ptr + ia).to(tl.int64)
    sc = tl.load(spec_ptr + c).to(tl.int64)
    sj = tl.load(spec_ptr + ja).to(tl.int64)
    c6a = xa * 0.0
    for k in range(K):
        c6a += tl.load(fa_ptr + c * K + k) * tl.load(fb_ptr + ja * K + k)
    c6a_safe = tl.where(c6a != 0.0, c6a, 1.0)
    pa = tl.load(table_ptr + sc * S + sj)
    ra = tl.sqrt(xa)
    swa, swa_r = _switch(ra, cutoff, width, HAS_SWITCH)
    go_c = tl.load(go_ptr + c)
    go_j = tl.load(go_ptr + ja)
    for b0 in range(ia + 1, hi, BLOCK):
        ib = b0 + tl.arange(0, BLOCK)
        mb = ib < hi
        bx = tl.load(vec_ptr + ib * 3 + 0, mask=mb, other=0.0)
        by = tl.load(vec_ptr + ib * 3 + 1, mask=mb, other=0.0)
        bz = tl.load(vec_ptr + ib * 3 + 2, mask=mb, other=0.0)
        kb = tl.load(src_ptr + ib, mask=mb, other=0).to(tl.int64)
        dx = ax - bx
        dy = ay - by
        dz = az - bz
        w = dx * dx + dy * dy + dz * dz
        if MODE == 1:
            keep = mb & (kb != ja) & (w <= cut2) & (w > eps)
        else:
            keep = mb & ((ja == c) | (kb == c) | (ja == kb)) & (w <= cut2) & (w > eps)
        yb = bx * bx + by * by + bz * bz
        sk = tl.load(spec_ptr + kb, mask=keep, other=0).to(tl.int64)
        c6b = yb * 0.0
        c6jk = yb * 0.0
        for k in range(K):
            fbk = tl.load(fb_ptr + kb * K + k, mask=keep, other=0.0)
            c6b += tl.load(fa_ptr + c * K + k) * fbk
            c6jk += tl.load(fa_ptr + ja * K + k) * fbk
        c6b_safe = tl.where(c6b != 0.0, c6b, 1.0)
        c6jk_safe = tl.where(c6jk != 0.0, c6jk, 1.0)
        pb = tl.load(table_ptr + sc * S + sk, mask=keep, other=1.0)
        pjk = tl.load(table_ptr + sj * S + sk, mask=keep, other=1.0)
        y = tl.where(keep, yb, 1.0)
        rb = tl.sqrt(y)
        swb, swb_r = _switch(rb, cutoff, width, HAS_SWITCH)
        weight = go_c + rb * 0.0
        if MODE == 1:
            weight = weight + go_j + tl.load(go_ptr + kb, mask=keep, other=0.0)
        x = tl.where(keep, xa, 1.0)
        w = tl.where(keep, w, 1.0)
        rjk = tl.sqrt(w)
        prod2 = x * y * w
        prod1 = tl.sqrt(prod2)
        prod3 = prod2 * prod1
        prod5 = prod3 * prod2
        r0 = tl.where(keep, pa * pb * pjk, 1.0)
        t = tl.exp(alp3 * tl.log(r0 / prod1))
        damp = 1.0 / (1.0 + 6.0 * t)
        f1 = x + w - y
        f2 = x - w + y
        f3 = -x + w + y
        nn = f1 * f2 * f3
        ang = 0.375 * nn / prod5 + 1.0 / prod3
        sjk, sjk_r = _switch(rjk, cutoff, width, HAS_SWITCH)
        sab = swa * swb
        sw = sab * sjk
        c9 = tl.sqrt(tl.abs(c6a * c6b * c6jk))
        e0 = s9 * c9 / 3.0 * ang * damp * sw
        base = weight * s9 * c9 / 3.0
        e = weight * e0
        n_x = f2 * f3 + f1 * f3 - f1 * f2
        n_y = -f2 * f3 + f1 * f3 + f1 * f2
        n_w = f2 * f3 - f1 * f3 + f1 * f2
        ang_x = 0.375 * (n_x / prod5 - 2.5 * nn / (prod5 * x)) - 1.5 / (prod3 * x)
        ang_y = 0.375 * (n_y / prod5 - 2.5 * nn / (prod5 * y)) - 1.5 / (prod3 * y)
        ang_w = 0.375 * (n_w / prod5 - 2.5 * nn / (prod5 * w)) - 1.5 / (prod3 * w)
        d_common = 3.0 * alp3 * t * damp * damp
        sw_x = swa_r / (2.0 * ra) * swb * sjk
        sw_y = swb_r / (2.0 * rb) * swa * sjk
        sw_w = sjk_r / (2.0 * rjk) * sab
        g_x = base * (ang_x * damp * sw + ang * (d_common / x) * sw + ang * damp * sw_x)
        g_y = base * (ang_y * damp * sw + ang * (d_common / y) * sw + ang * damp * sw_y)
        g_w = base * (ang_w * damp * sw + ang * (d_common / w) * sw + ang * damp * sw_w)
        tl.atomic_add(gvec_ptr + ia * 3 + 0, tl.sum(tl.where(keep, 2.0 * (g_x * ax + g_w * dx), 0.0), axis=0))
        tl.atomic_add(gvec_ptr + ia * 3 + 1, tl.sum(tl.where(keep, 2.0 * (g_x * ay + g_w * dy), 0.0), axis=0))
        tl.atomic_add(gvec_ptr + ia * 3 + 2, tl.sum(tl.where(keep, 2.0 * (g_x * az + g_w * dz), 0.0), axis=0))
        tl.atomic_add(gvec_ptr + ib * 3 + 0, 2.0 * (g_y * bx - g_w * dx), mask=keep)
        tl.atomic_add(gvec_ptr + ib * 3 + 1, 2.0 * (g_y * by - g_w * dy), mask=keep)
        tl.atomic_add(gvec_ptr + ib * 3 + 2, 2.0 * (g_y * bz - g_w * dz), mask=keep)
        # dE / dC6 = E / (2 C6) for each pair of the triangle, then C6_xy = fa_x . fb_y into both factor rows
        ga = e / (2.0 * c6a_safe)
        gb = e / (2.0 * c6b_safe)
        gjk = e / (2.0 * c6jk_safe)
        for k in range(K):
            fac = tl.load(fa_ptr + c * K + k)
            faj = tl.load(fa_ptr + ja * K + k)
            fbj = tl.load(fb_ptr + ja * K + k)
            fbk = tl.load(fb_ptr + kb * K + k, mask=keep, other=0.0)
            tl.atomic_add(gfa_ptr + c * K + k, tl.sum(tl.where(keep, ga * fbj + gb * fbk, 0.0), axis=0))
            tl.atomic_add(gfa_ptr + ja * K + k, tl.sum(tl.where(keep, gjk * fbk, 0.0), axis=0))
            tl.atomic_add(gfb_ptr + ja * K + k, tl.sum(tl.where(keep, ga * fac, 0.0), axis=0))
            tl.atomic_add(gfb_ptr + kb * K + k, gb * fac + gjk * faj, mask=keep)
        if ENERGY:
            tl.atomic_add(energy_ptr + c, tl.sum(tl.where(keep, e0, 0.0), axis=0))
            if MODE == 1:
                tl.atomic_add(energy_ptr + ja, tl.sum(tl.where(keep, e0, 0.0), axis=0))
                tl.atomic_add(energy_ptr + kb, e0, mask=keep)


@dataclass
class _Programs:
    """The programs of one launch: an edge, the end of its center's edges, the center, and the prefix of the
    triangles they walk (to share them evenly between threads)."""

    edge: Tensor        # (P,) int64
    hi: Tensor          # (P,) int64
    center: Tensor      # (P,) int64
    work: Tensor        # (P + 1,) int64
    mode: int


def _programs(plan: TripletPlan) -> list:
    """One program per edge of every launch of ``plan`` that has a later edge (built once per plan)."""
    if plan.lanes is not None:
        return plan.lanes
    out = []
    for launch in plan.launches:
        lo, hi, centers = launch.lo.long(), launch.hi.long(), launch.centers.long()
        count = (hi - lo - 1).clamp(min=0)
        owner = torch.repeat_interleave(torch.arange(centers.shape[0], device=lo.device), count)
        first = torch.cumsum(count, 0) - count
        edge = lo[owner] + torch.arange(owner.shape[0], device=lo.device) - first[owner]
        end = hi[owner]
        work = torch.zeros(owner.shape[0] + 1, dtype=torch.int64, device=lo.device)
        work[1:] = torch.cumsum(end - edge - 1, 0)
        if owner.numel():
            out.append(_Programs(edge.contiguous(), end.contiguous(), centers[owner].contiguous(), work, launch.mode))
    plan.lanes = out
    return out


def _meta(progs: _Programs, consts: ATMConstants) -> dict:
    return {"MODE": progs.mode, "BLOCK": LANES, "HAS_SWITCH": consts.width > 0.0, "balance": progs.work}


def _run(kernel, progs: _Programs, n_atoms: int, copies: int, *args, **meta):
    """Launch ``kernel`` over the programs ``progs`` on as many threads as ``copies`` per-thread ``(N, N)``
    gradients allow, freeing those copies afterwards when they are large."""
    total = torch.get_num_threads()
    threads = max(lane_threads(n_atoms, copies), 1)
    if threads < total:
        torch.set_num_threads(threads)
    try:
        run = cpu_kernels.prepare(kernel, (progs.edge.shape[0],), *args, **meta)
        run()
        if copies and threads * 8 * n_atoms * n_atoms * copies > KEEP_BYTES:
            run.release()
    finally:
        if threads < total:
            torch.set_num_threads(total)


def _forward(vec: Tensor, c6: Tensor, plan: TripletPlan, consts: ATMConstants,
             tangents: Optional[Tuple[Tensor, Tensor]] = None) -> Tensor:
    """The per-atom energies with the C6 matrix ``c6``; with ``tangents`` (directions of ``vec`` and ``c6``)
    their derivative along those instead."""
    cst = _const_tensor(consts, vec)
    table = consts.table.to(vec.dtype).contiguous()
    n, s = plan.n_atoms, int(table.shape[0])
    energy = torch.zeros(n, dtype=vec.dtype)
    energy_t = torch.zeros_like(energy)
    for progs in _programs(plan):
        args = (vec, plan.src, progs.edge, progs.hi, progs.center, consts.species, c6, table, cst, energy, n, s)
        if tangents is None:
            _run(_lane_forward, progs, n, 0, *args, **_meta(progs, consts))
        else:
            from .atm_lanes_tangents import _lane_forward_t
            _run(_lane_forward_t, progs, n, 0, *args, vec_ptr_t=tangents[0], c6_ptr_t=tangents[1],
                 energy_ptr_t=energy_t, **_meta(progs, consts))
    return energy if tangents is None else energy_t


def _backward(vec: Tensor, c6: Tensor, go: Tensor, plan: TripletPlan, consts: ATMConstants, energy: bool = False,
              tangents: Optional[Tuple[Tensor, Tensor]] = None) -> tuple:
    """The gradients ``(g_vec, g_c6)`` of ``sum_a go_a E_a`` and, with ``energy``, the per-atom energies; with
    ``tangents`` (directions of ``vec`` and ``c6``) also the tangents ``(g_vec_t, g_c6_t)`` of the gradients."""
    cst = _const_tensor(consts, vec)
    table = consts.table.to(vec.dtype).contiguous()
    n, s = plan.n_atoms, int(table.shape[0])
    g_vec, g_c6 = torch.zeros_like(vec), torch.zeros_like(c6)
    e = torch.zeros(n if energy else 1, dtype=vec.dtype)
    if tangents is not None:
        from .atm_lanes_tangents import _lane_backward_t
        g_vec_t, g_c6_t = torch.zeros_like(vec), torch.zeros_like(c6)
    for progs in _programs(plan):
        args = (vec, plan.src, progs.edge, progs.hi, progs.center, consts.species, c6, table, cst, go, g_vec, g_c6,
                e, n, s)
        meta = dict(_meta(progs, consts), ENERGY=energy)
        if tangents is None:
            _run(_lane_backward, progs, n, 1, *args, **meta)
        else:
            _run(_lane_backward_t, progs, n, 2, *args, vec_ptr_t=tangents[0], c6_ptr_t=tangents[1],
                 gvec_ptr_t=g_vec_t, gc6_ptr_t=g_c6_t, **meta)
    out = (g_vec, g_c6) + ((e,) if energy else ())
    return out if tangents is None else out + (g_vec_t, g_c6_t)


def _dense(n_atoms: int) -> bool:
    """Whether the autograd path takes the dense lanes: every thread holds its copies of the C6 gradient and its
    tangent within the budget. Where they would run on fewer threads, the factor lanes on every thread are as
    fast in an evaluation and faster in a training step."""
    return lane_threads(n_atoms, 2) >= torch.get_num_threads()


def _forward_f(vec: Tensor, fa: Tensor, fb: Tensor, plan: TripletPlan, consts: ATMConstants,
               tangents: Optional[tuple] = None) -> Tensor:
    """:func:`_forward` with the factor matrices ``fa``, ``fb`` (``C6 = fa fb^T``); ``tangents`` are directions of
    ``vec``, ``fa`` and ``fb``."""
    cst = _const_tensor(consts, vec)
    table = consts.table.to(vec.dtype).contiguous()
    n, s, k = plan.n_atoms, int(table.shape[0]), int(fa.shape[1])
    energy = torch.zeros(n, dtype=vec.dtype)
    energy_t = torch.zeros_like(energy)
    for progs in _programs(plan):
        args = (vec, plan.src, progs.edge, progs.hi, progs.center, consts.species, fa, fb, table, cst, energy, k, s)
        if tangents is None:
            _run(_lane_forward_f, progs, n, 0, *args, **_meta(progs, consts))
        else:
            from .atm_lanes_tangents import _lane_forward_f_t
            _run(_lane_forward_f_t, progs, n, 0, *args, vec_ptr_t=tangents[0], fa_ptr_t=tangents[1],
                 fb_ptr_t=tangents[2], energy_ptr_t=energy_t, **_meta(progs, consts))
    return energy if tangents is None else energy_t


def _backward_f(vec: Tensor, fa: Tensor, fb: Tensor, go: Tensor, plan: TripletPlan, consts: ATMConstants,
                energy: bool = False, tangents: Optional[tuple] = None) -> tuple:
    """:func:`_backward` with the factor matrices: the gradients ``(g_vec, g_fa, g_fb)`` (and the energies, and
    with ``tangents`` the tangents of the gradients)."""
    cst = _const_tensor(consts, vec)
    table = consts.table.to(vec.dtype).contiguous()
    n, s, k = plan.n_atoms, int(table.shape[0]), int(fa.shape[1])
    g = (torch.zeros_like(vec), torch.zeros_like(fa), torch.zeros_like(fb))
    e = torch.zeros(n if energy else 1, dtype=vec.dtype)
    if tangents is not None:
        from .atm_lanes_tangents import _lane_backward_f_t
        g_t = (torch.zeros_like(vec), torch.zeros_like(fa), torch.zeros_like(fb))
    for progs in _programs(plan):
        args = (vec, plan.src, progs.edge, progs.hi, progs.center, consts.species, fa, fb, table, cst, go) + g \
            + (e, k, s)
        meta = dict(_meta(progs, consts), ENERGY=energy)
        if tangents is None:
            _run(_lane_backward_f, progs, n, 0, *args, **meta)
        else:
            _run(_lane_backward_f_t, progs, n, 0, *args, vec_ptr_t=tangents[0], fa_ptr_t=tangents[1],
                 fb_ptr_t=tangents[2], gvec_ptr_t=g_t[0], gfa_ptr_t=g_t[1], gfb_ptr_t=g_t[2], **meta)
    out = g + ((e,) if energy else ())
    return out if tangents is None else out + g_t


def energies(vec: Tensor, fa: Tensor, fb: Tensor, plan: TripletPlan, consts: ATMConstants,
             tangents: Optional[tuple] = None) -> Tensor:
    """:func:`~xnn.common.models.dispersion_fast.atm._energies` on the CPU: the per-atom energies of the sorted
    edge vectors with ``C6 = fa fb^T``, or their derivative along the directions ``tangents``
    (``vec_t, fa_t, fb_t``)."""
    fa, fb = fa.contiguous(), fb.contiguous()
    if not _dense(plan.n_atoms):
        tangents = None if tangents is None else tuple(t.contiguous() for t in tangents)
        return _forward_f(vec, fa, fb, plan, consts, tangents)
    c6 = (fa @ fb.t()).contiguous()
    if tangents is None:
        return _forward(vec, c6, plan, consts)
    vec_t, fa_t, fb_t = tangents
    c6_t = (fa_t @ fb.t() + fa @ fb_t.t()).contiguous()
    return _forward(vec, c6, plan, consts, (vec_t, c6_t))


def gradients(vec: Tensor, fa: Tensor, fb: Tensor, go: Tensor, plan: TripletPlan, consts: ATMConstants,
              tangents: Optional[tuple] = None) -> tuple:
    """:func:`~xnn.common.models.dispersion_fast.atm._gradients` on the CPU: the gradients of
    ``sum_a go_a E_a`` in the sorted edge vectors and both factor matrices, or their tangents along the
    directions ``tangents`` (``vec_t, fa_t, fb_t``)."""
    fa, fb = fa.contiguous(), fb.contiguous()
    if not _dense(plan.n_atoms):
        if tangents is None:
            return _backward_f(vec, fa, fb, go, plan, consts)
        return _backward_f(vec, fa, fb, go, plan, consts, tangents=tuple(t.contiguous() for t in tangents))[3:]
    c6 = (fa @ fb.t()).contiguous()
    if tangents is None:
        g_vec, g_c6 = _backward(vec, c6, go, plan, consts)
        return g_vec, g_c6 @ fb, g_c6.t() @ fa
    vec_t, fa_t, fb_t = tangents
    c6_t = (fa_t @ fb.t() + fa @ fb_t.t()).contiguous()
    _, g_c6, g_vec_t, g_c6_t = _backward(vec, c6, go, plan, consts, tangents=(vec_t, c6_t))
    return g_vec_t, g_c6_t @ fb + g_c6 @ fb_t, g_c6_t.t() @ fa + g_c6.t() @ fa_t


def energies_and_gradients(vec: Tensor, fa: Tensor, fb: Tensor, plan: TripletPlan,
                           consts: ATMConstants) -> Tuple[Tensor, tuple]:
    """The per-atom energies and, in the same pass, the gradients of their sum (:func:`gradients` with unit
    cotangents)."""
    fa, fb = fa.contiguous(), fb.contiguous()
    go = torch.ones(plan.n_atoms, dtype=vec.dtype)
    if not _dense(plan.n_atoms):
        g_vec, g_fa, g_fb, energy = _backward_f(vec, fa, fb, go, plan, consts, energy=True)
        return energy, (g_vec, g_fa, g_fb)
    c6 = (fa @ fb.t()).contiguous()
    g_vec, g_c6, energy = _backward(vec, c6, go, plan, consts, energy=True)
    return energy, (g_vec, g_c6 @ fb, g_c6.t() @ fa)


def direct(z: Tensor, edge_index: Tensor, edge_vec: Tensor, c6: Tensor, r0_table: Tensor, s9: float, alp3: float,
           cutoff: float, width: float, n_atoms: int) -> Tuple[Tensor, Tensor, Tensor]:
    """The ATM term with its derivatives, no autograd: the per-atom energies ``(N,)``, the gradient of their sum
    in the edge vectors ``(E, 3)`` (input order) and in the C6 matrix ``(N, N)``.

    Parameters
    ----------
    z : Tensor
        Atomic numbers ``(N,)``.
    edge_index, edge_vec : Tensor
        Directed edges ``(2, E)`` within the three-body cutoff (both directions) and their vectors in bohr.
    c6 : Tensor
        Pair C6 ``(N, N)``.
    r0_table : Tensor
        Pair factors of the damping radius by element; the radius of a triangle is their product.
    s9, alp3, cutoff, width : float
        Scaling, damping exponent, cutoff and switching width (bohr; ``width <= 0``: a sharp cutoff).
    n_atoms : int
        Number of atoms.
    """
    plan, consts, vec, go = _direct_setup(z, edge_index, edge_vec, r0_table, s9, alp3, cutoff, width, n_atoms)
    g_vec, g_c6, energy = _backward(vec, c6.to(edge_vec.dtype).contiguous(), go, plan, consts, energy=True)
    return energy, torch.zeros_like(g_vec).index_copy_(0, plan.order, g_vec), g_c6


def direct_factors(z: Tensor, edge_index: Tensor, edge_vec: Tensor, fa: Tensor, fb: Tensor, r0_table: Tensor,
                   s9: float, alp3: float, cutoff: float, width: float,
                   n_atoms: int) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """:func:`direct` with the pair C6 as ``fa fb^T`` (factor rows ``(N, K)``, no ``(N, N)`` matrix at any size):
    the per-atom energies, the gradient of their sum in the edge vectors (input order) and in ``fa`` and ``fb``."""
    plan, consts, vec, go = _direct_setup(z, edge_index, edge_vec, r0_table, s9, alp3, cutoff, width, n_atoms)
    fa, fb = fa.to(edge_vec.dtype).contiguous(), fb.to(edge_vec.dtype).contiguous()
    g_vec, g_fa, g_fb, energy = _backward_f(vec, fa, fb, go, plan, consts, energy=True)
    return energy, torch.zeros_like(g_vec).index_copy_(0, plan.order, g_vec), g_fa, g_fb


def _direct_setup(z: Tensor, edge_index: Tensor, edge_vec: Tensor, r0_table: Tensor, s9: float, alp3: float,
                  cutoff: float, width: float, n_atoms: int) -> tuple:
    """The triangle plan, the constants, the sorted edge vectors and unit cotangents of :func:`direct`."""
    species, spec = torch.unique(z, return_inverse=True)
    table = r0_table[species][:, species].to(edge_vec.dtype)
    consts = ATMConstants(spec.to(torch.int32).contiguous(), table, s9, alp3, cutoff, width)
    plan = plan_triplets(edge_index, n_atoms)
    vec = edge_vec.index_select(0, plan.order).contiguous()
    return plan, consts, vec, torch.ones(n_atoms, dtype=edge_vec.dtype)
