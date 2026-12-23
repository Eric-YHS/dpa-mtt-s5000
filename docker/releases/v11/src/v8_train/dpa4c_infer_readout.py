#!/usr/bin/env python3
"""Triton-MUSA Readout Forward & Backward kernels (100% register-resident, sparse 8-term c222,
exact match to DPA4C-Nano InvariantReadout with align_res=True) + end-to-end verifier/benchmark.
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path
import numpy as np

os.environ["TORCH_ALLOW_TF32_MUBLAS_OVERRIDE"] = "0"
os.environ["TORCH_USE_MUSA_DOUBLE_CAST"] = "0"

import torch
import torch_musa
from torch_musa.core import mudnn
mudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

import triton
import triton.language as tl

from dpa4c_infer_triton import (
    EV_A3_TO_GPA,
    fitting_fwd_bwd_kernel,
    pass1_moments_kernel,
    pass2_force_virial_kernel,
)


@triton.jit
def _b222_T(u0, u1, u2, u3, u4, v0, v1, v2, v3, v4, w0, w1, w2, w3, w4):
    c_a = 0.23904572186687872
    c_b = 0.20701966780270625
    c_c = 0.11952286093343936
    t_002 = u0 * v0 * w2 + u0 * v2 * w0 + u2 * v0 * w0
    t_244 = u2 * v4 * w4 + u4 * v2 * w4 + u4 * v4 * w2
    t_222 = u2 * v2 * w2
    t_112 = u1 * v1 * w2 + u1 * v2 * w1 + u2 * v1 * w1
    t_233 = u2 * v3 * w3 + u3 * v2 * w3 + u3 * v3 * w2
    t_114 = u1 * v1 * w4 + u1 * v4 * w1 + u4 * v1 * w1
    t_334 = u3 * v3 * w4 + u3 * v4 * w3 + u4 * v3 * w3
    t_013 = u0 * v1 * w3 + u0 * v3 * w1 + u1 * v0 * w3 + u1 * v3 * w0 + u3 * v0 * w1 + u3 * v1 * w0
    return c_a * (t_002 + t_244 - t_222) - c_c * (t_112 + t_233) + c_b * (t_114 - t_334 - t_013)


@triton.jit
def _b222_B(u0, u1, u2, u3, u4, v0, v1, v2, v3, v4):
    c_a = 0.23904572186687872
    c_b = 0.20701966780270625
    c_c = 0.11952286093343936
    g0 = c_a * (u0 * v2 + u2 * v0) - c_b * (u1 * v3 + u3 * v1)
    g1 = -c_c * (u1 * v2 + u2 * v1) + c_b * (u1 * v4 + u4 * v1 - u0 * v3 - u3 * v0)
    g2 = c_a * (u0 * v0 + u4 * v4 - u2 * v2) - c_c * (u1 * v1 + u3 * v3)
    g3 = -c_c * (u2 * v3 + u3 * v2) - c_b * (u3 * v4 + u4 * v3 + u0 * v1 + u1 * v0)
    g4 = c_a * (u2 * v4 + u4 * v2) + c_b * (u1 * v1 - u3 * v3)
    return g0, g1, g2, g3, g4


@triton.jit
def _align4(x0, x1, x2, x3, w_ptr):
    """a = x + x @ W where W is (4,4) row-major."""
    w00 = tl.load(w_ptr + 0);  w01 = tl.load(w_ptr + 1);  w02 = tl.load(w_ptr + 2);  w03 = tl.load(w_ptr + 3)
    w10 = tl.load(w_ptr + 4);  w11 = tl.load(w_ptr + 5);  w12 = tl.load(w_ptr + 6);  w13 = tl.load(w_ptr + 7)
    w20 = tl.load(w_ptr + 8);  w21 = tl.load(w_ptr + 9);  w22 = tl.load(w_ptr + 10); w23 = tl.load(w_ptr + 11)
    w30 = tl.load(w_ptr + 12); w31 = tl.load(w_ptr + 13); w32 = tl.load(w_ptr + 14); w33 = tl.load(w_ptr + 15)
    a0 = x0 + x0 * w00 + x1 * w10 + x2 * w20 + x3 * w30
    a1 = x1 + x0 * w01 + x1 * w11 + x2 * w21 + x3 * w31
    a2 = x2 + x0 * w02 + x1 * w12 + x2 * w22 + x3 * w32
    a3 = x3 + x0 * w03 + x1 * w13 + x2 * w23 + x3 * w33
    return a0, a1, a2, a3


@triton.jit
def _align4_T(d0, d1, d2, d3, w_ptr):
    """dx = da + da @ W^T where W is (4,4) row-major."""
    w00 = tl.load(w_ptr + 0);  w01 = tl.load(w_ptr + 1);  w02 = tl.load(w_ptr + 2);  w03 = tl.load(w_ptr + 3)
    w10 = tl.load(w_ptr + 4);  w11 = tl.load(w_ptr + 5);  w12 = tl.load(w_ptr + 6);  w13 = tl.load(w_ptr + 7)
    w20 = tl.load(w_ptr + 8);  w21 = tl.load(w_ptr + 9);  w22 = tl.load(w_ptr + 10); w23 = tl.load(w_ptr + 11)
    w30 = tl.load(w_ptr + 12); w31 = tl.load(w_ptr + 13); w32 = tl.load(w_ptr + 14); w33 = tl.load(w_ptr + 15)
    x0 = d0 + d0 * w00 + d1 * w01 + d2 * w02 + d3 * w03
    x1 = d1 + d0 * w10 + d1 * w11 + d2 * w12 + d3 * w13
    x2 = d2 + d0 * w20 + d1 * w21 + d2 * w22 + d3 * w23
    x3 = d3 + d0 * w30 + d1 * w31 + d2 * w32 + d3 * w33
    return x0, x1, x2, x3


@triton.jit
def _store_norm(desc_ptr, offs_n, mask_n, col, val, mean_ptr, inv_std_ptr):
    m = tl.load(mean_ptr + col)
    s = tl.load(inv_std_ptr + col)
    tl.store(desc_ptr + offs_n * 128 + col, (val - m) * s, mask=mask_n)


@triton.jit
def readout_fwd_kernel(
    moments_ptr,    # [42, N] float32 SoA
    ltype_ptr,      # [N] int32
    wa1_ptr,        # [16] float32
    wa2_ptr,        # [16] float32
    wp2_ptr,        # [8] float32 (4x2 row-major)
    te_ptr,         # [K, 8] float32
    mean_ptr,       # [70] float32
    inv_std_ptr,    # [70] float32
    desc_ptr,       # [N, 128] float32 (pre-zeroed in cols 70..127!)
    N,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N

    d0 = tl.load(moments_ptr + 0 * N + offs, mask=mask, other=0.0)
    dp = tl.load(moments_ptr + 1 * N + offs, mask=mask, other=0.0)
    div0 = tl.sqrt(d0 + 0.25)
    divp = tl.sqrt(dp + 0.25)
    inv0 = 1.0 / div0
    invp = 1.0 / divp

    # 1. x0 (cols 0..7)
    for c in tl.static_range(0, 8):
        s0c = tl.load(moments_ptr + (2 + c) * N + offs, mask=mask, other=0.0)
        _store_norm(desc_ptr, offs, mask, c, s0c * inv0, mean_ptr, inv_std_ptr)

    # 2. Load & align x1 -> a1 (3x4)
    a1_00, a1_01, a1_02, a1_03 = _align4(
        tl.load(moments_ptr + 10 * N + offs, mask=mask, other=0.0) * invp,
        tl.load(moments_ptr + 11 * N + offs, mask=mask, other=0.0) * invp,
        tl.load(moments_ptr + 12 * N + offs, mask=mask, other=0.0) * invp,
        tl.load(moments_ptr + 13 * N + offs, mask=mask, other=0.0) * invp, wa1_ptr)
    a1_10, a1_11, a1_12, a1_13 = _align4(
        tl.load(moments_ptr + 14 * N + offs, mask=mask, other=0.0) * invp,
        tl.load(moments_ptr + 15 * N + offs, mask=mask, other=0.0) * invp,
        tl.load(moments_ptr + 16 * N + offs, mask=mask, other=0.0) * invp,
        tl.load(moments_ptr + 17 * N + offs, mask=mask, other=0.0) * invp, wa1_ptr)
    a1_20, a1_21, a1_22, a1_23 = _align4(
        tl.load(moments_ptr + 18 * N + offs, mask=mask, other=0.0) * invp,
        tl.load(moments_ptr + 19 * N + offs, mask=mask, other=0.0) * invp,
        tl.load(moments_ptr + 20 * N + offs, mask=mask, other=0.0) * invp,
        tl.load(moments_ptr + 21 * N + offs, mask=mask, other=0.0) * invp, wa1_ptr)

    # g1 (cols 8..17): upper triangle of 4x4 Gram of a1, off-diag * sqrt(2)
    s2 = 1.4142135623730951
    _store_norm(desc_ptr, offs, mask, 8,  a1_00*a1_00 + a1_10*a1_10 + a1_20*a1_20, mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 9,  s2*(a1_00*a1_01 + a1_10*a1_11 + a1_20*a1_21), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 10, s2*(a1_00*a1_02 + a1_10*a1_12 + a1_20*a1_22), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 11, s2*(a1_00*a1_03 + a1_10*a1_13 + a1_20*a1_23), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 12, a1_01*a1_01 + a1_11*a1_11 + a1_21*a1_21, mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 13, s2*(a1_01*a1_02 + a1_11*a1_12 + a1_21*a1_22), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 14, s2*(a1_01*a1_03 + a1_11*a1_13 + a1_21*a1_23), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 15, a1_02*a1_02 + a1_12*a1_12 + a1_22*a1_22, mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 16, s2*(a1_02*a1_03 + a1_12*a1_13 + a1_22*a1_23), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 17, a1_03*a1_03 + a1_13*a1_13 + a1_23*a1_23, mean_ptr, inv_std_ptr)

    # 3. Load & align x2 -> a2 (5x4), compute g2 (cols 18..27) and p2 = a2 @ wp2 (5x2)
    wp00 = tl.load(wp2_ptr + 0); wp01 = tl.load(wp2_ptr + 1)
    wp10 = tl.load(wp2_ptr + 2); wp11 = tl.load(wp2_ptr + 3)
    wp20 = tl.load(wp2_ptr + 4); wp21 = tl.load(wp2_ptr + 5)
    wp30 = tl.load(wp2_ptr + 6); wp31 = tl.load(wp2_ptr + 7)

    a2_00, a2_01, a2_02, a2_03 = _align4(
        tl.load(moments_ptr + 22 * N + offs, mask=mask, other=0.0) * invp,
        tl.load(moments_ptr + 23 * N + offs, mask=mask, other=0.0) * invp,
        tl.load(moments_ptr + 24 * N + offs, mask=mask, other=0.0) * invp,
        tl.load(moments_ptr + 25 * N + offs, mask=mask, other=0.0) * invp, wa2_ptr)
    a2_10, a2_11, a2_12, a2_13 = _align4(
        tl.load(moments_ptr + 26 * N + offs, mask=mask, other=0.0) * invp,
        tl.load(moments_ptr + 27 * N + offs, mask=mask, other=0.0) * invp,
        tl.load(moments_ptr + 28 * N + offs, mask=mask, other=0.0) * invp,
        tl.load(moments_ptr + 29 * N + offs, mask=mask, other=0.0) * invp, wa2_ptr)
    a2_20, a2_21, a2_22, a2_23 = _align4(
        tl.load(moments_ptr + 30 * N + offs, mask=mask, other=0.0) * invp,
        tl.load(moments_ptr + 31 * N + offs, mask=mask, other=0.0) * invp,
        tl.load(moments_ptr + 32 * N + offs, mask=mask, other=0.0) * invp,
        tl.load(moments_ptr + 33 * N + offs, mask=mask, other=0.0) * invp, wa2_ptr)
    a2_30, a2_31, a2_32, a2_33 = _align4(
        tl.load(moments_ptr + 34 * N + offs, mask=mask, other=0.0) * invp,
        tl.load(moments_ptr + 35 * N + offs, mask=mask, other=0.0) * invp,
        tl.load(moments_ptr + 36 * N + offs, mask=mask, other=0.0) * invp,
        tl.load(moments_ptr + 37 * N + offs, mask=mask, other=0.0) * invp, wa2_ptr)
    a2_40, a2_41, a2_42, a2_43 = _align4(
        tl.load(moments_ptr + 38 * N + offs, mask=mask, other=0.0) * invp,
        tl.load(moments_ptr + 39 * N + offs, mask=mask, other=0.0) * invp,
        tl.load(moments_ptr + 40 * N + offs, mask=mask, other=0.0) * invp,
        tl.load(moments_ptr + 41 * N + offs, mask=mask, other=0.0) * invp, wa2_ptr)

    _store_norm(desc_ptr, offs, mask, 18, a2_00*a2_00 + a2_10*a2_10 + a2_20*a2_20 + a2_30*a2_30 + a2_40*a2_40, mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 19, s2*(a2_00*a2_01 + a2_10*a2_11 + a2_20*a2_21 + a2_30*a2_31 + a2_40*a2_41), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 20, s2*(a2_00*a2_02 + a2_10*a2_12 + a2_20*a2_22 + a2_30*a2_32 + a2_40*a2_42), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 21, s2*(a2_00*a2_03 + a2_10*a2_13 + a2_20*a2_23 + a2_30*a2_33 + a2_40*a2_43), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 22, a2_01*a2_01 + a2_11*a2_11 + a2_21*a2_21 + a2_31*a2_31 + a2_41*a2_41, mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 23, s2*(a2_01*a2_02 + a2_11*a2_12 + a2_21*a2_22 + a2_31*a2_32 + a2_41*a2_42), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 24, s2*(a2_01*a2_03 + a2_11*a2_13 + a2_21*a2_23 + a2_31*a2_33 + a2_41*a2_43), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 25, a2_02*a2_02 + a2_12*a2_12 + a2_22*a2_22 + a2_32*a2_32 + a2_42*a2_42, mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 26, s2*(a2_02*a2_03 + a2_12*a2_13 + a2_22*a2_23 + a2_32*a2_33 + a2_42*a2_43), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 27, a2_03*a2_03 + a2_13*a2_13 + a2_23*a2_23 + a2_33*a2_33 + a2_43*a2_43, mean_ptr, inv_std_ptr)

    # p = p2[:, 0], q = p2[:, 1]
    p0 = a2_00*wp00 + a2_01*wp10 + a2_02*wp20 + a2_03*wp30
    p1 = a2_10*wp00 + a2_11*wp10 + a2_12*wp20 + a2_13*wp30
    p2 = a2_20*wp00 + a2_21*wp10 + a2_22*wp20 + a2_23*wp30
    p3 = a2_30*wp00 + a2_31*wp10 + a2_32*wp20 + a2_33*wp30
    p4 = a2_40*wp00 + a2_41*wp10 + a2_42*wp20 + a2_43*wp30

    q0 = a2_00*wp01 + a2_01*wp11 + a2_02*wp21 + a2_03*wp31
    q1 = a2_10*wp01 + a2_11*wp11 + a2_12*wp21 + a2_13*wp31
    q2 = a2_20*wp01 + a2_21*wp11 + a2_22*wp21 + a2_23*wp31
    q3 = a2_30*wp01 + a2_31*wp11 + a2_32*wp21 + a2_33*wp31
    q4 = a2_40*wp01 + a2_41*wp11 + a2_42*wp21 + a2_43*wp31

    # 4. b112 (cols 28..47) and quartic (cols 52..59) for probe b=0 (p) and b=1 (q)
    inv_s2 = 0.7071067811865475
    inv_s6 = 0.40824829046386307
    inv_neg_s5 = -0.4472135954999579
    inv_neg_s5_s2 = inv_neg_s5 * s2

    # Probe b=0 (from p0..p4) -> even b112 cols (28,30,32,34,36,38,40,42,44,46) & quartic cols (52..55)
    Q00 = -p2 * inv_s6 + p4 * inv_s2; Q11 = -p2 * inv_s6 - p4 * inv_s2; Q22 = 2.0 * p2 * inv_s6
    Q01 = p0 * inv_s2; Q12 = p1 * inv_s2; Q02 = p3 * inv_s2
    qv0x = Q00*a1_00 + Q01*a1_10 + Q02*a1_20; qv0y = Q01*a1_00 + Q11*a1_10 + Q12*a1_20; qv0z = Q02*a1_00 + Q12*a1_10 + Q22*a1_20
    qv1x = Q00*a1_01 + Q01*a1_11 + Q02*a1_21; qv1y = Q01*a1_01 + Q11*a1_11 + Q12*a1_21; qv1z = Q02*a1_01 + Q12*a1_11 + Q22*a1_21
    qv2x = Q00*a1_02 + Q01*a1_12 + Q02*a1_22; qv2y = Q01*a1_02 + Q11*a1_12 + Q12*a1_22; qv2z = Q02*a1_02 + Q12*a1_12 + Q22*a1_22
    qv3x = Q00*a1_03 + Q01*a1_13 + Q02*a1_23; qv3y = Q01*a1_03 + Q11*a1_13 + Q12*a1_23; qv3z = Q02*a1_03 + Q12*a1_13 + Q22*a1_23

    _store_norm(desc_ptr, offs, mask, 28, inv_neg_s5    * (a1_00*qv0x + a1_10*qv0y + a1_20*qv0z), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 30, inv_neg_s5_s2 * (a1_00*qv1x + a1_10*qv1y + a1_20*qv1z), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 32, inv_neg_s5_s2 * (a1_00*qv2x + a1_10*qv2y + a1_20*qv2z), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 34, inv_neg_s5_s2 * (a1_00*qv3x + a1_10*qv3y + a1_20*qv3z), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 36, inv_neg_s5    * (a1_01*qv1x + a1_11*qv1y + a1_21*qv1z), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 38, inv_neg_s5_s2 * (a1_01*qv2x + a1_11*qv2y + a1_21*qv2z), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 40, inv_neg_s5_s2 * (a1_01*qv3x + a1_11*qv3y + a1_21*qv3z), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 42, inv_neg_s5    * (a1_02*qv2x + a1_12*qv2y + a1_22*qv2z), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 44, inv_neg_s5_s2 * (a1_02*qv3x + a1_12*qv3y + a1_22*qv3z), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 46, inv_neg_s5    * (a1_03*qv3x + a1_13*qv3y + a1_23*qv3z), mean_ptr, inv_std_ptr)

    _store_norm(desc_ptr, offs, mask, 52, qv0x*qv0x + qv0y*qv0y + qv0z*qv0z, mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 53, qv1x*qv1x + qv1y*qv1y + qv1z*qv1z, mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 54, qv2x*qv2x + qv2y*qv2y + qv2z*qv2z, mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 55, qv3x*qv3x + qv3y*qv3y + qv3z*qv3z, mean_ptr, inv_std_ptr)

    # Probe b=1 (from q0..q4) -> odd b112 cols (29,31,33,35,37,39,41,43,45,47) & quartic cols (56..59)
    Q00 = -q2 * inv_s6 + q4 * inv_s2; Q11 = -q2 * inv_s6 - q4 * inv_s2; Q22 = 2.0 * q2 * inv_s6
    Q01 = q0 * inv_s2; Q12 = q1 * inv_s2; Q02 = q3 * inv_s2
    qv0x = Q00*a1_00 + Q01*a1_10 + Q02*a1_20; qv0y = Q01*a1_00 + Q11*a1_10 + Q12*a1_20; qv0z = Q02*a1_00 + Q12*a1_10 + Q22*a1_20
    qv1x = Q00*a1_01 + Q01*a1_11 + Q02*a1_21; qv1y = Q01*a1_01 + Q11*a1_11 + Q12*a1_21; qv1z = Q02*a1_01 + Q12*a1_11 + Q22*a1_21
    qv2x = Q00*a1_02 + Q01*a1_12 + Q02*a1_22; qv2y = Q01*a1_02 + Q11*a1_12 + Q12*a1_22; qv2z = Q02*a1_02 + Q12*a1_12 + Q22*a1_22
    qv3x = Q00*a1_03 + Q01*a1_13 + Q02*a1_23; qv3y = Q01*a1_03 + Q11*a1_13 + Q12*a1_23; qv3z = Q02*a1_03 + Q12*a1_13 + Q22*a1_23

    _store_norm(desc_ptr, offs, mask, 29, inv_neg_s5    * (a1_00*qv0x + a1_10*qv0y + a1_20*qv0z), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 31, inv_neg_s5_s2 * (a1_00*qv1x + a1_10*qv1y + a1_20*qv1z), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 33, inv_neg_s5_s2 * (a1_00*qv2x + a1_10*qv2y + a1_20*qv2z), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 35, inv_neg_s5_s2 * (a1_00*qv3x + a1_10*qv3y + a1_20*qv3z), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 37, inv_neg_s5    * (a1_01*qv1x + a1_11*qv1y + a1_21*qv1z), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 39, inv_neg_s5_s2 * (a1_01*qv2x + a1_11*qv2y + a1_21*qv2z), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 41, inv_neg_s5_s2 * (a1_01*qv3x + a1_11*qv3y + a1_21*qv3z), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 43, inv_neg_s5    * (a1_02*qv2x + a1_12*qv2y + a1_22*qv2z), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 45, inv_neg_s5_s2 * (a1_02*qv3x + a1_12*qv3y + a1_22*qv3z), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 47, inv_neg_s5    * (a1_03*qv3x + a1_13*qv3y + a1_23*qv3z), mean_ptr, inv_std_ptr)

    _store_norm(desc_ptr, offs, mask, 56, qv0x*qv0x + qv0y*qv0y + qv0z*qv0z, mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 57, qv1x*qv1x + qv1y*qv1y + qv1z*qv1z, mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 58, qv2x*qv2x + qv2y*qv2y + qv2z*qv2z, mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 59, qv3x*qv3x + qv3y*qv3y + qv3z*qv3z, mean_ptr, inv_std_ptr)

    # 5. Sparse b222 (cols 48..51)
    s3 = 1.7320508075688772
    _store_norm(desc_ptr, offs, mask, 48, _b222_T(p0,p1,p2,p3,p4, p0,p1,p2,p3,p4, p0,p1,p2,p3,p4), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 49, s3 * _b222_T(p0,p1,p2,p3,p4, p0,p1,p2,p3,p4, q0,q1,q2,q3,q4), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 50, s3 * _b222_T(p0,p1,p2,p3,p4, q0,q1,q2,q3,q4, q0,q1,q2,q3,q4), mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 51, _b222_T(q0,q1,q2,q3,q4, q0,q1,q2,q3,q4, q0,q1,q2,q3,q4), mean_ptr, inv_std_ptr)

    # 6. div0, divp (cols 60..61) and type embedding (cols 62..69)
    _store_norm(desc_ptr, offs, mask, 60, div0, mean_ptr, inv_std_ptr)
    _store_norm(desc_ptr, offs, mask, 61, divp, mean_ptr, inv_std_ptr)
    lt = tl.load(ltype_ptr + offs, mask=mask, other=0)
    for c in tl.static_range(0, 8):
        tev = tl.load(te_ptr + lt * 8 + c, mask=mask, other=0.0)
        _store_norm(desc_ptr, offs, mask, 62 + c, tev, mean_ptr, inv_std_ptr)


@triton.jit
def _load_draw(d_desc_ptr, offs, mask, col, inv_std_ptr):
    return tl.load(d_desc_ptr + offs * 128 + col, mask=mask, other=0.0) * tl.load(inv_std_ptr + col)


@triton.jit
def _probe_bwd(
    q0, q1, q2, q3, q4,
    a1_00, a1_01, a1_02, a1_03,
    a1_10, a1_11, a1_12, a1_13,
    a1_20, a1_21, a1_22, a1_23,
    db00, db01, db02, db03, db11, db12, db13, db22, db23, db33,
    dq0, dq1, dq2, dq3,
):
    """Exact backward of b112 + quartic for one probe b, returning (d_a1[3x4], d_q[5])."""
    inv_s2 = 0.7071067811865475
    inv_s6 = 0.40824829046386307
    inv_neg_s5 = -0.4472135954999579
    s2 = 1.4142135623730951
    c_diag = inv_neg_s5
    c_off = inv_neg_s5 * s2

    # Symmetric B matrix (4x4): B_ac + B_ca = 2*db_aa on diag, db_ac*sqrt(2) on off-diag!
    # Wait: in forward, E = sum_{a<=c} w_{ac} (v_a . Q v_c) where Q is symmetric!
    # So d/dv_a = sum_c M_{ac} (Q v_c) where M_{aa} = 2*c_diag*db_aa, M_{ac}=M_{ca}=c_off*db_{ac} (a<c)!!
    # Check: v_a . Q v_a -> grad wrt v_a is 2 * Q v_a; v_a . Q v_c (a<c) -> grad wrt v_a is Q v_c, wrt v_c is Q v_a!
    # And d/dQ = sum_{a<=c} w_{ac} (v_a v_c^T) -> symmetrized: 0.5 * sum_{a,c} M_{ac} v_a v_c^T!!
    Q00 = -q2 * inv_s6 + q4 * inv_s2; Q11 = -q2 * inv_s6 - q4 * inv_s2; Q22 = 2.0 * q2 * inv_s6
    Q01 = q0 * inv_s2; Q12 = q1 * inv_s2; Q02 = q3 * inv_s2

    qv0x = Q00*a1_00 + Q01*a1_10 + Q02*a1_20; qv0y = Q01*a1_00 + Q11*a1_10 + Q12*a1_20; qv0z = Q02*a1_00 + Q12*a1_10 + Q22*a1_20
    qv1x = Q00*a1_01 + Q01*a1_11 + Q02*a1_21; qv1y = Q01*a1_01 + Q11*a1_11 + Q12*a1_21; qv1z = Q02*a1_01 + Q12*a1_11 + Q22*a1_21
    qv2x = Q00*a1_02 + Q01*a1_12 + Q02*a1_22; qv2y = Q01*a1_02 + Q11*a1_12 + Q12*a1_22; qv2z = Q02*a1_02 + Q12*a1_12 + Q22*a1_22
    qv3x = Q00*a1_03 + Q01*a1_13 + Q02*a1_23; qv3y = Q01*a1_03 + Q11*a1_13 + Q12*a1_23; qv3z = Q02*a1_03 + Q12*a1_13 + Q22*a1_23

    # Upper triangular weights w_{ac} (a <= c):
    w00 = c_diag * db00; w01 = c_off * db01; w02 = c_off * db02; w03 = c_off * db03
    w11 = c_diag * db11; w12 = c_off * db12; w13 = c_off * db13
    w22 = c_diag * db22; w23 = c_off * db23; w33 = c_diag * db33

    # d_Qv[:, a] from b112 (v_a1 . Qv_a2 -> d_Qv_a2 += w_{a1,a2} v_a1) + 2*dq_a * Qv_a:
    # Note: in forward we evaluated b112(a1, a2) = v_{a1} . Qv_{a2} for a1 <= a2!
    # Wait: by symmetry of Q, v_{a1} . Q v_{a2} == v_{a2} . Q v_{a1}, so:
    # d_v_a (direct) = sum_{c>=a} w_{ac} Qv_c
    # d_Qv_c (before Q) = sum_{a<=c} w_{ac} v_a + 2 * dq_c * Qv_c
    dqv0x = w00*a1_00 + 2.0*dq0*qv0x; dqv0y = w00*a1_10 + 2.0*dq0*qv0y; dqv0z = w00*a1_20 + 2.0*dq0*qv0z
    dqv1x = w01*a1_00 + w11*a1_01 + 2.0*dq1*qv1x; dqv1y = w01*a1_10 + w11*a1_11 + 2.0*dq1*qv1y; dqv1z = w01*a1_20 + w11*a1_21 + 2.0*dq1*qv1z
    dqv2x = w02*a1_00 + w12*a1_01 + w22*a1_02 + 2.0*dq2*qv2x; dqv2y = w02*a1_10 + w12*a1_11 + w22*a1_12 + 2.0*dq2*qv2y; dqv2z = w02*a1_20 + w12*a1_21 + w22*a1_22 + 2.0*dq2*qv2z
    dqv3x = w03*a1_00 + w13*a1_01 + w23*a1_02 + w33*a1_03 + 2.0*dq3*qv3x; dqv3y = w03*a1_10 + w13*a1_11 + w23*a1_12 + w33*a1_13 + 2.0*dq3*qv3y; dqv3z = w03*a1_20 + w13*a1_21 + w23*a1_22 + w33*a1_23 + 2.0*dq3*qv3z

    # d_Q = sum_a dqv_a outer v_a
    dQ00 = dqv0x*a1_00 + dqv1x*a1_01 + dqv2x*a1_02 + dqv3x*a1_03
    dQ11 = dqv0y*a1_10 + dqv1y*a1_11 + dqv2y*a1_12 + dqv3y*a1_13
    dQ22 = dqv0z*a1_20 + dqv1z*a1_21 + dqv2z*a1_22 + dqv3z*a1_23
    dQ01_s = (dqv0x*a1_10 + dqv1x*a1_11 + dqv2x*a1_12 + dqv3x*a1_13) + (dqv0y*a1_00 + dqv1y*a1_01 + dqv2y*a1_02 + dqv3y*a1_03)
    dQ12_s = (dqv0y*a1_20 + dqv1y*a1_21 + dqv2y*a1_22 + dqv3y*a1_23) + (dqv0z*a1_10 + dqv1z*a1_11 + dqv2z*a1_12 + dqv3z*a1_13)
    dQ02_s = (dqv0x*a1_20 + dqv1x*a1_21 + dqv2x*a1_22 + dqv3x*a1_23) + (dqv0z*a1_00 + dqv1z*a1_01 + dqv2z*a1_02 + dqv3z*a1_03)

    gp0 = dQ01_s * inv_s2
    gp1 = dQ12_s * inv_s2
    gp2 = (-dQ00 - dQ11 + 2.0 * dQ22) * inv_s6
    gp3 = dQ02_s * inv_s2
    gp4 = (dQ00 - dQ11) * inv_s2

    # d_a1 = d_v_direct + Q^T dqv = d_v_direct + Q dqv
    da00 = w00*qv0x + w01*qv1x + w02*qv2x + w03*qv3x + Q00*dqv0x + Q01*dqv0y + Q02*dqv0z
    da10 = w00*qv0y + w01*qv1y + w02*qv2y + w03*qv3y + Q01*dqv0x + Q11*dqv0y + Q12*dqv0z
    da20 = w00*qv0z + w01*qv1z + w02*qv2z + w03*qv3z + Q02*dqv0x + Q12*dqv0y + Q22*dqv0z

    da01 = w11*qv1x + w12*qv2x + w13*qv3x + Q00*dqv1x + Q01*dqv1y + Q02*dqv1z
    da11 = w11*qv1y + w12*qv2y + w13*qv3y + Q01*dqv1x + Q11*dqv1y + Q12*dqv1z
    da21 = w11*qv1z + w12*qv2z + w13*qv3z + Q02*dqv1x + Q12*dqv1y + Q22*dqv1z

    da02 = w22*qv2x + w23*qv3x + Q00*dqv2x + Q01*dqv2y + Q02*dqv2z
    da12 = w22*qv2y + w23*qv3y + Q01*dqv2x + Q11*dqv2y + Q12*dqv2z
    da22 = w22*qv2z + w23*qv3z + Q02*dqv2x + Q12*dqv2y + Q22*dqv2z

    da03 = w33*qv3x + Q00*dqv3x + Q01*dqv3y + Q02*dqv3z
    da13 = w33*qv3y + Q01*dqv3x + Q11*dqv3y + Q12*dqv3z
    da23 = w33*qv3z + Q02*dqv3x + Q12*dqv3y + Q22*dqv3z

    return da00, da01, da02, da03, da10, da11, da12, da13, da20, da21, da22, da23, gp0, gp1, gp2, gp3, gp4


@triton.jit
def readout_bwd_kernel(
    moments_ptr,    # [42, N] float32 SoA
    d_desc_ptr,     # [N, 128] float32
    wa1_ptr,        # [16] float32
    wa2_ptr,        # [16] float32
    wp2_ptr,        # [8] float32
    inv_std_ptr,    # [70] float32
    d_moments_ptr,  # [N, 48] float32 AoS padded!
    N,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N

    d0 = tl.load(moments_ptr + 0 * N + offs, mask=mask, other=0.0)
    dp = tl.load(moments_ptr + 1 * N + offs, mask=mask, other=0.0)
    div0 = tl.sqrt(d0 + 0.25)
    divp = tl.sqrt(dp + 0.25)
    inv0 = 1.0 / div0
    invp = 1.0 / divp

    d_div0 = _load_draw(d_desc_ptr, offs, mask, 60, inv_std_ptr)
    d_divp = _load_draw(d_desc_ptr, offs, mask, 61, inv_std_ptr)

    # 1. Backprop x0 (cols 0..7) -> d_s0[0..7] and d_div0
    dm_base = offs * 48
    for c in tl.static_range(0, 8):
        x0c = tl.load(moments_ptr + (2 + c) * N + offs, mask=mask, other=0.0) * inv0
        dx0c = _load_draw(d_desc_ptr, offs, mask, c, inv_std_ptr)
        tl.store(d_moments_ptr + dm_base + (2 + c), dx0c * inv0, mask=mask)
        d_div0 -= dx0c * x0c * inv0
    tl.store(d_moments_ptr + dm_base + 0, 0.5 * d_div0 * inv0, mask=mask)

    # 2. Recompute x1, a1, x2, a2, p2
    x1_00 = tl.load(moments_ptr + 10 * N + offs, mask=mask, other=0.0) * invp
    x1_01 = tl.load(moments_ptr + 11 * N + offs, mask=mask, other=0.0) * invp
    x1_02 = tl.load(moments_ptr + 12 * N + offs, mask=mask, other=0.0) * invp
    x1_03 = tl.load(moments_ptr + 13 * N + offs, mask=mask, other=0.0) * invp
    x1_10 = tl.load(moments_ptr + 14 * N + offs, mask=mask, other=0.0) * invp
    x1_11 = tl.load(moments_ptr + 15 * N + offs, mask=mask, other=0.0) * invp
    x1_12 = tl.load(moments_ptr + 16 * N + offs, mask=mask, other=0.0) * invp
    x1_13 = tl.load(moments_ptr + 17 * N + offs, mask=mask, other=0.0) * invp
    x1_20 = tl.load(moments_ptr + 18 * N + offs, mask=mask, other=0.0) * invp
    x1_21 = tl.load(moments_ptr + 19 * N + offs, mask=mask, other=0.0) * invp
    x1_22 = tl.load(moments_ptr + 20 * N + offs, mask=mask, other=0.0) * invp
    x1_23 = tl.load(moments_ptr + 21 * N + offs, mask=mask, other=0.0) * invp

    a1_00, a1_01, a1_02, a1_03 = _align4(x1_00, x1_01, x1_02, x1_03, wa1_ptr)
    a1_10, a1_11, a1_12, a1_13 = _align4(x1_10, x1_11, x1_12, x1_13, wa1_ptr)
    a1_20, a1_21, a1_22, a1_23 = _align4(x1_20, x1_21, x1_22, x1_23, wa1_ptr)

    x2_00 = tl.load(moments_ptr + 22 * N + offs, mask=mask, other=0.0) * invp
    x2_01 = tl.load(moments_ptr + 23 * N + offs, mask=mask, other=0.0) * invp
    x2_02 = tl.load(moments_ptr + 24 * N + offs, mask=mask, other=0.0) * invp
    x2_03 = tl.load(moments_ptr + 25 * N + offs, mask=mask, other=0.0) * invp
    x2_10 = tl.load(moments_ptr + 26 * N + offs, mask=mask, other=0.0) * invp
    x2_11 = tl.load(moments_ptr + 27 * N + offs, mask=mask, other=0.0) * invp
    x2_12 = tl.load(moments_ptr + 28 * N + offs, mask=mask, other=0.0) * invp
    x2_13 = tl.load(moments_ptr + 29 * N + offs, mask=mask, other=0.0) * invp
    x2_20 = tl.load(moments_ptr + 30 * N + offs, mask=mask, other=0.0) * invp
    x2_21 = tl.load(moments_ptr + 31 * N + offs, mask=mask, other=0.0) * invp
    x2_22 = tl.load(moments_ptr + 32 * N + offs, mask=mask, other=0.0) * invp
    x2_23 = tl.load(moments_ptr + 33 * N + offs, mask=mask, other=0.0) * invp
    x2_30 = tl.load(moments_ptr + 34 * N + offs, mask=mask, other=0.0) * invp
    x2_31 = tl.load(moments_ptr + 35 * N + offs, mask=mask, other=0.0) * invp
    x2_32 = tl.load(moments_ptr + 36 * N + offs, mask=mask, other=0.0) * invp
    x2_33 = tl.load(moments_ptr + 37 * N + offs, mask=mask, other=0.0) * invp
    x2_40 = tl.load(moments_ptr + 38 * N + offs, mask=mask, other=0.0) * invp
    x2_41 = tl.load(moments_ptr + 39 * N + offs, mask=mask, other=0.0) * invp
    x2_42 = tl.load(moments_ptr + 40 * N + offs, mask=mask, other=0.0) * invp
    x2_43 = tl.load(moments_ptr + 41 * N + offs, mask=mask, other=0.0) * invp

    a2_00, a2_01, a2_02, a2_03 = _align4(x2_00, x2_01, x2_02, x2_03, wa2_ptr)
    a2_10, a2_11, a2_12, a2_13 = _align4(x2_10, x2_11, x2_12, x2_13, wa2_ptr)
    a2_20, a2_21, a2_22, a2_23 = _align4(x2_20, x2_21, x2_22, x2_23, wa2_ptr)
    a2_30, a2_31, a2_32, a2_33 = _align4(x2_30, x2_31, x2_32, x2_33, wa2_ptr)
    a2_40, a2_41, a2_42, a2_43 = _align4(x2_40, x2_41, x2_42, x2_43, wa2_ptr)

    wp00 = tl.load(wp2_ptr + 0); wp01 = tl.load(wp2_ptr + 1)
    wp10 = tl.load(wp2_ptr + 2); wp11 = tl.load(wp2_ptr + 3)
    wp20 = tl.load(wp2_ptr + 4); wp21 = tl.load(wp2_ptr + 5)
    wp30 = tl.load(wp2_ptr + 6); wp31 = tl.load(wp2_ptr + 7)

    p0 = a2_00*wp00 + a2_01*wp10 + a2_02*wp20 + a2_03*wp30
    p1 = a2_10*wp00 + a2_11*wp10 + a2_12*wp20 + a2_13*wp30
    p2 = a2_20*wp00 + a2_21*wp10 + a2_22*wp20 + a2_23*wp30
    p3 = a2_30*wp00 + a2_31*wp10 + a2_32*wp20 + a2_33*wp30
    p4 = a2_40*wp00 + a2_41*wp10 + a2_42*wp20 + a2_43*wp30

    q0 = a2_00*wp01 + a2_01*wp11 + a2_02*wp21 + a2_03*wp31
    q1 = a2_10*wp01 + a2_11*wp11 + a2_12*wp21 + a2_13*wp31
    q2 = a2_20*wp01 + a2_21*wp11 + a2_22*wp21 + a2_23*wp31
    q3 = a2_30*wp01 + a2_31*wp11 + a2_32*wp21 + a2_33*wp31
    q4 = a2_40*wp01 + a2_41*wp11 + a2_42*wp21 + a2_43*wp31

    # 3. Backprop b112 + quartic for probe b=0 and b=1
    da00,da01,da02,da03, da10,da11,da12,da13, da20,da21,da22,da23, dp0,dp1,dp2,dp3,dp4 = _probe_bwd(
        p0,p1,p2,p3,p4,
        a1_00,a1_01,a1_02,a1_03, a1_10,a1_11,a1_12,a1_13, a1_20,a1_21,a1_22,a1_23,
        _load_draw(d_desc_ptr, offs, mask, 28, inv_std_ptr),
        _load_draw(d_desc_ptr, offs, mask, 30, inv_std_ptr),
        _load_draw(d_desc_ptr, offs, mask, 32, inv_std_ptr),
        _load_draw(d_desc_ptr, offs, mask, 34, inv_std_ptr),
        _load_draw(d_desc_ptr, offs, mask, 36, inv_std_ptr),
        _load_draw(d_desc_ptr, offs, mask, 38, inv_std_ptr),
        _load_draw(d_desc_ptr, offs, mask, 40, inv_std_ptr),
        _load_draw(d_desc_ptr, offs, mask, 42, inv_std_ptr),
        _load_draw(d_desc_ptr, offs, mask, 44, inv_std_ptr),
        _load_draw(d_desc_ptr, offs, mask, 46, inv_std_ptr),
        _load_draw(d_desc_ptr, offs, mask, 52, inv_std_ptr),
        _load_draw(d_desc_ptr, offs, mask, 53, inv_std_ptr),
        _load_draw(d_desc_ptr, offs, mask, 54, inv_std_ptr),
        _load_draw(d_desc_ptr, offs, mask, 55, inv_std_ptr),
    )
    e00,e01,e02,e03, e10,e11,e12,e13, e20,e21,e22,e23, dq0,dq1,dq2,dq3,dq4 = _probe_bwd(
        q0,q1,q2,q3,q4,
        a1_00,a1_01,a1_02,a1_03, a1_10,a1_11,a1_12,a1_13, a1_20,a1_21,a1_22,a1_23,
        _load_draw(d_desc_ptr, offs, mask, 29, inv_std_ptr),
        _load_draw(d_desc_ptr, offs, mask, 31, inv_std_ptr),
        _load_draw(d_desc_ptr, offs, mask, 33, inv_std_ptr),
        _load_draw(d_desc_ptr, offs, mask, 35, inv_std_ptr),
        _load_draw(d_desc_ptr, offs, mask, 37, inv_std_ptr),
        _load_draw(d_desc_ptr, offs, mask, 39, inv_std_ptr),
        _load_draw(d_desc_ptr, offs, mask, 41, inv_std_ptr),
        _load_draw(d_desc_ptr, offs, mask, 43, inv_std_ptr),
        _load_draw(d_desc_ptr, offs, mask, 45, inv_std_ptr),
        _load_draw(d_desc_ptr, offs, mask, 47, inv_std_ptr),
        _load_draw(d_desc_ptr, offs, mask, 56, inv_std_ptr),
        _load_draw(d_desc_ptr, offs, mask, 57, inv_std_ptr),
        _load_draw(d_desc_ptr, offs, mask, 58, inv_std_ptr),
        _load_draw(d_desc_ptr, offs, mask, 59, inv_std_ptr),
    )
    da00 += e00; da01 += e01; da02 += e02; da03 += e03
    da10 += e10; da11 += e11; da12 += e12; da13 += e13
    da20 += e20; da21 += e21; da22 += e22; da23 += e23

    # 4. Backprop sparse b222 (cols 48..51) -> dp0..dp4, dq0..dq4
    s3 = 1.7320508075688772
    g_b0 = _load_draw(d_desc_ptr, offs, mask, 48, inv_std_ptr)
    g_b1 = _load_draw(d_desc_ptr, offs, mask, 49, inv_std_ptr)
    g_b2 = _load_draw(d_desc_ptr, offs, mask, 50, inv_std_ptr)
    g_b3 = _load_draw(d_desc_ptr, offs, mask, 51, inv_std_ptr)
    pp0, pp1, pp2, pp3, pp4 = _b222_B(p0,p1,p2,p3,p4, p0,p1,p2,p3,p4)
    pq0, pq1, pq2, pq3, pq4 = _b222_B(p0,p1,p2,p3,p4, q0,q1,q2,q3,q4)
    qq0, qq1, qq2, qq3, qq4 = _b222_B(q0,q1,q2,q3,q4, q0,q1,q2,q3,q4)

    dp0 += 3.0*g_b0*pp0 + (2.0*s3)*g_b1*pq0 + s3*g_b2*qq0
    dp1 += 3.0*g_b0*pp1 + (2.0*s3)*g_b1*pq1 + s3*g_b2*qq1
    dp2 += 3.0*g_b0*pp2 + (2.0*s3)*g_b1*pq2 + s3*g_b2*qq2
    dp3 += 3.0*g_b0*pp3 + (2.0*s3)*g_b1*pq3 + s3*g_b2*qq3
    dp4 += 3.0*g_b0*pp4 + (2.0*s3)*g_b1*pq4 + s3*g_b2*qq4

    dq0 += s3*g_b1*pp0 + (2.0*s3)*g_b2*pq0 + 3.0*g_b3*qq0
    dq1 += s3*g_b1*pp1 + (2.0*s3)*g_b2*pq1 + 3.0*g_b3*qq1
    dq2 += s3*g_b1*pp2 + (2.0*s3)*g_b2*pq2 + 3.0*g_b3*qq2
    dq3 += s3*g_b1*pp3 + (2.0*s3)*g_b2*pq3 + 3.0*g_b3*qq3
    dq4 += s3*g_b1*pp4 + (2.0*s3)*g_b2*pq4 + 3.0*g_b3*qq4

    # 5. Add Gram g1 backward (cols 8..17) to d_a1
    s2 = 1.4142135623730951
    m00 = 2.0 * _load_draw(d_desc_ptr, offs, mask, 8,  inv_std_ptr)
    m01 = s2  * _load_draw(d_desc_ptr, offs, mask, 9,  inv_std_ptr)
    m02 = s2  * _load_draw(d_desc_ptr, offs, mask, 10, inv_std_ptr)
    m03 = s2  * _load_draw(d_desc_ptr, offs, mask, 11, inv_std_ptr)
    m11 = 2.0 * _load_draw(d_desc_ptr, offs, mask, 12, inv_std_ptr)
    m12 = s2  * _load_draw(d_desc_ptr, offs, mask, 13, inv_std_ptr)
    m13 = s2  * _load_draw(d_desc_ptr, offs, mask, 14, inv_std_ptr)
    m22 = 2.0 * _load_draw(d_desc_ptr, offs, mask, 15, inv_std_ptr)
    m23 = s2  * _load_draw(d_desc_ptr, offs, mask, 16, inv_std_ptr)
    m33 = 2.0 * _load_draw(d_desc_ptr, offs, mask, 17, inv_std_ptr)

    da00 += a1_00*m00 + a1_01*m01 + a1_02*m02 + a1_03*m03
    da01 += a1_00*m01 + a1_01*m11 + a1_02*m12 + a1_03*m13
    da02 += a1_00*m02 + a1_01*m12 + a1_02*m22 + a1_03*m23
    da03 += a1_00*m03 + a1_01*m13 + a1_02*m23 + a1_03*m33

    da10 += a1_10*m00 + a1_11*m01 + a1_12*m02 + a1_13*m03
    da11 += a1_10*m01 + a1_11*m11 + a1_12*m12 + a1_13*m13
    da12 += a1_10*m02 + a1_11*m12 + a1_12*m22 + a1_13*m23
    da13 += a1_10*m03 + a1_11*m13 + a1_12*m23 + a1_13*m33

    da20 += a1_20*m00 + a1_21*m01 + a1_22*m02 + a1_23*m03
    da21 += a1_20*m01 + a1_21*m11 + a1_22*m12 + a1_23*m13
    da22 += a1_20*m02 + a1_21*m12 + a1_22*m22 + a1_23*m23
    da23 += a1_20*m03 + a1_21*m13 + a1_22*m23 + a1_23*m33

    # Backprop wa1 -> dx1 -> d_s1 (cols 10..21) & accumulate d_divp
    dx00, dx01, dx02, dx03 = _align4_T(da00, da01, da02, da03, wa1_ptr)
    dx10, dx11, dx12, dx13 = _align4_T(da10, da11, da12, da13, wa1_ptr)
    dx20, dx21, dx22, dx23 = _align4_T(da20, da21, da22, da23, wa1_ptr)
    d_divp -= (
        dx00*x1_00 + dx01*x1_01 + dx02*x1_02 + dx03*x1_03
        + dx10*x1_10 + dx11*x1_11 + dx12*x1_12 + dx13*x1_13
        + dx20*x1_20 + dx21*x1_21 + dx22*x1_22 + dx23*x1_23
    ) * invp
    tl.store(d_moments_ptr + dm_base + 10, dx00 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 11, dx01 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 12, dx02 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 13, dx03 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 14, dx10 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 15, dx11 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 16, dx12 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 17, dx13 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 18, dx20 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 19, dx21 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 20, dx22 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 21, dx23 * invp, mask=mask)

    # 6. Combine d_p2 @ wp2^T + Gram g2 backward (cols 18..27) -> d_a2 -> d_x2 -> d_s2 (cols 22..41)
    n00 = 2.0 * _load_draw(d_desc_ptr, offs, mask, 18, inv_std_ptr)
    n01 = s2  * _load_draw(d_desc_ptr, offs, mask, 19, inv_std_ptr)
    n02 = s2  * _load_draw(d_desc_ptr, offs, mask, 20, inv_std_ptr)
    n03 = s2  * _load_draw(d_desc_ptr, offs, mask, 21, inv_std_ptr)
    n11 = 2.0 * _load_draw(d_desc_ptr, offs, mask, 22, inv_std_ptr)
    n12 = s2  * _load_draw(d_desc_ptr, offs, mask, 23, inv_std_ptr)
    n13 = s2  * _load_draw(d_desc_ptr, offs, mask, 24, inv_std_ptr)
    n22 = 2.0 * _load_draw(d_desc_ptr, offs, mask, 25, inv_std_ptr)
    n23 = s2  * _load_draw(d_desc_ptr, offs, mask, 26, inv_std_ptr)
    n33 = 2.0 * _load_draw(d_desc_ptr, offs, mask, 27, inv_std_ptr)

    # Row m=0..4 of a2
    r00,r01,r02,r03 = _align4_T(
        dp0*wp00 + dq0*wp01 + a2_00*n00 + a2_01*n01 + a2_02*n02 + a2_03*n03,
        dp0*wp10 + dq0*wp11 + a2_00*n01 + a2_01*n11 + a2_02*n12 + a2_03*n13,
        dp0*wp20 + dq0*wp21 + a2_00*n02 + a2_01*n12 + a2_02*n22 + a2_03*n23,
        dp0*wp30 + dq0*wp31 + a2_00*n03 + a2_01*n13 + a2_02*n23 + a2_03*n33, wa2_ptr)
    r10,r11,r12,r13 = _align4_T(
        dp1*wp00 + dq1*wp01 + a2_10*n00 + a2_11*n01 + a2_12*n02 + a2_13*n03,
        dp1*wp10 + dq1*wp11 + a2_10*n01 + a2_11*n11 + a2_12*n12 + a2_13*n13,
        dp1*wp20 + dq1*wp21 + a2_10*n02 + a2_11*n12 + a2_12*n22 + a2_13*n23,
        dp1*wp30 + dq1*wp31 + a2_10*n03 + a2_11*n13 + a2_12*n23 + a2_13*n33, wa2_ptr)
    r20,r21,r22,r23 = _align4_T(
        dp2*wp00 + dq2*wp01 + a2_20*n00 + a2_21*n01 + a2_22*n02 + a2_23*n03,
        dp2*wp10 + dq2*wp11 + a2_20*n01 + a2_21*n11 + a2_22*n12 + a2_23*n13,
        dp2*wp20 + dq2*wp21 + a2_20*n02 + a2_21*n12 + a2_22*n22 + a2_23*n23,
        dp2*wp30 + dq2*wp31 + a2_20*n03 + a2_21*n13 + a2_22*n23 + a2_23*n33, wa2_ptr)
    r30,r31,r32,r33 = _align4_T(
        dp3*wp00 + dq3*wp01 + a2_30*n00 + a2_31*n01 + a2_32*n02 + a2_33*n03,
        dp3*wp10 + dq3*wp11 + a2_30*n01 + a2_31*n11 + a2_32*n12 + a2_33*n13,
        dp3*wp20 + dq3*wp21 + a2_30*n02 + a2_31*n12 + a2_32*n22 + a2_33*n23,
        dp3*wp30 + dq3*wp31 + a2_30*n03 + a2_31*n13 + a2_32*n23 + a2_33*n33, wa2_ptr)
    r40,r41,r42,r43 = _align4_T(
        dp4*wp00 + dq4*wp01 + a2_40*n00 + a2_41*n01 + a2_42*n02 + a2_43*n03,
        dp4*wp10 + dq4*wp11 + a2_40*n01 + a2_41*n11 + a2_42*n12 + a2_43*n13,
        dp4*wp20 + dq4*wp21 + a2_40*n02 + a2_41*n12 + a2_42*n22 + a2_43*n23,
        dp4*wp30 + dq4*wp31 + a2_40*n03 + a2_41*n13 + a2_42*n23 + a2_43*n33, wa2_ptr)

    d_divp -= (
        r00*x2_00 + r01*x2_01 + r02*x2_02 + r03*x2_03
        + r10*x2_10 + r11*x2_11 + r12*x2_12 + r13*x2_13
        + r20*x2_20 + r21*x2_21 + r22*x2_22 + r23*x2_23
        + r30*x2_30 + r31*x2_31 + r32*x2_32 + r33*x2_33
        + r40*x2_40 + r41*x2_41 + r42*x2_42 + r43*x2_43
    ) * invp
    tl.store(d_moments_ptr + dm_base + 1, 0.5 * d_divp * invp, mask=mask)

    tl.store(d_moments_ptr + dm_base + 22, r00 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 23, r01 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 24, r02 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 25, r03 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 26, r10 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 27, r11 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 28, r12 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 29, r13 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 30, r20 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 31, r21 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 32, r22 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 33, r23 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 34, r30 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 35, r31 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 36, r32 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 37, r33 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 38, r40 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 39, r41 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 40, r42 * invp, mask=mask)
    tl.store(d_moments_ptr + dm_base + 41, r43 * invp, mask=mask)


def pack_model_tables(model_path: Path, active_elems: list[str], device: str = "musa"):
    """Load DPA4C-Nano checkpoint and precompute compact GPU-resident inference tables."""
    from dpa4c_analytic_ref import build_radial_cubic_spline, precompute_pair_film_table

    sd = torch.load(model_path, map_location="cpu", weights_only=False)["model"]
    tmap = sd["_extra_state"]["model_params"]["type_map"]
    g_ids = [tmap.index(el) for el in active_elems]
    K = len(g_ids)

    sp_coeffs, h_sp = build_radial_cubic_spline(sd, n_bins=2048, rcut=6.0)  # (2048, 8, 4)
    pf_scale_full, pf_shift_full = precompute_pair_film_table(sd)  # (119, 119, 8)
    idx_g = np.array(g_ids, dtype=np.int64)
    pf_scale = pf_scale_full[np.ix_(idx_g, idx_g)].copy()  # (K, K, 8)
    pf_shift = pf_shift_full[np.ix_(idx_g, idx_g)].copy()

    pfx = "model.Default.atomic_model."
    dpfx = pfx + "descriptor."
    fpfx = pfx + "fitting_net.nets._networks.0.layers."

    def pad_w(w: np.ndarray):
        out = np.zeros((128, 128), dtype=np.float32)
        out[: w.shape[0], : w.shape[1]] = w
        return out

    def pad_b(b: np.ndarray):
        out = np.zeros((128,), dtype=np.float32)
        out[: b.shape[0]] = b
        return out

    te_full = sd[dpfx + "type_embedding.adam_type_embedding"].numpy().astype(np.float32)
    out_bias_full = sd[pfx + "out_bias"].numpy().astype(np.float64)[0, :, 0]

    def T(arr, dtype=torch.float32):
        return torch.as_tensor(np.ascontiguousarray(arr), device=device, dtype=dtype)

    return {
        "K": K,
        "g_ids": g_ids,
        "N_BINS": 2048,
        "INV_H": float(1.0 / h_sp),
        "sp_c0": T(sp_coeffs[:, :, 0]),
        "sp_c1": T(sp_coeffs[:, :, 1]),
        "sp_c2": T(sp_coeffs[:, :, 2]),
        "sp_c3": T(sp_coeffs[:, :, 3]),
        "pf_scale": T(pf_scale),
        "pf_shift": T(pf_shift),
        "wa1": T(sd[dpfx + "readout.channel_alignment.0.w"].numpy()),
        "wa2": T(sd[dpfx + "readout.channel_alignment.1.w"].numpy()),
        "wp2": T(sd[dpfx + "readout.probe_projections.1.w"].numpy()),
        "te": T(te_full[idx_g]),
        "mean": T(sd[dpfx + "mean"].numpy()),
        "inv_std": T(1.0 / sd[dpfx + "stddev"].numpy().astype(np.float32)),
        "w0": T(pad_w(sd[fpfx + "0.w"].numpy().astype(np.float32))),
        "b0": T(pad_b(sd[fpfx + "0.b"].numpy().astype(np.float32))),
        "w1": T(pad_w(sd[fpfx + "1.w"].numpy().astype(np.float32))),
        "b1": T(pad_b(sd[fpfx + "1.b"].numpy().astype(np.float32))),
        "w2": T(pad_w(sd[fpfx + "2.w"].numpy().astype(np.float32))),
        "b2": T(pad_b(sd[fpfx + "2.b"].numpy().astype(np.float32))),
        "w3": T(pad_b(sd[fpfx + "3.w"].numpy().astype(np.float32).reshape(-1))),
        "b3": T(sd[fpfx + "3.b"].numpy().astype(np.float32).reshape(1)),
        "out_bias": T(out_bias_full[idx_g], dtype=torch.float64),
    }


def build_packed_nbr_cpu(pos: np.ndarray, cell: np.ndarray, r_verlet: float = 7.2):
    """Build exact symmetric packed Verlet neighbor list (j | ((sx+3)<<23) | ((sy+3)<<26) | ((sz+3)<<29))."""
    from ase import Atoms
    from ase.neighborlist import primitive_neighbor_list

    n = len(pos)
    i_idx, j_idx, S = primitive_neighbor_list("ijS", [True, True, True], cell, pos, r_verlet, self_interaction=False)
    cnts = np.bincount(i_idx, minlength=n).astype(np.int32)
    cap = max(32, int(cnts.max()) + 16)
    # Round cap up to multiple of 32
    cap = ((cap + 31) // 32) * 32
    packed = np.zeros((n, cap), dtype=np.int32)
    order = np.argsort(i_idx, kind="stable")
    i_s, j_s, S_s = i_idx[order], j_idx[order], S[order]
    assert np.all(np.abs(S_s) <= 3), f"Shift out of [-3, 3]: {S_s.min()}..{S_s.max()}"
    codes = (
        j_s.astype(np.int32)
        | ((S_s[:, 0].astype(np.int32) + 3) << 23)
        | ((S_s[:, 1].astype(np.int32) + 3) << 26)
        | ((S_s[:, 2].astype(np.int32) + 3) << 29)
    )
    offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(cnts, out=offsets[1:])
    for i in range(n):
        c = int(cnts[i])
        if c > 0:
            packed[i, :c] = codes[offsets[i] : offsets[i + 1]]
    return packed, cnts, cap


def verify_and_benchmark():
    data_root = Path("/dev/shm/dpa-data")
    model_path = data_root / "models/pretrained-dev.pt"
    sys.path.insert(0, str(Path(__file__).parent))
    from verify_dpa4c_math import load_extxyz

    for case in ("G06-S", "G06-M", "G06-L", "A08-S", "A08-M", "A08-L", "A01-S", "A01-M", "A01-L"):
        syms, pos, cell = load_extxyz(data_root / f"inference/dev/{case}.extxyz")
        ref = np.load(data_root / f"inference/reference-energy-force/{case}.npz")
        n = len(syms)
        elems = list(dict.fromkeys(syms))
        ltype = np.array([elems.index(s) for s in syms], dtype=np.int32)
        tbl = pack_model_tables(model_path, elems, device="musa")

        packed_np, cnts_np, cap = build_packed_nbr_cpu(pos, cell, r_verlet=7.2)
        pos_g = torch.as_tensor(np.ascontiguousarray(pos), device="musa", dtype=torch.float64)
        ltype_g = torch.as_tensor(ltype, device="musa", dtype=torch.int32)
        nbr_g = torch.as_tensor(packed_np, device="musa", dtype=torch.int32)
        cnt_g = torch.as_tensor(cnts_np, device="musa", dtype=torch.int32)
        cell_g = torch.as_tensor(np.ascontiguousarray(cell.reshape(9)), device="musa", dtype=torch.float64)

        moments_g = torch.empty((42, n), device="musa", dtype=torch.float32)
        desc_g = torch.zeros((n, 128), device="musa", dtype=torch.float32)
        d_desc_g = torch.empty((n, 128), device="musa", dtype=torch.float32)
        d_moments_g = torch.empty((n, 48), device="musa", dtype=torch.float32)
        atom_e_g = torch.empty((n,), device="musa", dtype=torch.float64)
        force_g = torch.empty((n, 3), device="musa", dtype=torch.float64)
        atom_vir_g = torch.empty((n, 9), device="musa", dtype=torch.float64)

        block_e = 32 if cap <= 64 else 64
        warps_e = 1 if block_e == 32 else 2

        def run_step(compute_virial: bool = True):
            pass1_moments_kernel[(n,)](
                pos_g, ltype_g, nbr_g, cnt_g, cell_g,
                tbl["sp_c0"], tbl["sp_c1"], tbl["sp_c2"], tbl["sp_c3"],
                tbl["pf_scale"], tbl["pf_shift"], moments_g,
                n, cap, tbl["K"], tbl["N_BINS"], tbl["INV_H"],
                BLOCK_E=block_e, num_warps=warps_e,
            )
            readout_fwd_kernel[((n + 63) // 64,)](
                moments_g, ltype_g, tbl["wa1"], tbl["wa2"], tbl["wp2"],
                tbl["te"], tbl["mean"], tbl["inv_std"], desc_g,
                n, BLOCK_N=64, num_warps=2,
            )
            fitting_fwd_bwd_kernel[((n + 15) // 16,)](
                desc_g, ltype_g,
                tbl["w0"], tbl["b0"], tbl["w1"], tbl["b1"], tbl["w2"], tbl["b2"],
                tbl["w3"], tbl["b3"], tbl["out_bias"],
                atom_e_g, d_desc_g,
                n, BLOCK_N=16, num_warps=4, num_stages=1,
            )
            readout_bwd_kernel[((n + 63) // 64,)](
                moments_g, d_desc_g, tbl["wa1"], tbl["wa2"], tbl["wp2"],
                tbl["inv_std"], d_moments_g,
                n, BLOCK_N=64, num_warps=2,
            )
            pass2_force_virial_kernel[(n,)](
                pos_g, ltype_g, nbr_g, cnt_g, cell_g,
                tbl["sp_c0"], tbl["sp_c1"], tbl["sp_c2"], tbl["sp_c3"],
                tbl["pf_scale"], tbl["pf_shift"], d_moments_g,
                force_g, atom_vir_g,
                n, cap, tbl["K"], tbl["N_BINS"], tbl["INV_H"],
                BLOCK_E=block_e, COMPUTE_VIRIAL=compute_virial, num_warps=warps_e,
            )

        # Warmup & verify accuracy
        run_step(compute_virial=True)
        torch.musa.synchronize()

        e_tot = float(atom_e_g.sum().item())
        f_np = force_g.cpu().numpy()
        v_np = atom_vir_g.sum(dim=0).cpu().numpy().reshape(3, 3)
        vol = abs(float(np.linalg.det(cell)))
        s_np = v_np / vol * EV_A3_TO_GPA

        ref_e = float(np.asarray(ref["energy_eV"]).reshape(-1)[0])
        ref_f = np.asarray(ref["forces_eV_per_angstrom"], dtype=np.float64)
        ref_s = np.asarray(ref["stress_GPa"], dtype=np.float64).reshape(3, 3)

        de_atom = abs(e_tot - ref_e) / n
        f_rmse = float(np.sqrt(np.mean((f_np - ref_f) ** 2)))
        f_max = float(np.max(np.abs(f_np - ref_f)))
        s_max = float(np.max(np.abs(s_np - ref_s)))

        # Benchmark pure force-only step (steady-state NVT MD step) via Python Triton dispatch
        for _ in range(10):
            run_step(compute_virial=False)
        torch.musa.synchronize()
        iters = 200 if n < 4000 else 50
        t0 = time.perf_counter()
        for _ in range(iters):
            run_step(compute_virial=False)
        torch.musa.synchronize()
        us_py = (time.perf_counter() - t0) * 1e6 / iters
        print(
            f"[{case:5s} N={n:5d} cap={cap:3d}] |dE|/N={de_atom:.2e} F_RMSE={f_rmse:.2e} "
            f"F_max={f_max:.2e} dS_max={s_max:.2e} | py_triton={us_py:7.1f} us/step",
            flush=True,
        )
        assert de_atom <= 2e-5 and f_rmse <= 4e-5 and f_max <= 5e-4 and s_max <= 4e-4, f"Accuracy gate failed on {case}!"
    print("ALL_9_CASES_TRITON_MUSA_ANALYTIC_PASS")


if __name__ == "__main__":
    verify_and_benchmark()
