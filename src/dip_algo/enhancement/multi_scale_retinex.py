"""Multi-scale retinex with color restoration (port of ``ImageEnhancement::RunMultiScaleRetinex``).

License note: derived from ``retinex.cpp`` (Mao Y.B.), which is based on the GIMP Retinex
plug-in (Fabien Pelisson), GPL-2.0-or-later.

Self-contained module: no other dip_algo module imports it.

Entry point: :func:`run_multi_scale_retinex` (driver case ``IMAGE_ENHANCEMENT:6``).

Conversion: Numba kernels in the original's precision (recursive Gaussian coefficients in
``double``, everything else in ``float``, same operation order, no fastmath). Columns are
filtered for all columns of a row at a time instead of column by column (every column is
independent, so all values are identical), and ``log(pixel + 1)`` is tabulated.

Original behavior reproduced on purpose:

* The input of each scale is the row-filtered image of the previous scale (the original
  overwrites its channel buffer), so the scales are not independent.
* The backward pass of the recursive filter reads the forward pass without its 3-sample
  offset, so the result is shifted by three pixels.

Difference: images with more than 720 * 480 pixels overflow the original's fixed buffers and
raise ``ValueError``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numba import njit

from .._c import as_bgr

F32 = np.float32
_MAX_PIXELS = 720 * 480
_MAX_RETINEX_SCALES = 8


@dataclass
class MultiScaleRetinexConfig:
    """Parameters ``rvals`` of ``ImageEnhancementConfig.h``. Only the defaults are verified.

    Attributes:
        SCALE: Largest Gaussian scale (header comment: "Scale").
        NSCALES: Number of scales, 1..8 (header comment: "Scales"; from code: size of the
            scale array).
        SCALES_MODE: Distribution of the scales with three or more of them (from code:
            0 uniform, 1 low, 2 high).
        CVAR: Output range in standard deviations around the mean (header comment: "A
            variant").
    """

    SCALE: int = 240
    NSCALES: int = 3
    SCALES_MODE: Literal[0, 1, 2] = 0
    CVAR: float = 1.2


def _scales(s: int, n: int, mode: int) -> np.ndarray:
    """``Retinex_Scales_Distribution``."""
    if n == 1:
        return np.array([F32(s) / F32(2)], F32)
    if n == 2:
        return np.array([F32(s) / F32(2), F32(s)], F32)
    if mode == 0:
        step = F32(s) / F32(n)
        return np.array([F32(2.0) + F32(i) * step for i in range(n)], F32)
    step = (np.log(F32(s) - F32(2.0)) if mode == 1 else F32(math.log(s - 2.0))) / F32(n)
    p = [F32(math.pow(10, float(F32(i) * step / np.log(F32(10.0))))) for i in range(n)]
    return np.array([F32(2.0) + v if mode == 1 else F32(s) - v for v in p], F32)


def _coefs(sigma: np.float32) -> tuple[float, np.ndarray]:
    """``Compute_Coefs3``: ``B`` and ``b[0..3]`` (``float`` expressions stored as ``double``)."""
    f = F32
    if sigma >= f(2.5):
        q = f(0.98711) * sigma - f(0.96330)
    elif sigma >= f(0.5):
        q = f(3.97156) - f(4.14554) * f(math.sqrt(1 - 0.26891 * float(sigma)))
    else:
        q = f(0.1147705018520355224609375)
    q2 = q * q
    q3 = q * q2
    b = np.array([
        float(f(1.57825) + f(2.44413) * q + f(1.4281) * q2 + f(0.422205) * q3),
        float(f(2.44413) * q + f(2.85619) * q2 + f(1.26661) * q3),
        float(-(f(1.4281) * q2 + f(1.26661) * q3)),
        float(f(0.422205) * q3)])
    return 1.0 - (b[1] + b[2] + b[3]) / b[0], b


@njit(cache=True)
def _smooth_rows(src, out, B, b):
    h, w = src.shape
    w1 = np.empty(w + 3, np.float32)
    w2 = np.empty(w + 3, np.float32)
    b0, b1, b2, b3 = b[0], b[1], b[2], b[3]
    for y in range(h):
        w1[0] = w1[1] = w1[2] = src[y, 0]
        for i in range(w):
            w1[i + 3] = F32(B * src[y, i] + ((b1 * w1[i + 2] + b2 * w1[i + 1] + b3 * w1[i]) / b0))
        w2[w] = w2[w + 1] = w2[w + 2] = w1[w + 2]
        for n in range(w - 1, -1, -1):
            w2[n] = F32(B * w1[n] + ((b1 * w2[n + 1] + b2 * w2[n + 2] + b3 * w2[n + 3]) / b0))
            out[y, n] = w2[n]


@njit(cache=True)
def _smooth_cols(src, out, w1, w2, B, b):
    h, w = src.shape
    b0, b1, b2, b3 = b[0], b[1], b[2], b[3]
    for x in range(w):
        w1[0, x] = w1[1, x] = w1[2, x] = src[0, x]
    for i in range(h):
        for x in range(w):
            w1[i + 3, x] = F32(B * src[i, x] + ((b1 * w1[i + 2, x] + b2 * w1[i + 1, x] + b3 * w1[i, x]) / b0))
    for x in range(w):
        w2[h, x] = w2[h + 1, x] = w2[h + 2, x] = w1[h + 2, x]
    for n in range(h - 1, -1, -1):
        for x in range(w):
            w2[n, x] = F32(B * w1[n, x] + ((b1 * w2[n + 1, x] + b2 * w2[n + 2, x] + b3 * w2[n + 3, x]) / b0))
            out[n, x] = w2[n, x]


@njit(cache=True, error_model="numpy")
def _k_msrcr(src, coef_B, coef_b, cvar):
    h, w, _ = src.shape
    ns = coef_B.shape[0]
    weight = F32(F32(1.0) / F32(ns))
    dst = np.zeros((h, w, 3), np.float32)
    buf_in = np.empty((h, w), np.float32)
    buf_out = np.empty((h, w), np.float32)
    w1 = np.empty((h + 3, w), np.float32)
    w2 = np.empty((h + 3, w), np.float32)
    log1 = np.empty(256, np.float32)
    log_a = np.empty(256, np.float32)
    for v in range(256):
        log1[v] = np.log(F32(F32(v) + F32(1.0)))
        log_a[v] = np.log(F32(F32(128.0) * F32(F32(v) + F32(1.0))))
    for c in range(3):
        for y in range(h):
            for x in range(w):
                buf_in[y, x] = F32(src[y, x, c] + 1.0)
        for k in range(ns):
            _smooth_rows(buf_in, buf_out, coef_B[k], coef_b[k])
            buf_in, buf_out = buf_out, buf_in  # the next scale filters this result again
            _smooth_cols(buf_in, buf_out, w1, w2, coef_B[k], coef_b[k])
            for y in range(h):
                for x in range(w):
                    dst[y, x, c] = F32(dst[y, x, c] + F32(weight * F32(log1[src[y, x, c]] - np.log(buf_out[y, x]))))
    mean = F32(0.0)
    vsq = F32(0.0)
    for y in range(h):
        for x in range(w):
            s = F32(F32(F32(F32(src[y, x, 0]) + F32(src[y, x, 1])) + F32(src[y, x, 2])) + F32(3.0))
            logl = np.log(s)
            for c in range(3):
                p = F32(F32(log_a[src[y, x, c]] - logl) * dst[y, x, c])
                p = F32(p + F32(0.0))
                dst[y, x, c] = p
                mean = F32(mean + p)
                vsq = F32(vsq + F32(p * p))
    size = F32(h * w * 3)
    mean = F32(mean / size)
    vsq = F32(vsq / size)
    var = np.sqrt(F32(vsq - F32(mean * mean)))
    mini = F32(mean - F32(cvar * var))
    maxi = F32(mean + F32(cvar * var))
    rng = F32(maxi - mini)
    if rng == F32(0.0):
        rng = F32(1.0)
    out = np.empty((h, w, 3), np.uint8)
    for y in range(h):
        for x in range(w):
            for c in range(3):
                v = F32(F32(F32(255.0) * F32(dst[y, x, c] - mini)) / rng)
                # clip(); NaN converts to 0 (GCC, x86-64)
                out[y, x, c] = np.uint8(255) if v > F32(255.0) else np.uint8(v) if v > F32(0.0) else np.uint8(0)
    return out


def run_multi_scale_retinex(image: np.ndarray, config: MultiScaleRetinexConfig | None = None) -> np.ndarray:
    """Multi-scale retinex with color restoration (``RunMultiScaleRetinex``, case 6).

    Args:
        image: uint8 BGR image (H, W, 3), at most 720 * 480 pixels (fixed work buffers).
        config: Retinex parameters.

    Returns:
        uint8 BGR (H, W, 3).
    """
    cfg = config or MultiScaleRetinexConfig()
    src = as_bgr(image)
    if src.shape[0] * src.shape[1] > _MAX_PIXELS:
        raise ValueError(f"at most {_MAX_PIXELS} pixels are supported, got {src.shape[1]}x{src.shape[0]}")
    if not 1 <= cfg.NSCALES <= _MAX_RETINEX_SCALES or cfg.SCALES_MODE not in (0, 1, 2):
        raise ValueError("NSCALES must be 1..8 and SCALES_MODE 0, 1 or 2")
    pairs = [_coefs(s) for s in _scales(int(cfg.SCALE), int(cfg.NSCALES), int(cfg.SCALES_MODE))]
    return _k_msrcr(src, np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs]), F32(cfg.CVAR))
