"""Adaptive contrast enhancement (port of
``ImageEnhancement::RunContrastEnhancementUsingLocalizedContrastManipulation``).

Reference: Z. Yu and C. Bajaj, "A Fast and Adaptive Algorithm for Image Contrast Enhancement",
ICIP 2004.

Self-contained module: no other dip_algo module imports it.

Entry point: :func:`run_contrast_enhancement_using_localized_contrast_manipulation` (driver case
``IMAGE_ENHANCEMENT:2``).

Conversion: Numba loops, C ``float`` arithmetic in the original order (no fastmath, IEEE
division).

Original behavior reproduced on purpose: the local average map is never initialized from the
image (the original assigns another map twice), so the local average is always 0; pixels whose
local minimum and maximum coincide divide by zero and become 0.

Difference: images with more than 720 * 480 pixels overflow the original's fixed buffers and
raise ``ValueError``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from .._c import as_gray

F32 = np.float32
_MAX_PIXELS = 720 * 480


@dataclass
class LocalizedContrastConfig:
    """Parameters of ``ImageEnhancementConfig.h``. Only the defaults are verified.

    Attributes:
        CONDUCTIVITY_FACTOR: Fraction of the result range clipped at each end (header comment:
            conductivity, range [0, 1]; from code).
        RESISTANCE_FACTOR: Weight of the propagated neighbor in the local minimum/maximum maps
            (header comment: resistance of the anisotropic propagation; from code).
    """

    CONDUCTIVITY_FACTOR: float = 0.1
    RESISTANCE_FACTOR: float = 0.95


@njit(cache=True)
def _propagate(lo, hi, r, ys, left_first):
    """One propagation sweep over the rows ``ys``; ``left_first`` runs left-to-right first."""
    w = lo.shape[1]
    for k in range(ys.shape[0]):
        y = ys[k]
        if k > 0:
            p = ys[k - 1]
            for x in range(w):
                if lo[p, x] < lo[y, x]:
                    lo[y, x] = F32(lo[y, x] + F32(r * F32(lo[p, x] - lo[y, x])))
                if hi[p, x] > hi[y, x]:
                    hi[y, x] = F32(hi[y, x] + F32(r * F32(hi[p, x] - hi[y, x])))
        for turn in range(2):
            d = 1 if (turn == 0) == left_first else -1
            x = 1 if d == 1 else w - 2
            while 0 <= x < w:
                if lo[y, x - d] < lo[y, x]:
                    lo[y, x] = F32(lo[y, x] + F32(r * F32(lo[y, x - d] - lo[y, x])))
                if hi[y, x - d] > hi[y, x]:
                    hi[y, x] = F32(hi[y, x] + F32(r * F32(hi[y, x - d] - hi[y, x])))
                x += d


@njit(cache=True, error_model="numpy")
def _k_contrast(src, cond, r):
    h, w = src.shape
    lo1 = src.astype(np.float32)
    hi1 = lo1.copy()
    lo2 = lo1.copy()
    hi2 = lo1.copy()
    _propagate(lo1, hi1, r, np.arange(h), True)
    _propagate(lo2, hi2, r, np.arange(h - 1, -1, -1), False)
    res = np.empty((h, w), np.float32)
    tmin, tmax = F32(9999.0), F32(-9999.0)
    for y in range(h):
        for x in range(w):
            lo = lo1[y, x] if lo1[y, x] < lo2[y, x] else lo2[y, x]
            hi = hi1[y, x] if hi1[y, x] > hi2[y, x] else hi2[y, x]
            v = F32(src[y, x])
            avg = F32(0.0)  # original quirk: the average map stays 0
            win = F32(hi - lo)
            win = np.sqrt(F32(win * F32(F32(510.0) - win)))
            if lo != hi:
                v = F32(F32(win * F32(v - lo)) / F32(hi - lo))
                avg = F32(F32(win * F32(avg - lo)) / F32(hi - lo))
            alpha = F32(F32(avg - v) / F32(F32(181.019) * win))
            if alpha != F32(0.0):
                a = F32(F32(0.707) * alpha)
                b = F32(F32(F32(F32(1.414) * alpha) * F32(v - win)) - F32(1.0))
                c = F32(F32(F32(a * v) * F32(v - F32(F32(2.0) * win))) + v)
                disc = np.sqrt(F32(F32(b * b) - F32(F32(F32(4.0) * a) * c)))
                t = F32(lo + F32(F32(-b - disc) / F32(F32(2.0) * a)))
            else:
                t = F32(lo + v)
            res[y, x] = t
            if t > tmax:
                tmax = t
            if t < tmin:
                tmin = t
    span = F32(tmax - tmin)
    tmin = F32(tmin + F32(cond * span))
    tmax = F32(tmax - F32(cond * span))
    norm = F32(F32(255.0) / F32(tmax - tmin))
    out = np.empty((h, w), np.uint8)
    for y in range(h):
        for x in range(w):
            t = res[y, x]
            if t < tmin:
                t = tmin
            if t > tmax:
                t = tmax
            f = F32(F32(t - tmin) * norm)
            # (unsigned char)f: NaN and out-of-range values convert to 0 (GCC, x86-64)
            out[y, x] = np.uint8(int(f) & 0xFF) if abs(f) < F32(2147483648.0) else np.uint8(0)
    return out


def run_contrast_enhancement_using_localized_contrast_manipulation(
        image: np.ndarray, config: LocalizedContrastConfig | None = None) -> np.ndarray:
    """Local contrast enhancement with propagated minimum/maximum maps (case 2).

    Args:
        image: uint8 gray image (H, W), at most 720 * 480 pixels (fixed work buffers).
        config: Propagation and clipping parameters.

    Returns:
        uint8 (H, W).
    """
    cfg = config or LocalizedContrastConfig()
    src = as_gray(image)
    if not 0 < src.size <= _MAX_PIXELS:
        raise ValueError(f"1 to {_MAX_PIXELS} pixels are supported, got {src.shape[1]}x{src.shape[0]}")
    return _k_contrast(src, F32(cfg.CONDUCTIVITY_FACTOR), F32(cfg.RESISTANCE_FACTOR))
