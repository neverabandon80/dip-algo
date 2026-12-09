"""Color constancy: Gray World, Shades of Gray, Max RGB (port of ``ColorConstancy``).

License note: derived from ``color_constancy.cpp`` (Prashant Iyengar, pi19404/m19404),
GPL-3.0-or-later.

Reference: K. Barnard et al., "Is Machine Colour Constancy Good Enough?", ECCV 1998.
Each method estimates one gain per channel and multiplies every pixel by it:

* :func:`run_gray_world` - Minkowski norm p=1 (channel means), normalization m=2.
* :func:`run_shades_of_gray` - Minkowski norm p=6, normalization m=2.
* :func:`run_max_rgb` - channel maxima, normalization m=0.

The original only displays its result (``cvShowImage``) and assigns it to a local
pointer, so the caller's ``resultImage`` buffer is never written.
This port RETURNS the computed image instead; it equals what the original displays.

Precision follows the original: the Minkowski sums are accumulated sequentially in
``float`` (float32) in row-major order, ``pow`` is the float overload (``powf``; Numba's
float32 ``**`` calls the same libm function), the gains are float32, and the result is
``(unsigned char)min(v * gain, 255)`` (truncation, no rounding). Numba loops are used for
the accumulation and the per-pixel scaling. ``ColorConstancyConfig.h`` defines no
parameters, so there is no Config dataclass; ``p`` and ``m`` are fixed per method as in
the original.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from .._c import as_bgr

F32 = np.float32


# --------------------------------------------------------------------------- kernels
@njit(cache=True)
def _k_pow_sums(img, p):
    h, w = img.shape[0], img.shape[1]
    s0 = F32(0.0)
    s1 = F32(0.0)
    s2 = F32(0.0)
    for i in range(h):
        for j in range(w):
            # float lc = pow((float)v, (float)p); *ml = *ml + lc;  (all float32)
            s0 = F32(s0 + F32(img[i, j, 0]) ** p)
            s1 = F32(s1 + F32(img[i, j, 1]) ** p)
            s2 = F32(s2 + F32(img[i, j, 2]) ** p)
    return s0, s1, s2


@njit(cache=True)
def _k_pow_mean(s, n, inv_p):
    # pow((float)sum / (cols*rows), (float)1/p): float division, then powf.
    return F32(F32(s / F32(n)) ** inv_p)


@njit(cache=True)
def _k_apply(img, g0, g1, g2):
    h, w = img.shape[0], img.shape[1]
    out = np.empty((h, w, 3), np.uint8)
    for i in range(h):
        for j in range(w):
            for k in range(3):
                g = g0 if k == 0 else (g1 if k == 1 else g2)
                v = F32(F32(img[i, j, k]) * g)
                if v > 255:
                    v = F32(255.0)
                # float -> uchar: truncation (NaN from a 0/0 gain -> 0 on x86-64).
                out[i, j, k] = np.uint8(np.int64(v) & 0xFF)
    return out


@njit(cache=True)
def _k_channel_max(img):
    h, w = img.shape[0], img.shape[1]
    m0 = m1 = m2 = np.uint8(0)
    for i in range(h):
        for j in range(w):
            m0 = max(m0, img[i, j, 0])
            m1 = max(m1, img[i, j, 1])
            m2 = max(m2, img[i, j, 2])
    return m0, m1, m2


def _f32(x) -> np.float32:
    return np.float32(x)


# --------------------------------------------------------------------------- gain estimation
def process_for_gw(image: np.ndarray, p: int, m: int) -> tuple[np.float32, np.float32, np.float32]:
    """Channel gains of the Gray World / Shades of Gray family (``ProcessForGW``).

    Computes the Minkowski p-norm mean ``(sum(v**p) / N) ** (1/p)`` of each channel in
    float32 and turns the three means into gains with normalization ``m``:
    0 = mean of the three / channel, 1 = max of the three / channel,
    2 = (normalize the vector to unit length, then) max / channel.

    Args:
        image: uint8 BGR image of shape (H, W, 3).
        p: Minkowski norm order (> 0).
        m: Normalization mode (0, 1 or 2; other values leave the raw means).

    Returns:
        (ml, ma, mb): float32 gains for channels 0, 1, 2 (B, G, R).
    """
    img = as_bgr(image)
    n = img.shape[0] * img.shape[1]
    s0, s1, s2 = _k_pow_sums(img, _f32(p))
    inv_p = _f32(_f32(1) / _f32(p))
    ml, ma, mb = (_k_pow_mean(s, n, inv_p) for s in (s0, s1, s2))
    with np.errstate(divide="ignore", invalid="ignore"):
        if m == 0:
            r = _f32(_f32(ma + mb + ml) / _f32(3))
            ma, mb, ml = r / ma, r / mb, r / ml
        if m == 1:
            r = max(ma, mb)
            r = max(r, ml)
            ma, mb, ml = r / ma, r / mb, r / ml
        if m == 2:
            # sqrt(float) -> sqrtf; sqrt in double rounded to float is identical.
            r = _f32(math.sqrt(_f32(_f32(ma * ma) + _f32(mb * mb)) + _f32(ml * ml)))
            ma, mb, ml = ma / r, mb / r, ml / r
            r = max(ma, mb)  # std::max<float>(a, b) = a < b ? b : a
            r = max(r, ml)
            ma, mb, ml = r / ma, r / mb, r / ml
    return _f32(ml), _f32(ma), _f32(mb)


def process_max_rgb(image: np.ndarray, p: int, m: int) -> tuple[np.float32, np.float32, np.float32]:
    """Channel gains of Max RGB (``ProcessMaxRGB``).

    Takes the maximum of each channel and returns ``max_of_three / channel_max``
    (computed in double, stored as float32). With ``m == 1`` the maxima are first
    normalized to a unit vector. ``p`` is unused, as in the original.

    Args:
        image: uint8 BGR image of shape (H, W, 3).
        p: Unused (kept for the original signature).
        m: 1 = normalize before taking ratios, anything else = plain ratios.

    Returns:
        (ml, ma, mb): float32 gains for channels 0, 1, 2 (B, G, R).
    """
    img = as_bgr(image)
    mx = _k_channel_max(img)  # NumPy's axis max is ~5x slower than this loop
    ml, ma, mb = float(mx[0]), float(mx[1]), float(mx[2])  # exact in float and double

    def div(x, y):
        # double division stored to float (IEEE semantics for a zero divisor).
        with np.errstate(divide="ignore", invalid="ignore"):
            return float(np.float32(np.float64(x) / np.float64(y)))

    if m == 1:
        r = math.sqrt(ma * ma + mb * mb + ml * ml)
        ma, mb, ml = div(ma, r), div(mb, r), div(ml, r)
        r = max(ma, mb)
        r = max(r, ml)
        ma, mb, ml = div(r, ma), div(r, mb), div(r, ml)
    else:
        r = max(ml, ma)
        r = max(r, mb)
        ma, mb, ml = div(r, ma), div(r, mb), div(r, ml)
    return _f32(ml), _f32(ma), _f32(mb)


# --------------------------------------------------------------------------- entry points
def run_gray_world(image: np.ndarray) -> np.ndarray:
    """Gray World color constancy (``RunGrayWorld``, p=1, m=2).

    Args:
        image: uint8 BGR image of shape (H, W, 3).

    Returns:
        uint8 BGR corrected image (the image the original displays as
        "Color Constancy Video(Using Gray World)").
    """
    img = as_bgr(image)
    ml, ma, mb = process_for_gw(img, 1, 2)
    return _k_apply(img, ml, ma, mb)


def run_shades_of_gray(image: np.ndarray, p: int = 6) -> np.ndarray:
    """Shades of Gray color constancy (``RunShadesOfGray``, p=6, m=2).

    Args:
        image: uint8 BGR image of shape (H, W, 3).
        p: Minkowski norm order, above 0 (constant in the function, from code).

    Returns:
        uint8 BGR corrected image (the image the original displays as
        "Color Constancy Video(Using Shades Of Gray)").
    """
    img = as_bgr(image)
    ml, ma, mb = process_for_gw(img, p, 2)
    return _k_apply(img, ml, ma, mb)


def run_max_rgb(image: np.ndarray) -> np.ndarray:
    """Max RGB (white patch) color constancy (``RunMaxRGB``, p=6 unused, m=0).

    Args:
        image: uint8 BGR image of shape (H, W, 3).

    Returns:
        uint8 BGR corrected image (the image the original displays as
        "Color Constancy Video(Using Max RGB)").
    """
    img = as_bgr(image)
    ml, ma, mb = process_max_rgb(img, 6, 0)
    return _k_apply(img, ml, ma, mb)
