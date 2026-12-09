"""Enhancement algorithms of ``ImageEnhancement`` that derive from IPOL articles (http://www.ipol.im).

License notes (one line per origin):

* :func:`run_contrast_enhancement_using_pae`: IPOL "Color and Contrast Enhancement by Controlled
  Piecewise Affine Histogram Equalization" (Catalina Sbert, Jose-Luis Lisani), GPL-3.0-or-later.
* :func:`run_gray_correction_using_gray_balance`, :func:`run_color_correction_using_color_balance`:
  IPOL "Simplest Color Balance" (Nicolas Limare, Jose-Luis Lisani, Catalina Sbert), GPL-3.0-or-later.
* :func:`run_non_uniformity_correction_using_midway_equalization`: IPOL "Non-Uniformity Correction
  of Infrared Images by Midway Equalization" (Yohann Tendero), GPL-3.0-or-later.
* :func:`run_gray_scale_retinex_pde`: IPOL "Retinex Poisson Equation: a Model for Color Perception"
  (Nicolas Limare, Jose-Luis Lisani), GPL-3.0-or-later.
* :func:`run_gray_contrast_enhancement_using_spe`, :func:`run_color_contrast_enhancement_using_spe`:
  IPOL "Screened Poisson Equation for Image Contrast Enhancement" (Catalina Sbert, Ana Belén Petro),
  GPL-3.0-or-later.
* :func:`improve_quality_using_mean_curvature_motion`,
  :func:`improve_quality_using_affine_morphological_scale_space`: IPOL "Finite Difference Schemes
  for MCM and AMSS" (Adina Ciomaga, Marco Mondelli), GPL-3.0-or-later.
* :func:`improve_quality_using_stack_filtering`: IPOL art/2013/53, stack MCM (Marco Mondelli),
  LGPL-3.0-or-later.
* :func:`run_selective_contrast_adjustment_using_poisson_equation`: IPOL "Selective Contrast
  Adjustment by Poisson Equation" (Catalina Sbert, Ana Belén Petro), GPL-3.0-or-later.

Self-contained module: no other dip_algo module imports it.

API difference from the original: the driver of case 25 first reduces the gray image to
``(W // 2, H // 2)``. That step is not part of this package;
:func:`run_non_uniformity_correction_using_midway_equalization` takes the already reduced image.

Conversion: Numba kernels in the original's floating-point types and operation order (no
fastmath, IEEE division). FFTW's real-to-real transforms (REDFT10/01, RODFT10/01) are computed
with ``numpy.fft.rfft``/``irfft`` in double precision; their rounding differs from FFTW's in the
last bits. The uint8 outputs round this away except where a value ties at x.5, at the saturated
maximum of the color screened Poisson result (255 or 127, see below), and on constant images,
where cases 27, 28 and 34 stretch pure rounding noise to 0..255. Code-shape
changes that keep every value identical: the sorts that only serve to read order statistics
are replaced by a histogram or ``numpy.partition``; PAE and the color balances are evaluated
once per gray level; the curvature iterations swap
buffers instead of copying; the thresholded Laplacian uses selections instead of branches.

Original behavior reproduced on purpose:

* Midway equalization: the original searches the best sigma on a scratch copy and never
  applies the result, so its output is only the min/max stretch at the end. That search cannot
  influence the output and is omitted. Pixel 0 of the output is never written (see
  ``first_pixel``).
* Retinex PDE: only the first row of DCT coefficients is divided by the Poisson eigenvalues;
  all other rows pass through unscaled.
* Color screened Poisson stores ``SAT_UCHAR(value + 0.5f)`` into a (signed) ``char``: saturated
  pixels (255) become 127, the result of GCC's constant folding of ``(char)255.0f`` (platform
  dependent; 255 was intended).

Differences from the original:

* Never-written ``malloc``'ed output values are defined as 0: PAE on a constant image and the
  start value of the stack filter's maximum.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numba import njit

from .._c import as_bgr, as_gray

F32 = np.float32


@dataclass
class ImageEnhancementIpolConfig:
    """Parameters of ``ImageEnhancementConfig.h`` used by this module. Only the defaults are
    verified against the original.

    Attributes:
        PARTITION_NUM: Number of subintervals of PAE (header comment; -1 runs a global
            histogram equalization instead).
        MAX_SLOPE: Maximum slope of the PAE segments (header comment: >= 1).
        MIN_SLOPE: Minimum slope of the PAE segments (header comment: between 0 and 1).
        GRAY_SATURATION_MIN: Percentage of pixels saturated to the minimum, gray balance
            (header comment; from code: [0, 100)).
        GRAY_SATURATION_MAX: Percentage of pixels saturated to the maximum, gray balance
            (header comment; from code: [0, 100)).
        COLOR_SATURATION_MIN: As above for each channel of the color balance (header comment).
        COLOR_SATURATION_MAX: As above for each channel of the color balance (header comment).
        RETINEX_THRESHOLD: Gradient threshold of the retinex PDE (header comment: 0 to 255).
        TRADE_OFF_PARAM: Screened Poisson trade-off, gray (header comment: [0, 2]).
        SATURATION_PER: Saturation percentage of its color balance, gray (header comment:
            [0, 100]; from code: below 50).
        TRADE_OFF_PARAM_COLOR: Screened Poisson trade-off, color (header comment: [0, 2]).
        SATURATION_PER_COLOR: Saturation percentage, color (header comment: [0, 100]; from
            code: below 50).
        NORMALIZED_SCALE_FOR_MCM: Normalized scale of MCM (header comment: positive).
        DELTA_T_FOR_MCM: Time step of MCM (header comment: value recommended by the authors).
        GRADIENT_T_FOR_MCM: Gradient threshold of MCM (header comment: same).
        NORMALIZED_SCALE_FOR_AMSS: Normalized scale of AMSS (header comment: positive).
        DELTA_T_FOR_AMSS: Time step of AMSS (header comment: value recommended by the authors).
        GRADIENT_T_FOR_AMSS: Gradient threshold of the first AMSS iteration (header comment:
            same; from code: 1 afterwards).
        NORMALIZED_SCALE_FOR_STACK_FILTER: Normalized scale of the stack filter (header comment).
        DELTA_T_FOR_STACK_FILTER: Time step of the stack filter (header comment).
        GRADIENT_T_FOR_STACK_FILTER: Gradient threshold of the stack filter (header comment).
        DARK_REGION_THRESHOLD: Gray level up to which a pixel counts as dark (from code).
        GRADIENT_AMPLIFICATION_FACTOR: Gradient gain in dark regions (from code).
        GRADIENT_POWER_FUNCTION: Exponent of the global gradient modification (from code).
        SATURATION_PERCENTAGE: Saturation percentage of the selective adjustment's color
            balance (from code: below 50).
    """

    PARTITION_NUM: int = 5
    MAX_SLOPE: float = 2.0
    MIN_SLOPE: float = 0.0
    GRAY_SATURATION_MIN: float = 0.4
    GRAY_SATURATION_MAX: float = 0.4
    COLOR_SATURATION_MIN: float = 0.5
    COLOR_SATURATION_MAX: float = 0.5
    RETINEX_THRESHOLD: float = 10.0
    TRADE_OFF_PARAM: float = 0.0005
    SATURATION_PER: float = 0.2
    TRADE_OFF_PARAM_COLOR: float = 0.0005
    SATURATION_PER_COLOR: float = 0.2
    NORMALIZED_SCALE_FOR_MCM: float = 2.0
    DELTA_T_FOR_MCM: float = 0.1
    GRADIENT_T_FOR_MCM: float = 4.0
    NORMALIZED_SCALE_FOR_AMSS: float = 2.0
    DELTA_T_FOR_AMSS: float = 0.1
    GRADIENT_T_FOR_AMSS: float = 4.0
    NORMALIZED_SCALE_FOR_STACK_FILTER: float = 2.0
    DELTA_T_FOR_STACK_FILTER: float = 0.5
    GRADIENT_T_FOR_STACK_FILTER: float = 4.0
    DARK_REGION_THRESHOLD: float = 50.0
    GRADIENT_AMPLIFICATION_FACTOR: float = 3.0
    GRADIENT_POWER_FUNCTION: float = 0.8
    SATURATION_PERCENTAGE: float = 0.2


def _gray(image) -> np.ndarray:
    src = as_gray(image)
    if src.size == 0:
        raise ValueError("image must not be empty")
    return src


def _bgr(image) -> np.ndarray:
    src = as_bgr(image)
    if src.size == 0:
        raise ValueError("image must not be empty")
    return src


@njit(cache=True)
def _f2i32(x):
    """C ``(int)x`` as ``cvttss2si``/``cvttsd2si`` (NaN, out of range -> INT_MIN)."""
    if x > -2147483649.0 and x < 2147483648.0:
        return np.int64(int(x))
    return np.int64(-2147483648)


@njit(cache=True)
def _sat_i(v):
    return np.uint8(0) if v < 0 else np.uint8(255) if v > 255 else np.uint8(v)


@njit(cache=True)
def _f2u32(x):
    if x >= -9223372036854775808.0 and x < 9223372036854775808.0:
        return np.int64(int(x)) & 0xFFFFFFFF
    return np.int64(0)


@njit(cache=True)
def _sat_half(x):
    """``SAT_UCHAR(x + 0.5f)``: the macro's ``(unsigned)`` cast binds to ``x`` only."""
    v = x + F32(0.5)
    if F32(F32(_f2u32(x)) + F32(0.5)) <= F32(255.0):
        return np.uint8(_f2i32(v) & 0xFF)
    return np.uint8(255) if v > 0 else np.uint8(0)


@njit(cache=True)
def _to_uchar(src):
    """``ConvertDoubleToUcharImage``: ``SAT_UCHAR((int)(v + 0.5))``."""
    h, w = src.shape
    out = np.empty((h, w), np.uint8)
    for y in range(h):
        for x in range(w):
            out[y, x] = _sat_i(_f2i32(src[y, x] + 0.5))
    return out


@njit(cache=True)
def _hist(src):
    hist = np.zeros(256, np.int64)
    h, w = src.shape
    for y in range(h):
        for x in range(w):
            hist[src[y, x]] += 1
    return hist


@njit(cache=True)
def _apply_lut(src, lut):
    h, w = src.shape
    out = np.empty((h, w), np.uint8)
    for y in range(h):
        for x in range(w):
            out[y, x] = lut[src[y, x]]
    return out


# ------------------------------------------------------------------ FFTW r2r transforms
@lru_cache(maxsize=16)
def _twiddle(n: int):
    """cos/sin of ``pi k / 2n``, k = 0..n//2."""
    t = [math.pi * k / (2 * n) for k in range(n // 2 + 1)]
    return np.array([math.cos(v) for v in t]), np.array([math.sin(v) for v in t])


@njit(cache=True)
def _k_permute(x, out, negate_odd):
    """Even samples ascending, odd samples descending (optionally with sign (-1)^j)."""
    h, n = x.shape
    half = (n + 1) // 2
    sign = -1.0 if negate_odd else 1.0
    for y in range(h):
        for j in range(half):
            out[y, j] = x[y, 2 * j]
        for j in range(n // 2):
            out[y, n - 1 - j] = sign * x[y, 2 * j + 1]


@njit(cache=True)
def _k_unpermute(v, out, negate_odd):
    h, n = v.shape
    half = (n + 1) // 2
    sign = -1.0 if negate_odd else 1.0
    for y in range(h):
        for j in range(half):
            out[y, 2 * j] = v[y, j]
        for j in range(n // 2):
            out[y, 2 * j + 1] = sign * v[y, n - 1 - j]


@njit(cache=True)
def _k_twist_fwd(V, c, s, out, sine):
    h, n = out.shape
    for y in range(h):
        for k in range(n // 2 + 1):
            re, im = V[y, k].real, V[y, k].imag
            a = 2.0 * (re * c[k] + im * s[k])
            b = 2.0 * (re * s[k] - im * c[k])
            if sine:
                out[y, n - 1 - k] = a
                if k > 0:
                    out[y, k - 1] = b if 2 * k != n else out[y, k - 1]
            else:
                out[y, k] = a
                if k > 0 and 2 * k != n:
                    out[y, n - k] = b


@njit(cache=True)
def _k_twist_inv(x, c, s, V, sine):
    h, n = x.shape
    for y in range(h):
        for k in range(n // 2 + 1):
            if sine:
                a = x[y, n - 1 - k]
                b = x[y, k - 1] if k > 0 else 0.0
            else:
                a = x[y, k]
                b = x[y, n - k] if k > 0 else 0.0
            V[y, k] = complex(a * c[k] + b * s[k], a * s[k] - b * c[k])


def _r2r10(x: np.ndarray, sine: bool) -> np.ndarray:
    """FFTW REDFT10 (DCT-II) or RODFT10 (DST-II) along the rows, unnormalized."""
    n = x.shape[1]
    v = np.empty_like(x)
    _k_permute(x, v, sine)
    V = np.fft.rfft(v, axis=1)
    _k_twist_fwd(V, *_twiddle(n), v, sine)
    return v


def _r2r01(x: np.ndarray, sine: bool) -> np.ndarray:
    """FFTW REDFT01 (DCT-III) or RODFT01 (DST-III) along the rows, unnormalized."""
    n = x.shape[1]
    V = np.empty((x.shape[0], n // 2 + 1), np.complex128)
    _k_twist_inv(x, *_twiddle(n), V, sine)
    out = np.empty_like(x)
    _k_unpermute(np.fft.irfft(V, n, axis=1, norm="forward"), out, sine)
    return out


def _r2r_2d(x: np.ndarray, transform, sine_y: bool = False, sine_x: bool = False) -> np.ndarray:
    """``fftw_plan_r2r_2d(ny, nx, ..., kind_y, kind_x)`` of a float64 (ny, nx) array."""
    t = np.ascontiguousarray(transform(x, sine_x).T)
    return np.ascontiguousarray(transform(t, sine_y).T)


# ------------------------------------------------------------------ case 22 PAE
def _pae_lut(hist: np.ndarray, dim: int, n_part: int, smax, smin) -> np.ndarray:
    """``PiecewiseTransform`` / ``GlobalEqualization`` evaluated for every gray level."""
    cum = np.cumsum(hist)
    if n_part == -1:
        return (cum.astype(np.float64) * (255.0 / float(dim))).astype(F32)
    levels = np.arange(256, dtype=F32)
    out = np.zeros(256, F32)
    present = np.flatnonzero(hist)
    vmin, vmax = F32(present[0]), F32(present[-1])

    def affine(x0, x1, y0, y1):
        slope = (y1 - y0) / (x1 - x0)
        sel = (x0 <= levels) & (levels <= x1)
        out[sel] = np.clip(y0 + slope * (levels[sel] - x0), F32(0), F32(255))

    def limit(x0, x1, y0, y1):
        slope = (y1 - y0) / (x1 - x0)
        if slope > smax:
            y1 = smax * (x1 - x0) + y0
        if slope < smin:
            y1 = smin * (x1 - x0) + y0
        return y1

    x0, y0 = vmin, F32(0.0)
    for k in range(1, n_part + 1):
        fu = F32(dim * k) / F32(n_part + 1)
        y1 = F32((255.0 * k) / float(n_part + 1))
        x1 = F32(np.searchsorted(cum, math.ceil(fu) - 1, side="right"))
        if x1 > x0:
            y1 = limit(x0, x1, y0, y1)
            affine(x0, x1, y0, y1)
            x0, y0 = x1, y1
    if x0 < vmax:
        affine(x0, vmax, y0, limit(x0, vmax, y0, F32(255.0)))
    return out


def run_contrast_enhancement_using_pae(image: np.ndarray, config: ImageEnhancementIpolConfig | None = None) -> np.ndarray:
    """Piecewise affine histogram equalization (``RunContrastEnhancementUsingPAE``, case 22).

    Args:
        image: uint8 gray image (H, W).
        config: Uses ``PARTITION_NUM``, ``MAX_SLOPE`` and ``MIN_SLOPE``.

    Returns:
        uint8 (H, W); all zero for a constant image (the original's output is undefined).
    """
    cfg = config or ImageEnhancementIpolConfig()
    src = _gray(image)
    lut = _pae_lut(_hist(src), src.size, int(cfg.PARTITION_NUM), F32(cfg.MAX_SLOPE), F32(cfg.MIN_SLOPE))
    return _apply_lut(src, (lut + F32(0.5)).astype(np.int32).clip(0, 255).astype(np.uint8))


# ------------------------------------------------------------------ case 23, 24 simplest color balance
@njit(cache=True)
def _balance_lut(hist, size, nb_min, nb_max):
    """``ExecuteColorBalance`` for every gray level."""
    if nb_min + nb_max >= size:
        nb_min = (size - 1) // 2
        nb_max = (size - 1) // 2
    cum = np.cumsum(hist)
    if nb_min != 0 or nb_max != 0:
        lo = 0
        while lo < 256 and cum[lo] <= nb_min:
            lo += 1
        lo &= 255
        hi = 255
        while hi >= 0 and cum[hi] > size - nb_max:
            hi -= 1
        if hi < 255:  # covers the unsigned wrap below 0 only through hi == -1 -> 0
            hi += 1
    else:
        lo, hi = 0, 255
        while hist[lo] == 0:
            lo += 1
        while hist[hi] == 0:
            hi -= 1
    lut = np.empty(256, np.uint8)
    if hi <= lo:
        lut[:] = 127
        return lut
    for i in range(256):
        if i < lo:
            lut[i] = 0
        elif i < hi:
            lut[i] = np.uint8(int((i - lo) * 255 / np.float64(hi - lo) + 0.5))
        else:
            lut[i] = 255
    return lut


def _saturated_count(size: int, percent: float) -> int:
    if not 0.0 <= percent < 100.0:
        raise ValueError(f"saturation percentages must be in [0, 100), got {percent}")
    return int(size * (float(F32(percent)) / 100.0))


def run_gray_correction_using_gray_balance(image: np.ndarray, config: ImageEnhancementIpolConfig | None = None) -> np.ndarray:
    """Simplest color balance of a gray image (``RunGrayCorrectionUsingGrayBalance``, case 23).

    Args:
        image: uint8 gray image (H, W).
        config: Uses ``GRAY_SATURATION_MIN`` and ``GRAY_SATURATION_MAX``.

    Returns:
        uint8 (H, W).
    """
    cfg = config or ImageEnhancementIpolConfig()
    src = _gray(image)
    lo = _saturated_count(src.size, cfg.GRAY_SATURATION_MIN)
    hi = _saturated_count(src.size, cfg.GRAY_SATURATION_MAX)
    return _apply_lut(src, _balance_lut(_hist(src), src.size, lo, hi))


@njit(cache=True)
def _k_color_balance(src, nb_min, nb_max):
    h, w, _ = src.shape
    hist = np.zeros((3, 256), np.int64)
    for y in range(h):
        for x in range(w):
            hist[0, src[y, x, 0]] += 1
            hist[1, src[y, x, 1]] += 1
            hist[2, src[y, x, 2]] += 1
    lut = np.empty((3, 256), np.uint8)
    for c in range(3):
        lut[c] = _balance_lut(hist[c], h * w, nb_min, nb_max)
    out = np.empty((h, w, 3), np.uint8)
    for y in range(h):
        for x in range(w):
            for c in range(3):
                out[y, x, c] = lut[c, src[y, x, c]]
    return out


def run_color_correction_using_color_balance(image: np.ndarray, config: ImageEnhancementIpolConfig | None = None) -> np.ndarray:
    """Simplest color balance of each channel (``RunColorCorrectionUsingColorBalance``, case 24).

    Args:
        image: uint8 BGR image (H, W, 3).
        config: Uses ``COLOR_SATURATION_MIN`` and ``COLOR_SATURATION_MAX``.

    Returns:
        uint8 BGR (H, W, 3).
    """
    cfg = config or ImageEnhancementIpolConfig()
    src = _bgr(image)
    size = src.shape[0] * src.shape[1]
    return _k_color_balance(src, _saturated_count(size, cfg.COLOR_SATURATION_MIN),
                            _saturated_count(size, cfg.COLOR_SATURATION_MAX))


# ------------------------------------------------------------------ case 25 midway equalization
@njit(cache=True, error_model="numpy")
def _midway_lut(lo, hi):
    lut = np.empty(256, np.uint8)
    span = F32(F32(hi) - F32(lo))
    for v in range(256):  # only lo..hi occur in the image
        r = F32(F32(F32(255.0) * F32(F32(v) - F32(lo))) / span)
        r = F32(r - F32(0.5)) if r < F32(0.0) else F32(r + F32(0.5))
        lut[v] = _sat_i(_f2i32(r))
    return lut


def run_non_uniformity_correction_using_midway_equalization(image: np.ndarray, first_pixel: int = 0) -> np.ndarray:
    """Final stretch of ``RunNonUniformityCorrectionUsingMidwayEqualization`` (case 25).

    The original's midway equalization has no effect on its output (see the module notes).

    API difference from the original: the original's driver reduces the image to half size first.

    Args:
        image: uint8 gray image (H, W), already reduced.
        first_pixel: Value of output pixel (0, 0), which the original never writes (it keeps
            the caller's buffer).

    Returns:
        uint8 (H, W) stretched to 0..255.
    """
    src = _gray(image)
    out = _apply_lut(src, _midway_lut(int(src.min()), int(src.max())))
    out[0, 0] = first_pixel
    return out


# ------------------------------------------------------------------ case 26 retinex PDE
@njit(cache=True)
def _laplacian_threshold(src, t):
    h, w = src.shape
    out = np.empty((h, w), np.float64)  # sums of at most four integers: exact
    zero = F32(0.0)
    for y in range(h):
        # A neighbor outside the image is replaced by the pixel itself (difference 0).
        p, q, n, o = src[y - 1 if y > 0 else y], src[y], src[y + 1 if y < h - 1 else y], out[y]
        for x in range(w):
            v = F32(q[x])
            d = F32(v - F32(q[x - 1 if x > 0 else x]))
            acc = d if abs(d) > t else zero
            d = F32(v - F32(q[x + 1 if x < w - 1 else x]))
            acc += d if abs(d) > t else zero
            d = F32(v - F32(p[x]))
            acc += d if abs(d) > t else zero
            d = F32(v - F32(n[x]))
            acc += d if abs(d) > t else zero
            o[x] = acc
    return out


@njit(cache=True)
def _retinex_spectrum(f):
    """Round the spectrum to ``float`` and apply ``RetinexPoissonDCT`` in place."""
    h, w = f.shape
    for y in range(h):
        for x in range(w):
            f[y, x] = F32(f[y, x])
    # Original quirk: only row 0 is divided by the eigenvalues 2 - cos(i pi / nx) - cos(0).
    m2 = 1.0 / np.float64(w * h) / 2.0
    f[0, 0] = 0.0
    for i in range(1, w):
        f[0, i] = F32(f[0, i] * (m2 / (2.0 - math.cos(math.pi * i / w) - 1.0)))


@njit(cache=True, error_model="numpy")
def _normalize_mean_dt(data, src):
    h, w = src.shape
    n = np.float64(h * w)
    mr = dr = md = dd = 0.0
    for y in range(h):
        for x in range(w):
            r = F32(src[y, x])
            mr += r
            dr += F32(r * r)
            d = F32(data[y, x])
            md += d
            dd += F32(d * d)
    mr /= n
    dr = np.sqrt(dr / n - mr * mr)
    md /= n
    dd = np.sqrt(dd / n - md * md)
    a = dr / dd
    b = mr - a * md
    out = np.empty((h, w), np.uint8)
    for y in range(h):
        for x in range(w):
            out[y, x] = _sat_i(_f2i32(np.float64(F32(a * np.float64(F32(data[y, x])) + b)) + 0.5))
    return out


def run_gray_scale_retinex_pde(image: np.ndarray, config: ImageEnhancementIpolConfig | None = None) -> np.ndarray:
    """Retinex Poisson equation solved with a DCT (``RunGrayScaleRetinexPDE``, case 26).

    Args:
        image: uint8 gray image (H, W).
        config: Uses ``RETINEX_THRESHOLD``.

    Returns:
        uint8 (H, W) with the mean and standard deviation of the input.
    """
    cfg = config or ImageEnhancementIpolConfig()
    src = _gray(image)
    f = _r2r_2d(_laplacian_threshold(src, F32(cfg.RETINEX_THRESHOLD)), _r2r10)
    _retinex_spectrum(f)
    return _normalize_mean_dt(_r2r_2d(f, _r2r01), src)


# ------------------------------------------------------------------ case 27, 28 screened Poisson
@njit(cache=True)
def _k_balance(data, lo, hi):
    h, w = data.shape
    out = np.empty((h, w), np.float64)
    scale = 255.0 / (hi - lo)
    for y in range(h):
        for x in range(w):
            v = data[y, x]
            out[y, x] = 0.0 if v < lo else 255.0 if v > hi else scale * (v - lo)
    return out


def _simplest_color_balance(data: np.ndarray, percent: float) -> np.ndarray:
    """``SimplestColorBalance`` of a float64 image."""
    dim = data.size
    per = int(F32(percent) * F32(dim) / F32(100))
    if not 0 <= per <= dim - 1:
        raise ValueError(f"saturation percentage out of range: {percent}")
    part = np.partition(data, (per, dim - 1 - per), axis=None)
    lo, hi = part[per], part[dim - 1 - per]
    if hi <= lo:
        return np.full(data.shape, hi)
    return _k_balance(data, lo, hi)


@njit(cache=True)
def _screened_dct(data, L):
    h, w = data.shape
    normx = 9.86960440109 / np.float64(w * w)
    normy = 9.86960440109 / np.float64(h * h)
    for j in range(h):
        for i in range(w):
            if i == 0 and j == 0:
                data[0, 0] = 0.0
            else:
                c = normx * i * i + normy * j * j
                data[j, i] *= c / (c + L)


def _screened_poisson(data: np.ndarray, L: float) -> np.ndarray:
    """``SolveScreenedPoissonEquation``."""
    f = _r2r_2d(data, _r2r10)
    if L > 0.0:
        _screened_dct(f, L)
    out = _r2r_2d(f, _r2r01)
    out /= 4 * data.size
    return out


def _spe(data, L, s):
    balanced = _simplest_color_balance(data, s)
    return balanced, _simplest_color_balance(_screened_poisson(balanced, L), s)


def run_gray_contrast_enhancement_using_spe(
        image: np.ndarray, config: ImageEnhancementIpolConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Screened Poisson contrast enhancement (``RunGrayContrastEnhancementUsingSPE``, case 27).

    Args:
        image: uint8 gray image (H, W).
        config: Uses ``TRADE_OFF_PARAM`` and ``SATURATION_PER``.

    Returns:
        ``(balanced, enhanced)``, uint8 (H, W): the color-balanced input and the result.
    """
    cfg = config or ImageEnhancementIpolConfig()
    balanced, enhanced = _spe(_gray(image).astype(np.float64), float(cfg.TRADE_OFF_PARAM), cfg.SATURATION_PER)
    return _to_uchar(balanced), _to_uchar(enhanced)


@njit(cache=True)
def _sat_half_plane(src, out, c):
    """``SAT_UCHAR(v + 0.5f)`` of a double stored into ``char``."""
    h, w = src.shape
    for y in range(h):
        for x in range(w):
            v = src[y, x]
            t = v + 0.5
            if np.float64(F32(F32(_f2u32(v)) + F32(0.5))) <= 255.0:
                out[y, x, c] = np.uint8(_f2i32(t) & 0xFF)
            else:
                out[y, x, c] = 127 if t > 0 else 0  # (char)255.0f as folded by GCC, see module notes


def run_color_contrast_enhancement_using_spe(
        image: np.ndarray, config: ImageEnhancementIpolConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Screened Poisson enhancement of each channel (``RunColorContrastEnhancementUsingSPE``, case 28).

    Args:
        image: uint8 BGR image (H, W, 3).
        config: Uses ``TRADE_OFF_PARAM_COLOR`` and ``SATURATION_PER_COLOR``.

    Returns:
        ``(balanced, enhanced)``, uint8 BGR (H, W, 3).
    """
    cfg = config or ImageEnhancementIpolConfig()
    src = _bgr(image)
    out = np.empty(src.shape, np.uint8), np.empty(src.shape, np.uint8)
    for c in range(3):
        res = _spe(src[:, :, c].astype(np.float64), float(cfg.TRADE_OFF_PARAM_COLOR), cfg.SATURATION_PER_COLOR)
        for dst, plane in zip(out, res):
            _sat_half_plane(plane, dst, c)
    return out


# ------------------------------------------------------------------ case 29, 30, 32 curvature motions
@njit(cache=True)
def _heat(c, up, left, right, down, dt):
    lap = F32(-4.0 * np.float64(c) + np.float64(up) + np.float64(left) + np.float64(right) + np.float64(down))
    return F32(np.float64(c) + 0.5 * np.float64(dt) * np.float64(lap))


@njit(cache=True, error_model="numpy")
def _mcm_step(src, out, dt, t_g):
    """``ApplyMeanCurvatureMotion``."""
    h, w = src.shape
    two, four, half, one = F32(2.0), F32(-4.0), 0.5, F32(1.0)
    for i in range(h):
        p = src[i - 1 if i > 0 else i]
        q = src[i]
        n = src[i + 1 if i < h - 1 else i]
        for j in range(w):
            jn = j + 1 if j < w - 1 else j
            jp = j - 1 if j > 0 else j
            sx = F32(F32(F32(F32(F32(two * F32(q[jn] - q[jp])) + p[jn]) - p[jp]) + n[jn]) - n[jp])
            sy = F32(F32(F32(F32(F32(two * F32(n[j] - p[j])) + n[jn]) - p[jn]) + n[jp]) - p[jp])
            grad = F32(0.125 * np.float64(np.sqrt(F32(F32(sx * sx) + F32(sy * sy)))))
            if grad > t_g:
                grad = F32(grad * F32(8.0))
                g2 = F32(grad * grad)
                d2 = np.float64(grad) * np.float64(grad)  # exact; d2 * d2 is pow(grad, 4) rounded once
                l0 = F32(half - np.float64(F32(F32(F32(sx * sx) * sy) * sy)) / (d2 * d2))
                l1 = F32(F32(two * l0) - F32(F32(sx * sx) / g2))
                l2 = F32(F32(two * l0) - F32(F32(sy * sy) / g2))
                r = F32(F32(sx * sy) / g2)
                l3 = F32(np.float64(-l0) + half * np.float64(F32(one - r)))
                l4 = F32(np.float64(-l0) + half * np.float64(F32(one + r)))
                acc = F32(F32(four * l0) * q[j])
                acc = F32(acc + F32(l1 * F32(q[jn] + q[jp])))
                acc = F32(acc + F32(l2 * F32(n[j] + p[j])))
                acc = F32(acc + F32(l3 * F32(p[jp] + n[jn])))
                acc = F32(acc + F32(l4 * F32(p[jn] + n[jp])))
                out[i, j] = F32(q[j] + F32(dt * acc))
            else:
                out[i, j] = _heat(q[j], p[j], q[jp], q[jn], n[j], dt)


@njit(cache=True, error_model="numpy")
def _amss_step(src, out, dt, t_g):
    """``ApplyAffineMorphologicalScaleSpace``."""
    h, w = src.shape
    two, m4, third = F32(2.0), F32(-4.0), F32(0.33333333)
    for i in range(h):
        p = src[i - 1 if i > 0 else i]
        q = src[i]
        n = src[i + 1 if i < h - 1 else i]
        for j in range(w):
            jn = j + 1 if j < w - 1 else j
            jp = j - 1 if j > 0 else j
            sx = F32(F32(F32(F32(F32(two * F32(q[jn] - q[jp])) + p[jn]) - p[jp]) + n[jn]) - n[jp])
            sy = F32(F32(F32(F32(F32(two * F32(n[j] - p[j])) + n[jn]) - p[jn]) + n[jp]) - p[jp])
            xx, yy, xy = F32(sx * sx), F32(sy * sy), F32(sx * sy)
            s2 = F32(xx + yy)
            grad = F32(0.125 * np.float64(np.sqrt(s2)))
            if grad < t_g:
                out[i, j] = _heat(q[j], p[j], q[jp], q[jn], n[j], dt)
            else:
                e0 = F32(0.5 * np.float64(s2) - np.float64(F32(F32(F32(xx * sy) * sy) / s2)))
                e1 = F32(F32(two * e0) - xx)
                e2 = F32(F32(two * e0) - yy)
                e3 = F32(np.float64(-e0) + 0.5 * np.float64(F32(s2 - xy)))
                e4 = F32(np.float64(-e0) + 0.5 * np.float64(F32(s2 + xy)))
                lc = F32(F32(m4 * e0) * q[j])
                lc = F32(lc + F32(e1 * F32(q[jn] + q[jp])))
                lc = F32(lc + F32(e2 * F32(n[j] + p[j])))
                lc = F32(lc + F32(e3 * F32(n[jn] + p[jp])))
                lc = F32(lc + F32(e4 * F32(p[jn] + n[jp])))
                k = 0.25 * np.float64(dt)
                if lc > F32(0.0):
                    out[i, j] = F32(np.float64(q[j]) + k * np.float64(F32(lc ** third)))
                else:
                    out[i, j] = F32(np.float64(q[j]) - k * np.float64(F32(F32(-lc) ** third)))


@njit(cache=True)
def _sat_half_image(src):
    h, w = src.shape
    out = np.empty((h, w), np.uint8)
    for y in range(h):
        for x in range(w):
            out[y, x] = _sat_half(src[y, x])
    return out


def _iterations(value) -> int:
    n = int(F32(value) + F32(0.5))
    if n < 1:
        raise ValueError("the scale and time step give no iteration (the original's output would be uninitialized)")
    return n


def improve_quality_using_mean_curvature_motion(image: np.ndarray, config: ImageEnhancementIpolConfig | None = None) -> np.ndarray:
    """Mean curvature motion (``ImproveQualityUsingMeanCurvatureMotion``, case 29).

    Args:
        image: uint8 gray image (H, W).
        config: Uses ``NORMALIZED_SCALE_FOR_MCM``, ``DELTA_T_FOR_MCM`` and ``GRADIENT_T_FOR_MCM``.

    Returns:
        uint8 (H, W) smoothed image.
    """
    cfg = config or ImageEnhancementIpolConfig()
    r, dt = F32(cfg.NORMALIZED_SCALE_FOR_MCM), F32(cfg.DELTA_T_FOR_MCM)
    cur = _gray(image).astype(F32)
    nxt = np.empty_like(cur)
    for _ in range(_iterations((r * r) / (F32(2) * dt))):
        _mcm_step(cur, nxt, dt, F32(cfg.GRADIENT_T_FOR_MCM))
        cur, nxt = nxt, cur
    return _sat_half_image(cur)


def improve_quality_using_affine_morphological_scale_space(
        image: np.ndarray, config: ImageEnhancementIpolConfig | None = None) -> np.ndarray:
    """Affine morphological scale space (``ImproveQualityUsingAffineMorphologicalScaleSpace``, case 30).

    Args:
        image: uint8 gray image (H, W).
        config: Uses ``NORMALIZED_SCALE_FOR_AMSS``, ``DELTA_T_FOR_AMSS`` and
            ``GRADIENT_T_FOR_AMSS`` (first iteration only; 1 afterwards, as in the original).

    Returns:
        uint8 (H, W) smoothed image.
    """
    cfg = config or ImageEnhancementIpolConfig()
    r, dt = F32(cfg.NORMALIZED_SCALE_FOR_AMSS), F32(cfg.DELTA_T_FOR_AMSS)
    t_g = F32(cfg.GRADIENT_T_FOR_AMSS)
    cur = _gray(image).astype(F32)
    nxt = np.empty_like(cur)
    for _ in range(_iterations(F32(0.75) * (r ** F32(1.33333333) / dt))):
        _amss_step(cur, nxt, dt, t_g)
        t_g = F32(1.0)
        cur, nxt = nxt, cur
    return _sat_half_image(cur)


@njit(cache=True, error_model="numpy")
def _k_stack(src, hist, n_iter, dt, t_g):
    h, w = src.shape
    out = np.zeros((h, w), np.uint8)
    cur = np.empty((h, w), np.float32)
    nxt = np.empty((h, w), np.float32)
    for level in range(1, 256):
        if hist[level] == 0:
            continue
        for y in range(h):
            for x in range(w):
                cur[y, x] = F32(255.0) if src[y, x] >= level else F32(0.0)
        for _ in range(n_iter):
            _mcm_step(cur, nxt, dt, t_g)
            cur, nxt = nxt, cur
        for y in range(h):
            for x in range(w):
                if cur[y, x] >= F32(127.5):
                    out[y, x] = level  # levels ascend, so this is the maximum
    return out


def improve_quality_using_stack_filtering(image: np.ndarray, config: ImageEnhancementIpolConfig | None = None) -> np.ndarray:
    """Mean curvature motion of every level set (``ImproveQualityUsingStackFiltering``, case 32).

    Args:
        image: uint8 gray image (H, W).
        config: Uses the ``*_FOR_STACK_FILTER`` parameters.

    Returns:
        uint8 (H, W): for each pixel the highest level whose evolved level set contains it.
    """
    cfg = config or ImageEnhancementIpolConfig()
    r, dt = F32(cfg.NORMALIZED_SCALE_FOR_STACK_FILTER), F32(cfg.DELTA_T_FOR_STACK_FILTER)
    src = _gray(image)
    n_iter = int(float((r * r) / (F32(2) * dt)) + 0.5)
    return _k_stack(src, _hist(src), n_iter, dt, F32(cfg.GRADIENT_T_FOR_STACK_FILTER))


# ------------------------------------------------------------------ case 34 selective contrast
@njit(cache=True)
def _k_gradient_spectra(f, gx, gy):
    h, w = f.shape
    nx, ny = math.pi / w, math.pi / h
    for y in range(h):
        for x in range(w):
            gx[y, x] = -nx * (x + 1) * f[y, x + 1] if x < w - 1 else 0.0
            gy[y, x] = -ny * (y + 1) * f[y + 1, x] if y < h - 1 else 0.0


def _gradient(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``CalculateGradientUsingDCT``."""
    f = _r2r_2d(data, _r2r10)
    gx, gy = np.empty_like(f), np.empty_like(f)
    _k_gradient_spectra(f, gx, gy)
    ux = _r2r_2d(gx, _r2r01, sine_x=True)
    uy = _r2r_2d(gy, _r2r01, sine_y=True)
    ux /= 4 * data.size
    uy /= 4 * data.size
    return ux, uy


@njit(cache=True)
def _k_poisson(fx, fy):
    """``Divergence`` followed by the spectral division of ``SolvePoissonEquation``."""
    h, w = fx.shape
    nx, ny = math.pi / w, math.pi / h
    nx2, ny2 = nx * nx, ny * ny
    div = np.empty((h, w), np.float64)
    for y in range(h):
        for x in range(w):
            d = 0.0 if x == 0 else nx * x * fx[y, x - 1]
            if y > 0:
                d += ny * y * fy[y - 1, x]
            div[y, x] = 0.0 if x == 0 and y == 0 else -d / (nx2 * x * x + ny2 * y * y)
    return div


def _solve_poisson(ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
    """``SolvePoissonEquation``."""
    div = _k_poisson(_r2r_2d(ux, _r2r10, sine_x=True), _r2r_2d(uy, _r2r10, sine_y=True))
    out = _r2r_2d(div, _r2r01)
    out /= 4 * ux.size
    return out


@njit(cache=True)
def _k_amplify_dark(data, ux, uy, t, a, ox, oy):
    h, w = data.shape
    ox[:] = ux
    oy[:] = uy
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            if (data[y, x - 1] <= t and data[y, x] <= t and data[y, x + 1] <= t
                    and data[y - 1, x] <= t and data[y + 1, x] <= t):
                ox[y, x] = a * ux[y, x]
                oy[y, x] = a * uy[y, x]


@njit(cache=True)
def _k_power_gradient(ux, uy, e):
    h, w = ux.shape
    for y in range(h):
        for x in range(w):
            a = math.pow(abs(ux[y, x]) + abs(uy[y, x]) + 0.1, e)
            ux[y, x] *= a
            uy[y, x] *= a


def run_selective_contrast_adjustment_using_poisson_equation(
        image: np.ndarray, config: ImageEnhancementIpolConfig | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Selective contrast adjustment (``RunSelectiveContrastAdjustmentUsingPoissonEquation``, case 34).

    Args:
        image: uint8 gray image (H, W).
        config: Uses ``DARK_REGION_THRESHOLD``, ``GRADIENT_AMPLIFICATION_FACTOR``,
            ``GRADIENT_POWER_FUNCTION`` and ``SATURATION_PERCENTAGE``.

    Returns:
        ``(normalized, local, global)``, uint8 (H, W): the color-balanced input, the result
        with amplified gradients in dark regions and the result with a power-law gradient.
        (The original driver passes one buffer for the last two, so it displays the global
        result twice.)
    """
    cfg = config or ImageEnhancementIpolConfig()
    s = cfg.SATURATION_PERCENTAGE
    norm = _simplest_color_balance(_gray(image).astype(np.float64), s)
    # The original computes the same gradient once per result.
    ux, uy = _gradient(norm)
    lx, ly = np.empty_like(ux), np.empty_like(uy)
    _k_amplify_dark(norm, ux, uy, float(cfg.DARK_REGION_THRESHOLD), float(cfg.GRADIENT_AMPLIFICATION_FACTOR), lx, ly)
    local = _simplest_color_balance(_solve_poisson(lx, ly), s)
    _k_power_gradient(ux, uy, float(cfg.GRADIENT_POWER_FUNCTION) - 1.0)
    glob = _simplest_color_balance(_solve_poisson(ux, uy), s)
    return _to_uchar(norm), _to_uchar(local), _to_uchar(glob)
