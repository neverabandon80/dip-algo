"""Gray image binarization: local, global and histogram-based thresholding (port of ``ImageBinarization``).

License notes (one line per origin):

* Renyi entropy (:func:`run_kapur`, option 2), intermodes (:func:`run_prewitt`), triangle
  (:func:`run_zack`) and :func:`run_shanbhag`: derived from Fiji Auto_Threshold (Gabriel Landini,
  Fiji developers), GPL-3.0-or-later; the intermodes method there is ported from HistThresh (Antti
  Niemistö), GPL-2.0-or-later.
* Kapur, Renyi and Shanbhag: also derived from the Fourier Image Processing and Analysis Library
  (M. Emre Celebi), GPL-2.0-or-later.
* :func:`run_thresholding_using_local_mean`: derived from zbar ``qrcode/binarize.c`` (Timothy B.
  Terriberry), LGPL-2.1-or-later.

Every ``run_*`` function takes a uint8 gray image of shape (H, W) and returns the uint8
result image of the same shape (0 / 255). Pixels the original never writes are 0 (the
driver's result buffer is zero-filled on a fresh run). ``find_threshold_*`` functions return the global threshold
the matching ``run_*`` function applies with :func:`run_fixed_thresholding`.

Conversion: per-pixel window loops (Sauvola, Bernsen, Niblack, Phansalkar, Savakis,
hysteresis, local means) are
Numba loops mirroring the C code; the 256-bin histogram methods are small Numba
functions that keep the original precision (C ``float`` -> float32, ``double`` ->
float64), the overload of every libm call (``sqrt``/``log``/``exp`` of a ``float`` are
the float versions in the reference build) and the operation order. Integer overflow of
C ``int`` is reproduced with explicit 32-bit wrapping where it can occur (Sauvola /
Phansalkar squared integral image). Window minima/maxima and integer
window sums (Bernsen, Savakis, local block mean) are
computed separably, which gives exactly the C results because they do not depend on the
evaluation order; all floating-point accumulations keep the C order. No OpenCV is used
(the original does not use it either).

Verification beyond the golden sets: the original ``ImageBinarization.cpp`` compiled with
the harness flags was compared with this port on generated 720x480 / 640x360 / odd-sized
images and on non-default configurations (Renyi, Savakis global methods 2-8, BLOCK_SIZE 9,
inverted local mean): no difference.

Original quirks reproduced on purpose (marked "Original quirk" in the code):

* Sauvola / Phansalkar: the squared integral image never receives pixel (0, 0); its
  ``int`` entries wrap for large images (differences stay exact modulo 2**32).
* Yen, Kapur (both entropy methods), Prewitt (intermodes), Glasbey (mean), Zack
  (triangle) and Shanbhag use the FIRST 256 PIXELS of the image as their "histogram"
  instead of a histogram. For images with fewer than 256 pixels the original reads past
  the image into the driver's zero-filled 720x480 frame buffer; this port pads with 0.
* Hysteresis: the neighbor test only looks at the up, up-left, right and down-right
  neighbors.
* Local block mean: ``BLOCK_SIZE`` is 2 in the build (macro redefined by
  ``HOGFeatureConfig.h``); the mean of the window starting at (row, col) is written at
  (row + cen, col + cen) with ``cen = (BLOCK_SIZE + 1) / 2`` (for odd sizes one past
  the window center), and only for ``row < H - BLOCK_SIZE``, ``col < W - BLOCK_SIZE``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numba import njit

from .._c import as_gray

F32 = np.float32
F64 = np.float64
I32 = np.int32

_INT_MIN = -2147483648
_FLT_EPSILON = F32(1.1920928955078125e-07)
_FLT_MIN = F32(1.1754943508222875e-38)
_FLT_MAX = F32(3.4028234663852886e38)
_DBL_EPSILON = 2.220446049250313e-16
_DBL_MAX = 1.7976931348623157e308

# AlgoSetting.h: member work buffers are allocated for VIDEO_WIDTH columns.
_VIDEO_WIDTH = 720

OBJECT, BACKGROUND = 255, 0


@dataclass
class ImageBinarizationConfig:
    """Parameters of ``ImageBinarizationConfig.h`` (same names and defaults).

    Attributes:
        SAUVOLA_WINDOW_SIZE: Local window size of Sauvola; positive and odd (header comment).
        SAUVOLA_K_VAL: Sauvola k, 0.05 to 0.95: how much of the edges of foreground objects
            counts as part of the object (header comment). C ``float`` (from code).
        SAUVOLA_R_VAL: Sauvola dynamic range R of the standard deviation (header comment).
        BERNSEN_WINDOW_SIZE: Local window size of Bernsen; positive and odd (header comment).
        BERNSEN_CONTRAST_THRESHOLD: Local contrast threshold of Bernsen; positive (header
            comment).
        NIBLACK_WINDOW_SIZE: Local window size of Niblack; positive and odd (header comment).
        NIBLACK_K_VAL: Niblack k, same meaning as Sauvola's (header comment). C ``double``
            (from code).
        PHANSALKAR_WINDOW_SIZE: Local window size of Phansalkar, odd (from code).
        PHANSALKAR_P: Phansalkar p in ``m * (1 + p * exp(-q * m) + k * (s / r - 1))``, int
            (from code).
        PHANSALKAR_Q: Phansalkar q of the same formula, int (from code).
        PHANSALKAR_K_VAL: Phansalkar k of the same formula, C ``double`` (from code).
        PHANSALKAR_R_VAL: Phansalkar r of the same formula, int (from code).
        KAPUR_ENTROPY_METHOD: 1 = entropy maximization, 2 = Renyi entropy (header comment).
        ITER_NUM: Maximum smoothing iterations of the Prewitt intermodes method (header comment:
            iterations to find the threshold).
        LOW_THRESHOLD_INTENSITY: Low threshold of the hysteresis thresholding (from code).
        HIGH_THRESHOLD_INTENSITY: High threshold of the hysteresis thresholding (from code).
        BACKGROUND_PERCENTAGE: Share of background pixels of the Doyle p-tile method, percent
            (header comment). C ``float`` (from code).
        BLOCK_SIZE: Window size of the local block mean thresholding (from code). The header
            defines 9, but ``HOGFeatureConfig.h`` (included later through
            ``AlgoSetting.h``) redefines the macro as 2, which is the value the original
            build uses; the default reproduces the build.
    """

    SAUVOLA_WINDOW_SIZE: int = 31
    SAUVOLA_K_VAL: float = 0.85
    SAUVOLA_R_VAL: int = 128
    BERNSEN_WINDOW_SIZE: int = 7
    BERNSEN_CONTRAST_THRESHOLD: int = 15
    NIBLACK_WINDOW_SIZE: int = 15
    NIBLACK_K_VAL: float = 0.2
    PHANSALKAR_WINDOW_SIZE: int = 15
    PHANSALKAR_P: int = 2
    PHANSALKAR_Q: int = 10
    PHANSALKAR_K_VAL: float = 0.25
    PHANSALKAR_R_VAL: int = 128
    KAPUR_ENTROPY_METHOD: Literal[1, 2] = 1
    ITER_NUM: int = 10000
    LOW_THRESHOLD_INTENSITY: int = 64
    HIGH_THRESHOLD_INTENSITY: int = 127
    BACKGROUND_PERCENTAGE: float = 50.0
    BLOCK_SIZE: int = 2  # effective value of the macro in the build (see above)


_DEFAULT = ImageBinarizationConfig()


def _cfg(config):
    return _DEFAULT if config is None else config


# =========================================================================== C helpers
@njit(cache=True, error_model="numpy", inline="always")
def _f2i(x):
    """C ``(int)x`` for float/double as compiled for x86-64 (``cvtt*2si``).

    Truncates toward zero; NaN and out-of-range values give INT_MIN.
    """
    if x != x or x >= 2147483648.0 or x < -2147483648.0:
        return _INT_MIN
    return int(x)


@njit(cache=True, error_model="numpy")
def _hist_counts(img):
    """256-bin histogram of a uint8 image (int64 counts)."""
    h = np.zeros(256, np.int64)
    flat = img.ravel()
    for k in range(flat.size):
        h[flat[k]] += 1
    return h


def _first256(img: np.ndarray) -> np.ndarray:
    """Original quirk: the first 256 pixels, used as a "histogram" by several methods.

    Pixels past the end of a smaller image are the driver's zero-filled frame buffer.
    """
    flat = img.ravel()
    buf = np.zeros(256, np.uint8)
    n = min(flat.size, 256)
    buf[:n] = flat[:n]
    return buf


def _binarize_gt(img: np.ndarray, threshold: int) -> np.ndarray:
    """``(src > threshold) ? OBJECT : BACKGROUND`` for any int threshold."""
    if threshold < 0:
        return np.full(img.shape, OBJECT, np.uint8)
    if threshold >= 255:
        return np.zeros(img.shape, np.uint8)
    return (img > np.uint8(threshold)).astype(np.uint8) * np.uint8(OBJECT)


# ================================================================ 1. local binarization
@njit(cache=True, error_model="numpy")
def _integral_images(src):
    """Integral and squared integral images as C ``int`` (wrapping) vectors.

    Original quirk: ``integralSquareImage[0]`` is never set (stays 0), so pixel (0, 0)
    is missing from every squared sum.
    """
    h, w = src.shape
    s = src.ravel()
    ii = np.zeros(h * w, np.int32)
    sq = np.zeros(h * w, np.int32)
    ii[0] = s[0]
    for x in range(1, w):
        p = np.int64(s[x])
        ii[x] = I32(ii[x - 1] + p)
        sq[x] = I32(sq[x - 1] + p * p)
    for y in range(1, h):
        line = np.int64(0)
        line_sq = np.int64(0)
        for x in range(w):
            p = np.int64(s[y * w + x])
            line += p
            line_sq += p * p
            ii[y * w + x] = I32(ii[(y - 1) * w + x] + line)
            sq[y * w + x] = I32(sq[(y - 1) * w + x] + line_sq)
    return ii, sq


@njit(cache=True, error_model="numpy", inline="always")
def _window_mean_std(ii, sq, w, h, half, i, j):
    """Local mean and (sample) standard deviation from the integral images (float32)."""
    x_min = max(0, i - half)
    y_min = max(0, j - half)
    x_max = min(w - 1, i + half)
    y_max = min(h - 1, j + half)
    area = (x_max - x_min + 1) * (y_max - y_min + 1)
    a = y_max * w + x_max
    if x_min == 0 and y_min == 0:
        d = np.int64(ii[a])
        sd = np.int64(sq[a])
    elif x_min == 0:
        b = (y_min - 1) * w + x_max
        d = np.int64(ii[a]) - ii[b]
        sd = np.int64(sq[a]) - sq[b]
    elif y_min == 0:
        b = y_max * w + x_min - 1
        d = np.int64(ii[a]) - ii[b]
        sd = np.int64(sq[a]) - sq[b]
    else:
        b = (y_min - 1) * w + x_min - 1
        c = (y_min - 1) * w + x_max
        e = y_max * w + x_min - 1
        d = (np.int64(ii[a]) + ii[b]) - (np.int64(ii[c]) + ii[e])
        sd = (np.int64(sq[a]) + sq[b]) - (np.int64(sq[c]) + sq[e])
    # C int arithmetic wraps modulo 2**32.
    fd = F32(I32(d))
    fsd = F32(I32(sd))
    fa = F32(area)
    mean = fd / fa
    std = math.sqrt((fsd - fd * fd / fa) / F32(area - 1))
    return mean, std


@njit(cache=True, error_model="numpy")
def _k_sauvola(src, half, k, r):
    h, w = src.shape
    ii, sq = _integral_images(src)
    dst = np.empty((h, w), np.uint8)
    one = F32(1.0)
    fr = F32(r)
    for j in range(h):
        for i in range(w):
            mean, std = _window_mean_std(ii, sq, w, h, half, i, j)
            thr = _f2i(mean * (one + k * ((std / fr) - one)))
            dst[j, i] = OBJECT if np.int64(src[j, i]) > thr else BACKGROUND
    return dst


def run_integral_sauvola(image: np.ndarray, config: ImageBinarizationConfig | None = None) -> np.ndarray:
    """Sauvola local thresholding with integral images (``RunIntegralSauvola``).

    ``T = m * (1 + k * (s / R - 1))`` over a ``SAUVOLA_WINDOW_SIZE`` window clipped at
    the image border; pixels above ``T`` become 255.

    Args:
        image: uint8 gray image (H, W).
        config: Parameters (``SAUVOLA_*``).

    Returns:
        uint8 binary image (H, W).
    """
    c = _cfg(config)
    img = as_gray(image)
    return _k_sauvola(img, c.SAUVOLA_WINDOW_SIZE >> 1, F32(c.SAUVOLA_K_VAL), int(c.SAUVOLA_R_VAL))


@njit(cache=True, error_model="numpy")
def _k_phansalkar(src, half, p, q, k, r):
    h, w = src.shape
    ii, sq = _integral_images(src)
    dst = np.empty((h, w), np.uint8)
    one = F32(1.0)
    fp = F32(p)
    fq = F32(-q)
    fr = F32(r)
    for j in range(h):
        for i in range(w):
            mean, std = _window_mean_std(ii, sq, w, h, half, i, j)
            # mean * (1 + p*expf(-q*mean) + k*((std/r) - 1)): float part, then double.
            fpart = one + fp * math.exp(fq * mean)
            thr = _f2i(F64(mean) * (F64(fpart) + k * F64((std / fr) - one)))
            dst[j, i] = OBJECT if np.int64(src[j, i]) > thr else BACKGROUND
    return dst


def run_integral_phansalkar(image: np.ndarray, config: ImageBinarizationConfig | None = None) -> np.ndarray:
    """Phansalkar local thresholding with integral images (``RunIntegralPhansalkar``).

    ``T = m * (1 + p * exp(-q * m) + k * (s / r - 1))`` with the raw (not normalized)
    local mean ``m`` as in the original.

    Args:
        image: uint8 gray image (H, W).
        config: Parameters (``PHANSALKAR_*``).

    Returns:
        uint8 binary image (H, W).
    """
    c = _cfg(config)
    img = as_gray(image)
    return _k_phansalkar(img, c.PHANSALKAR_WINDOW_SIZE >> 1, int(c.PHANSALKAR_P), int(c.PHANSALKAR_Q),
                         float(c.PHANSALKAR_K_VAL), int(c.PHANSALKAR_R_VAL))


@njit(cache=True, error_model="numpy")
def _k_bernsen(src, win, contrast_thr):
    # Window min/max are order independent: computed separably (column min/max over the
    # window rows, then over the window columns) with the same result as the C loops.
    h, w = src.shape
    half = win // 2
    dst = np.zeros((h, w), np.uint8)
    cmin = np.empty(w, np.int32)
    cmax = np.empty(w, np.int32)
    for r in range(half, h - half):
        r0 = r - half
        for c in range(w):
            mn = np.int32(255)
            mx = np.int32(0)
            for wr in range(r0, r0 + win):
                g = np.int32(src[wr, c])
                mn = min(mn, g)
                mx = max(mx, g)
            cmin[c] = mn
            cmax[c] = mx
        for c in range(half, w - half):
            mn = np.int32(255)
            mx = np.int32(0)
            for wc in range(c - half, c - half + win):
                mn = min(mn, cmin[wc])
                mx = max(mx, cmax[wc])
            middle = int(0.5 * (mn + mx))
            if mx - mn < contrast_thr:
                dst[r, c] = OBJECT if middle >= 128 else BACKGROUND
            else:
                dst[r, c] = OBJECT if np.int64(src[r, c]) >= middle else BACKGROUND
    return dst


def run_bernsen(image: np.ndarray, config: ImageBinarizationConfig | None = None) -> np.ndarray:
    """Bernsen local thresholding (``RunBernsen``).

    ``T = (min + max) / 2`` of the window; low-contrast windows (``max - min <
    BERNSEN_CONTRAST_THRESHOLD``) are classified by ``T >= 128``. Border pixels without a
    full window stay 0.

    Args:
        image: uint8 gray image (H, W).
        config: Parameters (``BERNSEN_*``).

    Returns:
        uint8 binary image (H, W).
    """
    c = _cfg(config)
    return _k_bernsen(as_gray(image), int(c.BERNSEN_WINDOW_SIZE), int(c.BERNSEN_CONTRAST_THRESHOLD))


@njit(cache=True, error_model="numpy")
def _k_niblack(src, win, k):
    h, w = src.shape
    half = win // 2
    n = F32(win * win)
    dst = np.zeros((h, w), np.uint8)
    for r in range(half, h - half):
        r0 = r - half
        for c in range(half, w - half):
            c0 = c - half
            s = 0
            s2 = 0
            for wr in range(r0, r0 + win):
                for wc in range(c0, c0 + win):
                    g = np.int64(src[wr, wc])
                    s += g
                    s2 += g * g
            mean = F32(I32(s)) / n
            var = F32(I32(s2)) / n - mean * mean
            thr = _f2i(F64(mean) + k * F64(math.sqrt(var)))
            dst[r, c] = OBJECT if np.int64(src[r, c]) > thr else BACKGROUND
    return dst


def run_niblack(image: np.ndarray, config: ImageBinarizationConfig | None = None) -> np.ndarray:
    """Niblack local thresholding (``RunNiblack``): ``T = m + k * s`` of the window.

    Border pixels without a full window stay 0.

    Args:
        image: uint8 gray image (H, W).
        config: Parameters (``NIBLACK_*``).

    Returns:
        uint8 binary image (H, W).
    """
    c = _cfg(config)
    return _k_niblack(as_gray(image), int(c.NIBLACK_WINDOW_SIZE), float(c.NIBLACK_K_VAL))


# =============================================================== 2. global thresholds
@njit(cache=True, error_model="numpy")
def _otsu_threshold(counts):
    """``FindThresholdBasedOnGrayLevelHistogram`` on a histogram (float32 like the C code)."""
    hist = np.empty(256, np.float32)
    for i in range(256):
        hist[i] = F32(counts[i])
    total = F32(0.0)
    for i in range(256):
        total += hist[i]
    mu = F32(0.0)
    scale = F32(1.0) / total
    for i in range(256):
        mu += F32(i) * hist[i]
    mu *= scale
    mu1 = F32(0.0)
    q1 = F32(0.0)
    max_sigma = F32(0.0)
    thr = 0
    upper = F32(1.0) - _FLT_EPSILON
    for i in range(256):
        p_i = hist[i] * scale
        mu1 *= q1
        q1 += p_i
        q2 = F32(1.0) - q1
        if min(q1, q2) < _FLT_EPSILON or max(q1, q2) > upper:
            continue
        mu1 = (mu1 + F32(i) * p_i) / q1
        mu2 = (mu - q1 * mu1) / q2
        sigma = q1 * q2 * (mu1 - mu2) * (mu1 - mu2)
        if sigma > max_sigma:
            max_sigma = sigma
            thr = i
    return thr


def find_threshold_based_on_gray_level_histogram(image: np.ndarray) -> int:
    """Otsu threshold (``FindThresholdBasedOnGrayLevelHistogram``).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        The threshold (pixels ``> threshold`` are object).
    """
    return int(_otsu_threshold(_hist_counts(as_gray(image))))


def run_otsu(image: np.ndarray) -> np.ndarray:
    """Otsu binarization (``RunOtsu``).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 binary image (H, W).
    """
    img = as_gray(image)
    return _binarize_gt(img, find_threshold_based_on_gray_level_histogram(img))


def run_fixed_thresholding(image: np.ndarray, threshold: int) -> np.ndarray:
    """Fixed thresholding (``RunFixedThresholding``): ``src > threshold`` -> 255, else 0.

    Args:
        image: uint8 gray image (H, W).
        threshold: Any int threshold (negative -> all 255, >= 255 -> all 0).

    Returns:
        uint8 binary image (H, W).
    """
    return _binarize_gt(as_gray(image), int(threshold))


# ------------------------------------------------------------------------------ Kittler
@njit(cache=True, error_model="numpy")
def _kittler1_threshold(counts):
    """``FindThresholdBasedOnMinimumError`` (float32 sums, ``sqrtf``/``logf``)."""
    found = -1
    min_j = F32(1e20)
    two = F32(2.0)
    for i in range(256):
        p0 = F32(0.0)
        p1 = F32(0.0)
        for j in range(i + 1):
            p0 += F32(counts[j])
        for j in range(i + 1, 256):
            p1 += F32(counts[j])
        if p0 < 1e-6 or p1 < 1e-6:
            continue
        u0 = F32(0.0)
        u1 = F32(0.0)
        for j in range(i + 1):
            u0 += F32(j * counts[j])
        for j in range(i + 1, 256):
            u1 += F32(j * counts[j])
        u0 /= p0
        u1 /= p1
        s0 = F32(0.0)
        s1 = F32(0.0)
        for j in range(i + 1):
            s0 += (F32(j) - u0) * (F32(j) - u0) * F32(counts[j])
        for j in range(i + 1, 256):
            s1 += (F32(j) - u1) * (F32(j) - u1) * F32(counts[j])
        if s0 <= 0 or s1 <= 0:
            if found == -1:
                found = i
            continue
        s0 = math.sqrt(s0 / p0)
        s1 = math.sqrt(s1 / p1)
        jv = F32(1.0) + two * (p0 * math.log(s0 / p0) + p1 * math.log(s1 / p1))
        if jv < min_j:
            min_j = jv
            found = i
    return found


def find_threshold_based_on_minimum_error(image: np.ndarray) -> int:
    """Kittler-Illingworth minimum error threshold (``FindThresholdBasedOnMinimumError``).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        The threshold (-1 if no bin splits the histogram).
    """
    return int(_kittler1_threshold(_hist_counts(as_gray(image))))


def run_kittler(image: np.ndarray) -> np.ndarray:
    """Kittler-Illingworth minimum error binarization (``RunKittler``).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 binary image (H, W).
    """
    img = as_gray(image)
    return _binarize_gt(img, find_threshold_based_on_minimum_error(img))


# ------------------------------------------------------------------------------- Ridler
@njit(cache=True, error_model="numpy")
def _ridler_threshold(counts, n_pixels):
    total_sum = 0
    for i in range(1, 256):
        total_sum += i * counts[i]
    total_sum = I32(total_sum)
    mean = F32(total_sum) / F32(n_pixels)
    new_t = mean
    half = F32(0.5)
    while True:
        old_t = new_t
        found = _f2i(F64(old_t) + 0.5)
        bg_sum = 0
        bg_num = 0
        for i in range(0, min(found, 255) + 1):
            bg_sum += i * counts[i]
            bg_num += counts[i]
        bg_mean = F32(0.0) if bg_num == 0 else F32(bg_sum) / F32(bg_num)
        ob_sum = total_sum - bg_sum
        ob_num = n_pixels - bg_num
        ob_mean = F32(0.0) if ob_num == 0 else F32(ob_sum) / F32(ob_num)
        new_t = (bg_mean + ob_mean) / F32(2.0)
        if not (abs(new_t - old_t) > half):
            break
    return found


def find_threshold_based_on_iterative_selection(image: np.ndarray) -> int:
    """Ridler-Calvard iterative selection threshold (``FindThresholdBasedOnIterativeSelection``).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        The threshold.
    """
    img = as_gray(image)
    return int(_ridler_threshold(_hist_counts(img), img.size))


def run_ridler(image: np.ndarray) -> np.ndarray:
    """Ridler-Calvard binarization (``RunRidler``).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 binary image (H, W).
    """
    img = as_gray(image)
    return _binarize_gt(img, find_threshold_based_on_iterative_selection(img))


# --------------------------------------------------------------------------------- Tsai
@njit(cache=True, error_model="numpy")
def _tsai_threshold(counts, n_pixels):
    region = F32(n_pixels)
    nh = np.empty(256, np.float32)
    for i in range(256):
        nh[i] = F32(counts[i]) / region
    m0 = F32(1.0)
    m1 = F32(0.0)
    m2 = F32(0.0)
    m3 = F32(0.0)
    for i in range(256):
        m1 += F32(i) * nh[i]
        m2 += F32(i * i) * nh[i]
        m3 += F32(i * i * i) * nh[i]
    cd = m0 * m2 - m1 * m1
    c0 = (-m2 * m2 + m1 * m3) / cd
    c1 = (m0 * -m3 + m2 * m1) / cd
    z0 = F32(0.5) * (-c1 - math.sqrt(c1 * c1 - F32(4.0) * c0))
    z1 = F32(0.5) * (-c1 + math.sqrt(c1 * c1 - F32(4.0) * c0))
    p0 = (z1 - m1) / (z1 - z0)
    acc = F32(0.0)
    for i in range(256):
        acc += nh[i]
        if acc > p0:
            return i
    return _INT_MIN


def find_threshold_based_on_moment_preserving(image: np.ndarray) -> int:
    """Tsai moment-preserving threshold (``FindThresholdBasedOnMomentPreserving``).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        The threshold (INT_MIN if the cumulative histogram never exceeds p0).
    """
    img = as_gray(image)
    return int(_tsai_threshold(_hist_counts(img), img.size))


def run_tsai(image: np.ndarray) -> np.ndarray:
    """Tsai moment-preserving binarization (``RunTsai``).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 binary image (H, W).
    """
    img = as_gray(image)
    return _binarize_gt(img, find_threshold_based_on_moment_preserving(img))


# -------------------------------------------------------------------------------- Huang
@njit(cache=True, error_model="numpy")
def _huang_threshold(counts):
    first = 0
    for i in range(256):
        if counts[i] != 0:
            first = i
            break
    last = 255
    for i in range(255, first - 1, -1):
        if counts[i] != 0:
            last = i
            break
    term = F32(1.0) / F32(last - first)
    mu0 = np.zeros(256, np.float32)
    mu1 = np.zeros(256, np.float32)
    s = 0
    n = 0
    for i in range(first, 256):
        s += i * counts[i]
        n += counts[i]
        mu0[i] = F32(I32(s)) / F32(n)
    s = 0
    n = 0
    for i in range(last, 0, -1):
        s += i * counts[i]
        n += counts[i]
        mu1[i - 1] = F32(I32(s)) / F32(n)
    found = _INT_MIN
    min_ent = _FLT_MAX
    one = F32(1.0)
    for it in range(256):
        ent = F32(0.0)
        for i in range(it + 1):
            mux = one / (one + term * abs(F32(i) - mu0[it]))
            if not (mux < 1e-06 or mux > 0.999999):
                ent += F32(counts[i]) * (-mux * math.log(mux) - (one - mux) * math.log(one - mux))
        for i in range(it + 1, 256):
            mux = one / (one + term * abs(F32(i) - mu1[it]))
            if not (mux < 1e-06 or mux > 0.999999):
                ent += F32(counts[i]) * (-mux * math.log(mux) - (one - mux) * math.log(one - mux))
        if ent < min_ent:
            min_ent = ent
            found = it
    return found


def find_threshold_based_on_fuzzy_measure_minimization(image: np.ndarray) -> int:
    """Huang-Wang fuzzy entropy threshold (``FindThresholdBasedOnFuzzyMeasureMinimization``).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        The threshold.
    """
    return int(_huang_threshold(_hist_counts(as_gray(image))))


def run_huang(image: np.ndarray) -> np.ndarray:
    """Huang-Wang fuzzy thresholding (``RunHuang``).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 binary image (H, W).
    """
    img = as_gray(image)
    return _binarize_gt(img, find_threshold_based_on_fuzzy_measure_minimization(img))


# ----------------------------------------------------------------------------------- Li
@njit(cache=True, error_model="numpy", inline="always")
def _simple_rounding(x):
    """``RunSimpleRounding``: round half away from zero (float), C int conversion."""
    if x < -_FLT_EPSILON:
        return _f2i(x - F32(0.5))
    return _f2i(x + F32(0.5))


@njit(cache=True, error_model="numpy")
def _li_threshold(counts, n_pixels):
    mean = F32(0.0)
    for i in range(1, 256):
        mean += F32(i * counts[i])
    mean /= F32(n_pixels)
    new_t = mean
    half = F32(0.5)
    while True:
        old_t = new_t
        found = _f2i(F64(old_t) + 0.5)
        bg_sum = 0
        bg_num = 0
        for i in range(0, min(found, 255) + 1):
            bg_sum += i * counts[i]
            bg_num += counts[i]
        bg_mean = F32(0.0) if bg_num == 0 else F32(I32(bg_sum)) / F32(bg_num)
        ob_sum = 0
        ob_num = 0
        for i in range(max(found + 1, 0), 256):
            ob_sum += i * counts[i]
            ob_num += counts[i]
        ob_mean = F32(0.0) if ob_num == 0 else F32(I32(ob_sum)) / F32(ob_num)
        new_t = F32(_simple_rounding((bg_mean - ob_mean) / (math.log(bg_mean) - math.log(ob_mean))))
        if not (abs(new_t - old_t) > half):
            break
    return found


def find_threshold_based_on_minimum_cross_entropy(image: np.ndarray) -> int:
    """Li-Tam iterative minimum cross entropy threshold (``FindThresholdBasedOnMinimumCrossEntropy``).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        The threshold.
    """
    img = as_gray(image)
    return int(_li_threshold(_hist_counts(img), img.size))


def run_li(image: np.ndarray) -> np.ndarray:
    """Li-Tam minimum cross entropy binarization (``RunLi``).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 binary image (H, W).
    """
    img = as_gray(image)
    return _binarize_gt(img, find_threshold_based_on_minimum_cross_entropy(img))


# ---------------------------------------------------------------------------------- Yen
@njit(cache=True, error_model="numpy", inline="always")
def _safe_log_f(x):
    """``SAFE_LOG`` on a float: ``x > 0 ? logf(x) : 0.0`` with type double."""
    return F64(math.log(x)) if x > 0.0 else 0.0


@njit(cache=True, error_model="numpy")
def _yen_threshold(data):
    total = F32(0.0)
    for i in range(256):
        total += F32(data[i])
    nh = np.empty(256, np.float32)
    for i in range(256):
        nh[i] = F32(data[i]) / total
    P1 = np.empty(256, np.float32)
    P1s = np.empty(256, np.float32)
    P2s = np.empty(256, np.float32)
    P1[0] = nh[0]
    for i in range(1, 256):
        P1[i] = P1[i - 1] + nh[i]
    P1s[0] = nh[0] * nh[0]
    for i in range(1, 256):
        P1s[i] = P1s[i - 1] + nh[i] * nh[i]
    P2s[255] = F32(0.0)
    for i in range(254, -1, -1):
        P2s[i] = P2s[i + 1] + nh[i + 1] * nh[i + 1]
    found = _INT_MIN
    max_c = _FLT_MIN
    for it in range(256):
        crit = F32(-1.0 * _safe_log_f(P1s[it] * P2s[it]) + 2 * _safe_log_f(P1[it] * (F32(1.0) - P1[it])))
        if crit > max_c:
            max_c = crit
            found = it
    return found


def find_threshold_based_on_maximum_entropy_correlation(image: np.ndarray) -> int:
    """Yen maximum correlation threshold (``FindThresholdBasedOnMaximumEntropyCorrelation``).

    Original quirk: the first 256 pixel values are used as the histogram.

    Args:
        image: uint8 gray image (H, W).

    Returns:
        The threshold (INT_MIN if no criterion exceeds FLT_MIN).
    """
    return int(_yen_threshold(_first256(as_gray(image))))


def run_yen(image: np.ndarray) -> np.ndarray:
    """Yen binarization (``RunYen``).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 binary image (H, W).
    """
    img = as_gray(image)
    return _binarize_gt(img, find_threshold_based_on_maximum_entropy_correlation(img))


# -------------------------------------------------------------------------------- Kapur
@njit(cache=True, error_model="numpy")
def _kapur_threshold(data):
    total = F32(0.0)
    for i in range(256):
        total += F32(data[i])
    nh = np.empty(256, np.float32)
    for i in range(256):
        nh[i] = F32(data[i]) / total
    P1 = np.empty(256, np.float32)
    P2 = np.empty(256, np.float32)
    P1[0] = nh[0]
    P2[0] = F32(1.0) - P1[0]
    for i in range(1, 256):
        P1[i] = P1[i - 1] + nh[i]
        P2[i] = F32(1.0) - P1[i]
    first = 0
    for i in range(256):
        if not (abs(P1[i]) < _FLT_EPSILON):
            first = i
            break
    last = 255
    for i in range(255, first - 1, -1):
        if not (abs(P2[i]) < _FLT_EPSILON):
            last = i
            break
    found = -1
    max_ent = _FLT_MIN
    for it in range(first, last + 1):
        bg = F32(0.0)
        for i in range(it + 1):
            if data[i] != 0:
                bg -= (nh[i] / P1[it]) * math.log(nh[i] / P1[it])
        ob = F32(0.0)
        for i in range(it + 1, 256):
            if data[i] != 0:
                ob -= (nh[i] / P2[it]) * math.log(nh[i] / P2[it])
        tot = bg + ob
        if max_ent < tot:
            max_ent = tot
            found = it
    return found


@njit(cache=True, error_model="numpy")
def _renyi_threshold(data):
    total = 0.0
    for i in range(256):
        total += F64(data[i])
    nh = np.empty(256, np.float64)
    for i in range(256):
        nh[i] = F64(data[i]) / total
    P1 = np.empty(256, np.float64)
    P2 = np.empty(256, np.float64)
    P1[0] = nh[0]
    P2[0] = 1.0 - P1[0]
    for i in range(1, 256):
        P1[i] = P1[i - 1] + nh[i]
        P2[i] = 1.0 - P1[i]
    first = 0
    for i in range(256):
        if not (abs(P1[i]) < _DBL_EPSILON):
            first = i
            break
    last = 255
    for i in range(255, first - 1, -1):
        if not (abs(P2[i]) < _DBL_EPSILON):
            last = i
            break
    # alpha = 1 (maximum entropy)
    thr = 0
    max_ent = 0.0
    for it in range(first, last + 1):
        bg = 0.0
        for i in range(it + 1):
            if data[i] != 0:
                bg -= (nh[i] / P1[it]) * math.log(nh[i] / P1[it])
        ob = 0.0
        for i in range(it + 1, 256):
            if data[i] != 0:
                ob -= (nh[i] / P2[it]) * math.log(nh[i] / P2[it])
        tot = bg + ob
        if max_ent < tot:
            max_ent = tot
            thr = it
    t2 = thr
    # alpha = 0.5
    thr = 0
    max_ent = 0.0
    term = 1.0 / (1.0 - 0.5)
    for it in range(first, last + 1):
        bg = 0.0
        for i in range(it + 1):
            bg += math.sqrt(nh[i] / P1[it])
        ob = 0.0
        for i in range(it + 1, 256):
            ob += math.sqrt(nh[i] / P2[it])
        tot = term * (math.log(bg * ob) if (bg * ob) > 0.0 else 0.0)
        if tot > max_ent:
            max_ent = tot
            thr = it
    t1 = thr
    # alpha = 2
    thr = 0
    max_ent = 0.0
    term = 1.0 / (1.0 - 2.0)
    for it in range(first, last + 1):
        bg = 0.0
        for i in range(it + 1):
            bg += (nh[i] * nh[i]) / (P1[it] * P1[it])
        ob = 0.0
        for i in range(it + 1, 256):
            ob += (nh[i] * nh[i]) / (P2[it] * P2[it])
        tot = term * (math.log(bg * ob) if (bg * ob) > 0.0 else 0.0)
        if tot > max_ent:
            max_ent = tot
            thr = it
    t3 = thr
    if t2 < t1:
        t1, t2 = t2, t1
    if t3 < t2:
        t2, t3 = t3, t2
    if t2 < t1:
        t1, t2 = t2, t1
    if abs(t1 - t2) <= 5:
        if abs(t2 - t3) <= 5:
            b1, b2, b3 = 1, 2, 1
        else:
            b1, b2, b3 = 0, 1, 3
    else:
        if abs(t2 - t3) <= 5:
            b1, b2, b3 = 3, 1, 0
        else:
            b1, b2, b3 = 1, 2, 1
    omega = P1[t3] - P1[t1]
    v = (t1 * (P1[t1] + 0.25 * omega * b1) + 0.25 * t2 * omega * b2
         + t3 * (P2[t3] + 0.25 * omega * b3))
    return _f2i(v)


def find_threshold_based_on_entropy_maximization(image: np.ndarray) -> int:
    """Kapur-Sahoo-Wong maximum entropy threshold (``FindThresholdBasedOnEntropyMaximization``).

    Original quirk: the first 256 pixel values are used as the histogram.

    Args:
        image: uint8 gray image (H, W).

    Returns:
        The threshold (-1 if no entropy exceeds FLT_MIN).
    """
    return int(_kapur_threshold(_first256(as_gray(image))))


def find_threshold_based_on_renyi_entropy(image: np.ndarray) -> int:
    """Renyi entropy threshold (``FindThresholdBasedOnRenyiEntropy``).

    Original quirk: the first 256 pixel values are used as the histogram.

    Args:
        image: uint8 gray image (H, W).

    Returns:
        The threshold.
    """
    return int(_renyi_threshold(_first256(as_gray(image))))


def run_kapur(image: np.ndarray, config: ImageBinarizationConfig | None = None) -> np.ndarray:
    """Kapur entropy binarization (``RunKapur``).

    Args:
        image: uint8 gray image (H, W).
        config: ``KAPUR_ENTROPY_METHOD`` (1 maximum entropy, otherwise Renyi).

    Returns:
        uint8 binary image (H, W).
    """
    c = _cfg(config)
    img = as_gray(image)
    if c.KAPUR_ENTROPY_METHOD == 1:
        t = find_threshold_based_on_entropy_maximization(img)
    else:
        t = find_threshold_based_on_renyi_entropy(img)
    return _binarize_gt(img, t)


# -------------------------------------------------------------------------------- Anjos
def _get_total(start, end, hist):
    return int(hist[start:end].sum()) if end > start else 0


def _bh_threshold(hist, r_min):
    """``GetBHThresholdingValues`` (balanced histogram thresholding)."""
    i_s = next((i for i in range(256) if hist[i] >= r_min), -1)
    i_e = next((i for i in range(255, -1, -1) if hist[i] >= r_min), -1)
    if i_s == i_e or i_s == -1 or i_e == -1:
        return 0
    i_m = int((i_s + i_e) / F32(2.0))
    w_l = _get_total(i_s, i_m + 1, hist)
    w_r = _get_total(i_m + 1, i_e + 1, hist)
    flag_l = flag_r = False
    while i_s <= i_e - 5:
        if w_r > w_l:
            flag_r = True
            w_r -= int(hist[i_e])
            i_e -= 1
            if (i_s + i_e) // 2 < i_m:
                w_r += int(hist[i_m])
                w_l -= int(hist[i_m])
                i_m -= 1
        else:
            flag_l = True
            w_l -= int(hist[i_s])
            i_s += 1
            if (i_s + i_e) // 2 > i_m:
                w_l += int(hist[i_m + 1])
                w_r -= int(hist[i_m + 1])
                i_m += 1
    if not (flag_l and flag_r):
        return int((i_s + i_e) / 2.0)
    return i_m


def run_anjos(image: np.ndarray) -> np.ndarray:
    """Anjos-Shahbazkia balanced histogram thresholding (``RunAnjos``).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 binary image (H, W).
    """
    img = as_gray(image)
    hist = _hist_counts(img)
    tallest = int(hist.max())
    t = _bh_threshold(hist, int(F32(0.02) * F32(tallest)))
    return _binarize_gt(img, t)


# ------------------------------------------------------------------------------ Prewitt
@njit(cache=True, error_model="numpy")
def _bimodal(y):
    modes = 0
    for k in range(1, 255):
        if y[k - 1] < y[k] and y[k + 1] < y[k]:
            modes += 1
            if modes > 2:
                return False
    return modes == 2


@njit(cache=True, error_model="numpy")
def _intermodes_threshold(data, iter_num):
    h = np.empty(256, np.float32)
    for i in range(256):
        h[i] = F32(data[i])
    three = F32(3.0)
    it = 0
    while not _bimodal(h):
        for i in range(1, 255):  # in place: uses the already smoothed h[i-1]
            h[i] = (h[i - 1] + h[i] + h[i + 1]) / three
        h[0] = (h[0] + h[1]) / three
        h[255] = (h[254] + h[255]) / three
        it += 1
        if it > iter_num:
            return -1
    tt = 0
    for i in range(1, 255):
        if h[i - 1] < h[i] and h[i + 1] < h[i]:
            tt += i
    return int(math.floor(tt / 2.0))


def find_threshold_based_on_intermodes(image: np.ndarray, config: ImageBinarizationConfig | None = None) -> int:
    """Prewitt-Mendelsohn intermodes threshold (``FindThresholdBasedOnIntermodes``).

    Original quirk: the first 256 pixel values are used as the histogram. When the
    histogram is not bimodal after ``ITER_NUM`` smoothings the original prints a message
    and returns -1.

    Args:
        image: uint8 gray image (H, W).
        config: ``ITER_NUM``.

    Returns:
        The threshold (-1 if not found).
    """
    c = _cfg(config)
    return int(_intermodes_threshold(_first256(as_gray(image)), int(c.ITER_NUM)))


def run_prewitt(image: np.ndarray, config: ImageBinarizationConfig | None = None) -> np.ndarray:
    """Prewitt-Mendelsohn intermodes binarization (``RunPrewitt``).

    Args:
        image: uint8 gray image (H, W).
        config: ``ITER_NUM``.

    Returns:
        uint8 binary image (H, W).
    """
    img = as_gray(image)
    return _binarize_gt(img, find_threshold_based_on_intermodes(img, config))


# ------------------------------------------------------------------------------ Glasbey
@njit(cache=True, error_model="numpy")
def _mean_threshold(data):
    tot = F32(0.0)
    s = F32(0.0)
    for i in range(256):
        tot += F32(data[i])
        s += F32(i) * F32(data[i])
    return _f2i(math.floor(s / tot))


def find_threshold_based_on_mean(image: np.ndarray) -> int:
    """Glasbey mean threshold (``FindThresholdBasedOnMean``).

    Original quirk: the first 256 pixel values are used as the histogram.

    Args:
        image: uint8 gray image (H, W).

    Returns:
        The threshold.
    """
    return int(_mean_threshold(_first256(as_gray(image))))


def run_glasbey(image: np.ndarray) -> np.ndarray:
    """Glasbey mean binarization (``RunGlasbey``).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 binary image (H, W).
    """
    img = as_gray(image)
    return _binarize_gt(img, find_threshold_based_on_mean(img))


# -------------------------------------------------------------------------------- Doyle
def find_threshold_based_on_ptile(image: np.ndarray, config: ImageBinarizationConfig | None = None) -> int:
    """Doyle p-tile threshold (``FindThresholdBasedOnPtile``).

    Args:
        image: uint8 gray image (H, W).
        config: ``BACKGROUND_PERCENTAGE``.

    Returns:
        First bin whose cumulative count reaches the percentage (-1 if none).
    """
    c = _cfg(config)
    img = as_gray(image)
    m = int((F32(c.BACKGROUND_PERCENTAGE) / F32(100.0)) * F32(img.size))
    cum = np.cumsum(_hist_counts(img))
    idx = np.nonzero(cum >= m)[0]
    return int(idx[0]) if idx.size else -1


def run_doyle(image: np.ndarray, config: ImageBinarizationConfig | None = None) -> np.ndarray:
    """Doyle p-tile binarization (``RunDoyle``).

    Args:
        image: uint8 gray image (H, W).
        config: ``BACKGROUND_PERCENTAGE``.

    Returns:
        uint8 binary image (H, W).
    """
    img = as_gray(image)
    return _binarize_gt(img, find_threshold_based_on_ptile(img, config))


# --------------------------------------------------------------------------------- Zack
def _triangle_threshold(data):
    h = [int(v) for v in data]
    mn = next((i for i in range(256) if h[i] > 0), 0)
    if mn > 0:
        mn -= 1
    mn2 = next((i for i in range(255, 0, -1) if h[i] > 0), 0)
    if mn2 < 255:
        mn2 += 1
    mx = 0
    dmax = 0
    for i in range(256):
        if h[i] > dmax:
            mx = i
            dmax = h[i]
    inverted = False
    if (mx - mn) < (mn2 - mx):
        inverted = True
        h.reverse()
        mn = 255 - mn2
        mx = 255 - mx
    if mn == mx:
        # Unreachable for any data (mn2 > mx); the original would also leave the first
        # 256 pixels reversed here.
        return mn
    nx = float(h[mx])
    ny = float(mn - mx)
    d = math.sqrt(nx * nx + ny * ny)
    nx /= d
    ny /= d
    d = nx * mn + ny * h[mn]
    split = mn
    split_dist = 0.0
    for i in range(mn + 1, mx + 1):
        nd = nx * i + ny * h[i] - d
        if nd > split_dist:
            split = i
            split_dist = nd
    split -= 1
    return 255 - split if inverted else split


def find_threshold_based_on_triangle(image: np.ndarray) -> int:
    """Zack triangle threshold (``FindThresholdBasedOnTriangle``).

    Original quirk: the first 256 pixel values are used as the histogram (the original
    reverses them in place and restores them afterwards).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        The threshold.
    """
    return int(_triangle_threshold(_first256(as_gray(image))))


def run_zack(image: np.ndarray) -> np.ndarray:
    """Zack triangle binarization (``RunZack``).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 binary image (H, W).
    """
    img = as_gray(image)
    return _binarize_gt(img, find_threshold_based_on_triangle(img))


# ----------------------------------------------------------------------------- Shanbhag
@njit(cache=True, error_model="numpy")
def _shanbhag_threshold(data):
    total = 0.0
    for i in range(256):
        total += F64(data[i])
    nh = np.empty(256, np.float64)
    for i in range(256):
        nh[i] = F64(data[i]) / total
    P1 = np.empty(256, np.float64)
    P2 = np.empty(256, np.float64)
    P1[0] = nh[0]
    P2[0] = 1.0 - P1[0]
    for i in range(1, 256):
        P1[i] = P1[i - 1] + nh[i]
        P2[i] = 1.0 - P1[i]
    first = 0
    for i in range(256):
        if not (abs(P1[i]) < _DBL_EPSILON):
            first = i
            break
    last = 255
    for i in range(255, first - 1, -1):
        if not (abs(P2[i]) < _DBL_EPSILON):
            last = i
            break
    thr = -1
    min_ent = _DBL_MAX
    for it in range(first, last + 1):
        bg = 0.0
        term = 0.5 / P1[it]
        for i in range(1, it + 1):
            bg -= nh[i] * math.log(1.0 - term * P1[i - 1])
        bg *= term
        ob = 0.0
        term = 0.5 / P2[it]
        for i in range(it + 1, 256):
            ob -= nh[i] * math.log(1.0 - term * P2[i])
        ob *= term
        tot = abs(bg - ob)
        if tot < min_ent:
            min_ent = tot
            thr = it
    return thr


def find_threshold_based_on_entropy_information(image: np.ndarray) -> int:
    """Shanbhag information-measure threshold (``FindThresholdBasedOnEntropyInformation``).

    Original quirk: the first 256 pixel values are used as the histogram.

    Args:
        image: uint8 gray image (H, W).

    Returns:
        The threshold.
    """
    return int(_shanbhag_threshold(_first256(as_gray(image))))


def run_shanbhag(image: np.ndarray) -> np.ndarray:
    """Shanbhag binarization (``RunShanbhag``).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 binary image (H, W).
    """
    img = as_gray(image)
    return _binarize_gt(img, find_threshold_based_on_entropy_information(img))


# ======================================================================= 3. hysteresis
@njit(cache=True, error_model="numpy")
def _k_hysteresis(src, low, high):
    h, w = src.shape
    out = np.zeros((h, w), np.uint8)
    for i in range(h):
        for j in range(w):
            out[i, j] = 255 if np.int64(src[i, j]) > high else 0
    while True:
        grown = 0
        for i in range(h):
            for j in range(w):
                if np.int64(src[i, j]) > low and out[i, j] == 0:
                    # Original quirk: only up, up-left, right and down-right neighbors.
                    if ((i > 0 and out[i - 1, j] > 0)
                            or (i > 0 and j > 0 and out[i - 1, j - 1] > 0)
                            or (j < w - 1 and out[i, j + 1] > 0)
                            or (i < h - 1 and j < w - 1 and out[i + 1, j + 1] > 0)):
                        out[i, j] = 255
                        grown += 1
        if grown == 0:
            break
    return out


def run_hysteresis_thresholding(image: np.ndarray, config: ImageBinarizationConfig | None = None) -> np.ndarray:
    """Hysteresis thresholding (``RunHysteresisThresholding``).

    Pixels above ``HIGH_THRESHOLD_INTENSITY`` are seeds; pixels above
    ``LOW_THRESHOLD_INTENSITY`` are added while they touch an object pixel (raster-order
    in-place passes until nothing changes).

    Args:
        image: uint8 gray image (H, W).
        config: ``LOW_THRESHOLD_INTENSITY``, ``HIGH_THRESHOLD_INTENSITY``.

    Returns:
        uint8 binary image (H, W).
    """
    c = _cfg(config)
    return _k_hysteresis(as_gray(image), int(c.LOW_THRESHOLD_INTENSITY), int(c.HIGH_THRESHOLD_INTENSITY))


# ============================================================================ 4. Savakis
@njit(cache=True, error_model="numpy")
def _k_savakis(src, win, gthr):
    # Integer window sums/counts are order independent: computed separably.
    h, w = src.shape
    half = win // 2
    dst = np.zeros((h, w), np.uint8)
    cbs = np.empty(w, np.int64)
    cbn = np.empty(w, np.int64)
    cfs = np.empty(w, np.int64)
    cfn = np.empty(w, np.int64)
    for r in range(half, h - half):
        r0 = r - half
        for c in range(w):
            bs = 0
            bn = 0
            fs = 0
            fn = 0
            for wr in range(r0, r0 + win):
                g = np.int64(src[wr, c])
                if g <= gthr:
                    bs += g
                    bn += 1
                else:
                    fs += g
                    fn += 1
            cbs[c] = bs
            cbn[c] = bn
            cfs[c] = fs
            cfn[c] = fn
        for c in range(half, w - half):
            bs = 0
            bn = 0
            fs = 0
            fn = 0
            for wc in range(c - half, c - half + win):
                bs += cbs[wc]
                bn += cbn[wc]
                fs += cfs[wc]
                fn += cfn[wc]
            bm = F32(0.0) if bn == 0 else F32(I32(bs)) / F32(bn)
            fm = F32(0.0) if fn == 0 else F32(I32(fs)) / F32(fn)
            lt = _f2i(0.5 * F64(bm + fm))
            dst[r, c] = OBJECT if np.int64(src[r, c]) > lt else BACKGROUND
    return dst


def run_thresholding_using_savakis(image: np.ndarray, window_size: int,
                                   global_thresholding_types: Literal[1, 2, 3, 4, 5, 6, 7, 8]) -> np.ndarray:
    """Savakis adaptive thresholding (``RunThresholdingUsingSavakis``).

    A global threshold splits each window into background and foreground; the pixel is
    compared with the mean of the two class means. Border pixels stay 0.

    Args:
        image: uint8 gray image (H, W).
        window_size: Window size (odd).
        global_thresholding_types: Global threshold: 1 Otsu, 2 Kittler, 3 Ridler,
            4 Tsai, 5 Huang, 6 Li, 7 Yen, 8 Kapur (maximum entropy).

    Returns:
        uint8 binary image (H, W).

    Raises:
        ValueError: For another method number (the original then uses an uninitialized
            threshold).
    """
    img = as_gray(image)
    finders = {
        1: find_threshold_based_on_gray_level_histogram,
        2: find_threshold_based_on_minimum_error,
        3: find_threshold_based_on_iterative_selection,
        4: find_threshold_based_on_moment_preserving,
        5: find_threshold_based_on_fuzzy_measure_minimization,
        6: find_threshold_based_on_minimum_cross_entropy,
        7: find_threshold_based_on_maximum_entropy_correlation,
        8: find_threshold_based_on_entropy_maximization,
    }
    if global_thresholding_types not in finders:
        raise ValueError("global_thresholding_types must be 1..8 (the original uses an uninitialized threshold)")
    return _k_savakis(img, int(window_size), int(finders[global_thresholding_types](img)))


# ======================================================================== modified Otsu
def run_modified_otsu_thresholding(image: np.ndarray) -> np.ndarray:
    """Modified Otsu (``RunModifiedOtsuThresholding``): threshold ``(T + 255) / 2``.

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 binary image (H, W).
    """
    img = as_gray(image)
    t = find_threshold_based_on_gray_level_histogram(img)
    return _binarize_gt(img, int(((t + 255) // 2) + 0.5))


# ===================================================================== local block mean
@njit(cache=True, error_model="numpy")
def _k_local_block_mean(src, bs):
    rows, cols = src.shape
    cen = (bs + 1) // 2
    n = np.int32(bs * bs)
    dst = np.zeros((rows, cols), np.uint8)
    vs = np.empty(cols, np.int32)
    hs = np.empty(cols, np.int32)
    for row in range(rows - bs):
        # Integer window sums (order independent): column sums, then row sums.
        for c in range(cols):
            vs[c] = src[row, c]
        for y in range(1, bs):
            for c in range(cols):
                vs[c] += src[row + y, c]
        for col in range(cols - bs):
            hs[col] = vs[col]
        for x in range(1, bs):
            for col in range(cols - bs):
                hs[col] += vs[col + x]
        r = row + cen
        for col in range(cols - bs):
            # src > mask / n (C int division, mask >= 0)  <=>  mask < src * n
            dst[r, col + cen] = OBJECT if hs[col] < np.int32(src[r, col + cen]) * n else BACKGROUND
    return dst


def run_thresholding_based_local_block_mean(image: np.ndarray, config: ImageBinarizationConfig | None = None) -> np.ndarray:
    """Local block mean thresholding (``RunThresholdingBasedLocalBlockMean``).

    Original quirk: the mean of the ``BLOCK_SIZE`` window starting at (row, col) is
    compared with and written to pixel (row + cen, col + cen), ``cen = (BLOCK_SIZE+1)/2``
    (for odd sizes one past the window center); rows/columns ``< rows - BLOCK_SIZE``
    only. ``BLOCK_SIZE`` defaults to 2, the macro's effective value in the build.

    Args:
        image: uint8 gray image (H, W).
        config: ``BLOCK_SIZE``.

    Returns:
        uint8 binary image (H, W).
    """
    c = _cfg(config)
    return _k_local_block_mean(as_gray(image), int(c.BLOCK_SIZE))


# ======================================================================== local mean
@njit(cache=True, error_model="numpy")
def _k_local_mean(src, log_w, log_h, inverse):
    h, w = src.shape
    win_w = 1 << log_w
    win_h = 1 << log_h
    out = np.empty((h, w), np.uint8)
    cs = np.empty(w, np.int64)
    for x in range(w):
        g = np.int64(src[0, x])
        cs[x] = (g << (log_h - 1)) + g
    for y in range(1, win_h >> 1):
        yy = min(y, h - 1)
        for x in range(w):
            cs[x] += src[yy, x]
    shift = log_w + log_h
    for y in range(h):
        m = (cs[0] << (log_w - 1)) + cs[0]
        for x in range(1, win_w >> 1):
            m += cs[min(x, w - 1)]
        for x in range(w):
            g = np.int64(src[y, x])
            out[y, x] = 255 if ((g + 3) << shift) < m else 0
            if x + 1 < w:
                x0 = max(0, x - (win_w >> 1))
                x1 = min(x + (win_w >> 1), w - 1)
                m += cs[x1] - cs[x0]
        if y + 1 < h:
            y0 = max(0, y - (win_h >> 1))
            y1 = min(y + (win_h >> 1), h - 1)
            for x in range(w):
                cs[x] -= src[y0, x]
                cs[x] += src[y1, x]
    if inverse == 1:
        for y in range(h):
            for x in range(w):
                out[y, x] = BACKGROUND if out[y, x] == OBJECT else OBJECT
    return out


def run_thresholding_using_local_mean(image: np.ndarray, use_inverse: Literal[0, 1] = 0) -> np.ndarray:
    """Local mean comparison (``RunThresholdingUsingLocalMean``, zbar QR binarizer).

    A pixel is 255 when it is darker than the window mean minus 3 (window ``2**k``
    of about 1/8 of the image side, 16..128). The unsigned C arithmetic never wraps for
    8-bit inputs, so int64 is used.

    Args:
        image: uint8 gray image (H, W), at most 720 pixels wide.
        use_inverse: 1 inverts the result.

    Returns:
        uint8 binary image (H, W).

    Raises:
        ValueError: If the width exceeds the original's 720-entry column-sum buffer.
    """
    img = as_gray(image)
    h, w = img.shape
    if w > _VIDEO_WIDTH:
        raise ValueError(f"run_thresholding_using_local_mean: width {w} exceeds the original's {_VIDEO_WIDTH}-column buffer")
    log_w = 4
    while log_w < 8 and (1 << log_w) < ((w + 7) >> 3):
        log_w += 1
    log_h = 4
    while log_h < 8 and (1 << log_h) < ((h + 7) >> 3):
        log_h += 1
    return _k_local_mean(img, log_w, log_h, int(use_inverse))
