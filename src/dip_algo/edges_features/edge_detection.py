"""Edge detectors (port of ``EdgeDetection``).

License notes (one line per origin):

* :func:`run_classic_edge_detectors`: derived from IPOL "A Review of Classic Edge Detectors"
  (art/2015/35, Haldo Spontón and Juan Cardelino, ``classic_edge_detectors.c``), GPL-3.0-or-later.
* :func:`run_adaptive_edge_detection`: derived from Dan Parnham's adaptive threshold edge
  detection (teadriven blog, github.com/parnham/plugins), GPL-3.0.

This module is self-contained (no other dip_algo module imports it; tests in
``tests/test_edge_detection.py``, goldens in ``tests/golden/edge_detection/``) so that it
can be handled separately. Some cases of the original are not included for licensing
reasons.

Entry points (driver cases ``EDGE_DETECTION:<N>``; every function takes the uint8 gray
plane (H, W) and returns new uint8 arrays of the same shape):

* 4 :func:`run_nevatia_edge_detection`, 6 :func:`run_dog_edge_detection`,
  7 :func:`run_gradient_edge_detection`, 8 :func:`run_prewitt_edge_detection`,
  9 :func:`run_roberts_edge_detection`, 13 :func:`run_frei_chen_edge_detection`,
  14 :func:`run_scharr_edge_detection`, 15 :func:`run_compass_edge_detection`,
  16 :func:`run_range_edge_detection`, 17 :func:`run_homogeneity_edge_detection`,
  18 :func:`run_difference_edge_detection`, 19 :func:`run_line_edge_detection`,
  23 :func:`run_horizontal_and_vertical_gradient_detection`,
  26 :func:`run_classic_edge_detectors`, 27 :func:`run_adaptive_edge_detection`,
  33 :func:`run_edge_detection_using_fast_dog`, 34 :func:`run_45_diagonal_sobel_edge_detection`,
  35 :func:`run_135_diagonal_sobel_edge_detection`,
  36 :func:`run_45_and_135_diagonal_sobel_edge_detection`,
  37 :func:`make_normalized_diagonal_sobel_edge_map`,
  38 :func:`make_normalized_45_and_135_sobel_edge_map`, 42 :func:`detect_gradient_two_methods`.
* Sobel family: 20 :func:`make_normalized_sobel_edge_map`,
  21 :func:`make_normalized_horizontal_and_vertical_sobel_edge_map`,
  22 :func:`make_horizontal_and_vertical_sobel_edge_map`,
  41 :func:`show_gradient_magnitude_and_histogram_bins`,
  43 :func:`only_vertical_and_horizontal_enhanced_sobel_edge_detection`,
  44 :func:`pure_vertical_sobel_edge_detection`, 45 :func:`pure_horizontal_sobel_edge_detection`,
  46 :func:`pure_vertical_sobel_edge_detection1`, 47 :func:`pure_horizontal_sobel_edge_detection1`.

Conversion: every per-pixel loop is a Numba kernel mirroring the C loop and its
floating-point precision and operation order (``float`` -> float32, ``double`` ->
float64, no fastmath; kernels that divide use ``error_model="numpy"``, IEEE division as in
C). The DoG and classic-detector kernel tables are computed with Python ``math.exp`` /
``math.sqrt`` (the same libm as the original). The original calls no OpenCV processing
function, so no cv2 is used. Code-shape changes that keep every value identical: the
range detector takes ``max - min`` of the mask instead of quick-sorting it and reading
both ends (exact integer reduction); ``Convolution2D`` of the classic detectors
fills each output pixel row by row instead of column by column (every output pixel is
computed independently with the original tap order); the difference operator computes
interior rows (where all four bound tests pass) in a branch-free row loop (same integer
maximum); the DoG detector skips the out-of-image test for rows whose taps are all inside
the image (same sums in the same order) and omits the original's second loop, which can
never change a pixel (it tests ``unsigned char < -DOG_THRESHOLD``).

Conversions of floats to integers follow the reference build (GCC, x86-64):
``(unsigned char)`` / ``(int)`` use a 32-bit ``cvttss2si``/``cvttsd2si`` (NaN and
out-of-range -> ``INT_MIN``, low byte 0) and the ``(unsigned)`` cast of ``SAT_UCHAR`` a
64-bit one (low 32 bits).

Output pixels the original never writes keep the zero-initialized destination buffer (0
here): the one-pixel border of the 3x3 detectors, the two-pixel border of Nevatia-Babu
(which normalizes over the whole frame: its border reads the zeroed work buffer), the
first ``DOG_SIZE // 2`` rows/columns of the DoG detector, and the last 3 rows/columns
(compass) or ``MASK_HEIGHT``/``MASK_WIDTH`` rows/columns (range), whose results are
anchored at the top-left corner of the mask.

Original behavior reproduced on purpose (marked "Original quirk" in the code):

* DoG kernel: the exponent is ``-(i*i*j*j)`` (product instead of ``i*i + j*j``), the sum
  is converted to ``unsigned char`` without saturation (low byte of the truncated value),
  and no threshold is applied (the zero-crossing test compares an ``unsigned char`` with
  ``-DOG_THRESHOLD``).
* Homogeneity detector: the column bound tests ``x + i`` instead of ``x + j``, so the
  first/last column reads the neighboring row's last/first pixel (and, at the image's first
  and last pixel, one byte outside the image, see below).
* Normalized maps (Nevatia-Babu, 20, 21, 37, 38): the min/max search uses ``if (v >= max) ... else
  if (v < min)``, so the first value only updates the maximum; 21 and 38 divide by
  ``max - min`` without the zero test of 20 and 37 (``inf``/NaN -> 0).
* Classic detectors: the last Haralick mask has ``5540`` where the symmetric value is
  ``-5540``; the original frees the Marr-Hildreth (LoG) result twice instead of the
  Haralick result (no effect on the outputs).
* Adaptive detector: the original writes its upscaled threshold image into the caller's
  input buffer; this port works on a copy (see "Differences").

Differences from the original (intentional):

* Out-of-image reads are defined as 0: the DoG detector reads up to
  ``DOG_SIZE // 2`` rows past the end of the image for its last output rows, and the
  homogeneity detector reads the byte before the first and the byte after the last pixel
  (heap contents in the original). A harness override runs the original on a copy of the
  image surrounded by zeros; the port matches that output exactly.
* The never-written borders of the float work maps of 20, 21, 37 and 38 (``malloc``, read when the
  whole frame is normalized) are defined as 0; the one-pixel border band of those outputs
  is not compared by the tests.
* :func:`run_adaptive_edge_detection` does not overwrite its input (outputs are returned,
  arguments are not written).
* Conditions under which the original asserts, overflows its fixed 720x480 work buffers or
  reads/writes outside its buffers raise ``ValueError``: more than 720 * 480 pixels for
  Nevatia-Babu and the fast DoG, images smaller than ``kernel size - 1`` for the classic
  detectors with reflection padding, the sizes listed in
  :func:`run_adaptive_edge_detection`, ``COMPASS_TYPE`` / ``LINE_DEGREE_TYPE`` / ``method``
  outside the asserted ranges, and even or non-positive kernel sizes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numba import njit

from .._c import as_gray

F32 = np.float32
# AlgoSetting.h: VIDEO_WIDTH x VIDEO_HEIGHT, the size of the constructor's work buffers.
_VIDEO_WIDTH, _VIDEO_HEIGHT = 720, 480
_DOG_PI = 3.141592                   # EdgeDetectionConfig.h DOG_PI


@dataclass
class EdgeDetectionConfig:
    """Parameters of ``EdgeDetectionConfig.h`` and tunable local constants used by the
    ported functions. Only the defaults are verified against the original.

    Attributes:
        DOG_THRESHOLD: Zero-crossing threshold of the DoG detector (from code). Has no
            effect: the original compares ``unsigned char`` pixels with ``-DOG_THRESHOLD``
            (from code).
        DOG_SIGMA_1: Sigma of the first Gaussian of the DoG kernel (from code).
        DOG_SIGMA_2: Sigma of the second Gaussian of the DoG kernel (from code).
        DOG_SIZE: Size of the square DoG kernel (from code). Positive odd (an even size
            writes past the original's kernel array).
        COMPASS_TYPE: Compass mask set (header comment: 1 Prewitt, 2 Kirsch, 3 Robinson
            3-level, 4 Robinson 5-level).
        MASK_WIDTH: Width of the range detector's window (header comment: sets the
            range of the detector). >= 1.
        MASK_HEIGHT: Height of the range detector's window (header comment). >= 1.
        LINE_DEGREE_TYPE: Direction of the line detector (header comment: 1 0 degrees,
            2 45 degrees, 3 90 degrees, 4 135 degrees).
        CLASSIC_PADDING_METHOD: Boundary handling of the classic detectors'
            convolutions: 0 zero padding, 1 reflection (function-local constant, from
            code). With 1 the image must be at least ``kernel size - 1`` pixels in both
            dimensions.
        CLASSIC_THRESHOLD: Threshold of the Roberts / Prewitt / Sobel detectors as a
            fraction of the maximum gradient magnitude (function-local constant, from
            code).
        CLASSIC_SIGMA_G: Sigma of the Gaussian kernel of the Marr-Hildreth (Gaussian)
            detector (function-local constant; code comment "Gaussian kernel's std dev.").
        CLASSIC_KSIZE_G: Size of that Gaussian kernel (function-local constant; code
            comment "kernel size"). Positive odd.
        CLASSIC_THRESHOLD_ZC_G: Zero-crossing threshold of the Marr-Hildreth (Gaussian)
            detector as a fraction of the maximum absolute Laplacian (function-local
            constant; code comment "threshold for zero-crossing").
        CLASSIC_SIGMA_LOG: Sigma of the LoG kernel of the Marr-Hildreth (LoG) detector
            (function-local constant; code comment "Gaussian kernel's std dev.").
        CLASSIC_KSIZE_LOG: Size of the LoG kernel (function-local constant; code comment
            "kernel size"). Positive odd.
        CLASSIC_THRESHOLD_ZC_LOG: Zero-crossing threshold of the Marr-Hildreth (LoG)
            detector (function-local constant; code comment "threshold for
            zero-crossing").
        CLASSIC_RHOZERO: Threshold ``rho_0`` of the Haralick detector (function-local
            constant; code comment "threshold").
    """

    DOG_THRESHOLD: float = 5.0
    DOG_SIGMA_1: float = 1.0
    DOG_SIGMA_2: float = 3.0
    DOG_SIZE: int = 3
    COMPASS_TYPE: Literal[1, 2, 3, 4] = 1
    MASK_WIDTH: int = 3
    MASK_HEIGHT: int = 3
    LINE_DEGREE_TYPE: Literal[1, 2, 3, 4] = 1
    CLASSIC_PADDING_METHOD: Literal[0, 1] = 1
    CLASSIC_THRESHOLD: float = 0.1
    CLASSIC_SIGMA_G: float = 1.2
    CLASSIC_KSIZE_G: int = 5
    CLASSIC_THRESHOLD_ZC_G: float = 0.15
    CLASSIC_SIGMA_LOG: float = 1.2
    CLASSIC_KSIZE_LOG: int = 9
    CLASSIC_THRESHOLD_ZC_LOG: float = 0.15
    CLASSIC_RHOZERO: float = 0.4


def _cfg(config: EdgeDetectionConfig | None) -> EdgeDetectionConfig:
    return config if config is not None else EdgeDetectionConfig()


def _check_video_buffer(src: np.ndarray, what: str) -> None:
    h, w = src.shape
    if h * w > _VIDEO_WIDTH * _VIDEO_HEIGHT:
        raise ValueError(f"{what}: {w}x{h} exceeds the original's fixed {_VIDEO_WIDTH}x{_VIDEO_HEIGHT} "
                         f"work buffer (it would write past it)")


# ------------------------------------------------------------------ C conversion helpers
@njit(cache=True)
def _f2i32(x):
    """C ``(int)x`` for a float/double on x86-64 (32-bit ``cvtt``): truncation, NaN and
    out-of-range values give ``INT_MIN``."""
    if x > -2147483649.0 and x < 2147483648.0:
        return np.int64(int(x))
    return np.int64(-2147483648)


@njit(cache=True)
def _f2u8(x):
    """C ``(unsigned char)x`` of a float/double (32-bit ``cvtt``, low byte)."""
    return np.uint8(_f2i32(x) & 0xFF)


@njit(cache=True)
def _f2u32(x):
    """C ``(unsigned)x`` of a float/double (64-bit ``cvtt``, low 32 bits; NaN -> 0)."""
    if x >= -9223372036854775808.0 and x < 9223372036854775808.0:
        return np.int64(int(x)) & 0xFFFFFFFF
    return np.int64(0)


@njit(cache=True)
def _sat_f(x):
    """``SAT_UCHAR(x)`` of a float/double variable stored into ``unsigned char``."""
    if _f2u32(x) <= 255:
        return _f2u8(x)
    return np.uint8(255) if x > 0 else np.uint8(0)


@njit(cache=True)
def _sat_i(v):
    """``SAT_UCHAR(v)`` of an ``int``."""
    if v < 0:
        return np.uint8(0)
    if v > 255:
        return np.uint8(255)
    return np.uint8(v)


@njit(cache=True)
def _cmax(a, b):
    """``<windef.h>`` ``max(a, b)`` macro: ``((a) > (b)) ? (a) : (b)``."""
    return a if a > b else b


@njit(cache=True)
def _normalize_f32(edge, out, h, w, check_equal):
    """Min/max over the interior (original ``if (v >= max) ... else if (v < min)``) and
    ``SAT_UCHAR((v - min) * 255 / (max - min))`` over the whole frame."""
    min_v = F32(10000.0)
    max_v = F32(-10000.0)
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            v = edge[y, x]
            if v >= max_v:
                max_v = v
            elif v < min_v:
                min_v = v
    if check_equal and min_v == max_v:
        return
    norm = F32(F32(255.0) / F32(max_v - min_v))
    for y in range(h):
        for x in range(w):
            out[y, x] = _sat_f(F32(F32(edge[y, x] - min_v) * norm))


# ------------------------------------------------------------------ case 4 Nevatia-Babu
_NEVATIA_MASKS = np.array([
    [[-100, -100, 0, 100, 100]] * 5,
    [[-100, 32, 100, 100, 100], [-100, -78, 92, 100, 100], [-100, -100, 0, 100, 100],
     [-100, -100, -92, 78, 100], [-100, -100, -100, -32, 100]],
    [[100, 100, 100, 100, 100], [-32, 78, 100, 100, 100], [-100, -92, 0, 92, 100],
     [-100, -100, -100, -78, 32], [-100, -100, -100, -100, -100]],
    [[100] * 5, [100] * 5, [0] * 5, [-100] * 5, [-100] * 5],
    [[100, 100, 100, 100, 100], [100, 100, 100, 78, -32], [100, 92, 0, -92, -100],
     [32, -78, -100, -100, -100], [-100, -100, -100, -100, -100]],
    [[100, 100, 100, 32, -100], [100, 100, 92, -78, -100], [100, 100, 0, -100, -100],
     [100, 78, -92, -100, -100], [100, 32, -100, -100, -100]],
], dtype=np.float32)


@njit(cache=True)
def _k_nevatia(src, masks, out):
    h, w = src.shape
    temp = np.zeros((h, w), np.float32)          # mTempBuffer (zeroed by the constructor)
    acc = np.zeros(6, np.float32)
    c001 = F32(0.01)
    for y in range(2, h - 2):
        for x in range(2, w - 2):
            ret = F32(-10000.0)
            for k in range(6):
                acc[k] = F32(0.0)
            for m in range(-2, 3):
                for n in range(-2, 3):
                    var = F32(src[y + m, x + n])
                    for k in range(6):
                        acc[k] = F32(acc[k] + F32(F32(var * masks[k, m + 2, n + 2]) * c001))
            for k in range(6):
                acc[k] = F32(abs(acc[k]))
                ret = _cmax(ret, acc[k])
            temp[y, x] = ret
    min_v = F32(10000.0)
    max_v = F32(-10000.0)
    for y in range(2, h - 2):
        for x in range(2, w - 2):
            v = temp[y, x]
            if v >= max_v:
                max_v = v
            elif v < min_v:
                min_v = v
    if min_v == max_v:
        return
    norm = F32(F32(255.0) / F32(max_v - min_v))
    for y in range(h):
        for x in range(w):
            out[y, x] = _sat_f(F32(F32(temp[y, x] - min_v) * norm))


def run_nevatia_edge_detection(image: np.ndarray) -> np.ndarray:
    """Nevatia-Babu edge detector (``RunNevatiaEdgeDetection``, case 4).

    Maximum absolute response of six 5x5 directional masks (0..150 degrees, coefficients
    scaled by 0.01, C ``float``), normalized to 0..255 by the interior minimum/maximum.

    Args:
        image: uint8 gray image (H, W), at most 720 * 480 pixels (fixed work buffer).

    Returns:
        uint8 (H, W) edge magnitude; all zero when the interior is constant.
    """
    src = as_gray(image)
    _check_video_buffer(src, "run_nevatia_edge_detection")
    out = np.zeros(src.shape, np.uint8)
    _k_nevatia(src, _NEVATIA_MASKS, out)
    return out


# ------------------------------------------------------------------ case 6 DoG
def _dog_kernel(sigma1: float, sigma2: float, size: int) -> np.ndarray:
    """``MakeDoGKernel`` in C ``double`` (``mask[i + margin][j + margin]``)."""
    margin = size // 2
    mask = np.zeros((size, size), np.float64)
    mean = 0.0
    for i in range(-margin, margin + 1):
        for j in range(-margin, margin + 1):
            # Original quirk: the exponent is -(i*i*j*j), not -(i*i + j*j).
            a = math.exp(-(i * i * j * j) / (2.0 * sigma1 * sigma1)) / (math.sqrt(2 * _DOG_PI) * sigma1)
            b = math.exp(-(i * i * j * j) / (2.0 * sigma2 * sigma2)) / (math.sqrt(2 * _DOG_PI) * sigma2)
            mask[i + margin, j + margin] = a - b
            mean += a - b
    mean /= size * size
    for i in range(size):
        for j in range(size):
            mask[i, j] -= mean
    return mask


@njit(cache=True)
def _k_dog(flat, h, w, mask, size, out):
    n = flat.shape[0]
    margin = size // 2
    for i in range(margin, h):
        # Rows whose taps all lie inside the image take the unchecked path (same sums).
        inside = (i + size - 1 - margin) * w + (w - 1 + size - 1 - margin) < n
        for j in range(margin, w):
            s = 0.0
            base = (i - margin) * w + (j - margin)
            if inside:
                for x in range(size):
                    for y in range(size):
                        s += np.float64(flat[base + y * w + x]) * mask[x, y]
            else:
                for x in range(size):
                    for y in range(size):
                        idx = base + y * w + x
                        # The last rows read past the image: defined as 0 (heap in the original).
                        v = flat[idx] if idx < n else 0
                        s += np.float64(v) * mask[x, y]
            out[i, j] = _f2u8(s)                 # Original quirk: no saturation


def run_dog_edge_detection(image: np.ndarray, config: EdgeDetectionConfig | None = None) -> np.ndarray:
    """Difference-of-Gaussian edge detector (``RunDoGEdgeDetection`` + ``MakeDoGKernel``, case 6).

    Correlates the image with a zero-mean ``DOG_SIZE`` x ``DOG_SIZE`` DoG kernel (C
    ``double``) for every pixel from ``DOG_SIZE // 2`` to the last row/column and stores
    the low byte of the truncated sum (see the module docstring for the original's
    kernel exponent and for out-of-image reads).

    Args:
        image: uint8 gray image (H, W).
        config: ``DOG_SIGMA_1``, ``DOG_SIGMA_2``, ``DOG_SIZE`` (positive odd).

    Returns:
        uint8 (H, W).
    """
    cfg = _cfg(config)
    src = as_gray(image)
    size = int(cfg.DOG_SIZE)
    if size < 1 or size % 2 == 0:
        raise ValueError(f"DOG_SIZE must be positive odd, got {size}")
    mask = _dog_kernel(float(cfg.DOG_SIGMA_1), float(cfg.DOG_SIGMA_2), size)
    h, w = src.shape
    out = np.zeros((h, w), np.uint8)
    _k_dog(src.ravel(), h, w, mask, size, out)
    return out


# ------------------------------------------------------------------ cases 7-9, 13, 14 (3x3 gradients)
@njit(cache=True)
def _k_gradient(src, out):
    h, w = src.shape
    for j in range(1, h - 1):
        for i in range(1, w - 1):
            c = np.int64(src[j, i])
            out[j, i] = _sat_i(abs(np.int64(src[j + 1, i]) - c) + abs(np.int64(src[j, i + 1]) - c))


@njit(cache=True)
def _k_prewitt(src, out):
    h, w = src.shape
    for j in range(1, h - 1):
        for i in range(1, w - 1):
            a, b, c = np.int64(src[j - 1, i - 1]), np.int64(src[j - 1, i]), np.int64(src[j - 1, i + 1])
            d, f = np.int64(src[j, i - 1]), np.int64(src[j, i + 1])
            g, k, m = np.int64(src[j + 1, i - 1]), np.int64(src[j + 1, i]), np.int64(src[j + 1, i + 1])
            hor = -a - b - c + g + k + m
            ver = -a + c - d + f - g + m
            out[j, i] = _sat_i(abs(hor) + abs(ver))


@njit(cache=True)
def _k_roberts(src, out):
    h, w = src.shape
    for j in range(1, h - 1):
        for i in range(1, w - 1):
            c = np.int64(src[j, i])
            d45 = c - np.int64(src[j - 1, i - 1])
            d135 = c - np.int64(src[j - 1, i + 1])
            out[j, i] = _sat_i(abs(d45) + abs(d135))


@njit(cache=True)
def _k_frei_chen(src, out):
    h, w = src.shape
    wt = np.sqrt(F32(2.0))
    for j in range(1, h - 1):
        for i in range(1, w - 1):
            a, b, c = F32(src[j - 1, i - 1]), F32(src[j - 1, i]), F32(src[j - 1, i + 1])
            g, k, m = F32(src[j + 1, i - 1]), F32(src[j + 1, i]), F32(src[j + 1, i + 1])
            # ((((a + w*b) + c) - g) - w*k) - m, all float
            hor = F32(F32(F32(F32(F32(a + F32(wt * b)) + c) - g) - F32(wt * k)) - m)
            # (a - c) is an int subtraction in C, then float terms
            ac = F32(np.int64(src[j - 1, i - 1]) - np.int64(src[j - 1, i + 1]))
            ver = F32(ac + F32(wt * F32(src[j, i - 1])))
            ver = F32(ver - F32(wt * F32(src[j, i + 1])))
            ver = F32(F32(ver + g) - m)
            out[j, i] = _sat_f(np.sqrt(F32(F32(hor * hor) + F32(ver * ver))))


@njit(cache=True)
def _k_scharr(src, out):
    h, w = src.shape
    for j in range(1, h - 1):
        for i in range(1, w - 1):
            a, b, c = np.int64(src[j - 1, i - 1]), np.int64(src[j - 1, i]), np.int64(src[j - 1, i + 1])
            d, f = np.int64(src[j, i - 1]), np.int64(src[j, i + 1])
            g, k, m = np.int64(src[j + 1, i - 1]), np.int64(src[j + 1, i]), np.int64(src[j + 1, i + 1])
            hor = 3 * a + 10 * b + 3 * c - 3 * g - 10 * k - 3 * m
            ver = 3 * a - 3 * c + 10 * d - 10 * f + 3 * g - 3 * m
            out[j, i] = _sat_f(np.sqrt(F32(hor * hor + ver * ver)))


def _run3x3(kernel, image):
    src = as_gray(image)
    out = np.zeros(src.shape, np.uint8)
    kernel(src, out)
    return out


def run_gradient_edge_detection(image: np.ndarray) -> np.ndarray:
    """First-difference gradient (``RunGradientEdgeDetection``, case 7).

    ``|I(y+1, x) - I(y, x)| + |I(y, x+1) - I(y, x)|`` saturated, one-pixel border 0.

    Args:
        image: uint8 gray image (H, W).
    """
    return _run3x3(_k_gradient, image)


def run_prewitt_edge_detection(image: np.ndarray) -> np.ndarray:
    """Prewitt edge magnitude ``|Gy| + |Gx|`` saturated (``RunPrewittEdgeDetection``, case 8).

    Args:
        image: uint8 gray image (H, W).
    """
    return _run3x3(_k_prewitt, image)


def run_roberts_edge_detection(image: np.ndarray) -> np.ndarray:
    """Roberts cross on the upper-left / upper-right diagonals, ``|d45| + |d135|``
    saturated (``RunRobertsEdgeDetection``, case 9).

    Args:
        image: uint8 gray image (H, W).
    """
    return _run3x3(_k_roberts, image)


def run_frei_chen_edge_detection(image: np.ndarray) -> np.ndarray:
    """Frei-Chen gradient magnitude (weights ``sqrt(2)``, C ``float``), saturated
    (``RunFreiChenEdgeDetection``, case 13).

    Args:
        image: uint8 gray image (H, W).
    """
    return _run3x3(_k_frei_chen, image)


def run_scharr_edge_detection(image: np.ndarray) -> np.ndarray:
    """Scharr (3, 10, 3) gradient magnitude ``sqrtf(hor^2 + ver^2)``, saturated
    (``RunScharrEdgeDetection``, case 14).

    Args:
        image: uint8 gray image (H, W).
    """
    return _run3x3(_k_scharr, image)


# ------------------------------------------------------------------ case 15 compass
_COMPASS = np.array([
    [[[1, 1, -1], [1, -2, -1], [1, 1, -1]], [[1, -1, -1], [1, -2, -1], [1, 1, -1]],
     [[-1, -1, -1], [1, -2, 1], [1, 1, 1]], [[-1, -1, 1], [-1, -2, 1], [1, 1, 1]],
     [[-1, 1, 1], [-1, -2, 1], [-1, 1, 1]], [[1, 1, 1], [1, -2, -1], [-1, -1, 1]],
     [[1, 1, 1], [1, -2, 1], [-1, -1, -1]], [[1, 1, 1], [-1, -2, 1], [-1, -1, 1]]],
    [[[5, -3, -3], [5, 0, -3], [5, -3, -3]], [[-3, -3, -3], [5, 0, -3], [5, 5, -3]],
     [[-3, -3, -3], [-3, 0, -3], [5, 5, 5]], [[-3, -3, -3], [-3, 0, 5], [-3, 5, 5]],
     [[-3, -3, 5], [-3, 0, 5], [-3, -3, -3]], [[-3, 5, 5], [-3, 0, 5], [-3, -3, -3]],
     [[5, 5, 5], [-3, 0, -3], [-3, -3, -3]], [[5, 5, -3], [5, 0, -3], [-3, -3, -3]]],
    [[[1, 0, -1], [1, 0, -1], [1, 0, -1]], [[0, -1, -1], [1, 0, -1], [1, 1, 0]],
     [[-1, -1, -1], [0, 0, 0], [1, 1, 0]], [[-1, -1, 0], [-1, 0, 1], [0, 1, 1]],
     [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], [[0, 1, 1], [-1, 0, 1], [-1, -1, 0]],
     [[1, 1, 1], [0, 0, 0], [-1, -1, -1]], [[1, 1, 0], [1, 0, -1], [0, -1, -1]]],
    [[[1, 0, -1], [2, 0, -2], [1, 0, -1]], [[0, -1, -2], [1, 0, -1], [2, 1, 0]],
     [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], [[-2, -1, 0], [-1, 0, 1], [0, 1, 2]],
     [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], [[0, 1, 2], [-1, 0, 1], [-2, -1, 0]],
     [[1, 2, 1], [0, 0, 0], [-1, -2, -1]], [[2, 1, 0], [1, 0, -1], [0, -1, -2]]],
], dtype=np.int64)


@njit(cache=True)
def _k_compass(src, masks, out):
    h, w = src.shape
    for j in range(h - 3):
        for i in range(w - 3):
            best = -99999
            for d in range(8):
                s = 0
                for m in range(3):
                    for n in range(3):
                        s += np.int64(src[j + m, i + n]) * masks[d, m, n]
                best = _cmax(best, s)
            out[j, i] = _sat_i(best)


def run_compass_edge_detection(image: np.ndarray, config: EdgeDetectionConfig | None = None) -> np.ndarray:
    """Compass edge detector (``RunCompassEdgeDetection`` + ``Get*Comapss``, case 15).

    Maximum response of the eight masks of ``COMPASS_TYPE`` (Prewitt, Kirsch, Robinson
    3/5-level) on the 3x3 window whose top-left corner is the output pixel (positions
    ``y < H - 3``, ``x < W - 3``), saturated.

    Args:
        image: uint8 gray image (H, W).
        config: Parameters.
    """
    cfg = _cfg(config)
    method = int(cfg.COMPASS_TYPE)
    if not 0 < method < 5:                      # original: assert
        raise ValueError(f"COMPASS_TYPE must be 1..4, got {method}")
    src = as_gray(image)
    out = np.zeros(src.shape, np.uint8)
    _k_compass(src, _COMPASS[method - 1], out)
    return out


# ------------------------------------------------------------------ case 16 range
@njit(cache=True)
def _k_range(src, mh, mw, out):
    h, w = src.shape
    for j in range(h - mh):
        for i in range(w - mw):
            lo = 255
            hi = 0
            for m in range(mh):
                for n in range(mw):
                    v = np.int64(src[m + j, n + i])
                    lo = min(lo, v)
                    hi = max(hi, v)
            out[j, i] = np.uint8(hi - lo)


def run_range_edge_detection(image: np.ndarray, config: EdgeDetectionConfig | None = None) -> np.ndarray:
    """Range edge detector (``RunRangeEdgeDetection`` + ``QuickSorting``, case 16).

    Maximum minus minimum of the ``MASK_HEIGHT`` x ``MASK_WIDTH`` window whose top-left
    corner is the output pixel (positions ``y < H - MASK_HEIGHT``, ``x < W - MASK_WIDTH``).
    The original quick-sorts the window and reads both ends; ``max - min`` is the same
    integer.

    Args:
        image: uint8 gray image (H, W).
        config: Parameters.
    """
    cfg = _cfg(config)
    mh, mw = int(cfg.MASK_HEIGHT), int(cfg.MASK_WIDTH)
    if mh < 1 or mw < 1:
        raise ValueError(f"MASK_WIDTH/MASK_HEIGHT must be >= 1, got {mw}x{mh}")
    src = as_gray(image)
    out = np.zeros(src.shape, np.uint8)
    _k_range(src, mh, mw, out)
    return out


# ------------------------------------------------------------------ cases 17, 18
@njit(cache=True)
def _k_homogeneity(flat, h, w, out):
    n = flat.shape[0]
    for y in range(h):
        for x in range(w):
            c = np.int64(flat[y * w + x])
            mx = 0
            for i in range(-1, 2):
                for j in range(-1, 2):
                    # Original quirk: the column test uses x + i instead of x + j.
                    if y + i >= 0 and x + i >= 0 and y + i <= h - 1 and x + i <= w - 1:
                        idx = (y + i) * w + x + j
                        # Bytes outside the image (before the first / after the last pixel)
                        # are defined as 0 (heap in the original).
                        v = np.int64(flat[idx]) if 0 <= idx < n else 0
                        d = abs(c - v)
                        if mx < d:
                            mx = d
            out[y, x] = np.uint8(mx)


@njit(cache=True)
def _diff_pixel(flat, h, w, y, x):
    mx = 0
    # The third pair's bounds test (x + 1 >= 0, x - 1 <= W - 1) is always true in the column
    # direction: at x = 0 / W - 1 it reads the neighboring rows' pixels.
    if y - 1 >= 0 and x - 1 >= 0 and y + 1 <= h - 1 and x + 1 <= w - 1:
        mx = max(mx, abs(np.int64(flat[(y - 1) * w + x - 1]) - np.int64(flat[(y + 1) * w + x + 1])))
    if y - 1 >= 0 and y + 1 <= h - 1:
        mx = max(mx, abs(np.int64(flat[(y - 1) * w + x]) - np.int64(flat[(y + 1) * w + x])))
    if y - 1 >= 0 and y + 1 <= h - 1:
        mx = max(mx, abs(np.int64(flat[(y - 1) * w + x + 1]) - np.int64(flat[(y + 1) * w + x - 1])))
    if x - 1 >= 0 and x + 1 <= w - 1:
        mx = max(mx, abs(np.int64(flat[y * w + x - 1]) - np.int64(flat[y * w + x + 1])))
    return np.uint8(mx)


@njit(cache=True)
def _diff_row(a, b, c, o):
    """Interior pixels of one row (all four pairs pass the bound tests); 1-D row views let
    LLVM vectorize the loop. Same integer maximum as the original's sequence of tests."""
    for x in range(1, a.shape[0] - 1):
        d1 = abs(np.int32(a[x - 1]) - np.int32(c[x + 1]))
        d2 = abs(np.int32(a[x]) - np.int32(c[x]))
        d3 = abs(np.int32(a[x + 1]) - np.int32(c[x - 1]))
        d4 = abs(np.int32(b[x - 1]) - np.int32(b[x + 1]))
        m1 = d1 if d1 > d2 else d2
        m2 = d3 if d3 > d4 else d4
        o[x] = np.uint8(m1 if m1 > m2 else m2)


@njit(cache=True)
def _k_difference(flat, h, w, out):
    src = flat.reshape(h, w)
    for y in range(h):
        if 0 < y < h - 1:
            out[y, 0] = _diff_pixel(flat, h, w, y, 0)
            _diff_row(src[y - 1], src[y], src[y + 1], out[y])
            if w > 1:
                out[y, w - 1] = _diff_pixel(flat, h, w, y, w - 1)
        else:
            for x in range(w):
                out[y, x] = _diff_pixel(flat, h, w, y, x)


def run_homogeneity_edge_detection(image: np.ndarray) -> np.ndarray:
    """Homogeneity operator (``RunHomogeneityEdgeDetection``, case 17): maximum absolute
    difference between a pixel and its 3x3 neighbors (with the original's bound test, see
    the module docstring).

    Args:
        image: uint8 gray image (H, W).
    """
    src = as_gray(image)
    h, w = src.shape
    out = np.zeros((h, w), np.uint8)
    _k_homogeneity(src.ravel(), h, w, out)
    return out


def run_difference_edge_detection(image: np.ndarray) -> np.ndarray:
    """Difference operator (``RunDifferenceEdgeDetection``, case 18): maximum absolute
    difference of the four opposite neighbor pairs that pass the original's bound tests.

    Args:
        image: uint8 gray image (H, W).
    """
    src = as_gray(image)
    h, w = src.shape
    out = np.zeros((h, w), np.uint8)
    _k_difference(src.ravel(), h, w, out)
    return out


# ------------------------------------------------------------------ case 19 line
_LINE_MASKS = np.array([
    [[-1, -1, -1], [2, 2, 2], [-1, -1, -1]],
    [[-1, -1, 2], [-1, 2, -1], [2, -1, -1]],
    [[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]],
    [[2, -1, -1], [-1, 2, -1], [-1, -1, 2]],
], dtype=np.int64)


@njit(cache=True)
def _k_line(src, mask, out):
    h, w = src.shape
    for j in range(1, h - 1):
        for i in range(1, w - 1):
            s = 0
            for m in range(3):
                for n in range(3):
                    s += mask[m, n] * np.int64(src[j - 1 + m, i - 1 + n])
            out[j, i] = _sat_i(s)               # integer-valued double: same as clamping


def run_line_edge_detection(image: np.ndarray, config: EdgeDetectionConfig | None = None) -> np.ndarray:
    """Line detector (``RunLineEdgeDetection``, case 19): 3x3 line mask of direction
    ``LINE_DEGREE_TYPE`` (0, 45, 90, 135 degrees), saturated, one-pixel border 0.

    Args:
        image: uint8 gray image (H, W).
        config: Parameters.
    """
    cfg = _cfg(config)
    method = int(cfg.LINE_DEGREE_TYPE)
    if not 0 < method < 5:                      # original: assert
        raise ValueError(f"LINE_DEGREE_TYPE must be 1..4, got {method}")
    src = as_gray(image)
    out = np.zeros(src.shape, np.uint8)
    _k_line(src, _LINE_MASKS[method - 1], out)
    return out


# ------------------------------------------------------------------ cases 23, 42 gradients
@njit(cache=True)
def _k_hv_gradient(src, hout, vout, two_pixel):
    h, w = src.shape
    for j in range(1, h - 1):
        for i in range(1, w - 1):
            c = np.int64(src[j, i])
            if two_pixel:
                hv = abs(np.int64(src[j - 1, i]) - c)
                vv = abs(np.int64(src[j, i - 1]) - c)
            else:
                hv = abs(np.int64(src[j + 1, i]) - np.int64(src[j - 1, i]))
                vv = abs(np.int64(src[j, i + 1]) - np.int64(src[j, i - 1]))
            hout[j, i] = _sat_i(hv)
            vout[j, i] = _sat_i(vv)


def run_horizontal_and_vertical_gradient_detection(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Central differences (``RunHorizontalAndVerticalGradientDetection``, case 23).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        ``(horizontal, vertical)``: ``|I(y+1, x) - I(y-1, x)|`` and
        ``|I(y, x+1) - I(y, x-1)|``, one-pixel border 0.
    """
    src = as_gray(image)
    hout = np.zeros(src.shape, np.uint8)
    vout = np.zeros(src.shape, np.uint8)
    _k_hv_gradient(src, hout, vout, False)
    return hout, vout


def detect_gradient_two_methods(image: np.ndarray, method: Literal[0, 1] = 0) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal/vertical gradients with a 3-pixel or 2-pixel stencil (``DetectGradientTwoMethods``, case 42).

    Args:
        image: uint8 gray image (H, W).
        method: 0 = ``[-1 0 1]`` (``|I(y-1, x) - I(y+1, x)|``, ``|I(y, x-1) - I(y, x+1)|``),
            1 = ``[-1 1]`` (difference with the upper / left neighbor). The driver uses 0.

    Returns:
        ``(horizontal, vertical)`` uint8 images, one-pixel border 0.
    """
    if method not in (0, 1):                    # original: assert
        raise ValueError(f"method must be 0 or 1, got {method}")
    src = as_gray(image)
    hout = np.zeros(src.shape, np.uint8)
    vout = np.zeros(src.shape, np.uint8)
    _k_hv_gradient(src, hout, vout, method == 1)
    return hout, vout


# ------------------------------------------------------------------ case 33 fast DoG
@njit(cache=True)
def _k_fast_dog(src, out):
    h, w = src.shape
    k3 = np.array([1, 2, 1], np.int64)
    k5 = np.array([1, 3, 4, 3, 1], np.int64)
    hx3 = np.zeros((h, w), np.int64)
    hx5 = np.zeros((h, w), np.int64)
    for i in range(h):
        for j in range(w):
            c3 = 0
            for t in range(-1, 2):
                if 0 <= j + t < w:
                    c3 += k3[1 + t] * np.int64(src[i, j + t])
            hx3[i, j] = c3
            c5 = 0
            for t in range(-2, 3):
                if 0 <= j + t < w:
                    c5 += k5[2 + t] * np.int64(src[i, j + t])
            hx5[i, j] = c5
    for i in range(h):
        for j in range(w):
            c3 = 0
            for t in range(-1, 2):
                if 0 <= i + t < h:
                    c3 += k3[t + 1] * hx3[i + t, j]
            c5 = 0
            for t in range(-2, 3):
                if 0 <= i + t < h:
                    c5 += k5[t + 2] * hx5[i + t, j]
            g3 = np.uint8(c3 >> 4)                # unsigned char buffers
            g5 = np.uint8(c5 // 144)
            out[i, j] = _sat_i(np.int64(g3) - np.int64(g5))


def run_edge_detection_using_fast_dog(image: np.ndarray) -> np.ndarray:
    """DoG approximated as (3x3 binomial Gaussian) - (5x5 Gaussian) on integers
    (``RunEdgeDetectionUsingFastDoG``, case 33).

    Separable ``[1 2 1]`` (sum / 16, ``>> 4``) and ``[1 3 4 3 1]`` (sum / 144) filters that
    skip taps outside the image, difference saturated to 0..255.

    Args:
        image: uint8 gray image (H, W), at most 720 * 480 pixels (fixed work buffers).
    """
    src = as_gray(image)
    _check_video_buffer(src, "run_edge_detection_using_fast_dog")
    out = np.zeros(src.shape, np.uint8)
    _k_fast_dog(src, out)
    return out


# ------------------------------------------------------------------ cases 34-38 diagonal Sobel
@njit(cache=True)
def _diag(src, y, x):
    """45 and 135 degree Sobel responses of the original (integer)."""
    a, b, c = np.int64(src[y - 1, x - 1]), np.int64(src[y - 1, x]), np.int64(src[y - 1, x + 1])
    d, f = np.int64(src[y, x - 1]), np.int64(src[y, x + 1])
    g, k, m = np.int64(src[y + 1, x - 1]), np.int64(src[y + 1, x]), np.int64(src[y + 1, x + 1])
    d45 = -(a << 1) - b - d + f + k + (m << 1)
    d135 = b + (c << 1) - d + f - (g << 1) - k
    return d45, d135


@njit(cache=True)
def _k_diag(src, out, mode):
    h, w = src.shape
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            d45, d135 = _diag(src, y, x)
            if mode == 0:
                out[y, x] = _sat_i(abs(d45))
            elif mode == 1:
                out[y, x] = _sat_i(abs(d135))
            else:
                out[y, x] = _sat_i(abs(d45) + abs(d135))


@njit(cache=True)
def _k_diag_norm(src, out):
    h, w = src.shape
    edge = np.zeros((h, w), np.float32)         # malloc'ed; never-written border defined as 0
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            d45, d135 = _diag(src, y, x)
            edge[y, x] = np.sqrt(F32(F32(d45 * d45) + F32(d135 * d135)))
    _normalize_f32(edge, out, h, w, True)


@njit(cache=True)
def _k_diag_norm2(src, out45, out135):
    h, w = src.shape
    e45 = np.zeros((h, w), np.float32)          # malloc'ed; never-written border defined as 0
    e135 = np.zeros((h, w), np.float32)
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            d45, d135 = _diag(src, y, x)
            e45[y, x] = np.sqrt(F32(d45 * d45))
            e135[y, x] = np.sqrt(F32(d135 * d135))
    # Original quirk: no max == min test (division by zero -> inf/NaN -> 0).
    _normalize_f32(e45, out45, h, w, False)
    _normalize_f32(e135, out135, h, w, False)


def _run_diag(image, mode):
    src = as_gray(image)
    out = np.zeros(src.shape, np.uint8)
    _k_diag(src, out, mode)
    return out


def run_45_diagonal_sobel_edge_detection(image: np.ndarray) -> np.ndarray:
    """45-degree ("/") Sobel magnitude, saturated (``Run45DiagonalSobelEdgeDetection``, case 34).

    Args:
        image: uint8 gray image (H, W).
    """
    return _run_diag(image, 0)


def run_135_diagonal_sobel_edge_detection(image: np.ndarray) -> np.ndarray:
    """135-degree ("\\\\") Sobel magnitude, saturated (``Run135DiagonalSobelEdgeDetection``, case 35).

    Args:
        image: uint8 gray image (H, W).
    """
    return _run_diag(image, 1)


def run_45_and_135_diagonal_sobel_edge_detection(image: np.ndarray) -> np.ndarray:
    """``|d45| + |d135|`` diagonal Sobel magnitude, saturated
    (``Run45And135DiagonalSobelEdgeDetection``, case 36).

    Args:
        image: uint8 gray image (H, W).
    """
    return _run_diag(image, 2)


def make_normalized_diagonal_sobel_edge_map(image: np.ndarray) -> np.ndarray:
    """Normalized diagonal Sobel map (``MakeNormalizedDiagonalSobelEdgeMap``, case 37).

    ``sqrtf(d45^2 + d135^2)`` (C ``float``) normalized to 0..255 by the interior
    minimum/maximum (all zero when they are equal).

    Args:
        image: uint8 gray image (H, W).
    """
    src = as_gray(image)
    out = np.zeros(src.shape, np.uint8)
    _k_diag_norm(src, out)
    return out


def make_normalized_45_and_135_sobel_edge_map(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Separately normalized 45 / 135 degree Sobel maps (``MakeNormalized45And135SobelEdgeMap``, case 38).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        ``(diagonal45, diagonal135)`` uint8 images.
    """
    src = as_gray(image)
    o45 = np.zeros(src.shape, np.uint8)
    o135 = np.zeros(src.shape, np.uint8)
    _k_diag_norm2(src, o45, o135)
    return o45, o135


# ------------------------------------------------------------------ cases 20-22, 41, 43-47 Sobel
@njit(cache=True)
def _sobel(src, y, x):
    """Horizontal (``dx``) and vertical (``dy``) 3x3 Sobel responses (integer)."""
    a, b, c = np.int64(src[y - 1, x - 1]), np.int64(src[y - 1, x]), np.int64(src[y - 1, x + 1])
    d, f = np.int64(src[y, x - 1]), np.int64(src[y, x + 1])
    g, k, m = np.int64(src[y + 1, x - 1]), np.int64(src[y + 1, x]), np.int64(src[y + 1, x + 1])
    return c + 2 * f + m - a - 2 * d - g, g + 2 * k + m - a - 2 * b - c


@njit(cache=True)
def _k_sobel_hv(src, out_x, out_y):
    h, w = src.shape
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            dx, dy = _sobel(src, y, x)
            out_x[y, x] = min(abs(dx), 255)
            out_y[y, x] = min(abs(dy), 255)


@njit(cache=True)
def _k_sobel_norm(src, out):
    h, w = src.shape
    edge = np.zeros((h, w), np.float32)         # malloc'ed; never-written border defined as 0
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            dx, dy = _sobel(src, y, x)
            edge[y, x] = np.sqrt(F32(dx * dx + dy * dy))      # integers below 2**24: exact in float
    _normalize_f32(edge, out, h, w, True)


@njit(cache=True, error_model="numpy")
def _k_sobel_norm2(src, out_h, out_v):
    h, w = src.shape
    ex = np.zeros((h, w), np.float32)           # malloc'ed; never-written border defined as 0
    ey = np.zeros((h, w), np.float32)
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            dx, dy = _sobel(src, y, x)
            ex[y, x] = F32(abs(dx))              # sqrtf(dx * dx), exact
            ey[y, x] = F32(abs(dy))
    # Original quirk: no max == min test (division by zero -> inf/NaN -> 0).
    _normalize_f32(ey, out_h, h, w, False)
    _normalize_f32(ex, out_v, h, w, False)


@njit(cache=True)
def _k_gradient_bins(src, out):
    h, w = src.shape
    deg = F32(57.2957)
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            dx, dy = _sobel(src, y, x)
            mag = np.uint8(min(abs(dx) + abs(dy), 255))
            out[0, y, x] = mag
            if mag == 0:
                continue
            t = F32(F32(math.atan2(F32(dy), F32(dx))) * deg)
            t = F32(t + F32(90.0))
            for k in range(6):
                if 30 * k < t and t <= 30 * (k + 1):
                    out[k + 1, y, x] = mag


@njit(cache=True)
def _k_sobel_thresh(src, o1, o2, threshold, mode):
    """mode 0: case 43, 1: case 44, 2: case 45."""
    h, w = src.shape
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            dx, dy = _sobel(src, y, x)
            ax, ay = abs(dx), abs(dy)
            diff = abs(ay - ax)
            if mode == 0:
                a, b = ax + ay, diff
            elif mode == 1:
                a, b = ax, abs(diff - ay)
            else:
                a, b = ay, abs(diff - ax)
            o1[y, x] = 255 if a > threshold else 0
            o2[y, x] = 255 if b > threshold else 0


@njit(cache=True)
def _k_sobel_pure(src, o1, o2, threshold, vertical):
    h, w = src.shape
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            dx, dy = _sobel(src, y, x)
            d45, d135 = _diag(src, y, x)
            e = abs(dx) if vertical else abs(dy)
            o1[y, x] = 255 if e > threshold else 0
            o2[y, x] = 255 if (e > threshold) & (e > abs(d45)) & (e > abs(d135)) else 0


def _two_outputs(kernel, image, *args):
    src = as_gray(image)
    o1, o2 = np.zeros(src.shape, np.uint8), np.zeros(src.shape, np.uint8)
    kernel(src, o1, o2, *args)
    return o1, o2


def make_normalized_sobel_edge_map(image: np.ndarray) -> np.ndarray:
    """``sqrtf(dx^2 + dy^2)`` normalized to 0..255 by the interior minimum/maximum, all zero
    when they are equal (``MakeNormalizedSobelEdgeMap``, case 20).

    Args:
        image: uint8 gray image (H, W).
    """
    return _run3x3(_k_sobel_norm, image)


def make_normalized_horizontal_and_vertical_sobel_edge_map(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Separately normalized Sobel maps (``MakeNormalizedHorizontalAndVerticalSobelEdgeMap``, case 21).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        ``(horizontal, vertical)`` edge maps (from ``|dy|`` and ``|dx|``).
    """
    return _two_outputs(_k_sobel_norm2, image)


def make_horizontal_and_vertical_sobel_edge_map(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Saturated Sobel responses (``MakeHorizontalAndVerticalSobelEdgeMap``, case 22).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        ``(|dx|, |dy|)`` in the original parameter order. Original quirk: the parameters are
        called ``hEdgeImage, vEdgeImage``, but ``|dx|`` responds to vertical edges.
    """
    return _two_outputs(_k_sobel_hv, image)


def show_gradient_magnitude_and_histogram_bins(image: np.ndarray) -> tuple[np.ndarray, ...]:
    """Gradient channels of Integral Channel Features (``ShowGradientMagnitudeAndHistogramBins``, case 41).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        Seven uint8 images: the saturated magnitude ``|dx| + |dy|`` and six 30-degree bins
        holding the magnitude where ``atan2(dy, dx) + 90`` degrees is in ``(30k, 30k + 30]``.
        Original quirk: orientations outside (0, 180] are in no bin.
    """
    src = as_gray(image)
    out = np.zeros((7,) + src.shape, np.uint8)
    _k_gradient_bins(src, out)
    return tuple(out)


def only_vertical_and_horizontal_enhanced_sobel_edge_detection(image: np.ndarray, threshold: int = 250
                                                               ) -> tuple[np.ndarray, np.ndarray]:
    """Thresholded Sobel edges without and with suppression of diagonal edges
    (``OnlyVerticalAndHorizontalEnhancedSobelEdgeDetection``, case 43).

    Args:
        image: uint8 gray image (H, W).
        threshold: A pixel is 255 if its response is larger (driver value 250).

    Returns:
        ``(|dx| + |dy| > threshold, ||dy| - |dx|| > threshold)`` as 0/255 images.
    """
    return _two_outputs(_k_sobel_thresh, image, int(threshold), 0)


def pure_vertical_sobel_edge_detection(image: np.ndarray, threshold: int = 250) -> tuple[np.ndarray, np.ndarray]:
    """Thresholded vertical edges (``PureVerticalSobelEdgeDetection``, case 44).

    Args:
        image: uint8 gray image (H, W).
        threshold: A pixel is 255 if its response is larger (driver value 250).

    Returns:
        ``|dx|`` and ``|| |dy| - |dx| | - |dy||``, thresholded to 0/255.
    """
    return _two_outputs(_k_sobel_thresh, image, int(threshold), 1)


def pure_horizontal_sobel_edge_detection(image: np.ndarray, threshold: int = 250) -> tuple[np.ndarray, np.ndarray]:
    """Thresholded horizontal edges (``PureHorizontalSobelEdgeDetection``, case 45).

    Args:
        image: uint8 gray image (H, W).
        threshold: A pixel is 255 if its response is larger (driver value 250).

    Returns:
        ``|dy|`` and ``|| |dy| - |dx| | - |dx||``, thresholded to 0/255.
    """
    return _two_outputs(_k_sobel_thresh, image, int(threshold), 2)


def pure_vertical_sobel_edge_detection1(image: np.ndarray, threshold: int = 250) -> tuple[np.ndarray, np.ndarray]:
    """Vertical edges stronger than both diagonal responses (``PureVerticalSobelEdgeDetection1``, case 46).

    Args:
        image: uint8 gray image (H, W).
        threshold: A pixel is 255 if its response is larger (driver value 250).

    Returns:
        ``|dx|`` thresholded, and the same where ``|dx|`` also exceeds ``|d45|`` and ``|d135|``.
    """
    return _two_outputs(_k_sobel_pure, image, int(threshold), True)


def pure_horizontal_sobel_edge_detection1(image: np.ndarray, threshold: int = 250) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal edges stronger than both diagonal responses (``PureHorizontalSobelEdgeDetection1``, case 47).

    Args:
        image: uint8 gray image (H, W).
        threshold: A pixel is 255 if its response is larger (driver value 250).

    Returns:
        ``|dy|`` thresholded, and the same where ``|dy|`` also exceeds ``|d45|`` and ``|d135|``.
    """
    return _two_outputs(_k_sobel_pure, image, int(threshold), False)


# ------------------------------------------------------------------ case 26 classic detectors
@njit(cache=True)
def _conv2d(inp, w, h, kernel, n, padding):
    """``Convolution2D``: (w+n-1) x (h+n-1) correlation of the padded input (flat,
    ``x + y * w`` layout as in the original), float32 sums in the original tap order."""
    wx = w + 2 * (n - 1)
    hx = h + 2 * (n - 1)
    aux = np.empty(wx * hx, np.float32)
    for j in range(hx):
        for i in range(wx):
            if i >= n - 1 and j >= n - 1 and i < w + n - 1 and j < h + n - 1:
                aux[i + j * wx] = inp[i - n + 1 + (j - n + 1) * w]
            elif padding == 0:
                aux[i + j * wx] = F32(0.0)
            else:
                rx = 2 * n - 3 - i if i < n - 1 else (i if i < w + n - 1 else 2 * w + 2 * n - 3 - i)
                ry = 2 * n - 3 - j if j < n - 1 else (j if j < h + n - 1 else 2 * h + 2 * n - 3 - j)
                aux[i + j * wx] = inp[rx - n + 1 + (ry - n + 1) * w]
    wo = w + n - 1
    ho = h + n - 1
    out = np.empty(wo * ho, np.float32)
    for j in range(ho):
        for i in range(wo):
            s = F32(0.0)
            for k in range(n):
                for m in range(n):
                    s = F32(s + F32(kernel[k + m * n] * aux[i + k + (j + m) * wx]))
            out[i + j * wo] = s
    return out


@njit(cache=True)
def _first_order(im, w, h, k1, k2, padding, threshold, res):
    gx = _conv2d(im, w, h, k1, 3, padding)
    gy = _conv2d(im, w, h, k2, 3, padding)
    mag = np.empty(w * h, np.float32)
    mx = F32(0.0)
    for i in range(w):
        for j in range(h):
            a = gx[i + 1 + (j + 1) * (w + 2)]
            b = gy[i + 1 + (j + 1) * (w + 2)]
            v = np.sqrt(F32(F32(a * a) + F32(b * b)))
            mag[i + j * w] = v
            mx = mx if mx > v else v
    th = F32(threshold * mx)
    for k in range(w * h):
        res[k] = np.uint8(255) if mag[k] > th else np.uint8(0)


@njit(cache=True)
def _zero_cross(lap, w, h, n, off, wl, tzc, res):
    """Zero crossings of a Laplacian image of width ``wl`` with offset ``off``."""
    mx = F32(0.0)
    for i in range(w):
        for j in range(h):
            v = abs(lap[(i + off) + (j + off) * wl])
            if v > mx:
                mx = v
    t = F32(tzc * mx)
    for i in range(w):
        for j in range(h):
            up_le = lap[(i - 1 + off) + (j + 1 + off) * wl]
            up = lap[(i + off) + (j + 1 + off) * wl]
            up_ri = lap[(i + 1 + off) + (j + 1 + off) * wl]
            le = lap[(i - 1 + off) + (j + off) * wl]
            ri = lap[(i + 1 + off) + (j + off) * wl]
            do_le = lap[(i - 1 + off) + (j - 1 + off) * wl]
            do = lap[(i + off) + (j - 1 + off) * wl]
            do_ri = lap[(i + 1 + off) + (j - 1 + off) * wl]
            if ((F32(le * ri) < 0.0 and abs(F32(le - ri)) > t)
                    or (F32(up_le * do_ri) < 0.0 and abs(F32(up_le - do_ri)) > t)
                    or (F32(do_le * up_ri) < 0.0 and abs(F32(do_le - up_ri)) > t)
                    or (F32(up * do) < 0.0 and abs(F32(up - do)) > t)):
                res[i + j * w] = 255
            else:
                res[i + j * w] = 0


@njit(cache=True, error_model="numpy")
def _haralick(im, w, h, masks, padding, rhozero, res):
    aux = np.empty((10, (w + 4) * (h + 4)), np.float32)
    for q in range(10):
        aux[q] = _conv2d(im, w, h, masks[q], 5, padding)
    for i in range(w):
        for j in range(h):
            p = i + 2 + (j + 2) * (w + 4)
            k2, k3, k4, k5, k6 = aux[1, p], aux[2, p], aux[3, p], aux[4, p], aux[5, p]
            k7, k8, k9, k10 = aux[6, p], aux[7, p], aux[8, p], aux[9, p]
            r = np.sqrt(F32(F32(k2 * k2) + F32(k3 * k3)))
            st = F32(-k2 / r)
            ct = F32(-k3 / r)
            c2 = F32(F32(F32(F32(k4 * st) * st) + F32(F32(k5 * st) * ct)) + F32(F32(k6 * ct) * ct))
            c3 = F32(F32(F32(F32(F32(k7 * st) * st) * st) + F32(F32(F32(k8 * st) * st) * ct))
                     + F32(F32(F32(k9 * st) * ct) * ct))
            c3 = F32(c3 + F32(F32(F32(k10 * ct) * ct) * ct))
            if abs(np.float64(c2) / (3.0 * np.float64(c3))) <= rhozero and c3 < 0.0:
                res[i + j * w] = 255
            else:
                res[i + j * w] = 0


@njit(cache=True)
def _k_classic(im, w, h, kr1, kr2, kp1, kp2, ks1, ks2, kg, ng, klog, nlog, hmasks,
               padding, threshold, tzc_g, tzc_log, rhozero, out):
    _first_order(im, w, h, kr1, kr2, padding, threshold, out[0])
    _first_order(im, w, h, kp1, kp2, padding, threshold, out[1])
    _first_order(im, w, h, ks1, ks2, padding, threshold, out[2])
    ops = np.array([1, 1, 1, 1, -8, 1, 1, 1, 1], np.float32)
    smoothed = _conv2d(im, w, h, kg, ng, padding)
    lap = _conv2d(smoothed, w + ng - 1, h + ng - 1, ops, 3, padding)
    _zero_cross(lap, w, h, ng, (ng + 1) // 2, w + ng + 1, tzc_g, out[3])
    lap2 = _conv2d(im, w, h, klog, nlog, padding)
    _zero_cross(lap2, w, h, nlog, (nlog - 1) // 2, w + nlog - 1, tzc_log, out[4])
    _haralick(im, w, h, hmasks, padding, rhozero, out[5])


def _gaussian_kernel(n: int, sigma: float) -> np.ndarray:
    """``MakeGaussianKernel``: float kernel ``kernel[i + j * n]``, float32 normalization."""
    s32 = np.float32(sigma)
    k = np.empty(n * n, np.float32)
    total = np.float32(0.0)
    for i in range(n):
        for j in range(n):
            x, y = i - n // 2, j - n // 2
            k[i + j * n] = np.float32(math.exp(-(x * x + y * y) / (2.0 * float(s32) * float(s32))))
            total = np.float32(total + k[i + j * n])
    return (k / total).astype(np.float32)


def _log_kernel(n: int, sigma: float) -> np.ndarray:
    """``ComputeLoGKernel``: ``(r^2 - 2s^2) / s^4 * exp(-r^2 / 2s^2)`` (``s^4`` in float)."""
    s = float(np.float32(sigma))
    s4 = float(np.float32(np.float32(np.float32(np.float32(sigma) * np.float32(sigma)) * np.float32(sigma))
                          * np.float32(sigma)))
    k = np.empty(n * n, np.float32)
    total = np.float32(0.0)
    for i in range(n):
        for j in range(n):
            x, y = i - n // 2, j - n // 2
            r2 = x * x + y * y
            k[i + j * n] = np.float32((r2 - 2.0 * s * s) / s4 * math.exp(-r2 / (2.0 * s * s)))
            total = np.float32(total + k[i + j * n])
    return (k / total).astype(np.float32)


def _scaled(values, div):
    # float coefficient /= double divisor: (float)((double)c / div)
    return (np.array(values, np.float64) / div).astype(np.float32)


_ROBERTS = (_scaled([-1, 0, 0, 0, 1, 0, 0, 0, 0], 2.0), _scaled([0, -1, 0, 1, 0, 0, 0, 0, 0], 2.0))
_PREWITT = (_scaled([-1, -1, -1, 0, 0, 0, 1, 1, 1], 6.0), _scaled([-1, 0, 1, -1, 0, 1, -1, 0, 1], 6.0))
_SOBEL = (_scaled([-1, -2, -1, 0, 0, 0, 1, 2, 1], 8.0), _scaled([-1, 0, 1, -2, 0, 2, -1, 0, 1], 8.0))
# Haralick's 5x5 masks for k1..k10 (2-D cubic least-squares fit).
_HARALICK = np.array([
    [425, 275, 225, 275, 425, 275, 125, 75, 125, 275, 225, 75, 25, 75, 225, 275, 125, 75, 125, 275,
     425, 275, 225, 275, 425],
    [-2260, -620, 0, 620, 2260, -1660, -320, 0, 320, 1660, -1460, -220, 0, 220, 1460, -1660, -320, 0,
     320, 1660, -2260, -620, 0, 620, 2260],
    [2260, 1660, 1460, 1660, 2260, 620, 320, 220, 320, 620, 0, 0, 0, 0, 0, -620, -320, -220, -320, -620,
     -2260, -1660, -1460, -1660, -2260],
    [1130, 620, 450, 620, 1130, 830, 320, 150, 320, 830, 730, 220, 50, 220, 730, 830, 320, 150, 320, 830,
     1130, 620, 450, 620, 1130],
    [-400, -200, 0, 200, 400, -200, -100, 0, 100, 200, 0, 0, 0, 0, 0, 200, 100, 0, -100, -200, 400, 200,
     0, -200, -400],
    [1130, 830, 730, 830, 1130, 620, 320, 220, 320, 620, 450, 150, 50, 150, 450, 620, 320, 220, 320, 620,
     1130, 830, 730, 830, 1130],
    [-8260, -2180, 0, 2180, 8260, -6220, -1160, 0, 1160, 6220, -5540, -820, 0, 820, 5540, -6220, -1160, 0,
     1160, 6220, -8260, -2180, 0, 2180, 8260],
    [5640, 3600, 2920, 3600, 5640, 1800, 780, 440, 780, 1800, 0, 0, 0, 0, 0, -1800, -780, -440, -780,
     -1800, -5640, -3600, -2920, -3600, -5640],
    [-5640, -1800, 0, 1800, 5640, -3600, -780, 0, 780, 3600, -2920, -440, 0, 440, 2920, -3600, -780, 0,
     780, 3600, -5640, -1800, 0, 1800, 5640],
    # Original quirk: "5540" where the symmetric coefficient is -5540.
    [8260, 6220, 5540, 6220, 8260, 2180, 1160, 820, 1160, 2180, 0, 0, 0, 0, 0, -2180, -1160, -820, -1160,
     -2180, -8260, -6220, 5540, -6220, -8260],
], dtype=np.float32)


def run_classic_edge_detectors(image: np.ndarray, config: EdgeDetectionConfig | None = None
                               ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Six classic edge detectors (``RunClassicEdgeDetectors`` and helpers, case 26).

    First order (Roberts, Prewitt, Sobel; normalized operators, gradient magnitude
    thresholded at ``CLASSIC_THRESHOLD`` times its maximum), second order (Marr-Hildreth
    with a Gaussian kernel followed by a 3x3 Laplacian, Marr-Hildreth with a LoG kernel;
    zero crossings whose jump exceeds ``CLASSIC_THRESHOLD_ZC_*`` times the maximum absolute
    Laplacian) and Haralick's cubic-facet detector (``CLASSIC_RHOZERO``). All in C
    ``float`` with the original's padded convolutions.

    Args:
        image: uint8 gray image (H, W). With reflection padding (default) both sides must
            be at least ``max(CLASSIC_KSIZE_G, CLASSIC_KSIZE_LOG, 5) - 1`` (8 by default):
            the original's reflection reads outside the image otherwise.
        config: the ``CLASSIC_*`` fields.

    Returns:
        ``(roberts, prewitt, sobel, marr_hildreth_gaussian, marr_hildreth_log, haralick)``
        uint8 images with values 0 / 255.
    """
    cfg = _cfg(config)
    src = as_gray(image)
    h, w = src.shape
    ng, nlog = int(cfg.CLASSIC_KSIZE_G), int(cfg.CLASSIC_KSIZE_LOG)
    for name, k in (("CLASSIC_KSIZE_G", ng), ("CLASSIC_KSIZE_LOG", nlog)):
        if k < 1 or k % 2 == 0:
            raise ValueError(f"{name} must be positive odd, got {k}")
    padding = int(cfg.CLASSIC_PADDING_METHOD)
    if padding not in (0, 1):
        raise ValueError(f"CLASSIC_PADDING_METHOD must be 0 or 1, got {padding}")
    need = max(ng, nlog, 5, 3) - 1
    if padding == 1 and (w < need or h < need):
        raise ValueError(f"run_classic_edge_detectors: {w}x{h} is smaller than {need} pixels; the "
                         f"original's reflection padding reads outside the image")
    im = src.ravel().astype(np.float32)          # row-major == the original x + y * w layout
    out = np.zeros((6, h * w), np.uint8)
    _k_classic(im, w, h, _ROBERTS[0], _ROBERTS[1], _PREWITT[0], _PREWITT[1], _SOBEL[0], _SOBEL[1],
               _gaussian_kernel(ng, cfg.CLASSIC_SIGMA_G), ng, _log_kernel(nlog, cfg.CLASSIC_SIGMA_LOG), nlog,
               _HARALICK, padding, F32(cfg.CLASSIC_THRESHOLD), F32(cfg.CLASSIC_THRESHOLD_ZC_G),
               F32(cfg.CLASSIC_THRESHOLD_ZC_LOG), np.float64(np.float32(cfg.CLASSIC_RHOZERO)), out)
    return tuple(o.reshape(h, w) for o in out)


# ------------------------------------------------------------------ case 27 adaptive
@njit(cache=True)
def _uchar_blur(src, dst, width, height):
    w = width - 1
    h = height - 1
    ps = width
    po = width
    pa, pb = ps - 1, ps + 1
    pc, pd = ps - width, ps + width
    pe, pf = ps - width - 1, ps - width + 1
    pg, ph = ps + width - 1, ps + width + 1
    for k in range(width):
        dst[k] = src[k]
    for y in range(1, h):
        pa += 1; pb += 1; pc += 1; pd += 1; pe += 1; pf += 1; pg += 1; ph += 1  # noqa: E702
        dst[po] = src[ps]
        po += 1
        ps += 1
        for x in range(1, w):
            s = (np.int64(src[pa]) + np.int64(src[pb]) + np.int64(src[pc]) + np.int64(src[pd])
                 + np.int64(src[pe]) + np.int64(src[pf]) + np.int64(src[pg]) + np.int64(src[ph])
                 + np.int64(src[ps]))
            dst[po] = s // 9
            po += 1; pa += 1; pb += 1; pc += 1; pd += 1; pe += 1; pf += 1; pg += 1; ph += 1; ps += 1  # noqa: E702
        dst[po] = src[ps]
        po += 1
        ps += 1
        pa += 1; pb += 1; pc += 1; pd += 1; pe += 1; pf += 1; pg += 1; ph += 1  # noqa: E702
    for k in range(width):
        dst[po + k] = src[ps + k]


@njit(cache=True)
def _int_blur(src, dst, width, height):
    w = width - 1
    h = height - 1
    ps = width
    po = width
    pa, pb = ps - 1, ps + 1
    pc, pd = ps - width, ps + width
    pe, pf = ps - width - 1, ps - width + 1
    pg, ph = ps + width - 1, ps + width + 1
    for k in range(width):
        dst[k] = src[k]
    for y in range(1, h):
        pa += 1; pb += 1; pc += 1; pd += 1; pe += 1; pf += 1; pg += 1; ph += 1  # noqa: E702
        dst[po] = src[ps]
        po += 1
        ps += 1
        for x in range(1, w):
            s = (src[pa] + src[pb] + src[pc] + src[pd] + src[pe] + src[pf] + src[pg] + src[ph] + src[ps])
            dst[po] = s // 9                      # non-negative sums: C division == floor
            po += 1; pa += 1; pb += 1; pc += 1; pd += 1; pe += 1; pf += 1; pg += 1; ph += 1; ps += 1  # noqa: E702
        dst[po] = src[ps]
        po += 1
        ps += 1
        pa += 1; pb += 1; pc += 1; pd += 1; pe += 1; pf += 1; pg += 1; ph += 1  # noqa: E702
    for k in range(width):
        dst[po + k] = src[ps + k]


@njit(cache=True)
def _down_size(src, dst, w, h, nw, nh):
    jump = w + 1 if w % 2 == 1 else w
    ps = 0
    po = 0
    for y in range(nh):
        for x in range(nw):
            dst[po] = src[ps]
            po += 1
            ps += 2
        ps += jump


@njit(cache=True)
def _calc_magnitude(inp, out, w, h):
    pa, pb, pc, pd = w + 1, w - 1, 2 * w, 0
    for k in range(w):
        out[k] = 0
    pm = w
    for y in range(1, h - 1):
        pa += 1; pb += 1; pc += 1; pd += 1  # noqa: E702
        out[pm] = 0
        pm += 1
        for x in range(1, w - 1):
            ver = abs(np.int64(inp[pa]) - np.int64(inp[pb]))
            hor = abs(np.int64(inp[pc]) - np.int64(inp[pd]))
            pa += 1; pb += 1; pc += 1; pd += 1  # noqa: E702
            out[pm] = ver + hor // 3 if ver > hor else hor + ver // 3
            pm += 1
        pa += 1; pb += 1; pc += 1; pd += 1  # noqa: E702
        out[pm] = 0
        pm += 1
    for k in range(w):
        out[pm + k] = 0


@njit(cache=True)
def _up_size(src, dst, w, h, nw, nh):
    """``IntUpSize`` / ``UcharUpSize`` (same pointer walk; values are non-negative)."""
    odd_w = nw % 2 == 1
    odd_h = nh % 2 == 1
    curr = 0
    ps = 0
    po = 0
    pt = 0
    pb = nw << 1
    for y in range(h):
        prev = np.int64(src[ps])
        ps += 1
        dst[po] = prev
        po += 1
        for x in range(w - 1):
            curr = np.int64(src[ps])
            ps += 1
            dst[po] = (prev + curr) >> 1
            dst[po + 1] = curr
            po += 2
            prev = curr
        if odd_w:
            dst[po] = (prev + curr) >> 1
            po += 1
        dst[po] = curr
        po += 1
        po += nw
    if odd_h:
        ps = po - (nw << 1)
        for x in range(nw):
            dst[po] = dst[ps]
            po += 1
            ps += 1
    po = nw
    for y in range(1, nh - 1, 2):
        for x in range(nw):
            dst[po] = (np.int64(dst[pt]) + np.int64(dst[pb])) >> 1
            po += 1
            pt += 1
            pb += 1
        po += nw
        pt += nw
        pb += nw
    if not odd_h:
        for x in range(nw):
            dst[po] = dst[pt]
            po += 1
            pt += 1


@njit(cache=True)
def _find_true_edge(bl, out, width, height):
    w = width - 1
    h = height - 1
    po = 0
    pe = width
    pa = pe - width - 1
    pb = pa + 1
    pc = pb + 1
    pd = pe - 1
    pf = pe + 1
    pg = pe + w
    ph = pg + 1
    pi = ph + 1
    for x in range(width):
        out[po] = 255
        po += 1
    for y in range(1, h):
        pa += 1; pb += 1; pc += 1; pd += 1; pe += 1; pf += 1; pg += 1; ph += 1; pi += 1  # noqa: E702
        out[po] = 255
        po += 1
        for x in range(1, w):
            edge = (bl[pe] == 0 and (bl[pa] == 255 or bl[pb] == 255 or bl[pc] == 255 or bl[pd] == 255
                                     or bl[pf] == 255 or bl[pg] == 255 or bl[ph] == 255 or bl[pi] == 255))
            out[po] = 0 if edge else 255
            po += 1
            pa += 1; pb += 1; pc += 1; pd += 1; pe += 1; pf += 1; pg += 1; ph += 1; pi += 1  # noqa: E702
        pa += 1; pb += 1; pc += 1; pd += 1; pe += 1; pf += 1; pg += 1; ph += 1; pi += 1  # noqa: E702
        out[po] = 255
        po += 1
    for x in range(width):
        out[po] = 255
        po += 1


@njit(cache=True)
def _k_adaptive(image, width, height, out):
    size = width * height
    # GetThreshold: sequential double sums, DRound = (int)(v + 0.5f)
    mean_sum = 0.0
    sq_sum = 0.0
    for i in range(size):
        v = np.float64(image[i])
        mean_sum += v
        sq_sum += v * v
    mean = mean_sum / np.float64(size)
    variance = (sq_sum / np.float64(size)) - (mean * mean)
    threshold = _f2i32(0.5 * np.sqrt(variance) + 0.5)

    blur = np.empty(size, np.uint8)
    _uchar_blur(image, blur, width, height)
    hw = width >> 1
    hh = height >> 1
    hs = hw * hh
    half_blur = np.empty(hs, np.uint8)
    _down_size(blur, half_blur, width, height, hw, hh)
    half_mag = np.empty(hs, np.int64)
    _calc_magnitude(half_blur, half_mag, hw, hh)
    mag = np.empty(size, np.int64)
    _up_size(half_mag, mag, hw, hh, width, height)
    half_thr = np.empty(hs, np.int64)
    for i in range(hs):
        half_thr[i] = np.int64(half_blur[i]) * half_mag[i]
    half_fthr = np.empty(hs, np.int64)
    _int_blur(half_thr, half_fthr, hw, hh)
    half_fmag = np.empty(hs, np.int64)
    _int_blur(half_mag, half_fmag, hw, hh)
    for i in range(hs):                          # DivideImage (into the half blur buffer)
        d = half_fmag[i]
        q = half_fthr[i] // (1 if d == 0 else d)
        half_blur[i] = 255 if q > 255 else q
    _up_size(half_blur, image, hw, hh, width, height)   # into the (copied) input buffer
    for i in range(size):                        # ApplyThreshold (into the blur buffer)
        if mag[i] > threshold:
            blur[i] = 0 if blur[i] <= image[i] else 255
        else:
            blur[i] = 128
    _find_true_edge(blur, out, width, height)


def run_adaptive_edge_detection(image: np.ndarray) -> np.ndarray:
    """Adaptive threshold edge detection (``RunAdaptiveEdgeDetection`` and helpers, case 27).

    The image is blurred (3x3 mean), downsized by 2, a gradient magnitude and a
    magnitude-weighted local threshold image are computed and blurred at half size,
    upscaled, and pixels whose magnitude exceeds a global threshold (half the standard
    deviation of the image) are classified against the local threshold; finally edge
    pixels (0) next to a 255 pixel are kept. Output 0 = edge, 255 = background.

    Args:
        image: uint8 gray image (H, W). The original's pointer walks stay inside its
            buffers only for ``H >= 4`` and ``W >= 4``, for ``W`` in {2, 3} with ``H`` in
            {4, 5}, and for the empty ``0x0`` / ``1x0`` (W x H with W = 0, H <= 1);
            other sizes raise ``ValueError``.

    Returns:
        uint8 (H, W).
    """
    src = as_gray(image)
    h, w = src.shape
    if w == 0 and h <= 1:
        return np.zeros((h, w), np.uint8)
    if not (h >= 4 and (w >= 4 or (w >= 2 and h <= 5))):
        raise ValueError(f"run_adaptive_edge_detection: {w}x{h} makes the original read/write "
                         f"outside its buffers (needs W, H >= 4)")
    work = src.ravel().copy()                    # the original overwrites its input buffer
    out = np.empty(h * w, np.uint8)
    _k_adaptive(work, w, h, out)
    return out.reshape(h, w)
