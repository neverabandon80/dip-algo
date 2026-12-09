"""Noise removal filters and noise generators (port of ``NoiseRemoval``).

License notes (one line per origin):

* ``run_constant_time_median_filtering``: derived from ctmf (Simon Perreault, "Median Filtering in Constant Time"), GPL-3.0-or-later.
* ``run_5by5_wiener_filtering``, ``run_3by3_wiener_filtering``: derived from zbar ``qrcode/binarize.c`` (Timothy B. Terriberry), LGPL-2.1-or-later.
* ``run_classical_median_filtering``: Wirth's k-th smallest selection from N. Devillard's ``wirth.c``, public domain.
* The local statistics (Lee), SDROM, sigma, SUSAN, MLV/MCV, LCE, LUM, adaptive MAD, MPV, GIWS, adaptive smoothing, robust anisotropic diffusion, symmetric nearest neighbor, mean, separable Gaussian/median and running median filters and all vector (color) filters are derived from the Fourier image processing library (M. Emre Celebi; ``filter_*.c``, ``util.c``), GPL-2.0-or-later.

This module is self-contained (no other dip_algo module imports it; tests in
``tests/test_noise_removal.py``, goldens in ``tests/golden/noise_removal/``) so that it can
be handled separately. Some cases of the original are not included for licensing reasons.

Entry points (driver cases ``NOISE_REMOVAL:<N>``; gray functions take the uint8 gray plane
(H, W), color functions a uint8 BGR image (H, W, 3); all return new arrays of the input
shape):

* 1-5, 7-35: gray smoothing / impulse filters (``run_*``), e.g. case 4
  :func:`run_constant_time_median_filtering`, case 23 :func:`run_susan_filtering`.
* 36-43: noise generators (``add_*_noise_to_image``) driven by glibc ``rand()``, plus
  :func:`add_gaussian_noise_to_color_image` (``AddGaussianNoiseToColorImage``, which the
  original driver calls before every filter when ``ADD_GAUSSIAN_NOISE`` is 1; the
  reference harness runs the ``#else`` branch, so it is verified through a harness
  override output).
* 44-54: vector (color) filters (ABVDF, ACWDDF, ACWVDF, ACWVMF, AHDF, AMNF exponential /
  Gaussian, ANNF, ANNMF, ASBVDF mean / rank).
* 55, 56: :func:`run_5by5_wiener_filtering`, :func:`run_3by3_wiener_filtering`.

Conversion: every per-pixel loop is a Numba kernel mirroring the C loop and its
floating-point operation order (no fastmath; kernels that divide use
``error_model="numpy"``, i.e. IEEE division without Numba's zero check, as in C). Weight
and noise tables use Python ``math.exp``/``math.pow`` (the same libm as the original);
``pow(x, 2)`` is written ``x * x`` (both are the correctly rounded square). The original
calls no OpenCV processing function, so no cv2 is used. Code-shape changes that keep
every value identical (marked in the code): integer window sums are accumulated
tap-major or with explicit 3x3 expressions (exact integer arithmetic); ``FindMedian`` of
three values (separable median with the default window) is a branch-free median of three
(the selected value is unique); the ACWVMF distance sums are accumulated while the
distance matrix is filled, in the original's addition order; a few comparisons are
written as selects; ``QuickSort`` uses an explicit stack in the original's call order
(Numba cannot cache recursive functions). ``rand()`` is reproduced by the shared glibc
generator :class:`dip_algo._glibc_rand.GlibcRand`.

Conversions of out-of-range or NaN doubles to integers follow the reference build (GCC,
x86-64): ``(int)`` / ``(unsigned char)`` use a 32-bit ``cvttsd2si`` (NaN and out-of-range
-> ``INT_MIN``, low byte 0), ``(unsigned)`` a 64-bit one (low 32 bits, NaN -> 0).

Output pixels the original never writes keep the zero-initialized destination buffer
(0 here): the border of half the window for the window filters, the last ``mask``
rows/columns for the filters anchored at the mask's top-left corner (classical median
starts at ``mask`` instead of ``mask / 2``; hybrid medians, alpha-trimmed, min / max /
mid-point and MMSE filters store the result at the top-left corner of the mask).

Original behavior reproduced on purpose (marked "Original quirk" in the code):

* Classical median: ``SortKthSmallest(mMask, cnt)`` is called with ``cnt`` = n - 1, so the
  last mask element never takes part (for 3x3: element 4 of the first 8 values).
* SNN stores its result one pixel up and to the left of the window center.
* Adaptive smoothing: ``RunFilterAdaptiveSmooth(..., term, weight, ...)`` is declared
  ``(..., double weight, double term, ...)``: the exponent factor is the caller's
  ``weight`` (0.0), so every weight is ``exp(-0.0 * g) = 1`` and ``K_VALUE`` has no
  effect; each iteration is a 3x3 mean.
* Running median: the first window of every row counts ``histo[0]`` before testing, so a
  median of 0 there is reported as 1.
* LUM with ``LUM_K_VAL == size^2 / 2`` runs the running median and then still overwrites
  the interior with the LUM result.
* MPV filters recursively (the original writes into its input buffer as it goes).
* Multi-stage median: ``BubbleSort(Y, 3)`` sorts only the first three of five values.
* Weighted median multiplies the center value by 3 and stores the median product into
  ``unsigned char`` (values above 255 wrap).
* "Mid point" filter returns the sorted element ``(n - 1) / 2`` (the median).
* SUSAN: ``CalculateBrightnessWeights`` offsets only its own copy of the pointer, so the
  filter indexes the buffer as ``bright_weight[v - center]``: a difference ``d >= 0`` gets
  the weight of ``d - 255`` and a negative ``d`` reads one of the 255 doubles before the
  ``malloc`` block (heap contents; see "Differences" for the port's definition).
* RAD: a zero median absolute deviation makes ``lambda`` infinite and every updated value
  NaN, which converts to 0.
* AMNF (Gaussian kernel): ``int factor = pow(n, -k / 3)`` is 0 for the defaults, so all
  weights are NaN or 0 and the output is the center pixel.
* ``AddGaussianNoiseToColorImage`` computes the blue output from the GREEN input channel
  (one shared noise draw per pixel), so blue = green + noise.
* AHDF / AMNF / ANNF / ANNMF store ``SAT_UCHAR(v + .5)`` into ``IplImage::imageData``
  (``char``): the macro's cast binds to ``v`` only, and for values that saturate the
  literal ``255`` becomes the double ``255.0``, whose out-of-range conversion to ``char``
  GCC constant-folds to 127 (the same holds for ``SAT_UCHAR(ROUND(x))`` in
  ``AddGaussianNoiseToColorImage``). ``L2Norm3D``/``L2Dist3D`` take ``int`` arguments, so the double
  means and scaled vectors passed to them are truncated.
* 3x3 Wiener: the correction term lacks the ``* vn3`` factor of the 5x5 variant.
* Noise generators: ``NoiseRemovalConfig.h`` redefines ``RAND_MAX`` as ``0x7fff`` while
  glibc ``rand()`` returns values up to ``2^31 - 1``. ``rand() / (RAND_MAX + 1.0)`` is
  therefore mostly far above 1: the multi-Gaussian noise takes ``sqrt`` of a negative
  number (NaN -> pixel 0) and the Laplacian noise saturates most pixels to 255.

Differences from the original (intentional):

* Random numbers: ``rand()`` is reproduced as glibc's ``rand()`` (TYPE_3 additive feedback
  generator), the generator of the Linux reference build the golden data come from. The
  original built with MSVC on Windows uses a different LCG, so the noise images match the
  Linux reference build, not a Windows build.
* Seeds: the original never calls ``srand``; every call continues the process-wide
  ``rand()`` state, so its noise changed on every frame (a fresh process behaves as
  ``srand(1)``). This port is deterministic with ``seed`` = 1 by default (the harness
  reference) and the seed can be changed with the ``seed`` argument.
* SUSAN's out-of-buffer weights (negative gray differences) are defined as 0 instead of
  heap contents. A harness override runs the original with a zeroed
  block directly before the weight buffer; the port matches that output exactly.
* Uninitialized borders: the original reads ``malloc``'ed work buffers where it never
  wrote them (the unwritten borders of the double buffers of the adaptive smoothing and
  the robust diffusion, which also end up in the output, and the borders of the
  mean / variance maps of MLV / MCV). The port defines those values as 0. Every harness
  run so far matched this (large images get fresh zeroed pages), but the affected edge
  bands (adaptive smoothing ``2 + 2 * (ITERATION_NUMBER - 1)`` pixels, MLV / MCV
  ``2 * (window // 2)``, robust diffusion ``RAD_ITER_NUM``) depend on heap contents in
  the original and are not compared by the tests.
* MPV does not overwrite its input: the original filters the caller's buffer in place and
  copies it to the output; this port works on a copy and returns it (outputs are
  returned, arguments are not written). The Wiener filters,
  which filter their argument in place in the original, likewise return new arrays.
* Conditions under which the original asserts, exits, divides by zero, overflows its fixed
  buffers or reads outside them raise ``ValueError``: images above 720 * 480 pixels for the
  3x3/5x5 Gaussian (``mHxConvolution``), widths above 1444 / 1442 for the 5x5 / 3x3
  Wiener ring buffers, images smaller than ``2r + 1`` for the constant-time median
  (assert), smaller than 3x3 for the robust diffusion (uninitialized gradient buffer),
  ``W < win_size <= H`` for the running median (reads past the image), invalid SDROM
  thresholds / LUM, sigma, ABVDF ``k`` / center-weight ``lambda`` values (the original
  prints and exits), invalid ``method`` values (the original silently writes nothing),
  zero noise table lengths / ranges (``rand() % 0``), and window sizes the header
  requires to be positive odd.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numba import njit

from .._c import as_bgr, as_gray
from .._glibc_rand import GlibcRand
from .._glibc_rand import rand_next as _rand_next

# AlgoSetting.h: VIDEO_WIDTH x VIDEO_HEIGHT, the size of the constructor's work buffers.
_VIDEO_WIDTH, _VIDEO_HEIGHT = 720, 480
# NoiseRemovalConfig.h: "#define RAND_MAX 0x7fff" replaces glibc's RAND_MAX (2^31 - 1)
# while glibc rand() still returns values up to 2^31 - 1.
_RAND_MAX_MACRO = 0x7FFF
_PI_FOR_NOISE = 3.141592654          # NoiseRemovalConfig.h PI_FOR_NOISE
_EPSILON_FOR_NOISE = 0.000001        # NoiseRemovalConfig.h EPSILON_FOR_NOISE
_MAX_GRAY = 255                      # NoiseRemovalConfig.h MAX_GRAY
_DBL_EPSILON = sys.float_info.epsilon
_DBL_MAX = sys.float_info.max
_DBL_MIN = sys.float_info.min
_CHAR_255 = 127                      # (char)255.0 as constant-folded by the reference build (GCC)
_SIZEOF_HISTOGRAM = 544              # sizeof(Histogram) of the constant-time median (uint16 16 + 16x16)


@dataclass
class NoiseRemovalConfig:
    """Parameters of ``NoiseRemovalConfig.h`` used by the ported functions.

    Window sizes documented as "positive odd" by the header must be positive odd numbers
    (``ValueError`` otherwise). Only the defaults are verified against the original.

    Attributes:
        MEDIAN_MASK_WIDTH: Mask width of the classical (Wirth) median filter (header
            comment: mask size). Must be >= 1.
        MEDIAN_MASK_HEIGHT: Mask height of the classical median filter (header comment).
            Must be >= 1.
        COSTANT_TIME_MEDIAN_RADUS: Radius ``r`` of the constant-time median filter
            (header comment: the kernel is a ``2r+1`` square). 0..127 (the original's
            16-bit histogram counters overflow above 127).
        COSTANT_TIME_MEDIAN_MEMORY_SIZE: Memory budget in bytes that sets the number of
            vertical stripes of the constant-time median filter (header comment: set it
            to the L2 cache size). Does not change the result (from code).
        STD_DEV_VAL: Standard deviation of the separable Gaussian mask (header comment);
            the mask size is ``1 + 2 * ceil(3 * sigma)`` (from code).
        LCE_WINDOW_SIZE: Local window size of the local contrast entropy filter (header
            comment). Positive odd.
        LS_WINDOW_SIZE: Window size of the local statistics (Lee) filter (from code).
            Positive odd.
        ESTIMATED_NOISE_STD_DEV: Estimated noise standard deviation of the Lee filter
            (from code; values whose square is below 1 are scaled by 255^2).
        SDROM_THRESHOLD_0: SDROM threshold T0 (header comment: recommended {4, 8, 12},
            T0 <= 15). The four thresholds must be positive and increasing.
        SDROM_THRESHOLD_1: SDROM threshold T1 (header comment: {15, 20, 25}).
        SDROM_THRESHOLD_2: SDROM threshold T2 (header comment: 40).
        SDROM_THRESHOLD_3: SDROM threshold T3 (header comment: 50).
        K_VALUE: ``k`` of the adaptive smoothing filter (header comment: the author
            recommends 6~10). Has no effect: the original passes its arguments in the
            wrong order, so every weight is ``exp(-0.0 * g) = 1`` (see the module
            docstring).
        ITERATION_NUMBER: Iterations of the adaptive smoothing filter (header comment).
        GIWS_WINDOW_SIZE: Window size of the gradient inverse weighted smoothing (header
            comment: positive odd).
        SEP_MEDIAN_WIN_SIZE: Window size of the separable median filter (header comment:
            positive odd).
        LUM_WINDOW_SIZE: Window size of the LUM filter (header comment: positive odd).
        LUM_K_VAL: ``k`` of the LUM filter (header comment: in ``[1, size^2 / 2]``).
        MAD_WINDOW_SIZE: Window size of the adaptive MAD filter (header comment: positive
            odd).
        A_VALUE: ``a`` of the adaptive MAD threshold (header comment: positive, the author
            recommends [10, 30]).
        B_VALUE: ``b`` of the adaptive MAD threshold (header comment: larger than
            ``A_VALUE``, recommended [60, 90]).
        MLV_WINDOW_SIZE: Window size of the mean of least variance filter (header comment:
            positive odd).
        MCV_WINDOWS_SIZE: Window size of the mean of least coefficient of variation filter
            (header comment: positive odd).
        MPV_WINDOW_SIZE: Window size of the modified peak-and-valley filter (header
            comment: positive odd).
        MEAN_WINDOW_SIZE: Window size of the arithmetic mean filter (header comment:
            positive odd).
        SIGMA_WINDOW_SIZE: Window size of the sigma filter (header comment: positive odd;
            the author recommends k >= 4 for 7 and k >= 3 for 5). Must be >= 3 (the
            fallback reads the 8-neighborhood).
        SIGMA_K_VALUE: ``k`` of the sigma filter (header comment: if more than ``k``
            neighbors satisfy the 2-sigma constraint their average is the output,
            otherwise the average of the 8 immediate neighbors; in ``[0, size^2)``).
        RAD_ITER_NUM: Iterations of the robust anisotropic diffusion (header comment).
        BRIGHTNESS_THRESHOLD: Brightness threshold of the SUSAN filter (header comment).
        DISTANCE_THRESHOLD: Spatial sigma of the SUSAN filter (header comment: sigma of
            the paper); the window is ``2 * (1 + int(1.5 * sigma)) + 1`` (from code).
        HMF_MASK_WIDTH: Mask width of the extended hybrid median filter (header comment).
        HMF_MASK_HEIGHT: Mask height of the extended hybrid median filter (header
            comment). Must be >= 2 (the anti-diagonal group is empty otherwise).
        GAUSSIAN_NOISE_DEVIATION: Variance of the tabulated Gaussian noise distribution
            (from code: used as ``2 * deviation`` in the exponent).
        GAUSSIAN_NOISE_MEAN: Offset added to the Gaussian noise (from code).
        GAUSSIAN_NOISE_LENGTH: Number of entries of the Gaussian noise table (from code).
            Must be >= 2.
        EXP_NOISE_DEVIATION: Variance of the exponential noise distribution (from code:
            ``std = sqrt(deviation)``).
        EXP_NOISE_MEAN: Offset added to the exponential noise (from code).
        EXP_NOISE_LENGTH: Number of entries of the exponential noise table (from code).
            Must be >= 2.
        POISSON_NOISE_DEVIATION: Poisson parameter lambda (from code).
        POISSON_NOISE_MEAN: Offset added to the Poisson noise (from code).
        POISSON_NOISE_LENGTH: Number of entries of the Poisson noise table (from code).
            Must be >= 2.
        UNIFORM_NOISE_DEVIATION: Variance of the uniform noise; the range is
            ``2 * int(sqrt(3 * deviation))`` (from code). The range must be >= 1.
        UNIFORM_NOISE_MEAN: Offset added to the uniform noise (from code).
        IMPULSE_NOISE_DEVIATION: Impulse probability numerator: a pixel is replaced when
            ``rand() % length < deviation`` (from code).
        IMPULSE_NOISE_LEVEL: Impulse values are ``rand() % level`` (from code). >= 1.
        IMPULSE_NOISE_LENGTH: Impulse probability denominator (from code). >= 1.
        SALT_AND_PEPPER_NOISE_DEVIATION: Salt-and-pepper probability numerator (from
            code).
        SALT_AND_PEPPER_NOISE_LEVEL: The "pepper" value is ``level - 1`` (from code).
        SALT_AND_PEPPER_NOISE_LENGTH: Salt-and-pepper probability denominator (from code).
            >= 1.
        MULTI_GAUSSIAN_NOISE_RANGE: Relative amplitude of the multiplicative Gaussian
            noise (from code).
        LAPLACIAN_NOISE_COEFFICIENT: Scale of the Laplacian noise (from code).
        ABVDF_WIN_SIZE: Window size of the ABVDF (header comment: positive odd).
        ABVDF_K_VAL: Number of pixels averaged by the ABVDF (header comment: in
            ``[1, size^2]``).
        ABVDF_TOLERANCE: Noise detection angle of the ABVDF (header comment: the author
            recommends 0.16).
        ACWDDF_WIN_SIZE: Window size of the ACWDDF (header comment: positive odd).
        ACWDDF_LAMBDA: Center weight parameter of the ACWDDF (header comment: in
            ``[1, size^2 / 2 - 1]``).
        ACWDDF_TOLERANCE: Noise detection threshold of the ACWDDF (header comment).
        ACWVDF_WIN_SIZE: Window size of the ACWVDF (header comment: positive odd).
        ACWVDF_LAMBDA: Center weight parameter of the ACWVDF (header comment: in
            ``[1, size^2 / 2 - 1]``).
        ACWVDF_TOLERANCE: Noise detection threshold of the ACWVDF (header comment).
        ACWVMF_WIN_SIZE: Window size of the ACWVMF (header comment: positive odd).
        ACWVMF_LAMBDA: Center weight parameter of the ACWVMF (header comment: in
            ``[1, size^2 / 2 - 1]``).
        ACWVMF_TOLERANCE: Noise detection threshold of the ACWVMF (header comment).
        AHDF_WIN_SIZE: Window size of the adaptive hybrid directional filter (header
            comment: positive odd).
        AMNFEK_WIN_SIZE: Window size of the AMNF with exponential kernel (header comment:
            positive odd).
        AMNFEK_K_VAL: Kernel width parameter of the AMNF with exponential kernel (header
            comment: recommended by the author).
        AMNFGK_WIN_SIZE: Window size of the AMNF with Gaussian kernel (header comment:
            positive odd).
        AMNFGK_K_VAL: Kernel width parameter of the AMNF with Gaussian kernel (header
            comment). The original truncates the width factor to ``int`` (0 for
            practical values; see the module docstring).
        ANNF_WIN_SIZE: Window size of the adaptive nearest neighbor filter (header
            comment: positive odd).
        ANNMF_WIN_SIZE: Window size of the adaptive nearest neighbor multichannel filter
            (header comment: positive odd).
        ASBVDFM_WIN_SIZE: Window size of the adaptive sigma BVDF based on the mean (header
            comment: positive odd).
        ASBVDFR_WIN_SIZE: Window size of the adaptive sigma BVDF based on the rank (header
            comment: positive odd).
    """

    MEDIAN_MASK_WIDTH: int = 3
    MEDIAN_MASK_HEIGHT: int = 3
    COSTANT_TIME_MEDIAN_RADUS: int = 1
    COSTANT_TIME_MEDIAN_MEMORY_SIZE: int = 512 * 1024
    STD_DEV_VAL: float = 1.2
    LCE_WINDOW_SIZE: int = 3
    LS_WINDOW_SIZE: int = 3
    ESTIMATED_NOISE_STD_DEV: float = 40.0
    SDROM_THRESHOLD_0: int = 12
    SDROM_THRESHOLD_1: int = 25
    SDROM_THRESHOLD_2: int = 40
    SDROM_THRESHOLD_3: int = 50
    K_VALUE: float = 6.0
    ITERATION_NUMBER: int = 2
    GIWS_WINDOW_SIZE: int = 5
    SEP_MEDIAN_WIN_SIZE: int = 3
    LUM_WINDOW_SIZE: int = 5
    LUM_K_VAL: int = 11
    MAD_WINDOW_SIZE: int = 5
    A_VALUE: int = 30
    B_VALUE: int = 90
    MLV_WINDOW_SIZE: int = 3
    MCV_WINDOWS_SIZE: int = 3
    MPV_WINDOW_SIZE: int = 5
    MEAN_WINDOW_SIZE: int = 3
    SIGMA_WINDOW_SIZE: int = 5
    SIGMA_K_VALUE: int = 3
    RAD_ITER_NUM: int = 5
    BRIGHTNESS_THRESHOLD: int = 50
    DISTANCE_THRESHOLD: float = 1.5
    HMF_MASK_WIDTH: int = 3
    HMF_MASK_HEIGHT: int = 3
    GAUSSIAN_NOISE_DEVIATION: float = 100.0
    GAUSSIAN_NOISE_MEAN: float = 0.0
    GAUSSIAN_NOISE_LENGTH: int = 1000
    EXP_NOISE_DEVIATION: float = 100.0
    EXP_NOISE_MEAN: float = 0.0
    EXP_NOISE_LENGTH: int = 1000
    POISSON_NOISE_DEVIATION: float = 100.0
    POISSON_NOISE_MEAN: float = 0.0
    POISSON_NOISE_LENGTH: int = 1000
    UNIFORM_NOISE_DEVIATION: float = 100.0
    UNIFORM_NOISE_MEAN: float = 0.0
    IMPULSE_NOISE_DEVIATION: float = 100.0
    IMPULSE_NOISE_LEVEL: int = 256
    IMPULSE_NOISE_LENGTH: int = 1000
    SALT_AND_PEPPER_NOISE_DEVIATION: float = 100.0
    SALT_AND_PEPPER_NOISE_LEVEL: int = 256
    SALT_AND_PEPPER_NOISE_LENGTH: int = 1000
    MULTI_GAUSSIAN_NOISE_RANGE: float = 0.3
    LAPLACIAN_NOISE_COEFFICIENT: float = -20.0
    ABVDF_WIN_SIZE: int = 3
    ABVDF_K_VAL: int = 8
    ABVDF_TOLERANCE: float = 0.16
    ACWDDF_WIN_SIZE: int = 3
    ACWDDF_LAMBDA: int = 2
    ACWDDF_TOLERANCE: float = 10.8
    ACWVDF_WIN_SIZE: int = 3
    ACWVDF_LAMBDA: int = 2
    ACWVDF_TOLERANCE: float = 0.19
    ACWVMF_WIN_SIZE: int = 3
    ACWVMF_LAMBDA: int = 2
    ACWVMF_TOLERANCE: float = 80.0
    AHDF_WIN_SIZE: int = 3
    AMNFEK_WIN_SIZE: int = 3
    AMNFEK_K_VAL: float = 0.33
    AMNFGK_WIN_SIZE: int = 3
    AMNFGK_K_VAL: float = 0.33
    ANNF_WIN_SIZE: int = 3
    ANNMF_WIN_SIZE: int = 3
    ASBVDFM_WIN_SIZE: int = 3
    ASBVDFR_WIN_SIZE: int = 3


def _cfg(config: NoiseRemovalConfig | None) -> NoiseRemovalConfig:
    return config if config is not None else NoiseRemovalConfig()


def _odd_window(name: str, value: int) -> int:
    value = int(value)
    if value < 1 or value % 2 == 0:
        raise ValueError(f"{name} must be a positive odd number, got {value}")
    return value


def _check_video_buffer(src: np.ndarray, what: str) -> None:
    h, w = src.shape[:2]
    if h * w > _VIDEO_WIDTH * _VIDEO_HEIGHT:
        raise ValueError(f"{what}: {w}x{h} exceeds the original's fixed {_VIDEO_WIDTH}x{_VIDEO_HEIGHT} "
                         f"work buffer (it would write past it)")


# ------------------------------------------------------------------ C conversion helpers
@njit(cache=True)
def _d2i32(x):
    """C ``(int)x`` for a double on x86-64 (``cvttsd2si`` 32-bit): truncation, NaN and
    out-of-range values give ``INT_MIN``."""
    if x > -2147483649.0 and x < 2147483648.0:
        return np.int64(int(x))
    return np.int64(-2147483648)


@njit(cache=True)
def _d2u8(x):
    """C ``(unsigned char)x`` / ``(char)x`` store of a double (32-bit ``cvttsd2si``, low byte)."""
    return np.uint8(_d2i32(x) & 0xFF)


@njit(cache=True)
def _d2u32(x):
    """C ``(unsigned)x`` for a double (64-bit ``cvttsd2si``, low 32 bits; NaN -> 0)."""
    if x >= -9223372036854775808.0 and x < 9223372036854775808.0:
        return np.int64(int(x)) & 0xFFFFFFFF
    return np.int64(0)


@njit(cache=True)
def _sat_round(x):
    """``SAT_UCHAR(ROUND(x))`` stored into ``unsigned char`` (``x`` double).

    ``ROUND`` is fully parenthesized, so the macro's ``(unsigned)`` cast applies to the
    whole rounded value; the selected double is then converted to ``unsigned char``.
    """
    r = x - 0.5 if x < 0.0 else x + 0.5
    if _d2u32(r) <= 255:
        return _d2u8(r)
    return np.uint8(255) if r > 0.0 else np.uint8(0)


@njit(cache=True)
def _sat_round_char(x, sat_hi):
    """``SAT_UCHAR(ROUND(x))`` stored into ``char`` (``IplImage::imageData``): like
    :func:`_sat_round`, but the saturated branch stores ``sat_hi`` (the reference build's
    value of the constant conversion ``(char)255.0``)."""
    r = x - 0.5 if x < 0.0 else x + 0.5
    if _d2u32(r) <= 255:
        return _d2u8(r)
    return np.uint8(sat_hi) if r > 0.0 else np.uint8(0)


@njit(cache=True)
def _sat_half(v):
    """``SAT_UCHAR(v + .5)`` stored into ``char`` (``IplImage::imageData``; unparenthesized
    macro argument: the ``(unsigned)`` cast binds to ``v`` only)."""
    t = v + 0.5
    if np.float64(_d2u32(v)) + 0.5 <= 255.0:
        return _d2u8(t)
    # Original quirk (reference build): the literal 255 of the macro becomes the double
    # 255.0, and GCC constant-folds the out-of-range conversion (char)255.0 to 127.
    return np.uint8(127) if t > 0.0 else np.uint8(0)


@njit(cache=True)
def _clamp_int(v):
    """``SAT_UCHAR(v)`` for an ``int`` value."""
    if v < 0:
        return np.uint8(0)
    if v > 255:
        return np.uint8(255)
    return np.uint8(v)


@njit(cache=True)
def _cdiv(a, b):
    """C integer division (truncation toward zero)."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q


# ------------------------------------------------------------------ selection / sorting helpers
@njit(cache=True)
def _select_kth(num_elems, k, data):
    """``SelectKthSmallest`` (quickselect, reorders ``data[:num_elems]``)."""
    low = 0
    high = num_elems - 1
    while True:
        if high <= low:
            return data[k]
        if high == low + 1:
            if data[low] > data[high]:
                t = data[low]
                data[low] = data[high]
                data[high] = t
            return data[k]
        middle = (low + high) // 2
        if data[middle] > data[high]:
            t = data[middle]
            data[middle] = data[high]
            data[high] = t
        if data[low] > data[high]:
            t = data[low]
            data[low] = data[high]
            data[high] = t
        if data[middle] > data[low]:
            t = data[middle]
            data[middle] = data[low]
            data[low] = t
        t = data[middle]
        data[middle] = data[low + 1]
        data[low + 1] = t
        ll = low + 1
        hh = high
        while True:
            ll += 1
            while data[low] > data[ll]:
                ll += 1
            hh -= 1
            while data[hh] > data[low]:
                hh -= 1
            if hh < ll:
                break
            t = data[ll]
            data[ll] = data[hh]
            data[hh] = t
        t = data[low]
        data[low] = data[hh]
        data[hh] = t
        if hh >= k:
            high = hh - 1
        if hh <= k:
            low = ll


@njit(cache=True)
def _find_median(num_elems, data):
    """``FindMedian``: element ``(n - 1) / 2`` of the ascending order."""
    return _select_kth(num_elems, (num_elems - 1) // 2, data)


@njit(cache=True)
def _quick_sort(data, left, right, stack):
    """``QuickSort`` (ascending, on ``unsigned char`` data).

    The original recursion ``QuickSort(left, j); QuickSort(i, right)`` is run with an
    explicit stack (``stack``: int64, at least ``right - left + 3`` entries) in the same
    order (Numba cannot load recursive functions from its cache); the partition steps
    are unchanged.
    """
    stack[0] = left
    stack[1] = right
    sp = 2
    while sp > 0:
        sp -= 2
        lo = stack[sp]
        hi = stack[sp + 1]
        i = lo
        j = hi
        x = data[(lo + hi) >> 1]
        while True:
            while data[i] < x and i < hi:
                i += 1
            while x < data[j] and j > lo:
                j -= 1
            if i <= j:
                y = data[i]
                data[i] = data[j]
                data[j] = y
                i += 1
                j -= 1
            if not i <= j:
                break
        if i < hi:                       # second recursive call: pushed first, runs last
            stack[sp] = i
            stack[sp + 1] = hi
            sp += 2
        if lo < j:
            stack[sp] = lo
            stack[sp + 1] = j
            sp += 2


@njit(cache=True)
def _bubble_sort(buf, window):
    """``BubbleSort``: sorts only ``buf[:window]``."""
    done = False
    while not done:
        done = True
        for k in range(window - 1):
            if buf[k] > buf[k + 1]:
                done = False
                r = buf[k + 1]
                buf[k + 1] = buf[k]
                buf[k] = r


@njit(cache=True)
def _insertion_sort(num_elems, data):
    """``InsertionSort`` (ascending)."""
    for j in range(1, num_elems):
        key = data[j]
        i = j - 1
        while i >= 0 and data[i] > key:
            data[i + 1] = data[i]
            i -= 1
        data[i + 1] = key


# ================================================================== gray filters
@njit(cache=True)
def _k_fast_gauss(src, coef, div, res):
    """``Run3by3GaussianFiltering`` / ``Run5by5GaussianFiltering``: separable integer
    convolution, neighbors outside the image skipped, ``convolution >> 4`` (``div`` 16)
    or ``convolution / 144``.

    The integer sums are exact, so the taps are accumulated row-wise (tap-major) instead
    of pixel by pixel; out-of-image taps are skipped as in the original.
    """
    h, w = src.shape
    n = coef.shape[0]
    half = n // 2
    hx = np.zeros((h, w), np.int32)                  # mHxConvolution
    for i in range(h):
        s = src[i]
        o = hx[i]
        for k in range(n):
            c = coef[k]
            d = k - half
            j0 = max(0, -d)
            j1 = min(w, w - d)
            for j in range(j0, j1):
                o[j] += c * np.int32(s[j + d])
    acc = np.zeros(w, np.int32)
    for i in range(h):
        acc[:] = 0
        for k in range(n):
            ii = i + k - half
            if ii < 0 or ii >= h:
                continue
            c = coef[k]
            r = hx[ii]
            for j in range(w):
                acc[j] += c * r[j]
        o = res[i]
        if div == 16:
            for j in range(w):
                o[j] = acc[j] >> 4                   # convolution >> 4
        else:
            for j in range(w):
                o[j] = acc[j] // 144                 # convolution / 144 (conv >= 0)


@njit(cache=True)
def _sort_kth_smallest(data, length):
    """``SortKthSmallest`` (Wirth): ``k = length/2 - 1`` for odd, ``length/2`` for even
    lengths; partially sorts ``data[:length]``."""
    lo = 0
    m = length - 1
    k = (length // 2 - 1) if length % 2 == 1 else length // 2
    while lo < m:
        x = np.int64(data[k])
        i = lo
        j = m
        while True:
            while data[i] < x:
                i += 1
            while x < data[j]:
                j -= 1
            if i <= j:
                t = data[i]
                data[i] = data[j]
                data[j] = t
                i += 1
                j -= 1
            if not i <= j:
                break
        if j < k:
            lo = i
        if k < i:
            m = j
    return data[k]


@njit(cache=True)
def _k_classical_median(src, mask_w, mask_h, res):
    h, w = src.shape
    mask = np.zeros(mask_w * mask_h, np.uint8)          # mMask
    for j in range(mask_h, h - mask_h):
        for i in range(mask_w, w - mask_w):
            cnt = -1
            for m in range(mask_h):
                for n in range(mask_w):
                    cnt += 1
                    mask[cnt] = src[m + j, n + i]
            # Original quirk: the last mask element (index cnt) is not part of the sort.
            res[j, i] = _sort_kth_smallest(mask, cnt)


@njit(cache=True)
def _ctmf_helper(src, dst, x0, n, m, r, pad_left, pad_right):
    """``CTMFHelper`` for one vertical stripe ``src[:, x0:x0 + n]`` (one channel)."""
    h_coarse = np.zeros(16 * n, np.int64)
    h_fine = np.zeros(16 * 16 * n, np.int64)
    hc = np.zeros(16, np.int64)                      # H[0].coarse
    hf = np.zeros((16, 16), np.int64)                # H[0].fine
    luc = np.zeros(16, np.int64)
    # First row initialization
    for j in range(n):
        x = np.int64(src[0, x0 + j])
        h_coarse[16 * j + (x >> 4)] += r + 1
        h_fine[16 * (n * (x >> 4) + j) + (x & 0xF)] += r + 1
    for i in range(r):
        for j in range(n):
            x = np.int64(src[i, x0 + j])
            h_coarse[16 * j + (x >> 4)] += 1
            h_fine[16 * (n * (x >> 4) + j) + (x & 0xF)] += 1
    t = 2 * r * r + 2 * r
    for i in range(m):
        # Update column histograms for entire row.
        row = max(0, i - r - 1)
        for j in range(n):
            x = np.int64(src[row, x0 + j])
            h_coarse[16 * j + (x >> 4)] -= 1
            h_fine[16 * (n * (x >> 4) + j) + (x & 0xF)] -= 1
        row = min(m - 1, i + r)
        for j in range(n):
            x = np.int64(src[row, x0 + j])
            h_coarse[16 * j + (x >> 4)] += 1
            h_fine[16 * (n * (x >> 4) + j) + (x & 0xF)] += 1
        # First column initialization
        for k in range(16):
            hc[k] = 0
            luc[k] = 0
            for b in range(16):
                hf[k, b] = 0
        if pad_left:
            for k in range(16):
                hc[k] += r * h_coarse[k]
        for j in range(r if pad_left else 2 * r):
            for k in range(16):
                hc[k] += h_coarse[16 * j + k]
        for k in range(16):
            for b in range(16):
                hf[k, b] += (2 * r + 1) * h_fine[16 * n * k + b]
        j_end = n if pad_right else n - r
        for j in range(0 if pad_left else r, j_end):
            jr = min(j + r, n - 1)
            for k in range(16):
                hc[k] += h_coarse[16 * jr + k]
            # Find median at coarse level
            s = 0
            k = 0
            while k < 16:
                s += hc[k]
                if s > t:
                    s -= hc[k]
                    break
                k += 1
            # Update corresponding histogram segment
            if luc[k] <= j - r:
                for b in range(16):
                    hf[k, b] = 0
                luc[k] = j - r
                while luc[k] < min(j + r + 1, n):
                    base = 16 * (n * k + luc[k])
                    for b in range(16):
                        hf[k, b] += h_fine[base + b]
                    luc[k] += 1
                if luc[k] < j + r + 1:
                    base = 16 * (n * k + (n - 1))
                    for b in range(16):
                        hf[k, b] += (j + r + 1 - n) * h_fine[base + b]
                    luc[k] = j + r + 1
            else:
                while luc[k] < j + r + 1:
                    base = 16 * (n * k + max(luc[k] - 2 * r - 1, 0))
                    base2 = 16 * (n * k + min(luc[k], n - 1))
                    for b in range(16):
                        hf[k, b] -= h_fine[base + b]
                        hf[k, b] += h_fine[base2 + b]
                    luc[k] += 1
            jl = max(j - r, 0)
            for kk in range(16):
                hc[kk] -= h_coarse[16 * jl + kk]
            # Find median in segment
            for b in range(16):
                s += hf[k, b]
                if s > t:
                    dst[i, x0 + j] = 16 * k + b
                    break


@njit(cache=True)
def _k_snn(src, res):
    h, w = src.shape
    for ir in range(1, h - 1):
        for ic in range(1, w - 1):
            c = np.int64(src[ir, ic])
            out = 0
            a = np.int64(src[ir, ic - 1])
            b = np.int64(src[ir, ic + 1])
            out += a if abs(c - a) < abs(c - b) else b
            a = np.int64(src[ir - 1, ic - 1])
            b = np.int64(src[ir + 1, ic + 1])
            out += a if abs(c - a) < abs(c - b) else b
            a = np.int64(src[ir - 1, ic])
            b = np.int64(src[ir + 1, ic])
            out += a if abs(c - a) < abs(c - b) else b
            a = np.int64(src[ir - 1, ic + 1])
            b = np.int64(src[ir + 1, ic - 1])
            out += a if abs(c - a) < abs(c - b) else b
            # Original quirk: the result is stored one pixel up and to the left.
            res[ir - 1, ic - 1] = out // 4


@njit(cache=True, error_model="numpy")
def _k_lce(src, win, res):
    h, w = src.shape
    half = win // 2
    cnt_all = win * win
    critical = 1.0 / np.float64(cnt_all)
    center = cnt_all // 2
    data = np.zeros(cnt_all, np.int64)
    for ir in range(half, h - half):
        for ic in range(half, w - half):
            count = 0
            s = 0
            for iwr in range(ir - half, ir + half + 1):
                for iwc in range(ic - half, ic + half + 1):
                    v = np.int64(src[iwr, iwc])
                    data[count] = v
                    s += v
                    count += 1
            mean = s / np.float64(cnt_all)
            delta = 0.0
            for ik in range(cnt_all):
                delta += abs(data[ik] - mean)
            if abs(data[center] - mean) >= delta * critical:
                res[ir, ic] = _find_median(cnt_all, data)
            else:
                res[ir, ic] = data[center]


@njit(cache=True)
def _win_sums(src, ir, ic, half):
    """Sum and sum of squares of the window (exact int; explicit for 3x3)."""
    s = 0
    sq = 0
    if half == 1:
        for iwr in range(ir - 1, ir + 2):
            r = src[iwr]
            a = np.int64(r[ic - 1])
            b = np.int64(r[ic])
            c = np.int64(r[ic + 1])
            s += a + b + c
            sq += a * a + b * b + c * c
        return s, sq
    for iwr in range(ir - half, ir + half + 1):
        for iwc in range(ic - half, ic + half + 1):
            g = np.int64(src[iwr, iwc])
            s += g
            sq += g * g
    return s, sq


@njit(cache=True, error_model="numpy")
def _k_lee3(src, noise_var, res):
    """``RunLocalStatisticFiltering`` with a 3x3 window (row views, same arithmetic)."""
    h, w = src.shape
    for ir in range(1, h - 1):
        r0 = src[ir - 1]
        r1 = src[ir]
        r2 = src[ir + 1]
        o = res[ir]
        for ic in range(1, w - 1):
            s = 0
            sq = 0
            for r in (r0, r1, r2):
                a = np.int32(r[ic - 1])
                b = np.int32(r[ic])
                c = np.int32(r[ic + 1])
                s += a + b + c
                sq += a * a + b * b + c * c
            mean = s / 9.0
            var = (sq / 9.0) - mean * mean
            if abs(var) < _DBL_EPSILON:
                o[ic] = r1[ic]
            elif noise_var < var:
                o[ic] = _d2u8((1.0 - noise_var / var) * (np.float64(r1[ic]) - mean) + mean)
            else:
                o[ic] = _d2u8(mean)


@njit(cache=True, error_model="numpy")
def _k_lee(src, win, noise_var, res):
    h, w = src.shape
    half = win // 2
    cnt_all = win * win
    for ir in range(half, h - half):
        for ic in range(half, w - half):
            s, sq = _win_sums(src, ir, ic, half)
            mean = s / np.float64(cnt_all)
            var = (sq / np.float64(cnt_all)) - mean * mean
            if abs(var) < _DBL_EPSILON:
                res[ir, ic] = src[ir, ic]
            elif noise_var < var:
                res[ir, ic] = _d2u8((1.0 - noise_var / var) * (np.float64(src[ir, ic]) - mean) + mean)
            else:
                res[ir, ic] = _d2u8(mean)


@njit(cache=True)
def _k_sdrom(src, t0, t1, t2, t3, res):
    h, w = src.shape
    d = np.zeros(9, np.int64)
    for ir in range(1, h - 1):
        for ic in range(1, w - 1):
            count = 0
            for iwr in range(ir - 1, ir + 2):
                for iwc in range(ic - 1, ic + 2):
                    d[count] = src[iwr, iwc]
                    count += 1
            center = d[4]
            d[4] = d[8]                          # exclude the center pixel
            _insertion_sort(8, d)
            rom = np.int64(int(0.5 * np.float64(d[3] + d[4])))
            if center <= rom:
                if (d[0] - center) < t0 and (d[1] - center) < t1 and (d[2] - center) < t2 and (d[3] - center) < t3:
                    res[ir, ic] = center
                else:
                    res[ir, ic] = rom
            else:
                if (center - d[7]) < t0 and (center - d[6]) < t1 and (center - d[5]) < t2 and (center - d[4]) < t3:
                    res[ir, ic] = center
                else:
                    res[ir, ic] = rom


@njit(cache=True, error_model="numpy")
def _k_adaptive_smooth(src, iters, term_arg, res):
    """``RunAdaptiveSmoothingFiltering``. ``term_arg`` is the value the original passes as
    ``term`` to ``RunFilterAdaptiveSmooth`` (its local ``weight`` = 0.0, see the module
    docstring)."""
    h, w = src.shape
    dsrc = np.empty((h, w), np.float64)
    # Original: dDstImage is malloc'ed and only its interior is ever written; the
    # unwritten border is modeled as 0 (see the module docstring).
    ddst = np.zeros((h, w), np.float64)
    for y in range(h):
        for x in range(w):
            dsrc[y, x] = np.float64(src[y, x])
    for _ in range(iters):
        for ir in range(2, h - 2):
            for ic in range(2, w - 2):
                wsum = 0.0
                csum = 0.0
                for r in range(ir - 1, ir + 2):
                    for c in range(ic - 1, ic + 2):
                        gr = dsrc[r + 1, c] - dsrc[r - 1, c]
                        gc = dsrc[r, c + 1] - dsrc[r, c - 1]
                        wt = math.exp(-term_arg * (gr * gr + gc * gc))
                        wsum += wt
                        csum += wt * dsrc[r, c]
                ddst[ir, ic] = csum / wsum
        for y in range(h):
            for x in range(w):
                dsrc[y, x] = ddst[y, x]
    for y in range(h):
        for x in range(w):
            res[y, x] = _sat_round(np.float64(_d2i32(ddst[y, x])))


@njit(cache=True, error_model="numpy")
def _k_giws(src, win, res):
    h, w = src.shape
    half = win // 2
    for ir in range(half, h - half):
        for ic in range(half, w - half):
            c = np.int64(src[ir, ic])
            csum = 0.0
            wsum = 0.0
            for iwr in range(ir - half, ir + half + 1):
                for iwc in range(ic - half, ic + half + 1):
                    v = np.int64(src[iwr, iwc])
                    if v == c:
                        wt = 2.0
                    else:
                        wt = 1.0 / np.float64(abs(v - c))
                    csum += wt * np.float64(v)
                    wsum += wt
            res[ir, ic] = _d2u8(csum / wsum)


@njit(cache=True)
def _k_running_median(src, win, res):
    h, w = src.shape
    half = win // 2
    med_idx = (win * win) // 2
    histo = np.zeros(256, np.int64)
    c_begin = half + 1
    for ir in range(half, h - half):
        wr0 = ir - half
        for b in range(256):
            histo[b] = 0
        for iwr in range(wr0, wr0 + win):
            for iwc in range(win):
                histo[src[iwr, iwc]] += 1
        med = 0
        lt = 0
        # Original quirk: the do-while always counts histo[0] first, so a median of 0
        # in the first window of a row is reported as 1.
        lt += histo[med]
        med += 1
        while lt + histo[med] <= med_idx:
            lt += histo[med]
            med += 1
        res[ir, half] = med
        for ic in range(c_begin, w - half):
            for iwr in range(wr0, wr0 + win):
                out_v = src[iwr, ic - c_begin]
                in_v = src[iwr, ic + half]
                if out_v < med:
                    lt -= 1
                if in_v < med:
                    lt += 1
                histo[out_v] -= 1
                histo[in_v] += 1
            if med_idx < lt:
                med -= 1
                lt -= histo[med]
                while lt > med_idx:
                    med -= 1
                    lt -= histo[med]
            else:
                while lt + histo[med] <= med_idx:
                    lt += histo[med]
                    med += 1
            res[ir, ic] = med


@njit(cache=True)
def _med3(a, b, c):
    """Median of three integers (the value ``FindMedian(3, ...)`` selects)."""
    return max(min(a, b), min(max(a, b), c))


@njit(cache=True)
def _k_separable_median(src, win, res):
    h, w = src.shape
    half = win // 2
    if win == 3:
        # FindMedian of 3 values returns their median; computed branch-free here (the
        # value is unique, verified against _select_kth in the tests).
        for ir in range(1, h - 1):
            r0 = src[ir - 1]
            r1 = src[ir]
            r2 = src[ir + 1]
            o = res[ir]
            for ic in range(1, w - 1):
                m0 = _med3(np.int64(r0[ic - 1]), np.int64(r0[ic]), np.int64(r0[ic + 1]))
                m1 = _med3(np.int64(r1[ic - 1]), np.int64(r1[ic]), np.int64(r1[ic + 1]))
                m2 = _med3(np.int64(r2[ic - 1]), np.int64(r2[ic]), np.int64(r2[ic + 1]))
                o[ic] = _med3(m0, m1, m2)
        return
    row_data = np.zeros(win, np.int64)
    row_med = np.zeros(win, np.int64)
    for ir in range(half, h - half):
        for ic in range(half, w - half):
            for iwr in range(win):
                count = 0
                for iwc in range(ic - half, ic + half + 1):
                    row_data[count] = src[ir - half + iwr, iwc]
                    count += 1
                row_med[iwr] = _find_median(win, row_data)
            res[ir, ic] = _find_median(win, row_med)


@njit(cache=True)
def _median_of_three(a, b, c):
    """``FindMedianInThree``."""
    if a <= b:
        if b <= c:
            return b
        return c if a <= c else a
    if a <= c:
        return a
    return c if b <= c else b


@njit(cache=True)
def _k_lum(src, win, k_value, res):
    h, w = src.shape
    half = win // 2
    cnt_all = win * win
    idx_mid = cnt_all // 2
    idx_up = cnt_all - k_value - 1
    data = np.zeros(cnt_all, np.int64)
    for ir in range(half, h - half):
        for ic in range(half, w - half):
            count = 0
            for iwr in range(ir - half, ir + half + 1):
                for iwc in range(ic - half, ic + half + 1):
                    data[count] = src[iwr, iwc]
                    count += 1
            middle = data[idx_mid]
            _insertion_sort(cnt_all, data)
            res[ir, ic] = _median_of_three(data[k_value], middle, data[idx_up])


@njit(cache=True)
def _k_adaptive_mad(src, win, a_value, b_value, res):
    h, w = src.shape
    half = win // 2
    cnt_all = win * win
    center = cnt_all // 2
    term = (b_value - a_value) / np.float64(b_value)
    data = np.zeros(cnt_all, np.int64)
    for ir in range(half, h - half):
        for ic in range(half, w - half):
            count = 0
            for iwr in range(ir - half, ir + half + 1):
                for iwc in range(ic - half, ic + half + 1):
                    data[count] = src[iwr, iwc]
                    count += 1
            cval = data[center]
            med = _find_median(cnt_all, data)
            for ik in range(cnt_all):
                data[ik] = abs(data[ik] - med)
            cdev = abs(cval - med)
            mad = _find_median(cnt_all, data)
            if mad >= b_value:
                thr = np.int64(a_value)
            else:
                thr = _d2i32(a_value + term * np.float64(mad))
            res[ir, ic] = med if cdev >= thr else cval


@njit(cache=True, error_model="numpy")
def _k_mean_least_var(src, win, coeff, res):
    """``RunMeanLeastVarianceFiltering`` (``coeff`` False) and
    ``RunMeanLeastCoefficientVarianceFiltering`` (``coeff`` True)."""
    h, w = src.shape
    half = win // 2
    cnt_all = win * win
    # Original: both maps are malloc'ed and only their interior is written, but the
    # second pass reads the border too; the unwritten values are modeled as 0.
    mean_img = np.zeros((h, w), np.float64)
    var_img = np.zeros((h, w), np.float64)
    for ir in range(half, h - half):
        for ic in range(half, w - half):
            s, sq = _win_sums(src, ir, ic, half)
            mean = s / np.float64(cnt_all)
            mean_img[ir, ic] = mean
            if coeff:
                var_img[ir, ic] = ((sq / np.float64(cnt_all)) - mean * mean) / (mean * mean)
            else:
                var_img[ir, ic] = (sq / np.float64(cnt_all)) - mean * mean
    mean_min = _DBL_MIN              # declared once outside the loops in the original
    for ir in range(half, h - half):
        for ic in range(half, w - half):
            min_v = _DBL_MAX
            for iwr in range(ir - half, ir + half + 1):
                for iwc in range(ic - half, ic + half + 1):
                    if var_img[iwr, iwc] < min_v:
                        min_v = var_img[iwr, iwc]
                        mean_min = mean_img[iwr, iwc]
            res[ir, ic] = _d2u8(mean_min)


@njit(cache=True)
def _k_mpv(img, win):
    """``RunModifiedPeakAndValleyFiltering``: works in place on ``img`` (the original
    modifies its input, so later windows see already filtered pixels)."""
    h, w = img.shape
    half = win // 2
    cnt_all = win * win
    center = cnt_all // 2
    data = np.zeros(cnt_all, np.int64)
    for ir in range(half, h - half):
        for ic in range(half, w - half):
            count = 0
            for iwr in range(ir - half, ir + half + 1):
                for iwc in range(ic - half, ic + half + 1):
                    data[count] = img[iwr, iwc]
                    count += 1
            mn = 256
            mx = -1
            for ik in range(cnt_all):
                if ik != center:
                    if data[ik] < mn:
                        mn = data[ik]
                    if mx < data[ik]:
                        mx = data[ik]
            cval = data[center]
            if mn < cval and cval < mx:
                img[ir, ic] = cval
            else:
                p_min = 256
                p_max = -1
                for ik in range(center):
                    e = data[ik]
                    lv = data[cnt_all - 1 - ik]
                    if lv < e:
                        e, lv = lv, e
                    if p_max < e:
                        p_max = e
                    if lv < p_min:
                        p_min = lv
                img[ir, ic] = _d2u8(0.5 * np.float64(p_min + p_max) + 0.5)


@njit(cache=True)
def _k_mean(src, win, res):
    h, w = src.shape
    half = win // 2
    term = 1.0 / np.float64(win * win)
    for ir in range(half, h - half):
        for ic in range(half, w - half):
            s = 0
            for iwr in range(ir - half, ir + half + 1):
                for iwc in range(ic - half, ic + half + 1):
                    s += np.int64(src[iwr, iwc])
            res[ir, ic] = _d2u8(term * np.float64(s) + 0.5)


@njit(cache=True)
def _k_sigma(src, win, k_value, res):
    h, w = src.shape
    half = win // 2
    cnt_all = win * win
    data = np.zeros(cnt_all, np.int64)
    for ir in range(half, h - half):
        for ic in range(half, w - half):
            count = 0
            s = 0
            sq = 0
            for iwr in range(ir - half, ir + half + 1):
                for iwc in range(ic - half, ic + half + 1):
                    v = np.int64(src[iwr, iwc])
                    data[count] = v
                    s += v
                    sq += v * v
                    count += 1
            two_sigma = 2.0 * (math.sqrt(np.float64(cnt_all * sq - s * s)) / cnt_all)
            cval = np.int64(src[ir, ic])
            sig_count = 0
            sig_sum = s
            for ik in range(cnt_all):
                if abs(data[ik] - cval) < two_sigma:
                    sig_count += 1
                else:
                    sig_sum -= data[ik]
            if sig_count > k_value:
                res[ir, ic] = sig_sum // sig_count
            elif win == 3:
                res[ir, ic] = (s - cval) // 8
            else:
                t = (np.int64(src[ir - 1, ic - 1]) + np.int64(src[ir - 1, ic]) + np.int64(src[ir - 1, ic + 1])
                     + np.int64(src[ir, ic - 1]) + np.int64(src[ir, ic + 1]) + np.int64(src[ir + 1, ic - 1])
                     + np.int64(src[ir + 1, ic]) + np.int64(src[ir + 1, ic + 1]))
                res[ir, ic] = t // 8


@njit(cache=True)
def _median_abs_dev(src):
    """``CalculateMedianAbsoluteDeviation`` (4-neighbor gradients of the interior)."""
    h, w = src.shape
    n = 4 * (h - 2) * (w - 2)
    grad = np.empty(n, np.int64)
    absg = np.empty(n, np.int64)
    idx = 0
    for ir in range(1, h - 1):
        for ic in range(1, w - 1):
            c = np.int64(src[ir, ic])
            grad[idx] = np.int64(src[ir, ic - 1]) - c
            grad[idx + 1] = np.int64(src[ir - 1, ic]) - c
            grad[idx + 2] = np.int64(src[ir, ic + 1]) - c
            grad[idx + 3] = np.int64(src[ir + 1, ic]) - c
            idx += 4
    for ik in range(n):
        absg[ik] = abs(grad[ik])
    med = _find_median(n, absg)
    for ik in range(n):
        grad[ik] = abs(grad[ik] - med)
    return _find_median(n, grad)


@njit(cache=True)
def _tukey(x, sigma):
    if abs(x) < sigma:
        ratio = x / sigma
        term = 1.0 - ratio * ratio
        return x * term * term
    return 0.0


@njit(cache=True, error_model="numpy")
def _k_robust_aniso(src, iters, res):
    h, w = src.shape
    dsrc = np.empty((h, w), np.float64)
    # Original: dDstImage is malloc'ed and only its interior is written; the border is
    # modeled as 0 (see the module docstring).
    ddst = np.zeros((h, w), np.float64)
    for y in range(h):
        for x in range(w):
            dsrc[y, x] = np.float64(src[y, x])
    mad = _median_abs_dev(src)
    sigma_e = 1.4826 * np.float64(mad)
    sigma = sigma_e * math.sqrt(5.0)
    lam = 0.25 * (1.0 / _tukey(sigma_e, sigma))
    for _ in range(iters):
        for ir in range(1, h - 1):
            for ic in range(1, w - 1):
                c = dsrc[ir, ic]
                ddst[ir, ic] = c + lam * (_tukey(dsrc[ir, ic - 1] - c, sigma) + _tukey(dsrc[ir - 1, ic] - c, sigma)
                                          + _tukey(dsrc[ir, ic + 1] - c, sigma) + _tukey(dsrc[ir + 1, ic] - c, sigma))
        for y in range(h):
            for x in range(w):
                dsrc[y, x] = ddst[y, x]
    for y in range(h):
        for x in range(w):
            d = ddst[y, x]
            res[y, x] = _clamp_int(_d2i32(d - 0.5 if d < 0.0 else d + 0.5))


@njit(cache=True)
def _median9(p):
    """``FindMedian9`` (sorting network, reorders ``p``)."""
    for a, b in ((1, 2), (4, 5), (7, 8), (0, 1), (3, 4), (6, 7), (1, 2), (4, 5), (7, 8), (0, 3),
                 (5, 8), (4, 7), (3, 6), (1, 4), (2, 5), (4, 7), (4, 2), (6, 4), (4, 2)):
        if p[a] > p[b]:
            t = p[a]
            p[a] = p[b]
            p[b] = t
    return p[4]


@njit(cache=True, error_model="numpy")
def _k_susan(src, half, bright, dist, res):
    """``RunSUSANFiltering``; ``bright[d + 255]`` is the brightness weight of difference
    ``d``, ``dist`` the (2*half+1)^2 distance weights."""
    h, w = src.shape
    p = np.zeros(9, np.int64)
    for ir in range(half, h - half):
        for ic in range(half, w - half):
            c = np.int64(src[ir, ic])
            csum = -np.float64(c)
            wsum = -1.0
            for iwr in range(-half, half + 1):
                for iwc in range(-half, half + 1):
                    v = np.int64(src[ir + iwr, ic + iwc])
                    cw = dist[iwr + half, iwc + half] * bright[v - c + 255]
                    csum += cw * np.float64(v)
                    wsum += cw
            if not abs(wsum) < _DBL_EPSILON:
                res[ir, ic] = _d2u8(csum / wsum)
            else:
                p[0] = src[ir - 1, ic - 1]
                p[1] = src[ir - 1, ic]
                p[2] = src[ir - 1, ic + 1]
                p[3] = src[ir, ic - 1]
                p[4] = c
                p[5] = src[ir, ic + 1]
                p[6] = src[ir + 1, ic - 1]
                p[7] = src[ir + 1, ic]
                p[8] = src[ir + 1, ic + 1]
                res[ir, ic] = _median9(p)


@njit(cache=True)
def _hybrid_groups(src, j, i, mask_w, mask_h, buf1, buf2):
    """Diagonal / anti-diagonal groups of the mask at (j, i); returns (cnt1, cnt2, center)."""
    cnt1 = -1
    cnt2 = -1
    for m in range(mask_h):
        for n in range(mask_w):
            if m == n:
                cnt1 += 1
                buf1[cnt1] = src[m + j, n + i]
            elif m + n == mask_h - 1:
                cnt2 += 1
                buf2[cnt2] = src[m + j, n + i]
    return cnt1, cnt2, src[(mask_h >> 1) + j, (mask_w >> 1) + i]


@njit(cache=True)
def _k_hybrid_median(src, mask_w, mask_h, extended, res):
    """``RunExtendedHybridMedianFiltering`` (``extended``) / ``RunBasicHybridMedianFiltering``."""
    h, w = src.shape
    buf1 = np.zeros(mask_h, np.uint8)
    buf2 = np.zeros(mask_h, np.uint8)
    tmp = np.zeros(3, np.uint8)
    stack = np.empty(mask_h + 8, np.int64)
    for j in range(h - mask_h):
        for i in range(w - mask_w):
            cnt1, cnt2, center = _hybrid_groups(src, j, i, mask_w, mask_h, buf1, buf2)
            _quick_sort(buf1, 0, cnt1, stack)
            _quick_sort(buf2, 0, cnt2, stack)
            tmp[0] = buf1[cnt1 >> 1]
            tmp[1] = buf2[cnt2 >> 1]
            tmp[2] = center
            _quick_sort(tmp, 0, 2, stack)
            if extended:
                # FindHybridValue
                med = np.int64(tmp[1])
                ave = np.float32(np.float32(np.int64(tmp[0]) + np.int64(tmp[1]) + np.int64(tmp[2])) / np.float32(3.0))
                ave_i = np.int64(int(ave))
                msum = 0
                asum = 0
                for k in range(3):
                    msum += abs(np.int64(tmp[k]) - med)
                    asum += abs(np.int64(tmp[k]) - ave_i)
                res[j, i] = _clamp_int(ave_i if msum > asum else med)
            else:
                res[j, i] = tmp[1]


@njit(cache=True)
def _k_multi_stage_median(src, res):
    h, w = src.shape
    z1 = np.zeros(3, np.int64)
    z2 = np.zeros(3, np.int64)
    z3 = np.zeros(3, np.int64)
    z4 = np.zeros(3, np.int64)
    y5 = np.zeros(5, np.int64)
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            for j in range(3):
                z1[j] = src[y, x + j - 1]
                z2[j] = src[y + j - 1, x]
                z3[j] = src[y - j + 1, x - j + 1]
                z4[j] = src[y - j + 1, x + j - 1]
            _bubble_sort(z1, 3)
            _bubble_sort(z2, 3)
            _bubble_sort(z3, 3)
            _bubble_sort(z4, 3)
            y5[0] = z1[1]
            y5[1] = z2[1]
            y5[2] = z3[1]
            y5[3] = z4[1]
            y5[4] = src[y, x]
            _bubble_sort(y5, 3)              # Original quirk: only the first 3 of 5 are sorted.
            res[y, x] = y5[2]


@njit(cache=True)
def _k_weighted_median(src, res):
    h, w = src.shape
    buf = np.zeros(9, np.int64)
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            pos = 0
            for i in range(3):
                for j in range(3):
                    wt = 3 if (i == 1 and j == 1) else 1
                    buf[pos] = np.int64(src[y + i - 1, x + j - 1]) * wt
                    pos += 1
            _bubble_sort(buf, 9)
            res[y, x] = buf[4] & 0xFF            # int -> unsigned char (wraps above 255)


@njit(cache=True)
def _sum3(r0, r1, r2, i):
    """Sum of the 3x3 neighborhood of column ``i`` given the three row views (exact int)."""
    return (np.int64(r0[i - 1]) + np.int64(r0[i]) + np.int64(r0[i + 1]) + np.int64(r1[i - 1]) + np.int64(r1[i])
            + np.int64(r1[i + 1]) + np.int64(r2[i - 1]) + np.int64(r2[i]) + np.int64(r2[i + 1]))


@njit(cache=True)
def _k_box_mean3(src, res):
    """``RunMeanFiltering1`` method 0 (explicit 3x3 sum as in the original)."""
    h, w = src.shape
    for j in range(1, h - 1):
        r0 = src[j - 1]
        r1 = src[j]
        r2 = src[j + 1]
        o = res[j]
        for i in range(1, w - 1):
            v = int(np.float64(_sum3(r0, r1, r2, i)) / 9.0 + 0.5)     # 0.5 <= value <= 255.5
            o[i] = v if v <= 255 else 255


@njit(cache=True)
def _k_weighted_mean3(src, res):
    """``RunWeightedMeanFiltering`` method 0: [1 2 1; 2 4 2; 1 2 1] / 16."""
    h, w = src.shape
    for j in range(1, h - 1):
        r0 = src[j - 1]
        r1 = src[j]
        r2 = src[j + 1]
        o = res[j]
        for i in range(1, w - 1):
            t = (np.int64(r0[i - 1]) + 2 * np.int64(r0[i]) + np.int64(r0[i + 1]) + 2 * np.int64(r1[i - 1])
                 + 4 * np.int64(r1[i]) + 2 * np.int64(r1[i + 1]) + np.int64(r2[i - 1]) + 2 * np.int64(r2[i])
                 + np.int64(r2[i + 1]))
            v = int(np.float64(t) / 16.0 + 0.5)
            o[i] = v if v <= 255 else 255


@njit(cache=True)
def _k_weighted_mean5(src, res):
    """``RunWeightedMeanFiltering`` method 1: binomial 5x5 / 256."""
    h, w = src.shape
    for j in range(2, h - 2):
        r0 = src[j - 2]
        r1 = src[j - 1]
        r2 = src[j]
        r3 = src[j + 1]
        r4 = src[j + 2]
        o = res[j]
        for i in range(2, w - 2):
            t = (np.int64(r0[i - 2]) + 4 * np.int64(r0[i - 1]) + 6 * np.int64(r0[i]) + 4 * np.int64(r0[i + 1])
                 + np.int64(r0[i + 2])
                 + 4 * np.int64(r1[i - 2]) + 16 * np.int64(r1[i - 1]) + 24 * np.int64(r1[i]) + 16 * np.int64(r1[i + 1])
                 + 4 * np.int64(r1[i + 2])
                 + 6 * np.int64(r2[i - 2]) + 24 * np.int64(r2[i - 1]) + 36 * np.int64(r2[i]) + 24 * np.int64(r2[i + 1])
                 + 6 * np.int64(r2[i + 2])
                 + 4 * np.int64(r3[i - 2]) + 16 * np.int64(r3[i - 1]) + 24 * np.int64(r3[i]) + 16 * np.int64(r3[i + 1])
                 + 4 * np.int64(r3[i + 2])
                 + np.int64(r4[i - 2]) + 4 * np.int64(r4[i - 1]) + 6 * np.int64(r4[i]) + 4 * np.int64(r4[i + 1])
                 + np.int64(r4[i + 2]))
            v = int(np.float64(t) / 256.0 + 0.5)
            o[i] = v if v <= 255 else 255


@njit(cache=True)
def _k_mean3(src, term, res):
    """``RunMeanFiltering`` with a 3x3 window: ``(uchar)(term * sum + 0.5)``."""
    h, w = src.shape
    for ir in range(1, h - 1):
        r0 = src[ir - 1]
        r1 = src[ir]
        r2 = src[ir + 1]
        o = res[ir]
        for ic in range(1, w - 1):
            o[ic] = np.uint8(int(term * np.float64(_sum3(r0, r1, r2, ic)) + 0.5))


@njit(cache=True)
def _k_box_mean(src, half, div, res):
    """``RunMeanFiltering1``: ``SAT_UCHAR((int)(sum / div + 0.5))`` on a (2*half+1)^2 box."""
    h, w = src.shape
    for j in range(half, h - half):
        for i in range(half, w - half):
            t = 0
            for a in range(-half, half + 1):
                for b in range(-half, half + 1):
                    t += np.int64(src[j + a, i + b])
            res[j, i] = _clamp_int(_d2i32(np.float64(t) / div + 0.5))


@njit(cache=True)
def _collect_mask(src, j, i, mask_w, mask_h, mask):
    cnt = -1
    for m in range(mask_h):
        for n in range(mask_w):
            cnt += 1
            mask[cnt] = src[m + j, n + i]
    return cnt


@njit(cache=True, error_model="numpy")
def _k_alpha_trimmed(src, mask_w, mask_h, alpha, res):
    h, w = src.shape
    length = mask_w * mask_h
    mask = np.zeros(length, np.uint8)
    stack = np.empty(length + 8, np.int64)
    index = _d2i32(alpha * length)
    for j in range(h - mask_h):
        for i in range(w - mask_w):
            cnt = _collect_mask(src, j, i, mask_w, mask_h, mask)
            _quick_sort(mask, 0, cnt, stack)
            s = 0.0
            for m in range(index, length - index):
                s += np.float64(mask[m])
            var = s / (length - 2.0 * index)
            res[j, i] = _clamp_int(_d2i32(var + 0.5))


@njit(cache=True)
def _k_order_stat(src, mask_w, mask_h, which, res):
    """Minimum (0), maximum (1) and "mid point" (2: element ``cnt / 2``) filters."""
    h, w = src.shape
    mask = np.zeros(mask_w * mask_h, np.uint8)
    stack = np.empty(mask_w * mask_h + 8, np.int64)
    for j in range(h - mask_h):
        for i in range(w - mask_w):
            cnt = _collect_mask(src, j, i, mask_w, mask_h, mask)
            _quick_sort(mask, 0, cnt, stack)
            if which == 0:
                res[j, i] = mask[0]
            elif which == 1:
                res[j, i] = mask[cnt]
            else:
                res[j, i] = mask[cnt // 2]


@njit(cache=True)
def _k_l_filter(src, coef, res):
    h, w = src.shape
    buf = np.zeros(9, np.int64)
    zero = np.float32(0.0)
    top = np.float32(255.0)
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            for i in range(3):
                for j in range(3):
                    buf[3 * i + j] = src[y + i - 1, x + j - 1]
            _bubble_sort(buf, 9)
            s = zero
            for i in range(9):
                s = np.float32(s + np.float32(coef[i] * np.float32(buf[i])))
            if s < zero:
                s = zero
            elif s > top:
                s = top
            res[y, x] = np.uint8(int(s))


@njit(cache=True, error_model="numpy")
def _k_mmse(src, mask_w, mask_h, noise_var, res):
    h, w = src.shape
    length = mask_w * mask_h
    mask = np.zeros(length, np.uint8)
    for j in range(h - mask_h):
        for i in range(w - mask_w):
            s = 0.0
            cnt = -1
            for m in range(mask_h):
                for n in range(mask_w):
                    cnt += 1
                    mask[cnt] = src[m + j, n + i]
                    s += np.float64(src[m + j, n + i])
            avg = s / length
            s = 0.0
            for m in range(length):
                d = np.float64(mask[m]) - avg
                s += d * d                           # pow(d, 2): the correctly rounded square
            var = s / length
            ratio = noise_var / var
            if ratio > 1.0:
                var = avg
            else:
                var = (1.0 - ratio) * np.float64(mask[length // 2]) + ratio * avg
            res[j, i] = _clamp_int(_d2i32(var + 0.5))


# ================================================================== noise generation
@njit(cache=True)
def _get_noise(prob, length, state, ptr):
    """``GetNoise``: binary search of ``1 + rand() % (length - 1)`` in ``prob * length``."""
    low = 0
    mid = (length - 1) // 2
    high = length - 1
    rnd = 1 + _rand_next(state, ptr) % (length - 1)
    while low < high:
        mid = (low + high) // 2
        if prob[mid] * length < rnd:
            low = mid + 1
        elif prob[mid] * length > rnd:
            high = mid - 1
        else:
            low = mid
            high = mid
    return mid


@njit(cache=True)
def _k_table_noise(src, prob, length, offset, mean, state, ptr, res):
    """Gaussian / exponential / Poisson noise: ``src + GetNoise() - offset + mean``."""
    h, w = src.shape
    for y in range(h):
        for x in range(w):
            tmp = np.float64(src[y, x]) + np.float64(_get_noise(prob, length, state, ptr)) - offset + mean
            res[y, x] = _sat_round(tmp)


def _noise_table(kind: str, deviation: float, length: int) -> tuple[np.ndarray, float]:
    """Cumulative distribution tables of the Gaussian / exponential / Poisson noise and the
    offset subtracted from the drawn index (C ``double`` arithmetic, libm ``exp``)."""
    if length < 2:
        raise ValueError(f"noise table length must be >= 2 (rand() % (length - 1)), got {length}")
    prob = [0.0] * length
    tmp = [0.0] * length
    deviation = float(deviation)
    if kind == "gaussian":
        var = -1.0 * length / 2.0
        area = 1.0 / math.sqrt(2 * _PI_FOR_NOISE * deviation)
        tmp[0] = area * math.exp(-(var * var) / (2.0 * deviation))
        for i in range(1, length):
            var += 1
            tmp[i] = area * math.exp(-(var * var) / (2.0 * deviation))
            prob[i] = prob[i - 1] + (tmp[i - 1] + tmp[i]) / 2.0
        offset = float(length // 2)
    elif kind == "exponential":
        std = math.sqrt(deviation)
        tmp[0] = 1.0 / std
        for i in range(1, length):
            tmp[i] = math.exp(-i / std) / std
            prob[i] = prob[i - 1] + (tmp[i - 1] + tmp[i]) / 2.0
        offset = std
    else:  # poisson
        tmp[0] = math.exp(-deviation)
        for i in range(1, length):
            tmp[i] = tmp[i - 1] * deviation / i
            prob[i] = prob[i - 1] + (tmp[i - 1] + tmp[i]) / 2.0
        offset = deviation
    return np.array(prob, np.float64), offset


@njit(cache=True)
def _k_color_gaussian_noise(img, prob, length, mean, sat_hi, state, ptr, res):
    """``AddGaussianNoiseToColorImage``: one ``GetNoise`` draw per pixel added to all
    channels; the blue output is computed from the GREEN input (original quirk)."""
    h, w = img.shape[:2]
    half_len = length // 2
    for y in range(h):
        for x in range(w):
            add = np.float64(_get_noise(prob, length, state, ptr) - half_len) + mean
            r = np.float64(img[y, x, 2]) + add
            g = np.float64(img[y, x, 1]) + add
            b = np.float64(img[y, x, 1]) + add            # Original quirk: green, not blue
            res[y, x, 2] = _sat_round_char(r, sat_hi)
            res[y, x, 1] = _sat_round_char(g, sat_hi)
            res[y, x, 0] = _sat_round_char(b, sat_hi)


@njit(cache=True)
def _k_uniform_noise(src, rng_range, mean, state, ptr, res):
    h, w = src.shape
    for y in range(h):
        for x in range(w):
            tmp = (np.float64(src[y, x]) + np.float64(_rand_next(state, ptr) % rng_range)
                   - np.float64(rng_range // 2) + mean)
            res[y, x] = _sat_round(tmp)


@njit(cache=True)
def _k_impulse_noise(src, deviation, level, length, salt_pepper, state, ptr, res):
    """Impulse (``salt_pepper`` False) and salt-and-pepper noise."""
    h, w = src.shape
    for y in range(h):
        for x in range(w):
            if np.float64(_rand_next(state, ptr) % length) < deviation:
                if salt_pepper:
                    v = 0 if _rand_next(state, ptr) % 2 < 1 else level - 1
                    res[y, x] = _sat_round(np.float64(v))
                else:
                    res[y, x] = (_rand_next(state, ptr) % level) & 0xFF     # int -> unsigned char
            else:
                res[y, x] = src[y, x]


@njit(cache=True)
def _k_multi_gaussian_noise(src, noise_range, state, ptr, res):
    h, w = src.shape
    denom = _RAND_MAX_MACRO + 1.0
    for y in range(h):
        for x in range(w):
            rv = np.float64(_rand_next(state, ptr)) / denom
            if rv <= _EPSILON_FOR_NOISE:
                pre = 255.0
            else:
                lg = -2.0 * math.log(rv)
                pre = math.sqrt(lg) if lg >= 0.0 else np.nan     # sqrt of a negative -> NaN
            rv = np.float64(_rand_next(state, ptr)) / denom
            gauss = pre * math.cos(2.0 * _PI_FOR_NOISE * rv)
            s = np.float64(src[y, x])
            var = 0.5 + s + s * noise_range * gauss
            res[y, x] = _sat_round(var)


@njit(cache=True)
def _k_laplacian_noise(src, coef, state, ptr, res):
    h, w = src.shape
    denom = _RAND_MAX_MACRO + 1.0
    for y in range(h):
        for x in range(w):
            rv = np.float64(_rand_next(state, ptr)) / denom
            s = np.int64(src[y, x])
            if rv <= 0.5:
                if rv <= _EPSILON_FOR_NOISE:
                    var = np.float64(s - 255)
                else:
                    var = 0.5 + np.float64(s) + coef * math.log(2.0 * rv)
            else:
                t = 1.0 - rv
                if t <= 0.5 * _EPSILON_FOR_NOISE:
                    var = np.float64(s + 255)
                else:
                    var = 0.5 + np.float64(s) - coef * math.log(2.0 * t)
            res[y, x] = _sat_round(var)


# ================================================================== color (vector) filters
# Common structure: the window pixels are gathered row by row into red/green/blue int
# arrays (index 0 = top-left), the pairwise matrices are upper triangular
# (``mat[i][j]``, ``i < j``) and persist across windows like the original's
# ``Allocate2DDoubleBuffer`` matrices (zero-initialized once per call): entries the
# current window does not recompute keep the value of an earlier window.
@njit(cache=True)
def _gather(img, ir, ic, half, red, green, blue):
    count = 0
    for iwr in range(ir - half, ir + half + 1):
        for iwc in range(ic - half, ic + half + 1):
            red[count] = img[iwr, iwc, 2]
            green[count] = img[iwr, iwc, 1]
            blue[count] = img[iwr, iwc, 0]
            count += 1


@njit(cache=True)
def _l2norm(x, y, z):
    """``L2Norm3D(int, int, int)`` (double arguments are truncated to int first)."""
    return math.sqrt(np.float64(x * x + y * y + z * z))


@njit(cache=True)
def _l2dist(x1, y1, z1, x2, y2, z2):
    """``L2Dist3D(int, ...)``."""
    return math.sqrt(np.float64((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2) + (z1 - z2) * (z1 - z2)))


@njit(cache=True)
def _vec_len(red, green, blue, vec_len):
    for i in range(red.shape[0]):
        vec_len[i] = _l2norm(red[i], blue[i], green[i])


@njit(cache=True, error_model="numpy")
def _angle_matrix(red, green, blue, vec_len, angle_mat):
    n = red.shape[0]
    for iwr in range(n):
        if vec_len[iwr] > 0.0:
            for iwc in range(iwr + 1, n):
                if vec_len[iwc] > 0.0:
                    arg = np.float64(red[iwr] * red[iwc] + green[iwr] * green[iwc] + blue[iwr] * blue[iwc]) / (
                        vec_len[iwr] * vec_len[iwc])
                    angle_mat[iwr, iwc] = math.acos(arg)
                else:
                    angle_mat[iwr, iwc] = 0.0


@njit(cache=True)
def _dist_matrix(red, green, blue, dist_mat):
    n = red.shape[0]
    for iwr in range(n):
        for iwc in range(iwr + 1, n):
            dist_mat[iwr, iwc] = _l2dist(red[iwr], green[iwr], blue[iwr], red[iwc], green[iwc], blue[iwc])


@njit(cache=True)
def _row_sum(mat, i, n):
    """Sum of row/column ``i`` of an upper triangular matrix in the original order."""
    s = 0.0
    for k in range(i):
        s += mat[k, i]
    for k in range(i + 1, n):
        s += mat[i, k]
    return s


@njit(cache=True)
def _put(res, ir, ic, r, g, b):
    res[ir, ic, 2] = r
    res[ir, ic, 1] = g
    res[ir, ic, 0] = b


@njit(cache=True, error_model="numpy")
def _k_abvdf(img, win, k_value, tol, res):
    h, w = img.shape[:2]
    half = win // 2
    n = win * win
    center = n // 2
    red = np.zeros(n, np.int64)
    green = np.zeros(n, np.int64)
    blue = np.zeros(n, np.int64)
    vec_len = np.zeros(n, np.float64)
    angle_mat = np.zeros((n, n), np.float64)
    angle_sum = np.zeros(n, np.float64)
    angle_index = np.zeros(n, np.int64)
    for ir in range(half, h - half):
        for ic in range(half, w - half):
            _gather(img, ir, ic, half, red, green, blue)
            _vec_len(red, green, blue, vec_len)
            _angle_matrix(red, green, blue, vec_len, angle_mat)
            for iwr in range(n):
                angle_sum[iwr] = 0.0
            for iwr in range(n):
                angle_index[iwr] = iwr
                if vec_len[iwr] > 0.0:
                    for iwc in range(iwr):
                        angle_sum[iwr] += angle_mat[iwc, iwr]
                    for iwc in range(iwr + 1, n):
                        angle_sum[iwr] += angle_mat[iwr, iwc]
                else:
                    angle_sum[iwr] = _DBL_MAX
            # Insertion sort of (angle_sum, angle_index) by angle_sum.
            for iwc in range(1, n):
                key = angle_sum[iwc]
                idx = iwc
                iwr = iwc - 1
                while iwr >= 0 and angle_sum[iwr] > key:
                    angle_sum[iwr + 1] = angle_sum[iwr]
                    angle_index[iwr + 1] = angle_index[iwr]
                    iwr -= 1
                angle_sum[iwr + 1] = key
                angle_index[iwr + 1] = idx
            rs = 0
            gs = 0
            bs = 0
            for iwr in range(k_value):
                rs += red[angle_index[iwr]]
                gs += green[angle_index[iwr]]
                bs += blue[angle_index[iwr]]
            rm = rs / np.float64(k_value)
            gm = gs / np.float64(k_value)
            bm = bs / np.float64(k_value)
            arg = (rm * red[center] + gm * green[center] + bm * blue[center]) / (
                _l2norm(_d2i32(rm), _d2i32(gm), _d2i32(bm)) * vec_len[center])
            if math.acos(arg) <= tol:
                _put(res, ir, ic, red[center], green[center], blue[center])
            else:
                a0 = angle_index[0]
                _put(res, ir, ic, red[a0], green[a0], blue[a0])


@njit(cache=True)
def _center_weight_setup(n, lam):
    """``is_weight_one`` and ``ik_start`` of the center-weighted filters."""
    if n - 2 * lam - 2 == 1:
        return True, lam + 1
    return False, lam + 2


@njit(cache=True, error_model="numpy")
def _k_acwddf(img, win, lam, tol, res):
    """``RunAdaptiveCenterWeightedDirectionalDistanceFiltering`` (distance x angle sums)."""
    h, w = img.shape[:2]
    half = win // 2
    n = win * win
    center = n // 2
    weight_one, ik_start = _center_weight_setup(n, lam)
    red = np.zeros(n, np.int64)
    green = np.zeros(n, np.int64)
    blue = np.zeros(n, np.int64)
    vec_len = np.zeros(n, np.float64)
    dist_sum = np.zeros(n, np.float64)
    angle_sum = np.zeros(n, np.float64)
    dist_mat = np.zeros((n, n), np.float64)
    angle_mat = np.zeros((n, n), np.float64)
    for ir in range(half, h - half):
        for ic in range(half, w - half):
            _gather(img, ir, ic, half, red, green, blue)
            _vec_len(red, green, blue, vec_len)
            for iwr in range(n):
                if vec_len[iwr] > 0.0:
                    for iwc in range(iwr + 1, n):
                        if vec_len[iwc] > 0.0:
                            dist_mat[iwr, iwc] = _l2dist(red[iwr], green[iwr], blue[iwr], red[iwc], green[iwc], blue[iwc])
                            arg = np.float64(red[iwr] * red[iwc] + green[iwr] * green[iwc]
                                             + blue[iwr] * blue[iwc]) / (vec_len[iwr] * vec_len[iwc])
                            angle_mat[iwr, iwc] = math.acos(arg)
                        else:
                            dist_mat[iwr, iwc] = 0.0
                            angle_mat[iwr, iwc] = 0.0
            min_p = _DBL_MAX
            ddf = center
            for iwr in range(n):
                dist_sum[iwr] = 0.0
                angle_sum[iwr] = 0.0
                if vec_len[iwr] > 0.0:
                    dist_sum[iwr] = _row_sum(dist_mat, iwr, n)
                    angle_sum[iwr] = _row_sum(angle_mat, iwr, n)
                    prod = dist_sum[iwr] * angle_sum[iwr]
                    if prod < min_p:
                        min_p = prod
                        ddf = iwr
            value = 0.0
            if weight_one:
                value = dist_mat[ddf, center] if ddf < center else dist_mat[center, ddf]
            for _ in range(ik_start, lam - 1, -1):
                for iwr in range(center):
                    dist_sum[iwr] += 2 * dist_mat[iwr, center]
                    angle_sum[iwr] += 2 * angle_mat[iwr, center]
                for iwr in range(center + 1, n):
                    dist_sum[iwr] += 2 * dist_mat[center, iwr]
                    angle_sum[iwr] += 2 * angle_mat[center, iwr]
                min_p = _DBL_MAX
                mi = center
                for iwr in range(n):
                    if vec_len[iwr] > 0.0:
                        prod = angle_sum[iwr] * dist_sum[iwr]
                        if prod < min_p:
                            min_p = prod
                            mi = iwr
                arg = np.float64(red[mi] * red[center] + green[mi] * green[center] + blue[mi] * blue[center]) / (
                    vec_len[mi] * vec_len[center])
                value += _l2dist(red[center], green[center], blue[center], red[mi], green[mi], blue[mi]) * math.acos(arg)
            if value <= tol:
                _put(res, ir, ic, red[center], green[center], blue[center])
            else:
                _put(res, ir, ic, red[ddf], green[ddf], blue[ddf])


@njit(cache=True, error_model="numpy")
def _k_acwvdf(img, win, lam, tol, res):
    """``RunAdaptiveCenterWeightedVectorDirectionalFiltering`` (angle sums)."""
    h, w = img.shape[:2]
    half = win // 2
    n = win * win
    center = n // 2
    weight_one, ik_start = _center_weight_setup(n, lam)
    red = np.zeros(n, np.int64)
    green = np.zeros(n, np.int64)
    blue = np.zeros(n, np.int64)
    vec_len = np.zeros(n, np.float64)
    angle_sum = np.zeros(n, np.float64)
    angle_mat = np.zeros((n, n), np.float64)
    for ir in range(half, h - half):
        for ic in range(half, w - half):
            _gather(img, ir, ic, half, red, green, blue)
            _vec_len(red, green, blue, vec_len)
            _angle_matrix(red, green, blue, vec_len, angle_mat)
            min_a = _DBL_MAX
            bvdf = center
            for iwr in range(n):
                angle_sum[iwr] = 0.0
                if vec_len[iwr] > 0.0:
                    angle_sum[iwr] = _row_sum(angle_mat, iwr, n)
                    if angle_sum[iwr] < min_a:
                        min_a = angle_sum[iwr]
                        bvdf = iwr
            value = 0.0
            if weight_one:
                value = angle_mat[bvdf, center] if bvdf < center else angle_mat[center, bvdf]
            for _ in range(ik_start, lam - 1, -1):
                for iwr in range(center):
                    angle_sum[iwr] += 2 * angle_mat[iwr, center]
                for iwr in range(center + 1, n):
                    angle_sum[iwr] += 2 * angle_mat[center, iwr]
                min_a = _DBL_MAX
                mi = center
                for iwr in range(n):
                    if vec_len[iwr] > 0.0:
                        if angle_sum[iwr] < min_a:
                            min_a = angle_sum[iwr]
                            mi = iwr
                arg = np.float64(red[mi] * red[center] + green[mi] * green[center] + blue[mi] * blue[center]) / (
                    vec_len[mi] * vec_len[center])
                value += math.acos(arg)
            if value <= tol:
                _put(res, ir, ic, red[center], green[center], blue[center])
            else:
                _put(res, ir, ic, red[bvdf], green[bvdf], blue[bvdf])


@njit(cache=True, error_model="numpy")
def _k_acwvmf(img, win, lam, tol, res):
    """``RunAdaptiveCenterWeightedVectorMedianFiltering`` (distances only, no vector
    length test)."""
    h, w = img.shape[:2]
    half = win // 2
    n = win * win
    center = n // 2
    weight_one, ik_start = _center_weight_setup(n, lam)
    red = np.zeros(n, np.int64)
    green = np.zeros(n, np.int64)
    blue = np.zeros(n, np.int64)
    dist_sum = np.zeros(n, np.float64)
    dist_mat = np.zeros((n, n), np.float64)
    for ir in range(half, h - half):
        for ic in range(half, w - half):
            _gather(img, ir, ic, half, red, green, blue)
            # Distance matrix and the per-pixel distance sums in one pass: in this loop
            # order every sum receives its terms in the original order (column part
            # k < i first, then row part), so the sums are bit-identical.
            for iwr in range(n):
                dist_sum[iwr] = 0.0
            for iwr in range(n):
                acc = dist_sum[iwr]
                for iwc in range(iwr + 1, n):
                    d = _l2dist(red[iwr], green[iwr], blue[iwr], red[iwc], green[iwc], blue[iwc])
                    dist_mat[iwr, iwc] = d
                    acc += d
                    dist_sum[iwc] += d
                dist_sum[iwr] = acc
            min_d = _DBL_MAX
            vmf = center
            for iwr in range(n):
                if dist_sum[iwr] < min_d:
                    min_d = dist_sum[iwr]
                    vmf = iwr
            value = 0.0
            if weight_one:
                value = dist_mat[vmf, center] if vmf < center else dist_mat[center, vmf]
            for _ in range(ik_start, lam - 1, -1):
                for iwr in range(center):
                    dist_sum[iwr] += 2 * dist_mat[iwr, center]
                for iwr in range(center + 1, n):
                    dist_sum[iwr] += 2 * dist_mat[center, iwr]
                min_d = _DBL_MAX
                mi = center
                for iwr in range(n):
                    v = dist_sum[iwr]
                    better = v < min_d
                    min_d = v if better else min_d
                    mi = iwr if better else mi
                value += _l2dist(red[mi], green[mi], blue[mi], red[center], green[center], blue[center])
            if value <= tol:
                _put(res, ir, ic, red[center], green[center], blue[center])
            else:
                _put(res, ir, ic, red[vmf], green[vmf], blue[vmf])


@njit(cache=True, error_model="numpy")
def _k_ahdf(img, win, res):
    h, w = img.shape[:2]
    half = win // 2
    n = win * win
    center = n // 2
    red = np.zeros(n, np.int64)
    green = np.zeros(n, np.int64)
    blue = np.zeros(n, np.int64)
    vec_len = np.zeros(n, np.float64)
    dist_mat = np.zeros((n, n), np.float64)
    angle_mat = np.zeros((n, n), np.float64)
    for ir in range(half, h - half):
        for ic in range(half, w - half):
            _gather(img, ir, ic, half, red, green, blue)
            rs = 0
            gs = 0
            bs = 0
            for i in range(n):
                rs += red[i]
                gs += green[i]
                bs += blue[i]
            _dist_matrix(red, green, blue, dist_mat)
            _vec_len(red, green, blue, vec_len)
            _angle_matrix(red, green, blue, vec_len, angle_mat)
            min_d = _DBL_MAX
            vmf = center
            for iwr in range(n):
                s = _row_sum(dist_mat, iwr, n)
                if s < min_d:
                    min_d = s
                    vmf = iwr
            min_a = _DBL_MAX
            bvdf = center
            for iwr in range(n):
                if vec_len[iwr] > 0.0:
                    s = _row_sum(angle_mat, iwr, n)
                    if s < min_a:
                        min_a = s
                        bvdf = iwr
            if vmf == bvdf or not vec_len[bvdf] > 0.0:
                _put(res, ir, ic, _clamp_int(red[vmf]), _clamp_int(green[vmf]), _clamp_int(blue[vmf]))
                continue
            r_amf = rs / np.float64(n)
            g_amf = gs / np.float64(n)
            b_amf = bs / np.float64(n)
            sf = vec_len[vmf] / vec_len[bvdf]
            r1 = sf * red[bvdf]
            g1 = sf * green[bvdf]
            b1 = sf * blue[bvdf]
            sf = _l2norm(_d2i32(r_amf), _d2i32(g_amf), _d2i32(b_amf)) / vec_len[bvdf]
            r2 = sf * red[bvdf]
            g2 = sf * green[bvdf]
            b2 = sf * blue[bvdf]
            d1 = 0.0
            d2 = 0.0
            ri1 = _d2i32(r1)
            gi1 = _d2i32(g1)
            bi1 = _d2i32(b1)
            ri2 = _d2i32(r2)
            gi2 = _d2i32(g2)
            bi2 = _d2i32(b2)
            for i in range(n):
                d1 += _l2dist(ri1, gi1, bi1, red[i], green[i], blue[i])
                d2 += _l2dist(ri2, gi2, bi2, red[i], green[i], blue[i])
            if d1 <= d2:
                _put(res, ir, ic, _sat_half(r1), _sat_half(g1), _sat_half(b1))
            else:
                _put(res, ir, ic, _sat_half(r2), _sat_half(g2), _sat_half(b2))


@njit(cache=True, error_model="numpy")
def _k_amnf(img, win, factor, gaussian, res):
    """Adaptive multichannel non-parametric filters (exponential / Gaussian kernel)."""
    h, w = img.shape[:2]
    half = win // 2
    n = win * win
    center = n // 2
    red = np.zeros(n, np.int64)
    green = np.zeros(n, np.int64)
    blue = np.zeros(n, np.int64)
    h_value = np.zeros(n, np.float64)
    weight = np.zeros(n, np.float64)
    dist_mat = np.zeros((n, n), np.float64)
    for ir in range(half, h - half):
        for ic in range(half, w - half):
            _gather(img, ir, ic, half, red, green, blue)
            _dist_matrix(red, green, blue, dist_mat)
            wsum = 0.0
            for iwr in range(n):
                h_value[iwr] = _row_sum(dist_mat, iwr, n)
                if abs(h_value[iwr]) < _DBL_EPSILON:
                    weight[iwr] = 0.0
                    continue
                h_value[iwr] *= factor
                d = dist_mat[iwr, center] if iwr <= center else dist_mat[center, iwr]
                hv = h_value[iwr]
                if gaussian:
                    weight[iwr] = math.exp(-0.5 * (d / hv) * (d / hv))
                else:
                    weight[iwr] = math.exp(-d / hv)
                weight[iwr] /= hv * hv * hv
                wsum += weight[iwr]
            if wsum > 0.0:
                ro = 0.0
                go = 0.0
                bo = 0.0
                for iwr in range(n):
                    weight[iwr] /= wsum
                    ro += weight[iwr] * red[iwr]
                    go += weight[iwr] * green[iwr]
                    bo += weight[iwr] * blue[iwr]
                _put(res, ir, ic, _sat_half(ro), _sat_half(go), _sat_half(bo))
            else:
                _put(res, ir, ic, _clamp_int(red[center]), _clamp_int(green[center]), _clamp_int(blue[center]))


@njit(cache=True, error_model="numpy")
def _ann_output(red, green, blue, vec, sums, weight, mat, n, center, res, ir, ic):
    """Weighted output of the adaptive nearest neighbor filters (shared tail)."""
    mn = _DBL_MAX
    mx = _DBL_MIN
    for iwr in range(n):
        sums[iwr] = 0.0
        if vec[iwr] > 0.0:
            sums[iwr] = _row_sum(mat, iwr, n)
            if sums[iwr] < mn:
                mn = sums[iwr]
            if mx < sums[iwr]:
                mx = sums[iwr]
    rng = mx - mn
    if rng > 0.0:
        wsum = 0.0
        for iwr in range(n):
            if vec[iwr] > 0.0:
                weight[iwr] = (mx - sums[iwr]) / rng
                wsum += weight[iwr]
            else:
                weight[iwr] = 0.0
        if wsum > 0.0:
            ro = 0.0
            go = 0.0
            bo = 0.0
            for iwr in range(n):
                weight[iwr] /= wsum
                ro += weight[iwr] * red[iwr]
                go += weight[iwr] * green[iwr]
                bo += weight[iwr] * blue[iwr]
            _put(res, ir, ic, _sat_half(ro), _sat_half(go), _sat_half(bo))
            return
    _put(res, ir, ic, _clamp_int(red[center]), _clamp_int(green[center]), _clamp_int(blue[center]))


@njit(cache=True, error_model="numpy")
def _k_annf(img, win, res):
    """``RunAdaptiveNearestNeighborFiltering`` (weights from the angle sums)."""
    h, w = img.shape[:2]
    half = win // 2
    n = win * win
    center = n // 2
    red = np.zeros(n, np.int64)
    green = np.zeros(n, np.int64)
    blue = np.zeros(n, np.int64)
    vec = np.zeros(n, np.float64)
    sums = np.zeros(n, np.float64)
    weight = np.zeros(n, np.float64)
    mat = np.zeros((n, n), np.float64)
    for ir in range(half, h - half):
        for ic in range(half, w - half):
            _gather(img, ir, ic, half, red, green, blue)
            _vec_len(red, green, blue, vec)
            _angle_matrix(red, green, blue, vec, mat)
            _ann_output(red, green, blue, vec, sums, weight, mat, n, center, res, ir, ic)


@njit(cache=True, error_model="numpy")
def _k_annmf(img, win, res):
    """``RunAdaptiveNearestNeighborMultichannelFiltering`` (``1 - dot / max squared
    length`` distances)."""
    h, w = img.shape[:2]
    half = win // 2
    n = win * win
    center = n // 2
    red = np.zeros(n, np.int64)
    green = np.zeros(n, np.int64)
    blue = np.zeros(n, np.int64)
    vec = np.zeros(n, np.float64)                  # vec_len_sq
    sums = np.zeros(n, np.float64)
    weight = np.zeros(n, np.float64)
    mat = np.zeros((n, n), np.float64)
    for ir in range(half, h - half):
        for ic in range(half, w - half):
            _gather(img, ir, ic, half, red, green, blue)
            for i in range(n):
                vec[i] = np.float64(red[i] * red[i] + blue[i] * blue[i] + green[i] * green[i])
            for iwr in range(n):
                vr = vec[iwr]
                if vr > 0.0:
                    for iwc in range(iwr + 1, n):
                        # Branch-free form of the original's
                        #   vc > 0 ? 1 - dot / (vr > vc ? vr : vc) : 0.0
                        # (same values; avoids unpredictable branches).
                        vc = vec[iwc]
                        dot = np.float64(red[iwr] * red[iwc] + blue[iwr] * blue[iwc] + green[iwr] * green[iwc])
                        d = 1.0 - (dot / (vr if vr > vc else vc))
                        mat[iwr, iwc] = d if vc > 0.0 else 0.0
            _ann_output(red, green, blue, vec, sums, weight, mat, n, center, res, ir, ic)


@njit(cache=True, error_model="numpy")
def _k_asbvdf(img, win, rank, res):
    """Adaptive sigma BVDF based on the mean (``rank`` False) or on the rank."""
    h, w = img.shape[:2]
    half = win // 2
    n = win * win
    center = n // 2
    red = np.zeros(n, np.int64)
    green = np.zeros(n, np.int64)
    blue = np.zeros(n, np.int64)
    vec_len = np.zeros(n, np.float64)
    angle_mat = np.zeros((n, n), np.float64)
    for ir in range(half, h - half):
        for ic in range(half, w - half):
            _gather(img, ir, ic, half, red, green, blue)
            if not rank:
                rs = 0
                gs = 0
                bs = 0
                for i in range(n):
                    rs += red[i]
                    gs += green[i]
                    bs += blue[i]
                rm = rs / np.float64(n)
                gm = gs / np.float64(n)
                bm = bs / np.float64(n)
                vl_mean = _l2norm(_d2i32(rm), _d2i32(bm), _d2i32(gm))
                _vec_len(red, green, blue, vec_len)
                sq = 0.0
                a_center = _DBL_MAX
                for iwr in range(n):
                    if vec_len[iwr] > 0.0:
                        arg = (red[iwr] * rm + green[iwr] * gm + blue[iwr] * bm) / (vec_len[iwr] * vl_mean)
                        a = math.acos(arg)
                        sq += a * a
                        if iwr == center:
                            a_center = a
                stdev = math.sqrt(sq / n)
                if a_center <= stdev:
                    _put(res, ir, ic, _clamp_int(red[center]), _clamp_int(green[center]), _clamp_int(blue[center]))
                    continue
                _angle_matrix(red, green, blue, vec_len, angle_mat)
                min_a = _DBL_MAX
                bvdf = center
                for iwr in range(n):
                    if vec_len[iwr] > 0.0:
                        s = _row_sum(angle_mat, iwr, n)
                        if s < min_a:
                            min_a = s
                            bvdf = iwr
                _put(res, ir, ic, _clamp_int(red[bvdf]), _clamp_int(green[bvdf]), _clamp_int(blue[bvdf]))
            else:
                _vec_len(red, green, blue, vec_len)
                _angle_matrix(red, green, blue, vec_len, angle_mat)
                min_a = _DBL_MAX
                bvdf = center
                for iwr in range(n):
                    if vec_len[iwr] > 0.0:
                        s = _row_sum(angle_mat, iwr, n)
                        if s < min_a:
                            min_a = s
                            bvdf = iwr
                sq = 0.0
                for iwr in range(bvdf):
                    sq += angle_mat[iwr, bvdf] * angle_mat[iwr, bvdf]
                for iwr in range(bvdf + 1, n):
                    sq += angle_mat[bvdf, iwr] * angle_mat[bvdf, iwr]
                stdev = math.sqrt(sq / (n - 1))
                a_center = angle_mat[bvdf, center] if center > bvdf else angle_mat[center, bvdf]
                if vec_len[center] > 0.0 and a_center <= stdev:
                    _put(res, ir, ic, _clamp_int(red[center]), _clamp_int(green[center]), _clamp_int(blue[center]))
                else:
                    _put(res, ir, ic, _clamp_int(red[bvdf]), _clamp_int(green[bvdf]), _clamp_int(blue[bvdf]))


# ================================================================== Wiener (zbar binarizer)
@njit(cache=True)
def _clampi(lo, v, hi):
    return max(lo, min(v, hi))


@njit(cache=True)
def _k_wiener(img, size):
    """``Run5by5WienerFiltering`` (``size`` 5) / ``Run3by3WienerFiltering`` (3), in place."""
    h, w = img.shape
    half = size // 2
    nb = 8 if size == 5 else 4                    # ring buffer rows
    pad = size - 1                                # buffer row length w + pad
    n2 = size * size
    mbuf = np.zeros((nb, w + pad), np.int64)
    sbuf = np.zeros((nb, w + pad), np.int64)
    for y in range(-pad, h):
        slot = (y + half) & (nb - 1)
        for x in range(-pad, w):
            m = 0
            m2 = 0
            if y >= 0 and y < h - pad and x >= 0 and x < w - pad:
                for i in range(size):
                    for j in range(size):
                        g = np.int64(img[y + i, x + j])
                        m += g
                        m2 += g * g
            else:
                for i in range(size):
                    for j in range(size):
                        g = np.int64(img[_clampi(0, y + i, h - 1), _clampi(0, x + j, w - 1)])
                        m += g
                        m2 += g * g
            mbuf[slot, x + pad] = m
            sbuf[slot, x + pad] = (m2 * n2 - m * m) & 0xFFFFFFFF     # unsigned arithmetic
        if y >= 0:
            for x in range(w):
                sn2 = sbuf[y & (nb - 1), x + half]
                if sn2 >= 0x80000000:
                    sn2 -= 0x100000000                                   # unsigned -> int
                if sn2 != 0:
                    vn3 = 0
                    for i in range(-half, half + 1):
                        row = (y + i) & (nb - 1)
                        for j in range(size):
                            vn3 += sbuf[row, x + j]
                    vn3 = ((vn3 + 0x80000000) & 0xFFFFFFFF) - 0x80000000  # int accumulation
                    m = mbuf[y & (nb - 1), x + half]
                    if size == 5:
                        vn3 = (vn3 + 1023) >> 10
                        sn2 = (25 * sn2 + 1023) >> 10
                    else:
                        vn3 = (vn3 + 31) >> 5
                        sn2 = (9 * sn2 + 31) >> 5
                    if vn3 < sn2:
                        g = np.int64(img[y, x])
                        if size == 5:
                            a = (m - 25 * g) * vn3
                        else:
                            a = m - 9 * g             # Original quirk: no "* vn3" in the 3x3 variant.
                        sn2 *= n2
                        hs = sn2 >> 1
                        num = a + (-hs if a < 0 else hs)          # DIVROUND(a, sn2)
                        img[y, x] = _clamp_int(g + _cdiv(num, sn2))
                    else:
                        img[y, x] = ((m << 1) + n2) // (2 * n2)


# ================================================================== public API: gray filters
def _gray_out(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    src = as_gray(image)
    return src, np.zeros(src.shape, np.uint8)


def run_3by3_gaussian_filtering(image: np.ndarray) -> np.ndarray:
    """3x3 integer Gaussian filter (``Run3by3GaussianFiltering``, case 1).

    Separable ``[1, 2, 1]`` kernels, neighbors outside the image are skipped (not
    renormalized), result ``sum >> 4``.

    Args:
        image: uint8 gray image (H, W), at most 720 * 480 pixels (the original's fixed
            work buffer; ``ValueError`` otherwise).

    Returns:
        uint8 (H, W) filtered image.
    """
    src, res = _gray_out(image)
    _check_video_buffer(src, "run_3by3_gaussian_filtering")
    _k_fast_gauss(src, np.array([1, 2, 1], np.int32), np.int32(16), res)
    return res


def run_5by5_gaussian_filtering(image: np.ndarray) -> np.ndarray:
    """5x5 integer Gaussian filter (``Run5by5GaussianFiltering``, case 2).

    Separable ``[1, 3, 4, 3, 1]`` kernels, neighbors outside the image skipped, result
    ``sum / 144``.

    Args:
        image: uint8 gray image (H, W), at most 720 * 480 pixels (``ValueError``
            otherwise).

    Returns:
        uint8 (H, W) filtered image.
    """
    src, res = _gray_out(image)
    _check_video_buffer(src, "run_5by5_gaussian_filtering")
    _k_fast_gauss(src, np.array([1, 3, 4, 3, 1], np.int32), np.int32(144), res)
    return res


def run_classical_median_filtering(image: np.ndarray, config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """Median filter with Wirth's k-th smallest selection (``RunClassicalMedianFiltering``,
    case 3).

    The mask's top-left corner runs over ``j`` in ``[mask_h, H - mask_h)``, ``i`` in
    ``[mask_w, W - mask_w)`` and the result is stored at ``(j, i)``; the selection skips
    the last mask element (see the module docstring). Other pixels are 0.

    Args:
        image: uint8 gray image (H, W).
        config: ``MEDIAN_MASK_WIDTH``, ``MEDIAN_MASK_HEIGHT`` (>= 1).

    Returns:
        uint8 (H, W) filtered image.
    """
    cfg = _cfg(config)
    mw, mh = int(cfg.MEDIAN_MASK_WIDTH), int(cfg.MEDIAN_MASK_HEIGHT)
    if mw < 1 or mh < 1:
        raise ValueError(f"MEDIAN_MASK_WIDTH/HEIGHT must be >= 1, got {mw}x{mh}")
    src, res = _gray_out(image)
    _k_classical_median(src, mw, mh, res)
    return res


def run_constant_time_median_filtering(image: np.ndarray, config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """Constant-time median filter (``RunContantTimeMedianFiltering`` + ``CTMFHelper``,
    case 4; Perreault and Hebert's ctmf).

    Square ``2r+1`` kernel with replicated borders, computed with coarse/fine column
    histograms in vertical stripes sized by ``COSTANT_TIME_MEDIAN_MEMORY_SIZE``.

    Args:
        image: uint8 gray image (H, W) with ``H, W >= 2r + 1`` (the original asserts;
            ``ValueError`` here).
        config: ``COSTANT_TIME_MEDIAN_RADUS`` (0..127), ``COSTANT_TIME_MEDIAN_MEMORY_SIZE``.

    Returns:
        uint8 (H, W) filtered image.
    """
    cfg = _cfg(config)
    r = int(cfg.COSTANT_TIME_MEDIAN_RADUS)
    if not 0 <= r <= 127:
        raise ValueError(f"COSTANT_TIME_MEDIAN_RADUS must be in [0, 127], got {r}")
    src, res = _gray_out(image)
    height, width = src.shape
    if width < 2 * r + 1 or height < 2 * r + 1:
        raise ValueError(f"image must be at least {2 * r + 1}x{2 * r + 1} (the original asserts), got {width}x{height}")
    # (memsize / sizeof(Histogram) - 2*r) is computed in size_t (unsigned 64-bit).
    denom = (int(cfg.COSTANT_TIME_MEDIAN_MEMORY_SIZE) // _SIZEOF_HISTOGRAM - 2 * r) % (1 << 64)
    if denom == 0:
        raise ValueError("COSTANT_TIME_MEDIAN_MEMORY_SIZE / 544 - 2r is 0 (division by zero in the original)")
    stripes = int(math.ceil(float(width - 2 * r) / float(denom)))
    stripe_size = int(math.ceil(float(width + stripes * 2 * r - 2 * r) / stripes))
    i = 0
    while i < width:
        stripe = stripe_size
        if i + stripe_size - 2 * r >= width or width - (i + stripe_size - 2 * r) < 2 * r + 1:
            stripe = width - i
        _ctmf_helper(src, res, i, stripe, height, r, i == 0, stripe == width - i)
        if stripe == width - i:
            break
        i += stripe_size - 2 * r
    return res


def _gaussian_mask(sigma: float) -> np.ndarray:
    """``Make1DGaussianMask`` (C ``double``, libm ``exp``)."""
    size = 1 + 2 * int(math.ceil(3.0 * sigma))
    center = size // 2
    term = -1.0 / (2.0 * sigma * sigma)
    mask = [0.0] * size
    total = 0.0
    for ik in range(-center, center + 1):
        mask[ik + center] = math.exp(ik * ik * term)
        total += mask[ik + center]
    return np.array([v / total for v in mask], np.float64)


@njit(cache=True)
def _k_separable_gauss(src, mask, res):
    h, w = src.shape
    size = mask.shape[0]
    half = size // 2
    for ir in range(half, h - half):
        for ic in range(half, w - half):
            ver = 0.0
            for iwr in range(size):
                hor = 0.0
                for iwc in range(size):
                    hor += np.float64(src[ir - half + iwr, ic - half + iwc]) * mask[iwc]
                ver += hor * mask[iwr]
            res[ir, ic] = _d2u8(ver)


def run_separable_gaussian_filtering(image: np.ndarray, config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """Gaussian filter with a normalized 1-D mask (``RunSeparableGaussianFiltering`` +
    ``Make1DGaussianMask``, case 5).

    The 1-D mask is applied horizontally then vertically per window in C ``double``;
    the border of half the mask size stays 0. The result is truncated.

    Args:
        image: uint8 gray image (H, W).
        config: ``STD_DEV_VAL``.

    Returns:
        uint8 (H, W) filtered image.
    """
    cfg = _cfg(config)
    sigma = float(cfg.STD_DEV_VAL)
    if not sigma > 0.0:
        raise ValueError(f"STD_DEV_VAL must be > 0, got {sigma}")
    src, res = _gray_out(image)
    _k_separable_gauss(src, _gaussian_mask(sigma), res)
    return res


def run_symmetric_nearest_neighbor_filtering(image: np.ndarray) -> np.ndarray:
    """Symmetric nearest neighbor filter (``RunSymmetricNearestNeighborFiltering``, case 7).

    For each of the four symmetric neighbor pairs the value closer to the center is
    taken; the integer mean of the four is stored one pixel up and to the left of the
    window center (original quirk). Unwritten pixels (last two rows/columns) are 0.

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 (H, W) filtered image.
    """
    src, res = _gray_out(image)
    _k_snn(src, res)
    return res


def run_local_contrast_entropy_filtering(image: np.ndarray, config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """Local contrast entropy filter (``RunLocalContrastEntropyFiltering``, case 8).

    The center pixel is replaced by the window median when its absolute deviation from
    the window mean is at least ``1 / window_count`` of the sum of absolute deviations.

    Args:
        image: uint8 gray image (H, W).
        config: ``LCE_WINDOW_SIZE``.

    Returns:
        uint8 (H, W) filtered image (border of half the window is 0).
    """
    cfg = _cfg(config)
    win = _odd_window("LCE_WINDOW_SIZE", cfg.LCE_WINDOW_SIZE)
    src, res = _gray_out(image)
    _k_lce(src, win, res)
    return res


def run_local_statistic_filtering(image: np.ndarray, config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """Lee's local statistics filter (``RunLocalStatisticFiltering``, case 9).

    Args:
        image: uint8 gray image (H, W).
        config: ``LS_WINDOW_SIZE``, ``ESTIMATED_NOISE_STD_DEV``.

    Returns:
        uint8 (H, W) filtered image (border of half the window is 0).
    """
    cfg = _cfg(config)
    win = _odd_window("LS_WINDOW_SIZE", cfg.LS_WINDOW_SIZE)
    stdev = float(cfg.ESTIMATED_NOISE_STD_DEV)
    noise_var = stdev * stdev
    if noise_var < 1.0:
        noise_var *= _MAX_GRAY * _MAX_GRAY
    src, res = _gray_out(image)
    if win == 3:
        _k_lee3(src, noise_var, res)
    else:
        _k_lee(src, win, noise_var, res)
    return res


def run_signal_dependent_rank_ordered_mean_filtering(image: np.ndarray,
                                                     config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """SDROM impulse noise filter (``RunSignalDependentRankOrderedMeanFiltering``, case 10).

    3x3 window (fixed in the original); the 8 neighbors are sorted and the
    rank-ordered differences compared with the four thresholds.

    Args:
        image: uint8 gray image (H, W).
        config: ``SDROM_THRESHOLD_0`` .. ``SDROM_THRESHOLD_3`` (positive, increasing;
            the original prints an error and exits otherwise -> ``ValueError``).

    Returns:
        uint8 (H, W) filtered image (1-pixel border is 0).
    """
    cfg = _cfg(config)
    t = [int(cfg.SDROM_THRESHOLD_0), int(cfg.SDROM_THRESHOLD_1), int(cfg.SDROM_THRESHOLD_2),
         int(cfg.SDROM_THRESHOLD_3)]
    if not (0 < t[0] < t[1] < t[2] < t[3]):
        raise ValueError(f"Thresholds {tuple(t)} must be a positive and increasing sequence")
    src, res = _gray_out(image)
    _k_sdrom(src, t[0], t[1], t[2], t[3], res)
    return res


def run_adaptive_smoothing_filtering(image: np.ndarray, config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """Adaptive smoothing (``RunAdaptiveSmoothingFiltering`` + ``RunFilterAdaptiveSmooth``,
    case 11).

    Reproduces the original's argument mix-up: every weight is ``exp(-0.0 * g) = 1``, so
    each iteration is a 3x3 mean in ``double`` on the interior ``[2, H-2) x [2, W-2)``;
    the unwritten border of the double buffer is 0 (see the module docstring).

    Args:
        image: uint8 gray image (H, W).
        config: ``ITERATION_NUMBER`` (``K_VALUE`` has no effect, as in the original).

    Returns:
        uint8 (H, W) filtered image.
    """
    cfg = _cfg(config)
    iters = int(cfg.ITERATION_NUMBER)
    if iters < 1:
        raise ValueError(f"ITERATION_NUMBER must be >= 1 (the output buffer is never written otherwise), got {iters}")
    src, res = _gray_out(image)
    # The original passes (..., term, weight, ...) to a function declared
    # (..., double weight, double term, ...): its "term" receives the caller's local
    # `weight`, which is 0.0 and never changes.
    _k_adaptive_smooth(src, iters, 0.0, res)
    return res


def run_gradient_inverse_weighted_smoothing_filtering(image: np.ndarray,
                                                      config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """Gradient inverse weighted smoothing (``RunGradientInverseWeightedSmoothingFiltering``,
    case 12): weights ``1 / |g - center|`` (2 for equal values), truncated result.

    Args:
        image: uint8 gray image (H, W).
        config: ``GIWS_WINDOW_SIZE``.

    Returns:
        uint8 (H, W) filtered image (border of half the window is 0).
    """
    cfg = _cfg(config)
    win = _odd_window("GIWS_WINDOW_SIZE", cfg.GIWS_WINDOW_SIZE)
    src, res = _gray_out(image)
    _k_giws(src, win, res)
    return res


def run_running_median_filtering(image: np.ndarray, win_size: int = 5) -> np.ndarray:
    """Running (Huang) histogram median filter (``RunRunningMedianFiltering``, case 13;
    the driver passes ``win_size = 5``).

    Args:
        image: uint8 gray image (H, W).
        win_size: Window size (from code: square window, header comment: positive odd).

    Returns:
        uint8 (H, W) filtered image (border of half the window is 0).

    Raises:
        ValueError: ``win_size`` not positive odd, or ``W < win_size <= H`` (the original
            reads past the image buffer).
    """
    win = _odd_window("win_size", win_size)
    src, res = _gray_out(image)
    h, w = src.shape
    if h >= win and w < win:
        raise ValueError(f"image width {w} < win_size {win}: the original reads past the image buffer")
    _k_running_median(src, win, res)
    return res


def run_separable_median_filtering(image: np.ndarray, config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """Separable median: median of the row medians (``RunSeparableMedianFiltering``, case 14).

    Args:
        image: uint8 gray image (H, W).
        config: ``SEP_MEDIAN_WIN_SIZE``.

    Returns:
        uint8 (H, W) filtered image (border of half the window is 0).
    """
    cfg = _cfg(config)
    win = _odd_window("SEP_MEDIAN_WIN_SIZE", cfg.SEP_MEDIAN_WIN_SIZE)
    src, res = _gray_out(image)
    _k_separable_median(src, win, res)
    return res


def run_lower_upper_middle_filtering(image: np.ndarray, config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """LUM smoother (``RunLowerUpperMiddleFiltering``, case 15): median of the k-th
    smallest, the center and the k-th largest value of the window.

    With ``LUM_K_VAL == size^2 / 2`` the original first runs the running median and then
    still overwrites the interior with the LUM result (reproduced).

    Args:
        image: uint8 gray image (H, W).
        config: ``LUM_WINDOW_SIZE``, ``LUM_K_VAL`` (in ``[1, size^2 / 2]``; the original
            exits otherwise -> ``ValueError``).

    Returns:
        uint8 (H, W) filtered image (border of half the window is 0).
    """
    cfg = _cfg(config)
    win = _odd_window("LUM_WINDOW_SIZE", cfg.LUM_WINDOW_SIZE)
    k = int(cfg.LUM_K_VAL)
    if k <= 0 or k > (win * win) // 2:
        raise ValueError(f"K value ({k}) must be in [1, {(win * win) // 2}]")
    if k == (win * win) // 2:
        res = run_running_median_filtering(image, win)
        src = as_gray(image)
    else:
        src, res = _gray_out(image)
    _k_lum(src, win, k, res)
    return res


def run_adaptive_mad_filtering(image: np.ndarray, config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """Adaptive median-of-absolute-deviations impulse filter (``RunAdaptiveMADFiltering``,
    case 16).

    Args:
        image: uint8 gray image (H, W).
        config: ``MAD_WINDOW_SIZE``, ``A_VALUE``, ``B_VALUE`` (``B_VALUE`` != 0).

    Returns:
        uint8 (H, W) filtered image (border of half the window is 0).
    """
    cfg = _cfg(config)
    win = _odd_window("MAD_WINDOW_SIZE", cfg.MAD_WINDOW_SIZE)
    a, b = int(cfg.A_VALUE), int(cfg.B_VALUE)
    if b == 0:
        raise ValueError("B_VALUE must be nonzero (division by zero in the original)")
    src, res = _gray_out(image)
    _k_adaptive_mad(src, win, a, b, res)
    return res


def run_mean_least_variance_filtering(image: np.ndarray, config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """Mean of least variance filter (``RunMeanLeastVarianceFiltering``, case 17): the
    output is the local mean of the window position with the smallest local variance.

    Args:
        image: uint8 gray image (H, W).
        config: ``MLV_WINDOW_SIZE``.

    Returns:
        uint8 (H, W) filtered image (border of half the window is 0). The unwritten border
        of the original's mean/variance maps is modeled as 0 (see the module docstring).
    """
    cfg = _cfg(config)
    win = _odd_window("MLV_WINDOW_SIZE", cfg.MLV_WINDOW_SIZE)
    src, res = _gray_out(image)
    _k_mean_least_var(src, win, False, res)
    return res


def run_mean_least_coefficient_variance_filtering(image: np.ndarray,
                                                  config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """Mean of least coefficient of variation filter
    (``RunMeanLeastCoefficientVarianceFiltering``, case 18).

    Args:
        image: uint8 gray image (H, W).
        config: ``MCV_WINDOWS_SIZE``.

    Returns:
        uint8 (H, W) filtered image (border of half the window is 0; unwritten map border
        modeled as 0, see the module docstring).
    """
    cfg = _cfg(config)
    win = _odd_window("MCV_WINDOWS_SIZE", cfg.MCV_WINDOWS_SIZE)
    src, res = _gray_out(image)
    _k_mean_least_var(src, win, True, res)
    return res


def run_modified_peak_and_valley_filtering(image: np.ndarray, config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """Modified peak-and-valley impulse filter (``RunModifiedPeakAndValleyFiltering``,
    case 19).

    Recursive like the original (filtered pixels feed later windows); the border keeps
    the input values. The input array is not modified (the original filters its input
    buffer in place and copies it to the output).

    Args:
        image: uint8 gray image (H, W).
        config: ``MPV_WINDOW_SIZE``.

    Returns:
        uint8 (H, W) filtered image.
    """
    cfg = _cfg(config)
    win = _odd_window("MPV_WINDOW_SIZE", cfg.MPV_WINDOW_SIZE)
    img = as_gray(image).copy()
    _k_mpv(img, win)
    return img


def run_mean_filtering(image: np.ndarray, config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """Arithmetic mean filter with rounding (``RunMeanFiltering``, case 20).

    Args:
        image: uint8 gray image (H, W).
        config: ``MEAN_WINDOW_SIZE``.

    Returns:
        uint8 (H, W) filtered image (border of half the window is 0).
    """
    cfg = _cfg(config)
    win = _odd_window("MEAN_WINDOW_SIZE", cfg.MEAN_WINDOW_SIZE)
    src, res = _gray_out(image)
    if win == 3:
        _k_mean3(src, 1.0 / 9.0, res)
    else:
        _k_mean(src, win, res)
    return res


def run_sigma_filtering(image: np.ndarray, config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """Lee's sigma filter (``RunSigmaFiltering``, case 21).

    Args:
        image: uint8 gray image (H, W).
        config: ``SIGMA_WINDOW_SIZE`` (odd, >= 3), ``SIGMA_K_VALUE`` (in ``[0, size^2)``;
            the original exits otherwise -> ``ValueError``).

    Returns:
        uint8 (H, W) filtered image (border of half the window is 0).
    """
    cfg = _cfg(config)
    win = _odd_window("SIGMA_WINDOW_SIZE", cfg.SIGMA_WINDOW_SIZE)
    if win < 3:
        raise ValueError("SIGMA_WINDOW_SIZE must be >= 3 (the fallback reads the 8-neighborhood)")
    k = int(cfg.SIGMA_K_VALUE)
    if k < 0 or k >= win * win:
        raise ValueError(f"K value ({k}) must be in [0, {win * win}) range")
    src, res = _gray_out(image)
    _k_sigma(src, win, k, res)
    return res


def run_robust_anisotropic_diffusion_filtering(image: np.ndarray,
                                               config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """Robust anisotropic diffusion with Tukey's biweight (``RunRobustAnisotropicDiffusionFiltering``
    + ``CalculateMedianAbsoluteDeviation`` + ``Tukey``, case 22).

    Args:
        image: uint8 gray image (H, W) with ``H, W >= 3`` (smaller images make the
            original read uninitialized memory -> ``ValueError``).
        config: ``RAD_ITER_NUM`` (>= 1).

    Returns:
        uint8 (H, W) filtered image. The border is 0 (unwritten double buffer, modeled as
        0, see the module docstring). A zero median absolute deviation makes every
        interior value NaN in the original, which converts to 0.
    """
    cfg = _cfg(config)
    iters = int(cfg.RAD_ITER_NUM)
    if iters < 1:
        raise ValueError(f"RAD_ITER_NUM must be >= 1 (the output buffer is never written otherwise), got {iters}")
    src, res = _gray_out(image)
    if src.shape[0] < 3 or src.shape[1] < 3:
        raise ValueError(f"image must be at least 3x3, got {src.shape[1]}x{src.shape[0]}")
    _k_robust_aniso(src, iters, res)
    return res


def _susan_tables(bright_thresh: int, dist_thresh: float) -> tuple[int, np.ndarray, np.ndarray]:
    """``CalculateBrightnessWeights`` / ``CalculateDistanceWeights`` (libm ``exp``).

    Returns ``(half, table, dist)`` where ``table[d + 255]`` is the weight the original
    actually reads for the gray difference ``d = v - center``: ``CalculateBrightnessWeights``
    centers only its own copy of the pointer, so ``RunSUSANFiltering`` indexes the
    uncentered buffer ``bright_weight[d]``. For ``d >= 0`` that is the weight of ``d - 255``;
    for ``d < 0`` the original reads before the ``malloc`` block (heap contents), defined
    as 0 here.
    """
    half = 1 + int(1.5 * dist_thresh)
    size = 2 * half + 1
    term = -1.0 / (bright_thresh * bright_thresh)
    buf = [0.0] * (2 * _MAX_GRAY + 1)          # bright_weight buffer; buf[j] = weight of j - 255
    buf[_MAX_GRAY] = 1.0
    for ik in range(1, 256):
        buf[_MAX_GRAY - ik] = buf[_MAX_GRAY + ik] = math.exp(ik * ik * term)
    bright = [0.0] * _MAX_GRAY + buf[:_MAX_GRAY + 1]     # table[d + 255] = buf[d] (0 for d < 0)
    dterm = -1.0 / (dist_thresh * dist_thresh)
    dist = np.empty((size, size), np.float64)
    for iwr in range(-half, half + 1):
        for iwc in range(-half, half + 1):
            dist[iwr + half, iwc + half] = math.exp((iwr * iwr + iwc * iwc) * dterm)
    return half, np.array(bright, np.float64), dist


def run_susan_filtering(image: np.ndarray, config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """SUSAN noise filter (``RunSUSANFiltering`` + weight tables + ``FindMedian9``, case 23).

    Weighted mean of the window without the center (distance x brightness weights), or
    the 3x3 median when the weight sum is ~0.

    Args:
        image: uint8 gray image (H, W).
        config: ``BRIGHTNESS_THRESHOLD`` (nonzero), ``DISTANCE_THRESHOLD`` (> 0).

    Returns:
        uint8 (H, W) filtered image (border of ``1 + int(1.5 * sigma)`` is 0).
    """
    cfg = _cfg(config)
    bt = int(cfg.BRIGHTNESS_THRESHOLD)
    dt = float(cfg.DISTANCE_THRESHOLD)
    if bt == 0 or not dt > 0.0:
        raise ValueError(f"BRIGHTNESS_THRESHOLD must be nonzero and DISTANCE_THRESHOLD > 0, got {bt}, {dt}")
    src, res = _gray_out(image)
    half, bright, dist = _susan_tables(bt, dt)
    _k_susan(src, half, bright, dist, res)
    return res


def _check_hybrid_mask(mask_w: int, mask_h: int) -> None:
    if mask_w < 1 or mask_h < 2:
        raise ValueError(f"hybrid median mask must be at least 1 wide and 2 high (the original reads index -1 "
                         f"of an empty anti-diagonal group otherwise), got {mask_w}x{mask_h}")


def run_extended_hybrid_median_filtering(image: np.ndarray, config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """Extended hybrid median filter (``RunExtendedHybridMedianFiltering`` +
    ``FindHybridValue``, case 24).

    Medians of the diagonal and anti-diagonal groups and the center; the output is
    their median or their (float) mean, whichever has the smaller absolute deviation
    sum. Results are anchored at the mask's top-left corner for ``j < H - mask_h``,
    ``i < W - mask_w``; other pixels are 0.

    Args:
        image: uint8 gray image (H, W).
        config: ``HMF_MASK_WIDTH`` (>= 1), ``HMF_MASK_HEIGHT`` (>= 2).

    Returns:
        uint8 (H, W) filtered image.
    """
    cfg = _cfg(config)
    mw, mh = int(cfg.HMF_MASK_WIDTH), int(cfg.HMF_MASK_HEIGHT)
    _check_hybrid_mask(mw, mh)
    src, res = _gray_out(image)
    _k_hybrid_median(src, mw, mh, True, res)
    return res


def run_basic_hybrid_median_filtering(image: np.ndarray, mask_width: int = 3, mask_height: int = 3) -> np.ndarray:
    """Basic hybrid median filter (``RunBasicHybridMedianFiltering``, case 25; the driver
    passes a 3x3 mask): median of the diagonal median, anti-diagonal median and center,
    anchored at the mask's top-left corner.

    Args:
        image: uint8 gray image (H, W).
        mask_width: Mask width (from code), >= 1.
        mask_height: Mask height (from code), >= 2.

    Returns:
        uint8 (H, W) filtered image.
    """
    mw, mh = int(mask_width), int(mask_height)
    _check_hybrid_mask(mw, mh)
    src, res = _gray_out(image)
    _k_hybrid_median(src, mw, mh, False, res)
    return res


def run_multi_stage_median_filtering(image: np.ndarray) -> np.ndarray:
    """Multi-stage median filter (``RunMultiStageMedianFiltering``, case 26).

    Medians of the horizontal, vertical and two diagonal 3-pixel lines plus the center;
    the original's final ``BubbleSort(Y, 3)`` sorts only the first three of the five
    values, so the output is the largest of the horizontal, vertical and first diagonal
    medians (reproduced).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 (H, W) filtered image (1-pixel border is 0).
    """
    src, res = _gray_out(image)
    _k_multi_stage_median(src, res)
    return res


def run_weighted_median_filtering(image: np.ndarray) -> np.ndarray:
    """Weighted median filter (``RunWeightedMedianFiltering``, case 27).

    The original multiplies the center value by its weight 3 instead of repeating it;
    the median of the products is stored into ``unsigned char`` (values above 255
    wrap, reproduced).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 (H, W) filtered image (1-pixel border is 0).
    """
    src, res = _gray_out(image)
    _k_weighted_median(src, res)
    return res


def run_mean_filtering1(image: np.ndarray, method: Literal[0, 1, 2, 3] = 0) -> np.ndarray:
    """Box mean filter with direct indexing (``RunMeanFiltering1``, case 28; the driver
    passes ``method = 0``).

    Args:
        image: uint8 gray image (H, W).
        method: 0: 3x3, 1: 5x5, 2: 7x7, 3: 9x9 (header comment).

    Returns:
        uint8 (H, W) filtered image (unfiltered border is 0).
    """
    if method not in (0, 1, 2, 3):
        raise ValueError(f"method must be 0, 1, 2 or 3, got {method}")
    src, res = _gray_out(image)
    half = int(method) + 1
    if half == 1:
        _k_box_mean3(src, res)
    else:
        _k_box_mean(src, half, float((2 * half + 1) ** 2), res)
    return res


def run_weighted_mean_filtering(image: np.ndarray, method: Literal[0, 1] = 1) -> np.ndarray:
    """Binomial weighted mean filter (``RunWeightedMeanFiltering``, case 29; the driver
    passes ``method = 1``).

    Args:
        image: uint8 gray image (H, W).
        method: 0: 3x3 (/16), 1: 5x5 (/256) (header comment).

    Returns:
        uint8 (H, W) filtered image (unfiltered border is 0).
    """
    if method not in (0, 1):
        raise ValueError(f"method must be 0 or 1, got {method}")
    src, res = _gray_out(image)
    if int(method) == 0:
        _k_weighted_mean3(src, res)
    else:
        _k_weighted_mean5(src, res)
    return res


def _check_mask(mask_width: int, mask_height: int) -> tuple[int, int]:
    mw, mh = int(mask_width), int(mask_height)
    if mw < 1 or mh < 1:
        raise ValueError(f"mask_width and mask_height must be >= 1, got {mw}x{mh}")
    return mw, mh


def run_alpha_trimmed_filtering(image: np.ndarray, mask_width: int = 3, mask_height: int = 3,
                                alpha: float = 0.0) -> np.ndarray:
    """Alpha-trimmed mean filter (``RunAlphaTrimmedFiltering``, case 30; the driver passes
    a 3x3 mask and ``alpha = 0.0``).

    ``int(alpha * n)`` values are dropped at both ends of the sorted mask; the result is
    anchored at the mask's top-left corner (``j < H - mask_h``, ``i < W - mask_w``).

    Args:
        image: uint8 gray image (H, W).
        mask_width: Mask width (header comment), >= 1.
        mask_height: Mask height (header comment), >= 1.
        alpha: Trim fraction (header comment: 0.1~0.5; 0.0 = mean, 0.5 = median). Must
            satisfy ``int(alpha * n) >= 0`` (negative indices read before the mask buffer
            in the original).

    Returns:
        uint8 (H, W) filtered image.
    """
    mw, mh = _check_mask(mask_width, mask_height)
    alpha = float(alpha)
    if alpha * mw * mh <= -1.0 or alpha != alpha:
        raise ValueError(f"alpha must give int(alpha * n) >= 0, got {alpha}")
    src, res = _gray_out(image)
    _k_alpha_trimmed(src, mw, mh, alpha, res)
    return res


def run_minimum_filtering(image: np.ndarray, mask_width: int = 3, mask_height: int = 3) -> np.ndarray:
    """Minimum filter (``RunMinimumFiltering``, case 31), anchored at the mask's top-left
    corner (``j < H - mask_h``, ``i < W - mask_w``; other pixels 0).

    Args:
        image: uint8 gray image (H, W).
        mask_width: Mask width (header comment), >= 1.
        mask_height: Mask height (header comment), >= 1.

    Returns:
        uint8 (H, W) filtered image.
    """
    mw, mh = _check_mask(mask_width, mask_height)
    src, res = _gray_out(image)
    _k_order_stat(src, mw, mh, 0, res)
    return res


def run_maximum_filtering(image: np.ndarray, mask_width: int = 3, mask_height: int = 3) -> np.ndarray:
    """Maximum filter (``RunMaximumFiltering``, case 32), anchored like
    :func:`run_minimum_filtering`.

    Args:
        image: uint8 gray image (H, W).
        mask_width: Mask width (header comment), >= 1.
        mask_height: Mask height (header comment), >= 1.

    Returns:
        uint8 (H, W) filtered image.
    """
    mw, mh = _check_mask(mask_width, mask_height)
    src, res = _gray_out(image)
    _k_order_stat(src, mw, mh, 1, res)
    return res


def run_mid_point_filtering(image: np.ndarray, mask_width: int = 3, mask_height: int = 3) -> np.ndarray:
    """"Mid point" filter (``RunMidPointFiltering``, case 33): the original returns the
    sorted element ``(n - 1) / 2`` (the median, not the min/max midpoint), anchored like
    :func:`run_minimum_filtering`.

    Args:
        image: uint8 gray image (H, W).
        mask_width: Mask width (header comment), >= 1.
        mask_height: Mask height (header comment), >= 1.

    Returns:
        uint8 (H, W) filtered image.
    """
    mw, mh = _check_mask(mask_width, mask_height)
    src, res = _gray_out(image)
    _k_order_stat(src, mw, mh, 2, res)
    return res


_L_COEF = np.array([0.11835, 0.17195, 0.19541, 0.11835, 0.17195, 0.19541, 0.11835, 0.17195, 0.19541], np.float32)


def run_l_filtering(image: np.ndarray) -> np.ndarray:
    """L-filter (``RunLFiltering``, case 34): fixed C ``float`` coefficients applied to the
    sorted 3x3 window, clamped and truncated.

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 (H, W) filtered image (1-pixel border is 0).
    """
    src, res = _gray_out(image)
    _k_l_filter(src, _L_COEF, res)
    return res


def run_minimum_mean_square_error_filtering(image: np.ndarray, mask_width: int = 3, mask_height: int = 3,
                                            noise_var: float = 10000.0) -> np.ndarray:
    """MMSE filter (``RunMinimumMeanSquareErrorFiltering``, case 35; the driver passes a
    3x3 mask and ``noise_var = 10000``), anchored at the mask's top-left corner.

    Args:
        image: uint8 gray image (H, W).
        mask_width: Mask width (header comment), >= 1.
        mask_height: Mask height (header comment), >= 1.
        noise_var: Noise variance (header comment).

    Returns:
        uint8 (H, W) filtered image.
    """
    mw, mh = _check_mask(mask_width, mask_height)
    src, res = _gray_out(image)
    _k_mmse(src, mw, mh, float(noise_var), res)
    return res


# ================================================================== public API: noise
def add_gaussian_noise_to_image(image: np.ndarray, config: NoiseRemovalConfig | None = None,
                                seed: int = 1) -> np.ndarray:
    """Add Gaussian noise drawn from a tabulated distribution (``AddGaussianNoiseToImage``
    + ``GetNoise``, case 36).

    Args:
        image: uint8 gray image (H, W).
        config: ``GAUSSIAN_NOISE_DEVIATION``, ``GAUSSIAN_NOISE_MEAN``,
            ``GAUSSIAN_NOISE_LENGTH``.
        seed: glibc ``srand`` seed of the ``rand()`` sequence (from code: the original
            never seeds, a fresh process behaves as ``srand(1)``, so the default 1
            reproduces the reference; see the module docstring).

    Returns:
        uint8 (H, W) noisy image.
    """
    cfg = _cfg(config)
    length = int(cfg.GAUSSIAN_NOISE_LENGTH)
    prob, offset = _noise_table("gaussian", cfg.GAUSSIAN_NOISE_DEVIATION, length)
    src, res = _gray_out(image)
    rng = GlibcRand(seed)
    state, ptr = rng.state, rng.ptr
    _k_table_noise(src, prob, length, offset, float(cfg.GAUSSIAN_NOISE_MEAN), state, ptr, res)
    return res


def add_exponential_noise_to_image(image: np.ndarray, config: NoiseRemovalConfig | None = None,
                                   seed: int = 1) -> np.ndarray:
    """Add exponential noise (``AddExponentialNoiseToImage`` + ``GetNoise``, case 37).

    Args:
        image: uint8 gray image (H, W).
        config: ``EXP_NOISE_DEVIATION`` (> 0), ``EXP_NOISE_MEAN``, ``EXP_NOISE_LENGTH``.
        seed: glibc ``srand`` seed (default 1 = the reference, see
            :func:`add_gaussian_noise_to_image`).

    Returns:
        uint8 (H, W) noisy image.
    """
    cfg = _cfg(config)
    length = int(cfg.EXP_NOISE_LENGTH)
    if not float(cfg.EXP_NOISE_DEVIATION) > 0.0:
        raise ValueError("EXP_NOISE_DEVIATION must be > 0")
    prob, offset = _noise_table("exponential", cfg.EXP_NOISE_DEVIATION, length)
    src, res = _gray_out(image)
    rng = GlibcRand(seed)
    state, ptr = rng.state, rng.ptr
    _k_table_noise(src, prob, length, offset, float(cfg.EXP_NOISE_MEAN), state, ptr, res)
    return res


def add_poisson_noise_to_image(image: np.ndarray, config: NoiseRemovalConfig | None = None,
                               seed: int = 1) -> np.ndarray:
    """Add Poisson noise (``AddPoissonNoiseToImage`` + ``GetNoise``, case 38).

    Args:
        image: uint8 gray image (H, W).
        config: ``POISSON_NOISE_DEVIATION``, ``POISSON_NOISE_MEAN``,
            ``POISSON_NOISE_LENGTH``.
        seed: glibc ``srand`` seed (default 1 = the reference).

    Returns:
        uint8 (H, W) noisy image.
    """
    cfg = _cfg(config)
    length = int(cfg.POISSON_NOISE_LENGTH)
    prob, offset = _noise_table("poisson", cfg.POISSON_NOISE_DEVIATION, length)
    src, res = _gray_out(image)
    rng = GlibcRand(seed)
    state, ptr = rng.state, rng.ptr
    _k_table_noise(src, prob, length, offset, float(cfg.POISSON_NOISE_MEAN), state, ptr, res)
    return res


def add_uniform_noise_to_image(image: np.ndarray, config: NoiseRemovalConfig | None = None,
                               seed: int = 1) -> np.ndarray:
    """Add uniform noise ``rand() % range - range / 2`` (``AddUniformNoiseToImage``, case 39).

    Args:
        image: uint8 gray image (H, W).
        config: ``UNIFORM_NOISE_DEVIATION`` (range ``2 * int(sqrt(3 * dev))`` must be
            >= 1), ``UNIFORM_NOISE_MEAN``.
        seed: glibc ``srand`` seed (default 1 = the reference).

    Returns:
        uint8 (H, W) noisy image.
    """
    cfg = _cfg(config)
    dev = float(cfg.UNIFORM_NOISE_DEVIATION)
    if not dev >= 0.0:
        raise ValueError("UNIFORM_NOISE_DEVIATION must be >= 0")
    rng_range = int(math.sqrt(dev * 3)) * 2
    if rng_range < 1:
        raise ValueError("uniform noise range is 0 (rand() % 0 in the original)")
    src, res = _gray_out(image)
    rng = GlibcRand(seed)
    state, ptr = rng.state, rng.ptr
    _k_uniform_noise(src, rng_range, float(cfg.UNIFORM_NOISE_MEAN), state, ptr, res)
    return res


def add_impulse_noise_to_image(image: np.ndarray, config: NoiseRemovalConfig | None = None,
                               seed: int = 1) -> np.ndarray:
    """Add impulse noise (``AddImpulseNoiseToImage``, case 40): with probability
    ``deviation / length`` a pixel becomes ``rand() % level``.

    Args:
        image: uint8 gray image (H, W).
        config: ``IMPULSE_NOISE_DEVIATION``, ``IMPULSE_NOISE_LEVEL`` (>= 1),
            ``IMPULSE_NOISE_LENGTH`` (>= 1).
        seed: glibc ``srand`` seed (default 1 = the reference).

    Returns:
        uint8 (H, W) noisy image.
    """
    cfg = _cfg(config)
    level, length = int(cfg.IMPULSE_NOISE_LEVEL), int(cfg.IMPULSE_NOISE_LENGTH)
    if level < 1 or length < 1:
        raise ValueError("IMPULSE_NOISE_LEVEL and IMPULSE_NOISE_LENGTH must be >= 1 (rand() % 0 otherwise)")
    src, res = _gray_out(image)
    rng = GlibcRand(seed)
    state, ptr = rng.state, rng.ptr
    _k_impulse_noise(src, float(cfg.IMPULSE_NOISE_DEVIATION), level, length, False, state, ptr, res)
    return res


def add_salt_and_pepper_noise_to_image(image: np.ndarray, config: NoiseRemovalConfig | None = None,
                                       seed: int = 1) -> np.ndarray:
    """Add salt-and-pepper noise (``AddSaltAndPepperNoiseToImage``, case 41): with
    probability ``deviation / length`` a pixel becomes 0 or ``level - 1`` (saturated).

    Args:
        image: uint8 gray image (H, W).
        config: ``SALT_AND_PEPPER_NOISE_DEVIATION``, ``SALT_AND_PEPPER_NOISE_LEVEL``,
            ``SALT_AND_PEPPER_NOISE_LENGTH`` (>= 1).
        seed: glibc ``srand`` seed (default 1 = the reference).

    Returns:
        uint8 (H, W) noisy image.
    """
    cfg = _cfg(config)
    length = int(cfg.SALT_AND_PEPPER_NOISE_LENGTH)
    if length < 1:
        raise ValueError("SALT_AND_PEPPER_NOISE_LENGTH must be >= 1 (rand() % 0 otherwise)")
    src, res = _gray_out(image)
    rng = GlibcRand(seed)
    state, ptr = rng.state, rng.ptr
    _k_impulse_noise(src, float(cfg.SALT_AND_PEPPER_NOISE_DEVIATION), int(cfg.SALT_AND_PEPPER_NOISE_LEVEL),
                     length, True, state, ptr, res)
    return res


def add_multi_gaussian_noise_to_image(image: np.ndarray, config: NoiseRemovalConfig | None = None,
                                      seed: int = 1) -> np.ndarray:
    """Add multiplicative Box-Muller Gaussian noise (``AddMultiGaussianNoiseToImage``,
    case 42).

    ``rand() / (RAND_MAX + 1.0)`` uses the redefined ``RAND_MAX`` = 0x7fff while glibc
    ``rand()`` reaches 2^31 - 1, so the "uniform" value is mostly far above 1,
    ``sqrt(-2 log u)`` is NaN and the pixel becomes 0 (reproduced; see the module
    docstring).

    Args:
        image: uint8 gray image (H, W).
        config: ``MULTI_GAUSSIAN_NOISE_RANGE``.
        seed: glibc ``srand`` seed (default 1 = the reference).

    Returns:
        uint8 (H, W) noisy image.
    """
    cfg = _cfg(config)
    src, res = _gray_out(image)
    rng = GlibcRand(seed)
    state, ptr = rng.state, rng.ptr
    _k_multi_gaussian_noise(src, float(cfg.MULTI_GAUSSIAN_NOISE_RANGE), state, ptr, res)
    return res


def add_laplacian_noise_to_image(image: np.ndarray, config: NoiseRemovalConfig | None = None,
                                 seed: int = 1) -> np.ndarray:
    """Add Laplacian noise (``AddLaplacianNoiseToImage``, case 43).

    With the redefined ``RAND_MAX`` (see :func:`add_multi_gaussian_noise_to_image`) most
    draws are above 1 and the pixel saturates to 255 (reproduced).

    Args:
        image: uint8 gray image (H, W).
        config: ``LAPLACIAN_NOISE_COEFFICIENT``.
        seed: glibc ``srand`` seed (default 1 = the reference).

    Returns:
        uint8 (H, W) noisy image.
    """
    cfg = _cfg(config)
    src, res = _gray_out(image)
    rng = GlibcRand(seed)
    state, ptr = rng.state, rng.ptr
    _k_laplacian_noise(src, float(cfg.LAPLACIAN_NOISE_COEFFICIENT), state, ptr, res)
    return res


def add_gaussian_noise_to_color_image(image: np.ndarray, config: NoiseRemovalConfig | None = None,
                                      seed: int = 1) -> np.ndarray:
    """Add Gaussian noise to a color image (``AddGaussianNoiseToColorImage``; called by the
    original driver before every NOISE_REMOVAL filter when ``ADD_GAUSSIAN_NOISE`` is 1).

    One tabulated Gaussian draw (``GetNoise``, as :func:`add_gaussian_noise_to_image`) per
    pixel is added to the three channels. The original computes the blue output from the
    green input channel (reproduced), so blue = green + noise.

    Args:
        image: uint8 BGR image (H, W, 3).
        config: ``GAUSSIAN_NOISE_DEVIATION``, ``GAUSSIAN_NOISE_MEAN``,
            ``GAUSSIAN_NOISE_LENGTH``.
        seed: glibc ``srand`` seed (default 1 = the reference; the original never seeds and
            continues the process-wide sequence, see the module docstring).

    Returns:
        uint8 (H, W, 3) BGR noisy image.
    """
    cfg = _cfg(config)
    length = int(cfg.GAUSSIAN_NOISE_LENGTH)
    prob, _ = _noise_table("gaussian", cfg.GAUSSIAN_NOISE_DEVIATION, length)
    src = as_bgr(image)
    res = np.zeros(src.shape, np.uint8)
    rng = GlibcRand(seed)
    _k_color_gaussian_noise(src, prob, length, float(cfg.GAUSSIAN_NOISE_MEAN), _CHAR_255, rng.state, rng.ptr, res)
    return res


# ================================================================== public API: color filters
def _color_out(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    src = as_bgr(image)
    return src, np.zeros(src.shape, np.uint8)


def _check_lambda(name: str, lam: int, win: int) -> int:
    lam = int(lam)
    if lam < 1 or lam > (win * win) // 2 - 1:
        raise ValueError(f"{name} ({lam}) must be in [1, {(win * win) // 2 - 1}] range")
    return lam


def run_adaptive_basic_vector_directional_filtering(image: np.ndarray,
                                                    config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """Adaptive basic vector directional filter, ABVDF
    (``RunAdaptiveBasicVectorDirectionalFiltering``, case 44).

    Args:
        image: uint8 BGR image (H, W, 3).
        config: ``ABVDF_WIN_SIZE``, ``ABVDF_K_VAL`` (in ``[1, size^2]``; the original
            exits otherwise -> ``ValueError``), ``ABVDF_TOLERANCE``.

    Returns:
        uint8 (H, W, 3) BGR result (border of half the window is 0).
    """
    cfg = _cfg(config)
    win = _odd_window("ABVDF_WIN_SIZE", cfg.ABVDF_WIN_SIZE)
    k = int(cfg.ABVDF_K_VAL)
    if k <= 0 or k > win * win:
        raise ValueError(f"K value ({k}) must be in [1, {win * win}] range")
    src, res = _color_out(image)
    _k_abvdf(src, win, k, float(cfg.ABVDF_TOLERANCE), res)
    return res


def run_adaptive_center_weighted_directional_distance_filtering(
        image: np.ndarray, config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """Adaptive center-weighted directional distance filter, ACWDDF
    (``RunAdaptiveCenterWeightedDirectionalDistanceFiltering``, case 45).

    Args:
        image: uint8 BGR image (H, W, 3).
        config: ``ACWDDF_WIN_SIZE``, ``ACWDDF_LAMBDA`` (in ``[1, size^2 / 2 - 1]``; the
            original exits otherwise -> ``ValueError``), ``ACWDDF_TOLERANCE``.

    Returns:
        uint8 (H, W, 3) BGR result (border of half the window is 0).
    """
    cfg = _cfg(config)
    win = _odd_window("ACWDDF_WIN_SIZE", cfg.ACWDDF_WIN_SIZE)
    lam = _check_lambda("Lambda", cfg.ACWDDF_LAMBDA, win)
    src, res = _color_out(image)
    _k_acwddf(src, win, lam, float(cfg.ACWDDF_TOLERANCE), res)
    return res


def run_adaptive_center_weighted_vector_directional_filtering(
        image: np.ndarray, config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """Adaptive center-weighted vector directional filter, ACWVDF
    (``RunAdaptiveCenterWeightedVectorDirectionalFiltering``, case 46).

    Args:
        image: uint8 BGR image (H, W, 3).
        config: ``ACWVDF_WIN_SIZE``, ``ACWVDF_LAMBDA`` (in ``[1, size^2 / 2 - 1]``),
            ``ACWVDF_TOLERANCE``.

    Returns:
        uint8 (H, W, 3) BGR result (border of half the window is 0).
    """
    cfg = _cfg(config)
    win = _odd_window("ACWVDF_WIN_SIZE", cfg.ACWVDF_WIN_SIZE)
    lam = _check_lambda("Lambda", cfg.ACWVDF_LAMBDA, win)
    src, res = _color_out(image)
    _k_acwvdf(src, win, lam, float(cfg.ACWVDF_TOLERANCE), res)
    return res


def run_adaptive_center_weighted_vector_median_filtering(
        image: np.ndarray, config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """Adaptive center-weighted vector median filter, ACWVMF
    (``RunAdaptiveCenterWeightedVectorMedianFiltering``, case 47).

    Args:
        image: uint8 BGR image (H, W, 3).
        config: ``ACWVMF_WIN_SIZE``, ``ACWVMF_LAMBDA`` (in ``[1, size^2 / 2 - 1]``),
            ``ACWVMF_TOLERANCE``.

    Returns:
        uint8 (H, W, 3) BGR result (border of half the window is 0).
    """
    cfg = _cfg(config)
    win = _odd_window("ACWVMF_WIN_SIZE", cfg.ACWVMF_WIN_SIZE)
    lam = _check_lambda("Lambda", cfg.ACWVMF_LAMBDA, win)
    src, res = _color_out(image)
    _k_acwvmf(src, win, lam, float(cfg.ACWVMF_TOLERANCE), res)
    return res


def run_adaptive_hybrid_directional_filtering(image: np.ndarray,
                                              config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """Adaptive hybrid directional filter (``RunAdaptiveHybridDirectionalFiltering``,
    case 48): VMF output when VMF and BVDF agree, otherwise the BVDF direction scaled to
    the VMF or AMF length, whichever has the smaller distance sum.

    Args:
        image: uint8 BGR image (H, W, 3).
        config: ``AHDF_WIN_SIZE``.

    Returns:
        uint8 (H, W, 3) BGR result (border of half the window is 0).
    """
    cfg = _cfg(config)
    win = _odd_window("AHDF_WIN_SIZE", cfg.AHDF_WIN_SIZE)
    src, res = _color_out(image)
    _k_ahdf(src, win, res)
    return res


def run_adaptive_multichannel_non_parametric_filtering_using_exponential_kernel(
        image: np.ndarray, config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """Adaptive multichannel non-parametric filter with exponential kernel
    (``RunAdaptiveMultichannelNonParametricFilteringUsingExponentialKernel``, case 49).

    Args:
        image: uint8 BGR image (H, W, 3).
        config: ``AMNFEK_WIN_SIZE``, ``AMNFEK_K_VAL``.

    Returns:
        uint8 (H, W, 3) BGR result (border of half the window is 0).
    """
    cfg = _cfg(config)
    win = _odd_window("AMNFEK_WIN_SIZE", cfg.AMNFEK_WIN_SIZE)
    factor = math.pow(win * win, -float(cfg.AMNFEK_K_VAL) / 3.0)
    src, res = _color_out(image)
    _k_amnf(src, win, factor, False, res)
    return res


def run_adaptive_multichannel_non_parametric_filtering_using_gaussian_kernel(
        image: np.ndarray, config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """Adaptive multichannel non-parametric filter with Gaussian kernel
    (``RunAdaptiveMultichannelNonParametricFilteringUsingGaussianKernel``, case 50).

    The original stores the kernel width factor ``pow(n, -k / 3)`` in an ``int`` (0 for
    the default), so every weight is NaN or 0 and the output is the center pixel
    (reproduced; see the module docstring).

    Args:
        image: uint8 BGR image (H, W, 3).
        config: ``AMNFGK_WIN_SIZE``, ``AMNFGK_K_VAL``.

    Returns:
        uint8 (H, W, 3) BGR result (border of half the window is 0).
    """
    cfg = _cfg(config)
    win = _odd_window("AMNFGK_WIN_SIZE", cfg.AMNFGK_WIN_SIZE)
    factor = float(int(math.pow(win * win, -float(cfg.AMNFGK_K_VAL) / 3.0)))   # int factor = pow(...)
    src, res = _color_out(image)
    _k_amnf(src, win, factor, True, res)
    return res


def run_adaptive_nearest_neighbor_filtering(image: np.ndarray,
                                            config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """Adaptive nearest neighbor filter (``RunAdaptiveNearestNeighborFiltering``, case 51):
    weights from the angle sums.

    Args:
        image: uint8 BGR image (H, W, 3).
        config: ``ANNF_WIN_SIZE``.

    Returns:
        uint8 (H, W, 3) BGR result (border of half the window is 0).
    """
    cfg = _cfg(config)
    win = _odd_window("ANNF_WIN_SIZE", cfg.ANNF_WIN_SIZE)
    src, res = _color_out(image)
    _k_annf(src, win, res)
    return res


def run_adaptive_nearest_neighbor_multichannel_filtering(image: np.ndarray,
                                                         config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """Adaptive nearest neighbor multichannel filter
    (``RunAdaptiveNearestNeighborMultichannelFiltering``, case 52).

    Args:
        image: uint8 BGR image (H, W, 3).
        config: ``ANNMF_WIN_SIZE``.

    Returns:
        uint8 (H, W, 3) BGR result (border of half the window is 0).
    """
    cfg = _cfg(config)
    win = _odd_window("ANNMF_WIN_SIZE", cfg.ANNMF_WIN_SIZE)
    src, res = _color_out(image)
    _k_annmf(src, win, res)
    return res


def run_adaptive_sigma_basic_vector_directional_filtering_based_on_mean(
        image: np.ndarray, config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """Adaptive sigma BVDF based on the mean
    (``RunAdaptiveSigmaBasicVectorDirectionalFilteringBasedOnMean``, case 53).

    Args:
        image: uint8 BGR image (H, W, 3).
        config: ``ASBVDFM_WIN_SIZE``.

    Returns:
        uint8 (H, W, 3) BGR result (border of half the window is 0).
    """
    cfg = _cfg(config)
    win = _odd_window("ASBVDFM_WIN_SIZE", cfg.ASBVDFM_WIN_SIZE)
    src, res = _color_out(image)
    _k_asbvdf(src, win, False, res)
    return res


def run_adaptive_sigma_basic_vector_directional_filtering_based_on_rank(
        image: np.ndarray, config: NoiseRemovalConfig | None = None) -> np.ndarray:
    """Adaptive sigma BVDF based on the rank
    (``RunAdaptiveSigmaBasicVectorDirectionalFilteringBasedOnRank``, case 54).

    Args:
        image: uint8 BGR image (H, W, 3).
        config: ``ASBVDFR_WIN_SIZE``.

    Returns:
        uint8 (H, W, 3) BGR result (border of half the window is 0).
    """
    cfg = _cfg(config)
    win = _odd_window("ASBVDFR_WIN_SIZE", cfg.ASBVDFR_WIN_SIZE)
    src, res = _color_out(image)
    _k_asbvdf(src, win, True, res)
    return res


# ================================================================== public API: Wiener
def run_5by5_wiener_filtering(image: np.ndarray) -> np.ndarray:
    """Adaptive Wiener filter on 5x5 windows (``Run5by5WienerFiltering``, case 55; zbar's
    QR binarizer Wiener step).

    Integer statistics with replicated borders; pixels with zero local variance keep
    their value. The original filters its argument in place (the driver passes a copy of
    the gray plane); this function returns a new array.

    Args:
        image: uint8 gray image (H, W) with ``W <= 1444`` (the original's ring buffers are
            sized for 720 columns with spare room; wider images overflow them ->
            ``ValueError``).

    Returns:
        uint8 (H, W) filtered image.
    """
    img = as_gray(image).copy()
    if img.shape[1] > 1444:
        raise ValueError(f"image width {img.shape[1]} > 1444 overflows the original's 5x5 Wiener buffers")
    if img.size:            # empty image: nothing is written (the original's border reads would hit an empty buffer)
        _k_wiener(img, 5)
    return img


def run_3by3_wiener_filtering(image: np.ndarray) -> np.ndarray:
    """Adaptive Wiener filter on 3x3 windows (``Run3by3WienerFiltering``, case 56).

    Same structure as :func:`run_5by5_wiener_filtering`; the original's correction term
    lacks the ``* vn3`` factor of the 5x5 variant (reproduced).

    Args:
        image: uint8 gray image (H, W) with ``W <= 1442`` (``ValueError`` otherwise, buffer
            overflow in the original).

    Returns:
        uint8 (H, W) filtered image.
    """
    img = as_gray(image).copy()
    if img.shape[1] > 1442:
        raise ValueError(f"image width {img.shape[1]} > 1442 overflows the original's 3x3 Wiener buffers")
    if img.size:            # empty image: nothing is written (the original's border reads would hit an empty buffer)
        _k_wiener(img, 3)
    return img
