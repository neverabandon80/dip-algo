"""Color space conversions into separate 8-bit planes (port of ``ColorSpiltAndMerge``).

License note: ``convert_rgb_data_to_kender_hsi_data``, ``convert_rgb_data_to_l1l2l3_data``,
``convert_rgb_data_to_nr_ng_nb_data``, ``convert_rgb_data_to_i1i2i3_data`` and
``convert_rgb_data_to_sct_data`` are derived from the Fourier image processing library
(M. Emre Celebi; ``colorspaces.c``: ``rgb_to_hsi_kender``, ``rgb_to_l1l2l3``,
``rgb_to_nrgb``, ``rgb_to_ohta``, ``rgb_to_sct``), GPL-2.0-or-later. This module is self-contained (no other dip_algo module imports it;
tests in ``tests/test_color_split_and_merge.py``, goldens in
``tests/golden/color_split_and_merge/``) so that it can be handled separately.

Entry points (driver cases ``COLOR_SPLIT_AND_MERGE:<N>``). Every function takes a uint8
BGR image of shape (H, W, 3) (the driver passes the color input, not the gray plane) and
returns uint8 planes of shape (H, W) in the original output-argument order:

* case 1 :func:`convert_rgb_data_to_various_gray_scale` (5 gray planes)
* case 2 :func:`convert_rgb_data_to_hsi_data` (+ ``ExtractHSIChannel``)
* case 3 :func:`convert_rgb_data_to_cmy_data`
* case 4 :func:`convert_rgb_data_to_cmyk_data`
* case 5 :func:`convert_rgb_data_to_hsl_data`
* case 6 :func:`convert_rgb_data_to_hls_data` (returns H, L, S)
* case 7 :func:`convert_rgb_data_to_yiq_data`
* case 8 :func:`convert_rgb_data_to_yuv_data`
* case 9 :func:`convert_rgb_data_to_xyz_data`
* case 10 :func:`convert_rgb_data_to_lab_data`
* case 11 :func:`convert_rgb_data_to_luv_data1` (+ the file-static ``RGBtoXYZ``/``XYZtoLUV``)
* case 12 :func:`convert_rgb_data_to_ycc_data`
* case 13 :func:`convert_rgb_data_to_ycocg_data`
* case 14 :func:`convert_rgb_data_to_ycbcr_data`
* case 15 :func:`convert_rgb_data_to_l1l2l3_data`
* case 16 :func:`convert_rgb_data_to_nr_ng_nb_data`
* case 17 :func:`convert_rgb_data_to_kender_hsi_data`
* case 18 :func:`convert_rgb_data_to_i1i2i3_data` (Ohta)
* case 19 :func:`convert_rgb_data_to_sct_data`
* case 20 :func:`convert_rgb_data_to_rby_data`

Conversion: the integer-only conversions (CMY, CMYK) are NumPy; every floating-point
conversion is a Numba kernel that mirrors the C loop body, operation order and precision
(C ``double`` -> float64, ``float`` -> float32; no fastmath). ``acos``/``atan2``/``pow``/
``sqrt`` are the libm functions, as in the original. ``pow(x, 2.0)`` and
``pow((float)x, (float)2)`` of the original are written ``x * x`` (GCC folds them to the
square; exact for these integer operands). Kernels that may divide by zero use
``error_model="numpy"`` (IEEE division as in C). No OpenCV call exists in the original,
so no cv2 is used.

Common C semantics reproduced: ``Limit()`` (clamp to [0, 255] in the operand's type)
followed by the ``(unsigned char)`` conversion (truncation toward zero); ``ROUND(X)``
(``NoiseRemovalConfig.h``: ``X < 0.0 ? X - 0.5 : X + 0.5`` in double) assigned to
``int`` (truncation). The ``(unsigned char)`` conversion of a NaN is undefined behavior
in C; the reference build (GCC, x86-64, ``cvttsd2si``) yields 0 and so does the port.

Differences from the original (intentional):

* Outputs are returned instead of written into caller buffers, and the intermediate
  ``colorRawData`` copy of the input (``ConvertIplImageToRGBData``) is not returned (it
  is the input itself; the driver never displays it).
* No size limit: the class has no work buffers of its own (the driver's 720x480 output
  buffers are caller-side), so any (H, W) including 0x0 is accepted.

Original behavior reproduced on purpose (marked "Original quirk" in the code):

* Kender HSI, "min = RED" branch: ``PI`` there is ``3.14f`` (``HOGFeatureConfig.h``
  redefines ``PI`` after ``NoiseRemovalConfig.h``; the last definition wins in this
  translation unit), so the hue is offset by ``(double)3.14f - pi``.
* YCC: ``nC2`` uses the red value twice (``nr * 0.373 + nr * -0.312``; green unused).
* HSI: the black pixel's saturation is ``0 * inf = NaN`` -> 0; the hue factor is
  ``57.2957951`` (``PI_FOR_COLOR`` is not used).
* XYZ/LAB use ``Y = ... + 0.144 * b`` (not 0.114) and ``Z = ... + 1.117 * b`` while
  LUV1's ``RGBtoXYZ`` uses ``X = ... + 0.2000 * b`` and ``Z = ... + 1.1120 * b``.
* RBY: pixels with ``R + G + B == 0`` are skipped (``continue``) and keep the
  zero-initialized destination (0 here).
* HLS: an undefined hue is ``-1`` before scaling and therefore clamps to 0.
* I1I2I3: I2 and I3 (in [-127.5, 127.5]) get no offset, so their negative half is 0.
* SCT: for R = G = 0 the third component is always 0 (``UNDEFINED_VAL_SCT`` is applied
  only to the second one, through ``Limit(ROUND(value))``); the angles (in [0, pi/2])
  are multiplied by 255, so angles above 1 radian saturate at 255.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit

from .._c import as_bgr

F32 = np.float32

# ColorSplitAndMergeConfig.h (Kender HSI constants; not parameters).
_PI_OVER_3 = 1.0471975511965977461542144610932
_FIVE_PI_OVER_3 = 5.2359877559829887307710723054658
_SQRT3 = 1.7320508075688772935274463415059
_NORM_C_1 = 0.0039215686274509803921568627450980
_NORM_C_3 = 0.0013071895424836601307189542483660
# Original quirk: the PI visible in ColorSplitAndMerge.cpp is HOGFeatureConfig.h's 3.14f.
_PI_KENDER = float(np.float32(3.14))


@dataclass
class ColorSplitAndMergeConfig:
    """Parameters of ``ColorSplitAndMergeConfig.h``.

    Color-conversion coefficients, white points and the constants inside the formulas
    define the conversions themselves and are not parameters.

    Attributes:
        UNDEFINED_VAL_L1L2L3: Output value of all three L1L2L3 components when
            R = G = B (header comment: "The value that represents an undefined output.
            The output values are undefined when R = G = B."). Stored as the original
            ``(unsigned char)`` of a double: -1 < value < 256, else ``ValueError``.
        UNDEFINED_VAL_NRNGNB: Output value of all three normalized RGB components when
            R + G + B = 0 (header comment: "The value that represents an undefined
            output. The output values are undefined when R = G = B." -- the code tests
            R + G + B == 0). Same range rule as above.
        UNDEFINED_VAL_SCT: Value of the second SCT component (angle A) when
            R = G = B = 0 (header comment: "undefined The value that represents an
            undefined output"); written as ``Limit(ROUND(value))``, i.e. rounded and
            clamped to [0, 255]. The third component is 0 regardless (from code). Must
            be finite with |value| < 2**31 - 1 (``int`` conversion), else ``ValueError``.
        UNDEFINED_VAL_KENDERHSI: Output value of undefined Kender HSI components: the
            hue when R = G = B and the saturation when R = G = B = 0 (header comment:
            ColorSplitAndMerge.h names it the parameter of ConvertRGBDataToKenderHSIData
            and states when hue/saturation are undefined). Stored like the original
            ``(unsigned char)`` of a double, so it must satisfy -1 < value < 256
            (otherwise the conversion is undefined behavior in C -> ``ValueError``).
    """

    UNDEFINED_VAL_L1L2L3: float = 0.0
    UNDEFINED_VAL_NRNGNB: float = 0.0
    UNDEFINED_VAL_KENDERHSI: float = 0.0
    UNDEFINED_VAL_SCT: float = 0.0


# --------------------------------------------------------------------------- C helpers
@njit(cache=True, inline="always")
def _u8(v):
    """``(unsigned char)Limit(v)`` for a double ``v``; NaN (Limit passes it) -> 0."""
    if v > 255.0:
        return np.uint8(255)
    if v < 0.0:
        return np.uint8(0)
    if v != v:  # cvttsd2si of NaN = INT_MIN, low byte 0 (reference build)
        return np.uint8(0)
    return np.uint8(np.int64(v))


@njit(cache=True, inline="always")
def _round_int(x):
    """``int v = ROUND(x)`` with ``ROUND`` of NoiseRemovalConfig.h (double arithmetic)."""
    if x < 0.0:
        return np.int64(x - 0.5)
    return np.int64(x + 0.5)


@njit(cache=True, inline="always")
def _limit_int(v):
    """``(unsigned char)Limit(v)`` for an ``int`` ``v``."""
    return np.uint8(255 if v > 255 else (0 if v < 0 else v))


def _planes(n, img):
    h, w = img.shape[:2]
    return tuple(np.zeros((h, w), np.uint8) for _ in range(n))


# --------------------------------------------------------------------------- case 1
@njit(cache=True)
def _k_various_gray(img, g0, g1, g2, g3, g4):
    sqrt3 = math.sqrt(3.0)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            b = np.int64(img[i, j, 0])
            g = np.int64(img[i, j, 1])
            r = np.int64(img[i, j, 2])
            g0[i, j] = np.uint8(np.int64(r * 0.2999 + g * 0.587 + b * 0.114))
            g1[i, j] = np.uint8(np.int64((r + g + b) / 3.0))
            g2[i, j] = np.uint8(g)
            # float: powf(x, 2) == x * x (exact), float sum, sqrtf, then / sqrt(3.0) in double
            fr, fg, fb = F32(r), F32(g), F32(b)
            s = F32(F32(F32(fr * fr) + F32(fg * fg)) + F32(fb * fb))
            g3[i, j] = np.uint8(np.int64(np.float64(np.sqrt(s)) / sqrt3))
            g4[i, j] = np.uint8(np.int64(r * 0.212671 + g * 0.715160 + b * 0.071169))


def convert_rgb_data_to_various_gray_scale(
        image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Five gray-scale versions of a BGR image (``ConvertRGBDataToVariousGrayScale``).

    Returns, in order: ``R*0.2999+G*0.587+B*0.114``, ``(R+G+B)/3``, ``G``,
    ``sqrt(R^2+G^2+B^2)/sqrt(3)`` (sum and square root in C ``float``) and
    ``R*0.212671+G*0.715160+B*0.071169``, each truncated to uint8.

    Args:
        image: uint8 BGR image (H, W, 3).
    """
    img = as_bgr(image)
    out = _planes(5, img)
    _k_various_gray(img, *out)
    return out


# --------------------------------------------------------------------------- case 2
@njit(cache=True, error_model="numpy")
def _k_hsi(img, ho, so, io):
    for x in range(img.shape[0]):
        for y in range(img.shape[1]):
            r = np.float64(img[x, y, 2])
            g = np.float64(img[x, y, 1])
            b = np.float64(img[x, y, 0])
            # ExtractHSIChannel
            i = (r + g + b) / 3.0
            m = g if g < b else b
            m = r if r < m else m
            s = 1.0 - (3.0 / (r + g + b)) * m  # black: 0 * inf = NaN (original quirk)
            s = 255.0 * s
            if r == g and g == b:
                h = 0.0
            else:
                angle = (r - 0.5 * g - 0.5 * b) / math.sqrt((r - g) * (r - g) + (r - b) * (g - b))
                h = math.acos(angle)
                h = h * 57.2957951
                if b / i > g / i:
                    h = 360.0 - h
                h = (h / 360.0) * 255.0
            ho[x, y] = _u8(h)
            so[x, y] = _u8(s)
            io[x, y] = _u8(i)


def convert_rgb_data_to_hsi_data(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """HSI planes (``ConvertRGBDataToHSIData`` + ``ExtractHSIChannel``).

    H = acos-based hue in degrees scaled to [0, 255] (0 when R = G = B), S = saturation
    times 255 (0 for a black pixel, see module notes), I = (R+G+B)/3; all truncated.

    Args:
        image: uint8 BGR image (H, W, 3).
    """
    img = as_bgr(image)
    out = _planes(3, img)
    _k_hsi(img, *out)
    return out


# --------------------------------------------------------------------------- cases 3, 4
def convert_rgb_data_to_cmy_data(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """C = 255 - R, M = 255 - G, Y = 255 - B (``ConvertRGBDataToCMYData``).

    Args:
        image: uint8 BGR image (H, W, 3).
    """
    img = as_bgr(image)
    return 255 - img[..., 2], 255 - img[..., 1], 255 - img[..., 0]


def convert_rgb_data_to_cmyk_data(
        image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """CMYK planes with K = min(C, M, Y) and C - K, M - K, Y - K (``ConvertRGBDataToCMYKData``).

    Args:
        image: uint8 BGR image (H, W, 3).
    """
    c, m, y = convert_rgb_data_to_cmy_data(image)
    k = np.minimum(y, np.minimum(c, m))
    return c - k, m - k, y - k, k


# --------------------------------------------------------------------------- case 5
@njit(cache=True)
def _k_hsl(img, ho, so, lo):
    for x in range(img.shape[0]):
        for y in range(img.shape[1]):
            nr = np.float64(img[x, y, 2]) / 255.0
            ng = np.float64(img[x, y, 1]) / 255.0
            nb = np.float64(img[x, y, 0]) / 255.0
            mx = nr
            if mx < ng:
                mx = ng
            if mx < nb:
                mx = nb
            mn = nr
            if mn > ng:
                mn = ng
            if mn > nb:
                mn = nb
            l = (mx + mn) / 2.0
            h = 0.0
            if mx == mn:
                s = 0.0
                h = 0.0
            else:
                delta = mx - mn
                if l < 0.5:
                    s = delta / (mx + mn)
                else:
                    s = delta / (2.0 - mx - mn)
                dr = (((mx - nr) / 6.0) + (delta / 2.0)) / delta
                dg = (((mx - ng) / 6.0) + (delta / 2.0)) / delta
                db = (((mx - nb) / 6.0) + (delta / 2.0)) / delta
                if nr == mx:
                    h = db - dg
                elif ng == mx:
                    h = 1.0 / 3.0 + dr - db
                elif nb == mx:
                    h = 2.0 / 3.0 + dg - dr
                if h < 0:
                    h += 1.0
                if h > 1:
                    h -= 1.0
            ho[x, y] = _u8(h * 255.0)
            so[x, y] = _u8(s * 255.0)
            lo[x, y] = _u8(l * 255.0)


def convert_rgb_data_to_hsl_data(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """H, S, L planes scaled to [0, 255] (``ConvertRGBDataToHSLData``, delta-based hue).

    Args:
        image: uint8 BGR image (H, W, 3).
    """
    img = as_bgr(image)
    out = _planes(3, img)
    _k_hsl(img, *out)
    return out


# --------------------------------------------------------------------------- case 6
@njit(cache=True)
def _k_hls(img, ho, lo, so):
    for x in range(img.shape[0]):
        for y in range(img.shape[1]):
            nr = np.float64(img[x, y, 2]) / 255.0
            ng = np.float64(img[x, y, 1]) / 255.0
            nb = np.float64(img[x, y, 0]) / 255.0
            mx = nr
            if mx < ng:
                mx = ng
            if mx < nb:
                mx = nb
            mn = nr
            if mn > ng:
                mn = ng
            if mn > nb:
                mn = nb
            l = (mx + mn) / 2.0
            h = 0.0
            if mx == mn:
                s = 0.0
                h = -1.0  # "NaN" of the original -> clamps to 0 after scaling
            else:
                delta = mx - mn
                if l < 0.5:
                    s = delta / (mx + mn)
                else:
                    s = delta / (2.0 - mx - mn)
                if nr == mx:
                    h = (ng - nb) / delta
                elif ng == mx:
                    h = 2.0 + (nb - nr) / delta
                elif nb == mx:
                    h = 4.0 + (nr - ng) / delta
                h *= 60.0
                if h < 0.0:
                    h += 360.0
            ho[x, y] = _u8((h / 360.0) * 255.0)
            lo[x, y] = _u8(l * 255.0)
            so[x, y] = _u8(s * 255.0)


def convert_rgb_data_to_hls_data(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """H, L, S planes scaled to [0, 255] (``ConvertRGBDataToHLSData``, sextant hue).

    Returned in the original argument order (H, L, S).

    Args:
        image: uint8 BGR image (H, W, 3).
    """
    img = as_bgr(image)
    out = _planes(3, img)
    _k_hls(img, *out)
    return out


# --------------------------------------------------------------------------- cases 7-9, 14
@njit(cache=True)
def _k_linear(img, o0, o1, o2, mode):
    for x in range(img.shape[0]):
        for y in range(img.shape[1]):
            r = np.float64(img[x, y, 2])
            g = np.float64(img[x, y, 1])
            b = np.float64(img[x, y, 0])
            if mode == 0:  # YIQ
                v0 = 0.299 * r + 0.587 * g + 0.114 * b
                v1 = 0.596 * r - 0.275 * g - 0.321 * b
                v2 = 0.212 * r - 0.523 * g + 0.312 * b
                v1 += 128.0
                v2 += 128.0
            elif mode == 1:  # YUV
                v0 = r * 0.299 + g * 0.587 + b * 0.114
                v1 = r * -0.169 + g * -0.332 + b * 0.500 + 128.0
                v2 = r * 0.500 + g * -0.419 + b * -0.0813 + 128.0
            elif mode == 2:  # XYZ
                v0 = 0.607 * r + 0.174 * g + 0.201 * b
                v1 = 0.299 * r + 0.587 * g + 0.144 * b
                v2 = 0.000 * r + 0.066 * g + 1.117 * b
            else:  # YCbCr
                v0 = 0.2999 * r + 0.587 * g + 0.114 * b
                v1 = -0.1687 * r - 0.3313 * g + 0.50 * b + 128.0
                v2 = 0.50 * r - 0.4187 * g - 0.0813 * b + 128.0
            o0[x, y] = _u8(v0)
            o1[x, y] = _u8(v1)
            o2[x, y] = _u8(v2)


def _linear(image, mode):
    img = as_bgr(image)
    out = _planes(3, img)
    _k_linear(img, *out, mode)
    return out


def convert_rgb_data_to_yiq_data(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Y, I + 128, Q + 128 planes (``ConvertRGBDataToYIQData``), clamped and truncated.

    Args:
        image: uint8 BGR image (H, W, 3).
    """
    return _linear(image, 0)


def convert_rgb_data_to_yuv_data(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Y, U + 128, V + 128 planes (``ConvertRGBDataToYUVData``), clamped and truncated.

    Args:
        image: uint8 BGR image (H, W, 3).
    """
    return _linear(image, 1)


def convert_rgb_data_to_xyz_data(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CIE X, Y, Z planes from 0-255 RGB (``ConvertRGBDataToXYZData``), clamped and truncated.

    Args:
        image: uint8 BGR image (H, W, 3).
    """
    return _linear(image, 2)


def convert_rgb_data_to_ycbcr_data(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Y, Cb + 128, Cr + 128 planes (``ConvertRGBDataToYCbCrData``), clamped and truncated.

    Args:
        image: uint8 BGR image (H, W, 3).
    """
    return _linear(image, 3)


# --------------------------------------------------------------------------- case 10
@njit(cache=True, inline="always")
def _lab_f(t):
    if t > 0.008856:
        return math.pow(t, 1.0 / 3.0)
    return (7.787 * t) + (16.0 / 116.0)


@njit(cache=True)
def _k_lab(img, lo, ao, bo):
    x0, y0, z0 = 0.98072, 1.00000, 1.18225
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            r = np.float64(img[i, j, 2])
            g = np.float64(img[i, j, 1])
            b = np.float64(img[i, j, 0])
            X = 0.607 * r + 0.174 * g + 0.201 * b
            Y = 0.299 * r + 0.587 * g + 0.144 * b
            Z = 0.000 * r + 0.066 * g + 1.117 * b
            x = _lab_f(X / x0)
            y = _lab_f(Y / y0)
            z = _lab_f(Z / z0)
            lo[i, j] = _u8((116.0 * y) - 16.0)
            ao[i, j] = _u8(504.3 * (x - y))
            bo[i, j] = _u8(201.7 * (y - z))


def convert_rgb_data_to_lab_data(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """L, A, B planes (``ConvertRGBDataToLABData``) from the 0-255 XYZ of case 9.

    White point (0.98072, 1.0, 1.18225); values are clamped to [0, 255] and truncated
    (negative A/B become 0, L saturates for most colors since XYZ is not normalized).

    Args:
        image: uint8 BGR image (H, W, 3).
    """
    img = as_bgr(image)
    out = _planes(3, img)
    _k_lab(img, *out)
    return out


# --------------------------------------------------------------------------- case 11
@njit(cache=True)
def _k_luv1(img, lo, uo, vo):
    x0, y0, z0 = 0.98072, 1.00000, 1.18225
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            red = np.float64(img[i, j, 2]) / 255.0
            green = np.float64(img[i, j, 1]) / 255.0
            blue = np.float64(img[i, j, 0]) / 255.0
            # RGBtoXYZ
            X = (0.6070 * red) + (0.1740 * green) + (0.2000 * blue)
            Y = (0.2990 * red) + (0.5870 * green) + (0.1440 * blue)
            Z = (0.0000 * red) + (0.0660 * green) + (1.1120 * blue)
            # XYZtoLUV
            if (Y / y0) > 0.008856:
                y = math.pow((Y / y0), (1.0 / 3.0))
            else:
                y = (7.787 * (Y / y0)) + (16.0 / 116.0)
            L = (116.0 * y) - 16.0
            if (X + (15.0 * Y) + (3.0 * Z)) == 0.0:
                U = 0.0
                V = 0.0
            else:
                u0 = (4.0 * x0) / (x0 + (15.0 * y0) + (3.0 * z0))
                v0 = (9.0 * y0) / (x0 + (15.0 * y0) + (3.0 * z0))
                u = (4.0 * X) / (X + (15.0 * Y) + (3.0 * Z))
                v = (9.0 * Y) / (X + (15.0 * Y) + (3.0 * Z))
                U = 13.0 * L * (u - u0)
                V = 13.0 * L * (v - v0)
            lo[i, j] = _u8(L * 255.0 / 100.0)
            uo[i, j] = _u8((U + 134.0) * 255.0 / 354.0)
            vo[i, j] = _u8((V + 140.0) * 255.0 / 256.0)


def convert_rgb_data_to_luv_data1(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """L, U, V planes (``ConvertRGBDataToLUVData1`` with ``RGBtoXYZ``/``XYZtoLUV``).

    RGB is normalized to [0, 1]; L*255/100, (U+134)*255/354 and (V+140)*255/256 are
    clamped to [0, 255] and truncated.

    Args:
        image: uint8 BGR image (H, W, 3).
    """
    img = as_bgr(image)
    out = _planes(3, img)
    _k_luv1(img, *out)
    return out


# --------------------------------------------------------------------------- cases 12, 13
@njit(cache=True)
def _k_ycc(img, yo, c1o, c2o):
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            nr = np.float64(img[i, j, 2]) / 255.0
            ng = np.float64(img[i, j, 1]) / 255.0
            nb = np.float64(img[i, j, 0]) / 255.0
            nY = nr * 0.213 + ng * 0.419 + nb * 0.081
            nC1 = nr * -0.131 + ng * -0.256 + nb * 0.387 + 0.612
            nC2 = nr * 0.373 + nr * -0.312 + nb * -0.061 + 0.537  # Original quirk: nr twice
            yo[i, j] = _limit_int(_round_int(nY * 255.0))
            c1o[i, j] = _limit_int(_round_int(nC1 * 255.0))
            c2o[i, j] = _limit_int(_round_int(nC2 * 255.0))


def convert_rgb_data_to_ycc_data(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Y, C1, C2 planes (``ConvertRGBDataToYCCData``, Intel IPP PhotoYCC coefficients),
    rounded; C2 uses red in place of green as in the original.

    Args:
        image: uint8 BGR image (H, W, 3).
    """
    img = as_bgr(image)
    out = _planes(3, img)
    _k_ycc(img, *out)
    return out


@njit(cache=True, inline="always")
def _round_d(x):
    """``ROUND(x)`` as a double expression (no int conversion)."""
    return x - 0.5 if x < 0.0 else x + 0.5


@njit(cache=True)
def _k_ycocg(img, yo, coo, cgo):
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            r = np.float64(img[i, j, 2])
            g = np.float64(img[i, j, 1])
            b = np.float64(img[i, j, 0])
            # int v = ROUND(..) + ROUND(..) ...: the ROUND terms are summed in double
            Y = np.int64(_round_d(r / 4.0) + _round_d(g / 2.0) + _round_d(b / 4.0))
            Co = np.int64(_round_d(r / 2.0) - _round_d(b / 2.0))
            Cg = np.int64(_round_d(-1.0 * r / 4.0) + _round_d(g / 2.0) - _round_d(b / 4.0))
            yo[i, j] = _limit_int(Y)
            coo[i, j] = _limit_int(Co)
            cgo[i, j] = _limit_int(Cg)


def convert_rgb_data_to_ycocg_data(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Y, Co, Cg planes (``ConvertRGBDataToYCoCgData``) from separately rounded terms;
    negative Co/Cg clamp to 0 (no offset is added).

    Args:
        image: uint8 BGR image (H, W, 3).
    """
    img = as_bgr(image)
    out = _planes(3, img)
    _k_ycocg(img, *out)
    return out


# --------------------------------------------------------------------------- cases 15, 16
def _undefined_uchar(name, value):
    """``(unsigned char)`` of the double ``undefined`` (defined only for -1 < v < 256)."""
    v = float(value)
    if not (-1.0 < v < 256.0):
        raise ValueError(f"{name} must be in (-1, 256), got {v}")
    return np.uint8(int(v))


@njit(cache=True, error_model="numpy")
def _k_l1l2l3(img, o1, o2, o3, undefined):
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            r = np.float64(img[i, j, 2])
            g = np.float64(img[i, j, 1])
            b = np.float64(img[i, j, 0])
            term1 = (r - g) * (r - g)
            term2 = (r - b) * (r - b)
            term3 = (g - b) * (g - b)
            sum_term = term1 + term2 + term3
            if sum_term == 0:  # RED == GREEN == BLUE
                o1[i, j] = undefined
                o2[i, j] = undefined
                o3[i, j] = undefined
            else:
                norm_term = 1.0 / sum_term
                o1[i, j] = _limit_int(_round_int(norm_term * term1 * 255.0))
                o2[i, j] = _limit_int(_round_int(norm_term * term2 * 255.0))
                o3[i, j] = _limit_int(_round_int(norm_term * term3 * 255.0))


def convert_rgb_data_to_l1l2l3_data(
        image: np.ndarray,
        config: ColorSplitAndMergeConfig | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gevers-Smeulders l1l2l3 planes (``ConvertRGBDataToL1L2L3Data``).

    l1 = (R-G)^2 / S, l2 = (R-B)^2 / S, l3 = (G-B)^2 / S with S the sum of the three
    squares, times 255 and rounded; ``config.UNDEFINED_VAL_L1L2L3`` where R = G = B.

    Args:
        image: uint8 BGR image (H, W, 3).
        config: Parameters.

    Raises:
        ValueError: ``UNDEFINED_VAL_L1L2L3`` outside (-1, 256) or NaN.
    """
    cfg = config or ColorSplitAndMergeConfig()
    und = _undefined_uchar("UNDEFINED_VAL_L1L2L3", cfg.UNDEFINED_VAL_L1L2L3)
    img = as_bgr(image)
    out = _planes(3, img)
    _k_l1l2l3(img, *out, und)
    return out


@njit(cache=True, error_model="numpy")
def _k_nrgb(img, o1, o2, o3, undefined):
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            r = np.float64(img[i, j, 2])
            g = np.float64(img[i, j, 1])
            b = np.float64(img[i, j, 0])
            s = r + g + b
            if s == 0:  # Singular case
                o1[i, j] = undefined
                o2[i, j] = undefined
                o3[i, j] = undefined
            else:
                norm_term = 1.0 / s
                o1[i, j] = _limit_int(_round_int(norm_term * r * 255.0))
                o2[i, j] = _limit_int(_round_int(norm_term * g * 255.0))
                o3[i, j] = _limit_int(_round_int(norm_term * b * 255.0))


def convert_rgb_data_to_nr_ng_nb_data(
        image: np.ndarray,
        config: ColorSplitAndMergeConfig | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalized RGB planes R/S, G/S, B/S (S = R+G+B) times 255, rounded
    (``ConvertRGBDataToNrNgNbData``); ``config.UNDEFINED_VAL_NRNGNB`` for black pixels.

    Args:
        image: uint8 BGR image (H, W, 3).
        config: Parameters.

    Raises:
        ValueError: ``UNDEFINED_VAL_NRNGNB`` outside (-1, 256) or NaN.
    """
    cfg = config or ColorSplitAndMergeConfig()
    und = _undefined_uchar("UNDEFINED_VAL_NRNGNB", cfg.UNDEFINED_VAL_NRNGNB)
    img = as_bgr(image)
    out = _planes(3, img)
    _k_nrgb(img, *out, und)
    return out


# --------------------------------------------------------------------------- case 17
@njit(cache=True, error_model="numpy")
def _k_kender(img, ho, so, io, undefined):
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            red = np.int64(img[i, j, 2])
            green = np.int64(img[i, j, 1])
            blue = np.int64(img[i, j, 0])
            tot = red + green + blue
            if red > blue and green >= blue:  # min = BLUE
                H = _PI_OVER_3 + math.atan2(_SQRT3 * (green - red), np.float64(green - blue + red - blue))
                S = 1.0 - (3.0 * blue / tot)
            elif green > red:  # min = RED; Original quirk: PI is 3.14f here
                H = _PI_KENDER + math.atan2(_SQRT3 * (blue - green), np.float64(blue - red + green - red))
                S = 1.0 - (3.0 * red / tot)
            elif blue > green:  # min = GREEN
                H = _FIVE_PI_OVER_3 + math.atan2(_SQRT3 * (red - blue), np.float64(red - green + blue - green))
                S = 1.0 - (3.0 * green / tot)
            elif red > blue:  # RED > BLUE = GREEN
                H = 0.0
                S = 1.0 - (3.0 * blue / tot)
            else:  # achromatic
                ho[i, j] = undefined
                if red == 0:
                    so[i, j] = undefined
                    io[i, j] = 0
                else:
                    so[i, j] = 0
                    io[i, j] = _limit_int(_round_int((_NORM_C_1 * red) * 255.0))
                continue
            I = _NORM_C_3 * tot
            ho[i, j] = _limit_int(_round_int(H * 255.0))
            so[i, j] = _limit_int(_round_int(S * 255.0))
            io[i, j] = _limit_int(_round_int(I * 255.0))


def convert_rgb_data_to_kender_hsi_data(
        image: np.ndarray,
        config: ColorSplitAndMergeConfig | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kender's fast exact HSI (``ConvertRGBDataToKenderHSIData``).

    H in [0, 2*pi], S in [0, 1] and I in [0, 1] are each multiplied by 255, rounded
    (``ROUND``) and clamped to [0, 255] (so hues above 1 radian saturate at 255).
    Undefined components (hue when R = G = B, saturation when R = G = B = 0) are
    ``config.UNDEFINED_VAL_KENDERHSI``.

    Args:
        image: uint8 BGR image (H, W, 3).
        config: Parameters.

    Raises:
        ValueError: ``UNDEFINED_VAL_KENDERHSI`` outside (-1, 256) or NaN (its
            ``(unsigned char)`` conversion is undefined behavior in the original).
    """
    cfg = config or ColorSplitAndMergeConfig()
    und = _undefined_uchar("UNDEFINED_VAL_KENDERHSI", cfg.UNDEFINED_VAL_KENDERHSI)
    img = as_bgr(image)
    out = _planes(3, img)
    _k_kender(img, *out, und)
    return out


# --------------------------------------------------------------------------- cases 18, 19
_ONE_OVER_3 = 0.33333333333333333333333333333333


@njit(cache=True)
def _k_ohta(img, o1, o2, o3):
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            red = np.int64(img[i, j, 2])
            green = np.int64(img[i, j, 1])
            blue = np.int64(img[i, j, 0])
            o1[i, j] = _limit_int(_round_int(_ONE_OVER_3 * (red + green + blue)))
            o2[i, j] = _limit_int(_round_int(0.5 * (red - blue)))
            o3[i, j] = _limit_int(_round_int(0.25 * (2 * green - red - blue)))


def convert_rgb_data_to_i1i2i3_data(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ohta I1 = (R+G+B)/3, I2 = (R-B)/2, I3 = (2G-R-B)/4, rounded and clamped to
    [0, 255] (``ConvertRGBDataToI1I2I3Data``; negative I2/I3 become 0).

    Args:
        image: uint8 BGR image (H, W, 3).
    """
    img = as_bgr(image)
    out = _planes(3, img)
    _k_ohta(img, *out)
    return out


@njit(cache=True)
def _k_sct(img, lo, ao, bo, und_a):
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            red = np.float64(img[i, j, 2])
            green = np.float64(img[i, j, 1])
            blue = np.float64(img[i, j, 0])
            if red == 0 and green == 0:  # Singular case
                lo[i, j] = _limit_int(_round_int(blue))
                ao[i, j] = und_a if blue == 0 else np.uint8(0)
                bo[i, j] = 0  # Original quirk: UNDEFINED_VAL_SCT not used here
            else:
                L = math.sqrt(red * red + green * green + blue * blue)
                angle_a = math.acos(blue / L)
                angle_b = math.atan2(green, red)
                lo[i, j] = _limit_int(_round_int(L))
                ao[i, j] = _limit_int(_round_int(angle_a * 255.0))
                bo[i, j] = _limit_int(_round_int(angle_b * 255.0))


def convert_rgb_data_to_sct_data(
        image: np.ndarray,
        config: ColorSplitAndMergeConfig | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Spherical coordinate transform (``ConvertRGBDataToSCTData``).

    L = |(R, G, B)| rounded, angle A = acos(B / L) and angle B = atan2(G, R) times 255,
    rounded; all clamped to [0, 255]. For R = G = 0: L = B, angle A = 0 (or
    ``Limit(ROUND(config.UNDEFINED_VAL_SCT))`` when B = 0 too), angle B = 0.

    Args:
        image: uint8 BGR image (H, W, 3).
        config: Parameters.

    Raises:
        ValueError: ``UNDEFINED_VAL_SCT`` not finite or |value| >= 2**31 - 1 (its
            ``int`` conversion would be undefined behavior in the original).
    """
    cfg = config or ColorSplitAndMergeConfig()
    v = float(cfg.UNDEFINED_VAL_SCT)
    if not (abs(v) < 2.0**31 - 1):
        raise ValueError(f"UNDEFINED_VAL_SCT must be finite with |value| < 2**31 - 1, got {v}")
    und_a = np.uint8(min(255, max(0, int(v - 0.5 if v < 0.0 else v + 0.5))))
    img = as_bgr(image)
    out = _planes(3, img)
    _k_sct(img, *out, und_a)
    return out


# --------------------------------------------------------------------------- case 20
@njit(cache=True)
def _k_rby(img, ro, bo, yo):
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            xR = np.int64(img[i, j, 2])
            xG = np.int64(img[i, j, 1])
            xB = np.int64(img[i, j, 0])
            S = xR + xG + xB
            if S == 0:
                continue  # Original quirk: destination keeps its zero initialization
            dR = xR - xB if xR - xG > xR - xB else xR - xG
            fR = F32(F32(dR) / F32(S)) if dR > 0 else F32(0.0)
            dB = xB - xG if xB - xR > xB - xG else xB - xR
            fB = F32(F32(dB) / F32(S)) if dB > 0 else F32(0.0)
            dY = xG - xB if xR - xB > xG - xB else xR - xB
            fY = F32(F32(dY) / F32(S)) if dY > 0 else F32(0.0)
            # float * int -> float, then + 0.5 in double
            ro[i, j] = _u8(np.float64(F32(fR * F32(255.0))) + 0.5)
            bo[i, j] = _u8(np.float64(F32(fB * F32(255.0))) + 0.5)
            yo[i, j] = _u8(np.float64(F32(fY * F32(255.0))) + 0.5)


def convert_rgb_data_to_rby_data(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Red, blue, yellow planes of Ruta et al. (``ConvertRGBDataToRBYData``).

    E.g. red = max(0, min(R - G, R - B)) / (R + G + B) in C ``float``, times 255 plus
    0.5, truncated; black pixels stay 0.

    Args:
        image: uint8 BGR image (H, W, 3).
    """
    img = as_bgr(image)
    out = _planes(3, img)
    _k_rby(img, *out)
    return out
