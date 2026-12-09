"""Color conversion and color-channel extraction (port of ``ColorConversion``).

License notes: :func:`convert_rgb2hsl` follows rgbhsv (Petr Kobalicek), zlib License;
:func:`convert_rgb2hsp` and :func:`change_color_saturation` follow public domain code by Darel Rex
Finley.

All functions take a uint8 BGR image of shape (H, W, 3) and return uint8 planes of
shape (H, W). The original implementation is a set of hand-written per-pixel loops.
Integer-only conversions are vectorized with NumPy; floating-point ones are Numba loops
that keep the original operation order and precision (C ``float`` -> float32, ``double``
-> float64). Every float32 constant is typed explicitly because Numba would otherwise
promote mixed float32/int or float32/literal arithmetic to float64.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from .._c import as_bgr, sat_uchar_int

F32 = np.float32

# ColorConversionConfig.h constants that are not tunable parameters.
_P_R, _P_G, _P_B = 0.299, 0.587, 0.114


@dataclass
class ColorConversionConfig:
    """Parameters of ``ColorConversionConfig.h``.

    Attributes:
        CHANGE_FACTOR: Saturation multiplier used by :func:`change_color_saturation`
            (from code): 0 = gray, 1 = unchanged, 2 = doubled.
    """

    CHANGE_FACTOR: float = 1.5


# --------------------------------------------------------------------------- C helpers
@njit(cache=True, inline="always")
def _limit(v):
    """``Limit()`` template on double: clamp to [0, 255]."""
    return 255.0 if v > 255 else (0.0 if v < 0 else v)


@njit(cache=True, inline="always")
def _to_uchar(v):
    """C float/double -> unsigned char conversion (truncation toward zero)."""
    return np.uint8(np.int64(v) & 0xFF)


@njit(cache=True, inline="always")
def _to_u32_as_f32(v):
    """C ``(unsigned)v`` for a float (GCC x86-64), then converted back to float."""
    return F32(np.int64(v) & 0xFFFFFFFF)


@njit(cache=True, inline="always")
def _sat_uchar_f(cond, value):
    """``SAT_UCHAR`` on a float expression stored to unsigned char.

    ``cond`` is the macro's ``<= 255`` operand as the unparenthesized expansion
    evaluates it, ``value`` the whole argument.
    """
    if cond <= 255:
        return _to_uchar(value)
    return np.uint8(255) if value > 0 else np.uint8(0)


@njit(cache=True, inline="always")
def _sat_uchar_i(v):
    return np.uint8(v if v <= 255 and v >= 0 else (255 if v > 0 else 0))


def _bgr(image):
    return as_bgr(image)


def _split_int(image):
    img = as_bgr(image)
    return img[..., 2].astype(np.int32), img[..., 1].astype(np.int32), img[..., 0].astype(np.int32)


# --------------------------------------------------------------------------- integer conversions
def extract_y_channel_in_rgb(image: np.ndarray) -> np.ndarray:
    """Y channel with the integer approximation ``(77R + 150G + 29B + 128) >> 8``.

    This is also the conversion the original driver applies to every color frame before
    running a gray-scale algorithm.

    Args:
        image: uint8 BGR image (H, W, 3).
    """
    r, g, b = _split_int(image)
    return sat_uchar_int((77 * r + 150 * g + 29 * b + 128) >> 8)


def convert_rgb2yuv(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integer YUV: Y as in :func:`extract_y_channel_in_rgb`, U/V offset by 128.

    Args:
        image: uint8 BGR image (H, W, 3).

    Returns:
        (y, u, v) planes.
    """
    r, g, b = _split_int(image)
    y = (77 * r + 150 * g + 29 * b + 128) >> 8
    u = (144 * (b - y) + 32768 + 128) >> 8
    v = (126 * (r - y) + 32768 + 128) >> 8
    return sat_uchar_int(y), sat_uchar_int(u), sat_uchar_int(v)


def split_rgb(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the (red, green, blue) planes (``SpiltRGB``).

    Args:
        image: uint8 BGR image (H, W, 3).
    """
    img = as_bgr(image)
    return img[..., 2].copy(), img[..., 1].copy(), img[..., 0].copy()


def extract_pure_rgby_using_rgby_filtering(
    image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure red/green/blue/yellow filters of RGB differences (``ExtractPureRGBYUsingRGBYFiltering``).

    Args:
        image: uint8 BGR image (H, W, 3).

    Returns:
        (red, green, blue, yellow) planes.
    """
    r, g, b = _split_int(image)
    red = (r - g) + (r - b) - np.abs(g - b)
    green = (g - r) + (g - b)
    blue = (b - r) + (b - g) - np.abs(r - g)
    yellow = (r - b) + (g - b)
    return tuple(sat_uchar_int(c) for c in (red, green, blue, yellow))


# --------------------------------------------------------------------------- double precision
@njit(cache=True)
def _k_gray(img):
    h, w = img.shape[0], img.shape[1]
    out = np.empty((h, w), np.uint8)
    for i in range(h):
        for j in range(w):
            r, g, b = np.float64(img[i, j, 2]), np.float64(img[i, j, 1]), np.float64(img[i, j, 0])
            out[i, j] = _to_uchar(_limit(0.299 * r + 0.587 * g + 0.114 * b))
    return out


def convert_rgb2gray(image: np.ndarray) -> np.ndarray:
    """Gray = trunc(Limit(0.299 R + 0.587 G + 0.114 B)) computed in double.

    Args:
        image: uint8 BGR image (H, W, 3).
    """
    return _k_gray(_bgr(image))


@njit(cache=True)
def _k_hsl(img):
    hgt, w = img.shape[0], img.shape[1]
    oh = np.empty((hgt, w), np.uint8)
    os_ = np.empty((hgt, w), np.uint8)
    ol = np.empty((hgt, w), np.uint8)
    for i in range(hgt):
        for j in range(w):
            rd = np.float64(img[i, j, 2]) / 255
            gd = np.float64(img[i, j, 1]) / 255
            bd = np.float64(img[i, j, 0]) / 255
            mx = max(rd, max(gd, bd))
            mn = min(rd, min(gd, bd))
            lum = (mx + mn) / 2
            if mx == mn:
                h = 0.0
                s = 0.0
            else:
                d = mx - mn
                s = d / (2 - mx - mn) if lum > 0.5 else d / (mx + mn)
                if mx == rd:
                    h = (gd - bd) / d + (6.0 if gd < bd else 0.0)
                elif mx == gd:
                    h = (bd - rd) / d + 2
                else:
                    h = (rd - gd) / d + 4
                h /= 6
            oh[i, j] = _to_uchar(_limit(h * 255 + 0.5))
            os_[i, j] = _to_uchar(_limit(s * 255 + 0.5))
            ol[i, j] = _to_uchar(_limit(lum * 255 + 0.5))
    return oh, os_, ol


def convert_rgb2hsl(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """HSL in [0, 255] computed in double (``ConvertRGB2HSL``).

    Args:
        image: uint8 BGR image (H, W, 3).

    Returns:
        (h, s, l) planes.
    """
    return _k_hsl(_bgr(image))


@njit(cache=True)
def _k_hsp(img):
    hgt, w = img.shape[0], img.shape[1]
    oh = np.empty((hgt, w), np.uint8)
    os_ = np.empty((hgt, w), np.uint8)
    op = np.empty((hgt, w), np.uint8)
    for i in range(hgt):
        for j in range(w):
            R = np.float64(img[i, j, 2]) / 255
            G = np.float64(img[i, j, 1]) / 255
            B = np.float64(img[i, j, 0]) / 255
            P = np.sqrt(R * R * _P_R + G * G * _P_G + B * B * _P_B)
            if R == G and R == B:
                H = 0.0
                S = 0.0
            elif R >= G and R >= B:
                if B >= G:
                    H = 6.0 / 6.0 - 1.0 / 6.0 * (B - G) / (R - G)
                    S = 1.0 - G / R
                else:
                    H = 0.0 / 6.0 + 1.0 / 6.0 * (G - B) / (R - B)
                    S = 1.0 - B / R
            elif G >= R and G >= B:
                if R >= B:
                    H = 2.0 / 6.0 - 1.0 / 6.0 * (R - B) / (G - B)
                    S = 1.0 - B / G
                else:
                    H = 2.0 / 6.0 + 1.0 / 6.0 * (B - R) / (G - R)
                    S = 1.0 - R / G
            else:
                if G >= R:
                    H = 4.0 / 6.0 - 1.0 / 6.0 * (G - R) / (B - R)
                    S = 1.0 - R / B
                else:
                    H = 4.0 / 6.0 + 1.0 / 6.0 * (R - G) / (B - G)
                    S = 1.0 - G / B
            oh[i, j] = _to_uchar(_limit(H * 255 + 0.5))
            os_[i, j] = _to_uchar(_limit(S * 255 + 0.5))
            op[i, j] = _to_uchar(_limit(P * 255 + 0.5))
    return oh, os_, op


def convert_rgb2hsp(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """HSP (hue, saturation, perceived brightness) in [0, 255] (``ConvertRGB2HSP``).

    Args:
        image: uint8 BGR image (H, W, 3).

    Returns:
        (h, s, p) planes.
    """
    return _k_hsp(_bgr(image))


@njit(cache=True)
def _k_saturation(img, change):
    hgt, w = img.shape[0], img.shape[1]
    o = np.empty((3, hgt, w), np.uint8)
    for i in range(hgt):
        for j in range(w):
            R = np.float64(img[i, j, 2]) / 255
            G = np.float64(img[i, j, 1]) / 255
            B = np.float64(img[i, j, 0]) / 255
            P = np.sqrt(R * R * _P_R + G * G * _P_G + B * B * _P_B)
            R = P + (R - P) * change
            G = P + (G - P) * change
            B = P + (B - P) * change
            o[0, i, j] = _to_uchar(_limit(R * 255 + 0.5))
            o[1, i, j] = _to_uchar(_limit(G * 255 + 0.5))
            o[2, i, j] = _to_uchar(_limit(B * 255 + 0.5))
    return o


def change_color_saturation(
    image: np.ndarray, config: ColorConversionConfig | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale saturation around perceived brightness by ``config.CHANGE_FACTOR``.

    Args:
        image: uint8 BGR image (H, W, 3).
        config: Parameters.

    Returns:
        (red, green, blue) planes.
    """
    cfg = config or ColorConversionConfig()
    o = _k_saturation(_bgr(image), float(cfg.CHANGE_FACTOR))
    return o[0], o[1], o[2]


@njit(cache=True)
def _k_red(img):
    hgt, w = img.shape[0], img.shape[1]
    out = np.empty((hgt, w), np.uint8)
    for i in range(hgt):
        for j in range(w):
            nr = np.float64(img[i, j, 2]) / 255
            ng = np.float64(img[i, j, 1]) / 255
            new_red = (nr - ng) * 0.5 + 0.5
            out[i, j] = _to_uchar(_limit(new_red * 255 + 0.5))
    return out


def extract_red_color_in_rgb(image: np.ndarray) -> np.ndarray:
    """Red emphasis ``(r - g) * 0.5 + 0.5`` on normalized channels (``ExtractRedColorInRGB``).

    Args:
        image: uint8 BGR image (H, W, 3).
    """
    return _k_red(_bgr(image))


# --------------------------------------------------------------------------- single precision


@njit(cache=True)
def _k_ruta_rby(img):
    hgt, w = img.shape[0], img.shape[1]
    o = np.zeros((3, hgt, w), np.uint8)
    for i in range(hgt):
        for j in range(w):
            xr = np.int64(img[i, j, 2])
            xg = np.int64(img[i, j, 1])
            xb = np.int64(img[i, j, 0])
            s = xr + xg + xb
            if s == 0:
                continue  # original leaves these pixels untouched (0 in a fresh buffer)
            dens = (
                xr - xb if xr - xg > xr - xb else xr - xg,
                xb - xg if xb - xr > xb - xg else xb - xr,
                xg - xb if xr - xb > xg - xb else xr - xb,
            )
            for c in range(3):
                d = dens[c]
                f = F32(F32(d) / F32(s)) if d > 0 else F32(0.0)
                # Limit(f*255 + 0.5): float product, then double addition.
                o[c, i, j] = _to_uchar(_limit(np.float64(F32(f * F32(255.0))) + 0.5))
    return o


def extract_rby_color_using_ruta(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Red/blue/yellow color maps of Ruta et al. (``ExtractRBYColorUsingRuta``).

    Pixels with R+G+B == 0 are left at 0 (the original skips them).

    Args:
        image: uint8 BGR image (H, W, 3).

    Returns:
        (red, blue, yellow) planes.
    """
    o = _k_ruta_rby(_bgr(image))
    return o[0], o[1], o[2]


@njit(cache=True)
def _k_normalized(img):
    hgt, w = img.shape[0], img.shape[1]
    o = np.empty((3, hgt, w), np.uint8)
    for i in range(hgt):
        for j in range(w):
            rgb = (np.int64(img[i, j, 2]), np.int64(img[i, j, 1]), np.int64(img[i, j, 0]))
            s = F32(rgb[0] + rgb[1] + rgb[2])
            for c in range(3):
                n = F32(0.0) if s == 0 else F32(F32(rgb[c]) / s)
                x = np.float64(F32(n * F32(255.0)))
                rounded = np.int64(x - 0.5 if x < 0.0 else x + 0.5)  # int r = ROUND(x)
                o[c, i, j] = _sat_uchar_i(rounded)
    return o


def convert_rgb2normalized_rgb(
    image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Chromaticity r = R/(R+G+B) etc. scaled to [0, 255] (``ConvertRGB2NormalizedRGB``).

    Args:
        image: uint8 BGR image (H, W, 3).

    Returns:
        (n_red, n_green, n_blue, n_bgr) where ``n_bgr`` is the (H, W, 3) BGR composite.
    """
    o = _k_normalized(_bgr(image))
    return o[0], o[1], o[2], np.stack([o[2], o[1], o[0]], axis=-1)


@njit(cache=True, inline="always")
def _rounding_f32(x):
    """``ROUNDING(X)`` macro on float: X < 0 ? X - 0.5f : X + 0.5f (stays float)."""
    return F32(x - F32(0.5)) if x < 0 else F32(x + F32(0.5))


@njit(cache=True)
def _k_ruta_rgby(img):
    hgt, w = img.shape[0], img.shape[1]
    o = np.empty((4, hgt, w), np.uint8)
    for i in range(hgt):
        for j in range(w):
            xr = np.int64(img[i, j, 2])
            xg = np.int64(img[i, j, 1])
            xb = np.int64(img[i, j, 0])
            s = xr + xg + xb
            R, G, B = F32(xr), F32(xg), F32(xb)
            pairs = ((R - G, R - B), (G - R, G - B), (B - R, B - G), (R - B, G - B))
            for c in range(4):
                if s == 0:
                    f = F32(0.0)
                else:
                    a, b = F32(pairs[c][0]), F32(pairs[c][1])
                    v = F32((a if a < b else b) / F32(s))
                    f = F32(0.0) if F32(0.0) > v else v  # GET_MAX_COLOR(0, v)
                o[c, i, j] = _sat_uchar_i(np.int64(_rounding_f32(F32(f * F32(255.0)))))
    return o


def extract_rgby_color_using_ruta(
    image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Red/green/blue/yellow color maps of Ruta et al. (``ExtractRGBYColorUsingRuta``).

    Args:
        image: uint8 BGR image (H, W, 3).

    Returns:
        (red, green, blue, yellow) planes.
    """
    o = _k_ruta_rgby(_bgr(image))
    return o[0], o[1], o[2], o[3]


@njit(cache=True)
def _k_itti(img):
    hgt, w = img.shape[0], img.shape[1]
    o = np.empty((5, hgt, w), np.uint8)
    for i in range(hgt):
        for j in range(w):
            R = np.int64(img[i, j, 2])
            G = np.int64(img[i, j, 1])
            B = np.int64(img[i, j, 0])
            s = R + G + B
            if s == 0:
                vals = (F32(0.0), F32(0.0), F32(0.0), F32(0.0), F32(0.0))
            else:
                vals = (
                    F32(F32(s) / F32(3.0)),
                    F32(F32(R) - F32((G + B) >> 1)),
                    F32(F32(G) - F32((R + B) >> 1)),
                    F32(F32(B) - F32((R + G) >> 1)),
                    F32(F32(F32((R + G) >> 1) - F32(abs(R - G) >> 1)) - F32(B)),
                )
            for c in range(5):
                x = _rounding_f32(vals[c])
                # SAT_UCHAR on a parenthesized float: the cast applies to the whole value.
                o[c, i, j] = _sat_uchar_f(_to_u32_as_f32(x), x)
    return o


def extract_irgby_color_using_itti(
    image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Intensity and broadly-tuned R/G/B/Y channels of Itti et al. (``ExtractIRGBYColorUsingItti``).

    Args:
        image: uint8 BGR image (H, W, 3).

    Returns:
        (intensity, red, green, blue, yellow) planes.
    """
    o = _k_itti(_bgr(image))
    return o[0], o[1], o[2], o[3], o[4]


@njit(cache=True)
def _k_basu(img):
    hgt, w = img.shape[0], img.shape[1]
    o = np.empty((2, hgt, w), np.uint8)
    for i in range(hgt):
        for j in range(w):
            r = np.int64(img[i, j, 2])
            g = np.int64(img[i, j, 1])
            b = np.int64(img[i, j, 0])
            vals = (F32(F32(r) - F32(F32(g + b) / F32(2.0))), F32(F32(g) - F32(b)))
            for c in range(2):
                x = vals[c]
                # SAT_UCHAR(x+0.5f): the (unsigned) cast binds to `x` only.
                o[c, i, j] = _sat_uchar_f(F32(_to_u32_as_f32(x) + F32(0.5)), F32(x + F32(0.5)))
    return o


def extract_ry_color_using_basu(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pure red and yellow maps of Basu et al. (``ExtractRYColorUsingBasu``).

    Args:
        image: uint8 BGR image (H, W, 3).

    Returns:
        (red, yellow) planes.
    """
    o = _k_basu(_bgr(image))
    return o[0], o[1]
