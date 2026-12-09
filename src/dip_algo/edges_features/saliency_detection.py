"""Salient region detection (port of ``SaliencyDetection``).

License note: :func:`run_salient_region_detection_using_vsfs` is derived from the saliency code
of Sebastian Montabone, BSD 3-Clause.

Three detectors, one per driver case:

* :func:`run_salient_region_detection_using_vsfs` - visual saliency features
  (center-surround on/off contrast from an integral image, Montabone & Soto).
  Uses OpenCV exactly where the original does (``cvCvtColor``, ``cvSmooth``,
  ``cvIntegral``); the per-pixel loops are Numba.
* :func:`run_fast_saliency_detection_using_maximum_symmetric_surround` - Achanta's
  maximum symmetric surround, the original's single-precision "Fast" variant.
* :func:`run_fast_saliency_detection_using_frequency_domain_analysis` - Achanta's
  frequency-tuned saliency, the original's single-precision "Fast" variant.

All float arithmetic keeps the original precision (C ``float`` -> float32, ``double``
-> float64) and operation order; every float32 constant is typed explicitly because
Numba would otherwise promote mixed float32/literal arithmetic to float64.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numba import njit

from .._c import as_bgr, as_gray

F32 = np.float32

# Fixed work-buffer size of the original (AlgoSetting.h VIDEO_WIDTH x VIDEO_HEIGHT).
_VIDEO_WIDTH, _VIDEO_HEIGHT = 720, 480

# Neighborhood radius per scale used by RunSalientRegionDetectionUsingVSFs.
_NEIGHBORHOODS = np.array([3 * 4, 3 * 4 * 2, 3 * 4 * 2 * 2, 7 * 4, 7 * 4 * 2, 7 * 4 * 2 * 2], np.int64)


@dataclass
class SaliencyDetectionConfig:
    """Parameters of ``SaliencyDetectionConfig.h``.

    Attributes:
        SCALE_NUMBER: Number of center-surround scales used by
            :func:`run_salient_region_detection_using_vsfs` (from code), 1..6
            (header comment: default 6).
    """

    SCALE_NUMBER: int = 2


# --------------------------------------------------------------------------- C helpers
@njit(cache=True, inline="always", error_model="numpy")
def _to_uchar(v):
    """C float/double -> unsigned char as compiled by GCC x86-64.

    Truncates toward zero and keeps the low byte; NaN (from 0/0 in a normalization
    with an all-zero image) becomes 0 like ``cvttsd2si``'s "integer indefinite".
    """
    if v != v:
        return np.uint8(0)
    return np.uint8(np.int64(v) & 0xFF)


@njit(cache=True, inline="always", error_model="numpy")
def _sat_uchar_round(a):
    """``SAT_UCHAR(a + 0.5f)`` with the macro's unparenthesized ``(unsigned)a + 0.5f`` test."""
    value = F32(a + F32(0.5))
    cond = F32(F32(np.int64(a) & 0xFFFFFFFF) + F32(0.5))
    if cond <= 255:
        return _to_uchar(value)
    return np.uint8(255) if value > 0 else np.uint8(0)


def _check_min_size(h, w):
    if h < 2 or w < 2:
        raise ValueError(f"image must be at least 2x2, got {w}x{h}")


# --------------------------------------------------------------------------- 1: VSFs
@njit(cache=True, error_model="numpy")
def _k_vsfs(gray, integ, neighborhoods):
    h, w = gray.shape
    ih, iw = integ.shape  # (h + 1, w + 1)
    # mMixedValuesOn/Off (16-bit, accessed as short; sums stay far below 2^15).
    mixed_on = np.zeros((h, w), np.int32)
    mixed_off = np.zeros((h, w), np.int32)
    for s in range(neighborhoods.shape[0]):
        nb = neighborhoods[s]
        for y in range(h):
            for x in range(w):
                # GetMean: clamp the window corners into the integral image.
                p1x = x - nb + 1
                p1y = y - nb + 1
                p2x = x + nb + 1
                p2y = y + nb + 1
                if p1x < 0:
                    p1x = 0
                elif p1x > iw - 1:
                    p1x = iw - 1
                if p2x < 0:
                    p2x = 0
                elif p2x > iw - 1:
                    p2x = iw - 1
                if p1y < 0:
                    p1y = 0
                elif p1y > ih - 1:
                    p1y = ih - 1
                if p2y < 0:
                    p2y = 0
                elif p2y > ih - 1:
                    p2y = ih - 1
                center = np.int32(gray[y, x])
                value = F32(np.int32(integ[p2y, p2x] + integ[p1y, p1x] - integ[p2y, p1x] - integ[p1y, p2x]))
                den = (p2x - p1x) * (p2y - p1y) - 1
                value = F32(F32(value - F32(center)) / F32(den))
                # GetIntensityScaled: positive parts stored as unsigned char.
                mean_on = F32(F32(center) - value)
                mean_off = F32(value - F32(center))
                if mean_on > 0:
                    mixed_on[y, x] += np.int32(_to_uchar(mean_on))
                if mean_off > 0:
                    mixed_off[y, x] += np.int32(_to_uchar(mean_off))
    # MixScales: normalize each sum by its maximum (float ratio, double product).
    max_on = 0
    max_off = 0
    for y in range(h):
        for x in range(w):
            if mixed_off[y, x] > max_off:
                max_off = mixed_off[y, x]
            if mixed_on[y, x] > max_on:
                max_on = mixed_on[y, x]
    on = np.empty((h, w), np.uint8)
    off = np.empty((h, w), np.uint8)
    for y in range(h):
        for x in range(w):
            on[y, x] = _to_uchar(255.0 * np.float64(F32(F32(mixed_on[y, x]) / F32(max_on))))
            off[y, x] = _to_uchar(255.0 * np.float64(F32(F32(mixed_off[y, x]) / F32(max_off))))
    # MixOnOff: on + off normalized by the larger single maximum. The sum can exceed
    # that maximum, giving values > 255 that wrap in the unsigned char conversion.
    m_on = 0
    m_off = 0
    for y in range(h):
        for x in range(w):
            if off[y, x] > m_off:
                m_off = np.int64(off[y, x])
            if on[y, x] > m_on:
                m_on = np.int64(on[y, x])
    max_val = m_on if m_on > m_off else m_off
    out = np.empty((h, w), np.uint8)
    for y in range(h):
        for x in range(w):
            s = np.int32(on[y, x]) + np.int32(off[y, x])
            out[y, x] = _to_uchar(255.0 * np.float64(F32(F32(s) / F32(max_val))))
    return out


def run_salient_region_detection_using_vsfs(
    image: np.ndarray, config: SaliencyDetectionConfig | None = None
) -> np.ndarray:
    """Saliency map from visual saliency features (``RunSalientRegionDetectionUsingVSFs``).

    The image is converted to gray (``cv2.cvtColor`` BGR2GRAY for color input), smoothed
    twice with a 3x3 Gaussian (replicated border, as the ``cvSmooth`` wrapper does) and
    integrated (``cv2.integral``, int32). For each of ``SCALE_NUMBER`` neighborhoods the
    mean of the surrounding window (excluding the center pixel) gives an on-center
    (pixel - mean) and off-center (mean - pixel) contrast; the scales are summed,
    normalized per polarity and finally on + off is normalized to 0..255.

    The original keeps 720x480 work images, so it only runs on 720x480 input (other
    sizes fail in ``cvCvtColor``); the port behaves as if those images had the input
    size, which reproduces the original exactly at 720x480.

    Args:
        image: uint8 (H, W, 3) BGR or (H, W) gray image, at least 2x2.
        config: Parameters; defaults to :class:`SaliencyDetectionConfig`.

    Returns:
        uint8 (H, W) saliency map.
    """
    cfg = config or SaliencyDetectionConfig()
    if not 1 <= cfg.SCALE_NUMBER <= len(_NEIGHBORHOODS):
        raise ValueError(f"SCALE_NUMBER must be in 1..{len(_NEIGHBORHOODS)}, got {cfg.SCALE_NUMBER}")
    if np.asarray(image).ndim == 3:
        gray = cv2.cvtColor(as_bgr(image), cv2.COLOR_BGR2GRAY)
    else:
        gray = as_gray(image).copy()  # CopyImage
    _check_min_size(*gray.shape)
    # "smooth pixels at least twice, as done by Frintrop and Itti"
    gray = cv2.GaussianBlur(gray, (3, 3), 0, borderType=cv2.BORDER_REPLICATE)
    gray = cv2.GaussianBlur(gray, (3, 3), 0, borderType=cv2.BORDER_REPLICATE)
    integ = cv2.integral(gray, sdepth=cv2.CV_32S)
    return _k_vsfs(gray, integ, _NEIGHBORHOODS[: cfg.SCALE_NUMBER])


# --------------------------------------------------------------------------- 3/4: Lab saliency
@njit(cache=True, inline="always", error_model="numpy")
def _lin(v):
    """sRGB channel linearization of the "Fast" variants (rounded constants kept)."""
    c = F32(F32(v) / F32(255.0))
    if c <= F32(0.04):
        return F32(c / F32(12.92))
    return F32(F32(F32(c + F32(0.05)) / F32(1.05)) ** F32(2.4))


@njit(cache=True, inline="always", error_model="numpy")
def _f_lab(t):
    if t > F32(0.008):
        return F32(t ** F32(0.33))
    return F32(F32(F32(F32(903.3) * t) + F32(16.0)) / F32(116.0))


@njit(cache=True, error_model="numpy")
def _rgb2lab_fast(img):
    """Per-pixel float Lab of the "Fast" variants (approximate constants as in the original)."""
    h, w = img.shape[0], img.shape[1]
    lut = np.empty(256, np.float32)
    for v in range(256):
        lut[v] = _lin(v)
    lc = np.empty((h, w), np.float32)
    ac = np.empty((h, w), np.float32)
    bc = np.empty((h, w), np.float32)
    for i in range(h):
        for j in range(w):
            r = lut[img[i, j, 2]]
            g = lut[img[i, j, 1]]
            b = lut[img[i, j, 0]]
            X = F32(F32(F32(r * F32(0.41)) + F32(g * F32(0.35))) + F32(b * F32(0.18)))
            Y = F32(F32(F32(r * F32(0.21)) + F32(g * F32(0.71))) + F32(b * F32(0.07)))
            Z = F32(F32(F32(r * F32(0.01)) + F32(g * F32(0.11))) + F32(b * F32(0.95)))
            fx = _f_lab(F32(X / F32(0.95)))
            fy = _f_lab(F32(Y / F32(1.0)))
            fz = _f_lab(F32(Z / F32(1.08)))
            lc[i, j] = F32(F32(F32(116.0) * fy) - F32(16.0))
            ac[i, j] = F32(F32(500.0) * F32(fx - fy))
            bc[i, j] = F32(F32(200.0) * F32(fy - fz))
    return lc, ac, bc


@njit(cache=True, error_model="numpy")
def _smooth3(src):
    """GaussianSmooth3by3: separable [1 2 1] with the kernel renormalized at borders."""
    h, w = src.shape
    kernel = np.array([1.0, 2.0, 1.0], np.float32)
    tmp = np.empty((h, w), np.float32)
    dst = np.empty((h, w), np.float32)
    for r in range(h):
        for c in range(w):
            ks = F32(0.0)
            s = F32(0.0)
            for cc in range(-1, 2):
                if c + cc >= 0 and c + cc < w:
                    s = F32(s + F32(src[r, c + cc] * kernel[1 + cc]))
                    ks = F32(ks + kernel[1 + cc])
            tmp[r, c] = F32(s / ks)
    for r in range(h):
        for c in range(w):
            ks = F32(0.0)
            s = F32(0.0)
            for rr in range(-1, 2):
                if r + rr >= 0 and r + rr < h:
                    s = F32(s + F32(tmp[r + rr, c] * kernel[1 + rr]))
                    ks = F32(ks + kernel[1 + rr])
            dst[r, c] = F32(s / ks)
    return dst


@njit(cache=True, error_model="numpy")
def _integral(src):
    h, w = src.shape
    out = np.empty((h, w), np.float32)
    for j in range(h):
        s = F32(0.0)
        for i in range(w):
            s = F32(s + src[j, i])
            out[j, i] = s if j == 0 else F32(out[j - 1, i] + s)
    return out


@njit(cache=True, inline="always", error_model="numpy")
def _integral_sum(ii, x1, y1, x2, y2):
    if x1 - 1 < 0 and y1 - 1 < 0:
        return ii[y2, x2]
    if x1 - 1 < 0:
        return F32(ii[y2, x2] - ii[y1 - 1, x2])
    if y1 - 1 < 0:
        return F32(ii[y2, x2] - ii[y2, x1 - 1])
    return F32(F32(F32(ii[y2, x2] + ii[y1 - 1, x1 - 1]) - ii[y1 - 1, x2]) - ii[y2, x1 - 1])


@njit(cache=True, error_model="numpy")
def _normalize_to_uchar(sal):
    """Min/max stretch to 0..255 with ``SAT_UCHAR(... + 0.5f)`` rounding (float)."""
    h, w = sal.shape
    max_val = F32(0.0)
    min_val = F32(1 << 30)
    for i in range(h):
        for j in range(w):
            if max_val < sal[i, j]:
                max_val = sal[i, j]
            if min_val > sal[i, j]:
                min_val = sal[i, j]
    rng = F32(max_val - min_val)
    if rng == 0:
        rng = F32(1.0)
    out = np.empty((h, w), np.uint8)
    for i in range(h):
        for j in range(w):
            out[i, j] = _sat_uchar_round(F32(F32(F32(255.0) * F32(sal[i, j] - min_val)) / rng))
    return out


@njit(cache=True, error_model="numpy")
def _k_mss(img):
    lc, ac, bc = _rgb2lab_fast(img)
    ls, as_, bs = _smooth3(lc), _smooth3(ac), _smooth3(bc)
    # Integral images of the UNsmoothed Lab planes, as in the original.
    li, ai, bi = _integral(lc), _integral(ac), _integral(bc)
    h, w = lc.shape
    sal = np.empty((h, w), np.float32)
    for j in range(h):
        yoff = min(j, h - j)
        y1 = max(j - yoff, 0)
        y2 = min(j + yoff, h - 1)
        for k in range(w):
            xoff = min(k, w - k)
            x1 = max(k - xoff, 0)
            x2 = min(k + xoff, w - 1)
            area = F32((x2 - x1 + 1) * (y2 - y1 + 1))
            lv = F32(_integral_sum(li, x1, y1, x2, y2) / area)
            av = F32(_integral_sum(ai, x1, y1, x2, y2) / area)
            bv = F32(_integral_sum(bi, x1, y1, x2, y2) / area)
            dl = F32(lv - ls[j, k])
            da = F32(av - as_[j, k])
            db = F32(bv - bs[j, k])
            sal[j, k] = F32(F32(F32(dl * dl) + F32(da * da)) + F32(db * db))
    return _normalize_to_uchar(sal)


def run_fast_saliency_detection_using_maximum_symmetric_surround(image: np.ndarray) -> np.ndarray:
    """Maximum symmetric surround saliency (``RunFastSaliencyDetectionUsingMaximumSymmetricSurround``).

    Single-precision Lab conversion with the original's rounded constants, a 3x3
    [1 2 1] smoothing, and for each pixel the squared Lab distance between the smoothed
    pixel and the mean of the largest window centered on it that fits in the image
    (from float integral images). Min/max normalized to 0..255 with rounding.

    Args:
        image: uint8 (H, W, 3) BGR image, at most 720 wide and 480 high (the original's
            fixed work buffers).

    Returns:
        uint8 (H, W) saliency map.
    """
    img = as_bgr(image)
    h, w = img.shape[:2]
    if w > _VIDEO_WIDTH or h > _VIDEO_HEIGHT:
        raise ValueError(f"image larger than the original's {_VIDEO_WIDTH}x{_VIDEO_HEIGHT} buffers: {w}x{h}")
    return _k_mss(img)


@njit(cache=True, error_model="numpy")
def _k_ft(img):
    lc, ac, bc = _rgb2lab_fast(img)
    h, w = lc.shape
    sum_l = F32(0.0)
    sum_a = F32(0.0)
    sum_b = F32(0.0)
    for i in range(h):
        for j in range(w):
            sum_l = F32(sum_l + lc[i, j])
            sum_a = F32(sum_a + ac[i, j])
            sum_b = F32(sum_b + bc[i, j])
    n = F32(h * w)
    avg_l = F32(sum_l / n)
    avg_a = F32(sum_a / n)
    avg_b = F32(sum_b / n)
    ls, as_, bs = _smooth3(lc), _smooth3(ac), _smooth3(bc)
    sal = np.empty((h, w), np.float32)
    for i in range(h):
        for j in range(w):
            dl = F32(ls[i, j] - avg_l)
            da = F32(as_[i, j] - avg_a)
            db = F32(bs[i, j] - avg_b)
            sal[i, j] = F32(F32(F32(dl * dl) + F32(da * da)) + F32(db * db))
    return _normalize_to_uchar(sal)


def run_fast_saliency_detection_using_frequency_domain_analysis(image: np.ndarray) -> np.ndarray:
    """Frequency-tuned saliency (``RunFastSaliencyDetectionUsingFrequencyDomainAnalysis``).

    Single-precision Lab conversion (rounded constants as in the original), the squared
    Lab distance between the 3x3 [1 2 1]-smoothed pixel and the image mean (accumulated
    sequentially in float), min/max normalized to 0..255 with rounding.

    Args:
        image: uint8 (H, W, 3) BGR image with at most 720*480 pixels (the original's
            fixed work buffers).

    Returns:
        uint8 (H, W) saliency map.
    """
    img = as_bgr(image)
    h, w = img.shape[:2]
    if w * h > _VIDEO_WIDTH * _VIDEO_HEIGHT:
        raise ValueError(f"image has more pixels than the original's {_VIDEO_WIDTH}x{_VIDEO_HEIGHT} buffers: {w}x{h}")
    return _k_ft(img)
