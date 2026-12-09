"""Window-based stereo matching (port of ``StereoMatching``, cases 1 to 6).

Entry points (driver cases ``STEREO_MATCHING:1`` to ``6``):
:func:`run_stereo_matching_using_local_search`, :func:`run_stereo_matching_using_ncc`,
:func:`run_stereo_matching_using_mad`, :func:`run_stereo_matching_using_sad`,
:func:`run_stereo_matching_using_ssd`, :func:`run_stereo_matching_using_nssd`.

Conversion: the window sums of gray levels are integers, so they are computed in any convenient
order (box sums, one window offset at a time over a whole row); everything computed in ``double``
keeps the original's operation order (no fastmath).

Original behavior reproduced on purpose:

* Case 1 matches windows of the *second* image against the first one, and clamps the column in the
  first image to ``width - WINDOW_WIDTH // 2``, so its last column is never used with the defaults.
* Cases 2 to 6 search only 10 columns to the left on the same row; ``SEARCH_WINDOW_SIZE`` only sets
  the unmatched margin. A matched pixel of the second image is not matched again, so the result
  depends on the scan order.
* Cases 2 to 6 draw ``abs(disparity - max) + 1`` at the pixels marked as matched in the *second*
  image, but take the disparity stored for the *first* image at the same position.
* Case 2 uses the absolute value of the correlation, so inverted windows match too.

Differences from the original: case 2 reads an uninitialized variable for a window without any
contrast; the port uses a correlation of 0 (no match). Where the original ends the program because
a correlation exceeds 1 by rounding (typically exactly equal windows), the port raises ``ValueError``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from .._c import as_gray

_UNMATCHED_POINT = 255
_WHITE = 255
_SEARCH = 10  # columns searched to the left (cases 2 to 6)


@dataclass
class StereoMatchingConfig:
    """Parameters of ``StereoMatchingConfig.h``. Only the defaults are verified against the original.

    Attributes:
        WINDOW_WIDTH: Width of the matching window of case 1, odd (header comment).
        WINDOW_HEIGHT: Height of the matching window of case 1, odd (header comment).
        SEARCH_RANGE_MIN: First disparity searched by case 1 (header comment).
        SEARCH_RANGE_MAX: End of the disparities searched by case 1, exclusive (header comment).
        TARGET_WINDOW_SIZE: Side of the matching window of cases 2 to 6, odd; the header suggests 9
            for case 2 and 5 for the others (header comment).
        SEARCH_WINDOW_SIZE: Half of it plus half the matching window is the margin without matches of
            cases 2 to 6, at least 20 (from code).
        CORRELATION_THRESHOLD: Case 2 accepts a match above this correlation (from code).
        MAD_MIN_DIFF_THRESHOLD: Case 3 accepts a match below this difference (from code).
        SAD_MIN_DIFF_THRESHOLD: Case 4 accepts a match below this difference (from code).
        SSD_MIN_DIFF_THRESHOLD: Case 5 accepts a match below this difference (from code).
        NSSD_MIN_DIFF_THRESHOLD: Case 6 accepts a match below this difference (from code).
    """

    WINDOW_WIDTH: int = 5
    WINDOW_HEIGHT: int = 5
    SEARCH_RANGE_MIN: int = -30
    SEARCH_RANGE_MAX: int = 50
    TARGET_WINDOW_SIZE: int = 5
    SEARCH_WINDOW_SIZE: int = 23
    CORRELATION_THRESHOLD: float = 0.7
    MAD_MIN_DIFF_THRESHOLD: float = 20.0
    SAD_MIN_DIFF_THRESHOLD: float = 520.0
    SSD_MIN_DIFF_THRESHOLD: float = 10640.0
    NSSD_MIN_DIFF_THRESHOLD: float = 0.01


def _pair(ref_image, tar_image) -> tuple[np.ndarray, np.ndarray]:
    ref, tar = as_gray(ref_image, "ref_image"), as_gray(tar_image, "tar_image")
    if ref.shape != tar.shape:
        raise ValueError(f"images must have the same size, got {ref.shape} and {tar.shape}")
    return ref, tar


def _box_sum(img: np.ndarray, hh: int, hw: int) -> np.ndarray:
    """Sums of the ``(2 hh + 1) x (2 hw + 1)`` windows that lie inside ``img`` (int32)."""
    s = np.zeros((img.shape[0] + 1, img.shape[1] + 1), np.int64)
    s[1:, 1:] = img.astype(np.int64).cumsum(0).cumsum(1)
    n, m = 2 * hh + 1, 2 * hw + 1
    return (s[n:, m:] - s[:-n, m:] - s[n:, :-m] + s[:-n, :-m]).astype(np.int32)


# --------------------------------------------------------------- case 1, local search
@njit(cache=True, error_model="numpy")
def _k_local_search(right, left, mean_r, var_r, mean_l, var_l, hh, hw, d_min, d_max, p):
    """``RunLocalSearch`` with ``GetFastZNCC``. ``left`` is padded: its column ``c - d_min`` is the
    clamped column ``c``; the statistics are indexed by the window's top left pixel."""
    h, w = right.shape
    n = w - 2 * hw
    disp = np.zeros((h, w), np.int32)
    prod = np.empty(w, np.int32)
    cov = np.empty(n, np.int32)
    best = np.empty(n)
    for y in range(h - 2 * hh):
        best[:] = 1e10
        out = disp[y + hh, hw:hw + n]
        for d in range(d_min, d_max):
            prod[:] = 0
            for row in range(y, y + 2 * hh + 1):
                a, b = right[row], left[row, d - d_min:d - d_min + w]
                for c in range(w):
                    prod[c] += np.int32(a[c]) * np.int32(b[c])
            cov[:] = 0
            for col in range(2 * hw + 1):
                q = prod[col:col + n]
                for x in range(n):
                    cov[x] += q[x]
            mr, vr = mean_r[y], var_r[y]
            ml, vl = mean_l[y, d - d_min:d - d_min + n], var_l[y, d - d_min:d - d_min + n]
            for x in range(n):
                c = cov[x] - np.int32(p * mr[x] * ml[x])
                if vr[x] == 0 or vl[x] == 0:
                    cost = 0.0
                else:
                    cost = -c / np.sqrt(np.float64(vr[x]) * np.float64(vl[x]))
                if cost < best[x]:
                    best[x] = cost
                    out[x] = d
    return disp


def run_stereo_matching_using_local_search(ref_image: np.ndarray, tar_image: np.ndarray,
                                           config: StereoMatchingConfig | None = None) -> np.ndarray:
    """``RunStereoMatchingUsingLocalSearch`` (case 1): best zero-mean normalized cross correlation.

    Args:
        ref_image: Left image, uint8 (H, W).
        tar_image: Right image, uint8 (H, W), same size.
        config: Parameters.

    Returns:
        The window "Disparity Map(Using Fast ZNCC)": uint8 disparity minus the smallest disparity
        (its absolute value if no disparity is negative); 0 at the border.
    """
    c = config or StereoMatchingConfig()
    left, right = _pair(ref_image, tar_image)
    h, w = right.shape
    hh, hw = c.WINDOW_HEIGHT // 2, c.WINDOW_WIDTH // 2
    out = np.zeros((h, w), np.uint8)
    if h <= 2 * hh or w <= 2 * hw:
        return out
    total = float(c.WINDOW_WIDTH * c.WINDOW_HEIGHT)
    p = (2 * hw + 1) * (2 * hh + 1) / (total * total)
    d_min, d_max = c.SEARCH_RANGE_MIN, c.SEARCH_RANGE_MAX
    if d_min >= d_max:
        raise ValueError("SEARCH_RANGE_MIN must be below SEARCH_RANGE_MAX")
    padded = left[:, np.clip(np.arange(d_min, w + d_max), 0, w - hw if hw else w - 1)]

    def stats(img):
        mean = _box_sum(img, hh, hw)
        square = _box_sum(img.astype(np.int32) ** 2, hh, hw)
        return mean, square - (p * mean * mean).astype(np.int32)

    disp = _k_local_search(right, padded, *stats(right), *stats(padded), hh, hw, d_min, d_max, p)
    inner = disp[hh:h - hh, hw:w - hw]
    lowest = inner.min()
    if lowest < 0:
        res = np.where(inner != _UNMATCHED_POINT, inner - lowest, 0)
    else:
        res = np.abs(inner)
    out[hh:h - hh, hw:w - hw] = res.astype(np.uint8)
    return out


# ------------------------------------------------------------ cases 2 to 6, left search
@njit(cache=True)
def _k_row_sums(left, right, i, margin, half, n, kind, sums):
    """Window sums at row ``i`` for every search offset: 0 absolute differences, 1 squared
    differences, 2 products."""
    sums[:] = 0
    for k in range(_SEARCH + 1):
        s = sums[k]
        for y in range(i - half, i + half + 1):
            for x0 in range(margin - half, margin + half + 1):
                a = left[y, x0:x0 + n]
                b = right[y, x0 + k - _SEARCH:x0 + k - _SEARCH + n]
                if kind == 0:
                    for x in range(n):
                        s[x] += abs(np.int32(a[x]) - np.int32(b[x]))
                elif kind == 1:
                    for x in range(n):
                        v = np.int32(a[x]) - np.int32(b[x])
                        s[x] += v * v
                else:
                    for x in range(n):
                        s[x] += np.int32(a[x]) * np.int32(b[x])


@njit(cache=True, error_model="numpy")
def _k_match_difference(left, right, margin, half, kind, divisor, sq_left, sq_right, threshold):
    """Matching loop of cases 3 to 6; case 6 passes the window sums of squares ``sq_left`` and
    ``sq_right`` (indexed by the window's top left pixel), the others empty arrays."""
    h, w = left.shape
    check = np.zeros((h, w), np.uint8)
    disp = np.zeros((h, w), np.int32)
    n = w - 2 * margin
    sums = np.empty((_SEARCH + 1, n), np.int32)
    normalized = sq_left.size > 0
    for i in range(margin, h - margin):
        _k_row_sums(left, right, i, margin, half, n, kind, sums)
        for x in range(n):
            j = x + margin
            best, best_k = 1000000.0, -1
            for k in range(_SEARCH + 1):
                q = j - _SEARCH + k
                if check[i, q] == _WHITE:
                    continue
                if normalized:
                    a, b = sq_left[i - half, j - half], sq_right[i - half, q - half]
                    if a == 0 or b == 0:
                        diff = 0.0
                    else:
                        diff = sums[k, x] / np.sqrt(np.float64(a) * np.float64(b))
                else:
                    diff = sums[k, x] / divisor
                if diff < best:
                    best, best_k = diff, k
            if best < threshold:
                disp[i, j] = best_k - _SEARCH
                check[i, j - _SEARCH + best_k] = _WHITE
    return check, disp


@njit(cache=True)
def _k_mean_sigma(img, half, area):
    """Mean and standard deviation of every window, indexed by its top left pixel."""
    h, w = img.shape
    size = 2 * half + 1
    avg, sigma = np.empty((h - size + 1, w - size + 1)), np.empty((h - size + 1, w - size + 1))
    for y in range(h - size + 1):
        for x in range(w - size + 1):
            total = 0
            for m in range(y, y + size):
                for n in range(x, x + size):
                    total += img[m, n]
            mean = total / area
            var = 0.0
            for m in range(y, y + size):
                for n in range(x, x + size):
                    v = img[m, n] - mean
                    var += v * v
            avg[y, x] = mean
            sigma[y, x] = np.sqrt(var / area)
    return avg, sigma


@njit(cache=True, error_model="numpy")
def _k_match_ncc(left, right, margin, half, area, threshold):
    """Matching loop of case 2; the last result is False if a correlation exceeds 1."""
    h, w = left.shape
    check = np.zeros((h, w), np.uint8)
    disp = np.zeros((h, w), np.int32)
    n = w - 2 * margin
    sums = np.empty((_SEARCH + 1, n), np.int32)
    avg_l, sig_l = _k_mean_sigma(left, half, area)
    avg_r, sig_r = _k_mean_sigma(right, half, area)
    for i in range(margin, h - margin):
        _k_row_sums(left, right, i, margin, half, n, 2, sums)
        for x in range(n):
            j = x + margin
            al, sl = avg_l[i - half, j - half], sig_l[i - half, j - half]
            best, best_k = threshold, -1
            for k in range(_SEARCH + 1):
                q = j - _SEARCH + k
                if check[i, q] == _WHITE:
                    continue
                ar, sr = avg_r[i - half, q - half], sig_r[i - half, q - half]
                corr = 0.0  # uninitialized in the original if a window has no contrast
                if sl != 0 and sr != 0:
                    corr = abs((sums[k, x] / area - al * ar) / (sl * sr))
                if corr > 1.0:
                    return check, disp, False
                if corr > best:
                    best, best_k = np.float32(corr), k
            if best > threshold:
                disp[i, j] = best_k - _SEARCH
                check[i, j - _SEARCH + best_k] = _WHITE
    return check, disp, True


def _margin(c: StereoMatchingConfig) -> tuple[int, int]:
    half = c.TARGET_WINDOW_SIZE // 2
    if c.TARGET_WINDOW_SIZE < 1 or c.SEARCH_WINDOW_SIZE // 2 < _SEARCH:
        raise ValueError("TARGET_WINDOW_SIZE must be at least 1 and SEARCH_WINDOW_SIZE at least 20")
    return half, c.SEARCH_WINDOW_SIZE // 2 + half


def _result(check: np.ndarray, disp: np.ndarray, margin: int) -> tuple[np.ndarray, np.ndarray]:
    """The disparity image drawn from the match image and the disparities."""
    h, w = check.shape
    inner = np.s_[margin:h - margin, margin:w - margin]
    out = np.zeros((h, w), np.uint8)
    d = disp[inner]
    out[inner] = np.where(check[inner] == _WHITE, np.abs(d - max(d.max(), -20)) + 1, 0)
    return out, check


def _run_difference(ref_image, tar_image, c, kind, divisor, normalized, threshold):
    left, right = _pair(ref_image, tar_image)
    half, margin = _margin(c)
    if min(left.shape) <= 2 * margin:
        return np.zeros(left.shape, np.uint8), np.zeros(left.shape, np.uint8)
    if normalized:
        squares = [_box_sum(x.astype(np.int32) ** 2, half, half) for x in (left, right)]
    else:
        squares = [np.empty((0, 0), np.int32)] * 2
    check, disp = _k_match_difference(left, right, margin, half, kind, float(divisor), *squares,
                                      float(np.float32(threshold)))
    return _result(check, disp, margin)


def run_stereo_matching_using_ncc(ref_image: np.ndarray, tar_image: np.ndarray,
                                  config: StereoMatchingConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``RunStereoMatchingUsingNCC`` (case 2): normalized cross correlation.

    Args:
        ref_image: Left image, uint8 (H, W).
        tar_image: Right image, uint8 (H, W), same size.
        config: Parameters.

    Returns:
        ``(disparity, matched)``: the uint8 windows "Disparity Map(Using NCC)" and "Matched
        Image(Corresponding Point: White)".

    Raises:
        ValueError: If a correlation exceeds 1 by rounding; the original ends the program.
    """
    c = config or StereoMatchingConfig()
    left, right = _pair(ref_image, tar_image)
    half, margin = _margin(c)
    if min(left.shape) <= 2 * margin:
        return np.zeros(left.shape, np.uint8), np.zeros(left.shape, np.uint8)
    check, disp, ok = _k_match_ncc(left, right, margin, half, float(c.TARGET_WINDOW_SIZE ** 2),
                                   float(np.float32(c.CORRELATION_THRESHOLD)))
    if not ok:
        raise ValueError("a correlation exceeds 1 by rounding (equal windows); the original stops here")
    return _result(check, disp, margin)


def run_stereo_matching_using_mad(ref_image: np.ndarray, tar_image: np.ndarray,
                                  config: StereoMatchingConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``RunStereoMatchingUsingMAD`` (case 3): mean absolute difference. Arguments and results as
    :func:`run_stereo_matching_using_ncc`.

    Args:
        ref_image: Left image, uint8 (H, W).
        tar_image: Right image, uint8 (H, W), same size.
        config: Parameters.
    """
    c = config or StereoMatchingConfig()
    return _run_difference(ref_image, tar_image, c, 0, c.TARGET_WINDOW_SIZE ** 2, False, c.MAD_MIN_DIFF_THRESHOLD)


def run_stereo_matching_using_sad(ref_image: np.ndarray, tar_image: np.ndarray,
                                  config: StereoMatchingConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``RunStereoMatchingUsingSAD`` (case 4): sum of absolute differences. Arguments and results as
    :func:`run_stereo_matching_using_ncc`.

    Args:
        ref_image: Left image, uint8 (H, W).
        tar_image: Right image, uint8 (H, W), same size.
        config: Parameters.
    """
    c = config or StereoMatchingConfig()
    return _run_difference(ref_image, tar_image, c, 0, 1, False, c.SAD_MIN_DIFF_THRESHOLD)


def run_stereo_matching_using_ssd(ref_image: np.ndarray, tar_image: np.ndarray,
                                  config: StereoMatchingConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``RunStereoMatchingUsingSSD`` (case 5): sum of squared differences. Arguments and results as
    :func:`run_stereo_matching_using_ncc`.

    Args:
        ref_image: Left image, uint8 (H, W).
        tar_image: Right image, uint8 (H, W), same size.
        config: Parameters.
    """
    c = config or StereoMatchingConfig()
    return _run_difference(ref_image, tar_image, c, 1, 1, False, c.SSD_MIN_DIFF_THRESHOLD)


def run_stereo_matching_using_nssd(ref_image: np.ndarray, tar_image: np.ndarray,
                                   config: StereoMatchingConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``RunStereoMatchingUsingNSSD`` (case 6): normalized sum of squared differences. Arguments and
    results as :func:`run_stereo_matching_using_ncc`.

    Args:
        ref_image: Left image, uint8 (H, W).
        tar_image: Right image, uint8 (H, W), same size.
        config: Parameters.
    """
    c = config or StereoMatchingConfig()
    return _run_difference(ref_image, tar_image, c, 1, 1, True, c.NSSD_MIN_DIFF_THRESHOLD)
