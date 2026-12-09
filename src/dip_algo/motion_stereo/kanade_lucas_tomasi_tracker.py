"""Kanade-Lucas-Tomasi (KLT) feature tracker (port of ``KanadeLucasTomasiTracker``).

License note: derived from KLT (Stan Birchfield), public domain.

Entry point (driver case ``KLT_TRACKER:1``): :func:`run_klt_tracker`, which selects the best
features of the first image (:func:`select_good_features`), tracks them to the second one
(:func:`track_feature_points`) and draws both lists.

Conversion: Numba loops in C ``float`` (float32) precision in the original's operation order (no
fastmath); the convolutions and window sums add one term at a time over a whole row, which keeps
the order of the additions of every pixel. The original's own quicksort is kept because it decides
the order of features with equal values. Circles are drawn with ``cv2.circle``.

Not ported, as the original's settings never run it: the affine consistency check, the lighting
insensitive mode, the sequential mode and the replacement of lost features. The original also saves
its smoothed, gradient and pyramid images as BMP files for inspection; the port writes no files.

Original behavior reproduced on purpose:

* No feature is selected within 24 pixels of the image border (defaults), so an image of 48 pixels
  or less per side has none.
* A feature whose 10th iteration converges still counts as ``KLT_MAX_ITERATIONS``.
* A kernel is recomputed only if sigma changes by more than 0.05.
* A feature lost with a small determinant at the coarse level is tested against the border with its
  coarse coordinates, so it is mostly reported as ``KLT_OOB``.

Difference from the original: if a pyramid level is narrower than a kernel radius (image sides
below 12 with the defaults) the original writes outside its buffers; the port raises ``ValueError``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from numba import njit

from .._c import as_bgr, as_gray

F32 = np.float32

KLT_TRACKED = 0
KLT_NOT_FOUND = -1
KLT_SMALL_DET = -2
KLT_MAX_ITERATIONS = -3
KLT_OOB = -4
KLT_LARGE_RESIDUE = -5

_MAX_KERNEL_WIDTH = 71
_ONE, _ZERO = F32(1), F32(0)
_ONE_PLUS_EPS = F32(1.001)


@dataclass
class KanadeLucasTomasiTrackerConfig:
    """Parameters of ``KanadeLucasTomasiTrackerConfig.h``. Only the defaults are verified against
    the original.

    Attributes:
        FEATURE_NUM: Number of features to select (header comment).
        mindist: Minimum distance between features (header comment).
        window_size: Side of the tracking window; made odd and at least 3 (from code).
        min_eigenvalue: Smallest eigenvalue allowed for selecting, at least 1 (header comment).
        min_determinant: Threshold of the determinant for determining lost features (header comment).
        min_displacement: Threshold for stopping tracking when the position changes little (header
            comment).
        max_iterations: Threshold for stopping tracking when there are too many iterations (header
            comment).
        max_residue: Threshold for stopping tracking when the residue, the mean absolute difference
            of the two windows, is large (header comment).
        grad_sigma: Sigma of the gradient kernels (from code).
        smooth_sigma_fact: Sigma of the smoothing as a fraction of ``window_size`` (from code).
        pyramid_sigma_fact: Sigma of the pyramid smoothing as a fraction of the subsampling (from
            code).
        step_factor: Size of the Newton steps; 2.0 comes from the equations, 1.0 seems to avoid
            overshooting (header comment).
        nSkippedPixels: Number of pixels skipped when finding features (header comment).
        smoothBeforeSelecting: Whether to smooth the image before selecting features (header
            comment).
        search_range: Largest expected motion in pixels; sets the number of pyramid levels and their
            subsampling (from code).
    """

    FEATURE_NUM: int = 100
    mindist: int = 10
    window_size: int = 7
    min_eigenvalue: int = 1
    min_determinant: float = 0.01
    min_displacement: float = 0.1
    max_iterations: int = 10
    max_residue: float = 10.0
    grad_sigma: float = 1.0
    smooth_sigma_fact: float = 0.1
    pyramid_sigma_fact: float = 0.9
    step_factor: float = 1.0
    nSkippedPixels: int = 0
    smoothBeforeSelecting: bool = True
    search_range: int = 15


# ---------------------------------------------------------------------- kernels
def _compute_kernels(sigma: np.float32) -> tuple[np.ndarray, np.ndarray]:
    """``ComputeKernels``: Gaussian and Gaussian derivative, cut below 1% of their maximum."""
    if not sigma > 0:
        raise ValueError("sigma must be above 0")
    hw = _MAX_KERNEL_WIDTH // 2
    den = F32(2) * sigma * sigma
    gauss = np.array([math.exp(float(F32(-i * i) / den)) for i in range(-hw, hw + 1)], F32)
    deriv = np.array([F32(-i) * gauss[i + hw] for i in range(-hw, hw + 1)], F32)

    def cut(k, peak):
        kept = np.flatnonzero(~(np.abs(k[:hw + 1] / peak) < F32(0.01)))
        if len(kept) == 0:
            raise ValueError(f"sigma {sigma} is too small")
        return k[kept[0]:_MAX_KERNEL_WIDTH - kept[0]]

    gauss, deriv = cut(gauss, F32(1)), cut(deriv, F32(sigma * F32(math.exp(-0.5))))
    total = F32(0)
    for g in gauss:
        total += g
    r = len(deriv) // 2
    moment = F32(0)
    for i in range(-r, r + 1):
        moment -= F32(i) * deriv[i + r]
    return gauss / total, deriv / moment


class _Kernels:
    """The kernel cache of the original (``gauss_kernel``, ``gaussderiv_kernel``, ``sigma_last``)."""

    def __init__(self, sigma):
        self.set(sigma)

    def set(self, sigma):
        self.gauss, self.deriv = _compute_kernels(sigma)
        self.sigma_last = sigma

    def use(self, sigma):
        if abs(float(sigma - self.sigma_last)) > 0.05:
            self.set(sigma)


@dataclass
class _Context:
    """Derived values of ``TrackingContext``."""

    window: int
    levels: int
    subsampling: int
    border: int
    smooth_sigma: np.float32
    pyramid_sigma: np.float32
    grad_sigma: np.float32
    kernels: _Kernels


def _context(c: KanadeLucasTomasiTrackerConfig) -> _Context:
    """``CreateTrackingContext`` with ``ChangeTrackingContextPyramid`` and
    ``UpdateTrackingContextBorder``."""
    window = c.window_size if c.window_size % 2 == 1 else c.window_size + 1
    window = max(window, 3)
    ratio = F32(c.search_range) / F32(window / 2.0)
    if ratio < 1.0:
        levels, ss = 1, 1
    elif ratio <= 3.0:
        levels, ss = 2, 2
    elif ratio <= 5.0:
        levels, ss = 2, 4
    elif ratio <= 9.0:
        levels, ss = 2, 8
    else:
        levels, ss = int(float(F32(math.log(7.0 * float(ratio) + 1.0) / math.log(8.0))) + 0.99), 8

    smooth_sigma = F32(c.smooth_sigma_fact) * F32(window)
    pyramid_sigma = F32(c.pyramid_sigma_fact) * F32(ss)
    kernels = _Kernels(smooth_sigma)
    invalid = len(kernels.gauss) // 2
    kernels.set(pyramid_sigma)
    pyramid_hw = len(kernels.gauss) // 2
    for _ in range(1, levels):
        invalid = int(float(F32(invalid + pyramid_hw) / F32(ss)) + 0.99)
    border = (invalid + window // 2) * ss ** (levels - 1)
    return _Context(window, levels, ss, border, smooth_sigma, pyramid_sigma, F32(c.grad_sigma), kernels)


# ------------------------------------------------------------------ convolution
@njit(cache=True)
def _k_convolve(img, kx, ky):
    """``ConvolveSeparate``: rows with ``kx``, then columns with ``ky``; zeros at the border."""
    h, w = img.shape
    tmp = np.zeros((h, w), F32)
    out = np.zeros((h, w), F32)
    nk = len(kx)
    r = nk // 2
    n = w - 2 * r
    if n > 0:
        for y in range(h):
            dst = tmp[y, r:r + n]
            for m in range(nk):
                k = kx[nk - 1 - m]
                src = img[y, m:m + n]
                for x in range(n):
                    dst[x] += src[x] * k
    nk = len(ky)
    r = nk // 2
    for y in range(r, h - r):
        dst = out[y]
        for m in range(nk):
            k = ky[nk - 1 - m]
            src = tmp[y - r + m]
            for x in range(w):
                dst[x] += src[x] * k
    return out


def _convolve(img: np.ndarray, kx: np.ndarray, ky: np.ndarray) -> np.ndarray:
    h, w = img.shape
    if w < len(kx) // 2 or h < len(ky) // 2:
        raise ValueError(f"image too small: the pyramid level {w}x{h} is smaller than the kernel radius")
    return _k_convolve(img, kx, ky)


def _smooth(img, sigma, kernels):
    """``ComputeSmoothedImage``."""
    kernels.use(sigma)
    return _convolve(img, kernels.gauss, kernels.gauss)


def _gradients(img, sigma, kernels):
    """``ComputeGradients``."""
    kernels.use(sigma)
    return _convolve(img, kernels.deriv, kernels.gauss), _convolve(img, kernels.gauss, kernels.deriv)


def _pyramid(gray, t: _Context):
    """Smoothed image pyramid with its gradients: a list of ``(img, gradx, grady)``, finest first."""
    imgs = [_smooth(gray.astype(F32), t.smooth_sigma, t.kernels)]
    for _ in range(1, t.levels):
        img = _smooth(imgs[-1], t.pyramid_sigma, t.kernels)
        h, w = img.shape[0] // t.subsampling, img.shape[1] // t.subsampling
        half = t.subsampling // 2
        imgs.append(np.ascontiguousarray(img[half::t.subsampling, half::t.subsampling][:h, :w]))
    return [(img, *_gradients(img, t.grad_sigma, t.kernels)) for img in imgs]


# ------------------------------------------------------------- feature selection
@njit(cache=True)
def _k_trackability(gradx, grady, border, hw, step):
    """Minimum eigenvalue of the gradient matrix of every candidate pixel, in scan order."""
    h, w = gradx.shape
    n = w - 2 * border
    ys = np.arange(border, h - border, step)
    xs = np.arange(border, w - border, step)
    vals = np.empty(len(ys) * len(xs), np.int32)
    k = 0
    for y in ys:
        gxx, gxy, gyy = np.zeros(n, F32), np.zeros(n, F32), np.zeros(n, F32)
        for yy in range(y - hw, y + hw + 1):
            for off in range(border - hw, border + hw + 1):
                rx, ry = gradx[yy, off:off + n], grady[yy, off:off + n]
                for x in range(n):
                    gxx[x] += rx[x] * rx[x]
                    gxy[x] += rx[x] * ry[x]
                    gyy[x] += ry[x] * ry[x]
        for x in xs:
            a, b, d = gxx[x - border], gxy[x - border], gyy[x - border]
            # FindMinimumEigenvalue
            vals[k] = int((a + d - np.sqrt((a - d) * (a - d) + F32(4) * b * b)) / F32(2))
            k += 1
    return ys, xs, vals


@njit(cache=True)
def _k_sort(val, idx):
    """``QuickSort`` (descending, not stable), with a stack in place of the recursion."""
    stack = [(0, len(val))]
    while stack:
        lo, n = stack.pop()
        while n > 1:
            p = lo + n // 2
            val[lo], val[p] = val[p], val[lo]
            idx[lo], idx[p] = idx[p], idx[lo]
            pivot = val[lo]
            i, j = 0, n
            while True:
                j -= 1
                while val[lo + j] < pivot:
                    j -= 1
                i += 1
                while i < j and val[lo + i] > pivot:
                    i += 1
                if i >= j:
                    break
                val[lo + i], val[lo + j] = val[lo + j], val[lo + i]
                idx[lo + i], idx[lo + j] = idx[lo + j], idx[lo + i]
            val[lo], val[lo + j] = val[lo + j], val[lo]
            idx[lo], idx[lo + j] = idx[lo + j], idx[lo]
            ln, rn = j, n - j - 1
            if ln < rn:
                stack.append((lo, ln))
                lo, n = lo + j + 1, rn
            else:
                stack.append((lo + j + 1, rn))
                n = ln


@njit(cache=True)
def _k_pick(ys, xs, val, idx, h, w, mindist, min_eigenvalue, xy, out):
    """``EnforceMinimumDistance``."""
    taken = np.zeros((h, w), np.uint8)
    d = mindist - 1
    n = 0
    for k in range(len(val)):
        if n >= len(out):
            break
        y, x = ys[idx[k] // len(xs)], xs[idx[k] % len(xs)]
        if not taken[y, x] and val[k] >= min_eigenvalue:
            xy[n, 0] = x
            xy[n, 1] = y
            out[n] = val[k]
            n += 1
            for iy in range(max(0, y - d), min(h, y + d + 1)):
                for ix in range(max(0, x - d), min(w, x + d + 1)):
                    taken[iy, ix] = 1


def _select(gray, c: KanadeLucasTomasiTrackerConfig, t: _Context):
    """``SelectGoodFeatures``."""
    img = gray.astype(F32)
    if c.smoothBeforeSelecting:
        img = _smooth(img, t.smooth_sigma, t.kernels)
    gradx, grady = _gradients(img, t.grad_sigma, t.kernels)
    xy = np.full((c.FEATURE_NUM, 2), -1, F32)
    out = np.full(c.FEATURE_NUM, KLT_NOT_FOUND, np.int32)
    h, w = gray.shape
    if h > 2 * t.border and w > 2 * t.border:
        ys, xs, val = _k_trackability(gradx, grady, t.border, t.window // 2, c.nSkippedPixels + 1)
        idx = np.arange(len(val))
        _k_sort(val, idx)
        _k_pick(ys, xs, val, idx, h, w, max(c.mindist, 0), max(c.min_eigenvalue, 1), xy, out)
    return xy, out


# --------------------------------------------------------------------- tracking
@njit(cache=True)
def _bilinear(x, y, img):
    """``BilinearInterpolate``."""
    xt, yt = int(x), int(y)
    ax, ay = F32(x - F32(xt)), F32(y - F32(yt))
    return ((_ONE - ax) * (_ONE - ay) * img[yt, xt] + ax * (_ONE - ay) * img[yt, xt + 1]
            + (_ONE - ax) * ay * img[yt + 1, xt] + ax * ay * img[yt + 1, xt + 1])


@njit(cache=True)
def _outside(x, y, nc, nr, hw):
    r = F32(hw)
    return (x - r < _ZERO or F32(nc) - (x + r) < _ONE_PLUS_EPS
            or y - r < _ZERO or F32(nr) - (y + r) < _ONE_PLUS_EPS)


@njit(cache=True, error_model="numpy")
def _k_track(x1, y1, x2, y2, img1, gx1, gy1, img2, gx2, gy2, hw,
             step_factor, max_iterations, smalls, th, max_residue):
    """``TrackFeaturePointsCore``; returns ``(status, x2, y2)``."""
    nr, nc = img1.shape
    iteration = 0
    while True:
        if _outside(x1, y1, nc, nr, hw) or _outside(x2, y2, nc, nr, hw):
            status = KLT_OOB
            break
        gxx = gxy = gyy = ex = ey = _ZERO
        for j in range(-hw, hw + 1):
            ya, yb = y1 + F32(j), y2 + F32(j)
            for i in range(-hw, hw + 1):
                xa, xb = x1 + F32(i), x2 + F32(i)
                diff = _bilinear(xa, ya, img1) - _bilinear(xb, yb, img2)
                gx = _bilinear(xa, ya, gx1) + _bilinear(xb, yb, gx2)
                gy = _bilinear(xa, ya, gy1) + _bilinear(xb, yb, gy2)
                gxx += gx * gx
                gxy += gx * gy
                gyy += gy * gy
                ex += diff * gx
                ey += diff * gy
        ex *= step_factor
        ey *= step_factor
        # SolveEquation
        det = gxx * gyy - gxy * gxy
        if det < smalls:
            status = KLT_SMALL_DET
            break
        status = KLT_TRACKED
        dx = (gyy * ex - gxy * ey) / det
        dy = (gxx * ey - gxy * ex) / det
        x2 += dx
        y2 += dy
        iteration += 1
        if not ((abs(dx) >= th or abs(dy) >= th) and iteration < max_iterations):
            break

    if _outside(x2, y2, nc, nr, hw):
        status = KLT_OOB
    if status == KLT_TRACKED:
        total = _ZERO
        for j in range(-hw, hw + 1):
            for i in range(-hw, hw + 1):
                total += abs(_bilinear(x1 + F32(i), y1 + F32(j), img1) - _bilinear(x2 + F32(i), y2 + F32(j), img2))
        side = 2 * hw + 1
        if total / F32(side * side) > max_residue:
            status = KLT_LARGE_RESIDUE
        elif iteration >= max_iterations:
            status = KLT_MAX_ITERATIONS
    return status, x2, y2


def _track(ref, tar, xy, val, c: KanadeLucasTomasiTrackerConfig, t: _Context):
    """``TrackFeaturePoints``."""
    pyr1, pyr2 = _pyramid(ref, t), _pyramid(tar, t)
    h, w = ref.shape
    ss = F32(t.subsampling)
    args = (t.window // 2, F32(c.step_factor), c.max_iterations, F32(c.min_determinant),
            F32(c.min_displacement), F32(c.max_residue))
    xy, val = xy.copy(), val.copy()
    for k in range(len(val)):
        if val[k] < 0:
            continue
        x, y = F32(xy[k, 0]), F32(xy[k, 1])
        for _ in range(t.levels):
            x, y = x / ss, y / ss
        xo, yo = x, y
        for r in range(t.levels - 1, -1, -1):
            x, y, xo, yo = x * ss, y * ss, xo * ss, yo * ss
            status, xo, yo = _k_track(x, y, F32(xo), F32(yo), *pyr1[r], *pyr2[r], *args)
            xo, yo = F32(xo), F32(yo)
            if status in (KLT_SMALL_DET, KLT_OOB):
                break
        # CheckOutOfBounds (xo, yo are coarse coordinates after a break at a coarse level)
        if xo < t.border or xo > w - 1 - t.border or yo < t.border or yo > h - 1 - t.border:
            status = KLT_OOB
        xy[k] = (xo, yo) if status == KLT_TRACKED else (-1, -1)
        val[k] = status
    return xy, val


# ------------------------------------------------------------------- public API
def select_good_features(gray: np.ndarray,
                         config: KanadeLucasTomasiTrackerConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``SelectGoodFeatures``: the ``FEATURE_NUM`` best features of a uint8 gray image.

    Args:
        gray: uint8 gray image (H, W).
        config: Parameters.

    Returns:
        ``(xy, val)``: float32 ``(FEATURE_NUM, 2)`` positions and int32 minimum eigenvalues, best
        first; a missing feature is ``(-1, -1)`` with ``KLT_NOT_FOUND``.
    """
    c = config or KanadeLucasTomasiTrackerConfig()
    return _select(as_gray(gray, "gray"), c, _context(c))


def track_feature_points(ref_gray: np.ndarray, tar_gray: np.ndarray, xy: np.ndarray, val: np.ndarray,
                         config: KanadeLucasTomasiTrackerConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``TrackFeaturePoints``: track the features of ``ref_gray`` with ``val >= 0`` to ``tar_gray``.

    Args:
        ref_gray: First image, uint8 (H, W).
        tar_gray: Second image, uint8 (H, W), same size.
        xy: ``(N, 2)`` feature positions.
        val: ``(N,)`` feature values.
        config: Parameters.

    Returns:
        ``(xy, val)`` in ``tar_gray``: ``val`` is ``KLT_TRACKED`` (0), or a negative ``KLT_*`` code
        with the position ``(-1, -1)``.
    """
    c = config or KanadeLucasTomasiTrackerConfig()
    ref, tar = as_gray(ref_gray, "ref_gray"), as_gray(tar_gray, "tar_gray")
    if ref.shape != tar.shape:
        raise ValueError(f"images must have the same size, got {ref.shape} and {tar.shape}")
    xy, val = np.asarray(xy, F32), np.asarray(val, np.int32)
    if val.ndim != 1 or xy.shape != (len(val), 2):
        raise ValueError(f"xy must have shape (N, 2) and val (N,), got {xy.shape} and {val.shape}")
    return _track(ref, tar, xy, val, c, _context(c))


def draw_features(image: np.ndarray, xy: np.ndarray, val: np.ndarray) -> np.ndarray:
    """``SaveFeatureImageToBMP`` without the file: a copy of the BGR image with a black circle of
    radius 3 around every feature with ``val >= 0``.

    Args:
        image: uint8 BGR image (H, W, 3).
        xy: ``(N, 2)`` feature positions.
        val: ``(N,)`` feature values.
    """
    out = as_bgr(image).copy()
    for (x, y), v in zip(xy, val):
        if v >= 0:
            cv2.circle(out, (int(float(x) + 0.5), int(float(y) + 0.5)), 3, (0, 0, 0), 1, cv2.LINE_8)
    return out


def run_klt_tracker(ref_gray: np.ndarray, tar_gray: np.ndarray, ref_image: np.ndarray, tar_image: np.ndarray,
                    config: KanadeLucasTomasiTrackerConfig | None = None) -> tuple[np.ndarray, ...]:
    """``RunKLTTracker``: select features in the first image and track them to the second one.

    Args:
        ref_gray: First image, uint8 (H, W).
        tar_gray: Second image, uint8 (H, W), same size.
        ref_image: First image in color, uint8 (H, W, 3) BGR, to draw the features on (not modified).
        tar_image: Second image in color, uint8 (H, W, 3) BGR (not modified).
        config: Parameters.

    Returns:
        ``(drawn1, drawn2, xy1, val1, xy2, val2)``: the windows "feat1.bmp" and "feat2.bmp" of the
        original, then the features of the first image and the tracked ones of the second image (see
        :func:`select_good_features` and :func:`track_feature_points`).
    """
    c = config or KanadeLucasTomasiTrackerConfig()
    xy1, val1 = select_good_features(ref_gray, c)
    xy2, val2 = track_feature_points(ref_gray, tar_gray, xy1, val1, c)
    return draw_features(ref_image, xy1, val1), draw_features(tar_image, xy2, val2), xy1, val1, xy2, val2
