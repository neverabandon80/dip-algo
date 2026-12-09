"""Combined local-global (CLG) optical flow (port of ``CombinedLocalGlobalOF``).

License note: derived from IPOL "An Implementation of Combined Local-Global Optical Flow" (Jorge
Jara, Jose Delpiano, Mauricio Cerda; zoom, Gaussian and bicubic code by Javier Sanchez Perez),
BSD 2-Clause.

Entry point (driver case ``OPTICAL_FLOW:1``): :func:`run_combined_local_global_optical_flow`.

Conversion: Numba loops in ``double`` in the original's operation order (no fastmath). The Gaussian
adds its terms one kernel coefficient at a time over a whole row, which keeps the order of the
additions of every pixel and lets the loops be vectorized.

Original behavior reproduced on purpose (the first three come from the IPOL code):

* A pyramid level stops after one iteration when its first RMS change is 0.99 or more: the
  convergence test compares it with the start value 1.0.
* The Gaussian radius is ``int(2 * sigma)``: the window size 2.5 is stored in an ``int``. The left
  and top borders mirror without repeating the edge pixel, the right and bottom ones repeat it.
* The bicubic interpolation picks the row above or below from the sign of the *horizontal*
  coordinate, and left of or above the image it extrapolates instead of clamping the position.
* The display images store ``int(flow * 255 + 0.5)`` clamped to 0..255, so a motion of 1 pixel or
  more is 255 and a negative one is 0. Use the returned ``u`` and ``v`` for the flow itself.

Difference from the original: if the coarsest pyramid level is smaller than a Gaussian kernel
(below 26 pixels per side with the defaults) the original exits or reads outside its buffer; the
port raises ``ValueError``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit

from .._c import as_gray, sat_uchar_int

_WINDOW_SIZE = 2.5  # DEFAULT_GAUSSIAN_WINDOW_SIZE
_MIN_FILTER_SIZE = 3  # MIN_FILTER_SIZE_SIGMA
_ZOOM_SIGMA_ZERO = 0.6
_EPS = 1e-12


@dataclass
class CombinedLocalGlobalOFConfig:
    """Parameters of the CLG optical flow (``CombinedLocalGlobalOFConfig.h`` and the function). Only the defaults are verified against the original.

    Attributes:
        CLG_OF_ALPHA: Weight of the flow smoothness, above 0 (from code).
        CLG_OF_RHO: Sigma of the Gaussian over the motion tensor; 0 turns it off
            (from code).
        CLG_OF_SIGMA: Sigma of the Gaussian over the input images; below 0.4 it is off
            (from code).
        CLG_OF_ITER_NUM: Maximum number of iterations per pyramid level; 0 means an eighth of the
            level's pixel count (from code).
        SCALE_FACTOR: Size ratio of two pyramid levels, between 0 and 1 (constant in the function,
            from code).
        N_SCALES: Number of pyramid levels (constant in the function, from code).
    """

    CLG_OF_ALPHA: float = 200.0
    CLG_OF_RHO: float = 5.0
    CLG_OF_SIGMA: float = 1.0
    CLG_OF_ITER_NUM: int = 200
    SCALE_FACTOR: float = 0.65
    N_SCALES: int = 3


# ------------------------------------------------------------------ Gaussian smoothing
@njit(cache=True)
def _k_gaussian(img, b):
    """Separable convolution in place, rows first."""
    h, w = img.shape
    size = len(b)
    r = np.empty(w + 2 * size)
    for y in range(h):
        row = img[y]
        r[size:size + w] = row
        for i in range(1, size):
            r[i] = row[size - i]
        for i in range(size):
            r[size + w + i] = row[w - 1 - i]
        mid = r[size:size + w]
        for x in range(w):
            row[x] = b[0] * mid[x]
        for j in range(1, size):
            bj = b[j]
            lo, hi = r[size - j:size - j + w], r[size + j:size + j + w]
            for x in range(w):
                row[x] += bj * (lo[x] + hi[x])
    src = img.copy()
    for y in range(h):
        row, mid = img[y], src[y]
        for x in range(w):
            row[x] = b[0] * mid[x]
        for j in range(1, size):
            bj = b[j]
            p, q = y - j, y + j
            lo = src[-p if p < 0 else p]
            hi = src[2 * h - 1 - q if q >= h else q]
            for x in range(w):
                row[x] += bj * (lo[x] + hi[x])


def _gaussian(img: np.ndarray, sigma: float) -> None:
    """``RunGaussianSmoothing`` (in place, reflecting border)."""
    size = int(int(_WINDOW_SIZE) * sigma) + 1
    if size > min(img.shape):
        raise ValueError(f"image too small: the pyramid level {img.shape[1]}x{img.shape[0]} is smaller than "
                         f"the Gaussian kernel ({size} coefficients per side)")
    den = 2 * sigma * sigma
    b = [1 / (sigma * math.sqrt(2.0 * 3.1415926)) * math.exp(-i * i / den) for i in range(size)]
    norm = 0.0
    for x in b:
        norm += x
    norm = norm * 2 - b[0]
    _k_gaussian(img, np.array([x / norm for x in b]))


# ---------------------------------------------------------------- bicubic interpolation
@njit(cache=True)
def _clamp(x, n):
    """``NeumannBoundaryConditionTest``."""
    return 0 if x < 0 else (n - 1 if x >= n else x)


@njit(cache=True)
def _cubic(v0, v1, v2, v3, x):
    """``CubicInterpolationCell``."""
    return v1 + 0.5 * x * (v2 - v0 + x * (2.0 * v0 - 5.0 * v1 + 4.0 * v2 - v3 + x * (3.0 * (v1 - v2) + v3 - v0)))


@njit(cache=True)
def _bicubic_at(img, uu, vv):
    """``BicubicInterpolationAt`` with ``border_out`` false."""
    h, w = img.shape
    sx = -1 if uu < 0 else 1
    sy = -1 if vv < 0 else 1
    iu, iv = int(uu), int(vv)
    x, y = _clamp(iu, w), _clamp(iv, h)
    mx, my = _clamp(iu - sx, w), _clamp(iv - sx, h)  # my uses sx, as in the original
    dx, dy = _clamp(iu + sx, w), _clamp(iv + sy, h)
    ddx, ddy = _clamp(iu + 2 * sx, w), _clamp(iv + 2 * sy, h)
    fx, fy = uu - x, vv - y
    return _cubic(_cubic(img[my, mx], img[y, mx], img[dy, mx], img[ddy, mx], fy),
                  _cubic(img[my, x], img[y, x], img[dy, x], img[ddy, x], fy),
                  _cubic(img[my, dx], img[y, dx], img[dy, dx], img[ddy, dx], fy),
                  _cubic(img[my, ddx], img[y, ddx], img[dy, ddx], img[ddy, ddx], fy), fx)


@njit(cache=True, error_model="numpy")
def _k_zoom(img, hh, ww, factor_y, factor_x):
    out = np.empty((hh, ww))
    for i in range(hh):
        for j in range(ww):
            out[i, j] = _bicubic_at(img, j / factor_x, i / factor_y)
    return out


@njit(cache=True)
def _k_warp(img, u, v):
    """``BicubicInterpolationWarp``."""
    h, w = img.shape
    out = np.empty((h, w))
    for i in range(h):
        for j in range(w):
            out[i, j] = _bicubic_at(img, j + u[i, j], i + v[i, j])
    return out


def _downsample(img: np.ndarray, factor: float) -> np.ndarray:
    """``DownsampleImage``."""
    h, w = img.shape
    smooth = img.copy()
    _gaussian(smooth, _ZOOM_SIGMA_ZERO * math.sqrt(1.0 / (factor * factor) - 1.0))
    return _k_zoom(smooth, int(h * factor + 0.5), int(w * factor + 0.5), factor, factor)


def _upsample(img: np.ndarray, hh: int, ww: int) -> np.ndarray:
    """``UpsampleImage``."""
    return _k_zoom(img, hh, ww, hh / img.shape[0], ww / img.shape[1])


# ------------------------------------------------------------------------ CLG solver
@njit(cache=True)
def _k_motion_tensor(im1, im2):
    """``ComputeDerivatives``: the J coefficients 11, 12, 13, 22, 23 (33 is not used)."""
    h, w = im1.shape
    st = (-1.0 / 12, 8.0 / 12, 0.0, -8.0 / 12, 1.0 / 12)
    j11, j12, j13, j22, j23 = (np.empty((h, w)), np.empty((h, w)), np.empty((h, w)),
                               np.empty((h, w)), np.empty((h, w)))
    for i in range(h):
        row = im1[i]
        for j in range(w):
            fx = fy = 0.0
            for k in range(5):
                fy += st[k] * im1[_clamp(i + k - 2, h), j]
            for k in range(5):
                fx += st[k] * row[_clamp(j + k - 2, w)]
            ft = row[j] - im2[i, j]
            j11[i, j] = fx * fx
            j12[i, j] = fx * fy
            j13[i, j] = fx * ft
            j22[i, j] = fy * fy
            j23[i, j] = fy * ft
    return j11, j12, j13, j22, j23


@njit(cache=True)
def _copy_border(u, v, i, j, si, sj):
    """Copies the flow at (si, sj) to (i, j) and returns the two squared changes."""
    du, dv = u[si, sj] - u[i, j], v[si, sj] - v[i, j]
    u[i, j], v[i, j] = u[si, sj], v[si, sj]
    return du * du, dv * dv


@njit(cache=True)
def _boundary(u, v):
    """``BoundaryCondition``."""
    h, w = u.shape
    err = 0.0
    for j in range(1, w - 1):
        for i, si in ((0, 1), (h - 1, h - 2)):
            a, b = _copy_border(u, v, i, j, si, j)
            err += a
            err += b
    for i in range(1, h - 1):
        for j, sj in ((0, 1), (w - 1, w - 2)):
            a, b = _copy_border(u, v, i, j, i, sj)
            err += a
            err += b
    for i, si in ((0, 1), (h - 1, h - 2)):
        for j, sj in ((0, 1), (w - 1, w - 2)):
            a, b = _copy_border(u, v, i, j, si, sj)
            err += a
            err += b
    return err


@njit(cache=True, error_model="numpy")
def _relax(u, v, j11, j12, j13, j22, j23, alpha):
    """``RelaxPointwiseCoupledGaussSeidel``; returns the RMS change."""
    h, w = u.shape
    a4 = alpha * 2.0 + alpha * 2.0
    h2a = 1.0 / alpha
    err = 0.0
    for i in range(1, h - 1):
        up, u0, un = u[i - 1], u[i], u[i + 1]
        vp, v0, vn = v[i - 1], v[i], v[i + 1]
        r11, r12, r13, r22, r23 = j11[i], j12[i], j13[i], j22[i], j23[i]
        for j in range(1, w - 1):
            a, b, d = a4 + r11[j], r12[j], a4 + r22[j]
            discr = a * d - b * b
            if abs(discr) > _EPS:
                ru = alpha * (up[j] + un[j]) + alpha * (u0[j - 1] + u0[j + 1]) - r13[j]
                rv = alpha * (vp[j] + vn[j]) + alpha * (v0[j - 1] + v0[j + 1]) - r23[j]
                ul = (ru * d - b * rv) / discr
                vl = (a * rv - ru * b) / discr
            else:  # SORIterateAt with wFactor 1
                ul = (u0[j - 1] + up[j] + u0[j + 1] + un[j] - h2a * (b * v0[j] + r13[j])) / (4.0 + h2a * r11[j])
                vl = (v0[j - 1] + vp[j] + v0[j + 1] + vn[j] - h2a * (b * ul + r23[j])) / (4.0 + h2a * r22[j])
            err += (ul - u0[j]) * (ul - u0[j])
            err += (vl - v0[j]) * (vl - v0[j])
            u0[j] = ul
            v0[j] = vl
    err += _boundary(u, v)
    return math.sqrt(err / (h * w))


@njit(cache=True)
def _k_solve(j11, j12, j13, j22, j23, iterations, alpha):
    u, v = np.zeros(j11.shape), np.zeros(j11.shape)
    if iterations == 0:
        iterations = int(u.size / 8.0)
    error, change = 1.0, 0.0
    count = 0
    while count < iterations and change * 1.01 < error:
        if count > 0:
            error = change
        change = _relax(u, v, j11, j12, j13, j22, j23, alpha)
        count += 1
    return u, v


def _clg_level(im1, im2, iterations, alpha, rho):
    """``CalculateCombinedLocalGlobalOpticalFlow``: the flow increment of one pyramid level."""
    tensor = _k_motion_tensor(im1, im2)
    if rho > 0:
        for j in tensor:
            _gaussian(j, rho)
    return _k_solve(*tensor, iterations, alpha)


def calculate_flow(ref_gray: np.ndarray, tar_gray: np.ndarray,
                   config: CombinedLocalGlobalOFConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Dense flow ``(u, v)`` from ``ref_gray`` to ``tar_gray``, float64, in pixels
    (``CalculateMultiScaleCombinedLocalGlobalOpticalFlow``).

    Args:
        ref_gray: First image, uint8 (H, W).
        tar_gray: Second image, uint8 (H, W), same size.
        config: Parameters.
    """
    c = config or CombinedLocalGlobalOFConfig()
    ref, tar = as_gray(ref_gray, "ref_gray"), as_gray(tar_gray, "tar_gray")
    if ref.shape != tar.shape:
        raise ValueError(f"images must have the same size, got {ref.shape} and {tar.shape}")
    if not (c.CLG_OF_ALPHA > 0 and 0 < c.SCALE_FACTOR < 1 and c.N_SCALES >= 1):
        raise ValueError("CLG_OF_ALPHA must be above 0, SCALE_FACTOR between 0 and 1, N_SCALES at least 1")
    levels = [(ref.astype(np.float64), tar.astype(np.float64))]
    if int(2 * (_WINDOW_SIZE * c.CLG_OF_SIGMA) + 1) >= _MIN_FILTER_SIZE:
        for img in levels[0]:
            _gaussian(img, c.CLG_OF_SIGMA)
    for _ in range(1, c.N_SCALES):
        i1, i2 = levels[-1]
        levels.append((_downsample(i1, c.SCALE_FACTOR), _downsample(i2, c.SCALE_FACTOR)))

    u, v = np.zeros(levels[-1][0].shape), np.zeros(levels[-1][0].shape)
    for s in range(c.N_SCALES - 1, -1, -1):
        i1, i2 = levels[s]
        du, dv = _clg_level(i1, _k_warp(i2, u, v), c.CLG_OF_ITER_NUM, float(c.CLG_OF_ALPHA), c.CLG_OF_RHO)
        u += du
        v += dv
        if s > 0:
            h, w = levels[s - 1][0].shape
            u = _upsample(u, h, w) * (1.0 / c.SCALE_FACTOR)
            v = _upsample(v, h, w) * (1.0 / c.SCALE_FACTOR)
    return u, v


def run_combined_local_global_optical_flow(ref_gray: np.ndarray, tar_gray: np.ndarray,
                                           config: CombinedLocalGlobalOFConfig | None = None
                                           ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``RunCombinedLocalGlobalOpticalFlow``: CLG optical flow and its two display images.

    Args:
        ref_gray: First image, uint8 (H, W).
        tar_gray: Second image, uint8 (H, W), same size.
        config: Parameters.

    Returns:
        ``(horizontal, vertical, u, v)``: the uint8 windows "Horizontal Component Image" and
        "Vertical Component Image", and the float64 flow fields in pixels.
    """
    u, v = calculate_flow(ref_gray, tar_gray, config)
    horizontal, vertical = (sat_uchar_int((x * 255.0 + 0.5).astype(np.int32)) for x in (u, v))
    return horizontal, vertical, u, v
