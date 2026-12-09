"""Stereo matching with bilaterally weighted patches (port of ``StereoMatching``, case 7).

License note: derived from IPOL "Bilaterally Weighted Patches for Disparity Map Computation"
(Laura F. Julia, Pauline Tan, Pascal Monasse), GPL-3.0-or-later.

Entry point (driver case ``STEREO_MATCHING:7``): :func:`run_stereo_matching_using_adaptive_weight`.

Conversion: Numba loops in C ``float`` (float32) precision. The weighted costs add one window offset
at a time over a whole row, which keeps the order of the additions of every pixel (no fastmath) and
lets the loops be vectorized.

Original behavior reproduced on purpose: the weights combine the support of the first image only. The
original also fills the support weights of the second image (a preprocessor condition inverted from
the IPOL code), but its combination method never uses them, so they do not change the result and the
port does not compute them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit

from .._c import as_gray

F32 = np.float32


@dataclass
class StereoAdaptiveWeightConfig:
    """Parameters of case 7 (``StereoMatchingConfig.h``). Only the defaults are verified against the
    original.

    Attributes:
        tauCol: Largest color cost (from code).
        tauGrad: Largest gradient cost (from code).
        alpha: Weight of the gradient cost, 0 to 1; the color cost gets the rest (from code).
        gammaCol: Color range of the support weights (from code).
        gammaPos: Spatial range of the support weights (from code).
        radius: Radius of the support window (from code).
        tol_disp: Left-right disparity difference up to which a pixel is not occluded (from code).
        sigma_space: Spatial sigma of the weighted median that fills occlusions (from code).
        sigma_color: Color sigma of that median (from code).
        median_radius: Radius of that median (from code).
        DISPARITY_MIN: Smallest disparity, 0 or below (from code).
        DISPARITY_MAX: Largest disparity, inclusive (from code).
    """

    tauCol: float = 30.0
    tauGrad: float = 2.0
    alpha: float = 0.9
    gammaCol: float = 12.0
    gammaPos: float = 17.5
    radius: int = 17
    tol_disp: int = 1
    sigma_space: float = 9.0
    sigma_color: float = 25.5
    median_radius: int = 9
    DISPARITY_MIN: int = -12
    DISPARITY_MAX: int = -4


# -------------------------------------------------------------------- matching cost
def _grad_x(img: np.ndarray) -> np.ndarray:
    """``Image::gradX``."""
    g = np.empty_like(img)
    g[:, 0] = img[:, 1] - img[:, 0]
    g[:, 1:-1] = F32(0.5) * (img[:, 2:] - img[:, :-2])
    g[:, -1] = img[:, -1] - img[:, -2]
    return g


def _cost_volume(im1, im2, c: StereoAdaptiveWeightConfig) -> np.ndarray:
    """``ComputeCostVolume``: one cost image per disparity."""
    h, w = im1.shape
    g1, g2 = _grad_x(im1), _grad_x(im2)
    tau_col, tau_grad, alpha = F32(c.tauCol), F32(c.tauGrad), F32(c.alpha)
    color_weight = F32(1) - alpha
    n = c.DISPARITY_MAX - c.DISPARITY_MIN + 1
    cost = np.full((n, h, w), color_weight * tau_col + alpha * tau_grad, F32)
    for k in range(n):
        d = c.DISPARITY_MIN + k
        a, b = max(0, -d), min(w, w - d)
        if a < b:
            color = np.minimum(np.abs(im1[:, a:b] - im2[:, a + d:b + d]), tau_col)
            grad = np.minimum(np.abs(g1[:, a:b] - g2[:, a + d:b + d]), tau_grad)
            cost[k, :, a:b] = color_weight * color + alpha * grad
    return cost


@njit(cache=True)
def _k_weights(gamma_col, gamma_pos, r):
    """Tables of the support weights: by gray level difference and by window offset."""
    dist_c = np.empty(256, F32)
    e2 = F32(math.exp(F32(-1) / gamma_col))
    dist_c[0] = F32(1)
    for x in range(1, 256):
        dist_c[x] = e2 * dist_c[x - 1]
    dist_p = np.empty((2 * r + 1, 2 * r + 1), F32)
    for y in range(-r, r + 1):
        for x in range(-r, r + 1):
            dist_p[y + r, x + r] = math.exp(F32(-2) * np.sqrt(F32(x * x + y * y)) / gamma_pos)
    return dist_c, dist_p


@njit(cache=True, error_model="numpy")
def _k_disparity(gray, cost, dist_c, dist_p, d_min):
    """``ComputeDisparityUsingAdaptiveWeights``: disparities of both images (right one negated)."""
    nd, h, w = cost.shape
    r = dist_p.shape[0] // 2
    disp1 = np.full((h, w), F32(d_min - 1), F32)
    disp2 = np.full((h, w), F32(d_min - 1), F32)
    num, den = np.empty((nd, w), F32), np.empty((nd, w), F32)
    comb = np.empty(w, F32)
    best1, best2 = np.empty(w, F32), np.empty(w, F32)
    fmax = np.finfo(np.float32).max
    for y in range(h):
        num[:] = 0
        den[:] = 0
        center = gray[y]
        for dy in range(max(-r, -y), min(r, h - 1 - y) + 1):
            row = gray[y + dy]
            for dx in range(-r, r + 1):
                x0, x1 = max(0, -dx), min(w, w - dx)
                if x0 >= x1:
                    continue
                dp = dist_p[dy + r, dx + r]
                # support weights of the first image around every pixel of the row
                cm, a, b = comb[x0:x1], row[x0 + dx:x1 + dx], center[x0:x1]
                for x in range(x1 - x0):
                    cm[x] = dp * dist_c[abs(a[x] - b[x])]
                for k in range(nd):  # CostCombined, for the x whose pixels all lie inside
                    d = d_min + k
                    lo, hi = max(x0, -d, -d - dx), min(x1, w - d, w - d - dx)
                    if lo >= hi:
                        continue
                    e = cost[k, y + dy, lo + dx:hi + dx]
                    nm, dn, cb = num[k, lo:hi], den[k, lo:hi], comb[lo:hi]
                    for x in range(hi - lo):
                        nm[x] += cb[x] * e[x]
                        dn[x] += cb[x]
        best1[:] = fmax
        best2[:] = fmax
        for x in range(w):
            for k in range(nd):
                q = x + d_min + k
                if 0 <= q < w:
                    cst = num[k, x] / den[k, x]
                    if best1[x] > cst:
                        best1[x] = cst
                        disp1[y, x] = d_min + k
                    if best2[q] > cst:
                        best2[q] = cst
                        disp2[y, q] = -(d_min + k)
    return disp1, disp2


# ----------------------------------------------------------------------- occlusions
@njit(cache=True)
def _k_detect_occlusion(disp1, disp2, value, tol):
    """``DetectOcclusion``."""
    h, w = disp1.shape
    for y in range(h):
        for x in range(w):
            d = int(disp1[y, x])
            if x + d < 0 or x + d >= w or abs(d + int(disp2[y, x + d])) > tol:
                disp1[y, x] = value


@njit(cache=True)
def _k_fill_max_x(disp, v_min):
    """``Image::fillMaxX``: occluded runs take the larger of their two neighbors' disparities."""
    h, w = disp.shape
    for y in range(h):
        x0, v0 = -1, v_min
        while x0 < w:
            x1 = x0 + 1
            while x1 < w and disp[y, x1] < v_min:
                x1 += 1
            v = v0
            if x1 < w:
                v0 = disp[y, x1]
                v = max(v, v0)
            for x in range(x0 + 1, x1):
                disp[y, x] = v
            x0 = x1


@njit(cache=True)
def _k_median3(img):
    """``Image::median(1)``: 3x3 median, with fewer pixels at the border."""
    h, w = img.shape
    out = np.empty((h, w), F32)
    v = np.empty(9, F32)
    for y in range(h):
        for x in range(w):
            n = 0
            for j in range(max(0, y - 1), min(h, y + 2)):
                for i in range(max(0, x - 1), min(w, x + 2)):
                    k = n  # insertion sort
                    p = img[j, i]
                    while k > 0 and v[k - 1] > p:
                        v[k] = v[k - 1]
                        k -= 1
                    v[k] = p
                    n += 1
            out[y, x] = v[n // 2]
    return out


@njit(cache=True)
def _k_weighted_median(dense, guidance, where, v_min, v_max, r, s_space, s_color):
    """``Image::weightedMedian``, at the pixels without a disparity in ``where``."""
    h, w = dense.shape
    out = dense.copy()
    hist = np.empty(v_max - v_min + 1, F32)
    for y in range(h):
        for x in range(w):
            if v_min <= where[y, x] <= v_max:
                continue
            hist[:] = 0
            for dy in range(max(-r, -y), min(r, h - 1 - y) + 1):
                for dx in range(max(-r, -x), min(r, w - 1 - x) + 1):
                    diff = guidance[y, x] - guidance[y + dy, x + dx]
                    wt = F32(math.exp(F32(F32(-(dx * dx + dy * dy)) * s_space - diff * diff * s_color)))
                    hist[int(dense[y + dy, x + dx]) - v_min] += wt
            total = F32(0)
            for t in hist:
                total += t
            half = total / F32(2)
            d, cumul = -1, F32(0)
            while cumul < half:
                d += 1
                cumul += hist[d]
            out[y, x] = v_min + d
    return out


# ----------------------------------------------------------------------- public API
def _display(disp: np.ndarray, d_min: int, d_max: int) -> np.ndarray:
    """``SaveDisparityImage``: absolute disparity, 0 where there is none."""
    valid = (disp >= d_min) & (disp <= d_max)
    return np.where(valid, np.minimum(np.abs(disp), 255), 0).astype(np.uint8)


def run_stereo_matching_using_adaptive_weight(ref_image: np.ndarray, tar_image: np.ndarray,
                                              config: StereoAdaptiveWeightConfig | None = None
                                              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``RunStereoMatchingUsingAdaptiveWeight`` (case 7): disparity map of a rectified pair.

    Args:
        ref_image: Left image, uint8 (H, W).
        tar_image: Right image, uint8 (H, W), same size.
        config: Parameters.

    Returns:
        ``(disparity, occlusion, filled)``: the uint8 windows "Disparity Map", "Occlusion Map"
        (the disparity map with occluded pixels set to 0) and "Filled Occlusion Map"; gray levels are
        absolute disparities.
    """
    c = config or StereoAdaptiveWeightConfig()
    ref, tar = as_gray(ref_image, "ref_image"), as_gray(tar_image, "tar_image")
    if ref.shape != tar.shape:
        raise ValueError(f"images must have the same size, got {ref.shape} and {tar.shape}")
    if ref.shape[0] < 1 or ref.shape[1] < 2:
        raise ValueError("images must be at least 2 pixels wide")
    d_min, d_max = c.DISPARITY_MIN, c.DISPARITY_MAX
    if d_min > d_max:
        raise ValueError("DISPARITY_MIN must not exceed DISPARITY_MAX")

    im1, im2 = ref.astype(F32), tar.astype(F32)
    dist_c, dist_p = _k_weights(F32(c.gammaCol), F32(c.gammaPos), c.radius)
    disp1, disp2 = _k_disparity(ref.astype(np.int32), _cost_volume(im1, im2, c), dist_c, dist_p, d_min)
    disparity = _display(disp1, d_min, d_max)

    _k_detect_occlusion(disp1, disp2, F32(d_min - 1), c.tol_disp)
    occlusion = _display(disp1, d_min, d_max)

    dense = disp1.copy()
    _k_fill_max_x(dense, F32(d_min))
    ss, sc = F32(c.sigma_space), F32(c.sigma_color)
    filled = _k_weighted_median(dense, _k_median3(im1), disp1, d_min, d_max, c.median_radius,
                                F32(1) / (ss * ss), F32(1) / (sc * sc))
    return disparity, occlusion, _display(filled, d_min, d_max)
