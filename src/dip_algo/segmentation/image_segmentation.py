"""Color image segmentation (port of ``ImageSegmentation``).

:func:`color_segmentation_using_kmeans` - K-means on the RGB values (Numba).

The original contains several bugs that determine its output. They are reproduced on
purpose and marked "Original quirk" in the comments:

* K-means: the initial cluster centers are overwritten with pixel *counts* instead of
  means, and the convergence test needs all three components of a center to change.
  If no 3-bit color bin holds between 0 % and 10 % of the pixels there is no cluster and
  the original dereferences an empty table (crash); this port raises ``ValueError``.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .._c import as_bgr


# -------------------------------------------------------------------------- k-means
@njit(cache=True, inline="always")
def _nearest_cluster(k_cluster, r, g, b):
    """GetL2Norm + GetMinIndex: first index with norm < running min (start 10000.0)."""
    ret = 0
    mn = 10000.0
    for m in range(k_cluster.shape[0]):
        s = 0.0
        d = k_cluster[m, 0] - r
        s += d * d
        d = k_cluster[m, 1] - g
        s += d * d
        d = k_cluster[m, 2] - b
        s += d * d
        nv = np.sqrt(s)
        if nv < mn:
            mn = nv
            ret = m
    return ret


@njit(cache=True)
def _assign(k_cluster, red, green, blue, mask):
    for i in range(red.shape[0]):
        mask[i] = _nearest_cluster(k_cluster, np.float64(red[i]), np.float64(green[i]), np.float64(blue[i]))


@njit(cache=True)
def _k_kmeans(img, max_bin_ratio):
    h, w = img.shape[0], img.shape[1]
    npix = h * w
    blue = img[:, :, 0].copy().ravel()
    green = img[:, :, 1].copy().ravel()
    red = img[:, :, 2].copy().ravel()

    # STEP 1: 3-bit color index (each channel thresholded at 128) and its pixel count.
    tmp_k = np.zeros(8, np.int64)
    for i in range(npix):
        index = 4 * (1 if red[i] >= 128 else 0) + 2 * (1 if green[i] >= 128 else 0) + (1 if blue[i] >= 128 else 0)
        tmp_k[index] += 1
    # Original quirk: ``ave[i][j] = cnt[i][j]`` replaces the channel means by the
    # pixel counts, so every initial center is (count, count, count).

    # STEP 2: keep bins holding more than 0 and less than 10 % of the pixels.
    remove_k = np.float64(h * w) * max_bin_ratio
    k_number = 0
    for i in range(8):
        if tmp_k[i] != 0 and tmp_k[i] < remove_k:
            k_number += 1
        else:
            tmp_k[i] = 0
    k_cluster = np.zeros((k_number, 3), np.float64)
    t = 0
    for i in range(8):
        if tmp_k[i] != 0:
            k_cluster[t, :] = np.float64(tmp_k[i])
            t += 1
    if k_number == 0:
        return np.zeros((h, w, 3), np.uint8), -1

    # STEP 3: initial index mask.
    mask = np.zeros(npix, np.uint8)
    _assign(k_cluster, red, green, blue, mask)

    # STEP 4: iterate. Original quirk: a center counts as "changed" only if all three
    # components differ; the first iteration copies the all-zero new centers.
    new_k = np.zeros((k_number, 3), np.float64)
    proc_cnt = 0
    while True:
        ct = 0
        for i in range(k_number):
            if k_cluster[i, 0] != new_k[i, 0] and k_cluster[i, 1] != new_k[i, 1] and k_cluster[i, 2] != new_k[i, 2]:
                ct += 1
                break
        if ct == 0:
            break
        proc_cnt += 1
        k_cluster[:, :] = new_k
        _assign(k_cluster, red, green, blue, mask)
        for m in range(k_number):
            cnt = 0
            s0 = 0.0
            s1 = 0.0
            s2 = 0.0
            for i in range(npix):
                if mask[i] == m:
                    s0 += np.float64(red[i])
                    s1 += np.float64(green[i])
                    s2 += np.float64(blue[i])
                    cnt += 1
            new_k[m, 0] = s0
            new_k[m, 1] = s1
            new_k[m, 2] = s2
            if cnt != 0:
                new_k[m, 0] /= cnt
                new_k[m, 1] /= cnt
                new_k[m, 2] /= cnt

    # STEP 5: (unsigned char)(center + 0.5); SAT_UCHAR never saturates (centers <= 255).
    out = np.empty((h, w, 3), np.uint8)
    for y in range(h):
        for x in range(w):
            m = mask[y * w + x]
            out[y, x, 2] = np.uint8(np.int64(k_cluster[m, 0] + 0.5))
            out[y, x, 1] = np.uint8(np.int64(k_cluster[m, 1] + 0.5))
            out[y, x, 0] = np.uint8(np.int64(k_cluster[m, 2] + 0.5))
    return out, proc_cnt


def color_segmentation_using_kmeans(image: np.ndarray, max_bin_ratio: float = 0.1) -> tuple[np.ndarray, int]:
    """Segment a color image with K-means on (R, G, B), K chosen from 3-bit color bins.

    K is the number of 3-bit color bins (channel >= 128) holding more than 0 and less
    than ``max_bin_ratio`` of the pixels. Initialization and the convergence test follow the
    original's (buggy) logic, see the module docstring. In the original driver the
    input is the half-size color frame.

    Args:
        image: uint8 BGR image (H, W, 3).
        max_bin_ratio: Color bins with at least this share of the pixels get no cluster
            (constant in the function, from code).

    Returns:
        ``(result, segmented_number)``: uint8 (H, W, 3) BGR image where every pixel has
        its cluster center color, and the iteration count the original prints as
        "Segmented Number".

    Raises:
        ValueError: if no bin qualifies (K = 0); the original crashes in that case.
    """
    out, proc_cnt = _k_kmeans(as_bgr(image), float(max_bin_ratio))
    if proc_cnt < 0:
        raise ValueError("no initial cluster (K = 0); the original dereferences an empty cluster table")
    return out, int(proc_cnt)
