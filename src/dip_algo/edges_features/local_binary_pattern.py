"""Local binary pattern images (port of ``ImageRepresentation``, case 2).

License note: derived from lbp-library (Caroline Pacheco do Espirito Silva), MIT.

Self-contained module: no other dip_algo module imports it.

Entry points (driver case ``IMAGE_REPRESENTATION:2`` calls all four): :func:`extract_original_lbp`,
:func:`extract_extended_lbp`, :func:`extract_extended_center_symmetric_lbp`,
:func:`extract_second_order_center_symmetric_ldp`.

Conversion: Numba loops. The sampling positions of the two center-symmetric variants always round
to the 8 direct neighbors, so they are written out. The histograms the original fills and
discards are omitted. No OpenCV.

The original leaves the 1-pixel border of the last three results unwritten (its driver passes
zero-filled buffers); the port returns 0 there.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from .._c import as_gray

F32 = np.float32
_FLT_EPSILON = F32(1.1920929e-07)
_PI_FOR_LBP = float(F32(3.141592))
_NEIGHBORS = 8


def _run(kernel, image, *args):
    src = as_gray(image)
    dst = np.zeros_like(src)
    kernel(src, dst, *args)
    return dst


@njit(cache=True)
def _k_original(src, dst):
    h, w = src.shape
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            c = src[y, x]
            dst[y, x] = ((src[y - 1, x - 1] > c) << 7 | (src[y - 1, x] > c) << 6 | (src[y - 1, x + 1] > c) << 5
                         | (src[y, x + 1] > c) << 4 | (src[y + 1, x + 1] > c) << 3 | (src[y + 1, x] > c) << 2
                         | (src[y + 1, x - 1] > c) << 1 | (src[y, x - 1] > c) << 0)


def extract_original_lbp(image: np.ndarray) -> np.ndarray:
    """3x3 local binary pattern (``ExtractOriginalLBP``).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 (H, W) codes: one bit per neighbor brighter than the center.
    """
    return _run(_k_original, image)


@njit(cache=True)
def _k_extended(src, dst, n, fx, fy, cx, cy, w1, w2, w3, w4):
    h, w = src.shape
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            t = (w1 * F32(src[y + fy, x + fx]) + w2 * F32(src[y + fy, x + cx])
                 + w3 * F32(src[y + cy, x + fx]) + w4 * F32(src[y + cy, x + cx]))
            c = F32(src[y, x])
            if t > c and abs(t - c) > _FLT_EPSILON:
                dst[y, x] |= 1 << n


def extract_extended_lbp(image: np.ndarray) -> np.ndarray:
    """Circular LBP, 8 bilinear samples at radius 1 (``ExtractExtendedLBP``).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 (H, W) codes.
    """
    src = as_gray(image)
    dst = np.zeros_like(src)
    for n in range(_NEIGHBORS):
        angle = 2.0 * _PI_FOR_LBP * n / _NEIGHBORS
        x, y = F32(math.cos(angle)), F32(-math.sin(angle))
        fx, fy, cx, cy = math.floor(x), math.floor(y), math.ceil(x), math.ceil(y)
        tx, ty, one = x - F32(fx), y - F32(fy), F32(1)
        _k_extended(src, dst, n, fx, fy, cx, cy,
                    (one - tx) * (one - ty), tx * (one - ty), (one - tx) * ty, tx * ty)
    return dst


@njit(cache=True)
def _k_xcs(src, dst):
    h, w = src.shape
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            c = np.int64(src[y, x])
            v0, v1, v2, v3 = np.int64(src[y, x + 1]), np.int64(src[y - 1, x + 1]), np.int64(src[y - 1, x]), np.int64(src[y - 1, x - 1])
            v4, v5, v6, v7 = np.int64(src[y, x - 1]), np.int64(src[y + 1, x - 1]), np.int64(src[y + 1, x]), np.int64(src[y + 1, x + 1])
            code = np.int64((v0 - v4 + c) + (v0 - c) * (v4 - c) <= 0)
            code |= np.int64((v7 - v3 + c) + (v2 - c) * (v6 - c) <= 0) << 1
            code |= np.int64((v6 - v2 + c) + (v1 - c) * (v5 - c) <= 0) << 2
            code |= np.int64((v5 - v1 + c) + (v3 - c) * (v7 - c) <= 0) << 3
            dst[y, x] = code * 15


def extract_extended_center_symmetric_lbp(image: np.ndarray) -> np.ndarray:
    """Extended center-symmetric LBP (``ExtractExtendedCenterSymmetricLBP``).

    The original mixes different neighbor pairs in bits 1 to 3; reproduced.

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 (H, W): the 4-bit code times 15.
    """
    return _run(_k_xcs, image)


@njit(cache=True)
def _k_scs(src, dst):
    h, w = src.shape
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            c = np.int64(src[y, x])
            code = np.int64((np.int64(src[y, x + 1]) - c) * (np.int64(src[y, x - 1]) - c) <= 0)
            code |= np.int64((np.int64(src[y + 1, x + 1]) - c) * (np.int64(src[y - 1, x - 1]) - c) <= 0) << 1
            code |= np.int64((np.int64(src[y + 1, x]) - c) * (np.int64(src[y - 1, x]) - c) <= 0) << 2
            code |= np.int64((np.int64(src[y + 1, x - 1]) - c) * (np.int64(src[y - 1, x + 1]) - c) <= 0) << 3
            dst[y, x] = code * 15


def extract_second_order_center_symmetric_ldp(image: np.ndarray) -> np.ndarray:
    """Second-order center-symmetric local derivative pattern (``ExtractSecondOrderCenterSymmetricLDP``).

    Args:
        image: uint8 gray image (H, W).

    Returns:
        uint8 (H, W): the 4-bit code times 15.
    """
    return _run(_k_scs, image)
