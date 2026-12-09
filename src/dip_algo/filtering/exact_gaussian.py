"""Exact Gaussian scale-space convolutions (port of ``ImageRepresentation``, case 24).

License note: derived from IPOL "Computing an Exact Gaussian Scale-Space" (Ives Rey-Otero),
GPL-3.0-or-later.

Entry points (driver case ``IMAGE_REPRESENTATION:24`` calls all four on the half-size image):
:func:`run_sampled_gaussian_kernel_convolution`, :func:`run_lindeberg_smoothing`,
:func:`run_discrete_fourier_transform_convolution`, :func:`run_discrete_cosine_transform_convolution`.

API difference from the original: the original's driver first reduces the gray image to
``(W // 2, H // 2)``. That step is not part of this package; pass the already reduced image.

Conversion: Numba loops in ``double`` in the original's operation order (no fastmath); the
Laplacian needs only a 1-pixel mirrored border, so the original's 50-pixel one is not built. The
FFTW transforms are computed with ``numpy.fft``; their rounding differs from FFTW's in the last
bits, which the uint8 results round away unless a value ties at x.5.

Original behavior reproduced on purpose: every result is stored as ``round(value) + 128`` clamped
to 0..255, so gray levels of 127 and above are all 255.

Difference from the original: for an image side shorter than half the kernel radius the original
reads outside its buffer; the port mirrors as often as needed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit

from .._c import as_gray
from .._dct import dct2_2d, dct3_2d

_PI = 3.14159265359  # PI_FOR_DFT_DCT


@dataclass
class ExactGaussianConfig:
    """Parameters of case 24 (``ImageRepresentationConfig.h`` and the functions). Only the defaults are verified against the original.

    Attributes:
        DFT_GAUSSIAN_SIGMA: Sigma of the DFT convolution (from code).
        DCT_GAUSSIAN_SIGMA: Sigma of the DCT convolution (from code).
        SIGMA: Sigma of one iteration of the sampled-kernel and Lindeberg smoothing (constant in
            the function, from code).
        ITERATIONS: Number of iterations; the direct result uses ``sqrt(ITERATIONS) * SIGMA``
            (constant in the function, from code).
        KERNEL_SIZE_FACTOR: Kernel radius in multiples of sigma (constant in the function, from
            code).
        LINDEBERG_GAMMA: Weight of the 4-neighbor Laplacian, 0 to 1 (constant in the function,
            from code).
    """

    DFT_GAUSSIAN_SIGMA: float = 4.0
    DCT_GAUSSIAN_SIGMA: float = 4.0
    SIGMA: float = 4.0
    ITERATIONS: int = 2
    KERNEL_SIZE_FACTOR: int = 3
    LINDEBERG_GAMMA: float = 0.5


def _gray(image) -> np.ndarray:
    src = as_gray(image)
    if src.size == 0:
        raise ValueError("image must not be empty")
    return src.astype(np.float64)


def _to_uchar(x: np.ndarray) -> np.ndarray:
    """``ConvertDoubleToAdd128UcharImage``."""
    return np.clip((x + 0.5).astype(np.int64) + 128, 0, 255).astype(np.uint8)


@njit(cache=True)
def _k_conv_rows(src, kernel):
    """Convolution along the first axis, mirrored, summed in the original's order."""
    h, w = src.shape
    r = len(kernel) // 2
    out = np.zeros((h, w))
    for i in range(h):
        for k in range(-r, r + 1):
            p = (i - k) % (2 * h)
            if p > h - 1:
                p = 2 * h - 1 - p
            g = kernel[r + k]
            for j in range(w):
                out[i, j] += g * src[p, j]
    return out


def _sampled_kernel(src, sigma, k):
    r = int(k * sigma)
    g = [math.exp(-0.5 * float(i) * float(i) / sigma / sigma) for i in range(-r, r + 1)]
    total = 0.0
    for v in g:
        total += v
    kernel = np.array([v / total for v in g])
    tmp = _k_conv_rows(src, kernel)
    return np.ascontiguousarray(_k_conv_rows(np.ascontiguousarray(tmp.T), kernel).T)


@njit(cache=True)
def _k_lindeberg(img, steps, dt, g):
    h, w = img.shape
    ext = np.empty((h + 2, w + 2))
    ext[1:h + 1, 1:w + 1] = img
    for _ in range(steps):
        for y in range(1, h + 1):
            ext[y, 0] = ext[y, 1]
            ext[y, w + 1] = ext[y, w]
        prev = ext[1].copy()  # row y - 1 before the update (mirrored border)
        cur = np.empty(w + 2)
        ext[h + 1] = ext[h]
        for y in range(1, h + 1):
            row, below = ext[y], ext[y + 1]
            cur[:] = row
            for x in range(1, w + 1):
                c4 = 4 * cur[x]
                plus = below[x] + prev[x] + cur[x + 1] + cur[x - 1] - c4
                cross = 0.5 * (below[x + 1] + prev[x + 1] + below[x - 1] + prev[x - 1] - c4)
                row[x] = cur[x] + dt * (g * plus + (1 - g) * cross)
            prev, cur = cur, prev
    return ext[1:h + 1, 1:w + 1].copy()


def _lindeberg(src, sigma, g):
    steps = 4 * int((8 * (1 - g / 2) * sigma * sigma) + 1)
    return _k_lindeberg(src, steps, sigma * sigma / 2 / steps, g)


def _direct_and_iterated(image, cfg, smooth):
    src = _gray(image)
    direct = smooth(src, math.sqrt(float(cfg.ITERATIONS)) * cfg.SIGMA)
    iterated = src
    for _ in range(cfg.ITERATIONS):
        iterated = smooth(iterated, float(cfg.SIGMA))
    return _to_uchar(direct), _to_uchar(iterated)


def run_sampled_gaussian_kernel_convolution(image: np.ndarray, config: ExactGaussianConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Convolution with a sampled Gaussian kernel (``RunSampledGaussianKernelConvolution``).

    Args:
        image: uint8 gray image (H, W).
        config: Uses ``SIGMA``, ``ITERATIONS`` and ``KERNEL_SIZE_FACTOR``.

    Returns:
        uint8 (H, W) images (direct, iterated): one smoothing with ``sqrt(ITERATIONS) * SIGMA``
        and ``ITERATIONS`` smoothings with ``SIGMA``. The original's "temporary" window equals
        ``iterated``.
    """
    cfg = config or ExactGaussianConfig()
    return _direct_and_iterated(image, cfg, lambda x, s: _sampled_kernel(x, s, cfg.KERNEL_SIZE_FACTOR))


def run_lindeberg_smoothing(image: np.ndarray, config: ExactGaussianConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Lindeberg's discrete scale-space smoothing (``RunLindebergSmoothing``).

    Args:
        image: uint8 gray image (H, W).
        config: Uses ``SIGMA``, ``ITERATIONS`` and ``LINDEBERG_GAMMA``.

    Returns:
        uint8 (H, W) images (direct, iterated), as in :func:`run_sampled_gaussian_kernel_convolution`.
    """
    cfg = config or ExactGaussianConfig()
    if not 0 <= cfg.LINDEBERG_GAMMA <= 1:
        raise ValueError("LINDEBERG_GAMMA must be in [0, 1]")
    return _direct_and_iterated(image, cfg, lambda x, s: _lindeberg(x, s, cfg.LINDEBERG_GAMMA))


def run_discrete_fourier_transform_convolution(image: np.ndarray, config: ExactGaussianConfig | None = None) -> np.ndarray:
    """Periodic Gaussian convolution in the DFT domain (``RunDiscreteFourierTransformConvolution``).

    Args:
        image: uint8 gray image (H, W).
        config: Uses ``DFT_GAUSSIAN_SIGMA``.

    Returns:
        uint8 (H, W) image.
    """
    sigma = (config or ExactGaussianConfig()).DFT_GAUSSIAN_SIGMA
    src = _gray(image)
    h, w = src.shape
    s = 2 * sigma * sigma * _PI * _PI
    m = np.arange(h)
    m = np.where(m > h - h // 2 - 1, m - h, m) / h
    n = np.arange(w // 2 + 1) / w
    weight = np.exp(-s * ((m * m)[:, None] + n * n))
    return _to_uchar(np.fft.irfft2(np.fft.rfft2(src) / (w * h) * weight, (h, w), norm="forward"))


def run_discrete_cosine_transform_convolution(image: np.ndarray, config: ExactGaussianConfig | None = None) -> np.ndarray:
    """Gaussian convolution in the DCT domain, mirrored border (``RunDiscreteCosineTransformConvolution``).

    Args:
        image: uint8 gray image (H, W).
        config: Uses ``DCT_GAUSSIAN_SIGMA``.

    Returns:
        uint8 (H, W) image.
    """
    sigma = (config or ExactGaussianConfig()).DCT_GAUSSIAN_SIGMA
    src = _gray(image)
    h, w = src.shape
    s = sigma * sigma * _PI * _PI / 2.0
    m, n = np.arange(h) / h, np.arange(w) / w
    weight = np.exp(-s * ((m * m)[:, None] + n * n))
    return _to_uchar(dct3_2d(dct2_2d(src) / (2 * w * 2 * h) * weight))
