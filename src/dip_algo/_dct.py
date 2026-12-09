"""FFTW-compatible 2D DCT-II and DCT-III (REDFT10, REDFT01; unnormalized) built on ``numpy.fft``.

Rounding differs from FFTW's in the last bits.
"""
from __future__ import annotations

import numpy as np


def _dct2(x: np.ndarray) -> np.ndarray:
    """FFTW REDFT10 along the last axis."""
    n = x.shape[-1]
    v = np.concatenate([x[:, ::2], x[:, 1::2][:, ::-1]], axis=1)
    k = np.arange(n // 2 + 1)
    spectrum = np.fft.rfft(v, axis=1) * np.exp(-0.5j * np.pi * k / n)
    out = np.empty_like(x)
    out[:, : n // 2 + 1] = 2.0 * spectrum.real
    tail = (n - 1) // 2  # k = 1..tail also give the mirrored coefficients n - k
    out[:, n - tail :] = -2.0 * spectrum.imag[:, 1 : tail + 1][:, ::-1]
    return out


def _dct3(x: np.ndarray) -> np.ndarray:
    """FFTW REDFT01 along the last axis."""
    n = x.shape[-1]
    k = np.arange(n // 2 + 1)
    mirrored = np.zeros((x.shape[0], n // 2 + 1))
    mirrored[:, 1:] = x[:, n - k[1:]]
    spectrum = (x[:, : n // 2 + 1] - 1j * mirrored) * np.exp(0.5j * np.pi * k / n)
    v = np.fft.irfft(spectrum, n, axis=1, norm="forward")
    out = np.empty_like(x)
    half = (n + 1) // 2
    out[:, ::2] = v[:, :half]
    out[:, 1::2] = v[:, half:][:, ::-1]
    return out


def dct2_2d(x: np.ndarray) -> np.ndarray:
    """DCT-II of a float64 (H, W) array along both axes (``FFTW_REDFT10``)."""
    return _dct2(_dct2(x).T).T


def dct3_2d(x: np.ndarray) -> np.ndarray:
    """DCT-III of a float64 (H, W) array along both axes (``FFTW_REDFT01``)."""
    return _dct3(_dct3(x).T).T
