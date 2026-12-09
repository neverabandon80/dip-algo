"""Helpers reproducing C/C++ semantics of the original code with NumPy.

The original sources use a few macros whose exact behavior matters for bit-exact
results (see docs/algorithms/*.md for where each one is used):

* ``SAT_UCHAR(x)`` is ``((unsigned)x <= 255 ? x : x > 0 ? 255 : 0)`` with the argument
  NOT parenthesized, so for an expression argument the ``(unsigned)`` cast binds only to
  its first operand. Callers therefore pass the condition term separately.
* Converting a negative float/double to ``unsigned`` is undefined behavior in C; the
  reference build (GCC, x86-64) truncates to a 64-bit integer and keeps the low 32 bits.
* Converting a float to ``unsigned char`` truncates toward zero.
"""
from __future__ import annotations

from typing import Literal

import numpy as np
from numba import njit


# ``compat`` argument of the functions whose original behavior has a fixed variant:
# "original" (default) reproduces the original program, "fixed" corrects it.
Compat = Literal["original", "fixed"]


def check_compat(compat: str) -> None:
    if compat not in ("original", "fixed"):
        raise ValueError(f'compat must be "original" or "fixed", got {compat!r}')


def as_bgr(image: np.ndarray, name: str = "image") -> np.ndarray:
    """Validate an (H, W, 3) uint8 BGR image and return a C-contiguous view/copy."""
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"{name} must be a uint8 array of shape (H, W, 3), got {image.dtype} {image.shape}")
    return np.ascontiguousarray(image)


def as_gray(image: np.ndarray, name: str = "image") -> np.ndarray:
    """Validate an (H, W) uint8 gray image and return a C-contiguous view/copy."""
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 2:
        raise ValueError(f"{name} must be a uint8 array of shape (H, W), got {image.dtype} {image.shape}")
    return np.ascontiguousarray(image)


def nonempty_gray(image: np.ndarray, name: str = "image") -> np.ndarray:
    """:func:`as_gray` that also rejects an empty image."""
    src = as_gray(image, name)
    if src.size == 0:
        raise ValueError(f"{name} must not be empty")
    return src


def float_to_uint32(x: np.ndarray) -> np.ndarray:
    """C ``(unsigned)x`` for float/double ``x`` as compiled by GCC on x86-64."""
    return (np.trunc(x).astype(np.int64) & 0xFFFFFFFF).astype(np.uint32)


def float_to_uchar(x: np.ndarray) -> np.ndarray:
    """C ``(unsigned char)x`` for float/double ``x`` (truncation toward zero)."""
    return (np.trunc(x).astype(np.int64) & 0xFF).astype(np.uint8)


def sat_uchar_int(x: np.ndarray) -> np.ndarray:
    """``SAT_UCHAR`` applied to an integer value: clamp to [0, 255]."""
    return np.clip(x, 0, 255).astype(np.uint8)


def sat_uchar_float(cond_term: np.ndarray, value: np.ndarray) -> np.ndarray:
    """``SAT_UCHAR`` applied to a floating expression, stored into ``unsigned char``.

    ``cond_term`` is the left-hand side of the macro's ``<= 255`` test exactly as the
    unparenthesized expansion evaluates it; ``value`` is the full argument expression.
    """
    out = np.where(cond_term <= 255, value, np.where(value > 0, 255, 0))
    return float_to_uchar(out)


def limit(x: np.ndarray) -> np.ndarray:
    """``Limit(value)`` template: clamp to [0, 255] keeping the dtype."""
    return np.where(x > 255, x.dtype.type(255), np.where(x < 0, x.dtype.type(0), x))


# Scalar versions for Numba kernels.
@njit(cache=True)
def f2i32(x):
    """C ``(int)x`` of a float/double on x86-64 (``cvttss2si``/``cvttsd2si``): truncation;
    NaN and out-of-range values give ``INT_MIN``."""
    if x > -2147483649.0 and x < 2147483648.0:
        return np.int64(int(x))
    return np.int64(-2147483648)


@njit(cache=True)
def f2u8(x):
    """C ``(unsigned char)x`` of a float/double (32-bit conversion, low byte)."""
    return np.uint8(f2i32(x) & 0xFF)


@njit(cache=True)
def sat_uchar_i(v):
    """``SAT_UCHAR(v)`` of an ``int``: clamp to [0, 255]."""
    if v < 0:
        return np.uint8(0)
    if v > 255:
        return np.uint8(255)
    return np.uint8(v)
