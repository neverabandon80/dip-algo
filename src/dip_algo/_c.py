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

import numpy as np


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
