"""Toy module for the tests of the fixed-golden machinery (not an algorithm)."""
import numpy as np

from dip_algo._c import Compat, check_compat


def add_one(image: np.ndarray, *, compat: Compat = "original") -> np.ndarray:
    """``image + 1``: wraps 255 to 0 ("original") or saturates at 255 ("fixed")."""
    check_compat(compat)
    out = image.astype(np.int16) + 1
    return np.minimum(out, 255).astype(np.uint8) if compat == "fixed" else out.astype(np.uint8)


def no_default(image: np.ndarray, compat: Compat = "fixed") -> np.ndarray:
    """Breaks the convention (positional, default "fixed")."""
    return image
