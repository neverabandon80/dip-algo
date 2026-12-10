"""Single-image dehazing with the dark channel prior (port of ``Dehazing``).

License notes: the atmospheric light uses ``_k_channel_max`` of
:mod:`dip_algo.color.color_constancy`, which is derived from m19404 ColorConstancy (pi19404),
GPL-3.0-or-later.

Reference: K. He, J. Sun, X. Tang, "Single Image Haze Removal Using Dark Channel Prior",
CVPR 2009. The original is OpenCV C API code (``cvSplit``, ``cvMinMaxLoc`` over patch
ROIs, ``cvGet2D``/``cvSet2D``); every step is reproduced with Numba loops that keep the
original's operation order and ``double`` precision:

1. :func:`get_dark_channel` - per pixel minimum over a ``PATCH_SIZE`` square patch of the
   three channels, image padded with 255.
2. :func:`eal` - atmospheric light = per channel maximum of the whole image.
3. :func:`et` - transmission ``(unsigned char)((1 - 0.95 * dark / max(A)) * 255)``.
4. :func:`ej` - scene radiance ``(I - A) / max(t / 255, 0.1) + A``, stored with ``cvSet2D``
   semantics (round half to even, saturate to [0, 255]).

Quirks of the original that are reproduced on purpose:

* The patch position is updated at the END of the loop body, so pixel (i, j) uses the
  patch of the previously visited pixel: centered at (i, j-1) for j >= 1, at (i-1, W-1)
  for j == 0 and i >= 1, and at (0, 0) for the first pixel. The dark channel is therefore
  shifted one pixel to the right (and wraps at the row start).

Difference from the original: it allocates its work images with the fixed size 720x480
(``VIDEO_WIDTH`` x ``VIDEO_HEIGHT``) and ``cvSplit`` asserts on any other size; it also
indexes ``imageData`` with ``width`` instead of ``widthStep``, which is only correct when the
width is a multiple of 4. The port sizes its images from the input and indexes them by row
and column, so it accepts any size; for 720x480 input the result is the original's.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from numba import njit

from .._c import as_bgr, as_gray
from ..color.color_constancy import _k_channel_max


@dataclass
class DehazingConfig:
    """Parameters of ``DehazingConfig.h`` and tunable local constants of ``ET`` and ``EJ``.

    Attributes:
        PATCH_SIZE: Side length of the square patch of the dark channel (from code).
        W: Share of the haze that is removed, the factor ``w`` of the transmission estimate
            (constant in the function, from code).
        T_MIN: Lower bound of the transmission, above 0 (constant in the function, from code).

    ``SHOW_PROCESSING_IMAGE`` only toggles display windows and is not a parameter.
    """

    PATCH_SIZE: int = 3
    W: float = 0.95
    T_MIN: float = 0.1


# --------------------------------------------------------------------------- kernels
@njit(cache=True)
def _k_dark(img, block):
    h, w = img.shape[0], img.shape[1]
    add = (block - 1) // 2
    hp, wp = h + 2 * add, w + 2 * add
    # Padded per-pixel channel minimum (cvSet(..., 255) + cvSplit into the centered ROI).
    pm = np.full((hp, wp), 255, np.uint8)
    for i in range(h):
        for j in range(w):
            v = img[i, j, 0]
            if img[i, j, 1] < v:
                v = img[i, j, 1]
            if img[i, j, 2] < v:
                v = img[i, j, 2]
            pm[i + add, j + add] = v
    out = np.empty((h, w), np.uint8)
    px, py = 0, 0
    for i in range(h):
        for j in range(w):
            # cvSetImageROI clips the patch rectangle to the image.
            y1 = min(py + block, hp)
            x1 = min(px + block, wp)
            m = 255
            for y in range(py, y1):
                for x in range(px, x1):
                    if pm[y, x] < m:
                        m = pm[y, x]
            out[i, j] = m
            # Original: the patch for the NEXT pixel is set to the CURRENT pixel.
            px, py = j, i
    return out


@njit(cache=True, error_model="numpy")
def _k_et(dc, al_max, w_factor):
    h, w = dc.shape
    out = np.empty((h, w), np.uint8)
    for i in range(h):
        for j in range(w):
            n = (1.0 - w_factor * np.float64(dc[i, j]) / al_max) * 255.0
            # (unsigned char)double: truncation (NaN for an all-black image -> 0 on x86-64).
            out[i, j] = np.uint8(np.int64(n) & 0xFF)
    return out


@njit(cache=True)
def _k_ej(img, a0, a1, a2, trans, t_min):
    h, w = trans.shape
    out = np.empty((h, w, 3), np.uint8)
    for i in range(h):
        for j in range(w):
            t = np.float64(trans[i, j]) / 255.0
            if t < t_min:
                t = t_min
            for k in range(3):
                a = a0 if k == 0 else (a1 if k == 1 else a2)
                v = (np.float64(img[i, j, k]) - a) / t + a
                # cvSet2D on 8U: saturate_cast<uchar>(cvRound(v)), cvRound = half to even.
                r = np.rint(v)
                out[i, j, k] = 0 if r < 0 else (255 if r > 255 else np.uint8(r))
    return out


# --------------------------------------------------------------------------- public API
def get_dark_channel(image: np.ndarray, patch_size: int = DehazingConfig.PATCH_SIZE) -> np.ndarray:
    """Dark channel of a BGR image (``GetDarkChannel``).

    Each output pixel is the minimum of all three channels over a ``patch_size`` square
    patch of the image padded with 255. As in the original, the patch lags one pixel
    behind the output position (see the module docstring).

    Args:
        image: uint8 BGR image of shape (H, W, 3).
        patch_size: Patch side length (>= 1).

    Returns:
        uint8 dark channel of shape (H, W).
    """
    img = as_bgr(image)
    if patch_size < 1:
        raise ValueError("patch_size must be >= 1")
    return _k_dark(img, int(patch_size))


def eal(image: np.ndarray) -> tuple[float, float, float]:
    """Estimate the atmospheric light (``EAL``): the maximum of each channel.

    The original splits the image into planes it calls R, G, B, but ``cvSplit`` writes
    them in memory (BGR) order, so the result is in BGR order, matching the pixels it is
    later combined with.

    Args:
        image: uint8 BGR image of shape (H, W, 3).

    Returns:
        (A_b, A_g, A_r) as floats.
    """
    img = as_bgr(image)
    m = _k_channel_max(img)
    return float(m[0]), float(m[1]), float(m[2])


def et(dark_channel: np.ndarray, air_light: tuple[float, float, float], w: float = DehazingConfig.W) -> np.ndarray:
    """Estimate the transmission map (``ET``).

    ``t = (unsigned char)((1 - w * dark / max(A)) * 255)`` computed in double.

    Args:
        dark_channel: uint8 dark channel of shape (H, W).
        air_light: Atmospheric light as returned by :func:`eal`.
        w: Share of the haze that is removed.

    Returns:
        uint8 transmission (scaled by 255) of shape (H, W).
    """
    dc = as_gray(dark_channel, "dark_channel")
    a0, a1, a2 = (float(v) for v in air_light)
    al_max = a0 if a0 >= a1 else a1
    al_max = al_max if al_max >= a2 else a2
    return _k_et(dc, al_max, float(w))


def ej(image: np.ndarray, air_light: tuple[float, float, float], transmission: np.ndarray,
       t_min: float = DehazingConfig.T_MIN) -> np.ndarray:
    """Recover the scene radiance (``EJ``).

    ``J = (I - A) / max(t / 255, t_min) + A`` per channel in double, rounded half to even
    and saturated to [0, 255] (``cvSet2D`` semantics).

    Args:
        image: uint8 BGR hazy image of shape (H, W, 3).
        air_light: Atmospheric light (BGR order) as returned by :func:`eal`.
        transmission: uint8 transmission of shape (H, W) as returned by :func:`et`.
        t_min: Lower bound of the transmission, above 0.

    Returns:
        uint8 BGR dehazed image of shape (H, W, 3).
    """
    img = as_bgr(image)
    tr = as_gray(transmission, "transmission")
    if tr.shape != img.shape[:2]:
        raise ValueError(f"transmission must have the image size {img.shape[:2]}, got {tr.shape}")
    if not t_min > 0:
        raise ValueError("t_min must be above 0")
    a0, a1, a2 = (float(v) for v in air_light)
    return _k_ej(img, a0, a1, a2, tr, float(t_min))


def run_dehazing_using_dark_channel_prior(image: np.ndarray, config: DehazingConfig | None = None) -> np.ndarray:
    """Remove haze with the dark channel prior (``RunDehzingUsingDarkChannelPrior``).

    Runs :func:`get_dark_channel`, :func:`eal`, :func:`et` and :func:`ej` in sequence.
    The intermediate images the original only displays ("Dark Channel",
    "Transmission") are available by calling those functions directly.

    Args:
        image: uint8 BGR image of shape (H, W, 3).
        config: Parameters (default :class:`DehazingConfig`).

    Returns:
        uint8 BGR dehazed image of shape (H, W, 3).
    """
    cfg = config or DehazingConfig()
    img = as_bgr(image)
    dark = get_dark_channel(img, cfg.PATCH_SIZE)
    air = eal(img)
    trans = et(dark, air, cfg.W)
    return ej(img, air, trans, cfg.T_MIN)


def run_dehzing_using_dark_channel_prior(image: np.ndarray, config: DehazingConfig | None = None) -> np.ndarray:
    """Deprecated name of :func:`run_dehazing_using_dark_channel_prior`; it will be removed in a future version."""
    warnings.warn("run_dehzing_using_dark_channel_prior is deprecated and will be removed in a future version; "
                  "use run_dehazing_using_dark_channel_prior",
                  DeprecationWarning, stacklevel=2)
    return run_dehazing_using_dark_channel_prior(image, config)


# Lets the CLI and the docs list only the new name (dip-algo still runs the old one, with a warning).
run_dehzing_using_dark_channel_prior.deprecated_alias_of = "run_dehazing_using_dark_channel_prior"
