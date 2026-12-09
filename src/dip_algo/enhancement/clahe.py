"""Contrast limited adaptive histogram equalization (port of ``ImageEnhancement::RunCLAHE``).

License note: derived from "Contrast Limited Adaptive Histogram Equalization" by Karel Zuiderveld,
Graphics Gems IV, Academic Press, 1994 (``clahe.c``), under the Graphics Gems EULA: use is
permitted in any program, but the text of the code may not be claimed as one's own and resold.

Self-contained module: no other dip_algo module imports it.

Entry point: :func:`run_clahe` (driver case ``IMAGE_ENHANCEMENT:1``).

Conversion: Numba loops with the original's integer arithmetic and C ``float`` scaling (no
fastmath). This is the original's implementation, not ``cv2.createCLAHE``.

Original behavior reproduced on purpose: when the tile size is odd, the two half tiles at the
image border drop a pixel. The image pointer is then one pixel short per row of tiles, so the
following rows of tiles are processed from a shifted position and the last pixels keep their
input value.

Differences from the original:

* The original is a 32-bit program. In a 64-bit process it crashes, because a negative index is
  computed in ``unsigned int``; the port follows the 32-bit behavior.
* When the tile height is 1 and the tile width is odd (by default: image height 2, half the
  width odd), the original starts one pixel too early and also overwrites the byte before the
  image; the port skips that position.
* The original overwrites its input; the port returns a new image.
* The conditions the original asserts raise ``ValueError``, as do pixels outside
  ``MIN_VAL``..``MAX_VAL`` (the original reads uninitialized table entries).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from .._c import as_gray

F32 = np.float32


@dataclass
class ClaheConfig:
    """Parameters of ``ImageEnhancementConfig.h``. Only the defaults are verified.

    Attributes:
        X_DIVS: Number of tiles per row (from code: 2 to 16, must divide the width).
        Y_DIVS: Number of tiles per column (from code: 2 to 16, must divide the height).
        BIN_NUM: Number of histogram bins (header comment: 128 is faster; from code: 2 to 256).
        CLIMP_LIMIT: Normalized clip limit (from code: must not be 1; 0 or less uses a fixed
            limit of 16384).
        MIN_VAL: Lowest gray level (from code: below ``MAX_VAL``).
        MAX_VAL: Highest gray level (from code: at most 255).
    """

    X_DIVS: int = 2
    Y_DIVS: int = 2
    BIN_NUM: int = 256
    CLIMP_LIMIT: float = 1.8
    MIN_VAL: int = 0
    MAX_VAL: int = 255


@njit(cache=True)
def _clip_histogram(hist, n, limit):
    """``ClipHistogram``: clip the bins and redistribute the excess (unsigned arithmetic: a
    negative excess is a huge positive one)."""
    excess = 0
    for i in range(n):
        if hist[i] > limit:
            excess += hist[i] - limit
    incr = excess // n
    upper = limit - incr  # negative wraps to a huge value in C: no bin exceeds it
    for i in range(n):
        if hist[i] > limit:
            hist[i] = limit
        elif upper >= 0 and hist[i] > upper:
            excess -= hist[i] - upper
            hist[i] = limit
        else:
            excess -= incr
            hist[i] += incr
    while True:
        start = 0
        changed = False
        while excess != 0 and start < n:
            step = n // excess if excess > 0 else 0
            if step < 1:
                step = 1
            k = start
            while k < n and excess != 0:
                if hist[k] < limit:
                    hist[k] += 1
                    excess -= 1
                    changed = True
                k += step
            start += 1
        if excess == 0 or not changed:
            break


@njit(cache=True)
def _k_clahe(img, w, h, nx, ny, bins, clip, lo, hi):
    """``RunCLAHE`` on the flat image ``img`` (in place)."""
    xs, ys = w // nx, h // ny
    pixels = xs * ys
    if clip > 0.0:
        limit = int(F32(F32(clip * F32(pixels)) / F32(bins)))
        limit = max(limit, 1)
    else:
        limit = 1 << 14
    lut = np.zeros(256, np.int64)
    bin_size = 1 + (hi - lo) // bins
    for i in range(lo, hi + 1):
        lut[i] = (i - lo) // bin_size
    maps = np.zeros((ny, nx, bins), np.int64)
    scale = F32(F32(hi - lo) / F32(pixels))
    for ty in range(ny):
        for tx in range(nx):
            hist = maps[ty, tx]
            for y in range(ys):
                p = (ty * ys + y) * w + tx * xs
                for x in range(xs):
                    hist[lut[img[p + x]]] += 1
            _clip_histogram(hist, bins, limit)
            acc = 0
            for i in range(bins):  # MapHistogram
                acc += hist[i]
                hist[i] = min(int(F32(F32(lo) + F32(F32(acc) * scale))), hi)
    p = 0
    for ty in range(ny + 1):
        sy = ys if 0 < ty < ny else ys >> 1
        yu, yb = max(ty - 1, 0), min(ty, ny - 1)
        for tx in range(nx + 1):
            sx = xs if 0 < tx < nx else xs >> 1
            xl, xr = max(tx - 1, 0), min(tx, nx - 1)
            lu, ru, lb, rb = maps[yu, xl], maps[yu, xr], maps[yb, xl], maps[yb, xr]
            num = sx * sy
            for y in range(sy):  # Interpolate
                q = p + y * w
                for x in range(max(0, -q), sx):  # q = -1 is possible (tile height 1): skip it
                    g = lut[img[q + x]]
                    v = (sy - y) * ((sx - x) * lu[g] + x * ru[g]) + y * ((sx - x) * lb[g] + x * rb[g])
                    img[q + x] = v // num
            p += sx
        p += (sy - 1) * w


def run_clahe(image: np.ndarray, config: ClaheConfig | None = None) -> np.ndarray:
    """Contrast limited adaptive histogram equalization (``RunCLAHE``, case 1).

    Args:
        image: uint8 gray image (H, W); W and H must be multiples of ``X_DIVS`` and ``Y_DIVS``.
        config: CLAHE parameters.

    Returns:
        uint8 (H, W).
    """
    cfg = config or ClaheConfig()
    src = as_gray(image)
    h, w = src.shape
    if src.size == 0:
        raise ValueError("image must not be empty")
    if not (2 <= cfg.X_DIVS <= 16 and 2 <= cfg.Y_DIVS <= 16):
        raise ValueError("X_DIVS and Y_DIVS must be 2..16")
    if not 2 <= cfg.BIN_NUM <= 256:
        raise ValueError("BIN_NUM must be 2..256")
    if w % cfg.X_DIVS or h % cfg.Y_DIVS:
        raise ValueError(f"the image size {w}x{h} must be a multiple of {cfg.X_DIVS}x{cfg.Y_DIVS}")
    if cfg.CLIMP_LIMIT == 1.0:
        raise ValueError("CLIMP_LIMIT must not be 1")
    if not 0 <= cfg.MIN_VAL < cfg.MAX_VAL <= 255:
        raise ValueError("MIN_VAL must be below MAX_VAL, both within 0..255")
    if src.min() < cfg.MIN_VAL or src.max() > cfg.MAX_VAL:
        raise ValueError("the image has values outside MIN_VAL..MAX_VAL")
    out = src.flatten()
    _k_clahe(out, w, h, int(cfg.X_DIVS), int(cfg.Y_DIVS), int(cfg.BIN_NUM), F32(cfg.CLIMP_LIMIT),
             int(cfg.MIN_VAL), int(cfg.MAX_VAL))
    return out.reshape(h, w)
