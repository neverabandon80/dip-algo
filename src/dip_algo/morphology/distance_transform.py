"""Distance transforms of gray/binary images (port of ``DistanceTransform``).

License note: derived from the distance transform code ``dt`` (Pedro Felzenszwalb),
GPL-2.0-or-later.

Entry point (driver case 1):

* :func:`run_distance_transform_using_sampled_function` - Felzenszwalb/Huttenlocher
  "Distance Transforms of Sampled Functions" applied to the intensity values (case 1;
  the driver feeds it a binary image, see ``ImageBinarization::RunFixedThresholding``),
  followed by ``sqrt`` and a min/max normalization to 0..255. Numba, C ``float``
  arithmetic kept in float32.

Original quirks reproduced on purpose (marked "Original quirk" in the comments):

* Sampled function: the "column" pass indexes the row-major buffer as ``x*height + y``,
  so it actually transforms ``width`` consecutive runs of ``height`` pixels of the flat
  buffer (the image reinterpreted as a (width, height) array), not image columns.
  The result is therefore not the distance transform of the image, at 720x480 as well.
  Compared with a brute-force evaluation of the definition (normalized in the same way):
  17.2% of the pixels differ for a 720x480 binary image (dark shapes, largest difference
  240), 96.4% for a 720x480 image with 1% isolated zeros and 85-89% for random binary images
  of 7x5, 16x9 and 33x17. The same 1D transform applied to real columns gives no difference.
* Sampled function: the min/max search is ``if (v >= max) max = v; else if (v < min)
  min = v;`` starting from ``min = 100000, max = -100000``. A pixel that is a new
  maximum is never considered for the minimum, so the minimum can be missed (it stays
  100000 for a non-decreasing scan, e.g. a constant image). The normalization then uses
  these values; out-of-range results go through ``SAT_UCHAR``.

Difference from the original: its sampled-function work buffers are allocated for
``VIDEO_WIDTH x VIDEO_HEIGHT`` (720x480 pixels, 1D buffer of max(720, 480) entries), so larger
inputs overflow them. This port allocates them for the input size and has no size limit.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .._c import as_gray

F32 = np.float32

# DistanceTranformConfig.h: INF = 1E20 (double), stored into float arrays.
_INF = F32(1e20)


# ------------------------------------------------------------- sampled function
@njit(cache=True)
def _run_1d_dt(f, n, d, v, z):
    """``Run1DimensionDT`` on ``f[:n]`` (float32) into ``d[:n]``; ``v``/``z`` are work arrays.

    ``SQRT(x)`` in the original is ``x*x`` (integer); ``float + int`` stays float.
    """
    k = 0
    v[0] = 0
    z[0] = -_INF
    z[1] = _INF
    for q in range(1, n):
        vk = v[k]
        s = F32(F32(F32(f[q] + F32(q * q)) - F32(f[vk] + F32(vk * vk))) / F32(2 * q - 2 * vk))
        while s <= z[k]:
            k -= 1
            vk = v[k]
            s = F32(F32(F32(f[q] + F32(q * q)) - F32(f[vk] + F32(vk * vk))) / F32(2 * q - 2 * vk))
        k += 1
        v[k] = q
        z[k] = s
        z[k + 1] = _INF
    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        vk = v[k]
        d[q] = F32(F32((q - vk) * (q - vk)) + f[vk])


@njit(cache=True, error_model="numpy")
def _sampled_function_dt(src, out):
    height, width = src.shape
    total = height * width
    buf = np.empty(total, np.float32)
    flat = src.ravel()
    for k in range(total):
        buf[k] = F32(flat[k])
    m = max(width, height)
    line = np.empty(m, np.float32)
    d = np.empty(m, np.float32)
    v = np.empty(m, np.int64)
    z = np.empty(m + 1, np.float32)

    # Original quirk: "transform along columns" reads buf[x*height + y], i.e. runs of
    # `height` consecutive values of the row-major buffer.
    for x in range(width):
        base = x * height
        for y in range(height):
            line[y] = buf[base + y]
        _run_1d_dt(line, height, d, v, z)
        for y in range(height):
            buf[base + y] = d[y]

    # transform along rows
    for y in range(height):
        base = y * width
        for x in range(width):
            line[x] = buf[base + x]
        _run_1d_dt(line, width, d, v, z)
        for x in range(width):
            buf[base + x] = d[x]

    for k in range(total):
        buf[k] = np.sqrt(buf[k])  # float32 sqrt (correctly rounded, as in C)

    # Original quirk: a new maximum is never tested as a minimum.
    min_var = F32(100000.0)
    max_var = F32(-100000.0)
    for k in range(total):
        var = buf[k]
        if var >= max_var:
            max_var = var
        elif var < min_var:
            min_var = var

    # The original's `if (minVar == maxVar) memset(dst, 0)` branch cannot be reached
    # (min_var is only lowered below max_var, or stays 100000) and is not reproduced.
    norm_val = F32(F32(255.0) / F32(max_var - min_var))
    out_flat = out.ravel()
    for k in range(total):
        ret = F32(F32(buf[k] - min_var) * norm_val)
        # (unsigned char)SAT_UCHAR(ret): (unsigned)ret = trunc to int64, low 32 bits.
        t = np.int64(ret)
        if (t & 0xFFFFFFFF) <= 255:
            out_flat[k] = np.uint8(t & 0xFF)
        elif ret > 0:
            out_flat[k] = 255
        else:
            out_flat[k] = 0


def run_distance_transform_using_sampled_function(src: np.ndarray) -> np.ndarray:
    """``RunDistanceTransformUsingSampledFunction``: squared-distance transform of a sampled function.

    The intensity values are the sampled function ``f``; the result is
    ``sqrt(min_q (f(q) + |p - q|^2))`` computed with two separable 1D passes (with the
    original's column-indexing quirk, see the module docstring) and normalized to 0..255
    with the original's min/max search.

    Args:
        src: uint8 (H, W) image (the driver passes a 0/255 binary image).

    Returns:
        uint8 (H, W) normalized distance image.

    Raises:
        ValueError: if ``src`` is not a non-empty uint8 2D array.
    """
    src = as_gray(src, "src")
    h, w = src.shape
    if h < 1 or w < 1:
        raise ValueError("src must not be empty")
    out = np.zeros((h, w), np.uint8)
    _sampled_function_dt(src, out)
    return out



