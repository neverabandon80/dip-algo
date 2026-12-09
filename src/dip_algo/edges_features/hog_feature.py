"""Histogram of Oriented Gradients descriptor (port of ``HOGFeature``).

Only the compiled configuration of the original is ported: ``USE_INTEGRAL_HOG = 1``
(per-orientation integral images; the non-integral ``ComputeCellHistogram``/``GetFeature``
path is disabled by the preprocessor). The original also writes ``hog_feature.txt``; this
port returns the descriptor instead of writing a file.

API difference from the original: ``ExtractHOGFeature`` also draws a descriptor
visualization (``SAVE_DESCRIPTOR_IMAGE``); :func:`extract_hog_feature` returns only the
descriptor.

The image is tiny (one 64x128 training sample), so everything is plain NumPy and no OpenCV
call is involved. All arithmetic is float32 like the original's ``float``,
with the original operation order (sequential float32 cumulative sums for the integral
images, sequential float32 accumulation of the block norms).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .._c import as_gray

F32 = np.float32

# HOGFeatureConfig.h constant that is not a tunable parameter: gradient lookup table size
# (differences of two uint8 values, -255..255).
_LUT_SIZE = 511


@dataclass(frozen=True)
class HOGFeatureConfig:
    """Parameters of ``HOGFeatureConfig.h``.

    Attributes:
        RESIZED_SAMPLE_X_SIZE: Required input width = training sample width (header comment).
        RESIZED_SAMPLE_Y_SIZE: Required input height = training sample height (header comment).
        CELL_SIZE: Cell edge length in pixels (from code).
        BLOCK_SIZE: Block edge length in cells; blocks overlap with a stride of 1 cell (from code).
        ORIENTATION_NUM: Number of orientation bins (from code). The original hard-codes a bin width
            of 20 degrees (``180/9``), so values below 9 would index outside the
            histogram and are rejected.
        LN_E: Regularization term added to the squared block norm (from code).
        PI: The original's (inexact) value of pi, used for degree
            conversion (from code). Not a CLI option.
    """

    RESIZED_SAMPLE_X_SIZE: int = 64
    RESIZED_SAMPLE_Y_SIZE: int = 128
    CELL_SIZE: int = 8
    BLOCK_SIZE: int = 2
    ORIENTATION_NUM: int = 9
    LN_E: float = 1.0
    PI: float = field(default=3.14, metadata={"cli": False})

    @property
    def feature_dim(self) -> int:
        """``FEAT_DIM``: descriptor length (3780 for the defaults)."""
        bx = self.RESIZED_SAMPLE_X_SIZE // self.CELL_SIZE - self.BLOCK_SIZE + 1
        by = self.RESIZED_SAMPLE_Y_SIZE // self.CELL_SIZE - self.BLOCK_SIZE + 1
        return self.BLOCK_SIZE * self.BLOCK_SIZE * self.ORIENTATION_NUM * bx * by


def _cfg(config):
    cfg = config or HOGFeatureConfig()
    if cfg.ORIENTATION_NUM < 9:
        raise ValueError("ORIENTATION_NUM must be >= 9 (the original's bin width is fixed at 20 degrees)")
    return cfg


@lru_cache(maxsize=4)
def _gradient_lut(pi: float) -> tuple[np.ndarray, np.ndarray]:
    lut_m, lut_g = create_gradient_lut(HOGFeatureConfig(PI=pi))
    lut_m.flags.writeable = False
    lut_g.flags.writeable = False
    return lut_m, lut_g


def create_gradient_lut(config: HOGFeatureConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``CreateGradientLUT``: magnitude and orientation-bin tables for every gradient.

    Index ``[dy + 255, dx + 255]`` for pixel differences ``dx, dy`` in [-255, 255].

    Args:
        config: Parameters.

    Returns:
        (magnitude_lut, gradient_lut): float32 (511, 511) ``sqrtf(dx*dx + dy*dy)`` and
        int32 (511, 511) orientation bin. The bin is computed exactly like the original:
        ``atan2f(dy, dx) * (180/PI) - 1`` folded into [0, 180] (``+360`` if negative,
        ``-180`` if above 180), then ``(int)angle / 20.0f`` truncated. With the defaults
        the result is always in 0..8.
    """
    cfg = config or HOGFeatureConfig()
    j, i = np.mgrid[0:_LUT_SIZE, 0:_LUT_SIZE]
    y = j - 255
    x = i - 255
    magnitude = np.sqrt((x * x + y * y).astype(F32))
    # np.arctan2 on float32 calls libm atan2f, i.e. the same function the original uses.
    g = np.arctan2(y.astype(F32), x.astype(F32))
    degree_factor = F32(F32(180) / F32(cfg.PI))  # 180/PI: int / float -> float
    g = g * degree_factor
    g = g - F32(1.0)  # float - 1.0 (double) stored to float == float32 subtraction
    g = np.where(g < F32(0.0), g + F32(360.0), g)
    g = np.where(g > F32(180.0), g - F32(180.0), g)
    # (int)gradient / 20.0f is a float quotient, converted to int on assignment.
    bins = (np.trunc(g).astype(np.int32).astype(F32) / F32(20.0)).astype(np.int32)
    return magnitude, bins


def create_integral_hog(image: np.ndarray, config: HOGFeatureConfig | None = None) -> np.ndarray:
    """``CreateIntegralHOG`` + ``ComputeIntegralImage``: per-orientation integral images.

    Gradients are ``left - right`` and ``up - down`` (one-sided differences at the
    border, as in the original). Each pixel's magnitude goes into the plane of its
    orientation bin; each plane is then summed down the columns and afterwards along
    the rows with sequential float32 additions.

    Args:
        image: uint8 gray image (H, W).
        config: Parameters.

    Returns:
        float32 array (ORIENTATION_NUM, H, W).
    """
    cfg = _cfg(config)
    img = as_gray(image).astype(np.int32)
    h, w = img.shape
    if h < 2 or w < 2:
        raise ValueError("image must be at least 2x2")
    gx = np.empty_like(img)
    gx[:, 1:-1] = img[:, :-2] - img[:, 2:]
    gx[:, 0] = img[:, 0] - img[:, 1]
    gx[:, -1] = img[:, -2] - img[:, -1]
    gy = np.empty_like(img)
    gy[1:-1] = img[:-2] - img[2:]
    gy[0] = img[0] - img[1]
    gy[-1] = img[-2] - img[-1]
    lut_m, lut_g = _gradient_lut(float(cfg.PI))
    gy += 255
    gx += 255
    bins = lut_g[gy, gx]
    integral = np.zeros((cfg.ORIENTATION_NUM, h, w), F32)
    yy, xx = np.mgrid[0:h, 0:w]
    integral[bins, yy, xx] = lut_m[gy, gx]
    # np.cumsum (add.accumulate) is a sequential float32 running sum, like the C loops.
    np.cumsum(integral, axis=1, dtype=F32, out=integral)
    np.cumsum(integral, axis=2, dtype=F32, out=integral)
    return integral


def get_integral_hog_feature(integral: np.ndarray, x: int = 0, y: int = 0, size_w: int | None = None,
                             size_h: int | None = None, config: HOGFeatureConfig | None = None) -> np.ndarray:
    """``GetIntegralHOGFeature``: cell histograms from the integral images, then
    block-normalized descriptor (``Normalize``).

    Args:
        integral: float32 (ORIENTATION_NUM, H, W) from :func:`create_integral_hog`.
        x, y: Top-left corner of the window.
        size_w, size_h: Window size (default: the whole integral image).
        config: Parameters.

    Returns:
        float32 descriptor of length ``config.feature_dim``.
    """
    cfg = _cfg(config)
    integral = np.asarray(integral, F32)
    size_h = integral.shape[1] if size_h is None else size_h
    size_w = integral.shape[2] if size_w is None else size_w
    ncx = cfg.RESIZED_SAMPLE_X_SIZE // cfg.CELL_SIZE
    ncy = cfg.RESIZED_SAMPLE_Y_SIZE // cfg.CELL_SIZE
    iw, ih = size_w // ncx, size_h // ncy
    x1 = x + iw * np.arange(ncx)
    y1 = y + ih * np.arange(ncy)
    x2, y2 = x1 + iw - 1, y1 + ih - 1
    # Zero-padded integral (index shifted by 1). The original branches on x1 == 0 /
    # y1 == 0 to avoid the out-of-range terms; with the padding those terms are +0.0,
    # and (0 + A) - (0 + B) == A - B, (0 + A) - (0 + 0) == A exactly, so one formula
    # reproduces all four branches bit-exactly.
    p = np.zeros((integral.shape[0], integral.shape[1] + 1, integral.shape[2] + 1), F32)
    p[:, 1:, 1:] = integral
    ya, yb = y1[:, None], y2[:, None] + 1
    xa, xb = x1[None, :], x2[None, :] + 1
    hist = (p[:, ya, xa] + p[:, yb, xb]) - (p[:, yb, xa] + p[:, ya, xb])  # (K, ncy, ncx)
    return normalize(np.moveaxis(hist, 0, -1), cfg)


def normalize(cell_hist: np.ndarray, config: HOGFeatureConfig | None = None) -> np.ndarray:
    """``Normalize``: L2-normalize each overlapping block of cells.

    Args:
        cell_hist: float32 (cells_y, cells_x, ORIENTATION_NUM) cell histograms.
        config: Parameters.

    Returns:
        float32 descriptor; per block (row-major over blocks), cells in the order
        (y offset outer, x offset inner), bins innermost, each multiplied by
        ``1.0f / sqrtf(sum_of_squares + LN_E)``.
    """
    cfg = _cfg(config)
    hist = np.asarray(cell_hist, F32)
    bs = cfg.BLOCK_SIZE
    nby, nbx = hist.shape[0] - bs + 1, hist.shape[1] - bs + 1
    blocks = np.concatenate([hist[j:j + nby, i:i + nbx] for j in range(bs) for i in range(bs)], axis=-1)
    sq = blocks * blocks
    total = np.zeros((nby, nbx), F32)
    for c in range(sq.shape[-1]):  # sequential float32 accumulation, original order
        total += sq[..., c]
    div = F32(1.0) / np.sqrt(total + F32(cfg.LN_E))
    return (blocks * div[..., None]).reshape(-1)


def extract_hog_feature(image1: np.ndarray, image2: np.ndarray,
                        config: HOGFeatureConfig | None = None) -> np.ndarray:
    """``ExtractHOGFeature``: HOG descriptor of one training sample.

    API difference from the original: the original also draws and shows a descriptor
    visualization (``HOG_Descriptor_Image``); this function returns only the descriptor.

    Args:
        image1: uint8 gray sample of exactly RESIZED_SAMPLE_X_SIZE x RESIZED_SAMPLE_Y_SIZE
            (W x H, 64x128 by default); the original asserts this size.
        image2: uint8 gray image of the same size. The original only checks its size and
            otherwise ignores it.
        config: Parameters.

    Returns:
        float32 (FEAT_DIM,) descriptor (what the original writes to ``hog_feature.txt``).
    """
    cfg = _cfg(config)
    a, b = as_gray(image1, "image1"), as_gray(image2, "image2")
    if a.shape != b.shape:
        raise ValueError(f"image1 and image2 must have the same size, got {a.shape} and {b.shape}")
    if a.shape != (cfg.RESIZED_SAMPLE_Y_SIZE, cfg.RESIZED_SAMPLE_X_SIZE):
        raise ValueError(f"images must be {cfg.RESIZED_SAMPLE_X_SIZE}x{cfg.RESIZED_SAMPLE_Y_SIZE} (W x H), got "
                         f"{a.shape[1]}x{a.shape[0]}")
    h, w = a.shape
    return get_integral_hog_feature(create_integral_hog(a, cfg), 0, 0, w, h, cfg)
