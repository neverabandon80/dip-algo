"""Simple image effects (port of ``ImageEffect``).

Entry points (driver cases ``IMAGE_EFFECT:1-9, 11``; all take the gray plane):

* :func:`make_embossing_image` (``MakeEmbossingImage``): 3x3 emboss mask plus the image mean.
* :func:`make_dithering_image_using_dither_matrix` (``MakeDitheringImageUsingDitherMatrix``).
* :func:`make_linear_mosaic_image` (``MakeLinearMosaicImage``): block mosaic, one value
  per ``mask_width x mask_height`` block.
* :func:`make_non_linear_mosaic_image` (``MakeNonLinearMosaicImage``): top-left pixel of
  each block.
* :func:`make_grid_mosaic_image` (``MakeGridMosaicImage``): grid lines plus the pixel at
  the next grid crossing.
* :func:`make_soften_image`, :func:`make_enhanced_image`, :func:`make_blurred_image`
  (``MakeSoftenImage``, ``MakeEnhancedImage``, ``MakeBlurredImage``): 3x3 masks.
* :func:`make_mirrored_image` (``MakeMirroredImage``): horizontal/vertical flip.
* :func:`make_simple_jittered_image_using_gray` (``MakeSimpleJitteredImageUsingGray``;
  header comment: implements the jitter effect shown in CxImage).

Conversion: every per-pixel loop is a Numba kernel mirroring the C loops in C ``double``
(the masks are ``double`` arrays, the mask division ``mask / 99.0`` etc. is done in
double as in the original). The original calls no OpenCV function, so no cv2 is used.
``rand()`` is reproduced by :class:`GlibcRand`.

License note: the jitter effect is derived from CxImage (Davide Pizzolato), CxImage License
(zlib-style permissive license).

Original behavior reproduced on purpose:

* The 3x3 mask effects (emboss, soften, enhance, blur) put the result at the mask's
  top-left pixel and only for ``i < H - 3``, ``j < W - 3``; the last three rows/columns
  stay 0 (emboss: 0 + mean).
* Emboss: ``SAT_UCHAR(avg + resultImage[k])``; the ``(unsigned)`` cast binds to ``avg``
  only, the stored value is the truncated sum, or 255.
* Dithering writes only ``resultImage[i*width + j]`` (the top-left pixel of each block)
  with the value of the LAST mask position ``(maskH - 1, maskW - 1)``:
  ``max(image[i + maskH - 1][j + maskW - 1], matrix[maskH - 1][maskW - 1])``. Every other
  pixel stays 0. Blocks start at ``i < H - maskH``, ``j < W - maskW``.
* Linear mosaic: blocks start at ``i < H - maskH``, ``j < W - maskW`` (the last block row
  and column are skipped even when they fit; skipped pixels stay 0). ``SelectSort`` sorts
  in DESCENDING order, so method 3 ("maximum", ``GetMax`` = last element) yields the block
  minimum and method 4 ("minimum") the block maximum; method 5 is element ``length / 2``
  of the descending order (the median for odd block sizes).
* Linear mosaic method 1 seeds with ``srand(time())`` (``time()`` = 1 in the reference
  harness, so ``seed`` = 1) and computes ``(int)(maskHeight * rand() / (RAND_MAX + 1.0))``
  with ``int`` overflow (wrap-around) of the product and ``RAND_MAX`` = ``0x7fff`` (see
  below). The resulting mask index is far out of the block for practically every seed;
  the original then reads outside its ``malloc``'d block -> ``ValueError`` here.
* Jitter: ``ImageEffect.cpp`` sees ``RAND_MAX`` = ``0x7fff`` because
  ``NoiseRemovalConfig.h`` (included before it through ``AlgoSetting.h``) redefines
  ``RAND_MAX``, while glibc ``rand()`` returns values up to ``2^31 - 1``. The offset
  ``(long)((rand() / (float)RAND_MAX - 0.5) * (2 * RADIUS_FOR_JITTER))`` is therefore huge
  for almost every call and the pixel is "outside"; the original then reads
  ``image[height*width + width]``, past the end of the image buffer (a heap byte, it
  differs between inputs and runs). This port defines that byte as 0,
  so the output is (almost always) all zeros.

Differences from the original (intentional):

* Random numbers: ``rand()`` is reproduced as glibc's ``rand()`` (TYPE_3 additive
  feedback generator), the generator of the Linux reference build the golden data come
  from. The original built with MSVC on Windows uses a different LCG, so outputs of the
  random effects (linear mosaic method 1, jitter) match the Linux reference build, not a
  Windows build.
* Seeds: where the original calls ``srand(time(...))`` (linear mosaic method 1) its output
  changed on every run; this port is deterministic with ``seed`` = 1 by default (the
  harness reference, where ``time()`` returns 1) and the seed can be changed with the
  ``seed`` argument. The jitter never seeds in the original (it continues the process-wide
  ``rand()`` state; a fresh process behaves as ``srand(1)``); it also takes ``seed``
  (default 1), or an explicit :class:`GlibcRand` ``rng`` to continue one sequence across
  calls like the original's global state. The defaults reproduce the golden reference.
* The jitter's out-of-buffer byte (see above) is defined as 0 instead of reading memory.
* Invalid ``method`` values raise ``ValueError``. (The original uses an all-zero mask for
  the 3x3 effects, writes zeros for the linear mosaic, loops forever for the dithering and
  asserts for the mirror.) Zero ``mask_width``/``mask_height``/``grid_range`` (division by
  zero or endless loop in the original) and out-of-block mask indices of the linear mosaic
  also raise ``ValueError``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numba import njit

from .._c import as_gray
from .._glibc_rand import GlibcRand
from .._glibc_rand import rand_next as _rand_next

F32 = np.float32

# NoiseRemovalConfig.h: "#define RAND_MAX 0x7fff", which replaces glibc's RAND_MAX
# (2^31 - 1) in ImageEffect.cpp (AlgoSetting.h includes NoiseRemoval.h first).
_RAND_MAX_MACRO = 0x7FFF


@dataclass
class ImageEffectConfig:
    """Parameters of ``ImageEffectConfig.h`` used by the ported functions.

    Attributes:
        RADIUS_FOR_JITTER: Jitter radius: each pixel is taken from
            ``(i + di, j + dj)`` with ``d = (long)((rand() / RAND_MAX - 0.5) * 2 * radius)``
            (from code). Pixels whose source falls outside the image read the byte past
            the image buffer (0 here). With the original's ``RAND_MAX`` (0x7fff, see the
            module docstring) almost every source falls outside for any radius.
    """

    RADIUS_FOR_JITTER: int = 2


# ------------------------------------------------------------------ 3x3 mask effects
@njit(cache=True)
def _k_mask3(src, mask, res):
    """Original 3x3 loop: ``resultImage[i*width + j] = SAT_UCHAR((int)(var + 0.5))``
    for ``i < H - 3``, ``j < W - 3`` (mask top-left at the output pixel)."""
    h, w = src.shape
    for i in range(h - 3):
        for j in range(w - 3):
            var = 0.0
            for m in range(3):
                for n in range(3):
                    var += np.float64(src[m + i, n + j]) * mask[m, n]
            v = int(var + 0.5)                     # (int) truncates toward zero
            res[i, j] = 0 if v < 0 else (255 if v > 255 else v)


@njit(cache=True, error_model="numpy")
def _k_add_mean(src, res):
    """Emboss second pass: ``resultImage[k] = SAT_UCHAR(avg + resultImage[k])``."""
    h, w = src.shape
    s = 0.0
    for i in range(h):
        for j in range(w):
            s += np.float64(src[i, j])
    avg = s / np.float64(h * w)
    ua = int(avg)                                  # (unsigned)avg, avg >= 0
    for i in range(h):
        for j in range(w):
            r = res[i, j]
            if ua + r <= 255:
                res[i, j] = int(avg + np.float64(r))   # double -> unsigned char (truncation)
            else:
                res[i, j] = 255


_EMBOSS_MASKS = np.array([
    [[-1, 0, 0], [0, 0, 0], [0, 0, 1]],            # 0: 135 degree
    [[0, -1, 0], [0, 0, 0], [0, 1, 0]],            # 1: 90 degree
    [[1, 0, 0], [0, 0, 0], [0, 0, -1]],            # 2: 45 degree
    [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],          # 3: rough, North
    [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],          # 4: rough, West
    [[1, 2, 1], [0, 0, 0], [-1, -2, -1]],          # 5: rough, South
    [[1, 0, -1], [2, 0, -2], [1, 0, -1]],          # 6: rough, East
    [[0, -1, -2], [1, 0, -1], [2, 1, 0]],          # 7: rough, Northeast
], np.float64)


def make_embossing_image(image: np.ndarray, method: Literal[0, 1, 2, 3, 4, 5, 6, 7] = 0) -> np.ndarray:
    """Embossing effect (``MakeEmbossingImage``).

    A 3x3 emboss mask is applied (result at the mask's top-left pixel, ``i < H - 3``,
    ``j < W - 3``, rounded by ``+ 0.5`` and clamped; other pixels 0), then the mean of the
    input is added to every pixel (truncated, saturated at 255).

    Args:
        image: uint8 gray image (H, W).
        method: 0 (135 degree, the driver value), 1 (90 degree), 2 (45 degree), 3-7
            (rough feel: North, West, South, East, Northeast).

    Returns:
        uint8 (H, W) embossed image.

    Raises:
        ValueError: ``method`` not in 0..7.
    """
    src = as_gray(image)
    if method not in range(8):
        raise ValueError(f"method must be 0..7, got {method}")
    res = np.zeros(src.shape, np.uint8)
    _k_mask3(src, _EMBOSS_MASKS[int(method)], res)
    if src.size:
        _k_add_mean(src, res)
    return res


def _divided(mask, d):
    """``mask[i] / d`` in double, as the original fills its 3x3 mask."""
    return np.array([v / d for v in mask], np.float64).reshape(3, 3)


_SOFTEN_MASKS = [_divided([11.0] * 9, 99.0),
                 _divided([1.0, 1.0, 1.0, 1.0, 10.0, 1.0, 1.0, 1.0, 1.0], 18.0),
                 _divided([1.0, 1.0, 1.0, 1.0, 4.0, 1.0, 1.0, 1.0, 1.0], 12.0)]
_ENHANCE_MASKS = [_divided([-1.0, 0.0, -1.0, 0.0, 7.0, 0.0, -1.0, 0.0, -1.0], 3.0),
                  _divided([0.0, -1.0, 0.0, -1.0, 9.0, -1.0, 0.0, -1.0, 0.0], 5.0)]
_BLUR_MASKS = [_divided([1.0, 2.0, 1.0, 2.0, 2.0, 2.0, 1.0, 2.0, 1.0], 14.0),
               _divided([1.0, 2.0, 1.0, 2.0, 4.0, 2.0, 1.0, 2.0, 1.0], 16.0)]


def _apply_mask3(image, masks, method, name):
    src = as_gray(image)
    if method not in range(len(masks)):
        raise ValueError(f"{name}: method must be 0..{len(masks) - 1}, got {method}")
    res = np.zeros(src.shape, np.uint8)
    _k_mask3(src, masks[int(method)], res)
    return res


def make_soften_image(image: np.ndarray, method: Literal[0, 1, 2] = 0) -> np.ndarray:
    """Soften effect (``MakeSoftenImage``).

    3x3 mask (result at the mask's top-left pixel, ``i < H - 3``, ``j < W - 3``, rounded
    by ``+ 0.5`` and clamped; other pixels 0).

    Args:
        image: uint8 gray image (H, W).
        method: 0 (all 11 / 99, the driver value), 1 (center 10, others 1, / 18) or
            2 (center 4, others 1, / 12).

    Returns:
        uint8 (H, W) softened image.

    Raises:
        ValueError: ``method`` not in 0..2.
    """
    return _apply_mask3(image, _SOFTEN_MASKS, method, "make_soften_image")


def make_enhanced_image(image: np.ndarray, method: Literal[0, 1] = 0) -> np.ndarray:
    """Enhance effect (``MakeEnhancedImage``).

    3x3 mask (result at the mask's top-left pixel, ``i < H - 3``, ``j < W - 3``, rounded
    by ``+ 0.5`` and clamped; other pixels 0).

    Args:
        image: uint8 gray image (H, W).
        method: 0 (Enhance Focus: center 7, corners -1, / 3; the driver value) or
            1 (Enhance Detail: center 9, 4-neighbors -1, / 5).

    Returns:
        uint8 (H, W) enhanced image.

    Raises:
        ValueError: ``method`` not in 0, 1.
    """
    return _apply_mask3(image, _ENHANCE_MASKS, method, "make_enhanced_image")


def make_blurred_image(image: np.ndarray, method: Literal[0, 1] = 1) -> np.ndarray:
    """Blur effect (``MakeBlurredImage``).

    3x3 mask (result at the mask's top-left pixel, ``i < H - 3``, ``j < W - 3``, rounded
    by ``+ 0.5`` and clamped; other pixels 0).

    Args:
        image: uint8 gray image (H, W).
        method: 0 (Blur Light: 1 2 1 / 2 2 2 / 1 2 1, / 14) or 1 (Blur Blending:
            1 2 1 / 2 4 2 / 1 2 1, / 16; the driver value).

    Returns:
        uint8 (H, W) blurred image.

    Raises:
        ValueError: ``method`` not in 0, 1.
    """
    return _apply_mask3(image, _BLUR_MASKS, method, "make_blurred_image")


# ------------------------------------------------------------------ dithering
_DITHER_MATRICES = [
    np.array([[0.0, 128.0], [192.0, 64.0]]),
    np.array([[0.0, 128.0, 32.0, 160.0], [192.0, 64.0, 224.0, 96.0],
              [48.0, 176.0, 16.0, 144.0], [240.0, 112.0, 208.0, 80.0]]),
    np.array([[167.0, 200.0, 230.0, 216.0, 181.0], [94.0, 72.0, 193.0, 242.0, 232.0],
              [36.0, 52.0, 222.0, 167.0, 200.0], [181.0, 126.0, 210.0, 94.0, 72.0],
              [232.0, 153.0, 111.0, 36.0, 52.0]]),
]


@njit(cache=True)
def _k_dither(src, dm, res):
    h, w = src.shape
    s = dm.shape[0]
    last = dm[s - 1, s - 1]
    for i in range(0, h - s, s):
        for j in range(0, w - s, s):
            # Every (m, n) of the block overwrites the same pixel resultImage[i*width + j];
            # only the last position (s - 1, s - 1) survives.
            p = np.float64(src[i + s - 1, j + s - 1])
            var = p if last < p else last
            res[i, j] = int(var + 0.5)             # 0..255, SAT_UCHAR is a no-op


def make_dithering_image_using_dither_matrix(image: np.ndarray, method: Literal[0, 1, 2] = 0) -> np.ndarray:
    """Dithering with a dither matrix (``MakeDitheringImageUsingDitherMatrix``).

    For each ``s x s`` block starting at ``i < H - s``, ``j < W - s`` (step ``s``) the
    original writes only the block's top-left output pixel, with
    ``max(image[i + s - 1][j + s - 1], matrix[s - 1][s - 1])`` (see the module docstring);
    all other pixels are 0.

    Args:
        image: uint8 gray image (H, W).
        method: 0 (2x2 matrix, the driver value), 1 (4x4) or 2 (5x5).

    Returns:
        uint8 (H, W) result image.

    Raises:
        ValueError: ``method`` not in 0..2 (the original loops forever with a 0x0 block).
    """
    src = as_gray(image)
    if method not in (0, 1, 2):
        raise ValueError(f"method must be 0, 1 or 2, got {method}")
    res = np.zeros(src.shape, np.uint8)
    _k_dither(src, _DITHER_MATRICES[int(method)], res)
    return res


# ------------------------------------------------------------------ mosaics
@njit(cache=True)
def _select_sort(a, length):
    """``SelectSort``: selection sort in DESCENDING order (``array[j] > array[k]``)."""
    for i in range(length - 1):
        k = i
        for j in range(i + 1, length):
            if a[j] > a[k]:
                k = j
        if k != i:
            t = a[k]
            a[k] = a[i]
            a[i] = t


@njit(cache=True, error_model="numpy")
def _k_linear_mosaic(src, mh, mw, method, rnd_index, res):
    h, w = src.shape
    length = mh * mw
    arr = np.empty(length, np.float64)
    var = 0.0
    for i in range(0, h - mh, mh):
        for j in range(0, w - mw, mw):
            s = 0.0
            for m in range(mh):
                for n in range(mw):
                    arr[m * mw + n] = np.float64(src[i + m, j + n])
                    s += arr[m * mw + n]
            if method == 0:
                var = arr[1 * mw + 1]
            elif method == 1:
                var = arr[rnd_index]
            elif method == 2:
                s /= np.float64(length)
                v = int(s + 0.5)
                var = np.float64(0 if v < 0 else (255 if v > 255 else v))
            else:
                _select_sort(arr, length)
                if method == 3:                    # GetMax: last of the descending order
                    var = arr[length - 1]
                elif method == 4:                  # GetMin: first of the descending order
                    var = arr[0]
                else:                              # GetMiddle
                    var = arr[length // 2]
            v = int(var + 0.5)
            v = 0 if v < 0 else (255 if v > 255 else v)
            for m in range(mh):
                for n in range(mw):
                    res[i + m, j + n] = v


def _wrap_int32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >= 1 << 31 else v


def make_linear_mosaic_image(image: np.ndarray, mask_width: int = 3, mask_height: int = 3,
                             method: Literal[0, 1, 2, 3, 4, 5] = 5, seed: int = 1) -> np.ndarray:
    """Linear mosaic (``MakeLinearMosaicImage``).

    Every ``mask_width x mask_height`` block starting at ``i < H - mask_height``,
    ``j < W - mask_width`` is filled with one value; pixels of skipped blocks stay 0.

    Args:
        image: uint8 gray image (H, W).
        mask_width: Block width (driver: 3). Must be >= 1.
        mask_height: Block height (driver: 3). Must be >= 1.
        method: 0 (pixel (1, 1) of the block), 1 (one random block position, drawn once),
            2 (mean, rounded), 3 (labelled "maximum", yields the minimum), 4 (labelled
            "minimum", yields the maximum), 5 (element ``length / 2`` of the descending
            order = median for odd sizes; the driver value). See the module docstring.
        seed: ``srand`` seed of method 1 (from code: replaces the original's
            ``srand(time(&rt))``, whose output changed on every run; default 1 = the
            reference harness, where ``time()`` returns 1). Unused by the other methods.

    Returns:
        uint8 (H, W) mosaic image.

    Raises:
        ValueError: ``method`` not in 0..5, ``mask_width``/``mask_height`` < 1, or a block
            position (method 0: (1, 1); method 1: the random position) outside the block
            while at least one block is processed (the original reads outside its buffer).
    """
    src = as_gray(image)
    if method not in range(6):
        raise ValueError(f"method must be 0..5, got {method}")
    mw, mh = int(mask_width), int(mask_height)
    if mw < 1 or mh < 1:
        raise ValueError(f"mask_width and mask_height must be >= 1, got {mw}x{mh}")
    h, w = src.shape
    length = mh * mw
    rnd_index = 0
    if method == 1:
        rng = GlibcRand(seed)
        # (int)(maskHeight * rand() / (RAND_MAX + 1.0)): int product (wraps), RAND_MAX = 0x7fff.
        rh = int(_wrap_int32(mh * rng.rand()) / (_RAND_MAX_MACRO + 1.0))
        rw = int(_wrap_int32(mw * rng.rand()) / (_RAND_MAX_MACRO + 1.0))
        rnd_index = rh * mw + rw
    has_block = h - mh > 0 and w - mw > 0
    if has_block:
        if method == 0 and not 1 * mw + 1 < length:
            raise ValueError(f"method 0 reads block position (1, 1) outside a {mw}x{mh} block")
        if method == 1 and not 0 <= rnd_index < length:
            raise ValueError(f"method 1: random block index {rnd_index} is outside the {mw}x{mh} "
                             f"block (RAND_MAX = 0x7fff in the original; it reads outside its buffer)")
    res = np.zeros(src.shape, np.uint8)
    _k_linear_mosaic(src, mh, mw, int(method), rnd_index, res)
    return res


@njit(cache=True)
def _k_non_linear_mosaic(src, mh, mw, res):
    h, w = src.shape
    for i in range(h):
        m = i - i % mh
        for j in range(w):
            res[i, j] = src[m, j - j % mw]


def make_non_linear_mosaic_image(image: np.ndarray, mask_width: int = 3, mask_height: int = 3) -> np.ndarray:
    """Non-linear mosaic (``MakeNonLinearMosaicImage``): every pixel takes the value of
    the top-left pixel of its ``mask_width x mask_height`` block.

    Args:
        image: uint8 gray image (H, W).
        mask_width: Block width (driver: 3). Must be nonzero.
        mask_height: Block height (driver: 3). Must be nonzero.

    Returns:
        uint8 (H, W) mosaic image.

    Raises:
        ValueError: ``mask_width`` or ``mask_height`` is 0 (division by zero in the original).
    """
    src = as_gray(image)
    mw, mh = int(mask_width), int(mask_height)
    if mw == 0 or mh == 0:
        raise ValueError("mask_width and mask_height must be nonzero")
    res = np.empty(src.shape, np.uint8)
    # C `i % m` for i >= 0 equals i % |m|.
    _k_non_linear_mosaic(src, abs(mh), abs(mw), res)
    return res


@njit(cache=True)
def _k_grid_mosaic(src, g, ga, res):
    h, w = src.shape
    for i in range(h):
        hv = i + g - i % ga                        # C `i % g` (i >= 0) == i % |g|
        if hv - i == g:
            hp = -i
        elif hv > 0 and hv < h:
            hp = hv
        else:
            hp = 0
        for j in range(w):
            wv = j + g - j % ga
            if wv - j == g:
                wp = -j
            elif wv > 0 and wv < w:
                wp = wv
            else:
                wp = 0
            if hp < 0 or wp < 0:
                res[i, j] = 255
            else:
                res[i, j] = src[hp, wp]


def make_grid_mosaic_image(image: np.ndarray, grid_range: int = 9) -> np.ndarray:
    """Grid mosaic (``MakeGridMosaicImage``).

    Rows and columns at nonzero multiples of ``grid_range`` become white (255) grid
    lines; every other pixel takes the value at the next grid row/column (0 where that
    is outside the image).

    Args:
        image: uint8 gray image (H, W).
        grid_range: Grid spacing (driver: 9). Must be nonzero.

    Returns:
        uint8 (H, W) mosaic image.

    Raises:
        ValueError: ``grid_range`` is 0 (division by zero in the original).
    """
    src = as_gray(image)
    g = int(grid_range)
    if g == 0:
        raise ValueError("grid_range must be nonzero")
    res = np.empty(src.shape, np.uint8)
    _k_grid_mosaic(src, g, abs(g), res)
    return res


# ------------------------------------------------------------------ mirror
def make_mirrored_image(image: np.ndarray, method: Literal[0, 1] = 0) -> np.ndarray:
    """Mirror effect (``MakeMirroredImage``).

    Args:
        image: uint8 gray image (H, W).
        method: 0 (left-right flip, the driver value) or 1 (upside-down flip).

    Returns:
        uint8 (H, W) mirrored image.

    Raises:
        ValueError: ``method`` not in 0, 1 (the original asserts).
    """
    src = as_gray(image)
    if method not in (0, 1):
        raise ValueError(f"method must be 0 or 1, got {method}")
    return np.ascontiguousarray(src[:, ::-1] if method == 0 else src[::-1, :])


# ------------------------------------------------------------------ jitter
@njit(cache=True, error_model="numpy")
def _k_jitter(src, radius2, state, ptr, res):
    h, w = src.shape
    rmax = F32(_RAND_MAX_MACRO)
    for i in range(h):
        for j in range(w):
            # i + (long)((rand() / (float)RAND_MAX - 0.5) * (RADIUS_FOR_JITTER * 2)):
            # float division, then double arithmetic, truncation toward zero.
            q = F32(F32(_rand_next(state, ptr)) / rmax)
            ri = i + int((np.float64(q) - 0.5) * radius2)
            q = F32(F32(_rand_next(state, ptr)) / rmax)
            rj = j + int((np.float64(q) - 0.5) * radius2)
            if 0 <= rj and rj < w and 0 <= ri and ri < h:     # CheckInside
                res[i, j] = src[ri, rj]
            else:
                # Original: image[height*width + width], past the buffer -> defined as 0.
                res[i, j] = 0


def make_simple_jittered_image_using_gray(image: np.ndarray, config: ImageEffectConfig | None = None,
                                          seed: int = 1, rng: GlibcRand | None = None) -> np.ndarray:
    """Jitter effect (``MakeSimpleJitteredImageUsingGray``).

    Each pixel ``(i, j)`` takes the pixel at a random offset (two ``rand()`` calls per
    pixel, row offset first). Sources outside the image read the byte past the image
    buffer in the original; it is 0 here. See the module docstring for why practically
    every source is outside (``RAND_MAX`` = 0x7fff in the original).

    Args:
        image: uint8 gray image (H, W).
        config: ``RADIUS_FOR_JITTER``.
        seed: Seed of the glibc ``rand()`` sequence when ``rng`` is not given (from code:
            the original never calls ``srand``; a fresh process behaves as ``srand(1)``, so
            the default 1 reproduces the golden reference).
        rng: glibc ``rand()`` state to draw from instead of ``GlibcRand(seed)`` (advanced by
            ``2 * H * W`` calls); pass the same object to consecutive calls to continue one
            sequence like the original's global ``rand()`` state.

    Returns:
        uint8 (H, W) jittered image.
    """
    src = as_gray(image)
    cfg = config or ImageEffectConfig()
    rng = rng if rng is not None else GlibcRand(seed)
    res = np.empty(src.shape, np.uint8)
    _k_jitter(src, np.float64(int(cfg.RADIUS_FOR_JITTER) * 2), rng.state, rng.ptr, res)
    return res
