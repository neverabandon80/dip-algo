"""DCT image denoising (port of ``DeNoising``).

Original attribution (``DeNoising.h``)::

    ///< Ref: http://www.ipol.im/pub/art/2011/ys-dct/
    ///< Paper: Guoshen Yu, and Guillermo Sapiro, DCT image denoising: a simple and
    ///< effective image denoising algorithm, Image Processing On Line, 1 (2011).
    ///< http://dx.doi.org/10.5201/ipol.2011.ys-dct

License note: derived from IPOL "DCT image denoising: a simple and effective image denoising
algorithm" (Guoshen Yu, Guillermo Sapiro), GPL-3.0-or-later.

The original code is the IPOL reference implementation (``DCTdenoising``,
``Image2Patches``, ``DCT2D16x16``, ``DCT1D16``, ``Patches2Image``) adapted to one gray
channel. The DCT is hand-written (a 16x16 ``const float DCTbasis`` table in
``DeNoisingConfig.h``, matrix-vector products in ``float``); neither OpenCV nor FFTW is
called, so this port uses no cv2.

Entry point (driver case ``DE_NOISING:1``): :func:`run_de_noising_using_dct`
(``RunDeNoisingUsingDCT``): sliding 16x16 window (every position, step 1), forward 2-D DCT,
hard threshold (coefficients with ``|c| < 3 * SIGMA_VAL`` set to 0, the DC coefficient
included), inverse 2-D DCT, aggregation by averaging the overlapping patches, ``ROUNDING``
and ``SAT_UCHAR``.

API difference from the original: the original's driver first reduces the gray image to
``(W // 2, H // 2)``. That step is not part of this package;
:func:`run_de_noising_using_dct` takes the already reduced image (any size works).

Conversion: a Numba kernel in the original precision (``float32``; ``DCTbasis`` is the header's decimal literals rounded to double and then to
float, as the C initializer does). Every DCT output is accumulated in the original order
(``out[j] = 0; out[j] += in[i] * basis`` for ``i = 0..15``); the kernel loops over ``i``
outside and ``j`` inside, which keeps each sum's order and lets LLVM vectorize over ``j``.
The patch sums of ``Patches2Image`` are accumulated in the original patch order.

Differences from the original (intentional):

* The original stores all ``(W - 15) * (H - 15)`` patches (``vector`` of 16x16
  ``float`` vectors, about 1 KB per pixel) and runs forward DCT, threshold and inverse
  DCT as three passes over all patches before aggregating. This port processes one patch
  at a time and adds it to the output sums immediately. Every value and every addition
  order per output pixel is the same, so the result is identical; only memory use and
  speed differ.

Original behavior reproduced on purpose:

* ``num_patches = (W - 15) * (H - 15)`` is computed in ``int`` and passed to
  ``vector::resize``. If exactly one of ``W``/``H`` is below 15 it is negative, which
  becomes a huge ``size_t`` and throws ``std::length_error`` (``vector::_M_default_append``;
  synthetic ``extreme_33x17`` -> half image 16x8: ``1 * -7``) -> ``ValueError`` here.
* If ``W < 16`` or ``H < 16`` but ``num_patches >= 0`` (both below 15, or one equal to
  15), no patch is processed: every pixel is ``0 / 0 = NaN``, ``ROUNDING`` keeps NaN,
  ``(int)NaN`` is ``INT_MIN`` on x86-64 and ``SAT_UCHAR`` maps it to 0. The output is all
  zeros (synthetic ``tiny_8x6`` -> half 4x3).
* ``W * H`` and ``num_patches`` beyond ``INT_MAX`` overflow ``int`` (undefined behavior)
  -> ``ValueError``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numba import njit

from .._c import as_gray

_INT_MAX = 2**31 - 1

# DeNoisingConfig.h: const float DCTbasis[PATCHSIZE][PATCHSIZE] (row k = k-th DCT basis
# vector). The decimal literals are double constants converted to float by the C
# initializer; the shortest double repr below parses to the same doubles.
_DCT_BASIS_DOUBLE = [
    [0.25, 0.25, 0.25, 0.25,
     0.25, 0.25, 0.25, 0.25,
     0.25, 0.25, 0.25, 0.25,
     0.25, 0.25, 0.25, 0.25],
    [0.35185093438159565, 0.33832950029358816, 0.31180625324666783, 0.2733004667504394,
     0.2242918965856591, 0.16666391461943664, 0.10263113188058937, 0.03465429229977287,
     -0.03465429229977287, -0.10263113188058937, -0.16666391461943664, -0.2242918965856591,
     -0.2733004667504394, -0.31180625324666783, -0.33832950029358816, -0.35185093438159565],
    [0.3467599613305369, 0.2939689006048397, 0.19642373959677556, 0.06897484482073575,
     -0.06897484482073575, -0.19642373959677556, -0.2939689006048397, -0.3467599613305369,
     -0.3467599613305369, -0.2939689006048397, -0.19642373959677556, -0.06897484482073575,
     0.06897484482073575, 0.19642373959677556, 0.2939689006048397, 0.3467599613305369],
    [0.33832950029358816, 0.22429189658565907, 0.03465429229977286, -0.16666391461943664,
     -0.31180625324666783, -0.3518509343815956, -0.27330046675043934, -0.10263113188058934,
     0.10263113188058934, 0.27330046675043934, 0.3518509343815956, 0.31180625324666783,
     0.16666391461943664, -0.03465429229977286, -0.22429189658565907, -0.33832950029358816],
    [0.32664074121909414, 0.13529902503654925, -0.13529902503654925, -0.32664074121909414,
     -0.32664074121909414, -0.13529902503654925, 0.13529902503654925, 0.32664074121909414,
     0.32664074121909414, 0.13529902503654925, -0.13529902503654925, -0.32664074121909414,
     -0.32664074121909414, -0.13529902503654925, 0.13529902503654925, 0.32664074121909414],
    [0.31180625324666783, 0.03465429229977286, -0.2733004667504394, -0.3383295002935882,
     -0.10263113188058937, 0.22429189658565907, 0.35185093438159565, 0.16666391461943664,
     -0.16666391461943664, -0.35185093438159565, -0.22429189658565907, 0.10263113188058937,
     0.3383295002935882, 0.2733004667504394, -0.03465429229977286, -0.31180625324666783],
    [0.2939689006048397, -0.06897484482073579, -0.3467599613305369, -0.19642373959677553,
     0.19642373959677553, 0.3467599613305369, 0.06897484482073579, -0.2939689006048397,
     -0.2939689006048397, 0.06897484482073579, 0.3467599613305369, 0.19642373959677553,
     -0.19642373959677553, -0.3467599613305369, -0.06897484482073579, 0.2939689006048397],
    [0.2733004667504394, -0.16666391461943664, -0.3383295002935882, 0.034654292299772876,
     0.35185093438159565, 0.10263113188058935, -0.31180625324666783, -0.2242918965856591,
     0.2242918965856591, 0.31180625324666783, -0.10263113188058935, -0.35185093438159565,
     -0.034654292299772876, 0.3383295002935882, 0.16666391461943664, -0.2733004667504394],
    [0.25000000000000006, -0.25000000000000006, -0.25000000000000006, 0.25000000000000006,
     0.25000000000000006, -0.25000000000000006, -0.25000000000000006, 0.25000000000000006,
     0.25000000000000006, -0.25000000000000006, -0.25000000000000006, 0.25000000000000006,
     0.25000000000000006, -0.25000000000000006, -0.25000000000000006, 0.25000000000000006],
    [0.2242918965856591, -0.31180625324666783, -0.10263113188058938, 0.35185093438159565,
     -0.03465429229977282, -0.33832950029358816, 0.16666391461943658, 0.27330046675043934,
     -0.27330046675043934, -0.16666391461943658, 0.33832950029358816, 0.03465429229977282,
     -0.35185093438159565, 0.10263113188058938, 0.31180625324666783, -0.2242918965856591],
    [0.1964237395967756, -0.34675996133053694, 0.06897484482073574, 0.2939689006048397,
     -0.2939689006048397, -0.06897484482073574, 0.34675996133053694, -0.1964237395967756,
     -0.1964237395967756, 0.34675996133053694, -0.06897484482073574, -0.2939689006048397,
     0.2939689006048397, 0.06897484482073574, -0.34675996133053694, 0.1964237395967756],
    [0.1666639146194367, -0.3518509343815956, 0.224291896585659, 0.1026311318805893,
     -0.3383295002935882, 0.2733004667504394, 0.03465429229977293, -0.3118062532466678,
     0.3118062532466678, -0.03465429229977293, -0.2733004667504394, 0.3383295002935882,
     -0.1026311318805893, -0.224291896585659, 0.3518509343815956, -0.1666639146194367],
    [0.13529902503654928, -0.32664074121909414, 0.32664074121909414, -0.13529902503654928,
     -0.13529902503654928, 0.32664074121909414, -0.32664074121909414, 0.13529902503654928,
     0.13529902503654928, -0.32664074121909414, 0.32664074121909414, -0.13529902503654928,
     -0.13529902503654928, 0.32664074121909414, -0.32664074121909414, 0.13529902503654928],
    [0.10263113188058934, -0.2733004667504394, 0.35185093438159565, -0.3118062532466679,
     0.16666391461943666, 0.03465429229977289, -0.22429189658565907, 0.3383295002935882,
     -0.3383295002935882, 0.22429189658565907, -0.03465429229977289, -0.16666391461943666,
     0.3118062532466679, -0.35185093438159565, 0.2733004667504394, -0.10263113188058934],
    [0.06897484482073578, -0.19642373959677556, 0.2939689006048397, -0.3467599613305369,
     0.3467599613305369, -0.2939689006048397, 0.19642373959677556, -0.06897484482073578,
     -0.06897484482073578, 0.19642373959677556, -0.2939689006048397, 0.3467599613305369,
     -0.3467599613305369, 0.2939689006048397, -0.19642373959677556, 0.06897484482073578],
    [0.034654292299772925, -0.10263113188058928, 0.16666391461943666, -0.22429189658565904,
     0.2733004667504394, -0.3118062532466677, 0.33832950029358816, -0.3518509343815956,
     0.3518509343815956, -0.33832950029358816, 0.3118062532466677, -0.2733004667504394,
     0.22429189658565904, -0.16666391461943666, 0.10263113188058928, -0.034654292299772925],
]
DCT_BASIS = np.array(_DCT_BASIS_DOUBLE, dtype=np.float64).astype(np.float32)
DCT_BASIS.setflags(write=False)


@dataclass
class DeNoisingConfig:
    """Parameters of ``DeNoisingConfig.h`` and the tunable local constant of
    ``DCTdenoising``.

    Attributes:
        SIGMA_VAL: Parameter of the DCT denoising (header comment, ``DeNoising.h``:
            "파라미터: SIGMA_VAL"). Noise standard deviation ``sigma`` of the hard
            threshold ``Th = THRESHOLD_FACTOR * sigma`` (from code). Converted to float32.
        THRESHOLD_FACTOR: Multiplier of ``sigma`` in the hard threshold; DCT coefficients
            with ``|c| < THRESHOLD_FACTOR * SIGMA_VAL`` are set to 0 (function-local
            constant, from code: ``float Th = 3*sigma``). Computed in float32.
        PATCHSIZE: Side length of the DCT window and of the fixed 16x16 ``DCTbasis`` table
            (from code; also the local ``width_p``/``height_p`` of ``DCTdenoising``).
            Must be 16: the basis table only exists for 16 (other values -> ``ValueError``).
            Not a CLI option.
    """

    SIGMA_VAL: float = 10.0
    THRESHOLD_FACTOR: float = 3.0
    PATCHSIZE: int = field(default=16, metadata={"cli": False})


# ------------------------------------------------------------------ DCT denoising
@njit(cache=True)
def _dct_rows(src, dst, basis_t):
    """``DCT1D16`` on every row of ``src`` into ``dst``: ``dst[r][j] = sum_i src[r][i] *
    basis_t[i][j]`` accumulated in float32 for ``i = 0..15`` (``basis_t`` = ``DCTbasis``
    transposed for the forward, ``DCTbasis`` itself for the inverse transform)."""
    for r in range(16):
        for j in range(16):
            dst[r, j] = np.float32(0.0)
        for i in range(16):
            v = src[r, i]
            for j in range(16):
                dst[r, j] = dst[r, j] + v * basis_t[i, j]


@njit(cache=True)
def _dct2d(patch, tmp1, tmp2, basis_t):
    """``DCT2D16x16``: rows, transpose, rows, transpose back (``patch`` in place)."""
    _dct_rows(patch, tmp1, basis_t)
    for j in range(16):
        for i in range(16):
            tmp2[j, i] = tmp1[i, j]
    _dct_rows(tmp2, tmp1, basis_t)
    for j in range(16):
        for i in range(16):
            patch[j, i] = tmp1[i, j]


@njit(cache=True)
def _k_dct_denoise(src, th, fwd_t, inv_t):
    h, w = src.shape
    acc = np.zeros((h, w), np.float32)      # Patches2Image: im
    weight = np.zeros((h, w), np.float32)   # im_weight
    patch = np.empty((16, 16), np.float32)
    tmp1 = np.empty((16, 16), np.float32)
    tmp2 = np.empty((16, 16), np.float32)
    for j in range(h - 15):
        for i in range(w - 15):
            for jp in range(16):            # Image2Patches (ConvertImageToVector: (float)pixel)
                for ip in range(16):
                    patch[jp, ip] = np.float32(src[j + jp, i + ip])
            _dct2d(patch, tmp1, tmp2, fwd_t)
            for jp in range(16):            # hard threshold: ABS(c) < Th -> 0
                for ip in range(16):
                    c = patch[jp, ip]
                    a = -c if c < 0.0 else c
                    if a < th:
                        patch[jp, ip] = np.float32(0.0)
            _dct2d(patch, tmp1, tmp2, inv_t)
            for jp in range(16):            # Patches2Image, same patch order
                for ip in range(16):
                    acc[j + jp, i + ip] = acc[j + jp, i + ip] + patch[jp, ip]
                    weight[j + jp, i + ip] = weight[j + jp, i + ip] + np.float32(1.0)
    dst = np.empty((h, w), np.uint8)
    for y in range(h):
        for x in range(w):
            v = acc[y, x] / weight[y, x]    # every pixel is covered (W, H >= 16)
            # ROUNDING (float), (int) truncation, SAT_UCHAR on int.
            r = v - np.float32(0.5) if v < np.float32(0.0) else v + np.float32(0.5)
            k = int(r)
            dst[y, x] = 255 if k > 255 else (0 if k < 0 else k)
    return dst


def run_de_noising_using_dct(image: np.ndarray, config: DeNoisingConfig | None = None) -> np.ndarray:
    """DCT denoising of a gray image (``RunDeNoisingUsingDCT``, Yu & Sapiro, IPOL 2011).

    Every 16x16 window (step 1) is transformed with the 2-D DCT, coefficients with
    ``|c| < THRESHOLD_FACTOR * SIGMA_VAL`` are set to zero, the window is transformed
    back and the overlapping windows are averaged per pixel; the result is rounded
    (``ROUNDING``) and saturated to [0, 255]. All arithmetic is float32 as in the original.

    Args:
        image: uint8 gray image (H, W). API difference from the original: the original's
            driver reduces the image to half size first; pass the reduced image.
        config: Threshold parameters.

    Returns:
        uint8 (H, W) denoised image. All zeros if ``W < 16`` or ``H < 16`` (and the
        original does not throw), as in the original (see the module docstring).

    Raises:
        ValueError: ``(W - 15) * (H - 15) < 0`` (exactly one side below 15: the original
            throws ``std::length_error``), ``W * H`` or ``(W - 15) * (H - 15)`` above
            ``INT_MAX`` (``int`` overflow in the original), or ``PATCHSIZE != 16``.
    """
    cfg = config or DeNoisingConfig()
    if cfg.PATCHSIZE != 16:
        raise ValueError(f"PATCHSIZE must be 16 (size of the fixed DCTbasis table), got {cfg.PATCHSIZE}")
    src = as_gray(image)
    h, w = src.shape
    num_patches = (w - 15) * (h - 15)
    if w * h > _INT_MAX or num_patches > _INT_MAX:
        raise ValueError(f"image of {w}x{h} pixels overflows int in the original")
    if num_patches < 0:
        raise ValueError(f"(W - 15) * (H - 15) = {num_patches} < 0 for a {w}x{h} image: the original "
                         "throws std::length_error (vector::resize with a negative size)")
    if w < 16 or h < 16:
        # Original quirk: no patch covers any pixel -> 0/0 = NaN -> (int)NaN = INT_MIN -> SAT_UCHAR -> 0.
        return np.zeros((h, w), np.uint8)
    th = np.float32(np.float32(cfg.THRESHOLD_FACTOR) * np.float32(cfg.SIGMA_VAL))  # float Th = 3*sigma
    fwd_t = np.ascontiguousarray(DCT_BASIS.T)   # forward: out[j] += in[i] * DCTbasis[j][i]
    inv_t = np.ascontiguousarray(DCT_BASIS)     # inverse: out[j] += in[i] * DCTbasis[i][j]
    return _k_dct_denoise(src, th, fwd_t, inv_t)
