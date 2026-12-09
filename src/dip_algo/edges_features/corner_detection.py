"""Corner detection: FAST-9 and OAST 9-16 (port of ``CornerDetection``).

Origins of the ported code:

* FAST-9 corner test, score and non-maximum suppression: derived from fast-C-src by
  Edward Rosten (BSD-3-Clause).
* OAST 9-16 corner test, score and non-maximum suppression: derived from the AGAST demo
  (agastDemo) by Elmar Mair, TUM (GPL-3.0-or-later).

This module is self-contained (no other dip_algo module imports it; tests in
``tests/test_corner_detection.py``, goldens in ``tests/golden/corner_detection/``) so it
can be separated from the package by file.

Entry points (as called by the original driver cases):

1. ``CORNER_DETECTION:2``: :func:`fast_9_detect_corner_nms` (``FAST_9_Detect_Corner_NMS``) =
   :func:`fast_9_detect_corner` + :func:`fast_9_score` + :func:`run_non_max_suppression`,
   threshold ``b = FAST_9_THRESHOLD = 20`` (driver-local value).
2. ``CORNER_DETECTION:3``: :func:`oast9_16_detect_corner` (``OAST9_16_Dectect_Corner``) and
   :func:`oast9_16_run_nms` (``OAST9_16_Run_NMS`` = :func:`oast9_16_score` +
   :func:`non_maximum_suppression`), threshold ``b = AST_THR_16 = 40``. The driver's
   AGAST7_12d / AGAST7_12s / AGAST5_8 calls are commented out, so those detectors are not
   ported (out of scope).

Corner lists are ``(N, 2)`` int32 arrays of ``(x, y)`` rows in the original order (raster
order for the detectors). Conversion: Numba kernels for every per-pixel loop and both
non-maximum suppressions (literal transcriptions); no cv2 (the original calls no OpenCV).

Differences from the original (intentional):

* **Generated decision trees replaced by a compact segment test.** The original
  ``FAST_9_Detect_Corner`` and ``FAST_9_Corner_Score`` (fast-C-src, machine-generated
  decision trees) and ``OAST9_16_Dectect_Corner`` and ``oast9_16_cornerScore`` (agastDemo,
  machine-generated optimal decision trees) decide "corner at threshold b" with about
  2000-3000 lines of nested comparisons each. Here the same decision is computed as: for
  the 16 circle pixels (in the tree's own index order, which runs around the circle),
  build a "brighter" bit mask (``v > center + b``) and a "darker" bit mask
  (``v < center - b``); the pixel is a corner iff either mask contains 9 circularly
  contiguous set bits (lookup table of 65536 entries), with a necessary-condition
  pre-check on the 4 compass pixels (indices 0, 4, 8, 12). The scores keep the original
  bisection (``bmin = b, bmax = 255``, same update and stop rule), with each step's tree
  replaced by the same compact test. Equivalence was verified exhaustively: every tree
  reads each circle pixel only through ``> cb`` and ``< c_b`` with ``cb >= c_b`` (``b >= 0``),
  so its input space is the 3^16 = 43,046,721 brighter/darker/similar states; the four
  original trees (FAST-9 detection, FAST-9 score, OAST 9-16 detection, OAST 9-16 score),
  compiled verbatim from the original source, give exactly the decision of this compact
  test (and of this module's detection kernel) for all of them: 0 mismatches, 46,658 corner
  states per tree. Since the score bisection is identical code whose only data-dependent step
  is that decision, the scores are identical for every input with ``b >= 0``; the check
  also compares the verbatim original score functions with this port on 4,000,000 random
  patches and start thresholds (0 mismatches).
* The ``stride`` argument of the FAST functions is dropped: images are contiguous numpy
  arrays and the driver passes ``stride = width``. The threshold argument ``b`` of the
  FAST/OAST functions is read from the Config (``FAST_9_THRESHOLD``, ``AST_THR_16``).
* A threshold ``b < 0`` raises ``ValueError``: then ``cb < c_b`` and a pixel can be both
  "brighter" and "darker", so the result would depend on the order of the generated
  comparisons. ``b`` above ``INT_MAX - 255`` (``*p + b`` overflows ``int``) also raises
  ``ValueError``.
* The original keeps its OAST/NMS result buffers in file-static ``malloc`` blocks that are
  reused (and overwritten) by the next call; this port returns new arrays.

Original behavior reproduced on purpose:

* FAST/OAST: images smaller than 7x7 yield no corners (empty ``(0, 2)`` array; the driver
  then fails its ``assert(... > 0)``, e.g. synthetic ``tiny_8x6``).
* The OAST non-maximum suppression compares only the corner directly above (same ``x``) and
  the left neighbour, as in agastDemo; the FAST one compares all 8 neighbours with ``>=``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from .._c import as_gray

_INT_MAX = 2**31 - 1


@dataclass
class CornerDetectionConfig:
    """Parameters of ``CornerDetectionConfig.h`` and the driver used by the ported functions.

    The original FAST/OAST functions take the threshold as an argument ``b``; the driver
    passes the local ``threshold9 = 20`` (FAST-9) and the header ``#define AST_THR_16``
    (OAST 9-16). Both are Config fields here and the functions read ``b`` from them.

    Attributes:
        FAST_9_THRESHOLD: Segment test threshold ``b`` of FAST-9: a circle pixel is brighter
            if ``v > center + b`` and darker if ``v < center - b``; also the start of the score
            bisection (from code). Driver-local constant ``threshold9`` of case 2 (driver
            comment: "the higher the corner response threshold, the fewer corners are
            detected; default 20"). Must be in ``[0, INT_MAX - 255]``.
        AST_THR_16: Segment test threshold ``b`` of OAST 9-16, same meaning and range as
            ``FAST_9_THRESHOLD`` (header comment: "threshold for accelerated segment test
            (16-, 12- and 8-pixel mask)").
    """

    FAST_9_THRESHOLD: int = 20
    AST_THR_16: int = 40


# --------------------------------------------------------------- segment test (AST)
def _arc_lut(n: int) -> np.ndarray:
    """lut[m] = 1 iff the 16-bit mask m has n circularly contiguous set bits."""
    m = np.arange(1 << 16, dtype=np.uint32)
    rot = (m | (m << 16)).astype(np.uint64)
    want = (1 << n) - 1
    hit = np.zeros(m.shape, bool)
    for s in range(16):
        hit |= ((rot >> np.uint64(s)) & np.uint64(want)) == want
    return hit.astype(np.uint8)


_LUT9 = _arc_lut(9)

# Circle offsets (dx, dy) in the index order of the generated trees.
# fast-C-src make_offsets(): pixel[k] = dx + row_stride * dy.
_FAST_CIRCLE = ((0, 3), (1, 3), (2, 2), (3, 1), (3, 0), (3, -1), (2, -2), (1, -3),
                (0, -3), (-1, -3), (-2, -2), (-3, -1), (-3, 0), (-3, 1), (-2, 2), (-1, 3))
# agastDemo init9_16_pattern(): s_offset{k} = dx + dy * s_width.
_OAST_CIRCLE = ((-3, 0), (-3, -1), (-2, -2), (-1, -3), (0, -3), (1, -3), (2, -2), (3, -1),
                (3, 0), (3, 1), (2, 2), (1, 3), (0, 3), (-1, 3), (-2, 2), (-3, 1))


def _offsets(circle, width: int) -> np.ndarray:
    return np.array([dx + dy * width for dx, dy in circle], np.int64)


@njit(inline="always")
def _is_corner(img, pos, offs, cb, c_b, lut):
    """Segment test at flat index ``pos``: 9 contiguous circle pixels all > cb or all < c_b.

    Requires cb >= c_b. Replaces the generated decision trees (exhaustively verified, see
    the module docstring). Necessary-condition pre-checks (any 9-arc of the 16-circle
    contains index 0 or 8, index 4 or 12, and two cyclically consecutive compass pixels
    k, k+4 of its kind) reject most pixels after 2-4 reads, as the trees do.
    """
    v0 = np.int64(img[pos + offs[0]])
    v8 = np.int64(img[pos + offs[8]])
    if c_b <= v0 <= cb and c_b <= v8 <= cb:
        return False
    v4 = np.int64(img[pos + offs[4]])
    v12 = np.int64(img[pos + offs[12]])
    if c_b <= v4 <= cb and c_b <= v12 <= cb:
        return False
    b4 = (np.int64(v0 > cb) | (np.int64(v4 > cb) << 1) | (np.int64(v8 > cb) << 2)
          | (np.int64(v12 > cb) << 3))
    d4 = (np.int64(v0 < c_b) | (np.int64(v4 < c_b) << 1) | (np.int64(v8 < c_b) << 2)
          | (np.int64(v12 < c_b) << 3))
    b4r = ((b4 >> 1) | (b4 << 3)) & 15
    d4r = ((d4 >> 1) | (d4 << 3)) & 15
    if (b4 & b4r) == 0 and (d4 & d4r) == 0:
        return False
    bright = 0
    dark = 0
    for k in range(16):
        v = np.int64(img[pos + offs[k]])
        if v > cb:
            bright |= 1 << k
        elif v < c_b:
            dark |= 1 << k
    return lut[bright] != 0 or lut[dark] != 0


@njit(inline="always")
def _corner_score(img, pos, offs, bstart, lut):
    """Bisection of FAST_9_Corner_Score / oast9_16_cornerScore (identical in both)."""
    bmin = bstart
    bmax = 255
    b = (bmax + bmin) // 2  # both >= 0: floor == C truncation
    c = np.int64(img[pos])
    while True:
        if _is_corner(img, pos, offs, c + b, c - b, lut):
            bmin = b
        else:
            bmax = b
        if bmin == bmax - 1 or bmin == bmax:
            return bmin
        b = (bmin + bmax) // 2


@njit(cache=True)
def _detect_kernel(img, w, h, offs, b, lut):
    n_max = max(h - 6, 0) * max(w - 6, 0)
    out = np.empty((n_max, 2), np.int32)
    n = 0
    o0 = offs[0]
    o8 = offs[8]
    for y in range(3, h - 3):
        for x in range(3, w - 3):
            pos = y * w + x
            c = np.int64(img[pos])
            # Same first rejection as in _is_corner, with the offsets hoisted out of the loop.
            v0 = np.int64(img[pos + o0])
            v8 = np.int64(img[pos + o8])
            if c - b <= v0 <= c + b and c - b <= v8 <= c + b:
                continue
            if _is_corner(img, pos, offs, c + b, c - b, lut):
                out[n, 0] = x
                out[n, 1] = y
                n += 1
    return out[:n].copy()


@njit(cache=True)
def _score_kernel(img, w, corners, offs, b, lut):
    n = corners.shape[0]
    scores = np.empty(n, np.int32)
    for k in range(n):
        scores[k] = _corner_score(img, corners[k, 1] * w + corners[k, 0], offs, b, lut)
    return scores


def _check_b(b: int) -> int:
    b = int(b)
    if b < 0 or b > _INT_MAX - 255:
        raise ValueError(f"threshold b must be in [0, {_INT_MAX - 255}], got {b}")
    return b


def _check_corners(corners: np.ndarray, h: int, w: int) -> np.ndarray:
    corners = np.ascontiguousarray(corners, dtype=np.int32).reshape(-1, 2)
    if corners.size and (corners[:, 0].min() < 3 or corners[:, 0].max() > w - 4
                         or corners[:, 1].min() < 3 or corners[:, 1].max() > h - 4):
        raise ValueError("corners must lie at least 3 pixels inside the image")
    return corners


# ------------------------------------------------------------------------- FAST-9
def fast_9_detect_corner(im: np.ndarray, config: CornerDetectionConfig | None = None) -> np.ndarray:
    """FAST-9 corners without non-maximum suppression (``FAST_9_Detect_Corner``).

    Args:
        im: (H, W) uint8 gray image.
        config: ``FAST_9_THRESHOLD`` is the threshold ``b``.

    Returns:
        ``(N, 2)`` int32 corner ``(x, y)`` rows in raster order, for ``3 <= x < W - 3``,
        ``3 <= y < H - 3``.
    """
    im = as_gray(im, "im")
    h, w = im.shape
    b = _check_b((config or CornerDetectionConfig()).FAST_9_THRESHOLD)
    return _detect_kernel(im.ravel(), w, h, _offsets(_FAST_CIRCLE, w), b, _LUT9)


def fast_9_score(im: np.ndarray, corners: np.ndarray, config: CornerDetectionConfig | None = None) -> np.ndarray:
    """FAST-9 corner scores (``FAST_9_Score``): bisection for the largest threshold in
    ``[b, 255]`` at which each corner still passes the segment test.

    Args:
        im: (H, W) uint8 gray image.
        corners: ``(N, 2)`` corner ``(x, y)`` rows, each at least 3 pixels inside the image.
        config: the threshold ``b`` (``FAST_9_THRESHOLD``) starts the bisection.

    Returns:
        ``(N,)`` int32 scores.
    """
    im = as_gray(im, "im")
    h, w = im.shape
    corners = _check_corners(corners, h, w)
    b = _check_b((config or CornerDetectionConfig()).FAST_9_THRESHOLD)
    return _score_kernel(im.ravel(), w, corners, _offsets(_FAST_CIRCLE, w), b, _LUT9)


@njit(cache=True)
def _fast_nms_kernel(corners, scores):
    num_corners = corners.shape[0]
    sz = num_corners
    ret = np.empty((num_corners, 2), np.int32)
    num_nonmax = 0
    if num_corners < 1:
        return ret[:0].copy()
    last_row = corners[num_corners - 1, 1]
    row_start = np.full(last_row + 1, -1, np.int64)
    prev_row = -1
    for i in range(num_corners):
        if corners[i, 1] != prev_row:
            row_start[corners[i, 1]] = i
            prev_row = corners[i, 1]
    point_above = 0
    point_below = 0
    for i in range(sz):
        score = scores[i]
        px = corners[i, 0]
        py = corners[i, 1]
        # Compare(X, Y) is (X) >= (Y)
        if i > 0:
            if corners[i - 1, 0] == px - 1 and corners[i - 1, 1] == py and scores[i - 1] >= score:
                continue
        if i < sz - 1:
            if corners[i + 1, 0] == px + 1 and corners[i + 1, 1] == py and scores[i + 1] >= score:
                continue
        suppressed = False
        if py != 0 and row_start[py - 1] != -1:
            if corners[point_above, 1] < py - 1:
                point_above = row_start[py - 1]
            while corners[point_above, 1] < py and corners[point_above, 0] < px - 1:
                point_above += 1
            j = point_above
            while corners[j, 1] < py and corners[j, 0] <= px + 1:
                x = corners[j, 0]
                if (x == px - 1 or x == px or x == px + 1) and scores[j] >= score:
                    suppressed = True
                    break
                j += 1
        if suppressed:
            continue
        if py != last_row and row_start[py + 1] != -1 and point_below < sz:
            if corners[point_below, 1] < py + 1:
                point_below = row_start[py + 1]
            while point_below < sz and corners[point_below, 1] == py + 1 and corners[point_below, 0] < px - 1:
                point_below += 1
            j = point_below
            while j < sz and corners[j, 1] == py + 1 and corners[j, 0] <= px + 1:
                x = corners[j, 0]
                if (x == px - 1 or x == px or x == px + 1) and scores[j] >= score:
                    suppressed = True
                    break
                j += 1
        if suppressed:
            continue
        ret[num_nonmax, 0] = px
        ret[num_nonmax, 1] = py
        num_nonmax += 1
    return ret[:num_nonmax].copy()


def run_non_max_suppression(corners: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Non-maximum suppression of FAST corners (``Run_NonMaxSuppression``).

    A corner is dropped if one of its 8 neighbours that is also a corner has a score
    ``>=`` its own (left/right first, then the row above, then the row below).

    Args:
        corners: ``(N, 2)`` corner ``(x, y)`` rows in raster order (as returned by
            :func:`fast_9_detect_corner`), ``y >= 0``.
        scores: ``(N,)`` scores.

    Returns:
        ``(M, 2)`` int32 kept corners.
    """
    corners = np.ascontiguousarray(corners, dtype=np.int32).reshape(-1, 2)
    scores = np.ascontiguousarray(scores, dtype=np.int32).ravel()
    if scores.shape[0] != corners.shape[0]:
        raise ValueError("corners and scores must have the same length")
    if corners.size:
        ys = corners[:, 1]
        if ys.min() < 0 or np.any(np.diff(ys) < 0) or np.any((np.diff(ys) == 0) & (np.diff(corners[:, 0]) <= 0)):
            raise ValueError("corners must be in raster order with y >= 0")
    return _fast_nms_kernel(corners, scores)


def fast_9_detect_corner_nms(im: np.ndarray, config: CornerDetectionConfig | None = None) -> np.ndarray:
    """FAST-9 corners with non-maximum suppression (``FAST_9_Detect_Corner_NMS``).

    Args:
        im: (H, W) uint8 gray image.
        config: ``FAST_9_THRESHOLD`` is the threshold ``b``.

    Returns:
        ``(M, 2)`` int32 corner ``(x, y)`` rows (empty for images smaller than 7x7).
    """
    corners = fast_9_detect_corner(im, config)
    return run_non_max_suppression(corners, fast_9_score(im, corners, config))


# ------------------------------------------------------------------------ OAST 9-16
def oast9_16_detect_corner(im: np.ndarray, config: CornerDetectionConfig | None = None) -> np.ndarray:
    """OAST 9-16 corners without non-maximum suppression (``OAST9_16_Dectect_Corner``).

    Args:
        im: (H, W) uint8 gray image.
        config: ``AST_THR_16`` is the threshold ``b``.

    Returns:
        ``(N, 2)`` int32 corner ``(x, y)`` rows in raster order, ``3 <= x <= W - 4``,
        ``3 <= y <= H - 4``.
    """
    im = as_gray(im, "im")
    h, w = im.shape
    b = _check_b((config or CornerDetectionConfig()).AST_THR_16)
    return _detect_kernel(im.ravel(), w, h, _offsets(_OAST_CIRCLE, w), b, _LUT9)


def oast9_16_score(im: np.ndarray, corners: np.ndarray, config: CornerDetectionConfig | None = None) -> np.ndarray:
    """OAST 9-16 corner scores (``oast9_16_score`` / ``oast9_16_cornerScore``, the FAST
    bisection on the OAST circle).

    Args:
        im: (H, W) uint8 gray image.
        corners: ``(N, 2)`` corner ``(x, y)`` rows, each at least 3 pixels inside the image.
        config: the threshold ``b`` (``AST_THR_16``) starts the bisection.

    Returns:
        ``(N,)`` int32 scores.
    """
    im = as_gray(im, "im")
    h, w = im.shape
    corners = _check_corners(corners, h, w)
    b = _check_b((config or CornerDetectionConfig()).AST_THR_16)
    return _score_kernel(im.ravel(), w, corners, _offsets(_OAST_CIRCLE, w), b, _LUT9)


@njit(cache=True)
def _oast_nms_kernel(corners_all, scores):
    num_all = corners_all.shape[0]
    flags = np.full(num_all, -1, np.int64)
    last_row = 0
    next_last_row = 0
    last_row_ind = 0
    next_last_row_ind = 0
    for cur in range(num_all):
        cx = corners_all[cur, 0]
        cy = corners_all[cur, 1]
        # check above
        if last_row + 1 < cy:
            last_row = next_last_row
            last_row_ind = next_last_row_ind
        if next_last_row != cy:
            next_last_row = cy
            next_last_row_ind = cur
        if last_row + 1 == cy:
            while corners_all[last_row_ind, 0] < cx and corners_all[last_row_ind, 1] == last_row:
                last_row_ind += 1
            if corners_all[last_row_ind, 0] == cx and last_row_ind != cur:
                t = last_row_ind
                while flags[t] != -1:
                    t = flags[t]
                if scores[cur] < scores[t]:
                    flags[cur] = t
                else:
                    flags[t] = cur
        # check left
        t = cur - 1
        if cur != 0 and corners_all[t, 1] == cy and corners_all[t, 0] + 1 == cx:
            max_above = flags[cur]
            while flags[t] != -1:
                t = flags[t]
            if max_above == -1:
                if t != cur:
                    if scores[cur] < scores[t]:
                        flags[cur] = t
                    else:
                        flags[t] = cur
            else:
                if t != max_above:
                    if scores[max_above] < scores[t]:
                        flags[max_above] = t
                        flags[cur] = t
                    else:
                        flags[t] = max_above
                        flags[cur] = max_above
    n = 0
    out = np.empty((num_all, 2), np.int32)
    for cur in range(num_all):
        if flags[cur] == -1:
            out[n, 0] = corners_all[cur, 0]
            out[n, 1] = corners_all[cur, 1]
            n += 1
    return out[:n].copy()


def non_maximum_suppression(corners_all: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Non-maximum suppression of AST corners (``nonMaximumSuppression``, agastDemo).

    Each corner is merged with the corner directly above and the one to its left; every
    merged block keeps only its maximum (ties go to the later corner).

    Args:
        corners_all: ``(N, 2)`` corner ``(x, y)`` rows in raster order, ``y >= 0``.
        scores: ``(N,)`` scores.

    Returns:
        ``(M, 2)`` int32 kept corners.
    """
    corners_all = np.ascontiguousarray(corners_all, dtype=np.int32).reshape(-1, 2)
    scores = np.ascontiguousarray(scores, dtype=np.int32).ravel()
    if scores.shape[0] != corners_all.shape[0]:
        raise ValueError("corners and scores must have the same length")
    if corners_all.size:
        ys = corners_all[:, 1]
        if ys.min() < 0 or np.any(np.diff(ys) < 0) or np.any((np.diff(ys) == 0) & (np.diff(corners_all[:, 0]) <= 0)):
            raise ValueError("corners must be in raster order with y >= 0")
    return _oast_nms_kernel(corners_all, scores)


def oast9_16_run_nms(im: np.ndarray, corners_all: np.ndarray, config: CornerDetectionConfig | None = None) -> np.ndarray:
    """Scores and non-maximum suppression of OAST 9-16 corners (``OAST9_16_Run_NMS``).

    Args:
        im: (H, W) uint8 gray image (the original's ``xsize`` = W).
        corners_all: corners from :func:`oast9_16_detect_corner`.
        config: ``AST_THR_16`` is the threshold ``b``.

    Returns:
        ``(M, 2)`` int32 kept corner ``(x, y)`` rows.
    """
    return non_maximum_suppression(corners_all, oast9_16_score(im, corners_all, config))


def oast9_16_detect_corner_nms(im: np.ndarray, config: CornerDetectionConfig | None = None) -> np.ndarray:
    """OAST 9-16 corners with non-maximum suppression (the two calls of the original's driver).

    Args:
        im: (H, W) uint8 gray image.
        config: ``AST_THR_16`` is the threshold ``b``.

    Returns:
        ``(M, 2)`` int32 corner ``(x, y)`` rows.
    """
    return oast9_16_run_nms(im, oast9_16_detect_corner(im, config), config)
