"""Maximally stable extremal regions (port of ``MaximallyStableExtremalRegions`` and ``MSERs``).

Original attribution (``MaximallyStableExtremalRegions.h``)::

    //code link: https://github.com/idiap/mser
    //paper: "Linear Time Maximally Stable Extremal Regions", ECCV 2008.

License note: ``MSERs`` is derived from idiap/mser (https://github.com/idiap/mser,
Idiap Research Institute, written by Charles Dubout), licensed under the GNU General
Public License v3. This module is a port of that code and is therefore a
derivative of GPL v3 code. It is self-contained (all MSER helpers live in this file and
no other dip_algo module imports it) so that it can be removed from the package cleanly.
The algorithm is the linear-time MSER of Nister and Stewenius (ECCV 2008).

Entry point: :func:`extract_maximally_stable_extremal_regions`
(``ExtractMaximallyStableExtremalRegions``):

1. ``MSERs(2, 0.0005, 0.1, 0.5, 0.5, eight=true)`` on the gray image -> region list 0;
2. the gray image is inverted (``~g``) and ``MSERs(..., eight=false)`` (4-connected) is
   run on it -> region list 1;
3. for every region of list 0 (gray 127) and then of list 1 (gray 255) ``DrawEllipse``
   draws the ellipse of twice the standard deviations (6284 points, ``t += 0.001``) into
   the result image (the driver passes a copy of the gray image).

Conversion: the component-tree construction (``MSERs::operator()``/``processStack``) and
the stability analysis (``Region::process``/``save``/``check``) are one Numba kernel.
The C++ pointer pool (``pool_``, ``doublePool``) becomes parallel arrays indexed by the
pool position (parent/child/next indices, ``-1`` = null), allocated once at the upper
bound ``2 * H * W + 2`` (untouched pages are not committed); the 256 ``boundaryPixels``
vectors become 256 LIFO linked lists in one node array.
The recursive ``process``/``save``/``check`` are iterative pre-order walks that visit
the nodes in the original order (children in ``child_``/``next_`` list order, i.e. the
most recently merged child first). Moments are C ``double`` accumulated in the original
order. ``DrawEllipse`` is a Numba loop; its ``cos(t)``/``sin(t)`` values are computed once
with Python ``math.cos``/``math.sin`` (glibc libm, as called by the original) for the exact
``t`` sequence of the C loop. No OpenCV call is involved.

Differences from the original (intentional):

* ``ExtractMaximallyStableExtremalRegions`` inverts its input ``grayImage`` in place, so
  the caller's image is left inverted. This port does not modify its input (outputs are
  returned, never written into arguments); the inverted image is only used internally.
  The returned outputs are the same as the original's.

Original behavior reproduced on purpose (marked "Original quirk" in the code):

* ``DrawEllipse`` converts ``x + (...) * 2.0 + 0.5`` with ``(int)`` (truncation toward
  zero), so points in ``(-1, 0)`` land on column/row 0. A NaN or out-of-``int``-range
  coordinate (cvttsd2si gives ``INT_MIN``) fails the bounds test and is skipped.
* ``if (b)`` takes the eigenvector branch for NaN ``b``.
* ``MSERs::operator()`` evaluates ``boundaryPixels[priority].empty()`` before
  ``priority < 256`` and so reads ``boundaryPixels[256]``, one past the array (undefined
  behavior, read only; the loop ends either way). This port checks ``priority < 256``
  first; the result is the same.

Input limits (undefined behavior in the original -> ``ValueError``): ``pixel << 4`` is a
signed ``int`` (needs ``H * W <= 2**27``) and ``accumulate`` computes ``x * x``/``y * y``
in ``int`` (needs ``W, H <= 46341``). The original has no fixed-size buffers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from numba import njit

from .._c import as_gray

PI_FOR_MSER = 3.14159265358979323846

# Region record of MSERs::Region (public members), in member order.
REGION_DTYPE = np.dtype([("level", np.int32), ("pixel", np.int32), ("area", np.int32),
                         ("moments", np.float64, (5,)), ("variation", np.float64)])

# Colors of ExtractMaximallyStableExtremalRegions: {127,127,127} for list 0, {255,...} for list 1;
# depth = 1, so only color[i][0] is written.
_COLORS = (127, 255)


@dataclass
class MaximallyStableExtremalRegionsConfig:
    """Parameters of ``MaximallyStableExtremalRegionsConfig.h`` and of the two ``MSERs``
    objects built in ``ExtractMaximallyStableExtremalRegions``.

    The ``MSERs`` constructor arguments are local constants of
    ``ExtractMaximallyStableExtremalRegions`` (the same for both passes; only ``eight``
    differs: 8-connected on the gray image, 4-connected on the inverted image). The
    constructor's own defaults (``2, 0.0001, 0.5, 0.5, 0.33, false``) are not used by the
    driver and are the defaults of :func:`msers` instead.

    Attributes:
        DELTA: DELTA parameter of the MSERs algorithm; roughly, the stability of a region is
            the relative variation of the region area when the intensity is changed by
            delta (header comment, ``MSERs.h``). Must be > 0 (the original asserts).
        MIN_AREA: Minimum area of any stable region relative to the image domain area
            (header comment, ``MSERs.h``). Converted to pixels as
            ``(int)(MIN_AREA * W * H)`` (from code). Must be >= 0 and < ``MAX_AREA``.
        MAX_AREA: Maximum area of any stable region relative to the image domain area
            (header comment, ``MSERs.h``). Converted as ``(int)(MAX_AREA * W * H)``
            (from code). Must be <= 1.
        MAX_VARIATION: Maximum variation (absolute stability score) of the regions
            (header comment, ``MSERs.h``). Must be > 0.
        MIN_DIVERSITY: Minimum diversity of the regions; when the relative area of two
            nested regions is below this threshold, only the most stable one is selected
            (header comment, ``MSERs.h``). Must be in [0, 1).
        PI_FOR_MSER: Math constant pi (from code: ``DrawEllipse`` runs
            ``t`` from 0 to ``2 * PI_FOR_MSER`` in steps of 0.001). Not a CLI option.
    """

    DELTA: int = 2
    MIN_AREA: float = 0.0005
    MAX_AREA: float = 0.1
    MAX_VARIATION: float = 0.5
    MIN_DIVERSITY: float = 0.5
    PI_FOR_MSER: float = field(default=PI_FOR_MSER, metadata={"cli": False})


class MSERResult(NamedTuple):
    """Result of :func:`extract_maximally_stable_extremal_regions`.

    Attributes:
        result_image: uint8 (H, W) copy of the input result image with the ellipses drawn
            (window "Extracted MSER Result Video").
        regions8: ``REGION_DTYPE`` regions of the 8-connected pass on the gray image
            (``regions[0]``, drawn with 127), in output order.
        regions4: ``REGION_DTYPE`` regions of the 4-connected pass on the inverted image
            (``regions[1]``, drawn with 255), in output order.
    """

    result_image: np.ndarray
    regions8: np.ndarray
    regions4: np.ndarray


# ------------------------------------------------------------------------ MSERs kernel
@njit(cache=True)
def _preorder_next(node, top, child, nxt, parent):
    """Next node of a pre-order walk of the subtree rooted at ``top`` (-1 at the end)."""
    if child[node] >= 0:
        return child[node]
    while node != top:
        if nxt[node] >= 0:
            return nxt[node]
        node = parent[node]
    return -1


@njit(cache=True)
def _skip_subtree(node, top, nxt, parent):
    """Next pre-order node after the whole subtree of ``node`` (within ``top``)."""
    while node != top:
        if nxt[node] >= 0:
            return nxt[node]
        node = parent[node]
    return -1


@njit(cache=True, error_model="numpy")
def _msers_kernel(bits, width, height, delta, min_area, max_area, max_variation, min_diversity, eight):
    """``MSERs::operator()`` + ``Region::detect``. Returns the pool arrays and the pool
    indices of the saved regions in output order."""
    n = width * height
    # 1. accessible mask, boundary heap (256 LIFO stacks), component stack.
    accessible = np.zeros(n, np.bool_)
    # Every pixel but the source is made accessible exactly once, and each time exactly one
    # entry is pushed (the neighbor, or the current pixel when going down): n - 1 pushes.
    bnode_val = np.empty(n, np.int64)
    bnode_next = np.empty(n, np.int32)
    bhead = np.full(256, -1, np.int32)
    nb = 0
    priority = 256

    # Region pool. The original starts with pool_(256) and doubles it when full
    # (doublePool); only the allocation order matters for the result, so the pool is
    # allocated once at its upper bound instead (reassigning the arrays inside the loop
    # made the Numba kernel ~4x slower). Bound: the dummy, at most n step_3 pushes (the
    # source pixel plus one per "going down", which makes a new pixel current) and at most
    # n - 1 processStack pushes (one per popped boundary entry): <= 2 n regions.
    cap = 2 * n + 2
    level = np.empty(cap, np.int32)
    pixel = np.empty(cap, np.int32)
    area = np.empty(cap, np.int32)
    moments = np.empty((cap, 5), np.float64)
    variation = np.empty(cap, np.float64)
    stable = np.empty(cap, np.bool_)
    parent = np.empty(cap, np.int32)
    child = np.empty(cap, np.int32)
    nxt = np.empty(cap, np.int32)
    pool_index = 0
    # Stack levels strictly decrease from the dummy (256) upwards: at most 258 entries.
    stack = np.empty(260, np.int32)
    sp = 0

    # Dummy component (Region() : level 256).
    level[0] = 256
    pixel[0] = 0
    area[0] = 0
    moments[0, :] = 0.0
    variation[0] = np.inf
    stable[0] = False
    parent[0] = -1
    child[0] = -1
    nxt[0] = -1
    pool_index = 1
    stack[sp] = 0
    sp += 1

    # 2. source pixel.
    cur_pixel = 0
    cur_edge = 0
    cur_level = np.int64(bits[0])
    accessible[0] = True
    nedges = 8 if eight else 4

    push_region = True  # 3. push an empty component with the current level (step_3)
    while True:
        if push_region:
            push_region = False
            r = pool_index
            pool_index += 1
            level[r] = cur_level
            pixel[r] = cur_pixel
            area[r] = 0
            moments[r, :] = 0.0
            variation[r] = np.inf
            stable[r] = False
            parent[r] = -1
            child[r] = -1
            nxt[r] = -1
            stack[sp] = r
            sp += 1

        # 4. explore the remaining edges of the current pixel.
        x = cur_pixel % width
        y = cur_pixel // width
        went_down = False
        while cur_edge < nedges:
            nb_pixel = cur_pixel
            if eight:
                if cur_edge == 0:
                    if x < width - 1:
                        nb_pixel = cur_pixel + 1
                elif cur_edge == 1:
                    if x < width - 1 and y > 0:
                        nb_pixel = cur_pixel - width + 1
                elif cur_edge == 2:
                    if y > 0:
                        nb_pixel = cur_pixel - width
                elif cur_edge == 3:
                    if x > 0 and y > 0:
                        nb_pixel = cur_pixel - width - 1
                elif cur_edge == 4:
                    if x > 0:
                        nb_pixel = cur_pixel - 1
                elif cur_edge == 5:
                    if x > 0 and y < height - 1:
                        nb_pixel = cur_pixel + width - 1
                elif cur_edge == 6:
                    if y < height - 1:
                        nb_pixel = cur_pixel + width
                else:
                    if x < width - 1 and y < height - 1:
                        nb_pixel = cur_pixel + width + 1
            else:
                if cur_edge == 0:
                    if x < width - 1:
                        nb_pixel = cur_pixel + 1
                elif cur_edge == 1:
                    if y < height - 1:
                        nb_pixel = cur_pixel + width
                elif cur_edge == 2:
                    if x > 0:
                        nb_pixel = cur_pixel - 1
                else:
                    if y > 0:
                        nb_pixel = cur_pixel - width

            if nb_pixel != cur_pixel and not accessible[nb_pixel]:
                nb_level = np.int64(bits[nb_pixel])
                accessible[nb_pixel] = True
                if nb_level >= cur_level:
                    bnode_val[nb] = nb_pixel << 4
                    bnode_next[nb] = bhead[nb_level]
                    bhead[nb_level] = nb
                    nb += 1
                    if nb_level < priority:
                        priority = nb_level
                else:
                    bnode_val[nb] = (cur_pixel << 4) | (cur_edge + 1)
                    bnode_next[nb] = bhead[cur_level]
                    bhead[cur_level] = nb
                    nb += 1
                    if cur_level < priority:
                        priority = cur_level
                    cur_pixel = nb_pixel
                    cur_edge = 0
                    cur_level = nb_level
                    went_down = True
                    break
            cur_edge += 1
        if went_down:
            push_region = True  # goto step_3
            continue

        # 5. accumulate the current pixel to the top component.
        t = stack[sp - 1]
        area[t] += 1
        moments[t, 0] += x
        moments[t, 1] += y
        moments[t, 2] += x * x
        moments[t, 3] += x * y
        moments[t, 4] += y * y

        # 6. pop the heap of boundary pixels.
        if priority == 256:
            break
        k = bhead[priority]
        v = bnode_val[k]
        bhead[priority] = bnode_next[k]
        cur_pixel = v >> 4
        cur_edge = v & 15
        # Original quirk: the C loop tests boundaryPixels[256].empty() (one past the array)
        # before priority < 256; testing priority first gives the same result.
        while priority < 256 and bhead[priority] < 0:
            priority += 1

        new_level = np.int64(bits[cur_pixel])
        if new_level != cur_level:
            cur_level = new_level
            # 7. processStack(newPixelGreyLevel, curPixel, regionStack).
            while True:
                top = stack[sp - 1]
                sp -= 1
                if new_level < level[stack[sp - 1]]:
                    r = pool_index
                    pool_index += 1
                    level[r] = new_level
                    pixel[r] = cur_pixel
                    area[r] = 0
                    moments[r, :] = 0.0
                    variation[r] = np.inf
                    stable[r] = False
                    parent[r] = -1
                    child[r] = -1
                    nxt[r] = -1
                    stack[sp] = r
                    sp += 1
                    # merge(top) into the new region
                    area[r] += area[top]
                    for m in range(5):
                        moments[r, m] += moments[top, m]
                    nxt[top] = child[r]
                    child[r] = top
                    parent[top] = r
                    break
                p = stack[sp - 1]
                area[p] += area[top]
                for m in range(5):
                    moments[p, m] += moments[top, m]
                nxt[top] = child[p]
                child[p] = top
                parent[top] = p
                if not (new_level > level[stack[sp - 1]]):
                    break

    # ---- Region::detect on the top of the stack (the root of the component tree).
    root = stack[sp - 1]
    # process(): variation of every node (independent of the order) ...
    node = root
    while node >= 0:
        p = node
        while parent[p] >= 0 and level[parent[p]] <= level[node] + delta:
            p = parent[p]
        variation[node] = np.float64(area[p] - area[node]) / area[node]
        node = _preorder_next(node, root, child, nxt, parent)
    # ... then the stable_ flag (needs the parent's and the children's variation).
    node = root
    while node >= 0:
        v = variation[node]
        st = ((parent[node] < 0 or v <= variation[parent[node]]) and area[node] >= min_area
              and area[node] <= max_area and v <= max_variation)
        c = child[node]
        if c < 0:
            if st:
                stable[node] = True
        else:
            while c >= 0:
                if st and v < variation[c]:
                    stable[node] = True
                c = nxt[c]
        node = _preorder_next(node, root, child, nxt, parent)

    # save(): pre-order; stable_ of ancestors may already be cleared by their own save.
    out = np.empty(pool_index, np.int32)
    nout = 0
    node = root
    while node >= 0:
        if stable[node]:
            min_parent_area = np.int64(area[node] / (1.0 - min_diversity) + 0.5)
            p = node
            while parent[p] >= 0 and area[parent[p]] < min_parent_area:
                p = parent[p]
                if stable[p] and variation[p] <= variation[node]:
                    stable[node] = False
                    break
            if stable[node]:
                max_child_area = np.int64(area[node] * (1.0 - min_diversity) + 0.5)
                # check(variation_, maxChildArea): any stable node with a smaller variation
                # in the subtree, not descending below nodes with area <= maxChildArea.
                vv = variation[node]
                q = node
                ok = True
                while q >= 0:
                    if area[q] <= max_child_area:
                        q = _skip_subtree(q, node, nxt, parent)
                        continue
                    if stable[q] and variation[q] < vv:
                        ok = False
                        break
                    q = _preorder_next(q, node, child, nxt, parent)
                if not ok:
                    stable[node] = False
            if stable[node]:
                out[nout] = node
                nout += 1
        node = _preorder_next(node, root, child, nxt, parent)

    return level, pixel, area, moments, variation, out[:nout]


def _check_size(height: int, width: int) -> None:
    if height * width > 1 << 27:
        raise ValueError(f"{width}x{height} image: pixel << 4 overflows int (undefined behavior in the original)")
    if max(width, height) - 1 > 46340:
        raise ValueError(f"{width}x{height} image: x * x overflows int in accumulate (undefined behavior in the original)")


def msers(image: np.ndarray, delta: int = 2, min_area: float = 0.0001, max_area: float = 0.5,
          max_variation: float = 0.5, min_diversity: float = 0.33, eight: bool = False) -> np.ndarray:
    """Extract maximally stable extremal regions of an 8-bit gray image (``MSERs`` object
    constructed with these arguments, then ``operator()``).

    Dark regions (minima of the component tree) are found; run on the inverted image for
    bright regions. Defaults are the ``MSERs`` constructor defaults.

    Args:
        image: uint8 gray image (H, W).
        delta: Intensity step over which the region area variation is measured (> 0).
        min_area: Minimum region area relative to H * W (>= 0, < max_area).
        max_area: Maximum region area relative to H * W (<= 1).
        max_variation: Maximum variation of a region (> 0).
        min_diversity: Minimum relative area difference between nested regions, in [0, 1).
        eight: Use 8-connected pixels instead of 4-connected.

    Returns:
        ``REGION_DTYPE`` array (level, initial pixel index ``y * W + x``, area, moments
        (x, y, x^2, xy, y^2), variation) in the original output order.

    Raises:
        ValueError: Invalid image, a parameter that fails the original asserts, or an
            image too large for the original's ``int`` arithmetic.
    """
    src = as_gray(image)
    h, w = src.shape
    if h == 0 or w == 0:
        raise ValueError("image must not be empty (the original reads bits[0])")
    _check_size(h, w)
    if not (delta > 0 and min_area >= 0.0 and max_area <= 1.0 and min_area < max_area
            and max_variation > 0.0 and 0.0 <= min_diversity < 1.0):
        raise ValueError("MSERs parameters fail the original asserts (delta > 0, 0 <= min_area < max_area <= 1, "
                         "max_variation > 0, 0 <= min_diversity < 1)")
    # detect(delta_, minArea_ * width * height, maxArea_ * width * height, ...): double -> int.
    min_px = int(min_area * w * h)
    max_px = int(max_area * w * h)
    level, pixel, area, moments, variation, idx = _msers_kernel(
        src.reshape(-1), w, h, int(delta), min_px, max_px, float(max_variation), float(min_diversity), bool(eight))
    out = np.zeros(idx.size, REGION_DTYPE)
    out["level"] = level[idx]
    out["pixel"] = pixel[idx]
    out["area"] = area[idx]
    out["moments"] = moments[idx]
    out["variation"] = variation[idx]
    return out


# ----------------------------------------------------------------------- DrawEllipse
@lru_cache(maxsize=4)
def _cos_sin_table(pi: float) -> np.ndarray:
    """``cos(t)``, ``sin(t)`` for ``for (double t = 0.0; t < 2.0 * PI; t += 0.001)``."""
    vals = []
    t = 0.0
    while t < 2.0 * pi:
        vals.append((math.cos(t), math.sin(t)))
        t += 0.001
    tab = np.array(vals, np.float64).reshape(-1, 2)
    tab.setflags(write=False)
    return tab


@njit(cache=True, error_model="numpy")
def _draw_ellipses(img, area, moments, color, cs):
    """``DrawEllipse`` for every region (depth = 1), drawing into ``img`` in place."""
    height, width = img.shape
    for r in range(area.shape[0]):
        ar = area[r]
        x = moments[r, 0] / ar
        y = moments[r, 1] / ar
        a = moments[r, 2] / ar - x * x
        b = moments[r, 3] / ar - x * y
        c = moments[r, 4] / ar - y * y
        d = a + c
        e = a - c
        f = math.sqrt(4.0 * b * b + e * e)
        e0 = (d + f) / 2.0
        e1 = (d - f) / 2.0
        e0sq = np.sqrt(e0)  # NaN for a negative eigenvalue, like C sqrt
        e1sq = np.sqrt(e1)
        v0x = e0sq
        v0y = 0.0
        v1x = 0.0
        v1y = e1sq
        if b != 0.0 or b != b:  # Original quirk: if (b) is true for NaN
            v0x = e0 - c
            v0y = b
            v1x = e1 - c
            v1y = b
            n0 = e0sq / np.sqrt(v0x * v0x + v0y * v0y)
            v0x *= n0
            v0y *= n0
            n1 = e1sq / np.sqrt(v1x * v1x + v1y * v1y)
            v1x *= n1
            v1y *= n1
        for k in range(cs.shape[0]):
            ct = cs[k, 0]
            st = cs[k, 1]
            fx = x + (ct * v0x + st * v1x) * 2.0 + 0.5
            fy = y + (ct * v0y + st * v1y) * 2.0 + 0.5
            # Original quirk: (int) truncates toward zero, so (-1, 0) maps to 0; NaN and
            # out-of-range values (INT_MIN on x86) fail the bounds test.
            if fx > -1.0 and fx < width and fy > -1.0 and fy < height:
                img[int(fy), int(fx)] = color


def draw_ellipse(regions: np.ndarray, image: np.ndarray, color: int,
                 config: MaximallyStableExtremalRegionsConfig | None = None) -> np.ndarray:
    """Draw the ellipse of every region (``DrawEllipse`` with ``depth = 1``).

    The ellipse is centered on the region centroid with axes of twice the standard
    deviations (eigenvectors of the moment covariance), sampled at ``t = 0, 0.001, ...
    < 2 * PI_FOR_MSER``.

    Args:
        regions: ``REGION_DTYPE`` array (e.g. from :func:`msers`).
        image: uint8 gray image (H, W) to draw on (not modified).
        color: Gray value of the ellipse points (``color[0]``).
        config: Provides ``PI_FOR_MSER``.

    Returns:
        uint8 (H, W) copy of ``image`` with the ellipses drawn.
    """
    cfg = config or MaximallyStableExtremalRegionsConfig()
    out = as_gray(image).copy()
    regions = np.asarray(regions, REGION_DTYPE)
    _draw_ellipses(out, np.ascontiguousarray(regions["area"]), np.ascontiguousarray(regions["moments"]),
                   np.uint8(color), _cos_sin_table(float(cfg.PI_FOR_MSER)))
    return out


# ----------------------------------------------------------------------- entry point
def extract_maximally_stable_extremal_regions(
        gray_image: np.ndarray, result_image: np.ndarray | None = None,
        config: MaximallyStableExtremalRegionsConfig | None = None) -> MSERResult:
    """Extract dark (8-connected) and bright (4-connected) MSERs and draw their ellipses
    (``ExtractMaximallyStableExtremalRegions``).

    Args:
        gray_image: uint8 gray image (H, W). Not modified (the original inverts it in place).
        result_image: uint8 (H, W) image the ellipses are drawn on (not modified). ``None``
            = a copy of ``gray_image``, which is what the driver passes.
        config: MSERs parameters.

    Returns:
        :class:`MSERResult` ``(result_image, regions8, regions4)``.

    Raises:
        ValueError: Invalid or mismatching images, parameters that fail the original
            asserts, or an image too large for the original's ``int`` arithmetic.
    """
    cfg = config or MaximallyStableExtremalRegionsConfig()
    gray = as_gray(gray_image, "gray_image")
    res = gray if result_image is None else as_gray(result_image, "result_image")
    if res.shape != gray.shape:
        raise ValueError(f"result_image must be {gray.shape}, got {res.shape}")
    params = (cfg.DELTA, cfg.MIN_AREA, cfg.MAX_AREA, cfg.MAX_VARIATION, cfg.MIN_DIVERSITY)
    regions8 = msers(gray, *params, eight=True)
    # Original quirk: grayImage[i] = ~grayImage[i] in place; here on a copy.
    regions4 = msers(np.invert(gray), *params, eight=False)
    out = draw_ellipse(regions8, res, _COLORS[0], cfg)
    out = draw_ellipse(regions4, out, _COLORS[1], cfg)
    return MSERResult(out, regions8, regions4)
