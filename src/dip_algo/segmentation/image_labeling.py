"""Connected component labeling and blob shape descriptors (port of ``ImageLabeling``).

License notes: the contour-tracing labeling (:func:`run_8way_labeling`, :func:`run_labeling`) is
derived from cvBlob (Cristóbal Carnero Liñán), LGPL-3.0-or-later. The union-find labeling, shape
descriptors and invariant moments are derived from the Fourier Image Processing and Analysis
Library 0.8 (M. Emre Celebi, ``basic_shape_desc.c`` and others), GPL-2.0-or-later.

Entry points (one group per driver case):

* :func:`run_8way_labeling` (``Run8WayLabeling``) and :func:`run_labeling`
  (``RunLabeling``) - contour-tracing 8-connected labeling taken from cvBlob. Both C
  functions are identical copies (only the blob struct and the label limit differ);
  they share one Numba kernel here.
* :func:`run_4way_labeling` (``Run4WayLabeling`` + ``FindNeighbor``) - 4-connected
  labeling by an iterative depth-first walk with "return points" (Numba).
* :func:`run_labeling_using_union_finding` and
  :func:`convert_label_image_to_binary_image` - union-find labeling (Fourier library).
* Basic shape descriptors and invariant moments of one label of a union-find label map:
  :func:`count_object_pixels`, :func:`calculate_object_area` (bit quads),
  :func:`calculate_aspect_ratio`, :func:`get_bounding_box`,
  :func:`calculate_object_centroid`, :func:`calculate_triangularity`,
  :func:`calculate_ellipticity`, :func:`calculate_ellipse_feature`,
  :func:`calculate_equivalent_diameter`, :func:`calculate_central_moment`,
  :func:`calculate_normalized_central_moment`,
  :func:`calculates_hu_rst_invariant_moment`,
  :func:`calculates_flusser_affine_invariant_moment`. The per-pixel sums are Numba
  loops; the closing formulas are evaluated in Python ``float`` (= C ``double``) in the
  C operation order with the same libm ``pow``/``sqrt``/``atan``.
* :func:`analyze_blobs` (``AnalyzeBlobs``) = :func:`run_labeling` +
  :func:`run_blob_analysis` (C ``float`` arithmetic kept in float32, ``powf``/``atanf``/
  ``sqrtf`` as in the reference build) + text/rectangle drawing with the same OpenCV
  calls as the original (``cvPutText`` Hershey duplex, scale ``(0.3f + 0.3f) * 0.5``,
  ``cvRectangle``) through cv2.

Blob tables are returned as NumPy structured arrays with the field names of the C
structs (``BLOB_INFO_8WAY_DTYPE``, ``BLOB_INFO_4WAY_DTYPE``, ``BLOB_INFO_DTYPE``) and the
length of the driver's stack arrays (``MAX_BLOB_LABEL*``), zero-initialized like the
driver's ``= {0, }``.

Original quirks reproduced on purpose (marked "Original quirk" in the code):

* Contour labeling: labels start at 2 (``label++`` before the first use); blob ``k`` is
  stored at ``blobs[k]`` for label ``k + 1``; traced background pixels are overwritten
  with ``MAX_BLOB_LABEL*`` in the label map; the function returns ``number of blobs + 1``
  and stops (returns ``MAX``) when the label counter reaches the limit, leaving the
  rest of the image unlabeled. ``maxX``/``maxY`` are one past the blob.
* The inner-contour tracer reads ``imageIn``/``imageOut`` without bounds checks and the
  raster fill reads ``imageOut(x - 1, y)``; both are reproduced with flat (row-wrapping)
  indexing. If a flat index leaves the buffer or a blob index is invalid (``l == 0``) the
  original has undefined behavior; this port raises ``ValueError`` (never seen on the
  golden inputs).
* 4-way labeling stores label ``L`` at ``blobs[L - 1]`` (the driver then draws
  ``blobs[1..N]``). More than ``MAX_BLOB_LABEL_4WAY`` components write past the driver's
  stack array (the original crashes); this port raises ``ValueError``. Difference from the
  original: with exactly ``MAX_BLOB_LABEL_4WAY`` (500) components the labeling itself is
  valid, but the original's driver then writes ``blobs[500]``, past its array, and crashes;
  this port returns the result.
* Union-find descriptors scan the whole image per label; ``CalculateAspectRatio`` and
  ``CalculateObjectCentroid`` assert (abort) for a label without pixels -> ``ValueError``.
* ``RunBlobAnalysis`` computes centroid and moments from ALL object pixels of the binary
  image inside the blob's bounding box (pixels of other blobs included).
* ``sprintf("%.2f")`` of a NaN prints ``-nan`` when the sign bit is set (glibc); the drawn
  texts reproduce that.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, NamedTuple

import cv2
import numpy as np
from numba import njit

from .._c import as_bgr, as_gray

F32 = np.float32
F64 = np.float64

OBJECT = 255
_PI_FOR_SHAPE = 3.14159265358979323846


@dataclass
class ImageLabelingConfig:
    """Parameters of ``ImageLabelingConfig.h``.

    Attributes:
        MAX_BLOB_LABEL_8WAY: Label limit of ``Run8WayLabeling`` (from code): the length of the
            driver's blob array, the value at which labeling stops, and the marker written into
            the label map for traced background pixels. Original fixed buffer size; verified
            against the original only at the default.
        MAX_BLOB_LABEL_4WAY: Length of the driver's ``BlobInfo4Way`` array for
            ``Run4WayLabeling`` (from code); more components than this crash the original
            (``ValueError`` here). Original fixed buffer size; verified against the original
            only at the default.
        MAX_BLOB_LABEL: Label limit of ``RunLabeling``/``AnalyzeBlobs`` (from code); same three
            roles as ``MAX_BLOB_LABEL_8WAY``. Original fixed buffer size; verified against the
            original only at the default.
    """

    MAX_BLOB_LABEL_8WAY: int = 500
    MAX_BLOB_LABEL_4WAY: int = 500
    MAX_BLOB_LABEL: int = 500


# ----------------------------------------------------------------- blob tables
BLOB_INFO_8WAY_DTYPE = np.dtype([
    ("label", np.int32), ("minX", np.int32), ("minY", np.int32), ("maxX", np.int32), ("maxY", np.int32),
    ("centerX", np.int32), ("centerY", np.int32), ("width", np.int32), ("height", np.int32),
    ("realArea", np.int32), ("IsUnnecessaryBlob", np.bool_), ("boxSize", np.int32)])

BLOB_INFO_4WAY_DTYPE = np.dtype([
    ("label", np.int32), ("minX", np.int32), ("minY", np.int32), ("maxX", np.int32), ("maxY", np.int32),
    ("centerX", np.int32), ("centerY", np.int32), ("width", np.int32), ("height", np.int32),
    ("realArea", np.int32)])

_GEOMETRY_MOMENT = np.dtype([(n, np.float32) for n in
                             ("m00", "m01", "m10", "m11", "m02", "m20", "m12", "m21", "m03", "m30")])
_ELLIPSE_FEATURE = np.dtype([(n, np.float32) for n in
                             ("majorAxisLen", "minorAxisLen", "aspectRatio", "eccentricity", "orientation")])
_HU_MOMENT = np.dtype([(f"phi{k}", np.float32) for k in range(1, 8)])
_FLUSSER_MOMENT = np.dtype([(f"I{k}", np.float32) for k in range(1, 5)])

BLOB_INFO_DTYPE = np.dtype([
    ("label", np.int32), ("minX", np.int32), ("minY", np.int32), ("maxX", np.int32), ("maxY", np.int32),
    ("centerX", np.int32), ("centerY", np.int32), ("width", np.int32), ("height", np.int32),
    ("realArea", np.int32), ("removeBlob", np.bool_), ("boxSize", np.int32),
    ("aspectRatio", np.float32), ("compactness", np.float32), ("centroidX", np.float32), ("centroidY", np.float32),
    ("centralMom", _GEOMETRY_MOMENT), ("triangularity", np.float64), ("ellipticity", np.float64),
    ("ellipseFeat", _ELLIPSE_FEATURE), ("equivalentDiameter", np.float32), ("normCentralMom", _GEOMETRY_MOMENT),
    ("huInvarMom", _HU_MOMENT), ("flusserAffineMom", _FLUSSER_MOMENT)])

# Column layout of the Numba work tables (same order as the C struct members).
_INT_FIELDS = ("label", "minX", "minY", "maxX", "maxY", "centerX", "centerY", "width", "height",
               "realArea", "removeBlob", "boxSize")
_I_LABEL, _I_MINX, _I_MINY, _I_MAXX, _I_MAXY, _I_CX, _I_CY, _I_W, _I_H, _I_AREA, _I_REMOVE, _I_BOX = range(12)
_FLOAT_FIELDS = (["aspectRatio", "compactness", "centroidX", "centroidY"]
                 + [("centralMom", n) for n in _GEOMETRY_MOMENT.names]
                 + [("ellipseFeat", n) for n in _ELLIPSE_FEATURE.names] + ["equivalentDiameter"]
                 + [("normCentralMom", n) for n in _GEOMETRY_MOMENT.names]
                 + [("huInvarMom", n) for n in _HU_MOMENT.names]
                 + [("flusserAffineMom", n) for n in _FLUSSER_MOMENT.names])
_F_AR, _F_COMPACT, _F_CX, _F_CY = 0, 1, 2, 3
_F_CM = 4        # centralMom m00, m01, m10, m11, m02, m20, m12, m21, m03, m30
_F_ELL = 14      # ellipseFeat majorAxisLen, minorAxisLen, aspectRatio, eccentricity, orientation
_F_EQD = 19
_F_NCM = 20      # normCentralMom
_F_HU = 30       # phi1..phi7
_F_FL = 37       # I1..I4
_N_FLOAT = 41
_M00, _M01, _M10, _M11, _M02, _M20, _M12, _M21, _M03, _M30 = range(10)


def blob_info_to_tables(blobs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split a ``BLOB_INFO_DTYPE`` table into (int32 (N, 12), float32 (N, 41), float64 (N, 2)).

    Columns follow the C struct member order (nested moment structs flattened); the
    float64 table holds ``triangularity`` and ``ellipticity``.

    Args:
        blobs: ``BLOB_INFO_DTYPE`` table.
    """
    ints = np.stack([blobs[n].astype(np.int32) for n in _INT_FIELDS], axis=1)
    floats = np.stack([blobs[f] if isinstance(f, str) else blobs[f[0]][f[1]] for f in _FLOAT_FIELDS], axis=1)
    doubles = np.stack([blobs["triangularity"], blobs["ellipticity"]], axis=1)
    return ints, floats.astype(np.float32), doubles.astype(np.float64)


def _tables_to_blob_info(ints, floats, doubles) -> np.ndarray:
    out = np.zeros(ints.shape[0], BLOB_INFO_DTYPE)
    for c, n in enumerate(_INT_FIELDS):
        out[n] = ints[:, c] != 0 if n == "removeBlob" else ints[:, c]
    for c, f in enumerate(_FLOAT_FIELDS):
        if isinstance(f, str):
            out[f] = floats[:, c]
        else:
            out[f[0]][f[1]] = floats[:, c]
    out["triangularity"] = doubles[:, 0]
    out["ellipticity"] = doubles[:, 1]
    return out


# ------------------------------------------------------- contour tracing (cvBlob)
# movesE / movesI of ImageLabelingConfig.h: [direction][i] = (dx, dy, new direction).
_MOVES_E = np.array([[[-1, -1, 3], [0, -1, 0], [1, -1, 0]],
                     [[1, -1, 0], [1, 0, 1], [1, 1, 1]],
                     [[1, 1, 1], [0, 1, 2], [-1, 1, 2]],
                     [[-1, 1, 2], [-1, 0, 3], [-1, -1, 3]]], np.int64)
_MOVES_I = np.array([[[1, -1, 3], [0, -1, 0], [-1, -1, 0]],
                     [[-1, -1, 0], [-1, 0, 1], [-1, 1, 1]],
                     [[-1, 1, 1], [0, 1, 2], [1, 1, 2]],
                     [[1, 1, 2], [1, 0, 3], [1, -1, 3]]], np.int64)

# Columns of the contour-labeling blob table: label, minX, minY, maxX, maxY, centerX, centerY, realArea.
_C_LABEL, _C_MINX, _C_MINY, _C_MAXX, _C_MAXY, _C_CX, _C_CY, _C_AREA = range(8)


@njit(cache=True)
def _k_contour_labeling(img, w, h, max_label, moves_e, moves_i):
    """``Run8WayLabeling`` / ``RunLabeling``. Returns (label, out, blobs, error)."""
    n = w * h
    out = np.zeros(n, np.uint32)  # unsigned int buffer memset to 0 by the driver
    blobs = np.zeros((max_label, 8), np.int64)
    label = 1
    for y in range(h):
        for x in range(w):
            p = x + y * w
            if img[p] == 0:
                continue
            labeled = out[p]
            # start of an external contour
            if out[p] == 0 and (y == 0 or img[p - w] == 0):
                if label == max_label:
                    return label, out, blobs, 0
                labeled = 1
                label += 1
                out[p] = label
                if y > 0:
                    out[p - w] = max_label
                b = label - 1
                blobs[b, _C_LABEL] = label - 1
                blobs[b, _C_MINX] = x
                blobs[b, _C_MINY] = y
                blobs[b, _C_MAXX] = x
                blobs[b, _C_MAXY] = y
                blobs[b, _C_AREA] = 1
                direction = 1
                xx = x
                yy = y
                contour_end = False
                while True:
                    for num_attempts in range(3):
                        found = False
                        i = 0 if num_attempts == 0 else 1
                        while i < 3:
                            nx = xx + moves_e[direction, i, 0]
                            ny = yy + moves_e[direction, i, 1]
                            if nx < w and nx >= 0 and ny < h and ny >= 0:
                                if img[nx + ny * w] != 0:
                                    found = True
                                    xx = nx
                                    yy = ny
                                    direction = moves_e[direction, i, 2]
                                    break
                                else:
                                    out[nx + ny * w] = max_label
                            i += 1
                        if not found:
                            direction = (direction + 1) % 4
                        else:
                            q = xx + yy * w
                            if out[q] != label:
                                out[q] = label
                                # Original quirk: "else if" - min and max are never both updated.
                                if xx < blobs[b, _C_MINX]:
                                    blobs[b, _C_MINX] = xx
                                elif xx > blobs[b, _C_MAXX]:
                                    blobs[b, _C_MAXX] = xx
                                if yy < blobs[b, _C_MINY]:
                                    blobs[b, _C_MINY] = yy
                                elif yy > blobs[b, _C_MAXY]:
                                    blobs[b, _C_MAXY] = yy
                                blobs[b, _C_AREA] += 1
                            break
                        # C: contourEnd is (re)assigned only after an unsuccessful attempt.
                        if xx == x and yy == y and direction == 1:
                            contour_end = True
                            blobs[b, _C_MAXX] += 1
                            blobs[b, _C_MAXY] += 1
                            blobs[b, _C_CX] = (blobs[b, _C_MINX] + blobs[b, _C_MAXX]) >> 1
                            blobs[b, _C_CY] = (blobs[b, _C_MINY] + blobs[b, _C_MAXY]) >> 1
                            break
                    if contour_end:
                        break
            # start of an internal contour
            if y + 1 < h and img[p + w] == 0 and out[p + w] == 0:
                labeled = 1
                if out[p] == 0:
                    # Original quirk: imageOut(x - 1, y) wraps to the previous row for x == 0.
                    if p - 1 < 0:
                        return label, out, blobs, 1
                    lab = out[p - 1]
                    out[p] = lab
                    if lab < 1 or lab > max_label:  # blobs[l - 1] outside the driver's array
                        return label, out, blobs, 2
                    blobs[lab - 1, _C_AREA] += 1
                else:
                    lab = out[p]
                out[p + w] = max_label
                direction = 3
                xx = x
                yy = y
                while True:
                    for num_attempts in range(3):
                        found = False
                        i = 0 if num_attempts == 0 else 1
                        while i < 3:
                            nx = xx + moves_i[direction, i, 0]
                            ny = yy + moves_i[direction, i, 1]
                            q = nx + ny * w  # Original quirk: no bounds check
                            if q < 0 or q >= n:
                                return label, out, blobs, 1
                            if img[q] != 0:
                                found = True
                                xx = nx
                                yy = ny
                                direction = moves_i[direction, i, 2]
                                break
                            else:
                                out[q] = max_label
                            i += 1
                        if not found:
                            direction = (direction + 1) % 4
                        else:
                            q = xx + yy * w
                            if out[q] == 0:
                                out[q] = lab
                                if lab < 1 or lab > max_label:
                                    return label, out, blobs, 2
                                blobs[lab - 1, _C_AREA] += 1
                            break
                    if xx == x and yy == y:
                        break
            if labeled == 0:
                if p - 1 < 0:
                    return label, out, blobs, 1
                lab = out[p - 1]
                out[p] = lab
                if lab < 1 or lab > max_label:
                    return label, out, blobs, 2
                blobs[lab - 1, _C_AREA] += 1
    return label, out, blobs, 0


def _contour_labeling(image, max_label):
    src = as_gray(image)
    if max_label < 2:
        raise ValueError(f"label limit must be >= 2, got {max_label}")
    h, w = src.shape
    label, out, blobs, err = _k_contour_labeling(src.ravel(), w, h, int(max_label), _MOVES_E, _MOVES_I)
    if err:
        raise ValueError("contour tracing left the label buffer or used an invalid blob index "
                         "(undefined behavior in the original)")
    return int(label), out.reshape(h, w), blobs


def run_8way_labeling(image: np.ndarray, config: ImageLabelingConfig | None = None
                      ) -> tuple[np.ndarray, np.ndarray, int]:
    """8-connected labeling by contour tracing (``Run8WayLabeling``, cvBlob algorithm).

    Every non-zero pixel is foreground. Labels start at 2; background pixels visited by
    the contour tracer are set to ``MAX_BLOB_LABEL_8WAY`` in the label map. Labeling
    stops when the label counter reaches ``MAX_BLOB_LABEL_8WAY``.

    Args:
        image: uint8 binary image (H, W).
        config: Label limit (``MAX_BLOB_LABEL_8WAY``).

    Returns:
        ``(labels, blobs, label)``: uint32 (H, W) label map, ``BLOB_INFO_8WAY_DTYPE`` table
        of length ``MAX_BLOB_LABEL_8WAY`` (blob of label ``k + 1`` at index ``k``; only
        ``label, minX, minY, maxX, maxY, centerX, centerY, realArea`` are set, ``maxX``/
        ``maxY`` one past the blob) and the C return value (number of blobs + 1).
    """
    cfg = config or ImageLabelingConfig()
    label, labels, tab = _contour_labeling(image, cfg.MAX_BLOB_LABEL_8WAY)
    blobs = np.zeros(cfg.MAX_BLOB_LABEL_8WAY, BLOB_INFO_8WAY_DTYPE)
    for c, n in enumerate(("label", "minX", "minY", "maxX", "maxY", "centerX", "centerY", "realArea")):
        blobs[n] = tab[:, c]
    return labels, blobs, label


def run_labeling(image: np.ndarray, config: ImageLabelingConfig | None = None
                 ) -> tuple[np.ndarray, np.ndarray, int]:
    """8-connected contour-tracing labeling into a ``BlobInfo`` table (``RunLabeling``).

    Same algorithm as :func:`run_8way_labeling` with the limit ``MAX_BLOB_LABEL``.

    Args:
        image: uint8 binary image (H, W), non-zero = foreground.
        config: Label limit (``MAX_BLOB_LABEL``).

    Returns:
        ``(labels, blobs, label)``: uint32 (H, W) label map, ``BLOB_INFO_DTYPE`` table of
        length ``MAX_BLOB_LABEL`` with the basic fields set (see :func:`run_8way_labeling`)
        and the C return value (number of blobs + 1).
    """
    cfg = config or ImageLabelingConfig()
    label, labels, tab = _contour_labeling(image, cfg.MAX_BLOB_LABEL)
    blobs = np.zeros(cfg.MAX_BLOB_LABEL, BLOB_INFO_DTYPE)
    for c, n in enumerate(("label", "minX", "minY", "maxX", "maxY", "centerX", "centerY", "realArea")):
        blobs[n] = tab[:, c]
    return labels, blobs, label


# ------------------------------------------------------------------ 4-way labeling
@njit(cache=True)
def _k_find_neighbor(data, ret, w, h, pos_x, pos_y):
    """``FindNeighbor``: depth-first walk over 4-neighbors marked -1 using return points.

    ``ret`` holds the return point of each visited pixel as a flat index. The original's
    ``visited`` flags are not needed: a pixel is marked visited exactly when its -1 is
    overwritten. The ``StartX/StartY/EndX/EndY`` extents of the original are never used by
    the caller and are not computed.
    """
    cx = pos_x
    cy = pos_y
    p = cy * w + cx
    ret[p] = p
    while True:
        p = cy * w + cx
        if cx != 0 and data[p - 1] == -1:
            data[p - 1] = data[p]
            ret[p - 1] = p
            cx -= 1
            continue
        if cx != w - 1 and data[p + 1] == -1:
            data[p + 1] = data[p]
            ret[p + 1] = p
            cx += 1
            continue
        if cy != 0 and data[p - w] == -1:
            data[p - w] = data[p]
            ret[p - w] = p
            cy -= 1
            continue
        if cy != h - 1 and data[p + w] == -1:
            data[p + w] = data[p]
            ret[p + w] = p
            cy += 1
            continue
        q = np.int64(ret[p])
        if q == p:
            break
        # one step back to the neighbor q
        if q == p - w:
            cy -= 1
        elif q == p + w:
            cy += 1
        elif q < p:
            cx -= 1
        else:
            cx += 1


@njit(cache=True)
def _k_4way_labeling(src, w, h, max_blobs):
    n = w * h
    ret = np.empty(n, np.int32)
    data = np.empty(n, np.int32)  # C int, as the original: the label count is not limited here
    for k in range(n):
        data[k] = 0 if src[k] == 0 else -1
    num = 0
    for y in range(h):
        for x in range(w):
            if data[y * w + x] == -1:
                num += 1
                data[y * w + x] = num
                _k_find_neighbor(data, ret, w, h, x, y)
    # blobs: label, minX, minY, maxX, maxY, centerX, centerY, width, height, realArea
    blobs = np.zeros((max_blobs, 10), np.int64)
    if num > max_blobs:
        return num, blobs
    if num != 0:
        first = np.zeros(num, np.bool_)
        for y in range(h):
            for x in range(w):
                idx = data[y * w + x]
                if idx > 0:
                    b = idx - 1
                    if not first[b]:
                        blobs[b, 1] = x
                        blobs[b, 2] = y
                        blobs[b, 3] = x
                        blobs[b, 4] = y
                        blobs[b, 7] = 0
                        blobs[b, 8] = 0
                        blobs[b, 5] = x
                        blobs[b, 6] = y
                        blobs[b, 9] = 1
                        blobs[b, 0] = idx
                        first[b] = True
                    else:
                        left = blobs[b, 1]
                        right = left + blobs[b, 7]
                        top = blobs[b, 2]
                        bottom = top + blobs[b, 8]
                        if left >= x:
                            left = x
                        if right <= x:
                            right = x + 1
                        if top >= y:
                            top = y
                        if bottom <= y:
                            bottom = y + 1
                        blobs[b, 1] = left
                        blobs[b, 2] = top
                        blobs[b, 3] = right
                        blobs[b, 4] = bottom
                        blobs[b, 7] = right - left
                        blobs[b, 8] = bottom - top
                        blobs[b, 5] = (left + right) >> 1
                        blobs[b, 6] = (top + bottom) >> 1
                        blobs[b, 9] += 1
                        blobs[b, 0] = idx
    return num, blobs


def run_4way_labeling(image: np.ndarray, config: ImageLabelingConfig | None = None
                      ) -> tuple[np.ndarray, int]:
    """4-connected labeling with bounding boxes (``Run4WayLabeling`` + ``FindNeighbor``).

    Components are numbered 1..N in raster order of their first pixel; component ``L``
    is stored at ``blobs[L - 1]``. Its box is ``minX``/``minY`` = first coordinates and
    ``maxX``/``maxY`` = last coordinate + 1 (single-pixel blobs keep ``max = min``,
    original update rule).

    Args:
        image: uint8 binary image (H, W), non-zero = foreground.
        config: ``MAX_BLOB_LABEL_4WAY`` = length of the returned table.

    Returns:
        ``(blobs, num)``: ``BLOB_INFO_4WAY_DTYPE`` table of length ``MAX_BLOB_LABEL_4WAY``
        and the number of components.

    Raises:
        ValueError: more than ``MAX_BLOB_LABEL_4WAY`` components (the original writes past
            the driver's stack array and crashes).
    """
    cfg = config or ImageLabelingConfig()
    src = as_gray(image)
    h, w = src.shape
    num, tab = _k_4way_labeling(src.ravel(), w, h, int(cfg.MAX_BLOB_LABEL_4WAY))
    if num > cfg.MAX_BLOB_LABEL_4WAY:
        raise ValueError(f"{num} 4-connected components exceed MAX_BLOB_LABEL_4WAY={cfg.MAX_BLOB_LABEL_4WAY} "
                         "(the original overflows the driver's blob array)")
    blobs = np.zeros(cfg.MAX_BLOB_LABEL_4WAY, BLOB_INFO_4WAY_DTYPE)
    for c, n in enumerate(BLOB_INFO_4WAY_DTYPE.names):
        blobs[n] = tab[:, c]
    return blobs, int(num)


# --------------------------------------------------------------- union finding
@njit(cache=True, inline="always")
def _find_union(current, neighbor, parent):
    while current != parent[current]:
        current = parent[current]
    while neighbor != parent[neighbor]:
        neighbor = parent[neighbor]
    if current > neighbor:
        parent[current] = neighbor
    else:
        parent[neighbor] = current


@njit(cache=True)
def _k_union_finding(src, w, h, connectivity):
    total = w * h
    parent = np.zeros(total, np.int64)  # calloc
    dst = np.empty(total, np.int32)
    index = 0
    if connectivity == 4:
        for i in range(h):
            for j in range(w):
                if src[index] == OBJECT:
                    parent[index] = index
                    if i != 0 and src[index - w] == OBJECT:
                        _find_union(index, index - w, parent)
                    if j != 0 and src[index - 1] == OBJECT:
                        _find_union(index, index - 1, parent)
                index += 1
    else:
        last_col = w - 1
        for i in range(h):
            for j in range(w):
                if src[index] == OBJECT:
                    parent[index] = index
                    if i != 0:
                        north = index - w
                        if src[north] == OBJECT:
                            _find_union(index, north, parent)
                        if j != 0 and src[north - 1] == OBJECT:
                            _find_union(index, north - 1, parent)
                        if j != last_col and src[north + 1] == OBJECT:
                            _find_union(index, north + 1, parent)
                    if j != 0 and src[index - 1] == OBJECT:
                        _find_union(index, index - 1, parent)
                index += 1
    current = 0
    for k in range(total):
        v = parent[k]
        if v == k:
            dst[k] = current
            parent[k] = current
            current += 1
        else:
            dst[k] = parent[v]
            parent[k] = parent[v]
    # Pixel 0 is a root with label 0 (like the background): shift object labels by one.
    if src[0] == OBJECT:
        for k in range(total):
            if src[k] == OBJECT:
                dst[k] += 1
        current += 1
    return dst, current - 1


def run_labeling_using_union_finding(image: np.ndarray, connectivity: Literal[4, 8] = 8
                                     ) -> tuple[np.ndarray, int]:
    """Union-find connected component labeling (``RunLabelingUsingUnionFinding``).

    Only pixels equal to 255 are objects. Labels 1..N are assigned in raster order of
    each component's first pixel; background is 0.

    Args:
        image: uint8 binary image (H, W).
        connectivity: 4 or 8 (the driver uses 8).

    Returns:
        ``(labels, blob_num)``: int32 (H, W) label map and the number of components.
    """
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")  # assert in the original
    src = as_gray(image)
    h, w = src.shape
    dst, num = _k_union_finding(src.ravel(), w, h, int(connectivity))
    return dst.reshape(h, w), int(num)


def convert_label_image_to_binary_image(labels: np.ndarray) -> np.ndarray:
    """Label map -> binary image (``ConvertLabelImageToBinaryImage``): label > 0 -> 255.

    Args:
        labels: int32 (H, W) label map.

    Returns:
        uint8 (H, W) image with 255 for positive labels, 0 elsewhere.
    """
    labels = _as_labels(labels)
    return np.where(labels > 0, np.uint8(OBJECT), np.uint8(0))


# ------------------------------------------------------- basic shape descriptors
def _as_labels(labels):
    labels = np.asarray(labels)
    if labels.dtype != np.int32 or labels.ndim != 2:
        raise ValueError(f"labels must be an int32 array of shape (H, W), got {labels.dtype} {labels.shape}")
    return np.ascontiguousarray(labels)


def _check(labels, label):
    if label <= 0:
        raise ValueError(f"label must be > 0, got {label}")  # assert(label > 0) in the original
    return _as_labels(labels)


class Box(NamedTuple):
    """``Box``: inclusive bounding box of a label."""
    min_row: int
    max_row: int
    min_col: int
    max_col: int


class EllipseFeatures(NamedTuple):
    """``EllipseFeatures`` (double)."""
    maj_axis_len: float
    min_axis_len: float
    aspect_ratio: float
    eccentricity: float
    orientation: float


class GeoMoment(NamedTuple):
    """``GeoMoment``: central (or normalized central) moments, ``mPQ`` = sum of
    ``(col - colBar)^P * (row - rowBar)^Q`` (``m00`` = pixel count; ``m01``, ``m10`` = 0)."""
    m00: float
    m01: float
    m10: float
    m11: float
    m02: float
    m20: float
    m12: float
    m21: float
    m03: float
    m30: float


class HuMoment(NamedTuple):
    """``HuMoment``: Hu's seven RST invariants."""
    phi1: float
    phi2: float
    phi3: float
    phi4: float
    phi5: float
    phi6: float
    phi7: float


class AffineMoment(NamedTuple):
    """``AffineMoment``: Flusser's four affine invariants."""
    I1: float
    I2: float
    I3: float
    I4: float


@njit(cache=True)
def _k_count(data, label):
    count = 0
    for k in range(data.size):
        count += data[k] == label
    return count


def count_object_pixels(labels: np.ndarray, label: int) -> int:
    """Number of pixels with value ``label`` (``CountObjectPixels``).

    Args:
        labels: int32 (H, W) label map.
        label: Label (> 0).

    Returns:
        Pixel count.
    """
    data = _check(labels, label)
    return int(_k_count(data.ravel(), int(label)))


_AREA_LUT = np.array([0, 2, 2, 4, 2, 4, 6, 7, 2, 6, 4, 7, 4, 7, 7, 8], np.int64)


@njit(cache=True)
def _k_area(data, w, h, label, lut):
    area = 0
    for i in range(h):
        hl = 0 if i == h - 1 else 1
        for j in range(w):
            wl = 0 if j == w - 1 else 1
            offset = 0
            for iw in range(hl + 1):
                for jw in range(wl + 1):
                    # weights[2][2] = {{1, 4}, {2, 8}}
                    wt = (1 if jw == 0 else 4) if iw == 0 else (2 if jw == 0 else 8)
                    offset += wt * (data[(i + iw) * w + (j + jw)] == label)
            area += lut[offset]
    return area


def calculate_object_area(labels: np.ndarray, label: int) -> np.float32:
    """Bit-quad area estimate of a label (``CalculateObjectArea``), ``area / 8.0f``.

    Args:
        labels: int32 (H, W) label map.
        label: Label (> 0).

    Returns:
        float32 area.
    """
    data = _check(labels, label)
    h, w = data.shape
    return F32(F32(_k_area(data.ravel(), w, h, int(label), _AREA_LUT)) / F32(8.0))


@njit(cache=True)
def _k_box(data, w, h, label):
    min_row = 2147483647
    max_row = 0
    min_col = 2147483647
    max_col = 0
    for i in range(h):
        for j in range(w):
            if data[i * w + j] == label:
                if i < min_row:
                    min_row = i
                if max_row < i:
                    max_row = i
                if j < min_col:
                    min_col = j
                if max_col < j:
                    max_col = j
    return min_row, max_row, min_col, max_col


def get_bounding_box(labels: np.ndarray, label: int) -> Box | None:
    """Inclusive bounding box of a label (``GetBoundingBox``), None if the label is absent.

    Args:
        labels: int32 (H, W) label map.
        label: Label (> 0).

    Returns:
        :class:`Box` or None.
    """
    data = _check(labels, label)
    h, w = data.shape
    box = _k_box(data.ravel(), w, h, int(label))
    if box[0] == 2147483647:
        return None
    return Box(*(int(v) for v in box))


def calculate_aspect_ratio(labels: np.ndarray, label: int) -> np.float32:
    """Bounding-box width / height of a label (``CalculateAspectRatio``), float32.

    Args:
        labels: int32 (H, W) label map.
        label: Label (> 0).

    Returns:
        float32 aspect ratio.

    Raises:
        ValueError: label absent (the original asserts).
    """
    box = get_bounding_box(labels, label)
    if box is None:
        raise ValueError(f"no object pixel with label {label}")
    return F32(F32(box.max_col - box.min_col + 1) / F32(box.max_row - box.min_row + 1))


@njit(cache=True)
def _k_centroid(data, w, h, label):
    row = 0.0
    col = 0.0
    cnt = 0
    for i in range(h):
        for j in range(w):
            if data[i * w + j] == label:
                row += i
                col += j
                cnt += 1
    return row, col, cnt


def calculate_object_centroid(labels: np.ndarray, label: int) -> tuple[float, float]:
    """Center of mass of a label (``CalculateObjectCentroid``).

    Args:
        labels: int32 (H, W) label map.
        label: Label (> 0).

    Returns:
        ``(row, col)`` (double).

    Raises:
        ValueError: label absent (the original asserts).
    """
    data = _check(labels, label)
    h, w = data.shape
    row, col, cnt = _k_centroid(data.ravel(), w, h, int(label))
    if cnt == 0:
        raise ValueError(f"no object pixel with label {label}")
    return row / float(cnt), col / float(cnt)


@njit(cache=True)
def _k_central_moments(data, w, h, label):
    """``CALC_CENTRAL_MOMENTS_UP_TO_THIRD_ORDER`` (the second-order macro gives the same
    m00/m02/m11/m20 sums). Returns m[10] in GeoMoment order."""
    m = np.zeros(10)
    i_bar = 0.0
    j_bar = 0.0
    cnt = 0
    for i in range(h):
        for j in range(w):
            if data[i * w + j] == label:
                i_bar += i
                j_bar += j
                cnt += 1
    m[_M00] = cnt
    i_bar /= m[_M00]
    j_bar /= m[_M00]
    for i in range(h):
        i_dist = i - i_bar
        i_sq = i_dist * i_dist
        for j in range(w):
            if data[i * w + j] == label:
                j_dist = j - j_bar
                j_sq = j_dist * j_dist
                m[_M02] += i_sq
                m[_M03] += i_sq * i_dist
                m[_M11] += i_dist * j_dist
                m[_M12] += i_sq * j_dist
                m[_M21] += j_sq * i_dist
                m[_M20] += j_sq
                m[_M30] += j_sq * j_dist
    return m


def _moments(labels, label):
    data = _check(labels, label)
    h, w = data.shape
    with np.errstate(all="ignore"):
        return _k_central_moments(data.ravel(), w, h, int(label))


def _div(a, b):
    """C double division (inf/nan instead of ZeroDivisionError)."""
    with np.errstate(all="ignore"):
        return float(F64(a) / F64(b))


def calculate_triangularity(labels: np.ndarray, label: int) -> float:
    """Rosin's moment-based triangularity of a label (``CalculateTriangularity``).

    ``I1 = (mu20 * mu02 - mu11^2) / mu00^4``; result ``I1 / (1/108)`` or its inverse,
    whichever is <= 1.

    Args:
        labels: int32 (H, W) label map.
        label: Label (> 0).

    Returns:
        Triangularity (double).
    """
    m = _moments(labels, label)
    i1 = _div(m[_M20] * m[_M02] - m[_M11] * m[_M11], math.pow(m[_M00], 4.0))
    ref = 1 / 108.0
    return i1 / ref if i1 <= ref else _div(ref, i1)


def calculate_ellipticity(labels: np.ndarray, label: int) -> float:
    """Rosin's moment-based ellipticity of a label (``CalculateEllipticity``).

    Same ``I1`` as :func:`calculate_triangularity`, compared with ``1 / (16 pi^2)``.

    Args:
        labels: int32 (H, W) label map.
        label: Label (> 0).

    Returns:
        Ellipticity (double).
    """
    m = _moments(labels, label)
    i1 = _div(m[_M20] * m[_M02] - m[_M11] * m[_M11], math.pow(m[_M00], 4.0))
    ref = 1.0 / (16.0 * _PI_FOR_SHAPE * _PI_FOR_SHAPE)
    return i1 / ref if i1 <= ref else _div(ref, i1)


def calculate_ellipse_feature(labels: np.ndarray, label: int) -> EllipseFeatures:
    """Ellipse with the same second moments as a label (``CalculateEllipseFeature``).

    Uses ``mu20/mu00 + 1/12``, ``mu02/mu00 + 1/12`` and ``-mu11/mu00``; axis lengths
    ``2 sqrt(2) sqrt(mu02 + mu20 +- common)``, orientation ``atan(numer/denom)`` (0 when
    either is below ``DBL_EPSILON``).

    Args:
        labels: int32 (H, W) label map.
        label: Label (> 0).

    Returns:
        :class:`EllipseFeatures` (double).
    """
    cm = _moments(labels, label)
    with np.errstate(all="ignore"):
        m00 = F64(cm[_M00])
        m20 = cm[_M20] / m00 + 1 / 12.0
        m02 = cm[_M02] / m00 + 1 / 12.0
        m11 = -cm[_M11] / m00
        common = np.sqrt((m02 - m20) * (m02 - m20) + 4 * m11 * m11)
        maj = 2 * math.sqrt(2.0) * np.sqrt(m02 + m20 + common)
        mnr = 2 * math.sqrt(2.0) * np.sqrt(m02 + m20 - common)
        aspect = maj / mnr
        ecc = common / (m02 + m20)
        if m02 > m20:
            numer = m02 - m20 + common
            denom = 2 * m11
        else:
            numer = 2 * m11
            denom = m20 - m02 + common
        eps = np.finfo(np.float64).eps
        orient = 0.0 if (abs(numer) < eps or abs(denom) < eps) else math.atan(numer / denom)
    return EllipseFeatures(float(maj), float(mnr), float(aspect), float(ecc), float(orient))


def calculate_equivalent_diameter(labels: np.ndarray, label: int) -> float:
    """Diameter of the circle with the label's pixel count (``CalculateEquivalentDiameter``).

    Args:
        labels: int32 (H, W) label map.
        label: Label (> 0).

    Returns:
        ``sqrt(4.0 * count / pi)`` (double).
    """
    return math.sqrt(4.0 * count_object_pixels(labels, label) / _PI_FOR_SHAPE)


def calculate_central_moment(labels: np.ndarray, label: int) -> GeoMoment:
    """Central moments up to third order of a label (``CalculateCentralMoment``).

    Args:
        labels: int32 (H, W) label map.
        label: Label (> 0).

    Returns:
        :class:`GeoMoment` (double), ``m00`` = pixel count.
    """
    return GeoMoment(*(float(v) for v in _moments(labels, label)))


def _normalized(m):
    with np.errstate(all="ignore"):
        m = m.copy()
        area_sqrt = m[_M00] * m[_M00]
        area_sqrt_p5 = area_sqrt * np.sqrt(m[_M00])
        for c in (_M11, _M20, _M02):
            m[c] /= area_sqrt
        for c in (_M21, _M12, _M30, _M03):
            m[c] /= area_sqrt_p5
    return m


def calculate_normalized_central_moment(labels: np.ndarray, label: int) -> GeoMoment:
    """Scale-normalized central moments (``CalculateNormalizedCentralMoment``).

    Second order divided by ``m00^2``, third order by ``m00^2 * sqrt(m00)``.

    Args:
        labels: int32 (H, W) label map.
        label: Label (> 0).

    Returns:
        :class:`GeoMoment` (double).
    """
    return GeoMoment(*(float(v) for v in _normalized(_moments(labels, label))))


def _sq(x):
    return x * x


def _cu(x):
    return x * x * x


def _hu(n, sq, k3, k4):
    """Hu invariants from normalized central moments ``n`` (expressions as in the C source)."""
    m11, m02, m20, m12, m21, m03, m30 = n[_M11], n[_M02], n[_M20], n[_M12], n[_M21], n[_M03], n[_M30]
    p1 = m20 + m02
    p2 = sq(m20 - m02) + k4 * sq(m11)
    p3 = sq(m30 - k3 * m12) + sq(k3 * m21 - m03)
    p4 = sq(m30 + m12) + sq(m21 + m03)
    p5 = ((m30 - k3 * m12) * (m30 + m12) * (sq(m30 + m12) - k3 * sq(m21 + m03)) + (k3 * m21 - m03)
          * (m21 + m03) * (k3 * sq(m30 + m12) - sq(m21 + m03)))
    p6 = (m20 - m02) * (sq(m30 + m12) - sq(m21 + m03)) + k4 * m11 * (m30 + m12) * (m21 + m03)
    p7 = ((k3 * m21 - m03) * (m30 + m12) * (sq(m30 + m12) - k3 * sq(m21 + m03))
          + (k3 * m12 - m30) * (m21 + m03) * (k3 * sq(m12 + m30) - sq(m21 + m03)))
    return p1, p2, p3, p4, p5, p6, p7


def _flusser_numerators(c, sq, cu, k):
    """Numerators of Flusser's I1..I4 (``k(v)`` = integer literal v in the moment type)."""
    m00, m11, m02, m20, m12, m21, m03, m30 = c[_M00], c[_M11], c[_M02], c[_M20], c[_M12], c[_M21], c[_M03], c[_M30]
    n1 = m20 * m02 - sq(m11)
    n2 = (sq(m30 * m03) - k(6) * m30 * m21 * m12 * m03 + k(4) * m30 * cu(m12) + k(4) * m03 * cu(m21)
          - k(3) * sq(m21 * m12))
    n3 = m20 * (m21 * m03 - sq(m12)) - m11 * (m30 * m03 - m21 * m12) + m02 * (m30 * m12 - sq(m21))
    n4 = (cu(m20) * sq(m03) - k(6) * sq(m20) * m03 * (m11 * m12 + m02 * m21)
          + k(9) * sq(m20 * m12) * m02 + k(12) * m20 * sq(m11) * m21 * m03
          + k(6) * m20 * m11 * m02 * (m30 * m03 - k(3) * m21 * m12) - k(8) * cu(m11) * m30 * m03 - k(3) * m20 * sq(m02)
          * (k(2) * m30 * m12 - k(3) * sq(m21)) + k(6) * m11 * m02 * m30 * (k(2) * m11 * m12 - m02 * m21)
          + cu(m02) * sq(m30))
    return m00, n1, n2, n3, n4


def calculates_hu_rst_invariant_moment(labels: np.ndarray, label: int) -> HuMoment:
    """Hu's seven rotation/scale/translation invariant moments (``CalculatesHuRSTInvariantMoment``).

    Args:
        labels: int32 (H, W) label map.
        label: Label (> 0).

    Returns:
        :class:`HuMoment` (double).
    """
    n = _normalized(_moments(labels, label))
    with np.errstate(all="ignore"):
        return HuMoment(*(float(v) for v in _hu(n.astype(np.float64), _sq, 3.0, 4.0)))


def calculates_flusser_affine_invariant_moment(labels: np.ndarray, label: int) -> AffineMoment:
    """Flusser's four affine invariant moments (``CalculatesFlusserAffineInvariantMoment``).

    ``I1..I4`` divided by ``mu00^4``, ``mu00^10``, ``mu00^7`` and ``mu00^11`` (``pow``).

    Args:
        labels: int32 (H, W) label map.
        label: Label (> 0).

    Returns:
        :class:`AffineMoment` (double).
    """
    c = _moments(labels, label)
    with np.errstate(all="ignore"):
        m00, n1, n2, n3, n4 = _flusser_numerators(c.astype(np.float64), _sq, _cu, F64)
        return AffineMoment(float(n1 / F64(math.pow(m00, 4.0))), float(n2 / F64(math.pow(m00, 10.0))),
                            float(n3 / F64(math.pow(m00, 7.0))), float(n4 / F64(math.pow(m00, 11.0))))


# ------------------------------------------------------------------ blob analysis
@njit(cache=True, inline="always")
def _sq32(x):
    return F32(x * x)


@njit(cache=True, inline="always")
def _cu32(x):
    return F32(F32(x * x) * x)


@njit(cache=True, error_model="numpy")
def _k_blob_analysis(binimg, width, ints, fl, db, blob_num):
    """``RunBlobAnalysis`` in C ``float`` (every intermediate rounded to float32)."""
    i1_triangle = F32(0.009259259)
    i1_unit_circle = F32(0.0063325735)
    root2double = F32(2.8284271247)
    pi_div_quard = F32(1.2732395)
    k0 = F32(0.0)
    k2 = F32(2.0)
    k3 = F32(3.0)
    k4 = F32(4.0)
    k6 = F32(6.0)
    k8 = F32(8.0)
    k9 = F32(9.0)
    k12 = F32(12.0)
    flt_eps = F32(1.1920928955078125e-07)
    for k in range(1, blob_num + 1):
        if ints[k, _I_LABEL] <= 0 or ints[k, _I_LABEL] > blob_num:
            ints[k, _I_REMOVE] = 1
            continue
        min_x = ints[k, _I_MINX]
        max_x = ints[k, _I_MAXX]
        min_y = ints[k, _I_MINY]
        max_y = ints[k, _I_MAXY]
        bw = max_x - min_x
        bh = max_y - min_y
        ints[k, _I_W] = bw
        ints[k, _I_H] = bh
        ints[k, _I_BOX] = bw * bh
        fl[k, _F_AR] = F32(F32(bw) / F32(bh))
        fl[k, _F_COMPACT] = F32(F32(ints[k, _I_AREA]) / F32(bw * bh))
        fl[k, _F_EQD] = F32(math.sqrt(F32(F32(ints[k, _I_AREA]) * pi_div_quard)))

        cx = fl[k, _F_CX]
        cy = fl[k, _F_CY]
        cnt = 0
        for i in range(min_y, max_y):
            for j in range(min_x, max_x):
                if binimg[i * width + j] == OBJECT:
                    cx = F32(cx + F32(j))
                    cy = F32(cy + F32(i))
                    cnt += 1
        # assert(pixelCnt != 0): the blob's own start pixel lies inside its box.
        cx = F32(cx / F32(cnt))
        cy = F32(cy / F32(cnt))
        fl[k, _F_CX] = cx
        fl[k, _F_CY] = cy

        cm = _F_CM
        fl[k, cm + _M00] = F32(cnt)
        m02 = fl[k, cm + _M02]
        m11 = fl[k, cm + _M11]
        m20 = fl[k, cm + _M20]
        m03 = fl[k, cm + _M03]
        m12 = fl[k, cm + _M12]
        m21 = fl[k, cm + _M21]
        m30 = fl[k, cm + _M30]
        for i in range(min_y, max_y):
            dy = F32(F32(i) - cy)
            dysq = F32(dy * dy)
            for j in range(min_x, max_x):
                if binimg[i * width + j] == OBJECT:
                    dx = F32(F32(j) - cx)
                    dxsq = F32(dx * dx)
                    m02 = F32(m02 + dysq)
                    m11 = F32(m11 + F32(dy * dx))
                    m20 = F32(m20 + dxsq)
                    m03 = F32(m03 + F32(dysq * dy))
                    m12 = F32(m12 + F32(dysq * dx))
                    m21 = F32(m21 + F32(dxsq * dy))
                    m30 = F32(m30 + F32(dxsq * dx))
        m00 = fl[k, cm + _M00]
        fl[k, cm + _M02] = m02
        fl[k, cm + _M11] = m11
        fl[k, cm + _M20] = m20
        fl[k, cm + _M03] = m03
        fl[k, cm + _M12] = m12
        fl[k, cm + _M21] = m21
        fl[k, cm + _M30] = m30

        # pow(float, 4.0f) is powf in the reference build.
        i1_object = F32(F32(F32(m20 * m02) - F32(m11 * m11)) / F32(math.pow(m00, F32(4.0))))
        if i1_object <= i1_triangle:
            db[k, 0] = F64(i1_object) / F64(i1_triangle)
        else:
            db[k, 0] = F64(i1_triangle) / F64(i1_object)
        if i1_object <= i1_unit_circle:
            db[k, 1] = F64(i1_object) / F64(i1_unit_circle)
        else:
            db[k, 1] = F64(i1_unit_circle) / F64(i1_object)

        c12 = F32(0.08333)
        e20 = F32(F32(m20 / m00) + c12)
        e02 = F32(F32(m02 / m00) + c12)
        e11 = F32(-m11 / m00)
        common = F32(math.sqrt(F32(F32(F32(e02 - e20) * F32(e02 - e20)) + F32(F32(k4 * e11) * e11))))
        maj = F32(root2double * F32(math.sqrt(F32(F32(e02 + e20) + common))))
        mnr = F32(root2double * F32(math.sqrt(F32(F32(e02 + e20) - common))))
        fl[k, _F_ELL + 0] = maj
        fl[k, _F_ELL + 1] = mnr
        fl[k, _F_ELL + 2] = F32(maj / mnr)
        fl[k, _F_ELL + 3] = F32(common / F32(e02 + e20))
        if e02 > e20:
            numer = F32(F32(e02 - e20) + common)
            denom = F32(k2 * e11)
        else:
            numer = F32(k2 * e11)
            denom = F32(F32(e20 - e02) + common)
        if abs(numer) < flt_eps or abs(denom) < flt_eps:
            fl[k, _F_ELL + 4] = k0
        else:
            fl[k, _F_ELL + 4] = F32(math.atan(F32(numer / denom)))  # atanf

        fl[k, cm + _M01] = k0
        fl[k, cm + _M10] = k0
        area_sq = F32(m00 * m00)
        area_sq_p5 = F32(area_sq * F32(math.sqrt(m00)))
        n11 = F32(m11 / area_sq)
        n20 = F32(m20 / area_sq)
        n02 = F32(m02 / area_sq)
        n21 = F32(m21 / area_sq_p5)
        n12 = F32(m12 / area_sq_p5)
        n30 = F32(m30 / area_sq_p5)
        n03 = F32(m03 / area_sq_p5)
        ncm = _F_NCM
        fl[k, ncm + _M11] = n11
        fl[k, ncm + _M20] = n20
        fl[k, ncm + _M02] = n02
        fl[k, ncm + _M21] = n21
        fl[k, ncm + _M12] = n12
        fl[k, ncm + _M30] = n30
        fl[k, ncm + _M03] = n03

        # Hu invariants (expressions exactly as in the C source, all float).
        a = F32(n30 + n12)
        b = F32(n21 + n03)
        fl[k, _F_HU + 0] = F32(n20 + n02)
        fl[k, _F_HU + 1] = F32(_sq32(F32(n20 - n02)) + F32(k4 * _sq32(n11)))
        fl[k, _F_HU + 2] = F32(_sq32(F32(n30 - F32(k3 * n12))) + _sq32(F32(F32(k3 * n21) - n03)))
        fl[k, _F_HU + 3] = F32(_sq32(a) + _sq32(b))
        t1 = F32(F32(F32(n30 - F32(k3 * n12)) * a) * F32(_sq32(a) - F32(k3 * _sq32(b))))
        t2 = F32(F32(F32(F32(k3 * n21) - n03) * b) * F32(F32(k3 * _sq32(a)) - _sq32(b)))
        fl[k, _F_HU + 4] = F32(t1 + t2)
        t1 = F32(F32(n20 - n02) * F32(_sq32(a) - _sq32(b)))
        t2 = F32(F32(F32(F32(k4 * n11) * a)) * b)
        fl[k, _F_HU + 5] = F32(t1 + t2)
        t1 = F32(F32(F32(F32(k3 * n21) - n03) * a) * F32(_sq32(a) - F32(k3 * _sq32(b))))
        a2 = F32(n12 + n30)
        t2 = F32(F32(F32(F32(k3 * n12) - n30) * b) * F32(F32(k3 * _sq32(a2)) - _sq32(b)))
        fl[k, _F_HU + 6] = F32(t1 + t2)

        # Flusser affine invariants (float, powf).
        fl[k, _F_FL + 0] = F32(F32(F32(m20 * m02) - _sq32(m11)) / F32(math.pow(m00, F32(4.0))))
        num = F32(_sq32(F32(m30 * m03)) - F32(F32(F32(F32(k6 * m30) * m21) * m12) * m03))
        num = F32(num + F32(F32(k4 * m30) * _cu32(m12)))
        num = F32(num + F32(F32(k4 * m03) * _cu32(m21)))
        num = F32(num - F32(k3 * _sq32(F32(m21 * m12))))
        fl[k, _F_FL + 1] = F32(num / F32(math.pow(m00, F32(10.0))))
        num = F32(m20 * F32(F32(m21 * m03) - _sq32(m12)))
        num = F32(num - F32(m11 * F32(F32(m30 * m03) - F32(m21 * m12))))
        num = F32(num + F32(m02 * F32(F32(m30 * m12) - _sq32(m21))))
        fl[k, _F_FL + 2] = F32(num / F32(math.pow(m00, F32(7.0))))
        num = F32(_cu32(m20) * _sq32(m03))
        num = F32(num - F32(F32(F32(k6 * _sq32(m20)) * m03) * F32(F32(m11 * m12) + F32(m02 * m21))))
        num = F32(num + F32(F32(k9 * _sq32(F32(m20 * m12))) * m02))
        num = F32(num + F32(F32(F32(F32(k12 * m20) * _sq32(m11)) * m21) * m03))
        num = F32(num + F32(F32(F32(F32(k6 * m20) * m11) * m02) * F32(F32(m30 * m03) - F32(F32(k3 * m21) * m12))))
        num = F32(num - F32(F32(F32(k8 * _cu32(m11)) * m30) * m03))
        num = F32(num - F32(F32(F32(k3 * m20) * _sq32(m02)) * F32(F32(F32(k2 * m30) * m12) - F32(k3 * _sq32(m21)))))
        num = F32(num + F32(F32(F32(F32(k6 * m11) * m02) * m30) * F32(F32(F32(k2 * m11) * m12) - F32(m02 * m21))))
        num = F32(num + F32(_cu32(m02) * _sq32(m30)))
        fl[k, _F_FL + 3] = F32(num / F32(math.pow(m00, F32(11.0))))


def run_blob_analysis(gray_image: np.ndarray, gray_bin_image: np.ndarray, blobs: np.ndarray,
                      blob_num: int) -> np.ndarray:
    """Shape features of blobs 1..``blob_num`` (``RunBlobAnalysis``), C ``float`` arithmetic.

    For each blob: width/height (``max - min``), box size, aspect ratio, compactness,
    equivalent diameter, centroid and central moments up to third order of all 255-pixels
    of ``gray_bin_image`` inside the box, triangularity/ellipticity (double), ellipse
    features, normalized central moments, Hu and Flusser invariants. Blobs whose ``label``
    is not in 1..``blob_num`` get ``removeBlob = True``.

    Args:
        gray_image: uint8 (H, W) gray image (unused by the original, kept for the signature).
        gray_bin_image: uint8 (H, W) binary image the blobs were labeled from.
        blobs: ``BLOB_INFO_DTYPE`` table from :func:`run_labeling` (not modified).
        blob_num: Number of blobs (C return value of ``RunLabeling`` minus 1).

    Returns:
        Updated copy of ``blobs``.
    """
    as_gray(gray_image, "gray_image")
    binimg = as_gray(gray_bin_image, "gray_bin_image")
    blobs = np.asarray(blobs)
    if blobs.dtype != BLOB_INFO_DTYPE or blobs.ndim != 1 or not 0 <= blob_num < blobs.shape[0]:
        raise ValueError("blobs must be a BLOB_INFO_DTYPE table longer than blob_num")
    ints, fl, db = blob_info_to_tables(blobs)
    ints = ints.astype(np.int64)
    _k_blob_analysis(binimg.ravel(), binimg.shape[1], ints, fl, db, int(blob_num))
    return _tables_to_blob_info(ints, fl, db)


def _cfmt(spec: str, value) -> str:
    """C ``sprintf`` of one float/double with ``spec`` (glibc prints ``-nan`` for a NaN
    with the sign bit set; Python always prints ``nan``)."""
    v = float(value)
    if math.isnan(v):
        return "-nan" if math.copysign(1.0, v) < 0 else "nan"
    return spec % v


# cvInitFont(&font, CV_FONT_HERSHEY_DUPLEX, 0.3f, 0.3f, 0.3f, 1); cvPutText uses (hscale + vscale) * 0.5.
_FONT_SCALE = (float(F32(0.3)) + float(F32(0.3))) * 0.5


def analyze_blobs(color_image: np.ndarray, color_copy_image: np.ndarray, gray_image: np.ndarray,
                  gray_bin_image: np.ndarray, config: ImageLabelingConfig | None = None
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Label, analyze and annotate blobs (``AnalyzeBlobs``).

    :func:`run_labeling` + :func:`run_blob_analysis`; blobs with ``realArea`` outside
    [8, 1600] are marked removed, the others get their box (green) and feature texts
    (Hershey duplex, red/magenta) drawn: basic and ellipse features on ``color_image``,
    Hu and Flusser moments on ``color_copy_image``.

    Args:
        color_image: uint8 (H, W, 3) BGR image for the basic/ellipse features.
        color_copy_image: uint8 (H, W, 3) BGR image for the moment invariants (the driver
            passes a second copy of the same frame).
        gray_image: uint8 (H, W) gray image (unused by the analysis).
        gray_bin_image: uint8 (H, W) binary image (255 = object) to label.
        config: Label limit (``MAX_BLOB_LABEL``).

    Returns:
        ``(color_out, color_copy_out, labels, blobs)``: the two annotated images (new
        arrays), the uint32 label map and the ``BLOB_INFO_DTYPE`` table.
    """
    color = as_bgr(color_image, "color_image").copy()
    color_copy = as_bgr(color_copy_image, "color_copy_image").copy()
    gray = as_gray(gray_image, "gray_image")
    binimg = as_gray(gray_bin_image, "gray_bin_image")
    if not (color.shape[:2] == color_copy.shape[:2] == gray.shape == binimg.shape):
        raise ValueError("all images must have the same size")
    labels, blobs, blob_num = run_labeling(binimg, config)
    blob_num -= 1
    blobs = run_blob_analysis(gray, binimg, blobs, blob_num)

    min_area = 8
    max_area = min_area * 200
    # scalingFactor = 1: cvRound(v * 1.0) == v for the int coordinates and
    # cvRound((float)8 / 1.0f) == 8, cvRound(1600.0f / 1.0f) == 1600.
    xo = 8
    yo = 8
    font = cv2.FONT_HERSHEY_DUPLEX
    red = (0, 0, 255, 0)
    magenta = (255, 0, 255, 0)
    green = (0, 255, 0, 0)

    # Blobs already removed by run_blob_analysis are skipped; the remaining ones with
    # realArea outside [8, 1600] are marked removed; the others are drawn in index order.
    ks = np.arange(1, blob_num + 1)
    keep = ~blobs["removeBlob"][ks]
    ks = ks[keep]
    area = blobs["realArea"][ks]
    out_of_range = (area < min_area) | (area > max_area)
    blobs["removeBlob"][ks[out_of_range]] = True
    sel = blobs[ks[~out_of_range]]
    ef = sel["ellipseFeat"]
    hu = sel["huInvarMom"]
    fm = sel["flusserAffineMom"]
    cols = [sel[n].tolist() for n in ("minX", "minY", "maxX", "maxY", "boxSize", "realArea", "aspectRatio",
                                       "compactness", "triangularity", "ellipticity", "equivalentDiameter")]
    cols += [ef[n].tolist() for n in _ELLIPSE_FEATURE.names]
    cols += [hu[n].tolist() for n in ("phi7", "phi6", "phi5", "phi4", "phi3", "phi2", "phi1")]
    cols += [fm[n].tolist() for n in ("I4", "I3", "I2", "I1")]
    for (x0, y0, x1, y1, box, real, ar, comp, tri, ell, eqd, maj, mnr, ear, ecc, ori, *moms) in zip(*cols):
        x = x0 - xo
        f2 = [_cfmt("%.2f", v) for v in (ar, comp, tri, ell, eqd, maj, mnr, ear, ecc, ori)]
        texts = ["A(" + f2[0] + ")", "C(" + f2[1] + ")", "B(%d)" % box, "R(%d)" % real, "T(" + f2[2] + ")",
                 "E(" + f2[3] + ")", "D(" + f2[4] + ")", "L(" + f2[5] + ") S(" + f2[6] + ")",
                 "A(" + f2[7] + ") E(" + f2[8] + ")", "O(" + f2[9] + ")"]
        for r, t in enumerate(texts, start=1):
            cv2.putText(color, t, (x, y0 - yo * r), font, _FONT_SCALE, red if r <= 7 else magenta, 1, cv2.LINE_8, False)
        cv2.rectangle(color, (x0, y0), (x1, y1), green, 1, cv2.LINE_8, 0)

        # P7..P1 then I4..I1, from the box top upwards.
        names = ("P7", "P6", "P5", "P4", "P3", "P2", "P1", "I4", "I3", "I2", "I1")
        for r, (n, v) in enumerate(zip(names, moms), start=1):
            cv2.putText(color_copy, n + "(" + _cfmt("%.6f", v) + ")", (x, y0 - yo * r), font, _FONT_SCALE,
                        red if r <= 7 else magenta, 1, cv2.LINE_8, False)
        cv2.rectangle(color_copy, (x0, y0), (x1, y1), green, 1, cv2.LINE_8, 0)
    return color, color_copy, labels, blobs
