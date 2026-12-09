"""Kalman prediction of blob centers (port of ``BlobCenterPrediction``).

License notes: the labeling step uses :func:`dip_algo.segmentation.image_labeling.run_8way_labeling`, which is
derived from cvBlob (Cristóbal Carnero Liñán), LGPL-3.0-or-later.

Entry point: :func:`predict_blob_center_using_kalman` (``PredictBlobCenterUsingKalman``).
One call processes one video frame:

1. fixed thresholding of the gray frame at ``THRESHOLD`` = 150 (``RunFixedThresholding``,
   :func:`dip_algo.segmentation.image_binarization.run_fixed_thresholding`);
2. 8-connected contour-tracing labeling (``Run8WayLabeling``,
   :func:`dip_algo.segmentation.image_labeling.run_8way_labeling`);
3. ``RemoveTooBigOrSmallSize``: blobs whose bounding box area ``(maxX - minX) *
   (maxY - minY)`` is outside ``[MIN_BOUNDING_BOX_SIZE, MAX_BOUNDING_BOX_SIZE]`` are dropped;
4. bounding boxes (green) and centers (red circle, radius 3) drawn on ``cur_show_image``
   with the same OpenCV calls as the original (``cvRectangle``/``cvCircle``, thickness 1,
   8-connected) through cv2;
5. for every kept blob ``l`` the scalar Kalman filters ``gKalman[l].mPx1``/``mPy1``
   (constant-velocity model, classes ``KalmanPrediction``/``KalmanFilters``/``Matrix``)
   are run four times in a row, each run's output being the next run's measurement;
   the result rounded with ``(int)(z + 0.5)`` is drawn as a red circle on
   ``predict_show_image``.

The Kalman arithmetic is C ``double`` (the ``Matrix`` class) and is evaluated in a Numba
kernel with the exact operation order of ``Matrix::operator*`` (``sum = 0; sum = sum + a*b``), ``operator+``/``operator-`` and the
1x1 ``Inverse`` (``1.0 / s``). Labeling is the Numba kernel of ``image_labeling``.

State (video algorithm): the Kalman filters are a global array ``gKalman[300]`` that
persists across frames. Per filter only the state vector ``mX0`` carries information
from one frame to the next: the covariance ``mP0`` is reset to ``Q`` by ``SetValues``
after every prediction (and is ``Q`` on a fresh object), and ``mCopyCount``/
``mCopyOption`` are written but never read. :class:`BlobCenterPredictionState` holds
``mX0`` of every filter; without a state argument a fresh state is used, which is the
first call on fresh objects (the golden data). Filter ``l`` belongs to the blob at
``blobs[l]`` of the current frame (no tracking/association, as in the original).

Original quirks reproduced on purpose (marked "Original quirk" in the code):

* ``Run8WayLabeling`` returns ``number of blobs + 1``; after ``--`` the loops run over
  ``blobs[1..N]`` and blob ``l`` uses ``gKalman[l]``. ``gKalman`` has only
  ``MAX_PREDICTION_BLOB_NUM`` entries but the assert allows ``N == MAX_PREDICTION_BLOB_NUM``:
  a kept blob ``l == 300`` would use ``gKalman[300]`` past the end of the global array
  (undefined behavior); this port raises ``ValueError`` in that case.
* The bounding box uses ``maxX``/``maxY`` that are one past the blob.
* ``assert(N <= MAX_PREDICTION_BLOB_NUM)`` aborts the original after drawing the boxes; this port raises
  ``ValueError`` (no partial result).
* The label buffer ``mLabelImg`` is allocated for ``VIDEO_WIDTH * VIDEO_HEIGHT``
  (720 * 480) pixels; larger frames overflow it (undefined behavior) -> ``ValueError``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import cv2
import numpy as np
from numba import njit

from .._c import as_bgr, as_gray
from ..segmentation.image_binarization import run_fixed_thresholding
from ..segmentation.image_labeling import run_8way_labeling

# AlgoSetting.h: mLabelImg is allocated for VIDEO_WIDTH*VIDEO_HEIGHT pixels.
_VIDEO_WIDTH, _VIDEO_HEIGHT = 720, 480
# Local constant of PredictBlobCenterUsingKalman.
# CV_RGB(0, 255, 0) / CV_RGB(255, 0, 0) as BGR scalars.
_GREEN = (0, 255, 0, 0)
_RED = (0, 0, 255, 0)


@dataclass
class BlobCenterPredictionConfig:
    """Parameters of ``BlobCenterPredictionConfig.h`` and the threshold of the function.

    Attributes:
        MIN_BOUNDING_BOX_SIZE: Minimum blob bounding box size, for filtering (header comment).
            Compared with the box area ``(maxX - minX) * (maxY - minY)`` (from code).
        MAX_BOUNDING_BOX_SIZE: Maximum blob bounding box size, for filtering (header comment).
            Compared with the same box area (from code).
        MAX_PREDICTION_BLOB_NUM: Maximum number of points predicted with the Kalman filter
            (header comment). It is the length of the global filter array ``gKalman`` and
            the limit of the ``assert`` on the number of labeled blobs (``ValueError`` here)
            (from code). Original fixed buffer size; verified against the original only at
            the default. A :class:`BlobCenterPredictionState` must have this many filters.
        THRESHOLD: Pixels above this gray value are blob pixels (constant in the function, from
            code).
    """

    MIN_BOUNDING_BOX_SIZE: int = 8
    MAX_BOUNDING_BOX_SIZE: int = 2000
    MAX_PREDICTION_BLOB_NUM: int = 300
    THRESHOLD: int = 150


@dataclass
class BlobCenterPredictionState:
    """Kalman filter state that persists across frames (global ``gKalman`` array).

    Attributes:
        x0: float64 (MAX_PREDICTION_BLOB_NUM, 2, 2) state vectors ``mX0`` =
            (position, velocity) of filter ``[l, axis]``, axis 0 = ``mPx1`` (x),
            axis 1 = ``mPy1`` (y). Zero on fresh objects.
    """

    x0: np.ndarray

    @classmethod
    def fresh(cls, config: BlobCenterPredictionConfig | None = None) -> "BlobCenterPredictionState":
        """State of freshly constructed filters (``mX0 = (0, 0)`` everywhere)."""
        cfg = config or BlobCenterPredictionConfig()
        return cls(np.zeros((cfg.MAX_PREDICTION_BLOB_NUM, 2, 2), np.float64))


PREDICTION_DTYPE = np.dtype([("index", np.int32), ("centerX", np.int32), ("centerY", np.int32),
                             ("predX", np.float64), ("predY", np.float64), ("x", np.int32), ("y", np.int32)])


class BlobCenterPredictionResult(NamedTuple):
    """Result of :func:`predict_blob_center_using_kalman`.

    Attributes:
        binary: uint8 (H, W) thresholded frame (window "Fixed_Threshold_Binary_Video").
        cur_show_image: uint8 (H, W, 3) BGR copy of the input ``cur_show_image`` with the
            kept blobs' boxes and centers (window "Labeling_Bounding_Box_And_Center_Point").
        predict_show_image: uint8 (H, W, 3) BGR copy of the input ``predict_show_image``
            with the predicted centers (window "Simple_Kalman_Predict_Point").
        blobs: ``BLOB_INFO_8WAY_DTYPE`` table after ``RemoveTooBigOrSmallSize`` (entries
            ``1..N`` have ``width``, ``height``, ``boxSize``, ``IsUnnecessaryBlob`` set).
        predictions: ``PREDICTION_DTYPE`` rows of the predicted blobs in order: Kalman
            index ``l``, measured center, unrounded filter outputs and the drawn point.
    """

    binary: np.ndarray
    cur_show_image: np.ndarray
    predict_show_image: np.ndarray
    blobs: np.ndarray
    predictions: np.ndarray


# ------------------------------------------------------------------ Kalman (Matrix, double)
@njit(cache=True)
def _mm(a, b):
    """``Matrix::operator*``: ``double sum = 0; sum = sum + a[i][k] * b[k][j]``."""
    rows, cols, n = a.shape[0], b.shape[1], a.shape[1]
    out = np.empty((rows, cols), np.float64)
    for i in range(rows):
        for j in range(cols):
            s = 0.0
            for k in range(n):
                s = s + a[i, k] * b[k, j]
            out[i, j] = s
    return out


@njit(cache=True)
def _kalman_run(x0, p0, value, a, ta, h, th, q, r, eye):
    """``KalmanFilters::Run``; updates ``x0`` (2, 1) and ``p0`` (2, 2) in place."""
    z = np.empty((1, 1), np.float64)
    z[0, 0] = value
    xk = _mm(a, x0)                                   # mPredictXk = mA * mX0
    pk = _mm(_mm(a, p0), ta) + q                      # mA * mP0 * mTransA + mQ
    s = _mm(_mm(h, pk), th) + r                       # mH * mPredictPk * mTransH + mR
    s[0, 0] = 1.0 / s[0, 0]                           # 1x1 Inverse
    k = _mm(_mm(pk, th), s)                           # mPredictPk * mTransH * mTempS
    x = xk + _mm(k, z - _mm(h, xk))
    p = _mm(eye - _mm(k, h), pk)
    out = _mm(h, x)                                   # mZ = mH * mX
    x0[:, :] = x
    p0[:, :] = p
    return out[0, 0]


@njit(cache=True)
def _k_predict(idx, cx, cy, x0, predx, predy):
    """``KalmanPrediction`` for every kept blob; ``x0`` (MAX, 2, 2) is updated in place."""
    a = np.array([[1.0, 1.0], [0.0, 1.0]])
    ta = np.array([[1.0, 0.0], [1.0, 1.0]])
    h = np.array([[1.0, 0.0]])
    th = np.array([[1.0], [0.0]])
    q = np.array([[0.0625, 0.1250], [0.1250, 0.2500]])
    r = np.array([[0.5]])
    eye = np.array([[1.0, 0.0], [0.0, 1.0]])
    for n in range(idx.shape[0]):
        l = idx[n]
        xs = np.empty((2, 2, 1), np.float64)
        ps = np.empty((2, 2, 2), np.float64)
        for ax in range(2):
            xs[ax, 0, 0] = x0[l, ax, 0]
            xs[ax, 1, 0] = x0[l, ax, 1]
            ps[ax] = q  # mP0 == mQ on entry (fresh object or SetValues after the last prediction)
        px = float(cx[n])
        py = float(cy[n])
        for _ in range(4):  # four chained runs: the output is the next measurement
            px = _kalman_run(xs[0], ps[0], px, a, ta, h, th, q, r, eye)
            py = _kalman_run(xs[1], ps[1], py, a, ta, h, th, q, r, eye)
        for ax in range(2):
            x0[l, ax, 0] = xs[ax, 0, 0]
            x0[l, ax, 1] = xs[ax, 1, 0]
        predx[n] = px
        predy[n] = py


# ------------------------------------------------------------------------- entry point
def remove_too_big_or_small_size(blobs: np.ndarray, blob_num: int,
                                  config: BlobCenterPredictionConfig | None = None) -> np.ndarray:
    """``RemoveTooBigOrSmallSize``: mark blobs ``1..blob_num`` with an invalid label or a
    bounding box area outside the configured range as unnecessary.

    Args:
        blobs: ``BLOB_INFO_8WAY_DTYPE`` table of :func:`run_8way_labeling`.
        blob_num: Number of entries to check (``Run8WayLabeling`` result - 1).
        config: Size limits.

    Returns:
        Copy of ``blobs`` with ``width``, ``height``, ``boxSize`` and ``IsUnnecessaryBlob``
        set for entries ``1..blob_num`` (entries with an invalid label only get the flag).
    """
    cfg = config or BlobCenterPredictionConfig()
    out = blobs.copy()
    k = np.arange(1, blob_num + 1)
    lab = out["label"][k]
    bad = (lab <= 0) | (lab > blob_num)  # never true for Run8WayLabeling tables (label == index)
    ok = k[~bad]
    out["width"][ok] = out["maxX"][ok] - out["minX"][ok]
    out["height"][ok] = out["maxY"][ok] - out["minY"][ok]
    out["boxSize"][ok] = out["width"][ok] * out["height"][ok]
    size = out["boxSize"][ok]
    out["IsUnnecessaryBlob"][k[bad]] = True
    out["IsUnnecessaryBlob"][ok] = (size < cfg.MIN_BOUNDING_BOX_SIZE) | (size > cfg.MAX_BOUNDING_BOX_SIZE)
    return out


def predict_blob_center_using_kalman(image: np.ndarray, cur_show_image: np.ndarray,
                                     predict_show_image: np.ndarray,
                                     state: BlobCenterPredictionState | None = None,
                                     config: BlobCenterPredictionConfig | None = None
                                     ) -> BlobCenterPredictionResult:
    """Binarize, label and filter the blobs of a frame and predict their centers with
    Kalman filters (``PredictBlobCenterUsingKalman``).

    Args:
        image: uint8 gray frame (H, W), H * W <= 720 * 480.
        cur_show_image: uint8 BGR (H, W, 3) image the boxes and centers are drawn on
            (the driver passes the color input frame). Not modified.
        predict_show_image: uint8 BGR (H, W, 3) image the predicted centers are drawn on
            (the driver passes the color input frame). Not modified.
        state: Kalman filter state, updated in place (next frame continues from it).
            ``None`` = fresh filters (first call on fresh objects).
        config: Size limits and filter count.

    Returns:
        :class:`BlobCenterPredictionResult` ``(binary, cur_show_image,
        predict_show_image, blobs, predictions)``.

    Raises:
        ValueError: Image shapes differ, the frame is larger than 720 * 480 pixels, more
            than ``MAX_PREDICTION_BLOB_NUM`` blobs were labeled (the original asserts) or
            the state does not have ``MAX_PREDICTION_BLOB_NUM`` filters.
    """
    cfg = config or BlobCenterPredictionConfig()
    src = as_gray(image)
    cur = as_bgr(cur_show_image, "cur_show_image").copy()
    pred = as_bgr(predict_show_image, "predict_show_image").copy()
    h, w = src.shape
    if cur.shape[:2] != (h, w) or pred.shape[:2] != (h, w):
        raise ValueError(f"show images must be {h}x{w}, got {cur.shape[:2]} and {pred.shape[:2]}")
    if w * h > _VIDEO_WIDTH * _VIDEO_HEIGHT:
        raise ValueError(f"frame of {w}x{h} pixels overflows the {_VIDEO_WIDTH}x{_VIDEO_HEIGHT} label buffer "
                         "(undefined behavior in the original)")
    if state is None:
        state = BlobCenterPredictionState.fresh(cfg)
    if state.x0.shape != (cfg.MAX_PREDICTION_BLOB_NUM, 2, 2) or state.x0.dtype != np.float64:
        raise ValueError(f"state.x0 must be float64 ({cfg.MAX_PREDICTION_BLOB_NUM}, 2, 2)")

    binary = run_fixed_thresholding(src, cfg.THRESHOLD)
    _, blobs, label = run_8way_labeling(binary)
    num = label - 1
    blobs = remove_too_big_or_small_size(blobs, num, cfg)
    kept = np.flatnonzero(~blobs["IsUnnecessaryBlob"][: num + 1])
    kept = kept[kept >= 1]
    for x0, y0, x1, y1, cx, cy in zip(*(blobs[n][kept].tolist() for n in
                                        ("minX", "minY", "maxX", "maxY", "centerX", "centerY"))):
        cv2.rectangle(cur, (x0, y0), (x1, y1), _GREEN, 1, cv2.LINE_8, 0)
        cv2.circle(cur, (cx, cy), 3, _RED, 1, cv2.LINE_8, 0)

    if num > cfg.MAX_PREDICTION_BLOB_NUM:
        raise ValueError(f"{num} labeled blobs > MAX_PREDICTION_BLOB_NUM={cfg.MAX_PREDICTION_BLOB_NUM} "
                         "(the original asserts)")
    if kept.size and kept[-1] >= cfg.MAX_PREDICTION_BLOB_NUM:
        # Original quirk: assert allows N == MAX, gKalman[MAX] is past the end of the array.
        raise ValueError(f"blob {int(kept[-1])} would use gKalman[{int(kept[-1])}] past the end of the "
                         f"{cfg.MAX_PREDICTION_BLOB_NUM} filters (undefined behavior in the original)")

    preds = np.zeros(kept.size, PREDICTION_DTYPE)
    preds["index"] = kept
    preds["centerX"] = blobs["centerX"][kept]
    preds["centerY"] = blobs["centerY"][kept]
    px = np.empty(kept.size, np.float64)
    py = np.empty(kept.size, np.float64)
    _k_predict(kept.astype(np.int64), preds["centerX"].astype(np.int64), preds["centerY"].astype(np.int64),
               state.x0, px, py)
    preds["predX"] = px
    preds["predY"] = py
    for n in range(kept.size):
        x, y = int(px[n] + 0.5), int(py[n] + 0.5)  # (int)(z + 0.5): truncation toward zero
        preds["x"][n] = x
        preds["y"][n] = y
        cv2.circle(pred, (x, y), 3, _RED, 1, cv2.LINE_8, 0)
    return BlobCenterPredictionResult(binary, cur, pred, blobs, preds)
