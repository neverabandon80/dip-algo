"""Golden tests of ``dip_algo.motion_stereo.blob_center_prediction`` (KALMAN_FILTER case 1).

The driver passes the gray plane and two copies of the color input frame. Besides the
three captured windows, the harness override (case_overrides.inc) records:

* ``predictions_frame1``: float64 rows ``{N, 0, 0, 0, 0}`` then ``{l, centerX, centerY,
  zx, zy}`` per predicted blob, ``z`` = unrounded output of ``gKalman[l].mPx1/mPy1``
  (the windows only show the rounded points);
* ``predictions_frame2/3`` and ``predict_image_frame2/3``: two further calls on the same
  object with the gray frame shifted by ``(2(f-1), f-1)`` pixels (zero fill), which
  checks the Kalman state carried across frames (the sequence stops before a frame that
  would assert).

All outputs, including the float64 Kalman values, must match exactly (no TOLERANCES):
the port keeps the C ``double`` operation order of the ``Matrix`` class. All outputs
were identical in two further runs of the same harness binary (deterministic).
Some inputs, such as the 720x480 benchmark image, make the original assert
(e.g. 499 labeled blobs > MAX_PREDICTION_BLOB_NUM = 300): no golden; ``ValueError`` here.
"""
import numpy as np
import pytest

from dip_algo.motion_stereo import blob_center_prediction as bcp

from ._golden import check_outputs, golden_params, load_inputs


def _table(res):
    n = int(np.count_nonzero(res.blobs["label"]))  # entries 1..N are filled
    p = res.predictions
    rows = [[n, 0, 0, 0, 0]] + [[p["index"][k], p["centerX"][k], p["centerY"][k], p["predX"][k], p["predY"][k]]
                                for k in range(p.size)]
    return np.array(rows, np.float64)


def _shift(gray, dx, dy):
    out = np.zeros_like(gray)
    out[dy:, dx:] = gray[: gray.shape[0] - dy, : gray.shape[1] - dx]
    return out


def _case1(i):
    state = bcp.BlobCenterPredictionState.fresh()
    r = bcp.predict_blob_center_using_kalman(i.gray, i.a, i.a, state)
    out = {"internal:Fixed_Threshold_Binary_Video": r.binary,
           "internal:Labeling_Bounding_Box_And_Center_Point": r.cur_show_image,
           "internal:Simple_Kalman_Predict_Point": r.predict_show_image,
           "predictions_frame1": _table(r)}
    for f in (2, 3):
        try:
            r = bcp.predict_blob_center_using_kalman(_shift(i.gray, 2 * (f - 1), f - 1), i.a, i.a, state)
        except ValueError:  # the harness stops the sequence before a frame that would assert
            break
        out[f"predictions_frame{f}"] = _table(r)
        out[f"predict_image_frame{f}"] = r.predict_show_image
    return out


CASES = {
    "KALMAN_FILTER_1": _case1,
}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("blob_center_prediction", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    got = CASES[case](inp)
    assert set(got) == set(man["outputs"])
    check_outputs(got, in_dir, man)


def _dots(n, h=480, w=720):
    """Gray frame with ``n`` separate 2x2 bright dots."""
    img = np.zeros((h, w), np.uint8)
    for k in range(n):
        y, x = 4 * (k // (w // 4)), 4 * (k % (w // 4))
        img[y:y + 2, x:x + 2] = 255
    return img


def test_too_many_blobs_raises():
    # 302 blobs -> N = 302 > 300: the original asserts.
    g = _dots(302)
    c = np.zeros(g.shape + (3,), np.uint8)
    with pytest.raises(ValueError, match="MAX_PREDICTION_BLOB_NUM"):
        bcp.predict_blob_center_using_kalman(g, c, c)
    bcp.predict_blob_center_using_kalman(_dots(300), c, c)  # N = 300 passes the assert (dots too small to keep)


def test_kalman_index_past_end_raises():
    # N = 300 with blob 300 kept: the original uses gKalman[300], past the end of the array.
    g = np.zeros((480, 720), np.uint8)
    for k in range(300):
        y, x = 8 * (k // 90), 8 * (k % 90)
        g[y:y + 3, x:x + 3] = 255  # box 3x3 = 9 >= MIN_BOUNDING_BOX_SIZE
    c = np.zeros(g.shape + (3,), np.uint8)
    with pytest.raises(ValueError, match="past the end"):
        bcp.predict_blob_center_using_kalman(g, c, c)


def test_exactly_max_blobs_uses_last_filter_in_bounds():
    # N = 300 labeled blobs; blobs 1..299 are kept, blob 300 (a single pixel, labeled last) is
    # filtered out, so the last filter used is gKalman[299], the last valid entry. Run with
    # NUMBA_BOUNDSCHECK=1 to make Numba check every index.
    g = np.zeros((480, 720), np.uint8)
    for k in range(299):
        y, x = 8 * (k // 90), 8 * (k % 90)
        g[y:y + 3, x:x + 3] = 255  # box 3x3 = 9 >= MIN_BOUNDING_BOX_SIZE
    g[479, 719] = 255  # blob 300: box area 0, removed by the size filter
    c = np.zeros(g.shape + (3,), np.uint8)
    state = bcp.BlobCenterPredictionState.fresh()
    r = bcp.predict_blob_center_using_kalman(g, c, c, state)
    assert r.predictions["index"][0] == 1 and r.predictions["index"][-1] == 299
    assert len(r.predictions) == 299
    assert np.any(state.x0[299] != 0) and not np.any(state.x0[0])


def test_state_and_last_blob_quirk():
    g = np.zeros((40, 60), np.uint8)
    g[5:10, 5:10] = 200
    g[20:30, 30:40] = 200
    g[2:6, 50:54] = 200
    c = np.zeros(g.shape + (3,), np.uint8)
    state = bcp.BlobCenterPredictionState.fresh()
    r1 = bcp.predict_blob_center_using_kalman(g, c, c, state)
    assert list(r1.predictions["index"]) == [1, 2, 3]  # raster order of the blobs
    assert np.count_nonzero(state.x0) > 0
    r2 = bcp.predict_blob_center_using_kalman(g, c, c, state)
    fresh = bcp.predict_blob_center_using_kalman(g, c, c)
    np.testing.assert_array_equal(fresh.predictions, r1.predictions)
    assert not np.array_equal(r2.predictions["predX"], r1.predictions["predX"])


def test_rejects_wrong_inputs():
    g = np.zeros((8, 8), np.uint8)
    c = np.zeros((8, 8, 3), np.uint8)
    with pytest.raises(ValueError):
        bcp.predict_blob_center_using_kalman(g, c, np.zeros((8, 9, 3), np.uint8))
    with pytest.raises(ValueError):
        bcp.predict_blob_center_using_kalman(c, c, c)
    big = np.zeros((481, 720), np.uint8)
    with pytest.raises(ValueError, match="label buffer"):
        bcp.predict_blob_center_using_kalman(big, np.zeros(big.shape + (3,), np.uint8),
                                             np.zeros(big.shape + (3,), np.uint8))
    with pytest.raises(ValueError, match="state"):
        bcp.predict_blob_center_using_kalman(g, c, c, bcp.BlobCenterPredictionState(np.zeros((10, 2, 2))))


def test_threshold_parameter():
    img = np.random.default_rng(0).integers(0, 256, (12, 16), dtype=np.uint8)
    show = np.dstack([img] * 3)
    out = bcp.predict_blob_center_using_kalman(img, show, show, config=bcp.BlobCenterPredictionConfig(THRESHOLD=200))
    np.testing.assert_array_equal(out.binary, np.where(img > 200, 255, 0))
