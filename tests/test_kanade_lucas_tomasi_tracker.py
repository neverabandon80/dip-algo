"""Golden tests of ``dip_algo.motion_stereo.kanade_lucas_tomasi_tracker`` (KLT_TRACKER case 1); exact match,
including the float32 feature positions."""
import numpy as np
import pytest

from dip_algo.motion_stereo import kanade_lucas_tomasi_tracker as klt

from ._golden import check_outputs, golden_params, load_inputs


def _run(i):
    drawn1, drawn2, xy1, val1, xy2, val2 = klt.run_klt_tracker(i.ref_gray, i.tar_gray, i.a, i.b)
    prefix = "internal:..\\TestImage\\KLTTracker\\"  # window names of the original
    return {prefix + "feat1.bmp": drawn1, prefix + "feat2.bmp": drawn2,
            "xy1": xy1, "val1": val1[:, None], "xy2": xy2, "val2": val2[:, None]}


CASES = {"KLT_TRACKER_1": _run}
TOLERANCES: dict = {}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("kanade_lucas_tomasi_tracker", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    check_outputs(CASES[case](inp), in_dir, man, TOLERANCES)


def _image(shape=(90, 110), seed=0):
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def test_features_do_not_move_between_identical_images():
    a = _image()
    xy1, val1 = klt.select_good_features(a)
    xy2, val2 = klt.track_feature_points(a, a, xy1, val1)
    found = val1 >= 0
    assert found.any() and (val2[found] == klt.KLT_TRACKED).all() and np.array_equal(xy1, xy2)


def test_tracks_a_shift():
    a = np.kron(_image((15, 20)), np.ones((8, 8), np.uint8))
    b = np.roll(a, (2, 3), (0, 1))
    xy1, val1 = klt.select_good_features(a)
    xy2, val2 = klt.track_feature_points(a, b, xy1, val1)
    ok = val2 == klt.KLT_TRACKED
    assert ok.sum() >= 5
    assert np.abs(np.median(xy2[ok] - xy1[ok], axis=0) - (3, 2)).max() < 0.1


def test_inputs_are_not_modified():
    a, b = _image(seed=1), _image(seed=2)
    color = np.dstack([a, a, a])
    copies = a.copy(), b.copy(), color.copy()
    klt.run_klt_tracker(a, b, color, color)
    for x, y in zip((a, b, color), copies):
        assert np.array_equal(x, y)


def test_small_images_have_no_features():
    for shape in ((48, 90), (90, 48), (12, 12)):
        a = _image(shape)
        xy, val = klt.select_good_features(a)
        assert (val == klt.KLT_NOT_FOUND).all() and (xy == -1).all()
        klt.track_feature_points(a, a, xy, val)
    for shape in ((11, 40), (40, 11)):
        a = _image(shape)
        with pytest.raises(ValueError):
            klt.track_feature_points(a, a, np.zeros((0, 2)), np.zeros(0))


def test_rejects_invalid_arguments():
    a = _image()
    xy, val = klt.select_good_features(a)
    with pytest.raises(ValueError):
        klt.track_feature_points(a, a[:, 1:], xy, val)
    with pytest.raises(ValueError):
        klt.track_feature_points(a, a, xy[1:], val)
    with pytest.raises(ValueError):
        klt.select_good_features(np.dstack([a, a, a]))
