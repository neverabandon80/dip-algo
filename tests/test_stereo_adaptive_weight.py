"""Golden tests of ``dip_algo.motion_stereo.stereo_adaptive_weight`` (STEREO_MATCHING case 7); exact match."""
import numpy as np
import pytest

from dip_algo.motion_stereo import stereo_adaptive_weight as aw

from ._golden import check_outputs, golden_params, load_inputs


def _run(i):
    disparity, occlusion, filled = aw.run_stereo_matching_using_adaptive_weight(i.ref_gray, i.tar_gray)
    return {"internal:Disparity Map": disparity, "internal:Occlusion Map": occlusion,
            "internal:Filled Occlusion Map": filled}


CASES = {"STEREO_MATCHING_7": _run}
TOLERANCES: dict = {}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("stereo_adaptive_weight", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    check_outputs(CASES[case](inp), in_dir, man, TOLERANCES)


def _noise(shape=(40, 60), seed=0):
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def test_finds_a_shift_and_fills_every_pixel():
    left = _noise()
    disparity, occlusion, filled = aw.run_stereo_matching_using_adaptive_weight(left, np.roll(left, -8, axis=1))
    assert (disparity[:, 12:] == 8).all()
    assert (occlusion[:, :4] == 0).all()  # no pixel 4 columns to the left
    assert (filled == 8).mean() > 0.9 and filled.min() >= 4


@pytest.mark.parametrize("shape", [(1, 2), (3, 5), (5, 13), (20, 8)])
def test_small_images(shape):
    out = aw.run_stereo_matching_using_adaptive_weight(_noise(shape), _noise(shape, 1))
    assert all(x.shape == shape and x.dtype == np.uint8 for x in out)


def test_arguments():
    a, b = _noise(seed=2), _noise(seed=3)
    a0, b0 = a.copy(), b.copy()
    aw.run_stereo_matching_using_adaptive_weight(a, b)
    assert np.array_equal(a, a0) and np.array_equal(b, b0)
    with pytest.raises(ValueError):
        aw.run_stereo_matching_using_adaptive_weight(a, b[1:])
    with pytest.raises(ValueError):
        aw.run_stereo_matching_using_adaptive_weight(a[:, :1], b[:, :1])
    with pytest.raises(ValueError):
        aw.run_stereo_matching_using_adaptive_weight(a, b, aw.StereoAdaptiveWeightConfig(DISPARITY_MIN=0))
