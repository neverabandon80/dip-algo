"""Golden tests of the Dehazing port (DE_HAZING:1).

The original only runs on 720x480 input (fixed work images), so the golden set is the
720x480 synthetic image (``design720``). Besides the result, the two images the original
displays itself ("Dark Channel", "Transmission", captured as ``internal:`` outputs) are
checked. All outputs are uint8: exact match, no tolerances.
"""
import numpy as np
import pytest

from dip_algo.enhancement import dehazing as dh

from ._golden import check_outputs, golden_params, load_inputs


def _dehazing(i):
    dark = dh.get_dark_channel(i.a)
    air = dh.eal(i.a)
    trans = dh.et(dark, air)
    return {
        "Dehazed_Video": dh.run_dehazing_using_dark_channel_prior(i.a),
        "internal:Dark Channel": dark,
        "internal:Transmission": trans,
    }


CASES = {"DE_HAZING_1": _dehazing}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("dehazing", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    check_outputs(CASES[case](inp), in_dir, man)


def test_pipeline_equals_steps():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (480, 720, 3), dtype=np.uint8)
    air = dh.eal(img)
    exp = dh.ej(img, air, dh.et(dh.get_dark_channel(img), air))
    np.testing.assert_array_equal(dh.run_dehazing_using_dark_channel_prior(img), exp)


def test_rejects_gray_and_bad_arguments():
    with pytest.raises(ValueError):
        dh.run_dehazing_using_dark_channel_prior(np.zeros((480, 720), np.uint8))
    with pytest.raises(ValueError):
        dh.get_dark_channel(np.zeros((480, 720, 3), np.uint8), 0)
    img = np.zeros((48, 64, 3), np.uint8)
    with pytest.raises(ValueError, match="transmission"):
        dh.ej(img, (1.0, 1.0, 1.0), np.zeros((48, 63), np.uint8))


def test_deprecated_name():
    img = np.random.default_rng(2).integers(0, 256, (17, 33, 3), dtype=np.uint8)
    with pytest.warns(DeprecationWarning, match="will be removed in a future version; use run_dehazing_using_dark_channel_prior"):
        old = dh.run_dehzing_using_dark_channel_prior(img)
    np.testing.assert_array_equal(old, dh.run_dehazing_using_dark_channel_prior(img))


def test_haze_parameters():
    img = np.random.default_rng(0).integers(0, 256, (480, 720, 3), dtype=np.uint8)
    keep = dh.run_dehazing_using_dark_channel_prior(img, dh.DehazingConfig(W=0.0))
    np.testing.assert_array_equal(keep, img)  # transmission 1: nothing is removed
    with pytest.raises(ValueError):
        dh.run_dehazing_using_dark_channel_prior(img, dh.DehazingConfig(T_MIN=0.0))
