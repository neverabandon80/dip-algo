"""Golden tests of ``dip_algo.morphology.distance_transform`` (DISTANCE_TRANSFORM case 1).

Case 1: the driver first binarizes the gray image with
``ImageBinarization::RunFixedThresholding`` (threshold 200, ``> threshold`` -> 255, else
0). ImageBinarization is not ported here; the harness override of case 1 captures the
binary image it produced (``binary_input``). ``_fixed_thresholding`` below is a
test-only stand-in that is checked against that capture, and ``test_case1_on_captured_binary``
feeds the captured binary image itself to the distance transform.

All outputs are uint8 and must match exactly (no TOLERANCES).
"""
import json

import numpy as np
import pytest

from dip_algo.morphology import distance_transform as dt

from ._golden import GOLDEN, check_outputs, golden_params, load_inputs


def _fixed_thresholding(gray, threshold):
    """Test stand-in for ``RunFixedThresholding`` (OBJECT = 255, BACKGROUND = 0)."""
    return np.where(gray > threshold, 255, 0).astype(np.uint8)


def _case1(i):
    binary = _fixed_thresholding(i.gray, 200)
    return {
        "binary_input": binary,
        "Transformed_Distance_Video(Using Sampled Function)": dt.run_distance_transform_using_sampled_function(binary),
    }


CASES = {
    "DISTANCE_TRANSFORM_1": _case1,
}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("distance_transform", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    check_outputs(CASES[case](inp), in_dir, man)


@pytest.mark.parametrize("in_dir", sorted((GOLDEN / "distance_transform" / "DISTANCE_TRANSFORM_1").iterdir()), ids=lambda p: p.name)
def test_case1_on_captured_binary(in_dir):
    man = json.loads((in_dir / "manifest.json").read_text())
    binary = np.load(in_dir / man["outputs"]["binary_input"]["file"])
    name = "Transformed_Distance_Video(Using Sampled Function)"
    exp = np.load(in_dir / man["outputs"][name]["file"])
    np.testing.assert_array_equal(dt.run_distance_transform_using_sampled_function(binary), exp)


def test_constant_image_missed_minimum():
    # Non-decreasing scan: the original never sets the minimum (stays 100000).
    out = dt.run_distance_transform_using_sampled_function(np.full((3, 4), 7, np.uint8))
    assert out.dtype == np.uint8 and out.shape == (3, 4)
    assert len(np.unique(out)) == 1


def test_rejects_wrong_inputs():
    with pytest.raises(ValueError):
        dt.run_distance_transform_using_sampled_function(np.zeros((4, 4, 3), np.uint8))
    with pytest.raises(ValueError):
        dt.run_distance_transform_using_sampled_function(np.zeros((481, 720), np.uint8))
    with pytest.raises(ValueError):
        dt.run_distance_transform_using_sampled_function(np.zeros((1, 721), np.uint8))
