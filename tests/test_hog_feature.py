"""Golden tests for dip_algo.edges_features.hog_feature.

``hog_feature`` (float32 descriptor) is compared exactly: it is not a display of the
original but an explicit harness output (case override), and the port reproduces the
float32 operation order, so no tolerance is needed.
"""
import numpy as np
import pytest

from dip_algo.edges_features import hog_feature as hog

from ._golden import check_outputs, golden_params, load_inputs


def _hog(i):
    return {"hog_feature": hog.extract_hog_feature(i.ref_gray, i.tar_gray).reshape(1, -1)}


CASES = {
    "HOG_EXTRACTION_1": _hog,
}
TOLERANCES = {}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("hog_feature", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    check_outputs(CASES[case](inp), in_dir, man, TOLERANCES)


def test_feature_dim_and_lut_range():
    assert hog.HOGFeatureConfig().feature_dim == 3780
    _, bins = hog.create_gradient_lut()
    assert bins.min() == 0 and bins.max() == 8


def test_rejects_wrong_size():
    a = np.zeros((128, 64), np.uint8)
    with pytest.raises(ValueError):
        hog.extract_hog_feature(np.zeros((72, 96), np.uint8), np.zeros((72, 96), np.uint8))
    with pytest.raises(ValueError):
        hog.extract_hog_feature(a, np.zeros((128, 63), np.uint8))
    with pytest.raises(ValueError):
        hog.extract_hog_feature(np.zeros((128, 64, 3), np.uint8), a)
