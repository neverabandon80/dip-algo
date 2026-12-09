"""Golden tests for dip_algo.edges_features.saliency_detection.

All outputs are uint8 and must match the original exactly (no TOLERANCES).
SALIENCY_DETECTION_1 only has a 720x480 golden (design720 set): the original uses fixed
720x480 work images and fails on other sizes.
"""
import numpy as np
import pytest

from dip_algo.edges_features import saliency_detection as sd

from ._golden import check_outputs, golden_params, load_inputs

CASES = {
    "SALIENCY_DETECTION_1": lambda i: {"Saliency_Detected_Video(Using Visual Saliency Features)": sd.run_salient_region_detection_using_vsfs(i.a)},
    "SALIENCY_DETECTION_3": lambda i: {"Saliency_Detected_Video(Using Maximum Symmetric Surround)": sd.run_fast_saliency_detection_using_maximum_symmetric_surround(i.a)},
    "SALIENCY_DETECTION_4": lambda i: {"Saliency_Detected_Video(Using Frequency Domain Analysis)": sd.run_fast_saliency_detection_using_frequency_domain_analysis(i.a)},
}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("saliency_detection", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    check_outputs(CASES[case](inp), in_dir, man)


def test_vsfs_gray_input_equals_color_path():
    rng = np.random.default_rng(0)
    bgr = rng.integers(0, 256, (20, 30, 3), dtype=np.uint8)
    import cv2

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    np.testing.assert_array_equal(sd.run_salient_region_detection_using_vsfs(gray), sd.run_salient_region_detection_using_vsfs(bgr))


def test_argument_validation():
    with pytest.raises(ValueError):
        sd.run_fast_saliency_detection_using_maximum_symmetric_surround(np.zeros((4, 4), np.uint8))
    with pytest.raises(ValueError):
        sd.run_fast_saliency_detection_using_maximum_symmetric_surround(np.zeros((10, 721, 3), np.uint8))
    with pytest.raises(ValueError):
        sd.run_fast_saliency_detection_using_frequency_domain_analysis(np.zeros((481, 720, 3), np.uint8))
    with pytest.raises(ValueError):
        sd.run_salient_region_detection_using_vsfs(np.zeros((8, 8, 3), np.uint8), sd.SaliencyDetectionConfig(SCALE_NUMBER=7))


def test_constant_image_does_not_raise():
    """0/0 normalizations of a flat image give NaN -> 0 like the C build, not an exception."""
    c = np.full((12, 16, 3), 7, np.uint8)
    assert sd.run_salient_region_detection_using_vsfs(c).max() == 0
    assert sd.run_fast_saliency_detection_using_maximum_symmetric_surround(c).shape == (12, 16)
    assert sd.run_fast_saliency_detection_using_frequency_domain_analysis(c).max() == 0
