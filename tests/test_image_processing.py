import numpy as np
import pytest

from dip_algo.basic import image_processing as ip

from ._golden import check_outputs, golden_params, load_inputs


def _interp(i, fn, factor_up):
    h, w = i.gray.shape
    return fn(i.gray, int(w * 2.0), int(h * 2.0)) if factor_up else fn(i.gray, int(w / 2.0), int(h / 2.0))


def _roi(i):
    h, w = i.gray.shape
    x, y = w // 4, h // 4
    return ip.extract_roi_image(i.gray, x, y, x * 3 - x, y * 3 - y)


CASES = {
    "IMAGE_INTERPOLATION_1": lambda i: {"internal:Resized_Video(Using Nearest Neighbor)": _interp(i, ip.resize_image_using_nearest_neighbor, True)},
    "IMAGE_INTERPOLATION_2": lambda i: {"Resized_Video(Using BiLinear Similar CV_INTER_LINEAR)": _interp(i, ip.resize_image_using_bilinear_cv, False)},
    "ROI_EXTRACTION_1": lambda i: {"ROI_Video(Manual Setting)": _roi(i)},
    "ROI_EXTRACTION_2": lambda i: dict(zip(["Left_Region_Video", "Right_Region_Y_Axis_Reflected_Video"], ip.separate_left_and_right_region(i.gray))),
}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("image_processing", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    check_outputs(CASES[case](inp), in_dir, man)


@pytest.mark.parametrize("case,in_dir,layout", golden_params("image_processing", {"IMAGE_INTERPOLATION_1": 0}))
def test_half_size_matches_driver_preprocessing(case, in_dir, layout):
    inp, _ = load_inputs(in_dir, layout)
    np.testing.assert_array_equal(ip.make_half_size_image_using_mean(inp.gray), inp.half_gray)


def test_bilinear_cv_rejects_oversize():
    with pytest.raises(ValueError):
        ip.resize_image_using_bilinear_cv(np.zeros((10, 721), np.uint8), 100, 5)
