"""Golden tests of ``dip_algo.filtering.gaussian_convolution`` (IMAGE_REPRESENTATION case 23); exact match.

The driver runs the filters on the half-size image.
"""
import numpy as np
import pytest

from dip_algo.filtering import gaussian_convolution as gc

from ._golden import check_outputs, golden_params, load_inputs

FILTERS = {
    "FIR": gc.run_finite_impulse_response_filtering,
    "Box": gc.run_box_filtering,
    "Extended Box": gc.run_extended_box_filtering,
    "SSI": gc.run_stacked_integral_image_filtering,
    "Alvarez-Mazorra": gc.run_alvarez_mazorra_recursive_filtering,
    "Deriche": gc.run_deriche_recursive_filtering,
    "Vliet-Young-Verbeek": gc.run_vliet_young_verbeek_recursive_filtering,
    "Discrete-Cosine-Transform": gc.run_discrete_cosine_transform_filtering,
}


def _case(i):
    half = i.reduced_gray
    return {f"Gaussian_Convolution_Video(Using {name})": fn(half) for name, fn in FILTERS.items()}


CASES = {"IMAGE_REPRESENTATION_23": _case}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("gaussian_convolution", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    check_outputs(CASES[case](inp), in_dir, man)


@pytest.mark.parametrize("fn", FILTERS.values())
def test_constant_images_and_errors(fn):
    for shape in ((1, 1), (2, 3), (4, 9)):
        assert (fn(np.full(shape, 50, np.uint8)) == 178).all()  # offset of 128
    with pytest.raises(ValueError):
        fn(np.zeros((0, 4), np.uint8))
    with pytest.raises(ValueError):
        fn(np.zeros((4, 4, 3), np.uint8))
    with pytest.raises(ValueError):
        fn(np.zeros((4, 4), np.uint8), gc.GaussianConvolutionConfig(SIGMA=0))
