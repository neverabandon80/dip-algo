"""Golden tests of the ColorConstancy port (COLOR_CONSTANCY:1-3).

The original never writes its result to the caller's buffer; the harness
captured the displayed image as ``internal:<window name>``, which is what the Python
functions return. All outputs are uint8: exact match, no tolerances.
"""
import numpy as np
import pytest

from dip_algo.color import color_constancy as cc

from ._golden import check_outputs, golden_params, load_inputs

CASES = {
    "COLOR_CONSTANCY_1": lambda i: {"internal:Color Constancy Video(Using Gray World)": cc.run_gray_world(i.a)},
    "COLOR_CONSTANCY_2": lambda i: {"internal:Color Constancy Video(Using Shades Of Gray)": cc.run_shades_of_gray(i.a)},
    "COLOR_CONSTANCY_3": lambda i: {"internal:Color Constancy Video(Using Max RGB)": cc.run_max_rgb(i.a)},
}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("color_constancy", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    check_outputs(CASES[case](inp), in_dir, man)


def test_gray_image_is_unchanged():
    """Equal channel statistics give unit gains, so the image is returned unchanged."""
    img = np.repeat(np.arange(60, dtype=np.uint8).reshape(6, 10, 1), 3, axis=2)
    for f in (cc.run_gray_world, cc.run_shades_of_gray, cc.run_max_rgb):
        np.testing.assert_array_equal(f(img), img)


def test_rejects_gray_input():
    with pytest.raises(ValueError):
        cc.run_gray_world(np.zeros((4, 4), np.uint8))


def test_shades_of_gray_with_norm_1_is_gray_world():
    img = np.random.default_rng(0).integers(0, 256, (20, 30, 3), dtype=np.uint8)
    np.testing.assert_array_equal(cc.run_shades_of_gray(img, p=1), cc.run_gray_world(img))
