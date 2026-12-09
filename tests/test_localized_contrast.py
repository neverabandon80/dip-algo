"""Golden tests of ``dip_algo.enhancement.localized_contrast`` (IMAGE_ENHANCEMENT case 2); exact match."""
import numpy as np
import pytest

from dip_algo.enhancement import localized_contrast as lc

from ._golden import check_outputs, golden_params, load_inputs

CASES = {
    "IMAGE_ENHANCEMENT_2": lambda i: {
        "Contrast_Enhanced_Video(Using Localized Contrast Manipulation)":
            lc.run_contrast_enhancement_using_localized_contrast_manipulation(i.gray)},
}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("localized_contrast", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    got = CASES[case](inp)
    assert set(got) == set(man["outputs"])
    check_outputs(got, in_dir, man)


def test_size_limit():
    with pytest.raises(ValueError):
        lc.run_contrast_enhancement_using_localized_contrast_manipulation(np.zeros((481, 720), np.uint8))
