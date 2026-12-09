"""Golden tests of ``dip_algo.edges_features.local_binary_pattern`` (IMAGE_REPRESENTATION case 2); exact match."""
import numpy as np
import pytest

from dip_algo.edges_features import local_binary_pattern as lbp

from ._golden import check_outputs, golden_params, load_inputs

WINDOWS = {
    "Original_LBP_Video": lbp.extract_original_lbp,
    "Extended_LBP_Video": lbp.extract_extended_lbp,
    "Extended_Center_Symmetric_LBP_Video": lbp.extract_extended_center_symmetric_lbp,
    "Second_Order_Center_Symmetric_LDP_Video": lbp.extract_second_order_center_symmetric_ldp,
}
CASES = {"IMAGE_REPRESENTATION_2": lambda i: {name: fn(i.gray) for name, fn in WINDOWS.items()}}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("local_binary_pattern", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    check_outputs(CASES[case](inp), in_dir, man)


@pytest.mark.parametrize("fn", WINDOWS.values())
def test_small_images_and_errors(fn):
    for shape in ((0, 0), (1, 5), (5, 2)):
        out = fn(np.full(shape, 9, np.uint8))
        assert out.shape == shape and not out.any()
    with pytest.raises(ValueError):
        fn(np.zeros((4, 4, 3), np.uint8))
