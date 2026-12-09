"""Golden tests of ``dip_algo.metrics.image_representation`` (IMAGE_REPRESENTATION cases 10-13); exact match.

The original only draws the numbers as text; the reference harness outputs the raw values.
"""
import numpy as np
import pytest

from dip_algo.metrics import image_representation as ir

from ._golden import check_outputs, golden_params, load_inputs

STATISTICS = (ir.get_global_avg_in_image, ir.get_global_std_dev_in_image)
INTENSITIES = (ir.get_global_min_intensity_in_image, ir.get_global_max_intensity_in_image, ir.get_global_intensity_sum)


def _values(values, dtype=np.float64):
    return {"values": np.array([values], dtype)}


CASES = {
    "IMAGE_REPRESENTATION_10": lambda i: _values([f(i.gray) for f in STATISTICS], np.float32),
    "IMAGE_REPRESENTATION_11": lambda i: _values([f(i.gray) for f in INTENSITIES]),
    "IMAGE_REPRESENTATION_12": lambda i: _values(ir.get_global_pixel_percentage(i.gray)),
    "IMAGE_REPRESENTATION_13": lambda i: _values(ir.get_global_black_and_white_percentage(i.gray)),
}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("image_representation", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    check_outputs(CASES[case](inp), in_dir, man)


@pytest.mark.parametrize("fn", [*STATISTICS, *INTENSITIES, ir.get_global_pixel_percentage,
                                ir.get_global_black_and_white_percentage])
def test_errors(fn):
    with pytest.raises(ValueError):
        fn(np.zeros((0, 4), np.uint8))
    with pytest.raises(ValueError):
        fn(np.zeros((4, 4, 3), np.uint8))


def test_threshold():
    flat = np.full((6, 8), 77, np.uint8)
    assert ir.get_global_pixel_percentage(flat, 77) == (100.0, 48, 48)
    with pytest.raises(ValueError):
        ir.get_global_pixel_percentage(flat, 256)
