"""Golden tests of ``dip_algo.metrics.histogram_distance`` (IMAGE_QUALITY_ASSESSMENT case 10); exact match.

"score" holds the seven distances of the driver call (half-size image and its 5x5 Gaussian),
"score_full" those of the full-size gray image and its 5x5 Gaussian.
"""
import numpy as np
import pytest

from dip_algo.metrics import histogram_distance as hd
from dip_algo.filtering import noise_removal as nr

from ._golden import check_outputs, golden_params, load_inputs


def _case(*fns):
    def f(i):
        half = i.reduced_gray
        dist = nr.run_5by5_gaussian_filtering(half)
        return {"Half Size Distorted Video(Add Gaussian Blur)": dist,
                "score": np.array([[fn(half, dist) for fn in fns]])}
    return f


def _method(k):
    return lambda a, b: hd.assess_quality_using_various_histogram_distance_method(a, b, k)


METHODS = [_method(k) for k in range(1, 8)]
CASES = {"IMAGE_QUALITY_ASSESSMENT_10": _case(*METHODS)}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("histogram_distance", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    check_outputs(CASES[case](inp), in_dir, man)


@pytest.mark.parametrize("case,in_dir,layout", golden_params("histogram_distance", CASES))
def test_golden_full_size(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    dist = nr.run_5by5_gaussian_filtering(inp.gray)
    check_outputs({"score_full": np.array([[fn(inp.gray, dist) for fn in METHODS]])}, in_dir, man)


def test_errors():
    a = np.zeros((4, 4), np.uint8)
    with pytest.raises(ValueError):
        hd.assess_quality_using_various_histogram_distance_method(a, a, 8)
    with pytest.raises(ValueError):
        hd.assess_quality_using_various_histogram_distance_method(a, a[:3], 1)
