"""Golden tests of ``dip_algo.metrics.image_quality_assessment`` (IMAGE_QUALITY_ASSESSMENT cases 1-7); exact match.

Every case calls the driver sequence: half-size image, its 5x5 Gaussian, score of the two
("score"). "score_full" is the score of the full-size gray image and its 5x5 Gaussian. The
original only draws the scores as text; the reference harness outputs the raw values.

Case 6 reads uninitialized heap memory in the original. Its references ("zero_heap:...") were made
with a zero-filled heap; the original "score" is stored but not compared.
"""
import numpy as np
import pytest

from dip_algo.metrics import image_quality_assessment as iq
from dip_algo.filtering import noise_removal as nr

from ._golden import check_outputs, golden_params, load_inputs


def _case(*fns):
    def f(i):
        half = i.reduced_gray
        dist = nr.run_5by5_gaussian_filtering(half)
        return {"Half Size Distorted Video(Add Gaussian Blur)": dist,
                "score": np.array([[fn(half, dist) for fn in fns]])}
    return f


def _case6(i):
    out = _case(iq.assess_quality_using_mse_based_on_normalized_multi_features)(i)
    out["zero_heap:score"] = out.pop("score")
    half, dist = i.reduced_gray, out["Half Size Distorted Video(Add Gaussian Blur)"]
    out["zero_heap:edge_ref"] = iq.make_normalized_sobel_edge_map(half)
    out["zero_heap:edge_dist"] = iq.make_normalized_sobel_edge_map(dist)
    return out


SCORES = {
    "IMAGE_QUALITY_ASSESSMENT_1": (iq.assess_quality_using_psnr,),
    "IMAGE_QUALITY_ASSESSMENT_2": (iq.assess_quality_using_mse,),
    "IMAGE_QUALITY_ASSESSMENT_3": (iq.assess_quality_using_rmse,),
    "IMAGE_QUALITY_ASSESSMENT_4": (iq.assess_quality_using_ncc,),
    "IMAGE_QUALITY_ASSESSMENT_5": (iq.assess_quality_using_zncc,),
    "IMAGE_QUALITY_ASSESSMENT_6": (iq.assess_quality_using_mse_based_on_normalized_multi_features,),
    "IMAGE_QUALITY_ASSESSMENT_7": (iq.assess_quality_using_mad, iq.assess_quality_using_sad, iq.assess_quality_using_ssd),
}
CASES = {case: _case(*fns) for case, fns in SCORES.items()}
CASES["IMAGE_QUALITY_ASSESSMENT_6"] = _case6


@pytest.mark.parametrize("case,in_dir,layout", golden_params("image_quality_assessment", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    check_outputs(CASES[case](inp), in_dir, man)


@pytest.mark.parametrize("case,in_dir,layout", golden_params("image_quality_assessment", CASES))
def test_golden_full_size(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    dist = nr.run_5by5_gaussian_filtering(inp.gray)
    name = "zero_heap:score_full" if case.endswith("_6") else "score_full"
    check_outputs({name: np.array([[fn(inp.gray, dist) for fn in SCORES[case]]])}, in_dir, man)


@pytest.mark.parametrize("fn", sorted({f for fns in SCORES.values() for f in fns}, key=lambda f: f.__name__))
def test_errors(fn):
    with pytest.raises(ValueError):
        fn(np.zeros((4, 4), np.uint8), np.zeros((4, 5), np.uint8))
    with pytest.raises(ValueError):
        fn(np.zeros((0, 4), np.uint8), np.zeros((0, 4), np.uint8))
    with pytest.raises(ValueError):
        fn(np.zeros((4, 4, 3), np.uint8), np.zeros((4, 4, 3), np.uint8))


def test_identical_and_constant_images():
    img = np.arange(48, dtype=np.uint8).reshape(6, 8)
    flat = np.full((6, 8), 77, np.uint8)
    assert iq.assess_quality_using_psnr(img, img) == 50
    assert iq.assess_quality_using_ncc(img, flat) == 0 and iq.assess_quality_using_zncc(flat, img) == 0
    assert (iq.make_normalized_intensity_map(flat) == 255).all()  # original quirk
