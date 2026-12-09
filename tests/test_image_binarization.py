"""Golden tests of ``dip_algo.segmentation.image_binarization`` (IMAGE_BINARIZATION driver cases).

All outputs are uint8 and must match exactly (no TOLERANCES). Every case receives the
driver's gray plane (``i.gray``).
"""
import numpy as np
import pytest

from dip_algo.segmentation import image_binarization as ib

from ._golden import check_outputs, golden_params, load_inputs


def _one(name, fn):
    return lambda i: {name: fn(i.gray)}


CASES = {
    "IMAGE_BINARIZATION_1": _one("Sauvolar_Binary_Video", ib.run_integral_sauvola),
    "IMAGE_BINARIZATION_2": _one("Bernsen_Binary_Video", ib.run_bernsen),
    "IMAGE_BINARIZATION_3": _one("Niblack_Binary_Video", ib.run_niblack),
    "IMAGE_BINARIZATION_4": _one("Phansalkar_Threshold_Binary_Video", ib.run_integral_phansalkar),
    "IMAGE_BINARIZATION_5": _one("Otsu_Binary_Video", ib.run_otsu),
    "IMAGE_BINARIZATION_6": _one("Kittler_Binary_Video", ib.run_kittler),
    "IMAGE_BINARIZATION_7": _one("Ridler_Binary_Video", ib.run_ridler),
    "IMAGE_BINARIZATION_8": _one("Tsai_Binary_Video", ib.run_tsai),
    "IMAGE_BINARIZATION_9": _one("Huang_Binary_Video", ib.run_huang),
    "IMAGE_BINARIZATION_11": _one("Li_Binary_Video", ib.run_li),
    "IMAGE_BINARIZATION_12": _one("Yen_Binary_Video", ib.run_yen),
    "IMAGE_BINARIZATION_13": _one("Kapur_Binary_Video", ib.run_kapur),
    "IMAGE_BINARIZATION_15": _one("Anjos_Binary_Video", ib.run_anjos),
    "IMAGE_BINARIZATION_16": _one("Prewitt_Binary_Video", ib.run_prewitt),
    "IMAGE_BINARIZATION_17": _one("Glasbey_Binary_Video", ib.run_glasbey),
    "IMAGE_BINARIZATION_18": _one("Doyle_Binary_Video", ib.run_doyle),
    "IMAGE_BINARIZATION_19": _one("Zack_Binary_Video", ib.run_zack),
    "IMAGE_BINARIZATION_20": _one("Shanbhag_Binary_Video", ib.run_shanbhag),
    "IMAGE_BINARIZATION_21": _one("Fixed_Threshold_Binary_Video", lambda g: ib.run_fixed_thresholding(g, 127)),
    "IMAGE_BINARIZATION_22": _one("Hysteresis_Threshold_Binary_Video", ib.run_hysteresis_thresholding),
    "IMAGE_BINARIZATION_23": _one("Savakis_Binary_Video", lambda g: ib.run_thresholding_using_savakis(g, 3, 1)),
    "IMAGE_BINARIZATION_29": _one("Modified_Otsu_Thresholded_Video", ib.run_modified_otsu_thresholding),
    "IMAGE_BINARIZATION_31": _one("Local_Block_Mean_Thresholded_Video", ib.run_thresholding_based_local_block_mean),
    "IMAGE_BINARIZATION_37": _one("Thresholded_Video(Using Local Mean Comparison)", lambda g: ib.run_thresholding_using_local_mean(g, 0)),
}


_HEAP = ("the original reads its first 256 'histogram' bytes past the end of the 48-byte "
         "harness frame buffer (heap contents); the port uses the zero-filled 720x480 frame "
         "buffer of the original application")
# Documented, unresolvable mismatches (undefined behavior of the original in the harness).
XFAIL = {
    ("IMAGE_BINARIZATION_16", "tiny_8x6"): _HEAP,
    ("IMAGE_BINARIZATION_17", "tiny_8x6"): _HEAP,
}


def _params():
    out = []
    for p in golden_params("image_binarization", CASES):
        case, in_dir, layout = p.values
        reason = XFAIL.get((case, in_dir.name))
        marks = [pytest.mark.xfail(strict=True, reason=reason)] if reason else []
        out.append(pytest.param(case, in_dir, layout, id=p.id, marks=marks))
    return out


@pytest.mark.parametrize("case,in_dir,layout", _params())
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    check_outputs(CASES[case](inp), in_dir, man)


def test_rejects_wrong_inputs():
    with pytest.raises(ValueError):
        ib.run_otsu(np.zeros((4, 4, 3), np.uint8))
    with pytest.raises(ValueError):
        ib.run_thresholding_using_local_mean(np.zeros((4, 721), np.uint8))
    with pytest.raises(ValueError):
        ib.run_thresholding_using_savakis(np.zeros((8, 8), np.uint8), 3, 9)


def test_fixed_thresholding_extreme_thresholds():
    g = np.arange(256, dtype=np.uint8).reshape(16, 16)
    assert (ib.run_fixed_thresholding(g, -2147483648) == 255).all()
    assert (ib.run_fixed_thresholding(g, 255) == 0).all()
    np.testing.assert_array_equal(ib.run_fixed_thresholding(g, 127), np.where(g > 127, 255, 0).astype(np.uint8))


@pytest.mark.parametrize("a,b,m,threshold", [(7, 13, 255, 130), (3, 29, 100, 130), (1, 5, 40, 129),
                                             (11, 2, 200, 129), (0, 1, 255, 141), (5, 50, 9, 114)])
def test_renyi_entropy(a, b, m, threshold):  # thresholds computed by the original function
    y, x = np.mgrid[:30, :40]
    img = ((a * x * x + b * y + x * y) % (m + 1)).astype(np.uint8)
    assert ib.find_threshold_based_on_renyi_entropy(img) == threshold
    out = ib.run_kapur(img, ib.ImageBinarizationConfig(KAPUR_ENTROPY_METHOD=2))
    np.testing.assert_array_equal(out, np.where(img > threshold, 255, 0))
