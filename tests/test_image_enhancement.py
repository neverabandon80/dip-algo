"""Golden tests of ``dip_algo.enhancement.image_enhancement`` (IMAGE_ENHANCEMENT cases 3-5, 7-20, 31).

All outputs are uint8 and must match exactly. Case 18 has no golden for ``tiny_8x6``: with
fewer than 100 reference-white pixels the original crashes (double free); the port raises
``ValueError``.
"""
import numpy as np
import pytest

from dip_algo.enhancement import image_enhancement as ie

from ._golden import check_outputs, golden_params, load_inputs


def _one(name, fn):
    return lambda i: {name: fn(i.gray)}


CASES = {
    "IMAGE_ENHANCEMENT_3": _one("Histogram_Normalized_Ver.1_Video", ie.run_histogram_normalization_ver1),
    "IMAGE_ENHANCEMENT_4": _one("Histogram_Normalized_Ver.2_Video", ie.run_histogram_normalization_ver2),
    "IMAGE_ENHANCEMENT_5": _one("Histogram_Equalized_Video", ie.run_histogram_equalization),
    "IMAGE_ENHANCEMENT_7": _one("Histogram_Hyperbolized_Video", ie.run_histogram_hyperbolization),
    "IMAGE_ENHANCEMENT_8": _one("Histogram_Expanded_Video", ie.run_histogram_expansion),
    "IMAGE_ENHANCEMENT_9": _one("Sharpened_Video(Using Spatial Mask)", ie.run_image_sharpening_using_spatial_mask),
    "IMAGE_ENHANCEMENT_10": _one("Histogram_Stretched_Video", ie.run_histogram_stretching),
    "IMAGE_ENHANCEMENT_11": _one("Improved_Histogram_Stretched_Video(Using End-In Search)",
                                 ie.run_histogram_stretching_using_end_in_search),
    "IMAGE_ENHANCEMENT_12": _one("Histogram_Specified_Video", ie.run_histogram_specification),
    "IMAGE_ENHANCEMENT_13": _one("log_Transformed_Video", ie.run_log_transformation),
    "IMAGE_ENHANCEMENT_14": _one("Power_Law_Transformed_Video", ie.run_power_law_transformation),
    "IMAGE_ENHANCEMENT_15": _one("Gamma_Corrected_Video", ie.run_gamma_correction),
    "IMAGE_ENHANCEMENT_16": _one("Histogram_Smoothed_Video(Using Gaussian Weighted Mask)",
                                 ie.run_histogram_smoothing_using_gaussian_weighted_mask),
    "IMAGE_ENHANCEMENT_17": _one("Histogram_Smoothed_Video(Using Local Arithmetic Averaging)",
                                 ie.run_histogram_smoothing_using_local_arithmetic_averaging),
    "IMAGE_ENHANCEMENT_18": lambda i: {"Lighting Compensated Video(Using Reference White)":
                                       ie.run_lighting_compensation_using_reference_white(i.a)},
    "IMAGE_ENHANCEMENT_19": lambda i: {"Lighting Compensated Video(Phil Chen`s Adaptive method)":
                                       ie.run_adaptive_lighting_compenstation(i.a)},
    "IMAGE_ENHANCEMENT_20": _one("Negative_Video", ie.make_negative_image),
    "IMAGE_ENHANCEMENT_31": _one("Auto_Contrast_Video(Using Min/Max Normalization)", ie.run_auto_contrast),
}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("image_enhancement", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    got = CASES[case](inp)
    assert set(got) == set(man["outputs"])
    check_outputs(got, in_dir, man)


def test_constant_images():
    flat = np.full((6, 8), 77, np.uint8)
    for fn in (ie.run_histogram_normalization_ver1, ie.run_histogram_normalization_ver2,
               ie.run_histogram_stretching, ie.run_auto_contrast):
        assert not fn(flat).any()
    assert not ie.run_log_transformation(np.zeros((6, 8), np.uint8)).any()


@pytest.mark.parametrize("kind,mask", [(1, [[0, -1, 0], [-1, 5, -1], [0, -1, 0]]),
                                       (2, [[1, -2, 1], [-2, 5, -2], [1, -2, 1]]),
                                       (3, [[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])])
def test_sharpening_masks(kind, mask):
    img = np.random.default_rng(kind).integers(0, 256, (9, 11), dtype=np.uint8)
    exp = np.zeros_like(img)
    for y in range(1, 8):
        for x in range(1, 10):
            exp[y, x] = np.clip((img[y - 1:y + 2, x - 1:x + 2].astype(int) * mask).sum(), 0, 255)
    got = ie.run_image_sharpening_using_spatial_mask(img, ie.ImageEnhancementConfig(SHARPENING_MASK_TYPE=kind))
    np.testing.assert_array_equal(got, exp)


def test_errors():
    with pytest.raises(ValueError):  # original: double free
        ie.run_lighting_compensation_using_reference_white(np.zeros((6, 8, 3), np.uint8))
    img = np.zeros((6, 8), np.uint8)
    for fn, kw in ((ie.run_histogram_expansion, {"PERCENT_CLIP": 51.0}),
                   (ie.run_histogram_hyperbolization, {"C_VAL": 0.0}),
                   (ie.run_image_sharpening_using_spatial_mask, {"SHARPENING_MASK_TYPE": 4})):
        with pytest.raises(ValueError):
            fn(img, ie.ImageEnhancementConfig(**kw))
