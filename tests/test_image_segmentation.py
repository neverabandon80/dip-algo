"""Golden tests of ``dip_algo.segmentation.image_segmentation`` (IMAGE_SEGMENTATION case 5).

All outputs are uint8 and must match exactly (no TOLERANCES). The case receives the
driver's half-size color frame (``cvResize`` with ``CV_INTER_LINEAR``), reproduced
with cv2 here and checked against the captured ``Half_Color_Video``.
"""
import cv2
import numpy as np
import pytest

from dip_algo.segmentation import image_segmentation as seg

from ._golden import check_outputs, golden_params, load_inputs


def _half_color(a):
    """Driver preprocessing of case 5: ``cvResize(mColorImageForAlgo, mHalfColorImageForAlgo)``."""
    h, w = a.shape[:2]
    hw, hh = w >> 1, h >> 1
    return cv2.resize(np.ascontiguousarray(a), (hw, hh), fx=hw / w, fy=hh / h, interpolation=cv2.INTER_LINEAR)


def _case5(i):
    half = _half_color(i.a)
    return {"Half_Color_Video": half, "Half_Color_Segmented_Video(Using K-Means)": seg.color_segmentation_using_kmeans(half)[0]}


CASES = {
    "IMAGE_SEGMENTATION_5": _case5,
}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("image_segmentation", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    check_outputs(CASES[case](inp), in_dir, man)


def test_kmeans_without_cluster_raises():
    # Two colors with 50 % each: no bin below 10 % -> K = 0 (the original crashes).
    img = np.zeros((4, 4, 3), np.uint8)
    img[:2] = 255
    with pytest.raises(ValueError):
        seg.color_segmentation_using_kmeans(img)


def test_rejects_wrong_inputs():
    with pytest.raises(ValueError):
        seg.color_segmentation_using_kmeans(np.zeros((4, 4), np.uint8))


def test_kmeans_without_small_color_bins():
    img = np.random.default_rng(0).integers(0, 256, (30, 40, 3), dtype=np.uint8)
    with pytest.raises(ValueError):  # no bin holds less than 0 % of the pixels
        seg.color_segmentation_using_kmeans(img, max_bin_ratio=0.0)
    assert seg.color_segmentation_using_kmeans(img, max_bin_ratio=0.5)[0].shape == img.shape
