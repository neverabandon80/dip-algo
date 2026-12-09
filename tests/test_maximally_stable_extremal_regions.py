"""Golden tests of ``dip_algo.edges_features.maximally_stable_extremal_regions`` (MSER_PROCESSING case 1).

The driver copies the gray plane into ``mGrayCopyImage`` and calls
``ExtractMaximallyStableExtremalRegions(mGrayImage, mGrayCopyImage, w, h)``. Besides the
captured window, the harness override (case_overrides.inc) records the region lists of
both passes (the window only shows the drawn ellipses):

* ``regions8`` / ``regions4``: float64 rows ``{N, 0, ...}`` then ``{level, pixel, area,
  moments[0..4], variation}`` per region in output order (8-connected pass on the gray
  image / 4-connected pass on the inverted image).

All outputs, including the float64 moments and variations, must match exactly (no
TOLERANCES): the moments are sums of integers accumulated in the original order and the
variation is one double division. All outputs were identical in a second run of the same
harness binary (deterministic).
"""
import numpy as np
import pytest

from dip_algo.edges_features import maximally_stable_extremal_regions as mser

from ._golden import check_outputs, golden_params, load_inputs


def _table(r):
    rows = np.zeros((r.size + 1, 9), np.float64)
    rows[0, 0] = r.size
    rows[1:, 0] = r["level"]
    rows[1:, 1] = r["pixel"]
    rows[1:, 2] = r["area"]
    rows[1:, 3:8] = r["moments"]
    rows[1:, 8] = r["variation"]
    return rows


def _case1(i):
    r = mser.extract_maximally_stable_extremal_regions(i.gray)
    return {"Extracted MSER Result Video": r.result_image,
            "regions8": _table(r.regions8), "regions4": _table(r.regions4)}


CASES = {
    "MSER_PROCESSING_1": _case1,
}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("maximally_stable_extremal_regions", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    got = CASES[case](inp)
    assert set(got) == set(man["outputs"])
    check_outputs(got, in_dir, man)


def test_input_not_modified_and_result_image():
    rng = np.random.default_rng(1)
    g = rng.integers(0, 256, (30, 40), dtype=np.uint8)
    g0 = g.copy()
    r = mser.extract_maximally_stable_extremal_regions(g)
    np.testing.assert_array_equal(g, g0)  # the original inverts its input in place
    canvas = np.zeros_like(g)
    r2 = mser.extract_maximally_stable_extremal_regions(g, canvas)
    assert not canvas.any()
    drawn = r2.result_image
    assert set(np.unique(drawn)) <= {0, 127, 255}
    np.testing.assert_array_equal(r.result_image[drawn == 0], g[drawn == 0])


def test_single_dark_blob():
    g = np.full((40, 50), 200, np.uint8)
    g[10:20, 15:30] = 20
    r8 = mser.msers(g, 2, 0.0005, 0.1, 0.5, 0.5, True)
    assert r8.size == 1
    assert r8["area"][0] == 150 and r8["level"][0] == 20
    np.testing.assert_array_equal(r8["moments"][0, :2], [150 * 22.0, 150 * 14.5])


def test_constant_and_tiny_images():
    for shape in ((1, 1), (1, 7), (5, 1), (6, 8)):
        g = np.full(shape, 9, np.uint8)
        r = mser.extract_maximally_stable_extremal_regions(g)
        assert r.result_image.shape == shape


def test_many_regions_pool_bound():
    # Many pool regions (the original's pool_ doubles from 256 many times; here the pool is
    # preallocated at the 2 * H * W + 2 bound) and deep component stacks (all 256 levels).
    # Run with NUMBA_BOUNDSCHECK=1 to check the bounds of the pool, stack and heap arrays.
    yy, xx = np.mgrid[0:480, 0:720]
    g = (((yy // 4) * 37 + (xx // 4) * 11) % 256).astype(np.uint8)
    r = mser.extract_maximally_stable_extremal_regions(g)
    assert r.regions8.size > 0 and r.regions4.size > 0
    # Every pixel at a distinct strict local minimum (single-pixel regions everywhere).
    g2 = np.where((yy + xx) % 2 == 0, 0, 255).astype(np.uint8)
    mser.extract_maximally_stable_extremal_regions(g2[:100, :120])
    # Monotone ramps: the component stack holds all 256 levels plus the dummy.
    ramp = (np.arange(256 * 3) // 3).astype(np.uint8)[None, :].repeat(3, 0)
    for img in (ramp, ramp[:, ::-1], ramp.T):
        mser.extract_maximally_stable_extremal_regions(np.ascontiguousarray(img))


def test_rejects_wrong_inputs():
    g = np.zeros((8, 8), np.uint8)
    with pytest.raises(ValueError):
        mser.extract_maximally_stable_extremal_regions(np.zeros((8, 8, 3), np.uint8))
    with pytest.raises(ValueError):
        mser.extract_maximally_stable_extremal_regions(g, np.zeros((8, 9), np.uint8))
    with pytest.raises(ValueError):
        mser.extract_maximally_stable_extremal_regions(np.zeros((0, 5), np.uint8))
    with pytest.raises(ValueError, match="asserts"):
        mser.extract_maximally_stable_extremal_regions(g, config=mser.MaximallyStableExtremalRegionsConfig(DELTA=0))
    with pytest.raises(ValueError, match="asserts"):
        mser.msers(g, min_diversity=1.0)
    with pytest.raises(ValueError, match="asserts"):
        mser.msers(g, min_area=0.6, max_area=0.5)
    with pytest.raises(ValueError, match="accumulate"):
        mser.msers(np.zeros((1, 46342), np.uint8))
    mser.msers(np.zeros((1, 46341), np.uint8))  # x * x = 46340**2 still fits in int
