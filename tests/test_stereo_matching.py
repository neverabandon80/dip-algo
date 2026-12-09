"""Golden tests of ``dip_algo.motion_stereo.stereo_matching`` (STEREO_MATCHING cases 1 to 6); exact match.

Case 2 (NCC): the original uses an uninitialized correlation for windows without contrast. Its
windows ("internal:...") are frozen snapshots and are not compared; "zero_init:..." was made
with that variable set to 0, like the port."""
import numpy as np
import pytest

from dip_algo.motion_stereo import stereo_matching as sm

from ._golden import check_outputs, golden_params, load_inputs

LEFT_SEARCH = {"NCC": sm.run_stereo_matching_using_ncc, "MAD": sm.run_stereo_matching_using_mad,
               "SAD": sm.run_stereo_matching_using_sad, "SSD": sm.run_stereo_matching_using_ssd,
               "NSSD": sm.run_stereo_matching_using_nssd}


def _local_search(i):
    return {"internal:Disparity Map(Using Fast ZNCC)":
            sm.run_stereo_matching_using_local_search(i.ref_gray, i.tar_gray)}


def _left_search(name):
    prefix = "zero_init" if name == "NCC" else "internal"

    def run(i):
        disparity, matched = LEFT_SEARCH[name](i.ref_gray, i.tar_gray)
        return {f"{prefix}:Disparity Map(Using {name})": disparity,
                f"{prefix}:Matched Image(Corresponding Point: White)": matched}
    return run


CASES = {"STEREO_MATCHING_1": _local_search,
         **{f"STEREO_MATCHING_{n}": _left_search(name) for n, name in enumerate(LEFT_SEARCH, 2)}}
TOLERANCES: dict = {}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("stereo_matching", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    check_outputs(CASES[case](inp), in_dir, man, TOLERANCES)


def _noise(shape=(60, 80), seed=0):
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def test_local_search_finds_a_shift():
    right = _noise()
    left = np.roll(right, 7, axis=1)  # window of the right image at x is at x + 7 in the left one
    out = sm.run_stereo_matching_using_local_search(left, right)
    inner = out[2:-2, 40:60]
    assert (inner == inner[0, 0]).all()


@pytest.mark.parametrize("name", ["MAD", "SAD", "SSD", "NSSD"])
def test_left_search_finds_a_shift(name):
    left = _noise()
    disparity, matched = LEFT_SEARCH[name](left, np.roll(left, -4, axis=1))
    inner = np.s_[13:-13, 20:60]
    assert (matched[inner] == 255).all() and (disparity[inner] == 1).all()  # all -4: |-4 - max| + 1


def test_ncc_without_contrast_matches_nothing():
    a = np.full((60, 80), 90, np.uint8)
    disparity, matched = sm.run_stereo_matching_using_ncc(a, _noise())
    assert not disparity.any() and not matched.any()


def test_ncc_rejects_a_correlation_above_one():
    a = _noise((60, 80), 3) // 64 + 100  # low contrast, equal windows
    with pytest.raises(ValueError):
        sm.run_stereo_matching_using_ncc(a, a)


def test_small_images_have_no_matches():
    for shape in ((26, 80), (80, 26), (4, 4), (1, 1)):
        a = _noise(shape)
        for run in LEFT_SEARCH.values():
            assert not run(a, a)[0].any() and not run(a, a)[1].any()
    for shape in ((4, 30), (30, 4), (1, 1)):
        a = _noise(shape)
        assert not sm.run_stereo_matching_using_local_search(a, a).any()


@pytest.mark.parametrize("run", [sm.run_stereo_matching_using_local_search, *LEFT_SEARCH.values()])
def test_arguments(run):
    a, b = _noise(seed=4), _noise(seed=5)
    a0, b0 = a.copy(), b.copy()
    run(a, b)
    assert np.array_equal(a, a0) and np.array_equal(b, b0)
    with pytest.raises(ValueError):
        run(a, b[:, 1:])
    with pytest.raises(ValueError):
        run(np.dstack([a, a, a]), np.dstack([a, a, a]))
