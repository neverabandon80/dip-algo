"""Golden tests of ``dip_algo.motion_stereo.combined_local_global_of`` (OPTICAL_FLOW case 1); exact match,
including the float64 flow fields U and V."""
import numpy as np
import pytest

from dip_algo.motion_stereo import combined_local_global_of as clg

from ._golden import check_outputs, golden_params, load_inputs


def _run(i):
    horizontal, vertical, u, v = clg.run_combined_local_global_optical_flow(i.ref_gray, i.tar_gray)
    return {"internal:Horizontal Component Image": horizontal, "internal:Vertical Component Image": vertical,
            "U": u, "V": v}


CASES = {"OPTICAL_FLOW_1": _run}
TOLERANCES: dict = {}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("combined_local_global_of", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    got = {k: v for k, v in CASES[case](inp).items() if k in man["outputs"]}  # large U/V not exported
    check_outputs(got, in_dir, man, TOLERANCES)


def test_identical_images_have_no_flow():
    a = np.random.default_rng(0).integers(0, 256, (40, 50), dtype=np.uint8)
    horizontal, vertical, u, v = clg.run_combined_local_global_optical_flow(a, a)
    assert not horizontal.any() and not vertical.any() and not u.any() and not v.any()


def test_inputs_are_not_modified():
    a = np.random.default_rng(1).integers(0, 256, (40, 50), dtype=np.uint8)
    b = np.roll(a, 1, axis=1)
    a0, b0 = a.copy(), b.copy()
    clg.run_combined_local_global_optical_flow(a, b)
    assert np.array_equal(a, a0) and np.array_equal(b, b0)


def test_smallest_size():
    clg.calculate_flow(np.zeros((26, 26), np.uint8), np.zeros((26, 26), np.uint8))
    for shape in ((25, 26), (26, 25)):  # coarsest level 10 < 11 (kernel of rho 5)
        with pytest.raises(ValueError):
            clg.calculate_flow(np.zeros(shape, np.uint8), np.zeros(shape, np.uint8))


def test_rejects_invalid_arguments():
    a = np.zeros((40, 40), np.uint8)
    with pytest.raises(ValueError):
        clg.calculate_flow(a, np.zeros((40, 41), np.uint8))
    with pytest.raises(ValueError):
        clg.calculate_flow(np.zeros((40, 40, 3), np.uint8), np.zeros((40, 40, 3), np.uint8))
    with pytest.raises(ValueError):
        clg.calculate_flow(a, a, clg.CombinedLocalGlobalOFConfig(CLG_OF_ALPHA=0.0))
