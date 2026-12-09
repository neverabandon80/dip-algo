"""Golden tests for the variational optical flow port (``VariationalOF`` / ``VarFlow``).

All outputs are compared exactly, including the float32 flow fields U and V (emitted by
the harness override of OPTICAL_FLOW:2): every step runs in the same float32 precision
and order as the original, and the OpenCV steps are the same cv2 calls, so no tolerance
is needed (``TOLERANCES`` is empty on purpose).
"""
import numpy as np
import pytest

from dip_algo.motion_stereo import variational_of as vo

from ._golden import check_outputs, golden_params, load_inputs


def _run(i):
    color, motion, u, v = vo.run_variational_optical_flow(i.ref_gray, i.tar_gray)
    return {"internal:Color": color, "internal:Motion": motion, "U": u, "V": v}


CASES = {"OPTICAL_FLOW_2": _run}
TOLERANCES: dict = {}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("variational_of", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    got = {k: v for k, v in CASES[case](inp).items() if k in man["outputs"]}  # large U/V not exported
    check_outputs(got, in_dir, man, TOLERANCES)


def test_flow_and_displays_shapes():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (60, 64), dtype=np.uint8)
    b = np.roll(a, 1, axis=1)
    color, motion, u, v = vo.run_variational_optical_flow(a, b)
    assert color.shape == motion.shape == (60, 64, 3) and color.dtype == np.uint8
    assert u.shape == v.shape == (60, 64) and u.dtype == np.float32


def test_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        vo.run_variational_optical_flow(np.zeros((60, 64, 3), np.uint8), np.zeros((60, 64, 3), np.uint8))
    with pytest.raises(ValueError):  # legend would be written outside the image
        vo.run_variational_optical_flow(np.zeros((49, 65), np.uint8), np.zeros((49, 65), np.uint8))
    with pytest.raises(ValueError):
        vo.draw_color_field(np.zeros((60, 60), np.float64), np.zeros((60, 60), np.float64))
    with pytest.raises(ValueError):
        vo.draw_motion_field(np.zeros((60, 60), np.float32), np.zeros((60, 61), np.float32))


def test_flow_parameters_are_passed_on():
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 256, (2, 60, 64), dtype=np.uint8)
    params = {"max_level": 2, "start_level": 1, "n1": 1, "n2": 3, "rho": 1.5, "alpha": 800.0, "sigma": 1.0}
    u, v = vo.run_variational_optical_flow(a, b, **params)[2:]
    u2, v2 = vo.calculate_flow(a, b, **params)
    np.testing.assert_array_equal(u, u2)
    np.testing.assert_array_equal(v, v2)
