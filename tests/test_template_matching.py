"""Golden tests of ``dip_algo.edges_features.template_matching`` (TEMPLATE_MATCHING cases 1-2).

Outputs: the displayed result image (uint8, exact) and two explicit outputs added by the
harness override, compared exactly (float32, no tolerance: same float32 operation order
as the original): ``match`` = (x, y, correlation) of the driver call and ``match_crop``
= the same for the template crop ``tar[h/4 : h/4 + h/2, w/4 : w/4 + w/2]`` (the
synthetic pair has equal sizes, so the driver call itself tests no position).
"""
import numpy as np
import pytest

from dip_algo.edges_features import template_matching as tm

from ._golden import check_outputs, golden_params, load_inputs


def _crop(t):
    h, w = t.shape
    return t[h // 4 : h // 4 + h // 2, w // 4 : w // 4 + w // 2]


def _case(run, find, window):
    def f(i):
        res, x, y, c = run(i.ref_gray, i.tar_gray, i.a)
        cx, cy, cc = find(i.ref_gray, _crop(i.tar_gray))
        return {window: res,
                "match": np.array([[x, y, c]], np.float32),
                "match_crop": np.array([[cx, cy, cc]], np.float32)}
    return f


CASES = {
    "TEMPLATE_MATCHING_1": _case(tm.run_template_matching_using_ncc, tm.find_correlation_using_ncc, "internal:NCC Result"),
    "TEMPLATE_MATCHING_2": _case(tm.run_template_matching_using_ngc, tm.find_correlation_using_ngc, "internal:NGC Result"),
}

# Timed by benchmarks/bench.py: the driver call only (the C++ timing does not include the extra searches).
BENCH_CASES = {
    "TEMPLATE_MATCHING_1": lambda i: tm.run_template_matching_using_ncc(i.ref_gray, i.tar_gray, i.a),
    "TEMPLATE_MATCHING_2": lambda i: tm.run_template_matching_using_ngc(i.ref_gray, i.tar_gray, i.a),
}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("template_matching", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    check_outputs(CASES[case](inp), in_dir, man)


def test_finds_embedded_template():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (40, 50), dtype=np.uint8)
    t = img[11:21, 17:29].copy()
    for find in (tm.find_correlation_using_ncc, tm.find_correlation_using_ngc):
        x, y, _ = find(img, t)
        assert (x, y) == (17, 11)


def test_rejects_wrong_inputs():
    with pytest.raises(ValueError):
        tm.find_correlation_using_ncc(np.zeros((4, 4), np.uint8), np.zeros((5, 5), np.uint8))
    with pytest.raises(ValueError):
        tm.find_correlation_using_ngc(np.zeros((4, 4, 3), np.uint8), np.zeros((2, 2), np.uint8))
    with pytest.raises(ValueError):
        tm.run_template_matching_using_ncc(np.zeros((8, 8), np.uint8), np.zeros((2, 2), np.uint8), np.zeros((8, 8), np.uint8))
