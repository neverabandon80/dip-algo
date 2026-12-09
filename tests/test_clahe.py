"""Golden tests of ``dip_algo.enhancement.clahe`` (IMAGE_ENHANCEMENT case 1); exact match.

The goldens come from the original with one expression changed to its 32-bit meaning (the original
crashes in a 64-bit process). It asserts even image sizes, so the odd-sized inputs have no golden.
``reference_32bit.npz`` holds results of the unmodified original compiled as a 32-bit program, for
small sizes including height 2 (where the 64-bit build still crashes).
"""
import numpy as np
import pytest

from dip_algo.enhancement import clahe

from ._golden import GOLDEN, check_outputs, golden_params, load_inputs

CASES = {"IMAGE_ENHANCEMENT_1": lambda i: {"Contrast_Limited_Adaptive_Histogram_Equalized_Video": clahe.run_clahe(i.gray)}}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("clahe", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    got = CASES[case](inp)
    assert set(got) == set(man["outputs"])
    check_outputs(got, in_dir, man)


_REF = np.load(GOLDEN / "clahe" / "reference_32bit.npz", allow_pickle=False)


@pytest.mark.parametrize("size", [k[3:] for k in _REF.files if k.startswith("in_")])
def test_32bit_reference(size):
    np.testing.assert_array_equal(clahe.run_clahe(_REF[f"in_{size}"]), _REF[f"out_{size}"])


@pytest.mark.parametrize("shape,kw", [((8, 9), {}), ((9, 8), {}), ((8, 8), {"X_DIVS": 1}), ((8, 8), {"BIN_NUM": 257}),
                                      ((8, 8), {"CLIMP_LIMIT": 1.0}), ((8, 8), {"MIN_VAL": 255}),
                                      ((8, 8), {"MIN_VAL": 1})])
def test_errors(shape, kw):
    with pytest.raises(ValueError):
        clahe.run_clahe(np.zeros(shape, np.uint8), clahe.ClaheConfig(**kw))


def test_input_is_not_modified():
    img = np.random.default_rng(0).integers(0, 256, (16, 16), dtype=np.uint8)
    before = img.copy()
    clahe.run_clahe(img)
    np.testing.assert_array_equal(img, before)
