"""Golden tests of ``dip_algo.enhancement.multi_scale_retinex`` (IMAGE_ENHANCEMENT case 6); exact match."""
import numpy as np
import pytest

from dip_algo.enhancement import multi_scale_retinex as mr

from ._golden import check_outputs, golden_params, load_inputs

CASES = {"IMAGE_ENHANCEMENT_6": lambda i: {"Multi-Scale Retinex Color Restored Video": mr.run_multi_scale_retinex(i.a)}}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("multi_scale_retinex", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    got = CASES[case](inp)
    assert set(got) == set(man["outputs"])
    check_outputs(got, in_dir, man)


def test_errors():
    with pytest.raises(ValueError):
        mr.run_multi_scale_retinex(np.zeros((481, 720, 3), np.uint8))
    with pytest.raises(ValueError):
        mr.run_multi_scale_retinex(np.zeros((8, 8, 3), np.uint8), mr.MultiScaleRetinexConfig(NSCALES=9))
