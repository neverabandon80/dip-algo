"""Golden tests of ``dip_algo.basic.image_pyramid_generation`` (IMAGE_PYRAMID_GENERATION:1).

The original pyramid has fixed 720x480 levels (see the module docstring), so the only
golden set is the 720x480 synthetic image (``design720``). All four levels are uint8:
exact match, no tolerances.

For smaller images the original copies 720*480 bytes from a smaller heap buffer, so its levels
contain heap garbage and cannot be reproduced. The port raises ``ValueError`` for them, and the case function
skips such inputs.
"""
import numpy as np
import pytest

from dip_algo.basic import image_pyramid_generation as ipg

from ._golden import check_outputs, golden_params, load_inputs


def _case1(i):
    if i.gray.shape != (480, 720):
        pytest.skip("original reads past its input buffer for non-720x480 input (heap garbage in golden)")
    names = [f"Level_{k}_Pyramid_Video" for k in range(4)]
    return dict(zip(names, ipg.make_basic_image_pyramid(i.gray)))


CASES = {"IMAGE_PYRAMID_GENERATION_1": _case1}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("image_pyramid_generation", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    check_outputs(CASES[case](inp), in_dir, man)


def test_half_size_truncating_average():
    src = np.array([[0, 1, 255, 255, 7], [2, 2, 255, 254, 7], [9, 9, 9, 9, 9]], np.uint8)
    np.testing.assert_array_equal(ipg.make_half_size_image_for_pyramid(src), [[1, 254]])


def test_rejects_other_sizes():
    with pytest.raises(ValueError):
        ipg.make_basic_image_pyramid(np.zeros((48, 64), np.uint8))
    with pytest.raises(ValueError):
        ipg.make_basic_image_pyramid(np.zeros((481, 720), np.uint8))
    with pytest.raises(ValueError):
        ipg.make_basic_image_pyramid(np.zeros((480, 720, 3), np.uint8))
