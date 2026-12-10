"""Evidence for ``run_distance_transform_using_sampled_function(..., compat="fixed")``.

The definition of the module docstring, evaluated by brute force,

    D(p) = sqrt(min_q (f(q) + |p - q|^2)),  f = pixel values,

normalized to 0..255 with the true minimum and maximum (float32 scale and truncation as in the
original). The original also misses the minimum when the values never decrease in scan order
(ramp tests). Every q with |p - q|^2 > 255 is left out: q = p already
gives f(p) <= 255, so such a q cannot be the minimum and the result is exact.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

from dip_algo.morphology import distance_transform as dt

sys.path.insert(0, str(Path(__file__).parents[2] / "benchmarks"))
import synthetic_inputs as syn  # noqa: E402

F32 = np.float32


def _brute_squared(f):
    """min over q of f(q) + |p - q|^2, by trying every offset with |offset|^2 <= 255."""
    h, w = f.shape
    big = np.int64(1) << 40
    pad = np.full((h + 30, w + 30), big, np.int64)
    pad[15:15 + h, 15:15 + w] = f
    best = f.astype(np.int64)
    for dy in range(-15, 16):
        for dx in range(-15, 16):
            if dy * dy + dx * dx <= 255:
                best = np.minimum(best, pad[15 + dy:15 + dy + h, 15 + dx:15 + dx + w] + dy * dy + dx * dx)
    return best


def _normalize(dist):
    """(dist - min) * (255 / (max - min)) in float32, truncated as (unsigned char)SAT_UCHAR."""
    mn, mx = F32(dist.min()), F32(dist.max())
    if mn == mx:
        return np.zeros(dist.shape, np.uint8)
    ret = ((dist - mn).astype(F32) * F32(F32(255.0) / F32(mx - mn))).astype(F32)
    t = np.trunc(ret.astype(np.float64)).astype(np.int64)
    return np.where((t & 0xFFFFFFFF) <= 255, t & 0xFF, np.where(ret > 0, 255, 0)).astype(np.uint8)


def _definition(f):
    return _normalize(np.sqrt(_brute_squared(f).astype(F32)))


def _random_binary(h, w, seed):
    return np.where(np.random.default_rng(seed).random((h, w)) < 0.15, 0, 255).astype(np.uint8)


_BINARY_720 = np.where(syn.bench_single(False) < 128, 0, 255).astype(np.uint8)

INPUTS = {
    "random_7x5": lambda: _random_binary(5, 7, 1),
    "random_16x9": lambda: _random_binary(9, 16, 2),
    "random_33x17": lambda: _random_binary(17, 33, 3),
    "crop_33x17_of_720x480": lambda: _BINARY_720[300:317, 370:403].copy(),
    "crop_64x48_of_720x480": lambda: _BINARY_720[300:348, 370:434].copy(),
    "binary_720x480": lambda: _BINARY_720,
    "gray_720x480": lambda: syn.bench_single(False),
    # values that never decrease in scan order (the original misses the minimum)
    "vertical_ramp_33x17": lambda: np.repeat(np.arange(0, 17 * 15, 15, dtype=np.uint8)[:, None], 33, axis=1),
    "horizontal_ramp_33x1": lambda: np.arange(0, 33 * 7, 7, dtype=np.uint8)[None, :],
    "horizontal_ramp_33x17": lambda: np.repeat(np.arange(0, 33 * 7, 7, dtype=np.uint8)[None, :], 17, axis=0),
}


@pytest.mark.parametrize("name", INPUTS)
def test_brute_force_definition(name):
    f = INPUTS[name]()
    np.testing.assert_array_equal(dt.run_distance_transform_using_sampled_function(f, compat="fixed"), _definition(f))


@pytest.mark.parametrize("name", ["random_7x5", "random_33x17", "binary_720x480",
                                  "vertical_ramp_33x17", "horizontal_ramp_33x1"])
def test_original_differs_from_the_definition(name):
    """The comparison is sharp enough to see the original's column-indexing quirk."""
    f = INPUTS[name]()
    assert not np.array_equal(dt.run_distance_transform_using_sampled_function(f), _definition(f))


def test_hand_single_zero():
    # 3x3 of 255 with 0 at the center: squared distances are 0 at the center, 1 at the
    # 4-neighbors and 2 at the corners (f = 255 elsewhere is larger). sqrt: 0, 1, 1.4142135.
    # Normalization (the original's, in float32, truncated): min 0, max sqrt(2),
    # scale 255 / sqrt(2): 1 -> 180.31 -> 180; sqrt(2) -> 254.99998 -> 254.
    f = np.full((3, 3), 255, np.uint8)
    f[1, 1] = 0
    want = np.array([[254, 180, 254], [180, 0, 180], [254, 180, 254]], np.uint8)
    np.testing.assert_array_equal(dt.run_distance_transform_using_sampled_function(f, compat="fixed"), want)


def test_constant_image_is_zero():
    # max == min: the original's memset(0) branch (unreachable with its min/max search).
    f = np.full((5, 7), 80, np.uint8)
    assert not dt.run_distance_transform_using_sampled_function(f, compat="fixed").any()
