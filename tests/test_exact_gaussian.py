"""Golden tests of ``dip_algo.filtering.exact_gaussian`` (IMAGE_REPRESENTATION case 24); exact match.

The driver runs the methods on the half-size image. On ``tiny_8x6`` (half size 4x3) the original's
sampled-kernel convolution reads outside its buffer; those three results are stored but not
compared.
"""
import numpy as np
import pytest

from dip_algo.filtering import exact_gaussian as eg
from dip_algo._dct import dct2_2d, dct3_2d

from ._golden import check_outputs, golden_params, load_inputs


def _case(i):
    half = i.reduced_gray
    out = {"internal:DFT Convolution Image": eg.run_discrete_fourier_transform_convolution(half),
           "internal:DCT Convolution Image": eg.run_discrete_cosine_transform_convolution(half)}
    for name, fn in (("Sampled_Kernel", eg.run_sampled_gaussian_kernel_convolution),
                     ("Lindeberg_Smoothing", eg.run_lindeberg_smoothing)):
        direct, iterated = fn(half)
        if name == "Sampled_Kernel" and min(half.shape) < 8:
            continue
        out |= {f"internal:{name}:Temporary Image": iterated, f"internal:{name}: Direct Image": direct,
                f"internal:{name}: Iterated Image": iterated}
    return out


CASES = {"IMAGE_REPRESENTATION_24": _case}
METHODS = (eg.run_sampled_gaussian_kernel_convolution, eg.run_lindeberg_smoothing,
           eg.run_discrete_fourier_transform_convolution, eg.run_discrete_cosine_transform_convolution)


@pytest.mark.parametrize("case,in_dir,layout", golden_params("exact_gaussian", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    check_outputs(CASES[case](inp), in_dir, man)


@pytest.mark.parametrize("fn", METHODS)
def test_constant_images_and_errors(fn):
    for shape in ((1, 1), (2, 3), (4, 9)):
        assert (np.array(fn(np.full(shape, 50, np.uint8))) == 178).all()  # offset of 128
    with pytest.raises(ValueError):
        fn(np.zeros((0, 4), np.uint8))
    with pytest.raises(ValueError):
        fn(np.zeros((4, 4, 3), np.uint8))


def test_lindeberg_gamma_range():
    with pytest.raises(ValueError):
        eg.run_lindeberg_smoothing(np.zeros((4, 4), np.uint8), eg.ExactGaussianConfig(LINDEBERG_GAMMA=1.5))


@pytest.mark.parametrize("h,w", [(1, 1), (1, 2), (2, 3), (3, 4), (5, 6), (7, 8)])
def test_dct_matches_fftw_definition(h, w):
    x = np.random.default_rng(h * 10 + w).random((h, w))

    def redft10(n):
        j, k = np.arange(n), np.arange(n)[:, None]
        return 2 * np.cos(np.pi * (j + 0.5) * k / n)

    def redft01(n):
        j, k = np.arange(n), np.arange(n)[:, None]
        m = 2 * np.cos(np.pi * j * (k + 0.5) / n)
        m[:, 0] = 1
        return m

    np.testing.assert_allclose(dct2_2d(x), redft10(h) @ x @ redft10(w).T, atol=1e-12)
    np.testing.assert_allclose(dct3_2d(x), redft01(h) @ x @ redft01(w).T, atol=1e-12)
