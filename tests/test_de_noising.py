"""Golden tests of ``dip_algo.filtering.de_noising`` (DE_NOISING case 1).

The driver reduces the gray plane to ``(W / 2, H / 2)`` (stored as an input of the tests) and
denoises the reduced image with ``RunDeNoisingUsingDCT``; the captured window is the denoised half image. It must match
exactly (uint8, no TOLERANCES). The output was identical in a second run of the same
harness binary (deterministic).

No golden: synthetic ``extreme_33x17`` (half image 16x8, ``(16 - 15) * (8 - 15) < 0``):
the original throws ``std::length_error``; ``ValueError`` here (tested below).
``tiny_8x6`` (half image 4x3, no 16x16 window) is all zeros in the original (0/0 = NaN
-> ``(int)`` INT_MIN -> ``SAT_UCHAR`` 0) and in this port.
"""
import numpy as np
import pytest

from dip_algo.filtering import de_noising as dn

from ._golden import check_outputs, golden_params, load_inputs


def _case1(i):
    return {"DeNoised_Video(Using DCT)": dn.run_de_noising_using_dct(i.reduced_gray)}


CASES = {
    "DE_NOISING_1": _case1,
}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("de_noising", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    got = CASES[case](inp)
    assert set(got) == set(man["outputs"])
    check_outputs(got, in_dir, man)


def _ref_dct2d(patch, basis, flag):
    """Literal transcription of DCT2D16x16/DCT1D16 (float32, original loop order)."""
    def dct1d(v):
        out = np.zeros(16, np.float32)
        for j in range(16):
            for i in range(16):
                b = basis[j, i] if flag == 1 else basis[i, j]
                out[j] = np.float32(out[j] + np.float32(v[i] * b))
        return out
    tmp1 = np.array([dct1d(patch[j]) for j in range(16)])
    tmp2 = tmp1.T.copy()
    tmp1 = np.array([dct1d(tmp2[j]) for j in range(16)])
    return tmp1.T.copy()


def _ref_denoise(img, th=np.float32(30.0)):
    """Literal (slow) transcription of DCTdenoising + Patches2Image + ConvertVectorToImage."""
    h, w = img.shape
    im = img.astype(np.float32)
    acc = np.zeros((h, w), np.float32)
    wt = np.zeros((h, w), np.float32)
    patches = []
    for j in range(h - 15):
        for i in range(w - 15):
            p = _ref_dct2d(im[j:j + 16, i:i + 16], dn.DCT_BASIS, 1)
            p[np.abs(p) < th] = 0
            patches.append(_ref_dct2d(p, dn.DCT_BASIS, -1))
    k = 0
    for j in range(h - 15):
        for i in range(w - 15):
            acc[j:j + 16, i:i + 16] += patches[k]
            wt[j:j + 16, i:i + 16] += np.float32(1.0)
            k += 1
    v = acc / wt
    r = np.where(v < 0, v - np.float32(0.5), v + np.float32(0.5))
    return np.clip(np.trunc(r).astype(np.int64), 0, 255).astype(np.uint8)


def test_matches_literal_transcription():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (18, 19), dtype=np.uint8)
    np.testing.assert_array_equal(dn.run_de_noising_using_dct(img), _ref_denoise(img))


@pytest.mark.parametrize("shape", [(16, 16), (16, 17), (17, 16), (31, 23), (480, 16)])
def test_edge_sizes_run(shape):
    # Smallest sizes with at least one window; run with NUMBA_BOUNDSCHECK=1 to check indices.
    img = np.random.default_rng(2).integers(0, 256, shape, dtype=np.uint8)
    out = dn.run_de_noising_using_dct(img)
    assert out.shape == shape and out.dtype == np.uint8
    if shape == (16, 16):
        np.testing.assert_array_equal(out, _ref_denoise(img))


@pytest.mark.parametrize("shape", [(3, 4), (15, 15), (15, 40), (40, 15), (0, 0), (1, 1)])
def test_no_window_gives_zeros(shape):
    # num_patches >= 0 but no 16x16 window: original 0/0 = NaN -> 0.
    img = np.full(shape, 100, np.uint8)
    out = dn.run_de_noising_using_dct(img)
    assert out.shape == shape and not out.any()


@pytest.mark.parametrize("shape", [(8, 16), (14, 40), (40, 14), (20, 0)])
def test_negative_patch_count_raises(shape):
    # (W - 15) * (H - 15) < 0: the original throws std::length_error (extreme_33x17 -> 16x8).
    with pytest.raises(ValueError, match="length_error"):
        dn.run_de_noising_using_dct(np.zeros(shape, np.uint8))


def test_config_and_validation():
    img = np.random.default_rng(4).integers(0, 256, (20, 20), dtype=np.uint8)
    strong = dn.run_de_noising_using_dct(img, dn.DeNoisingConfig(SIGMA_VAL=1000.0))
    assert not strong.any()  # Th = 3000 > every |coefficient| (DC <= 16 * mean ~ 2000): all removed
    with pytest.raises(ValueError, match="PATCHSIZE"):
        dn.run_de_noising_using_dct(img, dn.DeNoisingConfig(PATCHSIZE=8))
    with pytest.raises(ValueError):
        dn.run_de_noising_using_dct(np.zeros((4, 4, 3), np.uint8))
