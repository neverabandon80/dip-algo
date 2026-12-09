"""Golden tests of ``dip_algo.filtering.edge_preserving_smoothing``
(EDGE_PRESERVING_AND_INTENSITY_SMOOTHING cases 2, 4, 5, 6).

Every case passes the gray plane and captures one uint8 window; all must match exactly
(no TOLERANCES). The outputs were identical in two further runs of the same harness
binary (deterministic). Case 4 uses the driver's ``method = 0`` (3x3 mask).
"""
import numpy as np
import pytest

from dip_algo.filtering import edge_preserving_smoothing as eps

from ._golden import check_outputs, golden_params, load_inputs

CASES = {
    "EDGE_PRESERVING_AND_INTENSITY_SMOOTHING_2": lambda i: {
        "Kuwahara_Filtered_Video": eps.run_kuwahara_filtering(i.gray)},
    "EDGE_PRESERVING_AND_INTENSITY_SMOOTHING_4": lambda i: {
        "Kuwahara_Filtered_Video": eps.run_kuwahara_filtering_based_on_various_mask(i.gray, 0)},
    "EDGE_PRESERVING_AND_INTENSITY_SMOOTHING_5": lambda i: {
        "Nagao_Matsuyama_Filtered_Video": eps.run_nagao_matsuyama_filtering(i.gray)},
    "EDGE_PRESERVING_AND_INTENSITY_SMOOTHING_6": lambda i: {
        "Bilateral_Filtered_Video": eps.run_bilateral_filtering(i.gray)},
}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("edge_preserving_smoothing", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    got = CASES[case](inp)
    assert set(got) == set(man["outputs"])
    check_outputs(got, in_dir, man)


def _rand(shape, seed=0):
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


# ------------------------------------------------------------------ literal transcriptions
def _ref_kuwahara(img, k):
    """Literal RunKuwaharaFiltering with C int (32-bit wrapping) variance terms."""
    h, w = img.shape
    half = (4 * k + 1) // 2
    n = (half + 1) ** 2
    out = np.zeros_like(img)

    def i32(v):
        return int(np.array(v & 0xFFFFFFFF, np.uint32).view(np.int32))

    for ir in range(half, h - half):
        for ic in range(half, w - half):
            boxes = [img[ir - half:ir + 1, ic - half:ic + 1], img[ir - half:ir + 1, ic:ic + half + 1],
                     img[ir:ir + half + 1, ic - half:ic + 1], img[ir:ir + half + 1, ic:ic + half + 1]]
            s = [int(b.astype(np.int64).sum()) for b in boxes]
            v = [i32(n * int((b.astype(np.int64) ** 2).sum()) - s[q] * s[q]) for q, b in enumerate(boxes)]
            best = 0
            for q in range(1, 4):
                if v[q] < v[best]:
                    best = q
            out[ir, ic] = s[best] // n
    return out


def _ref_kuwahara_mask(img, m):
    h, w = img.shape
    r = (m + 1) // 2
    out = np.zeros_like(img)
    for i in range(h - m):
        for j in range(w - m):
            mk = img[i:i + m, j:j + m].astype(np.float64)
            regs = [mk[:r, :r], mk[r - 1:, :r], mk[:r, r - 1:], mk[r - 1:, r - 1:]]
            avg, var = [], []
            for g in regs:
                a = 0.0
                for x in g.ravel():
                    a += x
                a /= r * r
                v = 0.0
                for x in g.ravel():
                    v += (a - x) * (a - x)
                avg.append(a)
                var.append(v / (r * r))
            mv = min(var[0], min(var[1], min(var[2], var[3])))
            out[i, j] = int(avg[var.index(mv)] + 0.5)
    return out


def _ref_bilateral(img, sr=30.0, sd=3.0):
    import math
    h, w = img.shape
    rh, sh = math.ceil(3.0 * sr), math.ceil(3.0 * sd)
    out = np.zeros_like(img)
    for y in range(sh, h - sh):
        for x in range(sh, w - sh):
            c = int(img[y, x])
            cs = ws = 0.0
            for dy in range(-sh, sh + 1):
                for dx in range(-sh, sh + 1):
                    g = int(img[y + dy, x + dx])
                    d = min(abs(g - c), rh)
                    cw = math.exp((dy * dy + dx * dx) * (-1.0 / (2.0 * sd * sd))) * math.exp(
                        d * d * (-1.0 / (2.0 * sr * sr)))
                    cs += cw * g
                    ws += cw
            out[y, x] = int(cs / ws)
    return out


@pytest.mark.parametrize("k", [0, 1, 2, 10])
def test_kuwahara_matches_literal(k):
    img = _rand((33, 35), k)
    if k == 10:
        # Sub-windows 21x21: a 0/255 checkerboard half makes the int variance term wrap
        # negative in the original, so it wins against the nearly flat half (35 of the
        # 35 output pixels differ from an unwrapped computation).
        img = np.full((45, 47), 100, np.uint8)
        img[:, :23] = np.where(np.indices((45, 23)).sum(0) % 2, 255, 0)
        img[:, 23:] += _rand((45, 24), 1) % 5
    got = eps.run_kuwahara_filtering(img, eps.EdgePreservingSmoothingConfig(KUWAHARA_K_VAL=k))
    np.testing.assert_array_equal(got, _ref_kuwahara(img, k))


@pytest.mark.parametrize("method", [0, 1, 2])
def test_kuwahara_mask_matches_literal(method):
    img = _rand((14, 17), method)
    np.testing.assert_array_equal(eps.run_kuwahara_filtering_based_on_various_mask(img, method),
                                  _ref_kuwahara_mask(img, 3 + 2 * method))


def test_bilateral_matches_literal():
    img = _rand((22, 25), 5)
    np.testing.assert_array_equal(eps.run_bilateral_filtering(img), _ref_bilateral(img))


# ------------------------------------------------------------------ sizes and validation
@pytest.mark.parametrize("shape", [(0, 0), (1, 1), (2, 7), (3, 3), (4, 4), (5, 5), (6, 6), (7, 8),
                                   (18, 19), (19, 19), (20, 21), (480, 720), (720, 480), (1, 345600)])
def test_edge_sizes_run(shape):
    # Window sizes vs. small images, odd sizes, large images
    # (run with NUMBA_BOUNDSCHECK=1 to check every index).
    img = _rand(shape, 9)
    for f in (eps.run_kuwahara_filtering, eps.run_nagao_matsuyama_filtering, eps.run_bilateral_filtering,
              lambda x: eps.run_kuwahara_filtering_based_on_various_mask(x, 2)):
        out = f(img)
        assert out.shape == shape and out.dtype == np.uint8
    if 0 < shape[0] < 5 or 0 < shape[1] < 5:
        assert not eps.run_kuwahara_filtering(img).any()
    if 0 < shape[0] < 19 or 0 < shape[1] < 19:
        assert not eps.run_bilateral_filtering(img).any()


def test_validation():
    img = _rand((10, 10))
    C = eps.EdgePreservingSmoothingConfig
    with pytest.raises(ValueError, match="KUWAHARA_K_VAL"):
        eps.run_kuwahara_filtering(img, C(KUWAHARA_K_VAL=-1))
    with pytest.raises(ValueError, match="overflow"):
        eps.run_kuwahara_filtering(img, C(KUWAHARA_K_VAL=1500))
    with pytest.raises(ValueError, match="method"):
        eps.run_kuwahara_filtering_based_on_various_mask(img, 3)
    for kw in ({"BILATERAL_SIGMA_RANGE": 0.0}, {"BILATERAL_SIGMA_DOMAIN": -1.0},
               {"BILATERAL_SIGMA_RULE": 0.0}, {"BILATERAL_SIGMA_RANGE": float("nan")}):
        with pytest.raises(ValueError):
            eps.run_bilateral_filtering(img, C(**kw))
    with pytest.raises(ValueError):
        eps.run_nagao_matsuyama_filtering(np.zeros((4, 4, 3), np.uint8))
