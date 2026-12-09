"""Golden tests of ``dip_algo.basic.image_effect`` (IMAGE_EFFECT cases 1-9 and 11).

Every case receives the gray plane with the driver's arguments (emboss method 0,
dithering method 0, linear mosaic 3x3 method 5, non-linear mosaic 3x3, grid 9, soften 0,
enhance 0, blur 1, mirror 0, jitter). All outputs are uint8/int32 and must match exactly
(no TOLERANCES). All outputs were identical in a second run of the same harness binary.

Case 11 (jitter): ``RAND_MAX`` is ``0x7fff`` in the original translation unit while glibc
``rand()`` returns up to ``2^31 - 1``, so practically every pixel reads
``image[height*width + width]``, past the end of the gray buffer. The captured window
``Jitter_Effect_Video`` therefore shows a heap byte (0 for most inputs, 65 for
``tiny_8x6``) and is NOT compared (the port defines that byte as 0). The
harness override records instead:

* ``zero_padded:Jitter_Effect_Video``: a second call (after ``srand(1)``) on the gray
  image followed by zero padding, i.e. with the out-of-buffer byte defined as 0;
* ``rand_after_call``: the next ``rand()`` value after the driver call, which checks the
  fresh-process glibc ``rand()`` state (``srand(1)``) and the ``2 * W * H`` calls.
"""
import numpy as np
import pytest

from dip_algo.basic import image_effect as ie

from ._golden import check_outputs, golden_params, load_inputs


def _jitter(i):
    rng = ie.GlibcRand(1)
    out = ie.make_simple_jittered_image_using_gray(i.gray, rng=rng)
    return {"zero_padded:Jitter_Effect_Video": out,
            "rand_after_call": np.array([[rng.rand()]], np.int32)}


CASES = {
    "IMAGE_EFFECT_1": lambda i: {"Embossing_Effect_Video": ie.make_embossing_image(i.gray, 0)},
    "IMAGE_EFFECT_2": lambda i: {"Dithering_Effect_Video(Using Dithering Matrix)":
                                 ie.make_dithering_image_using_dither_matrix(i.gray, 0)},
    "IMAGE_EFFECT_3": lambda i: {"Mosaic_Effect_Video(Linear Operation)":
                                 ie.make_linear_mosaic_image(i.gray, 3, 3, 5)},
    "IMAGE_EFFECT_4": lambda i: {"Mosaic_Effect_Video(Non Linear Operation)":
                                 ie.make_non_linear_mosaic_image(i.gray, 3, 3)},
    "IMAGE_EFFECT_5": lambda i: {"Mosaic_Effect_Video(Using Grid)": ie.make_grid_mosaic_image(i.gray, 9)},
    "IMAGE_EFFECT_6": lambda i: {"Soften_Video(Using Various Type Mask)": ie.make_soften_image(i.gray, 0)},
    "IMAGE_EFFECT_7": lambda i: {"Enhanced_Video(Using Focus or Detail Filter)": ie.make_enhanced_image(i.gray, 0)},
    "IMAGE_EFFECT_8": lambda i: {"Blurred_Video(Using Light or Blending Filter)": ie.make_blurred_image(i.gray, 1)},
    "IMAGE_EFFECT_9": lambda i: {"Mirror_Effect_Video": ie.make_mirrored_image(i.gray, 0)},
    "IMAGE_EFFECT_11": _jitter,
}

# Outputs that read outside the original's buffers (heap contents): not compared.
NOT_COMPARED = {"IMAGE_EFFECT_11": {"Jitter_Effect_Video"}}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("image_effect", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    got = CASES[case](inp)
    assert set(got) == set(man["outputs"]) - NOT_COMPARED.get(case, set())
    check_outputs(got, in_dir, man)


# ------------------------------------------------------------------ literal references
def _ref_mask3(img, mask):
    h, w = img.shape
    out = np.zeros((h, w), np.uint8)
    for i in range(h - 3):
        for j in range(w - 3):
            var = 0.0
            for m in range(3):
                for n in range(3):
                    var += float(img[m + i, n + j]) * mask[m][n]
            out[i, j] = min(max(int(var + 0.5), 0), 255)
    return out


def test_glibc_rand_known_values():
    r = ie.GlibcRand()
    assert [r.rand() for _ in range(5)] == [1804289383, 846930886, 1681692777, 1714636915, 1957747793]
    assert ie.GlibcRand(0).rand() == 1804289383          # srand(0) behaves as srand(1)
    assert ie.GlibcRand(2).rand() == 1505335290


@pytest.mark.parametrize("method", range(8))
def test_emboss_all_methods(method):
    img = np.random.default_rng(method).integers(0, 256, (9, 11), dtype=np.uint8)
    base = _ref_mask3(img, ie._EMBOSS_MASKS[method])
    avg = img.astype(np.float64).sum() / img.size
    exp = np.where(int(avg) + base.astype(np.int64) <= 255,
                   np.trunc(avg + base).astype(np.int64), 255).astype(np.uint8)
    np.testing.assert_array_equal(ie.make_embossing_image(img, method), exp)


@pytest.mark.parametrize("fn,masks", [(ie.make_soften_image, ie._SOFTEN_MASKS),
                                      (ie.make_enhanced_image, ie._ENHANCE_MASKS),
                                      (ie.make_blurred_image, ie._BLUR_MASKS)])
def test_mask_effects_all_methods(fn, masks):
    img = np.random.default_rng(5).integers(0, 256, (8, 10), dtype=np.uint8)
    for m, mask in enumerate(masks):
        np.testing.assert_array_equal(fn(img, m), _ref_mask3(img, mask))


def _ref_dither(img, dm):
    """Literal transcription (all block positions overwrite the same output pixel)."""
    h, w = img.shape
    s = dm.shape[0]
    out = np.zeros((h, w), np.uint8)
    for i in range(0, h - s, s):
        for j in range(0, w - s, s):
            for m in range(s):
                for n in range(s):
                    p = float(img[i + m, j + n])
                    var = p if dm[m, n] < p else dm[m, n]
                    out[i, j] = int(var + 0.5)
    return out


@pytest.mark.parametrize("method", [0, 1, 2])
def test_dither_all_methods(method):
    img = np.random.default_rng(7).integers(0, 256, (13, 17), dtype=np.uint8)
    np.testing.assert_array_equal(ie.make_dithering_image_using_dither_matrix(img, method),
                                  _ref_dither(img, ie._DITHER_MATRICES[method]))


def _ref_linear(img, mw, mh, method):
    h, w = img.shape
    out = np.zeros((h, w), np.uint8)
    for i in range(0, h - mh, mh):
        for j in range(0, w - mw, mw):
            blk = img[i:i + mh, j:j + mw].astype(np.float64).ravel()
            desc = np.sort(blk)[::-1]
            var = {0: blk[mw + 1] if method == 0 else 0, 2: min(max(int(blk.sum() / blk.size + 0.5), 0), 255),
                   3: desc[-1], 4: desc[0], 5: desc[blk.size // 2]}[method]
            out[i:i + mh, j:j + mw] = min(max(int(var + 0.5), 0), 255)
    return out


@pytest.mark.parametrize("method", [0, 2, 3, 4, 5])
@pytest.mark.parametrize("mw,mh", [(3, 3), (2, 4), (4, 2), (5, 5)])
def test_linear_mosaic_methods(method, mw, mh):
    img = np.random.default_rng(11).integers(0, 256, (14, 19), dtype=np.uint8)
    np.testing.assert_array_equal(ie.make_linear_mosaic_image(img, mw, mh, method), _ref_linear(img, mw, mh, method))


def test_linear_mosaic_swapped_min_max():
    img = np.arange(16 * 16, dtype=np.uint8).reshape(16, 16)
    lo = ie.make_linear_mosaic_image(img, 3, 3, 3)       # labelled "maximum"
    hi = ie.make_linear_mosaic_image(img, 3, 3, 4)       # labelled "minimum"
    assert lo[0, 0] == img[:3, :3].min() and hi[0, 0] == img[:3, :3].max()


def test_linear_mosaic_random_position():
    # Default seed (srand(time()) with time() == 1): 3 * 1804289383 wraps to 1117900853,
    # / 32768 -> row 34115: outside the 3x3 block -> the original reads outside its buffer.
    img = np.zeros((10, 10), np.uint8)
    with pytest.raises(ValueError, match="outside"):
        ie.make_linear_mosaic_image(img, 3, 3, 1)
    # No block processed (H <= mask height): nothing is read, all zeros.
    assert not ie.make_linear_mosaic_image(np.ones((3, 10), np.uint8), 3, 3, 1).any()


def test_linear_mosaic_invalid():
    img = np.zeros((10, 10), np.uint8)
    with pytest.raises(ValueError):
        ie.make_linear_mosaic_image(img, 1, 1, 0)        # position (1, 1) outside a 1x1 block
    with pytest.raises(ValueError):
        ie.make_linear_mosaic_image(img, 0, 3, 5)
    with pytest.raises(ValueError):
        ie.make_linear_mosaic_image(img, 3, 3, 6)


def test_non_linear_and_grid_mosaic():
    img = np.random.default_rng(3).integers(0, 256, (11, 13), dtype=np.uint8)
    exp = np.empty_like(img)
    for i in range(11):
        for j in range(13):
            exp[i, j] = img[i - i % 3, j - j % 4]
    np.testing.assert_array_equal(ie.make_non_linear_mosaic_image(img, 4, 3), exp)
    np.testing.assert_array_equal(ie.make_non_linear_mosaic_image(img, -4, -3), exp)
    g = ie.make_grid_mosaic_image(img, 4)
    assert (g[4] == 255).all() and (g[8] == 255).all() and (g[:, 4] == 255).all()
    assert g[1, 1] == img[4, 4] and g[0, 0] == img[0, 0]   # row/column 0: -0 is not negative
    assert g[9, 9] == img[0, 12]                             # next grid row 12 >= H -> row 0
    with pytest.raises(ValueError):
        ie.make_grid_mosaic_image(img, 0)
    with pytest.raises(ValueError):
        ie.make_non_linear_mosaic_image(img, 0, 3)


def test_mirror():
    img = np.arange(12, dtype=np.uint8).reshape(3, 4)
    np.testing.assert_array_equal(ie.make_mirrored_image(img, 0), img[:, ::-1])
    np.testing.assert_array_equal(ie.make_mirrored_image(img, 1), img[::-1])
    with pytest.raises(ValueError):
        ie.make_mirrored_image(img, 2)


def test_jitter_reference_and_rng_state():
    img = np.random.default_rng(4).integers(1, 256, (5, 7), dtype=np.uint8)
    rng = ie.GlibcRand(9)
    out = ie.make_simple_jittered_image_using_gray(img, seed=9)
    exp = np.zeros_like(img)
    for i in range(5):
        for j in range(7):
            ri = i + int((float(np.float32(np.float32(rng.rand()) / np.float32(32767.0))) - 0.5) * 4)
            rj = j + int((float(np.float32(np.float32(rng.rand()) / np.float32(32767.0))) - 0.5) * 4)
            if 0 <= ri < 5 and 0 <= rj < 7:
                exp[i, j] = img[ri, rj]
    np.testing.assert_array_equal(out, exp)
    # Passing the same generator continues the sequence (2 * H * W calls per image).
    r1, r2 = ie.GlibcRand(), ie.GlibcRand()
    ie.make_simple_jittered_image_using_gray(img, rng=r1)
    for _ in range(2 * img.size):
        r2.rand()
    assert r1.rand() == r2.rand()


@pytest.mark.parametrize("fn", [ie.make_embossing_image, ie.make_dithering_image_using_dither_matrix,
                                ie.make_soften_image, ie.make_enhanced_image, ie.make_blurred_image])
def test_invalid_method(fn):
    with pytest.raises(ValueError):
        fn(np.zeros((8, 8), np.uint8), 9)


@pytest.mark.parametrize("shape", [(0, 0), (1, 1), (2, 3), (3, 3), (4, 4), (5, 7), (480, 720), (481, 721),
                                   (6, 4), (9, 9), (10, 9)])
def test_edge_sizes_run(shape):
    # Run with NUMBA_BOUNDSCHECK=1 to check the kernels' indices.
    img = np.random.default_rng(6).integers(0, 256, shape, dtype=np.uint8)
    for out in (ie.make_embossing_image(img, 7), ie.make_soften_image(img, 2), ie.make_enhanced_image(img, 1),
                ie.make_blurred_image(img, 0), ie.make_mirrored_image(img, 1),
                ie.make_non_linear_mosaic_image(img, 4, 5), ie.make_grid_mosaic_image(img, 9),
                ie.make_simple_jittered_image_using_gray(img)):
        assert out.shape == shape and out.dtype == np.uint8
    for m in (0, 1, 2):
        ie.make_dithering_image_using_dither_matrix(img, m)
    for m in (2, 3, 4, 5):
        for mw, mh in ((3, 3), (5, 2), (9, 9)):
            ie.make_linear_mosaic_image(img, mw, mh, m)


def test_rejects_color_input():
    with pytest.raises(ValueError):
        ie.make_embossing_image(np.zeros((4, 4, 3), np.uint8))
