"""Golden tests of ``dip_algo.morphology.morphology_processing`` (MORPHOLOGY_PROCESSING cases 1-54, 57-60).

Every case receives the gray plane. Cases 5-54 first binarize it with the driver's
``RunFixedThresholding(gray, 127)``, cases 59-60 with threshold 200 (the binary image is
also shown by the driver: ``Binary_Video(Using Static Threshold)``). Top-hat methods are
the driver's (57-59: 1 = 5x5, 60: 4 = 11x11). All outputs are uint8 and must match exactly
(no TOLERANCES). All outputs were identical in a second run of the same harness binary.

Cases 5-6 read one byte past the image in the original (module docstring); the port
uses 0 there and all goldens match.

The two remaining driver cases of this algorithm type are not part of this package.
"""
import numpy as np
import pytest

from dip_algo.morphology import morphology_processing as mp
from dip_algo.segmentation.image_binarization import run_fixed_thresholding

from ._golden import check_outputs, golden_params, load_inputs

_SHAPES = ["3by3_rect", "5by5_rect", "3by3_cross", "5by5_cross", "3by3_xshape", "5by5_xshape",
           "5by5_circle", "5by5_diamond", "3by1_horizontal", "5by1_horizontal", "1by3_vertical",
           "1by5_vertical"]
_TITLES = {"3by3_rect": "3by3_Rect", "5by5_rect": "5by5_Rect", "3by3_cross": "3by3_Cross",
           "5by5_cross": "5by5_Cross", "3by3_xshape": "3by3_X_Shape", "5by5_xshape": "5by5_X_Shape",
           "5by5_circle": "5by5_Circle", "5by5_diamond": "5by5_Diamond",
           "3by1_horizontal": "3by1_Horizontal", "5by1_horizontal": "5by1_Horizontal",
           "1by3_vertical": "1by3_Vertical", "1by5_vertical": "1by5_Vertical"}
_OPS = [("dilation", "Dilated"), ("erosion", "Eroded"), ("closing", "Closed"), ("opening", "Opened")]


def _se_case(op, shape, title):
    fn = getattr(mp, f"run_binary_{op}_{shape}_se")
    name = f"Morphology_{_TITLES[shape]}_{title}_Video(Using Binary)"
    return lambda i: {name: fn(run_fixed_thresholding(i.gray, 127))}


def _case57(i):
    out, opened = mp.run_white_top_hat_transform_using_gray(i.gray, 1, return_opened=True)
    return {"White_Top_Transformed_Video(Using Gray)": out, "internal:Gray_Opened_Video": opened}


def _case58(i):
    out, closed = mp.run_black_top_hat_transform_using_gray(i.gray, 1, return_closed=True)
    return {"Black_Top_Transformed_Video(Using Gray)": out, "internal:Gray_Closed_Video": closed}


def _case59(i):
    b = run_fixed_thresholding(i.gray, 200)
    out, opened = mp.run_white_top_hat_transform_using_binary(b, 1, return_opened=True)
    return {"Binary_Video(Using Static Threshold)": b, "White_Top_Transformed_Video(Using Binary)": out,
            "internal:Binary_Opened_Video": opened}


def _case60(i):
    b = run_fixed_thresholding(i.gray, 200)
    out, closed = mp.run_black_top_hat_transform_using_binary(b, 4, return_closed=True)
    return {"Binary_Video(Using Static Threshold)": b, "Black_Top_Transformed_Video(Using Binary)": out,
            "internal:Binary_Closed_Video": closed}


CASES = {
    "MORPHOLOGY_PROCESSING_1": lambda i: {"Morphology_Dilated_Video(Using Gray)": mp.run_gray_dilation(i.gray)},
    "MORPHOLOGY_PROCESSING_2": lambda i: {"Morphology_Eroded_Video(Using Gray)": mp.run_gray_erosion(i.gray)},
    "MORPHOLOGY_PROCESSING_3": lambda i: {"Morphology_Closed_Video(Using Gray)": mp.run_gray_closing(i.gray)},
    "MORPHOLOGY_PROCESSING_4": lambda i: {"Morphology_Opened_Video(Using Gray)": mp.run_gray_opening(i.gray)},
    "MORPHOLOGY_PROCESSING_5": lambda i: {"Morphology_Black_Top_Hat_Transformed_Video":
                                          mp.run_black_top_hat_transform(run_fixed_thresholding(i.gray, 127))},
    "MORPHOLOGY_PROCESSING_6": lambda i: {"Morphology_White_Top_Hat_Transformed_Video":
                                          mp.run_white_top_hat_transform(run_fixed_thresholding(i.gray, 127))},
    **{f"MORPHOLOGY_PROCESSING_{7 + 4 * s + o}": _se_case(op, shape, title)
       for s, shape in enumerate(_SHAPES) for o, (op, title) in enumerate(_OPS)},
    "MORPHOLOGY_PROCESSING_57": _case57,
    "MORPHOLOGY_PROCESSING_58": _case58,
    "MORPHOLOGY_PROCESSING_59": _case59,
    "MORPHOLOGY_PROCESSING_60": _case60,
}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("morphology_processing", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    got = CASES[case](inp)
    assert set(got) == set(man["outputs"])
    check_outputs(got, in_dir, man)


def test_all_cases_have_goldens():
    params = golden_params("morphology_processing", CASES)
    assert {p.values[0] for p in params} == set(CASES)
    assert len(CASES) == 58


# ------------------------------------------------------------------ literal references
def _ref_se(src, mask, border, dilate):
    """Direct transcription of a RunBinary{Dilation,Erosion}*SE function."""
    h, w = src.shape
    out = src.copy()
    cy, cx = mask.shape[0] // 2, mask.shape[1] // 2
    for j in range(border, h - border):
        for i in range(border, w - border):
            win = [src[j + y - cy, i + x - cx] for y, x in zip(*np.nonzero(mask))]
            if dilate and src[j, i] == 0 and any(v != 0 for v in win):
                out[j, i] = 255
            if not dilate and src[j, i] != 0 and any(v == 0 for v in win):
                out[j, i] = 0
    return out


def _ref_count_pass(src, h, w, count_value, all_value, other_value):
    """Direct transcription of one RunClosing/RunOpening pass (flat buffer, byte past end = 0)."""
    s = list(src) + [0]
    out = [0] * (h * w)
    for i in range(h):
        for j in range(w):
            if i == 0 or i == h - 1 or j == 0 or i == w - 1:
                out[i * w + j] = s[i * w + j]
                continue
            c = sum(s[(i + n) * w + (j + m)] == count_value for n in (-1, 0, 1) for m in (-1, 0, 1))
            out[i * w + j] = all_value if c == 9 else other_value
    return out


def _ref_quirk(src, closing):
    h, w = src.shape
    s = [int(v) for v in src.ravel()]
    if closing:
        r = _ref_count_pass(_ref_count_pass(s, h, w, 0, 0, 255), h, w, 255, 255, 0)
        d = [max(a - b, 0) for a, b in zip(r, s)]
    else:
        r = _ref_count_pass(_ref_count_pass(s, h, w, 255, 255, 0), h, w, 0, 0, 255)
        d = [max(b - a, 0) for a, b in zip(r, s)]
    return np.array(d, np.uint8).reshape(h, w)


def _ref_gray(src, r, is_max):
    h, w = src.shape
    out = np.empty_like(src)
    for j in range(h):
        for i in range(w):
            win = src[max(j - r, 0):j + r + 1, max(i - r, 0):i + r + 1]
            out[j, i] = win.max() if is_max else win.min()
    return out


_EDGE_SHAPES = [(0, 0), (0, 5), (5, 0), (1, 1), (1, 7), (7, 1), (2, 2), (3, 3), (4, 4), (5, 5), (5, 6),
                (6, 5), (9, 4), (12, 5), (13, 11), (17, 33)]


def _binary(shape, seed):
    rng = np.random.default_rng(seed)
    return (rng.random(shape) < 0.6).astype(np.uint8) * np.uint8(255)


@pytest.mark.parametrize("shape", _EDGE_SHAPES)
def test_edge_sizes_se_functions(shape):
    b = _binary(shape, 1)
    g = np.random.default_rng(2).integers(0, 256, shape, dtype=np.uint8)
    for src in (b, g):   # also non-binary values (kept unless changed)
        for se in _SHAPES:
            mask, border = mp._SE[se]
            d = _ref_se(src, mask, border, True)
            e = _ref_se(src, mask, border, False)
            np.testing.assert_array_equal(getattr(mp, f"run_binary_dilation_{se}_se")(src), d, err_msg=se)
            np.testing.assert_array_equal(getattr(mp, f"run_binary_erosion_{se}_se")(src), e, err_msg=se)
            np.testing.assert_array_equal(getattr(mp, f"run_binary_closing_{se}_se")(src),
                                          _ref_se(d, mask, border, False), err_msg=se)
            np.testing.assert_array_equal(getattr(mp, f"run_binary_opening_{se}_se")(src),
                                          _ref_se(e, mask, border, True), err_msg=se)


@pytest.mark.parametrize("shape", _EDGE_SHAPES + [(8, 3), (10, 6)])
def test_edge_sizes_top_hat_quirk(shape):
    # Includes tall images (row i == W - 1 is a border row) and the wrapped last column.
    for seed in range(3):
        b = _binary(shape, seed)
        np.testing.assert_array_equal(mp.run_black_top_hat_transform(b), _ref_quirk(b, True))
        np.testing.assert_array_equal(mp.run_white_top_hat_transform(b), _ref_quirk(b, False))


def test_top_hat_quirk_past_end_byte():
    # Pixel (H-2, W-1) reads index W*H (the byte past the image) in both passes: defined as 0.
    h, w = 5, 6
    b = np.zeros((h, w), np.uint8)
    b[h - 1, 0] = 255     # (H-1, 0) is read by (H-2, W-1) through the row wrap-around
    np.testing.assert_array_equal(mp.run_black_top_hat_transform(b), _ref_quirk(b, True))
    full = np.full((h, w), 255, np.uint8)
    np.testing.assert_array_equal(mp.run_white_top_hat_transform(full), _ref_quirk(full, False))
    # Byte past the end = 0: the first opening pass gives 0 at (H-2, W-1) (8 of 9 are 255).
    tmp = np.array(_ref_count_pass([255] * (h * w), h, w, 255, 255, 0)).reshape(h, w)
    assert tmp[h - 2, w - 1] == 0 and tmp[h - 2, w - 2] == 255


@pytest.mark.parametrize("shape", [(0, 0), (1, 1), (1, 9), (9, 1), (2, 3), (6, 8), (13, 11), (17, 33)])
def test_edge_sizes_gray(shape):
    g = np.random.default_rng(3).integers(0, 256, shape, dtype=np.uint8)
    d1, e1 = _ref_gray(g, 1, True), _ref_gray(g, 1, False)
    np.testing.assert_array_equal(mp.run_gray_dilation(g), d1)
    np.testing.assert_array_equal(mp.run_gray_erosion(g), e1)
    np.testing.assert_array_equal(mp.run_gray_closing(g), _ref_gray(d1, 1, False))
    np.testing.assert_array_equal(mp.run_gray_opening(g), _ref_gray(e1, 1, True))
    b = _binary(shape, 4)
    for method in range(5):
        r = method + 1
        op = _ref_gray(_ref_gray(g, r, False), r, True)
        cl = _ref_gray(_ref_gray(g, r, True), r, False)
        w, o = mp.run_white_top_hat_transform_using_gray(g, method, return_opened=True)
        k, c = mp.run_black_top_hat_transform_using_gray(g, method, return_closed=True)
        np.testing.assert_array_equal(o, op)
        np.testing.assert_array_equal(c, cl)
        np.testing.assert_array_equal(w, np.maximum(g.astype(int) - op, 0).astype(np.uint8))
        np.testing.assert_array_equal(k, np.maximum(cl.astype(int) - g, 0).astype(np.uint8))
        sq = np.ones((2 * r + 1, 2 * r + 1), bool)
        bo = _ref_se(_ref_se(b, sq, r, False), sq, r, True)
        bc = _ref_se(_ref_se(b, sq, r, True), sq, r, False)
        w, o = mp.run_white_top_hat_transform_using_binary(b, method, return_opened=True)
        k, c = mp.run_black_top_hat_transform_using_binary(b, method, return_closed=True)
        np.testing.assert_array_equal(o, bo)
        np.testing.assert_array_equal(c, bc)
        np.testing.assert_array_equal(w, np.maximum(b.astype(int) - bo, 0).astype(np.uint8))
        np.testing.assert_array_equal(k, np.maximum(bc.astype(int) - b, 0).astype(np.uint8))


def test_large_sizes():
    big = _binary((480, 720), 5)
    assert mp.run_black_top_hat_transform(big).shape == (480, 720)
    assert mp.run_white_top_hat_transform(np.ascontiguousarray(big.T[:345600 // 480])).shape == (720, 480)
    for shape in ((481, 720), (480, 721), (1, 345601)):
        x = np.zeros(shape, np.uint8)
        with pytest.raises(ValueError, match="720x480"):
            mp.run_black_top_hat_transform(x)
        with pytest.raises(ValueError, match="720x480"):
            mp.run_white_top_hat_transform(x)
        # per-call buffers in the original: any size is accepted
        assert mp.run_gray_dilation(x).shape == shape
        assert mp.run_binary_closing_5by5_circle_se(x).shape == shape
        assert mp.run_black_top_hat_transform_using_binary(x).shape == shape


def test_validation():
    g = np.zeros((6, 8), np.uint8)
    for fn in (mp.run_white_top_hat_transform_using_gray, mp.run_black_top_hat_transform_using_gray,
               mp.run_white_top_hat_transform_using_binary, mp.run_black_top_hat_transform_using_binary):
        for bad in (-1, 5, 1.0, True):
            with pytest.raises(ValueError, match="method"):
                fn(g, bad)
    for fn in (mp.run_gray_dilation, mp.run_black_top_hat_transform, mp.run_binary_dilation_3by3_rect_se):
        with pytest.raises(ValueError):
            fn(np.zeros((6, 8), np.int32))
        with pytest.raises(ValueError):
            fn(np.zeros((6, 8, 3), np.uint8))


def test_input_not_modified():
    b = _binary((17, 33), 6)
    keep = b.copy()
    mp.run_black_top_hat_transform(b)
    mp.run_white_top_hat_transform(b)
    mp.run_binary_opening_5by5_rect_se(b)
    mp.run_black_top_hat_transform_using_binary(b)
    np.testing.assert_array_equal(b, keep)


def test_se_function_names_and_docs():
    for shape in _SHAPES:
        for op, _ in _OPS:
            fn = getattr(mp, f"run_binary_{op}_{shape}_se")
            assert fn.__name__ == f"run_binary_{op}_{shape}_se"
            assert "RunBinary" in fn.__doc__ and "Args:" in fn.__doc__
