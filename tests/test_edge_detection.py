"""Golden tests of ``dip_algo.edges_features.edge_detection`` (EDGE_DETECTION cases 4, 6-9, 13-23, 26, 27,
33-38, 41-47).

Every case takes the gray plane with the driver's arguments. All outputs are uint8 and must
match exactly (no TOLERANCES). Every output was identical in two further runs of the same
harness binary. Some cases of the original are not included for licensing reasons.

Cases 6 (DoG) and 17 (homogeneity): the original reads bytes outside the gray image (the
last DoG rows read past its end; the homogeneity operator reads the byte before the first
and after the last pixel), i.e. heap contents. The captured windows are frozen snapshots
and are NOT compared; the harness override records instead ``zero_pad:<window>``,
the same call on a copy of the image surrounded by zero bytes, which the port (outside
bytes defined as 0) must match.

Case 26 on ``tiny_8x6``: the 9x9 LoG convolution's reflection padding reads outside the
8x6 image (heap); the port raises ``ValueError`` for images smaller than 8 pixels (frozen
snapshot, strict xfail).

Uninitialized border pixels (BORDER_EXCLUDE): 20, 21, 37 and 38 normalize ``malloc``'ed float maps
whose one-pixel border the original never writes (defined as 0 by the port); the one-pixel
edge band of those outputs is not compared, the interior is.
"""
import numpy as np
import pytest

from dip_algo.edges_features import edge_detection as ed

from ._golden import check_outputs, golden_params, load_inputs


def _one(name, fn):
    return lambda i: {name: fn(i.gray)}


def _two(n1, n2, fn):
    return lambda i: dict(zip((n1, n2), fn(i.gray)))


_HV = ("Horizontal_Gradient_Edge_Video", "Vertical_Gradient_Edge_Video")
_CLASSIC = ("Thresholded_Roberts_Edge_Video(first derivative)",
            "Thresholded_Prewitt_Edge_Video(first derivative)",
            "Thresholded_Sobel_Edge_Video(first derivative)",
            "Thresholded_MarrHildreth_Edge_Video_Using_Gaussian_Kernel(second derivative)",
            "Thresholded_MarrHildreth_Edge_Video_Using_LoG_Kernel(second derivative)",
            "Thresholded_Haralick_Edge_Video(second derivative)")

_ICF = ("Integral_Channel_Features_Video(Gradient Magnitude)",) + tuple(
    f"Integral_Channel_Features_Video(Gradient Histogram Bin{k})" for k in range(1, 7))
_T46 = ("Sobel_Thresholded_Horizontal_Edge_Video", "Pure_Sobel_Thresholded_Horizontal_Edge_Video")

CASES = {
    "EDGE_DETECTION_4": _one("Nevatia_Edge_Video", ed.run_nevatia_edge_detection),
    "EDGE_DETECTION_6": _one("zero_pad:DoG_Edge_Video", ed.run_dog_edge_detection),
    "EDGE_DETECTION_7": _one("Gradient_Edge_Video", ed.run_gradient_edge_detection),
    "EDGE_DETECTION_8": _one("Prewitt_Edge_Video", ed.run_prewitt_edge_detection),
    "EDGE_DETECTION_9": _one("Roberts_Edge_Video", ed.run_roberts_edge_detection),
    "EDGE_DETECTION_13": _one("Frei_Chen_Edge_Video", ed.run_frei_chen_edge_detection),
    "EDGE_DETECTION_14": _one("Scharr_Edge_Video", ed.run_scharr_edge_detection),
    "EDGE_DETECTION_15": _one("Compass_Edge_Video", ed.run_compass_edge_detection),
    "EDGE_DETECTION_16": _one("Range_Edge_Video", ed.run_range_edge_detection),
    "EDGE_DETECTION_17": _one("zero_pad:Homogeneity_Edge_Video", ed.run_homogeneity_edge_detection),
    "EDGE_DETECTION_18": _one("Difference_Edge_Video", ed.run_difference_edge_detection),
    "EDGE_DETECTION_19": _one("Line_Edge_Video", ed.run_line_edge_detection),
    "EDGE_DETECTION_20": _one("Normalized_Sobel_Edge_Video", ed.make_normalized_sobel_edge_map),
    "EDGE_DETECTION_21": _two("Normalized_Horizontal_Sobel_Edge_Video", "Normalized_Vertical_Sobel_Edge_Video",
                              ed.make_normalized_horizontal_and_vertical_sobel_edge_map),
    "EDGE_DETECTION_22": _two("Vertical_Sobel_Edge_Video", "Horizontal_Sobel_Edge_Video",
                              ed.make_horizontal_and_vertical_sobel_edge_map),
    "EDGE_DETECTION_23": _two(*_HV, ed.run_horizontal_and_vertical_gradient_detection),
    "EDGE_DETECTION_26": lambda i: dict(zip(_CLASSIC, ed.run_classic_edge_detectors(i.gray))),
    "EDGE_DETECTION_27": _one("Adaptive_Edge_Video", ed.run_adaptive_edge_detection),
    "EDGE_DETECTION_33": _one("Fast_Difference_Of_Gaussian_Edge_Video(Using: 3x3-5x5 Gaussian Subtraction Image)",
                              ed.run_edge_detection_using_fast_dog),
    "EDGE_DETECTION_34": _one("45_Diagonal_Sobel_Edge_Video", ed.run_45_diagonal_sobel_edge_detection),
    "EDGE_DETECTION_35": _one("135_Diagonal_Sobel_Edge_Video", ed.run_135_diagonal_sobel_edge_detection),
    "EDGE_DETECTION_36": _one("45_And_135_Diagonal_Sobel_Edge_Video", ed.run_45_and_135_diagonal_sobel_edge_detection),
    "EDGE_DETECTION_37": _one("Normalized_Diagonal_Sobel_Edge_Video", ed.make_normalized_diagonal_sobel_edge_map),
    "EDGE_DETECTION_38": _two("Normalized_45_Diagonal_Sobel_Edge_Video", "Normalized_135_Diagonal_Sobel_Edge_Video",
                              ed.make_normalized_45_and_135_sobel_edge_map),
    "EDGE_DETECTION_41": lambda i: dict(zip(_ICF, ed.show_gradient_magnitude_and_histogram_bins(i.gray))),
    "EDGE_DETECTION_42": _two(*_HV, lambda g: ed.detect_gradient_two_methods(g, 0)),
    "EDGE_DETECTION_43": _two("Original_Sobel_Thresholded_Edge_Video",
                              "Enhanced_Sobel_Thresholded_Edge_Video(Only Enhance Vertical&Horizontal Direction)",
                              ed.only_vertical_and_horizontal_enhanced_sobel_edge_detection),
    "EDGE_DETECTION_44": _two("Sobel_Thresholded_Vertical_Edge_Video",
                              "Pure_Sobel_Thresholded_Vertical_Edge_Video(Enhance Vertical Direction)",
                              ed.pure_vertical_sobel_edge_detection),
    "EDGE_DETECTION_45": _two("Sobel_Thresholded_Horizontal_Edge_Video",
                              "Pure_Sobel_Thresholded_Horizontal_Edge_Video(Enhance Horizontal Direction)",
                              ed.pure_horizontal_sobel_edge_detection),
    "EDGE_DETECTION_46": _two(*_T46, ed.pure_vertical_sobel_edge_detection1),
    "EDGE_DETECTION_47": _two(*_T46, ed.pure_horizontal_sobel_edge_detection1),
}
# Outputs that read outside the original's buffers (heap contents): frozen snapshots, not
# compared; "zero_pad:<window>" is compared instead.
NOT_COMPARED = {"EDGE_DETECTION_6": {"DoG_Edge_Video"}, "EDGE_DETECTION_17": {"Homogeneity_Edge_Video"}}
# Width of the edge band that can depend on the never-written border of the malloc'ed float
# maps (one pixel: the maps are written for 1 <= y < H - 1, 1 <= x < W - 1). Only the interior
# is compared.
BORDER_EXCLUDE = {f"EDGE_DETECTION_{n}": 1 for n in (20, 21, 37, 38)}
_HEAP = ("the original's 9x9 LoG reflection padding reads outside the 8x6 image (heap contents); "
         "the port raises ValueError for images smaller than 8 pixels")
XFAIL = {("EDGE_DETECTION_26", "tiny_8x6"): _HEAP}


def _params():
    out = []
    for p in golden_params("edge_detection", CASES):
        case, in_dir, layout = p.values
        reason = XFAIL.get((case, in_dir.name))
        marks = [pytest.mark.xfail(strict=True, reason=reason)] if reason else []
        out.append(pytest.param(case, in_dir, layout, id=p.id, marks=marks))
    return out


def _crop(a, b):
    return a[b:a.shape[0] - b, b:a.shape[1] - b] if b else a


@pytest.mark.parametrize("case,in_dir,layout", _params())
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    got = CASES[case](inp)
    assert set(got) == set(man["outputs"]) - NOT_COMPARED.get(case, set())
    b = BORDER_EXCLUDE.get(case, 0)
    if b:
        exp_man = dict(man, outputs={k: man["outputs"][k] for k in got})
        from ._golden import load_npy
        for name, value in got.items():
            exp = load_npy(in_dir / exp_man["outputs"][name]["file"])
            assert value.shape == exp.shape and value.dtype == exp.dtype, name
            np.testing.assert_array_equal(_crop(value, b), _crop(exp, b), err_msg=name)
    else:
        check_outputs(got, in_dir, man)


# ------------------------------------------------------------------ helpers / literal references
def _img(h, w, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w), dtype=np.uint8)


def test_c_conversions():
    # Values checked against the reference compiler (GCC, x86-64, -O2).
    assert ed._f2u8(np.nan) == 0 and ed._f2u8(1e10) == 0 and ed._f2u8(300.7) == 44 and ed._f2u8(-3.5) == 253
    assert ed._f2u32(-3.5) == 4294967293 and ed._f2u32(1e20) == 0 and ed._f2u32(np.nan) == 0
    assert ed._f2i32(3e9) == -2147483648 and ed._f2i32(-0.7) == 0
    # SAT_UCHAR of a float variable: NaN and +-inf give 0, (-1, 256) truncates, above saturates.
    assert [int(ed._sat_f(np.float32(v))) for v in (np.nan, np.inf, -np.inf, -0.5, 255.9, 256.0, -3.0)] == \
        [0, 0, 0, 0, 255, 255, 0]


def _quick_sorting(data, left, right):
    """Literal transcription of the original ``QuickSorting``."""
    i, j = left, right
    x = data[(left + right) // 2]
    while True:
        while data[i] < x and i < right:
            i += 1
        while x < data[j] and j > left:
            j -= 1
        if i <= j:
            data[i], data[j] = data[j], data[i]
            i += 1
            j -= 1
        if not i <= j:
            break
    if left < j:
        _quick_sorting(data, left, j)
    if i < right:
        _quick_sorting(data, i, right)


@pytest.mark.parametrize("mh,mw", [(3, 3), (2, 5), (4, 1)])
def test_range_matches_quick_sort_reference(mh, mw):
    img = _img(9, 11, seed=mh * 10 + mw)
    cfg = ed.EdgeDetectionConfig(MASK_HEIGHT=mh, MASK_WIDTH=mw)
    exp = np.zeros_like(img)
    for j in range(img.shape[0] - mh):
        for i in range(img.shape[1] - mw):
            m = [int(v) for v in img[j:j + mh, i:i + mw].ravel()]
            _quick_sorting(m, 0, len(m) - 1)
            exp[j, i] = m[-1] - m[0]
    np.testing.assert_array_equal(ed.run_range_edge_detection(img, cfg), exp)


def _conv2d_reference(inp, w, h, kernel, n, padding):
    """Literal ``Convolution2D`` (column-major loops of the original, float32 sums)."""
    wx, hx = w + 2 * (n - 1), h + 2 * (n - 1)
    aux = np.zeros(wx * hx, np.float32)
    for i in range(wx):
        for j in range(hx):
            if n - 1 <= i < w + n - 1 and n - 1 <= j < h + n - 1:
                aux[i + j * wx] = inp[i - n + 1 + (j - n + 1) * w]
            elif padding == 0:
                aux[i + j * wx] = 0.0
            else:
                rx = 2 * n - 3 - i if i < n - 1 else i if i < w + n - 1 else 2 * w + 2 * n - 3 - i
                ry = 2 * n - 3 - j if j < n - 1 else j if j < h + n - 1 else 2 * h + 2 * n - 3 - j
                aux[i + j * wx] = inp[rx - n + 1 + (ry - n + 1) * w]
    wo, ho = w + n - 1, h + n - 1
    out = np.zeros(wo * ho, np.float32)
    for i in range(wo):
        for j in range(ho):
            s = np.float32(0.0)
            for k in range(n):
                for m in range(n):
                    s = np.float32(s + np.float32(kernel[k + m * n] * aux[i + k + (j + m) * wx]))
            out[i + j * wo] = s
    return out


@pytest.mark.parametrize("n,padding", [(3, 1), (5, 0), (5, 1)])
def test_conv2d_matches_column_major_reference(n, padding):
    w, h = 9, 7
    inp = (np.random.default_rng(n).random(w * h) * 255).astype(np.float32)
    kernel = np.random.default_rng(n + 1).standard_normal(n * n).astype(np.float32)
    np.testing.assert_array_equal(ed._conv2d(inp, w, h, kernel, n, padding),
                                  _conv2d_reference(inp, w, h, kernel, n, padding))


def test_homogeneity_bound_quirk():
    # The column test uses x + i: the first column also compares with the previous row's
    # last pixel; outside the image (before pixel 0 / after the last pixel) is 0.
    img = np.zeros((3, 4), np.uint8)
    img[0, 3] = 200
    out = ed.run_homogeneity_edge_detection(img)
    assert out[1, 0] == 200                       # (1, 0) reads flat index 3 = (0, 3)
    one = np.full((1, 1), 9, np.uint8)
    assert ed.run_homogeneity_edge_detection(one)[0, 0] == 9


def test_dog_reads_zero_past_the_image():
    img = _img(6, 7, seed=5)
    tall = np.zeros((8, 7), np.uint8)
    tall[:6] = img
    # The last row of the 6-row image reads row 6 (zeros), exactly as the taller zero-padded image.
    np.testing.assert_array_equal(ed.run_dog_edge_detection(img), ed.run_dog_edge_detection(tall)[:6])


def test_adaptive_does_not_modify_input():
    img = _img(12, 13, seed=2)
    keep = img.copy()
    out = ed.run_adaptive_edge_detection(img)
    np.testing.assert_array_equal(img, keep)
    assert out.shape == img.shape and set(np.unique(out)) <= {0, 255}


@pytest.mark.parametrize("fn", [ed.run_gradient_edge_detection, ed.run_prewitt_edge_detection,
                                ed.run_roberts_edge_detection, ed.run_frei_chen_edge_detection,
                                ed.run_scharr_edge_detection, ed.run_compass_edge_detection,
                                ed.run_range_edge_detection, ed.run_homogeneity_edge_detection,
                                ed.run_difference_edge_detection, ed.run_line_edge_detection,
                                ed.run_nevatia_edge_detection, ed.run_dog_edge_detection,
                                ed.run_edge_detection_using_fast_dog, ed.run_45_diagonal_sobel_edge_detection,
                                ed.run_135_diagonal_sobel_edge_detection,
                                ed.run_45_and_135_diagonal_sobel_edge_detection,
                                ed.make_normalized_diagonal_sobel_edge_map,
                                ed.make_normalized_sobel_edge_map])
@pytest.mark.parametrize("shape", [(0, 0), (1, 1), (2, 2), (3, 3), (5, 7), (480, 720)])
def test_edge_sizes(fn, shape):
    out = fn(_img(*shape, seed=sum(shape)))
    assert out.shape == shape and out.dtype == np.uint8


def test_small_3x3_outputs_are_zero():
    # No interior pixel: the 3x3 detectors leave the zero-initialized output.
    for fn in (ed.run_gradient_edge_detection, ed.run_prewitt_edge_detection, ed.run_scharr_edge_detection):
        assert not fn(_img(2, 2, seed=1)).any()
    # Normalized maps with no interior: min = 10000, max = -10000 -> constant 127.
    assert (ed.make_normalized_diagonal_sobel_edge_map(_img(2, 3)) == 127).all()


def test_rejects_invalid_arguments():
    with pytest.raises(ValueError):
        ed.run_nevatia_edge_detection(np.zeros((481, 721), np.uint8))
    with pytest.raises(ValueError):
        ed.run_edge_detection_using_fast_dog(np.zeros((480, 721), np.uint8))
    with pytest.raises(ValueError):
        ed.run_classic_edge_detectors(np.zeros((6, 8), np.uint8))
    ok = ed.run_classic_edge_detectors(np.zeros((6, 8), np.uint8), ed.EdgeDetectionConfig(CLASSIC_PADDING_METHOD=0))
    assert len(ok) == 6 and ok[0].shape == (6, 8)
    with pytest.raises(ValueError):
        ed.run_classic_edge_detectors(np.zeros((20, 20), np.uint8), ed.EdgeDetectionConfig(CLASSIC_KSIZE_LOG=8))
    for shape in ((3, 10), (10, 1), (6, 3), (0, 1), (0, 2)):            # (H, W)
        with pytest.raises(ValueError):
            ed.run_adaptive_edge_detection(np.zeros(shape, np.uint8))
    for shape in ((4, 2), (5, 3), (4, 4), (0, 0), (1, 0)):
        assert ed.run_adaptive_edge_detection(np.zeros(shape, np.uint8)).shape == shape
    with pytest.raises(ValueError):
        ed.run_compass_edge_detection(np.zeros((5, 5), np.uint8), ed.EdgeDetectionConfig(COMPASS_TYPE=5))
    with pytest.raises(ValueError):
        ed.run_line_edge_detection(np.zeros((5, 5), np.uint8), ed.EdgeDetectionConfig(LINE_DEGREE_TYPE=0))
    with pytest.raises(ValueError):
        ed.detect_gradient_two_methods(np.zeros((5, 5), np.uint8), 2)
    with pytest.raises(ValueError):
        ed.run_dog_edge_detection(np.zeros((5, 5), np.uint8), ed.EdgeDetectionConfig(DOG_SIZE=4))
    with pytest.raises(ValueError):
        ed.run_range_edge_detection(np.zeros((5, 5), np.uint8), ed.EdgeDetectionConfig(MASK_WIDTH=0))
    with pytest.raises(ValueError):
        ed.run_gradient_edge_detection(np.zeros((5, 5, 3), np.uint8))


def test_detect_gradient_two_pixel_method():
    img = _img(6, 7, seed=3).astype(np.int64)
    h, v = ed.detect_gradient_two_methods(img.astype(np.uint8), 1)
    np.testing.assert_array_equal(h[1:-1, 1:-1], np.abs(img[:-2, 1:-1] - img[1:-1, 1:-1]))
    np.testing.assert_array_equal(v[1:-1, 1:-1], np.abs(img[1:-1, :-2] - img[1:-1, 1:-1]))
