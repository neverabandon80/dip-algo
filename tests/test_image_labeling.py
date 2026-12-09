"""Golden tests of ``dip_algo.segmentation.image_labeling`` (IMAGE_LABELING cases 1-5).

Every case first binarizes the driver's gray plane with ``RunFixedThresholding``
(threshold 127 for cases 1-2, 200 for cases 3-5). The bounding-box drawing of cases 1-2
belongs to the driver and is reproduced here with cv2 (``cvRectangle``, green,
thickness 1), including its index quirk in case 2 (it draws ``blobs[1..N]`` although
``Run4WayLabeling`` stores component ``L`` at ``blobs[L - 1]``).

Besides the captured windows, the harness override (case_overrides.inc) records the
real results: label maps, blob tables and per-blob descriptor values. Blob tables of
``BlobInfo`` are compared as (int32, float32, float64) tables (``blob_info_to_tables``).
All outputs, including the float ones, must match exactly (no TOLERANCES): the port
keeps the C ``double``/``float`` operation order and calls the same libm functions
(``pow``/``powf``, ``atanf``, ``sqrtf``) as the reference build. The console output of
cases 3-4 (``printf``) is also compared character by character.
"""
import cv2
import numpy as np
import pytest

from dip_algo.segmentation import image_labeling as il
from dip_algo.segmentation.image_binarization import run_fixed_thresholding

from ._golden import check_outputs, golden_params, load_inputs

_GREEN = (0, 255, 0, 0)


def _rect(img, x0, y0, x1, y1):
    cv2.rectangle(img, (x0, y0), (x1, y1), _GREEN, 1, cv2.LINE_8, 0)


def _case1(i):
    binary = run_fixed_thresholding(i.gray, 127)
    labels, blobs, label = il.run_8way_labeling(binary)
    disp = i.a.copy()
    for x0, y0, x1, y1 in zip(*(blobs[n][1:label].tolist() for n in ("minX", "minY", "maxX", "maxY"))):
        _rect(disp, x0, y0, x1, y1)
    tab = np.stack([blobs[n].astype(np.int32) for n in il.BLOB_INFO_8WAY_DTYPE.names], axis=1)
    return {"Fixed_Threshold_Binary_Video": binary, "8_Way_Labeling_Bounding_Box": disp,
            "labels": labels.astype(np.int32), "blobs": tab, "return": np.array([[label]], np.int32)}


def _case2(i):
    binary = run_fixed_thresholding(i.gray, 127)
    blobs, num = il.run_4way_labeling(binary)
    disp = i.a.copy()
    # driver quirk: blobs[1..N] although component L is at blobs[L - 1]
    for x0, y0, x1, y1 in zip(*(blobs[n][1:num + 1].tolist() for n in ("minX", "minY", "maxX", "maxY"))):
        _rect(disp, x0, y0, x1, y1)
    tab = np.stack([blobs[n] for n in il.BLOB_INFO_4WAY_DTYPE.names], axis=1).astype(np.int32)
    return {"Fixed_Threshold_Binary_Video": binary, "4_Way_Labeling_Bounding_Box": disp,
            "blobs": tab, "return": np.array([[num]], np.int32)}


def _union_find(i):
    binary = run_fixed_thresholding(i.gray, 200)
    labels, num = il.run_labeling_using_union_finding(binary, 8)
    return binary, labels, num


def _features(labels, k):
    """Case 3 values of blob ``k`` in printf order (float values as double)."""
    cen = il.calculate_object_centroid(labels, k)
    ell = il.calculate_ellipse_feature(labels, k)
    return [il.count_object_pixels(labels, k), float(il.calculate_object_area(labels, k)),
            float(il.calculate_aspect_ratio(labels, k)), cen[0], cen[1],
            il.calculate_triangularity(labels, k), il.calculate_ellipticity(labels, k),
            ell.maj_axis_len, ell.min_axis_len, ell.aspect_ratio, ell.eccentricity, ell.orientation,
            il.calculate_equivalent_diameter(labels, k)]


def _moments(labels, k):
    return (list(il.calculates_hu_rst_invariant_moment(labels, k))
            + list(il.calculates_flusser_affine_invariant_moment(labels, k)))


def _case3(i):
    binary, labels, num = _union_find(i)
    out = {"Fixed_Threshold_Binary_Video": binary,
           "Converted_Binary_From_Label_Video": il.convert_label_image_to_binary_image(labels),
           "labels": labels, "blob_num": np.array([[num]], np.int32)}
    if num > 0:
        out["features"] = np.array([_features(labels, k) for k in range(1, num + 1)], np.float64)
    return out


def _case4(i):
    binary, labels, num = _union_find(i)
    out = {"Fixed_Threshold_Binary_Video": binary,
           "Converted_Binary_From_Label_Video": il.convert_label_image_to_binary_image(labels),
           "labels": labels, "blob_num": np.array([[num]], np.int32)}
    if num > 0:
        out["moments"] = np.array([_moments(labels, k) for k in range(1, num + 1)], np.float64)
    return out


_W1 = ("1.Blob_Analysis(Scaled)- 1.Ellipse Feature: O(Orientation), A(Aspect Ratio), E(Eccentricity), "
       "L(Major Axis), S(Minor Axis), 2.Basic Feature: D(Equivalent Diameter), E(Ellipticity), T(Triangularity), "
       "R(Real Area), S(Size), C(Compactness), A(Aspect Ratio)")
_W2 = ("2.Blob_Analysis(Scaled)- 1.Hu Moment: P1(Phi1), P2(Phi2), P3(Phi3), P4(Phi4), P5(Phi5), P6(Phi6), "
       "P7(Phi7), 2.Flusser Affine Moment: I1, I2, I3, I4")


def _case5(i):
    binary = run_fixed_thresholding(i.gray, 200)
    c1, c2, labels, blobs = il.analyze_blobs(i.a, i.a, i.gray, binary)
    ints, floats, doubles = il.blob_info_to_tables(blobs)
    return {"Fixed_Threshold_Binary_Video": binary, _W1: c1, _W2: c2, "labels": labels.astype(np.int32),
            "blob_ints": ints, "blob_floats": floats, "blob_doubles": doubles}


CASES = {
    "IMAGE_LABELING_1": _case1,
    "IMAGE_LABELING_2": _case2,
    "IMAGE_LABELING_3": _case3,
    "IMAGE_LABELING_4": _case4,
    "IMAGE_LABELING_5": _case5,
}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("image_labeling", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    check_outputs(CASES[case](inp), in_dir, man)


def _cf(v):
    return il._cfmt("%f", v)


def _cg(v):
    return il._cfmt("%g", v)


def _printf3(labels, num):
    s = [f"Blob Number: {num}\n"]
    for k in range(1, num + 1):
        f = _features(labels, k)
        s += [f"Current Blob Number: {k}\n", f"1.Pixel Count: {f[0]}\n", f"2.Area: {_cf(f[1])}\n",
              f"3.Aspect Ratio: {_cf(f[2])}\n", f"4.Centroid: ({_cf(f[3])}, {_cf(f[4])})\n",
              f"5.Triangularity: {_cf(f[5])}\n", f"6.Ellipticity: {_cf(f[6])}\n", "7.Ellipse Features\n",
              f"  -> major axis length: {_cf(f[7])}\n", f"  -> minor axis length: {_cf(f[8])}\n",
              f"  -> aspect ratio: {_cf(f[9])}\n", f"  -> eccentricity: {_cf(f[10])}\n",
              f"  -> orientation: {_cf(f[11])}\n", f"8.Equivalent Diameter: {_cf(f[12])}\n", "\n"]
    return s


def _printf4(labels, num):
    s = [f"Blob Number: {num}\n"]
    for k in range(1, num + 1):
        m = [_cg(v) for v in _moments(labels, k)]
        s += [f"Current Blob Number: {k}\n",
              "1.Hu's RST Invariant Moment: " + ", ".join(f"phi{j + 1} = {m[j]}" for j in range(7)) + "\n",
              "2.Flusser's Affine Invariant Moment: " + ", ".join(f"I{j + 1} = {m[7 + j]}" for j in range(4)) + "\n",
              "\n"]
    return s


@pytest.mark.parametrize("case,in_dir,layout", [p for p in golden_params("image_labeling", CASES)
                                                if p.values[0] in ("IMAGE_LABELING_3", "IMAGE_LABELING_4")
                                                and p.values[2] == "contiguous"])
def test_printf(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    _, labels, num = _union_find(inp)
    got = (_printf3 if case == "IMAGE_LABELING_3" else _printf4)(labels, num)
    assert "".join(got) == "".join(man["printf"])


def test_union_find_and_4way_agree_on_components():
    rng = np.random.default_rng(1)
    img = np.where(rng.random((23, 31)) < 0.45, 255, 0).astype(np.uint8)
    lab4, n4 = il.run_labeling_using_union_finding(img, 4)
    blobs, n = il.run_4way_labeling(img)
    assert n == n4
    for k in range(1, n + 1):
        ys, xs = np.nonzero(lab4 == k)
        b = blobs[k - 1]
        assert b["realArea"] == len(xs) and b["minX"] == xs.min() and b["minY"] == ys.min()


def test_8way_labels_cover_foreground():
    rng = np.random.default_rng(2)
    img = np.where(rng.random((19, 27)) < 0.4, 255, 0).astype(np.uint8)
    labels, blobs, label = il.run_8way_labeling(img)
    lab8, n8 = il.run_labeling_using_union_finding(img, 8)
    assert label - 1 == n8
    fg = img > 0
    assert np.all((labels[fg] >= 2) & (labels[fg] <= label))
    assert np.all(blobs["realArea"][1:label] == np.bincount(labels[fg], minlength=label + 1)[2:label + 1])


def test_4way_too_many_components_raises():
    img = np.zeros((2, 2 * 501), np.uint8)
    img[0, ::2] = 255  # 501 isolated pixels
    with pytest.raises(ValueError):
        il.run_4way_labeling(img)
    blobs, n = il.run_4way_labeling(img, il.ImageLabelingConfig(MAX_BLOB_LABEL_4WAY=501))
    assert n == 501


def test_4way_limit_boundary():
    img = np.zeros((2, 1000), np.uint8)
    img[0, ::2] = 255  # exactly MAX_BLOB_LABEL_4WAY isolated pixels
    blobs, n = il.run_4way_labeling(img)
    assert n == 500
    assert np.array_equal(blobs["label"], np.arange(1, 501))
    assert np.array_equal(blobs["minX"], np.arange(0, 1000, 2))


def test_4way_counts_every_component():
    # The components are counted past the table length and past the 16-bit range.
    img = np.zeros((520, 520), np.uint8)
    img[::2, ::2] = 255
    with pytest.raises(ValueError, match="^67600 "):
        il.run_4way_labeling(img)
    blobs, n = il.run_4way_labeling(img, il.ImageLabelingConfig(MAX_BLOB_LABEL_4WAY=67600))
    assert n == 67600 and blobs["label"][-1] == 67600


def test_rejects_wrong_inputs():
    with pytest.raises(ValueError):
        il.run_8way_labeling(np.zeros((4, 4, 3), np.uint8))
    with pytest.raises(ValueError):
        il.run_labeling_using_union_finding(np.zeros((4, 4), np.uint8), 6)
    lab = np.zeros((4, 4), np.int32)
    with pytest.raises(ValueError):
        il.count_object_pixels(lab, 0)
    with pytest.raises(ValueError):
        il.calculate_aspect_ratio(lab, 1)
    with pytest.raises(ValueError):
        il.calculate_object_centroid(lab, 1)
    with pytest.raises(ValueError):
        il.count_object_pixels(lab.astype(np.int64), 1)
    with pytest.raises(ValueError):
        il.analyze_blobs(np.zeros((4, 4, 3), np.uint8), np.zeros((4, 4, 3), np.uint8),
                         np.zeros((4, 5), np.uint8), np.zeros((4, 4), np.uint8))


def test_central_moments():  # values computed by the original functions (m00, m01, m10, m11, ...)
    y, x = np.mgrid[:30, :40]
    labels = np.where(2 * (x - 10) ** 2 + (y - 7) ** 2 < 60, 1, np.where((x > 20) & ((x + y) % 3 > 0), 2, 0))
    labels = labels.astype(np.int32)
    assert il.calculate_central_moment(labels, 1) == (137, 0, 0, 0, 2040, 1086, 0, 0, 0, 0)
    assert il.calculate_normalized_central_moment(labels, 1) == (
        137, 0, 0, 0, 0.10868986094091321, 0.057861367147956734, 0, 0, 0, 0)
    assert il.calculate_central_moment(labels, 2) == (
        380, 0, 0, 29.999999999999574, 28464.736842105249, 11400, 28.421052631578732, 630.00000000009459,
        -9.7229916901387696, 0)
    assert il.calculate_normalized_central_moment(labels, 2) == (
        380, 0, 0, 0.00020775623268697764, 0.19712421635806959, 0.078947368421052627, 1.009673986962347e-05,
        0.00022381106711002221, -3.4541478502722379e-06, 0)
