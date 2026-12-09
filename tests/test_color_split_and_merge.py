"""Golden tests of ``dip_algo.color.color_split_and_merge``
(COLOR_SPLIT_AND_MERGE cases 1-20).

Every case passes the color (BGR) input and captures uint8 windows; all must match
exactly (no TOLERANCES). The outputs were identical in a second run of the same harness
binary (deterministic). Besides the golden sets, every ported conversion was compared
with the original object code on all 2^24 RGB colors (0 mismatches; porting report); the
literal-transcription tests below pin the branches the small golden inputs do not reach
(black and gray pixels, the Kender "min = RED" branch with ``PI = 3.14f``, the
undefined values of L1L2L3 / NrNgNb / SCT).
"""
import math

import numpy as np
import pytest

from dip_algo.color import color_split_and_merge as csm

from ._golden import check_outputs, golden_params, load_inputs

GS = "Gray_Scale_Video"
K = "(Using Kender`s formulation)"
RUTA = "(Using Ruta`s formulation)"
SCT = "(Spherical Coordinate Transform)"


def _named(names, planes):
    return dict(zip(names, planes))


CASES = {
    "COLOR_SPLIT_AND_MERGE_1": lambda i: _named(
        [f"{GS}[R*0.2999+G*0.587+B*0.114]", f"{GS}[(R+G+B)/3]", f"{GS}[G]",
         f"{GS}[root(R^2+G^2+B^2)/root(3)]", f"{GS}[R*0.212671+G*0.715160+B*0.071169]"],
        csm.convert_rgb_data_to_various_gray_scale(i.a)),
    "COLOR_SPLIT_AND_MERGE_2": lambda i: _named(
        ["H_Channel_Video(Hue)", "S_Channel_Video(Saturation)", "I_Channel_Video(Intensity)"],
        csm.convert_rgb_data_to_hsi_data(i.a)),
    "COLOR_SPLIT_AND_MERGE_3": lambda i: _named(
        ["C_Channel_Video(Cyan)", "M_Channel_Video(Magenta)", "Y_Channel_Video(Yellow)"],
        csm.convert_rgb_data_to_cmy_data(i.a)),
    "COLOR_SPLIT_AND_MERGE_4": lambda i: _named(
        ["C_Channel_Video(Cyan)", "M_Channel_Video(Magenta)", "Y_Channel_Video(Yellow)", "K_Channel_Video(Black)"],
        csm.convert_rgb_data_to_cmyk_data(i.a)),
    "COLOR_SPLIT_AND_MERGE_5": lambda i: _named(
        ["H_Channel_Video(Hue)", "S_Channel_Video(Saturation)", "L_Channel_Video(Lightness)"],
        csm.convert_rgb_data_to_hsl_data(i.a)),
    "COLOR_SPLIT_AND_MERGE_6": lambda i: _named(
        ["H_Channel_Video(Hue)", "L_Channel_Video(Lightness)", "S_Channel_Video(Saturation)"],
        csm.convert_rgb_data_to_hls_data(i.a)),
    "COLOR_SPLIT_AND_MERGE_7": lambda i: _named(
        ["Y_Channel_Video(Luminance)", "I_Channel_Video(In-phase modulation)",
         "Q_Channel_Video(Quadradure-modulation in NTSC system)"],
        csm.convert_rgb_data_to_yiq_data(i.a)),
    "COLOR_SPLIT_AND_MERGE_8": lambda i: _named(
        ["Y_Channel_Video(Luminance)", "U_Channel_Video(Chrominance)", "V_Channel_Video(Chrominance)"],
        csm.convert_rgb_data_to_yuv_data(i.a)),
    "COLOR_SPLIT_AND_MERGE_9": lambda i: _named(
        ["X_Channel_Video(CIE Space)", "Y_Channel_Video(CIE Space)", "Z_Channel_Video(CIE Space)"],
        csm.convert_rgb_data_to_xyz_data(i.a)),
    "COLOR_SPLIT_AND_MERGE_10": lambda i: _named(
        ["L_Channel_Video(CIE Space)", "A_Channel_Video(CIE Space)", "B_Channel_Video(CIE Space)"],
        csm.convert_rgb_data_to_lab_data(i.a)),
    "COLOR_SPLIT_AND_MERGE_11": lambda i: _named(
        ["L_Channel_Video(CIE Space)", "U_Channel_Video(CIE Space)", "V_Channel_Video(CIE Space)"],
        csm.convert_rgb_data_to_luv_data1(i.a)),
    "COLOR_SPLIT_AND_MERGE_12": lambda i: _named(
        ["Y_Channel_Video(Luminance)", "C1_Channel_Video(Chrominance)", "C2_Channel_Video(Chrominance)"],
        csm.convert_rgb_data_to_ycc_data(i.a)),
    "COLOR_SPLIT_AND_MERGE_13": lambda i: _named(
        ["Y_Channel_Video(Luminance)", "Co_Channel_Video(Chrominance)", "Cg_Channel_Video(Chrominance)"],
        csm.convert_rgb_data_to_ycocg_data(i.a)),
    "COLOR_SPLIT_AND_MERGE_14": lambda i: _named(
        ["Y_Channel_Video(Luminance)", "Cb_Channel_Video(Chrominance)", "Cr_Channel_Video(Chrominance)"],
        csm.convert_rgb_data_to_ycbcr_data(i.a)),
    "COLOR_SPLIT_AND_MERGE_15": lambda i: _named(
        ["L1_Channel_Video", "L2_Channel_Video", "L3_Channel_Video"],
        csm.convert_rgb_data_to_l1l2l3_data(i.a)),
    "COLOR_SPLIT_AND_MERGE_16": lambda i: _named(
        ["Normalized_Red_Channel_Video", "Normalized_Green_Channel_Video", "Normalized_Blue_Channel_Video"],
        csm.convert_rgb_data_to_nr_ng_nb_data(i.a)),
    "COLOR_SPLIT_AND_MERGE_18": lambda i: _named(
        ["I1_Channel_Video", "I2_Channel_Video", "I3_Channel_Video"],
        csm.convert_rgb_data_to_i1i2i3_data(i.a)),
    "COLOR_SPLIT_AND_MERGE_19": lambda i: _named(
        [f"L_Channel_Video{SCT}", f"Angle_A_Channel_Video{SCT}", f"Angle_B_Channel_Video{SCT}"],
        csm.convert_rgb_data_to_sct_data(i.a)),
    "COLOR_SPLIT_AND_MERGE_17": lambda i: _named(
        [f"H_Channel_Video{K}", f"S_Channel_Video{K}", f"I_Channel_Video{K}"],
        csm.convert_rgb_data_to_kender_hsi_data(i.a)),
    "COLOR_SPLIT_AND_MERGE_20": lambda i: _named(
        [f"Red_Channel_Video{RUTA}", f"Blue_Channel_Video{RUTA}", f"Yellow_Channel_Video{RUTA}"],
        csm.convert_rgb_data_to_rby_data(i.a)),
}

ALL = [csm.convert_rgb_data_to_various_gray_scale, csm.convert_rgb_data_to_hsi_data,
       csm.convert_rgb_data_to_cmy_data, csm.convert_rgb_data_to_cmyk_data,
       csm.convert_rgb_data_to_hsl_data, csm.convert_rgb_data_to_hls_data,
       csm.convert_rgb_data_to_yiq_data, csm.convert_rgb_data_to_yuv_data,
       csm.convert_rgb_data_to_xyz_data, csm.convert_rgb_data_to_lab_data,
       csm.convert_rgb_data_to_luv_data1, csm.convert_rgb_data_to_ycc_data,
       csm.convert_rgb_data_to_ycocg_data, csm.convert_rgb_data_to_ycbcr_data,
       csm.convert_rgb_data_to_kender_hsi_data, csm.convert_rgb_data_to_rby_data,
       csm.convert_rgb_data_to_l1l2l3_data, csm.convert_rgb_data_to_nr_ng_nb_data,
       csm.convert_rgb_data_to_i1i2i3_data, csm.convert_rgb_data_to_sct_data]


@pytest.mark.parametrize("case,in_dir,layout", golden_params("color_split_and_merge", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    got = CASES[case](inp)
    assert set(got) == set(man["outputs"])
    check_outputs(got, in_dir, man)


# ------------------------------------------------------------------ literal transcriptions
def _uc(v):
    """(unsigned char)Limit(v) for a double (NaN -> 0 as in the reference build)."""
    if v != v:
        return 0
    return int(255 if v > 255 else (0 if v < 0 else v))


def _rnd(x):
    return int(x - 0.5 if x < 0.0 else x + 0.5)


def _lim(v):
    return 255 if v > 255 else (0 if v < 0 else v)


def _ref_hsi(r, g, b):
    i = (r + g + b) / 3.0
    with np.errstate(all="ignore"):
        s = 255.0 * (1.0 - (np.float64(3.0) / np.float64(r + g + b)) * min(r, min(g, b)))
    if r == g == b:
        h = 0.0
    else:
        h = math.acos((r - 0.5 * g - 0.5 * b) / math.sqrt((r - g) ** 2 + (r - b) * (g - b))) * 57.2957951
        if b / i > g / i:
            h = 360.0 - h
        h = (h / 360.0) * 255.0
    return _uc(h), _uc(float(s)), _uc(i)


def _ref_kender(r, g, b, und=0):
    t = r + g + b
    pi = float(np.float32(3.14))  # PI of the translation unit (HOGFeatureConfig.h)
    if r > b and g >= b:
        hs = (1.0471975511965977461542144610932 + math.atan2(1.7320508075688772935274463415059 * (g - r), g - b + r - b),
              1.0 - 3.0 * b / t)
    elif g > r:
        hs = (pi + math.atan2(1.7320508075688772935274463415059 * (b - g), b - r + g - r), 1.0 - 3.0 * r / t)
    elif b > g:
        hs = (5.2359877559829887307710723054658 + math.atan2(1.7320508075688772935274463415059 * (r - b), r - g + b - g),
              1.0 - 3.0 * g / t)
    elif r > b:
        hs = (0.0, 1.0 - 3.0 * b / t)
    else:
        if r == 0:
            return und, und, 0
        return und, 0, _lim(_rnd(0.0039215686274509803921568627450980 * r * 255.0))
    i = 0.0013071895424836601307189542483660 * t
    return _lim(_rnd(hs[0] * 255.0)), _lim(_rnd(hs[1] * 255.0)), _lim(_rnd(i * 255.0))


def _ref_rby(r, g, b):
    s = r + g + b
    if s == 0:
        return 0, 0, 0
    f32 = np.float32
    out = []
    for d in (min(r - g, r - b), min(b - r, b - g), min(r - b, g - b)):
        f = f32(d) / f32(s) if d > 0 else f32(0.0)
        out.append(_uc(float(f32(f * f32(255))) + 0.5))
    return tuple(out)


def _ref_ycocg(r, g, b):
    def rd(x):
        return x - 0.5 if x < 0.0 else x + 0.5
    return (_lim(int(rd(r / 4.0) + rd(g / 2.0) + rd(b / 4.0))), _lim(int(rd(r / 2.0) - rd(b / 2.0))),
            _lim(int(rd(-1.0 * r / 4.0) + rd(g / 2.0) - rd(b / 4.0))))


def _ref_l1l2l3(r, g, b, und=0):
    t = ((r - g) * (r - g), (r - b) * (r - b), (g - b) * (g - b))
    s = float(t[0] + t[1] + t[2])
    if s == 0:
        return und, und, und
    n = 1.0 / s
    return tuple(_lim(_rnd(n * x * 255.0)) for x in t)


def _ref_nrgb(r, g, b, und=0):
    s = float(r + g + b)
    if s == 0:
        return und, und, und
    n = 1.0 / s
    return tuple(_lim(_rnd(n * x * 255.0)) for x in (r, g, b))


def _ref_ohta(r, g, b):
    return (_lim(_rnd(0.33333333333333333333333333333333 * (r + g + b))), _lim(_rnd(0.5 * (r - b))),
            _lim(_rnd(0.25 * (2 * g - r - b))))


def _ref_sct(r, g, b, und=0.0):
    if r == 0 and g == 0:
        return _lim(_rnd(float(b))), (_lim(_rnd(und)) if b == 0 else 0), 0
    L = math.sqrt(float(r * r + g * g + b * b))
    return _lim(_rnd(L)), _lim(_rnd(math.acos(b / L) * 255.0)), _lim(_rnd(math.atan2(g, r) * 255.0))


def _colors(seed=0):
    """Random colors plus gray, black, white and two-equal-channel colors."""
    rng = np.random.default_rng(seed)
    special = [(v, v, v) for v in (0, 1, 7, 128, 254, 255)] + [
        (0, 0, 5), (0, 5, 0), (5, 0, 0), (200, 10, 10), (10, 200, 10), (10, 10, 200),
        (10, 200, 200), (200, 10, 200), (200, 200, 10), (255, 0, 0), (0, 255, 0), (0, 0, 255)]
    rnd = [tuple(int(x) for x in rng.integers(0, 256, 3)) for _ in range(400)]
    rgb = np.array(special + rnd, np.uint8)
    return np.ascontiguousarray(rgb[None, :, ::-1])  # (1, N, 3) BGR


@pytest.mark.parametrize("func,ref", [
    (csm.convert_rgb_data_to_hsi_data, _ref_hsi),
    (csm.convert_rgb_data_to_kender_hsi_data, _ref_kender),
    (csm.convert_rgb_data_to_rby_data, _ref_rby),
    (csm.convert_rgb_data_to_ycocg_data, _ref_ycocg),
    (csm.convert_rgb_data_to_l1l2l3_data, _ref_l1l2l3),
    (csm.convert_rgb_data_to_nr_ng_nb_data, _ref_nrgb),
    (csm.convert_rgb_data_to_i1i2i3_data, _ref_ohta),
    (csm.convert_rgb_data_to_sct_data, _ref_sct),
])
def test_matches_literal(func, ref):
    img = _colors()
    got = np.stack(func(img), -1)[0]
    exp = np.array([ref(int(p[2]), int(p[1]), int(p[0])) for p in img[0]], np.uint8)
    np.testing.assert_array_equal(got, exp)


def test_known_values():
    px = lambda b, g, r: np.array([[[b, g, r]]], np.uint8)  # noqa: E731
    # HSI black pixel: S = 255 * (1 - inf * 0) = NaN -> 0.
    assert [int(p[0, 0]) for p in csm.convert_rgb_data_to_hsi_data(px(0, 0, 0))] == [0, 0, 0]
    # Kender: achromatic -> undefined hue (and saturation for black).
    cfg = csm.ColorSplitAndMergeConfig(UNDEFINED_VAL_KENDERHSI=7.9)
    assert [int(p[0, 0]) for p in csm.convert_rgb_data_to_kender_hsi_data(px(0, 0, 0), cfg)] == [7, 7, 0]
    assert [int(p[0, 0]) for p in csm.convert_rgb_data_to_kender_hsi_data(px(9, 9, 9), cfg)] == [7, 0, 9]
    # Kender "min = RED" branch uses PI = 3.14f: pure green -> ROUND((3.14f - pi/3) * 255).
    h = csm.convert_rgb_data_to_kender_hsi_data(px(0, 100, 0))[0][0, 0]
    assert h == _lim(_rnd((float(np.float32(3.14)) + math.atan2(-1.7320508075688772935274463415059 * 100, 200)) * 255))
    # YCC C2 uses red twice: independent of green.
    a = csm.convert_rgb_data_to_ycc_data(px(30, 0, 90))[2]
    b = csm.convert_rgb_data_to_ycc_data(px(30, 250, 90))[2]
    assert a[0, 0] == b[0, 0]
    # Undefined values: L1L2L3 (gray), NrNgNb (black), SCT angle A (black, via Limit(ROUND)).
    C = csm.ColorSplitAndMergeConfig
    assert [int(p[0, 0]) for p in csm.convert_rgb_data_to_l1l2l3_data(px(5, 5, 5), C(UNDEFINED_VAL_L1L2L3=9.7))] == [9] * 3
    assert [int(p[0, 0]) for p in csm.convert_rgb_data_to_nr_ng_nb_data(px(0, 0, 0), C(UNDEFINED_VAL_NRNGNB=3.0))] == [3] * 3
    for und, exp in ((7.5, 8), (-7.5, 0), (300.0, 255), (-0.4, 0)):
        got = [int(p[0, 0]) for p in csm.convert_rgb_data_to_sct_data(px(0, 0, 0), C(UNDEFINED_VAL_SCT=und))]
        assert got == [0, exp, 0], (und, got)
    assert [int(p[0, 0]) for p in csm.convert_rgb_data_to_sct_data(px(9, 0, 0), C(UNDEFINED_VAL_SCT=50.0))] == [9, 0, 0]
    # RBY black pixel stays 0; CMYK of white.
    assert not np.stack(csm.convert_rgb_data_to_rby_data(px(0, 0, 0))).any()
    assert [int(p[0, 0]) for p in csm.convert_rgb_data_to_cmyk_data(px(255, 255, 255))] == [0, 0, 0, 0]


# ------------------------------------------------------------------ sizes and validation
@pytest.mark.parametrize("shape", [(0, 0), (0, 5), (1, 1), (2, 3), (7, 9), (47, 63), (480, 720), (481, 721)])
def test_edge_sizes_run(shape):
    # No fixed work buffers in the original class: every size works
    # (run with NUMBA_BOUNDSCHECK=1 to check every index).
    img = np.random.default_rng(3).integers(0, 256, shape + (3,), dtype=np.uint8)
    for f in ALL:
        out = f(img)
        assert all(p.shape == shape and p.dtype == np.uint8 for p in out)
        assert all(p.flags.c_contiguous for p in out)


def test_validation():
    with pytest.raises(ValueError):
        csm.convert_rgb_data_to_hsi_data(np.zeros((4, 4), np.uint8))
    with pytest.raises(ValueError):
        csm.convert_rgb_data_to_cmy_data(np.zeros((4, 4, 3), np.float32))
    img = np.zeros((2, 2, 3), np.uint8)
    for v in (-1.0, 256.0, float("nan"), 1e10):
        with pytest.raises(ValueError, match="UNDEFINED_VAL_KENDERHSI"):
            csm.convert_rgb_data_to_kender_hsi_data(img, csm.ColorSplitAndMergeConfig(UNDEFINED_VAL_KENDERHSI=v))
        for name, f in (("UNDEFINED_VAL_L1L2L3", csm.convert_rgb_data_to_l1l2l3_data),
                        ("UNDEFINED_VAL_NRNGNB", csm.convert_rgb_data_to_nr_ng_nb_data)):
            with pytest.raises(ValueError, match=name):
                f(img, csm.ColorSplitAndMergeConfig(**{name: v}))
    for v in (float("nan"), float("inf"), 2.0**31, -(2.0**31)):
        with pytest.raises(ValueError, match="UNDEFINED_VAL_SCT"):
            csm.convert_rgb_data_to_sct_data(img, csm.ColorSplitAndMergeConfig(UNDEFINED_VAL_SCT=v))
