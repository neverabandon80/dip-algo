"""Golden tests of ``dip_algo.filtering.noise_removal`` (NOISE_REMOVAL cases 1-5 and 7-56).

Cases 1-43 and 55-56 take the gray plane, cases 44-54 the BGR input, all with the
driver's arguments. All outputs are uint8 and must match exactly (no TOLERANCES). Every
output was identical in two further runs of the same harness binary, except case 23
(see below). Some cases of the original are not included for licensing reasons.

Case 23 (SUSAN): the original indexes its brightness weight buffer without the +255
offset, so every negative gray difference reads one of the 255 doubles before the
``malloc`` block (heap contents). The captured window ``SUSAN_Filtered_Video(...)`` is a
frozen snapshot and is NOT compared; the harness override records instead
``zero_heap:<window>``, the same call in a fresh thread with a zeroed block directly before
the weight buffer, which the port (out-of-buffer weights defined as 0) must match.

Case 44 also carries the override output ``srand1:Gaussian_Noise_Added_Color_Video``
(``AddGaussianNoiseToColorImage`` after ``srand(1)`` on the color input).

Uninitialized border pixels (BORDER_EXCLUDE): adaptive smoothing (11), MLV / MCV (17, 18)
and robust diffusion (22) read ``malloc``'ed double buffers where the original never wrote. The port defines those values as 0; the output pixels that can depend on them
(a band of ``BORDER_EXCLUDE[case]`` pixels at every image edge, derived from the default
window sizes and iteration counts) are not compared, the interior is.
"""
import numpy as np
import pytest

from dip_algo.filtering import noise_removal as nr

from ._golden import golden_params, load_inputs, load_npy


def _one(name, fn):
    return lambda i: {name: fn(i.gray)}


def _color(name, fn):
    return lambda i: {name: fn(i.a)}


CASES = {
    "NOISE_REMOVAL_1": _one("3_by_3_Gaussian_Filtered_Video", nr.run_3by3_gaussian_filtering),
    "NOISE_REMOVAL_2": _one("5_by_5_Gaussian_Filtered_Video", nr.run_5by5_gaussian_filtering),
    "NOISE_REMOVAL_3": _one("Classical_Median_Filtered_Video", nr.run_classical_median_filtering),
    "NOISE_REMOVAL_4": _one("Constant_Time_Median_Filtered_Video", nr.run_constant_time_median_filtering),
    "NOISE_REMOVAL_5": _one("Separable_Gaussian_Filtered_Video", nr.run_separable_gaussian_filtering),
    "NOISE_REMOVAL_7": _one("Symmetric_Nearest_Neighbor_Filtered_Video", nr.run_symmetric_nearest_neighbor_filtering),
    "NOISE_REMOVAL_8": _one("Local_Contrast_Entropy_Filtered_Video", nr.run_local_contrast_entropy_filtering),
    "NOISE_REMOVAL_9": _one("Local_Statistics_Filtered_Video", nr.run_local_statistic_filtering),
    "NOISE_REMOVAL_10": _one("Signal_Dependent_Rank_Ordered_Mean_Filtered_Video",
                             nr.run_signal_dependent_rank_ordered_mean_filtering),
    "NOISE_REMOVAL_11": _one("Adaptive_Smoothing_Filtered_Video", nr.run_adaptive_smoothing_filtering),
    "NOISE_REMOVAL_12": _one("Gradient_Inverse_Weighted_Smoothing_Filtered_Video",
                             nr.run_gradient_inverse_weighted_smoothing_filtering),
    "NOISE_REMOVAL_13": _one("Running_Median_Filtered_Video", lambda g: nr.run_running_median_filtering(g, 5)),
    "NOISE_REMOVAL_14": _one("Separable_Median_Filtered_Video", nr.run_separable_median_filtering),
    "NOISE_REMOVAL_15": _one("Lower_Upper_Middle_Filtered_Video", nr.run_lower_upper_middle_filtering),
    "NOISE_REMOVAL_16": _one("Adaptive_Median_Of_Absolute_Deviation_Filtered_Video", nr.run_adaptive_mad_filtering),
    "NOISE_REMOVAL_17": _one("Mean_of_Least_Variance_Filtered_Video", nr.run_mean_least_variance_filtering),
    "NOISE_REMOVAL_18": _one("Mean_of_Least_Coefficient_of_Variation_Filtered_Video",
                             nr.run_mean_least_coefficient_variance_filtering),
    "NOISE_REMOVAL_19": _one("Modified_Peak_and_Valley_Filtered_Video", nr.run_modified_peak_and_valley_filtering),
    "NOISE_REMOVAL_20": _one("Mean_Filtered_Video", nr.run_mean_filtering),
    "NOISE_REMOVAL_21": _one("Sigma_Filtered_Video", nr.run_sigma_filtering),
    "NOISE_REMOVAL_22": _one("Robust_Anisotropic_Diffusion_Filtered_Video",
                             nr.run_robust_anisotropic_diffusion_filtering),
    "NOISE_REMOVAL_23": _one("SUSAN_Filtered_Video(Smallest Univalue Segment Assimilating Nucleus)",
                             nr.run_susan_filtering),
    "NOISE_REMOVAL_24": _one("Extended_Hybrid_Median_Filtered_Video", nr.run_extended_hybrid_median_filtering),
    "NOISE_REMOVAL_25": _one("Basic_Hybrid_Median_Filtered_Video", lambda g: nr.run_basic_hybrid_median_filtering(g, 3, 3)),
    "NOISE_REMOVAL_26": _one("Multi_Stage_Median_Filtered_Video", nr.run_multi_stage_median_filtering),
    "NOISE_REMOVAL_27": _one("Weighted_Median_Filtered_Video", nr.run_weighted_median_filtering),
    "NOISE_REMOVAL_28": _one("Mean_Filtered_Video_1", lambda g: nr.run_mean_filtering1(g, 0)),
    "NOISE_REMOVAL_29": _one("Weighted_Mean_Filtered_Video", lambda g: nr.run_weighted_mean_filtering(g, 1)),
    "NOISE_REMOVAL_30": _one("Alpha_Trimmed_Filtered_Video", lambda g: nr.run_alpha_trimmed_filtering(g, 3, 3, 0.0)),
    "NOISE_REMOVAL_31": _one("Minimum_Filtered_Video", lambda g: nr.run_minimum_filtering(g, 3, 3)),
    "NOISE_REMOVAL_32": _one("Maximum_Filtered_Video", lambda g: nr.run_maximum_filtering(g, 3, 3)),
    "NOISE_REMOVAL_33": _one("MidPoint_Filtered_Video", lambda g: nr.run_mid_point_filtering(g, 3, 3)),
    "NOISE_REMOVAL_34": _one("L_Filtered_Video", nr.run_l_filtering),
    "NOISE_REMOVAL_35": _one("Minimum_Mean_Square_Error_Filtered_Video",
                             lambda g: nr.run_minimum_mean_square_error_filtering(g, 3, 3, 10000.0)),
    "NOISE_REMOVAL_36": _one("Gaussian_Noise_Added_Video", nr.add_gaussian_noise_to_image),
    "NOISE_REMOVAL_37": _one("Exponential_Noise_Added_Video", nr.add_exponential_noise_to_image),
    "NOISE_REMOVAL_38": _one("Poisson_Noise_Added_Video", nr.add_poisson_noise_to_image),
    "NOISE_REMOVAL_39": _one("Uniform_Noise_Added_Video", nr.add_uniform_noise_to_image),
    "NOISE_REMOVAL_40": _one("Impulse_Noise_Added_Video", nr.add_impulse_noise_to_image),
    "NOISE_REMOVAL_41": _one("Salt_Pepper_Noise_Added_Video", nr.add_salt_and_pepper_noise_to_image),
    "NOISE_REMOVAL_42": _one("Multi_Gausssian_Noise_Added_Video", nr.add_multi_gaussian_noise_to_image),
    "NOISE_REMOVAL_43": _one("Laplacian_Noise_Added_Video", nr.add_laplacian_noise_to_image),
    "NOISE_REMOVAL_44": _color("Adaptive_Basic_Vector_Directional_Filtered_Video",
                               nr.run_adaptive_basic_vector_directional_filtering),
    "NOISE_REMOVAL_45": _color("Adaptive_Center_Weighted_Directional_Distance_Filtered_Video",
                               nr.run_adaptive_center_weighted_directional_distance_filtering),
    "NOISE_REMOVAL_46": _color("Adaptive_Center_Weighted_Vector_Directional_Filtered_Video",
                               nr.run_adaptive_center_weighted_vector_directional_filtering),
    "NOISE_REMOVAL_47": _color("Adaptive_Center_Weighted_Vector_Median_Filtered_Video",
                               nr.run_adaptive_center_weighted_vector_median_filtering),
    "NOISE_REMOVAL_48": _color("Adaptive_Hybrid_Directional_Filtered_Video", nr.run_adaptive_hybrid_directional_filtering),
    "NOISE_REMOVAL_49": _color("Adaptive_Multichannel_Non_Parametric_Filtered_Video(Using Exponential Kernel)",
                               nr.run_adaptive_multichannel_non_parametric_filtering_using_exponential_kernel),
    "NOISE_REMOVAL_50": _color("Adaptive_Multichannel_Non_Parametric_Filtered_Video(Using Gaussian Kernel)",
                               nr.run_adaptive_multichannel_non_parametric_filtering_using_gaussian_kernel),
    "NOISE_REMOVAL_51": _color("Adaptive_Nearest_Neighbor_Filtered_Video", nr.run_adaptive_nearest_neighbor_filtering),
    "NOISE_REMOVAL_52": _color("Adaptive_Nearest_Neighbor_Multichannel_Filtered_Video",
                               nr.run_adaptive_nearest_neighbor_multichannel_filtering),
    "NOISE_REMOVAL_53": _color("Adaptive_Sigma_Basic_Vector_Directional_Filtered_Video(Based On Mean)",
                               nr.run_adaptive_sigma_basic_vector_directional_filtering_based_on_mean),
    "NOISE_REMOVAL_54": _color("Adaptive_Sigma_Basic_Vector_Directional_Filtered_Video(Based On Rank)",
                               nr.run_adaptive_sigma_basic_vector_directional_filtering_based_on_rank),
    "NOISE_REMOVAL_55": _one("Wiener_Filtered_Video(Using 5by5 Window)", nr.run_5by5_wiener_filtering),
    "NOISE_REMOVAL_56": _one("Wiener_Filtered_Video(Using 3by3 Window)", nr.run_3by3_wiener_filtering),
}

_SUSAN = "SUSAN_Filtered_Video(Smallest Univalue Segment Assimilating Nucleus)"
CASES["NOISE_REMOVAL_23"] = _one(f"zero_heap:{_SUSAN}", nr.run_susan_filtering)
_COLOR_NOISE = "srand1:Gaussian_Noise_Added_Color_Video"
CASES["NOISE_REMOVAL_44"] = lambda i: {
    "Adaptive_Basic_Vector_Directional_Filtered_Video": nr.run_adaptive_basic_vector_directional_filtering(i.a),
    _COLOR_NOISE: nr.add_gaussian_noise_to_color_image(i.a)}
# Outputs that read outside the original's buffers (heap contents): frozen snapshots, not
# compared; "zero_heap:<window>" is compared instead.
NOT_COMPARED = {"NOISE_REMOVAL_23": {_SUSAN}}
# Width of the edge band whose pixels can depend on uninitialized malloc'ed buffers:
# adaptive smoothing 2 + 2 * (ITERATION_NUMBER - 1), MLV / MCV 2 * (window // 2),
# robust diffusion RAD_ITER_NUM. Only the interior is compared.
BORDER_EXCLUDE = {"NOISE_REMOVAL_11": 4, "NOISE_REMOVAL_17": 2, "NOISE_REMOVAL_18": 2, "NOISE_REMOVAL_22": 5}


def _crop(a, b):
    return a[b:a.shape[0] - b, b:a.shape[1] - b] if b else a


@pytest.mark.parametrize("case,in_dir,layout", golden_params("noise_removal", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    got = CASES[case](inp)
    assert set(got) == set(man["outputs"]) - NOT_COMPARED.get(case, set())
    b = BORDER_EXCLUDE.get(case, 0)
    for name, value in got.items():
        exp = load_npy(in_dir / man["outputs"][name]["file"])
        assert value.shape == exp.shape and value.dtype == exp.dtype, name
        np.testing.assert_array_equal(_crop(value, b), _crop(exp, b), err_msg=name)


# ------------------------------------------------------------------ helpers / literal references
def _img(h, w, seed=0, color=False):
    shape = (h, w, 3) if color else (h, w)
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def test_glibc_rand_known_values():
    r = nr.GlibcRand(1)
    assert [r.rand() for _ in range(5)] == [1804289383, 846930886, 1681692777, 1714636915, 1957747793]
    assert nr.GlibcRand(0).rand() == 1804289383             # srand(0) behaves as srand(1)
    assert nr.GlibcRand(2).rand() == 1505335290


def test_c_conversions():
    # Values checked against the reference compiler (GCC, x86-64, -O2).
    assert nr._d2u8(np.nan) == 0 and nr._d2u8(1e10) == 0 and nr._d2u8(300.7) == 44 and nr._d2u8(-3.5) == 253
    assert nr._d2u32(-3.5) == 4294967293 and nr._d2u32(1e20) == 0 and nr._d2u32(np.nan) == 0
    assert nr._d2i32(3e9) == -2147483648 and nr._d2i32(-0.7) == 0
    # SAT_UCHAR(v + .5) stored into char: (char)255.0 is constant-folded to 127.
    assert [int(nr._sat_half(v)) for v in (300.0, 254.7, 255.2, -3.0, 1e10)] == [127, 255, 127, 0, 127]
    # SAT_UCHAR(ROUND(x)) into unsigned char.
    assert [int(nr._sat_round(v)) for v in (np.nan, -0.3, -3.5, 255.4, 255.6, 300.0, 12.5)] == [0, 0, 0, 255, 255, 255, 13]


def _ref_replicate_median(img, r):
    h, w = img.shape
    p = np.pad(img, r, mode="edge")
    out = np.empty_like(img)
    for y in range(h):
        for x in range(w):
            out[y, x] = np.median(p[y:y + 2 * r + 1, x:x + 2 * r + 1])
    return out


@pytest.mark.parametrize("shape,r,mem", [((9, 13), 1, 512 * 1024), ((7, 40), 1, 544 * 8),
                                         ((11, 30), 2, 544 * 9), ((5, 5), 2, 512 * 1024), ((3, 3), 1, 0)])
def test_constant_time_median_is_replicated_median(shape, r, mem):
    # Small memory budgets force several vertical stripes (and a wrapped size_t divisor
    # for mem = 0, which gives a single stripe as in the original).
    img = _img(*shape, seed=r)
    cfg = nr.NoiseRemovalConfig(COSTANT_TIME_MEDIAN_RADUS=r, COSTANT_TIME_MEDIAN_MEMORY_SIZE=mem)
    np.testing.assert_array_equal(nr.run_constant_time_median_filtering(img, cfg), _ref_replicate_median(img, r))


def test_constant_time_median_invalid():
    with pytest.raises(ValueError):
        nr.run_constant_time_median_filtering(np.zeros((2, 10), np.uint8))
    with pytest.raises(ValueError):
        nr.run_constant_time_median_filtering(np.zeros((10, 10), np.uint8),
                                              nr.NoiseRemovalConfig(COSTANT_TIME_MEDIAN_MEMORY_SIZE=544 * 2))


def test_running_median_reference_and_quirk():
    img = _img(12, 15, seed=4)
    got = nr.run_running_median_filtering(img, 5)
    exp = np.zeros_like(img)
    for y in range(2, 10):
        for x in range(2, 13):
            exp[y, x] = np.sort(img[y - 2:y + 3, x - 2:x + 3].ravel())[12]
    np.testing.assert_array_equal(got, exp)
    # A zero median in the first window of a row is reported as 1 (do-while quirk).
    z = np.zeros((5, 7), np.uint8)
    z[:, 5:] = 200
    out = nr.run_running_median_filtering(z, 5)
    assert out[2, 2] == 1 and out[2, 3] == 0 and out[2, 4] == 0
    with pytest.raises(ValueError):
        nr.run_running_median_filtering(np.zeros((6, 4), np.uint8), 5)     # reads past the buffer
    assert not nr.run_running_median_filtering(np.zeros((4, 3), np.uint8), 5).any()


def test_lum_median_path():
    # k == size^2 / 2: running median first, then the LUM result over the interior.
    img = _img(10, 12, seed=8)
    cfg = nr.NoiseRemovalConfig(LUM_K_VAL=12)
    got = nr.run_lower_upper_middle_filtering(img, cfg)
    exp = nr.run_running_median_filtering(img, 5)
    for y in range(2, 8):
        for x in range(2, 10):
            win = img[y - 2:y + 3, x - 2:x + 3].ravel()
            s = np.sort(win)
            exp[y, x] = sorted([s[12], win[12], s[25 - 12 - 1]])[1]
    np.testing.assert_array_equal(got, exp)


def test_modified_peak_and_valley_does_not_modify_input():
    img = _img(9, 9, seed=1)
    keep = img.copy()
    out = nr.run_modified_peak_and_valley_filtering(img)
    np.testing.assert_array_equal(img, keep)
    np.testing.assert_array_equal(out[:2], img[:2])                  # border keeps the input


def test_amnf_gaussian_kernel_returns_center():
    # int factor = pow(9, -0.11) = 0 in the original -> every pixel keeps its value.
    img = _img(8, 9, seed=2, color=True)
    out = nr.run_adaptive_multichannel_non_parametric_filtering_using_gaussian_kernel(img)
    np.testing.assert_array_equal(out[1:-1, 1:-1], img[1:-1, 1:-1])
    assert not out[0].any() and not out[:, 0].any()


def test_adaptive_smoothing_is_iterated_mean():
    # Weights are exp(-0.0 * g) = 1: two iterations of a 3x3 mean (zero outside the interior).
    img = _img(10, 11, seed=3)
    d = img.astype(np.float64)
    for _ in range(2):
        n = np.zeros_like(d)
        for y in range(2, 8):
            for x in range(2, 9):
                s = 0.0
                for yy in range(y - 1, y + 2):
                    for xx in range(x - 1, x + 2):
                        s += d[yy, xx]
                n[y, x] = s / 9.0
        d = n
    np.testing.assert_array_equal(nr.run_adaptive_smoothing_filtering(img), d.astype(np.int64).astype(np.uint8))


def test_noise_seed():
    img = _img(16, 16, seed=5)
    for fn in (nr.add_gaussian_noise_to_image, nr.add_uniform_noise_to_image, nr.add_impulse_noise_to_image,
               nr.add_salt_and_pepper_noise_to_image, nr.add_multi_gaussian_noise_to_image,
               nr.add_laplacian_noise_to_image, nr.add_exponential_noise_to_image, nr.add_poisson_noise_to_image):
        a = fn(img)
        np.testing.assert_array_equal(a, fn(img, seed=1))
        np.testing.assert_array_equal(fn(img, seed=0), a)            # srand(0) == srand(1)
    assert not np.array_equal(nr.add_uniform_noise_to_image(img, seed=7), nr.add_uniform_noise_to_image(img))


def test_uniform_noise_literal():
    img = _img(6, 7, seed=6)
    r = nr.GlibcRand(1)
    state, ptr = r.state, r.ptr
    exp = np.empty_like(img)
    for y in range(6):
        for x in range(7):
            v = float(img[y, x]) + float(int(nr._rand_next(state, ptr)) % 34) - 17 + 0.0
            r = v - 0.5 if v < 0 else v + 0.5
            exp[y, x] = 0 if r < 0 else (255 if r >= 256 else int(r))
    np.testing.assert_array_equal(nr.add_uniform_noise_to_image(img), exp)


def test_wiener_width_limits():
    nr.run_5by5_wiener_filtering(np.zeros((2, 1444), np.uint8))
    nr.run_3by3_wiener_filtering(np.zeros((2, 1442), np.uint8))
    with pytest.raises(ValueError):
        nr.run_5by5_wiener_filtering(np.zeros((2, 1445), np.uint8))
    with pytest.raises(ValueError):
        nr.run_3by3_wiener_filtering(np.zeros((2, 1443), np.uint8))


def test_video_buffer_limit():
    nr.run_3by3_gaussian_filtering(np.zeros((480, 720), np.uint8))
    with pytest.raises(ValueError):
        nr.run_3by3_gaussian_filtering(np.zeros((481, 720), np.uint8))
    with pytest.raises(ValueError):
        nr.run_5by5_gaussian_filtering(np.zeros((480, 721), np.uint8))


def test_invalid_parameters():
    g = np.zeros((10, 10), np.uint8)
    c = np.zeros((10, 10, 3), np.uint8)
    C = nr.NoiseRemovalConfig
    bad = [
        lambda: nr.run_signal_dependent_rank_ordered_mean_filtering(g, C(SDROM_THRESHOLD_1=5)),
        lambda: nr.run_lower_upper_middle_filtering(g, C(LUM_K_VAL=13)),
        lambda: nr.run_lower_upper_middle_filtering(g, C(LUM_K_VAL=0)),
        lambda: nr.run_sigma_filtering(g, C(SIGMA_K_VALUE=25)),
        lambda: nr.run_sigma_filtering(g, C(SIGMA_WINDOW_SIZE=1, SIGMA_K_VALUE=0)),
        lambda: nr.run_mean_filtering(g, C(MEAN_WINDOW_SIZE=4)),
        lambda: nr.run_classical_median_filtering(g, C(MEDIAN_MASK_WIDTH=0)),
        lambda: nr.run_extended_hybrid_median_filtering(g, C(HMF_MASK_HEIGHT=1)),
        lambda: nr.run_basic_hybrid_median_filtering(g, 3, 1),
        lambda: nr.run_alpha_trimmed_filtering(g, 3, 3, -0.2),
        lambda: nr.run_minimum_filtering(g, 0, 3),
        lambda: nr.run_mean_filtering1(g, 4),
        lambda: nr.run_weighted_mean_filtering(g, 2),
        lambda: nr.run_robust_anisotropic_diffusion_filtering(np.zeros((2, 10), np.uint8)),
        lambda: nr.run_adaptive_smoothing_filtering(g, C(ITERATION_NUMBER=0)),
        lambda: nr.add_gaussian_noise_to_image(g, C(GAUSSIAN_NOISE_LENGTH=1)),
        lambda: nr.add_uniform_noise_to_image(g, C(UNIFORM_NOISE_DEVIATION=0.0)),
        lambda: nr.add_impulse_noise_to_image(g, C(IMPULSE_NOISE_LEVEL=0)),
        lambda: nr.run_adaptive_basic_vector_directional_filtering(c, C(ABVDF_K_VAL=10)),
        lambda: nr.run_adaptive_center_weighted_directional_distance_filtering(c, C(ACWDDF_LAMBDA=4)),
        lambda: nr.run_adaptive_center_weighted_vector_median_filtering(c, C(ACWVMF_LAMBDA=0)),
        lambda: nr.run_adaptive_nearest_neighbor_filtering(g),             # gray given to a color filter
        lambda: nr.run_mean_filtering(c),                                  # color given to a gray filter
    ]
    for fn in bad:
        with pytest.raises(ValueError):
            fn()


_GRAY_FUNCS = [nr.run_3by3_gaussian_filtering, nr.run_5by5_gaussian_filtering, nr.run_classical_median_filtering,
               nr.run_separable_gaussian_filtering, nr.run_symmetric_nearest_neighbor_filtering,
               nr.run_local_contrast_entropy_filtering, nr.run_local_statistic_filtering,
               nr.run_signal_dependent_rank_ordered_mean_filtering, nr.run_adaptive_smoothing_filtering,
               nr.run_gradient_inverse_weighted_smoothing_filtering, nr.run_separable_median_filtering,
               nr.run_lower_upper_middle_filtering, nr.run_adaptive_mad_filtering,
               nr.run_mean_least_variance_filtering, nr.run_mean_least_coefficient_variance_filtering,
               nr.run_modified_peak_and_valley_filtering, nr.run_mean_filtering, nr.run_sigma_filtering,
               nr.run_susan_filtering, nr.run_extended_hybrid_median_filtering, nr.run_basic_hybrid_median_filtering,
               nr.run_multi_stage_median_filtering, nr.run_weighted_median_filtering, nr.run_mean_filtering1,
               nr.run_weighted_mean_filtering, nr.run_alpha_trimmed_filtering, nr.run_minimum_filtering,
               nr.run_maximum_filtering, nr.run_mid_point_filtering, nr.run_l_filtering,
               nr.run_minimum_mean_square_error_filtering, nr.add_gaussian_noise_to_image,
               nr.add_exponential_noise_to_image, nr.add_poisson_noise_to_image, nr.add_uniform_noise_to_image,
               nr.add_impulse_noise_to_image, nr.add_salt_and_pepper_noise_to_image,
               nr.add_multi_gaussian_noise_to_image, nr.add_laplacian_noise_to_image,
               nr.run_5by5_wiener_filtering, nr.run_3by3_wiener_filtering]
_COLOR_FUNCS = [nr.run_adaptive_basic_vector_directional_filtering,
                nr.run_adaptive_center_weighted_directional_distance_filtering,
                nr.run_adaptive_center_weighted_vector_directional_filtering,
                nr.run_adaptive_center_weighted_vector_median_filtering, nr.run_adaptive_hybrid_directional_filtering,
                nr.run_adaptive_multichannel_non_parametric_filtering_using_exponential_kernel,
                nr.run_adaptive_multichannel_non_parametric_filtering_using_gaussian_kernel,
                nr.run_adaptive_nearest_neighbor_filtering, nr.run_adaptive_nearest_neighbor_multichannel_filtering,
                nr.run_adaptive_sigma_basic_vector_directional_filtering_based_on_mean,
                nr.run_adaptive_sigma_basic_vector_directional_filtering_based_on_rank,
                nr.add_gaussian_noise_to_color_image]


@pytest.mark.parametrize("h,w", [(0, 0), (1, 1), (2, 2), (3, 3), (4, 7), (6, 5), (13, 11)])
def test_edge_sizes(h, w):
    # Every function either returns an image of the input shape or raises ValueError where
    # the original asserts / reads outside its buffers (tiny sizes of the constant-time
    # median, robust diffusion and running median).
    g = _img(h, w, seed=h * 31 + w)
    for fn in _GRAY_FUNCS + [nr.run_constant_time_median_filtering, nr.run_robust_anisotropic_diffusion_filtering,
                             nr.run_running_median_filtering]:
        try:
            out = fn(g)
        except ValueError:
            assert fn in (nr.run_constant_time_median_filtering, nr.run_robust_anisotropic_diffusion_filtering,
                          nr.run_running_median_filtering), fn.__name__
            continue
        assert out.shape == g.shape and out.dtype == np.uint8, fn.__name__
    c = _img(h, w, seed=h * 7 + w, color=True)
    for fn in _COLOR_FUNCS:
        out = fn(c)
        assert out.shape == c.shape and out.dtype == np.uint8, fn.__name__


def test_720x480_runs():
    g = _img(480, 720, seed=9)
    for fn in _GRAY_FUNCS + [nr.run_constant_time_median_filtering, nr.run_robust_anisotropic_diffusion_filtering,
                             nr.run_running_median_filtering]:
        assert fn(g).shape == g.shape
    c = _img(480, 720, seed=10, color=True)
    for fn in _COLOR_FUNCS:
        assert fn(c).shape == c.shape


# ------------------------------------------------------------------ fast paths vs literal loops
def _ref_window(img, half, fn):
    h, w = img.shape
    out = np.zeros_like(img)
    for y in range(half, h - half):
        for x in range(half, w - half):
            out[y, x] = fn(img[y - half:y + half + 1, x - half:x + half + 1].astype(np.int64), img[y, x])
    return out


def test_box_and_weighted_means_literal():
    img = _img(15, 17, seed=12)
    for method in (0, 1, 2, 3):
        half = method + 1
        n = (2 * half + 1) ** 2
        exp = _ref_window(img, half, lambda win, c: min(int(win.sum() / float(n) + 0.5), 255))
        np.testing.assert_array_equal(nr.run_mean_filtering1(img, method), exp)
    k3 = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]])
    k5 = np.outer([1, 4, 6, 4, 1], [1, 4, 6, 4, 1])
    for method, k, div in ((0, k3, 16.0), (1, k5, 256.0)):
        exp = _ref_window(img, k.shape[0] // 2, lambda win, c: min(int(float((win * k).sum()) / div + 0.5), 255))
        np.testing.assert_array_equal(nr.run_weighted_mean_filtering(img, method), exp)
    for win in (3, 5):
        exp = _ref_window(img, win // 2, lambda w_, c: int((1.0 / (win * win)) * float(w_.sum()) + 0.5))
        np.testing.assert_array_equal(nr.run_mean_filtering(img, nr.NoiseRemovalConfig(MEAN_WINDOW_SIZE=win)), exp)


def test_fast_gaussians_literal():
    img = _img(9, 12, seed=13)
    for fn, k, div in ((nr.run_3by3_gaussian_filtering, [1, 2, 1], 16), (nr.run_5by5_gaussian_filtering,
                                                                         [1, 3, 4, 3, 1], 144)):
        half = len(k) // 2
        h, w = img.shape
        hx = np.zeros((h, w), np.int64)
        for i in range(h):
            for j in range(w):
                hx[i, j] = sum(k[half + d] * int(img[i, j + d]) for d in range(-half, half + 1) if 0 <= j + d < w)
        exp = np.zeros_like(img)
        for i in range(h):
            for j in range(w):
                exp[i, j] = sum(k[half + d] * hx[i + d, j] for d in range(-half, half + 1) if 0 <= i + d < h) // div
        np.testing.assert_array_equal(fn(img), exp)


def test_lee_window_sizes_literal():
    img = _img(13, 14, seed=14)
    for win in (3, 5):
        n = win * win

        def lee(wn, c, n=n):
            mean = wn.sum() / float(n)
            var = float((wn * wn).sum()) / float(n) - mean * mean
            if abs(var) < np.finfo(float).eps:
                return c
            if 1600.0 < var:
                return int((1.0 - 1600.0 / var) * (float(c) - mean) + mean)
            return int(mean)
        exp = _ref_window(img, win // 2, lee)
        np.testing.assert_array_equal(nr.run_local_statistic_filtering(img, nr.NoiseRemovalConfig(LS_WINDOW_SIZE=win)), exp)


def test_separable_median_literal():
    img = _img(12, 13, seed=15)
    for win in (3, 5):
        exp = _ref_window(img, win // 2, lambda wn, c: int(np.median(np.median(wn, axis=1))))
        np.testing.assert_array_equal(
            nr.run_separable_median_filtering(img, nr.NoiseRemovalConfig(SEP_MEDIAN_WIN_SIZE=win)), exp)
    # FindMedian(3) through the original selection routine equals the branch-free median of 3.
    rng = np.random.default_rng(16)
    for _ in range(2000):
        a = rng.integers(0, 256, 3).astype(np.int64)
        assert nr._find_median(3, a.copy()) == nr._med3(int(a[0]), int(a[1]), int(a[2]))


def test_color_gaussian_noise_quirk_and_seed():
    img = _img(7, 9, seed=17, color=True)
    out = nr.add_gaussian_noise_to_color_image(img)
    # Blue is computed from the green input: equal outputs wherever neither saturates.
    g = img[..., 1].astype(int)
    ok = (out[..., 1] != 127) & (out[..., 1] != 0)
    np.testing.assert_array_equal(out[..., 0][ok], out[..., 1][ok])
    # One shared draw per pixel: red - green differences survive where nothing saturates.
    noise = out[..., 1].astype(int) - g
    r_ok = ok & (out[..., 2] != 127) & (out[..., 2] != 0)
    np.testing.assert_array_equal(out[..., 2][r_ok].astype(int) - img[..., 2][r_ok], noise[r_ok])
    np.testing.assert_array_equal(nr.add_gaussian_noise_to_color_image(img, seed=0), out)
    assert not np.array_equal(nr.add_gaussian_noise_to_color_image(img, seed=5), out)
