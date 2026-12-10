# Noise removal

`dip_algo.filtering.noise_removal` · [All algorithms](../../README.en.md#algorithms)

Median, mean, Gaussian, rank-order and adaptive filters for gray images, vector filters for color images, and generators that add Gaussian, impulse, Poisson and other noise.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `run_3by3_gaussian_filtering` | 3x3 integer Gaussian filter. | NOISE_REMOVAL:1 |
| `run_5by5_gaussian_filtering` | 5x5 integer Gaussian filter. | NOISE_REMOVAL:2 |
| `run_classical_median_filtering` | Median filter with Wirth's k-th smallest selection. | NOISE_REMOVAL:3 |
| `run_constant_time_median_filtering` | Constant-time median filter. | NOISE_REMOVAL:4 |
| `run_separable_gaussian_filtering` | Gaussian filter with a normalized 1-D mask. | NOISE_REMOVAL:5 |
| `run_symmetric_nearest_neighbor_filtering` | Symmetric nearest neighbor filter. | NOISE_REMOVAL:7 |
| `run_local_contrast_entropy_filtering` | Local contrast entropy filter. | NOISE_REMOVAL:8 |
| `run_local_statistic_filtering` | Lee's local statistics filter. | NOISE_REMOVAL:9 |
| `run_signal_dependent_rank_ordered_mean_filtering` | SDROM impulse noise filter. | NOISE_REMOVAL:10 |
| `run_adaptive_smoothing_filtering` | Adaptive smoothing. | NOISE_REMOVAL:11 |
| `run_gradient_inverse_weighted_smoothing_filtering` | Gradient inverse weighted smoothing: weights `1 / \|g - center\|` (2 for equal values), truncated result. | NOISE_REMOVAL:12 |
| `run_running_median_filtering` | Running (Huang) histogram median filter. | NOISE_REMOVAL:13 |
| `run_separable_median_filtering` | Separable median: median of the row medians. | NOISE_REMOVAL:14 |
| `run_lower_upper_middle_filtering` | LUM smoother: median of the k-th smallest, the center and the k-th largest value of the window. | NOISE_REMOVAL:15 |
| `run_adaptive_mad_filtering` | Adaptive median-of-absolute-deviations impulse filter. | NOISE_REMOVAL:16 |
| `run_mean_least_variance_filtering` | Mean of least variance filter: the output is the local mean of the window position with the smallest local variance. | NOISE_REMOVAL:17 |
| `run_mean_least_coefficient_variance_filtering` | Mean of least coefficient of variation filter. | NOISE_REMOVAL:18 |
| `run_modified_peak_and_valley_filtering` | Modified peak-and-valley impulse filter. | NOISE_REMOVAL:19 |
| `run_mean_filtering` | Arithmetic mean filter with rounding. | NOISE_REMOVAL:20 |
| `run_sigma_filtering` | Lee's sigma filter. | NOISE_REMOVAL:21 |
| `run_robust_anisotropic_diffusion_filtering` | Robust anisotropic diffusion with Tukey's biweight. | NOISE_REMOVAL:22 |
| `run_susan_filtering` | SUSAN noise filter (`RunSUSANFiltering` + weight tables + `FindMedian9`, case 23). | NOISE_REMOVAL:23 |
| `run_extended_hybrid_median_filtering` | Extended hybrid median filter. | NOISE_REMOVAL:24 |
| `run_basic_hybrid_median_filtering` | Basic hybrid median filter: median of the diagonal median, anti-diagonal median and center, anchored at the mask's top-left corner. | NOISE_REMOVAL:25 |
| `run_multi_stage_median_filtering` | Multi-stage median filter. | NOISE_REMOVAL:26 |
| `run_weighted_median_filtering` | Weighted median filter. | NOISE_REMOVAL:27 |
| `run_mean_filtering1` | Box mean filter with direct indexing. | NOISE_REMOVAL:28 |
| `run_weighted_mean_filtering` | Binomial weighted mean filter. | NOISE_REMOVAL:29 |
| `run_alpha_trimmed_filtering` | Alpha-trimmed mean filter. | NOISE_REMOVAL:30 |
| `run_minimum_filtering` | Minimum filter, anchored at the mask's top-left corner (`j < H - mask_h`, `i < W - mask_w`; other pixels 0). | NOISE_REMOVAL:31 |
| `run_maximum_filtering` | Maximum filter, anchored like `run_minimum_filtering`. | NOISE_REMOVAL:32 |
| `run_mid_point_filtering` | "Mid point" filter: the original returns the sorted element `(n - 1) / 2` (the median, not the min/max midpoint), anchored like `run_minimum_filtering`. | NOISE_REMOVAL:33 |
| `run_l_filtering` | L-filter: fixed C `float` coefficients applied to the sorted 3x3 window, clamped and truncated. | NOISE_REMOVAL:34 |
| `run_minimum_mean_square_error_filtering` | MMSE filter, anchored at the mask's top-left corner. | NOISE_REMOVAL:35 |
| `add_gaussian_noise_to_image` | Add Gaussian noise drawn from a tabulated distribution. | NOISE_REMOVAL:36 |
| `add_exponential_noise_to_image` | Add exponential noise. | NOISE_REMOVAL:37 |
| `add_poisson_noise_to_image` | Add Poisson noise. | NOISE_REMOVAL:38 |
| `add_uniform_noise_to_image` | Add uniform noise `rand % range - range / 2`. | NOISE_REMOVAL:39 |
| `add_impulse_noise_to_image` | Add impulse noise: with probability `deviation / length` a pixel becomes `rand % level`. | NOISE_REMOVAL:40 |
| `add_salt_and_pepper_noise_to_image` | Add salt-and-pepper noise: with probability `deviation / length` a pixel becomes 0 or `level - 1` (saturated). | NOISE_REMOVAL:41 |
| `add_multi_gaussian_noise_to_image` | Add multiplicative Box-Muller Gaussian noise. | NOISE_REMOVAL:42 |
| `add_laplacian_noise_to_image` | Add Laplacian noise. | NOISE_REMOVAL:43 |
| `add_gaussian_noise_to_color_image` | Add Gaussian noise to a color image (`AddGaussianNoiseToColorImage`; called by the original driver before every NOISE_REMOVAL filter when `ADD_GAUSSIAN_NOISE` is 1). | NOISE_REMOVAL:44 |
| `run_adaptive_basic_vector_directional_filtering` | Adaptive basic vector directional filter, ABVDF. | NOISE_REMOVAL:44 |
| `run_adaptive_center_weighted_directional_distance_filtering` | Adaptive center-weighted directional distance filter, ACWDDF. | NOISE_REMOVAL:45 |
| `run_adaptive_center_weighted_vector_directional_filtering` | Adaptive center-weighted vector directional filter, ACWVDF. | NOISE_REMOVAL:46 |
| `run_adaptive_center_weighted_vector_median_filtering` | Adaptive center-weighted vector median filter, ACWVMF. | NOISE_REMOVAL:47 |
| `run_adaptive_hybrid_directional_filtering` | Adaptive hybrid directional filter: VMF output when VMF and BVDF agree, otherwise the BVDF direction scaled to the VMF or AMF length, whichever has the smaller distance sum. | NOISE_REMOVAL:48 |
| `run_adaptive_multichannel_non_parametric_filtering_using_exponential_kernel` | Adaptive multichannel non-parametric filter with exponential kernel. | NOISE_REMOVAL:49 |
| `run_adaptive_multichannel_non_parametric_filtering_using_gaussian_kernel` | Adaptive multichannel non-parametric filter with Gaussian kernel. | NOISE_REMOVAL:50 |
| `run_adaptive_nearest_neighbor_filtering` | Adaptive nearest neighbor filter: weights from the angle sums. | NOISE_REMOVAL:51 |
| `run_adaptive_nearest_neighbor_multichannel_filtering` | Adaptive nearest neighbor multichannel filter. | NOISE_REMOVAL:52 |
| `run_adaptive_sigma_basic_vector_directional_filtering_based_on_mean` | Adaptive sigma BVDF based on the mean. | NOISE_REMOVAL:53 |
| `run_adaptive_sigma_basic_vector_directional_filtering_based_on_rank` | Adaptive sigma BVDF based on the rank. | NOISE_REMOVAL:54 |
| `run_5by5_wiener_filtering` | Adaptive Wiener filter on 5x5 windows. | NOISE_REMOVAL:55 |
| `run_3by3_wiener_filtering` | Adaptive Wiener filter on 3x3 windows. | NOISE_REMOVAL:56 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.filtering.noise_removal.<function>)`).

### Function notes

**`run_3by3_gaussian_filtering`**: Separable `[1, 2, 1]` kernels, neighbors outside the image are skipped (not
renormalized), result `sum >> 4`.

**`run_5by5_gaussian_filtering`**: Separable `[1, 3, 4, 3, 1]` kernels, neighbors outside the image skipped, result
`sum / 144`.

**`run_classical_median_filtering`**: The mask's top-left corner runs over `j` in `[mask_h, H - mask_h)`, `i` in
`[mask_w, W - mask_w)` and the result is stored at `(j, i)`; the selection skips
the last mask element (see below). Other pixels are 0.

**`run_constant_time_median_filtering`**: Square `2r+1` kernel with replicated borders, computed with coarse/fine column
histograms in vertical stripes sized by `COSTANT_TIME_MEDIAN_MEMORY_SIZE`.

**`run_separable_gaussian_filtering`**: The 1-D mask is applied horizontally then vertically per window in C `double`;
the border of half the mask size stays 0. The result is truncated.

**`run_symmetric_nearest_neighbor_filtering`**: For each of the four symmetric neighbor pairs the value closer to the center is
taken; the integer mean of the four is stored one pixel up and to the left of the
window center (original quirk). Unwritten pixels (last two rows/columns) are 0.

**`run_local_contrast_entropy_filtering`**: The center pixel is replaced by the window median when its absolute deviation from
the window mean is at least `1 / window_count` of the sum of absolute deviations.

**`run_signal_dependent_rank_ordered_mean_filtering`**: 3x3 window (fixed in the original); the 8 neighbors are sorted and the
rank-ordered differences compared with the four thresholds.

**`run_adaptive_smoothing_filtering`**: Reproduces the original's argument mix-up: every weight is `exp(-0.0 * g) = 1`, so
each iteration is a 3x3 mean in `double` on the interior `[2, H-2) x [2, W-2)`;
the unwritten border of the double buffer is 0 (see below).

**`run_lower_upper_middle_filtering`**: With `LUM_K_VAL == size^2 / 2` the original first runs the running median and then
still overwrites the interior with the LUM result (reproduced).

**`run_modified_peak_and_valley_filtering`**: Recursive like the original (filtered pixels feed later windows); the border keeps
the input values. The input array is not modified (the original filters its input
buffer in place and copies it to the output).

**`run_susan_filtering`**: Weighted mean of the window without the center (distance x brightness weights), or
the 3x3 median when the weight sum is ~0.

**`run_extended_hybrid_median_filtering`**: Medians of the diagonal and anti-diagonal groups and the center; the output is
their median or their (float) mean, whichever has the smaller absolute deviation
sum. Results are anchored at the mask's top-left corner for `j < H - mask_h`,
`i < W - mask_w`; other pixels are 0.

**`run_multi_stage_median_filtering`**: Medians of the horizontal, vertical and two diagonal 3-pixel lines plus the center;
the original's final `BubbleSort(Y, 3)` sorts only the first three of the five
values, so the output is the largest of the horizontal, vertical and first diagonal
medians (reproduced).

**`run_weighted_median_filtering`**: The original multiplies the center value by its weight 3 instead of repeating it;
the median of the products is stored into `unsigned char` (values above 255
wrap, reproduced).

**`run_alpha_trimmed_filtering`**: `int(alpha * n)` values are dropped at both ends of the sorted mask; the result is
anchored at the mask's top-left corner (`j < H - mask_h`, `i < W - mask_w`).

**`add_multi_gaussian_noise_to_image`**: `rand() / (RAND_MAX + 1.0)` uses the redefined `RAND_MAX` = 0x7fff while glibc
`rand()` reaches 2^31 - 1, so the "uniform" value is mostly far above 1,
`sqrt(-2 log u)` is NaN and the pixel becomes 0 (reproduced; see the module
docstring).

**`add_laplacian_noise_to_image`**: With the redefined `RAND_MAX` (see `add_multi_gaussian_noise_to_image`) most
draws are above 1 and the pixel saturates to 255 (reproduced).

**`add_gaussian_noise_to_color_image`**: One tabulated Gaussian draw (`GetNoise`, as `add_gaussian_noise_to_image`) per
pixel is added to the three channels. The original computes the blue output from the
green input channel (reproduced), so blue = green + noise.

**`run_adaptive_multichannel_non_parametric_filtering_using_gaussian_kernel`**: The original stores the kernel width factor `pow(n, -k / 3)` in an `int` (0 for
the default), so every weight is NaN or 0 and the output is the center pixel
(reproduced; see the module docstring).

**`run_5by5_wiener_filtering`**: Integer statistics with replicated borders; pixels with zero local variance keep
their value. The original filters its argument in place (the driver passes a copy of
the gray plane); this function returns a new array.

**`run_3by3_wiener_filtering`**: Same structure as `run_5by5_wiener_filtering`; the original's correction term
lacks the `* vn3` factor of the 5x5 variant (reproduced).

## Example

```python
import cv2
from dip_algo.filtering.noise_removal import add_salt_and_pepper_noise_to_image, run_constant_time_median_filtering

image = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)
noisy = add_salt_and_pepper_noise_to_image(image, seed=1)
cv2.imwrite("noisy.png", noisy)
cv2.imwrite("result.png", run_constant_time_median_filtering(noisy))
```

## Parameters

### `NoiseRemovalConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `MEDIAN_MASK_WIDTH` | int | `3` | Mask width of the classical (Wirth) median filter (header comment: mask size). Must be >= 1. |
| `MEDIAN_MASK_HEIGHT` | int | `3` | Mask height of the classical median filter (header comment). Must be >= 1. |
| `COSTANT_TIME_MEDIAN_RADUS` | int | `1` | Radius `r` of the constant-time median filter (header comment: the kernel is a `2r+1` square). 0..127 (the original's 16-bit histogram counters overflow above 127). |
| `COSTANT_TIME_MEDIAN_MEMORY_SIZE` | int | `524288` | Memory budget in bytes that sets the number of vertical stripes of the constant-time median filter (header comment: set it to the L2 cache size). Does not change the result (from code). |
| `STD_DEV_VAL` | float | `1.2` | Standard deviation of the separable Gaussian mask (header comment); the mask size is `1 + 2 * ceil(3 * sigma)` (from code). |
| `LCE_WINDOW_SIZE` | int | `3` | Local window size of the local contrast entropy filter (header comment). Positive odd. |
| `LS_WINDOW_SIZE` | int | `3` | Window size of the local statistics (Lee) filter (from code). Positive odd. |
| `ESTIMATED_NOISE_STD_DEV` | float | `40.0` | Estimated noise standard deviation of the Lee filter (from code; values whose square is below 1 are scaled by 255^2). |
| `SDROM_THRESHOLD_0` | int | `12` | SDROM threshold T0 (header comment: recommended {4, 8, 12}, T0 <= 15). The four thresholds must be positive and increasing. |
| `SDROM_THRESHOLD_1` | int | `25` | SDROM threshold T1 (header comment: {15, 20, 25}). |
| `SDROM_THRESHOLD_2` | int | `40` | SDROM threshold T2 (header comment: 40). |
| `SDROM_THRESHOLD_3` | int | `50` | SDROM threshold T3 (header comment: 50). |
| `K_VALUE` | float | `6.0` | `k` of the adaptive smoothing filter (header comment: the author recommends 6~10). Has no effect: the original passes its arguments in the wrong order, so every weight is `exp(-0.0 * g) = 1` (see below). |
| `ITERATION_NUMBER` | int | `2` | Iterations of the adaptive smoothing filter (header comment). |
| `GIWS_WINDOW_SIZE` | int | `5` | Window size of the gradient inverse weighted smoothing (header comment: positive odd). |
| `SEP_MEDIAN_WIN_SIZE` | int | `3` | Window size of the separable median filter (header comment: positive odd). |
| `LUM_WINDOW_SIZE` | int | `5` | Window size of the LUM filter (header comment: positive odd). |
| `LUM_K_VAL` | int | `11` | `k` of the LUM filter (header comment: in `[1, size^2 / 2]`). |
| `MAD_WINDOW_SIZE` | int | `5` | Window size of the adaptive MAD filter (header comment: positive odd). |
| `A_VALUE` | int | `30` | `a` of the adaptive MAD threshold (header comment: positive, the author recommends [10, 30]). |
| `B_VALUE` | int | `90` | `b` of the adaptive MAD threshold (header comment: larger than `A_VALUE`, recommended [60, 90]). |
| `MLV_WINDOW_SIZE` | int | `3` | Window size of the mean of least variance filter (header comment: positive odd). |
| `MCV_WINDOWS_SIZE` | int | `3` | Window size of the mean of least coefficient of variation filter (header comment: positive odd). |
| `MPV_WINDOW_SIZE` | int | `5` | Window size of the modified peak-and-valley filter (header comment: positive odd). |
| `MEAN_WINDOW_SIZE` | int | `3` | Window size of the arithmetic mean filter (header comment: positive odd). |
| `SIGMA_WINDOW_SIZE` | int | `5` | Window size of the sigma filter (header comment: positive odd; the author recommends k >= 4 for 7 and k >= 3 for 5). Must be >= 3 (the fallback reads the 8-neighborhood). |
| `SIGMA_K_VALUE` | int | `3` | `k` of the sigma filter (header comment: if more than `k` neighbors satisfy the 2-sigma constraint their average is the output, otherwise the average of the 8 immediate neighbors; in `[0, size^2)`). |
| `RAD_ITER_NUM` | int | `5` | Iterations of the robust anisotropic diffusion (header comment). |
| `BRIGHTNESS_THRESHOLD` | int | `50` | Brightness threshold of the SUSAN filter (header comment). |
| `DISTANCE_THRESHOLD` | float | `1.5` | Spatial sigma of the SUSAN filter (header comment: sigma of the paper); the window is `2 * (1 + int(1.5 * sigma)) + 1` (from code). |
| `HMF_MASK_WIDTH` | int | `3` | Mask width of the extended hybrid median filter (header comment). |
| `HMF_MASK_HEIGHT` | int | `3` | Mask height of the extended hybrid median filter (header comment). Must be >= 2 (the anti-diagonal group is empty otherwise). |
| `GAUSSIAN_NOISE_DEVIATION` | float | `100.0` | Variance of the tabulated Gaussian noise distribution (from code: used as `2 * deviation` in the exponent). |
| `GAUSSIAN_NOISE_MEAN` | float | `0.0` | Offset added to the Gaussian noise (from code). |
| `GAUSSIAN_NOISE_LENGTH` | int | `1000` | Number of entries of the Gaussian noise table (from code). Must be >= 2. |
| `EXP_NOISE_DEVIATION` | float | `100.0` | Variance of the exponential noise distribution (from code: `std = sqrt(deviation)`). |
| `EXP_NOISE_MEAN` | float | `0.0` | Offset added to the exponential noise (from code). |
| `EXP_NOISE_LENGTH` | int | `1000` | Number of entries of the exponential noise table (from code). Must be >= 2. |
| `POISSON_NOISE_DEVIATION` | float | `100.0` | Poisson parameter lambda (from code). |
| `POISSON_NOISE_MEAN` | float | `0.0` | Offset added to the Poisson noise (from code). |
| `POISSON_NOISE_LENGTH` | int | `1000` | Number of entries of the Poisson noise table (from code). Must be >= 2. |
| `UNIFORM_NOISE_DEVIATION` | float | `100.0` | Variance of the uniform noise; the range is `2 * int(sqrt(3 * deviation))` (from code). The range must be >= 1. |
| `UNIFORM_NOISE_MEAN` | float | `0.0` | Offset added to the uniform noise (from code). |
| `IMPULSE_NOISE_DEVIATION` | float | `100.0` | Impulse probability numerator: a pixel is replaced when `rand() % length < deviation` (from code). |
| `IMPULSE_NOISE_LEVEL` | int | `256` | Impulse values are `rand() % level` (from code). >= 1. |
| `IMPULSE_NOISE_LENGTH` | int | `1000` | Impulse probability denominator (from code). >= 1. |
| `SALT_AND_PEPPER_NOISE_DEVIATION` | float | `100.0` | Salt-and-pepper probability numerator (from code). |
| `SALT_AND_PEPPER_NOISE_LEVEL` | int | `256` | The "pepper" value is `level - 1` (from code). |
| `SALT_AND_PEPPER_NOISE_LENGTH` | int | `1000` | Salt-and-pepper probability denominator (from code). >= 1. |
| `MULTI_GAUSSIAN_NOISE_RANGE` | float | `0.3` | Relative amplitude of the multiplicative Gaussian noise (from code). |
| `LAPLACIAN_NOISE_COEFFICIENT` | float | `-20.0` | Scale of the Laplacian noise (from code). |
| `ABVDF_WIN_SIZE` | int | `3` | Window size of the ABVDF (header comment: positive odd). |
| `ABVDF_K_VAL` | int | `8` | Number of pixels averaged by the ABVDF (header comment: in `[1, size^2]`). |
| `ABVDF_TOLERANCE` | float | `0.16` | Noise detection angle of the ABVDF (header comment: the author recommends 0.16). |
| `ACWDDF_WIN_SIZE` | int | `3` | Window size of the ACWDDF (header comment: positive odd). |
| `ACWDDF_LAMBDA` | int | `2` | Center weight parameter of the ACWDDF (header comment: in `[1, size^2 / 2 - 1]`). |
| `ACWDDF_TOLERANCE` | float | `10.8` | Noise detection threshold of the ACWDDF (header comment). |
| `ACWVDF_WIN_SIZE` | int | `3` | Window size of the ACWVDF (header comment: positive odd). |
| `ACWVDF_LAMBDA` | int | `2` | Center weight parameter of the ACWVDF (header comment: in `[1, size^2 / 2 - 1]`). |
| `ACWVDF_TOLERANCE` | float | `0.19` | Noise detection threshold of the ACWVDF (header comment). |
| `ACWVMF_WIN_SIZE` | int | `3` | Window size of the ACWVMF (header comment: positive odd). |
| `ACWVMF_LAMBDA` | int | `2` | Center weight parameter of the ACWVMF (header comment: in `[1, size^2 / 2 - 1]`). |
| `ACWVMF_TOLERANCE` | float | `80.0` | Noise detection threshold of the ACWVMF (header comment). |
| `AHDF_WIN_SIZE` | int | `3` | Window size of the adaptive hybrid directional filter (header comment: positive odd). |
| `AMNFEK_WIN_SIZE` | int | `3` | Window size of the AMNF with exponential kernel (header comment: positive odd). |
| `AMNFEK_K_VAL` | float | `0.33` | Kernel width parameter of the AMNF with exponential kernel (header comment: recommended by the author). |
| `AMNFGK_WIN_SIZE` | int | `3` | Window size of the AMNF with Gaussian kernel (header comment: positive odd). |
| `AMNFGK_K_VAL` | float | `0.33` | Kernel width parameter of the AMNF with Gaussian kernel (header comment). The original truncates the width factor to `int` (0 for practical values; see the module docstring). |
| `ANNF_WIN_SIZE` | int | `3` | Window size of the adaptive nearest neighbor filter (header comment: positive odd). |
| `ANNMF_WIN_SIZE` | int | `3` | Window size of the adaptive nearest neighbor multichannel filter (header comment: positive odd). |
| `ASBVDFM_WIN_SIZE` | int | `3` | Window size of the adaptive sigma BVDF based on the mean (header comment: positive odd). |
| `ASBVDFR_WIN_SIZE` | int | `3` | Window size of the adaptive sigma BVDF based on the rank (header comment: positive odd). |

### Function arguments

| Function | Argument | Type | Default | Meaning |
|---|---|---|---|---|
| `run_running_median_filtering` | `win_size` | int | `5` | Window size (from code: square window, header comment: positive odd). |
| `run_basic_hybrid_median_filtering` | `mask_width` | int | `3` | Mask width (from code), >= 1. |
| `run_basic_hybrid_median_filtering` | `mask_height` | int | `3` | Mask height (from code), >= 2. |
| `run_mean_filtering1` | `method` | one of [0, 1, 2, 3] | `0` | 0: 3x3, 1: 5x5, 2: 7x7, 3: 9x9 (header comment). |
| `run_weighted_mean_filtering` | `method` | one of [0, 1] | `1` | 0: 3x3 (/16), 1: 5x5 (/256) (header comment). |
| `run_alpha_trimmed_filtering` | `mask_width` | int | `3` | Mask width (header comment), >= 1. |
| `run_alpha_trimmed_filtering` | `mask_height` | int | `3` | Mask height (header comment), >= 1. |
| `run_alpha_trimmed_filtering` | `alpha` | float | `0.0` | Trim fraction (header comment: 0.1~0.5; 0.0 = mean, 0.5 = median). Must satisfy `int(alpha * n) >= 0` (negative indices read before the mask buffer in the original). |
| `run_minimum_filtering` | `mask_width` | int | `3` | Mask width (header comment), >= 1. |
| `run_minimum_filtering` | `mask_height` | int | `3` | Mask height (header comment), >= 1. |
| `run_maximum_filtering` | `mask_width` | int | `3` | Mask width (header comment), >= 1. |
| `run_maximum_filtering` | `mask_height` | int | `3` | Mask height (header comment), >= 1. |
| `run_mid_point_filtering` | `mask_width` | int | `3` | Mask width (header comment), >= 1. |
| `run_mid_point_filtering` | `mask_height` | int | `3` | Mask height (header comment), >= 1. |
| `run_minimum_mean_square_error_filtering` | `mask_width` | int | `3` | Mask width (header comment), >= 1. |
| `run_minimum_mean_square_error_filtering` | `mask_height` | int | `3` | Mask height (header comment), >= 1. |
| `run_minimum_mean_square_error_filtering` | `noise_var` | float | `10000.0` | Noise variance (header comment). |
| `add_gaussian_noise_to_image` | `seed` | int | `1` | glibc `srand` seed of the `rand()` sequence (from code: the original never seeds, a fresh process behaves as `srand(1)`, so the default 1 reproduces the reference; see the module docstring). |
| `add_exponential_noise_to_image` | `seed` | int | `1` | glibc `srand` seed (default 1 = the reference, see `add_gaussian_noise_to_image`). |
| `add_poisson_noise_to_image` | `seed` | int | `1` | glibc `srand` seed (default 1 = the reference). |
| `add_uniform_noise_to_image` | `seed` | int | `1` | glibc `srand` seed (default 1 = the reference). |
| `add_impulse_noise_to_image` | `seed` | int | `1` | glibc `srand` seed (default 1 = the reference). |
| `add_salt_and_pepper_noise_to_image` | `seed` | int | `1` | glibc `srand` seed (default 1 = the reference). |
| `add_multi_gaussian_noise_to_image` | `seed` | int | `1` | glibc `srand` seed (default 1 = the reference). |
| `add_laplacian_noise_to_image` | `seed` | int | `1` | glibc `srand` seed (default 1 = the reference). |
| `add_gaussian_noise_to_color_image` | `seed` | int | `1` | glibc `srand` seed (default 1 = the reference; the original never seeds and continues the process-wide sequence, see the module docstring). |

"Header comment" in a description means that the meaning comes from a comment of the original program; "from code" means that it was read from the code.

## Details

Output pixels the original never writes keep the zero-initialized destination buffer
(0 here): the border of half the window for the window filters, the last `mask`
rows/columns for the filters anchored at the mask's top-left corner (classical median
starts at `mask` instead of `mask / 2`; hybrid medians, alpha-trimmed, min / max /
mid-point and MMSE filters store the result at the top-left corner of the mask).

## Original behavior kept on purpose

The port reproduces the original program, including behavior that may look like a mistake.

* Classical median: `SortKthSmallest(mMask, cnt)` is called with `cnt` = n - 1, so the
  last mask element never takes part (for 3x3: element 4 of the first 8 values).
* SNN stores its result one pixel up and to the left of the window center.
* Adaptive smoothing: `RunFilterAdaptiveSmooth(..., term, weight, ...)` is declared
  `(..., double weight, double term, ...)`: the exponent factor is the caller's
  `weight` (0.0), so every weight is `exp(-0.0 * g) = 1` and `K_VALUE` has no
  effect; each iteration is a 3x3 mean.
* Running median: the first window of every row counts `histo[0]` before testing, so a
  median of 0 there is reported as 1.
* LUM with `LUM_K_VAL == size^2 / 2` runs the running median and then still overwrites
  the interior with the LUM result.
* MPV filters recursively (the original writes into its input buffer as it goes).
* Multi-stage median: `BubbleSort(Y, 3)` sorts only the first three of five values.
* Weighted median multiplies the center value by 3 and stores the median product into
  `unsigned char` (values above 255 wrap).
* "Mid point" filter returns the sorted element `(n - 1) / 2` (the median).
* SUSAN: `CalculateBrightnessWeights` offsets only its own copy of the pointer, so the
  filter indexes the buffer as `bright_weight[v - center]`: a difference `d >= 0` gets
  the weight of `d - 255` and a negative `d` reads one of the 255 doubles before the
  `malloc` block (heap contents; see "Differences" for the port's definition).
* RAD: a zero median absolute deviation makes `lambda` infinite and every updated value
  NaN, which converts to 0.
* AMNF (Gaussian kernel): `int factor = pow(n, -k / 3)` is 0 for the defaults, so all
  weights are NaN or 0 and the output is the center pixel.
* `AddGaussianNoiseToColorImage` computes the blue output from the GREEN input channel
  (one shared noise draw per pixel), so blue = green + noise.
* AHDF / AMNF / ANNF / ANNMF store `SAT_UCHAR(v + .5)` into `IplImage::imageData`
  (`char`): the macro's cast binds to `v` only, and for values that saturate the
  literal `255` becomes the double `255.0`, whose out-of-range conversion to `char`
  GCC constant-folds to 127 (the same holds for `SAT_UCHAR(ROUND(x))` in
  `AddGaussianNoiseToColorImage`). `L2Norm3D`/`L2Dist3D` take `int` arguments, so the double
  means and scaled vectors passed to them are truncated.
* 3x3 Wiener: the correction term lacks the `* vn3` factor of the 5x5 variant.
* Noise generators: `NoiseRemovalConfig.h` redefines `RAND_MAX` as `0x7fff` while
  glibc `rand()` returns values up to `2^31 - 1`. `rand() / (RAND_MAX + 1.0)` is
  therefore mostly far above 1: the multi-Gaussian noise takes `sqrt` of a negative
  number (NaN -> pixel 0) and the Laplacian noise saturates most pixels to 255.

## Differences and limits

* Random numbers: `rand()` is reproduced as glibc's `rand()` (TYPE_3 additive feedback
  generator), the generator of the Linux reference build the reference outputs come from. The
  original built with MSVC on Windows uses a different LCG, so the noise images match the
  Linux reference build, not a Windows build.
* Seeds: the original never calls `srand`; every call continues the process-wide
  `rand()` state, so its noise changed on every frame (a fresh process behaves as
  `srand(1)`). This port is deterministic with `seed` = 1 by default (the
  reference) and the seed can be changed with the `seed` argument.
* SUSAN's out-of-buffer weights (negative gray differences) are defined as 0 instead of
  heap contents. For the comparison, a special run executes the original with a zeroed
  block directly before the weight buffer; the port matches that output exactly.
* Uninitialized borders: the original reads `malloc`'ed work buffers where it never
  wrote them (the unwritten borders of the double buffers of the adaptive smoothing and
  the robust diffusion, which also end up in the output, and the borders of the
  mean / variance maps of MLV / MCV). The port defines those values as 0. Every reference
  run so far matched this (large images get fresh zeroed pages), but the affected edge
  bands (adaptive smoothing `2 + 2 * (ITERATION_NUMBER - 1)` pixels, MLV / MCV
  `2 * (window // 2)`, robust diffusion `RAD_ITER_NUM`) depend on heap contents in
  the original and are not compared by the tests.
* MPV does not overwrite its input: the original filters the caller's buffer in place and
  copies it to the output; this port works on a copy and returns it (outputs are
  returned, arguments are not written). The Wiener filters,
  which filter their argument in place in the original, likewise return new arrays.
* No size limit from the original's fixed buffers: the 3x3/5x5 Gaussian work buffer
  (`mHxConvolution`, 720 * 480 pixels) and the Wiener ring buffers (sized for 720 columns,
  enough for widths up to 1444 / 1442) are sized from the input here.
* Conditions under which the original asserts, exits, divides by zero or reads outside its
  buffers raise `ValueError`: images smaller than `2r + 1` for the constant-time median
  (assert), smaller than 3x3 for the robust diffusion (uninitialized gradient buffer),
  `W < win_size <= H` for the running median (reads past the image), invalid SDROM
  thresholds / LUM, sigma, ABVDF `k` / center-weight `lambda` values (the original
  prints and exits), invalid `method` values (the original silently writes nothing),
  zero noise table lengths / ranges (`rand() % 0`), and window sizes the header
  requires to be positive odd.

## Implementation

Every per-pixel loop is a Numba kernel mirroring the C loop and its
floating-point operation order (no fastmath; kernels that divide use
`error_model="numpy"`, i.e. IEEE division without Numba's zero check, as in C). Weight
and noise tables use Python `math.exp`/`math.pow` (the same libm as the original);
`pow(x, 2)` is written `x * x` (both are the correctly rounded square). The original
calls no OpenCV processing function, so no cv2 is used. Code-shape changes that keep
every value identical (marked in the code): integer window sums are accumulated
tap-major or with explicit 3x3 expressions (exact integer arithmetic); `FindMedian` of
three values (separable median with the default window) is a branch-free median of three
(the selected value is unique); the ACWVMF distance sums are accumulated while the
distance matrix is filled, in the original's addition order; a few comparisons are
written as selects; `QuickSort` uses an explicit stack in the original's call order
(Numba cannot cache recursive functions). `rand()` is reproduced by the shared glibc
generator `_glibc_rand.GlibcRand`.

Conversions of out-of-range or NaN doubles to integers follow the reference build (GCC,
x86-64): `(int)` / `(unsigned char)` use a 32-bit `cvttsd2si` (NaN and out-of-range
-> `INT_MIN`, low byte 0), `(unsigned)` a 64-bit one (low 32 bits, NaN -> 0).

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| NOISE_REMOVAL:1 | 5/5 | 1.798 | 1.046 | 0.58 | 604 |
| NOISE_REMOVAL:2 | 5/5 | 2.809 | 1.706 | 0.61 | 598 |
| NOISE_REMOVAL:3 | 5/5 | 18.750 | 23.938 | 1.28 | 588 |
| NOISE_REMOVAL:4 | 5/5 | 17.559 | 13.457 | 0.77 | 1126 |
| NOISE_REMOVAL:5 | 5/5 | 14.928 | 17.023 | 1.14 | 316 |
| NOISE_REMOVAL:7 | 5/5 | 1.597 | 0.754 | 0.47 | 252 |
| NOISE_REMOVAL:8 | 5/5 | 15.413 | 18.867 | 1.22 | 716 |
| NOISE_REMOVAL:9 | 5/5 | 3.004 | 1.513 | 0.50 | 315 |
| NOISE_REMOVAL:10 | 5/5 | 19.951 | 15.515 | 0.78 | 516 |
| NOISE_REMOVAL:11 | 5/5 | 48.019 | 25.706 | 0.54 | 725 |
| NOISE_REMOVAL:12 | 5/5 | 13.238 | 16.541 | 1.25 | 322 |
| NOISE_REMOVAL:13 | 5/5 | 4.616 | 5.053 | 1.09 | 416 |
| NOISE_REMOVAL:14 | 5/5 | 20.157 | 0.200 | 0.01 | 869 |
| NOISE_REMOVAL:15 | 5/5 | 84.707 | 81.454 | 0.96 | 575 |
| NOISE_REMOVAL:16 | 5/5 | 146.555 | 157.526 | 1.07 | 934 |
| NOISE_REMOVAL:17 | 5/5 | 11.454 | 12.563 | 1.10 | 710 |
| NOISE_REMOVAL:18 | 5/5 | 11.947 | 12.825 | 1.07 | 695 |
| NOISE_REMOVAL:19 | 5/5 | 14.717 | 12.908 | 0.88 | 545 |
| NOISE_REMOVAL:20 | 5/5 | 1.724 | 0.439 | 0.25 | 288 |
| NOISE_REMOVAL:21 | 5/5 | 32.339 | 19.779 | 0.61 | 521 |
| NOISE_REMOVAL:22 | 5/5 | 36.620 | 35.464 | 0.97 | 1201 |
| NOISE_REMOVAL:23 | 5/5 (c) | 23.453 | 17.391 | 0.74 | 586 |
| NOISE_REMOVAL:24 | 5/5 | 18.229 | 20.517 | 1.13 | 937 |
| NOISE_REMOVAL:25 | 5/5 | 16.779 | 18.030 | 1.07 | 924 |
| NOISE_REMOVAL:26 | 5/5 | 13.242 | 11.526 | 0.87 | 448 |
| NOISE_REMOVAL:27 | 5/5 | 36.365 | 18.511 | 0.51 | 447 |
| NOISE_REMOVAL:28 | 5/5 | 1.097 | 0.525 | 0.48 | 307 |
| NOISE_REMOVAL:29 | 5/5 | 2.858 | 3.118 | 1.09 | 336 |
| NOISE_REMOVAL:30 | 5/5 | 43.215 | 50.585 | 1.17 | 711 |
| NOISE_REMOVAL:31 | 5/5 | 41.553 | 47.995 | 1.16 | 602 |
| NOISE_REMOVAL:32 | 5/5 | 42.199 | 49.196 | 1.17 | 667 |
| NOISE_REMOVAL:33 | 5/5 | 42.272 | 48.180 | 1.14 | 596 |
| NOISE_REMOVAL:34 | 5/5 | 41.019 | 22.180 | 0.54 | 495 |
| NOISE_REMOVAL:35 | 5/5 | 5.803 | 6.013 | 1.04 | 479 |
| NOISE_REMOVAL:36 | 5/5 | 12.426 | 13.313 | 1.07 | 504 |
| NOISE_REMOVAL:37 | 5/5 | 11.475 | 11.782 | 1.03 | 521 |
| NOISE_REMOVAL:38 | 5/5 | 11.846 | 11.940 | 1.01 | 508 |
| NOISE_REMOVAL:39 | 5/5 | 3.988 | 2.272 | 0.57 | 399 |
| NOISE_REMOVAL:40 | 5/5 | 3.920 | 2.586 | 0.66 | 459 |
| NOISE_REMOVAL:41 | 5/5 | 3.936 | 2.764 | 0.70 | 462 |
| NOISE_REMOVAL:42 | 5/5 | 15.408 | 10.484 | 0.68 | 440 |
| NOISE_REMOVAL:43 | 5/5 | 4.178 | 1.208 | 0.29 | 446 |
| NOISE_REMOVAL:44 | 4/4 | 217.465 | 240.073 | 1.10 | 1791 |
| NOISE_REMOVAL:45 | 4/4 | 245.523 | 294.581 | 1.20 | 1539 |
| NOISE_REMOVAL:46 | 4/4 | 211.486 | 243.818 | 1.15 | 1482 |
| NOISE_REMOVAL:47 | 4/4 | 55.855 | 61.459 | 1.10 | 1001 |
| NOISE_REMOVAL:48 | 4/4 | 236.970 | 275.707 | 1.16 | 1900 |
| NOISE_REMOVAL:49 | 4/4 | 71.657 | 91.880 | 1.28 | 1369 |
| NOISE_REMOVAL:50 | 4/4 | 56.883 | 75.128 | 1.32 | 1311 |
| NOISE_REMOVAL:51 | 4/4 | 192.291 | 229.559 | 1.19 | 1607 |
| NOISE_REMOVAL:52 | 4/4 | 95.277 | 88.510 | 0.93 | 1422 |
| NOISE_REMOVAL:53 | 4/4 | 213.411 | 232.026 | 1.09 | 1706 |
| NOISE_REMOVAL:54 | 4/4 | 188.611 | 202.474 | 1.07 | 1587 |
| NOISE_REMOVAL:55 | 5/5 | 10.202 | 13.134 | 1.29 | 762 |
| NOISE_REMOVAL:56 | 5/5 | 5.167 | 6.798 | 1.32 | 765 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

(c) The original reads memory it did not set, so the port is compared with a run of the original in which that memory is 0.

## References

Cited in the comments of the original program:

* `run_symmetric_nearest_neighbor_filtering`: Harwood et al. (1987) "A New Class of Edge Preserving Smoothing Filters", Pattern Recognition Letters, 6(3):155-162
* `run_local_contrast_entropy_filtering`: Beghdadi A. and Khellaf A. (1997) "A Noise Filtering Method Using a Local Information Measure" IEEE Trans. on Image Processing, 6(6): 879-882
* `run_local_statistic_filtering`: J. S. Lee. Digital image enhancement and noise filtering by use of local statistics. IEEE Transactions on Pattern Analysis and Machine Intelligence, PAMI-2:165-168, 1980.
* `run_signal_dependent_rank_ordered_mean_filtering`: Abreu E., Lightstone M., Mitra S.K., and Arakawa K. (1996) "A New Efficient Approach for the Removal of Impulse Noise from Highly Corrupted Images" IEEE Trans. on Image Processing, 5(6): 1012-1025
* `run_adaptive_smoothing_filtering`: Saint-Marc P., Chen J.-S, Medioni G. (1991) "Adaptive Smoothing: A General Tool for Early Vision" IEEE Trans. on Pattern Analysis and Machine Intelligence, 13(6): 514-529
* `run_gradient_inverse_weighted_smoothing_filtering`: Wang et al. (1981) "Gradient Inverse Weighted Smoothing Scheme and the Evaluation  of its Performance" Computer Graphics and Image Processing, 15(2): 167-181
* `run_running_median_filtering`: Huang et al. (1979) "A Fast Two-Dimensional Median Filtering Algorithm" IEEE Trans. on Acoustics, Speech, and Signal Processing, 27(1): 13-18
* `run_separable_median_filtering`: Narendra P.M. (1981) "A Separable Median Filter for Image Noise Smoothing" IEEE Trans. on Pattern Analysis and Machine Intelligence, 3(1): 20-29
* `run_lower_upper_middle_filtering`: Hardie R.C. and Boncelet C.G. (1993) "LUM Filters: A Class of Rank-Order-Based Filters for Smoothing and Sharpening" IEEE Trans. on Signal Processing, 41(3): 1061-1076
* `run_adaptive_mad_filtering`: Crnojevic V. (2005) "Impulse Noise Filter with Adaptive Mad-Based Threshold"  Proc. of the IEEE Int. Conf. on Image Processing, 3: 337-340
* `run_mean_least_variance_filtering`: Schulze M.A. and Pearce J.A. (1994) "A Morphology-Based Filter Structure for Edge-Enhancing Smoothing" Proc. of the IEEE Int. Conf. on Image Processing, pp. 530-534
* `run_mean_least_coefficient_variance_filtering`: Schulze M.A. and Wu Q.X. (1995) "Noise Reduction in Synthetic Aperture Radar Imagery Using a Morphology-Based Nonlinear Filter" Proc. of DICTA'95, Digital Image Computing: Techniques and Applications, pp. 661-666
* `run_modified_peak_and_valley_filtering`: Alajlan N. and Jernigan E. (2004) "An Effective Detail Preserving Filter for Impulse Noise Removal" Proc. of the ICIAR'04, LNCS 3211: 139-146
* `run_modified_peak_and_valley_filtering`: Alajlan N., Kamel M., and Jernigan E. (2004) "Detail Preserving Impulsive Noise Removal" Signal Processing: Image Communication, 19(10): 993-1003
* `run_sigma_filtering`: Lee J.S. (1983) "Digital Image Smoothing and the Sigma Filter" Computer Vision, Graphics and Image Processing, 24(2): pp. 255-269
* `run_robust_anisotropic_diffusion_filtering`: Black M.J., Sapiro G., Marimont D., Heeger D. (1998) "Robust Anisotropic Diffusion" IEEE Trans. on Image Processing, 7(3): 421-432
* `run_susan_filtering`: Smith S.M. and Brady J.M. (1997 ) "SUSAN - A New Approach to Low Level Image Processing" Int. Journal of Computer Vision, 23(1): 45-78
* `run_adaptive_basic_vector_directional_filtering`: Lukac R. (2002) "Color Image Filtering by Vector Directional Order-Statistics" Pattern Recognition and Image Analysis, 12(3): 279-285
* `run_adaptive_basic_vector_directional_filtering`: Celebi M.E., Kingravi H.A., and Aslandogan Y.A. (2007) "Nonlinear Vector Filtering for Impulsive Noise Removal from Color Images" Journal of Electronic Imaging, 16(3)
* `run_adaptive_center_weighted_directional_distance_filtering`: Lukac R. (2004) "Adaptive Color Image Filtering Based on Center-Weighted Vector Directional Filters" Multidimensional Systems and Signal Processing, 15(2): 169-196
* `run_adaptive_hybrid_directional_filtering`: Gabbouj M. and Cheikh F.A. (1996) "Vector Median-Vector Directional Hybrid Filter for Color Image Restoration"
* `run_adaptive_multichannel_non_parametric_filtering_using_exponential_kernel`: Plataniotis K.N., Androutsos D., Vinayagamoorthy S., and Venetsanopoulos A.N. (1997) "Color Image Processing Using Adaptive Multichannel Filters" IEEE Trans. on Image Processing, 6(7): 933-949
* `run_adaptive_nearest_neighbor_filtering`: Plataniotis K.N., Androutsos D., Vinayagamoorthy S., and Venetsanopoulos A.N. (1995) "A Nearest Neighbor Multichannel Filter" Electronics Letters, 31(22): 1910-1911
* `run_adaptive_nearest_neighbor_multichannel_filtering`: Plataniotis K.N., Androutsos D., Vinayagamoorthy S., and Venetsanopoulos A.N. (1996) "An Adaptive Nearest Neighbor Multichannel Filter" IEEE Trans. on Circuits and Systems for Video Technology, 6(6): 699-703
* `run_adaptive_sigma_basic_vector_directional_filtering_based_on_mean`: Lukac R., Smolka B., Plataniotis K.N., and Venetsanopoulos A.N. (2006) "Vector Sigma Filters for Noise Detection and Removal in Color Images" Journal of Visual Communication and Image Representation, 17(1): 1-26

## License

This module contains code derived from other projects. See [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md).
