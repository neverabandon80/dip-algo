# Digital Image Processing algorithm collection

[한국어](README.md)

dip-algo is a Python (NumPy and Numba) port of a C++ collection of image processing and computer vision algorithms. The original collection combines my own implementations with implementations adapted from paper authors and public projects. The origins and licenses of third-party code are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). It contains 41 modules: binarization, edge detection, noise removal, morphology, color conversion, image enhancement, labeling, optical flow, stereo matching and others.

## Motivation

Since graduate school, I have been collecting image processing and computer vision algorithms into a single library as a personal side project. The algorithm code was written in C/C++ without depending on OpenCV.

Between 2012 and 2015 I shared the algorithm list several times in an OpenCV user community and said I would release the code someday, but my day job kept me from doing so for a long time. This repository ports that C++ collection to Python to keep that promise. The ported code was verified against the outputs of the original C++ implementation, and code whose license could not be confirmed is not included.

By default, the port gives the same results as the original C++ program, pixel by pixel. This includes behavior of the original that may look like a mistake; the page of each algorithm lists it. For a few of these, the corrected behavior can be selected with an option (see [Original and fixed behavior](#original-and-fixed-behavior)). If you need a textbook implementation, read that page first. It is meant for reading and studying the algorithms; for production use, prefer established libraries such as OpenCV or scikit-image.

## Requirements and installation

* Python 3.13
* NumPy 2.5.5, opencv-python 5.1.0.95 and Numba 0.68.1 (installed automatically)

The package was tested on Linux x86-64 only.

```bash
git clone https://github.com/neverabandon80/dip-algo
cd dip-algo
pip install .
```

## Quick example

```python
import cv2
from dip_algo.segmentation.image_binarization import ImageBinarizationConfig, run_integral_sauvola

image = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)
config = ImageBinarizationConfig(SAUVOLA_WINDOW_SIZE=15, SAUVOLA_K_VAL=0.3)
cv2.imwrite("result.png", run_integral_sauvola(image, config))
```

Images are NumPy `uint8` arrays: `(H, W)` for gray, `(H, W, 3)` in BGR order for color. Functions return new arrays and do not change their inputs. Parameters are fields of a Config dataclass, one per module. Their default values are those of the original program.

## Command line

Most functions can also be called from the command line. Every parameter is an option.

```bash
dip-algo list
dip-algo image_binarization.run_integral_sauvola --help
dip-algo image_binarization.run_integral_sauvola input.png -o result.png --sauvola-window-size 15
dip-algo variational_of.run_variational_optical_flow frame1.png frame2.png -o flow.png
```

Results that are images are written as image files. Numbers and coordinates are written as JSON, and arrays such as label maps or flow fields as `.npy`.

## Original and fixed behavior

Every function reproduces the original program by default (`compat="original"`). Where the original has a clear mistake, some functions also take the keyword argument `compat="fixed"` (`--compat fixed` on the command line) and return the corrected result. The "Original vs fixed" section of each algorithm page lists the differences and how the fixed results were checked.

| Module | Functions |
|---|---|
| [`basic.image_processing`](docs/algorithms/image_processing.md#original-vs-fixed) | `resize_image_using_bilinear_cv` |
| [`filtering.image_blurring`](docs/algorithms/image_blurring.md#original-vs-fixed) | `run_convolution_for_blur`, `make_blurring_image`, `run_uniform_filtering`, `run_bartlett_filtering` |
| [`filtering.image_sharpening`](docs/algorithms/image_sharpening.md#original-vs-fixed) | `make_sharpening_image`, `run_high_boost_filtering`, `run_unsharpening_filtering` |
| [`morphology.distance_transform`](docs/algorithms/distance_transform.md#original-vs-fixed) | `run_distance_transform_using_sampled_function` |

```python
import cv2
from dip_algo.filtering.image_blurring import run_uniform_filtering

image = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)
blurred = run_uniform_filtering(image, compat="fixed")
```

## Gallery

Results made with the command line by `examples/make_gallery.py`. More in [docs/gallery.md](docs/gallery.md); photo credits in [docs/images/ATTRIBUTION.md](docs/images/ATTRIBUTION.md).

| Input (synthetic document) | Otsu (global threshold) | Sauvola (local threshold) |
|---|---|---|
| ![synthetic document](docs/images/inputs/document.png) | ![Otsu](docs/images/gallery/otsu.png) | ![Sauvola](docs/images/gallery/sauvola.png) |

| Hazy photo | Dehazing (dark channel prior) | Color cast (synthetic) | Gray World |
|---|---|---|---|
| ![hazy photo](docs/images/photos/haze.jpg) | ![dehazing](docs/images/gallery/dehazing.jpg) | ![color cast](docs/images/inputs/color_cast.jpg) | ![Gray World](docs/images/gallery/gray_world.jpg) |

## Algorithms

### Basic image operations (`dip_algo.basic`)

| Algorithm | Description | Source | Implementation | Equal cases | Speed ratio |
|---|---|---|---|---|---|
| [Image effects](docs/algorithms/image_effect.md) | Emboss, dithering, mosaic, mirror, jitter and other effects | [partly third-party](THIRD_PARTY_NOTICES.md) | Numba | 10/10 (b) | 0.39 (0.20-1.05) |
| [Basic image processing](docs/algorithms/image_processing.md) | ROI extraction, half-size reduction and two resize methods | own | NumPy, Numba | 4/4 | 0.35 (0.11-1.28) |
| [Image pyramid](docs/algorithms/image_pyramid_generation.md) | 4-level pyramid by 2x2 averaging | own | Numba | 1/1 | 0.23 |

### Color conversion and color constancy (`dip_algo.color`)

| Algorithm | Description | Source | Implementation | Equal cases | Speed ratio |
|---|---|---|---|---|---|
| [Color constancy](docs/algorithms/color_constancy.md) | Gray World, Shades of Gray and Max RGB white balance | [third-party](THIRD_PARTY_NOTICES.md) | Numba | 3/3 | 0.88 (0.48-0.89) |
| [Color conversion](docs/algorithms/color_conversion.md) | Gray, YUV, HSL, HSP, normalized RGB and color-channel extraction | [partly third-party](THIRD_PARTY_NOTICES.md) | NumPy, Numba | 13/13 | 0.86 (0.54-1.44) |
| [Color space planes](docs/algorithms/color_split_and_merge.md) | 20 color space conversions into 8-bit planes (HSI, CMYK, YIQ, Lab, ...) | [partly third-party](THIRD_PARTY_NOTICES.md) | NumPy, Numba | 20/20 | 0.72 (0.41-1.02) |

### Edges, corners, features and template matching (`dip_algo.edges_features`)

| Algorithm | Description | Source | Implementation | Equal cases | Speed ratio |
|---|---|---|---|---|---|
| [Corner detection](docs/algorithms/corner_detection.md) | FAST-9 and OAST 9-16 corners with non-maximum suppression | [third-party](THIRD_PARTY_NOTICES.md) | Numba | 2/2 | 1.39 (1.22-1.55) |
| [Edge detection](docs/algorithms/edge_detection.md) | 31 edge detectors (Sobel family, Nevatia-Babu, Frei-Chen, DoG, ...) | [partly third-party](THIRD_PARTY_NOTICES.md) | Numba | 30/31 (b, c, d) | 0.41 (0.06-1.31) |
| [HOG feature](docs/algorithms/hog_feature.md) | Histogram of oriented gradients descriptor of a 64x128 image | own | NumPy | 1/1 | 0.06 |
| [Local binary pattern](docs/algorithms/local_binary_pattern.md) | Four local binary pattern images | [third-party](THIRD_PARTY_NOTICES.md) | Numba | 1/1 | 0.19 |
| [MSER](docs/algorithms/maximally_stable_extremal_regions.md) | Maximally stable extremal regions drawn as ellipses | [third-party](THIRD_PARTY_NOTICES.md) | Numba | 1/1 | 0.60 |
| [Saliency detection](docs/algorithms/saliency_detection.md) | Three salient region detectors | [partly third-party](THIRD_PARTY_NOTICES.md) | Numba, cv2 | 3/3 | 0.44 (0.42-0.55) |
| [Template matching](docs/algorithms/template_matching.md) | Exhaustive template search with NCC or NGC | own | Numba, cv2 | 2/2 | 0.94-0.95 (a) |

### Contrast and lighting enhancement (`dip_algo.enhancement`)

| Algorithm | Description | Source | Implementation | Equal cases | Speed ratio |
|---|---|---|---|---|---|
| [CLAHE](docs/algorithms/clahe.md) | Contrast limited adaptive histogram equalization | [third-party](THIRD_PARTY_NOTICES.md) | Numba | 1/1 | 1.31 |
| [Dehazing](docs/algorithms/dehazing.md) | Single-image haze removal with the dark channel prior | [partly third-party](THIRD_PARTY_NOTICES.md) | Numba | 1/1 | 0.02 |
| [Image enhancement](docs/algorithms/image_enhancement.md) | Histogram methods, gamma, log, sharpening and lighting compensation (18 methods) | [partly third-party](THIRD_PARTY_NOTICES.md) | Numba | 18/18 | 0.57 (0.03-1.48) |
| [Image enhancement (IPOL)](docs/algorithms/image_enhancement_ipol.md) | Color balance, retinex, Poisson and curvature-motion enhancement (11 methods) | [third-party](THIRD_PARTY_NOTICES.md) | Numba, numpy.fft | 10/11 (d) | 0.39 (0.00-1.41) |
| [Localized contrast enhancement](docs/algorithms/localized_contrast.md) | Contrast enhancement from local minimum and maximum maps | own | Numba | 1/1 | 0.62 |
| [Multi-scale retinex](docs/algorithms/multi_scale_retinex.md) | Multi-scale retinex with color restoration | [third-party](THIRD_PARTY_NOTICES.md) | Numba | 1/1 | 0.57 |

### Smoothing, sharpening and noise filters (`dip_algo.filtering`)

| Algorithm | Description | Source | Implementation | Equal cases | Speed ratio |
|---|---|---|---|---|---|
| [DCT denoising](docs/algorithms/de_noising.md) | Denoising by thresholding the DCT of sliding patches | [third-party](THIRD_PARTY_NOTICES.md) | Numba | 1/1 | 0.20 |
| [Edge-preserving smoothing](docs/algorithms/edge_preserving_smoothing.md) | Kuwahara, Nagao-Matsuyama and bilateral filters | [partly third-party](THIRD_PARTY_NOTICES.md) | Numba | 4/4 | 0.82 (0.24-1.42) |
| [Exact Gaussian scale space](docs/algorithms/exact_gaussian.md) | Four Gaussian convolutions (sampled kernel, Lindeberg, DFT, DCT) | [third-party](THIRD_PARTY_NOTICES.md) | Numba, numpy.fft | 1/1 (c) | 0.22 |
| [Gaussian convolution survey](docs/algorithms/gaussian_convolution.md) | Eight Gaussian convolution algorithms (FIR, box, recursive, DCT) | [third-party](THIRD_PARTY_NOTICES.md) | Numba, numpy.fft | 1/1 | 0.84 |
| [Image blurring](docs/algorithms/image_blurring.md) | Box, uniform and Bartlett blurs | own | Numba | 4/4 | 0.78 (0.16-0.89) |
| [Image sharpening](docs/algorithms/image_sharpening.md) | Sharpening masks, high-boost and unsharp filtering | own | NumPy, Numba | 3/3 | 0.70 (0.61-0.76) |
| [Noise removal](docs/algorithms/noise_removal.md) | Smoothing and impulse filters for gray and color images, and noise generators (55 cases) | [partly third-party](THIRD_PARTY_NOTICES.md) | Numba | 55/55 (b) | 1.07 (0.01-1.32) |

### Image quality, similarity and statistics (`dip_algo.metrics`)

| Algorithm | Description | Source | Implementation | Equal cases | Speed ratio |
|---|---|---|---|---|---|
| [Histogram distance](docs/algorithms/histogram_distance.md) | Seven distances between the gray histograms of two images | [third-party](THIRD_PARTY_NOTICES.md) | Numba | 1/1 | 0.82 |
| [Image quality assessment](docs/algorithms/image_quality_assessment.md) | PSNR, MSE, RMSE, NCC, ZNCC, MAD, SAD and SSD of two images | own | Numba | 7/7 (b) | 0.65 (0.56-0.76) |
| [Global gray statistics](docs/algorithms/image_representation.md) | Mean, standard deviation, minimum, maximum and pixel ratios of an image | own | NumPy, Numba | 4/4 | 0.18 (0.11-0.78) |
| [SSIM](docs/algorithms/ssim.md) | SSIM and multi-scale SSIM of two images | [third-party](THIRD_PARTY_NOTICES.md) | Numba | 2/2 | 0.31 (0.30-0.32) |

### Morphology and distance transform (`dip_algo.morphology`)

| Algorithm | Description | Source | Implementation | Equal cases | Speed ratio |
|---|---|---|---|---|---|
| [Distance transform](docs/algorithms/distance_transform.md) | Distance transform of sampled functions | [third-party](THIRD_PARTY_NOTICES.md) | Numba | 1/1 | 0.87 |
| [Morphology](docs/algorithms/morphology_processing.md) | Gray and binary dilation, erosion, opening, closing and top-hat (58 functions) | own | NumPy, Numba | 58/58 | 0.65 (0.03-0.98) |

### Optical flow, tracking and stereo matching (`dip_algo.motion_stereo`)

| Algorithm | Description | Source | Implementation | Equal cases | Speed ratio |
|---|---|---|---|---|---|
| [Blob center prediction (Kalman filter)](docs/algorithms/blob_center_prediction.md) | Detects bright blobs in a frame and predicts their centers with Kalman filters | [partly third-party](THIRD_PARTY_NOTICES.md) | Numba, cv2 | 1/1 | 0.31 (a) |
| [Combined local-global optical flow](docs/algorithms/combined_local_global_of.md) | Dense optical flow between two frames (CLG) | [third-party](THIRD_PARTY_NOTICES.md) | Numba | 1/1 | 0.76 |
| [KLT feature tracker](docs/algorithms/kanade_lucas_tomasi_tracker.md) | Selects good features in one frame and tracks them to the next | [third-party](THIRD_PARTY_NOTICES.md) | Numba, cv2 | 1/1 | 0.33 |
| [Stereo matching (adaptive weights)](docs/algorithms/stereo_adaptive_weight.md) | Disparity map with bilaterally weighted patches | [third-party](THIRD_PARTY_NOTICES.md) | Numba | 1/1 | 0.13 |
| [Stereo matching (window based)](docs/algorithms/stereo_matching.md) | Disparity maps by local search, NCC, MAD, SAD, SSD and NSSD | own | Numba | 6/6 (b) | 0.13 (0.10-0.24) |
| [Variational optical flow](docs/algorithms/variational_of.md) | Dense optical flow with a multigrid solver | [third-party](THIRD_PARTY_NOTICES.md) | Numba, cv2 | 1/1 | 0.77 |

### Thresholding, segmentation and connected components (`dip_algo.segmentation`)

| Algorithm | Description | Source | Implementation | Equal cases | Speed ratio |
|---|---|---|---|---|---|
| [Image binarization](docs/algorithms/image_binarization.md) | 24 thresholding methods (Otsu, Sauvola, Niblack, Kapur, ...) | [partly third-party](THIRD_PARTY_NOTICES.md) | Numba | 22/24 (d) | 0.70 (0.19-1.28) |
| [Image labeling](docs/algorithms/image_labeling.md) | Connected component labeling, shape descriptors and moments | [partly third-party](THIRD_PARTY_NOTICES.md) | Numba, cv2 | 5/5 | 1.02 (0.90-1.13) (a) |
| [Color segmentation](docs/algorithms/image_segmentation.md) | K-means segmentation of RGB values | own | Numba | 1/1 | 0.73 |

* **Source**: own means no third-party code was identified in the module, third-party that the whole module is derived from third-party code, and partly third-party that only some functions are. The classification follows the Part column of [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
* **Implementation**: what the port uses besides Python. cv2 is used only where the original calls OpenCV.
* **Equal cases**: a case is one menu entry of the original program. The number counts the cases in which every compared output equals the C++ output.
* **Speed ratio**: Python time / C++ time, median over the cases of the module (minimum-maximum). Below 1, the port is faster than the C++ program.
* (a) Some or all cases were measured on a separate input (measured for 0.1). (b) Compared with a modified run of the original, because the original reads memory it did not set. (c) Part of an output is not compared, for the same reason. (d) One small input differs.

[docs/verification.md](docs/verification.md) has the details and the numbers of every case.

## Verification

The original C++ program was built with the same OpenCV version (5.1.0), and its outputs were stored as reference data in `tests/golden`. The tests run the port on the same inputs and compare the results. Values must be exactly equal, for integers and for floating-point numbers; no tolerance is used.

| | Total | Equal |
|---|---:|---:|
| Cases | 308 | 304 |
| Input sets | 1432 | 1428 |
| Compared outputs | 2246 | 2243 |

In the four remaining cases, three outputs differ (by 1, 1 and 6 pixels) and one 8x6 input is rejected with `ValueError`. In three of these cases, the original reads outside the image on an 8x6 input. Most settings other than the defaults were not compared with the original program, but with direct transcriptions of its loops in the tests.

## Benchmark

Of the 306 cases measured on the common input, 248 have a ratio (Python time / C++ time) of 1 or less, and 305 have 1.5 or less. The median ratio is 0.66 and the largest 1.55. The Python times were measured again for 0.2 under the same conditions as for 0.1; the C++ times are those measured for 0.1.

| | |
|---|---|
| CPU | AMD Ryzen 9 3900X |
| OS | Ubuntu 22.04.5, Linux 6.8 |
| Python | 3.13.5, NumPy 2.5.5, opencv-python 5.1.0.95, Numba 0.68.1 |
| Original C++ algorithm code | GCC 11.4, `-O2 -ffp-contract=off`, assertions enabled, 64-bit |
| OpenCV 5.1.0 | built with GCC 14.2, default settings |
| Method | 720x480 synthetic image (64x128 for HOG), one thread, median of 40 runs after 2 warm-up runs |

A C++ build with other compiler options would give other ratios.

## Limitations

* **First call**: Numba compiles a function when it is called for the first time. In the benchmark this took up to about 5 seconds. The compiled code is cached for later runs.
* **Not included**: some algorithms of the original collection are not included for licensing reasons. The interactive selection of a region with the mouse is not included either.
* **Image size**: because of fixed 720x480 work buffers, some algorithms of the original (`dehazing`, `image_pyramid_generation` and others) work only with 720x480 images or with at most 720x480 pixels. The port has no such limit. Results at sizes the original does not support are not compared with it.
* **Reduced input**: the original program halves the image before some algorithms. The port does not; pass an image that is already reduced to get the same result. This applies to `de_noising`, `gaussian_convolution`, `exact_gaussian`, `image_quality_assessment`, `ssim`, `histogram_distance` and the midway equalization of `image_enhancement_ipol`.
* **Errors**: where a debug build of the original stops at an assertion, the port raises `ValueError`.
* **Random numbers**: functions that add noise or jitter reproduce `rand()` of Linux (glibc) with seed 1 by default. A Windows build of the original gives other values.
* **HOG**: `extract_hog_feature` returns only the feature vector; the original also draws an image of it.

## Tests

```bash
pip install -e ".[test]"
pytest
```

The expected result is 4116 passed and 8 xfailed. The 8 expected failures are the four cases mentioned above, each with two memory layouts.

## License

Copyright (C) 2026 neverabandon80

GPL-3.0-only, see [LICENSE](LICENSE). Some modules contain code derived from other projects; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
