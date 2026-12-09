# HOG feature

`dip_algo.edges_features.hog_feature` · [All algorithms](../../README.en.md#algorithms)

Computes the gradient orientation histogram of every cell through integral images, normalizes blocks of cells, and returns the concatenated descriptor.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `create_gradient_lut` | `CreateGradientLUT`: magnitude and orientation-bin tables for every gradient. | - |
| `create_integral_hog` | `CreateIntegralHOG` + `ComputeIntegralImage`: per-orientation integral images. | - |
| `get_integral_hog_feature` | `GetIntegralHOGFeature`: cell histograms from the integral images, then block-normalized descriptor. | - |
| `normalize` | `Normalize`: L2-normalize each overlapping block of cells. | - |
| `extract_hog_feature` | `ExtractHOGFeature`: HOG descriptor of one training sample. | HOG_EXTRACTION:1 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.edges_features.hog_feature.<function>)`).

### Function notes

**`create_gradient_lut`**: Index `[dy + 255, dx + 255]` for pixel differences `dx, dy` in [-255, 255].

**`create_integral_hog`**: Gradients are `left - right` and `up - down` (one-sided differences at the
border, as in the original). Each pixel's magnitude goes into the plane of its
orientation bin; each plane is then summed down the columns and afterwards along
the rows with sequential float32 additions.

**`extract_hog_feature`**: API difference from the original: the original also draws and shows a descriptor
visualization (`HOG_Descriptor_Image`); this function returns only the descriptor.

## Example

```python
import cv2
from dip_algo.edges_features.hog_feature import extract_hog_feature

image = cv2.resize(cv2.imread("input.png", cv2.IMREAD_GRAYSCALE), (64, 128))
feature = extract_hog_feature(image, image)
print(feature.shape)
```

## Parameters

### `HOGFeatureConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `RESIZED_SAMPLE_X_SIZE` | int | `64` | Required input width = training sample width (header comment). |
| `RESIZED_SAMPLE_Y_SIZE` | int | `128` | Required input height = training sample height (header comment). |
| `CELL_SIZE` | int | `8` | Cell edge length in pixels (from code). |
| `BLOCK_SIZE` | int | `2` | Block edge length in cells; blocks overlap with a stride of 1 cell (from code). |
| `ORIENTATION_NUM` | int | `9` | Number of orientation bins (from code). The original hard-codes a bin width of 20 degrees (`180/9`), so values below 9 would index outside the histogram and are rejected. |
| `LN_E` | float | `1.0` | Regularization term added to the squared block norm (from code). |
| `PI` | float | `3.14` | The original's (inexact) value of pi, used for degree conversion (from code). Not a CLI option. |

### Function arguments

| Function | Argument | Type | Default | Meaning |
|---|---|---|---|---|
| `get_integral_hog_feature` | `x` | int | `0` | Top-left corner of the window. |
| `get_integral_hog_feature` | `y` | int | `0` | Top-left corner of the window. |
| `get_integral_hog_feature` | `size_w` | int \| None | `None` | Window size (default: the whole integral image). |
| `get_integral_hog_feature` | `size_h` | int \| None | `None` | Window size (default: the whole integral image). |

"Header comment" in a description means that the meaning comes from a comment of the original program; "from code" means that it was read from the code.

## Details

Only the compiled configuration of the original is ported: `USE_INTEGRAL_HOG = 1`
(per-orientation integral images; the non-integral `ComputeCellHistogram`/`GetFeature`
path is disabled by the preprocessor). The original also writes `hog_feature.txt`; this
port returns the descriptor instead of writing a file.

The image is tiny (one 64x128 training sample), so everything is plain NumPy and no OpenCV
call is involved. All arithmetic is float32 like the original's `float`,
with the original operation order (sequential float32 cumulative sums for the integral
images, sequential float32 accumulation of the block norms).

## Differences and limits

`ExtractHOGFeature` also draws a descriptor
visualization (`SAVE_DESCRIPTOR_IMAGE`); `extract_hog_feature` returns only the
descriptor.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| HOG_EXTRACTION:1 | 2/2 | 13.010 | 0.702 | 0.05 | 14 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.
