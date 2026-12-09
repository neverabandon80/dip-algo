# Image labeling

`dip_algo.segmentation.image_labeling` · [All algorithms](../../README.en.md#algorithms)

Labels the connected components of a binary image (contour tracing, 4-way walk or union-find) and measures them: area, bounding box, centroid, ellipse features, Hu and Flusser moments.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `blob_info_to_tables` | Split a `BLOB_INFO_DTYPE` table into (int32 (N, 12), float32 (N, 41), float64 (N, 2)). | IMAGE_LABELING:5 |
| `run_8way_labeling` | 8-connected labeling by contour tracing (`Run8WayLabeling`, cvBlob algorithm). | IMAGE_LABELING:1 |
| `run_labeling` | 8-connected contour-tracing labeling into a `BlobInfo` table. | - |
| `run_4way_labeling` | 4-connected labeling with bounding boxes. | IMAGE_LABELING:2 |
| `run_labeling_using_union_finding` | Union-find connected component labeling. | IMAGE_LABELING:3, IMAGE_LABELING:4 |
| `convert_label_image_to_binary_image` | Label map -> binary image: label > 0 -> 255. | IMAGE_LABELING:3, IMAGE_LABELING:4 |
| `count_object_pixels` | Number of pixels with value `label`. | IMAGE_LABELING:3 |
| `calculate_object_area` | Bit-quad area estimate of a label, `area / 8.0f`. | IMAGE_LABELING:3 |
| `get_bounding_box` | Inclusive bounding box of a label, None if the label is absent. | - |
| `calculate_aspect_ratio` | Bounding-box width / height of a label, float32. | IMAGE_LABELING:3 |
| `calculate_object_centroid` | Center of mass of a label. | IMAGE_LABELING:3 |
| `calculate_triangularity` | Rosin's moment-based triangularity of a label. | IMAGE_LABELING:3 |
| `calculate_ellipticity` | Rosin's moment-based ellipticity of a label. | IMAGE_LABELING:3 |
| `calculate_ellipse_feature` | Ellipse with the same second moments as a label. | IMAGE_LABELING:3 |
| `calculate_equivalent_diameter` | Diameter of the circle with the label's pixel count. | IMAGE_LABELING:3 |
| `calculate_central_moment` | Central moments up to third order of a label. | - |
| `calculate_normalized_central_moment` | Scale-normalized central moments. | - |
| `calculates_hu_rst_invariant_moment` | Hu's seven rotation/scale/translation invariant moments. | IMAGE_LABELING:4 |
| `calculates_flusser_affine_invariant_moment` | Flusser's four affine invariant moments. | IMAGE_LABELING:4 |
| `run_blob_analysis` | Shape features of blobs 1..`blob_num`, C `float` arithmetic. | - |
| `analyze_blobs` | Label, analyze and annotate blobs. | IMAGE_LABELING:5 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.segmentation.image_labeling.<function>)`).

### Function notes

**`blob_info_to_tables`**: Columns follow the C struct member order (nested moment structs flattened); the
float64 table holds `triangularity` and `ellipticity`.

**`run_8way_labeling`**: Every non-zero pixel is foreground. Labels start at 2; background pixels visited by
the contour tracer are set to `MAX_BLOB_LABEL_8WAY` in the label map. Labeling
stops when the label counter reaches `MAX_BLOB_LABEL_8WAY`.

**`run_labeling`**: Same algorithm as `run_8way_labeling` with the limit `MAX_BLOB_LABEL`.

**`run_4way_labeling`**: Components are numbered 1..N in raster order of their first pixel; component `L`
is stored at `blobs[L - 1]`. Its box is `minX`/`minY` = first coordinates and
`maxX`/`maxY` = last coordinate + 1 (single-pixel blobs keep `max = min`,
original update rule).

**`run_labeling_using_union_finding`**: Only pixels equal to 255 are objects. Labels 1..N are assigned in raster order of
each component's first pixel; background is 0.

**`calculate_triangularity`**: `I1 = (mu20 * mu02 - mu11^2) / mu00^4`; result `I1 / (1/108)` or its inverse,
whichever is <= 1.

**`calculate_ellipticity`**: Same `I1` as `calculate_triangularity`, compared with `1 / (16 pi^2)`.

**`calculate_ellipse_feature`**: Uses `mu20/mu00 + 1/12`, `mu02/mu00 + 1/12` and `-mu11/mu00`; axis lengths
`2 sqrt(2) sqrt(mu02 + mu20 +- common)`, orientation `atan(numer/denom)` (0 when
either is below `DBL_EPSILON`).

**`calculate_normalized_central_moment`**: Second order divided by `m00^2`, third order by `m00^2 * sqrt(m00)`.

**`calculates_flusser_affine_invariant_moment`**: `I1..I4` divided by `mu00^4`, `mu00^10`, `mu00^7` and `mu00^11` (`pow`).

**`run_blob_analysis`**: For each blob: width/height (`max - min`), box size, aspect ratio, compactness,
equivalent diameter, centroid and central moments up to third order of all 255-pixels
of `gray_bin_image` inside the box, triangularity/ellipticity (double), ellipse
features, normalized central moments, Hu and Flusser invariants. Blobs whose `label`
is not in 1..`blob_num` get `removeBlob = True`.

**`analyze_blobs`**: `run_labeling` + `run_blob_analysis`; blobs with `realArea` outside
[8, 1600] are marked removed, the others get their box (green) and feature texts
(Hershey duplex, red/magenta) drawn: basic and ellipse features on `color_image`,
Hu and Flusser moments on `color_copy_image`.

## Example

```python
import cv2
from dip_algo.segmentation.image_binarization import run_fixed_thresholding
from dip_algo.segmentation.image_labeling import count_object_pixels, run_labeling_using_union_finding

image = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)
binary = run_fixed_thresholding(image, 127)
labels, count = run_labeling_using_union_finding(binary, 8)
print(count, "components, pixels of label 1:", count_object_pixels(labels, 1))
```

## Parameters

### `ImageLabelingConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `MAX_BLOB_LABEL_8WAY` | int | `500` | Label limit of `Run8WayLabeling` (from code): the length of the driver's blob array, the value at which labeling stops, and the marker written into the label map for traced background pixels. Original fixed buffer size; verified against the original only at the default. |
| `MAX_BLOB_LABEL_4WAY` | int | `500` | Length of the driver's `BlobInfo4Way` array for `Run4WayLabeling` (from code); more components than this crash the original (`ValueError` here). Original fixed buffer size; verified against the original only at the default. |
| `MAX_BLOB_LABEL` | int | `500` | Label limit of `RunLabeling`/`AnalyzeBlobs` (from code); same three roles as `MAX_BLOB_LABEL_8WAY`. Original fixed buffer size; verified against the original only at the default. |

### Function arguments

| Function | Argument | Type | Default | Meaning |
|---|---|---|---|---|
| `run_labeling_using_union_finding` | `connectivity` | one of [4, 8] | `8` | 4 or 8 (the driver uses 8). |
| `count_object_pixels` | `label` | int | required | Label (> 0). |
| `calculate_object_area` | `label` | int | required | Label (> 0). |
| `get_bounding_box` | `label` | int | required | Label (> 0). |
| `calculate_aspect_ratio` | `label` | int | required | Label (> 0). |
| `calculate_object_centroid` | `label` | int | required | Label (> 0). |
| `calculate_triangularity` | `label` | int | required | Label (> 0). |
| `calculate_ellipticity` | `label` | int | required | Label (> 0). |
| `calculate_ellipse_feature` | `label` | int | required | Label (> 0). |
| `calculate_equivalent_diameter` | `label` | int | required | Label (> 0). |
| `calculate_central_moment` | `label` | int | required | Label (> 0). |
| `calculate_normalized_central_moment` | `label` | int | required | Label (> 0). |
| `calculates_hu_rst_invariant_moment` | `label` | int | required | Label (> 0). |
| `calculates_flusser_affine_invariant_moment` | `label` | int | required | Label (> 0). |
| `run_blob_analysis` | `blob_num` | int | required | Number of blobs (C return value of `RunLabeling` minus 1). |

"Header comment" in a description means that the meaning comes from a comment of the original program; "from code" means that it was read from the code.

## Details

Blob tables are returned as NumPy structured arrays with the field names of the C
structs (`BLOB_INFO_8WAY_DTYPE`, `BLOB_INFO_4WAY_DTYPE`, `BLOB_INFO_DTYPE`) and the
length of the driver's stack arrays (`MAX_BLOB_LABEL*`), zero-initialized like the
driver's `= {0, }`.

## Original behavior kept on purpose

The port reproduces the original program, including behavior that may look like a mistake.

* Contour labeling: labels start at 2 (`label++` before the first use); blob `k` is
  stored at `blobs[k]` for label `k + 1`; traced background pixels are overwritten
  with `MAX_BLOB_LABEL*` in the label map; the function returns `number of blobs + 1`
  and stops (returns `MAX`) when the label counter reaches the limit, leaving the
  rest of the image unlabeled. `maxX`/`maxY` are one past the blob.
* The inner-contour tracer reads `imageIn`/`imageOut` without bounds checks and the
  raster fill reads `imageOut(x - 1, y)`; both are reproduced with flat (row-wrapping)
  indexing. If a flat index leaves the buffer or a blob index is invalid (`l == 0`) the
  original has undefined behavior; this port raises `ValueError` (never seen on the
  test inputs).
* 4-way labeling stores label `L` at `blobs[L - 1]` (the driver then draws
  `blobs[1..N]`). More than `MAX_BLOB_LABEL_4WAY` components write past the driver's
  stack array (the original crashes); this port raises `ValueError`. Difference from the
  original: with exactly `MAX_BLOB_LABEL_4WAY` (500) components the labeling itself is
  valid, but the original's driver then writes `blobs[500]`, past its array, and crashes;
  this port returns the result.
* Union-find descriptors scan the whole image per label; `CalculateAspectRatio` and
  `CalculateObjectCentroid` assert (abort) for a label without pixels -> `ValueError`.
* `RunBlobAnalysis` computes centroid and moments from ALL object pixels of the binary
  image inside the blob's bounding box (pixels of other blobs included).
* `sprintf("%.2f")` of a NaN prints `-nan` when the sign bit is set (glibc); the drawn
  texts reproduce that.

## Differences and limits

* `run_4way_labeling` with exactly 500 labels: the original program writes past its blob array and crashes; the port returns the result. From 501 labels on, the original crashes and the port raises `ValueError`.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| IMAGE_LABELING:1 | 4/4 | 1.466 | 1.305 | 0.89 | 964 |
| IMAGE_LABELING:2 | 4/4 | 1.53 | 1.84 | 1.20 (b) | 760 |
| IMAGE_LABELING:3 | 5/5 | 1926.965 | 1881.248 | 0.98 | 3272 |
| IMAGE_LABELING:4 | 5/5 | 491.472 | 530.088 | 1.08 | 1520 |
| IMAGE_LABELING:5 | 4/4 | 3.977 | 4.210 | 1.06 | 1885 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

(b) Measured on a separate input, because the original program fails on the common benchmark input.

## References

Cited in the comments of the original program:

* `calculate_object_area`: Gray S.B. (1971) "Local Properties of Binary Images in Two Dimensions" IEEE Trans. on Computers, C-20(5): 551-561.
* `calculate_object_area`: Pratt W.K. (2007) "Digital Image Processing: PIKS Scientific Inside" (4th Ed.), pp. 628-630, John Wiley & Sons
* `calculate_object_area`: Yang L., Albregtsen F., Lonnestad T., and Grottum P. (1994) "Methods to Estimate Areas and Perimeters of Blob-Like Objects: A Comparison" Proc. of the IAPR Workshop on Machine Vision Applications, pp. 272-276.
* `calculate_triangularity`: Rosin P.L. (2003) "Measuring Shape: Ellipticity, Rectangularity, and Triangularity" Machine Vision and Applications, 14: 172-184.
* `calculate_ellipse_feature`: Haralick R.M. and Shapiro L. (1992) "Computer and Robot Vision" Volume 1
* `calculate_ellipse_feature`: Shapiro L. and Stockman G. (2001) "Computer Vision" Prentice-Hall
* `calculate_ellipse_feature`: Jahne B. (2001) "Digital Image Processing (5th Ed.)" Springer
* `calculate_equivalent_diameter`: Russ J.C. (2007) "The Image Processing Handbook (5th Ed.)" CRC Press
* `calculates_hu_rst_invariant_moment`: Hu M.-K. (1962) "Visual Pattern Recognition by Moment Invariants" IRE Trans. on Information Theory, IT-8: 179-187.
* `calculates_flusser_affine_invariant_moment`: Flusser J. and Suk T. (1993) "Pattern Recognition by Affine Moment Invariants" Pattern Recognition, 26(1): 167-174.

## License

This module contains code derived from other projects. See [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md).
