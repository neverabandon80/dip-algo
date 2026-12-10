# Changelog

## Unreleased (0.2.0)

### Added

- `basic.image_processing.resize_image_using_bilinear_cv(..., compat="fixed")`: reloads the whole
  source row when two output rows share a source row (the original reloads only `width` samples,
  so shrinking used a stale row for the right part of the image), and clamps sample positions left
  of column 0 to column 0 when enlarging (the original reads outside its row buffer). The default,
  `compat="original"`, keeps the original's results.
- `filtering.image_blurring` (`run_convolution_for_blur`, `make_blurring_image`,
  `run_uniform_filtering`, `run_bartlett_filtering`) and `filtering.image_sharpening`
  (`make_sharpening_image`, `run_high_boost_filtering`, `run_unsharpening_filtering`):
  `compat="fixed"` stores each window result at the window center instead of its top-left
  corner and computes the last row and column of windows; the pyramidal uniform mask is made
  symmetric (weights sum to 25, the divisor); high boost uses `A * f - (3x3 mean)` (the original
  puts the boosted weight at the bottom-right and uses `-A/9` for the other weights; the latter
  differs only when `ALPHA_VAL != 1`); +128 (`ENHANCE_RESULT`) and the unsharp difference are
  applied only where the window fits.
- `morphology.distance_transform.run_distance_transform_using_sampled_function(..., compat="fixed")`:
  the column pass runs on the image columns, so the result is the distance transform of the
  definition (the original reads the row-major buffer as a (width, height) array; checked against
  a brute-force evaluation), and the normalization uses the true minimum and maximum (the
  original never tests a new maximum as the minimum, so it misses the minimum when the values
  never decrease in scan order, e.g. a vertical ramp).

### Changed

- `basic.image_processing.resize_image_using_bilinear_cv`: when enlarging, values that 0.1 read from
  outside the input buffer are now defined as 0; all other default results are unchanged.
