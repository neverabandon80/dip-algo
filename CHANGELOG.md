# Changelog

## 0.2.0 - 2026-12-10

### Added

- `compat` keyword: functions whose fixed behavior differs from the original take a keyword-only
  `compat="original" | "fixed"` argument (default `"original"`, the original's results; also
  `--compat` on the command line). See "Original vs fixed" in each algorithm page.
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
- `enhancement.dehazing.run_dehazing_using_dark_channel_prior`: new name of
  `run_dehzing_using_dark_channel_prior` (typo). The old name still works with a
  `DeprecationWarning` (on the command line, with a message on stderr) and will be removed in a
  future version.
- `CHANGELOG.md`.

### Changed

- Modules are grouped into subpackages: `basic`, `color`, `filtering`, `enhancement`,
  `edges_features`, `segmentation`, `morphology`, `motion_stereo`, `metrics`
  (e.g. `dip_algo.filtering.image_blurring`). The 0.1 paths `dip_algo.<module>` still work with a
  `DeprecationWarning` and will be removed in a future version. `dip-algo list` groups the modules
  by subpackage.
- The 720x480 size limits are removed (12 modules, and the width limits of the Wiener filters in
  `noise_removal`). They came from fixed work buffers of the original. Results at 720x480 are
  unchanged; results at other sizes are not compared with the original.
- `enhancement.dehazing.ej` raises `ValueError` when the transmission does not have the image size.
- `basic.image_processing.resize_image_using_bilinear_cv`: when enlarging, values that 0.1 read from
  outside the input buffer are now defined as 0; all other default results are unchanged.
- The README is in Korean by default (`README.md`); the English README is `README.en.md` and is
  the package description.
- CI tests the installed package (`pip install ".[test]"` instead of an editable install).
- `dehazing` is listed as partly third-party: its atmospheric light uses the per-channel maximum
  of m19404 ColorConstancy (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
- Documentation: the pyramidal uniform mask of `image_blurring` sums to 27 (was given as 26).
