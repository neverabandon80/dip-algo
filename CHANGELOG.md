# Changelog

## Unreleased (0.2.0)

### Added

- `basic.image_processing.resize_image_using_bilinear_cv(..., compat="fixed")`: reloads the whole
  source row when two output rows share a source row (the original reloads only `width` samples,
  so shrinking used a stale row for the right part of the image), and clamps sample positions left
  of column 0 to column 0 when enlarging (the original reads outside its row buffer). The default,
  `compat="original"`, keeps the original's results.

### Changed

- `basic.image_processing.resize_image_using_bilinear_cv`: when enlarging, values that 0.1 read from
  outside the input buffer are now defined as 0; all other default results are unchanged.
