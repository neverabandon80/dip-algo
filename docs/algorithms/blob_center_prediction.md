# Blob center prediction (Kalman filter)

`dip_algo.motion_stereo.blob_center_prediction` · [All algorithms](../../README.en.md#algorithms)

One call processes one video frame: fixed thresholding, 8-connected labeling, removal of blobs whose bounding box is too small or too large, and a constant-velocity Kalman prediction of every remaining blob center. Pass the same state object on every call so that the filters continue from frame to frame.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `remove_too_big_or_small_size` | `RemoveTooBigOrSmallSize`: mark blobs `1..blob_num` with an invalid label or a bounding box area outside the configured range as unnecessary. | - |
| `predict_blob_center_using_kalman` | Binarize, label and filter the blobs of a frame and predict their centers with Kalman filters. | KALMAN_FILTER:1 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.motion_stereo.blob_center_prediction.<function>)`).

## Example

```python
import cv2
from dip_algo.motion_stereo.blob_center_prediction import BlobCenterPredictionState, predict_blob_center_using_kalman

state = BlobCenterPredictionState.fresh()
for name in ("frame1.png", "frame2.png"):
    frame = cv2.imread(name)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    result = predict_blob_center_using_kalman(gray, frame, frame, state)
    print(len(result.predictions), "predicted centers")
```

## Parameters

### `BlobCenterPredictionConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `MIN_BOUNDING_BOX_SIZE` | int | `8` | Minimum blob bounding box size, for filtering (header comment). Compared with the box area `(maxX - minX) * (maxY - minY)` (from code). |
| `MAX_BOUNDING_BOX_SIZE` | int | `2000` | Maximum blob bounding box size, for filtering (header comment). Compared with the same box area (from code). |
| `MAX_PREDICTION_BLOB_NUM` | int | `300` | Maximum number of points predicted with the Kalman filter (header comment). It is the length of the global filter array `gKalman` and the limit of the `assert` on the number of labeled blobs (`ValueError` here) (from code). Original fixed buffer size; verified against the original only at the default. A `BlobCenterPredictionState` must have this many filters. |
| `THRESHOLD` | int | `150` | Pixels above this gray value are blob pixels (constant in the function, from code). |

### Function arguments

| Function | Argument | Type | Default | Meaning |
|---|---|---|---|---|
| `remove_too_big_or_small_size` | `blob_num` | int | required | Number of entries to check (`Run8WayLabeling` result - 1). |

"Header comment" in a description means that the meaning comes from a comment of the original program; "from code" means that it was read from the code.

## Details

The Kalman arithmetic is C `double` (the `Matrix` class) and is evaluated in a Numba
kernel with the exact operation order of `Matrix::operator*` (`sum = 0; sum = sum + a*b`), `operator+`/`operator-` and the
1x1 `Inverse` (`1.0 / s`). Labeling is the Numba kernel of `image_labeling`.

State (video algorithm): the Kalman filters are a global array `gKalman[300]` that
persists across frames. Per filter only the state vector `mX0` carries information
from one frame to the next: the covariance `mP0` is reset to `Q` by `SetValues`
after every prediction (and is `Q` on a fresh object), and `mCopyCount`/
`mCopyOption` are written but never read. `BlobCenterPredictionState` holds
`mX0` of every filter; without a state argument a fresh state is used, which is the
first call on fresh objects (the reference outputs). Filter `l` belongs to the blob at
`blobs[l]` of the current frame (no tracking/association, as in the original).

## Original behavior kept on purpose

The port reproduces the original program, including behavior that may look like a mistake.

* `Run8WayLabeling` returns `number of blobs + 1`; after `--` the loops run over
  `blobs[1..N]` and blob `l` uses `gKalman[l]`. `gKalman` has only
  `MAX_PREDICTION_BLOB_NUM` entries but the assert allows `N == MAX_PREDICTION_BLOB_NUM`:
  a kept blob `l == 300` would use `gKalman[300]` past the end of the global array
  (undefined behavior); this port raises `ValueError` in that case.
* The bounding box uses `maxX`/`maxY` that are one past the blob.
* `assert(N <= MAX_PREDICTION_BLOB_NUM)` aborts the original after drawing the boxes; this port raises
  `ValueError` (no partial result).
* The label buffer `mLabelImg` is allocated for `VIDEO_WIDTH * VIDEO_HEIGHT`
  (720 * 480) pixels, so larger frames overflow it in the original; the port has no size
  limit.

## Differences and limits

* The filters are tied to the order of the blobs in the label list, not to tracked objects. If the number or order of the blobs changes between frames, a filter continues with the state of another object.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| KALMAN_FILTER:1 | 4/4 | 1.87 | 0.59 | 0.31 (b) | 5000 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

(b) Measured on a separate input, because the original program fails on the common benchmark input.

## License

This module contains code derived from other projects. See [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md).
