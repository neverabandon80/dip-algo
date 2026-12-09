# Variational optical flow

`dip_algo.motion_stereo.variational_of` · [All algorithms](../../README.en.md#algorithms)

Computes a flow vector for every pixel with the combined local-global model, solved by Gauss-Seidel relaxation in a multigrid cycle. It also draws the flow as arrows and as colors.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `calculate_flow` | Dense optical flow from `img_a` to `img_b` (`VarFlow` constructor + `CalculateFlow`). | - |
| `draw_motion_field` | Arrow plot of the flow on a black image. | - |
| `draw_color_field` | HSV color coding of the flow with a color-wheel legend. | - |
| `run_variational_optical_flow` | `RunVariationalOpticalFlow`: flow and its displays. | OPTICAL_FLOW:2 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.motion_stereo.variational_of.<function>)`).

### Function notes

**`calculate_flow`**: The images are resized to level `start_level` and smoothed with `sigma`; the
structure tensor entries are smoothed with `rho` and the CLG equations are solved by
Gauss-Seidel relaxation in a full multigrid cycle from level `max_level` (coarsest,
size / 2**max_level) up to `start_level`. Out-of-range levels are corrected like the
original (with a warning). Only the `saved_data=false` mode used by the driver is
ported. Defaults are the values hard-coded in `RunVariationalOpticalFlow`.

**`draw_motion_field`**: At every grid point (multiples of `x_space`/`y_space`, starting at the spacing)
whose displacement length exceeds `cutoff`, an anti-aliased arrow of length
`multiplier * |flow|` is drawn (the y axis of V is flipped as in the original).

**`draw_color_field`**: Hue = flow direction (atan2(v, u) in degrees), saturation = length normalized by
the maximum length, value = 0.9. A 51x51 legend wheel is pasted at (3, 3) with a
black anti-aliased circle around it (`DrawLegendHSV(img, 25, 28, 28)`).

**`run_variational_optical_flow`**: The default parameters are the constants of the original function; only they are verified
against it. Motion field grid 10, cutoff 1, multiplier 5, red arrows.

## Example

```python
import cv2
from dip_algo.motion_stereo.variational_of import calculate_flow, draw_color_field

ref = cv2.imread("frame1.png", cv2.IMREAD_GRAYSCALE)
tar = cv2.imread("frame2.png", cv2.IMREAD_GRAYSCALE)
u, v = calculate_flow(ref, tar)
print(u.shape, v.shape)
cv2.imwrite("flow.png", draw_color_field(u, v))
```

## Parameters

### Function arguments

| Function | Argument | Type | Default | Meaning |
|---|---|---|---|---|
| `calculate_flow` | `max_level` | int | `4` | Coarsest multigrid level. |
| `calculate_flow` | `start_level` | int | `0` | Finest multigrid level (0 = full resolution). |
| `calculate_flow` | `n1` | int | `2` | Pre-smoothing Gauss-Seidel iterations. |
| `calculate_flow` | `n2` | int | `2` | Post-smoothing Gauss-Seidel iterations. |
| `calculate_flow` | `rho` | float | `2.8` | Gaussian sigma of the structure-tensor smoothing (stored as float32). |
| `calculate_flow` | `alpha` | float | `1400.0` | Regularization weight (stored as float32). |
| `calculate_flow` | `sigma` | float | `1.5` | Gaussian sigma of the input pre-smoothing (stored as float32). |
| `draw_motion_field` | `x_space` | int | `10` | Grid spacing in pixels. |
| `draw_motion_field` | `y_space` | int | `10` | Grid spacing in pixels. |
| `draw_motion_field` | `cutoff` | float | `1.0` | Minimum displacement length to draw an arrow. |
| `draw_motion_field` | `multiplier` | int | `5` | Arrow length multiplier. |
| `draw_motion_field` | `color` | tuple | `(0, 0, 255)` | BGR color (the driver uses `CV_RGB(255,0,0)` = (0, 0, 255)). |
| `run_variational_optical_flow` | `max_level` | int | `4` | Coarsest multigrid level (constant in the function, from code). |
| `run_variational_optical_flow` | `start_level` | int | `0` | Finest multigrid level, 0 = full resolution (same). |
| `run_variational_optical_flow` | `n1` | int | `2` | Pre-smoothing Gauss-Seidel iterations (same). |
| `run_variational_optical_flow` | `n2` | int | `2` | Post-smoothing Gauss-Seidel iterations (same). |
| `run_variational_optical_flow` | `rho` | float | `2.8` | Gaussian sigma of the structure-tensor smoothing (same). |
| `run_variational_optical_flow` | `alpha` | float | `1400.0` | Regularization weight (same). |
| `run_variational_optical_flow` | `sigma` | float | `1.5` | Gaussian sigma of the input pre-smoothing (same). |

## Details

The original (`VarFlow` from varflow.sourceforge.net, wrapped by `VariationalOF`)
computes a dense flow field (U, V) between two gray images with the combined
local-global (CLG) model, solved by Gauss-Seidel relaxation inside a full multigrid
cycle, then draws two display images: an arrow field ("Motion") and an HSV color
coding of the flow ("Color") with a color-wheel legend.

## Original behavior kept on purpose

The port reproduces the original program, including behavior that may look like a mistake.

* The coarse-grid right-hand side (J13/J23) of every recursive level is the residual
  buffer of that level itself, so `CalculateResidual` and the prolongation overwrite
  the right-hand side while it is still used. The port keeps the same buffer aliasing.
* The legend (51x51 color wheel at (3, 3)) is copied without bounds checks; images
  smaller than 54x54 make the original write outside the image, so they are rejected.

## Notes

* **Sign of v.** The y derivative mask of the original (`mask_y` in `VarFlow.cpp`) is the x mask with the opposite sign, and `cvFilter2D` correlates without flipping the mask. So `fx` is +dI/dx but `fy` is -dI/dy, and v is positive for upward motion (image rows increase downward). `DrawMotionField` draws `-v`, which matches this convention.
* **Measured values.** Gallery pair (frame 2 is frame 1 moved 3 px right and 2 px down, 704x464): mean u = 1.48, v = -0.99 px; `combined_local_global_of` gives 2.97 and 1.98 on the same pair. Smoothed random texture, median over the image: a shift of 3 px right and 2 px down gives u = 2.46, v = -1.64 (`combined_local_global_of`: 3.00, 2.00); 1 px right gives u = 0.98; 1 px down gives v = -0.98.
* **Smaller values for larger shifts.** Cause not confirmed. The derivatives are computed once from the two input images and the solver has no warping step, which fits the measurements, but this was not tested further.

## Implementation

* Every OpenCV C call of the original is the matching cv2 call with the semantics of the
  C-API wrappers of the reference build: `cvSmooth`/`cvFilter2D` use `BORDER_REPLICATE`,
  `cvResize` passes the dst size *and* the ratios `fx = dst.cols / src.cols`,
  `fy = dst.rows / src.rows`. Calls that work in place in the original
  (`cvSmooth(a, a)`, `cvAdd(u, e, u)`, `cvAddWeighted(.., e, .., e)`) are made in
  place with `dst=`, so OpenCV takes the same code path.
* The Gauss-Seidel relaxation, the residual and the per-pixel drawing math are Numba
  loops in C `float` (float32) precision with the original operation order.
* Line and circle drawing use `cv2.line`/`cv2.circle` with the original arguments.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| OPTICAL_FLOW:2 | 2/2 | 104.647 | 75.527 | 0.72 | 2911 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.

## References

Cited in the comments of the original program:

* http://www.mia.uni-saarland.de/Publications/bruhn-caip03.pdf

## License

This module contains code derived from other projects. See [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md).
