# Image pyramid

`dip_algo.basic.image_pyramid_generation` · [All algorithms](../../README.en.md#algorithms)

Level 0 is the input. Every further level averages 2x2 blocks of the previous one.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `make_half_size_image_for_pyramid` | `MakeHalfSizeImageForPyramid`: average each 2x2 block into one pixel. | - |
| `make_basic_image_pyramid` | `MakeBasicImagePyramid`: build the 4-level pyramid of a gray image. | IMAGE_PYRAMID_GENERATION:1 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.basic.image_pyramid_generation.<function>)`).

## Example

```python
import cv2
from dip_algo.basic.image_pyramid_generation import make_basic_image_pyramid

image = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)
for level in make_basic_image_pyramid(image):
    print(level.shape)
```

## Parameters

None: the functions take only images.

## Details

`make_basic_image_pyramid` reproduces `MakeBasicImagePyramid`: level 0 is a copy
of the gray input, each further level averages 2x2 blocks of the previous one
(`(a + b + c + d) >> 2`, no Gaussian filtering). Numba loop mirroring the C code.

## Differences and limits

The original fixes the level sizes in the constructor from
`VIDEO_WIDTH x VIDEO_HEIGHT` (720x480) and always `memcpy`s 720*480 bytes from the
source, so only 720x480 input gives a meaningful result (smaller inputs read past the source
buffer, larger ones are read with the wrong row stride). This port takes the level sizes from
the input: level `k` is `(H >> k, W >> k)`. For 720x480 input the result is the
original's.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| IMAGE_PYRAMID_GENERATION:1 | 1/1 | 0.120 | 0.026 | 0.22 | 175 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.
