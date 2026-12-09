# Image pyramid

`dip_algo.basic.image_pyramid_generation` · [All algorithms](../../README.en.md#algorithms)

Level 0 is the input. Every further level averages 2x2 blocks of the previous one.

## Functions

| Function | Description | Verified by case |
|---|---|---|
| `make_half_size_image_for_pyramid` | `MakeHalfSizeImageForPyramid`: average each 2x2 block into one pixel. | - |
| `make_basic_image_pyramid` | `MakeBasicImagePyramid`: build the 4-level pyramid of a 720x480 gray image. | IMAGE_PYRAMID_GENERATION:1 |

A case is one menu entry of the original program. Every function is documented in its docstring (`help(dip_algo.basic.image_pyramid_generation.<function>)`).

## Example

```python
import cv2
from dip_algo.basic.image_pyramid_generation import make_basic_image_pyramid

image = cv2.resize(cv2.imread("input.png", cv2.IMREAD_GRAYSCALE), (720, 480))
for level in make_basic_image_pyramid(image):
    print(level.shape)
```

## Parameters

None: the functions take only images.

## Details

`make_basic_image_pyramid` reproduces `MakeBasicImagePyramid`: level 0 is a copy
of the gray input, each further level averages 2x2 blocks of the previous one
(`(a + b + c + d) >> 2`, no Gaussian filtering). Numba loop mirroring the C code.

Size restriction (original behavior): the pyramid level sizes are fixed in the
constructor from `VIDEO_WIDTH x VIDEO_HEIGHT` (720x480), not from the input.
`MakeBasicImagePyramid` always `memcpy`s 720*480 bytes from the source buffer and
treats it as 720 pixels wide. A smaller input therefore makes the original read past
the end of the source buffer (segfault on small inputs, heap garbage in
the output on the larger test images), and a larger one would be reinterpreted with the
wrong row stride. Only 720x480 input gives a meaningful result, so this port raises
`ValueError` for any other size.

## Verification and speed

| Case | Equal inputs | C++ ms | Python ms | Ratio (a) | First call ms |
|---|---|---:|---:|---:|---:|
| IMAGE_PYRAMID_GENERATION:1 | 1/1 | 0.120 | 0.026 | 0.22 | 175 |

(a) Ratio = Python time / C++ time; below 1 the port is faster. Median of 40 runs, 720x480 input, one thread. The first call includes Numba compilation. See [verification](../verification.md) for the method.
