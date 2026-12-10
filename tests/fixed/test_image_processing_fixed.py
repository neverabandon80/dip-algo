"""Evidence for ``resize_image_using_bilinear_cv(..., compat="fixed")``.

Hand-computed small inputs, and a comparison with an independent evaluation of the same
definition (every output pixel computed directly from the formula, without the row cache).
"""
import math

import numpy as np
import pytest

from dip_algo.basic import image_processing as ip

F32 = np.float32


def _resize(img, w, h, compat):
    return ip.resize_image_using_bilinear_cv(np.asarray(img, np.uint8), w, h, compat=compat)


def test_hand_shrink_reloads_whole_row():
    # 4x4 -> 3x3, rows of constant value 0, 40, 80, 120. Scale 4/3: output row 1 has
    # fy = 1.5*4/3 - 0.5 = 1.5 -> source rows 1 and 2 with weights 1024/1024, and is the
    # second output row that uses source row 1 (the row-cache branch).
    # Output column 2: fx = 2.5*4/3 - 0.5 = 2.8333 -> columns 2 and 3, weights 341 and 1706.
    #   fixed:    H1 = 40*2047 = 81880, H2 = 80*2047 = 163760
    #             ((1024*(81880>>4))>>16 = 79) + ((1024*(163760>>4))>>16 = 159) + 2 = 240 >> 2 = 60
    #   original: only 3 samples of row 2 are reloaded, column 3 still holds row 1 (40):
    #             H2 = 80*341 + 40*1706 = 95520 -> (1024*(95520>>4))>>16 = 93; (79+93+2) >> 2 = 43
    # Column 1: fx = 0.5 -> weights 1024/1024, H = v*2048: (80 + 160 + 2) >> 2 = 60.
    img = np.repeat(np.array([[0], [40], [80], [120]]), 4, axis=1)
    assert _resize(img, 3, 3, "fixed")[1].tolist() == [60, 60, 60]
    assert _resize(img, 3, 3, "original")[1].tolist() == [60, 60, 43]


def test_hand_enlarge_left_edge():
    # [0, 200] -> width 4, height 1. Scale 0.5: fx = -0.25, 0.25, 0.75, 1.25.
    #   dx 0: left of column 0 -> column 0 with weight 2048: 0
    #   dx 1: columns 0, 1, weights 1536, 512: H = 102400 -> ((2048*(102400>>4))>>16 = 200) + 2 >> 2 = 50
    #   dx 2: weights 512, 1536: H = 307200 -> (600 + 2) >> 2 = 150
    #   dx 3: right of the last column -> column 1 with weight 2048: (800 + 2) >> 2 = 200
    assert _resize([[0, 200]], 4, 1, "fixed").tolist() == [[0, 50, 150, 200]]


def test_hand_enlarge_vertical():
    # [[10], [200]] -> 2x3. Every column uses source column 0 with weight 2048.
    #   dy 0: fy = -1/6 -> rows 0 and 0: 10
    #   dy 1: fy = 0.5 -> rows 0 and 1, 1024/1024: ((1024*1280)>>16 = 20) + ((1024*25600)>>16 = 400) + 2 >> 2 = 105
    #   dy 2: fy = 7/6 -> rows 1 and 1 (clipped): 200
    assert _resize([[10], [200]], 2, 3, "fixed").tolist() == [[10, 10], [105, 105], [200, 200]]


def _definition(img, w, h):
    """The fixed variant evaluated per output pixel (independent of the port's row cache)."""
    sh, sw = img.shape
    xs, ys = F32(sw) / F32(w), F32(sh) / F32(h)

    def table(n, scale, size, clamp_left):
        out = []
        for d in range(n):
            f = F32((d + 0.5) * float(scale) - 0.5)
            s = math.floor(f)
            f = F32(f - F32(s))
            if clamp_left and s < 0:
                s, f = 0, F32(0.0)
            if clamp_left and s + 1 >= size:
                s, f = size - 1, F32(0.0)
            out.append((s, int((1.0 - float(f)) * 2048), int(float(f) * 2048)))
        return out

    tx = table(w, xs, sw, True)
    ty = table(h, ys, sh, False)
    src = img.astype(np.int64)
    out = np.empty((h, w), np.uint8)
    for dy, (sy, b0, b1) in enumerate(ty):
        ra, rb = min(max(sy, 0), sh - 1), min(max(sy + 1, 0), sh - 1)
        for dx, (sx, a0, a1) in enumerate(tx):
            def hw(r):
                return src[r, sx] * 2048 if a1 == 0 and sx == sw - 1 else src[r, sx] * a0 + src[r, sx + 1] * a1
            v = (((b0 * (hw(ra) >> 4)) >> 16) + ((b1 * (hw(rb) >> 4)) >> 16) + 2) >> 2
            out[dy, dx] = v & 0xFF
    return out


@pytest.mark.parametrize("src_shape", [(1, 1), (2, 1), (3, 5), (17, 33), (47, 63)])
@pytest.mark.parametrize("dst_size", [(1, 1), (2, 3), (16, 9), (31, 23), (48, 36), (100, 75)])
def test_same_definition(src_shape, dst_size):
    img = np.random.default_rng(sum(src_shape) * 100 + sum(dst_size)).integers(0, 256, src_shape, dtype=np.uint8)
    np.testing.assert_array_equal(_resize(img, *dst_size, "fixed"), _definition(img, *dst_size))
