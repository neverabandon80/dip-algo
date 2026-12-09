"""Deterministic synthetic test inputs.

Single source of truth for the synthetic images used both by the golden-data generator
(original C++ side) and by the Python tests/benchmarks. Only NumPy is used and every
image is derived from a fixed seed, so the same call always returns identical bytes.

Images are uint8, shape (H, W) for gray or (H, W, 3) in BGR channel order.
"""
from __future__ import annotations

import numpy as np

SEED = 20240611


def _rng(tag: str) -> np.random.Generator:
    return np.random.default_rng([SEED, sum(ord(c) * (i + 1) for i, c in enumerate(tag))])


def _shapes_gray(h: int, w: int, tag: str) -> np.ndarray:
    """Gradient background + filled rectangle and disk + mild noise."""
    yy, xx = np.mgrid[0:h, 0:w]
    img = (40 + 120 * xx / max(w - 1, 1) + 60 * yy / max(h - 1, 1)).astype(np.float64)
    img[h // 5 : h // 5 + max(h // 3, 1), w // 6 : w // 6 + max(w // 3, 1)] = 230.0
    cy, cx, r = (2 * h) // 3, (2 * w) // 3, max(min(h, w) // 5, 1)
    img[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = 15.0
    img += _rng(tag).normal(0.0, 6.0, size=(h, w))
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def _extreme_gray(h: int, w: int) -> np.ndarray:
    """Only 0 and 255: 4x4 checkerboard with a saturated border band."""
    yy, xx = np.mgrid[0:h, 0:w]
    img = (((yy // 4) + (xx // 4)) % 2 * 255).astype(np.uint8)
    img[:, : max(w // 8, 1)] = 255
    img[: max(h // 8, 1), :] = 0
    return img


def _to_color(gray: np.ndarray, tag: str) -> np.ndarray:
    """Make a BGR image whose channels differ (hue structure + noise)."""
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w]
    g = gray.astype(np.float64)
    b = g * 0.6 + 100 * (xx / max(w - 1, 1))
    r = g * 0.8 + 80 * (1 - yy / max(h - 1, 1))
    noise = _rng(tag + "c").normal(0.0, 4.0, size=(h, w, 3))
    out = np.stack([b, g, r], axis=-1) + noise
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def single_inputs(color: bool) -> dict[str, np.ndarray]:
    """Named single-image inputs for golden tests (small: every file well under 1 MB)."""
    base = {
        "shapes_64x48": _shapes_gray(48, 64, "shapes"),
        "odd_63x47": _shapes_gray(47, 63, "odd"),
        "extreme_33x17": _extreme_gray(17, 33),
        "tiny_8x6": _shapes_gray(6, 8, "tiny"),
    }
    if not color:
        out = dict(base)
        out["color_64x48"] = _to_color(base["shapes_64x48"], "shapes")
        return out
    return {k: _to_color(v, k) for k, v in base.items()}


def _shift(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    return np.roll(np.roll(img, dy, axis=0), dx, axis=1)


def pair_inputs(color: bool) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Named image pairs (second = first shifted by a few pixels + independent noise)."""
    out = {}
    for name, (h, w) in {"pair_96x72": (72, 96), "pair_odd_65x49": (49, 65)}.items():
        a = _shapes_gray(h, w, name + "a")
        b = _shift(_shapes_gray(h, w, name + "a"), 2, 1)
        b = np.clip(b.astype(np.int16) + _rng(name + "b").integers(-3, 4, size=b.shape), 0, 255).astype(np.uint8)
        if color:
            a, b = _to_color(a, name + "a"), _to_color(b, name + "b")
        out[name] = (a, b)
    return out


def design_single(color: bool) -> dict[str, np.ndarray]:
    """720x480 (original design size) test input for algorithms whose original code
    allocates fixed 720x480 internal images and therefore rejects any other size."""
    g = _shapes_gray(480, 720, "design")
    return {"design_720x480": _to_color(g, "design") if color else g}


def design_pair(color: bool) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    a = _shapes_gray(480, 720, "designa")
    b = _shift(a, 2, 1)
    if color:
        a, b = _to_color(a, "designa"), _to_color(b, "designb")
    return {"design_pair_720x480": (a, b)}


def hog_pairs() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Gray 64x128 (W x H) pairs for HOG_EXTRACTION, whose original asserts the input
    size equals the fixed training-sample size (RESIZED_SAMPLE_X/Y_SIZE). Used for the
    synthetic golden set and, since 720x480 is impossible there, for the benchmark."""
    out = {}
    for name, a in {"hog_shapes_64x128": _shapes_gray(128, 64, "hog"),
                    "hog_extreme_64x128": _extreme_gray(128, 64)}.items():
        out[name] = (a, _shift(a, 2, 1))
    return out


def bench_single(color: bool) -> np.ndarray:
    """720x480 benchmark input (the original design size); generated, never stored."""
    g = _shapes_gray(480, 720, "bench")
    return _to_color(g, "bench") if color else g


def bench_pair(color: bool) -> tuple[np.ndarray, np.ndarray]:
    a = _shapes_gray(480, 720, "bencha")
    b = _shift(a, 3, 2)
    if color:
        return _to_color(a, "bencha"), _to_color(b, "benchb")
    return a, b
