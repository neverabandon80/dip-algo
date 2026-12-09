"""Golden tests of ``dip_algo.edges_features.corner_detection`` (CORNER_DETECTION cases 2 and 3).

The windows only show the corners as small circles, so the harness also records the
corner lists, scores and counts (explicit outputs ``fast_*``, ``oast_*``; lists
are only recorded when non-empty). Everything must match exactly (no TOLERANCES). All
outputs were identical in a second run of the same harness binary (deterministic).

No golden: synthetic ``tiny_8x6`` for cases 2 and 3: FAST/OAST only test pixels with
``3 <= x < W - 3`` and ``3 <= y < H - 3`` (x in 3..4, y = 3 there), none passes the segment
test, and the driver's ``assert(... > 0)`` aborts. This port returns empty lists there
(tested below).

The generated FAST-9 / OAST 9-16 decision trees are replaced by a compact segment test
(see the module docstring). The full exhaustive proof (all 3^16 circle states, the four
original trees compiled verbatim) needs the original source, which is not part of this
repository; ``test_tree_sample`` checks a
recorded sample of 25,000 states (20,000 uniform + 5,000 corner states) with the original
trees' decisions.
"""
import cv2
import numpy as np
import pytest

from dip_algo.edges_features import corner_detection as cd

from ._golden import GOLDEN, check_outputs, golden_params, load_inputs, load_npy


def _draw(a, corners):
    """Driver drawing: cvCircle(display, (x, y), 3, CV_RGB(0, 255, 0), 1, 8, 0) per corner."""
    out = np.ascontiguousarray(a).copy()
    for x, y in corners:
        cv2.circle(out, (int(x), int(y)), 3, (0, 255, 0), 1, 8, 0)
    return out


def _lists(prefix, corners_all, scores, corners_nms):
    out = {f"{prefix}_num_all": np.array([[len(corners_all)]], np.int32),
           f"{prefix}_num_nms": np.array([[len(corners_nms)]], np.int32)}
    if len(corners_all):
        out[f"{prefix}_corners_all"] = corners_all
        out[f"{prefix}_scores"] = scores.reshape(-1, 1)
    if len(corners_nms):
        out[f"{prefix}_corners_nms"] = corners_nms
    return out


def _case2(i):
    # FAST_9_Detect_Corner_NMS(gray, W, H, stride = W, threshold9 = 20) in its three steps.
    c = cd.fast_9_detect_corner(i.gray)
    s = cd.fast_9_score(i.gray, c)
    n = cd.run_non_max_suppression(c, s)
    return {"FAST_9_Corner_Result": _draw(i.a, n), **_lists("fast", c, s, n)}


def _case3(i):
    # OAST9_16_Dectect_Corner + OAST9_16_Run_NMS (= oast9_16_score + nonMaximumSuppression), AST_THR_16.
    c = cd.oast9_16_detect_corner(i.gray)
    s = cd.oast9_16_score(i.gray, c)
    n = cd.non_maximum_suppression(c, s)
    return {"OAST9_16_Corner_Result": _draw(i.a, n), **_lists("oast", c, s, n)}


CASES = {
    "CORNER_DETECTION_2": _case2,
    "CORNER_DETECTION_3": _case3,
}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("corner_detection", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    got = CASES[case](inp)
    assert set(got) == set(man["outputs"])
    check_outputs(got, in_dir, man)


def _tiny_gray():
    return load_npy(GOLDEN / "_inputs" / "tiny_8x6_in_gray-ad7f5539.npy")


def test_tiny_8x6_empty():
    # The original driver asserts fastCornerNum > 0 / numCorners_nms > 0 here (no golden).
    g = _tiny_gray()
    assert g.shape == (6, 8)
    for c in (cd.fast_9_detect_corner(g), cd.fast_9_detect_corner_nms(g),
              cd.oast9_16_detect_corner(g), cd.oast9_16_run_nms(g, cd.oast9_16_detect_corner(g))):
        assert c.shape == (0, 2) and c.dtype == np.int32


def test_wrappers_equal_steps():
    d = GOLDEN / "corner_detection" / "CORNER_DETECTION_2" / "shapes_64x48"
    g, _ = load_inputs(d, "contiguous")
    g = g.gray
    c = cd.fast_9_detect_corner(g)
    np.testing.assert_array_equal(cd.fast_9_detect_corner_nms(g), cd.run_non_max_suppression(c, cd.fast_9_score(g, c)))
    c = cd.oast9_16_detect_corner(g)
    np.testing.assert_array_equal(cd.oast9_16_run_nms(g, c), cd.non_maximum_suppression(c, cd.oast9_16_score(g, c)))


def test_arc_lut_definition():
    # lut[m] = 1 iff 9 circularly consecutive bits of m are set (direct definition).
    m = np.arange(1 << 16)
    bits = (m[:, None] >> np.arange(16)) & 1
    ext = np.concatenate([bits, bits[:, :8]], axis=1)
    win = np.lib.stride_tricks.sliding_window_view(ext, 9, axis=1).all(axis=2).any(axis=1)
    np.testing.assert_array_equal(cd._LUT9.astype(bool), win)


def _cfg(b):
    return cd.CornerDetectionConfig(FAST_9_THRESHOLD=b, AST_THR_16=b)


def _tile_states(states, circle):
    """One 7x7 tile per ternary state (center 128; similar 128, brighter 255, darker 0)."""
    n = len(states)
    cols = int(np.ceil(np.sqrt(n)))
    rows = (n + cols - 1) // cols
    img = np.full((rows * 7, cols * 7), 128, np.uint8)
    val = np.array([128, 255, 0], np.uint8)
    t = states.astype(np.int64)
    for k, (dx, dy) in enumerate(circle):
        dig = t % 3
        t //= 3
        r, c = np.divmod(np.arange(n), cols)
        img[r * 7 + 3 + dy, c * 7 + 3 + dx] = val[dig]
    centers = np.stack([np.arange(n) % cols * 7 + 3, np.arange(n) // cols * 7 + 3], axis=1)
    return img, centers


def test_tree_sample():
    # Decisions of the original generated trees (FAST detect, FAST score, OAST detect,
    # OAST score) for a recorded sample of circle states, at b = 20.
    d = np.load(GOLDEN / "corner_detection" / "_tree_sample.npz")
    states, dec = d["states"], d["decisions"]
    for circle, detect, cols in ((cd._FAST_CIRCLE, cd.fast_9_detect_corner, (0, 1)),
                                 (cd._OAST_CIRCLE, cd.oast9_16_detect_corner, (2, 3))):
        img, centers = _tile_states(states, circle)
        found = {tuple(p) for p in detect(img, _cfg(20))}
        got = np.array([tuple(p) in found for p in centers])
        for col in cols:
            np.testing.assert_array_equal(got, dec[:, col].astype(bool))


def _ref_fast_nms(corners, scores):
    """Definition: keep a corner iff no 8-neighbour corner has a score >= its own."""
    pos = {tuple(p): s for p, s in zip(corners.tolist(), scores.tolist())}
    keep = []
    for (x, y), s in zip(corners.tolist(), scores.tolist()):
        if not any(pos.get((x + dx, y + dy), -1) >= s for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy):
            keep.append((x, y))
    return np.array(keep, np.int32).reshape(-1, 2)


def test_fast_nms_matches_definition():
    rng = np.random.default_rng(5)
    for _ in range(200):
        mask = rng.random((12, 15)) < rng.uniform(0.1, 0.9)
        ys, xs = np.nonzero(mask)
        corners = np.stack([xs, ys], axis=1).astype(np.int32)
        scores = rng.integers(20, 26, len(corners)).astype(np.int32)
        np.testing.assert_array_equal(cd.run_non_max_suppression(corners, scores), _ref_fast_nms(corners, scores))


@pytest.mark.parametrize("shape", [(0, 0), (1, 1), (6, 6), (6, 50), (50, 6), (7, 7), (7, 8), (9, 7), (13, 11), (480, 720)])
def test_edge_sizes_ast(shape):
    # Run with NUMBA_BOUNDSCHECK=1 to check indices at the 3-pixel border.
    img = np.random.default_rng(6).integers(0, 256, shape, dtype=np.uint8)
    for det, score, nms in ((cd.fast_9_detect_corner, cd.fast_9_score, cd.run_non_max_suppression),
                            (cd.oast9_16_detect_corner, cd.oast9_16_score, cd.non_maximum_suppression)):
        for b in (0, 20, 255, 300):
            c = det(img, _cfg(b))
            if min(shape) < 7:
                assert c.shape == (0, 2)
            if len(c):
                assert c[:, 0].min() >= 3 and c[:, 0].max() <= shape[1] - 4
                assert c[:, 1].min() >= 3 and c[:, 1].max() <= shape[0] - 4
            s = score(img, c, _cfg(b))
            assert s.shape == (len(c),) and (s >= b).all()
            nms(c, s)


def test_many_corners():
    # Noise at b = 0: corners on many adjacent pixels (long NMS chains/blocks).
    img = np.random.default_rng(9).integers(0, 256, (40, 41), dtype=np.uint8)
    for det, score, nms in ((cd.fast_9_detect_corner, cd.fast_9_score, cd.run_non_max_suppression),
                            (cd.oast9_16_detect_corner, cd.oast9_16_score, cd.non_maximum_suppression)):
        c = det(img, _cfg(0))
        assert len(c) > 100
        nms(c, score(img, c, _cfg(0)))


def test_validation():
    img = np.zeros((10, 10), np.uint8)
    for f in (cd.fast_9_detect_corner, cd.oast9_16_detect_corner):
        with pytest.raises(ValueError):
            f(img, _cfg(-1))
        with pytest.raises(ValueError):
            f(img, _cfg(2**31 - 255))
        with pytest.raises(ValueError):
            f(np.zeros((10, 10, 3), np.uint8))
    with pytest.raises(ValueError):
        cd.fast_9_score(img, np.array([[2, 5]]))
    with pytest.raises(ValueError):
        cd.oast9_16_score(img, np.array([[5, 7]]))
    with pytest.raises(ValueError):
        cd.run_non_max_suppression(np.array([[5, 5], [4, 5]]), np.array([1, 2]))
    with pytest.raises(ValueError):
        cd.non_maximum_suppression(np.array([[5, 5]]), np.array([1, 2]))
    assert cd.run_non_max_suppression(np.zeros((0, 2)), np.zeros(0)).shape == (0, 2)
    assert cd.non_maximum_suppression(np.zeros((0, 2)), np.zeros(0)).shape == (0, 2)
    for f in (cd.fast_9_detect_corner, cd.oast9_16_detect_corner):  # largest valid b: no corners
        assert f(np.full((9, 9), 255, np.uint8), _cfg(2**31 - 256)).shape == (0, 2)


def test_config_thresholds_used():
    img = np.random.default_rng(10).integers(0, 256, (30, 30), dtype=np.uint8)
    lo, hi = _cfg(5), _cfg(60)
    for det in (cd.fast_9_detect_corner, cd.oast9_16_detect_corner):
        assert len(det(img, lo)) > len(det(img, hi))
    np.testing.assert_array_equal(cd.fast_9_detect_corner(img), cd.fast_9_detect_corner(img, _cfg(20)))
    np.testing.assert_array_equal(cd.oast9_16_detect_corner(img), cd.oast9_16_detect_corner(img, _cfg(40)))
