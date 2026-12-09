"""Golden-data helpers shared by the test modules.

Golden sets live in tests/golden/<module>/<CASE>/<input>/ with a manifest.json listing
the inputs (shared, deduplicated under tests/golden/_inputs/) and the expected outputs
produced by the original C++ implementation built against the same OpenCV version.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

GOLDEN = Path(__file__).parent / "golden"


@dataclass
class Inputs:
    a: np.ndarray | None = None          # first input image as given to the original
    b: np.ndarray | None = None          # second input image (pair algorithms)
    gray: np.ndarray | None = None       # gray plane the original algorithm received
    half_gray: np.ndarray | None = None
    reduced_gray: np.ndarray | None = None  # half-size image made by the original's driver
    ref_gray: np.ndarray | None = None
    tar_gray: np.ndarray | None = None


# Golden files renamed in this repository. The manifests keep the output names of the
# original program, which saves these images under a relative path of its own.
RENAMED = {
    f"internal_.._TestImage_KLTTracker_feat{k}.bmp.npy{gz}": f"klt_feat{k}.npy{gz}"
    for k in (1, 2) for gz in ("", ".gz")
}


def load_npy(path: Path) -> np.ndarray:
    """Load a .npy or gzip-compressed .npy.gz file (manifest name; see RENAMED)."""
    path = path.with_name(RENAMED.get(path.name, path.name))
    if path.suffix == ".gz":
        return np.load(io.BytesIO(gzip.decompress(path.read_bytes())), allow_pickle=False)
    return np.load(path, allow_pickle=False)


def _generated(spec: dict) -> np.ndarray:
    """Re-create a large synthetic input from benchmarks/synthetic_inputs.py and verify it."""
    sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
    import synthetic_inputs as syn

    from dip_algo.color.color_conversion import extract_y_channel_in_rgb
    from dip_algo.basic.image_processing import make_half_size_image_using_mean

    gen = getattr(syn, spec["gen"])(spec["color"])
    item = next(iter(gen.values()))
    a, b = item if isinstance(item, tuple) else (item, None)
    gray = (lambda x: extract_y_channel_in_rgb(x)) if a.ndim == 3 else (lambda x: x)
    part = spec["part"]
    arr = {"a": lambda: a, "b": lambda: b, "_in_gray": lambda: gray(a),
           "_in_half_gray": lambda: make_half_size_image_using_mean(gray(a)),
           "_in_ref_gray": lambda: gray(a), "_in_tar_gray": lambda: gray(b)}[part]()
    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(arr))
    assert hashlib.sha1(buf.getvalue()).hexdigest() == spec["sha1"], f"generated input differs: {spec}"
    return arr


def _load(name) -> np.ndarray:
    if isinstance(name, dict):
        return _generated(name)
    return load_npy(GOLDEN / "_inputs" / name)


def strided(x: np.ndarray | None) -> np.ndarray | None:
    """Same values, but as a non-contiguous view (tests slice-input handling)."""
    if x is None:
        return None
    pad = [(1, 2), (2, 1)] + [(0, 0)] * (x.ndim - 2)
    big = np.pad(x, pad)[:, ::1]
    big = np.repeat(big, 2, axis=1)[:, ::2]
    return big[1 : 1 + x.shape[0], 2 : 2 + x.shape[1]]


def golden_params(module: str, cases: dict):
    """pytest params (case, input dir, layout) for every exported golden set of `module`."""
    params = []
    root = GOLDEN / module
    for case_dir in sorted(root.iterdir()) if root.exists() else []:
        if case_dir.name not in cases:
            continue
        for in_dir in sorted(case_dir.iterdir()):
            for layout in ("contiguous", "strided"):
                params.append(pytest.param(case_dir.name, in_dir, layout, id=f"{case_dir.name}-{in_dir.name}-{layout}"))
    return params


def load_inputs(in_dir: Path, layout: str) -> tuple[Inputs, dict]:
    man = json.loads((in_dir / "manifest.json").read_text())
    d = man["derived_inputs"]
    inp = Inputs(
        a=_load(man["inputs"]["a"]) if "a" in man["inputs"] else None,
        b=_load(man["inputs"]["b"]) if "b" in man["inputs"] else None,
        gray=_load(d["_in_gray"]) if "_in_gray" in d else None,
        half_gray=_load(d["_in_half_gray"]) if "_in_half_gray" in d else None,
        reduced_gray=_load(d["_in_reduced_gray"]) if "_in_reduced_gray" in d else None,
        ref_gray=_load(d["_in_ref_gray"]) if "_in_ref_gray" in d else None,
        tar_gray=_load(d["_in_tar_gray"]) if "_in_tar_gray" in d else None,
    )
    if layout == "strided":
        inp = Inputs(**{k: strided(v) for k, v in vars(inp).items()})
    return inp, man


def check_outputs(got: dict, in_dir: Path, man: dict, tolerances: dict | None = None):
    """Compare every returned output with its golden array.

    Integer outputs must match exactly. Float outputs use the (rtol, atol) given in
    `tolerances[name]` (default exact).
    """
    tolerances = tolerances or {}
    assert got, "test produced no outputs"
    for name, value in got.items():
        meta = man["outputs"][name]
        exp = load_npy(in_dir / meta["file"])
        value = np.asarray(value)
        assert value.shape == exp.shape, (name, value.shape, exp.shape)
        assert value.dtype == exp.dtype, (name, value.dtype, exp.dtype)
        if name in tolerances:
            rtol, atol = tolerances[name]
            np.testing.assert_allclose(value, exp, rtol=rtol, atol=atol, err_msg=name)
        else:
            np.testing.assert_array_equal(value, exp, err_msg=name)
