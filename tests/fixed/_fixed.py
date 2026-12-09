"""Golden data of the fixed variants (``compat="fixed"``).

The original-behavior goldens in tests/golden/ come from the original C++ program. A fixed
variant has no such reference. Its goldens are produced by this package (tests/fixed/regen.py)
and only guard against regressions. Whether a fix is right is shown by the evidence tests:
hand-computed small inputs, or a comparison with an independent implementation that has the
same definition.

tests/golden_fixed/<module>/manifest.json::

    {"module": "dip_algo.<subpackage>.<module>",
     "evidence": ["test_...", ...],   # tests in tests/fixed/test_<module>_fixed.py
     "items": [{"function": "...",
                "inputs": {"image": "<file in tests/golden/_inputs>"},
                "args": {...},
                "outputs": ["<file>.npy", ...]}]}

Every input is passed by keyword, every array output is compared exactly.
"""
from __future__ import annotations

import ast
import importlib
import inspect
import json
import pkgutil
from pathlib import Path

import numpy as np

import dip_algo

from .._golden import _load, load_npy

ROOT = Path(__file__).parents[1] / "golden_fixed"
EVIDENCE_DIR = Path(__file__).parent


def manifests(root: Path = ROOT) -> list[Path]:
    return sorted(root.glob("*/manifest.json")) if root.exists() else []


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def function(man: dict, item: dict):
    return getattr(importlib.import_module(man["module"]), item["function"])


def call(man: dict, item: dict, **compat) -> list[np.ndarray]:
    """Outputs of one item; ``compat`` omitted calls the default."""
    kwargs = {k: _load(v) for k, v in item["inputs"].items()} | item.get("args", {})
    result = function(man, item)(**kwargs, **compat)
    return [np.asarray(r) for r in (result if isinstance(result, tuple) else (result,))]


def expected(path: Path, item: dict) -> list[np.ndarray]:
    return [load_npy(path.parent / f) for f in item["outputs"]]


def assert_same(got: list[np.ndarray], exp: list[np.ndarray]) -> None:
    assert len(got) == len(exp)
    for k, (g, e) in enumerate(zip(got, exp)):
        assert g.shape == e.shape and g.dtype == e.dtype, (k, g.shape, g.dtype, e.shape, e.dtype)
        np.testing.assert_array_equal(g, e, err_msg=f"output {k}")


def check_signature(fn) -> None:
    """``compat`` is keyword-only, defaults to "original" and is annotated ``Compat``."""
    p = inspect.signature(fn).parameters["compat"]
    assert p.kind is inspect.Parameter.KEYWORD_ONLY, fn
    assert p.default == "original", fn
    assert p.annotation in ("Compat", dip_algo._c.Compat), fn


def compat_functions() -> dict[str, object]:
    """``{"<module>.<function>": function}`` of every public function with a ``compat`` argument."""
    found = {}
    for cat in pkgutil.iter_modules(dip_algo.__path__):
        if not cat.ispkg:
            continue
        for mod in pkgutil.iter_modules([str(Path(dip_algo.__path__[0]) / cat.name)]):
            m = importlib.import_module(f"dip_algo.{cat.name}.{mod.name}")
            for n, f in vars(m).items():
                if inspect.isfunction(f) and n[0] != "_" and f.__module__ == m.__name__ \
                        and "compat" in inspect.signature(f).parameters:
                    found[f"{mod.name}.{n}"] = f
    return found


def evidence_names(module: str, evidence_dir: Path = EVIDENCE_DIR) -> set[str]:
    """Test functions in tests/fixed/test_<module>_fixed.py (``module`` without the package path)."""
    path = evidence_dir / f"test_{module.rsplit('.', 1)[-1]}_fixed.py"
    if not path.exists():
        return set()
    return {n.name for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")}
