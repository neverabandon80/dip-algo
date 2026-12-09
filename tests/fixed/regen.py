"""Recompute the fixed-variant goldens: ``python -m tests.fixed.regen [--write] [module ...]``.

Without ``--write`` only reports, for every output, whether the stored file is missing, equal or
different (number of differing elements and the largest difference). Run the evidence tests
first; the goldens are a regression baseline, not a reference.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import _fixed

MAX_FILE = 1_000_000          # bytes per golden file
MAX_TOTAL = 20 * 1024 * 1024  # bytes of tests/golden and tests/golden_fixed together


def regenerate(names=(), write=False, root: Path = _fixed.ROOT) -> list[str]:
    lines = []
    for path in _fixed.manifests(root):
        man = _fixed.load(path)
        if names and path.parent.name not in names:
            continue
        for item in man["items"]:
            got = _fixed.call(man, item, compat="fixed")
            assert len(got) == len(item["outputs"]), (path, item["function"])
            for value, name in zip(got, item["outputs"]):
                file = path.parent / name
                if not file.exists():
                    state = "missing"
                else:
                    old = _fixed.load_npy(file)
                    if old.shape != value.shape or old.dtype != value.dtype:
                        state = f"differs: {old.dtype}{old.shape} -> {value.dtype}{value.shape}"
                    else:
                        d = np.abs(old.astype(np.float64) - value.astype(np.float64))
                        n = int(np.count_nonzero(d)) + int(np.count_nonzero(np.isnan(old) != np.isnan(value)))
                        state = "equal" if n == 0 else f"differs: {n} elements, max {np.nanmax(d):g}"
                if write and state != "equal":
                    np.save(file, value)
                    if file.stat().st_size > MAX_FILE:
                        raise SystemExit(f"{file}: {file.stat().st_size} bytes exceeds {MAX_FILE}")
                    state += " (written)"
                lines.append(f"{path.parent.name}/{name}: {state}")
    total = sum(f.stat().st_size for d in (root.parent / "golden", root) if d.exists() for f in d.rglob("*") if f.is_file())
    lines.append(f"tests/golden + {root.name}: {total} bytes ({total / 2**20:.2f} MiB, limit {MAX_TOTAL / 2**20:.0f} MiB)")
    if total > MAX_TOTAL:
        raise SystemExit("\n".join(lines + ["total exceeds the limit"]))
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("modules", nargs="*")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    print("\n".join(regenerate(a.modules, a.write)))


if __name__ == "__main__":
    main()
