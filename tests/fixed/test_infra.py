"""The fixed-golden machinery itself, on a toy module (tests/fixed/_toy.py)."""
import json

import numpy as np
import pytest

from . import _fixed, _toy, regen

INPUT = "tiny_8x6_in_gray-617309bd.npy"


@pytest.fixture
def toy(tmp_path):
    root = tmp_path / "golden_fixed"
    (root / "_toy").mkdir(parents=True)
    man = {"module": "tests.fixed._toy", "evidence": ["test_hand"],
           "items": [{"function": "add_one", "inputs": {"image": INPUT}, "args": {}, "outputs": ["add_one.npy"]}]}
    (root / "_toy" / "manifest.json").write_text(json.dumps(man))
    (tmp_path / "test__toy_fixed.py").write_text("def test_hand():\n    pass\n")
    return root


def test_hand_computed_toy():
    x = np.array([[0, 254, 255]], np.uint8)
    assert _toy.add_one(x).tolist() == [[1, 255, 0]]
    assert _toy.add_one(x, compat="fixed").tolist() == [[1, 255, 255]]
    with pytest.raises(ValueError, match="compat"):
        _toy.add_one(x, compat="Fixed")


def test_regenerate_and_compare(toy):
    path = toy / "_toy" / "manifest.json"
    assert regen.regenerate(root=toy)[0] == "_toy/add_one.npy: missing"
    assert regen.regenerate(root=toy, write=True)[0] == "_toy/add_one.npy: missing (written)"
    assert regen.regenerate(root=toy)[0] == "_toy/add_one.npy: equal"
    man = _fixed.load(path)
    item = man["items"][0]
    _fixed.assert_same(_fixed.call(man, item, compat="fixed"), _fixed.expected(path, item))
    _fixed.assert_same(_fixed.call(man, item), _fixed.call(man, item, compat="original"))
    assert man["evidence"][0] in _fixed.evidence_names(man["module"], toy.parent)

    np.save(toy / "_toy" / "add_one.npy", np.zeros((6, 8), np.uint8))
    assert regen.regenerate(root=toy)[0].startswith("_toy/add_one.npy: differs:")
    with pytest.raises(AssertionError):
        _fixed.assert_same(_fixed.call(man, item, compat="fixed"), _fixed.expected(path, item))


def test_signature_check():
    _fixed.check_signature(_toy.add_one)
    with pytest.raises(AssertionError):
        _fixed.check_signature(_toy.no_default)
