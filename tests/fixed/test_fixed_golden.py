"""Fixed variants (``compat="fixed"``): regression goldens, default = original, and the convention.

The evidence that each fix is right is in tests/fixed/test_<module>_fixed.py.
"""
import pytest

from . import _fixed

ITEMS = [pytest.param(path, k, id=f"{path.parent.name}-{k}-{item['function']}")
         for path in _fixed.manifests() for k, item in enumerate(_fixed.load(path)["items"])]
MANIFESTS = [pytest.param(path, id=path.parent.name) for path in _fixed.manifests()]
FUNCTIONS = _fixed.compat_functions()


@pytest.mark.parametrize(("path", "k"), ITEMS)
def test_regression(path, k):
    man = _fixed.load(path)
    item = man["items"][k]
    _fixed.assert_same(_fixed.call(man, item, compat="fixed"), _fixed.expected(path, item))


@pytest.mark.parametrize(("path", "k"), ITEMS)
def test_default_is_original(path, k):
    man = _fixed.load(path)
    item = man["items"][k]
    _fixed.assert_same(_fixed.call(man, item), _fixed.call(man, item, compat="original"))


@pytest.mark.parametrize(("path", "k"), ITEMS)
def test_invalid_compat(path, k):
    man = _fixed.load(path)
    with pytest.raises(ValueError, match="compat"):
        _fixed.call(man, man["items"][k], compat="Fixed")


@pytest.mark.parametrize("path", MANIFESTS)
def test_evidence_exists(path):
    man = _fixed.load(path)
    assert man["evidence"], "a fixed golden needs evidence tests"
    assert set(man["evidence"]) <= _fixed.evidence_names(man["module"])


def test_compat_convention():
    """Every function with ``compat`` follows the convention and has a fixed golden."""
    covered = {f"{_fixed.load(p)['module'].rsplit('.', 1)[-1]}.{i['function']}"
               for p in _fixed.manifests() for i in _fixed.load(p)["items"]}
    for name, fn in FUNCTIONS.items():
        _fixed.check_signature(fn)
        assert name in covered, f"{name} has compat but no fixed golden"
