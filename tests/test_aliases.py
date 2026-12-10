"""The 0.1 import paths ``dip_algo.<module>`` still work in 0.2, with a DeprecationWarning."""
import importlib
import sys

import pytest

import dip_algo
from dip_algo import cli

MODULES = [(c, m) for c, modules in cli.categories().items() for m in modules]


def test_module_count():
    assert len(MODULES) == 41
    assert len({m for _, m in MODULES}) == 41  # names unique across subpackages (flat CLI names)


def _forget(module):
    sys.modules.pop(f"dip_algo.{module}", None)
    vars(dip_algo).pop(module, None)


@pytest.mark.parametrize(("category", "module"), MODULES)
def test_alias(category, module):
    new = importlib.import_module(f"dip_algo.{category}.{module}")
    _forget(module)
    with pytest.warns(DeprecationWarning, match=rf"dip_algo\.{module} is deprecated and will be removed in a future version; import dip_algo\.{category}\.{module}"):
        old = importlib.import_module(f"dip_algo.{module}")
    assert old is new
    _forget(module)
    with pytest.warns(DeprecationWarning) as record:
        exec(compile(f"from dip_algo import {module} as from_import", __file__, "exec"), ns := {})
    assert ns["from_import"] is new
    assert record[0].filename == __file__  # points at the importing code, not at importlib
    _forget(module)
