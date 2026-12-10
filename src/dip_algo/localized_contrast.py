"""Deprecated alias of :mod:`dip_algo.enhancement.localized_contrast`; it will be removed in a future version."""
import sys

from ._alias import warn_deprecated_alias
from .enhancement import localized_contrast as _module

warn_deprecated_alias(__name__, _module.__name__)
sys.modules[__name__] = _module
