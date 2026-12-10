"""Deprecated alias of :mod:`dip_algo.filtering.edge_preserving_smoothing`; it will be removed in a future version."""
import sys

from ._alias import warn_deprecated_alias
from .filtering import edge_preserving_smoothing as _module

warn_deprecated_alias(__name__, _module.__name__)
sys.modules[__name__] = _module
