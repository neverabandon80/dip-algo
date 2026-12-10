"""Deprecated alias of :mod:`dip_algo.edges_features.local_binary_pattern`; it will be removed in a future version."""
import sys

from ._alias import warn_deprecated_alias
from .edges_features import local_binary_pattern as _module

warn_deprecated_alias(__name__, _module.__name__)
sys.modules[__name__] = _module
