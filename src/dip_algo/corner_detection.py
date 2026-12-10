"""Deprecated alias of :mod:`dip_algo.edges_features.corner_detection`; it will be removed in a future version."""
import sys

from ._alias import warn_deprecated_alias
from .edges_features import corner_detection as _module

warn_deprecated_alias(__name__, _module.__name__)
sys.modules[__name__] = _module
