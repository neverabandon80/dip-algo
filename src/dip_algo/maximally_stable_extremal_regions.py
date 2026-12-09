"""Deprecated alias of :mod:`dip_algo.edges_features.maximally_stable_extremal_regions`; removed in 0.3."""
import sys

from ._alias import warn_deprecated_alias
from .edges_features import maximally_stable_extremal_regions as _module

warn_deprecated_alias(__name__, _module.__name__)
sys.modules[__name__] = _module
