"""Deprecated alias of :mod:`dip_algo.edges_features.saliency_detection`; removed in 0.3."""
import sys

from ._alias import warn_deprecated_alias
from .edges_features import saliency_detection as _module

warn_deprecated_alias(__name__, _module.__name__)
sys.modules[__name__] = _module
