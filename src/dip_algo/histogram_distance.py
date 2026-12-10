"""Deprecated alias of :mod:`dip_algo.metrics.histogram_distance`; it will be removed in a future version."""
import sys

from ._alias import warn_deprecated_alias
from .metrics import histogram_distance as _module

warn_deprecated_alias(__name__, _module.__name__)
sys.modules[__name__] = _module
