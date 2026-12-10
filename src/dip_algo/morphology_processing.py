"""Deprecated alias of :mod:`dip_algo.morphology.morphology_processing`; it will be removed in a future version."""
import sys

from ._alias import warn_deprecated_alias
from .morphology import morphology_processing as _module

warn_deprecated_alias(__name__, _module.__name__)
sys.modules[__name__] = _module
