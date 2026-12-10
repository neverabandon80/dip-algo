"""Deprecated alias of :mod:`dip_algo.metrics.image_representation`; it will be removed in a future version."""
import sys

from ._alias import warn_deprecated_alias
from .metrics import image_representation as _module

warn_deprecated_alias(__name__, _module.__name__)
sys.modules[__name__] = _module
