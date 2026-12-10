"""Deprecated alias of :mod:`dip_algo.enhancement.image_enhancement_ipol`; it will be removed in a future version."""
import sys

from ._alias import warn_deprecated_alias
from .enhancement import image_enhancement_ipol as _module

warn_deprecated_alias(__name__, _module.__name__)
sys.modules[__name__] = _module
