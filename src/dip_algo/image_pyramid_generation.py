"""Deprecated alias of :mod:`dip_algo.basic.image_pyramid_generation`; it will be removed in a future version."""
import sys

from ._alias import warn_deprecated_alias
from .basic import image_pyramid_generation as _module

warn_deprecated_alias(__name__, _module.__name__)
sys.modules[__name__] = _module
