"""Deprecated alias of :mod:`dip_algo.filtering.image_blurring`; it will be removed in a future version."""
import sys

from ._alias import warn_deprecated_alias
from .filtering import image_blurring as _module

warn_deprecated_alias(__name__, _module.__name__)
sys.modules[__name__] = _module
