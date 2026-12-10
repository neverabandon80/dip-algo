"""Deprecated alias of :mod:`dip_algo.segmentation.image_segmentation`; it will be removed in a future version."""
import sys

from ._alias import warn_deprecated_alias
from .segmentation import image_segmentation as _module

warn_deprecated_alias(__name__, _module.__name__)
sys.modules[__name__] = _module
