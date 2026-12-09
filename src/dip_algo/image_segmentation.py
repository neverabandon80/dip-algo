"""Deprecated alias of :mod:`dip_algo.segmentation.image_segmentation`; removed in 0.3."""
import sys

from ._alias import warn_deprecated_alias
from .segmentation import image_segmentation as _module

warn_deprecated_alias(__name__, _module.__name__)
sys.modules[__name__] = _module
