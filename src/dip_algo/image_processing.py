"""Deprecated alias of :mod:`dip_algo.basic.image_processing`; removed in 0.3."""
import sys

from ._alias import warn_deprecated_alias
from .basic import image_processing as _module

warn_deprecated_alias(__name__, _module.__name__)
sys.modules[__name__] = _module
