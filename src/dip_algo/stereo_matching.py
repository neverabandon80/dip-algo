"""Deprecated alias of :mod:`dip_algo.motion_stereo.stereo_matching`; removed in 0.3."""
import sys

from ._alias import warn_deprecated_alias
from .motion_stereo import stereo_matching as _module

warn_deprecated_alias(__name__, _module.__name__)
sys.modules[__name__] = _module
