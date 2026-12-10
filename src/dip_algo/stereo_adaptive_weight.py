"""Deprecated alias of :mod:`dip_algo.motion_stereo.stereo_adaptive_weight`; it will be removed in a future version."""
import sys

from ._alias import warn_deprecated_alias
from .motion_stereo import stereo_adaptive_weight as _module

warn_deprecated_alias(__name__, _module.__name__)
sys.modules[__name__] = _module
