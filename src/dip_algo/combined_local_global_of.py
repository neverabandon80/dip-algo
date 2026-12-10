"""Deprecated alias of :mod:`dip_algo.motion_stereo.combined_local_global_of`; it will be removed in a future version."""
import sys

from ._alias import warn_deprecated_alias
from .motion_stereo import combined_local_global_of as _module

warn_deprecated_alias(__name__, _module.__name__)
sys.modules[__name__] = _module
