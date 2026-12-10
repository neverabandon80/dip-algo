"""Deprecated alias of :mod:`dip_algo.motion_stereo.kanade_lucas_tomasi_tracker`; it will be removed in a future version."""
import sys

from ._alias import warn_deprecated_alias
from .motion_stereo import kanade_lucas_tomasi_tracker as _module

warn_deprecated_alias(__name__, _module.__name__)
sys.modules[__name__] = _module
