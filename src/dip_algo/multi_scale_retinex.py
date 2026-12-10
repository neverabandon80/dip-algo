"""Deprecated alias of :mod:`dip_algo.enhancement.multi_scale_retinex`; it will be removed in a future version."""
import sys

from ._alias import warn_deprecated_alias
from .enhancement import multi_scale_retinex as _module

warn_deprecated_alias(__name__, _module.__name__)
sys.modules[__name__] = _module
