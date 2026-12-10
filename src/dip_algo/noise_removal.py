"""Deprecated alias of :mod:`dip_algo.filtering.noise_removal`; it will be removed in a future version."""
import sys

from ._alias import warn_deprecated_alias
from .filtering import noise_removal as _module

warn_deprecated_alias(__name__, _module.__name__)
sys.modules[__name__] = _module
