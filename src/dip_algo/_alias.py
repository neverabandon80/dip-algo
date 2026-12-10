"""Warning of the deprecated 0.1 import paths ``dip_algo.<module>`` (will be removed in a future version)."""
import importlib
import os
import warnings

# Import-machinery frames are skipped so that the warning points at the importing code
# (DeprecationWarning is shown by default only there, e.g. in __main__).
_SKIP = ("<frozen importlib", os.path.dirname(importlib.__file__))


def warn_deprecated_alias(old: str, new: str) -> None:
    warnings.warn(f"{old} is deprecated and will be removed in a future version; import {new}", DeprecationWarning, stacklevel=3,
                  skip_file_prefixes=_SKIP)
