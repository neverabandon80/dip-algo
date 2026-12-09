import os

# Same thread settings as the C++ reference measurements (see docs/verification.md).
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import cv2  # noqa: E402

cv2.setNumThreads(1)
