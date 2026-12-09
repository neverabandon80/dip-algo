"""glibc ``srand``/``rand`` reproduction shared by the ports that call ``rand()``.

The reference build of the original (Linux, glibc) uses glibc's TYPE_3 additive feedback
generator (31-word state, ``random_r``); outputs of random effects match that build, not
a Windows (MSVC LCG) build. ``time()`` returns 1 in the reference harness, so
``srand(time(NULL))`` corresponds to seed 1, and a process that never calls ``srand``
behaves as ``srand(1)``.
"""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def rand_next(state, ptr):
    """glibc ``random_r`` (TYPE_3): ``*fptr += *rptr; result = *fptr >> 1``.

    ``state``: uint32[31], ``ptr``: int64[2] (front and rear indices), both advanced in
    place. Returns the next ``rand()`` value in ``[0, 2^31 - 1]``.
    """
    f = ptr[0]
    r = ptr[1]
    val = np.uint32(state[f] + state[r])
    state[f] = val
    f += 1
    r += 1
    if f >= 31:
        f = 0
    if r >= 31:
        r = 0
    ptr[0] = f
    ptr[1] = r
    return np.int64(val >> np.uint32(1))


class GlibcRand:
    """glibc ``srand``/``rand`` (TYPE_3 additive feedback generator, 31-word state).

    ``GlibcRand(seed)`` is the state after ``srand(seed)``; a fresh ``GlibcRand()`` equals
    glibc's unseeded state (``srand(1)``). The object is mutable: every :meth:`rand` call
    and every function that receives it advance the sequence. Numba kernels draw with
    ``rand_next(rng.state, rng.ptr)``.
    """

    def __init__(self, seed: int = 1):
        """Seed like ``srand(seed)`` (``seed`` is an ``unsigned int``; 0 is treated as 1)."""
        seed = int(seed) & 0xFFFFFFFF
        if seed == 0:
            seed = 1
        word = seed - (1 << 32) if seed >= 1 << 31 else seed      # int32_t word = seed
        r = [word]
        for _ in range(1, 31):
            hi = int(word / 127773)                                 # C truncating division
            lo = word - hi * 127773
            word = 16807 * lo - 2836 * hi
            if word < 0:
                word += 2147483647
            r.append(word)
        self.state = np.array([v & 0xFFFFFFFF for v in r], np.uint32)
        self.ptr = np.array([3, 0], np.int64)                       # fptr = &state[SEP_3], rptr = &state[0]
        for _ in range(310):                                        # 10 * rand_deg discarded outputs
            rand_next(self.state, self.ptr)

    def rand(self) -> int:
        """Next ``rand()`` value in ``[0, 2^31 - 1]``."""
        return int(rand_next(self.state, self.ptr))
