"""Eight Gaussian convolution algorithms (port of ``ImageRepresentation``, case 23).

License note: derived from IPOL "A Survey of Gaussian Convolution Algorithms" (Pascal Getreuer),
GPL-3.0-or-later or simplified BSD.

Entry points (driver case ``IMAGE_REPRESENTATION:23`` calls all eight on the half-size image):
:func:`run_finite_impulse_response_filtering`, :func:`run_box_filtering`,
:func:`run_extended_box_filtering`, :func:`run_stacked_integral_image_filtering`,
:func:`run_alvarez_mazorra_recursive_filtering`, :func:`run_deriche_recursive_filtering`,
:func:`run_vliet_young_verbeek_recursive_filtering`, :func:`run_discrete_cosine_transform_filtering`.

API difference from the original: the original's driver first reduces the gray image to
``(W // 2, H // 2)``. That step is not part of this package; pass the already reduced image.

Conversion: the coefficients are computed in Python; each 1D filter is a Numba line kernel in
``double`` in the original's operation order (no fastmath), applied to the rows and then to the
rows of the transposed image. Only the filter orders the original uses are ported (box and
extended box K = 1, stacked integral images K = 3, Alvarez-Mazorra K = 1, Deriche and
Vliet-Young-Verbeek K = 3). The DCT uses ``numpy.fft``; its rounding differs from FFTW's in the
last bits, which the uint8 results round away unless a value ties at x.5.

Original behavior reproduced on purpose:

* Every result is stored as ``round(value) + 128`` clamped to 0..255, so gray levels of 127 and
  above are all 255.
* The FIR radius lacks the inverse error function of the published formula: with the default
  sigma 5 and tolerance 0.01 it is 1, which makes the filter a 3x3 one.
"""
from __future__ import annotations

import cmath
import math
from dataclasses import dataclass

import numpy as np
from numba import njit

from .._c import as_gray
from .._dct import dct2_2d, dct3_2d

F32 = np.float32


@dataclass
class GaussianConvolutionConfig:
    """Parameters of case 23. Only the defaults are verified against the original.

    Attributes:
        SIGMA: Standard deviation of the Gaussian (constant in each function, from code).
        TOL: Accuracy of the truncation (FIR) and of the boundary handling (recursive filters)
            (constant in each function, from code).
    """

    SIGMA: float = 5.0
    TOL: float = 1e-2


def _params(image, config):
    src = as_gray(image)
    if src.size == 0:
        raise ValueError("image must not be empty")
    cfg = config or GaussianConvolutionConfig()
    if not (cfg.SIGMA > 0 and 0 < cfg.TOL < 1):
        raise ValueError("SIGMA must be positive and TOL in (0, 1)")
    return src.astype(np.float64), float(cfg.SIGMA), float(cfg.TOL)


def _to_uchar(x: np.ndarray) -> np.ndarray:
    """``ConvertDoubleToAdd128UcharImage``."""
    return np.clip((x + 0.5).astype(np.int64) + 128, 0, 255).astype(np.uint8)


def _rows_then_columns(kernel, src, *args):
    tmp = kernel(src, *args)
    return _to_uchar(kernel(np.ascontiguousarray(tmp.T), *args).T)


@njit(cache=True)
def _ext(n, i):
    """Half-sample symmetric extension."""
    while True:
        if i < 0:
            i = -1 - i
        elif i >= n:
            i = 2 * n - 1 - i
        else:
            return i


# ------------------------------------------------------------------ FIR
@njit(cache=True)
def _k_fir(src, g):
    h, w = src.shape
    out = np.empty((h, w))
    for y in range(h):
        for x in range(w):
            acc = g[0] * src[y, x]
            for m in range(1, len(g)):
                acc += g[m] * (src[y, _ext(w, x - m)] + src[y, _ext(w, x + m)])
            out[y, x] = acc
    return out


def run_finite_impulse_response_filtering(image: np.ndarray, config: GaussianConvolutionConfig | None = None) -> np.ndarray:
    """Truncated Gaussian FIR filter (``RunFiniteImpulseResponseFiltering``).

    Args:
        image: uint8 gray image (H, W).
        config: Uses ``SIGMA`` and ``TOL``.

    Returns:
        uint8 (H, W) image (see the module notes for the offset of 128).
    """
    src, sigma, tol = _params(image, config)
    radius = math.ceil(math.sqrt(2.0) * sigma * (0.5 * tol))
    g = [1.0]
    total = 1.0
    for m in range(1, radius + 1):
        t = m / sigma
        g.append(math.exp(-0.5 * t * t))
        total += 2.0 * g[m]
    g = np.array([v / total for v in g])
    # Unlike the other filters, the original filters the columns first.
    tmp = np.ascontiguousarray(_k_fir(np.ascontiguousarray(src.T), g).T)
    return _to_uchar(_k_fir(tmp, g))


# ------------------------------------------------------------------ box filters
@njit(cache=True)
def _k_box(src, r, scale):
    h, w = src.shape
    out = np.empty((h, w))
    for y in range(h):
        acc = 0.0
        for n in range(-r, r + 1):
            acc += src[y, _ext(w, n)]
        out[y, 0] = acc * scale
        for n in range(1, w):
            acc += src[y, _ext(w, n + r)] - src[y, _ext(w, n - r - 1)]
            out[y, n] = acc * scale
    return out


def run_box_filtering(image: np.ndarray, config: GaussianConvolutionConfig | None = None) -> np.ndarray:
    """One box filter pass (``RunBoxFiltering``).

    Args:
        image: uint8 gray image (H, W).
        config: Uses ``SIGMA``.

    Returns:
        uint8 (H, W) image (see the module notes for the offset of 128).
    """
    src, sigma, _ = _params(image, config)
    r = int(0.5 * math.sqrt(12.0 * sigma * sigma + 1.0))
    return _rows_then_columns(_k_box, src, r, 1.0 / float(2 * r + 1))


@njit(cache=True)
def _k_extended_box(src, r, c1, c2):
    h, w = src.shape
    out = np.empty((h, w))
    for y in range(h):
        acc = 0.0
        for n in range(-r, r + 1):
            acc += src[y, _ext(w, n)]
        acc = c1 * (src[y, _ext(w, r + 1)] + src[y, _ext(w, -r - 1)]) + (c1 + c2) * acc
        out[y, 0] = acc
        for n in range(1, w):
            acc += (c1 * (src[y, _ext(w, n + r + 1)] - src[y, _ext(w, n - r - 2)])
                    + c2 * (src[y, _ext(w, n + r)] - src[y, _ext(w, n - r - 1)]))
            out[y, n] = acc
    return out


def run_extended_box_filtering(image: np.ndarray, config: GaussianConvolutionConfig | None = None) -> np.ndarray:
    """One extended box filter pass (``RunExtendedBoxFiltering``).

    Args:
        image: uint8 gray image (H, W).
        config: Uses ``SIGMA``.

    Returns:
        uint8 (H, W) image (see the module notes for the offset of 128).
    """
    src, sigma, _ = _params(image, config)
    r = int(0.5 * math.sqrt(12.0 * sigma * sigma + 1.0) - 0.5)
    var = sigma * sigma
    alpha = (2 * r + 1) * (r * (r + 1) - 3.0 * sigma * sigma) / (6.0 * (var - (r + 1) * (r + 1)))
    c1 = alpha / (2.0 * (alpha + r) + 1)
    c2 = (1.0 - alpha) / (2.0 * (alpha + r) + 1)
    return _rows_then_columns(_k_extended_box, src, r, c1, c2)


@njit(cache=True)
def _k_sii(src, radii, weights):
    h, w = src.shape
    pad = radii[0] + 1
    cum = np.empty(w + 2 * pad)
    out = np.empty((h, w))
    for y in range(h):
        acc = 0.0
        for n in range(-pad, w + pad):
            acc += src[y, _ext(w, n)]
            cum[n + pad] = acc
        for n in range(w):
            c = n + pad
            acc = weights[0] * (cum[c + radii[0]] - cum[c - radii[0] - 1])
            for k in range(1, len(radii)):
                acc += weights[k] * (cum[c + radii[k]] - cum[c - radii[k] - 1])
            out[y, n] = acc
    return out


def run_stacked_integral_image_filtering(image: np.ndarray, config: GaussianConvolutionConfig | None = None) -> np.ndarray:
    """Three stacked box filters of a cumulative sum (``RunStackedIntegralImageFiltering``).

    Args:
        image: uint8 gray image (H, W).
        config: Uses ``SIGMA``.

    Returns:
        uint8 (H, W) image (see the module notes for the offset of 128).
    """
    src, sigma, _ = _params(image, config)
    sigma0 = 100.0 / math.pi
    radii = [int(r0 * (sigma / sigma0) + 0.5) for r0 in (76, 46, 23)]
    weights0 = [F32(0.1618), F32(0.5502), F32(0.9495)]
    total = 0.0
    for w0, r in zip(weights0, radii):
        total += float(w0 * F32(2 * r + 1))  # C: float * long is float
    weights = np.array([float(w0) / total for w0 in weights0])
    return _rows_then_columns(_k_sii, src, np.array(radii, np.int64), weights)


# ------------------------------------------------------------------ recursive filters
@njit(cache=True)
def _k_am(src, nu, scale, num_terms):
    h, w = src.shape
    out = src * scale
    for y in range(h):
        d = out[y]
        g, acc = 1.0, d[0]
        for m in range(1, num_terms):
            g *= nu
            acc += g * d[_ext(w, -m)]
        d[0] = acc
        for i in range(1, w):
            d[i] += nu * d[i - 1]
        d[w - 1] /= 1 - nu
        for i in range(w - 1, 0, -1):
            d[i - 1] += nu * d[i]
    return out


def run_alvarez_mazorra_recursive_filtering(image: np.ndarray, config: GaussianConvolutionConfig | None = None) -> np.ndarray:
    """One Alvarez-Mazorra recursive filter pass, adjusted q (``RunAlvarezMazorraRecursiveFiltering``).

    Args:
        image: uint8 gray image (H, W).
        config: Uses ``SIGMA`` and ``TOL``.

    Returns:
        uint8 (H, W) image (see the module notes for the offset of 128).
    """
    src, sigma, tol = _params(image, config)
    q = sigma * (1.0 + (0.3165 * 1 + 0.5695) / ((1 + 0.7818) * (1 + 0.7818)))
    lam = (q * q) / 2.0
    nu = (1.0 + 2.0 * lam - math.sqrt(1.0 + 4.0 * lam)) / (2.0 * lam)
    num_terms = math.ceil(math.log((1.0 - nu) * tol) / math.log(nu))
    return _rows_then_columns(_k_am, src, nu, nu / lam, num_terms)


@njit(cache=True)
def _short(out, s, alpha):
    """``GaussianShortConvolution``: exact DCT-domain convolution of 1 to 4 samples."""
    n = len(s)
    r3, c1, c3, h2 = 1.73205080756887729353, 0.92387953251128675613, 0.38268343236508977173, 0.70710678118654752440
    if n == 1:
        out[0] = s[0]
    elif n == 2:
        f0 = 0.5 * (s[0] + s[1])
        f1 = 0.5 * (s[0] - s[1])
        f1 *= math.exp(-alpha)
        out[0] = f0 + f1
        out[1] = f0 - f1
    elif n == 3:
        f0 = (s[0] + s[1] + s[2]) / 3.0
        f1 = ((0.5 * r3) * (s[0] - s[2])) / 3.0
        f2 = (0.5 * (s[0] + s[2]) - s[1]) / 3.0
        f1 *= math.exp(-alpha)
        f2 *= math.exp(-4.0 * alpha)
        out[0] = f0 + r3 * f1 + f2
        out[1] = f0 - 2.0 * f2
        out[2] = f0 - r3 * f1 + f2
    else:
        f0 = (s[0] + s[1] + s[2] + s[3]) / 4.0
        f1 = (c1 * (s[0] - s[3]) + c3 * (s[1] - s[2])) / 4.0
        f2 = (h2 * (s[0] - s[1] + s[2] - s[3])) / 4.0
        f3 = (c3 * (s[0] - s[3]) - c1 * (s[1] - s[2])) / 4.0
        f1 *= math.exp(-alpha)
        f2 *= math.exp(-4.0 * alpha)
        f3 *= math.exp(-9.0 * alpha)
        out[0] = f0 + 2.0 * (c1 * f1 + h2 * f2 + c3 * f3)
        out[1] = f0 + 2.0 * (c3 * f1 - h2 * f2 - c1 * f3)
        out[2] = f0 + 2.0 * (-c3 * f1 - h2 * f2 + c1 * f3)
        out[3] = f0 + 2.0 * (-c1 * f1 + h2 * f2 - c3 * f3)


@njit(cache=True)
def _init_recursive(dest, s, b, p, a, total, tol, max_iter):
    """``InitRecursiveFilter`` (order 3): the first 3 outputs, ``s`` mirrored at its ends."""
    q = 3
    n_s = len(s)
    h = np.zeros(q + 1)
    for n in range(q):
        h[n] = b[n] if n <= p else 0.0
        for m in range(1, n + 1):
            h[n] -= a[m] * h[n - m]
    for m in range(q):
        dest[m] = 0.0
        for n in range(1, m + 1):
            dest[m] += h[m - n] * s[_ext(n_s, n)]
    for n in range(max_iter):
        cur = s[_ext(n_s, -n)]
        for m in range(q):
            dest[m] += h[m] * cur
        total -= abs(h[0])
        if total <= tol:
            break
        h[q] = b[n + q] if n + q <= p else 0.0
        for m in range(1, q + 1):
            h[q] -= a[m] * h[q - m]
        for m in range(q):
            h[m] = h[m + 1]


@njit(cache=True)
def _k_deriche(src, bc, ba, a, sum_c, sum_a, tol, max_iter, alpha):
    h, w = src.shape
    out = np.empty((h, w))
    yc, ya = np.empty(w), np.empty(w)
    for y in range(h):
        s = src[y]
        if w <= 4:
            _short(out[y], s, alpha)
            continue
        _init_recursive(yc, s, bc, 2, a, sum_c, tol, max_iter)
        for n in range(3, w):
            yc[n] = bc[0] * s[n] + bc[1] * s[n - 1] + bc[2] * s[n - 2] - a[1] * yc[n - 1] - a[2] * yc[n - 2] - a[3] * yc[n - 3]
        _init_recursive(ya, s[::-1].copy(), ba, 3, a, sum_a, tol, max_iter)
        for n in range(3, w):
            i = w - 1 - n
            ya[n] = ba[1] * s[i + 1] + ba[2] * s[i + 2] + ba[3] * s[i + 3] - a[1] * ya[n - 1] - a[2] * ya[n - 2] - a[3] * ya[n - 3]
        for n in range(w):
            out[y, n] = yc[n] + ya[w - 1 - n]
    return out


def _c_mul(w, z):
    return complex(w.real * z.real - w.imag * z.imag, w.real * z.imag + w.imag * z.real)


def _short_alpha(sigma):
    return (2.0 * 0.78539816339744830962 * 0.78539816339744830962) * (sigma * sigma)


def _deriche_coefficients(sigma):
    """``PreComputeFilterCoefficientsForDeriche`` (K = 3)."""
    alpha = (complex(-0.44645, 0.5105), complex(-0.44645, -0.5105), complex(1.898, 0))
    lam = (complex(1.512, 1.475), complex(1.512, -1.475), complex(1.556, 0))
    k3 = 3
    beta = []
    for v in lam:
        t = math.exp(-v.real / sigma)
        beta.append(complex(-t * math.cos(v.imag / sigma), t * math.sin(v.imag / sigma)))
    b, a = [alpha[0]] + [0j] * (k3 - 1), [1 + 0j, beta[0]] + [0j] * (k3 - 1)
    for k in range(1, k3):
        b[k] = _c_mul(beta[k], b[k - 1])
        for j in range(k - 1, 0, -1):
            b[j] = b[j] + _c_mul(beta[k], b[j - 1])
        for j in range(k + 1):
            b[j] = b[j] + _c_mul(alpha[k], a[j])
        a[k + 1] = _c_mul(beta[k], a[k])
        for j in range(k, 0, -1):
            a[j] = a[j] + _c_mul(beta[k], a[j - 1])
    denom = sigma * 2.50662827463100050241576528481104525
    bc = [v.real / denom for v in b]
    ar = [0.0] + [v.real for v in a[1:]]  # a[0] is never used
    ba = [0.0] + [bc[k] - ar[k] * bc[0] for k in range(1, k3)] + [-ar[k3] * bc[0]]
    den = 1.0
    for k in range(1, k3 + 1):
        den += ar[k]
    sum_c = sum_a = 0.0
    for v in bc:
        sum_c += v
    for v in ba[1:]:
        sum_a += v
    return np.array(bc), np.array(ba), np.array(ar), sum_c / den, sum_a / den


def run_deriche_recursive_filtering(image: np.ndarray, config: GaussianConvolutionConfig | None = None) -> np.ndarray:
    """Deriche recursive filter of order 3 (``RunDericheRecursiveFiltering``).

    Args:
        image: uint8 gray image (H, W).
        config: Uses ``SIGMA`` and ``TOL``.

    Returns:
        uint8 (H, W) image (see the module notes for the offset of 128).
    """
    src, sigma, tol = _params(image, config)
    return _rows_then_columns(_k_deriche, src, *_deriche_coefficients(sigma), tol, math.ceil(10 * sigma), _short_alpha(sigma))


@njit(cache=True)
def _k_vyv(src, f, mat, tol, max_iter, alpha):
    h, w = src.shape
    out = np.empty((h, w))
    q = np.empty(3)
    for y in range(h):
        s, d = src[y], out[y]
        if w <= 4:
            _short(d, s, alpha)
            continue
        _init_recursive(d, s, f, 0, f, 1.0, tol, max_iter)
        for i in range(3, w):
            d[i] = f[0] * s[i] - f[1] * d[i - 1] - f[2] * d[i - 2] - f[3] * d[i - 3]
        for m in range(3):
            q[m] = d[w - 3 + m]
        for m in range(3):
            acc = 0.0
            for n in range(3):
                acc += mat[m + 3 * n] * q[n]
            d[w - 3 + m] = acc
        for i in range(w - 4, -1, -1):
            d[i] = f[0] * d[i] - f[1] * d[i + 1] - f[2] * d[i + 2] - f[3] * d[i + 3]
    return out


def _c_mag(z):
    re, im = abs(z.real), abs(z.imag)
    if re >= im:
        ratio = im / re
        return re * math.sqrt(1.0 + ratio * ratio)
    ratio = re / im
    return im * math.sqrt(1.0 + ratio * ratio)


def _c_real_pow(z, x):
    mag, arg = math.pow(_c_mag(z), x), cmath.phase(z) * x
    return complex(mag * math.cos(arg), mag * math.sin(arg))


def _c_div(w, z):
    if abs(z.real) >= abs(z.imag):
        ratio = z.imag / z.real
        den = z.real + z.imag * ratio
        return complex((w.real + w.imag * ratio) / den, (w.imag - w.real * ratio) / den)
    ratio = z.real / z.imag
    den = z.real * ratio + z.imag
    return complex((w.real * ratio + w.imag) / den, (w.imag * ratio - w.real) / den)


def _invert_matrix(a, n):
    """``InvertMatrix``: Householder QR of the column-major ``n`` x ``n`` list ``a`` (overwritten)."""
    c, d = [0.0] * n, [0.0] * n
    for k in range(n - 1):
        ck = n * k
        scale = max(abs(a[ck + i]) for i in range(k, n))
        for i in range(k, n):
            a[ck + i] /= scale
        s = 0.0
        for i in range(k, n):
            s += a[ck + i] * a[ck + i]
        t = math.sqrt(s) if a[ck + k] >= 0.0 else -math.sqrt(s)
        a[ck + k] += t
        c[k] = t * a[ck + k]
        d[k] = -scale * t
        for j in range(k + 1, n):
            s = 0.0
            for i in range(k, n):
                s += a[ck + i] * a[n * j + i]
            s /= c[k]
            for i in range(k, n):
                a[n * j + i] -= s * a[ck + i]
    d[n - 1] = a[n * n - 1]
    inv = [0.0] * (n * n)
    for k in range(n):
        o = n * k
        for i in range(n):
            inv[o + i] = -a[k] * a[i] / c[0]
        inv[o + k] += 1.0
        for j in range(1, n - 1):
            s = 0.0
            for i in range(j, n):
                s += a[n * j + i] * inv[o + i]
            s /= c[j]
            for i in range(j, n):
                inv[o + i] -= s * a[n * j + i]
        inv[o + n - 1] /= d[n - 1]
        for i in range(n - 2, -1, -1):
            s = 0.0
            for j in range(i + 1, n):
                s += a[n * j + i] * inv[o + j]
            inv[o + i] = (inv[o + i] - s) / d[i]
    return inv


def _vyv_coefficients(sigma):
    """``PreComputeFilterCoefficientsForVYV`` (K = 3)."""
    poles0 = (complex(1.4165, 1.00829), complex(1.4165, -1.00829), complex(1.86543, 0))
    k3 = 3
    q = sigma / 2
    for _ in range(6):
        var = dvar = 0j
        for p in poles0:
            z = _c_real_pow(p, 1 / q)
            den = complex(z.real - 1, z.imag)
            var = var + _c_div(z, _c_mul(den, den))
            log_z = complex(math.log(_c_mag(z)), cmath.phase(z))
            num = _c_mul(_c_mul(z, log_z), complex(z.real + 1, z.imag))
            dvar = dvar + _c_div(num, _c_real_pow(den, 3))
        q -= (2 * var.real - sigma * sigma) / ((2 / q) * dvar.real)
    poles = [_c_real_pow(p, 1 / q) for p in poles0]
    den = [poles[0], complex(-1, 0)] + [0j] * (k3 - 1)
    for k in range(1, k3):
        den[k + 1] = complex(-den[k].real, -den[k].imag)
        for j in range(k, 0, -1):
            den[j] = _c_mul(den[j], poles[k]) - den[j - 1]
        den[0] = _c_mul(den[0], poles[k])
    f = [1.0] + [_c_div(den[k], den[0]).real for k in range(1, k3 + 1)]
    for k in range(1, k3 + 1):
        f[0] += f[k]
    a = [0.0] * (k3 * k3)
    for i in range(k3):
        a[i + k3 * i] = 1.0
        for j in range(1, k3 + 1):
            a[i + k3 * _ext(k3, i + j)] += f[j]
    mat = [v * f[0] for v in _invert_matrix(a, k3)]
    return np.array(f), np.array(mat)


def run_vliet_young_verbeek_recursive_filtering(image: np.ndarray, config: GaussianConvolutionConfig | None = None) -> np.ndarray:
    """Vliet-Young-Verbeek recursive filter of order 3 (``RunVlietYoungVerbeekRecursiveFiltering``).

    Args:
        image: uint8 gray image (H, W).
        config: Uses ``SIGMA`` and ``TOL``.

    Returns:
        uint8 (H, W) image (see the module notes for the offset of 128).
    """
    src, sigma, tol = _params(image, config)
    return _rows_then_columns(_k_vyv, src, *_vyv_coefficients(sigma), tol, int(10 * sigma), _short_alpha(sigma))


# ------------------------------------------------------------------ DCT
def run_discrete_cosine_transform_filtering(image: np.ndarray, config: GaussianConvolutionConfig | None = None) -> np.ndarray:
    """Gaussian convolution in the DCT domain (``RunDiscreteCosineTransformFiltering``).

    Args:
        image: uint8 gray image (H, W).
        config: Uses ``SIGMA``.

    Returns:
        uint8 (H, W) image (see the module notes for the offset of 128).
    """
    src, sigma, _ = _params(image, config)
    h, w = src.shape
    tx, ty = (sigma * math.pi) / w, (sigma * math.pi) / h
    x, y = np.arange(w), np.arange(h)
    weight = np.exp(-(tx * tx / 2) * x * x - ((ty * ty / 2) * y * y)[:, None]) / (4.0 * w * h)
    return _to_uchar(dct3_2d(dct2_2d(src) * weight))
