"""Variational optical flow, Bruhn et al. multigrid solver (port of ``VariationalOF`` + ``VarFlow``).

License note: derived from VarFlow (http://sourceforge.net/projects/varflow), BSD License.

The original (``VarFlow`` from varflow.sourceforge.net, wrapped by ``VariationalOF``)
computes a dense flow field (U, V) between two gray images with the combined
local-global (CLG) model, solved by Gauss-Seidel relaxation inside a full multigrid
cycle, then draws two display images: an arrow field ("Motion") and an HSV color
coding of the flow ("Color") with a color-wheel legend.

Conversion:

* Every OpenCV C call of the original is the matching cv2 call with the semantics of the
  harness C-API wrappers: ``cvSmooth``/``cvFilter2D`` use ``BORDER_REPLICATE``,
  ``cvResize`` passes the dst size *and* the ratios ``fx = dst.cols / src.cols``,
  ``fy = dst.rows / src.rows``. Calls that work in place in the original
  (``cvSmooth(a, a)``, ``cvAdd(u, e, u)``, ``cvAddWeighted(.., e, .., e)``) are made in
  place with ``dst=``, so OpenCV takes the same code path.
* The Gauss-Seidel relaxation, the residual and the per-pixel drawing math are Numba
  loops in C ``float`` (float32) precision with the original operation order.
* Line and circle drawing use ``cv2.line``/``cv2.circle`` with the original arguments.

Quirks of the original reproduced on purpose (see the comments in the code):

* The coarse-grid right-hand side (J13/J23) of every recursive level is the residual
  buffer of that level itself, so ``CalculateResidual`` and the prolongation overwrite
  the right-hand side while it is still used. The port keeps the same buffer aliasing.
* The legend (51x51 color wheel at (3, 3)) is copied without bounds checks; images
  smaller than 54x54 make the original write outside the image, so they are rejected.
"""
from __future__ import annotations

import math
import warnings

import cv2
import numpy as np
from numba import njit

from .._c import as_gray

F32 = np.float32
F64 = np.float64

# VariationalOFConfig.h (a constant, not a tunable parameter).
PI_FOR_VAR_OF = 3.14159265358979323846

# Spatial derivative masks of the VarFlow constructor (float literals stored as float).
_MASK_X = np.array([[0.08333, -0.66666, 0, 0.66666, -0.08333]], np.float32)
_MASK_Y = np.array([[-0.08333], [0.66666], [0], [-0.66666], [0.08333]], np.float32)

# Legend geometry used by DrawColorField: DrawLegendHSV(imgColor, 25, 28, 28).
_LEGEND_RADIUS, _LEGEND_CX, _LEGEND_CY = 25, 28, 28
_MIN_SIZE = _LEGEND_CY + _LEGEND_RADIUS + 1


# --------------------------------------------------------------------------- helpers
def _resize(src: np.ndarray, dst: np.ndarray) -> None:
    """``cvResize(src, dst, CV_INTER_LINEAR)`` exactly as the C-API wrapper calls it."""
    h, w = dst.shape
    dst[...] = cv2.resize(src, (w, h), fx=w / src.shape[1], fy=h / src.shape[0],
                          interpolation=cv2.INTER_LINEAR)


def _smooth_inplace(img: np.ndarray, sigma: float) -> None:
    """``cvSmooth(img, img, CV_GAUSSIAN, 0, 0, sigma, 0)`` (in place, replicated border)."""
    cv2.GaussianBlur(img, (0, 0), sigma, dst=img, sigmaY=0, borderType=cv2.BORDER_REPLICATE)


def _level_size(n: int, level: int) -> int:
    """``(int)floor(n / pow(2.0f, (float)level))`` computed in float like the original."""
    return int(math.floor(F32(n) / F32(2.0 ** level)))


@njit(cache=True)
def _floor_log2f(n):
    """``(int)floor(log((float)n) / log(2.0f))`` (logf, float division)."""
    return int(math.floor(math.log(F32(n)) / math.log(F32(2.0))))


# --------------------------------------------------------------------------- Gauss-Seidel kernels
@njit(cache=True, inline="always")
def _neighbor_sum(u, x, y):
    """Sum of the existing 4-neighbors (top, bottom, left, right order) and their count."""
    hgt, w = u.shape
    s = F32(0.0)
    n = 0
    if y - 1 > -1:
        s += u[y - 1, x]
        n += 1
    if y + 1 < hgt:
        s += u[y + 1, x]
        n += 1
    if x - 1 > -1:
        s += u[y, x - 1]
        n += 1
    if x + 1 < w:
        s += u[y, x + 1]
        n += 1
    return s, n


@njit(cache=True, inline="always")
def _gs_border(u, v, fxfx, fxfy, fxft, fyfy, fyft, hha, x, y):
    """Two ``GaussSeidelStep`` calls at (x, y): u first (with the old v), then v (new u)."""
    s, n = _neighbor_sum(u, x, y)
    s = s - hha * (fxfy[y, x] * v[y, x] + fxft[y, x])
    u[y, x] = s / (F32(n) + hha * fxfx[y, x])
    s, n = _neighbor_sum(v, x, y)
    s = s - hha * (fxfy[y, x] * u[y, x] + fyft[y, x])
    v[y, x] = s / (F32(n) + hha * fyfy[y, x])


@njit(cache=True)
def _gs_iteration(u, v, fxfx, fxfy, fxft, fyfy, fyft, h, alpha, num_iter):
    """``GaussSeidelIteration``: in-place lexicographic Gauss-Seidel sweeps on (u, v)."""
    hgt, w = u.shape
    hha = h * h / alpha
    for _ in range(num_iter):
        for y in range(hgt):
            if 0 < y < hgt - 1 and w > 1:
                _gs_border(u, v, fxfx, fxfy, fxft, fyfy, fyft, hha, 0, y)
                for x in range(1, w - 1):
                    # Interior pixel: same as _gs_border with 4 neighbors, written out
                    # here because a helper call was ~5x slower in Numba.
                    s = (((F32(0.0) + u[y - 1, x]) + u[y + 1, x]) + u[y, x - 1]) + u[y, x + 1]
                    s = s - hha * (fxfy[y, x] * v[y, x] + fxft[y, x])
                    u[y, x] = s / (F32(4.0) + hha * fxfx[y, x])
                    s = (((F32(0.0) + v[y - 1, x]) + v[y + 1, x]) + v[y, x - 1]) + v[y, x + 1]
                    s = s - hha * (fxfy[y, x] * u[y, x] + fyft[y, x])
                    v[y, x] = s / (F32(4.0) + hha * fyfy[y, x])
                _gs_border(u, v, fxfx, fxfy, fxft, fyfy, fyft, hha, w - 1, y)
            else:
                for x in range(w):
                    _gs_border(u, v, fxfx, fxfy, fxft, fyfy, fyft, hha, x, y)


@njit(cache=True, inline="always")
def _res_border(u, v, fxfx, fxfy, fyfy, ures, vres, ih2, ia, x, y):
    """Two ``ResidualPartStep`` calls at (x, y) (u part, then v part)."""
    cu = u[y, x]
    s, n = _neighbor_sum(u, x, y)
    r = F32(n) * cu - s
    r *= ih2
    r -= ia * (fxfx[y, x] * cu + fxfy[y, x] * v[y, x])
    ures[y, x] = r
    cv = v[y, x]
    s, n = _neighbor_sum(v, x, y)
    r = F32(n) * cv - s
    r *= ih2
    r -= ia * (fyfy[y, x] * cv + fxfy[y, x] * u[y, x])
    vres[y, x] = r


@njit(cache=True)
def _residual_part(u, v, fxfx, fxfy, fyfy, ures, vres, h, alpha):
    """``ResidualPartStep`` over the image: A^h * x_tilde^h (u and v parts)."""
    hgt, w = u.shape
    ih2 = F32(1.0) / (h * h)
    ia = F32(1.0) / alpha
    for y in range(hgt):
        if 0 < y < hgt - 1 and w > 1:
            _res_border(u, v, fxfx, fxfy, fyfy, ures, vres, ih2, ia, 0, y)
            for x in range(1, w - 1):
                # Interior pixel: same as _res_border with 4 neighbors, written out.
                cu = u[y, x]
                s = (((F32(0.0) + u[y - 1, x]) + u[y + 1, x]) + u[y, x - 1]) + u[y, x + 1]
                r = F32(4.0) * cu - s
                r *= ih2
                r -= ia * (fxfx[y, x] * cu + fxfy[y, x] * v[y, x])
                ures[y, x] = r
                cv = v[y, x]
                s = (((F32(0.0) + v[y - 1, x]) + v[y + 1, x]) + v[y, x - 1]) + v[y, x + 1]
                r = F32(4.0) * cv - s
                r *= ih2
                r -= ia * (fyfy[y, x] * cv + fxfy[y, x] * u[y, x])
                vres[y, x] = r
            _res_border(u, v, fxfx, fxfy, fyfy, ures, vres, ih2, ia, w - 1, y)
        else:
            for x in range(w):
                _res_border(u, v, fxfx, fxfy, fyfy, ures, vres, ih2, ia, x, y)


# --------------------------------------------------------------------------- VarFlow
class _VarFlow:
    """Mirror of the ``VarFlow`` class (constructor state + multigrid solver)."""

    def __init__(self, width_in, height_in, max_level, start_level, n1, n2, rho, alpha, sigma):
        if max_level < start_level:
            max_level = start_level
            warnings.warn(f"input max_level < start_level, correcting (new value = {max_level})")
        width = _level_size(width_in, start_level)
        height = _level_size(height_in, start_level)
        if width < 1 or height < 1:
            if width < 1:
                start_level = _floor_log2f(width_in)
                width, height = _level_size(width_in, start_level), _level_size(height_in, start_level)
            if height < 1:
                start_level = _floor_log2f(height_in)
                width, height = _level_size(width_in, start_level), _level_size(height_in, start_level)
            max_level = start_level
            warnings.warn(f"start_level too large, correcting start_level and max_level (new value = {start_level})")
        width_end = _level_size(width_in, max_level)
        height_end = _level_size(height_in, max_level)
        if width_end < 1 or height_end < 1:
            # Same sequence as the original: height_end is re-evaluated only in the
            # width branch; the height branch overrides max_level unconditionally.
            if width_end < 1:
                max_level = _floor_log2f(width_in)
                height_end = _level_size(height_in, max_level)
            if height_end < 1:
                max_level = _floor_log2f(height_in)
            warnings.warn(f"max_level too large, correcting (new value = {max_level})")

        self.max_level, self.start_level = max_level, start_level
        self.n1, self.n2 = n1, n2
        self.rho, self.alpha, self.sigma = F32(rho), F32(alpha), F32(sigma)
        self.width, self.height = width, height
        nlev = max_level - start_level + 1

        def zeros(i):
            return np.zeros((_level_size(height, i), _level_size(width, i)), np.float32)

        self.fxfx = [zeros(i) for i in range(nlev)]
        self.fxfy = [zeros(i) for i in range(nlev)]
        self.fxft = [zeros(i) for i in range(nlev)]
        self.fyfy = [zeros(i) for i in range(nlev)]
        self.fyft = [zeros(i) for i in range(nlev)]
        self.u = [zeros(i) for i in range(nlev)]
        self.v = [zeros(i) for i in range(nlev)]
        self.ures = [zeros(i) for i in range(nlev)]
        self.vres = [zeros(i) for i in range(nlev)]

    def _iterate(self, lv, h, num_iter, j13, j23):
        _gs_iteration(self.u[lv], self.v[lv], self.fxfx[lv], self.fxfy[lv], j13[lv],
                      self.fyfy[lv], j23[lv], F32(h), self.alpha, num_iter)

    def _residual(self, lv, h, j13, j23):
        ures, vres = self.ures[lv], self.vres[lv]
        _residual_part(self.u[lv], self.v[lv], self.fxfx[lv], self.fxfy[lv], self.fyfy[lv],
                       ures, vres, F32(h), self.alpha)
        # Full residual. Below the top level j13/j23 ARE ures/vres (original aliasing).
        ia = float(F32(1.0) / self.alpha)
        cv2.addWeighted(j13[lv], ia, ures, -1.0, 0.0, dst=ures, dtype=cv2.CV_32F)
        cv2.addWeighted(j23[lv], ia, vres, -1.0, 0.0, dst=vres, dtype=cv2.CV_32F)

    def _v_cycle_half(self, lv, max_lv, h, j13, j23):
        """Residual -> restrict -> recurse -> prolong -> correct (one coarse-grid correction)."""
        self._residual(lv, h, j13, j23)
        _resize(self.ures[lv], self.ures[lv + 1])
        _resize(self.vres[lv], self.vres[lv + 1])
        self.u[lv + 1][...] = 0
        self.v[lv + 1][...] = 0
        # The residual buffers become the right-hand side of the coarser level, h doubles.
        self._recursive(lv + 1, max_lv, F32(2) * h, self.ures, self.vres)
        # Prolongation writes the error into the residual buffer of this level, which is
        # also this level's right-hand side when lv is not the top level (original quirk).
        _resize(self.u[lv + 1], self.ures[lv])
        _resize(self.v[lv + 1], self.vres[lv])
        cv2.add(self.u[lv], self.ures[lv], dst=self.u[lv], dtype=cv2.CV_32F)
        cv2.add(self.v[lv], self.vres[lv], dst=self.v[lv], dtype=cv2.CV_32F)

    def _recursive(self, lv, max_lv, h, j13, j23):
        """``GaussSeidelRecursive``: two V-cycles below ``lv``, plain relaxation at the bottom."""
        if lv == max_lv:
            self._iterate(lv, h, self.n1, j13, j23)
            return
        self._iterate(lv, h, self.n1, j13, j23)
        self._v_cycle_half(lv, max_lv, h, j13, j23)
        self._iterate(lv, h, self.n1 + self.n2, j13, j23)
        self._v_cycle_half(lv, max_lv, h, j13, j23)
        self._iterate(lv, h, self.n2, j13, j23)

    def calculate_flow(self, img_a, img_b, width_in, height_in):
        """``CalculateFlow(imgA, imgB, imgU, imgV, saved_data=false)``."""
        a_small = np.zeros((self.height, self.width), np.uint8)
        b_small = np.zeros((self.height, self.width), np.uint8)
        _resize(img_a, a_small)
        _resize(img_b, b_small)
        a_f = a_small.astype(np.float32)  # cvConvert: exact for uint8 -> float
        b_f = b_small.astype(np.float32)
        _smooth_inplace(a_f, float(self.sigma))
        _smooth_inplace(b_f, float(self.sigma))

        fx = cv2.filter2D(a_f, cv2.CV_32F, _MASK_X, anchor=(-1, -1), delta=0,
                          borderType=cv2.BORDER_REPLICATE)
        fy = cv2.filter2D(a_f, cv2.CV_32F, _MASK_Y, anchor=(-1, -1), delta=0,
                          borderType=cv2.BORDER_REPLICATE)
        ft = cv2.subtract(b_f, a_f, dtype=cv2.CV_32F)

        self.fxfx[0][...] = cv2.multiply(fx, fx, scale=1.0, dtype=cv2.CV_32F)
        self.fxfy[0][...] = cv2.multiply(fx, fy, scale=1.0, dtype=cv2.CV_32F)
        self.fxft[0][...] = cv2.multiply(fx, ft, scale=1.0, dtype=cv2.CV_32F)
        self.fyfy[0][...] = cv2.multiply(fy, fy, scale=1.0, dtype=cv2.CV_32F)
        self.fyft[0][...] = cv2.multiply(fy, ft, scale=1.0, dtype=cv2.CV_32F)
        rho = float(self.rho)  # float member passed as double (2.8f, not 2.8)
        for arr in (self.fxfx[0], self.fxfy[0], self.fxft[0], self.fyfy[0], self.fyft[0]):
            _smooth_inplace(arr, rho)

        top = self.max_level - self.start_level
        for i in range(1, top + 1):
            for lst in (self.fxfx, self.fxfy, self.fxft, self.fyfy, self.fyft):
                _resize(lst[i - 1], lst[i])

        k = top
        while True:
            self._recursive(k, top, F32(2.0 ** k), self.fxft, self.fyft)
            if k > 0:
                _resize(self.u[k], self.u[k - 1])
                _resize(self.v[k], self.v[k - 1])
                k -= 1
            else:
                break

        u = np.zeros((height_in, width_in), np.float32)
        v = np.zeros((height_in, width_in), np.float32)
        _resize(self.u[0], u)
        _resize(self.v[0], v)
        if self.start_level > 0:
            # cvScale by 2^start_level: multiplication by a power of two is exact.
            s = F32(2.0 ** self.start_level)
            u *= s
            v *= s
        return u, v


def calculate_flow(
    img_a: np.ndarray,
    img_b: np.ndarray,
    max_level: int = 4,
    start_level: int = 0,
    n1: int = 2,
    n2: int = 2,
    rho: float = 2.8,
    alpha: float = 1400.0,
    sigma: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Dense optical flow from ``img_a`` to ``img_b`` (``VarFlow`` constructor + ``CalculateFlow``).

    The images are resized to level ``start_level`` and smoothed with ``sigma``; the
    structure tensor entries are smoothed with ``rho`` and the CLG equations are solved by
    Gauss-Seidel relaxation in a full multigrid cycle from level ``max_level`` (coarsest,
    size / 2**max_level) up to ``start_level``. Out-of-range levels are corrected like the
    original (with a warning). Only the ``saved_data=false`` mode used by the driver is
    ported. Defaults are the values hard-coded in ``RunVariationalOpticalFlow``.

    Args:
        img_a: First uint8 gray image (H, W); defines the flow field size.
        img_b: Second uint8 gray image (resized to the size of ``img_a`` if different).
        max_level: Coarsest multigrid level.
        start_level: Finest multigrid level (0 = full resolution).
        n1: Pre-smoothing Gauss-Seidel iterations.
        n2: Post-smoothing Gauss-Seidel iterations.
        rho: Gaussian sigma of the structure-tensor smoothing (stored as float32).
        alpha: Regularization weight (stored as float32).
        sigma: Gaussian sigma of the input pre-smoothing (stored as float32).

    Returns:
        (u, v): float32 (H, W) horizontal and vertical displacement fields.
    """
    a = as_gray(img_a, "img_a")
    b = as_gray(img_b, "img_b")
    hgt, w = a.shape
    vf = _VarFlow(w, hgt, max_level, start_level, n1, n2, rho, alpha, sigma)
    return vf.calculate_flow(a, b, w, hgt)


# --------------------------------------------------------------------------- drawing
@njit(cache=True, inline="always")
def _to_uchar(v):
    """C float -> unsigned char (truncation, low byte; NaN -> 0 as cvttss2si gives INT_MIN)."""
    if v != v:
        return np.uint8(0)
    return np.uint8(np.int64(v) & 0xFF)


@njit(cache=True, inline="always")
def _hsv2rgb(h, s, v):
    """``ConvertHSV2RGB`` in float32; returns (r, g, b) as uint8."""
    if h > F32(360.0):
        h = h - F32(360.0)
    c = v * s
    hp = h / F32(60.0)
    q = hp / F32(2.0)
    qi = np.int64(q) if q == q else np.int64(-2147483648)
    hpmod2 = hp - F32(qi) * F32(2.0)
    x = c * (F32(1.0) - abs(hpmod2 - F32(1.0)))
    m = v - c
    z = F32(0.0)
    if F32(0.0) <= hp and hp < F32(1.0):
        r1, g1, b1 = c, x, z
    elif F32(1.0) <= hp and hp < F32(2.0):
        r1, g1, b1 = x, c, z
    elif F32(2.0) <= hp and hp < F32(3.0):
        r1, g1, b1 = z, c, x
    elif F32(3.0) <= hp and hp < F32(4.0):
        r1, g1, b1 = z, x, c
    elif F32(4.0) <= hp and hp < F32(5.0):
        r1, g1, b1 = x, z, c
    else:
        r1, g1, b1 = c, z, x
    return (_to_uchar(F32(255.0) * (r1 + m)), _to_uchar(F32(255.0) * (g1 + m)),
            _to_uchar(F32(255.0) * (b1 + m)))


@njit(cache=True)
def _color_field(u, v):
    """HSV coding of the flow (``DrawColorField`` without the legend), BGR uint8."""
    hgt, w = u.shape
    hh = np.empty((hgt, w), np.float32)
    ss = np.empty((hgt, w), np.float32)
    max_s = F32(0.0)
    for y in range(hgt):
        for x in range(w):
            dx = u[y, x]
            dy = v[y, x]
            angle = math.atan2(dy, dx)  # atan2f
            if angle < 0:
                angle = F32(F64(angle) + 2 * PI_FOR_VAR_OF)
            hh[y, x] = F32(F64(angle * F32(180.0)) / PI_FOR_VAR_OF)
            ss[y, x] = math.sqrt(dx * dx + dy * dy)
            if ss[y, x] > max_s:
                max_s = ss[y, x]
    out = np.empty((hgt, w, 3), np.uint8)
    vv = F32(0.9)
    for y in range(hgt):
        for x in range(w):
            r, g, b = _hsv2rgb(hh[y, x], ss[y, x] / max_s, vv)
            out[y, x, 0] = b
            out[y, x, 1] = g
            out[y, x, 2] = r
    return out


@njit(cache=True)
def _legend(radius):
    """Color wheel of ``DrawLegendHSV`` (square (2r+1)^2 BGR image)."""
    n = radius * 2 + 1
    out = np.empty((n, n, 3), np.uint8)
    legend_max_s = F32(radius) * math.sqrt(F32(2.0))
    vv = F32(0.9)
    for y in range(n):
        for x in range(n):
            dx = x - radius
            dy = -(y - radius)
            angle = math.atan2(F32(dy), F32(dx))
            if angle < 0:
                angle = F32(F64(angle) + 2 * PI_FOR_VAR_OF)
            h = F32(F64(angle * F32(180.0)) / PI_FOR_VAR_OF)
            s = math.sqrt(F32(dx * dx + dy * dy)) / legend_max_s
            r, g, b = _hsv2rgb(h, s, vv)
            out[y, x, 0] = b
            out[y, x, 1] = g
            out[y, x, 2] = r
    return out


@njit(cache=True)
def _motion_lines(u, v, x_space, y_space, cutoff, multiplier):
    """Endpoints of the arrows of ``DrawMotionField``: rows (x0, y0, x1, y1), 3 per arrow."""
    hgt, w = u.shape
    out = np.empty(((hgt // y_space + 1) * (w // x_space + 1) * 3, 4), np.int64)
    n = 0
    mul = F32(multiplier)
    for y in range(y_space, hgt, y_space):
        for x in range(x_space, w, x_space):
            dx = u[y, x]
            dy = -v[y, x]
            angle = math.atan2(dy, dx)  # atan2f
            hyp = math.sqrt(dx * dx + dy * dy)  # sqrtf
            if hyp > cutoff:
                # cvRound(float): round half to even; cosf/sinf on the float angle
                x1 = x + int(np.rint(mul * hyp * math.cos(angle)))
                y1 = y + int(np.rint(mul * hyp * math.sin(angle)))
                out[n, 0], out[n, 1], out[n, 2], out[n, 3] = x, y, x1, y1
                n += 1
                # arrow head: double precision (angle - PI + PI/4)
                a1 = F64(angle) - PI_FOR_VAR_OF + PI_FOR_VAR_OF / 4
                out[n, 0] = x1 + int(np.rint(3 * math.cos(a1)))
                out[n, 1] = y1 + int(np.rint(3 * math.sin(a1)))
                out[n, 2], out[n, 3] = x1, y1
                n += 1
                a2 = F64(angle) - PI_FOR_VAR_OF - PI_FOR_VAR_OF / 4
                out[n, 0] = x1 + int(np.rint(3 * math.cos(a2)))
                out[n, 1] = y1 + int(np.rint(3 * math.sin(a2)))
                out[n, 2], out[n, 3] = x1, y1
                n += 1
    return out[:n]


def _as_flow(u, v):
    u = np.ascontiguousarray(u)
    v = np.ascontiguousarray(v)
    for name, f in (("u", u), ("v", v)):
        if f.dtype != np.float32 or f.ndim != 2:
            raise ValueError(f"{name} must be a float32 array of shape (H, W), got {f.dtype} {f.shape}")
    if u.shape != v.shape:
        raise ValueError(f"u and v must have the same shape, got {u.shape} and {v.shape}")
    return u, v


def draw_motion_field(
    u: np.ndarray,
    v: np.ndarray,
    x_space: int = 10,
    y_space: int = 10,
    cutoff: float = 1.0,
    multiplier: int = 5,
    color: tuple = (0, 0, 255),
) -> np.ndarray:
    """Arrow plot of the flow on a black image (``DrawMotionField``).

    At every grid point (multiples of ``x_space``/``y_space``, starting at the spacing)
    whose displacement length exceeds ``cutoff``, an anti-aliased arrow of length
    ``multiplier * |flow|`` is drawn (the y axis of V is flipped as in the original).

    Args:
        u, v: float32 (H, W) flow fields.
        x_space, y_space: Grid spacing in pixels.
        cutoff: Minimum displacement length to draw an arrow.
        multiplier: Arrow length multiplier.
        color: BGR color (the driver uses ``CV_RGB(255,0,0)`` = (0, 0, 255)).

    Returns:
        uint8 (H, W, 3) BGR image.
    """
    u, v = _as_flow(u, v)
    img = np.zeros(u.shape + (3,), np.uint8)
    lines = _motion_lines(u, v, int(x_space), int(y_space), F32(cutoff), int(multiplier))
    for x0, y0, x1, y1 in lines.tolist():
        cv2.line(img, (x0, y0), (x1, y1), color, 1, cv2.LINE_AA, 0)
    return img


def draw_color_field(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """HSV color coding of the flow with a color-wheel legend (``DrawColorField``).

    Hue = flow direction (atan2(v, u) in degrees), saturation = length normalized by
    the maximum length, value = 0.9. A 51x51 legend wheel is pasted at (3, 3) with a
    black anti-aliased circle around it (``DrawLegendHSV(img, 25, 28, 28)``).

    Args:
        u, v: float32 (H, W) flow fields, H and W at least 54.

    Returns:
        uint8 (H, W, 3) BGR image.

    Raises:
        ValueError: If the image is smaller than the legend area (the original writes
            outside the image there).
    """
    u, v = _as_flow(u, v)
    if u.shape[0] < _MIN_SIZE or u.shape[1] < _MIN_SIZE:
        raise ValueError(f"flow field must be at least {_MIN_SIZE}x{_MIN_SIZE} (legend area), got {u.shape}")
    img = _color_field(u, v)
    r, cx, cy = _LEGEND_RADIUS, _LEGEND_CX, _LEGEND_CY
    legend = _legend(r)
    mask = np.zeros((2 * r + 1, 2 * r + 1), np.uint8)
    cv2.circle(mask, (r, r), r, 255, -1, 8, 0)
    sub = img[cy - r : cy + r + 1, cx - r : cx + r + 1]
    np.copyto(sub, legend, where=(mask != 0)[..., None])  # cvCopy with mask
    cv2.circle(img, (cx, cy), r, (0, 0, 0), 1, cv2.LINE_AA, 0)
    return img


def run_variational_optical_flow(
    img_a: np.ndarray,
    img_b: np.ndarray,
    max_level: int = 4,
    start_level: int = 0,
    n1: int = 2,
    n2: int = 2,
    rho: float = 2.8,
    alpha: float = 1400.0,
    sigma: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``RunVariationalOpticalFlow``: flow and its displays.

    The default parameters are the constants of the original function; only they are verified
    against it. Motion field grid 10, cutoff 1, multiplier 5, red arrows.

    Args:
        img_a: First uint8 gray image (H, W), H and W at least 54.
        img_b: Second uint8 gray image.
        max_level: Coarsest multigrid level (constant in the function, from code).
        start_level: Finest multigrid level, 0 = full resolution (same).
        n1: Pre-smoothing Gauss-Seidel iterations (same).
        n2: Post-smoothing Gauss-Seidel iterations (same).
        rho: Gaussian sigma of the structure-tensor smoothing (same).
        alpha: Regularization weight (same).
        sigma: Gaussian sigma of the input pre-smoothing (same).

    Returns:
        (color, motion, u, v): the "Color" and "Motion" display images (uint8 BGR) and
        the float32 flow fields.
    """
    a = as_gray(img_a, "img_a")
    if a.shape[0] < _MIN_SIZE or a.shape[1] < _MIN_SIZE:
        raise ValueError(f"images must be at least {_MIN_SIZE}x{_MIN_SIZE} (legend area), got {a.shape}")
    u, v = calculate_flow(a, img_b, max_level, start_level, n1, n2, rho, alpha, sigma)
    motion = draw_motion_field(u, v, 10, 10, 1.0, 5, (0, 0, 255))
    color = draw_color_field(u, v)
    return color, motion, u, v
