"""Template matching by exhaustive correlation search (port of ``TemplateMatching``).

Two scores, both maximized over every top-left position ``(x, y)`` with
``0 <= y < H - h`` and ``0 <= x < W - w`` (the last row/column of positions is never
tested, original behavior; with equal sizes no position is tested and the result is
``(0, 0)`` with score 0):

* :func:`find_correlation_using_ncc` - normalized cross correlation
  ``sum((I - mI)(T - mT)) / sqrt(sum((I - mI)^2) * sum((T - mT)^2))``.
* :func:`find_correlation_using_ngc` - normalized gray-level correlation
  ``(n*sum(IT) - sum(I)sum(T))^2 / ((n*sum(I^2) - sum(I)^2) * (n*sum(T^2) - sum(T)^2))``
  (0 when the denominator is below 0.0001).

Only a strictly larger score replaces the best one (first maximum in row-major order
wins; NaN scores never win). All sums are accumulated sequentially in C ``float``
(float32) in the original order, ``sqrt`` is the float overload (``sqrtss``), and the
NGC denominator test compares in double. The search loops are Numba loops mirroring the
C code. :func:`run_template_matching_using_ncc` / :func:`run_template_matching_using_ngc`
additionally draw the match rectangle with OpenCV (``cvRectangle``, green, thickness 2)
on a copy of the display image, which is what the original shows.

``TemplateMatchingConfig.h`` defines only the ``Points``/``Rects`` structs and no
parameters, so there is no Config dataclass.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

from .._c import as_bgr, as_gray

F32 = np.float32


def _validate(image, template):
    image = as_gray(image, "image")
    template = as_gray(template, "template")
    ih, iw = image.shape
    th, tw = template.shape
    # assert(imageWidth >= templateWidth || imageHeight >= templateHeight) (enabled in the reference build)
    if not (iw >= tw or ih >= th):
        raise ValueError(f"template {template.shape} larger than image {image.shape} in both dimensions")
    return image, template


@njit(cache=True, error_model="numpy")
def _k_ncc(image, iw, ih, tmpl, tw, th):
    total = tw * th
    ftotal = F32(total)
    sum_t = F32(0.0)
    for k in range(total):
        sum_t = F32(sum_t + F32(tmpl[k]))
    mean_t = F32(sum_t / ftotal)
    var_t = F32(0.0)
    for k in range(total):
        dt = F32(F32(tmpl[k]) - mean_t)
        var_t = F32(var_t + F32(dt * dt))

    best = F32(0.0)
    bx = 0
    by = 0
    for i in range(ih - th):
        for j in range(iw - tw):
            sum_i = F32(0.0)
            for u in range(th):
                index = (i + u) * iw
                for v in range(tw):
                    sum_i = F32(sum_i + F32(image[index + j + v]))
            mean_i = F32(sum_i / ftotal)
            nom = F32(0.0)
            var_i = F32(0.0)
            for u in range(th):
                index1 = (i + u) * iw
                index2 = u * tw
                for v in range(tw):
                    di = F32(F32(image[index1 + j + v]) - mean_i)
                    nom = F32(nom + F32(di * F32(F32(tmpl[index2 + v]) - mean_t)))
                    var_i = F32(var_i + F32(di * di))
            corr = F32(nom / F32(math.sqrt(F32(var_i * var_t))))
            if corr > best:
                best = corr
                bx = j
                by = i
    return bx, by, best


@njit(cache=True, error_model="numpy")
def _k_ngc(image, iw, ih, tmpl, tw, th):
    total = tw * th
    ftotal = F32(total)
    sum_t = F32(0.0)
    sq_t = F32(0.0)
    for k in range(total):
        it = F32(tmpl[k])
        sum_t = F32(sum_t + it)
        sq_t = F32(sq_t + F32(it * it))

    best = F32(0.0)
    bx = 0
    by = 0
    for m in range(ih - th):
        for n in range(iw - tw):
            sum_i = F32(0.0)
            sq_i = F32(0.0)
            mul = F32(0.0)
            for i in range(th):
                index = i * tw
                for j in range(tw):
                    v = F32(image[(m + i) * iw + (n + j)])
                    vt = F32(tmpl[index + j])
                    sum_i = F32(sum_i + v)
                    sq_i = F32(sq_i + F32(v * v))
                    mul = F32(mul + F32(vt * v))
            a1 = F32(F32(ftotal * sq_i) - F32(sum_i * sum_i))
            a2 = F32(F32(ftotal * sq_t) - F32(sum_t * sum_t))
            den = F32(a1 * a2)
            nom = F32(F32(ftotal * mul) - F32(sum_i * sum_t))
            if np.float64(den) < 0.0001:  # compared in double
                corr = F32(0.0)
            else:
                corr = F32(F32(nom * nom) / den)
            if corr > best:
                best = corr
                bx = n
                by = m
    return bx, by, best


def find_correlation_using_ncc(image: np.ndarray, template: np.ndarray) -> tuple[int, int, np.float32]:
    """Best NCC match of ``template`` in ``image`` (``FindCorrelationUsingNCC``).

    Args:
        image: (H, W) uint8 gray image searched.
        template: (h, w) uint8 gray template.

    Returns:
        ``(x, y, correlation)``: top-left corner of the best match and its float32 NCC
        score (``(0, 0, 0.0)`` if no position scores above 0).

    Raises:
        ValueError: if the template is larger than the image in both dimensions (the
            original asserts).
    """
    image, template = _validate(image, template)
    ih, iw = image.shape
    th, tw = template.shape
    x, y, c = _k_ncc(image.ravel(), iw, ih, template.ravel(), tw, th)
    return int(x), int(y), F32(c)


def find_correlation_using_ngc(image: np.ndarray, template: np.ndarray) -> tuple[int, int, np.float32]:
    """Best NGC match of ``template`` in ``image`` (``FindCorrelationUsingNGC``).

    Args:
        image: (H, W) uint8 gray image searched.
        template: (h, w) uint8 gray template.

    Returns:
        ``(x, y, correlation)``: top-left corner of the best match and its float32
        squared NGC score (``(0, 0, 0.0)`` if no position scores above 0).

    Raises:
        ValueError: if the template is larger than the image in both dimensions.
    """
    image, template = _validate(image, template)
    ih, iw = image.shape
    th, tw = template.shape
    x, y, c = _k_ngc(image.ravel(), iw, ih, template.ravel(), tw, th)
    return int(x), int(y), F32(c)


def _draw(display, x, y, tw, th):
    out = as_bgr(display, "display").copy()
    # cvRectangle(img, (x, y), (x + w, y + h), CV_RGB(0, 255, 0), 2) -> BGR (0, 255, 0), 8-connected.
    cv2.rectangle(out, (x, y), (x + tw, y + th), (0, 255, 0), 2, cv2.LINE_8, 0)
    return out


def run_template_matching_using_ncc(
    image: np.ndarray, template: np.ndarray, display: np.ndarray
) -> tuple[np.ndarray, int, int, np.float32]:
    """NCC template matching with the result drawn (``RunTemplateMatchingUsingNCC``).

    Args:
        image: (H, W) uint8 gray image searched.
        template: (h, w) uint8 gray template.
        display: (H', W', 3) uint8 BGR image the match rectangle is drawn on (the
            original draws into it in place; this port draws on a copy).

    Returns:
        ``(result_image, x, y, correlation)``: the displayed "NCC Result" image, the
        top-left corner of the match and the printed float32 correlation.
    """
    x, y, c = find_correlation_using_ncc(image, template)
    th, tw = np.asarray(template).shape[:2]
    return _draw(display, x, y, tw, th), x, y, c


def run_template_matching_using_ngc(
    image: np.ndarray, template: np.ndarray, display: np.ndarray
) -> tuple[np.ndarray, int, int, np.float32]:
    """NGC template matching with the result drawn (``RunTemplateMatchingUsingNGC``).

    Args:
        image: (H, W) uint8 gray image searched.
        template: (h, w) uint8 gray template.
        display: (H', W', 3) uint8 BGR image the match rectangle is drawn on (a copy).

    Returns:
        ``(result_image, x, y, correlation)``: the displayed "NGC Result" image, the
        top-left corner of the match and the printed float32 correlation.
    """
    x, y, c = find_correlation_using_ngc(image, template)
    th, tw = np.asarray(template).shape[:2]
    return _draw(display, x, y, tw, th), x, y, c
