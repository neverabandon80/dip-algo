"""Golden tests of ``dip_algo.enhancement.image_enhancement_ipol`` (IMAGE_ENHANCEMENT cases 22-30, 32, 34).

All outputs are uint8 and must match exactly, including the FFTW-based cases 26-28 and 34.

Case 28 on ``shapes_64x48`` is a strict xfail: the brightest pixel of one channel is
``255 / (max - min) * (max - min)``, which is 255 or the next double below it depending on the
last bit of the inverse DCT (FFTW vs numpy.fft). The original turns exactly 255 into 127 (see the
module notes) and anything below into 255, so that single pixel differs;
``test_spe_color_other_pixels`` checks all others.

Case 32: the original's output buffer is uninitialized; the stored results equal the
zero-initialized one the port defines.

Case 25: the input is the reduced image the original's driver makes. The original never writes output pixel (0, 0); it keeps the driver's buffer, the
half-size gray image. Case 34: the driver passes one buffer for the local and the global result,
so both windows hold the global one.
"""
import numpy as np
import pytest

from dip_algo.enhancement import image_enhancement_ipol as ip

from ._golden import GOLDEN, check_outputs, golden_params, load_inputs, load_npy


def _one(name, fn):
    return lambda i: {name: fn(i.gray)}


def _midway(i):
    return {"Non_Uniform_Corrected_Video(Using Midway Equalization)":
            ip.run_non_uniformity_correction_using_midway_equalization(i.reduced_gray, int(i.half_gray[0, 0]))}


def _selective(i):
    norm, local, glob = ip.run_selective_contrast_adjustment_using_poisson_equation(i.gray)
    return {"Normalized Video(Using Poisson Equation)": norm,
            "local:Enhanced Dark Video(Using Poisson Equation)": local,
            "Enhanced Dark Video(Using Poisson Equation)": glob,
            "Enhanced Global Video(Using Poisson Equation)": glob}


CASES = {
    "IMAGE_ENHANCEMENT_22": _one("Contrast_Enhanced_Video(Using Piecewise Affine Equalization)",
                                 ip.run_contrast_enhancement_using_pae),
    "IMAGE_ENHANCEMENT_23": _one("Gray_Corrected_Video(Using Color Balance)", ip.run_gray_correction_using_gray_balance),
    "IMAGE_ENHANCEMENT_24": lambda i: {"Color_Corrected_Video(Using Color Balance)":
                                       ip.run_color_correction_using_color_balance(i.a)},
    "IMAGE_ENHANCEMENT_25": _midway,
    "IMAGE_ENHANCEMENT_26": _one("Gray_Corrected_Video(Using Retinex Partial Differential Equations)",
                                 ip.run_gray_scale_retinex_pde),
    "IMAGE_ENHANCEMENT_27": lambda i: dict(zip(("Gray_Balanced_Video(Using Simplest Color Balance)",
                                                "Gray_Enhanced_Video(Using Screened Poisson Equation)"),
                                               ip.run_gray_contrast_enhancement_using_spe(i.gray))),
    "IMAGE_ENHANCEMENT_28": lambda i: dict(zip(("Color_Balanced_Video(Using Simplest Color Balance)",
                                                "Color_Enhanced_Video(Using Screened Poisson Equation)"),
                                               ip.run_color_contrast_enhancement_using_spe(i.a))),
    "IMAGE_ENHANCEMENT_29": _one("Quality_Improved_Video(Using Mean Curvature Motion)",
                                 ip.improve_quality_using_mean_curvature_motion),
    "IMAGE_ENHANCEMENT_30": _one("Quality_Improved_Video(Using Affine Morphological Scale Space)",
                                 ip.improve_quality_using_affine_morphological_scale_space),
    "IMAGE_ENHANCEMENT_32": _one("Quality_Improved_Video(Using Stack Filtering)", ip.improve_quality_using_stack_filtering),
    "IMAGE_ENHANCEMENT_34": _selective,
}


XFAIL = {("IMAGE_ENHANCEMENT_28", "shapes_64x48"): "one saturated pixel depends on the last bit of FFTW's rounding"}


def _params():
    out = []
    for p in golden_params("image_enhancement_ipol", CASES):
        case, in_dir, layout = p.values
        reason = XFAIL.get((case, in_dir.name))
        marks = [pytest.mark.xfail(strict=True, reason=reason)] if reason else []
        out.append(pytest.param(case, in_dir, layout, id=p.id, marks=marks))
    return out


@pytest.mark.parametrize("case,in_dir,layout", _params())
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    got = CASES[case](inp)
    assert set(got) == set(man["outputs"])
    check_outputs(got, in_dir, man)


def test_spe_color_other_pixels():
    in_dir = GOLDEN / "image_enhancement_ipol" / "IMAGE_ENHANCEMENT_28" / "shapes_64x48"
    inp, man = load_inputs(in_dir, "contiguous")
    for name, value in CASES["IMAGE_ENHANCEMENT_28"](inp).items():
        exp = load_npy(in_dir / man["outputs"][name]["file"])
        diff = value != exp
        assert diff.sum() <= 1 and set(value[diff]) | set(exp[diff]) <= {127, 255}, name


def _basis(n, kind):
    """Matrices of the FFTW r2r definitions (out = M @ in)."""
    k, j = np.mgrid[:n, :n].astype(float)
    if kind == "REDFT10":
        return 2 * np.cos(np.pi * (j + .5) * k / n)
    if kind == "REDFT01":
        m = 2 * np.cos(np.pi * j * (k + .5) / n)
        m[:, 0] = 1
        return m
    if kind == "RODFT10":
        return 2 * np.sin(np.pi * (j + .5) * (k + 1) / n)
    m = 2 * np.sin(np.pi * (j + 1) * (k + .5) / n)
    m[:, n - 1] = (-1.0) ** np.arange(n)
    return m


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 8, 9, 31, 48])
@pytest.mark.parametrize("kind,fn,sine", [("REDFT10", ip._r2r10, False), ("REDFT01", ip._r2r01, False),
                                          ("RODFT10", ip._r2r10, True), ("RODFT01", ip._r2r01, True)])
def test_r2r_matches_fftw_definition(n, kind, fn, sine):
    x = np.random.default_rng(n).normal(size=(3, n))
    np.testing.assert_allclose(fn(x, sine), x @ _basis(n, kind).T, atol=1e-12 * n)


def test_pae_global_equalization_and_constant():
    img = np.random.default_rng(0).integers(0, 256, (9, 11), dtype=np.uint8)
    got = ip.run_contrast_enhancement_using_pae(img, ip.ImageEnhancementIpolConfig(PARTITION_NUM=-1))
    exp = [(img <= v).sum() * 255.0 / img.size for v in img.ravel()]
    np.testing.assert_array_equal(got.ravel(), (np.float32(exp) + 0.5).astype(np.uint8))
    assert not ip.run_contrast_enhancement_using_pae(np.full((4, 4), 9, np.uint8)).any()


def test_errors():
    with pytest.raises(ValueError):
        ip.run_gray_correction_using_gray_balance(np.zeros((4, 4), np.uint8),
                                                  ip.ImageEnhancementIpolConfig(GRAY_SATURATION_MIN=100.0))
    with pytest.raises(ValueError):
        ip.improve_quality_using_mean_curvature_motion(np.zeros((4, 4), np.uint8),
                                                       ip.ImageEnhancementIpolConfig(NORMALIZED_SCALE_FOR_MCM=0.0))
