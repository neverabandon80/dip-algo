"""Build docs/gallery.md and docs/images/ with the dip-algo command line.

Run from anywhere with the package installed:  python examples/make_gallery.py

Every result image is made by a ``dip-algo`` command (printed while the script runs). The
script itself only derives some inputs from the photos (color cast, shifted pairs, crops,
a synthetic document), draws corner points, colors label maps, and compresses the images.
Inputs of docs/images/photos are described in docs/images/ATTRIBUTION.md.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PHOTOS = ROOT / "docs/images/photos"
INPUTS = ROOT / "docs/images/inputs"
GALLERY = ROOT / "docs/images/gallery"
CLI = Path(sys.executable).parent / "dip-algo"
TMP = Path(tempfile.mkdtemp())

SYNTH = "synthetic input"
PAIR = "synthetic pair"


def dip(func: str, *inputs: Path, out: str, **opts) -> list[Path]:
    """Run one dip-algo command, return the files it wrote (sorted)."""
    args = [str(CLI), func, *map(str, inputs), "-o", str(TMP / out)]
    for k, v in opts.items():
        args.append(f"--{k.replace('_', '-')}={v}")
    print(" ".join(["dip-algo", func, *(p.name for p in inputs), "-o", out, *args[len(inputs) + 5:]]))
    subprocess.run(args, check=True)
    stem = Path(out).stem
    return sorted(p for p in TMP.iterdir() if p.stem == stem or p.stem.startswith(stem + "_"))


def one(func: str, *inputs: Path, out: str, pick: str = "", **opts) -> Path:
    files = [p for p in dip(func, *inputs, out=out, **opts) if p.suffix == ".png" and p.stem.endswith(pick)]
    assert len(files) == 1, files
    return files[0]


def values(func: str, *inputs: Path, out: str, **opts) -> dict:
    (f,) = [p for p in dip(func, *inputs, out=out, **opts) if p.suffix == ".json"]
    return json.loads(f.read_text())


def write(path: Path, image: np.ndarray, jpeg: bool = False) -> Path:
    path = path.with_suffix(".jpg" if jpeg else ".png")
    cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 90] if jpeg else [])
    return path


def publish(src: Path, name: str) -> str:
    """Copy a result into docs/images/gallery: PNG if small enough, else JPEG quality 85."""
    image = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    ok, png = cv2.imencode(".png", image)
    data, ext = (png, ".png") if len(png) <= 150_000 else (cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])[1], ".jpg")
    dst = GALLERY / f"{name}{ext}"
    dst.write_bytes(data.tobytes())
    return f"images/gallery/{dst.name}"


def rel(path: Path) -> str:
    return path.relative_to(ROOT / "docs").as_posix()


# --------------------------------------------------------------------------- inputs
def make_inputs() -> dict[str, Path]:
    INPUTS.mkdir(parents=True, exist_ok=True)
    meadow = cv2.imread(str(PHOTOS / "meadow.jpg"))
    inp = {k: PHOTOS / f"{k}.jpg" for k in ("meadow", "low_contrast", "haze", "object")}

    # Color cast: blue x0.55, green x0.80 (a warm, yellow-orange cast).
    cast = np.clip(meadow * np.array([0.55, 0.80, 1.0]), 0, 255).astype(np.uint8)
    inp["color_cast"] = write(INPUTS / "color_cast", cast, jpeg=True)

    # Shifted pair: the content moves 3 px right and 2 px down.
    inp["frame1"] = write(INPUTS / "frame1", meadow[8:472, 8:712], jpeg=True)
    inp["frame2"] = write(INPUTS / "frame2", meadow[6:470, 5:709], jpeg=True)

    gray = cv2.cvtColor(meadow, cv2.COLOR_BGR2GRAY)
    inp["hog_crop"] = write(INPUTS / "hog_crop", gray[300:428, 380:444])
    inp["template"] = write(INPUTS / "template", gray[200:264, 540:604])

    # Synthetic document: printed text under a dark-to-bright gradient and a soft shadow.
    page = np.full((480, 720), 235, np.uint8)
    text = ("Image processing turns pixels into information.", "A threshold that fits one part of",
            "the page can fail in another part when", "the light is not even. Local methods",
            "compare each pixel with its neighborhood", "instead of using one global value.",
            "This page was drawn by a script, so the", "text and the lighting are both synthetic.")
    for i, line in enumerate(text):
        cv2.putText(page, line, (40, 60 + i * 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 40, 2, cv2.LINE_AA)
    yy, xx = np.mgrid[0:480, 0:720].astype(np.float32)
    light = 0.35 + 0.65 * (xx / 719) ** 0.7
    light *= 1 - 0.35 * np.exp(-((xx + yy - 700) / 120) ** 2)
    doc = page * light + np.random.default_rng(0).normal(0, 4, page.shape)
    doc = cv2.GaussianBlur(np.clip(doc, 0, 255).astype(np.uint8), (3, 3), 0)
    inp["document"] = write(INPUTS / "document", doc)
    return inp


# --------------------------------------------------------------------------- helpers for display
def draw_points(image_path: Path, points, name: str, radius: int = 3) -> str:
    image = cv2.imread(str(image_path))
    for x, y in points:
        cv2.circle(image, (int(x), int(y)), radius, (0, 0, 255), 1, cv2.LINE_AA)
    return publish(write(TMP / name, image), name)


def color_labels(npy: Path, name: str) -> tuple[str, int]:
    labels = np.load(npy)
    rng = np.random.default_rng(1)
    lut = rng.integers(60, 256, (int(labels.max()) + 1, 3), dtype=np.uint8)
    lut[0] = 0
    return publish(write(TMP / name, lut[labels]), name), int(labels.max())


def stretch(npy_or_png: Path, name: str) -> str:
    a = np.load(npy_or_png) if npy_or_png.suffix == ".npy" else cv2.imread(str(npy_or_png), cv2.IMREAD_UNCHANGED)
    a = cv2.normalize(a.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return publish(write(TMP / name, a), name)


# --------------------------------------------------------------------------- gallery
def main() -> None:
    for d in (GALLERY, INPUTS):
        if d.exists():
            shutil.rmtree(d)
    GALLERY.mkdir(parents=True)
    inp = make_inputs()
    rows: list[tuple[str, list[tuple[str, str]], list[tuple[str, str]], str]] = []
    # A shifted pair has the same disparity everywhere, so these results are one gray value.
    not_shown = {"stereo_adaptive_weight": "needs a stereo pair with depth; a shifted photo gives one disparity everywhere",
                 "stereo_matching": "needs a stereo pair with depth; a shifted photo gives one disparity everywhere"}

    def row(module, inputs, outputs, note=""):
        rows.append((module, inputs, outputs, note))

    def i(key, caption, tag=""):
        caption = "" if caption == "input" else caption
        return (caption + (f" ({tag})" if tag else ""), rel(inp[key]))

    # Derived inputs made with the CLI.
    noisy = one("noise_removal.add_salt_and_pepper_noise_to_image", inp["meadow"], out="noisy_sp.png")
    gnoisy = one("noise_removal.add_gaussian_noise_to_image", inp["meadow"], out="noisy_gauss.png")
    half = one("image_processing.make_half_size_image_using_mean", inp["meadow"], out="half.png")
    half_noisy = one("image_processing.make_half_size_image_using_mean", gnoisy, out="half_noisy.png")
    negative = one("image_enhancement.make_negative_image", inp["object"], out="negative.png")
    binary = one("image_binarization.run_otsu", negative, out="object_binary.png")
    for key, path in {"noisy_sp": noisy, "half": half, "half_noisy": half_noisy,
                      "object_binary": binary}.items():
        inp[key] = INPUTS / path.name
        shutil.copy(path, inp[key])

    # blob_center_prediction: two consecutive frames; bright flowers are the blobs.
    files = dip("blob_center_prediction.predict_blob_center_using_kalman", inp["frame1"], inp["frame2"],
                out="blob.png", threshold=245)
    shown = [p for p in files if p.suffix == ".png" and p.name.startswith("blob_002")]
    row("blob_center_prediction", [i("frame1", "frame 1", PAIR), i("frame2", "frame 2", PAIR)],
        [(p.stem.removeprefix("blob_002_").replace("_", " "), publish(p, p.stem)) for p in shown],
        "`--threshold=245` (the default 150 finds more blobs than the original limit of 300); results of the second frame")

    row("clahe", [i("low_contrast", "input")], [("CLAHE", publish(one("clahe.run_clahe", inp["low_contrast"], out="clahe.png"), "clahe"))])

    row("color_constancy", [i("color_cast", "input", SYNTH)],
        [("Gray World", publish(one("color_constancy.run_gray_world", inp["color_cast"], out="gw.png"), "gray_world")),
         ("Max RGB", publish(one("color_constancy.run_max_rgb", inp["color_cast"], out="maxrgb.png"), "max_rgb"))])

    hsl = [p for p in dip("color_conversion.convert_rgb2hsl", inp["meadow"], out="hsl.png") if p.suffix == ".png"]
    row("color_conversion", [i("meadow", "input")], [(f"HSL plane {p.stem[-1] if p.stem[-1].isdigit() else p.stem.split('_')[-1]}", publish(p, p.stem)) for p in hsl])

    lab = [p for p in dip("color_split_and_merge.convert_rgb_data_to_lab_data", inp["meadow"], out="lab.png") if p.suffix == ".png"]
    row("color_split_and_merge", [i("meadow", "input")], [(f"Lab plane {p.stem.split('_')[-1]}", publish(p, p.stem)) for p in lab],
        "As in the original, L saturates for most colors because XYZ is not normalized.")

    files = dip("combined_local_global_of.run_combined_local_global_optical_flow", inp["frame1"], inp["frame2"], out="clg.png")
    u, v = (next(p for p in files if p.name == f"clg_{c}.npy") for c in "uv")
    for p in (u, v):  # the CLG flow is float64; draw_color_field reads float32
        np.save(p, np.load(p).astype(np.float32))
    row("combined_local_global_of", [i("frame1", "frame 1", PAIR), i("frame2", "frame 2", PAIR)],
        [("flow (color coded)", publish(one("variational_of.draw_color_field", u, v, out="clg_color.png"), "clg_color"))],
        f"Frame 2 is frame 1 moved 3 px right and 2 px down; mean flow u = {np.load(u).mean():.2f}, v = {np.load(v).mean():.2f} px. "
        "A uniform shift gives one color.")

    fast = values("corner_detection.fast_9_detect_corner_nms", inp["low_contrast"], out="fast.png")["result"]
    oast = values("corner_detection.oast9_16_detect_corner_nms", inp["low_contrast"], out="oast.png")["result"]
    row("corner_detection", [i("low_contrast", "input")],
        [(f"FAST-9 ({len(fast)} corners)", draw_points(inp["low_contrast"], fast, "fast9")),
         (f"OAST 9-16 ({len(oast)} corners)", draw_points(inp["low_contrast"], oast, "oast9_16"))])

    row("de_noising", [("half-size input with Gaussian noise", rel(inp["half_noisy"]))],
        [("DCT denoising", publish(one("de_noising.run_de_noising_using_dct", inp["half_noisy"], out="dct.png"), "dct_denoising"))])

    row("dehazing", [i("haze", "input")],
        [("dark channel prior", publish(one("dehazing.run_dehazing_using_dark_channel_prior", inp["haze"], out="dehaze.png"), "dehazing"))])

    row("distance_transform", [("binary input (negative + Otsu of the object photo)", rel(inp["object_binary"]))],
        [("distance transform", publish(one("distance_transform.run_distance_transform_using_sampled_function", inp["object_binary"], out="dt.png"), "distance_transform"))])

    row("edge_detection", [i("meadow", "input")],
        [("Prewitt", publish(one("edge_detection.run_prewitt_edge_detection", inp["meadow"], out="prewitt.png"), "prewitt")),
         ("Nevatia-Babu", publish(one("edge_detection.run_nevatia_edge_detection", inp["meadow"], out="nevatia.png"), "nevatia"))])

    row("edge_preserving_smoothing", [i("meadow", "input")],
        [("Kuwahara", publish(one("edge_preserving_smoothing.run_kuwahara_filtering", inp["meadow"], out="kuwahara.png"), "kuwahara")),
         ("bilateral", publish(one("edge_preserving_smoothing.run_bilateral_filtering", inp["meadow"], out="bilateral.png"), "bilateral"))],
        "Pixels too close to the border are 0, as in the original.")

    files = [p for p in dip("exact_gaussian.run_sampled_gaussian_kernel_convolution", inp["half"], out="exact.png") if p.suffix == ".png"]
    row("exact_gaussian", [("half-size input", rel(inp["half"]))], [("sampled kernel, " + p.stem.split("_")[-1], publish(p, p.stem)) for p in files[:1]],
        "As in the original, results are stored as `round(value) + 128`, so values of 127 and above are white.")

    row("gaussian_convolution", [("half-size input", rel(inp["half"]))],
        [("Deriche recursive filter", publish(one("gaussian_convolution.run_deriche_recursive_filtering", inp["half"], out="deriche.png"), "deriche"))],
        "As in the original, results are stored as `round(value) + 128`, so values of 127 and above are white.")

    hd = {m: values("histogram_distance.assess_quality_using_various_histogram_distance_method", inp["half"], inp["half_noisy"], out=f"hd{m}.png", comparison_method=m)["result"] for m in range(1, 8)}
    row("histogram_distance", [("half-size input", rel(inp["half"])), ("with Gaussian noise", rel(inp["half_noisy"]))], [],
        "values by method: " + ", ".join(f"{m}: {v:.4g}" for m, v in hd.items()))

    hog = values("hog_feature.extract_hog_feature", inp["hog_crop"], out="hog.png")["result"]
    row("hog_feature", [("64x128 crop of the meadow photo", rel(inp["hog_crop"]))], [], f"feature vector of {len(hog)} values")

    row("image_binarization", [i("document", "input", SYNTH)],
        [("Otsu (global)", publish(one("image_binarization.run_otsu", inp["document"], out="otsu.png"), "otsu")),
         ("Sauvola (local)", publish(one("image_binarization.run_integral_sauvola", inp["document"], out="sauvola.png"), "sauvola"))])

    row("image_blurring", [i("meadow", "input")],
        [("7x7 mean", publish(one("image_blurring.make_blurring_image", inp["meadow"], out="blur.png", method=2), "blur_mean7"))],
        "The one-pixel border is 0, as in the original.")

    row("image_effect", [i("meadow", "input")],
        [("emboss", publish(one("image_effect.make_embossing_image", inp["meadow"], out="emboss.png"), "emboss")),
         ("9x9 mosaic", publish(one("image_effect.make_linear_mosaic_image", inp["meadow"], out="mosaic.png", mask_width=9, mask_height=9), "mosaic")),
         ("dithering", publish(one("image_effect.make_dithering_image_using_dither_matrix", inp["meadow"], out="dither.png"), "dithering"))],
        "As in the original, dithering writes only the top-left pixel of each block, so the result is dark.")

    row("image_enhancement", [i("low_contrast", "input")],
        [("histogram equalization", publish(one("image_enhancement.run_histogram_equalization", inp["low_contrast"], out="histeq.png"), "histogram_equalization")),
         ("end-in search stretching", publish(one("image_enhancement.run_histogram_stretching_using_end_in_search", inp["low_contrast"], out="endin.png"), "end_in_search"))])

    row("image_enhancement_ipol", [i("low_contrast", "input")],
        [("simplest color balance", publish(one("image_enhancement_ipol.run_color_correction_using_color_balance", inp["low_contrast"], out="balance.png"), "color_balance")),
         ("retinex PDE", publish(one("image_enhancement_ipol.run_gray_scale_retinex_pde", inp["low_contrast"], out="retinex_pde.png"), "retinex_pde"))])

    files = dip("image_labeling.run_labeling_using_union_finding", inp["object_binary"], out="labels.png")
    path, n = color_labels(next(p for p in files if p.suffix == ".npy"), "labels")
    row("image_labeling", [("binary input (negative + Otsu of the object photo)", rel(inp["object_binary"]))],
        [(f"union-find labels ({n} components, random colors)", path)])

    row("image_processing", [i("meadow", "input")],
        [("half size (2x2 mean)", publish(half, "half_size")),
         ("nearest neighbor, 240x160", publish(one("image_processing.resize_image_using_nearest_neighbor", inp["meadow"], out="nn.png", width=240, height=160), "nearest_240x160"))])

    pyr = [p for p in dip("image_pyramid_generation.make_basic_image_pyramid", inp["meadow"], out="pyr.png") if p.suffix == ".png"]
    row("image_pyramid_generation", [i("meadow", "input")], [(p.stem.removeprefix("pyr_"), publish(p, p.stem)) for p in pyr[1:]])

    iqa = {name: values(f"image_quality_assessment.assess_quality_using_{name}", inp["half"], inp["half_noisy"], out=f"iqa_{name}.png")["result"]
           for name in ("psnr", "mse", "rmse", "ncc", "zncc", "mad", "sad", "ssd")}
    row("image_quality_assessment", [("half-size input", rel(inp["half"])), ("with Gaussian noise", rel(inp["half_noisy"]))], [],
        ", ".join(f"{k.upper()} {v:.4g}" for k, v in iqa.items()))

    rep = {name: values(f"image_representation.get_global_{name}", inp["meadow"], out=f"rep_{name}.png")["result"]
           for name in ("avg_in_image", "std_dev_in_image", "min_intensity_in_image", "max_intensity_in_image")}
    row("image_representation", [i("meadow", "input")], [],
        "mean {:.4g}, standard deviation {:.4g}, minimum {}, maximum {}".format(*rep.values()))

    files = [p for p in dip("image_segmentation.color_segmentation_using_kmeans", inp["meadow"], out="kmeans.png") if p.suffix == ".png"]
    row("image_segmentation", [i("meadow", "input")], [("k-means", publish(files[0], "kmeans"))])

    row("image_sharpening", [i("meadow", "input")],
        [("unsharp filter (original - blur, +128)", publish(one("image_sharpening.run_unsharpening_filtering", inp["meadow"], out="unsharp.png", pick="result_image"), "unsharp"))])

    files = dip("kanade_lucas_tomasi_tracker.run_klt_tracker", inp["frame1"], inp["frame2"], out="klt.png")
    row("kanade_lucas_tomasi_tracker", [i("frame1", "frame 1", PAIR), i("frame2", "frame 2", PAIR)],
        [(p.stem.removeprefix("klt_").replace("drawn", "features, frame "), publish(p, p.stem)) for p in files if p.suffix == ".png"])

    row("local_binary_pattern", [i("meadow", "input")],
        [("original LBP", publish(one("local_binary_pattern.extract_original_lbp", inp["meadow"], out="lbp.png"), "lbp"))])

    row("localized_contrast", [i("low_contrast", "input")],
        [("localized contrast", publish(one("localized_contrast.run_contrast_enhancement_using_localized_contrast_manipulation", inp["low_contrast"], out="lc.png"), "localized_contrast"))])

    files = [p for p in dip("maximally_stable_extremal_regions.extract_maximally_stable_extremal_regions", inp["object"], out="mser.png") if p.suffix == ".png"]
    row("maximally_stable_extremal_regions", [i("object", "input")], [("MSER ellipses", publish(files[0], "mser"))])

    row("morphology_processing", [i("meadow", "input"), ("binary input", rel(inp["object_binary"]))],
        [("gray dilation", publish(one("morphology_processing.run_gray_dilation", inp["meadow"], out="dilate.png"), "gray_dilation")),
         ("binary opening, 5x5 circle", publish(one("morphology_processing.run_binary_opening_5by5_circle_se", inp["object_binary"], out="open.png"), "binary_opening"))])

    row("multi_scale_retinex", [i("low_contrast", "input")],
        [("MSRCR", publish(one("multi_scale_retinex.run_multi_scale_retinex", inp["low_contrast"], out="msr.png"), "msr"))])

    row("noise_removal", [("salt-and-pepper noise added", rel(inp["noisy_sp"]))],
        [("constant-time median", publish(one("noise_removal.run_constant_time_median_filtering", inp["noisy_sp"], out="ctmf.png"), "ctmf"))])

    row("saliency_detection", [i("object", "input")],
        [("frequency-tuned", publish(one("saliency_detection.run_fast_saliency_detection_using_frequency_domain_analysis", inp["object"], out="ft.png"), "saliency_ft")),
         ("maximum symmetric surround", publish(one("saliency_detection.run_fast_saliency_detection_using_maximum_symmetric_surround", inp["object"], out="mss.png"), "saliency_mss"))])

    s = values("ssim.assess_quality_using_ssim", inp["half"], inp["half_noisy"], out="ssim.png")["result"]
    ms = values("ssim.assess_quality_using_multi_scale_ssim", inp["half"], inp["half_noisy"], out="msssim.png")["result"]
    row("ssim", [("half-size input", rel(inp["half"])), ("with Gaussian noise", rel(inp["half_noisy"]))], [], f"SSIM {s:.4f}, MS-SSIM {ms:.4f}")

    row("template_matching", [i("meadow", "image"), ("64x64 template cut from the image", rel(inp["template"]))],
        [("NCC match", publish(one("template_matching.run_template_matching_using_ncc", inp["meadow"], inp["template"], out="tm.png"), "template_ncc"))])

    u, v = (p for p in dip("variational_of.calculate_flow", inp["frame1"], inp["frame2"], out="vof.png") if p.suffix == ".npy")
    row("variational_of", [i("frame1", "frame 1", PAIR), i("frame2", "frame 2", PAIR)],
        [("flow (color coded)", publish(one("variational_of.draw_color_field", u, v, out="vof_color.png"), "variational_color"))],
        f"Frame 2 is frame 1 moved 3 px right and 2 px down; mean flow u = {np.load(u).mean():.2f}, v = {np.load(v).mean():.2f} px. "
        "As in the original, v is positive for upward motion and larger shifts give smaller values; "
        "see [Notes](algorithms/variational_of.md#notes).")

    write_markdown(rows, not_shown)
    sizes = [p.stat().st_size for p in (ROOT / "docs/images").rglob("*") if p.is_file()]
    assert max(sizes) <= 500_000 and sum(sizes) <= 10_000_000, (max(sizes), sum(sizes))
    print(f"docs/images: {len(sizes)} files, {sum(sizes) / 1e6:.2f} MB, largest {max(sizes) / 1e3:.0f} kB")


def write_markdown(rows, not_shown) -> None:
    out = ["# Gallery", "",
           "Inputs and results of one to three functions per module, made by `examples/make_gallery.py` "
           "with the `dip-algo` command line. Photos are listed in [images/ATTRIBUTION.md](images/ATTRIBUTION.md). "
           f"A *{SYNTH}* was made by a script; a *{PAIR}* is two crops of one photo shifted against each other.", ""]
    for module, inputs, outputs, note in rows:
        out += [f"## [{module}](algorithms/{module}.md)", ""]
        cells = [(f"Input: {c}" if c else "Input", p) for c, p in inputs] + outputs
        out.append("| " + " | ".join(c for c, _ in cells) + " |")
        out.append("|" + "---|" * len(cells))
        out.append("| " + " | ".join(f"![{c}]({p})" for c, p in cells) + " |")
        if note:
            out += ["", note]
        out.append("")
    out += ["## Not shown", ""] + [f"* [{m}](algorithms/{m}.md): {why}." for m, why in not_shown.items()] + [""]
    (ROOT / "docs/gallery.md").write_text("\n".join(out))


if __name__ == "__main__":
    try:
        main()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
