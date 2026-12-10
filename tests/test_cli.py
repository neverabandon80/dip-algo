"""Tests of the command line interface.

Every command is run on synthetic input files and must write what the Python call returns.
"""
import dataclasses
import inspect
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from dip_algo.motion_stereo import blob_center_prediction as bcp
from dip_algo import cli
from dip_algo.color.color_conversion import extract_y_channel_in_rgb
from dip_algo.segmentation.image_labeling import run_labeling_using_union_finding

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
import synthetic_inputs as syn  # noqa: E402

COMMANDS = {n: c for m in cli.module_names() for n, c in cli.commands(m).items()}
FULL_SIZE = ("dehazing.", "image_pyramid_generation.make_basic")  # 720x480 only
REQUIRED = {  # values of the options without a default
    "threshold": 127, "window_size": 5, "global_thresholding_types": 1, "comparison_method": 1, "label": 1,
    "x": 3, "y": 4, "width": 20, "height": 15, "p": 1, "m": 2, "air_light": (200.0, 210.0, 220.0),
}


def _pair(name):
    if name.startswith("hog_feature."):
        return next(iter(syn.hog_pairs().values()))
    if name.startswith(FULL_SIZE):
        return syn.bench_pair(True)
    return next(iter(syn.pair_inputs(True).values()))


def _arrays(cmd):
    """Files of a command's inputs: name -> (array in the file, array the function receives)."""
    images = [a if a.ndim == 3 else np.repeat(a[..., None], 3, axis=2) for a in _pair(cmd.name)]
    if cmd.name.startswith("template_matching."):
        images[1] = images[0][20:36, 30:50]
    out = {}
    for (name, kind), image in zip(cmd.inputs.items(), images):
        if kind == "array":
            labels, _ = run_labeling_using_union_finding((extract_y_channel_in_rgb(image) > 200).astype(np.uint8) * 255)
            array = labels if name == "labels" else np.full(labels.shape, 2.5, np.float32)
            out[name] = array, array
        else:
            out[name] = image, extract_y_channel_in_rgb(image) if kind == "gray" else image
    return out


def _traced(config):
    """Subclass instance of a Config that records the fields read from it."""
    read, fields = set(), {f.name for f in dataclasses.fields(config)}

    class Traced(config):
        def __getattribute__(self, name):
            if name in fields:
                read.add(name)
            return super().__getattribute__(name)

    return Traced(), read


def _flatten(value):
    return [x for v in value for x in _flatten(v)] if isinstance(value, tuple) else [value]


@pytest.mark.parametrize("name", [n for n, c in COMMANDS.items() if c.state is None])
def test_command_equals_call(name, tmp_path, capsys):
    cmd = COMMANDS[name]
    argv, kwargs = [name], {}
    for arg, (stored, received) in _arrays(cmd).items():
        path = tmp_path / (arg + (".npy" if cmd.inputs[arg] == "array" else ".png"))
        np.save(path, stored) if path.suffix == ".npy" else cv2.imwrite(str(path), stored)
        argv.append(str(path))
        kwargs[arg] = received
        kwargs |= {n: extract_y_channel_in_rgb(stored) if kind == "gray" else stored
                   for n, (kind, source) in cmd.same_file.items() if source == arg}
    size = next(iter(kwargs.values())).shape[:2]
    for opt in cmd.options:
        if opt.default is inspect.Parameter.empty:
            value = REQUIRED[opt.name]
            kwargs[opt.name] = value
            argv.append(f"{opt.flag}=" + (",".join(map(str, value)) if isinstance(value, tuple) else str(value)))
    if cmd.config:
        kwargs["config"], read = _traced(cmd.config)

    result = cmd.fn(**kwargs)

    if cmd.config:  # every field the call reads can be set
        hidden = {f.name for f in dataclasses.fields(cmd.config) if not f.metadata.get("cli", True)}
        assert read - hidden <= {o.name for o in cmd.options}
    (tmp_path / "cli").mkdir()
    assert cli.main([*argv, "-o", str(tmp_path / "cli" / "out.png")]) == 0
    written = [Path(p) for p in capsys.readouterr().out.split()]
    assert written and sorted(written) == sorted((tmp_path / "cli").iterdir())

    # The same files as written from the result of the call ...
    (tmp_path / "api").mkdir()
    values, files = cli.write_results(cmd.fn, result, tmp_path / "api" / "out.png", size)
    assert {p.name for p in files} | ({"out.json"} if values else set()) == {p.name for p in written}
    for p in files:
        assert p.read_bytes() == (tmp_path / "cli" / p.name).read_bytes()
    if values:
        assert json.loads((tmp_path / "cli" / "out.json").read_text()) == values
    # ... and every image of the result can be read back from one of them.
    images = [cv2.imread(str(p), cv2.IMREAD_UNCHANGED) for p in written if p.suffix == ".png"]
    expected = [v for v in _flatten(result) if cli._is_image(v)]
    assert len(images) == len(expected)
    for e in expected:
        assert any(np.array_equal(e, i) for i in images)


def test_every_option_is_documented():
    for cmd in COMMANDS.values():
        flags = [o.flag for o in cmd.options]
        assert len(set(flags)) == len(flags), cmd.name
        assert all(o.help for o in cmd.options), cmd.name
        assert cli.make_parser(cmd).format_help()


def _blob_frames():
    frames = []
    for k in range(3):
        f = np.zeros((60, 80, 3), np.uint8)
        f[10 + 2 * k:20 + 2 * k, 15 + 3 * k:27 + 3 * k] = 255
        frames.append(f)
    return frames


def test_consecutive_frames_keep_the_state(tmp_path):
    frames, argv = _blob_frames(), ["blob_center_prediction.predict_blob_center_using_kalman"]
    for k, f in enumerate(frames):
        cv2.imwrite(str(tmp_path / f"f{k}.png"), f)
        argv.append(str(tmp_path / f"f{k}.png"))
    assert cli.main([*argv, "-o", str(tmp_path / "out.png"), "--threshold", "100"]) == 0
    config = bcp.BlobCenterPredictionConfig(THRESHOLD=100)
    state = bcp.BlobCenterPredictionState.fresh(config)
    values = json.loads((tmp_path / "out.json").read_text())["frames"]
    assert len(values) == 3
    for k, f in enumerate(frames):
        r = bcp.predict_blob_center_using_kalman(extract_y_channel_in_rgb(f), f, f, state, config)
        assert r.predictions.size == 1
        assert values[k]["predictions"] == cli.to_json(r.predictions)
        for n in ("binary", "cur_show_image", "predict_show_image"):
            image = cv2.imread(str(tmp_path / f"out_{k + 1:03d}_{n}.png"), cv2.IMREAD_UNCHANGED)
            assert np.array_equal(image, getattr(r, n))


def test_options_reach_the_function(tmp_path):
    from dip_algo.filtering import noise_removal
    from dip_algo.motion_stereo import variational_of

    image = next(iter(syn.pair_inputs(True).values()))[0]
    cv2.imwrite(str(tmp_path / "a.png"), image)
    gray, out = extract_y_channel_in_rgb(image), tmp_path / "out.png"
    # Config field
    cli.main(["noise_removal.run_classical_median_filtering", str(tmp_path / "a.png"), "-o", str(out),
              "--median-mask-width", "5"])
    expected = noise_removal.run_classical_median_filtering(gray, noise_removal.NoiseRemovalConfig(MEDIAN_MASK_WIDTH=5))
    assert np.array_equal(cv2.imread(str(out), cv2.IMREAD_UNCHANGED), expected)
    assert not np.array_equal(expected, noise_removal.run_classical_median_filtering(gray))
    # tuple
    flow = np.full((60, 80), 3.0, np.float32)
    np.save(tmp_path / "u.npy", flow)
    cli.main(["variational_of.draw_motion_field", str(tmp_path / "u.npy"), str(tmp_path / "u.npy"), "-o", str(out),
              "--color", "255,0,0"])
    assert np.array_equal(cv2.imread(str(out)), variational_of.draw_motion_field(flow, flow, color=(255, 0, 0)))
    # boolean
    cli.main(["morphology_processing.run_white_top_hat_transform_using_gray", str(tmp_path / "a.png"),
              "-o", str(tmp_path / "t.png"), "--return-opened"])
    assert (tmp_path / "t_top_hat.png").exists() and (tmp_path / "t_opened.png").exists()


def test_gray_files_are_not_converted(tmp_path):
    gray = syn.single_inputs(False)["shapes_64x48"]
    cv2.imwrite(str(tmp_path / "g.png"), gray)
    assert np.array_equal(cli.read_input(tmp_path / "g.png", "gray"), gray)
    assert np.array_equal(cli.read_input(tmp_path / "g.png", "color"), np.repeat(gray[..., None], 3, axis=2))


def test_json_values():
    assert cli.to_json((np.float32(0.5), np.int32(3), None)) == [0.5, 3, None]
    assert cli.to_json(np.array([1.0, np.nan, np.inf])) == [1.0, "nan", "inf"]
    assert cli.to_json(np.zeros(1, [("x", np.int32), ("y", np.float64)])) == [{"x": 0, "y": 0.0}]


def test_list_and_help(capsys):
    assert cli.main(["list"]) == 0
    listed = capsys.readouterr().out
    assert all(f"  {n}\n" in listed for n in COMMANDS)
    with pytest.raises(SystemExit) as e:
        cli.main(["image_binarization.run_niblack", "--help"])
    assert e.value.code == 0
    text = capsys.readouterr().out
    assert "--niblack-window-size INT" in text and "default:" in text and "comma separated" in text
    assert cli.main([]) == 2


def test_errors(tmp_path, capsys):
    assert cli.main(["nothing.at_all"]) == 2
    assert cli.main(["image_binarization.run_otsu", str(tmp_path / "missing.png"), "-o", str(tmp_path / "o.png")]) == 1
    assert "no such file" in capsys.readouterr().err
    (tmp_path / "bad.png").write_text("not an image")
    assert cli.main(["image_binarization.run_otsu", str(tmp_path / "bad.png"), "-o", str(tmp_path / "o.png")]) == 1
    cv2.imwrite(str(tmp_path / "a.png"), syn.single_inputs(False)["shapes_64x48"])
    for out in ("o.unknown", "missing_dir/o.png"):
        assert cli.main(["image_binarization.run_otsu", str(tmp_path / "a.png"), "-o", str(tmp_path / out)]) == 1
    # ValueError of the function (transmission factor of 0 or less)
    assert cli.main(["dehazing.run_dehazing_using_dark_channel_prior", str(tmp_path / "a.png"),
                     "-o", str(tmp_path / "o.png"), "--t-min", "0"]) == 1
    with pytest.raises(SystemExit) as e:  # value outside the allowed ones
        cli.main(["image_effect.make_mirrored_image", str(tmp_path / "a.png"), "-o", str(tmp_path / "o.png"),
                  "--method", "7"])
    assert e.value.code == 2


def test_deprecated_command_name(tmp_path, capsys):
    cv2.imwrite(str(tmp_path / "a.png"), syn.single_inputs(True)["shapes_64x48"])
    args = [str(tmp_path / "a.png"), "-o", str(tmp_path / "o.png")]
    assert cli.main(["dehazing.run_dehzing_using_dark_channel_prior", *args]) == 0
    assert ("dip-algo: dehazing.run_dehzing_using_dark_channel_prior is deprecated and will be removed in a "
            "future version; use dehazing.run_dehazing_using_dark_channel_prior") in capsys.readouterr().err
    old = cv2.imread(str(tmp_path / "o.png"))
    assert cli.main(["dehazing.run_dehazing_using_dark_channel_prior", *args]) == 0
    np.testing.assert_array_equal(cv2.imread(str(tmp_path / "o.png")), old)
