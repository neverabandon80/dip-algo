"""Command line interface: ``dip-algo <module>.<function> INPUT... -o OUTPUT [--option value ...]``.

Nothing is written by hand per algorithm. The commands are the public functions of the
algorithm modules; inputs and options come from the function signatures, the Config
dataclasses, their type hints and their docstrings:

* An array argument described as ``uint8`` is an input image file (a BGR one if the text says
  ``BGR``, otherwise gray). An ``int32``/``float32`` ``(H, W)`` array is a ``.npy`` input file.
  Functions that need any other array are not commands.
* Every other argument and every Config field the function uses is an option. Fields with
  ``metadata={"cli": False}`` are left out.
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import functools
import importlib
import inspect
import json
import os
import pkgutil
import re
import sys
import types
import typing
from pathlib import Path

import cv2
import numpy as np

from . import __path__ as _PACKAGE_PATH
from . import __version__

# Arguments that take the file of another argument, as the original's driver passes the same
# frame several times: command -> {argument: argument whose file is used}.
SAME_FILE = {
    "blob_center_prediction.predict_blob_center_using_kalman":
        {"cur_show_image": "image", "predict_show_image": "image"},
    "hog_feature.extract_hog_feature": {"image2": "image1"},
    "image_labeling.analyze_blobs": {"color_copy_image": "color_image", "gray_image": "color_image"},
    "kanade_lucas_tomasi_tracker.run_klt_tracker": {"ref_image": "ref_gray", "tar_image": "tar_gray"},
    "template_matching.run_template_matching_using_ncc": {"display": "image"},
    "template_matching.run_template_matching_using_ngc": {"display": "image"},
}

USAGE = """\
usage: dip-algo list
       dip-algo <module>.<function> --help
       dip-algo <module>.<function> INPUT... -o OUTPUT [--option value ...]

Digital Image Processing algorithm collection. "dip-algo list" prints every algorithm.
"""

EPILOG = """\
inputs:
  Image files are read as 8-bit. For a gray input, a color file is converted with the
  integer Y formula of the original program (color_conversion.extract_y_channel_in_rgb).
  For a color input, a gray file is repeated in the three channels.

outputs:
  One image is written to OUTPUT; several images are written next to it as
  OUTPUT_<name>. Numbers, coordinates and tables are written to OUTPUT with the extension
  .json, and per-pixel arrays that are not images (labels, flow) to OUTPUT_<name>.npy.
  Existing files are overwritten. Use a lossless format such as PNG to keep exact values.

option values:
  Tuples are comma separated: --color 0,0,255. Write a value that starts with a minus
  sign as --option=-1,2. Boolean options have a --no- form.
"""


# ------------------------------------------------------------------------- docstrings
def _doc_section(obj, section):
    """``{name: text}`` of the ``Args:`` or ``Attributes:`` section of a docstring."""
    texts, names, inside = {}, [], False
    for line in inspect.cleandoc(obj.__doc__ or "").splitlines():
        if re.fullmatch(r"\w+:", line):
            inside, names = line == section + ":", []
        elif inside and (m := re.match(r"    (\w[\w, ]*): (.*)", line)):
            names = m[1].split(", ")
            texts.update(dict.fromkeys(names, m[2]))
        elif inside and line.startswith("      "):
            for n in names:
                texts[n] += " " + line.strip()
    return texts


def _plain(text):
    """Docstring markup removed."""
    return re.sub(r":\w+:`~?([^`]*)`", r"\1", text).replace("``", "")


def _result_names(fn, count):
    """Names of a returned tuple from the ``Returns:`` text ``(a, b)``, otherwise 1, 2, ..."""
    returns = inspect.cleandoc(fn.__doc__ or "").partition("\nReturns:\n")[2].partition("\n\n")[0]
    for found in re.findall(r"\(([a-z]\w*(?:, [a-z]\w*)*)\)", returns):
        if len(names := found.split(", ")) == count:
            return names
    return [str(k + 1) for k in range(count)]


# ---------------------------------------------------------------------------- commands
@dataclasses.dataclass
class Option:
    name: str  # argument or Config field
    type: object
    default: object  # inspect.Parameter.empty = required
    help: str
    in_config: bool = False

    @property
    def flag(self):
        return "--" + self.name.lower().replace("_", "-")


@dataclasses.dataclass
class Command:
    name: str
    fn: typing.Callable
    inputs: dict  # positional file arguments: name -> "gray", "color", "any" or "array"
    same_file: dict  # further image arguments: name -> (kind, name of the input)
    image_options: dict  # optional image arguments: name -> kind
    options: list
    config: type | None
    state: type | None  # state carried over consecutive frames


def _array_kind(text):
    if "uint8" in text:
        if "BGR" not in text:
            return "gray"
        return "any" if re.search(r"\bgray image", text) else "color"
    return "array" if re.match(r"(int32|float32) \(H, W\)", text) else None


@functools.lru_cache(maxsize=1)
def _module_functions(module):
    return {f.name: f for f in ast.parse(inspect.getsource(module)).body if isinstance(f, ast.FunctionDef)}


def _used_fields(fn, config):
    """Config fields read by ``fn`` or by the functions of its module that it refers to."""
    functions = _module_functions(sys.modules[fn.__module__])
    todo, seen, attributes = [fn.__name__], set(), set()
    while todo:
        name = todo.pop()
        seen.add(name)
        for node in ast.walk(functions[name]):
            if isinstance(node, ast.Attribute):
                attributes.add(node.attr)
            elif isinstance(node, ast.Name) and node.id in functions and node.id not in seen:
                todo.append(node.id)
    return [f for f in dataclasses.fields(config) if f.name in attributes and f.metadata.get("cli", True)]


def _optional(hint):
    """``X`` for ``X | None``, otherwise the hint itself."""
    if typing.get_origin(hint) in (types.UnionType, typing.Union):
        return next(a for a in typing.get_args(hint) if a is not type(None))
    return hint


def make_command(module, name) -> Command | None:
    """Command of a public function, ``None`` if its arguments cannot be given on a command line."""
    fn = getattr(module, name)
    command = f"{module.__name__.rpartition('.')[2]}.{name}"
    hints, docs = typing.get_type_hints(fn), _doc_section(fn, "Args")
    cmd = Command(command, fn, {}, {}, {}, [], None, None)
    same = SAME_FILE.get(command, {})
    for p in inspect.signature(fn).parameters.values():
        hint, text = _optional(hints[p.name]), docs.get(p.name, "")
        if hint is np.ndarray:
            kind = _array_kind(text)
            if kind is None:
                return None
            if p.name in same:
                cmd.same_file[p.name] = (kind, same[p.name])
            elif p.default is None:
                cmd.image_options[p.name] = kind
            else:
                cmd.inputs[p.name] = kind
        elif p.name == "config":
            cmd.config = hint
        elif p.name == "state":
            cmd.state = hint
        elif hint in (int, float, bool) or typing.get_origin(hint) in (typing.Literal, tuple) or hint is tuple:
            cmd.options.append(Option(p.name, hint, p.default, text))
        elif p.default is p.empty:
            return None
    if not cmd.inputs:
        return None
    if cmd.config:
        hints, docs = typing.get_type_hints(cmd.config), _doc_section(cmd.config, "Attributes")
        cmd.options += [Option(f.name, hints[f.name], f.default, docs.get(f.name, ""), True)
                        for f in _used_fields(fn, cmd.config)]
    return cmd


@functools.cache
def categories() -> dict[str, list[str]]:
    """``{subpackage: [module, ...]}`` of the algorithm modules (the top-level modules of the
    same names are deprecated aliases)."""
    return {c.name: [m.name for m in pkgutil.iter_modules([os.path.join(_PACKAGE_PATH[0], c.name)])]
            for c in pkgutil.iter_modules(_PACKAGE_PATH) if c.ispkg}


def module_names():
    return [m for modules in categories().values() for m in modules]


def _import(module_name):
    category = next(c for c, modules in categories().items() if module_name in modules)
    return importlib.import_module(f"{__package__}.{category}.{module_name}")


def _public_functions(module, aliases=False):
    """Public functions of a module; deprecated aliases (``deprecated_alias_of``) only on request."""
    return [n for n, f in vars(module).items()
            if inspect.isfunction(f) and n[0] != "_" and f.__module__ == module.__name__
            and (aliases or not hasattr(f, "deprecated_alias_of"))]


def commands(module_name) -> dict[str, Command]:
    """All commands of a module."""
    module = _import(module_name)
    found = [make_command(module, n) for n in _public_functions(module)]
    return {c.name: c for c in found if c}


def find_command(name) -> Command | None:
    """Command called ``<module>.<function>``."""
    module_name, _, function = name.partition(".")
    if module_name not in module_names():
        return None
    module = _import(module_name)
    if function not in _public_functions(module, aliases=True):
        return None
    new = getattr(getattr(module, function), "deprecated_alias_of", None)
    if new:
        print(f"dip-algo: {module_name}.{function} is deprecated and will be removed in a future version; "
              f"use {module_name}.{new}", file=sys.stderr)
        function = new
    return make_command(module, function)


# ------------------------------------------------------------------------------ parser
def _tuple(convert, text):
    return tuple(convert(v) for v in text.split(","))


def _add_option(parser, opt):
    kw = {"dest": opt.name, "default": argparse.SUPPRESS, "required": opt.default is inspect.Parameter.empty}
    hint = _optional(opt.type)
    if hint is bool:
        kind, kw["action"] = "true/false", argparse.BooleanOptionalAction
    elif typing.get_origin(hint) is typing.Literal:
        values = typing.get_args(hint)
        kind, kw["type"], kw["choices"] = type(values[0]).__name__, type(values[0]), values
    elif hint is tuple or typing.get_origin(hint) is tuple:
        item = type(opt.default[0]) if isinstance(opt.default, tuple) else typing.get_args(hint)[0]
        kind, kw["type"], kw["metavar"] = f"comma-separated {item.__name__}", functools.partial(_tuple, item), "A,B,..."
    else:
        kind, kw["type"], kw["metavar"] = hint.__name__, hint, hint.__name__.upper()
    if kw["required"]:
        default = "required"
    else:
        shown = ",".join(map(str, opt.default)) if isinstance(opt.default, tuple) else opt.default
        default = f"default: {shown}"
    kw["help"] = f"{_plain(opt.help)} ({kind}, {default})".strip().replace("%", "%%")
    parser.add_argument(opt.flag, **kw)


def make_parser(cmd: Command) -> argparse.ArgumentParser:
    doc = inspect.cleandoc(cmd.fn.__doc__ or "")
    description = re.split(r"\n(?:Args|Returns|Raises):\n", doc)[0].strip()
    parser = argparse.ArgumentParser(prog=f"dip-algo {cmd.name}", description=_plain(description), epilog=EPILOG,
                                     formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    docs = _doc_section(cmd.fn, "Args")
    for name in cmd.inputs:
        text = _plain(docs[name]).replace("%", "%%")
        if cmd.state:
            parser.add_argument(name, nargs="+", help=text + " Several files are consecutive frames.")
        else:
            parser.add_argument(name, help=text)
    parser.add_argument("-o", dest="output_file", metavar="OUTPUT", required=True, type=Path, help="output file")
    for name in cmd.image_options:
        parser.add_argument("--" + name.replace("_", "-"), dest=name, metavar="FILE", default=argparse.SUPPRESS,
                            help=_plain(docs[name]).replace("%", "%%"))
    for opt in cmd.options:
        _add_option(parser, opt)
    return parser


# ----------------------------------------------------------------------- input, output
def read_input(path, kind):
    """Read an image file (or a .npy file for ``kind`` "array") as the array a function expects."""
    if not Path(path).is_file():
        raise ValueError(f"no such file: {path}")
    if kind == "array":
        return np.load(path, allow_pickle=False)
    image = cv2.imread(str(path), cv2.IMREAD_ANYCOLOR)
    if image is None:
        raise ValueError(f"cannot read image: {path}")
    if kind == "gray" and image.ndim == 3:
        from .color.color_conversion import extract_y_channel_in_rgb

        return extract_y_channel_in_rgb(image)
    if kind == "color" and image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image


def to_json(value):
    """Plain JSON value of a result. NaN and infinities, which JSON lacks, become strings."""
    if isinstance(value, np.ndarray):
        if value.dtype.names:
            return [{n: to_json(row[n]) for n in value.dtype.names} for row in value.ravel()]
        return to_json(value.tolist())
    if isinstance(value, np.generic):
        return to_json(value.item())
    if hasattr(value, "_asdict"):
        return to_json(value._asdict())
    if dataclasses.is_dataclass(value):
        return to_json(vars(value))
    if isinstance(value, dict):
        return {k: to_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value


def _is_image(value):
    return (isinstance(value, np.ndarray) and value.dtype == np.uint8 and value.size > 0
            and (value.ndim == 2 or (value.ndim == 3 and value.shape[2] == 3)))


def _write_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise ValueError(f"cannot write image: {path}")


def write_results(fn, result, output: Path, size) -> tuple[dict, list[Path]]:
    """Write the images and per-pixel arrays of a result.

    Returns:
        The remaining values for the JSON file and the files written.
    """
    if isinstance(result, tuple) and hasattr(result, "_fields"):
        named = result._asdict()
        # A record of numbers is one result.
        named = named if any(isinstance(v, np.ndarray) for v in result) else {"result": result}
    elif isinstance(result, tuple):
        named = dict(zip(_result_names(fn, len(result)), result))
    else:
        named = {"result": result}
    images = {n: v for n, v in named.items() if _is_image(v)}
    values, files = {}, []
    for name, value in named.items():
        if name in images:
            path = output if len(images) == 1 else output.with_name(f"{output.stem}_{name}{output.suffix}")
            _write_image(path, value)
        elif isinstance(value, np.ndarray) and value.ndim >= 2 and value.shape[:2] == size and not value.dtype.names:
            path = output.with_name(f"{output.stem}_{name}.npy")
            np.save(path, value)
        else:
            values[name] = to_json(value)
            continue
        files.append(path)
    return values, files


def _arguments(cmd, args, files):
    """Array arguments of the function from the input files."""
    arrays = {n: read_input(files[n], kind) for n, kind in cmd.inputs.items()}
    arrays |= {n: read_input(files[source], kind) for n, (kind, source) in cmd.same_file.items()}
    return arrays | {n: read_input(args[n], kind) for n, kind in cmd.image_options.items() if n in args}


def run(cmd: Command, args: dict) -> list[Path]:
    """Run a command with parsed arguments; returns the files written."""
    output = args["output_file"]
    kwargs = {o.name: args[o.name] for o in cmd.options if o.name in args and not o.in_config}
    if cmd.config:
        kwargs["config"] = cmd.config(**{o.name: args[o.name] for o in cmd.options if o.name in args and o.in_config})
    if cmd.state:
        kwargs["state"] = cmd.state.fresh(kwargs["config"])
        (source,) = cmd.inputs
        frames = [(output.with_name(f"{output.stem}_{k:03d}{output.suffix}"), {source: f})
                  for k, f in enumerate(args[source], 1)]
    else:
        frames = [(output, {n: args[n] for n in cmd.inputs})]
    all_values, files = [], []
    for path, inputs in frames:
        arrays = _arguments(cmd, args, inputs)
        size = next(iter(arrays.values())).shape[:2]
        values, written = write_results(cmd.fn, cmd.fn(**arrays, **kwargs), path, size)
        all_values.append(values)
        files += written
    if any(all_values):
        path = output.with_suffix(".json")
        path.write_text(json.dumps({"frames": all_values} if cmd.state else all_values[0], indent=1) + "\n")
        files.append(path)
    return files


# -------------------------------------------------------------------------------- main
def _print_list():
    for category, modules in categories().items():
        print(f"[{category}]")
        for module in modules:
            print(module)
            for name, cmd in commands(module).items():
                summary = inspect.cleandoc(cmd.fn.__doc__ or "").split("\n\n")[0].replace("\n", " ")
                print(f"  {name}\n      {_plain(summary)}")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(USAGE, end="")
        return 0 if argv else 2
    if argv[0] == "--version":
        print(f"dip-algo {__version__}")
        return 0
    if argv[0] == "list":
        _print_list()
        return 0
    cmd = find_command(argv[0])
    if cmd is None:
        print(f'dip-algo: unknown algorithm "{argv[0]}" (see "dip-algo list")', file=sys.stderr)
        return 2
    args = vars(make_parser(cmd).parse_args(argv[1:]))
    try:
        files = run(cmd, args)
    except (ValueError, OSError, cv2.error) as e:
        print(f"dip-algo: error: {e}", file=sys.stderr)
        return 1
    for path in files:
        print(path)
    return 0


def entry_point():
    """Console script ``dip-algo``."""
    try:
        code = main()
        sys.stdout.flush()
    except BrokenPipeError:  # e.g. "dip-algo list | head"
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        code = 1
    sys.exit(code)


if __name__ == "__main__":
    entry_point()
