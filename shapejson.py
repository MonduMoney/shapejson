#!/usr/bin/env python3
"""Convert simple ShapeJSON files into Wavefront OBJ meshes."""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


def _number(value: Any, field: str, *, positive: bool = False) -> float:
    """Return a finite number, rejecting booleans and invalid dimensions."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"'{field}' must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"'{field}' must be a finite number")
    if positive and result <= 0:
        raise ValueError(f"'{field}' must be greater than 0")
    return result


def _position(shape: dict[str, Any], index: int) -> tuple[float, float, float]:
    value = shape.get("position")
    if not isinstance(value, dict):
        raise ValueError(f"shape {index}: 'position' must be an object with x, y, and z")
    result = []
    for axis in ("x", "y", "z"):
        if axis not in value:
            raise ValueError(f"shape {index}: position is missing '{axis}'")
        result.append(_number(value[axis], f"position.{axis}"))
    extra = set(value) - {"x", "y", "z"}
    if extra:
        raise ValueError(f"shape {index}: unknown position field(s): {', '.join(sorted(extra))}")
    return result[0], result[1], result[2]


def _validate_shape(shape: Any, index: int) -> dict[str, Any]:
    if not isinstance(shape, dict):
        raise ValueError(f"shape {index} must be an object")
    kind = shape.get("type")
    if kind not in ("box", "cylinder"):
        raise ValueError(f"shape {index}: unsupported shape type {kind!r}; supported types are 'box' and 'cylinder'")
    required = {"type", "position", "width", "height", "depth"} if kind == "box" else {"type", "position", "radius", "height"}
    missing = required - set(shape)
    extra = set(shape) - required
    if missing:
        raise ValueError(f"shape {index}: missing required field(s): {', '.join(sorted(missing))}")
    if extra:
        raise ValueError(f"shape {index}: unknown field(s): {', '.join(sorted(extra))}")
    parsed = {"type": kind, "position": _position(shape, index)}
    for field in sorted(required - {"type", "position"}):
        parsed[field] = _number(shape[field], f"shape {index} {field}", positive=True)
    return parsed


def load_shapes(path: Path) -> list[dict[str, Any]]:
    """Read and validate a ShapeJSON document."""
    try:
        with path.open("r", encoding="utf-8") as source:
            data = json.load(source)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"input is not valid UTF-8: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("the document must be a JSON object containing a 'shapes' array")
    if set(data) != {"shapes"}:
        missing = "'shapes' is required" if "shapes" not in data else f"unknown top-level field(s): {', '.join(sorted(set(data) - {'shapes'}))}"
        raise ValueError(missing)
    if not isinstance(data["shapes"], list) or not data["shapes"]:
        raise ValueError("'shapes' must be a non-empty array")
    return [_validate_shape(shape, i) for i, shape in enumerate(data["shapes"], start=1)]


def _box(shape: dict[str, Any], first: int) -> tuple[list[tuple[float, float, float]], list[tuple[int, ...]]]:
    x, y, z = shape["position"]
    w, h, d = shape["width"], shape["height"], shape["depth"]
    # Position is the center; width, height, and depth extend along X, Y, and Z.
    vertices = [(x + sx * w / 2, y + sy * h / 2, z + sz * d / 2)
                for sx, sy, sz in ((-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),
                                   (-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1))]
    faces = [(first+0,first+3,first+2,first+1), (first+4,first+5,first+6,first+7),
             (first+0,first+1,first+5,first+4), (first+1,first+2,first+6,first+5),
             (first+2,first+3,first+7,first+6), (first+3,first+0,first+4,first+7)]
    return vertices, faces


def _cylinder(shape: dict[str, Any], first: int, segments: int = 24) -> tuple[list[tuple[float, float, float]], list[tuple[int, ...]]]:
    x, y, z = shape["position"]
    radius, height = shape["radius"], shape["height"]
    vertices = []
    for yy in (y - height / 2, y + height / 2):
        for i in range(segments):
            angle = 2 * math.pi * i / segments
            vertices.append((x + radius * math.cos(angle), yy, z + radius * math.sin(angle)))
    bottom = tuple(first + i for i in range(segments))
    top = tuple(first + segments + i for i in range(segments))
    faces = [tuple(reversed(bottom)), top]
    for i in range(segments):
        nxt = (i + 1) % segments
        faces.append((first+i, first+segments+i, first+segments+nxt, first+nxt))
    return vertices, faces


def to_obj(shapes: list[dict[str, Any]]) -> str:
    """Build OBJ text with 1-based indices and outward-facing polygons."""
    lines = ["# Generated by ShapeJSON"]
    next_index = 1
    for shape_number, shape in enumerate(shapes, start=1):
        lines.append(f"o shape_{shape_number}_{shape['type']}")
        vertices, faces = (_box(shape, next_index) if shape["type"] == "box"
                           else _cylinder(shape, next_index))
        lines.extend(f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in vertices)
        lines.extend("f " + " ".join(str(index) for index in face) for face in faces)
        next_index += len(vertices)
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert a ShapeJSON file to Wavefront OBJ.")
    parser.add_argument("input", type=Path, help="path to the ShapeJSON input file")
    parser.add_argument("-o", "--output", type=Path, required=True, help="path for the OBJ output file")
    args = parser.parse_args(argv)
    try:
        shapes = load_shapes(args.input)
        args.output.write_text(to_obj(shapes), encoding="utf-8")
    except (OSError, ValueError) as exc:
        print(f"shapejson: error: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
