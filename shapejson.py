#!/usr/bin/env python3
"""Convert simple ShapeJSON files into Wavefront OBJ meshes."""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


def _number(value: Any, field: str, *, positive: bool = False) -> float:
    """Validate and convert a JSON number to a finite Python float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"'{field}' must be a number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"'{field}' must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"'{field}' must be a finite number")
    if positive and result <= 0:
        raise ValueError(f"'{field}' must be greater than 0")
    return result


def _position(shape: dict[str, Any], index: int) -> tuple[float, float, float]:
    value = shape.get("position")
    if not isinstance(value, dict):
        raise ValueError(f"shape {index}: 'position' must be an object with x, y, and z")

    coordinates = []
    for axis in ("x", "y", "z"):
        if axis not in value:
            raise ValueError(f"shape {index}: position is missing '{axis}'")
        coordinates.append(_number(value[axis], f"shape {index} position.{axis}"))

    extra = set(value) - {"x", "y", "z"}
    if extra:
        names = ", ".join(sorted(extra))
        raise ValueError(f"shape {index}: unknown position field(s): {names}")
    return coordinates[0], coordinates[1], coordinates[2]


def _validate_shape(shape: Any, index: int) -> dict[str, Any]:
    if not isinstance(shape, dict):
        raise ValueError(f"shape {index} must be an object")

    kind = shape.get("type")
    if kind not in ("box", "cylinder"):
        raise ValueError(
            f"shape {index}: unsupported shape type {kind!r}; "
            "supported types are 'box' and 'cylinder'"
        )

    dimensions = {"width", "height", "depth"} if kind == "box" else {"radius", "height"}
    required = {"type", "position"} | dimensions
    missing = required - set(shape)
    if missing:
        names = ", ".join(sorted(missing))
        raise ValueError(f"shape {index}: missing required field(s): {names}")
    extra = set(shape) - required
    if extra:
        names = ", ".join(sorted(extra))
        raise ValueError(f"shape {index}: unknown field(s): {names}")

    parsed = {"type": kind, "position": _position(shape, index)}
    for field in sorted(dimensions):
        parsed[field] = _number(shape[field], f"shape {index} {field}", positive=True)
    return parsed


def load_shapes(path: Path) -> list[dict[str, Any]]:
    """Read and validate a ShapeJSON document from *path*."""
    try:
        with path.open("r", encoding="utf-8-sig") as source:
            data = json.load(source)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"input is not valid UTF-8: {exc}") from exc
    except ValueError as exc:
        # Includes JSON's integer conversion limit for extremely long number tokens.
        raise ValueError(f"invalid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("the document must be a JSON object containing a 'shapes' array")
    if "shapes" not in data:
        raise ValueError("the document is missing required field 'shapes'")
    extra = set(data) - {"shapes"}
    if extra:
        names = ", ".join(sorted(extra))
        raise ValueError(f"unknown top-level field(s): {names}")
    if not isinstance(data["shapes"], list) or not data["shapes"]:
        raise ValueError("'shapes' must be a non-empty array")
    return [_validate_shape(shape, index) for index, shape in enumerate(data["shapes"], 1)]


def _box(
    shape: dict[str, Any], first_index: int
) -> tuple[list[tuple[float, float, float]], list[tuple[int, ...]]]:
    x, y, z = shape["position"]
    width, height, depth = shape["width"], shape["height"], shape["depth"]
    # Position is the center; width, height, and depth extend along X, Y, and Z.
    signs = (
        (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
        (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
    )
    vertices = [
        (x + sx * width / 2, y + sy * height / 2, z + sz * depth / 2)
        for sx, sy, sz in signs
    ]
    faces = (
        (0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
        (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7),
    )
    return vertices, [tuple(first_index + offset for offset in face) for face in faces]


def _cylinder(
    shape: dict[str, Any], first_index: int, segments: int = 24
) -> tuple[list[tuple[float, float, float]], list[tuple[int, ...]]]:
    x, y, z = shape["position"]
    radius, height = shape["radius"], shape["height"]
    vertices = []
    for ring_y in (y - height / 2, y + height / 2):
        for segment in range(segments):
            angle = 2 * math.pi * segment / segments
            vertices.append((
                x + radius * math.cos(angle),
                ring_y,
                z + radius * math.sin(angle),
            ))

    bottom = tuple(first_index + segment for segment in range(segments))
    top = tuple(first_index + segments + segment for segment in range(segments))
    faces = [tuple(reversed(bottom)), top]
    for segment in range(segments):
        following = (segment + 1) % segments
        faces.append((
            first_index + segment,
            first_index + segments + segment,
            first_index + segments + following,
            first_index + following,
        ))
    return vertices, faces


def to_obj(shapes: list[dict[str, Any]]) -> str:
    """Build OBJ text with outward-facing polygons and 1-based indices."""
    lines = ["# Generated by ShapeJSON"]
    next_index = 1
    for shape_number, shape in enumerate(shapes, 1):
        lines.append(f"o shape_{shape_number}_{shape['type']}")
        if shape["type"] == "box":
            vertices, faces = _box(shape, next_index)
        else:
            vertices, faces = _cylinder(shape, next_index)

        if not all(math.isfinite(coordinate) for vertex in vertices for coordinate in vertex):
            raise ValueError(f"shape {shape_number}: dimensions and position produce non-finite coordinates")
        # str(float) keeps enough significant digits to round-trip Python floats.
        lines.extend("v " + " ".join(str(coordinate) for coordinate in vertex) for vertex in vertices)
        lines.extend("f " + " ".join(str(index) for index in face) for face in faces)
        next_index += len(vertices)
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert a ShapeJSON file into Wavefront OBJ geometry."
    )
    parser.add_argument("input", type=Path, help="path to the ShapeJSON input file")
    parser.add_argument(
        "-o", "--output", type=Path, required=True,
        help="path for the OBJ output file",
    )
    args = parser.parse_args(argv)

    try:
        shapes = load_shapes(args.input)
        obj_text = to_obj(shapes)
        args.output.write_text(obj_text, encoding="utf-8", newline="\n")
    except (OSError, ValueError) as exc:
        print(f"shapejson: error: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
