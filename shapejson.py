#!/usr/bin/env python3
"""Convert ShapeJSON scene files into Wavefront OBJ meshes."""

import argparse
import json
import math
import sys
from decimal import Decimal, DecimalException
from pathlib import Path
from typing import Any


_MIN_POSITIVE_NUMBER = Decimal("5e-324")
_MAX_NUMBER = Decimal("1.7976931348623157e308")


class ShapeJSONError(ValueError):
    """An input or geometry error with a stable code and JSON Pointer path."""

    def __init__(self, code: str, path: str | None, message: str):
        super().__init__(message)
        self.code = code
        self.path = path
        self.message = message

    def as_dict(self) -> dict[str, str | None]:
        return {"code": self.code, "path": self.path, "message": self.message}


class _ObjectPairs:
    """Retain parsed object pairs so duplicate keys can be detected with paths."""

    def __init__(self, pairs: list[tuple[str, Any]]):
        self.pairs = pairs


def _pointer(parent: str, token: str | int) -> str:
    escaped = str(token).replace("~", "~0").replace("/", "~1")
    return f"{parent}/{escaped}"


def _materialize_json(value: Any, path: str = "") -> Any:
    if isinstance(value, _ObjectPairs):
        result = {}
        for key, child in value.pairs:
            child_path = _pointer(path, key)
            if key in result:
                raise ShapeJSONError(
                    "duplicate_key", child_path, f"duplicate object key {key!r}"
                )
            result[key] = _materialize_json(child, child_path)
        return result
    if isinstance(value, list):
        return [_materialize_json(child, _pointer(path, index))
                for index, child in enumerate(value)]
    return value


def _invalid_constant(value: str) -> None:
    raise ShapeJSONError(
        "invalid_json", None, f"'{value}' is not a valid JSON number"
    )


def _parse_decimal(value: str) -> Decimal:
    try:
        return Decimal(value)
    except DecimalException as exc:
        raise ShapeJSONError(
            "invalid_number", None, "number is outside the supported range"
        ) from exc


def _number(value: Any, path: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ShapeJSONError("invalid_type", path, "expected a JSON number")

    try:
        exact_value = value if isinstance(value, Decimal) else Decimal(str(value))
    except (ValueError, ArithmeticError) as exc:
        raise ShapeJSONError("invalid_number", path, "number is invalid") from exc
    if not exact_value.is_finite():
        raise ShapeJSONError("invalid_number", path, "number must be finite")
    if exact_value < -_MAX_NUMBER or exact_value > _MAX_NUMBER:
        raise ShapeJSONError("invalid_number", path, "number is outside the supported range")
    if positive and (exact_value <= 0 or exact_value < _MIN_POSITIVE_NUMBER):
        raise ShapeJSONError(
            "invalid_number", path, "number must be at least 5e-324"
        )

    try:
        result = float(exact_value)
    except (OverflowError, ValueError) as exc:
        raise ShapeJSONError(
            "invalid_number", path, "number is outside the supported range"
        ) from exc
    if not math.isfinite(result):
        raise ShapeJSONError("invalid_number", path, "number must be finite")
    if positive and result <= 0:
        raise ShapeJSONError("invalid_number", path, "number must be greater than 0")
    return result


def _position(shape: dict[str, Any], shape_path: str) -> tuple[float, float, float]:
    value = shape.get("position")
    path = _pointer(shape_path, "position")
    if not isinstance(value, dict):
        raise ShapeJSONError("invalid_type", path, "expected an object with x, y, and z")

    coordinates = []
    for axis in ("x", "y", "z"):
        axis_path = _pointer(path, axis)
        if axis not in value:
            raise ShapeJSONError("missing_property", axis_path, "required field is missing")
        coordinates.append(_number(value[axis], axis_path))

    for field in sorted(set(value) - {"x", "y", "z"}):
        raise ShapeJSONError(
            "unknown_property", _pointer(path, field), "property is not allowed"
        )
    return coordinates[0], coordinates[1], coordinates[2]


def _validate_shape(shape: Any, index: int) -> dict[str, Any]:
    path = _pointer("/shapes", index)
    if not isinstance(shape, dict):
        raise ShapeJSONError("invalid_type", path, "expected a shape object")

    kind = shape.get("type")
    type_path = _pointer(path, "type")
    if not isinstance(kind, str):
        if "type" not in shape:
            raise ShapeJSONError("missing_property", type_path, "required field is missing")
        raise ShapeJSONError("invalid_type", type_path, "expected a string")
    if kind not in ("box", "cylinder"):
        raise ShapeJSONError(
            "unsupported_shape", type_path,
            f"unsupported shape type {kind!r}; expected 'box' or 'cylinder'",
        )

    dimensions = ("width", "height", "depth") if kind == "box" else ("radius", "height")
    required = {"type", "position", *dimensions}
    for field in sorted(required - set(shape)):
        raise ShapeJSONError(
            "missing_property", _pointer(path, field), "required field is missing"
        )
    for field in sorted(set(shape) - required):
        raise ShapeJSONError(
            "unknown_property", _pointer(path, field), "property is not allowed"
        )

    parsed = {"type": kind, "position": _position(shape, path)}
    for field in dimensions:
        parsed[field] = _number(
            shape[field], _pointer(path, field), positive=True
        )
    return parsed


def parse_document(data: Any) -> list[dict[str, Any]]:
    """Validate a decoded ShapeJSON document and return normalized shapes."""
    if not isinstance(data, dict):
        raise ShapeJSONError("invalid_document", "", "expected a JSON object")
    if "shapes" not in data:
        raise ShapeJSONError("missing_property", "/shapes", "required field is missing")
    for field in sorted(set(data) - {"shapes"}):
        raise ShapeJSONError("unknown_property", _pointer("", field), "property is not allowed")
    if not isinstance(data["shapes"], list):
        raise ShapeJSONError("invalid_type", "/shapes", "expected an array")
    if not data["shapes"]:
        raise ShapeJSONError("invalid_value", "/shapes", "array must contain at least one shape")
    return [_validate_shape(shape, index) for index, shape in enumerate(data["shapes"])]


def load_shapes(path: Path) -> list[dict[str, Any]]:
    """Read and validate a ShapeJSON file."""
    try:
        with path.open("r", encoding="utf-8-sig") as source:
            data = json.load(
                source,
                object_pairs_hook=_ObjectPairs,
                parse_int=_parse_decimal,
                parse_float=_parse_decimal,
                parse_constant=_invalid_constant,
            )
    except ShapeJSONError:
        raise
    except json.JSONDecodeError as exc:
        raise ShapeJSONError(
            "invalid_json", None,
            f"invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}",
        ) from exc
    except UnicodeDecodeError as exc:
        raise ShapeJSONError("invalid_utf8", None, "input is not valid UTF-8") from exc
    except (ValueError, RecursionError) as exc:
        raise ShapeJSONError("invalid_json", None, f"invalid JSON: {exc}") from exc
    except FileNotFoundError as exc:
        raise ShapeJSONError("input_not_found", None, f"input file not found: {path}") from exc
    except OSError as exc:
        raise ShapeJSONError("input_io_error", None, f"could not read input file: {exc}") from exc
    try:
        return parse_document(_materialize_json(data))
    except RecursionError as exc:
        raise ShapeJSONError("invalid_json", None, "JSON nesting is too deep") from exc


def _box(
    shape: dict[str, Any], first_index: int
) -> tuple[list[tuple[float, float, float]], list[tuple[int, ...]]]:
    x, y, z = shape["position"]
    width, height, depth = shape["width"], shape["height"], shape["depth"]
    signs = (
        (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
        (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
    )
    vertices = [
        (x + sx * width / 2, y + sy * height / 2, z + sz * depth / 2)
        for sx, sy, sz in signs
    ]
    face_offsets = (
        (0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
        (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7),
    )
    faces = [tuple(first_index + offset for offset in face) for face in face_offsets]
    return vertices, faces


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
    # The XZ ring runs clockwise when viewed from +Y, so it faces down.
    # Reverse the top ring so each cap faces away from the cylinder.
    faces = [bottom, tuple(reversed(top))]
    for segment in range(segments):
        following = (segment + 1) % segments
        faces.append((
            first_index + segment,
            first_index + segments + segment,
            first_index + segments + following,
            first_index + following,
        ))
    return vertices, faces


def _polygon_has_area(points: list[tuple[float, float, float]]) -> bool:
    """Check polygon area after scaling, avoiding overflow in cross products."""
    origin = points[0]
    relative = [tuple(point[axis] - origin[axis] for axis in range(3)) for point in points]
    if any(not math.isfinite(value) for point in relative for value in point):
        return False
    scale = max(abs(value) for point in relative for value in point)
    if scale == 0:
        return False
    normalized = [tuple(value / scale for value in point) for point in relative]
    normal = [0.0, 0.0, 0.0]
    for current, following in zip(normalized, normalized[1:] + normalized[:1]):
        normal[0] += (current[1] - following[1]) * (current[2] + following[2])
        normal[1] += (current[2] - following[2]) * (current[0] + following[0])
        normal[2] += (current[0] - following[0]) * (current[1] + following[1])
    return any(component != 0 for component in normal)


def _validate_geometry(
    shape_number: int,
    vertices: list[tuple[float, float, float]],
    faces: list[tuple[int, ...]],
    first_index: int,
) -> None:
    path = _pointer("/shapes", shape_number - 1)
    if not all(math.isfinite(coordinate) for vertex in vertices for coordinate in vertex):
        raise ShapeJSONError(
            "invalid_geometry", path, "dimensions and position produce non-finite coordinates"
        )
    local_vertices = {first_index + offset: vertex for offset, vertex in enumerate(vertices)}
    for face_number, face in enumerate(faces):
        points = [local_vertices[index] for index in face]
        if not _polygon_has_area(points):
            raise ShapeJSONError(
                "invalid_geometry", path,
                f"generated face {face_number} has zero area at the supported numeric precision",
            )


def geometry_bounds(
    shape: dict[str, Any],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return the axis-aligned bounds for a normalized primitive."""
    if shape["type"] == "box":
        vertices, faces = _box(shape, 1)
    else:
        vertices, faces = _cylinder(shape, 1)
    _validate_geometry(1, vertices, faces, 1)
    minimum = tuple(min(vertex[axis] for vertex in vertices) for axis in range(3))
    maximum = tuple(max(vertex[axis] for vertex in vertices) for axis in range(3))
    return minimum, maximum


def _format_number(value: float) -> str:
    """Use Python's shortest round-trip float spelling; canonicalize zero."""
    if value == 0:
        return "0"
    return repr(value)


def to_obj(shapes: list[dict[str, Any]]) -> str:
    """Build OBJ text with validated, outward-facing polygons and 1-based indices."""
    lines = ["# Generated by ShapeJSON"]
    next_index = 1
    for shape_number, shape in enumerate(shapes, 1):
        lines.append(f"o shape_{shape_number}_{shape['type']}")
        if shape["type"] == "box":
            vertices, faces = _box(shape, next_index)
        else:
            vertices, faces = _cylinder(shape, next_index)
        _validate_geometry(shape_number, vertices, faces, next_index)
        lines.extend(
            "v " + " ".join(_format_number(coordinate) for coordinate in vertex)
            for vertex in vertices
        )
        lines.extend("f " + " ".join(str(index) for index in face) for face in faces)
        next_index += len(vertices)
    return "\n".join(lines) + "\n"


def _write_error(error: ShapeJSONError, error_format: str) -> None:
    if error_format == "json":
        response = {"ok": False, "errors": [error.as_dict()]}
        print(json.dumps(response, ensure_ascii=False, indent=2), file=sys.stderr)
    else:
        location = f" at {error.path}" if error.path else ""
        print(f"shapejson: error [{error.code}]{location}: {error.message}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert a ShapeJSON file into Wavefront OBJ geometry."
    )
    parser.add_argument("input", type=Path, help="path to the ShapeJSON input file")
    parser.add_argument(
        "-o", "--output", type=Path, required=True,
        help="path for the OBJ output file",
    )
    parser.add_argument(
        "--error-format", choices=("text", "json"), default="text",
        help="format for input and geometry errors (default: text)",
    )
    args = parser.parse_args(argv)

    try:
        shapes = load_shapes(args.input)
        obj_text = to_obj(shapes)
    except ShapeJSONError as exc:
        _write_error(exc, args.error_format)
        return 1

    try:
        args.output.write_text(obj_text, encoding="utf-8", newline="\n")
    except OSError as exc:
        error = ShapeJSONError("output_io_error", None, f"could not write output file: {exc}")
        _write_error(error, args.error_format)
        return 1

    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
