import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import shapejson


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "shapejson.py"
SCHEMA_PATH = ROOT / "schemas" / "shapejson-v1.schema.json"


def box(position=(0, 0, 0), width=2, height=4, depth=6):
    return {
        "type": "box",
        "position": {"x": position[0], "y": position[1], "z": position[2]},
        "width": width,
        "height": height,
        "depth": depth,
    }


def cylinder(position=(0, 0, 0), radius=1, height=2):
    return {
        "type": "cylinder",
        "position": {"x": position[0], "y": position[1], "z": position[2]},
        "radius": radius,
        "height": height,
    }


def obj_records(text):
    vertices = [line for line in text.splitlines() if line.startswith("v ")]
    faces = [line for line in text.splitlines() if line.startswith("f ")]
    return vertices, faces


def coordinates(vertex_line):
    return tuple(float(value) for value in vertex_line.split()[1:])


def face_points(face_line, vertices):
    return [coordinates(vertices[int(index) - 1]) for index in face_line.split()[1:]]


def polygon_normal(points):
    normal = [0.0, 0.0, 0.0]
    for current, following in zip(points, points[1:] + points[:1]):
        normal[0] += (current[1] - following[1]) * (current[2] + following[2])
        normal[1] += (current[2] - following[2]) * (current[0] + following[0])
        normal[2] += (current[0] - following[0]) * (current[1] + following[1])
    return tuple(normal)


class ShapeJSONTests(unittest.TestCase):
    def test_box_geometry_counts_indices_winding_area_and_bounds(self):
        shape = shapejson.parse_document({"shapes": [box(position=(10, -2, 3))]})[0]
        vertices, faces = obj_records(shapejson.to_obj([shape]))
        self.assertEqual((len(vertices), len(faces)), (8, 6))
        self.assert_valid_indices(faces, len(vertices))
        self.assert_face_winding_and_area(vertices, faces, shape)
        self.assertEqual(shapejson.geometry_bounds(shape), ((9.0, -4.0, 0.0), (11.0, 0.0, 6.0)))

    def test_cylinder_geometry_counts_indices_winding_area_and_bounds(self):
        shape = shapejson.parse_document({
            "shapes": [cylinder(position=(2, 3, -1), radius=1.5, height=4)]
        })[0]
        vertices, faces = obj_records(shapejson.to_obj([shape]))
        self.assertEqual((len(vertices), len(faces)), (48, 26))
        self.assertTrue(all(len(face.split()) == 5 for face in faces[2:]))
        self.assertEqual(len(faces[0].split()) - 1, 24)
        self.assertEqual(len(faces[1].split()) - 1, 24)
        self.assert_valid_indices(faces, len(vertices))
        self.assert_face_winding_and_area(vertices, faces, shape)
        minimum, maximum = shapejson.geometry_bounds(shape)
        for actual, expected in zip(minimum + maximum, (0.5, 1.0, -2.5, 3.5, 5.0, 0.5)):
            self.assertAlmostEqual(actual, expected, places=12)

    def test_multiple_shapes_have_correct_global_indices(self):
        shapes = shapejson.parse_document({"shapes": [box(), cylinder()]})
        vertices, faces = obj_records(shapejson.to_obj(shapes))
        self.assertEqual((len(vertices), len(faces)), (56, 32))
        self.assertIn("f 9 33 34 10", faces)
        self.assert_valid_indices(faces, len(vertices))

    def test_number_format_is_explicit_and_repeated_output_is_identical(self):
        shape = shapejson.parse_document({
            "shapes": [box(position=(10.125, -2.5, 0.125), width=0.0000002,
                           height=3.25, depth=4)]
        })[0]
        first = shapejson.to_obj([shape])
        second = shapejson.to_obj([shape])
        self.assertEqual(first, second)
        self.assertIn("v 10.1249999 -4.125 -1.875", first)
        self.assertIn("v 0 -1.0 -1.0", shapejson.to_obj([
            shapejson.parse_document({"shapes": [box(position=(1, 0, 0), width=2,
                                                       height=2, depth=2)]})[0]
        ]))

    def test_collapsed_geometry_is_rejected_with_pointer(self):
        shape = shapejson.parse_document({
            "shapes": [box(position=(1e16, 0, 0), width=1, height=1, depth=1)]
        })[0]
        with self.assertRaises(shapejson.ShapeJSONError) as caught:
            shapejson.to_obj([shape])
        self.assertEqual(caught.exception.code, "invalid_geometry")
        self.assertEqual(caught.exception.path, "/shapes/0")

    def test_non_finite_computed_geometry_is_rejected(self):
        shape = shapejson.parse_document({
            "shapes": [box(position=(1.7e308, 0, 0), width=1.7e308)]
        })[0]
        with self.assertRaisesRegex(shapejson.ShapeJSONError, "non-finite coordinates"):
            shapejson.to_obj([shape])

    def test_example_table_remains_valid(self):
        shapes = shapejson.load_shapes(ROOT / "examples" / "table.json")
        self.assertEqual(len(shapes), 5)
        self.assertTrue(all(shape["type"] == "box" for shape in shapes))

    def test_schema_is_valid_json_and_describes_v1_fields(self):
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        self.assertEqual(
            schema["$schema"], "https://json-schema.org/draft/2020-12/schema"
        )
        self.assertEqual(schema["required"], ["shapes"])
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(
            set(schema["$defs"]), {"position", "positiveDimension", "box", "cylinder"}
        )

    def test_duplicate_json_keys_are_rejected_at_pointer(self):
        content = (
            '{"shapes":[{"type":"box","type":"cylinder",'
            '"position":{"x":0,"y":0,"z":0},"radius":1,"height":1}]}'
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.json"
            path.write_text(content, encoding="utf-8")
            with self.assertRaises(shapejson.ShapeJSONError) as caught:
                shapejson.load_shapes(path)
        self.assertEqual(caught.exception.code, "duplicate_key")
        self.assertEqual(caught.exception.path, "/shapes/0/type")

    def test_json_syntax_error_has_stable_code(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text('{"shapes": [', encoding="utf-8")
            with self.assertRaises(shapejson.ShapeJSONError) as caught:
                shapejson.load_shapes(path)
        self.assertEqual(caught.exception.code, "invalid_json")
        self.assertIn("line 1, column", caught.exception.message)

    def test_missing_and_unknown_properties_have_json_pointers(self):
        with self.assertRaises(shapejson.ShapeJSONError) as missing:
            shapejson.parse_document({
                "shapes": [{
                    "type": "box",
                    "position": {"x": 0, "y": 0, "z": 0},
                    "height": 1,
                    "depth": 1,
                }]
            })
        self.assertEqual((missing.exception.code, missing.exception.path),
                         ("missing_property", "/shapes/0/width"))

        invalid = box()
        invalid["widht"] = 2
        with self.assertRaises(shapejson.ShapeJSONError) as unknown:
            shapejson.parse_document({"shapes": [invalid]})
        self.assertEqual((unknown.exception.code, unknown.exception.path),
                         ("unknown_property", "/shapes/0/widht"))

        escaped = box()
        escaped["bad/name~key"] = True
        with self.assertRaises(shapejson.ShapeJSONError) as pointer:
            shapejson.parse_document({"shapes": [escaped]})
        self.assertEqual(pointer.exception.path, "/shapes/0/bad~1name~0key")

    def test_unsupported_shape_has_stable_code_and_pointer(self):
        with self.assertRaises(shapejson.ShapeJSONError) as caught:
            shapejson.parse_document({"shapes": [{"type": "sphere"}]})
        self.assertEqual((caught.exception.code, caught.exception.path),
                         ("unsupported_shape", "/shapes/0/type"))

    def test_incorrect_dimensions_and_types_are_rejected(self):
        for value in (0, -1, float("nan"), float("inf"), True, "2", 10**1000):
            with self.subTest(value=repr(value)[:30]):
                with self.assertRaises(shapejson.ShapeJSONError):
                    shapejson.parse_document({"shapes": [box(width=value)]})

    def test_json_numeric_limits_match_the_published_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "small-number.json"
            path.write_text(
                '{"shapes":[{"type":"box","position":{"x":0,"y":0,"z":0},'
                '"width":4e-324,"height":1,"depth":1}]}',
                encoding="utf-8",
            )
            with self.assertRaises(shapejson.ShapeJSONError) as too_small:
                shapejson.load_shapes(path)
            self.assertEqual(too_small.exception.path, "/shapes/0/width")

            path.write_text(
                '{"shapes":[{"type":"box","position":{"x":0,"y":0,"z":0},'
                '"width":5e-324,"height":1,"depth":1}]}',
                encoding="utf-8",
            )
            self.assertEqual(shapejson.load_shapes(path)[0]["width"], 5e-324)

    def test_extreme_json_exponent_returns_a_structured_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "large-exponent.json"
            path.write_text(
                '{"shapes":[{"type":"box","position":{"x":0,"y":0,"z":0},'
                '"width":1e999999999999999999999,"height":1,"depth":1}]}',
                encoding="utf-8",
            )
            with self.assertRaises(shapejson.ShapeJSONError) as caught:
                shapejson.load_shapes(path)
        self.assertEqual(caught.exception.code, "invalid_number")

    def test_cli_generates_obj_without_changing_existing_workflow(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "table.obj"
            result = subprocess.run(
                [sys.executable, str(SCRIPT), "examples/table.json", "-o", str(output)],
                cwd=ROOT, capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Wrote", result.stdout)
            vertices, faces = obj_records(output.read_text(encoding="utf-8"))
            self.assertEqual((len(vertices), len(faces)), (40, 30))
            self.assert_valid_indices(faces, len(vertices))

    def test_cli_emits_machine_readable_error(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "bad.json"
            source.write_text('{"shapes":[{"type":"box"}]}', encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(SCRIPT), str(source), "-o", str(Path(directory) / "out.obj"),
                 "--error-format", "json"],
                capture_output=True, text=True, check=False,
            )
        payload = json.loads(result.stderr)
        self.assertEqual(result.returncode, 1)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["errors"][0]["code"], "missing_property")
        self.assertEqual(payload["errors"][0]["path"], "/shapes/0/depth")

    def test_cli_argument_and_missing_file_exit_codes(self):
        missing_args = subprocess.run(
            [sys.executable, str(SCRIPT)], capture_output=True, text=True, check=False
        )
        self.assertEqual(missing_args.returncode, 2)
        self.assertIn("usage:", missing_args.stderr.lower())

        missing_file = subprocess.run(
                [
                    sys.executable, str(SCRIPT), "not-found.json", "-o", "out.obj",
                    "--error-format", "json",
                ],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        self.assertEqual(missing_file.returncode, 1)
        self.assertEqual(json.loads(missing_file.stderr)["errors"][0]["code"], "input_not_found")

    def assert_valid_indices(self, faces, vertex_count):
        indices = [int(value) for face in faces for value in face.split()[1:]]
        self.assertTrue(indices)
        self.assertGreaterEqual(min(indices), 1)
        self.assertLessEqual(max(indices), vertex_count)

    def assert_face_winding_and_area(self, vertices, faces, shape):
        center = tuple(float(value) for value in shape["position"])
        for face_index, face in enumerate(faces):
            points = face_points(face, vertices)
            normal = polygon_normal(points)
            area = math.sqrt(sum(component * component for component in normal)) / 2
            self.assertGreater(area, 0)
            face_center = tuple(
                sum(point[axis] for point in points) / len(points)
                for axis in range(3)
            )
            if shape["type"] == "box":
                outward = sum(
                    normal[axis] * (face_center[axis] - center[axis])
                    for axis in range(3)
                )
                self.assertGreater(outward, 0)
            elif face_index == 0:  # cylinder bottom cap points toward -Y
                self.assertLess(normal[1], 0)
            elif face_index == 1:  # cylinder top cap points toward +Y
                self.assertGreater(normal[1], 0)
            else:
                outward = (
                    normal[0] * (face_center[0] - center[0])
                    + normal[2] * (face_center[2] - center[2])
                )
                self.assertGreater(outward, 0)


if __name__ == "__main__":
    unittest.main()
