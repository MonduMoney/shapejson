import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import shapejson


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "shapejson.py"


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


class ShapeJSONTests(unittest.TestCase):
    def test_box_vertices_and_faces(self):
        vertices, faces = obj_records(shapejson.to_obj([shapejson._validate_shape(box(), 1)]))
        self.assertEqual(len(vertices), 8)
        self.assertEqual(len(faces), 6)
        self.assertEqual(vertices[0], "v -1.0 -2.0 -3.0")
        self.assertEqual(faces[0], "f 1 4 3 2")
        self.assert_valid_indices(faces, len(vertices))

    def test_cylinder_vertices_caps_and_sides(self):
        shape = shapejson._validate_shape(
            cylinder(position=(2, 3, -1), radius=1.5, height=4), 1
        )
        vertices, faces = obj_records(shapejson.to_obj([shape]))
        self.assertEqual(len(vertices), 48)
        self.assertEqual(len(faces), 26)
        self.assertEqual(vertices[0], "v 3.5 1.0 -1.0")
        self.assertEqual(len(faces[0].split()) - 1, 24)
        self.assertEqual(len(faces[1].split()) - 1, 24)
        self.assertTrue(all(len(face.split()) == 5 for face in faces[2:]))
        self.assert_valid_indices(faces, len(vertices))

    def test_multiple_shapes_have_contiguous_global_indices(self):
        shapes = [shapejson._validate_shape(box(), 1), shapejson._validate_shape(cylinder(), 2)]
        vertices, faces = obj_records(shapejson.to_obj(shapes))
        self.assertEqual((len(vertices), len(faces)), (56, 32))
        self.assertIn("f 9 33 34 10", faces)
        self.assert_valid_indices(faces, len(vertices))

    def test_positions_dimensions_and_float_precision_are_preserved(self):
        shape = shapejson._validate_shape(
            box(position=(10.125, -2.5, 0.125), width=0.0000002, height=3.25, depth=4), 1
        )
        vertices, _ = obj_records(shapejson.to_obj([shape]))
        self.assertEqual(vertices[0], "v 10.1249999 -4.125 -1.875")

    def test_non_finite_computed_coordinates_are_rejected(self):
        shape = {"type": "box", "position": (1.7e308, 0, 0), "width": 1.7e308,
                 "height": 1, "depth": 1}
        with self.assertRaisesRegex(ValueError, "non-finite coordinates"):
            shapejson.to_obj([shape])

    def test_example_table_loads_and_has_five_boxes(self):
        shapes = shapejson.load_shapes(ROOT / "examples" / "table.json")
        self.assertEqual(len(shapes), 5)
        self.assertTrue(all(shape["type"] == "box" for shape in shapes))

    def test_invalid_json_has_location(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text('{"shapes": [', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 1, column"):
                shapejson.load_shapes(path)

    def test_missing_and_extra_properties_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing required field.*width"):
            shapejson._validate_shape({"type": "box", "position": {"x": 0, "y": 0, "z": 0},
                                       "height": 1, "depth": 1}, 1)
        invalid = box()
        invalid["widht"] = 2
        with self.assertRaisesRegex(ValueError, "unknown field.*widht"):
            shapejson._validate_shape(invalid, 1)

    def test_unsupported_shape_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unsupported shape type 'sphere'"):
            shapejson._validate_shape({"type": "sphere"}, 1)

    def test_incorrect_dimensions_are_rejected(self):
        for value in (0, -1, float("nan"), float("inf"), True, "2"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    shapejson._validate_shape(box(width=value), 1)

    def test_cli_generates_obj(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "table.obj"
            result = subprocess.run(
                [sys.executable, str(SCRIPT), str(ROOT / "examples" / "table.json"), "-o", str(output)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Wrote", result.stdout)
            self.assertEqual(len(obj_records(output.read_text(encoding="utf-8"))[0]), 40)

    def test_cli_rejects_missing_arguments_and_missing_input(self):
        missing_args = subprocess.run(
            [sys.executable, str(SCRIPT)], capture_output=True, text=True, check=False
        )
        self.assertEqual(missing_args.returncode, 2)
        self.assertIn("usage:", missing_args.stderr.lower())

        missing_input = subprocess.run(
            [sys.executable, str(SCRIPT), "does-not-exist.json", "-o", "out.obj"],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        self.assertEqual(missing_input.returncode, 1)
        self.assertIn("shapejson: error:", missing_input.stderr)

    def assert_valid_indices(self, faces, vertex_count):
        indices = [int(value) for face in faces for value in face.split()[1:]]
        self.assertTrue(indices)
        self.assertGreaterEqual(min(indices), 1)
        self.assertLessEqual(max(indices), vertex_count)


if __name__ == "__main__":
    unittest.main()
