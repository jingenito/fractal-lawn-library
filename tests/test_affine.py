import unittest
from fractions import Fraction
from io import BytesIO
from itertools import product
from unittest.mock import patch

from PIL import Image

from fractal_lawns import FactorizedTensor, FractalLawn, FractalString, GridAxis, IntervalString, render_2d


class AffineSectionTests(unittest.TestCase):
    def test_maps_rational_points_and_preserves_open_endpoints(self):
        lawn = FractalLawn(tuple(IntervalString((bounds,)) for bounds in ((1, 3), (-4, -2), (-1, 1))))
        section = lawn.affine_section(origin=(2, -3, 0), basis=((1, 1, 0), (1, -1, 1)))

        point = (Fraction(1, 4), Fraction(-1, 8))
        self.assertEqual(section.map_point(point), (Fraction(17, 8), Fraction(-21, 8), Fraction(-1, 8)))
        self.assertTrue(section.contains(point))
        self.assertFalse(section.contains((Fraction(1, 2), Fraction(1, 2))))
        self.assertFalse(section.contains((2, 0)))

    def test_rejects_invalid_dimensions_and_dependent_vectors(self):
        axis = IntervalString(((0, 1),))
        lawn = FractalLawn((axis, axis))
        for origin, basis in (
            ((0,), ((1, 0),)),
            ((0, 0), ()),
            ((0, 0), ((1,),)),
            ((0, 0), ((0, 0),)),
            ((0, 0), ((1, 1), (2, 2))),
            ((0, 0), ((1, 0), (0, 1), (1, 1))),
            ((0, float("inf")), ((1, 0),)),
        ):
            with self.subTest(origin=origin, basis=basis), self.assertRaises(ValueError):
                lawn.affine_section(origin, basis)

        section = lawn.affine_section((0, 0), ((0, 1), (1, 0)))
        self.assertEqual(section.map_point((0.25, 0.5)), (Fraction(1, 2), Fraction(1, 4)))
        with self.assertRaises(ValueError):
            section.contains((0,))
        with self.assertRaises(ValueError):
            section.sample((GridAxis(1, (0, 1)),))
        rule = FractalString.cantor()
        with self.assertRaises(TypeError):
            FractalLawn((rule, rule)).affine_section((0, 0), ((1, 0),))

    def test_separable_map_reuses_factorized_sampling_with_reversed_axis(self):
        first = IntervalString(((-2, -1),))
        second = IntervalString(((4, 7),))
        third = IntervalString(((0, 2),))
        lawn = FractalLawn((first, second, third))
        basis = ((0, 0, 1), (-1, 0, 0))
        section = lawn.affine_section((0, 5, 0), basis)
        specs = (GridAxis(2, (0, 2)), GridAxis(3, (0, 3)))
        samples = section.sample(specs)

        self.assertIsInstance(samples, FactorizedTensor)
        self.assertEqual(samples.shape, (2, 3))
        self.assertEqual(samples.materialize(max_entries=6), bytes([0, 1, 0, 0, 1, 0]))

        empty = lawn.affine_section((0, 4, 0), basis).sample(specs)
        self.assertIsInstance(empty, FactorizedTensor)
        self.assertFalse(empty.has_true_entries)

        reflected = lawn.affine_section((0, 5, 1), ((-1, 0, 0),)).sample((GridAxis(4, (0, 4)),))
        self.assertEqual(reflected.materialize(max_entries=4), bytes([0, 1, 0, 0]))

    def test_separable_diagonal_intersects_constraints_on_one_parameter(self):
        lawn = FractalLawn(tuple(IntervalString((bounds,)) for bounds in ((0, 3), (0, 1), (1, 2))))
        section = lawn.affine_section((0, 0, 0), ((1, 0, 1), (0, 1, 0)))
        samples = section.sample((GridAxis(3, (0, 3)), GridAxis(2, (0, 2))))

        self.assertIsInstance(samples, FactorizedTensor)
        self.assertEqual(samples.materialize(max_entries=6), bytes([0, 0, 1, 0, 0, 0]))

    def test_coupled_grid_creation_slicing_and_budget_check_are_lazy(self):
        axis = IntervalString(((-1, 1),))
        lawn = FractalLawn((axis, axis))
        section = lawn.affine_section((0, 0), ((1, 1), (1, -1)))
        spec = GridAxis(1_000_000, (-1, 1))

        with patch.object(
            IntervalString, "_component_at", autospec=True, side_effect=IntervalString._component_at,
        ) as locate:
            samples = section.sample((spec, spec))
            self.assertEqual(samples.shape, (1_000_000, 1_000_000))
            view = samples[0:9:2, 10:20:3]
            self.assertEqual(view.shape, (5, 4))
            with self.assertRaisesRegex(ValueError, "budget"):
                samples.materialize(max_entries=100)
            locate.assert_not_called()
            self.assertIs(samples[500_000, 500_000], True)
            self.assertEqual(locate.call_count, 2)

    def test_coupled_views_match_direct_point_queries(self):
        first = FractalString.cantor().open_set(depth=2, bounds=(-2, 2))
        second = IntervalString(((-2, 1),))
        third = IntervalString(((0, 1),))
        lawn = FractalLawn((first, second, third))
        section = lawn.affine_section((0, 0, 0), ((1, 1, 0), (1, -1, 0), (0, 0, 1)))
        specs = GridAxis(5, (-1, 1)), GridAxis(4, (-1, 1)), GridAxis(2, (0, 2))
        samples = section.sample(specs)

        expected = []
        for indices in product(range(4, -1, -2), (1,), (1, 0)):
            point = tuple(grid.center(index) for grid, index in zip(specs, indices))
            expected.append(lawn.contains(section.map_point(point)))

        view = samples[::-2, 1, ::-1]
        self.assertEqual(view.shape, (3, 2))
        self.assertEqual(view.materialize(max_entries=6), bytes(expected))
        self.assertIs(samples[-1, 1, -1], expected[0])
        self.assertEqual(samples[0].shape, (4, 2))
        self.assertEqual(view[:0].materialize(max_entries=0), b"")
        with self.assertRaises(IndexError):
            view[3, 0]

    def test_rasterizes_coupled_section_with_odd_row_width(self):
        axis = IntervalString(((-1, 1),))
        section = FractalLawn((axis, axis)).affine_section((Fraction(1, 4), 0), ((1, 1), (1, -1)))
        horizontal, vertical = GridAxis(11, (-1, 1)), GridAxis(6, (-1, 1))
        samples = section.sample((horizontal, vertical))
        image = render_2d(samples[::-1, :])
        expected = bytes(
            0 if section.contains((horizontal.center(x), vertical.center(y))) else 255
            for y in range(6) for x in range(10, -1, -1)
        )

        with BytesIO() as png:
            image.save(png, format="PNG")
            png.seek(0)
            with Image.open(png) as decoded:
                self.assertEqual(decoded.mode, "1")
                self.assertEqual(decoded.size, (11, 6))
                self.assertEqual(decoded.convert("L").tobytes(), expected)
