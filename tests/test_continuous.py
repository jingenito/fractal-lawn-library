import unittest
from fractions import Fraction
from math import prod

from fractal_lawns import FractalLawn, FractalString, IntervalString, Segment


class IntervalStringTests(unittest.TestCase):
    def test_touching_intervals_exclude_the_shared_endpoint(self):
        string = IntervalString(((1, 2), (0, 1)))

        self.assertEqual(tuple(string.iter_intervals()), ((0, 1), (1, 2)))
        self.assertEqual(string.measure(), 2)
        self.assertEqual(string.boundary_distance(Fraction(3, 4)), Fraction(1, 4))
        self.assertEqual(string.inner_tube_volume(Fraction(1, 4)), 1)
        self.assertTrue(string.contains(1.5))
        for position in (-1, 0, 1, 2, 3):
            with self.subTest(position=position):
                self.assertFalse(string.contains(position))
                with self.assertRaises(ValueError):
                    string.boundary_distance(position)

    def test_invalid_intervals_and_radii(self):
        for intervals in (((1, 1),), ((2, 1),), ((0, 2), (1, 3)), ((0, float("inf")),)):
            with self.subTest(intervals=intervals), self.assertRaises(ValueError):
                IntervalString(intervals)
        with self.assertRaises(TypeError):
            IntervalString(((0, True),))

        string = IntervalString(((0, 1),))
        for radius in (-1, float("nan"), float("inf")):
            with self.subTest(radius=radius), self.assertRaises(ValueError):
                string.inner_tube_volume(radius)


class RuleOpenStringTests(unittest.TestCase):
    def test_cantor_stage_with_shifted_and_scaled_bounds(self):
        string = FractalString.cantor().open_set(depth=2, bounds=(-3, 3))
        expected = (
            (Fraction(-7, 3), Fraction(-5, 3)), (-1, 1),
            (Fraction(5, 3), Fraction(7, 3)),
        )

        self.assertEqual(tuple(string.iter_intervals()), expected)
        self.assertEqual(string.measure(), Fraction(10, 3))
        self.assertTrue(string.contains(-2))
        self.assertEqual(string.boundary_distance(-2), Fraction(1, 3))
        self.assertEqual(string.inner_tube_volume(Fraction(1, 4)), Fraction(3, 2))
        for position in (-4, -3, Fraction(-7, 3), Fraction(-5, 3), -1, 1, 3, 4):
            with self.subTest(position=position):
                self.assertFalse(string.contains(position))

    def test_later_gaps_and_touching_gaps_preserve_open_endpoints(self):
        rule = FractalString((Segment.gap(1), Segment.keep(1)))
        string = rule.open_set(depth=2)
        self.assertEqual(
            tuple(string.iter_intervals()), ((0, Fraction(1, 2)), (Fraction(1, 2), Fraction(3, 4))),
        )
        self.assertFalse(string.contains(Fraction(1, 2)))
        self.assertTrue(rule.is_gap(Fraction(1, 2), depth=2))

        touching = FractalString((Segment.gap(1), Segment.gap(1))).open_set(depth=4)
        self.assertFalse(touching.contains(Fraction(1, 2)))
        self.assertEqual(touching.measure(), 1)
        self.assertEqual(touching.inner_tube_volume(Fraction(1, 8)), Fraction(1, 2))

    def test_deep_stage_iterates_lazily_and_prunes_tube_computation(self):
        depth = 1000
        string = FractalString.cantor().open_set(depth=depth)
        first = next(string.iter_intervals())
        self.assertEqual(first, (Fraction(1, 3 ** depth), Fraction(2, 3 ** depth)))
        self.assertEqual(string.measure(), 1 - Fraction(2, 3) ** depth)
        self.assertEqual(string.inner_tube_volume(Fraction(1, 18)), string.measure() - Fraction(2, 9))

    def test_empty_stages_and_invalid_construction(self):
        cantor = FractalString.cantor()
        no_gaps = FractalString((Segment.keep(1), Segment.keep(2)))
        for string in (cantor.open_set(depth=0), no_gaps.open_set(depth=1000)):
            self.assertTrue(string.is_empty)
            self.assertEqual(tuple(string.iter_intervals()), ())
            self.assertFalse(string.contains(Fraction(1, 2)))
            self.assertEqual(string.measure(), 0)
            self.assertEqual(string.inner_tube_volume(1), 0)
        for depth, bounds in ((-1, (0, 1)), (1, (2, 1)), (1, (0, float("inf")))):
            with self.subTest(depth=depth, bounds=bounds), self.assertRaises(ValueError):
                cantor.open_set(depth=depth, bounds=bounds)


class ContinuousLawnTests(unittest.TestCase):
    def test_membership_measure_and_tubes_from_one_to_ten_dimensions(self):
        shared = IntervalString(((0, 2),))
        for dimension in range(1, 11):
            with self.subTest(dimension=dimension):
                identical = FractalLawn((shared,) * dimension)
                identical_point = (1,) * dimension
                self.assertTrue(identical.contains(identical_point))
                self.assertEqual(identical.measure(), 2 ** dimension)
                self.assertEqual(identical.boundary_distance(identical_point), 1)
                self.assertEqual(identical.inner_tube_volume(Fraction(1, 4)),
                                 2 ** dimension - Fraction(3, 2) ** dimension)

                locations = tuple(10 * index for index in range(dimension))
                widths = tuple(range(2, dimension + 2))
                distinct = FractalLawn(tuple(IntervalString(((a, a + w),)) for a, w in zip(locations, widths)))
                distinct_point = tuple(a + 1 for a in locations)
                self.assertTrue(distinct.contains(distinct_point))
                self.assertEqual(distinct.measure(), prod(widths))
                for index, endpoint in enumerate(locations):
                    outside = (*distinct_point[:index], endpoint, *distinct_point[index + 1:])
                    self.assertFalse(distinct.contains(outside))

    def test_mixed_axes_use_physical_distances(self):
        cantor = FractalString.cantor()
        lawn = FractalLawn((
            IntervalString(((0, 2),)),
            cantor.open_set(depth=1, bounds=(10, 19)),
            cantor.open_set(depth=2, bounds=(-3, 3)),
        ))
        point = (1, 14, Fraction(3, 4))
        self.assertTrue(lawn.contains(point))
        self.assertEqual(lawn.measure(), 20)
        self.assertEqual(lawn.boundary_distance(point), Fraction(1, 4))
        self.assertTrue(lawn.inner_tube_contains(point, Fraction(1, 3)))
        self.assertFalse(lawn.inner_tube_contains(point, Fraction(1, 4)))

    def test_rectangle_inner_tube_and_exterior_points(self):
        lawn = FractalLawn((IntervalString(((0, 2),)), IntervalString(((4, 7),))))
        self.assertEqual(lawn.measure(), 6)
        self.assertEqual(lawn.inner_tube_volume(Fraction(1, 4)), Fraction(9, 4))
        self.assertEqual(lawn.inner_tube_volume(0), 0)
        self.assertEqual(lawn.inner_tube_volume(1), 6)
        self.assertFalse(lawn.inner_tube_contains((1, 5), 0))
        self.assertFalse(lawn.inner_tube_contains((1, 4), 1))
        with self.assertRaises(ValueError):
            lawn.boundary_distance((1, 4))
        with self.assertRaises(ValueError):
            lawn.inner_tube_contains((1, 5), -1)

    def test_sections_and_projections_reuse_factors(self):
        first = IntervalString(((0, 2),))
        second = IntervalString(((4, 7),))
        third = IntervalString(((-3, -2), (-1, 0)))
        lawn = FractalLawn((first, second, third))

        section = lawn.cross_section({1: 5})
        self.assertIsInstance(section, FractalLawn)
        self.assertIs(section.axes[0], first)
        self.assertIs(section.axes[1], third)
        self.assertTrue(section.contains((1, -2.5)))
        self.assertEqual(section.measure(), 4)
        self.assertEqual(lawn.cross_section({}), lawn)
        self.assertIs(lawn.cross_section({0: 1, 1: 5, 2: -2.5}), True)
        self.assertIs(lawn.cross_section({0: 1, 1: 4, 2: -2.5}), False)

        projection = lawn.project((2, 0))
        self.assertIs(projection.axes[0], third)
        self.assertIs(projection.axes[1], first)
        self.assertTrue(projection.contains((-2.5, 1)))
        self.assertEqual(projection.measure(), 4)

    def test_empty_sections_and_projections(self):
        empty = IntervalString()
        first = IntervalString(((0, 2),))
        second = IntervalString(((4, 7),))
        lawn = FractalLawn((first, second, empty))
        projection = lawn.project((1,))
        self.assertFalse(projection.contains((5,)))
        self.assertEqual(projection.measure(), 0)
        self.assertEqual(projection.inner_tube_volume(1), 0)
        self.assertIs(lawn.project((2,)).axes[0], empty)

        section = FractalLawn((first, second)).cross_section({0: 2})
        self.assertIsInstance(section, FractalLawn)
        self.assertEqual(len(section.axes), 1)
        self.assertFalse(section.contains((5,)))
        self.assertEqual(section.measure(), 0)
        with self.assertRaises(ValueError):
            section.boundary_distance((5,))

    def test_continuous_lawn_validation(self):
        cantor = FractalString.cantor()
        string = cantor.open_set(depth=1)
        lawn = FractalLawn((string,))
        with self.assertRaises(ValueError):
            FractalLawn(())
        with self.assertRaises(TypeError):
            FractalLawn((cantor, string))
        with self.assertRaises(TypeError):
            FractalLawn((cantor,)).measure()
        with self.assertRaises(TypeError):
            lawn.contains((0.5,), depth=1)
        with self.assertRaises(ValueError):
            lawn.contains((0.5, 0.5))
        for indices in ((), (0, 0), (-1,), (1,), (True,)):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                lawn.project(indices)
        with self.assertRaises(ValueError):
            lawn.cross_section({1: 0.5})
