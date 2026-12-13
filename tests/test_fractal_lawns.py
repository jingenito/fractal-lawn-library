import unittest
from fractions import Fraction
from io import BytesIO

from PIL import Image

from fractal_lawns import FractalLawn, FractalString, Segment


class FractalStringTests(unittest.TestCase):
    def test_cantor_strings_at_two_depths(self):
        cantor = FractalString.cantor()
        self.assertEqual(cantor.gap_mask(9, depth=1), bytes([0, 0, 0, 1, 1, 1, 0, 0, 0]))
        self.assertEqual(cantor.gap_mask(9, depth=2), bytes([0, 1, 0, 1, 1, 1, 0, 1, 0]))
        self.assertEqual(cantor.gap_mask(9, depth=0), bytes(9))
        self.assertEqual(cantor.gap_mask(9, depth=3), bytes([1] * 9))
        self.assertEqual(cantor.gap_mask(6, depth=100), bytes([0, 0, 1, 1, 0, 0]))

    def test_pixel_center_on_boundary_belongs_to_right_segment(self):
        gap_on_left = FractalString((Segment.gap(1), Segment.keep(1)))
        gap_on_right = FractalString((Segment.keep(1), Segment.gap(1)))
        self.assertFalse(gap_on_left.is_gap(0.5, depth=1))
        self.assertTrue(gap_on_right.is_gap(0.5, depth=1))
        self.assertEqual(gap_on_left.gap_mask(3, depth=1), bytes([1, 0, 0]))
        self.assertEqual(gap_on_right.gap_mask(3, depth=1), bytes([0, 1, 1]))

    def test_fractional_weights_normalize_to_same_rule(self):
        parts = (Segment.keep(0.5), Segment.gap(Fraction(1, 4)), Segment.keep(1 / 4))
        string = FractalString(parts)
        reference = FractalString((Segment.keep(2), Segment.gap(1), Segment.keep(1)))
        self.assertEqual(string.gap_mask(31, depth=5), reference.gap_mask(31, depth=5))

    def test_lapidus_figure_2_1(self):
        rule = FractalString((
            Segment.keep(6), Segment.gap(3), Segment.keep(4),
            Segment.gap(3), Segment.keep(4), Segment.keep(4),
        ))
        # At this resolution all endpoints through depth two lie on pixel edges.
        first = rule.gap_mask(288, depth=1)
        second = rule.gap_mask(288, depth=2)
        self.assertEqual(first, bytes(72) + b"\x01" * 36 + bytes(48) + b"\x01" * 36 + bytes(96))
        expected = bytearray(first)
        for start in (18, 39):
            expected[start:start + 9] = b"\x01" * 9
        for start in (120, 134, 204, 218, 252, 266):
            expected[start:start + 6] = b"\x01" * 6
        self.assertEqual(second, expected)

    def test_pruned_sampling_agrees_with_expanded_intervals(self):
        rule = ((2, False), (1, True), (2, False), (1, False), (1, True))
        string = FractalString(tuple(Segment(weight, is_gap) for weight, is_gap in rule))
        retained = [(Fraction(0), Fraction(1))]
        gaps = []
        for depth in range(1, 5):
            next_retained = []
            for left, right in retained:
                unit = (right - left) / 7
                for weight, is_gap in rule:
                    end = left + unit * weight
                    (gaps if is_gap else next_retained).append((left, end))
                    left = end
            retained = next_retained
            for width in (1, 3, 7, 17, 50):
                centers = [Fraction(2 * i + 1, 2 * width) for i in range(width)]
                expected = [any(start <= center < end for start, end in gaps) for center in centers]
                with self.subTest(depth=depth, width=width):
                    self.assertEqual(string.gap_mask(width, depth=depth), bytes(expected))
                    self.assertEqual([string.is_gap(center, depth=depth) for center in centers], expected)

    def test_invalid_rule_and_samples(self):
        for weight in (0, -1, float("nan"), float("inf")):
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                Segment.keep(weight)
        with self.assertRaises(ValueError):
            FractalString(())
        with self.assertRaises(ValueError):
            FractalString.cantor().gap_mask(0, depth=1)
        with self.assertRaises(ValueError):
            FractalString.cantor().is_gap(1, depth=1)
        with self.assertRaises(ValueError):
            FractalString.cantor().gap_mask(4, depth=-1)


class FractalLawnTests(unittest.TestCase):
    def test_lawn_point_membership_uses_every_axis(self):
        cantor = FractalString.cantor()
        lawn = FractalLawn((cantor, cantor, cantor))
        self.assertTrue(lawn.contains((0.5, 0.5, 0.5), depth=1))
        self.assertFalse(lawn.contains((0.5, 0.5, 0.25), depth=1))
        with self.assertRaises(ValueError):
            lawn.contains((0.5, 0.5), depth=1)

    def test_selected_axes_and_odd_width_png_round_trip(self):
        keep = FractalString((Segment.keep(1),))
        gap = FractalString((Segment.gap(1),))
        cantor = FractalString.cantor()
        lawn = FractalLawn((keep, cantor, gap))
        with self.assertRaises(ValueError):
            lawn.render((9, 3), depth=1, axes=(1, 1))
        blank = lawn.render((9, 3), depth=1)
        self.assertEqual(blank.convert("L").tobytes(), bytes([255] * 27))

        image = lawn.render((9, 3), depth=1, axes=(2, 1))
        with BytesIO() as png:
            image.save(png, format="PNG")
            png.seek(0)
            with Image.open(png) as decoded:
                self.assertEqual(decoded.mode, "1")
                self.assertEqual(decoded.size, (9, 3))
                self.assertEqual(decoded.convert("L").tobytes(),
                                 bytes([255] * 9 + [0] * 9 + [255] * 9))


if __name__ == "__main__":
    unittest.main()
