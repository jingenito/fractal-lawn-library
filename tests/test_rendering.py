import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from fractal_lawns import FractalLawn, FractalString, Segment


class RenderingTests(unittest.TestCase):
    def test_example_images_match_saved_pngs(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        cantor = FractalString.cantor()
        asymmetric = FractalString((Segment.keep(2), Segment.gap(1), Segment.keep(1)))
        lapidus = FractalString((
            Segment.keep(6), Segment.gap(3), Segment.keep(4),
            Segment.gap(3), Segment.keep(4), Segment.keep(4),
        ))

        width = 1000
        mask = cantor.gap_mask(width, depth=4)
        row = Image.frombytes("L", (width, 1), bytes(0 if gap else 255 for gap in mask))
        band = row.convert("1", dither=Image.Dither.NONE)
        strip = Image.new("1", (width, 200), 1)
        strip.paste(band.resize((width, 21), Image.Resampling.NEAREST), (0, 90))

        cantor_lawn = FractalLawn((cantor, cantor))
        mixed_lawn = FractalLawn((asymmetric, cantor, lapidus))
        renders = {
            "cantor-string-depth-4.png": strip,
            "cantor-lawn-depth-4.png": cantor_lawn.render((1000, 1000), depth=4),
            "mixed-lawn.png": mixed_lawn.render((1200, 800), depth=5, axes=(0, 1)),
            "lapidus-cantor-lawn.png": mixed_lawn.render((1200, 800), depth=5, axes=(2, 1)),
        }
        for filename, rendered in renders.items():
            with self.subTest(filename=filename), Image.open(examples / filename) as expected:
                self.assertEqual(rendered.mode, expected.mode)
                self.assertEqual(rendered.size, expected.size)
                self.assertEqual(rendered.tobytes(), expected.tobytes())

    def test_swapped_axes_preserve_endpoint_ties(self):
        gap_on_left = FractalString((Segment.gap(1), Segment.keep(1)))
        gap_on_right = FractalString((Segment.keep(1), Segment.gap(1)))
        lawn = FractalLawn((gap_on_left, gap_on_right))

        # The center pixel on each axis lands exactly on the segment boundary.
        image = lawn.render((3, 3), depth=1)
        swapped = lawn.render((3, 3), depth=1, axes=(1, 0))
        self.assertEqual(image.convert("L").tobytes(), bytes([
            255, 255, 255,
            0, 255, 255,
            0, 255, 255,
        ]))
        self.assertEqual(swapped.convert("L").tobytes(), bytes([
            255, 0, 0,
            255, 255, 255,
            255, 255, 255,
        ]))

    def test_empty_mask_on_either_axis_renders_white(self):
        keep = FractalString((Segment.keep(1),))
        gap = FractalString((Segment.gap(1),))
        lawn = FractalLawn((keep, gap))

        for axes in ((0, 1), (1, 0)):
            with self.subTest(axes=axes):
                image = lawn.render((5, 3), depth=1, axes=axes)
                self.assertEqual(image.mode, "1")
                self.assertEqual(image.size, (5, 3))
                self.assertEqual(image.convert("L").tobytes(), b"\xff" * 15)

    def test_equal_sizes_reuse_the_mask_for_a_shared_rule(self):
        cantor = FractalString.cantor()
        lawn = FractalLawn((cantor, cantor))

        with patch.object(
            FractalString, "gap_mask", autospec=True, side_effect=FractalString.gap_mask
        ) as gap_mask:
            lawn.render((9, 9), depth=2)

        gap_mask.assert_called_once_with(cantor, 9, depth=2)
