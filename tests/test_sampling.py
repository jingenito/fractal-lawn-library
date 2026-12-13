import unittest
from fractions import Fraction
from itertools import product

from fractal_lawns import (
    FactorizedTensor, FractalLawn, FractalString, GridAxis, IntervalString, Segment, render_2d,
)


class FactorizedTensorTests(unittest.TestCase):
    def test_entries_and_dense_output_agree_with_an_explicit_product(self):
        masks = (bytes([1, 0, 1]), bytes([0, 1]), bytes([1, 1, 0, 1]))
        tensor = FactorizedTensor(masks)
        indices = tuple(product(*(range(len(mask)) for mask in masks)))
        expected = bytes(all(values) for values in product(*masks))

        self.assertEqual(tensor.shape, (3, 2, 4))
        self.assertEqual(bytes(tensor[index] for index in indices), expected)
        self.assertEqual(tensor.materialize(max_entries=len(expected)), expected)
        self.assertIs(tensor[-1, -1, -1], True)
        with self.assertRaisesRegex(ValueError, "budget"):
            tensor.materialize(max_entries=len(expected) - 1)

    def test_rectangular_strided_slices_share_the_original_buffers(self):
        masks = (bytes([1, 0, 1, 0]), bytes([0, 1, 1]), bytes([1, 0, 1, 1, 0]))
        tensor = FactorizedTensor(masks)
        region = tensor[::-2, 1, 1::2]

        self.assertEqual(region.shape, (2, 2))
        self.assertEqual(region.materialize(max_entries=4), bytes([0, 0, 0, 0]))
        reverse_step = tensor[2::-2, 1, 1::2]
        self.assertEqual(reverse_step.materialize(max_entries=4), bytes([0, 1, 0, 1]))
        for view, original in zip(reverse_step.factors, (masks[0], masks[2])):
            self.assertIs(view.obj, original)
            self.assertTrue(view.readonly)
            view.release()
        self.assertIs(reverse_step[1, 1], True)
        self.assertEqual(tensor[0].shape, (3, 5))
        self.assertEqual(reverse_step[:, ::-1].materialize(max_entries=4), bytes([1, 0, 1, 0]))

    def test_fixed_zero_and_empty_views(self):
        tensor = FactorizedTensor((bytes([0, 1]), bytes([1, 1, 1])))
        zero = tensor[0]
        self.assertFalse(zero.has_true_entries)
        self.assertIs(zero[1], False)
        self.assertEqual(zero.materialize(max_entries=3), bytes(3))
        self.assertTrue(tensor[1].has_true_entries)

        empty = tensor[:, :0]
        self.assertEqual(empty.shape, (2, 0))
        self.assertFalse(empty.has_true_entries)
        self.assertEqual(empty.materialize(max_entries=0), b"")
        with self.assertRaises(IndexError):
            zero[4]

    def test_invalid_tensor_inputs(self):
        with self.assertRaises(ValueError):
            FactorizedTensor(())
        with self.assertRaises(ValueError):
            FactorizedTensor((bytes([2]),))
        with self.assertRaises(TypeError):
            FactorizedTensor((bytearray([1]),))
        tensor = FactorizedTensor((bytes([1]),))
        with self.assertRaises(TypeError):
            tensor[True]
        with self.assertRaises(IndexError):
            tensor[0, 0]
        with self.assertRaises(ValueError):
            tensor.materialize(max_entries=-1)


class LawnSamplingTests(unittest.TestCase):
    def test_independent_windows_and_resolutions_use_exact_open_endpoints(self):
        x_axis = IntervalString(((0, 1), (1, 2)))
        y_axis = FractalString((Segment.keep(1), Segment.gap(1))).open_set(depth=1, bounds=(10, 14))
        lawn = FractalLawn((x_axis, y_axis))
        grid = (GridAxis(5, (Fraction(-1, 4), Fraction(9, 4))), GridAxis(3, (10, 16)))
        tensor = lawn.sample(grid)

        self.assertEqual(tensor.shape, (5, 3))
        self.assertEqual(
            tuple(bytes(mask) for mask in tensor.factors), (bytes([0, 1, 0, 1, 0]), bytes([0, 1, 0])),
        )
        self.assertEqual(grid[0].center(2), 1)
        for index in product(range(5), range(3)):
            point = tuple(spec.center(i) for spec, i in zip(grid, index))
            self.assertEqual(tensor[index], lawn.contains(point))

    def test_sampling_a_deep_rule_uses_the_grid_without_expanding_the_intervals(self):
        lawn = FractalLawn((FractalString.cantor().open_set(depth=1000),))
        tensor = lawn.sample((GridAxis(3, (0, 1)),))
        self.assertEqual(tensor.materialize(max_entries=3), bytes([1, 1, 1]))

    def test_large_grid_stores_only_factors_and_reuses_equal_axis_specs(self):
        axis = IntervalString(((0, 1),))
        lawn = FractalLawn((axis,) * 10)
        tensor = lawn.sample(tuple(GridAxis(64, (0, 1)) for _ in range(10)))

        self.assertEqual(tensor.shape, (64,) * 10)
        self.assertEqual(sum(mask.nbytes for mask in tensor.factors), 640)
        first = tensor.factors[0].obj
        self.assertTrue(all(mask.obj is first for mask in tensor.factors))
        self.assertIs(tensor[(63,) * 10], True)
        with self.assertRaisesRegex(ValueError, "budget"):
            tensor.materialize(max_entries=640)

        different = FractalLawn((axis, axis)).sample((GridAxis(3, (0, 1)), GridAxis(3, (1, 2))))
        self.assertEqual(different.materialize(max_entries=9), bytes(9))

    def test_grid_validation_and_empty_axis(self):
        with self.assertRaises(ValueError):
            GridAxis(0, (0, 1))
        with self.assertRaises(ValueError):
            GridAxis(1, (1, 1))
        with self.assertRaises(ValueError):
            GridAxis(1, (0, float("inf")))
        grid = GridAxis(2, (0, 1))
        with self.assertRaises(IndexError):
            grid.center(2)
        empty = FractalLawn((IntervalString(),))
        with self.assertRaises(ValueError):
            empty.sample((grid, grid))
        with self.assertRaises(TypeError):
            empty.sample((2,))
        self.assertFalse(empty.sample((grid,)).has_true_entries)
        with self.assertRaises(TypeError):
            FractalLawn((FractalString.cantor(),)).sample((grid,))


class SampledRasterTests(unittest.TestCase):
    def test_render_strided_and_zero_sections_without_a_dense_tensor(self):
        tensor = FactorizedTensor((bytes([0, 1, 1]), bytes([1, 0]), bytes([0, 1])))
        image = render_2d(tensor[::-1, :, 1])
        self.assertEqual(image.mode, "1")
        self.assertEqual(image.size, (3, 2))
        self.assertEqual(image.convert("L").tobytes(), bytes([0, 0, 255, 255, 255, 255]))
        self.assertEqual(render_2d(tensor[:, :, 0]).convert("L").tobytes(), b"\xff" * 6)
        with self.assertRaises(ValueError):
            render_2d(tensor)
        with self.assertRaises(ValueError):
            render_2d(tensor[:, :0, 1])

    def test_continuous_render_excludes_an_endpoint_that_legacy_render_includes(self):
        horizontal = FractalString((Segment.keep(1), Segment.gap(1)))
        vertical = FractalString((Segment.gap(1),))
        continuous = FractalLawn((horizontal.open_set(depth=1), vertical.open_set(depth=1)))
        image = render_2d(continuous.sample((GridAxis(3, (0, 1)), GridAxis(1, (0, 1)))))
        legacy = FractalLawn((horizontal, vertical)).render((3, 1), depth=1)

        self.assertEqual(image.convert("L").tobytes(), bytes([255, 255, 0]))
        self.assertEqual(legacy.convert("L").tobytes(), bytes([255, 0, 0]))
