"""Cartesian products of fractal string gaps and their two-axis images."""

from collections.abc import Sequence
from dataclasses import dataclass

from PIL import Image

from .string import FractalString, _Scalar, _position, _validate_depth

_MASK_TO_GRAY = bytes.maketrans(b"\x00\x01", b"\xff\x00")


@dataclass(frozen=True, slots=True)
class FractalLawn:
    """A multidimensional lawn with one ordered fractal string per axis."""

    axes: tuple[FractalString, ...]

    def __post_init__(self) -> None:
        axes = tuple(self.axes)
        if len(axes) < 2:
            raise ValueError("A lawn needs at least two axes.")
        if not all(isinstance(axis, FractalString) for axis in axes):
            raise TypeError("Every axis must be a FractalString.")
        object.__setattr__(self, "axes", axes)

    def contains(self, point: Sequence[_Scalar], *, depth: int) -> bool:
        """Return whether a normalized point lies in a gap along every axis."""
        _validate_depth(depth)
        if len(point) != len(self.axes):
            raise ValueError("A point needs one coordinate per lawn axis.")
        coordinates = tuple(_position(value) for value in point)
        return all(
            axis._is_gap_at(value.numerator, value.denominator, depth)
            for axis, value in zip(self.axes, coordinates)
        )

    def render(
        self, size: tuple[int, int], *, depth: int, axes: tuple[int, int] = (0, 1)
    ) -> Image.Image:
        """Render two zero-based axes as a black-and-white Pillow image."""
        width, height = size
        horizontal, vertical = axes
        if (type(horizontal) is not int or type(vertical) is not int or horizontal == vertical
                or not 0 <= horizontal < len(self.axes) or not 0 <= vertical < len(self.axes)):
            raise ValueError("Image axes must be two distinct zero-based lawn axis indices.")

        x_axis, y_axis = self.axes[horizontal], self.axes[vertical]
        x_mask = x_axis.gap_mask(width, depth=depth)
        y_mask = x_mask if x_axis is y_axis and width == height else y_axis.gap_mask(height, depth=depth)
        if 1 not in x_mask or 1 not in y_mask:
            return Image.new("1", (width, height), 1)

        # Every row is either the same horizontal pattern or entirely white.
        axis_row = Image.frombytes("L", (width, 1), x_mask.translate(_MASK_TO_GRAY))
        gap_row = axis_row.convert("1", dither=Image.Dither.NONE).tobytes()
        blank_row = b"\xff" * len(gap_row)
        packed_rows = b"".join(gap_row if is_gap else blank_row for is_gap in y_mask)
        return Image.frombytes("1", (width, height), packed_rows)
