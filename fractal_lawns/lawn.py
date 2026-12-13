"""Cartesian products of fractal strings and their continuous operations."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import prod
from typing import TYPE_CHECKING, cast

from ._raster import render_2d
from .affine import AffineSection
from .interval import IntervalString, _OpenString, _Scalar, _fraction, _tube_radius
from .sampling import GridAxis, _sample_axes
from .string import FractalString, _position, _validate_depth
from .tensor import FactorizedTensor

if TYPE_CHECKING:
    from PIL import Image


@dataclass(frozen=True, slots=True)
class FractalLawn:
    """A multidimensional lawn with one ordered fractal string per axis."""

    axes: tuple[FractalString | _OpenString, ...]

    def __post_init__(self) -> None:
        axes = tuple(self.axes)
        if not axes:
            raise ValueError("A lawn needs at least one axis.")
        axis_type = FractalString if isinstance(axes[0], FractalString) else _OpenString
        if not all(isinstance(axis, axis_type) for axis in axes):
            raise TypeError("Axes must be all subdivision rules or all continuous open strings.")
        object.__setattr__(self, "axes", axes)

    def _open_axes(self) -> tuple[_OpenString, ...]:
        if not isinstance(self.axes[0], _OpenString):
            raise TypeError("Continuous operations require IntervalString or FractalString.open_set() axes.")
        return cast(tuple[_OpenString, ...], self.axes)

    def _rule_axes(self) -> tuple[FractalString, ...]:
        if not isinstance(self.axes[0], FractalString):
            raise TypeError("Operations with a depth argument require subdivision rule axes.")
        return cast(tuple[FractalString, ...], self.axes)

    def _axis_index(self, index: int) -> int:
        if type(index) is not int or not 0 <= index < len(self.axes):
            raise ValueError("An axis index must be a zero-based lawn axis index.")
        return index

    def _check_point_dimension(self, point: Sequence[_Scalar]) -> None:
        if len(point) != len(self.axes):
            raise ValueError("A point needs one coordinate per lawn axis.")

    def contains(self, point: Sequence[_Scalar], *, depth: int | None = None) -> bool:
        """Test open-set membership, or use the original gap convention at a given depth."""
        if depth is None:
            axes = self._open_axes()
            self._check_point_dimension(point)
            coordinates = tuple(_fraction(value) for value in point)
            return all(axis._component_at(value) is not None for axis, value in zip(axes, coordinates))

        _validate_depth(depth)
        rules = self._rule_axes()
        self._check_point_dimension(point)
        coordinates = tuple(_position(value) for value in point)
        return all(
            axis._is_gap_at(value.numerator, value.denominator, depth)
            for axis, value in zip(rules, coordinates)
        )

    def measure(self) -> Fraction:
        """Return the Lebesgue measure of the continuous lawn."""
        axes = self._open_axes()
        if any(axis.is_empty for axis in axes):
            return Fraction(0)
        return prod((axis.measure() for axis in axes), start=Fraction(1))

    def _interior_distance(self, point: Sequence[_Scalar]) -> Fraction | None:
        axes = self._open_axes()
        self._check_point_dimension(point)
        coordinates = tuple(_fraction(value) for value in point)
        distance = None
        for axis, coordinate in zip(axes, coordinates):
            axis_distance = axis._interior_distance(coordinate)
            if axis_distance is None:
                return None
            distance = axis_distance if distance is None else min(distance, axis_distance)
        return distance

    def boundary_distance(self, point: Sequence[_Scalar]) -> Fraction:
        """Return the Euclidean distance to the boundary from an interior point."""
        distance = self._interior_distance(point)
        if distance is None:
            raise ValueError("Boundary distance requires an interior point.")
        return distance

    def inner_tube_contains(self, point: Sequence[_Scalar], epsilon: _Scalar) -> bool:
        """Test whether an interior point is within distance strictly less than epsilon."""
        radius = _tube_radius(epsilon)
        distance = self._interior_distance(point)
        return distance is not None and distance < radius

    def inner_tube_volume(self, epsilon: _Scalar) -> Fraction:
        """Return the Lebesgue measure of the inner tubular neighborhood."""
        radius = _tube_radius(epsilon)
        axes = self._open_axes()
        if radius == 0 or any(axis.is_empty for axis in axes):
            return Fraction(0)

        volume = prod((axis.measure() for axis in axes), start=Fraction(1))
        core_volume = Fraction(1)
        for axis in axes:
            core_volume *= axis._core_measure(radius)
            if core_volume == 0:
                break
        return volume - core_volume

    def cross_section(self, fixed: Mapping[int, _Scalar]) -> "FractalLawn | bool":
        """Fix coordinates and return a lawn on the free axes, or a Boolean if all are fixed."""
        axes = self._open_axes()
        coordinates = {self._axis_index(index): _fraction(value) for index, value in fixed.items()}
        free_axes = tuple(axis for index, axis in enumerate(axes) if index not in coordinates)
        fixed_inside = all(
            axes[index]._component_at(value) is not None for index, value in coordinates.items()
        )
        if not free_axes:
            return fixed_inside
        if not fixed_inside and all(not axis.is_empty for axis in free_axes):
            free_axes = (IntervalString(), *free_axes[1:])
        return FractalLawn(free_axes)

    def project(self, axes: Sequence[int]) -> "FractalLawn":
        """Return the coordinate projection onto the listed axes in their given order."""
        factors = self._open_axes()
        indices = tuple(self._axis_index(index) for index in axes)
        if not indices or len(set(indices)) != len(indices):
            raise ValueError("A projection needs one or more distinct axis indices.")
        projected = tuple(factors[index] for index in indices)
        if any(factor.is_empty for factor in factors) and all(not factor.is_empty for factor in projected):
            projected = (IntervalString(), *projected[1:])
        return FractalLawn(projected)

    def affine_section(self, origin: Sequence[_Scalar], basis: Sequence[Sequence[_Scalar]]) -> AffineSection:
        """View the continuous lawn along the affine span of the given basis vectors."""
        return AffineSection(self, origin, basis)

    def sample(self, grid: Sequence[GridAxis]) -> FactorizedTensor:
        """Sample the continuous lawn at the cell centers of a factorized grid."""
        return _sample_axes(self._open_axes(), grid)

    def render(
        self, size: tuple[int, int], *, depth: int, axes: tuple[int, int] = (0, 1)
    ) -> "Image.Image":
        """Render two zero-based axes as a black-and-white Pillow image."""
        width, height = size
        horizontal, vertical = axes
        if (type(horizontal) is not int or type(vertical) is not int or horizontal == vertical
                or not 0 <= horizontal < len(self.axes) or not 0 <= vertical < len(self.axes)):
            raise ValueError("Image axes must be two distinct zero-based lawn axis indices.")

        rules = self._rule_axes()
        x_axis, y_axis = rules[horizontal], rules[vertical]
        x_mask = x_axis.gap_mask(width, depth=depth)
        y_mask = x_mask if x_axis is y_axis and width == height else y_axis.gap_mask(height, depth=depth)
        return render_2d(FactorizedTensor._from_factors((x_mask, y_mask)))
