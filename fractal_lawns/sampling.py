"""Exact uniform cell-center sampling of continuous open strings."""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import ceil

from .interval import _Interval, _OpenString, _Scalar, _fraction
from .tensor import FactorizedTensor


@dataclass(frozen=True, slots=True, init=False)
class GridAxis:
    """A uniform sampling window with one sample at each cell center."""

    count: int
    bounds: _Interval

    def __init__(self, count: int, bounds: tuple[_Scalar, _Scalar]) -> None:
        if type(count) is not int or count <= 0:
            raise ValueError("A grid axis needs a positive integer sample count.")
        lower, upper = (_fraction(value) for value in bounds)
        if lower >= upper:
            raise ValueError("Grid bounds must be strictly increasing.")
        object.__setattr__(self, "count", count)
        object.__setattr__(self, "bounds", (lower, upper))

    @property
    def _step(self) -> Fraction:
        lower, upper = self.bounds
        return (upper - lower) / self.count

    def center(self, index: int) -> Fraction:
        """Return the exact coordinate of a zero-based sample index."""
        if type(index) is not int or not 0 <= index < self.count:
            raise IndexError("The sample index must be within the grid axis.")
        return self.bounds[0] + self._step * Fraction(2 * index + 1, 2)


def _sample_axis(axis: _OpenString, grid: GridAxis) -> bytes:
    if axis.is_empty:
        return bytes(grid.count)

    step = grid._step
    first_center = grid.bounds[0] + step / 2
    mask = bytearray(grid.count)
    index = 0
    while index < grid.count:
        component = axis._component_at(first_center + index * step)
        if component is None:
            index += 1
            continue
        # All subsequent centers strictly before this endpoint are in the same gap.
        stop = min(grid.count, ceil((component[1] - first_center) / step))
        mask[index:stop] = b"\x01" * (stop - index)
        index = stop
    return bytes(mask)


def _grid_specs(grid: Sequence[GridAxis], dimension: int) -> tuple[GridAxis, ...]:
    specs = tuple(grid)
    if len(specs) != dimension:
        raise ValueError("The grid needs one GridAxis per sampled axis.")
    if not all(isinstance(spec, GridAxis) for spec in specs):
        raise TypeError("Each grid axis must be a GridAxis.")
    return specs


def _sample_axes(axes: tuple[_OpenString, ...], grid: Sequence[GridAxis]) -> FactorizedTensor:
    sampled: dict[tuple[int, GridAxis], bytes] = {}
    factors = []
    for axis, spec in zip(axes, _grid_specs(grid, len(axes))):
        key = (id(axis), spec)
        if key not in sampled:
            sampled[key] = _sample_axis(axis, spec)
        factors.append(sampled[key])
    return FactorizedTensor._from_factors(tuple(factors))
