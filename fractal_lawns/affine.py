"""Continuous affine sections and lazy sampling in their parameter coordinates."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import product
from typing import TYPE_CHECKING, cast

from .interval import _Scalar, _fraction
from .sampling import GridAxis, _grid_specs, _sample_axis
from .tensor import FactorizedTensor, _Key, _dense_count, _selectors

if TYPE_CHECKING:
    from .lawn import FractalLawn

_Point = tuple[Fraction, ...]
_Terms = tuple[tuple[int, Fraction], ...]


def _validate_independent(basis: tuple[_Point, ...]) -> None:
    pivots: dict[int, _Point] = {}
    for vector in basis:
        row = list(vector)
        for column in range(len(row)):
            coefficient = row[column]
            if coefficient == 0:
                continue
            if column not in pivots:
                pivots[column] = tuple(value / coefficient for value in row[column:])
                break
            row[column:] = [
                value - coefficient * pivot for value, pivot in zip(row[column:], pivots[column])
            ]
        else:
            raise ValueError("The section basis vectors must be linearly independent.")


@dataclass(frozen=True, slots=True, init=False)
class AffineSection:
    """The points of a continuous lawn seen in affine parameter coordinates."""

    lawn: "FractalLawn"
    origin: _Point
    basis: tuple[_Point, ...]
    _rows: tuple[_Terms, ...] = field(repr=False, compare=False)

    def __init__(
        self, lawn: "FractalLawn", origin: Sequence[_Scalar], basis: Sequence[Sequence[_Scalar]],
    ) -> None:
        lawn._open_axes()
        ambient_dimension = len(lawn.axes)
        offset = tuple(_fraction(value) for value in origin)
        vectors = tuple(tuple(_fraction(value) for value in vector) for vector in basis)
        if len(offset) != ambient_dimension or any(len(vector) != ambient_dimension for vector in vectors):
            raise ValueError("The origin and each basis vector need one coordinate per lawn axis.")
        if not 1 <= len(vectors) <= ambient_dimension:
            raise ValueError("The section needs between one and the ambient number of basis vectors.")
        _validate_independent(vectors)
        rows = tuple(tuple((i, value) for i, value in enumerate(row) if value) for row in zip(*vectors))
        object.__setattr__(self, "lawn", lawn)
        object.__setattr__(self, "origin", offset)
        object.__setattr__(self, "basis", vectors)
        object.__setattr__(self, "_rows", rows)

    def _parameters(self, point: Sequence[_Scalar]) -> _Point:
        if len(point) != len(self.basis):
            raise ValueError("A section point needs one coordinate per basis vector.")
        return tuple(_fraction(value) for value in point)

    def _mapped_coordinates(self, parameters: _Point) -> Iterator[Fraction]:
        for offset, row in zip(self.origin, self._rows):
            yield offset + sum(parameters[index] * coefficient for index, coefficient in row)

    def map_point(self, point: Sequence[_Scalar]) -> _Point:
        """Map a parameter-space point to the original lawn coordinates."""
        return tuple(self._mapped_coordinates(self._parameters(point)))

    def _contains(self, parameters: _Point) -> bool:
        return all(
            axis._component_at(coordinate) is not None
            for axis, coordinate in zip(self.lawn._open_axes(), self._mapped_coordinates(parameters))
        )

    def contains(self, point: Sequence[_Scalar]) -> bool:
        """Test the mapped point against the source lawn's open intervals."""
        return self._contains(self._parameters(point))

    def sample(self, grid: Sequence[GridAxis]) -> "FactorizedTensor | _AffineSamples":
        """Sample cells in parameter coordinates and keep coupled grids lazy."""
        specs = _grid_specs(grid, len(self.basis))
        if all(len(row) <= 1 for row in self._rows):
            return self._sample_separable(specs)
        coordinates = tuple((spec.center(0), spec._step) for spec in specs)
        return _AffineSamples(self, coordinates, tuple(range(spec.count) for spec in specs))

    def _sample_separable(self, specs: tuple[GridAxis, ...]) -> FactorizedTensor:
        groups: list[list[bytes]] = [[] for _ in specs]
        sampled: dict[tuple[int, GridAxis], bytes] = {}
        for axis, offset, row in zip(self.lawn._open_axes(), self.origin, self._rows):
            if not row:
                if axis._component_at(offset) is None:
                    return FactorizedTensor._from_factors(tuple(bytes(spec.count) for spec in specs))
                continue

            index, scale = row[0]
            spec = specs[index]
            start, end = (offset + scale * bound for bound in spec.bounds)
            mapped = GridAxis(spec.count, (end, start) if scale < 0 else (start, end))
            key = (id(axis), mapped)
            if key not in sampled:
                sampled[key] = _sample_axis(axis, mapped)
            mask = sampled[key]
            groups[index].append(mask[::-1] if scale < 0 else mask)

        # Full rank ensures each parameter has at least one ambient constraint.
        factors = tuple(group[0] if len(group) == 1 else bytes(map(all, zip(*group))) for group in groups)
        return FactorizedTensor._from_factors(factors)


@dataclass(frozen=True, slots=True)
class _AffineSamples:
    """A view of a coupled affine grid described by index ranges and fixed indices."""

    _section: AffineSection
    _coordinates: tuple[tuple[Fraction, Fraction], ...]
    _indices: tuple[int | range, ...]

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(len(indices) for indices in self._indices if isinstance(indices, range))

    def _entry(self, indices: tuple[int, ...]) -> bool:
        point = tuple(start + step * index for (start, step), index in zip(self._coordinates, indices))
        return self._section._contains(point)

    def __getitem__(self, key: _Key) -> "bool | _AffineSamples":
        selectors = iter(_selectors(key, len(self.shape)))
        whole = slice(None)
        indices = tuple(
            axis[next(selectors, whole)] if isinstance(axis, range) else axis for axis in self._indices
        )
        if any(isinstance(axis, range) for axis in indices):
            return _AffineSamples(self._section, self._coordinates, indices)
        return self._entry(cast(tuple[int, ...], indices))

    def materialize(self, *, max_entries: int) -> bytes:
        """Evaluate the view into row-major bytes within the entry budget."""
        count = _dense_count(self.shape, max_entries)
        if count == 0:
            return b""
        indices = (axis if isinstance(axis, range) else (axis,) for axis in self._indices)
        return bytes(self._entry(index) for index in product(*indices))
