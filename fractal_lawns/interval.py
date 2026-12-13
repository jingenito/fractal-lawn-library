"""Continuous bounded open sets on the real line."""

from abc import ABC, abstractmethod
from bisect import bisect_left
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from math import isfinite
from operator import itemgetter

_Scalar = int | float | Fraction
_Interval = tuple[Fraction, Fraction]


def _fraction(value: _Scalar) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
        raise TypeError("Expected an int, float, or Fraction.")
    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError("Expected a finite number.")
        return Fraction(str(value))
    return Fraction(value)


def _tube_radius(epsilon: _Scalar) -> Fraction:
    radius = _fraction(epsilon)
    if radius < 0:
        raise ValueError("Epsilon must be non-negative.")
    return radius


class _OpenString(ABC):
    """Shared operations on a finite union of open interval components."""

    __slots__ = ()

    @property
    @abstractmethod
    def is_empty(self) -> bool: ...

    @abstractmethod
    def iter_intervals(self) -> Iterator[_Interval]: ...

    @abstractmethod
    def measure(self) -> Fraction: ...

    @abstractmethod
    def _component_at(self, position: Fraction) -> _Interval | None: ...

    @abstractmethod
    def _core_measure(self, radius: Fraction) -> Fraction: ...

    def contains(self, position: _Scalar) -> bool:
        """Return whether the position is strictly inside an interval."""
        return self._component_at(_fraction(position)) is not None

    def _interior_distance(self, position: Fraction) -> Fraction | None:
        component = self._component_at(position)
        if component is None:
            return None
        start, end = component
        return min(position - start, end - position)

    def boundary_distance(self, position: _Scalar) -> Fraction:
        """Return the distance to the boundary from an interior position."""
        distance = self._interior_distance(_fraction(position))
        if distance is None:
            raise ValueError("Boundary distance requires an interior position.")
        return distance

    def inner_tube_volume(self, epsilon: _Scalar) -> Fraction:
        """Return the length within distance strictly less than epsilon from the boundary."""
        radius = _tube_radius(epsilon)
        if radius == 0 or self.is_empty:
            return Fraction(0)
        return self.measure() - self._core_measure(radius)


@dataclass(frozen=True, slots=True, init=False)
class IntervalString(_OpenString):
    """A finite union of explicitly supplied, disjoint open intervals."""

    intervals: tuple[_Interval, ...]
    _measure: Fraction = field(init=False, repr=False, compare=False)

    def __init__(self, intervals: Iterable[tuple[_Scalar, _Scalar]] = ()) -> None:
        ordered = tuple(sorted((_fraction(start), _fraction(end)) for start, end in intervals))
        previous_end = None
        measure = Fraction(0)
        for start, end in ordered:
            if start >= end:
                raise ValueError("Each interval needs a start strictly below its end.")
            if previous_end is not None and start < previous_end:
                raise ValueError("Open intervals must be disjoint.")
            previous_end = end
            measure += end - start
        object.__setattr__(self, "intervals", ordered)
        object.__setattr__(self, "_measure", measure)

    @property
    def is_empty(self) -> bool:
        return not self.intervals

    def iter_intervals(self) -> Iterator[_Interval]:
        """Yield the open components in increasing coordinate order."""
        return iter(self.intervals)

    def measure(self) -> Fraction:
        """Return the total length of the components."""
        return self._measure

    def _component_at(self, position: Fraction) -> _Interval | None:
        index = bisect_left(self.intervals, position, key=itemgetter(0)) - 1
        if index >= 0 and position < self.intervals[index][1]:
            return self.intervals[index]
        return None

    def _core_measure(self, radius: Fraction) -> Fraction:
        strip_width = 2 * radius
        return sum((max(0, end - start - strip_width) for start, end in self.intervals), Fraction(0))
