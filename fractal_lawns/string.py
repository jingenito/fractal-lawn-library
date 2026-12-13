"""Resolution-independent self-similar rules and exact pixel sampling."""

from bisect import bisect_right
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import accumulate
from math import gcd, isfinite, lcm

_Scalar = int | float | Fraction


def _fraction(value: _Scalar) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
        raise TypeError("Expected an int, float, or Fraction.")
    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError("Expected a finite number.")
        return Fraction(str(value))
    return Fraction(value)


def _position(value: _Scalar) -> Fraction:
    position = _fraction(value)
    if not 0 <= position < 1:
        raise ValueError("A position must be in [0, 1).")
    return position


def _validate_depth(depth: int) -> None:
    if type(depth) is not int or depth < 0:
        raise ValueError("Depth must be a non-negative integer.")


@dataclass(frozen=True, slots=True)
class Segment:
    """One gap or retained piece of a subdivision, with a positive relative weight."""

    weight: _Scalar
    is_gap: bool

    def __post_init__(self) -> None:
        weight = _fraction(self.weight)
        if weight <= 0:
            raise ValueError("Segment weights must be positive.")
        if not isinstance(self.is_gap, bool):
            raise TypeError("is_gap must be a bool.")
        object.__setattr__(self, "weight", weight)

    @classmethod
    def keep(cls, weight: _Scalar) -> "Segment":
        return cls(weight, is_gap=False)

    @classmethod
    def gap(cls, weight: _Scalar) -> "Segment":
        return cls(weight, is_gap=True)


@dataclass(frozen=True, slots=True)
class FractalString:
    """Apply an ordered subdivision rule to every retained piece of [0, 1)."""

    segments: tuple[Segment, ...]
    _stops: tuple[int, ...] = field(init=False, repr=False, compare=False)
    _has_gaps: bool = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        segments = tuple(self.segments)
        if not segments:
            raise ValueError("A subdivision needs at least one segment.")
        if not all(isinstance(segment, Segment) for segment in segments):
            raise TypeError("A subdivision must contain Segment objects.")

        weights = [Fraction(segment.weight) for segment in segments]
        common_denominator = lcm(*(weight.denominator for weight in weights))
        units = [weight.numerator * (common_denominator // weight.denominator) for weight in weights]
        divisor = gcd(*units)
        object.__setattr__(self, "segments", segments)
        object.__setattr__(self, "_stops", tuple(accumulate(unit // divisor for unit in units)))
        object.__setattr__(self, "_has_gaps", any(segment.is_gap for segment in segments))

    @classmethod
    def cantor(cls) -> "FractalString":
        """Return the middle-thirds Cantor string rule."""
        return cls((Segment.keep(1), Segment.gap(1), Segment.keep(1)))

    def is_gap(self, position: _Scalar, *, depth: int) -> bool:
        """Return whether a normalized position lies in a gap by the given depth."""
        _validate_depth(depth)
        point = _position(position)
        return self._is_gap_at(point.numerator, point.denominator, depth)

    def _is_gap_at(self, numerator: int, denominator: int, depth: int) -> bool:
        if not self._has_gaps:
            return False
        total = self._stops[-1]
        for _ in range(depth):
            scaled = numerator * total
            index = bisect_right(self._stops, scaled // denominator)
            if self.segments[index].is_gap:
                return True
            start = self._stops[index - 1] if index else 0
            width = self._stops[index] - start
            next_numerator = scaled - start * denominator
            if next_numerator == numerator * width:
                # The point maps to itself in a retained segment.
                return False
            numerator = next_numerator
            denominator *= width
        return False

    def gap_mask(self, pixels: int, *, depth: int) -> bytes:
        """Return one byte per pixel center, with 1 for gaps and 0 for retained pieces."""
        _validate_depth(depth)
        if type(pixels) is not int or pixels <= 0:
            raise ValueError("The pixel count must be a positive integer.")
        if depth == 0 or not self._has_gaps:
            return bytes(pixels)

        mask = bytearray(pixels)
        total = self._stops[-1]
        # In coordinates 2 * pixels * x - 1, pixel i has center 2 * i.
        # A node carries exact interval numerators and its range of pixel centers.
        stack = [(-1, 2 * pixels, 1, 0, pixels, depth)]
        while stack:
            start, span, denominator, first, last, remaining = stack.pop()
            if last - first == 1:
                numerator = 2 * first * denominator - start
                mask[first] = self._is_gap_at(numerator, span, remaining)
                continue

            child_denominator = denominator * total
            rounding_divisor = 2 * child_denominator
            rounding_offset = rounding_divisor - 1
            base = start * total
            child_start = base
            for segment, stop in zip(self.segments, self._stops):
                child_end = base + span * stop
                # Round up the first pixel index whose center is at or beyond the boundary.
                end = (child_end + rounding_offset) // rounding_divisor
                if first < end:
                    if segment.is_gap:
                        mask[first:end] = b"\x01" * (end - first)
                    elif remaining > 1:
                        stack.append((
                            child_start, child_end - child_start, child_denominator,
                            first, end, remaining - 1,
                        ))
                first = end
                child_start = child_end
                if first == last:
                    break
        return bytes(mask)
