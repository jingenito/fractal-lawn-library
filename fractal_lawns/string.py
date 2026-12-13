"""Resolution-independent self-similar rules and exact pixel sampling."""

from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import accumulate
from math import gcd, lcm

from .interval import _Interval, _OpenString, _Scalar, _fraction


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

    def open_set(
        self, *, depth: int, bounds: tuple[_Scalar, _Scalar] = (0, 1)
    ) -> "_RuleOpenString":
        """Interpret the gaps through a finite depth as open intervals in physical coordinates."""
        _validate_depth(depth)
        lower, upper = (_fraction(value) for value in bounds)
        if lower >= upper:
            raise ValueError("Bounds must be strictly increasing.")
        return _RuleOpenString(self, depth, (lower, upper))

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


@dataclass(frozen=True, slots=True)
class _RuleOpenString(_OpenString):
    """Open components generated by a subdivision rule through a finite depth."""

    rule: FractalString
    depth: int
    bounds: _Interval
    _retained_share: Fraction = field(init=False, repr=False, compare=False)
    _largest_gap_share: Fraction = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        stops = self.rule._stops
        gap_widths = [
            end - start
            for start, end, segment in zip((0,) + stops, stops, self.rule.segments)
            if segment.is_gap
        ]
        total = stops[-1]
        object.__setattr__(self, "_retained_share", Fraction(total - sum(gap_widths), total))
        object.__setattr__(self, "_largest_gap_share", Fraction(max(gap_widths, default=0), total))

    @property
    def is_empty(self) -> bool:
        return self.depth == 0 or not self.rule._has_gaps

    def measure(self) -> Fraction:
        """Return the total length of the generated gaps."""
        if self.is_empty:
            return Fraction(0)
        lower, upper = self.bounds
        return (upper - lower) * (1 - self._retained_share ** self.depth)

    def _component_at(self, position: Fraction) -> _Interval | None:
        lower, upper = self.bounds
        if self.is_empty or not lower < position < upper:
            return None

        stops = self.rule._stops
        for _ in range(self.depth):
            unit = (upper - lower) / stops[-1]
            offset = (position - lower) / unit
            index = bisect_left(stops, offset)
            if offset == stops[index]:
                # Subdivision endpoints stay outside every open gap.
                return None
            start = stops[index - 1] if index else 0
            upper = lower + stops[index] * unit
            lower += start * unit
            if self.rule.segments[index].is_gap:
                return lower, upper
        return None

    def iter_intervals(self) -> Iterator[_Interval]:
        """Yield the generated open components in increasing coordinate order."""
        return self._gaps_longer_than(Fraction(0))

    def _children(self, lower: Fraction, upper: Fraction) -> Iterator[tuple[Fraction, Fraction, bool]]:
        unit = (upper - lower) / self.rule._stops[-1]
        start = lower
        for stop, segment in zip(self.rule._stops, self.rule.segments):
            end = lower + stop * unit
            yield start, end, segment.is_gap
            start = end

    def _gaps_longer_than(self, minimum: Fraction) -> Iterator[_Interval]:
        if self.is_empty:
            return
        lower, upper = self.bounds
        # The largest gap anywhere in a subtree scales with the parent interval.
        minimum_parent_width = minimum / self._largest_gap_share
        if upper - lower <= minimum_parent_width:
            return

        stack = [self._children(lower, upper)]
        while stack:
            child = next(stack[-1], None)
            if child is None:
                stack.pop()
                continue
            start, end, is_gap = child
            if is_gap:
                if end - start > minimum:
                    yield start, end
            elif len(stack) < self.depth and end - start > minimum_parent_width:
                stack.append(self._children(start, end))

    def _core_measure(self, radius: Fraction) -> Fraction:
        strip_width = 2 * radius
        return sum(
            (end - start - strip_width for start, end in self._gaps_longer_than(strip_width)),
            Fraction(0),
        )
