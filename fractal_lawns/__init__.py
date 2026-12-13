"""Self-similar fractal strings and lawn images."""

from .interval import IntervalString
from .lawn import FractalLawn
from .string import FractalString, Segment

__all__ = ["FractalLawn", "FractalString", "IntervalString", "Segment"]
