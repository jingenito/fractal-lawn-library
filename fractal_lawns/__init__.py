"""Self-similar fractal strings and lawn images."""

from ._raster import render_2d
from .affine import AffineSection
from .interval import IntervalString
from .lawn import FractalLawn
from .sampling import GridAxis
from .string import FractalString, Segment
from .tensor import FactorizedTensor

__all__ = [
    "AffineSection", "FactorizedTensor", "FractalLawn", "FractalString", "GridAxis", "IntervalString",
    "Segment", "render_2d",
]
