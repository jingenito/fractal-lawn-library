# Fractal Lawns

Fractal Lawns is a Python library for constructing and analyzing Cartesian products of one or more fractal strings. It supports exact geometry for continuous open sets and includes a 2D raster renderer for self-similar subdivision rules.

## Quick start

Install from the project directory with Python 3.10 or newer.

```sh
python -m pip install .
```

```python
from fractal_lawns import FractalLawn, FractalString, Segment

asymmetric = FractalString((Segment.keep(2), Segment.gap(1), Segment.keep(1)))
cantor = FractalString.cantor()
lawn = FractalLawn((asymmetric, cantor))

image = lawn.render((1200, 800), depth=5)
image.save("mixed-lawn.png")
```

![Mixed lawn with an asymmetric horizontal rule and a Cantor vertical rule](examples/mixed-lawn.png)

[More examples with runnable Python and PNG previews](EXAMPLES.md)

## Analyze a continuous lawn

Use `IntervalString` to supply disjoint open intervals directly or `FractalString.open_set(depth=..., bounds=...)` to generate them from a rule. A lawn can use either kind of open set on each axis. Each rule-backed axis has its own physical bounds and depth. The depth selects a finite stage of the construction, and the intervals are available on demand through `iter_intervals()`.

```python
from fractions import Fraction

from fractal_lawns import FractalLawn, FractalString, IntervalString

horizontal = FractalString.cantor().open_set(depth=2, bounds=(-3, 3))
vertical = IntervalString(((4, 7),))
lawn = FractalLawn((horizontal, vertical))

assert lawn.contains((0, 5))
assert lawn.measure() == 10
assert lawn.boundary_distance((0, 5)) == 1
epsilon = Fraction(1, 4)
assert lawn.inner_tube_contains((Fraction(7, 8), 5), epsilon)
assert lawn.inner_tube_volume(epsilon) == Fraction(65, 12)
assert lawn.cross_section({1: 5}).contains((0,))
assert lawn.project((1,)).measure() == 3
```

Coordinates, endpoints, and tube radii accept finite `int`, `float`, and `Fraction` values. Tube radii must be non-negative. Floats are interpreted from their decimal spelling. Measures and distances are returned as `Fraction`. Continuous membership excludes both interval endpoints, including the point shared by two touching intervals. Use `IntervalString()` for an empty axis.

| Method | Meaning |
| --- | --- |
| `contains(point)` | Tests for membership on every axis in physical coordinates. |
| `measure()` | Multiplies the lengths of the constituent open sets. |
| `boundary_distance(point)` | Takes the smallest axis distance for an interior point. Raises `ValueError` for exterior or boundary points. |
| `inner_tube_contains(point, epsilon)` | Tests for interior points at a distance strictly less than `epsilon`. |
| `inner_tube_volume(epsilon)` | Subtracts the volume of the portion at least `epsilon` from the boundary from the lawn's total measure. |
| `cross_section({axis: coordinate})` | Fixes coordinates and keeps the free axes in their original order. Fixing every axis returns a Boolean. |
| `project(axes)` | Keeps one or more axes in the requested order. The projection of an empty lawn is empty. |

The lawn stores its constituent strings and computes each measure from one-dimensional lengths. For tube volume, an interval of length `length` contributes `max(length - 2 * epsilon, 0)` to its axis's remaining length. The product of those axis lengths gives the volume to subtract. These calculations are independent of image resolution.

## Sample and render a continuous lawn

Give `lawn.sample()` one `GridAxis(count, bounds)` per continuous factor. Each grid uses exact uniform cell centers and can have its own resolution and sampling window. Grid bounds specify where to sample in physical coordinates. The open intervals continue to exclude their endpoints.

```python
from fractal_lawns import GridAxis, render_2d

grid = (GridAxis(9, (-3, 3)), GridAxis(5, (3, 8)))
samples = lawn.sample(grid)
assert samples.shape == (9, 5)
assert samples[4, 2]

region = samples[2:7, 1:4]
assert region.shape == (5, 3)
image = render_2d(region)
assert image.size == (5, 3)
assert len(region.materialize(max_entries=15)) == 15
```

Integer indices fix axes and slices keep rectangular regions, including stepped and reversed views. Omitted trailing selectors keep those axes whole. Views share the original axis buffers, and fixing a zero entry makes the entire view zero. An axis with an empty slice has length zero.

The tensor stores one Boolean byte per axis sample and reuses the buffer when the same source factor and grid are sampled more than once. For axis counts `m₁, …, mₙ`, mask storage is at most their sum. `materialize(max_entries=...)` checks the product of the counts against the supplied budget before allocating dense bytes in row-major order, with the last axis varying fastest.

`render_2d()` accepts two axes with positive sample counts in horizontal and vertical order. Slice a higher-dimensional tensor down to two axes to render it. The legacy `FractalLawn.render()` method also uses the packed-row renderer and keeps the original half-open rule sampling.

## Sample an oblique section

Use `affine_section(origin, basis)` to describe a line, plane, or higher-dimensional section in physical coordinates. The basis vectors must be linearly independent. Each parameter multiplies the corresponding basis vector, and the sum is added to the origin. `map_point()` returns the resulting lawn coordinates, and `contains()` tests the source lawn at that point.

```python
from fractal_lawns import FractalLawn, FractalString, GridAxis, render_2d

cantor_axis = FractalString.cantor().open_set(depth=3, bounds=(-1, 1))
source = FractalLawn((cantor_axis,) * 3)
section = source.affine_section(origin=(0, 0, 0), basis=((1, 1, 0), (1, -1, 1)))
assert section.map_point((1, 2)) == (3, -1, 2)
assert section.contains((0, 0))

grid = (GridAxis(121, (-1, 1)), GridAxis(81, (-1, 1)))
image = render_2d(section.sample(grid))
image.save("oblique-cantor-section.png")
```

Section sampling uses the same exact cell-center grids in parameter coordinates. When each ambient coordinate depends on at most one parameter, sampling returns a `FactorizedTensor`. Coupled maps return a lazy view with the same indexing, slicing, and budgeted `materialize()` methods. A coupled view stores ranges and evaluates requested points against the original strings. Rendering a coupled view evaluates each pixel and packs the output directly into a 1-bit image.

## Where to start in the code

| File | What to read |
| --- | --- |
| [`fractal_lawns/string.py`](fractal_lawns/string.py) | Start with `Segment` and `FractalString.__post_init__`. They define and compile the rule. Then read `is_gap` and `_is_gap_at` for a single point, followed by `gap_mask` for a full axis. |
| [`fractal_lawns/interval.py`](fractal_lawns/interval.py) | `IntervalString` indexes explicit open components and provides one-dimensional continuous operations. |
| [`fractal_lawns/lawn.py`](fractal_lawns/lawn.py) | `FractalLawn` evaluates continuous operations across the axes. `FractalLawn.render` samples two selected rules and passes their masks to the raster renderer. |
| [`fractal_lawns/sampling.py`](fractal_lawns/sampling.py) | `GridAxis` defines exact sampling windows and cell centers. |
| [`fractal_lawns/tensor.py`](fractal_lawns/tensor.py) | `FactorizedTensor` stores the axis buffers and implements slicing and dense conversion. |
| [`fractal_lawns/affine.py`](fractal_lawns/affine.py) | `AffineSection` maps parameter points into a source lawn and samples sections. |
| [`fractal_lawns/_raster.py`](fractal_lawns/_raster.py) | `render_2d` packs a two-axis sampled view into a 1-bit Pillow image. |
| [`tests/test_fractal_lawns.py`](tests/test_fractal_lawns.py) | Read the Cantor test for a small mask, the Figure 2.1 test for Lapidus's exact gap positions, and the expanded-interval test for an independent implementation of the same sampling rule. |

## The data model

Each `FractalString` stores a single ordered subdivision rule on the normalized interval `[0, 1)`. `Segment.keep(weight)` marks a child interval that receives the whole rule again. `Segment.gap(weight)` marks a gap that stays in the string at every later depth. Depth `0` applies the rule zero times, so the axis has no gaps. Depth `1` applies it once to the whole interval. Depth `2` repeats it inside each piece kept at depth `1`.

Weights are positive and relative. For `keep(2), gap(1), keep(1)`, the total weight is `4`, so the intervals run from `0` to `1/2`, from `1/2` to `3/4`, and from `3/4` to `1`. At depth `2`, the gap in the first retained piece runs from `1/4` to `3/8`, since the original gap is scaled by `1/2`. The original gap from `1/2` to `3/4` persists.

`Segment.__post_init__` converts each weight to a `Fraction`. Integers and fractions are exact inputs. A float is read from its decimal spelling. For an exact third, use `Fraction(1, 3)` or give all three segments the same integer weight.

`FractalString.__post_init__` converts the weights to common integer units using the least common multiple of the denominators, then reduces the units by their greatest common divisor. It stores their cumulative sums in `_stops`. For weights `(2, 1, 1)`, `_stops` is `(2, 3, 4)`. Each entry is a right endpoint in rule units and the final entry is the total weight. `_has_gaps` gives the samplers a quick exit for a rule made entirely of retained pieces. The rule is immutable and independent of image size and depth.

## Lapidus's construction

In Figure 2.1 of section 2.1, the four retained pieces have relative lengths `1/4`, `1/6`, `1/6`, and `1/6`. Two gaps of length `1/8` separate the first three pieces. Multiplying by 24 gives this rule for the SDK.

```python
figure_2_1 = FractalString((
    Segment.keep(6), Segment.gap(3), Segment.keep(4),
    Segment.gap(3), Segment.keep(4), Segment.keep(4),
))
```

The last two retained pieces touch and are subdivided independently. At depth `1` the gaps are `[1/4, 3/8)` and `[13/24, 2/3)`. At depth `2` the `1/4`-length piece contributes two gaps of length `1/32`, and the three `1/6`-length pieces contribute six gaps of length `1/48`. The book describes open gaps. The SDK uses half-open intervals for sampling, so an exact interior boundary belongs to the piece on its right. [Photograph of Figure 2.1](context_images/20261210_211826.jpg)

## Following one point with `is_gap`

`is_gap(position, depth=...)` checks that the position is in `[0, 1)` and passes its fraction to `_is_gap_at`. The private method follows the one branch containing the point. At each step it does three things.

1. Multiply the point by `total`, the last entry of `_stops`. If the point is `numerator / denominator`, the scaled point is `scaled / denominator`, where `scaled = numerator * total`.
2. Use `bisect_right(_stops, scaled // denominator)` to find the first stop strictly beyond the scaled point. The stops are integers, so searching with the floor gives the same index as searching with the fraction. Return `True` when the selected segment is a gap.
3. If the segment is retained, map the point into the child's local `[0, 1)` coordinates. For a segment starting at `start` with width `width` in rule units, the new position is `(scaled - start * denominator) / (width * denominator)`. Repeat with one less level left.

If the new fraction equals the old fraction, the point will keep selecting the same retained segment and the method returns `False` early. Reaching the depth limit also returns `False`.

For the Cantor rule, `1/6` is within the left third. Inside that third it maps to `1/2`, the center of the next gap.

```python
from fractions import Fraction

assert cantor.is_gap(Fraction(1, 6), depth=1) is False
assert cantor.is_gap(Fraction(1, 6), depth=2) is True
```

## Sampling an axis with `gap_mask`

`gap_mask(pixels, depth=...)` returns one byte per pixel. `pixels` must be a positive integer and `depth` must be a non-negative integer. A byte of `1` means the center lies in a gap by the requested depth. Pixel `i` is sampled at `x = (2*i + 1) / (2*pixels)`. A gap can fall entirely between pixel centers at a given resolution.

The method walks intervals with a stack and uses a slice assignment to fill every pixel center in a gap at once. A stack entry is `(start, span, denominator, first, last, remaining)`.

| Field | Meaning |
| --- | --- |
| `start`, `span`, `denominator` | The interval starts at `start / denominator` and has length `span / denominator` in the transformed pixel coordinates below. |
| `first`, `last` | The half-open range `[first, last)` of pixel indices whose centers lie inside the interval. |
| `remaining` | How many times the rule can still be applied inside the interval. |

The coordinate transform `z = 2*pixels*x - 1` puts the centers at `z = 0, 2, 4, ...`. The full root interval begins at `z = -1` and has length `2*pixels`, which explains the initial stack entry `(-1, 2*pixels, 1, 0, pixels, depth)`.

For each child, multiply the parent's denominator by `total` to put its boundaries on the same integer scale. A rule stop `stop` marks the fraction `stop / total` across the parent. In code, the right boundary has numerator `child_end = start * total + span * stop` over `child_denominator = denominator * total`. The first pixel center at or beyond that boundary is at index `ceil(child_end / (2 * child_denominator))`. The code computes the ceiling with integer addition and floor division. The resulting `end` is exclusive, so a center lying exactly at the boundary goes to the next child.

As the loop moves left to right, it updates `first` and `child_start` to the end of the previous child. A child with `first == end` is skipped. A gap fills `mask[first:end]`. A retained child with levels left goes on the stack. When a popped interval contains exactly one center, the sampler maps that center into the interval with `(2 * first * denominator - start) / span` and uses `_is_gap_at` for the remaining levels.

For a nine-pixel Cantor mask, the root starts at `-1`, has a span of `18`, and uses stops `(1, 2, 3)`. For the first child, `child_end = -1 * 3 + 18 * 1 = 15`, so `end = (15 + 5) // 6 = 3`. The next two stops give indices `6` and `9`. The middle child is a gap, so the loop fills `mask[3:6]` immediately. At depth `2`, the outer children each contribute one additional gap pixel, at indices `1` and `7`.

```python
assert list(cantor.gap_mask(9, depth=1)) == [0, 0, 0, 1, 1, 1, 0, 0, 0]
assert list(cantor.gap_mask(9, depth=2)) == [0, 1, 0, 1, 1, 1, 0, 1, 0]
```

## From axis masks to a lawn image

A rule-based `FractalLawn` stores `FractalString` rules in axis order. `contains(point, depth=...)` checks a point with one coordinate per axis and returns `True` when every coordinate lies in a gap. That makes the lawn the Cartesian product of the axis gap sets.

`render((width, height), depth=..., axes=(0, 1))` takes two distinct zero-based axis indices in horizontal and vertical order. It samples the selected subdivision rules in normalized coordinates using the half-open endpoint convention. On a lawn with more than two axes, the image uses only the two selected rules. The same rule object at the same pixel count shares a mask within a render.

```python
lawn_3d = FractalLawn((asymmetric, cantor, figure_2_1))
assert lawn_3d.contains((0.625, 0.5, 0.3), depth=1)
side_view = lawn_3d.render((320, 240), depth=2, axes=(2, 1))
assert side_view.size == (320, 240)
```

Every pixel is black exactly when `x_mask[column]` and `y_mask[row]` are both `1`. The whole image therefore uses two row patterns. If either mask has no gap pixels, `render` returns a white image immediately. Otherwise it translates `x_mask` from gap flags to grayscale values (`1` maps to black, `0` to white), packs the row into Pillow mode `"1"`, and creates a second packed row of all white pixels. For each byte of `y_mask`, it selects the horizontal pattern for `1` or the white row for `0`. Pillow reads the joined rows into the returned 1-bit image.

The subdivision work is driven by the two sets of sampled centers. At high depths the complete interval tree can grow exponentially, while pruning discards branches off the sample grid. Pixel assembly uses `ceil(width / 8) * height` bytes of packed row data before Pillow decodes the image. PNG encoding happens when you call `image.save(...)`.

## Tests

```sh
python -m unittest discover -s tests
```

The [continuous tests](tests/test_continuous.py) cover membership in dimensions 1 through 10, exact geometric quantities, and coordinate operations. The [sampling tests](tests/test_sampling.py) compare lazy products and slices with dense output and exercise a ten-axis grid. The [rendering tests](tests/test_rendering.py) compare all four example PNGs pixel for pixel and cover endpoint ties, axis order, and odd widths.

The [affine section tests](tests/test_affine.py) cover exact mappings, reflected axes, lazy coupled grids, and oblique PNG output.
