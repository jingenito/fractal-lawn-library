# Fractal Lawns examples

These examples use the Python SDK to turn self-similar strings into black-and-white PNGs. Install the SDK from the project directory with `python -m pip install .`. Each snippet can run on its own. [Setup and code guide](README.md)

## 1. Cantor string

The Cantor rule removes the middle third of each retained interval. The black segments show the gaps accumulated after four subdivisions, drawn as a single horizontal band.

![A horizontal strip showing the gaps of the depth-4 Cantor string](examples/cantor-string-depth-4.png)

```python
from PIL import Image

from fractal_lawns import FractalString

width = 1000
mask = FractalString.cantor().gap_mask(width, depth=4)
row = Image.frombytes("L", (width, 1), bytes(0 if gap else 255 for gap in mask))
band = row.convert("1", dither=Image.Dither.NONE)
image = Image.new("1", (width, 200), 1)
image.paste(band.resize((width, 21), Image.Resampling.NEAREST), (0, 90))
image.save("cantor-string-depth-4.png")
```

## 2. Cantor lawn

Use the same Cantor rule on both axes. A pixel is black when its row and column both fall in a gap. The central square comes from pairing the first middle-third gap with itself.

![A square Cantor lawn with a large central square and smaller rectangles around it](examples/cantor-lawn-depth-4.png)

```python
from fractal_lawns import FractalLawn, FractalString

cantor = FractalString.cantor()
lawn = FractalLawn((cantor, cantor))
lawn.render((1000, 1000), depth=4).save("cantor-lawn-depth-4.png")
```

## 3. Two views of a three-dimensional lawn

Give the lawn three rules. Axis `0` uses an asymmetric rule, axis `1` uses Cantor's middle thirds, and axis `2` uses the four retained pieces and two gaps from Lapidus's Figure 2.1. Both views use Cantor vertically, so the horizontal bands line up while the column pattern changes. [Figure 2.1 construction](README.md#lapiduss-construction)

```python
from fractal_lawns import FractalLawn, FractalString, Segment

asymmetric = FractalString((Segment.keep(2), Segment.gap(1), Segment.keep(1)))
cantor = FractalString.cantor()
lapidus = FractalString((
    Segment.keep(6), Segment.gap(3), Segment.keep(4),
    Segment.gap(3), Segment.keep(4), Segment.keep(4),
))
lawn = FractalLawn((asymmetric, cantor, lapidus))

lawn.render((1200, 800), depth=5, axes=(0, 1)).save("mixed-lawn.png")
lawn.render((1200, 800), depth=5, axes=(2, 1)).save("lapidus-cantor-lawn.png")
```

**Axes `(0, 1)`** · Asymmetric horizontally, Cantor vertically

![The asymmetric and Cantor view of the lawn](examples/mixed-lawn.png)

**Axes `(2, 1)`** · Lapidus horizontally, Cantor vertically

![The Lapidus and Cantor view with the same horizontal bands and different columns](examples/lapidus-cantor-lawn.png)
