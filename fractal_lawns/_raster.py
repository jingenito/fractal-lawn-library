"""Pack a two-axis Boolean tensor into a black-and-white Pillow image."""

from typing import TYPE_CHECKING

from .tensor import FactorizedTensor

if TYPE_CHECKING:
    from PIL import Image

    from .affine import _AffineSamples

_MASK_TO_GRAY = bytes.maketrans(b"\x00\x01", b"\xff\x00")


def render_2d(tensor: "FactorizedTensor | _AffineSamples") -> "Image.Image":
    """Render a sampled view whose axes are ordered horizontal, then vertical."""
    from PIL import Image

    size = tensor.shape
    if len(size) != 2 or 0 in size:
        raise ValueError("Rendering requires two nonempty grid axes.")
    if not isinstance(tensor, FactorizedTensor):
        width, height = size
        stride = (width + 7) // 8
        packed = bytearray(stride * height)
        for row in range(height):
            offset = row * stride
            for column in range(width):
                if not tensor[column, row]:
                    packed[offset + column // 8] |= 0x80 >> (column % 8)
        return Image.frombytes("1", size, bytes(packed))

    if not tensor.has_true_entries:
        return Image.new("1", size, 1)

    # Every row is either the same horizontal pattern or entirely white.
    x_mask, y_mask = tensor._factors
    axis_row = Image.frombytes("L", (size[0], 1), bytes(x_mask).translate(_MASK_TO_GRAY))
    gap_row = axis_row.convert("1", dither=Image.Dither.NONE).tobytes()
    blank_row = b"\xff" * len(gap_row)
    packed_rows = b"".join(gap_row if is_gap else blank_row for is_gap in y_mask)
    return Image.frombytes("1", size, packed_rows)
