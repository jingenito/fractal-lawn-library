"""Boolean tensors stored as products of one-dimensional masks."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import prod
from sys import maxsize

_Mask = bytes | memoryview
_Selector = int | slice
_Key = _Selector | tuple[_Selector, ...]


def _selectors(key: _Key, dimension: int) -> tuple[_Selector, ...]:
    selectors = key if isinstance(key, tuple) else (key,)
    if len(selectors) > dimension:
        raise IndexError("Too many indices for the tensor.")
    if any(type(selector) is not int and not isinstance(selector, slice) for selector in selectors):
        raise TypeError("Tensor indices must be integers or slices.")
    return selectors


def _dense_count(shape: tuple[int, ...], max_entries: int) -> int:
    if type(max_entries) is not int or max_entries < 0:
        raise ValueError("max_entries must be a non-negative integer.")
    count = prod(shape)
    if count > max_entries:
        raise ValueError("The dense tensor exceeds the max_entries budget.")
    if count > maxsize:
        raise ValueError("The dense tensor exceeds Python's maximum byte length.")
    return count


@dataclass(frozen=True, slots=True, init=False, eq=False, repr=False)
class FactorizedTensor:
    """A Boolean product with lazy indexing and rectangular views."""

    _factors: tuple[_Mask, ...]
    _active: bool

    def __init__(self, factors: Iterable[bytes]) -> None:
        masks = tuple(factors)
        if not masks:
            raise ValueError("A tensor needs at least one factor.")
        for mask in masks:
            if not isinstance(mask, bytes):
                raise TypeError("Each factor must be an immutable bytes mask.")
            if mask.count(0) + mask.count(1) != len(mask):
                raise ValueError("Factor bytes must be 0 or 1.")
        object.__setattr__(self, "_factors", masks)
        object.__setattr__(self, "_active", True)

    @classmethod
    def _from_factors(cls, factors: tuple[_Mask, ...], *, active: bool = True) -> "FactorizedTensor":
        tensor = object.__new__(cls)
        object.__setattr__(tensor, "_factors", factors)
        object.__setattr__(tensor, "_active", active)
        return tensor

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the sample count on each axis."""
        return tuple(len(mask) for mask in self._factors)

    @property
    def factors(self) -> tuple[memoryview, ...]:
        """Return read-only views of the retained axis masks."""
        return tuple(memoryview(mask) for mask in self._factors)

    @property
    def has_true_entries(self) -> bool:
        """Return whether the tensor contains any true entry."""
        return self._active and all(1 in mask for mask in self._factors)

    def __getitem__(self, key: _Key) -> "bool | FactorizedTensor":
        """Index an entry or form a view, leaving trailing axes whole by default."""
        selectors = _selectors(key, len(self._factors))
        factors: list[_Mask] = []
        active = self._active
        for selector, mask in zip(selectors, self._factors):
            if isinstance(selector, slice):
                factors.append(memoryview(mask)[selector])
            else:
                value = mask[selector]
                active = active and bool(value)

        factors.extend(self._factors[len(selectors):])
        if not factors:
            return active
        return self._from_factors(tuple(factors), active=active)

    def materialize(self, *, max_entries: int) -> bytes:
        """Return dense row-major bytes after checking the caller's entry budget."""
        count = _dense_count(self.shape, max_entries)
        if count == 0 or not self.has_true_entries:
            return bytes(count)

        dense = bytes(self._factors[-1])
        for mask in reversed(self._factors[:-1]):
            block_size = len(dense)
            expanded = bytearray(len(mask) * block_size)
            for index, value in enumerate(mask):
                if value:
                    start = index * block_size
                    expanded[start:start + block_size] = dense
            dense = bytes(expanded)
        return dense
