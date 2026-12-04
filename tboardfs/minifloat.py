"""Float formats of at most 8 bits, such as float8 and float4."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import numpy as np

from tboardfs.decimals import near

_SINGLE_DIGITS = 9


@dataclass(frozen=True, slots=True)
class Minifloat:
    """A float format of at most 8 bits whose values widen exactly to float32.

    The specials follow the format's name: "ieee" has infinities and NaNs at
    the largest exponent, "fn" has one NaN magnitude at the top and no
    infinity, "fnuz" has one NaN at the pattern of negative zero, and
    "finite" has none. A format without mantissa bits has no subnormals.
    """

    name: str
    exponent: int
    mantissa: int
    bias: int
    specials: Literal["ieee", "fn", "fnuz", "finite"]
    signed: bool = True

    @staticmethod
    def of(dtype: object) -> "Minifloat | None":
        """Return the format of a TensorProto dtype id, if it is a minifloat."""
        return MINIFLOATS.get(dtype) if isinstance(dtype, int) else None

    @property
    def mask(self) -> int:
        """Return the mask of the bits that hold one value."""
        return (1 << (self.signed + self.exponent + self.mantissa)) - 1

    def value(self, pattern: int) -> float:
        """Return the value of a pattern; the bits above the format are ignored."""
        pattern &= self.mask
        magnitude = pattern & ((1 << (self.exponent + self.mantissa)) - 1)
        negative = pattern != magnitude
        exponent = magnitude >> self.mantissa
        fraction = magnitude & ((1 << self.mantissa) - 1)
        top = exponent == (1 << self.exponent) - 1
        if self.specials == "ieee" and top:
            value = math.inf if fraction == 0 else math.nan
        elif (
            self.specials == "fn" and top and fraction == (1 << self.mantissa) - 1
        ) or (self.specials == "fnuz" and negative and magnitude == 0):
            value = math.nan
        elif exponent == 0 and self.mantissa:
            value = math.ldexp(fraction, 1 - self.bias - self.mantissa)
        else:
            whole = (1 << self.mantissa) | fraction
            value = math.ldexp(whole, exponent - self.bias - self.mantissa)
        return -value if negative else value

    def table(self) -> np.ndarray:
        """Return the float32 value of every pattern of one byte."""
        return np.array([self.value(pattern) for pattern in range(256)], np.float32)

    def shortest(self, values: np.ndarray) -> np.ndarray:
        """Return the shortest decimal of each value, as float64.

        A decimal reads back as the format value nearest to it, with ties to
        the even pattern. The largest finite magnitude, and the smallest one
        of a format without zero, round as if the gap on their open side were
        the gap on their other side.
        """
        top = self.mask >> self.signed
        magnitudes = [self.value(pattern) for pattern in range(top + 1)]
        magnitudes = [value for value in magnitudes if math.isfinite(value)]
        bits = np.ascontiguousarray(values, np.float32).view(np.uint32)
        unique, inverse = np.unique(bits, return_inverse=True)
        floats = unique.view(np.float32).tolist()
        table = [self._decimal(value, magnitudes) for value in floats]
        return np.array(table, np.float64)[inverse].reshape(values.shape)

    @staticmethod
    def _decimal(value: float, magnitudes: list[float]) -> float:
        if not math.isfinite(value) or value == 0:
            return value
        size = abs(value)
        index = magnitudes.index(size)
        lower = size - magnitudes[index - 1] if index else None
        upper = magnitudes[index + 1] - size if index + 1 < len(magnitudes) else None
        below = (lower if lower is not None else upper or 0.0) / 2
        above = (upper if upper is not None else below * 2) / 2
        even = index % 2 == 0
        for digits in range(1, _SINGLE_DIGITS + 1):
            exact = [
                candidate
                for candidate in near(value, digits)
                if candidate != 0
                and (candidate < 0) == (value < 0)
                and Minifloat._inside(abs(candidate) - size, below, above, even=even)
            ]
            if exact:
                return min(exact, key=lambda c: abs(c - value))
        raise AssertionError(f"{value} needs more than {_SINGLE_DIGITS} digits")

    @staticmethod
    def _inside(offset: float, below: float, above: float, *, even: bool) -> bool:
        """Return whether an offset from a value rounds back to that value.

        A tie at either end rounds to the even pattern.
        """
        return -below < offset < above or (even and offset in (-below, above))


MINIFLOATS: Mapping[int, Minifloat] = MappingProxyType(
    {
        24: Minifloat("float8_e5m2", 5, 2, 15, "ieee"),
        25: Minifloat("float8_e4m3fn", 4, 3, 7, "fn"),
        26: Minifloat("float8_e4m3fnuz", 4, 3, 8, "fnuz"),
        27: Minifloat("float8_e4m3b11fnuz", 4, 3, 11, "fnuz"),
        28: Minifloat("float8_e5m2fnuz", 5, 2, 16, "fnuz"),
        33: Minifloat("float4_e2m1fn", 2, 1, 1, "finite"),
        34: Minifloat("float8_e8m0fnu", 8, 0, 127, "fn", signed=False),
    }
)
