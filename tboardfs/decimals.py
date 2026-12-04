"""Decimals of a fixed number of significant digits near a float."""


def near(value: float, digits: int) -> list[float]:
    """Return the decimals of some digits nearest to value, nearest first."""
    mantissa, exponent = f"{value:.{digits - 1}e}".split("e")
    whole = int(mantissa.replace(".", ""))
    scale = int(exponent) - digits + 1
    return [float(f"{whole + step}e{scale}") for step in (0, -1, 1)]
