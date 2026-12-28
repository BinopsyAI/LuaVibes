"""Numeric token semantics of the original 3.1 lexer and 3.2 text loader."""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from functools import lru_cache

from ..errors import ReconstructionError

_NUMBER = re.compile(r"[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?")


def decimal_value(text: str, version: str) -> float:
    """Model the two rounding sequences with binary64 operations."""
    if not _NUMBER.fullmatch(text):
        raise ValueError("invalid historical numeric spelling")
    mantissa, _, suffix = text.lstrip("+-").lower().partition("e")
    exponent = int(suffix or "0")
    whole, _, fraction = mantissa.partition(".")
    value = 0.0
    for digit in whole:
        value = value * 10 + int(digit)
    if version == "3.1":
        place = 0.1
        for digit in fraction:
            value += int(digit) * place
            place /= 10
        # 3.1 multiplies the running value at each exponent step.
        base = 0.1 if exponent < 0 else 10.0
        power = abs(exponent)
        while power:
            if power & 1:
                value *= base
            power >>= 1
            base *= base
    else:
        # 3.2 concatenates all the digits and then applies the full
        # power once. Its textual dump loader uses the same routine.
        for digit in fraction:
            value = value * 10 + int(digit)
        exponent -= len(fraction)
        base = 10.0
        scale = 1.0
        power = abs(exponent)
        while power:
            if power & 1:
                scale *= base
            power >>= 1
            base *= base
        value = value / scale if exponent < 0 else value * scale
    return -value if text.startswith("-") else value


def _spellings(value: float) -> Iterator[str]:
    # Start with short and human-readable forms. A different location
    # for the decimal point can change the last rounding step.
    yield repr(value)
    for precision in range(1, 18):
        yield format(value, f".{precision}g")
        yield format(value, f".{precision - 1}e")
    for precision in range(1, 20):
        significand, suffix = format(value, f".{precision - 1}e").split("e")
        digits = significand.replace(".", "")
        for slide in range(-8, min(18, precision + 5)):
            at = slide + 1
            if at < 1:
                moved = "0." + "0" * (-at) + digits
            elif at >= len(digits):
                moved = digits.ljust(at, "0")
            else:
                moved = digits[:at] + "." + digits[at:]
            exp = int(suffix) - slide
            yield moved + (f"e{exp}" if exp else "")


@lru_cache(maxsize=4096)
def _positive(value: float, version: str) -> str:
    for token in _spellings(value):
        if decimal_value(token, version) == value:
            return token
    # Reversing the *historical* exponent scale gives additional
    # candidate mantissas for decimals near a rounding boundary.
    magnitude = math.floor(math.log10(value))
    for shift in range(16):
        exponent = magnitude - shift
        scale = decimal_value(f"1e{exponent}", version)
        if not scale or not math.isfinite(scale):
            continue
        mantissa = value / scale
        if not math.isfinite(mantissa):
            continue
        for places in range(max(0, 11 - shift), 18 - shift):
            text = f"{mantissa:.{places}f}e{exponent}"
            if decimal_value(text, version) == value:
                return text
    raise ReconstructionError(f"no exact Lua {version} decimal spelling for {value}")


def spelling(value: float, version: str) -> str:
    if not math.isfinite(value):
        raise ReconstructionError(f"nonfinite Lua {version} numeric constant")
    return ("-" if math.copysign(1, value) < 0 else "") + _positive(abs(value), version)
