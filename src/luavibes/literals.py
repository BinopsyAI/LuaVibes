"""Lua source literal rendering that also works on 5.1."""

from __future__ import annotations

import math
import re

from .chunk.prototype import Constant

RESERVED = set(
    """and break do else elseif end false for function goto if in local nil not or
                  repeat return then true until while""".split()
)
_ESCAPES = {
    34: r"\"",
    92: r"\\",
    10: r"\n",
    13: r"\r",
    9: r"\t",
    7: r"\a",
    8: r"\b",
    11: r"\v",
    12: r"\f",
}
_BYTES = tuple(_ESCAPES.get(b, chr(b) if 32 <= b <= 126 else f"\\{b:03d}") for b in range(256))


def string_preview(value: bytes) -> str:
    """Render a bounded LuaJIT string comment without splitting an escape."""
    if len(value) <= 178:
        text = literal(value, "5.1")
        if len(text) <= 180:
            return text
    suffix = f"... ({len(value)} bytes)"
    remaining = 180 - 2 - len(suffix)
    parts = []
    for byte in value:
        escaped = _BYTES[byte]
        if len(escaped) > remaining:
            break
        parts.append(escaped)
        remaining -= len(escaped)
    return '"' + "".join(parts) + '"' + suffix


def identifier(value: bytes | None) -> str | None:
    if value and re.fullmatch(rb"[a-zA-Z_][a-zA-Z_0-9]*", value):
        text = value.decode("ascii")
        if text not in RESERVED:
            return text
    return None


def global_identifier(value: Constant, variant: str) -> str | None:
    """Names encoded by GETGLOBAL/SETGLOBAL in Lua 5.1 and lowered LuaJIT."""
    if not isinstance(value, bytes):
        return None
    if variant == "historic-ir" and value in (b"true", b"false", b"for", b"in", b"break"):
        return value.decode("ascii")
    if value == b"goto":
        # A regular name in 5.1, and contextual in LuaJIT.
        return "goto"
    if variant == "normalized" and not value.isascii():
        # LuaJIT permits high bytes in identifiers. Re-encoding source must
        # reproduce every byte, including in the global table key.
        if re.fullmatch(rb"[A-Za-z_\x80-\xff][A-Za-z_0-9\x80-\xff]*", value):
            try:
                return value.decode("utf-8")
            except UnicodeDecodeError:
                return None
    return identifier(value)


def literal(value: Constant, version: str, variant: str = "standard") -> str:
    if value is None:
        return "nil"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, bytes):
        return '"' + "".join(_BYTES[b] for b in value) + '"'
    if isinstance(value, float):
        if math.isnan(value):
            # 5.2 folds overflow subtraction into a NaN constant. It
            # deliberately leaves division by zero as an extra operation.
            return "(1e400 - 1e400)" if version == "5.2" else "(0/0)"
        if math.isinf(value):
            return "-1e400" if value < 0 else "1e400"
        # LNUM stores integers and floats independently. Dropping the
        # decimal point can change the result of subsequent arithmetic.
        if (
            version <= "5.2"
            and not variant.startswith("lnum")
            and value.is_integer()
            and 0 < abs(value) <= 2**53
        ):
            return str(int(value))
    if isinstance(value, int) and value in (-(2**63), -(2**31)):
        return f"({value + 1} - 1)"
    return repr(value)
