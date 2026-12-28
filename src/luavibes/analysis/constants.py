"""Conservative portable evaluation for primitive values known at an SSA use."""

from __future__ import annotations

import math
import operator
import struct

from ..chunk.header import Header
from ..chunk.prototype import Constant
from ..opcodes import Instruction

_OPS = {
    "ADD": operator.add,
    "SUB": operator.sub,
    "MUL": operator.mul,
    "BAND": operator.and_,
    "BOR": operator.or_,
    "BXOR": operator.xor,
}
FOLDABLE = set(_OPS) | {"UNM", "NOT", "BNOT", "LEN"}


def same(value: Constant, other: Constant) -> bool:
    """Do not identify booleans with numbers, integer with float, or the two zeros."""
    if type(value) is not type(other) or value != other:
        return False
    if isinstance(value, float) and isinstance(other, float) and value == 0:
        return math.copysign(1, value) == math.copysign(1, other)
    return True


def evaluate(
    i: Instruction,
    registers: dict[int, Constant],
    pool: list[Constant],
    header: Header | None = None,
) -> Constant:
    """None means unknown. No supported operation here can itself return nil."""

    def operand(index: int) -> Constant:
        if not i.modern and index >= i.rk_base:
            return pool[index - i.rk_base]
        return registers.get(index)

    left = operand(i.b)
    if i.name == "NOT":
        return left is None or left is False
    if i.name == "LEN" and isinstance(left, bytes):
        if i.version >= "5.3" or (
            header and (header.integral or header.variant.startswith("lnum"))
        ):
            return len(left)
        if header and header.number_size == 4:
            # Before Lua 5.3 a string length is stored as lua_Number.
            # At the 24-bit precision boundary the VM rounds odd lengths.
            return float(struct.unpack(">f", struct.pack(">f", len(left)))[0])
        return float(len(left))
    if type(left) is not int:
        return None
    # LuaJIT KSHORT uses an integer encoding but arithmetic can still
    # produce an IEEE negative zero. PUC and LNUM integer zeros stay integral.
    jit = header is not None and header.variant == "normalized"
    if i.name == "UNM":
        if jit and left == 0:
            return -0.0
        result = -left
    elif i.name == "BNOT":
        result = ~left
    elif i.semantic in _OPS:
        right: Constant
        if i.name == "ADDI":
            right = i.sc
        elif i.name.endswith("K"):
            right = pool[i.c]
        else:
            right = operand(i.c)
        if type(right) is not int:
            return None
        result = _OPS[i.semantic](left, right)
        if jit and i.semantic == "MUL" and result == 0 and (left < 0 or right < 0):
            return -0.0
    else:
        return None
    # Stay exact for either integer width. In particular, never assume Python's
    # infinite precision or the host's floating point rules are Lua's rules.
    return result if -(2**31) <= result < 2**31 else None
