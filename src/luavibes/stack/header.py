"""Old chunks can use different byte orders for sizes and numeric constants."""

from __future__ import annotations

import struct

from ..binary.reader import ByteOrder, Reader
from ..chunk.header import Header

PI_TEST = 3.14159265358979323846e8


def marker(r: Reader, width: int, expected: float, native: bool = False) -> tuple[ByteOrder, bool]:
    if width not in (4, 8):
        r.fail(f"unsupported number size {width}")
    sample = r.take(width)
    orders: tuple[ByteOrder, ...] = ("little", "big") if native else (r.order,)
    for order in orders:
        fmt = ("<" if order == "little" else ">") + ("f" if width == 4 else "d")
        if sample == struct.pack(fmt, expected):
            return order, False
        if int.from_bytes(sample, order, signed=True) == int(expected):
            return order, True
    r.fail("invalid numeric marker")


def read_stack_header(r: Reader, version: str) -> Header:
    integral = False
    size: int | None = None
    integer: int | None = None
    instr = 1
    variant = "stack"
    r.order = "big"
    if version in {"2.4", "2.5", "3.0", "2.5-3.0"}:
        if version == "2.4":
            size = 4
        else:
            r.expect(b"\x02\x04", "word and float widths")
            size = r.byte()
            if size not in (4, 8):
                r.fail("invalid function reference width")
        variant = "stack-23" if version == "2.4" else "stack-25"
        flag = r.take(2)
        if flag not in (b"\x34\x12", b"\x12\x34"):
            r.fail("invalid word byte order")
        r.order = "little" if flag[0] == 0x34 else "big"
        integer = 2
        number = 4
        r.expect(
            struct.pack("<f" if r.order == "little" else ">f", 0.123456789e-23), "float marker"
        )
    elif version == "3.1":
        encoding = r.take(1)
        number = r.byte()
        if encoding not in {b"d", b"f", b"l", b"?"} or (
            encoding != b"?" and number != (8 if encoding == b"d" else 4)
        ):
            r.fail("invalid 3.1 number encoding")
        order, integral = marker(r, number, PI_TEST, encoding == b"?")
        if encoding != b"?" and integral != (encoding == b"l"):
            r.fail("3.1 numeric tag disagrees with marker")
        integer = 2
        variant = "stack31-" + order
    elif version == "3.2":
        integer = 4
        number = r.byte()
        if number:
            order, integral = marker(r, number, PI_TEST, True)
            variant = "stack32-" + order
        else:
            variant = "stack32-text"
    else:
        r.order = "little" if r.flag() else "big"
        integer, size, instr = r.byte(), r.byte(), r.byte()
        if any(width not in (4, 8) for width in (integer, size, instr)):
            r.fail("unsupported Lua 4.0 field width")
        r.expect(b"\x20\x06\x09", "4.0 instruction layout")
        number = r.byte()
        _, integral = marker(r, number, PI_TEST)
    return Header(
        version,
        r.order,
        integer,
        size,
        instr,
        None,
        number,
        integral,
        None,
        r.pos - r.start,
        variant,
    )
