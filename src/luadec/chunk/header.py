"""Version and ABI detection for PUC-Rio and supported embedded Lua layouts."""

from __future__ import annotations

from dataclasses import dataclass

from ..binary.reader import ByteOrder, Reader
from ..errors import ChunkError
from ..stack.versions import STACK_VERSIONS

MAGIC = b"\x1bLua"
CHECK = b"\x19\x93\r\n\x1a\n"
VERSIONS = {0x50 + n: f"5.{n}" for n in range(6)}


@dataclass(frozen=True, slots=True)
class Header:
    version: str
    endian: ByteOrder
    int_size: int | None
    size_t: int | None
    instruction_size: int
    integer_size: int | None
    number_size: int
    integral: bool
    main_upvalues: int | None
    length: int
    variant: str = "standard"
    dump_flags: int = 0

    @property
    def numeric32(self) -> bool:
        """True for a PUC-Lua build using the tested 32-bit numeric layout."""
        return (
            self.variant == "standard"
            and self.version in ("5.1", "5.2", "5.3", "5.4", "5.5")
            and self.number_size == 4
            and not self.integral
            and self.integer_size == (4 if self.version >= "5.3" else None)
        )


def version_name(value: str | int) -> str:
    for name in (*VERSIONS.values(), *STACK_VERSIONS.values(), "2.5", "3.0"):
        if str(value) in (name, name.replace(".", "")):
            return name
    raise ChunkError(f"unsupported Lua version {value!r}")


def _size(r: Reader, name: str, valid: tuple[int, ...] = (4, 8)) -> int:
    size = r.byte()
    if size not in valid:
        r.fail(f"unsupported {name} size {size}")
    return size


def _detect(r: Reader, width: int, expected: int) -> ByteOrder:
    data = r.take(width)
    orders: tuple[ByteOrder, ...] = ("little", "big")
    for order in orders:
        if int.from_bytes(data, order, signed=True) == expected:
            return order
    r.fail("invalid integer or byte order marker")


def read_header(r: Reader, override: str | int | None = None) -> Header:
    r.expect(MAGIC, "Lua signature")
    raw = r.byte()
    version = (
        VERSIONS.get(raw, STACK_VERSIONS.get(raw)) if override is None else version_name(override)
    )
    if version is None:
        r.fail(f"unsupported Lua version byte {raw:#x}")
    if version in STACK_VERSIONS.values() or version in ("2.5", "3.0"):
        from ..stack.header import read_stack_header

        return read_stack_header(r, version)
    int_size: int | None
    size_t: int | None
    if version == "5.0":
        from ..stack.header import marker as number_marker

        r.order = "little" if r.flag() else "big"
        int_size = _size(r, "int")
        size_t = _size(r, "size_t")
        inst = _size(r, "instruction")
        r.expect(b"\x06\x08\x09\x09", "Lua 5.0 bit layout")
        num = _size(r, "number")
        _, integral = number_marker(r, num, 3.14159265358979323846e7)
        return Header(
            version, r.order, int_size, size_t, inst, None, num, integral, None, r.pos - r.start
        )
    if r.byte():
        r.fail("unsupported binary format")
    integral = False
    variant = "standard"
    int_size = size_t = integer = nup = None
    if version <= "5.2":
        r.order = "little" if r.flag() else "big"
        int_size = _size(r, "int")
        size_t = _size(r, "size_t")
        inst = _size(r, "instruction", (4,))
        num = _size(r, "number")
        flag = r.byte()
        if version == "5.1" and flag in (4, 8):
            # LNUM repurposes the integral-number flag to store sizeof(lua_Integer).
            integer = flag
            variant = f"lnum{flag * 8}"
        elif flag in (0, 1):
            integral = bool(flag)
        else:
            r.fail("invalid numeric flag")
        if version == "5.2":
            r.expect(CHECK, "Lua tail")
    else:
        r.expect(CHECK, "Lua data marker")
        if version == "5.5":
            int_size = _size(r, "int")
            r.order = _detect(r, int_size, -0x5678)
            inst = _size(r, "instruction", (4,))
            if r.uint(inst) != 0x12345678:
                r.fail("bad instruction marker")
            integer = _size(r, "lua_Integer")
            if r.uint(integer, signed=True) != -0x5678:
                r.fail("bad lua_Integer marker")
            num = _size(r, "lua_Number")
        else:
            if version == "5.3":
                int_size = _size(r, "int")
                size_t = _size(r, "size_t")
            inst = _size(r, "instruction", (4,))
            integer = _size(r, "lua_Integer")
            num = _size(r, "lua_Number")
            # Some embedded 5.4 writers replace the two test numbers with a
            # single zero. Prefer the full big-endian marker, which also starts
            # with zero. Only claim the observed 4/8/8 little-endian variant.
            marker = r.data[r.pos : min(r.end, r.pos + integer)]
            if (
                version == "5.4"
                and integer == num == 8
                and marker[:1] == b"\x00"
                # The first source-length byte cannot be a leading zero.
                # This also rejects a corrupted low byte on a stock marker.
                and len(marker) >= 3
                and marker[2] != 0
                and marker != (0x5678).to_bytes(integer, "big")
            ):
                r.byte()
                r.order = "little"
                variant = "compact54-le"
            else:
                r.order = _detect(r, integer, 0x5678)
        if variant == "standard" and r.number(num) != (-370.5 if version == "5.5" else 370.5):
            r.fail("floating-point format mismatch")
        nup = r.byte()
    return Header(
        version,
        r.order,
        int_size,
        size_t,
        inst,
        integer,
        num,
        integral,
        nup,
        r.pos - r.start,
        variant,
    )
