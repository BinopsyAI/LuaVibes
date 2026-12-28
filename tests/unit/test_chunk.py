from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from luavibes import ChunkError, Limits, load
from luavibes.binary.reader import Reader
from luavibes.chunk.header import CHECK, MAGIC, read_header
from luavibes.chunk.lua55 import Lua55
from luavibes.literals import literal

VERSIONS = ["5.1", "5.2", "5.3", "5.4", "5.5"]


@pytest.mark.parametrize("version", VERSIONS)
def test_every_truncation(fixtures: Path, version: str) -> None:
    data = (fixtures / f"chunks/armv7-{version}-debug.luac").read_bytes()
    for stop in range(len(data)):
        with pytest.raises(ChunkError):
            load(data[:stop])
    chunk = load(data)
    assert chunk.source == "=stdin"
    assert chunk.length == len(data)
    assert chunk.main.locals and chunk.main.lines and chunk.main.children


@pytest.mark.parametrize("byte", [0, 4, 5, 6, 8, 12, 13, 17, 18, 22, 24, 31, 39])
def test_malformed_header(binary: bytes, byte: int) -> None:
    bad = bytearray(binary)
    bad[byte] ^= 0xFF
    with pytest.raises(ChunkError):
        load(bad)


@pytest.mark.parametrize("order", ["little", "big"])
def test_custom_numeric_layout(order: str) -> None:
    # A stock 5.3 LUA_32BITS header and a 5.1 integral lua_Number.
    wire = "<" if order == "little" else ">"
    data = MAGIC + b"\x53\0" + CHECK + b"\4\4\4\4\4" + struct.pack(wire + "ifB", 0x5678, 370.5, 0)
    header = read_header(Reader(data))
    assert (header.endian, header.number_size, header.integer_size) == (order, 4, 4)
    blob = MAGIC + b"\x51\0" + bytes([int(order == "little"), 4, 4, 4, 4, 1])
    blob += struct.pack(wire + "iii4BIII", 0, 0, 0, 0, 0, 2, 2, 1, 30 | (1 << 23), 1)
    blob += b"\3" + struct.pack(wire + "iIIII", -152, 0, 0, 0, 0)
    chunk = load(blob)
    assert chunk.header.integral
    assert chunk.main.constants == [-152]


def test_bounds_and_overrides(binary: bytes) -> None:
    with pytest.raises(ChunkError, match="outside"):
        load(binary, offset=-1)
    with pytest.raises(ChunkError, match="excessive"):
        load(binary, limits=Limits(items=1))
    with pytest.raises(ChunkError, match="string"):
        load(binary, limits=Limits(strings=2))
    with pytest.raises(ChunkError, match="recursion"):
        load(binary, limits=Limits(depth=0))
    patched = binary[:4] + b"\x60" + binary[5:]
    with pytest.raises(ChunkError, match="version"):
        load(patched)
    assert load(patched, version=55).version == "5.5"


def test_string_pool_and_zigzag(binary: bytes) -> None:
    header = load(binary).header
    parser = Lua55(Reader(b"\x04a\0b\0\0\x01\0\x00\0\x02"), header, Limits())
    assert parser.string() == b"a\0b"
    assert parser.string() == b"a\0b"
    assert parser.string() is None
    with pytest.raises(ChunkError, match="string reference"):
        parser.string()
    parser = Lua55(Reader(b"\x01\x03\x04\x81" + b"\xff" * 8 + b"\x7f"), header, Limits())
    assert [parser.lua_integer() for _ in range(4)] == [-1, -2, 2, -(2**63)]


def test_varint_and_limits() -> None:
    assert Reader(b"\x01\x82").varint(stop_bit=True) == 130
    assert Reader(b"\x81\x02").varint(stop_bit=False) == 130
    for data, stop in [(b"\0" * 20, True), (b"\xff" * 20, False)]:
        with pytest.raises(ChunkError, match="varint"):
            Reader(data).varint(stop_bit=stop)
    with pytest.raises(ChunkError, match="truncated"):
        Reader(b"").take(-1)


def test_byte_strings_and_anchors(binary: bytes) -> None:
    assert literal(b'"\x00\xff4\n', "5.1") == r'"\"\000\2554\n"'
    header = load(binary).header
    parser = Lua55(Reader(b"a" * 4 + struct.pack("<iiii", 0, 500, 130, 630)), header, Limits())
    parser.r.take(1)
    assert parser.anchors(2) == [(0, 500), (130, 630)]


def test_full_matrix_manifest(fixtures: Path) -> None:
    records = json.loads((fixtures / "chunks/manifest.json").read_text())
    expected = {
        f"{arch}-{v}-{tag}.luac"
        for arch in ("x86", "x86_64", "armv7", "aarch64", "riscv64", "ppc64", "mips64")
        for v in VERSIONS
        for tag in ("strip", "debug")
    }
    assert set(records) == expected


def test_invalid_operand_is_not_a_candidate(binary: bytes) -> None:
    from luavibes import scan

    data = bytearray(binary)
    offset = load(data).main.code_offset
    data[offset : offset + 4] = (3 | (5000 << 15)).to_bytes(4, "little")
    assert list(scan(b"x" + data)) == []
    assert [i.offset for i in scan(b"x" + data + binary)] == [1 + len(data)]


def test_short_and_extended_strings() -> None:
    from luavibes.chunk.lua53 import Lua53

    value = b"hello\0" * 100
    header = read_header(
        Reader(MAGIC + b"\x53\0" + CHECK + b"\4\4\4\4\4" + struct.pack(">ifB", 0x5678, 370.5, 0))
    )
    r = Reader(b"\xff" + (len(value) + 1).to_bytes(4, "big") + value + b"\x04abc")
    r.order = header.endian
    parser = Lua53(r, header, Limits())
    assert parser.string() == value and parser.string() == b"abc"
