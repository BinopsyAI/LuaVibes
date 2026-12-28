from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from luavibes import (
    ChunkError,
    Limits,
    LuaError,
    OpcodeTable,
    decompile,
    disassemble,
    listing,
    load,
    scan,
)
from luavibes.analysis import dump_ssa
from luavibes.jit.opcodes import NAMES, decode
from luavibes.jit.reader import JitPrototype

SAMPLES = Path(__file__).resolve().parents[1] / "fixtures/dialects"
FILES = json.loads((SAMPLES / "manifest.json").read_text())


@pytest.mark.parametrize("filename", sorted(FILES))
def test_supported_layouts(filename: str) -> None:
    example = FILES[filename]
    binary = (SAMPLES / filename).read_bytes()
    assert hashlib.sha256(binary).hexdigest() == example["sha256"]
    prefix = b"#!/usr/bin/env lua\r\n"
    chunk = load(prefix + binary + b"trailing")
    assert chunk.offset == len(prefix) and chunk.length == len(binary)
    assert chunk.stripped == example["stripped"] and chunk.header.endian == example["endian"]
    assert next(scan(prefix + binary)).chunk == chunk
    producer = example["producer"]
    listing_data = json.loads(disassemble(chunk, as_json=True))
    assert listing_data["offset"] == len(prefix)
    assert len(listing_data["functions"]) == len(list(chunk.main.walk()))
    for (_, p), fn in zip(chunk.main.walk(), listing_data["functions"], strict=True):
        assert p.code == [i["word"] for i in fn["instructions"]]
        for row in fn["instructions"]:
            at = row["offset"]
            assert (
                int.from_bytes((prefix + binary)[at : at + 4], chunk.header.endian) == row["word"]
            )
    if producer.startswith("lnum"):
        assert chunk.header.variant == producer
        assert chunk.header.integer_size == int(producer[-2:]) // 8
        assert any(type(v) is int and v == 1234567890 for v in chunk.main.constants)
    elif producer.startswith("compact"):
        assert chunk.header.variant == "compact54-le" and chunk.header.length == 17
    else:
        assert chunk.is_jit
        assert isinstance(chunk.main, JitPrototype)
        assert chunk.header.dump_flags & 1 == int(producer == "jit-mips64")
        assert chunk.version == ("LuaJIT 2.0" if producer == "luajit-v2.0" else "LuaJIT 2.1")
        assert "FNEW" in disassemble(chunk)
        assert "TSETM" in disassemble(chunk)
        assert "Normalized LuaJIT" in dump_ssa(chunk)
        assert "FNEW" in decompile(chunk, annotate=True)
        names: set[str] = set()
        for _, proto in chunk.main.walk():
            assert isinstance(proto, JitPrototype)
            names.update(op.name for op in decode(proto, chunk.version))
        assert "TDUP" in names
    source = decompile(chunk)
    assert r"\000z\255" in source
    assert "print(" in source
    assert "invalid:" not in disassemble(chunk)


@pytest.mark.parametrize(
    "name", ["luajit-v2.0", "jit-armv7", "jit-mips64", "compact54-le", "lnum64", "lnum32"]
)
def test_truncation(name: str) -> None:
    data = (SAMPLES / f"{name}-debug.luac").read_bytes()
    for stop in range(len(data)):
        with pytest.raises(ChunkError):
            load(data[:stop])


def test_mixed_targets_and_unsupported_dump() -> None:
    lj = (SAMPLES / "jit-mips64-debug.luac").read_bytes()
    patched = (SAMPLES / "lnum32-strip.luac").read_bytes()
    prefix = b"\x1bLJ\xff\x00junk"
    blobs = list(scan(prefix + lj + patched + lj))
    assert [e.offset for e in blobs] == [
        len(prefix),
        len(prefix) + len(lj),
        len(prefix) + len(lj) + len(patched),
    ]
    assert [e.version for e in blobs] == ["LuaJIT 2.1", "5.1", "LuaJIT 2.1"]
    with pytest.raises(ChunkError, match="override"):
        load(lj, version="5.1")
    with pytest.raises(LuaError, match="opcode tables"):
        decompile(blobs[0].chunk, table=OpcodeTable.standard("5.1"))


def test_luajit_safety_limits() -> None:
    data = (SAMPLES / "jit-armv7-debug.luac").read_bytes()
    for limits in (Limits(items=1), Limits(strings=1), Limits(prototypes=1), Limits(depth=0)):
        with pytest.raises(ChunkError):
            load(data, limits=limits)
    for invalid in (
        b"\x1bLJ\x03",
        b"\x1bLJ\x02\xff\xff\xff\xff\xff",
        b"\x1bLJ\x02\x02\x00",
        data[:4] + b"\x40" + data[5:],
    ):
        with pytest.raises(ChunkError):
            load(invalid)
        assert list(scan(invalid)) == []


def test_unknown_luajit_opcode_and_malformed_reference() -> None:
    data = (SAMPLES / "luajit-v2.1-debug.luac").read_bytes()
    c = load(data)
    assert isinstance(c.main, JitPrototype)
    c.main.code[0] = 255
    assert listing(c)["functions"][0]["instructions"][0]["name"] == "UNKNOWN_255"
    with pytest.raises(LuaError, match="unsupported instruction"):
        decompile(c)
    index = NAMES[c.version].index("KSTR")
    c.main.code[0] = (65535 << 16) | index
    assert "invalid str constant" in disassemble(c)
    with pytest.raises(ChunkError):
        decompile(c)


def test_lnum_type_is_not_accepted_in_a_stock_51_chunk() -> None:
    data = bytearray((SAMPLES / "lnum32-strip.luac").read_bytes())
    data[11] = 0
    with pytest.raises(ChunkError, match="unknown constant tag"):
        load(data)


@pytest.mark.parametrize("variant", ["lnum32", "lnum64"])
def test_lnum_decimal_literals_remain_floats(variant: str) -> None:
    from luavibes.literals import literal

    assert literal(2.0, "5.1", variant) == "2.0"
    assert literal(2, "5.1", variant) == "2"
    assert literal(9007199254740992.0, "5.1", variant) == "9007199254740992.0"


def test_classic_global_identifiers() -> None:
    from luavibes.literals import global_identifier, identifier

    assert global_identifier(b"goto", "standard") == "goto"
    assert identifier(b"goto") is None
    assert global_identifier("método".encode(), "normalized") == "método"
    for value in (b"bad-name", b"end", b"x\ny", b"bad\xff", b"2abc"):
        assert global_identifier(value, "normalized") is None
