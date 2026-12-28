"""Round-trip the fixed corpora without a VM or a shell assembler."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import pytest

from luavibes import Limits, LuaError, assemble, assembly, load, scan
from luavibes.assembly.wire import variable
from luavibes.binary.reader import Reader
from luavibes.opcodes import TABLES, instructions

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
SAMPLES = sorted(
    str(f.relative_to(FIXTURES))
    for k in ("chunks", "legacy", "dialects", "luau", "bytecode")
    for f in (FIXTURES / k).glob("*.luac")
)


@pytest.mark.parametrize("name", SAMPLES)
def test_every_reference_word(name: str) -> None:
    raw = (FIXTURES / name).read_bytes()
    version = "luau" if name.startswith("luau/") else None
    text = assembly(raw, version=version)
    assert text.startswith(".luavibes 1 ")
    assert ".code main " in text
    assert assemble(text) == raw
    assert assemble(text.replace("\n", "\r\n").encode()) == raw
    assert assembly(b"offset" + raw + b"padding", 6, version=version).count(".code ") == text.count(
        ".code "
    )
    # Comments, including offsets and human-readable literals, are unnecessary.
    plain = "\n".join(line.partition(";")[0].strip() for line in text.splitlines())
    assert assemble(plain) == raw


@pytest.mark.parametrize("kind", ("uleb", "v54", "v55"))
def test_integer_encodings(kind: str) -> None:
    for v in (0, 1, 127, 128, 129, 16383, 16384, 2**32, 2**63 + 123, 2**64 - 1):
        buf = variable(kind, v)
        r = Reader(buf)
        assert (r.uleb(64) if kind == "uleb" else r.varint(stop_bit=kind == "v54", bits=64)) == v
        assert r.pos == len(buf)


def test_replacing_immediate_is_not_a_raw_replay() -> None:
    raw = (FIXTURES / "chunks/ppc64-5.5-debug.luac").read_bytes()
    before = load(raw)
    text = assembly(raw)
    assert "4: LOADI 1 0" in text
    out = assemble(text.replace("4: LOADI 1 0", "4: LOADI 1 -123"))
    decoded = load(out)
    ops = list(instructions(decoded.main, decoded.version))
    assert ops[3].sbx == -123
    start = before.main.code_offset + 12
    assert raw[:start] == out[:start] and raw[start + 4 :] == out[start + 4 :]
    assert raw != out


def test_containers_shebang_and_custom_opcode_tables() -> None:
    data = (FIXTURES / "containers/sample.so").read_bytes()
    for site in scan(data):
        assert (
            assemble(assembly(data, site.offset)) == data[site.offset : site.offset + site.length]
        )
    raw = (FIXTURES / "chunks/x86-5.1-debug.luac").read_bytes()
    assert assemble(assembly(b"#!/usr/bin/lua\n" + raw)) == raw
    forced = raw[:4] + b"\x7f" + raw[5:]
    text = assembly(forced, version="51")
    assert ".override 0x7f" in text and assemble(text) == forced
    table = TABLES["5.1"]
    custom = replace(table, entries={**table.entries, 54: table.entries[1]})
    text = assembly(raw, table=custom)
    assert "LOADK@1 " in text and assemble(text) == raw
    changed = assemble(text.replace("LOADK@1 ", "LOADK@54 ", 1))
    assert changed != raw
    c = load(changed)
    assert any(i.opcode == 54 for i in instructions(c.main, c.version, custom))
    assert assemble(assembly(changed, table=custom)) == changed


@pytest.mark.parametrize(
    "bad",
    [
        "1: MADE_UP 0",
        "1: LOADK 500 0",
        "5: LOADK 1 0",
        "1: LOADI 1 -1000000",
        "1: LOADI 0 1 2",
        "1: JMP @0",
    ],
)
def test_bad_operands_are_located(bad: str) -> None:
    text = assembly(FIXTURES / "chunks/ppc64-5.5-debug.luac")
    with pytest.raises(LuaError, match="assembly line"):
        assemble(re.sub(r"(?m)^  1:.*", bad, text, count=1))


def test_bad_sections_and_limits() -> None:
    text = assembly(FIXTURES / "luau/v14-shared.luac", version="luau")
    with pytest.raises(LuaError, match="prototype limit"):
        assemble(text, limits=Limits(prototypes=1))
    for changed in (
        text.replace(".code main ", ".code other "),
        text + "\n.bytes 00",
        text.replace(".end", "", 1),
        text.replace(".header", ".op", 1),
        ".luavibes 1 5.3 little 4",
    ):
        with pytest.raises(LuaError):
            assemble(changed)
