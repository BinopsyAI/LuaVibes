from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from luavibes import OpcodeTable, ReconstructionError, decompile, disassemble, listing, load
from luavibes.disassembler.operands import operands
from luavibes.opcodes import TABLES, decode, instructions

CORPUS = Path(__file__).resolve().parents[1] / "fixtures/chunks"
RECORDS = json.loads((CORPUS / "manifest.json").read_text())


def signature(data: bytes) -> str:
    chunk = load(data)
    return "\n".join(
        f"{i.pc + 1} {p.lines[i.pc] if p.lines else 0} {i.name} {operands(i)}".rstrip()
        for _, p in chunk.main.walk()
        for i in instructions(p, chunk.version)
    )


@pytest.mark.parametrize("filename", sorted(RECORDS))
def test_abi_corpus(filename: str) -> None:
    expected = RECORDS[filename]
    data = (CORPUS / filename).read_bytes()
    chunk = load(data)
    assert hashlib.sha256(data).hexdigest() == expected["sha256"]
    assert hashlib.sha256(signature(data).encode()).hexdigest() == expected["signature"]
    assert chunk.header.endian == expected["endian"]
    assert chunk.version == expected["version"]
    assert chunk.stripped == expected["strip"]
    if chunk.header.size_t:
        assert chunk.header.size_t * 8 == expected["bits"]
    assert b"abc\0z\xff\x01\x80" in chunk.main.constants
    assert -12.5 in chunk.main.constants
    assert "invalid:" not in disassemble(chunk)
    assert "print" in decompile(chunk)


def test_all_table_ordinals() -> None:
    assert [len(t.entries) for t in TABLES.values()] == [35, 38, 40, 47, 83, 85]
    for table in TABLES.values():
        for opcode, (name, mode) in table.entries.items():
            i = decode(opcode, 0, table)
            assert i.known and (i.name, i.mode) == (name, mode)
            assert operands(i) or name == "RETURN0"


def test_instruction_formats() -> None:
    old = TABLES["5.1"]
    i = decode(12 | (7 << 6) | (259 << 14) | (9 << 23), 0, old)
    assert (i.name, i.a, i.b, i.c, operands(i)) == ("ADD", 7, 9, 259, "7 9 -4")
    t = TABLES["5.5"]
    i = decode(19 | (33 << 7) | (1 << 15) | (52 << 16) | (1001 << 22), 0, t)
    assert (i.name, i.mode, i.a, i.b, i.c, i.k) == ("NEWTABLE", "vABC", 33, 52, 1001, 1)
    j = decode(56 | ((2**24 - 1 - 3) << 7), 10, t)
    assert j.name == "JMP" and j.sj == -3 and j.target == 8
    assert decode(32, 0, t).name == "SHLI"
    assert decode(32, 0, TABLES["5.4"]).name == "SHRI"


def test_custom_table(fixtures: Path, tmp_path: Path) -> None:
    mapping = OpcodeTable.read(fixtures / "idle_heroes.txt")
    assert decode(1, 0, mapping).name == decode(4, 0, mapping).name == "LOADK"
    assert decode(63, 0, mapping).name == "GETGLOBAL"
    assert decode(62, 0, mapping).name == "UNKNOWN_62"
    invalid = tmp_path / "invalid.txt"
    invalid.write_text("VERSION 51\n0 MOVE ABC\n0 RETURN ABC\n")
    with pytest.raises(ValueError, match="duplicate"):
        OpcodeTable.read(invalid)


def test_diagnostic_output(binary: bytes) -> None:
    chunk = load(binary)
    chunk.main.code[0] = 127
    assert "UNKNOWN_127" in disassemble(chunk)
    row = json.loads(disassemble(chunk, as_json=True))["functions"][0]["instructions"][0]
    assert row["word"] == 127 and row["offset"] == chunk.main.code_offset
    with pytest.raises(ReconstructionError, match="UNKNOWN"):
        decompile(chunk)
    chunk.main.code[0] = 3 | (900 << 15)
    assert "invalid constant reference" in disassemble(chunk)


def test_lua51_extra_word_and_json(fixtures: Path) -> None:
    chunk = load(fixtures / "chunks/x86-5.1-strip.luac")
    chunk.main.code = [34, 512, 30 | (1 << 23)]
    code = list(instructions(chunk.main, chunk.version))
    assert code[1].name == "DATA" and code[1].word == 512
    assert listing(chunk)["functions"][0]["constants"]


def test_source_less_reference(fixtures: Path) -> None:
    source = fixtures / "bytecode/shopcommon.luac"
    data = source.read_bytes()
    assert (
        hashlib.sha256(data).hexdigest()
        == "851e8f980d6e6229c6333aacbf1c201435e010f5fb5aeea75df147e1d623d1ae"
    )
    rows = signature(data)
    assert len(rows.splitlines()) == 818
    assert rows == source.with_suffix(".list").read_text().rstrip()
    assert "RequireScript" in disassemble(load(data))
