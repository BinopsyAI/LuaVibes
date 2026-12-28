"""Reference examples for the pre-register releases."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from luavibes import (
    ChunkError,
    Limits,
    LuaError,
    apply_symbols,
    decompile,
    disassemble,
    listing,
    load,
    reconstruct,
    scan,
    verify,
)
from luavibes.analysis import dump_ssa
from luavibes.stack import opcodes
from luavibes.stack.model import StackPrototype

ROOT = Path(__file__).resolve().parents[1] / "fixtures/legacy"
SAMPLES = json.loads((ROOT / "manifest.json").read_bytes())


@pytest.mark.parametrize("filename", [k for k, v in SAMPLES.items() if v["version"] < "5.0"])
def test_stack_listing_and_extraction(filename: str) -> None:
    data = (ROOT / filename).read_bytes()
    item = SAMPLES[filename]
    assert hashlib.sha256(data).hexdigest() == item["sha256"]
    c = load(data)
    assert c.version == item["version"]
    assert c.is_stack and not c.inspection_only
    assert c.stripped == (item["mode"] in ("plain", "strip"))
    assert c.length == len(data)
    d = json.loads(disassemble(c, as_json=True))
    assert len(d["functions"]) == len(list(c.main.walk()))
    assert sum(len(f["instructions"]) for f in d["functions"]) == item["instructions"]
    for f in d["functions"]:
        for i, row in enumerate(f["instructions"], 1):
            assert i == row["pc"]
            assert data[row["offset"] : row["offset"] + row["size"]].hex() == row["raw"]
            if row["target"] is not None:
                assert 1 <= row["target"] <= len(f["instructions"])
    embedded = list(scan(b"abc" + data + b"other" + data + b"x"))
    assert [(e.offset, e.length) for e in embedded] == [(3, len(data)), (8 + len(data), len(data))]
    assert (
        listing(embedded[0].chunk)["functions"][0]["instructions"][0]["offset"]
        == c.main.code_offset + 3
    )
    assert "main" in disassemble(c)
    assert "print" in decompile(c)
    assert "Normalized stack slots" in dump_ssa(c)
    result = reconstruct(embedded[0].chunk, annotate=True)
    assert result.source_map
    rows = result.source_map["lines"]
    assert len(rows) == result.source.count("\n") + 1
    assert sum(row["kind"] == "annotation" for row in rows) == item["instructions"]
    tree = dict(embedded[0].chunk.main.walk())
    for slot in rows:
        if slot["pc"] is not None:
            proto = tree[slot["function"]]
            assert isinstance(proto, StackPrototype)
            assert slot["offset"] == proto.rows[slot["pc"] - 1].offset
    with pytest.raises(LuaError, match="symbol"):
        apply_symbols(c, c)
    assert verify(c, result, compiler="not-used").status == "unavailable"
    with pytest.raises(ChunkError):
        load(data, limits=Limits(items=1))
    for cut in (0, 4, c.header.length - 1, c.main.code_offset, len(data) - 1):
        with pytest.raises(ChunkError):
            load(data[:cut])


def test_early_relocation_chains() -> None:
    c = load(ROOT / "x86-2.4-debug.luac")
    p = c.main
    assert isinstance(p, StackPrototype)
    assert [p.constants[row.constants[0]] for row in p.rows if row.name == "PUSHGLOBAL"] == [
        b"a",
        b"a",
        b"print",
        b"a",
        b"b",
    ]
    assert all(
        p.rows[row.target].offset == p.code_offset + 36 for row in p.rows if row.target is not None
    )
    record = load(ROOT / "armv7-2.5-plain.luac")
    assert record.version == "2.5-3.0"
    assert "STORERECORD" in disassemble(record)
    global_use = next(row for row in p.rows if row.name == "PUSHGLOBAL")
    raw = bytearray((ROOT / "x86-2.4-debug.luac").read_bytes())
    pos = global_use.offset + 1
    raw[pos : pos + 2] = (pos - p.code_offset).to_bytes(2, "little")
    with pytest.raises(ChunkError, match="relocation"):
        load(raw)


def test_stack_number_and_line_formats() -> None:
    for stem in ["x86-3.1-debug", "mips64-3.2.2-native"]:
        c = load(ROOT / f"{stem}.luac")
        assert 5.25 in c.main.children[0].constants
        assert any(row["child"] == 0 for row in listing(c)["functions"][0]["instructions"])
    assert 1.25 in load(ROOT / "aarch64-3.1-plain.luac").main.constants
    assert load(ROOT / "ppc64-4.0.1-debug.luac").main.lines[:3] == [3, 4, 6]
    assert load(ROOT / "x86-4.0-strip.luac").main.lines == []
    assert load(ROOT / "riscv64-3.2.1-debug.luac").main.children[0].flags == 1
    assert [len(table) for table in (opcodes.EARLY, opcodes.V31, opcodes.V32, opcodes.V40)] == [
        69,
        128,
        64,
        49,
    ]


@pytest.mark.parametrize("filename", [k for k, v in SAMPLES.items() if v["version"] < "5.0"])
def test_each_stack_edge(filename: str) -> None:
    c = load(ROOT / filename)
    for f in listing(c)["functions"]:
        assert f["stack_analysis_error"] is None
        rows = f["instructions"]
        assert rows[0]["stack_before"] == dict(top=f["params"] + int(bool(f["flags"])), open=False)
        for i, r in enumerate(rows):
            if r["stack_before"] is None:
                continue
            assert r["stack_before"]["top"] >= 0
            if r["stack_after"] is not None:
                assert rows[i + 1]["stack_before"] == r["stack_after"]
            if r["target"] is not None:
                assert rows[r["target"] - 1]["stack_before"] == r["stack_taken"]
