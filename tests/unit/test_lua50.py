"""All examples in this module came from a matching historical compiler."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from luavibes import (
    ChunkError,
    LuaError,
    apply_symbols,
    disassemble,
    listing,
    load,
    reconstruct,
    symbol_map,
)
from luavibes.analysis import dump_ssa
from luavibes.opcodes import TABLES, decode

ROOT = Path(__file__).resolve().parents[1] / "fixtures/legacy"
INDEX = json.loads((ROOT / "manifest.json").read_bytes())


@pytest.mark.parametrize("filename", [k for k, v in INDEX.items() if v["version"] == "5.0"])
def test_lua50_native_listing_and_maps(filename: str) -> None:
    raw = (ROOT / filename).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == INDEX[filename]["sha256"]
    chunk = load(b"prefix" + raw, offset=6)
    assert chunk.length == len(raw) and chunk.version == "5.0"
    assert not chunk.is_stack and not chunk.is_jit
    assert chunk.stripped == ("strip" in filename)
    listing_data = listing(chunk)
    count = 0
    width = chunk.header.instruction_size
    for f in listing_data["functions"]:
        for row in f["instructions"]:
            count += 1
            pos = row["offset"] - 6
            assert int.from_bytes(raw[pos : pos + width], chunk.header.endian) == row["word"]
    assert count == INDEX[filename]["instructions"]
    assert "invalid:" not in disassemble(chunk)
    assert "lifetimes" in dump_ssa(chunk)
    recovered = reconstruct(chunk, annotate=True)
    assert recovered.source_map is not None
    assert len(recovered.source_map["lines"]) == recovered.source.count("\n") + 1
    assert sum(row["kind"] == "annotation" for row in recovered.source_map["lines"]) == count
    functions = dict(chunk.main.walk())
    for row in recovered.source_map["lines"]:
        if row["pc"]:
            p = functions[row["function"]]
            assert row["offset"] == p.code_offset + (row["pc"] - 1) * width
    for end in (4, 7, chunk.header.length - 1, chunk.main.code_offset - 6, len(raw) - 1):
        with pytest.raises(ChunkError):
            load(raw[:end])


def test_lua50_legacy_fields() -> None:
    i = decode((5 << 24) | (250 << 15) | (251 << 6) | 12, 0, TABLES["5.0"])
    assert (i.name, i.a, i.b, i.c, i.rk_base) == ("ADD", 5, 250, 251, 250)
    r = reconstruct(load(ROOT / "armv7-5.0-strip.luac"))
    assert "while " in r.source and "goto" not in r.source
    r = reconstruct(load(ROOT / "x86_64-5.0.3-strip.luac"))
    assert "for " in r.source and "_cell" not in r.source


@pytest.mark.parametrize(
    ("target", "source"),
    [
        ("x86-5.0.2-strip", "aarch64-5.0.2-debug"),
        ("x86_64-5.0.3-strip", "ppc64-5.0.3-debug"),
    ],
)
def test_lua50_symbol_ranges(target: str, source: str) -> None:
    c = load(ROOT / (target + ".luac"))
    d = load(ROOT / (source + ".luac"))
    ref = symbol_map(c, d)
    assert reconstruct(apply_symbols(c, ref)).source == reconstruct(d).source
    ref["functions"][1]["target_definition_range"][1] = 123
    with pytest.raises(LuaError, match=r"symbol integer|range"):
        apply_symbols(c, ref)
