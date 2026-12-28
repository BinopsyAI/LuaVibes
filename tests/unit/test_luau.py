"""Static Luau dumps from ten compiler builds. No test loads them in a VM."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from luavibes import (
    ChunkError,
    Limits,
    LuaError,
    decompile,
    disassemble,
    listing,
    load,
    load_luau,
    reconstruct,
    scan,
    verify,
)
from luavibes.luau import LuauChunk
from luavibes.luau.opcodes import Op, name_of

ROOT = Path(__file__).resolve().parents[1] / "fixtures/luau"
SAMPLES = json.loads((ROOT / "manifest.json").read_bytes())


@pytest.mark.parametrize("name", SAMPLES)
def test_native_dump(name: str) -> None:
    expected = SAMPLES[name]
    data = (ROOT / name).read_bytes()
    assert data[0] == expected["revision"]
    assert hashlib.sha256(data).hexdigest() == expected["sha256"]
    with pytest.raises(ChunkError):
        load(data)
    c = load_luau(b"prior" + data + b"suffix", 5)
    assert isinstance(c, LuauChunk) and c.is_luau
    assert c.inspection_only == (c.revision == 100)
    assert c.sha256 == expected["sha256"] and c.length == len(data)
    assert len(list(c.main.walk())) == len(c.prototypes)
    assert not list(scan(data))
    assert c.version in disassemble(c)
    doc = json.loads(disassemble(c, as_json=True))
    assert doc["entry"] == doc["functions"][0]["id"]
    rows = [i for f in doc["functions"] for i in f["instructions"]]
    assert len(rows) == expected["words"]
    assert sum(r["name"] not in ("PREPVARARGS", "AUX") for r in rows) == expected["instructions"]
    assert all("UNKNOWN_" not in r["name"] for r in rows)
    for f in doc["functions"]:
        for r in f["instructions"]:
            pos = r["offset"] - 5
            assert int.from_bytes(data[pos : pos + 4], "little") == r["word"]
            if r["name"] == "AUX":
                assert r["pc"] > 1
                assert r["word"] == f["instructions"][r["pc"] - 2]["aux"]
            if r["target"] is not None:
                assert f["instructions"][r["target"] - 1]["name"] != "AUX"
            assert all(0 <= k < len(f["constants"]) for k in r["constants"])
    if c.revision == 100:
        with pytest.raises(LuaError, match="disasm"):
            decompile(c)
        assert verify(c, "", compiler="not-a-compiler").status == "incompatible"
    else:
        assert decompile(c)
        result = reconstruct(c, annotate=True)
        assert result.source_map
        annotated = [q for q in result.source_map["lines"] if q["kind"] == "annotation"]
        assert {q["offset"] for q in annotated} == {row["offset"] for row in rows}
        assert len(result.source_map["lines"]) == result.source.count("\n") + 1
    with pytest.raises(ChunkError):
        load_luau(data, limits=Limits(items=1))
    for cut in (0, 1, 3, len(data) // 2, len(data) - 1):
        with pytest.raises(ChunkError):
            load_luau(data[:cut])


def test_versions_and_jumps() -> None:
    assert name_of(60, 1) == "FORGLOOP_INEXT"
    assert name_of(60, 3) == "UNKNOWN_60"
    assert name_of(60, 6) == "FASTCALL3"
    assert name_of(71, 2) == "JUMPIFEQK"
    assert name_of(71, 5) == "SUBRK"
    assert name_of(90, 14) == "UNKNOWN_90"
    assert name_of(90, 100) == "NEWCLASS"
    assert Op(11, (65536 - 5) << 16, "JUMPBACK").target == 7
    assert Op(10, 5 << 24, "FASTCALL2").target == 17
    assert Op(8, 2 << 24, "LOADB").target == 11
    assert Op(12, (2**24 - 12) << 8, "JUMPX").target == 1
    with pytest.raises(ChunkError, match="error record"):
        load_luau(b"\0compile failed")
    with pytest.raises(ChunkError, match="unsupported Luau"):
        load_luau(bytes([15, 1]))
    with pytest.raises(ChunkError, match="type version"):
        load_luau(b"\x04\x00")


def test_typed_tables_debug_positions_and_captures() -> None:
    c = load_luau(ROOT / "v07-table.luac")
    fields = listing(c)["functions"][0]["constants"][8]
    assert fields == {
        "type": "table",
        "initialized": True,
        "value": [[0, 1], [2, 3], [4, 5], [6, 7]],
    }
    assert load_luau(ROOT / "v13-lines.luac").main.lines[-1] == 312
    d = listing(load_luau(ROOT / "v03-capture.luac"))
    assert d["functions"][1]["debug_name"] == "f"
    assert d["functions"][1]["upvalues"][0]["name"] == "x"
    assert d["functions"][0]["locals"][0]["register"] == 0
    assert any("reference" in i["comment"] for i in d["functions"][0]["instructions"])
    exp = listing(load_luau(ROOT / "v100-class.luac"))
    assert any(x["name"] == "NEWCLASS" for x in exp["functions"][0]["instructions"])
    assert any(x["type"] == "class-shape" for x in exp["functions"][0]["constants"])
