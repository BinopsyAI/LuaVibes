"""Original paths and wire bytes survive selection and symbol interchange."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from luavibes import (
    LuaError,
    apply_symbols,
    disassemble,
    functions,
    listing,
    load,
    load_luau,
    reconstruct,
)
from luavibes.analysis import dump_ssa
from luavibes.cli import main


@pytest.mark.parametrize(
    "file",
    [
        "chunks/ppc64-5.5-debug.luac",
        "chunks/x86_64-5.1-strip.luac",
        "dialects/luajit-v2.0-debug.luac",
        "dialects/jit-mips64-debug.luac",
        "legacy/ppc64-5.0.3-debug.luac",
        "legacy/x86-3.1-debug.luac",
        "legacy/x86_64-4.0.1-debug.luac",
        "luau/v14-shared.luac",
    ],
)
def test_subtree_offsets(fixtures: Path, file: str) -> None:
    blob = (fixtures / file).read_bytes()
    raw = b"extra" + blob
    c = (load_luau if file.startswith("luau") else load)(raw, offset=5)
    tree = functions(c)["functions"]
    assert tree[0]["path"] == "main" and tree[1]["path"] == "main.0"
    assert tree[1]["number"] == "0_0"
    full = listing(c)["functions"]
    assert listing(c, function="0_0", children=False)["functions"] == [full[1]]
    restricted = listing(c, function="main.0", children=False, raw=True)["functions"]
    assert len(restricted) == 1
    text = disassemble(c, raw=True, function="0_0", children=False)
    assert "main.0 <" in text and "main <" not in text and "main.0.0 <" not in text
    for row in restricted[0]["instructions"]:
        pos = row["offset"]
        assert row["raw"] == raw[pos : pos + row["size"]].hex()
        assert f"{pos:#010x}  {row['raw']}" in text
    if c.is_luau:
        assert functions(c, function="#0")["functions"][0]["path"] == "main.0.0"
    if not c.inspection_only:
        ssa = dump_ssa(c, function="main.0", children=False)
        assert "function main.0 (" in ssa and "function main (" not in ssa
        for annotated in (False, True):
            result = reconstruct(c, function="0_0", annotate=annotated)
            assert result.function == "main.0"
            assert len(result.captures) == len(c.main.children[0].upvalues)
            assert "return function(" in result.source
            assert result.source_map
            doc = result.source_map
            assert (
                doc["source_sha256"] == hashlib.sha256((result.source + "\n").encode()).hexdigest()
            )
            assert doc["chunk_sha256"] == c.sha256
            assert doc["selected_function"] == "main.0"
            assert all(x["function"].startswith("main.0") for x in doc["lines"])
            assert len(doc["lines"]) == result.source.count("\n") + 1
    with pytest.raises(LuaError, match="not found"):
        functions(c, function="0_2999")
    with pytest.raises(LuaError, match="invalid function"):
        listing(c, function="../main")


def test_numbered_cli(fixtures: Path, tmp_path: Path, capsys) -> None:
    source = fixtures / "chunks/x86_64-5.3-debug.luac"
    assert main(["-pn", "-ns", "--json", str(source)]) == 0
    assert len(json.loads(capsys.readouterr().out)["functions"]) == 1
    assert main(["-f", "0_0", "--raw", str(source)]) == 0
    assert "main.0 <" in capsys.readouterr().out
    target = tmp_path / "func.lua"
    target.write_text("keep")
    assert main(["-f", "main.42", str(source), "-o", str(target)]) == 1
    assert "not found" in capsys.readouterr().err and target.read_text() == "keep"
    assert main(["--function", "main.0", str(source), "-o", str(target), "--source-map"]) == 0
    assert "return function(" in target.read_text()
    assert json.loads(Path(str(target) + ".map.json").read_text())["selected_function"] == "main.0"
    with pytest.raises(SystemExit):
        main(["--function", "main", "--no-children", str(source)])


def test_export_map(fixtures: Path, tmp_path: Path, capsys) -> None:
    target = fixtures / "chunks/armv7-5.4-strip.luac"
    debug = tmp_path / "donor.luac"
    b = (fixtures / "chunks/ppc64-5.4-debug.luac").read_bytes()
    debug.write_bytes(b)
    args = ["--export-symbols", str(debug), str(target)]
    assert main(args) == 0
    doc = json.loads(capsys.readouterr().out)
    assert apply_symbols(load(target), doc).symbols
    assert main([*args, "-o", str(tmp_path)]) == 0
    assert json.loads((tmp_path / f"{doc['stripped_sha256']}.json").read_bytes()) == doc
    assert main([*args, "-o", str(debug)]) == 1 and debug.read_bytes() == b


def test_luau_ssa_cli_by_id(fixtures: Path, capsys) -> None:
    args = ["--luau", "--ssa-dump", "-f", "#0", str(fixtures / "luau/v14-shared.luac")]
    assert main(args) == 0
    text = capsys.readouterr().out
    assert "function main.0.0 (" in text and "function main (" not in text
    assert main([*args, "--json"]) == 0
    (f,) = json.loads(capsys.readouterr().out)["functions"]
    assert f["path"] == "main.0.0" and f["blocks"]


def test_export_one_donor(fixtures: Path, tmp_path: Path, capsys) -> None:
    stripped = fixtures / "chunks/armv7-5.4-strip.luac"
    data = (fixtures / "chunks/ppc64-5.4-debug.luac").read_bytes()
    donor = tmp_path / "donor"
    donor.write_bytes(data * 2)
    args = ["--export-symbols", str(donor), str(stripped)]
    assert main(args) == 1
    assert "one complete donor" in capsys.readouterr().err
    donor.write_bytes(b"#!/usr/bin/lua\n" + data)
    assert main(args) == 0
    assert apply_symbols(load(stripped), json.loads(capsys.readouterr().out)).symbols
