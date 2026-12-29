from __future__ import annotations

import json
from pathlib import Path

import pytest

from luavibes import assemble, load, reconstruct
from luavibes.cli import main
from luavibes.decompiler import _declare
from luavibes.decompiler.ast import Expr, Statement


def test_name_sort_does_not_reorder_hoisted_locals() -> None:
    names = {"zebra": "r0", "apple": "r1"}
    statements = [Statement("return", 0, rhs=(Expr("reg", "apple"), Expr("reg", "zebra")))]
    assert _declare(statements, set(names), set(), True, names) == ["zebra", "apple"]


def test_inlined_loop_limit_has_no_phantom_name(fixtures: Path) -> None:
    before = load(fixtures / "chunks/x86_64-5.1-strip.luac")
    result = reconstruct(before, infer_names=True)
    assert "= 1, #r0 do" in result.source
    assert result.source == reconstruct(before).source
    assert not result.inferred_names
    assert result.source_map and not result.source_map.get("inferred_names")


def test_cli_suggestions_and_source_map(fixtures: Path, tmp_path: Path, capsys) -> None:
    path = tmp_path / "length.luac"
    path.write_bytes(assemble((fixtures / "bytecode/reused-length.lasm").read_text()))
    dest = tmp_path / "listed.lua"
    assert main(["--infer-names", str(path), "-o", str(dest), "--source-map"]) == 0
    assert "inferred" in capsys.readouterr().err
    doc = json.loads(Path(str(dest) + ".map.json").read_bytes())
    assert {item["name"] for item in doc["inferred_names"]} == {"length"}
    assert doc["inferred_names"][0]["reason"] == "reused length"
    before = load(path)
    result = reconstruct(before, infer_names=True)
    assert before.stripped and not before.main.locals and not before.symbols
    assert result.source == dest.read_text().rstrip("\n")
    with pytest.raises(SystemExit):
        main(["--infer-names", "--functions", str(path)])
