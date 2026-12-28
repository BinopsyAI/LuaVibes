from __future__ import annotations

import json
from pathlib import Path

import pytest

from luavibes import load, reconstruct
from luavibes.cli import main
from luavibes.decompiler import _declare
from luavibes.decompiler.ast import Expr, Statement


def test_name_sort_does_not_reorder_hoisted_locals() -> None:
    names = {"zebra": "r0", "apple": "r1"}
    statements = [Statement("return", 0, rhs=(Expr("reg", "apple"), Expr("reg", "zebra")))]
    assert _declare(statements, set(names), set(), True, names) == ["zebra", "apple"]


def test_cli_suggestions_and_source_map(fixtures: Path, tmp_path: Path, capsys) -> None:
    path = fixtures / "chunks/x86_64-5.1-strip.luac"
    dest = tmp_path / "listed.lua"
    assert main(["--infer-names", str(path), "-o", str(dest), "--source-map"]) == 0
    assert "inferred" in capsys.readouterr().err
    doc = json.loads(Path(str(dest) + ".map.json").read_bytes())
    assert {item["name"] for item in doc["inferred_names"]} == {"length"}
    before = load(path)
    result = reconstruct(before, infer_names=True)
    assert before.stripped and not before.main.locals and not before.symbols
    assert result.source == dest.read_text().rstrip("\n")
    with pytest.raises(SystemExit):
        main(["--infer-names", "--functions", str(path)])
