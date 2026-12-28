from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

from luavibes.cli import main


@pytest.mark.parametrize(
    ("arg", "field"),
    [
        (["--functions"], "instructions"),
        (["--cfg"], "blocks"),
        (["--xrefs"], "references"),
        (["--xref", "R0"], "references"),
        (["--constants"], "entries"),
        (["--strings"], "entries"),
        (["--find-hex", "00 ff"], "entries"),
        (["--find", "print"], "entries"),
        (["--calls"], "sites"),
        (["--callgraph"], "sites"),
        (["--locals"], "locals"),
        (["--ssa-dump"], "blocks"),
    ],
)
def test_json_modes(arg: list[str], field: str, fixtures: Path, capsys) -> None:
    p = fixtures / "chunks/armv7-5.4-debug.luac"
    assert main([*arg, "--no-children", "--json", str(p)]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["chunk_sha256"]
    assert len(doc["functions"]) == 1
    assert field in doc["functions"][0]
    assert main([*arg, str(p)]) == 0
    assert capsys.readouterr().out


def test_pipes_and_comparison(
    fixtures: Path, monkeypatch: pytest.MonkeyPatch, capsys, tmp_path: Path
) -> None:
    blob = (fixtures / "chunks/armv7-5.4-debug.luac").read_bytes()
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(blob)))
    donor = tmp_path / "stripped.luac"
    donor.write_bytes((fixtures / "chunks/ppc64-5.4-strip.luac").read_bytes())
    assert main(["--compare", str(donor), "-", "--json", "-o", "-"]) == 0
    assert json.loads(capsys.readouterr().out)["decoded_equal"]
    path = tmp_path / "debug.luac"
    path.write_bytes(blob)
    original = donor.read_bytes()
    assert main(["--compare", str(donor), str(path), "-o", str(donor)]) == 1
    assert donor.read_bytes() == original
    with pytest.raises(SystemExit):
        main(["--find-hex", "q", str(path)])
    assert main(["--xref", "xyz", str(path)]) == 1
    assert main(["--cfg", str(path)]) == 0
    assert "digraph LuaVibes" in capsys.readouterr().out
