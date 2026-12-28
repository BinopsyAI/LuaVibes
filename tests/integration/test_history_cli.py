from __future__ import annotations

import json
from pathlib import Path

import pytest

from luavibes.cli import main


def test_explicit_luau_cli(fixtures: Path, tmp_path: Path, capsys) -> None:
    f = fixtures / "luau/v14-shared.luac"
    assert main(["--luau", "--json", str(f)]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["version"] == "Luau 14"
    assert main(["--luau", "-d", str(f)]) == 0
    assert "main.0.1" in capsys.readouterr().out
    assert main(["--luau", "--info", str(f)]) == 0
    assert "Luau 14" in capsys.readouterr().out
    raw = tmp_path / "binary"
    raw.write_bytes(b"padding" + f.read_bytes() + b"end")
    assert main(["--luau", "--offset", "7", str(raw), "--json"]) == 0
    derived = json.loads(capsys.readouterr().out)
    assert derived["offset"] == 7 and derived["length"] == len(f.read_bytes())
    assert main(["--luau", "--dec", str(f)]) == 0
    assert "return make" in capsys.readouterr().out
    assert main(["--luau", "--dec", str(fixtures / "luau/v100-class.luac")]) == 1
    assert "source recovery unavailable" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["--luau", "--scan", str(f)])


def test_historical_cli(fixtures: Path, tmp_path: Path, capsys) -> None:
    early = fixtures / "legacy/x86-2.4-debug.luac"
    assert main(["-d", str(early)]) == 0
    assert "STOREGLOBAL" in capsys.readouterr().out
    assert main([str(early)]) == 0
    assert "print" in capsys.readouterr().out
    assert main(["--ssa-dump", "--json", str(early)]) == 0
    assert json.loads(capsys.readouterr().out)["block_positions"] == "normalized"
    output = tmp_path / "code.lua"
    stripped = fixtures / "legacy/x86_64-5.0.3-strip.luac"
    donor = fixtures / "legacy/ppc64-5.0.3-debug.luac"
    assert main([str(stripped), "--symbols", str(donor), "--source-map", "-o", str(output)]) == 0
    assert "for i =" in output.read_text()
    doc = json.loads((tmp_path / "code.lua.map.json").read_text())
    assert any(r["line_origin"] == "symbols" for r in doc["lines"])


@pytest.mark.parametrize(
    "version,filename", [("2.5", "armv7-2.5-plain"), ("3.0", "ppc64-3.0-debug")]
)
def test_compare_shared_25_override(version: str, filename: str, fixtures: Path, capsys) -> None:
    path = str(fixtures / "legacy" / (filename + ".luac"))
    assert main(["--lua-version", version, "--compare", path, path, "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["same_input_bytes"] and result["compatible"] and result["decoded_equal"]


def test_luau_recursive_mixed_text(fixtures: Path, tmp_path: Path, capsys) -> None:
    src = tmp_path / "mixed"
    out = tmp_path / "out"
    src.mkdir()
    (src / "program").write_bytes((fixtures / "luau/v14-shared.luac").read_bytes())
    for n, text in enumerate(
        ["\nlocal x=1", "do local a=2 end", "\r\nreturn nil", "\treturn true"]
    ):
        (src / f"example{n}.luau").write_text(text)
    args = ["--luau", "--recursive", "-d", str(src), "-o", str(out)]
    assert main(args) == 0
    assert len(list(out.glob("*.txt"))) == 1
    capsys.readouterr()
    (src / "declared.luac").write_bytes(b"\ntext")
    assert main(args) == 1
    assert "declared.luac" in capsys.readouterr().err
