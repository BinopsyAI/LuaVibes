"""The compiler catalogue is packaged, offline and available through batch inspection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from luavibes import explorer, load
from luavibes.cli import main


def test_modes(tmp_path: Path, pattern_bytes: dict[str, bytes], capsys) -> None:
    path = tmp_path / "case.luac"
    path.write_bytes(pattern_bytes["comparison"])
    assert main(["--patterns", str(path)]) == 0
    assert "reconstruction" in capsys.readouterr().out
    assert main(["--patterns", "--json", str(path)]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["schema"] == "luavibes.patterns.v1" and doc["chunk_sha256"]
    decision = doc["functions"][0]["decisions"][0]
    assert decision["probe"] in doc["probes"] and decision["contrast"] in doc["probes"]
    out = tmp_path / "result.lua"
    assert main([str(path), "-o", str(out), "--source-map"]) == 0
    mapping = json.loads(Path(str(out) + ".map.json").read_bytes())
    assert mapping["pattern_evidence"][0]["signature"] == decision["signature"]
    assert main(["--no-patterns", str(path)]) == 0
    assert "local r0" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["--patterns", "--no-patterns", str(path)])


def test_catalog(capsys, tmp_path: Path) -> None:
    assert main(["--pattern-catalog", "--pattern-profile", "Lua 4.0"]) == 0
    assert "Lua 4.0" in capsys.readouterr().out
    out = tmp_path / "report.json"
    assert main(["--pattern-catalog", "--json", "-o", str(out)]) == 0
    assert "LuaJIT 2.1 FR1" in json.loads(out.read_bytes())["profiles"]
    with pytest.raises(SystemExit):
        main(["--pattern-profile", "Lua 5.1"])
    with pytest.raises(SystemExit):
        main(["--pattern-catalog", "--recursive"])


def test_batch(pattern_bytes: dict[str, bytes], tmp_path: Path) -> None:
    src = tmp_path / "input"
    dst = tmp_path / "output"
    src.mkdir()
    (src / "cost.luac").write_bytes(pattern_bytes["keep"])
    assert main(["--recursive", "--patterns", str(src), "-o", str(dst)]) == 0
    assert "binding" in next(dst.glob("*.patterns.txt")).read_text()
    assert main(["--patterns", str(src / "cost.luac"), "-o", str(src / "cost.luac")]) == 1
    assert (src / "cost.luac").read_bytes() == pattern_bytes["keep"]


def test_explorer_has_examples(pattern_bytes: dict[str, bytes]) -> None:
    for name in ("folded", "effect"):
        html = explorer(load(pattern_bytes[name]))
        doc = json.loads(html.split('id="data" type="application/json">')[1].split("</script>")[0])
        assert "Patterns" in html and doc["frames"][0]["patterns"]
        assert all(
            row["probe"] in doc["patterns"]["probes"] for row in doc["frames"][0]["patterns"]
        )
        assert "connect-src 'none'" in html


def test_filtered_catalog_does_not_report_global_counts(capsys) -> None:
    assert main(["--pattern-catalog", "--pattern-profile", "Lua 5.4"]) == 0
    text = capsys.readouterr().out
    assert "across 1 profile\n" in text
    assert main(["--pattern-catalog", "--pattern-profile", "Lua 5.4", "--json"]) == 0
    counts = json.loads(capsys.readouterr().out)["profiles"]["Lua 5.4"]
    assert f"{counts['compilations']:,} reference compilations" in text
    with pytest.raises(SystemExit):
        main(["--pattern-catalog", "--verify-timeout", "10"])
