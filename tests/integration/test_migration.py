"""Exercise the public package name and the on-disk version-one formats."""

from __future__ import annotations

from pathlib import Path

import pytest

from luavibes import LuaError, __version__, apply_symbols, assemble, assembly, load, symbol_map
from luavibes.cli import main


def test_command_name(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as result:
        main(["--version"])
    assert result.value.code == 0
    assert capsys.readouterr().out.strip() == f"luavibes {__version__}"


def test_assembly_read_compatibility(tmp_path: Path, fixtures: Path) -> None:
    raw = (fixtures / "chunks/x86_64-5.1-strip.luac").read_bytes()
    text = assembly(raw)
    assert text.startswith(".luavibes 1 ")
    old = text.replace(".luavibes 1 ", ".luadec 1 ", 1)
    assert assemble(text) == assemble(old) == raw
    with pytest.raises(LuaError):
        assemble(text.replace(".luavibes 1 ", ".luavibes 2 ", 1))
    source, output = tmp_path / "src", tmp_path / "out"
    source.mkdir()
    (source / "current").write_text(text)
    (source / "prior").write_text(old)
    (source / "ignore.txt").write_text("ordinary text")
    assert main(["--recursive", "--assemble", str(source), "-o", str(output)]) == 0
    assert sorted(f.name for f in output.iterdir()) == ["current.luac", "prior.luac"]
    assert (output / "current.luac").read_bytes() == (output / "prior.luac").read_bytes() == raw


def test_symbol_map_read_compatibility(fixtures: Path) -> None:
    stripped = load(fixtures / "chunks/x86_64-5.1-strip.luac")
    debug = load(fixtures / "chunks/x86_64-5.1-debug.luac")
    current = symbol_map(stripped, debug)
    assert current["schema"] == "luavibes.symbols.v1"
    legacy = dict(current, schema="luadec.symbols.v1")
    assert apply_symbols(stripped, legacy).main == apply_symbols(stripped, current).main
    with pytest.raises(LuaError, match="schema"):
        apply_symbols(stripped, dict(current, schema="other.symbols.v1"))
    with pytest.raises(LuaError, match="SHA-256"):
        apply_symbols(stripped, dict(legacy, stripped_sha256="0" * 64))


@pytest.mark.parametrize("directive", [".luavibes", ".luadec"])
@pytest.mark.parametrize("prefix", ["", "\t ", "\ufeff; provenance\r\n\n; format\n  "])
def test_recursive_detection_uses_assembly_syntax(
    directive: str, prefix: str, tmp_path: Path, fixtures: Path
) -> None:
    data = (fixtures / "chunks/x86_64-5.1-strip.luac").read_bytes()
    source, out = tmp_path / "texts", tmp_path / "results"
    source.mkdir()
    text = assembly(data).replace(".luavibes 1 ", f"{prefix}{directive}\t 1\t", 1)
    raw = text.encode()
    assert assemble(raw) == data
    (source / "input").write_bytes(raw)
    (source / "embedded").write_bytes(b"regular text\n" + raw)
    (source / "wrong-version").write_bytes(raw.replace(b" 1\t", b" 11\t", 1))
    (source / "comment").write_bytes(b";.luavibes 1 ignored")
    assert main(["--recursive", "--assemble", str(source), "-o", str(out)]) == 0
    assert [p.name for p in out.iterdir()] == ["input.luac"]
    assert (out / "input.luac").read_bytes() == data
