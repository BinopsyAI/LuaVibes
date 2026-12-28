from __future__ import annotations

from pathlib import Path

import pytest

from luavibes.cli import main


def test_assembly_cli_roundtrip(tmp_path: Path, fixtures: Path, capsys) -> None:
    path = fixtures / "chunks/armv7-5.5-strip.luac"
    text = tmp_path / "example.lasm"
    out = tmp_path / "output.luac"
    assert main(["--assembly", str(path), "-o", str(text)]) == 0
    assert main(["--assemble", str(text), "-o", str(out)]) == 0
    assert path.read_bytes() == out.read_bytes()
    with pytest.raises(SystemExit):
        main(["--assemble", str(text)])
    with pytest.raises(SystemExit):
        main(["--assembly", "-f", "main.0", str(path)])
    assert main(["--assemble", str(text), "-o", str(text)]) == 1
    text.write_text(text.read_text().replace("VARARGPREP", "UNKNOWN_INSTRUCTION"))
    assert main(["--assemble", str(text), "-o", str(out)]) == 1
    assert "assembly line" in capsys.readouterr().err and out.read_bytes() == path.read_bytes()


def test_recursive_roundtrip(tmp_path: Path, fixtures: Path) -> None:
    root, asm, out = [tmp_path / s for s in ("origin", "asm", "out")]
    (root / "nested").mkdir(parents=True)
    sample = fixtures / "dialects/luajit-v2.1-debug.luac"
    (root / "nested/jit.luac").write_bytes(sample.read_bytes())
    assert main(["--recursive", "--assembly", str(root), "-o", str(asm)]) == 0
    assert (asm / "nested/jit.lasm").is_file()
    assert main(["--recursive", "--assemble", str(asm), "-o", str(out)]) == 0
    assert (out / "nested/jit.luac").read_bytes() == sample.read_bytes()
