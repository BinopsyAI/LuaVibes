"""End-to-end static checks that also run inside the foreign Python targets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from luavibes import load, symbol_map
from luavibes.cli import main


def test_map_and_directory_selection(fixtures: Path, tmp_path: Path, capsys) -> None:
    stripped = fixtures / "chunks/x86-5.4-strip.luac"
    debug = fixtures / "chunks/mips64-5.4-debug.luac"
    parent = tmp_path / "maps"
    parent.mkdir()
    data = symbol_map(load(stripped), load(debug))
    (parent / (data["stripped_sha256"] + ".json")).write_text(json.dumps(data))
    dest = tmp_path / "out.lua"
    assert main([str(stripped), "--symbols", str(tmp_path), "--source-map", "-o", str(dest)]) == 0
    mapfile = Path(str(dest) + ".map.json")
    result = json.loads(mapfile.read_text())
    assert result["source_sha256"] == hashlib.sha256(dest.read_bytes()).hexdigest()
    assert "function shared()" in dest.read_text() and result["symbols"]["original_stripped"]
    assert main(["--symbols", str(debug), "-d", "--json", str(stripped)]) == 0
    listing = json.loads(capsys.readouterr().out)
    assert listing["symbols"]["kind"] == "debug-chunk"
    assert listing["functions"][0]["locals"]
    assert main(["--source-map", "-", str(stripped), "-o", str(dest)]) == 0
    assert len(json.loads(capsys.readouterr().out)["lines"]) == len(dest.read_text().splitlines())


def test_maps_cannot_replace_input_output_or_each_other(tmp_path: Path, binary: bytes) -> None:
    src = tmp_path / "input"
    src.write_bytes(binary)
    dest = tmp_path / "out"
    dest.write_text("previous")
    alias = tmp_path / "alias"
    alias.hardlink_to(src)
    for flag in ("--source-map", "--verify-report"):
        for conflict in (src, alias, dest):
            assert main([str(src), flag, str(conflict), "-o", str(dest)]) == 1
            assert src.read_bytes() == binary and dest.read_text() == "previous"
    assert main([str(src), "--source-map", str(dest), "--verify-report", str(dest)]) == 1
    assert dest.read_text() == "previous"


def test_recursive_maps_and_offsets(fixtures: Path, tmp_path: Path) -> None:
    directory = tmp_path / "src"
    directory.mkdir()
    (directory / "input.dll").write_bytes((fixtures / "containers/sample.dll").read_bytes())
    (directory / "file.luac").write_bytes((fixtures / "chunks/x86_64-5.1-strip.luac").read_bytes())
    out = directory / "result"
    maps = directory / "line-maps"
    for _ in range(2):
        assert main(["--recursive", str(directory), "-o", str(out), "--source-map", str(maps)]) == 0
    paths = list(maps.rglob("*.map.json"))
    assert len(paths) == 3
    for map_file in paths:
        src = out / str(map_file.relative_to(maps)).removesuffix(".map.json")
        data = json.loads(map_file.read_text())
        assert data["source_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
        assert all(
            r["offset"] is None or r["offset"] >= data["chunk_offset"] for r in data["lines"]
        )


def test_partial_symbol_directory_for_batch(fixtures: Path, tmp_path: Path) -> None:
    directory = tmp_path / "src"
    directory.mkdir()
    maps = tmp_path / "maps"
    maps.mkdir()
    out = tmp_path / "out"
    for version in ("5.4", "5.5"):
        (directory / version).write_bytes(
            (fixtures / f"chunks/x86-{version}-strip.luac").read_bytes()
        )
    src = load(directory / "5.5")
    m = symbol_map(src, load(fixtures / "chunks/x86-5.5-debug.luac"))
    (maps / f"{src.sha256}.json").write_text(json.dumps(m))
    opts = ["--recursive", str(directory), "--symbols", str(maps), "-o", str(out)]
    assert main(opts) == 0
    assert "shared" in (out / "5.5.lua").read_text() and (out / "5.4.lua").is_file()
    assert main([*opts, "--strict"]) == 1


def test_strict_accepts_ordered_jit_stores(pattern_bytes: dict[str, bytes], tmp_path: Path) -> None:
    path = tmp_path / "ordered.luac"
    path.write_bytes(pattern_bytes["jit-helper"])
    dest = tmp_path / "ordered.lua"
    assert main([str(path), "--strict", "-o", str(dest)]) == 0
    source = dest.read_text()
    assert "{First(), [key] = Second(), Last()}" in source
    assert "append_values" not in source


def test_strict_and_missing_compiler_preserve_source(
    pattern_bytes: dict[str, bytes], tmp_path: Path, capsys
) -> None:
    # PUC batches a conditional list after a computed-key record.
    # Strict reconstruction must decline even without a compiler.
    path = tmp_path / "needs-helper.luac"
    path.write_bytes(pattern_bytes["puc-helper"])
    dest = tmp_path / "existing.lua"
    dest.write_text("preserve")
    report = tmp_path / "report.json"
    assert main([str(path), "--strict", "--verify-report", str(report), "-o", str(dest)]) == 1
    result = json.loads(report.read_text())
    assert result["status"] == "refused" and result["executed"] is False
    assert any(d["code"] == "standard-helper" for d in result["diagnostics"])
    assert (
        main(
            [
                str(path),
                "--compiler",
                str(tmp_path / "missing"),
                "--verify",
                "--json",
                "-o",
                str(dest),
            ]
        )
        == 1
    )
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "unavailable" and not result["passed"]
    assert dest.read_text() == "preserve"


def test_auto_map_reserves_directories(tmp_path: Path, binary: bytes) -> None:
    src, out = tmp_path / "input", tmp_path / "out"
    nested = src / "foo.lua.map.json"
    nested.mkdir(parents=True)
    (src / "foo.luac").write_bytes(binary)
    (nested / "bar.luac").write_bytes(binary)
    for _ in range(2):
        assert main(["--recursive", str(src), "--source-map", "-o", str(out)]) == 0
        assert (out / "foo.lua.map.json" / "bar.lua").is_file()
        assert len([f for f in out.rglob("*.map.json") if f.is_file()]) == 2


def test_source_and_map_commit_together(tmp_path: Path, binary: bytes, monkeypatch) -> None:
    src = tmp_path / "chunk"
    out = tmp_path / "result.lua"
    sidecar = tmp_path / "result.json"
    src.write_bytes(binary)
    out.write_text("existing text")
    sidecar.write_text("existing map")
    opts = [str(src), "--source-map", str(sidecar), "-o"]
    assert main([*opts, str(out / "impossible")]) == 1
    assert sidecar.read_text() == "existing map"
    original = Path.replace

    def broken(self: Path, other: Path) -> Path:
        if other == sidecar:
            raise OSError("simulated publish error")
        return original(self, other)

    monkeypatch.setattr(Path, "replace", broken)
    assert main([*opts, str(out)]) == 1
    assert out.read_text() == "existing text" and sidecar.read_text() == "existing map"


def test_recursive_report_protects_plain_input(tmp_path: Path, binary: bytes) -> None:
    original = tmp_path / "keep.lua"
    original.write_text("return 42")
    (tmp_path / "a.luac").write_bytes(binary)
    for flag in ("--verify-report", "--info", "--scan"):
        opts = [flag, str(original)] if flag == "--verify-report" else [flag, "-o", str(original)]
        assert main(["--recursive", str(tmp_path), "--json", *opts]) == 1
        assert original.read_text() == "return 42"


def test_separate_recursive_map_tree_reserves_directories(tmp_path: Path, binary: bytes) -> None:
    source, out, maps = (tmp_path / name for name in ("inputs", "programs", "maps"))
    nested = source / "foo.lua.map.json"
    nested.mkdir(parents=True)
    (source / "foo").write_bytes(binary)
    (nested / "inner.luac").write_bytes(binary)
    for _ in range(2):
        assert main(["--recursive", str(source), "--source-map", str(maps), "-o", str(out)]) == 0
        outputs = sorted(p.relative_to(out) for p in out.rglob("*.lua") if p.is_file())
        assert outputs == [Path("foo.2.lua"), Path("foo.lua.map.json/inner.lua")]
        for rel in outputs:
            trace = json.loads((maps / (str(rel) + ".map.json")).read_bytes())
            assert trace["source_sha256"] == hashlib.sha256((out / rel).read_bytes()).hexdigest()


def test_nested_verification_report_cannot_clobber_files(
    tmp_path: Path, binary: bytes, capsys
) -> None:
    path = tmp_path / "input.luac"
    path.write_bytes(binary)
    source = tmp_path / "original.lua"
    sidecar = tmp_path / "original.json"
    source.write_text("keep source")
    sidecar.write_text("keep map")
    for parent in (source, sidecar):
        report = parent / "report.json"
        args = [
            str(path),
            "-o",
            str(source),
            "--source-map",
            str(sidecar),
            "--verify-report",
            str(report),
        ]
        assert main(args) == 1
        assert "overlap" in capsys.readouterr().err
        assert source.read_text() == "keep source" and sidecar.read_text() == "keep map"
