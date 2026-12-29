from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from luavibes import UnsupportedFormat, load, scan, unsupported_format
from luavibes.cli import main


@pytest.mark.parametrize("alias", ["--dis", "-d", "--disasm"])
def test_disassembly_cli(alias: str, fixtures: Path, capsys) -> None:
    path = fixtures / "chunks/ppc64-5.5-debug.luac"
    assert main([alias, str(path), "--json", "--debug"]) == 0
    result = capsys.readouterr()
    assert "big-endian" in result.err
    obj = json.loads(result.out)
    assert obj["version"] == "5.5" and len(obj["functions"]) == 2
    assert obj["functions"][0]["instructions"][0]["name"] == "VARARGPREP"


def test_default_and_modes(fixtures: Path, tmp_path: Path, capsys) -> None:
    path = fixtures / "chunks/riscv64-5.1-debug.luac"
    assert main([str(path)]) == 0
    assert "print(" in capsys.readouterr().out
    assert main(["--info", "--json", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["source"] == "=stdin"
    assert main(["--ssa-dump", str(path)]) == 0
    assert "lifetimes" in capsys.readouterr().out
    dest = tmp_path / "recovered.lua"
    assert main(["--dec", "--lua-version", "51", "--annotate", str(path), "-o", str(dest)]) == 0
    assert "NEWTABLE" in dest.read_text()
    assert "print(" in dest.read_text()


def test_scan_raw_and_offset(tmp_path: Path, binary: bytes, capsys) -> None:
    path = tmp_path / "blob"
    path.write_bytes(b"." * 30 + binary + b"." + binary)
    assert main([str(path)]) == 1
    assert "raw" in capsys.readouterr().err
    assert main(["--scan", "--json", str(path)]) == 0
    matches = json.loads(capsys.readouterr().out)
    assert [m["offset"] for m in matches] == [30, 31 + len(binary)]
    assert main(["--dec", "--offset", "0x1e", str(path)]) == 0
    assert "print(" in capsys.readouterr().out
    assert main(["--disasm", "--offset", "0x1", str(path)]) == 1
    assert "signature" in capsys.readouterr().err


def test_multiple(fixtures: Path, tmp_path: Path, capsys) -> None:
    path = fixtures / "containers/sample.dll"
    assert main(["--dec", str(path)]) == 1
    assert "multiple" in capsys.readouterr().err
    assert main(["--extract", str(path), "-o", str(tmp_path / "chunks")]) == 0
    assert sorted(load(f).version for f in (tmp_path / "chunks").glob("*.luac")) == ["5.3", "5.5"]
    assert main(["--extract", "--dec", str(path), "-o", str(tmp_path / "src")]) == 0
    assert len(list((tmp_path / "src").glob("*.lua"))) == 2
    item = next(scan(path))
    assert main(["--disasm", str(path), "--offset", hex(item.offset)]) == 0
    assert "Lua 5.3" in capsys.readouterr().out


def test_recursive_and_input_protection(tmp_path: Path, binary: bytes) -> None:
    tree = tmp_path / "tree"
    output = tree / "results"
    (tree / "dir").mkdir(parents=True)
    (tree / "README").write_text("unrelated text")
    path = tree / "dir/file.luac"
    path.write_bytes(binary)
    assert main(["--recursive", str(tree), "-o", str(output)]) == 0
    assert (output / "dir/file.lua").is_file()
    assert main(["-o", str(path), str(path)]) == 1
    assert path.read_bytes() == binary


def test_module_entrypoint(fixtures: Path) -> None:
    p = subprocess.run(
        [sys.executable, "-m", "luavibes", "--disasm", fixtures / "chunks/x86-5.3-strip.luac"],
        check=True,
        capture_output=True,
    )
    assert b"LOADK" in p.stdout and not p.stderr


def test_external_opcode_table(fixtures: Path, tmp_path: Path, capsys) -> None:
    # Re-encode the ordinals only. The extraction and opcode interpretation
    # are independent of the machine on which this test runs.
    from luavibes import OpcodeTable, disassemble
    from luavibes.opcodes import instructions

    source = fixtures / "chunks/x86-5.1-debug.luac"
    data = bytearray(source.read_bytes())
    chunk = load(data)
    table = OpcodeTable.read(fixtures / "idle_heroes.txt")
    codes = {n: index for index, (n, _) in table.entries.items()}
    for _, p in chunk.main.walk():
        for i in instructions(p, chunk.version):
            pos = p.code_offset + 4 * i.pc
            data[pos] = (data[pos] & 0xC0) | codes[i.name]
    path = tmp_path / "custom.luac"
    path.write_bytes(data)
    assert main(["--disasm", "--opcode-table", str(fixtures / "idle_heroes.txt"), str(path)]) == 0
    assert capsys.readouterr().out.strip() == disassemble(chunk)


def test_other_chunks_survive_unsupported_input(binary: bytes, tmp_path: Path, capsys) -> None:
    unknown = bytearray(binary)
    offset = load(binary).main.code_offset
    unknown[offset] = 127
    source = tmp_path / "two.bin"
    source.write_bytes(b"prefix" + unknown + binary)
    out = tmp_path / "result.dir"
    assert main(["--extract", "--dec", str(source), "-o", str(out)]) == 1
    assert "UNKNOWN_127" in capsys.readouterr().err
    assert len(list(out.glob("*.lua"))) == 1


def test_shebang_and_jit_in_recursive_cli(fixtures: Path, tmp_path: Path, capsys) -> None:
    samples = fixtures / "dialects"
    src = tmp_path / "input"
    out = tmp_path / "output"
    src.mkdir()
    for n in ("lnum32-debug", "compact54-le-strip", "jit-mips64-debug", "luajit-v2.0-strip"):
        body = (samples / f"{n}.luac").read_bytes()
        (src / n).write_bytes(b"#!/usr/bin/lua\n" + body)
    assert main(["-d", "--recursive", str(src), "-o", str(out)]) == 0
    assert len(list(out.glob("*.dis.txt"))) == 4
    assert main(["--info", "--json", str(src / "jit-mips64-debug")]) == 0
    meta = json.loads(capsys.readouterr().out)
    assert meta["version"] == "LuaJIT 2.1" and meta["offset"] == 15


def test_recursive_output_name_collisions(tmp_path: Path, fixtures: Path) -> None:
    tree, out = tmp_path / "inputs", tmp_path / "out"
    tree.mkdir()
    for name, v in [
        ("module", "5.1"),
        ("module.luac", "5.5"),
        ("nested.luac", "5.3"),
        ("nested.lua/sub.luac", "5.4"),
    ]:
        p = tree / name
        p.parent.mkdir(exist_ok=True)
        p.write_bytes((fixtures / f"chunks/x86-{v}-debug.luac").read_bytes())
    for _ in range(2):
        assert main(["--recursive", "-d", "--json", str(tree), "-o", str(out)]) == 0
        files = sorted(out.rglob("*.json"))
        assert sorted(json.loads(p.read_text())["version"] for p in files) == [
            "5.1",
            "5.3",
            "5.4",
            "5.5",
        ]
        assert main(["--recursive", str(tree), "-o", str(out)]) == 0
        assert len([p for p in out.rglob("*.lua") if p.is_file()]) == 4
        assert (out / "nested.lua/sub.lua").is_file()


@pytest.mark.parametrize("flag", ["--scan", "--info"])
def test_recursive_metadata_preserves_source_files(
    tmp_path: Path, binary: bytes, flag: str
) -> None:
    src = tmp_path / "src"
    src.mkdir()
    first = src / "a.luac"
    first.write_bytes(binary)
    (src / "b.luac").write_bytes(binary)
    assert main([flag, "--recursive", str(src), "-o", str(first)]) == 1
    assert first.read_bytes() == binary
    hardlink = tmp_path / "alias"
    hardlink.hardlink_to(first)
    assert main([flag, "--recursive", str(src), "-o", str(hardlink)]) == 1
    assert first.read_bytes() == binary
    destination = src / "info.json"
    for _ in range(2):
        assert main([flag, "--json", "--recursive", str(src), "-o", str(destination)]) == 0
        assert len(json.loads(destination.read_text())) == 2


def test_empty_info_does_not_replace_previous_report(tmp_path: Path) -> None:
    src = tmp_path / "empty"
    src.mkdir()
    out = tmp_path / "report.txt"
    out.write_text("previous report")
    assert main(["--recursive", "--info", str(src), "-o", str(out)]) == 1
    assert out.read_text() == "previous report"


@pytest.mark.parametrize("kind", ["hardlink", "symlink", "directory"])
def test_recursive_output_cannot_replace_another_input(
    tmp_path: Path, binary: bytes, kind: str
) -> None:
    src, out = tmp_path / "input", tmp_path / "output"
    src.mkdir()
    out.mkdir()
    (src / "one.luac").write_bytes(binary)
    other = src / "two.lua"
    other.write_bytes(binary)
    if kind == "hardlink":
        (out / "one.lua").hardlink_to(other)
    elif kind == "symlink":
        (out / "one.lua").symlink_to(other)
    else:
        (src / "sub").mkdir()
        (src / "sub/two.luac").write_bytes(binary)
        (out / "sub").symlink_to(src, target_is_directory=True)
    assert main(["--recursive", str(src), "-o", str(out)]) == 1
    assert other.read_bytes() == binary


@pytest.mark.parametrize("flag", ["--scan", "--info"])
def test_recursive_metadata_preserves_truncated_inputs(
    tmp_path: Path, binary: bytes, flag: str
) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "good").write_bytes(binary)
    bad = src / "truncated"
    bad.write_bytes(binary[:15])
    assert main([flag, "--recursive", str(src), "-o", str(bad)]) == 1
    assert bad.read_bytes() == binary[:15]


def test_hardlinked_destinations_keep_separate_results(tmp_path: Path, fixtures: Path) -> None:
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    out.mkdir()
    for version in ("5.1", "5.5"):
        (src / version).write_bytes((fixtures / f"chunks/x86-{version}-debug.luac").read_bytes())
    first, second = out / "5.1.json", out / "5.5.json"
    first.write_text("previous")
    second.hardlink_to(first)
    assert main(["--recursive", "-d", "--json", str(src), "-o", str(out)]) == 0
    assert json.loads(first.read_text())["version"] == "5.1"
    assert json.loads(second.read_text())["version"] == "5.5"


def test_unwritable_item_does_not_hide_later_chunks(tmp_path: Path, binary: bytes) -> None:
    src = tmp_path / "two"
    src.write_bytes(binary + binary)
    out = tmp_path / "out"
    (out / "chunk_00000000_55.luac").mkdir(parents=True)
    assert main(["--extract", str(src), "-o", str(out)]) == 1
    assert (out / f"chunk_{len(binary):08x}_55.luac").read_bytes() == binary


@pytest.mark.parametrize("prefix", [b"", b"#!/usr/bin/lua\n", b"#!/usr/bin/lua\r\n"])
def test_unsupported_format_diagnostic(tmp_path: Path, capsys, prefix: bytes) -> None:
    path = tmp_path / "unknown.lua"
    path.write_bytes(prefix + b"\x1bFate/Z\x1b" + b"test input")
    for flag in ("--dec", "--disasm", "--info", "--extract"):
        dest = tmp_path / "result"
        assert main([flag, str(path), "-o", str(dest)]) == 1
        out = capsys.readouterr()
        assert not out.out and "unsupported Lua bytecode format: Fate/Z" in out.err
        assert not dest.is_file()
    assert main(["--scan", "--json", str(path)]) == 0
    assert json.loads(capsys.readouterr().out) == []
    match = UnsupportedFormat("Fate/Z", len(prefix), path.stat().st_size)
    assert unsupported_format(path) == unsupported_format(path.read_bytes()) == match
    assert main(["--info", "--include-unsupported", "--json", str(path)]) == 0
    row = json.loads(capsys.readouterr().out)
    assert row == {"file": str(path), **match.metadata()}
    assert row["status"] == "unsupported" and row["version"] is row["length"] is None
    assert "test input" not in str(row)


def test_unsupported_signature_is_bounded(binary: bytes) -> None:
    header = b"\x1bFate/Z\x1b"
    for data in (binary, b"", header[:-1], b"text" + header, b"#!no newline" + header):
        assert unsupported_format(data) is None
    assert unsupported_format(b"#!" + b"x" * 4094 + b"\n" + header) is None
    match = unsupported_format(b"#!" + b"x" * 4093 + b"\n" + header)
    assert match is not None and match.offset == 4096


@pytest.mark.parametrize("json_mode", [False, True])
def test_scan_includes_unsupported_files_on_request(
    tmp_path: Path, binary: bytes, json_mode: bool
) -> None:
    (tmp_path / "valid.luac").write_bytes(binary)
    nested = tmp_path / "nested"
    nested.mkdir()
    unknown = nested / "script"
    raw = b"#!/bin/lua\r\n\x1bFate/Z\x1bexample"
    unknown.write_bytes(raw)
    (nested / "noise").write_bytes(b"plain text")
    output = tmp_path / "report"
    args = ["--recursive", "--scan", "--include-unsupported", str(tmp_path), "-o", str(output)]
    if json_mode:
        args.append("--json")
    assert main(args) == 0
    result = output.read_text()
    assert main(args) == 0 and output.read_text() == result
    assert unknown.read_bytes() == raw
    if json_mode:
        a, b = json.loads(result)
        assert a["file"] == str(unknown)
        assert a["format"] == "Fate/Z" and a["file_size"] == len(raw)
        assert b["version"] == "5.5" and b["length"] == len(binary)
    else:
        assert len(result.splitlines()) == 2
        assert "status=unsupported format=Fate/Z" in result


@pytest.mark.parametrize("args", [[], ["-d"], ["--scan", "--offset", "0"], ["--info", "--luau"]])
def test_signature_inventory_requires_metadata(args: list[str]) -> None:
    with pytest.raises(SystemExit):
        main([*args, "--include-unsupported", "input"])
