"""Exercise selected-function capture layouts with synthetic Lua source."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from luavibes import listing, load, reconstruct, verify
from luavibes.cli import main

SOURCE = "local padding, value = 17, 23\nreturn function(x)\n  return value + x\nend\n"


@pytest.fixture
def capture_compiler() -> Path:
    tools = (
        Path(os.environ.get("LUAVIBES_COMPILER_ROOT", Path.cwd()))
        / "artifacts"
        / platform.machine()
    )
    for version in ("5.5", "5.4", "5.3", "5.2"):
        compiler = shutil.which(str(tools / version / "luac")) or shutil.which(f"luac{version}")
        if compiler:
            return Path(compiler)
    pytest.skip("a Lua 5.2 through 5.5 compiler is needed")


def compile_capture(compiler: Path, path: Path, source: str = SOURCE) -> Path:
    subprocess.run(
        [str(compiler), "-o", str(path), "-"],
        input=source,
        text=True,
        capture_output=True,
        check=True,
    )
    return path


def test_capture_layout_cli(capture_compiler: Path, tmp_path: Path, capsys) -> None:
    chunk_path = compile_capture(capture_compiler, tmp_path / "input.luac")
    output = tmp_path / "output.lua"
    source_map = tmp_path / "output.map.json"
    flags = [
        "--function",
        "main.0",
        "--annotate",
        "--verify",
        "--json",
        "--compiler",
        str(capture_compiler),
        "--source-map",
        str(source_map),
        "-o",
        str(output),
        str(chunk_path),
    ]
    assert main(["--capture-layout", *flags]) == 0
    receipt = json.loads(capsys.readouterr().out)
    mapped = json.loads(source_map.read_bytes())
    assert receipt["status"] == "exact"
    assert receipt["capture_layout"] is mapped["capture_layout"] is True
    assert receipt["selected_function"] == mapped["selected_function"] == "main.0"
    assert len(receipt["capture_parameters"]) == 1
    assert receipt["capture_parameters"] == mapped["capture_parameters"]
    assert mapped["verification"]["details"]["capture_layout"] is True
    assert mapped["source_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()

    chunk = load(chunk_path)
    native = listing(chunk, function="main.0")["functions"][0]["instructions"]
    rows = mapped["lines"]
    assert len(rows) == len(output.read_text().splitlines())
    assert {row["pc"] for row in rows if row["kind"] == "annotation"} == {
        instruction["pc"] for instruction in native
    }
    for n, row in enumerate(rows, 1):
        assert row["generated_line"] == n and row["function"] == "main.0"
        if row["kind"] in {"wrapper", "delimiter"}:
            assert row["pc"] is row["offset"] is row["source_line"] is None
        if row["pc"] is not None:
            instruction = native[row["pc"] - 1]
            assert row["offset"] == instruction["offset"]
            assert row["source_line"] == instruction["line"]
    result = reconstruct(chunk, function="main.0", annotate=True, capture_layout=True)
    assert output.read_text() == result.source + "\n"

    assert main(flags) == 0
    fallback = json.loads(capsys.readouterr().out)
    fallback_map = json.loads(source_map.read_bytes())
    assert fallback["status"] == "structural"
    assert "capture_layout" not in fallback and "capture_layout" not in fallback_map
    assert output.read_text() == reconstruct(chunk, function="main.0", annotate=True).source + "\n"


@pytest.mark.parametrize("options", [[], ["--disasm", "--function", "main.0"]])
def test_capture_layout_cli_usage(options: list[str], tmp_path: Path, capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--capture-layout", *options, str(tmp_path / "input.luac")])
    assert exc.value.code == 2
    assert "--capture-layout requires source output and --function" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("selected", "message"),
    [
        ("main", "requires a selected child"),
        ("main.1", "requires a selected child"),
        ("main.9", "not found"),
        ("main.00", "invalid function path"),
    ],
)
def test_capture_layout_cli_refusal(
    capture_compiler: Path, tmp_path: Path, capsys, selected: str, message: str
) -> None:
    chunk = compile_capture(
        capture_compiler,
        tmp_path / "input.luac",
        "local value = 23\nreturn function() return value end, function() return 0 end\n",
    )
    args = [
        "--verify",
        "--json",
        "--compiler",
        str(capture_compiler),
        "--function",
        selected,
        str(chunk),
    ]
    assert main(["--capture-layout", *args]) == 1
    rejected = json.loads(capsys.readouterr().out)
    assert not rejected["passed"]
    assert message in rejected["message"]
    if selected in {"main", "main.1"}:
        assert main(args) == 0
        assert json.loads(capsys.readouterr().out)["passed"]
    else:
        assert main(args) == 1
        assert json.loads(capsys.readouterr().out)["message"] == rejected["message"]


def test_verify_capture_layout_shape(capture_compiler: Path, tmp_path: Path) -> None:
    chunk = load(compile_capture(capture_compiler, tmp_path / "input.luac"))
    result = reconstruct(
        chunk, function="main.0", capture_layout=True, annotate=True, source_map=False
    )
    checked = verify(chunk, result, compiler=capture_compiler)
    assert checked.status == "exact"
    assert checked.details["selected_function"] == "main.0"
    assert checked.details["capture_layout"] is True

    wrong_parent = replace(
        result,
        source=(
            "return function(value)\n"
            "  return (function(extra)\n"
            "    return function(x) return value + x end\n"
            "  end)()\n"
            "end"
        ),
    )
    rejected = verify(chunk, wrong_parent, compiler=capture_compiler)
    assert rejected.status == "mismatch"
    assert "generated lexical parent changed shape" in rejected.message
