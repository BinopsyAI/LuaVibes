"""Static CLI suggestions are bounded, typed runtime vectors."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import runtime_vm
from check_runtime import main, read_vectors
from pattern_compilers import Compiler
from runtime_compare import CallbackSequence, Input, KeyedTable, Returns, packet
from targets import RELEASES


@pytest.fixture
def compile_chunk(tmp_path: Path) -> Callable[[str, str], Path]:
    def compile_text(source: str, version: str = "5.4") -> Path:
        compiler = Compiler("target", RELEASES[version][0], "strip")
        try:
            compiler.provenance()
        except FileNotFoundError:
            pytest.skip(f"optional Lua {version} compiler unavailable")
        path = tmp_path / "fixture.luac"
        path.write_bytes(compiler.dump(source))
        return path

    return compile_text


@pytest.fixture
def cli(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> Callable[..., tuple[int, str, str]]:
    def unexpected(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("suggest must inspect bytecode without launching a process or VM")

    def invoke(chunk: Path, *flags: str) -> tuple[int, str, str]:
        with monkeypatch.context() as scope:
            scope.setattr(sys, "argv", ["check_runtime", "suggest", str(chunk), *flags])
            scope.setattr(subprocess, "Popen", unexpected)
            scope.setattr(runtime_vm, "run_guest", unexpected)
            try:
                status = main()
            except SystemExit as exc:
                assert isinstance(exc.code, int)
                status = exc.code
        output = capsys.readouterr()
        return status, output.out, output.err

    return invoke


def suggestions(
    cli: Callable[..., tuple[int, str, str]], chunk: Path, *flags: str, limit: int = 4
) -> list[dict[str, Any]]:
    status, stdout, stderr = cli(chunk, *flags)
    assert status == 0, stderr
    raw = json.loads(stdout)
    rows = read_vectors(stdout.encode())
    assert 1 <= len(rows) <= limit
    assert all(
        isinstance(row, list) or set(row) <= {"args", "captures", "calls", "invoke"} for row in raw
    )
    mode = "M" if "--module" in flags else "B"
    body = chunk.read_bytes()
    wires = [
        packet(
            mode,
            body,
            row["args"],
            captures=row["captures"],
            repeats=row["calls"],
            invoke=row.get("invoke", ()),
        )
        for row in rows
    ]
    assert len(set(wires)) == len(rows)
    return rows


def field(table: object, name: str) -> Any:
    if isinstance(table, dict):
        return table.get(name)
    if isinstance(table, KeyedTable):
        return next((value for key, value in table.entries if key in (name, name.encode())), None)
    return None


def is_inert_callback(value: object) -> bool:
    return isinstance(value, (Returns, CallbackSequence)) or (
        isinstance(value, Input) and value.name.startswith("RETURN_")
    )


def test_nested_fields_and_literal_values(cli, compile_chunk):
    marker = "never-seed-this-lua-literal"
    chunk = compile_chunk(
        f"""
        return function(request)
            local settings = request.settings
            return settings.count + 1, settings.label .. "{marker}"
        end
        """
    )
    rows = suggestions(cli, chunk, "--function", "main.0", "--count", "4")
    settings = [field(row["args"][0], "settings") for row in rows if row["args"]]
    assert any(
        type(field(value, "count")) in (int, float)
        and isinstance(field(value, "label"), (str, bytes))
        for value in settings
    )
    labels = [field(value, "label") for value in settings]
    assert all(marker not in value for value in labels if isinstance(value, str))
    assert all(marker.encode() not in value for value in labels if isinstance(value, bytes))
    assert all(not row["captures"] and "invoke" not in row for row in rows)


def test_direct_truth_choices_and_cli_count(cli, compile_chunk):
    chunk = compile_chunk(
        """
        local arithmetic = function(row) return row.amount + 1 end
        return arithmetic, function(v) if v then return 1 else return 0 end end
        """,
        "5.1",
    )
    flags = ("--function", "main.1")
    default = suggestions(cli, chunk, *flags)
    assert {row["args"][0] for row in default if row["args"] and type(row["args"][0]) is bool} == {
        True,
        False,
    }
    assert any(
        (args := row["args"]) and type(args[0]) in (int, float) and args[0] == 0 for row in default
    )
    assert suggestions(cli, chunk, *flags) == default
    suggestions(cli, chunk, *flags, "--count", "1", limit=1)
    suggestions(cli, chunk, *flags, "--count", "16", limit=16)
    for count in ("0", "17", "many"):
        status, stdout, stderr = cli(chunk, *flags, "--count", count)
        assert status != 0 and not stdout and stderr
    status, stdout, stderr = cli(chunk, "--function", "main.99")
    assert status != 0 and not stdout and stderr


def test_inherited_environment_without_external_fixtures(cli, compile_chunk):
    chunk = compile_chunk(
        """
        return function(value)
            return value + require("module-literal-not-an-input").offset
        end
        """
    )
    rows = suggestions(cli, chunk, "--function", "main.0")
    assert all(row["captures"] == [Input.ENVIRONMENT] for row in rows)
    assert any(row["args"] and type(row["args"][0]) in (int, float) for row in rows)


def test_optional_callbacks_and_method_with_scalar_inputs(cli, compile_chunk):
    chunk = compile_chunk(
        """
        return function(target, callback, amount)
            local number = amount + 1
            target:mark(number)
            if callback then return callback(number) end
            return number
        end
        """
    )
    rows = suggestions(cli, chunk, "--function", "main.0")
    assert any(
        len(args := row["args"]) == 3
        and is_inert_callback(field(args[0], "mark"))
        and is_inert_callback(args[1])
        and type(args[2]) in (int, float)
        for row in rows
    )
    assert any(
        len(args := row["args"]) == 3
        and is_inert_callback(field(args[0], "mark"))
        and (args[1] is None or args[1] is False)
        and type(args[2]) in (int, float)
        for row in rows
    )


def test_module_can_suggest_a_direct_return_invocation(cli, compile_chunk):
    chunk = compile_chunk("return function(n) return n + 1 end")
    rows = suggestions(cli, chunk, "--module", "--invoke-return")
    assert all(not row["captures"] and row["calls"] == 1 for row in rows)
    for row in rows:
        (invocation,) = row["invoke"]
        assert invocation.result == 1 and not invocation.path and invocation.from_call == 0
    assert any((args := row["invoke"][0].args) and type(args[0]) in (int, float) for row in rows)
    assert all("invoke" not in row for row in suggestions(cli, chunk, "--module"))


@pytest.mark.parametrize(
    "source",
    ("return 7", "return function() end, function() end", "return {run = function() end}"),
    ids=("scalar-return", "ambiguous-return", "indirect-return"),
)
def test_module_rejects_ambiguous_or_indirect_return(cli, compile_chunk, source):
    chunk = compile_chunk(source)
    status, stdout, stderr = cli(chunk, "--module", "--invoke-return")
    assert status != 0 and not stdout and stderr
