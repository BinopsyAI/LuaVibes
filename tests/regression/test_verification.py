"""Compiler integration on locally generated text. Nothing here executes input Lua."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
from targets import ARTIFACTS, RELEASES
from validate import execute, trusted

from luavibes import (
    OpcodeTable,
    ReconstructionError,
    compare_chunks,
    decompile,
    load,
    reconstruct,
    verify,
)
from luavibes.cli import main


def compile_source(version: str, text: str, stripped: bool = False):
    cmd = [
        str(ARTIFACTS / "x86_64" / version / "luac"),
        *(["-s"] if stripped else []),
        "-o",
        "-",
        "-",
    ]
    return load(execute(cmd, text.encode())[0])


@pytest.mark.parametrize("version", RELEASES)
def test_exact_and_preserved_semantics(version: str) -> None:
    compiler = ARTIFACTS / "x86_64" / version / "luac"
    simple = compile_source(version, "return 42")
    result = reconstruct(simple, strict=True)
    assert verify(simple, result, compiler=compiler).status == "exact"
    assert compare_chunks(simple, simple, table=OpcodeTable.standard(version)).status == "exact"
    assert compare_chunks(simple, simple, generated_functions=1).status == "mismatch"
    with pytest.raises(ValueError):
        compare_chunks(simple, simple, generated_functions=-1)
    for text in (
        "local a=7; return a+3",
        "local a=7; return a/2",
        'local x="yes"; if x then return 3 end',
        'local x="yes"; return not x',
        "local x=3; if x then return 4 end",
        "return 1e400,-1e400",
    ):
        c = compile_source(version, text, True)
        assert verify(c, reconstruct(c), compiler=compiler).passed, text


@pytest.mark.parametrize("version", RELEASES)
@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("return a+2", "return a+3"),
        ("return a[6]", "return a[7]"),
        ("return a==3", "return a==4"),
        ("return a+b", "return a-b"),
        ("return a==true", "return a==false"),
        ("return 1,2", "return 99"),
        ("return 1,1", "return 1"),
        ("return true", "return false"),
        ('return "x"', 'return "y"'),
        ("return function(t) return t end", "return function() return nil end"),
        (
            'local function f() return "x" end;return "y"',
            'local function f() return "y" end;return "x"',
        ),
        ("return f(1)", "return 1"),
    ],
)
def test_structural_mismatches(version: str, before: str, after: str) -> None:
    original = compile_source(version, before)
    replacement = compile_source(version, after)
    result = compare_chunks(original, replacement)
    assert not result.passed and result.status == "mismatch", result


@pytest.mark.parametrize("version", ["5.1", "5.2"])
@pytest.mark.parametrize("strip", [False, True])
def test_strict_legacy_warning_without_compiler(version: str, strip: bool) -> None:
    c = compile_source(version, trusted()["legacy_excess"][1].decode(), strip)
    info = reconstruct(c)
    assert any(
        d.code == "legacy-iterator" and d.pc and d.function == "main" for d in info.diagnostics
    )
    with pytest.raises(ReconstructionError, match="legacy-iterator"):
        decompile(c, strict=True)


def test_no_execution_and_incompatible_compiler(tmp_path: Path) -> None:
    compiler = ARTIFACTS / "x86_64/5.4/luac"
    marker = tmp_path / "never-run"
    c = compile_source(
        "5.4", f'local f=io.open("{marker}", "w"); f:close(); error("should never run")'
    )
    result = reconstruct(c)
    assert verify(c, result, compiler=compiler).passed
    assert not marker.exists()
    for value in ("\x1bLua", "#!lua\n\x1bLua", "\ufeff\x1bLJ", "abc\x00xyz"):
        assert verify(c, value, compiler=compiler).status == "invalid-source"
    assert verify(c, "local = ?", compiler=compiler).status == "compiler-error"
    assert verify(c, result, compiler=ARTIFACTS / "x86_64/5.3/luac").status == "incompatible"
    assert verify(c, result, compiler=tmp_path / "absent").status == "unavailable"
    assert verify(c, result, compiler=compiler, protected=(compiler,)).status == "unavailable"
    with pytest.raises(ValueError):
        verify(c, result, timeout=float("nan"))


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ("import time; time.sleep(2)", "timeout"),
        ("raise SystemExit(3)", "compiler-error"),
        ("print('invalid output')", "invalid-output"),
    ],
)
def test_compiler_failures_are_contained(tmp_path: Path, body: str, status: str) -> None:
    program = tmp_path / "compiler"
    program.write_text(f"#!{sys.executable}\n{body}\n")
    program.chmod(0o700)
    c = compile_source("5.5", "return 1")
    result = verify(c, reconstruct(c), compiler=program, timeout=0.15 if status == "timeout" else 3)
    assert result.status == status and not result.passed


def test_verify_cli_status_and_artifact_integrity(tmp_path: Path, capsys) -> None:
    src = tmp_path / "return.luac"
    cc = ARTIFACTS / "x86_64/5.4/luac"
    src.write_bytes(execute([str(cc), "-o", "-", "-"], b"return 42")[0])
    out = tmp_path / "recovered.lua"
    trace = tmp_path / "trace.json"
    assert (
        main(
            [
                str(src),
                "--strict",
                "--verify",
                "--compiler",
                str(cc),
                "--json",
                "-o",
                str(out),
                "--source-map",
                str(trace),
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["passed"] and report["status"] == "exact" and not report["executed"]
    doc = json.loads(trace.read_text())
    assert doc["verification"]["status"] == "exact"
    assert doc["source_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    first = out.read_bytes(), trace.read_bytes()
    other = ARTIFACTS / "x86_64/5.5/luac"
    assert (
        main(
            [
                str(src),
                "--compiler",
                str(other),
                "--verify",
                "--json",
                "-o",
                str(out),
                "--source-map",
                str(trace),
            ]
        )
        == 1
    )
    assert json.loads(capsys.readouterr().out)["status"] == "incompatible"
    assert first == (out.read_bytes(), trace.read_bytes())


def test_json_report_continues_after_failure(tmp_path: Path, fixtures: Path, capsys) -> None:
    src = tmp_path / "pair"
    src.write_bytes(
        (fixtures / "chunks/ppc64-5.3-debug.luac").read_bytes()
        + (fixtures / "chunks/x86-5.4-strip.luac").read_bytes()
    )
    cc = ARTIFACTS / "x86_64/5.4/luac"
    assert main(["--verify", "--compiler", str(cc), "--json", str(src)]) == 1
    first, second = json.loads(capsys.readouterr().out)
    assert first["status"] == "incompatible" and second["passed"] and second["offset"] > 0


@pytest.mark.parametrize("version", RELEASES)
def test_keep_operators_in_separate_functions(version: str) -> None:
    source = "local function f() local x=7; return x+2 end; return x+y"
    different = "local function f() return 9 end; return x-y"
    result = compare_chunks(compile_source(version, source), compile_source(version, different))
    assert result.status == "mismatch" and "arithmetic" in result.message


@pytest.mark.parametrize("version", RELEASES)
def test_helper_relocation_does_not_hide_arithmetic_changes(version: str) -> None:
    from dataclasses import replace

    src = "local t={}; for i=1,10 do t[i]=function() return i+a end end; return t"
    compiler = ARTIFACTS / "x86_64" / version / "luac"
    c = compile_source(version, src, True)
    result = reconstruct(c)
    assert verify(c, result, compiler=compiler).passed
    assert verify(c, result.source, compiler=compiler).passed
    assert "+ a" in result.source
    altered = replace(result, source=result.source.replace("+ a", "- a"))
    assert verify(c, altered, compiler=compiler).status == "mismatch"


@pytest.mark.parametrize("kind", ["luajit-v2.0", "luajit-v2.1", "luajit-fr1"])
def test_jit_cdata_and_condition_are_part_of_verification(kind: str) -> None:
    from build_dialects import OUT

    exe = OUT / kind / "luajit"
    if not exe.exists():
        pytest.skip("Optional native LuaJIT not installed")
    command = [
        str(exe),
        "-joff",
        "-e",
        'local f=assert(loadstring(io.read("*a"),"=test"));io.write(string.dump(f,false))',
    ]
    for a, b in [(b"return 3LL", b"return 4LL"), (b"return a==true", b"return a==false")]:
        orig = load(execute(command, a)[0])
        other = load(execute(command, b)[0])
        assert compare_chunks(orig, other).status == "mismatch"


def test_configured_compiler_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    c = compile_source("5.4", "return 17")
    recovered = reconstruct(c)
    monkeypatch.setenv("LUAVIBES_COMPILER_ROOT", str(tmp_path))
    assert verify(c, recovered).status == "unavailable"
    monkeypatch.setenv("LUAVIBES_COMPILER_ROOT", str(ARTIFACTS.parent))
    assert verify(c, recovered).status == "exact"


def test_compiler_error_maps_back_to_instruction(tmp_path: Path) -> None:
    c = compile_source("5.2", "return 17")
    script = tmp_path / "reporter"
    # A test double succeeds for the known compiler probe, then reports a
    # syntax diagnostic at the generated statement. No Lua code is invoked.
    script.write_text(f"""#!{sys.executable}
import sys
data=sys.stdin.buffer.read()
if data==b'return 1\\n':
    sys.stdout.buffer.write({execute([str(ARTIFACTS / "x86_64/5.2/luac"), "-o", "-", "-"], b"return 1")[0]!r})
else:
    sys.stderr.write('stdin:1: test diagnostic')
    sys.exit(1)
""")
    script.chmod(0o700)
    result = verify(c, reconstruct(c), compiler=script)
    assert result.status == "compiler-error"
    assert result.details["origin"]["generated_line"] == 1
    assert result.details["origin"]["function"] == "main" and result.details["origin"]["pc"]


def test_auto_compiler_is_protected_from_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "compiler"
    path.write_bytes(b"unchanged")
    path.chmod(0o700)
    import importlib

    module = importlib.import_module("luavibes.verify")
    monkeypatch.setattr(module, "_programs", lambda chunk, compiler: iter([path]))
    src = tmp_path / "input"
    src.write_bytes(execute([str(ARTIFACTS / "x86_64/5.2/luac"), "-o", "-", "-"], b"return 1")[0])
    assert main([str(src), "--verify-report", str(path)]) == 1
    assert path.read_bytes() == b"unchanged"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux compiler limits")
def test_compiler_obeys_inherited_process_limits(tmp_path: Path) -> None:
    # The portable validation worker runs with a 32 MiB output limit.
    # Exercise the real compiler invocation inside an even smaller envelope.
    import resource
    import subprocess

    if not Path("/usr/bin/prlimit").is_file():
        pytest.skip("optional prlimit")
    program = tmp_path / "compile"
    program.write_text(
        f"#!{sys.executable}\nimport os,resource,sys\n"
        "assert resource.getrlimit(resource.RLIMIT_FSIZE)==(8388608,8388608)\n"
        "assert resource.getrlimit(resource.RLIMIT_CPU)==(5,5)\n"
        "assert resource.getrlimit(resource.RLIMIT_AS)==(536870912,536870912)\n"
        f"cc={str(ARTIFACTS / 'x86_64/5.4/luac')!r}\n"
        "os.execv(cc,[cc,*sys.argv[1:]])\n"
    )
    program.chmod(0o700)
    src = ARTIFACTS.parent / "tests/fixtures/chunks/x86_64-5.4-strip.luac"
    before = resource.getrlimit(resource.RLIMIT_FSIZE)
    command = [
        "/usr/bin/prlimit",
        "--cpu=5:6",
        "--as=536870912:805306368",
        "--fsize=8388608:16777216",
        "--",
        sys.executable,
        "-B",
        "-m",
        "luavibes",
        "--compiler",
        str(program),
        "--verify",
        "--json",
        str(src),
    ]
    proc = subprocess.run(command, capture_output=True, check=True, timeout=15)
    receipt = json.loads(proc.stdout)
    assert receipt["passed"] and receipt["executed"] is False
    assert before == resource.getrlimit(resource.RLIMIT_FSIZE)
