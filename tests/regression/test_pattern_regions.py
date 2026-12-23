"""Native witnesses must cover optimized and unoptimized reference outputs."""

from __future__ import annotations

import pytest
from build_dialects import NATIVE_JIT, OUT
from build_luau import PROFILES, matches
from check_luau import compile_program
from targets import ARTIFACTS
from validate import execute

from luadec import compare_chunks, compiler_patterns, decompile, load, load_luau, reconstruct
from luadec.luau import LuauChunk
from luadec.patterns.signatures import profile


def luau(version: int, source: str, level: int = 1, *, feedback: bool = False) -> LuauChunk:
    if not matches(PROFILES[version][0]):
        pytest.skip("optional Luau compiler")
    return load_luau(compile_program(version, source.encode(), (level, 0, 0), feedback=feedback)[0])


@pytest.mark.parametrize("version", [1, 6, 7, 14])
@pytest.mark.parametrize("level", [0, 1, 2])
def test_explicit_string_key_and_imported_member(version: int, level: int) -> None:
    c = luau(version, 'return Ledger["amount"]', level)
    result = reconstruct(c)
    assert result.source == 'return Ledger["amount"]'
    assert bool(result.pattern_evidence) == (result.source != decompile(c, use_patterns=False))
    assert compare_chunks(c, luau(version, result.source, level)).status == "exact"
    field = luau(version, "return Ledger.amount", level)
    assert decompile(field) == "return Ledger.amount"
    for k in ("short word", "end", "field-name"):
        invalid = luau(version, f'return Ledger["{k}"]', level)
        assert not reconstruct(invalid).pattern_evidence


@pytest.mark.parametrize("revision", [11, 12, 13, 14])
def test_inner_feedback_site(revision: int) -> None:
    c = luau(revision, "return function() return (Read()) end", feedback=revision in (12, 13))
    rows = compiler_patterns(c)["functions"][1]["observations"]
    op = next(row for row in rows if row["kind"] == "one-call")
    assert "CALLFB" in op["signature"] and op["pc"] + 1 == op["last"]


@pytest.mark.parametrize(
    "expr", ["math.abs(...)", "math.min(Lo,Hi)", "math.max(Lo,17)", "math.abs(Delta)"]
)
def test_fastpaths_selected(expr: str) -> None:
    rows = compiler_patterns(luau(14, "return " + expr))["functions"][0]["observations"]
    assert any(row["kind"] == "builtin" for row in rows)


@pytest.mark.parametrize("kind", NATIVE_JIT)
@pytest.mark.parametrize(
    ("source", "key"),
    [
        ("return Fetch(Go())", "tail/CALLMT"),
        ("return Q,Fetch(Go())", "call/CALLM.0"),
        ("return Q,(Fetch(Go()))", "call/CALLM.2"),
    ],
)
def test_variable_call_results(kind: str, source: str, key: str) -> None:
    exe = OUT / kind / "luajit"
    if not exe.is_file():
        pytest.skip("optional LuaJIT compiler")
    driver = 'local f=assert(loadstring(io.read("*a")));io.write(string.dump(f,true))'
    c = load(execute([str(exe), "-joff", "-e", driver], source.encode())[0])
    assert profile(c).startswith("LuaJIT")
    rows = compiler_patterns(c)["functions"][0]["observations"]
    assert any(row["signature"] == key for row in rows)


@pytest.mark.parametrize("version", ["5.4", "5.5"])
@pytest.mark.parametrize(
    ("operator", "tag"),
    [("<<", "left-shift"), (">>", "right-shift"), ("-", "subtraction"), ("+", "addition")],
)
def test_zero_immediates(version: str, operator: str, tag: str) -> None:
    exe = ARTIFACTS / "x86_64" / version / "luac"
    if not exe.is_file():
        pytest.skip("optional compiler")
    c = load(execute([str(exe), "-s", "-o", "-", "-"], f"return Word {operator} 0".encode())[0])
    rows = compiler_patterns(c)["functions"][0]["observations"]
    assert len(rows) == 1 and rows[0]["kind"] == tag
