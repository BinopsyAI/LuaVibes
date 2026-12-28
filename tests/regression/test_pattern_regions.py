"""Native witnesses must cover optimized and unoptimized reference outputs."""

from __future__ import annotations

import pytest
from build_dialects import NATIVE_JIT, OUT
from build_luau import PROFILES, matches
from check_luau import compile_program
from targets import ARTIFACTS
from validate import execute

from luavibes import (
    compare_chunks,
    compiler_patterns,
    decompile,
    listing,
    load,
    load_luau,
    reconstruct,
)
from luavibes.luau import LuauChunk
from luavibes.patterns.signatures import profile


def luau(version: int, source: str, level: int = 1, *, feedback: bool = False) -> LuauChunk:
    if not matches(PROFILES[version][0]):
        pytest.skip("optional Luau compiler")
    chunk = load_luau(
        compile_program(version, source.encode(), (level, 0, 0), feedback=feedback)[0]
    )
    assert isinstance(chunk, LuauChunk)
    return chunk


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


@pytest.mark.parametrize("revision", [1, 6, 7, 14])
@pytest.mark.parametrize(
    ("level", "source", "base", "kind"),
    [
        (0, "return Account.Name", "GETGLOBAL", "dotted"),
        (1, 'return Account["Name"]', "GETIMPORT", "indexed"),
        (2, 'return Account["Name"]', "GETIMPORT", "indexed"),
    ],
)
def test_luau_key_span_includes_base_and_anchors_lookup(
    revision: int, level: int, source: str, base: str, kind: str
) -> None:
    chunk = luau(revision, source, level)
    observations = compiler_patterns(chunk)["functions"][0]["observations"]
    event = next(row for row in observations if row["kind"] == kind)
    rows = listing(chunk)["functions"][0]["instructions"]
    span = rows[event["first"] - 1 : event["last"]]
    assert [row["name"] for row in span] == [base, "AUX", "GETTABLEKS", "AUX"]
    assert event["pc"] == span[2]["pc"]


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


@pytest.mark.parametrize("version", ["5.1", "5.2", "5.3", "5.4", "5.5"])
def test_distinct_producers_and_effect_order(version: str) -> None:
    base = ARTIFACTS / "x86_64" / version
    if not (base / "luac").is_file():
        pytest.skip("optional compiler")
    cmd = [str(base / "luac"), "-s", "-o", "-", "-"]
    for source, expected in (
        ("local x,y=13,61\nreturn x*y", "retain-binding"),
        ("return Costs[ReadIndex()]", "inline-global"),
        ("function Compute(x) return Quantity*x end", "function-declaration"),
        ("local f=Lib.run\nreturn f(Value)", "retain-binding"),
        ("local name=Record.name\nreturn name=='ready'", "retain-binding"),
        ("if First()>Second() then Total=1 end", "restore-comparison"),
        ("return not (First() >= Second())", "restore-comparison"),
    ):
        chunk = load(execute(cmd, source.encode())[0])
        result = reconstruct(chunk)
        assert any(expected in d.actions for d in result.pattern_evidence), source
        rebuilt = load(execute(cmd, result.source.encode())[0])
        assert compare_chunks(chunk, rebuilt).status == "exact", result.source
    program = b"""Costs = {unit=47}
function ReadIndex()
  print("index")
  Costs = {unit=91}
  return "unit"
end
print(Costs[ReadIndex()], Costs.unit)
function First() print("first") return 0/0 end
function Second() print("second") return 3 end
if First()>Second() then print("bad") else print("good") end
"""
    result = reconstruct(load(execute(cmd, program)[0]))
    engine = [str(base / "lua"), "-"]
    assert (
        execute(engine, program)
        == execute(engine, result.source.encode())
        == (b"index\n47\t91\nfirst\nsecond\ngood\n", b"")
    )


@pytest.mark.parametrize("version", ["5.1", "5.4", "5.5"])
def test_explicit_locals_and_upvalue_reads_are_not_eager_globals(version: str) -> None:
    base = ARTIFACTS / "x86_64" / version
    if not (base / "luac").is_file():
        pytest.skip("optional compiler")
    source = b"""local t = {key=13}
local function reset() t={key=91} return 'key' end
local function test()
  local saved=t
  return saved[reset()]
end
print(test(),t.key)"""
    for flags in ([], ["-s"]):
        cmd = [str(base / "luac"), *flags, "-o", "-", "-"]
        c = load(execute(cmd, source)[0])
        result = reconstruct(c)
        assert not any(
            "inline-global" in e.actions for e in result.pattern_evidence if e.function == "main.1"
        )
        engine = [str(base / "lua"), "-"]
        assert (
            execute(engine, result.source.encode()) == execute(engine, source) == (b"13\t91\n", b"")
        )


@pytest.mark.parametrize("version", ["5.2", "5.3", "5.4", "5.5"])
def test_inferred_callee_name_cannot_shadow_global_declaration(version: str, fixtures) -> None:
    from luavibes import difference

    base = ARTIFACTS / "x86_64" / version
    if not (base / "luac").is_file():
        pytest.skip("optional compiler")
    command = [str(base / "luac"), "-s", "-o", "-", "-"]
    chunk = load(execute(command, (fixtures / "features/open_flush.lua").read_bytes())[0])
    outputs = [reconstruct(chunk, infer_names=hint) for hint in (False, True)]
    assert outputs[0].pattern_evidence == outputs[1].pattern_evidence
    programs = [load(execute(command, r.source.encode())[0]) for r in outputs]
    assert difference(*programs)["decoded_equal"]
