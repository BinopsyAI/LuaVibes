"""Luau-only lowering regressions. The VM receives local generated source, never user data."""

from __future__ import annotations

import pytest
from build_luau import PROFILES, TEST_VM, matches
from check_luau import compile_program, examples
from check_luau_behavior import PROGRAMS
from validate import execute

from luavibes import load_luau, reconstruct, verify


@pytest.mark.parametrize("version", range(1, 15))
def test_luau_optimized_closure_and_maps(version: int) -> None:
    if not matches(PROFILES[version][0]):
        pytest.skip("optional Luau compiler not built")
    data, _ = compile_program(version, examples(version)["nested"], (2, 2, 1))
    c = load_luau(data)
    r = reconstruct(c, annotate=True)
    assert r.source_map
    protos = dict(c.main.walk())
    for row in r.source_map["lines"]:
        p = protos[row["function"]]
        if row["pc"] is not None:
            assert row["offset"] == p.code_offset + 4 * (row["pc"] - 1)
    assert verify(c, r, compiler=TEST_VM.parent / PROFILES[version][0] / "compile").passed


@pytest.mark.parametrize(
    "program",
    [
        "shadow",
        "cells",
        "inline",
        "captures",
        "pcall",
        "condition",
        "library",
        "recursive",
        "numeric_alias",
        "inlined_alias",
        "outer_alias",
        "recursive_slot",
        "recursive_loop",
        "method_vararg",
        "method_open",
        "method_order",
        "open",
        "state",
        "wide",
    ],
)
@pytest.mark.parametrize("settings", [(0, 0, 0), (1, 0, 0), (1, 2, 0), (2, 2, 0), (2, 2, 1)])
def test_luau_behavior(program: str, settings: tuple[int, int, int]) -> None:
    if not matches("0.751") or not matches("0.751", runtime=True):
        pytest.skip("optional Luau tests not built")
    s = PROGRAMS[program].encode()
    c = load_luau(compile_program(14, s, settings)[0])
    r = reconstruct(c, annotate=True)
    assert r.source_map and len(r.source_map["lines"]) == len(r.source.splitlines())
    assert execute([str(TEST_VM / "runtime")], s) == execute(
        [str(TEST_VM / "runtime")], r.source.encode()
    )


def test_protected_call_register_effects() -> None:
    from luavibes import calls, listing

    if not matches("0.751"):
        pytest.skip("optional Luau compiler")
    c = load_luau(compile_program(14, b"local f,x=...;return pcall(f,x)", (1, 2, 0))[0])
    rows = listing(c)["functions"][0]["instructions"]
    fast = next(op for op in rows if op["name"] == "FASTPCALL")
    assert fast["reads"] == (3, 4) and fast["writes"] == (2, 3, 4)
    assert fast["fallback_pc"] == 8
    site = calls(c)["functions"][0]["sites"][0]
    assert site["kind"] == "protected" and site["register"] == 3


def test_vector_table_initializer() -> None:
    if not matches("0.751") or not matches("0.751", runtime=True):
        pytest.skip("optional Luau tests not built")
    s = b'local t={x=vector.create(2,3,4), y=3, z=tonumber("11")}; print(t.x.z,t.y,t.z)'
    c = load_luau(compile_program(14, s, (2, 2, 0))[0])
    r = reconstruct(c)
    assert "vector.create" in r.source
    assert execute([str(TEST_VM / "runtime")], s) == execute(
        [str(TEST_VM / "runtime")], r.source.encode()
    )


def test_shared_native_selection() -> None:
    from luavibes import difference, functions, lifetimes
    from luavibes.analysis import dump_ssa

    if not matches("0.751"):
        pytest.skip("optional Luau compiler")
    s = b"""local function make(n)
    return function(t) local x=t.foo; return x+n+x end
end
local function use(o) return make(o) end
return use"""
    c = load_luau(compile_program(14, s, (2, 0, 0))[0])
    for selector in (None, "#2", "main.1"):
        r = reconstruct(c, function=selector, annotate=True, infer_names=True)
        assert r.source_map
        original = {f["path"] for f in functions(c, function=selector)["functions"]}
        assert "main.0.0" in original and "main.1" in original
        assert {line["function"] for line in r.source_map["lines"]} == original
        assert {f["path"] for f in r.source_map["functions"]} == original
        assert [h.function for h in r.inferred_names] == ["main.0.0"]
        assert difference(c, c, function=selector)["decoded_equal"]
        ssa = dump_ssa(c, function=selector)
        assert "main.1.0" not in ssa and ssa.count("function main.0.0 (") == 1
        assert {
            f["path"] for f in lifetimes(c, function=selector, ssa=True)["functions"]
        } == original


def test_detached_function_analysis() -> None:
    from luavibes import lifetimes
    from luavibes.analysis import dump_ssa

    if not matches("0.751"):
        pytest.skip("optional Luau compiler")
    s = b"if false then local function f(x) return x+1 end;print(f(2)) end;print(1)"
    c = load_luau(compile_program(14, s, (2, 0, 0))[0])
    assert "function proto0 (" in dump_ssa(c)
    assert dump_ssa(c, function="#0") == dump_ssa(c, function="proto0")
    detached = lifetimes(c, function="#0", ssa=True)["functions"][0]
    assert detached["path"] == "proto0" and detached["blocks"] and detached["values"]
    r = reconstruct(c, function="proto0", annotate=True)
    assert r.source_map and {row["function"] for row in r.source_map["lines"]} == {"proto0"}


@pytest.mark.parametrize("call", ['("abcd"):sub(f())', "math.max(f())"])
@pytest.mark.parametrize("settings", [(1, 2, 0), (2, 0, 0)])
def test_delayed_lookup_with_large_constant_index(
    call: str, settings: tuple[int, int, int]
) -> None:
    if not matches("0.751") or not matches("0.751", runtime=True):
        pytest.skip("optional Luau tests not built")
    constants = ",".join(f'"v{i}"' for i in range(260))
    s = f"local t={{{constants}}};print(t[260]);local function f() return 2,3 end;print({call})"
    c = load_luau(compile_program(14, s.encode(), settings)[0])
    r = reconstruct(c, annotate=True)
    assert execute([str(TEST_VM / "runtime")], s.encode()) == execute(
        [str(TEST_VM / "runtime")], r.source.encode()
    )


def test_repeated_lexical_sites_share_native_id() -> None:
    from dataclasses import replace

    if not matches("0.751"):
        pytest.skip("optional Luau compiler")
    s = b"""local function make(n) return function() return n end end
print(make(1)(),make(2)())
local function after(a,b) print(a,b) end
return after"""
    c = load_luau(compile_program(14, s, (2, 2, 0))[0])
    r = reconstruct(c, annotate=True)
    assert r.source_map
    paths = {key for key, _ in c.main.walk()}
    assert {line["function"] for line in r.source_map["lines"]} == paths
    compiler = TEST_VM.parent / PROFILES[14][0] / "compile"
    result = verify(c, r, compiler=compiler)
    assert result.passed, result
    # Only make's immutable parameter can be captured directly. The two
    # inlined creation sites still need distinct snapshots of reused slots.
    assert result.details["expected_helpers"] == 2
    assert [(e.function, e.actions) for e in r.pattern_evidence] == [
        ("main.0", ("immutable-capture",))
    ]
    baseline = reconstruct(c, annotate=True, use_patterns=False)
    unassisted = verify(c, baseline.source, compiler=compiler)
    assert unassisted.passed and unassisted.details["expected_helpers"] == 3
    assert all(e["function"] in paths for e in result.details["examples"])
    extra = replace(
        r, source="local function extra(x) return x+2 end\nprint(extra(4))\n" + r.source
    )
    assert not verify(c, extra, compiler=compiler).passed


@pytest.mark.parametrize("version", [1, 2, 14])
@pytest.mark.parametrize("annotate,hints", [(False, False), (True, True)])
def test_text_verification_restores_the_selected_pattern_mode(
    version: int, annotate: bool, hints: bool
) -> None:
    if not matches(PROFILES[version][0]):
        pytest.skip("optional Luau compiler")
    source = b"local n=Value\nreturn function(v) return n+v end"
    c = load_luau(compile_program(version, source, (1, 0, 0))[0])
    compiler = TEST_VM.parent / PROFILES[version][0] / "compile"
    for enabled in (False, True):
        r = reconstruct(c, annotate=annotate, infer_names=hints, use_patterns=enabled)
        assert r.generated_functions == int(not enabled)
        direct = verify(c, r, compiler=compiler)
        plain = verify(c, r.source + "\n", compiler=compiler)
        assert plain.passed and plain.status == direct.status
        assert plain.details == direct.details
        assert plain.details.get("expected_helpers", 0) == r.generated_functions


@pytest.mark.parametrize("settings", [(2, 0, 0), (2, 2, 0), (2, 2, 1)])
@pytest.mark.parametrize("branch", [False, True])
def test_duplicate_closure_constant_preserves_identity(settings, branch: bool) -> None:
    if not matches("0.751") or not matches("0.751", runtime=True):
        pytest.skip("optional Luau tests not built")
    s = b"local function wrap() return function() return 1 end end\n"
    if branch:
        s += b"local a,b\nif SomeFlag then a=wrap() else a=wrap() end b=wrap()\n"
    else:
        s += b"local a,b=wrap(),wrap()\n"
    s += b"print(a==b, a(), b())"
    c = load_luau(compile_program(14, s, settings)[0])
    r = reconstruct(c)
    assert r.source_map and len(r.source_map["lines"]) == len(r.source.splitlines())
    command = [str(TEST_VM / "runtime")]
    assert execute(command, s) == execute(command, r.source.encode()) == (b"true\t1\t1\n", b"")
    assert verify(c, r, compiler=TEST_VM.parent / "0.751" / "compile").passed


@pytest.mark.parametrize("version", [12, 13])
@pytest.mark.parametrize("feedback", [False, True])
@pytest.mark.parametrize("source", [b"return 17", b"return function() return (F()) end"])
def test_optional_feedback_verification(version: int, feedback: bool, source: bytes) -> None:
    tag = PROFILES[version][0]
    if not matches(tag):
        pytest.skip("optional Luau compiler")
    c = load_luau(compile_program(version, source, (1, 0, 0), feedback=feedback)[0])
    check = verify(c, reconstruct(c), compiler=TEST_VM.parent / tag / "compile", prefer_exact=True)
    assert check.status == "exact" and check.details["call_feedback"] == feedback


@pytest.mark.parametrize("version", [1, 2])
def test_detached_prototype_can_mask_a_generated_helper(version: int) -> None:
    if not matches(PROFILES[version][0]):
        pytest.skip("optional Luau compiler")
    source = b"if false then print(function() end) end\nlocal n=Value()\nreturn function(v) return n+v end"
    c = load_luau(compile_program(version, source, (1, 0, 0))[0])
    compiler = TEST_VM.parent / PROFILES[version][0] / "compile"
    r = reconstruct(c, use_patterns=False)
    assert r.generated_functions == 1
    tracked = verify(c, r, compiler=compiler)
    plain = verify(c, r.source, compiler=compiler)
    assert plain.passed and plain.details == tracked.details
    assert not verify(c, r.source.replace(" + ", " - "), compiler=compiler).passed


def test_matching_luau_class_text_can_be_checked_without_source_recovery() -> None:
    if not matches(PROFILES[10][0]):
        pytest.skip("optional Luau compiler")
    source = examples(10)["class"]
    c = load_luau(compile_program(10, source, (1, 0, 0))[0])
    check = verify(c, source.decode(), compiler=TEST_VM.parent / PROFILES[10][0] / "compile")
    assert check.status == "exact"


@pytest.mark.parametrize("optimization", [0, 1, 2])
@pytest.mark.parametrize("coverage", [0, 1, 2])
def test_verification_can_recover_coverage_settings(optimization: int, coverage: int) -> None:
    if not matches("0.751"):
        pytest.skip("optional Luau compiler")
    src = b"local function f(x,y) if x and y then return x+y else return 31 end end; print(f(1,3),f(1,nil))"
    c = load_luau(compile_program(14, src, (optimization, 0, coverage))[0])
    v = verify(c, src.decode(), compiler=TEST_VM.parent / "0.751" / "compile", prefer_exact=True)
    assert v.status == "exact" and v.details["coverage"] == coverage


@pytest.mark.parametrize("settings", [(0, 0, 0), (1, 0, 2), (2, 0, 1)])
def test_class_can_retry_exact_when_normalization_is_unavailable(settings) -> None:
    tag = PROFILES[10][0]
    if not matches(tag):
        pytest.skip("optional Luau class compiler")
    text = "class Meter\n public value\n function read(self) return self.value end\nend\nlocal t=Meter{value=7}\nprint(t:read())"
    c = load_luau(compile_program(10, text.encode(), settings)[0])
    assert verify(c, text, compiler=TEST_VM.parent / tag / "compile").status == "exact"
    assert not verify(
        c, text.replace("value=7", "value=8"), compiler=TEST_VM.parent / tag / "compile"
    ).passed


@pytest.mark.parametrize("version", [7, 14])
@pytest.mark.parametrize("optimization", [1, 2])
@pytest.mark.parametrize("guard", ["A and false", "A or true", "A and nil", "A or 17"])
def test_boolean_materialization_before_guard(version: int, optimization: int, guard: str) -> None:
    from luavibes import compare_chunks

    if not matches(PROFILES[version][0]):
        pytest.skip("optional Luau compiler")
    src = f"local z = {guard}\nif z then return 1 end"
    settings = (optimization, 0, 0)
    c = load_luau(compile_program(version, src.encode(), settings)[0])
    r = reconstruct(c)
    b = load_luau(compile_program(version, r.source.encode(), settings)[0])
    check = compare_chunks(c, b)
    assert check.passed, (r.source, check)
