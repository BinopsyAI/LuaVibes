"""Exercise the Luau template cache with the optimizer settings that produced the input."""

from __future__ import annotations

import pytest
from build_luau import TEST_VM, matches
from check_luau import compile_program
from validate import execute

from luavibes import load_luau, reconstruct, verify


def checked() -> None:
    if not matches("0.751") or not matches("0.751", runtime=True):
        pytest.skip("optional Luau test programs")


@pytest.mark.parametrize("mode", [(0, 0, 0), (1, 0, 0), (1, 2, 0), (2, 0, 0), (2, 2, 1)])
@pytest.mark.parametrize("value", ["tonumber('7')", "{}", "tonumber('0')/tonumber('0')", "..."])
def test_template_and_capture_identity(mode, value: str) -> None:
    checked()
    source = f"""local x={value}
local function wrap() return function() return x end end
local a,b=wrap(),wrap()
print(a==b,a()==b())"""
    c = load_luau(compile_program(14, source.encode(), mode)[0])
    command = [str(TEST_VM / "runtime"), *map(str, mode)]
    reference = execute(command, source.encode())
    assert reference[0].split()[0] == (b"true" if mode[0] and "/" not in value else b"false")
    for active in (False, True):
        result = reconstruct(c, use_patterns=active, annotate=True)
        assert result.source_map and len(result.source_map["lines"]) == len(
            result.source.splitlines()
        )
        assert reference == execute(command, result.source.encode())
        assert verify(c, result, compiler=TEST_VM.parent / "0.751" / "compile").passed


@pytest.mark.parametrize("mode", [(1, 0, 0), (2, 0, 0), (2, 2, 2)])
def test_local_and_loop_captures_are_distinct(mode) -> None:
    checked()
    source = b"""local function factory(n) return function() return n end end
local a,b=factory(7),factory(7)
local items={}
for i=1,2 do local n=i*3 items[i]=function() return n end end
print(a==b,items[1]()==items[2](),a(),b())"""
    c = load_luau(compile_program(14, source, mode)[0])
    command = [str(TEST_VM / "runtime"), *map(str, mode)]
    assert execute(command, source) == execute(command, reconstruct(c).source.encode())


@pytest.mark.parametrize(
    "params,count", [(127, 127), (128, 128), (190, 180), (200, 55), (200, 199), (200, 200)]
)
@pytest.mark.parametrize("mode", [(0, 0, 0), (1, 0, 0), (2, 2, 0)])
def test_wide_snapshot_arguments(params: int, count: int, mode) -> None:
    checked()
    names = [f"a{i}" for i in range(params)]
    src = f"return function({','.join(names)}) return function() return {','.join(names[:count])} end end"
    c = load_luau(compile_program(14, src.encode(), mode)[0])
    command = [str(TEST_VM / "runtime"), *map(str, mode)]
    # Keep the invocation separate from the source under study so that a
    # second run of the inliner cannot remove the closure being measured.
    args = ",".join("nil" if i % 5 == 2 else str(i + 1) for i in range(params))

    def run(text: str) -> bytes:
        wrapped = f"local make=(function() {text} end)() local f=make({args}) print(f())"
        return execute(command, wrapped.encode())[0]

    output = run(src)
    assert len(output.strip().split(b"\t")) == count
    for flag in (True, False):
        r = reconstruct(c, use_patterns=flag)
        compile_program(14, r.source.encode(), mode)
        assert run(r.source) == output
        assert verify(c, r, compiler=TEST_VM.parent / "0.751" / "compile").passed


@pytest.mark.parametrize("body", ["", "if not a1 then return end", "a199=a0"])
@pytest.mark.parametrize("debug", [0, 2])
def test_return_all_formals_without_an_extra_slot(body: str, debug: int) -> None:
    checked()
    names = ",".join(f"a{i}" for i in range(200))
    source = f"return function({names}) {body} return {names} end"
    c = load_luau(compile_program(14, source.encode(), (1, debug, 0))[0])
    assert (
        verify(c, reconstruct(c), compiler=TEST_VM.parent / "0.751" / "compile").status == "exact"
    )


@pytest.mark.parametrize("mode", [(0, 0, 0), (1, 0, 0), (2, 0, 0), (2, 2, 0), (2, 2, 1)])
def test_duplicate_template_cache_outlives_the_enclosing_call(mode) -> None:
    checked()
    source = b"""local x={}
local function make()
    local function wrap() return function() return x end end
    return wrap(),wrap()
end
local t={make}
local a,b=t[1]()
local c,d=t[1]()
print(a==b,a==c,c==d,a()==x)
"""
    c = load_luau(compile_program(14, source, mode)[0])
    command = [str(TEST_VM / "runtime"), *map(str, mode)]
    expected = execute(command, source)
    for flag in (True, False):
        result = reconstruct(c, use_patterns=flag)
        assert execute(command, result.source.encode()) == expected
        assert verify(c, result, compiler=TEST_VM.parent / "0.751" / "compile").passed


@pytest.mark.parametrize("mode", [(1, 0, 0), (2, 0, 0), (2, 2, 1)])
@pytest.mark.parametrize("expression", ["rec", "rec,x", "x,rec"])
def test_recursive_template_reads_its_own_instance(mode, expression: str) -> None:
    checked()
    source = f"""local x={{}}
local function make()
    local function rec() return {expression} end
    return rec
end
local a,b=make(),make()
local y,z=a()
local t,u=b()
print(a==b, a==y or a==z, b==t or b==u)
"""
    c = load_luau(compile_program(14, source.encode(), mode)[0])
    cmd = [str(TEST_VM / "runtime"), *map(str, mode)]
    expected = execute(cmd, source.encode())
    for flag in (True, False):
        r = reconstruct(c, use_patterns=flag)
        assert execute(cmd, r.source.encode()) == expected
        assert verify(c, r, compiler=TEST_VM.parent / "0.751" / "compile").passed


@pytest.mark.parametrize("mode", [(0, 0, 0), (1, 0, 0), (1, 2, 0), (2, 0, 0), (2, 2, 1)])
@pytest.mark.parametrize("assignment", ["x=x", "if false then x={} end"])
def test_elided_write_still_requires_a_mutable_reference(mode, assignment: str) -> None:
    checked()
    text = f"""local x={{}}
local function make() return function() return x end end
local a=make()
{assignment}
local b=make()
print(a==b,a()==b())"""
    cmd = [str(TEST_VM / "runtime"), *map(str, mode)]
    c = load_luau(compile_program(14, text.encode(), mode)[0])
    expected = execute(cmd, text.encode())
    assert expected == (b"false\ttrue\n", b"")
    for flag in (True, False):
        r = reconstruct(c, use_patterns=flag)
        assert execute(cmd, r.source.encode()) == expected
        assert verify(c, r, compiler=TEST_VM.parent / "0.751" / "compile").passed
