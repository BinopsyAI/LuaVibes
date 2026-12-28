"""Luau can thread a terminal break to another copy of the final return."""

from __future__ import annotations

import pytest
from build_luau import PROFILES, TEST_VM, matches
from check_luau import compile_program
from validate import execute

from luavibes import load_luau, reconstruct, verify
from luavibes.luau import LuauChunk, LuauPrototype
from luavibes.luau.lower import Lowerer

PROGRAM = b"""local function numeric(n, tag)
    for i=1,n do break end
    return tag
end
local function generic(t, tag)
    for k in ipairs(t) do break end
    return tag
end
local function step(n, i)
    print("step", i+1)
    if i<n then return i+1 end
end
local function custom(n, tag)
    for i in step,n,0 do break end
    return tag
end
local function finish(active, n)
    if active then
        for i=1,n do break end
    else
        print("other")
    end
end
local function visible(n, a, b)
    for i=1,n do
        print("visit", i)
        if i==2 then return a end
        if i==1 and n>2 then break end
    end
    return b
end
print(numeric(0,2),numeric(3,4),generic({},5),generic({1,2},6))
finish(true,3)
finish(false,3)
print(visible(0,7,8),visible(2,9,10),visible(3,11,12))
print(custom(0,13),custom(4,14))
for i in step,4,0 do
    if i==1 then print("skip");continue end
    print("visit", i)
    break
end
"""


@pytest.mark.parametrize("revision", range(1, 15))
def test_terminal_break_loop_targets(revision: int) -> None:
    tag = PROFILES[revision][0]
    if not matches(tag):
        pytest.skip("optional Luau compiler")
    chunk = load_luau(compile_program(revision, PROGRAM, (1, 0, 0))[0])
    result = reconstruct(chunk, annotate=True)
    assert result.source_map and len(result.source_map["lines"]) == len(result.source.splitlines())
    checked = verify(chunk, result, compiler=TEST_VM.parent / tag / "compile")
    assert checked.passed, checked


@pytest.mark.parametrize("revision", [1, 2, 14])
@pytest.mark.parametrize("settings", [(0, 0, 0), (1, 2, 0), (2, 0, 0), (2, 2, 1)])
def test_terminal_break_behavior(revision: int, settings: tuple[int, int, int]) -> None:
    if not matches(PROFILES[revision][0]) or not matches("0.751", runtime=True):
        pytest.skip("optional Luau compiler and test runtime")
    chunk = load_luau(compile_program(revision, PROGRAM, settings)[0])
    recovered = reconstruct(chunk)
    command = [str(TEST_VM / "runtime"), *map(str, settings)]
    expected = (
        b"2\t4\t5\t6\nother\nvisit\t1\nvisit\t2\nvisit\t1\n8\t9\t12\n"
        b"step\t1\nstep\t1\n13\t14\nstep\t1\nskip\nstep\t2\nvisit\t2\n"
    )
    assert (
        execute(command, PROGRAM) == execute(command, recovered.source.encode()) == (expected, b"")
    )


def test_loop_targets_require_identical_returns() -> None:
    if not matches("0.751"):
        pytest.skip("optional Luau compiler")
    source = b"""return function(a,b,k)
        if k==1 then print(a);return a
        elseif k==2 then print(a);return b
        elseif k==3 then return a,b end
        return a
    end"""
    chunk = load_luau(compile_program(14, source, (1, 0, 0))[0])
    assert isinstance(chunk, LuauChunk)
    child = chunk.main.children[0]
    assert isinstance(child, LuauPrototype)
    lowerer = Lowerer(chunk, child)
    first, other_base, other_count, same = [i.pc for i in lowerer.ops if i.name == "RETURN"]
    assert lowerer._same_loop_target(first, same)
    assert not lowerer._same_loop_target(first, other_base)
    assert not lowerer._same_loop_target(first, other_count)
    left, right = [i for i in lowerer.ops if i.name in ("CALL", "CALLFB")]
    assert left.word == right.word
    assert not lowerer._same_loop_target(left.pc, right.pc)
