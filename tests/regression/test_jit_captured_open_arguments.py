"""LuaJIT snapshots fixed operands before an expanding return call."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

SOURCE = """
return function(object, key)
    local ok, message = object.source:fetch(key)
    if not ok then return false, message end
    if #object.group.parts > 0 then return true end
    do
        local prior = 10
        object:hold(function(value)
            if value then key = value end
            prior = prior + 1
            return prior
        end)
    end
    local state
    object:visit(object.item, function(value) state = value end)
    if state then
        PREFIX
        return RESULTS
    end
    return true
end
"""

CHECKS = """
local run = make()
local saved_key, saved_state
local trace = {}
local new_state = setmetatable({}, {
    __index = function(_, field)
        trace[#trace + 1] = field
        if field == "left" then
            saved_key("late")
            return false
        end
        assert(field == "right-key")
        return 7
    end
})
local initial_state = {}
local expected_key
local expected_results
local object = {source = {}, group = {parts = {}}, item = {}}
local fetch_ok, visit_value, return_mode = true, initial_state, 1
function object.source:fetch(key)
    assert(self == object.source and key == "initial")
    return fetch_ok, "error"
end
function object:hold(update)
    saved_key = update
    assert(saved_key() == 11)
end
function object:visit(item, update)
    assert(item == object.item)
    saved_state = update
    update(visit_value)
end
lib = setmetatable({}, {
    __index = function(_, field)
        assert(field == "make")
        trace[#trace + 1] = "lookup"
        saved_key("middle")
        saved_state(new_state)
        return function(...)
            local tag, key, choice = ...
            assert(select("#", ...) == 3 and tag == "tag")
            assert(key == expected_key and choice == 7)
            trace[#trace + 1] = "call"
            if return_mode == 1 then return nil, "extra", nil end
            if return_mode == 2 then return end
            return false
        end
    end
})
local function check(...)
    assert(select("#", ...) == expected_results)
    assert((...) == EXPECTED_PREFIX)
    if return_mode == 1 then
        local _, second, third, fourth = ...
        assert(second == nil and third == "extra" and fourth == nil)
    elseif return_mode == 3 then
        assert(select(2, ...) == false)
    end
    assert(table.concat(trace, ",") == "lookup,left,right-key,call")
    assert(saved_key() == 14)
    trace = {}
end
expected_key = "middle"
expected_results = 4
check(run(object, "initial"))
return_mode, expected_results = 2, 1
check(run(object, "initial"))
return_mode, expected_results = 3, 2
check(run(object, "initial"))
visit_value = nil
assert(select("#", run(object, "initial")) == 1 and run(object, "initial") == true)
object.group.parts = {1}
assert(select("#", run(object, "initial")) == 1 and run(object, "initial") == true)
fetch_ok = false
local ok, message = run(object, "initial")
assert(ok == false and message == "error")
assert(#trace == 0)
"""


@pytest.fixture(params=("luajit-v2.1", "luajit-fr1", "luajit-2024-01-fr2", "luajit-v2.0"))
def writer(request: pytest.FixtureRequest, mode: str) -> Compiler:
    compiler = Compiler("luajit", request.param, mode)
    try:
        compiler.provenance()
    except FileNotFoundError:
        pytest.skip("optional pinned LuaJIT writer unavailable")
    return compiler


@pytest.mark.parametrize("mode", ("strip", "debug"))
@pytest.mark.parametrize(
    ("prefix", "result", "expected_key", "expected_prefix"),
    (
        ("", "false, lib.make('tag', key, state.left or state['right-key'])", "middle", "false"),
        (
            "",
            "state, lib.make('tag', key, state.left or state['right-key'])",
            "middle",
            "initial_state",
        ),
        (
            "local saved = key",
            "false, lib.make('tag', saved, state.left or state['right-key'])",
            "initial",
            "false",
        ),
    ),
    ids=("captured-argument", "captured-result", "separate-snapshot"),
)
def test_open_return_keeps_captured_copies_in_order(
    writer: Compiler, prefix: str, result: str, expected_key: str, expected_prefix: str
) -> None:
    source = SOURCE.replace("PREFIX", prefix).replace("RESULTS", result)
    original = writer.compile(source)
    rebuilt = reconstruct(original, strict=True, use_patterns=False)
    assert grade(writer, original, rebuilt) == "exact", rebuilt.source
    checks = CHECKS.replace("EXPECTED_PREFIX", expected_prefix).replace(
        'expected_key = "middle"', f'expected_key = "{expected_key}"'
    )
    for text in (source, rebuilt.source):
        program = f"local function make()\n{text}\nend\n{checks}"
        assert execute(runtime(writer), program.encode()) == (b"", b"")
