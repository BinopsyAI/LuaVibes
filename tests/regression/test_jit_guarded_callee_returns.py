"""LuaJIT negated guards with lazily evaluated call results."""

from __future__ import annotations

import pytest
from build_dialects import OUT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, load, reconstruct

RHS = """lib.check(a:make(a.x, a.item, "x") or {}, b["y-1"])"""

CHECKS = """
local item, method_result, result
local key, first, second = {}, {}, {}
local events = {}
local a = setmetatable({x = first}, {__index = function(self, field)
    events[#events + 1] = field
    if field == "item" then return item end
    assert(field == "make")
    return function(receiver, value, repeated, extra)
        events[#events + 1] = "method"
        assert(receiver == self and value == first and repeated == item and extra == "x")
        return method_result, "unused method result"
    end
end})
local b = setmetatable({}, {__index = function(_, field)
    events[#events + 1] = field
    assert(field == "y-1")
    return second
end})
local lib = setmetatable({}, {__index = function(_, field)
    events[#events + 1] = field
    assert(field == "check")
    return function(...)
        events[#events + 1] = "call"
        local arg, other = ...
        assert(select("#", ...) == 2 and other == second)
        if method_result then
            assert(arg == method_result)
        else
            assert(type(arg) == "table" and next(arg) == nil)
        end
        return result, "unused call result"
    end
end})
local fn = make(lib)
local function expect(wanted, count, ...)
    assert(select("#", ...) == count and ... == wanted)
end
local function verify(input, call, wanted, count)
    item, events = input, {}
    expect(wanted, count, fn(a, b))
    local wanted_events = call and "item,check,make,item,method,y-1,call" or "item"
    assert(table.concat(events, ",") == wanted_events)
end
"""


@pytest.fixture(
    params=[
        "luajit-v2.0",
        "luajit-2.0-2024-01-fr1",
        "luajit-fr1",
        "luajit-2024-01-fr1",
        "luajit-v2.1",
    ]
)
def compiler(request: pytest.FixtureRequest) -> Compiler:
    tag = request.param
    if not (OUT / tag / "luajit").exists():
        pytest.skip(f"optional native compiler {tag}")
    compiler = Compiler("luajit", tag, "strip")
    compiler.provenance()
    return compiler


def recover(compiler: Compiler, body: str, checks: str) -> str:
    source = f"local lib = ...\nreturn function(a, b)\n    {body}\nend\n"
    native = compiler.dump(source)
    original = load(native)
    result = reconstruct(original, strict=True)
    assert result.generated_functions == 0
    rebuilt = compiler.dump(result.source)
    assert compare_chunks(original, load(rebuilt)).status == "exact"
    assert rebuilt == native
    driver = 'local make = assert(loadstring(io.read("*a")))\n' + checks
    command = [*runtime(compiler)[:-1], "-e", driver]
    assert execute(command, native) == (b"", b"")
    assert execute(command, result.source.encode()) == (b"", b"")
    return result.source


@pytest.mark.parametrize(
    ("guard", "skip_input", "run_input", "skipped"),
    [
        ("not a.item or", "false", "key", "true"),
        ("not not a.item or", "key", "false", "true"),
        ("not not not a.item or", "false", "key", "true"),
        ("not a.item and", "key", "false", "false"),
        ("not not a.item and", "false", "key", "false"),
    ],
)
def test_negated_predicate_returns_the_call_value(
    compiler: Compiler, guard: str, skip_input: str, run_input: str, skipped: str
) -> None:
    checks = (
        CHECKS
        + f"""
verify({skip_input}, false, {skipped}, 1)
method_result, result = nil, nil
verify({run_input}, true, nil, 1)
method_result, result = false, false
verify({run_input}, true, false, 1)
method_result, result = {{}}, key
verify({run_input}, true, key, 1)
method_result, result = 0, 0
verify({run_input}, true, 0, 1)
"""
    )
    recovered = recover(compiler, f"return {guard} {RHS}", checks)
    operator = guard.rsplit(" ", 1)[1]
    assert f"return ({'not ' * guard.count('not')}arg1.item) {operator}" in recovered
    assert "if false then" not in recovered


def test_open_call_argument_keeps_its_full_result_window(compiler: Compiler) -> None:
    recovered = recover(
        compiler,
        """return not a.item or lib.check(a:make(a.x, a.item, "x") or {}, lib.args(b))""",
        """
local calls, x, y = 0, {}, {}
local fn = make({
    args = function(b) assert(b == y); return nil, y end,
    check = function(...)
        local first, missing, last = ...
        assert(select("#", ...) == 3 and first == x and missing == nil and last == y)
        calls = calls + 1
        return last, first
    end,
})
local function verify(expected, ...)
    assert(select("#", ...) == 1 and ... == expected)
end
verify(true, fn({}, y))
verify(y, fn({item = x, make = function() return x, y end}, y))
assert(calls == 1)
""",
    )
    assert "or r0.check(" in recovered
    assert "r0.args(arg2))" in recovered


@pytest.mark.parametrize(
    ("body", "result_count"),
    [
        (f"if not a.item then return true end\n    return {RHS}", 2),
        (
            f"local result\n    if a.item then result = {RHS} else result = true end\n"
            "    return result",
            1,
        ),
    ],
)
def test_explicit_statement_guard_stays_a_guard(
    compiler: Compiler, body: str, result_count: int
) -> None:
    recovered = recover(
        compiler,
        body,
        CHECKS
        + f"""
verify(nil, false, true, 1)
verify(false, false, true, 1)
verify(key, true, nil, {result_count})
method_result, result = key, false
verify(key, true, false, {result_count})
method_result, result = false, key
verify(key, true, key, {result_count})
""",
    )
    assert "if " in recovered
    assert "if false then" not in recovered
