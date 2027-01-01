"""LuaJIT guarded return expressions and their native materialization edges."""

from __future__ import annotations

import pytest
from build_dialects import OUT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, load, reconstruct

LENGTH = """
local pick = ...
return function(a, b)
    local n = pick(a, "x")
    return not n and true or n <= #b
end
"""

CALLBACK = """
local pick, measure = ...
return function(a, b)
    local n = pick(a, "x")
    return not n and true or n <= measure(b)
end, function(next_measure)
    measure = next_measure
end
"""

EARLY_RETURN = """
local pick, measure = ...
return function(a, b)
    local n = pick(a, "x")
    if not n then return true end
    return n <= measure(b)
end
"""

EXPLICIT_STORE = """
local pick, measure = ...
return function(a, b)
    local n = pick(a, "x")
    local result
    if not n then
        result = true
    else
        result = n <= measure(b)
    end
    return result
end
"""

METHOD = """
return function(x)
    return type(x) %s "string" %s x:match("tag") and #x == 3
end
"""


@pytest.fixture(params=["luajit-v2.0", "luajit-fr1", "luajit-v2.1"])
def compiler(request: pytest.FixtureRequest) -> Compiler:
    tag = request.param
    if not (OUT / tag / "luajit").exists():
        pytest.skip(f"optional native compiler {tag}")
    result = Compiler("luajit", tag, "strip")
    result.provenance()
    return result


def recover(compiler: Compiler, source: str, checks: str = "") -> str:
    native = compiler.dump(source)
    original = load(native)
    result = reconstruct(original, strict=True)
    assert result.generated_functions == 0
    rebuilt = compiler.dump(result.source)
    assert compare_chunks(original, load(rebuilt)).status == "exact"
    assert rebuilt == native
    if checks:
        driver = "local make = assert(loadstring(io.read('*a')))\n" + checks
        command = [*runtime(compiler)[:-1], "-e", driver]
        assert execute(command, native) == execute(command, rebuilt) == (b"", b"")
    return result.source


def test_guarded_length_comparison(compiler: Compiler) -> None:
    recovered = recover(
        compiler,
        LENGTH,
        """
local calls = 0
local fn = make(function(value, key)
    calls = calls + 1
    assert(key == "x")
    return value, "unused"
end)
assert(fn(nil, nil) == true)
assert(fn(false, false) == true)
assert(fn(0, "") == true)
assert(fn(3, "abc") == true)
assert(fn(4, "abc") == false)
assert(fn(0/0, "abc") == false)
assert(calls == 6)
""",
    )
    assert "and true) or" in recovered


def test_callback_rebind_is_seen_after_guard(compiler: Compiler) -> None:
    recovered = recover(
        compiler,
        CALLBACK,
        """
local fn, rebind
local b, events = {}, {}
local function measure(value)
    assert(value == b)
    events[#events + 1] = "measure"
    return 4, "unused"
end
local function unavailable()
    error("used the previous callback")
end
local function pick(value, key)
    assert(key == "x")
    events[#events + 1] = "pick"
    rebind(value and measure or unavailable)
    return value
end
fn, rebind = make(pick, unavailable)
assert(fn(nil, b) == true)
assert(fn(false, b) == true)
assert(fn(4, b) == true)
rebind(unavailable)
assert(fn(5, b) == false)
assert(table.concat(events, ",") == "pick,pick,pick,measure,pick,measure")
""",
    )
    assert "and true) or" in recovered


@pytest.mark.parametrize(("comparison", "operator"), [("==", "and"), ("~=", "or")])
def test_method_result_survives_shared_return(
    compiler: Compiler, comparison: str, operator: str
) -> None:
    checks = """
local kind, result, length, x
local events = {}
x = setmetatable({1, 2}, {__index = function(_, key)
    assert(key == "match")
    events[#events + 1] = "lookup"
    return function(self, pattern)
        assert(self == x and pattern == "tag")
        events[#events + 1] = "match"
        rawset(x, 3, length and 3 or nil)
        return result, "unused"
    end
end})
setfenv(make, {type = function(value)
    assert(value == x)
    events[#events + 1] = "type"
    return kind
end})
local fn = make()
local function check(expected, ...)
    assert(select("#", ...) == 1 and ... == expected)
end
local function verify(value, make_length, expected)
    events, kind, result, length = {}, "string", value, make_length
    rawset(x, 3, nil)
    check(expected, fn(x))
    assert(table.concat(events, ",") == "type,lookup,match")
end
kind = "number"
check(EARLY, fn(x))
assert(table.concat(events, ",") == "type")
verify(nil, true, nil)
verify(false, true, false)
verify("tag", true, true)
verify("tag", false, false)
"""
    recovered = recover(
        compiler,
        METHOD % (comparison, operator),
        checks.replace("EARLY", "true" if operator == "or" else "false"),
    )
    assert ':match("tag") and' in recovered
    assert "if " not in recovered


@pytest.mark.parametrize("source", [EARLY_RETURN, EXPLICIT_STORE])
def test_explicit_arms_remain_statements(compiler: Compiler, source: str) -> None:
    recovered = recover(compiler, source)
    assert "if not " in recovered
    assert "and true) or" not in recovered
