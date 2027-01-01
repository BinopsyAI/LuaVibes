"""Recover LuaJIT choices whose literal edge enters the enclosing arm's jump."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

ELSEIF = """
local fallback = ...
return function(tag, active, alt)
    local result
    if tag == "a" then
        result = active == true and "yes" or fallback(active or alt)
    elseif tag == "b" then
        result = "no"
    end
    return result
end
"""

ELSEIF_CHECKS = """
local wanted, output, calls = nil, nil, 0
local function fallback(...)
    assert(select("#", ...) == 1 and (...) == wanted)
    calls = calls + 1
    return output, "extra"
end
local run = make(fallback)
local function check(expected, ...)
    assert(select("#", ...) == 1 and (...) == expected)
end
check("yes", run("a", true, "never"))
check("no", run("b", false, "never"))
check(nil, run("unknown", false, "never"))
assert(calls == 0)
wanted, output = 7, false
check(false, run("a", false, 7))
wanted, output = 0, nil
check(nil, run("a", 0, 7))
wanted, output = "", 0
check(0, run("a", "", "never"))
assert(calls == 3)
"""

EXPLICIT = ELSEIF.replace(
    'result = active == true and "yes" or fallback(active or alt)',
    """
if active == true then
    result = "yes"
else
    result = fallback(active or alt)
end
""",
)

DECLARED = """
local fallback, probe = ...
return function(tag, active, alt)
    local result = false
    if tag == "a" then
        result = probe(active) and 0 or fallback(active or alt)
    else
        result = "other"
    end
    return result
end
"""

DECLARED_CHECKS = """
local trace = {}
local function fallback(value)
    assert(value == 6)
    trace[#trace + 1] = "fallback"
    return "fallback"
end
local function probe(value)
    trace[#trace + 1] = "probe " .. tostring(value)
    return value
end
local run = make(fallback, probe)
assert(run("a", 0, 7) == 0)
assert(run("a", false, 6) == "fallback")
assert(run("b", false, 6) == "other")
assert(table.concat(trace, ",") == "probe 0,probe false,fallback")
"""

NESTED = """
local first, second = ...
return function(tag, active, alt)
    local result
    if tag == "a" then
        result = active and "yes" or (first(alt) or second(active))
    else
        result = "other"
    end
    return result
end
"""

NESTED_CHECKS = """
local trace, chosen = {}, 0
local function first(value)
    assert(value == "alt")
    trace[#trace + 1] = "first"
    return chosen, "extra"
end
local function second(value)
    trace[#trace + 1] = "second " .. tostring(value)
    return value
end
local function check(expected, ...)
    assert(select("#", ...) == 1 and (...) == expected)
end
local run = make(first, second)
check("yes", run("a", true, "alt"))
check(0, run("a", nil, "alt"))
chosen = false
check(false, run("a", false, "alt"))
chosen = nil
check(nil, run("a", nil, "alt"))
check("other", run("b", nil, "alt"))
assert(table.concat(trace, ",") == "first,first,second false,first,second nil")
"""

ARGUMENT = """
local convert, fallback = ...
return function(tag, active, alt)
    local result
    if tag == "a" then
        result = active == true and "yes" or fallback(convert(active and alt), alt)
    elseif tag == "b" then
        result = "no"
    end
    return result
end
"""

ARGUMENT_CHECKS = """
local trace = {}
local function convert(...)
    assert(select("#", ...) == 1)
    trace[#trace + 1] = "convert " .. tostring((...))
    return ..., "discard"
end
local function fallback(...)
    assert(select("#", ...) == 2)
    local value, label = ...
    assert(label == "alt")
    trace[#trace + 1] = "fallback " .. tostring(value)
    return value, "extra"
end
local run = make(convert, fallback)
assert(run("a", false, "alt") == false)
assert(run("a", 0, "alt") == "alt")
assert(run("a", true, "alt") == "yes")
assert(run("b", true, "alt") == "no")
assert(table.concat(trace, ",") == "convert false,fallback false,convert alt,fallback alt")
"""

CAPTURED = """
local first, second, observe = ...
return function(tag, active, alt)
    local result = "old"
    local function read() return result end
    local function set(value) result = value end
    if tag == "a" then
        result = active and "yes" or first(read, set, alt) or second(read, active)
    elseif tag == "b" then
        result = "no"
    end
    observe(read)
    return result
end
"""

CAPTURED_CHECKS = """
local trace, readers = {}, {}
local function first(read, set, alt)
    assert(read() == "old" and alt == "alt")
    trace[#trace + 1] = "first"
    set("pending")
    return false
end
local function second(read, active)
    assert(read() == "pending" and active == false)
    trace[#trace + 1] = "second"
    return 0, "extra"
end
local function observe(read)
    trace[#trace + 1] = tostring(read())
    readers[#readers + 1] = read
end
local run = make(first, second, observe)
assert(run("a", false, "alt") == 0)
assert(run("a", true, "alt") == "yes")
assert(run("b", false, "alt") == "no")
assert(table.concat(trace, ",") == "first,second,0,yes,no")
assert(readers[1]() == 0 and readers[2]() == "yes" and readers[3]() == "no")
"""


@pytest.fixture(params=("luajit-fr1", "luajit-v2.1", "luajit-v2.0"))
def compiler(request: pytest.FixtureRequest, mode: str) -> Compiler:
    writer = Compiler("luajit", request.param, mode)
    writer.provenance()
    return writer


@pytest.mark.parametrize("mode", ("debug", "strip"))
@pytest.mark.parametrize(
    ("source", "checks"),
    (
        (ELSEIF, ELSEIF_CHECKS),
        (EXPLICIT, ELSEIF_CHECKS),
        (DECLARED, DECLARED_CHECKS),
        (NESTED, NESTED_CHECKS),
        (ARGUMENT, ARGUMENT_CHECKS),
        (CAPTURED, CAPTURED_CHECKS),
    ),
    ids=(
        "elseif",
        "explicit-branch",
        "initialized-local",
        "nested-fallback",
        "nested-argument",
        "captured-result",
    ),
)
def test_threaded_choice(compiler: Compiler, source: str, checks: str) -> None:
    original = compiler.compile(source)
    rebuilt = reconstruct(original, strict=True)
    assert grade(compiler, original, rebuilt) == "exact", rebuilt.source
    if source == EXPLICIT:
        assert "\n    if " in rebuilt.source
    else:
        assert "\n    if " not in rebuilt.source
        assert " and " in rebuilt.source and " or " in rebuilt.source
    for text in (source, rebuilt.source):
        program = f"local function make(...)\n{text}\nend\n{checks}"
        assert execute(runtime(compiler), program.encode()) == (b"", b"")
