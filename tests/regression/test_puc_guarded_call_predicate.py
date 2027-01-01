"""Recover a guarded call whose argument has its own comparison join."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

NESTED = """
local guard, adapter = ...
return function(t, key)
    local row = t[key]
    if type(row) == "table" then
        guard(type(row[1]) == "number" and type(row[2] == "number"), key)
        return adapter:choose(row[1], row[2])
    else
        guard(type(row) == "number", key)
        return adapter:choose(row, row)
    end
end
"""

NESTED_CHECKS = """
local events = {}
local function record(value)
    events[#events + 1] = value
end
local function expect(trace)
    assert(table.concat(events, ",") == trace, table.concat(events, ","))
    events = {}
end
local function traced_type(value)
    local kind = type(value)
    record(kind == "boolean" and "type " .. tostring(value) or "type " .. kind)
    return kind
end
setfenv(make, setmetatable({}, {__index = function(_, key)
    assert(key == "type")
    record("lookup")
    return traced_type
end}))
local function guard(...)
    assert(select("#", ...) == 2)
    local value, key = ...
    assert(key == "row")
    record("guard " .. tostring(value))
end
local adapter = setmetatable({}, {__index = function(_, name)
    assert(name == "choose")
    record("method")
    return function(self, a, b)
        record("choose")
        return a, nil, b
    end
end})
local function row(a, b)
    local fields = {a, b}
    return setmetatable({}, {__index = function(_, key)
        record("index " .. key)
        return fields[key]
    end})
end
local run = make(guard, adapter)
local function check(a, b, ...)
    assert(select("#", ...) == 3)
    local x, missing, y = ...
    assert(a == x and missing == nil and b == y)
end
check(4, "number", run({row = row(4, "number")}, "row"))
expect("lookup,type table,lookup,index 1,type number,lookup,index 2,type true," ..
    "guard boolean,method,index 1,index 2,choose")
check(4, "other", run({row = row(4, "other")}, "row"))
expect("lookup,type table,lookup,index 1,type number,lookup,index 2,type false," ..
    "guard boolean,method,index 1,index 2,choose")
check("left", "right", run({row = row("left", "right")}, "row"))
expect("lookup,type table,lookup,index 1,type string,guard false,method,index 1,index 2,choose")
check(6, 6, run({row = 6}, "row"))
expect("lookup,type number,lookup,type number,guard true,method,choose")
"""

DISJUNCTION = """
local guard, classify, choose = ...
return function(row, key)
    return guard(key, classify(row[1]) == "ok" or choose(row[2] == "number", key), "fixed")
end
"""

DISJUNCTION_CHECKS = """
local calls = {}
local result
local function guard(...)
    assert(select("#", ...) == 3)
    local key, value, fixed = ...
    assert(key == "mark" and fixed == "fixed")
    calls[#calls + 1] = "guard"
    return value, nil, key
end
local function classify(value)
    calls[#calls + 1] = "classify"
    return value
end
local function choose(value, key)
    assert(value == false and key == "mark")
    calls[#calls + 1] = "choose"
    return result, "extra"
end
local function row(a)
    return setmetatable({}, {__index = function(_, key)
        calls[#calls + 1] = tostring(key)
        return key == 1 and a or "other"
    end})
end
local run = make(guard, classify, choose)
local function check(expected, ...)
    assert(select("#", ...) == 3)
    local value, missing, key = ...
    assert(value == expected and missing == nil and key == "mark")
end
check(true, run(row("ok"), "mark"))
assert(table.concat(calls, ",") == "1,classify,guard")
local markers = {nil, false, 0, "boolean"}
for i = 1, 4 do
    result, calls = markers[i], {}
    check(result, run(row("skip"), "mark"))
    assert(table.concat(calls, ",") == "1,classify,2,choose,guard")
end
"""

BOUND = """
local guard, kind, choose = ...
return function(row, key)
    local result = kind(row[1]) == "number" and choose(row[2] == "number", key)
    guard(result, key)
    return result
end
"""

EXPLICIT = """
local guard, kind, choose, note = ...
return function(row, key)
    local result = false
    if kind(row[1]) == "number" then
        note(key)
        result = choose(row[2] == "number", key)
    else
        result = false
    end
    guard(result, key)
    return result
end
"""

BINDING_CHECKS = """
local seen = {}
local function guard(value, key)
    assert(key == "key")
    seen[#seen + 1] = "guard " .. tostring(value)
end
local function choose(matches, key)
    assert(matches and key == "key")
    seen[#seen + 1] = "choose"
    return 0, "discarded"
end
local function note(key)
    assert(key == "key")
    seen[#seen + 1] = "note"
end
local run = make(guard, type, choose, note)
assert(run({7, "number"}, "key") == 0)
assert(run({"seven", "number"}, "key") == false)
assert(table.concat(seen, ",") == EXPECTED)
"""

RELATIONAL = """
local guard, choose = ...
return function(a, b, c, key)
    guard(a < b and choose(b <= c, key), key)
end
"""

RELATIONAL_CHECKS = """
local trace = {}
local order = {
    __lt = function(a, b)
        trace[#trace + 1] = a.n .. "<" .. b.n
        return a.n < b.n
    end,
    __le = function(a, b)
        trace[#trace + 1] = a.n .. "<=" .. b.n
        return a.n <= b.n
    end,
}
local function value(n)
    return setmetatable({n = n}, order)
end
local run = make(
    function(result, key)
        assert(key == "key")
        trace[#trace + 1] = "guard " .. tostring(result)
    end,
    function(result, key)
        assert(key == "key")
        trace[#trace + 1] = "choose " .. tostring(result)
        return result and "chosen"
    end
)
run(value(1), value(2), value(3), "key")
run(value(1), value(3), value(2), "key")
run(value(2), value(1), value(3), "key")
assert(table.concat(trace, ",") ==
    "1<2,2<=3,choose true,guard chosen,1<3,3<=2,choose false,guard false,2<1,guard false")
"""


@pytest.fixture(
    params=(("puc", "5.1.5"), ("lnum", "lnum32"), ("lnum", "lnum32-float")),
    ids=("puc51", "lnum32", "lnum32-float"),
)
def compiler(request: pytest.FixtureRequest, mode: str) -> Compiler:
    family, release = request.param
    writer = Compiler(family, release, mode)
    writer.provenance()
    return writer


@pytest.mark.parametrize("mode", ("debug", "strip"))
@pytest.mark.parametrize(
    ("source", "checks", "if_count"),
    (
        (NESTED, NESTED_CHECKS, 1),
        (DISJUNCTION, DISJUNCTION_CHECKS, 0),
        (BOUND, BINDING_CHECKS.replace("EXPECTED", '"choose,guard 0,guard false"'), 0),
        (EXPLICIT, BINDING_CHECKS.replace("EXPECTED", '"note,choose,guard 0,guard false"'), 1),
        (RELATIONAL, RELATIONAL_CHECKS, 0),
    ),
    ids=("nested-and", "tail-call-or", "local-result", "explicit-branch", "relational"),
)
def test_guarded_argument(compiler: Compiler, source: str, checks: str, if_count: int) -> None:
    original = compiler.compile(source)
    rebuilt = reconstruct(original, strict=True)
    assert grade(compiler, original, rebuilt) == "exact", rebuilt.source
    assert rebuilt.source.count("if ") == if_count
    for body in (source, rebuilt.source):
        program = f"local function make(...)\n{body}\nend\n{checks}"
        assert execute(runtime(compiler), program.encode()) == (b"", b"")
