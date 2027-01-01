"""LuaJIT open returns whose final string method has a short-circuit argument."""

from itertools import pairwise

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, listing, reconstruct


@pytest.fixture(
    scope="module",
    params=("luajit-2.0-2024-01-fr1", "luajit-v2.0", "luajit-fr1", "luajit-v2.1"),
)
def compiler(request):
    cc = Compiler("luajit", request.param, "strip")
    cc.provenance()
    return cc


FIELD = """
local fallback = ...
return function(o, k)
    local data = o:fetch(k, 'x')
    return false, 2, ('name=%s'):choose(data and data.name or fallback)
end
"""
CHOICE = """
return function(value, fallback)
    return false, value == 0 and 3 or 2, ('name=%s'):choose(value or fallback())
end
"""
ORDER = """
return function(head, value, fallback)
    return false, head(), ('name=%s'):choose(value or fallback())
end
"""
NILS = """
return function(value, fallback)
    return nil, nil, ('name=%s'):choose(value or fallback())
end
"""
CAPTURED = """
return function(value, fallback)
    local function update(next_value)
        value = next_value
    end
    return false, value, ('name=%s'):choose(value or fallback(update))
end
"""
SAVED = """
return function(head, value, fallback)
    local receiver = 'name=%s'
    local selected = receiver.choose
    local before = head()
    return false, before, selected(receiver, value or fallback())
end
"""
CLOSED = """
return function(head, value, fallback)
    return false, head(), (('name=%s'):choose(value or fallback()))
end
"""

WRAPPER = """
local events = {}
local function mark(s)
    events[#events + 1] = s
end
local epoch = 0
local mt = getmetatable("")
local index = mt.__index
mt.__index = function(receiver, key)
    if key ~= "choose" then return index[key] end
    assert(receiver == "name=%s")
    mark("lookup" .. epoch)
    local saved_epoch = epoch
    return function(self, choice)
        assert(self == receiver)
        mark("method" .. saved_epoch .. ":" .. tostring(choice))
        return "first", nil, "third", nil
    end
end
local function head()
    mark("head")
    epoch = epoch + 1
    return "prefix", "unused"
end
local function fallback(update)
    mark("fallback")
    epoch = epoch + 1
    if update then update("changed") end
    return "fallback-result", "unused"
end
local function check(first, second, ...)
    assert(select("#", ...) == 6)
    local a, b, c, d, e, f = ...
    assert(a == first and b == second and c == "first" and d == nil and e == "third" and f == nil)
end
local run = make("chunk-fallback")
"""

CHECKS = {
    "field": """
local data = setmetatable({}, { __index = function(_, key)
    assert(key == "name")
    mark("name")
    return "field-result"
end })
local object = { fetch = function(self, key, marker)
    assert(type(self) == "table" and marker == "x")
    mark("fetch")
    if key then return data end
end }
check(false, 2, run(object, true))
check(false, 2, run(object, false))
assert(table.concat(events, ",") == "fetch,lookup0,name,method0:field-result,"
    .. "fetch,lookup0,method0:chunk-fallback")
""",
    "choice": """
check(false, 3, run(0, fallback))
check(false, 2, run(false, fallback))
assert(table.concat(events, ",") == "lookup0,method0:0,lookup0,fallback,method0:fallback-result")
""",
    "order": """
check(false, "prefix", run(head, false, fallback))
assert(table.concat(events, ",") == "head,lookup1,fallback,method1:fallback-result")
""",
    "nils": """
check(nil, nil, run("supplied", fallback))
assert(table.concat(events, ",") == "lookup0,method0:supplied")
""",
    "captured": """
check(false, false, run(false, fallback))
assert(table.concat(events, ",") == "lookup0,fallback,method0:fallback-result")
""",
    "saved": """
check(false, "prefix", run(head, false, fallback))
assert(table.concat(events, ",") == "lookup0,head,fallback,method0:fallback-result")
""",
    "closed": """
local function check_closed(...)
    assert(select("#", ...) == 3)
    local a, b, c = ...
    assert(a == false and b == "prefix" and c == "first")
end
check_closed(run(head, false, fallback))
assert(table.concat(events, ",") == "head,lookup1,fallback,method1:fallback-result")
""",
}


@pytest.mark.parametrize(
    ("name", "source"),
    [
        ("field", FIELD),
        ("choice", CHOICE),
        ("order", ORDER),
        ("nils", NILS),
        ("captured", CAPTURED),
        ("saved", SAVED),
        ("closed", CLOSED),
    ],
    ids=["field", "choice", "order", "nils", "captured", "saved", "closed"],
)
def test_open_string_method_return(compiler, name, source):
    original = compiler.compile(source)
    recovered = reconstruct(original, strict=True)
    rebuilt = compiler.compile(recovered.source)
    if name == "saved":
        assert ".choose" in recovered.source
        assert ":choose(" not in recovered.source
    elif name != "closed":
        assert '("name=%s"):choose(' in recovered.source
    if name != "closed":
        assert compare_chunks(original, rebuilt).status == "exact", recovered.source
        for chunk in (original, rebuilt):
            instructions = [
                ins
                for ins in listing(chunk)["functions"][1]["instructions"]
                if ins["name"] != "UCLO"
            ]
            assert any(
                producer["name"] == "CALL"
                and producer["b"] == 0
                and consumer["name"] == "RETM"
                and consumer["d"] == 2
                for producer, consumer in pairwise(instructions)
            )
    for source_body in (source, recovered.source):
        program = f"local function make(...)\n{source_body}\nend\n{WRAPPER}\n{CHECKS[name]}"
        assert execute(runtime(compiler), program.encode()) == (b"", b"")
