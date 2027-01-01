"""Separate dead LuaJIT scratch slots from later immutable captures."""

import pytest
from check_patterns import runtime as interpreter
from pattern_compilers import Compiler
from validate import execute

from luavibes import decompile


def runtime(profile, source, checks):
    driver = "local f=function(...)\n" + source + "\nend\n" + checks
    assert execute(interpreter(Compiler("luajit", profile, "strip")), driver.encode()) == (
        b"ok\n",
        b"",
    )


EXAMPLES = [
    """
local t=...
local base=t.new()
base.x=function() return base end
base.a=base.x
do local temp=base.x; base.b=temp end
local item=base:get("x","y")
base.c=function()return item end
item.d=function()end
return base
""",
    """
local make,a,b = ...
do local tmp={};a=make({},tmp);b=make({},tmp) end
local y=make({},{k='abc'})
return function() return y end
""",
]

NEGATIVES = {
    "earlier capture": """
local make, use = ...
do
    local old = {}
    use(function() return old end)
    use(make({},old))
end
local new = make({},{k='new'})
return function() return new end
""",
    "loop-local capture": """
local make, use = ...
for i=1,2 do
    do local a = {}; use(0, a) end
    local b = make({},{k='abc'})
    use(i, function() return b end)
end
""",
    "loop-external capture": """
local make, use = ...
local old = {}
for i=1,2 do
    use(i, function() return old end)
    old = make({},{k='abc'})
end
""",
    "mutable capture": """
local make, first, second = ...
do local old = {}; first = make({},old); second = make({},old) end
local new = make({},{k='abc'})
return function(value) new = value end, function() return new end
""",
    "shadowed source name": """
local make, first, second = ...
do local same = {}; first = make({},same); second = make({},same) end
local same = make({},{k='abc'})
return function() return same end
""",
    "shadowed source name in initializer": """
local make, use = ...
local same = {}
use(make({},same))
local same = make({},same)
return function() return same end
""",
}

PROFILES = ("luajit-v2.0", "luajit-fr1", "luajit-v2.1")


METHOD_RUNTIME = """
local t = {new = function()
    local base = {}
    function base:get(k, l)
        assert(self == base)
        assert(k == "x" and l == "y")
        return {payload = 17}
    end
    return base
end}
local result = f(t)
assert(result.x() == result and result.a == result.x and result.b == result.x)
assert(result.c().payload == 17 and type(result.c().d) == 'function')
print("ok")
"""

TABLE_RUNTIME = """
local args = {}
local function make(a, b)
    args[#args + 1] = b
    return b
end
local result = f(make)
assert(#args == 3 and args[1] == args[2] and args[2] ~= args[3])
assert(result() == args[3] and result().k == "abc")
print("ok")
"""

REPEATED_CALLS = """
local make, a, b = ...
do
    local tmp = {}
    a = make({}, tmp)
    b = make({}, tmp)
end
do
    local intermediate = make({}, {k='abc'})
    a = make({}, intermediate)
    b = make({}, intermediate)
end
local captured = make(4)
return function() return captured end
"""

REPEATED_RUNTIME = """
local args = {}
local function make(a, b)
    args[#args+1] = b or a
    return b or a
end
local result = f(make)
assert(#args == 6 and args[1] == args[2])
assert(args[3] == args[4] and args[4] == args[5])
assert(args[3] ~= args[1] and args[3].k == 'abc')
assert(result() == 4)
print("ok")
"""


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize(
    "source,checks",
    [
        pytest.param(EXAMPLES[0], METHOD_RUNTIME, id="method"),
        pytest.param(EXAMPLES[1], TABLE_RUNTIME, id="call"),
        pytest.param(NEGATIVES["shadowed source name"], TABLE_RUNTIME, id="shadowed-name"),
        pytest.param(REPEATED_CALLS, REPEATED_RUNTIME, id="consecutive-lifetimes"),
    ],
)
def test_reused_call_register(profile, source, checks):
    compiler = Compiler("luajit", profile, "strip")
    recovered = decompile(compiler.compile(source))
    assert compiler.dump(recovered) == compiler.dump(source)
    assert "do\n  local " in recovered
    for version in (source, recovered):
        runtime(profile, version, checks)


def test_debug_local_names():
    source = NEGATIVES["shadowed source name"]
    recovered = decompile(Compiler("luajit", "luajit-v2.1", "debug").compile(source))
    compiler = Compiler("luajit", "luajit-v2.1", "strip")
    assert "local same = {}" in recovered
    assert "local same_2 = " in recovered
    assert compiler.dump(recovered) == compiler.dump(source)


NEGATIVE_RUNTIME = {
    "earlier capture": """
local saved
local function use(x)
    if type(x) == "function" then saved = x end
end
local function make(_, value) return value end
local result = f(make, use)
assert(saved() ~= result() and next(saved()) == nil)
assert(result().k == "new")
print("ok")
""",
    "loop-local capture": """
local saved, old = {}, {}
local function use(i, x)
    if i == 0 then old[#old+1] = x else saved[i] = x end
end
local function make(_, value) return value end
f(make, use)
assert(saved[1]() ~= saved[2]())
assert(saved[1]().k == "abc" and saved[2]().k == "abc")
assert(next(old[1]) == nil and next(old[2]) == nil)
print("ok")
""",
    "loop-external capture": """
local saved = {}
local function use(i, x) saved[i] = x end
local function make(_, value) return value end
f(make, use)
assert(saved[1]() == saved[2]() and saved[1]().k == "abc")
print("ok")
""",
    "shadowed source name in initializer": """
local previous
local function use(value) previous = value end
local function make(_, value) return value end
local result = f(make, use)
assert(previous and previous == result())
print("ok")
""",
    "mutable capture": """
local function make(_, value) return value end
local set, get = f(make)
assert(get().k == "abc")
local updated = {}
set(updated)
assert(get() == updated)
print("ok")
""",
}


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("name", NEGATIVE_RUNTIME)
def test_earlier_or_nonprivate_binding_preserved(profile, name):
    source = NEGATIVES[name]
    recovered = decompile(Compiler("luajit", profile, "strip").compile(source))
    runtime(profile, source, NEGATIVE_RUNTIME[name])
    runtime(profile, recovered, NEGATIVE_RUNTIME[name])
