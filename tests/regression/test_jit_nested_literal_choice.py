"""A private LuaJIT choice can feed the same destination as its outer test."""

import pytest
from build_dialects import HISTORICAL, NATIVE_JIT, OUT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct


@pytest.fixture(params=[*NATIVE_JIT, *HISTORICAL])
def writer(request):
    if not (OUT / request.param / "build.json").is_file():
        pytest.skip("optional LuaJIT writer")
    return request.param


@pytest.fixture(params=["strip", "debug"])
def jit(writer, request):
    return Compiler("luajit", writer, request.param)


def rebuild(jit, source):
    original = jit.compile(source)
    recovered = reconstruct(original, strict=True).source
    status = compare_chunks(original, jit.compile(recovered)).status
    assert status == "exact", recovered
    return recovered


def run(jit, source, assertions):
    for text in (source, rebuild(jit, source)):
        harness = "local run=(function()\n" + text + "\nend)()\n" + assertions
        assert execute(runtime(jit), harness.encode()) == (b"", b"")


@pytest.mark.parametrize(
    "operator,initial_value,saved_value",
    [("or", '"yes"', '"saved"'), ("and", "false", '"yes"')],
)
def test_vararg_field_store_uses_private_choice(jit, operator, initial_value, saved_value):
    source = f"""
local t,v=...
t.name=t.name {operator} ((v:get()=='up') and 'yes' or 'no')
t.other=true
return t
"""
    for text in (source, rebuild(jit, source)):
        harness = f"""
local run=function(...)
{text}
end
local called=0
local v={{get=function() called=called+1; return "up" end}}
local t=run({{name=false}},v)
assert(t.name=={initial_value} and t.other)
local saved=run({{name="saved"}},v)
assert(saved.name=={saved_value} and saved.other)
assert(called==1)
"""
        assert execute(runtime(jit), harness.encode()) == (b"", b"")


def test_nested_calls_are_lazy_and_store_after_mutation(jit):
    source = """
return function(t,v)
    t.name=t.name or ((v:get(t)=='up') and 'yes' or v:low(t) or v:last(t))
    t.other=true
    return t
end
"""
    run(
        jit,
        source,
        """
local function test(initial, direction, low, expected, order)
    local events, t, v = {}, {}, {}
    local function mark(event) events[#events+1]=event end
    setmetatable(t, {
        __index=function(_, key) assert(key=="name"); mark("read"); return initial end,
        __newindex=function(self, key, value)
            mark("write-"..key)
            rawset(self,key,value)
        end,
    })
    function v:get(receiver)
        assert(receiver==t)
        mark("get")
        rawset(receiver,"name","intermediate")
        return direction
    end
    function v:low(receiver)
        assert(receiver==t and receiver.name=="intermediate")
        mark("low")
        return low
    end
    function v:last(receiver)
        assert(receiver==t and receiver.name=="intermediate")
        mark("last")
        return "final"
    end
    assert(run(t,v)==t and t.name==expected and t.other==true)
    assert(table.concat(events,",")==order,table.concat(events,","))
end
test("saved","up",false,"saved","read,write-name,write-other")
test(false,"up",false,"yes","read,get,write-other")
test(nil,"down","lower","lower","read,get,low,write-other")
test(false,"down",false,"final","read,get,low,last,write-other")
""",
    )


@pytest.mark.parametrize("first", ["false", "nil"])
def test_falsy_successful_arm_retains_value(jit, first):
    source = f"""
return function(t,v)
    local name=t.name
    if not name then
        if v:get()=='up' then
            name={first}
        else
            name='no'
        end
    end
    t.name=name
    t.other=true
    return t
end
"""
    run(
        jit,
        source,
        f"""
local n=0
local v={{get=function() n=n+1; return "up" end}}
local t=run({{name=false}},v)
assert(t.name=={first} and t.other and n==1)
assert(run({{name="saved"}},v).name=="saved" and n==1)
v.get=function() n=n+1; return "down" end
assert(run({{}},v).name=="no" and n==2)
""",
    )


def test_captured_local_remains_observable_in_condition(jit):
    source = """
return function(t,v)
    local name=t.name
    local function change(value)
        local old=name
        name=value
        return old
    end
    if not name then
        if v:get(change)=='up' then
            name='yes'
        else
            name='no'
        end
    end
    t.name=name
    t.change=change
    return t
end
"""
    run(
        jit,
        source,
        """
local called=0
local v={get=function(_,change)
    called=called+1
    assert(change("intermediate")==false)
    assert(change("updated")=="intermediate")
    return "up"
end}
local t=run({name=false},v)
assert(t.name=="yes" and t.change("later")=="yes" and called==1)
local saved=run({name="saved"},v)
assert(saved.name=="saved" and saved.change("later")=="saved" and called==1)
""",
    )
