"""The first arm of a short-circuit condition can start with its own if."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import listing, reconstruct

CONDITION = "(a.flag and a.mode~='off') or (b.flag and b.mode~='off')"
INVERSE = "(not a.flag or a.mode=='off') and (not b.flag or b.mode=='off')"
CHAIN = """
if e.kind=='one' then out.x=true
elseif e.kind=='two' then out.y=true
elseif e.kind=='three' then out.z=true
elseif
"""
WORK = """
    if c and c.active~='no' and d and d.active~='no' then out.busy=false end
    if not e.ready then out.missing=false end
"""
DRIVER = """
local read_next, log = next, {}
function next(t)
    log[#log+1] = 'next'
    return read_next(t)
end
local run = (function() SOURCE end)()
local function proxy(label, data)
    if type(data) ~= 'table' then return data end
    return setmetatable({}, {__index=function(_,key)
        log[#log+1] = label .. '.' .. key
        return data[key]
    end})
end
local function verify(expected, ...)
    if not expected then assert(select('#', ...) == 0); return end
    assert(select('#', ...) == 1)
    local actual = ...
    for k,v in read_next,expected do assert(actual[k] == v) end
    for k,v in read_next,actual do assert(expected[k] == v) end
end
local function check(a,b,c,d,e,trace,expected)
    log = {}
    verify(expected, run(proxy('a',a), proxy('b',b), proxy('c',c), proxy('d',d), proxy('e',e)))
    assert(table.concat(log, ',') == trace, table.concat(log, ','))
end
local outside = ''
if PREFIXED then
    check(nil,nil,nil,nil,{kind='one'},'e.kind,next',{x=true})
    check(nil,nil,nil,nil,{kind='two'},'e.kind,e.kind,next',{y=true})
    check(nil,nil,nil,nil,{kind='three'},'e.kind,e.kind,e.kind,next',{z=true})
    outside = 'e.kind,e.kind,e.kind,'
end
check({}, {flag=false}, false, false, {},
    outside..'a.flag,b.flag,next', {empty=false})
check({flag=false,mode='unused'}, {flag=true,mode='off'}, nil, nil, {},
    outside..'a.flag,b.flag,b.mode,next', {empty=false})
check({flag=0,mode='go'}, nil, nil, nil, {ready=0},
    outside..'a.flag,a.mode,e.ready,next', nil)
check({flag=true,mode='off'}, {flag='yes',mode='go'}, {active='no'}, nil, {ready=false},
    outside..'a.flag,a.mode,b.flag,b.mode,c.active,e.ready,next', {missing=false})
check({flag=true,mode='go'}, nil, {}, {active=true}, {},
    outside..'a.flag,a.mode,c.active,d.active,e.ready,next', {busy=false,missing=false})
check({flag=false}, {flag=true,mode='go'}, {active='yes'}, false, {ready=true},
    outside..'a.flag,b.flag,b.mode,c.active,e.ready,next', nil)
"""


@pytest.fixture(params=["5.1.5", "lnum32", "lnum32-float", "lnum64"])
def writer(request, mode):
    profile = request.param
    compiler = Compiler("puc" if profile == "5.1.5" else "lnum", profile, mode)
    try:
        compiler.provenance()
    except OSError:
        pytest.skip(f"optional {profile} compiler unavailable")
    return compiler


@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize("spelling", ["elseif", "if", "reverse"])
def test_first_arm_starts_with_independent_test(writer, spelling):
    prefix = CHAIN if spelling == "elseif" else "if "
    branches = (
        f"{prefix}{INVERSE} then out.empty=false else {WORK} end"
        if spelling == "reverse"
        else f"{prefix}{CONDITION} then {WORK} else out.empty=false end"
    )
    source = f"return function(a,b,c,d,e) local out={{}}; {branches}; if next(out) then return out end end"
    original = writer.compile(source)
    if spelling == "elseif":
        group = listing(original)["functions"][1]["instructions"][16:28]
        assert [op["name"] for op in group] == [
            "GETTABLE",
            "TEST",
            "JMP",
            "GETTABLE",
            "EQ",
            "JMP",
            "GETTABLE",
            "TEST",
            "JMP",
            "GETTABLE",
            "EQ",
            "JMP",
        ]
        assert (group[1]["c"], group[4]["a"], group[7]["c"], group[10]["a"]) == (0, 0, 0, 1)
        assert group[2]["target"] == group[6]["pc"]
        assert group[5]["target"] == group[-1]["pc"] + 1
        assert group[8]["target"] == group[11]["target"] > group[-1]["pc"]
    recovered = reconstruct(original, strict=True)
    assert "skip_to" not in recovered.source
    assert grade(writer, original, recovered) == "exact", recovered.source
    for body in (source, recovered.source):
        driver = DRIVER.replace("SOURCE", body).replace(
            "PREFIXED", str(spelling == "elseif").lower()
        )
        assert execute(runtime(writer), driver.encode()) == (b"", b"")


@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_first_arm_contains_early_return(writer):
    source = f"""
return function(a,b,c)
    if {CONDITION} then
        if c then return false,'nested' end
        return true,'then'
    else
        return nil,'else'
    end
end
"""
    driver = """
local run=(function() SOURCE end)()
local function verify(value,tag,...)
    assert(select('#',...)==2)
    local actual,which=...
    assert(actual==value and which==tag)
end
verify(false,'nested',run({flag=true,mode='go'},nil,true))
verify(true,'then',run({flag=false},{flag=true,mode='go'},false))
verify(nil,'else',run({flag=true,mode='off'},{flag=true,mode='off'},true))
"""
    original = writer.compile(source)
    recovered = reconstruct(original, strict=True)
    assert grade(writer, original, recovered) == "exact", recovered.source
    for body in (source, recovered.source):
        assert execute(runtime(writer), driver.replace("SOURCE", body).encode()) == (b"", b"")


@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_loop_exit_and_following_condition_stay_separate(writer):
    source = f"""
return function(a,b,c,d)
    local out={{}}
    while c do
        if {INVERSE} then break end
        if d and d.active~='no' then out.busy=false end
        c=false
    end
    return out
end
"""
    driver = """
local run=(function() SOURCE end)()
assert(next(run({flag=false},{flag=false},true,{active='yes'}))==nil)
assert(run({flag=true,mode='go'},nil,true,{active='yes'}).busy==false)
assert(next(run({flag=true,mode='go'},nil,true,{active='no'}))==nil)
"""
    original = writer.compile(source)
    recovered = reconstruct(original, strict=True)
    assert "break" in recovered.source
    assert grade(writer, original, recovered) == "exact", recovered.source
    for body in (source, recovered.source):
        assert execute(runtime(writer), driver.replace("SOURCE", body).encode()) == (b"", b"")
