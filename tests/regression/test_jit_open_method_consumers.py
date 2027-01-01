"""LuaJIT call windows split by a short-circuit argument in an open method call."""

from itertools import pairwise

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, listing, reconstruct

PROFILES = ("luajit-v2.0", "luajit-2.0-2024-01-fr1", "luajit-fr1", "luajit-v2.1")

SEQUENCE = """
return function(o,k)
    o.sink(o.inner:one('x'))
    o.sink(o.inner:two('y',k or fallback))
    o.sink(o.inner:one('z'))
end
"""
BRANCH = """
return function(o,k,q)
    o.sink(o.inner:choose('x',k or default))
    local a,b=o.sink(o.inner:call({'n',1}))
    if a==1 then o.sink(o.inner:choose('y',q or default)) end
    return a,b
end
"""
TAIL = """
return function(o,k)
    return o.sink(o.head(),o.inner:two('x',k or o.fallback()))
end
"""
SAVED = """
return function(o,k)
    local sink=o.sink
    local inner=o.inner
    o.bump()
    sink(inner:two('x',k or o.fallback()))
    return sink,inner
end
"""
CLOSED = """
return function(o,k)
    o.sink((o.inner:two('x',k or o.fallback())))
end
"""

WRAPPER = """
local events={}
local function mark(event)
    events[#events+1]=event
end
local selected=0
local inner, object
local sinks={}
inner=setmetatable({}, {__index=function(self,key)
    assert(self==inner)
    mark(key)
    return function(receiver,first,choice)
        assert(receiver==inner)
        if key=='call' then
            assert(type(first)=='table' and #first==2 and first[1]=='n' and first[2]==1)
            first=first[1]
        end
        mark(first..':'..tostring(choice))
        return key,nil,'last'
    end
end})
object=setmetatable({}, {__index=function(self,key)
    assert(self==object)
    mark(key)
    if key=='sink' then
        local epoch=selected
        local callable=setmetatable({}, {__call=function(_, ...)
            local args={...}
            local n=select('#',...)
            mark('sink'..epoch..':'..n)
            if n==4 then
                assert(args[1]=='header' and args[2]=='two' and args[3]==nil and args[4]=='last')
            elseif n==3 then
                assert(type(args[1])=='string' and args[2]==nil and args[3]=='last')
            else
                assert(n==1 and args[1]=='two')
            end
            return 1,'second',nil,'fourth'
        end})
        sinks[#sinks+1]=callable
        return callable
    elseif key=='inner' then
        return inner
    elseif key=='head' then
        return function() selected=selected+1; return 'header' end
    elseif key=='bump' then
        return function() selected=selected+1 end
    elseif key=='fallback' then
        return function() selected=selected+1; return 'field-fallback' end
    end
    error(key)
end})
setfenv(make,setmetatable({}, {__index=function(_,key)
    assert(key=='default' or key=='fallback')
    mark(key)
    return 'global-fallback'
end}))
local run=make()
"""

CHECKS = {
    "sequence": """
run(object,false)
assert(table.concat(events,',')=='sink,inner,one,x:nil,sink0:3,'
    ..'sink,inner,two,fallback,y:global-fallback,sink0:3,sink,inner,one,z:nil,sink0:3')
""",
    "branch": """
local a,b=run(object,'provided',false)
assert(a==1 and b=='second')
assert(table.concat(events,',')=='sink,inner,choose,x:provided,sink0:3,'
    ..'sink,inner,call,n:nil,sink0:3,sink,inner,choose,default,y:global-fallback,sink0:3')
""",
    "tail": """
local function check(...)
    assert(select('#',...)==4)
    local a,b,c,d=...
    assert(a==1 and b=='second' and c==nil and d=='fourth')
end
check(run(object,false))
assert(table.concat(events,',')=='sink,head,inner,two,fallback,x:field-fallback,sink0:4')
""",
    "saved": """
local saved,receiver=run(object,false)
assert(saved==sinks[1] and receiver==inner)
assert(table.concat(events,',')=='sink,inner,bump,two,fallback,x:field-fallback,sink0:3')
""",
    "closed": """
run(object,'provided')
assert(table.concat(events,',')=='sink,inner,two,x:provided,sink0:1')
""",
}


@pytest.fixture(scope="module", params=PROFILES)
def compiler(request):
    cc = Compiler("luajit", request.param, "strip")
    cc.provenance()
    return cc


@pytest.mark.parametrize(
    ("name", "source", "consumer"),
    [
        ("sequence", SEQUENCE, "CALLM"),
        ("branch", BRANCH, "CALLM"),
        ("tail", TAIL, "CALLMT"),
        ("saved", SAVED, "CALLM"),
        ("closed", CLOSED, "CALL"),
    ],
    ids=["sequence", "branch", "tail", "saved", "closed"],
)
def test_outer_consumer_of_guarded_method(compiler, name, source, consumer):
    original = compiler.compile(source)
    recovered = reconstruct(original, strict=True)
    rebuilt = compiler.compile(recovered.source)
    if name != "closed":
        assert compare_chunks(original, rebuilt).status == "exact", recovered.source

    # The parenthesized producer returns one value, whereas the other
    # producers expand to fill their consumer's final argument.
    for chunk in (original, rebuilt):
        instructions = listing(chunk)["functions"][1]["instructions"]
        assert any(
            inner["name"] == "CALL"
            and inner["b"] == (2 if name == "closed" else 0)
            and outer["name"] == consumer
            and (name != "closed" or outer["c"] == 2)
            and (name != "tail" or outer["d"] == 1)
            for inner, outer in pairwise(instructions)
        )

    for body in (source, recovered.source):
        program = f"local function make(...)\n{body}\nend\n{WRAPPER}\n{CHECKS[name]}"
        assert execute(runtime(compiler), program.encode()) == (b"", b"")
