"""LuaJIT's jump bases distinguish mixed groups of Boolean negations."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import listing, reconstruct


@pytest.fixture(params=["luajit-fr1", "luajit-2024-01-fr1", "luajit-v2.1"])
def writer(request, mode):
    compiler = Compiler("luajit", request.param, mode)
    try:
        compiler.provenance()
    except OSError:
        pytest.skip(f"optional {request.param} compiler unavailable")
    return compiler


CASES = [
    ("not a.ready and not (a.child and a.child.ready)", [1, 2, 1]),
    ("not (a.ready or (a.child and a.child.ready))", [2, 2, 1]),
    ("not a:is_ready() and not (a:get_child() and a:valid()~=0)", [1, 2, 1]),
    ("not (a:is_ready() or (a:get_child() and a:valid()~=0))", [2, 2, 1]),
    ("not a.ready and not a.finished and not (a.child and a.child.ready)", [1, 1, 2, 1]),
    ("not (a.ready or a.finished) and not (a.child and a.child.ready)", [2, 1, 2, 1]),
    ("not (a.ready or a.finished or (a.child and a.child.ready))", [2, 2, 2, 1]),
    ("not a.ready and not (a.child and (a:low()<a:high()))", [1, 2, 1]),
    ("not (a.ready or (a.child and (a:low()<a:high())))", [2, 2, 1]),
    (
        "not (a.ready and a.b.ready) or not a.finished and not (a.child and a.child.ready)",
        [2, 1, 1, 2, 1],
    ),
]

DRIVER = """
local original=(function() ORIGINAL end)()
local recovered=(function() RECOVERED end)()
local token={}
local values={[1]=false,[3]=0,[4]=token}
local function run(f,i)
    local trace={}
    local function log(value) trace[#trace+1]=value end
    local ready=values[i%4+1]
    local finished=values[math.floor(i/4)%4+1]
    local child_ready=values[math.floor(i/7)%4+1]
    local valid=i%7==0 and 0 or 7
    local count=0
    local child=setmetatable({}, {__index=function(_,key)
        assert(key=='ready')
        log('child.ready')
        return child_ready
    end})
    local children={[1]=false,[3]=child,[4]=child}
    local selected=children[math.floor(i/3)%4+1]
    local metatable={
        __lt=function(a,b)
            log('lt')
            return a.value<b.value
        end,
        __le=function()
            error('ordered comparison was replaced by its complement')
        end
    }
    local lower=setmetatable({value=i%3==0 and 0/0 or i%2},metatable)
    local upper=setmetatable({value=i%5==0 and 0/0 or (i+1)%2},metatable)
    local methods={
        is_ready=function() log('ready()'); return ready,'ignored' end,
        get_child=function() log('child()'); return selected,'ignored' end,
        valid=function() log('valid()'); return valid,'ignored' end,
        low=function() log('low()'); return lower,'ignored' end,
        high=function() log('high()'); return upper,'ignored' end,
        record=function(self,key)
            assert(key=='x')
            log('record')
            count=count+1
        end
    }
    local fields={ready=ready,finished=finished,child=selected,b=child}
    local input=setmetatable({}, {__index=function(_,key)
        log(key)
        if fields[key]~=nil then return fields[key] end
        return methods[key]
    end})
    assert(select('#',f(input))==0)
    assert(count<=1)
    return table.concat(trace,','),count
end
for i=0,71 do
    local before,n=run(original,i)
    local after,m=run(recovered,i)
    assert(before==after and n==m,before..' / '..after)
end
"""


@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize(
    ("expression", "bases"),
    CASES,
    ids=[
        "field-release",
        "field-group",
        "method-release",
        "method-group",
        "two-releases",
        "partial-groups",
        "one-group",
        "ordered-comparison-release",
        "ordered-comparison-group",
        "mixed-outer",
    ],
)
def test_negation_group_preserves_jump_frames(writer, expression, bases):
    source = f"return function(a) if {expression} then a:record('x') end end"
    original = writer.compile(source)
    native = listing(original)["functions"][1]["instructions"]
    assert [op["a"] for op in native if op["name"] == "JMP"] == bases
    result = reconstruct(original, strict=True)
    assert grade(writer, original, result) == "exact", result.source
    if writer.mode == "strip":
        assert writer.dump(result.source) == writer.dump(source)
    driver = DRIVER.replace("ORIGINAL", source).replace("RECOVERED", result.source)
    assert execute(runtime(writer), driver.encode()) == (b"", b"")
