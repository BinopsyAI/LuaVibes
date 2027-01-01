"""Arguments can reuse registers after loop variables have been closed."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

PRELUDE = """
local saved={}
local trace={}
local function log(x) trace[#trace+1]=x end
function save(cb) saved[#saved+1]=cb end
label='old'
function items(s)
 log(s)
 label='new'
 if saved[3] then saved[3]('changed') end
 return 'begin',nil,'end'
end
target={}
function target:run(name,extra,...)
 assert(self==target)
 log(name)
 log(extra)
 assert(select('#',...)==3)
 local x,y,z=...
 assert(x=='begin' and y==nil and z=='end')
end
local run=(function() SOURCE end)()
local result=run({'a','b'})
local i,v=saved[1]()
assert(i==1 and v=='a')
i,v=saved[2]()
assert(i==2 and v=='b')
"""

LOOP = """
return function(t)
 for i,v in ipairs(t) do
  save(function() return i,v end)
 end
 BODY
end
"""
CASES = [
    (
        "nested",
        "target:run(label,'tag',items('x'))",
        "assert(table.concat(trace,',')=='x,old,tag')",
    ),
    (
        "repeated",
        "target:run(label,'tag',items('x')); target:run(label,'tag2',items('y'))",
        "assert(table.concat(trace,',')=='x,old,tag,y,new,tag2')",
    ),
    (
        "later_capture",
        """target:run(label,'tag',items('x'))
    local shadow=12
    return function()return shadow end""",
        "assert(result()==12 and table.concat(trace,',')=='x,old,tag')",
    ),
    (
        "active_capture",
        """local hold='first'
    save(function(x) hold=x end)
    target:run(label,hold,items('x'))
    return hold""",
        "assert(result=='changed' and table.concat(trace,',')=='x,old,first')",
    ),
]


@pytest.mark.parametrize(
    "family,release",
    [
        ("puc", "5.1.5"),
        ("puc", "5.2.4"),
        ("puc", "5.3.6"),
        ("puc", "5.4.8"),
        ("puc", "5.5.0"),
        ("lnum", "lnum32"),
        ("luajit", "luajit-v2.0"),
        ("luajit", "luajit-fr1"),
        ("luajit", "luajit-v2.1"),
    ],
)
@pytest.mark.parametrize("mode", ["debug", "strip"])
@pytest.mark.parametrize("body,checks", [(x, y) for _, x, y in CASES], ids=[k for k, _, _ in CASES])
def test_calls_after_loop(family, release, mode, body, checks):
    writer = Compiler(family, release, mode)
    writer.provenance()
    src = LOOP.replace("BODY", body)
    chunk = writer.compile(src)
    result = reconstruct(chunk, strict=True)
    assert grade(writer, chunk, result) == "exact", result.source
    for source in {src, result.source}:
        script = PRELUDE.replace("SOURCE", source) + checks + "\n"
        assert execute(runtime(writer), script.encode()) == (b"", b"")
