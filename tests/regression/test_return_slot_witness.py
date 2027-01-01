"""A return can prove where a scratch register's lifetime ended."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

CASES = [
    (
        "comparison",
        """local state=...
return function(t) state=t.x=='x'; return false end, function() return state end""",
        """local update,read=make(nil)
assert(update({x='x'})==false and read()==true)
assert(update({x=false})==false and read()==false)""",
    ),
    (
        "initial-nil",
        """local state=...
return function() state=nil; return 0 end, function()return state end""",
        """local update,read=make('x')
assert(read()=='x' and update()==0 and read()==nil)""",
    ),
    (
        "initial-nil-with-argument",
        """local state=...
return function(v) state=nil; return false end, function()return state end""",
        """local update,read=make(42)
assert(update(true)==false and read()==nil)""",
    ),
    (
        "live-local",
        """local state=...
return function(x) local keep;state=keep;return keep end, function()return state end""",
        """local update,read=make(true)
assert(select('#',update(5))==1 and read()==nil)""",
    ),
    (
        "global-receiver",
        """return function(t)
 label.msg='abc'..(t or 'none')
 return final
end""",
        """local old={}
label=old;final='done'
local item=setmetatable({}, {__concat=function(a,b) label={};return a..'Z' end})
local run=make()
assert(run(item)=='done' and old.msg=='abcZ' and label.msg==nil)
assert(run(false)=='done' and label.msg=='abcnone')""",
    ),
    (
        "saved-receiver",
        """return function(t)
 local target=label
 target.msg='abc'..(t or 'none')
 return target,final
end""",
        """local old={}
label=old;final=5
local run=make()
local a,b=run(nil)
assert(a==old and a.msg=='abcnone' and b==5)""",
    ),
]


@pytest.mark.parametrize(
    "family,profile",
    [
        ("puc", "5.1.5"),
        ("lnum", "lnum32"),
        ("lnum", "lnum32-float"),
        ("puc", "5.2.4"),
        ("puc", "5.3.6"),
        ("puc", "5.4.8"),
        ("puc", "5.5.0"),
        ("luajit", "luajit-fr1"),
        ("luajit", "luajit-v2.1"),
    ],
)
@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize(
    "source,driver", [(s, d) for _, s, d in CASES], ids=[n for n, _, _ in CASES]
)
def test_return_operand_lifetime(family, profile, mode, source, driver):
    cc = Compiler(family, profile, mode)
    cc.provenance()
    original = cc.compile(source)
    result = reconstruct(original, strict=True)
    assert grade(cc, original, result) == "exact", result.source
    for code in (source, result.source):
        text = f"local function make(...)\n{code}\nend\n{driver}\n"
        assert execute(runtime(cc), text.encode()) == (b"", b"")
