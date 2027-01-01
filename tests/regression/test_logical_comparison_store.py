"""Recover the lazy operand of a comparison when its value slot is reclaimed."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct

LOOP = """
return function(cond,list)
   local dest = {}
   for k,v in pairs(list) do
    local tag=v[3]
    assert(tag=='a' or tag=='b')
    if tag==(cond and 'a' or 'b') then
     local result={x=f(v[1]),y=v[2]}
     emit(dest,result)
    end
   end
   return dest
end
"""
USE = """
return function(cond,list)
 local dest={}
 local tag=list[1][3]
 if tag~=(cond and choose('a') or choose('b')) then
   local result={x=f(8),y=tag}
   emit(dest,result)
 end
 return dest
end
"""
SAVED = """
return function(cond,list)
 local dest={}
 local saved=cond and choose('a') or choose('b')
 local function keep()return saved end
 if list[1][3]==saved then emit(dest,{x=10,y=keep()}) end
 emit(dest,{x=11,y=keep()})
 return dest
end
"""
LIVE = """
return function(cond,list)
 local dest={}
 local tag=list[1][3]
 local function alter(k) tag='b';return k end
 local saved=cond and alter('a') or alter('b')
 if tag==saved then emit(dest,{x=10,y=tag}) end
 return dest
end
"""
HARNESS = """
local test = (function()
SOURCE
end)()
function f(n) print('f',n);return n*2 end
function choose(k) print('choose',k); return k, nil end
function emit(t,r)
 t[#t+1]=r
 print('emit',r.x,r.y)
end
for _,flag in ipairs({true,false}) do
 for _,key in ipairs({'a','b'}) do
  local t=test(flag,{{3,4,key}})
  print('items',#t)
 end
end
"""


@pytest.mark.parametrize(
    ("family", "release"),
    [
        ("puc", "5.1.5"),
        ("puc", "5.2.4"),
        ("puc", "5.3.6"),
        ("puc", "5.4.9"),
        ("puc", "5.5.0"),
        ("lnum", "lnum32"),
        ("luajit", "luajit-v2.0"),
        ("luajit", "luajit-v2.1"),
        ("luajit", "luajit-fr1"),
    ],
)
@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize(
    "program", [LOOP, USE, SAVED, LIVE], ids=["reclaimed", "call", "captured", "mutable"]
)
def test_comparison_operand(family, release, mode, program):
    compiler = Compiler(family, release, mode)
    try:
        compiler.provenance()
    except FileNotFoundError:
        pytest.skip("optional compiler")
    original = compiler.compile(program)
    recovered = reconstruct(original, strict=True)
    if program == LOOP:
        assert compare_chunks(original, compiler.compile(recovered.source)).status == "exact"
    vm = runtime(compiler)
    ref = execute(vm, HARNESS.replace("SOURCE", program).encode())
    assert ref[0].count(b"items") == 4 and ref[0].count(b"emit") >= 2
    assert execute(vm, HARNESS.replace("SOURCE", recovered.source).encode()) == ref
