"""An unreachable CLOSE can follow the return from a captured local's arm."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

BODY = """
return function(ok,rows)
 if ok then
   local values={}
   for i,v in ipairs(rows) do values[i]=v.name end
   output.read=function(k,x)
     if x then values[k]=x end
     return values[k]
   end
   return output
 end
 output=make('n',helper('k'),helper('a')..'x'..helper('b'))
 local a=output.data:get('a','b','c')
 local b=output.data:get('x')
 return a,b
end
"""
SIMPLE = """
return function(ok,rows)
 if ok then
   local values={}
   for i,v in ipairs(rows) do values[i]=v.name end
   output.read=function(k)return values[k]end
   return output
 end
 output=make('n',helper('k'),helper('a')..'x'..helper('b'))
 local a=output.data:get('a','b','c')
 local b=output.data:get('x')
 return a,b
end
"""
DRIVER = """
output={}
local run=(function() SOURCE end)()
function helper(v) return v end
function make(a,b,c)
 assert(a=='n' and b=='k' and c=='axb')
 return {data={get=function(_,x)return x,'extra' end}}
end
local prior=run(true,{{name='x'},{name='y'}})
local a,b=run(false,{})
assert(a=='a' and b=='x' and prior~=output)
assert(prior.read(1)=='x' and prior.read(2)=='y')
local second=run(true,{{name='z'}})
assert(second==output and second.read(1)=='z' and prior.read(1)=='x')
"""


@pytest.mark.parametrize(
    "family,profile",
    [("puc", "5.1.5"), ("lnum", "lnum32"), ("lnum", "lnum32-float"), ("lnum", "lnum64")],
)
@pytest.mark.parametrize("mode", ["debug", "strip"])
@pytest.mark.parametrize("mutable", [False, True])
def test_close_after_return(family, profile, mode, mutable):
    c = Compiler(family, profile, mode)
    c.provenance()
    source = BODY if mutable else SIMPLE
    original = c.compile(source)
    result = reconstruct(original, strict=True)
    assert result.generated_functions == 0
    assert grade(c, original, result) == "exact", result.source
    checks = DRIVER
    if mutable:
        checks += "assert(prior.read(1,'new')=='new' and second.read(1)=='z')"
    for body in (source, result.source):
        assert execute(runtime(c), checks.replace("SOURCE", body).encode()) == (b"", b"")
