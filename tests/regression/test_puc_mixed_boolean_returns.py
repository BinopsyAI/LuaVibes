"""Materialized comparisons versus non-Boolean operands in Lua 5.1 returns."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

PREDICATES = [
    "kind(x)=='ok' and aim(x) and not probe(1) and not probe(2) and not finish(x)",
    "kind(x)=='ok' and not aim(x) and (x==0 or probe(1) or probe(2) or finish(x))",
    "not not aim(x) and (kind(x)=='ok' or finish(x))",
    "aim(x) or (kind(x)=='ok' and not not finish(x))",
    "not not (aim(x) and (kind(x)=='ok') and finish(x))",
    "not not (probe(1) and aim(x) and probe(2) and finish(x))",
    "(probe(1) or 2)==2 and (probe(2) or 1)~=0 and (kind(x)~='ok' or not aim(x))",
    "(probe(1) or 2)<3 and (probe(2) or 1)~=0",
    "kind(x)~='ok' and aim(x) and finish(x)",
    "x and (kind(x)=='ok' or aim(x))",
    "not not (x and aim(x)) or finish(x)",
    "x or kind(x)=='ok' and finish(x)",
    "kind(x)=='ok' and (probe(1) or 1)~=0 and (probe(2) or 2)==2",
    "kind(x)=='ok' and x or finish(x)",
]
# Keep conversions at the boundaries indicated by the original NOTs.
PREDICATES += [
    "not not (aim(x) or probe(2)) or not finish(x)",
    "not not (aim(x) and probe(1)==2)",
    "not not ((aim(x) and not not probe(2)) and finish(x))",
    "not not ((aim(x) or 3)~=2 and not not finish(x))",
    "aim(x) and not not (probe(2) or (not probe(1) and finish(x)==2))",
    "not (not aim(x) or probe(2)~=false)",
    "aim(x) and not not probe(2) and not not finish(x)",
]

DRIVER = """
local original = (function() SOURCE end)()
local reconstructed = (function() RECOVERED end)()
local values = {nil,false,0,true,2,3,'ok'}
local function pack(...)return select('#',...), ... end
local function observe(f,i,j,k)
 local events = {}
 local function event(name,n)
   events[#events+1]=name
   return values[n],'extra'
 end
 function aim(x) return event('a',i) end
 function probe(id) return event('p'..id,id==1 and j or k) end
 function finish(x) return event('f',k) end
 function kind(x) return event('k',k) end
 local n,ok,a,b = pack(pcall(f,values[j]))
 if not ok then
   -- The relational case also exercises invalid operand types.
   assert(EXPECT_ERROR and (j==4 or j==7))
   assert(string.find(a,'attempt to compare',1,true))
   return 0,nil,nil,table.concat(events,',')
 end
 assert(not EXPECT_ERROR or j~=4 and j~=7)
 return n,a,b,table.concat(events,',')
end
for i=1,7 do
 for j=1,7 do
  for k=1,7 do
   local n,a,b,log = observe(original,i,j,k)
   local count,u,v,seen = observe(reconstructed,i,j,k)
   assert(n==count and a==u and b==v and log==seen)
  end
 end
end
"""


@pytest.mark.parametrize("family,profile", [("puc", "5.1.5"), ("lnum", "lnum32")])
@pytest.mark.parametrize("mode", ["debug", "strip"])
@pytest.mark.parametrize("expression", PREDICATES)
def test_return_join(family, profile, mode, expression):
    compiler = Compiler(family, profile, mode)
    compiler.provenance()
    source = f"return function(x) return {expression} end"
    chunk = compiler.compile(source)
    result = reconstruct(chunk, strict=True)
    harness = DRIVER.replace("SOURCE", source).replace("RECOVERED", result.source)
    harness = harness.replace("EXPECT_ERROR", "true" if "<3" in expression else "false")
    assert execute(runtime(compiler), harness.encode()) == (b"", b"")
    assert grade(compiler, chunk, result) == "exact", result.source
