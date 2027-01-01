"""A partial result in a lower register can be a completed local assignment."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

WRITERS = [
    ("puc", "5.1.5"),
    ("puc", "5.2.4"),
    ("puc", "5.3.6"),
    ("puc", "5.4.8"),
    ("puc", "5.5.0"),
    ("lnum", "lnum32"),
    ("luajit", "luajit-fr1"),
    ("luajit", "luajit-v2.1"),
]
LOOP = """
for i=1,4 do
  t[i]=tonumber(t[i])
  if not t[i] then return nil end
end
"""
STEPS = """
n=n+t[1]*16
n=n+t[2]*8
n=n+t[3]*4
n=n+t[4]
"""
SINGLE = "n=n+t[1]*16+t[2]*8+t[3]*4+t[4]"


@pytest.mark.parametrize("family,profile", WRITERS)
@pytest.mark.parametrize("mode", ["debug", "strip"])
@pytest.mark.parametrize(
    "body", [LOOP + STEPS, STEPS, LOOP + SINGLE], ids=["post-loop", "direct", "one-expression"]
)
def test_intermediate_slots(family, profile, mode, body):
    cc = Compiler(family, profile, mode)
    cc.provenance()
    source = f"return function(t) local n=0\n{body}\nreturn n end"
    a = cc.compile(source)
    res = reconstruct(a, strict=True)
    assert grade(cc, a, res) == "exact", res.source
    driver = """
local run=(function() SOURCE end)()
assert(run({1,2,3,4})==48)
assert(run({0,-1,0,1})==-7)
"""
    if "for " in body:
        driver += "assert(run({'1','bad',2,3})==nil)"
    for text in (source, res.source):
        assert execute(runtime(cc), driver.replace("SOURCE", text).encode()) == (b"", b"")


@pytest.mark.parametrize("family,profile", WRITERS)
@pytest.mark.parametrize("mode", ["debug", "strip"])
def test_captured_updates_are_observable(family, profile, mode):
    cc = Compiler(family, profile, mode)
    cc.provenance()
    src = """
return function(t)
 local n=0
 local function collect(x) n=n+x;return n end
 n=n+read(collect)
 n=n+read(collect)
 return n
end
"""
    chunk = cc.compile(src)
    result = reconstruct(chunk, strict=True)
    assert grade(cc, chunk, result) == "exact", result.source
    body = """
local run=(function() SOURCE end)()
local log={}
function read(f)
 local n=f(1)
 log[#log+1]=n
 return 2
end
local n=run({})
print(n,#log,log[1],log[2])
"""
    control = execute(runtime(cc), body.replace("SOURCE", src).encode())
    assert control[0] and control[1] == b""
    assert execute(runtime(cc), body.replace("SOURCE", result.source).encode()) == control
