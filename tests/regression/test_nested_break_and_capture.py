"""Closures initialized by optional calls, and loop exits shared by two guards."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

EXIT = """return function(file,accept)
  local h=connect(file)
  if not h then return end
  while true do
    local v=h:take(3)
    if v then
       if not accept(v) then break end
    else
       break
    end
  end
  h:finish()
end"""
OPTIONAL = """local api = ...
return function(run)
    if run then
        local captured = api and api.make()
        save(function(value) if value then captured=value end; return captured end)
    end
end"""


@pytest.mark.parametrize("profile", ["luajit-v2.0", "luajit-fr1", "luajit-v2.1"])
@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_nested_exit_preserves_the_skipped_break(profile, mode):
    cc = Compiler("luajit", profile, mode)
    cc.provenance()
    c = cc.compile(EXIT)
    recovered = reconstruct(c, strict=True)
    assert grade(cc, c, recovered) == "exact", recovered.source
    assert recovered.source.count("while true do") == 1
    assert recovered.source.count("break") == 2
    for text in (EXIT, recovered.source):
        program = """
local i,limit,stop,count,closed
function connect()
    i=0
    return {
        take=function(self,n)
            i=i+1
            assert(n==3 and i<=6)
            if i<limit then return i end
        end,
        finish=function(self) closed=closed+1 end
    }
end
local function build()
SOURCE
end
for _,maximum in ipairs({1,2,4,5}) do
    for _,reject in ipairs({1,3,5}) do
        limit,stop,count,closed=maximum,reject,0,0
        build()("input",function(x) count=count+1;return x~=stop end)
        assert(closed==1 and i==math.min(limit,stop) and count==math.min(limit-1,stop))
    end
end
""".replace("SOURCE", text)
        assert execute(runtime(cc), program.encode()) == (b"", b"")


@pytest.mark.parametrize("profile", ["5.1.5", "lnum32-float"])
@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_optional_call_captured_after_join(profile, mode):
    cc = Compiler("puc" if profile == "5.1.5" else "lnum", profile, mode)
    cc.provenance()
    c = cc.compile(OPTIONAL)
    r = reconstruct(c, strict=True)
    assert grade(cc, c, r) == "exact", r.source
    for body in (OPTIONAL, r.source):
        program = """
local saved={}
function save(f) saved[#saved+1]=f end
local function make(...)
SOURCE
end
local calls=0
local f=make({make=function() calls=calls+1;return calls, 99 end})
f(false)
make(nil)(true)
make(false)(true)
f(true)
f(true)
assert(#saved==4 and calls==2 and saved[1]()==nil and saved[2]()==false)
assert(saved[3]()==1 and saved[4]()==2)
assert(saved[3](8)==8 and saved[4]()==2)
""".replace("SOURCE", body)
        assert execute(runtime(cc), program.encode()) == (b"", b"")
