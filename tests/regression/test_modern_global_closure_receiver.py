"""Recover a Lua 5.4 or 5.5 global receiver before a captured function call."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from targets import RELEASES
from validate import execute

from luavibes import reconstruct


@pytest.mark.parametrize("version", ["5.4", "5.5"])
@pytest.mark.parametrize("mode", ["debug", "strip"])
@pytest.mark.parametrize("saved", [False, True])
@pytest.mark.parametrize("again", [False, True])
def test_closure_install_before_guard_reuses_receiver(version, mode, saved, again):
    compiler = Compiler("target", RELEASES[version][0], mode)
    compiler.provenance()
    receiver = "local old=registry;old" if saved else "registry"
    tail = "return old" if saved and again else "return registry"
    source = f"""local check=...
return function(n)
 {receiver}.dispatch=function(x) return x,n end
 if not check() then return end
 {tail}
end"""
    chunk = compiler.compile(source)
    recovered = reconstruct(chunk, strict=True)
    assert grade(compiler, chunk, recovered) == "exact", recovered.source
    if not saved:
        assert "registry.dispatch =" in recovered.source
    for body in (source, recovered.source):
        harness = f"""
local function make(...)
{body}
end
local expect,installed
local events={{}}
local nextRegistry={{}}
local destination=setmetatable({{}},{{__newindex=function(t,key,value)
 assert(key=='dispatch' and type(value)=='function')
 events[#events+1]='write'
 registry=nextRegistry
 installed=value
end}})
local function check()
 events[#events+1]='call'
 assert(registry==nextRegistry)
 return expect
end
local update=make(check)
for _,v in ipairs({{true,false}}) do
 expect=v
 registry=destination
 local result=update(12)
 assert(result==(v and {"destination" if saved and again else "nextRegistry"} or nil))
 local a,b=installed(9)
 assert(a==9 and b==12)
end
assert(table.concat(events,',')=='write,call,write,call')
"""
        assert execute(runtime(compiler), harness.encode()) == (b"", b"")
