"""Check LuaJIT TDUP placement and runtime behavior with reserved hash keys."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, load, reconstruct

GUARDED = """return function(t)
  local a,b=t:first()
  local out={
    left=t.left and f(t.left),
    right=t.right and f(t.right),
    extra=t.extra and g(t.extra),
    flag=true
  }
  return out,a,b
end"""

NESTED = """local d={
  leaf={name="sample",data=(function() return 3 end)()},
  other={mark=1},flag=true
}
return d"""

SCRIPT = """
local run = CHUNK
local log = {}
function f(x) log[#log+1] = "f" .. x; if x == 2 then return nil end; return x end
function g(x) log[#log+1] = "g" .. x; return x end
local function record(t)
  print("#", #t)
  local list = {}
  for k in pairs(t) do list[#list+1] = k end
  NORMALIZE
  for _,k in ipairs(list) do
    local v = t[k]
    if type(v) == "table" then
      record(v)
    else
      print(k, tostring(v))
    end
  end
  print(table.concat(list, ","))
end
local value = run()
if type(value) == "function" then
  for _, t in ipairs({{left=1,right=2,extra=3}, {left=false,extra=4}}) do
    t.first = function() log[#log+1] = "first"; return 8,9 end
    local result,a,b = value(t)
    assert(a == 8 and b == 9)
    record(result)
  end
else
  record(value)
end
print(table.concat(log, ","))
"""


def lua_chunk(raw):
    binary = "".join(f"\\{b:03d}" for b in raw)
    return f'assert(loadstring("{binary}"))'


@pytest.mark.parametrize("release", ["luajit-v2.0", "luajit-fr1", "luajit-v2.1"])
@pytest.mark.parametrize("mode", ["debug", "strip"])
@pytest.mark.parametrize(
    "source",
    [
        GUARDED,
        NESTED,
        NESTED.replace(
            'name="sample",data=(function() return 3 end)()',
            'data=(function() return 3 end)(),name="sample"',
        ),
    ],
)
def test_preserve_template_slot_and_hash(release, mode, source):
    compiler = Compiler("luajit", release, mode)
    compiler.provenance()
    original = compiler.dump(source)
    restored = reconstruct(load(original), strict=True)
    recompiled = compiler.dump(restored.source)
    assert compare_chunks(load(original), load(recompiled)).status == "exact"
    vm = runtime(compiler)
    script = SCRIPT.replace("NORMALIZE", "" if release == "luajit-v2.0" else "table.sort(list)")
    loaded = execute(vm, script.replace("CHUNK", lua_chunk(original)).encode())
    written = execute(vm, script.replace("CHUNK", f"function() {restored.source} end").encode())
    assert execute(vm, script.replace("CHUNK", lua_chunk(recompiled)).encode()) == loaded
    if release == "luajit-v2.0":
        direct = execute(vm, script.replace("CHUNK", f"function() {source} end").encode())
        assert written == direct
        script = SCRIPT.replace("NORMALIZE", "table.sort(list)")
        loaded = execute(vm, script.replace("CHUNK", lua_chunk(original)).encode())
        written = execute(vm, script.replace("CHUNK", f"function() {restored.source} end").encode())
    assert written == loaded
    if source == GUARDED:
        assert b"first,f1,f2,g3,first,g4" in written[0]


@pytest.mark.parametrize(
    "source, store, key",
    [
        ("local t={a=f(1), [g(2)]=9, flag=true}; return t", "[g(2)] = 9", "flag"),
        ("local t={a=f(1), a=g(2), flag=true}; return t", ".a = g(2)", "a"),
    ],
)
def test_preserve_potential_key_overwrite(source, store, key):
    compiler = Compiler("luajit", "luajit-v2.0", "strip")
    compiler.provenance()
    original = compiler.dump(source)
    restored = reconstruct(load(original), strict=True)
    assert store in restored.source
    assert compare_chunks(load(original), compiler.compile(restored.source)).status == "exact"
    script = """
local run = CHUNK
local log = ""
function f(x) log = log .. "f" .. x; return false end
function g(x) log = log .. "g" .. x; return "KEY" end
local t = run()
local keys = ""
for k in pairs(t) do keys = keys .. k .. "," end
print(log, #t, tostring(t.a), tostring(t.flag), keys)
"""
    script = script.replace("KEY", key)
    vm = runtime(compiler)
    expected = execute(vm, script.replace("CHUNK", lua_chunk(original)).encode())
    assert expected[0].startswith(b"f1g2\t0\t")
    assert (
        execute(vm, script.replace("CHUNK", f"function() {restored.source} end").encode())
        == expected
    )
