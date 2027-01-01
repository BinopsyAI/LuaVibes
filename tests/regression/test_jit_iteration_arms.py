import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct

SHARED = """local api, conf, list, sink, check, store = ...
return function(k,v,t)
  if k~=conf.tag then return sink:other(k,v,t) end
  for i,obj in pairs(t) do
    if i==conf.first then
      local a=api:get(conf.tag,k,'other')
      if not a then return false,'no' end
      local b=check(store[a].field,'x',{key=k, value=obj})
      if not b then return false,'bad' end
    elseif i==conf.kind then
      local a=api:get(conf.tag,k,'a')
      if not a then return false,'a' end
      local b=api:get(conf.tag,k,'b')
      if not b then return false,'b' end
      if obj=='abc' then sink:add('k',function(x) return a,b,x end) else sink:update(a) end
      sink:done()
      api.done=true
     end
  end
  return true
end"""

PROFILES = ("luajit-v2.0", "luajit-fr1", "luajit-v2.1")
SHARED_RUNTIME = """
local captured = {}
local conf = {tag = "tag", first = 1, kind = 2}
local options = {}
local api = {}
local sink = {}
local check_count, done_count = 0, 0
local store = {ref = {field = "marker"}}
function api:get(tag, k, field)
  assert(self == api and tag == "tag" and k == "tag")
  if options[field] == false then return false end
  if field == "other" then return "ref" end
  return {field = field, round = options.round}
end
function sink:other(k, v, t)
  assert(self == sink and k == "skip" and v == "v" and t == "t")
  return 4, 5, 6
end
function sink:add(k, fn)
  assert(self == sink and k == "k")
  captured[#captured+1] = fn
  if options.consecutive then
    conf.kind = conf.kind + 1
    options.round = options.round + 1
  end
end
function sink:update(a)
  assert(self == sink and a.field == "a" and a.round == 3)
end
function sink:done()
  assert(self == sink)
  done_count = done_count + 1
end
local function check(field, mark, args)
  assert(field == "marker" and mark == "x" and args.key == "tag" and args.value == "item")
  check_count = check_count + 1
  return options.check ~= false
end
local f = build(api, conf, {}, sink, check, store)
local a,b,c = f("skip", "v", "t")
assert(a == 4 and b == 5 and c == 6)
for round = 1,3 do
  options.round = round
  assert(f("tag", nil, {"item", round == 3 and "different" or "abc"}))
end
assert(api.done and check_count == 3 and done_count == 3 and #captured == 2)
for i = 1,2 do
  local a,b,c = captured[i](i + 10)
  assert(a.round == i and b.round == i and a.field == "a" and b.field == "b" and c == i + 10)
end
options.other = false
local ok, reason = f("tag", nil, {"item"})
assert(ok == false and reason == "no")
options.other = nil
options.check = false
ok, reason = f("tag", nil, {"item"})
assert(ok == false and reason == "bad")
options.check = nil
options.a = false
ok, reason = f("tag", nil, {"item", "abc"})
assert(ok == false and reason == "a")
options.a = nil
options.b = false
ok, reason = f("tag", nil, {"item", "abc"})
assert(ok == false and reason == "b")
assert(done_count == 3 and #captured == 2)
options.b = nil
options.consecutive = true
options.round = 10
conf.first = 0
conf.kind = 1
assert(f("tag", nil, {"abc", "abc", "abc"}))
assert(#captured == 5 and done_count == 6)
for i = 3,5 do
  local a,b = captured[i]()
  assert(a.round == i + 7 and b.round == i + 7)
end
"""

NEGATIVE_RUNTIME = """
local funcs={}
local lib={}
function lib:get(k,i)
  assert(k=='key')
  return {i=i}
end
local f=build(lib, function(fn) funcs[#funcs+1]=fn end)
f({1,2,3,4},'key')
assert(#funcs==4)
for i=1,4 do
  assert(funcs[i]().i==(i % 2 == 0 and 4 or i))
  for j=1,i-1 do assert((funcs[i]()==funcs[j]())==(i % 2 == 0 and j % 2 == 0)) end
end
"""

MUTABLE_AND_FRESH = """
local lib, save = ...
return function(list, key)
  local a = lib:get(key, 0)
  for i in ipairs(list) do
    if i % 2 == 0 then
      save(function() return a end)
      a=lib:get(key,i)
    else
      local a = lib:get(key,i)
      save(function() return a end)
    end
  end
end
"""


def recover(release, source, driver):
    compiler = Compiler("luajit", release, "strip")
    before = compiler.compile(source)
    result = reconstruct(before, strict=True)
    for version in (source, result.source):
        assert execute(
            runtime(compiler),
            ("local build=function(...)\n" + version + "\nend\n" + driver).encode(),
        ) == (b"", b"")
    return compiler, before, result.source


@pytest.mark.parametrize("release", PROFILES)
@pytest.mark.parametrize("mode", ["shared", "nested-elseif", "numeric"])
def test_trailing_elseif_captures(release, mode):
    source = SHARED
    if mode == "nested-elseif":
        source = source.replace(
            "elseif i==conf.kind", "elseif i==5 then sink:done()\n    elseif i==conf.kind"
        )
    if mode == "numeric":
        source = source.replace("for i,obj in pairs(t) do", "for i=1,#t do\n    local obj=t[i]")
    compiler, before, recovered = recover(release, source, SHARED_RUNTIME)
    assert "_cell" not in recovered
    assert recovered.count(":get(") == 3
    assert compare_chunks(before, compiler.compile(recovered)).status == "exact"


@pytest.mark.parametrize("release", PROFILES)
@pytest.mark.parametrize("arm_local", [False, True], ids=["loop-local", "else-local"])
def test_external_mutable_capture_and_fresh_arm_captures(release, arm_local):
    source = MUTABLE_AND_FRESH
    if not arm_local:
        source = source.replace(
            "    if i % 2 == 0", "    local b = lib:get(key,i)\n    if i % 2 == 0"
        ).replace(
            "      local a = lib:get(key,i)\n      save(function() return a end)",
            "      save(function() return b end)",
        )
    compiler, before, recovered = recover(release, source, NEGATIVE_RUNTIME)
    assert compare_chunks(before, compiler.compile(recovered)).status == "exact"
