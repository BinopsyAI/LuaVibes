"""Register-frame evidence for saved and tested values."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

CASES = [
    """local a,b=...
return function(row)
    a=row.foo=='Y'
    b=row.bar=='Y'
    return false
end""",
    """local result
return function()
  local ref=loadref('list')
  result={}
  ref.group.save(function(v) result[v.key]=v end)
  return result
end""",
    """local api=...
return function(old,row)
  if row then
    local v=api.get('x',row) or {}
    old=v.key or old
  end
  return old
end""",
    """local api=...
return function(old,row)
  if row then
    old=(api.get('x',row) or {}).key or old
  end
  return old
end""",
    """local api=...
return function(old,row)
  if (api.get('x',row) or {}).key~=0 then
    use(old)
  end
end""",
    """local api=...
return function(row)
  local a=api.get('x',row) or {}
  if a.key~=0 then
    use(a)
  end
end""",
    """local api=...
return function(row)
  if (api.get('x',row) or {}).key then
    use(row)
  end
end""",
    """local api=...
return function(row)
  local v=api.get(row)
  if v then
    row.saved=true
    row.old=false
    row.done=0
    if row.key then use(row) end
  end
end""",
    """local api=...
return function(row)
  if api.get(row) then
    row.saved=true
    row.old=false
    row.done=0
    if row.key then use(row) end
  end
end""",
]


HARNESS = """
local calls={}
local function note(s) calls[#calls+1]=s end
function use(x) note(type(x)) end
local items={
    false,
    {key=false},
    {key=0},
    {key=17},
    setmetatable({}, {__index=function() note("read"); return 9 end}),
}
local api={get=function(tag,idx) note("get"); return items[idx],42 end}
local function build(...)
SOURCE
end
local f=build(api)
for i=1,#items do INVOKE end
print(table.concat(calls,","))
"""

DRIVERS = [
    """
local function build(...)
SOURCE
end
local f=build()
local row=setmetatable({}, {__index=function(_,k)print(k);return 'Y' end})
assert(f(row)==false)
""",
    """
function loadref(t)
   return {group={save=function(cb) cb({key=3}) end}}
end
local function build(...)
SOURCE
end
local f=build()
assert(f()[3].key==3)
""",
]


def recover(source, driver, profile):
    cc = Compiler(
        "puc" if profile == "5.1.5" else "luajit" if profile.startswith("luajit") else "lnum",
        profile,
        "strip",
    )
    cc.provenance()
    before = cc.compile(source)
    result = reconstruct(before, strict=True)
    assert grade(cc, before, result) == "exact", result.source
    expected, after = [
        execute(runtime(cc), driver.replace("SOURCE", body).encode())
        for body in (source, result.source)
    ]
    assert not after[1] and expected == after
    return result.source


@pytest.mark.parametrize("profile", ["luajit-v2.0", "luajit-fr1", "luajit-v2.1"])
@pytest.mark.parametrize("kind", range(7))
def test_tested_and_saved_receivers(profile, kind):
    if kind < 2:
        program = DRIVERS[kind]
    else:
        call = "print(f('old',i))" if kind < 4 else "f('old',i)" if kind == 4 else "f(i)"
        program = HARNESS.replace("INVOKE", call)
    source = recover(CASES[kind], program, profile)
    if kind in (2, 3):
        assert ("local r2 =" in source) == (kind == 2)


@pytest.mark.parametrize("kind", [7, 8])
@pytest.mark.parametrize("profile", ["5.1.5", "lnum32", "lnum32-float", "lnum64"])
def test_call_result_survives_lower_field_updates(kind, profile):
    recover(
        CASES[kind],
        """
local api={get=function(row) return row.enabled end}
local function build(...)
SOURCE
end
local f=build(api)
local events={}
function use(t) events[#events+1]='use' end
for i=1,3 do
    local row=setmetatable({enabled=i~=1,key=i==3},{__newindex=function(_,k,v) events[#events+1]=k end})
    f(row)
end
assert(table.concat(events,',')=='saved,old,done,saved,old,done,use')
""",
        profile,
    )
