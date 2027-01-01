"""Evaluation order when a LuaJIT field update contains a lazy concatenation."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

DRIVER = """
local events={}
local function log(k) events[#events+1]=k end
local fallback=setmetatable({},{__index=function(self,k) log(k); return 'end' end})
local function prefix(s) log('call'); return s..'/', 'ignored' end
local update=make(prefix,fallback)
local row=setmetatable({},{__index=function(_,k)
  log(k)
  return false
end})
local value=setmetatable({},{__index=function(_,k)
  log(k)
  return nil
end})
local r=update(value,row)
assert(row==r and row[KEY]=='x/end' and table.concat(events,',')==EXPECTED)
row[KEY]=0
events={}
update(value,row)
assert(row[KEY]==0 and #events==0)
row[KEY]=nil
value.more='tail'
update(value,row)
assert(row[KEY]=='x/tail' and table.concat(events,',')==SECOND)
"""


@pytest.fixture(params=["luajit-fr1", "luajit-v2.1", "luajit-v2.0", "luajit-2.0-2024-01-fr1"])
def writer(request, mode):
    cc = Compiler("luajit", request.param, mode)
    cc.provenance()
    return cc


def compare(cc, source, driver):
    chunk = cc.compile(source)
    rebuilt = reconstruct(chunk, strict=True)
    assert grade(cc, chunk, rebuilt) == "exact", rebuilt.source
    for body in (source, rebuilt.source):
        script = f"local function make(...)\n{body}\nend\n{driver}"
        assert execute(runtime(cc), script.encode()) == (b"", b"")


@pytest.mark.parametrize("mode", ["debug", "strip"])
@pytest.mark.parametrize("key", ["text", "next-value"])
@pytest.mark.parametrize("keep", [False, True])
def test_nested_suffix(writer, key, keep):
    name = "." + key if key.isidentifier() else '["' + key + '"]'
    field = f"r{name}"
    if keep:
        operation = f"local x={field};if not x then x=prefix('x')..(v.more or opts.suffix) end;{field}=x;r.tag='tag';return r,x"
    else:
        operation = f"{field}={field} or prefix('x')..(v.more or opts.suffix);r.tag='tag';return r"
    source = f"local prefix,opts=...;return function(v,r) {operation} end"
    driver = (
        DRIVER.replace("KEY", repr(key))
        .replace("EXPECTED", repr(key + ",call,more,suffix"))
        .replace("SECOND", repr(key + ",call"))
    )
    compare(writer, source, driver)


@pytest.mark.parametrize("mode", ["debug", "strip"])
@pytest.mark.parametrize("other", [False, True])
def test_last_field_before_return(writer, other):
    key = "source" if other else "text"
    source = f"""local prefix,opts=...
return function(v,r)
 r.text=r.{key} or prefix('x')..(v.more or opts.suffix)
 return r
end"""
    driver = """
local calls=0
local update=make(function(s)calls=calls+1;return s end,{suffix='s'})
local row={KEY='old'}
assert(update({},row)==row and row.text=='old' and calls==0)
row.KEY=nil
assert(update({},row).text=='xs' and calls==1)
""".replace("KEY", key)
    compare(writer, source, driver)


@pytest.mark.parametrize("mode", ["debug", "strip"])
def test_scratch_slot_after_literal_key(writer):
    compare(
        writer,
        """local defaults=...
        return function(t, label, n)
          t["user-label"] = label
          t["item-count"] = n or 0
          t["item-kind"] = defaults.kind
          t["was-empty"] = false
        end""",
        """
        local apply=make({kind="block"})
        local t={}
        apply(t,"demo",false)
        assert(t["item-count"]==0 and t["item-kind"]=="block")
        apply(t,"title",8)
        assert(t["user-label"]=="title" and t["item-count"]==8 and t["was-empty"]==false)
        """,
    )
