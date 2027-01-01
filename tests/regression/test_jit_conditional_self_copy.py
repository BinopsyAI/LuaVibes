"""A threaded test distinguishes an assignment from a statement guard."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

SOURCE = """
local result, source, key, mode, value
result = {}
source = api:list("foo")
for idx, r in ipairs(source) do
  key = r.x
  mode = r.y
  value = r.z
  if mode == "mode" then
    BODY
  else
    value = transform(value)
  end
  if value then result[key] = value end
end
return result
"""

HARNESS = """
local calls={}
api={}
function api:list(k)
    assert(self==api and k=="foo")
    return {
        {x=1,y="mode",z=0},
        {x=2,y="mode",z=false},
        {x=3,y="mode",z=true},
        {x=4,y="mode"},
        {x=5,y="other",z="abc"},
        {x=6,y="mode",z=9}
    }
end
function pred(v)
    calls[#calls+1]="p"..tostring(v)
    return v~=9, true
end
function fallback(v)
    calls[#calls+1]="f"..tostring(v)
    return "default",99
end
function transform(v)
    calls[#calls+1]="t"..v
    return "t"..v
end
local function run()
SOURCE
end
local out=run()
for i=1,6 do print(i,type(out[i]),out[i]) end
print(table.concat(calls,","))
"""


@pytest.mark.parametrize("profile", ["luajit-v2.0", "luajit-fr1", "luajit-v2.1"])
@pytest.mark.parametrize(
    "body",
    [
        'value = (type(value) == "boolean") and value or nil',
        'value = pred(value) and value or "other"',
        "value = pred(value) and value or 0",
        "value = pred(value) and value or false",
        "value = pred(value) and value or fallback(value)",
        "value = (pred(value) or value) and nil",
        "value = (pred(value) or value) and fallback(value)",
        "if not pred(value) or not value then value = nil end",
        "if pred(value) or value then value = nil end",
        "value = pred(value) and key or nil",
    ],
)
def test_assign_or_guard(profile, body):
    cc = Compiler("luajit", profile, "strip")
    cc.provenance()
    original = SOURCE.replace("BODY", body)
    chunk = cc.compile(original)
    rebuilt = reconstruct(chunk, strict=True)
    assert grade(cc, chunk, rebuilt) == "exact", rebuilt.source
    if body.startswith("if "):
        assert "    if " in rebuilt.source
    else:
        assert "    if " not in rebuilt.source
    before, after = [
        execute(runtime(cc), HARNESS.replace("SOURCE", text).encode())
        for text in (original, rebuilt.source)
    ]
    assert before == after
    assert b"tabc" in after[0] and not after[1]
