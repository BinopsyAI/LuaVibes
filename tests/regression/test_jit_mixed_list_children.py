"""A child record may be compiled before the parent's dense list template."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct


@pytest.mark.parametrize(
    "profile",
    [
        "luajit-2.0-2024-01-fr1",
        "luajit-2024-01-fr1",
        "luajit-2024-01-fr2",
        "luajit-v2.0",
        "luajit-v2.1",
    ],
)
@pytest.mark.parametrize("mode", ["debug", "strip"])
@pytest.mark.parametrize("list_first", [True, False])
def test_list_child_templates(profile, mode, list_first):
    cc = Compiler("luajit", profile, mode)
    cc.provenance()
    rows = []
    for i in range(1, 4):
        row = f"x={{n={i}}}, y={{n={i + 1}}}"
        if i > 1:
            row = f"'{i}',{row}" if list_first else f"{row},'{i}'"
        rows.append("{" + row + "}")
    source = "local rows={" + ",".join(rows) + "}\nrows.go=function()return 1 end\nreturn rows"
    original = cc.compile(source)
    result = reconstruct(original, strict=True)
    assert grade(cc, original, result) == "exact", result.source
    live = reconstruct(original, strict=True, jit_live_tables=True)
    checks = """
local t=(function() SOURCE end)()
assert(#t==3 and t.go()==1)
for i=1,3 do
 local v=t[i]
 assert(v.x.n==i and v.y.n==i+1)
 if i>1 then assert(v[1]==tostring(i)) end
end
assert(t[1].y~=t[2].x and t[2].y~=t[3].x)
"""
    for text in {source, result.source, live.source}:
        assert execute(runtime(cc), checks.replace("SOURCE", text).encode()) == (b"", b"")


@pytest.mark.parametrize("profile", ["luajit-2.0-2024-01-fr1", "luajit-2024-01-fr1"])
@pytest.mark.parametrize("mode", ["debug", "strip"])
def test_mixed_template_escapes(profile, mode):
    cc = Compiler("luajit", profile, mode)
    cc.provenance()
    source = """local first={x=0,y=0}
local obj={x={n=1},'tag'}
watch(obj)
obj.y={n=2}
return obj,first"""
    chunk = cc.compile(source)
    result = reconstruct(chunk, strict=True)
    assert grade(cc, chunk, result) == "exact", result.source
    check = """
local seen
function watch(t) seen=t;assert(t[1]=='tag' and t.x.n==1 and t.y==nil) end
local row,other=(function() SOURCE end)()
assert(row==seen and row.y.n==2 and other.y==0)
"""
    assert execute(runtime(cc), check.replace("SOURCE", result.source).encode()) == (b"", b"")
