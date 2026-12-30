"""A later closure can capture a parameter after a completed field store."""

import pytest
from build_dialects import HISTORICAL, NATIVE_JIT, OUT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct, references


@pytest.mark.parametrize("profile", [*NATIVE_JIT, *HISTORICAL])
def test_conditional_store_before_parameter_capture(profile):
    if not (OUT / profile / "build.json").is_file():
        pytest.skip("optional LuaJIT writer")
    writer = Compiler("luajit", profile, "strip")
    source = """
return function(t,a,b)
    t[a]=t[a] or {}
    t.a=t.a or {}
    t[a][b]=t[a][b] or {}
    local get=function() return t[a][b] end
    return function() return get end
end
"""
    original = writer.compile(source)
    result = reconstruct(original, strict=True)
    assert compare_chunks(original, writer.compile(result.source)).status == "exact"
    refs = references(original)["functions"][1]["references"]
    assert {r["target"] for r in refs if r["role"] == "capture"} == {"R0", "R1", "R2", "R3"}
    for text in (source, result.source):
        harness = f"""
local t={{}}
local f=(function()
{text}
end)()
local result=f(t,"a","b")()()
assert(type(result)=="table" and result==t.a.b)
"""
        assert execute(runtime(writer), harness.encode()) == (b"", b"")
