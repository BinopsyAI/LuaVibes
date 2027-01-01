"""Recover a LuaJIT call and fallback before the receiver is saved for a method."""

import pytest
from build_dialects import HISTORICAL, NATIVE_JIT, OUT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct


@pytest.fixture(params=[*NATIVE_JIT, *HISTORICAL])
def compiler(request, mode):
    if not (OUT / request.param / "build.json").is_file():
        pytest.skip("optional LuaJIT writer")
    return Compiler("luajit", request.param, mode)


@pytest.mark.parametrize("mode", ("debug", "strip"))
@pytest.mark.parametrize("result", ("return b,c", "return {x=convert(b),y=convert(c)}"))
def test_call_and_literal_fallback_before_joined_receiver(compiler, mode, result):
    source = f"""
local a, b, c
a = lib.get("a") or ""
b = a:find("b")
c = lib.get("c")
{result}
"""
    original = compiler.compile(source)
    rebuilt = reconstruct(original, strict=True)
    assert 'lib.get("a") or ""' in rebuilt.source
    assert compare_chunks(original, compiler.compile(rebuilt.source)).status == "exact"
    if mode == "strip":
        assert compiler.dump(rebuilt.source) == compiler.dump(source)


@pytest.mark.parametrize("mode", ("debug", "strip"))
@pytest.mark.parametrize("live", (False, True))
def test_call_binding_whose_scope_reaches_method_is_retained(compiler, mode, live):
    result = "return b, c, saved" if live else "return b, c"
    source = f"""
local a, b, c
local saved = lib.get("a")
a = saved or ""
b = a:find("b")
c = lib.get("c")
{result}
"""
    original = compiler.compile(source)
    rebuilt = reconstruct(original, strict=True)
    assert 'lib.get("a") or ""' not in rebuilt.source
    assert compare_chunks(original, compiler.compile(rebuilt.source)).status == "exact"


@pytest.mark.parametrize("mode", ("debug", "strip"))
def test_call_before_joined_receiver_preserves_runtime_order(compiler, mode):
    source = """
local a, b, c
a = lib.get("a") or ""
b = a:find("b")
c = lib.get("c")
return {x=convert(b),y=convert(c)}
"""
    rebuilt = reconstruct(compiler.compile(source), strict=True)
    assert 'lib.get("a") or ""' in rebuilt.source
    harness = """
local trace, input
local receiver
receiver = setmetatable({}, {__index = function(self, key)
    assert(self == receiver and key == "find")
    trace[#trace+1] = "index"
    return function(value, needle)
        assert(value == receiver and needle == "b")
        trace[#trace+1] = "method"
        return 2, 3
    end
end})
lib = setmetatable({}, {__index = function(_, key)
    assert(key == "get")
    trace[#trace+1] = "get"
    return function(key)
        trace[#trace+1] = key
        if key == "a" then return input, "ignored" end
        assert(key == "c")
        return 7, "ignored"
    end
end})
function convert(value)
    trace[#trace+1] = tostring(value)
    return value
end
for mode = 1, 3 do
    trace = {}
    if mode == 2 then input = false end
    if mode == 3 then input = receiver end
    local t = test()
    assert(t.y == 7)
    if mode == 3 then
        assert(t.x == 2)
        assert(table.concat(trace, ",") == "get,a,index,method,get,c,2,7")
    else
        assert(t.x == nil)
        assert(table.concat(trace, ",") == "get,a,get,c,nil,7")
    end
end
"""
    for body in (source, rebuilt.source):
        script = "local function test()\n" + body + "\nend\n" + harness
        assert execute(runtime(compiler), script.encode()) == (b"", b"")
