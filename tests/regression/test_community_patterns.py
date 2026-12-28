"""Small independently written examples of patterns observed during the public survey."""

from __future__ import annotations

import math

import pytest
from build_dialects import OUT
from build_luau import TEST_VM, matches
from check_luau import compile_program
from targets import ARTIFACTS
from validate import execute

from luavibes import ReconstructionError, compare_chunks, load, load_luau, reconstruct, verify


def test_lua52_constant_nan_survives_source_verification() -> None:
    luac = ARTIFACTS / "x86_64/5.2/luac"
    s = b"local x=1e400*0;print(x~=x)"
    c = load(execute([str(luac), "-s", "-o", "-", "-"], s)[0])
    assert any(isinstance(x, float) and math.isnan(x) for x in c.main.constants)
    r = reconstruct(c)
    assert verify(c, r, compiler=luac).passed
    assert execute([str(luac.with_name("lua")), "-"], r.source.encode())[0] == b"true\n"


@pytest.mark.parametrize("tag", ("luajit-v2.0", "luajit-v2.1"))
def test_infinite_jit_imaginary_literals(tag: str) -> None:
    luajit = OUT / tag / "luajit"
    if not luajit.exists():
        pytest.skip("optional LuaJIT compiler")
    driver = 'local f=assert(loadstring(io.read("*a")));io.write(string.dump(f,true))'
    data = execute([str(luajit), "-joff", "-e", driver], b"return 1e400i, -1e400i")[0]
    c = load(data)
    result = reconstruct(c)
    assert "1e400i" in result.source and "-1e400i" in result.source
    assert verify(c, result, compiler=luajit).passed


def compile_luau(text: bytes, debug: bool):
    if not matches("0.751"):
        pytest.skip("optional Luau compiler")
    return load_luau(compile_program(14, text, (1, 2 if debug else 0, 0))[0])


@pytest.mark.parametrize("debug", [False, True])
@pytest.mark.parametrize(
    "source",
    [
        b"""local function values() print("values") return true,nil,4,nil end
local function f(callback) return assert(callback()) end
print(f(values))""",
        b"""local function values() print("values") return 6,-4,3 end
local function f(callback) return math.max(callback()) end
print(f(values))""",
        b"""local function f(...)
    return math.min(...)
end
print(f(4,5,3))""",
        b"""local function f(t)
local n=0
for k,v in ipairs(t) do
    for i=1,v do n+=i end
    break
end
return n end
print(f({4,8}))""",
        b"""local function f(t)
for i,v in ipairs(t) do
    for k in pairs(v) do continue end
end
return 17 end
print(f({{3,4}}))""",
        b"""local function f(b)
local n=0
if b then for i=1,6 do n+=i end else n+=24 end
return n end
print(f(true),f(false))""",
        b"""local function f()
    local x=7
    x+=10
    return x
end
print(f())""",
    ],
)
def test_luau_evaluation_order_and_loops(source: bytes, debug: bool) -> None:
    if not matches("0.751", runtime=True):
        pytest.skip("optional Luau reference VM")
    c = compile_luau(source, debug)
    r = reconstruct(c)
    cmd = [str(TEST_VM / "runtime")]
    assert execute(cmd, source) == execute(cmd, r.source.encode())
    if "table.pack" in r.source:
        assert "table.unpack" in r.source and ".n)" in r.source
        with pytest.raises(ReconstructionError, match="standard-helper"):
            r.require_strict()


def test_missing_observable_number_is_a_mismatch() -> None:
    a = compile_luau(b"local x=23;print(x)", True)
    b = compile_luau(b"local x=42;print(x)", True)
    assert compare_chunks(a, b).status == "mismatch"


@pytest.mark.parametrize("version", ["2.4", "2.5", "3.0"])
@pytest.mark.parametrize("debug", [False, True])
def test_old_adjust_arity(version: str, debug: bool) -> None:
    from build_legacy import TARGETS
    from build_legacy import matches as legacy_built
    from check_legacy import compile_source

    from luavibes import functions

    target = TARGETS["x86" if version == "2.4" else "x86_64"]
    if not legacy_built(version, target):
        pytest.skip("historical tool not built")
    source = b"function f(a,b) return a+b end\nfunction obj:m(a,b) return a,b end"
    raw, _ = compile_source(version, target, source, ["-d"] if debug else [])
    assert [f["params"] for f in functions(load(raw))["functions"]] == [0, 2, 3]


@pytest.mark.parametrize("version", ["3.1", "3.2.1", "3.2.2", "4.0", "4.0.1"])
def test_old_capture_slots(version: str) -> None:
    from build_legacy import TARGETS
    from build_legacy import matches as legacy_built
    from check_legacy import compile_source

    from luavibes import functions, references

    target = TARGETS["x86_64"]
    if not legacy_built(version, target):
        pytest.skip("historical tool not built")
    src = b"function f(x,y) return function() return %x+%y end end"
    c = load(compile_source(version, target, src, [])[0])
    assert functions(c)["functions"][2]["upvalues"] == 2
    assert [x["target"] for x in references(c)["functions"][2]["references"]] == ["U0", "U1"]
