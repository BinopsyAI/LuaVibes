"""Check table construction and later writes against the source VM."""

from __future__ import annotations

import pytest
from build_dialects import NATIVE_JIT, OUT
from check_dialects import check_jit
from targets import RELEASES
from test_review import compare

ORDERED_FIELDS = """
local function value(x) print('value',x) return x end
local function key() print('key') return 'x' end
local a={x=value(1)}
a.x=7
local b={[key()]=value(2)}
b.x=8
local c={[1]=value(3)}
c[1.0]=9
local d={x=value(4)}
d.x=nil
local function init(...) return {x=nil,...} end
local e=init(5,nil,6)
print(a.x,b.x,c[1],d.x,e.x,e[1],e[2],e[3])
"""


@pytest.mark.parametrize("version", RELEASES)
@pytest.mark.parametrize(
    "source",
    [
        "local function key() print('key') return 1 end; "
        "local t={2,3}; t.flag=7; t[key()]=4; print(t[1],t[2],t.flag)",
        "local t={2,3}; t[2.0]=4; t[2]=t[2]+1; print(t[2])",
        "local t={" + ",".join(map(str, range(1, 53))) + "}; "
        "t[51]=99; print(t[1],t[50],t[51],t[52])",
        "local t={" + ",".join(map(str, range(1, 51))) + ",[1]=99,51,52}; "
        "print(t[1],t[50],t[51],t[52])",
        ORDERED_FIELDS,
    ],
    ids=["computed-index", "float-index", "partial-flush", "mixed-constructor", "ordered-fields"],
)
def test_indexed_writes(version: str, source: str) -> None:
    compare(version, source)


@pytest.mark.parametrize("kind", NATIVE_JIT)
def test_template_fields_cannot_bypass_dynamic_writes(kind: str) -> None:
    if not (OUT / kind / "luajit").is_file():
        pytest.skip("Optional pinned LuaJIT compiler is unavailable")
    source = ORDERED_FIELDS + "local t={x=1LL}; t.x=7; print(t.x)"
    assert check_jit(kind, source.encode()) == 2


@pytest.mark.parametrize("kind", NATIVE_JIT)
def test_explicit_nil_field_retains_its_key(kind: str) -> None:
    from validate import execute

    from luavibes import decompile, load
    from luavibes.jit.reader import JitPrototype, Table

    exe = OUT / kind / "luajit"
    if not exe.is_file():
        pytest.skip("Optional pinned LuaJIT compiler is unavailable")
    source = b"local t={}; t.abc=nil; t.x=2; print(t.x)"
    for strip in ("true", "false"):
        compiler = [
            str(exe),
            "-joff",
            "-e",
            f'local f=assert(loadstring(io.read("*a"),"=test"));io.write(string.dump(f,{strip}))',
        ]
        original = load(execute(compiler, source)[0])
        rebuilt = load(execute(compiler, decompile(original).encode())[0])
        assert isinstance(rebuilt.main, JitPrototype)
        objects = rebuilt.main.objects
        assert b"abc" in objects or any(
            key == b"abc" for obj in objects if isinstance(obj, Table) for key, _ in obj.pairs
        )
