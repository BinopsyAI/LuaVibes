"""Fold a completed constructor into its final global publication."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct

TABLE = "{left={a=value.x or f(), b=g(8, 9)}, right={s=4}, flag=true}"
HARNESS = """\
local trace = {}
local function log(s) trace[#trace + 1] = s end
for _, candidate in ipairs({false, 10}) do
    local backing = {}
    local env = setmetatable({
        value = setmetatable({}, {__index = function(_, k) log(k); return candidate end}),
        f = function() log("f"); return 3 end,
        g = function(x, y) log(x .. ":" .. y); return x + y end,
    }, {
        __index = backing,
        __newindex = function(_, k, v) log(k); backing[k] = v end,
    })
    local chunk = setfenv(function()
SOURCE
    end, env)
    local result = chunk()
    local table = backing.GLOBAL
    assert(table.left.a == (candidate or 3) and table.left.b == 17)
    assert(table.right.s == 4 and table.flag and backing.foo)
CHECK
end
print(table.concat(trace, "|"))
"""


@pytest.mark.parametrize("release", ("luajit-v2.0", "luajit-fr1", "luajit-v2.1"))
@pytest.mark.parametrize("mode", ("strip", "debug"))
@pytest.mark.parametrize("shape", ("direct", "do", "outer", "live", "captured"))
def test_publication(release, mode, shape):
    compiler = Compiler("luajit", release, mode)
    try:
        compiler.provenance()
    except FileNotFoundError:
        pytest.skip("optional compiler")
    check = "assert(backing.foo() == 7)"
    if shape == "direct":
        source = f"GLOBAL={TABLE}; function foo() return 7 end; foo()"
    elif shape == "do":
        source = f"do local temp={TABLE}; GLOBAL=temp end; function foo() return 7 end; foo()"
    elif shape == "outer":
        source = f"local outer = 7; GLOBAL={TABLE}; function foo() return outer end; foo()"
    elif shape == "live":
        source = f"local temp={TABLE}; GLOBAL=temp; function foo() return 7 end; foo(); return temp"
        check += "; assert(result == table)"
    else:
        source = f"local temp={TABLE}; GLOBAL=temp; function foo() return temp end; foo()"
        check = "assert(backing.foo() == table)"

    original = compiler.compile(source)
    reconstructed = reconstruct(original, strict=True).source
    harness = HARNESS.replace("CHECK", check)
    vm = runtime(compiler)
    expected = execute(vm, harness.replace("SOURCE", source).encode())
    assert expected == (b"x|f|8:9|GLOBAL|foo|x|8:9|GLOBAL|foo\n", b"")
    assert execute(vm, harness.replace("SOURCE", reconstructed).encode()) == expected
    if shape in ("live", "captured"):
        assert "GLOBAL = {" not in reconstructed
    recompiled = compiler.compile(reconstructed)
    assert compare_chunks(original, recompiled).status == "exact"
    if mode == "strip":
        assert original == recompiled
