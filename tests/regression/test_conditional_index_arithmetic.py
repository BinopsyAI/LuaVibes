from __future__ import annotations

import json

import pytest
from pattern_compilers import Compiler
from runtime_engines import engine_path
from validate import execute

import luavibes

BASE = 'local t,f,v=...; if v then t.n=t.n+v[f.ok and "a" or "b"] else log(v) end;return t'
NATIVE_LAYOUT = (
    "local a,b,c,d,e,g,h,f,t,j,k,l,m,n,o,v=...; "
    'keep("x","y","z","n","w"); ' + BASE.split("; ", 1)[1]
)
CAPTURE = "local t,f,v=...; local move=function(x,y) t=x; v=y end; handoff(move); "
CAPTURED = CAPTURE + BASE.split("; ", 1)[1]
SAVED_ADDRESS = (
    CAPTURE + 'if v then local dst=t; dst.n=t.n+v[f.ok and "a" or "b"] else log(v) end; return t'
)
BOUND_OPERANDS = (
    'local t,f,v=...; if v then local old=t.n; local key=f.ok and "a" or "b"; '
    "t.n=old+v[key] else log(v) end;return t"
)

ALIAS_PROBE = """
local function run(ok, skip)
    local trace = {}
    local offset = 4
    local t = setmetatable({}, {
        __index = function(_, key)
            trace[#trace + 1] = "read:" .. key
            if key == "n" then return offset end
            if key == "a" then return 2 end
            return 5
        end,
        __newindex = function(self, key, value)
            trace[#trace + 1] = "write:" .. key
            rawset(self, key, value)
        end,
    })
    local guard = setmetatable({}, {
        __index = function(_, key)
            trace[#trace + 1] = "guard:" .. key
            offset = 100
            return ok
        end,
    })
    log = function(value) trace[#trace + 1] = "log:" .. tostring(value) end
    local v = t
    if skip then v = false end
    assert(target(t, guard, v) == t)
    print(tostring(rawget(t, "n")) .. ":" .. table.concat(trace, ","))
end
run(true, false)
run(false, false)
run(false, true)
"""

CAPTURE_PROBE = """
local function run(ok)
    local trace = {}
    local move
    local function traced_table(label, fields)
        return setmetatable({}, {
            __index = function(_, key)
                trace[#trace + 1] = label .. ":read:" .. key
                return fields[key]
            end,
            __newindex = function(self, key, value)
                trace[#trace + 1] = label .. ":write:" .. key
                rawset(self, key, value)
            end,
        })
    end
    handoff = function(callback) move = callback end
    local t = traced_table("old-target", {n = 4})
    local new_t = traced_table("new-target", {n = 100})
    local v = traced_table("old-values", {a = 10, b = 20})
    local new_v = traced_table("new-values", {a = 5, b = 6})
    local guard = setmetatable({}, {
        __index = function(_, key)
            trace[#trace + 1] = "guard:" .. key
            move(new_t, new_v)
            return ok
        end,
    })
    assert(target(t, guard, v) == new_t)
    print(tostring(rawget(t, "n")) .. ":" .. tostring(rawget(new_t, "n")) ..
          ":" .. table.concat(trace, ","))
end
run(true)
run(false)
"""


@pytest.fixture(scope="module")
def compiler() -> Compiler:
    compiler = Compiler("lnum", "lnum32", "strip")
    compiler.provenance()
    return compiler


def run(source: str, probe: str) -> list[str]:
    script = f"local target = assert(loadstring({json.dumps(source)}))\n{probe}"
    stdout, stderr = execute([str(engine_path("lnum32")), "-"], script.encode())
    assert not stderr
    return stdout.decode().splitlines()


def test_conditional_index_arithmetic_round_trips(compiler: Compiler) -> None:
    chunk = compiler.dump(NATIVE_LAYOUT)
    recovered = luavibes.decompile(luavibes.load(chunk))
    assert "r8.n = r8.n + r15[" in recovered
    assert compiler.dump(recovered) == chunk


def test_aliases_keep_lookup_order(compiler: Compiler) -> None:
    recovered = luavibes.decompile(compiler.compile(BASE))
    expected = [
        "6:read:n,guard:ok,read:a,write:n",
        "9:read:n,guard:ok,read:b,write:n",
        "nil:log:false",
    ]
    assert run(BASE, ALIAS_PROBE) == run(recovered, ALIAS_PROBE) == expected


def test_captured_receivers_keep_late_reads(compiler: Compiler) -> None:
    original = compiler.compile(CAPTURED)
    recovered = luavibes.decompile(original)
    rebuilt = compiler.compile(recovered)
    assert (rebuilt.main.code, rebuilt.main.constants, rebuilt.main.stack) == (
        original.main.code,
        original.main.constants,
        original.main.stack,
    )
    expected = [
        "nil:9:old-target:read:n,guard:ok,new-values:read:a,new-target:write:n",
        "nil:10:old-target:read:n,guard:ok,new-values:read:b,new-target:write:n",
    ]
    assert run(CAPTURED, CAPTURE_PROBE) == run(recovered, CAPTURE_PROBE) == expected


def test_explicit_bindings_remain_separate(compiler: Compiler) -> None:
    chunk = compiler.dump(BOUND_OPERANDS)
    recovered = luavibes.decompile(luavibes.load(chunk))
    assert "local r3 = r0.n" in recovered
    assert "r0.n = r3 + r2[r4]" in recovered
    assert compiler.dump(recovered) == chunk


def test_saved_address_keeps_its_original_receiver(compiler: Compiler) -> None:
    recovered = luavibes.decompile(compiler.compile(SAVED_ADDRESS))
    expected = [
        "9:nil:old-target:read:n,guard:ok,new-values:read:a,old-target:write:n",
        "10:nil:old-target:read:n,guard:ok,new-values:read:b,old-target:write:n",
    ]
    assert run(SAVED_ADDRESS, CAPTURE_PROBE) == run(recovered, CAPTURE_PROBE) == expected
