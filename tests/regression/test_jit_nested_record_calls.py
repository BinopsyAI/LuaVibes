"""Recover nested calls in private LuaJIT constructor fields."""

from __future__ import annotations

import pytest
from build_dialects import OUT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import load, reconstruct


@pytest.fixture(params=["luajit-2.0-2024-01-fr1", "luajit-v2.0"])
def writer(request: pytest.FixtureRequest) -> Compiler:
    release = request.param
    if not (OUT / release / "build.json").is_file():
        pytest.skip("optional LuaJIT 2.0 compiler")
    compiler = Compiler("luajit", release, "strip")
    compiler.provenance()
    return compiler


@pytest.mark.parametrize(
    ("field", "label"),
    [("value", "label"), ('["child-node"]', '["node-label"]')],
    ids=["identifier-keys", "quoted-keys"],
)
def test_nested_call_in_private_record_argument(writer: Compiler, field: str, label: str) -> None:
    source = f"""
local lib = ...
return function(a, b)
    get("dummy").run({{kind="leaf", {field}=lib.build({{
        kind="inner", {label}=a or "default", value=b,
    }})}})
end
"""
    raw = writer.dump(source)
    recovered = reconstruct(load(raw), strict=True).source
    assert writer.dump(recovered) == raw


def test_nested_record_keeps_callee_lookups_before_fallback(writer: Compiler) -> None:
    source = """
local lib = ...
return function(a, fallback)
    get("dummy").run({kind="leaf", value=lib.build({
        kind="inner", label=a or fallback(), value=a,
    })})
end
"""
    raw = writer.dump(source)
    recovered = reconstruct(load(raw), strict=True).source
    assert writer.dump(recovered) == raw
    binary = "".join(f"\\{byte:03d}" for byte in raw)
    for make in (f'assert(loadstring("{binary}"))', f"(function(...) {recovered} end)"):
        harness = f"""
for _, a in ipairs({{false, "present"}}) do
    local events = {{}}
    local function log(s) events[#events + 1] = s end
    local function replaced() error("callee reloaded after fallback") end
    local runner = setmetatable({{}}, {{__index=function(_, key)
        assert(key == "run")
        log("run lookup")
        return function(record)
            log("run call")
            assert(record.kind == "leaf" and record.value == "built")
        end
    end}})
    local lib = setmetatable({{}}, {{__index=function(_, key)
        assert(key == "build")
        log("build lookup")
        return function(record)
            log("build call")
            assert(record.kind == "inner" and record.value == a)
            assert(record.label == (a or "fallback"))
            return "built"
        end
    end}})
    function get(name)
        assert(name == "dummy")
        log("get")
        return runner
    end
    local function fallback()
        log("fallback")
        runner.run, lib.build = replaced, replaced
        return "fallback"
    end
    local run = ({make})(lib)
    run(a, fallback)
    local expected = "get,run lookup,build lookup," ..
        (a and "" or "fallback,") .. "build call,run call"
    assert(table.concat(events, ",") == expected)
end
"""
        assert execute(runtime(writer), harness.encode()) == (b"", b"")


def test_nested_record_write_after_alias_publication(writer: Compiler) -> None:
    source = """
local lib = ...
return function(a, b)
    local record = {kind="leaf"}
    local alias = record
    save(alias)
    record.value = lib.build({kind="inner", label=a or "default", value=b})
    get("dummy").run(record)
end
"""
    raw = writer.dump(source)
    recovered = reconstruct(load(raw), strict=True).source
    binary = "".join(f"\\{byte:03d}" for byte in raw)
    for make in (f'assert(loadstring("{binary}"))', f"(function(...) {recovered} end)"):
        harness = f"""
local published
local lib = {{}}
function save(t)
    assert(t.kind == "leaf" and t.value == nil)
    published = t
    published.value = "saved"
end
function lib.build(record)
    assert(published.value == "saved")
    assert(record.kind == "inner" and record.label == "default" and record.value == 42)
    return "built"
end
function get(name)
    assert(name == "dummy")
    return {{run=function(t) assert(t == published and t.value == "built") end}}
end
local run = ({make})(lib)
run(false, 42)
"""
        assert execute(runtime(writer), harness.encode()) == (b"", b"")


def test_nested_record_keeps_explicit_callee_snapshot(writer: Compiler) -> None:
    source = """
local lib = ...
return function(a, b)
    local build = lib.build
    get("dummy").run({kind="leaf", value=build({
        kind="inner", label=a or "default", value=b,
    })})
end
"""
    raw = writer.dump(source)
    recovered = reconstruct(load(raw), strict=True).source
    assert writer.dump(recovered) == raw
