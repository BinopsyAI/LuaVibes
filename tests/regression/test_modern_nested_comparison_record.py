from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

import luavibes


@pytest.fixture(params=("5.4", "5.5"))
def toolchain(request):
    directory = Path(os.environ["LUAVIBES_COMPILER_ROOT"]) / "artifacts/x86_64" / request.param
    receipt = json.loads((directory / "build.json").read_text())
    tools = tuple(directory / name for name in ("luac", "lua"))
    for tool in tools:
        assert hashlib.sha256(tool.read_bytes()).hexdigest() == receipt["sha256"][tool.name]
    return tools


def run_tool(program, args, source):
    return subprocess.run(
        [program, *args], input=source, text=True, capture_output=True, check=True, timeout=5
    ).stdout


def recover(toolchain, tmp_path, source, stripped):
    compiler, _ = toolchain
    chunk = tmp_path / "input.luac"
    flags = ["-s"] if stripped else []
    run_tool(compiler, [*flags, "-o", chunk, "-"], source)
    loaded = luavibes.load(chunk)
    recovered = luavibes.decompile(loaded)
    verified = luavibes.verify(loaded, recovered)
    assert verified.status == "exact", (recovered, verified)
    return recovered


def runtime_output(toolchain, source, body):
    _, interpreter = toolchain
    return run_tool(interpreter, ["-"], f"local program = (function()\n{source}\nend)()\n{body}")


@pytest.mark.parametrize("stripped", (False, True), ids=("debug", "stripped"))
@pytest.mark.parametrize(
    ("comparison", "expect"),
    (
        ("value.kind == true", "true"),
        ("true == value.kind", "true"),
        ("value.kind ~= true", "false"),
        ("true ~= value.kind", "false"),
    ),
)
@pytest.mark.parametrize(
    ("later_field", "expected_trace"),
    (
        ('options.label or "untitled"', "primary,kind,label,store"),
        ("options.label or finish()", "primary,kind,label,finish,store"),
        ("finish()", "primary,kind,finish,store"),
    ),
)
def test_outer_key_precedes_boolean_field(
    toolchain, tmp_path, stripped, comparison, expect, later_field, expected_trace
):
    source = f"""
return function(out, request, value, options, finish)
    if request.primary then
        out.kind = {{
            ready = {comparison},
            name = {later_field}
        }}
    end
    return out
end
"""
    recovered = recover(toolchain, tmp_path, source, stripped)
    assert ".kind = {ready =" in recovered
    truthy_label = '"kept"' if later_field.startswith("options.label") else '"untitled"'
    truthy_trace = (
        "primary,kind,label" if later_field.startswith("options.label") else "primary,kind,finish"
    )
    body = f"""
local trace = {{}}
local function read(key, value)
    return setmetatable({{}}, {{__index = function(_, actual)
        assert(actual == key)
        trace[#trace + 1] = key
        return value
    end}})
end
local out = setmetatable({{}}, {{__newindex = function(t, key, value)
    assert(key == "kind")
    trace[#trace + 1] = "store"
    rawset(t, key, value)
end}})
local function finish()
    trace[#trace + 1] = "finish"
    return "untitled", "discarded"
end
assert(program(out, read("primary", false)) == out and out.kind == nil)
assert(table.concat(trace, ",") == "primary")
trace = {{}}
assert(program(out, read("primary", true), read("kind", true), read("label", false), finish) == out)
assert(out.kind.ready == {expect} and out.kind.name == "untitled")
assert(table.concat(trace, ",") == "{expected_trace}")
print(out.kind.ready, out.kind.name, table.concat(trace, ","))
trace = {{}}
local second = {{}}
assert(program(second, read("primary", true), read("kind", false), read("label", "kept"), finish)
    == second)
assert(second.kind.ready == not {expect} and second.kind.name == {truthy_label})
assert(table.concat(trace, ",") == "{truthy_trace}")
"""
    assert runtime_output(toolchain, recovered, body) == runtime_output(toolchain, source, body)


def test_published_alias_and_comparison_binding_are_preserved(toolchain, tmp_path):
    source = """
return function(out, value, options, finish, expose)
    local data = {head = 1, tail = 2}
    expose(data)
    local ready = value.kind == true
    data.ready = ready
    data.name = options.label or finish()
    out.kind = data
    return ready
end
"""
    recovered = recover(toolchain, tmp_path, source, False)
    assert "expose(data)" in recovered
    assert "data.ready = ready" in recovered
    assert "out.kind = data" in recovered
    body = """
local out, saved = {}
local function expose(t)
    assert(t.head == 1 and t.tail == 2 and t.ready == nil and t.name == nil)
    saved = t
end
local function finish()
    assert(saved.ready == true and saved.name == nil)
    return "name"
end
assert(program(out, {kind = true}, {}, finish, expose))
assert(out.kind == saved and saved.name == "name")
print(saved.head, saved.ready, saved.name)
"""
    assert runtime_output(toolchain, recovered, body) == runtime_output(toolchain, source, body)
