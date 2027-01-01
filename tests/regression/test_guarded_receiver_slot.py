"""Test scratch and saved table receivers around PUC Lua 5.1 return guards."""

from itertools import pairwise

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, listing, reconstruct

PROGRAM = """local cache, tag = ...
return function(PARAMETERS)
    local old = cache.last
    log("before", old, arg)
    if old == arg then return end
    STORE
    GUARD
    CHOICE
    info.put("next", RESULT, tag)
end
"""

HARNESS = """local run = function(...)
SOURCE
end
local cache, state
local events = {}
local function value(x)
    if x == cache then return "cache" end
    return tostring(x)
end
local function add(...)
    local parts = {}
    for i = 1, select("#", ...) do parts[i] = value(select(i, ...)) end
    events[#events + 1] = table.concat(parts, ":")
end
function log(...) add(...) end
info = setmetatable({}, {__index = function(_, key)
    add("lookup", key)
    return function(...) add(...) end
end})
cache = setmetatable({}, {
    __index = function(_, key)
        assert(key == "last")
        add("read", key)
        return state
    end,
    __newindex = function(_, key, x)
        assert(key == "last")
        add("write", key, x)
        state = x
    end
})
local write = run(cache, "tag")
for _, inputs in ipairs({{}, {nil, false}, {false, true}, {true, false}}) do
    state = inputs[1]
    write(inputs[2], "last")
end
print(table.concat(events, "|"))
"""

GUARD = "if old == nil and not arg then return end"
CHOICE = "local text = arg and 'yes' or 'no'"
PREFIX = (
    "read:last|before:nil:nil|read:last|before:nil:false|write:last:false|"
    "read:last|before:false:true|write:last:true|lookup:put|next:yes:tag|"
    "read:last|before:true:false|write:last:false"
)


@pytest.fixture
def compiler():
    compiler = Compiler("puc", "5.1.5", "strip")
    try:
        compiler.provenance()
    except FileNotFoundError:
        pytest.skip("optional PUC Lua 5.1.5 compiler")
    return compiler


def source_for(store, guard=GUARD, choice=CHOICE, result="text", parameters="arg"):
    return (
        PROGRAM.replace("PARAMETERS", parameters)
        .replace("STORE", store)
        .replace("GUARD", guard)
        .replace("CHOICE", choice)
        .replace("RESULT", result)
    )


def recover(compiler, source):
    original = compiler.compile(source)
    result = reconstruct(original, strict=True)
    rebuilt = compiler.compile(result.source)
    assert compare_chunks(original, rebuilt).status == "exact"
    return result, listing(rebuilt)["functions"][1]["instructions"]


def check_runtime(compiler, source, recovered, expected):
    expected_reply = ((expected + "\n").encode(), b"")
    for text in (source, recovered):
        run = HARNESS.replace("SOURCE", text)
        assert execute(runtime(compiler), run.encode()) == expected_reply


@pytest.mark.parametrize(
    ("store", "parameters", "guard", "choice", "tail"),
    [
        ("cache.last = arg", "arg", GUARD, CHOICE, "|lookup:put|next:no:tag"),
        (
            "cache[key] = arg",
            "arg, key",
            GUARD,
            "local text = arg and 'yes' or tag",
            "|lookup:put|next:tag:tag",
        ),
        (
            "do local saved = cache; saved.last = arg end",
            "arg",
            "if old == nil then return end; if not arg then return end",
            CHOICE,
            "",
        ),
        ("cache.last = arg", "arg", "if old == nil or not arg then return end", CHOICE, ""),
    ],
)
def test_temporary_receiver_reused_after_return_guard(
    compiler, store, parameters, guard, choice, tail
):
    source = source_for(store, guard, choice, parameters=parameters)
    result, code = recover(compiler, source)
    at = next(i for i, op in enumerate(code) if op["name"] == "SETTABLE")
    receiver, write = code[at - 1 : at + 1]
    assert receiver["name"] == "GETUPVAL" and receiver["a"] == write["a"]
    assert any(
        op["name"] == "LOADK" and test["name"] == "TEST" and op["a"] == test["a"] == write["a"]
        for op, test in pairwise(code[at + 2 :])
    )
    assert all(op["name"] != "TESTSET" for op in code)
    assert any(
        line["function"] == "main.0"
        and line["kind"] == "assign"
        and line["start_pc"] == receiver["pc"]
        and line["end_pc"] == write["pc"]
        for line in result.source_map["lines"]
    )
    check_runtime(compiler, source, result.source, PREFIX + tail)


@pytest.mark.parametrize(
    ("store", "choice", "value", "testset", "expected"),
    [
        (
            "local saved = cache; saved.last = arg",
            "saved = arg and 'yes' or 'no'",
            "saved",
            True,
            PREFIX + "|lookup:put|next:no:tag",
        ),
        (
            "local saved = cache; saved.last = arg",
            "if arg then saved = 'yes' else saved = 'no' end",
            "saved",
            False,
            PREFIX + "|lookup:put|next:no:tag",
        ),
        (
            "local saved = cache; saved.last = arg",
            CHOICE,
            "text, saved",
            False,
            PREFIX.replace("next:yes:tag", "next:yes:cache:tag") + "|lookup:put|next:no:cache:tag",
        ),
        (
            "local saved = cache; saved.last = saved",
            CHOICE,
            "text",
            False,
            PREFIX.replace("write:last:false", "write:last:cache").replace(
                "write:last:true", "write:last:cache"
            )
            + "|lookup:put|next:no:tag",
        ),
    ],
)
def test_saved_receiver_keeps_its_binding(compiler, store, choice, value, testset, expected):
    source = source_for(store, choice=choice, result=value)
    result, code = recover(compiler, source)
    assert any(op["name"] == "TESTSET" for op in code) == testset
    assert any(
        line.startswith("  local ") and line.endswith(" = r0")
        for line in result.source.splitlines()
    )
    check_runtime(compiler, source, result.source, expected)


def test_saved_receiver_survives_rebinding_store_metamethod(compiler):
    source = source_for("local saved = cache; saved.last = arg", result="text, saved")
    source = source.replace(
        "return function(arg)", "local function rebind(next) cache = next end\nreturn function(arg)"
    )
    source = source.removesuffix("end\n") + "end, rebind\n"
    original = compiler.compile(source)
    result = reconstruct(original, strict=True)
    assert compare_chunks(original, compiler.compile(result.source)).status == "exact"

    harness = """local setup = function(...)
SOURCE
end
local write, rebind
local replacement = {}
local saved
local events = {}
local function record(event) events[#events + 1] = event end
saved = setmetatable({}, {
    __index = function(_, key)
        assert(key == "last")
        record("read")
        return false
    end,
    __newindex = function(_, key, value)
        assert(key == "last" and value == true)
        record("write")
        rebind(replacement)
    end
})
function log(stage, old, arg)
    assert(stage == "before" and old == false and arg == true)
    record("before")
end
info = {put = function(stage, text, receiver, tag)
    assert(stage == "next" and text == "yes" and receiver == saved and tag == "tag")
    assert(next(replacement) == nil)
    record("next")
end}
write, rebind = setup(saved, "tag")
write(true)
assert(table.concat(events, ",") == "read,before,write,next")
"""
    for text in (source, result.source):
        assert execute(runtime(compiler), harness.replace("SOURCE", text).encode()) == (b"", b"")
