"""Keep Lua 5.1 call results that still reserve a slot after an equality."""

from __future__ import annotations

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct

EARLY_RETURN = """
local reader, service = ...
return function(key, value)
    local record = reader.fetch(value)
    report("id=" .. record.id)
    if key ~= "skip" then
        RESULT
        if VALUE ~= "ok" then return end
        service:save(key, record.id)
        service:finish()
    end
end
"""

EARLY_RETURN_CHECKS = """
local events = {}
local function record(event)
    events[#events + 1] = event
end
local function expect(trace)
    assert(table.concat(events, ",") == trace, table.concat(events, ","))
    events = {}
end
local reader = setmetatable({}, {__index = function(_, name)
    assert(name == "fetch")
    record("fetch lookup")
    return function(value)
        record("fetch " .. value)
        return setmetatable({}, {__index = function(_, field)
            assert(field == "id")
            record("id lookup")
            return value
        end})
    end
end})
local service
service = setmetatable({}, {__index = function(_, name)
    record(name .. " lookup")
    return function(self, ...)
        assert(self == service)
        if name == "status" then
            local a, b, c = ...
            assert(select("#", ...) == 3 and a == "A" and b == "B" and c == "C")
            record("status " .. reply)
            return reply, "extra"
        elseif name == "save" then
            local key, id = ...
            assert(select("#", ...) == 2 and key == "use" and id == "entry")
            record("save")
        else
            assert(name == "finish" and select("#", ...) == 0)
            record("finish")
        end
    end
end})
function report(value)
    record(value)
end
local run = make(reader, service)
reply = "ok"
run("use", "entry")
expect("fetch lookup,fetch entry,id lookup,id=entry,status lookup,status ok," ..
    "save lookup,id lookup,save,finish lookup,finish")
reply = "retry"
run("use", "entry")
expect("fetch lookup,fetch entry,id lookup,id=entry,status lookup,status retry")
run("skip", "entry")
expect("fetch lookup,fetch entry,id lookup,id=entry")
"""

NESTED_TEST = """
local receiver, handler = ...
return function(a, b, c, flag)
    RESULT
    if 0 == VALUE then
        if flag then end
        handler(a, b, c)
    end
    later(a)
end
"""

NESTED_TEST_CHECKS = """
local events = {}
local function check(expected)
    assert(table.concat(events, ",") == expected)
    events = {}
end
local result
local receiver = setmetatable({}, {__index = function(_, name)
    assert(name == "take")
    events[#events + 1] = "lookup"
    return function(a, b, c)
        assert(a == "a" and b == "b" and c == "c")
        events[#events + 1] = "take"
        return result, 0
    end
end})
local function handler(...)
    local a, b, c = ...
    assert(select("#", ...) == 3 and a == "a" and b == "b" and c == "c")
    events[#events + 1] = "handle"
end
function later(a)
    assert(a == "a")
    events[#events + 1] = "later"
end
local run = make(receiver, handler)
result = 0
run("a", "b", "c", true)
check("lookup,take,handle,later")
run("a", "b", "c", false)
check("lookup,take,handle,later")
result = 1
run("a", "b", "c", true)
check("lookup,take,later")
"""


@pytest.fixture(params=(("puc", "5.1.5"), ("lnum", "lnum32"), ("lnum", "lnum32-float")))
def writer(request: pytest.FixtureRequest, mode: str) -> Compiler:
    compiler = Compiler(*request.param, mode)
    compiler.provenance()
    return compiler


@pytest.mark.parametrize("mode", ("strip", "debug"))
@pytest.mark.parametrize("saved", (True, False), ids=("saved", "inline"))
@pytest.mark.parametrize(
    ("template", "call", "fragment", "checks"),
    (
        (EARLY_RETURN, 'service:status("A", "B", "C")', ":status(", EARLY_RETURN_CHECKS),
        (NESTED_TEST, "receiver.take(a, b, c)", ".take(", NESTED_TEST_CHECKS),
    ),
    ids=("early-return", "nested-test"),
)
def test_equality_call_slot(
    writer: Compiler, saved: bool, template: str, call: str, fragment: str, checks: str
) -> None:
    source = template.replace("RESULT", f"local result = {call}" if saved else "").replace(
        "VALUE", "result" if saved else call
    )
    original = writer.compile(source)
    rebuilt = reconstruct(original, strict=True)
    compiled = writer.compile(rebuilt.source)
    assert compare_chunks(original, compiled).status == "exact", rebuilt.source
    for before, after in zip(
        (original.main, *original.main.children),
        (compiled.main, *compiled.main.children),
        strict=True,
    ):
        assert (before.code, before.stack) == (after.code, after.stack), rebuilt.source
    (line,) = (line.strip() for line in rebuilt.source.splitlines() if fragment in line)
    assert line.startswith("local " if saved else "if "), rebuilt.source
    for body in (source, rebuilt.source):
        program = f"local function make(...)\n{body}\nend\n{checks}"
        assert execute(runtime(writer), program.encode()) == (b"", b"")
