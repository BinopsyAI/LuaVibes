"""Recover a Lua 5.1 local reused after an early-return guard."""

from __future__ import annotations

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct

SOURCE = """
local record = ...
return function(value)
    local label = record.name .. "-"
    FIRST_GUARD
    local match = (gate.state.text or ""):find("x", 1, true)
    if match then
        record.name = label
        gate.state.result = value
        return
    end
    SECOND_GUARD
        gate.state.result = "miss"
        return 8
    end
end
"""

CHECKS = """
local function check(text, ready, retry, expected, expected_name, expected_result, trace)
    local calls = {}
    local items = {}
    local record = {name = "job"}
    local state = {text = text}
    gate = {
        state = setmetatable({}, {
            __index = function(_, key)
                items[#items + 1] = "get " .. key
                return state[key]
            end,
            __newindex = function(_, key, value)
                items[#items + 1] = "set " .. key
                state[key] = value
            end,
        }),
        test = function(label)
            calls[#calls + 1] = label
            if #calls == 1 then
                return ready, "extra"
            end
            return retry, "extra"
        end,
    }
    local function result(...)
        assert(select("#", ...) == (expected and 1 or 0))
        assert((...) == expected)
    end
    result(make(record)("found"))
    assert(record.name == expected_name)
    assert(state.result == expected_result)
    assert(table.concat(calls, ",") .. "|" .. table.concat(items, ",") == trace)
end
check("x", false, true, nil, "job", nil, "job-|")
check("x", true, false, nil, "job-", "found", "job-|get text,set result")
check(nil, true, false, 8, "job", "miss", "job-,job|get text,set result")
check("other", true, true, nil, "job", nil, "job-,job|get text")
"""


@pytest.fixture(params=(("puc", "5.1.5"), ("lnum", "lnum32"), ("lnum", "lnum32-float")))
def writer(request: pytest.FixtureRequest, mode: str) -> Compiler:
    compiler = Compiler(*request.param, mode)
    compiler.provenance()
    return compiler


@pytest.mark.parametrize("mode", ("strip", "debug"))
@pytest.mark.parametrize(
    ("first", "second", "saved"),
    (
        (
            "local ready = gate.test(label); if not ready then return end",
            "ready = gate.test(record.name); if not ready then",
            True,
        ),
        (
            "if not gate.test(label) then return end",
            "if not gate.test(record.name) then",
            False,
        ),
        (
            "if not gate.test(label) then return end",
            "match = gate.test(record.name); if not match then",
            False,
        ),
    ),
    ids=("saved-and-overwritten", "inline", "inline-with-later-copy"),
)
def test_early_return_guard(writer: Compiler, first: str, second: str, saved: bool) -> None:
    source = SOURCE.replace("FIRST_GUARD", first).replace("SECOND_GUARD", second)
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
    assert ("if not gate.test(" not in rebuilt.source) == saved
    assert rebuilt.source.count("local ") == 3 + saved
    for body in (source, rebuilt.source):
        program = f"local function make(...)\n{body}\nend\n{CHECKS}"
        assert execute(runtime(writer), program.encode()) == (b"", b"")
