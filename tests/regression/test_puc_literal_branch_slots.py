"""Keep false literal guards when their temporary slot starts a short circuit."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import listing, reconstruct

NESTED = """
if check.mode() == "on" then
    if false then
        local opt = row and row.group.choice
        local extra = compute(row)
        if not opt then issue(extra) end
        if not valid(opt) then return end
    end
end
local value = row.next
return value
"""

NESTED_CHECKS = """
local events, mode = {}, "on"
local marker = {}
local function unexpected()
    error("unreachable operation ran")
end
compute, issue, valid = unexpected, unexpected, unexpected
check = {mode = function()
    events[#events + 1] = "mode " .. mode
    return mode
end}
local row = setmetatable({}, {__index = function(_, key)
    assert(key == "next")
    events[#events + 1] = key
    return marker
end})
local run = make()
assert(run(row) == marker)
mode = "off"
assert(run(row) == marker)
assert(table.concat(events, ",") == "mode on,next,mode off,next")
"""

TERMINAL = """
if nil then
    local value = row or row.group.choice
    observe(value)
end
return row
"""

TERMINAL_CHECKS = """
function observe() error("unreachable call ran") end
local run = make()
local token = setmetatable({}, {__index = observe})
assert(run(false) == false)
assert(run(token) == token)
"""

LIVE_FLAG = """
local enabled = false
if enabled then
    enabled = row and row.choice
    issue(enabled)
end
return enabled, row.next
"""

LIVE_FLAG_CHECKS = """
local token = {}
function issue() error("unreachable call ran") end
local row = setmetatable({}, {__index = function(_, key)
    assert(key == "next")
    return token
end})
local flag, result = make()(row)
assert(flag == false and result == token)
"""

NEGATED_FLAG = """
local enabled = false
if not enabled then
    enabled = row and row.choice
    issue(enabled)
end
return enabled
"""

NEGATED_FLAG_CHECKS = """
local token, trace = {}, {}
function issue(value)
    trace[#trace + 1] = "issue"
    assert(value == token or value == false)
end
local row = setmetatable({}, {__index = function(_, key)
    assert(key == "choice")
    trace[#trace + 1] = key
    return token
end})
local run = make()
assert(run(row) == token)
assert(run(false) == false)
assert(table.concat(trace, ",") == "choice,issue,issue")
"""

TERMINAL_FLAG = """
local enabled = false
if enabled then
    enabled = row and row.group.choice
    observe(enabled)
end
"""

TERMINAL_FLAG_CHECKS = """
function observe() error("unreachable call ran") end
local row = setmetatable({}, {__index = observe})
assert(select("#", make()(row)) == 0)
"""


@pytest.fixture(
    params=(("puc", "5.1.5"), ("lnum", "lnum32"), ("lnum", "lnum32-float")),
    ids=("puc51", "lnum32", "lnum32-float"),
)
def compiler(request: pytest.FixtureRequest, mode: str) -> Compiler:
    family, release = request.param
    writer = Compiler(family, release, mode)
    writer.provenance()
    return writer


@pytest.mark.parametrize("mode", ("debug", "strip"))
@pytest.mark.parametrize(
    ("body", "checks", "literal"),
    (
        (NESTED, NESTED_CHECKS, True),
        (TERMINAL, TERMINAL_CHECKS, True),
        (LIVE_FLAG, LIVE_FLAG_CHECKS, False),
        (NEGATED_FLAG, NEGATED_FLAG_CHECKS, False),
        (TERMINAL_FLAG, TERMINAL_FLAG_CHECKS, False),
    ),
    ids=("nested-literal", "terminal-choice", "live-flag", "active-negation", "terminal-flag"),
)
def test_false_guard(compiler: Compiler, body: str, checks: str, literal: bool) -> None:
    source = f"return function(row)\n{body}\nend"
    original = compiler.compile(source)
    instructions = listing(original)["functions"][1]["instructions"]
    names = [inst["name"] for inst in instructions]
    load = names.index("LOADBOOL")
    assert names[load : load + 4] == ["LOADBOOL", "TEST", "JMP", "TESTSET"]
    rebuilt = reconstruct(original, strict=True)
    assert grade(compiler, original, rebuilt) == "exact", rebuilt.source
    if literal:
        assert "false then" in rebuilt.source
    else:
        assert " = false" in rebuilt.source
    for text in (source, rebuilt.source):
        program = f"local function make()\n{text}\nend\n{checks}"
        assert execute(runtime(compiler), program.encode()) == (b"", b"")
