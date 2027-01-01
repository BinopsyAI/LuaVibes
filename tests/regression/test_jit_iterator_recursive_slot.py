"""Keep generic-for input slots private when a recursive LuaJIT local reuses one."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import listing, reconstruct

RECURSE = """
local function visit(node)
    if seen[node] then return visit(node.child) end
    return node
end
out = visit(root)
"""

IPAIRS = """
for _, v in ipairs(list) do
    seen[v] = true
end
"""

IPAIRS_CHECKS = """
local trace = {}
local function step(items, previous)
    trace[#trace + 1] = "next " .. previous
    local current = previous + 1
    if items[current] then return current, items[current] end
end
local env = setmetatable({ipairs = function(items)
    trace[#trace + 1] = "factory"
    return step, items, 0
end}, {__index = _G})
setfenv(make, env)
local function link(name, child)
    return setmetatable({}, {__index = function(_, key)
        assert(key == "child")
        trace[#trace + 1] = "child " .. name
        return child
    end})
end
local run = make()
local leaf = {}
local tail = link("tail", leaf)
local root = link("root", tail)
assert(run(root, {root, tail}) == leaf)
assert(table.concat(trace, ",") == "factory,next 0,next 1,next 2,child root,child tail")
trace = {}
local missing = link("root", false)
local result = run(missing, {missing})
assert(type(result) == "table" and next(result) == nil)
assert(table.concat(trace, ",") == "factory,next 0,next 1,child root")
assert(run(missing, {}) == missing)
"""

SPECIALIZED = """
for node, enabled in pairs(list) do
    seen[node] = enabled
end
out = false
"""

SPECIALIZED_CHECKS = """
local visits = {}
local function node(name, child)
    return setmetatable({}, {__index = function(_, key)
        assert(key == "child")
        visits[#visits + 1] = name
        return child
    end})
end
local leaf = {}
local second = node("second", leaf)
local first = node("first", second)
local run = make()
assert(run(first, {[first] = true, [second] = false}) == second)
assert(run(first, {[first] = true, [second] = true}) == leaf)
assert(table.concat(visits, ",") == "first,first,second")
"""

EXPLICIT = """
local iter, state, control = ipairs(list)
for _, v in iter, state, control do
    seen[v] = true
end
"""

EXPLICIT_CHECKS = """
local state, calls = {}, {}
local function step(items, index)
    assert(items == state)
    calls[#calls + 1] = index
    if items[index + 1] then return index + 1, items[index + 1] end
end
local readbacks = 0
setfenv(make, setmetatable({
    ipairs = function(items) return step, items, 0 end,
    observe = function(iterator, items, initial)
        assert(iterator == step and items == state and initial == 0)
        readbacks = readbacks + 1
    end,
}, {__index = _G}))
local run = make()
local found = {}
local root = {child = found}
state[1] = root
assert(run(root, state) == found)
assert(readbacks == 1 and #calls == 2 and calls[1] == 0 and calls[2] == 1)
"""

CAPTURE = """
for _, v in ipairs(list) do
    seen[v] = true
    observe(function() return v end)
    if stop(v) then break end
end
"""

CAPTURE_CHECKS = """
local leaf = {}
local second = {child = leaf}
local root = {child = second}
local readers, observed = {}, {}
function observe(reader)
    readers[#readers + 1] = reader
    observed[#observed + 1] = reader()
end
function stop(value)
    return value == second
end
local run = make()
assert(run(root, {root, second, leaf}) == leaf)
assert(#readers == 2 and observed[1] == root and observed[2] == second)
assert(readers[1]() == root and readers[2]() == second)
assert(run(root, {root}) == second)
assert(#readers == 3 and readers[1]() == root and readers[2]() == second and readers[3]() == root)
"""

MIXED = """
for _, v in generator(), list, initial() do
    seen[v] = true
end
"""

MIXED_CHECKS = """
local trace = {}
function generator()
    trace[#trace + 1] = "generator"
    return function(items, previous)
        trace[#trace + 1] = tostring(previous)
        local current = previous + 1
        if items[current] then return current, items[current] end
    end, "discard"
end
function initial()
    trace[#trace + 1] = "initial"
    return 0, "discard"
end
local leaf = {}
local root = {child = leaf}
assert(make()(root, {root}) == leaf)
assert(table.concat(trace, ",") == "generator,initial,0,1")
"""


@pytest.fixture(params=("luajit-fr1", "luajit-v2.0", "luajit-v2.1"))
def compiler(request: pytest.FixtureRequest, mode: str) -> Compiler:
    writer = Compiler("luajit", request.param, mode)
    writer.provenance()
    return writer


@pytest.mark.parametrize("mode", ("debug", "strip"))
@pytest.mark.parametrize(
    ("loop", "after", "checks", "opcode"),
    (
        (IPAIRS, "", IPAIRS_CHECKS, "ITERC"),
        (SPECIALIZED, "", SPECIALIZED_CHECKS, "ISNEXT"),
        (EXPLICIT, "observe(iter, state, control)", EXPLICIT_CHECKS, "ITERC"),
        (CAPTURE, "", CAPTURE_CHECKS, "ITERC"),
        (MIXED, "", MIXED_CHECKS, "ITERC"),
    ),
    ids=(
        "generic-call",
        "specialized-pairs",
        "explicit-live-tuple",
        "per-loop-capture",
        "mixed-inputs",
    ),
)
def test_iterator_slot_reused_by_recursion(
    compiler: Compiler, loop: str, after: str, checks: str, opcode: str
) -> None:
    source = f"""
return function(root, list)
    local out = {{}}
    local seen = {{}}
    {loop}
    {RECURSE}
    {after}
    return out or {{}}
end
"""
    original = compiler.compile(source)
    instructions = listing(original)["functions"][1]["instructions"]
    assert opcode in {inst["name"] for inst in instructions}
    iterator = next(inst for inst in instructions if inst["name"] in ("ITERC", "ITERN"))
    recursive = next(inst for inst in reversed(instructions) if inst["name"] == "FNEW")
    assert recursive["a"] == iterator["a"] - 3
    rebuilt = reconstruct(original, strict=True)
    assert grade(compiler, original, rebuilt) == "exact", rebuilt.source
    assert "local function " in rebuilt.source
    if loop == EXPLICIT and compiler.mode == "debug":
        assert "local iter, state, control = " in rebuilt.source
        assert "in iter, state, control do" in rebuilt.source
    for body in (source, rebuilt.source):
        program = f"local function make()\n{body}\nend\n{checks}"
        assert execute(runtime(compiler), program.encode()) == (b"", b"")
