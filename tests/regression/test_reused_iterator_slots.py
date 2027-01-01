"""A stripped Lua 5.1 generic-for capture can reuse an earlier scratch slot."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, listing, reconstruct

BEFORE = """
for i, v in pairs(rows) do
    if test(v) then
        local tmp = fetch(v)[v].name or {}
        for j, w in pairs(more) do
            for k, t in pairs(tmp) do out(t, w) end
        end
    end
end
local f = call()
"""
LOOP = """
for j, w in pairs(other) do
    if w then add(function() return w end) end
end
"""
AFTER = "sink(x, y, z, z, normalize(arg))\n"
METHOD_ARGUMENT = """
if ok then
    local r = load()
    local z = r:fetch()
    other = r:method("first", "second", outer(z))
end
"""
METHOD_RECEIVER = """
if ok then
    local r = load()
    local z = r:fetch()
    local a = fn(z:name() .. " " .. z:desc())
    other = r:method("first", "second", outer("end"))
    keep(function() return a end)
end
"""


@pytest.fixture(scope="module")
def compiler() -> Compiler:
    compiler = Compiler("target", "5.1.5", "strip")
    try:
        compiler.provenance()
    except OSError:
        pytest.skip("optional PUC Lua 5.1 compiler unavailable")
    return compiler


@pytest.mark.parametrize(
    "suffix",
    ["", AFTER, METHOD_ARGUMENT, METHOD_RECEIVER],
    ids=["ends-at-loop", "later-scratch-use", "later-method-argument", "later-method-receiver"],
)
def test_unrelated_iteration_slot_reuse_is_exact(compiler: Compiler, suffix: str) -> None:
    original = compiler.compile(BEFORE + LOOP + suffix)
    code = listing(original)["functions"][0]["instructions"]
    [slot] = next(op for op in code if op["name"] == "CLOSURE")["reads"]
    before, capture_loop = [op for op in code if op["name"] == "TFORLOOP"][-2:]
    assert next(op for op in code if op["name"] == "NEWTABLE")["a"] == slot
    assert slot in before["scratch_writes"] and slot in capture_loop["writes"]
    if suffix:
        following = code[capture_loop["pc"] + 1 :]
        assert any(
            slot in op["writes"] and op["name"] in ("GETGLOBAL", "SELF", "LOADK")
            for op in following
        )

    recovered = reconstruct(original, strict=True)
    assert recovered.source.startswith("for ")
    assert " or {}" in recovered.source
    if ":method" in suffix:
        assert ':method("first", "second", outer(' in recovered.source
    assert recovered.source_map
    assert compare_chunks(original, compiler.compile(recovered.source)).status == "exact"


HARNESS = """
local events, readers, siblings = {}, {}, {}
local original = {9}
local earlier, later
local function log(...)
    events[#events + 1] = table.concat({...}, ":")
end
function pairs(t) return ipairs(t) end
rows, more, other = {1, 2, 3, 4}, {7, 8}, {11, false, 33}
x, y, z, arg = 1, 2, 3, 4
function test(v) log("test", v); return v ~= 4 end
function fetch(v)
    log("fetch", v)
    local row = setmetatable({}, {__index = function(_, key)
        assert(key == "name")
        log("name", v)
        return ({original, false})[v]
    end})
    return {[v] = row}
end
function out(t, w) log("out", t, w) end
function call() log("call"); return 5 end
function add(read) log("add", read()); readers[#readers + 1] = read end
function share(set) siblings[#siblings + 1] = set end
function amend(v) log("amend", v); return v + 100 end
function stop(v) log("stop", v); return v == 11 end
function remember(read) earlier = read end
function remember_later(read) later = read end
function prepare() return 1, 2, 3, 4 end
function fresh() return 45 end
function normalize(v) log("normalize", v); return v * 2 end
function sink(a, b, c, d, e) log("sink", a, b, c, d, e) end
local function run()
SOURCE
end
run()
assert(table.concat(events, "|"):find("^test:1|fetch:1|name:1|out:9:7|out:9:8"))
for _, read in ipairs(readers) do log("read", read()) end
CHECKS
print(table.concat(events, "|"))
"""


@pytest.mark.parametrize(
    ("source", "checks"),
    [
        (
            BEFORE + LOOP + AFTER,
            "assert(#readers == 2 and readers[1]() == 11 and readers[2]() == 33)",
        ),
        (
            BEFORE
            + LOOP.replace(
                "add(function() return w end)",
                "add(function() return w end); share(function(v) w = v end)",
            )
            + AFTER,
            "siblings[1](77); assert(readers[1]() == 77 and readers[2]() == 33)",
        ),
        (
            BEFORE
            + LOOP.replace(
                "add(function() return w end)",
                "add(function() return w end); w = amend(w); add(function() return w end)",
            )
            + AFTER,
            "assert(#readers == 4 and readers[1]() == 111 and readers[2]() == 111 "
            "and readers[3]() == 133 and readers[4]() == 133)",
        ),
        (
            BEFORE + LOOP.replace("end) end", "end); if stop(w) then break end end") + AFTER,
            "assert(#readers == 1 and readers[1]() == 11)",
        ),
        (
            BEFORE.replace(
                "for j, w in pairs(more)",
                "if v == 1 then remember(function() return tmp end) end\n"
                "        for j, w in pairs(more)",
            )
            + LOOP
            + AFTER,
            "assert(earlier() == original and readers[1]() == 11 and readers[2]() == 33)",
        ),
        (
            BEFORE + LOOP + "local a, b, c, d = prepare()\n"
            "local saved = fresh()\n"
            "remember_later(function() return saved end)\n"
            "saved = amend(saved)\n" + AFTER,
            "assert(later() == 145 and readers[1]() == 11 and readers[2]() == 33)",
        ),
    ],
    ids=[
        "private",
        "sibling-upvalue-write",
        "parent-write",
        "break",
        "earlier-capture",
        "later-capture",
    ],
)
def test_iteration_capture_semantics(compiler: Compiler, source: str, checks: str) -> None:
    recovered = reconstruct(compiler.compile(source), strict=True)
    vm = runtime(compiler)

    def run(body: str) -> tuple[bytes, bytes]:
        program = HARNESS.replace("SOURCE", body).replace("CHECKS", checks)
        return execute(vm, program.encode())

    assert run(source) == run(recovered.source)
