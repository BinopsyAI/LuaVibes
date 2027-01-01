import pytest
from pattern_compilers import Compiler
from runtime_engines import engine_path
from validate import execute

import luavibes

DIRECT = "vals = {outer(f, inner(vals or {}))}"
CLOSED_INNER = "vals = {outer(f, (inner(vals or {})))}"
CLOSED_OUTER = "vals = {(outer(f, inner(vals or {})))}"
LIVE_ALIAS = "local alias = {outer(f, inner(vals or {}))}; vals = alias"
SCOPED_ALIAS = "do local alias = {outer(f, inner(vals or {}))}; vals = alias end"


def program(publication, last="vals[1]"):
    return f"""
local vals, f = ...
return function()
    {publication}
    local ok = vals[1]
    table.remove(vals, 1)
    if ok then return {last} end
end
"""


@pytest.fixture(scope="module", params=[("lnum", "lnum32-float"), ("puc", "5.1.5")])
def compiler(request):
    compiler = Compiler(*request.param, "strip")
    compiler.provenance()
    return compiler


@pytest.mark.parametrize(
    ("publication", "last", "expected"),
    [
        (DIRECT, "vals[1]", "r0 = {outer(r1, inner(r0 or {}))}"),
        (CLOSED_INNER, "vals[1]", "r0 = {outer(r1, (inner(r0 or {})))}"),
        (LIVE_ALIAS, "vals[1], alias[1]", "{outer(r1, inner(r0 or {}))}"),
    ],
)
def test_exact_registers_and_upvalues(compiler, publication, last, expected):
    original = compiler.compile(program(publication, last))
    recovered = luavibes.decompile(original)
    assert expected in recovered
    if publication == LIVE_ALIAS:
        assert "local r0_2 = {" in recovered
        assert "r0 = r0_2" in recovered
    assert luavibes.compare_chunks(original, compiler.compile(recovered)).status == "exact"


HARNESS = """
local source = assert(loadstring([==[
%s
]==]))
local initial = {[0] = false, [2] = {id = "initial"}}
for mode = 0, 3 do
    local trace = {}
    local function record(s) trace[#trace + 1] = s end
    local names = {}
    local mutate
    local function inner(prior)
        record("inner:" .. (prior.id or "empty"))
        if mode == 0 then return end
        if mode == 1 then return nil end
        return 7, nil, 9
    end
    local function outer(fixed, ...)
        assert(fixed == "fixed")
        local count = select("#", ...)
        local a, b, c = ...
        record("outer:" .. count .. ":" .. tostring(a) .. ":" .. tostring(b) .. ":" .. tostring(c))
        if mode == 3 then return end
        return true, count
    end
    names.inner, names.outer, names.table = inner, outer, table
    setfenv(source, setmetatable({}, {__index = function(_, key)
        record("read:" .. key)
        if mode == 2 and key == "inner" then mutate({id = "mutated"}, "new") end
        return names[key]
    end}))
    local run
    run, mutate = source(initial[mode], "fixed")
    local result, from_alias = run()
    print(table.concat(trace, ","), tostring(result), tostring(from_alias))
end
"""


@pytest.mark.parametrize(
    "publication", [DIRECT, CLOSED_INNER, CLOSED_OUTER, LIVE_ALIAS, SCOPED_ALIAS]
)
def test_runtime_arity_capture_and_evaluation_order(publication):
    compiler = Compiler("lnum", "lnum32-float", "strip")
    last = "vals[1], alias[1]" if publication == LIVE_ALIAS else "vals[1]"
    original = (
        program(publication, last).rstrip() + ", function(value, fixed) vals, f = value, fixed end"
    )
    recovered = luavibes.decompile(compiler.compile(original))
    if publication == SCOPED_ALIAS:
        assert "local r0_2 = {" in recovered
        assert "r0 = r0_2" in recovered
    command = [str(engine_path(compiler.release)), "-"]
    reference = execute(command, (HARNESS % original).encode())
    rebuilt = execute(command, (HARNESS % recovered).encode())
    assert rebuilt == reference
    stdout, stderr = rebuilt
    assert not stderr
    assert b"read:outer,read:inner,inner:mutated,outer:" in stdout
    if publication == CLOSED_INNER:
        assert b"outer:1:nil:nil:nil" in stdout
        assert b"outer:1:7:nil:nil" in stdout
    else:
        assert b"outer:0:nil:nil:nil" in stdout
        assert b"outer:3:7:nil:9" in stdout
    if publication == LIVE_ALIAS:
        assert b"read:table\t3\t3" in stdout
    elif publication == DIRECT:
        assert b"read:table\t3\tnil" in stdout
        assert b"read:table\tnil\tnil" in stdout
