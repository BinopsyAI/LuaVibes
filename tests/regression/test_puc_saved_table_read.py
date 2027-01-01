"""Recover a saved lookup receiver from the following PUC 5.1 method frame."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, listing, reconstruct

PROGRAM = """return function(output,obj,k,n,v,active)
RECEIVER
obj:run('a','b',function(x) active[x]=true end)
for _,row in pairs(output) do sink(row) end
end"""

CALL = "lib('a').get(k,n,v)"
HARNESS = """local events = {}
local function log(value) events[#events + 1] = value end
local active = setmetatable({}, {__newindex = function(t, k, v)
    log("active:" .. k)
    rawset(t, k, v)
end})
function lib(name)
    log("lib:" .. name)
    return setmetatable({}, {__index = function(_, key)
        log("factory:" .. key)
        return function(k, n, v)
            log("get:" .. k .. ":" .. n .. ":" .. v)
            return setmetatable({}, {__index = function(_, index)
                log("result:" .. index)
                return {n + v}
            end})
        end
    end})
end
local obj
obj = setmetatable({}, {__index = function(_, key)
    log("obj:" .. key)
    return function(self, a, b, cb)
        assert(self == obj)
        log("run:" .. a .. ":" .. b)
        cb("item")
    end
end})
function sink(row) log("sink:" .. row) end
local run = (function()
SOURCE
end)()
run(nil, obj, "select", 3, 4, active)
assert(active.item == true)
print(table.concat(events, "|"))
"""

EXPECTED = (
    b"lib:a|factory:get|get:select:3:4|result:select|obj:run|run:a:b|active:item|sink:7\n",
    b"",
)


@pytest.fixture(params=("lnum", "puc"))
def compiler(request):
    family = request.param
    release = "lnum32" if family == "lnum" else "5.1.5"
    compiler = Compiler(family, release, "strip")
    try:
        compiler.provenance()
    except FileNotFoundError:
        pytest.skip("optional compiler")
    return compiler


@pytest.mark.parametrize("key", ("k", "'select'"))
@pytest.mark.parametrize("scope", ("saved", "inline", "expired", "new-local"))
def test_lookup_before_method(compiler, key, scope):
    receiver = {
        "saved": f"local t={CALL}\noutput=t[{key}]",
        "inline": f"output={CALL}[{key}]",
        "expired": f"do local t={CALL}; output=t[{key}] end",
        "new-local": f"local output={CALL}[{key}]",
    }[scope]
    source = PROGRAM.replace("RECEIVER", receiver)
    original = compiler.compile(source)
    recovered = reconstruct(original, strict=True).source
    rebuilt = compiler.compile(recovered)

    instructions = listing(original)["functions"][1]["instructions"]
    method = next(index for index, row in enumerate(instructions) if row["name"] == "SELF")
    lookup = instructions[method - 1]
    assert lookup["name"] == "GETTABLE"
    assert lookup["a"] == (lookup["b"] if scope == "new-local" else 0)
    assert instructions[method]["a"] == lookup["b"] + (scope in ("saved", "new-local"))
    assert compare_chunks(original, rebuilt).status == "exact"

    call_line = next(line.strip() for line in recovered.splitlines() if "lib(" in line)
    assert call_line.endswith(")") == (scope == "saved")
    vm = runtime(compiler)
    assert execute(vm, HARNESS.replace("SOURCE", source).encode()) == EXPECTED
    assert execute(vm, HARNESS.replace("SOURCE", recovered).encode()) == EXPECTED
