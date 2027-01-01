"""A LuaJIT field assignment can leave its receiver live across a guard."""

import re

import pytest

from luavibes import decompile, load
from luavibes.jit.opcodes import decode

# Import the selected recovery package before compiler tools adjust sys.path.
# isort: split
from build_dialects import OUT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

BODY = """
    if not flag then
        local next_entry = maker:build("next")
        next_entry.name = {"word"}
        next_entry.read = function() return 4 end
        observe(next_entry)
    end
    return maker
"""


@pytest.fixture(scope="module", params=["luajit-v2.0", "luajit-2.0-2024-01-fr1", "luajit-fr1"])
def compiler(request: pytest.FixtureRequest) -> Compiler:
    if not (OUT / request.param / "build.json").is_file():
        pytest.skip("optional LuaJIT compiler")
    writer = Compiler("luajit", request.param, "strip")
    writer.provenance()
    return writer


@pytest.mark.parametrize("binding", ["inline", "receiver", "receiver_and_value"])
@pytest.mark.parametrize(
    "rhs",
    [
        "function(a,b) return a,b end",
        "function(a,b) return maker,a,b end",
        '{"payload"}',
        "maker:value()",
        "7",
    ],
)
def test_method_receiver_before_a_guard(compiler: Compiler, binding: str, rhs: str) -> None:
    if binding == "inline":
        store = f'maker:build("first").run = {rhs}'
    elif binding == "receiver":
        store = f'local entry = maker:build("first")\nentry.run = {rhs}'
    else:
        store = f'local entry = maker:build("first")\nlocal value = {rhs}\nentry.run = value'
    source = f"return function(maker, flag)\n{store}\n{BODY}\nend"
    raw = compiler.dump(source)
    chunk = load(raw)
    recovered = decompile(chunk, strict=True, use_patterns=False)
    assert compiler.dump(recovered) == raw, recovered
    assert ('  local r2 = arg1:build("first")\n' in recovered) == (binding != "inline")
    assert ('  arg1:build("first").run = ' in recovered) == (binding == "inline")
    assert bool(re.search(r"^  local (?:function )?r3\b", recovered, re.MULTILINE)) == (
        binding == "receiver_and_value"
    )

    proto = chunk.main.children[0]
    code = list(decode(proto, chunk.version))
    base = {"inline": 2, "receiver": 3, "receiver_and_value": 4}[binding]
    guard = next(op for op in code if op.name == "JMP")
    assert guard.a == base
    move, lookup = code[guard.pc + 1 : guard.pc + 3]
    assert (move.name, move.a, lookup.name, lookup.a) == ("MOV", base + 1, "TGETS", base)


def test_method_receiver_captured_by_its_stored_closure(compiler: Compiler) -> None:
    source = f"""
return function(maker, flag)
    local entry = maker:build("first")
    local function run(a,b)
        return entry, a, b
    end
    entry.run = run
    {BODY}
end
"""
    raw = compiler.dump(source)
    rebuilt = decompile(load(raw), strict=True)
    assert compiler.dump(rebuilt) == raw, rebuilt
    assert '  local r2 = arg1:build("first")\n' in rebuilt
    assert "    return r2, arg1, arg2" in rebuilt

    checks = """
local events = {}
local entry = {}
local maker = {}
function maker:build(key)
    events[#events + 1] = key
    return key == "first" and entry or {}
end
function observe(next_entry)
    assert(next_entry.name[1] == "word" and next_entry.read() == 4)
    events[#events + 1] = "observe"
end
local fn = load_example()
assert(fn(maker, true) == maker and table.concat(events, ",") == "first")
local captured, a, b = entry.run(5, 9)
assert(captured == entry and a == 5 and b == 9)
events = {}
assert(fn(maker, false) == maker and table.concat(events, ",") == "first,next,observe")
"""
    for version in (source, rebuilt):
        program = f"local function load_example()\n{version}\nend\n{checks}"
        assert execute(runtime(compiler), program.encode()) == (b"", b"")
