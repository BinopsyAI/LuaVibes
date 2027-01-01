"""Keep reused LuaJIT iterator result bindings private to their own loops."""

import re

import pytest
from build_dialects import OUT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, listing, reconstruct
from luavibes.jit.profiles import HISTORY

WRITERS = ("luajit-fr1", "luajit-v2.0", "luajit-v2.1")
HISTORICAL = tuple(
    writer.variant(fr2)
    for writer in HISTORY
    if writer.dump_revision == 2
    for fr2 in writer.frame_modes
)
FIRST = """
for k, v in pairs(a) do
    local o = make(v)
    o.run = function() return v end
end
"""
SECOND = """
for k, v in pairs(b) do
    local w = v.x
    local o = make(w)
    o.run = function() return v, w end
end
"""
SOURCE = f"if choose then\n{FIRST}\nelse\n{SECOND}\nend"
DRIVER = """
local objects = {}
function make(value)
    local object = {}
    assert(objects[value] == nil)
    objects[value] = object
    return object
end
a = {"a", "b"}
b = {{x = "c"}, {x = "d"}}
choose = true
run()
assert(objects.a.run() == "a" and objects.b.run() == "b")
choose = false
run()
for _, item in ipairs(b) do
    local read = objects[item.x].run
    local value, field = read()
    assert(value == item and field == item.x)
    item.x = "changed"
    local value_after, field_after = read()
    assert(value_after == item and field_after == field)
end
assert(objects.a.run() == "a" and objects.b.run() == "b")
"""
NEGATIVE_DRIVER = DRIVER.replace("choose = true\nrun()", 'choose = true\nstop = "b"\nrun()')
MUTATION_DRIVER = DRIVER.replace(
    'assert(objects.a.run() == "a" and objects.b.run() == "b")',
    'assert(objects.a.run("a2") == "a" and objects.b.run("b2") == "b")',
    1,
).replace(
    'assert(objects.a.run() == "a" and objects.b.run() == "b")',
    'assert(objects.a.run("a3") == "a2" and objects.b.run("b3") == "b2")',
)


def compiler_for(release, mode):
    if release in HISTORICAL and not (OUT / release / "build.json").is_file():
        pytest.skip("optional historical LuaJIT writer is unavailable")
    compiler = Compiler("luajit", release, mode)
    compiler.provenance()
    return compiler


def check_runtime(release, source, recovered, driver):
    # Run only authored or recovered text with the trusted current VM.
    vm = compiler_for(release if release in WRITERS else "luajit-v2.1", "strip")
    for text in (source, recovered):
        program = f"local function run()\n{text}\nend\n{driver}"
        assert execute(runtime(vm), program.encode()) == (b"", b"")


@pytest.mark.parametrize("release", (*WRITERS, *HISTORICAL))
@pytest.mark.parametrize("mode", ("debug", "strip"))
def test_sibling_iterators_reuse_captured_result(release, mode):
    compiler = compiler_for(release, mode)
    before = compiler.compile(SOURCE)
    ops = listing(before)["functions"][0]["instructions"]
    latches = [index for index, op in enumerate(ops) if op["name"] == "ITERN"]
    first, second = latches
    base = ops[first]["a"]
    assert ops[second]["a"] == base
    assert [(op["name"], op["a"]) for op in ops[first - 1 : first]] == [("UCLO", base)]
    assert [(op["name"], op["a"]) for op in ops[second - 2 : second]] == [
        ("UCLO", base + 2),
        ("UCLO", base),
    ]
    assert all(ops[pc + 1]["name"] == "ITERL" for pc in latches)

    result = reconstruct(before, strict=True)
    assert result.generated_functions == 0
    assert compare_chunks(before, compiler.compile(result.source)).status == "exact", result.source
    assert "[1]" not in result.source
    values = re.findall(r"for \w+, (\w+) in pairs", result.source)
    assert len(values) == 2 and values[0] != values[1]
    check_runtime(release, SOURCE, result.source, DRIVER)


@pytest.mark.parametrize("release", WRITERS)
def test_mutation_in_one_iterator_closure_stays_private(release):
    compiler = compiler_for(release, "strip")
    source = SOURCE.replace(
        "function() return v end",
        "function(next) local old = v; v = next; return old end",
    )
    before = compiler.compile(source)
    result = reconstruct(before, strict=True)
    assert compare_chunks(before, compiler.compile(result.source)).status == "exact", result.source
    check_runtime(release, source, result.source, MUTATION_DRIVER)


@pytest.mark.parametrize("release", WRITERS)
def test_iterator_capture_with_exit_close_keeps_fallback(release):
    compiler = compiler_for(release, "strip")
    source = SOURCE.replace(
        "    o.run = function() return v end\n",
        "    o.run = function() return v end\n    if v == stop then break end\n",
    )
    before = compiler.compile(source)
    result = reconstruct(before, strict=True)
    assert "_cell" in result.source
    check_runtime(release, source, result.source, NEGATIVE_DRIVER)
