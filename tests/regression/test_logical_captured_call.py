"""Closed captures initialized by a call with a literal short-circuit fallback."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct


@pytest.fixture(
    params=[
        pytest.param(("luajit", "luajit-v2.0"), id="jit20"),
        pytest.param(("luajit", "luajit-v2.1"), id="jit21"),
        pytest.param(("luajit", "luajit-fr1"), id="jit-fr1"),
        pytest.param(("target", "5.1.5"), id="lua51"),
        pytest.param(("lnum", "lnum32"), id="lnum32"),
    ],
)
def compiler(request):
    compiler = Compiler(*request.param, "strip")
    try:
        compiler.provenance()
    except OSError:
        pytest.skip(f"optional compiler unavailable for {compiler.name}")
    return compiler


def check_runtime(compiler, source, recovered, driver):
    for body in (source, recovered):
        program = f"local run = function(...)\n{body}\nend\n{driver}"
        assert execute(runtime(compiler), program.encode()) == (b"", b"")


METHOD = """
local reader, box = ...
do
    local value = reader:get() %s
    box.read = function() return value end
    box.write = function(next_value) value = next_value end
end
box.later = true
return box
"""

METHOD_DRIVER = """
local marker = {}
local calls = 0
local reader
reader = {get = function(self)
    calls = calls + 1
    assert(self == reader)
    return self.value, marker
end}
for _, input in ipairs({false, marker, 0}) do
    reader.value = input
    local box = run(reader, {})
    assert(box.later and box.read() == %s)
    box.write(marker)
    assert(box.read() == marker)
end
assert(calls == 3)
"""


@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize(
    "initializer, expected",
    [
        ('or "fallback"', '(input or "fallback")'),
        ('and "fallback"', '(input and "fallback")'),
        ("or true", "(input or true)"),
    ],
)
def test_closed_method_capture_is_exact(compiler, mode, initializer, expected):
    compiler = Compiler(compiler.family, compiler.release, mode)
    source = METHOD % initializer
    original = compiler.compile(source)
    recovered = reconstruct(original, strict=True)
    assert recovered.generated_functions == 0
    assert compare_chunks(original, compiler.compile(recovered.source)).status == "exact"
    check_runtime(compiler, source, recovered.source, METHOD_DRIVER % expected)


WEAK_VALUE = """
local reader, box, weak = ...
do
    local value = reader:get() or "fallback"
    box.read = function() return value end
    weak[1] = value
end
box.read = nil
collectgarbage("collect")
return weak[1]
"""


@pytest.mark.parametrize("mode", ["strip", "debug"])
def test_lexical_close_releases_weak_value(compiler, mode):
    compiler = Compiler(compiler.family, compiler.release, mode)
    original = compiler.compile(WEAK_VALUE)
    recovered = reconstruct(original, strict=True)
    assert recovered.generated_functions == 0
    assert compare_chunks(original, compiler.compile(recovered.source)).status == "exact"
    check_runtime(
        compiler,
        WEAK_VALUE,
        recovered.source,
        """
        local reader = {get = function() return {} end}
        local weak = setmetatable({}, {__mode = "v"})
        assert(run(reader, {}, weak) == nil)
        """,
    )


ITERATIONS = """
local reader, box = ...
for i = 1, 3 do
    if i > 1 then
        local value = reader:get(i) or "fallback"
        box[i] = function(next_value)
            local old = value
            value = next_value
            return old
        end
    end
end
box.later = true
return box
"""


def test_loop_capture_is_fresh_each_iteration(compiler):
    original = compiler.compile(ITERATIONS)
    recovered = reconstruct(original, strict=True)
    assert recovered.generated_functions == 0
    assert compare_chunks(original, compiler.compile(recovered.source)).status in {
        "exact",
        "structural",
    }
    check_runtime(
        compiler,
        ITERATIONS,
        recovered.source,
        """
        local marker = {}
        local reader = {get = function(_, i) if i == 2 then return nil end return marker end}
        local box = run(reader, {})
        assert(box.later and box[1] == nil)
        assert(box[2](2) == "fallback" and box[3](3) == marker)
        assert(box[2](4) == 2 and box[3](5) == 3)
        """,
    )


CONDITIONAL_WRITE = """
local box, flag = ...
do
    local value = get() or false
    if flag then value = other() end
    box.read = function() return value end
    box.write = function(next_value) value = next_value end
end
box.later = true
return box
"""

SECOND_CALL = """
local box, flag = ...
do
    local value = get(flag) or other()
    box.read = function() return value end
end
box.later = true
return box
"""

EARLY_CLOSE = """
local reader, box, i, stop = ...
while i > 0 do
    local value = reader:get(i) or "fallback"
    box[i] = function() return value end
    if stop and i == 2 then break end
    value = "updated"
    i = i - 1
end
box.later = true
return box
"""


@pytest.mark.parametrize(
    "source, driver",
    [
        pytest.param(
            CONDITIONAL_WRITE,
            """
            function get() return nil end
            function other() return 29 end
            local a = run({}, true)
            local b = run({}, false)
            assert(a.later and b.later and a.read() == 29 and b.read() == false)
            a.write(41)
            assert(a.read() == 41 and b.read() == false)
        """,
            id="conditional-write",
        ),
        pytest.param(
            SECOND_CALL,
            """
            local calls = 0
            function get(flag) return flag and 13 end
            function other() calls = calls + 1; return 27 end
            local a = run({}, true)
            assert(calls == 0 and a.later and a.read() == 13)
            local b = run({}, false)
            assert(calls == 1 and b.later and b.read() == 27 and a.read() == 13)
        """,
            id="second-call",
        ),
        pytest.param(
            EARLY_CLOSE,
            """
            local reader = {get = function(_, i) if i ~= 2 then return i end end}
            local a = run(reader, {}, 3, true)
            local b = run(reader, {}, 3, false)
            assert(a.later and a[3]() == "updated" and a[2]() == "fallback" and a[1] == nil)
            assert(b.later and b[3]() == "updated" and b[2]() == "updated" and b[1]() == "updated")
        """,
            id="early-close",
        ),
    ],
)
def test_unproven_join_preserves_boxed_capture(compiler, source, driver):
    recovered = reconstruct(compiler.compile(source), strict=True)
    assert recovered.generated_functions > 0
    check_runtime(compiler, source, recovered.source, driver)
