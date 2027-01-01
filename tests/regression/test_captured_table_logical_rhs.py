"""Recover lazy assignment values without moving the receiver's read."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct


def round_trip(compiler, source, driver):
    try:
        compiler.provenance()
    except FileNotFoundError:
        pytest.skip(f"optional compiler unavailable for {compiler.name}")
    original = compiler.compile(source)
    result = reconstruct(original, strict=True)
    assert result.generated_functions == 0
    assert compare_chunks(original, compiler.compile(result.source)).status == "exact", (
        result.source
    )
    for body in (source, result.source):
        program = f"local chunk = function(...)\n{body}\nend\n{driver}"
        assert execute(runtime(compiler), program.encode()) == (b"", b"")
    return result.source


@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize("field", [".value", '["value-key"]'])
def test_field_before_capture(mode, field):
    source = f"""
    local env = ...
    return function(root)
        local target = {{}}
        target{field} = env.name or {{}}
        root.saved = target
        root:inspect("first", "second", function() return target end)
        return target
    end
    """
    driver = f"""
    local marker = {{}}
    local reads, calls = 0, 0
    local env = setmetatable({{}}, {{__index = function(_, key)
        assert(key == "name")
        reads = reads + 1
        if reads == 1 then return marker end
    end}})
    local root = {{inspect = function(self, a, b, get)
        calls = calls + 1
        assert(calls == reads and a == "first" and b == "second")
        assert(get() == self.saved and type(self.saved{field}) == "table")
    end}}
    local run = chunk(env)
    assert(run(root){field} == marker)
    local fallback = run(root){field}
    assert(fallback ~= marker and next(fallback) == nil)
    assert(reads == 2 and calls == 2)
    """
    recovered = round_trip(Compiler("puc", "5.4.8", mode), source, driver)
    assert any(f"{field} = " in line and " or " in line for line in recovered.splitlines())


@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize("assignment", ["direct", "snapshot", "local-result"])
def test_rebinding_from_rhs(mode, assignment):
    store = {
        "direct": "target.value = env.name or {}",
        "snapshot": "old.value = env.name or {}",
        "local-result": "local result = env.name or {}; target.value = result",
    }[assignment]
    source = f"""
    local env = ...
    return function(root)
        local target = root.old
        env.replace = function(other) target = other end
        local old = target
        {store}
        root.saved = target
        return target
    end
    """
    which, other = ("old", "new") if assignment == "snapshot" else ("new", "old")
    driver = f"""
    local old, new, marker = {{}}, {{}}, {{}}
    local reads = 0
    local env = setmetatable({{}}, {{__index = function(self, key)
        assert(key == "name")
        reads = reads + 1
        self.replace(new)
        return marker
    end}})
    local root = {{old = old}}
    local target = chunk(env)(root)
    assert(target == new and root.saved == new and reads == 1)
    assert({which}.value == marker and {other}.value == nil)
    """
    recovered = round_trip(Compiler("puc", "5.4.8", mode), source, driver)
    store_line = next(line for line in recovered.splitlines() if ".value = " in line)
    assert (" or " in store_line) == (assignment != "local-result")


@pytest.mark.parametrize("family, release", [("puc", "5.1.5"), ("lnum", "lnum32")])
@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize("separate", [False, True])
def test_terminal_branch_field(family, release, mode, separate):
    logical = 'tonumber(read(v, "second", "q")) or 3'
    final = f"local result = {logical}; obj.y = result" if separate else f"obj.y = {logical}"
    source = f"""
    return function(obj, v)
        capture(function(other) obj = other end)
        if v then
            obj.x = tonumber(read(v, "first", "q")) or 3
            {final}
        elseif obj.z == nil then
            obj.z = 1
        end
    end
    """
    driver = """
    local token, old, first, second = {}, {}, {}, {}
    local set_receiver, reads
    reads = 0
    function capture(callback) set_receiver = callback end
    function read(value, part, suffix)
        assert(value == token and suffix == "q")
        reads = reads + 1
        if part == "first" then
            assert(reads == 1)
            set_receiver(first)
            return "9", 10
        end
        assert(part == "second" and reads == 2 and first.x == 9)
        set_receiver(second)
        return "invalid"
    end
    local run = chunk()
    run(old, token)
    assert(reads == 2 and first.x == 9 and second.y == 3)
    assert(old.x == nil and old.y == nil and first.y == nil and second.x == nil)
    run(old, false)
    assert(reads == 2 and old.z == 1)
    old.z = 2
    run(old, nil)
    assert(reads == 2 and old.z == 2)
    """
    recovered = round_trip(Compiler(family, release, mode), source, driver)
    store_line = next(line for line in recovered.splitlines() if ".y = " in line)
    assert (" or " in store_line) == (not separate)
