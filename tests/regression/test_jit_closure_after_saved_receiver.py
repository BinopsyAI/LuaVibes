"""LuaJIT closure placement reveals a saved field receiver."""

import pytest

from luavibes import decompile, load
from luavibes.jit.opcodes import decode

# Import the selected recovery package before compiler tools adjust sys.path.
# isort: split
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute


@pytest.fixture(scope="module")
def writer() -> Compiler:
    compiler = Compiler("luajit", "luajit-2.0-2024-01-fr1", "strip")
    compiler.provenance()
    return compiler


@pytest.mark.parametrize("saved", [True, False], ids=["saved", "inline"])
def test_method_receiver_before_closure_store(writer: Compiler, saved: bool) -> None:
    receiver = "entry" if saved else 'maker:build("key")'
    initializer = 'local entry = maker:build("key")' if saved else ""
    source = f"""
        return function(out, maker)
            {initializer}
            {receiver}.enabled = true
            out.run = function(value) return value end
            return out
        end
    """
    original = writer.dump(source)
    chunk = load(original)
    rebuilt = decompile(chunk, strict=True)
    assert writer.dump(rebuilt) == original, rebuilt
    assert ('local r2 = arg2:build("key")\n  r2.enabled = true' in rebuilt) == saved
    assert ('arg2:build("key").enabled = true' in rebuilt) != saved

    proto = chunk.main.children[0]
    code = list(decode(proto, chunk.version))
    assert [op.name for op in code[:8]] == [
        "MOV",
        "TGETS",
        "KSTR",
        "CALL",
        "KPRI",
        "TSETS",
        "FNEW",
        "TSETS",
    ]
    assert (code[0].a, code[0].arg) == (3, 1)
    assert (code[1].a, code[1].b, proto.objects[code[1].arg]) == (2, 1, b"build")
    assert (code[3].a, code[3].b, code[3].c) == (2, 2, 3)
    assert (code[5].a, code[5].b, proto.objects[code[5].arg]) == (3, 2, b"enabled")
    closure_slot = 3 if saved else 2
    assert code[6].a == closure_slot
    assert (code[7].a, code[7].b, proto.objects[code[7].arg]) == (closure_slot, 0, b"run")

    checks = """
        local events = {}
        local entry = setmetatable({}, {__newindex = function(self, key, value)
            assert(key == "enabled" and value == true)
            events[#events + 1] = "enabled"
            rawset(self, key, value)
        end})
        local maker = {}
        function maker:build(key)
            assert(self == maker and key == "key")
            events[#events + 1] = "build"
            return entry
        end
        local out = setmetatable({}, {__newindex = function(self, key, value)
            assert(key == "run" and value(42) == 42 and entry.enabled)
            events[#events + 1] = "run"
            rawset(self, key, value)
        end})
        assert(load_example()(out, maker) == out)
        assert(table.concat(events, ",") == "build,enabled,run")
    """
    for version in (source, rebuilt):
        program = f"local function load_example()\n{version}\nend\n{checks}"
        assert execute(runtime(writer), program.encode()) == (b"", b"")


@pytest.mark.parametrize(
    ("value", "following"),
    [
        ("true", "out.run = function() return out end"),
        ("function(value) return value end", "out.run = function() return out end"),
        ("maker:value()", "out.run = function() return out end"),
        ("true", "local function f() return f end; out.run = f"),
        ("true", "maker:after()"),
        ("true", "local n = 7; out.count = n"),
    ],
)
@pytest.mark.parametrize("saved", [True, False], ids=["saved", "inline"])
def test_receiver_before_other_following_expressions(
    writer: Compiler, value: str, following: str, saved: bool
) -> None:
    receiver = "entry" if saved else 'maker:build("key")'
    initializer = 'local entry = maker:build("key")' if saved else ""
    source = f"""
        return function(out, maker)
            {initializer}
            {receiver}.enabled = {value}
            {following}
            return out
        end
    """
    original = writer.dump(source)
    rebuilt = decompile(load(original), strict=True)
    assert writer.dump(rebuilt) == original, rebuilt
    assert ('local r2 = arg2:build("key")' in rebuilt) == saved


def test_plain_call_receiver_before_closure_store(writer: Compiler) -> None:
    source = """
        return function(out, make)
            local entry = make("key")
            entry.enabled = true
            out.run = function() return out end
            return out
        end
    """
    original = writer.dump(source)
    rebuilt = decompile(load(original), strict=True)
    assert writer.dump(rebuilt) == original, rebuilt
    assert 'local r2 = arg2("key")\n  r2.enabled = true' in rebuilt
