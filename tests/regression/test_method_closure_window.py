"""Preserve a method result slot between closure-valued field stores."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct

PROGRAM = """local root = make()
local group = root:child(1, 2)
root.a = function(x) return x end
local leaf = group:child(3)
leaf.b = function(x, y) return LEFT end
root.c = function(x) return RIGHT end
root.d = function(x) return x end
return root
"""

HARNESS = """local trace, nodes = {}, {}
local function log(message) trace[#trace + 1] = message end
local function node(label)
    local values = {}
    local function child(self, a, b)
        assert(self == nodes[label])
        log(label .. ":child:" .. a .. ":" .. tostring(b))
        return node(label .. "/" .. a)
    end
    local table_proxy = setmetatable({}, {
        __index = function(_, key)
            log(label .. ":get:" .. key)
            if key == "child" then return child end
            return values[key]
        end,
        __newindex = function(_, key, value)
            log(label .. ":set:" .. key)
            values[key] = value
        end,
    })
    nodes[label] = table_proxy
    return table_proxy
end
local function make()
    log("make")
    return node("root")
end
local root = (function()
SOURCE
end)()
assert(root == nodes.root and root.a(8) == 8 and root.d(7) == 7)
assert(nodes["root/1/3"].b(4, 5) == EXPECT_LEFT)
assert(root.c(6) == EXPECT_RIGHT)
print(table.concat(trace, "|"))
"""

ORDER = (
    b"make|root:get:child|root:child:1:2|root:set:a|"
    b"root/1:get:child|root/1:child:3:nil|root/1/3:set:b|root:set:c|root:set:d"
)


@pytest.mark.parametrize(
    "release", ("luajit-fr1", "luajit-2024-01-fr1", "luajit-v2.0", "luajit-v2.1")
)
@pytest.mark.parametrize("mode", ("strip", "debug"))
@pytest.mark.parametrize(
    ("left", "right", "expected_left", "expected_right"),
    (
        ("y", "x", "5", "6"),
        ("root", "x", "root", "6"),
        ("y", "group", "5", 'nodes["root/1"]'),
        ("root", "group", "root", 'nodes["root/1"]'),
    ),
)
@pytest.mark.parametrize("inline", (False, True))
def test_method_result_frame(release, mode, left, right, expected_left, expected_right, inline):
    compiler = Compiler("luajit", release, mode)
    try:
        compiler.provenance()
    except FileNotFoundError:
        pytest.skip("optional compiler")

    source = PROGRAM.replace("LEFT", left).replace("RIGHT", right)
    folded = source.replace("local leaf = group:child(3)\nleaf.b", "group:child(3).b")
    original = compiler.compile(folded if inline else source)
    reconstructed = reconstruct(original, strict=True).source
    assert compare_chunks(original, compiler.compile(reconstructed)).status == "exact"
    if inline:
        assert ":child(3).b" in reconstructed
    else:
        assert ":child(3).b" not in reconstructed
        assert compare_chunks(original, compiler.compile(folded)).status == "structural"

    harness = HARNESS.replace("EXPECT_LEFT", expected_left).replace("EXPECT_RIGHT", expected_right)
    vm = runtime(compiler)
    expected = execute(vm, harness.replace("SOURCE", source).encode())
    assert ORDER in expected[0]
    assert execute(vm, harness.replace("SOURCE", reconstructed).encode()) == expected
