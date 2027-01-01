"""Preserve the destination of a comparison assigned below its temporary operand."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct

CALL = 'object.call("a" .. "b" .. "c")'
HARNESS = """
local read = 0
object = setmetatable({}, {
    __index = function(_, key)
        assert(key == "call")
        print("read")
        return function(value)
            assert(value == "abc")
            print("call", value)
            read = read + 1
            return read % 2 - 1
        end
    end,
})
local probe = (function()
SOURCE
end)()
print("result", probe(false))
print("result", probe(true))
"""


@pytest.mark.parametrize(("family", "release"), [("puc", "5.1.5"), ("lnum", "lnum32")])
@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize(
    ("parameters", "body", "call_count", "temporary_return"),
    [
        ("", f"local status = false; status = {CALL} == 0; return status", 2, False),
        ("", f"local status = true; status = 0 ~= {CALL}; return status", 2, False),
        ("status", f"status = {CALL} < 0; return status", 2, False),
        (
            "",
            f"local status = false; status = {CALL} == 0; print(status); "
            f"status = {CALL} <= 0; return status",
            4,
            False,
        ),
        ("", f"local status = false; return {CALL} == 0", 2, True),
        ("", f"return {CALL} == 0", 2, True),
        ("", f"local status = {CALL} == 0; return status", 2, False),
        ("", f"local status = false; status = {CALL} == 0; return status, 7", 2, False),
        ("", f"local status = false; do local other = {CALL} == 0; return other end", 2, False),
    ],
)
def test_comparison_return_allocation(
    family, release, mode, parameters, body, call_count, temporary_return
):
    compiler = Compiler(family, release, mode)
    try:
        compiler.provenance()
    except FileNotFoundError:
        pytest.skip("optional compiler")

    source = f"return function({parameters}) {body} end"
    original = compiler.compile(source)
    result = reconstruct(original, strict=True)
    assert compare_chunks(original, compiler.compile(result.source)).status == "exact"
    if mode == "strip" and temporary_return:
        assert "return object.call(" in result.source

    vm = runtime(compiler)
    expected = execute(vm, HARNESS.replace("SOURCE", source).encode())
    assert expected[0].count(b"read") == call_count
    assert expected[0].count(b"call\tabc") == call_count
    assert execute(vm, HARNESS.replace("SOURCE", result.source).encode()) == expected
