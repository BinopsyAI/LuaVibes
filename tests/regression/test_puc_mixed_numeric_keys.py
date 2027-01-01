"""Keep mixed PUC numeric and computed fields in their bytecode order."""

import pytest
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, reconstruct


@pytest.mark.parametrize("key", ["-1", "-0.5", "1.25"])
def test_numeric_field_before_computed_field(key):
    source = f"""
local first, key_owner, value = ...
return {{[{key}] = first, [key_owner.key] = value()}}
"""
    compiler = Compiler("puc", "5.1.5", "strip")
    original = compiler.compile(source)
    output = reconstruct(original, strict=True, use_patterns=False).source
    rebuilt = compiler.compile(output)
    assert compare_chunks(original, rebuilt).status == "exact", output
    assert original.main.code == rebuilt.main.code
    driver = f"""
local events = {{}}
local key_owner = setmetatable({{}}, {{__index = function(_, name)
    assert(name == "key")
    events[#events + 1] = "key"
    return {key}
end}})
local function value()
    events[#events + 1] = "value"
    return "replacement"
end
local result = make("first", key_owner, value)
assert(result[{key}] == "replacement")
assert(table.concat(events, ",") == "key,value")
"""
    for body in (source, output):
        program = f"local function make(...)\n{body}\nend\n{driver}\n"
        assert execute(runtime(compiler), program.encode()) == (b"", b"")
