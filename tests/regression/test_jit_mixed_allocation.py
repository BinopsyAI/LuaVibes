"""Keep the native array and hash capacities of mixed LuaJIT allocations."""

from __future__ import annotations

import pytest
from build_dialects import OUT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, listing, load, reconstruct


@pytest.mark.parametrize("profile", ["luajit-v2.0", "luajit-fr1"])
@pytest.mark.parametrize(
    "fields",
    ["a, b, [4] = a", "a, [4] = a, b", "[4] = a, a, b", "a, b, [1] = a"],
)
def test_mixed_numeric_tnew_keeps_allocation(profile: str, fields: str) -> None:
    if not (OUT / profile / "build.json").is_file():
        pytest.skip("optional LuaJIT compiler")
    writer = Compiler("luajit", profile, "strip")
    writer.provenance()
    raw = writer.dump(f"return function(a, b) return {{{fields}}} end")
    chunk = load(raw)
    op = listing(chunk)["functions"][1]["instructions"][0]
    assert op["name"] == "TNEW"
    assert op["allocation"] == {"array_slots": 3, "hash_bits": 1, "hash_slots": 2}

    result = reconstruct(chunk, strict=True)
    assert compare_chunks(chunk, writer.compile(result.source)).status == "exact"
    binary = "".join(f"\\{b:03d}" for b in raw)
    harness = f"""
local original = assert(loadstring("{binary}"))()
local restored = (function() {result.source} end)()
for mask = 0, 3 do
  local a, b = mask % 2 == 1 and 7 or nil, mask >= 2 and 9 or nil
  local x, y = original(a, b), restored(a, b)
  assert(x[1] == y[1] and x[2] == y[2] and x[4] == y[4])
  assert(#x == #y)
  assert(#x == 2 or b == nil)
end
"""
    assert execute(runtime(writer), harness.encode()) == (b"", b"")
