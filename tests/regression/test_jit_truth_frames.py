"""Preserve native jump frames when spelling LuaJIT short-circuit tests."""

from __future__ import annotations

import pytest
from build_dialects import OUT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import compare_chunks, control_flow, listing, load, reconstruct, references
from luavibes.analysis import analyze
from luavibes.jit.lower import lower


@pytest.fixture(params=["luajit-v2.0", "luajit-fr1"])
def writer(request: pytest.FixtureRequest) -> Compiler:
    profile = request.param
    if not (OUT / profile / "build.json").is_file():
        pytest.skip("optional LuaJIT compiler")
    compiler = Compiler("luajit", profile, "strip")
    compiler.provenance()
    return compiler


@pytest.mark.parametrize(
    "body",
    [
        "if (not b.a and not b.b) or not b.c then return true end return false",
        "if (not f(a) and not f(b)) or b.c == c then return true end return false",
        "local z; if not (not a and b.b and b.c) then z=true else z=false end return z",
        'if not (b.a == "1" or b.b or b.c) then return true end return false',
    ],
)
def test_lua_jit_truth_test_frames_have_same_control_flow_and_behavior(
    writer: Compiler, body: str
) -> None:
    raw = writer.dump(f"return function(a,b,c,f) {body} end")
    chunk = load(raw)
    result = reconstruct(chunk, strict=True)
    rebuilt = writer.compile(result.source)
    assert compare_chunks(chunk, rebuilt).status == "exact"
    assert result.source == reconstruct(chunk, source_map=False).source

    original_ops = listing(chunk)["functions"][1]["instructions"]
    rebuilt_ops = listing(rebuilt)["functions"][1]["instructions"]
    jumps = [(op["pc"], op["a"], op["target"]) for op in original_ops if op["name"] == "JMP"]
    assert jumps == [(op["pc"], op["a"], op["target"]) for op in rebuilt_ops if op["name"] == "JMP"]
    edges = control_flow(chunk, function="main.0")["functions"][0]["edges"]
    assert set(jump for jump, _, _ in jumps).issubset({edge["pc"] for edge in edges})
    native_refs = references(chunk, function="main.0")["functions"][0]["references"]

    normalized = lower(chunk)
    proto = normalized.main.children[0]
    ssa = analyze(proto, "5.1", header=normalized.header)
    for op in ssa.cfg.code:
        if op.name != "TEST":
            continue
        native_pc = proto.native_pcs[op.pc] + 1
        assert op.a in ssa.reads[op.pc]
        assert any(
            row["pc"] == native_pc and row["role"] == "read" and row["target"] == f"R{op.a}"
            for row in native_refs
        )

    binary = "".join(f"\\{byte:03d}" for byte in raw)
    harness = f"""
local original = assert(loadstring("{binary}"))()
local restored = (function() {result.source} end)()
local values = {{nil, false, 0, "1"}}
local function trial(fn, a, b, c)
  local log = ""
  local t = setmetatable({{}}, {{__index=function(_, k)
    log = log .. k
    if k == "a" then return a elseif k == "b" then return b else return c end
  end}})
  local function f(v)
    if v == t then log = log .. "T"; return b end
    log = log .. "F"
    return v
  end
  local out = fn(a, t, c, f)
  return out, log
end
for i = 1, 4 do
  for j = 1, 4 do
    for k = 1, 4 do
      local a, b = trial(original, values[i], values[j], values[k])
      local c, d = trial(restored, values[i], values[j], values[k])
      assert(a == c and b == d)
    end
  end
end
"""
    assert execute(runtime(writer), harness.encode()) == (b"", b"")
