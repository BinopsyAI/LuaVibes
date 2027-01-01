"""Recover LuaJIT's conditional skips threaded through one explicit break."""

from __future__ import annotations

from pathlib import Path

import pytest
from pattern_compilers import Compiler
from runtime_engines import engine_path
from validate import execute

from luavibes import compare_chunks, listing, reconstruct

PICK = """
local store, first, second = ...
return function(needle)
  local picked
  if needle then
    for key, val in store:each() do
      if key.id == needle then
        if val then
          picked = first(key)
        else
          picked = second(key)
        end
        break
      end
    end
    if not picked then finish() end
  end
  return picked
end
"""

RUN = """
local store = {rows={}}
function store:each()
  local index = 0
  return function()
    index = index + 1
    io.write("next ", index, "\\n")
    local row = self.rows[index]
    if row then return row, row.value end
  end
end
local function first(key)
  io.write("first ", key.id, "\\n")
  return key.answer
end
local function second(key)
  io.write("second ", key.id, "\\n")
  return key.answer
end
function finish() print("finish") end
local pick = loadfile(arg[1])(store, first, second)
store.rows = {
  {id="miss", value=true},
  {id="yes", value=true, answer=12},
  {id="yes", value=false, answer=0},
  {id="no", value=false, answer=8},
  {id="fail", value=false},
}
for _, needle in ipairs({false, "yes", "no", "fail", "absent"}) do
  print("pick", needle, pick(needle))
end
"""

TRACE = (
    b"pick\tfalse\tnil\n"
    b"next 1\nnext 2\nfirst yes\npick\tyes\t12\n"
    b"next 1\nnext 2\nnext 3\nnext 4\nsecond no\npick\tno\t8\n"
    b"next 1\nnext 2\nnext 3\nnext 4\nnext 5\nsecond fail\nfinish\npick\tfail\tnil\n"
    b"next 1\nnext 2\nnext 3\nnext 4\nnext 5\nnext 6\nfinish\npick\tabsent\tnil\n"
)


@pytest.fixture(params=("luajit-fr1", "luajit-v2.1", "luajit-v2.0"))
def compiler(request: pytest.FixtureRequest) -> Compiler:
    result = Compiler("luajit", request.param, "strip")
    result.provenance()
    return result


def test_shared_break_exact_and_mapped(compiler: Compiler) -> None:
    chunk = compiler.compile(PICK)
    reconstructed = reconstruct(chunk)
    assert compare_chunks(chunk, compiler.compile(reconstructed.source)).status == "exact"
    assert reconstructed.source_map
    rows = reconstructed.source_map["lines"]
    assert len(rows) == len(reconstructed.source.splitlines())
    breaks = [row for row in rows if row["kind"] == "break"]
    assert len(breaks) == 1
    leave = breaks[0]
    assert leave["function"] == "main.0"
    assert leave["start_pc"] == leave["pc"] == leave["end_pc"]
    ops = listing(chunk)["functions"][1]["instructions"]
    exit_jump = ops[leave["pc"] - 1]
    assert exit_jump["name"] == "JMP"
    assert exit_jump["a"] == 2
    skips = [
        instruction
        for instruction in ops
        if instruction["name"] == "JMP"
        and instruction["target"] == exit_jump["target"]
        and instruction["a"] > exit_jump["a"]
    ]
    assert len(skips) == 1
    assert reconstructed.source.splitlines()[leave["generated_line"] - 1] == "        break"


def test_shared_break_runtime(compiler: Compiler, tmp_path: Path) -> None:
    chunk = compiler.compile(PICK)
    reconstructed = reconstruct(chunk)
    vm = [str(engine_path(compiler.release)), "-joff", "-"]
    for name, source in [("original", PICK), ("recovered", reconstructed.source)]:
        path = tmp_path / f"{name}.lua"
        path.write_text(source, encoding="utf-8")
        assert execute([*vm, str(path)], RUN.encode())[0] == TRACE


@pytest.mark.parametrize(
    ("body", "break_count", "has_else"),
    [
        ("if val then first(key); break else second(key); break end", 2, True),
        ("if val then first(key); break end; second(key); break", 2, False),
        (
            "if val then first(key) elseif more(key) then second(key) else third(key) end; break",
            1,
            True,
        ),
        (
            "if val then if more(key) then break end; first(key) else second(key) end; break",
            2,
            True,
        ),
        ("if val then first(key) else second(key) end; third(key); break", 1, True),
        ("if val then first(key) else second(key) end; if more(key) then break end", 1, True),
        ("if val then local n = first(key); use(n); break end; second(key); break", 2, False),
        ("if val then return first(key) else second(key) end; break", 1, True),
    ],
)
def test_break_shapes(compiler: Compiler, body: str, break_count: int, has_else: bool) -> None:
    chunk = compiler.compile(f"for key,val in iter() do if guard(key) then {body} end end")
    recovered = reconstruct(chunk)
    assert compare_chunks(chunk, compiler.compile(recovered.source)).status == "exact"
    assert recovered.source_map
    assert sum(row["kind"] == "break" for row in recovered.source_map["lines"]) == break_count
    assert ("else" in recovered.source) == has_else


@pytest.mark.parametrize(
    "source",
    [
        "for k=1,10 do if guard(k) then if check(k) then one(k) else two(k) end; break end end",
        "while more() do local k=value(); if k then one(k) else two(k) end; break end",
        "repeat local k=value(); if k then one(k) else two(k) end; break until done()",
    ],
)
def test_loop_variants(compiler: Compiler, source: str) -> None:
    chunk = compiler.compile(source)
    recovered = reconstruct(chunk)
    assert compare_chunks(chunk, compiler.compile(recovered.source)).status == "exact"
    assert recovered.source_map
    assert sum(row["kind"] == "break" for row in recovered.source_map["lines"]) == 1
