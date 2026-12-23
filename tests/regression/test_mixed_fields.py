"""Compare independent native listings, recovered source and effect traces."""

from __future__ import annotations

import pytest
from build_dialects import NATIVE_JIT, OUT
from check_dialects import check_jit
from pattern_compilers import Compiler
from targets import RELEASES
from test_review import compare

from luadec import compare_chunks, listing, reconstruct

METHODS = """
local current
local second = {id=2}
local first = setmetatable({id=1}, {__index=function(_,name)
  print("lookup",name)
  current = second
  return function(self,...)
    print("receiver",self.id,select("#",...),...)
    return self.id,nil,34
  end
end})
local function args()
  print("args",current.id)
  return 7,nil,9
end
local function run(...)
  current = first
  print(current:step(args()))
  current = first
  print(current.step(current,args()))
  current = first
  local function get() print("get") return current end
  return get():step(...)
end
print(run(3,nil,5))
"""

TABLES = """
local n = 0
local function next_value(label)
  n = n+1
  print(label,n)
  return n,nil,9
end
local function run(...)
  local a={next_value("one"),tag=next_value("two"),n,next_value("three")}
  local b={n,tag=next_value("four"),(next_value("five"))}
  local c={nil,n,nil,tag=next_value("six"),...}
  local d={next_value("seven"),[1]=next_value("eight"),...}
  local e={next_value("nine"),x=nil,tag=next_value("ten"),...}
  for _,t in ipairs({a,b,c,d,e}) do
    print(t[1],t[2],t[3],t[4],t[5],t[6],t[7],t.tag)
  end
end
run(8,nil,10)
run()
"""


@pytest.mark.parametrize("kind", NATIVE_JIT)
@pytest.mark.parametrize("source", [METHODS, TABLES], ids=["receiver-order", "mixed-fields"])
def test_luajit_native_listing_and_trace(kind: str, source: str) -> None:
    if not (OUT / kind / "luajit").exists():
        pytest.skip("optional LuaJIT compiler")
    assert check_jit(kind, source.encode()) == 2


@pytest.mark.parametrize("kind", NATIVE_JIT)
@pytest.mark.parametrize("mode", ["debug", "strip"])
def test_jit_frame_spacing_and_extended_string_key(kind: str, mode: str) -> None:
    if not (OUT / kind / "luajit").exists():
        pytest.skip("optional LuaJIT compiler")
    compiler = Compiler("luajit", kind, mode)
    compiler.provenance()
    source = "".join(f'log("value{i}")\n' for i in range(260))
    method = "return Build():render(First()):finish(...)"
    original = compiler.compile(source + method)
    ops = listing(original)["functions"][0]["instructions"]
    assert [op["name"] for op in ops].count("TGETV") == 2
    result = reconstruct(original)
    assert result.source.endswith(method)
    assert result.source_map
    assert result.source_map["lines"][-1]["end_pc"] == len(ops)
    assert compare_chunks(original, compiler.compile(result.source)).status == "exact"


@pytest.mark.parametrize("kind", NATIVE_JIT)
def test_jit_aliases_and_template_slots(kind: str) -> None:
    if not (OUT / kind / "luajit").exists():
        pytest.skip("optional LuaJIT compiler")
    compiler = Compiler("luajit", kind, "strip")
    for fields in (
        "First(), tag=2, Last()",
        "nil, Read(), 4, Next(), ...",
        "Start(), flag=Observe(), Finish(), ...",
        "1, Read(), 3",
        "Read(), (Last())",
        "42, [3]=3, ...",
        "[3]=Read(), ...",
    ):
        original = compiler.compile("return {" + fields + "}")
        result = reconstruct(original)
        assert result.generated_functions == 0 and "select" not in result.source
        assert compare_chunks(original, compiler.compile(result.source)).status == "exact"


@pytest.mark.parametrize("version", RELEASES)
def test_ordered_records_and_list_flushes(version: str) -> None:
    compare(version, TABLES)
    for width in (49, 50, 51):
        fields = ",".join(str(i) for i in range(1, width + 1))
        compare(
            version,
            f"""local function read(...) print("read") return ... end
local t={{{fields},tag=read(12),read(14,nil,16)}}
print(t.tag,t[49],t[50],t[51],t[52],t[53],t[54])
""",
        )
