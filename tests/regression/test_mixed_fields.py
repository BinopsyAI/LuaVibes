"""Compare independent native listings, recovered source and effect traces."""

from __future__ import annotations

import pytest
from build_dialects import NATIVE_JIT, OUT
from check_dialects import check_jit
from pattern_compilers import Compiler
from targets import RELEASES
from test_review import compare

from luavibes import compare_chunks, listing, reconstruct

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


@pytest.mark.parametrize("version", RELEASES)
@pytest.mark.parametrize("mode", ["debug", "strip"])
def test_quoted_record_keys_after_short_circuit_fields(version: str, mode: str) -> None:
    cc = Compiler("target", RELEASES[version][0], mode)
    body = """
        local t = {
          ["first.key"] = {value = fetch(1) or ""},
          ["second-key"] = {value = fetch(2) or ""},
          ["end"] = {value = fetch(3)}
        }
        return t
    """
    original = cc.compile(body)
    result = reconstruct(original, strict=True)
    assert compare_chunks(original, cc.compile(result.source)).status == "exact"
    assert result.source.count('["end"]') == 1
    assert result.source_map
    field = next(
        r
        for r, line in zip(result.source_map["lines"], result.source.splitlines(), strict=True)
        if '["end"]' in line
    )
    code = listing(original)["functions"][0]["instructions"]
    assert code[field["end_pc"] - 1]["name"] in ("SETFIELD", "SETTABLE")


@pytest.mark.parametrize("version", RELEASES)
@pytest.mark.parametrize("key", ['"a.a"', '"end"', "1", "key(1)"])
@pytest.mark.parametrize("first", [False, True])
def test_private_record_child_keeps_its_list_batch(version: str, key: str, first: bool) -> None:
    cc = Compiler("target", RELEASES[version][0], "strip")
    record = f"[{key}]={{value=mark(2) or empty()}}"
    items = [record, "mark(1)"] if first else ["mark(1)", record]
    body = "return {" + ", ".join([*items, "tail(3)"]) + "}"
    original = cc.compile(body)
    result = reconstruct(original, strict=True)
    assert not result.generated_functions
    assert compare_chunks(original, cc.compile(result.source)).status == "exact"


@pytest.mark.parametrize("version", RELEASES)
def test_computed_key_overlap_and_escaped_child_identity(version: str) -> None:
    compare(
        version,
        """
        local function mark(n) print("field", n) return n end
        local function key(n) print("key", n) return n end
        local function tail() print("tail") return 7,nil,9 end
        for i=1,5 do
            local list={mark(1),[key(i)]={v=mark(2) or ""},tail()}
            print(list[1],list[2],list[3],list[4],list[5] and list[5].v)
        end
        local child={v=mark(2) or ""}
        local parent={mark(1),["a.a"]=child,["end"]=child,tail()}
        print(parent["end"]==child,parent["a.a"]==parent["end"])
        """,
    )


@pytest.mark.parametrize("version", RELEASES)
def test_quoted_record_keeps_later_mutations_separate(version: str) -> None:
    compare(
        version,
        """
        local function fetch(x) print("fetch",x); return x end
        local t={["a.a"]={v=fetch(1) or ""},["b.b"]={v=fetch(2) or ""}}
        local alias=t
        print(alias["c.c"])
        t["c.c"]={v=fetch(3)}
        print(alias["c.c"].v)
        """,
    )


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
@pytest.mark.parametrize("name", ["goto", "global", "método"])
def test_jit_method_identifiers_across_pool_boundaries(kind: str, name: str) -> None:
    if not (OUT / kind / "luajit").exists():
        pytest.skip("optional LuaJIT compiler")
    method = f"return Build():{name}(...)"
    for mode in ("debug", "strip"):
        compiler = Compiler("luajit", kind, mode)
        for size in (0, 260):
            source = "".join(f'log("item{i}")\n' for i in range(size)) + method
            original = compiler.compile(source)
            result = reconstruct(original)
            assert result.source.endswith(method)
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


@pytest.mark.parametrize("kind", NATIVE_JIT)
@pytest.mark.parametrize("mode", ["debug", "strip"])
def test_table_writes_after_initialization(kind: str, mode: str) -> None:
    from check_patterns import runtime
    from validate import execute

    if not (OUT / kind / "luajit").exists():
        pytest.skip("optional LuaJIT compiler")
    compiler = Compiler("luajit", kind, mode)
    for source in (
        "local t={1} t.x=2 return t",
        "local t={1} t.x=V return t",
        "local t={1} t[2]=2 return t",
        "local t={1} t['abc!']=Find() return t",
        "local t={1,type} t[8]=8 print(#t)",
        "return {1, x=V}",
        "return {nil,2,[1]=V,3,4}",
    ):
        original = compiler.compile(source)
        result = reconstruct(original)
        assert compare_chunks(original, compiler.compile(result.source)).status == "exact"

    # For a table with holes the original parser's array allocation can
    # differ from that of the dumped chunk. Compare the two serialized forms.
    from luavibes import load

    vm = runtime(compiler)
    for source in (
        "local t={nil,4,x=type(0)} print(#t,t[2],t.x)",
        "local t={1,nil,4,x=2} print(#t,t[1],t[3])",
        "local i=2 local t={[i]=type,[0]=3,x=print} print(#t,t[0])",
        "local t={1,type} t[8]=8 table.insert(t,3) print(t[3],t[9])",
    ):
        data = compiler.dump(source)
        result = reconstruct(load(data))
        assert execute(vm, data) == execute(vm, compiler.dump(result.source))


@pytest.mark.parametrize("kind", [*NATIVE_JIT, *RELEASES])
def test_method_lookup_can_run_before_argument_evaluation(kind: str) -> None:
    program = """
    local function run(x)
      local v=x:first()
      return x:second(v)
    end
    local x=setmetatable({}, {__index=function(_,k)
      print(k)
      return function() return 1 end
    end})
    print(run(x))
    print(x:second(x:first()))
    """
    if kind in NATIVE_JIT:
        if not (OUT / kind / "luajit").exists():
            pytest.skip("optional LuaJIT compiler")
        assert check_jit(kind, program.encode()) == 2
    else:
        compare(kind, program)


@pytest.mark.parametrize("kind", [*NATIVE_JIT, *RELEASES])
def test_wide_arguments_keep_fixed_nils_before_varargs(kind: str) -> None:
    if kind in NATIVE_JIT:
        if not (OUT / kind / "luajit").exists():
            pytest.skip("optional LuaJIT compiler")
        compiler = Compiler("luajit", kind, "strip")
    else:
        compiler = Compiler("target", RELEASES[kind][0], "strip")
    for value in ("1," + "nil," * 150 + "...", ",".join(map(str, range(1, 133)))):
        source = "return take(x:m(" + value + "))"
        original = compiler.compile(source)
        result = reconstruct(original)
        assert "".join(result.source.split()) == source.replace(" ", "")
        assert compare_chunks(original, compiler.compile(result.source)).status == "exact"


@pytest.mark.parametrize("kind", NATIVE_JIT)
def test_jit_capture_slots_and_loop_marker(kind: str) -> None:
    from luavibes import assemble, assembly, load

    if not (OUT / kind / "luajit").exists():
        pytest.skip("optional LuaJIT compiler")
    compiler = Compiler("luajit", kind, "strip")
    data = compiler.dump(
        "local a=Read() while a do a=Step(a) end "
        "return function(b) return function() return a,b end end"
    )
    frames = listing(load(data))["functions"]
    (marker,) = (r for r in frames[0]["instructions"] if r["name"] == "LOOP")
    assert marker["target"] is None and marker["region_end"] > marker["pc"]
    assert marker["flow"] == "next"
    (closure,) = (r for r in frames[1]["instructions"] if r["name"] == "FNEW")
    assert "capture U0 <- U0, capture U1 <- R0" in closure["comment"]
    assert closure["reads"] == (0,) and closure["upvalues"] == [0]
    assert assemble(assembly(data)) == data


@pytest.mark.parametrize("kind", [*NATIVE_JIT, *RELEASES])
def test_method_lookup_precedes_short_circuit_argument(kind: str) -> None:
    if kind in NATIVE_JIT:
        if not (OUT / kind / "luajit").exists():
            pytest.skip("optional LuaJIT compiler")
        compiler = Compiler("luajit", kind, "strip")
    else:
        compiler = Compiler("target", RELEASES[kind][0], "strip")
    for source in (
        "return A:m(B or C, ...)",
        "return function(x,b,c) return x:m(b and c) end",
        "return function(x,b,c) return x:m(b and c or 1) end",
    ):
        original = compiler.compile(source)
        result = reconstruct(original)
        assert ":m(" in result.source
        assert compare_chunks(original, compiler.compile(result.source)).status == "exact"
    program = """
    local active=false
    local obj=setmetatable({}, {__index=function(_,name)
      active=not active
      print(name,active)
      return function(self,x) return x end
    end})
    local function operand() print("operand") return 23 end
    for i=1,4 do print(obj:test(active and operand() or 5)) end
    """
    if kind in NATIVE_JIT:
        assert check_jit(kind, program.encode()) == 2
    else:
        compare(kind, program)


@pytest.mark.parametrize("version", RELEASES)
@pytest.mark.parametrize("mode", ["debug", "strip"])
def test_puc_extended_method_key_and_conditional_argument(version: str, mode: str) -> None:
    compiler = Compiler("target", RELEASES[version][0], mode)
    prelude = "return function(x,p,q,log)\n" + "".join(f'log("item{i}")\n' for i in range(260))
    for expression in ("x:step(p or q)", "Build():global(q)", "x:step(q)"):
        original = compiler.compile(prelude + "return " + expression + "\nend")
        instructions = listing(original)["functions"][1]["instructions"]
        ops = [row["name"] for row in instructions]
        load = max(i for i, name in enumerate(ops) if name == "LOADK")
        if version == "5.5":
            assert ops[load + 1 : load + 3] == ["MOVE", "GETTABLE"]
        else:
            assert ops[load + 1] == "SELF"
        result = reconstruct(original)
        assert (":step(" if "step" in expression else ":global(") in result.source
        assert result.source_map
        assert any(
            line["kind"] == "return"
            and line["function"] == "main.0"
            and line["start_pc"] <= load + 1 <= line["end_pc"]
            for line in result.source_map["lines"]
        )
        assert compare_chunks(original, compiler.compile(result.source)).status == "exact"
