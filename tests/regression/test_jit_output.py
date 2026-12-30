"""Compiler controls for LuaJIT source, native effects and line attribution."""

from __future__ import annotations

import re

import pytest
from build_dialects import NATIVE_JIT
from check_patterns import runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import (
    ChunkError,
    assemble,
    assembly,
    calls,
    compare_chunks,
    control_flow,
    disassemble,
    functions,
    graphviz,
    lifetimes,
    listing,
    load,
    reconstruct,
    references,
)
from luavibes.chunk import Chunk
from luavibes.inspection.references import call_graph, call_text, reference_text
from luavibes.inspection.selection import function_text
from luavibes.jit.lower import lower
from luavibes.jit.opcodes import NAMES
from luavibes.jit.reader import FR2
from luavibes.literals import literal


@pytest.fixture(params=NATIVE_JIT)
def jit(request: pytest.FixtureRequest) -> Compiler:
    compiler = Compiler("luajit", request.param, "strip")
    try:
        compiler.provenance()
    except OSError:
        pytest.skip("Optional LuaJIT compiler")
    return compiler


def check_output(c: Compiler, source: str) -> str:
    # Both inputs here originate in the trusted tests in this file.
    vm = runtime(c)
    raw = c.compile(source)
    result = reconstruct(raw)
    assert execute(vm, source.encode()) == execute(vm, result.source.encode())
    assert compare_chunks(
        raw,
        c.compile(result.source),
        generated_functions=result.generated_functions,
        rebuilt_paths=result.rebuilt_paths,
    ).passed
    return result.source


def test_disassembly_closes_preview_and_keeps_bytes(jit: Compiler) -> None:
    data = b"s" * 171 + bytes([1, 34, 92, 0, 10]) * 60
    full = literal(data, "5.1")
    raw = jit.dump("return " + full)

    chunk = load(raw)
    text = disassemble(chunk)
    frame = listing(chunk, raw=True)["functions"][0]
    row = next(i for i in frame["instructions"] if i["name"] == "KSTR")
    idx = row["objects"][0]
    preview = row["comment"].split(f"GC{idx}=")[-1]
    assert len(preview) <= 180 and preview.endswith(f"... ({len(data)} bytes)")
    quoted = preview.split("... (")[0]
    assert re.fullmatch(r'"(?:[^"\\]|\\(?:\d{3}|.))*"', quoted)
    assert preview in text and full in text
    assert bytes.fromhex(frame["objects"][idx]["hex"]) == data
    assert assemble(assembly(raw)) == raw


def test_singular_listing_header(jit: Compiler) -> None:
    chunk = jit.compile("return function(x) return x end")
    assert "(1 instruction)" in disassemble(chunk)
    assert "1 param," in disassemble(chunk)
    assert "1 instruction  1 param " in function_text(functions(chunk))


@pytest.mark.parametrize("bind", ["k", "k, v"])
def test_iterator_register_effects(jit: Compiler, bind: str) -> None:
    chunk = jit.compile(f"for {bind} in pairs(t) do fn(k) end")
    code = listing(chunk)["functions"][0]["instructions"]
    refs = references(chunk)["functions"][0]["references"]
    found = {i["name"]: i for i in code}
    first = found["ISNEXT"]
    step = found["ITERN"]
    base = step["a"]
    assert first["target"] == step["pc"]
    assert step["result_count"] == len(bind.split(","))
    assert "specialized next" in step["comment"]
    assert "generic path" in found["ITERL"]["comment"]
    assert step.get("scratch_register") == (base + 1 if bind == "k" else None)
    for row in (first, step):
        assert row["control_register"] == base - 1
        assert base - 1 in row["writes"]
        assert any(
            x["role"] == "write" and x["target"] == f"R{base - 1}" and x["pc"] == row["pc"]
            for x in refs
        )
    gap = int(bool(chunk.header.dump_flags & FR2))
    setup = set(range(base + 1 + gap, min(base + 3 + gap, chunk.main.stack)))
    assert {base, base + 1, base - 1} | setup == set(step["writes"])
    extra = setup - {base + 1}
    fast_scratch = {base + 1} if bind == "k" else set()
    assert extra | fast_scratch == set(step.get("scratch_writes", ()))
    assert {
        r["target"]
        for r in refs
        if r["pc"] == step["pc"] and r.get("scratch") and r.get("condition") == "generic"
    } == {f"R{r}" for r in extra}
    pc = step["pc"]
    loop = found["ITERL"]
    assert loop["pc"] == pc + 1
    assert step["specialized_target"] == loop["target"]
    assert step["exhausted_pc"] == pc + 2
    assert step["generic_pc"] == pc + 1
    fast_only = (base - 1, base + 1) if bind == "k" and gap else (base - 1,)
    assert step["write_edge"] == dict(kind="next-key", target=loop["target"], registers=fast_only)
    assert loop["write_edge"] == dict(kind="taken", target=loop["target"], registers=(base - 1,))
    assert (
        next(r for r in refs if r["pc"] == first["pc"] and r["role"] == "write")["condition"]
        == "specialized"
    )
    expected = {("next-key", loop["target"]), ("exhausted", pc + 2), ("generic", pc + 1)}
    graph = control_flow(chunk)
    edges = graph["functions"][0]["edges"]
    assert {(e["kind"], e["target"]) for e in edges if e["pc"] == pc} == expected
    assert {e["kind"] for e in edges if e["pc"] == pc + 1} == {"taken", "fallthrough"}
    assert all(kind in graphviz(graph) for kind, _ in expected)
    assert {
        (r["role"], r["target"]) for r in refs if r["pc"] == pc and r["target"].startswith("PC")
    } == {(kind, f"PC{dest}") for kind, dest in expected}
    info = calls(chunk)
    site = next(s for s in info["functions"][0]["sites"] if s["pc"] == pc)
    assert site["register"] == base - 3 and site["condition"] == "generic"
    assert "(generic path only)" in call_text(info)
    assert "(generic path only)" in reference_text(references(chunk))
    assert "1 generic only" in call_graph(info)
    plain = jit.compile(f"for {bind} in Iterate(t) do fn(k) end")
    ordinary = next(
        i for i in listing(plain)["functions"][0]["instructions"] if i["name"] == "ITERC"
    )
    assert ordinary["a"] - 1 not in ordinary["writes"]
    assert "generic_pc" not in ordinary
    assert "(generic path only)" not in call_text(calls(plain))


@pytest.mark.parametrize(("op", "operator"), [("ISTC", "or"), ("ISFC", "and")])
def test_conditional_copy_marks_the_jump_path(jit: Compiler, op: str, operator: str) -> None:
    chunk = jit.compile(f"return function(a,b) return a {operator} b end")
    code = listing(chunk)["functions"][1]["instructions"]
    test, jump = code[:2]
    assert test["name"] == op and jump["name"] == "JMP"
    assert test["write_edge"] == dict(kind="execute-next", target=2, registers=(test["a"],))
    assert test["comment"] in disassemble(chunk)
    sites = references(chunk)["functions"][1]["references"]
    selected = next(r for r in sites if r["role"] == "write" and r["pc"] == 1)
    assert selected["condition"] == "execute-next" and selected["successor_pc"] == 2
    assert selected["target"] == f"R{test['a']}"


def test_iterator_without_a_specialization_guard(jit: Compiler) -> None:
    chunk = jit.compile("for k in pairs(t) do fn(k) end")
    code = listing(chunk)["functions"][0]["instructions"]
    guard = next(i for i in code if i["name"] == "ISNEXT")
    pc = guard["target"]
    names = NAMES[chunk.version]
    # Leave the displacement intact but remove the operation that can
    # replace the native step with a call. This altered chunk is never run.
    chunk.main.code[guard["pc"] - 1] = guard["word"] & ~255 | names.index("JMP")
    edges = control_flow(chunk)["functions"][0]["edges"]
    assert {e["kind"] for e in edges if e["pc"] == pc} == {"next-key", "exhausted"}
    assert all(s["pc"] != pc for s in calls(chunk)["functions"][0]["sites"])
    chunk.main.code[pc] = code[pc]["word"] & ~255 | names.index("RET0")
    assert "invalid: ITERN" in disassemble(chunk)
    with pytest.raises(ChunkError, match="no control-flow model for ITERN"):
        control_flow(chunk)


@pytest.mark.parametrize("key", ["next", "pairs"])
def test_guessed_labels_do_not_enable_iterator_specialization(jit: Compiler, key: str) -> None:
    source = f"""
local hidden=module.{key}
return function(t)
    for k,v in hidden(t) do observe(k,v) end
end,hidden
"""
    raw = jit.compile(source)
    a = reconstruct(raw)
    b = reconstruct(raw, infer_names=True)
    assert any(h.name == key + "_value" for h in b.inferred_names)
    assert compare_chunks(jit.compile(a.source), jit.compile(b.source)).status == "exact"
    assert "ISNEXT" not in disassemble(jit.compile(b.source))
    # If the name came from actual debug metadata, keep it.
    named = Compiler("luajit", jit.release, "debug").compile(source.replace("hidden", key))
    assert "ISNEXT" in disassemble(named)
    assert reconstruct(named).source == reconstruct(named, infer_names=True).source


@pytest.mark.parametrize("mode", ["debug", "strip"])
@pytest.mark.parametrize("key,inputs", [("pairs", "pairs(t)"), ("next", "next,t")])
def test_specialized_alias_and_generic_copy(
    jit: Compiler, mode: str, key: str, inputs: str
) -> None:
    compiler = Compiler("luajit", jit.release, mode)
    source = f"""
        local {key}={key}
        for k,v in {inputs} do observe(k,v) end
        local generic={key}
        for k,v in {inputs.replace(key, "generic")} do observe(k,v) end
    """
    raw = compiler.compile(source)
    for patterns in (True, False):
        result = reconstruct(raw, use_patterns=patterns)
        result.require_strict()
        rebuilt = compiler.compile(result.source)
        assert compare_chunks(raw, rebuilt).status == "exact"
        code = listing(rebuilt)["functions"][0]["instructions"]
        assert [i["name"] for i in code if i["name"] in ("ITERN", "ITERC")] == ["ITERN", "ITERC"]
        assert any(d.code == "iterator-alias" for d in result.diagnostics) == (mode == "strip")


def test_iterator_spelling_follows_nested_capture(jit: Compiler) -> None:
    raw = jit.compile("""
        local pairs=pairs
        return function()
          return function(t) for k,v in pairs(t) do observe(k,v) end end
        end
    """)
    for names in (True, False):
        result = reconstruct(raw, infer_names=names)
        assert "local pairs = pairs" in result.source
        assert compare_chunks(raw, jit.compile(result.source)).status == "exact"
    # The alias cannot absorb a bare global read in another closure.
    source = """
        local t={7}
        local function later() return pairs end
        local pairs=pairs
        _G.pairs=function() print("replacement"); return next,{8} end
        for k,v in pairs(t) do print(k,v) end
        for k,v in later()(t) do print(k,v) end
    """
    assert "local pairs = pairs" not in check_output(jit, source)


@pytest.mark.parametrize(
    "body",
    [
        ", ".join(f"key{i} = {i}" for i in range(14)),
        ", ".join(str(i) for i in range(1, 48)),
    ],
)
def test_nested_template_field_origins(jit: Compiler, body: str) -> None:
    c = jit.compile("return {{" + body + "}}")
    result = reconstruct(c)
    assert result.source_map
    code = listing(c)["functions"][0]["instructions"]
    row = next(i for i in code if i["name"] == "TDUP" and i["a"] == 1)
    fields = [v for v in result.source_map["lines"] if v["kind"] == "field"]
    assert len(fields) > 1
    assert all(
        v["start_pc"] == v["pc"] == v["end_pc"] == row["pc"] and v["offset"] == row["offset"]
        for v in fields
    )
    assert compare_chunks(c, jit.compile(result.source)).passed


@pytest.mark.parametrize(
    "source",
    [
        "while true do f() if done() then return end end",
        "repeat f() until done()",
        "local i=1 while i<12 do action(i) i=i+1 end",
    ],
)
def test_loop_marker_keeps_its_native_origin(jit: Compiler, source: str) -> None:
    c = jit.compile(source)
    r = reconstruct(c)
    assert r.source_map
    hint = next(i for i in listing(c)["functions"][0]["instructions"] if i["name"] == "LOOP")
    header = next(v for v in r.source_map["lines"] if v["kind"] in ("while", "repeat"))
    assert hint["flow"] == "next" and hint["target"] is None
    assert header["pc"] == hint["pc"] or hint["pc"] in header["related_pcs"]
    assert r.source == reconstruct(c, source_map=False).source


def test_unreachable_comment_uses_native_pc(jit: Compiler) -> None:
    c = jit.compile("local x; goto done; x=true; ::done:: return x")
    result = reconstruct(c)
    assert result.source_map
    lines = result.source.splitlines()
    note = next(i for i, t in enumerate(lines) if "Unreachable code" in t)
    row = result.source_map["lines"][note + 1]
    assert f"(instruction {row['pc']})" in lines[note]
    op = listing(c)["functions"][0]["instructions"][row["pc"] - 1]
    assert op["name"] == "KPRI" and op["offset"] == row["offset"]


def test_short_circuit_materializer_is_not_a_dead_source_branch(jit: Compiler) -> None:
    c = jit.compile("local i=0 while i<5 do i=i+1 local v=i>1 and not F(i) if v then G(i) end end")
    result = reconstruct(c)
    assert "Unreachable code" not in result.source
    assert " and " in result.source and "not F(" in result.source
    assert compare_chunks(c, jit.compile(result.source)).status == "exact"
    assert result.source_map
    values = [r for r in listing(c)["functions"][0]["instructions"] if r["name"] == "KPRI"]
    assert len(values) == 2
    mapped = result.source_map["lines"]
    assert any(
        r["pc"] and r["start_pc"] <= values[0]["pc"] < values[1]["pc"] <= r["end_pc"]
        for r in mapped
    )


def test_trailing_argument_and_callback_chain_have_parent_origins(jit: Compiler) -> None:
    source = "return f(function(x) return x end, obj.field)"
    chunk = jit.compile(source)
    result = reconstruct(chunk)
    assert result.source_map
    entry = next(
        row
        for row, text in zip(result.source_map["lines"], result.source.splitlines(), strict=True)
        if "obj.field" in text
    )
    assert entry["function"] == "main" and entry["kind"] == "argument"
    code = listing(chunk)["functions"][0]["instructions"]
    assert code[entry["end_pc"] - 1]["name"] == "TGETS"
    assert compare_chunks(chunk, jit.compile(result.source)).status == "exact"
    for source in (
        "out:connect(1,function(s)return s end):slot(2).cb=function(v)return v end",
        "return function()return 7 end, Next()",
        "return (function(x) return x end)(42)",
        "return ({" + ",".join(f"key{i}={i}" for i in range(16)) + "})[k]",
    ):
        raw = jit.compile(source)
        r = reconstruct(raw)
        assert r.source_map
        extra = next(row for row in r.source_map["lines"] if row["kind"] == "continuation")
        assert extra["function"] == "main" and extra["start_pc"] <= extra["pc"] <= extra["end_pc"]
        assert compare_chunks(raw, jit.compile(r.source)).passed


def test_open_table_prefix_and_trailing_holes(jit: Compiler) -> None:
    source = """
local function emit(v)
    print("item",v)
    return v,nil,v,nil
end
local function test(a,b)
    local values = {emit(a), emit(b or 7), emit(b)}
    for i=1,6 do print(i,values[i]) end
end
test(1,false)
test(2,nil)
test(3,5)
"""
    text = check_output(jit, source)
    assert "append_values" not in text and "select_values" not in text


def test_named_field_and_vararg_tail_do_not_introduce_global_reads(jit: Compiler) -> None:
    source = """
local builtin=select
local calls=0
select=function(...) calls=calls+1 return builtin(...) end
local function pack(...) return {n=select("#",...),...} end
local t=pack(1,nil,3,nil)
print(calls,t.n,t[1],t[2],t[3],t[4])
"""
    r = check_output(jit, source)
    assert "append_values" not in r and "select_values" not in r


def test_conditional_constructor_preserves_effects(jit: Compiler) -> None:
    source = """
local function run(x,y)
  local n=0
  local function next_value(a)
    n=n+1
    print(n,a)
    return a,7
  end
  local t={a=x,b=next_value(x) or 1,c=next_value(y) or 4,d=(x and y) or 9}
  print(t.a,t.b,t.c,t.d,n)
end
run(nil,2)
run(false,true)
run(4,false)
"""
    text = check_output(jit, source)
    assert "b = nil" not in text and "c = nil" not in text


def test_existing_table_can_be_seen_before_a_write(jit: Compiler) -> None:
    source = """
local calls=0
local t={value=nil}
local function observe()
  calls=calls+1
  print(t.value,calls)
  return false
end
setmetatable(t,{__newindex=function(t,k,v) print("store",v) rawset(t,k,v) end})
t.value=observe() or 6
print(t.value)
"""
    check_output(jit, source)


@pytest.mark.parametrize(
    "body",
    [
        "local v=a and a.x or b.x return v",
        "local v=a and pick(a) or b.x return v",
        "if a and a.x or b and b.x then return true end return false",
    ],
)
def test_reconstructed_single_use_short_circuits(jit: Compiler, body: str) -> None:
    src = (
        """
local function pick(p) print("pick",p.x) return p.x,nil end
local function choose(a,b)
"""
        + body
        + """
end
for i=1,4 do
  local a= i==1 and false or {x=i==2 and 0 or i>2}
  if i==1 then a=false end
  print(choose(a,{x=6}))
end
"""
    )
    text = check_output(jit, src)
    assert "skip_to" not in text


def test_closed_lifetime_does_not_box_unrelated_loop_values(jit: Compiler) -> None:
    source = """
local function sample()
  local read,write
  do
    local entry={1}
    for i=1,3 do entry[1]=entry[1]+i end
    read=function()return entry[1]end
    write=function(n)entry[1]=n end
  end
  local entry=15
  print(entry,read())
  write(7)
  print(entry,read())
end
sample()
"""
    result = check_output(jit, source)
    assert "_cell" not in result and "captured_" in result


def test_multiple_closed_slots_keep_distinct_closures(jit: Compiler) -> None:
    source = """
local f,g,again
do
  local a=1
  f=function() a=a+1 return a end
  again=function() return a end
end
do
  local b=9
  g=function() b=b-1 return b end
end
local c=3
print(c,f(),g(),again(),f(),g())
"""
    result = check_output(jit, source)
    assert "_cell" not in result


def test_capture_per_iteration_stays_distinct(jit: Compiler) -> None:
    source = """
local saved={}
for i=1,4 do
  local a={i}
  saved[i]=function()a[1]=a[1]+1 return a[1] end
end
print(saved[1](),saved[4](),saved[2](),saved[1]())
"""
    check_output(jit, source)


def test_global_functions_and_later_capture_reuse_a_slot(jit: Compiler) -> None:
    source = """
local t={parse=function(x) return x+2 end, pack=function(x) return x-2 end}
function Left(x) return t.parse(x) end
function Right(x) return t.pack(x) end
local later=4
local read=function() return later end
print(Left(5),Right(3),read())
"""
    result = check_output(jit, source)
    assert "\nfunction Left(" in result and "\nfunction Right(" in result
    assert "local r1 = 4" in result


def test_value_use_order_is_independent_of_branch_traversal(jit: Compiler) -> None:
    chunk = jit.compile("local a,b=... if a then F(b) else Q(b) end return b")
    values = lifetimes(chunk, ssa=True)["functions"][0]["values"]
    assert values == lifetimes(chunk)["functions"][0]["values"]
    assert all(v["uses"] == sorted(v["uses"]) for v in values)
    assert any(len(v["uses"]) == 3 for v in values)


def test_open_arguments_after_frame_gap(jit: Compiler) -> None:
    chunk = lower(jit.compile("return f(...)"))
    tail = next(
        i for i in listing(chunk)["functions"][0]["instructions"] if i["name"] == "TAILCALL"
    )
    assert tail["open_read_from"] == tail["reads"][1] == 1 + chunk.main.call_gap
    assert "c_return_pc" not in tail and "open_write_from" not in tail


@pytest.mark.parametrize("final", ["1", "nil", "false", '"last"'])
def test_aliased_computed_key_precedes_reserved_field(jit: Compiler, final: str) -> None:
    # LuaJIT hoists literal values into TDUP. Folding the last store
    # into a template can put it before the computed-key write.
    src = f"""
local t={{x=nil}}
t[tostring("x")]=7
t.x={final}
print(t.x)
"""
    text = check_output(jit, src)
    assert f".x = {final}" in text


@pytest.mark.parametrize(
    "prefix",
    [
        "[0]=true, x or 6",
        "1, x or 6, nil",
        "nil, nil, [0]=1, x or 6",
        "[0]=true, 1, [7]=7, [9]=9, (x or nil)",
        "1, nil, nil, 4, 5, [1]=math.abs(-2), type(x) and 2 or nil",
        "[0]=true, [73]=true, x or 6",
        "1, [1]=x or 2, nil, nil, 4, 5",
        "1, nil, 3, nil, [0]=true, [1]=x or 2, [3]=x or 4, [5]=5",
        "nil,nil,nil,4,5,[6]=6,[7]=7,[8]=8,x or 9",
    ],
)
def test_sparse_constructor_uses_native_open_tail(jit: Compiler, prefix: str) -> None:
    src = f"""
local function many() return 7,nil,3,nil,4 end
local t={{{prefix},many()}}
print(#t,t[0],t[1],t[2],t[3],t[4],t[5],t[6],t[7],t[8],t[73])
"""
    # Holes permit multiple length boundaries. Check the serialized forms
    # on the same compiler to catch array/hash allocation differences.
    data = jit.dump(src)
    r = reconstruct(load(data))
    assert "append_values" not in r.source
    vm = runtime(jit)
    rebuilt = jit.dump(r.source)
    assert execute(vm, data) == execute(vm, rebuilt)
    assert compare_chunks(load(data), load(rebuilt)).passed


def test_sparse_template_retains_allocated_array(jit: Compiler) -> None:
    source = "local t={1," + "nil," * 62 + "64,65} print(#t,t[64],t[65])"
    a = jit.compile(source)
    r = reconstruct(a)
    assert compare_chunks(a, jit.compile(r.source)).status == "exact"


def test_mixed_template_and_open_tail_cover_native_stores(jit: Compiler) -> None:
    source = 'local x=... return {"' + "a" * 38 + '", x, "' + "b" * 33 + '", "' + "c" * 74 + '"}'
    chunk = jit.compile(source)
    code = listing(chunk)["functions"][0]["instructions"]
    template = next(i["pc"] for i in code if i["name"] == "TDUP")
    store = next(i["pc"] for i in code if i["name"] == "TSETB")
    r = reconstruct(chunk)
    assert r.source_map
    fields = [v for v in r.source_map["lines"] if v["kind"] == "field"]
    assert any(v["start_pc"] <= template < store <= v["end_pc"] for v in fields)

    chunk = jit.compile("return {function()end, obj:f(1)}")
    r = reconstruct(chunk)
    assert r.source_map
    code = listing(chunk)["functions"][0]["instructions"]
    field = [v for v in r.source_map["lines"] if v["kind"] == "field"][-1]
    assert code[field["pc"] - 1]["name"] == "CALL"
    assert code[field["end_pc"] - 1]["name"] == "TSETM"


def test_loop_end_points_to_reachable_edge(jit: Compiler) -> None:
    chunk = jit.compile("while true do if cond then step() else return end end")
    code = listing(chunk)["functions"][0]["instructions"]
    jumps = [i["pc"] for i in code if i["name"] == "JMP" and i["target"] == 1]
    assert len(jumps) == 2
    r = reconstruct(chunk)
    assert r.source_map
    end = next(v for v in r.source_map["lines"] if v["kind"] == "end")
    assert end["pc"] == jumps[0]


@pytest.mark.parametrize(
    "src",
    [
        "while a do if b then break end end",
        "repeat repeat x() until y until z",
        "repeat repeat repeat x() until y until z until w",
        "local a,b=... return function() while a[b] do step(a) end end",
    ],
)
def test_distinct_loop_markers_remain_addressable(jit: Compiler, src: str) -> None:
    c = jit.compile(src)
    result = reconstruct(c)
    assert result.source_map
    markers = [
        (f["path"], i["pc"])
        for f in listing(c)["functions"]
        for i in f["instructions"]
        if i["name"] == "LOOP"
    ]
    headers = [v for v in result.source_map["lines"] if v["kind"] in ("while", "repeat")]
    assert len(markers) == len(headers) > 0
    for (path, pc), line in zip(markers, headers, strict=True):
        assert line["function"] == path and pc in [line["pc"], *line["related_pcs"]]
    assert compare_chunks(c, jit.compile(result.source)).passed


def test_boolean_join_preserves_early_falsy_result(jit: Compiler) -> None:
    source = """
local function choose(p)
  return type(p)=="table" and p:first("input") and p:second(1,1)~="no"
end
local p={}
function p:first(s) print("first",s) return self.answer end
function p:second(a,b) print("second",a,b) return self.key end
print(choose(3),choose(p))
p.answer=false
print(choose(p))
p.answer=0
print(choose(p))
p.key="no"
print(choose(p))
"""
    recovered = check_output(jit, source)
    assert "skip_to" not in recovered and "::L" not in recovered


def test_temporary_can_snapshot_a_table_before_a_key_read(jit: Compiler) -> None:
    source = """
local data={field=true}
local accesses=0
local key=setmetatable({}, {__index=function()
    accesses=accesses+1
    if accesses==2 then data={field=false} end
    return "field"
end})
local function target()
  if type(key.value)=="string" and data[key.value] then
    return true
  end
  return false
end
print(target(),accesses,data.field)
"""
    check_output(jit, source)


def test_guarded_table_alternative_keeps_evaluation_order(jit: Compiler) -> None:
    source = """
local function pick(p)
  local t=p.have and {p.item} or p.other.item
  return t[1]
end
local alt=setmetatable({}, {__index=function() print("alternate") return {2} end})
print(pick({have=true, item=false, other=alt}))
print(pick({have=false, item=true, other=alt}))
"""
    check_output(jit, source)


def test_single_result_iterator_fast_write_edges(jit: Compiler) -> None:
    chunk = jit.compile("return function(t) for key in pairs(t) do observe(key) end end")
    original = listing(chunk)["functions"][1]["instructions"]
    gate = next(row for row in original if row["name"] == "ISNEXT")
    step = next(row for row in original if row["name"] == "ITERN")
    scratch = f"R{step['a'] + 1}"
    xrefs = references(chunk)["functions"][1]["references"]
    write = next(
        row
        for row in xrefs
        if row["op"] == "ITERN" and row["role"] == "write" and row["target"] == scratch
    )
    assert write["scratch"]
    assert write["condition"] == (
        "next-key" if chunk.header.dump_flags & FR2 else "next-key-or-generic"
    )

    # This modified self-authored dump is used only for static inspection.
    # Without ISNEXT, ITERN has no generic fallback edge.
    chunk.main.children[0].code[gate["pc"] - 1] = gate["word"] & ~255 | NAMES[chunk.version].index(
        "JMP"
    )
    rows = listing(chunk)["functions"][1]["instructions"]
    fast = next(row for row in rows if row["name"] == "ITERN")
    assert "generic_pc" not in fast
    assert set(fast["write_edge"]["registers"]) == {fast["a"] - 1, fast["a"], fast["a"] + 1}
    xrefs = references(chunk)["functions"][1]["references"]
    writes = [row for row in xrefs if row["op"] == "ITERN" and row["role"] == "write"]
    assert all(row["condition"] == "next-key" for row in writes)


@pytest.mark.parametrize("names", ["key", "key, value"])
def test_iterator_shared_writes_preserve_successor_kinds(jit: Compiler, names: str) -> None:
    chunk = jit.compile(f"return function(t) for {names} in pairs(t) do observe(key) end end")
    rows = listing(chunk)["functions"][1]["instructions"]
    step = next(row for row in rows if row["name"] == "ITERN")
    loop = rows[step["pc"]]
    # Share the continuation with exhaustion. The branch kind still determines
    # whether the writes happen. This fixture is for static inspection only.
    chunk.main.children[0].code[loop["pc"] - 1] = (loop["word"] & 65535) | (32768 << 16)
    writes = [
        ref
        for ref in references(chunk)["functions"][1]["references"]
        if ref["pc"] == step["pc"] and ref["role"] == "write"
    ]
    assert len(writes) == len({ref["target"] for ref in writes})
    key = next(ref for ref in writes if ref["target"] == f"R{step['a']}")
    assert key["successors"] == [
        dict(kind="next-key", target=step["exhausted_pc"]),
        dict(kind="generic", target=step["generic_pc"]),
    ]
    assert key["condition"] == "next-key-or-generic"
    assert any(
        ref["target"] == f"R{step['a'] - 1}"
        and ref["condition"] == "next-key"
        and ref["successor_pc"] == step["exhausted_pc"]
        for ref in writes
    )


@pytest.mark.parametrize(
    ("body", "boxed"),
    [
        ("while more() do local y=read(); BODY end", False),
        ("for k,v in ipairs(values) do if v then local y=read(v); BODY end end", False),
        ("for k,v in ipairs(values) do local y; if v then y=read(v) end; BODY end", True),
    ],
)
def test_later_iteration_storage_preserves_earlier_capture(
    jit: Compiler, body: str, boxed: bool
) -> None:
    callback = "keep(function(n) y=y+n; return y end)"
    source = (
        "local x=mark(); local function before() return x end; "
        + body.replace("BODY", callback)
        + "; return before()"
    )
    original = jit.compile(source)
    result = reconstruct(original, strict=True)
    rebuilt = jit.compile(result.source)
    assert [u.index for u in original.main.children[0].upvalues] == [0]
    assert [u.index for u in rebuilt.main.children[0].upvalues] == [0]
    assert result.source_map
    rows = result.source_map["lines"]
    if boxed:
        # The conditional initialization needs a separate cell. It must
        # be available before the loop, after the earlier closure.
        helper = next(i for i, row in enumerate(rows) if row["kind"] == "prelude")
        loop = next(i for i, row in enumerate(rows) if row["kind"] == "forin")
        assert any(row["function"] == "main.0" for row in rows[:helper])
        assert helper < loop and rows[helper]["pc"] is None
    else:
        assert result.generated_functions == 0
        assert compare_chunks(original, rebuilt).status == "exact"
    for text in (source, result.source):
        harness = f"""
local values, saved = {{1,2}}, {{}}
local i=0
local function mark() return 9 end
local function more() return i<2 end
local function read() i=i+1; return i*10 end
local function keep(f) saved[#saved+1]=f end
local got=(function()
{text}
end)()
assert(got==9 and #saved==2)
assert(saved[2](5)==25 and saved[1](1)==11 and saved[2](0)==25)
"""
        assert execute(runtime(jit), harness.encode()) == (b"", b"")


def test_stripped_iterator_spellings(jit: Compiler) -> None:
    def iterator_steps(chunk: Chunk) -> list[str]:
        return [
            op["name"]
            for frame in listing(chunk)["functions"]
            for op in frame["instructions"]
            if op["name"] in ("ITERN", "ITERC")
        ]

    mixed = """return function(pairs,t)
        local plain=pairs
        for k,v in pairs(t) do observe(k,v) end
        for k,v in plain(t) do observe(k,v) end
    end"""
    inherited = """return function(next)
        return function()
            return function(t) for k,v in next,t do observe(k,v) end end
        end
    end"""
    field = """local pairs=registry.pairs
    return function(t) for k,v in pairs(t) do observe(k,v) end end"""
    sibling = """local saved=function() return pairs end
    local pairs=pairs
    return saved,function(t) for k,v in pairs(t) do observe(k,v) end end"""
    generic = """return function(iter,t)
        for k,v in iter,t do observe(k,v) end
    end"""
    shadowed = """local saved=function() return pairs,next end
    local pairs=pairs
    return saved,function(t) for k,v in pairs(t) do observe(k,v) end end"""
    sources = [mixed, inherited, field, sibling, generic, shadowed]
    original = [jit.compile(src) for src in sources]
    result = [reconstruct(c, strict=True) for c in original]
    rebuilt = [jit.compile(r.source) for r in result]

    for a, b, recovered in zip(original[:-1], rebuilt[:-1], result[:-1], strict=True):
        assert compare_chunks(a, b).status == "exact"
        assert iterator_steps(a) == iterator_steps(b)
        assert recovered.source_map is not None
        native = {
            f["path"]: {i["pc"]: i["name"] for i in f["instructions"]}
            for f in listing(a)["functions"]
        }
        anchors = [line for line in recovered.source_map["lines"] if line["kind"] == "forin"]
        lines = [
            n
            for n, text in enumerate(recovered.source.splitlines(), 1)
            if text.lstrip().startswith("for ")
        ]
        assert [row["generated_line"] for row in anchors] == lines
        assert all(native[row["function"]][row["pc"]] in ("ISNEXT", "JMP") for row in anchors)

    assert iterator_steps(rebuilt[0]) == ["ITERN", "ITERC"]
    assert iterator_steps(rebuilt[4]) == ["ITERC"]
    assert iterator_steps(original[-1]) == ["ITERN"]
    assert iterator_steps(rebuilt[-1]) == ["ITERC"]
    assert "return pairs, next" in result[-1].source
    for recovered in result[:4]:
        assert any(d.code == "iterator-spelling" for d in recovered.diagnostics)
    for recovered in result[4:]:
        assert all(d.code != "iterator-spelling" for d in recovered.diagnostics)

    for generator in ("pairs", "adapter"):
        for src in (mixed, result[0].source):
            harness = f"""
local seen={{}}
local function observe(k,v) seen[#seen+1]=10*k+v end
local run=(function()
{src}
end)()
local function step(t,k) return next(t,k) end
local function adapter(t) return step,t,nil end
run({generator},{{1,2}})
assert(#seen==4 and seen[1]==11 and seen[2]==22 and seen[3]==11 and seen[4]==22)
"""
            assert execute(runtime(jit), harness.encode()) == (b"", b"")
