"""Synthetic controls for issues found by comparing recovered text to native listings."""

from __future__ import annotations

import pytest
from build_dialects import NATIVE_JIT
from check_patterns import runtime
from pattern_compilers import Compiler
from targets import RELEASES
from validate import execute

from luadec import compare_chunks, listing, load, reconstruct, references
from luadec.chunk.prototype import Local

PROFILES = [
    *(Compiler("target", v[0], "strip") for v in RELEASES.values()),
    *(Compiler("luajit", k, "strip") for k in NATIVE_JIT),
    Compiler("lnum", "lnum32", "strip"),
    Compiler("lnum", "lnum64", "strip"),
]


@pytest.fixture(params=PROFILES, ids=lambda c: c.name)
def compiler(request: pytest.FixtureRequest) -> Compiler:
    c: Compiler = request.param
    try:
        c.provenance()
    except OSError:
        pytest.skip("optional compiler unavailable")
    return c


def test_capture_after_short_circuit_and_list(compiler: Compiler) -> None:
    source = """
    if First() or Next() then Left() else Right() end
    local values={...}
    return function() return values end
    """
    chunk = compiler.compile(source)
    r = reconstruct(chunk)
    assert "if First() or Next() then" in r.source and "else" in r.source
    assert "{...}" in r.source and not r.generated_functions
    assert "skip_to" not in r.source and "goto " not in r.source
    assert compare_chunks(chunk, compiler.compile(r.source)).passed


def test_effectful_predicates_and_branch_side_effects(compiler: Compiler) -> None:
    source = """
    local function mark(v) print(v) return v end
    local function choose(a,b,c)
      if mark(a) or mark(b) then
        mark('hit')
      elseif mark(c) then
        mark('alternate')
      else
        mark('miss')
      end
      local x={mark(12),mark(13),mark(14)}
      return function() return x[1],x[3] end
    end
    for _,a in ipairs({true,false}) do
      for _,b in ipairs({true,false}) do
        print(choose(a,b,not b)())
        print(choose(a,b,false)())
      end
    end
    """
    vm = runtime(compiler)
    rec = reconstruct(compiler.compile(source))
    assert execute(vm, source.encode()) == execute(vm, rec.source.encode())


def test_saved_closure_on_reentry(compiler: Compiler) -> None:
    source = """
    local keep
    local n=0
    repeat
      n=n+1
      if keep then print(keep()) end
      local value=n*3
      keep=function() return value end
      if n%3==0 then value=value-1 end
    until n>4 and n%2==0
    print(keep())
    """
    vm = runtime(compiler)
    r = reconstruct(compiler.compile(source))
    assert execute(vm, source.encode(), seconds=2) == execute(vm, r.source.encode(), seconds=2)


def test_loop_arms_share_one_header(compiler: Compiler) -> None:
    source = """
    local i,v = 0,0
    while i<19 do
      if i%3==0 then
        v=v+3
        i=i+1
      elseif i%4==0 or i%5==1 then
        i=i+2
      else
        if i>16 then break end
        i=i+1
        v=v-1
      end
    end
    print(i,v)
    """
    chunk = compiler.compile(source)
    recovered = reconstruct(chunk)
    assert recovered.source.count("while ") == 1, recovered.source
    assert execute(runtime(compiler), source.encode(), seconds=2) == execute(
        runtime(compiler), recovered.source.encode(), seconds=2
    )


def test_numeric_loop_conversion_and_latch_effects(compiler: Compiler) -> None:
    chunk = compiler.compile("for i=1,'3','1' do print(i) end")
    ops = listing(chunk)["functions"][0]["instructions"]
    init = next(i for i in ops if i["name"] in ("FORPREP", "FORI"))
    a = init["a"]
    assert init["reads"] == (a, a + 1, a + 2)
    assert init["writes"] == tuple(
        range(a, a + (4 if chunk.version == "5.4" or chunk.is_jit else 3))
    )
    latch = next(i for i in ops if i["name"] in ("FORLOOP", "FORL"))
    expected = (
        (a, a + 2)
        if chunk.version == "5.5"
        else (a, a + 1, a + 3)
        if chunk.version == "5.4"
        else (a, a + 3)
    )
    assert latch["writes"] == expected
    refs = references(chunk)["functions"][0]["references"]
    written = {r["target"] for r in refs if r["role"] == "write" and r["pc"] == init["pc"]}
    assert written == {f"R{n}" for n in init["writes"]}


def test_no_inferred_name_after_its_value_was_inlined(compiler: Compiler) -> None:
    chunk = compiler.compile("if getCount() then ping() end local a,b=producePair() return a,b")
    labels = reconstruct(chunk, infer_names=True)
    assert "local count" not in labels.source
    assert all(h.name != "count" for h in labels.inferred_names)
    assert labels.source == reconstruct(chunk).source


def test_zero_length_parameter_records_still_describe_an_empty_signature() -> None:
    compiler = Compiler("target", "5.1.5", "debug")
    c = compiler.compile("return function(first,second,third) end")
    child = c.main.children[0]
    assert child.params == 3 and len(child.code) == 1
    child.locals = [Local(v.name, 0, 0) for v in child.locals]
    result = reconstruct(c)
    assert "function(first, second, third)" in result.source
    assert all(v.start == v.end == 0 for v in child.locals)
    assert compare_chunks(c, compiler.compile(result.source)).status == "exact"


@pytest.mark.parametrize("operator", ["and", "or"])
def test_repeated_operand_matches_testset_polarity(compiler: Compiler, operator: str) -> None:
    source = f"return function(x) return x {operator} x end"
    c = compiler.compile(source)
    result = reconstruct(c)
    assert compare_chunks(c, compiler.compile(result.source)).status == "exact"


def test_multiline_closure_inside_a_condition(compiler: Compiler) -> None:
    c = compiler.compile(
        "return function(x) if Filter(function(y) return y+x end) then Use(x) end end"
    )
    r = reconstruct(c)
    lines = r.source.splitlines()
    pos = next(i for i, s in enumerate(lines) if "if Filter(function(" in s)
    assert lines[pos].startswith("  if")
    assert lines[pos + 1].startswith("    return")
    assert lines[pos + 2].startswith("  end) then")
    assert r.source_map and len(lines) == len(r.source_map["lines"])


def test_boolean_materializers_in_retained_unreachable_body() -> None:
    c = Compiler("target", "5.1.5", "strip")
    original = c.compile("do return 2 end local b=false if X then b=true end print(b,x==b)")
    r = reconstruct(original)
    assert "Unreachable code" in r.source and "= false" in r.source and "= true" in r.source
    assert " == " in r.source
    load(c.dump(r.source))


def test_multiline_records_and_callbacks_have_distinct_origins(compiler: Compiler) -> None:
    rows = ",".join("{left=" + str(n) + ", right=" + str(n + 1) + "}" for n in range(1, 34))
    for source in (
        "return {" + rows + "}",
        "local t={a=function() return 1 end,b=function() return 2 end} return t",
        "return function() if Match(2,function(x) return x end,function(x) return x>1 end) then Result() end end",
    ):
        c = compiler.compile(source)
        output = reconstruct(c)
        assert output.source_map
        lines = output.source.splitlines()
        origins = output.source_map["lines"]
        assert len(lines) == len(origins)
        assert "end, function(" not in output.source and "end, b = function(" not in output.source
        assert output.source == reconstruct(c, source_map=False).source
        assert compare_chunks(c, compiler.compile(output.source)).passed
        if "Match(" in source:
            head = [
                (s, m)
                for s, m in zip(lines, origins, strict=True)
                if s.lstrip().startswith("function(")
            ]
            assert len(head) == 2 and all(s.startswith("    ") and m["pc"] for s, m in head)
            assert head[0][1]["pc"] != head[1][1]["pc"]
        if "left=" in source and compiler.family != "luajit":
            assert len(lines) >= 35
            assert all(len(s) < 100 for s in lines)
            pcs = {line["pc"] for line in origins if line["kind"] == "field"}
            assert len(pcs) == 33


def test_private_table_and_delayed_open_arguments(compiler: Compiler) -> None:
    values, pos = ("", 1) if compiler.family == "luajit" else ("value(1),value(2),", 3)
    source = f"""
local function value(x) print(x) return x,nil,9 end
local function run(c)
  local a={{run=function(self,k) print(k) return self,nil,9 end}}
  local t={{{values}(c or a):run("tail")}}
  print(t[{pos}]==a,t[{pos + 1}],t[{pos + 2}])
end
run(nil)
"""
    c = compiler.compile(source)
    result = reconstruct(c)
    assert "select" not in result.source and "append_values" not in result.source
    assert not any(r.code == "standard-helper" for r in result.diagnostics)
    vm = runtime(compiler)
    assert execute(vm, source.encode()) == execute(vm, result.source.encode())
    assert result.source_map and any(r["related_pcs"] for r in result.source_map["lines"])
    assert compare_chunks(c, compiler.compile(result.source)).passed


def test_prefix_arguments_before_short_circuit(compiler: Compiler) -> None:
    source = """
    local function effect(x) print(x) return x,nil end
    local function use(obj, price, flag)
       return obj:save(effect("first"),price,"c",flag and effect(1) or effect(2))
    end
    local obj=setmetatable({}, {__index=function(_,name)
       print(name)
       return function(self,...) print(select("#",...),...) end
    end})
    use(obj,17,true)
    use(obj,13,false)
    """
    c = compiler.compile(source)
    vm = runtime(compiler)
    r = reconstruct(c)
    assert execute(vm, source.encode()) == execute(vm, r.source.encode())
    if compiler.family != "luajit":
        plain = compiler.compile('return obj:save("a", price, "c", flag and 1 or 0)')
        call = reconstruct(plain)
        assert ":save(" in call.source and len(call.source.splitlines()) == 1
        assert compare_chunks(plain, compiler.compile(call.source)).status == "exact"


def test_legacy_arg_copy_only_for_observed_slots() -> None:
    c = Compiler("target", "5.1.5", "strip")
    unused = c.compile("return function(x,...) return x end")
    code = reconstruct(unused).source
    assert " = arg\n" not in code and compare_chunks(unused, c.compile(code)).passed
    used = c.compile("return function(x,...) return arg.n,x end")
    assert " = arg\n" in reconstruct(used).source
