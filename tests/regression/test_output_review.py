"""Synthetic controls for issues found by comparing recovered text to native listings."""

from __future__ import annotations

from itertools import pairwise

import pytest
from build_dialects import NATIVE_JIT
from check_patterns import runtime
from pattern_compilers import Compiler
from targets import RELEASES
from validate import execute

from luavibes import compare_chunks, listing, load, reconstruct, references
from luavibes.chunk.prototype import Local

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


def test_legacy_arg_does_not_add_a_slot_for_unused_varargs() -> None:
    c = Compiler("target", "5.1.5", "strip")
    unused = c.compile("return function(x,...) return x end")
    code = reconstruct(unused).source
    assert " = arg\n" not in code and compare_chunks(unused, c.compile(code)).status == "exact"


@pytest.mark.parametrize("profile", ["5.1.5", "lnum32", "lnum64"])
@pytest.mark.parametrize("mode", ["strip", "debug"])
@pytest.mark.parametrize(
    "body",
    [
        "return arg.n, x",
        "arg = x; return arg",
        "local first = table.remove(arg, 1); return function() return first, arg end",
        "return arg, function(...) return arg.n end",
        "return ...",
    ],
)
def test_implicit_argument_table_keeps_its_compiler_slot(
    profile: str, mode: str, body: str
) -> None:
    c = Compiler("lnum" if profile.startswith("lnum") else "target", profile, mode)
    try:
        c.provenance()
    except OSError:
        pytest.skip("optional compiler unavailable")
    chunk = c.compile(f"return function(x, ...) {body} end")
    result = reconstruct(chunk, strict=True)
    assert compare_chunks(chunk, c.compile(result.source)).status == "exact"


def test_iterator_bindings_and_reused_control_slots(compiler: Compiler) -> None:
    straightforward = (
        "local fs={} for k,v in pairs(items) do fs[k]=function()return v end end return fs"
    )
    original = compiler.compile(straightforward)
    recovered = reconstruct(original)
    assert not recovered.generated_functions
    assert compare_chunks(original, compiler.compile(recovered.source)).status == "exact"
    # A later iterator reads at its latch but the generated for header
    # displays the expressions evaluated at the preceding forward jump.
    source = """
local old
do
  local a,b=10,11
  old=function() a=a+1 return a,b end
end
local values={}
for k,v in ipairs({21,22,23}) do
  values[k]=function() return v,k end
end
print(old())
for k,f in ipairs(values) do print(k,f()) end
print(old())
"""
    vm = runtime(compiler)
    expected = execute(vm, source.encode(), seconds=2)
    assert expected[0] == b"11\t11\n1\t21\t1\n2\t22\t2\n3\t23\t3\n12\t11\n"
    output = reconstruct(compiler.compile(source))
    assert execute(vm, output.source.encode(), seconds=2) == expected


def test_closed_slot_with_a_second_independent_capture(compiler: Compiler) -> None:
    source = """
local old
do
  local first=Initialize()
  old=function() first=first+1 return first end
end
local second=Next()
return old,function() second=second-1 return second end
"""
    original = compiler.compile(source)
    recovered = reconstruct(original)
    if compiler.version == "5.1" or compiler.family == "luajit" or compiler.version >= "5.4":
        assert not recovered.generated_functions
    assert compare_chunks(
        original,
        compiler.compile(recovered.source),
        generated_functions=recovered.generated_functions,
        rebuilt_paths=recovered.rebuilt_paths,
    ).passed
    program = (
        """
function Initialize() return 10 end
function Next() return 20 end
local function make()
"""
        + source
        + """
end
local inc,dec=make()
print(inc(),dec(),dec(),inc())
"""
    )
    vm = runtime(compiler)
    expected = execute(vm, program.encode())
    assert expected == (b"11\t19\t18\t12\n", b"")
    result = reconstruct(compiler.compile(program))
    assert execute(vm, result.source.encode()) == expected


def test_compound_conditions_preserve_effect_order(compiler: Compiler) -> None:
    source = """
local function check(c) print("call",c) return c end
local function choose(a,b)
  return a==1 or a==2 or a==3 and b==check(9)
end
for i=1,4 do print(i,choose(i,9),choose(i,nil)) end
"""
    vm = runtime(compiler)
    original = compiler.compile(source)
    result = reconstruct(original)
    assert execute(vm, result.source.encode()) == execute(vm, source.encode())
    simple = compiler.compile("return function(a,b) return a==1 or a==2 or a==3 and b==check() end")
    candidate = reconstruct(simple)
    assert "skip_to" not in candidate.source and "goto " not in candidate.source
    assert compare_chunks(simple, compiler.compile(candidate.source)).status == "exact"


def test_disjoint_literal_results_before_capture(compiler: Compiler) -> None:
    source = """
local function make(first,second)
  local flag
  if first then flag=second and 'a' or 'b'
  else flag=second and 'c' or 'd' end
  return function() return flag end
end
print(make(true,true)(),make(true,false)(),make(false,true)(),make(false,false)())
"""
    vm = runtime(compiler)
    result = reconstruct(compiler.compile(source))
    assert execute(vm, result.source.encode()) == (b"a\tb\tc\td\n", b"")
    if compiler.family != "luajit":
        assert "skip_to" not in result.source and "goto " not in result.source


def test_debug_identity_of_unused_conditional_initializer(compiler: Compiler) -> None:
    c = Compiler(compiler.family, compiler.release, "debug")
    source = 'return function(x) local choice=x and "yes" or "no" return 1 end'
    result = reconstruct(c.compile(source))
    assert "local choice" in result.source
    assert "choice = x" not in result.source


def test_debug_suffixes_do_not_consume_two_local_slots(compiler: Compiler) -> None:
    c = Compiler(compiler.family, compiler.release, "debug")
    lines = [f"local function f{k}() return {k} end" for k in range(96)]
    original = c.compile("\n".join([*lines, "return f95"]))
    result = reconstruct(original)
    assert "local function f95(" in result.source
    assert compare_chunks(original, c.compile(result.source)).passed


def test_guarded_call_saves_callee_and_left_to_right_arguments(compiler: Compiler) -> None:
    plain = compiler.compile("return function(a,b) return test(1,a or 3,b or 6) end")
    simple = reconstruct(plain)
    assert "return test(1, arg1 or 3, arg2 or 6)" in simple.source
    assert compare_chunks(plain, compiler.compile(simple.source)).status == "exact"
    program = """
local stamp = 15
local function other(...) print("other", ...) end
local function initial(...) print("initial", ...) end
local callback = initial
local function flip(k)
  print("flip", k, stamp)
  stamp=stamp+10
  callback=other
  return k,nil,k
end
local function run(a,b)
  callback=initial
  callback(stamp, a or flip(1), stamp, b or flip(2))
end
run(true,false)
run(false,false)
run(nil,3)
"""
    vm = runtime(compiler)
    r = reconstruct(compiler.compile(program))
    assert execute(vm, program.encode()) == execute(vm, r.source.encode())


def test_boolean_result_separate_from_truth_context(compiler: Compiler) -> None:
    src = """
local function valid(a,b)
  return a and b and not (not (0<=a) or not (0<=b)) and b<=255
end
print(valid(nil,2),valid(false,4),valid(0,0),valid(2,300))
local function seen(x) print("effect",x) return x end
local function check(x)
  if not (seen(x)~="a" and seen(x)~="b") then print("match") end
  return not(not x), x and seen(x)
end
print(check(nil))
print(check(false))
print(check("b"))
print(check(6))
"""
    vm = runtime(compiler)
    c = compiler.compile(src)
    r = reconstruct(c)
    assert execute(vm, src.encode()) == execute(vm, r.source.encode())


def test_captured_table_assignment_to_function(compiler: Compiler) -> None:
    src = "local m={} m.run=function(x) return m[x] end return m"
    c = compiler.compile(src)
    r = reconstruct(c)
    assert ".run = function(" in r.source
    assert compare_chunks(c, compiler.compile(r.source)).status == "exact"
    program = """
local saved
local env=setmetatable({}, {__newindex=function(t,k,v)
  print(k,type(v))
  saved = v
end})
local function value(x) print("argument",x) return x end
env.run = function(k) return env[k] end
env={answer=42}
print(saved(value("answer")))
"""
    r = reconstruct(compiler.compile(program))
    assert execute(runtime(compiler), program.encode()) == execute(
        runtime(compiler), r.source.encode()
    )


@pytest.mark.parametrize("kind", NATIVE_JIT)
def test_empty_jit_template_consumed_by_method(kind: str) -> None:
    from luavibes.jit.reader import JitPrototype, Table

    c = Compiler("luajit", kind, "strip")
    try:
        c.provenance()
    except OSError:
        pytest.skip("optional LuaJIT compiler")
    original = c.compile("return obj:send(1,2,{field=x})")
    assert isinstance(original.main, JitPrototype)
    pos = next(idx for idx, obj in enumerate(original.main.objects) if isinstance(obj, Table))
    # A writer can omit nil-valued hash reservations in a TDUP template.
    original.main.objects[pos] = Table((), ())
    result = reconstruct(original)
    assert result.source == "return obj:send(1, 2, {field = x})"
    assert compare_chunks(original, c.compile(result.source)).passed


def test_nested_records_and_long_call_layout(compiler: Compiler) -> None:
    records = ",".join("{code=" + str(i) + ",data={15,16,17}}" for i in range(45))
    args = ",".join(map(str, range(1, 72)))
    src = "local t={a={" + records + "},b=3} print(" + args + ") print(t.a[45].code)"
    c = compiler.compile(src)
    r = reconstruct(c)
    assert max(map(len, r.source.splitlines())) < 180
    assert r.source_map and len(r.source_map["lines"]) == len(r.source.splitlines())
    assert r.source == reconstruct(c, source_map=False).source
    assert execute(runtime(compiler), src.encode()) == execute(runtime(compiler), r.source.encode())


def test_wide_module_uses_recorded_local_names() -> None:
    c = Compiler("target", "5.1.5", "debug")
    src = "\n".join(f"local function method{i}() return {i} end" for i in range(170))
    src += "\nreturn method169"
    data = c.compile(src)
    r = reconstruct(data)
    assert "local function method169(" in r.source and "slots_0[" not in r.source
    assert compare_chunks(data, c.compile(r.source)).passed


def test_unwritten_nil_return_preserves_debug_binding() -> None:
    c = Compiler("target", "5.1.5", "strip")
    raw = c.compile("return function(x) return nil end")
    result = reconstruct(raw)
    assert (
        "return nil" in result.source
        and compare_chunks(raw, c.compile(result.source)).status == "exact"
    )
    named = Compiler("target", "5.1.5", "debug").compile("return function(x) local y return y end")
    assert "return y" in reconstruct(named).source


def test_nested_fallback_and_early_exit(compiler: Compiler) -> None:
    source = """
local function probe(x) print('touched',x) return x end
local function choose(enabled,flag,default)
   local value=enabled and flag and probe(flag) or probe(default) or 'empty'
   print(value)
end
choose(true,'chosen',false)
choose(true,false,nil)
choose(false,'skip',23)
"""
    original = compiler.compile(source)
    result = reconstruct(original)
    vm = runtime(compiler)
    assert execute(vm, source.encode()) == execute(vm, result.source.encode())


def test_grouped_forward_guards_have_no_invented_offsets() -> None:
    from luavibes.decompiler.ast import Expr, Statement
    from luavibes.decompiler.structure import forward_skips

    jump = Statement("goto", 0, dest=100)
    body = [
        Statement("assign", i, (Expr("name", f"x{i}"),), (Expr("literal", "1"),))
        for i in range(1, 18)
    ]
    code = forward_skips([jump, *body, Statement("label", 18, dest=100)], "skip")
    assert len(code) == 3
    assert code[1].kind == "if" and code[1].body == body
    assert code[1].pc < 0


def test_long_declaration_groups_preserve_variable_order() -> None:
    from luavibes.decompiler import _local_lines

    names = [f"observed_value_{i}" for i in range(42)]
    lines = _local_lines(names)
    assert len(lines) > 1 and all(len(s) <= 96 for s in lines)
    assert [v for line in lines for v in line.removeprefix("local ").split(", ")] == names


def test_debug_result_placeholders_remain_distinct_when_observed(compiler: Compiler) -> None:
    debug = Compiler(compiler.family, compiler.release, "debug")
    original = debug.compile("local a,_,_,_,b,c,_,d=values() return a,b,c,d")
    result = reconstruct(original)
    assert "local a, _, _, _, b, c, _, d = values()" in result.source
    assert compare_chunks(original, debug.compile(result.source)).status == "exact"
    observed = debug.compile("local a,_,_,b=values() return _,a,b")
    active = reconstruct(observed)
    assert "local a, _, __2, b" in active.source
    assert compare_chunks(observed, debug.compile(active.source)).status == "exact"
    ordinary = debug.compile("local _,__2=values() return __2")
    assert "local _, __2" in reconstruct(ordinary).source


@pytest.mark.parametrize("call", ["obj:accept", "obj.accept"])
def test_wrapped_argument_spans_and_open_tail(compiler: Compiler, call: str) -> None:
    src = f'{call}({"X" * 79}, "{"s" * 83}", check and 1 or 0, trailing, ...)'
    chunk = compiler.compile(src)
    result = reconstruct(chunk)
    assert result.source_map and result.source == reconstruct(chunk, source_map=False).source
    code = listing(chunk)["functions"][0]["instructions"]
    rows = [r for r in result.source_map["lines"] if r["kind"] == "argument"]
    jit = compiler.family == "luajit"
    assert len(rows) == 5
    for r in rows:
        assert r["offset"] == code[r["pc"] - 1]["offset"]
    assert all(a["end_pc"] + 1 == b["start_pc"] for a, b in pairwise(rows))
    assert code[rows[1]["pc"] - 1]["name"] == ("KSTR" if jit else "LOADK")
    assert rows[2]["end_pc"] - rows[2]["start_pc"] == (5 if jit else 6)
    assert code[rows[-1]["pc"] - 1]["name"] == ("VARG" if jit else "VARARG")
    assert compare_chunks(chunk, compiler.compile(result.source)).status == "exact"


def test_split_mixed_list_origins(compiler: Compiler) -> None:
    source = 'return {First,"' + "s" * 128 + '",key=static,other,finish()}'
    chunk = compiler.compile(source)
    result = reconstruct(chunk)
    assert result.source_map
    assert compare_chunks(chunk, compiler.compile(result.source)).status == "exact"
    if compiler.family != "luajit":
        code = listing(chunk)["functions"][0]["instructions"]
        fields = [r for r in result.source_map["lines"] if r["kind"] == "field"]
        assert fields[0]["pc"] + 1 == fields[1]["pc"]
        assert code[fields[0]["pc"] - 1]["name"] in ("GETGLOBAL", "GETTABUP")
        assert code[fields[1]["pc"] - 1]["name"] == "LOADK"


def test_falsy_alternative_in_first_field(compiler: Compiler) -> None:
    source = """
local function note(x) print('value',x) return x end
local function build(x,y)
  return {first=x and false or note(y),follow=2}
end
print(build(1,23).first,build(false,9).first,build(nil,false).first)
"""
    first = compiler.compile(source)
    second = compiler.compile(source.replace("and false", "and nil"))
    assert compare_chunks(first, second).status == "exact"
    r = reconstruct(first)
    messages = [d for d in r.diagnostics if d.code == "falsy-alternative"]
    if compiler.family == "luajit":
        assert not messages
    else:
        assert len(messages) == 1 and messages[0].severity == "info"
        assert "and nil" in r.source and "follow = 2" in r.source
    assert compare_chunks(first, compiler.compile(r.source)).passed
    vm = runtime(compiler)
    assert execute(vm, source.encode()) == execute(vm, r.source.encode())
    # A generic empty if or a guard around an actual write is unrelated.
    for native in (
        "return function(x) local t={} if x then end t.first=1 return t end",
        "return function(x) return {first=x and 5 or 1} end",
    ):
        assert all(
            d.code != "falsy-alternative" for d in reconstruct(compiler.compile(native)).diagnostics
        )


def test_nonrepeating_closure_can_own_one_binding(compiler: Compiler) -> None:
    source = """
local function run(row, recursive)
  local saved
  if recursive then
    local function rec(n) if n<=1 then return n end return n*rec(n-1) end
    saved=rec
  else
    local x=row.value
    if x then saved=function(v) x=x+v return x end end
  end
  local later=row.value*5
  if saved then print(later,saved(2),saved(4)) end
end
run({value=3},true)
run({value=6},false)
"""
    vm = runtime(compiler)
    r = reconstruct(compiler.compile(source))
    assert execute(vm, source.encode()) == execute(vm, r.source.encode())
    for body in (
        "local x=row.value if x then saved=function(v) x=x+v return x end end",
        "local function rec(n) if n<1 then return 1 end return n*rec(n-1) end saved=rec",
    ):
        original = compiler.compile(
            "return function(row) local saved do "
            + body
            + " end local later=row.value*5 return saved,later end"
        )
        result = reconstruct(original)
        assert result.generated_functions == 0 and "_cell" not in result.source
        assert compare_chunks(original, compiler.compile(result.source)).passed


def test_open_binding_write_remains_visible_to_child(compiler: Compiler) -> None:
    source = """
local function run(row)
  local old
  do
    local x=row.value
    old=function() return x end
    x=x+2
  end
  local y=row.value*10
  print(y,old())
end
run({value=7})
"""
    vm = runtime(compiler)
    result = reconstruct(compiler.compile(source))
    assert execute(vm, source.encode()) == execute(vm, result.source.encode())


def test_wide_calls_cannot_alias_closed_bindings(compiler: Compiler) -> None:
    # Reusing one spill-table field for two lexical lifetimes can change
    # a saved closure, including its recursive self-reference.
    def names(n: int) -> str:
        return ",".join(f"t{i + 1}" for i in range(n))

    args = ",".join(map(str, range(1, 121)))
    pad = f"local {names(115)}"
    reuse = f"local function copy(...) return ... end local {names(120)} = copy({args}) print(t115)"
    snippets = [
        f"local f do {pad} local x='before' f=function() return x end end {reuse} print(f())",
        f"""local f do {pad} local function rec(k)
            if k==0 then return 'before' end return rec(k-1)
            end f=rec end {reuse} print(f(1))""",
        f"""local f,g do {pad} local x='first' f=function() return x end end
             do {reuse} end {pad} local z='second' g=function() return z end print(f(),g())""",
        f"""local a={{}} do {pad} for i,v in ipairs({{'first','second'}}) do
            a[i]=function() return v end end end local function use(...) end
            use({args}) print(a[1](),a[2]())""",
    ]
    vm = runtime(compiler)
    for text in snippets:
        result = reconstruct(compiler.compile(text))
        assert execute(vm, text.encode()) == execute(vm, result.source.encode())


def test_wide_debug_aliases_leave_space_for_call(compiler: Compiler) -> None:
    debug = Compiler(compiler.family, compiler.release, "debug")
    names = ",".join(f"v{i + 1}" for i in range(115))
    args = ",".join(map(str, range(1, 116)))
    source = f"""
local f
do
    local {names.rsplit(",", 5)[0]}
    local x='first'
    f=function() return x end
end
local function copy(...) return ... end
local {names}=copy({args})
print(v110,f())
"""
    vm = runtime(compiler)
    out = reconstruct(debug.compile(source))
    assert execute(vm, source.encode()) == execute(vm, out.source.encode())


def test_nested_open_calls_keep_each_argument_origin(compiler: Compiler) -> None:
    source = (
        "return top(Alpha,Beta,mid(First,Second,inner(Data.name,Key,"
        '"X" .. "Y","before",function() return 3 end,Last,nil,"' + "v" * 120 + '")))'
    )
    raw = compiler.compile(source)
    result = reconstruct(raw)
    assert result.source_map
    code = listing(raw)["functions"][0]["instructions"]
    rows = [r for r in result.source_map["lines"] if r["kind"] == "argument"]
    assert len(rows) == 11
    outer, inner = rows[1], rows[3]
    for call in outer, inner:
        assert code[call["start_pc"] - 1]["name"] in ("GETGLOBAL", "GETTABUP", "GGET")
        assert code[call["pc"] - 1]["name"] in ("CALL", "CALLM")
        assert call["end_pc"] == call["pc"]
    assert outer["start_pc"] < inner["start_pc"] < inner["end_pc"] < outer["end_pc"]
    assert inner["start_pc"] + 1 == rows[4]["start_pc"]
    assert rows[-1]["end_pc"] + 1 == inner["end_pc"]
    assert all(a["end_pc"] + 1 == b["start_pc"] for a, b in pairwise(rows[4:]))
    assert rows[6]["end_pc"] - rows[6]["start_pc"] == 2
    assert code[rows[8]["pc"] - 1]["name"] in ("CLOSURE", "FNEW")
    assert compare_chunks(raw, compiler.compile(result.source)).status == "exact"


def test_field_ranges_include_register_keys_in_a_large_constructor(compiler: Compiler) -> None:
    fields = [f"entry{i}={1000 + i}" for i in range(150)]
    original = compiler.compile("return {" + ",".join(fields) + "}")
    result = reconstruct(original)
    rebuilt = compiler.compile(result.source)
    assert result.source_map
    if compiler.family == "luajit":
        from luavibes.jit.reader import JitPrototype, Table

        # TDUP is one instruction for the entire template. LuaJIT 2.0 can
        # reorder its serialized hash entries when rebuilding the table.
        assert compare_chunks(original, rebuilt).passed
        for chunk in (original, rebuilt):
            assert isinstance(chunk.main, JitPrototype)
            table = chunk.main.objects[0]
            assert isinstance(table, Table)
            assert not table.array and len(table.pairs) == len(fields)
            assert dict(table.pairs) == {f"entry{i}".encode(): 1000 + i for i in range(150)}
        return
    assert compare_chunks(original, rebuilt).status == "exact"
    code = listing(original)["functions"][0]["instructions"]
    rows = [r for r in result.source_map["lines"] if r["kind"] == "field"]
    assert len(rows) == len(fields)
    assert all(a["end_pc"] + 1 == b["start_pc"] for a, b in pairwise(rows))
    for row in rows[-10:]:
        start, end = row["start_pc"], row["end_pc"]
        assert code[start - 1]["name"] == "LOADK"
        assert code[end - 1]["name"] == "SETTABLE"
        assert end - start == 2


@pytest.mark.parametrize(
    "compiler",
    [c for c in PROFILES if c.family != "luajit" and c.version == "5.1"],
    indirect=True,
    ids=lambda c: c.name,
)
def test_global_functions_reuse_the_slot_after_inline_captures(compiler: Compiler) -> None:
    source = (
        "local a=GetA() local b=GetB() function First(x) return a(x,b) end function Second() end"
    )
    original = compiler.compile(source)
    for enabled in (False, True):
        result = reconstruct(original, use_patterns=enabled)
        assert "First = function(" in result.source
        assert result.source_map and result.source_map["lines"][2]["end_pc"] == 8
        assert compare_chunks(original, compiler.compile(result.source)).status == "exact"
    observed = (
        "local first local calls=0 "
        "local function read() calls=calls+1 return calls end "
        "first=read function Next() return first() end print(Next(),read())"
    )
    vm = runtime(compiler)
    text = reconstruct(compiler.compile(observed)).source
    assert execute(vm, observed.encode()) == execute(vm, text.encode())
    # A global field write between both declarations must leave the
    # original destination register available for the following closure.
    for body in ("b()", "return 1"):
        source = (
            "local a=GetA() local b=GetB() function First(x) return a(x,b) end "
            f"Box.tag=a.tag function Second() {body} end"
        )
        original = compiler.compile(source)
        assert (
            compare_chunks(original, compiler.compile(reconstruct(original).source)).status
            == "exact"
        )
    # A folded call has no persistent binding in the destination slot.
    reused = compiler.compile(
        "local a=GetA() local b=GetB() Load('scratch') "
        "function First(x) return a(x,b) end function Second() return b() end"
    )
    translated = reconstruct(reused)
    assert "First = function(" in translated.source and "Second = function(" in translated.source
    assert compare_chunks(reused, compiler.compile(translated.source)).status == "exact"


@pytest.mark.parametrize(
    "compiler",
    [c for c in PROFILES if c.family != "luajit" and c.version == "5.1"],
    indirect=True,
    ids=lambda c: c.name,
)
def test_global_tables_and_fields_preserve_evaluation_order(compiler: Compiler) -> None:
    direct = (
        "Rows={{a=1,b=2},{a=3,b=4}} Settings={rows=Rows,count=2} "
        "function First() return Settings.count end function Second() return Rows[2] end"
    )
    original = compiler.compile(direct)
    result = reconstruct(original)
    assert "Rows = {" in result.source and "Settings = {" in result.source
    assert "function First(" in result.source and "function Second(" in result.source
    assert compare_chunks(original, compiler.compile(result.source)).status == "exact"
    # Both the address and the RHS can run user code. A rebind during
    # evaluation of the RHS must leave the original field target in place.
    source = """
local first,second = {},{}
local function change() Box=second print("change") return 12 end
local lazy=setmetatable({}, {__index=function() return change() end})
Box=first
Box.one=change()
Box=first
Box.two=lazy.read
Box=first
Box.three={key=change()}
Box=first
Box.four=function() return first.one end
print(first.one,first.two,first.three.key,first.four(),next(second))
"""
    vm = runtime(compiler)
    for mode in ("debug", "strip"):
        c = Compiler(compiler.family, compiler.release, mode)
        value = reconstruct(c.compile(source))
        assert execute(vm, source.encode()) == execute(vm, value.source.encode())


@pytest.mark.parametrize(
    "source", ["repeat step() until f(function()end,1).x", "return f(a(function()end,1).b,2)"]
)
def test_nested_and_until_continuation_ranges(compiler: Compiler, source: str) -> None:
    chunk = compiler.compile(source)
    r = reconstruct(chunk)
    assert r.source_map
    code = listing(chunk)["functions"][0]["instructions"]
    suffix = next(v for v in r.source_map["lines"] if v["kind"] == "continuation")
    assert code[suffix["start_pc"] - 1]["name"] == "CALL"
    if source.startswith("repeat"):
        assert code[suffix["end_pc"] - 1]["name"] == "JMP"
    else:
        assert suffix["pc"] == suffix["end_pc"]
        assert code[suffix["pc"] - 1]["name"] in ("TGETS", "GETTABLE", "GETFIELD")
    assert compare_chunks(chunk, compiler.compile(r.source)).status == "exact"


def test_boolean_alternatives_keep_the_compilers_literal_evidence(compiler: Compiler) -> None:
    vm = runtime(compiler)
    for test in ("a", "a and b", "a or b", "a and not b", "a and b and c"):
        src = f"""
local function choose(a,b,c)
    local v
    if {test} then v=false else v=true end
    return v
end
print(choose(nil,true), choose(0,false), choose(true,true,nil), choose(0,1,2))
"""
        chunk = compiler.compile(src)
        r = reconstruct(chunk)
        assert execute(vm, src.encode()) == execute(vm, r.source.encode())
        assert compare_chunks(chunk, compiler.compile(r.source)).passed


def test_long_concatenation_respects_grouping_and_order(compiler: Compiler) -> None:
    # An operator at the end of a continuation must keep a nested group intact.
    operands = " .. ".join(f'get_value("payload_{i}")' for i in range(12))
    src = f"""
local meta={{}}
local function get_value(value)
    print("value",value)
    return setmetatable({{value}},meta)
end
meta.__concat=function(a,b)
    print("join",a[1],b[1])
    return setmetatable({{a[1]..b[1]}},meta)
end
local joined = (get_value("a") .. get_value("b")) .. {operands}
print(joined[1])
"""
    c = compiler.compile(src)
    r = reconstruct(c)
    assert r.source_map
    assert any(v["kind"] == "operand" for v in r.source_map["lines"])
    assert r.source == reconstruct(c, source_map=False).source
    vm = runtime(compiler)
    assert execute(vm, src.encode()) == execute(vm, r.source.encode())
    assert compare_chunks(c, compiler.compile(r.source)).passed


def test_negated_boolean_return_keeps_both_literal_branches(compiler: Compiler) -> None:
    raw = compiler.compile("return function(x) return (not x) and true or false end")
    result = reconstruct(raw)
    assert "local " not in result.source
    assert result.source.count("return") == 2
    assert compare_chunks(raw, compiler.compile(result.source)).status == "exact"


@pytest.mark.parametrize("op", ["and", "or"])
def test_break_long_conditions_only_between_operands(compiler: Compiler, op: str) -> None:
    words = ["one", "two", "three", "four", "five", "six", "seven", "eight"]
    test = (" " + op + " ").join(f'probe("{w} and or {w}")' for w in words)
    program = f"""
local value = false
local function probe(key) print(key) return value end
local function use() if {test} then print('yes') end end
use()
value=true
use()
"""
    raw = compiler.compile(program)
    result = reconstruct(raw)
    assert result.source == reconstruct(raw, source_map=False).source
    assert result.source_map
    rows = [
        (line, m)
        for line, m in zip(result.source.splitlines(), result.source_map["lines"], strict=True)
        if line.lstrip().startswith(op + " ")
    ]
    assert len(rows) == len(words) - 1
    for (line, row), word in zip(rows, words[1:], strict=True):
        assert f'"{word} and or {word}"' in line
        assert row["kind"] == "operand" and row["start_pc"] <= row["pc"] <= row["end_pc"]
    vm = runtime(compiler)
    assert execute(vm, program.encode()) == execute(vm, result.source.encode())
    assert compare_chunks(raw, compiler.compile(result.source)).passed


@pytest.mark.parametrize(
    "program",
    [
        "return " + " or ".join(f"read_key_{n}()" for n in range(11)) + ' or "fallback"',
        'send(11, check and "' + "v" * 121 + '" or "fallback", 33)',
    ],
)
def test_wrapped_fallback_points_to_its_literal_load(compiler: Compiler, program: str) -> None:
    raw = compiler.compile(program)
    r = reconstruct(raw)
    assert r.source_map
    row = next(
        info
        for info, text in zip(r.source_map["lines"], r.source.splitlines(), strict=True)
        if '"fallback"' in text
    )
    code = listing(raw)["functions"][0]["instructions"]
    op = code[row["pc"] - 1]
    assert row["kind"] == "operand"
    assert op["name"] in ("KSTR", "LOADK") and '"fallback"' in op["comment"]
    assert row["start_pc"] == row["pc"] == row["end_pc"]
    assert compare_chunks(raw, compiler.compile(r.source)).passed
