"""Compiler controls for Lua 5.1 test pairs, open constructors and native source spans."""

from __future__ import annotations

import pytest
from build_dialects import NATIVE_JIT
from check_patterns import runtime
from pattern_compilers import Compiler
from targets import RELEASES
from validate import execute

from luavibes import compare_chunks, listing, reconstruct

PUC = [
    Compiler("target", RELEASES["5.1"][0], "strip"),
    Compiler("lnum", "lnum32", "strip"),
    Compiler("lnum", "lnum64", "strip"),
]
JIT = [Compiler("luajit", name, "strip") for name in NATIVE_JIT]


def _available(compiler: Compiler) -> None:
    try:
        compiler.provenance()
    except OSError:
        pytest.skip(f"Optional compiler unavailable for {compiler.name}")


@pytest.mark.parametrize("compiler", [*PUC, *JIT], ids=lambda c: c.name)
@pytest.mark.parametrize(
    "source",
    [
        """
        return function(a,b,c,t)
          if (a==1 and b==2 and c==3) or (a==3 and b==4 and c==3) then t.v=2
          elseif (a==1 and c==3) or (a==3 and b==4) then t.v=0
          elseif a==5 then t.v=1
          else t.v=3 end
          return t.v
        end
        """,
        """
        return function(a,b,c,t)
          if a~=1 and b==2 or c==3 or c==4 then
            f()
            if c==3 or c==4 then t.x=1 else t.y=2 end
            if not g() then return nil end
          end
          return true
        end
        """,
        """
        return function(z,v)
          local item=v()
          item = item:has("x") and item:get("x","y") or item:get("y","x")
          return z(item)
        end
        """,
    ],
    ids=["alternatives", "nested_body", "old_receiver"],
)
def test_private_conditional_joins(compiler: Compiler, source: str) -> None:
    _available(compiler)
    chunk = compiler.compile(source)
    result = reconstruct(chunk)
    assert "skip_to" not in result.source
    assert compare_chunks(chunk, compiler.compile(result.source)).status == "exact"


@pytest.mark.parametrize("compiler", PUC, ids=lambda c: c.name)
def test_comparison_keeps_explicit_boolean_choice(compiler: Compiler) -> None:
    _available(compiler)
    source = "return function(a,b,t,p) return (p('left',a)==p('right',b) and true) or false end"
    chunk = compiler.compile(source)
    recovered = reconstruct(chunk).source
    # These operations are redundant at runtime but present in the original bytecode.
    assert "and true" in recovered and "or false" in recovered
    assert compare_chunks(chunk, compiler.compile(recovered)).status == "exact"


@pytest.mark.parametrize("compiler", PUC, ids=lambda c: c.name)
def test_later_capture_does_not_split_initial_record(compiler: Compiler) -> None:
    _available(compiler)
    chunk = compiler.compile("""
        local t={values={title="head",{k=7},{k=8},{k=9},{k=10},{k=11}}}
        local x=work()
        return t,function() return x end
    """)
    result = reconstruct(chunk)
    assert result.source_map and "[1]," not in result.source
    mixed = next(
        row
        for row, line in zip(result.source_map["lines"], result.source.splitlines(), strict=True)
        if "title =" in line
    )
    ins = listing(chunk)["functions"][0]["instructions"]
    # The whole nested constructor now fits on the declaration line.
    # Its span includes the child list flush and the outer field store.
    code = [op["name"] for op in ins[mixed["start_pc"] - 1 : mixed["end_pc"]]]
    assert code == [
        "NEWTABLE",
        "NEWTABLE",
        "SETTABLE",
        *(["NEWTABLE", "SETTABLE"] * 5),
        "SETLIST",
        "SETTABLE",
    ]
    assert compare_chunks(chunk, compiler.compile(result.source)).status == "exact"


@pytest.mark.parametrize("compiler", JIT, ids=lambda c: c.name)
@pytest.mark.parametrize("tail", ["z()", "..."])
def test_open_list_needs_no_ambient_select(compiler: Compiler, tail: str) -> None:
    _available(compiler)
    source = "return function(z,x,...) return {x,x or 7,2," + tail + "} end"
    chunk = compiler.compile(source)
    result = reconstruct(chunk)
    result.require_strict()
    assert result.generated_functions == 0 and "select" not in result.source
    assert compare_chunks(chunk, compiler.compile(result.source)).status == "exact"
    # Run only these synthetic programs in an environment without select.
    driver = """
        select=nil
        local build = assert(loadstring(io.read("*a")))()
        local function f() return nil,4,nil,6 end
        for _,x in ipairs({false,3}) do
          local t=build(f,x,f())
          print(t[1], t[2], t[3], t[4], t[5], t[6], t[7])
        end
    """
    cmd = [*runtime(compiler)[:-1], "-e", driver]
    assert (
        execute(cmd, source.encode())
        == execute(cmd, result.source.encode())
        == (b"false\t7\t2\tnil\t4\tnil\t6\n3\t3\t2\tnil\t4\tnil\t6\n", b"")
    )


@pytest.mark.parametrize("compiler", [*PUC, *JIT], ids=lambda c: c.name)
def test_comparison_continuations_include_jump(compiler: Compiler) -> None:
    _available(compiler)
    predicate = " and ".join(
        f"a.really_long_key_name_{i}==b.really_long_key_name_{i}" for i in range(5)
    )
    chunk = compiler.compile(
        f"return function(a,b) if {predicate} then return true end return false end"
    )
    result = reconstruct(chunk)
    assert result.source_map
    rows = [r for r in result.source_map["lines"] if r["kind"] == "operand"]
    assert len(rows) == 4
    code = listing(chunk)["functions"][1]["instructions"]
    for row in rows:
        names = [r["name"] for r in code[row["start_pc"] - 1 : row["end_pc"]]]
        assert names[-1] == "JMP" and names[-2] in ("EQ", "ISNEV", "ISEQV")


@pytest.mark.parametrize("compiler", [*PUC, *JIT], ids=lambda c: c.name)
@pytest.mark.parametrize("patterns", [True, False])
def test_separated_callbacks_keep_their_own_origins(compiler: Compiler, patterns: bool) -> None:
    _available(compiler)
    for fields in ["a=a,b=b", "a,b,function()return y+x end"] if compiler in JIT else ["a=a,b=b"]:
        chunk = compiler.compile(
            """
            local x,y=values()
            local function a() return x+y end
            local function b() return x-y end
            return {"""
            + fields
            + "}"
        )
        result = reconstruct(chunk, use_patterns=patterns)
        assert result.source_map
        code = listing(chunk)["functions"][0]["instructions"]
        if patterns:
            assert compare_chunks(chunk, compiler.compile(result.source)).status == "exact"
            rows = [
                v
                for v in result.source_map["lines"]
                if v["function"] == "main"
                and v["kind"] == "assign"
                and v["pc"]
                and code[v["pc"] - 1]["name"] in ("CLOSURE", "FNEW")
            ]
        else:
            rows = [v for v in result.source_map["lines"] if v["kind"] == "field"]
        assert len(rows) >= 2
        stores = [v for v in code if v["name"] in ("SETTABLE", "TSETS", "TSETB")]
        for index, row in enumerate(rows[:2]):
            names = [v["name"] for v in code[row["start_pc"] - 1 : row["end_pc"]]]
            assert names == (["FNEW"] if compiler in JIT else ["CLOSURE", "MOVE", "MOVE"])
            assert row["related_pcs"] == [stores[index]["pc"]]
        assert rows[0]["end_pc"] < rows[1]["start_pc"]


@pytest.mark.parametrize("compiler", PUC, ids=lambda c: c.name)
def test_inline_descriptors_are_never_wrapped_suffix_anchors(compiler: Compiler) -> None:
    _available(compiler)
    chunk = compiler.compile("""
        for i=1,4 do
          local x=i+2
          use(1,2,3,function(y) x=x+y return x end)
        end
    """)
    result = reconstruct(chunk)
    assert result.source_map and result.generated_functions
    code = listing(chunk)["functions"][0]["instructions"]
    capture = next(i["pc"] for i in code if i["name"] == "CLOSURE") + 1
    assert code[capture - 1]["name"] == "MOVE"
    rows = [v for v in result.source_map["lines"] if v["function"] == "main"]
    assert all(v["pc"] != capture for v in rows)
    assert any(v["kind"] == "argument" and v["end_pc"] == capture for v in rows)


@pytest.mark.parametrize("compiler", JIT, ids=lambda c: c.name)
def test_terminal_close_in_return_span(compiler: Compiler) -> None:
    _available(compiler)
    chunk = compiler.compile("local obj=values();stash(function()return obj end);return obj")
    result = reconstruct(chunk)
    assert result.source_map
    row = result.source_map["lines"][-1]
    code = listing(chunk)["functions"][0]["instructions"]
    assert row["kind"] == "return" and row["pc"] == row["end_pc"]
    assert [i["name"] for i in code[row["start_pc"] - 1 : row["end_pc"]]] == ["UCLO", "RET1"]


@pytest.mark.parametrize("compiler", [*PUC, *JIT], ids=lambda c: c.name)
@pytest.mark.parametrize(
    "source",
    [
        "return function(t,a,b) t.x=a or 7; t.y=b==9; t.z=a and b or 'f'; return t end",
        "return function(a,b,t,p) if p(t[a]~=b) then return 1 end return 2 end",
    ],
    ids=["field", "predicate"],
)
def test_conditional_value_consumed_in_place(compiler: Compiler, source: str) -> None:
    _available(compiler)
    chunk = compiler.compile(source)
    result = reconstruct(chunk)
    assert compare_chunks(chunk, compiler.compile(result.source)).status == "exact"
    assert result.source_map
    stores = [r for r in result.source_map["lines"] if r["kind"] == "assign"]
    code = listing(chunk)["functions"][1]["instructions"]
    for row in stores:
        assert row["end_pc"] > row["start_pc"]
        assert code[row["end_pc"] - 1]["name"] in ("SETTABLE", "TSETS")


@pytest.mark.parametrize("compiler", [*PUC, *JIT], ids=lambda c: c.name)
def test_getter_can_replace_captured_receiver(compiler: Compiler) -> None:
    _available(compiler)
    source = """
        local current, replacement = {}, {}
        local before = current
        local function swap() current = replacement end
        local object = setmetatable({}, {__index = function() swap() return false end})
        current.flag = object.missing or 7
        print(before.flag, current.flag, replacement.flag)
    """
    result = reconstruct(compiler.compile(source))
    vm = runtime(compiler)
    assert execute(vm, source.encode()) == execute(vm, result.source.encode())


@pytest.mark.parametrize("compiler", [*PUC, *JIT], ids=lambda c: c.name)
@pytest.mark.parametrize(
    "fields",
    ["ok=a==b, tail()", "tag='x', nil, false, nil, nil, a, tail()", "ok=a==b, 'first', tail()"],
    ids=["comparison", "fixed_values", "comparison_and_fixed"],
)
def test_open_result_array_layout(compiler: Compiler, fields: str) -> None:
    _available(compiler)
    source = "return function(a,b,tail) return {" + fields + "} end"
    chunk = compiler.compile(source)
    result = reconstruct(chunk)
    result.require_strict()
    assert not result.generated_functions
    assert compare_chunks(chunk, compiler.compile(result.source)).passed
    # Compare the same compiler's sparse length, without assuming Lua
    # specifies which of several valid length boundaries it must choose.
    driver = """
        select=nil
        local build=assert(loadstring(io.read("*a")))()
        local function tail() return 'a',nil,false,nil,'z',nil end
        local function sparse() return nil,false,'vararg',nil end
        for _,producer in ipairs({tail, sparse}) do
          local t=build(1,2,producer)
          print(t.ok, t.tag, #t)
          for i=1,11 do print(i,t[i]) end
        end
    """
    cmd = [*runtime(compiler)[:-1], "-e", driver]
    assert execute(cmd, source.encode()) == execute(cmd, result.source.encode())


@pytest.mark.parametrize("compiler", JIT, ids=lambda c: c.name)
def test_nested_open_constructor_rejoins_outer_call(compiler: Compiler) -> None:
    _available(compiler)
    chunk = compiler.compile("return {tag=1, f({tag=2, a and b or c, g()}), h()}")
    result = reconstruct(chunk)
    result.require_strict()
    assert not result.generated_functions
    assert compare_chunks(chunk, compiler.compile(result.source)).status == "exact"


@pytest.mark.parametrize("compiler", [*PUC, *JIT], ids=lambda c: c.name)
@pytest.mark.parametrize(
    "value",
    [
        "a or 'fallback'",
        "a or limits.upper",
        "read(a) or 'fallback'",
        "a < 41",
        "a or {tag=1}",
        "a or function() return 1 end",
    ],
    ids=["string", "lookup", "call", "comparison", "template", "closure"],
)
def test_conditional_field_keeps_native_pool_order(compiler: Compiler, value: str) -> None:
    _available(compiler)
    # Both forms can first reference the fallback in the value-producing
    # instruction. Only the constant indices reveal when the key was parsed.
    for write in (f"local temp={value}; r.kind=temp", f"r.kind={value}"):
        chunk = compiler.compile(
            f"return function(a) local r={{prefix=193}}; {write}; return r end"
        )
        result = reconstruct(chunk)
        result.require_strict()
        assert compare_chunks(chunk, compiler.compile(result.source)).status == "exact"


@pytest.mark.parametrize("compiler", [*PUC, *JIT], ids=lambda c: c.name)
def test_reused_key_or_fallback_permits_a_direct_store(compiler: Compiler) -> None:
    _available(compiler)
    for prefix in ("mark(r.kind)", "mark('fallback')"):
        chunk = compiler.compile(f"""
            return function(a)
              local r={{}}
              {prefix}
              r.kind = a or 'fallback'
              return r
            end
        """)
        result = reconstruct(chunk)
        assert '.kind = arg1 or "fallback"' in result.source
        assert compare_chunks(chunk, compiler.compile(result.source)).status == "exact"


@pytest.mark.parametrize("compiler", PUC, ids=lambda c: c.name)
def test_field_key_first_used_inside_conditional_value(compiler: Compiler) -> None:
    _available(compiler)
    chunk = compiler.compile("""
        return function(a)
          local r={}
          local v = a and 'first' or r.kind
          r.kind = v
          return r
        end
    """)
    result = reconstruct(chunk)
    assert compare_chunks(chunk, compiler.compile(result.source)).status == "exact"


@pytest.mark.parametrize("compiler", JIT, ids=lambda c: c.name)
def test_reserved_field_and_key_read_by_its_own_value(compiler: Compiler) -> None:
    _available(compiler)
    for source in (
        "return function(a) local r={kind=nil};r.kind=a or 'fallback';return r end",
        "return function(a) local r={kind=193};local t=a or 'fallback';r.kind=t;return r end",
        "return {kind=a.kind or 'fallback'}",
        "return {kind=a.kind or 'fallback', f()}",
    ):
        chunk = compiler.compile(source)
        result = reconstruct(chunk)
        result.require_strict()
        assert not result.generated_functions
        assert compare_chunks(chunk, compiler.compile(result.source)).status == "exact"
