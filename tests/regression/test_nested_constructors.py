"""Open list stores with effects between the first field and the final call."""

from __future__ import annotations

import pytest
from build_dialects import NATIVE_JIT
from check_patterns import runtime
from pattern_compilers import Compiler
from targets import RELEASES
from validate import execute

from luavibes import compare_chunks, listing, reconstruct
from luavibes.errors import ReconstructionError

PROFILES = [
    ("target", RELEASES["5.1"][0]),
    ("lnum", "lnum32"),
    ("lnum", "lnum64"),
    *(("luajit", release) for release in NATIVE_JIT),
]
COMPILERS = [
    Compiler(family, release, mode) for family, release in PROFILES for mode in ("debug", "strip")
]
JIT = [c for c in COMPILERS if c.family == "luajit"]


def _available(compiler: Compiler) -> None:
    try:
        compiler.provenance()
    except OSError:
        pytest.skip(f"Optional compiler unavailable for {compiler.name}")


# Only trusted, hand-written test programs are run. The source must work even
# if the host never provides the standard select function.
DRIVER = """
    select = nil
    local build = assert(loadstring(io.read("*a")))()
    local function mark(key, value)
      print("mark", key, value)
      if value ~= nil then return value, "extra" end
      return key, "extra"
    end
    function index() print("key") return "slot" end
    local function show(t)
      print(t.before, t.decision, t.initial, t.tag, t.slot, t.more, #t)
      for i=1,9 do print(i, t[i]) end
    end
    function wrap(t) print("wrap") show(t) return "first", "second" end
    for mode=0,3 do
      local function tail(key)
        print("tail", key)
        if mode == 0 then return end
        if mode == 1 then return nil end
        if mode == 2 then return nil, 4, nil, false, nil end
        return false, nil, "last"
      end
      for _, take in ipairs({false,true}) do
        local t, seen = build(mark, tail, take, tail("args"))
        show(t)
        print("after", seen)
      end
    end
"""


def _check(compiler: Compiler, source: str) -> None:
    _available(compiler)
    chunk = compiler.compile(source)
    result = reconstruct(chunk)
    result.require_strict()
    assert result.generated_functions == 0
    assert "select_values" not in result.source and "append_values" not in result.source
    assert compare_chunks(chunk, compiler.compile(result.source)).passed
    command = [*runtime(compiler)[:-1], "-e", DRIVER]
    assert execute(command, result.source.encode()) == execute(command, source.encode())


@pytest.mark.parametrize("compiler", COMPILERS, ids=lambda c: c.name)
@pytest.mark.parametrize("last", ["tail('outer')", "..."])
def test_nested_calls_preserve_arity_and_evaluation_order(compiler: Compiler, last: str) -> None:
    _check(
        compiler,
        f"""
        return function(mark, tail, take, ...)
          return {{initial=mark('start'),
            wrap({{tag=tail('one'), take and mark('yes') or mark('no'), tail('inner')}}),
            {last}}}
        end
        """,
    )


@pytest.mark.parametrize("compiler", COMPILERS, ids=lambda c: c.name)
def test_capture_before_a_mutating_branch(compiler: Compiler) -> None:
    _check(
        compiler,
        """
        return function(mark, tail, take, ...)
          local field_value = 'before'
          local function change() field_value = 'changed' return 9 end
          local t = {before=field_value, decision=take and change() or mark('no'),
            wrap({[index()]=true, more=mark('more')}), tail('last')}
          return t, field_value
        end
        """,
    )


@pytest.mark.parametrize("compiler", [c for c in COMPILERS if c not in JIT], ids=lambda c: c.name)
@pytest.mark.parametrize("zero", ["0.0", "-0.0"])
def test_setlist_offset_is_independent_of_number_spelling(compiler: Compiler, zero: str) -> None:
    _check(
        compiler,
        f"""
        return function(mark, tail, take)
          local zero = {zero}
          local t = {{before=mark('head'), decision=take and mark('yes') or mark('no'),
            wrap({{[index()]=true, more=mark('more')}}), tail('last')}}
          return t, zero
        end
        """,
    )


@pytest.mark.parametrize("compiler", JIT, ids=lambda c: c.name)
@pytest.mark.parametrize("prefix", ["nil, mark('head', 12)", "mark('head', 12), nil"])
def test_tsetm_keeps_missing_prefix_slots(compiler: Compiler, prefix: str) -> None:
    _check(
        compiler,
        f"""
        return function(mark, tail, take)
          return {{{prefix},
            (mark('pick', take) and mark('yes', 4) or mark('no', 7)) == take, tail('last')}}
        end
        """,
    )


@pytest.mark.parametrize("compiler", JIT, ids=lambda c: c.name)
def test_private_call_argument_rejoins_the_outer_list(compiler: Compiler) -> None:
    _available(compiler)
    chunk = compiler.compile("""
        return function(mark, tail, take)
          return {title=mark('head'), wrap({on=take and mark('yes') or mark('no')}), tail('last')}
        end
    """)
    result = reconstruct(chunk)
    result.require_strict()
    assert "wrap({on =" in result.source
    assert compare_chunks(chunk, compiler.compile(result.source)).status == "exact"


@pytest.mark.parametrize("compiler", [COMPILERS[0], JIT[-1]], ids=lambda c: c.name)
def test_finished_constructors_reuse_scratch_locals(compiler: Compiler) -> None:
    _available(compiler)
    # Two snapshots per constructor would exceed the VM's limit of
    # 200 simultaneous locals without reuse across disjoint lifetimes.
    call = """
        use({before=mark('first'), decision=take and mark('yes') or mark('no'),
             wrap({[index()]=true, more=mark('more')}), tail('last')})
    """
    chunk = compiler.compile("return function(mark, tail, take)" + call * 106 + "end")
    result = reconstruct(chunk)
    result.require_strict()
    assert compare_chunks(chunk, compiler.compile(result.source)).passed


@pytest.mark.parametrize("compiler", COMPILERS, ids=lambda c: c.name)
@pytest.mark.parametrize("delayed", [False, True], ids=["direct", "delayed"])
def test_delayed_field_maps_include_the_final_store(compiler: Compiler, delayed: bool) -> None:
    _available(compiler)
    text = """
        return function(mark, tail, take, ...)
          return {initial_value_evaluated_before_the_branch=mark('initial'),
            branch_that_changes_the_order_of_evaluation=take and mark('yes') or mark('no'),
            wrap({[index()]=true, more=mark('more')}), tail('last')}
        end
    """
    if delayed:
        # A later dynamic key can overwrite the named field. This
        # leaves the three writes in separate statements.
        text = text.replace("more=mark('more')", "more=mark('more'), [index()]=false")
    chunk = compiler.compile(text)
    result = reconstruct(chunk)
    result.require_strict()
    assert result.source_map
    report = compare_chunks(chunk, compiler.compile(result.source))
    assert report.passed
    code = listing(chunk)["functions"][1]["instructions"]
    rows = result.source_map["lines"]
    fields = [r for r in rows if r["kind"] == "field"]
    assert len(fields) == 4
    for row in fields[:2]:
        assert code[row["end_pc"] - 1]["name"] in ("TSETS", "SETTABLE")
        if delayed:
            assert row["start_pc"] == row["pc"] == row["end_pc"]
        else:
            assert row["start_pc"] == row["pc"] < row["end_pc"]
            assert any(i["name"] == "CALL" for i in code[row["pc"] - 1 : row["end_pc"]])
    assert code[fields[-1]["pc"] - 1]["name"] == "CALL"
    assert code[fields[-1]["end_pc"] - 1]["name"] in ("TSETM", "SETLIST")
    if delayed:
        assert any(1 in row["related_pcs"] for row in rows if row["function"] == "main.0")
    else:
        assert report.status == "exact"
        assert any(row["pc"] == 1 for row in rows if row["function"] == "main.0")


@pytest.mark.parametrize("compiler", COMPILERS, ids=lambda c: c.name)
@pytest.mark.parametrize(
    "fields",
    [
        "[index()]=mark('first'), take and mark('yes') or mark('no')",
        "x=mark('first'), take and mark('yes') or mark('no'), x=mark('again')",
        "[2]=mark('first'), take and mark('yes') or mark('no')",
    ],
    ids=["dynamic", "duplicate", "overlapping"],
)
def test_overlapping_entries_need_evidence_of_write_order(compiler: Compiler, fields: str) -> None:
    _available(compiler)
    text = f"return function(mark, tail, take) return {{{fields}, tail('last')}} end"
    chunk = compiler.compile(text)
    result = reconstruct(chunk)
    if compiler.family == "luajit":
        # Every runtime field has its own store and TSETM fixes the
        # prefix width. Exercise both branches without a global select.
        _check(compiler, text)
        assert compare_chunks(chunk, compiler.compile(result.source)).status == "exact"
        return
    # PUC SETLIST batches entries. This shape still needs staging.
    assert "append_values" in result.source
    with pytest.raises(ReconstructionError, match="standard-helper"):
        result.require_strict()
