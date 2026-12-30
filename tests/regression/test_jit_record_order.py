"""Check mixed LuaJIT records both as source and after another dump and reload."""

from __future__ import annotations

import json
import os

import pytest
from build_dialects import OUT
from check_patterns import runtime
from pattern_compilers import Compiler
from runtime_compare import Returns, compare, execute_pairs, prepare
from validate import execute

from luavibes import ReconstructionError, explorer, listing, load, reconstruct, verify

PROFILE = "luajit-v2.0"


@pytest.fixture(params=["debug", "strip"])
def writer(request: pytest.FixtureRequest) -> Compiler:
    if not (OUT / PROFILE / "build.json").is_file():
        pytest.skip("optional LuaJIT 2.0 compiler")
    compiler = Compiler("luajit", PROFILE, request.param)
    compiler.provenance()
    return compiler


def compare_layouts(writer: Compiler, raw: bytes, text: str) -> None:
    # Only use authored examples. Observing the initial keys alone misses a
    # different backing array when a subsequent write falls near its border.
    driver = r"""
    local original = assert(loadstring(io.read("*a")))()
    local candidate = assert(loadstring(RECOVERED))()
    local function observe(t)
      local s = tostring(#t)
      for k,v in pairs(t) do s=s.."|"..type(k)..tostring(k).."="..type(v)..tostring(v) end
      return s
    end
    local function check(...)
      local a,trace1,first1 = original(...)
      local b,trace2,first2 = candidate(...)
      assert(trace1==trace2 and first1==first2)
      assert(observe(a)==observe(b))
      for _,key in ipairs({3,0,5,"later","g",1,2,4}) do
        a[key]=false
        b[key]=false
        assert(observe(a)==observe(b))
      end
    end
    check()
    check(nil)
    check(false)
    check(1)
    check(nil,2)
    check(1,nil)
    check(1,nil,3)
    check(nil,nil,nil,4)
    """
    for recovered in (text.encode(), writer.dump(text)):
        escaped = "".join(f"\\{v:03d}" for v in recovered)
        command = [*runtime(writer)[:-1], "-e", driver.replace("RECOVERED", f'"{escaped}"')]
        assert execute(command, raw) == (b"", b"")


def body(fields: str) -> str:
    return f"""
    return function(...)
      local trace = ""
      local function f(name, ...) trace=trace..name; return ... end
      local t = {{{fields}}}
      local alias = t
      local iter = next
      return t, trace, iter(alias)
    end
    """


@pytest.mark.parametrize(
    "fields",
    [
        'g=f("A",3), y=false, i=2',
        'g=f("A",nil), y=false, i=2, g=f("B",0)',
        'bee=f("Y",nil), "a", nil, false, cat=f("X",1), hue=f("Z",false)',
        'g=f("A",3), ["\\000field"]=f("B",false), ["i"]=2, y=false',
        "g=1, y=false, i=2, g=1",
    ],
)
def test_closed_record_preserves_traversal_and_effects(writer: Compiler, fields: str) -> None:
    raw = writer.dump(body(fields))
    chunk = load(raw)
    result = reconstruct(chunk, strict=True)
    assert result.source == reconstruct(chunk, source_map=False).source
    assert result.source == reconstruct(chunk, jit_live_tables=True, strict=True).source
    assert result.generated_functions == 0
    assert any(d.code in ("jit-record-order", "template-iteration") for d in result.diagnostics)
    compare_layouts(writer, raw, result.source)


@pytest.mark.parametrize(
    "tail",
    ["...", 'f("T",...)', 'nil, f("T",...)', '"L",nil,"R",...', 'f("B",6), f("T",...)'],
)
def test_open_records_reallocate_only_after_nonempty_tails(writer: Compiler, tail: str) -> None:
    raw = writer.dump(body('g=f("A",3), y=false, i=2, ' + tail))
    chunk = load(raw)
    default = reconstruct(chunk, strict=True)
    assert default.generated_functions == 0
    assert any(d.code == "jit-record-tail" for d in default.diagnostics)
    live = reconstruct(chunk, jit_live_tables=True)
    assert "record_results" in live.source
    with pytest.raises(ReconstructionError, match="jit-live-helper"):
        live.require_strict()
    compare_layouts(writer, raw, live.source)
    pair = prepare(raw, "main.0", jit_live_tables=True)
    assert pair.jit_live_tables and pair.needs_padding
    with pytest.raises(ValueError, match="libraries"):
        pair.packets([])
    pair.packets([], libraries=True)


def test_escaped_record_preserves_old_binding_during_calls(writer: Compiler) -> None:
    raw = writer.dump("""
      return function(...)
        local t={value=3}
        local trace=""
        local function read(tag) trace=trace..tag; return t.value end
        t={g=read("A"),y=read("B"),i=2}
        return t,trace
      end
    """)
    result = reconstruct(load(raw), jit_live_tables=True, strict=True)
    assert result.generated_functions == 1
    assert "store_field" in result.source
    assert not prepare(raw, "main.0", jit_live_tables=True).needs_padding
    compare_layouts(writer, raw, result.source)


def test_open_record_maps_and_relocated_children(writer: Compiler) -> None:
    raw = writer.dump("""
      return function(f,...)
        local t={g=f(3),y=false,i=2,...}
        return t,function() return t end
      end
    """)
    chunk = load(raw)
    result = reconstruct(chunk, jit_live_tables=True)
    assert result.generated_functions == 1
    assert result.rebuilt_paths["main.0.0"] == "main.0.1"
    compiler = OUT / PROFILE / "luajit"
    proof = verify(chunk, result, compiler=compiler)
    assert proof.passed
    assert verify(chunk, result.source, compiler=compiler).details == proof.details
    html = explorer(chunk, function="main.0", jit_live_tables=True)
    model = json.loads(html.split('id="data" type="application/json">')[1].split("</script>")[0])
    note = next(d for d in model["warnings"] if d["code"] == "jit-record-tail")
    native = listing(chunk)["functions"][1]["instructions"]
    assert native[note["pc"] - 1]["name"] == "TDUP"
    lines = model["frames"][0]["sourceRows"]
    for ins in native:
        if ins["name"] in ("TDUP", "TSETS", "TSETM"):
            assert any(row["pc"] and row["start_pc"] <= ins["pc"] <= row["end_pc"] for row in lines)


def test_two_slot_array_reports_ambiguity_without_rounding_up(writer: Compiler) -> None:
    raw = writer.dump(body('g=f("A",3), y=false, i=2, 6, nil, ...'))
    chunk = load(raw)
    regular = reconstruct(chunk, strict=True)
    live = reconstruct(chunk, jit_live_tables=True, strict=True)
    assert regular.source == live.source
    assert any(d.code == "jit-record-limit" for d in live.diagnostics)
    assert not prepare(raw, "main.0", jit_live_tables=True).jit_live_tables


def test_offset_limit_does_not_advertise_live_replay(writer: Compiler) -> None:
    raw = writer.dump(body('g=f("A",3), y=false, i=2,' + "6," * 33 + "..."))
    chunk = load(raw)
    for enabled in (False, True):
        result = reconstruct(chunk, jit_live_tables=enabled, strict=True)
        assert any(d.code == "jit-record-limit" for d in result.diagnostics)
        assert not any(d.code == "jit-record-tail" for d in result.diagnostics)
    pair = prepare(raw, "main.0", jit_live_tables=True)
    assert not pair.jit_live_tables and not pair.needs_padding


@pytest.mark.parametrize("width", [1, 3, 5, 6, 7])
def test_missing_reservation_can_grow_the_array_before_the_tail(width: int) -> None:
    profile = "luajit-2.0-2024-01-fr1"
    if not (OUT / profile / "build.json").is_file():
        pytest.skip("optional historical LuaJIT 2.0 compiler")
    writer = Compiler("luajit", profile, "strip")
    writer.provenance()
    # With this writer the dump retains two literal keys, and inserting
    # the missing third key rounds up the array before the last vararg.
    fields = 'i=f("I",false), a=f("A",3), q=f("Q",false), a=false, s=f("S",3), s=true,'
    raw = writer.dump(body(fields + "true," * width + "..."))
    result = reconstruct(load(raw), jit_live_tables=True)
    assert any(d.code == "jit-record-tail" for d in result.diagnostics)
    assert f"if count <= {(1 << max(1, (width - 1).bit_length())) - width} then" in result.source
    compare_layouts(writer, raw, result.source)


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    def test_open_record_guest_results(writer: Compiler) -> None:
        raw = writer.dump("""
            return function(f,tail)
              local t={g=f(),y=false,i=2,tail()}
              t[3]=4
              return #t, next(t)
            end
        """)
        pair = prepare(raw, "main.0", jit_live_tables=True)
        assert pair.needs_padding
        packets = [
            pair.packets([Returns((3,)), Returns(values)], repeats=2, libraries=True)
            for values in ((), (None,), (False,), (1,), (1, None), (1, None, 3))
        ]
        assert [compare(a, b) for a, b in execute_pairs(pair.profile, packets)] == [
            "behavior-match"
        ] * len(packets)
