"""A loaded LuaJIT template can have a smaller array than its source constructor."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from build_dialects import NATIVE_JIT
from check_patterns import runtime
from pattern_compilers import Compiler
from runtime_compare import Returns, compare, execute_pairs, prepare
from validate import execute

from luavibes import ReconstructionError, compare_chunks, explorer, listing, load, reconstruct
from luavibes.cli import main


@pytest.fixture(params=NATIVE_JIT)
def writer(request: pytest.FixtureRequest) -> Compiler:
    c = Compiler("luajit", request.param, "strip")
    try:
        c.provenance()
    except (OSError, ValueError):
        pytest.skip("optional LuaJIT writer unavailable")
    return c


def constructor(gap: int, first: str = "a", last: str = "produce()") -> str:
    return "{" + first + "," + "nil," * gap + last + "}"


@pytest.mark.parametrize("gap", [1, 2, 32, 33, 49, 255, 511, 2046])
def test_dump_and_live_tail_order(writer: Compiler, gap: int) -> None:
    source = "local a=...;return " + constructor(gap)
    chunk = writer.compile(source)
    recovered = reconstruct(chunk, strict=True)
    assert recovered.source.count("nil") == gap
    assert compare_chunks(chunk, writer.compile(recovered.source)).status == "exact"
    assert recovered.generated_functions == 0
    live = reconstruct(chunk, jit_live_tables=True)
    assert live.generated_functions == 2
    assert "pad_results" in live.source
    with pytest.raises(ReconstructionError, match="jit-live-helper"):
        live.require_strict()
    step = next(r for r in listing(chunk)["functions"][0]["instructions"] if r["name"] == "TSETM")
    assert step["first_index"] == gap + 2
    for result in (recovered, live):
        assert result.source_map
        assert any(
            r["pc"] and r["start_pc"] <= step["pc"] <= r["end_pc"]
            for r in result.source_map["lines"]
        )
    # Both programs are synthetic. Execute the original as a dump and the
    # second as ordinary text so compilation cannot mask layout differences.
    driver = f"""
      local original=assert(loadstring(io.read("*a")))
      local recovered=function(...) {live.source} end
      local mode
      function produce()
        if mode==1 then return end
        if mode==2 then return nil end
        if mode==3 then return false end
        if mode==4 then return nil, "value" end
        if mode==5 then return 7, nil end
        return 7,nil,9
      end
      local function observe(t)
        local a={{}}
        for k,v in pairs(t) do a[#a+1]=tostring(k).."="..tostring(v) end
        return #t..":"..table.concat(a,",")
      end
      for m=1,6 do
        mode=m
        for k=1,3 do
          local first
          if k==1 then first="entry" elseif k==2 then first=false end
          local left,right=original(first),recovered(first)
          assert(observe(left)==observe(right))
          for _,i in ipairs({{2,3,{gap}+3,{gap}+4,0}}) do
            left[i]=i;right[i]=i
            assert(observe(left)==observe(right))
          end
        end
      end
    """
    assert execute([*runtime(writer)[:-1], "-e", driver], writer.dump(source)) == (b"", b"")


@pytest.mark.parametrize("gap", [31, 49, 511, 2046])
def test_live_padding_avoids_recursive_forwarding(writer: Compiler, gap: int) -> None:
    body = "local a=...; return " + constructor(gap)
    live = reconstruct(writer.compile(body), jit_live_tables=True)
    harness = f"""
        local original = assert(loadstring(io.read("*a")))
        local direct = function(...) {live.source} end
        local real_unpack = unpack
        local count
        function produce() return real_unpack({{[count]=false}}, 1, count) end
        for _,n in ipairs({{4000, 6000, 7997-{gap}, 7998-{gap}, 7997}}) do
          count=n
          local a,b = original(1), direct(1)
          assert(a[{gap}+n+1]==false and b[{gap}+n+1]==false)
          assert(a[1]==b[1] and #a==#b)
        end
    """
    assert execute([*runtime(writer)[:-1], "-e", harness], writer.dump(body)) == (b"", b"")


@pytest.mark.parametrize("first", ["a,a", "a,name=true", "a,[78]=true", "a,[key()]=value()"])
def test_unrelated_store_stays_out_of_padding(writer: Compiler, first: str) -> None:
    c = writer.compile("local a=...; return " + constructor(49, first))
    assert reconstruct(c).source == reconstruct(c, jit_live_tables=True).source


def test_large_unproven_gap_stays_bounded(writer: Compiler) -> None:
    c = writer.compile("local a=...; return " + constructor(2047))
    recovered = reconstruct(c, jit_live_tables=True)
    assert len(recovered.source) < 1024 and "pad_results" not in recovered.source


def test_helpers_relocate_children_and_preserve_other_strict_checks(writer: Compiler) -> None:
    source = (
        "local a,b=...; local t="
        + constructor(49, first="a,b")
        + "; return "
        + constructor(49)
        + ", t, function() return a end"
    )
    raw = writer.dump(source)
    chunk = load(raw)
    result = reconstruct(chunk, jit_live_tables=True)
    assert result.generated_functions == 3
    assert result.rebuilt_paths["main.0"] == "main.3"
    assert compare_chunks(
        chunk,
        writer.compile(result.source),
        generated_functions=result.generated_functions,
        rebuilt_paths=result.rebuilt_paths,
    ).passed
    with pytest.raises(ReconstructionError, match="standard-helper"):
        prepare(raw, "main", jit_live_tables=True, module=True)


def test_live_table_selection_map_and_cli(writer: Compiler, tmp_path: Path) -> None:
    raw = writer.dump("return function(a,...) return " + constructor(49, last="...") + " end")
    chunk = load(raw)
    for live in (True, False):
        result = reconstruct(chunk, function="main.0", jit_live_tables=live)
        assert any(
            d.code == "jit-open-holes" and d.function == "main.0" for d in result.diagnostics
        )
        assert all(d.function == "main.0" for d in result.diagnostics)
        html = explorer(chunk, function="main.0", jit_live_tables=live)
        doc = json.loads(html.split('id="data" type="application/json">')[1].split("</script>")[0])
        assert doc["source"] == result.source + "\n"
        path = tmp_path / "sample.luac"
        output = tmp_path / "out.lua"
        path.write_bytes(raw)
        extra = ["--jit-live-tables"] if live else []
        assert main([*extra, "-f", "main.0", str(path), "-o", str(output)]) == 0
        assert output.read_text() == result.source + "\n"


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    def test_guest_can_explicitly_supply_select(writer: Compiler) -> None:
        raw = writer.dump("return function(a,produce) return " + constructor(49) + " end")
        pair = prepare(raw, "main.0", jit_live_tables=True)
        assert pair.jit_live_tables
        with pytest.raises(ValueError, match="libraries"):
            pair.packets([1, Returns((False,))])
        trials = [
            pair.packets([1, Returns(values)], libraries=True)
            for values in ((), (False,), (None,), (1, None, 3))
        ]
        assert [compare(a, b) for a, b in execute_pairs(pair.profile, trials)] == [
            "behavior-match"
        ] * 4
