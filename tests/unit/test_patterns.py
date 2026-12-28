"""Patterns can constrain recovery without implying a unique source program."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from luavibes import (
    LuaError,
    compiler_patterns,
    decompile,
    load,
    load_luau,
    pattern_catalog,
    reconstruct,
)
from luavibes.opcodes import TABLES
from luavibes.patterns.signatures import fingerprint, profile


@pytest.mark.parametrize(
    "name", ["comparison", "lnum32", "lnum64", "compact", "jit20", "fr1", "fr2", "luau"]
)
def test_effectful_producers_in_order(pattern_bytes: dict[str, bytes], name: str) -> None:
    c = (load_luau if name == "luau" else load)(pattern_bytes[name])
    result = reconstruct(c)
    assert "Start() > Finish()" in result.source and result.source.count("Start()") == 1
    assert len(result.pattern_evidence) == 1
    decision = result.pattern_evidence[0]
    assert "restore-comparison" in decision.actions
    assert result.source_map and result.source_map["pattern_evidence"][0]["pc"] == decision.pc
    assert 1 <= decision.first < decision.pc < decision.last <= len(c.main.code)
    original = reconstruct(c, use_patterns=False)
    assert original.source != result.source and not original.pattern_evidence
    assert original.source_map and "pattern_evidence" not in original.source_map


@pytest.mark.parametrize("name", ["early", "keep"])
def test_real_operands_preserved(pattern_bytes: dict[str, bytes], name: str) -> None:
    c = load(pattern_bytes[name])
    result = reconstruct(c)
    assert "local r0 = Unit" in result.source and "local r1 = 17" in result.source
    assert "r0 * r1" in result.source and "Unit * 17" in decompile(c, use_patterns=False)
    assert result.pattern_evidence[0].actions == ("retain-binding",)


def test_ambiguity_is_not_a_rewrite(pattern_bytes: dict[str, bytes]) -> None:
    c = load(pattern_bytes["folded"])
    info = compiler_patterns(c)
    observed = info["program"]
    assert observed["ambiguous"] and observed["same_build_collision"]
    sources = [record["source"] for record in observed["alternatives"]]
    assert len(sources) == len(set(sources))
    assert {"return 42", "return 17 + 25", "return 6 * 7"} <= set(sources)
    assert decompile(c) == "return 42"
    assert not info["executed"]
    other = compiler_patterns(load(pattern_bytes["unknown"]))
    assert other["program"]["status"] == "unobserved"
    fact = other["functions"][0]["observations"][0]
    assert fact["level"] == "ambiguous" and fact["kind"] == "fold"
    assert not compiler_patterns(load(pattern_bytes["float"]))["program"]["alternatives"]


def test_pool_order_only_when_all_releases_agree(pattern_bytes: dict[str, bytes]) -> None:
    for name in ("entry", "right"):
        assert decompile(load(pattern_bytes[name])) == "return Amount() > 17"
    assert decompile(load(pattern_bytes["left"])) == "return 17 < Amount()"
    c = load(pattern_bytes["patch"])
    assert not reconstruct(c).pattern_evidence
    assert compiler_patterns(c)["excluded_conflicts"] > 0


@pytest.mark.parametrize(
    ("name", "kind", "operator"),
    [
        ("instant", "subtraction", " - 14"),
        ("opposite", "addition", " + -14"),
        ("shift", "left-shift", " << 9"),
        ("shift-negative", "right-shift", " >> -9"),
        ("negative", "add-negative", " + -14"),
    ],
)
def test_instruction_and_companion(
    pattern_bytes: dict[str, bytes], name: str, kind: str, operator: str
) -> None:
    c = load(pattern_bytes[name])
    assert operator in decompile(c)
    observed = compiler_patterns(c)["functions"][0]["observations"]
    assert len(observed) == 1 and observed[0]["kind"] == kind
    if c.is_stack:
        assert observed[0]["level"] == "ambiguous"
    else:
        assert observed[0]["level"] == "encoding"
        assert observed[0]["pc"] == observed[0]["first"]
        assert observed[0]["last"] == observed[0]["first"] + 1


def test_arity_capture_and_global_access(pattern_bytes: dict[str, bytes]) -> None:
    saved = load(pattern_bytes["arity"])
    tail = load(pattern_bytes["tail"])
    assert decompile(saved) == "local r0 = Lookup()\nreturn r0"
    assert decompile(tail) == "return Lookup()"
    assert compiler_patterns(tail)["functions"][0]["observations"][0]["kind"] == "tail"
    c = load(pattern_bytes["effect"])
    assert decompile(c) == "return Weight + Increase()"
    assert reconstruct(c).pattern_evidence[0].actions == ("inline-global",)


def test_luau_value_lifetime(pattern_bytes: dict[str, bytes]) -> None:
    c = load_luau(pattern_bytes["copy"])
    assert reconstruct(c).pattern_evidence[0].actions == ("immutable-capture",)
    assert reconstruct(c).generated_functions == 0
    assert reconstruct(c, use_patterns=False).generated_functions == 1
    for name in ("captured", "reuse"):
        result = reconstruct(load_luau(pattern_bytes[name]))
        assert not any("immutable-capture" in v.actions for v in result.pattern_evidence)
    assert reconstruct(load_luau(pattern_bytes["reuse"])).generated_functions == 1


@pytest.mark.parametrize("name", ["stack", "stack-native", "stack-text", "brackets"])
def test_string_keys_distinguished(pattern_bytes: dict[str, bytes], name: str) -> None:
    c = (load_luau if name == "brackets" else load)(pattern_bytes[name])
    assert 'Amounts["first"]' in decompile(c)
    assert "Amounts.first" in decompile(c, use_patterns=False)
    assert reconstruct(c).pattern_evidence[0].actions == ("preserve-key",)


def test_compatibility_profile(pattern_bytes: dict[str, bytes]) -> None:
    c = load(pattern_bytes["shared"])
    assert profile(c) == profile(load(pattern_bytes["shared"], version="2.5")) == "Lua 2.5-3.0"
    assert "7 * 9" in decompile(c)
    assert profile(load(pattern_bytes["fr1"])) != profile(load(pattern_bytes["fr2"]))
    assert profile(load(pattern_bytes["lnum32"])) != profile(load(pattern_bytes["lnum64"]))
    assert profile(load(pattern_bytes["stack-native"])) != profile(
        load(pattern_bytes["stack-text"])
    )


def test_selection_and_disabling(pattern_bytes: dict[str, bytes]) -> None:
    c = load(pattern_bytes["nested"])
    selected = reconstruct(c, function="main.0")
    assert selected.pattern_evidence[0].function == "main.0"
    sub = compiler_patterns(c, function="0_0")
    assert sub["functions"][0]["decisions"][0]["function"] == "main.0"
    assert sub["program"]["status"] == "partial-selection"
    assert not compiler_patterns(c, children=False)["functions"][0]["decisions"]
    table = TABLES[c.version]
    assert not reconstruct(c, table=table).pattern_evidence
    with pytest.raises(LuaError, match="native opcode"):
        compiler_patterns(c, table=table)
    changed = replace(c, header=replace(c.header, number_size=4))
    assert compiler_patterns(changed)["program"]["status"] == "unknown-profile"
    assert not reconstruct(changed).pattern_evidence


def test_explicit_debug_and_joins_win(pattern_bytes: dict[str, bytes]) -> None:
    for name in ("debug", "branch"):
        c = load(pattern_bytes[name])
        result = reconstruct(c)
        assert not result.pattern_evidence
        assert result.source == decompile(c, use_patterns=False)


def test_float_and_child_identity(pattern_bytes: dict[str, bytes]) -> None:
    c = load(pattern_bytes["nested"])
    before = fingerprint(c)
    p = c.main.children[0]
    p.source = b"not executable"
    assert fingerprint(c) == before
    p.constants.append(0.0)
    plus = fingerprint(c)
    p.constants[-1] = -0.0
    minus = fingerprint(c)
    p.constants[-1] = 0
    assert len({before, plus, minus, fingerprint(c)}) == 4


def test_each_luau_header_is_catalogued(pattern_bytes: dict[str, bytes], fixtures: Path) -> None:
    doc = pattern_catalog()
    assert not ({"Luau " + str(v) for v in (*range(1, 15), 100)} - doc["profiles"].keys())
    info = compiler_patterns(load_luau(pattern_bytes["experimental"]))
    assert not info["rules"] and info["recovery_unavailable"]
    assert any(event["kind"] == "builtin" for event in info["functions"][0]["observations"])
    assert all(not f["decisions"] for f in info["functions"])
    assert compiler_patterns(load_luau(fixtures / "luau/v14-shared.luac"), function="#0")[
        "functions"
    ]


def test_catalog_snapshots_are_independent() -> None:
    a = pattern_catalog(profile="Lua 5.4")
    assert set(a["profiles"]) == {"Lua 5.4"}
    assert "constant" in a["topics"]
    key = next(iter(a["probes"]))
    a["probes"][key]["source"] = "altered"
    assert pattern_catalog()["probes"][key]["source"] != "altered"
    with pytest.raises(LuaError, match="unknown compiler profile"):
        pattern_catalog(profile="Lua 1.0")
    with pytest.raises(LuaError, match="no compiler probes"):
        pattern_catalog("unrelated.unknown.example")


def test_ambiguous_allocation_keeps_both_witnesses(pattern_bytes: dict[str, bytes]) -> None:
    c = load(pattern_bytes["patch"])
    r = reconstruct(c)
    assert not r.pattern_evidence and len(r.pattern_conflicts) == 1
    event = r.pattern_conflicts[0]
    assert event.probe != event.contrast and event.actions == ()
    assert r.source_map and r.source_map["pattern_conflicts"] == [event.as_dict()]
    report = compiler_patterns(c)
    skipped = [x for x in report["functions"][0]["observations"] if x["kind"] == "layout"]
    assert len(skipped) == 1 and skipped[0]["level"] == "ambiguous"
    assert all(key in report["probes"] for key in (event.probe, event.contrast))
    assert not reconstruct(c, use_patterns=False).pattern_conflicts


def test_luau_key_range_includes_auxiliary_word(pattern_bytes: dict[str, bytes]) -> None:
    c = load_luau(pattern_bytes["brackets"])
    event = reconstruct(c).pattern_evidence[0]
    assert (event.first, event.pc, event.last) == (2, 4, 5)
    obs = compiler_patterns(c)["functions"][0]["observations"]
    indexed = next(row for row in obs if row["kind"] == "indexed")
    assert (indexed["first"], indexed["pc"], indexed["last"]) == (2, 4, 5)


def test_suppressed_signatures_are_not_live():
    from luavibes.patterns.policy import policy

    data = policy()
    for meta in data["profiles"].values():
        excluded = data["excluded"][meta["excluded"]]
        entries = data["sets"][meta["rules"]]
        assert not set(excluded).intersection(entries)
        assert len(excluded) == meta["conflicts"]
        assert all(left != right for left, right in excluded.values())


@pytest.mark.parametrize("name", ["stack", "stack-native", "stack-text"])
def test_stack_lookup_evidence_identifies_consumer(
    pattern_bytes: dict[str, bytes], name: str
) -> None:
    c = load(pattern_bytes[name])
    indexed = next(
        e for e in compiler_patterns(c)["functions"][0]["observations"] if e["kind"] == "indexed"
    )
    assert indexed["pc"] == indexed["last"] == indexed["first"] + 1


def test_32bit_rounding_is_distinct_from_integer_and_double(
    pattern_bytes: dict[str, bytes],
) -> None:
    rounded = load(pattern_bytes["number32"])
    ordinary = load(pattern_bytes["number64"])
    assert rounded.header.numeric32 and not ordinary.header.numeric32
    assert profile(rounded) == "Lua 5.4 float32 int32"
    assert decompile(rounded) == "return 16777216.0"
    assert decompile(ordinary) == "return 16777217.0"
    view = compiler_patterns(rounded)
    assert view["program"]["ambiguous"] and view["program"]["same_build_collision"]
    assert any(o["kind"] == "rounded-float" for o in view["functions"][0]["observations"])
    assert not any(
        o["kind"] == "rounded-float"
        for o in compiler_patterns(ordinary)["functions"][0]["observations"]
    )
    spellings = {a["source"] for a in view["program"]["alternatives"]}
    assert {"return 16777216.0", "return 16777217.0"} <= spellings
    assert "return 16777217" not in spellings


def test_number_width_selects_its_own_rules(pattern_bytes: dict[str, bytes]) -> None:
    c = load(pattern_bytes["numeric32-op"])
    assert profile(c) == "Lua 5.2 float32"
    assert decompile(c) == "return Start() > Finish()"
    assert reconstruct(c).pattern_evidence[0].actions == ("restore-comparison",)
    custom = replace(c, header=replace(c.header, integral=True))
    assert not custom.header.numeric32
    assert compiler_patterns(custom)["program"]["status"] == "unknown-profile"
