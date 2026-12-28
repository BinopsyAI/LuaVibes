"""Cross-check all catalogue references without depending on a native toolchain."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from importlib.resources import files

import pytest
from pattern_compilers import compilers

from luavibes import pattern_catalog
from luavibes.cli import main
from luavibes.patterns.policy import Rule
from luavibes.patterns.report import AMBIGUOUS, NOTES


@pytest.fixture(scope="module")
def data():
    root = files("luavibes.patterns")
    catalog = json.loads(root.joinpath("catalog.json").read_bytes())
    for key in ("programs", "rules"):
        content = root.joinpath(key + ".json").read_bytes()
        assert hashlib.sha256(content).hexdigest() == catalog[key + "_sha256"]
    return catalog, json.loads(root.joinpath("rules.json").read_bytes())


def test_all_program_hashes(data):
    catalog, _ = data
    doc = json.loads(files("luavibes.patterns").joinpath("programs.json").read_bytes())
    assert doc["schema"] == "luavibes.programs.v1"
    referenced = {sha for group in catalog["series"].values() for sha in group.values()}
    assert set(doc["programs"]) == referenced
    assert len(referenced) == catalog["counts"]["programs"]
    maximum = 0
    for digest, program in doc["programs"].items():
        size = 0
        for _, body in program["functions"]:
            listing = body.pop("listing")
            assert len(listing) == len(body.get("rows", body.get("words", [])))
            assert all(s.strip() for s in listing)
            size += len(listing)
        maximum = max(maximum, size)
        raw = json.dumps(program, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        assert hashlib.sha256(raw).hexdigest() == digest
    assert maximum == catalog["max_words"]


def test_compiler_matrix(data):
    catalog, rules = data
    assert catalog["schema"] == "luavibes.catalog.v1"
    assert rules["schema"] == "luavibes.rules.v1"
    counts = catalog["counts"]
    assert set(catalog["producers"]) == {c.name for c in compilers()}
    assert len(catalog["producers"]) == counts["producers"]
    assert {build["profile"] for build in catalog["producers"].values()} == set(rules["profiles"])
    total = 0
    sources = set()
    for compiler in compilers():
        record = catalog["producers"][compiler.name]
        group = catalog["series"][record["series"]]
        expected = {p.name: p.source for p in compiler.examples()}
        actual = {catalog["examples"][k]["name"]: catalog["examples"][k]["source"] for k in group}
        assert actual == expected
        assert len(record["source"]) == 64 and len(group) == len(actual)
        sources.update(group)
        total += len(group)
    assert sources == set(catalog["examples"])
    assert total == counts["compilations"]


def test_active_rules_have_compiler_witnesses(data):
    catalog, policy = data
    totals: Counter[str] = Counter()
    for label, row in policy["profiles"].items():
        groups = {v["series"] for v in catalog["producers"].values() if v["profile"] == label}
        results = [catalog["series"][k] for k in groups]
        rules = policy["sets"][row["rules"]]
        assert len(rules) == row["count"]
        assert bool(rules) == (label != "Luau 100")
        totals["rules"] += len(rules)
        totals["abstentions"] += row["conflicts"]
        for vote in rules.values():
            rule = Rule(**vote)
            a, b = rule.probe, rule.contrast
            assert 0 <= rule.bound <= 2
            assert any(a in g and b in g and g[a] != g[b] for g in results)
        for tag, a, b in policy["signals"].get(label, {}).values():
            assert tag in NOTES
            assert any(a in g and b in g and (g[a] == g[b]) == (tag in AMBIGUOUS) for g in results)
            totals["observations"] += 1
    for key, n in totals.items():
        assert n == catalog["counts"][key]


def test_query_carries_release_provenance(capsys):
    assert (
        main(["--pattern-catalog", "gt.calls.direct", "--pattern-profile", "Lua 5.4", "--json"])
        == 0
    )
    doc = json.loads(capsys.readouterr().out)
    assert all(v["profile"] == "Lua 5.4" for v in doc["producers"].values())
    assert len(doc["programs"]) == 1
    example = next(iter(doc["programs"].values()))
    assert any(op.startswith("LT ") for op in example["functions"][0][1]["listing"])
    key = next(iter(doc["probes"]))
    query = pattern_catalog(key, profile="Lua 5.4")
    assert query["probes"] == doc["probes"]


def test_numeric_profiles_include_reference_abis(data):
    from targets import RELEASES, TARGETS

    catalog, rules = data
    for version, (release, _) in RELEASES.items():
        label = "Lua " + version + " float32" + (" int32" if version >= "5.3" else "")
        assert rules["profiles"][label]["count"] > 0
        assert {
            b["target"]
            for b in catalog["producers"].values()
            if b["release"] == release and b["profile"] == label
        } == set(TARGETS)


@pytest.mark.parametrize("version", ["5.1", "5.2", "5.3", "5.4", "5.5"])
def test_automatic_numeric_verification_uses_the_correct_compiler(version):
    from build_numeric import directory, matches
    from targets import RELEASES, TARGETS

    from luavibes import reconstruct, verify

    release = RELEASES[version][0]
    target = TARGETS["x86_64"]
    if not matches(release, target):
        pytest.skip("optional numeric toolchain")
    c = next(
        c
        for c in compilers()
        if c.release == release
        and c.family == "float32"
        and c.arch == target.name
        and c.mode == "strip"
    )
    src = c.compile("return Left() > Right()")
    outcome = verify(src, reconstruct(src))
    assert outcome.status == "exact"
    assert outcome.compiler == str((directory(release, target) / "luac").resolve())
