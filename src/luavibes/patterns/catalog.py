"""Query reproducible compiler observations without running a compiler."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from copy import deepcopy
from functools import cache
from importlib.resources import files
from typing import Any

from ..chunk.prototype import Chunk
from ..errors import LuaError
from .policy import policy
from .signatures import fingerprint, profile

Record = dict[str, Any]


@cache
def _catalog() -> Record:
    directory = files(__package__)
    data: Record = json.loads(directory.joinpath("catalog.json").read_bytes())
    if data.get("schema") != "luavibes.catalog.v1" or (
        hashlib.sha256(directory.joinpath("rules.json").read_bytes()).hexdigest()
        != data["rules_sha256"]
    ):
        raise LuaError("inconsistent compiler catalog and rules")
    return data


def _traces(wanted: set[str]) -> Record:
    # Only an explicit catalogue query needs the complete original programs.
    raw = files(__package__).joinpath("programs.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != _catalog()["programs_sha256"]:
        raise LuaError("inconsistent compiler program data")
    data = json.loads(raw)
    if data.get("schema") != "luavibes.programs.v1":
        raise LuaError("unsupported compiler program data")
    return {key: data["programs"][key] for key in sorted(wanted)}


def _series(label: str | None) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for name, build in _catalog()["producers"].items():
        if label is None or build["profile"] == label:
            groups[build["series"]].append(name)
    return groups


def examples(keys: set[str]) -> Record:
    return {k: dict(_catalog()["examples"][k]) for k in sorted(keys)}


def pattern_catalog(
    query: str = "", *, profile: str | None = None, include_programs: bool = False
) -> Record:
    """Browse profiles or compare a named probe, topic or dotted prefix across builds."""
    data = _catalog()
    profiles = policy()["profiles"]
    groups = _series(profile)
    if not groups:
        raise LuaError(f"unknown compiler profile {profile!r}, see --pattern-catalog")
    available = {k for series in groups for k in data["series"][series]}
    chosen = {
        k
        for k in available
        if not query or query in (k, data["examples"][k]["name"], data["examples"][k]["topic"])
    }
    if not chosen:
        chosen = {k for k in available if k.startswith(query + ".")}
    if not chosen:
        raise LuaError(f"no compiler probes for {query!r}")
    probes = examples(chosen)
    summary = {}
    for label, item in profiles.items():
        if profile is not None and profile != label:
            continue
        configurations = _series(label)
        summary[label] = dict(
            configurations=sum(map(len, configurations.values())),
            compilations=sum(
                len(chosen.intersection(data["series"][s])) * len(names)
                for s, names in configurations.items()
            ),
            rules=item["count"],
            conflicts=item["conflicts"],
        )
    out: Record = dict(
        schema="luavibes.pattern-catalog.v1",
        query=query,
        profile=profile,
        total=dict(data["counts"]),
        profiles=summary,
        topics=dict(sorted(Counter(p["topic"] for p in probes.values()).items())),
        probes=probes,
    )
    if not query and not include_programs:
        return out
    results = []
    wanted: set[str] = set()
    producers: Record = {}
    for series, builds in groups.items():
        programs = data["series"][series]
        selected = {k: sha for k, sha in programs.items() if k in chosen}
        if not selected:
            continue
        wanted.update(selected.values())
        producers.update((b, deepcopy(data["producers"][b])) for b in builds)
        results.append(dict(producers=builds, programs=selected))
    out.update(producers=producers, results=results, programs=_traces(wanted))
    return out


def program_matches(chunk: Chunk) -> Record:
    """Use whole-program equality only. Duplicate probe text is a single alternative."""
    label = profile(chunk)
    groups = _series(label)
    out: Record = dict(status="unobserved", alternatives=[], ambiguous=False)
    if not groups:
        return out | dict(status="unknown-profile")
    # The probe set has small, bounded programs. Avoid duplicating a large
    # user program in memory just to establish that it cannot be a probe.
    if sum(len(p.code) for _, p in chunk.main.walk()) > _catalog()["max_words"]:
        return out
    if chunk.length > 1024 * 1024:
        return out | dict(status="large-input")
    sha = fingerprint(chunk)
    out["fingerprint"] = sha
    sources: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    data = _catalog()
    same_build = False
    for series, builds in groups.items():
        found = set()
        for key, digest in data["series"][series].items():
            if sha == digest:
                text = data["examples"][key]["source"]
                sources[text]["probes"].add(key)
                sources[text]["producers"].update(builds)
                found.add(text)
        same_build |= len(found) > 1
    if sources:
        out.update(
            status="observed",
            ambiguous=len(sources) > 1,
            same_build_collision=same_build,
            alternatives=[
                dict(
                    source=src, probes=sorted(value["probes"]), producers=sorted(value["producers"])
                )
                for src, value in sorted(sources.items(), key=lambda pair: (len(pair[0]), pair[0]))
            ],
        )
    return out


def catalog_text(doc: Record) -> str:
    if not doc["query"]:
        count = sum(record["compilations"] for record in doc["profiles"].values())
        profiles = len(doc["profiles"])
        lines = [
            f"{count:,} reference compilations across {profiles} "
            + ("profile" if profiles == 1 else "profiles"),
            "Profile                   Builds  Compilations   Rules  Conflicts",
        ]
        for label, row in doc["profiles"].items():
            lines.append(
                f"{label:25} {row['configurations']:6} {row['compilations']:13} "
                f"{row['rules']:7} {row['conflicts']:10}"
            )
        lines.extend(
            [
                "",
                "Probe topics",
                "  " + "  ".join(doc["topics"]),
                "Use --pattern-catalog constant.sum or --pattern-catalog gt.calls to compare listings.",
                "Conflicting observations are excluded from source recovery.",
            ]
        )
        return "\n".join(lines)
    lines = ["Reference compiler examples. Identical programs can have several source forms."]
    by_probe: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for row in doc["results"]:
        for key, sha in row["programs"].items():
            by_probe[key][sha].extend(row["producers"])
    for k, probe in doc["probes"].items():
        lines.extend(["", k, "  " + probe["source"].replace("\n", "\n  ")])
        for sha, names in by_probe[k].items():
            groups = sorted({doc["producers"][name]["profile"] for name in names})
            lines.append(f"  {sha[:12]}   {', '.join(groups)}   ({len(names)} builds)")
            for path, p in doc["programs"][sha]["functions"]:
                lines.append(f"    {path}  " + "  |  ".join(p["listing"]))
    return "\n".join(lines)
