"""A conservative policy learned from pairs of controlled compiler inputs."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from functools import cache
from importlib.resources import files
from itertools import chain
from typing import Any

from ..analysis import SSA
from ..chunk.prototype import Prototype
from .windows import Window, copied_values, windows


@dataclass(frozen=True, slots=True)
class Rule:
    bound: int = 0
    reverse: bool = False
    ordered: bool = False
    brackets: bool = False
    literal: bool = False
    direct: bool = False
    probe: str = ""
    contrast: str = ""
    definition: bool = False


@dataclass(frozen=True, slots=True)
class Evidence:
    """A recovery decision, in the original function's one-based native coordinates."""

    function: str
    first: int
    pc: int
    last: int
    signature: str
    probe: str
    contrast: str
    actions: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self) | {"actions": list(self.actions)}


@dataclass(frozen=True, slots=True)
class Match:
    span: Window
    rule: Rule
    excluded: bool = False

    def evidence(self, p: Prototype, path: str, actions: set[str] | None = None) -> Evidence:
        def original(pc: int) -> int:
            return (p.native_pcs[pc] if p.native_pcs else pc) + 1

        if actions is None:
            actions = set()
            if self.rule.bound:
                actions.add("retain-binding")
            if self.rule.reverse:
                actions.add("restore-comparison")
            if self.rule.ordered:
                actions.add("inline-global")
            if self.rule.brackets:
                actions.add("preserve-key")
            if self.rule.literal:
                actions.add("literal-operation")
            if self.rule.definition:
                actions.add("function-declaration")
            if self.rule.direct:
                actions.add("immutable-capture")
        last = original(self.span.last)
        if p.native_id is not None:
            # Luau's AUX belongs to its preceding opcode. The consumer
            # itself remains the anchor, including for nested functions.
            last = p.native_copies.get(last - 1, last - 1) + 1
        return Evidence(
            path,
            original(self.span.first),
            original(self.span.pc),
            last,
            self.span.key,
            self.rule.probe,
            self.rule.contrast,
            tuple(sorted(actions)),
        )


@cache
def policy() -> dict[str, Any]:
    """Load only the small decision index during normal source recovery."""
    row: dict[str, Any] = json.loads(files(__package__).joinpath("rules.json").read_bytes())
    if row.get("schema") != "luavibes.rules.v1":
        raise ValueError("unsupported compiler rules")
    return row


def matches(label: str, p: Prototype, ssa: SSA) -> Iterator[Match]:
    data = policy()
    record = data["profiles"].get(label)
    if record and (record["count"] or record["conflicts"]):
        entries = data["sets"][record["rules"]]
        excluded = data["excluded"][record["excluded"]]
        for span in chain(windows(p, ssa), copied_values(p, ssa)):
            if value := entries.get(span.key):
                yield Match(span, Rule(**value))
            elif pair := excluded.get(span.key):
                yield Match(span, Rule(probe=pair[0], contrast=pair[1]), excluded=True)


class Guidance:
    """Instructions may use the evidence only on the matched definition-use edge."""

    def __init__(self) -> None:
        self.sites: dict[int, Match] = {}
        self.retain: dict[tuple[int, int], int] = {}
        self.direct: set[int] = set()
        self.brackets: set[int] = set()
        self.literal: set[int] = set()
        self.reversed: set[int] = set()
        self.ordered: set[tuple[int, int]] = set()
        self.declarations: set[tuple[int, int]] = set()
        self.applied: dict[int, set[str]] = {}
        self.conflicts: list[Match] = []

    def add(self, match: Match) -> None:
        if match.excluded:
            self.conflicts.append(match)
            return
        w, r = match.span, match.rule
        self.sites[w.pc] = match
        for j in range(r.bound):
            self.retain[w.definitions[j], w.users[j]] = w.pc
        if r.direct:
            self.direct.add(w.pc)
        if r.definition:
            self.declarations.add((w.definitions[0], w.pc))
        if r.brackets:
            self.brackets.add(w.pc)
        if r.literal:
            self.literal.add(w.pc)
        if r.reverse:
            self.reversed.add(w.pc)
        if r.ordered:
            self.ordered.add((w.definitions[0], w.pc))

    def record(self, pc: int, action: str) -> None:
        self.applied.setdefault(pc, set()).add(action)

    def evidence(self, p: Prototype, path: str) -> Iterator[Evidence]:
        for pc, actions in sorted(self.applied.items()):
            yield self.sites[pc].evidence(p, path, actions)
