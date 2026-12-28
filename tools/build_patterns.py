#!/usr/bin/env python3
"""Mine paired text examples using the verified offline reference compilers."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pattern_compilers import Compiler, compilers
from pattern_probes import Probe
from targets import ROOT

from luavibes import Chunk, listing
from luavibes.analysis import analyze
from luavibes.inspection.native import native
from luavibes.jit.lower import IR_TABLE as jit_table
from luavibes.jit.lower import lower as lower_jit
from luavibes.luau.lower import IR_TABLE as luau_table
from luavibes.luau.lower import lower as lower_luau
from luavibes.opcodes.tables import BINARY, COMPARE, STACK_COMPARE, UNARY
from luavibes.patterns.features import features
from luavibes.patterns.policy import Rule
from luavibes.patterns.signatures import decoded, fingerprint, profile
from luavibes.patterns.windows import copied_values, windows
from luavibes.stack.lower import IR_TABLE as stack_table
from luavibes.stack.lower import lower as lower_stack

DEST = ROOT / "src/luavibes/patterns"
Record = dict[str, Any]
Action = Rule


@dataclass(slots=True)
class Run:
    name: str
    producer: Record
    programs: dict[str, str]
    traces: dict[str, Record]
    examples: dict[str, Record]
    votes: dict[str, list[tuple[Action, str, str]]]
    signals: dict[str, tuple[str, str, str]]


# Match an observation only if the pair really collides, or the second
# program genuinely lacks the distinguishing operand signature.
CONTROLS = (
    ("precision", "precision.boundary", "precision.next", "rounded-float", True),
    ("literal", "constant.literal", "constant.product", "fold", True),
    ("literal", "constant.other", "constant.other-sum", "fold", True),
    ("key", "constructor.field", "constructor.key", "field", True),
    ("key", "constructor.field", "constructor.key", "dotted", False),
    ("key", "constructor.key", "constructor.field", "indexed", False),
    ("negative", "immediate.subtract", "immediate.negative", "add-negative", True),
    ("immediate", "immediate.subtract", "immediate.negative", "subtraction", False),
    ("immediate", "immediate.negative", "immediate.subtract", "addition", False),
    ("immediate", "immediate.sub-zero", "immediate.add-zero", "subtraction", False),
    ("immediate", "immediate.add-zero", "immediate.sub-zero", "addition", False),
    ("immediate", "limit.shr.0", "limit.shl.0", "right-shift", False),
    ("immediate", "immediate.commute", "immediate.add", "flipped-add", False),
    ("immediate", "shift.left", "shift.negative", "left-shift", False),
    ("immediate", "shift.negative", "shift.left", "right-shift", False),
    ("immediate", "shift.flipped", "shift.left", "left-literal", False),
    ("immediate", "limit.shl.0", "limit.shr.0", "left-shift", False),
    ("tail", "idiom.tail", "call.adjust", "tail", False),
    ("tail", "idiom.args", "idiom.args-fixed", "tail", False),
    ("call", "idiom.open-forward", "idiom.one-forward", "open-call", False),
    ("call", "idiom.one-forward", "idiom.open-forward", "one-call", False),
    ("call", "luau.feedback-fixed", "luau.feedback-open", "one-call", False),
    ("call", "call.adjust", "idiom.tail", "one-call", False),
    ("call", "idiom.pair", "idiom.last", "open-call", False),
    ("arguments", "vararg.all", "vararg.fixed", "open-arguments", False),
    ("arguments", "vararg.fixed", "vararg.all", "one-argument", False),
    ("builtin", "idiom.math", "idiom.tail", "builtin", False),
    ("builtin", "luau.builtin", "idiom.tail", "builtin", False),
    ("builtin", "luau.binary-builtin", "idiom.tail", "builtin", False),
    ("builtin", "luau.ternary-builtin", "idiom.tail", "builtin", False),
    ("builtin", "luau.vararg-builtin", "idiom.tail", "builtin", False),
)
OBSERVE = {name for _, a, b, _, _ in CONTROLS for name in (a, b)}


def training(c: Chunk, example: Probe) -> tuple[str, Action] | None:
    """Infer which inputs the source materialized, and which test the compiler reversed."""
    if example.bound is None or c.inspection_only:
        return None
    table = None
    if c.is_stack:
        c, table = lower_stack(c), stack_table
    elif c.is_jit:
        c, table = lower_jit(c), jit_table
    elif c.is_luau:
        c, table = lower_luau(c), luau_table
    ssa = analyze(c.main, c.version, table, header=c.header)
    # A complex operand can itself have matching subexpressions.
    # Label only the consumer representing the operation under study.
    operator = example.operator
    if operator == "function":
        consumers = {"SETGLOBAL", "SETTABUP"}
    elif operator == "invoke":
        consumers = {"MOVE"}
    elif operator == "":
        consumers = {"RETURN"}
    elif operator in (".", "[]"):
        consumers = {"GETTABLE"}
    elif example.topic == "unary":
        consumers = set(UNARY)
    elif operator in BINARY.values():
        consumers = set(BINARY)
    else:
        consumers = set(COMPARE) | set(STACK_COMPARE)
    anchors = [i.pc for i in ssa.cfg.code if i.semantic in consumers]
    if not anchors:
        return None
    w = next((v for v in windows(c.main, ssa) if v.pc == anchors[-1]), None)
    if w is None and not operator:
        # Skip the compiler's implicit empty return after the explicit one.
        w = next((v for v in windows(c.main, ssa) if v.pc in anchors), None)
    if w is None:
        return None
    op = ssa.cfg.code[w.pc]
    # Only source expressions with two ordered producers can demonstrate
    # reversal. Never derive a complement such as not (a < b) -> a >= b.
    reverse = (
        w.reversed
        and example.bound == 0
        and op.semantic in COMPARE
        and (COMPARE[op.semantic], example.operator) in (("<", ">"), ("<=", ">="))
    )
    # If propagation removed a constant local, only the surviving prefix
    # can be accounted for. A dead variable has no binding to reconstruct.
    bound = min(example.bound, len(w.registers))
    # A true global lookup is read before the second effect. Do not give
    # the same permission to a deferred read of an upvalue or local.
    ordered = (
        bound == 0
        and len(w.registers) == 2
        and (not w.reversed or reverse)
        and ssa.cfg.code[w.definitions[0]].name in ("GETGLOBAL", "GETTABUP")
        and ssa.cfg.code[w.definitions[1]].name in ("GETGLOBAL", "GETTABUP", "CALL")
        and (example.operator != "[]" or op.semantic == "GETTABLE")
    )
    brackets = example.operator == "[]" and example.name == "constructor.key"
    literal = example.topic == "literal-arithmetic" and bound == 0
    return w.key, Rule(
        bound=bound,
        reverse=reverse,
        ordered=ordered,
        brackets=brackets,
        literal=literal,
        definition=operator == "function" and bound == 0,
    )


def _trace(c: Chunk) -> Record:
    """Preserve the words as well as the native mnemonic and operand spelling."""
    doc = decoded(c)
    for (path, data), f in zip(doc["functions"], listing(c)["functions"], strict=True):
        if f["path"] != path:
            raise ValueError("inconsistent function order")
        data["listing"] = [f"{r['name']} {r['operands']}".rstrip() for r in f["instructions"]]
    return doc


def _case(p: Probe) -> str:
    # Some language generations use the same probe name with different
    # grammar. Give each source its own stable key.
    h = hashlib.sha256(p.source.encode()).hexdigest()
    return f"{p.name}@{h[:10]}"


def mine(compiler: Compiler) -> Run:
    run = Run(compiler.name, compiler.provenance(), {}, {}, {}, {}, {})
    observed: dict[str, set[str]] = {}
    copy_pairs = {"capture.read": "capture.write", "idiom.copy": "idiom.closure"}
    copies: dict[str, set[str]] = {}
    by_name = {}
    proposals: list[tuple[Probe, str, Action]] = []
    for example in compiler.examples():
        try:
            if example.name in by_name:
                raise ValueError("duplicate probe")
            c = compiler.compile(example.source)
            if run.producer.setdefault("profile", profile(c)) != profile(c):
                raise ValueError("producer changed wire profile")
            key = _case(example)
            by_name[example.name] = key
            run.examples[key] = asdict(example)
            sha = fingerprint(c)
            run.programs[key] = sha
            if sha not in run.traces:
                run.traces[sha] = _trace(c)
            if (
                c.is_luau
                and not c.inspection_only
                and (example.name in copy_pairs or example.name in copy_pairs.values())
            ):
                lowered = lower_luau(c)
                copies[example.name] = {
                    w.key
                    for _, p in lowered.main.walk()
                    for w in copied_values(
                        p, analyze(p, lowered.version, luau_table, header=lowered.header)
                    )
                }
            if example.name in OBSERVE:
                functions = dict(c.main.walk())
                observed[example.name] = {
                    feature
                    for fn in native(c)["functions"]
                    for _, _, _, feature in features(c, functions[fn["path"]], fn["instructions"])
                }
            if vote := training(c, example):
                proposals.append((example, *vote))
        except Exception as exc:
            raise ValueError(f"{compiler.name} {example.name}: {exc}") from exc
    for positive, negative in copy_pairs.items():
        for sig in sorted(copies.get(positive, set()) - copies.get(negative, set())):
            run.votes.setdefault(sig, []).append(
                (Rule(direct=True), by_name[positive], by_name[negative])
            )
    for kind, source, contrast, tag, collision in CONTROLS:
        if source not in observed or contrast not in observed:
            continue
        a, b = by_name[source], by_name[contrast]
        if (run.programs[a] == run.programs[b]) != collision:
            continue
        for sig in sorted(observed[source]):
            if sig.startswith(kind + "/") and (sig in observed[contrast]) == collision:
                run.signals.setdefault(sig, (tag, a, b))
    for example, signature, action in proposals:
        key = by_name[example.name]
        prefix, _, choice = example.name.rpartition(".")
        others = {"call": ("adjust", "save"), "constructor": ("field", "key")}.get(
            prefix, ("direct", "first", "both", "converse")
        )
        # Keep even a negative vote. If different allocations yield the
        # same signature, the signature cannot be used to choose between them.
        other = next(
            (
                by_name[prefix + "." + x]
                for x in others
                if x != choice
                and prefix + "." + x in by_name
                and run.programs[by_name[prefix + "." + x]] != run.programs[key]
            ),
            "",
        )
        run.votes.setdefault(signature, []).append((action, key, other))
    return run


def _lines(data: Record) -> bytes:
    """One stable, compact line per top-level record for reviewable Git diffs."""

    def dump(row: object) -> str:
        return json.dumps(
            row, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")
        )

    rows = []
    for field, value in sorted(data.items()):
        if isinstance(value, dict):
            items = [f"    {dump(k)}: {dump(v)}" for k, v in sorted(value.items())]
            rows.append(f"  {dump(field)}: {{\n" + ",\n".join(items) + "\n  }")
        else:
            rows.append(f"  {dump(field)}: {dump(value)}")
    return ("{\n" + ",\n".join(rows) + "\n}\n").encode("ascii")


def _intern(values: dict[str, Any], value: Any) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"))
    key = hashlib.sha256(data.encode()).hexdigest()[:16]
    if values.setdefault(key, value) != value:
        raise ValueError("index key collision")
    return key


def combine(runs: Iterator[Run]) -> tuple[bytes, bytes, bytes, Record]:
    profiles: Record = {}
    ballots: dict[str, dict[str, list[tuple[Action, str, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    signals: dict[str, dict[str, tuple[str, str, str]]] = defaultdict(dict)
    producers: Record = {}
    series: Record = {}
    traces: Record = {}
    examples: Record = {}
    observations = 0
    for n, run in enumerate(runs, 1):
        if n % 25 == 0:
            print(n, "configurations compiled", flush=True)
        if run.name in producers:
            raise ValueError("duplicate producer")
        for k, v in run.examples.items():
            if examples.setdefault(k, v) != v:
                raise ValueError("probe key collision")
        for sha, trace in run.traces.items():
            if traces.setdefault(sha, trace) != trace:
                raise ValueError(f"inconsistent native listing for program {sha}")
        observations += len(run.programs)
        producers[run.name] = run.producer | {"series": _intern(series, run.programs)}
        for sig, signal in run.signals.items():
            target = signals[run.producer["profile"]]
            if target.setdefault(sig, signal)[0] != signal[0]:
                raise ValueError(f"contradictory observation {sig}")
        for signature, votes in run.votes.items():
            ballots[run.producer["profile"]][signature].extend(votes)
    rejected: Record = {}
    sets: Record = {}
    for label in sorted({x["profile"] for x in producers.values()}):
        rules: Record = {}
        conflicts: Record = {}
        for key, votes in sorted(ballots[label].items()):
            actions = {a for a, _, _ in votes}
            if len(actions) != 1:
                # Keep a concrete counterexample pair for inspection.
                # Disagreements are never executable recovery rules.
                first, probe, _ = votes[0]
                other = next(positive for action, positive, _ in votes if action != first)
                conflicts[key] = [probe, other]
                continue
            action = actions.pop()
            proof = sorted({(positive, negative) for _, positive, negative in votes if negative})
            if action == Rule() or not proof:
                continue
            rules[key] = {k: v for k, v in asdict(action).items() if v}
            rules[key].update(probe=proof[0][0], contrast=proof[0][1])
        profiles[label] = dict(
            rules=_intern(sets, rules),
            count=len(rules),
            conflicts=len(conflicts),
            excluded=_intern(rejected, conflicts),
        )
    policy = _lines(
        dict(
            schema="luavibes.rules.v1",
            profiles=profiles,
            sets=sets,
            signals=dict(signals),
            excluded=rejected,
        )
    )
    info = dict(
        profiles=len(profiles),
        producers=len(producers),
        examples=len(examples),
        compilations=observations,
        programs=len(traces),
        series=len(series),
        observations=sum(len(group) for group in signals.values()),
        rules=sum(x["count"] for x in profiles.values()),
        abstentions=sum(x["conflicts"] for x in profiles.values()),
    )
    programs = _lines(dict(schema="luavibes.programs.v1", programs=traces))
    catalogue = _lines(
        dict(
            schema="luavibes.catalog.v1",
            counts=info,
            max_words=max(
                sum(len(f["listing"]) for _, f in t["functions"]) for t in traces.values()
            ),
            producers=producers,
            examples=examples,
            series=series,
            programs_sha256=hashlib.sha256(programs).hexdigest(),
            rules_sha256=hashlib.sha256(policy).hexdigest(),
        )
    )
    return catalogue, programs, policy, info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="compare both resources without writing"
    )
    parser.add_argument("--directory", type=Path, default=DEST)
    parser.add_argument("-j", "--jobs", type=int, default=5)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("jobs must be positive")
    with concurrent.futures.ProcessPoolExecutor(args.jobs) as pool:
        data, programs, policy, info = combine(pool.map(mine, compilers()))
    if not args.check:
        args.directory.mkdir(parents=True, exist_ok=True)
    for name, content in (
        ("catalog.json", data),
        ("programs.json", programs),
        ("rules.json", policy),
    ):
        path = args.directory / name
        if args.check:
            if not path.is_file() or path.read_bytes() != content:
                raise SystemExit(f"stale compiler evidence in {path}")
        else:
            path.write_bytes(content)
        print(name, hashlib.sha256(content).hexdigest(), len(content), "bytes")
    print(json.dumps(info, sort_keys=True))


if __name__ == "__main__":
    main()
