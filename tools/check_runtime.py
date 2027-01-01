#!/usr/bin/env python3
"""Compare Lua bytecode with recovered source in a disposable KVM guest.

This opt-in development tool is separate from LuaVibes' static CLI and verifier.
The only input to the host compiler is the repository's trusted guest init code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

from targets import ROOT, digest

sys.path.insert(0, str(ROOT / "src"))
from runtime_compare import (
    MAX_INVOCATIONS,
    SUBSTITUTES,
    CallbackSequence,
    Fixtures,
    Input,
    Invocation,
    KeyedTable,
    Pair,
    Returns,
    TableRef,
    compare,
    completed_steps,
    execute_pairs,
    failure_steps,
    fingerprint,
    outcome,
    packet,
    prepare,
    recompile,
    unencoded_result,
)
from runtime_coverage import line_report
from runtime_engines import HISTORICAL, PROFILES, engine_path, prepare_engines
from runtime_extract import Extractor
from runtime_inputs import suggest
from runtime_vm import DRIVER, INIT, KERNEL, MAX_BATCH, MAX_INPUT, Reply, prepare_vm

from luavibes import __version__, load
from luavibes.errors import LuaError

RUNTIME_ERRORS = (
    OSError,
    ValueError,
    OverflowError,
    RecursionError,
    LuaError,
    subprocess.SubprocessError,
)
MAX_VECTORS = 4096
MAX_CASE_BYTES = 64 * 1024 * 1024


def read_regular(path: Path, limit: int) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NOCTTY)
    with os.fdopen(fd, "rb") as f:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
            raise ValueError("expected a nonempty regular file within the size limit")
        data = f.read(limit + 1)
        if len(data) != info.st_size:
            raise ValueError("input size changed while reading")
        return data


def _object(fields: list[tuple[str, Any]]) -> Any:
    obj = dict(fields)
    if len(obj) != len(fields):
        raise ValueError("duplicate JSON key")
    if set(obj) == {"$input"}:
        kind = obj["$input"]
        choices = {t.name.lower().replace("_", "-"): t for t in Input}
        if not isinstance(kind, str) or kind not in choices:
            raise ValueError("unknown synthetic input")
        return choices[kind]
    if set(obj) == {"$bytes"}:
        if not isinstance(obj["$bytes"], str):
            raise ValueError("expected a hexadecimal byte string")
        return bytes.fromhex(obj["$bytes"])
    if set(obj) == {"$ref"}:
        ordinal = obj["$ref"]
        if type(ordinal) is not int or ordinal < 1:
            raise ValueError("expected a positive table reference")
        return TableRef(ordinal)
    if set(obj) == {"$table"}:
        entries = obj["$table"]
        if (
            not isinstance(entries, list)
            or len(entries) > 256
            or not all(
                isinstance(item, list)
                and len(item) == 2
                and isinstance(item[0], (str, bytes, int, bool, TableRef))
                for item in entries
            )
        ):
            raise ValueError(
                "expected up to 256 pairs of a scalar or table reference key and a value"
            )
        return KeyedTable(tuple((k, v) for k, v in entries))
    if set(obj) == {"$returns"}:
        values = obj["$returns"]
        if not isinstance(values, list) or len(values) > 64:
            raise ValueError("expected an array of up to 64 callback results")
        return Returns(tuple(values))
    if set(obj) == {"$sequence"}:
        steps = obj["$sequence"]
        if not isinstance(steps, list) or not 1 <= len(steps) <= 64:
            raise ValueError("expected 1 to 64 callback steps")
        if not all(isinstance(step, list) and len(step) <= 64 for step in steps):
            raise ValueError("expected an array of up to 64 results per callback step")
        return CallbackSequence(tuple(tuple(step) for step in steps))
    return obj


def _invocation(item: Any, number: int) -> Invocation:
    if not isinstance(item, dict) or set(item) - {
        "result",
        "path",
        "args",
        "from_call",
        "event",
        "argument",
        "input_table",
        "method",
    }:
        raise ValueError("invalid invocation fields")
    args = item.get("args")
    path = item.get("path", [])
    method = item.get("method", False)
    if not isinstance(args, list) or not isinstance(path, list):
        raise ValueError("invocation args and path must be arrays")
    if "input_table" in item:
        if (
            set(item) - {"args", "path", "input_table", "method"}
            or type(item["input_table"]) is not int
        ):
            raise ValueError("input_table selects a path in an input table")
        return Invocation(
            tuple(args), path=tuple(path), input_table=item["input_table"], method=method
        )
    if "event" in item:
        if "result" in item or "from_call" in item or type(item["event"]) is not int:
            raise ValueError("an event selects an argument instead of a return value")
        return Invocation(
            tuple(args), item.get("argument", 1), tuple(path), event=item["event"], method=method
        )
    if "argument" in item:
        raise ValueError("argument requires an event")
    call = Invocation(
        tuple(args), item.get("result", 1), tuple(path), item.get("from_call", 0), method=method
    )
    if call.from_call >= number:
        raise ValueError("from_call must name an earlier invocation")
    return call


def read_vectors(data: bytes) -> list[dict[str, Any]]:
    inputs = json.loads(data, object_pairs_hook=_object)
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= MAX_VECTORS:
        raise ValueError("expected 1 to 4096 input vectors")
    vectors = []
    for item in inputs:
        if isinstance(item, list):
            item = {"args": item}
        if not isinstance(item, dict) or set(item) - {
            "args",
            "captures",
            "calls",
            "invoke",
            "globals",
            "modules",
            "recorders",
            "extensions",
            "table_prototypes",
            "module_cache",
            "mock_results",
            "random_seed",
            "allow_global_writes",
        }:
            raise ValueError("expected a list or a vector with args and optional test settings")
        args = item.get("args")
        captures = item.get("captures", [])
        calls = item.get("calls", 1)
        if not isinstance(args, list) or not isinstance(captures, list):
            raise ValueError("args and captures must be arrays")
        if type(calls) is not int or not 1 <= calls <= 4:
            raise ValueError("calls must be an integer from 1 through 4")
        row = dict(args=args, captures=captures, calls=calls)
        if "allow_global_writes" in item:
            if type(item["allow_global_writes"]) is not bool:
                raise ValueError("allow_global_writes must be a Boolean")
            row["allow_global_writes"] = item["allow_global_writes"]
        prototypes = item.get("table_prototypes", False)
        cache = item.get("module_cache", False)
        if type(prototypes) is not bool or type(cache) is not bool:
            raise ValueError("table_prototypes and module_cache must be Booleans")
        if (
            prototypes
            or cache
            or any(k in item for k in ("globals", "modules", "recorders", "extensions"))
        ):
            values, modules = item.get("globals", {}), item.get("modules", {})
            recorders = item.get("recorders", {})
            if not isinstance(recorders, dict):
                raise ValueError("recorders must be an object")
            extensions = item.get("extensions", {})
            if not isinstance(extensions, dict):
                raise ValueError("extensions must be an object")
            if not isinstance(values, dict) or not isinstance(modules, dict):
                raise ValueError("globals and modules must be objects")
            row["fixtures"] = Fixtures(
                tuple(values.items()),
                tuple(modules.items()),
                tuple(recorders.items()),
                tuple(extensions.items()),
                table_prototypes=prototypes,
                module_cache=cache,
            )
        if "mock_results" in item:
            values = item["mock_results"]
            if not isinstance(values, list) or not 1 <= len(values) <= 64:
                raise ValueError("mock_results must be an array of 1 to 64 result tuples")
            if any(v is not None and (not isinstance(v, list) or len(v) > 64) for v in values):
                raise ValueError("each mock result must be null or an array of at most 64 values")
            row["mock_results"] = tuple(
                Returns(tuple(v)) if v is not None else None for v in values
            )
        if "random_seed" in item:
            seed = item["random_seed"]
            if type(seed) is not int or not 0 <= seed <= 65535:
                raise ValueError("random_seed must be an integer from 0 to 65535")
            row["random_seed"] = seed
        if "invoke" in item:
            steps = item["invoke"]
            if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_INVOCATIONS or calls != 1:
                raise ValueError(f"use 1 to {MAX_INVOCATIONS} invocations after a single test call")
            row["invoke"] = tuple(_invocation(step, j) for j, step in enumerate(steps, 1))
        vectors.append(row)
    return vectors


def assessment(
    samples: list[tuple[Reply, Reply]], *, invoke: tuple[Invocation, ...] = ()
) -> dict[str, Any]:
    """Keep the individual observations. Never turn a failed comparison into a pass."""
    if not samples:
        raise ValueError("no observations")
    left, right = zip(*samples, strict=True)
    verdicts = [compare(a, b) for a, b in samples]
    a, b = samples[0]
    grade = verdicts[0]
    reason = None
    if len(set(left)) != 1 or len(set(right)) != 1:
        grade = "inconclusive"
        reason = "unstable-observations"
    elif grade == "inconclusive":
        if outcome(a) == outcome(b) == "error":
            reason = "both-raised"
        elif "opaque" in (outcome(a), outcome(b)):
            reason = "unobserved-callback"
        else:
            reason = "incomplete-observation"
    elif grade == "behavior-mismatch":
        if {outcome(a), outcome(b)} & {
            "unavailable",
            "unsupported",
            "blocked",
            "timeout",
            "event-limit",
        }:
            reason = "different-completed-calls"
        elif outcome(a) == outcome(b) == "error":
            reason = "effects-before-error"
        elif "error" in (outcome(a), outcome(b)):
            reason = "one-sided-error"
        elif "opaque" in (outcome(a), outcome(b)):
            reason = "different-visible-fields"
        else:
            reason = "return-or-state"
    elif grade == "timeout":
        reason = "execution-limit"
    elif grade == "unsupported":
        if {outcome(a), outcome(b)} & {"output-limit", "event-limit"}:
            reason = "observation-limit"
        elif "unavailable" in (outcome(a), outcome(b)):
            reason = "unavailable-invocation"
        else:
            reason = (
                "blocked-dependency"
                if "blocked" in (outcome(a), outcome(b))
                else "unsupported-value"
            )

    def observations(side: tuple[Reply, ...]) -> list[dict[str, Any]]:
        values = []
        for r in side:
            item: dict[str, Any] = dict(
                status=outcome(r), exit_status=r.status, sha256=fingerprint(r)
            )
            steps = completed_steps(r)
            if outcome(r) == "unavailable":
                item["unavailable_call"] = len(steps) + 1
            elif (count := unencoded_result(r)) is not None:
                item["unencoded_result"] = dict(call=len(steps) + 1, count=count)
            elif failure_steps(r) is not None:
                item["failed_call"] = len(steps) + 1
            if steps:
                item["return_counts"] = [
                    int(m[1]) for step in steps if (m := re.match(rb"([0-9]{1,3}):", step))
                ]
            if outcome(r) == "error":
                item["error_kind"] = r.output[6:].partition(b"|")[0].decode("ascii", "replace")[:20]
            values.append(item)
        return values

    report: dict[str, Any] = dict(
        grade=grade, reason=reason, original=observations(left), reconstructed=observations(right)
    )
    if reason == "unstable-observations":
        # Diagnose raw observations only after grading. A hole in an input
        # table can affect the length operator even on a no-op invocation.
        originals, reconstructions = set(left), set(right)
        variants = originals | reconstructions
        lengths_only = (
            all(outcome(r) == "ok" for r in variants)
            and len({re.sub(rb"(\{[0-9]+)#[0-9]+:", rb"\1#:", r.output) for r in variants}) == 1
        )
        report["variation"] = dict(
            original_distinct=len(originals),
            reconstructed_distinct=len(reconstructions),
            shared_distinct=len(originals & reconstructions),
            equal_rounds=sum(a == b for a, b in samples),
            table_lengths_only=lengths_only,
        )
        if not lengths_only and (addresses := _address_text(variants, invoke)):
            report["variation"]["object_address_text_only"] = addresses
    return report


_EVENT = re.compile(
    rb"(?:p[0-9]+\.(?:read|write|call)|c[0-9]+|lookup|import|publish|print|module|random|prototype|cache|package):[0-9]{1,3}:"
)

_STRING_VALUE = re.compile(rb"(?<![A-Za-z0-9])s((?:[0-9a-f]{2})+)(?=[,=;|}]|$)")
_OBJECT_TEXT = re.compile(
    rb"(?<![A-Za-z0-9_])(table|function|thread|userdata|cdata): 0x[0-9a-fA-F]{6,16}(?![0-9a-fA-F])"
)


def _address_pattern(reply: Reply, invoke: tuple[Invocation, ...]) -> tuple[bytes, int, int]:
    """Represent address-like portions of string values by their first occurrence."""
    names: dict[bytes, int] = {}
    count = 0

    def replace_address(match: re.Match[bytes]) -> bytes:
        nonlocal count
        count += 1
        index = names.setdefault(match[0], len(names))
        return b"\x00" + match[1] + str(index).encode() + b"\x00"

    def strings(data: bytes, *, event_log: bool = False) -> bytes:
        def rewrite(m: re.Match[bytes]) -> bytes:
            raw = bytes.fromhex(m[1].decode("ascii"))
            if event_log:
                # The recorder serializes each complete event as a string.
                text = strings(raw)
            else:
                # Reserve NUL-delimited markers for this diagnostic.
                # Distinct addresses must stay distinct within a reply.
                text = _OBJECT_TEXT.sub(replace_address, raw.replace(b"\x00", b"\x00\x00"))
            return b"s" + text.hex().encode("ascii")

        return _STRING_VALUE.sub(rewrite, data)

    # Never interpret user result strings or argument strings as a log,
    # even when they happen to look like encoded callback records.
    retained = any(step.event is not None for step in invoke)
    steps = []
    for call, payload in enumerate(completed_steps(reply), 1):
        first = (call if invoke else 1) + 1
        fields = []
        for position, field in enumerate(payload.split(b"|")):
            log = not retained and position >= first and _event_rows(field) is not None
            fields.append(strings(field, event_log=log))
        steps.append(b"|".join(fields))
    return b";".join(steps), count, len(names)


def _address_text(variants: set[Reply], invoke: tuple[Invocation, ...]) -> dict[str, int] | None:
    """Explain address-like text without altering any recorded observation."""
    reference = None
    for reply in variants:
        if outcome(reply) != "ok":
            return None
        pattern = _address_pattern(reply, invoke)
        if not pattern[1] or (reference is not None and pattern != reference):
            return None
        reference = pattern
    if reference is None:
        return None
    return dict(occurrences=reference[1], distinct=reference[2])


def _event_rows(field: bytes) -> list[bytes] | None:
    count, sep, packed = field.partition(b":")
    if not sep or not count.isdigit() or len(count) > 3 or not 1 <= int(count) <= 256:
        return None
    entries = packed.split(b",", 256)
    if len(entries) != int(count):
        return None
    for entry in entries:
        if len(entry) % 2 != 1 or not re.fullmatch(rb"s[0-9a-f]+", entry):
            return None
        if not _EVENT.match(bytes.fromhex(entry[1:65].decode("ascii"))):
            return None
    return entries


def _event_order(
    pairs: tuple[tuple[Reply, Reply], ...], invoke: tuple[Invocation, ...]
) -> list[dict[str, int]]:
    """Explain permutations after grading. Never reorder the recorded observations."""
    # Event-targeted invocations retain variable numbers of argument
    # rows. Avoid confusing an arbitrary retained string with the log.
    if any(step.event is not None for step in invoke):
        return []
    replies = {r for pair in pairs for r in pair}
    if len(replies) < 2 or any(outcome(r) != "ok" for r in replies):
        return []
    runs = [completed_steps(r) for r in replies]
    if any(len(run) != len(runs[0]) for run in runs):
        return []
    changes = []
    for call, steps in enumerate(zip(*runs, strict=True), 1):
        rows = [step.split(b"|") for step in steps]
        if any(len(row) != len(rows[0]) for row in rows):
            return []
        # The result, any earlier result tuples and the arguments
        # precede the events. The remaining groups are tables, event
        # records, and writes. Only the event records can have this form.
        start = (call if invoke else 1) + 1
        different = [i for i, group in enumerate(zip(*rows, strict=True)) if len(set(group)) > 1]
        if not different:
            continue
        if len(different) != 1 or different[0] < start:
            return []
        streams = []
        for row in rows:
            events = _event_rows(row[different[0]])
            if events is None:
                return []
            streams.append(events)
        original = Counter(streams[0])
        if any(Counter(stream) != original for stream in streams[1:]):
            return []
        moved = sum(len(set(items)) > 1 for items in zip(*streams, strict=True))
        changes.append(dict(call=call, events=len(streams[0]), changed_positions=moved))
    return changes


def check_transport(profile: str) -> None:
    """Use a negative control for return arity, a side-effect trap and a loop budget."""

    def code(text: bytes) -> bytes:
        return packet("S", b"return function() " + text + b" end", [])

    nil = code(b"return nil")
    deny = code(b"return os.time()")
    spin = code(b"while true do end")
    rows = execute_pairs(profile, [(nil, nil), (nil, code(b"return")), (deny, deny), (spin, spin)])
    if [compare(*row) for row in rows] != [
        "behavior-match",
        "behavior-mismatch",
        "unsupported",
        "timeout",
    ] or any(outcome(s) != "blocked" for s in rows[2]):
        raise ValueError("guest self-test did not match expected observations")


def evaluate(
    pair: Pair,
    vectors: list[dict[str, Any]],
    *,
    samples: int = 3,
    libraries: bool = False,
    substitutes: str | None = None,
) -> dict[str, Any]:
    if not 2 <= samples <= 8:
        raise ValueError("samples must be between 2 and 8")
    if not 1 <= len(vectors) <= MAX_VECTORS:
        raise ValueError("invalid number of input vectors")
    batch = []
    size = 0
    for row in vectors:
        item = pair.packets(
            row["args"],
            captures=row["captures"],
            repeats=row["calls"],
            libraries=libraries,
            substitutes=substitutes,
            invoke=row.get("invoke", ()),
            fixtures=row.get("fixtures"),
            mock_results=row.get("mock_results", ()),
            random_seed=row.get("random_seed"),
            allow_global_writes=row.get("allow_global_writes", False),
        )
        size += sum(map(len, item))
        if size > MAX_CASE_BYTES:
            raise ValueError("test plan too large, divide it into smaller plans")
        batch.append(item)
    check_transport(pair.profile)
    # Run rounds in separate VMs. Alternate the sides to detect state and order dependence.
    # Discard the raw replies of each block before reading the next. A short
    # program can generate much more output than its input plan occupies.
    results = []
    width = MAX_BATCH // 2
    for start in range(0, len(batch), width):
        block = batch[start : start + width]
        rounds = []
        for i in range(samples):
            if i % 2:
                result = execute_pairs(pair.profile, [(b, a) for a, b in block])
                rounds.append([(a, b) for b, a in result])
            else:
                rounds.append(execute_pairs(pair.profile, block))
        for index, pairs in enumerate(zip(*rounds, strict=True), start):
            invoke = vectors[index].get("invoke", ())
            record = dict(index=index, **assessment(list(pairs), invoke=invoke))
            if record["reason"] in ("return-or-state", "unstable-observations"):
                if changes := _event_order(pairs, invoke):
                    record["event_order_only"] = changes
            if vectors[index].get("allow_global_writes"):
                record["allow_global_writes"] = True
            if follow := vectors[index].get("invoke"):
                record["invocations"] = len(follow)
                methods = [i for i, call in enumerate(follow, 1) if call.method]
                if methods:
                    record["method_invocations"] = methods
            if fixtures := vectors[index].get("fixtures"):
                record["fixtures"] = dict(
                    globals=len(fixtures.globals), modules=len(fixtures.modules)
                )
                if fixtures.recorders:
                    record["fixtures"]["recorders"] = [name for name, _ in fixtures.recorders]
                if fixtures.extensions:
                    record["fixtures"]["extensions"] = [name for name, _ in fixtures.extensions]
                if fixtures.table_prototypes:
                    record["fixtures"]["table_prototypes"] = True
                if fixtures.module_cache:
                    record["fixtures"]["module_cache"] = True
            if sequence := vectors[index].get("mock_results"):
                record["mock_results"] = len(sequence)
            if "random_seed" in vectors[index]:
                record["random_seed"] = vectors[index]["random_seed"]
            results.append(record)
    totals = Counter(r["grade"] for r in results)
    grade = (
        "behavior-mismatch"
        if totals["behavior-mismatch"]
        else "behavior-match"
        if totals["behavior-match"] == len(results)
        else results[0]["grade"]
        if len(totals) == 1
        else "inconclusive"
    )
    return dict(
        grade=grade,
        counts=dict(totals),
        vectors=results,
        rounds=samples,
        libraries=libraries,
        substitutes=substitutes,
        module=pair.module,
        profile=pair.profile,
        synthetic_captures=pair.capture_count,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    setup = sub.add_parser("prepare", help="build the guest from pinned inputs")
    setup.add_argument("profiles", nargs="+", choices=PROFILES)
    setup.add_argument(
        "--fetch",
        action="store_true",
        help="allow downloading the pinned kernel, toolchain and interpreter sources",
    )
    test = sub.add_parser("self-test", help="check guest behavior with synthetic controls")
    test.add_argument("profiles", nargs="+", choices=PROFILES)
    plan = sub.add_parser("suggest", help="write sample JSON inputs without running the program")
    run = sub.add_parser("run", help="run one explicitly selected function or module")
    for command in (plan, run):
        command.add_argument("chunk", type=Path)
        target = command.add_mutually_exclusive_group(required=True)
        target.add_argument("-f", "--function", help="nested path, for example main.0")
        target.add_argument("--module", action="store_true", help="select the top-level chunk")
    plan.add_argument(
        "--count", type=int, default=4, help="maximum number of distinct rows (1 to 16)"
    )
    plan.add_argument(
        "--invoke-return",
        action="store_true",
        help="include arguments for a directly returned closure",
    )
    run.add_argument("--inputs", required=True, type=Path, help="JSON list of argument vectors")
    run.add_argument(
        "--libraries", action="store_true", help="offer the guest's limited computational libraries"
    )
    run.add_argument(
        "--allow-global-writes",
        action="store_true",
        help="record assignments in each private guest environment without resolving missing globals",
    )
    run.add_argument(
        "--substitutes",
        choices=SUBSTITUTES,
        help="replace unresolved dependencies with inert recorders and choose their synthetic result",
    )
    run.add_argument("--samples", type=int, default=3, metavar="N")
    run.add_argument(
        "--line-events",
        action="store_true",
        help="annotate disassembly with position events from a separately validated replay",
    )
    run.add_argument(
        "--dump-replay",
        action="store_true",
        help="also compare the recovered program after a guest dump and reload",
    )
    run.add_argument(
        "--dump-writer",
        choices=sorted(HISTORICAL),
        help="select a compatible historical writer and enable --dump-replay",
    )
    run.add_argument("--infer-names", action="store_true")
    run.add_argument(
        "--capture-layout",
        action="store_true",
        help="recreate the selected function's parent slots before comparison",
    )
    tables = run.add_mutually_exclusive_group()
    tables.add_argument(
        "--jit-live-tables",
        action="store_true",
        help="target loaded LuaJIT iteration order and sparse lists (padding needs --libraries)",
    )
    tables.add_argument(
        "--compare-live-tables",
        action="store_true",
        help="also compare the LuaJIT rendering that targets loaded table layout",
    )
    run.add_argument("--no-patterns", action="store_true")
    args = ap.parse_args()
    try:
        if args.command == "prepare":
            with redirect_stdout(sys.stderr):
                prepare_vm(offline=not args.fetch)
                prepare_engines(args.profiles, offline=not args.fetch)
            print(
                json.dumps(
                    {"kernel": digest(KERNEL), "init": digest(INIT), "profiles": args.profiles}
                )
            )
            return 0
        if args.command == "self-test":
            for profile in args.profiles:
                check_transport(profile)
            print(json.dumps({"passed": args.profiles}))
            return 0
        if args.command == "suggest":
            path = "main" if args.module else args.function
            selection = Extractor(read_regular(args.chunk, MAX_INPUT))
            pair = prepare(selection, path, module=args.module, allow_captures=True)
            rows = suggest(
                selection.chunk, path, count=args.count, invoke_return=args.invoke_return
            )
            rendered = json.dumps(rows, ensure_ascii=True, indent=2)
            # Check both the JSON grammar and the packet limits used by run.
            for row in read_vectors(rendered.encode("ascii")):
                pair.packets(row["args"], captures=row["captures"], invoke=row.get("invoke", ()))
            print(rendered)
            return 0
        inputs = read_regular(args.inputs, MAX_INPUT)
        vectors = read_vectors(inputs)
        if args.allow_global_writes:
            for vector in vectors:
                vector["allow_global_writes"] = True
        raw = read_regular(args.chunk, MAX_INPUT)
        path = "main" if args.module else args.function
        chunk = load(raw)
        if args.compare_live_tables and not chunk.is_jit:
            raise ValueError("--compare-live-tables requires a LuaJIT dump")
        pair = prepare(
            raw,
            path,
            module=args.module,
            allow_captures=any(v["captures"] for v in vectors),
            infer_names=args.infer_names,
            use_patterns=not args.no_patterns,
            jit_live_tables=args.jit_live_tables,
            capture_layout=args.capture_layout,
        )
        result = evaluate(
            pair,
            vectors,
            samples=args.samples,
            libraries=args.libraries,
            substitutes=args.substitutes,
        )

        if args.jit_live_tables:
            result["jit_live_tables"] = pair.jit_live_tables
        if pair.capture_layout:
            result["capture_layout"] = True
        result.update(
            schema="luavibes.runtime.v1",
            version=__version__,
            function=path,
            chunk_sha256=chunk.sha256,
            source_sha256=hashlib.sha256(pair.source).hexdigest(),
            original_sha256=hashlib.sha256(pair.original).hexdigest(),
            inputs_sha256=hashlib.sha256(inputs).hexdigest(),
            guest=dict(
                transport="qemu-kvm",
                kernel=digest(KERNEL),
                init=digest(INIT),
                engine=digest(engine_path(pair.profile)),
                driver=digest(DRIVER),
            ),
        )
        failed: dict[str, str] = {}
        if args.compare_live_tables:
            try:
                alternate = prepare(
                    raw,
                    path,
                    module=args.module,
                    allow_captures=any(v["captures"] for v in vectors),
                    infer_names=args.infer_names,
                    use_patterns=not args.no_patterns,
                    jit_live_tables=True,
                    capture_layout=args.capture_layout,
                )
                if alternate.original != pair.original or alternate.profile != pair.profile:
                    raise ValueError("live rendering selected different bytecode")
                distinct = alternate.source != pair.source
                live = dict(
                    source_sha256=hashlib.sha256(alternate.source).hexdigest(),
                    distinct=distinct,
                    jit_live_tables=alternate.jit_live_tables,
                )
                if distinct:
                    live.update(
                        evaluate(
                            alternate,
                            vectors,
                            samples=args.samples,
                            libraries=args.libraries,
                            substitutes=args.substitutes,
                        )
                    )
                result["live_tables"] = live
            except RUNTIME_ERRORS as exc:
                failed["live_tables"] = type(exc).__name__
                print(f"check_runtime: live_tables: {exc}", file=sys.stderr)
        if args.dump_replay or args.dump_writer:
            try:
                compiled = recompile(pair, args.dump_writer)
                replay = evaluate(
                    compiled,
                    vectors,
                    samples=args.samples,
                    libraries=args.libraries,
                    substitutes=args.substitutes,
                )
                replay.update(
                    writer=args.dump_writer or pair.profile,
                    writer_sha256=digest(engine_path(args.dump_writer or pair.profile)),
                    dump_sha256=hashlib.sha256(compiled.source).hexdigest(),
                )
                result["dump_replay"] = replay
            except RUNTIME_ERRORS as exc:
                failed["dump_replay"] = type(exc).__name__
                print(f"check_runtime: dump_replay: {exc}", file=sys.stderr)
        if args.line_events:
            try:
                result["line_events"] = line_report(
                    chunk,
                    path,
                    pair,
                    vectors,
                    result,
                    infer_names=args.infer_names,
                    use_patterns=not args.no_patterns,
                )
            except RUNTIME_ERRORS as exc:
                failed["line_events"] = type(exc).__name__
                print(f"check_runtime: line_events: {exc}", file=sys.stderr)
        if failed:
            result["incomplete_checks"] = failed
        print(json.dumps(result, ensure_ascii=True, sort_keys=True, indent=2))
        grades = {result["grade"]}
        if "dump_replay" in result:
            grades.add(result["dump_replay"]["grade"])
        if result.get("live_tables", {}).get("distinct"):
            grades.add(result["live_tables"]["grade"])
        if "behavior-mismatch" in grades:
            return 1
        return 0 if not failed and grades == {"behavior-match"} else 2
    except RUNTIME_ERRORS as exc:
        print(f"check_runtime: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
