"""Relate replayed debug line events to the *original* dump and source map.

A line event is a lower bound on execution, not a record of every CPU or VM
instruction. A VM may combine tests with the jump immediately after them.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator
from typing import Any

from runtime_compare import Pair, fingerprint, packet
from runtime_lines import with_pc_lines
from runtime_vm import MAX_BATCH, MAX_INPUT, Reply, run_guest

from luavibes import listing, reconstruct
from luavibes.chunk import Chunk
from luavibes.inspection.selection import resolve


def events(reply: Reply, words: int) -> tuple[list[int], Reply]:
    if reply.status:
        return [], reply
    prefix, sep, rest = reply.output.partition(b"|")
    numbers, tail, output = rest.partition(b"|")
    if prefix != b"pc" or not sep or not tail or not re.fullmatch(rb"[0-9,]*", numbers):
        raise ValueError("malformed guest line events")
    tokens = numbers.split(b",") if numbers else []
    if any(not 1 <= len(t) <= 8 for t in tokens) or len(tokens) > words:
        raise ValueError("invalid PC list")
    pcs = [int(t) for t in tokens]
    if pcs != sorted(set(pcs)) or (pcs and not 1 <= pcs[0] <= pcs[-1] <= words):
        raise ValueError("line events outside selected frame")
    return pcs, Reply(0, output)


def line_report(
    chunk: Chunk,
    path: str,
    pair: Pair,
    vectors: list[dict[str, Any]],
    result: dict[str, Any],
    *,
    infer_names: bool = False,
    use_patterns: bool = True,
) -> dict[str, Any]:
    target, fn = resolve(chunk, path)
    code = listing(chunk, function=target, children=False)["functions"][0]["instructions"]
    if len(code) != len(fn.code) or len(code) > 32768:
        raise ValueError("selected frame exceeds line-event limit")
    marked = with_pc_lines(pair.original)
    rec = reconstruct(
        chunk,
        function=None if pair.module else target,
        infer_names=infer_names,
        use_patterns=use_patterns,
        strict=not pair.jit_live_tables,
        jit_live_tables=pair.jit_live_tables,
    )
    if rec.source_map is None or (rec.source + "\n").encode() != pair.source:
        raise ValueError("inconsistent source for line recording")
    anchors: dict[int, list[int]] = {}
    for line in rec.source_map["lines"]:
        if line["function"] == target and line["pc"] is not None:
            anchors.setdefault(line["pc"], []).append(line["generated_line"])

    def replies() -> Iterator[Reply]:
        batch: list[bytes] = []
        size = 0
        for item in vectors:
            data = packet(
                "M" if pair.module else "B",
                marked,
                item["args"],
                captures=item["captures"],
                repeats=item["calls"],
                libraries=result["libraries"],
                substitutes=result.get("substitutes"),
                invoke=item.get("invoke", ()),
                wide=pair.capture_table,
            )
            data = (b"N" if pair.module else b"I") + data[1:]
            if len(batch) >= MAX_BATCH or size + len(data) > MAX_INPUT:
                yield from run_guest(pair.profile, batch)
                batch = []
                size = 0
            batch.append(data)
            size += len(data)
        if batch:
            yield from run_guest(pair.profile, batch)

    observed: set[int] = set()
    trials = []
    for r, baseline in zip(replies(), result["vectors"], strict=True):
        hits, regular = events(r, len(code))
        # Do not include a trace when the instrumented result differs
        # from even one of the unmodified original executions.
        accepted = bool(baseline["original"]) and all(
            v["status"] == "ok" and v["sha256"] == fingerprint(regular)
            for v in baseline["original"]
        )
        if accepted:
            observed.update(hits)
        trials.append(
            dict(index=baseline["index"], accepted=accepted, pcs=hits if accepted else [])
        )
    details = []
    for op in code:
        pc = op["pc"]
        details.append(
            dict(
                pc=pc,
                offset=op["offset"],
                opcode=op["name"],
                **{
                    name: op[name]
                    for name in ("template", "allocation", "first_index")
                    if name in op
                },
                line_event=pc in observed,
                source_anchors=anchors.get(pc, []),
            )
        )
    return dict(
        function=target,
        marked_sha256=hashlib.sha256(marked).hexdigest(),
        observed=len(observed),
        instructions=details,
        trials=trials,
        definition="Line events from result-preserving replays. An unmarked PC may still have executed.",
    )
