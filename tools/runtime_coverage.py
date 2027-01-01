"""Relate replayed debug line events to the *original* dump and source map.

A line event is a lower bound on execution, not a record of every CPU or VM
instruction. A VM may combine tests with the jump immediately after them.
"""

from __future__ import annotations

import hashlib
import re
from collections import deque
from collections.abc import Iterator
from typing import Any

from runtime_compare import Pair, fingerprint, outcome, packet
from runtime_lines import with_pc_lines
from runtime_vm import MAX_BATCH, MAX_INPUT, MAX_PACKET, Reply, run_guest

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
        capture_layout=pair.capture_layout,
    )
    if rec.source_map is None or (rec.source + "\n").encode() != pair.source:
        raise ValueError("inconsistent source for line recording")
    anchors: dict[int, list[int]] = {}
    for line in rec.source_map["lines"]:
        if line["function"] == target and line["pc"] is not None:
            anchors.setdefault(line["pc"], []).append(line["generated_line"])

    def replies(body: bytes, indices: list[int], *, initial_only: bool = False) -> Iterator[Reply]:
        batch: list[bytes] = []
        size = 0
        for index in indices:
            item = vectors[index]
            data = packet(
                "M" if pair.module else "B",
                body,
                item["args"],
                captures=item["captures"],
                repeats=item["calls"],
                libraries=result["libraries"],
                substitutes=result.get("substitutes"),
                invoke=item.get("invoke", ()),
                fixtures=item.get("fixtures"),
                mock_results=item.get("mock_results", ()),
                random_seed=item.get("random_seed"),
                allow_global_writes=item.get("allow_global_writes", False),
                wide=pair.capture_table,
            )
            if body is marked and not initial_only:
                sizes.append(len(data))
            marker = b"N" if pair.module else b"I"
            data = (marker.lower() if initial_only else marker) + data[1:]
            if len(batch) >= MAX_BATCH or size + len(data) > MAX_INPUT:
                yield from run_guest(pair.profile, batch)
                batch = []
                size = 0
            batch.append(data)
            size += len(data)
        if batch:
            yield from run_guest(pair.profile, batch)

    sizes: list[int] = []
    trials: list[dict[str, Any]] = []
    limited: list[int] = []
    callback_limits: set[int] = set()
    for r, baseline in zip(
        replies(marked, list(range(len(vectors)))), result["vectors"], strict=True
    ):
        hits, regular = events(r, len(code))
        # Do not include a trace when the instrumented result differs
        # from even one of the unmodified original executions.
        original = baseline["original"]
        agreed = bool(original) and all(
            v["status"] == "ok" and v["sha256"] == original[0]["sha256"] for v in original
        )
        accepted = (
            agreed and outcome(regular) == "ok" and fingerprint(regular) == original[0]["sha256"]
        )
        trial: dict[str, Any] = dict(
            index=baseline["index"], accepted=accepted, pcs=hits if accepted else []
        )
        if regular.status == 0 and outcome(regular) == "timeout":
            trial["full_status"] = "timeout"
            if not agreed:
                trial["retry_skipped"] = "unconfirmed-original"
            else:
                i = len(trials)
                if vectors[i].get("invoke"):
                    callback_limits.add(i)
                if len(code) > 1:
                    trial["windows"] = []
                    limited.append(i)
                elif i not in callback_limits:
                    trial["retry_skipped"] = "single-instruction"
        trials.append(trial)

    def window(lo: int, hi: int, retry: list[int], depth: int) -> list[int]:
        piece = with_pc_lines(pair.original, window=(lo, hi))
        delta = len(piece) + len(str(len(piece))) - len(marked) - len(str(len(marked)))
        failed = []
        digest = hashlib.sha256(piece).hexdigest()
        interval = dict(depth=depth, first=lo, last=hi, marked_sha256=digest)
        indices = []
        for i in retry:
            if sizes[i] + delta <= MAX_PACKET:
                indices.append(i)
            else:
                callback_limits.discard(i)
                trials[i]["windows"].append(
                    dict(interval, status="packet-limit", accepted=False, observed=0)
                )
        for i, reply in zip(indices, replies(piece, indices), strict=True):
            hits, regular = events(reply, len(code))
            if any(not lo <= pc <= hi for pc in hits):
                raise ValueError("line event outside trace window")
            accepted = (
                outcome(regular) == "ok"
                and fingerprint(regular) == result["vectors"][i]["original"][0]["sha256"]
            )
            trial = trials[i]
            trial["windows"].append(
                dict(
                    interval,
                    status=outcome(regular),
                    accepted=accepted,
                    observed=len(hits) if accepted else 0,
                )
            )
            if regular.status == 0 and outcome(regular) == "timeout":
                failed.append(i)
            else:
                callback_limits.discard(i)
            if accepted:
                trial["accepted"] = True
                trial["pcs"].extend(hits)
        return failed

    if limited:
        # Hook work counts against the instruction limit. Only subdivide a
        # window that hit that same guest limit. Three levels give at most
        # fourteen retries, with no repeated work on a successful window.
        pending = deque([(1, len(code), limited, 0)])
        while pending:
            lo, hi, retry, depth = pending.popleft()
            if depth == 3 or lo == hi:
                continue
            mid = (lo + hi) // 2
            # A successful later interval can finish before earlier subdivisions.
            for first, last in ((lo, mid), (mid + 1, hi)):
                failed = window(first, last, retry, depth + 1)
                if failed:
                    pending.append((first, last, failed, depth + 1))
        for i in limited:
            trials[i]["pcs"].sort()
    # A hook in a callback can exhaust its own budget for every window.
    # Try the full function once with line hooks limited to the initial
    # call. All follow-ups still run and must reproduce the entire digest.
    initial = sorted(callback_limits)
    for i, reply in zip(initial, replies(marked, initial, initial_only=True), strict=True):
        hits, regular = events(reply, len(code))
        accepted = (
            bool(hits)
            and outcome(regular) == "ok"
            and fingerprint(regular) == result["vectors"][i]["original"][0]["sha256"]
        )
        trial = trials[i]
        trial["initial_call_trace"] = dict(
            status=outcome(regular), accepted=accepted, observed=len(hits) if accepted else 0
        )
        if accepted:
            trial["accepted"] = True
            trial["pcs"] = hits
    observed = {pc for trial in trials for pc in trial["pcs"]}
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
