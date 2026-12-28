"""Static evidence from matched compiler outputs, separate from recovered semantics."""

from __future__ import annotations

from collections import defaultdict

from ..chunk.prototype import Chunk
from ..decompiler import reconstruct
from ..errors import LuaError
from ..inspection.native import Record, native
from ..inspection.selection import resolve
from ..opcodes import OpcodeTable
from .catalog import examples, program_matches
from .features import features
from .policy import Evidence, policy
from .signatures import profile

# A statement about a compiler pair does not establish a particular history
# for the user's file. Keep source alternatives separate from VM semantics.
NOTES = {
    "rounded-float": "The 32-bit compiler rounds both 16777216.0 and 16777217.0 to this value.",
    "dotted": "The compiler used its dedicated field lookup form.",
    "indexed": "The compiler looked up a string key separately from the table expression.",
    "fold": "The compiler can produce this numeric load from a literal or a folded expression.",
    "field": "Dot access and a quoted string key can compile identically.",
    "add-negative": "Adding a negative integer and subtracting its magnitude can compile identically.",
    "subtraction": "The companion selects subtraction even though the fast instruction is ADDI.",
    "addition": "The companion selects addition with the immediate on the right.",
    "flipped-add": "The companion places the immediate on the left for addition.",
    "left-shift": "The companion selects a left shift despite the SHRI fast instruction.",
    "right-shift": "The companion selects a right shift and preserves the signed count.",
    "left-literal": "The immediate is the value being shifted left.",
    "tail": "The compiler emitted a tail call that forwards all results.",
    "open-call": "The caller requests all available results. Their number is dynamic.",
    "one-call": "The caller requests one result. Parentheses or a binding can enforce this.",
    "open-arguments": "This instruction takes the entire variable argument list.",
    "one-argument": "This instruction requests one value from the variable argument list.",
    "builtin": "Luau emitted a fast built-in path and an ordinary fallback for one call.",
}
DECISIONS = {
    "retain-binding": "Keep a materialized operand in its own binding.",
    "inline-global": "Read the global before the next operand in one expression.",
    "restore-comparison": "Use the reversed comparison spelling to preserve evaluation order.",
    "literal-operation": "Keep the operator that the compiler emitted between literals.",
    "preserve-key": "Keep the bracketed key access observed in the compiler pair.",
    "function-declaration": "Use a function declaration for a single global store.",
    "immutable-capture": "Capture the immutable binding directly without a snapshot wrapper.",
}
AMBIGUOUS = frozenset(("fold", "field", "add-negative", "rounded-float"))


def report(c: Chunk, listing: Record, decisions: tuple[Evidence, ...], *, whole: bool) -> Record:
    label = profile(c)
    index = policy()
    record = index["profiles"].get(label)
    observations = index["signals"].get(label, {})
    matched = (
        program_matches(c)
        if whole
        else dict(status="partial-selection", alternatives=[], ambiguous=False)
    )
    frames = []
    witnesses: set[str] = set()
    by_path: dict[str, list[Evidence]] = defaultdict(list)
    for event in decisions:
        by_path[event.function].append(event)
    prototypes = dict(c.main.walk())
    for fn in listing["functions"]:
        path = fn["path"]
        facts = []
        for first, pc, last, key in features(c, prototypes[path], fn["instructions"]):
            if key not in observations:
                continue
            kind, probe, contrast = observations[key]
            facts.append(
                dict(
                    first=first,
                    pc=pc,
                    last=last,
                    signature=key,
                    probe=probe,
                    contrast=contrast,
                    kind=kind,
                    level="ambiguous" if kind in AMBIGUOUS else "encoding",
                    detail=NOTES[kind],
                )
            )
            witnesses.update((probe, contrast))
        used = []
        for event in by_path[path]:
            if event.actions:
                used.append(
                    event.as_dict()
                    | dict(
                        detail=" ".join(DECISIONS[x] for x in event.actions), level="reconstruction"
                    )
                )
            else:
                facts.append(
                    event.as_dict()
                    | dict(
                        kind="layout",
                        level="ambiguous",
                        detail="The same register layout supports different source forms. LuaVibes withheld this rule.",
                    )
                )
            witnesses.update((event.probe, event.contrast))
        facts.sort(key=lambda row: row["pc"])
        frames.append(dict(path=path, observations=facts, decisions=used))
    return dict(
        schema="luavibes.patterns.v1",
        version=c.version,
        profile=label,
        chunk_sha256=c.sha256,
        rules=record["count"] if record else 0,
        excluded_conflicts=record["conflicts"] if record else 0,
        program=matched,
        probes=examples(witnesses),
        functions=frames,
        executed=False,
    )


def compiler_patterns(
    chunk: Chunk,
    *,
    function: str | None = None,
    children: bool = True,
    table: OpcodeTable | None = None,
) -> Record:
    """Compare the input with the catalogue and explain data-dependent recovery choices."""
    if table is not None:
        raise LuaError("compiler patterns require native opcode layouts")
    doc = native(chunk, function=function, children=children)
    root, p = resolve(chunk, function)
    decisions: tuple[Evidence, ...] = ()
    reason = None
    if chunk.inspection_only:
        reason = "inspection only"
    else:
        try:
            recovered = reconstruct(chunk, function=function, source_map=False)
            decisions = recovered.pattern_evidence + recovered.pattern_conflicts
        except LuaError as exc:
            reason = str(exc)
    whole = root == "main" and (children or not (p.children or getattr(p, "extras", None)))
    info = report(chunk, doc, decisions, whole=whole)
    if reason:
        info["recovery_unavailable"] = reason
    return info


def pattern_text(doc: Record) -> str:
    lines = [
        f"{doc['profile']}   {doc['rules']} active compiler rules   {doc['excluded_conflicts']} conflicts excluded"
    ]
    program = doc["program"]
    alternatives = program["alternatives"]
    if alternatives:
        lines.append(
            f"{len(alternatives)} reference source form(s) match the complete decoded program."
        )
        if program["ambiguous"]:
            lines.append("Ambiguous origin. Several source forms have identical executable fields.")
        else:
            lines.append("A single reference match does not prove the original source.")
        for entry in alternatives:
            lines.append("  " + entry["source"].replace("\n", "\n  "))
    elif program["status"] == "unobserved":
        lines.append("No complete reference program matched.")
    else:
        lines.append(f"Whole-program comparison unavailable ({program['status']}).")
    if doc.get("recovery_unavailable"):
        lines.append("Source recovery unavailable (" + doc["recovery_unavailable"] + ")")
    for f in doc["functions"]:
        lines.append("\n" + f["path"])
        events = [*f["observations"], *f["decisions"]]
        if not events:
            lines.append("  No local compiler evidence.")
        for event in sorted(events, key=lambda e: e["pc"]):
            where = str(event["first"])
            if event["last"] != event["first"]:
                where += "-" + str(event["last"])
            lines.append(f"  PC {where}  [{event['level']}] {event['detail']}")
            lines.append(f"    {event['probe']}  /  {event['contrast']}")
    return "\n".join(lines)
