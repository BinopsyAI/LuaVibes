"""Build a self-contained offline viewer for a single statically analyzed chunk."""

from __future__ import annotations

import base64
import hashlib
import json
from collections import defaultdict
from dataclasses import asdict
from importlib.resources import files

from ..chunk.prototype import Chunk
from ..decompiler import reconstruct
from ..errors import LuaError
from ..literals import literal
from ..opcodes import OpcodeTable
from ..patterns.policy import Evidence
from ..patterns.report import report
from .flow import graph_for
from .locals import lifetimes
from .native import Record, binding_details, native
from .references import call_view, pool_view, reference_view
from .selection import functions


def _display(item: Record) -> str:
    if item["type"] == "string":
        return literal(bytes.fromhex(item["hex"]), "5.1")
    if "value" in item and item["type"] in ("number", "integer", "boolean", "nil"):
        value = item["value"]
        return value if isinstance(value, str) else literal(value, "5.5")
    detail = {k: v for k, v in item.items() if k not in ("id", "uses", "via", "type")}
    return json.dumps(detail, ensure_ascii=True, separators=(", ", ": "))


def _model(
    chunk: Chunk,
    table: OpcodeTable | None,
    function: str | None,
    name: str,
    infer_names: bool,
    jit_live_tables: bool = False,
) -> Record:
    data = native(chunk, function=function, table=table)
    frames = functions(chunk, function=function)["functions"]
    warnings = []
    lines: dict[str, list[Record]] = defaultdict(list)
    reason = ""
    source = None
    hints = []
    decisions: tuple[Evidence, ...] = ()
    if chunk.inspection_only:
        reason = (
            f"Native listings are available for {chunk.version}. This format has no source emitter."
        )
    else:
        try:
            recovered = reconstruct(
                chunk,
                function=function,
                table=table,
                infer_names=infer_names,
                jit_live_tables=jit_live_tables,
            )
            hints = [asdict(h) for h in recovered.inferred_names]
            decisions = recovered.pattern_evidence + recovered.pattern_conflicts
            warnings = [
                asdict(d)
                for d in recovered.diagnostics
                if d.severity != "info"
                or d.code
                in (
                    "jit-open-holes",
                    "jit-record-order",
                    "jit-record-tail",
                    "jit-record-limit",
                    "jit-traversal",
                    "template-iteration",
                    "template-nesting",
                )
            ]
            source = recovered.source + "\n"
            if recovered.source_map:
                for s in recovered.source_map["lines"]:
                    lines[s["function"]].append(s)
        except LuaError as exc:
            reason = str(exc)
    try:
        scopes = lifetimes(chunk, function=function, table=table)["functions"]
    except LuaError as exc:
        scopes = []
        warnings.append(dict(code="locals", message=str(exc)))
    evidence = None
    if table is None:
        evidence = report(chunk, data, decisions, whole=frames[0]["path"] == "main")
        for frame, info in zip(frames, evidence.pop("functions"), strict=True):
            frame["patterns"] = sorted(
                [*info["observations"], *info["decisions"]], key=lambda item: item["pc"]
            )
    pools = pool_view(data)["functions"]
    refs = reference_view(data)["functions"]
    incoming: dict[str, list[Record]] = defaultdict(list)
    for parent in refs:
        for site in parent["references"]:
            if site["role"] == "capture":
                incoming[site["child"]].append(
                    dict(
                        parent=parent["path"],
                        slot=site["slot"],
                        origin=site["target"],
                        binding_pc=site["binding_pc"],
                        binding_label=site.get("binding_label"),
                    )
                )
    for i, f in enumerate(data["functions"]):
        frame = frames[i]
        path = frame["path"]
        instructions = f["instructions"]
        frame["rows"] = []
        for r in instructions:
            # Preserve large words as hex strings for JavaScript's numeric range.
            raw = r.get("raw")
            if raw is None:
                raw = r["word"].to_bytes(chunk.header.instruction_size, chunk.header.endian).hex()
            frame["rows"].append(
                dict(
                    pc=r["pc"],
                    offset=r["offset"],
                    line=r["line"],
                    name=r["name"],
                    operands=r["operands"],
                    comment=r["comment"],
                    raw=raw,
                    mode=r["mode"],
                    target=r.get("target"),
                    child=r.get("child_path"),
                    owner=r.get("owner"),
                    region_end=r.get("region_end"),
                )
            )
        frame["pool"] = []
        for item in pools[i]["entries"]:
            frame["pool"].append(
                dict(
                    id=item["id"],
                    kind=item["type"],
                    display=_display(item),
                    uses=item["uses"],
                    via=item["via"],
                    hex=item.get("hex"),
                )
            )
        frame["refs"] = refs[i]["references"]
        frame["captures"] = incoming[path]
        if not frame["captures"] and frame["parent"]:
            # A selected subtree may exclude the owner. Descriptor-based
            # formats still encode the source slot inside the child.
            for slot, up in enumerate(f.get("upvalues", ())):
                if isinstance(up, dict) and up.get("index") is not None:
                    label = binding_details(chunk.version, up["kind"]).get("binding_label")
                    origin = ("R" if up["instack"] else "U") + str(up["index"])
                    frame["captures"].append(
                        dict(
                            parent=frame["parent"],
                            slot=slot,
                            origin=origin,
                            binding_pc=None,
                            binding_label=label,
                        )
                    )
        frame["sourceRows"] = lines[path]
        frame["scopes"] = scopes[i] if scopes else None
        try:
            flow = graph_for(f)
            for block in flow["blocks"]:
                del block["operations"]
            frame["flow"] = flow
            frame["calls"] = call_view({"version": chunk.version, "functions": [f]})["functions"][
                0
            ]["sites"]
        except LuaError as exc:
            frame["flow"] = None
            frame["calls"] = []
            warnings.append(dict(code="flow", function=path, message=str(exc)))
    return dict(
        schema="luavibes.explorer.v1",
        title=name,
        version=chunk.version,
        header=data["header"],
        length=chunk.length,
        offset=chunk.offset,
        stripped=chunk.stripped,
        symbols=bool(chunk.symbols),
        sha256=chunk.sha256,
        frames=frames,
        warnings=warnings,
        hints=hints,
        patterns=evidence,
        reason=reason,
        source=source,
    )


def explorer(
    chunk: Chunk,
    *,
    function: str | None = None,
    table: OpcodeTable | None = None,
    name: str = "",
    infer_names: bool = False,
    jit_live_tables: bool = False,
) -> str:
    """Generate HTML that needs no server, external assets, JavaScript library or Lua VM."""
    model = _model(chunk, table, function, name, infer_names, jit_live_tables)
    data = json.dumps(model, allow_nan=False, ensure_ascii=True, separators=(",", ":"))
    data = data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    assets = files("luavibes.inspection")
    template = assets.joinpath("explorer.html").read_text(encoding="utf8")
    style = assets.joinpath("explorer.css").read_text(encoding="utf8")
    script = assets.joinpath("explorer.js").read_text(encoding="utf8")
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    return (
        template.replace("@@HASH@@", digest)
        .replace("@@STYLE@@", style)
        .replace("@@SCRIPT@@", script)
        .replace("@@DATA@@", data)
    ).rstrip()
