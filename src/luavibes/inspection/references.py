"""Typed constant pools, reference sites and conservative local call targets."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterator

from ..chunk.prototype import Chunk
from ..errors import LuaError
from ..literals import literal
from ..opcodes import OpcodeTable
from .flow import graph_for, transfers
from .native import Record, native


def _uses(f: Record) -> Iterator[tuple[int, str, str]]:
    for r in f["instructions"]:
        if "owner" in r:
            continue
        for pool, key in (("K", "constants"), ("GC", "objects")):
            for k in dict.fromkeys(r.get(key, ())):
                yield r["pc"], pool, str(k)


def _members(item: Record) -> Iterator[tuple[str, Record]]:
    """Strings in a LuaJIT template are embedded directly, outside the string pool."""
    if item["type"] == "string":
        yield "", item
    if item["type"] == "table":
        for j, value in enumerate(item.get("array", ())):
            if value["type"] == "string":
                yield f".array[{j}]", value
        for j, (key, value) in enumerate(item.get("pairs", ())):
            if key["type"] == "string":
                yield f".pairs[{j}].key", key
            if value["type"] == "string":
                yield f".pairs[{j}].value", value


def pool_view(data: Record, *, strings: bool = False, search: bytes | None = None) -> Record:
    output = []
    for f in data["functions"]:
        uses: dict[str, list[int]] = defaultdict(list)
        for pc, pool, key_text in _uses(f):
            uses[pool + key_text].append(pc)
        # A Luau table template references earlier pool entries by index.
        indirect: dict[str, set[int]] = defaultdict(set)
        for j, c in enumerate(f["constants"]):
            if c["type"] == "table" and "initialized" in c:
                for key, value in c["value"]:
                    indirect[f"K{key}"].add(j)
                    if value is not None:
                        indirect[f"K{value}"].add(j)
            elif c["type"] == "class-shape":
                for k in [c["value"], *c["properties"], *c["methods"]]:
                    indirect[f"K{k}"].add(j)
        entries = []
        for key, prefix in (("constants", "K"), ("objects", "GC")):
            for k, item in enumerate(f.get(key, ())):
                ref = f"{prefix}{k}"
                members = _members(item) if strings or search is not None else iter([("", item)])
                for suffix, member in members:
                    if search is not None and search not in bytes.fromhex(member["hex"]):
                        continue
                    entries.append(
                        dict(
                            id=ref + suffix,
                            uses=uses.get(ref, []),
                            via=sorted(indirect.get(ref, set())),
                            **member,
                        )
                    )
        output.append(dict(path=f["path"], entries=entries))
    return dict(schema="luavibes.constants.v1", version=data["version"], functions=output)


def constants(
    chunk: Chunk,
    *,
    function: str | None = None,
    children: bool = True,
    table: OpcodeTable | None = None,
    strings: bool = False,
    search: bytes | str | None = None,
) -> Record:
    """Show all constants or find a byte substring in string literals."""
    if isinstance(search, str):
        search = search.encode("utf8")
    doc = native(chunk, function=function, children=children, table=table)
    return pool_view(doc, strings=strings, search=search)


def constant_text(data: Record) -> str:
    lines = []
    for f in data["functions"]:
        lines.append(f"{f['path']} ({len(f['entries'])} entries)")
        for entry in f["entries"]:
            kind = entry["type"]
            if kind == "string":
                value = literal(bytes.fromhex(entry["hex"]), "5.1")
            else:
                shown = {k: v for k, v in entry.items() if k not in {"id", "type", "uses", "via"}}
                value = json.dumps(
                    shown["value"] if set(shown) == {"value"} else shown,
                    ensure_ascii=True,
                    allow_nan=False,
                )
            refs = [f"pc {i}" for i in entry["uses"]] + [f"K{k}" for k in entry["via"]]
            lines.append(f"  {entry['id']} {kind} {value}    " + (", ".join(refs) or "unused"))
    return "\n".join(lines)


def _call_register(row: Record, version: str) -> tuple[str, int | None] | None:
    n = row["name"]
    if row.get("fallback_pc"):
        if n == "FASTPCALL":
            return "protected", row["fastcall_base"] + 1
        return "builtin", None
    if n in (
        "CALL",
        "CALLM",
        "CALLFB",
        "CALLT",
        "CALLMT",
        "TAILCALL",
        "CALLFUNC",
        "CALLFUNC0",
        "CALLFUNC1",
    ):
        return ("tail" if n in ("CALLT", "CALLMT", "TAILCALL") else "call", row.get("a"))
    if n == "ITERC" or (n == "ITERN" and "generic_pc" in row):
        return "iterator", row["a"] - 3
    if (
        n == "TFORCALL"
        or (n == "TFORLOOP" and version in ("5.0", "5.1"))
        or n.startswith("FORGLOOP")
    ):
        return "iterator", row["a"]
    return None


def _references(f: Record, version: str) -> Iterator[Record]:
    for r in f["instructions"]:
        if "owner" in r:
            continue
        pc = r["pc"]

        def ref(role: str, target: str, r: Record = r, **extra: object) -> Record:
            return dict(
                pc=r["pc"],
                offset=r["offset"],
                line=r["line"],
                op=r["name"],
                role=role,
                target=target,
                **extra,
            )

        for field, kind, role in (
            ("constants", "K", "use"),
            ("objects", "GC", "use"),
            ("reads", "R", "read"),
            ("writes", "R", "write"),
            ("upvalues", "U", "read"),
        ):
            if field == "upvalues" and r["name"].startswith(("USET", "SETUPVAL")):
                role = "write"
            for k in dict.fromkeys(r.get(field, ())):
                if field == "reads" and k in r.get("close_reads", ()):
                    yield ref(role, f"{kind}{k}", may_close=True)
                elif field == "writes" and "write_edges" in r:
                    edges = [
                        dict(kind=edge["kind"], target=edge["target"])
                        for edge in r["write_edges"]
                        if k in edge["registers"]
                    ]
                    condition = "-or-".join(edge["kind"] for edge in edges)
                    write = ref(role, f"R{k}", condition=condition)
                    if len(edges) == 1:
                        write["successor_pc"] = edges[0]["target"]
                    else:
                        write["successors"] = edges
                    if k in r.get("scratch_writes", ()):
                        write["scratch"] = True
                    yield write
                elif field == "writes" and (edge := r.get("write_edge")) and k in edge["registers"]:
                    write = ref(role, f"R{k}", condition=edge["kind"], successor_pc=edge["target"])
                    if k in r.get("scratch_writes", ()):
                        write["scratch"] = True
                    yield write
                elif field == "writes" and k in r.get("write_edge", {}).get("integer_on_skip", ()):
                    yield ref(role, f"R{k}", condition="integer-or-fallthrough")
                elif field == "writes" and r["name"] == "ISNEXT":
                    yield ref(role, f"R{k}", condition="specialized")
                elif field == "writes" and k in r.get("scratch_writes", ()):
                    if "generic_pc" in r and k != r.get("scratch_register"):
                        yield ref(role, f"R{k}", scratch=True, condition="generic")
                    elif r["name"] in ("CONCAT", "CAT") and k not in r["reads"]:
                        yield ref(role, f"R{k}", scratch=True, condition="metamethod")
                    else:
                        yield ref(role, f"R{k}", scratch=True)
                else:
                    yield ref(role, f"{kind}{k}")
        if child := r.get("child_path"):
            yield ref("instantiate", child)
        for b in r.get("bindings", ()):
            details = {
                k: b[k]
                for k in ("binding_kind", "binding_label", "immutable", "capture_mode")
                if k in b
            }
            yield ref(
                "capture",
                b["source"],
                binding_pc=b["pc"],
                child=b["target"],
                slot=b["slot"],
                **details,
            )
        if r["flow"] in ("jump", "branch", "test", "arithmetic", "tailcall", "iterator"):
            for relation, target in transfers(r, pc + 1 + int(r.get("aux") is not None)):
                if relation != "fallthrough":
                    yield ref(relation, f"PC{target}")
        if call := _call_register(r, version):
            if "generic_pc" in r:
                yield ref("call", f"R{call[1]}", condition="generic")
            elif call[1] is not None:
                yield ref("call", f"R{call[1]}")
            elif call[0] == "builtin":
                yield ref("call", f"B{r['a']}")


def reference_view(data: Record, target: str | None = None) -> Record:
    if target is not None and not re.fullmatch(
        r"(?:R|K|GC|U|B|PC)\d+|(?:main|proto\d+)(?:\.\d+)*", target
    ):
        raise LuaError("expected a reference such as K0, GC1, U0, R3, PC4 or main.0")
    output = []
    for f in data["functions"]:
        sites = [
            site
            for site in _references(f, data["version"])
            if target is None or target == site["target"]
        ]
        output.append(dict(path=f["path"], references=sites))
    return dict(
        schema="luavibes.references.v1", version=data["version"], target=target, functions=output
    )


def references(
    chunk: Chunk,
    *,
    function: str | None = None,
    children: bool = True,
    table: OpcodeTable | None = None,
    target: str | None = None,
) -> Record:
    """Use -f to scope a query to one function's register and constant numbering."""
    return reference_view(native(chunk, function=function, children=children, table=table), target)


def reference_text(data: Record) -> str:
    lines = []
    for f in data["functions"]:
        lines.append(f"{f['path']} ({len(f['references'])} references)")
        for r in f["references"]:
            why = f"{r['role']} {r['target']}"
            if r.get("may_close"):
                why += " (may close)"
            if r.get("scratch"):
                why += " (scratch)"
            if r.get("condition") == "generic" and "successor_pc" not in r:
                why += " (generic path only)"
            if r.get("condition") == "metamethod":
                why += " (metamethod only)"
            if "successor_pc" in r:
                why += f" (on {r['condition']} to PC {r['successor_pc']})"
            elif "successors" in r:
                exits = " or ".join(
                    f"{edge['kind']} to PC {edge['target']}" for edge in r["successors"]
                )
                why += f" (on {exits})"
            elif r.get("condition") == "integer-or-fallthrough":
                why += " (on integer setup or fallthrough)"
            elif r.get("condition") == "specialized":
                why += " (specialized path only)"
            if "child" in r:
                why += f" -> {r['child']}.U{r['slot']}"
                if "binding_label" in r:
                    why += f" ({r['binding_label']})"
                if r["binding_pc"] != r["pc"]:
                    why += f" (bound at PC {r['binding_pc']})"
            lines.append(f"  {r['pc']:6}  {r['offset']:#010x}  {r['op']:14} {why}")
    return "\n".join(lines)


def call_view(data: Record) -> Record:
    """Resolve only direct closure assignments and moves inside one basic block.

    Drop facts at possible calls or metamethods. A name in a global or table
    lookup is deliberately insufficient evidence of a particular function.
    """
    output = []
    safe = set(
        """MOVE MOV LOADK LOADKX LOADNIL LOADFALSE LOADTRUE LOADB LOADN LOADI LOADF
        LOADBOOL GETUPVAL UGET KSTR KSHORT KNUM KPRI KCDATA KNIL NOT VARARG VARG GETVARARGS
        VARARGPREP PREPVARARGS""".split()
    )
    for f in data["functions"]:
        graph = graph_for(f)
        sites = []
        for block in graph["blocks"]:
            known: dict[int, tuple[str, int]] = {}
            for row in f["instructions"][block["start_pc"] - 1 : block["end_pc"]]:
                if "owner" in row:
                    continue
                n = row["name"]
                call = _call_register(row, data["version"])
                if call:
                    kind, reg = call
                    fact = known.get(reg) if reg is not None else None
                    sites.append(
                        dict(
                            pc=row["pc"],
                            offset=row["offset"],
                            line=row["line"],
                            op=n,
                            kind=kind,
                            builtin_id=row["a"] if kind in ("builtin", "protected") else None,
                            fallback_pc=row.get("fallback_pc"),
                            register=reg,
                            reachable=block["reachable"],
                            target=fact[0] if fact else None,
                            definition=fact[1] if fact else None,
                            **({"condition": "generic"} if "generic_pc" in row else {}),
                        )
                    )
                # A closure cannot be identified across arbitrary code that
                # might have reassigned an open upvalue.
                origin = None
                if row.get("child_path") and "a" in row:
                    origin = (row["child_path"], row["pc"])
                elif n in ("MOVE", "MOV"):
                    origin = known.get(row["d"] if n == "MOV" else row["b"])
                if n not in safe:
                    known.clear()
                for reg in row.get("writes", ()):
                    known.pop(reg, None)
                if origin is not None:
                    known[row["a"]] = origin
        output.append(dict(path=f["path"], sites=sites))
    return dict(schema="luavibes.calls.v1", version=data["version"], functions=output)


def calls(
    chunk: Chunk,
    *,
    function: str | None = None,
    children: bool = True,
    table: OpcodeTable | None = None,
) -> Record:
    return call_view(native(chunk, function=function, children=children, table=table))


def call_text(doc: Record) -> str:
    lines = []
    for f in doc["functions"]:
        lines.append(f"{f['path']} ({len(f['sites'])} call sites)")
        for site in f["sites"]:
            via = "stack" if site["register"] is None else "R" + str(site["register"])
            label = site["target"] or "dynamic"
            if site["kind"] == "builtin":
                via = "fast"
                label = f"B{site['builtin_id']}"
            if site["fallback_pc"]:
                label += f" (fallback at PC {site['fallback_pc']})"
            if site.get("condition") == "generic":
                label += " (generic path only)"
            if not site["reachable"]:
                label += " (unreachable)"
            lines.append(f"  {site['pc']:6}  {site['op']:12} {via} -> {label}")
    return "\n".join(lines)


def call_graph(doc: Record) -> str:
    lines = ["digraph Calls {", '  node [shape=box,style="rounded",fontname="sans-serif"];']
    for pos, f in enumerate(doc["functions"]):
        caller = json.dumps(f["path"])
        lines.append(f"  {caller};")
        unknown = 0
        generic = 0
        for site in f["sites"]:
            target = site["target"]
            if site["kind"] == "builtin":
                target = f"builtin {site['builtin_id']}"
            if not site["reachable"]:
                continue
            if target is None:
                unknown += 1
                generic += site.get("condition") == "generic"
            else:
                condition = " (generic only)" if site.get("condition") == "generic" else ""
                lines.append(
                    f'  {caller} -> {json.dumps(target)} [label="pc {site["pc"]}{condition}"];'
                )
        if unknown:
            suffix = f" ({generic} generic only)" if generic else ""
            lines.append(f'  dynamic{pos} [label="{unknown} dynamic{suffix}",style="dashed"];')
            lines.append(f"  {caller} -> dynamic{pos} [style=dashed];")
    return "\n".join([*lines, "}"])
