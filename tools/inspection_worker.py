"""Static analysis worker for comparing the installed target Python environments."""

from __future__ import annotations

import hashlib
import json
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from luavibes import (
    Chunk,
    assemble,
    assembly,
    disassemble,
    explorer,
    functions,
    lifetimes,
    load,
    load_luau,
    reconstruct,
)
from luavibes.inspection.flow import graph_for, graphviz
from luavibes.inspection.native import native
from luavibes.inspection.references import call_graph, call_view, pool_view, reference_view


def digest(value: object) -> str:
    if isinstance(value, bytes):
        data = value
    else:
        text = (
            value
            if isinstance(value, str)
            else json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
        )
        data = text.encode()
    return hashlib.sha256(data).hexdigest()


def inspect(c: Chunk, raw: bytes, viewer: bool) -> tuple[Counter[str], str]:
    total: Counter[str] = Counter(inputs=1)
    text = assembly(raw, version="luau" if c.is_luau else None)
    if assemble(text) != raw:
        raise ValueError("assembly mismatch")
    doc = native(c)
    refs = reference_view(doc)
    pool = pool_view(doc)
    sites = call_view(doc)
    scopes = lifetimes(c, ssa=not c.inspection_only)
    directory = functions(c)
    names = [k for k, _ in c.main.walk()]
    lookup = set(names)
    views = [doc, refs, pool, sites, scopes, directory]
    if any([f["path"] for f in item["functions"]] != names for item in views):
        raise ValueError("missing function in inspection view")
    flow: dict[str, Any] = {"functions": []}
    for idx, f in enumerate(doc["functions"]):
        g = graph_for(f)
        flow["functions"].append(g)
        rows = f["instructions"]
        blocks = {b["start_pc"]: b for b in g["blocks"]}
        if sum(len(b["operations"]) for b in blocks.values()) != len(rows):
            raise ValueError("incomplete block coverage")
        for edge in g["edges"]:
            if edge["source"] not in blocks[edge["target"]]["predecessors"]:
                raise ValueError("inconsistent graph edge")
        total.update(functions=1, words=len(rows), blocks=len(blocks), edges=len(g["edges"]))
        for row in rows:
            if "owner" in row:
                continue
            for field in ("reads", "writes", "constants", "objects", "upvalues"):
                limit = f["stack"] if field in ("reads", "writes") else len(f.get(field, ()))
                if any(not 0 <= k < limit for k in row.get(field, ())):
                    raise ValueError(f"bad {field} at {f['path']} PC {row['pc']}")
        uses: dict[str, list[int]] = defaultdict(list)
        for site in refs["functions"][idx]["references"]:
            if site["role"] == "use":
                uses[site["target"]].append(site["pc"])
            if site["offset"] != rows[site["pc"] - 1]["offset"]:
                raise ValueError("inconsistent reference site")
            total["references"] += 1
        for value in pool["functions"][idx]["entries"]:
            if value["uses"] != uses.get(value["id"], []):
                raise ValueError("inconsistent constant uses")
            total["constants"] += 1
        for call in sites["functions"][idx]["sites"]:
            if call["target"] is not None:
                if call["target"] not in lookup or not call["definition"] < call["pc"]:
                    raise ValueError("unresolved direct call target")
                total["direct_calls"] += 1
            total["calls"] += 1
        for fact in scopes["functions"][idx]["values"]:
            if any(not fact["start_pc"] <= pc <= fact["end_pc"] for pc in fact["uses"]):
                raise ValueError("SSA use outside inferred interval")
            total["values"] += 1
    extra = [
        digest(raw),
        digest(text),
        digest(disassemble(c, raw=True)),
        digest(graphviz(flow)),
        digest(call_graph(sites)),
    ]
    if viewer:
        extra.append(digest(explorer(c, infer_names=True)))
        total["html"] += 1
    if not c.inspection_only:
        assisted = reconstruct(c, infer_names=True, source_map=True)
        extra.append(digest(assisted.source_map))
        total["inferred_labels"] += len(assisted.inferred_names)
    return total, digest([*extra, *(digest(x) for x in [*views, flow])])


def run(job: dict[str, Any]) -> dict[str, Any]:
    stats: Counter[str] = Counter()
    receipts = {}
    for path, expected, kind, html in job["inputs"]:
        raw = Path(path).read_bytes()
        if digest(raw) != expected:
            raise ValueError(f"changed input {path}")
        try:
            c = (load_luau if kind == "luau" else load)(raw)
            values, receipt = inspect(c, raw, html)
            stats.update(values)
            receipts[path] = receipt
        except Exception as exc:
            raise RuntimeError(f"checking {path}") from exc
    return dict(stats=dict(stats), receipts=receipts)


if __name__ == "__main__":
    print(
        json.dumps(
            dict(
                bits=8 * struct.calcsize("P"),
                endian=sys.byteorder,
                version=sys.version.split()[0],
                **run(json.load(sys.stdin)),
            ),
            sort_keys=True,
        )
    )
