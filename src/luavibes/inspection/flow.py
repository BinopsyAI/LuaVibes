"""Control flow over original bytecode PCs, with distinct fall-through and taken edges."""

from __future__ import annotations

from collections import defaultdict
from itertools import pairwise

from ..analysis.cfg import immediate_dominators
from ..chunk.prototype import Chunk
from ..errors import ChunkError
from ..opcodes import OpcodeTable
from .native import Record, native


def transfers(row: Record, after: int) -> list[tuple[str, int]]:
    flow, pc = row["flow"], row["pc"]
    if flow == "return":
        return []
    if flow == "tailcall":
        return [("c-return", row["c_return_pc"])]
    if flow == "iterator":
        edges = [("next-key", row["specialized_target"]), ("exhausted", row["exhausted_pc"])]
        if "generic_pc" in row:
            edges.append(("generic", row["generic_pc"]))
        return edges
    if flow == "test":
        return [("execute-next", pc + 1), ("skip-next", pc + 2)]
    if flow == "arithmetic":
        return [("metamethod", pc + 1), ("primitive", pc + 2)]
    if flow == "jump":
        return [("jump", row["target"])]
    if flow == "branch":
        return [("fallthrough", after), ("taken", row["target"])]
    return [("next", after)]


def _intervals(dom: dict[int, int]) -> dict[int, tuple[int, int]]:
    """Preorder intervals answer backedge dominance queries in constant time."""
    tree: dict[int, list[int]] = defaultdict(list)
    for child, parent in dom.items():
        if child != parent:
            tree[parent].append(child)
    todo = [(1, False)]
    result: dict[int, tuple[int, int]] = {}
    while todo:
        pc, closing = todo.pop()
        if closing:
            result[pc] = (result[pc][0], len(result))
        else:
            result[pc] = (len(result), 0)
            todo.append((pc, True))
            todo.extend((kid, False) for kid in tree[pc])
    return result


def graph_for(f: Record) -> Record:
    rows = f["instructions"]
    path = f["path"]
    size = len(rows)
    starts = {1, size + 1}
    outgoing: dict[int, list[tuple[str, int]]] = {}
    for row in rows:
        pc = row["pc"]
        if "owner" in row:
            continue
        if (
            not row.get("known", True)
            or row["name"].startswith("UNKNOWN_")
            or row.get("comment", "").startswith("invalid:")
        ):
            raise ChunkError(f"{path} pc {pc}: no control-flow model for {row['name']}")
        after = pc + 1
        while after <= size and rows[after - 1].get("owner") == pc:
            after += 1
        edges = transfers(row, after)
        if edges != [("next", after)]:
            starts.add(after)
            for _, dest in edges:
                if not isinstance(dest, int) or not 1 <= dest <= size or "owner" in rows[dest - 1]:
                    raise ChunkError(f"{path} pc {pc}: invalid branch to {dest}")
                starts.add(dest)
        elif after > size:
            raise ChunkError(f"{path} pc {pc}: control falls past the end")
        outgoing[pc] = edges
    blocks: dict[int, Record] = {}
    edges_out = []
    successors = {}
    pred: dict[int, list[int]] = defaultdict(list)
    for start, after in pairwise(sorted(starts)):
        tail = rows[after - 2].get("owner", after - 1)
        row = rows[start - 1]
        links = outgoing[tail]
        dests = list(dict.fromkeys(v for _, v in links))
        for v in dests:
            pred[v].append(start)
        successors[start] = tuple(dests)
        for kind, dest in links:
            edges_out.append(dict(source=start, target=dest, pc=tail, kind=kind))
        blocks[start] = dict(
            start_pc=start,
            end_pc=after - 1,
            offset=row["offset"],
            line=row.get("line"),
            successors=dests,
            # A PUC 5.0 through 5.3 Lua callee replaces the frame. Only a C callee
            # resumes at the following instruction. Keep exit out of the PC set.
            may_exit=not dests or rows[tail - 1]["flow"] == "tailcall",
            operations=[
                dict(pc=i["pc"], name=i["name"], operands=i["operands"], owner=i.get("owner"))
                for i in rows[start - 1 : after - 1]
            ],
        )
    dom = immediate_dominators(successors, 1)
    reverse = {k: tuple(pred[k]) for k in blocks}
    reverse[0] = tuple(k for k, b in blocks.items() if b["may_exit"])
    post = immediate_dominators(reverse, 0)
    for start, b in blocks.items():
        b.update(
            reachable=start in dom,
            predecessors=pred[start],
            idom=dom.get(start) if start != 1 else None,
            ipdom=post.get(start),
        )
    times = _intervals(dom)
    for edge in edges_out:
        s, t = edge["source"], edge["target"]
        edge["back"] = s in times and t in times and times[t][0] <= times[s][0] < times[t][1]
    return dict(path=path, entry=1, words=size, blocks=list(blocks.values()), edges=edges_out)


def control_flow(
    chunk: Chunk,
    *,
    function: str | None = None,
    children: bool = True,
    table: OpcodeTable | None = None,
) -> Record:
    """Return native basic blocks. Post-dominator zero is the synthetic exit."""
    data = native(chunk, function=function, children=children, table=table)
    return dict(
        schema="luavibes.cfg.v1",
        version=chunk.version,
        chunk_sha256=chunk.sha256,
        functions=[graph_for(f) for f in data["functions"]],
    )


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")


def graphviz(doc: Record) -> str:
    """Render DOT without filenames, untrusted source labels or string constants."""
    lines = [
        "digraph LuaVibes {",
        '  graph [rankdir=TB, bgcolor="#ffffff", fontname="sans-serif"];',
        '  node [shape=box, style="rounded,filled", color="#39716d", fillcolor="#f3fafa", fontname="monospace"];',
        '  edge [color="#536574", fontname="sans-serif", fontsize=10];',
    ]
    for idx, f in enumerate(doc["functions"]):
        prefix = f"f{idx}_"
        lines.extend([f"  subgraph cluster_{idx} {{", f'    label="{_escape(f["path"])}";'])
        for b in f["blocks"]:
            start, stop = b["start_pc"], b["end_pc"]
            ops = b["operations"]
            text = [f"PC {start}..{stop}   @{b['offset']:#x}"]
            for r in ops if len(ops) <= 18 else [*ops[:10], None, *ops[-4:]]:
                text.append(
                    f"{r['pc']:4}  {r['name']} {r['operands']}".rstrip() if r else "    ..."
                )
            if b.get("may_exit") and b["successors"]:
                text.append("Lua callee exits this frame")
            label = "\\l".join(map(_escape, text)) + "\\l"
            color = "#edeff1" if not b["reachable"] else "#d4ede9" if start == 1 else "#f3fafa"
            lines.append(f'    {prefix}{start} [fillcolor="{color}",label="{label}"];')
        for edge in f["edges"]:
            color = "#b74d22" if edge["back"] else "#536574"
            label = edge["kind"]
            if edge["back"]:
                label += " (loop)"
            lines.append(
                f'    {prefix}{edge["source"]} -> {prefix}{edge["target"]} [color="{color}",label="{label}"];'
            )
        lines.append("  }")
    return "\n".join([*lines, "}"])
