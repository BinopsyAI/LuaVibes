"""Expose recorded local scopes separately from inferred SSA value intervals."""

from __future__ import annotations

from typing import Any

from ..analysis import analyze
from ..analysis.ssa import local_slots
from ..chunk.prototype import Chunk, Prototype
from ..decompiler.result import native as native_pc
from ..disassembler import _constant
from ..errors import LuaError
from ..literals import literal
from ..luau import LuauPrototype
from ..opcodes import OpcodeTable
from .selection import selected


def _recorded(p: Prototype) -> list[dict[str, Any]]:
    records = (
        zip(p.registers, p.locals, strict=True) if isinstance(p, LuauPrototype) else local_slots(p)
    )
    return [
        dict(
            # A zero-length PUC scope was never active. It has no
            # observable slot in the debug record. Luau stores a slot explicitly.
            register=i if x.start < x.end or isinstance(p, LuauPrototype) else None,
            name=x.name.decode("utf8", "backslashreplace"),
            name_hex=x.name.hex(),
            start_pc=x.start + 1,
            end_pc_exclusive=x.end + 1,
        )
        for i, x in records
    ]


def lifetimes(
    chunk: Chunk,
    *,
    function: str | None = None,
    children: bool = True,
    table: OpcodeTable | None = None,
    ssa: bool = False,
) -> dict[str, Any]:
    """Return original scope records and optional register data flow.

    A value's span encloses definitions and uses. It is not a recovered lexical scope.
    """
    if ssa and chunk.inspection_only:
        raise LuaError(f"SSA unavailable for {chunk.version}, use --locals for debug records")
    if table and (chunk.is_jit or chunk.is_luau or chunk.is_stack):
        raise LuaError("this format does not accept a PUC-Lua register opcode table")
    header = chunk.header
    if chunk.is_jit:
        from ..jit.lower import IR_TABLE, lower

        data = lower(chunk)
        header = data.header
        by_path = dict(data.main.walk())
        table = IR_TABLE
    elif chunk.is_stack:
        from ..stack.lower import IR_TABLE as stack_table
        from ..stack.lower import lower as lower_stack

        try:
            data = lower_stack(chunk)
            table = stack_table
            header = data.header
            by_path = dict(data.main.walk())
        except LuaError:
            if ssa:
                raise
            by_path = {}
    elif chunk.is_luau and not chunk.inspection_only:
        from ..luau.lower import IR_TABLE as luau_table
        from ..luau.lower import for_analysis

        header, by_path = for_analysis(chunk, function, children, optional=not ssa)
        table = luau_table
    else:
        by_path = {}
    functions = []
    for path, original in selected(chunk, function, children):
        p = by_path.get(path, original)
        f: dict[str, Any] = dict(
            path=path,
            locals=_recorded(original),
            events=[
                dict(
                    line=line,
                    name=name.decode("utf8", "backslashreplace") if name is not None else None,
                )
                for line, name in getattr(original, "local_events", ())
            ],
            values=[],
        )
        functions.append(f)
        if chunk.inspection_only or ((chunk.is_luau or chunk.is_stack) and p is original):
            continue
        info = analyze(p, header.version, table, header=header, vm_effects=True)
        definitions = {
            value: pc for pc, writes in enumerate(info.writes) for value in writes.values()
        }
        phi_defs = {phi.value: pc for pc, phis in info.phis.items() for phi in phis.values()}
        for value, (start, end) in sorted(info.lifetimes.items()):
            reg, seq = value
            definition = definitions.get(value, phi_defs.get(value))
            uses = info.uses.get(value, [])
            pcs = [native_pc(p, at) + 1 for at in (start, end, *uses)]
            role = (
                "phi"
                if value in phi_defs
                else "write"
                if definition is not None
                else ("parameter" if reg < p.params else "entry")
            )
            fact: dict[str, Any] = dict(
                id=f"R{reg}.{seq}",
                register=reg,
                kind=role,
                definition_pc=native_pc(p, definition) + 1 if definition is not None else None,
                start_pc=min(pcs),
                end_pc=max(pcs),
                # Dominator traversal visits sibling blocks out of order.
                # Keep repeated uses on a single PC in the public view.
                uses=sorted(pcs[2:]),
            )
            if value in info.constants:
                fact["constant"] = _constant(info.constants[value], chunk.version)
            f["values"].append(fact)
        if ssa:
            blocks = []
            for v, b in info.cfg.blocks.items():
                blocks.append(
                    dict(
                        start=v + 1,
                        end=b.stop,
                        reachable=v in info.cfg.idom,
                        may_exit=not b.successors or info.cfg.code[b.stop - 1].name == "TAILCALL",
                        **(
                            {
                                "write_edge": dict(
                                    kind=b.write_edge.kind,
                                    target=b.write_edge.target + 1,
                                    registers=b.write_edge.registers,
                                )
                            }
                            if b.write_edge
                            else {}
                        ),
                        successors=[k + 1 for k in b.successors],
                        live_in=sorted(b.live_in),
                        live_out=sorted(b.live_out),
                        phis=[
                            dict(
                                id=f"R{phi.value[0]}.{phi.value[1]}",
                                incoming={
                                    str(k + 1): f"R{x}.{y}"
                                    for k, (x, y) in sorted(phi.incoming.items())
                                },
                            )
                            for phi in info.phis.get(v, {}).values()
                        ],
                        instructions=[
                            dict(
                                pc=i + 1,
                                native_pc=native_pc(p, i) + 1,
                                name=info.cfg.code[i].name,
                                reads=[f"R{x}.{y}" for x, y in info.reads[i].values()],
                                writes=[f"R{x}.{y}" for x, y in info.writes[i].values()],
                            )
                            for i in range(v, b.stop)
                        ],
                    )
                )
            f["blocks"] = blocks
    return dict(
        schema="luavibes.ssa.v1" if ssa else "luavibes.locals.v1",
        version=chunk.version,
        symbols=chunk.symbols.kind if chunk.symbols else None,
        block_positions="normalized"
        if chunk.is_jit or chunk.is_luau or chunk.is_stack
        else "native",
        functions=functions,
    )


def locals_text(doc: dict[str, Any]) -> str:
    lines = []
    if doc["symbols"]:
        lines.append("The debug records include candidate symbols.")
    for f in doc["functions"]:
        lines.append(f"{f['path']}  recorded locals")
        for local in f["locals"]:
            name = literal(bytes.fromhex(local["name_hex"]), "5.1")
            slot = f"R{local['register']}" if local["register"] is not None else "-"
            lines.append(f"  {slot} {name} [{local['start_pc']}, {local['end_pc_exclusive']})")
        for event in f["events"]:
            text = literal(event["name"].encode(), "5.1") if event["name"] is not None else "end"
            lines.append(f"  line {event['line']} {text}")
        if not f["locals"] and not f["events"]:
            lines.append("  none")
        if f["values"]:
            lines.append("  Inferred SSA values (inclusive native PC spans)")
            for v in f["values"]:
                lines.append(
                    f"  {v['id']} {v['kind']} [{v['start_pc']}, {v['end_pc']}]  uses {v['uses']}"
                )
    return "\n".join(lines)
