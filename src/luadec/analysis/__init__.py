"""Public analysis and textual SSA diagnostics."""

from ..chunk.prototype import Chunk
from ..errors import LuaError
from ..inspection.selection import selected
from ..literals import literal
from ..opcodes import OpcodeTable
from .cfg import Block, Graph, graph
from .ssa import SSA, Phi, Value, analyze

__all__ = ["SSA", "Block", "Graph", "Phi", "analyze", "dump_ssa", "graph"]


def _value(v: Value) -> str:
    return f"R{v[0]}.{v[1]}"


def dump_ssa(
    chunk: Chunk,
    table: OpcodeTable | None = None,
    *,
    function: str | None = None,
    children: bool = True,
) -> str:
    if chunk.inspection_only:
        raise LuaError(f"SSA unavailable for {chunk.version}, use --disasm")
    if chunk.is_luau:
        from ..luau.lower import IR_TABLE as luau_table
        from ..luau.lower import lower as luau_lower

        if table is not None:
            raise LuaError("PUC-Lua opcode tables cannot decode Luau")
        return "Normalized Luau IR (PCs refer to lifted instructions)\n" + dump_ssa(
            luau_lower(chunk), luau_table, function=function, children=children
        )
    if chunk.is_jit:
        from ..jit.lower import IR_TABLE, lower

        if table is not None:
            raise LuaError("PUC-Lua opcode tables cannot decode LuaJIT")

        return "Normalized LuaJIT IR (PCs refer to lifted instructions)\n" + dump_ssa(
            lower(chunk), IR_TABLE, function=function, children=children
        )
    lines = []
    for path, p in selected(chunk, function, children):
        info = analyze(p, chunk.version, table, header=chunk.header)
        g = info.cfg
        lines.append(f"function {path} ({p.stack} registers)")
        for v, b in g.blocks.items():
            if v not in g.idom:
                lines.append(f"B{v} (unreachable)")
                continue
            post = g.ipdom.get(v)
            post_name = "exit" if post == len(g.code) else f"B{post}" if post is not None else "-"
            lines.append(
                f"B{v}  idom=B{g.idom[v]} ipdom={post_name} "
                f"successors={list(b.successors)} live_in={sorted(b.live_in)} "
                f"live_out={sorted(b.live_out)}"
            )
            for phi in info.phis[v].values():
                inputs = ", ".join(f"B{pred}={_value(var)}" for pred, var in phi.incoming.items())
                lines.append(f"    {_value(phi.value)} = phi({inputs})")
            for pc in range(v, b.stop):
                out = ", ".join(map(_value, info.writes[pc].values()))
                args = ", ".join(map(_value, info.reads[pc].values()))
                expr = f"{g.code[pc].name}({args})"
                lines.append(f"  {pc + 1:4}  " + (f"{out} = " if out else "") + expr)
        lines.append("  lifetimes")
        for var, (start, end) in sorted(info.lifetimes.items()):
            const = ""
            if var in info.constants:
                const = " = " + literal(info.constants[var], chunk.version, chunk.header.variant)
            lines.append(f"    {_value(var)} [{start + 1}, {end + 1}]{const}")
    return "\n".join(lines)
