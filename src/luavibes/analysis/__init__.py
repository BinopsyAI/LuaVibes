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
    header = chunk.header
    lines = []
    if chunk.is_luau:
        from ..luau.lower import IR_TABLE as luau_table
        from ..luau.lower import for_analysis

        if table is not None:
            raise LuaError("PUC-Lua opcode tables cannot decode Luau")
        lines.append("Normalized Luau IR (PCs refer to lifted instructions)")
        header, entries = for_analysis(chunk, function, children)
        table = luau_table
    elif chunk.is_stack:
        from ..stack.lower import IR_TABLE as stack_table
        from ..stack.lower import lower as lower_stack

        if table is not None:
            raise LuaError("register opcode tables cannot decode stack bytecode")
        return "Normalized stack slots (PCs refer to lifted instructions)\n" + dump_ssa(
            lower_stack(chunk), stack_table, function=function, children=children
        )
    elif chunk.is_jit:
        from ..jit.lower import IR_TABLE, lower

        if table is not None:
            raise LuaError("PUC-Lua opcode tables cannot decode LuaJIT")

        return "Normalized LuaJIT IR (PCs refer to lifted instructions)\n" + dump_ssa(
            lower(chunk), IR_TABLE, function=function, children=children
        )
    else:
        entries = dict(selected(chunk, function, children))
    for path, p in entries.items():
        info = analyze(p, header.version, table, header=header, vm_effects=True)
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
                if pc == b.stop - 1 and b.write_edge:
                    edge = b.write_edge
                    slots = ", ".join(_value(info.writes[pc][r]) for r in edge.registers)
                    expr += f"  [{slots} only on {edge.kind} to B{edge.target}]"
                    for r in edge.integer_on_skip:
                        expr += f"  [R{r} retained on a floating-point skip]"
                lines.append(f"  {pc + 1:4}  " + (f"{out} = " if out else "") + expr)
        lines.append("  lifetimes")
        for var, (start, end) in sorted(info.lifetimes.items()):
            const = ""
            if var in info.constants:
                const = " = " + literal(info.constants[var], header.version, header.variant)
            lines.append(f"    {_value(var)} [{start + 1}, {end + 1}]{const}")
    return "\n".join(lines)
