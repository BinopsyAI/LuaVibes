"""Register spans and constant pool references of native LuaJIT instructions."""

from __future__ import annotations

from typing import Any

from .opcodes import OBJECTS, Op, tnew_sizes
from .reader import FR2, Child, JitPrototype


def effects(p: JitPrototype, i: Op, flags: int) -> dict[str, Any]:
    """Open values may extend beyond the frame. List only potential in-frame
    registers and keep the encoded fixed count separate from the open tail.
    """
    row: dict[str, Any] = {}
    a, b, d, n, roles, arg = i.a, i.b, i.d, i.name, i.modes, i.arg
    reads: list[int] = []
    writes: list[int] = []
    uv: list[int] = []
    numbers: list[int] = []
    objects: list[int] = []
    for kind, index in zip(roles, (a, b, arg), strict=True):
        if kind in OBJECTS:
            objects.append(index)
        elif kind == "num":
            numbers.append(index)
        elif kind == "uv":
            uv.append(index)
        elif kind == "var":
            reads.append(index)
        elif kind == "dst":
            writes.append(index)
    if n == "FNEW" and d < len(p.objects):
        obj = p.objects[d]
        if isinstance(obj, Child):
            row["child"] = obj.index
            if obj.index < len(p.children):
                for binding in p.children[obj.index].upvalues:
                    if binding.index is not None:
                        (reads if binding.instack else uv).append(binding.index)
    if n == "TNEW":
        array, bits = tnew_sizes(d)
        row["allocation"] = dict(
            array_slots=array, hash_bits=bits, hash_slots=1 << bits if bits else 0
        )
    elif n == "CAT":
        reads.extend(range(b, arg + 1))
    elif n == "KNIL":
        writes.extend(range(a, min(d + 1, p.stack)))
    elif n in ("CALL", "CALLT", "CALLM", "CALLMT"):
        reads.append(a)
        start = a + 1 + int(bool(flags & FR2))
        spread = n in ("CALLM", "CALLMT")
        fixed = arg if spread else max(0, arg - 1)
        row.update(argument_base=start, fixed_arguments=fixed, open_arguments=spread)
        stop = p.stack if spread else min(p.stack, start + fixed)
        reads.extend(range(start, stop))
        if n in ("CALL", "CALLM"):
            row["result_count"] = b - 1 if b else None
            writes.extend(range(a, min(p.stack, a + b - 1) if b else p.stack))
    elif n == "TSETM":
        reads.extend(range(max(0, a - 1), p.stack))
        if d < len(p.constants):
            bias = p.constants[d]
            if isinstance(bias, (float, int)) and 2**52 < bias < 2**53:
                row["first_index"] = int(bias - 2**52)
    elif n in ("RETM", "RET", "RET0", "RET1"):
        count = {"RET0": 0, "RET1": 1, "RETM": d}.get(n, max(0, d - 1))
        row.update(fixed_returns=count, open_returns=n == "RETM")
        reads.extend(range(a, p.stack if n == "RETM" else min(p.stack, a + count)))
    elif n in ("ITERC", "ITERN", "VARG"):
        if n != "VARG":
            reads.extend(range(max(0, a - 3), a))
        row["result_count"] = b - 1 if b else None
        writes.extend(range(a, min(p.stack, a + b - 1) if b else p.stack))
    elif n in ("FORI", "JFORI", "FORL", "IFORL"):
        reads.extend(range(a, a + 3))
        if n in ("FORI", "JFORI"):
            # String conversion and dual-number normalization can change
            # every internal slot before the visible index is initialized.
            writes.extend(range(a, a + 4))
        else:
            writes.extend((a, a + 3))
    elif n in ("ITERL", "IITERL"):
        reads.append(a)
        writes.append(a - 1)
    elif n == "ISNEXT":
        reads.extend(range(max(0, a - 3), a))
    if n in ("ISNEXT", "ITERN") and a >= 3:
        # The specialized iterator initializes and advances the hidden
        # index in R(A-1). The generic fallback still uses the same inputs.
        row["control_register"] = a - 1
        writes.append(a - 1)
        if n == "ITERN" and b == 2 and a + 1 < p.stack:
            # The fast path copies both key and value even when the loop
            # only requests the key. Do not inflate its source result count.
            row["scratch_register"] = a + 1
            writes.append(a + 1)
    target = i.target + 1 if i.target is not None else None
    row["target"] = target
    if n in ("LOOP", "ILOOP"):
        # A hot-loop hint, with a region end in the displacement field.
        row["region_end"] = target
        row["target"] = None
        flow = "next"
    elif n in ("RETM", "RET", "RET0", "RET1", "CALLMT", "CALLT"):
        flow = "return"
    elif n in ("UCLO", "JMP", "ISNEXT"):
        flow = "jump"
    elif n in ("FORI", "JFORI", "FORL", "IFORL", "ITERL", "IITERL"):
        flow = "branch"
    elif n.startswith("IS") and n not in ("ISTYPE", "ISNUM"):
        flow = "test"
    else:
        flow = "next"
    if n in ("ISTC", "ISFC"):
        row["write_edge"] = dict(kind="execute-next", target=i.pc + 2, registers=(a,))
    elif n in ("ITERL", "IITERL") and a:
        row["write_edge"] = dict(kind="taken", target=target, registers=(a - 1,))
    row.update(
        reads=tuple(dict.fromkeys(reads)),
        writes=tuple(dict.fromkeys(writes)),
        constants=numbers,
        objects=objects,
        upvalues=uv,
        flow=flow,
    )
    return row
