"""Recreate the enclosing register and upvalue slots of a detached function."""

from __future__ import annotations

from dataclasses import dataclass

from ..chunk.prototype import Chunk
from ..errors import ReconstructionError
from .names import ChunkNames


@dataclass(frozen=True)
class CaptureLayout:
    parameters: list[str]
    setup: list[str]


def layout(chunk: Chunk, names: list[str], scope: ChunkNames) -> CaptureLayout:
    """Bind caller-supplied values in wire order, then recreate the lexical parent.

    The immediate parent owns the in-stack locals. It imports the other
    cells from the factory in descriptor order, independently of the order
    in which the selected function references those cells.
    """
    if not chunk.is_jit and chunk.version not in ("5.2", "5.3", "5.4", "5.5"):
        raise ReconstructionError("capture layout requires Lua 5.2 through 5.5 or LuaJIT")
    descriptors = chunk.main.upvalues
    if not descriptors or len(descriptors) != len(names):
        raise ReconstructionError("capture layout requires a selected function with upvalues")
    stack: dict[int, tuple[str, str, int]] = {}
    inherited: dict[int, str] = {}
    inputs = []
    setup = []
    for n, (uv, name) in enumerate(zip(descriptors, names, strict=True)):
        const = chunk.version in ("5.4", "5.5") and uv.kind == 1
        if (
            uv.instack is None
            or uv.index is None
            or uv.index < 0
            or (not const and uv.kind not in ((0, 1) if chunk.is_jit and uv.instack else (0,)))
        ):
            raise ReconstructionError("capture layout cannot represent this descriptor")
        if uv.index in (stack if uv.instack else inherited):
            raise ReconstructionError("capture layout requires distinct parent slots")
        if uv.instack or const:
            argument = scope.reserve(f"capture_{n}")
        else:
            argument = name
        inputs.append(argument)
        if uv.instack:
            stack[uv.index] = (name, argument, uv.kind)
        else:
            if const:
                setup.append(f"  local {name} <const> = {argument}")
            inherited[uv.index] = name
    registers = max(stack, default=-1) + 1
    imports = max(inherited, default=-1) + 1
    # The outer factory and the immediate parent have independent limits.
    # The latter imports both the inherited cells and the inputs for locals.
    width = max(imports, len(inputs))
    if registers > 200 or width + len(setup) > 200 or (chunk.is_jit and width > 60):
        raise ReconstructionError("capture layout exceeds the compiler's lexical limits")
    if inherited:
        missing = []
        # Read stack inputs in unused inherited positions. Otherwise a
        # sparse inherited bank can exhaust the parent's upvalue budget
        # before its local initializers have been compiled.
        available = iter(argument for _, argument, _ in stack.values())
        for slot in range(imports):
            if slot not in inherited:
                if (value := next(available, None)) is not None:
                    inherited[slot] = value
                    continue
                gap = scope.reserve(f"unused_capture_{slot}")
                inherited[slot] = gap
                missing.append(gap)
        if missing:
            setup.append("  local " + ", ".join(missing))
    setup.append("  return (function()")
    if inherited:
        dummy = scope.reserve("capture_order")
        refs = ", ".join(inherited[slot] for slot in range(imports))
        setup.append(f"    do local {dummy} = {refs} end")
    padding = []
    for slot in range(registers):
        if slot not in stack:
            padding.append(scope.reserve(f"unused_slot_{slot}"))
            continue
        if padding:
            setup.append("    local " + ", ".join(padding))
            padding.clear()
        name, argument, kind = stack[slot]
        if chunk.is_jit and not kind:
            # A later assignment in the original parent can mark an
            # otherwise read-only capture as mutable in the JIT dump.
            setup.extend((f"    local {name}", f"    {name} = {argument}"))
        elif not chunk.is_jit and kind == 1:
            setup.append(f"    local {name} <const> = {argument}")
        else:
            setup.append(f"    local {name} = {argument}")
    return CaptureLayout(inputs, setup)
