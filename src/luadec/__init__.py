"""Static PUC Lua and LuaJIT bytecode analysis and source reconstruction."""

from .assembly import assemble, assembly
from .binary.extractor import Embedded, scan
from .chunk import Chunk, Limits, load, load_luau
from .decompiler import decompile, reconstruct
from .decompiler.result import Diagnostic, Reconstruction
from .disassembler import disassemble, listing
from .errors import ChunkError, LuaError, ReconstructionError
from .inspection.diff import difference
from .inspection.explorer import explorer
from .inspection.flow import control_flow, graphviz
from .inspection.locals import lifetimes
from .inspection.references import calls, constants, references
from .inspection.selection import functions
from .opcodes import OpcodeTable
from .symbols import apply_symbols, symbol_map
from .verify import Verification, compare_chunks, verify

__all__ = [
    "Chunk",
    "ChunkError",
    "Diagnostic",
    "Embedded",
    "Limits",
    "LuaError",
    "OpcodeTable",
    "Reconstruction",
    "ReconstructionError",
    "Verification",
    "apply_symbols",
    "assemble",
    "assembly",
    "calls",
    "compare_chunks",
    "constants",
    "control_flow",
    "decompile",
    "difference",
    "disassemble",
    "explorer",
    "functions",
    "graphviz",
    "lifetimes",
    "listing",
    "load",
    "load_luau",
    "reconstruct",
    "references",
    "scan",
    "symbol_map",
    "verify",
]
__version__ = "0.3.0"
