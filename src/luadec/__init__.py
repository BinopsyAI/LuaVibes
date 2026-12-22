"""Static PUC Lua and LuaJIT bytecode analysis and source reconstruction."""

from .binary.extractor import Embedded, scan
from .chunk import Chunk, Limits, load, load_luau
from .decompiler import decompile, reconstruct
from .decompiler.result import Diagnostic, Reconstruction
from .disassembler import disassemble, listing
from .errors import ChunkError, LuaError, ReconstructionError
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
    "compare_chunks",
    "decompile",
    "disassemble",
    "functions",
    "listing",
    "load",
    "load_luau",
    "reconstruct",
    "scan",
    "symbol_map",
    "verify",
]
__version__ = "0.3.0"
