"""Static PUC Lua, LuaJIT and Luau bytecode tools."""

from .assembly import assemble, assembly
from .binary.extractor import Embedded, UnsupportedFormat, scan, unsupported_format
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
from .patterns.browser import pattern_browser
from .patterns.catalog import pattern_catalog
from .patterns.report import compiler_patterns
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
    "UnsupportedFormat",
    "Verification",
    "apply_symbols",
    "assemble",
    "assembly",
    "calls",
    "compare_chunks",
    "compiler_patterns",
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
    "pattern_browser",
    "pattern_catalog",
    "reconstruct",
    "references",
    "scan",
    "symbol_map",
    "unsupported_format",
    "verify",
]
__version__ = "0.7.0"
