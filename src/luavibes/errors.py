"""Errors safe to report to a CLI user."""


class LuaError(ValueError):
    """Invalid input or unsupported Lua representation."""


class ChunkError(LuaError):
    """Invalid bytecode at a specific file offset."""


class ReconstructionError(LuaError):
    """The input cannot be reconstructed without risking a semantic change."""
