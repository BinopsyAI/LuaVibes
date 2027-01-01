"""Pair an original function with its reconstruction without starting its parent."""

from __future__ import annotations

import hashlib
import math
import re
import struct
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

from runtime_engines import HISTORICAL
from runtime_extract import Extractor
from runtime_vm import MAX_BATCH, MAX_INPUT, MAX_PACKET, Reply, run_guest

from luavibes import load, reconstruct
from luavibes.chunk import Chunk
from luavibes.errors import LuaError
from luavibes.inspection.selection import resolve
from luavibes.jit.reader import BITOPS, FFI, FR2


def engine(chunk: Chunk) -> str:
    h = chunk.header
    if h.endian != "little" or h.integral or h.instruction_size != 4:
        raise LuaError("unsupported test ABI")
    if chunk.is_jit and not h.dump_flags & (BITOPS | FFI):
        if chunk.version == "LuaJIT 2.0":
            return "luajit-v2.0"
        if chunk.version == "LuaJIT 2.1":
            return "luajit-v2.1" if h.dump_flags & FR2 else "luajit-fr1"
    if chunk.version in ("5.4", "5.5") and (h.integer_size, h.number_size) == (8, 8):
        return "lua" + chunk.version.replace(".", "")
    if h.size_t == 8 and h.int_size == 4 and h.number_size == 8:
        if chunk.version == "5.2":
            return "lua52"
        if chunk.version == "5.3" and h.integer_size == 8:
            return "lua53"
    if chunk.version == "5.1" and h.int_size == 4:
        if h.variant == "standard" and h.number_size == 8 and h.size_t in (4, 8):
            return "lua51-st32" if h.size_t == 4 else "lua51"
        if h.size_t == 4 and h.variant in ("lnum32", "lnum64") and h.number_size == 8:
            return h.variant
        if h.size_t == 4 and h.variant == "lnum32" and h.number_size == 4:
            return "lnum32-float"
    raise LuaError("no matching isolated interpreter")


MAX_INVOCATIONS = 64
SUBSTITUTES = (
    "nil",
    "false",
    "true",
    "one",
    "object",
    "zero",
    "empty-string",
    "empty-table",
    "iterator",
    "missing",
)


class Input(Enum):
    """Synthetic inputs with no host backing. Each callback records its calls."""

    ENVIRONMENT = "e"
    OBJECT = "o"
    RETURN_NIL = "h0"
    RETURN_TRUE = "h1"
    RETURN_FALSE = "h2"
    RETURN_FIRST = "h3"
    RETURN_MULTIPLE = "h4"
    RETURN_ONE = "h5"


@dataclass(frozen=True, slots=True)
class Returns:
    """A recording callback with a fixed result tuple, including trailing nils."""

    values: tuple[Any, ...]


@dataclass(frozen=True, slots=True)
class CallbackSequence:
    """Successive result tuples. After the last tuple, each call returns nil."""

    steps: tuple[tuple[Any, ...], ...]


@dataclass(frozen=True, slots=True)
class KeyedTable:
    """Ordered Lua assignments. Boolean and numeric keys stay distinct."""

    entries: tuple[tuple[Any, Any], ...]


@dataclass(frozen=True, slots=True)
class TableRef:
    """One-based reference to an input table already entered in this vector."""

    index: int


# These names belong to the guest's built-ins or are deliberately unavailable.
# A fixture can supply ordinary data, never an alternate implementation of the
# guest loader, environment controls, or its computational libraries.
_RESTRICTED = frozenset(
    "debug io os jit ffi package coroutine load loadstring dofile loadfile collectgarbage "
    "getmetatable setmetatable getfenv setfenv _G require module print type select next "
    "pairs ipairs unpack assert error tonumber tostring rawequal rawget rawset math string "
    "table bit".split()
)

# A separate opt-in set of data-only recorder slots. The guest constructs
# fresh tables for these names. No entry dispatches to a real OS or I/O API.
RECORDER_KEYS = (
    "os.time",
    "os.date",
    "os.clock",
    "os.difftime",
    "io.open",
    "io.lines",
    "io.read",
    "io.write",
    "io.close",
    "io.flush",
    "package.seeall",
    "string.split",
    "string.trim",
    "string.__mod",
    "table.find",
    "table.clone",
    # These are append-only wire identifiers. The guest records arguments
    # and uses the supplied tuple, without a handle to the real library.
    "os.getenv",
    "os.remove",
    "os.rename",
    "os.tmpname",
    "os.setlocale",
    "io.input",
    "io.output",
    "io.tmpfile",
    "io.type",
    "os.execute",
    "io.popen",
)
# Reserve the union across writers, even if a particular guest omits a
# function. An extension cannot replace a primitive or enable a loader.
_LIBRARY_MEMBERS = {
    "math": (
        "abs acos asin atan atan2 ceil cos cosh deg exp floor fmod frexp huge ldexp log log10 "
        "max maxinteger min mininteger mod modf pi pow rad random randomseed sin sinh sqrt "
        "tan tanh tointeger type ult"
    ),
    "string": (
        "byte char dump find format gfind gmatch gsub len lower match pack packsize rep "
        "reverse sub unpack upper"
    ),
    "table": (
        "clear concat create foreach foreachi getn insert maxn move new pack remove setn "
        "sort unpack"
    ),
}
_RESERVED_MEMBERS = frozenset(
    (*RECORDER_KEYS, "os.exit", "io.stdin", "io.stdout", "io.stderr")
) | frozenset(
    f"{namespace}.{member}"
    for namespace, members in _LIBRARY_MEMBERS.items()
    for member in members.split()
)


@dataclass(frozen=True, slots=True)
class Fixtures:
    """Typed global values and import results supplied to inert dependency recorders."""

    globals: tuple[tuple[str, Any], ...] = ()
    modules: tuple[tuple[str, Any], ...] = ()
    recorders: tuple[tuple[str, Returns | CallbackSequence], ...] = ()
    extensions: tuple[tuple[str, Returns | CallbackSequence], ...] = ()
    table_prototypes: bool = False
    module_cache: bool = False

    def __post_init__(self) -> None:
        count = len(self.globals) + len(self.modules) + len(self.recorders) + len(self.extensions)
        if type(self.table_prototypes) is not bool or type(self.module_cache) is not bool:
            raise ValueError("table_prototypes and module_cache must be Booleans")
        if count > 64 or not (count or self.table_prototypes or self.module_cache):
            raise ValueError("expected 1 to 64 named fixtures")
        for group in (self.globals, self.modules):
            names = set()
            for name, _ in group:
                if (
                    not isinstance(name, str)
                    or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9.-]{0,127}", name)
                    or name in _RESTRICTED
                    or name in names
                ):
                    raise ValueError("invalid, reserved or duplicate fixture name")
                names.add(name)
        recorded = set()
        for name, result in self.recorders:
            if name not in RECORDER_KEYS or name in recorded:
                raise ValueError("unknown or duplicate recorder")
            if not isinstance(result, (Returns, CallbackSequence)):
                raise ValueError("use $returns or $sequence to describe a recorder")
            recorded.add(name)
        for name, result in self.extensions:
            if (
                not isinstance(name, str)
                or not re.fullmatch(
                    r"(?:os|io|string|table|math)\.[A-Za-z][A-Za-z0-9_]{0,47}", name
                )
                or name in _RESERVED_MEMBERS
                or name in recorded
            ):
                raise ValueError("invalid, reserved or duplicate extension name")
            if not isinstance(result, (Returns, CallbackSequence)):
                raise ValueError("extensions require a fixed result or sequence")
            recorded.add(name)


@dataclass(frozen=True, slots=True)
class Invocation:
    """One call through a result tuple, recorder arguments or an input table."""

    args: tuple[Any, ...]
    result: int = 1
    path: tuple[str | bytes | int, ...] = ()
    from_call: int = 0
    event: int | None = None
    input_table: int | None = None
    method: bool = False

    def __post_init__(self) -> None:
        if type(self.result) is not int or not 1 <= self.result <= 256:
            raise ValueError("invoke result or argument must be a one-based index up to 256")
        if type(self.from_call) is not int or not 0 <= self.from_call < MAX_INVOCATIONS:
            raise ValueError("from_call must name an earlier invocation")
        if self.event is not None:
            if type(self.event) is not int or not 1 <= self.event <= 256:
                raise ValueError("event must be a one-based index up to 256")
            if self.from_call:
                raise ValueError("an event and from_call cannot be combined")
        if self.input_table is not None:
            if type(self.input_table) is not int or not 1 <= self.input_table <= 2048:
                raise ValueError("input_table must be a positive table ordinal up to 2048")
            if self.event is not None or self.from_call or self.result != 1 or not self.path:
                raise ValueError("input_table requires its own nonempty path")
        if type(self.method) is not bool or (self.method and not self.path):
            raise ValueError("method must be a Boolean and requires a nonempty path")
        if self.method and isinstance(self.args, tuple) and len(self.args) > 63:
            raise ValueError("a method accepts up to 63 arguments plus the receiver")
        if not isinstance(self.args, tuple) or len(self.args) > 64:
            raise ValueError("expected up to 64 invocation arguments")
        if (
            not isinstance(self.path, tuple)
            or len(self.path) > 4
            or any(type(k) not in (str, bytes, int) for k in self.path)
        ):
            raise ValueError("invoke path needs up to four string or integer keys")


def value(v: Any, depth: int = 0, seen: dict[int, int] | None = None) -> bytes:
    if depth >= 9:
        raise ValueError("test input too deep")
    if isinstance(v, Input):
        return v.value.encode("ascii") + b"\n"
    if isinstance(v, TableRef):
        if seen is None or type(v.index) is not int or not 1 <= v.index <= len(seen):
            raise ValueError("table reference must identify a current or previous input table")
        return f"r{v.index}\n".encode("ascii")
    if isinstance(v, CallbackSequence):
        if not isinstance(v.steps, tuple) or not 1 <= len(v.steps) <= 64:
            raise ValueError("expected 1 to 64 callback steps")
        if seen is None:
            seen = {}
        data = bytearray(f"q{len(v.steps)}\n".encode("ascii"))
        for step in v.steps:
            if not isinstance(step, tuple) or len(step) > 64:
                raise ValueError("expected up to 64 results per callback step")
            data.extend(f"{len(step)}\n".encode("ascii"))
            for element in step:
                data.extend(value(element, depth + 1, seen))
                if len(data) > MAX_PACKET:
                    raise ValueError("oversize callback sequence")
        return bytes(data)
    if isinstance(v, Returns):
        if len(v.values) > 64:
            raise ValueError("too many synthetic callback results")
        if seen is None:
            seen = {}
        result = bytearray(f"u{len(v.values)}\n".encode("ascii"))
        for item in v.values:
            result.extend(value(item, depth + 1, seen))
            if len(result) > MAX_PACKET:
                raise ValueError("oversize callback data")
        return bytes(result)
    if v is None:
        return b"n\n"
    if isinstance(v, bool):
        return b"t\n" if v else b"f\n"
    if type(v) in (int, float):
        if not math.isfinite(v) or abs(v) > 2**53:
            raise ValueError("unsupported input number")
        return b"d" + str(v).encode("ascii") + b"\n"
    if isinstance(v, str):
        v = v.encode("utf8")
    if isinstance(v, bytes) and len(v) <= 8192:
        return b"s" + v.hex().encode("ascii") + b"\n"
    if isinstance(v, (list, dict, KeyedTable)):
        count = len(v.entries if isinstance(v, KeyedTable) else v)
        if count > 256:
            raise ValueError("too many input table entries")
        if seen is None:
            seen = {}
        if id(v) in seen:
            return f"r{seen[id(v)]}\n".encode("ascii")
        seen[id(v)] = len(seen) + 1
        buf = bytearray(f"m{count}\n".encode("ascii"))
        keys = set()
        entries = (
            v.entries
            if isinstance(v, KeyedTable)
            else v.items()
            if isinstance(v, dict)
            else enumerate(v, 1)
        )
        for k, item in entries:
            if not isinstance(k, (bytes, str, int, bool, TableRef)):
                raise ValueError("unsupported input key")
            key = value(k, depth + 1, seen)
            if key in keys:
                raise ValueError("duplicate encoded table key")
            keys.add(key)
            buf.extend(key)
            buf.extend(value(item, depth + 1, seen))
            if len(buf) > MAX_PACKET:
                raise ValueError("oversize test table")
        return bytes(buf)
    raise ValueError("unsupported input type")


def packet(
    mode: str,
    body: bytes,
    params: list[Any],
    *,
    captures: list[Any] | None = None,
    wide: bool = False,
    repeats: int = 1,
    libraries: bool = False,
    substitutes: str | None = None,
    invoke: tuple[Invocation, ...] = (),
    fixtures: Fixtures | None = None,
    mock_results: tuple[Returns | None, ...] = (),
    random_seed: int | None = None,
    allow_global_writes: bool = False,
) -> bytes:
    if type(allow_global_writes) is not bool or (mode == "C" and allow_global_writes):
        raise ValueError("allow_global_writes requires a Boolean on an execution packet")
    if (
        mode not in ("B", "S", "M", "T", "C", "R")
        or not 0 < len(body) <= MAX_PACKET
        or len(params) > 64
    ):
        raise ValueError("invalid differential test input")
    if (mode in ("B", "M", "R")) != body.startswith(b"\x1b"):
        raise ValueError("wrong test encoding")
    header = f"{mode}\n{len(body)}\n".encode("ascii")
    buf = bytearray(header + body + f"{len(params)}\n".encode("ascii"))
    if len(buf) > MAX_PACKET:
        raise ValueError("oversize test input")
    seen: dict[int, int] = {}
    for arg in params:
        buf.extend(value(arg, seen=seen))
        if len(buf) > MAX_PACKET:
            raise ValueError("oversize test input")
    bindings = captures or []
    if (
        len(bindings) > 255
        or not 1 <= repeats <= 4
        or (mode in ("M", "T") and (bindings or repeats != 1))
    ):
        raise ValueError("invalid capture or repeat count")
    if invoke and (len(invoke) > MAX_INVOCATIONS or repeats != 1 or mode == "C"):
        raise ValueError(f"use up to {MAX_INVOCATIONS} invocations after a single test call")
    if (
        bindings
        or repeats != 1
        or libraries
        or wide
        or substitutes is not None
        or invoke
        or allow_global_writes
    ):
        buf.extend(f"O {len(bindings)} {repeats} {int(libraries)} {int(wide)}\n".encode("ascii"))
        for binding in bindings:
            buf.extend(value(binding, seen=seen))
            if len(buf) > MAX_PACKET:
                raise ValueError("oversize captures")
    if substitutes is not None:
        if substitutes not in SUBSTITUTES:
            raise ValueError("unknown substitute behavior")
        buf.extend(f"D{SUBSTITUTES.index(substitutes)}\n".encode("ascii"))
    if fixtures is not None:
        if not isinstance(fixtures, Fixtures) or substitutes is None or mode == "C":
            raise ValueError("named fixtures require an explicit substitute policy")
        if fixtures.globals or fixtures.modules:
            buf.extend(f"F {len(fixtures.globals)} {len(fixtures.modules)}\n".encode("ascii"))
        for name, data in (*fixtures.globals, *fixtures.modules):
            buf.extend(value(name, seen=seen))
            buf.extend(value(data, seen=seen))
            if len(buf) > MAX_PACKET:
                raise ValueError("oversize fixture data")
        if fixtures.recorders:
            buf.extend(f"L{len(fixtures.recorders)}\n".encode("ascii"))
            for name, result in fixtures.recorders:
                if name.startswith(("string.", "table.")) and not libraries:
                    raise ValueError("string and table recorders require libraries")
                buf.extend(f"{RECORDER_KEYS.index(name) + 1}\n".encode("ascii"))
                buf.extend(value(result, seen=seen))
                if len(buf) > MAX_PACKET:
                    raise ValueError("oversize recorder data")
        if fixtures.extensions:
            # Keep the numbered recorder slots stable. Explicit extra
            # members are names on synthetic tables, never dispatch keys.
            buf.extend(f"X{len(fixtures.extensions)}\n".encode("ascii"))
            for name, result in fixtures.extensions:
                if name.partition(".")[0] in _LIBRARY_MEMBERS and not libraries:
                    raise ValueError("string, table and math extensions require libraries")
                buf.extend(value(name, seen=seen))
                buf.extend(value(result, seen=seen))
                if len(buf) > MAX_PACKET:
                    raise ValueError("oversize extension data")
        if fixtures.table_prototypes or fixtures.module_cache:
            flags = int(fixtures.table_prototypes) + 2 * int(fixtures.module_cache)
            buf.extend(f"Y{flags}\n".encode("ascii"))
    if mock_results:
        if substitutes is None or mode == "C" or len(mock_results) > 64:
            raise ValueError("use up to 64 mock results with an explicit substitute policy")
        buf.extend(f"P{len(mock_results)}\n".encode("ascii"))
        for row in mock_results:
            if row is None:
                buf.extend(b"-\n")
                continue
            if not isinstance(row, Returns) or len(row.values) > 64:
                raise ValueError("each mock result must have at most 64 values")
            buf.extend(f"{len(row.values)}\n".encode("ascii"))
            for v in row.values:
                buf.extend(value(v, seen=seen))
                if len(buf) > MAX_PACKET:
                    raise ValueError("oversize mock result data")
    if random_seed is not None:
        if (
            not libraries
            or mode == "C"
            or type(random_seed) is not int
            or not 0 <= random_seed <= 65535
        ):
            raise ValueError("random_seed requires libraries and an integer from 0 to 65535")
        buf.extend(f"J{random_seed}\n".encode("ascii"))
    if allow_global_writes:
        buf.extend(b"G\n")
    if invoke:
        supplied = len(seen)
        buf.extend(f"V{len(invoke)}\n".encode("ascii"))
        for number, call in enumerate(invoke, 1):
            if not isinstance(call, Invocation):
                raise ValueError("expected a closure invocation")
            if call.from_call >= number:
                raise ValueError("from_call must name an earlier invocation")
            if call.method:
                buf.extend(b"M ")
            if call.input_table is not None:
                if call.input_table > supplied:
                    raise ValueError("input_table must refer to a table supplied before invoke")
                buf.extend(f"T {call.input_table} ".encode("ascii"))
            elif call.event is not None:
                buf.extend(f"E {call.event} ".encode("ascii"))
            elif call.from_call:
                buf.extend(f"R {call.from_call} ".encode("ascii"))
            buf.extend(f"{call.result} {len(call.path)} {len(call.args)}\n".encode("ascii"))
            for item in (*call.path, *call.args):
                buf.extend(value(item, seen=seen))
                if len(buf) > MAX_PACKET:
                    raise ValueError("oversize invocation data")
    if len(buf) > MAX_PACKET:
        raise ValueError("oversize test input")
    return bytes(buf)


@dataclass(frozen=True, slots=True)
class Pair:
    profile: str
    original: bytes
    source: bytes

    capture_count: int = 0
    capture_table: bool = False
    module: bool = False
    serialized: bool = False
    jit_live_tables: bool = False
    needs_padding: bool = False
    capture_layout: bool = False

    def packets(
        self,
        args: list[Any],
        *,
        captures: list[Any] | None = None,
        repeats: int = 1,
        libraries: bool = False,
        substitutes: str | None = None,
        invoke: tuple[Invocation, ...] = (),
        fixtures: Fixtures | None = None,
        mock_results: tuple[Returns | None, ...] = (),
        random_seed: int | None = None,
        allow_global_writes: bool = False,
    ) -> tuple[bytes, bytes]:
        if len(captures or []) != self.capture_count:
            raise ValueError("supply one synthetic value per upvalue")
        if self.needs_padding and not libraries:
            raise ValueError("live LuaJIT table padding needs --libraries for standard functions")

        def make(mode: str, body: bytes) -> bytes:
            return packet(
                mode,
                body,
                args,
                captures=captures,
                wide=self.capture_table,
                repeats=repeats,
                libraries=libraries,
                substitutes=substitutes,
                invoke=invoke,
                fixtures=fixtures,
                mock_results=mock_results,
                random_seed=random_seed,
                allow_global_writes=allow_global_writes,
            )

        if self.module:
            return make("M", self.original), make("M" if self.serialized else "T", self.source)
        return make("B", self.original), make("R" if self.serialized else "S", self.source)


def recompile(pair: Pair, writer: str | None = None) -> Pair:
    """Compile the recovered text in a guest, keeping the execution engine fixed."""
    if pair.serialized:
        raise ValueError("expected a source pair")
    selected = writer or pair.profile
    if selected != pair.profile:
        variant = HISTORICAL.get(selected)
        if not variant:
            raise ValueError("unknown historical writer")
        history, fr2 = variant
        if history.dump_revision == 1:
            expected = "luajit-v2.0"
        else:
            expected = "luajit-v2.1" if fr2 else "luajit-fr1"
        if expected != pair.profile:
            raise ValueError("writer does not match the dump version and frame layout")
    reply = run_guest(selected, [packet("C", pair.source, [])])[0]
    if reply.status or not reply.output.startswith(b"\x1b"):
        raise ValueError("the guest could not produce a bounded dump of this source")
    stored = load(reply.output)
    if stored.length != len(reply.output) or engine(stored) != pair.profile:
        raise ValueError("guest returned an incompatible dump")
    return replace(pair, source=reply.output, serialized=True)


def prepare(
    data: bytes | Extractor,
    function: str,
    *,
    infer_names: bool = False,
    use_patterns: bool = True,
    allow_captures: bool = False,
    module: bool = False,
    jit_live_tables: bool = False,
    capture_layout: bool = False,
) -> Pair:
    """Select one leaf/subtree, or explicitly opt in to module initialization."""
    extractor = data if isinstance(data, Extractor) else Extractor(data)
    c = extractor.chunk
    path, p = resolve(c, function)
    if (path == "main") != module:
        raise LuaError("module execution must be explicitly requested for the root only")
    if module:
        # For 5.2+ the VM supplies the main chunk's environment. Never
        # silently bind arbitrary user upvalues to the host environment.
        if len(p.upvalues) > int(not c.is_jit and c.version >= "5.2") or p.params:
            raise LuaError("root is not a self-contained module")
    elif p.upvalues and not allow_captures:
        raise LuaError("the selected function has external captures")
    profile = engine(c)
    original = extractor.extract(path, allow_captures=allow_captures or module)
    if c.header.variant == "compact54-le":
        # Restore the two ABI check numbers expected by stock Lua 5.4.
        # The executable function and the upvalue count stay untouched.
        original = original[:15] + struct.pack("<qd", 0x5678, 370.5) + original[16:]
        unpacked = load(original)
        if (
            unpacked.length != len(original)
            or unpacked.header.variant != "standard"
            or unpacked.main.code != p.code
        ):
            raise LuaError("could not normalize compact 5.4 header")
    r = reconstruct(
        c,
        function=None if module else path,
        strict=True,
        source_map=False,
        infer_names=infer_names,
        use_patterns=use_patterns,
        capture_layout=capture_layout,
    )
    # Default output must already pass strict recovery. The live variant
    # can use standard guest functions to reproduce an open table tail.
    live = jit_live_tables and any(
        d.code
        in (
            "template-iteration",
            "template-nesting",
            "jit-open-holes",
            "jit-record-order",
            "jit-record-tail",
        )
        for d in r.diagnostics
    )
    if live:
        r = reconstruct(
            c,
            function=None if module else path,
            source_map=False,
            infer_names=infer_names,
            use_patterns=use_patterns,
            jit_live_tables=True,
            capture_layout=capture_layout,
        )
        for issue in r.diagnostics:
            if issue.severity == "warning" and issue.code != "jit-live-helper":
                raise LuaError(str(issue))
    count = 0 if module else len(p.upvalues)
    if (not r.capture_table and len(r.captures) != count) or (r.capture_table and not count):
        raise LuaError("capture layout differs from the selected prototype")
    return Pair(
        profile,
        original,
        (r.source + "\n").encode(),
        count,
        r.capture_table,
        module,
        jit_live_tables=live,
        needs_padding=live and any(d.code == "jit-live-helper" for d in r.diagnostics),
        capture_layout=r.capture_layout,
    )


def unencoded_result(r: Reply) -> int | None:
    """Arity of a completed call whose output graph could not be compared."""
    if not r.status and (m := re.match(rb"unsupported-result\|([0-9]{1,9})\|", r.output)):
        return int(m[1])
    return None


def outcome(r: Reply) -> str:
    if r.status in (152, 301):
        return "timeout"
    if r.status == 302:
        return "output-limit"
    if r.status:
        return "worker-error"
    status, sep, payload = r.output.partition(b"|")
    if status == b"ok" and sep:
        return "ok"
    if status == b"error" and sep:
        return "error"
    if status == b"opaque" and sep:
        return "opaque"
    if status == b"unavailable" and sep:
        return "unavailable"
    if status == b"blocked" and (not sep or payload):
        return "blocked"
    if status == b"event-limit" and (not sep or payload):
        return "event-limit"
    if status == b"limit" and (not sep or payload):
        return "timeout"
    if (
        r.output == b"unsupported"
        or (status == b"unsupported" and sep and payload)
        or unencoded_result(r) is not None
    ):
        return "unsupported"
    return "invalid"


def failure_steps(reply: Reply) -> tuple[list[bytes], bytes] | None:
    """Return completed calls and effects of the failing call, if recorded."""
    fields = reply.output.split(b"|", 2)
    if len(fields) != 3 or fields[0] != b"error" or not fields[2]:
        return None
    # User strings are hex encoded. Only the driver emits delimiters.
    *completed, effects = fields[2].split(b";")
    return completed, effects


def completed_steps(reply: Reply) -> list[bytes]:
    """Keep the visible prefix even when a later return path cannot be resolved."""
    if outcome(reply) in ("ok", "opaque", "unavailable"):
        return reply.output.partition(b"|")[2].split(b";")
    if unencoded_result(reply) is not None:
        prior = reply.output.split(b"|", 2)[2]
        return prior.split(b";") if prior else []
    if (
        not reply.status
        and outcome(reply) in ("unsupported", "timeout", "blocked", "event-limit")
        and b"|" in reply.output
    ):
        return reply.output.partition(b"|")[2].split(b";")
    failed = failure_steps(reply)
    return failed[0] if failed else []


def _contradicts_result(
    incomplete: Reply, position: int, peer: Reply, completed: list[bytes]
) -> bool:
    count = unencoded_result(incomplete)
    if count is None:
        return False
    if position < len(completed):
        match = re.match(rb"([0-9]{1,3}):", completed[position])
        return bool(match and count != int(match[1]))
    if outcome(peer) == "error" and failure_steps(peer) is not None:
        # The peer failed before or at the call known to have returned.
        return True
    other = unencoded_result(peer)
    return position == len(completed) and other is not None and count != other


def compare(left: Reply, right: Reply) -> str:
    a, b = outcome(left), outcome(right)
    if a == "ok" and b == "ok":
        return "behavior-match" if left.output == right.output else "behavior-mismatch"
    returned = ("ok", "opaque")
    if (a in returned and b == "error") or (b in returned and a == "error"):
        return "behavior-mismatch"
    if a == b == "error":
        # Exceptions alone are inconclusive. A caller can still observe
        # distinct argument mutations or callback traces before the error.
        prior, after = failure_steps(left), failure_steps(right)
        if prior is not None and after is not None:
            if prior[0] != after[0]:
                return "behavior-mismatch"
            if b"?" not in (prior[1], after[1]) and prior[1] != after[1]:
                return "behavior-mismatch"
    if (
        a in returned
        and b in returned
        and left.output.partition(b"|")[2] != right.output.partition(b"|")[2]
    ):
        # An omitted callback body precludes an equality claim. Other
        # fields in the deterministic projection can still disagree.
        return "behavior-mismatch"
    stopped = {a, b} & {"timeout", "blocked", "event-limit"}
    if stopped or "unavailable" in (a, b) or "unsupported" in (a, b):
        first, second = completed_steps(left), completed_steps(right)
        width = min(len(first), len(second))
        if first[:width] != second[:width]:
            return "behavior-mismatch"
        if "timeout" in stopped:
            return "timeout"
        if _contradicts_result(left, len(first), right, second) or _contradicts_result(
            right, len(second), left, first
        ):
            return "behavior-mismatch"
        return "unsupported"
    if "output-limit" in (a, b):
        return "unsupported"
    return "inconclusive"


def fingerprint(r: Reply) -> str:
    return hashlib.sha256(str(r.status).encode() + b"\0" + r.output).hexdigest()


def execute_pairs(profile: str, packets: list[tuple[bytes, bytes]]) -> list[tuple[Reply, Reply]]:
    result: list[tuple[Reply, Reply]] = []
    batch: list[bytes] = []

    def flush() -> None:
        if not batch:
            return
        replies = run_guest(profile, batch)
        result.extend(zip(replies[::2], replies[1::2], strict=True))
        batch.clear()

    size = 0
    for a, b in packets:
        if len(batch) + 2 > MAX_BATCH or size + len(a) + len(b) > MAX_INPUT:
            flush()
            size = 0
        batch.extend([a, b])
        size += len(a) + len(b)
    flush()
    return result
