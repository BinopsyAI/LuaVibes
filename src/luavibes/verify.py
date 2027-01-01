"""Compile recovered text in an isolated process and compare the two chunk trees.

No input dump is sent to a VM. The optional LuaJIT driver only parses text
and serializes the resulting function. It never calls that function.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from .analysis.cfg import Graph, graph
from .analysis.ssa import SSA, Value, analyze
from .binary.extractor import validate_references
from .chunk import Chunk, load
from .chunk.prototype import Constant, Prototype
from .comparison import changes, compatible, scalar, table_layout_changes
from .decompiler.result import Reconstruction
from .errors import LuaError, ReconstructionError
from .folding import Key, folded_booleans
from .ir import delayed_lookup, list_offset
from .jit.opcodes import PRIMITIVES, Op, decode
from .jit.profiles import HISTORY, Writer
from .jit.reader import FR2, CData, JitPrototype, Table
from .luau import LuauChunk
from .luau.profiles import PROFILES
from .opcodes import TABLES, Instruction, OpcodeTable
from .opcodes.tables import BINARY

_LIMIT = 64 * 1024 * 1024
_JIT_DRIVER = (
    'local s=io.read("*a"); assert(s:byte(1)~=27);'
    'local f,e=loadstring(s,"=recovered");'
    "if not f then io.stderr:write(e); os.exit(1) end;"
    # LuaJIT 2.1 randomizes hash iteration by default. Deterministic
    # emission retains debug records and stabilizes template pair order.
    # 2.0 treats a nonempty string as a request to strip debug data.
    'io.write(string.dump(f,jit and jit.version_num>=20100 and "d" or false))'
)


@dataclass(frozen=True, slots=True)
class Verification:
    status: str
    message: str
    compiler: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.status in ("exact", "structural")

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "passed": self.passed, "executed": False}


class _Failure(LuaError):
    def __init__(self, status: str, reason: str):
        super().__init__(reason)
        self.status = status


def _profile(c: Chunk) -> str:
    h = c.header
    if c.is_luau:
        return c.version
    if c.is_jit:
        return c.version + (" FR2" if h.dump_flags & FR2 else " FR1")
    return f"Lua {c.version} {h.variant} (integer={h.integer_size}, number={h.number_size}, integral={h.integral})"


def _compiler_root() -> Path | None:
    if not sys.platform.startswith("linux"):
        return None
    configured = os.environ.get("LUAVIBES_COMPILER_ROOT")
    if configured:
        return Path(configured).resolve()
    pkg = Path(__file__).resolve().parent
    return pkg.parent.parent if pkg.parent.name == "src" else None


def jit_history_files() -> tuple[Path, ...]:
    """Files that a history run must protect, even when a probe fails."""
    root = _compiler_root()
    if root is None:
        return ()
    variants = ["luajit-v2.0", "luajit-fr1", "luajit-v2.1"]
    variants.extend(w.variant(fr2) for w in HISTORY for fr2 in w.frame_modes)
    return tuple(
        root / ".cache/dialects" / name / filename
        for name in variants
        for filename in ("luajit", "build.json")
    )


def _historical_program(writer: Writer, fr2: bool) -> tuple[Path, str]:
    """Historical references are optional local builds, never PATH lookups."""
    root = _compiler_root()
    if root is None:
        raise _Failure("unavailable", "no trusted LuaJIT reference build root")
    name = writer.variant(fr2)
    directory = root / ".cache/dialects" / name
    program = directory / "luajit"
    receipt = directory / "build.json"
    if not receipt.is_file() or not program.is_file():
        raise _Failure(
            "unavailable", f"missing {name}, build with tools/build_dialects.py --jit-history"
        )
    try:
        record = json.loads(receipt.read_text())
        if not isinstance(record, dict) or not writer.matches(record, fr2):
            raise _Failure("incompatible", f"unexpected version, source or build flags for {name}")
        with program.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if record["files"]["luajit"] != digest:
            raise _Failure("unavailable", f"{name} checksum differs from its build record")
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise _Failure("unavailable", f"invalid {name} build record") from exc
    return program.resolve(), digest


def _lnum_float_program(c: Chunk) -> Path:
    h = c.header
    if (
        h.version,
        h.variant,
        h.endian,
        h.int_size,
        h.size_t,
        h.instruction_size,
        h.integer_size,
    ) != ("5.1", "lnum32", "little", 4, 4, 4, 4) or h.integral:
        raise _Failure(
            "incompatible", f"unsupported compiler layout for {_profile(c)}, use --compiler PATH"
        )
    root = _compiler_root()
    if root is None or os.uname().machine != "x86_64":
        raise _Failure("unavailable", "no local x86-64 LNUM32 float compiler, use --compiler PATH")
    directory = root / ".cache/runtime7/engines/lnum32-float"
    program = directory / "luac"
    receipt = directory / "build.json"
    if not receipt.is_file() or not program.is_file() or not os.access(program, os.X_OK):
        raise _Failure(
            "unavailable",
            "missing LNUM32 float compiler or build record, "
            "prepare with tools/runtime_engines.py lnum32-float or use --compiler PATH",
        )
    try:
        record = json.loads(receipt.read_text())
        if (
            record["profile"] != "lnum32-float"
            or record["target"]["name"] != "x86_64"
            or record["flags"]
            != "-O2 -std=gnu99 -DLUA_USE_POSIX -DLNUM_INT32 -DLNUM_FLOAT -march=x86-64"
        ):
            raise _Failure("incompatible", "unexpected LNUM32 float compiler build metadata")
        with program.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if record["luac_sha256"] != digest:
            raise _Failure("unavailable", "compiler checksum differs from its build record")
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise _Failure("unavailable", "invalid LNUM32 float compiler build record") from exc
    return program.resolve()


def _program(c: Chunk, explicit: str | Path | None) -> Path:
    return next(_programs(c, explicit))


def _programs(c: Chunk, explicit: str | Path | None) -> Iterator[Path]:
    """An explicit or pinned build is authoritative. PATH aliases may differ in ABI."""
    if explicit is not None:
        p = Path(explicit).resolve()
        if not p.is_file() or not os.access(p, os.X_OK):
            raise _Failure("unavailable", f"compiler is missing or not executable: {p}")
        yield p
        return
    if c.header.variant.startswith("lnum") and c.header.number_size == 4:
        yield _lnum_float_program(c)
        return
    # Only consider the project's own checksummed native build or tools
    # on an absolute PATH entry. Never search next to an input by default.
    root = _compiler_root()
    if root is not None:
        version = c.version
        machine = os.uname().machine
        arch = {"i386": "x86", "i686": "x86", "armv7l": "armv7"}.get(machine, machine)
        if isinstance(c, LuauChunk):
            if c.revision not in PROFILES:
                raise _Failure("incompatible", "unsupported Luau compiler profile")
            directory = root / ".cache/luau" / PROFILES[c.revision][0]
            name, key = "compile", "binary"
        elif c.is_jit or c.header.variant.startswith("lnum"):
            variant = c.header.variant
            if c.is_jit:
                variant = (
                    "luajit-v2.0"
                    if c.version == "LuaJIT 2.0"
                    else ("luajit-v2.1" if c.header.dump_flags & FR2 else "luajit-fr1")
                )
            directory = root / ".cache/dialects" / variant
            name, key = ("luajit" if c.is_jit else "luac"), "files"
        elif c.header.numeric32:
            directory = root / ".cache/numeric" / arch / version
            name, key = "luac", "sha256"
        elif c.is_stack or version == "5.0":
            legacy = {"2.5-3.0": "3.0", "3.2": "3.2.2", "4.0": "4.0.1", "5.0": "5.0.3"}.get(
                version, version
            )
            if legacy == "2.4" and arch == "x86_64":
                arch = "x86"
            directory = root / ".cache/legacy" / arch / legacy
            name, key = "luac", "sha256"
        else:
            directory = root / "artifacts" / arch / version
            name, key = "luac", "sha256"
        receipt = directory / "build.json"
        candidate = directory / name
        if candidate.is_file() and receipt.is_file():
            try:
                record = json.loads(receipt.read_text())[key]
                expected = record if c.is_luau else record[name]
                with candidate.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                        raise _Failure(
                            "unavailable", "compiler checksum differs from its build record"
                        )
            except (KeyError, TypeError, json.JSONDecodeError) as exc:
                raise _Failure("unavailable", "invalid compiler build record") from exc
            yield candidate.resolve()
            return
        if os.environ.get("LUAVIBES_COMPILER_ROOT"):
            raise _Failure(
                "unavailable", f"missing compiler or build record for {_profile(c)} under {root}"
            )
    commands = (
        ("luau-compile",)
        if c.is_luau
        else ("luajit-" + c.version.split()[-1], "luajit")
        if c.is_jit
        else (f"luac{c.version}", f"luac-{c.version}", "luac" + c.version.replace(".", ""), "luac")
    )
    path = os.pathsep.join(s for s in os.get_exec_path() if Path(s).is_absolute())
    seen: set[Path] = set()
    for name in commands:
        found = shutil.which(name, path=path)
        if found:
            program = Path(found).resolve()
            if program not in seen:
                seen.add(program)
                yield program
    if not seen:
        raise _Failure("unavailable", f"no compiler for {_profile(c)}, use --compiler PATH")


def _feedback_flag(chunk: LuauChunk) -> bool:
    # Cost zero is still an explicitly stored inlining cost.
    return chunk.revision in (12, 13) and any(
        p.feedback or p.cost is not None for p in chunk.prototypes
    )


def _compile(
    program: Path,
    source: bytes,
    jit: bool,
    timeout: float,
    luau: LuauChunk | None = None,
    optimization: int = 1,
    coverage: int = 0,
    *,
    stack: Chunk | None = None,
) -> Chunk:
    if b"\x00" in source or source.lstrip().startswith((b"\x1b", b"#!", b"\xef\xbb\xbf")):
        raise _Failure(
            "invalid-source", "expected generated Lua text without binary or loader prefixes"
        )
    cmd = [str(program), *(["-joff", "-e", _JIT_DRIVER] if jit else ["-o", "-", "-"])]
    if stack is not None:
        # Early luac treats '-' as a literal output filename and several
        # versions reject the same name for both input and output.
        flags = []
        if stack.version == "3.2" and stack.header.number_size:
            flags.append("-n")
        if stack.version < "4" and not stack.stripped:
            flags.append("-d")
        cmd = [str(program), *flags, "-o", "rebuilt.luac", "-"]
    if luau:
        # The local reference builder uses explicit revision switches. The
        # standalone upstream command uses its own build's default dialect.
        debug = "0" if luau.stripped else "2" if any(p.locals for _, p in luau.main.walk()) else "1"
        if program.name in ("compile", "compile.exe"):
            flag = PROFILES[luau.revision][1]
            cmd = [str(program), str(optimization), debug, str(coverage), *([flag] if flag else [])]
            if _feedback_flag(luau):
                cmd.append("LuauEmitCallFeedback")
        else:
            cmd = [str(program), "--binary", f"-O{optimization}", "-g" + debug, "-"]
    limited = sys.platform.startswith("linux") and os.path.isfile("/usr/bin/prlimit")
    if limited:
        import resource

        def ceiling(kind: int, requested: int) -> int:
            # Never try to raise inherited limits. A surrounding job can
            # have a smaller soft or hard limit than the compiler default.
            soft, hard = resource.getrlimit(kind)
            return min(x for x in (requested, soft, hard) if x != resource.RLIM_INFINITY)

        cmd = [
            "/usr/bin/prlimit",
            f"--cpu={ceiling(resource.RLIMIT_CPU, max(1, math.ceil(timeout)))}",
            f"--as={ceiling(resource.RLIMIT_AS, 1024**3)}",
            f"--fsize={ceiling(resource.RLIMIT_FSIZE, _LIMIT)}",
            "--core=0",
            "--",
            *cmd,
        ]
    env = {"PATH": os.defpath, "LC_ALL": "C"}
    if os.name == "nt":
        env["SystemRoot"] = os.environ.get("SystemRoot", "")
    with (
        tempfile.TemporaryDirectory(prefix="luavibes-") as cwd,
        tempfile.TemporaryFile() as out,
        tempfile.TemporaryFile() as err,
    ):
        with subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=out,
            stderr=err,
            start_new_session=os.name == "posix",
        ) as proc:
            try:
                proc.communicate(source, timeout=timeout)
            except subprocess.TimeoutExpired as exc:
                if os.name == "posix":
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    proc.kill()
                proc.wait()
                raise _Failure("timeout", f"compiler exceeded {timeout:g} seconds") from exc
        if proc.returncode:
            err.seek(0)
            detail = err.read(1000).decode("utf8", "replace").strip()
            if proc.returncode < 0:
                raise _Failure("compiler-stopped", f"compiler stopped by signal {-proc.returncode}")
            raise _Failure("compiler-error", detail or f"compiler exited {proc.returncode}")
        out.seek(0)
        binary = out.read(_LIMIT + 1)
        # 5.0 treats the argument to -o literally, including a single "-".
        legacy = Path(cwd) / ("rebuilt.luac" if stack else "-")
        if not binary and not jit and not luau and legacy.is_file() and not legacy.is_symlink():
            with legacy.open("rb") as file:
                binary = file.read(_LIMIT + 1)
        if len(binary) > _LIMIT:
            raise _Failure("compiler-error", "compiler output exceeds size limit")
    try:
        rebuilt = load(binary, version="luau" if luau else None)
        if rebuilt.offset or rebuilt.length != len(binary):
            raise LuaError("expected exactly one compiled chunk")
        validate_references(rebuilt)
    except LuaError as exc:
        raise _Failure("invalid-output", f"invalid compiler output: {exc}") from exc
    return rebuilt


def _arity(c: Chunk, p: Prototype) -> tuple[int, bool]:
    return p.params, p.variadic(c.version)


@dataclass(slots=True)
class _ResultSites:
    """Relate counts to their producers without depending on statement order."""

    inputs: Counter[tuple[int | None, int]] = field(default_factory=Counter)
    names: dict[bytes, Counter[int]] = field(default_factory=dict)

    def observe(
        self,
        p: Prototype,
        code: list[Instruction] | list[Op],
        pc: int,
        count: int,
        *,
        name_only: bool = False,
    ) -> None:
        producer = code[pc]
        if producer.name in ("VARG", "VARARG"):
            self.inputs[None, count] += 1
            return
        if isinstance(producer, Op):
            width = producer.arg - 1 if producer.name == "CALL" else -1
        else:
            width = producer.b - 1
        if not name_only:
            self.inputs[width, count] += 1
        if width or not pc:
            return
        # A direct no-argument call can carry a known lookup key. Avoid
        # guessing through moves, intervening argument setup or aliases.
        prior = code[pc - 1]
        if prior.a != producer.a:
            return
        label: object = None
        if isinstance(prior, Op):
            if prior.name == "GGET" and isinstance(p, JitPrototype):
                label = p.objects[prior.d]
        elif prior.name == "GETGLOBAL":
            label = p.constants[prior.bx]
        elif prior.name == "GETTABUP" and (prior.modern or prior.c >= prior.rk_base):
            label = p.constants[prior.c if prior.modern else prior.c - prior.rk_base]
        if isinstance(label, bytes):
            self.names.setdefault(label, Counter())[count] += 1

    def differs(self, other: _ResultSites) -> bool:
        if self.inputs != other.inputs:
            return True
        return any(
            self.names[k].total() == other.names[k].total() and self.names[k] != other.names[k]
            for k in self.names.keys() & other.names.keys()
        )


@dataclass(slots=True)
class _Facts:
    items: set[Key] = field(default_factory=set)
    returns: set[int] = field(default_factory=set)
    iterator_calls: int = 0
    call_widths: Counter[int] = field(default_factory=Counter)
    open_lists: Counter[int] = field(default_factory=Counter)
    multi_results: Counter[tuple[str, int]] = field(default_factory=Counter)
    unpacked: Counter[tuple[str, int]] = field(default_factory=Counter)
    fixed_sites: _ResultSites = field(default_factory=_ResultSites)
    list_sites: _ResultSites = field(default_factory=_ResultSites)
    field_writes: Counter[tuple[Key, Key]] = field(default_factory=Counter)
    table_fields: list[Counter[tuple[Key, Key]]] = field(default_factory=list)
    extended_slots: dict[tuple[str, int], set[Key]] = field(default_factory=dict)
    compared_booleans: set[bool] = field(default_factory=set)
    math_ops: Counter[str] = field(default_factory=Counter)

    @property
    def calls(self) -> int:
        return self.iterator_calls + self.call_widths.total()


def _unpack_width(p: Prototype, code: list[Instruction] | list[Op], pc: int, base: int) -> int:
    """Recognize the emitter's wide assignment readback, not arbitrary table use."""
    count = 0
    loaded: dict[int, Constant] = {}
    # The emitter copies groups of 24 into the destination bindings. Older
    # compilers may need extra literal loads and stores into spill slots.
    for at in range(pc + 1, min(pc + 1 + 4 * 255, len(code))):
        op = code[at]
        if op.name in ("MOVE", "MOV", "SETTABLE", "SETFIELD", "SETI", "TSETB", "TSETV"):
            if op.name in ("MOVE", "MOV"):
                source = op.d if isinstance(op, Op) else op.b
                if op.a == base or source == base:
                    break
                loaded.pop(op.a, None)
            elif (op.b if isinstance(op, Op) else op.a) == base:
                # The readback must observe the original packed entries.
                break
            continue
        if op.a == base:
            break
        index: Constant
        if isinstance(op, Instruction) and op.name == "LOADK":
            loaded[op.a] = p.constants[op.bx]
            continue
        if op.b != base:
            break
        if op.name in ("GETI", "TGETB"):
            index = op.c
        elif isinstance(op, Instruction) and op.name == "GETTABLE":
            index = p.constants[op.c - op.rk_base] if op.c >= op.rk_base else loaded.get(op.c)
        else:
            break
        if type(index) not in (float, int) or index != count + 1:
            break
        loaded.pop(op.a, None)
        count += 1
    return count


def _record_list(
    facts: _Facts,
    p: Prototype,
    code: list[Instruction] | list[Op],
    pc: int,
    base: int,
    offset: int,
) -> None:
    facts.open_lists[offset] += 1
    if pc and code[pc - 1].name in ("CALL", "CALLM", "VARARG", "VARG"):
        facts.list_sites.observe(p, code, pc - 1, offset)
        if offset:
            return
        width = _unpack_width(p, code, pc, base)
        if width > 64:
            kind = "vararg" if code[pc - 1].name in ("VARARG", "VARG") else "call"
            facts.unpacked[kind, width] += 1


def _result_changes(before: _Facts, after: _Facts) -> tuple[bool, bool]:
    missing = before.multi_results - after.multi_results
    lists = after.open_lists.copy()
    # A wide group can be collected in one open table and read back exactly
    # once in slot order. Match each group against only one observed unpack.
    for shape, n in (missing & after.unpacked).items():
        consumed = min(n, max(0, lists[0] - before.open_lists[0]))
        lists[0] -= consumed
        missing[shape] -= consumed
    fixed = bool(+missing or after.multi_results - before.multi_results)
    spread = lists != before.open_lists
    if before.multi_results == after.multi_results and before.open_lists == after.open_lists:
        fixed |= before.fixed_sites.differs(after.fixed_sites)
        spread |= before.list_sites.differs(after.list_sites)
    return fixed, spread


def _jit_reachable(ops: list[Op]) -> set[int]:
    """An epilogue after an unconditional return is not a result alternative."""
    seen: set[int] = set()
    todo = [0]
    while todo:
        pc = todo.pop()
        if not 0 <= pc < len(ops) or pc in seen:
            continue
        seen.add(pc)
        i = ops[pc]
        if i.name in ("RET", "RET0", "RET1", "RETM", "CALLT", "CALLMT"):
            continue
        if i.target is not None and i.name not in ("LOOP", "ILOOP"):
            todo.append(i.target)
        if i.name in ("UCLO", "JMP", "ISNEXT"):
            continue
        if i.name.startswith("IS") and i.name not in ("ISTYPE", "ISNUM"):
            todo.append(pc + 2)
        todo.append(pc + 1)
    return seen


def _open_width(p: Prototype, cfg: Graph, pc: int, start: int) -> int:
    """Use -1 minus the fixed prefix to distinguish open widths from fixed counts."""
    code = cfg.code
    for at in range(pc - 1, cfg.owner[pc] - 1, -1):
        prior = code[at]
        if prior.name in ("CALL", "VARARG") and prior.count == 0:
            if all(delayed_lookup(p, code, j, prior.a) for j in range(at + 1, pc)):
                return -1 - max(0, prior.a - start)
            break
        if p.native_id is None or prior.name not in (
            "GETGLOBAL",
            "GETTABLE",
            "GETUPVAL",
            "MOVE",
            "SELF",
            "LOADK",
        ):
            break
    return -1


def _plain_until(ssa: SSA, mutable: set[int | None]) -> dict[Value, int]:
    """Bound the period during which a fresh table cannot have a metatable.

    Value copies and phi inputs form alias groups. Require all their
    definitions to be fresh tables or copies of such tables. An escaping
    use ends the proof for the group, including any possible back edge.
    """
    cfg = ssa.cfg
    links: dict[Value, Value] = {}

    def root(v: Value) -> Value:
        path = []
        while v in links:
            path.append(v)
            v = links[v]
        for item in path:
            links[item] = v
        return v

    def join(left: Value, right: Value) -> None:
        a, b = root(left), root(right)
        if a != b:
            links[a] = b

    tables: set[Value] = set()
    copies: set[Value] = set()
    for group in ssa.phis.values():
        for phi in group.values():
            copies.add(phi.value)
            for src in phi.incoming.values():
                join(phi.value, src)
    for op in cfg.code:
        dest = ssa.writes[op.pc].get(op.a)
        if dest is None:
            continue
        if op.name == "NEWTABLE":
            tables.add(dest)
        elif op.name == "MOVE":
            copies.add(dest)
            join(dest, ssa.reads[op.pc][op.b])
    # Visit the reverse graph once, in ascending order of possible
    # destinations. The first visit gives the earliest reachable block.
    first: dict[int, int] = {}
    for start in sorted(cfg.blocks):
        pending = [start]
        while pending:
            block = pending.pop()
            if block not in first:
                first[block] = start
                pending.extend(cfg.blocks[block].predecessors)
    limits = {root(x): len(cfg.code) for x in tables}
    aliases = copies | tables
    for item in aliases | set(links) | set(links.values()):
        if item not in aliases or item[0] in mutable:
            limits[root(item)] = 0
    for op in cfg.code:
        for reg, v in ssa.reads[op.pc].items():
            if v not in aliases:
                continue
            if op.name == "MOVE" and ssa.writes[op.pc].get(op.a) in copies:
                continue
            if op.name == "GETTABLE" and op.b == reg and op.c != reg:
                continue
            if op.name == "SETTABLE" and op.a == reg and reg not in (op.b, op.c):
                continue
            if op.name == "SETLIST" and op.a == reg and cfg.effects[op.pc].reads.count(reg) == 1:
                continue
            group_key = root(v)
            limits[group_key] = min(
                limits.get(group_key, 0),
                op.pc,
                *(first[d] for d in cfg.blocks[cfg.owner[op.pc]].successors),
            )
    return {v: limits.get(root(v), 0) for v in aliases}


def _luau_literals(p: Prototype, ssa: SSA, facts: _Facts) -> None:
    """Identify literal table fields and fixed argument or return slots across levels.

    Luau O0 can load both the key and value into registers. Preserve the association
    through simple copies, without attributing unknown stores to any constructor.
    """
    from .ir import captures

    fields = facts.table_fields
    owners: dict[Value, int] = {}
    known = {slot: scalar(literal) for slot, literal in ssa.constants.items()}
    cfg = ssa.cfg
    # SSA conservatively excludes every register ever captured. A VAL capture
    # copies its value and cannot change the slot. A REF can change it through
    # a call or metamethod, even when the parent has no further assignments.
    mutable = {
        uv.index
        for op in cfg.code
        if op.name == "CLOSURE"
        for n, uv in enumerate(captures(p, cfg.code, op))
        if uv.instack and n not in p.value_captures.get(op.pc, ())
    }
    temporary: set[Value] = set()
    # Capture helpers store their current value in slot 1 of a fresh table.
    # Keep its literal or table identity only while accesses are known to be
    # plain, so a metamethod or a different execution path cannot change it.
    cells: dict[int, tuple[Key | None, int | None]] = {}
    indirect: set[int] = set()
    first = scalar(1.0)
    until = _plain_until(ssa, mutable)
    last_write: tuple[Value, Key] | None = None

    def constant(k: int) -> Key:
        if k in p.extended_literals:
            return str, p.extended_literals[k]
        return scalar(p.constants[k])

    def operand(i: Instruction, index: int) -> Key | None:
        if index >= i.rk_base:
            return constant(index - i.rk_base)
        return known.get(ssa.reads[i.pc][index])

    for i in cfg.code:
        pc = i.pc
        if cfg.owner[pc] not in cfg.idom or pc in cfg.bindings:
            continue
        simple = i.name in ("LOADK", "LOADBOOL", "LOADNIL", "NEWTABLE", "MOVE")
        if i.name == "NEWTABLE":
            cells[len(fields)] = (None, None)
            owners[ssa.writes[pc][i.a]] = len(fields)
            fields.append(Counter((scalar(k), scalar(v)) for k, v in p.templates.get(pc, ())))
            facts.field_writes.update(fields[-1])
        elif i.name == "LOADK":
            known[ssa.writes[pc][i.a]] = constant(i.bx)
        elif i.name == "LOADBOOL":
            known[ssa.writes[pc][i.a]] = scalar(bool(i.b))
        elif i.name == "LOADNIL":
            known[ssa.writes[pc][i.a]] = scalar(None)
        elif i.name == "MOVE":
            src, dst = ssa.reads[pc][i.b], ssa.writes[pc][i.a]
            if src in owners:
                owners[dst] = owners[src]
            if src in known:
                known[dst] = known[src]
        elif i.name == "SETLIST" and i.b and p.list_offsets.get(pc) == 0:
            last_write = None
            owner = owners.get(ssa.reads[pc][i.a])
            if owner is not None and owner in cells:
                simple = True
                source = ssa.reads[pc][p.list_starts[pc]]
                indirect.add(owner)
                cells[owner] = known.get(source), owners.get(source)
        elif i.name == "GETTABLE":
            receiver = ssa.reads[pc][i.b]
            owner = owners.get(receiver)
            if pc < until.get(receiver, 0):
                simple = True
                if operand(i, i.c) == first and last_write and last_write[0] == receiver:
                    known[ssa.writes[pc][i.a]] = last_write[1]
            if owner is not None and owner in cells:
                simple = True
                if operand(i, i.c) == first:
                    value, stored = cells[owner]
                    if value is not None:
                        known[ssa.writes[pc][i.a]] = value
                    if stored is not None:
                        indirect.add(stored)
                        owners[ssa.writes[pc][i.a]] = stored
        elif i.name == "SETTABLE":
            owner = owners.get(ssa.reads[pc][i.a])
            key, value = operand(i, i.b), operand(i, i.c)
            receiver = ssa.reads[pc][i.a]
            last_write = None
            if pc < until.get(receiver, 0) and key == first and value is not None:
                # This is a fresh fact in the *current* block, even when
                # the receiver is a phi of several earlier private cells.
                last_write = receiver, value
                simple = True
            if owner is not None and owner in cells:
                simple = True
                if key is None:
                    cells[owner] = (None, None)
                elif key == first:
                    indirect.add(owner)
                    stored = owners.get(ssa.reads[pc][i.c]) if i.c < i.rk_base else None
                    cells[owner] = value, stored
            if key is not None and key[0] is bytes and value is not None:
                facts.field_writes[key, value] += 1
                if owner is not None:
                    fields[owner][key, value] += 1
        elif p.extended_literals and i.name in ("CALL", "RETURN") and i.b > 1:
            start = i.a + int(i.name == "CALL")
            for index in range(i.b - 1):
                literal = known.get(ssa.reads[pc][start + index])
                if literal is not None and literal[0] is str:
                    facts.extended_slots.setdefault((i.name, index), set()).add(literal)

        # A mutable slot is reliable only along a straight line of simple
        # assignments. A copy into an unrelated register keeps its own value.
        if i.a in mutable and i.a in ssa.writes[pc]:
            temporary.add(ssa.writes[pc][i.a])
        if not simple or pc + 1 == cfg.blocks[cfg.owner[pc]].stop:
            cells.clear()
            last_write = None
            for slot in temporary:
                known.pop(slot, None)
                owners.pop(slot, None)
            temporary.clear()

    # Folding a temporary into a constructor can reverse their allocation
    # order. Move slot-only intermediates after the ordinary constructors,
    # retaining the total count to recognize extra capture tables.
    if indirect:
        direct = [f for n, f in enumerate(fields) if f or n not in indirect]
        fields[:] = direct + [fields[n] for n in indirect if not fields[n]]


def _lost_fields(before: _Facts, after: _Facts) -> bool:
    def lost(original: Counter[tuple[Key, Key]], rebuilt: Counter[tuple[Key, Key]]) -> bool:
        # O1 can compile an O2 vector constant as a call. An absent extended
        # literal already fails the constant check, which permits an O2 retry.
        # A retained literal under the wrong key is a field conflict.
        return any(
            count > rebuilt[key, value] and (value[0] is not str or value in after.items)
            for (key, value), count in original.items()
        )

    # A receiver reloaded through a capture cell can be unknown on either
    # side, even with equal constructor counts. Retain all known writes.
    if lost(before.field_writes, after.field_writes):
        return True
    left, right = before.table_fields, after.table_fields
    return len(left) == len(right) and any(lost(a, b) for a, b in zip(left, right, strict=True))


def _facts(c: Chunk, p: Prototype, table: OpcodeTable | None) -> _Facts:
    facts = _Facts()
    items = facts.items
    if isinstance(p, JitPrototype):
        # The 2**52-biased TSETM index is a transport field, not a source literal.
        for value in p.objects:
            if isinstance(value, CData):
                items.add((CData, value))
            elif isinstance(value, bytes):
                items.add(scalar(value))
            elif isinstance(value, Table):
                # The same numeric key can be stored in the array part or
                # the hash part. Normalize keys only, preserving value types.
                for key, item in value.entries():
                    if isinstance(key, float) and key.is_integer():
                        key = int(key)
                    items.add(scalar(key))
                    if item is not None:
                        items.add(scalar(item))
        ops = list(decode(p, c.version))
        reachable = _jit_reachable(ops)
        for op in ops:
            if op.pc not in reachable:
                continue
            if op.name[:3] in ("ADD", "SUB", "MUL", "DIV", "MOD", "POW") or op.name in (
                "BNOT",
                "BAND",
                "BOR",
                "BXOR",
                "BSHL",
                "BSHR",
                "BSAR",
                "LEN",
                "UNM",
            ):
                facts.math_ops[
                    op.name.removesuffix("VV").removesuffix("VN").removesuffix("NV")
                ] += 1
            if op.name in ("CALLT", "CALLMT"):
                facts.returns.add(-1)
            elif op.name == "RETM":
                facts.returns.add(-1 - op.d)
            if op.name in ("ITERC", "ITERN"):
                facts.iterator_calls += 1
            elif op.name in ("CALL", "CALLT", "CALLM", "CALLMT"):
                width = -1 - op.arg if op.name in ("CALLM", "CALLMT") else op.arg - 1
                facts.call_widths[width] += 1
            if op.name in ("CALL", "CALLM", "VARG") and op.b > 2:
                facts.multi_results["vararg" if op.name == "VARG" else "call", op.b - 1] += 1
                facts.fixed_sites.observe(p, ops, op.pc, op.b - 1)
            elif op.name == "CALL" and op.b == 2 and op.arg == 1:
                facts.fixed_sites.observe(p, ops, op.pc, 1, name_only=True)
            if op.name == "TSETM":
                bias = p.constants[op.d]
                if isinstance(bias, (int, float)) and 2**52 < bias < 2**53:
                    _record_list(facts, p, ops, op.pc, op.a - 1, int(bias - 2**52) - 1)
            if op.name == "RET0" or (op.name == "RET" and op.d == 1):
                facts.returns.add(0)
            if op.name == "RET1":
                facts.returns.add(1)
            elif op.name == "RET" and op.d > 1:
                facts.returns.add(op.d - 1)
            if op.modes[2] == "num" and op.name != "TSETM":
                items.add(scalar(p.constants[op.arg]))
            if op.name in ("TGETB", "TSETB"):
                items.add(scalar(op.c))
            if op.name == "KSHORT":
                items.add(scalar(op.d - 65536 if op.d >= 32768 else op.d))
            if op.modes[2] == "pri" and op.d in (1, 2):
                items.add(scalar(PRIMITIVES[op.d]))
                if op.name in ("ISEQP", "ISNEP"):
                    facts.compared_booleans.add(op.d == 2)
    else:
        if c.header.variant == "luau-ir":
            ssa = analyze(p, c.version, table, header=c.header)
            cfg = ssa.cfg
            _luau_literals(p, ssa, facts)
        else:
            cfg = graph(p, c.version, table)
        # Padding, unreachable boolean materializers and unused constant
        # pool entries can legitimately disappear during reconstruction.
        for i in cfg.code:
            if cfg.owner[i.pc] not in cfg.idom or i.pc in cfg.bindings:
                continue
            if i.name in ("CALL", "TAILCALL"):
                width = i.b - 1 if i.b else _open_width(p, cfg, i.pc, i.a + 1 + p.call_gap)
                facts.call_widths[width] += 1
            if not p.stack_version and i.name in ("CALL", "VARARG") and i.count > 2:
                facts.multi_results["vararg" if i.name == "VARARG" else "call", i.count - 1] += 1
                facts.fixed_sites.observe(p, cfg.code, i.pc, i.count - 1)
            elif not p.stack_version and i.name == "CALL" and i.count == 2 and i.b == 1:
                facts.fixed_sites.observe(p, cfg.code, i.pc, 1, name_only=True)
            if not p.stack_version and (
                i.name == "SETLISTO" or (i.name == "SETLIST" and i.version != "5.0" and i.b == 0)
            ):
                offset, _ = list_offset(p, cfg.code, i)
                first = p.list_starts.get(i.pc, i.a + 1)
                width = _open_width(p, cfg, i.pc, first)
                _record_list(facts, p, cfg.code, i.pc, i.a, offset - width - 1)
            iterator = "TFORLOOP" if c.version <= "5.1" else "TFORCALL"
            if i.name == iterator and not p.stack_version:
                facts.iterator_calls += 1
            if i.name == "TAILCALL":
                facts.returns.add(-1)
            elif i.name == "RETURN" and i.b == 0:
                facts.returns.add(_open_width(p, cfg, i.pc, i.a))
            elif i.name == "RETURN0" or (i.name == "RETURN" and i.b == 1):
                facts.returns.add(0)
            if i.semantic in BINARY or i.name in ("BNOT", "UNM", "LEN"):
                name = i.semantic
                if i.name in ("SHLI", "SHRI", "ADDI") and i.pc + 1 < len(cfg.code):
                    name = {7: "SUB", 16: "SHL"}.get(cfg.code[i.pc + 1].c, name)
                    if name == "SUB" and i.name == "ADDI" and i.sc == 0:
                        # Adding integer zero and subtracting it have
                        # distinct IEEE results when the lhs is -0.0.
                        name = "SUB_ZERO_IMMEDIATE"
                if name not in ("AND", "OR"):
                    facts.math_ops[name] += 1
            if i.name == "RETURN1":
                facts.returns.add(1)
            elif i.name == "RETURN" and i.b > 1:
                facts.returns.add(i.b - 1)
            for n in cfg.effects[i.pc].constants:
                constant = p.constants[n]
                if constant is not None:
                    items.add(scalar(constant))
                if i.semantic == "EQ" and isinstance(constant, bool):
                    facts.compared_booleans.add(constant)
            if i.name == "MMBINI":
                # The companion keeps the original signed immediate even
                # if the primary opcode was selected by negating a shift.
                items.add(scalar(i.sb))
            elif i.name in ("EQI", "LTI", "LEI", "GTI", "GEI"):
                items.add(scalar(float(i.sb) if i.c else i.sb))
            elif i.name in ("GETI", "SETI"):
                items.add(scalar(i.c if i.name == "GETI" else i.b))
            elif i.name == "LOADI":
                items.add(scalar(i.sbx))
            elif i.name == "LOADF":
                items.add(scalar(float(i.sbx)))
            elif i.semantic == "LOADBOOL":
                items.add(scalar(bool(i.b) if i.name == "LOADBOOL" else i.name == "LOADTRUE"))
    if c.header.variant == "luau-ir":
        for entries in p.templates.values():
            for key, field_value in entries:
                items.add(scalar(key))
                if field_value is not None:
                    items.add(scalar(field_value))
        for text in p.extended_literals.values():
            items.add((str, text))
    return facts


def _unused_luau_numbers(
    c: Chunk, p: Prototype, table: OpcodeTable | None, missing: set[Key]
) -> set[Key]:
    """Explain only plain number loads whose values cannot be observed.

    An optimizer may discard an unused initializer. Captured registers and
    values used by a phi, a lookup, a call or a template still count.
    """
    if c.header.variant != "luau-ir" or not any(t is float for t, _ in missing):
        return set()
    ssa = analyze(p, c.version, table, header=c.header)
    captured = {
        reg
        for ins, e in zip(ssa.cfg.code, ssa.cfg.effects, strict=True)
        if ins.name == "CLOSURE"
        for reg in e.reads
    }
    candidates = {key for key in missing if key[0] is float}
    for entries in p.templates.values():
        for k, v in entries:
            candidates.discard(scalar(k))
            candidates.discard(scalar(v))
    unobserved = set()
    for inst in ssa.cfg.code:
        pc = inst.pc
        if ssa.cfg.owner[pc] not in ssa.cfg.idom:
            continue
        for idx in ssa.cfg.effects[pc].constants:
            key = scalar(p.constants[idx])
            if key not in candidates:
                continue
            value = ssa.writes[pc].get(inst.a)
            if (
                inst.name == "LOADK"
                and value is not None
                and inst.a not in captured
                and not ssa.uses.get(value)
            ):
                unobserved.add(key)
            else:
                candidates.discard(key)
    return unobserved & candidates


def compare_chunks(
    original: Chunk,
    rebuilt: Chunk,
    *,
    generated_functions: int = 0,
    rebuilt_paths: dict[str, str] | None = None,
    table: OpcodeTable | None = None,
) -> Verification:
    """Check executable identity, then report weaker preservation of structure separately."""
    if original.inspection_only or rebuilt.inspection_only:
        return Verification("incompatible", "source verification is unavailable for this format")
    if not compatible(original, rebuilt):
        return Verification(
            "incompatible", f"expected {_profile(original)}, got {_profile(rebuilt)}"
        )
    if original.is_stack and rebuilt.is_stack:
        from .inspection.diff import difference
        from .stack.lower import IR_TABLE as stack_table
        from .stack.lower import lower as lower_stack

        if table is not None:
            raise LuaError("register opcode tables cannot decode stack bytecode")
        native_diff = difference(original, rebuilt)
        if native_diff["decoded_equal"] and not generated_functions:
            count = len(native_diff["functions"])
            return Verification(
                "exact",
                "all decoded stack operations and pools match",
                details=dict(
                    original_functions=count, rebuilt_functions=count, differences={}, examples=[]
                ),
            )
        report = compare_chunks(
            lower_stack(original),
            lower_stack(rebuilt),
            table=stack_table,
            generated_functions=generated_functions,
            rebuilt_paths=rebuilt_paths,
        )
        report.details["positions"] = "normalized"
        report.details["native_functions_changed"] = sum(
            f["status"] != "equal" for f in native_diff["functions"]
        )
        if not report.passed:
            return report
        return Verification(
            "structural",
            "normalized stack structure matched, native fields differ",
            details=report.details,
        )
    if original.is_luau and rebuilt.is_luau:
        from .inspection.diff import difference
        from .luau.lower import IR_TABLE, lower

        if table is not None:
            raise LuaError("Luau does not take a custom opcode table")
        native_diff = difference(original, rebuilt)
        if native_diff["decoded_equal"] and not generated_functions:
            return Verification(
                "exact",
                "all decoded Luau fields match",
                details={
                    "original_functions": len(native_diff["functions"]),
                    "rebuilt_functions": len(native_diff["functions"]),
                    "differences": {},
                    "examples": [],
                },
            )
        try:
            expanded = lower(original)
            lowered = lower(rebuilt)
        except ReconstructionError as exc:
            # Some valid native layouts (e.g. revision 10 classes) lack
            # an IR translation. A different optimization or coverage
            # setting may still reproduce all the native fields exactly.
            return Verification(
                "incompatible",
                f"native fields differ and normalized Luau comparison is unavailable: {exc}",
            )
        check = compare_chunks(
            expanded,
            lowered,
            generated_functions=generated_functions,
            rebuilt_paths=rebuilt_paths,
            table=IR_TABLE,
        )
        # Each lexical site may have a different normalized path, but
        # user-facing differences name the single native function.
        canonical = {getattr(p, "index", None): k for k, p in original.main.walk()}
        paths = {k: canonical[p.native_id] for k, p in expanded.main.walk()}
        for example in check.details.get("examples", []):
            example["function"] = paths[example["function"]]
        # Lowering can remove coverage or fast paths. It can never establish
        # exact equality between different native instruction streams.
        check.details["positions"] = "normalized"
        check.details["native_functions_changed"] = sum(
            item["status"] != "equal" for item in native_diff["functions"]
        )
        if not check.passed:
            return check
        return Verification(
            "structural",
            "normalized Luau structure matched, native fields differ",
            details=check.details,
        )
    rebuilt_table = table if rebuilt.header.variant in ("luau-ir", "historic-ir") else None
    validate_references(original, table)
    validate_references(rebuilt, rebuilt_table)
    old = dict(original.main.walk())
    new = dict(rebuilt.main.walk())
    differences: Counter[str] = Counter()
    layouts: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []
    for name, p in old.items():
        changed = changes(p, new[name]) if name in new else ["missing-function"]
        if changed:
            differences.update(changed)
            if "objects" in changed:
                layouts.update(table_layout_changes(p, new[name]))
            if len(examples) < 12:
                examples.append({"function": name, "differences": changed})
    if len(new.keys() - old.keys()):
        differences["added-function"] += len(new.keys() - old.keys())
    if (
        table is not None
        and original.header.variant not in ("luau-ir", "historic-ir")
        and table != TABLES.get(original.version)
    ):
        differences["custom-opcodes"] += 1
    if generated_functions < 0:
        raise ValueError("generated function count must be nonnegative")
    if len(new) != len(old) + generated_functions:
        differences["unexpected-functions"] += 1
    detail: dict[str, Any] = {
        "original_functions": len(old),
        "rebuilt_functions": len(new),
        "expected_helpers": generated_functions,
        "differences": dict(differences),
        "examples": examples,
        "original_instructions": sum(len(p.code) for p in old.values()),
        "rebuilt_instructions": sum(len(p.code) for p in new.values()),
    }
    if not differences:
        return Verification("exact", "all executable fields match", details=detail)
    if layouts:
        detail["jit_table_layout"] = dict(layouts)
    reasons = []
    if len(new) != len(old) + generated_functions:
        reasons.append("unexpected prototype count")
    mapping = rebuilt_paths or {name: name for name in old}
    aligned = not generated_functions or bool(rebuilt_paths)
    if aligned:
        if (
            set(mapping) != set(old)
            or len(set(mapping.values())) != len(old)
            or any(
                mapping[k] not in new or _arity(original, p) != _arity(rebuilt, new[mapping[k]])
                for k, p in old.items()
            )
        ):
            reasons.append("function tree or arity changed")
    elif Counter(_arity(original, p) for p in old.values()) - Counter(
        _arity(rebuilt, p) for p in new.values()
    ):
        reasons.append("missing function signatures")
    detail["aligned_functions"] = aligned
    before = {k: _facts(original, p, table) for k, p in old.items()}
    after = {k: _facts(rebuilt, p, rebuilt_table) for k, p in new.items()}
    missing: set[Key] = set()
    dead_inputs = 0
    explained: set[Key] = set()
    lost_returns = False
    changed_math = False
    changed_predicate = False
    lost_iterator = False
    lost_calls = False
    changed_arguments = False
    changed_open_lists = False
    changed_results = False
    changed_template = False
    # Use the emitter's explicit helper relocation map when available.
    # A caller that provides only a count can check global retention.
    for k, p in new.items():
        # A literal truth test can disappear while its string is retained
        # in the compiled pool, with no remaining read of the slot.
        after[k].items.update(scalar(x) for x in p.constants if isinstance(x, bytes))
    all_values = set().union(*(f.items for f in after.values()))
    all_returns = set().union(*(f.returns for f in after.values()))
    for k, f in before.items():
        target_path = mapping.get(k, k)
        match = after.get(target_path) if aligned else None
        values = match.items if match else all_values
        returns = match.returns if match else all_returns
        lost_returns |= f.returns != returns if match else bool(f.returns - returns)
        if match:
            changed_predicate |= bool(f.compared_booleans - match.compared_booleans)
            lost_iterator |= f.iterator_calls > match.iterator_calls
            # Extra helper invocations can change the inventory. Compare input
            # widths only when both functions have the same number of calls.
            old_calls, new_calls = f.call_widths.total(), match.call_widths.total()
            lost_calls |= old_calls > new_calls
            changed_arguments |= old_calls == new_calls and f.call_widths != match.call_widths
            changed_template |= _lost_fields(f, match)
            # Compare only positions with known literal evidence on both sides.
            # The optimizer can reorder or duplicate individual calls.
            if old_calls == new_calls:
                # Compare the first expanding position, regardless of how
                # many fixed batches the compiler flushed before the tail.
                fixed, spread = _result_changes(f, match)
                changed_results |= fixed
                changed_open_lists |= spread
                for slot in f.extended_slots.keys() & match.extended_slots.keys():
                    changed_template |= f.extended_slots[slot].isdisjoint(
                        match.extended_slots[slot]
                    )
            alternate = new[target_path]
            if old[k].code == alternate.code and (old[k].templates or old[k].extended_literals):
                different = changes(old[k], alternate)
                changed_template |= "templates" in different or "extended-literals" in different
            if f.math_ops != match.math_ops:
                changed_math = True
        absent = f.items - values
        if absent:
            unused = _unused_luau_numbers(original, old[k], table, absent)
            dead_inputs += len(unused)
            absent -= unused
        if any(t is bool for t, _ in absent):
            folded = absent & folded_booleans(original, old[k], table, new.get(target_path))
            explained.update(folded)
            absent -= folded
        missing.update(absent)
    if dead_inputs:
        detail["unused_number_loads"] = dead_inputs
    detail["original_calls"] = sum(f.calls for f in before.values())
    detail["rebuilt_calls"] = sum(f.calls for f in after.values())
    detail["folded_inputs"] = len(explained)
    detail["missing_strings"] = sum(t is bytes for t, _ in missing)
    detail["missing_scalars"] = len(missing) - detail["missing_strings"]
    if detail["missing_strings"]:
        reasons.append("referenced string constants missing after recompilation")
    if detail["missing_scalars"]:
        reasons.append("numeric or boolean literals missing after recompilation")
    if lost_calls or detail["original_calls"] > detail["rebuilt_calls"]:
        reasons.append("call sites missing after recompilation")
    if changed_arguments:
        reasons.append("call argument arity changed after recompilation")
    if changed_results:
        detail["fixed_result_conflict"] = True
        reasons.append("fixed result count changed after recompilation")
    if changed_open_lists:
        detail["open_list_conflict"] = True
        reasons.append("open table result position changed after recompilation")
    if lost_iterator:
        reasons.append("iterator invocation missing after recompilation")
    if changed_template:
        detail["literal_conflict"] = True
        reasons.append("template or extended literal changed after recompilation")
    if lost_returns:
        reasons.append("return arity changed after recompilation")
    if changed_predicate:
        reasons.append("boolean comparison operands changed")
    if changed_math:
        reasons.append("arithmetic operations changed after recompilation")
    if reasons:
        return Verification("mismatch", ", ".join(reasons), details=detail)
    return Verification(
        "structural",
        "structural checks passed, executable fields differ",
        details=detail,
    )


def _recognize(
    chunk: Chunk, built: Chunk, source: str, table: OpcodeTable | None
) -> Reconstruction | None:
    """Recover helper metadata only for an exact rendering of this input."""
    from .decompiler import reconstruct

    # Inlined Luau sites and orphan prototypes can cancel a helper in
    # the native counts even when the lexical trees differ.
    if not chunk.is_luau and sum(1 for _ in built.main.walk()) == sum(1 for _ in chunk.main.walk()):
        return None
    rendered = source.rstrip("\n")
    live_modes = (False, True) if chunk.is_jit else (False,)
    for jit_live_tables in live_modes:
        for annotate, hints in ((False, False), (False, True), (True, False), (True, True)):
            if annotate and "--" not in rendered:
                continue
            # Some compiler-specific choices (such as operand order) use
            # profile facts without matching a catalog region. A rendering
            # with no evidence rows can still differ from --no-patterns.
            for use_patterns in (True, False):
                try:
                    candidate = reconstruct(
                        chunk,
                        table=table,
                        source_map=False,
                        annotate=annotate,
                        infer_names=hints,
                        use_patterns=use_patterns,
                        jit_live_tables=jit_live_tables,
                    )
                except LuaError:
                    # A supplied original program can still compile identically
                    # for operations that the source emitter cannot represent.
                    continue
                if rendered == candidate.source.rstrip("\n"):
                    return candidate
    return None


def _comparison(
    chunk: Chunk, built: Chunk, recovered: Reconstruction | str, table: OpcodeTable | None
) -> Verification:
    """Select any exported child before comparing the decoded trees."""
    tracked = recovered if isinstance(recovered, Reconstruction) else None
    native_paths = {}
    if tracked and tracked.function != "main":
        from .inspection.selection import resolve

        _, target = resolve(chunk, tracked.function)
        if len(built.main.children) != 1:
            raise _Failure("mismatch", "expected one selected function in recompiled source")
        body = built.main.children[0]
        if tracked.captures:
            if len(body.children) != 1 or body.params != len(tracked.captures):
                raise _Failure("mismatch", "the generated capture factory changed shape")
            body = body.children[0]
            if tracked.capture_layout:
                if len(body.children) != 1 or body.params != 0:
                    raise _Failure("mismatch", "the generated lexical parent changed shape")
                body = body.children[0]
        if chunk.is_luau:
            by_id = {id(p): key for key, p in chunk.main.walk()}
            native_paths = {key: by_id[id(p)] for key, p in target.walk()}
        chunk = replace(chunk, main=target)
        built = replace(built, main=body)
    result = compare_chunks(
        chunk,
        built,
        generated_functions=tracked.generated_functions if tracked else 0,
        rebuilt_paths=tracked.rebuilt_paths if tracked else None,
        table=table,
    )
    if tracked and tracked.function != "main":
        result.details["selected_function"] = tracked.function
        result.details["capture_parameters"] = list(tracked.captures)
        if tracked.capture_layout:
            result.details["capture_layout"] = True
        for row in result.details.get("examples", []):
            rel = row["function"]
            row["function"] = native_paths.get(rel, tracked.function + rel.removeprefix("main"))
    return result


def _text_rounding_only(text: Chunk, precise: Chunk) -> bool:
    """Confirm all differing fields are explained by Lua 3.2's %.16g writer."""
    from .stack.numbers import decimal_value

    if text.header.variant != "stack32-text":
        return False
    changed = False
    old, new = dict(text.main.walk()), dict(precise.main.walk())
    if old.keys() != new.keys():
        return False
    for name, p in old.items():
        q = new[name]
        if set(changes(p, q)) - {"constants"} or len(p.constants) != len(q.constants):
            return False
        for raw, value in zip(p.constants, q.constants, strict=True):
            if scalar(raw) == scalar(value):
                continue
            if not isinstance(value, float) or not math.isfinite(value):
                return False
            if scalar(raw) != scalar(decimal_value(format(value, ".16g"), "3.2")):
                return False
            changed = True
    return changed


def _verify_one(
    chunk: Chunk,
    recovered: Reconstruction | str,
    *,
    compiler: str | Path | None = None,
    timeout: float = 10,
    table: OpcodeTable | None = None,
    protected: tuple[Path, ...] = (),
    prefer_exact: bool = False,
) -> Verification:
    """Compile only source text. A successful comparison never proves runtime behavior."""
    if chunk.inspection_only:
        return Verification("incompatible", "source verification is unavailable for this format")
    selected = None
    compiling = False
    if not 0 < timeout <= 600:
        raise ValueError("compiler timeout must be positive and at most 600 seconds")
    try:
        programs = tuple(_programs(chunk, compiler))
        for candidate in programs:
            if any(p.exists() and p.samefile(candidate) for p in protected):
                selected = str(candidate)
                raise _Failure("unavailable", "refusing to use an input or output as the compiler")
        selected = str(programs[0])
        text = recovered.source if isinstance(recovered, Reconstruction) else recovered
        if not isinstance(text, str):
            raise _Failure("invalid-source", "expected generated Lua text")
        if text.lstrip().startswith(("\x1b", "#!", "\ufeff")) or "\0" in text:
            raise _Failure("invalid-source", "binary input or loader prefix in recovered source")
        # Probe with known text before handing any generated source to a tool.
        luau = chunk if isinstance(chunk, LuauChunk) else None
        stack = chunk if chunk.is_stack else None
        probe_text = b"probe=1\n" if stack else b"return 1\n"
        for program in programs:
            selected = str(program)
            probe = _compile(program, probe_text, chunk.is_jit, timeout, luau, stack=stack)
            if compatible(chunk, probe):
                break
        else:
            raise _Failure("incompatible", f"expected {_profile(chunk)}, got {_profile(probe)}")
        compiling = True
        source = (text + "\n").encode()
        built = _compile(program, source, chunk.is_jit, timeout, luau, stack=stack)
        if isinstance(recovered, str):
            recovered = _recognize(chunk, built, recovered, table) or recovered
        result = _comparison(chunk, built, recovered, table)
        if chunk.header.variant == "stack32-text":
            # Re-serializing a 3.2 number with the original %.16g writer
            # can round an already rounded value for a second time. Check
            # the actual source compiler values before this conversion too.
            native = replace(chunk, header=replace(chunk.header, number_size=8))
            precise = _compile(program, source, False, timeout, stack=native)
            if (
                precise.version != "3.2"
                or precise.header.number_size != 8
                or precise.header.integral
            ):
                raise _Failure("incompatible", "expected a native double Lua 3.2 compiler")
            checked = _comparison(native, precise, recovered, table)
            wire_status = result.status
            if not checked.passed:
                result = checked
            elif not result.passed and _text_rounding_only(built, precise):
                result = Verification(
                    "structural",
                    "native 3.2 numbers matched, the second text dump rounded constants",
                    details=checked.details,
                )
            result.details["text_redump_status"] = wire_status
            result.details["native_number_status"] = checked.status
        if luau:
            # The wire version does not record optimizer settings. Only
            # accept a different level if the same comparison succeeds there.
            chosen = (1, 0)
            if result.status != "exact":
                from .luau.opcodes import decode as luau_decode

                has_coverage = program.name in ("compile", "compile.exe") and any(
                    i.name == "COVERAGE"
                    for p in luau.prototypes
                    for i in luau_decode(p, luau.revision)
                )
                alternatives = [(0, 0), (2, 0)]
                if has_coverage:
                    alternatives = [(1, 2), (2, 1), (0, 1), (1, 1), (2, 2), (0, 2), *alternatives]
                for level, coverage in alternatives:
                    if result.passed and not has_coverage and not prefer_exact:
                        break
                    alternative = _compile(program, source, False, timeout, luau, level, coverage)
                    other = _comparison(chunk, alternative, recovered, table)
                    # An optimizer may erase a conflicting table field or literal.
                    # Only native equality can overrule a concrete contradiction.
                    if other.status == "exact" or (
                        other.passed
                        and not result.passed
                        and not result.details.get("literal_conflict")
                    ):
                        result = other
                        chosen = level, coverage
                        if result.status == "exact":
                            break
            result.details["optimization"], result.details["coverage"] = chosen
            if luau.revision in (12, 13) and program.name in ("compile", "compile.exe"):
                result.details["call_feedback"] = _feedback_flag(luau)
        return Verification(result.status, result.message, selected, result.details)
    except _Failure as exc:
        details = {}
        if (
            compiling
            and exc.status == "compiler-error"
            and isinstance(recovered, Reconstruction)
            and recovered.source_map
        ):
            match = re.search(r"\b(?:stdin|recovered):(\d+):", str(exc))
            if match:
                line = int(match[1])
                trace = recovered.source_map
                if (
                    0 < line <= len(trace["lines"])
                    and trace["source_sha256"]
                    == hashlib.sha256((recovered.source + "\n").encode()).hexdigest()
                ):
                    details["origin"] = trace["lines"][line - 1]
        return Verification(exc.status, str(exc), selected, details)
    except (OSError, LuaError, UnicodeError) as exc:
        return Verification("unavailable", str(exc), selected)


def verify(
    chunk: Chunk,
    recovered: Reconstruction | str,
    *,
    compiler: str | Path | None = None,
    timeout: float = 10,
    table: OpcodeTable | None = None,
    protected: tuple[Path, ...] = (),
    prefer_exact: bool = False,
    jit_history: bool = False,
) -> Verification:
    """Compile text without executing the input or the result.

    With jit_history, compare the very same text against each installed
    LuaJIT reference for this dump revision. Only an exact result can replace the
    primary verdict. Each writer keeps its own comparison in the report.
    """
    if compiler is not None and jit_history:
        raise ValueError("choose a single compiler or the LuaJIT reference set")
    history = tuple(
        writer
        for writer in HISTORY
        if jit_history and chunk.is_jit and chunk.version == writer.lua_version
    )
    if history and protected:
        try:
            if any(
                path.exists() and candidate.exists() and path.samefile(candidate)
                for candidate in jit_history_files()
                for path in protected
            ):
                return Verification(
                    "unavailable", "a compiler or its build record overlaps input or output"
                )
        except OSError as exc:
            return Verification("unavailable", str(exc))
    primary = _verify_one(
        chunk,
        recovered,
        compiler=compiler,
        timeout=timeout,
        table=table,
        protected=protected,
        prefer_exact=prefer_exact,
    )
    if not history or primary.status == "invalid-source":
        return primary
    if primary.compiler:
        try:
            if any(p.exists() and p.samefile(primary.compiler) for p in protected):
                return primary
        except OSError as exc:
            return Verification("unavailable", str(exc), primary.compiler)
    chosen, profile = primary, "default"
    reports = [{"profile": profile, **primary.as_dict()}]
    fr2 = bool(chunk.header.dump_flags & FR2)
    for writer in history:
        name = writer.variant(fr2)
        evidence = {"profile": name, "revision": writer.revision, "archive_sha256": writer.sha256}
        try:
            program, digest = _historical_program(writer, fr2)
            evidence["compiler_sha256"] = digest
            trial = _verify_one(
                chunk,
                recovered,
                compiler=program,
                timeout=timeout,
                table=table,
                protected=protected,
                prefer_exact=prefer_exact,
            )
        except _Failure as exc:
            trial = Verification(exc.status, str(exc))
        except (OSError, UnicodeError) as exc:
            trial = Verification("unavailable", str(exc))
        reports.append({**evidence, **trial.as_dict()})
        if trial.status == "exact" and chosen.status != "exact":
            chosen, profile = trial, name
    message = chosen.message
    if chosen is not primary:
        message += f" ({profile}, primary result {primary.status})"
    details = {
        **chosen.details,
        "jit_history": {"selected": profile, "writers": reports},
    }
    return Verification(chosen.status, message, chosen.compiler, details)
