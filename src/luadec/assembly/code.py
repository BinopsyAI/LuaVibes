"""Symbolic encoders for the original register, stack, LuaJIT and Luau instruction layouts."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..binary.reader import ByteOrder
from ..chunk.prototype import Prototype
from ..errors import LuaError
from ..jit.opcodes import NAMES as JIT_NAMES
from ..jit.opcodes import modes as jit_modes
from ..luau.opcodes import NAMES as LUAU_NAMES
from ..luau.opcodes import Op, name_of
from ..opcodes import OpcodeTable
from ..opcodes.tables import LOOPS
from ..stack import opcodes as stack
from ..stack.model import StackPrototype
from .wire import number


def _bits(n: int, bits: int, *, signed: bool = False) -> int:
    lo = -(1 << (bits - 1)) if signed else 0
    if not lo <= n < lo + (1 << bits):
        raise LuaError(f"operand {n} is outside {lo}..{lo + (1 << bits) - 1}")
    return n & ((1 << bits) - 1)


def _args(tokens: list[str], count: int) -> list[int]:
    if len(tokens) != count:
        raise LuaError(f"expected {count} operands, got {len(tokens)}")
    return [number(x) for x in tokens]


def _branch(tokens: list[str], pc: int, *, step: int = 1, reverse: bool = False) -> None:
    if tokens and tokens[-1].startswith("@"):
        dest = number(tokens[-1][1:])
        if dest < 1:
            raise LuaError("PCs begin at 1")
        delta = dest - (pc + step)
        tokens[-1] = str(-delta if reverse else delta)


def _early_names(version: str) -> list[str]:
    if version == "4.0":
        return stack.V40
    if version == "3.1":
        return stack.V31
    if version == "3.2":
        return stack.V32
    if version == "2.4":
        return stack.EARLY[:-2]
    return stack.EARLY


@dataclass
class Codec:
    version: str
    order: ByteOrder
    width: int
    table: OpcodeTable | None
    custom: bool = False
    codes: dict[str, int] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        if self.table:
            for i, (n, _) in self.table.entries.items():
                self.codes[n] = i
                self.codes[f"{n}@{i}"] = i
        elif self.version in JIT_NAMES:
            self.codes = {n: i for i, n in enumerate(JIT_NAMES[self.version])}
        elif self.version.startswith("Luau "):
            revision = int(self.version.split()[1])
            self.codes = {name_of(i, revision): i for i in range(len(LUAU_NAMES))}
        else:
            self.codes = {n: i for i, n in enumerate(_early_names(self.version))}
            if self.version in ("3.1", "3.2"):
                self.codes["NOP"] = 255

    def decode_text(self, p: Prototype, r: dict) -> str:
        n, word, pc = r["name"], r["word"], r["pc"]
        if n.startswith("UNKNOWN_") or n in ("DATA", "AUX"):
            return f"{'WORD' if n.startswith('UNKNOWN_') else n} 0x{word:08x}"
        args: list[int | str]
        if isinstance(p, StackPrototype):
            row = p.rows[pc - 1]
            if self.version == "4.0":
                u = word >> 6
                if n in stack.AB4:
                    args = [u >> 9, u & 511]
                elif row.target is not None and n != "PUSHNILJMP":
                    args = [f"@{row.target + 1}"]
                elif n in ("ADDI", "PUSHINT"):
                    args = [u - 0x1FFFFFF]
                else:
                    args = [] if n in stack.NONE4 and not u else [u]
            elif row.opcode is None:
                args = [int(row.operands)]
            else:
                args = [f"0x{b:02x}" for b in row.raw[1:]]
        elif self.version in JIT_NAMES:
            args = [r["a"]]
            if r["mode"] == "ABC":
                args.extend([r["b"], r["c"]])
            elif r["target"] is not None or "region_end" in r:
                # LOOP and ILOOP encode the end of a region as a relative
                # operand even though control falls through to the next PC.
                args.append(f"@{r.get('region_end', r['target'])}")
            else:
                args.append(r["d"] - 65536 if n == "KSHORT" and r["d"] >= 32768 else r["d"])
        elif self.version.startswith("Luau "):
            target = f"@{r['target']}" if r["target"] is not None else None
            if r["mode"] == "E":
                args = [target or r["e"]]
            elif r["mode"] == "AD":
                args = [r["a"], target or r["d"]]
            else:
                args = [r["a"], r["b"], target or r["c"]]
        else:
            assert self.table is not None
            mode = r["mode"]
            target = f"@{r['target']}" if r["target"] is not None else None
            if mode == "Ax":
                args = [r["ax"]]
            elif mode == "sJ":
                args = [target or r["sj"]]
            elif mode in ("ABx", "AsBx"):
                args = [r["a"], target or r["bx" if mode == "ABx" else "sbx"]]
            else:
                args = [r["a"], r["b"], r["c"]]
                if self.table.has_k:
                    args.append(r["k"])
            if self.custom:
                n += f"@{r['opcode']}"
        return " ".join([n, *map(str, args)])

    def _puc(self, op: int, parts: list[str], pc: int) -> int:
        assert self.table is not None
        t = self.table
        name, mode = t.entries[op]
        opbits = t.opbits
        high = 32 - opbits
        size = high - t.abits
        if name == "JMP" or (name in LOOPS and mode != "ABC"):
            modern = t.version >= "5.4"
            _branch(
                parts,
                pc,
                step=2 if name == "FORPREP" and modern else 1,
                reverse=modern and name.endswith("LOOP"),
            )
        if mode in ("Ax", "sJ"):
            (v,) = _args(parts, 1)
            if mode == "sJ":
                v += (1 << (high - 1)) - 1
            return op | (_bits(v, high) << opbits)
        if mode in ("ABx", "AsBx"):
            a, bx = _args(parts, 2)
            if mode == "AsBx":
                bx += (1 << (size - 1)) - 1
            _bits(bx, size)
        else:
            a, b, c, *k = _args(parts, 3 + int(t.has_k))
            if mode == "vABC":
                if size != 17 or not k:
                    raise LuaError("vABC requires the Lua 5.5 layout")
                bx = _bits(k[0], 1) | (_bits(b, 6) << 1) | (_bits(c, 10) << 7)
            elif k:
                bx = (
                    _bits(k[0], 1) | (_bits(b, t.bbits) << 1) | (_bits(c, t.cbits) << (1 + t.bbits))
                )
            else:
                bx = (_bits(b, t.bbits) << t.cbits) | _bits(c, t.cbits)
        _bits(a, t.abits)
        body = (a << size) | bx if t.version == "5.0" else a | (bx << t.abits)
        return op | (body << opbits)

    def _stack4(self, op: int, n: str, parts: list[str], pc: int) -> int:
        if n in stack.AB4:
            a, b = _args(parts, 2)
            return op | (_bits(a, 17) << 15) | (_bits(b, 9) << 6)
        if n in stack.NONE4 and not parts:
            return op
        jump = n.startswith("JMP") or n.endswith(("FORPREP", "FORLOOP"))
        if jump:
            _branch(parts, pc)
        (u,) = _args(parts, 1)
        if jump or n in ("PUSHINT", "ADDI"):
            u += 0x1FFFFFF
        return op | (_bits(u, 26) << 6)

    @staticmethod
    def _luau(op: int, n: str, parts: list[str], pc: int) -> int:
        sample = Op(pc - 1, op, n)
        if n.startswith(("FASTCALL", "FASTPCALL")) or n == "FINCONSTRUCT":
            _branch(parts, pc, step=2)
        elif n == "LOADB" or sample.target is not None:
            _branch(parts, pc)
        if sample.mode == "AD":
            a, d = _args(parts, 2)
            return op | (_bits(a, 8) << 8) | (_bits(d, 16, signed=True) << 16)
        if sample.mode == "E":
            (e,) = _args(parts, 1)
            return op | (_bits(e, 24, signed=True) << 8)
        a, b, c = _args(parts, 3)
        return op | (_bits(a, 8) << 8) | (_bits(b, 8) << 16) | (_bits(c, 8) << 24)

    @staticmethod
    def _jit(op: int, n: str, parts: list[str], pc: int) -> int:
        _, bmode, cmode = jit_modes(n)
        if bmode:
            a, b, c = _args(parts, 3)
            return op | (_bits(a, 8) << 8) | (_bits(c, 8) << 16) | (_bits(b, 8) << 24)
        if cmode == "jump":
            _branch(parts, pc)
        a, d = _args(parts, 2)
        if cmode == "jump":
            d += 32768
        return op | (_bits(a, 8) << 8) | (_bits(d, 16, signed=cmode == "lits") << 16)

    def encode(self, name: str, parts: list[str], pc: int) -> bytes:
        if name in ("WORD", "DATA", "AUX"):
            (word,) = _args(parts, 1)
            _bits(word, 32)
        elif self.version in ("3.1", "3.2") and pc in (1, 2):
            allowed = ("STACK",) if pc == 1 else ("ARGS", "VARARGS")
            if name not in allowed:
                raise LuaError("invalid stack or argument descriptor")
            (arg,) = _args(parts, 1)
            flag = 64 if self.version == "3.1" else 128
            return bytes([_bits(arg + (flag if name == "VARARGS" else 0), 8)])
        else:
            if name not in self.codes or name.startswith("UNKNOWN_"):
                raise LuaError(f"unknown instruction {name!r}")
            op = self.codes[name]
            if self.table:
                word = self._puc(op, parts, pc)
            elif self.version in JIT_NAMES:
                word = self._jit(op, name, parts, pc)
            elif self.version.startswith("Luau "):
                word = self._luau(op, name, parts, pc)
            elif self.version == "4.0":
                word = self._stack4(op, name, parts, pc)
            else:
                return bytes([op, *(_bits(number(x), 8) for x in parts)])
        return word.to_bytes(self.width, self.order)
