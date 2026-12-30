# Working with LuaVibes

## Inspecting a binary

`scan` yields an `Embedded` record for each complete, nonoverlapping chunk in file order. Every result includes `container`, `architecture`, `offset`, `length`, `source`, `version` and `chunk`. `metadata()` returns JSON-compatible values. The scanner searches whole ELF and PE images, including overlays. In universal Mach-O images it confines each read to a declared architecture slice.

The example selects one embedded chunk without invoking a platform loader.

```python
from luavibes import load, scan

path = "tests/fixtures/containers/sample.so"
first, second = scan(path)
assert first.offset == 0x560 and first.version == "5.3"
assert first.chunk.header.endian == "big"
assert second.offset == 0x860 and second.version == "5.5"
assert load(path, second.offset) == second.chunk
```

The binary reader tracks a chunk's start separately from the file position. Lua 5.5 instruction and line-anchor alignment therefore works at unaligned embedded offsets. The parser stops at the end of the last prototype record. A signature inside a constant does not split the chunk.

The [dialect guide](dialects.md) covers shebangs and LuaJIT. `load` parses one chunk including its debug data. A nonzero offset is allowed, as are trailing bytes. `scan` additionally checks instruction references before accepting a candidate. `disassemble` can diagnose invalid operands in a structurally readable chunk. `decompile` checks the operands and rejects instructions whose meaning it cannot recover.

## Reading the output

| Field | Meaning |
|---|---|
| `main.0.1` | Second child of the first child of the root function |
| `pc`, `target` in listings | One-based instruction numbers, as in `luac -l` |
| `offset` | Zero-based absolute file byte offset |
| `R3`, `K2`, `U0` | Register 3, constant 2 and upvalue 0 within the function |
| `[-]` | No positive source line recorded |
| `B7` in an SSA dump | Basic block beginning at zero-based PC 7 |
| `R3.2` | Version 2 of register 3 in the SSA graph |
| `phi(B2=R3.1, B4=R3.2)` | The incoming value of a register depends on the predecessor block |
| `locals[].start`, `locals[].end` in JSON | Raw zero-based half-open debug lifetime |
| `word`, `opcode`, `mode` | Original encoded word, ordinal and field format. Variable-length stack instructions also have a byte count |
| `semantic` | Operation family shared by related encodings |

The text listing follows the numeric conventions of each version. For Lua 5.1 through 5.3 a negative constant operand `-n` denotes `K[n-1]`. Lua 5.4 and 5.5 print the constant flag as `k` on applicable operands. The JSON dictionary also gives the decoded fields, resolved register reads and writes, constant indexes and upvalue indexes. Only fields used by that opcode are meaningful. Open calls and varargs have dynamic result counts. Their register sets conservatively cover the rest of the frame.

For PUC-Lua and Luau, a range ending in `..top` has a runtime-dependent length. In JSON, `open_read_from` and `open_write_from` give the first register of each such range when present. The `reads` and `writes` arrays contain only addressable frame slots. For instance, `read R6, R7..top` identifies a function at R6 and a variable number of arguments starting at R7. See [LuaJIT listings](dialects.md#format-details) for fixed arguments followed by a separately encoded open tail.

Constants retain byte strings, integers and floating-point values separately. JSON string constants include exact hexadecimal bytes, even for invalid UTF-8. Lua literals use fixed-width decimal escapes when needed, so the output remains valid in Lua 5.1. The decompiler makes single-result calls explicit where Lua would otherwise expand multiple results.

See [inspection](inspection.md) for native block graphs, operand references, function selection, the difference report and the offline explorer. The [version guide](versions.md) covers Lua 5.0, older stack machines and Luau.

## Parser limits

Use `Limits` to choose tighter ceilings. The defaults allow a nesting depth of 100, 20,000 prototypes, two million aggregate vector entries and 64 MiB of aggregate string content. Reused Lua 5.5 strings count toward the expanded byte budget. The scanner bounds the number of candidate signatures per input. Very large listings can still require significant memory. These limits do not sandbox subsequently running the output.

```python
from luavibes import Limits, LuaError, load

try:
    load("tests/fixtures/chunks/armv7-5.5-debug.luac", limits=Limits(depth=0))
except LuaError as problem:
    print(problem)
```

## Custom mapping

`OpcodeTable.read(path)` accepts the mapping syntax in `tests/fixtures/idle_heroes.txt`. The file begins with a version and optional layout declarations. The following fragment describes three ordinal assignments.

```text
VERSION 51
OPBITS 6
ABITS 8
BBITS 9
CBITS 9
HASKFLAG FALSE
0 MOVE ABC
1 LOADK ABX
30 RETURN ABC
```

Use a complete map for a real input. Multiple ordinals can map to the same operation. Missing entries appear as `UNKNOWN_n`. The declared fields and optional k bit must total 32 bits. Supported format names include `ABC`, `vABC`, `ABx`, `AsBx`, `Ax` and `sJ`. Semantics and register/constant conventions still follow the selected stock Lua version. A mapping does not implement an arbitrary modified VM.

```python
from luavibes import OpcodeTable, disassemble, load

table = OpcodeTable.read("tests/fixtures/idle_heroes.txt")
# For a chunk using this specific mapping
# print(disassemble(load("custom.luac", version="5.1"), table=table))
```

## How reconstruction works

1. The header selects a version-specific reader. Lua 5.1 and 5.2 supply explicit byte order and numeric layout. Subsequent versions use integer and floating-point sentinels. Lua 5.4 and 5.5 mark opposite ends of variable-length integers. Lua 5.5 also uses zigzag integers, a chunk-wide string pool and aligned records.
2. The decoder distinguishes signed offsets, register/constant operands, immediate arithmetic, variant table fields, extension words and Lua 5.1 inline capture bindings. The disassembler keeps original PCs and raw words.
3. The IR maps operations to register effects. The CFG splits tests into taken and skipped edges and models the conditional assignment of `TESTSET` on the jump edge. Dominators use reverse postorder iteration. A synthetic exit lets the reverse graph join separate returns for post-dominators.
4. Backward liveness prunes phi placement on iterated dominance frontiers. A recorded local that starts at a merge also retains its initializer, even if the program never reads it again. An explicit stack renames registers along the dominator tree. A worklist propagates known values through copies and equal phi inputs. Constant evaluation avoids overflow-sensitive arithmetic and assumptions about captured slots.
5. Debug intervals associate SSA values with names. Stripped functions receive deterministic names. The lifter reconstructs calls, table accesses, closures and open results, using the companion metamethod instruction to restore operand order. Reused captured slots may require explicit mutable cells.
6. The structurer recognizes loop headers and latches, nested branches, short-circuit diamonds, early exits and lexical close boundaries. Remaining transfers can use `goto` on Lua 5.2 or later. Lua 5.1 can represent some forward transfers with a guard variable. Jumps to an enclosing loop header can be routed to its end so the guard clears before the next iteration. Ambiguous or unsupported shapes raise `ReconstructionError`.
7. The emitter renders an AST. It can introduce temporaries to preserve side effects and use a small helper for open-ended table flushes that cannot be combined with their constructor. Lua 5.0 and 5.5 can use counted argument tables for open lists. The other register versions use a helper that captures `select` at chunk entry. Lua 5.5 duplicate-global checks capture `error`. When a Lua 5.1 or LuaJIT global key cannot round-trip as an identifier, the emitter indexes the current function's environment with the escaped key. This requires `getfenv`. The generated code assumes the relevant standard functions are available at chunk entry and can tolerate later reassignment.

The analysis API exposes `luavibes.analysis.analyze(prototype, version)` and `luavibes.analysis.dump_ssa(chunk)`. Pass `vm_effects=True` to `analyze` for the additional implicit reads, conditional writes and tail-call continuations shown by inspection commands. No analysis step uses a platform Lua interpreter.

The source emitter can also analyze skipped register code with `analyze(..., inactive=True)`. It gives each disconnected region an entry, solves register liveness within the region and keeps its values separate from the live program. The original control-flow graph still determines reachability. A skipped write cannot become an incoming value of a live join or change a propagated constant. LuaJIT can express remaining transfers with native `goto` labels.

## Reconstruction details

- The listing reports possible register writes, including conversion of the initial index, limit and step by a numeric loop. Lua 5.4 also initializes a separate control variable. In 5.5 the loop step stays in `A+1` during the latch.
- Capture analysis follows open upvalues across branches and back edges. When a close can reach an open binding, an escaping closure must keep the old value cell if the slot is reused. Separate captures can instead use independent locals when the earlier binding is confined to one straight-line region. A captured iterator variable closed on every pass can belong directly to its `for` loop.
- Multiple transfers to the same loop header can represent alternative arms of one loop. LuaVibes checks for actions on the closing jump before combining them. Adjacent predicate jumps are combined only when no other edge can enter the tests. The source may keep explicit guards where there is no such proof.
- A single nil load can fill many list positions. LuaVibes folds these into explicit nil fields when each register has a single matching use in the same list batch. In Lua 5.5 a constructor's register can change how the compiler groups list writes. Keeping the allocation on the same side of a batch boundary prevents a delayed list write from overwriting an intervening keyed field.
- Table constructor folding stops when a later write can overlap an earlier entry. The VM may flush a pending array part after keyed fields or use a precompiled LuaJIT template. The order matters even when the later value is a constant. For an unobserved empty table followed by a single list fill, LuaVibes can keep intermediate computations in place and emit a constructor at the fill. This avoids an additional global lookup of `select`.
- The structurer checks the lifetime of each to-be-closed variable before it replaces a branch with a loop. A zero-iteration loop and a loop whose body always returns still have a normal exit.
- PUC-Lua 5.1 through 5.3.3 can keep excess expressions in a generic `for` active through the first local declaration. LuaVibes retains that structure when it affects a live slot. Use the same compiler revision to reproduce this behavior. Newer compilers may treat that source differently.
- The emitter prints long operator chains using the parser's associativity. It keeps grouping for arithmetic and comparison operands. Consecutive `and` or `or` terms can use a flat chain when they select the same operand in the same order. Side effects, integer operations and overloaded operators can distinguish a change of grouping.
- In JSON, the `semantic` field identifies the operation family. `LEN` is the length operation. `LE` compares two operands. The SSA dump follows the chunk's numeric layout when computing a constant string length. Library callers can pass `header=chunk.header` to `analyze` to retain this information.

## References

Wire-format and instruction behavior follow the pinned PUC-Rio sources for [5.1](https://www.lua.org/source/5.1/), [5.2](https://www.lua.org/source/5.2/), [5.3](https://www.lua.org/source/5.3/), [5.4](https://www.lua.org/source/5.4/) and [5.5](https://www.lua.org/source/5.5/). Useful files are `ldump.c`, `lundump.c`, `lopcodes.h`, `lopcodes.c`, `lvm.c` and `luac.c`. The CFG and SSA implementation uses the standard algorithms described by Cooper, Harvey and Kennedy in *A Simple, Fast Dominance Algorithm* and by Cytron et al. in *Efficiently Computing Static Single Assignment Form and the Control Dependence Graph*.
