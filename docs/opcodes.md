# Disassembler reference

Use `luavibes -d file.luac` for a text listing, `luavibes --disasm --json file.luac` for machine-readable output, and `luavibes --ssa-dump file.luac` to follow register definitions through branches. The names and ordinals below apply to the stock compilers. The same table applies on every CPU once the reader has converted each instruction word from the file's byte order.

## Instruction fields

| Versions | Bits from least to most significant |
|---|---|
| 5.0 | opcode 6, C 9, B 9, A 8 |
| 5.1 to 5.3 | opcode 6, A 8, C 9, B 9 |
| 5.4 to 5.5 | opcode 7, A 8, k 1, B 8, C 8 |
| 5.5 `vABC` | opcode 7, A 8, k 1, vB 6, vC 10 |

- `ABC` supplies the individual operands used by the operation. Lua 5.0 uses an RK offset of 250. In 5.1 through 5.3 the high bit of an RK operand selects the constant pool. Starting in 5.4 the opcode and k bit specify the operand kind.
- `ABx` uses the remaining bits outside A and the opcode as one unsigned value. `AsBx` applies a bias of 131071 in Lua 5.0 to 5.3 or 65535 in 5.4 and 5.5.
- `Ax` combines all bits above the opcode into an extended operand. `sJ` uses those bits for a signed jump with a bias of 16777215. In 5.4 and 5.5, immediate `sB` and `sC` subtract 127 from the raw field.
- `vABC` in 5.5 is used by `NEWTABLE` and `SETLIST`. The listing presents the six- and ten-bit operands directly, including in the `b` and `c` fields of JSON.
- Tests conditionally skip the following instruction. The paired `JMP` has the actual jump destination. For numeric loops, the encoded 5.4+ `FORPREP` branch points to the loop exit and `FORLOOP` steps backward.
- In Lua 5.0 and 5.1, the words after `CLOSURE` can describe capture bindings. In 5.1 an extended `SETLIST` has a raw continuation word, shown as `DATA`. Lua 5.2 onward use `EXTRAARG`. In 5.4 and 5.5, `MMBIN` and its variants describe the metamethod path of the previous arithmetic instruction.
- The shift-immediate ordinals are reversed between 5.4 and 5.5. Lua 5.5 adds `GETVARG` for indexed access to a named vararg parameter and `ERRNNIL` for duplicate global definitions.

## Ordinal and encoding by release

Each cell gives the decimal opcode and the encoding. A dash means the version has no separate opcode with that name. The main validation reads the [upstream sources](https://www.lua.org/ftp/) for 5.1 through 5.5 and checks 293 entries. The [historical suite](versions.md) exercises every one of the 35 Lua 5.0 opcodes. For byte-level round trips see [assembly](assembly.md).

| Mnemonic | 5.0.3 | 5.1.5 | 5.2.4 | 5.3.6 | 5.4.9 | 5.5.1 |
|---|---|---|---|---|---|---|
| `ADD` | 12 ABC | 12 ABC | 13 ABC | 13 ABC | 34 ABC | 34 ABC |
| `ADDI` | – | – | – | – | 21 ABC | 21 ABC |
| `ADDK` | – | – | – | – | 22 ABC | 22 ABC |
| `BAND` | – | – | – | 20 ABC | 41 ABC | 41 ABC |
| `BANDK` | – | – | – | – | 29 ABC | 29 ABC |
| `BNOT` | – | – | – | 26 ABC | 50 ABC | 50 ABC |
| `BOR` | – | – | – | 21 ABC | 42 ABC | 42 ABC |
| `BORK` | – | – | – | – | 30 ABC | 30 ABC |
| `BXOR` | – | – | – | 22 ABC | 43 ABC | 43 ABC |
| `BXORK` | – | – | – | – | 31 ABC | 31 ABC |
| `CALL` | 25 ABC | 28 ABC | 29 ABC | 36 ABC | 68 ABC | 68 ABC |
| `CLOSE` | 33 ABC | 35 ABC | – | – | 54 ABC | 54 ABC |
| `CLOSURE` | 34 ABx | 36 ABx | 37 ABx | 44 ABx | 79 ABx | 79 ABx |
| `CONCAT` | 19 ABC | 21 ABC | 22 ABC | 29 ABC | 53 ABC | 53 ABC |
| `DIV` | 15 ABC | 15 ABC | 16 ABC | 18 ABC | 39 ABC | 39 ABC |
| `DIVK` | – | – | – | – | 27 ABC | 27 ABC |
| `EQ` | 21 ABC | 23 ABC | 24 ABC | 31 ABC | 57 ABC | 57 ABC |
| `EQI` | – | – | – | – | 61 ABC | 61 ABC |
| `EQK` | – | – | – | – | 60 ABC | 60 ABC |
| `ERRNNIL` | – | – | – | – | – | 82 ABx |
| `EXTRAARG` | – | – | 39 Ax | 46 Ax | 82 Ax | 84 Ax |
| `FORLOOP` | 28 AsBx | 31 AsBx | 32 AsBx | 39 AsBx | 73 ABx | 73 ABx |
| `FORPREP` | – | 32 AsBx | 33 AsBx | 40 AsBx | 74 ABx | 74 ABx |
| `GEI` | – | – | – | – | 65 ABC | 65 ABC |
| `GETFIELD` | – | – | – | – | 14 ABC | 14 ABC |
| `GETGLOBAL` | 5 ABx | 5 ABx | – | – | – | – |
| `GETI` | – | – | – | – | 13 ABC | 13 ABC |
| `GETTABLE` | 6 ABC | 6 ABC | 7 ABC | 7 ABC | 12 ABC | 12 ABC |
| `GETTABUP` | – | – | 6 ABC | 6 ABC | 11 ABC | 11 ABC |
| `GETUPVAL` | 4 ABC | 4 ABC | 5 ABC | 5 ABC | 9 ABC | 9 ABC |
| `GETVARG` | – | – | – | – | – | 81 ABC |
| `GTI` | – | – | – | – | 64 ABC | 64 ABC |
| `IDIV` | – | – | – | 19 ABC | 40 ABC | 40 ABC |
| `IDIVK` | – | – | – | – | 28 ABC | 28 ABC |
| `JMP` | 20 AsBx | 22 AsBx | 23 AsBx | 30 AsBx | 56 sJ | 56 sJ |
| `LE` | 23 ABC | 25 ABC | 26 ABC | 33 ABC | 59 ABC | 59 ABC |
| `LEI` | – | – | – | – | 63 ABC | 63 ABC |
| `LEN` | – | 20 ABC | 21 ABC | 28 ABC | 52 ABC | 52 ABC |
| `LFALSESKIP` | – | – | – | – | 6 ABC | 6 ABC |
| `LOADBOOL` | 2 ABC | 2 ABC | 3 ABC | 3 ABC | – | – |
| `LOADF` | – | – | – | – | 2 AsBx | 2 AsBx |
| `LOADFALSE` | – | – | – | – | 5 ABC | 5 ABC |
| `LOADI` | – | – | – | – | 1 AsBx | 1 AsBx |
| `LOADK` | 1 ABx | 1 ABx | 1 ABx | 1 ABx | 3 ABx | 3 ABx |
| `LOADKX` | – | – | 2 ABx | 2 ABx | 4 ABx | 4 ABx |
| `LOADNIL` | 3 ABC | 3 ABC | 4 ABC | 4 ABC | 8 ABC | 8 ABC |
| `LOADTRUE` | – | – | – | – | 7 ABC | 7 ABC |
| `LT` | 22 ABC | 24 ABC | 25 ABC | 32 ABC | 58 ABC | 58 ABC |
| `LTI` | – | – | – | – | 62 ABC | 62 ABC |
| `MMBIN` | – | – | – | – | 46 ABC | 46 ABC |
| `MMBINI` | – | – | – | – | 47 ABC | 47 ABC |
| `MMBINK` | – | – | – | – | 48 ABC | 48 ABC |
| `MOD` | – | 16 ABC | 17 ABC | 16 ABC | 37 ABC | 37 ABC |
| `MODK` | – | – | – | – | 25 ABC | 25 ABC |
| `MOVE` | 0 ABC | 0 ABC | 0 ABC | 0 ABC | 0 ABC | 0 ABC |
| `MUL` | 14 ABC | 14 ABC | 15 ABC | 15 ABC | 36 ABC | 36 ABC |
| `MULK` | – | – | – | – | 24 ABC | 24 ABC |
| `NEWTABLE` | 10 ABC | 10 ABC | 11 ABC | 11 ABC | 19 ABC | 19 vABC |
| `NOT` | 18 ABC | 19 ABC | 20 ABC | 27 ABC | 51 ABC | 51 ABC |
| `POW` | 16 ABC | 17 ABC | 18 ABC | 17 ABC | 38 ABC | 38 ABC |
| `POWK` | – | – | – | – | 26 ABC | 26 ABC |
| `RETURN` | 27 ABC | 30 ABC | 31 ABC | 38 ABC | 70 ABC | 70 ABC |
| `RETURN0` | – | – | – | – | 71 ABC | 71 ABC |
| `RETURN1` | – | – | – | – | 72 ABC | 72 ABC |
| `SELF` | 11 ABC | 11 ABC | 12 ABC | 12 ABC | 20 ABC | 20 ABC |
| `SETFIELD` | – | – | – | – | 18 ABC | 18 ABC |
| `SETGLOBAL` | 7 ABx | 7 ABx | – | – | – | – |
| `SETI` | – | – | – | – | 17 ABC | 17 ABC |
| `SETLIST` | 31 ABx | 34 ABC | 36 ABC | 43 ABC | 78 ABC | 78 vABC |
| `SETLISTO` | 32 ABx | – | – | – | – | – |
| `SETTABLE` | 9 ABC | 9 ABC | 10 ABC | 10 ABC | 16 ABC | 16 ABC |
| `SETTABUP` | – | – | 8 ABC | 8 ABC | 15 ABC | 15 ABC |
| `SETUPVAL` | 8 ABC | 8 ABC | 9 ABC | 9 ABC | 10 ABC | 10 ABC |
| `SHL` | – | – | – | 23 ABC | 44 ABC | 44 ABC |
| `SHLI` | – | – | – | – | 33 ABC | 32 ABC |
| `SHR` | – | – | – | 24 ABC | 45 ABC | 45 ABC |
| `SHRI` | – | – | – | – | 32 ABC | 33 ABC |
| `SUB` | 13 ABC | 13 ABC | 14 ABC | 14 ABC | 35 ABC | 35 ABC |
| `SUBK` | – | – | – | – | 23 ABC | 23 ABC |
| `TAILCALL` | 26 ABC | 29 ABC | 30 ABC | 37 ABC | 69 ABC | 69 ABC |
| `TBC` | – | – | – | – | 55 ABC | 55 ABC |
| `TEST` | 24 ABC | 26 ABC | 27 ABC | 34 ABC | 66 ABC | 66 ABC |
| `TESTSET` | – | 27 ABC | 28 ABC | 35 ABC | 67 ABC | 67 ABC |
| `TFORCALL` | – | – | 34 ABC | 41 ABC | 76 ABC | 76 ABC |
| `TFORLOOP` | 29 ABC | 33 ABC | 35 AsBx | 42 AsBx | 77 ABx | 77 ABx |
| `TFORPREP` | 30 AsBx | – | – | – | 75 ABx | 75 ABx |
| `UNM` | 17 ABC | 18 ABC | 19 ABC | 25 ABC | 49 ABC | 49 ABC |
| `VARARG` | – | 37 ABC | 38 ABC | 45 ABC | 80 ABC | 80 ABC |
| `VARARGPREP` | – | – | – | – | 81 ABC | 83 ABC |
