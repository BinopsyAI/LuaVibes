# Lossless assembly

Use `-d` to read a listing and `--assembly` when the next step is to rebuild a chunk. A LuaVibes assembly file carries instruction fields, serialized data and native function order. It can reproduce bytes that have no unique source-level spelling, including padding, string references, floating-point payloads and stripped metadata.

## Rebuild a chunk

```sh
sample=tests/fixtures/chunks/ppc64-5.5-debug.luac
luavibes --assembly "$sample" -o example.lasm
luavibes --assemble example.lasm -o rebuilt.luac
cmp "$sample" rebuilt.luac
luavibes --compare "$sample" rebuilt.luac
```

The same operation works through pipes.

```sh
luavibes --assembly "$sample" | luavibes --assemble - -o - | cmp "$sample" -
luavibes --luau --assembly tests/fixtures/luau/v07-table.luac -o table.lasm
luavibes --assemble table.lasm -o table.luac
```

Specify `-o FILE` for binary output. An explicit `-o -` permits a pipe. LuaVibes refuses to write assembled bytes to a terminal. For batch use, select separate directories.

```sh
luavibes --recursive --assembly tests/fixtures/chunks/ -o listings/
luavibes --recursive --assemble listings/ -o rebuilt/
```

The reproducible unit is one chunk, from the first signature byte or explicit Luau start through the final record. A shebang, container, surrounding data and adjacent chunks are excluded. A container with several chunks needs `-o DIR` or `--offset N`. Original file offsets are comments. The assembled chunk begins at byte zero.

```python
from pathlib import Path
from luavibes import assemble, assembly, scan

data = Path("tests/fixtures/containers/sample.so").read_bytes()
for item in scan(data):
    text = assembly(data, offset=item.offset)
    assert assemble(text) == data[item.offset : item.offset + item.length]
```

## Reading a listing

The following lines are an excerpt from `example.lasm`. Use the complete file for assembly.

```text
.luavibes 1 5.5 big 4
...
.code main
  1: VARARGPREP 0 0 0 0
  2: NEWTABLE 0 0 7 0
  3: EXTRAARG 0
  4: LOADI 1 0
  5: LOADK 2 0
...
.end
```

The first line declares the listing version, format, byte order and instruction storage width. Lines beginning with `.op` preserve a custom opcode table. A custom instruction includes its ordinal as `NAME@N` so two encodings of the same operation remain distinct. `.override` retains an explicit PUC version override, including the original version tag.

| Directive | Representation |
|---|---|
| `.header` | The serialized header as hexadecimal bytes |
| `.code PATH`, `.end` | All instructions of one prototype, in file order |
| `.u8`, `.u16le`, `.u32be`, `.i64le` and related widths | Unsigned or signed integers in the indicated byte order |
| `.f32le`, `.f64be` and the opposite orders | The integer bit pattern of a floating-point field |
| `.v54`, `.v55` | The two different PUC variable-length integer encodings |
| `.uleb` | Unsigned little-endian base-128 groups in Luau or LuaJIT |
| `.bytes` | Strings, debug deltas, alignment, type data and other byte runs |

Metadata fields occupy their original positions. Comments beginning with `;` are optional. Byte directives and instruction operands are authoritative. A printed name, value or offset in a comment has no effect on the assembled output. The assembler consumes the encoded value of a variable integer. For example, the signed Lua 5.5 integer payload is already zigzag-encoded.

| Instruction family | Assembly operands |
|---|---|
| PUC `ABC` and `vABC` | `A B C` with a final `k` in 5.4 and later, including fields not printed by `luac` |
| PUC `ABx`, `AsBx` | `A Bx` or `A sBx`, using unsigned pool indices |
| PUC `Ax`, `sJ` | The single payload or signed jump distance |
| LuaJIT | `A B C` or `A D`, with signed `KSHORT` and native object indices |
| Luau | `A B C`, `A D`, or `E`. A separate `AUX` holds a second word |
| Lua 4.0 | `A B`, an unsigned operand, a signed operand, or no operands |
| Earlier Lua | Native opcode names followed by the original operand bytes, including relocation links. The 3.x stack and parameter descriptors use their logical counts |

`@N` in a branch operand names a one-based destination PC within that function. The encoder computes the signed, biased or loop-specific displacement. Early byte-addressed jumps keep their operand bytes. `WORD` preserves an unknown opcode. `DATA` preserves an inline 5.1 table extension.

## Check an edit

In `example.lasm`, changing only `4: LOADI 1 0` to `4: LOADI 1 3` changes the immediate at PC 4. Rebuild and run `--compare` to inspect the first different instruction and its two offsets. This changes the program.

The assembler checks field ranges, PC numbering, closed sections, decoded word boundaries and function paths. It reparses the completed bytes and checks supported references before writing. A length-changing edit may require adjusting counts, alignment, debug ranges, labels and enclosing record sizes. The format is specific to LuaVibes. Use a matching compiler for general source edits.

The checks establish layout consistency only. They neither prove that a chunk is safe to execute nor establish the behavior of modified bytecode.
