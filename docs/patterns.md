# Reading compiler evidence

A Lua chunk records a program after parsing, register assignment and any compile-time optimizations. Evidence can recover the operand order of an expression, show how many results a call produces, or explain why an earlier expression has disappeared. Even a complete instruction match generally leaves several possible source programs.

## Start with one function

```sh
sample=tests/fixtures/chunks/ppc64-5.5-debug.luac
luavibes --patterns "$sample"
luavibes --patterns --json -f main.0 --no-children "$sample"
luavibes --html "$sample" -o study.html
luavibes --source-map recovered.map.json -o recovered.lua "$sample"
luavibes --no-patterns -o baseline.lua "$sample"
```

Use the **Patterns** tab in `study.html`. Each row links to an instruction and shows the pair of reference examples behind the observation. Select a row to inspect the native instruction and the recovered line. Use the filter to search the examples, a mnemonic or a decision. A complete match appears only for whole-program inspection.

| Evidence | Interpretation |
|---|---|
| Encoding | An observable instruction or operand such as a fixed result count or arithmetic tag method. |
| Ambiguous | A reference compiler can remove a distinction. The examples illustrate alternatives. An arbitrary numeric load alone cannot establish a particular folding history. |
| Reconstruction | A rule affected the source emitted for this function. Names of generated locals remain synthetic. |
| Complete program match | The decoded functions, instructions and typed pools agree with a reference output under the matching profile. This supplies possible sources, with no uniqueness claim. |

Both the command line and the library perform static analysis. Only the separate build and validation tools require the pinned compilers. The ordinary CLI never runs a chunk. The optional `--verify` path compiles generated text and compares the emitted program.

## Compare compilers offline

```sh
luavibes --pattern-catalog --html -o patterns.html
luavibes --pattern-catalog constant --html --pattern-profile 'Lua 5.4' -o constants.html
```

Open `patterns.html` locally. The initial comparison shows how Luau 14 compiles `return 6 * 7` at two optimization levels. At level 0 the multiplication is still present. At level 2 the program loads `42`. Use **Use on A** under the optimized listing to compare it with a different source that compiled to the same program. Both sides can switch between compiler versions, targets and options. Each panel includes its compiler source pin and decoded program fingerprint.

Use `pattern_browser()` in Python to produce the same offline page. With a probe or topic filter, the page only embeds that selection. `pattern_catalog(include_programs=True)` returns the complete data for a custom tool.

## Four examples

### Recovering evaluation order

```sh
luavibes --pattern-catalog gt.calls --pattern-profile 'Lua 5.4'
```

The source `return F() > G()` first evaluates `F()` and then `G()`. The compiler compares their results with `LT` in the opposite operand order. Simply printing `G() < F()` could reverse side effects. LuaVibes checks the order in which the operands were produced, the comparison polarity and the surrounding control flow. When the evidence agrees, it emits `F() > G()`. It never converts `not (a < b)` to `a >= b`, which can change behavior for NaN or tag methods.

### Identical operations can have different spellings

```sh
luavibes --pattern-catalog constant --pattern-profile 'Lua 5.4'
luavibes --pattern-catalog immediate --pattern-profile 'Lua 4.0'
luavibes --pattern-catalog immediate --pattern-profile 'Lua 5.4'
```

In the 5.4 reference builds `return 42`, `return 6 * 7` and `return 17 + 25` give identical executable output. The decompiler returns the value `42`. It cannot infer which arithmetic was written.

The 4.0 writer emits the same negative addition immediate for `X - 3` and `X + (-3)`. The 5.4 and 5.5 writers preserve more information. In those versions the companion `MMBINI` distinguishes subtraction from addition. A left shift can likewise use `SHRI` with a negated count and a left-shift tag method. The operands and tag determine the operation even for a count of zero.

### Precision lost in the compiler

```sh
luavibes --pattern-catalog precision --html -o precision.html
luavibes --pattern-catalog precision.next --pattern-profile 'Lua 5.4 float32 int32'
```

Compare `return 16777217.0` in the standard and 32-bit numeric builds. The standard build preserves the value. The 32-bit build rounds it to `16777216.0`, which also has its own source spelling. An integer literal without the decimal point can still have the exact integer value on Lua 5.3 and later. The database retains that distinction.

A 32-bit processor can use 64-bit floating-point numbers. A 64-bit processor can use 32-bit floating-point numbers. The profile follows the number widths in the chunk. LNUM32 names an integer configuration and has a separate profile.

### When releases disagree

```sh
luavibes --pattern-catalog gt.call-number.direct --pattern-profile 'Lua 5.1' --json
luavibes --pattern-catalog lt.number-call --pattern-profile 'Lua 5.1' --json
```

For `F() > 3` and `3 < F()`, the pinned 5.1.1 compiler can place the global name and numeric constant in the same order. The 5.1.5 compiler distinguishes them. The shared 5.1 header does not identify which patch release was used. A conflicting allocation rule is withheld. On supported profiles where the pool evidence is consistent, the rule requires first use at function entry. A previously interned constant is insufficient.

## How registers guide recovery

Consider two functions with similar return values.

```lua
local function direct(a)
  return lookup(a) * 10
end

local function bound(a)
  local x = lookup(a)
  return x * 10
end
```

In a typical Lua 5.1 build, `direct` multiplies in the register that held the call result. In `bound`, the compiler keeps that register for `x` and writes the product into a higher slot. LuaVibes checks which instruction defined each value, which paths read it and whether a closure can observe it. When the evidence supports a binding, the decompiler keeps a local even if it has just one reader. Stripping can erase the name `x`.

The same checks help recover expressions that span several basic blocks. In `consume(a:m(b == c))`, the receiver and method lookup must stay ahead of the comparison. In `x, y = read()`, reverse copies from two consecutive result slots can represent a single assignment. If either result has another reader, the copies may be significant.

Different compilers leave different clues.

| Evidence | How it affects recovery |
|---|---|
| Lua 5.1 skips some initial nil loads | An unused slot below the first write can still affect every subsequent register number. |
| A conditional can test a register or copy it along just one edge | LuaVibes checks the destination before recovering `and` and `or`. This keeps a selected `nil` or `false` value distinct from a Boolean comparison. |
| The VM closes a captured slot before the next declaration reuses it | The earlier local can end inside a `do` block while its closure retains the old binding. Iterator variables can need a fresh binding on each iteration. |
| A closure moves into the next slot before a call | If the call is the copy's only use, the move is evidence of a separate local binding. Reusing a loop's old register can otherwise hide the distinction. |
| A zero load and `UNM` use the same slot | LuaJIT and modern PUC-Lua can leave the negation of floating zero until runtime. LuaVibes keeps that negation in the expression. The sign is observable through division. |
| LuaJIT uses `ISNEXT` and `ITERN` for specialized iteration | LuaVibes follows local copies and inherited captures. The `iterator-alias` diagnostic identifies a recovered alias for a bare global, and `iterator-spelling` identifies a synthesized local or parameter name that preserves the specialized step in a stripped dump. |
| Lua 5.4 and 5.5 encode the first free slot in the final empty return | A temporary can disappear from the output when its value is returned directly. A local may instead need a shorter `do ... end` scope. |
| LuaJIT retains a live register count on jumps | A released temporary can show where a group of negated tests ended. A remaining `LOOP` marker can identify a single-pass `repeat` even after the compiler eliminated its final test. |
| PUC-Lua writes keyed fields immediately and flushes list items in batches | A computed key can refer to a pending numeric position. LuaVibes checks the allocation, write order and list offsets before rebuilding the constructor. Lua 5.5 varies the batch width with the available registers. |

In the tested PUC-Lua builds, `{first(), [key()] = value(), tail()}` evaluates the four calls in order. The first call supplies one value and the final call may supply many. The compiler can defer storing the first value until after the keyed write. Replacing these operations with separate assignments can change which value survives a collision or which length Lua reports for a table with holes.

The pattern report lists decisions supported by the packaged compiler examples. Other checks use the current function's instructions and control flow directly. The source map links recovered expressions to their instruction ranges. Even an exact match leaves comments, missing names and equivalent spellings unresolved.

## Use from Python

```python
from luavibes import compiler_patterns, load, pattern_catalog, reconstruct

chunk = load("tests/fixtures/chunks/ppc64-5.5-debug.luac")
view = compiler_patterns(chunk)
print(view["profile"], view["program"]["status"])
for function in view["functions"]:
    for item in function["observations"] + function["decisions"]:
        print(function["path"], item["pc"], item["detail"])

recovery = reconstruct(chunk)
baseline = reconstruct(chunk, use_patterns=False)
print(len(recovery.pattern_evidence), len(recovery.pattern_conflicts))
example = pattern_catalog("gt.calls.direct", profile="Lua 5.4")
print(example["probes"])
```

Use `load_luau` or `--luau` for Luau. `compiler_patterns` accepts `function` and `children` in the same way as other [inspection views](inspection.md). `pattern_catalog()` returns the profile summary, available topics and examples. A query accepts a topic, probe name, dotted prefix or the exact probe ID from an evidence record. With a query, `results` maps probe IDs to program fingerprints and compiler configurations. `producers` records the source pins, target, flags and optimizer options. `programs` contains the corresponding decoded frames, words or stack rows, native listings and constant pools.

The chunk report uses `luavibes.patterns.v1`. Native PC numbers in the report and source maps start at one. `first` and `last` bound the matched region, inclusive. `pc` identifies the instruction that consumes the matched operands. A Luau auxiliary word belongs to its owner. In `signature`, register numbers following `@` are offsets from the first input slot, so a pattern can match in a larger function. A report can include separate observations and decisions at the same PC.

The source map and verification JSON include applied decisions under `pattern_evidence`. `pattern_conflicts` records matched layouts with incompatible examples. A program with no evidence can still be reconstructed normally. The source text is generated by the normal expression and statement emitter. Probe sources are for explanation only.

## Profiles and limits

- Compiler configurations span the [supported wire formats](versions.md), including early stack programs, Lua 5.0, the pinned 5.1 through 5.5 patch releases, 32-bit numeric builds of Lua 5.1 through 5.5, both LNUM integer widths and single-precision LNUM32, LuaJIT FR1 and FR2, and Luau revisions 1 through 14 and experimental 100. Debug, stripped, optimization, coverage, and feedback variants are included where the compiler supports them.
- Lua 2.5 and 3.0 share a wire profile. Lua 3.2 text and native numbers have separate profiles supplied by 3.2.1 and 3.2.2. The original 3.2 compiler is excluded for the reason in the [version guide](versions.md). The compact Lua 5.4 preamble is modeled using unchanged 5.4 instructions. A standalone chunk cannot uniquely determine its CPU.
- Generated examples cover folding, instruction selection, allocation, call arity, short circuits, table initializers, branches, loops, captures and scope. Only a subset has active source rewrites. Experimental Luau 100 has observations only. Custom opcode tables and unprofiled numeric builds use the ordinary source recovery path.
- A complete program fingerprint excludes container offsets and external debug tables. It includes function topology, signatures, frame sizes, executable capture descriptors, instruction operands, typed constants, LuaJIT object pools and extended Luau records. Stack relocations are resolved before comparison. Embedded historical line instructions remain part of the program. Pools distinguish floating-point bit patterns, signed zero, integers, booleans and byte strings.
- Local rules use bounded instruction sequences and data flow. A binding decision requires the same register relationships as the calibration, single uses and no intervening join. The matcher distinguishes a temporary result from a saved local and checks whether a copied slot is the callee of a later call. Single-use closures immediately stored under a global name can become named function declarations. Dynamic table indexes retain the evaluation order of the base and key. Explicit debug lifetimes and mutable captures take precedence. A copied Luau binding can lose its wrapper only for a stable parameter or a single dominating initializer, without aliasing or writes through the capture.
- Code generation is many-to-one. No probe set proves the absence of other sources. Treat [structural verification](recovery.md) as a weaker check than an exact match. Both grades have limits.

## Rebuild and validate

Build the [reference toolchains](build.md) first. The generator works offline using verified local compiler receipts. The generated resources in `src/luavibes/patterns` ship in the wheel and source archive.

```sh
python tools/build_numeric.py --all --offline -j 6
python tools/runtime_engines.py lnum32-float
python tools/build_patterns.py --check -j 8
python tools/check_patterns.py --all --training -j 8
```

Omit `--check` on the generator to regenerate the three JSON files. Use `--directory` for a separate comparison build. `rules.json` is the small runtime index. `catalog.json` stores the compiler configurations, probe texts and references to deduplicated programs. `programs.json` holds the full native records and is read only for explicit catalog queries. The catalog pins both other files by SHA-256.

The validation tool separates the construction examples from independent source cases. It compares round trips with rules off and on using the same compiler and flags. It also compares output from a fixed set of local behavior programs. Only these trusted examples and their generated reconstructions go to a VM. The historical Luau inputs use the pinned 0.751 text runtime for behavioral checks. No firmware or user program is executed.
