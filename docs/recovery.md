# Source recovery and verification

LuaVibes supports symbol import, strict reconstruction, source maps and optional compiler comparisons. Normal analysis runs in Python. The CLI starts a compiler for `--verify`, `--verify-report` or `--verify-jit-history`. Each compiler receives a small text probe and the generated source. The CLI never sends the original dump, runs a reconstructed function or runs a firmware program.

## Try a complete example

From the checkout, build the trusted host compiler once. The two example chunks encode the same program for different byte orders. The unstripped reference provides candidate names and line numbers.

```sh
python tools/build_lua.py --arch x86_64 --version 5.5
luavibes tests/fixtures/chunks/ppc64-5.5-strip.luac \
  --symbols tests/fixtures/chunks/x86_64-5.5-debug.luac \
  --source-map recovered.map.json --verify-report check.json \
  -o recovered.lua
```

Inspect `check.json` before using the source. A `structural` result means the output compiled and passed the listed structural checks. Use `--strict --verify` if you require the executable fields to match exactly. Use `-d --json` on the original input to inspect a disputed instruction.

## Compiler evidence

The emitter checks the packaged [compiler patterns](patterns.md) by default. `--patterns --json` displays matching evidence and the examples behind it. `--no-patterns` disables those choices for a baseline. The ordinary correctness rules for grammar, captures, effects and result counts still apply in both modes.

A source map can include `compiler_profile`, `pattern_evidence` and `pattern_conflicts`. A decision records the original function and native PC range, a normalized operand signature, an action, and the identifiers of two compiler examples. A conflict records incompatible observations for the same layout. It cannot activate a rewrite. The verifier uses the matching rendering when restoring helper information from raw source text.

Lua 5.1 and LuaJIT can emit the same sequence of operations for a direct field write and a write through a temporary. For example, in `r.kind = value or "fallback"`, the compiler can add the field name to the constant pool before the fallback. A separate temporary can reverse those slots. LuaVibes checks the order of newly referenced constants before inlining the expression. LuaJIT uses its own object pool for this check. Reused constants can make the two forms indistinguishable.

A zero-distance jump after a register test can leave both paths evaluating the same table field. For example, the tested PUC-Lua compilers emit identical code for `{first = flag and nil or value, follow = 2}` and the form with `false` in place of `nil`. In this case LuaVibes uses `nil` and reports `falsy-alternative` in the diagnostics. The test and evaluation of `value` survive recompilation. The original choice of falsy operand cannot be recovered.

## Importing symbols

`--symbols PATH` accepts a matching unstripped dump, a JSON map or a directory of maps. It works with source recovery, `-d` and `--ssa-dump`. The original bytecode and its stripped status are preserved. Names may be sanitized, renamed to avoid collisions or replaced by temporaries.

- With a debug dump, LuaVibes compares every nested prototype in order. It checks the version, numeric and call layouts, instruction words, typed constants, parameter flags, stack size and capture descriptors. It also compares LuaJIT templates, child objects and FFI values. Pointer width and byte order may differ when these decoded fields agree.
- A JSON map binds to the SHA-256 of the original chunk, from its first signature byte to the end of its last record. The hash excludes container padding and a leading shebang. LuaVibes checks function paths, instruction counts, local scope boundaries, upvalue indices, capture consistency and line ranges. It never opens a path named inside the JSON document.
- A directory can contain `<sha256>.json` directly or in a `maps/` subdirectory. This supports the earlier private debug-reference maps. A missing entry fails a single-file request. In a batch the default is to recover unmatched inputs without additional symbols. Use `--strict` to require matches in the batch. Invalid or conflicting maps always fail the affected input.

Matching code can come from sources with different variable names. A digest identifies the input. It cannot authenticate an invented name or a plausible source location. Use references whose origin you trust. The map flags imported locations as `symbols`. When a function's retained definition range disagrees with the reference, the binary importer omits that function's line table. A JSON map offering conflicting lines is rejected.

Generate a portable JSON map from an independently verified pair with the Python API.

```python
from pathlib import Path
import json
from luavibes import apply_symbols, load, symbol_map

target = load("tests/fixtures/chunks/ppc64-5.5-strip.luac")
debug = load("tests/fixtures/chunks/x86_64-5.5-debug.luac")
data = symbol_map(target, debug)
path = Path(f"{target.sha256}.json")
path.write_text(json.dumps(data, indent=2), encoding="utf-8")
assisted = apply_symbols(target, path)
assert assisted.sha256 == target.sha256
```

The `luavibes.symbols.v1` format uses `stripped_sha256` and an array of `functions`. Each function has `path`, `instructions`, `target_definition_range`, `reference_definition_ranges`, `candidate_line_by_pc`, `locals` and `upvalues`. An unavailable line table is `null`. Names have a display value and a lossless `name_hex`. Local lifetimes use one-based `start_pc` and `end_pc_exclusive`. Upvalue indices begin at zero.

## Reading a source map

`--source-map FILE` writes `luavibes.source-map.v1` JSON. With the flag alone after the input, a file named `example.lua` gets `example.lua.map.json`. Without `-o` the default sidecar is next to the input. Use `--source-map -` with a single `-o FILE` to print the map. In a batch, an explicit map directory mirrors the output tree. LuaVibes stages paired source and map files together before replacing either result.

The array `lines` has one entry per physical output line, including annotations, nested function bodies and helper code. Index it by generated line number minus one. The map's `source_sha256` covers the UTF-8 output including the final newline written by the CLI. Check this hash again after editing the source.

| Field | Interpretation |
|---|---|
| `generated_line` | One-based line in the reconstructed source |
| `function` | Original prototype path, such as `main.0` |
| `kind` | Statement, annotation, delimiter, generated wrapper or prelude |
| `pc` | Anchor instruction, numbered from 1 within this function |
| `start_pc`, `end_pc` | Inclusive span associated with a folded statement or a control transfer |
| `offset` | Absolute, zero-based byte offset in the input supplied to LuaVibes |
| `source_line` | Source position from a retained or imported line table, or `null` |
| `line_origin` | `input`, `symbols` or `null` |
| `related_pcs` | Additional native locations such as a relocated LuaJIT return |

Long tables and argument lists can include additional `field` or `argument` rows. When an argument spans a short-circuit expression, follow its full instruction range to see the alternatives. For a nested call, that range can include the callee lookup, individual argument loads and the call itself. A table field can start at the instruction loading its key. Each inline closure keeps its own child map. A `guard` row represents generated control flow, so it carries no native PC. A table allocated before a short-circuit argument can be emitted later at its list fill. In that case `related_pcs` records the earlier allocation.

On a wrapped comparison, the operand range includes the comparison and its paired jump. A callback created before its table can have a separate declaration. When the callback has one use as a field value, its declaration can point to the later store in `related_pcs`. Inline callbacks can carry this link on the field itself. Lua 5.1 inline capture descriptors belong to their closure. An immediately preceding LuaJIT `UCLO` can share the return or tail call's span. A generated `while true` header has no instruction anchor unless the dump has a corresponding loop marker. Follow the first body line for the initial call or assignment.

A long concatenation may continue on `operand` rows. A `continuation` row can hold an operation following a callback or a table, such as a parent method call after a closing delimiter. These rows use the enclosing function's PCs. For a lookup after a wrapped table, the closing line starts at the operation following the constructor. An empty table allocated before its siblings can link its field to the separate store with `related_pcs`. If the key needs a separate constant load, the field includes that instruction too. A LuaJIT table row can include both the template instruction and a later field write. Loop headers can refer to native `LOOP` markers, and a closing line can list multiple live back edges through `related_pcs`.

When a table argument wraps across several lines, the opening brace can point to `NEWTABLE`, `TNEW` or `TDUP`. The span still covers the constructor. A callback on its own field line points to `CLOSURE` or `FNEW`.

A statement can combine multiple operations. The anchor and span aid navigation. They do not assign each output token to a unique instruction. Purely generated lines have no instruction offset. LuaJIT maps refer to the native dump, including when a single native instruction expanded into several internal operations.

To look up line 4 in an error report, check the file hash first.

```python
import hashlib
import json
from pathlib import Path

doc = json.loads(Path("recovered.map.json").read_text(encoding="utf-8"))
assert hashlib.sha256(Path("recovered.lua").read_bytes()).hexdigest() == doc["source_sha256"]
print(doc["lines"][4 - 1])
```

## Interpreting recovered locals

An apparent temporary can preserve the order of a table write. For example, the Lua 5.4 compiler can evaluate `obj.key` before reading the captured table in `t[obj.key] = value`. A metatable lookup could rebind `t`. LuaVibes checks the native key lookup, table read and store together before combining them. If the original saved a separate receiver, the recovered code may need that local too.

The same ordering matters in `rows[#rows + 1] = value`. Either the length operation or the addition can trigger a metamethod that changes the captured `rows` binding. LuaVibes checks where the VM reads the receiver and the stored value. It keeps a saved receiver when a later call can replace it.

Some Lua 5.1 compilers supply an implicit `arg` table for a variadic function. Its slot follows the fixed parameters. When the function flags identify the table and the name is available, LuaVibes keeps that slot even in a stripped function. Introducing an extra local would shift later closure captures.

In a Lua 5.1 loop, a close before the backward jump can end a captured local's lifetime on every iteration. LuaVibes checks which declaration reaches the closure and where it appears in the rebuilt loop. If the evidence cannot establish a separate local for each iteration, the output can use a helper table to keep callbacks from different iterations independent.

For example, the binding captured in `for _, item in ipairs(rows) do save(function() return item end) end` can reuse the slot of an earlier temporary. LuaVibes gives the loop variable a separate name when its value comes from the iterator, stays in the loop and reaches every capture unchanged. A `break` can close that variable on the way out. Consecutive closes can also mark a nested `do` block inside the loop.

An initial Boolean can still reach a closure even when another arm overwrites it before the first closure in the listing. LuaVibes checks both arms and keeps the declaration in their shared scope. For LuaJIT, it checks a trailing `elseif` or `else` arm against the original close before replacing a helper table with a local.

A recursive local and its sibling readers can also share a single closed binding. LuaVibes checks that every reader sees the closure's own destination in the same nonrepeating block. If folding prevents the declaration from landing at the original scope boundary, reconstruction retries with a shared cell.

A short-circuit expression can also supply an operand to an arithmetic expression, as in `result = (enabled and f(1) or f(2)) + 3`. The emitter checks the operation immediately before the store and the uses of the temporary before merging the expressions. A local that must survive a later read or capture stays separate.

For a concatenated field value, the same table name can occur on both sides of a write. The receiver may have been saved before a call that changes the global binding. LuaVibes can rejoin a conditional operand inside the concatenation while keeping that earlier receiver separate.

LuaJIT can reuse a temporary after assigning a new table to a lower register. Conversely, two consecutive closure stores can show that the first receiver still occupies a local slot. The emitter checks which register the next closure uses and which table receives it before deciding whether to keep a local.

LuaJIT can send two jumps to the same loop exit even if the source had a single `break` after an `if` statement. When the first jump keeps more locals live than the final jump, LuaVibes can recover a shared `break`. A jump that closes a captured variable needs separate handling.

A single LuaJIT loop can also have several jumps back to its header. The compiler can send a branch straight there and leave the final jump unreachable. LuaVibes checks the native loop marker and the stack level of each jump before combining the branches. The disassembly retains every original jump.

In a Lua 5.1 return expression such as `return f(x) or (ready and g(x)) or (enabled and h(x))`, a successful test can return an operand directly. Other paths can load a Boolean into the same slot. LuaVibes uses those exits to recover the order of the calls and preserve the distinction between nil and false.

Lua treats `_` as an ordinary variable. If a debug table identifies several unused results of the same call or vararg assignment as `_`, LuaVibes can preserve their spelling. When one of those values is read, written or captured, separate names protect the binding. A missing result still occupies its original position.

One register can hold several locals at different times. The decompiler can give a captured value its own local if all paths preserve that binding. In a `for` loop, the loop header and closing instructions can show that each iteration has its own binding. Two callbacks created in the same iteration can then share changes to that local while callbacks from earlier iterations retain their own values.

Lua 5.4 and 5.5 may reuse a temporary register for a named local captured by a later closure. When debug ranges identify the new declaration, LuaVibes can close the temporary in a short `do` block. It checks that initialization overwrites the slot before reading it and that the old bindings have no surviving uses or shared cells. This keeps later captures in the original slots.

When a loop or a wide call reuses a closed slot and the binding is uncertain, the output may use a wrapper and an indexed cell to preserve the capture. Those extra functions count toward the structural comparison.

### Skipped code

After an unconditional jump or return, a compiler can retain a block that the program cannot enter. LuaVibes keeps its expressions, local bindings and nested functions available for inspection. A line with `kind` set to `unreachable` anchors the comment to the first retained instruction in the block. An orphaned Boolean load with no reader can belong to a compiler-generated test. Use the native listing to see every word, including those that have no independent source line.

Restoring a skipped declaration must preserve the lifetime of live locals on either side. This matters when a closure can still access a slot, a weak table can lose its last strong reference or a jump closes a resource. A Lua 5.5 transfer can cover both the `CLOSE` and its following `JMP` in the source map.

In LuaJIT, the order of objects in the constant pool can show that a child table was created before the compiler recorded its field name. LuaVibes can keep that child in a short-lived `field_value` local before assigning it to its parent. A later closure may reuse the parent's register. The earlier table must be out of use before the capture, and no open capture may reach the assignment.

### Multiple results and later captures

An assignment such as `x.a, x.b = x:build()` can compile to one call followed by two field stores in reverse order. A later closure may capture either the receiver or a register that formerly held a call result. LuaVibes checks when the register can first become visible to a closure, including paths through a loop back edge. If the earlier results have no other uses and the field addresses are stable, one assignment lets the next call reuse those registers. An active capture or a later use of a result can require separate locals.

For Lua 5.1, the order in which the compiler first encounters upvalues can identify a parallel assignment such as `a, b = adapt(x), adapt(y or 1)`. The compiler sees both destinations before the callee, computes the two results and then writes them in reverse order. LuaVibes checks that both result slots are private. This matters when the second call can still read the old value of `a`.

## Nested LuaJIT records

Some LuaJIT 2.0 writers omit the temporary keys reserved for computed fields. In a returned table, one register may hold a child only until the next store puts it in its parent. LuaVibes checks the lifetime of each child and when the compiler added the keys and tables to its constant pool. A new field name that precedes its child in the pool can indicate a later assignment.

This distinction also matters when a LuaJIT field has a conditional value. In `{count = item and item.size, text = describe(item)}`, both expressions can use the same temporary slot. The stores to the fresh table are consecutive uses of that table even when the first expression branches. LuaVibes checks that the branches rejoin before the store, that the table stays private and that the pool entries support the constructor. It keeps both evaluations of a repeated field name. A callback that has already received the table can observe later writes, so those writes stay separate.

LuaJIT can fill several registers with nil in one instruction. For `row.left, row.right = nil`, the two stores run from right to left. A following call that reuses the same registers gives evidence that the nils were temporary. This matters when the first write invokes `__newindex` and changes a captured receiver or key. A computed index is still evaluated before the writes.

When Lua 5.1 compiles `counts[k] = (counts[k] or 0) + 1`, the addition can overwrite the register that held the short-circuit result. LuaVibes checks that the addition is the only reader of that result before combining the expression. If a later operation uses the old count, the saved value needs its own binding.

A jump to `LOADBOOL` and a jump directly to `RETURN` can have different results. In `return ok and not not (a and b)`, a nil `ok` can reach the return unchanged. When the second expression runs, its result is always a Boolean. LuaVibes follows each jump to place the conversion around the appropriate subexpression.

In Lua 5.1, a return can leave an unreachable `CLOSE` and one or more jumps behind it. The close can still show where the compiler ended a local's scope. LuaVibes checks that every path to the return passes through the proposed declaration, and that the generated block ends at the recorded close. A jump can also be evidence of an empty `else`. If two nested guards could have emitted the same single jump, LuaVibes attaches the empty arm to the innermost matching guard.

Two LuaJIT 2.0 writers can produce the same empty template from different source. One writer can omit the reservations for a table's function fields. Another can store a closure from a local into a completed table. When the object order supports both forms, LuaVibes can use one local for successive closures. This preserves the order in which the compiler records each closure and its field name.

When the dump retains the reserved keys, LuaVibes can try several positions for literal fields and compare the resulting hash layout with the serialized one. The search is bounded and keeps the computed values in evaluation order. Several source spellings can still produce identical bytecode. Use `--jit-live-tables` when the order observed by a running program matters. Compiling source directly and loading a dump can give different iteration orders.

## Sparse LuaJIT lists

LuaJIT can trim trailing empty slots when it writes a literal table to a dump. For recovered lists with a conditional element, LuaVibes can keep the fields after the last saved constant as indexed writes. For example, `{flag and "L" or "R", "middle", [3] = a, [4] = b, [5] = c}` keeps the original stores while avoiding extra array space before those writes. If `b` is nil, that space can change which border the length operator finds. The compiler can emit the same bytecode for both spellings.

Consider `{first, nil, nil, tail()}`. LuaJIT can omit the trailing nils from its serialized template while recording the first result index in `TSETM`. The parser may allocate a larger array when it compiles those same fields from source. This can change which valid border the length operator finds on a sparse table. A bytecode comparison alone cannot detect that difference.

LuaVibes reports `jit-open-holes` when it can prove an empty serialized template, one dynamic store to index 1, a gap of 1 to 2,046 nil slots, and an open final call or vararg expression. By default it restores the explicit nil fields for recompilation. To run the result directly, choose the alternate layout.

```sh
luavibes --jit-live-tables script.luac -o recovered.lua
luavibes --jit-live-tables --html script.luac -o inspection.html
```

For these open lists the alternate output uses two local helpers. They return no values when the producer returns none. Otherwise they prepend the required nil slots to the full result tuple, allowing a single bulk write. They split very wide tuples into smaller ranges to stay within LuaJIT's `unpack` limit. The helpers need the standard `select` and `unpack` at chunk entry, so `--strict` declines that output. Recompilation can receive a structural grade. Multiple dynamic prefix stores, additional keyed fields and larger gaps do not use this transformation. The option is also available as `jit_live_tables=True` in `decompile`, `reconstruct` and `explorer`.

For a closed numeric template, a leading `[0] = nil` can keep the compiler from reserving positive slots that the dump discarded. For a supported constant record, `--jit-live-tables` also targets the [reader's key iteration order](dialects.md#historical-luajit-writers). These two transformations require no runtime helpers.

The `jit-record-tail` diagnostic covers mixed LuaJIT 2.0 records such as `{g=f(), y=false, i=2, tail()}`. The ordinary output keeps the open result list. With `--jit-live-tables`, LuaVibes first restores the serialized fields and runtime stores. An earlier named write can already have enlarged the array. When the tail returns no values or fits in that space, the helper keeps the existing table. Otherwise it reproduces the array growth and reinserts the live fields in traversal order. The generated repeated assignments to index 1 reserve the original hash width. This matters even when the initial contents agree, since later writes can expose a different array border.

The open record helper uses the standard `select` and `next` captured at chunk entry. LuaVibes reports these dependencies and strict mode rejects the helper. It limits the transformation to known hash sizes of at most 64 slots and at most 32 preceding list positions. If a nil runtime value can determine whether a resize occurs, LuaVibes can leave the layout unresolved. Neither iteration order nor a particular border of a sparse array is portable across Lua runtimes.

## Strict mode and errors

`--strict` refuses reconstructions with known semantic risks. These include unbound top-level upvalues, anomalous legacy iterator slots, incomplete symbol line tables and helpers that require a standard global at chunk entry. An ordinary stripped input can still be reconstructed with generated names. Missing debug metadata alone is informational. Unknown opcodes and invalid references remain errors in ordinary mode.

The last call in a table constructor can return zero, one or many values, including `nil`. For example, `{ok = a == b, "first", tail()}` keeps every result of `tail()`. Lua 5.1 uses `SETLIST` to write the list. LuaJIT uses `TSETM` for the expanding tail, with an offset that also accounts for missing `nil` slots.

When a branch or nested call separates the fields of a private table, LuaVibes can save a value at its original evaluation point. For example, `local field_value = read()` before a call to `update()` preserves what `read()` observed. A later constructor can then use `{before = field_value, result, tail()}`. The generated local name carries no evidence about the original source name. Source maps associate the saved expression with its producer and the final constructor with its list fill.

LuaVibes keeps the append helper when it cannot establish evaluation order or ownership. A computed key, a repeated field or an index that overlaps the result list can prevent recovery. The helper depends on the standard `select` function and writes each entry separately. On a sparse table this can change the boundary reported by `#t`. Strict source emission declines these cases.

Some older Lua compilers leave excess generic-for expressions active during the first local declaration. On Lua 5.2, compatible debug records let LuaVibes restore the control expressions and initializer group together. The observed result of some stripped programs can depend on the original runtime's garbage-collection timing. Strict mode declines that identifiable pattern. Keep the original dump and its disassembly whenever a result depends on host state.

Line numbers, local names, error messages and stack traces may change. If an application reads error strings as program data, compare that text explicitly in a trusted test. A source map cannot recreate deleted debug records.

## Selected functions and suggestions

`--function main.0` preserves all child bodies needed by that function. An exported function with upvalues takes the values through a separate factory. The source map retains the original path and offset. The verifier checks the recompiled child inside that factory. A match says nothing about the original captured values. `--infer-names` can annotate an unnamed slot with a candidate derived from local def-use evidence. LuaVibes checks which definitions still have visible bindings after expression folding. It withholds suggestions when the evidence disappeared or the same name would label unrelated definitions. In the source map, `inferred_names` is separate from imported debug metadata. See [function selection and inspection](inspection.md).

### Preserving capture slots

The compact export gives each external binding a parameter. A closure that captured the third local in its parent may therefore read the first parameter after export. Both can supply the same value, but their compiled capture descriptors differ.

Use `--capture-layout` to recreate the immediate parent of a selected Lua 5.2 through 5.5 or LuaJIT closure. For example, compile this source and select `main.0`.

```lua
local first, middle, last = ...
return function(value) return last, first, value end
```

```sh
luavibes example.luac --function main.0 --capture-layout --verify \
  --source-map selected.json -o selected.lua
```

The exported chunk returns a factory. Calling `factory("last", "first")` supplies the two upvalues in descriptor order. The result is the selected function. Calling it with `7` returns `"last", "first", 7`. No argument is needed for the unused middle slot. A new factory call creates independent bindings. Closures created by a single invocation can still share a cell.

The extra declarations and the inner function rebuild local and inherited slots. The source map marks these lines as generated wrapper code. LuaJIT can encode a mutable binding even when the selected child only reads it. The factory initializes that binding with a separate assignment. Lua 5.4 and 5.5 can also record a constant binding.

Use `result = reconstruct(chunk, function="main.0", capture_layout=True)` and pass `result` to `verify(chunk, result)` in Python. Keep the `Reconstruction` object so the verifier can locate the selected body. The comparison covers that body and its descendants. The factory and the generated parent are outside the bytecode comparison. [Runtime comparison](runtime.md#choosing-the-code-and-interpreter) checks the effect of supplying specific values through the factory.

This option requires at least one captured value. LuaVibes declines duplicate parent slots, unsupported descriptors such as to-be-closed bindings, and layouts that exceed the generated parent's or factory's limits. Frames allow up to 200 locals. The LuaJIT parent can import up to 60 values. The option cannot recover the original runtime values.

The `--luau --dec` source backend uses the original dump's PC positions and matches the language revision for compiler checks. It can introduce aliases for `table.pack` and `table.unpack` to preserve open results across a delayed function lookup. When several Luau creation sites reference the same captured closure constant, a generated factory can use `rawequal` to compare snapshots. The first instance is cached. A different capture produces a new instance. The standard-helper warning and strict refusal apply. For a Luau comparison, an unused numeric initializer may disappear if it has no data-flow use, capture or other live reference. This is recorded as `unused_number_loads`. The exact grade still requires native field equality. See [versions and limits](versions.md).

## Compiler selection

Use `--compiler PATH` for a trusted, matching `luac`, `luau-compile` or LuaJIT executable. Do not point this option at a program from an untrusted input tree. In a Linux checkout the default is a native build whose hash matches its build record. For an installed wheel set `LUAVIBES_COMPILER_ROOT` to a trusted extracted project directory containing `artifacts/` for Lua 5.1 through 5.5. Optional builds use `.cache/numeric/` for matched 32-bit number layouts, `.cache/dialects/` for LuaJIT and LNUM, `.cache/legacy/` for Lua 2.4 through 5.0, and `.cache/luau/` for Luau. An explicitly configured root must contain the selected compiler and record. Without a configured root or checkout build, LuaVibes searches absolute entries in `PATH` for a versioned or generic compiler. If a compiler produces a valid probe with an incompatible ABI, LuaVibes checks the next distinct command name before giving up. Explicit selections and pinned builds stay authoritative. The portable wheel itself contains no Lua tools.

The probe checks the Lua version, integer and number representation, and LuaJIT call frame. The chunk header generally identifies a minor release. If patch-level behavior matters, select the exact patch release yourself. A compact Lua 5.4 header can be checked with a stock 5.4 writer. LNUM32 and LNUM64 need their matching builds. LuaJIT needs the corresponding dump revision and FR1 or FR2 call layout. See [dialect builds](dialects.md).

Each invocation uses a temporary working directory and a minimal environment. The default timeout is 10 seconds per invocation. `--verify-timeout SECONDS` accepts a positive value up to 600. On Linux with `/usr/bin/prlimit`, CPU time, address space, output file size and core dumps are also bounded. The compiler inherits any stricter soft or hard limits. If a parent process sets a tighter budget, the compiler may stop before the requested timeout or output size. The executable itself must be trusted.

### Comparing several LuaJIT writers

`--verify-jit-history` enables verification. For LuaJIT 2.0 and 2.1 the CLI compiles the same recovered text with the default compiler and each installed [historical reference](dialects.md#historical-luajit-writers) for the input's call frame. A single writer must reproduce the complete executable tree for an exact grade. Partial matches across different writers never combine. Other Lua versions use their ordinary verification path. Choose either this option or an explicit `--compiler`.

```python
from luavibes import load, reconstruct, verify

original = load("tests/fixtures/dialects/luajit-fr1-debug.luac")
source = reconstruct(original)
result = verify(original, source, jit_history=True)
print(result.status)
for writer in result.details["jit_history"]["writers"]:
    print(writer["profile"], writer["status"])
```

The first entry in `details.jit_history.writers` is the default result. Later entries include the pinned source revision and archive digest, along with the executable digest for verified builds. `details.jit_history.selected` identifies the writer behind the reported grade. An unavailable reference leaves the other results intact. Only an exact result can replace the default grade. A match identifies a compatible compiler for this source, without proving which one built the input.

## Comparison results

`--verify` prints a short result on standard error. `--verify-report FILE` enables verification and saves the JSON receipt. `--verify --json` prints receipts on standard output, suppressing source on that stream. Add `-o FILE` or `-o DIR` to keep the source separately. A batch report is an array. Failed checks return a nonzero exit code, leave existing source and map files intact, and allow other batch items to continue.

| Result | Meaning |
|---|---|
| `exact` | The decoded executable fields match throughout the tree, independently of debug data and file layout. |
| `structural` | Recompiled source passed the structural comparison. The receipt lists fields that differ. Strict verification refuses this outcome. |
| `mismatch` | The function shape, checked values, return arity, calls or arithmetic inventory did not pass. |
| `refused` | Strict reconstruction or strict verification declined the output. |
| `unavailable`, `incompatible` | The compiler is missing, fails its build check or has a different profile. |
| `timeout`, `compiler-stopped`, `compiler-error` | The compiler timed out, stopped or reported a failure. When available, `details.origin` connects the diagnostic to a generated line. |
| `invalid-source`, `invalid-output`, `failed`, `output-error` | Input to the compiler was unsuitable, the compiler did not return a valid dump, recovery failed or the output could not be written. |

The structural comparison checks callable signatures, helper counts, referenced literal values, selected comparison operands, arithmetic operator counts and call-site lower bounds. It accounts for iterator calls, reachable empty returns and fixed prefixes preceding open results. When aligned functions have the same number of ordinary calls, the verifier compares argument widths, fixed groups of multiple results and the first expanding position of open table lists. A mismatch can flag `fixed_result_conflict` or `open_list_conflict`. LuaVibes relates groups to input widths and checks directly visible names on calls with no arguments. These checks use counts so independent statements can move. The verifier recognizes a wide-result table unpack by checking sequential reads from the first slot and stopping at changes to the packed table. Luau can put a method or builtin lookup between a producer and its call. The verifier follows that sequence when counting fixed arguments before the open tail. Luau checks include initialized table fields and extended literals. LuaVibes tracks changed child indices for its own generated helper functions. A compiler may legitimately remove a constant in a test or replace a pair of boolean assignments with double negation. Checks on sets of literals or counts cannot catch every change of order, control flow, table layout or side effect. Neither status proves runtime equivalence.

For a LuaJIT table with sparse numeric keys, repeated compilation of identical source can produce different array and hash storage layouts. Inspect the template entries and instructions in both listings. A layout difference can affect iteration order or a sparse table's length, even if all the entries agree. The exact comparison keeps that distinction.

When the instructions and object slots align, the verification receipt can include `details.jit_table_layout`. It counts templates with reordered hash entries (`hash-order`), different array storage (`array-hash-storage`) or changed nil-valued hash slots (`nil-reservations`). These counts require matching non-nil entries and preserve the types of their values. They explain a difference without changing the verification grade. See [LuaJIT template recovery](dialects.md) for the limits of the allocation evidence.

```python
from luavibes import load, reconstruct, verify

chunk = load("tests/fixtures/chunks/ppc64-5.5-strip.luac")
result = reconstruct(chunk, annotate=True)
print(result.diagnostics)
print(result.source_map["lines"][0])
check = verify(chunk, result, compiler="artifacts/x86_64/5.5/luac")
print(check.as_dict())
```

Verify only trusted generated tests by running them. Keep analysis of external firmware static.
