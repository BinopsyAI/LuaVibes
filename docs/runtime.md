# Comparing runtime behavior

Use `tools/check_runtime.py` when you have permission to run a Lua dump and want to compare it with the source that LuaVibes recovered. Run this tool from a trusted source checkout. It starts a disposable Linux guest for each batch. The installed `luavibes` command and its `--verify` option remain static.

A successful test means the recorded observations agreed on the supplied inputs. It cannot prove equivalence on inputs or in environments that were never tested. Keep the [compiler comparison](recovery.md#comparison-results) alongside the runtime result. Two functions can return the same values with different instruction sequences.

## First run

Use an unprivileged account on Linux x86-64 with access to KVM. Install `qemu-system-x86_64` with its system firmware and sandbox support, `prlimit`, GNU Make, `patch` and GNU binutils. Use the [Python setup](build.md#set-up-a-checkout) from the build guide. No cross-architecture Python build is necessary.

The following commands prepare a guest and a Lua 5.4 interpreter. Only `prepare --fetch` may download missing inputs. Omit `--fetch` to require the pinned inputs to be cached. Setup verifies downloads before use.

```sh
python tools/check_runtime.py prepare --fetch lua54
python tools/check_runtime.py self-test lua54
```

Try a small program you can check by hand. It returns one result on one branch and three on the other.

```sh
mkdir -p artifacts/demo
cat > artifacts/demo/choose.lua <<'LUA'
return function(flag, value)
  if flag then return value, nil, false end
  return nil
end
LUA
artifacts/x86_64/5.4/luac -s -o artifacts/demo/choose.luac artifacts/demo/choose.lua
printf '%s\n' '[[true, 7], [false, 7], [0, null]]' > artifacts/demo/inputs.json
python tools/check_runtime.py run artifacts/demo/choose.luac \
  --function main.0 --inputs artifacts/demo/inputs.json --line-events
```

In Lua, zero is truthy. Expect return counts of 3, 1 and 3. The JSON includes the number of returned values and a digest of the observed results on each side. Keep reports private when the inputs are private.

## Choosing the code and interpreter

`--function main.0` selects the first nested function. Use `luavibes --functions` to find additional paths. The extractor copies the selected prototype and children from the original dump, strips debug metadata, reparses the new dump and compares its executable fields. Lua 5.1 needs synthetic upvalue names for the guest to initialize a captured function. The guest calls the selected function directly. It does not initialize the parent module.

Use `--module` instead of `--function` only if you intend to run top-level code. The tool compares the original root with the entire recovered program. Module initialization can return a table of callbacks. Comparing table shapes cannot establish what those callbacks do. Select individual children for further tests.

For an exported Lua 5.2 through 5.5 or LuaJIT child with upvalues, add `--capture-layout` to `run` to test the [generated lexical parent](recovery.md#preserving-capture-slots). Keep the same `captures` array and descriptor order as the compact export. The original side receives the supplied values directly. The source side constructs the closure through the factory. The JSON result identifies the layout, and `--line-events` uses its source map. You can include `--dump-replay` to compare the serialized factory as well.

Choose the matching names when running `prepare`. The runner selects the interpreter from the chunk header. It rejects unsupported layouts.

| Dump | Interpreter |
|---|---|
| Little-endian stock Lua 5.1–5.5 with native 64-bit host layout | `lua51`, `lua52`, `lua53`, `lua54`, `lua55` |
| Stock Lua 5.1 with four-byte string sizes | `lua51-st32` |
| OpenWrt Lua 5.1 with LNUM integers and double precision | `lnum32`, `lnum64` |
| OpenWrt Lua 5.1 with 32-bit integers and single precision | `lnum32-float` |
| Compact Lua 5.4 with the known short ABI marker | `lua54` after restoring the header test numbers |
| Stock LuaJIT 2.0 | `luajit-v2.0` |
| Stock LuaJIT 2.1, one-slot or two-slot call frames | `luajit-fr1`, `luajit-v2.1` respectively |

The guest uses x86-64 interpreters. Matching the bytecode layout does not recreate a device CPU, its firmware libraries or its hardware. Big-endian dumps, pre-5.1 Lua, Luau and LuaJIT vendor opcodes or FFI-marked dumps are outside this runner's scope.

## Suggesting test inputs

Use `suggest` to prepare a JSON input file from a supported dump. This step runs locally without a guest, interpreter or compiler. It checks the selection, JSON syntax and packet sizes without running the Lua code.

```sh
python tools/check_runtime.py suggest artifacts/demo/choose.luac \
  --function main.0 --count 4 > artifacts/demo/suggested.json
cat artifacts/demo/suggested.json
```

For the example above, the first argument controls a branch. The suggestions try `true`, `false`, `null` and `0`. After reviewing the inputs, compare both versions with the guest prepared earlier.

```sh
python tools/check_runtime.py run artifacts/demo/choose.luac \
  --function main.0 --inputs artifacts/demo/suggested.json --line-events
```

Select a nested function with `--function` or the top level with `--module`. To exercise the returned closure from the example, use `--module --invoke-return`. This option requires a single directly returned closure. It builds an explicit `invoke` entry and follows the values captured by the child. For tables of callbacks, choose a path yourself using [the invocation format](#calling-returned-and-registered-closures).

The planner follows register uses, including field reads, calls, comparisons and some assignments. It generates small tables, synthetic callbacks and finite iterators. `--count` limits the number of distinct suggestions to between 1 and 16 and defaults to 4. Short field names and numeric keys can appear in the JSON, so keep private inputs local. The planner does not supply external modules or enable global substitutes.

Treat each row as a hypothesis. Branches can impose conflicting types, loops can change the meaning of a value, and synthetic callbacks cannot infer arbitrary side effects. Add boundary values and explicit dependencies where appropriate. Only the separate `run` command compares observations.

## Supplying inputs

The input file is a JSON array of 1 to 4,096 test vectors. A vector can be an array of positional arguments or an object with `args`, optional `captures` and optional `calls`. Use explicit `null` for Lua `nil`, including trailing positions. Use finite input numbers with magnitude at most 2⁵³. The selected interpreter determines how it represents those numbers. Nested JSON arrays become one-based tables. Object keys are strings. Use `{"$bytes":"610062"}` for the byte string containing a zero between `a` and `b`.

The chunk and JSON files each have a 16 MiB limit. A vector allows 64 arguments, 255 captures, 8,192 bytes per string and 256 entries per input table. The encoded program and arguments must fit in 1 MiB per side. The paired plan can use 64 MiB before replay. Split a larger plan across files. The runner sizes each batch so even full 256 KiB replies plus framing fit its output budget.

To specify sparse keys, mixed types or an exact assignment order, use `{"$table":[[key,value],...]}`. Each key must be an integer, Boolean, string, `$bytes` value or `$ref` to a table already entered in this vector. Duplicate encoded keys are rejected. If two distinct keys round to the same number on the selected interpreter, the vector is unsupported. Assignment order does not determine the traversal order of `pairs`. This also lets you represent a table that contains a literal member named `$input`.

The observer records the length of each plain table alongside its entries. A sparse table with keys 2 and 3 can have a length of 0 or 3, even when the entries never change. If a replay varies, try the same arguments with a function that leaves them untouched. A second control can fill the missing index with a non-nil value such as `false`. Keep those controls separate from the original result. An unstable input remains inconclusive.

For an unstable vector, `variation` reports the distinct replies on each side, how many replies occurred on both sides, and how many individual rounds produced identical replies. The `table_lengths_only` flag is true when all calls succeeded and the only differences were recorded table lengths. These counts describe the observed sample. They do not change the grade or the original digests.

Formatting a Lua value can embed a different object address in a string on every run. When all replies succeed and differ only in text such as `table: 0x12345678`, `variation.object_address_text_only` reports the number of occurrences and distinct tokens per reply. It checks repeated references, including strings in recorded callback arguments. A literal string can also have that format. The result stays inconclusive, and the report keeps the original digests without displaying the addresses.

Use `{"$ref":1}` to pass the same table again. Tables are numbered from 1 in depth-first order as the runner reads arguments, then captures. An ordinary array, an ordinary object or a `$table` value gets its number before its children. A callback's return list does not count as a table, but tables inside it do. References cannot point forward or into another vector.

In this example the two arguments are the same table. Its `self` field points back to it. Numeric key `1` and Boolean key `true` have different values.

```json
[
  {
    "args": [
      {"$table": [[1, "first"], [true, "yes"], [4, "fourth"], ["self", {"$ref": 1}]]},
      {"$ref": 1}
    ]
  }
]
```

The guest can also track a table used as a key. For example, `[{}, {"$table": [[{"$ref": 1}, "seen"]]}]` passes a table and a map keyed by that same table. A callback can observe mutations to the key's contents. The driver checks those contents when it records the call, even if the program later undoes the mutation. Keys tied to synthetic objects, input callbacks and the restricted environment retain their assigned identities. If the encoder encounters a fresh, unrecognized key object in an observed table or a recorded write, it reports an unsupported result.

For a function with one captured value, the following input calls it twice in the same Lua state. A separate process starts each new vector and each side of the comparison.

```json
[
  {"args": [3], "captures": [10], "calls": 2},
  {"args": [0], "captures": [false], "calls": 1}
]
```

Supply exactly one synthetic value per external upvalue, in the dump's slot order. The runner installs these on the original function and passes the same inputs to the recovered factory. It handles the wide capture table automatically. `calls` is between 1 and 4. Repeated calls share argument objects and closure state. A module takes one call with no explicit captures.

For inputs that represent callbacks, use `{"$input":"return-first"}`, `return-nil`, `return-false`, `return-true`, `return-one` or `return-multiple` in that object. The last form returns the first argument, a nil and the argument count. Each callback records its arguments and order. `{"$input":"environment"}` supplies the restricted test environment, for example to a captured `_ENV`.

Use `{"$returns":[7,null,false]}` to supply a callback with an exact result tuple. An empty array means zero results. An array containing a single `null` means one nil result. A callback may have up to 64 fixed results. Returned tables retain their identity across calls. These are data fixtures and cannot contain Lua source.

Use `{"$sequence":[[1,"first"],[2,"second"],[null]]}` for a callback that advances on each call. This example supplies two iterator rows and then stops. A sequence accepts 1 to 64 steps, each containing up to 64 results. An empty step returns zero results. Every call after the last step returns one nil. The position persists across repeated calls in the same vector and resets for each independent replay. Table references can point back to tables from earlier steps.

The event log is shared across a vector's calls. Fixed-result callbacks stop recording at 64 events. Sequences and dependency recorders use a 256-event limit, which leaves room for a terminating call after 64 steps. Reaching the event limit leaves the comparison unsupported with reason `observation-limit` unless the completed calls already demonstrate a mismatch.

The following input supplies a function that returns a table and a trailing nil. The second argument is a distinct recording object. Accessing a missing field on the object creates another recording object. Repeated lookups return the same field until it is assigned a different value. Calls return nil unless you select a different result with `--substitutes`.

```json
[
  {"args": [{"$returns": [{"n": 2}, null]}, {"$input": "object"}], "calls": 2}
]
```

By default the test environment blocks external lookups. `--libraries` exposes selected computational primitives and string, table, math and bit operations. `--substitutes` explicitly models unknown dependencies with inert recorders. Imports return synthetic objects. For calls on these objects choose `nil`, `false`, `true`, `zero`, `one`, `empty-string`, `empty-table`, `object` or `iterator`. Each `empty-table` result is a fresh plain table. The `iterator` policy supplies an iterator, a fresh state table and nil control. Each iterator yields `1, "item"` once, then nil.

The runner records lookups, writes and calls. It never resolves vendor packages. Treat these results as evidence about the simulated interaction only. Two matching closure shapes remain inconclusive. A different visible field, a different result type or a one-sided error can still disprove agreement. File access, OS commands and dynamic loading stay unavailable to the test program.

### Globals created by the program

Use `--allow-global-writes` to let a program assign globals in its private guest environment. Each side starts with a fresh environment for each input and round. A program can read back its own assignments, including an explicit nil, across repeated calls on that input. Assignments are logged in order, and later mutations of a published table remain observable. Unresolved names stay blocked unless you explicitly choose a substitute policy. Restricted names and host state remain inaccessible.

For finer control, set `"allow_global_writes": true` on individual vectors. The command-line flag enables the option for all vectors. An enabled vector carries the same field in the results. This setting supplies no synthetic globals or imports.

The observer retains plain tables visible at the time of a global assignment, including nested tables. A later update to one of those tables remains visible even if the program has cleared the global or removed the field. Snapshot size and graph limits still apply. The 8,192-byte string limit applies to each input or output string before the event is encoded.

For example, a module that defines `function double(x) return x * 2 end` publishes the name and function as the first event. To check the function itself, call the second argument of that event.

```json
[{"args":[],"allow_global_writes":true,"invoke":[{"event":1,"argument":2,"args":[6]}]}]
```

Without an invocation, an exported closure provides only partial evidence. A matching result requires every observed closure to be exercised.

### Typed dependency fixtures

The `missing` substitute policy returns nil for an unknown global or a missing field of an imported recorder. The existing `nil` policy still supplies a recorder and returns nil **when called**. Choose `missing` to exercise fallback paths such as `if optional then ... end`.

With an explicit `--substitutes` policy, a vector can supply typed values for individual `globals` and `modules`. For example, run the following module with `--module --substitutes missing`.

```lua
local catalog = require("catalog")
local quantity, unit = catalog.lookup(selection)
return quantity, unit, optional
```

```json
[
  {
    "args": [],
    "globals": {"selection": 7},
    "modules": {"catalog": {"lookup": {"$returns": [4, "boxes"]}}}
  }
]
```

This vector returns `4, "boxes", nil`. Repeated imports of a named module receive the same value. A fixture can be false or nil. Use ordinary input values, including tables, recording callbacks and sequences. Table references follow the wire order of arguments, captures, globals, modules, recorders, extensions, mock results and invocation arguments. Entries within each object keep their JSON order. The report includes the counts of supplied global and module fixtures. These comparisons use simulated dependencies.

Use up to 64 names per vector in total across globals, modules, recorders and extensions. Global and module names start with an ASCII letter or underscore and contain at most 128 letters, digits, underscores, dots or hyphens. Guest built-ins and restricted names such as `io`, `os`, `debug`, `package` and `require` cannot be supplied as globals or modules. Fixtures use no host modules, services or files.

When a comparison needs a specific clock value or a simulated failed read, supply `recorders` with an explicit `--substitutes` policy. For example, this vector makes two calls to `os.time()` return 12 and 13, and makes `io.open(...)` return nil.

```json
[{"args":[],"recorders":{"os.time":{"$sequence":[[12],[13]]},"io.open":{"$returns":[null]}}}]
```

Each selected member accepts only a `$returns` or `$sequence` specification. The guest creates fresh tables containing only the selected recording callbacks. It records the arguments and supplies the chosen results. Omitted members stay unavailable. The report lists the configured slots, and every such result counts as assisted.

| Namespace | Members available as recording callbacks |
|---|---|
| `os` | `time`, `date`, `clock`, `difftime`, `getenv`, `tmpname`, `setlocale`, `remove`, `rename`, `execute` |
| `io` | `open`, `lines`, `read`, `write`, `close`, `flush`, `input`, `output`, `tmpfile`, `type`, `popen` |
| `package` | `seeall` |

These callbacks never read the environment or clock, start processes, access files, or load modules. For example, a fixture for `io.popen` can return a plain table with `read` and `close` callbacks. The table represents a simulated stream. A match verifies the calls and their observable results on this input. It gives no evidence that an external operation would succeed. Unlisted operations such as `os.exit` remain blocked.

Some embedded Lua programs expect extra functions on `os` or `io`. Model each one explicitly with `extensions` and `--substitutes`. For example, the following vector supplies a made-up counter and a two-step reader.

```json
[{"args":[],"extensions":{"os.tick2":{"$returns":[7]},"io.label":{"$sequence":[["blue"],["red"]]}}}]
```

Each member name after the dot starts with an ASCII letter and contains up to 48 letters, digits or underscores. The guest adds only the specified callbacks to fresh tables. Use `recorders` for the standard names in the table above. The names `os.exit`, `io.stdin`, `io.stdout` and `io.stderr` stay reserved. Unknown members, wildcard entries and importing these tables with `require` stay blocked. Each comparison using extensions counts as assisted.

With `--libraries` and `--substitutes`, you can also provide nonstandard members of `string`, `table` and `math`. For example, a program can call `table.offset(items)` and `("abc"):initial()` with this vector.

```json
[{"args":[],"extensions":{"table.offset":{"$returns":[4]},"string.initial":{"$returns":["a"]}}}]
```

The guest records the arguments and returns the specified values. Standard names remain reserved across interpreter versions. An extension cannot replace `math.random`, enable `string.dump` or redefine a numbered recorder. String methods use a private copy of the method table.

Two further per-vector settings model common table operations. Both default to false, require `--substitutes` and appear in the vector's fixture report when enabled.

```json
[
  {
    "args": [{"count": 2}],
    "modules": {"defaults": {"unit": "boxes"}},
    "module_cache": true,
    "table_prototypes": true
  }
]
```

With that input, a program can call `require("defaults")` and read the resulting table through `package.loaded.defaults`. For example, `setmetatable(row, {__index = require("defaults")})` lets `row.unit` fall back to `"boxes"` while `row.count` remains 2.

- `module_cache` starts with an empty `package.loaded` and empty `package.path` and `package.cpath` strings. A truthy entry supplies the next import. A nil or false entry makes the next import consult the fixture again or create a new proxy. The cache holds up to 256 entries with string keys. Explicit cache and path writes are recorded in order. The paths are data only. The guest never searches them or loads code.
- `table_prototypes` supports `setmetatable`, `getmetatable` and table-valued `__index` on ordinary data tables. Use an explicit nil to detach metadata. The guest never installs a program-supplied metatable. It follows at most 64 parent links, records up to 64 setter calls and includes the metadata graph in observations. A callback sees the parent values at the time of the call. The graph depth, event count and instruction budgets still apply. Function-valued lookups, other metamethods and operations on protected tables are outside this model.

These settings model only the specified operations. A matching result with either option is evidence for that synthetic environment.

With both `--libraries` and `--substitutes`, a vector can also model `string.split`, `string.trim`, `table.find`, `table.clone` and a custom string remainder operator. For example, the following fixture makes `("a,b"):split(",")` and `string.split("a,b", ",")` return the same table. The operator fixture records the two operands when Lua dispatches a string `%` operation to its metamethod.

```json
[{"args":[],"recorders":{"string.split":{"$returns":[["a","b"]]},"string.__mod":{"$returns":["example"]}}}]
```

These fixtures supply predetermined results even if the arguments change. The comparison includes the actual argument sequence. The `string.__mod` slot applies to the operator only. Numeric remainder keeps its normal behavior. String method syntax uses a private method table, so assignments to the global `string` table do not alter method lookup. Each side of each vector runs in a fresh guest process.

When several calls to recorders need different return types, set `mock_results` on the vector. It takes up to 64 result arrays, each with at most 64 values. It requires an explicit `--substitutes` policy. The sequence advances on calls to synthetic proxy objects across the entire vector. Imports, field reads and explicit callbacks do not advance it.

```json
[{"args":[],"mock_results":[["item",null],[],null,[4]]}]
```

Here the first proxy call returns a string followed by nil. The second returns no values. The third uses the default policy, the fourth returns 4, and further calls use the default policy. Use `[null]` to return a single nil. Tables in these rows enter the reference order after named fixtures and before invocation arguments.

To exercise a program that calls `math.random`, set `random_seed` to an integer from 0 to 65,535 and pass `--libraries`. The guest seeds its own generator once per vector and records each draw with its arguments. The program cannot reseed the guest. Streams can differ across interpreter versions. Omitting the seed leaves `math.random` unavailable.

For a LuaJIT [sparse list or mixed record with an open tail](recovery.md#sparse-luajit-lists), pass `--jit-live-tables --libraries` to `check_runtime.py run`. The ordinary rendering must first pass strict reconstruction. The guest supplies `select` and `unpack` for list padding or `select` and `next` for record growth. Closed record replay needs no extra libraries. The `jit_live_tables` field identifies selection of the live rendering. Use `--dump-replay` to check a separately serialized version too.

### Comparing LuaJIT table layouts

A recompiled LuaJIT dump can match byte for byte even when the source compiler builds tables in a different order from the dump reader. When iteration affects the output, compare the ordinary source, its serialized dump and the alternate source with the same inputs.

```sh
python tools/check_runtime.py run example.luac --module --inputs cases.json \
  --libraries --compare-live-tables --dump-replay
```

The top-level grade covers the ordinary source. `dump_replay` covers its recompiled dump. `live_tables` reports the alternate source digest and, when the text differs, its own observations and grade. If `distinct` is false, the runner skips the duplicate test. A mismatch in any completed comparison still yields exit status 1. For a source listing or line events from the alternate rendering alone, choose `--jit-live-tables` in place of `--compare-live-tables`.

The checker compares the actual source text in both modes. A historical LuaJIT dump can omit reservations for fields filled at runtime. In that case the live rendering can keep those writes separate even when the compact source has no table diagnostic. The alternate rendering can therefore have a different instruction layout or need extra locals. Use its own source map for line events.

When all runs succeed and the only difference is a permutation of identical recorded events, the vector can include `event_order_only`. It lists each affected call, its cumulative event count and the number of positions that varied across the observations. Repeated events count separately. This diagnostic preserves the order-sensitive grade and never prints the event arguments. It skips invocations selected by event number, which can retain additional argument rows.

## Calling returned and registered closures

An input vector can include up to 64 `invoke` entries after one initial call. The initial call keeps its 50,000-instruction limit. Each invocation gets at most 50,000 instructions, and plans longer than three invocations divide the same 150,000-instruction follow-up budget evenly. A 64-call plan allows 2,343 instructions per callback. The existing event, output and guest resource limits still apply. Each snapshot keeps earlier results observable, so very large result tables can exhaust the output budget even if every individual callback finishes.

For example, suppose a function returns a table containing a counter closure.

```lua
return function(start)
  local n = start
  return {add = function(step) n = n + step; return n, nil end}
end
```

Select that function with `--function main.0`. This vector calls the counter twice, first returning `12, nil` and then `15, nil`.

```json
[
  {
    "args": [10],
    "invoke": [
      {"path": ["add"], "args": [2]},
      {"path": ["add"], "args": [3]}
    ]
  }
]
```

By default, each entry selects a one-based `result` from the initial call, defaulting to 1. Omit `path` to call a directly returned closure. A path can contain up to four string or integer keys. The guest looks them up again before each call using raw reads on plain tables. Arguments use the same typed input format, including table references. Keep `calls` at 1 when using `invoke`.

For a Lua method, set `"method": true` on its invocation. The runner prepends the table that owns the last path key as `self`. For example, if the initial call returns `obj`, the following vector calls `obj.counter:add(7)`.

```json
[{"args":[],"invoke":[{"path":["counter","add"],"method":true,"args":[7]}]}]
```

The receiver is the original table, so mutations and aliases remain observable. This requires a nonempty path and leaves room for up to 63 explicit arguments. It also works with `from_call`, `event` and `input_table`. An event retains the owner and callback at registration time. The `method_invocations` report lists the one-based invocation numbers configured to receive `self`. An earlier failure can prevent some of those calls from running. Omit the option to call the function without inserting an argument.

When the function installs a callback on a table supplied by the caller, use `input_table` with a nonempty `path`. The ordinal follows the same one-based order as `$ref`, and the table must exist before the invocation list. For instance, after `local t = ...; t.run = function(x) return x + 1 end`, the following module test observes the installed callback.

```json
[{"args":[{}],"invoke":[{"input_table":1,"path":["run"],"args":[4]}]}]
```

The path is resolved at invocation time. If one call deletes the field, a later attempt to call it is unavailable. Every distinct observed Lua closure must still be called before a run can count as a match.

Set `from_call` to the one-based number of an earlier invocation to use its results. Zero or an omitted field uses the initial call. For example, this plan calls the initial result, then calls the second result of that invocation.

```json
[{"args":[],"invoke":[{"args":[]},{"from_call":1,"result":2,"args":[3]}]}]
```

An invocation can also select an `event` and its `argument`, both one-based. The default argument is 1. Count every recorded event, including imports, lookups, reads and writes. For example, this module produces an import, a read and a call under `--substitutes nil`.

```lua
require("bus").on("tick", function(n) return n + 1, nil end)
return true
```

The following vector calls the function passed as the second argument of event 3. It returns `5, nil`.

```json
[{"args":[],"invoke":[{"event":3,"argument":2,"args":[4]}]}]
```

The driver resolves an event's `path` when the recorder receives the arguments. It retains that reference even if a table entry changes. The invocation runs after the preceding call completes. Subsequent snapshots include the selected event's arguments so mutations remain observable. An event selector cannot specify `from_call` or `result`. Missing or ineligible targets stay unsupported. Only Lua closures from the test program are eligible.

For a registered callback, the recorder keeps the plain tables along the selected path visible even if the program later detaches them. If a result cannot be represented, the report retains the observations from completed calls. When the call returned before encoding failed, `unencoded_result` gives its call number and result count. A different prefix, result count or confirmed one-sided error can disprove agreement. An equal prefix with an unsupported result cannot earn a match.

The report includes the initial result count followed by each completed invocation's return count. The comparison retains earlier returned tables so later mutations remain visible, including changes made before an exception. If a closure cannot be reached, `unavailable_call` identifies the missed call. Differences in completed calls still count. An uncalled closure in the observation keeps an otherwise matching test inconclusive. Line events continue to describe the originally selected function.

## Reading the results

| Grade | Meaning |
|---|---|
| `behavior-match` | The captured return tuples, mutations and recorded effects agreed on each replay. |
| `behavior-mismatch` | Repeated results disagreed, or only one side raised a runtime error. |
| `inconclusive` | A side varied between runs, or a partial observation such as two exceptions or opaque callbacks showed no definite difference. |
| `unsupported` | A dependency was blocked, a value could not be represented or a worker reached an event or response limit (`observation-limit`). |
| `timeout` | A test hit its instruction or time budget. |

The default is three rounds, alternating which side runs first. Set `--samples` between 2 and 8. Repeated trials can expose unordered table traversal and values containing temporary addresses. LuaVibes preserves the individual digests for review. Observations include return counts, scalar types and values, shared table identity, plain-table lengths, and mutations to input tables even if a call detached them. The driver also records the final state of mutable library fields and objects retained by the simulated dependencies. Stack locations and diagnostic names are outside the comparison.

Lua 5.3 through 5.5 preserve the bits of a NaN in the recorded result. On interpreters without native number packing, a NaN makes that observation unsupported. The driver never awards a match based solely on two identical printed NaNs.

When Lua raises an error, the report records the one-based `failed_call`. A later error, blocked dependency, event limit or guest instruction limit preserves the preceding completed calls. A difference in that shared prefix can still demonstrate a mismatch. Equal prefixes alone cannot earn a match. A worker that terminates without a usable reply, for example because its output exceeded the transport limit, has no recoverable prefix.

Exit status 0 requires all vectors to match. A stable mismatch yields 1. An incomplete result, setup failure or invalid plan yields 2. To test a different reconstruction, use `--infer-names` or `--no-patterns`.

## Comparing source and reloaded bytecode

Add `--dump-replay` to compare the original with a second version of the recovered program. A separate guest compiles the recovered text and serializes it **before** any factory runs or receives captures. The test guest reloads that dump using the same interpreter as the original. This exposes differences between a source compiler's in-memory tables and the tables that survive serialization.

To try an older compatible writer, prepare it alongside the regular engine. For a LuaJIT 2.0 input, for example, run the following commands.

```sh
python tools/check_runtime.py prepare --fetch luajit-v2.0 luajit-2.0-2024-01-fr1
python tools/check_runtime.py run example.luac --function main.0 \
  --inputs cases.json --dump-writer luajit-2.0-2024-01-fr1 --line-events
```

For LuaJIT 2.1 choose `luajit-2024-01-fr1`, `luajit-2024-01-fr2`, `luajit-beta3-fr1` or `luajit-beta3-fr2` to match the dump's frame mode. `--dump-writer` enables the replay. The top-level `grade` always describes execution directly from source. The separate `dump_replay` section records the writer, hashes and replay grade. A mismatch in either comparison yields exit status 1. Both must match for status 0. If an optional replay or line check fails, the report retains the completed source result and lists the failures in `incomplete_checks`. The exit status is 2 unless a completed comparison found a mismatch.

## Connecting line events to disassembly

`--line-events` makes a separate copy with one-based native program counters as debug lines. LuaVibes verifies the executable fields again, records line events only for the selected frame, and counts events only when every uninstrumented original run finished successfully and the observation digests agree. Errors and opaque exports never contribute to this count. The JSON includes the original instruction offsets, opcode names, available LuaJIT table layout details and [source-map anchors](recovery.md#reading-a-source-map).

The VM charges line hooks to the same instruction budget as the program. When a complete trace hits the limit after the ordinary runs agreed, the runner retries halves of the function. A half that also hits the limit can be divided into quarters and then eighths. The runner stops subdividing a range as soon as it finishes. Every replay uses the original instruction limit and absolute PC numbers.

The report records the initial timeout in `full_status`. If the original runs disagreed or the function has only one instruction, `retry_skipped` explains why subdivision stopped. Each entry in `windows` gives the range, depth, digest of the instrumented copy, completion status and number of accepted positions. A `packet-limit` entry identifies a copy that would have exceeded the maximum packet size and was never sent. A completed window contributes events only if its result agrees with every uninstrumented original run. An interrupted window contributes none. The behavior grade comes from the ordinary runs.

An explicit callback may spend its own instruction budget on line hooks. If the full trace and every attempted window hit that limit, the runner tries one `initial_call_trace`. This records lines during the initial call only. It still executes every requested callback with its original instruction budget. The report accepts positions only when at least one was observed and the digest of the entire sequence matches every ordinary original run. This retry cannot show a later callback re-entering the selected function.

Line hooks provide a lower bound on execution. A test and its following jump can produce a single event. Missing events do not prove that an instruction was unreachable. An executed line in one function says nothing about a child that was never called.

## Checking the runner

The [validation setup](validation.md) covers the pinned compiler builds used by the regression fixtures. In that checkout, prepare the additional guest profiles and opt in to the live tests.

```sh
python tools/check_runtime.py prepare --fetch lua51 lua54 lua55 lnum64 lnum32-float luajit-fr1
LUAVIBES_TEST_KVM=1 python -m pytest -q tests/regression/test_runtime_*.py
```

The live fixtures include deliberate disagreements, blocked dependencies, time limits, shared argument graphs and comparisons before and after serialization. The ordinary test run leaves the VM tests disabled.

## Isolation and reproducibility

Treat binary chunks as untrusted. The [Lua manual](https://www.lua.org/manual/5.4/manual.html#pdf-load) and [LuaJIT FAQ](https://luajit.org/faq.html) describe the risks of loading and running untrusted bytecode. Keep the host virtualization software and guest kernel updated. The runner requires hardware acceleration on the [QEMU q35 machine with KVM](https://www.qemu.org/docs/master/system/security.html). It has no host-execution or software-emulation fallback.

Each boot uses a pinned Debian installer kernel, an in-memory filesystem, one CPU and 256 MiB of RAM. There is no virtual network interface, guest disk or host file share. The guest launches each packet in a new unprivileged process with its own input, a read-only working tree, syscall restrictions, CPU and memory limits, and a bounded output pipe. The host accepts framed serial observations. LuaJIT runs with tracing disabled. These controls reduce exposure. They cannot eliminate risks from bugs in the hypervisor, kernel, parser or interpreter.

The kernel hash in `tools/runtime_vm.py` comes from the [Debian 13 installer image checksums](https://deb.debian.org/debian/dists/trixie/main/installer-amd64/20250803+deb13u8/images/SHA256SUMS), verified against the signed archive metadata and [Debian archive keys](https://ftp-master.debian.org/keys.html). No kernel or third-party guest interpreter is bundled with the wheel. Prepare and test tools only in a checkout and cache you trust.
