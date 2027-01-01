# LuaVibes TODO

The starting point is [v0.7.2](https://github.com/BinopsyAI/LuaVibes/releases/tag/v0.7.2). The v0.8.0 review covered priorities 1 through 4 in order. Each function has one current priority, even when it has several open questions.

| Priority | Status | Work | Evidence needed |
|---|---|---|---|
| 1 | Tested, open cases remain | Structural reconstruction without a runtime match | The first pass covered registered callbacks, typed inputs, simulated dependencies and lexical recovery. Retest unresolved cases as the compiler and input models improve. |
| 2 | Tested, open cases remain | Structural reconstruction with assisted matches only | Retried the assisted examples without global substitutes and tested new argument shapes. Keep dependencies explicit when the function needs them on every return path. |
| 3 | Tested, open cases remain | Structural reconstruction with a direct match | Repeated direct controls and tried additional branch inputs. Keep comparing differing instructions, capture descriptors and template objects. |
| 4 | Tested, open cases remain | Exact reconstruction without a runtime match | Tested typed inputs, bounded callbacks, data-only fixtures and newly exact functions. Keep unavailable dependencies, untested callbacks and inconsistent outcomes visible. |
| 5 | Backlog | Exact reconstruction with assisted matches only | Seek a direct match without automatic global substitutes. |
| 6 | Backlog | Disjoint runtime observations | Repeat the same input, preserve raw outcomes, and distinguish variable results from reproducible differences. |
| 7 | Complete at baseline | Matches without any recorded instruction positions | Keep position coverage under regression tests and record separate follow-up attempts. |
| 8 | Backlog | Missing individual reviews | Review the outstanding source and bytecode comparisons alongside the applicable inspection views. |

## Related work

- [x] Improve exact whole-program and standalone function reconstruction alongside in-context accuracy.
- [x] Improve argument and capture inference, including callback argument and result shapes.
- [x] Increase coverage at differing instructions, especially on unobserved branches.
- [x] Track [header-only formats](docs/versions.md#unsupported-signatures) separately from supported decompilation targets.
- [x] Verify lossless assembly round trips for the supported baseline.
- [x] Allow explicit invocation of callbacks registered with inert recorders and closures returned by previous invocations.
- [x] Preserve evidence from completed calls when a later result cannot be serialized.
- [x] Retain detached tables along a registered callback path and distinguish missed side effects, one-sided errors and incompatible return counts.
- [x] Observe callbacks installed on caller-owned tables and support up to 15 invocations within the same total instruction budget.
- [x] Exercise mixed proxy return types and seeded calls to the guest's random number generator.
- [x] Recover closed recursive locals with sibling readers when the scope boundary can be verified.
- [x] Rejoin private arithmetic operands in global assignments and nested Lua 5.1 records, including mixed list constructors with 16 fixed entries.
- [x] Preserve a method result used as the receiver of a closure assignment when later LuaJIT closures still allocate above it.
- [x] Restore comparison assignments into an existing local before a Lua 5.1 return.
- [x] Rejoin temporary concatenation operands in existing table fields while retaining the receiver's evaluation order.
- [x] Track a reclaimed logical operand past a lower-slot LuaJIT table allocation.
- [x] Reconstruct call fallbacks before a later capture and nested method calls with an open argument tail.
- [x] Recover comparison values stored after a logical test and reuse expression slots across guarded returns and loop exits.
- [x] Preserve constructor layout for a single LuaJIT reservation and a completed table assigned just before a closure.
- [x] Observe explicit clock and file-operation fixtures through data-only callbacks. Keep these comparisons in the assisted category.
- [x] Recognize LuaJIT's two jumps for `repeat … until false` and map the closing test to both instructions.
- [x] Reconstruct a short-circuit receiver in the leading method test of a LuaJIT condition.
- [x] Preserve Lua 5.1 field key order across calls and end temporary lifetimes before later loop-table captures.
- [x] Keep a LuaJIT call and its arguments together after the register's previous capture was closed.
- [x] Resolve a reused LuaJIT call slot before method lookup and reconstruct singleton arrays containing a conditional expression.
- [x] Recover Lua 5.1 method calls with a concatenated final argument before a global assignment.
- [x] Exercise nonstandard string and table operations with explicit recording callbacks and compare the argument sequences.
- [x] Recover upvalue assignment order from Lua 5.1 capture indices and separate earlier registers from later immutable call results.
- [x] Preserve closure fields with already interned LuaJIT keys when a later fresh key confirms the constructor order.
- [x] Split LuaJIT nil ranges across proven scope boundaries and recover nested local lifetimes at consecutive upvalue closes.
- [x] Restore wide constructor keys from the original order of the key load, child allocation or closure, and field store.
- [x] Recover parallel assignments to upvalue tables, conditional index reads and Boolean expressions with separate true and false exits.
- [x] Verify that recovered Lua 5.1 locals end at the intended close. Fall back to explicit storage if an assignment would retain a value longer, and check collection through weak tables.
- [x] Preserve distinct closed and recursive LuaJIT captures in the same slot, including native field keys expanded by the intermediate representation.
- [x] Recognize a Lua 5.1 close before an implicit return and preserve method-call register allocation around table reads.
- [x] Restore a captured short-circuit initializer only when its call dominates the capture and the closing instruction.
- [x] Recover private LuaJIT argument records and keep a captured first argument ahead of fields that can change it.
- [x] Rejoin a literal choice nested in a logical assignment without losing lazy evaluation or changing falsy results.
- [x] Retain a saved Lua 5.1 call result across lower-register comparisons and recognize adjacent short-circuit elements of returned arrays.
- [x] Write a completed LuaJIT table or comparison directly into its global when the following lookup reclaims the same slot.
- [x] Replay assisted inputs without implicit substitutes and test explicit tables and callbacks, including registration arguments.
- [x] Restore open list assignments, conditional arithmetic indices and recursive locals in a branch, with coverage for aliases and later slot reuse.
- [x] Preserve the order of mixed computed and named hash fields, and keep effectful key computations separate when the original mapping requires it.
- [x] Distinguish LuaJIT literal choices from statement branches by following the jump that skips the enclosing alternative.
- [x] Recover negation groups from LuaJIT jump frames, fold private iterator receivers and preserve conditional method arguments.
- [x] Recover parallel upvalue pairs and reverse field stores only when operand order and slot lifetimes support the assignment.
- [x] Allow guest programs to publish their own named globals under an explicit option while leaving unprovided names unavailable.
- [x] Compare changes to published tables after a global or nested field is cleared, and apply the string limit before encoding an event.
- [x] Record repeated binary strings without calling Lua for each byte. Preserve the original guest limits and the exact event bytes.
- [x] Recover a captured iteration variable across a Lua 5.1 `break` and distinguish it from earlier scratch slots and later local declarations.
- [x] Check that a loop's nested `do` blocks, Boolean initializers and LuaJIT `elseif` captures end at their original close instructions.
- [x] Preserve the order of conditional field writes and table constructors when a callback can reassign the destination.
- [x] Distinguish a LuaJIT loop's shared `break` from an independent break in each branch using the jump destinations and stack levels.
- [x] Separate saved call results from temporary operands across Lua 5.1 guards and later table assignments.
- [x] Recover lazy LuaJIT indices, arithmetic defaults and an assignment that keeps its previous value on one path.
- [x] Rebuild nested LuaJIT 2.0 constructors when the child lifetimes, object order and stored keys agree.
- [x] Recover interleaved literal and computed fields while preserving the order of calls and keeping live-table rendering separate.
- [x] Isolate variation in the length of a sparse input table with an independent control. Retain the inconclusive result and compare dense inputs separately.
- [x] Recover a single LuaJIT loop when several arms jump back to the same header and the final loop jump is unreachable.
- [x] Preserve nil, false and single-result calls in interleaved Lua 5.1 return expressions.
- [x] Rejoin nested method calls and their optional arguments, including a final argument that returns multiple values.
- [x] Recheck direct runtime controls and expand instruction coverage on paths where the reconstruction differs.
- [x] Report distinct and shared outcomes for unstable input vectors, including cases where only table lengths changed.
- [x] Restore parallel Lua 5.1 upvalue assignments when reverse stores and capture order identify one assignment.
- [x] Rejoin lazy indices and record fields after verifying which table and key the VM saved.
- [x] Distinguish a saved field receiver from a temporary overwritten by its lookup, and keep comparison results in the intended capture slots.
- [x] Recover Lua 5.4 and 5.5 indexed updates after computing a key that can rebind the captured table.
- [x] Check guarded local updates and nested constructor choices with debug information and with stripped bytecode.
- [x] Confirm the private fields of a LuaJIT table before moving it to a local or upvalue, including a table at the end of a short circuit.
- [x] Keep a LuaJIT method's open final argument intact when a later closure captures the same register.
- [x] Preserve the native length operation for literal strings used inside Lua 5.4 and 5.5 method arguments.
- [x] Keep the previous Lua 5.1 receiver available on the skipped path of a method call and preserve captured assignments that read their own destination.
- [x] Trace LuaJIT field order across a conditional value, nested allocations and repeated names. Keep explicit writes after a table escapes.
- [x] Recover a LuaJIT parallel assignment that clears fields before a call reuses the nil registers.
- [x] Separate a closed table capture from a later mutable table capture occupying the same register.
- [x] Restore short-circuit operands in Lua 5.1 accumulator updates and record appends. Test callbacks that replace the destination or its key.
- [x] Recognize nested Boolean arguments in Lua 5.1 calls and guarded calls on both sides of a Lua 5.4 or 5.5 equality test.
- [x] Preserve the result of a skipped operand in a compound Lua 5.1 return, including nil and non-Boolean values.
- [x] Recover a comparison with a defaulted operand and keep a double negation on the group that produced the Boolean.
- [x] Preserve a LuaJIT receiver while evaluating nested calls and concatenations in a conditional field update.
- [x] Check the order of LuaJIT upvalue writes against capture numbering and retain the arity of a final call or vararg.
- [x] Recover closure assignments that reproduce the same empty template on both historical and current LuaJIT 2.0 writers.
- [x] Retain successive arithmetic updates when intermediate results overwrite a live local. Check the corresponding single-expression form separately.
- [x] Distinguish a temporary length test from an explicit local and recover a guarded argument in a LuaJIT comparison.
- [x] Keep a named child ahead of the dense list fields of a LuaJIT template when the object order records that choice.
- [x] Recover per-iteration Lua 5.1 locals captured by escaping callbacks, including a branch-local flag updated before its first capture.
- [x] Use the first access after an iterator exits to distinguish a recursive closure from a read of the old generator.
- [x] Distinguish an explicit fallback call copied into a local from a short-circuit initializer. Recheck the argument order when a later closure reuses a slot.
- [x] Try bounded literal orders when a historical LuaJIT writer omitted field reservations, keeping dynamic writes in their recorded order.
- [x] Treat loop registers as private arguments only after earlier captures have closed. Check both open and fixed argument lists.
- [x] Follow Lua 5.1 jumps to separate a compound condition from a nested test that starts the next arm.
- [x] Keep the body of a literal false guard available for inspection while distinguishing a scratch slot from a saved flag.
- [x] Count the empty arms recorded by jumps after a return, including returns followed by an unreachable close.
- [x] Keep the native closure at the end of a returning branch inside its own lexical scope, even when the next expression reuses the register.
- [x] Use jump destinations to distinguish a separate assignment from a branch-ending expression. Check the distinction with fresh and pre-existing locals.
- [x] Recover partial negation groups and literal choices with guarded calls from LuaJIT jump frames.
- [x] Check when a return reuses the slot that a field receiver, initial nil or comparison just released.
- [x] Run a direct control on every function entering priority 4 and try invoking callbacks reachable from those results and events.
- [x] Record additional environment and stream calls with explicit data-only fixtures. Check that unconfigured operations stay blocked and earlier input IDs keep their meaning.
- [x] Generate reviewable JSON inputs from register uses. Follow aliased fields, branch joins and captured values that change between closure creation and return.
- [x] Retry position recording when line hooks exhaust a follow-up call. Keep the same callback budget and compare the full result before accepting any positions.
- [x] Accept explicit data-only fixtures for extra library members. Keep the numbered recorder slots stable and test missing, reserved and duplicate names.
- [x] Reconstruct the last short-circuit field of a private table and keep a captured receiver's lookup in its original position.
- [x] Restore LuaJIT parallel field stores when the saved values, write order and first use of field names agree.
- [x] Rejoin short-circuit callees and preserve leading nil values in conditional return lists.
- [x] Recover LuaJIT method calls with several conditional arguments. Test the time at which an open final call reads captured arguments.
- [x] Preserve Lua 5.1 parallel assignments through multiple field receivers, including writes to aliased tables.
- [x] Compare ordinary LuaJIT source, reloaded dumps and alternate table layouts independently. Explain event permutations without changing the comparison grade.
- [x] Allow up to 64 explicit callbacks within the same total instruction budget. Verify the last callback's result, side effects and timeout handling.
- [x] Keep an assignment that updates an existing local just before return. Check skipped conditions and callbacks that change a captured local.
- [x] Rejoin private nested records on historical LuaJIT writers and restore short-circuit values in numeric fields and returned arrays.
- [x] Recover a call with conditional arguments inside a comparison while preserving which operand runs first.
- [x] Preserve LuaJIT calls that consume an expanding method result, along with the order of concatenation and guard evaluation in method arguments.
- [x] Use capture numbering to distinguish a direct LuaJIT upvalue assignment from a call saved in a temporary.
- [x] Recover guarded Boolean returns and method chains with shared return slots. Check nil, false and truthy operands.
- [x] Rejoin literal table assignments after a to-be-closed declaration when later register use proves the constructor was private.
- [x] Model table-valued prototype lookups and a private module cache on explicit request. Include parent changes at callback time and retain the original observation limits.
- [x] Split a closed Lua 5.1 binding from a later captured local initialized to nil. Verify values selected by branches and escaping callbacks.
- [x] Preserve constant order in parallel field assignments and two-field records whose comparison uses the enclosing assignment's key.
- [x] Recover LuaJIT single-result calls behind Boolean guards after the argument expressions have been reconstructed.
- [x] Verify closure lifetimes across numeric loop arms, nested loops and sibling iterators that reuse a register. Keep ambiguous cases boxed.
- [x] Support method invocations through a result, registered event or input table. Preserve the original owner and the number of arguments, including trailing nils.
- [x] Recover Lua 5.1's omitted initial nil and recognize a copied function or result below a return list.
- [x] Reconstruct nested calls in LuaJIT fallback values, comparisons and expanding method returns. Preserve fixed arguments, aliases and trailing nils.
- [x] Trace conditional assignments and integer keys when suggesting runtime inputs. Include the original chunk digest when extracting functions for comparison.
- [x] Model explicitly named nonstandard string, table and math helpers. Verify their argument order, result arity, isolation and handling of reserved names.
- [x] Restore explicit Boolean exits, leading nil lists, and guarded argument calls, including LuaJIT calls that read their assignment target.
- [x] Keep the order of two short-circuit comparison operands and distinguish a Lua 5.1 assignment with two explicit branches from a logical expression.
- [x] Recover private upvalue receivers in indexed constructor assignments and guarded field removal. Exercise callbacks that replace the receiver or key.
- [x] Recognize LuaJIT parallel fields cleared at the end of a block or copied to stable aliases. Preserve the order of stores and reads through mutable captures.
- [x] Save multiple global field receivers before a shared call and retain a method result when a later closure needs the next slot.
- [x] Distinguish fixed nil arguments inside a numeric loop from locals captured later in the same registers.
- [x] Read LuaJIT jump frames to preserve saved call results, arithmetic upvalue updates and the order of comparisons with a conditional operand.
- [x] Rebuild a conditional record passed between method arguments and check when each captured key or value is read.
- [x] Recreate the lexical parent of an exported closure with `--capture-layout`. Verify descriptor order, argument identity, shared state and independent factory calls.
- [x] Keep the Lua 5.1 local tested before an early return and reassigned later in the same scope.
- [x] Reconstruct LuaJIT field assignments with a conditional last value and arithmetic updates through repeated table lookups.
- [x] Recover field writes immediately before and after a to-be-closed binding. Confirm the stored value and the close behavior on both return paths.
- [x] Restore Lua 5.4 and 5.5 numeric loop limits with short-circuit inputs and rebuild Lua 5.1 signed and fractional record keys.
- [x] Preserve nested LuaJIT record calls, mixed arrays in final arguments and a result kept alive by a later conditional frame.
- [x] Recover a global closure assignment before a call and distinguish saved results from direct comparison operands.
- [x] Identify unstable observations that differ only in address-like text. Retain the raw outcome digests and the inconclusive grade.
- [x] Retain earlier completed results when a later call is blocked or reaches a guest limit. Distinguish NaN payloads where the interpreter exposes their bits.
- [x] Follow assignments through conditional receivers, captures and Lua 5.2 or 5.3 numeric upvalue keys when suggesting arguments.
- [x] Preserve mixed numeric and computed table fields, including a dynamic key that replaces an earlier signed or fractional key.
- [x] Preserve LuaJIT array borders for conditional list arguments and return values when later elements can be nil. Compare the loaded dump with direct source execution.
- [x] Compare the requested live-table source even when a historical LuaJIT writer omitted field reservations and the compact source emitted no table diagnostic.

## Completion criteria

An exact result requires a compatible compiler to reproduce the executable fields. A runtime match requires a successful comparison of observable results and effects on a recorded input. Direct and assisted results stay separate. Shared errors, timeouts, and unstable observations earn no match credit.

For each change, add a small regression test, compare affected reconstruction and inspection outputs, and rerun the relevant suites. Keep the original cohorts fixed for measuring progress and record newly assigned priorities separately. The local tracker in `artifacts/firmware-progress/TODO.md` holds the private inventory and counts.
