"""Recover nested lexical regions, retaining explicit transfers at non-local edges."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import replace
from itertools import groupby, pairwise

from ..errors import ReconstructionError
from ..opcodes import Instruction
from .ast import Expr, Statement, invert, truth

_TRANSFERS = {"branch", "jump", "assignjump"}


def unreachable_guards50(
    flat: list[Statement], dead: frozenset[int]
) -> tuple[list[Statement], list[tuple[int, int]]]:
    """Exclude unreachable short-circuit tails from loop discovery.

    Lua 5.0 emits the second operand of a constant short circuit after an
    unconditional jump. Its dead back edge must not become the loop latch.
    Only discard a contiguous, entirely unreachable test with no closures
    or scopes. Its native words remain visible in annotations and listings.
    """
    output: list[Statement] = []
    omitted: list[tuple[int, int]] = []
    for unreachable, group in groupby(flat, key=lambda s: s.pc in dead):
        region = list(group)
        first, last = region[0], region[-1]
        if (
            unreachable
            and output
            and output[-1].kind == "jump"
            and last.kind in ("branch", "jump")
            and last.dest is not None
            and last.dest < first.start
            and all(pc in dead for pc in range(first.start, last.last + 1))
            and all(
                s.kind in ("branch", "jump", "assign", "call")
                and not s.body
                and not any(
                    part.kind in ("function", "wrapped")
                    for expr in (*s.lhs, *s.rhs)
                    for part in expr.walk()
                )
                for s in region
            )
        ):
            omitted.append((first.start, last.last))
        else:
            output.extend(region)
    return output, omitted


def forward_skips(
    items: list[Statement], flag: str, number: Callable[[int], str] = str
) -> list[Statement]:
    """Guard the intervening statements of non-local forward edges."""
    out: list[Statement] = []
    pending: set[int] = set()
    guard: Statement | None = None
    test = Expr("un", "not ", (Expr("name", flag),))
    for s in items:
        if s.kind in ("goto", "label") and s.dest is None:
            raise ReconstructionError("missing destination for a forward transfer")
        if s.kind == "label" and s.dest is not None:
            guard = None
            pending.discard(s.dest)
            text = f"if {flag} == {number(s.dest)} then {flag} = nil end"
            out.append(Statement("raw", s.pc, rhs=(Expr("raw", text),)))
            continue
        # Only a transfer leaving this statement can suppress a later
        # sibling. After the last destination, a guard could incorrectly
        # make a function-ending return look conditional to a compiler.
        jumps = {q.dest for q in s.walk() if q.kind == "goto" and q.dest is not None}
        escaping = jumps - {q.dest for q in s.walk() if q.kind == "label"} if jumps else set()
        if s.kind == "goto" and s.dest is not None:
            # The actual transfer is the paired jump at the end of a
            # combined test, not necessarily the first predicate.
            s = Statement(
                "assign", s.last, (Expr("name", flag),), (Expr("literal", number(s.dest)),)
            )
        elif jumps:
            s.body = forward_skips(s.body, flag, number)
            s.other = forward_skips(s.other, flag, number)
            if escaping and s.kind in ("for", "forin", "while", "repeat"):
                s.body.append(
                    Statement("if", -1, rhs=(Expr("name", flag),), body=[Statement("break", -1)])
                )
        if pending:
            # No intervening transfer can change the private flag. Use
            # a single guard for the maximal consecutive run and end it
            # before a label or immediately after any possible transfer.
            if guard is None:
                guard = Statement("if", -1, rhs=(test,))
                out.append(guard)
            guard.body.append(s)
            if jumps or s.kind in ("break", "return"):
                guard = None
        else:
            out.append(s)
        pending.update(escaping)
    return out


def _materialized_not(expr: Expr) -> bool:
    """A final NOT can replace the bytecode for both boolean alternatives."""
    negative = False
    while True:
        if expr.kind == "un" and expr.text == "not ":
            negative = not negative
        elif expr.kind != "bin" or expr.text not in ("and", "or"):
            break
        expr = expr.args[-1]
    # Comparisons already produce a boolean through their own branch.
    return negative and not (expr.kind == "bin" and expr.text in ("==", "~=", "<", ">", "<=", ">="))


def _test_pair(
    test: Expr, yes: list[Statement], no: list[Statement], pc: int, *, keep_literals: bool = False
) -> Statement:
    """Fold boolean diamonds, including value-producing TESTSET edges."""
    if len(yes) == len(no) == 1:
        a, b = yes[0], no[0]
        if (
            a.kind == b.kind == "assign"
            and len(a.lhs) == len(b.lhs) == 1
            and a.lhs[0].reg >= 0
            and a.lhs[0].reg == b.lhs[0].reg
            and len(a.rhs) == len(b.rhs) == 1
        ):
            x, y = a.rhs[0], b.rhs[0]
            value = None
            if x.kind == y.kind == "literal" and (x.text, y.text) in (
                ("true", "false"),
                ("false", "true"),
            ):
                predicate = test if x.text == "true" else invert(test)
                keep_literals = keep_literals and x.text == "true"
                # Preserve the explicit boolean writes when the alternative
                # would lose a literal from one of the two paths.
                if not keep_literals and not _materialized_not(predicate):
                    value = truth(predicate)
                elif keep_literals or (
                    x.text == "true" and test.kind == "un" and test.text == "not "
                ):
                    # Some compilers materialize both constants after a
                    # negated predicate. Retain them in their original order.
                    value = Expr("bin", "or", (Expr("bin", "and", (test, x)), y))
            elif (
                test.kind == "reg" and x.reg == test.reg and (y.reg != test.reg or x.pc == test.pc)
            ):
                value = Expr("bin", "or", (test, y.single()))
            elif test.kind == "reg" and y.reg == test.reg:
                value = Expr("bin", "and", (test, x.single()))
            elif test.kind == "un" and test.text == "not " and test.args[0].reg >= 0:
                if x.reg == test.args[0].reg:
                    value = Expr("bin", "and", (x, y.single()))
                if y.reg == test.args[0].reg:
                    value = Expr("bin", "or", (y, x.single()))
            if value is not None:
                return Statement("assign", pc, a.lhs, (value,), last=max(a.last, b.last))
    if not yes and no:
        return Statement("if", pc, rhs=(invert(test),), body=no)
    return Statement("if", pc, rhs=(test,), body=yes, other=no)


class Structurer:
    def __init__(
        self,
        flat: list[Statement],
        code: list[Instruction],
        unreachable: frozenset[int] = frozenset(),
        *,
        allocate: Callable[[str], str],
        rotated_while: bool = False,
        native_pcs: Sequence[int] = (),
        loop_hints: dict[int, list[tuple[int, int]]] | None = None,
        preserve_branches: bool = False,
        jump_bases: dict[int, int] | None = None,
    ):
        self.native_pcs = native_pcs
        self.loop_hints = loop_hints or {}
        self.preserve_branches = preserve_branches
        self.jump_bases = jump_bases
        self.single_pass: set[int] = set()
        self.rotated_while = rotated_while
        self.allocate = allocate
        self.unreachable = unreachable
        self.empty_arm_runs: dict[int, tuple[int, int]] = {}
        self.next_empty_arm: dict[int, int] = {}
        self.flat = flat
        self.code = code
        self.starts = [s.start for s in flat]
        self.edges: dict[int, int] = {}
        self.incoming: dict[int, list[int]] = defaultdict(list)
        self.back: dict[int, list[int]] = defaultdict(list)
        self.labels: set[int] = set()
        self.guard_labels: dict[int, Statement] = {}
        self.depth = 0
        self.budget = 4_000_000
        for pos, s in enumerate(flat):
            if s.dest is not None:
                dest = bisect_left(self.starts, s.dest)
                self.edges[pos] = dest
                if s.kind in _TRANSFERS:
                    self.incoming[dest].append(pos)
                    if dest <= pos:
                        self.back[dest].append(pos)
        self.entries = sorted(self.incoming)
        # Compute lexical extents before choosing synthetic loops and if arms.
        # A backwards goto can leave a scope on just one of its two paths.
        self.region_ends: dict[int, int] = {}
        for i, s in enumerate(flat):
            if s.kind in ("for", "forin"):
                self.region_ends[i] = self.edges[i] + 1
            elif s.kind == "close":
                self.region_ends[i] = self._scope_end(i + 1, code[s.pc].a)
        self.region_starts = list(self.region_ends)
        if not rotated_while:
            self._shared_latches()

    def _shared_latches(self) -> None:
        """Treat identical jumps to one loop header as the same continuation.

        In an if/elseif chain the compiler can jump from each arm straight
        to the loop header. An earlier jump can instead reach the final
        jump if it has no scope-closing action. This changes only the
        region walk, never the recorded native control flow or SSA.
        """
        redirects = {}
        redundant = set()
        for head, edges in self.back.items():
            if len(edges) <= 1:
                continue
            last = edges[-1]
            if self.flat[head].pc in self.unreachable and any(
                self.flat[pos].pc not in self.unreachable for pos in range(head + 1, last + 1)
            ):
                continue
            latch = self.flat[last]
            if latch.kind != "jump" or latch.body or not self._closed(head + 1, last + 1, head):
                continue
            op = self.code[latch.pc]
            if op.name != "JMP" or (op.version in ("5.2", "5.3") and op.a):
                continue
            # A compiler-supplied loop jump immediately after a break
            # may be dead. A live back edge already defines the loop.
            if (
                latch.pc in self.unreachable
                and not self.incoming.get(last)
                and self.flat[last - 1].kind == "jump"
                and self.edges.get(last - 1) == last + 1
                and any(self.flat[at].pc not in self.unreachable for at in edges[:-1])
            ):
                hints = self.loop_hints.get(self.flat[head].start, ())
                # One native LOOP can own a mixture of conditional and
                # unconditional back edges generated by the arms of an if.
                # A larger live frame can also identify an alternate arm
                # that ends with a reachable break.
                if (
                    self.preserve_branches
                    and self.jump_bases
                    and len(hints) == 1
                    and hints[0][1] == self.native_pcs[latch.pc] + 1
                    and self._native_jump(latch.pc)
                    and self._plain_jump(last - 1)
                    and head < edges[0]
                    and any(
                        self.flat[at].kind == "jump"
                        and (
                            len(edges) > 2
                            or (
                                self.flat[last - 1].pc not in self.unreachable
                                and self.jump_bases.get(self.native_pcs[self.flat[at].last], -1)
                                > self.jump_bases[self.native_pcs[latch.pc]]
                            )
                        )
                        for at in edges[:-1]
                    )
                    and all(
                        self.flat[at].kind in ("jump", "branch")
                        and not self.flat[at].body
                        and self._native_jump(self.flat[at].last)
                        for at in edges[:-1]
                    )
                ):
                    for pos in edges[:-1]:
                        redirects[pos] = last
                    continue
                if (
                    self.preserve_branches
                    and head < edges[0]
                    and all(
                        self.flat[pos].kind == "branch"
                        and not self.flat[pos].body
                        and self._native_jump(self.flat[pos].last)
                        for pos in edges[:-1]
                    )
                    and self._plain_jump(last - 1)
                    and self.flat[last - 2].last + 1 == self.flat[last - 1].pc
                    and (
                        self.flat[last - 1].pc + 1 == latch.pc
                        or self._break_padding(self.flat[last - 1].pc, latch.pc)
                    )
                ):
                    # A final "if test then break end" can branch
                    # directly back to the header. The redundant jump
                    # after the break still marks a while loop.
                    for pos in edges[:-1]:
                        redirects[pos] = last
                else:
                    redundant.add(last)
                continue
            for at in edges[:-1]:
                early = self.flat[at]
                if at != head and (
                    early.kind == "jump" or (early.kind == "branch" and not early.body)
                ):
                    redirects[at] = last
        if not redirects and not redundant:
            return
        for at in redundant:
            self.flat[at] = replace(self.flat[at], kind="nop", dest=None)
            del self.edges[at]
        self.edges.update(redirects)
        self.incoming.clear()
        self.back.clear()
        for at, dest in self.edges.items():
            if self.flat[at].kind in _TRANSFERS:
                self.incoming[dest].append(at)
                if dest <= at:
                    self.back[dest].append(at)
        self.entries = sorted(self.incoming)

    def _closed(self, lo: int, hi: int, parent: int = -1, last_test: int = -1) -> bool:
        """No external edge may enter a newly nested lexical block."""
        # A new block must contain the whole loop or to-be-closed lifetime.
        # The first instruction of a proposed loop can itself open a scope.
        first = parent if parent == lo - 1 else lo
        starts = self.region_starts
        for j in range(bisect_left(starts, first), bisect_left(starts, hi)):
            if self.region_ends[starts[j]] > hi:
                return False
        for j in range(bisect_left(self.entries, lo), bisect_left(self.entries, hi)):
            self.budget -= 1
            if self.budget < 0:
                raise ReconstructionError("control-flow region limit exceeded")
            for edge in self.incoming[self.entries[j]]:
                if edge == parent or lo <= edge < hi:
                    continue
                # All tests folded into one condition can enter the first
                # statement of its arms. A jump into the interior still
                # prevents creating a lexical block.
                if self.entries[j] != lo or not parent < edge <= last_test:
                    return False
        return True

    def _leaves_loop(self, dest: int, exit_loop: int | None) -> bool:
        """A break can be threaded past a jump at the end of an outer loop."""
        if exit_loop is None:
            return False
        seen: set[int] = set()
        while exit_loop != dest:
            if exit_loop in seen or exit_loop >= len(self.flat):
                return False
            stmt = self.flat[exit_loop]
            # A close action on the jump is observable. Do not bypass it.
            if stmt.kind != "jump" or stmt.body:
                return False
            seen.add(exit_loop)
            exit_loop = self.edges[exit_loop]
        return True

    def _transfer(self, s: Statement, dest: int, exit_loop: int | None) -> Statement:
        if self._leaves_loop(dest, exit_loop):
            return Statement("break", s.pc)
        if (
            self.preserve_branches
            and exit_loop is not None
            and dest == exit_loop + 1
            and exit_loop < len(self.flat)
            and self.flat[exit_loop].kind == "boundary"
            and s.kind == "jump"
            and s.pc > 0
            and self.code[s.pc].version == "5.5"
            and (close := self.flat[exit_loop].pc) > 0
            and self.code[close - 1].name == "TFORLOOP"
            and self.code[close].name == self.code[s.pc - 1].name == "CLOSE"
            and self.code[close].a == self.code[s.pc - 1].a
            and self.code[s.pc].target == close + 1
        ):
            # A break closes the iterator before jumping over the
            # matching CLOSE on the ordinary loop exit.
            return Statement("break", s.pc, start=s.pc - 1)
        self.labels.add(dest)
        return Statement("goto", s.pc, dest=dest)

    def _scope_end(self, start: int, reg: int) -> int:
        """Walk each live path up to its first close, including early exits."""
        hi = len(self.flat)
        todo = [start]
        seen: set[int] = set()
        end = start
        inactive = self.flat[start - 1].pc in self.unreachable
        while todo:
            pos = todo.pop()
            if pos == hi:
                return hi
            if pos in seen or not start <= pos < hi:
                continue
            seen.add(pos)
            self.budget -= 1
            if self.budget < 0:
                raise ReconstructionError("close scope analysis limit exceeded")
            s = self.flat[pos]
            if inactive and s.pc not in self.unreachable:
                # A resource in a skipped source block cannot extend
                # into the live destination of the jump over that block.
                continue
            if s.kind == "boundary" and self.code[s.pc].a <= reg:
                # A goto can target a distant CLOSE shared by several scopes.
                # Its destination need not enclose the code it jumps over.
                continue
            end = max(end, pos + 1)
            # Both forms of for can visit their latch without executing the
            # body, including when the first iteration always returns.
            if pos in self.edges:
                todo.append(self.edges[pos])
            if s.kind not in ("jump", "assignjump", "return"):
                todo.append(pos + 1)
        return end

    def _test_chain(
        self, lo: int, post: int, taken: int, fallthrough: int | None = None
    ) -> Expr | None:
        """Reduce a branch-only short-circuit expression without duplicating calls."""
        groups = []
        for j in range(lo, post):
            test = self.flat[j]
            if test.kind != "branch" or test.body:
                return None
            edge = self.edges[j]
            groups.append((j, test.rhs[0], post if edge == fallthrough else edge))
        while len(groups) > 1:
            incoming = {target for _, _, target in groups}
            for j in range(len(groups) - 1):
                self.budget -= 1
                if self.budget < 0:
                    raise ReconstructionError("control-flow region limit exceeded")
                start, left, to_left = groups[j]
                right_start, right, to_right = groups[j + 1]
                if right_start in incoming:
                    continue
                after = groups[j + 2][0] if j + 2 < len(groups) else post
                if to_left == to_right:
                    expr = Expr("bin", "or", (left, right))
                elif to_left == after:
                    expr = Expr("bin", "and", (invert(left), right))
                else:
                    continue
                groups[j : j + 2] = [(start, expr, to_right)]
                break
            else:
                return None
        return groups[0][1] if groups and groups[0][2] == taken else None

    def _joined_return_arms(self, first: int, near: int, far: int, hi: int) -> bool:
        """Recognize a LuaJIT if/else with two returns and a dead arm separator."""
        if (
            self.jump_bases is None
            or not self.native_pcs
            or hi != len(self.flat)
            or not near + 1 < far < hi - 1
        ):
            return False
        separator = self.flat[far - 1]
        near_return = self.flat[far - 2]
        far_return = self.flat[hi - 2]
        epilogue = self.flat[hi - 1]
        if (
            near_return.kind != "return"
            or far_return.kind != "return"
            or near_return.pc in self.unreachable
            or far_return.pc in self.unreachable
            or epilogue.kind != "return"
            or epilogue.rhs
            or epilogue.pc not in self.unreachable
            or near_return.last + 1 != separator.pc
            or separator.last + 1 != self.flat[far].start
            or far_return.last + 1 != epilogue.start
            or not 0 <= separator.pc < len(self.native_pcs)
            or not self._plain_jump(far - 1)
            or separator.pc not in self.unreachable
            or self.edges[far - 1] != hi - 1
        ):
            return False
        # Keep the usual truth-test guard when joining can move a temporary
        # release. Here the tests have no setup and their jumps use one base.
        base = self.jump_bases.get(self.native_pcs[separator.pc])
        return base is not None and all(
            test.start == test.pc
            and test.last == test.pc + 1
            and 0 <= test.last < len(self.native_pcs)
            and self.jump_bases.get(self.native_pcs[test.last]) == base
            for test in self.flat[first:near]
        )

    def _joined_tests(
        self, start: int, hi: int, follow: set[int], exit_loop: int | None
    ) -> tuple[int, Expr, int] | None:
        """Join a short-circuit graph with jumps to inner tests or over an empty arm."""
        if not self.preserve_branches:
            return None
        stop = start
        while stop < hi:
            s = self.flat[stop]
            if (
                s.kind != "branch"
                or s.body
                or stop in self.back
                or (stop > start and s.start in self.loop_hints)
            ):
                break
            if self.edges[stop] <= stop or stop - start >= 64:
                return None
            stop += 1
        if stop - start < 3 or stop >= hi or not self._closed(start + 1, stop, start):
            return None
        taken = self.edges[stop - 1]
        # An earlier successful test can enter the shared arm while
        # the last failed test jumps straight out of the loop.
        loop_exit = taken == exit_loop and any(
            self.edges[j] == stop for j in range(start, stop - 1)
        )
        if taken <= stop or (taken > hi and not loop_exit):
            return self._joined_test_arms(start, stop, hi, follow, exit_loop)
        # A short-circuit edge may skip the empty arm's jump altogether.
        # Route it through that jump only for the expression reduction.
        skip = None
        if taken == stop + 1 and self._plain_jump(stop) and stop < self.edges[stop] <= hi:
            skip = self.edges[stop]
        if skip is None and not any(self.incoming.get(j) for j in range(start + 1, stop)):
            return None
        if (
            (skip is None or self.edges[start] == skip)
            and not loop_exit
            and self.jump_bases is not None
            and any(self.code[self.flat[j].pc].name == "TEST" for j in range(start, stop))
            and not self._joined_return_arms(start, stop, taken, hi)
        ):
            # Grouping across a LuaJIT truth test can move a temporary
            # release to a different jump. Keep its original test group.
            return None
        expr = self._test_chain(start, stop, taken, skip)
        if expr is None:
            return self._joined_test_arms(start, stop, hi, follow, exit_loop)
        if skip is None and (split := self._split_empty_arm_prefix(start, stop, taken)):
            return split
        return stop - 1, expr, taken

    def _joined_test_arms(
        self, start: int, stop: int, hi: int, follow: set[int], exit_loop: int | None
    ) -> tuple[int, Expr, int] | None:
        """End a Lua 5.1 condition before an arm that begins with another test."""
        if self.native_pcs or self.code[self.flat[start].pc].version != "5.1":
            return None
        for near in range(stop - 1, start + 2, -1):
            far = self.edges[near - 1]
            if (
                not near + 1 < far < hi
                or far == exit_loop
                or not any(start <= src < near for src in self.incoming.get(near, ()))
                or not self._plain_jump(far - 1)
            ):
                continue
            join = self.edges[far - 1]
            if not far < join <= hi or (join == hi and join not in follow):
                continue
            # A shared branch may enter the first instruction of either
            # arm. An entry into the middle cannot become a lexical arm.
            expr = self._test_chain(start, near, far)
            if (
                expr is not None
                and self._closed(start + 1, near, start)
                and self._closed(near, far, start, near - 1)
                and self._closed(far, join, start, near - 1)
            ):
                return near - 1, expr, far
        return None

    def _repeat_tests(self, head: int, tail: int) -> tuple[int, Expr] | None:
        """A post-test may exit early or return directly to the loop header."""
        if not self.preserve_branches or len(self.loop_hints.get(self.starts[head], ())) > 1:
            return None
        start = tail
        while start > head and tail - start < 63:
            test = self.flat[start - 1]
            if (
                test.kind != "branch"
                or test.body
                or self.starts[start] in self.loop_hints
                or (
                    self.edges[start - 1] != head and not start <= self.edges[start - 1] <= tail + 1
                )
            ):
                break
            start -= 1
        if start == tail or not self._closed(start + 1, tail + 1, start):
            return None
        cond = self._test_chain(start, tail + 1, head)
        return (start, invert(cond)) if cond is not None else None

    def _while50(self, entry: int, guard: int, hi: int) -> tuple[Statement, int] | None:
        """5.0 places the condition after the body and jumps to it on entry."""
        first = entry + 1
        if not first < guard < hi or self.flat[entry].body:
            return None
        tail = next((j for j in reversed(self.back.get(first, [])) if guard <= j < hi), -1)
        if (
            tail < guard
            and self.flat[first].pc in self.unreachable
            and self._closed(first, guard, entry)
        ):
            if all(self.flat[j].pc in self.unreachable for j in range(first, guard)):
                dead = self._body(first, guard, {guard}, guard)
                # No execution enters this region. A syntactic transfer
                # from it must not guard a later live return or exit.
                for item in dead:
                    for s in item.walk():
                        if s.kind == "goto" and s.dest is not None and s.dest >= guard:
                            s.kind = "raw"
                            s.rhs = (
                                Expr(
                                    "unreachable",
                                    f"-- Unreachable transfer at instruction {self._number(s.pc)}",
                                ),
                            )
                            s.dest = None
                return Statement(
                    "while",
                    self.flat[entry].pc,
                    rhs=(Expr("literal", "false"),),
                    body=dead,
                    start=self.flat[entry].start,
                ), guard
        if tail < guard or not self._closed(first, tail + 1, entry):
            return None
        post = tail + 1
        latch = self.flat[tail]
        if latch.kind not in ("branch", "jump"):
            return None
        # Reorder only the high-level regions. The original SSA and native
        # instruction locations stay intact, including calls in a condition.
        condition = Expr("literal", "true")
        prefix: list[Statement] = []
        reduced = self._test_chain(guard, post, first)
        if reduced is not None:
            condition = reduced
        elif tail != guard or latch.body:
            # In the guard alone, a true backedge reaches the body (the
            # guard's continuation). The false edge reaches a synthetic break.
            end = latch.last + 1
            block = []
            for j in range(guard, post):
                part = self.flat[j]
                if part.dest is not None:
                    dest = self.edges[j]
                    if dest == first:
                        part = replace(part, dest=end + 1)
                    elif dest == post:
                        part = replace(part, dest=end)
                    elif not j < dest < post:
                        return None
                block.append(part)
            block.append(Statement("break", latch.pc, start=end, last=latch.last))
            nested = Structurer(
                block,
                self.code,
                self.unreachable,
                allocate=self.allocate,
                native_pcs=self.native_pcs,
            )
            prefix = nested.run(exit_loop=len(block) - 1)
            if nested.labels:
                # Every internal target was checked to be forward above.
                # Guard-local labels use a separate numbering space and
                # must reset on every iteration, even after an early exit.
                flag = self.allocate("skip_guard")
                prefix = [
                    Statement("raw", latch.pc, rhs=(Expr("raw", f"local {flag}"),)),
                    *forward_skips(prefix, flag),
                ]
        body = self._body(first, guard, {guard}, post)
        if guard in self.labels:
            # The rotated condition now also occurs at the loop head.
            # Only the original body tail owns forward transfers that
            # continue to it; reset their flags before testing for break.
            anchor = Statement("nop", self.flat[guard].pc, start=self.flat[guard].start)
            self.guard_labels[guard] = anchor
            body.append(anchor)
        loop = Statement(
            "while",
            self.flat[guard].pc,
            rhs=(condition,),
            body=prefix + body,
            start=self.flat[entry].start,
            last=latch.last,
            latch=latch,
        )
        return loop, post

    def _split_empty_arm_prefix(
        self, start: int, stop: int, taken: int
    ) -> tuple[int, Expr, int] | None:
        """Keep a conjunction boundary without breaking a disjunction's edges."""
        target = self.flat[stop - 1].dest
        if target is None or target - self._empty_arm_run(target)[0] <= 1:
            return None
        for split in range(stop - 1, start, -1):
            if any(
                self.edges[at] > split and self.edges[at] != taken for at in range(start, split)
            ):
                continue
            if (prefix := self._test_chain(start, split, taken)) is not None:
                return split - 1, prefix, taken
        return None

    def _mixed_tests(
        self, first: int, cond: Expr, dest: int, hi: int
    ) -> tuple[int, Expr, int] | None:
        """Fold a run of tests that jump to two outcomes, e.g. a or (b and c)."""
        other = self.edges[first + 1]
        stop, taken = sorted((dest, other))
        # The final test must either fall into the near arm or skip to
        # the far one. Bound nesting for the target language parser.
        if not first + 1 < stop < hi or stop - first > 64 or self.edges.get(stop - 1) != taken:
            return None
        for pos in range(first + 1, stop):
            test = self.flat[pos]
            if (
                test.kind != "branch"
                or test.body
                or self.incoming.get(pos)
                or self.edges[pos] not in (stop, taken)
            ):
                return None
        if cond is self.flat[first].rhs[0] and (
            split := self._split_empty_arm_prefix(first, stop, taken)
        ):
            return split if split[0] > first else None
        value = self.flat[stop - 1].rhs[0]
        for pos in range(stop - 2, first - 1, -1):
            left, edge = (cond, dest) if pos == first else (self.flat[pos].rhs[0], self.edges[pos])
            if edge == taken:
                value = Expr("bin", "or", (left, value))
            else:
                value = Expr("bin", "and", (invert(left), value))
        return stop - 1, value, taken

    def _once(self, at: int, hi: int) -> int | None:
        """Match LuaJIT's remaining LOOP after it folds an always-true until."""
        first = self.starts[at]
        hints = self.loop_hints.get(first)
        if (
            not hints
            or len(hints) != 1
            or at in self.single_pass
            or at in self.back
            or first in self.unreachable
        ):
            return None
        marker, end = hints[0]
        if end <= marker or self.native_pcs[first] != marker + 1:
            return None
        # Both native boundaries must still be whole statement boundaries.
        stop = bisect_left(self.starts, bisect_left(self.native_pcs, end))
        if (
            stop < at
            or stop > hi
            or stop == len(self.flat)
            or self.native_pcs[self.starts[stop]] != end
            or (stop > at and self._number(self.flat[stop - 1].last) != end)
        ):
            return None
        for pos in range(at, stop):
            item = self.flat[pos]
            if (
                (pos > at and item.start in self.loop_hints)
                or item.kind in ("for", "forin", "latch", "close", "return")
                or (pos in self.edges and not pos < self.edges[pos] <= stop)
            ):
                return None
        # No external control may enter the region. A remaining back
        # edge always belongs to the ordinary loop recovery below.
        if stop > at and not self._closed(at + 1, stop, at):
            return None
        self.single_pass.add(at)
        return stop

    def _break_padding(self, jump: int, after: int) -> bool:
        """Lua 5.5 leaves a marked, dead CLOSE after a non-closing break."""
        if jump + 2 != after or jump + 1 not in self.unreachable:
            return False
        pad = self.code[jump + 1]
        return (
            pad.version == "5.5"
            and pad.name == "CLOSE"
            and (pad.a, pad.b, pad.c, pad.k) == (0, 1, 0, 0)
        )

    def _native_jump(self, pc: int) -> bool:
        """Exclude a close or an iterator lowered to an ordinary JMP."""
        op = self.code[pc]
        return (
            op.name == "JMP"
            and not (op.version in ("5.2", "5.3") and op.a)
            and (self.jump_bases is None or self.native_pcs[pc] in self.jump_bases)
        )

    def _plain_jump(self, at: int) -> bool:
        """An unconditional jump with no close, edge assignment or outside entry."""
        if not self.preserve_branches or at < 0 or self.incoming.get(at):
            return False
        item = self.flat[at]
        if item.kind != "jump" or item.body or item.pc < 0:
            return False
        return self._native_jump(item.pc)

    def _else_skip(self, at: int, first: int) -> bool:
        """An else skip can also be a value join inside its then arm."""
        if self._plain_jump(at):
            return True
        last = self.flat[at]
        if (
            not self.preserve_branches
            or self.jump_bases is not None
            or last.kind != "jump"
            or last.body
            or last.pc < 0
            or self.code[last.pc].version != "5.1"
            or self.code[last.pc].name != "JMP"
        ):
            return False
        incoming = self.incoming.get(at, ())
        return bool(incoming) and all(
            first < source < at
            and self.flat[source].kind == "branch"
            and (
                not self.flat[source].body
                or self.code[self.flat[source].last - 1].name == "TESTSET"
            )
            and self.flat[source].dest == last.pc
            for source in incoming
        )

    def _threaded_break(self, skip: int, leave: int, exit_loop: int | None) -> bool:
        """A LuaJIT arm skip can be threaded through the shared break."""
        if (
            not self.jump_bases
            or not 0 <= skip < leave < len(self.flat)
            or not self._plain_jump(skip)
            or not self._plain_jump(leave)
        ):
            return False
        out = self.edges[skip]
        if self.edges[leave] != out or not self._leaves_loop(out, exit_loop):
            return False
        skip_pc = self.native_pcs[self.flat[skip].pc]
        leave_pc = self.native_pcs[self.flat[leave].pc]
        # An arm skip keeps the locals of the loop alive until the join.
        # An actual break drops them, like the last jump at the join.
        return self.jump_bases[skip_pc] > self.jump_bases[leave_pc]

    def _repeat_false(self, head: int, tail: int) -> bool:
        """LuaJIT emits a fall-through JMP and a second JMP back for until false."""
        if not self.jump_bases or tail <= head or tail in self.labels or tail - 1 in self.labels:
            return False
        start = self.flat[head].start
        test, latch = self.flat[tail - 1], self.flat[tail]
        if (
            test.kind != "jump"
            or test.body
            or latch.body
            or test.pc + 1 != latch.pc
            or test.dest != latch.pc
            or latch.dest != start
            or not self._native_jump(test.pc)
            or not self._native_jump(latch.pc)
        ):
            return False
        a, b = self.native_pcs[test.pc], self.native_pcs[latch.pc]
        return (
            a + 1 == b
            and self.jump_bases[a] == self.jump_bases[b]
            and any(end == b + 1 for _, end in self.loop_hints.get(start, ()))
        )

    def _break_arms(self, body: list[Statement], latch: Statement) -> None:
        """Undo exits threaded through a skipped 'else break'."""
        if not self.preserve_branches or self.rotated_while:
            return
        if self.jump_bases and latch.pc in self.unreachable:
            self._nested_break_tail(body, latch)
        pc = latch.pc
        back = pc + 2
        if pc + 3 < len(self.code) and self._break_padding(pc + 1, pc + 3):
            back += 1
        tail = (
            back + 1 < len(self.code)
            and pc + 1 in self.unreachable
            and back in self.unreachable
            and all(self._native_jump(i) for i in (pc, pc + 1, back))
            and self.code[pc + 1].target == back + 1
            and self.code[back].target == self.code[pc].target
        )
        exit_pc = back + 1 if tail else pc + 1
        index = -1
        out: list[Statement] = []
        for i, gate in enumerate(body):
            out.append(gate)
            if (
                gate.kind == "if"
                and gate.last >= 0
                and not gate.other
                and len(gate.body) == 1
                and gate.body[0].kind == "break"
                and gate.body[0].last == gate.last
                and self._native_jump(gate.last)
                and self.code[gate.last].target == exit_pc
            ):
                index = len(out) - 1
                continue
            if index < 0:
                continue
            # An interior arm ends in a live skip over a dead break.
            # At the tail, the skip already goes to the loop header.
            if i + 1 < len(body):
                resume = body[i + 1].start
                if (
                    gate.kind != "break"
                    or gate.pc not in self.unreachable
                    or len(out) <= index + 3
                    or out[-2].kind != "goto"
                    or out[-2].pc != gate.pc - 1
                    or not self._native_jump(gate.pc - 1)
                    or not self._native_jump(gate.pc)
                    or self.code[gate.pc - 1].target != resume
                    or self.code[gate.pc].target != exit_pc
                    or not (gate.pc + 1 == resume or self._break_padding(gate.pc, resume))
                ):
                    continue
                block = out[index + 1 : -2]
                stop = resume
            elif not tail:
                continue
            else:
                block = out[index + 1 :]
                stop = latch.pc
            test = out[index]
            # Labels are inserted after this pass. A separate short
            # circuit can still enter the work after this guard, so
            # moving it inside the arm could hide a live destination.
            lo = bisect_left(self.starts, test.last + 1)
            hi = bisect_left(self.starts, stop)
            parent = bisect_left(self.starts, test.start)
            if self._closed(lo, hi, parent, lo - 1) and not any(
                t.kind in ("goto", "label") for part in block for t in part.walk()
            ):
                test.rhs = (invert(test.rhs[0]),)
                test.other, test.body = test.body, block
                del out[index + 1 :]
            index = -1
        body[:] = out

    def _nested_break_tail(self, body: list[Statement], latch: Statement) -> None:
        """A final alternative may skip over a break straight to the loop header."""
        block = body
        while block:
            tail = block[-1]
            if tail.kind == "nop" and tail.pc == latch.pc and len(block) > 1:
                tail = block[-2]
            if tail.kind != "if":
                break
            if self._negative_break_guard(block, tail, latch):
                return
            block = tail.other or tail.body
        if len(block) < 4:
            return
        skip, leave = block[-2:]
        if (
            skip.kind != "goto"
            or leave.kind != "break"
            or skip.pc + 1 != leave.pc
            or leave.pc + 1 != latch.pc
            or leave.pc not in self.unreachable
            or skip.pc in self.unreachable
            or not all(self._native_jump(s.pc) for s in (skip, leave, latch))
            or self.code[skip.pc].target != self.code[latch.pc].target
            or self.code[leave.pc].target != latch.pc + 1
        ):
            return
        for k in range(len(block) - 4, -1, -1):
            gate = block[k]
            if (
                gate.kind != "if"
                or gate.other
                or len(gate.body) != 1
                or gate.body[0].kind != "break"
            ):
                continue
            if (
                gate.last < 0
                or gate.body[0].last != gate.last
                or not self._native_jump(gate.last)
                or self.code[gate.last].target != latch.pc + 1
            ):
                return
            work = block[k + 1 : -2]
            lo = bisect_left(self.starts, gate.last + 1)
            hi = bisect_left(self.starts, skip.pc)
            parent = bisect_left(self.starts, gate.start)
            if self._closed(lo, hi, parent, lo - 1) and not any(
                t.kind in ("goto", "label") for s in work for t in s.walk()
            ):
                gate.rhs = (invert(gate.rhs[0]),)
                gate.body, gate.other = work, [leave]
                del block[k + 1 :]
            return

    def _negative_break_guard(
        self, block: list[Statement], tail: Statement, latch: Statement
    ) -> bool:
        """Recover an outer else break when the inner branch already exits."""
        bases = self.jump_bases
        if not bases or tail.other or len(tail.body) != 3:
            return False
        pos = len(block) - 1 - int(block[-1] is not tail)
        if pos < 1:
            return False
        outer = block[pos - 1]
        stop, skip, leave = tail.body
        if (
            outer.kind != "if"
            or outer.other
            or len(outer.body) != 1
            or outer.body[0].kind != "break"
            or outer.body[0].last != outer.last
            or outer.last + 1 != tail.start
            or tail.last + 1 != stop.pc
            or (stop.kind, skip.kind, leave.kind) != ("break", "goto", "break")
            or not stop.pc + 1 == skip.pc == leave.pc - 1 == latch.pc - 2
            or not all(
                0 <= pc < len(self.code) and self._native_jump(pc)
                for pc in (outer.last, tail.last, stop.pc, skip.pc, leave.pc, latch.pc)
            )
            or stop.pc in self.unreachable
            or skip.pc not in self.unreachable
            or leave.pc not in self.unreachable
            or self.code[outer.last].target != latch.pc + 1
            or self.code[stop.pc].target != latch.pc + 1
            or self.code[leave.pc].target != latch.pc + 1
            or self.code[skip.pc].target != self.code[latch.pc].target
            or self.code[tail.last].target != self.code[latch.pc].target
        ):
            return False
        level = bases[self.native_pcs[latch.pc]]
        if (
            bases[self.native_pcs[skip.pc]] != bases[self.native_pcs[outer.last]]
            or bases[self.native_pcs[skip.pc]] <= level
            or any(bases[self.native_pcs[r.pc]] != level for r in (stop, leave))
        ):
            return False
        lo = bisect_left(self.starts, tail.start)
        hi = bisect_left(self.starts, latch.pc)
        if not self._closed(lo, hi, bisect_left(self.starts, outer.start), lo - 1):
            return False
        outer.rhs = (invert(outer.rhs[0]),)
        tail.body = [stop]
        outer.body, outer.other = [tail], [leave]
        del block[pos]
        return True

    def _explicit_boolean(
        self, yes: list[Statement], no: list[Statement], jump: int, test_start: int, test_end: int
    ) -> bool:
        """A source if can store opposite literals into an existing local."""
        if len(yes) != 1 or len(no) != 1 or not self._plain_jump(jump):
            return False
        a, b = yes[0], no[0]
        pc = self.flat[jump].pc
        if (
            a.kind != "assign"
            or b.kind != "assign"
            or len(a.lhs) != 1
            or len(b.lhs) != 1
            or a.lhs[0].kind != "reg"
            or a.lhs[0].reg != b.lhs[0].reg
            or len(a.rhs) != 1
            or len(b.rhs) != 1
            or a.rhs[0].kind != "literal"
            or b.rhs[0].kind != "literal"
            or {a.rhs[0].text, b.rhs[0].text} != {"true", "false"}
            or not (test_end + 1 == a.start == a.pc == pc - 1)
            or not (pc + 1 == b.pc == b.start)
        ):
            return False
        if self.jump_bases is not None:
            # LuaJIT materializes Boolean expressions with a separate
            # jump too. Only a destination below both frames is bound.
            # A fall-through join before a second jump, or an incoming
            # TESTSET copy, belongs to the surrounding value expression.
            if (
                pc + 2 < len(self.code)
                and self.code[pc].target == pc + 2
                and self.code[pc + 2].name == "JMP"
            ) or any(
                self.code[self.flat[pos].pc].name == "TESTSET"
                and self.code[self.flat[pos].pc].a == a.lhs[0].reg
                for pos in self.incoming.get(self.edges[jump], ())
            ):
                return False
            floor = self.jump_bases.get(self.native_pcs[test_end], 0)
            join = self.jump_bases.get(self.native_pcs[pc], 0)
            if min(floor, join) <= a.lhs[0].reg:
                return False
            # In a Boolean expression the earlier short circuit can
            # release its scratch operand before the jump to a Boolean
            # load. A source if keeps that operand in the test frame.
            if floor == join and test_start >= 0 and a.rhs[0].text == "false":
                for pos in range(test_start, test_end - 1):
                    test, transfer = self.code[pos], self.code[pos + 1]
                    if (
                        test.name == "TEST"
                        and test.a >= floor
                        and transfer.name == "JMP"
                        and transfer.target == a.pc
                        and self.jump_bases.get(self.native_pcs[pos + 1]) == test.a
                    ):
                        return False
            return True
        return all(
            op.name in ("LOADFALSE", "LOADTRUE") or (op.name == "LOADBOOL" and not op.c)
            for op in (self.code[a.pc], self.code[b.pc])
        )

    def _explicit_test_assignment(
        self, yes: list[Statement], no: list[Statement], jump: int, at: int
    ) -> bool:
        """Keep a Lua 5.1 statement that copies a tested value inside its arm."""
        if (
            self.jump_bases is not None
            or len(yes) != 1
            or len(no) != 1
            or not self._else_skip(jump, at)
        ):
            return False
        test = self.code[self.flat[at].last - 1]
        if test.version != "5.1" or test.name != "TEST":
            return False
        a, b = yes[0], no[0]
        if any(
            arm.kind != "assign"
            or len(arm.lhs) != 1
            or arm.lhs[0].kind != "reg"
            or len(arm.rhs) != 1
            for arm in (a, b)
        ):
            return False
        dst = a.lhs[0].reg
        # A value expression copies on the TESTSET edge. This separate
        # MOVE belongs to an arm of the statement and keeps both jumps.
        return (
            dst != test.a
            and dst == b.lhs[0].reg
            and any(
                0 <= arm.start == arm.pc == arm.last
                and (op := self.code[arm.pc]).name == "MOVE"
                and (op.a, op.b) == (dst, test.a)
                for arm in (a, b)
            )
        )

    def _jit_boolean_literals(
        self, yes: list[Statement], no: list[Statement], jump: int, test_start: int, test_end: int
    ) -> bool:
        """Identify explicit true and false loads in a private LuaJIT value slot."""
        if self.jump_bases is None or len(yes) != 1 or len(no) != 1 or not self._plain_jump(jump):
            return False
        a, b = yes[0], no[0]
        skip = self.flat[jump].pc
        if (
            not (test_end + 1 == a.start == a.pc == a.last == skip - 1)
            or not (skip + 1 == b.start == b.pc == b.last)
            or self.code[skip].target != b.pc + 1
            or any(
                arm.kind != "assign"
                or len(arm.lhs) != 1
                or arm.lhs[0].kind != "reg"
                or arm.rhs != (Expr("literal", literal),)
                or self.code[arm.pc].name != "LOADK"
                for arm, literal in ((a, "true"), (b, "false"))
            )
        ):
            return False
        # Plain tests on earlier slots reserve no extra operand frame.
        # In this case explicit literals keep the native jump shape
        # without changing the source's short-circuit values.
        reg = a.lhs[0].reg
        return (
            a.lhs[0].text == b.lhs[0].text
            and reg == b.lhs[0].reg
            and self.jump_bases.get(self.native_pcs[skip]) == reg + 1
            and all(
                self.code[pc].name == "TEST"
                and self.code[pc].a < reg
                and self.code[pc + 1].name == "JMP"
                and self.jump_bases.get(self.native_pcs[pc + 1]) == reg
                for pc in range(test_start, test_end, 2)
            )
            and (test_end - test_start) % 2 == 1
        )

    def _empty_arm_run(self, join: int) -> tuple[int, int]:
        """Find the plain jumps immediately before a Lua 5.1 continuation."""
        if (
            not self.preserve_branches
            or self.jump_bases is not None
            or not 0 < join < len(self.code)
            or self.code[join].version != "5.1"
        ):
            return join, join
        if join in self.empty_arm_runs:
            return self.empty_arm_runs[join]
        first = join
        while first > 0:
            pc = first - 1
            if self.code[pc].name != "JMP" or self.code[pc].target != join:
                break
            if pc not in self.unreachable:
                # A live first skip is valid when no branch enters it.
                at = bisect_left(self.starts, pc)
                if (
                    first == join
                    or at == len(self.flat)
                    or self.flat[at].pc != pc
                    or not self._plain_jump(at)
                ):
                    break
                first -= 1
                break
            first -= 1
        anchor = first - 1
        while anchor >= 0 and anchor in self.unreachable and self.code[anchor].name == "CLOSE":
            # The then arm can still emit its lexical CLOSE after a return.
            anchor -= 1
        if anchor < 0 or (
            self.code[anchor].name != "RETURN"
            and not (join - first > 1 and first not in self.unreachable)
        ):
            anchor = first = join
        self.empty_arm_runs[join] = first, anchor
        return first, anchor

    def _empty_loop_arms(self, latch: int, head: int) -> range:
        """Count dead arm skips before a threaded Lua 5.1 while back edge."""
        if (
            not self.preserve_branches
            or self.jump_bases is not None
            or not 0 <= latch < len(self.flat)
        ):
            return range(0)
        tail = self.flat[latch]
        first = tail.pc
        if (
            tail.kind != "jump"
            or tail.body
            or not 0 <= head < first < len(self.code)
            or tail.dest != head
            or self.code[first].version != "5.1"
            or self.code[first - 1].name != "RETURN"
        ):
            return range(0)
        stop = first
        while stop in self.unreachable and (self.code[stop].name, self.code[stop].target) == (
            "JMP",
            head,
        ):
            stop += 1
        # The last jump is emitted by the while loop itself.
        return range(first, stop - 1)

    def _omitted_skip(self, last: Statement, condition_end: int) -> bool:
        """Find a skipped empty arm before a return or a threaded continuation."""
        pc = last.last + 1
        if not self.preserve_branches or pc + 1 >= len(self.code):
            return False
        skip, after = self.code[pc : pc + 2]
        if not self._native_jump(pc) or skip.target != self.code[condition_end].target:
            return False
        if last.kind == "return" and pc in self.unreachable and skip.target == pc + 1:
            return True
        # When both jumps go straight to the same join the second is
        # unreachable. It belongs to the enclosing branch or loop.
        return (
            self._native_jump(pc + 1) and skip.target == after.target and pc + 1 in self.unreachable
        )

    def _guarded_comparison_return(self, at: int, hi: int) -> Statement | None:
        """Recover short-circuit operands feeding a LuaJIT comparison return."""
        if not self.jump_bases or at + 7 >= hi:
            return None
        region = self.flat[at : at + 8]
        guard, first, second, test, no, skip, yes, ret = region
        if (
            ret.kind != "return"
            or len(ret.rhs) != 1
            or ret.rhs[0].kind != "reg"
            or ret.start != ret.pc
            or test.kind != "branch"
            or guard.body
            or test.body
            or self.code[test.pc].name not in ("EQ", "LT", "LE")
            or not self._plain_jump(at + 5)
            or test.dest != yes.start
            or skip.dest != ret.start
            or not self._closed(at + 1, at + 8, at)
            or any(b.start != a.last + 1 for a, b in pairwise(region))
        ):
            return None
        ref = ret.rhs[0]
        reg = ref.reg
        base = self.jump_bases
        # Both predicates release the return slot before the materializer.
        # An explicit assignment to a live local keeps that slot in frame.
        if (
            reg < 0
            or base.get(self.native_pcs[guard.last]) != reg
            or base.get(self.native_pcs[test.last]) != reg
            or base.get(self.native_pcs[skip.pc]) != reg + 1
            or guard.last != guard.pc + 1
            or test.last != test.pc + 1
            or any(
                self.native_pcs[pc] != self.native_pcs[pc - 1] + 1 or pc in self.loop_hints
                for pc in range(guard.start + 1, ret.pc + 1)
            )
            or not all(
                stmt.kind == "assign"
                and len(stmt.lhs) == len(stmt.rhs) == 1
                and (stmt.lhs[0].kind, stmt.lhs[0].reg, stmt.lhs[0].text) == ("reg", reg, ref.text)
                for stmt in (first, no, yes)
            )
            or not all(
                stmt.start == stmt.pc == stmt.last
                and self.code[stmt.pc].name == "LOADK"
                and (stmt.rhs[0].kind, stmt.rhs[0].text) == ("literal", literal)
                for stmt, literal in ((no, "false"), (yes, "true"))
            )
            or any(p.kind == "reg" and p.reg >= reg for p in test.rhs[0].walk())
        ):
            return None
        if (
            guard.dest == test.start
            and self.code[guard.pc].name == "TEST"
            and first.start == first.pc == first.last
            and self.code[first.pc].name == "LOADK"
            and (first.rhs[0].kind, first.rhs[0].text) == ("literal", "true")
            and self._plain_jump(at + 2)
            and second.dest == ret.start
            and base.get(self.native_pcs[second.pc]) == reg + 1
        ):
            # The literal has its own exit. A bare negated test would
            # compile to a jump into the final comparison materializer.
            prefix = Expr("bin", "and", (invert(guard.rhs[0]), first.rhs[0]))
            value = Expr("bin", "or", (prefix, test.rhs[0]))
        elif (
            guard.dest in (no.start, yes.start)
            and self.code[guard.pc].name in ("EQ", "LT", "LE")
            and self.code[first.pc].name == "CALL"
            and first.rhs[0].kind in ("call", "method")
            and second.kind == "branch"
            and not second.body
            and second.start == second.pc
            and second.last == second.pc + 1
            and self.code[second.pc].name == "TEST"
            and self.code[second.pc].c == 0
            and self.code[second.pc].a == reg
            and second.dest == ret.start
            and base.get(self.native_pcs[second.last]) == reg + 1
        ):
            # The call's false or nil result skips both Boolean loads and
            # survives in the return slot. Preserve it as the left operand.
            tail = Expr("bin", "and", (first.rhs[0].single(), test.rhs[0]))
            if guard.dest == no.start:
                value = Expr("bin", "and", (invert(guard.rhs[0]), tail))
            else:
                value = Expr("bin", "or", (guard.rhs[0], tail))
        else:
            return None
        return replace(ret, start=guard.start, rhs=(value,))

    def _two_boolean_exits(self, at: int, hi: int) -> Statement | None:
        """Recover a LuaJIT short circuit with distinct false and true exits."""
        if not self.jump_bases or at + 7 >= hi:
            return None
        a, b, tail, jump, no, skip, yes, ret = self.flat[at : at + 8]
        if (
            a.kind != "branch"
            or b.kind != "branch"
            or a.body
            or b.body
            or self.edges.get(at) != at + 4
            or self.edges.get(at + 1) != at + 6
            or jump.kind != "jump"
            or skip.kind != "jump"
            or jump.body
            or skip.body
            or self.edges.get(at + 3) != at + 7
            or self.edges.get(at + 5) != at + 7
            or ret.kind != "return"
            or len(ret.rhs) != 1
            or ret.rhs[0].kind != "reg"
            or not self._closed(at + 1, at + 8, at)
        ):
            return None
        ref = ret.rhs[0]
        if (
            ref.reg < 0
            or not all(
                t.kind == "assign"
                and len(t.lhs) == len(t.rhs) == 1
                and t.lhs[0].kind == "reg"
                and t.lhs[0].reg == ref.reg
                and t.lhs[0].text == ref.text
                for t in (no, yes, tail)
            )
            or (no.rhs[0].kind, no.rhs[0].text) != ("literal", "false")
            or (yes.rhs[0].kind, yes.rhs[0].text) != ("literal", "true")
            or (tail.rhs[0].kind, tail.rhs[0].text) != ("un", "not ")
            or any(
                s.start != p.last + 1
                for p, s in zip(self.flat[at : at + 7], self.flat[at + 1 : at + 8], strict=True)
            )
            or any(
                self.jump_bases.get(self.native_pcs[p.last]) != ref.reg + x
                for p, x in ((a, 0), (b, 0), (jump, 1), (skip, 1))
            )
        ):
            return None
        # Each branch selects a Boolean, including when a tested operand
        # is nil or is a truthy non-Boolean.
        nested = Expr("bin", "or", (truth(b.rhs[0]), tail.rhs[0]))
        expr = Expr("bin", "and", (truth(invert(a.rhs[0])), nested))
        return replace(tail, start=a.start, last=yes.last, rhs=(expr,))

    def _body(
        self, lo: int, hi: int, follow: set[int], exit_loop: int | None = None
    ) -> list[Statement]:
        self.depth += 1
        if self.depth > 140:
            raise ReconstructionError("control-flow nesting exceeds 140 regions")
        result: list[Statement] = []
        i = lo
        while i < hi:
            s = self.flat[i]
            pc = s.pc
            dest = self.edges.get(i, -1)
            if self.loop_hints and (stop := self._once(i, hi)) is not None:
                body = self._body(i, stop, {stop}, stop) if stop > i else []
                result.append(
                    Statement(
                        "repeat", pc, rhs=(Expr("literal", "true"),), body=body, start=s.start
                    )
                )
                i = stop
                continue
            # Recover the outermost back edge at this address first.
            tail = next((j for j in reversed(self.back.get(i, [])) if j < hi), -1)
            if tail >= i and self._closed(i + 1, tail + 1, i):
                latch = self.flat[tail]
                post = tail + 1
                if latch.kind == "branch" and not latch.body:
                    # Adjacent tests that return to the same header
                    # implement one short-circuit repeat condition.
                    first = tail
                    until_test = invert(latch.rhs[0])
                    joined = self._repeat_tests(i, tail)
                    if joined:
                        first, until_test = joined
                    while not joined and first > i and not self.incoming.get(first):
                        prior = self.flat[first - 1]
                        if prior.kind != "branch" or prior.body or self.edges[first - 1] != i:
                            break
                        # Consecutive LuaJIT LOOP markers lower to the
                        # same body. Keep an inner repeat when its own
                        # marker ends at this earlier branch.
                        hints = self.loop_hints.get(s.start, ())
                        if len(hints) > 1 and any(
                            end == self._number(prior.last) for _, end in hints
                        ):
                            break
                        until_test = Expr("bin", "and", (invert(prior.rhs[0]), until_test))
                        first -= 1
                    latch = replace(latch, start=self.flat[first].start)
                    body = self._body(i, first, {first}, post)
                    if first in self.labels:
                        body.append(Statement("nop", self.flat[first].pc, start=latch.start))
                    loop = Statement("repeat", pc, rhs=(until_test,), body=body)
                elif latch.kind == "jump":
                    body = self._body(i, tail, {i, tail}, post)
                    if tail in self.labels:
                        body.append(Statement("nop", latch.pc, start=latch.start))
                    body.extend(latch.body)
                    self._break_arms(body, latch)
                    repeat_false = self._repeat_false(i, tail)
                    guard = Expr("literal", "false" if repeat_false else "true")
                    guard_last = pc
                    if (
                        not repeat_false
                        and body
                        and body[0].kind == "if"
                        and not body[0].other
                        and len(body[0].body) == 1
                        and body[0].body[0].kind == "break"
                    ):
                        test = body.pop(0)
                        guard = invert(test.rhs[0])
                        guard_last = test.last
                    if repeat_false:
                        latch = replace(latch, start=self.flat[tail - 1].start)
                    loop = Statement(
                        "repeat" if repeat_false else "while",
                        pc,
                        rhs=(guard,),
                        body=body,
                        last=guard_last,
                    )
                elif latch.kind == "branch":
                    # In 5.2/5.3 a conditional back edge can also close a
                    # captured slot. The fall-through edge must leave the loop.
                    body = self._body(i, tail, {tail}, post)
                    if tail in self.labels:
                        body.append(Statement("nop", latch.pc, start=latch.start))
                    body.append(
                        Statement(
                            "if",
                            latch.pc,
                            rhs=(invert(latch.rhs[0]),),
                            body=[Statement("break", latch.pc, last=latch.last)],
                            last=latch.last,
                        )
                    )
                    body.extend(latch.body)
                    loop = Statement("while", pc, rhs=(Expr("literal", "true"),), body=body)
                else:
                    raise ReconstructionError(f"pc {pc + 1}: unsupported loop latch")
                loop.start = s.start
                loop.latch = latch
                result.append(loop)
                i = post
                continue
            if s.kind == "jump" and self.rotated_while:
                rotated = self._while50(i, dest, hi)
                if rotated is not None:
                    loop, i = rotated
                    result.append(loop)
                    continue
            if s.kind in ("for", "forin"):
                if not i < dest < hi or self.flat[dest].kind != "latch":
                    raise ReconstructionError(f"pc {pc + 1}: loop crosses a lexical boundary")
                s.latch = self.flat[dest]
                s.body = self._body(i + 1, dest, {dest}, dest + 1)
                if dest in self.labels:
                    s.body.append(Statement("nop", self.flat[dest].pc))
                result.append(s)
                i = dest + 1
                continue
            if s.kind == "latch":
                raise ReconstructionError(f"pc {pc + 1}: missing loop header")
            if s.kind == "close":
                endpos = min(self.region_ends[i], hi)
                after = {endpos} if endpos < hi else follow
                inner = self._body(i + 1, endpos, after, exit_loop)
                closer = self.flat[endpos] if endpos < len(self.flat) else None
                if closer and closer.kind != "boundary":
                    closer = None
                result.append(Statement("do", pc, body=[s, *inner], start=s.start, latch=closer))
                i = endpos
                continue
            if s.kind == "branch":
                if (ret := self._guarded_comparison_return(i, hi)) is not None:
                    result.append(ret)
                    i += 8
                    continue
                if (condition := self._two_boolean_exits(i, hi)) is not None:
                    result.append(condition)
                    i += 7
                    continue
                cond = s.rhs[0]
                at = i
                tests = self._joined_tests(i, hi, follow, exit_loop)
                if tests:
                    i, cond, dest = tests
                # Collapse adjacent short-circuit tests only if the second test
                # is entered exclusively by falling through the first one.
                while (
                    not tests
                    and not s.body
                    and i + 1 < hi
                    and not self.incoming.get(i + 1)
                    and self.flat[i + 1].kind == "branch"
                    and not self.flat[i + 1].body
                    and i + 1 not in self.back
                    and self.flat[i + 1].start not in self.loop_hints
                ):
                    next_dest = self.edges[i + 1]
                    other = self.flat[i + 1].rhs[0]
                    if next_dest == dest:
                        # Distinct empty arms require distinct source ifs,
                        # even when the adjacent tests share a continuation.
                        target = self.flat[i + 1].dest
                        if target is not None and (
                            target - self._empty_arm_run(target)[0] > 1
                            or (
                                dest == hi
                                and exit_loop == hi + 1
                                and len(self._empty_loop_arms(hi, target)) > 1
                            )
                        ):
                            break
                        cond = Expr("bin", "or", (cond, other))
                    elif (
                        exit_loop is not None
                        and at not in self.back
                        and dest == exit_loop
                        and next_dest == i + 3 <= hi
                        and self._plain_jump(i + 2)
                        and self.edges.get(i + 2) == dest
                    ):
                        # In "if a or b then break end" the compiler
                        # can thread the first edge through the break.
                        cond = Expr("bin", "and", (invert(cond), other))
                        dest = next_dest
                    elif dest == i + 2:
                        cond = Expr("bin", "and", (invert(cond), other))
                        dest = next_dest
                    else:
                        group = self._mixed_tests(i, cond, dest, hi)
                        if group is None:
                            break
                        i, cond, dest = group
                        continue
                    i += 1
                # Save the final test before advancing i through the arms.
                condition_end = self.flat[i].last
                end = hi if dest in follow and not i < dest < hi else dest
                if (
                    exit_loop is not None
                    and dest == exit_loop
                    and i + 2 < hi < exit_loop
                    and (hi < exit_loop - 1 or self.flat[hi].kind == "latch")
                    and (
                        self.code[pc].version == "5.1"
                        or self._break_padding(self.flat[hi - 1].pc, self.starts[hi])
                    )
                    and not s.body
                    and self._plain_jump(hi - 1)
                    and self.edges.get(hi - 1) == dest
                    and self._closed(i + 1, hi - 1, at, i)
                ):
                    if (
                        hi - 2 > i + 1
                        and self.flat[hi - 1].pc in self.unreachable
                        and self._plain_jump(hi - 2)
                        and self.edges.get(hi - 2) == hi
                    ):
                        # A skip over the dead break targets the
                        # iterator latch. A conditional inside the arm
                        # can go to the latch directly, bypassing both
                        # jumps without leaving the loop.
                        body = self._body(i + 1, hi - 2, {hi - 2, hi}, exit_loop)
                        node = Statement(
                            "if",
                            pc,
                            rhs=(invert(cond),),
                            body=body,
                            other=[Statement("break", pc, last=condition_end)],
                        )
                        i = hi - 1
                    else:
                        # The compiler threaded the false edge through a
                        # shared break. Emit one break after the conditional.
                        body = self._body(i + 1, hi - 1, {hi - 1}, exit_loop)
                        node = Statement("if", pc, rhs=(invert(cond),), body=body)
                        i = hi - 2
                elif self._leaves_loop(dest, exit_loop):
                    body = [*s.body, Statement("break", pc, last=condition_end)]
                    node = Statement("if", pc, rhs=(cond,), body=body)
                elif (
                    exit_loop == hi
                    and dest == i + 2
                    and dest <= hi
                    and not s.body
                    and not self.incoming.get(i + 1)
                    and self.flat[i + 1].kind == "jump"
                    and not self.flat[i + 1].body
                    and self.edges[i + 1] == hi
                ):
                    # A one-shot repeat has no closing back edge. Keep
                    # the separate exit jump instead of inverting the
                    # test and wrapping the rest of the body in an arm.
                    i += 1
                    leave = self.flat[i]
                    node = Statement(
                        "if",
                        pc,
                        rhs=(invert(cond),),
                        body=[replace(leave, kind="break", dest=None)],
                    )
                elif (
                    i < end <= hi
                    and (end < hi or dest in follow)
                    and self._closed(i + 1, end, at, i)
                ):
                    last = self.flat[end - 1]
                    out = self.edges.get(end - 1, -1)
                    join = hi if out in follow and out >= hi else out
                    # The then arm skips to the break after the else.
                    # A recursive elseif walk ends just before that break.
                    if end <= hi - 1 and self._threaded_break(end - 1, hi - 1, exit_loop):
                        out = join = hi - 1
                    elif end < hi and hi in follow and self._threaded_break(end - 1, hi, exit_loop):
                        out = join = hi
                    native_join = self.code[condition_end].target
                    boundary = -1 if native_join is None else native_join
                    run, anchor = self._empty_arm_run(boundary)
                    loop_arms = (
                        self._empty_loop_arms(hi, boundary)
                        if end == dest == hi and exit_loop == hi + 1
                        else range(0)
                    )
                    if loop_arms:
                        run, boundary = loop_arms.start, loop_arms.stop
                        anchor = run - 1
                    explicit = False
                    keep_literals = False
                    if (
                        end > i + 1
                        and end < join <= hi
                        and (join < hi or out in follow)
                        and last.kind in ("jump", "assignjump")
                        and (
                            not self.incoming.get(end - 1)
                            or (last.kind == "jump" and not last.body)
                            or (
                                end == i + 2
                                and all(at <= src <= i for src in self.incoming[end - 1])
                            )
                        )
                        and self._closed(end, join, at, i)
                    ):
                        yes = self._body(i + 1, end - 1, {end - 1, out}, exit_loop)
                        if last.kind == "assignjump":
                            yes.append(replace(last, kind="assign", dest=None))
                        elif end - 1 in self.labels:
                            yes.append(Statement("nop", last.pc, start=last.start))
                        yes.extend(last.body)
                        no = [*s.body, *self._body(end, join, {out}, exit_loop)]
                        if not yes and end == i + 2 and self._plain_jump(end - 1):
                            # Inverting this test loses the skip over the
                            # else arm and obscures an empty elseif.
                            yes = [Statement("empty", last.pc)]
                        explicit = self._explicit_test_assignment(
                            yes, no, end - 1, i
                        ) or self._explicit_boolean(yes, no, end - 1, s.pc, condition_end)
                        keep_literals = not explicit and self._jit_boolean_literals(
                            yes, no, end - 1, s.start, condition_end
                        )
                        end = join
                    elif (
                        not s.body
                        and run < boundary
                        and (loop_arms or end == bisect_left(self.starts, boundary))
                        and anchor <= last.last < boundary
                    ):
                        yes = self._body(i + 1, end, {dest}, exit_loop)
                        owned = self.next_empty_arm.get(run, run)
                        if owned < boundary:
                            no = [Statement("empty", owned)]
                            self.next_empty_arm[run] = owned + 1
                            explicit = True
                        else:
                            no = []
                    elif (
                        not s.body
                        and out == end
                        and self._else_skip(end - 1, i)
                        and last.dest == last.pc + 1
                    ):
                        # A separate zero-distance jump before the join
                        # is the compiler's trace of an empty else.
                        yes = self._body(i + 1, end - 1, {end - 1, dest}, exit_loop)
                        no = [Statement("empty", last.pc)]
                        explicit = True
                    else:
                        yes = self._body(i + 1, end, {dest}, exit_loop)
                        no = s.body
                        if not no and self._omitted_skip(last, condition_end):
                            no = [Statement("empty", last.last + 1)]
                    if explicit:
                        node = Statement("if", pc, rhs=(invert(cond),), body=yes, other=no)
                    else:
                        node = _test_pair(invert(cond), yes, no, pc, keep_literals=keep_literals)
                    i = end - 1
                else:
                    transfer = self._transfer(s, dest, exit_loop)
                    transfer.last = condition_end
                    node = Statement("if", pc, rhs=(cond,), body=[*s.body, transfer])
                node.start = s.start
                node.last = max(node.last, condition_end)
                result.append(node)
            elif s.kind in ("jump", "assignjump"):
                items = list(s.body)
                if s.kind == "assignjump":
                    items.insert(0, replace(s, kind="assign", dest=None))
                if not (dest == i + 1 or (i == hi - 1 and dest in follow)):
                    items.append(self._transfer(s, dest, exit_loop))
                if items:
                    items[0].start = min(items[0].start, s.start)
                    result.extend(items)
                elif self.incoming.get(i):
                    result.append(Statement("nop", pc, start=s.start))
            else:
                result.append(s)
            i += 1
        self.depth -= 1
        return result

    def _number(self, pc: int) -> int:
        """Use input instruction numbers even when lowering inserts or drops words."""
        return (self.native_pcs[pc] if self.native_pcs else pc) + 1

    def _label(self, items: list[Statement], pending: set[int]) -> list[Statement]:
        result: list[Statement] = []
        terminated = False
        for stmt in items:
            index = bisect_left(self.starts, stmt.start)
            if (
                index in pending
                and index < len(self.starts)
                and self.starts[index] == stmt.start
                and self.guard_labels.get(index, stmt) is stmt
            ):
                pending.remove(index)
                # Dropping intervening dead instructions can make a goto
                # adjacent to its own label. Lua 5.2 can redirect the entire
                # then-arm if such a no-op is its leading statement.
                if result and result[-1].kind == "goto" and result[-1].dest == index:
                    result.pop()
                result.append(Statement("label", stmt.pc, dest=index, start=stmt.start))
                terminated = False
            if stmt.kind in ("nop", "boundary"):
                continue
            if stmt.kind == "goto" and stmt.pc in self.unreachable and stmt.dest is not None:
                # A return or jump out of repeat can leave its backedge dead
                # and its label inside an already closed lexical block.
                if any(
                    start < stmt.dest < stop <= index and self.flat[start].kind == "close"
                    for start, stop in self.region_ends.items()
                ):
                    continue
            if (
                stmt.pc in self.unreachable
                and result
                and result[-1].kind == "if"
                and result[-1].pc not in self.unreachable
                and (
                    stmt.kind not in ("goto", "return", "break")
                    or (stmt.kind == "return" and stmt.rhs)
                )
            ):
                # Both arms can terminate even when the following bytecode
                # is present. Keep the dead instructions visible.
                pc = stmt.start if stmt.start in self.unreachable else stmt.pc
                note = f"-- Unreachable code after if (instruction {self._number(pc)})"
                result.append(Statement("raw", pc, rhs=(Expr("unreachable", note),)))
            if terminated:
                if (
                    stmt.pc not in self.unreachable
                    or stmt.kind in ("goto", "break")
                    or (stmt.kind == "return" and not stmt.rhs)
                ):
                    continue
                # Preserve unreachable source for inspection, leaving the
                # unconditional transfer in place to guard the dead region.
                pc = stmt.start if stmt.start in self.unreachable else stmt.pc
                note = (
                    f"-- Unreachable code after {result[-1].kind} (instruction {self._number(pc)})"
                )
                result.append(Statement("raw", pc, rhs=(Expr("unreachable", note),)))
            if stmt.body:
                stmt.body = self._label(stmt.body, pending)
            if stmt.other:
                stmt.other = self._label(stmt.other, pending)
            result.append(stmt)
            terminated = stmt.kind in ("return", "break", "goto")
        return result

    def run(self, *, exit_loop: int | None = None) -> list[Statement]:
        size = len(self.flat)
        stmts = self._body(0, size, {size}, exit_loop)
        pending = self.labels.copy()
        result = self._label(stmts, pending)
        if size in pending:
            result.append(Statement("label", len(self.code), dest=size))
            pending.remove(size)
        # Dead code after a return can contain jumps. Only edges remaining in
        # the emitted tree need a label, including in nested branches.
        self.labels = {
            q.dest
            for stmt in result
            for q in stmt.walk()
            if q.kind == "goto" and q.dest is not None
        }
        pending.intersection_update(self.labels)

        def prune(items: list[Statement]) -> None:
            items[:] = [s for s in items if s.kind != "label" or s.dest in self.labels]
            for stmt in items:
                if stmt.body:
                    prune(stmt.body)
                if stmt.other:
                    prune(stmt.other)

        prune(result)
        if pending:
            raise ReconstructionError(f"cannot place jump labels {sorted(pending)}")
        if result and result[-1].kind == "return" and not result[-1].rhs:
            # PUC compilers append a final empty return even after an
            # explicit one. The unreachable copy was removed by _label.
            pc = result[-1].pc
            if not (
                not self.native_pcs
                and 0 <= pc == len(self.code) - 2
                and pc + 1 in self.unreachable
                and self.code[pc].word == self.code[-1].word
            ):
                result.pop()
        return result
