"""Exercise explicit data-table prototypes in the disposable comparison guest."""

from __future__ import annotations

import json
import os

import check_runtime
import pytest
from check_runtime import evaluate, read_vectors
from runtime_compare import (
    Fixtures,
    Input,
    Invocation,
    Pair,
    compare,
    completed_steps,
    outcome,
    packet,
)
from runtime_vm import Reply, run_guest


def test_prototypes_setting_is_boolean_and_local_to_one_vector() -> None:
    rows = read_vectors(
        b'[{"args":[],"table_prototypes":true},{"args":[]},{"args":[],"table_prototypes":false}]'
    )
    assert rows[0]["fixtures"] == Fixtures(table_prototypes=True)
    assert all("fixtures" not in row for row in rows[1:])
    with pytest.raises(ValueError, match="duplicate JSON key"):
        read_vectors(b'[{"args":[],"table_prototypes":true,"table_prototypes":false}]')


@pytest.mark.parametrize("invalid", [None, 0, 1, "true", [], {}])
def test_prototypes_reject_non_boolean_input(invalid: object) -> None:
    raw = json.dumps([{"args": [], "table_prototypes": invalid}]).encode()
    with pytest.raises(ValueError, match="table_prototypes"):
        read_vectors(raw)
    with pytest.raises(ValueError, match="table_prototypes"):
        Fixtures(table_prototypes=invalid)


def test_prototypes_require_explicit_substitutes_on_execution_packets() -> None:
    body = b"return 1"
    with pytest.raises(ValueError, match="substitute"):
        packet("T", body, [], fixtures=Fixtures(table_prototypes=True))
    with pytest.raises(ValueError):
        packet("C", body, [], substitutes="nil", fixtures=Fixtures(table_prototypes=True))
    assert packet(
        "T", body, [], substitutes="nil", fixtures=Fixtures(table_prototypes=True)
    ) != packet("T", body, [], substitutes="nil")


def test_evaluate_applies_opt_in_to_both_execution_packets(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = b'[{"args":[],"table_prototypes":true},{"args":[]}]'
    rows = read_vectors(raw)
    pair = Pair("lua54", b"\x1bLua", b"return 1", module=True)
    original, recovered = pair.packets(
        [], substitutes="nil", fixtures=Fixtures(table_prototypes=True)
    )
    ordinary = pair.packets([], substitutes="nil")
    sent: list[tuple[bytes, bytes]] = []

    def fake_execute(profile: str, pairs: list[tuple[bytes, bytes]]) -> list[tuple[Reply, Reply]]:
        assert profile == pair.profile
        sent.extend(pairs)
        return [(Reply(0, b"ok|1:i1"), Reply(0, b"ok|1:i1")) for _ in pairs]

    monkeypatch.setattr(check_runtime, "check_transport", lambda profile: None)
    monkeypatch.setattr(check_runtime, "execute_pairs", fake_execute)
    with pytest.raises(ValueError, match="substitute"):
        evaluate(pair, rows, samples=2)
    report = evaluate(pair, rows, samples=2, substitutes="nil")
    assert report["grade"] == "behavior-match"
    assert report["vectors"][0]["fixtures"]["table_prototypes"] is True
    assert not report["vectors"][1].get("fixtures", {}).get("table_prototypes", False)
    assert sent == [
        (original, recovered),
        ordinary,
        (recovered, original),
        ordinary[::-1],
    ]


if os.environ.get("LUAVIBES_TEST_KVM") == "1":

    def _program(
        body: str, args: list[object] | None = None, *, enabled: bool = True, **options
    ) -> bytes:
        source = ("return function(t,a,p,m) " + body + " end").encode()
        return packet(
            "S",
            source,
            [] if args is None else args,
            substitutes="nil",
            fixtures=Fixtures(table_prototypes=True) if enabled else None,
            **options,
        )

    @pytest.mark.parametrize("profile", ["lua51", "lua54", "luajit-fr1"])
    def test_data_lookup_preserves_input_and_metadata_identity(profile: str) -> None:
        (row,) = read_vectors(b'[[{"weight":false},{"$ref":1},{"weight":7},{"label":"model"}]]')
        body = """
            local initially_plain = getmetatable(t) == nil
            local empty = {}
            setmetatable(t,empty)
            local empty_ok = getmetatable(a) == empty
            m.__index = p
            local set_ok = setmetatable(a,m) == t
            local inherited_metadata = getmetatable(t) == m and getmetatable(a).label == "model"
            local shadow = t.weight
            t.weight = nil
            local inherited = a.weight
            p.weight = 9
            local updated = t.weight
            a.weight = 12
            local independent = p.weight == 9 and t.weight == 12
            setmetatable(a,nil)
            return initially_plain, empty_ok, set_ok, inherited_metadata, shadow, inherited,
                   updated, independent, getmetatable(t) == nil, t.weight, p.weight
        """
        first, control, disabled = run_guest(
            profile,
            [
                _program(body, row["args"]),
                _program(body, row["args"]),
                _program(body, row["args"], enabled=False),
            ],
        )
        assert [outcome(reply) for reply in (first, control, disabled)] == ["ok", "ok", "blocked"]
        number = "i" if profile == "lua54" else "d"
        expected = f"ok|11:t,t,t,t,f,{number}7,{number}9,t,t,{number}12,{number}9|"
        assert first.output.startswith(expected.encode())
        assert compare(first, control) == "behavior-match"

    def test_table_metadata_and_parent_are_observed_even_with_equal_return_values() -> None:
        def run(body: str) -> bytes:
            return _program(body, [{}, {}, {}, {}])

        attach = "m.__index=p; setmetatable(t,m); "
        same_value = [
            (attach + "t.field=1", attach + "t.field=2"),
            (attach + "m.label=1", attach + "m.label=2"),
            (
                "local parent={}; setmetatable(t,{__index=parent}); parent.field=1",
                "local parent={}; setmetatable(t,{__index=parent}); parent.field=2",
            ),
            (attach, ""),
            ("setmetatable(t,{__index=p})", "setmetatable(t,{__index=a})"),
            ("setmetatable(t,{})", ""),
        ]
        plans = [run(body + "\nreturn 1") for pair in same_value for body in pair]
        replies = run_guest("lua54", plans)
        assert all(outcome(reply) == "ok" for reply in replies)
        for first, second in zip(replies[::2], replies[1::2], strict=True):
            assert compare(first, second) == "behavior-mismatch"

    def test_shared_metadata_changes_apply_to_both_objects() -> None:
        body = """
            local metadata = {__index={field=3}}
            setmetatable(t, metadata)
            setmetatable(a, metadata)
            local same = getmetatable(t) == getmetatable(a)
            local first = a.field
            metadata.__index = {field=7}
            local left, right = t.field, a.field
            metadata.__index = nil
            return same, first, left, right, t.field, a.field
        """
        (reply,) = run_guest("lua54", [_program(body, [{}, {}])])
        assert outcome(reply) == "ok"
        assert reply.output.startswith(b"ok|6:t,i3,i7,i7,n,n")

    def test_repeated_calls_see_existing_metadata_and_updated_parent() -> None:
        body = """
            local meta = getmetatable(t)
            if meta == nil then
                setmetatable(t,{__index={x=1}})
            else
                meta.__index.x = meta.__index.x + 1
            end
            return t.x
        """
        (reply,) = run_guest("lua54", [_program(body, [{}], repeats=3)])
        assert outcome(reply) == "ok"
        assert [step.split(b"|", 1)[0] for step in completed_steps(reply)] == [
            b"1:i1",
            b"1:i2",
            b"1:i3",
        ]

    def test_later_invocation_observes_parent_of_an_earlier_result() -> None:
        source = """
            local parent = {}
            local value = setmetatable({}, {__index=parent})
            return value, function() parent.field = REPLACEMENT; return 0 end
        """
        options = {"invoke": (Invocation((), 2),)}
        first, control, changed = run_guest(
            "lua54",
            [_program(source.replace("REPLACEMENT", n), **options) for n in ("1", "1", "2")],
        )
        assert [outcome(reply) for reply in (first, control, changed)] == ["ok"] * 3
        assert completed_steps(first)[0] == completed_steps(changed)[0]
        assert compare(first, control) == "behavior-match"
        assert compare(first, changed) == "behavior-mismatch"

    def test_disallowed_metadata_and_non_data_tables_do_not_complete() -> None:
        invalid_metadata = [
            "return setmetatable({}, {__index=function() return 1 end})",
            "return setmetatable({}, {__index=1})",
            "return setmetatable({}, {__newindex={}})",
            "return setmetatable({}, {__len=function() return 1 end})",
            "local m={__index={}}; local x=setmetatable({},m); m.__index=1; return x.field",
        ]
        replies = run_guest("lua54", [_program(body) for body in invalid_metadata])
        assert [outcome(reply) for reply in replies] == ["blocked"] * len(invalid_metadata)

        blocked = [
            ("return getmetatable(t)", [Input.ENVIRONMENT]),
            ("return setmetatable(t,{})", [Input.ENVIRONMENT]),
            ("return getmetatable(t)", [Input.OBJECT]),
            ("return getmetatable(math)", []),
            ("return setmetatable(math,{})", []),
            ("return setmetatable({}, math)", []),
            ("return setmetatable({}, {__index=math})", []),
            ('return getmetatable("sample")', []),
            ("return getmetatable(42)", []),
            ("return debug", []),
        ]
        replies = run_guest(
            "lua54", [_program(body, args, libraries=True) for body, args in blocked]
        )
        assert [outcome(reply) for reply in replies] == ["blocked"] * len(blocked)

    def test_recorders_observe_prototype_state_at_callback_time() -> None:
        body = """
            local parent = {field=0}
            setmetatable(t,{__index=parent})
            parent.field = REPLACEMENT
            a(t)
            parent.field = 0
            return 1
        """
        first, control, changed = run_guest(
            "lua54",
            [
                _program(body.replace("REPLACEMENT", n), [{}, Input.RETURN_NIL])
                for n in ("1", "1", "2")
            ],
        )
        assert [outcome(reply) for reply in (first, control, changed)] == ["ok"] * 3
        assert compare(first, control) == "behavior-match"
        assert compare(first, changed) == "behavior-mismatch"

    def test_ordered_setters_are_visible_to_comparison() -> None:
        first = "setmetatable(t,{label=1}); setmetatable(a,{label=2}); return 0"
        reversed_order = "setmetatable(a,{label=2}); setmetatable(t,{label=1}); return 0"
        replies = run_guest(
            "lua54", [_program(body, [{}, {}]) for body in (first, first, reversed_order)]
        )
        assert [outcome(reply) for reply in replies] == ["ok"] * 3
        assert compare(replies[0], replies[1]) == "behavior-match"
        assert compare(replies[0], replies[2]) == "behavior-mismatch"

    def test_prototype_parent_data_uses_existing_depth_budget() -> None:
        body = """
            local parent = {}
            setmetatable(t,{__index=parent})
            local current = parent
            for i=1,40 do
                current.child = {}
                current = current.child
            end
            return t
        """
        (reply,) = run_guest("lua54", [_program(body, [{}])])
        assert outcome(reply) == "unsupported"

    def test_prototype_setter_has_a_bounded_event_budget() -> None:
        body = """
            t.calls = (t.calls or 0) + 1
            local meta = getmetatable(t) or {__index={x=1}}
            local count = t.calls == 4 and LAST or 16
            for i=1,count do
                setmetatable(t,meta)
            end
            return t.x
        """
        ordinary, limited = run_guest(
            "lua54",
            [_program(body.replace("LAST", last), [{}], repeats=4) for last in ("16", "17")],
        )
        assert outcome(ordinary) == "ok"
        assert len(completed_steps(ordinary)) == 4
        assert outcome(limited) == "event-limit"

    def test_parent_chain_respects_nearest_field_and_cyclic_data_alias() -> None:
        body = """
            local grandparent = {field=7}
            local parent = setmetatable({extra=2},{__index=grandparent})
            local meta = {__index=parent, owner=t}
            setmetatable(t,meta)
            local first, extra = t.field, t.extra
            parent.field = false
            local shadow = t.field
            parent.field = nil
            return first, extra, shadow, t.field, getmetatable(t).owner == t
        """
        (reply,) = run_guest("lua54", [_program(body, [{}])])
        assert outcome(reply) == "ok"
        assert reply.output.startswith(b"ok|5:i7,i2,f,i7,t|")

    def test_original_bytecode_and_recovered_text_share_opt_in_model() -> None:
        body = b"local t,p=...;setmetatable(t,{__index=p});return t.option"
        (compiled,) = run_guest("lua54", [packet("C", body, [])])
        assert compiled.status == 0 and compiled.output.startswith(b"\x1bLua")
        pair = Pair("lua54", compiled.output, body, module=True)
        (row,) = read_vectors(b'[{"args":[{},{"option":"blue"}],"table_prototypes":true}]')
        packets = pair.packets(row["args"], substitutes="nil", fixtures=row["fixtures"])
        original, source = run_guest("lua54", list(packets))
        assert original.output.startswith(b"ok|1:s626c7565|")
        assert compare(original, source) == "behavior-match"

    def test_missing_metadata_is_unsupported_and_explicit_nil_detaches() -> None:
        invalid, detached = run_guest(
            "lua54",
            [
                _program("return setmetatable(t)", [{}]),
                _program("setmetatable(t,{}); return setmetatable(t,nil)==t", [{}]),
            ],
        )
        assert outcome(invalid) == "unsupported"
        assert detached.output.startswith(b"ok|1:t|")
