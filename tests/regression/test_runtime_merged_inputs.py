"""Exercise assignment hints for joined input origins and mutable captures."""

import pytest
from pattern_compilers import Compiler
from runtime_inputs import suggest


@pytest.fixture(
    params=[
        ("puc", "5.1.5"),
        ("puc", "5.4.8"),
        ("puc", "5.5.0"),
        ("luajit", "luajit-v2.1"),
    ]
)
def compiler(request):
    return Compiler(*request.param, "strip")


def test_store_through_merged_receiver_preserves_the_other_input(compiler):
    chunk = compiler.compile("""return function(t,u,cond,value)
        local receiver
        if cond then receiver=t else receiver=u end
        receiver.child=value
        return t.child.score+u.child.score
    end""")
    for row in suggest(chunk, "main.0"):
        t, u, _, value = row["args"]
        assert type(t["child"]["score"]) is int
        assert type(u["child"]["score"]) is int
        assert type(value["score"]) is int


def test_untracked_branch_does_not_make_a_store_definite(compiler):
    chunk = compiler.compile("""return function(t,cond,value)
        local receiver
        if cond then receiver=t else receiver={} end
        receiver.child=value
        return t.child.score+1
    end""")
    for row in suggest(chunk, "main.0"):
        t, _, value = row["args"]
        assert type(t["child"]["score"]) is int
        assert type(value["score"]) is int


def test_possible_store_does_not_discard_an_earlier_definite_store(compiler):
    chunk = compiler.compile("""return function(t,u,cond,first,second)
        local receiver
        if cond then receiver=t else receiver=u end
        t.child=first
        receiver.child=second
        return t.child.score+u.child.score
    end""")
    for row in suggest(chunk, "main.0"):
        t, u, _, first, second = row["args"]
        assert t == {}
        assert type(u["child"]["score"]) is int
        assert type(first["score"]) is int
        assert type(second["score"]) is int


@pytest.mark.parametrize("follow", [False, True])
def test_conditional_upvalue_store_preserves_initial_capture(compiler, follow):
    result = "function() return cell.score+1 end" if follow else "cell.score+1"
    chunk = compiler.compile(f"""local cell={{}}
    return function(cond,replacement)
        if cond then cell=replacement end
        return {result}
    end""")
    for row in suggest(chunk, "main.0", invoke_return=follow):
        _, replacement = row["args"]
        (initial,) = row["captures"]
        assert type(initial["score"]) is int
        assert type(replacement["score"]) is int


def test_definite_upvalue_store_replaces_initial_capture(compiler):
    chunk = compiler.compile("""local cell={}
    return function(replacement)
        cell=replacement
        return cell.score+1
    end""")
    row = suggest(chunk, "main.0", count=1)[0]
    assert row["captures"] == [1]
    assert type(row["args"][0]["score"]) is int


def test_store_through_conditional_upvalue_preserves_each_initial_field(compiler):
    chunk = compiler.compile("""local cell, old={}, {}
    return function(cond,replacement,value)
        old=cell
        if cond then cell=replacement end
        cell.child=value
        return old.child.score+replacement.child.score
    end""")
    for row in suggest(chunk, "main.0"):
        _, replacement, value = row["args"]
        assert any(isinstance(item, dict) and "child" in item for item in row["captures"])
        assert type(replacement["child"]["score"]) is int
        assert type(value["score"]) is int


@pytest.mark.parametrize("version", ["5.2.4", "5.3.6"])
@pytest.mark.parametrize("dynamic_key", [False, True])
def test_numeric_upvalue_table_field_links_replacement_input(version, dynamic_key):
    compiler = Compiler("puc", version, "strip")
    declaration = "local k=1" if dynamic_key else ""
    key = "k" if dynamic_key else "1"
    chunk = compiler.compile(f"""local cell={{}}
    return function(value)
        {declaration}
        cell[{key}]=value
        return cell[{key}].score+1
    end""")
    for row in suggest(chunk, "main.0"):
        (value,) = row["args"]
        assert row["captures"] == [{}]
        assert type(value["score"]) is int
