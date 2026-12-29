"""A helper must fit alongside an entire closure environment of parameters."""

from __future__ import annotations

import pytest
from build_dialects import OUT
from targets import ARTIFACTS, RELEASES
from validate import execute

from luavibes import load, reconstruct


def _program(limit: int, full_frame: bool, fields: str) -> bytes:
    count = 200 if full_frame else min(125, limit)
    params = [f"p{i}" for i in range(max(limit, count))]
    direct = params[:count]
    inherited = params[count:]
    arguments = ["5", "nil", "7"] + ["1"] * (count - 3)
    captures = params
    touch = ""
    if count > limit:
        # Lua 5.1 allows 200 formals but only 60 captures. Touch every other
        # formal so the spill table has to reuse the last, writable parameter.
        captures = [*direct[: limit - 1], direct[-1]]
        touch = "p59 = " + "+".join(direct[limit - 1 : -1])

    body = f"""
        {touch}
        observe = function() return p0,p1,p2 end
        step = function(...)
            local t = {{{fields},...}}
            local a,b,c = p0,p1,p2
            p0,p1,p2 = p0+1,p2,nil
            {direct[-1]} = {direct[-1]}+1
            return t[2],t[3],t[4],a,b,c,{"+".join(captures[3:])}
        end
        p0 = p0+1
    """
    factory = f"function({','.join(direct)})\n{body}\nend"
    call = "make"
    if inherited:
        # A 255-upvalue closure needs at least two enclosing functions.
        factory = f"function({','.join(inherited)})\nreturn {factory}\nend"
        call += "(" + ",".join(["1"] * len(inherited)) + ")"
    return f"""
        select = nil
        local make = {factory}
        {call}({",".join(arguments)})
        print(observe())
        print(step(23,nil,29))
        print(observe())
        print(step(31,nil,37))
        print(observe())
    """.encode()


@pytest.mark.parametrize("version", [*RELEASES, "lnum32", "lnum64"])
@pytest.mark.parametrize("full_frame", [False, True])
@pytest.mark.parametrize(
    "fields,helpers",
    [
        ("1,x=4", 0),
        ("1,[p0]=4", 0),
        # The positional value follows a computed key and has a branch.
        # This still needs a helper alongside the full closure environment.
        ("[p0]=4,p0 and p1 or 1", 1),
    ],
)
def test_parameter_captures_at_limit(
    version: str, full_frame: bool, fields: str, helpers: int
) -> None:
    base = OUT / version if version.startswith("lnum") else ARTIFACTS / "x86_64" / version
    if not (base / "luac").is_file():
        pytest.skip("optional compiler")
    limit = 60 if version == "5.1" or version.startswith("lnum") else 255
    source = _program(limit, full_frame, fields)
    expected = (
        "6\tnil\t7\n"
        f"23\tnil\t29\t6\tnil\t7\t{limit - 2}\n"
        "7\t7\tnil\n"
        f"31\tnil\t37\t7\t7\tnil\t{limit - 1}\n"
        "8\tnil\tnil\n"
    ).encode()
    engine = [str(base / "lua"), "-"]
    assert execute(engine, source) == (expected, b"")
    for flags in ([], ["-s"]):
        compiler = [str(base / "luac"), *flags, "-o", "-", "-"]
        original = load(execute(compiler, source)[0])
        assert max(len(p.upvalues) for _, p in original.main.walk()) == limit
        result = reconstruct(original)
        assert result.generated_functions == helpers
        rebuilt = execute(compiler, result.source.encode())[0]
        assert execute(engine, rebuilt) == (expected, b"")
