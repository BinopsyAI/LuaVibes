"""Recover a private conditional callee and keep leading nil result positions."""

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct

WRITERS = [
    *(("puc", v) for v in ("5.1.5", "5.2.4", "5.3.6", "5.4.8", "5.5.0")),
    *(("lnum", v) for v in ("lnum32", "lnum32-float", "lnum64")),
    *(("luajit", v) for v in ("luajit-v2.0", "luajit-fr1", "luajit-v2.1")),
]


@pytest.fixture(params=WRITERS)
def compiler(request, mode):
    c = Compiler(*request.param, mode)
    c.provenance()
    return c


@pytest.fixture(params=["strip", "debug"])
def mode(request):
    return request.param


def confirm(compiler, source, driver):
    before = compiler.compile(source)
    rec = reconstruct(before, strict=True)
    assert grade(compiler, before, rec) == "exact", rec.source
    for body in source, rec.source:
        text = f"local function build(...)\n{body}\nend\n{driver}\n"
        assert execute(runtime(compiler), text.encode()) == (b"", b"")


def test_chosen_callee_can_be_the_last_saved_operand(compiler):
    source = """
    local check, first, other=...
    return function(a)
      a=check(a)
      return a and (0<a and first or other)(a)
    end
    """
    driver = """
    local log=""
    local function choose(a) log=log.."A";return a end
    local function yes(a) log=log.."Y";return false, a end
    local function no(a) log=log.."N";return nil, a end
    local run=build(choose,yes,no)
    local function expect(value,expected,...)
      assert(select('#',...) == 1 and (...)==value and log==expected)
      log=""
    end
    expect(nil,"A",run(nil))
    expect(false,"A",run(false))
    expect(false,"AY",run(1))
    expect(nil,"AN",run(0))
    expect(nil,"AN",run(-1))
    expect(nil,"AN",build(choose,false,no)(1))
    """
    confirm(compiler, source, driver)


def test_selected_callee_and_varargs(compiler):
    src = """
    local one, two=...
    return function(gate,...)
      return gate or (one or two)(gate,...)
    end
    """
    driver = """
    local calls=0
    local function record(gate,...)
      assert(not gate and select('#',...)==3 and (...)==7)
      calls=calls+1
      return true,nil,'tail'
    end
    local run=build(nil,record)
    local function check(value, ...)
      assert(select('#',...)==1 and (...)==value)
    end
    check(0,run(0))
    assert(calls==0)
    check(true,run(false,7,nil,false))
    check(true,run(nil,7,nil,false))
    assert(calls==2)
    """
    confirm(compiler, src, driver)


def test_saved_callee_is_evaluated_before_an_argument_mutates_it(compiler):
    src = """
    local one,two,other=...
    local function swap() one=other; return 3 end
    return function(v) return v and (one or two)(swap()) end
    """
    driver = """
    local function a(x) return x+1,2 end
    local function b(x) return x+10,2 end
    local run=build(a,nil,b)
    assert(run(false)==false)
    assert(run(true)==4)
    assert(run(true)==13)
    """
    confirm(compiler, src, driver)


@pytest.mark.parametrize("tail", ["", " , ...", ", finish()"])
def test_nil_prefix_before_short_circuit_return(compiler, tail):
    src = f"""
    local finish=...
    return function(x,y,z,...)
      finish()
      return nil,nil,x,y,z or 's'{tail}
    end
    """
    driver = (
        """
    local calls=0
    local run=build(function() calls=calls+1; return 7,nil end)
    local function check(want,...)
      assert(select('#',...)==WIDTH)
      local a,b,c,d,e,f,g=...
      assert(a==nil and b==nil and c==false and d==2 and e==want)
      assert(f==EXTRA and g==nil)
    end
    check('s',run(false,2,false,7,nil))
    check(0,run(false,2,0,7,nil))
    assert(calls==COUNT)
    """.replace("WIDTH", "7" if tail else "5")
        .replace("EXTRA", "7" if tail else "nil")
        .replace("COUNT", "4" if "finish" in tail else "2")
    )
    confirm(compiler, src, driver)
