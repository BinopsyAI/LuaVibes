"""Verify independent captures when an old function slot later holds a nullable value."""

from __future__ import annotations

import pytest
from check_patterns import grade, runtime
from pattern_compilers import Compiler
from validate import execute

from luavibes import reconstruct


@pytest.fixture(params=["5.1.5", "lnum32", "lnum32-float", "lnum64"])
def writer(request, mode):
    release = request.param
    compiler = Compiler("puc" if release == "5.1.5" else "lnum", release, mode)
    compiler.provenance()
    return compiler


@pytest.fixture(params=["strip", "debug"])
def mode(request):
    return request.param


def compare(writer, src, driver, *, exact=True):
    chunk = writer.compile(src)
    rec = reconstruct(chunk, strict=True)
    if exact:
        assert rec.generated_functions == 0
        assert grade(writer, chunk, rec) == "exact", rec.source
    for body in src, rec.source:
        code = f"local function factory()\n{body}\nend\nlocal create=factory()\n{driver}\n"
        assert execute(runtime(writer), code.encode()) == (b"", b"")


@pytest.mark.parametrize(
    "middle",
    [
        "if mode==1 then v=read(3).a elseif mode==2 then v=read(4).b end",
        "if mode==1 then v=read(3).a end",
    ],
)
def test_callback_siblings_and_terminal_nil_join(writer, middle):
    src = f"""
    return function(read, mode)
      local out={{}}
      do
        local f=function(x) return read(x) end
        out.first=function() return f(1) end
        out.second=function() return f(2) end
      end
      local v=nil
      {middle}
      out.last=function() return v end
      return out
    end
    """
    driver = """
    local calls={}
    local function read(k)
      calls[#calls+1]=k
      if k==1 then return false,1,nil end
      if k==2 then return 2,false end
      if k==3 then return {a=false} end
      return {b=calls}
    end
    local a,b,c=create(read,0),create(read,1),create(read,2)
    assert(a.last()==nil and b.last()==false)
    assert(c.last()==EXPECTED)
    local function check(...)
      assert(select('#',...)==3)
      local p,q,r=...
      assert(p==false and q==1 and r==nil)
    end
    check(b.first())
    local x,y=c.second()
    assert(x==2 and y==false)
    assert(a.last()==nil and b.last()==false and c.last()==EXPECTED)
    assert(calls[1]==3 and calls[#calls-1]==1 and calls[#calls]==2)
    """.replace("EXPECTED", "calls" if "elseif" in middle else "nil")
    compare(writer, src, driver)


def test_two_closed_tables_and_a_later_mutable_nil(writer):
    src = """
    return function(left, right)
      local out={}
      if left then
        local saved={}
        out.first=function(a) saved.key=a; return saved end
      end
      if right then
        local saved={}
        out.second=function(a) saved.key=a; return saved end
      end
      local value=nil
      out.last=function(a) value=a; return value end
      return out
    end
    """
    driver = """
    local a,b=create(true,true),create(false,true)
    assert(b.first==nil)
    local left,right=a.first(false),a.second(3)
    assert(left~=right and left.key==false and right.key==3)
    assert(a.last(left)==left and b.last(right)==right)
    assert(a.first(nil)==left and left.key==nil and right.key==3)
    assert(a.second(false)==right and right.key==false)
    assert(a.last(false)==false and b.last(0)==0)
    """
    compare(writer, src, driver)


def test_reassigned_binding_and_loop_local_keep_separate_cells(writer):
    src = """
    return function(read)
      local out={}
      do
        local f=function() return read(1) end
        out.save=function() return f() end
        out.put=function(g) f=g end
      end
      for i=1,3 do
        local value=nil
        if i>1 then value=i end
        out[i]=function(v) local old=value; value=v;return old end
      end
      local last
      out.last=function(v) local old=last; last=v;return old end
      last=read(2)
      return out
    end
    """
    driver = """
    local a=create(function(x) return x*2 end)
    assert(a.save()==2 and a[1](7)==nil and a[2](false)==2 and a[3](0)==3)
    a.put(function() return 'changed' end)
    assert(a.last(nil)==4 and a.save()=='changed')
    assert(a[1](9)==7 and a[2](9)==false and a[3](9)==0 and a.last('x')==nil)
    """
    compare(writer, src, driver, exact=False)
