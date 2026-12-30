"use strict";
(() => {
  const get = id => document.getElementById(id);
  const doc = JSON.parse(get("data").textContent);
  const functions = new Map(doc.frames.map(f => [f.path, f]));
  const source = doc.source ? doc.source.slice(0,-1).split("\n") : [];
  const allSource=doc.frames.flatMap(f=>f.sourceRows).sort((a,b)=>a.generated_line-b.generated_line);
  const version = /^\d/.test(doc.version) ? "Lua " + doc.version : doc.version;
  const tabs = ["Bytecode","Source","Flow","Constants","Calls","Locals"];
  if(doc.patterns)tabs.splice(2,0,"Patterns");
  const plural = (n, word) => n.toLocaleString("en-US")+" "+word+(n===1 ? "" : "s");
  const str = x => x === null || x === undefined ? "–" : String(x);
  const hex = x => "0x"+x.toString(16);
  const lo = s => String(s).toLowerCase();
  const small = () => window.matchMedia("(max-width:1000px)").matches;
  function element(tag, cls, text, parent) {
    const el=document.createElement(tag);
    if(cls)el.className=cls;
    if(text!==undefined)el.textContent=str(text);
    if(parent)parent.append(el);
    return el;
  }
  function button(parent, title, action, cls="pill") {
    const b=element("button",cls,title,parent);
    b.type="button";
    b.addEventListener("click",e=>{e.stopPropagation();action()});
    return b;
  }
  function status(text) {
    get("status").textContent=text;
    get("status").hidden=!text;
  }
  function drawer(panel) {
    get("nav").classList.toggle("open",panel==="nav");
    get("detail").classList.toggle("open",panel==="detail");
    get("shade").hidden=!panel;
  }
  function pair(parent,k,v) {
    const div=element("div","two",undefined,parent);
    element("span","",k,div);
    element("b","",v,div);
  }
  function panel(parent,label) {
    const part=element("section","panel",undefined,parent);
    if(label)element("h3","",label,part);
    return part;
  }
  const byKey=(items,prop)=>{
    const index=new Map();
    for(const row of items){
      if(!index.has(row[prop]))index.set(row[prop],[]);
      index.get(row[prop]).push(row);
    }
    return index;
  };
  const history=[];
  let frame, pc=1, tab="Bytecode", page=0, perPage=100, selected=null;
  let refs, targets, pool, lines, block, patterns, patternIndex, shown=[], sourceLine;
  function resetFrame(path){
    frame=functions.get(path);
    refs=byKey(frame.refs,"pc");
    targets=byKey(frame.refs,"target");
    pool=new Map(frame.pool.map(v=>[v.id,v]));
    lines=byKey(frame.sourceRows,"pc");
    patterns=[...(frame.patterns||[])];
    patternIndex=byKey(patterns,"pc");
    if(path==="main"&&doc.patterns?.program.status==="observed"){
      const group=doc.patterns.program;
      const count=group.alternatives.length;
      patterns.unshift({
        level:group.ambiguous?"ambiguous":"example",
        sources:group.alternatives.map(item=>item.source),
        detail:count===1?"One reference example matches the complete decoded program.":
          plural(count,"source form")+" match the complete decoded program.",
        pc:null
      });
    }
    block=[];
    for(const b of frame.flow?.blocks||[])
      for(let i=b.start_pc;i<=b.end_pc;i++)block[i]=b;
    get("current").textContent=frame.name ? frame.path+" · "+frame.name : frame.path;
    get("signature").textContent=[
      plural(frame.rows.length,"word"),plural(frame.params,"parameter"),plural(frame.stack,"slot"),
      plural(frame.upvalues,"upvalue")
    ].join("  ·  ");
    get("pc").max=frame.rows.length;
    get("pc").value=1;
    get("fnTotal").textContent=doc.frames.length;
    sourceLine=null;
    drawTree();
  }
  function remember(){
    if(history.length>=200)history.shift();
    history.push({
      path:frame.path,pc,tab,page,selected,sourceLine,query:get("query").value,
      top:view.scrollTop,left:view.scrollLeft,detailTop:get("details").scrollTop,
      treeQuery:get("filter").value,treeTop:get("tree").scrollTop,
    });
    get("back").disabled=false;
  }
  function open(path,number=1,mode="Bytecode",restore=null,line=null){
    const f=functions.get(path);
    if(!f||!Number.isSafeInteger(number)||number<1||number>f.rows.length){
      status("Select a PC from 1 to "+frame.rows.length+".");
      return;
    }
    if(!restore && (path!==frame.path||pc!==number||tab!==mode||(line&&line!==sourceLine)))remember();
    if(restore)get("filter").value=restore.treeQuery;
    if(path!==frame.path)resetFrame(path);
    else if(restore)drawTree();
    pc=number;tab=mode;page=restore?.page??0;selected=restore?.selected??null;
    sourceLine=restore?restore.sourceLine:line||sourceLine;
    get("query").value=restore?.query??"";
    status("");drawer();draw(!restore);
    if(restore){
      view.scrollTop=restore.top;
      view.scrollLeft=restore.left;
      get("details").scrollTop=restore.detailTop;
      get("tree").scrollTop=restore.treeTop;
    }
  }
  function fromFragment(){
    if(!location.hash)return null;
    const query=new URLSearchParams(location.hash.slice(1));
    const path=query.get("function")??doc.frames[0].path;
    const target=functions.get(path),mode=query.get("view")??"Bytecode";
    const raw=query.get("pc")??"1", number=Number(raw);
    if(!target||!tabs.includes(mode)||!/^\d+$/.test(raw)||
       !Number.isSafeInteger(number)||number<1||number>target.rows.length)return null;
    const line=Number(query.get("line"));
    const row=target.sourceRows.find(r=>r.generated_line===line&&r.pc===number);
    return {path,number,mode,row};
  }
  function drawTree(){
    const tree=get("tree"), query=lo(get("filter").value.trim());
    tree.replaceChildren();
    const matches=doc.frames.filter(f=>lo(f.path+" "+(f.name||"")+" "+(f.number||"")).includes(query));
    let start=Math.max(0,matches.indexOf(frame)-75);
    function fill(){
      tree.replaceChildren();
      if(start>0)button(tree,"Previous functions",()=>{start=Math.max(0,start-150);fill()});
      const end=Math.min(start+150,matches.length);
      for(const f of matches.slice(start,end)){
        const b=button(tree,"",()=>{
          const start=tab==="Source" ? f.sourceRows.find(r=>r.pc!==null)?.pc : 1;
          open(f.path,start??1,tab);
        },"fn");
        b.style.paddingLeft=Math.min(6+f.path.split(".").length*7,54)+"px";
        b.setAttribute("aria-current",String(f===frame));
        b.title=f.path+(f.name?" · "+f.name:"")+" · "+plural(f.rows.length,"word");
        element("b","",f.name||f.path,b);
        element("small","",f.rows.length,b);
      }
      if(end<matches.length)button(tree,"More functions",()=>{start=end;fill();tree.scrollTop=0});
      if(!matches.length)element("p","muted","No matching functions",tree);
    }
    fill();
    const active=tree.querySelector("[aria-current=true]");
    if(active)tree.scrollTop=Math.max(0,active.offsetTop-tree.offsetTop-tree.clientHeight/2);
  }
  function getSource(number){
    // A single native PC can occur in several inlined lexical contexts.
    if(sourceLine?.function===frame.path && sourceLine.pc===number)return sourceLine;
    return lines.get(number)?.[0] || frame.sourceRows.find(l=>
      l.pc!==null && ((l.start_pc<=number && number<=l.end_pc)||l.related_pcs.includes(number)));
  }
  function showRef(target){
    selected=target;
    inspect();
    get("details").querySelector(".uses")?.scrollIntoView({block:"nearest"});
  }
  function chips(parent,items,action,limit=36){
    if(!items.length)return;
    const list=element("div","chips",undefined,parent);
    let at=0;
    function more(){
      const stop=Math.min(at+limit,items.length);
      while(at<stop){
        const t=items[at++];
        const b=button(list,t,()=>action(t));
        if(t===selected)b.classList.add("on");
      }
      if(at<items.length){
        const reveal=button(list,"Show more ("+(items.length-at)+")",()=>{
          reveal.remove();
          more();
        },"inline");
      }
    }
    more();
  }
  function jumpList(parent,uses,preferred=null){
    const places=new Set(uses);
    const order=places.delete(preferred)?[preferred,...places]:[...places];
    chips(parent,order.map(x=>"PC "+x),v=>open(frame.path,Number(v.slice(3))));
  }
  function inspect(){
    const row=frame.rows[pc-1], details=get("details");
    details.replaceChildren();
    get("pc").value=pc;
    get("pcBadge").textContent="PC "+pc;
    const main=panel(details);
    element("div","name",row.name,main);
    element("p","muted",row.comment||"No resolved operands",main);
    for(const hint of doc.hints.filter(v=>v.function===frame.path&&v.pc===pc)){
      const section=panel(details,"Suggested name");
      pair(section,"R"+hint.register,hint.name);
      element("p","muted",hint.reason,section);
    }
    for(const fact of patternIndex.get(pc)||[]){
      const group=panel(details,"Compiler evidence");
      element("p","",fact.detail,group);
      element("p","muted","Reference examples for "+doc.patterns.profile,group);
      for(const id of [fact.probe,fact.contrast])element("pre","",doc.patterns.probes[id].source,group);
      element("div","muted",fact.signature,group);
    }
    const loc=panel(details,"Location");
    pair(loc,"Offset",hex(row.offset));
    pair(loc,"Source line",row.line);
    pair(loc,"Format",row.mode);
    element("div","code",row.raw.match(/../g).join(" "),loc).title="Bytes in file order";
    const address=new URLSearchParams({function:frame.path,pc:String(pc),view:tab});
    if(sourceLine?.function===frame.path&&sourceLine.pc===pc)
      address.set("line",String(sourceLine.generated_line));
    const bookmark=element("a","inline bookmark","Link to this location",loc);
    bookmark.href="#"+address;
    bookmark.title="Open or copy this local function, instruction and view";
    if(row.owner!==null)button(loc,"Owner at PC "+row.owner,()=>open(frame.path,row.owner),"inline");
    if(row.child && functions.has(row.child))button(loc,"Open "+row.child+" →",()=>open(row.child),"inline");
    const list=refs.get(pc)||[];
    const refsHere=[...new Set(list.map(r=>r.target).filter(t=>/^(GC|K|U|R|B)\d+$/.test(t)))];
    if(refsHere.length){
      const items=panel(details,"References");
      const grouped=list.map(r=>r.successors?{...r,role:(r.scratch?"scratch write":"write")+" ("+r.successors.map(e=>e.kind+" to PC "+e.target).join(" or ")+")"}:
        r.successor_pc?{...r,role:(r.scratch?"scratch write":"write")+" ("+r.condition+" to PC "+r.successor_pc+")"}:
        r.scratch?{...r,role:"scratch write"+(r.condition?" ("+r.condition+" only)":"")}:
        r.condition==="integer-or-fallthrough"?{...r,role:"write (integer setup or fallthrough)"}:
        r.condition==="specialized"?{...r,role:"write (specialized path only)"}:
        r.may_close?{...r,role:"read (may close)"}:r);
      for(const [role,words]of byKey(grouped,"role")){
        if(role==="capture"){
          element("p","muted","Captures",items);
          for(const r of words){
            const binding=element("div","binding",undefined,items);
            button(binding,r.target,()=>showRef(r.target));
            element("span","","→ "+r.child+".U"+r.slot,binding);
            button(binding,"PC "+r.binding_pc,()=>open(frame.path,r.binding_pc),"inline");
            if(r.binding_label)element("small","muted",r.binding_label,binding);
          }
          continue;
        }
        const ids=[...new Set(words.map(w=>w.target).filter(v=>refsHere.includes(v)))];
        if(!ids.length)continue;
        const condition=role==="call" && words.some(w=>w.condition==="generic")?" (generic path only)":"";
        element("p","muted",role[0].toUpperCase()+role.slice(1)+condition,items);
        chips(items,ids,showRef);
      }
    }
    const focus=selected||refsHere.find(t=>pool.has(t));
    if(focus){
      const info=panel(details,focus+" references");
      info.classList.add("uses");
      const data=pool.get(focus);
      if(data){
        element("div","code",data.display,info);
        if(data.hex!=null){
          const raw=element("details","",undefined,info);
          element("summary","muted",plural(data.hex.length/2,"byte"),raw);
          element("div","hash",data.hex,raw);
        }
      }
      jumpList(info,(targets.get(focus)||[]).map(x=>x.pc),pc);
    }
    const active=block[pc];
    if(active){
      const flow=panel(details,"Control flow");
      pair(flow,"Block",active.start_pc+"–"+active.end_pc);
      if(!active.reachable)element("p","muted","Unreachable from entry",flow);
      if(active.may_exit && active.successors.length)
        element("p","muted","A Lua callee exits this frame. A C callee resumes at the indicated successor.",flow);
      for(const e of frame.flow.edges.filter(e=>e.source===active.start_pc)){
        button(flow,e.kind+" → "+e.target,()=>open(frame.path,e.target,tab==="Flow"?"Flow":"Bytecode"));
      }
      if(!active.successors.length)element("p","muted","No successor",flow);
      if(active.predecessors.length){
        element("p","muted","Incoming blocks",flow);
        jumpList(flow,active.predecessors);
      }
      if(row.region_end!==null)pair(flow,"Loop hint",row.region_end);
    }
    const link=getSource(pc);
    if(link){
      const code=panel(details,"Recovered source");
      element("pre","",source[link.generated_line-1],code);
      button(code,"Line "+link.generated_line+" →",()=>open(frame.path,link.pc,"Source",null,link),"inline");
      const others=frame.sourceRows.filter(r=>r!==link && r.pc!==null &&
        (r.pc===pc || (r.start_pc<=pc && pc<=r.end_pc) || r.related_pcs.includes(pc)));
      if(others.length){
        element("p","muted","Also mapped to this PC",code);
        const at=new Map(others.map(r=>["Line "+r.generated_line,r]));
        chips(code,[...at.keys()],label=>{
          const line=at.get(label);
          open(frame.path,line.pc,"Source",null,line);
        });
      }
    }
    if(tab!=="Bytecode"){
      const box=panel(details);
      button(box,"View instruction "+pc+" →",()=>open(frame.path,pc),"inline");
    }
  }
  const view=get("view");
  function choose(n){
    if(n!==pc)remember();
    pc=n;
    sourceLine=getSource(pc);
    selected=null;
    inspect();
    get("details").scrollTop=0;
    for(const el of view.querySelectorAll("[data-pc]"))
      el.setAttribute("aria-selected",String(Number(el.dataset.pc)===pc));
    if(small())drawer("detail");
  }
  function table(className,labels){
    const node=element("table",className,undefined,view);
    const row=node.createTHead().insertRow();
    for(const label of labels){
      const th=element("th","",label,row);
      th.scope="col";
    }
    return node.createTBody();
  }
  function cell(row,text,cls=""){
    const td=row.insertCell();
    td.className=cls;
    td.textContent=str(text);
    return td;
  }
  function pick(row,n){
    row.dataset.pc=n;
    row.setAttribute("aria-selected",String(pc===n));
    row.tabIndex=0;
    row.onclick=()=>choose(n);
    row.onkeydown=e=>{
      if(e.target===row && e.key==="Enter")choose(n);
    };
  }
  function pcCell(tr,n,path=frame.path,line=null){
    const td=cell(tr,"","num");
    if(n===null){td.textContent="–";return}
    button(td,n,()=>open(path,n,"Bytecode",null,line),"inline");
  }
  function instructions(items){
    const t=table("instr",["PC","Line","Operation","Operands","Details"]);
    for(const r of items){
      const tr=t.insertRow();
      pick(tr,r.pc);
      cell(tr,r.pc,"num");
      cell(tr,r.line,"num");
      const type=r.target!==null?"jump":/CALL|RET/.test(r.name)?"call":"";
      cell(tr,r.name,"mn "+type);
      cell(tr,r.operands,"arg");
      cell(tr,r.comment,"comment");
      tr.title=hex(r.offset)+"  "+r.raw;
    }
  }
  function sourceView(items){
    const t=table("src",["Line","PC","Function","Recovered Lua"]);
    for(const r of items){
      const tr=t.insertRow();
      if(r.pc!==null){
        tr.tabIndex=0;
        tr.setAttribute("aria-selected",String(r===sourceLine));
        tr.onclick=()=>{
          if(sourceLine!==r||pc!==r.pc)remember();
          if(frame.path!==r.function)resetFrame(r.function);
          sourceLine=r;pc=r.pc;selected=null;
          for(const row of t.querySelectorAll("[aria-selected=true]"))row.setAttribute("aria-selected","false");
          tr.setAttribute("aria-selected","true");
          inspect();
          get("details").scrollTop=0;
          if(small())drawer("detail");
        };
        tr.onkeydown=e=>{if(e.target===tr&&e.key==="Enter")tr.click()};
      }
      cell(tr,r.generated_line,"num");
      pcCell(tr,r.pc,r.function,r);
      cell(tr,r.function,"pathCell");
      cell(tr,source[r.generated_line-1],"lua sourceLine");
      tr.title=r.kind+(r.source_line ? " · original line "+r.source_line:"");
    }
  }
  function constants(items){
    const t=table("",["Slot","Type","Value","Uses"]);
    const queryPC=pcQuery();
    for(const x of items){
      const tr=t.insertRow();
      cell(tr,x.id,"mn");
      cell(tr,x.kind,"comment");
      const val=cell(tr,x.display,"value");
      if(x.hex!=null)val.title=x.hex;
      const uses=cell(tr,"");
      if(x.uses.length){
        const first=x.uses.includes(queryPC)?queryPC:x.uses[0];
        jumpList(uses,x.uses,queryPC);
        button(uses,"Inspect",()=>{
          if(pc!==first||selected!==x.id)remember();
          pc=first;sourceLine=getSource(pc);showRef(x.id);if(small())drawer("detail");
        },"inline");
      }
      if(x.via.length)element("div","muted","via "+x.via.map(n=>"K"+n).join(", "),uses);
      else if(!x.uses.length)uses.textContent="Unused";
    }
  }
  function callFields(c){
    const input=c.kind==="builtin"?"fast":c.register===null?"stack":"R"+c.register;
    const target=c.kind==="builtin"?"Builtin "+c.builtin_id:c.target||"Dynamic";
    const facts=[];
    if(!c.reachable)facts.push("Unreachable");
    if(c.condition==="generic")facts.push("Generic path only");
    if(c.fallback_pc)facts.push("Fallback at "+c.fallback_pc);
    if(c.definition)facts.push("Created at PC "+c.definition);
    const state=facts.join(" · ")||"Unresolved";
    return [input,target,state];
  }
  function patternView(items){
    const hint=element("div","patterns-intro",undefined,view);
    element("b","",doc.patterns.profile,hint);
    element("span","","Reference examples show what a compiler can emit. Several sources may give identical instructions.",hint);
    const t=table("patterns",["PC","Evidence","What survives compilation","Reference examples"]);
    for(const item of items){
      const tr=t.insertRow();
      if(item.pc!==null)pick(tr,item.pc);
      pcCell(tr,item.pc);
      if(item.pc!==null)tr.cells[0].querySelector("button").setAttribute("aria-label","Go to PC "+item.pc);
      else tr.cells[0].textContent="All";
      const origin=cell(tr,"");
      element("span","origin "+item.level,item.level,origin);
      const reason=cell(tr,item.detail,"reason");
      if(item.pc!==null){
        const ops=frame.rows.slice(item.first-1,item.last).map(v=>v.name).join("  ");
        element("div","mn",ops,reason);
      }
      const refs=cell(tr,"","examples");
      if(item.pc===null){
        for(const src of item.sources)element("pre","",src,refs);
      }
      else for(const id of [item.probe,item.contrast]){
        const ex=element("pre","",doc.patterns.probes[id].source,refs);
        ex.title=id;
      }
    }
  }
  function calls(items){
    const t=table("",["PC","Operation","Input","Target","Status"]);
    for(const c of items){
      const tr=t.insertRow();
      pick(tr,c.pc);
      pcCell(tr,c.pc);
      cell(tr,c.op,"mn call");
      const [input,target,state]=callFields(c);
      cell(tr,input);
      const td=cell(tr,"");
      if(c.target && functions.has(c.target)) button(td,c.target,()=>open(c.target),"inline");
      else td.textContent=target;
      if(c.fallback_pc)button(cell(tr,""),state,()=>open(frame.path,c.fallback_pc),"inline");
      else cell(tr,state,"comment");
    }
  }
  const localOrigin=item=>item.origin?"Capture":item.reason?"Inferred":item.id?"SSA":doc.symbols?"Metadata¹":"Recorded";
  const localSlot=item=>item.origin?"U"+item.slot:item.register!=null?"R"+item.register:"–";
  function locals(items){
    const t=table("",["Origin","Slot","Identifier","PC span","Used at"]);
    for(const item of items){
      const tr=t.insertRow();
      if(item.origin){
        cell(tr,localOrigin(item),"comment");
        cell(tr,localSlot(item),"mn");
        const from=item.parent+"."+item.origin;
        cell(tr,item.binding_label?from+" ("+item.binding_label+")":from,"value");
        pcCell(tr,item.binding_pc,item.parent);
        jumpList(cell(tr,""),(targets.get(localSlot(item))||[]).map(r=>r.pc));
        continue;
      }
      if(item.reason){
        pick(tr,item.pc);
        cell(tr,localOrigin(item),"comment");
        cell(tr,localSlot(item),"mn");
        cell(tr,item.name,"value");
        pcCell(tr,item.pc);
        cell(tr,item.reason,"comment");
        continue;
      }
      if(item.start_pc && item.start_pc<=frame.rows.length)pick(tr,item.start_pc);
      cell(tr,localOrigin(item),"comment");
      cell(tr,localSlot(item),"mn");
      cell(tr,item.id ? item.id+" · "+item.kind : item.name||"(end)","value");
      if(item.line!==undefined)cell(tr,"line "+item.line);
      else cell(tr,"["+item.start_pc+", "+(item.id?item.end_pc+"]":item.end_pc_exclusive+")"),"arg");
      const uses=cell(tr,"");
      if(item.uses)jumpList(uses,item.uses);
    }
  }
  function svgNode(tag,options,parent,text){
    const s=document.createElementNS("http://www.w3.org/2000/svg",tag);
    for(const [k,v]of Object.entries(options))s.setAttribute(k,v);
    if(text!==undefined)s.textContent=text;
    parent.append(s);
    return s;
  }
  function flow(items){
    view.classList.add("flow");
    const slots=new Map(), counts=[], width=218, height=93;
    let last=-1;
    for(const b of items){
      const ranks=b.predecessors.filter(k=>slots.has(k)).map(k=>slots.get(k).rank+1);
      let rank=ranks.length?Math.max(...ranks):Math.max(0,last);
      while((counts[rank]||0)>=3)rank++;
      const col=counts[rank]||0;
      counts[rank]=col+1;
      slots.set(b.start_pc,{rank,col,y:24+rank*161});
      last=Math.max(rank,last);
    }
    const w=Math.max(view.clientWidth,Math.max(...counts.filter(Boolean))*(width+36)+110);
    const canvas=svgNode("svg",{width:w,height:55+last*161+height,class:"graph",role:"group","aria-label":"Control-flow blocks"},view);
    const defs=svgNode("defs",{},canvas);
    for(const reverse of [false,true]){
      const marker=svgNode("marker",{markerWidth:7,markerHeight:7,refX:7,refY:3.5,orient:"auto",id:reverse?"cycle":"target"},defs);
      svgNode("path",{d:"M0 0L7 3.5L0 7Z",fill:reverse?"#bc5d29":"#627b86"},marker);
    }
    for(const p of slots.values())p.x=(w-width)/2+(p.col-(counts[p.rank]-1)/2)*(width+36);
    for(const e of frame.flow.edges){
      const a=slots.get(e.source),b=slots.get(e.target);
      if(!a||!b)continue;
      const backwards=b.y<=a.y, far=b.y>a.y+165;
      const group=svgNode("g",{class:e.back?"edge back":"edge"},canvas);
      let d,x,y;
      if(backwards || far){
        const track=backwards ? w-28-(e.source%5)*4:25+(e.source%5)*4;
        const start=backwards?a.x+width:a.x, finish=backwards?b.x+width:b.x;
        const y1=a.y+height-22, y2=b.y+22;
        d="M"+start+" "+y1+"H"+track+"V"+y2+"H"+finish;
        x=track; y=(y1+y2)/2;
      } else {
        const ax=a.x+width/2, bx=b.x+width/2, ay=a.y+height, by=b.y;
        y=(ay+by)/2;
        d="M"+ax+" "+ay+"C"+ax+" "+y+" "+bx+" "+y+" "+bx+" "+by;
        x=(ax+bx)/2;
      }
      svgNode("path",{d,"marker-end":"url(#"+(e.back?"cycle":"target")+")"},group);
      svgNode("title",{},group,"PC "+e.pc+" → "+e.target+" ("+e.kind+(e.back?", back edge":"")+")");
      svgNode("text",{x,y:y+3,"text-anchor":"middle",transform:backwards||far?"rotate(-90 "+x+" "+y+")":""},group,e.kind+(e.back?" ↺":""));
    }
    for(const b of items){
      const p=slots.get(b.start_pc);
      const here=b===block[pc];
      const node=svgNode("g",{class:"node"+(here?" active":"")+(b.reachable?"":" dead"),
         transform:"translate("+p.x+" "+p.y+")",role:"button",tabindex:0,"aria-label":"Open block at PC "+b.start_pc},canvas);
      svgNode("rect",{width,height,rx:10},node);
      svgNode("text",{x:13,y:22,class:"cap"},node,"PC "+b.start_pc+"–"+b.end_pc+"    "+hex(b.offset));
      const group=frame.rows.slice(b.start_pc-1,b.end_pc);
      const rows=group.length<=3 ? group : [group[0],null,group.at(-1)];
      rows.forEach((r,i)=>svgNode("text",{x:13,y:43+i*17},node,r?(r.name+"  "+r.operands).slice(0,26):"… "+(group.length-2)+" more"));
      node.onclick=()=>open(frame.path,b.start_pc);
      node.onkeydown=e=>{if(e.key==="Enter")node.onclick()};
    }
  }
  function pcQuery(){
    const match=/^pc\s*(\d+)$/i.exec(get("query").value.trim());
    return match?Number(match[1]):null;
  }
  function draw(locate=false){
    const q=lo(get("query").value.trim());
    for(const b of get("tabs").children)b.setAttribute("aria-pressed",String(b.textContent===tab));
    sourceLine=getSource(pc);
    const sets={
      Bytecode:[frame.rows,instructions,"instructions",frame.rows[pc-1]],
      Source:[allSource,sourceView,"lines",sourceLine||frame.sourceRows[0]],
      Flow:[frame.flow?.blocks||[],flow,"blocks",block[pc]],
      Patterns:[patterns,patternView,"patterns",patternIndex.get(pc)?.[0]],
      Constants:[frame.pool,constants,"constants"],
      Calls:[frame.calls,calls,"calls",frame.calls.find(x=>x.pc===pc)],
      Locals:[[...frame.captures,...doc.hints.filter(v=>v.function===frame.path),...(frame.scopes?.locals||[]),...(frame.scopes?.events||[]),...(frame.scopes?.values||[])],locals,"records"],
    };
    const [all,display,noun,anchor]=sets[tab];
    get("query").placeholder=tab==="Constants"?"Filter values, hex, slots or PC":"Filter "+noun;
    const queryPC=pcQuery();
    perPage=tab==="Flow"?48:100;
    const matches=item=>{
      if(!q)return true;
      if(tab==="Source")return lo(source[item.generated_line-1]).includes(q);
      if(tab==="Bytecode")return lo([item.pc,item.name,item.operands,item.comment,item.raw].join(" ")).includes(q);
      if(tab==="Flow")return frame.rows.slice(item.start_pc-1,item.end_pc).some(r=>lo(r.name+" "+r.operands).includes(q));
      const fields=Object.values(item);
      if(tab==="Patterns"&&item.pc!==null){
        fields.push(doc.patterns.probes[item.probe].source,doc.patterns.probes[item.contrast].source);
        fields.push(...frame.rows.slice(item.first-1,item.last).map(v=>v.name));
      }
      if(tab==="Calls")fields.push(...callFields(item));
      if(tab==="Locals")fields.push(localOrigin(item),localSlot(item));
      if(tab==="Constants"){
        if(queryPC!==null)return item.uses.includes(queryPC);
        if(item.uses.length)fields.push("PC");
        if(item.via.length)fields.push("via "+item.via.map(n=>"K"+n).join(", "));
        if(!item.uses.length&&!item.via.length)fields.push("Unused");
      }
      return lo(fields.join(" ")).includes(q);
    };
    shown=q?all.filter(matches):all;
    if(locate && anchor)page=Math.max(0,Math.floor(shown.indexOf(anchor)/perPage));
    page=Math.min(page,Math.max(0,Math.ceil(shown.length/perPage)-1));
    const start=page*perPage,stop=Math.min(shown.length,start+perPage);
    get("found").textContent=q?shown.length+" / "+all.length:tab==="Source"?"Full source":"";
    get("results").textContent=(shown.length?start+1:0)+"–"+stop+" of "+shown.length+" "+noun;
    if(tab==="Flow"&&(shown.length>perPage||q))get("results").textContent+=" · edges in view";
    get("prev").disabled=page===0;
    get("next").disabled=stop>=shown.length;
    view.classList.remove("flow");
    view.replaceChildren();
    if(shown.length) display(shown.slice(start,stop));
    else {
      let why="No "+noun+" in this function.";
      if(q)why="No matches in this function.";
      else if(tab==="Source")why=doc.reason||"No generated lines map to this function.";
      else if(tab==="Flow")why="The control-flow model is unavailable for this function.";
      element("div","empty",why,view);
    }
    view.scrollTop=0;view.scrollLeft=0;
    if(locate){
      const active=view.querySelector(".active,tr[aria-selected=true]");
      if(active){
        const r=active.getBoundingClientRect(),box=view.getBoundingClientRect();
        if(r.top>box.bottom-40)view.scrollTop+=r.top-box.top-box.height*.42;
        if(tab==="Flow")view.scrollLeft+=r.left-box.left-(box.width-r.width)/2;
      }
    }
    inspect();
    get("details").scrollTop=0;
  }
  get("filename").textContent=doc.title||"Bytecode explorer";
  document.title=(doc.title||version)+" · LuaVibes";
  get("badge").textContent=version;
  element("b","",version,get("navFoot"));
  element("span","",doc.header.endian+"-endian · "+plural(doc.length,"byte"),get("navFoot"));
  const file=get("filebody");
  for(const [k,v]of [["Input",doc.title||"Chunk"],["Version",version],["Layout",doc.header.variant],
    ["Byte order",doc.header.endian],["Start",hex(doc.offset)],["Bytes",doc.length],
    ["Included functions",doc.frames.length],["Debug metadata",doc.stripped?"Stripped":"Present"],
    ["Imported symbols",doc.symbols?"Candidates":"None"]])pair(file,k,v);
  if(doc.patterns){
    pair(file,"Compiler profile",doc.patterns.profile);
    pair(file,"Recovery rules",doc.patterns.rules);
    pair(file,"Conflicts excluded",doc.patterns.excluded_conflicts);
  }
  if(doc.sha256){
    element("h3","","Chunk SHA-256",file);
    element("div","hash",doc.sha256,file);
  }
  if(doc.hints.length||doc.warnings.length||doc.symbols){
    get("notice").textContent=(doc.symbols?"¹ Imported names and positions are candidates. ":"")+
      (doc.hints.length?plural(doc.hints.length,"label")+" inferred from bytecode. See Locals for the evidence. ":"")+
      (doc.warnings.length?doc.warnings[0].message+" See File details.":"");
    get("notice").hidden=false;
  }
  for(const row of doc.warnings)element("p","muted",(row.function||"")+" "+row.message,file);
  element("p","muted","This file is self-contained. Treat reconstructed source as untrusted. Use J and K for instruction navigation and / to filter.",file);
  get("about").onclick=()=>get("file").showModal();
  get("close").onclick=()=>get("file").close();
  get("download").hidden=!doc.source;
  get("download").onclick=()=>{
    const a=element("a");
    a.href=URL.createObjectURL(new Blob([doc.source],{type:"text/plain;charset=utf-8"}));
    a.download="recovered.lua";
    a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  };
  for(const name of tabs)button(get("tabs"),name,()=>open(frame.path,pc,name),"tab");
  get("openTree").onclick=()=>drawer("nav");
  get("openInspect").onclick=()=>drawer("detail");
  get("shade").onclick=()=>drawer();
  get("filter").oninput=drawTree;
  get("query").oninput=()=>{page=0;draw()};
  get("prev").onclick=()=>{page--;draw()};
  get("next").onclick=()=>{page++;draw()};
  get("go").onclick=()=>open(frame.path,Number(get("pc").value));
  get("pc").onkeydown=e=>{if(e.key==="Enter")get("go").click()};
  get("back").onclick=()=>{
    const loc=history.pop();
    if(loc)open(loc.path,loc.pc,loc.tab,loc);
    get("back").disabled=!history.length;
  };
  document.addEventListener("keydown",e=>{
    if(e.key==="Escape"){drawer();return}
    if(e.target.tagName==="INPUT"||e.ctrlKey||e.metaKey||e.altKey||get("file").open)return;
    if(e.key==="/"){e.preventDefault();get("query").focus()}
    if(e.key==="j"&&pc<frame.rows.length)open(frame.path,pc+1);
    if(e.key==="k"&&pc>1)open(frame.path,pc-1);
  });
  window.addEventListener("resize",()=>{
    if(!small())drawer();
    if(tab==="Flow")draw(true);
  });
  window.addEventListener("hashchange",()=>{
    const next=fromFragment();
    if(!next){
      if(location.hash)status("This link does not identify a location in the file.");
      return;
    }
    if(frame.path!==next.path||pc!==next.number||tab!==next.mode||(next.row&&sourceLine!==next.row))
      open(next.path,next.number,next.mode,null,next.row);
    else status("");
  });
  const initial=fromFragment();
  resetFrame(initial?.path??doc.frames[0].path);
  pc=initial?.number??frame.rows.find(r=>r.child!==null)?.pc??frame.rows.find(r=>r.target!==null)?.pc??1;
  tab=initial?.mode??tab;
  sourceLine=initial?.row;
  draw(true);
  if(location.hash&&!initial)status("This link does not identify a location in the file.");
})();
