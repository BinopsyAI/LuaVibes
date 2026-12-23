"use strict";
(() => {
  const $=key=>document.getElementById(key);
  const data=JSON.parse($("data").textContent);
  const probes=data.probes, producers=data.producers;
  const builds=Object.keys(producers);
  const rows=id=>data.results[producers[id].group].programs;
  const name=key=>probes[key].name;
  const source=key=>probes[key].source;
  const topic=key=>probes[key].topic;
  const keys=Object.keys(probes);
  const first=keys.find(k=>name(k)==="constant.other-product"&&source(k).startsWith("return"))||
    keys.find(k=>name(k)==="precision.next")||keys[0];
  const numeric=topic(first)==="precision";
  const start=builds.filter(id=>rows(id)[first]);
  const original=(numeric?start.findLast(id=>id.startsWith("puc/5.4.")&&id.endsWith("/strip")):
    start.find(id=>id.endsWith("/luau-14/x86_64/O0g0c0")))||start[0];
  const optimized=(numeric?start.findLast(id=>id.startsWith("float32/5.4.")&&id.endsWith("/x86_64/strip")):
    start.find(id=>id.endsWith("/luau-14/x86_64/O2g0c0")))||
    start.find(id=>rows(id)[first]!==rows(original)[first])||start[start.length-1];
  let sides=[{key:first,id:original},{key:first,id:optimized}];
  const describe=(n,noun)=>n.toLocaleString("en-US")+" "+noun+(n===1?"":"s");
  const make=(root,tag,text,cls="")=>{
    const item=document.createElement(tag);
    item.className=cls;
    if(text!==undefined)item.textContent=String(text);
    root.append(item);
    return item;
  };
  const choices=(control,values,selected)=>{
    control.replaceChildren();
    for(const [value,label] of values)control.add(new Option(label,value,false,value===selected));
    control.title=control.selectedOptions[0]?.textContent||"";
  };
  const pretty=id=>{
    const p=producers[id];
    const release=p.family==="compact"?p.release+" · modeled":p.release;
    if(p.family==="luau")return release+" · "+p.mode;
    return release+" · "+p.target+" · "+p.mode;
  };
  const versionOrder=(a,b)=>a.localeCompare(b,"en",{numeric:true});
  const poolSize=frames=>frames.reduce((n,f)=>n+f.rows.length,0);
  const programs=()=>sides.map(s=>rows(s.id)[s.key]);
  const select=(state,key)=>{
    const valid=builds.filter(id=>rows(id)[key]);
    const id=valid.includes(state.id)?state.id:valid.find(x=>producers[x].profile===producers[state.id].profile)||valid[0];
    return {id,key};
  };
  const titles={
    "constant.other-product":"Folding a product",
    "precision.next":"Rounding at the 24-bit precision boundary",
    "constant.product":"Folding a product",
    "constant.sum":"Folding a sum",
    "constant.other-sum":"Folding a sum",
    "gt.calls.direct":"Comparing two calls",
    "shift.left":"Left shift by a constant",
    "immediate.subtract":"Subtraction by a constant",
    "immediate.negative":"Adding a negative constant",
    "idiom.copy":"Capturing a value",
    "idiom.closure":"Capturing a shared binding",
  };
  const entries=keys;
  $("stats").textContent=[describe(entries.length,"probe"),describe(builds.length,"configuration"),
    describe(Object.keys(data.programs).length,"program")].join("   ·   ");
  choices($("topic"),[["","All topics"],...Object.entries(data.topics).map(([key,count])=>[key,key+" ("+count+")"])],"");
  const list=$("list");
  const buttons=entries.map(key=>{
    const button=make(list,"button");
    button.type="button";
    button.title=key+"\n"+source(key);
    make(button,"b",name(key));
    make(button,"small",source(key).replaceAll("\n","  "));
    button.onclick=()=>{
      sides=sides.map(s=>select(s,key));
      if(sides[0].id===sides[1].id){
        const other=builds.find(id=>rows(id)[key]&&rows(id)[key]!==rows(sides[0].id)[key]);
        if(other)sides[1].id=other;
      }
      draw();
      $("study").scrollTop=0;
    };
    return {key,button,search:[key,source(key),topic(key)].join(" ").toLowerCase()};
  });
  function filter(){
    const q=$("query").value.trim().toLowerCase(), group=$("topic").value;
    let shown=0;
    for(const {key,button,search} of buttons){
      button.hidden=!!((group&&group!==topic(key))||!search.includes(q));
      if(!button.hidden)shown++;
    }
    $("count").textContent=shown.toLocaleString("en-US");
    list.scrollTop=list.scrollLeft=0;
  }
  function frameTable(node,frame,other){
    const title=make(node,"div",undefined,"caption frame");
    make(title,"b",frame.path);
    make(title,"span",[describe(frame.params,"parameter"),describe(frame.captures,"capture"),
      frame.stack?describe(frame.stack,"slot"):"stack VM"].join(" · "));
    const table=make(node,"table");
    const head=table.createTHead().insertRow();
    for(const label of ["PC","Operation","Operands"])make(head,"th",label).scope="col";
    const body=table.createTBody();
    frame.rows.forEach((row,i)=>{
      const tr=body.insertRow();
      const [op,...args]=row.split(" ");
      if(other?.rows[i]!==row)tr.className="diff";
      for(const s of [i+1,op,args.join(" ")])tr.insertCell().textContent=String(s);
    });
    if(frame.pool.length){
      const box=make(node,"div",undefined,"pool");
      make(box,"h3","Constants");
      make(box,"pre",frame.pool.join("\n"));
    }
  }
  function drawSide(n,hashes){
    const {key,id}=sides[n];
    const block=panels[n];
    const meta=producers[id];
    const options=builds.filter(x=>rows(x)[key]);
    const profiles=[...new Set(options.map(x=>producers[x].profile))].sort(versionOrder);
    const profile=block.querySelector(".profile"), build=block.querySelector(".build");
    choices(profile,profiles.map(p=>[p,p]),meta.profile);
    const selectBuilds=options.filter(x=>producers[x].profile===meta.profile).sort(versionOrder);
    choices(build,selectBuilds.map(x=>[x,pretty(x)]),id);
    profile.onchange=()=>{
      const valid=options.filter(x=>producers[x].profile===profile.value).sort(versionOrder);
      const host=valid.filter(x=>producers[x].target==="x86_64");
      const best=host.filter(x=>producers[x].mode===meta.mode).at(-1)||
        host.filter(x=>["strip","O1g0c0"].includes(producers[x].mode)).at(-1)||
        host.at(-1)||valid.at(-1);
      sides[n]={key,id:best};
      draw();
    };
    build.onchange=()=>{sides[n]={key,id:build.value};draw()};
    const here=hashes[n], there=hashes[1-n];
    const frames=data.programs[here], others=data.programs[there];
    block.querySelector(".code").textContent=source(key);
    block.querySelector(".size").textContent=describe(poolSize(frames),"instruction");
    block.querySelector(".id").textContent=name(key);
    const sections=block.querySelector(".sections");
    sections.replaceChildren();
    for(const f of frames)frameTable(sections,f,others.find(x=>x.path===f.path));
    const matches=block.querySelector(".matches");
    matches.replaceChildren();
    const seen=new Set([source(key)]);
    for(const [k,digest] of Object.entries(rows(id))){
      if(digest!==here||seen.has(source(k)))continue;
      seen.add(source(k));
      const row=make(matches,"div",undefined,"caption alt");
      make(row,"pre",source(k));
      const link=make(row,"button",n===0?"Use on B":"Use on A");
      link.type="button";
      link.title=k;
      link.onclick=()=>{sides[1-n]={key:k,id};draw()};
    }
    if(seen.size===1)make(matches,"p","No other example in this selection matches this build.");
    const {group,series,...pin}=meta;
    block.querySelector(".meta").textContent=JSON.stringify({configuration:id,program:here,...pin},null,2);
  }
  const panels=["A","B"].map(letter=>{
    const node=$("side").content.firstElementChild.cloneNode(true);
    node.setAttribute("aria-label","Comparison "+letter);
    node.querySelector(".letter").textContent=letter;
    node.querySelector(".profile").setAttribute("aria-label","Profile "+letter);
    node.querySelector(".build").setAttribute("aria-label","Build "+letter);
    $("cards").append(node);
    return node;
  });
  function draw(){
    const [a,b]=sides, equal=a.key===b.key;
    $("name").textContent=equal?(titles[name(a.key)]||name(a.key)):"Compare source forms";
    $("family").textContent=equal?topic(a.key).replaceAll("-"," "):"Compiler evidence";
    $("same").disabled=equal;
    const hashes=programs();
    const identical=hashes[0]===hashes[1];
    const profile=producers[a.id].profile===producers[b.id].profile;
    const banner=$("summary");
    banner.replaceChildren();
    banner.className=identical?"identical":"";
    const size=hashes.map(h=>poolSize(data.programs[h]));
    const title=identical?(profile?"Same decoded program":"Same fields in different profiles"):"Different decoded programs";
    make(banner,"b",title);
    let detail="A has "+describe(size[0],"instruction")+" and B has "+size[1]+".";
    if(identical&&profile&&!equal)detail="These examples cannot be distinguished by the decoded program alone.";
    else if(identical&&profile)detail="The recorded instructions, pools and function layout agree.";
    else if(identical)detail="Compare the VM versions before inferring behavior.";
    else if(size[0]===size[1])detail="Both have "+describe(size[0],"instruction")+". Operands, constants or other fields differ.";
    make(banner,"span",detail);
    for(const entry of buttons)entry.button.setAttribute("aria-pressed",String(sides.some(s=>s.key===entry.key)));
    drawSide(0,hashes);drawSide(1,hashes);
  }
  $("topic").onchange=$("query").oninput=filter;
  $("swap").onclick=()=>{sides.reverse();draw()};
  $("same").onclick=()=>{sides[1]=select(sides[1],sides[0].key);draw()};
  $("guide").onclick=()=>$("help").showModal();
  $("close").onclick=()=>$("help").close();
  filter();
  draw();
  const current=list.querySelector('[aria-pressed="true"]');
  if(current)current.scrollIntoView({block:"center",inline:"center"});
})();
