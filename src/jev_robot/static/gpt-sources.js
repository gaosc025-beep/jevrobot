"use strict";

// Match the codex-switch cards while keeping the full IDs for verification,
// persistence and the confirmation dialog.
function sourceInfo(item) {
  const [prefix, name, alias]=item.id.split(":");
  if (prefix!=="profile") return {id:item.id,label:item.label,rank:4};
  // Also handle labels served by a running workbench before its next restart.
  let label=item.label.split(" · ")[0];
  if (name==="bridge") label="Bridge API";
  if (name==="chatgpt") label="ChatGPT 账号";
  const priority=["chatgpt","api","bridge"].indexOf(name);
  const member=name==="chatgpt" || name==="bridge" ? alias || "default" : null;
  return {id:"profile:"+name,label,member,rank:priority<0 ? 3 : priority};
}

function sourceName(item) {
  const {label,member}=sourceInfo(item);
  return member ? label+" · "+member : label;
}

function sourceProviders(items) {
  const providers=new Map();
  const profiles=items.filter(item=>item.id.startsWith("profile:"));
  for (const item of profiles.length ? profiles : items) {
    const {member,...provider}=sourceInfo(item);
    if (!providers.has(provider.id)) providers.set(provider.id, {...provider,members:[]});
    if (member) providers.get(provider.id).members.push({id:item.id,label:member});
  }
  return [...providers.values()].sort((a,b)=>a.rank-b.rank);
}

function sourceOptions(select, choices) {
  // Polling must not close an open dropdown or reset a pending selection.
  const signature=JSON.stringify(choices.map(item=>[item.id,item.label]));
  if (select.dataset.sources===signature) return;
  select.replaceChildren(...choices.map(item=>option(item.id,item.label)));
  select.dataset.sources=signature;
}

function refreshSourcePicker(kind, items, selected, disabled, placeholder) {
  const select=$(kind+"-source"), member=$(kind+"-member");
  const providers=sourceProviders(items);
  const active=providers.find(p=>p.id===selected || p.members.some(m=>m.id===selected));
  const pending=!disabled && providers.find(p=>p.id===select.dataset.pending && p.members.length);
  if (!pending) delete select.dataset.pending;
  const provider=pending || active;
  if (placeholder) providers.unshift({id:"",label:placeholder});
  if (selected && !active) providers.unshift({id:selected,label:"原来源已移除，请重新选择"});
  sourceOptions(select,providers);
  select.value=provider?.id ?? selected ?? "";
  select.disabled=disabled;
  const members=provider?.members || [];
  $(kind+"-member-fields").hidden=!members.length;
  member.disabled=disabled || !members.length;
  if (members.length) {
    const title=provider.id==="profile:bridge" ? "Bridge 密钥组" : "ChatGPT 账号";
    $(kind+"-member-label").textContent=title;
    sourceOptions(member,pending ? [{id:"",label:"请选择"+title},...members] : members);
    member.value=pending ? "" : selected;
  }
  return Boolean(pending);
}

function bindSourcePicker(kind, apply) {
  const select=$(kind+"-source"), member=$(kind+"-member");
  select.onchange=()=>{
    const id=select.value;
    delete select.dataset.pending;
    if (id==="profile:bridge" || id==="profile:chatgpt") {
      // Wait for an explicit alias before testing a key or changing accounts.
      select.dataset.pending=id;
      controls();
      member.focus();
    } else if (id || kind==="codex") apply(id);
  };
  member.onchange=()=>{
    if (!member.value) return;
    delete select.dataset.pending;
    apply(member.value);
  };
}
