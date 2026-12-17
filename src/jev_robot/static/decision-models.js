"use strict";

// Only manual changes update the preference. Browsing a run restores its model in the form.
const DECISION_PREFERENCE = "jev-robot-decision-v1";
const decisionUI = {signature:null, pending:false};
const localOption = (key, status=ui.modelStatus) => status?.decision_pool?.models.find(model=>model.id===key);
function selectedDecision() {
  const id=$("decision-model").value;
  if (directVlm() || !ui.modelStatus?.decision_pool || !id || id==="typesafe") return null;
  // An unavailable historical model must not turn into a cloud request.
  return localOption(id) || {id,label:id+" · 不可用",installed:false};
}

function decisionName(detail) {
  const identity=jevModelIdentity(detail);
  if (identity.local) {
    return localOption(detail.execution?.decision_model ?? detail.report?.decision_model ?? detail.run?.decision_model)?.label
      || identity.model.split("/").at(-1);
  }
  if (detail.run?.mode==="preview") return "预览不调用";
  return identity.model || identity.requestedModel || "未记录型号";
}

function decisionPricePreview() {
  const model=selectedDecision(), gpt=$("gpt-model").value;
  const base=ui.modelStatus?.model;
  const g=modelTokenPrice(gpt), price=modelTokenPrice(base);
  const rate=model ? "本地小脑 $0" : price ? `Jev 输入 $${price[0]}` : "Jev 单价待补";
  const label=g && gpt.startsWith("deepseek-") && g===referencePrices[gpt] ? "VLM 高峰价" : "VLM";
  const planning=g ? `${label} 输入 $${g[0]} · 缓存读 $${g[1]} · 输出 $${g[2]}` : "VLM 单价待补";
  $("decision-rate").textContent=`${rate} · 每百万 Token\n${planning}`;
  $("decision-rate").title=`${gpt || "待选 VLM"} · 美元参考单价，缓存写入另计。中转费用以服务商为准。`;
}

function decisionChoices(pool, recorded=null) {
  const select=$("decision-model");
  const signature=JSON.stringify(pool.models);
  if (!recorded && decisionUI.signature===signature) return;
  const selected=recorded || select.value;
  let preferred=selected;
  if (!preferred) {
    try {preferred=localStorage.getItem(DECISION_PREFERENCE);} catch {}
  }
  const group=document.createElement("optgroup");
  group.label="本机多模态 · 无外部小脑费用";
  for (const model of pool.models) {
    const progress=model.total_shards && model.shards<model.total_shards
      ? ` · ${model.shards}/${model.total_shards} 分片` : " · 未就绪";
    const item=option(model.id,model.label+(model.installed ? "" : progress));
    item.disabled=!model.installed;
    item.title=model.repo;
    group.append(item);
  }
  select.replaceChildren(group,option("typesafe","TypeSafe Jev · 云端计费"));
  const initial=pool.models.find(model=>model.installed)?.id || "typesafe";
  const known=preferred==="typesafe" || pool.models.some(model=>model.id===preferred);
  if (selected && !known) {
    const missing=option(selected,selected+" · 不可用");
    missing.disabled=true;
    group.append(missing);
  }
  select.value=selected || (known ? preferred : initial);
  decisionUI.signature=signature;
}

function decisionBlock(key, status=ui.modelStatus) {
  if (key == null) return "";
  if (!localOption(key,status)?.installed) return "所选小脑尚未安装完成，请选择已就绪的模型。";
  if (decisionUI.pending || status.decision_pool.loading) return "正在切换小脑，请稍候。";
  if (ui.activeRuns.some(run=>run.decision_model && run.decision_model!==key))
    return "另一款小脑正在执行任务。任务结束后即可切换。";
  return "";
}

function refreshDecision(direct) {
  const pool=ui.modelStatus?.decision_pool;
  $("decision-fields").hidden=direct || !pool;
  if (direct || !pool) return "";
  decisionChoices(pool);
  const model=selectedDecision(), loaded=localOption(pool.loaded), loading=localOption(pool.loading);
  const ready=Boolean(model && model.id===pool.loaded);
  const busy=ui.busy || decisionUI.pending || Boolean(loading);
  const blocked=decisionBlock(model?.id);
  const badge=$("decision-badge");
  badge.dataset.state=loading || decisionUI.pending ? "loading" : ready ? "ready" : model ? "local" : "cloud";
  badge.textContent=loading || decisionUI.pending ? "切换中" : model && !model.installed ? "不可用" : ready ? "已加载" : model ? "本机" : "云端计费";
  const status=$("decision-status");
  const loadedText=loaded ? `显存中为 ${loaded.label}。` : "";
  const seconds=Number.isFinite(pool.load_seconds) ? ` · 加载 ${pool.load_seconds.toFixed(1)} 秒` : "";
  status.textContent=loading ? `正在加载并预热 ${loading.label}…` : decisionUI.pending ? "正在更新本地服务…"
    : blocked || pool.error || (model ? ready ? `权重 ${model.weight_gb} GB${seconds}`
      : `${loadedText}执行时自动加载，也可提前加载。` : `${loadedText}外部 Jev 按输入用量计费。`);
  $("decision-model").disabled=busy;
  $("decision-load").hidden=!model || ready;
  $("decision-load").disabled=busy || Boolean(blocked);
  $("decision-release").hidden=!loaded;
  $("decision-release").disabled=busy || ui.activeRuns.some(run=>run.decision_model);
  $("decision-prices").disabled=ui.busy;
  $("decision-compare").hidden=!ui.catalog?.decision_benchmark;
  decisionPricePreview();
  return blocked;
}

async function changeLoadedDecision(model) {
  if (decisionUI.pending || ui.busy) return;
  decisionUI.pending=true;
  error(""); controls();
  try {
    ui.modelStatus.decision_pool=await api("/api/decision-model",{method:"POST",body:JSON.stringify({model})});
  } catch (failure) {
    error(failure.message);
  } finally {
    decisionUI.pending=false;
    controls(); poll();
  }
}

function bindDecisionControls() {
  $("decision-model").onchange=()=>{
    try {localStorage.setItem(DECISION_PREFERENCE,$("decision-model").value);} catch {}
    error(""); controls();
  };
  $("decision-load").onclick=()=>{const model=selectedDecision(); if (model) changeLoadedDecision(model.id);};
  $("decision-release").onclick=()=>changeLoadedDecision(null);
  $("decision-prices").onclick=()=>openModelPriceSettings(true);
  $("decision-compare").onclick=showDecisionComparison;
  $("comparison-close").onclick=()=>$("decision-comparison").close();
}

function showDecisionComparison() {
  const data=ui.catalog?.decision_benchmark;
  if (!data) return;
  const dialog=$("decision-comparison"), body=$("comparison-body");
  $("comparison-context").textContent=data.context;
  $("comparison-guide").textContent=data.guide;
  body.replaceChildren();
  for (const entry of data.rows) {
    const model=localOption(entry.id);
    if (!model) continue;
    const row=body.insertRow();
    const label=document.createElement("th");
    label.scope="row"; label.textContent=model.label;
    label.title=model.repo;
    const note=document.createElement("small");
    note.textContent=entry.note;
    label.append(note); row.append(label);
    for (const result of [entry.bin,entry.stack]) {
      const cell=row.insertCell();
      cell.textContent=result ? `${result.ok ? "通过" : "未通过"} · ${result.sim.toFixed(2)} s` : "未测";
      if (result) cell.dataset.pass=String(result.ok);
    }
    row.insertCell().textContent=`${entry.seconds.toFixed(2)} s`;
    row.insertCell().textContent=`${Math.round(entry.p95)} ms`;
    row.insertCell().textContent=`${entry.gib.toFixed(2)} GiB`;
    const button=document.createElement("button");
    const chosen=selectedDecision()?.id===entry.id;
    button.type="button"; button.className="secondary";
    button.textContent=chosen ? "已选" : model.installed ? "选择" : "未就绪";
    button.disabled=chosen || !model.installed || $("decision-model").disabled;
    button.setAttribute("aria-label",`${button.textContent} ${model.label}`);
    button.onclick=()=>{
      const select=$("decision-model");
      if (select.disabled || !localOption(entry.id)?.installed) return;
      select.value=entry.id; select.dispatchEvent(new Event("change")); dialog.close();
    };
    row.insertCell().append(button);
    [...row.cells].forEach((cell,index)=>{cell.dataset.label=body.closest("table").tHead.rows[0].cells[index].textContent;});
  }
  dialog.showModal();
}
