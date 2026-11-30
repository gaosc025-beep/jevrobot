"use strict";

const $ = id => document.getElementById(id);
const ui = {catalog:null, modelStatus:null, selected:null, formRun:null, activeRuns:[], runRevision:0, busy:false, polling:false, frame:null, detail:null, signature:""};
let restoreSelectedForm = true;
const readSignal = () => AbortSignal.timeout(5000);
const gptAvailability = status => [status?.gpt_source?.source, status?.gpt_configured, status?.waypoint_gpt_configured].join(":");
const sensorWaypoint = () => !$("use-simulator-truth").checked;
const statuses = {initializing:"初始化", running:"执行中", stopping:"停止中", succeeded:"成功", failed:"未完成", cancelled:"已停止", preview_ready:"场景就绪", infra_failed:"环境错误", interrupted:"已中断"};
const xyz = point => Array.isArray(point) ? point.map(value => Number(value).toFixed(3)).join(" / ") : "未知";
const formatTokenCount = value => Number.isSafeInteger(value) && value >= 0 ? value.toLocaleString() : "未回报";
const active = run => ["initializing", "running", "stopping"].includes(run?.status);
const selectedActiveRun = () => ui.activeRuns.find(run=>run.id === ui.selected);
const parallelLimit = () => ui.modelStatus?.max_parallel_runs ?? 1;
function resumeBlockReason(run) {
  if (!run) return "尚未选择任务";
  if (active(run)) return run.status === "stopping" ? "正在停止任务" : "任务尚未停止";
  if (!run.resume_available) {
    if (run.mode === "preview" || run.status === "preview_ready") return "场景预览不能续跑";
    if (run.status === "succeeded") return "任务已完成";
    if (!run.scene?.available) return "停止时的仿真现场已不可用";
    return "原任务的配置缺失或已不兼容";
  }
  if (ui.activeRuns.some(item => item.resumed_from === run.id)) return "此任务正在续跑";
  if (ui.busy) return "正在处理任务请求";
  if (ui.activeRuns.length >= parallelLimit()) return "已达到并行任务上限";
  return "";
}
function error(message) { $("error").textContent = message; $("error").hidden = !message; }
function runError(detail) {
  const message=detail.report?.error || "";
  const failure=detail.trace?.filter(event=>event.type === "jev_api_error").at(-1)?.data;
  if (!message || !failure || failure.error !== message) return message;
  const context=[failure.error_type, failure.call == null ? null : `请求 ${failure.call}`, failure.phase].filter(Boolean);
  return context.length ? `${message} [${context.join(" · ")}]` : message;
}
async function api(path, options={}) {
  const response = await fetch(path, {signal:options.method ? undefined : readSignal(),
    ...options, headers:{"Content-Type":"application/json", ...options.headers}});
  if (!response.ok) {
    let message = `HTTP ${response.status}`;
    try { const body = await response.json(); message = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail); } catch {}
    throw new Error(message || `HTTP ${response.status}`);
  }
  return response.json();
}
function requireSensorWaypointBackend(status) {
  if (status.waypoint_observation_sources?.robot_sensors?.available !== true)
    throw new Error("当前后端未确认支持传感器模式，已阻止启动，未使用模拟器真值。请重启服务后刷新页面。");
}
function option(value, label) { const node = document.createElement("option"); node.value=value; node.textContent=label; return node; }
function currentTask() {
  const id=$("task").value, run=ui.detail?.run;
  return ui.catalog?.tasks.find(task => task.id === id)
    || (id && id === (run?.task_id || run?.task?.id) ? run.task : null);
}
function gptProfile() {
  const profile = sensorWaypoint() ? ui.catalog?.waypoint_sensor_gpt_options : ui.catalog?.waypoint_gpt_options;
  return profile || {models:[], selected_model:null, selected_reasoning_effort:null};
}
function selectedGptModel() { return gptProfile().models.find(model => model.slug === $("gpt-model").value); }
function refreshGptEfforts(preferred=null) {
  const model=selectedGptModel(), profile=gptProfile();
  const levels=model?.supported_reasoning_levels || [];
  const current=$("gpt-effort").value;
  $("gpt-effort").replaceChildren(...levels.map(level => {
    const label=level.display_name && level.display_name !== level.effort
      ? `${level.display_name} · ${level.effort}` : level.effort;
    return option(level.effort, label);
  }));
  const desired=preferred || (levels.some(level => level.effort === current) ? current : null)
    || (model?.slug === profile.selected_model ? profile.selected_reasoning_effort : null)
    || model?.default_reasoning_level || levels[0]?.effort || "";
  if (desired && levels.some(level => level.effort === desired)) $("gpt-effort").value=desired;
}
function refreshGptProfile(preferred=null) {
  const profile=gptProfile(), models=profile.models || [], current=$("gpt-model").value;
  $("gpt-model").replaceChildren(...models.map(model => option(model.slug, `${model.display_name} · ${model.slug}`)));
  const desired=preferred?.model || (models.some(model => model.slug === current) ? current : null)
    || profile.selected_model || models[0]?.slug || "";
  if (desired) $("gpt-model").value=desired;
  refreshGptEfforts(preferred?.effort);
}
function refreshGptSource() {
  const setting=ui.modelStatus?.gpt_source, selected=setting?.options?.find(item=>item.id === setting.source);
  if (setting?.source) {
    $("gpt-source").querySelector('option[value=""]')?.remove();
    $("gpt-source").value=setting.source;
  } else if (setting) {
    if (!$("gpt-source").querySelector('option[value=""]')) $("gpt-source").prepend(option("", "请选择 API 来源"));
    $("gpt-source").value="";
  }
  $("gpt-source").disabled=ui.busy || ui.activeRuns.length > 0 || !setting || setting.locked;
  const message=setting?.error || (selected?.configured ? "已配置，下次 GPT 调用使用此来源。"
    : selected?.error || "尚未配置此来源的密钥。");
  $("gpt-source-status").textContent=!setting ? "GPT 来源状态暂不可用，请刷新页面。"
    : `${message}${setting.locked && !setting.error ? " 来源由 CAP_GPT_SOURCE 环境变量固定。" : ""}`;
}
async function changeGptSource() {
  const source=$("gpt-source").value;
  ui.busy=true; error(""); controls();
  try {
    await api("/api/gpt-source",{method:"POST",body:JSON.stringify({source})});
    [ui.catalog,ui.modelStatus]=await Promise.all([api("/api/catalog"),api("/api/status")]);
    refreshGptProfile();
  } catch (failure) {
    error(failure.message);
  } finally {ui.busy=false; controls();}
}
function datasets() {
  $("dataset").replaceChildren(...ui.catalog.datasets.map(dataset => option(dataset.id, dataset.label)));
  suites();
}
function suites() {
  const previous=$("suite").value;
  const values = [...new Set(ui.catalog.tasks.filter(task => task.dataset === $("dataset").value).map(task => task.suite || "default"))];
  $("suite").replaceChildren(...values.map(value => option(value, ui.catalog.tasks.find(task => task.dataset === $("dataset").value && task.suite === value)?.suite_label || value)));
  if (values.includes(previous)) $("suite").value=previous;
  tasks();
}
function tasks() {
  const previous=$("task").value, search = $("search").value.toLowerCase();
  const values = ui.catalog.tasks.filter(task => task.dataset === $("dataset").value && (task.suite || "default") === $("suite").value && `${task.title} ${task.language} ${task.id}`.toLowerCase().includes(search));
  $("task").replaceChildren(...values.map(task => option(task.id, task.title)));
  $("task").value=values.some(task => task.id === previous) ? previous : values[0]?.id || "";
  $("task-count").textContent=`${values.length} 项`;
  if ($("task").value !== previous) taskChanged();
  else controls();
}
function taskChanged() {
  const task = currentTask();
  $("instruction").value = task?.language || ""; $("seed").value = task?.default_seed ?? 7;
  $("initial").disabled = !task?.init_state_count; $("initial").max = task?.init_state_count ? task.init_state_count-1 : "";
  $("initial").value = task?.default_init_state_id ?? 0;
  controls();
}
function requestBudget() {
  const calls=Number($("budget").value);
  const valid=Number.isSafeInteger(calls) && calls >= 2;
  $("budget").setCustomValidity(valid ? "" : "请输入不小于 2 的整数请求上限。");
  $("decisions").value=valid ? Math.floor(calls/2) : "";
}
function controls() {
  refreshGptSource();
  const full=ui.activeRuns.length >= parallelLimit();
  const limitNotice=$("run-limit-message");
  limitNotice.textContent=full ? `已达到并行上限（${parallelLimit()} 项）。` : "";
  limitNotice.hidden=!full;
  $("search").disabled=!ui.catalog;
  for (const id of ["start", "preview"]) $(id).disabled=ui.busy || full || !currentTask();
  const selected=selectedActiveRun(), run=ui.detail?.run;
  const resumeReason=resumeBlockReason(run);
  $("stop").hidden=!selected;
  $("stop").disabled=ui.busy || !selected || selected.status === "stopping";
  $("resume-run").disabled=Boolean(resumeReason);
  $("resume-run").title=resumeReason || "继续任务";
  $("resume-status").textContent=run ? resumeReason : "";
  $("resume-status").hidden=!run || !resumeReason || active(run);
  if (ui.historyRuns) history(ui.historyRuns);
  renderActiveRuns();
  for (const id of ["gpt-model", "gpt-effort", "gpt-budget", "use-simulator-truth",
    "waypoint-reobservations", "waypoint-physics"]) $(id).disabled=ui.busy;
  $("waypoint-source-label").textContent=sensorWaypoint() ? "视觉 + 深度 + 编码器" : "模拟器真值基线";
  $("gpt-budget").min=sensorWaypoint() ? "2" : "1";
  $("instruction").readOnly=!sensorWaypoint() || ui.busy;
}
async function start(preview=false) {
  if ($(preview ? "preview" : "start").disabled || $("consent-dialog").open || $("resume-dialog").open) return;
  try { if (!preview && sensorWaypoint()) requireSensorWaypointBackend(ui.modelStatus); }
  catch (failure) { error(failure.message); return; }
  requestBudget();
  const previewFields=["gpt-model","gpt-effort","gpt-budget"].map(id=>[$(id),$(id).disabled]);
  if (preview) for (const [field] of previewFields) field.disabled=true;
  const valid=$("task-form").reportValidity();
  if (preview) for (const [field,disabled] of previewFields) field.disabled=disabled;
  if (!valid) return;
  const request={task_id:$("task").value, instruction:$("instruction").value, seed:Number($("seed").value),
    init_state_id:$("initial").disabled ? null : Number($("initial").value),
    max_calls:Number($("budget").value), max_gpt_calls:preview ? null : Number($("gpt-budget").value),
    gpt_model:preview ? null : $("gpt-model").value || null,
    gpt_reasoning_effort:preview ? null : $("gpt-effort").value || null,
    max_reobservations:Number($("waypoint-reobservations").value),
    max_physics_seconds:Number($("waypoint-physics").value),
    use_simulator_truth:!sensorWaypoint(), preview, consent:!preview};
  const gptSource=preview ? undefined : ui.modelStatus?.gpt_source?.source ?? null;
  if (!preview) {
    $("sharing-disclosure").textContent=request.use_simulator_truth
      ? "向 GPT 和 TypeSafe Jev 发送任务契约、模拟器实体几何、机器人位姿、接触和实际执行反馈。"
      : "向 GPT 和 TypeSafe Jev 发送任务指令、RGB-D 测量、相机标定、机器人编码器、夹爪和执行反馈。";
    $("image-disclosure").textContent=request.use_simulator_truth
      ? "真值基线仅发送结构化状态。"
      : "GPT 接收 RGB、深度预览及可用的腕部 RGB-D。Jev 接收同帧多视角图板。SAM3 处理分割。";
    const sourceLabel=$("gpt-source").selectedOptions[0]?.textContent || "未配置";
    $("model-disclosure").textContent=`GPT ${$("gpt-model").value} · ${sourceLabel}；Jev ${ui.modelStatus?.model || ""}。`;
    $("budget-disclosure").textContent=`GPT 最多 ${request.max_gpt_calls} 次，Jev 最多 ${request.max_calls} 次，仿真物理时间最多 ${request.max_physics_seconds} 秒。`;
    $("consent-check").checked=false; $("confirm-start").disabled=true;
    $("consent-dialog").returnValue="cancel";
    const accepted = await new Promise(resolve => {
      $("consent-dialog").addEventListener("close", () => resolve($("consent-dialog").returnValue === "confirm" && $("consent-check").checked), {once:true});
      $("consent-dialog").showModal();
    });
    if (!accepted) return;
  }
  await submitRun(request,gptSource);
}
function updateActiveRun(run) {
  ui.runRevision++;
  ui.activeRuns=ui.activeRuns.filter(item=>item.id !== run.id);
  if (active(run)) ui.activeRuns.unshift(run);
}
async function submitRun(request, gptSource) {
  if (ui.busy) return;
  ui.busy=true; error(""); controls();
  try {
    if (!request.preview) {
      const status=await api("/api/status");
      if (request.use_simulator_truth === false) requireSensorWaypointBackend(status);
      if (gptSource !== (status.gpt_source?.source ?? null)) {
        throw new Error("GPT API 来源已变更，请重新确认后提交。");
      }
    }
    const run=await api("/api/runs", {method:"POST",body:JSON.stringify(request)});
    updateActiveRun(run); select(run.id,false);
  } catch (failure) { error(failure.message); }
  finally { ui.busy=false; controls(); poll(); }
}
async function resumeRun(run) {
  const dialog=$("resume-dialog");
  if (resumeBlockReason(run) || dialog.open || $("consent-dialog").open) return;
  $("resume-task-title").textContent=runTitle(run);
  dialog.returnValue="cancel";
  const confirmed=await new Promise(resolve=>{
    dialog.addEventListener("close",()=>resolve(dialog.returnValue === "confirm"),{once:true});
    dialog.showModal();
  });
  if (!confirmed || resumeBlockReason(run)) return;
  ui.busy=true; error(""); controls();
  try {
    const continued=await api(`/api/runs/${encodeURIComponent(run.id)}/resume`,{
      method:"POST",body:JSON.stringify({consent:true})});
    updateActiveRun(continued); select(continued.id);
  } catch (failure) { error(failure.message); }
  finally { ui.busy=false; controls(); poll(); }
}
function select(id, restoreForm=true) {
  setExampleVisibility(!id);
  if (id) ui.browsingExamples=false;
  restoreSelectedForm=restoreForm;
  ui.selected=id; ui.formRun=null; ui.signature=""; ui.detail=null;
  const title=$("run-title");
  title.closest(".execution-panel").setAttribute("data-no-selection", "");
  delete title.dataset.titleSignature;
  title.classList.remove("run-heading");
  title.textContent=id ? "正在读取运行…" : "未选择运行";
  $("run-dataset").textContent="现场";
  $("camera").hidden=true; $("camera-empty").hidden=false;
  $("camera").removeAttribute("src");
  $("frame-size").textContent="";
  $("input-image-panel").hidden=true; $("input-image").removeAttribute("src");
  if (ui.frame) { URL.revokeObjectURL(ui.frame); ui.frame=null; }
}
function restoreRunForm(detail) {
  const {run, execution={}, report={}}=detail;
  if (ui.formRun === run.id) return;
  const saved={...run,...report,...execution};
  const taskId=execution.task_id || run.task_id || run.task?.id;
  const catalogTask=ui.catalog.tasks.find(task=>task.id === taskId);
  const task=run.task || catalogTask;
  $("search").value="";
  $("use-simulator-truth").checked=recordedTruth(run, execution, report) === true;
  refreshGptProfile();
  const restoreOption=(id,value,label=value) => {
    if (value == null) return;
    const field=$(id), text=String(value);
    if (![...field.options].some(item=>item.value === text)) field.append(option(text,label));
    field.value=text;
  };
  if (taskId) {
    restoreOption("dataset",task?.dataset || catalogTask?.dataset || run.dataset);
    suites();
    restoreOption("suite",task?.suite || run.suite || catalogTask?.suite || "default");
    tasks();
    restoreOption("task",taskId,task?.title || run.task_title || taskId);
    $("task-count").textContent=`${$("task").options.length} 项`;
    taskChanged();
    $("instruction").value=saved.instruction ?? task?.language ?? catalogTask?.language ?? "";
    $("seed").value=run.seed ?? execution.seed ?? task?.default_seed ?? 7;
    $("initial").value=run.init_state_id ?? execution.init_state_id ?? task?.default_init_state_id ?? 0;
  }
  for (const [id,key] of [["budget","max_calls"],["gpt-budget","max_gpt_calls"],
    ["waypoint-reobservations","max_reobservations"],["waypoint-physics","max_physics_seconds"]]) {
    $(id).value=saved[key] ?? $(id).defaultValue;
  }
  const model=saved.gpt_model || report.gpt?.model, effort=saved.gpt_reasoning_effort || report.gpt?.reasoning_effort;
  if (model) { restoreOption("gpt-model",model); refreshGptEfforts(effort); }
  if (effort) restoreOption("gpt-effort",effort);
  requestBudget();
  ui.formRun=run.id;
}
function recordedTruth(run, execution={}, report={}) {
  return [report.use_simulator_truth, execution.use_simulator_truth, run.use_simulator_truth]
    .find(value=>typeof value === "boolean");
}
function runSource(run, execution={}, report={}) {
  const truth=recordedTruth(run, execution, report);
  return truth === true ? {id:"truth",label:"使用模拟器真值"}
    : truth === false ? {id:"sensors",label:"未使用模拟器真值"}
    : {id:"unknown",label:"真值使用情况未知"};
}
const runTitle = run => run.task?.title || run.task_title || run.task_id || run.id;
const canDeleteRun = run => ["succeeded","failed","cancelled","preview_ready","infra_failed","interrupted"]
  .includes(run.status);

async function deleteHistoryRun(run) {
  const dialog=$("delete-run-dialog");
  if (dialog.open || ui.deletingRun || !ui.historyDeletionAvailable || !canDeleteRun(run)) return;
  $("delete-run-name").textContent=runTitle(run);
  $("delete-run-id").textContent=run.id;
  dialog.returnValue="cancel";
  const confirmed=await new Promise(resolve=>{
    dialog.addEventListener("close",()=>resolve(dialog.returnValue === "delete"),{once:true});
    dialog.showModal();
  });
  if (!confirmed) return;

  ui.deletingRun=run.id;
  const feedback=$("history-feedback");
  feedback.textContent="正在删除…";
  history(ui.historyRuns);
  try {
    await api(`/api/runs/${encodeURIComponent(run.id)}`,{method:"DELETE"});
    ui.runRevision++;
    const remaining=ui.historyRuns.filter(item=>item.id !== run.id);
    if (ui.selected === run.id) select(ui.activeRuns[0]?.id ?? null);
    history(remaining);
    $("history-title").focus();
    feedback.textContent="已删除运行记录。";
  } catch (failure) {
    feedback.textContent=failure.message;
  } finally {
    ui.deletingRun=null;
    controls();
    poll();
  }
}

function renderRunTitle(element, run, execution={}, report={}) {
  const source=runSource(run,execution,report);
  const text=runTitle(run);
  const signature=JSON.stringify([text,source.id]);
  if (element.dataset.titleSignature === signature) return;
  const icon=document.createElement("span"), label=document.createElement("span");
  icon.className="run-source-icon"; icon.dataset.source=source.id;
  icon.title=source.label; icon.setAttribute("role","img"); icon.setAttribute("aria-label",source.label);
  const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
  svg.setAttribute("viewBox","0 0 24 24"); svg.setAttribute("aria-hidden","true");
  const use=document.createElementNS("http://www.w3.org/2000/svg","use");
  use.setAttribute("href",`/static/run-source-icons.svg#${source.id}`);
  svg.append(use); icon.append(svg);
  label.className="run-title-text"; label.textContent=text;
  element.classList.add("run-heading"); element.replaceChildren(icon,label);
  element.dataset.titleSignature=signature;
}
function renderActiveRuns() {
  const count=`${ui.activeRuns.length} / ${parallelLimit()}`;
  if ($("active-count").textContent !== count) $("active-count").textContent=count;
  const signature=JSON.stringify([ui.selected,ui.activeRuns.map(run=>[run.id,run.status,runTitle(run),run.mode,run.seed])]);
  if (ui.activeSignature === signature) return;
  ui.activeSignature=signature;
  $("active-runs").replaceChildren(...ui.activeRuns.map(run=>{
    const button=document.createElement("button"), title=document.createElement("strong"), status=document.createElement("small");
    button.type="button";
    button.setAttribute("aria-pressed",String(ui.selected === run.id));
    title.textContent=runTitle(run);
    status.textContent=[statuses[run.status] || run.status,run.mode === "preview" ? "预览" : null,
      run.seed == null ? null : `种子 ${run.seed}`,run.id.slice(-8)].filter(Boolean).join(" · ");
    button.append(title,status);
    button.onclick=()=>{if (ui.selected !== run.id) select(run.id,false); controls(); poll();};
    return button;
  }));
}
function history(runs) {
  ui.historyRuns=runs;
  const instruction=run=>run.instruction?.trim() || run.task?.language ||
    ui.catalog?.tasks.find(task=>task.id === run.task_id)?.language || "";
  const {active:searching, matches:searchMatches}=window.searchTaskHistory?.(runs,$("history-search").value,instruction)
    ?? {active:false,matches:runs};
  const statusFilter=$("history-status-filter").value;
  const statusMatches=searchMatches.filter(run => {
    if (statusFilter === "all") return true;
    if (statusFilter === "active") return active(run);
    if (statusFilter === "failed") return ["failed", "infra_failed"].includes(run.status);
    return run.status === statusFilter;
  });
  const matches=statusMatches;
  const filtering=searching || statusFilter !== "all";
  const signature=JSON.stringify([ui.selected,ui.deletingRun,ui.historyDeletionAvailable,searching,statusFilter,runs.length,matches.map(run=>
    [run.id,run.status,runTitle(run),runSource(run).id,searching ? instruction(run) : ""])]);
  if (ui.historySignature === signature) return;
  ui.historySignature=signature;
  $("history-count").textContent=filtering ? `${matches.length} / ${runs.length}` : String(runs.length);
  $("history-empty").hidden=matches.length > 0;
  $("history-empty").textContent=searching && statusFilter !== "all" ? "没有匹配的任务指令或状态。" :
    searching ? "没有匹配的任务指令。" : statusFilter !== "all" ? "没有匹配的运行状态。" : "暂无运行记录。";
  $("history").replaceChildren(...matches.map(run => {
    const row=document.createElement("div"); row.className="history-row";
    const button=document.createElement("button"); button.type="button"; button.className="history-item";
    button.setAttribute("aria-pressed", String(ui.selected === run.id));
    const title=document.createElement("strong"), detail=document.createElement("small");
    renderRunTitle(title,run); detail.textContent=`${statuses[run.status] || run.status} · ${run.id}`;
    button.append(title);
    if (searching) {
      const command=document.createElement("span");
      command.className="history-instruction"; command.textContent=instruction(run);
      button.append(command);
    }
    button.append(detail); button.onclick=() => {select(run.id); controls(); poll();};
    const remove=document.createElement("button");
    remove.type="button"; remove.className="history-delete";
    remove.disabled=Boolean(ui.deletingRun) || !ui.historyDeletionAvailable || !canDeleteRun(run);
    remove.title=!ui.historyDeletionAvailable ? "服务更新后可删除" :
      canDeleteRun(run) ? "删除运行记录" : "运行结束后可删除";
    remove.setAttribute("aria-label",`删除运行记录 ${run.id}`);
    const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
    svg.setAttribute("viewBox","0 0 24 24"); svg.setAttribute("aria-hidden","true");
    const icon=document.createElementNS("http://www.w3.org/2000/svg","use");
    icon.setAttribute("href","/static/run-source-icons.svg#trash-2");
    svg.append(icon); remove.append(svg);
    remove.onclick=()=>deleteHistoryRun(run);
    row.append(button,remove);
    return row;
  }));
}
function fact(name, value) {
  const row=document.createElement("div"), term=document.createElement("dt"), content=document.createElement("dd");
  term.textContent=name; content.textContent=String(value); row.append(term,content); return row;
}
function render(detail) {
  ui.detail=detail;
  if (restoreSelectedForm) restoreRunForm(detail);
  const {run, execution={}, report={}, trace=[]}=detail;
  renderRunTitle($("run-title"), run, execution, report);
  renderModelCosts(detail);
  const runUrl=`/api/runs/${encodeURIComponent(run.id)}`;
  $("video").hidden=!run.video?.available;
  $("video").href=`${runUrl}/video`;
  const signature=JSON.stringify([run.id,run.status,detail.trace_view?.offset_bytes ?? trace.length,
    report,detail.waypoint_observations,run.duration_s,active(run) ? Math.floor(Date.now()/1000) : null]);
  if (ui.signature === signature) return;
  $("run-dataset").textContent=run.task?.dataset || run.dataset || "仿真";
  $("run-status").textContent=statuses[run.status] || run.status;
  $("run-status").className=`status ${run.status}`;
  $("run-control-mode").textContent=runSource(run, execution, report).label;
  $("calls").textContent=`Jev ${report.calls ?? 0} · GPT ${report.gpt?.calls ?? 0}`;
  $("usage").textContent=`Jev ${formatTokenCount(report.input_tokens)} · GPT ${formatTokenCount(report.gpt?.input_tokens)}`;
  $("output-usage").textContent=`Jev ${formatTokenCount(report.output_tokens)} · GPT ${formatTokenCount(report.gpt?.output_tokens)}`;
  $("executed").textContent=report.executed_actions ?? 0;
  const official=run.result?.task_success;
  $("evaluation").textContent=official === true ? "通过" : official === false ? "未通过" : "未评测";
  $("report-download").hidden=!detail.report;
  $("report-download").href=`${runUrl}/archive/report.json`;
  const reason=runError(detail) || (run.status === "infra_failed" ? run.result?.reason : "");
  $("result").hidden=!reason;
  $("result").textContent=reason || "";

  const imageRequest=trace.filter(row=>row.type === "jev_request" && row.data.image_filename).at(-1)?.data;
  $("input-image-panel").hidden=!imageRequest;
  if (imageRequest) {
    const path=`${runUrl}/archive/${encodeURIComponent(imageRequest.image_filename)}`;
    if ($("input-image").getAttribute("src") !== path) $("input-image").src=path;
    $("input-image-download").href=path;
    $("input-image-meta").textContent=`第 ${imageRequest.step} 轮 · ${(imageRequest.state?.sensor_views?.image_order || []).join(" / ")}`;
  }
  $("waypoint-panel").hidden=false;
  renderWaypoint(detail);
  renderTrace(trace, runUrl);
  ui.signature=signature;
  $("run-title").closest(".execution-panel").removeAttribute("data-no-selection");
}
function renderTrace(trace, runUrl) {
  const modelEvents={jev_request:"request", jev_answer:"response", jev_api_error:"error"};
  const rows=trace.filter(row=>row.type.startsWith("waypoint_") || row.type in modelEvents ||
    ["jev_request_retry", "jev_error"].includes(row.type));
  $("trace").replaceChildren(...rows.reverse().map(event=>{
    const article=document.createElement("article"), title=document.createElement("strong");
    const content=document.createElement("details"), summary=document.createElement("summary"), pre=document.createElement("pre");
    article.className="trace-item";
    title.textContent=event.message;
    summary.textContent="完整记录";
    pre.textContent=JSON.stringify(event.data,null,2);
    content.append(summary,pre);
    article.append(title,content);
    const addLink=(label,url)=>{
      const link=document.createElement("a");
      link.className="text-link";
      link.textContent=label;
      link.href=url;
      link.target="_blank";
      link.rel="noopener";
      article.append(link);
    };
    const kind=modelEvents[event.type];
    if (kind) {
      const number=String(event.data.call).padStart(3,"0");
      addLink({request:"请求 JSON",response:"响应 JSON",error:"错误 JSON"}[kind], `${runUrl}/archive/${number}-${kind}.json`);
      if (event.data.image_filename)
        addLink("上传图像", `${runUrl}/archive/${encodeURIComponent(event.data.image_filename)}`);
    }
    if (["waypoint_gpt_request","waypoint_gpt_answer"].includes(event.type)) {
      const kind=event.type === "waypoint_gpt_request" ? "request" : "response";
      const number=String(event.data.request).padStart(4,"0");
      addLink(`GPT ${kind} JSON`, `${runUrl}/waypoint/gpt/${number}-${kind}.json`);
    }
    return article;
  }));
}
async function frame(id) {
  const run=ui.detail?.run;
  const historical=run?.id === id && !active(run) && run.status !== "queued";
  const key=`${id}:${run?.status}`;
  if (historical && ui.frame && ui.frameKey === key) return;
  const response=await fetch(`/api/runs/${encodeURIComponent(id)}/frame`, {signal:readSignal()});
  if (!response.ok || response.status === 204) return;
  const blob=await response.blob(); if (ui.selected !== id) return;
  const previous=ui.frame; ui.frame=URL.createObjectURL(blob); ui.frameKey=key; $("camera").src=ui.frame;
  $("camera").hidden=false; $("camera-empty").hidden=true; if (previous) URL.revokeObjectURL(previous);
}
async function poll() {
  if (ui.polling) return; ui.polling=true;
  try {
    const revision=ui.runRevision, status=await api("/api/status");
    if (revision === ui.runRevision) ui.activeRuns=status.active_runs ?? (status.active_run ? [status.active_run] : []);
    if (!ui.catalog) {
      const catalog=await api("/api/catalog");
      ui.modelStatus=status; ui.catalog=catalog;
      datasets();
      refreshGptProfile();
    } else if (gptAvailability(ui.modelStatus) !== gptAvailability(status)) {
      ui.catalog=await api("/api/catalog"); refreshGptProfile();
    }
    ui.modelStatus=status;
    const jevModel=jevModelIdentity(ui.detail || {}).model || concreteJevModel(status.model);
    $("connection").textContent=`Jev · ${jevModel || "实际型号待返回"} · ${status.configured ? "密钥已配置" : "未配置密钥"}`;
    $("connection").className=`connection${status.configured ? " ready" : ""}`;
    if (!ui.selected && !ui.browsingExamples && ui.activeRuns.length) select(ui.activeRuns[0].id);
    controls();
    const historyRevision=ui.runRevision, runs=await api("/api/runs");
    if (historyRevision === ui.runRevision) {
      ui.historyDeletionAvailable=runs.can_delete === true;
      if (ui.historyRuns?.some(run=>run.id === ui.selected) && !runs.runs.some(run=>run.id === ui.selected))
        select(ui.activeRuns[0]?.id ?? null);
      history(runs.runs);
    }
    if (ui.selected) {
      const id=ui.selected;
      try {
        const detail=await api(`/api/runs/${encodeURIComponent(id)}`);
        if (id === ui.selected) {render(detail); controls(); await frame(id);}
      } catch (failure) {
        if (id === ui.selected && id !== ui.deletingRun) throw failure;
      }
    }
    if (ui.pollError === $("error").textContent) error("");
    ui.pollError=null;
  } catch (failure) {
    ui.pollError=`${failure.name === "TimeoutError" ? "后端请求超时" : failure.message}，正在重试。`;
    error(ui.pollError);
  }
  finally { ui.polling=false; }
}
$("dataset").onchange=suites; $("suite").onchange=tasks; $("search").oninput=tasks; $("task").onchange=taskChanged;
$("history-search").oninput=()=>{if (ui.historyRuns) history(ui.historyRuns);};
$("history-status-filter").onchange=()=>{if (ui.historyRuns) history(ui.historyRuns);};
$("model-price-open").onclick=openModelPriceSettings;
$("model-price-form").onsubmit=saveModelPriceSettings;
$("model-price-cancel").onclick=()=>$("model-price-dialog").close();
$("budget").oninput=requestBudget;
$("gpt-model").onchange=()=>refreshGptEfforts();
$("gpt-source").onchange=changeGptSource;
$("camera").onload=() => {
  const image = $("camera");
  const {naturalWidth, naturalHeight} = image;
  image.style.setProperty("--frame-ratio", naturalWidth / naturalHeight);
  $("frame-size").textContent=`${naturalWidth} × ${naturalHeight} px`;
};
$("use-simulator-truth").onchange=()=>{
  if (!sensorWaypoint()) $("instruction").value=currentTask()?.language || "";
  refreshGptProfile(); controls();
};
$("task-form").addEventListener("invalid", event => {
  const details=event.target.closest("details");
  if (details) details.open=true;
}, true);
$("task-form").onsubmit=event=>{event.preventDefault(); start();}; $("preview").onclick=()=>start(true);
$("consent-check").onchange=()=>{$("confirm-start").disabled=!$("consent-check").checked;};
$("resume-run").onclick=()=>resumeRun(ui.detail?.run);
$("stop").onclick=async()=>{
  const run=selectedActiveRun();
  if ($("stop").disabled || !run) return;
  ui.busy=true; error(""); controls();
  try {updateActiveRun(await api(`/api/runs/${encodeURIComponent(run.id)}/stop`,{method:"POST",body:"{}"}));}
  catch (failure) {error(failure.message);} finally {ui.busy=false; controls(); poll();}
};
function boot() {
  $("show-examples").onclick=()=>{ui.browsingExamples=true; select(null); controls();};
  loadExamples();
  $("history-search").hidden=typeof window.searchTaskHistory !== "function";
  requestBudget();
  controls();
  poll();
  setInterval(poll,1000);
}
boot();
