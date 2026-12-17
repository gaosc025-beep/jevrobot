"use strict";

const $ = id => document.getElementById(id);
const ui = {catalog:null, modelStatus:null, selected:null, formRun:null, activeRuns:[], runRevision:0, busy:false, polling:false, frame:null, detail:null, signature:""};
const readSignal = () => AbortSignal.timeout(5000);
const vlmAvailability = status => [status?.gpt_source?.source, status?.gpt_configured, status?.waypoint_gpt_configured, status?.vlm_status?.deepseek?.configured].join(":");
const WAYPOINT_MODE = "waypoint-hierarchical", VLM_MODE = "vlm-direct";
const CODEX_MODE = "codex-tools";
const directVlm = () => [VLM_MODE,CODEX_MODE].includes($("control-mode").value);
const simulatorTruth = () => !directVlm() && $("use-simulator-truth").checked;
const sensorWaypoint = () => !directVlm() && !simulatorTruth();
const modeLabel = mode => mode === CODEX_MODE ? "Codex 自主工具控制" : mode === VLM_MODE ? "纯 VLM 直控" : "Waypoint 分层";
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
  const decisionReason=decisionBlock(run.decision_model);
  if (decisionReason) return decisionReason;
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
    if (response.status===404 && path.startsWith("/api/codex-source/")) {
      throw new Error("当前 JevRobot 后台还未加载来源验证功能。请等任务结束后重启服务并刷新网页。");
    }
    const body=await response.json().catch(()=>null);
    const message=typeof body?.detail==="string" ? body.detail : JSON.stringify(body?.detail);
    const failure=new Error(message || `HTTP ${response.status}`);
    if (response.status===401 && body?.login===true) failure.loginSource=body.source;
    if (body?.key_rejected) {
      $("source-key-detail").textContent=message+" 原来源未改变，更新后请重新选择。";
      $("official-keys").hidden=!["profile:api","openai"].includes(body.source);
      $("source-key").showModal();
    }
    throw failure;
  }
  return response.json();
}
function requireSensorWaypointBackend(status) {
  if (status.waypoint_observation_sources?.robot_sensors?.available !== true)
    throw new Error("当前后端未确认支持传感器模式，已阻止启动，未使用模拟器真值。请重启服务后刷新页面。");
}
function option(value, label) { const node = document.createElement("option"); node.value=value; node.textContent=label; return node; }
function selectedTaskId() { return $("task-version").value || $("task").value; }
function currentTask() {
  const id=selectedTaskId(), run=ui.detail?.run;
  return ui.catalog?.tasks.find(task => task.id === id)
    || (id && id === (run?.task_id || run?.task?.id) ? run.task : null);
}
function vlmProfile() {
  const provider=ui.catalog?.vlm_providers?.[$("vlm-provider").value];
  const profile=simulatorTruth() ? provider?.options : provider?.vision_options;
  return profile || {models:[], selected_model:null, selected_reasoning_effort:null};
}
function selectedVlmModel() { return vlmProfile().models.find(model => model.slug === $("gpt-model").value); }
function refreshVlmEfforts(preferred=null) {
  const model=selectedVlmModel(), profile=vlmProfile();
  const levels=model?.supported_reasoning_levels || [];
  const current=$("gpt-effort").value;
  $("gpt-effort").required=levels.length > 0;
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
function refreshVlmProfile(preferred=null) {
  const profile=vlmProfile(), models=profile.models || [], current=$("gpt-model").value;
  $("gpt-model").replaceChildren(...models.map(model => option(model.slug, `${model.display_name} · ${model.slug}`)));
  const desired=preferred?.model || (models.some(model => model.slug === current) ? current : null)
    || profile.selected_model || models[0]?.slug || "";
  if (desired) $("gpt-model").value=desired;
  refreshVlmEfforts(preferred?.effort);
}
const checkNotice="验证会向所选来源发送一条简短的模型测试请求，可能产生少量费用。继续吗？";
const checkSource=(source,action="verify")=>api("/api/codex-source/"+action,{method:"POST",body:JSON.stringify({source})});
async function renewCodex(source,expired) {
  const dialog=$("source-login");
  $("source-login-detail").textContent="账号 "+(source.split(":")[2]||"default")+(expired?" 的登录已失效。":"。")+"请在本机浏览器中授权同一账号。验证成功后继续原操作，不切换桌面来源。";
  dialog.returnValue="cancel";
  const accepted=await new Promise(resolve=>{
    dialog.addEventListener("close",()=>resolve(dialog.returnValue==="login"),{once:true});
    dialog.showModal();
  });
  if (!accepted) throw new Error("已取消授权，未切换来源或启动任务。");
  ui.sourceMessage="请在本机浏览器完成 ChatGPT 登录，最多等待 5 分钟。";
  controls();
  const result=await checkSource(source,"renew");
  ui.sourceMessage="";
  return result;
}
async function withSourceLogin(operation, retry=true) {
  try { return await operation(); }
  catch (failure) {
    const source=failure.loginSource;
    if (!source) throw failure;
    const result=await renewCodex(source,true);
    return retry ? operation() : result;
  }
}
async function changeCodexSource(chosen,renew=false) {
  const source=chosen || ui.modelStatus?.codex_current?.id;
  if (!source) { ui.codexSelection=chosen; controls(); return; }
  if (source.split(":")[1]!=="chatgpt" && !window.confirm(checkNotice)) {
    controls(); return;
  }
  ui.busy=true; ui.sourceMessage="正在验证来源…"; error(""); controls();
  try {
    if (renew) await renewCodex(source,false);
    else await withSourceLogin(()=>checkSource(source),false);
    ui.codexSelection=chosen;
    ui.verifiedSource=source;
  } catch(failure) {
    ui.verifiedSource=null; error(failure.message);
  } finally {
    ui.sourceMessage=""; ui.busy=false; controls();
  }
}
function refreshCodexSource(codex) {
  $("codex-source-fields").hidden=!codex;
  const list=ui.modelStatus?.codex_sources || [], current=ui.modelStatus?.codex_current;
  const selected=ui.codexSelection || "", entry=list.find(item=>item.id===(selected || current?.id));
  const follow=current?.id ? "跟随 codex-switch" : current?.error ? "当前来源不可用" : "当前 CLI 登录";
  const pending=refreshSourcePicker("codex", list, selected, !codex || ui.busy, follow);
  $("renew-codex").hidden=pending || entry?.id.split(":")[1]!=="chatgpt";
  $("renew-codex").disabled=ui.busy;
  $("codex-source-status").textContent=ui.sourceMessage || (pending ? "请选择账号或密钥组。"
    : !selected && !current?.id ? current?.error || "使用当前 CLI 登录及默认模型。"
    : entry?.configured ? (selected ? "" : sourceName(entry)+" · ")+entry.model+(ui.verifiedSource===entry.id?" · 验证通过":"")+" · 仅用于本次任务，不切换桌面登录。"
    : "来源不可用，请检查配置或重新选择。");
  return pending;
}
function refreshGptSource() {
  const setting=ui.modelStatus?.gpt_source, selected=setting?.options?.find(item=>item.id === setting.source);
  const legacy=setting?.legacy_label;
  const pending=refreshSourcePicker("gpt", setting?.options || [], selected?.id,
    ui.busy || ui.activeRuns.length > 0 || !setting?.options || setting.locked,
    selected ? null : legacy ? "当前项目配置 · "+legacy : "请选择 API 来源");
  let message=setting?.error || selected?.error || "尚未配置此来源。";
  if (legacy) message="切换前继续使用原项目配置。";
  if (selected?.configured) message=selected.id.split(":")[1]==="chatgpt"
    ? "通过本机 Codex CLI 使用所选 ChatGPT 账号。" : "已配置，下次 GPT 调用使用此来源。";
  if (pending) message="请选择"+$("gpt-member-label").textContent+"。";
  const recorded=ui.detail?.report?.gpt?.api_source;
  if (recorded && recorded !== setting?.source && ui.detail.run.control_mode !== CODEX_MODE) {
    const source=setting?.options?.find(item=>item.id === recorded);
    message+=` 所选任务使用了 ${source ? sourceName(source) : recorded}。此处为当前项目来源。`;
  }
  if (ui.sourceMessage) message=ui.sourceMessage;
  $("gpt-source-status").textContent=!setting ? "GPT 来源状态暂不可用，请刷新页面。"
    : `${message}${setting.locked && !setting.error ? " 来源由 CAP_GPT_SOURCE 环境变量固定。" : ""}`;
  return pending;
}
async function changeGptSource(source) {
  const chatgpt=source.split(":")[1]==="chatgpt";
  if (!chatgpt && source.startsWith("profile:") && !window.confirm(checkNotice)) { controls(); return; }
  ui.busy=true; ui.sourceMessage="正在验证来源…"; error(""); controls();
  try {
    await withSourceLogin(()=>api("/api/gpt-source",{method:"POST",body:JSON.stringify({source})}));
    [ui.catalog,ui.modelStatus]=await Promise.all([api("/api/catalog"),api("/api/status")]);
    const preferred=ui.modelStatus.codex_sources?.find(s=>s.id===source)?.model;
    refreshVlmProfile(vlmProfile().models.some(m=>m.slug===preferred) ? {model:preferred} : null);
  } catch (failure) {
    error(failure.message);
  } finally {ui.sourceMessage=""; ui.busy=false; controls();}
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
function baseTaskId(id, tasksById) {
  const task=tasksById.get(id);
  if (task?.dataset !== "robodojo" || task.suite !== "generalization" || !id.endsWith("_random")) return id;
  const base=id.slice(0, -"_random".length);
  return tasksById.has(base) ? base : id;
}
function tasks(preferred=selectedTaskId()) {
  const previous=selectedTaskId(), search=$("search").value.toLowerCase();
  const suiteTasks=ui.catalog.tasks.filter(task => task.dataset === $("dataset").value && (task.suite || "default") === $("suite").value);
  const tasksById=new Map(suiteTasks.map(task => [task.id, task]));
  const matching=new Set(suiteTasks.filter(task => `${task.title} ${task.language} ${task.id}`.toLowerCase().includes(search))
    .map(task => baseTaskId(task.id, tasksById)));
  const values=suiteTasks.filter(task => matching.has(task.id));
  const preferredBase=baseTaskId(preferred, tasksById);
  $("task").replaceChildren(...values.map(task => option(task.id, task.title)));
  $("task").value=matching.has(preferredBase) ? preferredBase : values[0]?.id || "";
  $("task-count").textContent=`${values.length} 项`;
  refreshTaskVersion(preferred);
  if (selectedTaskId() !== previous) taskChanged();
  else controls();
}
function refreshTaskVersion(preferred) {
  const id=$("task").value, randomId=`${id}_random`;
  const random=ui.catalog.tasks.find(task => task.id === randomId && task.dataset === "robodojo" && task.suite === "generalization");
  const field=$("task-version");
  field.replaceChildren(...(random ? [option(id, "标准"), option(randomId, "随机")] : []));
  if (random) field.value=preferred === randomId ? randomId : id;
  field.disabled=!random;
  $("task-version-field").hidden=!random;
}
function taskChanged() {
  const task = currentTask();
  $("instruction").value = task?.language || ""; $("seed").value = task?.default_seed ?? 7;
  $("seed").max = task?.seed_choices?.at(-1) ?? "";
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
  const task=currentTask();
  const directAvailable=ui.catalog?.control_modes?.includes(VLM_MODE) &&
    ui.catalog?.vlm_direct_datasets?.includes(task?.dataset);
  $("vlm-direct-option").disabled=!directAvailable;
  $("codex-tools-option").disabled=!directAvailable || !ui.catalog?.control_modes?.includes(CODEX_MODE);
  if (directVlm() && !directAvailable) {
    $("control-mode").value=WAYPOINT_MODE;
    if (simulatorTruth()) $("instruction").value=task?.language || "";
    refreshVlmProfile();
  }
  if (task?.sensor_only && simulatorTruth()) {
    $("use-simulator-truth").checked=false;
    refreshVlmProfile();
  }
  const direct=directVlm();
  const codex=$("control-mode").value === CODEX_MODE;
  $("mode-title").textContent=modeLabel($("control-mode").value);
  const status=ui.modelStatus;
  const decisionReason=refreshDecision(direct);
  if (status) {
    const model=selectedDecision(), jevModel=concreteJevModel(status.model);
    const configured=codex ? status.codex_cli_available : direct ? vlmProfile().configured
      : model ? status.decision_pool.loaded===model.id : status.configured;
    $("connection").textContent=codex ? `Codex CLI · ${configured ? "已找到程序" : "未找到，请设置 JEV_CODEX_BIN"}` : direct
      ? `VLM · ${$("gpt-model").value || "未选模型"} · ${configured ? "密钥已配置" : "未配置视觉模型"}`
      : model ? `小脑 · ${model.label} · ${configured ? "已加载" : status.decision_pool.loading===model.id ? "加载中" : "本机"}`
      : `Jev · ${jevModel || "实际型号待返回"} · ${configured ? "密钥已配置" : "未配置密钥"}`;
    $("connection").className=`connection${configured ? " ready" : ""}`;
  }
  const deepseek=$("vlm-provider").value==="deepseek";
  $("vlm-fields").hidden=codex;
  $("vlm-provider").disabled=codex || ui.busy;
  $("gpt-source-fields").hidden=codex || deepseek;
  $("deepseek-status").hidden=codex || !deepseek;
  if (deepseek) {
    $("deepseek-status").textContent=vlmProfile().configured
      ? "已配置 DeepSeek 官方 API。" + (simulatorTruth() ? "" : "视觉模式仅显示支持图片的模型。")
      : "请设置 DEEPSEEK_API_KEY 或配置 config/deepseek/apikey.txt。";
  }
  const vlmPending=deepseek ? !vlmProfile().configured : !codex && refreshGptSource();
  const codexPending=refreshCodexSource(codex);
  const full=ui.activeRuns.length >= parallelLimit();
  const limitNotice=$("run-limit-message");
  limitNotice.textContent=full ? `已达到并行上限（${parallelLimit()} 项）。` : "";
  limitNotice.hidden=!full;
  $("search").disabled=!ui.catalog;
  for (const id of ["start", "preview"]) $(id).disabled=ui.busy || full || !currentTask();
  if (decisionReason || (codex ? codexPending : vlmPending || !selectedVlmModel())) $("start").disabled=true;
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
  for (const id of ["control-mode", "gpt-budget", "waypoint-physics"]) $(id).disabled=ui.busy;
  for (const id of ["gpt-model","gpt-effort"]) {
    $(id).disabled=codex || ui.busy;
    $(id).hidden=codex;
    document.querySelector(`label[for="${id}"]`).hidden=codex;
  }
  document.querySelector('label[for="gpt-budget"]').textContent=codex ? "最多机器人工具调用" : "最多 VLM 请求";
  for (const id of ["waypoint-source-fields", "jev-budget-fields", "reobservation-fields"]) $(id).hidden=direct;
  for (const id of ["budget", "decisions", "waypoint-reobservations"]) $(id).disabled=direct || ui.busy;
  $("use-simulator-truth").disabled=direct || ui.busy || Boolean(task?.sensor_only);
  $("waypoint-source-label").textContent=sensorWaypoint() ? "视觉 + 深度 + 编码器" : "模拟器真值基线";
  $("gpt-budget").min=sensorWaypoint() ? "2" : "1";
  $("instruction").readOnly=simulatorTruth() || ui.busy || Boolean(task?.native_instruction);
  $("instruction").required=!task?.native_instruction;
  $("instruction").placeholder=task?.native_instruction ? "由 RoboDojo 按初始布局生成" : "";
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
  const request={task_id:selectedTaskId(), instruction:$("instruction").value, seed:Number($("seed").value),
    init_state_id:$("initial").disabled ? null : Number($("initial").value),
    control_mode:$("control-mode").value, max_gpt_calls:preview ? null : Number($("gpt-budget").value),
    gpt_model:preview ? null : $("gpt-model").value || null,
    gpt_reasoning_effort:preview ? null : $("gpt-effort").value || null,
    max_physics_seconds:Number($("waypoint-physics").value),
    use_simulator_truth:simulatorTruth(), preview, consent:!preview};
  const direct=directVlm(), codex=request.control_mode === CODEX_MODE;
  if (!codex) request.vlm_provider=$("vlm-provider").value;
  if (codex) {
    const current=ui.modelStatus?.codex_current;
    if (!preview && !ui.codexSelection && current?.error) { error(current.error); return; }
    const source=ui.codexSelection || current?.id;
    if (!preview && source) {
      request.codex_source=source;
      if (!ui.modelStatus?.codex_sources?.some(s=>s.id===request.codex_source && s.configured)) {
        error("所选 Codex 来源不可用，请重新选择。"); return;
      }
    }
    request.max_tool_calls=request.max_gpt_calls;
    delete request.max_gpt_calls; delete request.gpt_model; delete request.gpt_reasoning_effort;
  }
  if (!direct) {
    if (!preview && selectedDecision()) request.decision_model=selectedDecision().id;
    request.max_calls=Number($("budget").value);
    request.max_reobservations=Number($("waypoint-reobservations").value);
  }
  const gptSource=preview || request.vlm_provider !== "gpt" ? undefined : ui.modelStatus?.gpt_source?.source ?? null;
  if (!preview) {
    const local=localOption(request.decision_model), engine=local ? "本地小脑" : "TypeSafe Jev";
    $("sharing-disclosure").textContent=direct ? "向所选 VLM 发送任务指令、相机标定、机械臂位姿、夹爪状态和上轮动作反馈。"
      : request.use_simulator_truth
      ? `VLM 接收任务契约、模拟器几何、机器人状态和执行反馈。${engine} 按决策需要接收当前航点、可选动作、相关测量与检查结果、最近一步反馈或通道误差。`
      : `VLM 接收任务、相机标定、可见表面测量、机器人状态和执行反馈。${engine} 接收当前航点、候选动作、相关测量与检查结果或通道误差。独立视觉判断会附带相应任务和目标信息。`;
    $("image-disclosure").textContent=direct ? "发送固定相机 RGB、深度预览及可用的腕部 RGB。不调用 Jev 或 SAM3.1。"
      : request.use_simulator_truth
      ? "真值基线仅发送结构化状态。"
      : "VLM 注册和规划使用固定相机及可用腕部相机的 RGB 和深度预览。小脑选动作和控制通道时不收图，仅在独立验收或旋转判断时接收相关图像。SAM3.1 服务接收 RGB 以分割和追踪。";
    const apiSource=ui.modelStatus?.gpt_source?.options?.find(item=>item.id===gptSource);
    const sourceLabel=request.vlm_provider==="deepseek" ? "DeepSeek 官方 API"
      : apiSource ? sourceName(apiSource) : ui.modelStatus?.gpt_source?.legacy_label || "未配置";
    $("model-disclosure").textContent=`VLM ${$("gpt-model").value} · ${sourceLabel}${direct ? "" : `；${engine} ${local?.repo || ui.modelStatus?.model || ""}`}。`;
    $("budget-disclosure").textContent=`VLM 最多 ${request.max_gpt_calls} 次，${direct ? "" : `小脑最多 ${request.max_calls} 次，`}仿真物理时间最多 ${request.max_physics_seconds} 秒。`;
    $("jev-budget-disclosure").hidden=direct;
    $("jev-budget-disclosure").textContent=local
      ? "小脑仅在本机运行，无外部 JEV Token 费。VLM 仍可能收费。"
      : "将调用云端 Jev，输入 Token 按实际用量计费。请求次数和执行轮数受本次预算限制。";
    if (codex) {
      $("sharing-disclosure").textContent="Codex 模型按需接收任务、相机图像、标定、深度测量和机器人状态。";
      $("image-disclosure").textContent="选择分割时，SAM3.1 服务接收指定帧 RGB；Codex 接收掩码叠加图。不调用 Jev。";
      const source=ui.modelStatus?.codex_sources?.find(s=>s.id===request.codex_source);
      $("model-disclosure").textContent=source ? `Codex CLI · ${sourceName(source)} · ${source.model}` : "使用当前 Codex CLI 登录及默认模型。";
      $("budget-disclosure").textContent=`机器人工具最多 ${request.max_tool_calls} 次，物理时间最多 ${request.max_physics_seconds} 秒。工具次数不是模型请求或费用上限。`;
    }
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
  const previous=ui.activeRuns.find(item=>item.id === run.id);
  ui.activeRuns=ui.activeRuns.filter(item=>item.id !== run.id);
  if (active(run)) ui.activeRuns.unshift({...previous,...run});
}
async function submitRun(request, gptSource) {
  if (ui.busy) return;
  ui.busy=true; error(""); controls();
  try {
    if (!request.preview) {
      const status=await api("/api/status");
      if (request.control_mode === WAYPOINT_MODE && !request.use_simulator_truth) requireSensorWaypointBackend(status);
      const reason=decisionBlock(request.decision_model,status);
      if (reason) throw new Error(reason);
      if (request.vlm_provider === "gpt" && gptSource !== (status.gpt_source?.source ?? null)) {
        throw new Error("GPT API 来源已变更，请重新确认后提交。");
      }
      if (request.control_mode === CODEX_MODE && !request.codex_source && (status.codex_current?.id || status.codex_current?.error)) {
        throw new Error("Codex 当前来源已变更，请重新确认后提交。");
      }
    }
    const run=await withSourceLogin(()=>api("/api/runs", {method:"POST",body:JSON.stringify(request)}));
    updateActiveRun(run); select(run.id,false);
  } catch (failure) { error(failure.message); }
  finally { ui.sourceMessage=""; ui.busy=false; controls(); poll(); }
}
async function resumeRun(run) {
  const dialog=$("resume-dialog");
  if (resumeBlockReason(run) || dialog.open || $("consent-dialog").open) return;
  const resumeModel=localOption(run.decision_model);
  const saved=ui.detail?.execution;
  const vlm=saved?.gpt_model || ui.detail?.report?.gpt?.model || saved?.vlm_provider || "GPT";
  const billing=run.control_mode!==WAYPOINT_MODE ? "" : resumeModel
    ? ` · 续用本地小脑 ${resumeModel.label}，仅 VLM 可能收费。` : " · 续用原云端 Jev，Jev 和 VLM 均可能收费。";
  $("resume-task-title").textContent=runTitle(run)+(run.control_mode===CODEX_MODE ? "" : " · 续用 "+vlm)+billing;
  dialog.returnValue="cancel";
  const confirmed=await new Promise(resolve=>{
    dialog.addEventListener("close",()=>resolve(dialog.returnValue === "confirm"),{once:true});
    dialog.showModal();
  });
  if (!confirmed || resumeBlockReason(run)) return;
  ui.busy=true; error(""); controls();
  try {
    const continued=await withSourceLogin(()=>api(`/api/runs/${encodeURIComponent(run.id)}/resume`,{
      method:"POST",body:JSON.stringify({consent:true})}));
    updateActiveRun(continued); select(continued.id);
  } catch (failure) { error(failure.message); }
  finally { ui.sourceMessage=""; ui.busy=false; controls(); poll(); }
}
function select(id, restoreForm=true) {
  setExampleVisibility(!id);
  if (id) ui.browsingExamples=false;
  ui.selected=id; ui.formRun=restoreForm ? null : id; ui.signature=""; ui.detail=null;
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
function selectRun(id) {
  select(id);
  controls();
  poll();
}
function restoreRunForm(detail) {
  const {run, execution={}, report={}}=detail;
  if (ui.formRun === run.id) return;
  const saved={...run,...report,...execution};
  const taskId=execution.task_id || run.task_id || run.task?.id;
  const catalogTask=ui.catalog.tasks.find(task=>task.id === taskId);
  const task=run.task || catalogTask;
  $("search").value="";
  const restoreOption=(id,value,label=value) => {
    if (value == null) return;
    const field=$(id), text=String(value);
    if (![...field.options].some(item=>item.value === text)) field.append(option(text,label));
    field.value=text;
  };
  if (taskId) {
    restoreOption("dataset",task?.dataset || catalogTask?.dataset || run.dataset);
    suites();
    const savedSuite=task?.suite || run.suite;
    const suite=savedSuite === "RoboLab-120" && catalogTask?.dataset === "robolab" ? catalogTask.suite : savedSuite;
    restoreOption("suite",suite || catalogTask?.suite || "default");
    tasks(taskId);
    if (selectedTaskId() !== taskId) {
      restoreOption("task",taskId,task?.title || run.task_title || taskId);
      refreshTaskVersion(taskId);
    }
    $("task-count").textContent=`${$("task").options.length} 项`;
    taskChanged();
    $("instruction").value=saved.instruction || run.instruction || task?.language || catalogTask?.language || "";
    $("seed").value=run.seed ?? execution.seed ?? task?.default_seed ?? 7;
    $("initial").value=run.init_state_id ?? execution.init_state_id ?? task?.default_init_state_id ?? 0;
  }
  $("control-mode").value=saved.control_mode || WAYPOINT_MODE;
  $("use-simulator-truth").checked=recordedTruth(run, execution, report) === true;
  const codex=$("control-mode").value === CODEX_MODE;
  if (codex) {
    delete $("codex-source").dataset.pending;
    ui.codexSelection=saved.codex_source || report.gpt?.api_source || "";
  } else if (run.mode !== "preview") {
    $("vlm-provider").value=saved.vlm_provider || report.gpt?.provider || "gpt";
    $("gpt-model").value="";
    $("gpt-effort").value="";
    if (!directVlm() && ui.modelStatus?.decision_pool)
      decisionChoices(ui.modelStatus.decision_pool, saved.decision_model || "typesafe");
  }
  refreshVlmProfile();
  if (directVlm()) $("decision-parameters").open=true;
  const limit=codex ? saved.max_tool_calls : saved.max_gpt_calls ?? report.gpt?.max_calls;
  $("gpt-budget").value=limit ?? $("gpt-budget").defaultValue;
  for (const [id,key] of [["budget","max_calls"],
    ["waypoint-reobservations","max_reobservations"],["waypoint-physics","max_physics_seconds"]]) {
    $(id).value=saved[key] ?? $(id).defaultValue;
  }
  if (!codex) {
    const model=saved.gpt_model || report.gpt?.model, effort=saved.gpt_reasoning_effort || report.gpt?.reasoning_effort;
    if (model) { restoreOption("gpt-model",model); refreshVlmEfforts(effort); }
    if (effort) restoreOption("gpt-effort",effort);
  }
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
  const signature=JSON.stringify([ui.selected,ui.activeRuns.map(run=>[run.id,run.status,runTitle(run),run.mode,run.seed,run.control_mode])]);
  if (ui.activeSignature === signature) return;
  ui.activeSignature=signature;
  $("active-runs").replaceChildren(...ui.activeRuns.map(run=>{
    const button=document.createElement("button"), title=document.createElement("strong"), status=document.createElement("small");
    button.type="button";
    button.setAttribute("aria-pressed",String(ui.selected === run.id));
    title.textContent=runTitle(run);
    status.textContent=[statuses[run.status] || run.status,run.mode === "preview" ? "预览" : modeLabel(run.control_mode),
      run.seed == null ? null : `种子 ${run.seed}`,run.id.slice(-8)].filter(Boolean).join(" · ");
    button.append(title,status);
    button.onclick=()=>selectRun(run.id);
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
    [run.id,run.status,runTitle(run),runSource(run).id,run.control_mode,searching ? instruction(run) : ""])]);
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
    renderRunTitle(title,run); detail.textContent=`${statuses[run.status] || run.status} · ${modeLabel(run.control_mode)}${run.decision_model ? ` · ${localOption(run.decision_model)?.label || run.decision_model}` : ""} · ${run.id}`;
    button.append(title);
    if (searching) {
      const command=document.createElement("span");
      command.className="history-instruction"; command.textContent=instruction(run);
      button.append(command);
    }
    button.append(detail); button.onclick=()=>selectRun(run.id);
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
  restoreRunForm(detail);
  const {run, execution={}, report={}, trace=[]}=detail;
  const mode=execution.control_mode ?? report.control_mode ?? run.control_mode;
  const direct=[VLM_MODE,CODEX_MODE].includes(mode);
  if (currentTask()?.native_instruction && run.task_id === selectedTaskId() && run.instruction
      && run.seed === Number($("seed").value) && run.init_state_id === Number($("initial").value)) {
    $("instruction").value=run.instruction;
  }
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
  $("run-control-mode").textContent=direct ? modeLabel(mode) : runSource(run, execution, report).label;
  $("calls-label").textContent=direct ? "VLM 请求" : "模型请求";
  $("calls").textContent=direct ? report.gpt?.calls ?? 0 : `小脑 ${report.calls ?? 0} · VLM ${report.gpt?.calls ?? 0}`;
  if (mode === CODEX_MODE) {
    $("calls-label").textContent="工具调用";
    $("calls").textContent=report.tool_calls ?? 0;
  }
  $("usage").textContent=direct ? formatTokenCount(report.gpt?.input_tokens)
    : `小脑 ${formatTokenCount(report.input_tokens)} · VLM ${formatTokenCount(report.gpt?.input_tokens)}`;
  $("output-usage").textContent=direct ? formatTokenCount(report.gpt?.output_tokens)
    : `小脑 ${formatTokenCount(report.output_tokens)} · VLM ${formatTokenCount(report.gpt?.output_tokens)}`;
  $("executed").textContent=report.executed_actions ?? 0;
  const official=run.result?.task_success;
  $("evaluation").textContent=official === true ? "通过" : official === false ? "未通过" : "未评测";
  $("report-download").hidden=!detail.report;
  $("report-download").href=`${runUrl}/archive/report.json`;
  const reason=runError(detail) || (run.status === "infra_failed" || (direct && run.status === "failed") ? run.result?.reason : "");
  $("result").hidden=!reason;
  $("result").textContent=reason || "";

  const imageRequest=trace.filter(row=>direct ? row.type === "vlm_request" :
    row.type === "jev_request" && row.data.image_filename).at(-1)?.data;
  const imageFilename=direct ? imageRequest?.images?.fixed_rgb : imageRequest?.image_filename;
  $("input-image-panel").hidden=!imageFilename;
  if (imageFilename) {
    const path=`${runUrl}/archive/${encodeURIComponent(imageFilename)}`;
    $("input-image-title").textContent=direct ? "VLM 输入帧" : "小脑输入帧";
    $("input-image").alt=direct ? "本轮发送给 VLM 的固定相机图像" : "本轮发送给小脑的图像";
    if ($("input-image").getAttribute("src") !== path) $("input-image").src=path;
    $("input-image-download").href=path;
    const views=direct ? imageRequest.state.image_order : imageRequest.state?.sensor_views?.image_order;
    $("input-image-meta").textContent=`第 ${direct ? imageRequest.round : imageRequest.step} 轮${views?.length ? ` · ${views.join(" / ")}` : ""}`;
  }
  $("waypoint-panel").hidden=direct;
  $("control-model-label").textContent=direct ? "夹爪" : "小脑选择";
  $("control-position-label").textContent=direct ? "位移 · 归一化" : "目标 XYZ · m";
  $("control-rotation-label").textContent=direct ? "旋转 · 归一化" : "旋转 · rad";
  $("model-state-details").querySelector("summary").textContent=direct ? "实际发送给 VLM 的状态" : "实际发送给小脑的 state";
  if (direct) renderDirect(detail);
  else renderWaypoint(detail);
  renderTrace(trace, runUrl);
  ui.signature=signature;
  $("run-title").closest(".execution-panel").removeAttribute("data-no-selection");
}
function renderDirect({run, report={}, trace=[]}) {
  const request=trace.filter(event=>event.type === "vlm_request").at(-1)?.data;
  const answer=trace.filter(event=>event.type === "vlm_answer").at(-1)?.data;
  const lastState=trace.filter(event=>["vlm_action","vlm_request"].includes(event.type) ||
    (event.type === "vlm_tool_result" && event.data.robot)).at(-1)?.data;
  const robot=lastState?.robot || lastState?.state?.robot;
  const gripper={open:"打开", close:"闭合", closed:"闭合", keep:"保持"};
  $("state-title").textContent="任务概览";
  $("state-source").textContent="本次任务累计";
  $("state-facts").classList.add("waypoint-timing-facts");
  $("state-facts").title="";
  $("state-facts").replaceChildren(
    fact("任务结果",statuses[run.status] || run.status),
    fact("任务耗时",waypointDuration(report.elapsed_seconds)),
    fact("模型用时",waypointDuration(report.gpt?.total_seconds)),
    fact("物理时间",waypointDuration(report.physics_seconds)));
  $("robot-state-panel").hidden=false;
  $("robot-state-panel").append($("model-state-details"));
  $("robot-state-source").textContent=lastState ? `第 ${lastState.round} 轮` : "尚无观测";
  $("robot-state-facts").replaceChildren(fact("TCP 位置 · m",xyz(robot?.eef_position)),
    fact("夹爪命令",gripper[robot?.gripper_command] || "未知"));
  $("model-state").textContent=request ? JSON.stringify(request.state,null,2) : "暂无请求";
  $("control-round").textContent=request ? `第 ${request.round} 轮` : "尚未开始";
  $("control-action").textContent=request && request.round !== answer?.round && active(run)
    ? "等待 VLM" : answer?.intent || "暂无动作";
  if (report.control_mode === CODEX_MODE) {
    const last=trace.filter(event=>event.type === "vlm_tool_call").at(-1);
    $("control-round").textContent=`已调用 ${report.tool_calls ?? 0} 次工具`;
    $("control-action").textContent=last?.message || "等待工具调用";
    $("model-state").textContent=lastState ? JSON.stringify(lastState,null,2) : "尚无观测";
  }
  $("control-rows").replaceChildren(...trace.filter(event=>event.type === "vlm_action").map(({data})=>{
    const row=document.createElement("tr"), action=data.action;
    for (const text of [data.round,gripper[action.gripper],xyz(action.translation),xyz(action.rotation),
      `${data.ticks} / ${action.repeat} 步`]) {
      const cell=document.createElement("td"); cell.textContent=text; row.append(cell);
    }
    return row;
  }));
}
function renderTrace(trace, runUrl) {
  const modelEvents={jev_request:"request", jev_answer:"response", jev_api_error:"error"};
  const rows=trace.filter(row=>row.type.startsWith("vlm_") || row.type.startsWith("waypoint_") || row.type in modelEvents ||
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
      addLink(`VLM ${kind} JSON`, `${runUrl}/waypoint/gpt/${number}-${kind}.json`);
    }
    if (["vlm_request","vlm_answer"].includes(event.type)) {
      const kind=event.type === "vlm_request" ? "request" : "response";
      const number=String(event.data.round).padStart(3,"0");
      addLink(`VLM ${kind} JSON`, `${runUrl}/archive/${number}-${kind}.json`);
      for (const [name,filename] of Object.entries(event.data.images || {}))
        addLink(name,`${runUrl}/archive/${encodeURIComponent(filename)}`);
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
      refreshVlmProfile();
    } else if (vlmAvailability(ui.modelStatus) !== vlmAvailability(status)) {
      ui.catalog=await api("/api/catalog"); refreshVlmProfile();
    }
    ui.modelStatus=status;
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
$("dataset").onchange=suites;
$("suite").onchange=$("search").oninput=()=>tasks();
$("task").onchange=()=>{refreshTaskVersion(); taskChanged();};
$("task-version").onchange=taskChanged;
$("history-search").oninput=()=>{if (ui.historyRuns) history(ui.historyRuns);};
$("history-status-filter").onchange=()=>{if (ui.historyRuns) history(ui.historyRuns);};
bindDecisionControls();
$("model-price-open").onclick=()=>openModelPriceSettings(false);
$("model-price-form").onsubmit=saveModelPriceSettings;
$("model-price-cancel").onclick=()=>$("model-price-dialog").close();
$("budget").oninput=requestBudget;
$("vlm-provider").onchange=()=>{
  $("gpt-model").value="";
  $("gpt-effort").value="";
  refreshVlmProfile();
  controls();
};
$("gpt-model").onchange=()=>{refreshVlmEfforts(); controls();};
bindSourcePicker("gpt",changeGptSource);
bindSourcePicker("codex",changeCodexSource);
$("renew-codex").onclick=()=>changeCodexSource(ui.codexSelection || "",true);
$("camera").onload=() => {
  const image = $("camera");
  const {naturalWidth, naturalHeight} = image;
  image.style.setProperty("--frame-ratio", naturalWidth / naturalHeight);
  $("frame-size").textContent=`${naturalWidth} × ${naturalHeight} px`;
};
$("use-simulator-truth").onchange=()=>{
  if (simulatorTruth()) $("instruction").value=currentTask()?.language || "";
  refreshVlmProfile(); controls();
};
$("control-mode").onchange=()=>{
  if (simulatorTruth()) $("instruction").value=currentTask()?.language || "";
  if (directVlm()) $("decision-parameters").open=true;
  refreshVlmProfile(); controls();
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
