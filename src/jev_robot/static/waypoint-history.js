"use strict";

const waypointStatusNames={
  planning:"规划中",active:"执行中",completed:"已完成",invalidated:"未完成 · 已重规划",
  failed:"未完成 · 已停止",cancelled:"未完成 · 已取消",interrupted:"未完成 · 已中断",
  superseded_by_task_completion:"任务已完成 · WP 未单独验收",rejected:"规划未通过",
  blocked:"规划受阻",observation_only:"仅补充观察",unverified_claim:"完成声明未通过验收",unknown:"状态未记录"
};
const waypointFailureNames={
  jev_requested_replan:"小脑请求重新规划当前目标。",unexpected_scene_change:"场景发生变化，原目标已失效。",
  no_local_motion_progress:"连续执行后未观察到有效运动进展。",repeated_finish_rejection:"多次完成声明未通过本地验收。",
  repeated_motor_answer_rejection:"多次电机通道回答未通过检查，未执行这些动作。",
  stale_jev_answer:"等待小脑时状态发生变化，回答已过期。",stale_motor_answer:"等待通道回答时状态发生变化，回答已过期。",
  plan_rejected:"方案未通过执行前检查。",motion_rejected:"运动方案未通过执行检查。",
  combined_motion_rejected:"组合运动未通过检查。",local_guard_failed:"执行条件不再满足，已停止当前动作。",
  subtask_physics_budget_exhausted:"当前子任务的物理时间预算已用尽。",reobservation_exhausted:"只读补测次数已用尽。",
  path_stopped_before_completion:"路径在达到验收条件前停止。",execution_guard_rejected:"执行前的约束检查未通过。",
  request_failed:"模型请求失败，未获得可用结果。",planner_blocked:"VLM 无法给出下一步方案。",
  infrastructure_interrupted:"运行进程中断，最终状态未经确认。",task_stopped:"任务已停止，当前目标未完成验收。",
  waypoint_stopped:"任务已停止，当前目标未完成验收。",waypoint_error:"执行发生异常，当前目标未完成验收。",
  waypoint_cancelled:"用户取消了任务，当前目标未完成验收。",
  measured_palm_surface_conflict:"下降路径检测到手掌净空不足，当前动作未执行，已重规划。",
  measured_relative_placement_conflict:"放置路径离邻近物体过近，当前动作未执行，已重规划。",
  container_placement_guard:"容器放置条件不再满足，当前目标已停止。",
  supported_push_alignment_reached:"被推动物体已到对齐位置，仍需从新位置完成后续推进。",
  supported_push_sideways_drift:"被推动物体偏离推进方向，已停止并重新定位。",
  supported_push_contact_lost:"指尖失去接触且物体不再跟进，已停止推进。",
  supported_push_contact_missed:"指尖未接触目标且物体未移动，已停止推进。",
  motion_channels_cannot_reach_reference:"当前运动通道无法到达参考目标。",
  contact_recovery_exhausted:"接触恢复次数已用尽，当前目标已停止。",
  gripper_aperture_stalled:"夹爪开度未观察到有效变化，当前目标已停止。"
};
const waypointSubtaskNames={ready:"待执行",running:"执行中",completed:"已完成",suspended:"已暂停",invalidated:"已失效"};
const waypointPhaseNames={waypoint_planning:"目标规划",planning:"目标规划",waypoint_stage_repair:"子任务修正",waypoint_subtask:"子任务选择",waypoint_channels:"运动通道选择",waypoint_sensor_verifier:"视觉条件判断"};

function waypointDuration(value) {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) return "未记录";
  if (value >= 60) return `${Math.floor(value/60)} 分 ${(value%60).toFixed(1)} 秒`;
  return `${value.toFixed(value > 0 && value < 1 ? 2 : 1)} 秒`;
}
function waypointTimestamp(value) {
  const date=new Date(value);
  if (!value || !Number.isFinite(date.getTime())) return "未记录";
  return new Intl.DateTimeFormat("zh-CN",{timeZone:"Australia/Perth",month:"2-digit",day:"2-digit",
    hour:"2-digit",minute:"2-digit",second:"2-digit",hourCycle:"h23"}).format(date);
}
function waypointOfficialCompletion(report={}) {
  return report.use_simulator_truth !== false || report.completion?.source === "official_task_verifier"
    || report.allowed_simulator_signals?.includes("task_success_boolean") === true;
}
function waypointStatus(record, sensorOnly=false) {
  if (record?.status === "superseded_by_task_completion" && sensorOnly) return "视觉声明完成 · WP 未单独验收";
  if (record?.failure?.kind === "supported_push_alignment_reached") return "已对齐 · 待续推";
  return waypointStatusNames[record?.status] || waypointStatusNames.unknown;
}
function waypointReason(record, sensorOnly=false) {
  const failure=record.failure;
  if (failure) {
    const rejectionDetail=failure.kind === "plan_rejected" && failure.details;
    if (rejectionDetail?.kind === "pickup_descent_conflict") {
      const part={palm:"手掌",finger_plus_y:"正 Y 侧手指",finger_minus_y:"负 Y 侧手指"}[rejectionDetail.part] || "夹爪";
      const views=Object.keys(rejectionDetail.view_hits || {}).map(key=>({fixed:"固定相机",wrist:"腕部相机"}[key] || key));
      const target=rejectionDetail.target ? `抓取 ${rejectionDetail.target} 时，` : "";
      const path=Number.isInteger(rejectionDetail.pose_index) ? `前往第 ${rejectionDetail.pose_index+1} 个路径点时` : "";
      const source=views.length ? `（${views.join("、")}）` : "";
      return `${target}${path}${part}净空不足${source}，未执行。`;
    }
    const legacyWristTarget=rejectionDetail?.stage === "admission" && typeof rejectionDetail.error === "string"
      && rejectionDetail.error.match(/^Wrist pickup of (.+?) needs /)?.[1];
    if (rejectionDetail?.kind === "wrist_measurement_required" || legacyWristTarget) {
      const target=rejectionDetail.target || legacyWristTarget || "抓取对象";
      return `${target} 缺少当前腕部掩码和深度，未执行。${rejectionDetail.can_measure === false ? "当前无法补测。" : ""}`;
    }
    if (failure.kind === "no_local_motion_progress" && failure.details?.cause === "all_channels_held")
      return "多轮中所有运动通道均选择保持，未观察到实际运动进展。";
    if (failure.kind === "no_local_motion_progress" && failure.details?.cause === "servo_no_motion")
      return "已下发运动命令，但多轮后仍未检测到实际运动进展。";
    const preflightNames={cartesian_path_unreachable:"路径逆运动学预检未通过，未执行。",
      measured_arm_surface_conflict:"轨迹预检检测到机械臂与观测表面重叠，方案未执行。",
      measured_palm_surface_conflict:"下降路径检测到手掌净空不足，方案未执行。",
      measured_relative_placement_conflict:"放置路径离邻近物体过近，方案未执行。",
      supported_push_height_unresolved:"没有找到同时满足支撑面净空和盘沿接触的推程高度，未执行。",
      supported_push_lookahead_unresolved:"预测停点未找到可达的后续推程，未执行。"};
    const preflight=failure.kind === "plan_rejected" && failure.details?.violations?.find(item=>preflightNames[item.type]);
    const rejectionNames={protocol:"VLM 返回格式或动作契约未通过检查，未执行。",
      preflight:"方案未通过预检，未执行。",admission:"方案无法推进当前目标，未执行。"};
    const rejection=failure.kind === "plan_rejected" && rejectionNames[failure.details?.stage];
    const explanation=(preflight && preflightNames[preflight.type]) || rejection || waypointFailureNames[failure.kind]
      || `当前目标已中断（${failure.kind || "原因未记录"}）。`;
    const details=failure.details || {};
    const values=[failure.error,typeof details === "string" ? details : details.error,
      details.message,details.reason].filter(value=>typeof value === "string" && value);
    const causeNames={all_channels_held:"所有运动通道均选择保持",servo_no_motion:"下发命令后未检测到运动"};
    if (details.cause) values.push(causeNames[details.cause] || details.cause);
    if (details.subtask) values.push(`子任务：${details.subtask}`);
    if (details.entity_id) values.push(`对象：${details.entity_id}`);
    if (details.stop_reason) values.push(`停止原因：${details.stop_reason}`);
    if (details.recovery_attempt != null && details.recovery_limit != null)
      values.push(`恢复次数：${details.recovery_attempt}/${details.recovery_limit}`);
    return values.length ? `${explanation} ${[...new Set(values)].join("；")}` : explanation;
  }
  if (record.status === "completed") return "当前 waypoint 已通过本地复核；不代表整项任务成功。";
  if (record.status === "superseded_by_task_completion") return sensorOnly
    ? "视觉目标判断满足，当前 WP 未单独验收；这不是官方成功判定，官方评分在执行结束后独立记录。"
    : "官方任务目标已通过，流程直接结束；当前 WP 未单独完成验收。";
  if (record.status === "observation_only") return "本次只补充观察信息，没有执行运动目标。";
  if (record.status === "planning") return "正在等待 VLM 返回方案，尚未执行。";
  if (record.status === "cancelled") return "用户取消了任务，当前目标未完成验收。";
  if (record.status === "interrupted") return "运行中断，最终状态未经确认。";
  if (record.status === "active") return record.snapshot?.completion_result === true
    ? "完成条件已满足，等待小脑提交完成并通过本地复核。" : "完成条件尚未满足，正在执行。";
  return "未记录具体原因，不能据此认定 WP 已完成。";
}
function waypointCondition(condition={}) {
  const symbols={lt:"<",le:"<=",gt:">",ge:">=",eq:"=",ne:"!="};
  switch (condition.kind) {
    case "pose_reached": return "到达目标位置与姿态";
    case "fact_equals": return `${condition.fact_ref} = ${String(condition.value)}`;
    case "metric_compare": return `${condition.metric_ref} ${symbols[condition.op] || condition.op} ${condition.value} ${condition.unit}`;
    case "event_observed": return `观察到事件 ${condition.event_ref}`;
    case "elapsed_time": return `目标激活后经过 ${waypointDuration(condition.seconds)}`;
    case "local_completion": return "局部完成条件满足";
    case "all": return "以下条件全部满足";
    case "any": return "以下条件至少一项满足";
    case "not": return "反向条件满足";
    default: return condition.kind || "完成条件未记录";
  }
}
function waypointRecords(detail) {
  if (detail.report?.waypoint_records?.length) return detail.report.waypoint_records;
  const snapshots=new Map((detail.report?.waypoints || []).map(item=>[item.id,item]));
  const active=detail.report?.active_waypoint;
  if (active) snapshots.set(active.id,active);
  for (const event of detail.trace || []) {
    if (event.type === "waypoint_activated" && !snapshots.has(event.data.id)) snapshots.set(event.data.id,event.data);
  }
  return [...snapshots.values()].map(snapshot=>({id:snapshot.id,status:snapshot.status || "unknown",snapshot,
    command:snapshot.plan?.command,requests:[],failure:snapshot.status === "failed"
      ? {kind:"task_stopped",error:detail.report?.error} : undefined}));
}
function waypointDefinition(rows) {
  const list=document.createElement("dl"); list.className="perception-facts";
  list.replaceChildren(...rows.map(([name,value])=>fact(name,value)));
  return list;
}
function waypointHeading(text) {
  const heading=document.createElement("h3"); heading.textContent=text; return heading;
}
function waypointObservationHasImage(observation) {
  return Boolean(observation.image_filename && Array.isArray(observation.image_size)
    && observation.image_size.length === 2
    && observation.image_size.every(size => Number.isInteger(size) && size > 0));
}

function waypointRecordObservations(detail, record) {
  const observations = (detail.waypoint_observations || []).filter(item => item.waypoint_id === record.id);
  const hideMissing = ["planning", "rejected", "blocked", "failed", "cancelled", "invalidated",
    "interrupted", "superseded_by_task_completion", "unverified_claim", "observation_only"].includes(record.status);
  if (hideMissing && !observations.some(waypointObservationHasImage)) return [];

  const referenceVersion = observations.reduce((latest, item) => Math.max(latest, item.reference_version || 0), 0);
  const latest = observations.filter(item => (item.reference_version || 0) === referenceVersion);
  const before = latest.find(item => item.capture_phase === "before") || latest.find(item => !item.capture_phase);
  const after = latest.find(item => item.capture_phase === "after");
  const instruction = (before || after || latest[0])?.instruction || record.command || record.snapshot?.plan?.command || "";
  const running = ["initializing", "queued", "running", "stopping"].includes(detail.run.status)
    && (!record.status || ["active", "planning"].includes(record.status));
  return [["before", before], ["after", after]].map(([phase, observation]) => {
    if (observation) return {...observation, capture_phase: phase};
    let reason = "未记录该阶段图像";
    if (phase === "after" && running) reason = "执行结束后记录";
    if (phase === "before" && !observations.length) reason = "未记录执行前图像";
    return {
      waypoint_id: record.id, reference_version: referenceVersion, capture_phase: phase,
      instruction, image_size: before?.image_size || after?.image_size, reason
    };
  });
}

function renderWaypointObservations(detail, containerId, observations, imageRoot = `/api/runs/${encodeURIComponent(detail.run.id)}/waypoint/observation/`) {
  const container = $(containerId);
  const currentId = detail.report?.active_waypoint?.id;
  const signature = JSON.stringify([detail.run.id, currentId, observations]);
  container.hidden = observations.length === 0;
  if (container.dataset.signature === signature) return;
  container.dataset.signature = signature;
  container.classList.add("waypoint-observation-pair");
  container.replaceChildren(...observations.map(observation => {
    const figure = document.createElement("figure");
    const caption = document.createElement("figcaption");
    const frame = document.createElement("div");
    const current = observation.waypoint_id === currentId;
    const phase = observation.capture_phase === "before" ? "执行前" : "执行后";
    const camera = {fixed: "第三视角", wrist: "腕部相机"}[observation.camera];
    const [width, height] = observation.image_size || [4, 3];
    figure.dataset.waypointId = observation.waypoint_id;
    figure.dataset.capturePhase = observation.capture_phase;
    figure.setAttribute("aria-current", String(current));
    caption.textContent = `${observation.waypoint_id} · ${phase}${camera ? ` · ${camera}` : ""}${current ? " · 当前" : ""} · v${observation.reference_version} · ${observation.instruction || ""}`;
    frame.className = "waypoint-observation-image";
    frame.style.aspectRatio = `${width} / ${height}`;

    if (waypointObservationHasImage(observation)) {
      const image = document.createElement("img");
      const original = document.createElement("a");
      const file = encodeURIComponent(observation.image_filename);
      image.src = imageRoot + file;
      image.alt = `${observation.waypoint_id} ${phase}相机画面`;
      image.loading = current ? "eager" : "lazy";
      image.width = width;
      image.height = height;
      frame.append(image);
      original.className = "text-link waypoint-original";
      original.href = image.src;
      original.target = "_blank";
      original.rel = "noopener";
      original.textContent = `原图 · ${width} × ${height} px`;
      original.setAttribute("aria-label", `${observation.waypoint_id} ${phase}原始图像`);
      caption.append(document.createElement("br"), original);

      const markers = observation.capture_phase === "after" ? [] : observation.markers || [];
      for (const [index, marker] of markers.entries()) {
        const point = marker.pixel;
        if (!Array.isArray(point) || point.length !== 2 || !point.every(Number.isFinite)
          || point[0] < 0 || point[1] < 0 || point[0] >= width || point[1] >= height) continue;
        const dot = document.createElement("span");
        dot.className = "waypoint-dot";
        dot.dataset.role = marker.role || (index < markers.length - 1 ? "intermediate" : "final");
        dot.style.left = `${100 * point[0] / width}%`;
        dot.style.top = `${100 * point[1] / height}%`;
        dot.title = marker.label || "Waypoint";
        dot.setAttribute("aria-label", dot.title);
        frame.append(dot);
      }
      const outside = markers.filter(marker => !marker.pixel);
      if (outside.length) {
        const note = document.createElement("span");
        note.className = "waypoint-out-of-view";
        note.textContent = `画面外：${outside.map(marker => marker.label || "Waypoint").join("、")}`;
        caption.append(document.createElement("br"), note);
      }
      figure.append(frame);
      if (observation.reason) {
        const reason = document.createElement("p");
        reason.className = "muted";
        reason.textContent = observation.reason;
        figure.append(reason);
      }
    } else {
      const label = document.createElement("span");
      frame.classList.add("waypoint-image-pending");
      label.textContent = observation.reason || "图像不可用";
      frame.append(label);
      figure.append(frame);
    }
    figure.append(caption);
    return figure;
  }));
}

function waypointActionName(task) {
  if (task?.mode === "gripper") return {open:"gripper (open)",close:"gripper (close)"}[task.gripper_target] || "gripper";
  return {translate:"translate",rotate:"rotate",pose:"pose",wait:"wait"}[task?.mode] || "未记录动作映射";
}
function waypointChoiceName(choice, record={}, channel) {
  if (channel && channel !== "action") {
    return {positive:`positive (+${channel.toUpperCase()})`,negative:`negative (-${channel.toUpperCase()})`,
      hold:"hold",open:"open",close:"close"}[choice] || choice;
  }
  if (!choice) return "未获得选择";
  const control={finish:"finish",reobserve:"reobserve",replan:"replan"}[choice];
  if (control) return control;
  const task=record.snapshot?.plan?.subtasks?.find(item=>item.id === choice)
    || record.requests?.map(request=>request.context?.selected_subtask).find(item=>item?.id === choice && item.mode);
  return waypointActionName(task);
}
function waypointProbability(value) {
  return typeof value === "number" && Number.isFinite(value) ? `${(value*100).toFixed(1)}%` : "未记录";
}
function waypointDecisionRows(detail, record) {
  const rows=new Map();
  const row=(key,step)=>{
    if (!rows.has(key)) rows.set(key,{step,requests:[]});
    return rows.get(key);
  };
  for (const request of record.requests || []) {
    if (request.provider !== "jev") continue;
    const step=request.step ?? request.context?.step;
    const entry=row(step ?? request.id,step);
    entry.requests.push(request);
    entry.choice=request.answers?.action?.choice || request.context?.selected_subtask?.id || entry.choice;
  }
  const feedback=[...(detail.report?.history || []),
    ...(detail.trace || []).filter(event=>event.type === "waypoint_feedback").map(event=>event.data)];
  for (const data of feedback.filter(data=>data.waypoint_id === record.id).concat(record.decisions || [])) {
    if (data.step == null) continue;
    const entry=row(data.step,data.step);
    entry.choice=data.selected_subtask || entry.choice;
    entry.execution=data.execution;
  }
  return [...rows.values()].sort((a,b)=>(a.step ?? Infinity)-(b.step ?? Infinity));
}
function waypointDecisionFeedback(entry, record, activeRun) {
  const execution=entry.execution;
  if (execution) {
    const duration=typeof execution.actual_seconds === "number" ? ` · ${execution.actual_seconds.toFixed(3)} s` : "";
    return `${execution.stop_reason || "block_complete"}${duration}`;
  }
  const failed=entry.requests.find(request=>["failed","cancelled","interrupted"].includes(request.status));
  if (failed) return {failed:"请求失败",cancelled:"已取消",interrupted:"已中断"}[failed.status];
  if (entry.requests.some(request=>request.status === "running")) return activeRun ? "等待小脑返回" : "请求已中断";
  if (entry.choice === "finish") return "已提交局部完成";
  if (entry.choice === "replan") return "请求重新规划";
  if (entry.choice === "reobserve") return "请求补充观测";
  return activeRun && record.status === "active" ? "待执行" : "未记录执行反馈";
}
function waypointControlRow(data, feedback="未记录执行反馈", record={}) {
  const execution=data.execution, row=document.createElement("tr");
  const values=[data.step ?? "未记录",waypointChoiceName(data.selected_subtask,record),
    xyz(execution?.target_tcp),xyz(execution?.actual_rotation_delta_rad),execution
      ? `${execution.stop_reason || "block_complete"} · ${Number(execution.actual_seconds).toFixed(3)} s` : feedback];
  for (const value of values) {const cell=document.createElement("td"); cell.textContent=String(value); row.append(cell);}
  return row;
}
function renderWaypointDecisions(detail, record, activeRun) {
  const container=document.createElement("div"); container.className="control-history waypoint-decisions";
  const table=document.createElement("table"); table.className="control-table";
  const head=$("control-rows").closest("table").tHead.cloneNode(true), body=document.createElement("tbody");
  for (const node of head.querySelectorAll("[id]")) node.removeAttribute("id");
  for (const entry of waypointDecisionRows(detail,record)) {
    const tr=waypointControlRow({step:entry.step,selected_subtask:entry.choice,execution:entry.execution},
      waypointDecisionFeedback(entry,record,activeRun),record);
    if (entry.requests.some(request=>["failed","cancelled","interrupted"].includes(request.status))) tr.className="control-failed";
    body.append(tr);
  }
  if (!body.children.length) {
    const tr=document.createElement("tr"), cell=document.createElement("td");
    cell.colSpan=5; cell.className="muted"; cell.textContent="尚无小脑动作决策"; tr.append(cell); body.append(tr);
  }
  table.append(head,body); container.append(table); return container;
}
function waypointRequestDetails(request, record, detail, openParts) {
  const content=document.createElement("div"); content.className="waypoint-request-content";
  const questions=request.questions || {}, answers=request.answers || {}, context=request.context || {};
  const selected=context.selected_subtask;
  const facts=[];
  if (request.step != null || context.step != null) facts.push(["决策轮次",request.step ?? context.step]);
  if (request.model || request.requested_model) facts.push(["模型",request.model || request.requested_model]);
  if (selected) facts.push(["执行子任务",selected.mode ? waypointActionName(selected) : waypointChoiceName(selected.id,record)]);
  if (context.enabled_subtasks) facts.push(["可选子任务",context.enabled_subtasks.map(id=>waypointChoiceName(id,record)).join("；") || "无"]);
  if (context.motor_frame) facts.push(["通道坐标系",context.motor_frame === "world" ? "世界坐标系 (world)" : context.motor_frame]);
  if (context.reason) facts.push(["规划原因",context.reason]);
  if (context.reasoning_effort) facts.push(["推理强度",context.reasoning_effort]);
  if (typeof request.images === "boolean") facts.push(["图像输入",request.images ? "有" : "无"]);
  if (request.provider === "gpt" && ["waypoint_planning","waypoint_stage_repair"].includes(request.phase)) {
    facts.push(["决策注入 Skill",Array.isArray(request.loaded_skills)
      ? request.loaded_skills.map(skill=>skill.id).filter(Boolean).join("、") || "无"
      : request.status === "running" ? "规划中" : "未记录"]);
  }
  const usage=request.usage || request.metrics?.reported_usage;
  if (usage) {
    facts.push(["输入 Token",formatTokenCount(usage.input_tokens)],["输出 Token",formatTokenCount(usage.output_tokens)]);
  }
  if (facts.length) content.append(waypointDefinition(facts));
  const choices=document.createElement("ul"); choices.className="waypoint-request-choices";
  for (const [key,answer] of Object.entries(answers)) {
    const item=document.createElement("li"), label=document.createElement("span"), result=document.createElement("strong");
    label.textContent={action:"子任务选择",x:"X 平移",y:"Y 平移",z:"Z 平移",rx:"RX 旋转",ry:"RY 旋转",rz:"RZ 旋转",gripper:"夹爪"}[key] || key;
    const probability=answer.probabilities?.[answer.choice];
    result.textContent=answer.choice != null ? `${waypointChoiceName(answer.choice,record,key)}${probability != null ? ` · ${waypointProbability(probability)}` : ""}`
      : typeof answer.noul === "number" ? `为真概率 ${waypointProbability(answer.noul)}` : JSON.stringify(answer);
    item.append(label,result);
    const error=context.channel_errors?.[key];
    if (error) {
      const measurement=document.createElement("small"), unit=key.startsWith("r") ? "rad" : "m";
      const number=value=>typeof value === "number" && Number.isFinite(value) ? `${Number(value.toPrecision(5))} ${unit}` : "未知";
      measurement.textContent=`目标误差 ${number(error.error)} · 容差 ${number(error.tolerance)}${error.reference_hold ? " · 参考保持轴" : ""}`;
      item.append(measurement);
    }
    choices.append(item);
  }
  if (choices.children.length) content.append(choices);
  if (request.answer) {
    const plan=request.answer.waypoint, summary=document.createElement("p");
    summary.className="waypoint-request-output";
    summary.textContent=plan ? `规划目标：${plan.command}${plan.subtasks?.length ? `；子任务：${plan.subtasks.map(task=>`${task.command} (${task.id})`).join("；")}` : ""}`
      : request.answer.summary || request.answer.blocking_reason || request.answer.status;
    content.append(summary);
  }
  if (!Object.keys(answers).length && !request.answer) {
    const empty=document.createElement("p"); empty.className="muted waypoint-request-output";
    empty.textContent=request.status === "running" ? "等待模型返回选择" : request.status === "failed" ? "请求失败，未获得可用选择" : "该请求的具体选择未记录";
    content.append(empty);
  }
  const raw=document.createElement("details"), summary=document.createElement("summary");
  raw.dataset.part=`request:${request.id}`; raw.open=openParts.has(raw.dataset.part);
  summary.textContent="问题、候选项与原始回答"; raw.append(summary);
  for (const key of new Set([...Object.keys(questions),...Object.keys(answers)])) {
    const question=questions[key] || {}, answer=answers[key] || {};
    raw.append(waypointHeading(`${key} · ${question.type || answer.type || "类型未记录"}`));
    if (question.instructions) {
      const instructions=document.createElement("p"); instructions.className="waypoint-question-instructions";
      instructions.textContent=typeof question.instructions === "string" ? question.instructions : JSON.stringify(question.instructions,null,2);
      raw.append(instructions);
    }
    const options=document.createElement("ul"); options.className="waypoint-question-options";
    for (const [choice,criteria] of Object.entries(question.criteria || answer.probabilities || {})) {
      const option=document.createElement("li"), name=document.createElement("strong"), description=document.createElement("p");
      option.dataset.selected=String(choice === answer.choice);
      name.textContent=`${choice === answer.choice ? "已选 · " : ""}${waypointChoiceName(choice,record,key)} · ${waypointProbability(answer.probabilities?.[choice])}`;
      description.textContent=typeof criteria === "string" ? criteria : question.criteria ? JSON.stringify(criteria) : "";
      option.append(name,description); options.append(option);
    }
    raw.append(options);
  }
  const pre=document.createElement("pre");
  pre.textContent=JSON.stringify({context,questions,answers:request.answers,answer:request.answer,metrics:request.metrics,usage:request.usage},null,2);
  raw.append(pre);
  const links=document.createElement("div"); links.className="waypoint-request-links";
  const link=(url,label)=>{
    const anchor=document.createElement("a"); anchor.className="text-link"; anchor.href=url;
    anchor.target="_blank"; anchor.rel="noopener"; anchor.textContent=label; links.append(anchor);
  };
  const base=`/api/runs/${encodeURIComponent(detail.run.id)}`;
  if (request.provider === "jev" && Number.isInteger(request.first_call) && request.last_call >= request.first_call) {
    for (let call=request.first_call; call<=(request.last_call ?? request.first_call); call++) {
      link(`${base}/archive/${String(call).padStart(3,"0")}-request.json`,`#${call} 请求 JSON`);
    }
    if (request.status === "succeeded" || request.status === "failed") {
      const call=request.last_call ?? request.first_call, kind=request.status === "succeeded" ? "response" : "error";
      link(`${base}/archive/${String(call).padStart(3,"0")}-${kind}.json`,kind === "response" ? "响应 JSON" : "错误 JSON");
    }
  } else if (request.provider === "gpt" && Number.isInteger(request.request)) {
    const prefix=`${base}/waypoint/gpt/${String(request.request).padStart(4,"0")}`;
    link(`${prefix}-request.json`,"请求 JSON");
    if (request.status === "succeeded") link(`${prefix}-response.json`,"响应 JSON");
  }
  raw.append(links); content.append(raw);
  return content;
}
function renderWaypointRecords(detail, records) {
  const container=$("waypoint-records");
  const sameRun=container.dataset.runId === detail.run.id;
  const previous=new Map(sameRun ? [...container.children].map(node=>[node.dataset.waypointId,node]) : []);
  container.dataset.runId=detail.run.id;
  const nodes=records.map(record=>{
    const entry=previous.get(record.id) || document.createElement("details");
    entry.className="waypoint-record"; entry.dataset.waypointId=record.id;
    const activeRun=["initializing","queued","running","stopping"].includes(detail.run.status);
    const live=activeRun && ["active","planning"].includes(record.status);
    const signature=JSON.stringify([detail.run.id,decisionName(detail),record,waypointDecisionRows(detail,record),detail.run.status,detail.report?.use_simulator_truth,waypointOfficialCompletion(detail.report),detail.waypoint_observations?.filter(item=>item.waypoint_id === record.id),live ? Math.floor(Date.now()/1000) : null]);
    if (entry.dataset.signature === signature) return entry;
    entry.dataset.signature=signature;
    const openParts=new Set([...entry.querySelectorAll("details[data-part][open]")].map(node=>node.dataset.part));
    const summary=entry.querySelector(":scope > summary") || document.createElement("summary");
    const name=summary.querySelector("strong") || document.createElement("strong"),
      command=summary.querySelector(".waypoint-record-command") || document.createElement("span"),
      statusGroup=summary.querySelector(".waypoint-record-status-group") || document.createElement("span"),
      status=statusGroup.querySelector(".waypoint-record-status") || document.createElement("span"),
      elapsed=summary.querySelector(".waypoint-record-elapsed") || document.createElement("span"),
      chevron=summary.querySelector(".waypoint-record-chevron") || document.createElement("span");
    name.textContent=record.id;
    const description=record.command || record.snapshot?.plan?.command || "未生成可执行目标";
    if (command.textContent !== description) command.textContent=description;
    command.onclick=event=>event.preventDefault();
    command.className="waypoint-record-command";
    const plannerRequest=[...(record.requests || [])].reverse().find(request=>
      request.provider === "gpt" && ["waypoint_planning","waypoint_stage_repair","planning"].includes(request.phase));
    const loadedSkills=plannerRequest?.loaded_skills;
    status.className="waypoint-record-status"; status.dataset.status=record.status;
    status.textContent=waypointStatus(record,!waypointOfficialCompletion(detail.report));
    statusGroup.className="waypoint-record-status-group";
    elapsed.className="waypoint-record-elapsed";
    elapsed.textContent=waypointDuration(record.task_seconds);
    elapsed.title="WP 用时，已扣除记录到的传输等待和显示开销";
    if (!statusGroup.contains(status)) statusGroup.append(status);
    if (!statusGroup.contains(elapsed)) statusGroup.append(elapsed);
    chevron.className="waypoint-record-chevron"; chevron.setAttribute("aria-hidden","true"); chevron.textContent=">";
    if (!summary.children.length) summary.append(name,command,statusGroup,chevron);
    summary.title=`${record.id} 详情`;
    const body=document.createElement("div"); body.className="waypoint-record-body";
    const injectedSkills=Array.isArray(loadedSkills)
      ? loadedSkills.map(skill=>skill.id).filter(Boolean).join("、") || "无"
      : record.status === "planning" ? "规划中" : "未记录";
    body.append(waypointDefinition([["决策注入 Skill",injectedSkills]]));
    const expanded=document.createElement("details"), expandedSummary=document.createElement("summary");
    expanded.dataset.part="details"; expanded.open=openParts.has("details"); expandedSummary.textContent="详情";
    expanded.append(expandedSummary);
    const reason=document.createElement("p"); reason.className="waypoint-record-reason"; reason.textContent=waypointReason(record,!waypointOfficialCompletion(detail.report));
    const abnormal=Boolean(record.failure) || ["invalidated","failed","cancelled","interrupted","rejected","blocked","unverified_claim"].includes(record.status);
    if (abnormal) body.append(reason);
    else expanded.append(reason);
    const snapshot=record.snapshot || {};
    const completed=snapshot.completion_result === true ? "已满足" : snapshot.completion_result === false ? "未满足" : "未记录";
    expanded.append(waypointDefinition([
      ["完成条件",completed],["WP 用时",waypointDuration(record.task_seconds)],
      ["VLM 用时",waypointDuration(record.gpt_task_seconds)],
      ["小脑用时",waypointDuration(record.jev_task_seconds)],["小脑模型",decisionName(detail)],
      ["物理时间",waypointDuration(record.physics_seconds)],["开始时间 · UTC+8",waypointTimestamp(record.started_at)],
      ["激活时间 · UTC+8",waypointTimestamp(record.activated_at)],["结束时间 · UTC+8",record.finished_at ? waypointTimestamp(record.finished_at)
        : ["active","planning"].includes(record.status) ? "尚未结束" : "未记录"]
    ]));
    const image=entry.querySelector(".waypoint-record-images") || document.createElement("div");
    image.className="waypoint-observations waypoint-observation-pair waypoint-record-images"; image.id=`waypoint-images-${record.id}`;
    expanded.append(waypointHeading("子任务进度"));
    const subtasks=document.createElement("ul"); subtasks.className="waypoint-checks";
    for (const task of snapshot.plan?.subtasks || []) {
      const item=document.createElement("li"), label=document.createElement("span"), value=document.createElement("strong");
      label.textContent=task.command || task.id;
      value.textContent=waypointSubtaskNames[snapshot.subtask_states?.[task.id]] || "未记录";
      item.append(label,value); subtasks.append(item);
    }
    if (!subtasks.children.length) {const item=document.createElement("li"); item.textContent="未记录子任务进度"; subtasks.append(item);}
    expanded.append(subtasks,waypointHeading("完成验收"));
    const checks=document.createElement("ul"); checks.className="waypoint-checks";
    for (const check of record.completion_checks || record.execution_evidence?.local_completion?.condition_results || []) {
      const item=document.createElement("li"), label=document.createElement("span"), value=document.createElement("strong");
      label.textContent=waypointCondition(check.condition);
      value.textContent=check.result === true ? "已满足" : check.result === false ? "未满足" : "无法确认";
      value.className=check.result === true ? "check-supported" : "check-uncertain";
      item.append(label,value); checks.append(item);
    }
    if (!checks.children.length) {const item=document.createElement("li"); item.textContent="未记录逐项验收结果"; checks.append(item);}
    expanded.append(checks,waypointHeading("模型请求"));
    const requests=document.createElement("div"); requests.className="waypoint-request-list";
    for (const request of record.requests || []) {
      const row=document.createElement("div"); row.className="waypoint-request";
      const title=document.createElement("strong"), time=document.createElement("span"), duration=document.createElement("span"), result=document.createElement("span");
      title.textContent=`${request.provider === "gpt" ? "VLM" : "小脑"} · ${waypointPhaseNames[request.phase] || request.phase || "请求"}`;
      time.textContent=`${waypointTimestamp(request.started_at)} → ${request.finished_at ? waypointTimestamp(request.finished_at) : request.status === "running" ? "进行中" : "未记录"}`;
      time.title="请求开始和结束时间 · UTC+8";
      const running=["initializing","queued","running","stopping"].includes(detail.run.status) && request.status === "running";
      const elapsed=running && request.started_at ? Math.max(0,(Date.now()-Date.parse(request.started_at))/1000) : request.elapsed_seconds;
      duration.textContent=waypointDuration(elapsed);
      duration.title="请求墙钟用时，含重试和等待";
      result.textContent={succeeded:"成功",failed:"失败",cancelled:"已取消",running:"进行中",interrupted:"已中断"}[request.status] || "未记录";
      result.className="waypoint-request-status"; result.dataset.status=request.status;
      row.append(title,time,duration,result);
      if (request.first_call != null && request.last_call >= request.first_call) {
        const calls=document.createElement("span"); calls.className="muted waypoint-request-calls";
        calls.textContent=`请求 #${request.first_call}${request.last_call > request.first_call ? `-${request.last_call} · 含重试` : ""}`; row.append(calls);
      }
      if (request.error) {const error=document.createElement("p"); error.className="waypoint-request-error"; error.textContent=request.error; row.append(error);}
      row.append(waypointRequestDetails(request,record,detail,openParts));
      requests.append(row);
    }
    if (!requests.children.length) {const empty=document.createElement("p"); empty.className="muted"; empty.textContent="该 WP 的模型请求未记录"; requests.append(empty);}
    const raw=document.createElement("details"), rawSummary=document.createElement("summary"), pre=document.createElement("pre");
    raw.dataset.part="raw"; rawSummary.textContent="完整目标与执行状态"; pre.textContent=JSON.stringify({snapshot,execution_evidence:record.execution_evidence,failure:record.failure},null,2);
    raw.open=Boolean(entry.querySelector('[data-part="raw"]')?.open);
    raw.append(rawSummary,pre); expanded.append(requests,raw);
    body.append(image,renderWaypointDecisions(detail,record,activeRun),expanded);
    const previousBody=entry.querySelector(":scope > .waypoint-record-body");
    if (previousBody) previousBody.replaceWith(body);
    else entry.append(summary,body);
    return entry;
  });
  // Keep unchanged descriptions attached so polling does not clear text selections.
  const retained=new Set(nodes);
  for (const child of [...container.children]) if (!retained.has(child)) child.remove();
  nodes.forEach((node,index)=>{
    if (container.children[index] !== node) container.insertBefore(node,container.children[index] || null);
  });
  for (const record of records) {
    const id=`waypoint-images-${record.id}`;
    if ($(id)) renderWaypointObservations(detail, id, waypointRecordObservations(detail, record));
  }
  if (!nodes.length) {const empty=document.createElement("p"); empty.className="muted"; empty.textContent="尚无 Waypoint 记录"; container.append(empty);}
}

function renderWaypoint(detail) {
  const {report={},trace=[]}=detail, records=waypointRecords(detail);
  const truth=recordedTruth(detail.run, detail.execution, report);
  const wp=report.active_waypoint || report.waypoints?.at(-1) || records.at(-1)?.snapshot;
  const observation=trace.filter(row=>row.type === "waypoint_observation").at(-1)?.data.observation;
  const selected=trace.filter(row=>row.type === "waypoint_subtask_selected").at(-1)?.data;
  const facts=observation?.facts || {}, timing=report.timing || {};
  const activeRun=["initializing","queued","running","stopping"].includes(detail.run.status);
  $("state-title").textContent="任务概览";
  const cold=detail.execution?.decision_load_seconds ?? report.decision_load_seconds;
  $("state-source").textContent=`本次任务累计 · 小脑 ${decisionName(detail)}`
    + (cold>0 ? ` · 启动加载 ${waypointDuration(cold)}（单列）` : "");
  $("state-facts").classList.add("waypoint-timing-facts");
  $("state-facts").replaceChildren(...[
    ["任务结果",detail.run.status === "preview_ready" ? "场景就绪" : report.completion?.verified === true ? (!waypointOfficialCompletion(report)
      ? "视觉验收通过 · 官方评分另列" : "已完成 · 官方目标通过") : activeRun ? "进行中" : report.status === "cancelled" ? "已取消 · 未完成" : report.status === "interrupted" ? "已中断 · 最终状态未知" : "已停止 · 未完成"],
    [timing.task_timing_source === "estimated" ? "任务耗时 · 估算" : "任务耗时",
      activeRun && timing.task_seconds == null ? "等待首个成功请求" : waypointDuration(timing.task_seconds)],
    ["VLM 用时",waypointDuration(timing.gpt_task_seconds)],["小脑用时",waypointDuration(timing.jev_task_seconds)],
    ["物理时间",waypointDuration(timing.physics_seconds)]
  ].map(([key,value])=>fact(key,value)));
  const raw=waypointDuration(timing.workflow_seconds ?? detail.run.duration_s);
  $("state-facts").title=`任务耗时从首个成功请求发起时起算，扣除记录到的传输等待和显示开销。原始运行时长 ${raw}。`
    + (timing.task_timing_source === "estimated" ? "历史记录的显示开销可能未单独计量。" : "");
  $("robot-state-panel").hidden=false;
  $("robot-state-panel").append($("model-state-details"));
  $("robot-state-source").textContent=observation ? `观测 #${observation.observation_id ?? "未知"}` : "尚无观测";
  const gripper={open:"打开",close:"闭合",closed:"闭合",hold_position:"保持当前位置",hold:"保持"};
  const selectedRecord=records.find(record=>record.id === selected?.waypoint_id)
    || (!selected?.waypoint_id ? records.find(record=>record.id === wp?.id) : undefined);
  const selectedChoice=selected?.choice ? waypointChoiceName(selected.choice,selectedRecord) : "待选择";
  const currentChoice=activeRun ? selectedChoice : "已结束";
  $("robot-state-facts").replaceChildren(...[
    ["当前 WP",report.active_waypoint?.id || "无"],["当前子任务",currentChoice],
    ["TCP 位置 · m",xyz(facts["robot.tcp_position"]?.value)],
    ["夹爪命令",gripper[facts["robot.gripper_command"]?.value] || facts["robot.gripper_command"]?.value || "未知"],
    ["路径进度",wp?.poses?.length ? `${wp.cursor+1} / ${wp.poses.length}` : "无运动路径"],
    ["任务观测",facts["task.success"]?.value === true ? "任务目标已满足" : facts["task.success"]?.value === false ? "任务目标未满足" : "未知"]
  ].map(([key,value])=>fact(key,value)));
  const current=records.find(record=>record.id === wp?.id) || records.at(-1);
  const currentStatus=waypointStatus(current,!waypointOfficialCompletion(report));
  $("waypoint-status").textContent=current ? `${current.id} · ${currentStatus}` : "待规划";
  $("waypoint-command").textContent=current?.command || wp?.plan?.command || "";
  const shown=wp || current ? waypointRecordObservations(detail,{...current,id:wp?.id || current.id}) : [];
  renderWaypointObservations(detail, "waypoint-observations", shown);
  $("waypoint-observation-legend").hidden = !shown.some(waypointObservationHasImage);
  $("waypoint-facts").replaceChildren(...[
    ["WP 数量",records.length],["已完成",records.filter(record=>record.status === "completed").length],
    ["重规划",report.replans || 0],["完成声明未通过",report.finish_rejections || 0],["通道拒绝",report.motor_rejections || 0]
  ].map(([key,value])=>fact(key,value)));
  renderWaypointRecords(detail,records);
  const safety=report.safety_policy === "native_mujoco_model" ? "MuJoCo 原模型约束（非硬件安全）" : report.safety_policy === "sensor_driver" ? "传感器驱动检查（非硬件安全）" : report.safety_policy === "project_guards" ? "项目约束" : "旧记录未声明";
  $("waypoint-config").replaceChildren(...[
    ["控制协议",report.protocol || "gpt-waypoint-hierarchy-v2"],["安全基准",safety],
    ["观测来源",truth === false ? "视觉 + 深度 + 编码器" : truth === true ? "模拟器真值" : "未记录"],
    ...(report.use_simulator_truth === false ? [["完成依据",waypointOfficialCompletion(report) ? "官方成功布尔值（不读取物体真值）" : "当前视觉与传感器测量（非官方判定）"],
      ["独立评分",report.false_completion === true ? "视觉声称完成，官方未通过" : report.independent_task_success === true ? "官方独立评分通过" : "未通过或尚未评分"]] : []),
    ["VLM 模型",report.gpt?.model || detail.execution?.gpt_model || "未调用"],
    ["VLM 强度",report.gpt?.reasoning_effort || detail.execution?.gpt_reasoning_effort || "默认"],
    ["VLM 输入用量",`${formatTokenCount(report.gpt?.input_tokens)} token`],
    ["VLM 输出用量",`${formatTokenCount(report.gpt?.output_tokens)} token`],
    ["小脑输入用量",`${formatTokenCount(report.input_tokens)} token`],
    ["小脑输出用量",`${formatTokenCount(report.output_tokens)} token`],
    ["Episode",report.episode_id || "未记录"],["TaskSpec",report.task_spec_hash || "未记录"]
  ].map(([key,value])=>fact(key,value)));
  $("control-action").textContent=selectedChoice;
  $("control-round").textContent=`第 ${report.decisions || 0} 轮`;
  const model=trace.filter(row=>row.type === "waypoint_jev_state").at(-1)?.data.state;
  $("model-state").textContent=model ? JSON.stringify(model,null,2) : "暂无请求";
  $("waypoint-timeline").replaceChildren(...trace.filter(row=>["waypoint_completed","waypoint_invalidated","waypoint_finish_rejected","waypoint_motor_rejected","waypoint_gpt_error","waypoint_error","waypoint_stopped","waypoint_task_completed"].includes(row.type)).map(event=>{
    const row=document.createElement("div"); row.className="waypoint-event";
    const reason=event.data.error || event.data.kind || "";
    row.textContent=`${event.data.waypoint_id || event.data.previous_waypoint?.id || ""} ${event.message}${reason ? `: ${reason}` : ""}`; return row;
  }));
  $("control-rows").replaceChildren(...trace.filter(row=>row.type === "waypoint_feedback")
    .sort((a,b)=>(a.data.step ?? Infinity)-(b.data.step ?? Infinity))
    .map(event=>waypointControlRow(event.data,undefined,records.find(record=>record.id === event.data.waypoint_id))));
}
