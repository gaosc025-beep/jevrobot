"use strict";

const MODEL_PRICE_STORAGE = "jev-robot-model-prices-v1";
const tokenCount = value => Number.isSafeInteger(value) && value >= 0 ? value : null;
const validTokenPrice = price => Array.isArray(price) && price.length === 3
  && price.every(value=>typeof value === "number" && Number.isFinite(value) && value >= 0);
let customModelPrices={};
try {
  const stored=JSON.parse(globalThis.localStorage?.getItem(MODEL_PRICE_STORAGE) || "{}");
  if (stored && typeof stored === "object" && !Array.isArray(stored)) customModelPrices=stored;
} catch {}
function modelTokenPrice(model) {
  if (Object.hasOwn(customModelPrices,model) && validTokenPrice(customModelPrices[model])) return customModelPrices[model];
  return null;
}

function gptCostMetrics(detail) {
  const gpt=detail.report?.gpt || {}, byRequest=new Map();
  const candidates=(detail.report?.waypoint_records || []).flatMap(record=>[
    ...(record.requests || []).filter(item=>item.provider === "gpt").map(item=>item.metrics), record.gpt_metrics]);
  for (const event of detail.trace || []) {
    if (["waypoint_gpt_metrics","gpt_metrics"].includes(event.type)) candidates.push(event.data);
    if (event.type === "waypoint_gpt_answer") candidates.push(event.data?.metrics);
  }
  candidates.push(gpt.last_request_metrics);
  for (const metrics of candidates) {
    if (!metrics) continue;
    const request=metrics.request ?? (gpt.requests === 1 ? 1 : null);
    if (request != null) byRequest.set(request,metrics);
  }
  return [...byRequest.values()];
}

const concreteJevModel = model => typeof model === "string" && model.trim()
  && !["jev-latest","jev-preview"].includes(model) ? model : null;

function jevModelIdentity(detail) {
  const report=detail.report || {}, execution=detail.execution || {}, trace=detail.trace || [];
  const answers=trace.filter(event=>event.type === "jev_answer").map(event=>event.data?.model).reverse();
  const request=trace.filter(event=>event.type === "jev_request").at(-1)?.data?.model;
  const recorded=[report.jev_model,report.jev?.model,execution.jev_model];
  return {
    model:[...answers,...recorded].map(concreteJevModel).find(Boolean) || null,
    requestedModel:report.jev_requested_model || report.jev?.requested_model || request
      || execution.jev_model || recorded.find(Boolean) || answers.find(Boolean) || null
  };
}

function gptInputDetails(usage) {
  return usage.input_tokens_details ?? usage.prompt_tokens_details ?? {};
}

function gptCostBreakdown(metrics, input, output) {
  let cached=0, coveredInput=0, seenInput=0, seenOutput=0;
  const notes=[];
  let partial=false;
  for (const item of metrics) {
    if (item.usage_complete === false) {partial=true; notes.push("部分请求用量未回报");}
    const perWire=Array.isArray(item.wire_usages);
    const usages=perWire ? item.wire_usages : [item.reported_usage || item.usage || {}];
    for (const usage of usages) {
      const details=gptInputDetails(usage);
      const inputs=tokenCount(usage.input_tokens ?? usage.prompt_tokens) ?? 0;
      const outputs=tokenCount(usage.output_tokens ?? usage.completion_tokens) ?? 0;
      if (seenInput + inputs > input || seenOutput + outputs > output) {
        partial=true; notes.push("请求用量与汇总不一致");
        continue;
      }
      seenInput+=inputs; seenOutput+=outputs;
      const cache=tokenCount(usage.cached_tokens ?? (perWire ? null : item.cached_tokens) ?? details.cached_tokens);
      const reads=Math.min(cache ?? 0,inputs);
      if (cache != null) {cached+=reads; coveredInput+=inputs;}
    }
  }
  if (coveredInput < input) notes.push("未回报的缓存用量按普通输入估算");
  return {cached,partial,notes};
}

function estimateModelCosts(detail) {
  const report=detail.report || {}, execution=detail.execution || {};
  const gpt=report.gpt || {}, jev=report.jev || report;
  const jevIdentity=jevModelIdentity(detail);
  const gptModel=gpt.model || execution.gpt_model;
  const effort=gpt.reasoning_effort ?? execution.gpt_reasoning_effort;
  const metrics=gptCostMetrics(detail);
  if (metrics.length === 0 && Array.isArray(gpt.wire_usages)) metrics.push({wire_usages:gpt.wire_usages,
    usage_complete:gpt.wire_usages.length === gpt.calls});
  const providers=[["gpt",gpt,gptModel,gptModel],["jev",jev,jevIdentity.model,jevIdentity.requestedModel]]
    .map(([provider,usage,model,requestedModel])=>{
    const input=tokenCount(usage.input_tokens), output=tokenCount(usage.output_tokens);
    const unused=(usage.calls === 0 && !input && !output)
      || (provider === "gpt" && !report.gpt && !execution.gpt_model);
    const priceModel=model || requestedModel;
    const result={provider,model:model || (unused ? "未调用" : requestedModel ? "实际型号待返回" : "型号未记录"),
      priceModel,reasoningEffort:provider === "gpt" ? effort : null,amount:null,
      partial:Boolean(report.usage_checkpoint_only),notes:[]};
    if (unused) return {...result,amount:0,notes:["未调用"]};
    if (!priceModel) return {...result,notes:["型号未记录，无法匹配单价"]};
    const price=modelTokenPrice(priceModel);
    if (!price) return {...result,notes:["单价未收录"]};
    if (!model) result.notes.push(`实际型号尚未回报，暂按请求 ${requestedModel} 的单价估算`);
    if (input == null || (price[2] > 0 && output == null)) return {...result,notes:["用量未完整回报"]};
    let cached=0;
    if (provider === "gpt") {
      const breakdown=gptCostBreakdown(metrics,input,output || 0);
      cached=breakdown.cached;
      result.partial ||= breakdown.partial;
      result.notes.push(...breakdown.notes);
      if (effort) result.notes.push(`推理强度 ${effort}。推理 Token 已包含在输出用量中。`);
    }
    result.amount=((input-cached)*price[0]+cached*price[1]+(output || 0)*price[2])/1e6;
    result.notes.push(`每百万 Token：输入 $${price[0]} / 缓存 $${price[1]} / 输出 $${price[2]}`);
    result.notes.push(`已回报：输入 ${input.toLocaleString()} / 缓存 ${cached.toLocaleString()} / 输出 ${output == null ? "未知" : output.toLocaleString()}`);
    if (report.usage_checkpoint_only) result.notes.push("仅统计中断前已保存的用量");
    return result;
  });
  return {providers,partial:providers.some(item=>item.partial),total:providers.every(item=>item.amount != null)
    ? providers.reduce((sum,item)=>sum+item.amount,0) : null};
}

function modelCostText(amount) {
  if (amount == null) return "待估算";
  return amount > 0 && amount < .0001 ? "< $0.0001" : `$${amount.toFixed(4)}`;
}

function renderModelCosts(detail) {
  const costs=estimateModelCosts(detail);
  $("total-cost").textContent=modelCostText(costs.total);
  $("cost-status").hidden=!costs.partial;
  $("total-cost").title="按参考单价和已回报用量估算。实际费用以供应商账单为准。";
  for (const item of costs.providers) {
    $(`${item.provider}-cost-model`).textContent=`${item.provider === "gpt" ? "GPT" : "Jev"} · ${item.model}`
      + (item.reasoningEffort ? ` · ${item.reasoningEffort}` : "");
    $(`${item.provider}-cost`).textContent=item.amount == null
      ? (item.notes.includes("单价未收录") ? "待补单价"
        : item.notes.includes("型号未记录，无法匹配单价") ? "待补型号" : "用量未知") : modelCostText(item.amount);
    $(`${item.provider}-cost-row`).title=[...new Set(item.notes)].join("\n");
  }
}

function openModelPriceSettings() {
  const detail=ui.detail || {report:{calls:0,gpt:{calls:0,model:$("gpt-model").value}}};
  const costs=estimateModelCosts(detail);
  for (const item of costs.providers) {
    const model=item.priceModel || (item.provider === "gpt" ? $("gpt-model").value : ui.modelStatus?.model);
    const group=$(`${item.provider}-price-fields`);
    group.dataset.model=model || "";
    group.disabled=!model;
    $(`${item.provider}-price-model`).textContent=`${item.provider === "gpt" ? "GPT" : "Jev"} · ${item.model}`;
    const price=modelTokenPrice(model);
    ["input","cached","output"].forEach((field,index)=>{
      $(`${item.provider}-price-${field}`).value=price ? price[index] : "";
    });
  }
  $("price-error").hidden=true;
  $("model-price-dialog").showModal();
}

function saveModelPriceSettings(event) {
  event.preventDefault();
  const updated={...customModelPrices};
  for (const provider of ["gpt","jev"]) {
    const group=$(`${provider}-price-fields`), model=group.dataset.model;
    if (!model || group.disabled) continue;
    const fields=["input","cached","output"].map(field=>$(`${provider}-price-${field}`).value.trim());
    if (fields.every(value=>value === "")) {
      delete updated[model];
      continue;
    }
    const price=fields.map(Number);
    if (fields.some(value=>value === "") || !validTokenPrice(price) || price[1] > price[0]) {
      $("price-error").textContent="请填写非负单价，缓存输入单价不能高于普通输入。";
      $("price-error").hidden=false;
      return;
    }
    updated[model]=price;
  }
  try {
    localStorage.setItem(MODEL_PRICE_STORAGE,JSON.stringify(updated));
  } catch {
    $("price-error").textContent="无法保存单价，请检查浏览器本地存储权限。";
    $("price-error").hidden=false;
    return;
  }
  customModelPrices=updated;
  $("model-price-dialog").close();
  if (ui.detail) renderModelCosts(ui.detail);
}
