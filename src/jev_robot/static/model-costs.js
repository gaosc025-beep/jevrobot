"use strict";

const MODEL_PRICE_STORAGE = "jev-robot-model-prices-v1";
// Standard USD per million tokens. See the pricing links in the workbench. Updated 2026-12-15.
const referencePrices = {
  // DeepSeek peak rates, 2026-12-17. No OpenAI long-context or write premiums.
  "deepseek-flash":[.3,.006,1.2], "deepseek-v4-pro":[1.32,.044,3.96],
  "gpt-6.3-astra":[8,.4,40],
  "gpt-6.2-sol":[2,.1,10], "gpt-6.2-astra":[8,.4,40], "gpt-6.1-sol":[2,.1,10],
  "gpt-6-sol":[2,.2,10], "gpt-6-astra":[10,1,50], "gpt-5.6-sol":[5,.5,30],
  "jev-latest":[.042,.042,0], "jev-1.14.0":[.042,.042,0], "jev-1.13.0":[.042,.042,0]
};
const tokenCount = value => Number.isSafeInteger(value) && value >= 0 ? value : null;
const validTokenPrice = price => Array.isArray(price) && price.length === 3
  && price.every(value=>typeof value === "number" && Number.isFinite(value) && value >= 0);
let customModelPrices={};
try {
  const stored=JSON.parse(globalThis.localStorage?.getItem(MODEL_PRICE_STORAGE) || "{}");
  if (stored && typeof stored === "object" && !Array.isArray(stored)) customModelPrices=stored;
} catch {}
function modelTokenPrice(model) {
  if (!model || typeof model !== "string") return null;
  const base=model.replace(/^openai\//,"").replace(/-\d{4}-\d{2}-\d{2}$/,"");
  for (const key of [model,base]) {
    if (Object.hasOwn(customModelPrices,key) && validTokenPrice(customModelPrices[key])) return customModelPrices[key];
    if (Object.hasOwn(referencePrices,key)) return referencePrices[key];
  }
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
  const backend=report.backend || report.jev?.backend;
  const local=execution.decision_repository || report.decision_repository
    || (typeof backend==="string" && backend.startsWith("local/") ? backend.slice(6) : null)
    || execution.decision_model || report.decision_model || detail.run?.decision_model;
  if (local) return {model:local, requestedModel:local, local:true};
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

function gptCostBreakdown(metrics, input, output, standardPrice, totalCached=null) {
  let cached=0, coveredInput=0, seenInput=0, seenOutput=0;
  let premium=0, writes=0, longWrites=0, longRequests=0;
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
      if (standardPrice) {
        const ttl=details.cache_write_tokens_details || {};
        const w12=tokenCount(ttl.ttl_12h_tokens) ?? 0, w30=tokenCount(ttl.ttl_30m_tokens) ?? 0;
        const written=Math.min(tokenCount(details.cache_write_tokens) ?? w12+w30,inputs-reads);
        const extended=Math.min(w12,written);
        writes+=written; longWrites+=extended;
        // Writes are already in ordinary input. Only the retention premium remains.
        const writePremium=((written-extended)*.25+extended*1.5)*standardPrice[0];
        premium+=writePremium;
        if (inputs>272000 && (perWire || item.wire_calls===1)) {
          longRequests++;
          premium+=(inputs-reads)*standardPrice[0]+reads*standardPrice[1]+outputs*standardPrice[2]*.5+writePremium;
        }
      }
    }
  }
  if (coveredInput < input && totalCached!=null && cached<=totalCached && totalCached<=input) {
    cached=totalCached;
    coveredInput=input;
  }
  if (coveredInput < input) notes.push("未回报的缓存用量按普通输入估算");
  if (writes) notes.push(`缓存写入 ${writes.toLocaleString()} Token，其中 12 小时 ${longWrites.toLocaleString()} Token`);
  if (longRequests) notes.push(`${longRequests} 次请求超过 272,000 输入 Token，已按长上下文单价计算`);
  return {cached,premium,partial,notes};
}

function estimateModelCosts(detail) {
  const report=detail.report || {}, execution=detail.execution || {};
  const gpt=report.gpt || {}, jev=report.jev || report;
  const jevIdentity=jevModelIdentity(detail);
  const gptModel=gpt.model || execution.gpt_model || report.perception_gpt?.model;
  const effort=gpt.reasoning_effort ?? execution.gpt_reasoning_effort;
  const metrics=gptCostMetrics(detail);
  const grounding=report.perception_gpt ?? (metrics.length === 0 ? gpt : null);
  if (Array.isArray(gpt.wire_usages) && !metrics.length) {
    metrics.push(gpt);
  } else if (Array.isArray(grounding?.wire_usages)) {
    metrics.push({wire_usages:grounding.wire_usages,
      usage_complete:grounding.usage_complete ?? (grounding.wire_usages.length === grounding.calls)});
  }
  const jevUsageComplete=report.jev_usage_complete ?? jev.usage_complete
    ?? !(detail.trace || []).some(event=>event.type === "jev_api_error");
  const direct=["vlm-direct","codex-tools"].includes(execution.control_mode ?? report.control_mode ?? detail.run?.control_mode);
  const providers=[["gpt",gpt,gptModel,gptModel],["jev",jev,jevIdentity.model,jevIdentity.requestedModel]]
    .filter(([provider])=>!direct || provider !== "jev")
    .map(([provider,usage,model,requestedModel])=>{
    const input=tokenCount(usage.input_tokens), output=tokenCount(usage.output_tokens);
    const unused=(usage.calls === 0 && !input && !output)
      || (provider === "gpt" && !report.gpt && !execution.gpt_model);
    const priceModel=model || requestedModel;
    const result={provider,model:model || (unused ? "未调用" : requestedModel ? "实际型号待返回" : "型号未记录"),
      priceModel,reasoningEffort:provider === "gpt" ? effort : null,amount:null,
      partial:Boolean(report.usage_checkpoint_only),notes:[]};
    if (provider === "jev" && jevIdentity.local) {
      return {...result,local:true,priceModel:null,amount:0,partial:false,
        notes:["本机推理，无外部 JEV Token 费。未计入用电和硬件成本。"]};
    }
    if (unused) return {...result,amount:0,notes:["未调用"]};
    const price=modelTokenPrice(priceModel);
    const standard=price && Object.values(referencePrices).includes(price);
    result.peak=standard && priceModel.startsWith("deepseek-");
    let cached=0, premium=0;
    if (provider === "gpt") {
      const breakdown=gptCostBreakdown(metrics,input ?? 0,output ?? 0,standard && !result.peak ? price : null,
        tokenCount(gpt.cached_tokens ?? gptInputDetails(gpt).cached_tokens));
      cached=breakdown.cached;
      premium=breakdown.premium;
      result.partial ||= breakdown.partial || gpt.usage_complete === false;
      result.notes.push(...breakdown.notes);
      if (effort) result.notes.push(`推理强度 ${effort}。推理 Token 已包含在输出用量中。`);
    } else if (!jevUsageComplete) {
      result.partial=true;
      result.notes.push("部分请求用量未回报");
    }
    if (report.usage_checkpoint_only) result.notes.push("仅统计中断前已保存的用量");
    if (!priceModel) return {...result,notes:[...result.notes,"型号未记录，无法匹配单价"]};
    if (!price) return {...result,notes:[...result.notes,"单价未收录"]};
    if (!model) result.notes.push(`实际型号尚未回报，暂按请求 ${requestedModel} 的单价估算`);
    if (input == null || (price[2] > 0 && output == null)) return {...result,notes:[...result.notes,"用量未完整回报"]};
    result.amount=((input-cached)*price[0]+cached*price[1]+(output || 0)*price[2]+premium)/1e6;
    result.notes.push(result.peak ? "按 DeepSeek 高峰价估算，非高峰费用更低" : standard ? "供应商标准参考价 · 2026-12-15，中转费用以账单为准" : "浏览器自定义单价，写入按普通输入计费");
    result.notes.push(`每百万 Token：输入 $${price[0]} / 缓存 $${price[1]} / 输出 $${price[2]}`);
    result.notes.push(`已回报：输入 ${input.toLocaleString()} / 缓存 ${cached.toLocaleString()} / 输出 ${output == null ? "未知" : output.toLocaleString()}`);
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
  const direct=["vlm-direct","codex-tools"].includes(detail.execution?.control_mode ?? detail.report?.control_mode ?? detail.run?.control_mode);
  $("jev-cost-row").hidden=direct;
  const known=costs.providers.filter(item=>item.amount != null && !item.local && !item.notes.includes("未调用"));
  const subtotal=costs.total == null && known.length > 0;
  $("total-cost").textContent=subtotal ? `${modelCostText(known.reduce((sum,item)=>sum+item.amount,0))}（已知小计）` : modelCostText(costs.total);
  const missing=costs.providers.filter(item=>item.amount == null).map(item=>`${item.provider==="gpt" ? "VLM" : "JEV"}：${item.notes.at(-1)}`);
  $("cost-status").textContent=[...missing,...(costs.partial ? ["用量不完整"] : [])].join("；");
  $("cost-status").hidden=!missing.length && !costs.partial;
  $("total-cost").title="按参考单价和已回报用量估算。实际费用以供应商账单为准。";
  for (const item of costs.providers) {
    $(`${item.provider}-cost-model`).textContent=`${item.provider === "gpt" ? "VLM" : item.local ? "本地小脑" : "云端 Jev"} · ${item.model}`
      + (item.peak ? " · 高峰价" : "")
      + (item.reasoningEffort ? ` · ${item.reasoningEffort}` : "");
    $(`${item.provider}-cost`).textContent=item.amount == null
      ? (item.notes.includes("单价未收录") ? "待补单价"
        : item.notes.includes("型号未记录，无法匹配单价") ? "待补型号" : "用量未知") : modelCostText(item.amount);
    $(`${item.provider}-cost-row`).title=[...new Set(item.notes)].join("\n");
  }
}

function openModelPriceSettings(forNextRun=false) {
  const next=forNextRun || !ui.detail;
  const detail=next ? {execution:{control_mode:$("control-mode").value,gpt_model:$("gpt-model").value,
    decision_repository:selectedDecision()?.repo,jev_model:ui.modelStatus?.model},report:{calls:0,gpt:{calls:0}}} : ui.detail;
  const costs=estimateModelCosts(detail);
  const local=costs.providers.find(item=>item.local);
  const direct=!costs.providers.some(item=>item.provider==="jev");
  $("price-context").textContent=(next ? "当前表单" : "当前运行记录")
    + (local ? ` · ${local.model} 在本机运行，小脑外部费用固定为 $0。` : direct ? " · 无小脑请求" : " · 云端 Jev 按用量计费")
    + " 修改单价会更新本浏览器中同型号的估算。";
  $("jev-price-fields").hidden=direct || Boolean(local);
  $("jev-price-fields").disabled=direct || Boolean(local);
  for (const item of costs.providers) {
    if (item.local) continue;
    const model=item.priceModel;
    const group=$(`${item.provider}-price-fields`);
    group.dataset.model=model || "";
    group.hidden=item.provider === "jev" && direct;
    group.disabled=!model || group.hidden;
    $(`${item.provider}-price-model`).textContent=`${item.provider === "gpt" ? "VLM" : "Jev"} · ${item.model}`;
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
    if (!Object.hasOwn(customModelPrices,model) && referencePrices[model]?.every((rate,index)=>rate===price[index])) continue;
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
  if (!$("decision-fields").hidden) decisionPricePreview();
}
