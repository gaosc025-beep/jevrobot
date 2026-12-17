const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {test} = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../src/jev_robot/static/model-costs.js"), "utf8");
const context = vm.createContext({localStorage: {getItem: () => '{"test-model":[2,1,4]}'}});
vm.runInContext(source, context);

test("fresh browser prices a mixed run and includes reported cache writes", () => {
  const fresh=vm.createContext({});
  vm.runInContext(source,fresh);
  const costs=fresh.estimateModelCosts({report:{calls:1,jev_model:"jev-1.14.0",input_tokens:1e6,output_tokens:100,
    gpt:{model:"gpt-6.2-sol",calls:1,input_tokens:1000,output_tokens:10,
      last_request_metrics:{request:1,wire_usages:[{input_tokens:1000,output_tokens:10,
        input_tokens_details:{cached_tokens:400,cache_write_tokens:100}}]}}}});
  assert.equal(costs.total,.042+(500*2+400*.1+100*2.5+10*10)/1e6);
});

test("direct VLM renders a GPT-only total; missing rates show a labeled subtotal", () => {
  const elements=new Map();
  const node=id=>{if (!elements.has(id)) elements.set(id,{}); return elements.get(id);};
  const fresh=vm.createContext({$:node});
  vm.runInContext(source,fresh);
  const report={control_mode:"vlm-direct",calls:1,gpt:{model:"gpt-6.2-astra",calls:1,input_tokens:1000,output_tokens:100}};
  fresh.renderModelCosts({report});
  assert.equal(node("total-cost").textContent,"$0.0120");
  assert.equal(node("jev-cost-row").hidden,true);
  fresh.renderModelCosts({report:{...report,control_mode:"waypoint-hierarchical",jev_model:"unknown-model"}});
  assert.equal(node("total-cost").textContent,"$0.0120（已知小计）");
  assert.match(node("cost-status").textContent,/单价未收录/);
});

test("GPT cost includes grounding and planning cache exactly once", () => {
  const wireUsages = [{input_tokens: 100, output_tokens: 10, cached_tokens: 25}];
  const detail = {report: {calls: 0,
    gpt: {model: "test-model", calls: 2, input_tokens: 300, output_tokens: 30,
      last_request_metrics: {request: 1, wire_usages: [
        {prompt_tokens: 200, completion_tokens: 20, prompt_tokens_details: {cached_tokens: 50}},
      ]}},
    perception_gpt: {calls: 1, wire_usages: wireUsages},
  }};
  assert.equal(context.estimateModelCosts(detail).total, 645 / 1e6);
});

test("grounding-only reports use their archive and preserve incomplete usage", () => {
  const grounding = {model: "test-model", calls: 1, input_tokens: 100, output_tokens: 0,
    usage_complete: false, wire_usages: [{input_tokens: 100, cached_tokens: 25}]};
  const report = {calls: 0, gpt: grounding, perception_gpt: grounding};
  const costs = context.estimateModelCosts({report});
  assert.equal(costs.total, 175 / 1e6);
  assert.equal(costs.partial, true);
});

test("incomplete usage for either provider is independent of configured prices", () => {
  const detail = {report: {calls: 1, input_tokens: 0, output_tokens: 0, jev_usage_complete: false,
    jev_model: "unpriced-jev", gpt: {model: "unpriced-gpt", calls: 1, input_tokens: 0, output_tokens: 0,
      last_request_metrics: {request: 1, wire_usages: [], usage_complete: false}}}};
  const costs = context.estimateModelCosts(detail);
  for (const provider of costs.providers) {
    assert.equal(provider.partial, true);
    assert.ok(provider.notes.includes("部分请求用量未回报"));
    assert.ok(provider.notes.includes("单价未收录"));
  }
});

test("legacy Jev failures show incomplete usage unless precise counters confirm it", () => {
  const detail = {report: {calls: 1, input_tokens: 30, output_tokens: 4, jev_model: "test-model"},
    trace: [{type: "jev_api_error"}]};
  assert.equal(context.estimateModelCosts(detail).partial, true);
  detail.report.jev_usage_complete = true;
  assert.equal(context.estimateModelCosts(detail).partial, false);
});

test("DeepSeek uses peak prices without OpenAI long-context premiums", () => {
  const usage={input_tokens:400000,cached_tokens:100000,output_tokens:1000};
  const costs=context.estimateModelCosts({report:{control_mode:"vlm-direct",
    gpt:{model:"deepseek-flash",calls:1,...usage,wire_usages:[usage]}}});
  assert.equal(costs.total,(300000*.3+100000*.006+1000*1.2)/1e6);
  assert.equal(costs.providers[0].peak,true);
});
