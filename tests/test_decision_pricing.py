"""Exercise the same estimator that renders live and historical run costs in the browser."""
import shutil
import subprocess
from pathlib import Path

import pytest

from jev_robot import app


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is required for JavaScript tests")
def test_workbench_model_prices():
    source = (Path(app.__file__).parent / "static/model-costs.js").read_text()
    script = """
const assert=require("node:assert/strict");
const close=(n,e)=>assert.ok(Math.abs(n-e)<1e-10,`${n} != ${e}`);
for (const model of ["gpt-5.6-sol","gpt-6-astra","gpt-6-sol","gpt-6.1-sol",
                     "gpt-6.2-sol","gpt-6.2-astra","gpt-6.3-astra"]) {
  assert.ok(modelTokenPrice(model),model);
}
assert.deepEqual(modelTokenPrice("openai/gpt-6.3-astra-2026-12-11"),[8,.4,40]);
assert.deepEqual(modelTokenPrice("gpt-6-sol"),[2,.2,10]);
const gpt={model:"gpt-6.3-astra",calls:1,input_tokens:20000,output_tokens:1000,
  wire_usages:[{input_tokens:20000,output_tokens:1000,input_tokens_details:{cached_tokens:5000,
    cache_write_tokens:3000,cache_write_tokens_details:{ttl_30m_tokens:2000,ttl_12h_tokens:1000}}}]};
const report={gpt,calls:2,input_tokens:1e6,output_tokens:0,jev_model:"jev-1.14.0"};
const plan=(12000*8+5000*.4+2000*10+1000*20+1000*40)/1e6;
close(estimateModelCosts({report}).total,plan+.042);
for (const detail of [{report:{...report,backend:"local/company/model"}},
                      {report,execution:{decision_model:"ultra",decision_repository:"vllm-sr/d3-ultra-NVFP4"}},
                      {report,run:{decision_model:"vlx"}}]) {
  const result=estimateModelCosts(detail);
  assert.equal(result.providers[1].local,true);
  assert.equal(result.providers[1].amount,0);
  close(result.total,plan);
  assert.equal(result.providers[1].priceModel,null);
}
assert.equal(estimateModelCosts({report,execution:{control_mode:"vlm-direct"}}).providers.length,1);
const estimate=usage=>estimateModelCosts({report:{...report,gpt:{model:gpt.model,calls:1,...usage}}}).providers[0].amount;
const unit={input_tokens:180000,output_tokens:400,cached_tokens:10000};
close(estimate({input_tokens:360000,output_tokens:800,wire_usages:[unit,unit]}),(340000*8+20000*.4+800*40)/1e6);
close(estimate({input_tokens:360000,output_tokens:800,wire_usages:[{input_tokens:360000,output_tokens:800,cached_tokens:20000}]}),
      (340000*16+20000*.8+800*60)/1e6);
close(estimate({input_tokens:20000,output_tokens:1000,cached_tokens:5000}),(15000*8+5000*.4+1000*40)/1e6);
assert.equal(estimate({input_tokens:20000,output_tokens:1000,model:"unpriced"}),null);
customModelPrices["gpt-6.3-astra"]=[1,.2,2];
customModelPrices["jev-1.14.0"]=[.3,.3,0];
close(estimateModelCosts({report}).total,(15000+5000*.2+1000*2)/1e6+.3);
close(estimateModelCosts({report,execution:{decision_model:"nano"}}).total,(15000+5000*.2+1000*2)/1e6);
"""
    subprocess.run(["node"], input=source + script, text=True, check=True)
