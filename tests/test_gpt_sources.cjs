const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {test} = require("node:test");
const vm = require("node:vm");

const context = vm.createContext({});
vm.runInContext(fs.readFileSync(path.join(__dirname, "../src/jev_robot/static/gpt-sources.js"), "utf8"), context);

test("switcher names and order are independent of legacy labels and project credentials", () => {
  const items = [
    {id:"relay", label:"中转站 API"},
    {id:"openai", label:"OpenAI 官方 API"},
    {id:"profile:api", label:"OpenAI API · Codex"},
    {id:"profile:bridge:mine", label:"Bridge · mine"},
    {id:"profile:bridge:dad", label:"Bridge API · dad"},
    {id:"profile:chatgpt", label:"ChatGPT · default"},
    {id:"profile:chatgpt:work", label:"ChatGPT 账号 · work"},
    {id:"profile:proxy", label:"OpenAI Proxy"}
  ];
  const providers = context.sourceProviders(items);
  assert.deepEqual(Array.from(providers, p=>p.label),
    ["ChatGPT 账号","OpenAI API","Bridge API","OpenAI Proxy"]);
  assert.deepEqual(Array.from(providers[0].members, m=>m.label), ["default","work"]);
  assert.deepEqual(Array.from(providers[2].members, m=>m.id), ["profile:bridge:mine","profile:bridge:dad"]);
  assert.deepEqual(Array.from(context.sourceProviders(items.slice(0,2)),p=>p.id),["relay","openai"]);
  assert.equal(context.sourceName(items[4]),"Bridge API · dad");
  assert.equal(context.sourceName(items[6]),"ChatGPT 账号 · work");
});

test("API-only lists preserve custom names and single-key Bridge IDs", () => {
  const providers = context.sourceProviders([
    {id:"profile:custom",label:"custom"}, {id:"profile:bridge",label:"Bridge API"}
  ]);
  assert.deepEqual(Array.from(providers, p=>p.label), ["Bridge API","custom"]);
  assert.equal(providers[0].members[0].label,"default");
  assert.equal(providers[0].members[0].id,"profile:bridge");
});
