const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {test} = require("node:test");
const vm = require("node:vm");

const context = vm.createContext({});
vm.runInContext(fs.readFileSync(path.join(__dirname, "../src/jev_robot/static/waypoint-history.js"), "utf8"), context);
const reason = details => context.waypointReason({failure: {kind:"plan_rejected", details}});

test("pickup admission displays the blocked body part, waypoint and cameras", () => {
  const details = {stage:"admission", kind:"pickup_descent_conflict", target:"object_15",
    part:"finger_plus_y", pose_index:1, view_hits:{fixed:{}, wrist:{}}};
  assert.match(reason(details), /object_15.*第 2 个路径点.*正 Y 侧手指净空不足.*固定相机、腕部相机.*未执行/);
  assert.equal(reason({kind:details.kind, part:"palm"}), "手掌净空不足，未执行。");
});

test("shows current and archived wrist rejections while retaining other admission messages", () => {
  assert.match(reason({kind:"wrist_measurement_required", target:"cup", can_measure:false}), /cup.*无法补测/);
  assert.match(reason({kind:"wrist_measurement_required"}), /抓取对象.*腕部/);
  assert.match(reason({stage:"admission", error:"Wrist pickup of object_9 needs a current wrist mask and depth."}),
    /object_9.*腕部/);
  assert.match(reason({stage:"admission", error:"other"}), /方案无法推进当前目标.*other/);
});
