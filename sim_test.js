"use strict";
/**
 * 寻人避障批量验证
 * 用法: node sim_test.js [--seed N] [--verbose]
 */
const C = require("./sim_core.js");

const DT = 0.02;

function runOne(sc) {
  const sim = C.makeSim(sc);
  while (!sim.result) C.advance(sim, DT);
  return sim;
}

const box = (x, y, w, h) => ({ type: "rect", x, y, w, h });
const circ = (x, y, r) => ({ type: "circle", x, y, r });

// ---------- 固定场景 ----------
const scenarios = [
  {
    name: "正前方3m",
    car: { x: -120, y: 0, th: 0 }, person: { x: 120, y: 0 },
    obstacles: []
  },
  {
    name: "侧左前方",
    car: { x: -100, y: -100, th: 0 }, person: { x: 60, y: 110 },
    obstacles: []
  },
  {
    name: "正后方",
    car: { x: 0, y: 0, th: 0 }, person: { x: -150, y: 20 },
    obstacles: []
  },
  {
    name: "人在箱后",
    car: { x: -130, y: 0, th: 0 }, person: { x: 90, y: 0 },
    obstacles: [box(0, 0, 60, 80)]
  },
  {
    name: "人贴墙角落",
    car: { x: -120, y: -120, th: 0 }, person: { x: 175, y: 175 },
    obstacles: []
  },
  {
    name: "车贴墙",
    car: { x: -185, y: 0, th: 0 }, person: { x: 80, y: 60 },
    obstacles: []
  },
  {
    name: "角落遇双箱",
    car: { x: -150, y: -150, th: 0 }, person: { x: 120, y: 120 },
    // 原来两个箱子把车围在只剩 5cm 缝的死角里（车半径 10cm 物理出不来），
    // 属于场景不合理而不是算法失败。改为斜向挡墙，中间留 35cm 通道
    obstacles: [box(-165, -105, 40, 30), box(-105, -165, 30, 40)]
  },
  {
    name: "狭窄通道",
    car: { x: -170, y: 0, th: 0 }, person: { x: 150, y: 0 },
    obstacles: [box(-40, -60, 120, 40), box(-40, 60, 120, 40)]
  },
  {
    name: "人很近60cm",
    car: { x: -60, y: 0, th: 0 }, person: { x: 0, y: 0 },
    obstacles: []
  },
  {
    name: "低帧率2fps",
    car: { x: -110, y: -60, th: 0 }, person: { x: 90, y: 80 },
    obstacles: [], cfg: { fps: 2 }
  },
  {
    name: "高打滑30%",
    car: { x: -110, y: -60, th: 0 }, person: { x: 90, y: 80 },
    obstacles: [], cfg: { slipPct: 30 }
  },
  {
    name: "慢转向17dps",
    car: { x: -110, y: -60, th: 0 }, person: { x: 90, y: 80 },
    obstacles: [], cfg: { omegaNom: 17 }
  },
  {
    name: "目标50cm",
    car: { x: -100, y: 0, th: 0 }, person: { x: 100, y: 0 },
    obstacles: [], cfg: { target: 50 }
  }
];

// ---------- 随机场景 ----------
function randomScenarios(n, seed0) {
  const out = [];
  for (let i = 0; i < n; i++) {
    const r = ((seed0 + i * 7919) >>> 0) % 2147483647 / 2147483647;
    let s = {};
    const rr = (a, b) => a + (b - a) * (((seed0 + i * 104729 + Math.random() * 0) % 1000) / 1000);
    // 用确定性分布：车在左半区，人在右半区
    const cx = -190 + (i * 37) % 80;
    const cy = -190 + (i * 53) % 380;
    const px = 60 + (i * 71) % 130;
    const py = -190 + (i * 97) % 380;
    s.name = `随机#${i + 1}`;
    s.car = { x: cx, y: cy, th: ((i * 43) % 360) * Math.PI / 180 };
    s.person = { x: px, y: py };
    const nob = i % 3;
    s.obstacles = [];
    for (let k = 0; k < nob; k++) {
      s.obstacles.push(box(
        -60 + ((i * 31 + k * 67) % 160),
        -100 + ((i * 53 + k * 83) % 200),
        40 + (k * 15) % 40, 35 + (k * 23) % 35
      ));
    }
    s.seed = 1000 + i * 13;
    out.push(s);
  }
  return out;
}

function fmt(x) { return x === undefined ? "-" : x.toFixed(0); }

function main() {
  const args = process.argv.slice(2);
  const verbose = args.includes("--verbose");
  const adds = [];
  for (let i = 0; i < args.length; i++) if (args[i] === "--seed") adds.push(+args[i + 1]);

  const all = scenarios.concat(randomScenarios(12, adds[0] || 2026));

  let pass = 0;
  const fails = [];
  console.log("");
  console.log("场景".padEnd(16, " ") + "结果".padEnd(8) + "用时".padEnd(9) + "最终距".padEnd(9) + "碰撞  备注");
  console.log("-".repeat(78));

  for (const sc of all) {
    const sim = runOne(sc);
    const ok = sim.result.ok;
    if (ok) pass++;
    else fails.push({ sc, sim });
    const reason = sim.result.reason === "ok" ? ""
      : sim.result.reason === "timeout" ? `超时@${sim.brain.state}`
      : sim.result.reason === "collision" ? "撞太多"
      : sim.result.reason === "arrive_off" ? "停歪"
      : sim.result.reason;
    console.log(
      sc.name.padEnd(16, " ") +
      (ok ? "PASS" : "FAIL").padEnd(8) +
      (sim.result.t.toFixed(1) + "s").padEnd(9) +
      (fmt(sim.result.dist) + "cm").padEnd(9) +
      String(sim.collisions).padEnd(6) +
      reason
    );
    if (verbose && !ok) {
      console.log("   状态轨迹:");
      let last = null;
      for (const e of sim.log) {
        if (e.to === last) continue;
        last = e.to;
        console.log(`     ${e.t.toFixed(1)}s ${e.from}->${e.to} err=${e.err.toFixed(0)} d=${e.dist.toFixed(0)} us=${e.us.toFixed(0)}`);
      }
    }
  }

  console.log("-".repeat(78));
  console.log(`合计 ${pass}/${all.length} 通过  (${(pass / all.length * 100).toFixed(1)}%)`);

  if (fails.length) {
    console.log("");
    console.log("失败原因统计:");
    const byReason = {};
    for (const f of fails) {
      const r = f.sim.result.reason;
      byReason[r] = (byReason[r] || 0) + 1;
    }
    for (const k in byReason) console.log(`  ${k}: ${byReason[k]}`);
    console.log("");
    console.log("失败场景名单: " + fails.map(f => `${f.sc.name}(${f.sim.result.reason})`).join(", "));
  }
}

if (require.main === module) main();
else module.exports = { scenarios, randomScenarios };

