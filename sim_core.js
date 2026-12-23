"use strict";
/**
 * ESP32-S3 小车 · 寻人避障仿真核心（纯逻辑，无 DOM）
 * 同时供浏览器页面和 Node 批量测试使用。
 * 所有随机走 sim.rng，给定 seed 可完全复现。
 */

// ==================== 常量 ====================
const ROOM = 200;                       // 房间 ±200cm（4米见方）
const HFOV = 116 * Math.PI / 180;       // 摄像头水平视场
const US_HALF = 7.5 * Math.PI / 180;    // 超声波束半角
const FRAME_W = 320;                    // YOLO 输入宽，用来把角度换成像素偏差
const PULSE_V = 11.0;                   // 前进 cm/s
const V_BACK = 9.0;                     // 后退 cm/s
const TRACK_HALF = 6.0;                 // 半轮距
const DANGER_CM = 18;                   // 软件后退阈值
const PERSON_R = 25;                    // 人的半径
const CAR_R = 10;                       // 车碰撞半径
const DEADBAND_PX = 45;                 // 进入对准的偏差门限

// ==================== 可复现随机 ====================
function makeRng(seed) {
  let s = (seed >>> 0) || 1;
  return function () {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

// ==================== 几何 ====================
function rayRect(ox, oy, ang, r) {
  const dx = Math.cos(ang), dy = Math.sin(ang);
  const minx = r.x - r.w / 2, maxx = r.x + r.w / 2;
  const miny = r.y - r.h / 2, maxy = r.y + r.h / 2;
  let tmin = -Infinity, tmax = Infinity;
  if (Math.abs(dx) < 1e-9) {
    if (ox < minx || ox > maxx) return null;
  } else {
    let t1 = (minx - ox) / dx, t2 = (maxx - ox) / dx;
    if (t1 > t2) { const t = t1; t1 = t2; t2 = t; }
    tmin = Math.max(tmin, t1); tmax = Math.min(tmax, t2);
  }
  if (Math.abs(dy) < 1e-9) {
    if (oy < miny || oy > maxy) return null;
  } else {
    let t1 = (miny - oy) / dy, t2 = (maxy - oy) / dy;
    if (t1 > t2) { const t = t1; t1 = t2; t2 = t; }
    tmin = Math.max(tmin, t1); tmax = Math.min(tmax, t2);
  }
  if (tmax < Math.max(tmin, 0)) return null;
  const t = tmin > 0 ? tmin : tmax;
  return t > 0 ? t : null;
}

function rayCircle(ox, oy, ang, cx, cy, r) {
  const dx = Math.cos(ang), dy = Math.sin(ang);
  const fx = ox - cx, fy = oy - cy;
  const b = fx * dx + fy * dy;
  const c = fx * fx + fy * fy - r * r;
  const disc = b * b - c;
  if (disc < 0) return null;
  const sq = Math.sqrt(disc);
  const t1 = -b - sq, t2 = -b + sq;
  if (t1 > 0) return t1;
  if (t2 > 0) return t2;
  return null;
}

function rayWalls(ox, oy, ang) {
  const dx = Math.cos(ang), dy = Math.sin(ang);
  let best = Infinity;
  if (dx > 1e-9) best = Math.min(best, (ROOM - ox) / dx);
  if (dx < -1e-9) best = Math.min(best, (-ROOM - ox) / dx);
  if (dy > 1e-9) best = Math.min(best, (ROOM - oy) / dy);
  if (dy < -1e-9) best = Math.min(best, (-ROOM - oy) / dy);
  return best;
}

function raycast(sim, ox, oy, ang, excludePerson) {
  let best = rayWalls(ox, oy, ang);
  for (const o of sim.obstacles) {
    const t = o.type === "rect"
      ? rayRect(ox, oy, ang, o)
      : rayCircle(ox, oy, ang, o.x, o.y, o.r);
    if (t !== null && t < best) best = t;
  }
  if (!excludePerson) {
    const tp = rayCircle(ox, oy, ang, sim.person.x, sim.person.y, PERSON_R);
    if (tp !== null && tp < best) best = tp;
  }
  return best;
}

// ==================== 传感器 ====================
function senseUS(sim) {
  const c = sim.car;
  const nose = 11;
  const ox = c.x + Math.cos(c.th) * nose;
  const oy = c.y + Math.sin(c.th) * nose;
  let best = Infinity;
  for (let k = -2; k <= 2; k++) {
    const d = raycast(sim, ox, oy, c.th + k * (US_HALF / 2));
    if (d < best) best = d;
  }
  if (!isFinite(best) || best > 400) return -1;
  return Math.max(2, best + (sim.rng() - 0.5) * 2.0);
}

function senseCamera(sim) {
  const c = sim.car, p = sim.person;
  const dx = p.x - c.x, dy = p.y - c.y;
  const d = Math.hypot(dx, dy);
  let ang = Math.atan2(dy, dx) - c.th;
  while (ang > Math.PI) ang -= 2 * Math.PI;
  while (ang < -Math.PI) ang += 2 * Math.PI;

  if (Math.abs(ang) > HFOV / 2) return null;

  // 视线遮挡：按"看得见多少"算，而不是一条射线定生死。
  // 原来只打人的中心，车绕到箱子边缘时差 0.8cm 就被判全遮(实测 y=-125 时
  // 中心射线距箱底 39.2cm vs 40cm)，整段绕行作废。真人肩宽 50cm，
  // 露一条肩膀 YOLO 也能检出，只是概率打折
  let vis = 0;
  for (const off of [-16, 0, 16]) {
    const px = p.x - (dy / d) * off, py = p.y + (dx / d) * off;
    const a = Math.atan2(py - c.y, px - c.x);
    const dd = Math.hypot(px - c.x, py - c.y);
    const hit = raycast(sim, c.x, c.y, a, true);
    if (hit === null || hit >= dd - 6) vis++;
  }
  if (vis === 0) return null;

  // 检测概率：近距离(<40cm)骤降到 30%，复现"贴脸对不上焦"的实车问题
  let prob;
  if (d < 40) prob = 0.30;
  else if (d < 80) prob = 0.72;
  else if (d < 250) prob = 0.93;
  else if (d < 400) prob = 0.72;
  else prob = 0.30;
  prob *= 1 - 0.40 * Math.abs(ang) / (HFOV / 2);
  prob *= 0.55 + 0.45 * (vis / 3);   // 被挡掉一部分的，检出率打折

  if (sim.rng() > prob) return null;

  // 图像 x 向右为正：目标在左侧(ang>0)时框落在画面左半边 -> err 为负
  const errPx = -(ang / (HFOV / 2)) * (FRAME_W / 2) + (sim.rng() - 0.5) * 14;
  const distNoisy = d * (1 + (sim.rng() - 0.5) * 0.12);
  return { err: errPx, dist: distNoisy, ang };
}

// 视觉避障：摄像头看前方障碍（画面中央 ±29°），单目框底几何估距，误差 ±30%
// excludePerson=true：人由 YOLO 单独识别，不能算进"障碍"，否则丢帧那一瞬
// 会把正要接近的人当成障碍物，触发 ESCAPE 从人身边逃跑（实测 50cm 目标死循环）
function senseVisionObstacle(sim) {
  const c = sim.car;
  const nose = 11;
  const ox = c.x + Math.cos(c.th) * nose;
  const oy = c.y + Math.sin(c.th) * nose;
  let best = Infinity;
  for (let k = -4; k <= 4; k++) {
    const d = raycast(sim, ox, oy, c.th + k * (HFOV / 8), true);
    if (d < best) best = d;
  }
  if (!isFinite(best) || best > 300) return -1;
  return Math.max(5, best * (1 + (sim.rng() - 0.5) * 0.3));
}

// ==================== 决策（复刻 seek_person.py Brain.step） ====================
function forceEscape(sim, phase) {
  const b = sim.brain;
  // 6 秒内反复触发 = 这个方向绕不开，换另一边；后退时长随次数增长(最多 1.6s)。
  // 固定朝右绕在死角里会转两圈还在原地(实测 th 转了 642° 位置没动)
  if (sim.t - (b.escLastT === undefined ? -99 : b.escLastT) < 6.0) b.escN = (b.escN || 0) + 1;
  else b.escN = 1;
  b.escLastT = sim.t;
  if (b.escN >= 3) {
    b.escTurn = b.escTurn === "left" ? "right" : "left";
    b.escN = 1;
  }
  const backSec = Math.min(1.6, 0.45 + 0.3 * (b.escN - 1));

  b.escPhase = phase || 2;
  if (phase === 1) {
    b.escCmd = "backward"; b.escUntil = sim.t + backSec;
  } else {
    b.escCmd = b.escTurn; b.escUntil = sim.t + 1.5;
  }
}

function brainStep(sim, seen, err, dist, us, obstruct) {
  const b = sim.brain;
  const now = sim.t;

  // 记一份"走过哪些格子"（45cm 一张），搜索选方向时用来惩罚重复区域
  if (!b.vis) b.vis = {};
  const selfCell = Math.floor(sim.car.x / 45) + "," + Math.floor(sim.car.y / 45);
  if (selfCell !== b.visCell) {
    b.visCell = selfCell;
    b.vis[selfCell] = (b.vis[selfCell] || 0) + 1;
  }

  // 逃生阶段：到点或被墙顶住就推进下一动作，避免在死角里持续顶墙(实测 101 帧)
  if (b.escPhase && (now >= b.escUntil || sim.blocked)) {
    if (b.escPhase === 1) {
      b.escPhase = 2; b.escCmd = b.escTurn || "right"; b.escUntil = now + 0.9;
    } else if (b.escPhase === 2) {
      // 前进 1.5s(~17cm)：0.7s 只走 8cm，绕不过 60cm 宽的箱子
      b.escPhase = 3; b.escCmd = "forward"; b.escUntil = now + 1.5;
    } else {
      b.escPhase = 0;
      // 逃生结束留 2 秒冷却，并把搜索重置成"重新扫一圈"。
      // 没有冷却的话下一帧 obstruct 又立刻拉起 ESCAPE，车在墙角每秒循环一次
      // 原地磨墙，120 秒都轮不到 SEARCH 去扫方向(实测 90~100 次碰撞)
      b.escCoolT = now;
      b.searchUntil = 0; b.searchPhase = 0; b.scan = [];
    }
  }

  // 看到人时以视觉距离为准：超声测的是人的"表面"，目标 50cm 时会读到 18cm，
  // 误触发危险后退，把已经到位的车赶走。
  // SEARCH 时也不触发：搜索本来就要贴着墙转，一靠近就后退会让 360° 扫场走不完
  if (!seen && us > 0 && us < DANGER_CM && b.state !== "SEARCH") b.nearN++;
  else b.nearN = 0;
  const cooled = now - (b.escCoolT === undefined ? -99 : b.escCoolT) > 2.0;
  if (b.escPhase === 0 && cooled && b.nearN >= 2) forceEscape(sim, 1);
  // SEARCH 阶段同样不因"面前有东西"触发 ESCAPE。墙角里墙始终在 20~35cm，
  // obstruct 会一直成立，每 2 秒把正在扫的一圈打断，车永远原地转
  // (实测 随机#12 在左墙转了 100 秒没动)。搜索靠 scan 自己选空旷方向
  if (obstruct && b.escPhase === 0 && cooled && b.state !== "SEARCH") forceEscape(sim, 2);

  let cmd, state;

  if (b.escPhase) {
    cmd = b.escCmd; state = "ESCAPE";
  } else if (!seen) {
    const lost = now - b.lastSeen;
    if (lost < 0.35) {
      state = b.state; cmd = b.lastCmd;
    } else if (b.state === "ALIGN" &&
               (b.lastCmd === "left" || b.lastCmd === "right") && lost < 2.0) {
      // 转向中丢帧：继续同向扫，最多 2 秒
      state = "ALIGN"; cmd = b.lastCmd;
    } else if (b.arrive && lost < 3.0) {
      state = "ARRIVE"; cmd = "stop";
    } else if (us > 0 && us < 40 && b.state !== "SEARCH" && now - b.lastSeen < 10.0) {
      // 搜索时不进这个分支：否则前方 40cm 有墙就"停 3 秒再后退"，
      // 360° 扫场被打断，实测 66 秒只转了 668°。
      // 加 10 秒内见过人的限定：纯搜索阶段撞到墙角不需要"停车等 3 秒"
      if (now - b.lastSeen < 3.0) {
        state = "ARRIVE"; cmd = "stop";
      } else if (b.stuckSince === null) {
        b.stuckSince = now;
        state = "ARRIVE"; cmd = "stop";
      } else if (now - b.stuckSince > 3.0) {
        b.stuckSince = null;
        forceEscape(sim, 1);
        state = "ESCAPE"; cmd = b.escCmd;
      } else {
        state = "ARRIVE"; cmd = "stop";
      }
    } else if (b.mem && now - b.mem.t < 15.0) {
      // 按记忆点返回（实车 RETURN）：记住最后一次看到人的世界坐标，丢人后朝那里走。
      // 绕箱子时人会被挡一下，没有这条就会丢掉目标改扫场，绕完再也找不回来
      const dx = b.mem.x - sim.car.x, dy = b.mem.y - sim.car.y;
      let br = Math.atan2(dy, dx) - sim.car.th;
      while (br > Math.PI) br -= 2 * Math.PI;
      while (br < -Math.PI) br += 2 * Math.PI;
      if (Math.abs(br) > 0.35) {
        state = "RETURN"; cmd = br > 0 ? "left" : "right";
      } else if (Math.hypot(dx, dy) > 40) {
        state = "RETURN"; cmd = "forward";
      } else {
        b.mem = null;
        state = "ARRIVE"; cmd = "stop";
      }
    } else {
      b.stuckSince = null;
      b.arrive = false;
      const turnSec = 60 / sim.cfg.omegaNom;
      let escaped = false;
      if (!b.scan) b.scan = [];

      if (b.searchUntil === 0) {
        b.searchUntil = now + turnSec; b.searchPhase = 0; b.searchCount = 0; b.scan = [];
      } else if (now >= b.searchUntil) {
        if (b.searchPhase === 0) {
          // 扫描一圈：每档记录该方向的前方超声距离和当时的车头朝向
          b.scan.push({ us: us > 0 ? us : 400, ang: sim.car.th });
          b.searchCount = (b.searchCount || 0) + 1;
          if (b.searchCount >= 6) {
            b.searchCount = 0;
            // 选方向不只看"哪边最空旷"，还要扣掉"那边已经去过"的惩罚。
            // 只挑最空旷会一直在同一条走廊里打转：实测人在箱子后，车在下半区
            // 转了 79 秒、只前进 41 秒，始终走不到能看见人的位置
            let bi = 0, bestScore = -Infinity;
            for (let k = 0; k < 6; k++) {
              const s = b.scan[k];
              const probe = Math.min(s.us, 150);
              const cx = Math.floor((sim.car.x + Math.cos(s.ang) * probe) / 45);
              const cy = Math.floor((sim.car.y + Math.sin(s.ang) * probe) / 45);
              const seen = (b.vis && b.vis[cx + "," + cy]) || 0;
              const score = s.us - 150 * Math.min(seen, 3);
              if (score > bestScore) { bestScore = score; bi = k; }
            }
            const bestUs = b.scan[bi].us;
            b.scan = [];
            if (bestUs < 40) {
              // 一圈下来四面都堵：连续两圈才后退脱离
              b.blockRounds = (b.blockRounds || 0) + 1;
              if (b.blockRounds >= 2) {
                b.blockRounds = 0;
                forceEscape(sim, 1);
                escaped = true;
              }
              b.searchUntil = now + turnSec;
            } else {
              b.blockRounds = 0;
              // 车头已回到第 0 档，再转 bi 档对准"最空旷"的方向，然后前进。
              // 盲目前进会撞墙并随机漂走(实测 120 秒越搜越远)
              b.aimLeft = bi; b.searchPhase = 2; b.searchUntil = now + turnSec;
            }
          } else {
            b.searchUntil = now + turnSec;
          }
        } else if (b.searchPhase === 2) {
          b.aimLeft--;
          if (b.aimLeft <= 0) {
            b.searchPhase = 1; b.searchUntil = now + 3.0;
          } else {
            b.searchUntil = now + turnSec;
          }
        } else {
          // 前进结束后：前方还空旷就继续直行，不要每轮都花 7.5s 转满 360° 重新选方向。
          // 原来每轮固定"扫一圈 7.5s + 前进 3s"，120 秒只走 8 轮 ≈ 260cm，
          // 绕不开 60cm 宽的箱子，实测原地打转到超时
          if (us < 0 || us > 80) {
            b.searchPhase = 1; b.searchUntil = now + 4.0;
          } else {
            b.searchPhase = 0; b.scan = []; b.searchUntil = now + turnSec;
          }
        }
      } else if (b.searchPhase === 1 && sim.blocked) {
        // 前进时被墙/障碍顶住：立刻改为转向换方向，不要空转满 3 秒
        b.searchPhase = 0; b.scan = []; b.searchUntil = now + turnSec;
      }
      if (escaped) {
        state = "ESCAPE"; cmd = b.escCmd;
      } else {
        state = "SEARCH";
        // 前进阶段前方太近就不前进，继续转
        if (b.searchPhase === 1 && us > 0 && us < 40) {
          cmd = "left";
        } else {
          cmd = b.searchPhase === 1 ? "forward" : "left";
        }
      }
    }
  } else {
    b.lastSeen = now;
    b.stuckSince = null;
    b.searchUntil = 0;
    b.mem = { x: sim.person.x, y: sim.person.y, t: now };
    const absErr = Math.abs(err);

    // 近距离(80cm内)人框很宽(占画面过半)，框中心抖动大 -> 死区放宽一倍，
    // 否则 50cm 目标会一直 ALIGN 左右摆到超时
    const alignThr = dist < 80 ? DEADBAND_PX * 2 : DEADBAND_PX;
    if (absErr > alignThr) {
      state = "ALIGN";
      cmd = err > 0 ? "right" : "left";
      b.arrive = false;
    } else if (dist > sim.cfg.target) {
      // 前进被墙/箱子顶住超过 1 秒 -> 前面有东西挡路, 先绕行再接近。
      // 没有这条会一直顶着障碍"前进", 距离永远不变(实测 APPROACH 卡到 90s 超时)
      if (sim.blocked) {
        if (b.blockSince === null) b.blockSince = now;
      } else {
        b.blockSince = null;
      }
      if (b.blockSince !== null && now - b.blockSince > 0.3) {
        b.blockSince = null;
        forceEscape(sim, 1);
        state = "ESCAPE"; cmd = b.escCmd;
      } else {
        state = "APPROACH"; cmd = "forward";
        b.arrive = false;
      }
    } else {
      state = "ARRIVE";
      cmd = "stop";
      b.arrive = true;
    }
  }

  // 低帧率抑制：非安全状态至少驻留 0.35s
  if (state !== b.state && now - b.lastSwitch < 0.35 &&
      state !== "ESCAPE" && state !== "ARRIVE" &&
      b.state !== "ESCAPE" && b.state !== "ARRIVE") {
    state = b.state; cmd = b.lastCmd;
  }

  if (state !== b.state) {
    b.lastSwitch = now;
    sim.log.push({
      t: now, from: b.state, to: state, err, dist, us, cmd, seen
    });
    b.state = state;
  }
  b.lastCmd = cmd;
  sim.car.cmd = cmd;
  return state;
}

// ==================== 物理 ====================
function collide(sim, x, y) {
  if (Math.abs(x) > ROOM - CAR_R || Math.abs(y) > ROOM - CAR_R) return true;
  for (const o of sim.obstacles) {
    if (o.type === "rect") {
      const dx = Math.abs(x - o.x) - o.w / 2;
      const dy = Math.abs(y - o.y) - o.h / 2;
      const ox = Math.max(dx, 0), oy = Math.max(dy, 0);
      if (Math.hypot(ox, oy) < CAR_R) return true;
    } else {
      if (Math.hypot(x - o.x, y - o.y) < o.r + CAR_R) return true;
    }
  }
  if (Math.hypot(x - sim.person.x, y - sim.person.y) < PERSON_R + CAR_R * 0.4) return true;
  return false;
}

function integrate(sim, dt) {
  const c = sim.car;
  const cmd = c.cmd;

  if (cmd === "forward" || cmd === "backward") {
    const v = cmd === "forward" ? PULSE_V : -V_BACK;
    const nx = c.x + Math.cos(c.th) * v * dt;
    const ny = c.y + Math.sin(c.th) * v * dt;
    if (collide(sim, nx, ny)) { sim.collisions++; }
    else { c.x = nx; c.y = ny; }
  } else if (cmd === "left" || cmd === "right") {
    const dir = cmd === "left" ? 1 : -1;
    const omega = dir * sim.cfg.omegaNom * (1 + sim.slip) * Math.PI / 180;
    // 两轮差速原地转：转轴就是车体中心，车心不动。
    // 原来绕"半个轮距外的接触点"转，车心每转 90° 会横移 6cm；贴着墙(17cm)时
    // 这点位移直接撞墙，位置被冻结、角度只转一半 -> 车心 4 秒不动被判卡死
    // (实测 随机#12 在左墙磨了 680 帧)
    c.th += omega * dt;
  }
}

// ==================== 单步推进 ====================
function advance(sim, dt) {
  if (sim.result) return sim.result;
  sim.t += dt;

  const colBefore = sim.collisions;
  integrate(sim, dt);
  sim.blocked = sim.collisions > colBefore;   // 本帧是否被墙/障碍顶住

  const interval = 1 / sim.cfg.fps;
  if (sim.t - sim.lastSense >= interval) {
    sim.lastSense = sim.t;
    sim.slip = (sim.rng() - 0.5) * 2 * (sim.cfg.slipPct / 100);

    const us = senseUS(sim);
    const det = senseCamera(sim);
    const vob = senseVisionObstacle(sim);   // 摄像头：识别前方有没有障碍
    sim.sensor = { us, det, vob };

    const seen = det !== null;
    const err = seen ? det.err : 0;
    let d = seen ? det.dist : 999;

    // 丢框时用超声兜底（3秒内见过人）
    if (!seen && (sim.t - sim.brain.lastSeen) < 3.0 && us > 0 && us < 150) {
      d = us;
    }

    // 分工：超声波负责避障测距，摄像头负责认人 + 确认前方确实有东西
    let obstruct = false;
    const camSeesObstacle = vob > 0 && vob < 60;
    if (sim.brain.state !== "ARRIVE") {
      if (seen && us > 0 && us < 60) {
        const expectedUS = det.dist - PERSON_R;
        if (us < expectedUS - 25) obstruct = true;      // 中间夹了东西
      } else if (!seen && us > 0 && us < 35 && camSeesObstacle) {
        obstruct = true;                                 // 没人 + 超声近 + 视觉也看到东西
      }
    }

    brainStep(sim, seen, err, d, us, obstruct);
  }

  checkResult(sim);
  return sim.result;
}

function realDist(sim) {
  return Math.hypot(sim.car.x - sim.person.x, sim.car.y - sim.person.y);
}

function checkResult(sim) {
  if (sim.result) return;
  const b = sim.brain;

  // 只有"真正看到人且距离到位"才计时。贴脸等待/等丢人这些分支也会进 ARRIVE，
  // 但 brain.arrive 是 false，不能算到位
  if (b.arrive && b.state === "ARRIVE") {
    if (sim.arriveSince === null) sim.arriveSince = sim.t;
    else if (sim.t - sim.arriveSince > 1.2) {
      const d = realDist(sim);
      sim.result = {
        ok: Math.abs(d - sim.cfg.target) <= 30,
        reason: Math.abs(d - sim.cfg.target) <= 30 ? "ok" : "arrive_off",
        dist: d, t: sim.t
      };
    }
  } else {
    sim.arriveSince = null;
  }

  if (!sim.result && sim.t > 120) {
    sim.result = { ok: false, reason: "timeout", dist: realDist(sim), t: sim.t };
  }
  // 卡死判定：不按"碰撞次数"算。贴墙转向时每一帧位移都会被拒，正常绕一个箱子
  // 也能累到 90+ 次(实测)，按次数判会误杀。改看 4 秒里车到底动了没有。
  // 原地扫描一圈要 7.5 秒、位移本来是 0，所以"转了角度"也算动了
  if (!sim.result && sim.t > 6) {
    if (!sim.track) sim.track = [];
    sim.track.push({ t: sim.t, x: sim.car.x, y: sim.car.y, th: sim.car.th });
    while (sim.track.length > 1 && sim.t - sim.track[0].t > 4.0) sim.track.shift();
    const p0 = sim.track[0];
    if (sim.t - p0.t >= 4.0 &&
        Math.hypot(sim.car.x - p0.x, sim.car.y - p0.y) < 8 &&
        Math.abs(sim.car.th - p0.th) < 0.5) {
      sim.result = { ok: false, reason: "collision", dist: realDist(sim), t: sim.t };
    }
  }
}

// ==================== 出厂 ====================
function makeSim(opts) {
  const o = opts || {};
  const cfg = Object.assign({
    target: 75, fps: 10, omegaNom: 48, slipPct: 12
  }, o.cfg || {});

  return {
    t: 0,
    cfg,
    rng: makeRng(o.seed || 12345),
    car: Object.assign({ x: -100, y: -110, th: 0, cmd: "stop" }, o.car || {}),
    person: Object.assign({ x: 90, y: 90 }, o.person || {}),
    obstacles: o.obstacles ? o.obstacles.map(x => Object.assign({}, x)) : [
      { type: "rect", x: 40, y: -110, w: 44, h: 44 },
      { type: "rect", x: -70, y: 70, w: 50, h: 40 },
      { type: "rect", x: -130, y: 130, w: 110, h: 55 },
      { type: "circle", x: 10, y: -160, r: 9 }
    ],
    brain: {
      state: "SEARCH", lastCmd: "stop", lastSeen: -1e9, arrive: false,
      escPhase: 0, escCmd: "stop", escUntil: 0, escTurn: "right",
      escN: 0, escLastT: -99,
      nearN: 0, stuckSince: null, searchUntil: 0, searchPhase: 0,
      searchCount: 0, blockSince: null, lastSwitch: 0, mem: null
    },
    lastSense: -1,
    slip: 0,
    sensor: { us: -1, det: null },
    log: [],
    collisions: 0,
    blocked: false,
    arriveSince: null,
    result: null
  };
}

const API = {
  makeSim, advance, realDist,
  senseUS, senseCamera, brainStep, integrate, collide, raycast,
  HFOV, FRAME_W, PERSON_R, ROOM
};

if (typeof module !== "undefined" && module.exports) module.exports = API;
if (typeof window !== "undefined") window.SimCore = API;
