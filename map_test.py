#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
map_test.py —— map_nav 算法批量仿真测试

和 car_sim 的区别: 这里跑的是"电脑端"那套算法(单目地面反投影 + 栅格 + A*),
并且刻意注入实车会遇到的所有误差:
  - YOLO 检出率随距离/角度衰减, 随机丢帧
  - 超声有地面回波封顶(约 90cm)和 30% 杂值
  - 位姿不能知道真值, 只能靠指令积分(速度和角速度都有标定误差)
  - 单目测距有噪声, 框底边有抖动

用法: python map_test.py [--seed N] [--verbose]
"""

import argparse
import math
import sys
import time

import numpy as np

import map_nav as M

DT = 0.2                  # 每步 0.2s, 对齐实车 ~5fps
MAX_T = 120.0             # 单场景超时(仿真秒)
CAR_R = 10.0              # 车碰撞半径 cm
NEAR_GOAL = 60.0          # 距人多少算到达


# ==================== 房间 ====================

class Room:
    def __init__(self, half=200, boxes=(), person=(100, 0), pw=45):
        self.half = half
        self.boxes = list(boxes)        # (x, y, w, h)
        self.person = person
        self.pw = pw

    def seg_blocked(self, x0, y0, x1, y1, skip=None):
        """线段是否被箱子挡住。"""
        for i, (bx, by, bw, bh) in enumerate(self.boxes):
            if skip is not None and i == skip:
                continue
            r = max(bw, bh) / 2.0 * 0.8
            dx, dy = x1 - x0, y1 - y0
            L2 = dx * dx + dy * dy
            t = 0.0 if L2 < 1e-9 else max(0, min(1, ((bx - x0) * dx + (by - y0) * dy) / L2))
            qx, qy = x0 + dx * t, y0 + dy * t
            if math.hypot(bx - qx, by - qy) < r and t < 0.9:
                return True
        return False

    def hit(self, x, y, r):
        """圆(车) 与 墙/箱子 是否相交。"""
        if abs(x) > self.half - r or abs(y) > self.half - r:
            return True
        for bx, by, bw, bh in self.boxes:
            dx = abs(x - bx) - bw / 2.0
            dy = abs(y - by) - bh / 2.0
            if dx < 0 and dy < 0:
                return True
            if math.hypot(max(dx, 0), max(dy, 0)) < r:
                return True
        return False

    def nearest_ahead(self, x, y, th, half_deg=8.0):
        """车头 ±half_deg 内最近的实体距离(超声模型用)。"""
        best = 1e9
        for k in (-half_deg, 0.0, half_deg):
            a = th + math.radians(k)
            dx, dy = math.cos(a), math.sin(a)
            # 墙
            for lim in (self.half, -self.half):
                if dx > 1e-9:
                    t = (lim - x) / dx
                    if t > 0:
                        best = min(best, t)
                if dx < -1e-9:
                    t = (lim - x) / dx
                    if t > 0:
                        best = min(best, t)
                if dy > 1e-9:
                    t = (lim - y) / dy
                    if t > 0:
                        best = min(best, t)
                if dy < -1e-9:
                    t = (lim - y) / dy
                    if t > 0:
                        best = min(best, t)
            # 箱子(矩形按等效圆)
            for bx, by, bw, bh in self.boxes:
                R = max(bw, bh) / 2.0
                fx, fy = x - bx, y - by
                b = fx * dx + fy * dy
                c = fx * fx + fy * fy - R * R
                disc = b * b - c
                if disc >= 0:
                    t = -b - math.sqrt(disc)
                    if t > 4:
                        best = min(best, t)
            # 人(半径 15, 比视觉的 22 小)
            fx, fy = x - self.person[0], y - self.person[1]
            b = fx * dx + fy * dy
            c = fx * fx + fy * fy - 15 * 15
            disc = b * b - c
            if disc >= 0:
                t = -b - math.sqrt(disc)
                if t > 4:
                    best = min(best, t)
        return best


# ==================== 传感器模型 ====================

def detect_prob(dist, ang_deg, hfov):
    """YOLO 检出概率: 远处和边缘低, 贴脸(框溢出)也低。"""
    if dist < 18:
        return 0.25
    if dist < 40:
        p = 0.35
    elif dist < 90:
        p = 0.62
    elif dist < 200:
        p = 0.90
    elif dist < 320:
        p = 0.78
    else:
        p = 0.45
    return p * (1 - 0.35 * abs(ang_deg) / (hfov / 2.0))


def sense(room, cam, car, rng, cfg):
    """生成一帧检测框 + 一个超声读数。"""
    th = car[2]
    boxes = []

    def emit(name, wx, wy, w_cm, conf):
        dx, dy = wx - car[0], wy - car[1]
        fwd = dx * math.cos(th) + dy * math.sin(th)
        lat = -dx * math.sin(th) + dy * math.cos(th)
        if fwd < 20:
            return
        ang = math.degrees(math.atan2(lat, fwd))
        if abs(ang) > cfg["hfov"] / 2 - 2:
            return
        d = math.hypot(lat, fwd)
        if rng.rand() > detect_prob(d, ang, cfg["hfov"]) * cfg["det_gain"]:
            return
        a = cam.project(lat - w_cm / 2, fwd)
        b = cam.project(lat + w_cm / 2, fwd)
        if not a or not b:
            return
        # 底边像素抖动(真实检测器框会飘 2~4px)
        j1 = rng.normal(0, cfg["box_jitter"])
        j2 = rng.normal(0, cfg["box_jitter"])
        x1, x2 = min(a[0], b[0]), max(a[0], b[0])
        y2 = (a[1] + b[1]) / 2 + rng.normal(0, cfg["box_jitter"])
        boxes.append((name, conf, x1 + j1, y2 - 100, x2 + j2, y2))

    # 人
    if not room.seg_blocked(car[0], car[1], room.person[0], room.person[1]):
        emit("person", room.person[0], room.person[1], room.pw, 0.9)
    # 箱子(模型里当 chair/bench, 随便什么非 person 类)
    for i, (bx, by, bw, bh) in enumerate(room.boxes):
        if room.seg_blocked(car[0], car[1], bx, by, skip=i):
            continue
        emit("chair", bx, by, max(bw, bh), 0.7)

    # 超声: 最近实体, 但地面回波把读数封顶在 ~90cm
    d = room.nearest_ahead(car[0], car[1], th)
    if d > 250:
        us = -1.0
    else:
        us = min(d, cfg["us_cap"]) * (1 + rng.normal(0, 0.02))
        if rng.rand() < cfg["us_junk"]:
            us = float(rng.uniform(15, 170))       # 杂值(实测占四成)
    return boxes, us


# ==================== 云端感知仿真 ====================

class CloudSense:
    """模拟"云端 1.6s 一次 + 本地 LK 补帧"这条链路。

    关键点: 云端返回的是 1.3 秒前那一帧的画面, 所以框的位置本身就是过时的;
    本地跟踪只能在这之上做小步修正, 无法消除这笔延迟。
    """

    def __init__(self, room, cam, rng, cfg, interval=1.6, latency=1.3, drift=0.004):
        self.room = room
        self.cam = cam
        self.rng = rng
        self.cfg = cfg
        self.interval = interval
        self.latency = latency
        self.drift = drift * 5 / DT          # 每步漂移量(cm)
        self.next_call = 0.0
        self.pending = None                  # (到达时刻, 快照)
        self.track = None                    # 本地跟踪的世界坐标估计(前向, 横向)
        self.calls = 0

    def _snapshot(self, car):
        th = car[2]
        obs = []
        if not self.room.seg_blocked(car[0], car[1], *self.room.person):
            dx, dy = self.room.person[0] - car[0], self.room.person[1] - car[1]
            fwd = dx * math.cos(th) + dy * math.sin(th)
            lat = -dx * math.sin(th) + dy * math.cos(th)
            if 20 < fwd and abs(math.degrees(math.atan2(lat, fwd))) < self.cfg["hfov"] / 2 - 2:
                if self.rng.rand() < 0.93:          # 云模型偶尔也认不出
                    obs.append(("person", self.room.person[0], self.room.person[1],
                                self.room.pw, 0.9))
        for i, (bx, by, bw, bh) in enumerate(self.room.boxes):
            if self.room.seg_blocked(car[0], car[1], bx, by, skip=i):
                continue
            dx, dy = bx - car[0], by - car[1]
            fwd = dx * math.cos(th) + dy * math.sin(th)
            lat = -dx * math.sin(th) + dy * math.cos(th)
            if 20 < fwd and abs(math.degrees(math.atan2(lat, fwd))) < self.cfg["hfov"] / 2 - 2:
                obs.append(("chair", bx, by, max(bw, bh), 0.75))
        return obs

    def step(self, car, est_pose, t):
        # 发起云端调用(带 1.3s 延迟, 到点才"收到")
        if t >= self.next_call:
            self.next_call = t + self.interval * (0.9 + 0.2 * self.rng.rand())
            self.calls += 1
            self.pending = (t + self.latency, list(car), self._snapshot(car))

        # 收到云端结果 -> 校准本地跟踪
        if self.pending and t >= self.pending[0]:
            _, snap_car, obs = self.pending
            self.pending = None
            self._last = obs                        # 障碍物沿用这一次的结果
            for name, wx, wy, w_cm, conf in obs:
                if name == "person":
                    self.track = [wx, wy]
                    break
            else:
                self.track = None                   # 云说没看见 -> 本地也丢

        # 本地补帧: 跟踪点随车移动做补偿, 并缓慢漂移
        boxes = []
        if self.track:
            th = est_pose[2]
            dx, dy = self.track[0] - est_pose[0], self.track[1] - est_pose[1]
            fwd = dx * math.cos(th) + dy * math.sin(th)
            lat = -dx * math.sin(th) + dy * math.cos(th)
            ang = math.degrees(math.atan2(lat, fwd))
            if fwd > 15 and abs(ang) < self.cfg["hfov"] / 2 - 1:
                a = self.cam.project(lat - self.room.pw / 2, fwd)
                b = self.cam.project(lat + self.room.pw / 2, fwd)
                if a and b:
                    y2 = (a[1] + b[1]) / 2 + self.rng.normal(0, 2.0)
                    boxes.append(("person", 0.9, min(a[0], b[0]), y2 - 100,
                                  max(a[0], b[0]), y2))
                self.track[0] += self.rng.normal(0, self.drift)
                self.track[1] += self.rng.normal(0, self.drift)
            else:
                self.track = None                   # 走出画面, 本地跟丢

        # 障碍沿用云端最近一次的结果(不逐帧跟踪)
        if self.pending is None and self._last_obs():
            for name, wx, wy, w_cm, conf in self._last_obs():
                if name == "person":
                    continue
                th = est_pose[2]
                dx, dy = wx - est_pose[0], wy - est_pose[1]
                fwd = dx * math.cos(th) + dy * math.sin(th)
                lat = -dx * math.sin(th) + dy * math.cos(th)
                if fwd < 15 or abs(math.degrees(math.atan2(lat, fwd))) > self.cfg["hfov"] / 2 - 1:
                    continue
                a = self.cam.project(lat - w_cm / 2, fwd)
                b = self.cam.project(lat + w_cm / 2, fwd)
                if a and b:
                    y2 = (a[1] + b[1]) / 2
                    boxes.append((name, conf, min(a[0], b[0]), y2 - 100,
                                  max(a[0], b[0]), y2))

        # 超声和云端无关, 一直在线
        d = self.room.nearest_ahead(car[0], car[1], car[2])
        if d > 250:
            us = -1.0
        else:
            us = min(d, self.cfg["us_cap"]) * (1 + self.rng.normal(0, 0.02))
            if self.rng.rand() < self.cfg["us_junk"]:
                us = float(self.rng.uniform(15, 170))
        return boxes, us

    _last = None

    def _last_obs(self):
        return self._last


# ==================== 单场景 ====================

def run(sc):
    rng = np.random.RandomState(sc.get("seed", 1))
    room = sc["room"]
    cfg = {
        "hfov": M.HFOV_DEG,
        "det_gain": sc.get("det_gain", 1.0),      # 整体检出能力打折
        "box_jitter": sc.get("box_jitter", 3.0),
        "us_cap": sc.get("us_cap", 90.0),
        "us_junk": sc.get("us_junk", 0.30),
    }
    cam_true = M.Camera(sc.get("camh", 12.0), sc.get("alpha", -8.0))
    mn = M.MapNav(camh=sc.get("camh_guess", 12.0),
                  alpha=sc.get("alpha_guess", -8.0),
                  half=room.half + 80, cell=5)

    true = list(sc["car"])
    mn.pose.x, mn.pose.y, mn.pose.th = true
    mn.pose.v = 11.0 * sc.get("v_err", 1.0)       # 位姿只能靠指令积分, 有误差
    mn.pose.w = 20.5 * sc.get("w_err", 1.0)

    cols = 0
    arrive_t = None
    last_true = list(true)
    still = 0.0
    log = []
    t = 0.0
    result = None

    cloud = CloudSense(room, cam_true, rng, cfg,
                       interval=sc.get("vlm_interval", 1.6),
                       latency=sc.get("vlm_latency", 1.3)) if sc.get("cloud") else None

    while t < MAX_T and result is None:
        prev_true = list(true)                  # 本步开始前的位置, 用来判断有没有真的动
        if cloud:
            boxes, us = cloud.step(true, (mn.pose.x, mn.pose.y, mn.pose.th), t)
        else:
            boxes, us = sense(room, cam_true, true, rng, cfg)
        dets = M.boxes_to_objects(boxes, mn.cam, (mn.pose.x, mn.pose.y, mn.pose.th))
        mn.update(dets, us, now=t)
        cmd = mn.next_cmd(now=t)
        mn.cmd = cmd
        if sc.get("verbose") and cmd != (log[-1] if log else None):
            log.append(cmd)

        # 真车推进(真实运动学, 与估计无关)
        if cmd == "forward":
            true[0] += math.cos(true[2]) * 11.0 * DT * (1 + rng.normal(0, 0.05))
            true[1] += math.sin(true[2]) * 11.0 * DT * (1 + rng.normal(0, 0.05))
        elif cmd == "left":
            true[2] += math.radians(20.5) * DT * (1 + rng.normal(0, 0.06)) * sc.get("slip", 1.0)
        elif cmd == "right":
            true[2] -= math.radians(20.5) * DT * (1 + rng.normal(0, 0.06)) * sc.get("slip", 1.0)

        if room.hit(true[0], true[1], CAR_R):
            cols += 1
            # 真车撞了会被卡住/顶回来, 同时把前方记为障碍(相当于"撞到就知道了"), 清空路径
            true[0], true[1] = prev_true[0], prev_true[1]
            mn.grid.mark(true[0] + math.cos(true[2]) * 18,
                         true[1] + math.sin(true[2]) * 18, M.OCC, 1)
            mn.path = []

        # 估计位姿推进(必须用仿真步长, 不能用墙钟)
        mn.pose.integrate(cmd, DT)

        d = math.hypot(room.person[0] - true[0], room.person[1] - true[1])
        if d < NEAR_GOAL:
            if arrive_t is None:
                arrive_t = t
            elif t - arrive_t > 1.0:
                result = ("ok", t, d)
        else:
            arrive_t = None

        # 卡死判定: 12 秒内既没位移也没转向才算卡死(原地扫描是正常行为)
        moved = math.hypot(true[0] - prev_true[0], true[1] - prev_true[1])
        turned = abs(true[2] - prev_true[2])
        still = 0.0 if (moved > 0.5 or turned > 0.02) else still + DT
        if still > 12.0:
            result = ("stuck", t, d)

        t += DT

    if result is None:
        d = math.hypot(room.person[0] - true[0], room.person[1] - true[1])
        result = ("timeout", t, d)

    tgt_err = None
    if mn.target:
        tgt_err = math.hypot(mn.target[0] - room.person[0], mn.target[1] - room.person[1])

    return {
        "ok": result[0] == "ok" and cols == 0,
        "reason": result[0],
        "t": result[1], "dist": result[2],
        "cols": cols, "tgt_err": tgt_err,
        "log": log,
    }


# ==================== 场景表 ====================

def box(x, y, w, h):
    return (x, y, w, h)


SCENARIOS = [
    dict(name="空地直行", car=(-150, 0, 0), room=Room(person=(150, 0))),
    dict(name="箱子挡中间", car=(-150, 0, 0),
         room=Room(person=(150, 0), boxes=[box(0, 0, 70, 70)])),
    dict(name="人在箱后", car=(-150, 0, 0),
         room=Room(person=(120, 0), boxes=[box(0, 0, 80, 120)])),
    dict(name="人贴墙角落", car=(-150, -100, 0),
         room=Room(person=(170, 160))),
    dict(name="窄缝通道", car=(-170, 0, 0),
         room=Room(person=(150, 0), boxes=[box(-20, -70, 120, 45), box(-20, 70, 120, 45)])),
    dict(name="侧向目标", car=(-100, -100, 0),
         room=Room(person=(60, 120))),
    dict(name="正后方", car=(0, 0, 0), room=Room(person=(-150, 30))),
    dict(name="车贴墙起步", car=(-180, 0, 0), room=Room(person=(80, 80))),
    dict(name="三个箱子", car=(-160, -140, 0),
         room=Room(person=(150, 130), boxes=[box(-40, -60, 60, 60),
                                             box(60, 40, 70, 70),
                                             box(20, -130, 55, 55)])),
    dict(name="检出只有七成", car=(-150, 0, 0), det_gain=0.7,
         room=Room(person=(150, 0), boxes=[box(0, 60, 60, 60)])),
    dict(name="超声杂值四成", car=(-150, 0, 0), us_junk=0.40,
         room=Room(person=(150, 0))),
    dict(name="速度标定偏8%", car=(-150, 0, 0), v_err=0.92,
         room=Room(person=(150, 0), boxes=[box(20, -50, 60, 60)])),
    dict(name="角速度标定偏12%", car=(-150, 0, 0), w_err=1.12,
         room=Room(person=(120, 110))),
    dict(name="俯角估错3度", car=(-150, 0, 0), alpha=-8.0, alpha_guess=-5.0,
         room=Room(person=(150, 0))),
    dict(name="相机高度量错2cm", car=(-150, 0, 0), camh=12.0, camh_guess=14.0,
         room=Room(person=(150, 0))),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--only", default="", help="只跑名字包含该关键字的场景")
    ap.add_argument("--cloud", action="store_true",
                    help="用云端感知模型(1.6s一次+1.3s延迟)代替本地 YOLO")
    args = ap.parse_args()

    names = [s["name"] for s in SCENARIOS]
    print("\n场景".ljust(18) + "结果".ljust(8) + "用时".ljust(9) +
          "最终距".ljust(10) + "碰撞".ljust(6) + "目标估计误差")
    print("-" * 76)
    passed = 0
    fails = []
    for i, sc in enumerate(SCENARIOS):
        if args.only and args.only not in sc["name"]:
            continue
        sc = dict(sc)
        sc["seed"] = args.seed + i * 17
        sc["verbose"] = args.verbose
        if args.cloud:
            sc["cloud"] = True
        t0 = time.time()
        r = run(sc)
        if r["ok"]:
            passed += 1
        else:
            fails.append((sc["name"], r))
        te = "-" if r["tgt_err"] is None else f"{r['tgt_err']:.0f}cm"
        reason = {"ok": "", "timeout": "超时", "stuck": "卡死"}.get(r["reason"], r["reason"])
        if r["ok"] is False and r["reason"] == "ok":
            reason = "碰撞"
        print(sc["name"].ljust(18) +
              ("PASS" if r["ok"] else "FAIL").ljust(8) +
              f"{r['t']:.0f}s".ljust(9) +
              f"{r['dist']:.0f}cm".ljust(10) +
              str(r["cols"]).ljust(6) + te + "  " + reason +
              f"  ({time.time() - t0:.1f}s)")
        if args.verbose and not r["ok"]:
            print("   指令序列: " + "->".join(r["log"][:24]))

    total = len([s for s in SCENARIOS if not args.only or args.only in s["name"]])
    print("-" * 76)
    print(f"合计 {passed}/{total} 通过  ({passed / total * 100:.0f}%)")
    if fails:
        print("失败: " + ", ".join(f"{n}({r['reason']})" for n, r in fails))
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())

