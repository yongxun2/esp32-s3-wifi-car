#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""seek_sim.py —— 用仿真验证"云视觉 + 超声"的寻人避障（不画地图）

跑的是实车 seek_person.py 里那个 Brain 状态机本体：
    框中心偏差(px)  ->  ALIGN 左/右转
    框宽(px) 估距    ->  APPROACH 前进 / ARRIVE 停住
    超声贴脸         ->  ESCAPE 先后退再转向
    丢人             ->  SEARCH 原地扫视 + 挪位

感知有两种：
    默认(云)  CloudSense: 1.6s 一次云端调用 + 1.3s 延迟 + 偶发漏检 + 本地跟踪漂移
    --local   本地 YOLO 式逐帧检出(理想帧率)

用法: python seek_sim.py [--local] [--only 关键字] [--verbose] [--seed N]
"""

import argparse
import math
import sys
from collections import deque

import numpy as np

import map_nav as M
import map_test as T
from seek_person import (Brain, FX, FRAME_W, NEAR_CM, OBST_CM, PERSON_R_CM,
                         PERSON_W_M)
from vlm import obstacle_hint

DT = 0.2                     # 5fps, 对齐实车
MAX_T = 120.0
CAR_R = 10.0
V_FWD = 36.0                 # 实车低速档实测 cm/s (PULSE_V)
V_BACK = 30.0
W_TURN = 20.5                # deg/s
HIT_CM = 25.0                # 板端 25cm 前向拦截
ARRIVE_HOLD = 1.0


class Car:
    """真车运动学 + 碰撞。指令只有 forward/backward/left/right/stop。"""

    def __init__(self, room, x, y, th):
        self.room = room
        self.x, self.y, self.th = x, y, th
        self.cols = 0
        self.blocked = False

    def step(self, cmd, us_raw):
        self.blocked = False
        px, py = self.x, self.y
        # 板端 25cm 前向拦截: 发 forward 也不动, 这就是实车的 blocked 信号
        if cmd == "forward" and 0.0 < us_raw < HIT_CM:
            self.blocked = True
            return
        if cmd == "forward":
            self.x += math.cos(self.th) * V_FWD * DT
            self.y += math.sin(self.th) * V_FWD * DT
        elif cmd == "backward":
            self.x -= math.cos(self.th) * V_BACK * DT
            self.y -= math.sin(self.th) * V_BACK * DT
        elif cmd == "left":
            self.th += math.radians(W_TURN) * DT
        elif cmd == "right":
            self.th -= math.radians(W_TURN) * DT
        if self.room.hit(self.x, self.y, CAR_R):
            self.cols += 1
            self.x, self.y = px, py
            self.blocked = True


def pick_person(boxes):
    """选最大(最近)的人框, 丢弃 35px 以下的窄框(实车同款过滤)。"""
    best = None
    for name, conf, x1, y1, x2, y2 in boxes:
        if name != "person":
            continue
        if (x2 - x1) < 35:
            continue
        if best is None or (x2 - x1) > (best[2] - best[0]):
            best = (x1, y1, x2, y2)
    return best


def run(sc, use_cloud=True, verbose=False, trace=0.0):
    rng = np.random.RandomState(sc.get("seed", 1))
    room = sc["room"]
    cfg = {"hfov": M.HFOV_DEG, "det_gain": sc.get("det_gain", 1.0),
           "box_jitter": sc.get("box_jitter", 3.0),
           "us_cap": sc.get("us_cap", 90.0), "us_junk": sc.get("us_junk", 0.30)}
    cam_true = M.Camera(sc.get("camh", 12.0), sc.get("alpha", -8.0))
    car = Car(room, *sc["car"])
    brain = Brain(target=NEAR_CM)
    if use_cloud:
        perc = T.CloudSense(room, cam_true, rng, cfg,
                            interval=sc.get("vlm_interval", 1.6),
                            latency=sc.get("vlm_latency", 1.3))
    else:
        perc = None

    err_hist = deque(maxlen=7)
    d_hist = deque(maxlen=5)
    us_hist = deque()             # (时刻, 读数), 只留 0.7s
    last_vis_d = 0.0
    log = []
    t = 0.0
    arrive_t = None
    result = None

    while t < MAX_T and result is None:
        if use_cloud:
            boxes, us_raw = perc.step((car.x, car.y, car.th),
                                      (car.x, car.y, car.th), t)
        else:
            boxes, us_raw = T.sense(room, cam_true, (car.x, car.y, car.th), rng, cfg)

        # 仿真世界是真实世界的横向镜像: map_nav.Camera 里 px>cx 对应"物体在车左侧",
        # 真实针孔相机相反。实车的 TURN_SIGN / 避障方向都是在真实相机上标定的,
        # 所以这里把框镜像回真实相机坐标, 后面的判断一律按真实相机语义写。
        boxes = [(n, c, FRAME_W - x2, y1, FRAME_W - x1, y2)
                 for n, c, x1, y1, x2, y2 in boxes]
        obstruct, free, near = obstacle_hint(boxes)

        box = pick_person(boxes)
        seen = box is not None
        err, dist = 0.0, 999.0
        if seen:
            x1, y1, x2, y2 = box
            err = (x1 + x2) / 2.0 - FRAME_W / 2.0
            err_hist.append(err)
            err = sorted(err_hist)[len(err_hist) // 2]
            w_px = max(1.0, x2 - x1)
            d_vis = FX * PERSON_W_M * 100.0 / w_px        # 框宽估距(实车同款)
            d_hist.append(d_vis)
            d_vis = sorted(d_hist)[len(d_hist) // 2]
            dist = d_vis
            last_vis_d = d_vis
        else:
            err_hist.clear()
            d_hist.clear()
            if t - brain.last_seen < 3.0 and last_vis_d > 0:
                dist = last_vis_d

        # 超声: 实车同款 0.7s 中值 + 最小值, 压制四成杂值
        if us_raw > 0:
            us_hist.append((t, us_raw))
        while us_hist and t - us_hist[0][0] > 0.7:
            us_hist.popleft()
        if us_hist:
            vals = sorted(v for _, v in us_hist)
            us_m = vals[len(vals) // 2]          # 中值: 稳定读数
            us_near = vals[0]                    # 最小值: 防撞用
        else:
            us_m = us_near = -1.0

        # 超声: 车头真实余量。实车那层"必须和视觉距离吻合才采信"的门控会把
        # 箱子挡在人前面这种情况恰好丢掉(视觉说人还远/看不见, 超声说 25cm),
        # 而它正是唯一的避障信号。这里直接用 0.7s 中值, 最小值另做一道兜底。
        us_brain = us_m if us_m > 0 else -1.0
        # 防撞用中值而不是最小值: 四成杂值里一堆 15~25 的假低值, 取最小会一直在假障碍上打转
        us_guard = us_m

        cmd, state = brain.step(t, seen, err, dist, us_brain,
                                blocked=car.blocked, obstruct=obstruct,
                                us_near=us_guard, free=free, near=near)
        if verbose and (not log or log[-1][1] != state):
            log.append((round(t, 1), state, cmd, round(err), round(dist)))
        if trace and t <= trace:
            print(f"t={t:5.1f} pos=({car.x:6.1f},{car.y:6.1f},{math.degrees(car.th):6.0f})"
                  f" seen={int(seen)} box={None if not seen else tuple(round(v) for v in box)}"
                  f" err={err:7.1f} dist={dist:7.1f} us={us_m:6.1f} usb={us_brain:6.1f}"
                  f" blk={int(car.blocked)} -> {state}/{cmd}")
        car.step(cmd, us_guard)

        d = math.hypot(room.person[0] - car.x, room.person[1] - car.y)
        if state == "ARRIVE" and d < NEAR_CM + 20:
            if arrive_t is None:
                arrive_t = t
            elif t - arrive_t > ARRIVE_HOLD:
                result = ("ok", t, d)
        else:
            arrive_t = None
        t += DT

    if result is None:
        d = math.hypot(room.person[0] - car.x, room.person[1] - car.y)
        result = ("timeout", t, d)
    return {"ok": result[0] == "ok" and car.cols == 0, "reason": result[0],
            "t": result[1], "dist": result[2], "cols": car.cols, "log": log,
            "pos": (round(car.x), round(car.y), round(math.degrees(car.th)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--local", action="store_true", help="用本地逐帧检出代替云端")
    ap.add_argument("--only", default="")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--trace", type=float, default=0.0, help="打印前 N 秒每步状态")
    args = ap.parse_args()

    print("\n场景".ljust(18) + "结果".ljust(8) + "用时".ljust(9) +
          "最终距".ljust(10) + "碰撞")
    print("-" * 70)
    passed, fails = 0, []
    for i, sc in enumerate(T.SCENARIOS):
        if args.only and args.only not in sc["name"]:
            continue
        sc = dict(sc)
        sc["seed"] = args.seed + i * 17
        r = run(sc, use_cloud=not args.local, verbose=args.verbose,
                trace=args.trace)
        if r["ok"]:
            passed += 1
        else:
            fails.append((sc["name"], r))
        print(sc["name"].ljust(18) + ("PASS" if r["ok"] else "FAIL").ljust(8) +
              f"{r['t']:.0f}s".ljust(9) + f"{r['dist']:.0f}cm".ljust(10) +
              str(r["cols"]) + ("  " + r["reason"] if not r["ok"] else "") +
              f"  终点{r['pos']}")
        if args.verbose and not r["ok"]:
            print("   状态: " + " | ".join(f"{a}s {b}/{c}" for a, b, c, *_ in r["log"][:30]))
    total = passed + len(fails)
    print("-" * 70)
    print(f"合计 {passed}/{total} 通过  ({passed / max(1, total) * 100:.0f}%)")
    if fails:
        print("失败: " + ", ".join(n for n, _ in fails))
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
