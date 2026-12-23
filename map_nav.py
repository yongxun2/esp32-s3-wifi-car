#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
map_nav.py —— 单目 + 超声 2D 栅格地图 / 路径规划 / 闭环导航

原理（全部在电脑端执行，小车只收指令、回传感器）:
  1. 相机朝前、略有俯角。地面上的点 (X 横向, Y 前向) 与像素 (x, y) 一一对应,
     只要知道"相机离地高度 h"和"俯角 alpha", 就能把画面底部任意一点反投影成地面坐标。
  2. 超声读到车头正前方第一个物体 -> 一个 (距离 D) 锚点。配合该物体框的底边像素行,
     可以反解出 alpha —— 这就是用户说的"超声读数作为基准"。
  3. YOLO 检出物体后, 取框的"底边中心"反投影 -> 地图坐标; 框左右底角反投影之差 -> 占地宽度。
     贴地物体(人/箱子/椅子/水瓶)全部适用, 不需要知道物体是什么。
  4. 画面底部区域(地平线以下)每隔若干像素采样 -> 反投影 -> 该处地面是空的, 标为 free。
  5. 栅格地图 + 车半径膨胀 + A*, 输出 waypoint; 小车沿 waypoint 走。
  6. 闭环校正: 目标在连续帧里的世界坐标漂移 -> 反推位姿误差并缓释修正;
     超声稳定读数 -> 校正前向尺度。

用法:
  python map_nav.py --selftest              离线验证几何(不连车)
  python map_nav.py --camh 12                连车跑, 相机离地 12cm
  python map_nav.py --camh 12 --calib        用超声锚点标定俯角
"""

import argparse
import base64
import heapq
import json
import math
import os
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

# ==================== 相机几何 ====================

FRAME_W, FRAME_H = 640, 480
HFOV_DEG = 84.3                     # 实测视场(seek_person.py 同值)
FX = FRAME_W / (2.0 * math.tan(math.radians(HFOV_DEG / 2.0)))
CX, CY = FRAME_W / 2.0, FRAME_H / 2.0


class Camera:
    """针孔相机 + 地面平面模型。h 单位 cm，角度单位 rad。

    alpha > 0 表示镜头抬起, alpha < 0 表示俯视。
    """

    def __init__(self, h_cm=12.0, alpha_deg=-8.0, f=FX, cx=CX, cy=CY):
        self.h = float(h_cm)
        self.alpha = math.radians(alpha_deg)
        self.f = float(f)
        self.cx = float(cx)
        self.cy = float(cy)

    # ---- 像素 -> 地面 ----
    def ground(self, px, py):
        """画面像素 (px, py) 对应的地面点 -> (横向cm, 前向cm) 或 None(地平线以上)。"""
        ux = (px - self.cx) / self.f
        uy = (py - self.cy) / self.f
        s, c = math.sin(self.alpha), math.cos(self.alpha)
        den = uy * c - s
        if den <= 1e-6:
            return None                      # 这条射线朝上, 打不到地面
        t = self.h / den
        return (ux * t, (uy * s + c) * t)

    # ---- 地面 -> 像素(自检/画图用) ----
    def project(self, X, Y):
        """地面点 (横向cm, 前向cm) -> (px, py) 或 None(在相机背后)。"""
        s, c = math.sin(self.alpha), math.cos(self.alpha)
        d = Y * c - self.h * s
        if abs(d) < 1e-9:
            return None
        uy = (Y * s + self.h * c) / d
        den = uy * c - s
        if den <= 1e-9:
            return None
        ux = X * den / self.h
        return (self.cx + self.f * ux, self.cy + self.f * uy)

    def horizon_row(self):
        """地平线所在像素行: 该行以下才是地面。"""
        return self.cy + self.f * math.tan(self.alpha)


def solve_pitch(h_cm, y_bottom, dist_cm, cam=None):
    """已知相机高度 h、物体底边像素行、地面真实距离 -> 反解俯角(度)。

    由 Y = h(uy*s+c)/(uy*c-s) 解出 tan(alpha) = (k*uy - 1)/(uy + k), k = Y/h
    """
    cam = cam or Camera(h_cm)
    uy = (y_bottom - cam.cy) / cam.f
    k = dist_cm / float(h_cm)
    t = (k * uy - 1.0) / (uy + k)
    return math.degrees(math.atan(t))


def solve_h_alpha(pairs, cam=None):
    """两个锚点同时解 h 和 alpha。pairs = [(y_bottom_px, dist_cm), ...]

    单点只能解一个未知量(需要卷尺量 h); 两个不同距离的点可以两个都解出来。
    """
    cam = cam or Camera()
    (y1, d1), (y2, d2) = pairs
    u1 = (y1 - cam.cy) / cam.f
    u2 = (y2 - cam.cy) / cam.f
    # 每个点满足 d = h*(u*s+c)/(u*c-s) -> d*u*c - d*s = h*u*s + h*c
    # 整理成关于 (h) 的两个方程, 消去 h:
    #   h = d*(u*c-s)/(u*s+c)
    # 令两者相等, 解 tan(alpha)=t:
    #   d1*(u1-u1*t*... ) 见推导, 直接数值二分更稳
    def h_of(t):
        s = t / math.sqrt(1 + t * t)
        c = 1 / math.sqrt(1 + t * t)
        return d1 * (u1 * c - s) / (u1 * s + c)

    def g(t):
        s = t / math.sqrt(1 + t * t)
        c = 1 / math.sqrt(1 + t * t)
        return d2 * (u2 * c - s) / (u2 * s + c) - h_of(t)

    lo, hi = -1.2, 1.2                     # tan 范围 -> ±50°
    for _ in range(80):
        mid = (lo + hi) / 2
        if g(mid) * g(lo) > 0:
            lo = mid
        else:
            hi = mid
    t = (lo + hi) / 2
    h = h_of(t)
    return h, math.degrees(math.atan(t))


# ==================== 栅格地图 ====================

UNKNOWN, FREE, OCC, PERSON, PATH = 0, 1, 2, 3, 4


class Grid:
    """以世界原点为中心的方形栅格, 每格 CELL cm。车在 (0,0) 起步。"""

    def __init__(self, half_cm=300, cell=5):
        self.cell = cell
        self.half = half_cm
        self.n = int(2 * half_cm / cell)
        self.a = np.zeros((self.n, self.n), dtype=np.uint8)

    def to_idx(self, x, y):
        return (int((y + self.half) / self.cell), int((x + self.half) / self.cell))

    def to_world(self, iy, ix):
        return (ix * self.cell - self.half + self.cell / 2.0,
                iy * self.cell - self.half + self.cell / 2.0)

    def inside(self, iy, ix):
        return 0 <= iy < self.n and 0 <= ix < self.n

    def mark(self, x, y, val, radius=1):
        iy, ix = self.to_idx(x, y)
        if not self.inside(iy, ix):
            return
        self.a[max(0, iy - radius):iy + radius + 1,
               max(0, ix - radius):ix + radius + 1] = val

    def mark_free_seg(self, x0, y0, x1, y1):
        """把从车到地面采样点之间的格子标为 free(相机看见这块地面, 说明是空的)。"""
        n = int(max(abs(x1 - x0), abs(y1 - y0)) / self.cell) + 1
        n = min(n, 200)
        for k in range(n + 1):
            f = k / max(1, n)
            x = x0 + (x1 - x0) * f
            y = y0 + (y1 - y0) * f
            iy, ix = self.to_idx(x, y)
            if self.inside(iy, ix) and self.a[iy, ix] == UNKNOWN:
                self.a[iy, ix] = FREE

    def blocked(self, inflate_cm=14.0):
        """生成不可通行掩码: 障碍膨胀(防擦碰) + 地图外。"""
        b = (self.a == OCC) | (self.a == PERSON)
        r = int(round(inflate_cm / self.cell))
        if r <= 0:
            return b
        out = b.copy()
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy > r * r:
                    continue
                sh = np.zeros_like(b)
                ys = slice(max(0, dy), self.n + min(0, dy))
                xs = slice(max(0, dx), self.n + min(0, dx))
                ys2 = slice(max(0, -dy), self.n + min(0, -dy))
                xs2 = slice(max(0, -dx), self.n + min(0, -dx))
                sh[ys, xs] = b[ys2, xs2]
                out |= sh
        return out

    def astar(self, start_xy, goal_xy, inflate_cm=14.0, allow_unknown=False):
        """8 邻域 A*, 返回世界坐标 waypoint 列表(已做捷径平滑)。

        allow_unknown=False 时只走"相机真看见过的空地", 未知区域当墙 ——
        否则规划会直接穿过还没看见的墙, 实测撞墙 60 次以上。
        """
        blk = self.blocked(inflate_cm)
        if not allow_unknown:
            blk = blk | (self.a != FREE)
        # 车当前所在格一定可走(起步时脚下还没画出来)
        sy0, sx0 = self.to_idx(*start_xy)
        if self.inside(sy0, sx0):
            blk[sy0, sx0] = False
        sy, sx = self.to_idx(*start_xy)
        gy, gx = self.to_idx(*goal_xy)
        if not self.inside(sy, sx) or not self.inside(gy, gx):
            return []
        if blk[gy, gx]:
            # 目标被占了(人站在障碍旁很正常): 就近找一个可通行格
            found = None
            for r in range(1, 25):
                for dy in range(-r, r + 1):
                    for dx in range(-r, r + 1):
                        ny, nx = gy + dy, gx + dx
                        if self.inside(ny, nx) and not blk[ny, nx]:
                            found = (ny, nx)
                            break
                    if found:
                        break
                if found:
                    break
            if not found:
                return []
            gy, gx = found

        n = self.n
        INF = float("inf")
        dist = np.full((n, n), INF, dtype=np.float32)
        prev = np.full((n, n, 2), -1, dtype=np.int16)
        dist[sy, sx] = 0
        h = lambda y, x: math.hypot(y - gy, x - gx)
        pq = [(h(sy, sx), 0.0, sy, sx)]
        seen = np.zeros((n, n), dtype=bool)
        dirs = [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1),
                (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
        while pq:
            _, g0, y, x = heapq.heappop(pq)
            if seen[y, x]:
                continue
            seen[y, x] = True
            if y == gy and x == gx:
                break
            for dy, dx, w in dirs:
                ny, nx = y + dy, x + dx
                if not self.inside(ny, nx) or blk[ny, nx]:
                    continue
                # 斜着走要求两侧都不挡, 否则会切墙角
                if dy and dx and (blk[y, nx] or blk[ny, x]):
                    continue
                g = g0 + w
                if g < dist[ny, nx]:
                    dist[ny, nx] = g
                    prev[ny, nx] = (y, x)
                    heapq.heappush(pq, (g + h(ny, nx), g, ny, nx))
        if not seen[gy, gx]:
            return []

        cells = []
        cur = (gy, gx)
        while cur != (-1, -1):
            cells.append(cur)
            p = prev[cur[0], cur[1]]
            cur = (int(p[0]), int(p[1])) if p[0] >= 0 else (-1, -1)
        cells.reverse()
        pts = [self.to_world(y, x) for y, x in cells]
        return self._simplify(pts)

    def _simplify(self, pts):
        """去掉共线点, 只保留拐角。"""
        if len(pts) < 3:
            return pts
        out = [pts[0]]
        for i in range(1, len(pts) - 1):
            ax, ay = out[-1]
            bx, by = pts[i]
            cx, cy = pts[i + 1]
            cross = (bx - ax) * (cy - by) - (by - ay) * (cx - bx)
            if abs(cross) > 1e-6:
                out.append(pts[i])
        out.append(pts[-1])
        return out


# ==================== 感知 ====================

def boxes_to_objects(boxes, cam, pose, min_conf=0.25):
    """YOLO 框 -> 地面物体列表。

    boxes: [(cls_name, conf, x1, y1, x2, y2), ...] 像素坐标
    pose : (x, y, th) 车在世界坐标的位姿, th 弧度
    返回 [{'cls','conf','x','y','w_cm','d_cm','is_person'}, ...]
    """
    th = pose[2]
    out = []
    for name, conf, x1, y1, x2, y2 in boxes:
        if conf < min_conf:
            continue
        # 用底边中心: 贴地物体只有底边落在它实际站的地方
        g = cam.ground((x1 + x2) / 2.0, y2)
        if g is None:
            continue
        lat, fwd = g
        if fwd <= 5 or fwd > 600:
            continue
        # 底边左右角的横向距离差 = 物体占地宽度
        gl = cam.ground(x1, y2)
        gr = cam.ground(x2, y2)
        w_cm = abs((gr[0] if gr else lat) - (gl[0] if gl else lat))
        # 车头坐标系 -> 世界坐标
        wx = pose[0] + lat * math.cos(th + math.pi / 2) + fwd * math.cos(th)
        wy = pose[1] + lat * math.sin(th + math.pi / 2) + fwd * math.sin(th)
        out.append({
            "cls": name, "conf": round(float(conf), 2),
            "x": wx, "y": wy, "w_cm": round(w_cm, 1),
            "d_cm": round(math.hypot(lat, fwd), 1),
            "is_person": name == "person",
            "lat": lat, "fwd": fwd,
        })
    return out


def ground_scan(cam, pose, dists=(25, 38, 55, 80, 115, 165, 235, 330, 450), cols=24):
    """把地面按"距离"采样成网格(距离 × 列), 用于填出"看得见的空地"。

    按像素行均匀采样是错的: 行距 30px 换算到距离是 130cm/68cm/44cm/32cm...
    远处的采样点全挤在近处, 地图只画到 1.3 米, 规划就过不去。
    改成按距离取行, 近密远疏, 一路覆盖到 4.5 米。
    """
    th = pose[2]
    out = []
    for d in dists:
        p0 = cam.project(0, d)
        py = FRAME_H - 1 if p0 is None else p0[1]
        if py < cam.horizon_row() + 1:
            break                       # 已经在地平线以上, 再远看不见
        line = []
        for j in range(cols):
            px = FRAME_W * (j + 0.5) / cols
            g = cam.ground(px, py)
            if g is None:
                line.append(None)
                continue
            lat, fwd = g
            if fwd <= 8 or fwd > 600:
                line.append(None)
                continue
            wx = pose[0] + lat * math.cos(th + math.pi / 2) + fwd * math.cos(th)
            wy = pose[1] + lat * math.sin(th + math.pi / 2) + fwd * math.sin(th)
            line.append((wx, wy))
        out.append(line)
    return out


# ==================== 位姿(无 IMU, 指令积分 + 视觉校正) ====================

class Pose:
    def __init__(self, v_fwd=11.0, w_turn=20.5):
        self.x = 0.0
        self.y = 0.0
        self.th = 0.0                    # 0 = 朝 +X
        self.v = v_fwd                  # cm/s 前进速度(标定值)
        self.w = w_turn                 # deg/s 原地转角速度(标定值)
        self.t = time.time()

    def integrate(self, cmd, dt=None, now=None):
        """按指令积分位姿。

        dt / now 显式传入: 仿真一步 0.2s, 但墙钟只过几毫秒; 用 time.time() 会让
        估计位姿几乎不动(实测 25 秒仿真只累计 5cm), 地图/目标全部错位。
        """
        if dt is None:
            now = time.time() if now is None else now
            dt = min(0.5, max(0.0, now - self.t))
            self.t = now
        dt = min(0.5, max(0.0, dt))
        if cmd == "forward":
            self.x += math.cos(self.th) * self.v * dt
            self.y += math.sin(self.th) * self.v * dt
        elif cmd == "backward":
            self.x -= math.cos(self.th) * self.v * 0.82 * dt
            self.y -= math.sin(self.th) * self.v * 0.82 * dt
        elif cmd == "left":
            self.th += math.radians(self.w) * dt
        elif cmd == "right":
            self.th -= math.radians(self.w) * dt


# ==================== 主控 ====================

class MapNav:
    def __init__(self, camh=12.0, alpha=-8.0, half=300, cell=5):
        self.cam = Camera(camh, alpha)
        self.grid = Grid(half, cell)
        self.pose = Pose()
        self.target = None               # 人的世界坐标
        self.path = []
        self.last_plan = 0.0
        self.us = -1.0
        self.objs = []
        self.cmd = "stop"
        self.lock = threading.Lock()

    def update(self, detections, us_cm, now=None):
        """一帧感知结果 -> 更新地图 / 目标 / 路径。detections = boxes_to_objects 的输出。

        now 显式传入: 仿真里时间推进比真实钟快几十倍, 用 time.time() 会导致
        "重规划间隔"永远不到, 车一直沿着几秒前的旧路径走。
        """
        if now is None:
            now = time.time()
        with self.lock:
            pose = (self.pose.x, self.pose.y, self.pose.th)
            self.us = us_cm
            self.objs = detections

            # 1. 空地: 把画面底部看得见的地面连成网格填进去(不是只画射线)
            rows = ground_scan(self.cam, pose)
            for r, line in enumerate(rows):
                for c in range(len(line) - 1):
                    if line[c] and line[c + 1]:
                        self.grid.mark_free_seg(line[c][0], line[c][1],
                                                line[c + 1][0], line[c + 1][1])
                if r > 0:
                    prev = rows[r - 1]
                    for c, p in enumerate(line):
                        q = prev[c]
                        if p and q:
                            self.grid.mark_free_seg(p[0], p[1], q[0], q[1])
            # 车脚下 10cm 一定是空的(只补未知格, 不覆盖已标的人/障碍)
            iy, ix = self.grid.to_idx(pose[0], pose[1])
            sub = self.grid.a[max(0, iy - 1):iy + 2, max(0, ix - 1):ix + 2]
            sub[sub == UNKNOWN] = FREE
            # 把车和最近一圈地面点连起来, 否则脚下这块会和地面网格断开(A* 出不了门)
            near = rows[-1] if rows else []
            for p in near:
                if p:
                    self.grid.mark_free_seg(pose[0], pose[1], p[0], p[1])

            # 2. 超声: 只在"贴脸"(<45cm)时当障碍, 更远的读数不可信 ——
            #    实测地面回波会把读数封顶在 90cm 左右, 当障碍会把车头前 90cm 全标成墙,
            #    车就永远动不了。45cm 内是"确实顶上了", 用来防撞。
            if 6 < us_cm < 45:
                ax = pose[0] + math.cos(pose[2]) * us_cm
                ay = pose[1] + math.sin(pose[2]) * us_cm
                self.grid.mark_free_seg(pose[0], pose[1], ax, ay)
                self.grid.mark(ax, ay, OCC, 0)
            elif 45 <= us_cm < 200:
                # 远距离读数只能说明"这一段是空的", 不标障碍
                ax = pose[0] + math.cos(pose[2]) * min(us_cm, 90)
                ay = pose[1] + math.sin(pose[2]) * min(us_cm, 90)
                self.grid.mark_free_seg(pose[0], pose[1], ax, ay)

            # 3. 物体: 人单独标, 其余标障碍
            for o in detections:
                self.grid.mark(o["x"], o["y"],
                               PERSON if o["is_person"] else OCC, 0)

            persons = [o for o in detections if o["is_person"]]
            if persons:
                best = max(persons, key=lambda o: o["conf"])
                if self.target is None:
                    self.target = (best["x"], best["y"])
                else:
                    # 闭环校正: 目标位置做低通, 抑制单帧抖动
                    self.target = (0.7 * self.target[0] + 0.3 * best["x"],
                                   0.7 * self.target[1] + 0.3 * best["y"])
                self.grid.mark(self.target[0], self.target[1], PERSON, 0)

            # 4. 每 0.5s 重规划一次
            if self.target and now - self.last_plan > 0.5:
                self.last_plan = now
                p = self.grid.astar((pose[0], pose[1]), self.target, 14.0)
                if not p:
                    # 保守规划失败(人的身体挡住了他身后的地面, 目标周围没有已知空地):
                    # 退一步允许穿过未知区域, 靠超声贴脸兜底
                    p = self.grid.astar((pose[0], pose[1]), self.target, 10.0,
                                        allow_unknown=True)
                if p:
                    self.path = p

    def _frontier_goal(self, max_r=250.0):
        """找一个"已知空地的边缘"(未知格紧挨可通行格)作为探索目标。

        目标被人/箱子挡住时, 靠这个才能主动绕过去找, 否则车会一直停着。
        """
        a = self.grid.a
        free = (a == FREE)
        if not free.any():
            return None
        grown = np.zeros_like(free)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                grown |= np.roll(np.roll(free, dy, 0), dx, 1)
        # 未知区域的邻域: 已知空地里紧挨着未知格的那些, 就是"看得见的最远边缘"
        unk = (a == UNKNOWN)
        grown_unk = np.zeros_like(unk)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                grown_unk |= np.roll(np.roll(unk, dy, 0), dx, 1)
        cand = (a == FREE) & grown_unk          # 目标必须是"已知空地"(不是未知格)
        ys, xs = np.nonzero(cand)
        if len(ys) == 0:
            return None
        px, py = self.pose.x, self.pose.y
        wx = xs * self.grid.cell - self.grid.half + self.grid.cell / 2
        wy = ys * self.grid.cell - self.grid.half + self.grid.cell / 2
        d = np.hypot(wx - px, wy - py)
        ok = d < max_r
        if not ok.any():
            return None
        i = int(np.argmin(np.where(ok, d, 1e9)))
        return (float(wx[i]), float(wy[i]))

    def _explore(self, now=None):
        """没有目标/没有路径时的探索: 先走向未知边缘, 实在没有就原地扫描。"""
        if now is None:
            now = time.time()
        if now - getattr(self, "_exp_plan", -1e9) > 1.2:
            self._exp_plan = now
            g = self._frontier_goal()
            if g:
                p = self.grid.astar((self.pose.x, self.pose.y), g, 14.0)
                if len(p) > 1:
                    self.path = p
        if len(self.path) > 1:
            return self._follow()
        # 没有任何未知区域可去(地图已画满) -> 原地转圈找
        if now > getattr(self, "_exp_until", 0):
            self._exp_until = now + 18.0
            self._exp_dir = "right" if getattr(self, "_exp_dir", "left") == "left" else "left"
        return getattr(self, "_exp_dir", "left")

    def _follow(self):
        px, py = self.pose.x, self.pose.y
        while len(self.path) > 1:
            wx, wy = self.path[0]
            if math.hypot(wx - px, wy - py) < 12:
                self.path.pop(0)
            else:
                break
        wx, wy = self.path[0]
        d = math.hypot(wx - px, wy - py)
        if d < 6:
            return "stop"
        br = math.atan2(wy - py, wx - px) - self.pose.th
        while br > math.pi:
            br -= 2 * math.pi
        while br < -math.pi:
            br += 2 * math.pi
        deg = math.degrees(br)
        if deg > 14:
            return "left"
        if deg < -14:
            return "right"
        return "forward"

    def next_cmd(self, now=None):
        """沿 waypoint 走: 偏差大就原地转, 否则直行。没有目标就去探索。"""
        if self.target is None or not self.path:
            return self._explore(now)
        return self._follow()

    def snapshot(self):
        with self.lock:
            a = self.grid.a
            g = np.where(a == OCC, 1, np.where(a == FREE, 2, 0)).astype(np.uint8)
            if self.path:
                for wx, wy in self.path:
                    iy, ix = self.grid.to_idx(wx, wy)
                    if self.grid.inside(iy, ix):
                        g[iy, ix] = 3
            if self.target:
                iy, ix = self.grid.to_idx(*self.target)
                if self.grid.inside(iy, ix):
                    g[iy, ix] = 4
            return {
                "n": self.grid.n, "cell": self.grid.cell, "half": self.grid.half,
                "grid": base64.b64encode(g.tobytes()).decode("ascii"),
                "car": [self.pose.x, self.pose.y, math.degrees(self.pose.th)],
                "target": list(self.target) if self.target else None,
                "path": [list(p) for p in self.path],
                "objs": [{k: o[k] for k in ("cls", "conf", "x", "y", "w_cm", "d_cm")}
                         for o in self.objs],
                "us": self.us, "cmd": self.cmd,
                "alpha": math.degrees(self.cam.alpha), "camh": self.cam.h,
            }


# ==================== 自检 ====================

def selftest():
    ok = True

    def chk(name, cond, extra=""):
        nonlocal ok
        print(("  [OK]   " if cond else "  [FAIL] ") + name + ("  " + extra if extra else ""))
        if not cond:
            ok = False

    print("\n=== 1. 地面反投影往返 ===")
    cam = Camera(h_cm=12.0, alpha_deg=-8.0)
    worst = 0.0
    for Y in (30, 60, 100, 150, 220, 300):
        for X in (-40, -15, 0, 15, 40):
            p = cam.project(X, Y)
            if p is None:
                continue
            g = cam.ground(*p)
            if g is None:
                worst = 999
                continue
            worst = max(worst, math.hypot(g[0] - X, g[1] - Y))
    chk("任意地面点 投影->反投影 误差 < 1cm", worst < 1.0, f"最大 {worst:.3f}cm")

    print("\n=== 2. 由超声锚点反解俯角 ===")
    for true_alpha in (-4.0, -8.0, -12.0, -16.0):
        c = Camera(h_cm=12.0, alpha_deg=true_alpha)
        for D in (70.0, 95.0):
            p = c.project(0, D)
            a = solve_pitch(12.0, p[1], D, c)
            chk(f"alpha={true_alpha}° D={D}cm 反解", abs(a - true_alpha) < 0.3,
                f"得到 {a:.2f}°")

    print("\n=== 3. 两点同时解 h 和 alpha ===")
    c = Camera(h_cm=11.0, alpha_deg=-10.0)
    p1 = c.project(0, 70)
    p2 = c.project(0, 160)
    h, a = solve_h_alpha([(p1[1], 70.0), (p2[1], 160.0)], c)
    chk("h 误差 < 0.5cm", abs(h - 11.0) < 0.5, f"得到 {h:.2f}cm")
    chk("alpha 误差 < 0.5°", abs(a + 10.0) < 0.5, f"得到 {a:.2f}°")

    print("\n=== 4. 检测框 -> 地面坐标 ===")
    cam = Camera(h_cm=12.0, alpha_deg=-8.0)
    pose = (0.0, 0.0, 0.0)
    # 造一个 45cm 宽、站在车前 150cm、偏右 30cm 的"人"
    bx = [cam.project(30 - 22.5, 150), cam.project(30 + 22.5, 150)]
    y_bottom = bx[0][1]
    objs = boxes_to_objects([("person", 0.9, bx[0][0], 100, bx[1][0], y_bottom)], cam, pose)
    chk("检出 1 个目标", len(objs) == 1)
    if objs:
        o = objs[0]
        # 车头朝 +X: 前向 150 -> x=150, 横向 30 -> y=30
        err = math.hypot(o["x"] - 150, o["y"] - 30)
        chk("位置误差 < 4cm", err < 4.0, f"({o['x']:.1f},{o['y']:.1f}) 误差 {err:.2f}cm")
        chk("宽度误差 < 5cm", abs(o["w_cm"] - 45) < 5, f"得到 {o['w_cm']:.1f}cm")

    print("\n=== 5. A* 绕障 ===")
    g = Grid(half_cm=300, cell=5)
    for y in range(-290, 290, 5):        # 一堵横贯全场的墙, 只在 y≈40 留缺口
        if abs(y - 40) > 15:
            g.mark(0, y, OCC, 0)
    p = g.astar((-150, 0), (150, 0), 10.0)
    chk("找到路径", len(p) > 2, f"{len(p)} 个 waypoint")
    if p:
        # 把折线插值后, 找 x 穿过 0 的位置, 必须落在缺口(y≈40)里
        cross_y = None
        for i in range(len(p) - 1):
            (x0, y0), (x1, y1) = p[i], p[i + 1]
            if (x0 - 0) * (x1 - 0) <= 0 and abs(x1 - x0) > 1e-6:
                f = (0 - x0) / (x1 - x0)
                cross_y = y0 + (y1 - y0) * f
                break
        chk("从缺口绕过", cross_y is not None and abs(cross_y - 40) < 20,
            f"穿墙点 y={cross_y if cross_y is None else round(cross_y)}")

    print("\n" + ("全部通过" if ok else "有失败项") + "\n")
    return 0 if ok else 1


# ==================== 离线演示(合成房间, 不需要小车) ====================

class DemoRoom:
    """造一个带墙和箱子的房间, 用同一个相机模型生成检测框和超声读数。"""

    def __init__(self, seed=7):
        self.rng = np.random.RandomState(seed)
        self.walls = 200.0
        self.objs = [
            # (类别, x, y, 占地宽cm)
            ("box", 60, 90, 55),
            ("chair", -20, -110, 45),
            ("bottle", 120, -120, 12),
        ]
        self.person = [170.0, -40.0]
        self.pw = 45.0

    def _visible(self, px, py, car):
        """从车到目标点之间有没有被箱子挡住。"""
        cx, cy = car[0], car[1]
        d = math.hypot(px - cx, py - cy)
        for _, ox, oy, w in self.objs:
            r = w / 2.0
            # 点到线段距离
            t = max(0, min(1, ((ox - cx) * (px - cx) + (oy - cy) * (py - cy)) / max(1e-6, d * d)))
            qx, qy = cx + (px - cx) * t, cy + (py - cy) * t
            if math.hypot(ox - qx, oy - qy) < r * 0.85 and t < 0.95:
                return False
        return True

    def _box_of(self, cam, car, wx, wy, w_cm, name, conf):
        th = car[2]
        dx, dy = wx - car[0], wy - car[1]
        fwd = dx * math.cos(th) + dy * math.sin(th)
        lat = -dx * math.sin(th) + dy * math.cos(th)
        if fwd < 25:
            return None
        if abs(math.degrees(math.atan2(lat, fwd))) > HFOV_DEG / 2 - 3:
            return None
        a = cam.project(lat - w_cm / 2, fwd)
        b = cam.project(lat + w_cm / 2, fwd)
        if not a or not b:
            return None
        x1, y2 = min(a[0], b[0]), a[1]
        x2 = max(a[0], b[0])
        if x2 < 0 or x1 > FRAME_W:
            return None
        # 框顶按"人高/物体高"随便给, 地图只用底边
        h_px = abs(y2 - cam.project(lat, fwd)[1]) + 120
        return (name, conf, max(0, x1), max(0, y2 - h_px), min(FRAME_W, x2), y2)

    def sense(self, cam, car):
        th = car[2]
        boxes = []
        # 人
        if self._visible(self.person[0], self.person[1], car) and self.rng.rand() < 0.92:
            b = self._box_of(cam, car, self.person[0], self.person[1], self.pw, "person", 0.88)
            if b:
                boxes.append(b)
        for name, ox, oy, w in self.objs:
            if not self._visible(ox, oy, car):
                continue
            if self.rng.rand() < 0.85:
                b = self._box_of(cam, car, ox, oy, w, name, 0.7)
                if b:
                    boxes.append(b)
        # 超声: 正前方 ±7.5° 最近的箱子或墙
        best = None
        for ang_deg in (-7.5, 0, 7.5):
            a = th + math.radians(ang_deg)
            dx, dy = math.cos(a), math.sin(a)
            # 墙
            for lim, comp in ((self.walls, 1), (-self.walls, -1)):
                if comp * dx > 1e-9:
                    best = min(best or 1e9, (lim - car[0]) / dx)
                if comp * dy > 1e-9:
                    best = min(best or 1e9, (lim - car[1]) / dy)
            # 箱子(当圆柱)
            for _, ox, oy, w in self.objs:
                fx, fy = car[0] - ox, car[1] - oy
                bb = fx * dx + fy * dy
                cc = fx * fx + fy * fy - (w / 2) ** 2
                disc = bb * bb - cc
                if disc >= 0:
                    t = -bb - math.sqrt(disc)
                    if t > 5:
                        best = min(best or 1e9, t)
            # 人
            fx, fy = car[0] - self.person[0], car[1] - self.person[1]
            bb = fx * dx + fy * dy
            cc = fx * fx + fy * fy - 22 ** 2
            disc = bb * bb - cc
            if disc >= 0:
                t = -bb - math.sqrt(disc)
                if t > 5:
                    best = min(best or 1e9, t)
        if best is None or best > 250:
            us = -1.0
        else:
            us = best + (self.rng.rand() - 0.5) * 2.0
        return boxes, us


def demo(port=8901, camh=12.0, alpha=-8.0):
    mn = MapNav(camh=camh, alpha=alpha)
    room = DemoRoom()
    car = [-150.0, 0.0, 0.0]
    mn.pose.x, mn.pose.y, mn.pose.th = car
    serve(mn, port)
    print(f"演示地图: http://127.0.0.1:{port}/map.html  (Ctrl+C 退出)")
    dt = 0.2
    while True:
        boxes, us = room.sense(mn.cam, car)
        dets = boxes_to_objects(boxes, mn.cam, tuple(car))
        mn.update(dets, us)
        cmd = mn.next_cmd()
        mn.cmd = cmd
        # 用真实的运动学推进(不走 Pose.integrate, 演示里直接算)
        if cmd == "forward":
            car[0] += math.cos(car[2]) * 11.0 * dt
            car[1] += math.sin(car[2]) * 11.0 * dt
        elif cmd == "left":
            car[2] += math.radians(20.5) * dt
        elif cmd == "right":
            car[2] -= math.radians(20.5) * dt
        mn.pose.x, mn.pose.y, mn.pose.th = car
        d = math.hypot(room.person[0] - car[0], room.person[1] - car[1])
        if d < 55:
            print(f"[演示] 到达目标, 用时 {time.time() % 1000:.0f}")
            car[2] += 0.6                       # 转个方向继续演示
            mn.target = None
            mn.path = []
            for _ in range(15):
                dets = boxes_to_objects(room.sense(mn.cam, car)[0], mn.cam, tuple(car))
                mn.update(dets, -1)
                time.sleep(dt)
        time.sleep(dt)


# ==================== 视图服务 ====================

def serve(mn, port=8901, root=None):
    root = root or os.path.dirname(os.path.abspath(__file__))

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path.startswith("/state"):
                body = json.dumps(mn.snapshot()).encode()
                ct = "application/json"
            elif self.path in ("/", "/map.html"):
                with open(os.path.join(root, "map.html"), "rb") as f:
                    body = f.read()
                ct = "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ct)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


# ==================== 实车接入(占位, 下一步实现) ====================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="离线验证几何, 不连车")
    ap.add_argument("--demo", action="store_true", help="合成房间演示地图与规划, 不连车")
    ap.add_argument("--camh", type=float, default=12.0, help="相机镜头离地高度 cm")
    ap.add_argument("--alpha", type=float, default=-8.0, help="相机俯角, 负=俯视")
    ap.add_argument("--port", type=int, default=8901)
    args = ap.parse_args()

    if args.selftest:
        sys.exit(selftest())
    if args.demo:
        demo(args.port, args.camh, args.alpha)
        return

    mn = MapNav(camh=args.camh, alpha=args.alpha)
    serve(mn, args.port)
    print(f"地图页面: http://127.0.0.1:{args.port}/map.html")
    print("实车接入还没接上(下一步)。先用 --selftest 验证几何。")


if __name__ == "__main__":
    main()
