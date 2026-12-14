#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ESP32-S3 小车 · 寻人避障上位机

链路：
    电脑 --WiFi(热点 ESP32-S3-CAR, 无密码)--> 小车 192.168.4.1
      :81 /stream   MJPEG 取帧      -> YOLOv8n 检出 person
      :80 /status   超声波距离       -> 与框高估计融合
      :80 /forward /left /right /stop -> 差速底盘

状态机：
    SEARCH   -> 看不到人：持续左转扫场
    ALIGN    -> 有人但框偏离中心：朝人所在方向转
    APPROACH -> 已对准且距离 > 目标：前进
    ARRIVE   -> 到达目标距离：停住并继续对准（人退远 30cm 以上自动恢复）
    ESCAPE   -> 超声波 < DANGER_CM 或前进被板端拦截：先后退再右转绕开（最高优先级）

所有判定与自检结果写入 logs/seek_<时间>.log，无需人工盯屏幕。

用法：
    python seek_person.py --selftest               # 只跑逻辑自检（不连车）
    python seek_person.py --dry                    # 只识别不下发指令
    python seek_person.py                          # 实跑
    python seek_person.py --seconds 30 --no-show   # 后台跑 30 秒后自动退出
"""

import argparse
import json
import math
import os
import shutil
import socket
import threading
from collections import deque
import time
import urllib.request

import cv2
import numpy as np
import requests
from ultralytics import YOLO

# ==================== 现场标定区（只改这里） ====================
CAR_BASE = "http://192.168.4.1"
STREAM_URL = "http://192.168.4.1:81/stream"
FRAME_W, FRAME_H = 640, 480      # 固件是 VGA
HFOV_DEG = 65.0                  # OV2640 水平视场，可用 A4 纸法实测校准
PERSON_H_M = 1.70                # 假设身高，用于远距离估距
PERSON_W_M = 0.45                # 肩宽，用于近距离（<1.5m）估距，框高此时已溢出画面
DEADBAND_PX = 45                 # 进入对准的偏差门限
DEADBAND_EXIT_PX = 30            # 退出对准的偏差门限（回差，防边界抖动）
NEAR_CM = 50                     # 停住距离: 实测 48cm 可稳定停住并抬升云台
LIFT_CM = 60                     # 接近到此距离才抬升云台（远处保持低位宽视野）
DANGER_CM = 18                   # 软件后退阈值; 防撞主防线是固件 25cm 拦截
BRAKE_CM = 9                     # 发出 stop 到真正停住还会滑 6~7cm, 提前这么多收油
OBST_CM = 35                     # 超声低于此值、且画面里的人很小 -> 判定中间夹了障碍
LOST_S = 1.2                     # 丢人多久转搜索
HOLD_S = 0.35                    # 短暂丢帧保持上一动作的时长
TURN_SIGN = 1                    # 实测转向反了就改成 -1
PULSE_V = 36.0                   # 低速档直行实测速度(cm/s)，来自 --speedtest（36.9/34.6 两轮）

FX = FRAME_W / (2.0 * math.tan(math.radians(HFOV_DEG / 2.0)))


# ==================== 日志 ====================
class Log:
    def __init__(self, path):
        self.path = path
        self.latest = os.path.join(os.path.dirname(path), "latest.log")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "w", encoding="utf-8")
        self.t0 = time.time()

    def _w(self, tag, msg):
        line = f"{time.strftime('%H:%M:%S')}.{int((time.time() % 1) * 1000):03d} [{tag}] {msg}"
        self.f.write(line + "\n")
        self.f.flush()
        print(line, flush=True)

    def info(self, msg):
        self._w("INFO", msg)

    def stat(self, msg):
        self._w("STAT", msg)

    def warn(self, msg):
        self._w("WARN", msg)

    def ok(self, msg):
        self._w("PASS", msg)

    def bad(self, msg):
        self._w("FAIL", msg)

    def close(self):
        self.f.close()
        # 同时留一份 latest.log，断网回来后可直接定位本次结果
        try:
            shutil.copyfile(self.path, self.latest)
        except Exception:
            pass


# ==================== 决策大脑（纯逻辑，可离线自检） ====================
class Brain:
    def __init__(self, target=NEAR_CM):
        self.target = target
        self.state = "SEARCH"
        self.last_seen = -1e9      # 从未见过人 -> 立刻进入搜索, 不空等 LOST_S
        self.arrive = False
        self.esc_phase = 0          # 0=无 1=后退 2=右转
        self.esc_cmd = "stop"
        self.esc_until = 0.0
        self.last_cmd = "stop"
        self.near_n = 0             # 连续落在危险距离内的帧数（超声毛刺消抖）
        self.off_n = 0              # 连续超出对准死区的帧数（抑制左右摆）
        self.close_n = 0            # 连续"够近"的帧数（防超声低值造成急刹）
        self.search_phase = 0       # 搜索: 0=左转扫视 1=前进换位
        self.search_until = 0.0     # 当前搜索阶段结束时刻
        self.esc_n = 0              # 4 秒内连续绕行次数: 越多说明还卡在同一障碍上, 转角要加大
        self.last_esc = 0.0

    def force_escape(self, now, phase=2, dur=0.6):
        # 短时间内反复触发说明只是原地蹭, 每次多转 0.35s, 最多 1.6s
        if now - self.last_esc < 4.0:
            self.esc_n += 1
        else:
            self.esc_n = 1
        self.last_esc = now
        dur = min(1.6, 0.6 + 0.35 * (self.esc_n - 1))
        self.esc_phase, self.esc_cmd, self.esc_until = phase, "right", now + dur

    def step(self, now, seen, err, dist, us_cm, blocked=False, obstruct=False, us_near=None):
        """喂一帧观测，返回 (cmd, state)"""
        if us_near is None:
            us_near = us_cm
        # 逃生阶段推进：后退 0.4s -> 右转 0.6s -> 解除
        if self.esc_phase and now >= self.esc_until:
            if self.esc_phase == 1:
                self.esc_phase, self.esc_cmd, self.esc_until = 2, "right", now + 0.6
            else:
                self.esc_phase = 0
        if 0.0 < us_near < DANGER_CM:
            self.near_n += 1
        else:
            self.near_n = 0
        if self.esc_phase == 0 and self.near_n >= 2:   # 连续2帧才后退，单帧毛刺不理会
            self.esc_phase, self.esc_cmd, self.esc_until = 1, "backward", now + 0.4
        if (blocked or obstruct) and self.esc_phase == 0:
            self.force_escape(now)

        near = 0.0 < us_near < NEAR_CM + 40      # 90cm 内算近距

        if self.esc_phase:
            cmd, state = self.esc_cmd, "ESCAPE"
        elif not seen:
            lost = now - self.last_seen
            if lost < HOLD_S:
                state, cmd = self.state, self.last_cmd    # 短暂丢帧: 保持原动作(检测时有时无, 否则走走停停)
            elif self.state == "ALIGN" and self.last_cmd in ("left", "right"):
                state, cmd = "ALIGN", self.last_cmd       # 转向中丢帧: 继续朝同方向扫，别反向
            elif self.arrive and lost < 3.0:
                state, cmd = "ARRIVE", "stop"             # 已到位: 停住等
            elif 0.0 < us_near < 35.0:
                state, cmd = "ARRIVE", "stop"             # 贴脸丢目标: 绝不转圈
            else:
                self.arrive = False                        # 人已走开: 取消到位状态, 重新去找
                # 转一圈没找到就往前挪一点: 左转 5s -> 前进 0.45s(实测约 16cm) 循环
                if self.search_until == 0.0:
                    self.search_until = now + 5.0
                elif now >= self.search_until:
                    self.search_phase = 1 - self.search_phase
                    self.search_until = now + (5.0 if self.search_phase == 0 else 0.45)
                state = "SEARCH"
                cmd = "left" if self.search_phase == 0 else "forward"
        else:
            self.last_seen = now
            self.search_phase = 0                     # 重新看到人, 搜索节奏清零
            self.search_until = 0.0
            if dist <= self.target:
                self.close_n += 1
            else:
                self.close_n = 0
            if self.close_n >= 2:                 # 连续2帧都够近才算到达, 防止一次低值就急刹
                self.arrive = True
            elif dist > self.target + 40:
                self.arrive = False

            # 回差死区: 偏到 45px 才转, 回到 30px 内才恢复直行
            band = DEADBAND_EXIT_PX if self.state == "ALIGN" else DEADBAND_PX
            # 抖动抑制: 偏差要连续 2 帧都超门限才转, 且近距只在大偏差时才修正,
            # 否则左右轮转速差会让车画"之"字
            self.off_n = self.off_n + 1 if abs(err) > band else 0
            # 实测(23:12): err=-187 发 right 后 err 变 -213，说明 right 确实向右转，映射本来是对的
            turn = "left" if err * TURN_SIGN < 0 else "right"
            if self.arrive:
                # 到位后不再前进, 允许原地转向把人对正(差速原地转不改变车心位置)
                if abs(err) > DEADBAND_PX and self.off_n >= 2:
                    state, cmd = "ARRIVE", turn
                else:
                    state, cmd = "ARRIVE", "stop"
            elif abs(err) > band and self.off_n >= 2 and (dist > 110 or abs(err) > 90):
                state, cmd = "ALIGN", turn
            else:
                state, cmd = "APPROACH", "forward"

        self.state = state
        self.last_cmd = cmd
        return cmd, state


# ==================== 车辆链路 ====================
class CarLink:
    """HTTP 控制 + 后台轮询 /status，避免主循环被网络阻塞"""

    def __init__(self, base):
        self.base = base.rstrip("/")
        self.sess_cmd = requests.Session()
        self.sess_poll = requests.Session()
        self.cmd = "stop"
        self.sent_at = 0.0
        self.blocked = False
        self.dist_cm = -1.0
        self.alert = False
        self.online = False
        self.errors = 0
        self.sent_count = 0
        self._alive = True
        threading.Thread(target=self._poll, daemon=True).start()

    def get(self, path, timeout=0.8):
        try:
            r = self.sess_cmd.get(f"{self.base}/{path}", timeout=timeout)
            self.online = True
            return r.text
        except Exception:
            self.online = False
            self.errors += 1
            return ""

    def _poll(self):
        while self._alive:
            try:
                r = self.sess_poll.get(f"{self.base}/status", timeout=1.0)
                j = r.json()
                self.dist_cm = float(j.get("dist", -1))
                self.alert = bool(j.get("alert", 0))
                self.online = True
            except Exception:
                self.online = False
            time.sleep(0.15)

    def drive(self, cmd, heartbeat=0.8):
        """只在指令变化或心跳超时时下发；返回板端是否回 BLOCKED
        心跳从 250ms 放宽到 800ms: 指令请求太密会和 MJPEG 抢同一个 WiFi,
        实测每轮都有 14~21 次链路异常、画面直接卡死(板端看门狗 2s, 800ms 仍安全)"""
        now = time.time()
        if cmd != self.cmd or now - self.sent_at >= heartbeat:
            self.blocked = self.get(cmd).strip() == "BLOCKED"
            self.cmd = cmd
            self.sent_at = now
            self.sent_count += 1
        return self.blocked

    def drive_arc(self, s, heartbeat=0.35):
        """差速弧线前进: s=-100..100(正=向右弯)，避免原地打转造成的左右摆"""
        now = time.time()
        cmd = f"arc{int(s)}"
        if cmd != self.cmd or now - self.sent_at >= heartbeat:
            ok = False
            try:
                r = self.sess_cmd.get(f"{self.base}/arc?s={int(s)}", timeout=0.8)
                ok = r.status_code == 200
                self.blocked = r.text.strip() == "BLOCKED"
                self.online = True
            except Exception:
                self.online = False
                self.errors += 1
            self.cmd, self.sent_at = cmd, now
            self.sent_count += 1
            if not ok:
                self.errors += 1
                return self.drive("forward")   # 固件没有 /arc 时退回直行，不至于不走
        return self.blocked

    def heartbeat(self, gap=0.8):
        """没有新帧时也要定期重发当前指令: 板端 2s 看门狗收不到指令会刹车,
        帧率低到 1~2fps 时指令间隔逼近 2s -> 走走停停(一顿一顿)"""
        now = time.time()
        if now - self.sent_at >= gap:
            self.get(self.cmd)
            self.sent_at = now

    def close(self):
        self._alive = False


class MjpegReader(threading.Thread):
    """直接解析 MJPEG 字节流，永远只保留最新一帧（无缓冲延迟）"""

    def __init__(self, url, timeout=3.0):
        super().__init__(daemon=True)
        self.url = url
        self.timeout = timeout
        self._lock = threading.Lock()
        self._frame = None
        self._resp = None
        self._stamp = 0.0
        self._alive = True
        self.frames = 0
        self.connected = False

    def run(self):
        while self._alive:
            try:
                req = urllib.request.Request(self.url, headers={"User-Agent": "seek-person"})
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    self.connected = True
                    self._resp = resp          # stop() 要用它强关 TCP, 否则旧连接会一直占着 :81
                    buf = b""
                    while self._alive:
                        chunk = resp.read(8192)
                        if not chunk:
                            break
                        buf += chunk
                        while True:
                            a = buf.find(b"\xff\xd8")
                            if a < 0:
                                buf = buf[-2:]
                                break
                            b = buf.find(b"\xff\xd9", a + 2)
                            if b < 0:
                                buf = buf[a:]
                                break
                            # 丢包会把一帧截断，下一帧的 SOI 混进来：FFD9 属于后一帧，
                            # 直接解码会得到画面错位/竖条（实测撕裂的主因）-> 丢弃残帧
                            n = buf.find(b"\xff\xd8", a + 2)
                            if 0 <= n < b:
                                buf = buf[n:]
                                continue
                            jpg = buf[a:b + 2]
                            buf = buf[b + 2:]
                            img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                            if img is not None:
                                with self._lock:
                                    self._frame = img
                                    self._stamp = time.time()
                                    self.frames += 1
                        if len(buf) > 4 * 1024 * 1024:
                            buf = b""
            except Exception:
                self.connected = False
                if self._alive:
                    time.sleep(0.5)

    def stop(self):
        self._alive = False
        # 必须真的关掉底层 socket: 板端 streamServer 一次只服务一个客户端,
        # 旧连接不断开, 重连会一直被晾着(实测重连后 8 秒无数据直接退出)
        try:
            if self._resp is not None:
                self._resp.close()
        except Exception:
            pass

    def read(self):
        with self._lock:
            if self._frame is None:
                return None, 0.0
            return self._frame.copy(), self._stamp

    def close(self):
        self._alive = False


def select_person(res, prev=None):
    """选人：优先沿用上一帧的目标（粘性），目标消失才按面积最大重新选。
    否则画面里出现第二个人/边缘误检时，会逐帧换目标，导致转向指令来回抖。"""
    cands = []
    for b in res.boxes:
        x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
        cands.append(((x1, y1, x2, y2), (x2 - x1) * (y2 - y1)))
    if not cands:
        return None
    if prev is not None:
        px, py = (prev[0] + prev[2]) / 2.0, (prev[1] + prev[3]) / 2.0
        ph = max(1.0, prev[3] - prev[1])
        best, best_d = None, 1e9
        for bx, _ in cands:
            cx, cy = (bx[0] + bx[2]) / 2.0, (bx[1] + bx[3]) / 2.0
            d = math.hypot(cx - px, cy - py)
            if d < 0.75 * ph and d < best_d:
                best, best_d = bx, d
        if best is not None:
            return best
    return max(cands, key=lambda t: t[1])[0]


def draw_hud(frame, state, box, err, dist, fps, cmd):
    img = frame.copy()
    if box is not None:
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 120), 2)
    mid = FRAME_W // 2
    cv2.line(img, (mid, 0), (mid, FRAME_H), (150, 150, 150), 1)
    for x in (mid - DEADBAND_PX, mid + DEADBAND_PX):
        cv2.line(img, (x, 0), (x, FRAME_H), (80, 80, 80), 1)
    cv2.putText(img, f"{state}  cmd={cmd}", (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 120), 2)
    cv2.putText(img, f"err={err:+5.0f}px  d={dist:4.0f}cm  {fps:4.1f}fps", (8, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1)
    return img


# ==================== 逻辑自检（不连车） ====================
def run_selftest(log):
    cases = []

    def check(name, got, want_state, want_cmd):
        ok = got == (want_cmd, want_state)
        cases.append((ok, name, want_state, want_cmd, got))
        return ok

    b = Brain()
    check("无人 -> 搜索", b.step(0.0, False, 0, 999, -1), "SEARCH", "left")

    b = Brain()
    b.step(0.0, True, -120, 200, -1)
    check("人在左 -> 左转", b.step(0.1, True, -120, 200, -1), "ALIGN", "left")

    b = Brain()
    b.step(0.0, True, 120, 200, -1)
    check("人在右 -> 右转", b.step(0.1, True, 120, 200, -1), "ALIGN", "right")

    b = Brain()
    check("居中且远 -> 前进", b.step(0.0, True, 30, 200, -1), "APPROACH", "forward")

    b = Brain()
    b.step(0.0, True, 0, 48, -1)
    check("到达 50cm -> 停住", b.step(0.2, True, 0, 48, -1), "ARRIVE", "stop")
    check("人退到 160cm -> 重新接近", b.step(0.4, True, 0, 160, -1), "APPROACH", "forward")

    b = Brain()
    b.step(0.0, True, 0, 200, -1)
    check("丢人 1.5s -> 搜索", b.step(1.5, False, 0, 999, -1), "SEARCH", "left")

    b = Brain()
    b.step(0.0, True, 0, 200, -1)
    check("漏检 0.1s -> 保持前进", b.step(0.1, False, 0, 999, -1), "APPROACH", "forward")

    b = Brain()
    b.step(0.0, True, 50, 200, -1)
    check("偏差 50px -> 对准", b.step(0.05, True, 50, 200, -1), "ALIGN", "right")
    check("回差: 40px 仍保持对准", b.step(0.10, True, 40, 200, -1), "ALIGN", "right")
    check("回差: 20px 恢复前进", b.step(0.15, True, 20, 200, -1), "APPROACH", "forward")

    b = Brain()
    b.step(0.0, True, 0, 40, 40.0)
    check("到位 40cm -> 停住", b.step(0.05, True, 0, 40, 40.0), "ARRIVE", "stop")
    b.step(0.08, True, 120, 45, 45.0)
    check("到位后偏 120px -> 原地转正", b.step(0.10, True, 120, 45, 45.0), "ARRIVE", "right")
    check("转正后 -> 停住", b.step(0.2, True, 0, 45, 45.0), "ARRIVE", "stop")
    check("近距丢目标 -> 原地等", b.step(0.3, False, 0, 999, 45.0), "ARRIVE", "stop")

    b = Brain()
    check("超声 15cm 单帧 -> 不误刹", b.step(0.0, True, 0, 300, 15.0), "APPROACH", "forward")
    check("超声 15cm 连续2帧 -> 后退", b.step(0.05, True, 0, 300, 15.0), "ESCAPE", "backward")
    check("后退 0.4s 后 -> 右转", b.step(0.50, True, 0, 300, 15.0), "ESCAPE", "right")
    check("绕开后 -> 恢复接近", b.step(1.20, True, 0, 300, 300.0), "APPROACH", "forward")

    b = Brain()
    b.step(0.0, True, 0, 300, -1)
    check("前进被板端拦截 -> 右转", b.step(0.1, True, 0, 300, -1, blocked=True), "ESCAPE", "right")

    # 障碍夹在人和车之间：超声 30cm 但人按框高估算在 200cm -> 绕行，且距离不能当成人
    b = Brain()
    check("障碍夹在中间 -> 绕行", b.step(0.0, True, 0, 200, 30.0, obstruct=True), "ESCAPE", "right")

    # 目标粘性：同帧出现边缘误检时不能换目标（实跑中 err 在 +2 / +218 之间逐帧跳）
    class _B:
        def __init__(self, xy):
            self.xyxy = [list(xy)]

    class _R:
        def __init__(self, *xy):
            self.boxes = [_B(b) for b in xy]

    prev = (250.0, 150.0, 390.0, 450.0)
    got = select_person(_R((260, 150, 400, 460), (480, 120, 620, 300)), prev)
    ok = got == (260.0, 150.0, 400.0, 460.0)
    cases.append((ok, "同帧两人 -> 粘住原目标", "中央", "中央",
                  "中央" if ok else "跳到右侧"))
    got = select_person(_R((480, 120, 620, 300)), prev)
    ok = got == (480.0, 120.0, 620.0, 300.0)
    cases.append((ok, "原目标消失 -> 换到另一人", "右侧", "右侧",
                  "右侧" if ok else "未切换"))

    passed = sum(1 for c in cases if c[0])
    log.info(f"逻辑自检: {passed}/{len(cases)} 项通过")
    for ok, name, want_s, want_c, got in cases:
        shown = got if isinstance(got, str) else f"{got[1]}/{got[0]}"
        (log.ok if ok else log.bad)(f"{name}: 期望 {want_s}/{want_c}, 实际 {shown}")
    return passed == len(cases)


# ==================== 上电自检（连车） ====================
def probe(car, log, lift_s=0.0):
    ok = True
    txt = car.get("status")
    if not txt:
        log.bad("板端 /status 无响应（电脑是否连到热点 ESP32-S3-CAR？）")
        return False
    try:
        j = json.loads(txt)
        log.ok(f"/status 正常: dist={j.get('dist')} avoid={j.get('avoid')} alert={j.get('alert')}")
        if "dist" not in j:
            log.bad("/status 缺少 dist 字段（固件版本不对）")
            ok = False
    except Exception as e:
        log.bad(f"/status 解析失败: {e} raw={txt[:80]}")
        ok = False

    r = car.get("guard?cm=25")
    if r.strip().startswith("25"):
        log.ok(f"/guard 生效: 前向拦截 {r.strip()}cm")
    else:
        log.bad(f"/guard 无响应（固件未打补丁？返回: {r[:40]}）")
        ok = False

    r = car.get("watchdog?ms=2000")
    if r.strip() == "2000":
        log.ok("/watchdog 生效: 2000ms")
    else:
        log.bad(f"/watchdog 无响应（返回: {r[:40]}）")
        ok = False

    car.get("avoidon")
    car.get("slowon")
    car.get("stop")
    log.info("已设: 板端视觉避障开启(TinyML+边缘) / 低速档 / 停车")
    pwm = car.get("slowpwm")
    if pwm and "/" in pwm:
        log.info(f"低速档 PWM: {pwm.strip()}（可在线改: /slowpwm?l=115&r=112）")

    # 云台升到高位: 直流电机无位置反馈，靠定时上升 + 停
    if lift_s > 0:
        car.get("ytup")
        time.sleep(lift_s)
        car.get("ytstop")
        log.info(f"云台已上升 {lift_s:.1f}s（目视确认是否到顶; 到顶还在嗡鸣就减小 --lift）")
    return ok


def acquire_single_instance(log):
    """单实例锁：上一进程卡死会一直占着 :81 视频流，导致新进程只能看到「无数据」"""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", 49999))
        s.listen(1)
        return s
    except OSError:
        log.bad("已有一个 seek_person 在运行（它可能卡住并占着视频流），请先结束它再启动")
        return None


def speed_test(car, log, rounds=3, dur=0.8):
    """用超声波前后差值 / 时间 反推直行速度，用来标定点动步长与心跳间隔"""
    def read_us(n=8):
        vals = []
        for _ in range(n):
            d = car.dist_cm
            if 0 < d < 300:
                vals.append(d)
            time.sleep(0.06)
        return sum(vals) / len(vals) if vals else -1.0

    log.info(f"速度标定：每轮直行 {dur}s，请让车正前方 1 米以上处处是空旷/人站定")
    vs = []
    for i in range(rounds):
        d0 = read_us()
        if d0 < 0:
            log.warn("超声没有读数，跳过本轮")
            continue
        if d0 < 60:
            log.warn(f"起始只有 {d0:.0f}cm，太近，先把车退到 1 米外")
            break
        car.get("forward")
        time.sleep(dur)
        car.get("stop")
        time.sleep(0.6)
        d1 = read_us()
        if d1 < 0:
            log.warn("停车后读不到距离，跳过本轮")
            continue
        v = (d0 - d1) / dur
        vs.append(v)
        log.stat(f"第 {i+1} 轮: {d0:.1f} -> {d1:.1f}cm  速度 {v:.1f} cm/s")
        time.sleep(0.8)
    if vs:
        log.ok(f"低速档直行速度均值 {sum(vs)/len(vs):.1f} cm/s（单次点动 0.1s ≈ {sum(vs)/len(vs)*0.1:.1f}cm）")
    return vs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--car", default=CAR_BASE)
    ap.add_argument("--stream", default=STREAM_URL)
    ap.add_argument("--model", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolov8n.pt"))
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--conf", type=float, default=0.28)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--target", type=float, default=NEAR_CM)
    ap.add_argument("--seconds", type=float, default=0, help="运行 N 秒后自动退出")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--wait", action="store_true", help="等小车热点上线后自动开始")
    ap.add_argument("--snap", action="store_true", help="运行中把带标注的画面存到 logs/frames/")
    ap.add_argument("--lift", type=float, default=0.0, help="启动时把云台上升 N 秒(0=不动)")
    ap.add_argument("--dry", action="store_true", help="只识别，不发运动指令")
    ap.add_argument("--selftest", action="store_true", help="只跑逻辑自检，不连车")
    ap.add_argument("--speedtest", action="store_true", help="实测直行速度(低速档)，用于标定点动步长")
    args = ap.parse_args()

    logdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    log = Log(os.path.join(logdir, time.strftime("seek_%Y%m%d_%H%M%S.log")))
    log.info(f"日志: {log.path}")
    log.info(f"参数: imgsz={args.imgsz} conf={args.conf} target={args.target}cm "
             f"dry={args.dry} show={not args.no_show}")

    if args.selftest:
        ok = run_selftest(log)
        log.info("自检结束: " + ("全部通过" if ok else "存在失败项"))
        log.close()
        return 0 if ok else 1

    guard = acquire_single_instance(log)
    if guard is None:
        log.close()
        return 1

    brain = Brain(args.target)

    # 连着小车热点时没有外网，模型必须提前落盘，否则 ultralytics 会去 GitHub 下载并卡死
    if not os.path.exists(args.model):
        log.bad(f"本地缺少权重 {args.model}；热点下无法下载，请先在联网环境放好")
        log.close()
        return 1

    print("[1/3] 加载模型 ...")
    model = YOLO(args.model)
    print("[2/3] 连接视频流 ...")
    reader = MjpegReader(args.stream)
    reader.start()
    if args.wait:
        log.info("等待小车热点 192.168.4.1 上线...（切到 ESP32-S3-CAR 后自动开始，无需按键）")
        while True:
            s = socket.socket()
            s.settimeout(1.0)
            try:
                s.connect(("192.168.4.1", 80))
                s.close()
                break
            except OSError:
                s.close()
                time.sleep(1.0)
        time.sleep(1.5)
        log.info("已连上小车，开始")

    car = CarLink(args.car)

    if not args.dry:
        if not probe(car, log, lift_s=0.0 if args.dry else args.lift):
            log.warn("上电自检未全通过，仍继续运行，请按 FAIL 行排查")
    if args.speedtest:
        speed_test(car, log)
        log.info("速度标定结束")
        car.close()
        log.close()
        return

    print("[3/3] 开始寻人（q 退出，空格暂停）")

    if not args.no_show:
        cv2.namedWindow("seek_person", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("seek_person", 640, 480)
        cv2.waitKey(1)

    started = time.time()
    frames, dets, infer_ms = 0, 0, []
    last_ts = 0.0
    last_frame_ts = 0.0
    fps = 0.0
    t_log = 0.0
    last_state = None
    box, err, dist = None, 0.0, 999.0
    last_box = None
    stream_warn = 0
    last_obstruct = False
    last_cmd = "stop"
    last_switch = 0.0
    us_hist = deque(maxlen=9)          # 存 (采集时刻, 读数)，按时间窗而非帧数
    lifted = args.lift > 0
    miss_n = 0
    move_since = 0.0         # 本轮"开始移动"的时刻, 0=当前停着
    if not args.dry and args.lift <= 0:
        # 上次运行可能把云台留在高位，启动时先复位到低位
        car.get("ytdown")
        time.sleep(1.5)
        car.get("ytstop")
        log.info("云台复位到低位（起步用宽视野找人）")
    last_dist = 0.0
    run_until = 0.0          # 近似匀速段的"走到几点停"预算, 到期立即刹车
    t_reconn = 0.0           # 上次重连视频流的时刻
    obst_n = 0               # 连续判定"中间夹障碍"的帧数
    ready_n = 0              # 连续"新鲜帧"计数(预热/卡顿时不驱动电机)
    block_n = 0
    err_hist = deque(maxlen=3)
    frame_sized = False
    snap_n = 0
    snap_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "frames")
    stream_dead_at = 0.0

    try:
        while True:
            if args.seconds and time.time() - started > args.seconds:
                log.info(f"到达 --seconds {args.seconds}s，自动退出")
                break

            frame, ts = reader.read()
            now = time.time()

            # 时间预算到点就刹车: 不看有没有新帧, 帧率再低也不会冲过头
            if run_until and now >= run_until:
                car.get("stop")
                car.cmd, car.sent_at = "stop", time.time()
                run_until = 0.0

            # 帧长时间不更新 = 视频流卡住(不是断开): 必须停车+告警,
            # 否则主循环会一直拿到同一帧而"静默空转"(实测卡过 55 秒, 日志一行没有)
            # 阈值 1s: 36cm/s 下 1 秒前的画面已经差 36cm, 拿老数据开车必然冲过头
            if frame is not None and ts and (now - ts) > 1.0:
                car.drive("stop")
                if stream_dead_at == 0.0:
                    stream_dead_at = now
                elif now - stream_dead_at > 25.0:
                    log.warn("视频流卡住超过 25s，自动退出（车已由看门狗刹停）")
                    break
                elif now - stream_dead_at > 3.0 and (now - t_reconn) > 3.0:
                    # 卡住不等于断开: 重连比退出划算(实测每轮 60s 左右流会死一次)
                    t_reconn = now
                    log.warn(f"画面 {now - ts:.1f}s 无新帧，重连视频流")
                    reader.stop()
                    time.sleep(0.3)
                    reader = MjpegReader(args.stream)
                    reader.start()
                    stream_dead_at = now
                    last_ts = 0.0
                if now - t_log > 2.0:
                    t_log = now
                    log.warn(f"画面已 {now - ts:.1f}s 没有更新，已停车")
                continue

            # 没有新帧就小睡: 否则主循环会满速空转抢 CPU, 把 YOLO 推理拖慢(实测 50ms -> 205ms)
            if frame is not None and ts == last_ts:
                car.heartbeat()
                time.sleep(0.005)
                continue

            # 视频流彻底中断就退出，别让进程挂着占住 :81
            if frame is None:
                if stream_dead_at == 0.0:
                    stream_dead_at = now
                elif now - stream_dead_at > 8.0:
                    log.warn("视频流中断超过 8s，自动退出（车已由看门狗刹停）")
                    break
            else:
                stream_dead_at = 0.0

            if frame is not None and ts != last_ts:
                last_ts = ts
                if frame.shape[1] != FRAME_W or frame.shape[0] != FRAME_H:
                    frame = cv2.resize(frame, (FRAME_W, FRAME_H))

                lum = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())

                t0 = time.time()
                res = model.predict(frame, imgsz=args.imgsz, conf=args.conf,
                                    classes=[0], verbose=False, device=args.device)[0]
                dt = (time.time() - t0) * 1000.0
                infer_ms.append(dt)
                frames += 1
                now = time.time()
                # 真实帧率按帧到达间隔算；infer 只代表单帧推理耗时
                if last_frame_ts:
                    fps = 0.85 * fps + 0.15 * (1.0 / max(1e-3, ts - last_frame_ts))
                last_frame_ts = ts

                # 超声滤波：地面/鞋尖的回波总比人近，会把人距拉小
                #   距离取 25 分位(偏近的一侧)：人站在墙边时，波束一部分打人、一部分打墙，
                #   回波一半偏近(人)一半偏远(墙)；取 75 分位会被墙拉远 -> 车以为还远继续冲
                #   安全仍取最小值（宁可误判近）
                raw_us = car.dist_cm
                # <5cm 是探头自反射/串扰的幻影回波(HC-SR04 最近有效距离约3cm)，直接丢弃，
                # 否则 min 会长期停在 2~3cm，让安全判断永远认为"贴脸"，陷入无限 ESCAPE
                if 5.0 < raw_us < 400.0:
                    us_hist.append((now, raw_us))
                    # 窗口按时间算(0.7s), 不按帧数: 帧率掉到 1.5fps 时"最近7帧"其实是 4.6 秒前的
                    # 老数据, P25 会滞后十几厘米, 车以为还远继续冲(实测目标50 停到 30)
                    while us_hist and now - us_hist[0][0] > 0.7:
                        us_hist.popleft()
                    vals = sorted(v for _, v in us_hist)
                    us_m = vals[len(vals) // 4]
                    us_near = vals[0]
                else:
                    us_hist.clear()
                    # <5cm 是幻影回波, 必须当成"无效"而不是"贴脸 2cm": 否则瞬间触发 ESCAPE 后退
                    us_m = us_near = -1.0 if 0.0 < raw_us < 5.0 else raw_us
                # 物理约束：车在前进，距离不会一帧暴涨。地面回波会瞬间把距离拉远，
                # 从而把 ARRIVE 闪成 APPROACH（"一顿一顿"的主因），这里做上升限幅
                if last_dist > 0 and us_m > last_dist + 15.0:
                    us_m = last_dist + 15.0
                if us_m > 0:
                    last_dist = us_m

                fh, fw = frame.shape[:2]
                if fw != FRAME_W or fh != FRAME_H:
                    globals()["FRAME_W"], globals()["FRAME_H"] = fw, fh
                    globals()["FX"] = fw / (2.0 * math.tan(math.radians(HFOV_DEG / 2.0)))
                    log.info(f"视频流分辨率变为 {fw}x{fh}（已重新校准焦距与中心）")

                box = select_person(res, last_box)
                if box is not None:
                    last_box = box
                    miss_n = 0
                else:
                    miss_n += 1
                err, dist, obstruct = 0.0, 999.0, False
                if box is not None:
                    dets += 1
                    x1, y1, x2, y2 = box
                    err = (x1 + x2) / 2.0 - FRAME_W / 2.0
                    err_hist.append(err)
                    err = sorted(err_hist)[len(err_hist) // 2]
                    h_px = max(1.0, y2 - y1)
                    w_px = max(1.0, x2 - x1)
                    # 障碍判定：用"同一个人"的宽度和超声距离互校。50cm 处人宽应占大半个画面
                    # (FX*45/50 ≈ 226px)，若只有 75px，说明人在 1.5m 外，超声量到的 40cm 是
                    # 夹在中间的箱子/椅子。这个判据只比"两者差多少"，不依赖绝对标定。
                    # 不能用框高: 人一近框高就溢出画面被裁掉，估距反而虚高(老 bug)
                    d_vis = FX * PERSON_W_M * 100.0 / w_px
                    mismatch = 0.0 < us_m < 60.0 and (d_vis - us_m) > 40.0
                    # 板端 TinyML/边缘视觉也报了障碍, 且超声很近 -> 认定为障碍
                    board_says = bool(car.alert) and 0.0 < us_m < 60.0
                    if brain.state != "ARRIVE" and (mismatch or board_says):
                        obstruct = True
                        dist = d_vis if mismatch else us_m
                    # 近距(<=150cm)用框宽估距: 框高会溢出画面(0.5m 处人高 400px > 画面 240px)，
                    # 但宽度全程线性; 超声在 50-60cm 附近有地面回波混淆，近距改用视觉
                    # 只用超声: 视觉框宽受姿态/遮挡影响，实测与超声差 90cm，导致距离忽远忽近
                    if not mismatch:
                        if 0.0 < us_m < 250.0:
                            dist = us_m
                        elif y2 > FRAME_H * 0.92:
                            dist = FX * PERSON_H_M * 100.0 / h_px
                        elif h_px > FRAME_H * 0.80:
                            dist = 35.0
                        else:
                            dist = 999.0
                else:
                    err_hist.clear()

                # 云台: 只在"已经停住且离人很近"时抬升, 其余时间一律低位, 保证前进时能看清前方道路
                moving = brain.state in ("APPROACH", "ALIGN", "SEARCH", "ESCAPE")
                if moving:
                    if move_since == 0.0:
                        move_since = now
                else:
                    move_since = 0.0

                if (not lifted) and (not args.dry) and box is not None and 0 < dist < LIFT_CM \
                        and brain.state == "ARRIVE":
                    car.get("ytup")
                    time.sleep(0.8)
                    car.get("ytstop")
                    lifted = True
                    log.info(f"已停住且 {dist:.0f}cm -> 云台抬升 0.8s（保持人在画面内）")
                elif (not args.dry) and lifted and (move_since and now - move_since > 1.0):
                    # 重新开始移动超过 1 秒 -> 立刻降回低位, 让摄像头看路
                    car.get("ytdown")
                    time.sleep(0.8)
                    car.get("ytstop")
                    lifted = False
                    log.info("开始移动 -> 云台降回低位（看清前方道路）")

                # 障碍判定要连续 2 帧: 单帧超声低值 + 框被裁切会误触, 一触就绕行会让车乱扭
                obst_n = obst_n + 1 if obstruct else 0
                cmd, state = brain.step(now, box is not None, err, dist, us_m,
                                        obstruct=(obst_n >= 2), us_near=us_near)

                # 低帧率抑制抖动：除安全状态外，状态切换至少驻留 0.35s，防止左/右/前逐帧翻
                if (state != last_state and last_state is not None and now - last_switch < 0.35
                        and state not in ("ESCAPE", "ARRIVE") and last_state not in ("ESCAPE", "ARRIVE")):
                    state, cmd = last_state, last_cmd
                if obstruct and not last_obstruct:
                    log.warn(f"障碍夹在人和车之间（超声 {us_m:.0f}cm，画面里人很小）-> 绕行")
                last_obstruct = obstruct
                last_cmd = cmd
                if state != last_state:
                    last_switch = now
                    log.info(f"状态 {last_state} -> {state}  (err={err:+.0f}px d={dist:.0f}cm "
                             f"us={us_m:.1f}cm) -> {cmd}")
                    last_state = state

                # 起步时模型预热会有 3~4 秒一帧的烂帧, 拿它去开车就会"动一下停一下"。
                # 必须连续 2 帧都是新鲜的(0.5s 内)才允许下发运动指令
                ready_n = ready_n + 1 if (now - ts) < 0.5 else 0

                if ready_n < 2:
                    car.drive("stop")
                elif not args.dry:
                    if cmd in ("left", "right") and box is not None:
                        # 原地转向按偏差给一次短脉冲后停车: 连续发 left/right 会转过头
                        # (实测 0.4s 约转 11°, 直接把 +98px 转成 -92px), 于是左右来回摆
                        # 延迟补偿: 停车指令也要走一趟 WiFi, 实际会多转一个往返时间, 先扣掉
                        dur = min(0.25, max(0.06, abs(err) / 400.0))
                        t0 = time.time()
                        car.get(cmd)
                        dur -= (time.time() - t0)
                        time.sleep(max(0.04, dur))
                        car.get("stop")
                        car.cmd, car.sent_at = "stop", time.time()
                        blocked = False
                        run_until = 0.0
                        # 差速原地转不是纯转动: 转一下车会往前蹭几厘米, 到位后反复对
                        # 齐就会越蹭越近(实测 50 -> 30)。转完按实测距离后退补回来
                        if state == "ARRIVE" and 0 < car.dist_cm < NEAR_CM - 4:
                            back = min(0.45, (NEAR_CM - car.dist_cm) / PULSE_V * 0.7)
                            car.get("backward")
                            time.sleep(max(0.05, back))
                            car.get("stop")
                            car.cmd, car.sent_at = "stop", time.time()
                    # 小偏差不再原地打转: 用差速弧线边走边修, 消除"左右左右"
                    elif cmd == "forward" and 0 < dist < 90:
                        # 一次走完剩余距离, 不要每帧开停:
                        # 每帧都开/停就是"一顿一顿"的根源(实测 90->50cm 被切成 4~6 段)
                        # 帧间隔 0.2~1s 内的画面本来就是过期的, 期间阻塞着走反而更准
                        dur = (dist - (NEAR_CM + BRAKE_CM)) / PULSE_V
                        dur = min(1.4, max(0.06, dur))
                        car.get("forward")
                        t0 = time.time()
                        time.sleep(max(0.05, dur - (time.time() - t0)))
                        car.get("stop")
                        car.cmd, car.sent_at = "stop", time.time()
                        run_until = 0.0
                        blocked = False
                    elif cmd == "forward" and abs(err) >= 12:
                        s = err * TURN_SIGN / (FRAME_W * 0.5) * 100.0
                        blocked = car.drive_arc(int(max(-70.0, min(70.0, s))))
                    else:
                        blocked = car.drive(cmd)
                    if blocked and cmd == "forward":
                        # 板端 25cm 拦截会因单次低值抖动触发，一次就绕行会让车"扭来扭去"。
                        # 只有连续 3 次仍被拦，才判定真障碍并绕行
                        block_n += 1
                        if block_n >= 3:
                            log.warn(f"连续 {block_n} 次被板端拦截，判定障碍 -> 右转绕行")
                            brain.force_escape(time.time())
                            block_n = 0
                        else:
                            log.warn(f"板端拦截第 {block_n} 次，停车等下一帧再试")
                    else:
                        block_n = 0

                if now - t_log > 1.0:
                    t_log = now
                    log.stat(f"state={state} cmd={cmd} err={err:+.0f}px d={dist:.0f}cm "
                             f"us={us_m:.1f}/{us_near:.1f}cm lum={lum:.0f} fps={fps:.1f} "
                             f"lag={(now - ts) * 1000:.0f}ms infer={dt:.1f}ms "
                             f"{'' if car.online else '[链路中断]'}")

            elif frame is None and (now - t_log) > 2.0:
                t_log = now
                car.drive("stop")
                stream_warn += 1
                hint = "" if stream_warn < 3 else "；若浏览器开着 192.168.4.1 页面，会占住 :81 视频流，请先关掉"
                log.warn(f"视频流无数据，已停车（检查是否连到 ESP32-S3-CAR）{hint}")

            if args.snap and frames % 15 == 0 and snap_n < 20:
                snap_n += 1
                os.makedirs(snap_dir, exist_ok=True)
                cv2.imwrite(os.path.join(snap_dir, f"snap_{snap_n:02d}.jpg"),
                            draw_hud(frame, state, box, err, dist, fps, car.cmd))
                log.info(f"已保存画面 {snap_n:02d} -> logs/frames/")

            if not args.no_show and frame is not None:
                vis = draw_hud(frame, brain.state, box, err, dist, fps, car.cmd)
                scale = max(1, int(round(480.0 / max(1, vis.shape[0]))))
                if scale > 1:
                    vis = cv2.resize(vis, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
                cv2.imshow("seek_person", vis)
                k = cv2.waitKey(1) & 0xFF
                if k == ord('q'):
                    break
                if k == ord(' '):
                    car.drive("stop")
                    log.info("手动暂停，按任意键继续（q 退出）")
                    while True:
                        k2 = cv2.waitKey(100) & 0xFF
                        if k2 == ord('q'):
                            raise KeyboardInterrupt
                        if k2 != 255:
                            break

            time.sleep(0.002)

    except KeyboardInterrupt:
        log.info("用户中断")
    finally:
        if not args.dry:
            car.get("stop")
            car.get("slowoff")
            car.get("avoidoff")
            car.get("watchdog?ms=0")
        dur = time.time() - started
        log.info(f"[SUM] 运行 {dur:.1f}s  帧 {frames}  平均FPS {frames / max(dur, 1e-3):.1f}  "
                 f"推理均值 {np.mean(infer_ms) if infer_ms else 0:.1f}ms  "
                 f"检出 {dets} 帧  指令 {car.sent_count} 次  "
                 f"链路异常 {car.errors} 次")
        reader.close()
        car.close()
        if not args.no_show:
            cv2.destroyAllWindows()
        log.close()


if __name__ == "__main__":
    raise SystemExit(main())
