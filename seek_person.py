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
    python seek_person.py --cloud --api-key sk-xx  # 云端视觉大模型代替本地 YOLO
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

from vlm import CloudPerceiver, VlmClient, obstacle_hint, bbox_px

# ==================== 现场标定区（只改这里） ====================
# 车连路由器/热点(STA)，IP 由 DHCP 分配、串口会打印。固件里也起了 mDNS，
# 所以 http://car.local 一般能直接用；解析不了就把下面两行换成串口打印的 IP，或用 --car 传。
CAR_BASE = "http://car.local"
STREAM_URL = "http://car.local:81/stream"
FRAME_W, FRAME_H = 640, 480      # 固件是 VGA
# 水平视场。标定来源(实测, 不是假设): 挡路纸箱可见正表面横向宽 25cm,
# 超声测距 48.2cm 时在画面里占 125px  ->  FX = 125*48.2/25 = 241, 视场≈106°
# 另一帧交叉验证: 同一箱子在 30.7cm 处占 205px -> FX = 205*30.7/25 = 252, 视场≈104°
# 两帧平均取 FX≈248, 即 HFOV≈104.5°(这台确实是 100° 以上的广角, 原来按 84.3° 算偏大 1.44 倍)
HFOV_DEG = 104.5
PERSON_H_M = 1.70                # 假设身高，用于远距离估距
PERSON_W_M = 0.45                # 肩宽，用于近距离（<1.5m）估距，框高此时已溢出画面
PERSON_R_CM = 25.0               # 人的半径(cm)。超声测的是"表面"，视觉算的是"中心"
DEADBAND_PX = 45                 # 进入对准的偏差门限
DEADBAND_EXIT_PX = 30            # 退出对准的偏差门限（回差，防边界抖动）
NEAR_CM = 65                     # 停住距离(人中心到车中心)。50cm 时车头离人身表面只剩
                                 # 50-11(车头)-25(人半径)=14cm，鞋尖伸出来正好顶到(实测撞脚)
# 到达判据: 人框底边(脚踩地面的那个点)的 y 坐标。实测车停在人面前时框底 y≈350,
# 再走近时脚往画面下方走、y 变大。用"脚的位置"而不是框宽, 是因为框宽随姿势变
# (坐着 157px / 站着更宽), 而脚的地面位置与姿势无关。
ARRIVE_BOTTOM_Y = 345
LIFT_CM = 75                     # 接近到此距离才抬升云台（远处保持低位宽视野）
DANGER_CM = 25                   # 软件后退阈值; 求稳: 与固件 25cm 拦截对齐, 提前退
HARD_STOP_US = 8.0               # 最后一道物理防撞(用户 2026-12-20 定): 超声 < 8cm 必须停车,
                                 # 不看视觉、不看状态、不做任何判断。原来写 5.6cm 是拿
                                 # "0.2s 采样周期走 2.8cm"算的滑行距离, 太晚
BRAKE_CM = 9                     # 发出 stop 到真正停住还会滑 6~7cm, 提前这么多收油
OBST_CM = 35                     # 超声低于此值、且画面里的人很小 -> 判定中间夹了障碍
HOLD_S = 2.5                     # 丢帧保持上一动作的时长
                                 # 云端 3 秒才回一个框(实测 2.1~3.3s), 原 0.35s 让
                                 # 车每帧都判"丢人"-> 在 SEARCH/ALIGN/ARRIVE 之间
                                 # 每秒震荡(实车日志 21:57:39~21:58:49)
LOST_S = 4.0                     # 丢人多久转搜索。原 1.2s 小于云端周期,
                                 # 会在一帧有框、下一帧没框时把正在接近的车转走
TURN_SIGN = 1                    # 实测转向反了就改成 -1
# 原地转向标定(昨天实车测的两点数据):
#   左转 90° = 1250ms, 180° = 2370ms  -> 78.0°/s
#   右转 90° = 1225ms, 180° = 2380ms  -> 77.6°/s
#   角度 = 转速 × 秒数 − 5°(启动死区)
#   72° => 左 (72+5)/78*1000 = 987ms, 右 (77)/77.6*1000 = 992ms
#   左右转速差约 0.5%, 但仍分开算(对准会连转多次, 误差会累积)
TURN_DEG_S_LEFT = 78.0           # 左转转速(度/秒)
TURN_DEAD_DEG_LEFT = 5.0         # 左转启动死区(度)
TURN_DEG_S_RIGHT = 77.6          # 右转转速(度/秒)
TURN_DEAD_DEG_RIGHT = 5.0        # 右转启动死区(度)
SCAN_STEP_DEG = 72               # 环视每段转角(84.3° 视场 - 12.3° 重叠)
CAR_W_CM = 12.0                  # 车宽(用户实测 12cm, 早期按 20 算已废弃)。只用于日志里
                                 # 打印通行门限; 真正的通道判定和车身走廊都在 corridor.py 里


def turn_ms(deg, side="left"):
    """角度 -> 固件计时毫秒(固件 /left?ms= 自己到点停, 不受网络影响)

    左右转速不同(右转比左转慢约 8%), 必须分开算, 否则同一角度右转总会转不够
    """
    if side == "right":
        ms = (abs(deg) + TURN_DEAD_DEG_RIGHT) / TURN_DEG_S_RIGHT * 1000.0
    else:
        ms = (abs(deg) + TURN_DEAD_DEG_LEFT) / TURN_DEG_S_LEFT * 1000.0
    return int(round(ms))

PULSE_V = 30.0                   # 求稳降速: 低速档 PWM 由 108/112 降到 90/94
                                 # (保持前进 +4 差值), 速度按比例 36*90/108 ≈ 30cm/s
                                 # 启动时用 /slowpwm?l=90&r=94 下发, 免重烧

FX = FRAME_W / (2.0 * math.tan(math.radians(HFOV_DEG / 2.0)))

# 每一拍的最小间隔(秒)。决策为"停"时这一拍没有任何耗时动作, 不节流就会
# 立刻回头再拍一张 —— 实测静止状态跑到 8fps, 2 分半连拍 1000+ 张,
# 摄像头 + WiFi 持续满载把板子压到过热断网。0.35s 相当于最多 3fps。
MIN_CYCLE_S = 0.35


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
    def __init__(self, target=NEAR_CM, deadband=DEADBAND_PX, deadband_exit=DEADBAND_EXIT_PX):
        self.target = target
        # 对准死区。云模式要放宽: 云端模型的框位置有系统性偏差(实测偏左 50~95px),
        # 用实车标定的 45px 死区会让车一直朝"框的中心"转而不是朝人转, 越转越偏;
        # 放宽到 90px 后人只要留在画面中间区域就直着走, 小偏差由超声+板端 25cm 拦截兜底,
        # 走到跟前框变大、偏差的角当量变小, 再做对齐
        self.deadband = deadband
        self.deadband_exit = deadband_exit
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
        self.search_fwd = 0.0       # 本搜索周期已直行秒数(上限 3 秒，防无脑开)
        self.miss_n = 0             # 连续几次拍照没检出人(用次数而非时间)
        self.scan_steps = 0         # 环视已扫过的 72° 段数(5 段 = 一圈)
        self.esc_n = 0              # 4 秒内连续绕行次数: 越多说明还卡在同一障碍上, 转角要加大
        self.esc_swapped = False    # 本次绕行是否已换过边(只允许换一次)
        self.last_esc = 0.0
        self.esc_cool_t = -1e9      # 上次绕行结束时刻, 用来做 2 秒冷却
        self.esc_start = 0.0        # 本次绕行开始时刻(转到清空为止的上限)
        self.detour_until = 0.0     # 绕行后继续让开障碍的截止时刻
        self.free = "right"         # 云模型给的空旷侧
        self.avoid_commit_until = 0.0   # 让开障碍后先直行过去的截止时刻

    def force_escape(self, now, phase=2, dur=0.6, side="right"):
        # 短时间内反复触发说明只是原地蹭, 每次多转 0.35s, 最多 1.6s
        if now - self.last_esc < 4.0:
            self.esc_n += 1
        else:
            self.esc_n = 1
        self.last_esc = now
        dur = min(1.6, 0.6 + 0.35 * (self.esc_n - 1))
        self.esc_phase, self.esc_cmd, self.esc_until = phase, side, now + dur
        self.esc_swapped = False          # 新一次绕行, 换边额度重置
        # 必须在这里也记起点: 直接从 phase=2 进来时(板端拦截/看到障碍)原来不设 esc_start,
        # 于是下面的 "now - esc_start > 4.0" 恒成立 -> 转向一触发就判"已清空",
        # ESCAPE 只转 0.6s 就退, 接着又被障碍拉回 ESCAPE, 每 0.8s 翻一次(实测 13:45:47~56)
        self.esc_start = now

    def step(self, now, seen, err, dist, us_cm, blocked=False, obstruct=False,
             us_near=None, free=None, near=None):
        """喂一帧观测，返回 (cmd, state)

        free: 云模型给的"哪边更空"('left'/'right'/'center'), 用来决定往哪边绕
        near: 画面下半部最近障碍的 (框中心x, 框底边y), 没有则 None
        """
        if us_near is None:
            us_near = us_cm
        # 方向锁定: 绕行/让行途中不接收新的"空旷侧"判定。
        # 否则绕过左边物体后, 右边物体变成画面里最近的障碍, free_side 翻面,
        # 车立刻掉头回去, 在两个障碍之间左右来回摆
        # (用户预判过: "随着车绕过水壶, 他会离纸箱越来越近, 然后纸箱就成为新的障碍")
        locked = (self.esc_phase != 0) or (now < self.detour_until) or (now < self.avoid_commit_until)
        if free in ("left", "right") and not locked:
            self.free = free                   # 记住最近一次"空旷侧"
        side = self.free if self.free in ("left", "right") else "right"
        # 逃生阶段推进：后退 0.4s -> 右转, 一直转到车头前面清空为止(最长 2.6s)
        # 原来固定转 0.6s(约 12°)对 80cm 宽的箱子远远不够: 25cm 处要让开箱角
        # 得转 58° 以上, 转 12° 就再冲, 于是每轮都顶在同一个箱子上(仿真里 13~28 次碰撞)
        if self.esc_phase and now >= self.esc_until:
            if self.esc_phase == 1:
                self.esc_phase, self.esc_cmd = 2, side
                self.esc_until = now + 0.5      # 每步 0.5s = 36°(实测 72°/s), 少判几次
                self.esc_start = now
            else:
                # 上限 2.5s(约 50°): 4s 是给"80cm 宽的箱子要绕到箱角外"算的, 但室内
                # 绕行会频繁触发, 每次转 80° 会把人直接转出画面(实测 33s 全程在绕)
                clear = (us_near > 80.0) or (now - self.esc_start > 2.5)
                if not clear:
                    # 换边出口: 朝锁定侧连转了 1.2s 超声仍 <40cm, 说明那一侧
                    # 也是堵死的(墙/墙角), 继续转只会原地顶墙。
                    # 没有这条, 方向锁定会把车按在死角上转到 2.5s 超时才停
                    if (now - self.esc_start > 1.2) and us_near < 40.0 and not self.esc_swapped:
                        # 一次绕行只允许换一次边: 否则每 1.2 秒翻一次,
                        # 实测 22:15:09~14 的 cmd 在 right/left 之间跳了 4 次, 原地左右摆
                        self.esc_swapped = True
                        self.free = "left" if self.free == "right" else "right"
                        self.esc_cmd = self.free
                        self.esc_start = now
                    self.esc_until = now + 0.5     # 还挡着: 继续转(一步 36°)
                else:
                    self.esc_phase = 0
                    self.esc_cool_t = now          # 绕行结束开始冷却
                    self.detour_until = now + 3.0  # 绕开后先沿当前朝向让开, 别马上回头找人
                    self.search_until = 0.0        # 让搜索重新起一轮
                    self.search_phase = 0
        # 超声很小要看两种可能：中间真有东西，或者只是打到了人的表面(差一个半径)。
        # 看到人时用视觉距离排掉后者：目标 60cm 处超声只有 20cm，不该判危险后退
        if 0.0 < us_near < DANGER_CM and (not seen or dist > us_near + 45.0):
            self.near_n += 1
        else:
            self.near_n = 0
        # 后退动作已按要求暂时移除(后退逻辑后续单独设计)。
        # 超声近连续 2 帧仍进入 ESCAPE, 但直接原地转向绕行, 不再先倒退 0.4s
        if self.esc_phase == 0 and self.near_n >= 2:
            self.force_escape(now, side="right")
        # SEARCH 阶段不因"面前有东西"绕行：搜索本来就要贴着墙走，板端 25cm 拦截
        # 和超声近距会一直成立，每 2 秒把正在扫的一圈打断 -> 贴墙角原地磨到超时
        # (仿真里同样的写法实测 120 秒里撞了 90~100 次)。再加 2 秒冷却，否则绕行
        # 一结束下一帧又被拉起来，永远轮不到搜索去扫方向
        # 条件里必须排除"仅在搜索 + 只看到障碍"：原来写 obstruct 会让这条保护失效,
        # 室内满地家具, 车一进入 SEARCH 就被拉去绕行(实测 25 秒里 17 秒在绕, 一寸没走)
        # 看到人但还没对准时, 先生对准, 不因为"路上有东西"去绕行:
        # 绕行的转向由 free(画面哪边空) 决定, 常常和对准方向相反, 结果越绕人越偏
        # (实测 err 卡在 +215px 不动, 车一路往左转, 人始终在画面右边缘, 根本走不过去)
        aligned = seen and abs(err) < self.deadband
        if (blocked or (obstruct and (not seen or aligned))) and self.esc_phase == 0 \
                and (seen or blocked or self.state != "SEARCH") \
                and now - self.esc_cool_t > 2.0:
            self.force_escape(now, side=side)

        # 丢帧判断改成"连续几次拍照没检出", 不再用时间。
        # 纯拍照模式下每帧要 0.9~1.2 秒(拍照 0.7 + 状态 0.15 + 推理 0.04),
        # 用原来的 4 秒阈值只够 3 帧: YOLO 偶尔漏检两帧就被判"人丢了",
        # 转回搜索; 下一秒又看到人再切回来。实测状态每 3~5 秒翻一次, 车原地磨。
        # 按次数就与帧率无关: 连续 3 张照片都没人才算真丢
        if seen:
            self.miss_n = 0
        else:
            self.miss_n += 1

        if self.esc_phase:
            cmd, state = self.esc_cmd, "ESCAPE"
        elif blocked:
            # 板端 25cm 拦截 / 已经顶上了: 绝不再发 forward。
            # 否则 DETOUR 或 SEARCH 会一直"前进-被弹回-再前进", 一步一步撞在
            # 同一个箱角上(仿真里一次卡死能刷 10 次碰撞), 超声朝别处时还发现不了
            self.force_escape(now, side=side)
            cmd, state = self.esc_cmd, "ESCAPE"
        elif self.detour_until > now:
            # 绕行刚结束: 沿当前朝向把障碍让到侧面, 再回头找人。
            # 不加这段的话, 一脱离 ESCAPE 就立刻对准人 -> 又顶回同一个箱子
            # (仿真"人在箱后"43 次碰撞, "三个箱子"28 次)
            if us_near > 80.0:
                cmd, state = "forward", "DETOUR"
            else:
                cmd, state = side, "DETOUR"
        elif not seen:
            lost = now - self.last_seen
            if self.miss_n <= 2 and not (self.last_cmd == "forward" and 0 < dist < 100):
                state, cmd = self.state, self.last_cmd    # 短暂丢帧: 保持原动作
            elif self.miss_n <= 2 and ((0 < dist < 100) or (0 < us_cm < 40)):
                # 人就在脚边(视觉 1m 内 / 超声 <40cm)时丢框: 不管刚才在前进还是在转正,
                # 都必须停住。原来限定 last_cmd=="forward", 而"对准人"时 last_cmd 是
                # left/right, 于是刚转正就丢框 -> 直接掉进 SEARCH 把车转走
                # (实测 14:24:49 转正, 4 秒后 ALIGN->SEARCH->left, 用户看到"对着我就转走")。
                # 用户 2026-12-20: 这里只是"停住等下一拍", 绝不能当成"已到达"
                # (原来置 self.arrive = True, 主循环据此抬云台、准备静默退出)。
                state, cmd = "ARRIVE", "stop"
            elif 0 < dist < NEAR_CM + 45 and lost < 3.0 and self.last_cmd in ("forward", "stop"):
                # 近距离丢框必须立刻停，且不许再"保持前进"。
                # dist 是上一次视觉距离(丢框时沿用)。原来这条靠超声 us_near<35 判，
                # 超声不可信被弃用后整条失效 -> 实测 73cm 丢框后一路开上人的脚
                state, cmd = "ARRIVE", "stop"
            elif (self.state == "ALIGN" and self.last_cmd in ("left", "right")
                  and lost < 3.5):
                # 转向中丢帧: 继续朝同方向扫, 但最多 2 秒。
                # 没有时间上限时会一直朝一个方向转: 实测转头把人甩出画面后
                # 连转 25 秒到结束(23:22:53~23:23:14)，全程 w=0
                state, cmd = "ALIGN", self.last_cmd
            elif self.arrive and lost < 3.0:
                state, cmd = "ARRIVE", "stop"             # 已到位: 停住等
            elif 0.0 < us_near < 35.0 and now - self.last_seen < 10.0:
                # 加"10 秒内见过人"的限定：纯搜索阶段面前 35cm 是墙很正常，
                # 停在墙角等是等不出人的，交给下面的搜索去转向找路
                state, cmd = "ARRIVE", "stop"             # 贴脸丢目标: 绝不转圈
            else:
                self.arrive = False                        # 人已走开: 取消到位状态, 重新去找
                # 环视找目标: 摄像头水平视场 84.3°, 所以把 360° 分成 5 段、每段 72°
                # (72° < 84.3°, 相邻两段重叠 12.3°, 不留盲区)。
                # 每转 72° 停 1.6 秒等云端出结果 —— YOLO/深度看不到的远景只能靠云端
                # 语义框, 而云端 3 秒才出一次, 必须停下来给它采样窗口。
                # 转满 5 段 = 一圈 360°, 还没找到才前进 0.5s 换位置再扫。
                # 原来是"左转 1.5s + 前进 1s"边转边挪, 开局没看清就往前走会撞东西
                # 72° 实测对应 1147ms(64.5°/s + 2° 死区, 见文件头 TURN_DEG_S)
                if self.search_until == 0.0:
                    # 开机第一件事: 先拍一张当前朝向的画面直接识人(YOLO), 不转。
                    # 用户要求 5 张照片内锁人: 0°/72°/144°/216°/288° 各拍一张,
                    # 每张视场 84.3°, 相邻重叠 12.3°, 5 张正好覆盖一圈
                    self.search_phase = 1
                    self.search_until = now + 0.35
                elif now >= self.search_until:
                    if self.search_phase == 0:
                        # 刚转完 72° -> 停 0.35 秒。
                        # 环视阶段只用 YOLO(45ms), 不问云端, 所以不需要 3.5 秒的采样窗口;
                        # 这 0.35s 只是让车停稳 + 摄像头自动曝光/白平衡过渡完
                        self.search_phase = 1
                        self.search_until = now + 0.35
                    elif self.search_phase == 1:
                        self.scan_steps += 1
                        if self.scan_steps >= 5:
                            # 一圈(360°)扫完没人 -> 前进一小步换位置, 再扫一圈
                            self.scan_steps = 0
                            self.search_phase = 2
                            self.search_until = now + 0.5
                        else:
                            self.search_phase = 0
                            self.search_until = now + 0.99
                    else:
                        # 前进完 -> 重新开始扫
                        self.search_phase = 0
                        self.search_until = now + 0.99
                state = "SEARCH"
                # 环视固定朝同一个方向转(右), 不允许左一下右一下:
                # 方向每天一致才能保证 5 段 72° 正好覆盖 360°
                cmd = ("right", "stop", "forward")[self.search_phase]
        else:
            self.last_seen = now
            self.search_phase = 0                     # 重新看到人, 搜索节奏清零
            self.search_until = 0.0
            self.scan_steps = 0                       # 环视计数清零, 目标已锁定
            # 人前方夹着箱子时不要正对着人开: 朝空旷侧偏一点, 绕着箱子走,
            # 人始终留在画面里。这就是单个前向超声做不到的"看见箱子"能力 ——
            # 箱子框由云模型给出(obstacle_hint), 不是靠超声猜的。
            if obstruct and dist > self.target + 20 and free in ("left", "right"):
                err = err + (180.0 if free == "right" else -180.0)
            if dist <= self.target:
                self.close_n += 1
            else:
                self.close_n = 0
            if self.close_n >= 2:                 # 连续2帧都够近才算到达, 防止一次低值就急刹
                self.arrive = True
            elif dist > self.target + 40:
                self.arrive = False

            # 回差死区: 偏到 45px 才转, 回到 30px 内才恢复直行
            band = self.deadband_exit if self.state == "ALIGN" else self.deadband
            # 抖动抑制: 偏差要连续 2 帧都超门限才转, 且近距只在大偏差时才修正,
            # 否则左右轮转速差会让车画"之"字
            # 一拍照一决策一动: 这一张的偏差超出门限就按它转一步,
            # 不再要求"连续 2 张都超" (那会让第一张照片白白不动)
            self.off_n = self.off_n + 1 if abs(err) > band else 0
            # 实测(23:12): err=-187 发 right 后 err 变 -213，说明 right 确实向右转，映射本来是对的
            turn = "left" if err * TURN_SIGN < 0 else "right"
            # 【当前阶段·用户要求】锁到人之后只做一件事: 原地转向把人对到画面正中,
            # 转正了就静止不动 —— 不前进(APPROACH)、不挪位(ARRIVE 的后退补偿)。
            # 这样能单独验证"对准"本身准不准, 也避免贴太近后框溢出画面。
            # 回差仍然生效: 偏出 45px 才转, 回到 30px 内才停, 防止在门限上左右摆
            if abs(err) > band and self.off_n >= 1:
                state, cmd = "ALIGN", turn
            else:
                state, cmd = "ALIGN", "stop"

        self.state = state
        self.last_cmd = cmd
        return cmd, state


# ==================== 障碍累积与挡路判定（纯本地几何，无云端延迟） ====================
class ObstTracker:
    """障碍多帧累积。

    YOLOv8n 在这个场景下单帧输出很不可靠: 实测 6 帧里有 2 帧完全漏检,
    类别在 chair / tv / bottle 之间乱跳, 置信度只有 0.3~0.5。直接用单帧结果
    会让车对着一闪而过的误检绕行。这里要求同一位置连续命中 3 帧才确认为真障碍,
    漏检超过 8 帧才移除 —— 相当于做了一次时间上的投票。
    """

    def __init__(self, need=3, tol=70, max_age=8):
        self.tracks = []
        self.need = need          # 需要连续命中几次才算真
        self.tol = tol            # 两个框中心曼哈顿距离小于它就认为是同一物体
        self.max_age = max_age    # 连续漏检多少帧后丢弃

    def update(self, dets):
        """dets: [(name, conf, x1,y1,x2,y2)] -> 返回确认后的框 [(x1,y1,x2,y2)]"""
        for t in self.tracks:
            t["miss"] += 1
        for d in dets:
            x1, y1, x2, y2 = d[2], d[3], d[4], d[5]
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            best, bd = None, 1e9
            for t in self.tracks:
                tx = (t["box"][0] + t["box"][2]) / 2.0
                ty = (t["box"][1] + t["box"][3]) / 2.0
                dd = abs(tx - cx) + abs(ty - cy)
                if dd < self.tol and dd < bd:
                    best, bd = t, dd
            if best is None:
                self.tracks.append({"box": (x1, y1, x2, y2), "hits": 1, "miss": 0,
                                    "name": d[0]})
            else:
                best["box"] = (x1, y1, x2, y2)
                best["hits"] += 1
                best["miss"] = 0
                best["name"] = d[0]
        self.tracks = [t for t in self.tracks if t["miss"] <= self.max_age]
        return [t["box"] for t in self.tracks if t["hits"] >= self.need]


def inside_person(box, pbox, thr=0.5):
    """障碍框有多少落在人框里面。

    YOLO 在人占画面主体时会把"人身上的东西"也框出来(实测把人腿标成 chair、
    把人手里的东西标成 laptop), 位置在人框内部。这些不是独立障碍物,
    参与挡路判定会让车对着一张人腿绕行。重叠超过 thr 的整框丢弃。
    """
    if pbox is None:
        return False
    x1 = max(box[0], pbox[0]); y1 = max(box[1], pbox[1])
    x2 = min(box[2], pbox[2]); y2 = min(box[3], pbox[3])
    if x2 <= x1 or y2 <= y1:
        return False
    inter = (x2 - x1) * (y2 - y1)
    area = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
    return (inter / area) > thr


def blocking_obstacle(obs_boxes, person_box, W=FRAME_W):
    """障碍是不是真的挡在"车 -> 人"这条路上。纯像素几何, 每帧可算。

    条件（缺一不可）:
      1) 障碍框底边比人的底边更靠下 -> 障碍离车比人更近
      2) 障碍横向压住画面中间(±22% 画面宽) -> 正好在车头正前方

    这样人身边的椅子腿、墙角的柜子都不会触发绕行; 只有真的横在中间且更近的
    东西才算挡路。覆盖半个画面以上的大框(云端常给这种)直接跳过 —— 它没有
    定位价值, 却很容易被判成挡路(实测就是它让车"对着人就转走")。
    """
    if person_box is None:
        return None
    py2 = person_box[3]
    for b in obs_boxes:
        x1, y1, x2, y2 = b
        if (x2 - x1) > W * 0.45 or (y2 - y1) > FRAME_H * 0.85:
            continue
        cx = (x1 + x2) / 2.0
        if y2 > py2 + 8.0 and abs(cx - W / 2.0) < W * 0.22:
            return (x1, y1, x2, y2)
    return None


def free_side(obs_boxes, W=FRAME_W):
    """哪一侧更空: 按"最近那个障碍(底边最低)的质心"判定, 不再用面积比。

    面积比会被远处的大件带偏: 沙发/床占掉右半画面大半, 但它根本不挡路,
    结果车为了躲远处沙发往左转, 而真正挡路的箱子就在左边(实测踩过这个坑)。
    质心只看最靠下的那个障碍中心落在中线哪一侧:
        偏左 -> 车往右绕; 偏右 -> 车往左绕
    返回 'left'/'right'/'center'
    """
    best = None
    for x1, y1, x2, y2 in obs_boxes:
        if best is None or y2 > best[3]:
            best = (x1, y1, x2, y2)      # 底边越低 = 离车越近
    if best is None:
        return "center"
    cx = (best[0] + best[2]) / 2.0
    return "right" if cx < W / 2.0 else "left"


# ==================== 车辆链路 ====================
class CarLink:
    """HTTP 控制 + 后台轮询 /status，避免主循环被网络阻塞"""

    def __init__(self, base):
        self.base = base.rstrip("/")
        self.snap_base = self.base      # 抓拍与指令同端口(82 端口双 WebServer 会崩, 已回退)
        self.sess_cmd = requests.Session()
        self.sess_poll = requests.Session()
        # 强制短连接: ESP32 的 WebServer 只有约 10 个 lwIP socket, keep-alive 的
        # 空闲连接会一直占着不放(客户端崩溃/超时后更是只能等 TCP 自己超时)。
        # 今天实测症状: 轮询 /status 从 155ms 涨到 1~4 秒, /snap 从 140ms 涨到 13 秒
        self.sess_cmd.headers.update({"Connection": "close"})
        self.sess_poll.headers.update({"Connection": "close"})
        self.cmd = "stop"
        self.sent_at = 0.0
        self.blocked = False
        self.dist_cm = -1.0
        self.online = False
        self.errors = 0
        self.sent_count = 0
        self.poll_paused = False   # 环视期间置 True: 暂停 200ms 轮询 /status
        self._alive = True
        threading.Thread(target=self._poll, daemon=True).start()

    def get(self, path, timeout=3.0, tries=2):
        """下发一条控制指令, 返回板端回包(失败返回 "")。

        超时从 0.8 秒放宽到 3 秒, 并重试 2 次 —— 原来 0.8 秒到点就放弃, 链路慢时
        (实测 /status 要 1~4 秒)请求在 TCP 建连阶段就被掐断, 车根本没收到指令,
        但代码照样 sleep 计时往下走, 于是日志里"发了转向"、车却没动,
        下一帧 err 一点没变, 又发一次同样的小角度, 看起来就是"每次都只转十几度"
        """
        for _ in range(max(1, tries)):
            try:
                r = self.sess_cmd.get(f"{self.base}/{path}", timeout=timeout)
                self.online = True
                return r.text
            except Exception:
                self.online = False
                self.errors += 1
                time.sleep(0.05)
        return ""

    def snap(self, timeout=6.0):
        """主动抓一帧: GET /snap 返回此刻的 JPEG。
        和视频流完全不同 —— /snap 是"请求即拍", 拿到的必然是当前画面,
        没有 ESP32 三缓冲(fb_count=3) 和 TCP 攒包造成的几百毫秒滞后。
        动作结束后用它决策, 才真正做到"停稳 -> 拍一张 -> 再判断"。
        """
        try:
            r = self.sess_cmd.get(f"{self.snap_base}/snap", timeout=timeout)
            if r.status_code == 200 and len(r.content) > 2000:
                arr = np.frombuffer(r.content, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is not None:
                    self.online = True
                    return img
        except Exception:
            self.online = False
            self.errors += 1
        return None

    def _poll(self):
        while self._alive:
            # 环视(SEARCH)期间暂停轮询: 只在每段转完后主动读一次(共 5 次)。
            # 每次 /status 占 155ms, 而 ESP32 是单线程, 轮询会把同一时刻的
            # /snap 往后挤, 一帧从 0.7 秒涨到 1 秒以上
            if not self.poll_paused:
                try:
                    r = self.sess_poll.get(f"{self.base}/status", timeout=2.5)
                    j = r.json()
                    self.dist_cm = float(j.get("dist", -1))
                    self.online = True
                except Exception:
                    self.online = False
            time.sleep(0.2)          # 与固件 5Hz(每0.2秒)测距对齐, 再快只会读到重复值

    def read_dist_once(self):
        """主动读一次超声波距离(环视时每段转完调一次), 返回 cm, 失败返回 None"""
        try:
            r = self.sess_poll.get(f"{self.base}/status", timeout=2.5)
            d = float(r.json().get("dist", -1))
            self.dist_cm = d
            return d
        except Exception:
            return None

    def us_fresh(self, tries=2):
        """主动读一次超声并过滤坏回声, 返回 cm(None=读不到)。

        传感器装得低, 回波会打到地面/杂物, 实测出现过 2cm、4cm 这种假值, 而按假值
        判断会触发 40cm 的大后退(实车被甩来甩去)。这里对 <5cm 的读数连读几次:
        假回声一般立刻消失, 真贴住则几次都小, 那就照实返回。
        运动时尤其要用它: 后台 200ms 轮询会被 /forward 挤到 1~2 秒才刷新,
        拿缓存值判断等于按几十厘米前的距离做决定。
        """
        d = None
        for _ in range(tries + 1):
            d = self.read_dist_once()
            if d is None or d >= 5.0:
                return d
            time.sleep(0.08)
        return d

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
    否则画面里出现第二个人/边缘误检时，会逐帧换目标，导致转向指令来回抖。

    【必须按类别过滤】原来这里把画面里"面积最大的框"直接当成人物,
    花瓶/电视/柜子都会被当选 —— 实测画面里没有人(只有一个花瓶 vase 0.81,
    框 155x285), 程序却判定"人 w=157px err=+23", 一开机就锁死在花瓶上。
    """
    names = getattr(res, "names", None) or {}
    cands = []
    for b in res.boxes:
        if names and names[int(b.cls)] != "person":
            continue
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


# ==================== 锁定后的寻路（朝目标直行到 50cm） ====================
STOP_CM = 50.0            # 停在目标面前 50cm
STOP_AT_CM = 56.0         # 寻路直行的收油点: 停在 56 而不是 50
                          # (判定窗是 40~58cm, 停在 50 常常冲过 40 又要后退, 来回折腾)
NAV_SEG_S = 10.0          # 兜底段长上限(秒): 超声读数不可用(<=0)时才用
HIGH_V = 31.8             # 高速档实测前进速度(cm/s, 固件计时): 6 段重测
                          # 600ms: 37.0/31.8/29.0  1200ms: 30.7/31.7/32.6
                          # 两种时长中位一致(31.8/31.7) -> 没有启动延迟; 长段更稳, 取 31.8
DEAD_S = 0.0              # 启动延迟 0(固件计时下拟合不出延迟)
# ---- 避障通过参数 ----
NARROW_CM = 25.0          # 通道 >=25cm 算"很宽", 15~25cm 算"很极限"(车宽 12 + 余量 3)
AIM_WIDE_CM = 20.0        # 宽通道时瞄准点 = 挡路物边缘外这么多(cm), 不瞄通道中心(原 15cm, 用户 18:10 改 20cm)
SAFE_FRONT_CM = 6.0       # 斜行途中车头离障碍小于此值就停(12cm 太保守, 一趟走不完)
PASS_CLEAR_CM = 10.0      # 绕到通道口后, 再直行这么多把挡路物让到身后(用户定: 10cm)
PASS_US_MIN_CM = 10.0     # 直行这 10cm 之前先读一次超声: <= 此值就不走了(用户 2026-12-19 定)
DETOUR_BRAKE_CM = 8.0     # 斜行途中车头超声小于它就刹(用户 2026-12-20: 与全局硬停线
                          # HARD_STOP_US 对齐, 25cm 刹停太早, 还有空间却停在障碍物旁边)
DETOUR_SLOW_CM = 35.0     # 斜行途中进到该距离以内转"点刹"(用户 2026-12-19): 一小段一停一读
PASS_EDGE_PX = 24.0       # 越过判定(用户 2026-12-18 定): 判定侧 25~70cm 的块"基本消失在
                          # 画面里"——块的内边已经贴到画面最外侧 24px 以内, 算越过
PASS_LAT_CM = 12.0        # 越过判定(用户 2026-12-20): 除了出画, "块的内边横向离开车身"也算越过。
                          # 车宽 12 -> 半宽 6, 留 6cm 余量 = 12cm: 内边在车轴 12cm 以外时,
                          # 车直行不再可能压到它, 这就是物理意义上的"越过"。
                          # 之前只认 24px 出画(约 50° 偏角, 40cm 处要偏出 48cm), 车必须开到
                          # 障碍物旁边才判得出来(实车 15:40:46 已偏到 -43cm 还在"未越过",
                          # 白补走 30cm)。注: 原"横向 9cm"被否是嫌 3cm 余量太薄, 所以这里取 12。
PASS_NEAR_CM = 70.0       # 越过判定只认这个距离内的物体(与 corridor.MASK_MAX_CM 一致)
ARRIVE_VIS_CM = 85.0      # 视觉估距超过它一定不是"到达": 50cm 判定点处人应在这个距离内
PERSON_W_CM = 45.0        # 成人肩宽, 视觉估距用(与主循环 STAT 的 d= 同一模型 FX*45/框宽)
PASS_MIN_CM = 25.0        # 再近就不认: 车体自己在画面里常驻一条近景带(实测 13~14cm, 第 460 行
                          # 以下), 不排掉会让越过判定永远"未越过"; 与 corridor.BLK_MIN_CM 同源
PASS_EXTRA_MAX = 3        # 没越过时最多再补走几次 10cm(共 30cm, 用户定); 补满仍未过就回主循环
PASS_MIN_ADVANCE_CM = 40.0  # 超声已经比这个近就不再补走 10cm: 再走只会顶上新出现的近处物体
                            # (实车 49->38->30->18cm, 最后靠 18cm 进"车体盲区"才假通过)
DETOUR_BIG_DEG = 30.0     # 绕行转角 >= 这个就先直行 10cm 再转(用户 2026-12-18 手绘图, 原定 40°
                          # 太高 -> 改成 30°):
DETOUR_PREADV_CM = 10.0   # 原地直接转 θ, 车头会朝挡路物侧面扫; 先到 B 点(离挡路物近 10cm)
                          # 再转 α, 斜边从 hypot(D,W) 缩到 hypot(D-10,W), 少走一截
DETOUR_PREADV_MIN_RUN_CM = 20.0  # 前进 10cm 后正面距离小于它就不敢前进 -> 还是原地转
CAR_LEN_CM = 20.0         # 车长(用户 2026-12-18 实测确认 20cm; 俯视小车是长方形, 摄像头在
                          # 长方形中点=对角线交点)。斜行要"整车"过障碍, 所以正面距离按
                          # D + 车长/2 = D + 10cm 算: 摄像头到点位时, 车尾正好也越过了障碍正面

WAIT_S = 60.0             # 两侧都不通: 原地等 1 分钟
ARRIVE_HOLD_S = 60.0      # 到达后原地等这么久再退出寻人(用户 2026-12-18 定; 期间不读数不动作)
RECHECK_S = 5.0           # 等待期间每 5 秒重新判定一次


def pass_side(r):
    """按左右通道判定选绕行方向。

    用户定的规则:
      1) 只有一边可走 -> 直接走那一边, 不做选边判定;
      2) 两边都可走 -> 按挡路物质心: 质心偏左往右走, 偏右往左走;
         例外: 一边很极限、一边很宽 -> 求稳走宽的那边;
         两边都极限或两边都宽 -> 走质心反侧(近的一边)。
    返回 'left' / 'right' / None(两边都不通)。
    """
    lp, rp = bool(r.get("left_pass")), bool(r.get("right_pass"))
    if lp and not rp:
        return "left"
    if rp and not lp:
        return "right"
    if not lp and not rp:
        return None
    l_wide = r.get("left_cm", 0.0) >= NARROW_CM
    r_wide = r.get("right_cm", 0.0) >= NARROW_CM
    if l_wide != r_wide:                       # 一边宽一边极限 -> 走宽的那边
        return "left" if l_wide else "right"
    if not l_wide:                             # 两边都很极限 -> 走较不极限(更宽)的一边
        return "left" if r.get("left_cm", 0.0) >= r.get("right_cm", 0.0) else "right"
    c = 0.5 * (r["blocker"]["X_left"] + r["blocker"]["X_right"])   # 质心(相对中线, 正=右)
    return "right" if c < 0 else "left"        # 两边都宽 -> 质心反侧


def judge_corridor(img, us_cm, log):
    """本地算车头左右两条通道的宽度(cm)并落日志, 返回 corridor() 的结果。

    替代云端 ask_gap: 那个要联网、一次 2~6 秒、框还经常编; 这里纯本地, 1.2 秒一帧。
    判据在 corridor.py 里: 通道 >= 车宽 12cm + 余量 3cm 才算可走。
    """
    try:
        from corridor import corridor, CAR_W_CM as CW, SAFE_MARGIN_CM as SM, NEAR_MIN_COLS
    except Exception as e:
        log.warn(f"通道判定模块加载失败({type(e).__name__}: {e})")
        return None
    try:
        r = corridor(img, us_cm)
    except Exception as e:
        log.warn(f"通道判定异常({type(e).__name__}: {e})")
        return None
    if not r.get("ok"):
        log.info(f"通道判定: {r.get('why')} -> 车头 70cm 内没有挡路物")
        return r
    _nl, _nr = r.get("near") or (0, 0)
    if _nl or _nr:
        # 判定窗只认 25cm 以外; 更近、又在车身投影外的东西只在掩膜里留几列碎像素,
        # 但那一侧往过转就是直接压上去, 所以列数够就把该侧判 0
        log.info(f"近处旁侧物体(10~25cm, 车身外): 左 {_nl} 列 / 右 {_nr} 列"
                 + (f" -> 该侧通道判 0(阈值 {NEAR_MIN_COLS} 列)" if max(_nl, _nr) >= NEAR_MIN_COLS else ""))
    for side in ("left", "right"):
        if r.get(side) is None:
            log.info(f"通道 {side}: 无遮挡 {r[side + '_cm']:.1f}cm")
        else:
            log.info(f"通道 {side}: {r[side + '_cm']:.1f}cm -> "
                     f"{'可走' if r[side + '_pass'] else '不可走'}")
    log.info(f"挡路物 {r['blocker']['Z_cm']:.0f}cm 处 "
             f"X={r['blocker']['X_left']:+.1f}..{r['blocker']['X_right']:+.1f}cm, "
             f"判据 >= {CW + SM:.0f}cm -> {r['best']}")
    return r


def local_blocked(img, us_cm, person_bbox, log, cli=None):
    """本地判"人和车之间有没有东西": 车头 70cm 内有挡路物, 且它不是人本身。

    人站在 50cm 处时它自己就是车头最近的物体(它的框会盖住挡路物, 且脚已出画面
    -> 框底贴到下沿), 这种情况不算遮挡, 否则每次到人跟前都会误判成避障。
    """
    r = judge_corridor(img, us_cm, log)
    if r is None or not r.get("ok"):
        # 判不了 != 没有挡路物。2026-12-18 16:17 实跑: 判不了被当成"没有挡路物",
        # 车在人还 295cm 时就宣布 arrived。返回 None, 由调用方按保守方式处理。
        return None
    blk = r["blocker"]
    if person_bbox is not None:
        pb = person_bbox
        if blk["x1"] >= pb[0] - 40 and blk["x2"] <= pb[2] + 40 and pb[3] >= FRAME_H - 60:
            log.info("挡路物就是人本身（框盖住它且脚已出画面）-> 不算遮挡")
            return False
        # 上面的条件在 50cm 处永远不成立: 那时人的脚在约第 349 行, 够不到 420 行。
        # 改用深度区分 —— 挡路物的深度和人的视觉估距一致, 测到的就是人自己。
        # (2026-12-18 16:25 实跑: 因为这个, 车连续 7 次把"人"当挡路物, 绕满 150 秒没到人面前)
        d_p = FX * PERSON_W_CM / max(1.0, float(pb[2] - pb[0]))
        dz = abs(float(blk["Z_cm"]) - d_p)
        if dz <= 20.0:
            log.info(f"挡路物深度 {blk['Z_cm']:.0f}cm ≈ 人的视觉距离 {d_p:.0f}cm "
                     "-> 就是人本身, 不算遮挡")
            return False
        # 模糊区间(20~35cm): 藏在人前面的箱子、和站得近的人, 几何上分不开。
        # 2026-12-18 16:43 实跑: 人 71cm、挡路物 48cm, 差 23cm -> 被当障碍又绕一次。
        # 只有这个区间才问一次云端语义(2~6 秒), 让它回答"这是腿还是箱子"。
        bw_cm = (blk["x2"] - blk["x1"]) * float(blk["Z_cm"]) / FX
        in_person = blk["x1"] >= pb[0] - 20 and blk["x2"] <= pb[2] + 20
        if bw_cm < 12.0 and in_person:
            # 只有半条腿那么宽、又整个落在人的框里 -> 就是腿, 不必问云端
            log.info(f"挡路物只有 {bw_cm:.0f}cm 宽且落在人框内 -> 判为人的腿, 不算遮挡")
            return False
        if dz <= 35.0:
            if cli is not None:
                try:
                    out = cli.ask_legs(img) or {}
                    if out.get("legs") is True:
                        log.info(f"云端判定: 车头正前方是人的腿（{out.get('what', '')}）-> 不算遮挡")
                        return False
                    log.info(f"云端判定: 车头正前方是物体（{out.get('what', '')}）-> 按挡路物处理")
                    return True
                except Exception as e:
                    log.warn(f"云端语义判定失败({type(e).__name__}) -> 回落到本地保守规则")
            log.info(f"挡路物 {blk['Z_cm']:.0f}cm vs 人 {d_p:.0f}cm, 差 {dz:.0f}cm "
                     "在模糊区间且无法确认 -> 保守按挡路物处理")
    return True


def passed_obstacle(img, side, us_cm, log, person_bbox=None, perc=None):
    """绕行 + 直行 10cm 之后, 确认上一个挡路物是否真的从画面里让开了(用户 2026-12-18 定的判据)。

    side: 挡路物现在所在的那一侧。绕左边通道 => 挡路物在 right; 反之在 left。
    判据(满足其一即算越过):
      1) 判定侧 25~70cm 处已经没有块, 或者块的内边贴到画面最外侧 PASS_EDGE_PX(24px) 以内;
      2) 块的内边横向离开车轴 PASS_LAT_CM(12cm) 以外 —— 车直行压不到它。
         用户 2026-12-20: 只认 24px 出画太严, 车要一路开到障碍物旁边才判得出来。
         更近(<25cm)的一律不算: 那是车体自己(用户 2026-12-18 确认画面底部近景带就是车体)。

    不用"±45° 线"也不用"横向余量 9cm": 前者等价于要求横向偏移 >= 前向距离, 35cm 处
    得偏出 35cm, 接地带内边(含箱子阴影)只有 25cm, 永远判"未越过" -> 每轮必补走 3 次;
    后者太宽 —— 块还占着画面右边一大片时就说"越过了", 用户 2026-12-18 看调试图否掉。
    返回 (passed, 说明文字)。
    """
    try:
        from corridor import (depth_map, fit_ground, contact_runs,
                              FX as C_FX, CAM_H_CM)
    except Exception as e:
        log.warn(f"越过判定: 深度模块加载失败({type(e).__name__}: {e}) -> 按已越过处理")
        return True, "深度模块不可用"

    cx = FRAME_W / 2.0
    try:
        dep = depth_map(img)
        horizon, _, mask = fit_ground(dep, us_cm if us_cm and us_cm > 0 else 91.0)
        runs = contact_runs(mask)
    except Exception as e:
        log.warn(f"越过判定: 深度计算异常({type(e).__name__}: {e}) -> 按已越过处理")
        return True, "深度计算异常"

    near = []
    for r in runs:
        x1, x2 = r["x1"], r["x2"]
        if x2 <= cx and side == "right":
            continue                                        # 整块在中线左侧, 不在判定侧
        if x1 >= cx and side == "left":
            continue                                        # 整块在中线右侧, 不在判定侧
        # 块的边里离中线最近的那一列; 跨中线的块(比如正前方横放的一双鞋)取中线本身,
        # 否则 x1 <= cx <= x2 时会取到最外侧那条边, 整块被当成"中线另一侧"漏掉
        x_near = min(max(cx, float(x1)), float(x2))
        y = float(np.median(r["lows"]))
        z = C_FX * CAM_H_CM / max(3.0, (y - horizon))
        if z > PASS_NEAR_CM:
            continue                                        # 远处的墙/家具不算遮挡
        if z < PASS_MIN_CM:
            continue                                        # 车体自身/镜头正下方, 不是障碍
        if person_bbox is not None:
            ov = min(r["x2"], person_bbox[2]) - max(r["x1"], person_bbox[0])
            if ov > 0.6 * max(1.0, float(r["x2"] - r["x1"])):
                continue                                    # 这块就是人的腿/身体, 不算遮挡
        X = (x_near - cx) / C_FX * z         # 横向偏移(cm, 车右为正)
        near.append((r, z, X, x_near))

    # "完全消失在画面里"才算越过: 块的内边已经贴到画面最外侧才算它出去了
    def out_of_frame(xn):
        return xn >= FRAME_W - PASS_EDGE_PX if side == "right" else xn <= PASS_EDGE_PX

    # 或者"离开车身": 内边横向已经在车轴 PASS_LAT_CM 以外, 车直行压不到它
    def lat_clear(x_cm):
        return abs(x_cm) >= PASS_LAT_CM

    inside = [t for t in near if not (out_of_frame(t[3]) or lat_clear(t[2]))]
    passed = not inside
    detail = "；".join(f"{z:.0f}cm/X={X:+.0f}cm/x={int(x)}" +
                      ("" if out_of_frame(x) or lat_clear(X) else "(未离开车身)")
                      for _, z, X, x in near) or "该侧无近处物体"

    # 调试图: 画面最外侧的"出画带" + 物体掩膜 + 判成"还没出画"的块(红)
    try:
        vis = img.copy()
        tint = np.zeros_like(vis)
        tint[mask > 0] = (0, 0, 255)
        vis = cv2.addWeighted(vis, 1.0, tint, 0.40, 0)
        for xx in (int(PASS_EDGE_PX), int(FRAME_W - PASS_EDGE_PX)):
            cv2.line(vis, (xx, 0), (xx, FRAME_H), (0, 200, 255), 2)
        for r, _z, X, x in near:
            col = (0, 220, 120) if (out_of_frame(x) or lat_clear(X)) else (0, 0, 255)
            y = int(np.median(r["lows"]))
            cv2.rectangle(vis, (r["x1"], y - 2), (r["x2"], y + 2), col, 2)
        cv2.putText(vis, f"{side} out-of-frame {PASS_EDGE_PX:.0f}px / lat {PASS_LAT_CM:.0f}cm "
                         f"{'PASS' if passed else 'BLOCKED'}",
                    (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 120), 2)
        d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "frames")
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, "pass_%s_%s.jpg" % (side, time.strftime("%H%M%S"))), vis)
    except Exception as e:
        log.warn(f"越过判定: 调试图保存失败({type(e).__name__})")

    log.info(f"越过判定({side} 侧): {'已越过' if passed else '未越过'} "
             f"判定侧 25~{PASS_NEAR_CM:.0f}cm 近处物体: {detail}")

    # 大模型对照(只记日志): 图上先画出画面两侧的"出画带", 让模型只答"判定侧还有没有没出画的实体"
    if perc is not None and getattr(perc, "client", None) is not None:
        try:
            ov = img.copy()
            for xx in (int(PASS_EDGE_PX), int(FRAME_W - PASS_EDGE_PX)):
                cv2.line(ov, (xx, 0), (xx, FRAME_H), (0, 220, 255), 3)
            cli = VlmClient(perc.client.api_key, base_url=perc.client.base_url,
                            model=perc.client.model, timeout=6.0)
            out = cli.ask_blocked(ov)
            if out and "_error" not in out:
                log.info(f"越过判定 大模型对照: blocked={out.get('blocked')} "
                         f"what={out.get('what', '')!r}")
            else:
                log.warn(f"越过判定 大模型不可用: {(out or {}).get('_error', '无返回')}")
        except Exception as e:
            log.warn(f"越过判定 大模型调用异常({type(e).__name__}: {e})")

    return passed, detail


CMD_ODO_CM = 0.0    # 前进里程累计(cm): 只统计 forward_cm 实际走掉的, 用于"视觉记忆+里程"估算距离


def forward_cm(car, cm, log=None, stop_us=None, cap_s=8.0, probe_s=0.25, slow_us=None):
    """高速档直行约 cm 厘米(附固件看门狗补发 + 超声闭环)。

    实测约束: 高速档 30.8cm/s、起步延迟 1.25s -> 时长 = DEAD_S + cm/HIGH_V;
    固件 watchdog 2000ms, 不补发 /forward 车只走 2 秒就停, 所以每 0.5s 补发一次。
    stop_us: 车头超声小于该值提前停(斜行/越障时保命); 返回 True 表示提前停了。
    probe_s: 运动中的超声读取间隔(秒)。0.25s 在 20cm/s 下等于盲走 5cm, 斜行要更密。
    slow_us: 超声进到该距离以内就转"点刹"——一小段一小段走, 每段停下读一次超声,
             这样不会因为一次 0.25s 的盲走就贴上去。
    """
    dur = min(cap_s, DEAD_S + max(0.0, cm) / HIGH_V)
    car.get("slowoff")
    # 起步前先读一次: 已经贴到 8cm 以内就不许再往前
    _u0 = car.us_fresh()
    if _u0 is not None and 0 < _u0 <= HARD_STOP_US and cm > 0:
        if log is not None:
            log.warn(f"直行 {cm:.0f}cm 被拦: 超声 {_u0:.0f}cm <= {HARD_STOP_US:.0f}cm")
        return True
    t0 = time.time()
    t_end = t0 + dur
    early = ""
    pulsing = False
    _last_good = time.time()          # 最近一次有效超声读数的时刻
    while True:
        left = t_end - time.time()
        if left <= 0.1:
            break
        if pulsing:
            # 点刹: 每段 200ms(≈4cm) 走完立刻停车, 停稳再读超声
            pulse_ms = 200
            car.get(f"forward?ms={pulse_ms}")
            time.sleep(pulse_ms / 1000.0)
            car.get("stop")
            time.sleep(0.12)
        else:
            # 由固件计时(/forward?ms=剩余毫秒): 每次补发都把定时器重设成"到 t_end 为止",
            # 到点由固件 millis() 停车。这样既喂了 2 秒看门狗, 又不再受 HTTP 延迟影响
            # (主机计时实测 58cm 走成 69cm、10cm 走成 70cm; 固件计时误差只有几毫秒)。
            # 没烧新固件时 ms 参数被忽略, 退化成原来的行为(靠 finally 的 /stop 收尾)。
            r = car.get(f"forward?ms={int(max(50.0, left * 1000.0))}")
            if r.strip() == "BLOCKED":
                early = "板端超声刹车"
                break
            time.sleep(min(probe_s, left))
        # 运动时必须主动读(带坏回声过滤): 缓存的 dist_cm 会被 /forward 挤到 1~2 秒才刷新
        u = car.us_fresh()
        if u is None or u <= 0:
            # 运动中超声掉线: 0.6 秒没有有效读数就停车, 不允许闭眼走完
            if time.time() - _last_good > 0.6:
                early = "超声失效(0.6s 无有效读数)"
                break
        else:
            _last_good = time.time()
        if u is not None and 0 < u <= HARD_STOP_US:
            early = f"超声 {u:.0f}cm < {HARD_STOP_US:.0f}cm 硬停"
            break
        if stop_us is not None and u is not None and 0 < u < stop_us:
            early = f"超声 {u:.0f}cm"
            break
        if slow_us is not None and u is not None and 0 < u < slow_us:
            pulsing = True
    car.get("stop")
    time.sleep(0.3)
    # 里程累计: 提前停就按实际走掉的时间折算, 否则按指令距离
    global CMD_ODO_CM
    _el = time.time() - t0
    _moved = max(0.0, (_el - DEAD_S) * HIGH_V) if early else cm
    CMD_ODO_CM += min(float(cm), _moved)
    if log is not None:
        log.info(f"直行 {cm:.0f}cm（预算 {dur:.1f}s，实际 {time.time() - t0:.1f}s）"
                 f"-> 超声 {car.dist_cm:.0f}cm" + (f"，提前停: {early}" if early else ""))
    return bool(early)


def _us_ok_to_advance(car, log):
    """直行 PASS_CLEAR_CM 之前的安全门(用户 2026-12-19 定): 先读一次超声,

    已经 <= PASS_US_MIN_CM 就不再前进, 返回 False。实车 2026-12-19:
    第 6 步前已经贴到 2cm 还硬走 10cm, 只会往新的近处物体上顶。
    """
    u = car.us_fresh()
    if u is not None and 0 < u <= PASS_US_MIN_CM:
        log.warn(f"直行 {PASS_CLEAR_CM:.0f}cm 前超声 {u:.0f}cm <= {PASS_US_MIN_CM:.0f}cm"
                 f" -> 终止直行")
        return False
    return True


def exit_to_remote(car, log):
    """退出寻人, 切回普通遥控监控模式(用户 2026-12-18 定)。

    停车 -> 云台降回低位 -> 恢复高速档 -> 关看门狗(遥控时不该被 2s 掐) -> 关超声(省下
    pulseIn 阻塞)。之后主循环只是原地睡, 不再抓拍、不再读 /status、不再下发运动指令。
    """
    car.get("stop")
    car.get("ytdown")
    time.sleep(1.0)
    car.get("ytstop")
    car.get("slowoff")
    car.get("watchdog?ms=0")
    car.get("us?on=0")
    log.warn("已切回普通遥控监控模式: 云台已降下, 不再下发任何指令")


def nav_to_person(car, model, log, perc=None, device="cpu"):
    """从"已锁人"开始朝目标直行, 每 10 秒拍一次照重新锁定并对准。

    返回:
        "arrived"  停在目标面前 50cm(已抬云台)
        "avoid"    50cm 处判定为障碍 -> 情况二(当前先停车等待)
        "lost"     沿途丢人
    """
    def snap():
        for _ in range(3):
            f = car.snap()
            if f is not None:
                return f
            car.drive("stop")
            time.sleep(0.2)
        return None

    def detect(img):
        r = model.predict(img, imgsz=640, conf=0.40, verbose=False, device=device)[0]
        b = select_person(r, None)
        return None if b is None else (float(b[0]), float(b[1]), float(b[2]), float(b[3]))

    def align_once(img):
        """一拍一对准: 拍照 -> 判偏差 -> 超死区就转一步 -> 再拍一张确认"""
        b = detect(img)
        if b is None:
            return None, None
        err = (b[0] + b[2]) / 2.0 - FRAME_W / 2.0
        if abs(err) > DEADBAND_EXIT_PX:
            side = "left" if err < 0 else "right"
            ms = int(min(500.0, max(60.0, turn_ms(abs(err) / 6.17, side))))
            log.info(f"寻路对准 {side} ms={ms} (err={err:+.0f}px)")
            car.get(f"{side}?ms={ms}")
            time.sleep(ms / 1000.0 + 0.30)
            time.sleep(0.35)
            img2 = snap()
            if img2 is not None:
                b2 = detect(img2)
                if b2 is not None:
                    b = b2
                    err = (b[0] + b[2]) / 2.0 - FRAME_W / 2.0
        return b, err

    def us_min():
        u = car.dist_cm
        return u if u > 0 else 999.0

    too_near = 0
    judge_retry = 0
    attempt = 0               # 50cm 判定轮次(0=刚到, 1=后退过10cm, 2=后退过20cm)
    vis_mem = None            # 上次判定时视觉算出的人距离(本地框), 用于"视觉+里程"估算
    global CMD_ODO_CM
    pre_adv_next = False      # 上一次被"补走保护"退回主循环 -> 下一次避障要先直行 10cm
    while True:
        # 每拍先取一次"实时且过滤过坏回声"的超声, 下面所有分支都用它,
        # 不再用缓存的 car.dist_cm(运动时会被 /forward 挤到 1~2 秒才刷新)
        u_now = car.us_fresh()
        if u_now is None or u_now <= 0:
            u_now = us_min()
        if u_now is None or u_now <= 0 or u_now >= 900:
            # 2026-12-20 18:54 实车事故: 超声掉线返回 -1, 被当成 999cm 一路直行 8 秒
            # 冲到离人 2cm 才被恢复的读数拦下。999 是 us_min() 的"没读数"哨兵, 同样无效。
            log.warn("超声无有效读数 -> 停车重试（不盲走）")
            car.get("stop")
            for _ in range(3):
                time.sleep(0.4)
                u_now = car.us_fresh()
                if u_now is not None and u_now > 0:
                    log.info(f"超声恢复: {u_now:.0f}cm")
                    break
            if u_now is None or u_now <= 0 or u_now >= 900:
                log.warn("超声连续失效 -> 停止寻路（宁停不撞）")
                return "lost"
        # 视觉记忆 + 里程推算(用户 2026-12-20): 人坐在椅子上时, 9cm 高的超声波束
        # 可能从人腿下方穿过打到远处墙(读数 100cm+), 车就一直往前走, 明明已经到位
        # 也没法停。所以记住"上次判定时人有多远", 用指令里程推算现在还剩多少;
        # 推算值进到判定距离就直接进判定, 不再等超声。
        if vis_mem is not None and u_now > STOP_AT_CM + 4.0:
            _est = vis_mem - CMD_ODO_CM
            if _est <= STOP_CM:
                log.info(f"视觉记忆: 上次 {vis_mem:.0f}cm - 已走 {CMD_ODO_CM:.0f}cm "
                         f"= {_est:.0f}cm <= {STOP_CM:.0f}cm, 超声却是 {u_now:.0f}cm"
                         f" -> 按视觉到位, 进判定")
                u_now = STOP_CM
        # 1) 走到判定点之前: 高速档直行。
        # 三个实测约束(缺一个就走不对):
        #   - 固件 watchdog 2000ms 会掐掉指令, 所以段内每 0.5s 补发一次 /forward;
        #   - 高速档实测 31.8cm/s、无启动延迟(6 段重测), 段长按此预算, 计时交给固件 /forward?ms=;
        #   - 段内就用超声闭环: 一进判定距离立刻停, 不靠时间猜。
        # 判定窗 40~60cm(STOP_AT_CM+4 为上限): 58cm 处若按"us>56 就走"会每轮只走 2cm,
        # 电机死区推不动、超声读数不变 -> 实测死循环 150 秒(2026-12-18 01:37 那次)。
        if u_now > STOP_AT_CM + 4.0:
            d_now = u_now
            aim = STOP_AT_CM + 2.0          # 瞄 58cm, 落在判定窗中央
            step = max(8.0, d_now - aim)     # 至少 8cm: 再短推不动车
            log.info(f"寻路直行 高速档（超声 {d_now:.0f}cm 起步, 停在 {aim:.0f}cm）")
            forward_cm(car, step, log, stop_us=aim)
            car.get("slowon")                 # 对准/后退仍旧低速档
            time.sleep(0.2)
            if us_min() <= STOP_AT_CM + 4.0:
                continue                      # 已经到判定距离, 直接去判定
            img = snap()
            if img is None:
                log.warn("寻路抓拍失败 -> 停止寻路")
                return "lost"
            b, err = align_once(img)
            if b is None:
                log.warn("直行 10 秒后没检出人 -> 停止寻路")
                car.get("ytdown"); time.sleep(1.0); car.get("ytstop")
                return "lost"
            log.info(f"直行检查点: 人 {int(b[2]-b[0])}px err={err:+.0f}px")
            continue

        # 1.5) 判定点要求超声 40~58cm: 贴得更近时先退出来再判。
        # 原来只有上界(us<=50 就判), 实测出现过超声 16cm 就"到达 50cm"的帧,
        # 通道判定在 13cm 上算出 0.4/0.5cm 的假数字(那一整套是按 40~55cm 标定的)。
        if u_now < STOP_CM - 10.0:
            too_near += 1
            if too_near > 3:
                log.warn(f"退不到判定距离（超声 {u_now:.0f}cm）-> 停止寻路, 原地等待")
                car.get("stop")
                return "avoid"
            back_cm = max(0.0, STOP_CM - 3.0 - u_now)
            back_s = min(1.5, back_cm / 13.7)      # 低速档实测约 13.7cm/s
            log.warn(f"到得太近（超声 {u_now:.0f}cm < 40cm）-> 后退 {back_cm:.0f}cm"
                     f"({back_s:.2f}s) 到判定距离再判")
            car.get("backward")
            time.sleep(back_s)
            car.get("stop")
            time.sleep(0.4)
            CMD_ODO_CM -= back_cm            # 后退要扣里程, 否则"视觉+里程"会算得比实际近
            continue

        # 能走到这里说明距离已经落在判定窗口里 -> 计数清零。
        # 这个上限管的是"连续退不到判定距离", 不是整趟寻路总共只能退 3 次
        too_near = 0

        # 2) 到 50cm: 停车 -> 拍照 -> 判定(先低机位, 没人再抬云台; 用户 2026-12-20)
        car.get("stop")
        time.sleep(0.4)
        log.ok(f"到达 50cm（超声 {u_now:.0f}cm）-> 拍照判定（第{attempt + 1}轮"
               f"{'，云台已抬起' if attempt > 0 else '，低机位'}）")
        if attempt > 0:
            # 上一轮"没人"时已经抬起来了, 这里只补一次保证到位(幂等)
            car.get("ytup")
            time.sleep(0.2)
            car.get("ytstop")
        img = snap()
        if img is None:
            return "lost"
        # 这张是"判定是否到达"的唯一依据, 必须留档: 没存图时事后无法核对云端看错了什么
        try:
            _fdir = os.path.join(os.path.dirname(log.path), "frames")
            os.makedirs(_fdir, exist_ok=True)
            # 带时间戳再存一份: 固定名 stop50.jpg 每次实跑都会被覆盖, 已经把上一轮的
            # 回归样本(30/30 那帧)冲掉过一次, 归档必须留全
            cv2.imwrite(os.path.join(_fdir, time.strftime("stop50_%H%M%S.jpg")), img)
            cv2.imwrite(os.path.join(_fdir, "stop50.jpg"), img)
        except Exception:
            pass

        is_person, blocked = None, False
        b, pb = None, None      # 本地框 / 云端框, 两条路径给它俩赋值, 下面估距要用
        if perc is not None and getattr(perc, "client", None) is not None:
            # 云端同步问一次(2~6 秒): 面前有没有人 / 人和摄像头之间有没有东西
            try:
                out = perc.client.ask(img) or {}
                if not out or "_error" in out:
                    raise RuntimeError(out.get("_error", "空返回"))
                p = out.get("person") or {}
                is_person = bool(p.get("present"))
                pb = p.get("bbox")
                obstacles = out.get("obstacles") or []
                btw = out.get("between")
                # 以云端直接回答的 between 为准(它看得见画面, 比几何规则可靠);
                # 旧规则要求"障碍底边比人脚更低", 而 50cm 低位时人框已经贴到画面
                # 下沿(实测人框底=480), 没有任何框能更低 -> blocked 恒为 False,
                # 用户实拍里人和车之间明明有纸箱却判成了"没遮挡"
                if isinstance(btw, dict):
                    blocked = bool(btw.get("present"))
                    btw_label = str(btw.get("label") or "")
                else:
                    blocked = False           # 模型没给该字段 -> 走下面的几何兜底
                    btw_label = ""
                # 几何兜底: 障碍横向压在人身上, 且底边比人脚更靠下(更近)
                if not blocked and pb and len(pb) == 4:
                    for o in obstacles:
                        ob = o.get("bbox") if isinstance(o, dict) else None
                        if not ob or len(ob) != 4:
                            continue
                        if ob[2] > pb[0] and ob[0] < pb[2] and ob[3] > pb[3] + 4:
                            blocked = True
                            btw_label = str(o.get("label") or "")
                            break
                # 原始返回完整落日志: 事后要能核对它框了谁、框了什么、为什么这么判
                log.info("云端原始: " + json.dumps(
                    {"person": p, "between": btw, "obstacles": obstacles,
                     "summary": out.get("summary", "")},
                    ensure_ascii=False)[:600])
                log.info(f"云端判定: 有人={is_person} 中间有东西={blocked}"
                         + (f"（{btw_label}）" if btw_label else ""))
            except Exception as e:
                log.warn(f"云端判定失败({type(e).__name__}) -> 用本地兜底")
                is_person = None
        if is_person is None:
            b = detect(img)
            is_person = b is not None
            blocked = False
            log.info(f"本地兜底判定: 有人={is_person}")
            # 中间有没有东西: 本地通道判定(挡路物是否就是人本身由框位置区分)
            if is_person:
                _cli = perc.client if (perc is not None and getattr(perc, "client", None) is not None) else None
                blocked = local_blocked(img, u_now, b, log, cli=_cli)

        # 视觉估距(与主循环 STAT 的 d= 同一模型: FX*PERSON_W_CM/框宽)。
        # 到 50cm 判定点时人应当在 50cm 附近; 若视觉说人还在 85cm 外, 超声 40~60cm
        # 打到的一定是别的东西(纸箱), 不能宣布到达。
        if is_person and blocked is None:
            log.warn("通道判定说不清(不是'没有', 是测不出) -> 按有挡路物处理")
            blocked = True
        # 距离用"本地 YOLO 框"算, 不用云端框: 云端的 person.bbox 是个很松的圈
        # (2026-12-20 19:07 实测: 人站在 2m 外, 云端给 [200,150,400,450] 宽 200px,
        #  按 FX*45/200 算出 56cm -> 假到达; 同一帧本地框只有 77px = 141cm)。
        _bl = detect(img) if is_person else None
        if is_person and pb is not None and _bl is not None:
            _wc = max(1.0, float(pb[2] - pb[0]))
            _wl = max(1.0, float(_bl[2] - _bl[0]))
            if max(_wc, _wl) / min(_wc, _wl) > 1.6:
                log.warn(f"云端人框 {_wc:.0f}px 与本地 {_wl:.0f}px 差太多"
                         f" -> 距离改用本地框")
        _pb = _bl if _bl is not None else (pb if pb is not None else b)
        d_vis = FX * PERSON_W_CM / max(1.0, float(_pb[2] - _pb[0])) if _pb else 9999.0
        if _pb:
            # 框宽高比体检(用户 2026-12-19 实车: 2m 开外却判了 50cm 到达)。坐着的人 +
            # 后面的人 + 椅子会连成一个很宽很矮的框, 框宽一撑大, FX*45/框宽 就被压小。
            # 正常站着的人 高/宽 约 3.5~5, 坐下也有 2.5 以上; 低于 2.2 基本不是单个人。
            _bw = max(1.0, float(_pb[2] - _pb[0]))
            _bh = max(1.0, float(_pb[3] - _pb[1]))
            _ar = _bh / _bw
            _clipped = _pb[1] <= 3 or _pb[3] >= img.shape[0] - 3
            # 人贴到 50cm 时只剩上半身, 框又宽又矮, 用宽高比会把人判成"不像单个人"
            # -> 视觉距离作废 -> 按挡路物绕走(用户实测抱怨过)。
            # 免检的两个条件(缺一个都会误判):
            #   ① 框被画面下沿/上沿切掉 —— 人就在跟前, 全身装不下;
            #   ② 框很高(>=半个画面) 且视觉距离 <=85cm —— 上半身已占满大半个画面。
            _close_look = _clipped or (_bh >= 0.5 * img.shape[0] and d_vis <= ARRIVE_VIS_CM)
            if not _clipped and not _close_look and not (2.0 <= _ar <= 6.5):
                log.warn(f"人的框 {_bw:.0f}x{_bh:.0f}px 宽高比 {_ar:.1f} 不像单个人"
                         f" -> 视觉距离 {d_vis:.0f}cm 不可信, 不据此判到达")
                d_vis = 9999.0
        # 人坐在椅子上时云端会说"中间有椅子" -> blocked, 于是判成绕障, 车永远停不下来。
        # 视觉已经算到 85cm 以内(人就在跟前), 那个"东西"基本就是椅子/人本身 -> 判到达。
        if is_person and blocked and _pb is not None and d_vis <= ARRIVE_VIS_CM:
            log.ok(f"视觉 {d_vis:.0f}cm <= {ARRIVE_VIS_CM:.0f}cm 且有人"
                   f" -> 中间那个东西就是人/椅子, 按到达处理")
            blocked = False
        # 记住"此刻人有多远"并清零里程: 后面靠 视觉距离 - 已走里程 推算是否到位
        if is_person and 0 < d_vis < 300:
            vis_mem = d_vis
            CMD_ODO_CM = 0.0
        if is_person and not blocked and d_vis > ARRIVE_VIS_CM:
            log.warn(f"视觉人 {d_vis:.0f}cm 远于 {ARRIVE_VIS_CM:.0f}cm, "
                     f"超声 {u_now:.0f}cm 打到的是别的东西 -> 按挡路物处理")
            blocked = True
        if is_person and not blocked:
            # 有人无遮挡 = 到达。第 2/3 轮是先退过 10/20cm 的, 先把这段距离补回来
            if attempt > 0:
                car.get("ytdown"); time.sleep(0.8); car.get("ytstop")
                log.info(f"第{attempt + 1}轮: 人已确认但退过 {attempt * 10}cm"
                         f" -> 先前进 {attempt * 10}cm 再宣布到达")
                forward_cm(car, 10.0 * attempt, log, stop_us=SAFE_FRONT_CM)
                time.sleep(0.3)
            log.ok(f"已到达目标面前（判定是人且无遮挡, 视觉 {d_vis:.0f}cm, "
                   f"超声 {u_now:.0f}cm）")
            return "arrived"
        if is_person and blocked:
            log.warn("50cm 处有人但中间隔着东西 -> 情况二(避障)")
            car.get("stop")
            # 用户 2026-12-20: 降云台, 补回后退距离, 再按低机位重拍做通道判定
            car.get("ytdown"); time.sleep(0.8); car.get("ytstop")
            if attempt > 0:
                log.info(f"第{attempt + 1}轮: 有遮挡 -> 降云台后前进 {attempt * 10}cm 进绕障")
                forward_cm(car, 10.0 * attempt, log, stop_us=SAFE_FRONT_CM)
                time.sleep(0.3)
            img_re = snap()
            if img_re is not None:
                img = img_re
                u_re = car.us_fresh()
                if u_re is not None and u_re > 0:
                    u_now = u_re
            r = judge_corridor(img, u_now, log)
            side = pass_side(r) if (r and r.get("ok")) else None
            if r and r.get("chosen"):
                # 多通道: 只要有 >=车宽+余量 的缝隙, 就用它, 不再退化成"两侧都不通"
                side = "left" if r["chosen"]["center_cm"] < 0 else "right"
            if side is None and judge_retry < 2 and 0 < u_now < 70:
                # 判不出通道, 多半是箱子已经贴到车头、超出 35~60cm 标定窗。
                # 退 12cm 让它重新落回窗口再判, 比原地等 60 秒有用。
                judge_retry += 1
                log.warn(f"通道判不出(超声 {u_now:.0f}cm, 视觉人 {d_vis:.0f}cm)"
                         f" -> 后退 12cm 重判 ({judge_retry}/2)")
                car.get("backward"); time.sleep(0.42); car.get("stop"); time.sleep(0.35)
                attempt = 0          # 位置变了, 50cm 判定重新从第 1 轮算
                continue
            # 情况三: 两侧都不通 -> 原地等 1 分钟, 每 5 秒重新判定; 仍无路 -> 退出寻人
            if side is None:
                log.warn(f"两侧都不通 -> 原地等待 {WAIT_S:.0f}s, 每 {RECHECK_S:.0f}s 重判")
                t_wait = time.time()
                while time.time() - t_wait < WAIT_S:
                    time.sleep(RECHECK_S)
                    img2 = snap()
                    if img2 is None:
                        continue
                    r2 = judge_corridor(img2, car.us_fresh() or us_min(), log)
                    if r2 and r2.get("ok"):
                        side = pass_side(r2)
                        if side:
                            img, r = img2, r2
                            break
                if side is None:
                    # 1 分钟都没路: 不再原地耗着, 交回遥控 —— 停住、恢复高速档、
                    # 关看门狗(遥控时不该被 2s 掐)、关超声(省下 pulseIn 阻塞),
                    # 主循环随后只读 /status 监控, 不再下发任何运动指令
                    log.warn("1 分钟内两侧一直没有可走通道 -> 切回普通遥控监控模式")
                    exit_to_remote(car, log)
                    return "remote"
            _ch = r.get("chosen")
            if _ch:
                # 多通道: 直接瞄准选中的那条缝隙中心(可能是第 3、第 4 条)
                ch_cm = _ch["w_cm"]
                w = _ch["center_cm"]
                aim = f"第{_ch['idx']}条通道中心"
                log.ok(f"避障选边 = {side}（多通道 共 {len(r.get('gaps') or [])} 条, "
                       f"选第{_ch['idx']}条 [{_ch['left']:+.1f}..{_ch['right']:+.1f}cm] "
                       f"宽 {ch_cm:.1f}cm, 直走 {_ch['deg']:.1f}°）")
            else:
                cen = 0.5 * (r["blocker"]["X_left"] + r["blocker"]["X_right"])
                log.ok(f"避障选边 = {side}（左 {r['left_cm']:.1f}cm / 右 {r['right_cm']:.1f}cm, "
                       f"挡路物质心 {cen:+.1f}cm）")
                # 绕行几何(俯视): 车正对挡路物, D = 挡路物正面距离, W = 通道中心相对车中线的
                # 横向偏移。转角 θ = atan(W/D), 斜边 S = sqrt(D²+W²) = D/cosθ。
                ch_cm = r["left_cm"] if side == "left" else r["right_cm"]
                if ch_cm < NARROW_CM:
                    # 较窄: 对准通道中心, 两侧各留一半余量
                    w = (r["blocker"]["X_left"] - 0.5 * ch_cm) if side == "left" \
                        else (r["blocker"]["X_right"] + 0.5 * ch_cm)
                    aim = "通道中心"
                else:
                    # 很宽: 不瞄中心, 瞄挡路物边缘(画面里黑到白的那个点)外 AIM_WIDE_CM,
                    # 只保证车(12cm)能带着余量过去
                    w = (r["blocker"]["X_left"] - AIM_WIDE_CM) if side == "left" \
                        else (r["blocker"]["X_right"] + AIM_WIDE_CM)
                    aim = f"边缘外 {AIM_WIDE_CM:.0f}cm"
            d_blk = max(20.0, r["blocker"]["Z_cm"])
            # 摄像头在车体中心: 要把车尾也带过障碍正面, 正面距离用 D + 车长/2
            d_run = d_blk + CAR_LEN_CM / 2.0
            theta = math.degrees(math.atan2(abs(w), d_run))
            diag = math.hypot(d_run, abs(w))
            log.info(f"绕行几何: 通道 {ch_cm:.1f}cm -> 瞄准{aim}, "
                     f"横向 {w:+.1f}cm, 正面 {d_blk:.0f}cm -> 转 {theta:.1f}°, 斜边 {diag:.1f}cm")
            # 转角 >=30°(或上一轮是被"补走保护"退回来的): 先直行 10cm 到 B 点再转 α。
            # 用户 2026-12-18 手绘图: A 点直接斜走要转 θ; 先走到 B 点(离挡路物近 10cm)
            # 再转 α —— 正面距离短了 10cm, 斜边也短一截。α 按"同一个瞄准点"重算。
            if (theta >= DETOUR_BIG_DEG or pre_adv_next) \
                    and d_blk - DETOUR_PREADV_CM >= DETOUR_PREADV_MIN_RUN_CM:
                why_pre = "补走保护后" if pre_adv_next else f"转角 {theta:.1f}° >= {DETOUR_BIG_DEG:.0f}°"
                log.info(f"绕行: {why_pre} -> 先直行 {DETOUR_PREADV_CM:.0f}cm 再转")
                forward_cm(car, DETOUR_PREADV_CM, log, stop_us=SAFE_FRONT_CM)
                d_blk -= DETOUR_PREADV_CM
                d_run = d_blk + CAR_LEN_CM / 2.0
                theta = math.degrees(math.atan2(abs(w), d_run))
                diag = math.hypot(d_run, abs(w))
                log.info(f"绕行: 到 B 点后正面 {d_blk:.0f}cm -> 转 α {theta:.1f}°, 斜边 {diag:.1f}cm")
            pre_adv_next = False
            ms1 = turn_ms(theta, side)
            log.info(f"绕行: {side} 转 {theta:.1f}°(ms={ms1})")
            car.get(f"{side}?ms={ms1}")
            time.sleep(ms1 / 1000.0 + 0.35)
            # 斜行刹车用 25cm(用户 2026-12-19): 高速档约 20cm/s, forward_cm 每 0.25s 才读一次
            # 超声, 单次间隔就走 5cm, 6cm 阈值必然贴到才停(实车已撞上鞋)。
            # 同时把读取间隔加密到 0.08s(≈1.6cm), 进到 35cm 以内改成点刹(每 200ms 一段、停稳再读)
            early = forward_cm(car, diag, log, stop_us=DETOUR_BRAKE_CM,
                               probe_s=0.08, slow_us=DETOUR_SLOW_CM)
            other = "right" if side == "left" else "left"
            ms2 = turn_ms(theta, other)        # 反打同角度回正
            log.info(f"绕行: 反打 {theta:.1f}°(ms={ms2}) 回正")
            car.get(f"{other}?ms={ms2}")
            time.sleep(ms2 / 1000.0 + 0.35)
            if early:
                log.warn(f"斜行途中提前停（超声 {us_min():.0f}cm）-> 仍按原计划走完第 6 步")
            # 第 6 步不看是否提前停: 用户要求被打断也要直行这 10cm。
            # 它把挡路物让到身后, 否则下一轮判定时它还在车侧 40~50cm 处, 会被反复当成挡路物。
            # 但直行之前先读一次超声(用户 2026-12-19): 已经 <=10cm 就别走了, 否则只会顶上去;
            # 这一步被终止时连越过判定也一起跳过(车都没往前走, 判了也没意义)
            skip_pass = not _us_ok_to_advance(car, log)
            if skip_pass:
                log.warn("第 6 步直行被终止 -> 跳过越过判定, 直接重新锁人/回主循环")
            else:
                forward_cm(car, PASS_CLEAR_CM, log, stop_us=SAFE_FRONT_CM)
            # 第 7 步(用户 2026-12-18 定): 这 10cm 走完要确认挡路物真的到了车侧偏后。
            # 从左边通道绕过去的, 挡路物就在右侧; 判"该侧 25~70cm 的块横向还压不压车身走廊",
            # 没越过就再补 10cm 重判, 最多补 PASS_EXTRA_MAX 次(共 30cm)。
            blk_side = other          # other = 绕行通道的反侧 = 挡路物现在所在的一侧
            img3 = None
            extra = 0
            while not skip_pass:
                img3 = snap()
                if img3 is None:
                    log.warn("越过判定: 抓拍失败 -> 按已越过继续")
                    break
                # 同一帧顺手识别人: 人的腿/身体落在该侧时不能算成遮挡物
                pb3 = detect(img3)
                ok_pass, why = passed_obstacle(img3, blk_side, us_min(), log,
                                               person_bbox=pb3, perc=perc)
                if ok_pass:
                    log.ok(f"越过判定({blk_side} 侧): 已越过障碍（{why}）")
                    break
                if extra >= PASS_EXTRA_MAX:
                    log.warn(f"越过判定({blk_side} 侧): 补走 {extra} 次仍未越过（{why}）"
                             f" -> 回主循环重判")
                    break
                u_now = us_min()
                if u_now is not None and u_now < PASS_MIN_ADVANCE_CM:
                    # 车头前面已经这么近了, 再直行只会顶上新的近处物体(实车: 49->38->30->18cm),
                    # 而"新出现的近处物体"该由主循环重新避障, 不该当成"原挡路物没让开"
                    log.warn(f"越过判定({blk_side} 侧): 未越过（{why}）但超声 {u_now:.0f}cm "
                             f"< {PASS_MIN_ADVANCE_CM:.0f}cm -> 不再直行, 回主循环按新障碍物重判"
                             f"(下次避障先直行 {DETOUR_PREADV_CM:.0f}cm)")
                    pre_adv_next = True
                    break
                extra += 1
                log.warn(f"越过判定({blk_side} 侧): 未越过（{why}）-> 再直行 "
                         f"{PASS_CLEAR_CM:.0f}cm 重判（第 {extra}/{PASS_EXTRA_MAX} 次）")
                if _us_ok_to_advance(car, log):
                    forward_cm(car, PASS_CLEAR_CM, log, stop_us=SAFE_FRONT_CM)
                else:
                    log.warn("补走被终止 -> 跳过越过判定, 回主循环按新障碍物重判")
                    break
                img3 = None
            car.get("slowon")
            # 绕完必须重新锁一次人: 车身已经横移 + 前进, 旧框全部过期;
            # align_once 会重拍一张、偏差超过死区就顺手转正
            if img3 is None:
                img3 = snap()
            if img3 is None:
                log.warn("绕行后抓拍失败 -> 交给下一轮判定")
            else:
                b3, err3 = align_once(img3)
                if b3 is None:
                    log.warn("绕行后没看到人 -> 交给下一轮判定")
                else:
                    log.ok(f"绕行后重新锁定: 人 {int(b3[2] - b3[0])}px err={err3:+.0f}px")
            log.info(f"绕行完成（超声 {us_min():.0f}cm）-> 重新接近目标")
            attempt = 0              # 绕过一次后位置全变了, 50cm 判定重新从第 1 轮算
            continue

        # 3) 没人(用户 2026-12-20): 云台保持抬起, 后退 10cm 再拍再判;
        #    三轮(0/10/20cm)都没有 -> 收回云台, 环视寻人
        attempt += 1
        if attempt >= 3:
            log.warn("三轮(0/10/20cm)抬云台判定都没看到人 -> 云台收回, 重新环视寻人")
            car.get("ytdown"); time.sleep(1.0); car.get("ytstop")
            return "lost"
        log.info(f"50cm 处没看到人（第{attempt}轮）-> 抬云台, 保持抬起后退 10cm 再拍再判")
        car.get("ytup"); time.sleep(0.6); car.get("ytstop")
        time.sleep(0.2)
        car.get("backward")
        time.sleep(10.0 / 13.7)
        car.get("stop")
        time.sleep(0.4)
        CMD_ODO_CM -= 10.0               # 后退 10cm 要从里程里扣掉



def draw_hud(frame, state, box, err, dist, fps, cmd, deadband=DEADBAND_PX, cbox=None,
             obs=None):
    """画面上的三条竖线: 中间是画面中心(对准目标), 左右两条是当前生效的对准死区。
    deadband 必须跟随实际决策用的值, 否则云模式下画的 45px 和真正用的 90px 对不上。"""
    img = frame.copy()
    if box is not None:
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 120), 2)
    # 云端辅助框画紫色(仅作语义参考, 不参与控制), 与 YOLO 绿框位置对比一目了然
    if cbox is not None:
        cx1, cy1, cx2, cy2 = [int(v) for v in cbox]
        cv2.rectangle(img, (cx1, cy1), (cx2, cy2), (200, 80, 220), 2)
        cv2.putText(img, "cloud", (cx1 + 2, max(12, cy1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 80, 220), 1)
    # 障碍物: 本地 YOLO 全类检出 + 云端补漏, 每个框都标出类别名
    if obs:
        for i, (nm, _cf, ox1, oy1, ox2, oy2) in enumerate(obs[:12], 1):
            cv2.rectangle(img, (int(ox1), int(oy1)), (int(ox2), int(oy2)), (0, 180, 255), 1)
            # cv2.putText 画不了中文(会变成 ?), 云端的中文类别用 C1/C2 编号代替,
            # 具体名字在日志里; YOLO 的英文类名直接用
            label = str(nm)
            if not label.isascii():
                label = "C%d" % i
            cv2.putText(img, label[:10], (int(ox1) + 2, max(11, int(oy1) - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 180, 255), 1)
    mid = FRAME_W // 2
    cv2.line(img, (mid, 0), (mid, FRAME_H), (150, 150, 150), 1)
    for x in (mid - deadband, mid + deadband):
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
    # 新的环视节奏: 连续 3 张照片都没人才判定"人丢了", 然后先原地拍第一张(不转)
    b.step(0.0, False, 0, 999, -1)      # miss=1, 保持上一动作
    b.step(0.4, False, 0, 999, -1)      # miss=2, 保持
    check("连续3张无人 -> 进搜索(先拍第一张)",
          b.step(0.8, False, 0, 999, -1), "SEARCH", "stop")
    check("第一张无人 -> 转72°", b.step(1.2, False, 0, 999, -1), "SEARCH", "right")
    # 环视途中认出人: 必须立刻终止环视(计数清零)并转向目标。
    # 第 1 帧用于退出环视, 第 2 帧因"连续 2 帧超门限"的防抖才真正转向
    b.step(1.5, True, -150, 250, -1)
    check("环视中识到人 -> 终止环视并转向",
          b.step(1.7, True, -150, 250, -1), "ALIGN", "left")

    b = Brain()
    b.step(0.0, True, -120, 200, -1)
    check("人在左 -> 左转", b.step(0.1, True, -120, 200, -1), "ALIGN", "left")

    b = Brain()
    b.step(0.0, True, 120, 200, -1)
    check("人在右 -> 右转", b.step(0.1, True, 120, 200, -1), "ALIGN", "right")

    b = Brain()
    check("居中且远 -> 静止不动(不再前进)",
          b.step(0.0, True, 30, 200, -1), "ALIGN", "stop")

    b = Brain()
    b.step(0.0, True, 0, 48, -1)
    check("到达 50cm -> 停住", b.step(0.2, True, 0, 48, -1), "ALIGN", "stop")
    check("人退到 160cm -> 仍然只对准不追",
          b.step(0.4, True, 0, 160, -1), "ALIGN", "stop")

    b = Brain()
    b.step(0.0, True, 0, 200, -1)
    # 丢帧保持要覆盖云端 3 秒周期: HOLD_S 秒内保持原动作, 超过 LOST_S 才转搜索
    check(f"丢人 {HOLD_S - 0.2:.1f}s -> 保持原动作",
          b.step(HOLD_S - 0.2, False, 0, 999, -1), "ALIGN", "stop")

    b = Brain()
    b.step(0.0, True, 0, 200, -1)
    b.step(4.5, False, 0, 999, -1)      # miss=1
    b.step(4.7, False, 0, 999, -1)      # miss=2
    check("连续3张无人 -> 搜索(先拍第一张)",
          b.step(4.9, False, 0, 999, -1), "SEARCH", "stop")

    b = Brain()
    b.step(0.0, True, 0, 200, -1)
    check("漏检 0.1s -> 保持原动作",
          b.step(0.1, False, 0, 999, -1), "ALIGN", "stop")

    b = Brain()
    b.step(0.0, True, 50, 200, -1)
    check("偏差 50px -> 对准", b.step(0.05, True, 50, 200, -1), "ALIGN", "right")
    check("回差: 40px 仍保持对准", b.step(0.10, True, 40, 200, -1), "ALIGN", "right")
    check("回差: 20px 收住不转", b.step(0.15, True, 20, 200, -1), "ALIGN", "stop")

    b = Brain()
    b.step(0.0, True, 0, 40, 40.0)
    check("到位 40cm -> 停住", b.step(0.05, True, 0, 40, 40.0), "ALIGN", "stop")
    b.step(0.08, True, 120, 45, 45.0)
    check("偏 120px -> 原地转正", b.step(0.10, True, 120, 45, 45.0), "ALIGN", "right")
    check("转正后 -> 停住", b.step(0.2, True, 0, 45, 45.0), "ALIGN", "stop")
    check("近距丢目标 -> 原地等", b.step(0.3, False, 0, 999, 45.0), "ALIGN", "stop")

    b = Brain()
    check("超声 15cm 单帧 -> 不误刹", b.step(0.0, True, 0, 300, 15.0), "ALIGN", "stop")
    check("超声 15cm 连续2帧 -> 绕行转向", b.step(0.05, True, 0, 300, 15.0), "ESCAPE", "right")
    check("绕行持续 -> 保持转向", b.step(0.50, True, 0, 300, 15.0), "ESCAPE", "right")
    # 绕开后先沿当前朝向让开障碍(DETOUR), 3 秒内不回头对人
    check("绕开后 -> 先让开障碍", b.step(1.20, True, 0, 300, 300.0), "DETOUR", "forward")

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
        log.ok(f"/status 正常: dist={j.get('dist')}")
        if "dist" not in j:
            log.bad("/status 缺少 dist 字段（固件版本不对）")
            ok = False
    except Exception as e:
        log.bad(f"/status 解析失败: {e} raw={txt[:80]}")
        ok = False

    r = car.get("watchdog?ms=2000")
    if r.strip() == "2000":
        log.ok("/watchdog 生效: 2000ms")
    else:
        log.bad(f"/watchdog 无响应（返回: {r[:40]}）")
        ok = False

    # 车端只负责读数据+执行指令, 所有判断都在这里做
    car.get("slowon")
    # 求稳降速: 低速档前进 PWM 108/112 -> 90/94(保持前进的 +4 差值),
    # 对应急停后 PULSE_V≈30cm/s。车端 /slowpwm 只改运行值, 不写 NVS
    car.get("slowpwm?l=90&r=94")
    car.get("stop")
    # 超声波只在避障寻人时开启: 纯遥控模式不需要测距, 关掉可省 pulseIn 阻塞
    # 和一次 25ms 的测距开销。程序退出时会 /us?on=0 关回去
    us_on = car.get("us?on=1").strip()
    if us_on.upper().startswith("US"):
        log.info(f"超声波开关: {us_on}")
    else:
        # 固件还没有 /us 接口: 测距照常工作(不影响避障), 但遥控模式下关不掉
        log.warn(f"/us 接口不存在(返回: {us_on[:30]}) —— 车上固件不是最新版, "
                 f"超声波会一直测距, 不影响寻人, 只是纯遥控时无法关闭")

    # 超声实测: 必须真的测出正数距离。
    # /us?on=1 之后要等一个采样周期(5Hz = 200ms)才有第一个读数, 所以最多轮询 1.2s。
    # 若一直是 -1, 说明 Trig/Echo 没接好或传感器没供电 —— 这时避障的物理兜底
    # 是空的, 必须报出来, 不能像以前那样把 dist=-1 也当 PASS
    us_val = -1.0
    for _ in range(6):
        time.sleep(0.2)
        try:
            us_val = float(json.loads(car.get("status")).get("dist", -1))
        except Exception:
            us_val = -1.0
        if us_val > 0:
            break
    if us_val > 0:
        log.ok(f"超声波工作正常: {us_val:.1f}cm")
    else:
        log.bad("超声波读数一直 <=0: 检查 Trig=GPIO1 / Echo=GPIO2 接线与 3.3V 供电")
        ok = False

    # 抓拍实测: /snap 是纯拍照模式唯一的画面来源, 不通等于整套感知没有输入。
    # 在自检阶段就试一次, 免得进主循环后每帧都报"抓拍失败"才发现固件没烧对
    snap_img = car.snap()
    if snap_img is not None:
        log.ok(f"/snap 抓拍正常: {snap_img.shape[1]}x{snap_img.shape[0]}")
    else:
        log.bad("/snap 不可用: 固件需包含返回 JPEG 的 /snap 接口")
        ok = False
    log.info("已设: 低速档 / 停车")
    pwm = car.get("slowpwm")
    if pwm and "/" in pwm:
        log.info(f"低速档 PWM: {pwm.strip()}（由固件标定, 上位机只发语义命令不指定 PWM）")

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
    ap.add_argument("--cloud", action="store_true",
                    help="用云端视觉大模型(到达/腿/遮挡语义判定); 有 Key 时默认就开, 见 --no-cloud")
    ap.add_argument("--no-cloud", action="store_true",
                    help="即使有 Key 也只用本地, 不调云端")
    ap.add_argument("--depth", action="store_true",
                    help="启用单目深度避障: 不认类别只量距离, 能发现 YOLO 认不出的纸箱/水壶")
    ap.add_argument("--api-key",
                    default=os.environ.get("ZHIPU_API_KEY") or os.environ.get("DASHSCOPE_API_KEY", ""),
                    help="云端模型 Key，默认读环境变量 ZHIPU_API_KEY / DASHSCOPE_API_KEY")
    ap.add_argument("--base-url", default="https://open.bigmodel.cn/api/paas/v4",
                    help="OpenAI 兼容端点，默认智谱")
    ap.add_argument("--vlm-model", default="glm-4v-flash", help="云端模型名")
    ap.add_argument("--vlm-interval", type=float, default=3.0, help="云端调用间隔(秒)")
    ap.add_argument("--vlm-timeout", type=float, default=12.0, help="单次云端调用超时(秒)")
    ap.add_argument("--no-yolo-fallback", action="store_true",
                    help="云模式下不加载本地 YOLO 兜底（省 CPU，但云端跟丢就没人）")
    args = ap.parse_args()
    # 用户要求(2026-12-20): 到达/腿/遮挡这些语义判定"该用云端就用云端"。
    # 只要有 Key 就自动开云端, 不需要每次记着加 --cloud; 想纯本地用 --no-cloud。
    if not args.no_cloud and args.api_key and not args.cloud:
        args.cloud = True
        print("[INFO] 检测到云端 API Key -> 自动启用云端语义判定（--no-cloud 可关闭）")
    # 不再建 OpenCV 显示窗口: 画面通过 /snap 抓拍 + 日志观察,
    # 少一个 imshow 线程既省 CPU, 也避免无显示环境下卡住
    args.no_show = True

    logdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    log = Log(os.path.join(logdir, time.strftime("seek_%Y%m%d_%H%M%S.log")))
    log.info(f"日志: {log.path}")
    log.info(f"参数: imgsz=640 conf=0.40(检测实际值) target={args.target}cm "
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

    # 人的框现在由本地 YOLO 给(实测 err 只有 -9px), 死区可以收紧回 60px;
    # 云端只做语义辅助, 它的框抖动不再影响对准
    brain = Brain(args.target,
                  deadband=60 if args.cloud else DEADBAND_PX,
                  deadband_exit=45 if args.cloud else DEADBAND_EXIT_PX)

    # 单目深度避障: 实测 YOLO 对纸箱 6 帧里 0 帧检出(COCO 无此类), 深度靠"凸起"发现它,
    # 294×294 输入约 270ms(3.7fps), 判定挡路/空旷侧在 5 个场景里都稳定
    depth_pc = None
    if getattr(args, "depth", False):
        try:
            from depth_obstacle import DepthPerceiver
            print("[深度] 加载 Depth-Anything-V2-Small ...")
            depth_pc = DepthPerceiver()
            if not depth_pc.ok:
                depth_pc = None
                print("[深度] 不可用, 回退到 YOLO + 云端")
        except Exception as e:
            log.warn(f"深度模块加载失败, 继续用 YOLO: {str(e)[:80]}")

    perc, model = None, None
    if args.cloud:
        # 云端视觉: 每 vlm_interval 秒把一帧发给视觉大模型, 本地光流补帧
        if not args.api_key:
            log.bad("--cloud 需要 API Key: 用 --api-key 传, 或设环境变量 DASHSCOPE_API_KEY")
            log.close()
            return 1
        print("[1/3] 云端视觉模式 ...")
        log.info(f"云端视觉: model={args.vlm_model} base={args.base_url} "
                 f"间隔={args.vlm_interval}s")
        perc = CloudPerceiver(VlmClient(args.api_key, base_url=args.base_url,
                                        model=args.vlm_model, timeout=args.vlm_timeout),
                              interval=args.vlm_interval)
        # 本地 YOLO 只做兜底: 云端 3~4 秒才给一次框, 中间靠光流跟, 跟丢就没框了
        # (实测整段检出率只有 16~19%)。云端跟丢时用本地实时检出补上, 免费且每帧都有
        if not args.no_yolo_fallback:
            if os.path.exists(args.model):
                print("[兜底] 加载本地 YOLO（云端跟丢时补框）...")
                model = YOLO(args.model)
                log.info("本地 YOLO 兜底: 仅当云端 6 秒内见过人时启用（防误检带偏）")
            else:
                log.warn(f"没找到 {args.model}，云端跟丢时无法兜底")
    else:
        # 连着小车热点时没有外网，模型必须提前落盘，否则 ultralytics 会去 GitHub 下载并卡死
        if not os.path.exists(args.model):
            log.bad(f"本地缺少权重 {args.model}；热点下无法下载，请先在联网环境放好")
            log.close()
            return 1
        print("[1/3] 加载模型 ...")
        model = YOLO(args.model)
    print("[2/3] 拍照模式: 不连接 :81 视频流, 每次动作后 GET /snap 取当前画面 ...")
    reader = None
    snaps = 0
    if args.wait:
        host = args.car.split("//")[-1].split("/")[0].split(":")[0]
        log.info(f"等待小车 {host} 上线...（车连上电脑热点后自动开始，无需按键）")
        while True:
            s = socket.socket()
            s.settimeout(1.0)
            try:
                s.connect((host, 80))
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
    deadline = (started + args.seconds) if args.seconds else 0.0   # 总超时(到达时会顺延)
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
    dist_freeze = 0.0        # 云台抬起期间的冻结距离: 仰角变了, 框宽测距整体失效
    miss_n = 0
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
    obstruct_since = 0.0     # 开始报"挡路"的时刻, 持续够久才认(见下方)
    obst_trk = ObstTracker() # 障碍多帧累积, 滤掉 YOLO 单帧误检
    last_near_log = 0.0      # 上一次打印"超声+云端仲裁"结果的时刻, 防刷屏
    last_err = None          # 上一帧的水平偏差(px), 用于限幅云端框抖动
    filt_dist = None         # 上一帧的视觉距离(cm), 用于限幅框宽抖动
                             # (注意: 不能用 last_dist, 那个变量在超声互校里已有用途)
    snap_fail = 0            # 连续抓拍失败次数(只在第一次失败时告警)
    scan_block_ts = 0.0      # 上次"环视被遮挡"处理时刻(3 秒冷却, 防重复触发)
    yolo_n = 0               # 本地 YOLO 补框的次数
    ready_n = 0              # 连续"新鲜帧"计数(预热/卡顿时不驱动电机)
    block_n = 0
    err_hist = deque(maxlen=5)  # 5 帧中值(~1秒): 3 帧压不住抖动, 状态会在 ALIGN/APPROACH 之间每 0.3s 翻一次
    d_hist = deque(maxlen=5)   # 视觉估距中值: 逐帧框宽会抖, 直接进决策就会忽远忽近
    last_vis_d = 0.0           # 最近一次有效视觉距离(丢框时短暂沿用)
    frame_sized = False
    snap_n = 0
    snap_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "frames")
    stream_dead_at = 0.0
    resting = False          # 已对准并停住: 不再抓拍, 原地待命
    resting_until = 0.0      # 到达后的原地等待截止时刻(用户 2026-12-18: 60s 后退出寻人)
    gimbal_up = False        # 云台当前是否抬起(遮挡处理时抬起, 没识到人必须收回再转)

    try:
        while True:
            # 到达后要原地等 ARRIVE_HOLD_S 再退出寻人, 所以 deadline 会在到达时顺延,
            # 否则"等待 60s"会被总超时掐断(实车 2026-12-18 18:52 只等了 33s 就被 --seconds 退出)
            if deadline and time.time() > deadline:
                log.info(f"到达 --seconds {args.seconds}s，自动退出")
                break

            # 已对准且停住: 不再抓拍。
            # 原来"停车"这个决策没有耗时, 循环就立刻回头再拍一张, 静止状态下
            # 也以 6~8fps 连拍(实测 16:55:20~16:57:48 两分半拍了一千多张),
            # 把单线程的板子压到断网。静止时一张照片就够, 不需要反复确认。
            if resting:
                # 到达后原地等 ARRIVE_HOLD_S 秒(期间不抓拍、不读状态、不下发任何指令),
                # 到点退出寻人: 云台降回低位、关看门狗/超声, 切回普通遥控监控模式
                if resting_until and time.time() >= resting_until:
                    resting_until = 0.0
                    exit_to_remote(car, log)
                    log.ok("到达后等待结束 -> 退出寻人, 已切回遥控监控模式")
                time.sleep(0.3)
                continue

            t_cycle = time.time()

            # 拍照决策: 每轮直接向车请求一张"此刻"的画面(/snap), 不再用 :81 视频流。
            # 视频流有 fb_count=3 三缓冲 + TCP 攒包, 画面滞后 100~400ms;
            # /snap 是请求即拍(约 140ms), 拿到的就是当前场景。
            # 抓拍失败就停车等, 绝不用旧画面开车
            # 抓拍: 宁可慢, 不能拿失败/模糊的数据做决策。
            # 拍不到就停车, 等 0.2s 再试, 一轮最多试 3 次
            # 环视(SEARCH)期间: 暂停 200ms 一次的 /status 轮询, 每段只主动读一次。
            # ESP32 WebServer 单线程, 轮询的 /status(约 155ms) 会排在 /snap 前面
            # 把抓拍一起挤慢(实测涨到 718ms)。README 式做法是"转完 -> 读一次超声
            # -> 拍一张", 一圈 5 段正好读 5 次。这一行在拍照前执行, 读到的是上一步
            # 转完并停稳 0.35s 后的距离, 与这一张照片严格同时刻
            # 环视第一张照片(还没转过)也要先读一次超声: 开机时可能车头正好顶着
            # 东西, 要求第一次拍照前同样做一次超声判定。last_state 为 None 即
            # 程序刚起、还没决策过, 等同于 SEARCH。
            car.poll_paused = (last_state == "SEARCH" or last_state is None)
            if car.poll_paused:
                car.read_dist_once()

            frame = None
            for _try in range(3):
                frame = car.snap()
                if frame is not None:
                    break
                car.drive("stop")
                time.sleep(0.2)
            if frame is None:
                if snap_fail == 0:
                    log.warn("抓拍连续失败 3 次，停车等待后继续重试")
                snap_fail += 1
                time.sleep(0.5)
                continue
            snap_fail = 0
            snaps += 1
            ts = time.time()
            now = ts

            # 时间预算到点就刹车: 不看有没有新帧, 帧率再低也不会冲过头
            if run_until and now >= run_until:
                car.get("stop")
                car.cmd, car.sent_at = "stop", time.time()
                run_until = 0.0

            if frame is not None and ts != last_ts:
                last_ts = ts
                if frame.shape[1] != FRAME_W or frame.shape[0] != FRAME_H:
                    # 固件实际是 QVGA(320×240), 这里的放大只是插值, 不会增加任何细节。
                    # 必须把真实采集分辨率打出来, 否则会误以为手里是 640×480
                    if frames == 0:
                        log.warn(f"视频流实际只有 {frame.shape[1]}×{frame.shape[0]}, "
                                 f"被插值放大到 {FRAME_W}×{FRAME_H} 再送检测 —— "
                                 f"放大不增加细节, 小物体仍然糊成一团")
                    frame = cv2.resize(frame, (FRAME_W, FRAME_H))

                lum = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())

                t0 = time.time()
                # 本地 YOLO 全类检测: person 用来锁人(框位置准), 其余类当作障碍物
                # 障碍物检测用的参数和锁人不同: COCO 里家具的置信度天生只有 0.3~0.5,
                # 用 0.25 阈值会漏掉一大半(实测 6 帧漏 2 帧)。降到 0.15 让候选多出来,
                # 误检交给 ObstTracker 的"连续 3 帧"投票去滤。
                # 输入分辨率回到 640: 960 能把远处小物体像素翻倍(检出率更好),
                # 但单帧推理 260ms, 加上深度后整体只有 2.5fps, 车反应慢一拍。
                # 640 约 115ms, 配合深度每 3 帧 -> 约 4.9fps。
                # 远处小物体靠云端异步补(不影响帧率)
                res = model.predict(frame, imgsz=640, conf=0.40,
                                    verbose=False, device=args.device)[0]
                box = select_person(res, last_box)
                yolo_ms = (time.time() - t0) * 1000.0
                if box is not None:
                    box = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
                obs = []                       # (名称, 置信度, x1,y1,x2,y2)
                for b in res.boxes:
                    nm = model.names[int(b.cls)]
                    if nm == "person":
                        continue
                    ax1, ay1, ax2, ay2 = [float(v) for v in b.xyxy[0]]
                    obs.append((nm, float(b.conf), ax1, ay1, ax2, ay2))

                # 云端按需调用(YOLO 框到人时完全不碰云端)。
                # 注意: CloudPerceiver.poll 内部本来就是异步线程, 不会阻塞主循环,
                # 这里的 infer=2000ms 只是云端往返统计, 不是帧耗时。
                # 按需的意义是省 API 调用、减少后台线程和主循环抢 CPU。
                # 避障不依赖云端 —— 深度负责测距, 超声负责物理兜底。
                cbox = None
                dt = yolo_ms
                # 按架构要求: 平时只跑 YOLO(锁人) + 深度(避障), 不碰云端。
                # 环视/停住阶段(SEARCH/ARRIVE)每拍都可以问云端: 远处的人只有云端语义
                # 才认得出来(用户 2026-12-20: "环视寻人也改用云端")。
                # 跟踪过程中丢框且超声很远时不调云端(下一帧 YOLO 大概率就接上了)。
                need_cloud = (box is None) and (
                    (0 < car.dist_cm < 45) or state in ("SEARCH", "ARRIVE"))
                if perc is not None and need_cloud:
                    cboxes, _ = perc.poll(frame, car.dist_cm)
                    for name, _c, x1, y1, x2, y2 in cboxes:
                        if name != "person":
                            continue
                        if (x2 - x1) < 35:      # 与本地 YOLO 同款窄框过滤
                            continue
                        if cbox is None or (x2 - x1) > (cbox[2] - cbox[0]):
                            cbox = (float(x1), float(y1), float(x2), float(y2))
                    for name, c, x1, y1, x2, y2 in cboxes:
                        if name != "person":
                            obs.append((name, float(c), float(x1), float(y1),
                                        float(x2), float(y2)))
                    dt = perc.stats["last_latency"] * 1000.0
                obstruct, free, _near = obstacle_hint(obs)
                infer_ms.append(dt)
                frames += 1
                if frames == 1:
                    fh, fw = frame.shape[:2]
                    log.info(f"视频流分辨率 {fw}×{fh}")
                    if fw < 800:
                        log.warn(f"分辨率 {fw}×{fh} 偏低: 椅子/箱子在画面里只有 20~50px, "
                                 f"YOLO 容易漏检。要更全地识别周围物体, 建议把固件的 "
                                 f"frame_size 从 FRAMESIZE_VGA 改成 FRAMESIZE_SVGA(800×600)")
                if frames % 10 == 0 and obs:
                    log.stat("周围物体: " + ", ".join(str(o[0]) for o in obs[:8]))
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
                    # 中值而非 P25: 实测杂值会向下跳(164 与 51/113 交替出现, 占四成),
                    # P25 会被低值拉偏到 113, 中值仍稳定取到 164
                    us_m = vals[len(vals) // 2]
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

                # 近距离误框过滤: 0.7m 内的人框宽应 >=100px(FX*45/70≈123)。实测车贴到
                # 37cm 时出现过 38px 的窄框(框到了远处物体/反光), 被当成"人在远处、中间夹了
                # 箱子", 反复触发绕行。这种框直接丢弃, 当作本帧没检出
                if box is not None and (box[2] - box[0]) < 35:
                    box = None
                if box is not None:
                    last_box = box
                    miss_n = 0
                else:
                    miss_n += 1
                # obstruct/free 在云模式下已由 obstacle_hint 给好, 这里只清距离
                err, dist = 0.0, 999.0
                us_brain = -1.0   # 传给 brain 的超声: 不可信的读数一律传 -1(不参与判断)
                if box is not None:
                    dets += 1
                    x1, y1, x2, y2 = box
                    err = (x1 + x2) / 2.0 - FRAME_W / 2.0
                    # 【用户要求】一拍照一决策一动: 决策必须用"这一张"的偏差。
                    # 原来取最近 5 帧 err 的中值, 等于拿 5 张前的旧数据去转 ——
                    # 实测连续 3 帧都是 err=-174, 车照旧偏差连转 3 次 425ms 转过冲,
                    # 又反向转回来, 看起来就是"一直在转"
                    h_px = max(1.0, y2 - y1)
                    w_px = max(1.0, x2 - x1)
                    # 障碍判定：用"同一个人"的宽度和超声距离互校。50cm 处人宽应占大半个画面
                    # (FX*45/50 ≈ 226px)，若只有 75px，说明人在 1.5m 外，超声量到的 40cm 是
                    # 夹在中间的箱子/椅子。这个判据只比"两者差多少"，不依赖绝对标定。
                    # 不能用框高: 人一近框高就溢出画面被裁掉，估距反而虚高(老 bug)
                    d_vis = FX * PERSON_W_M * 100.0 / w_px
                    # 逐帧框宽抖得厉害: 实测人站 1.5m，估距在 105~612cm 之间跳，
                    # 直接进决策就会"一会儿到位、一会儿还远"。取最近 5 帧中值压离群值
                    d_hist.append(d_vis)
                    d_vis = sorted(d_hist)[len(d_hist) // 2]
                    # 视觉 d_vis 是到"人中心"的估距，超声测的是人的"表面"，两者天然差约一个
                    # 人身半径(25cm)。原来用 us<40 且差>40 就判障碍，实测目标 50cm 时
                    # d_vis=63/us=22(差41) 被误判成"中间夹了箱子"，反复触发绕行
                    # 这台车的超声静止时就在 38~99cm 乱跳(98.6/98.7/99.0 与 38/45/51 交替),
                    # 是地面回波+多路径, 测不了人的距离。实测人站 2 米外超声一直读 69~99,
                    # 车误判"已到位"就停了。距离改用视觉框宽, 超声只做贴脸防撞
                    # 超声与视觉互校：都换算到"人中心"后应该基本相等。实测人站 1.9m
                    # (视觉 194cm/w=82px) 时超声死读 10.5cm —— 量的是地面回波，不是人。
                    # 这种读数一律不采信。原来直接 min(dist, us+25) 把 194 压成 36，
                    # 车"瞬间到位"、抬完云台又开始绕行，一轮里 22 次从人身边逃跑
                    us_ok = 0.0 < us_m < 200.0 and abs(us_m + PERSON_R_CM - d_vis) < 40.0
                    dist = d_vis
                    # 脚已经踩到"到达线": 直接满足到达距离, 交给 Brain 的连续 2 帧判定。
                    # 近距离单目框宽估距不可用(框被画面边缘裁断、姿势变化 20%), 用脚的位置最稳
                    if y2 >= ARRIVE_BOTTOM_Y:
                        dist = min(dist, NEAR_CM - 5.0)
                    last_vis_d = d_vis
                    if us_ok:
                        us_brain = us_m   # 超声与视觉一致时才让 brain 用它做防撞判断
                    if us_ok and us_m + PERSON_R_CM < dist:
                        dist = us_m + PERSON_R_CM   # 真贴上了才用超声压一下
                    # 距离统一用视觉框宽(d_vis)：宽度全程线性，不受近距框高溢出影响
                    # 云台抬起后画面里只剩上半身(腿出画), 框变窄 -> d_vis 直接翻倍。
                    # 实测到位 64cm 抬完云台立刻读成 136cm, 车以为人还在 1.3 米外又冲上去,
                    # 然后把人跟丢。抬升期间一律用抬起前那一刻的距离
                    if lifted and dist_freeze > 0.0:
                        dist = dist_freeze
                else:
                    err_hist.clear()
                    d_hist.clear()
                    # 视觉丢框时 dist 停在 999(哨兵), brain 以为人还在远处 -> 一路前进.
                    # 实测从 d=72cm 一路冲到 9.5cm 贴脸, 是"寻人坏了"的主因.
                    # 若刚才 3 秒内还见过人且超声有效, 用超声兜底, 让 brain 按真实距离刹住
                    # 丢框时沿用上一次视觉距离(最多 3 秒)。不再用超声兜底：
                    # 这台车超声在开阔地面死读 10~30cm，拿它当距离就会"假到位"
                    if (now - brain.last_seen) < 3.0 and last_vis_d > 0:
                        dist = last_vis_d

                # 云台: 只在"已经停住且离人很近"时抬升; 抬着时绝不允许动车 —— 用户 2026-12-18 要求
                # "先降回低位才准移动"(镜头朝天时前方等于盲走)。
                if (not lifted) and (not args.dry) and box is not None and 0 < dist < LIFT_CM \
                        and brain.state == "ARRIVE":
                    dist_freeze = dist
                    car.get("ytup")
                    time.sleep(0.8)
                    car.get("ytstop")
                    lifted = True
                    d_hist.clear()
                    log.info(f"已停住且 {dist:.0f}cm -> 云台抬升 0.8s（保持人在画面内）")
                elif (not args.dry) and lifted and (
                        brain.state in ("APPROACH", "ALIGN", "SEARCH", "ESCAPE")
                        or (now - brain.last_seen > 2.5)):
                    # 原来这里等"进入移动状态满 1 秒"才降: 那 1 秒车已经带着抬起的云台走了
                    # 最多约 30cm(31.8cm/s)。改成状态一进入移动就降, 一拍都不盲走。
                    # 人走开了也要降下来, 否则一直停在"冻结距离"里不动, 再也找不到人
                    car.get("ytdown")
                    time.sleep(0.8)
                    car.get("ytstop")
                    lifted = False
                    dist_freeze = 0.0
                    d_hist.clear()
                    log.info("准备移动 -> 云台降回低位（看清前方道路）")

                # 最后一道防撞: 超声 < HARD_STOP_US(8cm) 无条件停车, 不看视觉。
                # 8cm = 测到就刹 + 滑行余量, 停住时车头离障碍还有几厘米
                if 0 < us_m <= HARD_STOP_US and cmd != "backward":
                    cmd, state = "stop", "ARRIVE"
                    brain.esc_phase = 0
                # 原地转个不停: 实测 33 秒全程 ESCAPE/DETOUR, 检出只剩 14 帧, 人转丢。
                # 要求"挡路"持续 5 秒以上才认 —— 真挡在中间的东西会一直挡着
                # 挡路判定换成本地几何(每帧都可算, 无云端延迟): 障碍比人更近
                # 且压在画面中间才算挡路。多帧累积滤掉 YOLO 的单帧误检
                # 先剔掉落在人框里的"假障碍"(人腿/手里的东西), 否则车会对着人腿绕行
                obs = [o for o in obs if not inside_person(o[2:6], box)]
                confirmed = obst_trk.update(obs)
                block = blocking_obstacle(confirmed, box)
                obstruct = block is not None
                free = free_side(confirmed)
                # 深度优先: 它不认类别, 纸箱/水壶/椅子都能发现(实测 YOLO 对纸箱 0 检出),
                # 而且能算"中间缝多宽"来决定能不能过。YOLO 的几何判定只做兜底
                # 深度单帧 270ms, 每帧都跑会把整体帧率拖到 1.6fps, 而前进时的
                # "盲走"时长就是一个帧间隔 -> 帧率越低越容易撞。
                # 每 3 帧算一次: YOLO(640,115ms) + 深度(90ms 均摊) ≈ 205ms/帧 ≈ 4.9fps。
                # 障碍不会在 3 帧(0.6s)内凭空贴脸, 漏两帧不影响安全
                # 环视(SEARCH)时不做深度: 原地转圈不需要避障, 省下的 90ms 全给 YOLO 识别
                if depth_pc is not None and frames % 3 == 0 and brain.state != "SEARCH":
                    dr = depth_pc.analyze(frame)
                    if dr is not None:
                        if dr["passable"]:
                            # 缝够宽(>=车宽+余量): 中间能过, 不绕行, 只按质心方向微调
                            obstruct = False
                            if dr["free"] != "center":
                                free = dr["free"]
                        elif dr["block"]:
                            # 中央挡着且缝过不去 -> 必须绕
                            obstruct = True
                            free = dr["free"]
                        else:
                            # 中央空但缝偏窄 -> 不主动绕, 交给超声近距离兜底
                            obstruct = False
                if obstruct:
                    if obstruct_since == 0.0:
                        obstruct_since = now
                else:
                    obstruct_since = 0.0
                # 几何判据本身误报很少, 确认时间从 5 秒缩到 1.2 秒, 反应更快
                obstruct_ok = obstruct and (now - obstruct_since) >= 1.2
                obst_n = obst_n + 1 if obstruct_ok else 0
                # 云端框在 640×480 上的水平位置抖动很大: 同一个目标 err 会从 +33
                # 直接跳到 -278(实测 22:14:56~57), 单帧跳变直接驱动转向会让车
                # 左右乱摆、状态每秒翻。按帧限幅 120px, 让转向跟着总体趋势走
                if box is not None:
                    if last_err is not None and abs(err - last_err) > 120.0:
                        err = last_err + (120.0 if err > last_err else -120.0)
                    last_err = err
                    # 距离同样限幅: 框宽抖动会让 d 从 60cm 跳到 198cm(实测),
                    # 直接喂给状态机就会 ARRIVE<->APPROACH 反复。每帧最多变 25cm,
                    # 真实的接近速度是 30cm/s, 25cm/帧(约 0.2s)不会被吃掉
                    if filt_dist is not None and abs(dist - filt_dist) > 25.0:
                        dist = filt_dist + (25.0 if dist > filt_dist else -25.0)
                    filt_dist = dist
                else:
                    last_err = None
                    filt_dist = None
                cmd, state = brain.step(now, box is not None, err, dist, us_brain,
                                        obstruct=(obst_n >= 2), us_near=us_brain,
                                        free=free)
                # 环视被遮挡处理(用户指定场景): 每转完 72° 停稳后,
                # 若超声 <=10cm, 说明摄像头被近处障碍挡住, 画面里根本看不见人。
                # 处理顺序: 后退 5cm -> 云台上抬 0.5s -> 拍一张 -> YOLO 识人
                #   识别到 -> 把框交给后续状态, 下一步进入对准/避障
                #   没识别 -> 云台降回, 继续按 72° 转
                # 遮挡优先: 只要环视期间超声 <=10cm 就先处理遮挡, 不管这一拍
                # brain 是想转还是想停。原来要求 cmd=="stop", 于是开机那一拍如果
                # 正处在"转 72°"的相位(cmd=left/right), 后退会被跳过 —— 看到的
                # 就是"先左转一下、右转一下, 之后才后退"
                # 超声 <=5cm 的读数在滤波里被判为"幻影回波"而置成 -1, 但环视阶段
                # 贴到 4~5cm 是真事(实测开机 dist=4.9)。这里补一条: us_m 无效时用原始
                # 读数判断遮挡, 否则越贴近越不处理, 车会一直顶在障碍上
                _us_block = us_m if us_m > 0 else (raw_us if 0.0 < raw_us <= 10.0 else -1.0)
                if (state == "SEARCH" and cmd in ("stop", "left", "right")
                        and 0 < _us_block <= 10.0 and now - scan_block_ts > 3.0):
                    scan_block_ts = now
                    cmd = "stop"          # 这一拍不转, 先处理遮挡
                    # 后退的目标不是"退固定5cm", 而是退到离障碍 15cm 为止。
                    # 已经贴到 7cm 就多退一点(8cm), 9.5cm 就少退一点(5.5cm),
                    # 退完距离统一是 15cm。低速档实测 13.7cm/s, 故 秒数 = 距离/13.7
                    back_cm = max(0.0, 15.0 - _us_block)
                    back_s = min(1.2, back_cm / 13.7)
                    log.info(f"环视被遮挡(超声 {_us_block:.1f}cm <= 10cm) -> 后退 {back_cm:.1f}cm"
                             f"(目标 15cm, {back_s:.2f}s) + 抬云台识人")
                    car.get("backward")
                    time.sleep(back_s)
                    car.get("stop")
                    car.get("ytup")
                    time.sleep(0.5)
                    car.get("ytstop")
                    gimbal_up = True
                    time.sleep(0.2)             # 等曝光稳定
                    _img = car.snap()
                    _hit = None
                    if _img is not None and model is not None:
                        _r = model.predict(_img, imgsz=640, conf=0.40,
                                           verbose=False, device=args.device)[0]
                        _b = select_person(_r, None)
                        if _b is not None and (_b[2] - _b[0]) >= 40:
                            _hit = _b
                    if _hit is not None:
                        box = (float(_hit[0]), float(_hit[1]),
                               float(_hit[2]), float(_hit[3]))
                        log.ok(f"抬云台后识别人 {int(_hit[2] - _hit[0])}px -> 准备避障")
                        # 认出人也得先放平再走: 抬着云台时画面里只有上半身, 前方道路看不见,
                        # 接着就要对准/接近, 等于盲走(用户 2026-12-18: 先降才能移动)
                        car.get("ytdown")
                        time.sleep(1.0)
                        car.get("ytstop")
                        gimbal_up = False
                        log.info("已识别人 -> 云台先降回低位再开始对准")
                    else:
                        # 没识到人: 必须先把云台收回低位, 再继续转 72°。
                        # 抬着云台转弯, 镜头一直朝天, 后面几段等于白拍
                        car.get("ytdown")
                        time.sleep(1.0)          # 与启动复位一致: 直接量到 1.5s 才到底
                        car.get("ytstop")
                        gimbal_up = False
                        log.info("抬云台后仍未见人 -> 云台已收回, 再继续转 72°")
                # 最后一道防撞, 必须放在 brain.step 之后覆盖它的输出:
                # 超声 <20cm 无条件停车, 不看视觉。实测视觉说 80cm、超声说 9.5cm
                # 时两者差太多被 us_ok 门控掉, 车照样 forward 撞上去
                # 超声 <25cm: 无条件停车, 不看视觉、不做判断。
                # 这是最后一道物理防撞线, 视觉/云端都有延迟, 只有超声是实时的。
                # 停车同时记录"挡在前面的是什么"(云端后台结论, 零额外延迟),
                # 只用于日志和状态标记, 不在这里做任何移动
                if 0 < us_m <= HARD_STOP_US and cmd != "backward" and state != "SEARCH":
                    cmd, state = "stop", "ARRIVE"
                    brain.esc_phase = 0
                    _lt = getattr(perc, "latest_t", 0.0) if perc is not None else 0.0
                    _l = getattr(perc, "latest", None) if perc is not None else None
                    verdict = "未知"
                    if _l is not None and (now - _lt) < 10.0:
                        _p = _l.get("person") or {}
                        if _p.get("present"):
                            verdict = "人"
                            brain.arrive = True
                        elif _l.get("obstacles"):
                            verdict = "物体"
                    if now - last_near_log > 3.0:
                        last_near_log = now
                        log.stat(f"超声 {us_m:.0f}cm < 25cm -> 停车（云端: {verdict}）")

                # 超声 20~40cm 的仲裁: 分清挡在前面的是"人"还是"物体"。
                # 云端在后台每 3 秒已经更新过 perc.latest, 这里直接读它的结论,
                # 不额外发请求, 所以完全没有延迟代价。
                # 解决的老问题: 人的腿被当成障碍, 车从人身边绕走(用户实测抱怨过)。
                # 注意鞋子也算实体障碍 —— 压上去会卡轮子, 一律绕开, 不压。
                if 20.0 <= us_m < 40.0 and perc is not None and cmd == "forward":
                    _lt = getattr(perc, "latest_t", 0.0)
                    _l = getattr(perc, "latest", None)
                    if _l is not None and (now - _lt) < 6.0:
                        _p = _l.get("person") or {}
                        if _p.get("present"):
                            # 挡路的就是人 -> 到达, 绝不绕行
                            cmd, state = "stop", "ARRIVE"
                            brain.arrive = True
                            brain.esc_phase = 0
                            if now - last_near_log > 3.0:
                                last_near_log = now
                                log.stat(f"超声{us_m:.0f}cm + 云端确认是人 -> 到达停住")
                        elif _l.get("obstacles"):
                            # 不是人 -> 实体障碍, 绕开。
                            # 用 brain.free 而不是当帧 free: 当帧 free 每帧都可能翻面,
                            # 会把上面刚锁定的绕行方向又掰回去, 锁定就失效了
                            side2 = brain.free if brain.free in ("left", "right") else "right"
                            cmd, state = side2, "ESCAPE"
                            brain.force_escape(now, side=side2)
                            if now - last_near_log > 3.0:
                                last_near_log = now
                                log.stat(f"超声{us_m:.0f}cm + 云端确认是物体 -> 绕行{side2}")

                # 低帧率抑制抖动：除安全状态外，状态切换至少驻留 0.35s，防止左/右/前逐帧翻
                if (state != last_state and last_state is not None and now - last_switch < 0.35
                        and state not in ("ESCAPE", "ARRIVE") and last_state not in ("ESCAPE", "ARRIVE")):
                    state, cmd = last_state, last_cmd
                if obstruct_ok and not last_obstruct:
                    log.warn(f"云端判定人和车之间挡着东西（画面里有障碍压在人的方向上）-> 绕行")
                last_obstruct = obstruct_ok
                last_cmd = cmd
                if state != last_state:
                    last_switch = now
                    log.info(f"状态 {last_state} -> {state}  (err={err:+.0f}px d={dist:.0f}cm "
                             f"us={us_m:.1f}cm) -> {cmd}")
                    last_state = state

                # 起步时模型预热会有 3~4 秒一帧的烂帧, 拿它去开车就会"动一下停一下"。
                # 必须连续 2 帧都是新鲜的(0.5s 内)才允许下发运动指令
                # 起步时模型预热会有 3~4 秒一帧的烂帧, 拿它去开车就会"动一下停一下"。
                # 必须连续 2 帧都是新鲜的才允许下发运动指令。
                # 阈值原为 0.5s: 帧率掉到 2fps 以下(云端+YOLO 同时占 CPU 时实测 1.4fps,
                # 帧间隔 0.7s)就永远判不新鲜 -> ready_n 卡在 1 -> 车一动不动,
                # 画面不变、框不变, err 卡在 +250 达 17 秒。放宽到 1.5s
                ready_n = ready_n + 1 if (now - ts) < 1.5 else 0
                # 必须每帧先给初值：下面 if/elif 分支里有的路径(ready_n<2 停车)
                # 不会给 blocked 赋值，接着 line 974 读它就 UnboundLocalError 崩了
                # (实车日志 2026-12-14 13:15 就是这么挂的)
                blocked = False

                if ready_n < 2 or (now - started) < 4.0:
                    # 开机先停 4 秒: 云端第一帧结果要 2~4 秒才回来。不等它就开始
                    # SEARCH 左转, 会把正前方的人直接转出画面, 然后一路转去撞墙
                    # (实测 14:29:03 开机即 left, 25 秒检出 0 帧)
                    car.drive("stop")
                elif not args.dry:
                    # 硬约束(用户 2026-12-18): 云台还在高位就绝不发运动指令。
                    # 镜头朝天时前方等于盲走, 所以这一拍只降云台、原地不动, 下一拍再走。
                    if (lifted or gimbal_up) and cmd in ("forward", "backward", "left", "right"):
                        car.get("ytdown")
                        time.sleep(0.8)
                        car.get("ytstop")
                        lifted = False
                        gimbal_up = False
                        dist_freeze = 0.0
                        d_hist.clear()
                        cmd = "stop"
                        log.info("云台还在高位 -> 先降回低位, 这一拍不移动")
                    if cmd in ("left", "right") and box is None and state != "SEARCH":
                        # 对准/到达时这一帧没检出人, brain 会保持上一帧的转向指令。
                        # 这时绝不能按"环视 72°"去转 —— 人本来就在眼前, 一转 72°
                        # 直接把人甩出画面, 下一帧又转回来, 就是"来回转好几次"的来源
                        # (实测 16:37:00/06/15 三次 ms=987~992 都发生在 ALIGN 状态)
                        cmd = "stop"
                    if cmd in ("left", "right"):
                        # 环视转向之前, 若云台还抬着, 先收回低位再转
                        if state == "SEARCH" and gimbal_up:
                            car.get("ytdown")
                            time.sleep(1.0)
                            car.get("ytstop")
                            gimbal_up = False
                            log.info("转弯前先把云台收回低位")
                        # 原先是上位机 sleep 计时: 下发请求本身要 100~400ms, 而车在
                        # ESP32 收到请求时就已经开始转, 这段网络时间被算进了通电时长,
                        # 实测 /left 请求耗时 421ms = 多转 18°, 角度随 WiFi 抖动漂移。
                        # 固件用 millis() 计时, 与网络完全无关。
                        # 转速标定: 用昨天实车两点数据(见文件头 TURN_DEG_S_LEFT/RIGHT)
                        #   左 78.0°/s  右 77.6°/s  死区 5°
                        # 像素 -> 角度: err/FX*57.3 = err/6.17 度
                        # 角度 -> 毫秒: 交给 turn_ms 按左右各自的转速换算
                        # 求稳: 对准时单次最多 500ms(约 35°), 每步转角小不转过头
                        if box is not None:
                            ms = int(min(500.0, max(60.0,
                                                  turn_ms(abs(err) / 6.17, cmd))))
                        else:
                            # 环视(没框到人): 固定转 72°, 由 turn_ms 按左右各自的
                            # 转速换算: 左 (72+5)/78 = 987ms, 右 (77)/77.6 = 992ms
                            ms = turn_ms(SCAN_STEP_DEG, cmd)
                        r_turn = car.get(f"{cmd}?ms={ms}")
                        ok_turn = bool(r_turn.strip())
                        log.info(f"转向 {cmd} ms={ms} "
                                 f"({'环视固定72°' if box is None else f'对准 err={err:+.0f}px'})")
                        if not ok_turn:
                            # 指令没送达绝不能当成"已经转过": 否则下一帧画面里 err 一点不变,
                            # 又按同样的 err 发一次同样的小角度, 越积越偏。
                            # 今天实测连发 3 次 299ms, err 始终 +116px —— 车根本没收到指令
                            log.warn("转向指令未送达(链路超时), 本拍作废, 下一拍重发")
                        car.cmd, car.sent_at = cmd, time.time()
                        if ok_turn:
                            # 只等固件自己的定时器到点停车, 不再补发 /stop。
                            # 原来这里转完 50ms 就发 stop: ESP32 是单线程, 转向请求常被
                            # 前一个 /snap 的 JPEG 编码挤后 200~300ms 才执行, 于是 stop
                            # 反而先到, 把刚起转的动作直接掐停 —— 实测 283ms 连发 5 次
                            # 画面 err 一点没变(车根本没转), 而 992ms 的大角度看起来正常
                            time.sleep(ms / 1000.0 + 0.30)
                        car.cmd, car.sent_at = "stop", time.time()
                        # 转到位后给车和摄像头一点稳定时间: 差速原地转有惯性会轻微回弹,
                        # 摄像头自动曝光/白平衡也要几帧才稳。等稳了再拍, 照片才清楚
                        time.sleep(0.35)
                        # 转完必须等停车后的新画面再决策, 别用转动中的旧帧
                        # 下一轮会重新 GET /snap 拿此刻画面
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
                        # 求稳: 盲走从 0.6s 再收到 0.4s(约 12cm)。三路感知(YOLO/
                        # 深度/云端)都有延迟, 宁可多走几步也不要长时间闭眼走
                        dur = min(0.4, max(0.06, dur))
                        car.get("forward")
                        t0 = time.time()
                        time.sleep(max(0.05, dur - (time.time() - t0)))
                        car.get("stop")
                        car.cmd, car.sent_at = "stop", time.time()
                        run_until = 0.0
                        blocked = False
                        # 走完等停车后的新画面再决策
                        # 下一轮会重新 GET /snap 拿此刻画面
                    elif cmd == "forward" and abs(err) >= 12:
                        # 只发语义转向命令(left/right), 不再用 /arc?s= 给固件指定差速 PWM。
                        # PWM 的标定归固件管, 上位机只表达"往哪边转"
                        side_turn = "left" if err * TURN_SIGN < 0 else "right"
                        blocked = car.drive(side_turn)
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

                    # 对准完成 -> 进入寻路: 朝目标直行, 每 10 秒拍照重新锁定,
                    # 到 50cm 停车判定(云端问: 有人? 中间有东西?)
                    if state == "ALIGN" and cmd == "stop" and box is not None and not resting:
                        log.ok("已对准目标 -> 进入寻路（直行到目标面前 50cm）")
                        nav_res = nav_to_person(car, model, log, perc=perc, device=args.device)
                        log.info(f"寻路结果: {nav_res}")
                        if nav_res == "lost":
                            brain.state = "SEARCH"
                            brain.search_until = 0.0
                            brain.scan_steps = 0
                            brain.last_seen = -1e9
                        elif nav_res == "remote":
                            log.warn("已切回普通遥控监控模式: 只读状态, 不再下发运动指令")
                            resting = True
                        elif nav_res == "arrived":
                            # 用户 2026-12-18: 到达后原地等 1 分钟(不读数、不动作), 再退出寻人
                            resting = True
                            resting_until = time.time() + ARRIVE_HOLD_S
                            # 总超时顺延, 保证这 60s 不会被 --seconds 提前掐断
                            if deadline:
                                deadline = max(deadline, time.time() + ARRIVE_HOLD_S + 5.0)
                            log.info(f"到达目标 -> 原地等待 {ARRIVE_HOLD_S:.0f}s"
                                     f"（期间不抓拍、不读状态、不下发指令）后退出寻人")
                        else:
                            resting = True

                if now - t_log > 1.0:
                    t_log = now
                    # 云模式补上取数成功率, 一眼看出是模型不给框还是链路问题
                    cld = ""
                    if perc is not None:
                        st = perc.stats
                        cld = f"cld={st['ok']}/{st['calls']} "
                    log.stat(f"state={state} cmd={cmd} err={err:+.0f}px d={dist:.0f}cm "
                             f"w={(box[2] - box[0]) if box is not None else 0:.0f}px "
                             f"us={us_m:.1f}/{us_near:.1f}cm lum={lum:.0f} fps={fps:.1f} "
                             f"lag={(now - ts) * 1000:.0f}ms infer={dt:.1f}ms {cld}"
                             f"{'' if car.online else '[链路中断]'}")

            elif frame is None and (now - t_log) > 2.0:
                t_log = now
                car.drive("stop")
                stream_warn += 1
                hint = "" if stream_warn < 3 else "；若浏览器开着 192.168.4.1 页面，会占住 :81 视频流，请先关掉"
                log.warn(f"视频流无数据，已停车（检查是否连到 ESP32-S3-CAR）{hint}")

            # frames 初值 0 时 0%15==0 也成立, 会拿还没赋值的 state 去画图崩掉
            if args.snap and frames > 0 and frames % 15 == 0 and snap_n < 20:
                snap_n += 1
                os.makedirs(snap_dir, exist_ok=True)
                cv2.imwrite(os.path.join(snap_dir, f"snap_{snap_n:02d}.jpg"),
                            draw_hud(frame, state, box, err, dist, fps, car.cmd,
                                     brain.deadband, cbox=cbox, obs=obs))
                log.info(f"已保存画面 {snap_n:02d} -> logs/frames/")

            if not args.no_show and frame is not None:
                vis = draw_hud(frame, brain.state, box, err, dist, fps, car.cmd,
                               brain.deadband, cbox=cbox, obs=obs)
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

            # 节流(见 MIN_CYCLE_S): 保证"停"这类零耗时决策也不会变成连拍
            gap = MIN_CYCLE_S - (time.time() - t_cycle)
            if gap > 0:
                time.sleep(gap)

    except KeyboardInterrupt:
        log.info("用户中断")
    finally:
        if not args.dry:
            car.get("stop")
            car.get("slowoff")
            car.get("watchdog?ms=0")
        dur = time.time() - started
        log.info(f"[SUM] 运行 {dur:.1f}s  帧 {frames}  平均FPS {frames / max(dur, 1e-3):.1f}  "
                 f"推理均值 {np.mean(infer_ms) if infer_ms else 0:.1f}ms  "
                 f"检出 {dets} 帧  本地补框 {yolo_n} 次  指令 {car.sent_count} 次  "
                 f"链路异常 {car.errors} 次")
        if reader is not None:
            reader.close()
        car.get("us?on=0")          # 退出寻人 -> 关掉超声波, 交回纯遥控模式
        car.close()
        if not args.no_show:
            cv2.destroyAllWindows()
        log.close()


if __name__ == "__main__":
    raise SystemExit(main())
