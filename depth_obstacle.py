#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""depth_obstacle.py —— 单目深度避障（不认识物体，只量距离）

为什么需要它：
    YOLO 用的是 COCO 80 类，里面没有"纸箱"。实测用户摆在车前的纸箱
    6 帧里 0 帧检出；把阈值降到 0.15 只会把 oven/cat 这类误检放出来。
    深度模型不回答"这是什么"，只回答"这个像素离我多远"，所以纸箱、
    椅子、塑料袋、书包 — 任何凸起都能被发现。

判定思路（纯几何，不用任何类别信息）：
    1. 只看画面下半部（车正前方能看到的地面范围）
    2. 每行的深度中值 = 这一行的"背景地面深度"
    3. 明显比背景更近的像素 = 障碍
    4. 中央区域障碍像素多 -> 挡路；左右两侧谁少 -> 往谁那边绕

速度：294×294 输入实测 242ms（4.1 fps），CPU 可跑。

用法:
    python depth_obstacle.py            # 抓 3 帧判定
    python depth_obstacle.py --n 5      # 抓 5 帧
"""

import argparse
import os
import time

import cv2
import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")     # 模型已缓存, 别去连 Hub 白等 180 秒

STREAM = "http://car.local:81/stream"
MID = "depth-anything/Depth-Anything-V2-Small-hf"

# ==================== 缝宽估算（单目地面反透视） ====================
# 地面点的图像 y 和实际距离是固定几何关系: 越靠画面下方 = 离车越近。
# 模型 d(y) = K / (y - 地平线)，K 由一次标定确定:
#   车停在人面前时, 人的框底 y=350, 实测该位置约 85cm
# 有了每行的距离, 横向像素宽度换算成厘米只需: 宽度 = 像素数 × 距离 / FX
HORIZON_Y = 240.0                        # 地平线, 相机基本水平时接近画面中心
_K_GROUND = 85.0 * (350.0 - HORIZON_Y)   # 标定常数
FX = 353.6                               # 水平焦距(由 HFOV 84.3° 算出)
CAR_W_CM = 22.0                          # 车宽
SAFE_MARGIN_CM = 5.0                     # 过缝余量


def ground_dist_cm(y):
    """地面点的图像 y -> 实际距离(cm)。y 越大地越近, 趋近地平线时趋于无穷"""
    if y <= HORIZON_Y + 2:
        return 9999.0
    return _K_GROUND / (y - HORIZON_Y)


def narrowest_gap_cm(near_half, full_h, full_w):
    """左右两块障碍之间的实际间隙(cm)。

    不能用"某一行中央的空白": 障碍不一定会延伸到画面最下面, 靠下的行整行是地面,
    会被算成"整幅宽的缝"(实测报 74~83cm, 而真实缝只有 16cm, 高估 5 倍 —— 车宽
    22cm 明明过不去却判可过)。

    正确做法: 取左块障碍的最右边界和右块障碍的最左边界, 两点之间的像素距离,
    再按障碍所在行的距离换算成厘米。
    """
    ys, xs = np.nonzero(near_half)
    if len(xs) < 20:
        return (0.0, 0.0, 0.0)
    h, w = near_half.shape
    mid = w // 2
    lx = xs[xs < mid]
    rx = xs[xs >= mid]
    if len(lx) < 10 or len(rx) < 10:
        # 只有一侧有障碍: 缝 = 从障碍边界到画面另一侧
        if len(lx) >= 10:
            gap_px = lx.max()          # 左块右边界 -> 画面右边缘
        else:
            gap_px = w - rx.min()      # 画面左边缘 -> 右块左边界
        anchor = float(xs.mean())
    else:
        gap_px = float(rx.min() - lx.max())
        anchor = float(xs.mean())
    gap_px *= (full_w / float(w))                       # 换回原图像素
    # 距离用"最靠下的障碍点"而不是平均值: 平均值会被掩膜里远处的零星像素拉远,
    # 实测用户在 60~70cm 处摆的水壶/纸箱, 质心法算成 121cm(差一倍),
    # 缝宽跟着被放大成 101cm。取 ys.max() = 离车最近的那个障碍像素
    y_orig = (float(ys.max()) + h) * (full_h / float(h * 2))
    d = ground_dist_cm(y_orig)
    return (max(0.0, gap_px * d / FX), d, y_orig)


class DepthPerceiver:
    """深度图 -> (是否挡路, 空旷侧, 中央障碍占比)"""

    def __init__(self, size=294, thresh=0.16):
        self.size = size
        self.thresh = thresh        # 比该行背景近多少算障碍(占深度动态范围的比例)
        self.ok = False
        self.ms = 0.0
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
            self.torch = torch
            self.proc = AutoImageProcessor.from_pretrained(MID)
            self.model = AutoModelForDepthEstimation.from_pretrained(MID).eval()
            self.ok = True
        except Exception as e:
            print("[深度] 加载失败, 该功能不可用:", str(e)[:120])

    def depth_map(self, frame_bgr):
        """返回 (H,W) 深度数组, 值越大越近; 失败返回 None"""
        if not self.ok:
            return None
        from PIL import Image
        t0 = time.time()
        img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        inp = self.proc(images=img, return_tensors="pt",
                        size={"height": self.size, "width": self.size})
        with self.torch.no_grad():
            out = self.model(**inp)
        d = out.predicted_depth[0].numpy().astype(np.float32)
        self.ms = (time.time() - t0) * 1000.0
        return d

    def analyze(self, frame_bgr):
        """返回 dict: block/free/center_ratio/left_ratio/right_ratio/ms/mask"""
        d = self.depth_map(frame_bgr)
        if d is None:
            return None
        H, W = d.shape
        span = max(1e-6, float(d.max() - d.min()))
        roi = d[H // 2:, :]
        # 用 25 分位而不是中值: 中值假设"这一行大部分是背景"。当障碍物和它旁边的
        # 东西加起来占该行一半以上时(实测"左白桶+右纸箱"), 中值被拉到障碍的深度上,
        # 障碍就不再"比背景近", 直接漏检。取 25 分位(该行较远的那部分)更接近真实背景
        med = np.percentile(roi, 25, axis=1, keepdims=True)
        near = (roi - med) > (self.thresh * span)        # 比背景近 = 障碍
        # 形态学滤波: 地面反光/边缘会让零星像素超阈值(实测铺满左右各一半),
        # 开运算先抹掉孤立噪点, 闭运算再把同一物体上的碎块连成块。
        # 只有"成块"的东西才算障碍, 这才是避障需要的
        nm = (near.astype(np.uint8) * 255)
        k = np.ones((5, 5), np.uint8)
        nm = cv2.morphologyEx(nm, cv2.MORPH_OPEN, k)
        nm = cv2.morphologyEx(nm, cv2.MORPH_CLOSE, k)
        near = nm > 0
        col = near.sum(axis=0).astype(np.float32)
        c0, c1 = int(W * 0.30), int(W * 0.70)     # 中央区放宽到 ±30%, 窄了容易漏掉偏一点的箱子
        # 归一化成"该区域有多少比例的行被障碍占据"
        rows = max(1, roi.shape[0])
        center = float(col[c0:c1].mean()) / rows
        left = float(col[:c0].mean()) / rows
        right = float(col[c1:].mean()) / rows
        # 中央有 8% 以上的行被遮挡就算挡路。实测纸箱在 0.07~0.16 之间波动,
        # 12% 的阈值会一半帧判"不挡", 降到 8% 再用连续 2 帧确认去抖
        block = center > 0.08
        # 障碍质心的横向位置比"左右面积比"可靠: 纸箱偏右时它整块都在中央区里,
        # 左右两半的统计都是 0, 面积比根本分不出方向。质心直接告诉我们偏哪边。
        ys, xs = np.nonzero(near)
        cx_n = float(xs.mean()) / float(W) if len(xs) > 20 else 0.5
        if block and cx_n > 0.55:
            free = "left"           # 障碍偏右 -> 往左绕
        elif block and cx_n < 0.45:
            free = "right"          # 障碍偏左 -> 往右绕
        else:
            free = "center"
        # 中央最窄缝宽(厘米) + 车能不能过
        gap_cm, gap_d, gap_y = narrowest_gap_cm(near, 480, 640)
        passable = gap_cm >= (CAR_W_CM + SAFE_MARGIN_CM)
        mask = np.zeros((H, W), np.uint8)
        mask[H // 2:, :] = (near * 255).astype(np.uint8)
        return {"block": block, "free": free, "center": center,
                "left": left, "right": right, "ms": self.ms, "mask": mask,
                "gap_cm": gap_cm, "gap_dist": gap_d, "passable": passable,
                "depth": d}


def grab(cap, w=640, h=480):
    for _ in range(10):
        ret, f = cap.read()
        if ret and f is not None:
            return cv2.resize(f, (w, h))
        time.sleep(0.05)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--stream", default=STREAM)
    ap.add_argument("--size", type=int, default=294)
    ap.add_argument("--out", default="logs/frames/depth_obst")
    args = ap.parse_args()

    print("[1/2] 加载深度模型 ...")
    dp = DepthPerceiver(size=args.size)
    if not dp.ok:
        print("模型不可用, 退出")
        return 1

    print("[2/2] 连接视频流 ...")
    cap = cv2.VideoCapture(args.stream)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    print("=== 深度避障判定 (只量距离, 不认识物体) ===")
    for i in range(args.n):
        fr = grab(cap)
        if fr is None:
            print("f%d 无帧" % i)
            continue
        r = dp.analyze(fr)
        if r is None:
            print("f%d 分析失败" % i)
            continue
        print("f%d  %5.0fms  挡路=%-2s 空旷=%-6s 中央=%.2f 左=%.2f 右=%.2f  最窄缝=%3.0fcm@%3.0fcm %s" % (
            i, r["ms"], "是" if r["block"] else "否", r["free"],
            r["center"], r["left"], r["right"],
            r["gap_cm"], r["gap_dist"], "可过" if r["passable"] else "过不去"))

        # 可视化: 左=原图+中央判定区, 右=深度图+障碍掩膜
        left_img = fr.copy()
        cv2.rectangle(left_img, (256, 240), (384, 480), (0, 220, 255), 1)
        cv2.putText(left_img, "block=%s free=%s" % ("Y" if r["block"] else "N", r["free"]),
                    (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 255) if r["block"] else (0, 220, 120), 2)
        cv2.line(left_img, (320, 0), (320, 480), (150, 150, 150), 1)

        d = r["depth"]
        dn = (d - d.min()) / max(1e-6, float(d.max() - d.min()))
        hm = cv2.applyColorMap((dn * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        hm = cv2.resize(hm, (640, 480))
        m = cv2.resize(r["mask"], (640, 480), interpolation=cv2.INTER_NEAREST)
        hm[m > 0] = (0.45 * hm[m > 0] + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
        cv2.putText(hm, "red = obstacle", (6, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imwrite("%s_%d.jpg" % (args.out, i), np.hstack([left_img, hm]))
        time.sleep(0.3)

    cap.release()
    print("已保存 %s_*.jpg (左=原图 右=深度图, 红色=判定为障碍)" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
