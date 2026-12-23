#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""corridor.py —— 用一张图 + 一次超声读数, 算出车头左右两条通道的真实宽度(cm)

思路(全部在这台相机上实测验证过):
  1. 深度模型只用来"分地面和物体", 不用它的米制尺度(它在这个场景里错 5 倍, 而且
     相对远近也不可靠: 46cm 的箱子和 2.7m 的墙读成同一个值)。
  2. 地面在深度图里是一条可拟合的曲线: 对每一列, 1/深度 与行号近似二次关系
     (针孔几何下是直线, 二次项用来吃掉模型近场的非线性)。物体站在这条曲线上方,
     "比地板往前挪了几行" 即为物体, 与模型尺度无关。
  3. 每列取"物体掩膜的最低行" = 该列与地面的接触点, 连起来就是这个物体的底线(落脚线)。
     挡路物 = 盖住画面中线、底线最低的那块; 它的底线所有点行号取中位数 = 水平线 y_c。
  4. 左右通道的对面边界: 在左右物体各自的底线上找"行号等于 y_c"的那个点(跨过这一行
     的地方线性插值)。底线走到和挡路物同一行 = 走到同一深度, 这一列才是真正卡住车的位置;
     斜着放的箱子也适用(斜面的最外一列在几米外, 不是 46cm 处的通道口)。
     靠近通道的那 60 列如果整段都平整(行号起伏 ≤10 行)且没有真正跨过 y_c —— 整段在 y_c
     上方 4 行以外(物体整个比挡路物远, 或掩膜把它和更远的东西连成一块), 或者整段压在
     y_c±4 行内(它就站在同一个深度上) —— 插值出来全是噪声, 改用离通道最近的那一列。
     通道宽度 = 中线挡路物最近的那一列 与 该点那一列 的横向差:
     X = Z(y_c) × (x−320)/FX, Z(y) = FX*H/(y−地平线)。
  5. 定标: 超声给出"车头正前方最近那个物体"的距离, 用它钉住地平线的行号,
     相机高度/俯仰变了(云台抬升、换支架)不用重新标定。
  6. 轮廓边再修一次: 深度模型沿横向把轮廓糊开 15~25 列, 用 RGB 的竖直梯度(|∂I/∂x|)
     在掩膜边界附近找真正的竖直轮廓, 只允许往物体内部修(模糊只会把物体撑大)。
     实测 scene2 右侧包装盒: 掩膜左边 455 → 真轮廓 433。
  7. 已知误差: 实测四侧都是偏窄方向 -0.4 ~ -4.2cm(深度模型把近处物体的底线往上缩
     5~9 行, 46cm 的箱子被读成 52~56cm, 使那一侧偏宽; 第 4 条的兜底把这部分拉回来)。
     判"可走"的门限里另有 SAFE_MARGIN_CM 的余量。

实测结果(卷尺量的真值, 判定四侧全对):
    scene2.jpg(超声 46.2, 中箱25cm, 左通道24cm, 右通道12.5cm):
        左 21.9cm(可走 ✓)  右 10.6cm(不可走 ✓)  结论 left
    stop50.jpg(超声 47.0, 左右各 30cm 的瓜子袋):
        左 28.6cm(可走 ✓)  右 25.8cm(可走 ✓)  结论 both
    far_low_192729.jpg(实车拍的, 超声 41.9, 瓜子袋斜放, 箱角到袋卷尺 45cm, 右侧空):
        左 45.8cm(可走 ✓)  右 44.4cm(可走 ✓)  结论 both
        —— 这一帧左箱底线整段比袋子的 y_c 高 11~17 行(它真的在更远处), 按第 4 条
           "不计入这一侧", 避免把 45cm 的通道算成 22cm 的假通道。

用法:
    python corridor.py logs/frames/scene2.jpg 46.2
"""

import os
import sys

# 必须在 import transformers/huggingface_hub 之前设置: 那两个库在导入时就把这些
# 环境变量读进常量了。
# 模型已经在本地缓存里。不设 OFFLINE 时每次启动都会先去 HuggingFace 探一遍再超时
# 重试, 实测首帧要多等 40 秒(车上是 ESP32 热点, 根本没有外网)。换机器/换模型时删掉。
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import cv2
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


FEATURE_W, FEATURE_H = 640, 480
FX = 640 / (2 * np.tan(np.radians(104.5 / 2)))     # 实测标定: 纸箱25cm@46.2cm -> FX≈248~259
CAM_H_CM = 9.0                                     # 相机镜头离地高度(实测)
CAR_LEN_CM = 20.0              # 车长(用户 2026-12-19 实测): 摄像头在车体中心, 选缝隙时把
                               # 车尾那半个车长也算进"过去要走的正面距离"
CAR_W_CM = 12.0                                    # 车实际宽度(用户实测, 不是 20)
FLOOR_BAND = (0.74, 0.98)      # 拟合地板曲线用的行带(占画面高度比例): 最靠近车的那段地板
REL_ROWS = 6                   # 比地板曲线"往前挪"超过几行算物体(地板自身残差 ~1 行)
MASK_MAX_CM = 70.0             # 只在车头 70cm 内找挡路物(再远的二次外推不可靠)
MIN_RUN_W = 10                 # 物体块最小宽度(列)
MIN_RUN_H = 6                  # 物体块最小高度(行), 滤掉毛刺
HORIZON_SLACK = 6              # 超声校准地平线时允许偏离实测值(0.63*H)的行数
SAFE_MARGIN_CM = 3.0           # 余量: 车宽 12cm, 用户定的判据是"通道 >= 15cm 才算过"
COR_MIN_CM = 35.0              # 判定只在标定过的那段距离上用(见 corridor() 的说明)
COR_MAX_CM = 60.0
BLK_MIN_CM = 25.0              # 挡路物本身也得在 25~65cm, 否则是近处杂物/远墙被当成挡路物
BLK_MAX_CM = 65.0
NEAR_MIN_CM = 10.0             # "近处旁侧"的起点深度: 比这更近的是车体自己的近景带
NEAR_MIN_COLS = 8              # 该侧近处像素少于 8 列不算(1~3 列的毛刺不让它判死)
US_BAND_ROWS = 8               # 超声反推接触行时上下允许的容差(实测近处物体底线被读高 5~9 行)
UNSEEN_CAP_CM = MASK_MAX_CM / 2.0  # 某侧一个块都没检出时的通道宽度上限(35cm)。
                               # 原来直接拿画面边缘折算, 59cm 处会得出 76.8cm 的"全空通道" —— 用户
                               # 2026-12-18 实车: 另一只鞋的掩膜断了, 右侧被判 76.8cm 可走, 车撞上去
FRAG_MIN_W = 8                 # 掩膜碎片至少要这么宽(列)才当"侧壁"; 否则挡路物边上的毛刺
                               # 会把通道压成 0.5~0.7cm, 判成"两侧都不通 -> 原地等 60s"
EDGE_NEAR_COLS = 60            # 判"该侧底线平整"时只取靠近通道的这么多列
EDGE_FLAT_ROWS = 10            # 这 60 列里底线的行号起伏 <= 这么多行, 就算平整
EDGE_BIAS_ROWS = 10            # 整段比 y_c 高过这么多行 = 物体真的更远, 这一侧不计它
LOW_OBJ_ROWS = 22              # 掩膜高度 <= 这么多行(50cm 处约 15cm)算"低矮贴地物体"(鞋/垫子)
LOW_OBJ_SEARCH_PX = 60         # 往两侧找竖直外缘的最大距离
LOW_OBJ_RATIO = 1.25           # 竖直边缘要突出到中位数的这么多倍才认
                               # (实车 2026-12-20: 34px/1.5 时拖鞋右尖没扩到, 挡路物
                               #  右缘停在 +11cm, 缝中心偏左 5cm, 车左半压在鞋尖上)
                               # (实测掩膜会把 46cm 物体的底线读高 5~9 行, 那是标定偏差,
                               #  不是真的更远; 实测 42cm 那帧左侧大箱高 11~17 行, 卷尺量
                               #  那一侧是空的, 就该按"不计入"处理)

_MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
_proc = None
_net = None


def _load():
    global _proc, _net
    if _net is None:
        _proc = AutoImageProcessor.from_pretrained(_MODEL_ID)
        _net = AutoModelForDepthEstimation.from_pretrained(_MODEL_ID).eval()
    return _proc, _net


def depth_map(img_bgr):
    proc, net = _load()
    pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    with torch.no_grad():
        out = net(**proc(images=pil, return_tensors="pt"))
    d = torch.nn.functional.interpolate(
        out.predicted_depth.unsqueeze(1), size=img_bgr.shape[:2],
        mode="bicubic", align_corners=False).squeeze().numpy()
    return np.maximum(d, 1e-3)


def floor_model(dep):
    """逐列拟合地板曲线: 1/d = c2*行号² + c1*行号 + c0。

    - 用 1/d 不用 d: 针孔模型下地板的 1/深度 与行号成直线关系, 用 1/d 就把几何问题
      变成线性拟合, 与焦距、相机高、模型尺度全部无关。
    - 要二次项: 实测这个模型在近场(13~55cm)并不线性 —— 直线外推到接触行会偏低
      7~12%, 足够把整幅画面误判成物体。加二次项后, 地板带下方 355~380 行残差回到 ~0。
    - 逐列: 模型深度在画面左右有系统性偏移(实测同一行左右差 20%), 逐列拟合吸收掉。
    """
    h, w = dep.shape
    y0, y1 = int(FLOOR_BAND[0] * h), int(FLOOR_BAND[1] * h)
    ys = np.arange(y0, y1, dtype=np.float64)
    Y = np.stack([ys ** 2, ys, np.ones_like(ys)], 1)
    Q = 1.0 / np.maximum(dep[y0:y1, :], 1e-3)
    coef, *_ = np.linalg.lstsq(Y, Q, rcond=None)
    for _ in range(3):
        res = Q - Y @ coef
        mad = np.median(np.abs(res), axis=0, keepdims=True)
        keep = np.abs(res) <= np.maximum(3.0 * 1.4826 * mad, 2e-3)
        for x in np.where(keep.sum(0) >= 8)[0]:
            coef[:, x] = np.linalg.lstsq(Y[keep[:, x]], Q[keep[:, x], x], rcond=None)[0]
    return coef


def floor_residual(dep, coef):
    """每个像素比地板曲线"往前挪了几行"。

    挡路的东西都站在地板上, 一定比同一行的地板近, 于是这个等效行数为正;
    地板自己 ~0, 墙/远处背景为负。用行数而不是米, 是为了与模型的深度尺度无关。
    """
    h, w = dep.shape
    yy = np.arange(h, dtype=np.float64)[:, None]
    pred = coef[0][None, :] * yy ** 2 + coef[1][None, :] * yy + coef[2][None, :]
    slope = np.abs(2.0 * coef[0][None, :] * yy + coef[1][None, :])
    return (1.0 / np.maximum(dep, 1e-3) - pred) / np.maximum(slope, 1e-9)


def object_mask(res, y_h, fx=FX, cam_h=CAM_H_CM, max_cm=MASK_MAX_CM):
    """等效行数 > REL_ROWS 且在地平线以下 70cm 以内 = 物体候选。

    y_cut 以上不判: 那里是墙和远处地板, 地板曲线的二次外推不可靠; 而且 70cm 外的
    挡路物等车走近再判(这个函数的用途就是 50cm 处的左右通道判定)。
    """
    y_cut = y_h + fx * cam_h / max_cm
    yy = np.arange(res.shape[0], dtype=np.float64)[:, None]
    return ((res > REL_ROWS) & (yy >= y_cut)).astype(np.uint8)


def contact_runs(mask, min_w=MIN_RUN_W, min_h=MIN_RUN_H):
    """每列取物体掩膜的最低行 = 该列与地面的接触点; 把连续列合成物体块。

    lows 保留每列自己的接触行 —— 斜着放的箱子底边是一条斜线, 左右两端的接触行
    能差十几行, 整块取中位数会把角点的深度算错(实测左侧大箱差 18 行 = 7cm)。
    """
    h, w = mask.shape
    any_col = mask.any(0)
    low = np.where(any_col, h - 1 - np.argmax(mask[::-1], axis=0), -1)
    low = np.where(mask.sum(0) >= min_h, low, -1)
    runs, cur = [], None
    for x in range(w):
        if low[x] > 0:
            if cur is None:
                cur = {"x1": x, "x2": x}
            cur["x2"] = x
        elif cur is not None:
            if cur["x2"] - cur["x1"] >= min_w:
                runs.append(cur)
            cur = None
    if cur is not None and cur["x2"] - cur["x1"] >= min_w:
        runs.append(cur)
    out = []
    for r in runs:
        lows = low[r["x1"]:r["x2"] + 1].astype(np.float64)
        out.append({"x1": r["x1"], "x2": r["x2"], "lows": lows,
                    "y": float(np.median(lows)),
                    "y1": float(np.median(lows[:4])),
                    "y2": float(np.median(lows[-4:])),
                    "w": r["x2"] - r["x1"]})
    return out


def rgb_vertical_edge(gray, x_hint, y_ref, half=26, up=46, drop=8, ratio=1.8):
    """在深度边缘附近找物体的"竖直轮廓边", 修正深度模型把轮廓横向糊开的偏差。

    只认 |∂I/∂x|: 立在地板上的物体, 它的左右轮廓是竖直边(横向亮度跳变); 而地上的影子、
    斜着看的那块侧面主要产生的是 |∂I/∂y| 的跳变, 竖直梯度很弱。实测两帧:
      - scene2 右侧包装盒: 深度掩膜左边落在 x=455, 真实轮廓在 x=433(竖直梯度 83,
        旁边的干扰峰只有 24) -> 直接把 17.7cm 的通道纠正到 12cm 量级;
      - stop50 右侧瓜子袋: 掩膜把袋子的斜面/影子一起框进去, 左边落到 x≈500,
        真实轮廓在 x=552(竖直梯度 13, 该处横向亮度 35->24)。
    峰值不够突出(物体和地板颜色太接近, 比如全黑环境)时不动, 保留深度边缘 ——
    它偏, 但不会偏得更离谱。
    """
    h, w = gray.shape
    y0 = max(0, int(y_ref) - up)
    y1 = max(y0 + 4, int(y_ref) - drop)
    dx = np.abs(cv2.Sobel(gray[y0:y1, :], cv2.CV_32F, 1, 0, ksize=3))
    prof = np.median(dx, axis=0)
    prof = np.convolve(prof, np.ones(3) / 3.0, mode="same")
    lo, hi = max(0, int(x_hint) - half), min(w - 1, int(x_hint) + half)
    if hi <= lo:
        return int(x_hint)
    seg = prof[lo:hi + 1]
    i = int(np.argmax(seg))
    return lo + i if seg[i] >= ratio * (float(np.median(seg)) + 1e-6) else int(x_hint)


def extend_low_object(mask, gray, r, max_rows=LOW_OBJ_ROWS,
                      search=LOW_OBJ_SEARCH_PX, ratio=LOW_OBJ_RATIO):
    """低矮贴地物体(鞋/垫子/浅色纸盒)按"最外缘垂直到地面"取边界(用户 2026-12-19 定)。

    深度掩膜常常只框住它的一部分(浅色贴地, 和地板深度差不多), 但它的左右外缘在 RGB
    上是很明显的竖直边。这里往两侧各找一次竖直边缘, 找到就把块扩到那里, 新增列的接触
    行用原块的中位接触行代替 —— 相当于把最外缘垂直投影到地面。
    只往外扩、不往里收, 所以是"判窄"方向。
    """
    x1, x2 = int(r["x1"]), int(r["x2"])
    rows = np.where(mask[:, x1:x2 + 1].any(1))[0]
    if rows.size == 0:
        return r
    if float(r["y"]) - float(rows.min()) > max_rows:
        return r                       # 高物体(箱子/柜子)照旧, 这条只给贴地矮物用
    y_ref = float(r["y"])
    # 搜索范围只能落在"本块边缘往外 search 像素"这一段: 原来用 hint=x2+1.5*search、
    # half=search, 实际能搜到 x2+150px(56cm 处约 34cm), 于是纸箱的右缘会被扩到
    # 旁边橙袋的左缘上(实车 15:39:12: 纸箱 0..94 被扩成 0..234, 把 31cm 的真空档吃掉,
    # 整帧判成"两侧都不通")。改成 [x2, x2+search]。
    _half = max(12, int(search) // 2)
    hint_l = max(1, int(x1) - _half)
    hint_r = min(FEATURE_W - 2, int(x2) + _half)
    nl = rgb_vertical_edge(gray, hint_l, y_ref, half=_half, up=26, drop=6, ratio=ratio)
    nr = rgb_vertical_edge(gray, hint_r, y_ref, half=_half, up=26, drop=6, ratio=ratio)
    nl = nl if nl != hint_l else x1
    nr = nr if nr != hint_r else x2
    nl, nr = min(nl, x1), max(nr, x2)
    if nl == x1 and nr == x2:
        return r
    y_mid = float(np.median(r["lows"]))
    lows = np.concatenate([np.full(x1 - nl, y_mid),
                           np.asarray(r["lows"], dtype=np.float64),
                           np.full(nr - x2, y_mid)])
    return {"x1": nl, "x2": nr, "lows": lows, "y": y_mid,
            "y1": float(np.median(lows[:4])), "y2": float(np.median(lows[-4:])),
            "w": nr - nl}


def extend_blocker_rgb(gray, x_edge, side, y_ref, max_px=60, ratio=1.2):
    """挡路物最外缘扩展: 掩膜常常只框住它的一部分(实车 2026-12-19: 右边那只鞋整只
    没进掩膜), 于是挡路物右缘停在中线上, 通道被算到鞋里面去。

    这里沿接触带往上一点的那几行, 找 x_edge 外侧的竖直亮度边: 取"第一组连续边"的
    最外侧那一条 —— 一组边对应一个物体(鞋的左边 + 右边), 用它的外缘当这个物体的边界,
    这样"鞋右边才是通道"(用户 2026-12-19 定)。只往外扩, 不往里收。
    """
    h, w = gray.shape
    y0 = max(0, int(y_ref) - 26)
    y1 = max(y0 + 4, int(y_ref) - 5)
    dx = np.abs(cv2.Sobel(gray[y0:y1, :], cv2.CV_32F, 1, 0, ksize=3))
    prof = np.median(dx, axis=0)
    prof = np.convolve(prof, np.ones(3) / 3.0, mode="same")

    if side == "right":
        lo, hi = int(x_edge) + 3, min(w - 2, int(x_edge) + max_px)
    else:
        lo, hi = max(1, int(x_edge) - max_px), int(x_edge) - 3
    if hi <= lo:
        return int(x_edge)
    seg = prof[lo:hi + 1]
    thr = ratio * float(np.median(seg) + 1e-6)
    peaks = [lo + i for i in range(1, len(seg) - 1)
             if seg[i] >= thr and seg[i] >= seg[i - 1] and seg[i] >= seg[i + 1] and seg[i] > 4.0]
    if not peaks:
        return int(x_edge)
    peaks.sort(reverse=(side == "left"))
    group = [peaks[0]]
    for p in peaks[1:]:
        if abs(p - group[-1]) <= 12:          # 12px 内算同一个物体的轮廓边
            group.append(p)
        else:
            break
    outer = max(group) if side == "right" else min(group)
    if abs(outer - int(x_edge)) < 8:
        return int(x_edge)
    return outer


def fit_ground(dep, us_cm, fx=FX, cam_h=CAM_H_CM):
    """地板曲线 + 物体掩膜 + 用超声把地平线钉住。

    超声测到的是车头正前方最近那个物体的距离, 它在画面里的接触行 y0 必须满足
    us = FX*H/(y0 − 地平线)。地平线先用实测值 0.63*H 起头, 用这条关系迭代修正,
    相机高度/俯仰变了(云台抬升、换支架)不用重新标定; 修正量限制在 ±HORIZON_SLACK 行,
    防止某一帧把远处的东西误当成"最近的物体"而把地平线带跑。
    """
    h = dep.shape[0]
    coef = floor_model(dep)
    res_map = floor_residual(dep, coef)
    y_h = 0.63 * h
    y_nom = y_h
    cx = dep.shape[1] / 2.0
    for _ in range(3):
        runs = contact_runs(object_mask(res_map, y_h, fx, cam_h))
        if not runs:
            break
        # 超声探的是车头正前方, 所以取"盖住画面中心"那块的中段接触行; 取全图最低的
        # 物体会被斜放的大箱底座(一直伸到画面底边)带偏 —— 实测会多推 9 行, 地平线
        # 从 302 冲到 312, 所有横向换算被放大约 15%。
        ref = [r for r in runs if r["x1"] <= cx <= r["x2"]]
        if not ref:
            # 画面中线那块没进掩膜: 超声打到的物体在 MASK_MAX_CM 之外(实测 91cm 处那帧),
            # 掩膜里只剩两侧更近的东西。拿它们当"正前方最近的物体"会把地平线推偏
            # (实测 304 -> 307.6, 91cm 处的行号从 328 变成 332, 距离被算成 107cm)。
            # 这种情况没有可信的标定基准, 保留名义值。
            break
        n = len(ref[0]["lows"])
        y0 = float(np.median(ref[0]["lows"][n // 3:2 * n // 3 + 1]))
        if y0 <= y_h + 5:
            break
        target = y0 - fx * cam_h / us_cm
        target = min(max(target, y_nom - HORIZON_SLACK), y_nom + HORIZON_SLACK)
        y_h = 0.5 * y_h + 0.5 * target
    return y_h, res_map, object_mask(res_map, y_h, fx, cam_h)


def corridor(img_bgr, us_cm, fx=FX, cam_h=CAM_H_CM, debug_path=None):
    """返回左右通道宽度(cm)与判定。us_cm: 车头到最近物体的超声距离。

    只在 35~60cm 的超声距离上有效: 通道判定窗(车头 70cm)、残差阈值、地平线自校
    都是按 40~55cm 标定的。实测 16cm 时算出来是 0.4/0.5cm 这种假数字, 所以直接
    拒绝判定, 让调用方先退到 45cm 左右再来问。
    """
    if not (COR_MIN_CM <= us_cm <= COR_MAX_CM):
        return {"ok": False,
                "why": f"超声 {us_cm:.0f}cm 不在标定区间 "
                       f"{COR_MIN_CM:.0f}~{COR_MAX_CM:.0f}cm, 不予判定"}
    dep = depth_map(img_bgr)
    horizon, _, mask = fit_ground(dep, us_cm, fx, cam_h)
    runs = contact_runs(mask)
    if not runs:
        return {"ok": False, "why": "没检出任何物体"}
    gray = cv2.GaussianBlur(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32),
                            (5, 5), 0)
    # 低矮贴地物体(鞋/垫子)按"最外缘垂直到地面"扩一下边界: 掩膜常只框住一部分
    runs = [extend_low_object(mask, gray, r) for r in runs]

    def Z(y):
        return fx * cam_h / max(3.0, (y - horizon))

    cx = FEATURE_W / 2.0
    # 车头正前方的"车身走廊": 车宽 12 + 余量 3 -> ±9cm。
    # 判"这块是不是挡在路上"必须用车宽换算, 不能用一个固定像素容差: 原来写的是
    # ±20px, 换成横向在 35~60cm 处只有 ±2.8~4.8cm, 连半个车宽(6cm)都不够 ——
    # 车头两侧 4~9cm 有东西时会被判成"没盖住中线", 于是当成前方无物。
    HALF_PATH_CM = CAR_W_CM / 2.0 + SAFE_MARGIN_CM

    def in_range(r):
        """这块的接触深度是否落在挡路物的标定区间(25~65cm)。"""
        z = Z(float(np.median(r["lows"])))
        return BLK_MIN_CM <= z <= BLK_MAX_CM

    def covers_path(r):
        """这块是否压住车头正前方 ±9cm 那条走廊(按它自己接触行的深度换算横向)。"""
        z = Z(float(np.median(r["lows"])))
        xl = (r["x1"] - cx) * z / fx
        xr = (r["x2"] - cx) * z / fx
        return xl <= HALF_PATH_CM and xr >= -HALF_PATH_CM

    def pick_blocker(rs):
        """挡路物 = 压住车身走廊、且离车最近的那块(底座最低)。

        候选只取自身深度在 25~65cm 的块: 车体自己在画面最底部常驻一条 12~14cm 的
        近景带(用户 2026-12-18 确认"底下那个就是车体本身"), 以前兜底 max(y) 会挑到它,
        于是整帧被判成"挡路物在 13cm 处"而拒判。
        没有块压住走廊时返回 None —— 不要退回"底座最低"的块: 那会把车头侧面
        (用户 2026-12-18 那帧: 左侧 21~38cm 的纸箱)当成挡路物, 白绕一次。
        """
        cands = [r for r in rs if in_range(r) and covers_path(r)]
        if not cands:
            return None
        return max(cands, key=lambda r: r["y"])

    def us_band_run(us_cm, band_rows=US_BAND_ROWS, gap_max=12):
        """超声反推接触行的兜底块(用户 2026-12-18 指定)。

        掩膜只保留"地平线以下 + 70cm 内"的像素, 正前方 57cm 的箱子会只剩底部一条
        断断续续的窄带(实测 78 像素), 拼不成连续块 -> contact_runs 丢掉 -> 整帧判成
        "前方无挡路物"。超声测的就是这个东西, 所以用它的读数反推接触行
        y_us = 地平线 + FX*H/us, 在 y_us ± band_rows 行内取掩膜像素的横向范围,
        允许 gap_max 列的裂缝; 取压住走廊(或离中线最近)的那一段当挡路物。
        """
        if not (0.0 < us_cm < 400.0):
            return None
        y_us = float(horizon + fx * cam_h / max(3.0, us_cm))
        y0 = int(max(horizon + 2, y_us - band_rows))
        y1 = int(min(mask.shape[0] - 1, y_us + band_rows))
        if y1 <= y0:
            return None
        band = mask[y0:y1 + 1]
        cols = np.where(band.any(0))[0]
        if cols.size == 0:
            return None
        segs, start, prev = [], int(cols[0]), int(cols[0])
        for c in cols[1:]:
            c = int(c)
            if c - prev <= gap_max:
                prev = c
            else:
                segs.append((start, prev))
                start = prev = c
        segs.append((start, prev))
        z_us = fx * cam_h / max(3.0, y_us - horizon)

        def seg_covers(s):
            xl = (s[0] - cx) * z_us / fx
            xr = (s[1] - cx) * z_us / fx
            return xl <= HALF_PATH_CM and xr >= -HALF_PATH_CM

        cand = [s for s in segs if seg_covers(s)] or segs
        x1, x2 = min(cand, key=lambda s: abs(0.5 * (s[0] + s[1]) - cx))
        lows = np.zeros(x2 - x1 + 1)
        for i, c in enumerate(range(x1, x2 + 1)):
            yy = np.where(mask[y0:y1 + 1, c] > 0)[0]
            lows[i] = (y0 + int(yy.max())) if yy.size else 0.0
        if not (lows > 0).any():
            return None
        med = float(np.median(lows[lows > 0]))
        return {"x1": x1, "x2": x2, "x1_raw": x1, "x2_raw": x2, "lows": lows,
                "y": med, "y1": float(np.median(lows[:4])),
                "y2": float(np.median(lows[-4:])), "w": x2 - x1, "from_us": True}

    # 通道宽度量在同一行上: 挡路物的底座行。挡路物是超声打到的那个, 这一行的 Z 已经
    # 用它自校过(fit_ground), 所以这一行的横向比例尺是可信的, 左右边界都在这同一行上量。
    # 只在这一行上量, 是因为物体的轮廓是斜的: scene2 左侧那个焦色大箱的右侧面是往后斜的,
    # 拿它"离中线最近的那一列"(x=188)当边界会把 24cm 的通道算成 9.6cm —— 那一列其实在
    # 86cm 深处, 不属于 46cm 处的通道口。挡路物这一行上的边界才是车头正对的通道口。
    # 正前方 70cm 内什么都没有(超声也超了)时, 掩膜里只剩两侧的家具: 拿它们当挡路物
    # 会算出一条根本不存在的"通道"(实测 91cm 那帧就误报"右 1.1cm 不可走")。
    if not any(covers_path(r) for r in runs) and us_cm > MASK_MAX_CM:
        return {"ok": False, "why": f"正前方 {MASK_MAX_CM:.0f}cm 内没有挡路物(超声 {us_cm:.0f}cm)"}

    blocker = pick_blocker(runs)
    if blocker is None:
        # 没有块压住走廊: 先用超声反推的接触行再找一次(见 us_band_run 的说明)。
        # 还找不到就老实说"没有可信挡路物", 绝不退回"底座最低"那种兜底。
        blocker = us_band_run(us_cm)
    if blocker is None:
        return {"ok": False,
                "why": f"没有 {BLK_MIN_CM:.0f}~{BLK_MAX_CM:.0f}cm 内的可信挡路物"
                       f"(超声 {us_cm:.0f}cm)"}
    y_c = float(np.median(blocker["lows"]))     # 挡路物底线上所有点行号的中位数 = 水平线
    z_gap = Z(y_c)
    if blocker.get("from_us"):
        # 超声反推出来的块: 超声直接量到的就是它的正面, 所以深度用超声值,
        # 水平线也用超声对应的行(y_us) —— 掩膜会把它的底线读高 5~9 行, 用 y_us 校正。
        z_gap = float(us_cm)
        y_c = float(horizon + fx * cam_h / max(3.0, us_cm))
    # 挡路物也在标定区间里才算数: 实测出现过"挡路物 13cm/23cm 处"的情况 —— 那是深度
    # 掩膜把刚绕过的袋子边缘、椅子腿当成了挡路物, 据此算出来的通道(0.8cm 那种)是假的,
    # 照它绕行会把车塞进两样东西中间(实测绕完只剩 6cm)。
    if not (BLK_MIN_CM <= z_gap <= BLK_MAX_CM):
        return {"ok": False,
                "why": f"挡路物在 {z_gap:.0f}cm 处, 不在有效区间 "
                       f"{BLK_MIN_CM:.0f}~{BLK_MAX_CM:.0f}cm, 不予判定"}

    def X(x, z=None):
        return (z_gap if z is None else z) * (x - cx) / fx

    def bottom_curve(r):
        """物体块的底线: 每一列的接触行(没测到的那几列去掉), 再沿线做平滑。"""
        xs = np.arange(r["x1_raw"], r["x2_raw"] + 1, dtype=np.float64)
        ys = r["lows"].astype(np.float64)
        keep = ys > 0
        xs, ys = xs[keep], ys[keep]
        if xs.size >= 15:
            # 两端用边缘值补齐再滑窗: 直接 mode="same" 会把两端当 0, 底线两端被拉高
            # 一百多行, "平整度"判断全部失效
            ys = np.convolve(np.pad(ys, 7, mode="edge"), np.ones(15) / 15.0, mode="valid")
        return xs, ys

    def side_edge(r, y_ref=y_c):
        """该侧的通道边界: 返回 (边界列, 折算用的深度)。四种情况:

        1) 近端 EDGE_NEAR_COLS 列的底线都压在 y_ref ±4 行内 -> 它就和挡路物同一深度,
           这段是平的, 插值交点全是噪声(斜率与噪声同量级), 直接取离通道最近的那一列。
        2) 底线真的斜着跨过 y_ref(有正有负) -> 用同行交点插值, 深度用 y_ref 的。
        3) 整段都在 y_ref 上方超过 EDGE_BIAS_ROWS 行 -> 物体真的更远, 它不在通道这一层,
           这一侧不计它(返回 None, 该侧按无遮挡算)。实测 42cm 那帧: 左侧大箱底线在 y_c
           上方 11~17 行, 卷尺量那一侧是空的; 按它折算会得出 22~35cm 的假通道。
        4) 剩下的(整段在上方 4~10 行)是深度掩膜把底线读高造成的标定偏差 —— 实测 46cm
           的包装盒底线高 5~9 行, 这种按 y_ref 折算才和卷尺对得上(12.5cm -> 10.6cm)。
        """
        xs, ys = bottom_curve(r)
        if xs.size == 0:
            return None
        d = ys - y_ref
        if xs.mean() > cx:
            n = max(1, min(xs.size, EDGE_NEAR_COLS))
            near_x, dn = float(xs[0]), d[:n]
        else:
            n = max(0, xs.size - EDGE_NEAR_COLS)
            near_x, dn = float(xs[-1]), d[n:]
        if np.abs(dn).max() <= 4:
            return near_x, z_gap
        # 近端那一段是平的, 才用"偏差/更远"这两条判; 平的段里插值交点全是噪声。
        # 顺序很重要: scene2 右侧那块掩膜把包装盒和床连成了一块, 整条底线在 x≈528 才跨过
        # y_c, 但近端 60 列(包装盒自己)整段在 y_c 上方 5~9 行 —— 必须先按"标定偏差"返回
        # 包装盒的轮廓列, 否则又交到床上去(17.7cm -> 28.9cm 那种错)。
        flat = (dn.max() - dn.min()) <= EDGE_FLAT_ROWS
        if flat and dn.max() < -EDGE_BIAS_ROWS:
            return None                      # 整段明显更远: 它不在通道这一层, 这一侧不计它
        if flat and dn.max() < -4:
            return near_x, z_gap             # 4~10 行上偏 = 掩膜标定偏差, 按 y_ref 折算
        cross = np.where((d[:-1] * d[1:]) < 0)[0] if xs.size > 1 else []
        if len(cross):
            i = int(cross[-1] if xs.mean() < cx else cross[0])   # 取离挡路物最近的交点
            return float(xs[i] + (y_ref - ys[i]) / (ys[i + 1] - ys[i]) * (xs[i + 1] - xs[i])), z_gap
        return near_x, z_gap

    # 轮廓边: 深度掩膜给位置, 再用竖直梯度修掉深度模型糊出来的十几二十列。
    # 只允许往物体内部修 —— 模糊只会把物体撑大, 反方向的修正都是误报。
    for r in runs:
        r["x1_raw"], r["x2_raw"] = r["x1"], r["x2"]
        x1 = rgb_vertical_edge(gray, r["x1"], y_c)
        x2 = rgb_vertical_edge(gray, r["x2"], y_c)
        r["x1"] = max(x1, r["x1"])
        r["x2"] = min(x2, r["x2"])
        if r["x1"] >= r["x2"]:
            r["x1"], r["x2"] = r["x1_raw"], r["x2_raw"]
        r["w"] = r["x2"] - r["x1"]
    # 精修横向边界后再挑一次; 若精修后已经没有块压住走廊, 就沿用上面超声反推的块
    blocker = pick_blocker(runs) or blocker
    blocker = dict(blocker)

    def is_car_body(r):
        """车体 = 画面最底部那条近景带(用户 2026-12-18 用蓝线标注: 原图第 428~444 行,
        折合 16~18cm)。它比任何真实挡路物都近, 只能当"没有边界", 不能当通道的侧壁 ——
        否则会按挡路物的深度换算它的横向位置, 把通道量宽十几厘米。"""
        z = Z(np.median(r["lows"]))
        return (not np.isfinite(z)) or z < BLK_MIN_CM

    left = [r for r in runs if r["x2"] < blocker["x1"] - 2 and r["w"] >= 12
            and not is_car_body(r)]
    right = [r for r in runs if r["x1"] > blocker["x2"] + 2 and r["w"] >= 12
             and not is_car_body(r)]
    lb = max(left, key=lambda r: r["x2"]) if left else None
    rb = min(right, key=lambda r: r["x1"]) if right else None

    # 侧壁先用"掩膜里的挡路物"挑好; 之后再把挡路物最外缘用 RGB 竖直边往外补一次
    # (用户 2026-12-19: 右边那只鞋整只没进掩膜, 挡路物右缘停在中线上, 通道被算进鞋里)。
    # 补完之后通道从"鞋的右边"开始量; 侧壁若落在补出来的边界里面, 通道会被压成 0(判窄)。
    blocker["x1_raw"], blocker["x2_raw"] = blocker["x1"], blocker["x2"]
    blocker["x2"] = extend_blocker_rgb(gray, blocker["x2"], "right", blocker["y"])
    blocker["x1"] = extend_blocker_rgb(gray, blocker["x1"], "left", blocker["y"])

    b_xl, b_xr = X(blocker["x1"]), X(blocker["x2"])
    res = {
        "ok": True,
        "horizon": horizon,
        "us_check": Z(y_c),
        "y_gap": y_c,
        "blocker": {"x1": blocker["x1"], "x2": blocker["x2"], "y": y_c,
                    "Z_cm": z_gap, "X_left": b_xl, "X_right": b_xr},
        "runs": runs,
    }
    def frag_col(side):
        """该侧在挡路物这条接触带(±4 行)上还有没有掩膜像素(哪怕碎成小条)。

        掩膜会把挨着的两只鞋切断(实车 2026-12-18: 右鞋在 x≈318 处断成两半),
        断掉的那半截凑不出块, 于是这一侧"什么也没检出"。返回离挡路物最近的列。
        """
        y0 = int(max(horizon + 2, y_c - 4))
        y1 = int(min(mask.shape[0] - 1, y_c + 4))
        band = mask[y0:y1 + 1]
        cols = np.where(band.any(0))[0]
        if cols.size == 0:
            return None
        # 用"补边之前"的挡路物边缘: 补边是往外扩的, 拿扩后的边界会把真正的碎片挡在外面
        _x1 = blocker.get("x1_raw", blocker["x1"])
        _x2 = blocker.get("x2_raw", blocker["x2"])
        if side == "right":
            c = cols[cols > _x2 + 2]
            if c.size == 0:
                return None
            # 只认"成段"的碎片: 挡路物边上 1~3 列的毛刺会把通道压成 0cm,
            # 于是判"两侧都不通 -> 原地等 60s"(2026-12-18 18:11 实车那种 0.7cm)
            return float(c.min()) if (c.max() - c.min() + 1) >= FRAG_MIN_W else None
        c = cols[cols < _x1 - 2]
        if c.size == 0:
            return None
        return float(c.max()) if (c.max() - c.min() + 1) >= FRAG_MIN_W else None

    for side, r in (("left", lb), ("right", rb)):
        got = side_edge(r) if r is not None else None
        if got is None:
            # 这一侧没有能当侧壁的块: 先用掩膜碎片当边界(判窄), 真没像素才按上限封顶
            res[side] = None
            fc = frag_col(side)
            if fc is None:
                frame_edge = b_xl - X(0.0) if side == "left" else X(FEATURE_W - 1.0) - b_xr
                res[side + "_cm"] = min(frame_edge, UNSEEN_CAP_CM)
            else:
                x_n = X(fc)
                res[side + "_cm"] = max(0.0, (b_xl - x_n) if side == "left" else (x_n - b_xr))
            continue
        x_e, z_e = got
        x_rgb = rgb_vertical_edge(gray, x_e, y_c, half=20, up=10, drop=2)
        if (x_rgb - x_e) * (-1 if side == "left" else 1) > 0:
            x_e = float(x_rgb)
        x_n = X(x_e, z_e)
        res[side] = {"edge_x": int(round(x_e)), "y": y_c, "Z_cm": z_e, "X_cm": x_n}
        res[side + "_cm"] = max(0.0, (b_xl - x_n) if side == "left" else (x_n - b_xr))

    # ---- 近处旁侧物体(用户 2026-12-20): 判定窗只认 25cm 以外, 但"离相机不到 25cm、
    # 又在车身投影之外"的东西恰恰就在车头侧前方 —— 往那一侧转就是直接压上去。
    # 实车 stop50_153817: 右侧 +16~+26cm 有一只深色鞋, 深度模型完全没检出(太暗),
    # 判出"右 24.6cm", 转 46.8° 后超声 16cm 顶住。这类像素在掩膜里虽然碎, 但"接触深度
    # < 25cm 且 |横向| > 车身半宽"的列数够多就说明这一侧不空, 该侧通道直接判 0。
    def _near_side_cols():
        hh = mask.shape[0]
        lows = np.where(mask.any(0), hh - 1 - np.argmax(mask[::-1], axis=0), -1)
        ok = lows > 0
        if not ok.any():
            return 0, 0
        zz = fx * cam_h / np.maximum(3.0, lows.astype(np.float64) - horizon)
        xc = (np.arange(mask.shape[1]) - cx) * zz / fx
        half = CAR_W_CM / 2.0 + 1.0
        sel = ok & (zz >= NEAR_MIN_CM) & (zz < BLK_MIN_CM)
        return int((sel & (xc < -half)).sum()), int((sel & (xc > half)).sum())

    _nl, _nr = _near_side_cols()
    res["near"] = (_nl, _nr)
    if _nr >= NEAR_MIN_COLS:
        res["right_cm"] = 0.0
        res["near_right"] = True
    if _nl >= NEAR_MIN_COLS:
        res["left_cm"] = 0.0
        res["near_left"] = True

    need = CAR_W_CM + SAFE_MARGIN_CM
    res["left_pass"] = bool(res["left_cm"] >= need)
    res["right_pass"] = bool(res["right_cm"] >= need)
    res["best"] = ("left" if res["left_pass"] and not res["right_pass"]
                   else "right" if res["right_pass"] and not res["left_pass"]
                   else "both" if res["left_pass"] and res["right_pass"] else "none")

    # ---- 多通道候选(用户 2026-12-19): 把 25~65cm 里所有物体(含鞋的最外缘)都投影到
    # 地面这条横轴上, 相邻物体之间的缝隙都是候选通道 —— 不止挡路物左右两条, 可能有三四条,
    # 可以选更右那条更宽的。每条缝隙按"从当前位置过去要转多少度"打分, 取角度最小、同角度取宽的。
    def _intervals():
        ivs = []
        for r in runs:
            z = Z(float(np.median(r["lows"])))
            if not np.isfinite(z) or not (BLK_MIN_CM <= z <= BLK_MAX_CM):
                continue
            _x1 = extend_blocker_rgb(gray, r["x1"], "left", float(r["y"]))
            _x2 = extend_blocker_rgb(gray, r["x2"], "right", float(r["y"]))
            ivs.append((X(_x1, z), X(_x2, z)))
        # 挡路物本身也当一段(它可能被掩膜切断, 上一步已经补过外缘)
        ivs.append((b_xl, b_xr))
        ivs.sort()
        merged = []
        for a, b in ivs:
            if merged and a <= merged[-1][1] + 2.0:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        return merged

    gaps = []
    prev = -UNSEEN_CAP_CM
    for a, b in _intervals():
        if a - prev >= need:
            gaps.append((prev, a))
        prev = max(prev, b)
    if UNSEEN_CAP_CM - prev >= need:
        gaps.append((prev, UNSEEN_CAP_CM))
    _d_run = max(20.0, float(z_gap)) + CAR_LEN_CM / 2.0
    cands = []
    for i, (a, b) in enumerate(gaps):
        # 这一侧近处被占死: 缝再宽也不能往那边转, 直接不参选
        if res.get("near_right") and a >= 0:
            continue
        if res.get("near_left") and b <= 0:
            continue
        cen = 0.5 * (a + b)
        cands.append({"idx": i, "left": a, "right": b, "w_cm": b - a,
                      "center_cm": cen,
                      "deg": float(np.degrees(np.arctan2(abs(cen), _d_run)))})
    res["gaps"] = cands
    if cands:
        best_gap = min(cands, key=lambda g: (round(g["deg"], 1), -g["w_cm"]))
        res["chosen"] = best_gap
        res["best"] = "left" if best_gap["center_cm"] < 0 else "right"

    if debug_path:
        vis = img_bgr.copy()
        tint = np.zeros_like(vis)
        tint[mask > 0] = (0, 0, 255)
        vis = cv2.addWeighted(vis, 1.0, tint, 0.45, 0)
        cv2.line(vis, (0, int(y_c)), (FEATURE_W, int(y_c)), (0, 255, 255), 1)
        for r in runs:
            pts = np.array([[x, int(r["lows"][x - r["x1_raw"]])]
                            for x in range(r["x1_raw"], r["x2_raw"] + 1)], np.int32)
            if len(pts) > 1:
                cv2.polylines(vis, [pts], False, (0, 255, 0), 2)
            for x in (r["x1"], r["x2"]):
                cv2.line(vis, (x, int(y_c) - 40), (x, int(y_c)), (0, 200, 255), 1)
        for key, col in (("left", (255, 0, 0)), ("right", (255, 0, 255))):
            e = res.get(key)
            if e:
                cv2.drawMarker(vis, (e["edge_x"], int(e["y"])), col,
                               cv2.MARKER_CROSS, 14, 2)
                cv2.putText(vis, f"{res[key + '_cm']:.0f}cm",
                            (e["edge_x"] - 20, int(e["y"]) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        cv2.imwrite(debug_path, vis)
    return res


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else r"logs/frames/scene2.jpg"
    us = float(sys.argv[2]) if len(sys.argv) > 2 else 46.2
    img = cv2.imread(path)
    r = corridor(img, us, debug_path=os.path.splitext(path)[0] + "_corridor.jpg")
    if not r.get("ok"):
        print("失败:", r.get("why"))
        raise SystemExit(1)
    print(f"地平线 y={r['horizon']:.0f}   超声自校 Z(y0)={r['us_check']:.1f}cm")
    b = r["blocker"]
    print(f"挡路物: x={b['x1']}..{b['x2']}  接触行 y={b['y']:.0f}  深 {b['Z_cm']:.1f}cm  "
          f"横向 {b['X_left']:+.1f} .. {b['X_right']:+.1f}cm")
    for side in ("left", "right"):
        s = r.get(side)
        if s:
            print(f" {side}: 接触点 x={s['edge_x']} y={s['y']:.0f} 深 {s['Z_cm']:.1f}cm "
                  f"横向 {s['X_cm']:+.1f}cm")
        else:
            print(f" {side}: 该侧没有别的物体")
    print(f"左通道 = {r['left_cm']:.1f}cm  {'可走' if r['left_pass'] else '不可走'}"
          f"   (门限 {CAR_W_CM:.0f}+{SAFE_MARGIN_CM:.0f}cm)")
    print(f"右通道 = {r['right_cm']:.1f}cm  {'可走' if r['right_pass'] else '不可走'}")
    truth = {"scene2": "左 24.0 / 右 12.5", "stop50": "左 30 / 右 30"}
    for k, v in truth.items():
        if k in path:
            print(f"结论: {r['best']}   (卷尺真值: {v})")
            break
    else:
        print(f"结论: {r['best']}")
