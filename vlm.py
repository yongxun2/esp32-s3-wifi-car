#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
vlm.py —— 云端视觉模型客户端 + 本地补帧跟踪

分工（按 1.5~2 秒的云端延迟设计）:
  云端(慢): 每隔 1.5~2s 把一帧送给视觉大模型, 拿回"人在哪、障碍在哪"的结构化 JSON
  本地(快): 用 LK 光流在两次云端调用之间逐帧跟住那个框, 保证控制环有 5Hz 的输入
  超声(兜底): 最后 40cm 独立防撞, 不依赖任何视觉

设计要点:
  - 云端调用在后台线程跑, 绝不阻塞取帧和控制
  - 云端只回答"框在哪", 距离/角度仍由 map_nav 的地面反投影算(单目尺度一致)
  - 本地跟踪失败(人走出画面/被挡)立刻上报 lost, 交给上层搜索
"""

import base64
import json
import math
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

# ==================== 云端客户端 ====================

_PROMPT_TPL = """你是机器人视觉模块。只输出 JSON，不要任何解释文字。

在图中找出两类东西：
1) 目标：__TARGET__
   如果画面里出现多处，取最靠画面中间、离镜头最近的那个作为主要目标。
   bbox 必须紧贴这个目标的外轮廓，绝对不要把旁边别的家具、包、衣服挂件框进去。
__TARGET_NOTE__
2) 障碍物：箱子、椅子、桌子、瓶子、沙发、门框等任何会挡路的实体
   注意：目标和它下面/旁边的家具要分开框，不要混在一起

坐标约定：图像左上角为 (0,0)，右下角为 (W,H)。bbox 用 [x1,y1,x2,y2]，必须紧贴物体外框。

3) 镜头遮挡：不需要你判断"中间有没有东西"（用户 2026-12-22 定：障碍只看车道的
   18cm 通道判定，那一次会把绿线画在图上单独问）。这里只要求把看得见的实体照常
   放进 obstacles 列表。

4) 是否到达：也不需要你判断（到达由"目标在画面中心 + 目标底线进入 18cm 通道"决定）。

严格按这个格式输出：
{"person":{"present":true,"bbox":[x1,y1,x2,y2],"note":"","elevated":false},
 "obstacles":[{"label":"箱子","bbox":[x1,y1,x2,y2]}],
 "free":"left",
 "summary":"一句话"}

说明：
- 只要画面里出现目标的任何部位（半个身子、背影、被挡住一部分），
  都算"看到目标"，present=true，并按可见部位紧贴外轮廓框出来
  （只看到一部分就框那一部分，不要因为"不完整"就判 present=false）
- 只有画面里确实没有目标（全是家具/墙/地面）时才 present=false，bbox 填 [0,0,0,0]
- 没有障碍物 obstacles 填空数组 []
- elevated 必须回答：这个人是不是"坐在/躺在/站在高于地面的家具上"（椅子、凳子、
  床、沙发、桌子、台阶、箱子上面）？是 -> true；双脚直接站在地面 -> false。
  这条决定车要不要用视觉估距（超声打在家具上时会读错，只能靠视觉）
- free 表示画面里哪个方向最空旷（left / center / right）
"""

# 目标是"人"时才追加的说明: 各种姿势都算, 以及"人自己坐着的那件家具不算挡路"
_HUMAN_NOTE = """   站着、坐着、蹲着的人都算。bbox 必须紧贴这个人的身体外轮廓
   （站着=头顶到脚底，坐着=头顶到臀部/膝盖），
   人坐在椅子上时，只框人本身，不要把整把椅子框进来。
   （用户 2026-12-22 定：不再判断"中间有没有东西"，人自己坐的家具只放进 obstacles，
   不参与任何挡路结论。）"""

# 非人目标的说明: 不要拆部件、不要把周围东西框进来
_OTHER_NOTE = """   只框这个目标本身，不要把周围别的物体框进去；目标是家具/物品时也别拆它的部件。"""

# 找物体专用的整套提示词(用户 2026-12-21: 寻人要人, 寻物要物, 两套不能混)。
# 关键区别: 输出字段叫 target 而不是 person —— 字段名一叫 person, 模型就会按
# "画面里有没有人"去决定 present, 目标写成"蓝色水桶"也照样返回 false(实测)。
# 这里明确写"画面里没有人也没关系"。
_PROMPT_OBJ_TPL = """你是机器人视觉模块。只输出 JSON，不要任何解释文字。

0) 先枚举，再判定（必须按顺序做，不要跳过枚举）：
   把画面里所有"能装水的容器"逐个列出来（桶装水、纯净水桶、矿泉水瓶、水壶、水箱…），
   每个给 label + 颜色 + bbox + 是否被别的东西挡住。
   · 只露出一部分（被布/袋子/家具挡住一半、只露上半截、在远处很小）也**必须列出来**，
     不许因为"看不清全貌"就不列。
   · 枚举完再在下面第 1 步里判断哪一个才是目标；枚举里的东西不是目标也没关系。

在图中找出两类东西：
1) 目标物体：__TARGET__
   从上面枚举的结果里挑出**确实是"__TARGET__"**的那一个。
   · 用户的叫法不一定和你的习惯叫法一样，**同一个东西的其它叫法也算**，
     不要因为字面不同就判没有。例如：
       "水桶" = 桶装水、矿泉水、纯净水桶、塑料瓶、饮水机水桶、塑料桶
       "袋子" = 塑料袋、布袋、纸袋、购物袋、编织袋
       "箱子" = 纸箱、快递箱、收纳箱
     颜色、材质、透明不透明、新旧的差别都不影响。
     （2026-12-21 实测：目标写"水桶"，画面正中一个透明桶装水，模型叫它"塑料瓶"，
      于是判 present=false，环视一整圈都没找到）
   · 目标里带了颜色（例如"蓝色的桶装水"）时：颜色只是**辅助**，不是否决条件。
     桶装水在暗处、被遮挡、隔着塑料看会偏色/发白，只要形状是那个东西就算。
     （2026-12-22 实测：橙布后面一只蓝色桶装水只有 30px 宽、下半截被挡住，
      模型因为拿不准颜色直接答"没有"）
   · 但**不同种类**的一律不算目标：拖鞋、鞋、椅子、桌子、箱子、别的袋子……
     哪怕它更大、更亮、更靠近车，也绝对不许拿来凑数。
   · 画面里确实没有这个物体时，present 才是 false，bbox 填 [0,0,0,0]，note 写"没有"。
     宁可漏检，也不许拿别的东西顶替——认错会让车朝错的东西走过去。
   · 确认是它时：只要露出一部分（被挡一半、在远处很小）就 present=true，
     bbox 紧贴它的整体外轮廓（整个物体，不要只框一个把手或一角）。
   · note 必须用 3~8 个字写清你框的到底是什么（例如"橙色编织袋""桶装水"），
     用来核对有没有认错。
   · 画面里有没有人完全不影响判定。

2) 障碍物：除目标物体以外，箱子、椅子、桌子、门框等会挡路的实体
   目标物体自身不要放进 obstacles

坐标约定：图像左上角为 (0,0)，右下角为 (W,H)。bbox 用 [x1,y1,x2,y2]，必须紧贴物体外框。

3) 镜头遮挡：不需要判断"中间有没有东西"（障碍只看 18cm 通道那一次问答）。

4) 是否到达：不需要判断（到达只看"目标在画面中心 + 底线进入 18cm 通道"）。

严格按这个格式输出：
{"candidates":[{"label":"桶装水","color":"蓝","bbox":[x1,y1,x2,y2],"occluded":true}],
 "target":{"present":true,"bbox":[x1,y1,x2,y2],"note":"","elevated":false},
 "obstacles":[{"label":"箱子","bbox":[x1,y1,x2,y2]}],
 "free":"left",
 "summary":"一句话"}

说明：
- candidates 是第 0 步的枚举结果，可以是空数组
- 画面里没有这个物体时才 present=false，bbox 填 [0,0,0,0]
- elevated 必须回答：这个物体是不是"放在高于地面的东西上面"（桌上、椅子上、床上、
  箱子上）或悬空挂着？是 -> true；直接放在地面上 -> false。
  这条决定车要不要用视觉估距（超声打在家具腿上时会读错，只能靠视觉）
- 没有障碍物 obstacles 填空数组 []
- free 表示画面里哪个方向最空旷（left / center / right）
"""

_HUMAN_WORDS = ("人", "行人", "人 员", "people", "person", "human")


def is_human_target(target):
    """这个目标词是不是"找人"。

    除精确词外还要认"…人"这种带描述的说法: 语音指令会带出"穿橙色衣服的人"
    (用户 2026-12-21 实说), 只做精确匹配的话会拿寻物的模板去找人 ——
    寻物模板明确写着"画面里有没有人不影响判定", 云端就不会给 person 框。
    "机器人"这类词以"人"结尾但不是人, 单独排除。
    """
    s = (target or "人").strip().lower()
    if s in _HUMAN_WORDS:
        return True
    return s.endswith("人") and not s.endswith("机器人")


def build_prompt(target="人"):
    """按"找什么"生成提示词。

    找人 -> 人的那套(字段 person, 含姿势/坐椅子豁免);
    找物 -> _PROMPT_OBJ_TPL(字段 target, 强调"没人也算找到")。
    上层统一读 out["person"], _ask 里会把 target 别名成 person。
    """
    t = (target or "人").strip() or "人"
    if is_human_target(t):
        return _PROMPT_TPL.replace("__TARGET__", t).replace("__TARGET_NOTE__", _HUMAN_NOTE)
    return _PROMPT_OBJ_TPL.replace("__TARGET__", t)


PROMPT = build_prompt()


# 50cm 处"能不能绕过去"专用提示词。
# 云端只负责语义: 哪个东西挡路、它左右两侧哪里是缺口、缺口里有没有别的东西。
# "够不够 20cm 车宽"一律不在云端判 —— 模型对绝对尺寸没有尺度感, 且坐标很不稳
# (实测同一张图两次分别给归一化 0.4~0.9 和像素坐标, 位置偏 100px 以上),
# 尺寸必须由本地拿"像素间隙 × 已知距离"去卡。
PROMPT_GAP = """你是机器人视觉模块。画面下沿那一边就是车体（相机装在车上，离地约 12cm），
水平视场约 84 度。只输出 JSON，不要任何解释文字。

一、找出画面里"最挡路"的那个实体：离车最近、横在画面下沿与前方之间的东西
    （纸箱、凳子、桌子、袋子等），给 label 和 bbox。
二、找出它左边和右边"最近的另一个物体"（这两个物体和挡路物一起构成左右两个缺口），
    也各给一个 bbox。某一侧画面里确实没有别的物体时填 null。
三、只回答这两个缺口"通不通向远处"，不要判断尺寸、不要说能不能过车：
    - open: true/false —— 缺口里能看见连续的地面，并且通向画面上方远处
    - intruder: 缺口里有没有别的细碎东西（桌腿、线缆、袋子）挡着
    - note: 一句话说明缺口在画面里的位置和状态

坐标必须是【像素】，取值 x 在 0~W、y 在 0~H，左上角为 (0,0)。禁止输出 0~1 的小数。

严格按这个格式输出:
{"blocker":{"label":"箱子","bbox":[x1,y1,x2,y2]},
 "left_boundary":{"label":"桌子","bbox":[x1,y1,x2,y2]},
 "right_boundary":null,
 "left":{"open":true,"intruder":false,"note":""},
 "right":{"open":false,"intruder":true,"note":""},
 "summary":"一句话"}
"""


# 绕行后"挡路物是不是已经被让到身后"专用提示词(用户 2026-12-18 定)。
# 本地几何已按"正前方 ±45° 竖线"给出结论, 云端只做一次语义对照:
# 图上已经画好了两条 45° 线, 模型只回答"两线之间靠近车头的地方还有没有贴着的实体",
# 不让它判断角度、距离和尺寸 —— 那些模型量不准(见 PROMPT_GAP 的说明)。
PROMPT_BLOCKED = """你是机器人视觉模块。这是小车正前方的画面，图上在画面左右两侧各画了一条黄色竖线：
线外侧的窄条表示"已经出了画面、基本让开了"，线内是"还看得见"。
只输出 JSON，不要任何解释文字。

问题：两条黄线以内的区域、靠近画面下沿（车头）的位置，是否还看得见一个实体遮挡物
（纸箱 / 椅子 / 桌子 / 鞋子 / 袋子等，距离车头 1 米以内）？
- 只在远处的人、以及画面上半部分的家具都不算遮挡物
- 黄色竖线外侧窄条里的东西不算遮挡物
- 地面、墙、灯的影子不算

严格按这个格式输出:
{"blocked": true/false, "what": "遮挡物名称，没有就填空字符串"}
"""


PROMPT_LEGS = """你是机器人视觉模块。这是小车在 50cm 处拍的正前方画面。
只输出 JSON，不要任何解释文字。

问题：画面正中、靠近画面下沿（车头）的那个"挡住了去路的东西"，是人的腿/脚，
还是箱子、椅子、袋子之类的物体？
- 如果那是站在车前面的人的腿或脚 -> legs 为 true
- 如果是纸箱、椅子、桌子、袋子等 -> legs 为 false
- 拿不准也填 false（宁可让小车绕行，也不要撞上去）

严格按这个格式输出:
{"legs": true/false, "what": "看到的东西名称"}
"""


# 车前进通道(18cm)专用提示词(用户 2026-12-22 定)。
# 只让云端做它擅长的"认物": 说出绿线之间最靠近车的那件东西叫什么。
# 实测(2026-12-22 20:41~20:42 四帧实拍)让它答"有没有东西挡路"的判断题时, 车头前
# 明明有一个大储物箱, 它每帧都答 blocked=false; 改成"说出是什么"这种描述题才可能
# 拿到有用信息。尺寸/距离一律不问 —— 模型对绝对量没有尺度感, 由本地几何标定负责。
_PROMPT_CORRIDOR_TPL = """你是机器人视觉模块。这是小车正前方的画面，图上已经画了三段绿线：
左右两条斜线 + 远端一条横线，围成一个**梯形**，就是小车要往前走的通道：
宽约 18cm（车宽 12cm 加两侧各 3cm 余量），近端在画面下沿（车头正前方约 12cm 处），
远端封口在车头前方 50cm 处。绿线以外的床、墙、门框、家具，无论多大都和车无关。
只输出 JSON，不要任何解释文字。

问题一：这个梯形**里面**最靠近车的那件东西是什么？用具体名称回答。
- 可能是：____TARGET____ / 纸箱 / 储物箱 / 塑料桶 / 椅子 / 桌腿 / 鞋子 / 袋子 / 书包 / 床沿
- 梯形里什么都没有（只有地面、地板缝、地毯花纹、影子、反光）-> what 填空字符串
- 绿线以外的东西不算；画面里远处的东西不算，只报"梯形里、离车最近"的那一件
- 如果那件东西就是目标本身（____TARGET____ 站在/坐在/蹲在通道里，或目标所坐的家具）
  -> is_target=true；其它任何物体（箱子、桶、鞋、袋子……）-> is_target=false
- 找的是人时：人的鞋、脚、腿、裤子都属于人自己 -> is_target=true（实测云端把
  "站在跟前的那个人的鞋"报成障碍物，车就会去绕人）

问题二：目标的**底线**有没有进入这个梯形？
- 底线 = 目标与地面接触的那条边（物体轮廓的最低点/落地处，不是整条框的顶边）
- 底线在两条斜线之间、并且在远端横线下方（靠车这一侧）-> target_in=true
- 目标还远（底线在远端横线以上）、或偏到两条斜线外侧 -> target_in=false
- 目标没有被看到（present 判定为没有）-> target_in=false

严格按这个格式输出:
{"what": "梯形里最靠近车的那件东西的名称，没有就填空字符串",
 "is_target": true/false, "target_in": true/false, "note": "一句话"}
"""


def build_corridor_prompt(target="人"):
    """生成"18cm 通道里那件东西是什么"的提示词(把目标名填进去, 好让它认目标自己)。"""
    t = (target or "人").strip() or "人"
    return _PROMPT_CORRIDOR_TPL.replace("____TARGET____", t)


def bbox_px(v, W, H):
    """把云端给的框统一成像素坐标。

    实测同一个提示词会随机给两种口径: 归一化 0~1 和 像素 0~640。
    归一化时最大值不超过 1.5, 据此区分并放大。
    """
    if not v or not isinstance(v, (list, tuple)) or len(v) != 4:
        return None
    try:
        x1, y1, x2, y2 = [float(t) for t in v]
    except (TypeError, ValueError):
        return None
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.5:
        x1, y1, x2, y2 = x1 * W, y1 * H, x2 * W, y2 * H
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [max(0.0, x1), max(0.0, y1), min(float(W), x2), min(float(H), y2)]



class VlmClient:
    """OpenAI 兼容接口。默认通义千问 DashScope 的兼容端点。"""

    def __init__(self, api_key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                 model="qwen-vl-plus", timeout=12.0, max_side=640, prompt=None):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_side = max_side
        # 目标提示词: 默认找人; 找其它物体时由 build_prompt(目标) 生成后传进来
        self.prompt = prompt or PROMPT

    def _encode(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        s = min(1.0, self.max_side / float(max(w, h)))
        if s < 1.0:
            frame_bgr = cv2.resize(frame_bgr, (int(w * s), int(h * s)),
                                   interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return None, 0, 0
        b64 = base64.b64encode(buf.tobytes()).decode()
        return b64, frame_bgr.shape[1], frame_bgr.shape[0]

    def ask(self, frame_bgr, prompt=None, us_cm=None):
        """问一次云端。us_cm 给了就把实时超声距离拼进提示词, 当"车头前最近实体"的参考。"""
        p = prompt or self.prompt
        if us_cm is not None:
            try:
                p = p + (f"\n\n【当前超声测距】车头正前方最近一次测距约 {float(us_cm):.0f} cm。"
                         f"它测的是离车最近的实体，可能是目标，也可能是挡在中间的东西；"
                         f"只作为框大小时的距离参考，不需要你据此判断是否到达。")
            except (TypeError, ValueError):
                pass
        return self._ask(frame_bgr, p)

    def ask_gap(self, frame_bgr):
        """只问缺口: 云端答"哪侧有缺口、缺口里有没有东西", 够不够宽由本地卡像素门限。"""
        return self._ask(frame_bgr, PROMPT_GAP)

    def ask_blocked(self, frame_bgr):
        """只问一句: 图上两条 45° 线之间还有没有贴着的遮挡物(绕行后确认是否越过)。"""
        return self._ask(frame_bgr, PROMPT_BLOCKED)

    def ask_legs(self, frame_bgr):
        """只问一句: 画面正中靠近车头那个东西是人的腿, 还是箱子/椅子。

        用在 50cm 判定点的模糊区间(挡路物深度和人的视觉距离差 20~35cm, 或挡路物
        横向宽度 <12cm): 本地几何分不清"人的腿"和"窄箱子", 只有语义能分清。
        """
        return self._ask(frame_bgr, PROMPT_LEGS)

    def ask_corridor(self, frame_bgr, target=None):
        """只问一句: 图上两条绿线(车前进 18cm 通道)之间有没有实体挡路。

        frame_bgr 必须是已经画好绿线的那张图 —— 让云端去猜走廊在哪, 它给的走廊
        和车的实际通道对不上(原来提示词里那套"画面宽度 20% 的三角形"就是靠它猜的)。
        """
        return self._ask(frame_bgr, build_corridor_prompt(target))

    def _ask(self, frame_bgr, prompt):
        b64, w, h = self._encode(frame_bgr)
        if b64 is None:
            return None
        body = {
            "model": self.model,
            "temperature": 0,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": prompt + f"\n本次图片尺寸 W={w}, H={h}"},
                ],
            }],
        }
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer " + self.api_key},
        )
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.loads(r.read().decode())
            txt = data["choices"][0]["message"]["content"]
            out = parse_json(txt)
            if out is not None:
                # 找物的提示词把结果放在 target 里(避免"person"字段名带来的"必须有
                # 人"先验), 上层统一读 person, 这里做一次别名, 上层代码零改动
                if "person" not in out and isinstance(out.get("target"), dict):
                    out["person"] = out["target"]
                out["_scale"] = (w, h)          # 图片被缩放过, 框要再放大回原尺寸
                out["_latency"] = time.time() - t0
            return out
        except Exception as e:                  # 网络/额度/格式问题都当"这次没看见"
            return {"_error": str(e)[:120], "_latency": time.time() - t0}


def parse_json(txt):
    """模型经常把 JSON 包在 ``` 里, 抠出来再解析。"""
    if not txt:
        return None
    s = txt.strip()
    if "```" in s:
        parts = s.split("```")
        for p in parts:
            p = p.strip()
            if p.startswith("json"):
                p = p[4:].strip()
            if p.startswith("{"):
                s = p
                break
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        return json.loads(s[i:j + 1])
    except Exception:
        return None


# ==================== 障碍提示 ====================

def ask_tiles(client, img, rows=2, cols=2, overlap=0.18, us_cm=None, max_side=640):
    """整帧问不出目标时, 切块放大再问一遍。

    用户 2026-12-22 实拍: 橙布后面那只蓝色桶装水在 640x480 里只有 30x66px,
    云端缩放到 640 后糊成一片 -> 环视 11 帧全部漏检(连线框都没画)。
    做法: 2x2 带重叠切块 -> 每块放大到 640 宽 -> 用同一套提示词问 -> 命中就把 bbox
    换算回整帧坐标(除以缩放比、加回偏移), 相当于 2 倍变焦, 30px 变成 90px。
    返回 (bbox 或 None, note, 耗时秒)。各块并行问, 总耗时≈一次调用。
    """
    h, w = img.shape[:2]
    tw, th = w // cols, h // rows
    ox_, oy_ = int(tw * overlap), int(th * overlap)
    tiles = []
    for r in range(rows):
        for c in range(cols):
            x1 = max(0, c * tw - ox_)
            y1 = max(0, r * th - oy_)
            x2 = min(w, (c + 1) * tw + ox_)
            y2 = min(h, (r + 1) * th + oy_)
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            sc = float(max_side) / max(1, crop.shape[1])
            if sc > 1.0:
                crop = cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
            tiles.append((x1, y1, sc, crop))

    def _one(t):
        x1, y1, sc, crop = t
        try:
            out = client.ask(crop, us_cm=us_cm)
        except Exception:
            return None
        ob = (out or {}).get("person") or (out or {}).get("target") or {}
        if not ob.get("present"):
            return None
        b = ob.get("bbox") or [0, 0, 0, 0]
        if (b[2] - b[0]) < 4 or (b[3] - b[1]) < 4:
            return None
        nb = (float(x1) + float(b[0]) / sc, float(y1) + float(b[1]) / sc,
              float(x1) + float(b[2]) / sc, float(y1) + float(b[3]) / sc)
        if nb[2] > w or nb[3] > h:      # 换算后越界说明这块答的不靠谱
            return None
        return nb, str(ob.get("note") or "分块命中")

    t0 = time.time()
    try:
        with ThreadPoolExecutor(max_workers=max(1, len(tiles))) as ex:
            for got in ex.map(_one, tiles):
                if got is not None:
                    return got[0], got[1], time.time() - t0
    except Exception:
        pass
    return None, "", time.time() - t0


def obstacle_hint(boxes, W=640, H=480):
    """从检测框判断"车头前面有没有东西挡路"、"哪边更空"、"最近的那个在哪"。

    只看像素，不依赖任何标定:
      - 框底边落在画面下半部(y2 > 0.48H) 且 横向靠近画面中间(±0.25W) -> 挡路
      - 左右两半的被占面积比 -> 哪边更空

    boxes: [(cls, conf, x1, y1, x2, y2), ...]; person 不参与(人是要找的目标)
    返回 (obstruct, free, near):
      obstruct = bool            车头正前方有东西
      free     = 'left'/'right'/'center'
      near     = (框中心x, 框底边y) 画面下半部最近的那个障碍, 没有则 None
    """
    left = right = 0.0
    obstruct = False
    near = None
    # 先找最大的人框: 人要去的方向才是"路", 判断得围绕人算
    person = None
    for name, conf, x1, y1, x2, y2 in boxes:
        if name == "person" and (person is None or (x2 - x1) > (person[2] - person[0])):
            person = (x1, y1, x2, y2)
    for name, conf, x1, y1, x2, y2 in boxes:
        if name == "person":
            continue
        w = max(0.0, x2 - x1)
        h = max(0.0, y2 - y1)
        if w < 8 or h < 8:
            continue
        cx = (x1 + x2) / 2.0
        area = w * h
        if cx < W / 2.0:
            left += area
        else:
            right += area
        # 挡路 = 挡住了"人这个方向"。实测桌子占左半屏(x 0~320)、人在右侧(x 410~580),
        # 路是通的, 但按"是否居中"判就把整张桌子当成挡路, 车一路往右绕不停
        # (20 秒里 17 秒在绕行)。改成看横向是否压在人的范围上, 且底边不比人更远
        if person is not None:
            px1, py1, px2, py2 = person
            # 挡住人 = 横向压在人身上, 且底边比人的脚明显更靠下(近)。
            # 实测室内桌子底边 380、人脚 370, 只差 10px 就被当成"挡在中间", 车一路绕;
            # 真正挡在人和车之间的东西(箱子)会近得多, 底边差 60px 以上
            if not (x2 < px1 or x1 > px2) and y2 > py2 + H * 0.05:
                obstruct = True
        else:
            # 没看到人: 只能用保守判据, 要求底边压到画面最下沿且够宽够居中
            if y2 > H * 0.72 and abs(cx - W / 2.0) < W * 0.30 and w > W * 0.10:
                obstruct = True
        if y2 > H * 0.40 and (near is None or y2 > near[1]):
            near = (cx, y2)          # 底边越靠下 = 离车越近
    # 绕行方向一律按"最近那个障碍的质心"判定, 不再用左右面积比。
    # 面积比会被远处的大件(沙发、床)带偏: 它们占了右侧大半画面但根本不挡路,
    # 结果车为了躲远处的沙发往左转, 而真正挡路的箱子在左边(实测踩过)。
    # 质心只看"最靠下的那个障碍中心落在中线的哪一侧":
    #   偏左 -> 车往右绕; 偏右 -> 车往左绕
    if near is not None:
        free = "right" if near[0] < W / 2.0 else "left"
    else:
        free = "center"
    return obstruct, free, near


# ==================== 本地补帧跟踪 ====================

class BoxTracker:
    """LK 光流跟踪一个框。云端给一次框, 本地在这之上逐帧跟。"""

    def __init__(self, min_pts=6, follow_scale=True):
        self.box = None
        self.pts = None
        self.min_pts = min_pts
        # follow_scale=False: 只跟位置不跟尺度。云模式必须这样 —— 单目的距离是从框宽
        # 反算的, 而光流的横向扩散比在 3~4 秒内能漂 20%, 距离就会在 55~110cm 之间乱跳,
        # 状态在 ARRIVE/ALIGN 之间反复翻(实测 13:29:38~42 四次)。框宽一律以云端那次为准
        self.follow_scale = follow_scale
        self.fails = 0

    def reset(self, box, gray):
        self.box = list(box)
        x1, y1, x2, y2 = [int(v) for v in box]
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(gray.shape[1] - 1, x2); y2 = min(gray.shape[0] - 1, y2)
        if x2 - x1 < 8 or y2 - y1 < 8:
            self.pts = None
            return
        # 在框内均匀撒点(避开最外圈, 边缘容易混入背景)
        px, py = [], []
        for gy in np.linspace(y1 + (y2 - y1) * 0.15, y2 - (y2 - y1) * 0.15, 6):
            for gx in np.linspace(x1 + (x2 - x1) * 0.15, x2 - (x2 - x1) * 0.15, 5):
                px.append(gx); py.append(gy)
        self.pts = np.array([px, py], dtype=np.float32).T.reshape(-1, 1, 2)
        self.fails = 0

    def update(self, gray):
        if self.pts is None or self.box is None:
            return None
        p1, st, err = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, self.pts, None,
            winSize=(21, 21), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
        self.prev_gray = gray
        if p1 is None or st is None:
            self.fails += 1
            return None
        good = (st.reshape(-1) == 1)
        if good.sum() < self.min_pts:
            self.fails += 1
            if self.fails > 2:
                self.box = None
            return None
        dx = np.median(p1[good, 0, 0] - self.pts[good, 0, 0])
        dy = np.median(p1[good, 0, 1] - self.pts[good, 0, 1])
        # 尺度变化: 点的横向扩散比, 用来跟住"人走近变大"
        o = self.pts[good, 0, :]
        n = p1[good, 0, :]
        if self.follow_scale:
            sx = (n[:, 0].std() + 1e-6) / (o[:, 0].std() + 1e-6)
            sy = (n[:, 1].std() + 1e-6) / (o[:, 1].std() + 1e-6)
        else:
            sx = sy = 1.0          # 云模式: 框宽高保持云端给的值
        cx = (self.box[0] + self.box[2]) / 2 + dx
        cy = (self.box[1] + self.box[3]) / 2 + dy
        w = (self.box[2] - self.box[0]) * sx
        h = (self.box[3] - self.box[1]) * sy
        self.box = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
        self.pts = p1[good].reshape(-1, 1, 2)
        self.fails = 0
        return list(self.box)

    prev_gray = None


class CloudPerceiver:
    """云端慢速判断 + 本地补帧。对上层只暴露"当前这一帧的检测框"。"""

    def __init__(self, client=None, interval=1.6, us_guard_cm=40):
        self.client = client
        self.interval = interval
        self.us_guard_cm = us_guard_cm
        self.tracker = BoxTracker(follow_scale=False)
        self.lock = threading.Lock()
        self.latest = None                  # 最近一次云端结果
        self.last_call = -1e9
        self.busy = False
        self.note = ""
        self.last_person_t = 0.0            # 云端最近一次"看到人"的时刻
        self.blank_n = 0                    # 云端连续"没看到人"的次数
        self.stats = {"calls": 0, "ok": 0, "err": 0, "last_latency": 0.0}

    def _worker(self, frame):
        out = self.client.ask(frame)
        with self.lock:
            self.busy = False
            if out is None:
                return
            self.stats["calls"] += 1
            self.stats["last_latency"] = out.get("_latency", 0.0)
            if "_error" in out:
                self.stats["err"] += 1
                self.note = "云调用失败: " + out["_error"]
                return
            self.stats["ok"] += 1
            self.latest = out                            # 只保存, 由主线程缩放后使用
            self.latest_t = time.time()

    def poll(self, frame_bgr, us_cm):
        """每帧调用。返回 (boxes, us)，boxes 是像素坐标列表。"""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        now = time.time()

        # 到点了就后台发起一次云端调用(不阻塞)
        if self.client is not None and not self.busy and now - self.last_call >= self.interval:
            self.busy = True
            self.last_call = now
            threading.Thread(target=self._worker, args=(frame_bgr.copy(),), daemon=True).start()

        # 云端有新结果 -> 重置跟踪器
        with self.lock:
            fresh = self.latest
            if fresh is not None and fresh is not getattr(self, "_used", None):
                self._used = fresh
                bw, bh = fresh.get("_scale", (frame_bgr.shape[1], frame_bgr.shape[0]))
                k = frame_bgr.shape[1] / float(bw)
                p = fresh.get("person") or {}
                if p.get("present") and p.get("bbox"):
                    b = [v * k for v in p["bbox"]]
                    self.tracker.prev_gray = gray
                    self.tracker.reset(b, gray)
                    self.last_person_t = time.time()
                    self.blank_n = 0
                else:
                    # 模型偶发漏检(present=false)不能立刻丢框: 连续 2 次没看到才放弃,
                    # 中间继续靠光流跟住。实测检出率只有 23%, 很大一部分丢框来自
                    # 单次漏检被当成"人没了", 于是车退回搜索重新转一圈
                    self.blank_n += 1
                    if self.blank_n >= 2:
                        self.tracker.box = None
                self.note = fresh.get("summary", "")

        # 本地补帧（prev_gray 是 numpy 数组，不能用 or 判空，会抛 "truth value ambiguous"）
        if self.tracker.prev_gray is None:
            self.tracker.prev_gray = gray
        tb = self.tracker.update(gray)

        boxes = []
        if tb is not None:
            boxes.append(("person", 0.95, tb[0], tb[1], tb[2], tb[3]))
        # 障碍物用云端那次的结果(障碍不需要逐帧精度)
        if self.latest and self.latest.get("obstacles"):
            bw, bh = self.latest.get("_scale", (frame_bgr.shape[1], frame_bgr.shape[0]))
            k = frame_bgr.shape[1] / float(bw)
            for o in self.latest["obstacles"][:6]:
                b = o.get("bbox")
                if not b or len(b) != 4:
                    continue
                boxes.append((o.get("label", "obstacle"), 0.7,
                              b[0] * k, b[1] * k, b[2] * k, b[3] * k))
        return boxes, us_cm

    def ask_now(self, frame_bgr):
        """同步问一次云端, 返回 (boxes, latency)。

        环视专用(用户 2026-12-20 定): 转一步 -> 停稳 -> 问这一帧 -> 答案只对应这一帧。
        原来走 poll() 的异步线程, 云端 3~6 秒才回来, 车已经转到下一个方位, 框对不上,
        光流也跟不住原地旋转, 于是"明明看见人却丢了"。
        """
        if self.client is None:
            return [], 0.0
        t0 = time.time()
        out = self.client.ask(frame_bgr)
        lat = time.time() - t0
        with self.lock:
            self.stats["calls"] += 1
            self.stats["last_latency"] = out.get("_latency", lat) if isinstance(out, dict) else lat
            if not isinstance(out, dict) or "_error" in out:
                self.stats["err"] += 1
                return [], lat
            self.stats["ok"] += 1
            self.latest = out
            self.latest_t = time.time()
        bw, bh = out.get("_scale", (frame_bgr.shape[1], frame_bgr.shape[0]))
        k = frame_bgr.shape[1] / float(bw)
        boxes = []
        p = out.get("person") or {}
        b = p.get("bbox")
        if p.get("present") and b and len(b) == 4:
            boxes.append(("person", 0.95, b[0] * k, b[1] * k, b[2] * k, b[3] * k))
        for o in (out.get("obstacles") or [])[:6]:
            ob = o.get("bbox") if isinstance(o, dict) else None
            if ob and len(ob) == 4:
                boxes.append((o.get("label", "obstacle"), 0.7,
                              ob[0] * k, ob[1] * k, ob[2] * k, ob[3] * k))
        return boxes, lat


# ==================== 自检 ====================

def selftest():
    ok = True

    def chk(name, cond, extra=""):
        nonlocal ok
        print(("  [OK]   " if cond else "  [FAIL] ") + name + ("  " + extra if extra else ""))
        if not cond:
            ok = False

    print("\n=== JSON 解析 ===")
    chk("裸 JSON", parse_json('{"person":{"present":false}}') is not None)
    chk("包在 ```json 里", parse_json('```json\n{"a":1}\n```') == {"a": 1})
    chk("前后带废话", parse_json('好的，结果如下：{"a":2} 以上') == {"a": 2})
    chk("坏 JSON 返回 None", parse_json('{"a":') is None)

    print("\n=== 光流补帧 ===")
    img = np.zeros((240, 320, 3), np.uint8)
    cv2.rectangle(img, (100, 60), (160, 200), (200, 200, 200), -1)
    cv2.circle(img, (115, 90), 6, (90, 90, 90), -1)
    cv2.circle(img, (145, 150), 6, (90, 90, 90), -1)
    g1 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    tr = BoxTracker()
    tr.prev_gray = g1
    tr.reset([100, 60, 160, 200], g1)
    chk("初始化有点", tr.pts is not None, f"{0 if tr.pts is None else len(tr.pts)} 个点")
    img2 = np.zeros_like(img)
    cv2.rectangle(img2, (110, 60), (170, 200), (200, 200, 200), -1)   # 整体右移 10px
    cv2.circle(img2, (125, 90), 6, (90, 90, 90), -1)
    cv2.circle(img2, (155, 150), 6, (90, 90, 90), -1)
    b = tr.update(cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY))
    chk("跟住了", b is not None)
    if b:
        chk("位移约 +10px", abs((b[0] + b[2]) / 2 - 140) < 4,
            f"中心 x={(b[0] + b[2]) / 2:.1f} (原 130, 期望 140)")

    print("\n" + ("全部通过" if ok else "有失败项") + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    import sys
    sys.exit(selftest())
