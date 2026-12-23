#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""remote.py —— 小车遥控页面(带监控画面)

为什么要这个小服务器:
    页面直接用 file:// 打开时, 浏览器会拦掉对 http://car.local 的 fetch(跨域),
    拿不到 /status 的超声距离。这里用本地服务器把 /car/* 转发给小车,
    页面和代理同源, 一切正常。

用法:
    python remote.py                      # 默认 8000 端口, 车地址 http://car.local
    python remote.py --port 8080
    python remote.py --car http://192.168.31.188
    然后浏览器打开 http://localhost:8000

页面功能:
    - 实时监控画面(直连车端 :81 视频流, 延迟最低)
    - 方向键 / WASD 遥控, 按住持续走, 松开自动停
    - 云台上下
    - 实时超声距离
    - 低速档开关
"""

import argparse
import collections
import http.server
import json
import os
import socketserver
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import requests

# 全局 Session: 复用连接 + 不走系统代理。
# 用 urllib.urlopen 时实测每次 2~5 秒(它会去读 Windows 系统代理设置, 绕一圈),
# 换成 requests.Session 且 trust_env=False 后回到 200ms 量级。
_SESS = requests.Session()
_SESS.trust_env = False

# 默认用 IP 而不是 car.local: 实测 mDNS 解析经常卡住(超时 3 秒),
# 表现为"按了没反应""松开还在走"。IP 直连稳定得多。
# 车重启后 IP 若变化, 用 --car http://新IP 覆盖, 或在路由器里绑定 MAC 固定 IP。
CAR = "http://192.168.31.188"

HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, user-scalable=no">
<title>ESP32-S3 小车遥控</title>
<style>
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
  body {
    margin: 0; min-height: 100vh; background: #0e1116; color: #e6edf3;
    font-family: "Segoe UI", "Microsoft YaHei", system-ui, sans-serif;
    display: flex; flex-direction: column; align-items: center; padding: 14px;
    user-select: none;
  }
  h1 { font-size: 17px; font-weight: 600; margin: 0 0 12px; letter-spacing: .5px; color: #8b98a5; }
  .wrap { display: flex; gap: 18px; flex-wrap: wrap; justify-content: center; width: 100%; max-width: 380px; }
  .video-box {
    flex: 1 1 560px; min-width: 300px; background: #05070a; border-radius: 12px;
    overflow: hidden; border: 1px solid #1f2630; position: relative; aspect-ratio: 4/3;
  }
  .video-box img { width: 100%; height: 100%; object-fit: contain; display: block; }
  .badge {
    position: absolute; left: 10px; top: 10px; background: rgba(0,0,0,.65);
    padding: 4px 10px; border-radius: 20px; font-size: 12px; color: #7ee787;
    font-variant-numeric: tabular-nums;
  }
  .badge2 {
    position: absolute; right: 10px; top: 10px; background: rgba(31,111,235,.85);
    padding: 4px 10px; border-radius: 20px; font-size: 12px; color: #fff;
    cursor: pointer; user-select: none;
  }
  .badge2:active { background: #1f6feb; }
  .panel { flex: 1 1 auto; display: flex; flex-direction: column; gap: 12px; }
  .pad { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
  .pad button {
    height: 74px; border-radius: 10px; border: 1px solid #2a3340; background: #161c24;
    color: #c9d4e0; font-size: 22px; font-weight: 600; cursor: pointer;
    transition: background .08s, transform .08s, border-color .08s;
  }
  .pad button:hover { background: #1d2531; }
  .wk { display: block; font-size: 11px; font-style: normal; line-height: 14px; color: #6e7d8c; }
  .pad button:active, .pad button.on { background: #1f6feb; border-color: #388bfd; color: #fff; transform: scale(.96); }
  .pad .stop { background: #2b1518; border-color: #5c2126; color: #ff7b72; }
  .pad .stop:active, .pad .stop.on { background: #da3633; border-color: #f85149; color: #fff; }
  .row { display: flex; gap: 8px; }
  .row button {
    flex: 1; height: 42px; border-radius: 9px; border: 1px solid #2a3340; background: #161c24;
    color: #c9d4e0; font-size: 13px; cursor: pointer;
  }
  .row button:active, .row button.on { background: #1f6feb; border-color: #388bfd; color: #fff; }
  .row input {
    flex: 1; height: 40px; border-radius: 9px; border: 1px solid #2a3340;
    background: #0d1218; color: #c9d4e0; font-size: 13px; padding: 0 12px;
    font-family: inherit; user-select: text;
  }
  .stat {
    background: #10161d; border: 1px solid #1f2630; border-radius: 10px; padding: 12px 14px;
    display: flex; justify-content: space-between; align-items: baseline;
  }
  .stat .k { font-size: 12px; color: #7d8b99; }
  .stat .v { font-size: 22px; font-weight: 600; color: #7ee787; font-variant-numeric: tabular-nums; }
  .hint { font-size: 12px; color: #5b6773; line-height: 1.7; }
  kbd {
    background: #1b222c; border: 1px solid #2a3340; border-bottom-width: 2px;
    border-radius: 4px; padding: 1px 5px; font-size: 11px; color: #9aa8b6;
  }
</style>
</head>
<body>
<h1>ESP32-S3 小车遥控</h1>
<div class="wrap">
  <div class="video-box">
    <img id="stream" alt="车端画面">
    <div class="badge" id="vbadge" style="cursor:pointer" title="画面卡住时点这里重连">视频流</div>
    <div class="badge2" id="resbtn" title="点一下在 高清(640x480/10fps) 与 流畅(320x240/20fps) 之间切换">清晰度: 高清</div>
  </div>
  <div class="panel">
    <div class="row">
      <button id="mManual">遥控模式</button>
      <button id="mSeek">避障寻人</button>
    </div>
    <div class="row">
      <input id="target" value="人" placeholder="要找什么: 人 / 红色的包 / 椅子"
             title="填什么就找什么, 由云端按文字识别；回车或点「避障寻人」生效">
    </div>
    <div class="row">
      <button id="voice">语音监听: 关</button>
    </div>
    <div class="hint" id="voicehint" style="display:none">
      正在监听… 说「小车去找蓝色水桶」按目标寻物，说「小车过来」直接寻人。
    </div>
    <div class="hint" id="modehint">当前: 遥控模式(手动控制, 避障寻人关闭)</div>
  </div>
  <div class="panel" id="seekpanel" style="display:none">
    <div class="hint" id="seekstat">启动中...</div>
    <pre id="seeklog" style="max-height:300px;overflow:auto;font-size:12px;line-height:1.45;background:#12161c;color:#8fd694;padding:10px;border-radius:8px;margin:0;white-space:pre-wrap;word-break:break-all"></pre>
    <div class="row" style="margin-top:8px">
      <button id="logbottom">↓ 跳到最新(恢复自动刷新)</button>
    </div>
  </div>
  <div class="panel" id="controlpanel">
    <div class="stat"><span class="k">前方距离</span><span class="v" id="dist">--</span></div>
    <div class="pad">
      <div></div>
      <button data-cmd="forward">▲<span class="wk">W</span></button>
      <div></div>
      <button data-cmd="left">◀<span class="wk">A</span></button>
      <button class="stop" data-cmd="stop">■<span class="wk">空格</span></button>
      <button data-cmd="right">▶<span class="wk">D</span></button>
      <div></div>
      <button data-cmd="backward">▼<span class="wk">S</span></button>
      <div></div>
    </div>
    <div class="row">
      <button data-cmd="ytup">云台 ▲</button>
      <button data-cmd="ytdown">云台 ▼</button>
    </div>
    <div class="row">
      <button id="slow">低速档: 关</button>
      <button data-cmd="stop">急停</button>
    </div>
    <div class="row">
      <button id="usbtn" title="固件读超声时 pulseIn 会阻塞, 关掉它视频流更顺；寻人模式会自动打开">超声波: 关</button>
    </div>
    <div class="hint">
      键盘 <kbd>W</kbd><kbd>A</kbd><kbd>S</kbd><kbd>D</kbd> 或方向键控制,
      <kbd>空格</kbd> 停车。按住持续走, 松开自动停。
      若按键没反应: 先点一下页面空白处(确保焦点在本页), 并切到英文输入法。
    </div>
  </div>
</div>
<script>
const CAR = "__CAR__";
const STREAM = CAR + ":81/stream";

// ====================== 双模式: 遥控 / 避障寻人 ======================
// 两种模式互斥。寻人时遥控面板整体隐藏且 send() 直接返回,
// 防止手动指令和寻人指令同时打在车上把状态机打乱。
let MODE = "manual";
let RES = "vga";          // 视频清晰度: vga=640x480 高清 / qvga=320x240 流畅
                          // (声明必须在这里: applyMode 在页面加载早期就会读它)
let usOn = false;         // 超声波: 遥控看视频时默认关(固件读超声会阻塞, 拖慢视频流)
const el = (id) => document.getElementById(id);
const mManual = el("mManual"), mSeek = el("mSeek");
const ctrlBox = el("controlpanel"), seekBox = el("seekpanel");
const sLog = el("seeklog"), sStat = el("seekstat"), mHint = el("modehint");

function applyMode(m) {
  MODE = m;
  const seek = (m === "seek");
  setStream(!seek);      // 寻人程序用 /snap 抓帧, 和 :81 流抢 socket, 进寻人就断开画面
  ctrlBox.style.display = seek ? "none" : "";
  seekBox.style.display = seek ? "" : "none";
  mManual.style.background = seek ? "" : "#2f6f3e";
  mSeek.style.background = seek ? "#2f6f3e" : "";
  mHint.textContent = seek
    ? "当前: 避障寻人(遥控已关闭, 车自动寻人, 不接受手动指令)"
    : "当前: 遥控模式(手动控制, 避障寻人关闭)";
  if (seek) { RES = 'vga'; paintRes(); }   // 服务端进寻人时已强制切回 640x480
  // 回遥控模式: 按开关状态恢复超声(寻人退出时固件那边可能还开着, 会拖慢视频流)
  if (!seek) setUs(usOn);
}

const tEl0 = el('target');
let CUR_TARGET = tEl0 ? (tEl0.value.trim() || "人") : "人";
if (tEl0) tEl0.addEventListener('keydown', e => {
  if (e.key === 'Enter') { e.preventDefault(); setMode('seek'); }
});

async function setMode(m, silent) {
  const _t = el("target");
  const _nt = (m === "seek" && _t) ? _t.value.trim() : "";
  // 用户 2026-12-21: 寻人途中输入新目标并回车 -> 立即停旧目标、重开新一轮。
  // 所以"已在 seek"不能直接 return, 只要目标变了就要往下走。
  const _switch = (m === "seek" && _nt && _nt !== CUR_TARGET);
  if (m === MODE && !_switch) return;
  // 换目标不弹确认框, 首次进入才弹
  if (m === "seek" && !silent && MODE !== "seek"
      && !confirm("进入避障寻人模式? 遥控会立即关闭")) return;
  try {
    // 目标从输入框带过去: /mode/seek?target=红色的包
    const tEl = el("target");
    const q = (m === "seek" && _nt) ? "?target=" + encodeURIComponent(_nt) : "";
    await fetch("/mode/" + m + q, { cache: "no-store" });
  } catch (e) { alert("切换失败: " + e); return; }
  if (m === "seek" && _nt) CUR_TARGET = _nt;
  applyMode(m);
  if (m === "seek") pollSeek();
}

mManual.onclick = () => setMode("manual");
mSeek.onclick = () => setMode("seek");

async function pollSeek() {
  if (MODE !== "seek") return;
  try {
    const r = await fetch("/seeklog", { cache: "no-store" });
    const txt = await r.text();
    const s = await (await fetch("/mode", { cache: "no-store" })).json();
    const stat = s.running ? ("寻人运行中 " + s.elapsed + "s") : "寻人已停止";
    // 用户往上翻看历史时冻结日志, 不把他拽回底部(用户 2026-12-21):
    // 只有"刷新前就停在底部"才跟随最新; 滚回底部自动恢复实时刷新。
    const atBottom = sLog.scrollHeight - sLog.scrollTop - sLog.clientHeight < 40;
    if (!atBottom) {
      sStat.textContent = stat + " · 日志已暂停(滚到底部恢复)";
      return;
    }
    sLog.textContent = txt;
    sLog.scrollTop = sLog.scrollHeight;
    sStat.textContent = stat;
  } catch (e) {}
}
setInterval(pollSeek, 1500);
(function () {
  const b = el('logbottom');
  if (b) b.onclick = () => {
    const box = el('seeklog');
    if (box) box.scrollTop = box.scrollHeight;
    pollSeek();
  };
})();
fetch("/mode", { cache: "no-store" }).then(r => r.json())
  .then(s => applyMode(s.mode)).catch(() => {});

// 控制命令直连车端: 不经过本地代理(少一跳转发), no-cors 模式不等待响应体,
// 命令发出去就算成功。
function send(cmd) {
  if (MODE === 'seek') return;   // 寻人模式下遥控全线禁用, 避免抢指令
  fetch(CAR + '/' + cmd, { mode: 'no-cors', cache: 'no-store', keepalive: true }).catch(() => {});
}

// 按住持续发命令。300ms 太密: ESP32 的 Web 服务是单线程串行处理, 请求会堆积,
// 反而是"按下去一顿一顿"的主因。放到 1 秒, 并把固件看门狗放长到 3 秒,
// 避免心跳间隔和看门狗打架导致中途刹车。
let holdTimer = null;
function startHold(cmd) {
  if (cmd === 'stop') { stopHold(); send('stop'); return; }
  clearInterval(holdTimer);
  send(cmd);
  // 1.5s 重发一次: 固件看门狗是 3s, 留一倍余量就够;
  // 每秒一条会让车端 WebServer 频繁打断 :81 视频流
  holdTimer = setInterval(() => send(cmd), 1500);
}
function stopHold() {
  clearInterval(holdTimer);
  holdTimer = null;
  send('stop');
}

// 看门狗放长到 3 秒: 遥控时人手速不会比这慢, 又能在浏览器/网络断开时兜底刹车
send('watchdog?ms=3000');

document.querySelectorAll('[data-cmd]').forEach(btn => {
  const cmd = btn.dataset.cmd;
  const down = e => { e.preventDefault(); btn.classList.add('on'); startHold(cmd); };
  const up = e => { e.preventDefault(); btn.classList.remove('on'); stopHold(); };
  btn.addEventListener('mousedown', down);
  btn.addEventListener('mouseup', up);
  btn.addEventListener('mouseleave', up);
  btn.addEventListener('touchstart', down, { passive: false });
  btn.addEventListener('touchend', up, { passive: false });
});

// 云台是短脉冲: 点一下转一小段, 自己会停
document.querySelectorAll('[data-cmd="ytup"],[data-cmd="ytdown"]').forEach(btn => {
  btn.onmousedown = null; btn.onmouseup = null;
  const cmd = btn.dataset.cmd;
  const pulse = () => { send(cmd); setTimeout(() => send('ytstop'), 350); };
  btn.onclick = pulse;
  btn.ontouchstart = e => { e.preventDefault(); pulse(); };
});

// 键盘
const keys = { w: 'forward', s: 'backward', a: 'left', d: 'right',
               arrowup: 'forward', arrowdown: 'backward', arrowleft: 'left', arrowright: 'right' };
// 键盘(捕获阶段): 忽略输入法组合键(e.isComposing)和自动重复(e.repeat)。
// 中文输入法开着时 keydown 会被 IME 吞掉, 这是"按 W/A/S/D 没反应"最常见的原因;
// 忽略 repeat 是因为按住靠 holdTimer 每 1s 重发, 不靠系统连发。
addEventListener('keydown', e => {
  if (e.isComposing || e.repeat) return;
  // 焦点在输入框(比如"要找什么")时, 字母 w/a/s/d 是在打字, 绝不能当遥控指令
  const tg = e.target;
  if (tg && (tg.tagName === 'INPUT' || tg.tagName === 'TEXTAREA')) return;
  const k = (e.key || '').toLowerCase();
  if (k === ' ' || k === 'spacebar') { e.preventDefault(); stopHold(); return; }
  if (keys[k]) { e.preventDefault(); startHold(keys[k]); }
}, true);
addEventListener('keyup', e => {
  const tg = e.target;
  if (tg && (tg.tagName === 'INPUT' || tg.tagName === 'TEXTAREA')) return;
  const k = (e.key || '').toLowerCase();
  if (k === ' ' || k === 'spacebar' || keys[k]) stopHold();
}, true);

// 低速档开关
let slowOn = false;
document.getElementById('slow').onclick = function () {
  slowOn = !slowOn;
  this.textContent = '低速档: ' + (slowOn ? '开' : '关');
  this.classList.toggle('on', slowOn);
  send(slowOn ? 'slowon' : 'slowoff');
};

// 超声波开关(用户 2026-12-21): 固件读超声用 pulseIn, 会阻塞采集/推流,
// 遥控看视频时默认关掉; 需要测距时按一下打开。寻人模式由寻人程序自己打开。
function paintUs() {
  const b = el('usbtn');
  if (!b) return;
  b.textContent = '超声波: ' + (usOn ? '开' : '关');
  b.classList.toggle('on', usOn);
}
function setUs(on) {
  usOn = !!on;
  fetch('/car/us?on=' + (usOn ? 1 : 0), { cache: 'no-store' }).catch(() => {});
  paintUs();
  const d = el('dist');
  if (d && !usOn) { d.textContent = '超声已关'; d.style.color = '#7d8b99'; }
}
(function () {
  const b = el('usbtn');
  if (b) b.onclick = () => setUs(!usOn);
  paintUs();
})();

// 状态轮询放到 5 秒: ESP32 的 Web 服务是单线程串行处理, :80 的每次请求都会
// 打断 :81 的 MJPEG 发送(同一套 WiFi 栈), 轮询越密视频越顿。
// 遥控面板隐藏(寻人模式)时干脆不轮询。
setInterval(async () => {
  const cp = el('controlpanel');
  if (cp && cp.style.display === 'none') return;
  if (!usOn) return;          // 超声关着就别去读, 让车端把时间全留给视频流
  try {
    const r = await fetch('/car/status', { cache: 'no-store' });
    const j = await r.json();
    const d = j.dist;
    const distEl = document.getElementById('dist');
    distEl.textContent = (d > 0 ? d.toFixed(1) + ' cm' : '无回波');
    distEl.style.color = d > 0 && d < 25 ? '#ff7b72' : '#7ee787';
  } catch (e) {}
}, 5000);

// ====================== 画面 ======================
// 每次现取 DOM: applyMode() 在脚本加载早期就会调用, 这里不能用 const 提前绑定(TDZ)
let liveTimer = null;
function setStream(on) {
  const img = el('stream'), badge = el('vbadge');
  if (!img) return;
  if (liveTimer) { clearInterval(liveTimer); liveTimer = null; }
  if (on) {
    if (!img.getAttribute('src') || img.src.indexOf('/live.jpg') >= 0) {
      img.src = STREAM + '?t=' + Date.now();
      if (badge) badge.textContent = '视频流';
    }
  } else {
    // 寻人模式: 不能接 :81 流(和寻人的 /snap 抢 socket),
    // 改成轮询车"最近一次抓拍"的静态图, 1.5 秒一张, 走本地文件不碰车
    const tick = () => {
      img.src = '/live.jpg?t=' + Date.now();
      // 判定文字也一起取: 车每次拍照判定都会写 live.json(见 publish_live),
      // 网页上就能直接看到"这一张判的是什么"。
      fetch('/live.json?t=' + Date.now()).then(r => r.ok ? r.json() : null).then(j => {
        if (j && badge) badge.textContent = (j.note || '寻人中') + ' · ' + (j.t || '');
      }).catch(() => {});
    };
    tick();
    liveTimer = setInterval(tick, 800);
    if (badge) badge.textContent = '寻人中 · 最近抓拍';
  }
}
setStream(true);

// MJPEG 是长连接: 车端缓冲堆积或流断了, 浏览器不会自己恢复, 画面就"卡死"。
// 点左上角标签重连一次(断 250ms 再连), 比刷新整页快。
function reconnectStream() {
  const im = el('stream');
  if (!im || MODE === 'seek') return;
  im.removeAttribute('src');
  setTimeout(() => { im.src = STREAM + '?t=' + Date.now(); }, 250);
}
(function () {
  const badge = el('vbadge'), img = el('stream');
  if (badge) badge.onclick = reconnectStream;
  if (img) img.onerror = () => { if (MODE !== 'seek') setTimeout(reconnectStream, 1000); };
})();

// ====================== 清晰度: 高清 640x480 / 流畅 320x240 ======================
// 由车端固件 /res?fs=vga|qvga 实时切换(需要新固件, 老固件返回 404 会提示重烧)。
// 寻人模式禁止降清晰度: seek_person.py 的 FX/CENTER_X/CLOUD_MIN_W_PX 全按 640x480 标定,
// 320x240 会让框宽减半、距离翻倍, 判定全错。
function paintRes() {
  const b = el('resbtn');
  if (b) b.textContent = '清晰度: ' + (RES === 'vga' ? '高清' : '流畅');
}
async function setRes(r) {
  if (MODE === 'seek') { alert('寻人模式下固定高清: 320x240 会让识别和测距全错'); return; }
  try {
    const t = await (await fetch('/car/res?fs=' + r, { cache: 'no-store' })).text();
    if (t.indexOf('vga') < 0) { alert('车端固件还不支持切换清晰度, 需要重新烧录固件'); return; }
    RES = r; paintRes(); reconnectStream();
  } catch (e) {
    alert('切换失败: ' + e.message);
  }
}
(function () {
  const b = el('resbtn');
  if (b) b.onclick = () => setRes(RES === 'vga' ? 'qvga' : 'vga');
  paintRes();
})();

// ====================== 语音监听: 叫车 / 说目标 -> 自动避障寻人 ======================
// 只认本地说法, 不认单个"过来"(闲聊太容易误触发)
const VOICE_WORDS = ['小车过来', '车过来', '小车来', '过来一下', '过来吧', '来一下'];
// 目标词只从 找/拿/取/寻 后面取; 只在"最终识别结果"上触发 ——
// 中间态会把一句话截成半截("小车去找蓝色"), 拿它当目标会先开一轮再切一轮
function parseVoiceTarget(txt) {
  const t = txt.replace(/[，,。.!！?？\s]/g, '');
  // 「把蓝色的水桶拿过来」必须排在前面: 否则通用式会把"过来"当成目标词
  const pats = [/把(.+?)(?:拿|找|取)(?:过来|来)/,
                /(?:找|拿|取|寻)(?:一下|一找)?(.+?)(?:过来|过去|吧|呗|嘛|谢谢|$)/];
  for (const p of pats) {
    const m = t.match(p);
    if (!m) continue;
    const g = (m[1] || '').trim();
    if (g.length < 1 || g.length > 12) continue;
    if (/^(过来|过去|一下|一找|吧|呗|嘛|了|那个|这个)$/.test(g)) continue;
    return g;
  }
  return '';
}
const vBtn = el('voice'), vHint = el('voicehint');
const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
let voiceOn = false, recog = null, vRestart = null, vTimer = null;

// 语音解出的目标落地: 先填进输入框, 再切模式 ——
// setMode 会带上 target= 参数, 并且在"已在寻人且目标变了"时自动停旧目标重开
function actVoiceTarget(tgt) {
  vTimer = null;
  if (!tgt) return;
  const iEl = el('target');
  if (iEl) iEl.value = tgt;
  vHint.textContent = (tgt === '人') ? '识别到叫车 -> 寻人'
                                     : `识别到找「${tgt}」-> 进入避障寻物`;
  setMode('seek', true);              // 语音触发不弹 confirm
}

function vStart() {
  recog = new SR();
  recog.lang = 'zh-CN';
  recog.continuous = true;
  recog.interimResults = true;
  recog.onresult = (e) => {
    let txt = '', finalTxt = '';
    for (let i = e.resultIndex; i < e.results.length; i++) {
      const t = e.results[i][0].transcript;
      txt += t;
      if (e.results[i].isFinal) finalTxt += t;
    }
    txt = txt.replace(/[\s,，。.!！?？]/g, '');
    if (!txt) return;
    vHint.textContent = '听到: ' + txt;
    // Chrome 的 continuous 模式经常只给中间结果、迟迟不给 final,
    // 所以不能死等 final: 用 700ms 静默去抖 —— 话说完不再变长才当指令,
    // 既避开"小车去找蓝色"这种半截词, 也不会因为 final 不来而整个失效。
    const tgt = parseVoiceTarget(finalTxt || txt);
    if (tgt) {
      clearTimeout(vTimer);
      if (finalTxt) actVoiceTarget(tgt);
      else vTimer = setTimeout(() => actVoiceTarget(tgt), 700);
      return;
    }
    if (finalTxt && VOICE_WORDS.some(w => finalTxt.includes(w))) {
      clearTimeout(vTimer);
      actVoiceTarget('人');            // 叫车 = 找人
    }
  };
  recog.onend = () => { if (voiceOn) vRestart = setTimeout(vStart, 600); };
  recog.onerror = (e) => {
    if (e.error === 'not-allowed' || e.error === 'service-not-allowed') {
      vHint.textContent = '麦克风被拒绝: 用 http://localhost 打开并允许麦克风';
      vStop();
    }
  };
  try { recog.start(); } catch (err) {}
}

function vStop() {
  voiceOn = false;
  clearTimeout(vRestart);
  clearTimeout(vTimer);
  if (recog) { try { recog.onend = null; recog.stop(); } catch (e) {} recog = null; }
  vBtn.textContent = '语音监听: 关';
  vBtn.classList.remove('on');
  vHint.style.display = 'none';
}

vBtn.onclick = () => {
  if (voiceOn) { vStop(); return; }
  if (!SR) { alert('这个浏览器不支持语音识别, 请用 Chrome 或 Edge'); return; }
  voiceOn = true;
  vBtn.textContent = '语音监听: 开';
  vBtn.classList.add('on');
  vHint.style.display = '';
  vHint.textContent = '正在监听… 说「小车去找蓝色水桶」或「小车过来」';
  vStart();
};

// 预热: 页面加载时先发几个请求把 TCP 连接建立好,
// 避免第一次按方向键时还要现建连接(那一下最容易感觉"迟钝")
send('stop');   // 页面加载只预热一条 stop(原来发 3 条, 白白打断视频流两次)
</script>
</body>
</html>
"""


# ====================== 双模式: 遥控 / 避障寻人 ======================
# 同一时刻只允许一种模式控制车。寻人模式下 seek_person.py 以子进程运行,
# 期间遥控请求一律拒绝(除 stop/status), 防止两边指令同时打在车上互相覆盖
MODE = "manual"                    # manual | seek
_SEEK_PROC = None
_SEEK_LOG = collections.deque(maxlen=400)
_SEEK_STARTED = 0.0
_MODE_LOCK = threading.Lock()

# 云端 key 只从环境变量读: 不写进源码, 不打印到日志/页面(用户 2026-12-20 定)
API_KEY = os.environ.get("ZHIPU_API_KEY") or os.environ.get("GLM_API_KEY") or ""
SEEK_PY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "seek_person.py")
# --snap: 每拍单帧拍照, 不和页面的 :81 视频流抢 socket; --no-show: 不开 OpenCV 窗口
SEEK_ARGS = ["--snap", "--depth", "--no-show"]

# 当前要找的目标(页面输入框): 默认"人"; 可以是任意中文描述, 如"红色的包"
_TARGET = "人"


def _set_target(t):
    global _TARGET
    _TARGET = (t or "人").strip() or "人"


def _seek_reader(proc):
    """把子进程输出搬到内存队列, 页面通过 /seeklog 拉取。"""
    try:
        for line in proc.stdout:
            _SEEK_LOG.append(line.rstrip())
    except Exception:
        pass
    _SEEK_LOG.append("[remote] 寻人进程已退出")


def start_seek():
    global MODE, _SEEK_PROC, _SEEK_STARTED
    with _MODE_LOCK:
        if _SEEK_PROC is not None and _SEEK_PROC.poll() is None:
            MODE = "seek"
            return
        if not os.path.exists(SEEK_PY):
            _SEEK_LOG.append("[remote] 找不到 " + SEEK_PY)
            return
        try:
            _SESS.get(CAR + "/stop", timeout=2.0)   # 切换前先停车
        except Exception:
            pass
        # 寻人必须 640x480: 页面可能把清晰度切到 320x240 了, 而 seek_person.py 的
        # FX/CENTER_X/CLOUD_MIN_W_PX 全按 640x480 标定, 这里强制切回来(老固件 404 无所谓)
        try:
            _SESS.get(CAR + "/res?fs=vga", timeout=3.0)
        except Exception:
            pass
        _SEEK_LOG.clear()
        cmd = [sys.executable, "-u", SEEK_PY] + SEEK_ARGS + ["--goal", _TARGET]
        if API_KEY:
            cmd += ["--api-key", API_KEY]
        else:
            _SEEK_LOG.append("[remote] 没读到 ZHIPU_API_KEY: 本轮寻人只用本地 YOLO")
        # 日志里绝不回显 key: 页面 /seeklog 是明文拉取的
        _SEEK_LOG.append("[remote] 启动: " + " ".join(
            "***" if w == API_KEY else w for w in cmd))
        _SEEK_PROC = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT,
                                      text=True, encoding="utf-8", errors="replace")
        _SEEK_STARTED = time.time()
        threading.Thread(target=_seek_reader, args=(_SEEK_PROC,), daemon=True).start()
        MODE = "seek"


def stop_seek():
    global MODE, _SEEK_PROC
    with _MODE_LOCK:
        p, _SEEK_PROC = _SEEK_PROC, None
        MODE = "manual"
    if p is not None and p.poll() is None:
        try:
            p.terminate()
            p.wait(timeout=6)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass
    for _ in range(2):                              # 退出后连发两次停车
        try:
            _SESS.get(CAR + "/stop", timeout=2.0)
        except Exception:
            pass
    try:
        _SESS.get(CAR + "/us?on=0", timeout=2.0)    # 退出寻人 -> 关掉超声波
    except Exception:
        pass


class Handler(http.server.BaseHTTPRequestHandler):
    def _send(self, body, ctype, code=200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/mode":
            running = _SEEK_PROC is not None and _SEEK_PROC.poll() is None
            body = json.dumps({
                "mode": MODE,
                "running": running,
                "elapsed": round(time.time() - _SEEK_STARTED, 1) if running else 0,
            }).encode("utf-8")
            self._send(body, "application/json; charset=utf-8")
            return
        if self.path.startswith("/mode/seek"):
            # /mode/seek?target=红色的包 —— 目标从页面输入框带过来。
            # 用户 2026-12-21: 输入新目标时, 立即停掉旧目标、马上开始新一轮
            q = urllib.parse.urlparse(self.path).query
            tgt = (urllib.parse.parse_qs(q).get("target") or [""])[0].strip()
            running = _SEEK_PROC is not None and _SEEK_PROC.poll() is None
            if tgt and running and tgt != _TARGET:
                _old = _TARGET
                stop_seek()                 # 先停车 + 杀旧进程
                _set_target(tgt)
                start_seek()
                _SEEK_LOG.append(f"[remote] 目标切换: {_old or '人'} -> {tgt}"
                                 f", 已停止上一轮并立即重开")
            else:
                if tgt:
                    _set_target(tgt)
                start_seek()
            self._send(b'{"mode":"seek"}', "application/json; charset=utf-8")
            return
        if self.path == "/mode/manual":
            stop_seek()
            self._send(b'{"mode":"manual"}', "application/json; charset=utf-8")
            return
        if self.path == "/seeklog":
            self._send("\n".join(_SEEK_LOG).encode("utf-8"),
                       "text/plain; charset=utf-8")
            return
        if self.path in ("/", "/index.html"):
            body = HTML.replace("__CAR__", CAR).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.startswith("/live.json"):
            # 这一张判定图的文字说明(状态/偏差/超声/什么判定), 由 seek_person.publish_live 写
            p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "logs", "frames", "live.json")
            try:
                with open(p, "rb") as f:
                    body = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
            return
        if self.path.startswith("/live.jpg"):
            # 寻人模式下"车最近一次抓拍的画面": 由 seek_person.py 每拍覆盖写
            # logs/frames/live.jpg。走本地文件, 不占车端 :81/:80 socket。
            p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "logs", "frames", "live.jpg")
            try:
                with open(p, "rb") as f:
                    body = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
            return
        if self.path.startswith("/car/"):
            sub = self.path[5:].split("?")[0].strip("/")
            # 寻人模式下拒绝一切手动运动指令(只放行 stop/状态查询),
            # 否则遥控和寻人会同时给车下指令, 状态机直接乱
            if MODE == "seek" and sub not in ("stop", "status", "dist"):
                self._send(b'{"error":"seek mode, manual control disabled"}',
                           "application/json; charset=utf-8", 409)
                return
            url = CAR + self.path[4:]
            try:
                r = _SESS.get(url, timeout=3.0)      # trust_env=False, 不绕系统代理
                body = r.content
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as e:
                self.send_response(502)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", "0")
                self.end_headers()
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, *a):
        pass


class DualStackServer(socketserver.ThreadingTCPServer):
    """双栈监听: Windows 上 localhost 优先解析成 IPv6 ::1,
    只监听 IPv4 的话每次连接都要等 2 秒超时才回退(实测 2075ms vs 2ms)。
    开 IPV6_V6ONLY=0 让同一个端口同时吃 IPv4 和 IPv6, 彻底消除这个等待。
    """
    address_family = socket.AF_INET6
    allow_reuse_address = True

    def server_bind(self):
        self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        super().server_bind()


def main():
    global CAR
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--car", default=CAR)
    a = ap.parse_args()
    CAR = a.car.rstrip("/")
    with DualStackServer(("::", a.port), Handler) as srv:
        print(f"遥控页面: http://127.0.0.1:{a.port}   (别用 localhost, 会慢 2 秒)")
        print(f"小车地址: {CAR}   按 Ctrl+C 退出")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            print("\n已退出")


if __name__ == "__main__":
    main()
