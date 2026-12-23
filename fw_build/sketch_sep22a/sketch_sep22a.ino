/*
 * ESP32-S3-CAM OV2640 + 电机WiFi遥控
 * 核心: FreeRTOS双核并行 - 视频流跑Core0, 电机控制跑Core1, 真正互不阻塞
 */

#include "esp_camera.h"
#include <WiFi.h>
#include <WebServer.h>
#include <Preferences.h>
#include <ESPmDNS.h>
#include <lwip/sockets.h>

// ====================== 摄像头引脚 ======================
#define CAM_PIN_PWDN   -1
#define CAM_PIN_RESET  -1
#define CAM_PIN_D0      11
#define CAM_PIN_D1       9
#define CAM_PIN_D2       8
#define CAM_PIN_D3      10
#define CAM_PIN_D4      12
#define CAM_PIN_D5      18
#define CAM_PIN_D6      17
#define CAM_PIN_D7      16
#define CAM_PIN_SIOD     4
#define CAM_PIN_SIOC     5
#define CAM_PIN_VYSNC    6
#define CAM_PIN_HREF     7
#define CAM_PIN_XCLK    15
#define CAM_PIN_PCLK    13

// ====================== WiFi ======================
// 车连的路由器/热点(STA)。这样电脑能同时"连车"和"上外网"，云端视觉模型才连得通。
// 注意: ESP32-S3 只支持 2.4GHz。如果路由器是"双频合一"或另有 _5G 名字，填 2.4G 那个。
const char* ssid     = "Xiaomi_EB45";
const char* password = "jh12345678";

// 连不上就回落到自己开热点，避免烧完找不到车
#define AP_FALLBACK_SSID "ESP32-S3-CAR"
#define STA_WAIT_MS      15000     // 等多少毫秒后回落(并打印扫描结果)

// 默认 DHCP: 连不同地方(家里路由器/手机热点/电脑热点)都能用，IP 看串口打印。
// Windows 移动热点网段固定 192.168.137.x，想固定就改成 1 并填下面三行。
#define STA_USE_STATIC   0
#define STA_IP           "192.168.137.50"
#define STA_GW           "192.168.137.1"
#define STA_MASK         "255.255.255.0"

// 单端口80搞定: WebServer处理主页+电机+拍照, 视频流独立FreeRTOS任务
WebServer server(80);

String gSsid, gPass;              // 实际使用的一组(可能来自 NVS)
bool   wifiRestart = false;       // /wifi 改完配置后置位, 由 loop 安全重启网络

// ====================== 底盘电机引脚 (TB6612) ======================
// 实车接线: A 路(PWMA/AIN1/AIN2)实际驱动右侧电机, B 路(PWMB/BIN)驱动左侧。
// 这里把两路引脚定义对调，让 LEFT/RIGHT 名副其实(否则"左转"指令会让车往右转)
// 两个电机是镜像装的, 方向脚也要各对调一次, 否则前进会变后退
#define PWMA_LEFT      47
#define AIN1_LEFT      38
#define AIN2_LEFT      48
#define STBY_CHASSIS   39
#define PWMB_RIGHT     42
#define BIN1_RIGHT     41
#define BIN2_RIGHT     40
// 速度值随引脚一起对调: 保证每个物理轮拿到的 PWM 和调平时完全一致(直行不会突然跑偏)
const int SPEED_LEFT  = 200;
const int SPEED_RIGHT = 204;
const int SPEED_BACK_LEFT  = 180;  // 后退专用 PWM(左轮), 比前进低一点更稳
const int SPEED_BACK_RIGHT = 187;  // 后退专用 PWM(右轮)
const int TURN_LEFT_BACK   = 110;   // 原地左转: 左轮后退
const int TURN_RIGHT_FWD   = 114;   // 原地左转: 右轮前进
const int TURN_LEFT_FWD    = 107;   // 原地右转: 左轮前进   (原本的标定差值 +7, 不动)
const int TURN_RIGHT_BACK  = 114;   // 原地右转: 右轮后退

// ====================== 云台电机引脚 (GPIO19/20/21, STBY接3.3V) ======================
#define PWMA_YT        19
#define AIN2_YT        20
#define AIN1_YT        21
const int SPEED_YT    = 150;   // 原 60 低于云台电机死区: 实测连发 12 次 /ytup /ytdown 画面完全不动。
                               // 150 才能起转; 云台是直流电机无位置反馈, 靠下发时长控制角度
// 低速档要按动作分开: 前进高速 200/204(差 4), 后退高速 180/187(差 7),
// 两类的差值本来就不同, 缩到低速时必须各自保留, 不能共用一个"右轮 +7"
volatile int SPEED_SLOW_LEFT  = 108;  // 低速前进 左轮(可在线改: /slowpwm?l=108&r=112)
volatile int SPEED_SLOW_RIGHT = 112;  // 低速前进 右轮: 保留前进的 +4 (108+4)
volatile int SPEED_SLOW_BACK_LEFT  = 108;  // 低速后退 左轮
volatile int SPEED_SLOW_BACK_RIGHT = 115;  // 低速后退 右轮: 保留后退的 +7 (108+7)

// ====================== LEDC PWM (电机避开TIMER_1/CHANNEL_1) ======================
#define PWM_CH_LEFT    2
#define PWM_CH_RIGHT   3
#define PWM_CH_YT      4
// 5kHz 落在人耳最敏感的频段: 转弯时占空比只有 80/84(约 32%), 电机线圈会在 5kHz
// 上啸叫, 加上转向是 0.06~0.25s 的短脉冲, 听起来就是"哔、哔、哔"。
// 20kHz 已在人耳上限之外, 听不见; TB6612 支持到 100kHz, LEDC 8位 20k*256=5.1MHz < 80MHz, 都够用
#define PWM_FREQ       20000
#define PWM_RES        8

volatile bool slowMode = false;        // 寻路低速模式: /slowon开启, 前进/转向降速(须在电机函数之前声明)

// ====================== 上位机寻人模式支持 ======================
volatile uint16_t      watchdogMs     = 0;      // 看门狗(ms): 0=关; 超时无运动指令自动刹车, 防电脑崩溃后小车一直开
volatile bool          carMoving      = false;  // 当前是否有运动指令在生效
volatile unsigned long lastMoveMs     = 0;      // 最近一次运动指令时刻
volatile unsigned long turnStopAt     = 0;      // 定时转向的停止时刻(0=不定时)
                                                // /left?ms=600 收到就转 600ms 自己停,
                                                // 时长由固件计时, 不受 WiFi/HTTP 延迟影响
                                                // (上位机计时实测误差 ±300ms = ±20°)
volatile bool          fwdActive      = false;  // 当前是否在前进(前向超声刹车只对前进生效)
volatile float         usBrakeCm      = 8.0f;   // 前向超声刹车(cm): 前进中障碍进到这个距离内立刻停
                                                // 0=关; 在线改 /brake?cm=25
                                                // 8cm 是给 15cm 窄通道留余量(通道过不去时两侧各只剩 ~7cm)

void initMotors()
{
    pinMode(AIN1_LEFT,    OUTPUT);
    pinMode(AIN2_LEFT,    OUTPUT);
    pinMode(BIN1_RIGHT,   OUTPUT);
    pinMode(BIN2_RIGHT,   OUTPUT);
    pinMode(STBY_CHASSIS, OUTPUT);
    digitalWrite(STBY_CHASSIS, HIGH);
    pinMode(AIN1_YT, OUTPUT); pinMode(AIN2_YT, OUTPUT);

    ledcSetup(PWM_CH_LEFT,  PWM_FREQ, PWM_RES);
    ledcSetup(PWM_CH_RIGHT, PWM_FREQ, PWM_RES);
    ledcSetup(PWM_CH_YT,    PWM_FREQ, PWM_RES);
    ledcAttachPin(PWMA_LEFT,  PWM_CH_LEFT);
    ledcAttachPin(PWMB_RIGHT, PWM_CH_RIGHT);
    ledcAttachPin(PWMA_YT,    PWM_CH_YT);
    carStop(); ytStop();
    Serial.println("[MOTOR] OK");
}

// ====================== 底盘/云台控制 ======================
void carStop()     { digitalWrite(AIN1_LEFT,LOW);digitalWrite(AIN2_LEFT,LOW);ledcWrite(PWM_CH_LEFT,0);digitalWrite(BIN1_RIGHT,LOW);digitalWrite(BIN2_RIGHT,LOW);ledcWrite(PWM_CH_RIGHT,0); carMoving = false; fwdActive = false;}
void carForward()  { int sl=slowMode?SPEED_SLOW_LEFT:SPEED_LEFT, sr=slowMode?SPEED_SLOW_RIGHT:SPEED_RIGHT; digitalWrite(AIN1_LEFT,HIGH);digitalWrite(AIN2_LEFT,LOW);ledcWrite(PWM_CH_LEFT,sl);digitalWrite(BIN1_RIGHT,LOW);digitalWrite(BIN2_RIGHT,HIGH);ledcWrite(PWM_CH_RIGHT,sr); fwdActive = true;}
void carBackward() { int sl=slowMode?SPEED_SLOW_BACK_LEFT:SPEED_BACK_LEFT, sr=slowMode?SPEED_SLOW_BACK_RIGHT:SPEED_BACK_RIGHT; digitalWrite(AIN1_LEFT,LOW);digitalWrite(AIN2_LEFT,HIGH);ledcWrite(PWM_CH_LEFT,sl);digitalWrite(BIN1_RIGHT,HIGH);digitalWrite(BIN2_RIGHT,LOW);ledcWrite(PWM_CH_RIGHT,sr); fwdActive = false;}
// 原地自转: 两轮反向, 绕车心转, 车心不位移(左转=左轮后退+右轮前进)
void carLeft()     { digitalWrite(AIN1_LEFT,LOW);digitalWrite(AIN2_LEFT,HIGH);ledcWrite(PWM_CH_LEFT,TURN_LEFT_BACK);digitalWrite(BIN1_RIGHT,LOW);digitalWrite(BIN2_RIGHT,HIGH);ledcWrite(PWM_CH_RIGHT,TURN_RIGHT_FWD); fwdActive = false;}
void carRight()    { digitalWrite(AIN1_LEFT,HIGH);digitalWrite(AIN2_LEFT,LOW);ledcWrite(PWM_CH_LEFT,TURN_LEFT_FWD);digitalWrite(BIN1_RIGHT,HIGH);digitalWrite(BIN2_RIGHT,LOW);ledcWrite(PWM_CH_RIGHT,TURN_RIGHT_BACK); fwdActive = false;}
// 差速弧线: s=-100..100 (负=左弧, 正=右弧), 两轮同时转, 车走弧线而不是原地打转
void carArc(int s) {
    // 左右电机特性不同(右轮需 +5 补偿)，弧线必须在各自基准上做比例增减，不能用同一基准
    int bl = slowMode ? SPEED_SLOW_LEFT : SPEED_LEFT;
    int br = slowMode ? SPEED_SLOW_RIGHT : SPEED_RIGHT;
    if (s < -100) s = -100;
    if (s >  100) s =  100;
    // 差速用"同一个增量 d"加减, 不再各按自己的基准等比缩放:
    // 等比缩放会把 br-bl 的固定补偿(右轮 +4)放大, 转弯越大偏得越多。
    // 现在两侧增减的是同一个数, 电机之间的标定差值始终保留
    int d = bl * s / 100;
    int l = bl + d;
    int r = br - d;
    if (l < 0) l = 0; if (l > 255) l = 255;
    if (r < 0) r = 0; if (r > 255) r = 255;
    digitalWrite(AIN1_LEFT, HIGH); digitalWrite(AIN2_LEFT, LOW);  ledcWrite(PWM_CH_LEFT, l);
    digitalWrite(BIN1_RIGHT, LOW); digitalWrite(BIN2_RIGHT, HIGH); ledcWrite(PWM_CH_RIGHT, r);
    fwdActive = false;      // 弧线不算"正向直行", 别让前向刹车切断它
}
void ytUp()        { digitalWrite(AIN1_YT,LOW);digitalWrite(AIN2_YT,HIGH);ledcWrite(PWM_CH_YT,SPEED_YT);}
void ytDown()      { digitalWrite(AIN1_YT,HIGH);digitalWrite(AIN2_YT,LOW);ledcWrite(PWM_CH_YT,SPEED_YT);}
void ytStop()      { digitalWrite(AIN1_YT,LOW);digitalWrite(AIN2_YT,LOW);ledcWrite(PWM_CH_YT,0);}

// ====================== 超声波测距 HC-SR04P (Trig=GPIO1, Echo=GPIO2, 3.3V供电) ======================
#define US_TRIG         1
#define US_ECHO         2
volatile float usDist = -1.0f;          // 最近一次距离(cm), -1=超时(前方>4米或没接好)
volatile bool  usEnabled = false;       // 超声波开关: 只有避障寻人模式才开,
                                        // 纯遥控时不测距(省 CPU 和 25ms 的 pulseIn 阻塞)
                                        // 由上位机 /us?on=1 开启, /us?on=0 关闭

static float usMeasure()
{
    digitalWrite(US_TRIG, LOW);
    delayMicroseconds(3);
    digitalWrite(US_TRIG, HIGH);
    delayMicroseconds(10);
    digitalWrite(US_TRIG, LOW);
    // 25000us超时 ≈ 4.3米; 回响脉宽/58 = 厘米
    unsigned long t = pulseIn(US_ECHO, HIGH, 25000);
    return (t == 0) ? -1.0f : (float)t / 58.0f;
}

// ====================== 摄像头初始化 ======================
bool initCamera()
{
    camera_config_t config = {};
    config.pin_pwdn       = CAM_PIN_PWDN;
    config.pin_reset      = CAM_PIN_RESET;
    config.pin_xclk       = CAM_PIN_XCLK;
    config.pin_sccb_scl   = CAM_PIN_SIOC;
    config.pin_sccb_sda   = CAM_PIN_SIOD;
    config.pin_d7         = CAM_PIN_D7;
    config.pin_d6         = CAM_PIN_D6;
    config.pin_d5         = CAM_PIN_D5;
    config.pin_d4         = CAM_PIN_D4;
    config.pin_d3         = CAM_PIN_D3;
    config.pin_d2         = CAM_PIN_D2;
    config.pin_d1         = CAM_PIN_D1;
    config.pin_d0         = CAM_PIN_D0;
    config.pin_vsync      = CAM_PIN_VYSNC;
    config.pin_href       = CAM_PIN_HREF;
    config.pin_pclk       = CAM_PIN_PCLK;

    config.ledc_timer     = LEDC_TIMER_1;
    config.ledc_channel   = LEDC_CHANNEL_1;
    config.xclk_freq_hz   = 24000000;        // OV2640官方最高外部时钟,采集更快
    config.pixel_format   = PIXFORMAT_JPEG;
    config.frame_size     = FRAMESIZE_VGA;     // 640x480: 上位机按 640x480 送 YOLO 和云端,
                                               // QVGA(320x240) 放大后椅子只有 10~25px, 认不出
    config.jpeg_quality   = 12;               // 越小画质越好(ESP32 是 0~63): 20 太糊, 12 兼顾清晰和码率
    config.fb_count       = 3;                // 2→3三缓冲: 采集与网络完全解耦,传感器全速跑
    config.fb_location    = CAMERA_FB_IN_PSRAM;
    config.grab_mode      = CAMERA_GRAB_LATEST;
    config.sccb_i2c_port  = 1;

    Serial.println("[CAM] 24MHz VGA(640x480) q=12 fb=3 WATCHDOG-v2");
    esp_err_t err = esp_camera_init(&config);
    if (err != ESP_OK) { Serial.printf("[CAM] FAIL 0x%x\n", err); return false; }
    Serial.println("[CAM] OK");
    return true;
}

// ====================== FreeRTOS: 视频流任务跑Core0 (完全独立,不阻塞Core1) ======================
static WiFiServer streamServer(81);
// 帧间隔(ms): 高清 VGA 时 100(10fps, 单天线软AP的稳定上限);
// 流畅 QVGA 时 50(20fps, 单帧只 1/3 大小, 链路有空隙重传)
static volatile int frameGapMs = 100;

void streamTask(void *pv)
{
    streamServer.begin();
    Serial.println("[STREAM] Task started on Core 0");

    while (true) {
        WiFiClient client = streamServer.available();
        if (!client) { vTaskDelay(pdMS_TO_TICKS(5)); continue; }

        Serial.println("[STREAM] Client connected");

        client.setNoDelay(true);  // 关闭Nagle算法,小包立即发送,减少TCP延迟

        // 加大TCP发送缓冲到32KB(默认只有几KB),允许JPEG大块数据连续推送
        int sndbuf = 32768;
        setsockopt(client.fd(), SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));

        // 读掉HTTP请求行
        while (client.available()) client.read();

        // MJPEG响应头合并成一次write,减少TCP分段
        static const char mjpegHdr[] =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n"
            "Cache-Control: no-cache\r\n\r\n";
        client.write((const uint8_t*)mjpegHdr, sizeof(mjpegHdr) - 1);

        uint32_t fc = 0;
        unsigned long lastFps = millis();
        // 诊断统计
        uint32_t totalBytes = 0, capMs = 0, sendMs = 0;
        // 帧合并缓冲: 帧头+JPEG+尾部一次拼好,消灭尾部小TCP包(延迟ACK卡顿元凶)
        uint8_t *pkt = NULL;
        size_t pktCap = 0;

        while (client.connected()) {
            // ⓪ 帧率上限: 10fps(100ms)
            //    15fps(66ms)让单天线软AP一直排队, 丢包重传后延迟累积(实测fps在1.5~9剧烈抖动)
            //    降到10fps后链路有空隙重传, 帧率更稳, 感知延迟反而更低
            static uint32_t lastFrameTick = 0;
            unsigned long elapsed = millis() - lastFrameTick;
            if (elapsed < (unsigned long)frameGapMs) vTaskDelay(pdMS_TO_TICKS((unsigned long)frameGapMs - elapsed));
            lastFrameTick = millis();

            // ① 测采集耗时
            unsigned long t0 = millis();
            camera_fb_t *fb = esp_camera_fb_get();
            unsigned long t1 = millis();
            if (!fb) break;

            // ② 整帧拼成一个连续缓冲: --frame头 + JPEG数据 + \r\n
            size_t need = fb->len + 128;
            if (need > pktCap) { free(pkt); pkt = (uint8_t*)malloc(need); pktCap = pkt ? need : 0; }
            if (!pkt) { esp_camera_fb_return(fb); break; }

            int hl = snprintf((char*)pkt, 128,
                "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n",
                (unsigned)fb->len);
            memcpy(pkt + hl, fb->buf, fb->len);
            memcpy(pkt + hl + fb->len, "\r\n", 2);
            size_t total = hl + fb->len + 2;
            esp_camera_fb_return(fb);

            // ③ 阻塞整帧发送(单缓冲已消灭尾部小包); 3秒发不完=链路堵死,主动踢掉客户端快速恢复
            size_t off = 0;
            bool dead = false;
            unsigned long sendStart = millis();
            while (off < total) {
                size_t w = client.write(pkt + off, total - off);
                if (w == 0) {
                    if (!client.connected() || millis() - sendStart > 3000) { dead = true; break; }
                    vTaskDelay(1);
                    continue;
                }
                off += w;
            }
            unsigned long t2 = millis();
            if (dead) break;

            totalBytes += total;
            capMs  += (t1 - t0);
            sendMs += (t2 - t1);

            unsigned long now = millis();
            if (now - lastFps >= 1000) {
                // ④ 一次打印: 帧率/帧大小/采集耗时/发送耗时/WiFi信号/实际码率
                Serial.printf("[DIAG] FPS:%lu avgKB:%lu capMs:%lu sendMs:%lu cli:%d KBps:%lu\n",
                    fc,
                    fc ? (totalBytes/fc/1024) : 0,
                    fc ? (capMs/fc) : 0,
                    fc ? (sendMs/fc) : 0,
                    WiFi.RSSI(),
                    totalBytes/1024);
                fc = 0; totalBytes = 0; capMs = 0; sendMs = 0;
                lastFps = now;
            } else {
                fc++;
            }
        }

        free(pkt); pkt = NULL; pktCap = 0;

        client.stop();
        Serial.println("[STREAM] Client disconnected");
    }
}

// ====================== 联网 ======================
// STA 优先：车去连路由器/热点 -> 电脑这边宽带不断，云端视觉模型连得通。
// 连不上（名字/密码不对、只有5G、信号太弱）就打印扫描结果并回落到自己开热点，
// 之后用 /wifi?ssid=..&pass=.. 在线改，不用重新烧录。
void loadWifiCfg()
{
    Preferences p;
    p.begin("wifi", true);                 // 只读
    gSsid = p.getString("ssid", ssid);
    gPass = p.getString("pass", password);
    p.end();
    Serial.printf("[CFG] 目标WiFi=\"%s\" (来源: %s)\n", gSsid.c_str(),
                  (gSsid == String(ssid)) ? "固件默认" : "上次 /wifi 保存");
}

void scanPrint()
{
    int n = WiFi.scanNetworks();
    Serial.printf("[SCAN] 扫到 %d 个网络(ESP32 只支持 2.4G, 5G 的扫不到):\n", n);
    for (int i = 0; i < n; i++) {
        Serial.printf("  %2d) %-26s RSSI=%4d ch=%2d %s\n", i + 1,
                      WiFi.SSID(i).c_str(), WiFi.RSSI(i), WiFi.channel(i),
                      WiFi.encryptionType(i) == WIFI_AUTH_OPEN ? "开放" : "加密");
    }
    WiFi.scanDelete();
}

void startMdns()
{
    if (MDNS.begin("car")) {
        MDNS.addService("http", "tcp", 80);
        Serial.println("[MDNS] 电脑上可直接用 http://car.local");
    }
}

void startNetwork()
{
    WiFi.mode(WIFI_OFF);
    delay(200);
    loadWifiCfg();

    if (gSsid.length()) {
        WiFi.mode(WIFI_STA);
        WiFi.setSleep(false);      // 必须关省电: 开着省电时推流会断续、延迟飙到几百毫秒
#if STA_USE_STATIC
        IPAddress ip, gw, mask;
        ip.fromString(STA_IP);
        gw.fromString(STA_GW);
        mask.fromString(STA_MASK);
        WiFi.config(ip, gw, mask);
#endif
        WiFi.begin(gSsid.c_str(), gPass.c_str());
        Serial.printf("[STA] 连接 \"%s\" ...\n", gSsid.c_str());
        unsigned long t0 = millis();
        while (WiFi.status() != WL_CONNECTED && millis() - t0 < STA_WAIT_MS) {
            delay(200);
            Serial.print(".");
        }
        Serial.println();
        if (WiFi.status() == WL_CONNECTED) {
            String ip = WiFi.localIP().toString();
            Serial.printf("[STA] 已连上 IP=%s 信号=%d dBm 信道=%d\n", ip.c_str(), WiFi.RSSI(), WiFi.channel());
            Serial.printf("[STA] 电脑端: http://%s   视频流: http://%s:81/stream\n", ip.c_str(), ip.c_str());
            startMdns();
            return;
        }
        Serial.printf("[STA] 连不上 \"%s\" (status=%d, 4=密码错 1=没扫到这个名字)\n",
                      gSsid.c_str(), (int)WiFi.status());
        scanPrint();
        Serial.println("[STA] 3 秒后回落 AP 模式；连上车热点后用 /wifi?ssid=名字&pass=密码 改");
        delay(3000);
    }

    WiFi.mode(WIFI_AP);
    bool apOk = WiFi.softAP(AP_FALLBACK_SSID, NULL, 11, 0, 4);   // 信道11: 信道1是2.4G最拥挤的
    delay(500);
    Serial.printf("[AP] start result: %s\n", apOk ? "SUCCESS" : "FAILED");
    Serial.printf("[AP] SSID=%s (无密码) IP=%s ch=11\n",
                  AP_FALLBACK_SSID, WiFi.softAPIP().toString().c_str());
    startMdns();
}

// ====================== 控制路由 (80端口,跑在Core1,永远秒响应) ======================
// 读 /left?ms=600 或 /right?ms=600 的 ms 参数: 有就由固件定时停车,
// 没有(ms=0)就维持原来的行为 —— 一直转到收到 /stop
// 前进/后退同样支持: /forward?ms=1200 走 1.2 秒自己停(上位机计时会被 HTTP 延迟带偏)
void armTurnTimer() {
    int ms = server.arg("ms").toInt();
    turnStopAt = (ms > 0) ? (millis() + (unsigned long)ms) : 0;
}
void handleForward()  {
    // 前向超声刹车: 已经贴住障碍就拒绝前进, 并回 BLOCKED 让上位机知道
    if (usEnabled && usBrakeCm > 0 && usDist > 0 && usDist < usBrakeCm) {
        carStop();
        Serial.printf("[US] 前方 %.1fcm < %.0fcm -> 拒绝前进\n", usDist, usBrakeCm);
        server.send(200, "text/plain", "BLOCKED");
        return;
    }
    carForward(); lastMoveMs = millis(); carMoving = true; armTurnTimer(); server.send(200,"text/plain","OK");
}
void handleBackward() { carBackward(); lastMoveMs = millis(); carMoving = true; armTurnTimer(); server.send(200,"text/plain","OK"); }
void handleLeft()     { carLeft();     lastMoveMs = millis(); carMoving = true; armTurnTimer(); server.send(200,"text/plain","OK"); }
void handleRight()    { carRight();    lastMoveMs = millis(); carMoving = true; armTurnTimer(); server.send(200,"text/plain","OK"); }
void handleStop()     { turnStopAt = 0; carStop(); ytStop(); server.send(200,"text/plain","OK"); }
void handleYtUp()     { ytUp();        server.send(200,"text/plain","OK"); }
void handleYtDown()   { ytDown();      server.send(200,"text/plain","OK"); }
void handleYtStop()   { ytStop();      server.send(200,"text/plain","OK"); }
  // us_on: 超声是否在采样。dist=-1 有两种含义, 靠这个字段区分:
  //   us_on=0 -> 没开启(遥控模式), dist 是旧值/初始值, 不代表没回波
  //   us_on=1 -> 在采样, dist=-1 才是真的连续超时(前方无回波)
void handleStatus()   { server.send(200, "application/json",
    String("{\"dist\":") + String(usDist, 1)
    + ",\"us_on\":" + (usEnabled ? "1" : "0") + "}"); }

void setup()
{    Serial.begin(115200);
    delay(100);
    Serial.println("\n=== ESP32-S3-CAM (FreeRTOS Dual-Core) ===");
    Serial.printf("[BOOT] PSRAM: %d bytes, Core: %d\n", ESP.getPsramSize(), xPortGetCoreID());

    initMotors();
    // HC-SR04P: Trig=GPIO1输出, Echo=GPIO2输入(3.3V供电, Echo直连安全)
    pinMode(US_TRIG, OUTPUT); digitalWrite(US_TRIG, LOW);
    pinMode(US_ECHO, INPUT);
    Serial.println("[US] HC-SR04P ready (Trig=1, Echo=2)");
    // 摄像头失败不再死等: 否则热点永远起不来, 车就"人间蒸发"连不上
    bool camOk = false;
    for (int i = 0; i < 3 && !camOk; i++) {
        camOk = initCamera();
        if (!camOk) { Serial.printf("[CAM] 第 %d 次失败, 500ms 后重试\n", i + 1); delay(500); }
    }
    if (!camOk) Serial.println("[CAM] 放弃初始化: 热点/控制仍可用, 但无视频");

    // ================= 联网: 先试 STA(连电脑热点), 连不上回落到 AP =================
    startNetwork();

    // ========== 关键: 视频流任务跑Core0, 电机WebServer跑Core1(主循环) ==========
    xTaskCreatePinnedToCore(streamTask, "stream", 8192, NULL, 2, NULL, 0);
    Serial.println("[RTOS] streamTask pinned to Core 0");

    // 80端口: 主页 + 电机控制 (跑在Core1)
    server.on("/forward", HTTP_GET, handleForward);
    server.on("/backward",HTTP_GET, handleBackward);
    server.on("/left",    HTTP_GET, handleLeft);
    server.on("/right",   HTTP_GET, handleRight);
    server.on("/stop",    HTTP_GET, handleStop);
    server.on("/ytup",    HTTP_GET, handleYtUp);
    server.on("/ytdown",  HTTP_GET, handleYtDown);
    server.on("/ytstop",  HTTP_GET, handleYtStop);
    server.on("/status",  HTTP_GET, handleStatus);
    server.on("/dist",    HTTP_GET, [](){ server.send(200, "text/plain", String(usDist, 1)); });
    server.on("/slowon",  HTTP_GET, [](){ slowMode = true;  server.send(200, "text/plain", "slow"); });
    server.on("/slowoff", HTTP_GET, [](){ slowMode = false; server.send(200, "text/plain", "fast"); });
    // 低速档两轮 PWM 在线标定(免重烧): /slowpwm?l=115&r=112  —— 直行跑偏时微调右轮
    server.on("/slowpwm", HTTP_GET, [](){
        if (server.hasArg("l")) { int v = server.arg("l").toInt(); if (v >= 0 && v <= 255) SPEED_SLOW_LEFT = v; }
        if (server.hasArg("r")) { int v = server.arg("r").toInt(); if (v >= 0 && v <= 255) SPEED_SLOW_RIGHT = v; }
        if (slowMode) { carStop(); }   // 停一下让新 PWM 立即生效, 避免旧值继续跑
        server.send(200, "text/plain", String(SPEED_SLOW_LEFT) + "/" + String(SPEED_SLOW_RIGHT));
    });
    // 清晰度切换(免重烧): /res?fs=qvga 320x240 | /res?fs=vga 640x480(默认)
    //                     /res?fs=svga 800x600 | /res?fs=xga 1024x768
    // 用户 2026-12-22: 640x480 里 1.5m 外的桶装水只有 30px 宽, 云端识别不了, 要能拍更高分辨率。
    // 这里给成"运行时切换"而不是把启动默认值改大: SVGA/XGA 吃 PSRAM, 万一初始化/取帧失败,
    // 一句 /res?fs=vga 就能退回来, 不用重新烧录。
    // 上位机(seek_person.py)收到任何分辨率都会先等比缩到 640 再走本地逻辑(YOLO/模板/通道线),
    // 标定不会漂; 高清原图只用来给云端做切块放大。
    server.on("/res", HTTP_GET, [](){
        String fs = server.arg("fs");
        sensor_t *s = esp_camera_sensor_get();
        if (!s) { server.send(500, "text/plain", "no sensor"); return; }
        framesize_t want;
        if      (fs == "qvga") want = FRAMESIZE_QVGA;    // 320x240
        else if (fs == "svga") want = FRAMESIZE_SVGA;    // 800x600
        else if (fs == "xga")  want = FRAMESIZE_XGA;     // 1024x768
        else                   want = FRAMESIZE_VGA;     // 640x480(默认)
        if (s->set_framesize(s, want) != 0) {
            server.send(500, "text/plain", "set_framesize fail");
            return;
        }
        // 丢掉 5 帧旧尺寸的残帧, 否则切换后的头几帧仍是旧尺寸(浏览器会花屏)
        for (int i = 0; i < 5; i++) { camera_fb_t *f = esp_camera_fb_get(); if (f) esp_camera_fb_return(f); }
        frameGapMs = (want == FRAMESIZE_QVGA) ? 50 : 100;
        // 回报实际尺寸: 有些板子 PSRAM 不够, set_framesize 返回 0 但实际没切成
        camera_fb_t *chk = esp_camera_fb_get();
        if (chk) {
            Serial.printf("[CAM] 切到 %s, 实际 %ux%u, 帧间隔 %dms\n",
                          fs.c_str(), chk->width, chk->height, frameGapMs);
            esp_camera_fb_return(chk);
        }
        server.send(200, "text/plain", fs);
    });
    // 寻人模式: 看门狗(ms, 0=关) 与前向超声拦截距离(cm, 默认8)
    server.on("/watchdog",HTTP_GET, [](){ watchdogMs = (uint16_t)server.arg("ms").toInt(); server.send(200, "text/plain", String(watchdogMs)); });
    // 前向超声刹车距离(在线改, 免重烧): /brake?cm=25  (0=关; 默认 8cm)
    server.on("/brake",   HTTP_GET, [](){
        if (server.hasArg("cm")) { float v = server.arg("cm").toFloat(); if (v >= 0 && v <= 100) usBrakeCm = v; }
        server.send(200, "text/plain", String(usBrakeCm, 1));
    });
    // 在线改 WiFi(免重烧): /wifi?ssid=Xiaomi_EB45&pass=jh12345678
    // 保存到 NVS 后自动重连；连不上会再回落 AP，所以不会把自己关在门外
    server.on("/wifi", HTTP_GET, [](){
        String s = server.arg("ssid"), w = server.arg("pass");
        if (s.length() == 0) {
            server.send(200, "text/plain",
                        "用法: /wifi?ssid=名字&pass=密码\n当前目标: " + gSsid +
                        "\n运行模式: " + (WiFi.getMode() == WIFI_AP ? "AP" : "STA"));
            return;
        }
        Preferences p;
        p.begin("wifi", false);
        p.putString("ssid", s);
        p.putString("pass", w);
        p.end();
        wifiRestart = true;
        server.send(200, "text/plain", "已保存: " + s + " ，2 秒后重连");
    });
    server.on("/arc",     HTTP_GET, [](){ carArc(server.arg("s").toInt()); lastMoveMs = millis(); carMoving = true; server.send(200,"text/plain","OK"); });
    // 暗光在线调参(免重烧): /cam?g=0..6(2X..128X) &ae=-2..2 &br=-2..2 &ct=-2..2
    server.on("/cam",     HTTP_GET, [](){
        sensor_t *s = esp_camera_sensor_get();
        if (!s) { server.send(500, "text/plain", "NOCAM"); return; }
        if (server.hasArg("g"))  s->set_gainceiling(s, (gainceiling_t)server.arg("g").toInt());
        if (server.hasArg("ae")) s->set_ae_level(s, server.arg("ae").toInt());
        if (server.hasArg("br")) s->set_brightness(s, server.arg("br").toInt());
        if (server.hasArg("ct")) s->set_contrast(s, server.arg("ct").toInt());
        if (server.hasArg("ex")) s->set_exposure_ctrl(s, server.arg("ex").toInt());
        server.send(200, "text/plain", "CAM OK");
    });

    // 单帧抓拍 /snap: 请求即拍, 直接返回此刻的 JPEG。
    // 上位机"停稳 -> 拍照 -> 决策"用它。
    // 视频流有 fb_count=3 三缓冲 + TCP 攒包, 拿到的可能是几百毫秒前的画面;
    // 这个接口每次都从传感器取当前帧, 是真正的"现在看到什么"。
    server.on("/snap", HTTP_GET, [](){
        camera_fb_t *fb = esp_camera_fb_get();
        if (!fb) { server.send(500, "text/plain", "NOFB"); return; }
        server.sendHeader("Access-Control-Allow-Origin", "*");
        server.send_P(200, "image/jpeg", (const char*)fb->buf, fb->len);
        esp_camera_fb_return(fb);
    });
    // 超声波开关: /us?on=1 开启(避障寻人), /us?on=0 关闭(纯遥控)
    server.on("/us", HTTP_GET, [](){
        usEnabled = (server.hasArg("on") && server.arg("on").toInt() != 0);
        usDist = -1.0f;                  // 状态切换后不要沿用旧读数
        server.send(200, "text/plain", usEnabled ? "US ON" : "US OFF");
    });

    server.begin();

    Serial.println("[RTOS] WebServer on Core 1, stream on Core 0");
    {
        String ip = (WiFi.getMode() == WIFI_AP) ? WiFi.softAPIP().toString()
                                                : WiFi.localIP().toString();
        Serial.printf("[INFO] 电脑端: 控制 http://%s/  视频流 http://%s:81/stream  超声 http://%s/dist\n",
                      ip.c_str(), ip.c_str(), ip.c_str());
    }
}

// Core 1: 只跑电机WebServer,永远不被视频流阻塞
void loop()
{
    static unsigned long lastUs = 0;
    static uint8_t usMiss = 0;
    if (usEnabled && millis() - lastUs >= 200) {   // 5Hz测距(每0.2秒一次), 仅寻人模式开启
                                                   // pulseIn最多阻塞25ms(>4米时), 不影响指令响应
        lastUs = millis();
        float d = usMeasure();
        // 连续5次超时(500ms)判定前方空旷, 置-1; 否则旧距离值会把车永久卡住
        if (d > 0) { usDist = d; usMiss = 0; }
        else if (++usMiss >= 5) { usDist = -1.0f; usMiss = 0; }
    }
    // 定时转向: /left?ms=600 到点自动停, 时长精度只取决于固件 millis(), 不受网络影响
    if (turnStopAt && millis() >= turnStopAt) {
        carStop();
        turnStopAt = 0;
        Serial.println("[TURN] 定时到位 -> 停车");
    }
    // 前向超声刹车: 前进途中障碍进到 usBrakeCm 以内立刻停(上位机忙/断连时也有效)
    if (usEnabled && fwdActive && usBrakeCm > 0 && usDist > 0 && usDist < usBrakeCm) {
        carStop();
        turnStopAt = 0;
        Serial.printf("[US] 前方 %.1fcm < %.0fcm -> 前进拦截\n", usDist, usBrakeCm);
    }
    // 看门狗: 上位机崩溃/断连时电机不会一直转
    if (watchdogMs && carMoving && millis() - lastMoveMs > watchdogMs) {
        carStop();
        Serial.println("[WD] 指令超时 -> 刹车");
    }
    static bool lastLink = false;
    bool link = (WiFi.getMode() == WIFI_AP) ? (WiFi.softAPgetStationNum() > 0)
                                            : (WiFi.status() == WL_CONNECTED);
    if (link != lastLink) {
        Serial.printf("[NET] %s\n", link ? "已连接" : "断开");
        lastLink = link;
    }
    if (wifiRestart) {
        wifiRestart = false;
        carStop();
        delay(2000);              // 先把"已保存"的回包发出去
        startNetwork();
        server.begin();
        Serial.println("[NET] 已按新配置重连, WebServer 重新开始");
    }
    server.handleClient();
}