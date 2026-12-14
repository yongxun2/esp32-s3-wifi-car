/*
 * ESP32-S3-CAM OV2640 + 电机WiFi遥控
 * 核心: FreeRTOS双核并行 - 视频流跑Core0, 电机控制跑Core1, 真正互不阻塞
 */

#include "esp_camera.h"
#include <WiFi.h>
#include <WebServer.h>
#include <esp_wifi.h>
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
const char* ssid     = "Xiaomi_EB45";
const char* password = "jh12345678";

// 单端口80搞定: WebServer处理主页+电机+拍照, 视频流独立FreeRTOS任务
WebServer server(80);

// ====================== 底盘电机引脚 (TB6612) ======================
#define PWMA_LEFT      42
#define AIN1_LEFT      40
#define AIN2_LEFT      41
#define STBY_CHASSIS   39
#define PWMB_RIGHT     47
#define BIN1_RIGHT     48
#define BIN2_RIGHT     38
const int SPEED_LEFT  = 195;   // 前进后退速度
const int SPEED_RIGHT = 170;   // 右轮: 原来减5补偿左偏, 过度改成右偏了, 加回5(再右偏就加, 左偏就减)
const int TURN_SPEED  = 120;   // 原地转弯两轮反向电流大,过高(140)会导致电池掉压堵转哔哔响

// ====================== 云台电机引脚 (GPIO19/20/21, STBY接3.3V) ======================
#define PWMA_YT        19
#define AIN2_YT        20
#define AIN1_YT        21
const int SPEED_YT    = 60;
volatile int SPEED_SLOW_LEFT  = 115;  // 寻路低速档左轮(可在线改: /slowpwm?l=115&r=108)
volatile int SPEED_SLOW_RIGHT = 108;  // 低速档右轮: 105 还左偏, 112 变右偏, 取中间 108

// ====================== LEDC PWM (电机避开TIMER_1/CHANNEL_1) ======================
#define PWM_CH_LEFT    2
#define PWM_CH_RIGHT   3
#define PWM_CH_YT      4
#define PWM_FREQ       5000
#define PWM_RES        8

volatile bool slowMode = false;        // 寻路低速模式: /slowon开启, 前进/转向降速(须在电机函数之前声明)
volatile bool idleMode = false;        // 省电模式: /idleon开启, 摄像头降到3fps+WiFi降发射功率, /idleoff恢复

// ====================== 上位机寻人模式支持 ======================
volatile uint16_t      watchdogMs     = 0;      // 看门狗(ms): 0=关; 超时无运动指令自动刹车, 防电脑崩溃后小车一直开
volatile bool          carMoving      = false;  // 当前是否有运动指令在生效
volatile unsigned long lastMoveMs     = 0;      // 最近一次运动指令时刻
volatile float         forwardGuardCm = 8.0f;   // /forward 前向超声拦截距离(cm), 寻人时由上位机设为25
volatile uint8_t       usNearN        = 0;      // 连续落在拦截距离内的次数(消抖, 防单帧毛刺误刹)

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
void carStop()     { digitalWrite(AIN1_LEFT,LOW);digitalWrite(AIN2_LEFT,LOW);ledcWrite(PWM_CH_LEFT,0);digitalWrite(BIN1_RIGHT,LOW);digitalWrite(BIN2_RIGHT,LOW);ledcWrite(PWM_CH_RIGHT,0); carMoving = false;}
void carForward()  { int sl=slowMode?SPEED_SLOW_LEFT:SPEED_LEFT, sr=slowMode?SPEED_SLOW_RIGHT:SPEED_RIGHT; digitalWrite(AIN1_LEFT,HIGH);digitalWrite(AIN2_LEFT,LOW);ledcWrite(PWM_CH_LEFT,sl);digitalWrite(BIN1_RIGHT,LOW);digitalWrite(BIN2_RIGHT,HIGH);ledcWrite(PWM_CH_RIGHT,sr);}
void carBackward() { int sl=slowMode?SPEED_SLOW_LEFT:SPEED_LEFT, sr=slowMode?SPEED_SLOW_RIGHT:SPEED_RIGHT; digitalWrite(AIN1_LEFT,LOW);digitalWrite(AIN2_LEFT,HIGH);ledcWrite(PWM_CH_LEFT,sl);digitalWrite(BIN1_RIGHT,HIGH);digitalWrite(BIN2_RIGHT,LOW);ledcWrite(PWM_CH_RIGHT,sr);}
// 差速转弯: 按实车测试修正 - 左转=左轮前进右轮停
void carLeft()     { int sl=TURN_SPEED; digitalWrite(AIN1_LEFT,HIGH);digitalWrite(AIN2_LEFT,LOW);ledcWrite(PWM_CH_LEFT,sl);digitalWrite(BIN1_RIGHT,LOW);digitalWrite(BIN2_RIGHT,LOW);ledcWrite(PWM_CH_RIGHT,0);}
void carRight()    { int sr=TURN_SPEED*170/195; digitalWrite(AIN1_LEFT,LOW);digitalWrite(AIN2_LEFT,LOW);ledcWrite(PWM_CH_LEFT,0);digitalWrite(BIN1_RIGHT,LOW);digitalWrite(BIN2_RIGHT,HIGH);ledcWrite(PWM_CH_RIGHT,sr);}
// 差速弧线: s=-100..100 (负=左弧, 正=右弧), 两轮同时转, 车走弧线而不是原地打转
void carArc(int s) {
    // 左右电机特性不同(右轮需 +5 补偿)，弧线必须在各自基准上做比例增减，不能用同一基准
    int bl = slowMode ? SPEED_SLOW_LEFT : SPEED_LEFT;
    int br = slowMode ? SPEED_SLOW_RIGHT : SPEED_RIGHT;
    if (s < -100) s = -100;
    if (s >  100) s =  100;
    int l = bl + bl * s / 100;
    int r = br - br * s / 100;
    if (l < 0) l = 0; if (l > 255) l = 255;
    if (r < 0) r = 0; if (r > 255) r = 255;
    digitalWrite(AIN1_LEFT, HIGH); digitalWrite(AIN2_LEFT, LOW);  ledcWrite(PWM_CH_LEFT, l);
    digitalWrite(BIN1_RIGHT, LOW); digitalWrite(BIN2_RIGHT, HIGH); ledcWrite(PWM_CH_RIGHT, r);
}
void ytUp()        { digitalWrite(AIN1_YT,LOW);digitalWrite(AIN2_YT,HIGH);ledcWrite(PWM_CH_YT,SPEED_YT);}
void ytDown()      { digitalWrite(AIN1_YT,HIGH);digitalWrite(AIN2_YT,LOW);ledcWrite(PWM_CH_YT,SPEED_YT);}
void ytStop()      { digitalWrite(AIN1_YT,LOW);digitalWrite(AIN2_YT,LOW);ledcWrite(PWM_CH_YT,0);}

// ====================== 超声波测距 HC-SR04P (Trig=GPIO1, Echo=GPIO2, 3.3V供电) ======================
#define US_TRIG         1
#define US_ECHO         2
volatile float usDist = -1.0f;          // 最近一次距离(cm), -1=超时(前方>4米或没接好)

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

// ====================== 视觉避障 (启发式v1, 预留TinyML接口) ======================
// 原理: 正常行驶时画面下半区是平坦地面(低边缘密度/稳定亮度);
//       障碍物逼近时下半区出现高边缘密度/亮度突变/纵向纹理占比激增 -> 连续2次命中判定为障碍
volatile bool avoidEnabled  = false;   // 网页开关
volatile bool obstacleAhead = false;   // 检测结果(自动刹车标志)
volatile bool pcBrake = false;         // 电脑YOLO刹车锁存: 锁住期间/forward被拦截
static uint8_t *avBuf = NULL;          // 1/8缩放RGB565解码缓冲(VGA->80x60, 9600字节)
static uint8_t *smBuf = NULL;          // 2x2平滑后的灰度网格(40x30)
static float emaEdge = 0, emaLum = 0, emaVr = 0;  // 地面基线(指数滑动平均, 障碍期间冻结防漂移)
static int hitN = 0, clearN = 0;       // 连续命中/解除计数(消抖)
// 调试数据(网页/status实时显示, 无需串口)
volatile float dbgEdge = 0, dbgEma = 0, dbgVr = 0, dbgVema = 0, dbgLum = 0, dbgLema = 0;

// TinyML预留接口: 以后用Edge Impulse训练好模型, 在此接入推理并返回 true=有障碍,
// 返回true时将短路下面的启发式判断
static bool tinymlPredict(const uint8_t *rgb565, int w, int h) { return false; (void)rgb565; (void)w; (void)h; }

static void analyzeObstacle(const camera_fb_t *fb)
{
    int W = fb->width / 8, H = fb->height / 8;    // VGA 640x480 -> 80x60
    if (!avBuf) avBuf = (uint8_t*)malloc(W * H * 2);
    if (!avBuf) return;
    if (!jpg2rgb565(fb->buf, fb->len, avBuf, JPG_SCALE_8X)) return;

    if (tinymlPredict(avBuf, W, H)) { obstacleAhead = true; hitN = 2; clearN = 0; return; }

    // 2x2平滑降噪: 暗光下传感器/JPEG噪声淹没特征(实测边缘值被噪声抬到~110且恒定),
    // 先把80x60压成40x30再算梯度, 噪声大幅下降, 特征比值才有意义
    int SW = W / 2, SH = H / 2;
    if (!smBuf) smBuf = (uint8_t*)malloc(SW * SH);
    if (!smBuf) return;
    for (int y = 0; y < SH; y++) {
        for (int x = 0; x < SW; x++) {
            int i0 = (2*y) * W + 2*x;
            int g0 = (int)((((avBuf[2*i0]     | (avBuf[2*i0+1]<<8))     >> 2) & 0x3F));
            int g1 = (int)((((avBuf[2*(i0+1)] | (avBuf[2*(i0+1)+1]<<8)) >> 2) & 0x3F));
            int g2 = (int)((((avBuf[2*(i0+W)] | (avBuf[2*(i0+W)+1]<<8)) >> 2) & 0x3F));
            int g3 = (int)((((avBuf[2*(i0+W+1)] | (avBuf[2*(i0+W+1)+1]<<8)) >> 2) & 0x3F));
            smBuf[y * SW + x] = (uint8_t)((g0 + g1 + g2 + g3) / 4);
        }
    }

    // 只分析画面下方中心60%宽度区域: 障碍物迎面而来首先出现在这里
    int x0 = SW / 5, x1 = SW * 4 / 5;
    long hSum = 0, vSum = 0, edgeN = 0;
    unsigned long lumSum = 0;
    for (int y = SH / 2; y < SH - 1; y++) {
        for (int x = x0; x < x1; x++) {
            int i = y * SW + x;
            int g  = (int)smBuf[i] << 2;
            int gr = (int)smBuf[i + 1] << 2;      // 右邻
            int gd = (int)smBuf[i + SW] << 2;     // 下邻
            hSum += abs(g - gr);
            vSum += abs(g - gd);
            edgeN++;
            lumSum += g;
        }
    }
    float hEdge = (float)hSum / edgeN;
    float vEdge = (float)vSum / edgeN;
    float edge  = hEdge + vEdge;
    float lum   = (float)lumSum / edgeN;
    // 纵横比特征: 木地板等地面纹理以横向线条为主, 竖直墙壁近距时纵向边缘占比激增
    float vr = vEdge / (hEdge + 1.0f);

    if (!obstacleAhead) {   // 障碍期间冻结基线,防止基线漂移到障碍特征上导致误判解除
        if (emaEdge <= 0.001f) { emaEdge = edge; emaLum = lum; emaVr = vr; }
        emaEdge = emaEdge * 0.92f + edge * 0.08f;
        emaLum  = emaLum  * 0.92f + lum  * 0.08f;
        emaVr   = emaVr   * 0.92f + vr   * 0.08f;
    }

    float eR = edge / (emaEdge + 0.001f);
    float lR = lum  / (emaLum  + 0.001f);
    float rR = vr   / (emaVr   + 0.001f);
    // 命中条件(四选一): 总边缘暴涨 | 纵向边缘占比暴涨(竖直墙) | 亮度骤降(暗障碍) | 亮度暴涨(白墙逼近)
    bool hit = (eR > 2.0f && edge > 6) || (rR > 1.8f && vr > 0.8f) || (lR < 0.70f && edge > 5) || (lR > 1.50f && edge > 5);

    Serial.printf("[AVOID-DBG] edge=%.1f/%.1f vr=%.2f/%.2f lum=%.0f/%.0f eR=%.2f rR=%.2f lR=%.2f %s\n",
                  edge, emaEdge, vr, emaVr, lum, emaLum, eR, rR, lR, hit ? "HIT" : "-");
    dbgEdge = edge; dbgEma = emaEdge; dbgVr = vr; dbgVema = emaVr; dbgLum = lum; dbgLema = emaLum;

    if (hit) { hitN++; clearN = 0; } else { clearN++; hitN = 0; }
    if (hitN >= 2 && !obstacleAhead) {
        obstacleAhead = true;
        carStop();    // 立即刹车(前进请求将被handleForward拦截)
        Serial.printf("[AVOID] 障碍! edge=%.1f/%.1f lum=%.0f/%.0f -> 已刹车\n", edge, emaEdge, lum, emaLum);
    } else if (clearN >= 3 && obstacleAhead) {
        obstacleAhead = false;
        Serial.println("[AVOID] 障碍解除");
    }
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
    config.frame_size     = FRAMESIZE_QVGA;     // 320x240: YOLO 实际按 320 输入, VGA 只是白耗 4 倍带宽
    config.jpeg_quality   = 20;               // 20: 码率再降~30%抗丢包(条纹=丢包破损帧, 画质损失肉眼轻微)
    config.fb_count       = 3;                // 2→3三缓冲: 采集与网络完全解耦,传感器全速跑
    config.fb_location    = CAMERA_FB_IN_PSRAM;
    config.grab_mode      = CAMERA_GRAB_LATEST;
    config.sccb_i2c_port  = 1;

    Serial.println("[CAM] 24MHz VGA(640x480) q=16 fb=3 WATCHDOG-v2");
    esp_err_t err = esp_camera_init(&config);
    if (err != ESP_OK) { Serial.printf("[CAM] FAIL 0x%x\n", err); return false; }
    Serial.println("[CAM] OK");
    return true;
}

// ====================== FreeRTOS: 视频流任务跑Core0 (完全独立,不阻塞Core1) ======================
static WiFiServer streamServer(81);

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
        uint32_t avCnt = 0;   // 避障分析帧计数
        // 诊断统计
        uint32_t totalBytes = 0, capMs = 0, sendMs = 0;
        // 帧合并缓冲: 帧头+JPEG+尾部一次拼好,消灭尾部小TCP包(延迟ACK卡顿元凶)
        uint8_t *pkt = NULL;
        size_t pktCap = 0;

        while (client.connected()) {
            // ⓪ 帧率上限: 正常10fps(100ms); 省电模式3fps(333ms)
            //    15fps(66ms)让单天线软AP一直排队, 丢包重传后延迟累积(实测fps在1.5~9剧烈抖动)
            //    降到10fps后链路有空隙重传, 帧率更稳, 感知延迟反而更低
            static uint32_t lastFrameTick = 0;
            unsigned long elapsed = millis() - lastFrameTick;
            unsigned long frameGap = idleMode ? 333 : 100;
            if (elapsed < frameGap) vTaskDelay(pdMS_TO_TICKS(frameGap - elapsed));
            lastFrameTick = millis();

            // ① 测采集耗时
            unsigned long t0 = millis();
            camera_fb_t *fb = esp_camera_fb_get();
            unsigned long t1 = millis();
            if (!fb) break;

            // 视觉避障: 每6帧分析一次(约4Hz), 缩短反应距离
            if (avoidEnabled && ++avCnt >= 6) { avCnt = 0; analyzeObstacle(fb); }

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

// ====================== 控制路由 (80端口,跑在Core1,永远秒响应) ======================
void handleForward()  { if ((avoidEnabled && obstacleAhead) || pcBrake || (usNearN >= 2)) { carStop(); server.send(200,"text/plain","BLOCKED"); return; } carForward(); lastMoveMs = millis(); carMoving = true; server.send(200,"text/plain","OK"); }
void handleBackward() { carBackward(); lastMoveMs = millis(); carMoving = true; server.send(200,"text/plain","OK"); }
void handleLeft()     { carLeft();     lastMoveMs = millis(); carMoving = true; server.send(200,"text/plain","OK"); }
void handleRight()    { carRight();    lastMoveMs = millis(); carMoving = true; server.send(200,"text/plain","OK"); }
void handleStop()     { carStop(); ytStop(); server.send(200,"text/plain","OK"); }
void handleYtUp()     { ytUp();        server.send(200,"text/plain","OK"); }
void handleYtDown()   { ytDown();      server.send(200,"text/plain","OK"); }
void handleYtStop()   { ytStop();      server.send(200,"text/plain","OK"); }
void handleAvoidOn()  { avoidEnabled = true;  hitN = clearN = 0; Serial.println("[AVOID] 开关:开"); server.send(200,"text/plain","OK"); }
void handleAvoidOff() { avoidEnabled = false; obstacleAhead = false; hitN = clearN = 0; Serial.println("[AVOID] 开关:关"); server.send(200,"text/plain","OK"); }
void handleBrakeOn()  { pcBrake = true;  carStop(); Serial.println("[BRAKE] PC锁刹:开"); server.send(200,"text/plain","OK"); }
void handleBrakeOff() { pcBrake = false; Serial.println("[BRAKE] PC锁刹:关"); server.send(200,"text/plain","OK"); }
void handleStatus()   { server.send(200, "application/json",
    String("{\"avoid\":") + (avoidEnabled ? 1 : 0) + ",\"alert\":" + ((obstacleAhead || pcBrake) ? 1 : 0) + ",\"pc\":" + (pcBrake ? 1 : 0) +
    ",\"e\":"     + String(dbgEdge, 1) +
    ",\"ema\":"   + String(dbgEma, 1) +
    ",\"vr\":"    + String(dbgVr, 2) +
    ",\"vema\":"  + String(dbgVema, 2) +
    ",\"l\":"     + String(dbgLum, 0) +
    ",\"lema\":"  + String(dbgLema, 0) +
    ",\"dist\":"  + String(usDist, 1) + "}"); }

// ====================== 主页 ======================
void handleRoot()
{
    String html = R"rawliteral(
<!DOCTYPE html><html><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no">
<title>ESP32-S3-CAM 遥控小车</title>
<style>
*{margin:0;padding:0;box-sizing:border-box;-webkit-tap-highlight-color:transparent;}
body{background:#1a1a2e;color:#fff;font-family:Arial,sans-serif;text-align:center;overflow:hidden;height:100vh;}
h2{font-size:16px;padding:6px;background:#16213e;}
#wrap{display:flex;flex-direction:column;height:calc(100vh - 54px);}
#cam{flex:1;background:#000;display:flex;align-items:center;justify-content:center;min-height:0;}
#cam img{max-width:100%;max-height:100%;object-fit:contain;}
#ctrl{display:flex;justify-content:space-around;align-items:center;padding:10px;background:#16213e;}
.dpad{display:grid;grid-template-columns:repeat(3,60px);grid-template-rows:repeat(3,60px);gap:4px;}
.btn{background:#0f3460;border:none;border-radius:10px;color:#fff;font-size:20px;font-weight:bold;cursor:pointer;user-select:none;display:flex;align-items:center;justify-content:center;}
.btn:active{background:#e94560;}
#fwd{grid-column:2;grid-row:1;}
#left{grid-column:1;grid-row:2;}
#stop{grid-column:2;grid-row:2;background:#e94560;font-size:14px;}
#right{grid-column:3;grid-row:2;}
#bwd{grid-column:2;grid-row:3;}
.yt{display:flex;flex-direction:column;gap:6px;}
.yt .btn{width:60px;height:60px;}
</style>
</head>
<body>
<h2>ESP32-S3-CAM 遥控小车 <button id="av" style="font-size:12px;padding:3px 10px;margin-left:6px;border:none;border-radius:6px;background:#0f3460;color:#fff;vertical-align:middle;">避障:关</button></h2>
<div id="warn" style="display:none;background:#e94560;font-size:13px;padding:4px;font-weight:bold;">⚠️ 前方障碍 · 已自动刹车</div>
<div id="dbg" style="font-size:11px;color:#7a86b8;padding:2px;background:#11162e;">边缘 -/- 亮度 -/-</div>
<div id="wrap">
  <div id="cam"><img id="v" src=""></div>
  <div id="ctrl">
    <div class="dpad">
      <button class="btn" id="fwd">▲</button>
      <button class="btn" id="left">◀</button>
      <button class="btn" id="stop">停止</button>
      <button class="btn" id="right">▶</button>
      <button class="btn" id="bwd">▼</button>
    </div>
    <div class="yt">
      <button class="btn" id="up">▲</button>
      <button class="btn" id="ytstop" style="font-size:12px;">停</button>
      <button class="btn" id="down">▼</button>
    </div>
  </div>
</div>
<script>
var H=window.location.hostname;
document.getElementById('v').src='http://'+H+':81/stream';
function u(p){return 'http://'+H+':80/'+p;}
function s(a){var x=new XMLHttpRequest();x.open('GET',u(a),true);x.send();}
function b(id,a){
  var e=document.getElementById(id);
  e.addEventListener('mousedown',()=>s(a));
  e.addEventListener('mouseup',()=>s('stop'));
  e.addEventListener('mouseleave',()=>s('stop'));
  e.addEventListener('touchstart',ev=>{ev.preventDefault();s(a);});
  e.addEventListener('touchend',ev=>{ev.preventDefault();s('stop');});
}
b('fwd','forward');b('bwd','backward');b('left','left');b('right','right');
document.getElementById('stop').onclick=()=>s('stop');
b('up','ytup');b('down','ytdown');
document.getElementById('ytstop').onclick=()=>s('ytstop');
// 避障开关
var avBtn=document.getElementById('av');
avBtn.onclick=function(){avBtn.textContent=avBtn.textContent.indexOf('关')>=0?'避障:开':'避障:关';s(avBtn.textContent.indexOf('开')>=0?'avoidon':'avoidoff');};
// 每600ms轮询状态: 显示障碍警告横幅+调试数据
setInterval(function(){
  var x=new XMLHttpRequest();
  x.open('GET',u('status'),true);
  x.onload=function(){try{var j=JSON.parse(x.responseText);
    document.getElementById('warn').style.display=(j.avoid&&j.alert)?'block':'none';
    document.getElementById('dbg').textContent='边缘 '+j.e+'/'+j.ema+'  亮度 '+j.l+'/'+j.lema+'  纵比 '+j.vr+'/'+j.vema+'  (当前/基线)';
  }catch(e){}};
  x.send();
},600);
</script>
</body></html>
)rawliteral";
    server.send(200, "text/html", html);
}

void setup()
{
    Serial.begin(115200);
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

    // ================= SoftAP模式: 开放热点(无密码), 电脑/手机直连, 电脑端YOLO避障走局域网 =================
    WiFi.mode(WIFI_OFF);
    delay(200);
    WiFi.mode(WIFI_AP);
    bool apOk = WiFi.softAP("ESP32-S3-CAR", NULL, 11, 0, 4);   // 信道11: 信道1是2.4G最拥挤的(邻居路由器默认都挤在1/6), 实测断流严重
    delay(500);
    Serial.printf("[AP] start result: %s\n", apOk ? "SUCCESS" : "FAILED");
    Serial.printf("[AP] SSID=ESP32-S3-CAR (无密码) IP=%s ch=11\n",
                  WiFi.softAPIP().toString().c_str());

    // ========== 关键: 视频流任务跑Core0, 电机WebServer跑Core1(主循环) ==========
    xTaskCreatePinnedToCore(streamTask, "stream", 8192, NULL, 2, NULL, 0);
    Serial.println("[RTOS] streamTask pinned to Core 0");

    // 80端口: 主页 + 电机控制 (跑在Core1)
    server.on("/",        HTTP_GET, handleRoot);
    server.on("/forward", HTTP_GET, handleForward);
    server.on("/backward",HTTP_GET, handleBackward);
    server.on("/left",    HTTP_GET, handleLeft);
    server.on("/right",   HTTP_GET, handleRight);
    server.on("/stop",    HTTP_GET, handleStop);
    server.on("/ytup",    HTTP_GET, handleYtUp);
    server.on("/ytdown",  HTTP_GET, handleYtDown);
    server.on("/ytstop",  HTTP_GET, handleYtStop);
    server.on("/avoidon", HTTP_GET, handleAvoidOn);
    server.on("/avoidoff",HTTP_GET, handleAvoidOff);
    server.on("/status",  HTTP_GET, handleStatus);
    server.on("/dist",    HTTP_GET, [](){ server.send(200, "text/plain", String(usDist, 1)); });
    server.on("/brakeon", HTTP_GET, handleBrakeOn);
    server.on("/brakeoff",HTTP_GET, handleBrakeOff);
    server.on("/slowon",  HTTP_GET, [](){ slowMode = true;  server.send(200, "text/plain", "slow"); });
    server.on("/slowoff", HTTP_GET, [](){ slowMode = false; server.send(200, "text/plain", "fast"); });
    // 低速档两轮 PWM 在线标定(免重烧): /slowpwm?l=115&r=112  —— 直行跑偏时微调右轮
    server.on("/slowpwm", HTTP_GET, [](){
        if (server.hasArg("l")) { int v = server.arg("l").toInt(); if (v >= 0 && v <= 255) SPEED_SLOW_LEFT = v; }
        if (server.hasArg("r")) { int v = server.arg("r").toInt(); if (v >= 0 && v <= 255) SPEED_SLOW_RIGHT = v; }
        if (slowMode) { carStop(); }   // 停一下让新 PWM 立即生效, 避免旧值继续跑
        server.send(200, "text/plain", String(SPEED_SLOW_LEFT) + "/" + String(SPEED_SLOW_RIGHT));
    });
    // 寻人模式: 看门狗(ms, 0=关) 与前向超声拦截距离(cm, 默认8)
    server.on("/watchdog",HTTP_GET, [](){ watchdogMs = (uint16_t)server.arg("ms").toInt(); server.send(200, "text/plain", String(watchdogMs)); });
    server.on("/guard",   HTTP_GET, [](){ forwardGuardCm = server.arg("cm").toFloat(); server.send(200, "text/plain", String(forwardGuardCm, 1)); });
    server.on("/arc",     HTTP_GET, [](){ if (usNearN >= 2) { carStop(); server.send(200,"text/plain","BLOCKED"); return; } carArc(server.arg("s").toInt()); lastMoveMs = millis(); carMoving = true; server.send(200,"text/plain","OK"); });
    // 省电模式: 降帧+降WiFi发射功率(40=10dBm省电, 78=19.5dBm满功率, 室内距离足够)
    server.on("/idleon",  HTTP_GET, [](){ idleMode = true;  esp_wifi_set_max_tx_power(40); server.send(200, "text/plain", "idle"); });
    server.on("/idleoff", HTTP_GET, [](){ idleMode = false; esp_wifi_set_max_tx_power(78); server.send(200, "text/plain", "wake"); });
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
    server.begin();

    Serial.println("[RTOS] WebServer on Core 1, stream on Core 0");
    Serial.println("[INFO] 电脑连接热点 ESP32-S3-CAR 后打开 http://192.168.4.1/ , 并运行 yolo_obstacle.py 避障");
}

// Core 1: 只跑电机WebServer,永远不被视频流阻塞
void loop()
{
    static unsigned long lastUs = 0;
    static uint8_t usMiss = 0;
    if (millis() - lastUs >= 100) {   // 10Hz测距, pulseIn最多阻塞25ms(>4米时), 不影响指令响应
        lastUs = millis();
        float d = usMeasure();
        // 连续5次超时(500ms)判定前方空旷, 置-1; 否则旧距离值会把车永久卡住
        if (d > 0) { usDist = d; usMiss = 0; }
        else if (++usMiss >= 5) { usDist = -1.0f; usMiss = 0; }
        // 毛刺消抖: 连续2次(≈200ms)都在拦截距离内才算真障碍, 避免斜射地面/反光的单帧跳变误刹
        if (usDist > 0 && usDist < forwardGuardCm) { if (usNearN < 3) usNearN++; }
        else usNearN = 0;
    }
    // 看门狗: 上位机崩溃/断连时电机不会一直转
    if (watchdogMs && carMoving && millis() - lastMoveMs > watchdogMs) {
        carStop();
        Serial.println("[WD] 指令超时 -> 刹车");
    }
    static int lastCli = -1;
    int cli = WiFi.softAPgetStationNum();
    if (cli != lastCli) {
        Serial.printf("[AP] stations: %d -> %d\n", lastCli, cli);
        lastCli = cli;
    }
    server.handleClient();
}
