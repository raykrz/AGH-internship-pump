// Live pump detector: listens to the pump and shows its state on the LED strip.
//
//   Core 1 (loop): reads the microphone 16,000 times a second, in blocks of 0.5 s.
//   Core 0 (detectTask): every 0.5 s takes the last 1 s of sound, runs the frozen detector
//                        (include/detector_dsp.h) and sets the colours.
//
// Colours (strip and the board's own LED):
//   white  starting up (the first second)
//   blue   pump off: nothing to judge
//   green  normal
//   orange this second sounds wrong, but not yet 4 times in a row
//   red    BLOCKED: 4 wrong-sounding windows in a row (about 2 s)
#include <Arduino.h>
#include <Adafruit_NeoPixel.h>
#include "board.h"
#include "say.h"
#include "detector_dsp.h"

const int MIC_PIN = 4;
const int STRIP_PIN = 21;  // top-side pin: the bottom-side pins (4-18, 3, 46, 8-14) are not reachable on this breadboard
const int NUM_LEDS = 10;     // Change this to the number of LEDs on your strip.
// 0 to 255. Kept low: the lit strip draws pulsed current from the board's 5 V, and that electrical noise
// reaches the microphone and looks like a fault. Type  b 20  (any 0-255) in the monitor to try another value.
int brightness = 8;

Adafruit_NeoPixel strip(NUM_LEDS, STRIP_PIN, NEO_GRB + NEO_KHZ800);

// Three blocks of 0.5 s: the microphone fills one while the detector reads the two before it.
const int NUM_BLOCKS = 3;
static uint16_t blocks[NUM_BLOCKS][kHopSamples];
static float window[kWindowSamples];
static Detector detector;
static TaskHandle_t detectTaskHandle = nullptr;
static volatile uint32_t lateSamples = 0, skippedWindows = 0;
static volatile bool busy = false;

enum State { STARTING, PUMP_OFF, NORMAL, SUSPICIOUS, BLOCKED };
const char* STATE_NAME[] = {"starting", "PUMP OFF", "normal", "sounds wrong", "BLOCKED"};

void showState(State s) {
  uint8_t r = 0, g = 0, b = 0;
  switch (s) {
    case STARTING:   r = 120; g = 120; b = 120; break;
    case PUMP_OFF:   b = 255; break;
    case NORMAL:     g = 255; break;
    case SUSPICIOUS: r = 255; g = 100; break;
    case BLOCKED:    r = 255; break;
  }
  for (int i = 0; i < NUM_LEDS; i++) strip.setPixelColor(i, strip.Color(r, g, b));
  strip.show();
  statusLed(r / 12, g / 12, b / 12);
}

// "b <0-255>" typed in the monitor changes the strip brightness without re-uploading.
void readCommand(State shown) {
  static char line[16];
  static int len = 0;
  while (Serial.available()) {
    char c = Serial.read();
    if (c != '\n' && c != '\r' && len < 15) { line[len++] = c; continue; }
    line[len] = 0;
    int v;
    if (len && sscanf(line, "b %d", &v) == 1 && v >= 0 && v <= 255) {
      brightness = v;
      strip.setBrightness(brightness);
      showState(shown);
      say("Strip brightness now %d", brightness);
    }
    len = 0;
  }
}

void detectTask(void*) {
  uint32_t windowsDone = 0;
  State shown = STARTING;
  for (;;) {
    uint32_t newest = ulTaskNotifyTake(pdTRUE, portMAX_DELAY);  // index of the block just filled, plus 1
    busy = true;
    int cur = (newest - 1) % NUM_BLOCKS, prev = (cur + NUM_BLOCKS - 1) % NUM_BLOCKS;
    // Centre the window on its own average and scale it like the recordings: (reading - average) / 2048.
    uint32_t sum = 0;
    for (int i = 0; i < kHopSamples; i++) sum += blocks[prev][i] + blocks[cur][i];
    float mean = sum / (float)kWindowSamples;
    for (int i = 0; i < kHopSamples; i++) {
      window[i] = (blocks[prev][i] - mean) / 2048.0f;
      window[kHopSamples + i] = (blocks[cur][i] - mean) / 2048.0f;
    }
    int64_t t0 = esp_timer_get_time();
    WindowResult r = detector.process(window);
    bool alarm = detector.pushDecision(r.above);
    int ms = (esp_timer_get_time() - t0) / 1000;

    State s = r.gate ? PUMP_OFF : alarm ? BLOCKED : r.above ? SUSPICIOUS : NORMAL;
    if (s != shown) { showState(s); shown = s; }
    windowsDone++;
    say("%7.1f s  score %8.1f (%5.2f x limit)  pump-off %4.2f  level %6.1f dB  -> %-12s [%d ms, late %u, skipped %u]",
        windowsDone * 0.5f + 0.5f, r.score, r.score / kThreshold, r.gateProb, r.level, STATE_NAME[s], ms,
        (unsigned)lateSamples, (unsigned)skippedWindows);
    busy = false;
    readCommand(shown);
  }
}

void setup() {
  sayBegin();
  analogReadResolution(12);
  strip.begin();
  strip.setBrightness(brightness);
  showState(STARTING);
  delay(1500);  // time to open the monitor
  say("Pump detector (iteration 2: E1 + pump-off gate + 4 in a row). Limit %.1f.", kThreshold);
  say("Type  b 20  (0-255) to change the strip brightness.");
  say("Colours: white starting, blue pump off, green normal, orange sounds wrong, red BLOCKED.");
  xTaskCreatePinnedToCore(detectTask, "detect", 16384, nullptr, 2, &detectTaskHandle, 0);
}

// Reads the microphone at exactly 16 kHz, like the recorder: each reading has its own due time.
void loop() {
  static uint32_t blockCount = 0;
  static int64_t start = esp_timer_get_time();
  static uint64_t n = 0;
  uint16_t* block = blocks[blockCount % NUM_BLOCKS];
  for (int i = 0; i < kHopSamples; i++, n++) {
    int64_t due = start + (int64_t)(n * 1000000ULL / kSampleRate);
    while (esp_timer_get_time() < due) {}
    if (esp_timer_get_time() - due > 1000000 / kSampleRate) lateSamples = lateSamples + 1;
    block[i] = analogRead(MIC_PIN);
  }
  blockCount++;
  if (blockCount >= 2) {             // the first window needs two blocks (1 s)
    if (busy) skippedWindows = skippedWindows + 1;     // the detector is still on the previous window
    else xTaskNotify(detectTaskHandle, blockCount, eSetValueWithOverwrite);
  }
}
