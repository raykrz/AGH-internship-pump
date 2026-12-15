// Phase 9: LED strip test.
// Shows green, orange and red on the whole strip, then a single light running
// along it so you can count the LEDs. Brightness is capped to protect the USB port.
#include <Arduino.h>
#include <Adafruit_NeoPixel.h>
#include "say.h"

const int STRIP_PIN = 21;  // top-side pin: the bottom-side pins (4-18, 3, 46, 8-14) are not reachable on this breadboard
const int NUM_LEDS = 10;       // Change this to the number of LEDs on your strip.
const int BRIGHTNESS = 40;     // 0 to 255. 40 is about 15%.

Adafruit_NeoPixel strip(NUM_LEDS, STRIP_PIN, NEO_GRB + NEO_KHZ800);

void fill(uint8_t r, uint8_t g, uint8_t b) {
  for (int i = 0; i < NUM_LEDS; i++) strip.setPixelColor(i, strip.Color(r, g, b));
  strip.show();
}

void setup() {
  sayBegin();
  strip.begin();
  strip.setBrightness(BRIGHTNESS);
  strip.clear();
  strip.show();
}

void loop() {
  say("Green: normal");
  fill(0, 255, 0);
  delay(2000);
  say("Orange: close to the threshold");
  fill(255, 100, 0);
  delay(2000);
  say("Red: anomaly");
  fill(255, 0, 0);
  delay(2000);

  say("Counting the LEDs: watch the light run along the strip");
  for (int i = 0; i < NUM_LEDS; i++) {
    strip.clear();
    strip.setPixelColor(i, strip.Color(0, 0, 255));
    strip.show();
    say("  LED %d", i + 1);
    delay(400);
  }
  strip.clear();
  strip.show();
  delay(1000);
}
