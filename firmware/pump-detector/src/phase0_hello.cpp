// Phase 0: first program for the ESP32-S3.
// Blinks the on-board RGB LED and reports the board's memory once a second.
#include <Arduino.h>
#include "say.h"
#include "board.h"

int count = 0;

void setup() {
  sayBegin();
}

void loop() {
  statusLed(0, 20, 0);     // green, low brightness
  delay(500);
  statusLed(0, 0, 0);      // off
  delay(500);

  count++;
  say("Hello from the ESP32-S3! #%d | Flash: %u MB | Free PSRAM: %u KB | Free RAM: %u KB",
      count, ESP.getFlashChipSize() / (1024 * 1024), ESP.getFreePsram() / 1024, ESP.getFreeHeap() / 1024);
}
