// LED pin test: finds which pin the board's RGB LED is wired to.
// Lights GPIO 48 in RED, then GPIO 38 in BLUE, 2 seconds each, over and over.
#include <Arduino.h>
#include "say.h"

void setup() {
  sayBegin();
}

void loop() {
  say("Trying GPIO 48: the LED should be RED now");
  rgbLedWrite(48, 40, 0, 0);
  delay(2000);
  rgbLedWrite(48, 0, 0, 0);

  say("Trying GPIO 38: the LED should be BLUE now");
  rgbLedWrite(38, 0, 0, 40);
  delay(2000);
  rgbLedWrite(38, 0, 0, 0);
}
