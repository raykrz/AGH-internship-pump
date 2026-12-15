// Phase 2: microphone level meter.
// Reads the microphone on GPIO 4 as fast as possible for 100 ms, then prints
// the lowest and highest voltage seen and a bar showing how loud the sound is.
#include <Arduino.h>
#include "say.h"

const int MIC_PIN = 4;
const int WINDOW_MS = 100;

void setup() {
  sayBegin();
  delay(1000);
  say("Microphone level meter. Expect about 1250 mV in silence, swinging wider with sound.");
}

void loop() {
  int lowest = 99999, highest = 0;
  uint32_t start = millis();
  while (millis() - start < WINDOW_MS) {
    int mv = analogReadMilliVolts(MIC_PIN);  // Voltage on the pin, in millivolts.
    if (mv < lowest) lowest = mv;
    if (mv > highest) highest = mv;
  }

  int swing = highest - lowest;  // Bigger swing = louder sound.
  char bar[41];
  int length = swing / 50;  // One # per 50 mV of swing, up to 40.
  if (length > 40) length = 40;
  for (int i = 0; i < length; i++) bar[i] = '#';
  bar[length] = '\0';

  const char* warning = "";
  if (lowest < 150 || highest > 2900) warning = "  <- TOO LOUD: lower the gain";
  if (highest < 300) warning = "  <- NO SIGNAL: check the Out wire";

  say("low %4d mV  high %4d mV  swing %4d mV |%s%s", lowest, highest, swing, bar, warning);
}
