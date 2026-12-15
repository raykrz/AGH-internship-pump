// say(): prints a line on both routes the board can use to reach your Mac:
//   Serial  = the ESP32-S3's own USB
//   Serial0 = its serial port, which some boards connect to USB through a converter chip
// Whichever route your board uses, the text arrives.
#pragma once
#include <Arduino.h>
#include <stdarg.h>

inline void sayBegin() {
  Serial.begin(115200);
  Serial0.begin(115200);
  Serial.setTxTimeoutMs(0);  // Don't wait if nothing is listening on the USB route.
}

inline void say(const char* format, ...) {
  char line[200];
  va_list args;
  va_start(args, format);
  vsnprintf(line, sizeof(line), format, args);
  va_end(args);
  Serial.println(line);
  Serial0.println(line);
}
