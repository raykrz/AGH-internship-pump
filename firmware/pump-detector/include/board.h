// Pins for this exact board: ESP32-S3-DEV-KIT-N8R8.
#pragma once
#include <Arduino.h>

// The on-board RGB LED. On this board it is GPIO 38, not 48 (found with the LED pin test).
const int STATUS_LED_PIN = 38;

// This board's RGB LED takes red and green in the opposite order to what rgbLedWrite()
// sends, so green came out red. Always set the LED colour through this function.
inline void statusLed(uint8_t r, uint8_t g, uint8_t b) { rgbLedWrite(STATUS_LED_PIN, g, r, b); }
