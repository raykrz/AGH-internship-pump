// recordClip(): reads the microphone at an exact 16,000 samples per second.
// Each sample has its own due time, so small delays never add up.
#pragma once
#include <Arduino.h>

const uint32_t SAMPLE_RATE = 16000;

// Fills samples[0..count) with 12-bit readings (0..4095) from pin.
// Sets measuredRate and returns how many samples were taken more than one period late.
// Optional cue: cue(true) runs right after sample cueOn is taken, cue(false) right after sample cueOff.
inline uint32_t recordClip(int pin, uint16_t* samples, uint32_t count, float& measuredRate,
                           void (*cue)(bool) = nullptr, uint32_t cueOn = 0, uint32_t cueOff = 0) {
  uint32_t late = 0;
  int64_t start = esp_timer_get_time();
  for (uint32_t i = 0; i < count; i++) {
    int64_t due = start + (int64_t)i * 1000000 / SAMPLE_RATE;
    while (esp_timer_get_time() < due) {}
    if (esp_timer_get_time() - due > 1000000 / SAMPLE_RATE) late++;
    samples[i] = analogRead(pin);
    if (cue && i == cueOn) cue(true);
    if (cue && i == cueOff) cue(false);
  }
  measuredRate = count * 1e6f / (esp_timer_get_time() - start);
  return late;
}
