// Phase 3: record a sound clip and send it to the Mac.
// The Mac script (analysis/record.py) sends "REC <seconds>". The board then:
//   1. records the microphone on GPIO 4, 16000 times per second, into PSRAM (LED red)
//   2. sends the line "DATA <samples> <measured rate>" followed by the raw samples
//      (2 bytes each, low byte first), then goes back to waiting (LED green).
// Everything travels over the chip's own USB port (Serial).
#include <Arduino.h>
#include "board.h"
#include "recorder.h"

const int MIC_PIN = 4;
const int MAX_SECONDS = 30;          // 30 s = 960 KB, far below the 8 MB of PSRAM.

uint16_t* samples = nullptr;

void ledColor(uint8_t r, uint8_t g, uint8_t b) { statusLed(r, g, b); }

// Sends all bytes, waiting while the USB buffer is full instead of dropping any.
void sendAll(const uint8_t* data, size_t length) {
  while (length > 0) {
    size_t sent = Serial.write(data, length);
    data += sent;
    length -= sent;
    if (sent == 0) delay(1);
  }
}

void setup() {
  Serial.begin(115200);  // The number is ignored on the chip's own USB.
  Serial.setTxTimeoutMs(100);
  samples = (uint16_t*)ps_malloc(MAX_SECONDS * SAMPLE_RATE * sizeof(uint16_t));
  analogReadResolution(12);  // 0 to 4095
  ledColor(0, 20, 0);
}

void loop() {
  if (!Serial.available()) return;
  String command = Serial.readStringUntil('\n');
  if (!command.startsWith("REC ")) {
    Serial.println("ERR expected: REC <seconds>");
    return;
  }
  if (samples == nullptr) {
    Serial.println("ERR no PSRAM: check board_build.arduino.memory_type in platformio.ini");
    return;
  }
  int seconds = constrain(command.substring(4).toInt(), 1, MAX_SECONDS);
  uint32_t count = seconds * SAMPLE_RATE;

  ledColor(30, 0, 0);
  float measuredRate;
  uint32_t late = recordClip(MIC_PIN, samples, count, measuredRate);
  ledColor(0, 0, 30);

  Serial.printf("DATA %u %.1f %u\n", count, measuredRate, late);
  sendAll((const uint8_t*)samples, count * sizeof(uint16_t));  // The ESP32 is little-endian already.
  Serial.flush();
  ledColor(0, 20, 0);
}
