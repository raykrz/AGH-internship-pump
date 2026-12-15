// Phase 5: SD card test.
// Starts the card, writes a small file, reads it back, and prints PASS or FAIL.
#include <Arduino.h>
#include <SPI.h>
#include <SD.h>
#include "say.h"

const int SD_CS = 10;
const int SD_MOSI = 11;
const int SD_SCK = 12;
const int SD_MISO = 13;

void setup() {
  sayBegin();
  delay(1500);
  say("SD card test starting...");

  SPI.begin(SD_SCK, SD_MISO, SD_MOSI, SD_CS);
  if (!SD.begin(SD_CS, SPI)) {
    say("FAIL: no SD card found. Check the card is inserted, then check every wire.");
    return;
  }
  say("Card found. Size: %llu MB", SD.cardSize() / (1024ULL * 1024ULL));

  File file = SD.open("/test.txt", FILE_WRITE);
  if (!file) {
    say("FAIL: could not create a file. Is the card formatted as MS-DOS (FAT)?");
    return;
  }
  file.println("Hello from the ESP32-S3");
  file.close();

  file = SD.open("/test.txt");
  String text = file ? file.readStringUntil('\n') : "";
  file.close();
  text.trim();

  if (text == "Hello from the ESP32-S3") {
    say("PASS: wrote and read back test.txt. The SD card works.");
  } else {
    say("FAIL: the file read back wrong: '%s'", text.c_str());
  }
}

void loop() {
}
