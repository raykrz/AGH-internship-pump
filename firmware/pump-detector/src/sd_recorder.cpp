// Records microphone clips straight to the SD card as WAV files.
//
// Type a command in the serial monitor and press Return:
//   normal 60      records 60 seconds and saves it as /normal_001.wav (then _002, _003, ...)
//   trial inlet1   records a 20 s trial: at a random moment 5 to 8 s in, the LED turns
//                  white for 6 s. Act (block, sham or door) while it's white.
//   list           lists the files on the card
// Press the board's BOOT button to repeat the last recording command.
// Every saved clip gets a line in /log.csv, including the exact cue times of trials.
//
// On-board LED: green = ready, orange = starting in 1 s, red = recording,
//               white = act now (trials only), blue = saving to the card,
//               flashing red = error (read the monitor).
#include <Arduino.h>
#include <SPI.h>
#include <SD.h>
#include "board.h"
#include "recorder.h"
#include "say.h"

const int MIC_PIN = 4;
const int BUTTON_PIN = 0;  // The BOOT button.
const int SD_CS = 10, SD_MOSI = 11, SD_SCK = 12, SD_MISO = 13;
const int MAX_SECONDS = 60;  // 60 s = 1.9 MB of PSRAM, out of 8 MB.
const int TRIAL_SECONDS = 20;
const float CUE_EARLIEST_S = 5.0, CUE_LATEST_S = 8.0, CUE_HOLD_S = 6.0;
const char* LOG_FILE = "/log.csv";

uint16_t* samples = nullptr;
String lastCommand = "test 5";
String typed;

void ledColor(uint8_t r, uint8_t g, uint8_t b) { statusLed(r, g, b); }

// Trial cue: white while you should act, red otherwise.
void trialCue(bool on) { on ? ledColor(40, 40, 40) : ledColor(40, 0, 0); }

void showError() {
  for (int i = 0; i < 6; i++) {
    ledColor(i % 2 ? 0 : 40, 0, 0);
    delay(150);
  }
  ledColor(0, 20, 0);
}

bool cardReady() {
  if (SD.cardType() != CARD_NONE) return true;
  SD.end();
  if (SD.begin(SD_CS, SPI)) return true;
  say("ERROR: no SD card found. Check the card is pushed in, then the 6 SD wires.");
  return false;
}

void put16(File& f, uint16_t v) { f.write((uint8_t*)&v, 2); }
void put32(File& f, uint32_t v) { f.write((uint8_t*)&v, 4); }

// Standard 44-byte header for 16-bit mono audio.
void writeWavHeader(File& f, uint32_t dataBytes) {
  f.write((const uint8_t*)"RIFF", 4); put32(f, 36 + dataBytes);
  f.write((const uint8_t*)"WAVEfmt ", 8); put32(f, 16);
  put16(f, 1); put16(f, 1);                 // PCM, 1 channel
  put32(f, SAMPLE_RATE); put32(f, SAMPLE_RATE * 2);
  put16(f, 2); put16(f, 16);                // 2 bytes per sample, 16 bits
  f.write((const uint8_t*)"data", 4); put32(f, dataBytes);
}

// First free name: /normal_001.wav, /normal_002.wav, ...
String nextFileName(const String& label) {
  char name[48];
  for (int n = 1; n < 1000; n++) {
    snprintf(name, sizeof(name), "/%s_%03d.wav", label.c_str(), n);
    if (!SD.exists(name)) return name;
  }
  return "";
}

bool validLabel(const String& label) {
  if (label.length() == 0 || label.length() > 20) return false;
  for (char c : label) {
    if (!isalnum(c) && c != '-' && c != '_') return false;
  }
  return true;
}

void listFiles() {
  if (!cardReady()) return showError();
  File root = SD.open("/");
  int count = 0;
  for (File f = root.openNextFile(); f; f = root.openNextFile()) {
    say("  %-28s %8u bytes", f.name(), (unsigned)f.size());
    count++;
  }
  say("%d files. Card: %llu MB used of %llu MB.", count, SD.usedBytes() >> 20, SD.totalBytes() >> 20);
}

// Adds one line to /log.csv. Returns false if the card refused.
bool logClip(const String& name, const String& label, int seconds, const String& cueOn, const String& cueOff,
             float rate, uint32_t late, uint16_t lowest, uint16_t highest) {
  bool isNew = !SD.exists(LOG_FILE);
  File f = SD.open(LOG_FILE, FILE_APPEND);
  if (!f) return false;
  if (isNew) f.println("file,label,seconds,cue_on_s,cue_off_s,rate,late,min,max");
  f.printf("%s,%s,%d,%s,%s,%.1f,%u,%u,%u\n", name.c_str() + 1, label.c_str(), seconds, cueOn.c_str(),
           cueOff.c_str(), rate, late, lowest, highest);
  f.close();
  return true;
}

// seconds = clip length; trial = cue the LED at a random moment (see the top of this file).
void record(const String& command, const String& label, int seconds, bool trial) {
  if (samples == nullptr) {
    say("ERROR: no PSRAM. Check board_build.arduino.memory_type in platformio.ini.");
    return showError();
  }
  if (!cardReady()) return showError();
  String name = nextFileName(label);
  if (name == "") {
    say("ERROR: 999 files already use the label '%s'.", label.c_str());
    return showError();
  }
  lastCommand = command;

  say("Recording %d s to %s ...", seconds, name.c_str());
  ledColor(40, 15, 0);
  delay(1000);  // So the click of the button or keyboard isn't in the clip.

  uint32_t count = seconds * SAMPLE_RATE;
  // Cue start on a 0.1 s grid between 5.0 and 8.0 s, held for 6 s.
  uint32_t cueOn = 0, cueOff = 0;
  if (trial) {
    float onS = CUE_EARLIEST_S + esp_random() % (int)((CUE_LATEST_S - CUE_EARLIEST_S) * 10 + 1) / 10.0f;
    cueOn = onS * SAMPLE_RATE;
    cueOff = cueOn + CUE_HOLD_S * SAMPLE_RATE;
  }
  ledColor(40, 0, 0);
  float rate;
  uint32_t late = recordClip(MIC_PIN, samples, count, rate, trial ? trialCue : nullptr, cueOn, cueOff);
  ledColor(0, 0, 40);

  // Turn the 0..4095 readings into 16-bit audio centred on 0, in place.
  uint64_t sum = 0;
  uint16_t lowest = 4095, highest = 0;
  for (uint32_t i = 0; i < count; i++) {
    sum += samples[i];
    lowest = min(lowest, samples[i]);
    highest = max(highest, samples[i]);
  }
  int32_t middle = sum / count;
  int16_t* audio = (int16_t*)samples;
  for (uint32_t i = 0; i < count; i++) {
    audio[i] = constrain(((int32_t)samples[i] - middle) * 16, -32768, 32767);
  }

  uint32_t dataBytes = count * 2;
  File f = SD.open(name, FILE_WRITE);
  bool ok = f;
  if (ok) {
    writeWavHeader(f, dataBytes);
    ok = f.write((const uint8_t*)audio, dataBytes) == dataBytes;
    f.close();
  }
  if (!ok) {
    SD.remove(name);  // Don't leave a broken file that looks like a real recording.
    say("ERROR: could not write %s. Is the card full, or not formatted as FAT32 (MS-DOS)?", name.c_str());
    return showError();
  }

  String cueOnS = trial ? String((float)cueOn / SAMPLE_RATE, 1) : "";
  String cueOffS = trial ? String((float)cueOff / SAMPLE_RATE, 1) : "";
  if (!logClip(name, label, seconds, cueOnS, cueOffS, rate, late, lowest, highest)) {
    say("WARNING  %s was saved, but log.csv could not be updated. Write down this clip's details.", name.c_str());
  }

  say("Saved    %s", name.c_str());
  if (trial) say("Cue      white from %s s to %s s", cueOnS.c_str(), cueOffS.c_str());
  say("Rate     %.1f samples/s (should be very close to %u)", rate, SAMPLE_RATE);
  say("Late     %u samples (should be 0 or tiny)", late);
  say("Readings min %u  max %u  middle %d  (of 0..4095)", lowest, highest, middle);
  if (lowest < 100 || highest > 4000) say("WARNING  the sound clipped. Move the mic a little further from the pump.");
  else if (highest - lowest < 40) say("WARNING  almost no signal. Check the Out wire on GPIO 4 and that the pump is on.");
  say("Ready. Type the next command, or press BOOT to repeat: %s", lastCommand.c_str());
  ledColor(0, 20, 0);
}

void handle(String command) {
  command.trim();
  if (command == "") return;
  if (command == "list") return listFiles();

  int space = command.indexOf(' ');
  String first = command.substring(0, space);
  String rest = space > 0 ? command.substring(space + 1) : "";
  if (first == "trial") {
    if (validLabel(rest)) return record(command, rest, TRIAL_SECONDS, true);
  } else {
    int seconds = rest.toInt();
    if (validLabel(first) && seconds >= 1 && seconds <= MAX_SECONDS) return record(command, first, seconds, false);
  }
  say("Commands:  <label> <seconds 1-%d>   e.g.  normal 60", MAX_SECONDS);
  say("           trial <label>            e.g.  trial inlet1");
  say("           list");
  say("Labels use only letters, digits, - and _.");
}

// Collects typed characters from either USB route until Return is pressed.
void readTyping(Stream& in) {
  while (in.available()) {
    char c = in.read();
    if (c == '\n' || c == '\r') {
      handle(typed);
      typed = "";
    } else if (typed.length() < 40) {
      typed += c;
    }
  }
}

void setup() {
  sayBegin();
  pinMode(BUTTON_PIN, INPUT_PULLUP);
  analogReadResolution(12);
  samples = (uint16_t*)ps_malloc(MAX_SECONDS * SAMPLE_RATE * sizeof(uint16_t));
  SPI.begin(SD_SCK, SD_MISO, SD_MOSI, SD_CS);
  delay(1500);  // Time for the monitor to connect.

  say("SD recorder. Type a label and seconds (normal 60), or a trial (trial inlet1).");
  say("Type 'list' to see the files. Press BOOT to repeat the last recording.");
  if (cardReady()) {
    say("SD card found: %llu MB.", SD.cardSize() >> 20);
    ledColor(0, 20, 0);
  } else {
    showError();
  }
}

void loop() {
  readTyping(Serial);
  readTyping(Serial0);

  if (digitalRead(BUTTON_PIN) == LOW) {
    delay(30);                                   // Debounce.
    while (digitalRead(BUTTON_PIN) == LOW) {}    // Wait for release.
    handle(lastCommand);
  }
}
