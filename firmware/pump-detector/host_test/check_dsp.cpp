// Mac-side check: runs include/detector_dsp.h on one recorded WAV, exactly as the board would,
// and prints one line per window. compare.py checks the lines against Python's frozen pipeline.
// Build and run: see compare.py.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "../include/detector_dsp.h"

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: check_dsp file.wav\n"); return 1; }
  FILE* f = fopen(argv[1], "rb");
  if (!f) { perror(argv[1]); return 1; }
  fseek(f, 44, SEEK_SET);  // the recorder writes a plain 44-byte header
  std::vector<int16_t> pcm;
  int16_t v;
  while (fread(&v, 2, 1, f) == 1) pcm.push_back(v);
  fclose(f);

  static Detector det;
  std::vector<float> w(kWindowSamples);
  const size_t trim = kSampleRate / 2;  // the feature contract drops the first 0.5 s of a clip
  for (size_t start = trim; start + kWindowSamples <= pcm.size(); start += kHopSamples) {
    // the board centres each window on its own average; Python centres the whole clip (no effect, see notebook 02)
    double mean = 0;
    for (int i = 0; i < kWindowSamples; i++) mean += pcm[start + i];
    mean /= kWindowSamples;
    for (int i = 0; i < kWindowSamples; i++) w[i] = (float)((pcm[start + i] - mean) / 32768.0);
    WindowResult r = det.process(w.data());
    bool alarm = det.pushDecision(r.above);
    printf("%.1f,%.6f,%.6f,%d,%d,%d", (start + kWindowSamples) / (double)kSampleRate, r.score, r.gateProb, r.gate, r.above, alarm);
    const float* x = det.melWindow();
    for (int i = 0; i < kNumFrames * kNumMels; i++) printf(",%.4f", x[i]);
    printf("\n");
  }
  return 0;
}
