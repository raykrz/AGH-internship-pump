// The frozen iteration-2 detector, step by step, in plain C++ (no Arduino code), so the same
// file runs on the board and in the Mac check in host_test/.
//   1 s of audio (16000 readings) -> log-mel window (61 frames x 40 bands)
//   -> 80 numbers (mean and spread of each band) -> score (Mahalanobis distance)
//   + gate ("is the pump running?") -> decision -> alarm after 4 decisions in a row.
// The numbers come from models/v2 (detector_params.h) and the feature contract (mel_filterbank.h).
#pragma once
#include <math.h>
#include <stdint.h>
#include "detector_params.h"
#include "mel_filterbank.h"

static_assert(kWindowSamples == 16000 && kFftSize == 512 && kFftHop == 256, "feature contract changed");

struct WindowResult {
  float score;       // anomaly score; above kThreshold means "sounds wrong"
  float gateProb;    // probability that the pump is NOT running
  bool gate;         // true = pump off ("nothing")
  bool above;        // score > kThreshold and the pump is running
  float level;       // average log-mel level in dB, for the monitor
};

class Detector {
 public:
  Detector() {
    for (int n = 0; n < kFftSize; n++) hann_[n] = 0.5f - 0.5f * cosf(2.0f * (float)M_PI * n / kFftSize);  // periodic Hann
    for (int k = 0; k < kFftSize / 2; k++) {
      twCos_[k] = cosf(2.0f * (float)M_PI * k / kFftSize);
      twSin_[k] = -sinf(2.0f * (float)M_PI * k / kFftSize);
    }
  }

  // samples: 16000 microphone readings in time order, already centred and scaled like the recordings,
  // i.e. (reading - average) / 2048, which equals the WAV value / 32768.
  WindowResult process(const float* samples) {
    logMel(samples);
    WindowResult r;
    r.score = mahalanobis();
    gate(r);
    r.above = (r.score > kThreshold) && !r.gate;
    return r;
  }

  // Alarm rule: ON when the last kRuleN decisions include at least kRuleK "above" (4 in a row).
  bool pushDecision(bool above) {
    history_ = ((history_ << 1) | (above ? 1u : 0u)) & ((1u << kRuleN) - 1);
    if (count_ < kRuleN) count_++;
    return __builtin_popcount(history_) >= kRuleK;
  }

  const float* melWindow() const { return &x_[0][0]; }  // (61, 40), for checking against Python

 private:
  float x_[kNumFrames][kNumMels];
  float hann_[kFftSize], twCos_[kFftSize / 2], twSin_[kFftSize / 2];
  float re_[kFftSize], im_[kFftSize];
  uint32_t history_ = 0;
  int count_ = 0;

  void fft() {  // in-place radix-2 FFT of re_/im_
    for (int i = 1, j = 0; i < kFftSize; i++) {
      int bit = kFftSize >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j |= bit;
      if (i < j) {
        float t = re_[i]; re_[i] = re_[j]; re_[j] = t;
        t = im_[i]; im_[i] = im_[j]; im_[j] = t;
      }
    }
    for (int len = 2; len <= kFftSize; len <<= 1) {
      int step = kFftSize / len;
      for (int i = 0; i < kFftSize; i += len) {
        for (int k = 0; k < len / 2; k++) {
          float wr = twCos_[k * step], wi = twSin_[k * step];
          int a = i + k, b = i + k + len / 2;
          float tr = re_[b] * wr - im_[b] * wi, ti = re_[b] * wi + im_[b] * wr;
          re_[b] = re_[a] - tr; im_[b] = im_[a] - ti;
          re_[a] += tr; im_[a] += ti;
        }
      }
    }
  }

  void logMel(const float* s) {
    float power[kFftSize / 2 + 1];
    for (int t = 0; t < kNumFrames; t++) {
      const float* frame = s + t * kFftHop;
      for (int n = 0; n < kFftSize; n++) { re_[n] = frame[n] * hann_[n]; im_[n] = 0.0f; }
      fft();
      for (int k = 0; k <= kFftSize / 2; k++) power[k] = re_[k] * re_[k] + im_[k] * im_[k];
      int w = 0;
      for (int m = 0; m < kNumMels; m++) {
        float e = 0.0f;
        for (int k = kMelFirst[m]; k <= kMelLast[m]; k++) e += kMelWeights[w++] * power[k];
        x_[t][m] = 10.0f * log10f(e + kLogEps);
      }
    }
  }

  float mahalanobis() {
    float d[kNumFeatures];
    for (int m = 0; m < kNumMels; m++) {
      float mean = 0.0f;
      for (int t = 0; t < kNumFrames; t++) mean += x_[t][m];
      mean /= kNumFrames;
      float var = 0.0f;
      for (int t = 0; t < kNumFrames; t++) var += (x_[t][m] - mean) * (x_[t][m] - mean);
      d[m] = mean - kMu[m];
      d[kNumMels + m] = sqrtf(var / kNumFrames) - kMu[kNumMels + m];
    }
    float score = 0.0f;
    for (int i = 0; i < kNumFeatures; i++) {
      float row = 0.0f;
      for (int j = 0; j < kNumFeatures; j++) row += kPrecision[i][j] * d[j];
      score += d[i] * row;
    }
    return score;
  }

  void gate(WindowResult& r) {
    float level = 0.0f, shape[kNumMels] = {0};
    for (int t = 0; t < kNumFrames; t++) {
      float frameLevel = 0.0f;
      for (int m = 0; m < kNumMels; m++) frameLevel += x_[t][m];
      frameLevel /= kNumMels;
      level += frameLevel;
      for (int m = 0; m < kNumMels; m++) shape[m] += x_[t][m] - frameLevel;
    }
    level /= kNumFrames;
    float dot = 0.0f, ns = 0.0f, nt = 0.0f;
    for (int m = 0; m < kNumMels; m++) {
      shape[m] /= kNumFrames;
      dot += shape[m] * kGateTemplate[m];
      ns += shape[m] * shape[m];
      nt += kGateTemplate[m] * kGateTemplate[m];
    }
    float pumpLike = dot / (sqrtf(ns) * sqrtf(nt) + 1e-12f);
    float z = kGateCoef[0] * (level - kGateMean[0]) / kGateStd[0] +
              kGateCoef[1] * (pumpLike - kGateMean[1]) / kGateStd[1] + kGateIntercept;
    r.gateProb = 1.0f / (1.0f + expf(-z));
    r.gate = r.gateProb > kGateThreshold;
    r.level = level;
  }
};
