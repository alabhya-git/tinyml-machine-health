#include "fft.h"

#include <math.h>

namespace motor {

bool Fft::begin(int n) {
  if (n <= 1 || n > kMaxN || (n & (n - 1)) != 0) return false;
  n_ = n;
  log2n_ = 0;
  while ((1 << log2n_) < n) ++log2n_;
  const double two_pi = 6.283185307179586476925286766559;
  for (int k = 0; k < n / 2; ++k) {
    // computed in double once at start-up, stored as float
    cos_[k] = static_cast<float>(cos(two_pi * k / n));
    sin_[k] = static_cast<float>(sin(two_pi * k / n));
  }
  for (int i = 0; i < n; ++i) {
    unsigned r = 0;
    for (int b = 0; b < log2n_; ++b)
      if (i & (1 << b)) r |= 1u << (log2n_ - 1 - b);
    rev_[i] = static_cast<unsigned short>(r);
  }
  return true;
}

void Fft::forward(float* re, float* im) const {
  const int n = n_;
  for (int i = 0; i < n; ++i) {
    const int j = rev_[i];
    if (j > i) {
      float t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (int size = 2; size <= n; size <<= 1) {
    const int half = size >> 1;
    const int step = n / size;
    for (int start = 0; start < n; start += size) {
      for (int k = 0; k < half; ++k) {
        const float wr = cos_[k * step];
        const float wi = -sin_[k * step];
        const int a = start + k;
        const int b = a + half;
        const float tr = wr * re[b] - wi * im[b];
        const float ti = wr * im[b] + wi * re[b];
        re[b] = re[a] - tr;
        im[b] = im[a] - ti;
        re[a] += tr;
        im[a] += ti;
      }
    }
  }
}

}  // namespace motor
