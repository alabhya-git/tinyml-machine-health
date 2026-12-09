// In-place iterative radix-2 complex FFT (float32). Portable C++11.
#pragma once
#include <stddef.h>

namespace motor {

class Fft {
 public:
  // n must be a power of two and <= kMaxN. Precomputes twiddles + bit reversal.
  static const int kMaxN = 2048;
  bool begin(int n);
  // Forward transform, X[k] = sum_n x[n] exp(-2*pi*i*k*n/N)
  void forward(float* re, float* im) const;
  int size() const { return n_; }

 private:
  int n_ = 0;
  int log2n_ = 0;
  float cos_[kMaxN / 2];
  float sin_[kMaxN / 2];
  unsigned short rev_[kMaxN];
};

}  // namespace motor
