#ifndef UTIL_H
#define UTIL_H

#include <cmath>
#include <vector>
#include <numeric>
#include "move_gen.h"

using namespace Midnight;

inline Move reflect(Move &move) {
  return Move(static_cast<Square>(56 - (move.from() & ~7) + (move.from() & 7)),
              static_cast<Square>(56 - (move.to() & ~7) + (move.to() & 7)), move.type());
}

inline float mean(std::vector<float> &vec) {
  return std::accumulate(vec.begin(), vec.end(), 0.0f) / vec.size();
}

inline float stdev(const std::vector<float>& vec) {
  if (vec.empty()) return 0.0f;

  double mean = 0.0;
  double m2 = 0.0;
  std::size_t n = 0;

  for (float x : vec) {
    n++;
    double delta = x - mean;
    mean += delta / n;
    double delta2 = x - mean;
    m2 += delta * delta2;
  }

  return static_cast<float>(std::sqrt(m2 / n));
}

inline void normalize(std::vector<float> &vec) {
  float u = mean(vec);
  float s = stdev(vec);

  for (int i = 0; i < vec.size(); i++) {
    vec[i] = (vec[i] - u) / (s + 1e-6);
  }
}

#endif