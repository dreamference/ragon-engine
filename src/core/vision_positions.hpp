// Where a picture's patches sit (specs/DREAMFERENCE_RAGON_ENGINE_VISION.md §20.1), for every backend's vision tower: no
// GPU type.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace ragon {

// torch.linspace(start, end, steps) in FP32, as its kernel computes it (the first half from start, the rest from end).
inline std::vector<float> torch_linspace(float start, float end, int steps) {
  std::vector<float> v(std::max(steps, 0));
  if (steps == 1) v[0] = start;
  if (steps <= 1) return v;
  const float step = (end - start) / static_cast<float>(steps - 1);
  const int halfway = steps / 2;
  for (int i = 0; i < steps; ++i)
    v[i] = i < halfway ? start + step * static_cast<float>(i) : end - step * static_cast<float>(steps - i - 1);
  return v;
}

// The host side of the position embedding and the rotary positions for a gh x gw patch grid, in merge-window order
// (§20.1): the four bilinear corners into the side x side table and their weights (FP32, as production computes them
// before the BF16 cast), and each patch's (row, col).
inline void vision_positions(int gh, int gw, int merge, int side, std::vector<int>& idx4, std::vector<float>& wt4,
                      std::vector<int>& rowcol) {
  const int n = gh * gw;
  idx4.assign(size_t(4) * n, 0);
  wt4.assign(size_t(4) * n, 0.f);
  rowcol.assign(size_t(2) * n, 0);
  const std::vector<float> hs = torch_linspace(0.f, float(side - 1), gh), ws = torch_linspace(0.f, float(side - 1), gw);
  int p = 0;
  for (int bh = 0; bh < gh / merge; ++bh)
    for (int bw = 0; bw < gw / merge; ++bw)
      for (int mh = 0; mh < merge; ++mh)
        for (int mw = 0; mw < merge; ++mw, ++p) {
          const int r = bh * merge + mh, c = bw * merge + mw;
          const int hf = static_cast<int>(hs[r]), wf = static_cast<int>(ws[c]);
          const int hc = std::min(hf + 1, side - 1), wc = std::min(wf + 1, side - 1);
          const float dh = hs[r] - static_cast<float>(hf), dw = ws[c] - static_cast<float>(wf);
          // production's form: w11 = dh dw, w10 = dh - w11, w01 = dw - w11, w00 = 1 - dh - w01
          const float w11 = dh * dw, w10 = dh - w11, w01 = dw - w11, w00 = 1.f - dh - w01;
          const int idx[4] = {hf * side + wf, hf * side + wc, hc * side + wf, hc * side + wc};
          const float wt[4] = {w00, w01, w10, w11};
          for (int i = 0; i < 4; ++i) {
            idx4[size_t(i) * n + p] = idx[i];
            wt4[size_t(i) * n + p] = wt[i];
          }
          rowcol[2 * size_t(p)] = r;
          rowcol[2 * size_t(p) + 1] = c;
        }
}

// The vision rotary's turn of each position 0 .. n - 1 at each of its 18 frequencies 10000^(-2j / 36), [n][18][cos, sin], in
// FP32 as the CUDA tower's kernel computes them.
inline std::vector<float> vision_turns(int n) {
  std::vector<float> t(size_t(n) * 36);
  for (int j = 0; j < 18; ++j) {
    const float inv = 1.f / std::pow(10000.f, static_cast<float>(2 * j) / 36.f);
    for (int i = 0; i < n; ++i) {
      const float angle = static_cast<float>(i) * inv;
      t[size_t(i) * 36 + 2 * j] = std::cos(angle);
      t[size_t(i) * 36 + 2 * j + 1] = std::sin(angle);
    }
  }
  return t;
}

}  // namespace ragon
