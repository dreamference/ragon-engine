// Where a prompt's pictures sit and the rotary positions of its rows (specs/DREAMFERENCE_RAGON_ENGINE_VISION.md §20.1), one
// rule for every backend. Host only. Positions follow from the prompt alone, so a resumed, restored or forked conversation
// works them out again from its tokens and nothing of them is saved.
#pragma once

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/prompt_image.hpp"

namespace ragon {

// One run of a picture's ids: where it starts, how many tokens, the picture (an index into the prompt's), the merged grid
// (rows, cols) and the position of its first row.
struct PictureSpan {
  int start = 0, len = 0, image = 0, rows = 0, cols = 0, base = 0;
  int end() const { return start + len; }
  int shift() const { return std::max(rows, cols) - len; }  // what it moves the text after it by
};

// The spans of a prompt, in order. A token that is neither in the vocabulary nor a whole run of a picture of `images` throws.
inline std::vector<PictureSpan> picture_spans(const std::vector<int>& prompt, int vocab, const std::vector<PromptImage>& images) {
  std::vector<PictureSpan> spans;
  const int L = static_cast<int>(prompt.size());
  int next_pos = 0;
  for (int i = 0; i < L;) {
    const int t = prompt[i];
    if (t >= 0 && t < vocab) {
      ++i;
      ++next_pos;
      continue;
    }
    if (t < kImageTokenBase) throw std::runtime_error("prompt token " + std::to_string(t) + " is outside the vocabulary");
    const auto im = std::find_if(images.begin(), images.end(), [t](const PromptImage& p) { return p.token == t; });
    if (im == images.end()) throw std::runtime_error("the prompt holds an image id with no image");
    PictureSpan sp;
    sp.start = i;
    sp.image = static_cast<int>(im - images.begin());
    sp.rows = im->grid_h / 2;
    sp.cols = im->grid_w / 2;
    sp.base = next_pos;
    int j = i;
    while (j < L && prompt[j] == t && j - i < im->tokens()) ++j;
    sp.len = j - i;
    if (sp.len == 0 || sp.len != im->tokens())
      throw std::runtime_error("an image's run of ids is " + std::to_string(sp.len) + " tokens, its grid needs " +
                               std::to_string(im->tokens()));
    spans.push_back(sp);
    next_pos += std::max(sp.rows, sp.cols);
    i = j;
  }
  return spans;
}

// A text row's position less its index, for a row with the spans that end at or before `row` in front of it.
inline int rope_delta(const std::vector<PictureSpan>& spans, int row) {
  int delta = 0;
  for (const PictureSpan& sp : spans)
    if (sp.end() <= row) delta += sp.shift();
  return delta;
}

// The positions (temporal, height, width) of prompt rows [from, to) into out, 3 a row.
inline void rope_rows(const std::vector<PictureSpan>& spans, int from, int to, std::vector<int>& out) {
  out.resize(size_t(3) * std::max(0, to - from));
  int delta = 0;
  size_t k = 0;
  for (int i = from; i < to; ++i) {
    for (; k < spans.size() && spans[k].end() <= i; ++k) delta += spans[k].shift();
    int* o = out.data() + size_t(3) * (i - from);
    if (k < spans.size() && i >= spans[k].start) {
      const PictureSpan& sp = spans[k];
      const int j = i - sp.start;
      o[0] = sp.base;
      o[1] = sp.base + j / sp.cols;
      o[2] = sp.base + j % sp.cols;
    } else {
      o[0] = o[1] = o[2] = i + delta;
    }
  }
}

// Which of the three positions turns rotary frequency i of 32: sections [11, 11, 10], interleaved.
constexpr int rope_axis(int i) { return i % 3 == 1 && i < 33 ? 1 : i % 3 == 2 && i < 30 ? 2 : 0; }

}  // namespace ragon
