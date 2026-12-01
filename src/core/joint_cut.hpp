// Where the next joint-prefill chunk ends (Engine::joint_chunk_end): the chunk's length, cut at the first chunk bound and
// at the first soft point inside it. A joint pass captures no soft state (the in-pass capture has a single slot), so a
// soft point ends the chunk and chunk_end saves the state there, as chunk_begin does; every cut sits on the resume grid,
// so the bits are those of the serial chunks. Host only, so a test needs no weights.
#pragma once

#include <algorithm>
#include <vector>

namespace ragon {

// `next`: the first position not yet processed; `len`: the prompt's length; `chunk`: tokens per pass (a multiple of the
// resume grid); `bounds` and `soft`: sorted cut positions. last_only (RAGON_JOINT_LAST=1, the rule of before): the last
// chunk only, with no soft point inside, -1 otherwise. Returns the chunk's end, always > next while next < len.
inline int joint_cut_end(int next, int len, int chunk, const std::vector<int>& bounds, const std::vector<int>& soft,
                         bool last_only) {
  int end = std::min(next + chunk, len);
  for (int b : bounds)
    if (b > next && b < end) {
      end = b;
      break;
    }
  for (int b : soft)  // sorted
    if (b > next && b < end) {
      if (last_only) return -1;
      end = b;
      break;
    }
  if (last_only && end < len) return -1;
  return end;
}

}  // namespace ragon
