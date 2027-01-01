// How many groups of code tables a WebP can make libwebp allocate, read from the file before libwebp is given it.
// A lossless stream may cut its picture into blocks with codes of their own. libwebp (since 1.0.1) makes room for the tables
// of all groups at once: of as many as there are blocks, or of up to 1,000 whatever the blocks. The blocks' size comes after
// the stream's transforms, whose small images are coded too, so those are read here, symbol by symbol and keeping none.
// The rule: a stream that libwebp would read up to that allocation is either counted right here or called damaged.
// The reader allocates nothing, reads nothing past its bytes, and ends after one step a pixel of the two small images.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ragon::serve {

class WebpCodes {
 public:
  // A whole file, whose sides libwebp has read from its header. Its blocks (1 where it has one group of codes, 0 where it has
  // none), or -1 when it is damaged before they are known: libwebp refuses such a file as well.
  static int64_t blocks(const uint8_t* file, size_t size, uint32_t width, uint32_t height) {
    size_t at = 12;  // after RIFF, its size and WEBP
    const auto is = [&](const char* name) { return size - at >= 4 && std::memcmp(file + at, name, 4) == 0; };
    const uint8_t* alpha = nullptr;
    size_t alpha_size = 0;
    if (size < at) return -1;
    if (is("VP8X")) {  // then other chunks may come before the picture's; of several alphas libwebp takes the last
      for (at += 18; size >= at && !is("VP8 ") && !is("VP8L");) {
        if (size - at < 8) return -1;
        const size_t n = file[at + 4] | size_t(file[at + 5]) << 8 | size_t(file[at + 6]) << 16 | size_t(file[at + 7]) << 24;
        if (n > size - at - 8) return -1;
        if (is("ALPH")) alpha = file + at + 8, alpha_size = n;
        at += 8 + n + n % 2;
      }
      if (size < at) return -1;
    }
    if (is("VP8 ")) {
      if (!alpha) return 0;
      if (alpha_size < 1 || (alpha[0] & 3) > 1) return -1;
      return (alpha[0] & 3) == 0 ? 0 : WebpCodes(alpha + 1, alpha_size - 1).stream(width, height);
    }
    // A lossless stream ends with the file, whatever its chunk says; libwebp also takes one without a chunk's header.
    if (is("VP8L")) at += 8;
    if (size < at + 5) return -1;
    if (file[at] != 0x2f) return 0;  // a lossy picture without a chunk's header, which cannot have an alpha
    return WebpCodes(file + at + 5, size - at - 5).stream(width, height);
  }

 private:
  static constexpr int kLiterals = 256, kLengths = 24, kDistances = 40, kMaxCache = 11;

  WebpCodes(const uint8_t* p, size_t n) : p_(p), bits_(uint64_t(n) * 8) {}

  // Bits past the end are 0; ended() tells that some were asked for.
  uint32_t get(int n) {
    uint32_t v = 0;
    for (int k = 0; k < n; ++k, ++at_)
      if (at_ < bits_) v |= uint32_t(p_[at_ >> 3] >> (at_ & 7) & 1) << k;
    return v;
  }
  bool ended() const { return at_ > bits_; }

  // A prefix code as its symbols in the order of their codes, and how many there are of each length.
  struct Code {
    std::array<int, 16> count{};
    std::array<uint16_t, kLiterals + kLengths + (1 << kMaxCache)> symbols;
    bool one = false;  // one symbol, which takes no bits

    // False when the lengths make no complete code, which libwebp refuses.
    bool set(const uint8_t* lengths, int n) {
      count.fill(0);
      for (int i = 0; i < n; ++i) ++count[lengths[i]];
      const int used = n - count[0];
      count[0] = 0;
      std::array<int, 16> next{};
      int open = 1;
      bool over = false;
      for (int len = 1; len <= 15; ++len) {
        next[len] = next[len - 1] + count[len - 1];
        open = open * 2 - count[len];
        over = over || open < 0;
        if (over) break;
      }
      one = used == 1;
      if (used == 0 || over || (!one && open != 0)) return false;
      for (int i = 0; i < n; ++i)
        if (lengths[i]) symbols[next[lengths[i]]++] = static_cast<uint16_t>(i);
      return true;
    }
  };

  int symbol(const Code& c) {
    if (c.one) return c.symbols[0];
    int code = 0, first = 0, before = 0;
    for (int len = 1; len <= 15; ++len) {
      code = code << 1 | int(get(1));
      first = (first + c.count[len - 1]) << 1;
      if (code - first < c.count[len]) return c.symbols[before + code - first];
      before += c.count[len];
    }
    return 0;  // not reached: the code is complete
  }

  bool read_code(Code& c, int alphabet) {
    std::array<uint8_t, kLiterals + kLengths + (1 << kMaxCache)> lengths{};
    if (get(1)) {  // one or two symbols, written out; one beyond the alphabet does not count
      const bool two = get(1);
      const int n = get(1) ? 8 : 1;
      lengths[get(n)] = 1;
      if (two) lengths[get(8)] = 1;
      return c.set(lengths.data(), alphabet);
    }
    static constexpr std::array<uint8_t, 19> order = {17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    const int given = int(get(4)) + 4;
    for (int i = 0; i < given; ++i) lengths[order[i]] = static_cast<uint8_t>(get(3));
    if (!c.set(lengths.data(), 19)) return false;
    lengths.fill(0);
    int left = alphabet;  // how many lengths and repeats are written
    if (get(1)) {
      const int n = 2 + 2 * int(get(3));
      left = 2 + int(get(n));
      if (left > alphabet) return false;
    }
    uint8_t last = 8;
    for (int i = 0; i < alphabet && left > 0; --left) {
      const int s = symbol(c);
      if (s < 16) {
        lengths[i++] = static_cast<uint8_t>(s);
        if (s) last = static_cast<uint8_t>(s);
        continue;
      }
      const int times = s == 16 ? 3 + int(get(2)) : s == 17 ? 3 + int(get(3)) : 11 + int(get(7));
      if (times > alphabet - i) return false;
      std::fill_n(lengths.begin() + i, times, s == 16 ? last : uint8_t{0});
      i += times;
    }
    return c.set(lengths.data(), alphabet);
  }

  // The number a length's or a distance's symbol stands for, with the bits that follow it.
  uint32_t number(int s) {
    if (s < 4) return uint32_t(s) + 1;
    const int extra = (s - 2) >> 1;
    return (uint32_t(2 + (s & 1)) << extra) + get(extra) + 1;
  }

  bool read_cache(int& size) {
    size = 0;
    if (!get(1)) return true;
    const int n = int(get(4));
    size = 1 << n;
    return n >= 1 && n <= kMaxCache;
  }

  // Passes over the image of a transform. A distance that leads before its first pixel is left to libwebp to refuse.
  bool skip_image(uint32_t width, uint32_t height) {
    int cache = 0;
    if (!read_cache(cache)) return false;
    for (int k = 0; k < 5; ++k)
      if (!read_code(codes_[k], k == 0 ? kLiterals + kLengths + cache : k == 4 ? kDistances : kLiterals)) return false;
    for (uint64_t left = uint64_t(width) * height; left > 0;) {
      if (ended()) return false;
      const int s = symbol(codes_[0]);
      uint64_t pixels = 1;
      if (s < kLiterals) {
        for (int k = 1; k < 4; ++k) symbol(codes_[k]);
      } else if (s < kLiterals + kLengths) {
        pixels = number(s - kLiterals);
        number(symbol(codes_[4]));
      }
      if (pixels > left) return false;
      left -= pixels;
    }
    return !ended();
  }

  int64_t stream(uint32_t width, uint32_t height) {
    const auto parts = [](uint32_t n, int bits) { return (n + (1u << bits) - 1) >> bits; };
    for (uint32_t seen = 0; get(1);) {
      const uint32_t type = get(2);
      if (seen >> type & 1) return -1;
      seen |= 1u << type;
      if (type < 2) {  // a predictor or colour factors for every block of pixels
        const int bits = 2 + int(get(3));
        if (!skip_image(parts(width, bits), parts(height, bits))) return -1;
      } else if (type == 3) {  // a palette; up to 8 pixels of a small one share one, and the blocks are of those
        const uint32_t colours = get(8) + 1;
        if (!skip_image(colours, 1)) return -1;
        width = parts(width, colours > 16 ? 0 : colours > 4 ? 1 : colours > 2 ? 2 : 3);
      }
    }
    int cache = 0;
    if (!read_cache(cache)) return -1;
    int64_t n = 1;
    if (get(1)) {
      const int bits = 2 + int(get(3));
      n = int64_t(parts(width, bits)) * parts(height, bits);
    }
    return ended() ? -1 : n;
  }

  const uint8_t* p_;
  uint64_t bits_, at_ = 0;
  std::array<Code, 5> codes_;
};

}  // namespace ragon::serve
