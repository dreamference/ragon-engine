// A stand-in for backend/metal/vision.hpp: no picture becomes rows here. The log says what the tower was given, its grid and
// whether the picture is more red or more blue. RAGON_STANDIN_TOWER_COPIES: the bytes of weights that Metal would not read in
// place. RAGON_STANDIN_TOWER_FAILS: which of its pictures, counted from 1, it fails on.
#pragma once

#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <string>

#include "backend/metal/model.hpp"
#include "core/vision_config.hpp"

namespace ragon::metal {

class VisionTower {
 public:
  struct Options {
    size_t workspace = SIZE_MAX;
    std::function<void(size_t)> copies = [](size_t) {};
    VisionConfig config;
  };
  VisionTower(const std::string&, Options o) : c_(o.config) {
    if (const char* n = std::getenv("RAGON_STANDIN_TOWER_COPIES")) o.copies(std::strtoull(n, nullptr, 10));
  }
  void forward(const uint16_t* patches, int gh, int gw, View) {
    double red = 0, blue = 0;
    const size_t third = size_t(c_.patch_dim()) / 3;
    for (size_t p = 0; p < size_t(gh) * size_t(gw); ++p)
      for (size_t i = 0; i < third; ++i)
        red += value(patches[3 * third * p + i]), blue += value(patches[3 * third * p + 2 * third + i]);
    const char* fails = std::getenv("RAGON_STANDIN_TOWER_FAILS");
    if (++given_ == (fails ? std::atoi(fails) : 0)) throw std::runtime_error("stand-in: a failed tower");
    std::fprintf(stderr, "stand-in tower: %d x %d, %s\n", gh, gw, red > blue ? "red" : "blue");
  }

 private:
  static float value(uint16_t bf16) { return std::bit_cast<float>(uint32_t(bf16) << 16); }
  VisionConfig c_;
  int given_ = 0;
};

}  // namespace ragon::metal
