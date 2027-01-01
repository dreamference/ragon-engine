// The pictures of a Mac's conversations, between the server and the vision tower: what a start that reads them must check and
// plan, and the rows the text model takes in the place of a picture's ids. Header-only, so that the host's stand-in server
// runs it over the tower of tests/metal_standin.
#pragma once

#include <algorithm>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>

#include <nlohmann/json.hpp>

#include "backend/metal/vision.hpp"
#include "backend/metal/vision_weights.hpp"
#include "core/prompt_image.hpp"
#include "serve/host_memory.hpp"

namespace ragon::metal {

struct PicturePlan {
  VisionConfig config;
  VisionWeights weights;
};

// Adds pictures to the plan of a start on the checkpoint in `dir`, from its files' headers alone. Throws the reason why such
// a start must be refused.
inline PicturePlan plan_pictures(const std::string& dir, serve::MemoryPlan& plan, int context, bool freed_returned) {
  PicturePlan p;
  std::ifstream file(dir + "/config.json");
  const nlohmann::json config = nlohmann::json::parse(file);
  p.config.out = config.value("text_config", config).at("hidden_size").get<int>();
  if (size_t(p.config.out) * 2 * serve::kPictureRows > serve::kPictureRowsBytes)
    throw std::runtime_error("the text model is " + std::to_string(p.config.out) + " wide, more than the plan has room for");
  p.weights = check_vision_weights(dir, p.config);
  serve::metal_plan_pictures(plan, p.weights.copied_bytes, context, freed_returned);
  return p;
}

// The tower and the rows of the picture it read last, in the one buffer the plan has for them. The server's engine feeds a
// picture whole, so each is read once for a prompt. Called only by who holds the text model.
class PictureRowsBuffer {
 public:
  // `fits`: told how many bytes of weights the plan lacks, once Metal was asked what it reads in place; throws when they do
  // not fit.
  PictureRowsBuffer(Queue& q, const std::string& dir, const PicturePlan& p, const std::function<void(size_t)>& fits)
      : tower_(dir, {.workspace = serve::kPictureTowerBytes,
                     .copies = [&](size_t copied) { fits(copied - std::min(copied, p.weights.copied_bytes)); },
                     .config = p.config}),
        rows_(q.alloc(serve::kPictureRowsBytes)) {}

  View rows(const PromptImage& picture) {
    if (picture.token != held_) {
      held_ = 0;  // a reading that fails leaves none
      tower_.forward(picture.patches->data(), picture.grid_h, picture.grid_w, rows_);
      held_ = picture.token;
    }
    return rows_;
  }

 private:
  VisionTower tower_;
  View rows_;
  int held_ = 0;  // the id of the picture whose rows they are
};

}  // namespace ragon::metal
