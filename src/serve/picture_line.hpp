// A request's pictures on a server whose memory plan counts one decoding (metal_plan_pictures): whatever the number of HTTP
// threads, one request at a time measures, decodes and resizes, to be answered and to be counted alike. Runs on the
// request's own thread, which waits here: for that line, and for the room that the patches of all requests share.
// Both are first come, first served, and a request whose client left gives its place to the next within kLeftEveryMs.
#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "serve/image_input.hpp"
#include "serve/left.hpp"

namespace ragon::serve {

class PictureLine {
 public:
  using Hold = std::shared_ptr<ImageRoom::Hold>;
  PictureLine(int image_pad, int max_context) : pad_(image_pad), max_context_(max_context), room_(size_t(max_context)) {}

  // Whether a prompt needs attach: one without pictures, and without a picture's place, waits for nobody.
  bool reads(const std::vector<int>& prompt, const std::vector<std::string>& urls) const {
    return !urls.empty() || std::find(prompt.begin(), prompt.end(), pad_) != prompt.end();
  }

  // Puts the pictures of `urls` in the places the prompt has for them. `images` null: to count the prompt, no patches are
  // made. A prompt over the context is left at its full length with no picture decoded, unless it is counted. False: `left`
  // said that the client is gone. Throws ImageError.
  [[nodiscard]] bool attach(std::vector<int>& prompt, const std::vector<std::string>& urls, std::vector<PromptImage>* images,
                            const std::function<bool()>& left) {
    if (!images) {
      const Hold turn = enter(left);
      std::vector<PromptImage> counted;
      if (turn) attach_images(prompt, pad_, urls, registry_, config_, counted, false);
      return turn != nullptr;
    }
    for (Hold patches;;) {  // the room's: theirs once they are made
      const auto room = std::make_shared<Grant>();
      {
        const Hold turn = enter(left);
        if (!turn) return false;
        if (admit_images(prompt, pad_, urls, registry_, config_, max_context_, room_, patches, [room] { room->give(); }, *images))
          return true;
      }  // the line goes on while this request waits for room, which one behind it in the line may need to give back
      std::fprintf(stderr, "images: a request with %zu picture tokens waits for room\n", patches->tokens());
      if (!room->wait(left)) return false;
    }
  }

  // The turn to decode, until the Hold ends; null when the client left first.
  Hold enter(const std::function<bool()>& left) {
    const auto turn = std::make_shared<Grant>();
    Hold hold;
    if (!one_.enter(1, [turn] { turn->give(); }, hold) && !turn->wait(left)) hold.reset();
    return hold;
  }

 private:
  // What a waiting request is told once, on the thread of the request that made way.
  struct Grant {
    std::mutex mu;
    std::condition_variable cv;
    bool given = false;
    void give() {
      {
        std::lock_guard<std::mutex> l(mu);
        given = true;
      }
      cv.notify_all();
    }
    bool wait(const std::function<bool()>& left) {
      std::unique_lock<std::mutex> l(mu);
      while (!cv.wait_for(l, std::chrono::milliseconds(kLeftEveryMs), [&] { return given; }))
        if (left()) return false;
      return !left();
    }
  };

  const int pad_, max_context_;
  const ProcessorConfig config_;
  ImageRegistry registry_;
  ImageRoom one_{1}, room_;
};

}  // namespace ragon::serve
