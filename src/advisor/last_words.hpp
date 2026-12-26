// The end of a stage's process that waits for nobody. A write to a pipe that is full and that nobody reads never returns,
// so a message on stderr must not stand before the exit that frees the model.
#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <utility>

namespace ragon::advisor {

// `text` on stderr if that takes no more than a second, then std::_Exit(code): no destructors and no atexit handlers run
// while other threads are inside the GPU runtime or stuck in a write; the kernel frees the process's memory.
[[noreturn]] inline void last_words(std::string text, int code) {
  try {
    const auto said = std::make_shared<std::promise<void>>();
    const auto done = said->get_future();
    std::thread([said, text = std::move(text)] {
      std::fputs(text.c_str(), stderr);
      std::fflush(stderr);
      said->set_value();
    }).detach();
    done.wait_for(std::chrono::seconds(1));
  } catch (...) {  // no thread to be had
  }
  std::_Exit(code);
}

}  // namespace ragon::advisor
