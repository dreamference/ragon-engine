// Where a stand-in model loads, so that a test can tell a refusal before the load from one after it, and can look at a
// program while it loads: the first call writes the file RAGON_STANDIN_LOADED, then waits for the file RAGON_STANDIN_GO if
// that is named.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

inline void load_gate() {
  static std::atomic<bool> told{false};
  const char* const loaded = std::getenv("RAGON_STANDIN_LOADED");
  if (!loaded || told.exchange(true)) return;
  if (std::FILE* f = std::fopen(loaded, "w")) std::fclose(f);
  for (const char* const go = std::getenv("RAGON_STANDIN_GO"); go;) {
    if (std::FILE* f = std::fopen(go, "r")) return void(std::fclose(f));
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
}
