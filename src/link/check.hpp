// The link check advisor setup runs between two stage boxes (docs/stage-link.md section 6): what it measures over
// an encrypted link to a stand-in stage, and the verdict good, usable or refused. tools/ragon_link_probe.cpp is its
// command; tests/link_tests.cpp runs it through a throttled link.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "link/link.hpp"

namespace ragon::link {

struct CheckConfig {
  int steps = 400;              // steps of each size: enough samples for a p99
  double seconds = 5;           // goodput phase
  double idle_seconds = 0;      // before the steps nothing is sent, and the PINGs of that time are the idle round trip
  uint32_t chunk_rows = 128;    // goodput chunk: 4 MiB of 32 KiB rows, short enough for a slow link
  uint32_t chunks_in_flight = 2;
  Ms step_deadline{5000};
  int reconnects = 0;           // connections ended on purpose at the end, to time the dialer's return
  Ms reconnect_deadline{10000};
};

struct CheckResult {
  std::vector<double> step1_ms, step4_ms;  // a one-row step (33 KB out, one TOKEN back) and a four-row drafted step
  std::vector<double> ping_idle_ms, ping_ms, ping_load_ms;  // PING round trips: nothing sent, the steps, goodput
  std::vector<double> reconnect_ms;        // from ending a connection to the next one being up
  uint64_t wire1 = 0, wire4 = 0;           // TCP bytes per step, both directions (0 across a reconnect)
  double goodput_MBps = 0;                 // payload bytes the stage acknowledged per second
  double wire_MBps = 0;
  bool lost = false;
  std::string lost_why;
};

enum class Verdict { kGood, kUsable, kRefused };
struct Judgement {
  Verdict verdict;
  std::string reason;
};

// The thresholds were fixed before the first measurement (spec section 3.4): refused below 5 MB/s, above 80 ms p99
// for a one-row step, or with a step lost; good at 100 MB/s and 2.5 ms p99 for a four-row step; usable otherwise.
Judgement judge(const CheckResult& r);
const char* verdict_name(Verdict v);
double percentile(std::vector<double> v, double q);  // NaN when empty

// Runs the check over a connected link to stage 1 (a stand-in or echo stage that answers TOKEN and ACK).
CheckResult measure(Link& link, uint32_t row_bytes, const CheckConfig& cfg);

}  // namespace ragon::link
