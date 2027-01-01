// ragon-link-cable-bench: what the stage link itself carries, over TLS or over the direct cable (docs/stage-link.md
// section 8), and the processor time it takes at each end. Unlike ragon-link-probe's stage, the far end here computes
// nothing: it answers ROWS with ACK, or with one pick when they are FINAL.
//
//   ragon-link-cable-bench serve LISTEN_ADDR PORT KEY PEERS [CABLE_ADDR]   until SIGTERM, then one JSON line
//   ragon-link-cable-bench check HOST PORT KEY PEERS [CABLE_ADDR]          one JSON line; runs/5453_pair.sh runs both
#include <signal.h>
#include <sys/resource.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "link/check.hpp"
#include "link/link.hpp"

using namespace ragon::link;

namespace {

double cpu_seconds() {
  rusage u{};
  getrusage(RUSAGE_SELF, &u);
  return double(u.ru_utime.tv_sec + u.ru_stime.tv_sec) + double(u.ru_utime.tv_usec + u.ru_stime.tv_usec) / 1e6;
}

// Answers until `stop`; returns the cores this process took from the first to the last message of 4 MiB or more.
double echo(Link& link, const std::atomic<bool>& stop) {
  using Clock = std::chrono::steady_clock;
  Event e;
  Clock::time_point first{}, last{};
  double first_cpu = 0, last_cpu = 0;
  while (!stop) {
    if (!link.next(&e, Ms(50)) || e.type != Event::Type::kMessage || e.msg.h.kind != Kind::Rows) continue;
    if (e.msg.payload.size() >= 4 << 20) {
      last = Clock::now();
      last_cpu = cpu_seconds();
      if (first == Clock::time_point{}) first = last, first_cpu = last_cpu;
    }
    Header h;
    h.session = e.msg.h.session;
    h.step = e.msg.h.step + e.msg.h.rows;
    const bool final = e.msg.h.flags & flag::kFinal;
    h.kind = final ? Kind::Token : Kind::Ack;
    h.rows = final;
    link.send(e.epoch, h, final ? encode_picks({Pick{}}) : std::vector<uint8_t>{}, Ms(1000));
  }
  return last > first ? (last_cpu - first_cpu) / std::chrono::duration<double>(last - first).count() : 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 6 || argc > 7) return std::fprintf(stderr, "usage: see bench/link_cable_bench.cpp\n"), 64;
  const bool serves = std::string(argv[1]) == "serve";
  sigset_t ends;
  sigemptyset(&ends);
  sigaddset(&ends, SIGTERM);
  sigaddset(&ends, SIGINT);
  if (serves) pthread_sigmask(SIG_BLOCK, &ends, nullptr);
  try {
    const auto made = [&](uint32_t row_bytes, int port) {
      LinkConfig c;
      c.listen = serves;
      c.host = argv[2];
      c.port = uint16_t(std::atoi(argv[3]) + port);
      c.key = load_own_key(argv[4]);
      c.pinned = load_pinned_keys(argv[5]);
      if (argc == 7) c.cable = verbs_card(argv[6]);
      c.me = {"link-cable-bench", "none", row_bytes, serves, 2};
      return std::make_unique<Link>(c);
    };
    // A link has one size of row: 4 KiB for the smallest step, and GLM-5.3-Flash's 32 KiB.
    const std::unique_ptr<Link> small = made(4096, 0), large = made(32768, 1);
    if (serves) {
      std::atomic<bool> stop{false};
      double cores = 0;
      std::thread one([&] { echo(*small, stop); }), two([&] { cores = echo(*large, stop); });
      int sig = 0;
      std::printf("ready\n");
      std::fflush(stdout);
      sigwait(&ends, &sig);
      stop = true;
      one.join();
      two.join();
      std::printf("%s\n", nlohmann::json{{"far_cores", cores}}.dump().c_str());
      return 0;
    }
    for (Link* link : {small.get(), large.get()}) {
      if (!link->wait_up(Ms(10000))) return std::printf("no connection: %s\n", link->stats().last_failure.c_str()), 2;
      for (int i = 0; i < 10000 && link->stats().cable == LinkStats::CableUse::kAgreeing; ++i)
        std::this_thread::sleep_for(Ms(1));
    }
    nlohmann::json out;
    const auto run = [&](Link& link, uint32_t row_bytes, int steps, double seconds) {
      CheckConfig cfg;
      cfg.steps = steps;
      cfg.seconds = seconds;
      cfg.chunks_in_flight = 8;  // of 4 MiB
      CheckResult r = measure(link, row_bytes, cfg);
      if (r.lost) throw std::runtime_error("lost: " + r.lost_why);
      return r;
    };
    const auto step = [&](const char* name, const std::vector<double>& ms) {
      out[name] = {{"p50_us", percentile(ms, 0.5) * 1000}, {"p99_us", percentile(ms, 0.99) * 1000}};
    };
    step("step_4KiB", run(*small, 4096, 2000, 0).step1_ms);
    const CheckResult steps = run(*large, 32768, 2000, 0);
    step("step_32KiB", steps.step1_ms);
    step("step_128KiB", steps.step4_ms);
    const double near = cpu_seconds();
    const double seconds = 2, GB_s = run(*large, 32768, 0, seconds).goodput_MBps / 1000;
    const LinkStats s = large->stats();
    out["goodput_Gbit_s"] = GB_s * 8;
    out["near_cores"] = (cpu_seconds() - near) / seconds;
    out["by_cable"] = s.cable == LinkStats::CableUse::kInUse;
    out["cable_why"] = s.cable_why;
    out["cable_bytes"] = s.cable_bytes_sent;
    out["tcp_bytes"] = s.tcp_bytes_sent;
    std::printf("%s\n", out.dump().c_str());
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ragon-link-cable-bench: %s\n", e.what());
    return 2;
  }
}
