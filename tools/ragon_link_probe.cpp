// ragon-link-probe: the link check advisor setup runs between two stage boxes (docs/stage-link.md section 6).
//
//   ragon-link-probe serve --listen [ADDR:]PORT --key FILE --peers FILE
//       on the box of stage 1: a stand-in last stage on the same link code, until stopped.
//   ragon-link-probe check --to HOST:PORT --key FILE --peers FILE [--steps 400] [--seconds 5] [--json]
//       on the box of stage 0: measures the encrypted link and says good, usable or refused.
//
// --key is this box's OpenSSH Ed25519 private key, --peers a file of the other box's ssh-ed25519 lines.
// Exit codes of check: 0 good or usable, 4 refused, 2 no connection (unreachable, key not pinned, other build).
#ifdef _WIN32
#include <windows.h>
#else
#include <signal.h>
#endif

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "link/check.hpp"
#include "link/link.hpp"
#include "link/standin.hpp"

using namespace ragon::link;

namespace {

constexpr uint32_t kRowBytes = 32768;  // one GLM-5.3-Flash row: 4 x 4096 BF16

[[noreturn]] void usage() {
  std::fprintf(stderr,
               "usage: ragon-link-probe serve --listen [ADDR:]PORT --key FILE --peers FILE\n"
               "       ragon-link-probe check --to HOST:PORT --key FILE --peers FILE [--steps N] [--seconds S] "
               "[--json]\n");
  std::exit(64);
}

LinkConfig base(const std::map<std::string, std::string>& a, uint32_t stage) {
  if (!a.count("--key") || !a.count("--peers")) usage();
  LinkConfig c;
  c.key = load_own_key(a.at("--key"));
  c.pinned = load_pinned_keys(a.at("--peers"));
  c.me.build = "ragon-link-probe-1";
  c.me.manifest = "probe";
  c.me.row_bytes = kRowBytes;
  c.me.stage = stage;
  c.me.stages = 2;
  return c;
}

void split_host_port(const std::string& s, std::string* host, uint16_t* port) {
  size_t colon = s.rfind(':');
  if (colon == std::string::npos) {
    *port = uint16_t(std::stoi(s));
    return;
  }
  *host = s.substr(0, colon);
  *port = uint16_t(std::stoi(s.substr(colon + 1)));
}

// Waits for Ctrl-C or a stop. Made before the link: on POSIX its threads inherit the blocked signals.
class Stop {
 public:
#ifdef _WIN32
  Stop() {
    event() = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!event() || !SetConsoleCtrlHandler([](DWORD) -> BOOL { return SetEvent(event()); }, TRUE))
      throw std::runtime_error("cannot wait for a stop");
  }
  void wait() { WaitForSingleObject(event(), INFINITE); }

 private:
  static HANDLE& event() {
    static HANDLE handle = nullptr;
    return handle;
  }
#else
  Stop() {
    sigemptyset(&set_);
    sigaddset(&set_, SIGINT);
    sigaddset(&set_, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &set_, nullptr);
  }
  void wait() {
    int sig = 0;
    sigwait(&set_, &sig);
  }

 private:
  sigset_t set_;
#endif
};

int serve(const std::map<std::string, std::string>& a) {
  if (!a.count("--listen")) usage();
  LinkConfig c = base(a, 1);
  c.listen = true;
  split_host_port(a.at("--listen"), &c.host, &c.port);
  Stop stop;
  Link link(c);
  standin::Model m;
  m.row_bytes = kRowBytes;
  standin::StageNode stage(m, 1, link, nullptr, standin::Us(0));
  std::printf("serving the stand-in stage 1 on port %u (key %s)\n", link.port(), fingerprint(c.key.pub).c_str());
  std::fflush(stdout);
  stop.wait();
  return 0;
}

nlohmann::json spread(const std::vector<double>& ms) {
  return {{"p50_ms", percentile(ms, 0.5)}, {"p99_ms", percentile(ms, 0.99)}, {"n", ms.size()}};
}

int check(const std::map<std::string, std::string>& a) {
  if (!a.count("--to")) usage();
  LinkConfig c = base(a, 0);
  split_host_port(a.at("--to"), &c.host, &c.port);
  CheckConfig cfg;
  if (a.count("--steps")) cfg.steps = std::stoi(a.at("--steps"));
  if (a.count("--seconds")) cfg.seconds = std::stod(a.at("--seconds"));
  Link link(c);
  if (!link.wait_up(Ms(10000))) {
    std::printf("link: no connection: %s\n", link.stats().last_failure.c_str());
    return 2;
  }
  CheckResult r = measure(link, kRowBytes, cfg);
  Judgement j = judge(r);
  double p50_1 = percentile(r.step1_ms, 0.5), p99_1 = percentile(r.step1_ms, 0.99);
  double p50_4 = percentile(r.step4_ms, 0.5), p99_4 = percentile(r.step4_ms, 0.99);
  double prefill_chunk_s = r.goodput_MBps > 0 ? 1024.0 * kRowBytes / (r.goodput_MBps * 1e6) : NAN;
  if (a.count("--json")) {
    nlohmann::json out = {
        {"verdict", verdict_name(j.verdict)},
        {"reason", j.reason},
        {"step_1row", {{"p50_ms", p50_1}, {"p99_ms", p99_1}, {"n", r.step1_ms.size()}, {"wire_bytes", r.wire1}}},
        {"step_4rows", {{"p50_ms", p50_4}, {"p99_ms", p99_4}, {"n", r.step4_ms.size()}, {"wire_bytes", r.wire4}}},
        {"ping", spread(r.ping_ms)},
        {"ping_idle", spread(r.ping_idle_ms)},
        {"ping_loaded", spread(r.ping_loaded_ms)},
        {"reconnect", spread(r.reconnect_ms)},
        {"lost", r.lost ? nlohmann::json(r.lost_why) : nlohmann::json()},
        {"goodput_MBps", r.goodput_MBps},
        {"wire_MBps", r.wire_MBps},
        {"prefill_1024_rows_s", prefill_chunk_s},
        {"ms_per_token", {{"decode_p50", p50_1}, {"decode_p99", p99_1}, {"draft4_p50_one_kept", p50_4},
                          {"draft4_p50_all_kept", p50_4 / 4}}},
    };
    std::printf("%s\n", out.dump(2).c_str());
  } else {
    std::printf("step, 1 row  (%u B out): p50 %.2f ms  p99 %.2f ms  (%zu steps)  %llu B on the wire per step\n",
                kRowBytes + uint32_t(kHeaderBytes), p50_1, p99_1, r.step1_ms.size(), (unsigned long long)r.wire1);
    std::printf("step, 4 rows (%u B out): p50 %.2f ms  p99 %.2f ms  (%zu steps)  %llu B on the wire per step\n",
                4 * kRowBytes + uint32_t(kHeaderBytes), p50_4, p99_4, r.step4_ms.size(), (unsigned long long)r.wire4);
    const std::pair<const char*, const std::vector<double>*> times[]{{"ping round trip, idle", &r.ping_idle_ms},
                                                                     {"ping round trip, steps", &r.ping_ms},
                                                                     {"ping round trip, loaded", &r.ping_loaded_ms},
                                                                     {"reconnect", &r.reconnect_ms}};
    for (const auto& [name, ms] : times) {
      std::printf("%s: p50 %.2f ms  p99 %.2f ms (%zu)\n", name, percentile(*ms, 0.5), percentile(*ms, 0.99),
                  ms->size());
    }
    std::printf("goodput: %.1f MB/s of rows (%.1f MB/s on the wire); a 1,024-row prefill chunk: %.2f s\n",
                r.goodput_MBps, r.wire_MBps, prefill_chunk_s);
    std::printf("per token: decode %.2f ms (p99 %.2f); drafted 4-row step %.2f ms (1 kept) to %.2f ms (4 kept)\n",
                p50_1, p99_1, p50_4, p50_4 / 4);
    std::printf("link: %s (%s)\n", verdict_name(j.verdict), j.reason.c_str());
  }
  return j.verdict == Verdict::kRefused ? 4 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) usage();
  std::map<std::string, std::string> a;
  for (int i = 2; i < argc; ++i) {
    std::string k = argv[i];
    if (k == "--json") {
      a[k] = "1";
    } else if (i + 1 < argc) {
      a[k] = argv[++i];
    } else {
      usage();
    }
  }
  try {
    std::string cmd = argv[1];
    if (cmd == "serve") return serve(a);
    if (cmd == "check") return check(a);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ragon-link-probe: %s\n", e.what());
    return 2;
  }
  usage();
}
