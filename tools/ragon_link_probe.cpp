// ragon-link-probe: the link check advisor setup runs between two stage boxes (docs/stage-link.md section 6).
//
//   ragon-link-probe serve --listen [ADDR:]PORT --key FILE --peers FILE [--row-bytes 32768] [--cable ADDR]
//       on the box of stage 1: a stand-in last stage on the same link code, until stopped.
//   ragon-link-probe check --to HOST:PORT --key FILE --peers FILE [--steps 400] [--seconds 5] [--json]
//                          [--row-bytes 32768] [--idle SECONDS] [--reconnects N] [--cable ADDR]
//       on the box of stage 0: measures the encrypted link and says good, usable or refused.
//
// --row-bytes is the same on both sides: 32,768 for GLM-5.3-Flash (4 streams of 4,096 BF16), 20,480 for Qwen3.8-Flash-Next
// (4 of 2,560). A goodput chunk is the whole rows in 4 MiB. --idle first sends nothing for so long, for the idle round trip.
// --reconnects ends the connection so often at the end and times the return of the next one; over 10 s is a loss.
// --idle and --seconds are 0 to 900: the link keeps the last 4,096 PING round trips, one each 0.5 s, so 2,048 s in all.
// --cable, on both sides, moves the rows by the direct cable: this box's own address on it (an IPv6 address may name
// its interface, fe80::1%eth0). When that cannot be, the check runs over TLS and says why.
// --key is this box's OpenSSH Ed25519 private key, --peers a file of the other box's ssh-ed25519 lines.
// Exit codes of check: 0 good or usable, 4 refused, 2 no connection (unreachable, key not pinned, other build).
#ifdef _WIN32
#include <windows.h>
#else
#include <signal.h>
#endif

#include <charconv>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "link/check.hpp"
#include "link/link.hpp"
#include "link/standin.hpp"

using namespace ragon::link;

namespace {

constexpr uint32_t kChunkBytes = 4 << 20;
constexpr double kMaxSeconds = 900;

[[noreturn]] void usage() {
  std::fprintf(stderr,
               "usage: ragon-link-probe serve --listen [ADDR:]PORT --key FILE --peers FILE [--row-bytes N] "
               "[--cable ADDR]\n"
               "       ragon-link-probe check --to HOST:PORT --key FILE --peers FILE [--steps N] [--seconds S] "
               "[--idle S] [--reconnects N] [--row-bytes N] [--cable ADDR] [--json]\n"
               "       S: seconds, a number from 0 to %g\n",
               kMaxSeconds);
  std::exit(64);
}

// `s` as a whole number from 0 to `most`. Any other text ends the program: 70000 was taken as port 4464, 5x as 5 steps.
uint32_t whole(const char* flag, const char* what, const std::string& s, uint32_t most) {
  uint32_t n = 0;
  const auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), n);
  if (error == std::errc() && end == s.data() + s.size() && n <= most) return n;
  std::fprintf(stderr, "ragon-link-probe: %s takes %s from 0 to %u, not %s\n", flag, what, most, s.c_str());
  std::exit(64);
}

uint32_t row_bytes(const std::map<std::string, std::string>& a) {
  if (!a.count("--row-bytes")) return 32768;
  const uint32_t n = whole("--row-bytes", "a whole number", a.at("--row-bytes"), LinkConfig{}.fragment_bytes);
  if (n == 0 || n % 4 != 0) usage();  // the stand-in reads a row as F32
  return n;
}

double seconds(const std::map<std::string, std::string>& a, const char* flag, double otherwise) {
  if (!a.count(flag)) return otherwise;
  const std::string& s = a.at(flag);
  char* end = nullptr;
  const double n = std::strtod(s.c_str(), &end);
  if (s.empty() || *end || !(n >= 0 && n <= kMaxSeconds)) usage();  // nan is in no range
  return n;
}

LinkConfig base(const std::map<std::string, std::string>& a, uint32_t stage) {
  if (!a.count("--key") || !a.count("--peers")) usage();
  LinkConfig c;
  c.key = load_own_key(a.at("--key"));
  c.pinned = load_pinned_keys(a.at("--peers"));
  c.me.build = "ragon-link-probe-1";
  c.me.manifest = "probe";
  c.me.row_bytes = row_bytes(a);
  c.me.stage = stage;
  c.me.stages = 2;
  if (a.count("--cable")) c.cable = verbs_card(a.at("--cable"));
  return c;
}

void split_host_port(const char* flag, const std::string& s, std::string* host, uint16_t* port) {
  const size_t colon = s.rfind(':');
  if (colon != std::string::npos) *host = s.substr(0, colon);
  *port = uint16_t(whole(flag, "a port", colon == std::string::npos ? s : s.substr(colon + 1), 65535));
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
  split_host_port("--listen", a.at("--listen"), &c.host, &c.port);
  Stop stop;
  Link link(c);
  standin::Model m;
  m.row_bytes = c.me.row_bytes;
  standin::StageNode stage(m, 1, link, nullptr, standin::Us(0));
  std::printf("serving the stand-in stage 1 on port %u (key %s)\n", link.port(), fingerprint(c.key.pub).c_str());
  std::fflush(stdout);
  stop.wait();
  return 0;
}

nlohmann::json round_trip(const std::vector<double>& ms) {
  return {{"p50_ms", percentile(ms, 0.5)}, {"p99_ms", percentile(ms, 0.99)}, {"n", ms.size()}};
}

int check(const std::map<std::string, std::string>& a) {
  if (!a.count("--to")) usage();
  LinkConfig c = base(a, 0);
  split_host_port("--to", a.at("--to"), &c.host, &c.port);
  CheckConfig cfg;
  if (a.count("--steps")) cfg.steps = int(whole("--steps", "a whole number", a.at("--steps"), INT_MAX));
  cfg.seconds = seconds(a, "--seconds", cfg.seconds);
  cfg.idle_seconds = seconds(a, "--idle", cfg.idle_seconds);
  if (a.count("--reconnects")) cfg.reconnects = int(whole("--reconnects", "a whole number", a.at("--reconnects"), INT_MAX));
  const uint32_t row = c.me.row_bytes;
  cfg.chunk_rows = kChunkBytes / row;
  Link link(c);
  if (!link.wait_up(Ms(10000))) {
    std::printf("link: no connection: %s\n", link.stats().last_failure.c_str());
    return 2;
  }
  for (int i = 0; i < 10000 && link.stats().cable == LinkStats::CableUse::kAgreeing; ++i) {
    std::this_thread::sleep_for(Ms(1));
  }
  CheckResult r = measure(link, row, cfg);
  const LinkStats after = link.stats();
  const bool by_cable = after.cable == LinkStats::CableUse::kInUse;
  Judgement j = judge(r);
  double p50_1 = percentile(r.step1_ms, 0.5), p99_1 = percentile(r.step1_ms, 0.99);
  double p50_4 = percentile(r.step4_ms, 0.5), p99_4 = percentile(r.step4_ms, 0.99);
  double prefill_chunk_s = r.goodput_MBps > 0 ? 1024.0 * row / (r.goodput_MBps * 1e6) : NAN;
  if (a.count("--json")) {
    nlohmann::json out = {
        {"verdict", verdict_name(j.verdict)},
        {"reason", j.reason},
        {"step_1row", {{"p50_ms", p50_1}, {"p99_ms", p99_1}, {"n", r.step1_ms.size()}, {"wire_bytes", r.wire1}}},
        {"step_4rows", {{"p50_ms", p50_4}, {"p99_ms", p99_4}, {"n", r.step4_ms.size()}, {"wire_bytes", r.wire4}}},
        {"ping", round_trip(r.ping_ms)},
        {"ping_load", round_trip(r.ping_load_ms)},
        {"lost", r.lost ? nlohmann::json(r.lost_why) : nlohmann::json()},
        {"goodput_MBps", r.goodput_MBps},
        {"wire_MBps", r.wire_MBps},
        {"prefill_1024_rows_s", prefill_chunk_s},
        {"ms_per_token", {{"decode_p50", p50_1}, {"decode_p99", p99_1}, {"draft4_p50_one_kept", p50_4},
                          {"draft4_p50_all_kept", p50_4 / 4}}},
    };
    if (cfg.idle_seconds > 0) out["ping_idle"] = round_trip(r.ping_idle_ms);
    if (cfg.reconnects > 0) out["reconnect"] = round_trip(r.reconnect_ms);
    if (c.cable) out["cable"] = {{"in_use", by_cable}, {"why", after.cable_why}, {"bytes", after.cable_bytes_sent}};
    std::printf("%s\n", out.dump(2).c_str());
  } else {
    std::printf("step, 1 row  (%u B out): p50 %.2f ms  p99 %.2f ms  (%zu steps)  %llu B on the wire per step\n",
                row + uint32_t(kHeaderBytes), p50_1, p99_1, r.step1_ms.size(), (unsigned long long)r.wire1);
    std::printf("step, 4 rows (%u B out): p50 %.2f ms  p99 %.2f ms  (%zu steps)  %llu B on the wire per step\n",
                4 * row + uint32_t(kHeaderBytes), p50_4, p99_4, r.step4_ms.size(), (unsigned long long)r.wire4);
    const std::pair<const char*, const std::vector<double>*> phases[] = {
        {"idle", &r.ping_idle_ms}, {"in the steps", &r.ping_ms}, {"under load", &r.ping_load_ms}};
    for (const auto& [when, ms] : phases)
      if (!ms->empty())
        std::printf("ping round trip %s: p50 %.2f ms  p99 %.2f ms (%zu)\n", when, percentile(*ms, 0.5), percentile(*ms, 0.99),
                    ms->size());
    if (!r.reconnect_ms.empty())
      std::printf("reconnect: p50 %.2f ms  p99 %.2f ms (%zu)\n", percentile(r.reconnect_ms, 0.5),
                  percentile(r.reconnect_ms, 0.99), r.reconnect_ms.size());
    std::printf("goodput: %.1f MB/s of rows (%.1f MB/s on the wire); a 1,024-row prefill chunk: %.2f s\n",
                r.goodput_MBps, r.wire_MBps, prefill_chunk_s);
    std::printf("per token: decode %.2f ms (p99 %.2f); drafted 4-row step %.2f ms (1 kept) to %.2f ms (4 kept)\n",
                p50_1, p99_1, p50_4, p50_4 / 4);
    if (c.cable) {
      std::printf("direct cable: %s%s\n", by_cable ? "in use, not encrypted" : "not in use: ", after.cable_why.c_str());
    }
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
