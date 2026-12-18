// ragon-link-probe: the link check advisor setup runs between two stage boxes (docs/stage-link.md section 6).
//
//   ragon-link-probe serve --listen [ADDR:]PORT --key FILE --peers FILE
//       on the box of stage 1: a stand-in last stage on the same link code, until stopped.
//   ragon-link-probe check --to HOST:PORT --key FILE --peers FILE [--steps 400] [--seconds 5] [--json]
//       on the box of stage 0: measures the encrypted link and says good, usable or refused.
//
// --key is this box's OpenSSH Ed25519 private key, --peers a file of the other box's ssh-ed25519 lines.
// Exit codes of check: 0 good or usable, 4 refused, 2 no connection (unreachable, key not pinned, other build).
#include <signal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "link/link.hpp"
#include "link/standin.hpp"

using namespace ragon::link;
using Clock = std::chrono::steady_clock;

namespace {

constexpr uint32_t kRowBytes = 32768;  // one GLM-5.3-Flash row: 4 x 4096 BF16
constexpr uint32_t kProbeChunkRows = 128;  // 4 MiB chunks: enough to fill a link, short enough for a slow one
// Verdict thresholds, fixed before the first measurement (docs/stage-link.md section 6, spec section 3.4).
constexpr double kRefuseGoodputMBs = 5.0;
constexpr double kRefuseP99Ms = 80.0;
constexpr double kGoodGoodputMBs = 100.0;
constexpr double kGoodDraftP99Ms = 2.5;

[[noreturn]] void usage() {
  std::fprintf(stderr,
               "usage: ragon-link-probe serve --listen [ADDR:]PORT --key FILE --peers FILE\n"
               "       ragon-link-probe check --to HOST:PORT --key FILE --peers FILE [--steps N] [--seconds S] "
               "[--json]\n");
  std::exit(64);
}

double pct(std::vector<double> v, double q) {
  if (v.empty()) return NAN;
  std::sort(v.begin(), v.end());
  size_t i = size_t(std::ceil(q * double(v.size()))) - 1;
  return v[std::min(i, v.size() - 1)];
}

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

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

int serve(const std::map<std::string, std::string>& a) {
  if (!a.count("--listen")) usage();
  LinkConfig c = base(a, 1);
  c.listen = true;
  split_host_port(a.at("--listen"), &c.host, &c.port);
  sigset_t set;
  sigemptyset(&set);
  sigaddset(&set, SIGINT);
  sigaddset(&set, SIGTERM);
  pthread_sigmask(SIG_BLOCK, &set, nullptr);  // the link's threads inherit it; sigwait below takes the signal
  Link link(c);
  standin::Model m;
  m.row_bytes = kRowBytes;
  standin::StageNode stage(m, 1, link, nullptr, standin::Us(0));
  std::printf("serving the stand-in stage 1 on port %u (key %s)\n", link.port(), fingerprint(c.key.pub).c_str());
  std::fflush(stdout);
  int sig = 0;
  sigwait(&set, &sig);
  return 0;
}

struct Steps {
  std::vector<double> ms;
  uint64_t wire_bytes = 0;
  bool lost = false;
  std::string why;
};

// Waits for the next message of `session`, skipping link events; false when the step is lost.
bool await(Link& link, uint32_t session, Kind want, Message* out, std::string* why) {
  auto t0 = Clock::now();
  Event e;
  while (ms_since(t0) < 5000) {
    if (!link.next(&e, Ms(100))) continue;
    if (e.type == Event::Type::kDown) {
      *why = "link down: " + e.why;
      return false;
    }
    if (e.type == Event::Type::kMessage && e.msg.h.session == session && e.msg.h.kind == want) {
      *out = std::move(e.msg);
      return true;
    }
  }
  *why = "no answer within 5 s";
  return false;
}

Steps steps(Link& link, uint32_t session, uint32_t rows, int n) {
  Steps s;
  uint32_t epoch = link.epoch();
  Header h;
  h.kind = Kind::Open;
  h.session = session;
  link.send(epoch, h, {}, Ms(1000));
  uint64_t pos = 0;
  LinkStats before = link.stats();
  Message m;
  for (int i = 0; i < n && !s.lost; ++i) {
    h.kind = Kind::Rows;
    h.step = pos;
    h.rows = rows;
    h.flags = flag::kFinal | (rows > 1 ? flag::kDraft : 0);
    auto t0 = Clock::now();
    Code c = link.send(epoch, h, std::vector<uint8_t>(size_t(rows) * kRowBytes), Ms(5000));
    if (c != Code::kNone) {
      s.lost = true;
      s.why = code_name(c);
    } else if (!await(link, session, Kind::Token, &m, &s.why)) {
      s.lost = true;
    } else {
      s.ms.push_back(ms_since(t0));
    }
    pos += rows;  // every draft kept: the next step starts after the batch
  }
  LinkStats after = link.stats();
  // The kernel's counters belong to one connection: across a reconnect there is no per-step figure.
  uint64_t b0 = before.tcp_bytes_sent + before.tcp_bytes_received, b1 = after.tcp_bytes_sent + after.tcp_bytes_received;
  if (!s.ms.empty() && after.epoch == before.epoch && b1 >= b0) s.wire_bytes = (b1 - b0) / s.ms.size();
  h.kind = Kind::Close;
  h.rows = 0;
  h.flags = 0;
  link.send(epoch, h, {}, Ms(1000));
  return s;
}

int check(const std::map<std::string, std::string>& a) {
  if (!a.count("--to")) usage();
  LinkConfig c = base(a, 0);
  split_host_port(a.at("--to"), &c.host, &c.port);
  int n = a.count("--steps") ? std::stoi(a.at("--steps")) : 400;
  double seconds = a.count("--seconds") ? std::stod(a.at("--seconds")) : 5.0;
  bool json = a.count("--json") != 0;
  Link link(c);
  if (!link.wait_up(Ms(10000))) {
    std::printf("link: no connection: %s\n", link.stats().last_failure.c_str());
    return 2;
  }
  Steps one = steps(link, 1, 1, n);
  Steps four = one.lost ? Steps{} : steps(link, 2, 4, n);
  // PINGs answered during the step phases: an idle link's round trip (during the goodput phase they queue behind rows).
  std::vector<double> ping = link.stats().ping_rtt_ms;
  // Goodput: 4 MiB chunks back to back for `seconds`, each answered by an ACK when stage 1 has it.
  uint32_t epoch = link.epoch();
  Header h;
  h.kind = Kind::Open;
  h.session = 3;
  link.send(epoch, h, {}, Ms(1000));
  uint64_t sent = 0, acked = 0, pos = 0;
  std::string why;
  bool lost = one.lost || four.lost;
  auto t0 = Clock::now();
  LinkStats before = link.stats();
  Message m;
  while (!lost && ms_since(t0) < seconds * 1000) {
    h.kind = Kind::Rows;
    h.step = pos;
    h.rows = kProbeChunkRows;
    h.flags = 0;
    Code code = link.send(epoch, h, std::vector<uint8_t>(size_t(kProbeChunkRows) * kRowBytes), Ms(200));
    if (code == Code::kNone) {
      ++sent;
      pos += kProbeChunkRows;
      continue;
    }
    if (code != Code::kWindowFull) {
      lost = true;
      why = code_name(code);
    } else if (await(link, 3, Kind::Ack, &m, &why)) {
      ++acked;
    } else {
      lost = true;
    }
  }
  while (!lost && acked < sent) {
    if (await(link, 3, Kind::Ack, &m, &why)) {
      ++acked;
    } else {
      lost = true;
    }
  }
  double elapsed_s = ms_since(t0) / 1000;
  LinkStats after = link.stats();
  double goodput = double(acked) * kProbeChunkRows * kRowBytes / elapsed_s / 1e6;
  double wire = after.epoch == before.epoch && after.tcp_bytes_sent >= before.tcp_bytes_sent
                    ? double(after.tcp_bytes_sent - before.tcp_bytes_sent) / elapsed_s / 1e6
                    : 0;

  double p50_1 = pct(one.ms, 0.5), p99_1 = pct(one.ms, 0.99), p50_4 = pct(four.ms, 0.5), p99_4 = pct(four.ms, 0.99);
  std::string verdict, reason;
  if (lost) {
    verdict = "refused";
    reason = "a step was lost: " + (one.lost ? one.why : four.lost ? four.why : why);
  } else if (goodput < kRefuseGoodputMBs) {
    verdict = "refused";
    reason = "goodput below 5 MB/s";
  } else if (p99_1 > kRefuseP99Ms) {
    verdict = "refused";
    reason = "the 33 KB step's p99 is above 80 ms";
  } else if (goodput >= kGoodGoodputMBs && p99_4 <= kGoodDraftP99Ms) {
    verdict = "good";
    reason = "wired-class link";
  } else {
    verdict = "usable";
    reason = goodput < kGoodGoodputMBs ? "goodput below 100 MB/s" : "the 131 KB step's p99 is above 2.5 ms";
  }
  double prefill_chunk_s = goodput > 0 ? 1024.0 * kRowBytes / (goodput * 1e6) : NAN;
  if (json) {
    nlohmann::json j = {
        {"verdict", verdict},
        {"reason", reason},
        {"steps", n},
        {"step_1row", {{"p50_ms", p50_1}, {"p99_ms", p99_1}, {"wire_bytes", one.wire_bytes}}},
        {"step_4rows", {{"p50_ms", p50_4}, {"p99_ms", p99_4}, {"wire_bytes", four.wire_bytes}}},
        {"ping", {{"p50_ms", pct(ping, 0.5)}, {"p99_ms", pct(ping, 0.99)}, {"n", ping.size()}}},
        {"goodput_MBps", goodput},
        {"wire_MBps", wire},
        {"prefill_1024_rows_s", prefill_chunk_s},
        {"ms_per_token", {{"decode_p50", p50_1}, {"decode_p99", p99_1}, {"draft4_p50_one_kept", p50_4},
                          {"draft4_p50_all_kept", p50_4 / 4}}},
    };
    std::printf("%s\n", j.dump(2).c_str());
  } else {
    std::printf("step, 1 row  (%u B out): p50 %.2f ms  p99 %.2f ms  %llu B on the wire per step\n",
                kRowBytes + uint32_t(kHeaderBytes), p50_1, p99_1, (unsigned long long)one.wire_bytes);
    std::printf("step, 4 rows (%u B out): p50 %.2f ms  p99 %.2f ms  %llu B on the wire per step\n",
                4 * kRowBytes + uint32_t(kHeaderBytes), p50_4, p99_4, (unsigned long long)four.wire_bytes);
    std::printf("ping round trip: p50 %.2f ms  p99 %.2f ms (%zu)\n", pct(ping, 0.5), pct(ping, 0.99), ping.size());
    std::printf("goodput: %.1f MB/s of rows (%.1f MB/s on the wire); a 1,024-row prefill chunk: %.2f s\n", goodput,
                wire, prefill_chunk_s);
    std::printf("per token: decode %.2f ms (p99 %.2f); drafted 4-row step %.2f ms (1 kept) to %.2f ms (4 kept)\n",
                p50_1, p99_1, p50_4, p50_4 / 4);
    std::printf("link: %s (%s)\n", verdict.c_str(), reason.c_str());
  }
  return verdict == "refused" ? 4 : 0;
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
