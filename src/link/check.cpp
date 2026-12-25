#include "link/check.hpp"

#include <algorithm>
#include <cmath>
#include <thread>

namespace ragon::link {
namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// The next message of `session` of kind `want`, skipping everything else; false when the step is lost.
bool await(Link& link, uint32_t session, Kind want, Ms deadline, std::string* why) {
  auto t0 = Clock::now();
  Event e;
  while (ms_since(t0) < double(deadline.count())) {
    if (!link.next(&e, Ms(50))) continue;
    if (e.type == Event::Type::kDown) {
      *why = "link down: " + e.why;
      return false;
    }
    if (e.type == Event::Type::kMessage && e.msg.h.session == session && e.msg.h.kind == want) return true;
  }
  *why = "no answer within " + std::to_string(deadline.count()) + " ms";
  return false;
}

// The PING round trips since `seen` of them were recorded (stats() keeps the last 4,096, far more than a check makes).
std::vector<double> pings_since(const Link& link, size_t* seen) {
  auto all = link.stats().ping_rtt_ms;
  const size_t from = std::min(*seen, all.size());
  *seen = all.size();
  all.erase(all.begin(), all.begin() + std::ptrdiff_t(from));
  return all;
}

// Ends the connection and waits for the dialer's next one.
void reconnects(Link& link, const CheckConfig& cfg, CheckResult* r) {
  for (int i = 0; i < cfg.reconnects && !r->lost; ++i) {
    const uint64_t before = link.stats().connections;
    const auto t0 = Clock::now();
    link.abort_epoch(link.epoch());
    while (link.stats().connections == before && ms_since(t0) < double(cfg.reconnect_deadline.count())) {
      std::this_thread::sleep_for(Ms(1));
    }
    if (link.stats().connections == before) {
      r->lost = true;
      r->lost_why = "no reconnect within " + std::to_string(cfg.reconnect_deadline.count()) + " ms";
    } else {
      r->reconnect_ms.push_back(ms_since(t0));
    }
  }
}

uint64_t wire_total(const LinkStats& s) { return s.tcp_bytes_sent + s.tcp_bytes_received; }

void steps(Link& link, uint32_t row_bytes, uint32_t rows, const CheckConfig& cfg,
           std::vector<double>* ms, uint64_t* wire, CheckResult* r) {
  uint32_t epoch = link.epoch();
  Header h;
  h.kind = Kind::Open;
  uint32_t session = 0;
  if (Code c = link.open(epoch, h, {}, &session); c != Code::kNone) {
    r->lost = true;
    r->lost_why = code_name(c);
    return;
  }
  h.session = session;
  LinkStats before = link.stats();
  uint64_t pos = 0;
  for (int i = 0; i < cfg.steps && !r->lost; ++i) {
    h.kind = Kind::Rows;
    h.step = pos;
    h.rows = rows;
    h.flags = flag::kFinal | (rows > 1 ? flag::kDraft : 0);
    auto t0 = Clock::now();
    Code c = link.send(epoch, h, std::vector<uint8_t>(size_t(rows) * row_bytes), cfg.step_deadline);
    if (c != Code::kNone) {
      r->lost = true;
      r->lost_why = code_name(c);
    } else if (!await(link, session, Kind::Token, cfg.step_deadline, &r->lost_why)) {
      r->lost = true;
    } else {
      ms->push_back(ms_since(t0));
    }
    pos += rows;  // every draft kept: the next step starts after the batch
  }
  LinkStats after = link.stats();
  // The kernel's counters belong to one connection: across a reconnect there is no per-step figure.
  if (!ms->empty() && after.epoch == before.epoch && wire_total(after) >= wire_total(before)) {
    *wire = (wire_total(after) - wire_total(before)) / ms->size();
  }
  h.kind = Kind::Close;
  h.rows = 0;
  h.flags = 0;
  link.send(epoch, h, {}, Ms(1000));
}

}  // namespace

const char* verdict_name(Verdict v) {
  switch (v) {
    case Verdict::kGood: return "good";
    case Verdict::kUsable: return "usable";
    case Verdict::kRefused: return "refused";
  }
  return "?";
}

double percentile(std::vector<double> v, double q) {
  if (v.empty()) return NAN;
  std::sort(v.begin(), v.end());
  size_t i = size_t(std::ceil(q * double(v.size())));
  return v[std::min(i == 0 ? 0 : i - 1, v.size() - 1)];
}

Judgement judge(const CheckResult& r) {
  constexpr double kRefuseGoodputMBs = 5.0, kRefuseP99Ms = 80.0, kGoodGoodputMBs = 100.0, kGoodDraftP99Ms = 2.5;
  if (r.lost) return {Verdict::kRefused, "a step was lost: " + r.lost_why};
  if (r.goodput_MBps < kRefuseGoodputMBs) return {Verdict::kRefused, "goodput below 5 MB/s"};
  if (!(percentile(r.step1_ms, 0.99) <= kRefuseP99Ms)) return {Verdict::kRefused, "the 33 KB step's p99 is above 80 ms"};
  if (r.goodput_MBps < kGoodGoodputMBs) return {Verdict::kUsable, "goodput below 100 MB/s"};
  if (!(percentile(r.step4_ms, 0.99) <= kGoodDraftP99Ms)) {
    return {Verdict::kUsable, "the 131 KB step's p99 is above 2.5 ms"};
  }
  return {Verdict::kGood, "wired-class link"};
}

CheckResult measure(Link& link, uint32_t row_bytes, const CheckConfig& cfg) {
  CheckResult r;
  size_t seen = link.stats().ping_rtt_ms.size();
  std::this_thread::sleep_for(cfg.idle);
  r.ping_idle_ms = pings_since(link, &seen);
  steps(link, row_bytes, 1, cfg, &r.step1_ms, &r.wire1, &r);
  if (!r.lost) steps(link, row_bytes, 4, cfg, &r.step4_ms, &r.wire4, &r);
  r.ping_ms = pings_since(link, &seen);
  if (r.lost) return r;
  // Goodput: chunks sent back to back, at most chunks_in_flight unanswered, for `seconds`; each is ACKed by stage 1.
  uint32_t epoch = link.epoch();
  Header h;
  h.kind = Kind::Open;
  uint32_t session = 0;
  if (Code c = link.open(epoch, h, {}, &session); c != Code::kNone) {
    r.lost = true;
    r.lost_why = code_name(c);
    return r;
  }
  h.session = session;
  uint64_t chunk_bytes = uint64_t(cfg.chunk_rows) * row_bytes, pos = 0, sent = 0, acked = 0;
  Ms chunk_deadline = std::max(cfg.step_deadline, Ms(30000));
  auto t0 = Clock::now();
  LinkStats before = link.stats();
  while (!r.lost && (ms_since(t0) < cfg.seconds * 1000 || acked < sent)) {
    if (sent - acked < cfg.chunks_in_flight && ms_since(t0) < cfg.seconds * 1000) {
      h.kind = Kind::Rows;
      h.step = pos;
      h.rows = cfg.chunk_rows;
      Code c = link.send(epoch, h, std::vector<uint8_t>(chunk_bytes), chunk_deadline);
      if (c != Code::kNone) {
        r.lost = true;
        r.lost_why = code_name(c);
      }
      ++sent;
      pos += cfg.chunk_rows;
    } else if (await(link, session, Kind::Ack, chunk_deadline, &r.lost_why)) {
      ++acked;
    } else {
      r.lost = true;
    }
  }
  double elapsed_s = ms_since(t0) / 1000;
  r.ping_loaded_ms = pings_since(link, &seen);
  LinkStats after = link.stats();
  r.goodput_MBps = double(acked * chunk_bytes) / elapsed_s / 1e6;
  if (after.epoch == before.epoch && after.tcp_bytes_sent >= before.tcp_bytes_sent) {
    r.wire_MBps = double(after.tcp_bytes_sent - before.tcp_bytes_sent) / elapsed_s / 1e6;
  }
  h.kind = Kind::Close;
  h.rows = 0;
  link.send(epoch, h, {}, Ms(1000));
  if (!r.lost) reconnects(link, cfg, &r);
  return r;
}

}  // namespace ragon::link
