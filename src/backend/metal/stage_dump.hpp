// The stage timers' per-request record (RAGON_METAL_TIMERS, see timers.hpp): what each request spent in which
// stage, on the GPU and on the host, and its JSON line. Plain C++ (no Metal), so tests/metal_stage_dump_tests.cpp
// checks the accounting and the line on any host.
//
// A line (v 1), one per finished request:
//   {"v":1,"req":N,"route":R,"slot":S,"prompt":P,"reused":U,"out":G,"steps":K,"spec_steps":k,"spec_tokens":t,
//    "finish":F,"wall_ms":{"tokenise":..,"queue":..,"prefill":..,"decode":..,"total":..},
//    "host_ms":{SPAN:[ms,count],..},
//    "gpu":{"cbs":n,"busy_ms":..,"enc_ms":..,"idle_ms":..,"gaps":[a,b,c,d],"unsampled":u,"tick_ns":..},
//    "stages":[[PHASE,OP,LAYER,ms,encoders],..],
//    "ane":{"channels":c,"ffn":f,"layers":n,"ms":..}}
//   busy_ms  sum over the request's command buffers of GPUEndTime - GPUStartTime
//   enc_ms   sum of the sampled encoders' end - start; above busy_ms when encoders overlap (the GPU starts an
//            encoder before the previous one ends when they share no buffer: 1-3 % of busy_ms on an M5 Pro)
//   idle_ms  the GPU idle before each of the request's command buffers since the one retired before it (any
//            request's), counted when that one ended after the request started and the idle is under 1 s; gaps:
//            those idle times under 10 us, 10-100 us, 100 us-1 ms, over
//   stages   only cells with an encoder; LAYER -1: outside the decoder layers (drafter layers in phase draft);
//            phase session: work between forwards (snapshots, slot copies)
#pragma once

#include <cstdint>
#include <cstdio>
#include <map>
#include <string>

namespace ragon::metal {

enum class Phase : uint8_t { session, prefill, decode, draft, verify, commit, kCount };
enum class Op : uint8_t {
  other, embed, norm, attn, kv_write, gdn, matmul, dequant, x_half, act, ane_io, head, sample, draft_kv, copy, kCount
};
enum class Span : uint8_t {
  start, turn_wait, sample, emit, gpu_wait, ane_wait, spec_draft, spec_verify, spec_accept, kCount
};

inline const char* name(Phase p) {
  static const char* n[] = {"session", "prefill", "decode", "draft", "verify", "commit"};
  return n[int(p)];
}
inline const char* name(Op o) {
  static const char* n[] = {"other", "embed", "norm", "attn", "kv_write", "gdn", "matmul", "dequant",
                            "x_half", "act", "ane_io", "head", "sample", "draft_kv", "copy"};
  return n[int(o)];
}
inline const char* name(Span s) {
  static const char* n[] = {"start", "turn_wait", "sample", "emit", "gpu_wait", "ane_wait", "spec_draft",
                            "spec_verify", "spec_accept"};
  return n[int(s)];
}

// Where an encoder's time goes: one stage of one request.
struct StageKey {
  Phase phase = Phase::session;
  Op op = Op::other;
  int16_t layer = -1;
  long req = 0;
  bool operator==(const StageKey& o) const {
    return phase == o.phase && op == o.op && layer == o.layer && req == o.req;
  }
  bool operator!=(const StageKey& o) const { return !(*this == o); }
};

struct StageAcc {
  struct Cell {
    double s = 0;
    long n = 0;
  };
  std::map<uint32_t, Cell> cells;  // phase << 24 | op << 16 | (layer + 1)
  double host_s[int(Span::kCount)] = {};
  long host_n[int(Span::kCount)] = {};
  long cbs = 0, unsampled = 0, gaps[4] = {0, 0, 0, 0};
  double busy_s = 0, enc_s = 0, idle_s = 0;
  long ane_layers = 0;
  double ane_s = 0;
  double t0 = 0;  // when the request started, on the clock of the command buffers' GPU times (0: unknown)

  static uint32_t cell_key(Phase p, Op o, int layer) {
    return uint32_t(p) << 24 | uint32_t(o) << 16 | uint32_t(uint16_t(layer + 1));
  }
  void stage(Phase p, Op o, int layer, double s) {
    Cell& c = cells[cell_key(p, o, layer)];
    c.s += s;
    ++c.n;
    enc_s += s;
  }
  void host(Span sp, double s) {
    host_s[int(sp)] += s;
    ++host_n[int(sp)];
  }
  // A retired command buffer of this request: GPU start and end, and the end of the buffer retired before it
  // (0: none yet). An idle time that began before the request started, or of 1 s or more, is the server waiting
  // for requests, not a gap of this request.
  void buffer(double start, double end, double prev_end) {
    ++cbs;
    busy_s += end - start;
    if (prev_end <= 0 || prev_end < t0) return;
    const double g = start - prev_end;
    if (g < 0 || g >= 1.0) return;
    idle_s += g;
    ++gaps[g < 1e-5 ? 0 : g < 1e-4 ? 1 : g < 1e-3 ? 2 : 3];
  }
};

// What the server knows of a request (the rest comes from the accumulator).
struct StageRequest {
  long req = 0;
  std::string route, finish;
  int slot = -1, prompt = 0, reused = 0, out = 0, steps = 0;
  long spec_steps = 0, spec_tokens = 0;
  double tokenise_s = 0, queue_s = 0, prefill_s = 0, decode_s = 0, total_s = 0;
  int ane_channels = 0, ffn = 0;
  double tick_ns = 1.0;
};

inline std::string json_str(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\', o += c;
    else if (uint8_t(c) < 0x20) {
      char b[8];
      std::snprintf(b, sizeof b, "\\u%04x", unsigned(uint8_t(c)));
      o += b;
    } else {
      o += c;
    }
  }
  return o + "\"";
}

// The JSON line of one request (no trailing newline). Milliseconds with 4 decimals (0.1 us).
inline std::string stage_line(const StageRequest& r, const StageAcc& a) {
  std::string o;
  char b[256];
  auto ms = [&](double s) {
    std::snprintf(b, sizeof b, "%.4f", s * 1e3);
    return std::string(b);
  };
  std::snprintf(b, sizeof b, "{\"v\":1,\"req\":%ld,\"route\":", r.req);
  o += b;
  o += json_str(r.route);
  std::snprintf(b, sizeof b,
                ",\"slot\":%d,\"prompt\":%d,\"reused\":%d,\"out\":%d,\"steps\":%d,\"spec_steps\":%ld,"
                "\"spec_tokens\":%ld,\"finish\":",
                r.slot, r.prompt, r.reused, r.out, r.steps, r.spec_steps, r.spec_tokens);
  o += b;
  o += json_str(r.finish);
  o += ",\"wall_ms\":{\"tokenise\":" + ms(r.tokenise_s) + ",\"queue\":" + ms(r.queue_s) + ",\"prefill\":" +
       ms(r.prefill_s) + ",\"decode\":" + ms(r.decode_s) + ",\"total\":" + ms(r.total_s) + "}";
  o += ",\"host_ms\":{";
  for (int i = 0; i < int(Span::kCount); ++i) {
    if (i) o += ",";
    std::snprintf(b, sizeof b, "\"%s\":[%s,%ld]", name(Span(i)), ms(a.host_s[i]).c_str(), a.host_n[i]);
    o += b;
  }
  std::snprintf(b, sizeof b, "},\"gpu\":{\"cbs\":%ld,\"busy_ms\":%s,", a.cbs, ms(a.busy_s).c_str());
  o += b;
  std::snprintf(b, sizeof b, "\"enc_ms\":%s,\"idle_ms\":%s,\"gaps\":[%ld,%ld,%ld,%ld],\"unsampled\":%ld,\"tick_ns\":%.6f}",
                ms(a.enc_s).c_str(), ms(a.idle_s).c_str(), a.gaps[0], a.gaps[1], a.gaps[2], a.gaps[3], a.unsampled,
                r.tick_ns);
  o += b;
  o += ",\"stages\":[";
  bool first = true;
  for (const auto& [k, c] : a.cells) {
    const Phase p = Phase(k >> 24);
    const Op op = Op((k >> 16) & 0xFF);
    const int layer = int(k & 0xFFFF) - 1;
    std::snprintf(b, sizeof b, "%s[\"%s\",\"%s\",%d,%s,%ld]", first ? "" : ",", name(p), name(op), layer,
                  ms(c.s).c_str(), c.n);
    o += b;
    first = false;
  }
  std::snprintf(b, sizeof b, "],\"ane\":{\"channels\":%d,\"ffn\":%d,\"layers\":%ld,\"ms\":%s}}", r.ane_channels, r.ffn,
                a.ane_layers, ms(a.ane_s).c_str());
  o += b;
  return o;
}

}  // namespace ragon::metal
