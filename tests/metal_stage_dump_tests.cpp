// Quick check of the stage timers' per-request record and its JSON line: no GPU, no model weights.
#include <cstdio>
#include <string>

#include "backend/metal/stage_dump.hpp"

using namespace ragon::metal;

static int fails = 0;
#define CHECK(c)                                              \
  do {                                                        \
    if (!(c)) {                                               \
      std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); \
      ++fails;                                                \
    }                                                         \
  } while (0)

static bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

// Balanced braces and brackets outside strings, quotes closed: the line is one JSON value.
static bool balanced(const std::string& s) {
  int depth = 0;
  bool in = false;
  for (size_t i = 0; i < s.size(); ++i) {
    const char c = s[i];
    if (in) {
      if (c == '\\') ++i;
      else if (c == '"') in = false;
      continue;
    }
    if (c == '"') in = true;
    else if (c == '{' || c == '[') ++depth;
    else if (c == '}' || c == ']') {
      if (--depth < 0) return false;
    }
  }
  return depth == 0 && !in && s.front() == '{' && s.back() == '}';
}

int main() {
  // idle time between command buffers: the four buckets, nothing before the first, nothing at 1 s or more
  StageAcc a;
  a.buffer(10.0, 10.010, 0);          // first buffer: no previous end
  a.buffer(10.010005, 10.020, 10.010);  // 5 us
  a.buffer(10.020050, 10.030, 10.020);  // 50 us
  a.buffer(10.030500, 10.040, 10.030);  // 500 us
  a.buffer(10.045, 10.050, 10.040);     // 5 ms
  a.buffer(12.0, 12.001, 10.050);       // 1.95 s: waiting for requests, not a gap
  CHECK(a.cbs == 6);
  CHECK(a.gaps[0] == 1 && a.gaps[1] == 1 && a.gaps[2] == 1 && a.gaps[3] == 1);
  CHECK(a.idle_s > 0.005554 && a.idle_s < 0.005556);
  CHECK(a.busy_s > 0.045444 && a.busy_s < 0.045446);  // 10 + 9.995 + 9.95 + 9.5 + 5 + 1 ms
  StageAcc late;  // a request that started at 10.02: the idle after a buffer that ended before it is not its gap
  late.t0 = 10.02;
  late.buffer(10.0201, 10.03, 10.01);
  late.buffer(10.0305, 10.04, 10.03);
  CHECK(late.cbs == 2 && late.gaps[2] == 1 && late.gaps[0] + late.gaps[1] + late.gaps[3] == 0);

  // stages: one cell per (phase, op, layer), summed over its encoders; enc_s sums every encoder
  a.stage(Phase::decode, Op::matmul, 3, 0.002);
  a.stage(Phase::decode, Op::matmul, 3, 0.001);
  a.stage(Phase::decode, Op::attn, 3, 0.0005);
  a.stage(Phase::verify, Op::head, -1, 0.004);
  CHECK(a.cells.size() == 3);
  CHECK(a.cells[StageAcc::cell_key(Phase::decode, Op::matmul, 3)].n == 2);
  CHECK(a.enc_s > 0.00749 && a.enc_s < 0.00751);
  a.host(Span::sample, 0.0001);
  a.host(Span::sample, 0.0002);
  a.ane_layers = 2;
  a.ane_s = 0.012;

  StageRequest r;
  r.req = 7;
  r.route = "chat \"x\"";
  r.slot = 1;
  r.prompt = 2048;
  r.out = 64;
  r.finish = "length";
  r.prefill_s = 1.5;
  r.ane_channels = 3584;
  r.ffn = 17408;
  const std::string line = stage_line(r, a);
  CHECK(balanced(line));
  CHECK(line.find('\n') == std::string::npos);
  CHECK(has(line, "{\"v\":1,\"req\":7,\"route\":\"chat \\\"x\\\"\",\"slot\":1,\"prompt\":2048,"));
  CHECK(has(line, "\"finish\":\"length\""));
  CHECK(has(line, "\"prefill\":1500.0000"));
  CHECK(has(line, "\"sample\":[0.3000,2]"));
  CHECK(has(line, "\"turn_wait\":[0.0000,0]"));
  CHECK(has(line, "\"gaps\":[1,1,1,1]"));
  CHECK(has(line, "[\"decode\",\"matmul\",3,3.0000,2]"));
  CHECK(has(line, "[\"decode\",\"attn\",3,0.5000,1]"));
  CHECK(has(line, "[\"verify\",\"head\",-1,4.0000,1]"));
  CHECK(has(line, "\"ane\":{\"channels\":3584,\"ffn\":17408,\"layers\":2,\"ms\":12.0000}"));
  // every span and op has a name (the tables index by them)
  for (int i = 0; i < int(Span::kCount); ++i) CHECK(has(line, std::string("\"") + name(Span(i)) + "\":["));
  for (int i = 0; i < int(Op::kCount); ++i) CHECK(name(Op(i)) != nullptr && *name(Op(i)));
  for (int i = 0; i < int(Phase::kCount); ++i) CHECK(name(Phase(i)) != nullptr && *name(Phase(i)));

  // a control character in a string is escaped
  StageRequest q;
  q.route = "a\nb";
  CHECK(has(stage_line(q, StageAcc{}), "\"route\":\"a\\u000ab\""));

  if (fails) return 1;
  std::printf("metal stage dump: ok\n");
  return 0;
}
