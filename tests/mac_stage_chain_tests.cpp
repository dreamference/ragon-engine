// The three stages of the Mac chain under the advisor's own runtime (pair.hpp): the greedy loop on stage 0 and a stage
// server on each of the others, over encrypted links on loopback, with the layers on the CPU. The answer must be the one
// the stages give when they are called in turn. Host only. `ragon-mac-stage-chain-tests tests/flash_next`.
#include <array>
#include <chrono>
#include <cstdio>
#include <sstream>
#include <thread>

#include "advisor/pair.hpp"
#include "link/link.hpp"
#include "link/secure.hpp"
#include "mac_stage_tiny.hpp"

using namespace mac_stage_tiny;
using namespace ragon::advisor;
using namespace ragon::link;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++failures;
}

OwnKey key(uint8_t n) {
  Ed25519Key seed;
  for (size_t i = 0; i < seed.size(); ++i) seed[i] = uint8_t(n * 41 + i * 7);
  return key_from_seed(seed);
}
LinkConfig config(uint32_t stage, bool listen, const OwnKey& own, const OwnKey& peer, uint16_t port, uint32_t row_bytes) {
  LinkConfig c;
  c.listen = listen, c.host = "127.0.0.1", c.port = port, c.key = own, c.pinned = {peer.pub};
  c.me.build = "mac-chain-test", c.me.manifest = "tiny", c.me.row_bytes = row_bytes, c.me.stage = stage, c.me.stages = 3;
  return c;
}

// Each server on its own thread, stopped before its links go.
struct Served {
  StageServer server;
  std::thread thread;
  Served(StageModel& m, Link& up, Link* down) : server(m, up, 1, nullptr, down), thread([this] { server.run(); }) {}
  ~Served() { server.stop(), thread.join(); }
};

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::runtime_error("usage: ragon-mac-stage-chain-tests tests/flash_next");
    const fixture::Dir d;
    write(d.path, argv[1]);
    const auto prompt = text();
    write_rows(d.path, prompt);
    CpuStage a(d.path, 0), b(d.path, 1), c(d.path, 2);
    const auto want = in_turn(a.model, b.model, c.model, prompt, 6);
    std::vector<uint32_t> tokens;
    for (const Pick& p : want) tokens.push_back(p.token);

    // One stage after the other, from files as it were, gives the same first tokens and digests: for the prompt, and for a
    // shorter one behind it that must start from nothing. A value off by one step on the way gives another digest.
    const std::vector<std::vector<uint32_t>> both{prompt, {prompt.begin(), prompt.begin() + 7}};
    std::stringstream ab, bc;
    one_in_turn(a.model, both, nullptr, &ab), one_in_turn(b.model, both, &ab, &bc);
    const std::string between = bc.str();
    const auto last_of = [&](std::string rows) {
      std::stringstream in(std::move(rows));
      return one_in_turn(c.model, both, &in, nullptr);
    };
    const auto first = last_of(between);
    const Pick shorter = in_turn(a.model, b.model, c.model, both[1], 1)[0];
    check(first.size() == 2 && first[0].digest == want[0].digest && first[0].token == want[0].token && first[0].gap == want[0].gap &&
              first[1].digest == shorter.digest && first[1].digest != first[0].digest,
          "one stage after the other gives the picks of the three together");
    std::string off = between;
    off[(prompt.size() - 1) * a.model.row_bytes()] ^= 1;
    const auto moved = last_of(off);
    check(moved[0].digest != first[0].digest && moved[1].digest == first[1].digest, "one value off by a step between two stages is seen");
    for (const std::string& rows : {between.substr(0, between.size() - 1), between + "x"}) {
      bool refused = false;
      try {
        last_of(rows);
      } catch (const std::runtime_error& e) {
        refused = std::string(e.what()).find("rows") != std::string::npos;
      }
      c.model.close(9);
      check(refused, "rows that do not fit the prompts are refused");
    }
    const std::array starts{a.counts.starts.load(), b.counts.starts.load(), c.counts.starts.load()};

    const OwnKey k0 = key(1), k1 = key(2), k2 = key(3);
    const uint32_t row = a.model.row_bytes();
    Link c_up(config(2, true, k2, k1, 0, row));
    const Served last(c.model, c_up, nullptr);
    Link b_down(config(1, false, k1, k2, c_up.port(), row));
    Link b_up(config(1, true, k1, k0, 0, row));
    const Served middle(b.model, b_up, &b_down);
    Link a_down(config(0, false, k0, k1, b_up.port(), row));
    if (!b_down.wait_up(Ms(5000)) || !a_down.wait_up(Ms(5000))) throw std::runtime_error("the links did not come up");
    Driver driver(a.model, &a_down);
    GenerateConfig g;
    g.max_new = 6;
    for (const char* what : {"the runtime's answer is that of the stages called in turn", "and again in its next conversation"}) {
      const Answer got = driver.generate(prompt, g);
      bool same = got.end == Answer::End::kMaxNew && got.tokens == tokens && got.picks.size() == want.size();
      for (size_t i = 0; same && i < want.size(); ++i) same = got.picks[i].digest == want[i].digest;
      check(same, what + (got.why.empty() ? "" : ": " + got.why));
    }
    // The chain runs without drafts. An OPEN that asks for them is refused by the middle stage, with the code for it and
    // not as a broken prompt: neither receiving stage starts a session, and the next conversation is whole.
    GenerateConfig drafts = g;
    drafts.draft = 3;
    const Answer none = driver.generate(prompt, drafts);
    check(none.end == Answer::End::kFailed && none.code == Code::kUnsupported && none.tokens.empty() &&
              none.why.find("stage 1: open: 3 drafts a step, above the 0") != std::string::npos,
          std::string("drafts are refused: ") + code_name(none.code) + ", " + none.why);
    check(b.counts.starts == starts[1] + 2 && c.counts.starts == starts[2] + 2, "and neither receiving stage started a session for them");
    check(driver.generate(prompt, g).tokens == tokens, "the conversation after them is whole");
    // Asked to, stage 0 waits for the last stage's admission before it computes a row.
    GenerateConfig waits = g;
    waits.confirm_admission = true;
    const Answer admitted = driver.generate(prompt, waits);
    check(admitted.end == Answer::End::kMaxNew && admitted.tokens == tokens, "an admission confirmed by all three stages gives the same answer " + admitted.why);
    // A stage that fails ends the conversation with its reason, and holds nothing afterwards; the next one runs.
    b.counts.fail_in = 1;
    const Answer broken = driver.generate(prompt, g);
    check(broken.end == Answer::End::kFailed && broken.why.find("the GPU stopped") != std::string::npos, "a stage that fails is named: " + broken.why);
    check(driver.generate(prompt, g).tokens == tokens, "and the conversation after it is whole");
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while ((b.counts.drops < b.counts.starts || c.counts.drops < c.counts.starts) && std::chrono::steady_clock::now() < end)
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    check(a.counts.starts == starts[0] + 7 && a.counts.drops == a.counts.starts && b.counts.starts == starts[1] + 6 && b.counts.starts == b.counts.drops && c.counts.starts == c.counts.drops,
          "every stage has dropped every conversation's state");
  } catch (const std::exception& e) {
    check(false, e.what());
  }
  std::printf("%s\n", failures ? "FAIL" : "all ok");
  return failures ? 1 : 0;
}
