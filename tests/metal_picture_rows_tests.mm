// ragon-metal-picture-rows-tests: pictures in the Mac's text model (backend/metal/model.hpp) on the made weights of
// made_text_model.hpp: a picture's rows stand where its ids do, every row turns by its three positions, and nothing else
// changes. Needs a Metal device, no model.
//
// The positions are read back from what the model computed: with one embedding in every row, the first layer's queries and
// keys differ by their rotation alone, and the row at position 0 is not turned. For each of the three positions the angle
// that fits best is the position; its distance (relative L2, over that position's frequencies) is at most 0.02, where one
// position further is 0.3 or more.
#include <sys/wait.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "backend/metal/model.hpp"
#include "core/picture_rope.hpp"
#include "made_text_model.hpp"
#include "temp_dir.hpp"

using namespace ragon::metal;
using ragon::PictureSpan;
using ragon::PromptImage;
using Ids = std::vector<uint32_t>;
using Rows = std::vector<uint16_t>;  // BF16, [rows][hidden]
using Position = std::array<int, 3>;
namespace made = made_text_model;

namespace {

constexpr int kContext = 1024, kChunk = 128, kHidden = made::kHidden;
constexpr uint32_t kOne = 65;  // the token of every text row where positions are read back
int checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
  ++checks;
  if (!ok) ++failures;
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  std::fflush(stdout);
}

Ids text(int n, uint32_t seed) {
  std::mt19937 rng(seed);
  Ids v;
  for (int i = 0; i < n; ++i) v.push_back(rng() % 250);
  return v;
}

struct Made {
  std::string dir;
  Queue q;
  Model m;
  const uint16_t* table = nullptr;  // the embedding, [vocab][hidden]
  View rows;                        // one picture's at a time, as the tower's output buffer
  explicit Made(const std::string& d) : dir(d) {
    q.open();
    m.load(q, d, kContext, kChunk, true);
    m.draft_load(d + "/draft");
    m.sparse_head_load(d + "/sparse-head");
    m.slots_init(3, 2);
    Checkpoint* ck = new Checkpoint;  // mapped while the process lives
    ck->open(q, d);
    table = ck->get("model.language_model.embed_tokens.weight").v.host<uint16_t>();
    rows = q.alloc(size_t(64) * kHidden * 2);
  }
  Rows embedding(uint32_t id, int n) const {
    Rows r;
    for (int i = 0; i < n; ++i) r.insert(r.end(), table + size_t(id) * kHidden, table + size_t(id + 1) * kHidden);
    return r;
  }
};

// A prompt with pictures in it, and their rows.
struct Prompt {
  Ids ids;
  std::vector<PromptImage> images;
  std::vector<Rows> rows;
  Prompt& say(const Ids& t) {
    ids.insert(ids.end(), t.begin(), t.end());
    return *this;
  }
  Prompt& say(uint32_t id, int n) { return say(Ids(size_t(n), id)); }
  Prompt& picture(int down, int across, Rows r) {
    PromptImage im;
    im.token = ragon::kImageTokenBase + int(images.size());
    im.grid_h = 2 * down, im.grid_w = 2 * across;
    say(uint32_t(im.token), down * across);
    images.push_back(im);
    rows.push_back(std::move(r));
    return *this;
  }
  int size() const { return int(ids.size()); }
  std::vector<PictureSpan> spans() const {
    return ragon::picture_spans(std::vector<int>(ids.begin(), ids.end()), made::kVocab, images);
  }
};

// The model's view of a prompt: every picture's rows come through one buffer, which the next picture overwrites.
Model::PictureRows provider(Made& md, const Prompt& p) {
  return [&md, &p](const PictureSpan& s) {
    const Rows& r = p.rows[size_t(s.image)];
    std::memset(md.rows.host<uint8_t>(), 0x42, size_t(64) * kHidden * 2);
    std::memcpy(md.rows.host<uint16_t>(), r.data(), r.size() * 2);
    return md.rows;
  };
}

using Taken = std::map<std::string, std::vector<float>>;
// Rows [from, to) of p in the current slot; what the first layer and the embedding held when `taken` is given.
void read(Made& md, const Prompt& p, int from, int to, bool all = false, Taken* taken = nullptr) {
  const Model::PictureRows rows = provider(md, p);
  Model::Dump dump;
  if (taken)
    dump = [&](const std::string& name, View v, std::vector<int64_t> shape) {
      if (name != "embed" && name != "l0.qg" && name != "l0.k") return;
      size_t n = 1;
      for (int64_t d : shape) n *= size_t(d);
      std::vector<float>& to_ = (*taken)[name];
      to_.insert(to_.end(), v.host<float>(), v.host<float>() + n);
    };
  md.m.forward(p.ids.data() + from, to - from, from, all, dump, rows);
}
void start(Made& md, const Prompt& p) {
  md.m.reset();
  md.m.pictures(p.spans());
}
Rows logit_bits(Made& md, int rows = 1) {
  const uint16_t* l = reinterpret_cast<const uint16_t*>(md.m.logits());
  return Rows(l, l + size_t(rows) * made::kVocab * 2);
}
double distance(const Rows& a, const Rows& b) {  // of two logit_bits
  double e = 0, s = 0;
  for (size_t i = 0; i + 1 < a.size(); i += 2) {
    float x, y;
    std::memcpy(&x, &a[i], 4), std::memcpy(&y, &b[i], 4);
    e += double(x - y) * (x - y), s += double(y) * y;
  }
  const double d = std::sqrt(e / s);
  return std::isfinite(d) ? d : INFINITY;
}
std::string number(double v) {
  char b[32];
  std::snprintf(b, sizeof b, "%.6f", v);
  return b;
}

// ---- positions, read back

std::vector<float> plain_key, plain_query;  // the first layer's, of kOne at position 0: a head's first 64 values

bool fit(const float* row, const std::vector<float>& plain, Position& at, double& worst) {
  const int n = made::kTurns;
  bool ok = true;
  for (int axis = 0; axis < 3; ++axis) {
    double best = INFINITY, size = 0;
    for (int i = 0; i < n; ++i)
      if ((i == 30 ? 0 : i == 31 ? 1 : i % 3) == axis) size += plain[i] * plain[i] + plain[i + n] * plain[i + n];
    for (int p = 0; p < kContext; ++p) {
      double e = 0;
      for (int i = 0; i < n; ++i) {
        if ((i == 30 ? 0 : i == 31 ? 1 : i % 3) != axis) continue;
        const double a = p * std::pow(made::kTheta, -double(i) / n), c = std::cos(a), s = std::sin(a);
        const double x = plain[i] * c - plain[i + n] * s - row[i], y = plain[i + n] * c + plain[i] * s - row[i + n];
        e += x * x + y * y;
      }
      if (e < best) best = e, at[size_t(axis)] = p;
    }
    worst = std::max(worst, std::sqrt(best / size));
    ok = ok && std::sqrt(best / size) <= 0.02;
  }
  return ok;
}

// Every row of `got` ([rows][stride]) turned as `want` says.
void turned(const std::vector<float>& got, size_t stride, const std::vector<float>& plain, const std::vector<Position>& want,
            const std::string& what) {
  int same = 0;
  double worst = 0;
  std::string first;
  for (size_t r = 0; r < want.size() && (r + 1) * stride <= got.size(); ++r) {
    Position at{-1, -1, -1};
    fit(got.data() + r * stride, plain, at, worst);
    for (int a = 0; a < 3; ++a) same += at[size_t(a)] == want[r][size_t(a)];
    if (at != want[r] && first.empty())
      first = ", row " + std::to_string(r) + " at " + std::to_string(at[0]) + "," + std::to_string(at[1]) + "," + std::to_string(at[2]);
  }
  check(same == int(3 * want.size()) && worst <= 0.02, what + ": " + std::to_string(same) + " of " + std::to_string(3 * want.size()) +
                                                           " positions, the worst fit " + number(worst) + first);
}

// The cached keys of the first layer, rows [0, n) of slot s, as the model left them.
std::vector<float> keys(Made& md, int s, int n) {
  const Model::Bytes b = md.m.kv_bytes(s, 0, n)[0];
  const uint16_t* v = reinterpret_cast<const uint16_t*>(b.p);
  std::vector<float> out(b.n / 2);
  for (size_t i = 0; i < out.size(); ++i) out[i] = vision_reference::f32(v[i]);
  return out;
}

// [a, b, <vs>, a picture of 2 x 3 rows, <ve>, c, <vs>, one of 4 x 1, <ve>, d], the prompt of vision_input's own test.
const std::vector<Position> kFixture = {{0, 0, 0}, {1, 1, 1}, {2, 2, 2},  {3, 3, 3},  {3, 3, 4},  {3, 3, 5},
                                        {3, 4, 3}, {3, 4, 4}, {3, 4, 5},  {6, 6, 6},  {7, 7, 7},  {8, 8, 8},
                                        {9, 9, 9}, {9, 10, 9}, {9, 11, 9}, {9, 12, 9}, {13, 13, 13}, {14, 14, 14}};
Prompt fixture(const Rows& first, const Rows& second) {
  return Prompt().say(kOne, 3).picture(2, 3, first).say(kOne, 3).picture(4, 1, second).say(kOne, 2);
}

void test_positions(Made& md) {
  Prompt plain;
  plain.say(kOne, 1);
  Taken t;
  start(md, plain);
  read(md, plain, 0, 1, false, &t);
  plain_query.assign(t["l0.qg"].begin(), t["l0.qg"].begin() + 64);
  plain_key.assign(t["l0.k"].begin(), t["l0.k"].begin() + 64);

  const Prompt two = fixture(md.embedding(kOne, 6), md.embedding(kOne, 4));
  for (const std::vector<int>& cuts : {std::vector<int>{18}, std::vector<int>{5, 14, 18}}) {
    Taken got;
    start(md, two);
    int from = 0;
    for (int to : cuts) read(md, two, from, to, false, &got), from = to;
    const std::string how = cuts.size() == 1 ? "18 tokens with two pictures" : "the same read as [0,5), [5,14), [14,18)";
    turned(got["l0.qg"], 6 * 512, plain_query, kFixture, how + ", queries");
    turned(got["l0.k"], 256, plain_key, kFixture, how + ", keys");
    const Rows watched = logit_bits(md);
    start(md, two);
    from = 0;
    for (int to : cuts) read(md, two, from, to), from = to;
    turned(keys(md, 0, 18), 256, plain_key, kFixture, how + ", the cache of a run nobody watches");
    check(logit_bits(md) == watched, how + ": and the same logits");
  }

  // 100 rows in one chunk take the kernels of a long prompt; what follows is the shift of -3 alone.
  Prompt longer = two;
  longer.say(kOne, 82);
  std::vector<Position> want = kFixture;
  for (int i = 18; i < 106; ++i) want.push_back({i - 3, i - 3, i - 3});
  Taken got;
  start(md, longer);
  read(md, longer, 0, 100, false, &got);
  const std::vector<Position> chunk(want.begin(), want.begin() + 100);
  turned(got["l0.qg"], 6 * 512, plain_query, chunk, "100 rows in one chunk, queries");
  turned(got["l0.k"], 256, plain_key, chunk, "100 rows in one chunk, keys");
  md.m.greedy_begin(kOne, {}, 2);  // one written on the GPU, then five as a request of several conversations writes them
  md.m.greedy_step(100);
  md.m.greedy_wait(0);
  for (int p = 101; p < 106; ++p) md.m.forward(&kOne, 1, p, false);
  turned(keys(md, 0, 106), 256, plain_key, want, "and six tokens written after it");
}

void test_scatter(Made& md) {
  const Prompt tagged = fixture(vision_reference::noise(size_t(6) * kHidden, 1, 11), vision_reference::noise(size_t(4) * kHidden, 1, 12));
  const Prompt other = fixture(vision_reference::noise(size_t(6) * kHidden, 1, 13), vision_reference::noise(size_t(4) * kHidden, 1, 14));
  for (const std::vector<int>& cuts : {std::vector<int>{18}, std::vector<int>{5, 14, 18}}) {
    Taken a, b;
    for (const auto& [p, t] : {std::pair{&tagged, &a}, std::pair{&other, &b}}) {
      start(md, *p);
      int from = 0;
      for (int to : cuts) read(md, *p, from, to, false, t), from = to;
    }
    int changed = 0, right = 0;
    for (int r = 0; r < 18; ++r) {
      const float *x = a["embed"].data() + size_t(r) * kHidden, *y = b["embed"].data() + size_t(r) * kHidden;
      const bool first = r >= 3 && r < 9, second = r >= 12 && r < 16;
      changed += std::memcmp(x, y, size_t(kHidden) * 4) != 0;
      const uint16_t* want = first    ? tagged.rows[0].data() + size_t(r - 3) * kHidden
                             : second ? tagged.rows[1].data() + size_t(r - 12) * kHidden
                                      : md.table + size_t(kOne) * kHidden;
      bool same = true;
      for (int i = 0; i < kHidden; ++i) same = same && x[i] == vision_reference::f32(want[i]);
      right += same;
    }
    const std::string how = cuts.size() == 1 ? "one chunk" : "chunks cut inside both pictures";
    check(changed == 10, "other pictures change " + std::to_string(changed) + " of 18 rows, the 10 that are theirs, " + how);
    check(right == 18, std::to_string(right) + " of 18 rows are the picture's own or the text's, " + how);
  }
}

// A picture of one row that holds a token's embedding, at a place that shifts nothing, is that token.
void test_one_row(Made& md) {
  const Ids said = text(100, 21);
  for (const std::vector<int>& cuts : {std::vector<int>{100}, std::vector<int>{20}, std::vector<int>{6, 7, 20}}) {
    Prompt as_text, as_picture;
    as_text.say(said);
    as_picture.say(Ids(said.begin(), said.begin() + 6)).picture(1, 1, md.embedding(said[6], 1)).say(Ids(said.begin() + 7, said.end()));
    Rows got[2];
    for (int k = 0; k < 2; ++k) {
      const Prompt& p = k ? as_picture : as_text;
      start(md, p);
      int from = 0;
      for (int to : cuts) read(md, p, from, to, to - from > 1), from = to;
      got[k] = logit_bits(md, cuts.size() == 3 ? 13 : cuts[0]);
    }
    check(got[0] == got[1], "a picture of one row with a token's embedding gives the token's logits bit for bit, " +
                                std::to_string(cuts.back()) + " rows in " + std::to_string(cuts.size()) + " chunks");
  }
}

// Where the chunks of a prompt end changes its sums as it does without pictures, and no more.
void test_cuts(Made& md) {
  Prompt with, without;
  const Ids a = text(100, 31), b = text(80, 32);
  with.say(a).picture(6, 8, vision_reference::noise(size_t(48) * kHidden, 1, 33)).say(b);
  without.say(a).say(text(48, 34)).say(b);
  const int n = with.size();
  for (const auto& [name, cuts] : std::map<std::string, std::vector<int>>{{"a chunk's border inside it", {128, n}},
                                                                          {"a border on its first row", {100, 148, n}},
                                                                          {"read row by row around its start", {98, 99, 100, 101, 102, n}},
                                                                          {"resumed on its last row", {128, 147, n}}}) {
    double d[2];
    for (int k = 0; k < 2; ++k) {
      const Prompt& p = k ? with : without;
      start(md, p);
      read(md, p, 0, 64), read(md, p, 64, n - 40), read(md, p, n - 40, n);
      const Rows whole = logit_bits(md);
      start(md, p);
      int from = 0;
      for (int to : cuts) {
        for (; to - from > kChunk; from += kChunk) read(md, p, from, from + kChunk);
        read(md, p, from, to), from = to;
      }
      d[k] = distance(logit_bits(md), whole);
    }
    check(d[1] <= 0.02, "a picture with " + name + ": the logits move by " + number(d[1]) + ", text by " + number(d[0]) + " (at most 0.02)");
  }
}

// What ends the process with one line: run as a child, `this program dir refuse N`.
int refuse(Made& md, int which) {
  const Prompt p = fixture(md.embedding(kOne, 6), md.embedding(kOne, 4));
  md.m.reset();
  if (which == 0) md.m.pictures({}), read(md, p, 0, 18);
  md.m.pictures(p.spans());
  if (which == 1) md.m.forward(p.ids.data(), 18, 0, false);
  if (which == 2) md.m.prefill(p.ids.data(), 18);
  if (which == 3) md.m.forward(p.ids.data(), 18, 0, false, nullptr, [&](const PictureSpan&) { return md.q.alloc(5 * kHidden * 2); });
  if (which == 4) read(md, Prompt().say(kOne, 18), 0, 18);
  return 0;
}
void test_refusals(const std::string& self, const std::string& dir) {
  const char* what[] = {"an id that no picture of the prompt holds", "a picture without its rows", "a picture read layer by layer",
                        "a buffer shorter than the picture", "text where the prompt has a picture"};
  for (int i = 0; i < 5; ++i) {
    const int rc = std::system(("'" + self + "' '" + dir + "' refuse " + std::to_string(i) + " > /dev/null 2>&1").c_str());
    check(WIFEXITED(rc) && WEXITSTATUS(rc) == 2, std::string("refused: ") + what[i]);
  }
}

}  // namespace

int main(int argc, char** argv) {
  ::setenv("RAGON_METAL_ANE", "0", 1);  // the Neural Engine's share is measured at the start and differs by run
  if (argc > 3) {
    Made md(argv[1]);
    return refuse(md, std::atoi(argv[3]));
  }
  const std::string dir = make_temp_dir("metal-picture-rows");
  made::write(dir, kContext);
  {
    Made md(dir);
    test_positions(md);
    test_scatter(md);
    test_one_row(md);
    test_cuts(md);
    test_refusals(argv[0], dir);
  }
  std::filesystem::remove_all(dir);
  std::printf("%d checks, %d failures\n", checks, failures);
  return failures ? 1 : 0;
}
