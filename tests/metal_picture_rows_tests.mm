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
#include <optional>
#include <string>
#include <vector>

#include "backend/metal/model.hpp"
#include "backend/metal/vision.hpp"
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
// Rows [from, cuts.back()) in chunks that end at each of cuts, and after kChunk rows.
void go(Made& md, const Prompt& p, int from, const std::vector<int>& cuts) {
  for (int to : cuts) {
    for (; to - from > kChunk; from += kChunk) read(md, p, from, from + kChunk);
    read(md, p, from, to), from = to;
  }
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
  const size_t before = Queue::wired_bytes;
  start(md, two);
  const size_t took = Queue::wired_bytes - before;
  start(md, two);
  check(took > 0 && took <= 3 * 16384 + size_t(kChunk) * 260 && Queue::wired_bytes == before + took,
        "the first picture takes " + std::to_string(took) + " bytes, the next one none");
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

// The tower's own output buffer, of another queue, is read where it lies: the same bits as its rows copied. What the model
// keeps for pictures is a chunk's turns and row numbers, taken with the first one.
void test_tower(Made& md, const std::string& dir) {
  ragon::VisionConfig c;
  c.depth = 1, c.hidden = 144, c.heads = 2, c.inter = 528, c.out = kHidden;
  std::filesystem::create_directories(dir + "/tower");
  vision_reference::write_tower(dir + "/tower", c);
  VisionTower tower(dir + "/tower", {.max_patches = 256, .config = c});
  const Rows patches = vision_reference::noise(size_t(8 * 12) * size_t(c.patch_dim()), 0.5f, 71);
  const View out = md.q.alloc(size_t(64) * kHidden * 2);
  tower.forward(patches.data(), 8, 12, out);
  const uint16_t* r = out.host<uint16_t>();
  const Prompt p = Prompt().say(text(30, 72)).picture(4, 6, Rows(r, r + size_t(24) * kHidden)).say(text(50, 73));
  start(md, p);
  md.m.forward(p.ids.data(), p.size(), 0, false, nullptr, [&](const PictureSpan&) {
    tower.forward(patches.data(), 8, 12, out);
    return out;
  });
  const Rows got = logit_bits(md);
  start(md, p);
  read(md, p, 0, p.size());
  check(got == logit_bits(md), "the tower's rows, encoded when the chunk asks for them: the logits of the same rows copied");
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
      go(md, p, 0, cuts);
      d[k] = distance(logit_bits(md), whole);
    }
    check(d[1] <= 0.02, "a picture with " + name + ": the logits move by " + number(d[1]) + ", text by " + number(d[0]) + " (at most 0.02)");
  }
}

// ---- what the server does with a slot

// The next n greedy ids after the prompt (the last one is not fed): from logits() on, or from `first`.
Ids written(Made& md, int at, int n, std::optional<uint32_t> first = {}) {
  const float* l = md.m.logits();
  Ids v{first ? *first : uint32_t(std::max_element(l, l + made::kVocab) - l)};
  md.m.greedy_begin(v[0], {}, n);
  for (int i = 0; i + 1 < n; ++i) md.m.greedy_step(at + i);
  if (n > 1) md.m.greedy_wait(n - 2);
  for (int i = 0; i + 1 < n; ++i) v.push_back(md.m.greedy_out(i)[0]);
  return v;
}

// Every row of slot s's first n: its own token's key (found by reading that token alone at position 0), turned as the
// prompt's pictures say. Uses the last slot.
void placed(Made& md, int s, const Prompt& p, const Ids& after, const std::string& what) {
  Ids ids = p.ids;
  ids.insert(ids.end(), after.begin(), after.end());
  const int n = int(ids.size());
  const std::vector<float> got = keys(md, s, n);
  std::vector<int> want;
  ragon::rope_rows(p.spans(), 0, n, want);
  std::map<uint32_t, std::vector<float>> plain;
  md.m.use_slot(2);
  md.m.pictures({});
  int same = 0, rows = 0;
  double worst = 0;
  for (int r = 0; r < n; ++r) {
    const uint32_t id = ids[size_t(r)];
    if (id >= uint32_t(made::kVocab)) continue;
    if (!plain.count(id)) {
      md.m.reset();
      md.m.forward(&id, 1, 0, false);
      const std::vector<float> k = keys(md, 2, 1);
      plain[id].assign(k.begin(), k.begin() + 64);
    }
    Position at{};
    fit(got.data() + size_t(r) * 256, plain[id], at, worst);
    ++rows;
    same += at == Position{want[size_t(r) * 3], want[size_t(r) * 3 + 1], want[size_t(r) * 3 + 2]};
  }
  md.m.use_slot(s);
  check(rows > 0 && same == rows && worst <= 0.02,
        what + ": " + std::to_string(same) + " of " + std::to_string(rows) + " text rows in place, the worst fit " + number(worst));
}

Prompt one_picture() {  // rows 100 .. 147 of 228
  return Prompt().say(text(100, 31)).picture(6, 8, vision_reference::noise(size_t(48) * kHidden, 1, 33)).say(text(80, 32));
}

// Two slots, one moved by -3 and one by nothing, take turns in the middle of their prompts and of their answers.
void test_turns(Made& md) {
  Prompt a = fixture(vision_reference::noise(size_t(6) * kHidden, 1, 11), vision_reference::noise(size_t(4) * kHidden, 1, 12)), b;
  a.say(text(70, 41));
  b.say(text(88, 42));
  const std::vector<int> cuts = {5, 14, 88};
  Rows alone[2];
  Ids said[2];
  for (int k = 0; k < 2; ++k) {
    md.m.use_slot(k);
    start(md, k ? b : a);
    go(md, k ? b : a, 0, cuts);
    alone[k] = logit_bits(md);
    said[k] = written(md, 88, 12);
  }
  for (int k = 0; k < 2; ++k) md.m.use_slot(k), start(md, k ? b : a);
  int from = 0;
  Rows got[2];
  for (int to : cuts) {
    for (int k = 0; k < 2; ++k) {
      md.m.use_slot(k);
      read(md, k ? b : a, from, to);
      got[k] = logit_bits(md);
    }
    from = to;
  }
  check(got[0] == alone[0] && got[1] == alone[1], "two slots that take turns inside a picture: each one's logits as alone, bit for bit");
  Ids out[2] = {{said[0][0]}, {said[1][0]}};
  for (int i = 0; i < 11; ++i)
    for (int k = 0; k < 2; ++k) {
      md.m.use_slot(k);
      md.m.forward(&out[k].back(), 1, 88 + i, false);
      const float* l = md.m.logits();
      out[k].push_back(uint32_t(std::max_element(l, l + made::kVocab) - l));
    }
  check(out[0] == said[0] && out[1] == said[1], "and their answers, a token each in turn, as alone");
  for (int k = 0; k < 2; ++k) {
    out[k].pop_back();
    md.m.use_slot(k);
    placed(md, k, k ? b : a, out[k], k ? "and the text's, moved by nothing" : "the answers written in turns: the one moved by -3");
  }
}

// A state kept in front of a picture, inside it and behind it goes on as if it had never been left: in place, in another
// slot, and after the slot held something else. The same chunks give the same bits.
void test_states(Made& md) {
  const Prompt p = one_picture(), other = Prompt().say(text(90, 51));
  const int n = p.size();
  for (const auto& [cut, where] : std::map<int, std::string>{{90, "in front of the picture"}, {120, "inside it"}, {160, "behind it"}}) {
    const std::vector<int> head = {cut}, rest = {n};
    md.m.use_slot(0);
    start(md, p);
    go(md, p, 0, head);
    md.m.snap_save(0);
    go(md, p, cut, rest);
    const Rows want = logit_bits(md);
    const Ids said = written(md, n, 10);
    md.m.snap_load(0, 0);
    go(md, p, cut, rest);
    check(logit_bits(md) == want && written(md, n, 10) == said, "a state kept " + where + " restored: the same logits and answer");
    md.m.use_slot(1);
    start(md, other);
    go(md, other, 0, {90});
    md.m.pictures(p.spans());
    md.m.copy_kv(0, cut);
    md.m.snap_load(0, 0);
    go(md, p, cut, rest);
    check(logit_bits(md) == want && written(md, n, 10) == said, "  forked into a slot that held text: the same");
    md.m.use_slot(0);
    start(md, p);
    go(md, p, 0, {64});
    md.m.snap_within(cut - 64, 1);  // the chunked recurrence: two forwards
    go(md, p, 64, {n - 40});
    go(md, p, n - 40, rest);
    const Rows within = logit_bits(md);
    start(md, other), go(md, other, 0, {90});  // the slot goes to another conversation in the middle
    start(md, p), go(md, p, 0, {64, cut, n - 40, n});
    check(logit_bits(md) == within, "  kept within a chunk, and the whole prompt again after the slot was taken: the same");
  }
  md.m.use_slot(0);
  start(md, p);
  go(md, p, 0, {96});
  md.m.snap_within(20, 0);  // below 64 rows: one forward that saves its state at the picture's 17th row
  go(md, p, 96, {136, n});
  const Rows want = logit_bits(md);
  start(md, p), go(md, p, 0, {96, 136, n});
  check(logit_bits(md) == want, "a state kept inside a picture within a short chunk leaves the run as it was");
  md.m.snap_load(0, 0);
  go(md, p, 116, {136, n});
  const double d = distance(logit_bits(md), want);
  check(d <= 0.02, "  and goes on from there: the logits move by " + number(d) + " (at most 0.02, another chunk)");
}

// Drafting behind a picture: each token is what the model writes one row at a time after the same tokens, and never a
// picture's. Verify rows take other kernels, whose sums differ, so where two tokens nearly tie either may come: the token's
// logit is at most 0.05 standard deviations of the row below the highest.
void test_drafting(Made& md) {
  const Ids passage = text(40, 81);
  Prompt p = Prompt().say(passage).say(text(60, 31)).picture(6, 8, vision_reference::noise(size_t(48) * kHidden, 1, 33));
  p.say(text(50, 82)).say(Ids(passage.begin(), passage.begin() + 20));
  const int n = p.size(), many = 60;
  const uint32_t first = passage[20];  // the next token of the passage the prompt ends in the middle of
  const auto read_prompt = [&] {
    md.m.use_slot(0);
    start(md, p);
    go(md, p, 0, {128, n});
  };
  read_prompt();
  const Ids plain = written(md, n, many + 16, first);
  const char* names[] = {"drafted", "the lookup's copies first", "handed the right tokens and a wrong one"};
  for (int mode = 0; mode < 3; ++mode) {
    read_prompt();
    Ids history = p.ids, said{first};
    const long looked = md.m.lookup_steps;
    bool words = true;
    int steps = 0, kept = 0;
    while (int(said.size()) < many) {
      uint32_t out[32];
      Ids copy;
      if (mode == 1) copy = Model::lookup(history, said.back());
      if (mode == 2 && std::equal(said.begin(), said.end(), plain.begin())) {
        copy.assign(plain.begin() + long(said.size()), plain.begin() + long(said.size()) + 6);
        copy.push_back((plain[said.size() + 6] + 1) % made::kVocab);
      }
      const int k = md.m.speculate(said.back(), int(history.size()), md.m.draft_block(), {}, out, nullptr, false, copy.empty() ? nullptr : &copy);
      if (k < 1) break;
      history.push_back(said.back());
      history.insert(history.end(), out, out + k - 1);
      for (int i = 0; i < k; ++i) said.push_back(out[i]), words = words && out[i] < uint32_t(made::kVocab);
      ++steps;
      kept = std::max(kept, k);
    }
    const long copies = md.m.lookup_steps - looked;
    placed(md, 0, p, Ids(history.begin() + n, history.end()), std::string(names[mode]) + ": the rows its steps left");
    read_prompt();
    double most = 0;
    for (size_t i = 0; i + 1 < said.size(); ++i) {
      md.m.forward(&said[i], 1, n + int(i), false);
      const float* l = md.m.logits();
      double top = -INFINITY, sum = 0, square = 0;
      for (int v = 0; v < made::kVocab; ++v) top = std::max<double>(top, l[v]), sum += l[v], square += double(l[v]) * l[v];
      const double mean = sum / made::kVocab;
      most = std::max(most, (top - l[said[i + 1]]) / std::sqrt(square / made::kVocab - mean * mean));
    }
    check(words && int(said.size()) >= many && most <= 0.05 && (mode == 0 || copies > 0) && (mode != 2 || kept > 1),
          "  " + std::to_string(said.size()) + " tokens in " + std::to_string(steps) + " steps, at most " + std::to_string(kept) +
              " a step, " + std::to_string(copies) + " from a copy; the furthest from the top by " + number(most) + " (at most 0.05)");
  }

  // The lookup: 9 tokens that stood before two pictures' ids stand again.
  const uint32_t x = uint32_t(ragon::kImageTokenBase), y = x + 1;
  const Ids mark = text(9, 61);
  const auto proposed = [&](const Ids& behind) {
    Ids h = mark;
    h.insert(h.end(), behind.begin(), behind.end());
    h.insert(h.end(), mark.begin(), mark.end() - 1);
    return Model::lookup(h, mark.back());
  };
  check(proposed({x, y, 7, 8}).empty(), "the lookup proposes nothing where a picture comes next");
  check(proposed({7, 8, x, x, y, 9}) == Ids({7, 8}), "and stops in front of one");
  check(proposed({7, 8, 9}).size() >= 3, "text is proposed whole");
}

// A tower for pictures of 4 patches, and a picture of 16 that it refuses.
struct SmallTower {
  ragon::VisionConfig c;
  std::optional<VisionTower> tower;
  Rows patches;
  explicit SmallTower(const std::string& dir) {
    c.depth = 1, c.hidden = 144, c.heads = 2, c.inter = 528, c.out = kHidden;
    std::filesystem::create_directories(dir);
    vision_reference::write_tower(dir, c);
    tower.emplace(dir, VisionTower::Options{.max_patches = 4, .config = c});
    patches = vision_reference::noise(size_t(16) * size_t(c.patch_dim()), 0.5f, 91);
  }
  // Rows [10, 24) of p, the state at row 18 to go into snapshot k; whether the tower refused the picture in them.
  bool refuses(Made& md, const Prompt& p, int k) {
    start(md, p);
    read(md, p, 0, 10);
    md.m.snap_within(8, k);
    try {
      md.m.forward(p.ids.data() + 10, 14, 10, false, nullptr, [&](const PictureSpan&) {
        tower->forward(patches.data(), 4, 4, md.rows);
        return md.rows;
      });
    } catch (const std::runtime_error&) {
      return true;
    }
    return false;
  }
};
Prompt late_picture() { return Prompt().say(text(20, 92)).picture(2, 2, vision_reference::noise(size_t(4) * kHidden, 1, 93)); }

// A short forward that fails leaves no snapshot behind, whatever it held before; the next good one is right.
void test_failed_snapshot(Made& md, const std::string& dir) {
  SmallTower small(dir + "/small-tower");
  const Prompt p = late_picture();
  const auto never = [&] {
    const char* why = md.m.snap_lacks(2, 1);
    return why && std::string(why) == "the snapshot was never taken";
  };
  md.m.use_slot(2);
  start(md, p);
  go(md, p, 0, {10, 18, 24});
  const Rows want = logit_bits(md);
  for (const char* held : {"nothing", "a good state"}) {
    check(small.refuses(md, p, 1), std::string("the tower refuses a picture in a short forward; its snapshot held ") + held);
    check(never(), "  the snapshot was never taken");
    start(md, p);
    read(md, p, 0, 10);
    md.m.snap_within(8, 1);
    read(md, p, 10, 24);
    check(!never(), "  the same forward with the picture's rows takes it");
    md.m.snap_load(2, 1);
    read(md, p, 18, 24);
    check(logit_bits(md) == want, "  restored: the same logits as read in the same pieces");
  }
  md.m.use_slot(0);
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
  if (which == 5) {
    if (!SmallTower(md.dir + "/small-tower").refuses(md, late_picture(), 0)) return 3;
    md.m.snap_load(0, 0);
  }
  return 0;
}
void test_refusals(const std::string& self, const std::string& dir) {
  const char* what[] = {"an id that no picture of the prompt holds", "a picture without its rows", "a picture read layer by layer",
                        "a buffer shorter than the picture", "text where the prompt has a picture",
                        "a snapshot whose forward failed"};
  for (int i = 0; i < 6; ++i) {
    const int rc = std::system(("'" + self + "' '" + dir + "' refuse " + std::to_string(i) + " > /dev/null 2>&1").c_str());
    check(WIFEXITED(rc) && WEXITSTATUS(rc) == 2, std::string("refused: ") + what[i]);
  }
}

// A state saved inside a short forward is a saved one, also in a snapshot nothing was saved in before.
void test_first_snapshot(Made& md) {
  const Prompt p = Prompt().say(text(40, 61));
  const int cut = 30, n = p.size();
  md.m.use_slot(2);
  start(md, p);
  go(md, p, 0, {20});
  md.m.snap_within(cut - 20, 0);
  go(md, p, 20, {n});
  const char* lacks = md.m.snap_lacks(2, 0);
  const bool saved = !lacks || std::string(lacks) == "the snapshot kept no logits";
  check(saved, "a snapshot first used inside a short forward is saved");
  if (!saved) return md.m.use_slot(0);  // restoring it would end the process
  md.m.snap_load(2, 0);
  go(md, p, cut, {n});
  const Rows again = logit_bits(md);
  start(md, p);
  go(md, p, 0, {20, cut, n});
  check(logit_bits(md) == again, "  restored: the same logits as read in the same pieces");
  md.m.use_slot(0);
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
    test_first_snapshot(md);  // first: no snapshot has been saved yet
    test_positions(md);
    test_scatter(md);
    test_one_row(md);
    test_tower(md, dir);
    test_failed_snapshot(md, dir);
    test_cuts(md);
    test_turns(md);
    test_states(md);
    test_drafting(md);
    test_refusals(argv[0], dir);
  }
  std::filesystem::remove_all(dir);
  std::printf("%d checks, %d failures\n", checks, failures);
  return failures ? 1 : 0;
}
