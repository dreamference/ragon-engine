// The Mac server's engine (src/serve/metal_serve.mm) with pictures in its prompts: the same answer whether a conversation is
// read cold, goes on, is restored, forked, evicted or takes turns with another; and the line in which requests wait to read
// theirs. The source is compiled into this test. On Linux it runs over the stand-in model, which refuses a row whose id or
// positions are not where the prompt's pictures put it; on a Mac over the real one on made weights.
#define main serve_main
#include METAL_SERVE_SOURCE
#undef main

#include <atomic>
#include <future>

#include <png.h>

#include "made_text_model.hpp"
#include "temp_dir.hpp"

namespace {

namespace made = made_text_model;
int checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
  ++checks;
  if (!ok) ++failures;
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  std::fflush(stdout);
}

struct Said {
  std::vector<int> ids;
  std::vector<std::vector<TokenLogprob>> likely;  // each token's row: itself, then the most likely ones
  int cached = 0;
  std::string error;
};
struct Chat {
  std::vector<int> prompt;
  std::vector<ragon::PromptImage> images;
  Chat& say(const std::vector<int>& t) { return prompt.insert(prompt.end(), t.begin(), t.end()), *this; }
  Chat& picture(int down, int across, int name) {
    ragon::PromptImage im;
    im.token = ragon::kImageTokenBase + name;
    im.grid_h = 2 * down, im.grid_w = 2 * across;
    images.push_back(im);
    return say(std::vector<int>(size_t(down * across), im.token));
  }
};
// Bytes from 4 on: the stand-in gives 1 to 3 a meaning, and a 3 in front makes its answer eight tokens long.
std::vector<int> text(int n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<int> v{3};
  while (int(v.size()) < n) v.push_back(4 + int(rng() % 250));
  return v;
}

class Bench {
 public:
  Bench(Model& m, const Tokenizer& tok, Queue& q) : m_(m), tok_(tok), q_(q) { start(); }
  void start() {  // what every slot holds is forgotten
    engine_.reset();
    Specials sp;
    sp.im_start = tok_.token_id("<|im_start|>"), sp.im_end = tok_.token_id("<|im_end|>");
    engine_ = std::make_unique<Engine>(m_, tok_, sp, 1024, 128, false, draft ? 8 : 0, true);
  }
  // on_read: called by the worker each time it asks for a picture's rows. The other choices are the server's own copies.
  std::future<Said> ask(const Chat& c, int n = 1, std::vector<std::future<Said>>* others = nullptr,
                        std::function<void()> on_read = nullptr, int max_tokens = 24) {
    auto job = job_of(c, std::move(on_read));
    job->req.n = n;
    job->req.max_tokens = max_tokens;
    std::future<Said> said = listen(*job);
    for (int i = 1; i < n; ++i) others->push_back(listen(*add_choice(*job, i)));
    engine_->submit(job);
    return said;
  }
  // One slot: the retry submitted next starts only after the interrupted forward returns.
  void stop_in_picture(const Chat& c) {
    auto job = job_of(c);
    auto rows = job->picture_rows;
    job->picture_rows = [rows, left = job->cancelled](const ragon::PictureSpan& span) {
      left->store(true);
      return rows(span);
    };
    (void)listen(*job);
    engine_->submit(job);
  }
  Said cold(const Chat& c) { return start(), ask(c).get(); }
  // One whose pictures hold `patches`, and whether they still do when the answer's first token comes.
  std::pair<Said, bool> holds(Chat c, std::shared_ptr<const std::vector<uint16_t>> patches) {
    for (ragon::PromptImage& im : c.images) im.patches = patches;
    auto job = job_of(c);
    std::future<Said> said = listen(*job);
    c = {};
    const std::weak_ptr<const std::vector<uint16_t>> there = patches;
    patches.reset();
    auto held = std::make_shared<std::optional<bool>>();
    job->sink.logprobs = [there, held, next = job->sink.logprobs](const std::vector<TokenLogprob>& e) {
      if (!*held) *held = !there.expired();
      next(e);
    };
    engine_->submit(job);
    const Said s = said.get();
    return {s, held->value_or(true)};
  }
  Engine& engine() { return *engine_; }
  const Tokenizer& tokenizer() const { return tok_; }
  bool draft = true;
  std::atomic<int> read{0}, last{0};  // how often the one buffer got another picture's rows, and whose they are
  std::atomic<int> fails{0};          // the next so many of those fail

 private:
  std::shared_ptr<Job> job_of(const Chat& c, std::function<void()> on_read = nullptr) {
    auto job = std::make_shared<Job>();
    job->prompt = c.prompt, job->images = c.images, job->route = "test";
    job->picture_rows = [this, c, on_read](const ragon::PictureSpan& s) {
      if (on_read) on_read();
      return rows(c.images[size_t(s.image)].token, s.len);
    };
    Request& r = job->req;
    r.sampling.temperature = 0, r.max_tokens = 24, r.logprobs = true, r.top_logprobs = 3;
    return job;
  }
  std::future<Said> listen(Job& j) {
    auto said = std::make_shared<Said>();
    auto done = std::make_shared<std::promise<Said>>();
    j.sink.text = [](const std::string&) {};
    j.sink.logprobs = [said](const std::vector<TokenLogprob>& e) { said->ids.push_back(e[0].token), said->likely.push_back(e); };
    j.sink.done = [said, done](const std::string&, int, int, int cached, int, const std::string&) {
      said->cached = cached;
      done->set_value(*said);
    };
    j.sink.error = [said, done](const std::string& why, const std::string&) {
      said->error = why;
      done->set_value(*said);
    };
    return done->get_future();
  }
  ragon::metal::View rows(int id, int len) {  // a picture's are its id's noise, in one buffer for all
    if (fails > 0) {
      --fails;
      throw std::runtime_error("the tower failed");
    }
    if (last.exchange(id) != id) ++read;
#ifdef RAGON_BACKEND_METAL  // not the stand-in
    if (buffer_.empty()) buffer_ = q_.alloc(size_t(kRows) * made::kHidden * 2);
    const auto r = vision_reference::noise(size_t(len) * made::kHidden, 1, uint32_t(id));
    std::memset(buffer_.host<uint8_t>(), 0x42, size_t(kRows) * made::kHidden * 2);
    std::memcpy(buffer_.host<uint16_t>(), r.data(), r.size() * 2);
#endif
    return buffer_;
  }
  static constexpr int kRows = 18 * 18;  // the largest picture here
  Model& m_;
  const Tokenizer& tok_;
  Queue& q_;
  ragon::metal::View buffer_;
  std::unique_ptr<Engine> engine_;
};

// The same tokens. Another start means other chunks, whose sums differ in the third digit, so where the cold run's own two
// best tokens are within 0.05 of each other (log-probability) the other one may come, and what follows is another text.
void same(const Said& got, const Said& want, int cached, const std::string& what) {
  std::string why = got.error, note;
  if (why.empty() && want.error.size()) why = "cold: " + want.error;
  if (why.empty() && got.ids != want.ids) {
    size_t i = 0;
    while (i < got.ids.size() && i < want.ids.size() && got.ids[i] == want.ids[i]) ++i;
    double behind = INFINITY;
    if (i < got.ids.size() && i < want.ids.size())
      for (const TokenLogprob& t : want.likely[i])
        if (t.token == got.ids[i]) behind = double(want.likely[i][0].logprob) - t.logprob;
    note = ", a tie at " + std::to_string(i);
    if (!(std::fabs(behind) <= 0.05))
      why = "other tokens from " + std::to_string(i) + " of " + std::to_string(want.ids.size()) + ", " + std::to_string(behind) + " less likely";
  }
  if (why.empty() && got.cached < cached) why = "only " + std::to_string(got.cached) + " tokens reused";
  check(why.empty() && !got.ids.empty(), what + ": " + std::to_string(got.ids.size()) + " tokens, " + std::to_string(got.cached) +
                                             " reused" + note + (why.empty() ? "" : "; " + why));
}

void whole(Bench& b) {
  // Two pictures of three chunks each, whose forwards hold the model longer than a turn on the stand-in (byte 2): a request
  // that let the other one in between two chunks would find the buffer with the other's rows, and read its own again.
  const auto slow = [](int name) { return Chat().say({2, 40, 41, 42}).picture(18, 18, name).say({50, 51, name % 2 ? 52 : 53}); };
  const Chat left = slow(31), right = slow(32);
  const Said l = b.cold(left), g = b.cold(right);
  b.start();
  b.read = 0, b.last = 0;
  auto one = b.ask(left), other = b.ask(right);
  same(one.get(), l, 0, "a large picture beside another");
  same(other.get(), g, 0, "the other one");
  check(b.read == 2, "each of the two was read once: " + std::to_string(b.read));
}

void run(Bench& b, const std::string& how) {
  const std::vector<int> before = text(40, 1), after = text(60, 2);
  Chat with, plain;  // the first is moved by -41 behind its picture, which a chunk's border cuts; the second by nothing
  with.say(before).say(text(50, 3)).picture(6, 8, 1).say(after);
  plain.say(text(150, 4));
  const Said w = b.cold(with), p = b.cold(plain);
  check(w.error.empty() && p.error.empty() && !w.ids.empty() && !p.ids.empty(), how + "cold " + w.error + p.error);
  const auto next = [](Chat c, const Said& s, uint32_t seed) { return c.say(s.ids).say(text(20, seed)); };

  const Chat with2 = next(with, w, 5), plain2 = next(plain, p, 6);
  Chat twice = with2;
  twice.picture(4, 1, 2).say(text(30, 7));
  Chat early = Chat().say(before).say(text(50, 3)).say(text(30, 8));  // leaves the first one in front of its picture
  const Said w2 = b.cold(with2), p2 = b.cold(plain2), t = b.cold(twice), e = b.cold(early);

  b.start();
  same(b.ask(with).get(), w, 0, how + "a picture");
  same(b.ask(with2).get(), w2, int(with.prompt.size()), how + "the next turn");
  same(b.ask(twice).get(), t, int(with2.prompt.size()), how + "a second picture in the turn after it");
  same(b.ask(with2).get(), w2, int(with.prompt.size()), how + "back to before it");
  Chat branch = with;
  branch.say(text(25, 9));
  const Said kept = b.ask(branch).get();
  same(kept, b.cold(branch), 0, how + "another turn after the picture");
  check(kept.cached >= int(with.prompt.size()), how + "  which started from the kept state");

  const Chat head = Chat().say(before).say(text(50, 3));
  b.start();
  (void)b.ask(head).get();
  same(b.ask(with).get(), w, int(head.prompt.size()), how + "a picture read behind a kept text");
  same(b.ask(early).get(), e, int(head.prompt.size()), how + "the state in front of the picture, gone on without it");
  same(b.ask(with).get(), w, int(with.prompt.size()), how + "and the one behind it");

  b.start();
  same(b.ask(early).get(), e, 0, how + "text that starts as the picture's prompt does");
  same(b.ask(with).get(), w, 0, how + "the picture beside it");
  same(b.ask(plain).get(), p, 0, how + "text in a third slot");
  for (uint32_t s = 20; s < 23; ++s) (void)b.ask(Chat().say(text(90, s))).get();  // every slot taken by others
  same(b.ask(with).get(), w, 0, how + "the picture again after its slot was taken");
  for (uint32_t s = 23; s < 26; ++s) (void)b.ask(Chat().say(text(90, s)).picture(3, 3, int(s)).say(text(9, s))).get();
  same(b.ask(plain).get(), p, 0, how + "text in a slot that held a picture");
  same(b.ask(plain2).get(), p2, int(plain.prompt.size()), how + "and its next turn");

  // A turn of a few rows keeps its state in front of its last header, inside one forward; the next turn starts there.
  for (const auto& [c, said, name] : {std::tuple{&plain, &p, "text"}, std::tuple{&with, &w, "a picture"}}) {
    const Chat kept = Chat(*c).say(said->ids).say({10, 11});
    Chat turn = Chat(kept).say({256, 20, 21, 22, 23, 24, 25, 26}), again = Chat(kept).say({256, 30, 31, 32});
    const Said want = b.cold(again);
    b.start();
    (void)b.ask(*c).get();
    (void)b.ask(turn).get();
    same(b.ask(again).get(), want, int(kept.prompt.size()), how + "the last header of a short turn behind " + name);
  }

  b.start();
  for (int i = 0; i < 2; ++i) {
    auto x = b.ask(i ? with2 : with), y = b.ask(i ? plain2 : plain);
    same(x.get(), i ? w2 : w, 0, how + "a picture's conversation that takes turns with text");
    same(y.get(), i ? p2 : p, 0, how + "the text beside it");
  }
  b.start();
  std::vector<std::future<Said>> others;
  same(b.ask(with, 3, &others).get(), w, 0, how + "three answers to one picture, the first");
  for (auto& o : others) same(o.get(), w, int(with.prompt.size()), how + "  another");

  if (!b.draft) whole(b);

  b.start();
  const auto [there, held] = b.holds(with, std::make_shared<const std::vector<uint16_t>>(48 * 4 * 1536));
  same(there, w, 0, how + "a picture with its patches");
  check(!held, how + "  which are gone once the prompt is read");

  b.start();
  b.fails = 1;
  check(b.ask(with).get().error == "the tower failed", how + "a tower that fails ends the request");
  same(b.ask(with).get(), w, 0, how + "and the next one reads the picture");

  Chat broken = with;
  broken.images.clear();
  check(b.ask(broken).get().error.find("no image") != std::string::npos, how + "an id without its picture is refused");
  same(b.ask(with).get(), w, 0, how + "and the picture is still right");
}

// One slot: a text that came while the first choice read its picture takes the slot before the second choice starts, which
// then reads the whole prompt again, the picture's rows too, and gives the same tokens and log-probabilities.
void run_evicted(Bench& b, const std::string& how) {
  const Chat with = Chat().say(text(90, 3)).picture(6, 8, 1).say(text(60, 2)), other = Chat().say(text(90, 20));
  std::atomic<int> reads{0};
  std::future<Said> between;
  b.start();
  (void)b.ask(with, 1, nullptr, [&] { ++reads; }).get();
  const int once = reads.exchange(0);  // as often as one answer asks for the rows
  b.start();
  std::vector<std::future<Said>> others;
  auto asked = b.ask(with, 2, &others, [&] {
    if (reads++ == 0) between = b.ask(other);  // queued in front of the second choice
  });
  const Said first = asked.get();
  const Said second = others.at(0).get(), text_said = between.get();
  check(first.error.empty() && text_said.error.empty() && !first.ids.empty(),
        how + "two answers, one slot: the first, and the text that takes its slot " + first.error + text_said.error);
  check(second.error.empty() && second.cached == 0, how + "  the second starts from nothing: " + std::to_string(second.cached) +
                                                        " reused " + second.error);
  check(once > 0 && reads == 2 * once, how + "  and asks for the picture's rows again: " + std::to_string(reads) + " times, one answer alone " +
                                           std::to_string(once));
  const auto equal = [](const TokenLogprob& x, const TokenLogprob& y) { return x.token == y.token && x.logprob == y.logprob; };
  check(second.ids == first.ids && std::equal(first.likely.begin(), first.likely.end(), second.likely.begin(), second.likely.end(),
                                              [&](const auto& x, const auto& y) { return std::equal(x.begin(), x.end(), y.begin(), y.end(), equal); }),
        how + "  the same " + std::to_string(first.ids.size()) + " tokens and log-probabilities");
}

// The first 128-row forward ends inside the picture. The retry has the same chunk
// boundaries as a fresh read, so every logits and KV byte must agree.
void stopped_picture(Bench& b, Model& m) {
  const Chat chat = Chat().say(text(32, 7)).picture(18, 18, 11).say(text(30, 8));
  const auto bytes = [&] {
    const auto* logits = reinterpret_cast<const uint8_t*>(m.logits());
    std::vector<uint8_t> result(logits, logits + sizeof(float) * size_t(m.vocab()));
    for (const auto& kv : m.kv_bytes(0, 0, int(chat.prompt.size()))) result.insert(result.end(), kv.p, kv.p + kv.n);
    return result;
  };
  // One output token leaves logits at the last prompt row.
  b.start();
  b.stop_in_picture(chat);
  const Said resumed = b.ask(chat, 1, nullptr, nullptr, 1).get();
  const auto got = bytes();
  b.start();
  const Said fresh = b.ask(chat, 1, nullptr, nullptr, 1).get();
  check(resumed.error.empty() && fresh.error.empty() && resumed.cached == 128 && fresh.cached == 0 &&
            !fresh.ids.empty() && resumed.ids == fresh.ids && got == bytes(),
        "stopped_picture: resume at row 128 with identical logits and KV bytes, reused " + std::to_string(resumed.cached));
}

#ifdef RAGON_BACKEND_METAL
// Every whole read, in both reading orders, leaves the drafter the rows that chunk order left first. The drafter's window
// is two chunks: projected at once it overran the matmul scratch by 327,680 bytes, and 16 rows were wrong in every read.
// Two reads in layer order can agree on a wrong ring, so the reference is chunk order.
void repeated_ring() {
  constexpr int kChunk = 512, kWindow = 1024, kContext = 2048, kRows = 1500, kHalves = 2;  // one layer's K and V
  constexpr size_t kRow = 128 * sizeof(float);                                              // one K/V head of 128
  const std::string dir = make_temp_dir("metal-repeated-ring");
  made::write(dir, kContext, kWindow);
  const auto prompt = text(kRows, 21);
  const std::vector<uint32_t> ids(prompt.begin(), prompt.end());
  std::vector<uint8_t> want;
  for (const bool layer_major : {false, true}) {
    ::setenv("RAGON_METAL_LAYER_MAJOR", layer_major ? "1" : "0", 1);
    ::setenv("RAGON_METAL_PREFILL_WINDOW", "2", 1);
    Queue q;
    q.open();
    Model m;
    m.load(q, dir, kContext, kChunk);
    m.draft_load(dir + "/draft");
    m.sparse_head_load(dir + "/sparse-head");
    m.slots_init(1, 4, false);
    int different = 0;
    for (int read = 0; read < 8; ++read) {
      m.reset();
      m.prefill(ids.data(), kRows);
      m.snap_save(0, true);
      const auto ring = m.snap_state(0, 0, false).at(1);
      const size_t slots = ring.n / (kHalves * kRow);
      std::vector<uint8_t> live;  // the rows the drafter reads; the other slots hold older ones
      for (size_t half = 0; half < kHalves; ++half)
        for (size_t row = kRows - kWindow; row < kRows; ++row) {
          const auto* p = ring.p + (half * slots + row % slots) * kRow;
          live.insert(live.end(), p, p + kRow);
        }
      if (want.empty()) want = live;
      different += live != want;
    }
    check(!different, std::string("repeated_ring: ") + (layer_major ? "layer" : "chunk") + " order, " +
                          std::to_string(different) + " of 8 whole reads leave other rows than chunk order");
  }
  std::filesystem::remove_all(dir);
}
#endif

// A text prompt whose client leaves at any moment of the read, in both reading orders: read on from the rows prefill_rows()
// reports, the prompt ends in the logits, K/V rows, recurrent state and drafter ring of one read at once. In layer order
// the ring is written only after the last window: a count inside the windows would leave the drafter without its rows.
void stopped_text(const std::string& dir, bool draft, bool layer_major) {
  using Clock = std::chrono::steady_clock;
#ifdef RAGON_BACKEND_METAL
  const bool real = true;
#else
  const bool real = false;  // the stand-in reads chunk by chunk, often before its client can leave
#endif
  ::setenv("RAGON_METAL_LAYER_MAJOR", layer_major ? "1" : "0", 1);
  ::setenv("RAGON_METAL_PREFILL_WINDOW", "2", 1);
  {
    Queue q;
    q.open();
    Model m;
    m.load(q, dir, 1024, 128);
    if (draft) m.draft_load(dir + "/draft"), m.sparse_head_load(dir + "/sparse-head");
    m.slots_init(1, 4, false);
    const std::vector<int> t = text(7 * 128 + 10, 21);
    const std::vector<uint32_t> ids(t.begin(), t.end());
    const int n = int(ids.size());
    const auto state = [&] {
      const auto* logits = reinterpret_cast<const uint8_t*>(m.logits());
      std::vector<uint8_t> v(logits, logits + sizeof(float) * size_t(m.vocab()));
      for (const auto& b : m.kv_bytes(0, 0, n)) v.insert(v.end(), b.p, b.p + b.n);
      m.snap_save(0, true);
      const auto parts = m.snap_state(0, 0, false);
      for (const auto& part : parts) v.insert(v.end(), part.p, part.p + part.n);
      return v;
    };
    m.reset(), m.prefill(ids.data(), n);
    const auto whole = state();
    const auto begin = Clock::now();
    m.reset(), m.prefill(ids.data(), n);
    const auto length = Clock::now() - begin;
    int kept = 0, dropped = 0, other = 0;
    for (int i = 0; i < 64; ++i) {
      m.reset();
      std::atomic<bool> left{false};
      std::thread leave([&] { std::this_thread::sleep_for(length * i / 64), left = true; });
      const int have = m.prefill_rows(ids.data(), n, &left);
      leave.join();
      if (have == n) continue;
      ++(have ? kept : dropped);
      if (!have) m.reset(), m.prefill(ids.data(), n);
      for (int s = have ? have : n; s < n; s += 128) m.forward(ids.data() + s, std::min(128, n - s), s, false);
      other += state() != whole || (real && draft && layer_major && have && have != 7 * 128);
    }
    check((!real || (layer_major ? dropped : kept)) && !other, std::string("stopped_text: ") + (draft ? "drafted, " : "") + (layer_major ? "layer" : "chunk") +
                              " by " + (layer_major ? "layer" : "chunk") + ": " + std::to_string(kept) + " went on, " +
                              std::to_string(dropped) + " began again, " + std::to_string(other) + " with another state");
  }
  ::unsetenv("RAGON_METAL_LAYER_MAJOR"), ::unsetenv("RAGON_METAL_PREFILL_WINDOW");
}

std::string png(int side) {  // as a data: URL
  const std::vector<uint8_t> rgb(size_t(side) * side * 3, 200);
  png_image im{};
  im.version = PNG_IMAGE_VERSION, im.width = im.height = uint32_t(side), im.format = PNG_FORMAT_RGB;
  png_alloc_size_t n = 0;
  png_image_write_to_memory(&im, nullptr, &n, 0, rgb.data(), 0, nullptr);
  std::vector<uint8_t> file(n);
  png_image_write_to_memory(&im, file.data(), &n, 0, rgb.data(), 0, nullptr);
  static const char* k = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out = "data:image/png;base64,";
  for (size_t i = 0; i < n; i += 3) {
    const uint32_t v = uint32_t(file[i]) << 16 | (i + 1 < n ? uint32_t(file[i + 1]) << 8 : 0) | (i + 2 < n ? file[i + 2] : 0);
    for (int c = 0; c < 4; ++c) out += size_t(c) <= n - i ? k[v >> (18 - 6 * c) & 63] : '=';
  }
  return out;
}

// A client with its request on a thread of its own, as the server gives it one.
class Client {
 public:
  Client(Server& S, std::string path, const json& body) {
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fd_)) throw std::runtime_error("socketpair");
    HttpRequest hr;
    hr.method = "POST", hr.path = std::move(path), hr.body = body.dump();
    thread_ = std::thread([this, &S, hr = std::move(hr)] {
      if (hr.path == "/tokenize") tokenize(S, fd_[1], hr);
      else handle_generate(S, fd_[1], hr, generation_route(hr), nullptr);
      ::close(fd_[1]);
      over_ = true;
    });
  }
  ~Client() {
    leave();
    thread_.join();
  }
  void leave() {
    if (fd_[0] >= 0) ::close(std::exchange(fd_[0], -1));
  }
  bool over(double seconds) const {
    for (const double end = now_s() + seconds; !over_ && now_s() < end;) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    return over_;
  }
  int status() const {
    char b[16]{};
    return ::read(fd_[0], b, 15) < 12 ? 0 : std::atoi(b + 9);
  }

 private:
  int fd_[2];
  std::atomic<bool> over_{false};
  std::thread thread_;
};

// Requests for a server whose line to decode is held: none of them is answered or refused meanwhile, for the plan counts one.
void line(Bench& b) {
  b.start();
  PictureLine pictures(b.tokenizer().token_id("<|image_pad|>"), 1024);
  Server S;
  S.engine = &b.engine(), S.tok = &b.tokenizer(), S.model_name = "m", S.pictures = &pictures;
  const auto here = [] { return false; };
  const auto body = [](const json& content, int answer = 4) {
    return json{{"messages", json::array({{{"role", "user"}, {"content", content}}})}, {"max_tokens", answer}, {"temperature", 0}};
  };
  const auto picture = [](const std::string& url) { return json{{"type", "image_url"}, {"image_url", {{"url", url}}}}; };
  const std::string url = png(256);
  const json look = body(json::array({picture(url)}));
  {
    PictureLine::Hold turn = pictures.enter(here);
    // The ones to be answered are broken: this server has no tower, so a picture that got through would end the program.
    const json bad = body(json::array({picture("data:image/png;base64,iVBORw0KGgoAAAA")}));
    Client counts(S, "/tokenize", look), broken(S, "/v1/chat/completions", bad), gone(S, "/tokenize", look),
        leaves(S, "/v1/chat/completions", bad), text(S, "/v1/chat/completions", body("hello"));
    check(text.over(20) && text.status() == 200, "line: a request without a picture passes it");
    check(!counts.over(0.3) && !broken.over(0) && !gone.over(0) && !leaves.over(0), "line: one decodes; to answer and to count both wait");
    gone.leave(), leaves.leave();
    check(gone.over(2) && leaves.over(2), "line: a client that leaves ends its wait");
    check(!counts.over(0) && !broken.over(0), "line:   and no other one's");
    turn.reset();
    check(counts.over(20) && counts.status() == 200 && broken.over(20) && broken.status() == 400, "line: the next ones are answered");
  }
  {  // the room: 1,024 tokens, of which the first has 900
    const int pad = b.tokenizer().token_id("<|image_pad|>");
    std::vector<int> prompt{pad}, second{pad}, third{pad}, fourth{pad};
    std::vector<ragon::PromptImage> first, other;
    check(pictures.attach(prompt, {png(960)}, &first, here) && prompt.size() == 900, "room: a picture of 900 tokens");
    std::atomic<bool> leave{false}, done{false}, waiting{false};
    std::thread waits([&] {
      const bool served = pictures.attach(second, {png(512)}, &other, [&] {  // asked only while it waits
        waiting = true;
        return leave.load();
      });
      done = true;
      check(served == !leave, "room: a request that waits for it goes on when there is some, or ends when its client leaves");
    });
    while (!waiting && !done) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    Client counts(S, "/tokenize", look);
    check(counts.over(5) && counts.status() == 200 && !done, "room: one that waits for it leaves the line to others");
    first.clear();
    waits.join();
    check(second.size() == 256 && other.size() == 1, "room: and has its picture then");
    std::vector<ragon::PromptImage> big, small;
    leave = true;
    check(!pictures.attach(third, {png(960)}, &big, [&] { return leave.load(); }), "room: a client that leaves it");
    other.clear();
    check(pictures.attach(fourth, {png(960)}, &small, here) && small.size() == 1, "room:   left its place to the next one");
  }
}

}  // namespace

int main(int argc, char** argv) {
  ::setenv("RAGON_METAL_ANE", "0", 1);
  ::setenv("RAGON_METAL_PROJ", "fp8", 1);  // with Q4, 1 to 9 of 100 equal runs on an M5 Pro gave other logits, text too
  ::setenv("RAGON_METAL_SERVE_HOST_LOOP", "1", 1);
#ifdef RAGON_BACKEND_METAL
  if (argc == 2 && std::string(argv[1]) == "--repeated-ring") {
    repeated_ring();
    return failures ? 1 : 0;
  }
#endif
  const std::string dir = make_temp_dir("metal-serve-pictures");
  made::write(dir, 1024);
  made::write_tokenizer(dir);
  for (const int slots : {3, 1})
    for (const bool draft : {false, true}) {
      Queue q;
      q.open();
      Model m;
      m.load(q, dir, 1024, 128);
      if (draft) m.draft_load(dir + "/draft"), m.sparse_head_load(dir + "/sparse-head");
      m.slots_init(slots, 4, false);
      const Tokenizer tok(dir + "/tokenizer.json");
      Bench b(m, tok, q);
      b.draft = draft;
      (slots > 1 ? run : run_evicted)(b, draft ? "drafted: " : "");
      if (slots > 1 && !draft) line(b);
      if (slots == 1) stopped_picture(b, m);
    }
  for (const bool draft : {false, true})
    for (const bool layer_major : {false, true}) stopped_text(dir, draft, layer_major);
  std::filesystem::remove_all(dir);
  std::printf("%d checks, %d failures\n", checks, failures);
  return failures ? 1 : 0;
}
