// The Mac server's engine (src/serve/metal_serve.mm) with pictures in its prompts: the same answer whether a conversation is
// read cold, goes on, is restored, forked, evicted or takes turns with another. The source is compiled into this test, since
// no route of the server brings a picture yet. On Linux it runs over the stand-in model, which refuses a row whose id or
// positions are not where the prompt's pictures put it; on a Mac over the real one on made weights.
#define main serve_main
#include METAL_SERVE_SOURCE
#undef main

#include <atomic>
#include <future>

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
                        std::function<void()> on_read = nullptr) {
    auto job = std::make_shared<Job>();
    job->prompt = c.prompt, job->images = c.images, job->route = "test";
    job->picture_rows = [this, c, on_read](const ragon::PictureSpan& s) {
      if (on_read) on_read();
      return rows(c.images[size_t(s.image)].token, s.len);
    };
    Request& r = job->req;
    r.sampling.temperature = 0, r.max_tokens = 24, r.logprobs = true, r.top_logprobs = 3, r.n = n;
    std::future<Said> said = listen(*job);
    for (int i = 1; i < n; ++i) others->push_back(listen(*add_choice(*job, i)));
    engine_->submit(job);
    return said;
  }
  Said cold(const Chat& c) { return start(), ask(c).get(); }
  bool draft = true;

 private:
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
#ifdef RAGON_BACKEND_METAL  // not the stand-in
    if (buffer_.empty()) buffer_ = q_.alloc(size_t(256) * made::kHidden * 2);
    const auto r = vision_reference::noise(size_t(len) * made::kHidden, 1, uint32_t(id));
    std::memset(buffer_.host<uint8_t>(), 0x42, size_t(256) * made::kHidden * 2);
    std::memcpy(buffer_.host<uint16_t>(), r.data(), r.size() * 2);
#endif
    return buffer_;
  }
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

}  // namespace

int main() {
  ::setenv("RAGON_METAL_ANE", "0", 1);
  ::setenv("RAGON_METAL_PROJ", "fp8", 1);  // with Q4, 1 to 9 of 100 equal runs on an M5 Pro gave other logits, text too
  ::setenv("RAGON_METAL_SERVE_HOST_LOOP", "1", 1);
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
    }
  std::filesystem::remove_all(dir);
  std::printf("%d checks, %d failures\n", checks, failures);
  return failures ? 1 : 0;
}
