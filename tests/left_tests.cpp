// A client that leaves while its prompt is read frees its seat within one chunk (serve/left.hpp), on a stand-in model
// whose chunks and tokens take the time the test gives them. The stand-in worker keeps the real worker's order
// (serve/main.cpp Worker::run): admit into free seats, end the requests left_while_reading names, then one unit of work
// (a prompt chunk, or a token) for the next request in turn; a token whose client left ends its request (emit). Host
// only.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "serve/left.hpp"

namespace {

using ragon::serve::left_while_reading;
using ragon::serve::watch_left;

int failures = 0;

void expect(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAILED: %s\n", what);
    ++failures;
  }
}

constexpr long long kChunkMs = 1000, kTokenMs = 50;

struct Job {
  std::string name;
  int chunks = 1, tokens = 4;
  long long leaves_at = -1;  // when its client goes away (-1: never)
  std::shared_ptr<std::atomic<bool>> cancelled = std::make_shared<std::atomic<bool>>(false);
};

struct Running {
  Job job;
  bool prefilling = true;
  int read = 0, produced = 0;
};

Job job(const std::string& name, int chunks, long long leaves_at = -1) {
  Job j;
  j.name = name;
  j.chunks = chunks;
  j.leaves_at = leaves_at;
  return j;
}

std::unique_ptr<Running> seat(const Job& j, bool prefilling) {
  auto r = std::make_unique<Running>();
  r->job = j;
  r->prefilling = prefilling;
  return r;
}

struct Outcome {
  std::map<std::string, long long> started, ended;  // its first chunk, its end (ms)
  std::map<std::string, int> read;                  // prompt chunks read
  std::map<std::string, std::string> finish;
};

Outcome serve(std::vector<Job> queue, size_t seats) {
  Outcome out;
  std::vector<std::unique_ptr<Running>> running;
  long long now = 0;
  size_t turn = 0;
  auto end = [&](Running* r, const std::string& why) {
    out.ended[r->job.name] = now;
    out.read[r->job.name] = r->read;
    out.finish[r->job.name] = why;
    for (auto it = running.begin(); it != running.end(); ++it)
      if (it->get() == r) {
        running.erase(it);
        break;
      }
  };
  // One token: the cancel flag first, as Worker::emit reads it.
  auto emit = [&](Running& r) {
    if (r.job.cancelled->load()) return end(&r, "cancelled");
    if (++r.produced == r.job.tokens) end(&r, "length");
  };
  // The clock moves by a unit's time; a client that leaves meanwhile sets its flag then, as Handler::finish does.
  auto advance = [&](long long ms) {
    now += ms;
    for (auto& r : running)
      if (r->job.leaves_at >= 0 && r->job.leaves_at <= now) r->job.cancelled->store(true);
  };
  while (!queue.empty() || !running.empty()) {
    while (running.size() < seats && !queue.empty()) {
      running.push_back(seat(queue.front(), true));
      queue.erase(queue.begin());
    }
    advance(0);
    if (const std::vector<Running*> left = left_while_reading(running); !left.empty()) {
      for (Running* r : left) end(r, "left while reading");
      continue;
    }
    Running& r = *running[turn++ % running.size()];
    if (!r.prefilling) {
      advance(kTokenMs);
      emit(r);
      continue;
    }
    if (r.read == 0) out.started[r.job.name] = now;
    advance(kChunkMs);
    if (++r.read < r.job.chunks) continue;
    r.prefilling = false;
    emit(r);  // the first token, from the prompt's logits
  }
  return out;
}

void test_a_client_that_leaves_mid_prompt_frees_its_seat_within_one_chunk() {
  // One seat. A's prompt is 10 chunks; its client leaves 2.5 s in, in its third chunk. B waits for the seat.
  const Job a = job("a", 10, 2500), b = job("b", 2);
  Outcome o = serve({a, b}, 1);
  expect(o.read["a"] == 3 && o.ended["a"] == 3000, "a ends after the chunk that ran when its client left");
  expect(o.finish["a"] == "left while reading", "a ends as a request that left while its prompt was read");
  expect(o.started["b"] == 3000 && o.started["b"] - a.leaves_at <= kChunkMs, "b starts within one chunk");
  expect(o.finish["b"] == "length" && o.read["b"] == 2, "b is served whole");
}

void test_a_client_that_leaves_before_its_first_chunk() {
  // Two seats: b's client leaves before b reads anything; c takes its seat at once.
  const Job a = job("a", 3), b = job("b", 10, 0), c = job("c", 2);
  Outcome o = serve({a, b, c}, 2);
  expect(o.read["b"] == 0 && o.ended["b"] == 0, "b reads nothing");
  expect(o.started["c"] == kChunkMs, "c starts after a's first chunk, the next unit");
}

void test_the_only_chunk_ends_at_its_first_token() {
  // A one-chunk prompt: the client leaves during it; the first token sees the flag, as before.
  const Job a = job("a", 1, 500), b = job("b", 1);
  Outcome o = serve({a, b}, 1);
  expect(o.read["a"] == 1 && o.ended["a"] == 1000 && o.finish["a"] == "cancelled", "the only chunk: cancelled at once");
  expect(o.started["b"] == 1000, "the only chunk: the next request starts");
}

void test_nobody_leaves_same_order_and_times() {
  const Job a = job("a", 10), b = job("b", 2);
  Outcome o = serve({a, b}, 1);
  expect(o.ended["a"] == 10 * kChunkMs + 3 * kTokenMs && o.finish["a"] == "length", "no cancel: a as before");
  expect(o.started["b"] == o.ended["a"] && o.ended["b"] == o.started["b"] + 2 * kChunkMs + 3 * kTokenMs,
         "no cancel: b as before");
}

void test_a_decoding_request_is_left_to_its_next_token() {
  std::vector<std::unique_ptr<Running>> running;
  running.push_back(seat(job("decoding", 1), false));
  running.push_back(seat(job("reading", 1), true));
  running.push_back(seat(job("stays", 1), true));
  running[0]->job.cancelled->store(true);
  running[1]->job.cancelled->store(true);
  const std::vector<Running*> left = left_while_reading(running);
  expect(left.size() == 1 && left[0] == running[1].get(), "only the request still reading its prompt is named");
}

// A response whose client may close its connection, on an event base whose clock the test moves.
struct Downstream {
  bool closed = false;
  int aborts = 0;
};
struct Evb {
  long long now = 0;
  std::multimap<long long, std::function<void()>> due;
  bool tryRunAfterDelay(std::function<void()> fn, uint32_t ms) {
    due.emplace(now + ms, std::move(fn));
    return true;
  }
  void run_until(long long until) {
    while (!due.empty() && due.begin()->first <= until) {
      auto it = due.begin();
      now = it->first;
      std::function<void()> fn = std::move(it->second);
      due.erase(it);
      fn();
    }
    now = until;
  }
};
struct Ex {
  Downstream* downstream = nullptr;
  Evb* evb = nullptr;
  std::shared_ptr<std::atomic<bool>> cancelled = std::make_shared<std::atomic<bool>>(false);
  bool left = false;
};

void test_a_close_is_seen_while_nothing_is_written() {
  Evb evb;
  Downstream d;
  auto ex = std::make_shared<Ex>();
  ex->downstream = &d;
  ex->evb = &evb;
  watch_left(
      ex, [](Downstream* x) { return x->closed; }, [](Downstream* x) { ++x->aborts; });
  evb.run_until(60000);
  expect(!ex->cancelled->load() && d.aborts == 0, "a client that stays for a minute is not cancelled");
  d.closed = true;
  evb.run_until(60100);
  expect(ex->cancelled->load() && ex->left, "a close is seen within 100 ms, without a write");
  expect(d.aborts == 1 && !ex->downstream, "its response is aborted once and never written again");
  evb.run_until(120000);
  expect(d.aborts == 1 && evb.due.empty(), "the watch ends there");
}

void test_the_watch_ends_with_the_response() {
  Evb evb;
  Downstream d;
  auto ex = std::make_shared<Ex>();
  ex->downstream = &d;
  ex->evb = &evb;
  watch_left(
      ex, [](Downstream* x) { return x->closed; }, [](Downstream* x) { ++x->aborts; });
  evb.run_until(250);
  ex->downstream = nullptr;  // Handler::finish
  d.closed = true;
  evb.run_until(1000);
  expect(!ex->cancelled->load() && !ex->left && d.aborts == 0, "a close after the response is over changes nothing");
  expect(evb.due.empty() && ex.use_count() == 1, "the watch ended with the response and let it go");
}

}  // namespace

int main() {
  test_a_client_that_leaves_mid_prompt_frees_its_seat_within_one_chunk();
  test_a_client_that_leaves_before_its_first_chunk();
  test_the_only_chunk_ends_at_its_first_token();
  test_nobody_leaves_same_order_and_times();
  test_a_decoding_request_is_left_to_its_next_token();
  test_a_close_is_seen_while_nothing_is_written();
  test_the_watch_ends_with_the_response();
  if (failures) {
    std::printf("%d failure(s)\n", failures);
    return 1;
  }
  std::printf("left: all passed\n");
  return 0;
}
