// Several conversations read the answers of one link: each gets its own, whichever thread takes them off the link.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <new>
#include <utility>
#include <vector>

#include "link/link.hpp"

namespace ragon::advisor {

class Mailboxes {
 public:
  using Clock = std::chrono::steady_clock;
  explicit Mailboxes(link::Link& link) : link_(link) {}

  // Queues the OPEN and makes the conversation's mailbox under one lock, so its first answer always finds the mailbox.
  // *session is set as soon as the OPEN is queued, also when the mailbox then finds no memory (std::bad_alloc).
  link::Code open(uint32_t epoch, const link::Header& h, std::vector<uint8_t> payload, uint32_t* session) {
    std::lock_guard lk(mu_);
    const link::Code c = link_.open(epoch, h, std::move(payload), session);
    if (c == link::Code::kNone) boxes_.try_emplace(*session);
    return c;
  }

  // Answers of a conversation without a mailbox are dropped.
  void close(uint32_t session) {
    std::lock_guard lk(mu_);
    boxes_.erase(session);
  }

  // The conversation's next answer; false at `until` or once the connection `epoch` ended. Throws std::bad_alloc when
  // an answer of this conversation found no memory: that conversation fails, not the one that read the link.
  bool take(uint32_t session, uint32_t epoch, Clock::time_point until, link::Message* m) {
    std::unique_lock lk(mu_);
    Box& box = boxes_.at(session);  // a map's elements stay where they are while others come and go
    while (true) {
      if (!box.unread.empty()) {
        *m = std::move(box.unread.front());
        box.unread.pop_front();
        return true;
      }
      if (box.lost) throw std::bad_alloc();
      const auto now = Clock::now();
      if (now >= until || link_.epoch() != epoch) return false;
      if (reading_) {  // another conversation reads: it hands this one its answers, or the reading when it stops
        cv_.wait_until(lk, until);
        continue;
      }
      reading_ = true;
      lk.unlock();
      link::Event e;
      // Rounded up: the last millisecond is waited for on the link, not spent turning here.
      const bool got = link_.next(&e, std::chrono::ceil<link::Ms>(until - now), epoch);
      lk.lock();
      reading_ = false;
      if (got && e.type == link::Event::Type::kMessage && e.epoch == epoch) deliver(std::move(e.msg));
      cv_.notify_all();
      if (!got) return false;  // time is up, the connection ended or the link stops; the others find out by reading
    }
  }

 private:
  struct Box {
    std::deque<link::Message> unread;
    bool lost = false;
  };

  void deliver(link::Message m) {
    const auto it = boxes_.find(m.h.session);
    if (it == boxes_.end() || it->second.lost) return;
    try {
      it->second.unread.push_back(std::move(m));
    } catch (const std::bad_alloc&) {
      it->second.lost = true;
    }
  }

  link::Link& link_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::map<uint32_t, Box> boxes_;
  bool reading_ = false;  // one conversation waits on the link itself
};

}  // namespace ragon::advisor
