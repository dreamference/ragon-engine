// A JSON array or object that arrives in pieces, passed on as it comes in the form dump_json gives the whole value (no
// blanks between tokens, numbers and escapes as the library writes them), so the pieces join to dump_json(parse(text)).
// Held back is only what the next byte may still change: a number or literal without its end, half an escape. A key an
// object repeats is passed on twice, where the parsed value keeps the last.
#pragma once

#include <algorithm>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

namespace ragon::serve {

class JsonStream {
 public:
  // Appends to `out` what `text`, the value's next bytes, adds. False: the value is not JSON; nothing may follow but
  // close(). True promises nothing yet: the parser of the whole value has the last word at its end.
  bool push(std::string_view text, std::string& out) {
    const std::string s = held_ + std::string(text);
    held_.clear();
    for (size_t i = 0; i < s.size();) {
      if (state_ == State::Done) return true;  // what follows it decides only at the end: a NUL there ends the input
      if (in_string_) {
        const size_t end = string_end(s, i);
        if (!emit(s.substr(i, end - i), true, out)) return false;
        i = end;
        if (i == s.size()) break;
        if (s[i] != '"') {  // an escape that is not all there yet
          held_ = s.substr(i);
          break;
        }
        out += '"';
        in_string_ = false;
        state_ = key_ ? State::Colon : State::Next;
        ++i;
        continue;
      }
      const char c = s[i];
      if (kBlank.find(c) != std::string_view::npos) {
        ++i;
        continue;
      }
      const bool closes = (state_ == State::Next || state_ == State::First) && !open_.empty() && c == open_.back();
      if (closes) {
        out += c;
        open_.pop_back();
        state_ = open_.empty() ? State::Done : State::Next;
        ++i;
        continue;
      }
      const bool in_object = !open_.empty() && open_.back() == '}';
      if (state_ == State::Next || state_ == State::Colon) {
        if (c != (state_ == State::Next ? ',' : ':')) return false;
        out += c;
        state_ = state_ == State::Next && in_object ? State::Key : State::Value;
        ++i;
        continue;
      }
      key_ = state_ == State::Key || (state_ == State::First && in_object);
      if (c == '"') {
        out += c;
        in_string_ = true;
        ++i;
      } else if (key_) {
        return false;
      } else if (c == '[' || c == '{') {
        out += c;
        open_ += c == '[' ? ']' : '}';
        state_ = State::First;
        ++i;
      } else {
        const size_t end = s.find_first_of(",:]}[{\" \t\r\n", i);
        if (end == std::string::npos) {
          held_ = s.substr(i);
          break;
        }
        if (end == i || !emit(s.substr(i, end - i), false, out)) return false;
        state_ = State::Next;
        i = end;
      }
    }
    return true;
  }

  // What turns the text passed on so far into some whole JSON value.
  std::string close() const {
    std::string out = in_string_ ? "\"" : "";
    if (in_string_ ? key_ : state_ == State::Colon) out += ":null";
    else if (!in_string_ && state_ == State::Key) out += "\"\":null";
    else if (!in_string_ && state_ == State::Value && !open_.empty()) out += "null";
    out.append(open_.rbegin(), open_.rend());
    return out;
  }

 private:
  static constexpr std::string_view kBlank = " \t\r\n";
  // What may come next: a value; a value or key, or the container's end (First); a key; a colon; a comma or the
  // container's end (Next); nothing.
  enum class State { Value, First, Key, Colon, Next, Done };

  // The end of the string text from `i` that can be read now: its closing quote, or the first escape not all there.
  static size_t string_end(const std::string& s, size_t i) {
    while (i < s.size() && s[i] != '"') {
      size_t n = 1;
      if (s[i] == '\\') {
        n = i + 1 < s.size() && s[i + 1] == 'u' ? 6 : 2;
        // The first half of a surrogate pair is a character only with the second.
        if (n == 6 && i + 4 <= s.size() && (s[i + 2] | 0x20) == 'd' && std::string_view("89abAB").find(s[i + 3]) != std::string_view::npos) {
          const std::string_view next = std::string_view(s).substr(std::min(i + 6, s.size()), 2);
          if (next == std::string_view("\\u").substr(0, next.size())) n = 12;
        }
      }
      if (i + n > s.size()) return i;
      i += n;
    }
    return i;
  }

  // Reads string text or one scalar and appends it as dump_json writes it. Read inside an array, as it stands in the
  // value: a text of its own may start with a byte-order mark and end at a NUL.
  static bool emit(const std::string& text, bool string, std::string& out) {
    const std::string open = string ? "[\"" : "[", close = string ? "\"]" : "]";
    const auto value = nlohmann::ordered_json::parse(open + text + close, nullptr, false);
    if (value.is_discarded()) return false;
    const std::string written = value.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
    out.append(written, open.size(), written.size() - 2 * open.size());
    return true;
  }

  std::string open_;  // the closing marks of the containers still open, the innermost last
  std::string held_;
  State state_ = State::Value;
  bool in_string_ = false, key_ = false;
};

}  // namespace ragon::serve
