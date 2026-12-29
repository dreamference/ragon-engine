// The on/off start options that both servers read (main.cpp, metal_serve.mm): one option name and one environment name
// each, the environment over the option.
#pragma once

#include <cstdlib>
#include <span>
#include <string>

namespace ragon::serve {

struct Switch {
  const char* option;  // --name on|off (1 and 0 too)
  const char* env;
  bool* value;

  bool set(const std::string& v) const {
    if (v != "on" && v != "off" && v != "1" && v != "0") return false;
    *value = v == "on" || v == "1";
    return true;
  }
};

inline const Switch* find_switch(std::span<const Switch> all, const std::string& option) {
  for (const Switch& s : all)
    if (option == s.option) return &s;
  return nullptr;
}

// Reads every switch's environment name: the first name whose value is neither on nor off, or nullptr.
inline const char* read_switch_env(std::span<const Switch> all) {
  for (const Switch& s : all)
    if (const char* e = std::getenv(s.env); e && !s.set(e)) return s.env;
  return nullptr;
}

// The start log's line for --auto-tool-grammar. It acts only where structured output is on.
inline std::string auto_tool_grammar_line(bool structured, bool on) {
  if (!structured)
    return std::string("ordinary tool requests: no grammar, structured output is off (--auto-tool-grammar ") +
           (on ? "on has no effect)" : "off)");
  return on ? "ordinary tool requests: a grammar from <tool_call> on (--auto-tool-grammar on)"
            : "ordinary tool requests: no grammar (--auto-tool-grammar off, the default)";
}

// The start log's line for --stray-think-end.
inline const char* stray_think_end_line(bool on) {
  return on ? "stray </think> with thinking off: ends the answer (--stray-think-end on)"
            : "stray </think> with thinking off: text (--stray-think-end off, the default)";
}

// The start log's line for --late-reminders.
inline const char* late_reminders_line(bool on) {
  return on ? "late instructions: a reminder in their place (--late-reminders on, the default)"
            : "late instructions: moved to the leading system message (--late-reminders off)";
}

}  // namespace ragon::serve
