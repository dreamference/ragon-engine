// The start options that both servers read (main.cpp, metal_serve.mm): one option name and one environment name
// each, the environment over the option.
#pragma once

#include <cstdlib>
#include <span>
#include <string>
#include <variant>

namespace ragon::serve {

enum class AutoToolGrammar { Off, Names, Custom, On };

inline constexpr char kAutoToolGrammarHelp[] =
    "--auto-tool-grammar off|names|custom|on (default off). For auto, parallel calls without a response format:\n"
    "  off     free function calls unless a custom grammar is present, then constrain all offered calls\n"
    "  on      constrain offered tool names and declared parameters\n"
    "  names   constrain offered names, leave function bodies free, keep custom grammars\n"
    "  custom  constrain only inputs following a custom grammar tool's full input prefix\n"
    "names and custom are measurement options and may be removed. Explicit constraints keep their grammar.\n";

struct Switch {
  const char* option;
  const char* env;
  std::variant<bool*, AutoToolGrammar*> value;

  bool set(const std::string& v) const {
    if (auto mode = std::get_if<AutoToolGrammar*>(&value)) {
      if (v == "off" || v == "0") **mode = AutoToolGrammar::Off;
      else if (v == "on" || v == "1") **mode = AutoToolGrammar::On;
      else if (v == "names") **mode = AutoToolGrammar::Names;
      else if (v == "custom") **mode = AutoToolGrammar::Custom;
      else return false;
      return true;
    }
    if (v != "on" && v != "off" && v != "1" && v != "0") return false;
    *std::get<bool*>(value) = v == "on" || v == "1";
    return true;
  }
};

inline const Switch* find_switch(std::span<const Switch> all, const std::string& option) {
  for (const Switch& s : all)
    if (option == s.option) return &s;
  return nullptr;
}

// Read environment overrides. Return the first name with an invalid value, or nullptr.
inline const char* read_switch_env(std::span<const Switch> all) {
  for (const Switch& s : all)
    if (const char* e = std::getenv(s.env); e && !s.set(e)) return s.env;
  return nullptr;
}

// The start log's line for --auto-tool-grammar. It acts only where structured output is on.
inline std::string auto_tool_grammar_line(bool structured, AutoToolGrammar mode) {
  if (mode == AutoToolGrammar::Names || mode == AutoToolGrammar::Custom) {
    const bool names = mode == AutoToolGrammar::Names;
    const char* effect = names ? "offered names, free function bodies" : "custom grammar inputs only";
    return std::string("ordinary tool requests: ") + (structured ? effect : "no grammar, structured output is off") +
           " (--auto-tool-grammar " + (names ? "names" : "custom") + (structured ? ")" : " has no effect)");
  }
  const bool on = mode == AutoToolGrammar::On;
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
  return on ? "late instructions: a reminder in their place (--late-reminders on)"
            : "late instructions: moved to the leading system message (--late-reminders off, the default)";
}

}  // namespace ragon::serve
