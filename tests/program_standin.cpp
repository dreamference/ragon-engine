// Stands in for a program: tests/tools/test_advisor_packed_scripts.py puts copies of it where the packed advisor's
// scripts look for python and ctest. Compiled, because Windows starts no shell script and a .cmd file changes arguments.
//
// It adds its name and arguments as one line to $STANDIN/calls and then follows the lines of $STANDIN/<name>.does:
//   out TEXT          writes TEXT to standard output, and err TEXT to standard error
//   args              adds each argument to the calls, as a line <ARGUMENT>
//   read              reads standard input to its end, and answer TEXT also writes TEXT for each line that is not empty
//   when WORD LINE    follows LINE if an argument contains WORD
//   exit N            ends with N, as the end of the lines does with 0
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  const char* folder = std::getenv("STANDIN");
  if (!folder) return 99;
  const std::vector<std::string> args(argv + 1, argv + argc);
  const std::string name = std::filesystem::path(argv[0]).stem().string();
  std::ofstream calls(std::filesystem::path(folder) / "calls", std::ios::app);
  calls << name;
  for (const std::string& a : args) calls << ' ' << a;
  calls << std::endl;
  std::ifstream does(std::filesystem::path(folder) / (name + ".does"));
  if (!does || !calls) return 99;
  for (std::string line; std::getline(does, line);) {
    const auto word = [&line] {
      const size_t end = std::min(line.find(' '), line.size());
      const std::string first = line.substr(0, end);
      line.erase(0, end + 1);
      return first;
    };
    std::string what = word();
    if (what == "when") {
      const std::string sought = word();
      if (std::none_of(args.begin(), args.end(), [&](const auto& a) { return a.find(sought) != a.npos; })) continue;
      what = word();
    }
    if (what == "out") {
      std::cout << line << std::endl;
    } else if (what == "err") {
      std::cerr << line << std::endl;
    } else if (what == "args") {
      for (const std::string& a : args) calls << '<' << a << '>' << std::endl;
    } else if (what == "read" || what == "answer") {
      for (std::string asked; std::getline(std::cin, asked);)
        if (what == "answer" && !asked.empty() && asked != "\r") std::cout << line << std::endl;
    } else if (what == "exit") {
      return std::stoi(line);
    } else {
      return 99;
    }
  }
}
