// The finished layers of one check and what they printed, in a directory of its own, so that a check may stop between
// layers and lose nothing.
//
// The record is a text file of whole lines:
//   <owner>             the build, pack, reference and stage it belongs to
//   open                a block started
//   note <text>         one line of the check's results, as it was printed
//   begin <layer>       this layer's rows file is about to be written
//   layer <layer> <ok> <sha256 of its rows>
//   closed <ok> <notes> the block ended with its memory within the limits; only now do its layers count
//   gone <layer>        this layer's rows file was removed
//   failed <why>        the block failed; the record is never continued
// <notes> is the number of notes of all closed blocks and this one: a result without its evidence is refused.
// A block that was killed is never closed, and its layers run again.
//
// A rows file is this check's from its `begin` to its `gone`, and only while its bytes are the recorded ones. Any other
// file in the directory is refused and stays as it is.
#pragma once
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>

#include "advisor/packed_plan.hpp"

namespace ragon::advisor::packed {
class Journal {
 public:
  // An empty directory name keeps no record.
  Journal(const fs::path& dir, const std::string& owner) : dir_(dir) {
    if (dir.empty()) return;
    fs::create_directories(dir);
    if (fs::is_empty(dir)) {
      append(owner);
    } else {
      check(fs::is_regular_file(record()), "the work directory holds files this check did not write");
      replay(owner);
      // Everything is judged before anything is removed.
      for (const auto& entry : fs::directory_iterator(dir)) {
        const auto& path = entry.path();
        const auto own = std::find_if(held_.begin(), held_.end(), [&](const auto& h) { return path == file(h.first); });
        check(path == record() || own != held_.end(), foreign(path));
        // A killed write left an unknown part of the rows. finish() judges it, when it has the same rows again.
        if (path != record() && !own->second.empty())
          check(intact(own->first), own->first == kept_.layer ? "damaged work rows" : foreign(path));
      }
      check(kept_.layer < 0 || fs::exists(file(kept_.layer)), "damaged work rows");
      for (const auto& [layer, digest] : std::map(held_))
        if (layer != kept_.layer && !digest.empty()) retire(layer);
    }
    append("open");
    now_ = kept_;
  }
  int last() const { return now_.layer; }
  bool ok() const { return now_.ok; }
  // The first block also checks the projection. A closed block passed it.
  bool started() const { return closed_; }

  // Prints one line of the check's results and keeps it.
  template <class... Parts>
  void note(const Parts&... parts) {
    std::ostringstream text;
    (text << ... << parts);
    std::cout << text.str() << std::endl;
    if (dir_.empty()) return;
    append("note " + text.str());
    now_.notes.push_back(text.str());
  }
  // Prints what the closed blocks found, so that the output of a check's last block is the evidence of all of them.
  void repeat() const {
    if (!closed_) return;
    std::cout << "from the record, " << now_.notes.size() << " lines of the blocks before:\n";
    for (const auto& line : now_.notes) std::cout << line << "\n";
    std::cout << "this block:" << std::endl;
  }

  std::vector<Bf> rows(size_t count) const {
    check(fs::file_size(file(now_.layer)) == count * sizeof(Bf) && intact(now_.layer), "damaged work rows");
    std::vector<Bf> v(count);
    std::ifstream in(file(now_.layer), std::ios::binary);
    check(bool(in.read(reinterpret_cast<char*>(v.data()), std::streamsize(count * sizeof(Bf)))), "short work rows");
    return v;
  }
  void finish(int layer, bool ok, const std::vector<Bf>& rows) {
    const int before = now_.layer;
    now_.layer = layer, now_.ok = ok;
    if (dir_.empty()) return;
    const auto path = file(layer);
    if (exists(path)) {
      const auto own = held_.find(layer);
      check(own != held_.end() && own->second.empty() && begins(rows, path), foreign(path));
    }
    append("begin " + std::to_string(layer));
    held_[layer].clear();
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(rows.data()), std::streamsize(rows.size() * sizeof(Bf)));
    out.close();
    check(bool(out), "cannot write the work rows");
    const auto digest = file_sha256(path);
    append("layer " + std::to_string(layer) + (ok ? " 1 " : " 0 ") + digest);
    held_[layer] = digest;
    // The rows of the last closed block stay until this block closes.
    if (before >= 0 && before != kept_.layer) retire(before);
  }
  void close(bool ok) {
    now_.ok = now_.ok && ok;
    const int before = kept_.layer;
    if (!dir_.empty()) append((now_.ok ? "closed 1 " : "closed 0 ") + std::to_string(now_.notes.size()));
    kept_ = now_;
    closed_ = true;
    if (!dir_.empty() && before >= 0 && before != kept_.layer) retire(before);
  }
  void fail(std::string why) {
    std::replace(why.begin(), why.end(), '\n', ' ');
    if (!dir_.empty()) append("failed " + why);
  }

 private:
  struct Done {
    int layer = -1;
    bool ok = true;
    std::vector<std::string> notes;
  };
  fs::path record() const { return dir_ / "progress.txt"; }
  fs::path file(int layer) const { return dir_ / ("rows-" + std::to_string(layer) + ".bf16"); }
  static std::string foreign(const fs::path& path) { return "not a file of this check: " + path.filename().string(); }
  static bool exists(const fs::path& path) { return fs::exists(fs::symlink_status(path)); }
  bool intact(int layer) const {
    const auto path = file(layer);
    return fs::is_regular_file(fs::symlink_status(path)) && file_sha256(path) == held_.at(layer);
  }
  static bool begins(const std::vector<Bf>& rows, const fs::path& path) {
    if (!fs::is_regular_file(fs::symlink_status(path)) || fs::file_size(path) > rows.size() * sizeof(Bf)) return false;
    std::ifstream in(path, std::ios::binary);
    const std::string part{std::istreambuf_iterator<char>(in), {}};
    return std::equal(part.begin(), part.end(), reinterpret_cast<const char*>(rows.data()));
  }
  void retire(int layer) {
    if (exists(file(layer))) {
      check(intact(layer), foreign(file(layer)));
      fs::remove(file(layer));
    }
    append("gone " + std::to_string(layer));
    held_.erase(layer);
  }
  void append(const std::string& line) const {
    std::ofstream log(record(), std::ios::app | std::ios::binary);
    log << line << "\n";
    check(bool(log.flush()), "cannot record progress");
  }
  void replay(const std::string& owner) {
    std::ifstream in(record(), std::ios::binary);
    const std::string text{std::istreambuf_iterator<char>(in), {}};
    check(text.ends_with('\n'), "damaged work record");
    std::istringstream lines(text);
    std::string line;
    check(std::getline(lines, line) && line == owner,
          "the work directory belongs to another build, pack, reference or stage");
    while (std::getline(lines, line)) {
      std::istringstream words(line);
      std::string kind, digest;
      int layer = 0, ok = 0;
      size_t notes = 0;
      words >> kind;
      if (kind == "failed")
        throw std::runtime_error("this check failed and cannot continue, use a new work directory: " + line);
      if (kind == "open") {
        now_ = kept_;
      } else if (line.starts_with("note ")) {
        now_.notes.push_back(line.substr(5));
      } else if (kind == "begin" && words >> layer) {
        held_[layer].clear();
      } else if (kind == "gone" && words >> layer) {
        held_.erase(layer);
      } else if (kind == "layer" && words >> layer >> ok >> digest) {
        now_.layer = layer, now_.ok = ok != 0;
        held_[layer] = digest;
      } else if (kind == "closed" && words >> ok >> notes) {
        check(notes == now_.notes.size(), "the work record lost evidence, use a new work directory");
        now_.ok = ok != 0;
        kept_ = now_;
        closed_ = true;
      } else {
        throw std::runtime_error("damaged work record");
      }
    }
  }

  Done now_, kept_;  // the newest layer, and the newest of a closed block
  bool closed_ = false;
  std::map<int, std::string> held_;  // the rows files on disk, with their digest once they are whole
  fs::path dir_;
};

// Runs one block. Its layers count only after `memory`, which notes its reading and throws when a limit was crossed.
template <class Run, class Memory>
int journal_block(Journal& journal, Run run, Memory memory) {
  journal.repeat();
  int result;
  try {
    result = run();
    memory();
  } catch (const std::exception& e) {
    journal.fail(e.what());
    throw;
  }
  journal.close(result != 1);
  check(bool(std::cout), "the results could not be printed; the same command prints them again");
  return result;
}
}  // namespace ragon::advisor::packed
