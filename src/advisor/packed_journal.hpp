// The finished layers of one check, in a directory of its own, so that a check may stop between layers.
//
// The record is a text file of whole lines:
//   <owner>             the build, pack, reference and stage it belongs to
//   open                a block started
//   begin <layer>       this layer's rows file is about to be written
//   layer <layer> <ok> <sha256 of its rows>
//   closed <ok>         the block ended with its memory within the limits; only now do its layers count
//   failed <why>        the block failed; the record is never continued
// A block that was killed has neither of the last two, and its layers run again.
#pragma once
#include <fstream>
#include <set>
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
      for (const auto& entry : fs::directory_iterator(dir)) check(owned(entry.path()), foreign(entry.path()));
      for (int l : begun_)
        if (l != kept_.layer) fs::remove(file(l));
    }
    append("open");
    now_ = kept_;
  }
  int last() const { return now_.layer; }
  bool ok() const { return now_.ok; }
  // The first block also checks the projection. A closed block passed it.
  bool started() const { return closed_; }

  std::vector<Bf> rows(size_t count) const {
    const auto path = file(now_.layer);
    check(fs::file_size(path) == count * sizeof(Bf) && file_sha256(path) == now_.digest, "damaged work rows");
    std::vector<Bf> v(count);
    std::ifstream in(path, std::ios::binary);
    check(bool(in.read(reinterpret_cast<char*>(v.data()), count * sizeof(Bf))), "short work rows");
    return v;
  }
  void finish(int layer, bool ok, const std::vector<Bf>& rows) {
    const Done before = now_;
    now_ = {layer, ok, {}};
    if (dir_.empty()) return;
    const auto path = file(layer);
    check(begun_.contains(layer) || !fs::exists(path), foreign(path));
    append("begin " + std::to_string(layer));
    begun_.insert(layer);
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(rows.data()), std::streamsize(rows.size() * sizeof(Bf)));
    out.close();
    check(bool(out), "cannot write the work rows");
    now_.digest = file_sha256(path);
    append("layer " + std::to_string(layer) + (ok ? " 1 " : " 0 ") + now_.digest);
    // The rows of the last closed block stay until this block closes.
    if (before.layer >= 0 && before.layer != kept_.layer) fs::remove(file(before.layer));
  }
  void close(bool ok) {
    now_.ok = now_.ok && ok;
    if (!dir_.empty()) append(now_.ok ? "closed 1" : "closed 0");
    if (!dir_.empty() && kept_.layer >= 0 && kept_.layer != now_.layer) fs::remove(file(kept_.layer));
    kept_ = now_;
    closed_ = true;
  }
  void fail(std::string why) {
    std::replace(why.begin(), why.end(), '\n', ' ');
    if (!dir_.empty()) append("failed " + why);
  }

 private:
  struct Done {
    int layer = -1;
    bool ok = true;
    std::string digest;
  };
  fs::path record() const { return dir_ / "progress.txt"; }
  fs::path file(int layer) const { return dir_ / ("rows-" + std::to_string(layer) + ".bf16"); }
  static std::string foreign(const fs::path& path) { return "not a file of this check: " + path.filename().string(); }
  bool owned(const fs::path& path) const {
    return path == record() || std::any_of(begun_.begin(), begun_.end(), [&](int l) { return path == file(l); });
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
      std::string kind;
      int layer = 0, ok = 0;
      words >> kind;
      if (kind == "failed")
        throw std::runtime_error("this check failed and cannot continue, use a new work directory: " + line);
      if (kind == "open") {
        now_ = kept_;
      } else if (kind == "begin" && words >> layer) {
        begun_.insert(layer);
      } else if (kind == "layer" && words >> layer >> ok >> now_.digest) {
        now_.layer = layer, now_.ok = ok != 0;
      } else if (kind == "closed" && words >> ok) {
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
  std::set<int> begun_;
  fs::path dir_;
};

// Runs one block. Its layers count only after `memory`, which throws when a limit was crossed.
template <class Run, class Memory>
int journal_block(Journal& journal, Run run, Memory memory) {
  int result;
  try {
    result = run();
    memory();
  } catch (const std::exception& e) {
    journal.fail(e.what());
    throw;
  }
  journal.close(result != 1);
  return result;
}
}  // namespace ragon::advisor::packed
