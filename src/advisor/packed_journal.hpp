// The finished layers of one check and what they printed, in a directory of its own, so that a check may stop between
// layers and lose nothing.
//
// The record is a text file of whole lines:
//   <owner>             the build, pack, reference and stage it belongs to
//   open                a block started
//   note <text>         one line of the check's results, as it was printed
//   begin <layer>       this layer's next rows file is about to be created
//   made <layer>        it did not exist and was created, still empty
//   layer <layer> <ok> <sha256 of its rows>
//   closed <ok> <sha256 of all notes so far>
//                       the block ended with its memory within the limits; only now do its layers count
//   failed <why>        the block failed; the record is never continued
// The digest covers the notes of all closed blocks and this one: a result whose evidence lost a line or a part of one is
// refused, and so is a memory reading that lacks one of its parts. A block that was killed is never closed, and its
// layers run again. They must give the same rows, and a miss it noted stays.
//
// Nothing in the directory is ever removed or written over, because no content proves who made a file. Each attempt at
// a layer creates a file under a name of its own, and a name that is taken is refused. So is a file under a name that
// was only begun: the process may have died before or after it created it. What a killed write left behind is known and
// not read.
#pragma once
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>

#include "advisor/packed_plan.hpp"

namespace ragon::advisor::packed {
// Creates a file that did not exist, or says that it could not, and fills it through the same handle.
class NewFile {
 public:
  explicit NewFile(const fs::path& path) : name_(path.filename().string()) {
#ifdef _WIN32
    file_.reset(_wfopen(path.c_str(), L"wbx"));
#else
    file_.reset(std::fopen(path.c_str(), "wbx"));
#endif
    check(bool(file_), "not a file of this check, or the directory cannot be written: " + name_);
  }
  void fill(const void* bytes, size_t size) {
    const bool whole = std::fwrite(bytes, 1, size, file_.get()) == size;
    check(std::fclose(file_.release()) == 0 && whole, "cannot write " + name_);
  }

 private:
  struct Close {
    void operator()(std::FILE* file) const { std::fclose(file); }
  };
  std::string name_;
  std::unique_ptr<std::FILE, Close> file_;
};

class Journal {
 public:
  // An empty directory name keeps no record.
  Journal(const fs::path& dir, const std::string& owner) : dir_(dir) {
    if (dir.empty()) return;
    fs::create_directories(dir);
    const auto record = dir / "progress.txt";
    if (fs::is_empty(dir)) NewFile(record).fill((owner + "\n").data(), owner.size() + 1);
    check(fs::is_regular_file(fs::symlink_status(record)), "the work directory holds files this check did not write");
    record_.open(record, std::ios::in | std::ios::app | std::ios::binary);
    replay(owner);
    for (const auto& entry : fs::directory_iterator(dir))
      check(entry.path() == record || made_.contains(entry.path()),
            "not a file of this check: " + entry.path().filename().string());
    check(kept_.layer < 0 || intact(kept_), "damaged work rows");
    append("open");
    open();
  }
  int last() const { return now_.layer; }
  bool ok() const { return now_.ok && !missed_; }
  // The first block also checks the projection. A closed block passed it.
  bool started() const { return closed_; }

  // Prints one line of the check's results and keeps it. A line with FAIL is a miss, and no later block takes it back.
  template <class... Parts>
  void note(const Parts&... parts) {
    std::ostringstream text;
    (text << ... << parts);
    std::cout << text.str() << std::endl;
    append("note " + text.str());
    add(text.str());
  }
  // The block's memory reading: the other box's receipt, the adapter's use at the start and its peak, the least memory
  // left, and the shared usage before the first pinned window and after each one. Without one of them it is none.
  void measured(const Json& reading) {
    check(whole(reading), "the memory reading lacks a part");
    note(kMemory, reading.dump());
  }
  // Prints what the closed blocks found, so that the output of a check's last block is the evidence of all of them.
  void repeat() const {
    if (!closed_) return;
    std::cout << "from the record, " << now_.notes.size() << " lines of the blocks before (" << killed_
              << " more blocks were killed):\n";
    for (const auto& line : now_.notes) std::cout << line << "\n";
    std::cout << "this block:" << std::endl;
  }

  std::vector<Bf> rows(size_t count) const {
    std::vector<Bf> v(count);
    std::ifstream in(now_.rows, std::ios::binary);
    check(fs::file_size(now_.rows) == count * sizeof(Bf) &&
              in.read(reinterpret_cast<char*>(v.data()), std::streamsize(count * sizeof(Bf))) &&
              digest(v) == now_.digest,
          "damaged work rows");
    return v;
  }
  void finish(int layer, bool ok, const std::vector<Bf>& rows) {
    now_.layer = layer, now_.ok = ok;
    if (dir_.empty()) return;
    now_.digest = digest(rows);
    const auto before = digests_.find(layer);
    check(before == digests_.end() || before->second == now_.digest, "a repeated layer gives other rows");
    append("begin " + std::to_string(layer));
    now_.rows = file(layer, ++tries_[layer]);
    NewFile file(now_.rows);
    append("made " + std::to_string(layer));
    file.fill(rows.data(), rows.size() * sizeof(Bf));
    append("layer " + std::to_string(layer) + (ok ? " 1 " : " 0 ") + now_.digest);
    digests_[layer] = now_.digest;
  }
  void close(bool ok) {
    check(now_.measured, "the block has no memory reading");
    now_.ok = now_.ok && ok;
    append((now_.ok ? "closed 1 " : "closed 0 ") + evidence());
    closed();
  }
  void fail(std::string why) {
    std::replace(why.begin(), why.end(), '\n', ' ');
    append("failed " + why);
  }

 private:
  static constexpr const char* kMemory = "memory ";
  struct Done {
    int layer = -1;
    bool ok = true, measured = false;
    std::string digest;
    fs::path rows;
    std::vector<std::string> notes;
  };
  // -1 stands for a counter that could not be read and the largest `long` for a minimum that was never taken. Neither is
  // a reading.
  static bool whole(const Json& reading) {
    const auto named = [](const Json& of, const char* name) {
      return of.contains(name) && of.at(name).is_string() && !of.at(name).get_ref<const std::string&>().empty();
    };
    const auto numbers = [](const Json& of, std::initializer_list<const char*> names) {
      return std::all_of(names.begin(), names.end(), [&](const char* name) {
        return of.contains(name) && of.at(name).is_number_integer() && of.at(name) >= 0 &&
               of.at(name) != std::numeric_limits<long>::max();
      });
    };
    const auto peer = reading.find("peer");
    if (peer == reading.end() || !peer->is_object() || !named(*peer, "machine") || !named(*peer, "manifest") ||
        !numbers(*peer, {"stage", "time", "planned", "host_mb", "dedicated_mb", "total_mb", "commit_mb", "process_mb",
                         "shared"}) ||
        !numbers(reading, {"planned", "initial_adapter_mib", "peak_adapter_mib", "min_host_mib", "min_commit_mib",
                           "min_process_commit_mib"}))
      return false;
    const auto before = reading.find("shared_bytes_before_pin"), start = reading.find("shared_bytes_after_start"),
               after = reading.find("shared_bytes_after_pin");
    return before != reading.end() && before->is_number_unsigned() && start != reading.end() &&
           start->is_number_unsigned() && after != reading.end() && after->is_array() &&
           after->size() == packed_lanes &&
           std::all_of(after->begin(), after->end(), [](const Json& v) { return v.is_number_unsigned(); });
  }
  static std::string digest(const std::vector<Bf>& rows) {
    return sha256_hex(std::string(reinterpret_cast<const char*>(rows.data()), rows.size() * sizeof(Bf)));
  }
  std::string evidence() const {
    std::string all;
    for (const auto& line : now_.notes) all += line + "\n";
    return sha256_hex(all);
  }
  static bool intact(const Done& done) {
    return fs::is_regular_file(fs::symlink_status(done.rows)) && file_sha256(done.rows) == done.digest;
  }
  fs::path file(int layer, int attempt) const {
    return dir_ / ("rows-" + std::to_string(layer) + (attempt > 1 ? "." + std::to_string(attempt) : "") + ".bf16");
  }
  void add(const std::string& line) {
    now_.notes.push_back(line);
    missed_ = missed_ || line.find("FAIL") != line.npos;
    if (line.starts_with(kMemory)) now_.measured = whole(Json::parse(line.substr(std::string(kMemory).size())));
  }
  void open() {
    now_ = kept_;
    now_.measured = false;
  }
  void closed() {
    kept_ = now_;
    closed_ = true;
  }
  void append(const std::string& line) {
    if (dir_.empty()) return;
    record_ << line << "\n";
    check(bool(record_.flush()), "cannot record progress");
  }
  void replay(const std::string& owner) {
    // A file opened to append is read from its end on macOS and from its start on Linux.
    check(bool(record_.seekg(0, std::ios::beg)), "cannot read work record");
    const std::string text{std::istreambuf_iterator<char>(record_), {}};
    check(text.ends_with('\n'), "damaged work record");
    record_.clear();
    record_.seekp(0, std::ios::end);
    std::istringstream lines(text);
    std::string line;
    check(std::getline(lines, line) && line == owner,
          "the work directory belongs to another build, pack, reference or stage");
    bool running = false;
    while (std::getline(lines, line)) {
      std::istringstream words(line);
      std::string kind, digest;
      int layer = 0, ok = 0;
      words >> kind;
      if (kind == "failed")
        throw std::runtime_error("this check failed and cannot continue, use a new work directory: " + line);
      if (kind == "open") {
        killed_ += running;
        running = true;
        open();
      } else if (line.starts_with("note ")) {
        add(line.substr(5));
      } else if (kind == "begin" && words >> layer) {
        ++tries_[layer];
      } else if (kind == "made" && words >> layer) {
        made_.insert(file(layer, tries_[layer]));
      } else if (kind == "layer" && words >> layer >> ok >> digest && made_.contains(file(layer, tries_[layer]))) {
        now_.layer = layer, now_.ok = ok != 0, now_.digest = digest, now_.rows = file(layer, tries_[layer]);
        missed_ = missed_ || !ok;
        digests_[layer] = digest;
      } else if (kind == "closed" && words >> ok >> digest) {
        check(digest == evidence() && now_.measured,
              "the work record lost evidence, use a new work directory");
        now_.ok = ok != 0;
        running = false;
        closed();
      } else {
        throw std::runtime_error("damaged work record");
      }
    }
    killed_ += running;
  }

  Done now_, kept_;  // the newest layer, and the newest of a closed block
  bool closed_ = false, missed_ = false;
  int killed_ = 0;
  std::map<int, int> tries_;            // how many rows files of a layer were begun
  std::set<fs::path> made_;             // the rows files known to be created here
  std::map<int, std::string> digests_;  // of every layer that ever finished
  fs::path dir_;
  std::fstream record_;
};

// Runs one block: 0 is a pass, 75 a stop between layers, and every other result a miss. Its layers count only after
// `memory`, which notes its reading and throws when a limit was crossed.
template <class Run, class Memory>
int journal_block(Journal& journal, Run run, Memory memory) {
  journal.repeat();
  int result;
  try {
    result = run();
    memory();
    journal.close(result == 0 || result == 75);
  } catch (const std::exception& e) {
    journal.fail(e.what());
    throw;
  }
  check(bool(std::cout), "the results could not be printed; the same command prints them again");
  return result;
}
}  // namespace ragon::advisor::packed
