#include "advisor/pair_run.hpp"

#include <openssl/evp.h>
#ifdef _WIN32
#include <windows.h>
#include <share.h>
#include <stdlib.h>
#else
#include <sys/file.h>
#endif
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <set>
#include <sstream>

#include "advisor/pair.hpp"
#include "advisor/reuse.hpp"

namespace ragon::advisor {
namespace fs = std::filesystem;

namespace {

std::string hex(const unsigned char* b, unsigned n) {
  static const char* d = "0123456789abcdef";
  std::string out;
  for (unsigned i = 0; i < n; ++i) {
    out += d[b[i] >> 4];
    out += d[b[i] & 15];
  }
  return out;
}

std::string read_all(const fs::path& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + path.string());
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// Open for reading and appending, and locked against a second writer; null with `*busy` set when another run holds it.
std::FILE* open_locked(const std::string& path, bool* busy) {
#ifdef _WIN32
  std::FILE* f = _fsopen(path.c_str(), "a+b", _SH_DENYWR);  // the share mode is the lock
  *busy = !f && _doserrno == 32;                            // ERROR_SHARING_VIOLATION
  return f;
#else
  std::FILE* f = std::fopen(path.c_str(), "a+b");
  if (!f || flock(fileno(f), LOCK_EX | LOCK_NB) == 0) return f;
  const int why = errno;
  std::fclose(f);
  *busy = why == EWOULDBLOCK;
  errno = why;
  return nullptr;
#endif
}

std::string hex64(uint64_t v) {
  char b[17];
  std::snprintf(b, sizeof b, "%016llx", static_cast<unsigned long long>(v));
  return b;
}

}  // namespace

std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  for (std::string t; std::getline(ss, t, sep);) {
    if (!t.empty()) out.push_back(t);
  }
  return out;
}

void host_port(const std::string& s, std::string* host, uint16_t* port) {
  const size_t colon = s.rfind(':');
  *host = colon == std::string::npos ? "" : s.substr(0, colon);
  *port = uint16_t(std::stoi(colon == std::string::npos ? s : s.substr(colon + 1)));
}

uint32_t whole_number(const std::string& option, const std::string& value, uint32_t most) {
  uint32_t n = 0;
  const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), n);
  if (error != std::errc() || end != value.data() + value.size() || n > most)
    throw Usage(option + " takes a whole number from 0 to " + std::to_string(most) + ", not " + value);
  return n;
}

std::vector<PairJob> token_jobs(const std::string& prompts, uint32_t max_new) {
  std::vector<PairJob> jobs;
  for (const std::string& p : split(prompts, ';')) {
    PairJob j{"t" + std::to_string(jobs.size()), "", {}, max_new, "", std::nullopt};
    for (const std::string& t : split(p, ',')) {
      const auto [end, error] = std::from_chars(t.data(), t.data() + t.size(), j.tokens.emplace_back());
      if (error != std::errc() || end != t.data() + t.size())
        throw Usage("--tokens takes IDS[;IDS...], whole numbers up to 4294967295 with commas between, not " + t);
    }
    if (j.tokens.empty()) throw Usage("--tokens has a prompt without ids: " + p);
    jobs.push_back(std::move(j));
  }
  if (jobs.empty()) throw Usage("--tokens names no prompt");
  return jobs;
}

std::vector<PairJob> prompt_jobs(const std::string& path, const std::vector<std::string>& efforts,
                                 const std::vector<std::string>& only, uint32_t max_new, const PromptIds& ids) {
  std::vector<PairJob> jobs;
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot read " + path);
  for (std::string line; std::getline(in, line);) {
    if (line.empty()) continue;
    const auto p = nlohmann::ordered_json::parse(line);
    const std::string id = p.at("id").get<std::string>();
    if (!only.empty() && std::find(only.begin(), only.end(), id) == only.end()) continue;
    for (const std::string& eff : efforts) {
      PairJob j{id, eff, ids(p.at("messages"), p.value("tools", nlohmann::ordered_json()), eff),
                max_new ? max_new : (eff == "low" ? 2048u : 4096u), "", std::nullopt};
      if (p.contains("render") && p["render"].contains(eff)) j.want_sha256 = p["render"][eff].value("ids_sha256", "");
      jobs.push_back(std::move(j));
    }
  }
  return jobs;
}

std::vector<uint32_t> stop_set(const std::string& dir) {
  for (const char* f : {"/generation_config.json", "/config.json"}) {
    std::ifstream in(dir + f);
    if (!in) continue;
    const nlohmann::json j = nlohmann::json::parse(in);
    const nlohmann::json* e = j.contains("eos_token_id") ? &j["eos_token_id"] : nullptr;
    if (!e && j.contains("text_config") && j["text_config"].contains("eos_token_id")) e = &j["text_config"]["eos_token_id"];
    if (!e || e->is_null()) continue;
    std::vector<uint32_t> out;
    if (e->is_array()) {
      for (const auto& v : *e) out.push_back(v.get<uint32_t>());
    } else {
      out.push_back(e->get<uint32_t>());
    }
    return out;
  }
  return {};
}

std::filesystem::path image_path() {
#ifdef _WIN32
  std::vector<wchar_t> path(32768);
  DWORD n = GetModuleFileNameW(nullptr, path.data(), DWORD(path.size()));
  if (!n || n >= path.size()) throw std::runtime_error("cannot locate the engine image");
  return std::wstring(path.data(), n);
#elif defined(__APPLE__)
  uint32_t n = 0;
  _NSGetExecutablePath(nullptr, &n);
  std::vector<char> path(n);
  if (_NSGetExecutablePath(path.data(), &n) != 0) throw std::runtime_error("cannot locate the engine image");
  return path.data();
#else
  return "/proc/self/exe";
#endif
}

std::unique_ptr<AnswerStream> AnswerStream::asked(std::ostream& out, bool to_file, const std::string& program) {
  const char* const asked = std::getenv("RAGON_ADVISOR_STREAM_IDS");
  if (to_file || !asked || std::string(asked) != "1") return nullptr;
  const StreamLimits limits = stream_limits();
  const auto end = [program, limits] {
    std::fprintf(stderr, "%s: the caller read nothing for %lld s; the rest of its answers is lost\n", program.c_str(),
                 (long long)std::chrono::duration_cast<std::chrono::seconds>(limits.stall).count());
    std::fflush(stderr);
    std::_Exit(3);
  };
  return std::make_unique<AnswerStream>(out, end, limits);
}

AnswerStream::AnswerStream(std::ostream& out, std::function<void()> give_up, StreamLimits limits)
    : out_(out), give_up_(std::move(give_up)), limits_(limits) {
#ifdef SIGPIPE
  // A caller that is gone is a failed write on every system, not a signal that ends the program before it can say so.
  std::signal(SIGPIPE, SIG_IGN);
#endif
  writer_ = std::thread([this] { write(); });
}

void AnswerStream::token(uint32_t id) {
  if (line(std::to_string(id))) return;
  std::lock_guard lock(mu_);
  throw std::runtime_error(given_up_ ? "the caller does not read the answer" : "nobody reads the answer any more");
}

bool AnswerStream::line(const std::string& text) {
  std::unique_lock lock(mu_);
  if (given_up_) return false;
  if (waiting_ > limits_.bytes && !down_to(limits_.bytes, lock)) given_up_ = true;
  if (given_up_ || gone_) return false;
  pending_ += text + "\n";
  waiting_ += text.size() + 1;
  lock.unlock();
  ready_.notify_one();
  return true;
}

bool AnswerStream::down_to(size_t most, std::unique_lock<std::mutex>& lock) {
  while (!gone_ && waiting_ > most) {
    const uint64_t before = written_;
    if (!taken_.wait_for(lock, limits_.stall, [&] { return gone_ || written_ != before; })) return false;
  }
  return true;
}

void AnswerStream::write() {
  constexpr size_t kPage = 4096;  // what a full pipe has room for once its reader goes on
  std::string lines;
  std::unique_lock lock(mu_);
  while (true) {
    ready_.wait(lock, [this] { return ended_ || !pending_.empty(); });
    if (pending_.empty()) return;
    lines.clear();
    lines.swap(pending_);
    for (size_t at = 0; at < lines.size(); at += kPage) {
      const size_t n = std::min(kPage, lines.size() - at);
      lock.unlock();
      out_.write(lines.data() + at, std::streamsize(n)).flush();
      lock.lock();
      if (!out_) gone_ = true;
      waiting_ -= n;
      ++written_;
      taken_.notify_all();
      if (gone_) return;
    }
  }
}

bool AnswerStream::finish() {
  std::unique_lock lock(mu_);
  ended_ = true;
  ready_.notify_one();
  if (writer_.joinable()) {
    if (given_up_ ? waiting_ > 0 && !gone_ : !down_to(0, lock)) {
      given_up_ = true;
      lock.unlock();
      give_up_();
    } else {
      lock.unlock();
    }
    writer_.join();
  }
  return !gone_ && !given_up_;
}

nlohmann::ordered_json answer_line(const PairJob& job, const nlohmann::ordered_json& run, const Answer& r) {
  nlohmann::ordered_json o;
  o["prompt_id"] = job.id;
  o["effort"] = job.effort;
  o["run"] = run;
  o["prompt_sha256"] = ids_sha256(job.tokens);
  o["max_new"] = job.max_new;
  o["n_prompt"] = job.tokens.size();
  if (r.end == Answer::End::kFailed) {
    o["error"] = link::code_name(r.code);
    o["why"] = r.why;
    o["generated"] = r.tokens.size();
    return o;
  }
  o["ids"] = r.tokens;
  o["end"] = r.end == Answer::End::kStop ? "stop" : "max_new";
  std::vector<uint32_t> picks;
  for (const auto& p : r.picks) picks.push_back(p.token);
  add_probe_fields(o, job, picks);
  auto& gaps = o["gaps"] = nlohmann::ordered_json::array();
  auto& digests = o["digests"] = nlohmann::ordered_json::array();
  for (const auto& p : r.picks) {
    gaps.push_back(p.gap);
    digests.push_back(hex64(p.digest));
  }
  o["prefill_ms"] = r.prefill_ms;
  o["decode_ms"] = r.decode_ms;
  return o;
}

std::string sha256_hex(const std::string& s) {
  unsigned char md[EVP_MAX_MD_SIZE];
  unsigned int n = 0;
  if (EVP_Digest(s.data(), s.size(), md, &n, EVP_sha256(), nullptr) != 1 || n != 32)
    throw std::runtime_error("cannot compute SHA-256");
  return hex(md, n);
}

std::string ids_sha256(const std::vector<uint32_t>& ids) {
  std::string dumped = "[";
  for (size_t i = 0; i < ids.size(); ++i) {
    if (i) dumped += ", ";
    dumped += std::to_string(ids[i]);
  }
  return sha256_hex(dumped + "]");
}

std::string file_sha256(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("cannot read " + path.string());
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> hash(EVP_MD_CTX_new(), EVP_MD_CTX_free);
  if (!hash || EVP_DigestInit_ex(hash.get(), EVP_sha256(), nullptr) != 1)
    throw std::runtime_error("cannot initialize checkpoint digest");
  std::array<char, 65536> buffer;
  while (input) {
    input.read(buffer.data(), buffer.size());
    if (EVP_DigestUpdate(hash.get(), buffer.data(), size_t(input.gcount())) != 1)
      throw std::runtime_error("cannot hash " + path.string());
  }
  unsigned char digest[EVP_MAX_MD_SIZE];
  unsigned size = 0;
  if (input.bad() || !input.eof() || EVP_DigestFinal_ex(hash.get(), digest, &size) != 1)
    throw std::runtime_error("cannot finish reading " + path.string());
  return hex(digest, size);
}

std::vector<std::string> render_mismatches(const std::vector<PairJob>& jobs) {
  std::vector<std::string> bad;
  for (const PairJob& j : jobs) {
    if (!j.want_sha256.empty() && ids_sha256(j.tokens) != j.want_sha256) bad.push_back(j.id + " " + j.effort);
  }
  return bad;
}

void check_renders(const std::vector<PairJob>& jobs, const std::string& advice) {
  const auto bad = render_mismatches(jobs);
  if (!bad.empty())
    throw RunMismatch(std::to_string(bad.size()) + " renders differ from the reference's ids_sha256, first " + bad[0] + advice);
}

StageCheckpoint stage_checkpoint(const std::string& dir, int stage, const fs::path& manifest) {
  const fs::path d = fs::path(dir).lexically_normal();
  const fs::path base = d.has_filename() ? d : d.parent_path();
  std::string revision;
  std::ifstream rev(base.string() + ".revision");
  if (rev) std::getline(rev, revision);
  std::string acc;
  for (const char* f : {"config.json", "generation_config.json", "model.safetensors.index.json"}) {
    if (fs::exists(base / f)) acc += std::string(f) + "\n" + read_all(base / f) + "\n";
  }
  std::vector<std::pair<std::string, uintmax_t>> weights;
  for (const auto& e : fs::directory_iterator(base)) {
    if (e.is_regular_file() && e.path().extension() == ".safetensors") {
      weights.push_back({e.path().filename().string(), e.file_size()});
    }
  }
  if (weights.empty()) throw std::runtime_error("no *.safetensors in " + base.string());
  const fs::path pack = manifest.empty() ? base / "manifest.json" : manifest;
  if (stage >= 0 && (!manifest.empty() || fs::exists(pack))) {
    const auto model = nlohmann::json::parse(read_all(pack));
    const auto& files = model.at("files");
    if (!files.is_array()) throw std::invalid_argument("expected a model manifest file list");
    std::set<std::string> declared;
    std::vector<std::string> local;
    for (const auto& entry : files) {
      const auto name = entry.at("name").get<std::string>();
      if (name.empty() || name == "." || name == ".." || name.find('\0') != std::string::npos ||
          name.find_first_of("/\\:") != std::string::npos ||
          !declared.insert(name).second)
        throw std::invalid_argument("invalid or duplicate model manifest file name");
      const auto& half = entry.at("half");
      if (half.is_null() || half.get<int>() == stage) {
        if (!fs::is_regular_file(base / name)) throw std::runtime_error("missing checkpoint file: " + name);
        if (file_sha256(base / name) != entry.at("sha256").get<std::string>())
          throw std::runtime_error("checkpoint hash mismatch: " + name);
        if (fs::path(name).extension() == ".safetensors") local.push_back(name);
      }
    }
    if (local.empty()) throw std::runtime_error("no weights assigned to stage " + std::to_string(stage));
    for (const auto& weight : weights)
      if (!declared.count(weight.first)) throw std::runtime_error("unlisted checkpoint shard: " + weight.first);
    return {{{"revision", revision}, {"manifest_sha256", sha256_hex(acc + model.dump())}}, std::move(local)};
  }
  if (stage >= 0 && fs::exists(base / "model.safetensors.index.json")) {
    const auto index = nlohmann::json::parse(read_all(base / "model.safetensors.index.json"));
    const auto& mapping = index.at("weight_map");
    if (!mapping.is_object()) throw std::invalid_argument("expected a checkpoint weight map");
    std::set<std::string> indexed;
    for (const auto& shard : mapping) indexed.insert(shard.get<std::string>());
    std::vector<std::string> local;
    for (const auto& weight : weights) {
      const auto& name = weight.first;
      if (!indexed.count(name)) throw std::runtime_error("unindexed checkpoint shard: " + name);
      local.push_back(name);
    }
    return {{{"revision", revision}, {"index_sha256", sha256_hex(acc)}}, std::move(local)};
  }
  std::sort(weights.begin(), weights.end());
  for (const auto& [name, size] : weights) acc += name + " " + std::to_string(size) + "\n";
  char digest[17];
  std::snprintf(digest, sizeof digest, "%016llx", static_cast<unsigned long long>(fnv1a(acc.data(), acc.size())));
  nlohmann::ordered_json j;
  j["revision"] = revision;
  j["digest"] = digest;
  return {std::move(j), {}};
}

nlohmann::ordered_json checkpoint_identity(const std::string& dir) {
  return stage_checkpoint(dir, -1).identity;
}

AnswerFile open_answers(const std::string& path) {
  bool busy = false;
  std::FILE* f = open_locked(path, &busy);
  if (busy) throw RunMismatch(path + " is being written by another run");
  if (!f) throw std::runtime_error("cannot open " + path + " to read and append: " + std::strerror(errno));
  AnswerFile a{{f, [](std::FILE* p) { std::fclose(p); }}, {}};
  // "a+" starts to read at the end of the file on macOS, at its beginning elsewhere.
  bool ok = std::fseek(f, 0, SEEK_SET) == 0;
  char buf[1 << 16];
  for (size_t n; ok && (n = std::fread(buf, 1, sizeof buf, f)) > 0;) a.text.append(buf, n);
  ok = ok && !std::ferror(f) && std::fseek(f, 0, SEEK_END) == 0;
  if (!ok) throw std::runtime_error("cannot read " + path + ": " + std::strerror(errno));
  return a;
}

ResumedAnswers resume_answers(const std::string& path, const nlohmann::ordered_json& run, const std::vector<PairJob>& jobs) {
  const AnswerFile out = open_answers(path);
  try {
    std::istringstream previous(out.text);
    ResumedAnswers r{out.file, read_answered(previous, run)};
    for (const PairJob& j : jobs) already_answered(r.done, j);
    return r;
  } catch (const RunMismatch& e) {
    throw RunMismatch(path + " holds another run's answers: " + e.what() + "; move it away or write to another --out");
  }
}

std::string link_manifest(const PairSettings& s) {
  const bool shared = !s.stage_cuts.empty();
  std::string m = "glm53 ckpt " + s.ckpt.dump() +
                  (shared ? " stage cuts " + nlohmann::json(s.stage_cuts).dump() : " cut " + std::to_string(s.cut)) +
                  " of " + std::to_string(s.layers) + " weights " + glm53_weight_format_name(s.weights);
  if (s.reuse_bytes > 0) m += " reuse " + std::to_string(PrefixReuse::kStride);
  if (shared || s.reuse_bytes > 0) m += " chunk " + std::to_string(s.chunk);
  return m;
}

nlohmann::ordered_json run_identity(const PairSettings& s, const std::string& build_sha256) {
  nlohmann::ordered_json r;
  r["build"] = build_sha256;
  r["ckpt"] = s.ckpt;
  r["cut"] = s.cut;
  if (!s.stage_cuts.empty()) r["stage_cuts"] = s.stage_cuts;
  r["layers"] = s.layers;
  r["weights"] = glm53_weight_format_name(s.weights);
  r["max_chunk"] = s.chunk;
  // A run with reuse is another arm of an A/B: its answers must not be taken for a run's without it.
  if (s.reuse_bytes > 0) r["reuse_mb"] = s.reuse_bytes >> 20;
  return r;
}

AnsweredMap read_answered(std::istream& in, const nlohmann::ordered_json& run) {
  AnsweredMap done;
  int n = 0;
  for (std::string line; std::getline(in, line);) {
    ++n;
    if (line.empty()) continue;
    const auto o = nlohmann::ordered_json::parse(line);
    const std::string where = "line " + std::to_string(n) + " (" + o.value("prompt_id", "?") + " " +
                              o.value("effort", "?") + ")";
    if (!o.contains("run")) throw RunMismatch(where + " has no run identity: written before the run record");
    const auto& r = o["run"];
    for (auto it = run.begin(); it != run.end(); ++it) {
      if (!r.contains(it.key()) || r[it.key()] != it.value()) {
        throw RunMismatch(where + ": " + it.key() + " " + (r.contains(it.key()) ? r[it.key()].dump() : "missing") +
                          ", this run's " + it.value().dump());
      }
    }
    if (r.size() != run.size()) throw RunMismatch(where + ": its run identity has keys this run does not");
    done[{o.at("prompt_id").get<std::string>(), o.at("effort").get<std::string>()}] = {
        o.at("prompt_sha256").get<std::string>(), o.at("max_new").get<uint32_t>()};
  }
  return done;
}

std::vector<PairJob> forced_jobs(const std::vector<PairJob>& jobs, std::istream& force) {
  std::map<std::pair<std::string, std::string>, std::vector<uint32_t>> prefix;
  int n = 0;
  for (std::string line; std::getline(force, line);) {
    ++n;
    if (line.empty()) continue;
    const auto o = nlohmann::ordered_json::parse(line);
    const std::pair<std::string, std::string> k{o.at("prompt_id").get<std::string>(), o.at("effort").get<std::string>()};
    const std::string where = "force line " + std::to_string(n) + " (" + k.first + " " + k.second + ")";
    auto ids = o.at("prefix").get<std::vector<uint32_t>>();
    if (!prefix.emplace(k, std::move(ids)).second) throw std::invalid_argument(where + ": the job twice");
    if (std::none_of(jobs.begin(), jobs.end(), [&](const PairJob& j) { return j.id == k.first && j.effort == k.second; })) {
      throw std::invalid_argument(where + ": no such prompt and effort");
    }
  }
  std::vector<PairJob> out;
  for (const PairJob& j : jobs) {
    const auto it = prefix.find({j.id, j.effort});
    if (it == prefix.end()) continue;
    out.push_back(j);
    out.back().forced = it->second;
    out.back().max_new = uint32_t(it->second.size() + 1);
  }
  return out;
}

void add_probe_fields(nlohmann::ordered_json& line, const PairJob& job, const std::vector<uint32_t>& picks) {
  if (!job.forced) return;
  line["forced"] = job.forced->size();
  line["picks"] = picks;
}

bool already_answered(const AnsweredMap& done, const PairJob& job) {
  const auto it = done.find({job.id, job.effort});
  if (it == done.end()) return false;
  const std::string sha = ids_sha256(job.tokens);
  if (it->second.prompt_sha256 != sha) {
    throw RunMismatch(job.id + " " + job.effort + ": answered for prompt ids " + it->second.prompt_sha256 +
                      ", this run's " + sha);
  }
  if (it->second.max_new != job.max_new) {
    throw RunMismatch(job.id + " " + job.effort + ": answered with max_new " + std::to_string(it->second.max_new) +
                      ", this run's " + std::to_string(job.max_new));
  }
  return true;
}

}  // namespace ragon::advisor
