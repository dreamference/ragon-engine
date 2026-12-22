#include "advisor/pair_run.hpp"

#include <openssl/evp.h>
#include <sys/file.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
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

std::string sha256_hex(const std::string& s) {
  unsigned char md[EVP_MAX_MD_SIZE];
  unsigned int n = 0;
  EVP_Digest(s.data(), s.size(), md, &n, EVP_sha256(), nullptr);
  return hex(md, n);
}

std::string read_all(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

}  // namespace

std::string ids_sha256(const std::vector<uint32_t>& ids) {
  std::string dumped = "[";
  for (size_t i = 0; i < ids.size(); ++i) {
    if (i) dumped += ", ";
    dumped += std::to_string(ids[i]);
  }
  return sha256_hex(dumped + "]");
}

std::string file_sha256(const std::string& path) { return sha256_hex(read_all(path)); }

std::vector<std::string> render_mismatches(const std::vector<PairJob>& jobs) {
  std::vector<std::string> bad;
  for (const PairJob& j : jobs) {
    if (!j.want_sha256.empty() && ids_sha256(j.tokens) != j.want_sha256) bad.push_back(j.id + " " + j.effort);
  }
  return bad;
}

nlohmann::ordered_json checkpoint_identity(const std::string& dir) {
  const fs::path d = fs::path(dir).lexically_normal();
  const fs::path base = d.has_filename() ? d : d.parent_path();
  std::string revision;
  std::ifstream rev(base.string() + ".revision");
  if (rev) std::getline(rev, revision);
  std::string acc;
  for (const char* f : {"config.json", "generation_config.json", "model.safetensors.index.json"}) {
    if (fs::exists(base / f)) acc += std::string(f) + "\n" + read_all((base / f).string()) + "\n";
  }
  std::vector<std::pair<std::string, uintmax_t>> weights;
  for (const auto& e : fs::directory_iterator(base)) {
    if (e.is_regular_file() && e.path().extension() == ".safetensors") {
      weights.push_back({e.path().filename().string(), e.file_size()});
    }
  }
  if (weights.empty()) throw std::runtime_error("no *.safetensors in " + base.string());
  std::sort(weights.begin(), weights.end());
  for (const auto& [name, size] : weights) acc += name + " " + std::to_string(size) + "\n";
  char digest[17];
  std::snprintf(digest, sizeof digest, "%016llx", static_cast<unsigned long long>(fnv1a(acc.data(), acc.size())));
  nlohmann::ordered_json j;
  j["revision"] = revision;
  j["digest"] = digest;
  return j;
}

std::shared_ptr<std::FILE> open_answers(const std::string& path) {
  const std::shared_ptr<std::FILE> f(std::fopen(path.c_str(), "a"), [](std::FILE* p) {
    if (p) std::fclose(p);
  });
  if (!f) throw std::runtime_error("cannot write " + path);
  if (flock(fileno(f.get()), LOCK_EX | LOCK_NB) != 0) {
    if (errno == EWOULDBLOCK) throw RunMismatch(path + " is being written by another run");
    throw std::runtime_error("cannot lock " + path + ": " + std::strerror(errno));
  }
  return f;
}

std::string link_manifest(const PairSettings& s) {
  std::string m = "glm53 ckpt " + s.ckpt.dump() + " cut " + std::to_string(s.cut) + " of " + std::to_string(s.layers) +
                  " weights " + glm53_weight_format_name(s.weights);
  if (s.reuse_bytes > 0) m += " reuse " + std::to_string(PrefixReuse::kStride) + " chunk " + std::to_string(s.chunk);
  return m;
}

nlohmann::ordered_json run_identity(const PairSettings& s, const std::string& build_sha256) {
  nlohmann::ordered_json r;
  r["build"] = build_sha256;
  r["ckpt"] = s.ckpt;
  r["cut"] = s.cut;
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
