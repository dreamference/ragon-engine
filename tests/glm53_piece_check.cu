// A stage reads one prompt in pieces of several sizes and must give the same bits: every stream row it hands on, and with
// the head the last row's logits and the greedy tokens after them. Usage:
//   ragon-glm53-piece-check CKPT_DIR BEGIN END TOKENS bf16|w8 SIZE[,SIZE...] [STEPS]
// loads the layers BEGIN..END-1 once (the embedding with layer 0, the head with the last), reads the prompt at each SIZE
// in turn, then takes STEPS (default 4) steps of one token. TOKENS: a file of ids separated by white space, or a count of
// ids drawn from a fixed seed. A stage without the embedding reads rows drawn from that seed. The first size is the
// reference. Each line gives the reading time and the digest of all rows, which another build of the tool must repeat.
#include "glm53/check.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "core/glm53_config.hpp"
#include "core/glm53_model.hpp"
#include "core/glm53_weights.hpp"

namespace gpu = ragon::gpu;
using namespace ragon::test;
using ragon::Glm53Config;
using ragon::Glm53Model;
using ragon::Glm53Session;
using ragon::Glm53Stage;
using ragon::Glm53Weights;

namespace {

struct Read {
  std::vector<uint16_t> rows;  // [T + steps][4][D], as the stage hands them on
  std::vector<float> logits;   // with the head: of the prompt's last row and of each step
  std::vector<int> greedy;
  double seconds = 0;
};

std::vector<uint16_t> u16(const void* d, size_t n) { return download(static_cast<const uint16_t*>(d), n); }

unsigned long long fnv(const void* p, size_t n) {
  const auto* b = static_cast<const unsigned char*>(p);
  unsigned long long h = 1469598103934665603ull;
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
  return h;
}

std::vector<int> prompt(const std::string& what, int vocab) {
  std::vector<int> t;
  char* end = nullptr;
  const long n = std::strtol(what.c_str(), &end, 10);
  if (*end == 0) {
    std::mt19937 rng(20261228);
    for (long i = 0; i < n; ++i) t.push_back(int(rng() % unsigned(vocab)));
  } else {
    std::ifstream f(what);
    for (int id; f >> id;) t.push_back(id);
  }
  return t;
}

// What the stage before would hand on, for a stage without the embedding: values of about 1 in BF16.
std::vector<uint16_t> drawn_rows(size_t n) {
  std::mt19937 rng(20261228);
  std::vector<uint16_t> r(n);
  for (auto& v : r) {
    const uint32_t x = rng();
    v = uint16_t((x & 0x8000u) | ((125u + (x >> 16) % 3u) << 7) | (x & 0x7fu));  // sign, 2^-2 to 2^0, mantissa
  }
  return r;
}

Read read(Glm53Model& m, const Glm53Config& cfg, const Glm53Stage& st, const std::vector<int>& ids, int piece, int steps) {
  const int T = int(ids.size()), V = cfg.vocab;
  const size_t row = size_t(4) * cfg.hidden;
  Read out;
  out.rows.resize((T + steps) * row);
  const auto given = st.embed ? std::vector<uint16_t>() : drawn_rows((T + steps) * row);
  auto* streams = alloc<gpu::bf16>(size_t(piece) * row);
  auto* logits = st.head ? alloc<float>(V) : nullptr;
  int* tok = alloc<int>(piece);
  Glm53Session ses = m.open_session();
  int next = 0;
  const auto run = [&](int pos, int n) {
    const auto start = std::chrono::steady_clock::now();
    if (st.embed) {
      std::vector<int> t(size_t(n), next);
      if (pos < T) std::copy_n(ids.begin() + pos, n, t.begin());
      h2d(tok, t.data(), t.size() * sizeof(int));
      m.embed(tok, n, streams, nullptr);
    } else {
      h2d(streams, given.data() + pos * row, n * row * 2);
    }
    m.forward(streams, n, ses, nullptr);
    if (const char* e = sync_error()) { std::printf("CUDA error at token %d: %s\nFAIL\n", pos, e); std::exit(1); }
    if (pos < T) out.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const auto r = u16(streams, n * row);
    std::copy(r.begin(), r.end(), out.rows.begin() + pos * row);
    if (st.head && pos + n >= T) {
      m.head(streams + size_t(n - 1) * row, 1, logits, nullptr);
      sync_error();
      const auto l = download(logits, V);
      out.logits.insert(out.logits.end(), l.begin(), l.end());
      out.greedy.push_back(next = int(std::max_element(l.begin(), l.end()) - l.begin()));
    }
  };
  for (int pos = 0; pos < T; pos += piece) run(pos, std::min(piece, T - pos));
  for (int k = 0; k < steps; ++k) run(T + k, 1);
  m.close_session(ses);
  free_bytes(streams), free_bytes(tok);
  if (logits) free_bytes(logits);
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 7) {
    std::fprintf(stderr, "usage: %s CKPT_DIR BEGIN END TOKENS bf16|w8 SIZE[,SIZE...] [STEPS]\n", argv[0]);
    return 2;
  }
  const std::string ckpt = argv[1];
  const Glm53Config cfg = Glm53Config::from_file(ckpt + "/config.json");
  const int begin = std::stoi(argv[2]), end = std::stoi(argv[3]), steps = argc > 7 ? std::stoi(argv[7]) : 4;
  const Glm53Stage st{begin ? 1 : 0, begin, end, begin == 0, end == cfg.layers};
  const std::vector<int> ids = prompt(argv[4], cfg.vocab);
  std::vector<int> sizes;
  {
    std::stringstream ss(argv[6]);
    for (std::string t; std::getline(ss, t, ',');) sizes.push_back(std::stoi(t));
  }
  if (ids.empty() || sizes.empty() || *std::min_element(sizes.begin(), sizes.end()) < 1) {
    std::fprintf(stderr, "no tokens, or a piece of no rows\n");
    return 2;
  }
  const Glm53Weights w(ckpt, cfg, st, ragon::glm53_weight_format(argv[5]));
  Glm53Model model(w, *std::max_element(sizes.begin(), sizes.end()), int(ids.size()) + steps);
  std::printf("layers %d-%d of %d, %s, %zu tokens and %d steps, scratch %zu bytes\n", begin, end - 1, cfg.layers, argv[5],
              ids.size(), steps, model.scratch_bytes());
  bool ok = true;
  Read ref;
  for (const int size : sizes) {
    Read r = read(model, cfg, st, ids, size, steps);
    const bool first = ref.rows.empty();
    if (first) ref = r;
    size_t other = 0, at = 0;
    for (size_t i = 0; i < r.rows.size(); ++i)
      if (r.rows[i] != ref.rows[i] && other++ == 0) at = i;
    const bool same = other == 0 && r.greedy == ref.greedy && r.logits.size() == ref.logits.size() &&
                      std::memcmp(r.logits.data(), ref.logits.data(), r.logits.size() * 4) == 0;
    ok &= same;
    std::printf("pieces of %5d: %8.3f s, %7.1f tokens/s, rows %016llx logits %016llx, %zu values differ%s %s\n", size,
                r.seconds, double(ids.size()) / r.seconds, fnv(r.rows.data(), r.rows.size() * 2),
                fnv(r.logits.data(), r.logits.size() * 4), other,
                other ? (", the first in row " + std::to_string(at / (size_t(4) * cfg.hidden))).c_str() : "",
                same ? "ok" : "FAIL");
    std::fflush(stdout);
  }
  std::printf("%s\n", ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}
