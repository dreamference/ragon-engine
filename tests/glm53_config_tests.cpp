// Host-only checks of the GLM-5.3-Flash config and the two-stage split (core/glm53_config.hpp), no GPU, no weights.
// Reads the published config.json and the manifest of all 147,661 tensors checked in under tests/glm53.
#include <cstdio>
#include <fstream>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

#include "core/glm53_config.hpp"

namespace {

int failures = 0;

void expect(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAILED: %s\n", what.c_str());
    ++failures;
  }
}

std::string slurp(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

bool throws(const std::string& text) {
  try {
    ragon::Glm53Config::parse(text);
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string dir = argc > 1 ? argv[1] : "tests/glm53";
  const std::string text = slurp(dir + "/config.json");
  const ragon::Glm53Config c = ragon::Glm53Config::parse(text);

  expect(c.hidden == 4096 && c.layers == 45 && c.mtp_layers == 1 && c.vocab == 154880, "model dims");
  expect(c.hc_mult == 4 && c.hc_sinkhorn_iters == 20, "hyper-connection constants");
  expect(c.kda_layers() == 34 && c.dsa_layers() == 11, "34 KDA + 11 DSA target layers");
  expect(c.experts == 288 && c.experts_per_token == 8 && c.moe_intermediate == 2048, "MoE shape");
  expect(c.mlp[0] == ragon::Glm53Mlp::kDense && c.mlp[2] == ragon::Glm53Mlp::kDense && c.mlp[3] == ragon::Glm53Mlp::kMoe,
         "layers 0-2 dense, 3 MoE");
  for (int l = 0; l < c.layers; ++l) {
    expect((c.mixer[l] == ragon::Glm53Mixer::kDsa) == (l % 4 == 3), "DSA exactly at layers 3, 7, ..., 43");
  }
  expect(c.eos_tokens.size() == 3 && c.eos_tokens[0] == 154820, "three EOS ids");
  expect(c.dense_dsa_context() == 2051, "dense DSA up to 2051 tokens");
  expect(c.eps == 1e-5f && c.kda_gate_lower == -5.f && c.swiglu_limit == 10.f && c.routed_scale == 2.5f, "scalars");

  // A config this engine does not implement is refused, not half-loaded.
  {
    nlohmann::json j = nlohmann::json::parse(text);
    j["text_config"]["qk_rope_head_dim"] = 64;
    expect(throws(j.dump()), "a RoPE dimension is refused");
    j = nlohmann::json::parse(text);
    j["text_config"]["indexer_types"][5] = "shared";
    expect(throws(j.dump()), "a shared indexer layer is refused");
    j = nlohmann::json::parse(text);
    j["text_config"]["layer_types"].erase(0);
    expect(throws(j.dump()), "a short layer_types list is refused");
    j = nlohmann::json::parse(text);
    j["text_config"].erase("hc_mult");
    expect(throws(j.dump()), "a missing field is refused");
  }

  const auto chain = ragon::glm53_stages(c.layers, {8, 21, 33});
  expect(chain.size() == 4 && chain[0].embed && !chain[0].head && chain[3].head && !chain[3].embed &&
         chain[1].layer_begin == 8 && chain[1].layer_end == 21 && chain[2].layer_begin == 21 &&
         chain[2].layer_end == 33 && chain[3].layer_end == c.layers &&
         ragon::glm53_stage_of("model.language_model.layers.21.mlp.gate.weight", chain, c) == 2,
         "four contiguous stages give the boundary layer to its next stage");
  for (const std::vector<int>& cuts : std::vector<std::vector<int>>{{}, {0}, {8, 8}, {8, 5}, {8, c.layers}}) {
    bool refused = false;
    try {
      ragon::glm53_stages(c.layers, cuts);
    } catch (const std::exception&) {
      refused = true;
    }
    expect(refused, "an empty, overlapping or out-of-range split is refused");
  }

  // The weights setting: its two names and nothing else.
  {
    using ragon::Glm53WeightFormat;
    for (Glm53WeightFormat f : {Glm53WeightFormat::kW8, Glm53WeightFormat::kBf16})
      expect(ragon::glm53_weight_format(ragon::glm53_weight_format_name(f)) == f, "a weights setting's name is read back");
    for (const char* bad : {"", "W8", "bf-16"}) {
      bool refused = false;
      try {
        ragon::glm53_weight_format(bad);
      } catch (const std::invalid_argument&) {
        refused = true;
      }
      expect(refused, std::string("weights \"") + bad + "\" is refused");
    }
  }

  // The split at 24: every checkpoint tensor's bytes land on the stage the manifest's (independent) Python split
  // puts them, so the C++ loader and the shard planner agree on what each box reads.
  const auto stages = ragon::glm53_stages(c, 24);
  expect(stages.size() == 2 && stages[0].embed && stages[1].head && stages[1].layer_end == 45, "two stages");
  const nlohmann::json man = nlohmann::json::parse(slurp(dir + "/manifest.json"));
  long long bytes[2] = {0, 0};
  long long skipped = 0;
  for (const auto& row : man["patterns"]) {
    const std::string pat = row["pattern"];
    const long long per = row["bytes"].get<long long>() / row["count"].get<long long>();
    const long long count = row["count"];
    const auto layers = row["layers"].get<std::vector<int>>();
    const long long per_layer = count / static_cast<long long>(layers.size());
    for (int l : layers) {
      std::string name = pat;
      if (l >= 0) name = std::regex_replace(name, std::regex(R"(layers\.L\.)"), "layers." + std::to_string(l) + ".");
      name = std::regex_replace(name, std::regex(R"(experts\.E\.)"), "experts.0.");
      const int s = ragon::glm53_stage_of(name, stages, c);
      if (s < 0) skipped += per * per_layer;
      else bytes[s] += per * per_layer;
    }
  }
  expect(bytes[0] == man["stage_bytes"][0].get<long long>(), "stage 0 bytes equal the manifest's");
  expect(bytes[1] == man["stage_bytes"][1].get<long long>(), "stage 1 bytes equal the manifest's");
  expect(bytes[0] + bytes[1] + skipped == man["bytes"].get<long long>(), "every byte is on a stage or skipped");
  expect(ragon::glm53_stage_of("model.language_model.layers.23.mlp.gate.weight", stages, c) == 0, "layer 23 on 0");
  expect(ragon::glm53_stage_of("model.language_model.layers.24.mlp.gate.weight", stages, c) == 1, "layer 24 on 1");
  expect(ragon::glm53_stage_of("model.language_model.layers.45.eh_proj.weight", stages, c) == 1, "MTP on 1");
  expect(ragon::glm53_stage_of("lm_head.weight", stages, c) == 1, "head on 1");
  bool threw = false;
  try {
    ragon::glm53_stage_of("model.language_model.layers.46.mlp.gate.weight", stages, c);
  } catch (const std::exception&) {
    threw = true;
  }
  expect(threw, "a layer past the MTP layer is an error");

  std::printf("%s (%d failures); stage bytes %lld / %lld\n", failures ? "FAILED" : "ok", failures, bytes[0], bytes[1]);
  return failures ? 1 : 0;
}
