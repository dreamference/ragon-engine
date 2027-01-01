#pragma once

#include <string>
#include <vector>

namespace ragon {

struct ModelConfig {
  int hidden = 0;            // 5120
  int intermediate = 0;      // 17408
  int layers = 0;            // 64
  int vocab = 0;             // 248320
  int heads = 0;             // 24 query heads (full attention)
  int kv_heads = 0;          // 4
  int head_dim = 0;          // 256
  int rotary_dim = 0;        // head_dim * partial_rotary_factor = 64
  float rope_theta = 0.f;    // 1e7
  float eps = 1e-6f;
  int lin_k_heads = 0;       // 16
  int lin_v_heads = 0;       // 48
  int lin_k_dim = 0;         // 128
  int lin_v_dim = 0;         // 128
  int conv_kernel = 0;       // 4
  std::vector<bool> full_attention;  // per layer
  int eos_token = 0;

  int lin_conv_channels() const { return 2 * lin_k_heads * lin_k_dim + lin_v_heads * lin_v_dim; }
  int lin_value_size() const { return lin_v_heads * lin_v_dim; }
  static ModelConfig from_file(const std::string& config_json);
};

}  // namespace ragon
