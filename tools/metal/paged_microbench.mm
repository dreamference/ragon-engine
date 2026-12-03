// Paged KV microbench (paged Metal, stage 0, risk R1): the decode attention (attn_gqa6) and the prefill attention
// (attn_flash2_6, layout 0 and the pair layout 1) over a flat cache against the same kernels reading K and V through
// a page table (64-token pages, in-page layout [64][kv head][D] unchanged). Both come from the production
// kernels.metal: the paged copies are made at run time by a fixed text rewrite (one table load per row group in
// decode, one tensor per 64-key block in prefill), so the flat side is exactly what ships.
//
//   build: clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation tools/metal/paged_microbench.mm \
//          -o paged_microbench
//   run:   ./paged_microbench src/backend/metal/kernels.metal [ctx ...]     (default 32768 100000; reps 3)
// Output: the page table kinds identity and shuffled give the flat output bit for bit (checked), then a table of
// median-of-reps GPU time per dispatch. Needs a Metal device, no model weights.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr uint32_t H = 24, KV = 4, D = 256, G = 6, kPage = 64;

struct AttnArgs {
  uint32_t H, KV, D, ldq, qh, pos0, chunk, nchunks;
  float scale;
};
struct PrefAttnArgs {
  uint32_t T, Tp, H, D, ldq, qh, pos0, kvp;
  float scale;
};

[[noreturn]] void die(const char* what, NSError* e = nil) {
  std::fprintf(stderr, "paged_microbench: %s%s%s\n", what, e ? ": " : "", e ? [[e localizedDescription] UTF8String] : "");
  std::exit(2);
}

// Replaces the first occurrence of `from` in `s` by `to`; dies when it is not there (the rewrite is exact or nothing).
void rewrite(std::string& s, const std::string& from, const std::string& to) {
  const size_t at = s.find(from);
  if (at == std::string::npos) die(("kernel text changed, rewrite no longer applies: " + from.substr(0, 60)).c_str());
  s.replace(at, from.size(), to);
}
std::string between(const std::string& s, const std::string& a, const std::string& b) {
  const size_t i = s.find(a);
  const size_t j = i == std::string::npos ? i : s.find(b, i);
  if (j == std::string::npos) die(("kernel text changed: " + a.substr(0, 60)).c_str());
  return s.substr(i, j - i);
}

// The paged kernels: copies of attn_gqa and attn_flash2 with a page table (buffer 7) in the addressing.
std::string paged_source(const std::string& base) {
  std::string gqa = between(base, "template <uint G, bool Q8>\nkernel void attn_gqa(",
                            "template [[host_name(\"attn_gqa6\")]]");
  rewrite(gqa, "kernel void attn_gqa(", "kernel void attn_gqa_pg(");
  rewrite(gqa, "device const float* vs [[buffer(6)]], uint3 tg",
          "device const float* vs [[buffer(6)]], device const uint* pt [[buffer(7)]], uint3 tg");
  rewrite(gqa, "kv_row8<Q8>(kc, ks, min(jb + u, j1 - 1), W,", "kv_row8<Q8>(kc, ks, pg(pt, min(jb + u, j1 - 1)), W,");
  rewrite(gqa, "kv_row8<Q8>(vc, vs, min(jb + u, j1 - 1), W,", "kv_row8<Q8>(vc, vs, pg(pt, min(jb + u, j1 - 1)), W,");
  std::string fl = between(base, "template <uint G, uint BC, bool SPLIT, uint LAY>\nkernel void attn_flash2(",
                           "template [[host_name(\"attn_flash2_6\")]]");
  const std::string T2 = "tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>";
  // pg: a table load and a 64-row tensor per block. pf: the same, the next block's page id loaded one block ahead.
  // pg128: pages of 128 tokens, one 128-row tensor per two blocks, sliced for the 64-key blocks.
  auto make = [&](const std::string& suffix, int mode) {
    std::string k = fl;
    rewrite(k, "kernel void attn_flash2(", "kernel void attn_flash2_" + suffix + "(");
    rewrite(k, "constant uint2& sp [[buffer(6)]], uint2 tg",
            "constant uint2& sp [[buffer(6)]], device const uint* pt [[buffer(7)]], uint2 tg");
    if (mode == 2) {
      rewrite(k, "  auto tP = ", "  auto tK2 = " + T2 + "(kc + kvh * D, dextents<int32_t, 2>(D, 128), array<int32_t, 2>{1, int(kw)});\n"
                                "  auto tV2 = " + T2 + "(vc + kvh * D, dextents<int32_t, 2>(D, 128), array<int32_t, 2>{1, int(kw)});\n  auto tP = ");
      rewrite(k, "auto mK = tK.slice(0, j0);",
              "if ((j0 & 127u) == 0) {\n      tK2 = " + T2 + "(kc + (ulong)pt[j0 >> 7] * (128 * kw) + kvh * D, dextents<int32_t, 2>(D, 128), array<int32_t, 2>{1, int(kw)});\n"
              "      tV2 = " + T2 + "(vc + (ulong)pt[j0 >> 7] * (128 * kw) + kvh * D, dextents<int32_t, 2>(D, 128), array<int32_t, 2>{1, int(kw)});\n    }\n"
              "    auto mK = tK2.slice(0, j0 & 127u);");
      rewrite(k, "auto mV = tV.slice(0, j0);", "auto mV = tV2.slice(0, j0 & 127u);");
    } else {
      const char* pg = mode == 1 ? "pcur" : "pt[j0 >> 6]";
      if (mode == 1) {
        rewrite(k, "  for (uint j0 = jb, it = 0; j0 < je; j0 += BC, ++it) {",
                "  uint pcur = pt[jb >> 6];\n  for (uint j0 = jb, it = 0; j0 < je; j0 += BC, ++it) {\n    const uint pnext = pt[(j0 >> 6) + 1];");
        rewrite(k, "op2.run(tP, mV, cO);", "op2.run(tP, mV, cO);\n    pcur = pnext;");
      }
      rewrite(k, "auto mK = tK.slice(0, j0);", "auto mK = " + T2 + "(kc + (ulong)" + pg + " * (64 * kw) + kvh * D, dextents<int32_t, 2>(D, 64), array<int32_t, 2>{1, int(kw)});");
      rewrite(k, "auto mV = tV.slice(0, j0);", "auto mV = " + T2 + "(vc + (ulong)" + pg + " * (64 * kw) + kvh * D, dextents<int32_t, 2>(D, 64), array<int32_t, 2>{1, int(kw)});");
    }
    return k;
  };
  std::string out = base;
  out += "\ninline uint pg(device const uint* pt, uint j) { return pt[j >> 6] * 64 + (j & 63); }\n";
  out += gqa;
  out += "template [[host_name(\"attn_gqa6_pg\")]] kernel void attn_gqa_pg<6, false>(device const float*, device const "
         "uchar*, device const uchar*, device float*, constant AttnArgs&, device const float*, device const float*, "
         "device const uint*, uint3, uint, uint);\n";
  const char* names[3] = {"pg", "pf", "pg128"};
  for (int m = 0; m < 3; ++m) {
    out += make(names[m], m);
    for (int lay = 0; lay < 2; ++lay)
      out += std::string("template [[host_name(\"attn_flash2_6") + (lay ? "p" : "") + "_" + names[m] + "\")]] kernel void attn_flash2_" + names[m] + "<6, 64, false, " +
             std::to_string(lay) + ">(device bfloat*, device bfloat*, device bfloat*, device float*, constant PrefAttnArgs&, "
             "constant uint&, constant uint2&, device const uint*, uint2, uint, uint, uint);\n";
  }
  return out;
}

uint16_t bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

struct Ctx {
  id<MTLDevice> dev;
  id<MTLCommandQueue> q;
  id<MTLLibrary> lib;
  std::string chip;
  id<MTLComputePipelineState> pipe(const char* name) {
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) die(name);
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p) die(name, err);
    if (p.maxTotalThreadsPerThreadgroup < 256) die("pipeline allows fewer than 256 threads");
    return p;
  }
  id<MTLBuffer> buf(size_t bytes) { return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared]; }
};

struct Paged {  // the flat cache cut into pages of `gran` positions and stored in a random order
  id<MTLBuffer> k, v, pt;
};
struct Cache {  // one layer's K and V flat; the identity table over the flat buffers is the identity paged cache
  id<MTLBuffer> kf, vf, id64, id128;
  Paged sh64, sh128;
  uint32_t pages;  // 64-token pages, even, plus one table entry of slack
};

Paged shuffled(Ctx& c, const Cache& k, uint32_t gran, std::mt19937& rng) {
  const uint32_t n = k.pages * kPage / gran;
  std::vector<uint32_t> sh(n + 1, 0);
  std::iota(sh.begin(), sh.begin() + n, 0u);
  std::shuffle(sh.begin(), sh.begin() + n, rng);
  Paged p{c.buf(k.kf.length), c.buf(k.vf.length), c.buf((n + 1) * 4)};
  std::memcpy([p.pt contents], sh.data(), (n + 1) * 4);
  const size_t pe = size_t(gran) * KV * D;  // page i of the flat cache lives at page sh[i]
  for (uint32_t i = 0; i < n; ++i) {
    std::memcpy((uint16_t*)[p.k contents] + sh[i] * pe, (uint16_t*)[k.kf contents] + i * pe, pe * 2);
    std::memcpy((uint16_t*)[p.v contents] + sh[i] * pe, (uint16_t*)[k.vf contents] + i * pe, pe * 2);
  }
  return p;
}

Cache make_cache(Ctx& c, uint32_t ctx, std::mt19937& rng) {
  Cache k;
  k.pages = ((ctx + kPage - 1) / kPage + 1) / 2 * 2;
  const size_t elems = size_t(k.pages) * kPage * KV * D;
  k.kf = c.buf(elems * 2), k.vf = c.buf(elems * 2);
  std::uniform_real_distribution<float> u(-0.5f, 0.5f);
  uint16_t* a = (uint16_t*)[k.kf contents];
  uint16_t* b = (uint16_t*)[k.vf contents];
  for (size_t i = 0; i < elems; ++i) a[i] = bf16(u(rng)), b[i] = bf16(u(rng));
  std::vector<uint32_t> id(k.pages + 1, 0);
  std::iota(id.begin(), id.begin() + k.pages, 0u);
  k.id64 = c.buf((k.pages + 1) * 4), k.id128 = c.buf((k.pages + 1) * 4);
  std::memcpy([k.id64 contents], id.data(), (k.pages + 1) * 4);
  std::memcpy([k.id128 contents], id.data(), (k.pages / 2 + 1) * 4);
  k.sh64 = shuffled(c, k, 64, rng);
  k.sh128 = shuffled(c, k, 128, rng);
  return k;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// Runs `n` dispatches of one kernel in one command buffer; returns GPU milliseconds per dispatch.
template <class Bind>
double timed(Ctx& c, id<MTLComputePipelineState> p, int n, MTLSize grid, Bind bind) {
  id<MTLCommandBuffer> cb = [c.q commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:p];
  bind(e);
  for (int i = 0; i < n; ++i) {
    [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
  }
  [e endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.error) die("command buffer failed", cb.error);
  return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0 / n;
}

bool same(id<MTLBuffer> a, id<MTLBuffer> b, size_t bytes) { return std::memcmp([a contents], [b contents], bytes) == 0; }

}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    if (argc < 2) die("usage: paged_microbench kernels.metal [ctx ...]");
    std::ifstream f(argv[1]);
    if (!f) die("cannot read kernels.metal");
    std::stringstream ss;
    ss << f.rdbuf();
    std::vector<uint32_t> ctxs;
    for (int i = 2; i < argc; ++i) ctxs.push_back(uint32_t(std::atoi(argv[i])));
    if (ctxs.empty()) ctxs = {32768, 100000};
    setvbuf(stdout, nullptr, _IOLBF, 0);
    Ctx c;
    c.dev = MTLCreateSystemDefaultDevice();
    if (!c.dev) die("no Metal device");
    c.q = [c.dev newCommandQueue];
    c.chip = [[c.dev name] UTF8String];
    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeSafe;
    opts.languageVersion = MTLLanguageVersion4_0;
    NSError* err = nil;
    c.lib = [c.dev newLibraryWithSource:[NSString stringWithUTF8String:paged_source(ss.str()).c_str()] options:opts error:&err];
    if (!c.lib) die("kernel compile", err);
    std::printf("device: %s; median of 3 reps, GPU ms per dispatch, one layer, K and V bf16; d%% against flat\n", c.chip.c_str());
    std::printf("pg64: page 64, table load + 64-row tensor per block; pf64: same, next page id loaded a block ahead;\n"
                "pg128: pages of 128 tokens, one tensor per two blocks. out: paged output (identity and shuffled table) equals flat bit for bit.\n");
    std::printf("%-30s %7s %9s | %9s %6s | %9s %6s | %9s %6s | %s\n", "kernel", "ctx", "flat", "pg64", "d%", "pf64", "d%", "pg128", "d%", "out");
    std::mt19937 rng(7);
    int bad = 0;
    auto pct = [](double a, double b) { return 100 * (a / b - 1); };
    for (uint32_t ctx : ctxs) {
      Cache k = make_cache(c, ctx, rng);
      const uint32_t kvp = (ctx + 63) / 64 * 64;
      std::uniform_real_distribution<float> u(-0.5f, 0.5f);
      // decode: one query row at the last position, keys split in chunks as the engine does (about 32 of them)
      {
        const uint32_t kvlen = ctx, qw = H * 2 * D;
        uint32_t chunk = std::max(64u, (kvlen + 31) / 32);
        chunk = (chunk + 7) / 8 * 8;
        const uint32_t nch = (kvlen + chunk - 1) / chunk;
        AttnArgs a{H, KV, D, qw, 2 * D, ctx - 1, chunk, nch, 1.0f / std::sqrt(float(D))};
        id<MTLBuffer> q = c.buf(qw * 4);
        id<MTLBuffer> o[4];
        for (auto& b : o) b = c.buf(size_t(H) * nch * (2 + D) * 4);
        for (uint32_t i = 0; i < qw; ++i) ((float*)[q contents])[i] = u(rng);
        id<MTLComputePipelineState> pf = c.pipe("attn_gqa6"), pp = c.pipe("attn_gqa6_pg");
        const MTLSize grid = MTLSizeMake(nch, KV, 1);
        auto run = [&](id<MTLComputePipelineState> p, id<MTLBuffer> kk, id<MTLBuffer> vv, id<MTLBuffer> out, id<MTLBuffer> pt) {
          return timed(c, p, 40, grid, [&](id<MTLComputeCommandEncoder> e) {
            [e setBuffer:q offset:0 atIndex:0];
            [e setBuffer:kk offset:0 atIndex:1];
            [e setBuffer:vv offset:0 atIndex:2];
            [e setBuffer:out offset:0 atIndex:3];
            [e setBytes:&a length:sizeof a atIndex:4];
            [e setBuffer:kk offset:0 atIndex:5];
            [e setBuffer:vv offset:0 atIndex:6];
            if (pt) [e setBuffer:pt offset:0 atIndex:7];
          });
        };
        std::vector<double> tf, ti;
        run(pf, k.kf, k.vf, o[0], nil);
        for (int r = 0; r < 3; ++r) {
          tf.push_back(run(pf, k.kf, k.vf, o[0], nil));
          ti.push_back(run(pp, k.kf, k.vf, o[1], k.id64));
        }
        run(pp, k.sh64.k, k.sh64.v, o[2], k.sh64.pt);
        run(pf, k.kf, k.vf, o[3], nil);
        const bool ok = same(o[0], o[1], o[0].length) && same(o[0], o[2], o[0].length);
        const bool det = same(o[0], o[3], o[0].length);
        bad += !ok;
        std::printf("%-30s %7u %9.4f | %9.4f %+5.1f%% | %9s %6s | %9s %6s | %s%s\n", "decode attn_gqa6 (T=1)", ctx, median(tf), median(ti),
                    pct(median(ti), median(tf)), "-", "", "-", "", ok ? "identical" : "DIFFERENT", det ? "" : " (flat not repeatable)");
      }
      // prefill: the last chunk of 2048 rows (the longest attention), both tensor-op layouts; one dispatch a command buffer
      for (int lay = 0; lay < 2; ++lay) {
        const uint32_t T = 2048, Tp = 2048, pos0 = ctx - T;
        PrefAttnArgs a{T, Tp, H, D, H * 2 * D, 2 * D, pos0, kvp, 1.0f / std::sqrt(float(D))};
        id<MTLBuffer> qb = c.buf(size_t(H) * Tp * D * 2);
        id<MTLBuffer> o[6];
        for (auto& b : o) b = c.buf(size_t(T) * H * D * 4);
        uint16_t* qp = (uint16_t*)[qb contents];
        for (size_t i = 0; i < size_t(H) * Tp * D; ++i) qp[i] = bf16(u(rng));
        const std::string base = lay ? "attn_flash2_6p" : "attn_flash2_6";
        id<MTLComputePipelineState> pf = c.pipe(base.c_str()), p64 = c.pipe((base + "_pg").c_str()),
                                    ppf = c.pipe((base + "_pf").c_str()), p128 = c.pipe((base + "_pg128").c_str());
        const MTLSize grid = MTLSizeMake(Tp * G / 64, KV, 1);
        const uint32_t dbg = 0, sp[2] = {0, 0};
        auto run = [&](id<MTLComputePipelineState> p, id<MTLBuffer> kk, id<MTLBuffer> vv, id<MTLBuffer> out, id<MTLBuffer> pt) {
          return timed(c, p, 1, grid, [&](id<MTLComputeCommandEncoder> e) {
            [e setBuffer:qb offset:0 atIndex:0];
            [e setBuffer:kk offset:0 atIndex:1];
            [e setBuffer:vv offset:0 atIndex:2];
            [e setBuffer:out offset:0 atIndex:3];
            [e setBytes:&a length:sizeof a atIndex:4];
            [e setBytes:&dbg length:4 atIndex:5];
            [e setBytes:sp length:8 atIndex:6];
            if (pt) [e setBuffer:pt offset:0 atIndex:7];
          });
        };
        std::vector<double> tf, t64, tpf, t128;
        run(pf, k.kf, k.vf, o[0], nil);
        for (int r = 0; r < 3; ++r) {
          tf.push_back(run(pf, k.kf, k.vf, o[0], nil));
          t64.push_back(run(p64, k.kf, k.vf, o[1], k.id64));
          tpf.push_back(run(ppf, k.kf, k.vf, o[2], k.id64));
          t128.push_back(run(p128, k.kf, k.vf, o[3], k.id128));
        }
        run(p64, k.sh64.k, k.sh64.v, o[4], k.sh64.pt);
        run(p128, k.sh128.k, k.sh128.v, o[5], k.sh128.pt);
        const bool ok = same(o[0], o[1], o[0].length) && same(o[0], o[2], o[0].length) && same(o[0], o[3], o[0].length) &&
                        same(o[0], o[4], o[0].length) && same(o[0], o[5], o[0].length);
        run(pf, k.kf, k.vf, o[1], nil);
        const bool det = same(o[0], o[1], o[0].length);
        bad += !ok && det;  // a layout the GPU does not match (layout 0 on Apple 8) need not repeat; it is not shipped there
        char label[64];
        std::snprintf(label, sizeof label, "prefill %s (T=2048)", base.c_str());
        std::printf("%-30s %7u %9.2f | %9.2f %+5.1f%% | %9.2f %+5.1f%% | %9.2f %+5.1f%% | %s%s\n", label, ctx, median(tf), median(t64),
                    pct(median(t64), median(tf)), median(tpf), pct(median(tpf), median(tf)), median(t128), pct(median(t128), median(tf)),
                    ok ? "identical" : "DIFFERENT", det ? "" : " (flat not repeatable: wrong layout for this GPU)");
      }
    }
    return bad ? 1 : 0;
  }
}
