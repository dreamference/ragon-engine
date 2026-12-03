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
  rewrite(fl, "kernel void attn_flash2(", "kernel void attn_flash2_pg(");
  rewrite(fl, "constant uint2& sp [[buffer(6)]], uint2 tg",
          "constant uint2& sp [[buffer(6)]], device const uint* pt [[buffer(7)]], uint2 tg");
  const std::string blk = "(kc + (ulong)pt[j0 >> 6] * (64 * kw) + kvh * D, dextents<int32_t, 2>(D, 64), "
                          "array<int32_t, 2>{1, int(kw)})";
  rewrite(fl, "auto mK = tK.slice(0, j0);", "auto mK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>" + blk + ";");
  rewrite(fl, "auto mV = tV.slice(0, j0);",
          "auto mV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(vc + (ulong)pt[j0 >> 6] * (64 * kw) + "
          "kvh * D, dextents<int32_t, 2>(D, 64), array<int32_t, 2>{1, int(kw)});");
  std::string out = base;
  out += "\ninline uint pg(device const uint* pt, uint j) { return pt[j >> 6] * 64 + (j & 63); }\n";
  out += gqa;
  out += "template [[host_name(\"attn_gqa6_pg\")]] kernel void attn_gqa_pg<6, false>(device const float*, device const "
         "uchar*, device const uchar*, device float*, constant AttnArgs&, device const float*, device const float*, "
         "device const uint*, uint3, uint, uint);\n";
  out += fl;
  for (int lay = 0; lay < 2; ++lay)
    out += std::string("template [[host_name(\"attn_flash2_6") + (lay ? "p" : "") + "_pg\")]] kernel void attn_flash2_pg<6, 64, false, " +
           std::to_string(lay) + ">(device bfloat*, device bfloat*, device bfloat*, device float*, constant PrefAttnArgs&, "
           "constant uint&, constant uint2&, device const uint*, uint2, uint, uint, uint);\n";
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

struct Cache {  // one layer's K and V, flat and paged (identity and shuffled tables)
  id<MTLBuffer> kf, vf, kp, vp, ks, vs, pti, pts;
  uint32_t pages;
};

Cache make_cache(Ctx& c, uint32_t ctx, std::mt19937& rng) {
  Cache k;
  k.pages = (ctx + kPage - 1) / kPage;
  const size_t elems = size_t(k.pages) * kPage * KV * D;
  k.kf = c.buf(elems * 2), k.vf = c.buf(elems * 2), k.kp = c.buf(elems * 2), k.vp = c.buf(elems * 2);
  k.ks = c.buf(elems * 2), k.vs = c.buf(elems * 2);
  std::uniform_real_distribution<float> u(-0.5f, 0.5f);
  uint16_t* a = (uint16_t*)[k.kf contents];
  uint16_t* b = (uint16_t*)[k.vf contents];
  for (size_t i = 0; i < elems; ++i) a[i] = bf16(u(rng)), b[i] = bf16(u(rng));
  std::memcpy([k.kp contents], a, elems * 2);  // identity table: the flat layout
  std::memcpy([k.vp contents], b, elems * 2);
  std::vector<uint32_t> id(k.pages), sh(k.pages);
  std::iota(id.begin(), id.end(), 0u);
  std::iota(sh.begin(), sh.end(), 0u);
  std::shuffle(sh.begin(), sh.end(), rng);
  k.pti = c.buf(k.pages * 4), k.pts = c.buf(k.pages * 4);
  std::memcpy([k.pti contents], id.data(), k.pages * 4);
  std::memcpy([k.pts contents], sh.data(), k.pages * 4);
  const size_t pe = size_t(kPage) * KV * D;  // page i of the flat cache lives at page sh[i] of the shuffled one
  for (uint32_t i = 0; i < k.pages; ++i) {
    std::memcpy((uint16_t*)[k.ks contents] + sh[i] * pe, a + i * pe, pe * 2);
    std::memcpy((uint16_t*)[k.vs contents] + sh[i] * pe, b + i * pe, pe * 2);
  }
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
    std::printf("device: %s, reps 3 (median), GPU ms per dispatch, one layer, K and V bf16\n", c.chip.c_str());
    std::printf("%-26s %8s %10s %10s %8s %10s %8s  %s\n", "kernel", "ctx", "flat", "paged-id", "d%", "paged-shuf", "d%", "output");
    std::mt19937 rng(7);
    int bad = 0;
    for (uint32_t ctx : ctxs) {
      Cache k = make_cache(c, ctx, rng);
      const uint32_t kvp = (ctx + 63) / 64 * 64;
      std::uniform_real_distribution<float> u(-0.5f, 0.5f);
      auto bind5 = [&](id<MTLComputeCommandEncoder> e, id<MTLBuffer> kk, id<MTLBuffer> vv, id<MTLBuffer> q, id<MTLBuffer> o,
                       const void* args, size_t alen, id<MTLBuffer> pt) {
        [e setBuffer:q offset:0 atIndex:0];
        [e setBuffer:kk offset:0 atIndex:1];
        [e setBuffer:vv offset:0 atIndex:2];
        [e setBuffer:o offset:0 atIndex:3];
        [e setBytes:args length:alen atIndex:4];
        if (pt) [e setBuffer:pt offset:0 atIndex:7];
      };
      // decode: one query row at the last position, keys split in chunks as the engine does (about 32 of them)
      {
        const uint32_t kvlen = ctx, qw = H * 2 * D;
        uint32_t chunk = std::max(64u, (kvlen + 31) / 32);
        chunk = (chunk + 7) / 8 * 8;
        const uint32_t nch = (kvlen + chunk - 1) / chunk;
        AttnArgs a{H, KV, D, qw, 2 * D, ctx - 1, chunk, nch, 1.0f / std::sqrt(float(D))};
        id<MTLBuffer> q = c.buf(qw * 4), part = c.buf(size_t(H) * nch * (2 + D) * 4), part2 = c.buf(part.length), part3 = c.buf(part.length);
        for (uint32_t i = 0; i < qw; ++i) ((float*)[q contents])[i] = u(rng);
        id<MTLComputePipelineState> pf = c.pipe("attn_gqa6"), pp = c.pipe("attn_gqa6_pg");
        const MTLSize grid = MTLSizeMake(nch, KV, 1);
        auto run = [&](id<MTLComputePipelineState> p, id<MTLBuffer> kk, id<MTLBuffer> vv, id<MTLBuffer> o, id<MTLBuffer> pt) {
          return timed(c, p, 40, grid, [&](id<MTLComputeCommandEncoder> e) {
            bind5(e, kk, vv, q, o, &a, sizeof a, pt);
            [e setBuffer:kk offset:0 atIndex:5];
            [e setBuffer:vv offset:0 atIndex:6];
          });
        };
        std::vector<double> tf, ti, ts;
        run(pf, k.kf, k.vf, part, nil);  // warm up
        for (int r = 0; r < 3; ++r) {
          tf.push_back(run(pf, k.kf, k.vf, part, nil));
          ti.push_back(run(pp, k.kp, k.vp, part2, k.pti));
          ts.push_back(run(pp, k.ks, k.vs, part3, k.pts));
        }
        const bool ok = same(part, part2, part.length) && same(part, part3, part.length);
        bad += !ok;
        std::printf("%-26s %8u %10.4f %10.4f %+7.1f%% %10.4f %+7.1f%%  %s\n", "decode attn_gqa6 (T=1)", ctx, median(tf), median(ti),
                    100 * (median(ti) / median(tf) - 1), median(ts), 100 * (median(ts) / median(tf) - 1), ok ? "identical" : "DIFFERENT");
      }
      // prefill: the last chunk of 2048 rows, both tensor-op layouts
      for (int lay = 0; lay < 2; ++lay) {
        const uint32_t T = 2048, Tp = 2048, pos0 = ctx - T;
        PrefAttnArgs a{T, Tp, H, D, H * 2 * D, 2 * D, pos0, kvp, 1.0f / std::sqrt(float(D))};
        id<MTLBuffer> qb = c.buf(size_t(H) * Tp * D * 2), o1 = c.buf(size_t(T) * H * D * 4), o2 = c.buf(o1.length), o3 = c.buf(o1.length);
        uint16_t* qp = (uint16_t*)[qb contents];
        for (size_t i = 0; i < size_t(H) * Tp * D; ++i) qp[i] = bf16(u(rng));
        const char* name = lay ? "attn_flash2_6p" : "attn_flash2_6";
        const std::string pgname = std::string(name) + "_pg";
        id<MTLComputePipelineState> pf = c.pipe(name), pp = c.pipe(pgname.c_str());
        const MTLSize grid = MTLSizeMake(Tp * G / 64, KV, 1);
        const uint32_t dbg = 0, sp[2] = {0, 0};
        auto run = [&](id<MTLComputePipelineState> p, id<MTLBuffer> kk, id<MTLBuffer> vv, id<MTLBuffer> o, id<MTLBuffer> pt) {
          return timed(c, p, 3, grid, [&](id<MTLComputeCommandEncoder> e) {
            bind5(e, kk, vv, qb, o, &a, sizeof a, pt);
            [e setBytes:&dbg length:4 atIndex:5];
            [e setBytes:sp length:8 atIndex:6];
          });
        };
        std::vector<double> tf, ti, ts;
        run(pf, k.kf, k.vf, o1, nil);
        for (int r = 0; r < 3; ++r) {
          tf.push_back(run(pf, k.kf, k.vf, o1, nil));
          ti.push_back(run(pp, k.kp, k.vp, o2, k.pti));
          ts.push_back(run(pp, k.ks, k.vs, o3, k.pts));
        }
        const bool ok = same(o1, o2, o1.length) && same(o1, o3, o1.length);
        bad += !ok;
        char label[48];
        std::snprintf(label, sizeof label, "prefill %s (T=2048)", name);
        std::printf("%-26s %8u %10.3f %10.3f %+7.1f%% %10.3f %+7.1f%%  %s\n", label, ctx, median(tf), median(ti),
                    100 * (median(ti) / median(tf) - 1), median(ts), 100 * (median(ts) / median(tf) - 1), ok ? "identical" : "DIFFERENT");
      }
    }
    return bad ? 1 : 0;
  }
}
