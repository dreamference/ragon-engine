// A load that is refused one device call: whichever call it is, what the loader throws is std::bad_alloc when memory ran
// out and std::runtime_error for any other failure, nothing it took stays allocated, nothing is freed twice, and the
// runtime keeps no error for the next check. Every load of the engine is run once for each call it makes, with that
// call alone refused and with that call and all after it refused (then waits and copies fail while a load is unwound,
// where a second exception would end the process). No GPU: the linker sends every runtime call here, the device's
// memory is the host's, and no kernel runs.
// The subject `image` does the same to an image's vision pass, in one engine that goes on serving (image_sweep).
// The subject `glm53_stage` first opens conversations: each gets its memory zeroed (conversations).
// The subject `decode` does it to the decoding of a request's picture, with an nvJPEG of the test's own (decode_sweep).
// Usage: SUBJECT CHECKPOINTS_DIR; a subject is a name in subjects() below.
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <jpeglib.h>
#include <nvjpeg.h>
#include <png.h>

#include "advisor/glm53_stage.hpp"
#include "core/drafter.hpp"
#include "core/engine.hpp"
#include "core/glm53_config.hpp"
#include "core/glm53_model.hpp"
#include "core/glm53_weights.hpp"
#include "core/kernels.cuh"
#include "core/model.hpp"
#include "core/safetensors.hpp"
#include "core/vision.hpp"
#include "serve/image_input.hpp"

#ifdef RAGON_LOAD_MEMORY_PACKED
void load_packed_stage();  // load_memory_packed.cu
#endif

namespace {
std::mutex mu;                        // the drafter's roundings and the uploader's readers run on threads
int mallocs = 0;                      // the device allocations asked for, refused ones too
int count = 0, refuse_at = -1;        // the calls that can fail so far; the one refused (-1: none)
bool after_too = false;               // and all after it
bool no_memory = true;                // refused as memory that ran out, or as an invalid value
cudaError_t pending = cudaSuccess;    // the runtime's last error, until it is read
std::string refused, holder;          // the first call refused; the one that left `pending`
std::vector<std::string> names;       // of the calls made, while `naming`
bool naming = false;
int built = -1;                       // the calls a load had made when its object was whole (-1: not told)
std::map<void*, const char*> live;    // what is allocated or created, by kind
std::set<std::string> wrong;          // a free of what is not live
int frees_refused = 0;                // the frees asked for and refused
bool free_reports = false;            // cudaFree frees, and returns an error of earlier work
std::map<void*, size_t> zeroed;       // what was set to zero, by its start
bool decoding = false;                // nvJPEG's work, or a copy after it, may still be on the stream

// Host memory: operator new refused on the thread that armed it, at its call number `host_at`.
thread_local int host_count = 0, host_at = -1;
int host_at_drop = -1;                // host_count at the first event destroyed (-1: none yet)
// This file's own state, under its mutex; what it allocates itself is not the load's and is never refused.
struct State {
  const std::lock_guard<std::mutex> lock{mu};
  const int armed = std::exchange(host_at, -1);
  ~State() { host_at = armed; }
};

bool refuse(const char* name) {
  if (naming) names.push_back(name);
  mallocs += !std::strcmp(name, "cudaMalloc");
  const int i = count++;
  if (refuse_at < 0 || i < refuse_at || (i > refuse_at && !after_too)) return false;
  if (refused.empty()) refused = name;
  return true;
}
cudaError_t call(const char* name) {
  const State state;
  if (!refuse(name)) return cudaSuccess;
  holder = name;
  return pending = no_memory ? cudaErrorMemoryAllocation : cudaErrorInvalidValue;
}
CUresult driver(const char* name) {
  const State state;
  return refuse(name) ? no_memory ? CUDA_ERROR_OUT_OF_MEMORY : CUDA_ERROR_INVALID_VALUE : CUDA_SUCCESS;
}
void hold(void** p, size_t n, const char* kind) {
  *p = std::calloc(1, n ? n : 1);
  const State state;
  live[*p] = kind;
}
template <typename T>
cudaError_t make(const char* name, T** p, size_t n, const char* kind) {
  if (const cudaError_t e = call(name)) return e;
  hold(reinterpret_cast<void**>(p), n, kind);
  return cudaSuccess;
}
// Null is nothing to free for memory, and an error for a stream or an event.
cudaError_t drop(const char* name, void* p, const char* kind, bool null_ok = false) {
  const State state;
  if (!p && null_ok) return cudaSuccess;
  const auto it = live.find(p);
  if (it == live.end() || std::strcmp(it->second, kind)) {
    wrong.insert(std::string(name) + " of " + (it == live.end() ? "nothing live" : it->second));
    return pending = cudaErrorInvalidValue;
  }
  live.erase(it);
  std::free(p);
  return cudaSuccess;
}
// Contents matter for the few values a load reads back; the large tensors here are zeros, as fresh memory is.
constexpr size_t kLarge = size_t(1) << 20;
cudaError_t copy(const char* name, void* d, const void* s, size_t n) {
  if (const cudaError_t e = call(name)) return e;
  if (n < kLarge) std::memcpy(d, s, n);
  return cudaSuccess;
}
cudaError_t fill(const char* name, void* d, int v, size_t n) {
  if (const cudaError_t e = call(name)) return e;
  if (n < kLarge) std::memset(d, v, n);
  const State state;
  if (!v) zeroed[d] = n;
  return cudaSuccess;
}
}  // namespace

void* operator new(size_t n) {
  if (host_at >= 0 && host_count++ == host_at) throw std::bad_alloc();
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }

extern "C" {
cudaError_t __wrap_cudaMalloc(void** p, size_t n) { return make("cudaMalloc", p, n, "device memory"); }
cudaError_t __wrap_cudaFree(void* p) {
  if (decoding) wrong.insert("cudaFree before the stream was waited for");
  const cudaError_t e = drop("cudaFree", p, "device memory", true);
  if (e || !free_reports) return e;
  holder = "cudaFree";
  return pending = cudaErrorInvalidValue;
}
cudaError_t __wrap_cudaHostAlloc(void** p, size_t n, unsigned) { return make("cudaHostAlloc", p, n, "pinned memory"); }
cudaError_t __wrap_cudaFreeHost(void* p) { return drop("cudaFreeHost", p, "pinned memory", true); }
cudaError_t __wrap_cudaMallocFromPoolAsync(void** p, size_t n, cudaMemPool_t, cudaStream_t) {
  return make("cudaMallocFromPoolAsync", p, n, "pool memory");
}
cudaError_t __wrap_cudaFreeAsync(void* p, cudaStream_t) {
  if (const cudaError_t e = call("cudaFreeAsync")) return ++frees_refused, e;
  return drop("cudaFreeAsync", p, "pool memory");
}
cudaError_t __wrap_cudaMemPoolCreate(cudaMemPool_t* p, const cudaMemPoolProps*) {
  return make("cudaMemPoolCreate", p, 1, "pool");
}
cudaError_t __wrap_cudaMemPoolDestroy(cudaMemPool_t p) {
  {  // its memory goes with it
    const State state;
    std::erase_if(live, [](const auto& l) { return !std::strcmp(l.second, "pool memory") && (std::free(l.first), true); });
  }
  return drop("cudaMemPoolDestroy", p, "pool");
}
cudaError_t __wrap_cudaMemPoolSetAttribute(cudaMemPool_t, cudaMemPoolAttr, void*) { return call("cudaMemPoolSetAttribute"); }
cudaError_t __wrap_cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) { return copy("cudaMemcpy", d, s, n); }
cudaError_t __wrap_cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind, cudaStream_t) {
  return copy("cudaMemcpyAsync", d, s, n);
}
cudaError_t __wrap_cudaMemset(void* d, int v, size_t n) { return fill("cudaMemset", d, v, n); }
cudaError_t __wrap_cudaMemsetAsync(void* d, int v, size_t n, cudaStream_t) { return fill("cudaMemsetAsync", d, v, n); }
cudaError_t __wrap_cudaMemGetInfo(size_t* f, size_t* t) {
  *f = size_t(100) << 30, *t = size_t(120) << 30;
  return call("cudaMemGetInfo");
}
cudaError_t __wrap_cudaGetLastError() {
  const State state;
  return std::exchange(pending, cudaSuccess);
}
cudaError_t __wrap_cudaPeekAtLastError() { return pending; }
cudaError_t __wrap_cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) {
  return make("cudaStreamCreateWithFlags", s, 1, "stream");
}
cudaError_t __wrap_cudaStreamCreateWithPriority(cudaStream_t* s, unsigned, int) {
  return make("cudaStreamCreateWithPriority", s, 1, "stream");
}
cudaError_t __wrap_cudaDeviceGetStreamPriorityRange(int* lo, int* hi) {
  *lo = 0, *hi = -1;
  return call("cudaDeviceGetStreamPriorityRange");
}
cudaError_t __wrap_cudaStreamDestroy(cudaStream_t s) { return drop("cudaStreamDestroy", s, "stream"); }
cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t) {
  decoding = false;
  return call("cudaStreamSynchronize");
}
cudaError_t __wrap_cudaDeviceSynchronize() { return call("cudaDeviceSynchronize"); }
cudaError_t __wrap_cudaEventCreate(cudaEvent_t* e) { return make("cudaEventCreate", e, 1, "event"); }
cudaError_t __wrap_cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) {
  return make("cudaEventCreateWithFlags", e, 1, "event");
}
cudaError_t __wrap_cudaEventDestroy(cudaEvent_t e) {
  if (host_at_drop < 0) host_at_drop = host_count;
  return drop("cudaEventDestroy", e, "event");
}
cudaError_t __wrap_cudaEventSynchronize(cudaEvent_t) { return call("cudaEventSynchronize"); }
cudaError_t __wrap_cudaEventRecord(cudaEvent_t, cudaStream_t) { return call("cudaEventRecord"); }
cudaError_t __wrap_cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) {
  *ms = 1;
  return call("cudaEventElapsedTime");
}
cudaError_t __wrap_cudaGetDevice(int* d) {
  *d = 0;
  return cudaSuccess;
}
cudaError_t __wrap_cudaDeviceGetAttribute(int* v, cudaDeviceAttr, int) {
  *v = 48;
  return cudaSuccess;
}
cudaError_t __wrap_cudaFuncSetAttribute(const void*, cudaFuncAttribute, int) { return cudaSuccess; }
cudaError_t __wrap_cudaLaunchKernel(const void*, dim3, dim3, void**, size_t, cudaStream_t) { return call("launch"); }
cudaError_t __wrap___cudaLaunchKernel(cudaKernel_t, dim3, dim3, void**, size_t, cudaStream_t) { return call("launch"); }
cudaError_t __wrap___cudaGetKernel(cudaKernel_t* k, const void*) {
  static int any;
  *k = reinterpret_cast<cudaKernel_t>(&any);
  return cudaSuccess;
}
cudaError_t __wrap_cudaLaunchKernelExC(const cudaLaunchConfig_t*, const void*, void**) { return call("launch"); }
// The one function the code asks the driver for by name: it describes a matrix to a kernel, on the host alone.
static CUresult encode_tiled(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                             const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                             CUtensorMapL2promotion, CUtensorMapFloatOOBfill) {
  return CUDA_SUCCESS;
}
cudaError_t __wrap_cudaGetDriverEntryPointByVersion(const char* name, void** fn, unsigned, unsigned long long,
                                                    cudaDriverEntryPointQueryResult* found) {
  const bool known = !std::strcmp(name, "cuTensorMapEncodeTiled");
  *found = known ? cudaDriverEntryPointSuccess : cudaDriverEntryPointSymbolNotFound;
  *fn = known ? reinterpret_cast<void*>(&encode_tiled) : nullptr;
  return cudaSuccess;
}
CUresult __wrap_cuDeviceGet(CUdevice*, int) { return CUDA_SUCCESS; }
CUresult __wrap_cuDeviceGetDevResource(CUdevice, CUdevResource*, CUdevResourceType) { return driver("cuDeviceGetDevResource"); }
CUresult __wrap_cuDevSmResourceSplitByCount(CUdevResource*, unsigned*, const CUdevResource*, CUdevResource*, unsigned,
                                            unsigned) {
  return driver("cuDevSmResourceSplitByCount");
}
CUresult __wrap_cuDevResourceGenerateDesc(CUdevResourceDesc*, CUdevResource*, unsigned) {
  return driver("cuDevResourceGenerateDesc");
}
CUresult __wrap_cuGreenCtxCreate(CUgreenCtx* g, CUdevResourceDesc, CUdevice, unsigned) {
  if (const CUresult r = driver("cuGreenCtxCreate")) return r;
  hold(reinterpret_cast<void**>(g), 1, "green context");
  return CUDA_SUCCESS;
}
CUresult __wrap_cuGreenCtxDestroy(CUgreenCtx g) {
  return drop("cuGreenCtxDestroy", g, "green context") ? CUDA_ERROR_INVALID_VALUE : CUDA_SUCCESS;
}
CUresult __wrap_cuGreenCtxStreamCreate(CUstream* s, CUgreenCtx, unsigned, int) {
  if (const CUresult r = driver("cuGreenCtxStreamCreate")) return r;
  hold(reinterpret_cast<void**>(s), 1, "stream");
  return CUDA_SUCCESS;
}
CUresult __wrap_cuGetErrorString(CUresult r, const char** s) {
  *s = r == CUDA_ERROR_OUT_OF_MEMORY ? "out of memory" : "invalid argument";
  return CUDA_SUCCESS;
}

// nvJPEG, which the decoder opens by name: every picture is kPicture's size, and red, green and blue are 7, 8 and 9.
static constexpr int kPictureW = 64, kPictureH = 48;
static nvjpegStatus_t fake_create(nvjpegHandle_t*) { return NVJPEG_STATUS_SUCCESS; }
static nvjpegStatus_t fake_state(nvjpegHandle_t, nvjpegJpegState_t*) { return NVJPEG_STATUS_SUCCESS; }
static nvjpegStatus_t fake_info(nvjpegHandle_t, const unsigned char*, size_t, int* planes, nvjpegChromaSubsampling_t*,
                                int* w, int* h) {
  *planes = 3;
  for (int c = 0; c < 3; ++c) w[c] = kPictureW, h[c] = kPictureH;
  return NVJPEG_STATUS_SUCCESS;
}
static nvjpegStatus_t fake_decode(nvjpegHandle_t, nvjpegJpegState_t, const unsigned char*, size_t, nvjpegOutputFormat_t,
                                  nvjpegImage_t* out, cudaStream_t) {
  const State state;
  decoding = true;  // a refused one may have queued a part
  if (refuse("nvjpegDecode")) return NVJPEG_STATUS_EXECUTION_FAILED;
  for (int c = 0; c < 3; ++c) std::memset(out->channel[c], 7 + c, size_t(kPictureW) * kPictureH);
  return NVJPEG_STATUS_SUCCESS;
}
static int nvjpeg_library;
void* __real_dlopen(const char* name, int flags);
void* __wrap_dlopen(const char* name, int flags) {
  return name && std::strstr(name, "libnvjpeg") ? &nvjpeg_library : __real_dlopen(name, flags);
}
void* __real_dlsym(void* lib, const char* name);
void* __wrap_dlsym(void* lib, const char* name) {
  if (lib != &nvjpeg_library) return __real_dlsym(lib, name);
  const std::string f = name;
  return f == "nvjpegCreateSimple"      ? reinterpret_cast<void*>(&fake_create)
         : f == "nvjpegJpegStateCreate" ? reinterpret_cast<void*>(&fake_state)
         : f == "nvjpegGetImageInfo"    ? reinterpret_cast<void*>(&fake_info)
         : f == "nvjpegDecode"          ? reinterpret_cast<void*>(&fake_decode)
                                        : nullptr;
}

// What libpng and libjpeg hold for a picture (a progressive JPEG's whole image) lives as long as these two objects.
png_structp __real_png_create_read_struct(png_const_charp, png_voidp, png_error_ptr, png_error_ptr);
png_structp __wrap_png_create_read_struct(png_const_charp version, png_voidp arg, png_error_ptr error, png_error_ptr warn) {
  const png_structp p = __real_png_create_read_struct(version, arg, error, warn);
  const State state;
  live[p] = "PNG reader";
  return p;
}
void __real_png_destroy_read_struct(png_structpp, png_infopp, png_infopp);
void __wrap_png_destroy_read_struct(png_structpp p, png_infopp info, png_infopp end) {
  live.erase(*p);
  __real_png_destroy_read_struct(p, info, end);
}
void __real_jpeg_CreateDecompress(j_decompress_ptr, int, size_t);
void __wrap_jpeg_CreateDecompress(j_decompress_ptr p, int version, size_t size) {
  __real_jpeg_CreateDecompress(p, version, size);
  const State state;
  live[p] = "JPEG reader";
}
void __real_jpeg_destroy_decompress(j_decompress_ptr);
void __wrap_jpeg_destroy_decompress(j_decompress_ptr p) {
  live.erase(p);
  __real_jpeg_destroy_decompress(p);
}
}

namespace {
struct Subject {
  std::function<void()> load;
  std::string from = {};  // the sweep starts at the first call of this name (what comes before is another subject's)
  std::string calib = {};  // a file that a finished load writes and a refused one must not
};

ragon::EngineOptions engine_options(const std::string& root) {
  ragon::EngineOptions o;
  o.max_context = 1024, o.prefill_chunk = 256;
  o.draft_dir = root + "/drafter", o.draft_block = 8, o.sparse_head_dir = root + "/sparse";
  o.sessions = 2, o.lora_slots = 1, o.side_prefill = 8;
  return o;
}

void fail(const std::string& what);

ragon::EngineOptions image_options() {
  ragon::EngineOptions o;
  o.max_context = 1024, o.prefill_chunk = 256, o.vision = true, o.vision_max_pixels = 1024 * 256, o.vision_cache_mb = 1;
  return o;
}

std::map<std::string, Subject> subjects(const std::string& root) {
  using ragon::Glm53Weights;
  const auto glm53 = [root](const char* dir, ragon::Glm53WeightFormat form, const ragon::Glm53Stage& stage) -> Subject {
    const std::string at = root + dir;
    const auto cfg = ragon::Glm53Config::from_file(at + "/config.json");
    return {[=] { const Glm53Weights w(at, cfg, stage, form); }};
  };
  std::map<std::string, Subject> all;
  all["uploader"] = {[] {  // one matrix by the call that has an uploader of its own, then what grows a scratch
    std::vector<void*> owned;
    struct Free {
      std::vector<void*>& v;
      ~Free() {
        for (void* p : v) (void)cudaFree(p);
      }
    } const free{owned};
    constexpr int N = 4096, K = 4096;
    static const std::vector<uint8_t> values(size_t(N) * K / 2), scales(size_t(N) * K / 16, 0x38);
    ragon::TensorView v, s;
    v.dtype = "U8", v.shape = {N, K / 2}, v.data = values.data(), v.bytes = values.size();
    s.dtype = "F8_E4M3", s.shape = {N, K / 16}, s.data = scales.data(), s.bytes = scales.size();
    size_t bytes = 0;
    (void)ragon::upload_nvfp4(v, s, N, K, &bytes, owned);
    ragon::Uploader up(owned);
    (void)up.scratch(0, 1);
    (void)up.scratch(0, size_t(65) << 20);
    up.put(up.alloc(4096), scales.data(), 4096);
    up.done();
  }};
  all["model"] = {[=] { const ragon::Model m(root + "/target"); }};
  all["drafter"] = {[=] {
    const ragon::DraftModel d(root + "/drafter", true, ragon::round_drafter(root + "/drafter", true));
  }};
#ifdef RAGON_LOAD_MEMORY_PACKED
  all["packed"] = {load_packed_stage};
#endif
  all["vision"] = {[=] { const ragon::VisionTower v(root + "/vision", 1024); }};
  all["engine"] = {[=] {
    const ragon::Engine e(root + "/target", engine_options(root));
    built = count;  // the rest is its destructor's
  }, {}, root + "/calib.json"};
  all["engine_images"] = {[=] {
    const ragon::Engine e(root + "/images", image_options());
    built = count;
  }, "cudaMemPoolCreate"};
  if (std::filesystem::exists(root + "/mtp")) {
    all["glm53_bf16"] = glm53("/mtp", ragon::Glm53WeightFormat::kBf16, {1, 3, 5, false, true, true});
    all["glm53_w8"] = glm53("/mtp", ragon::Glm53WeightFormat::kW8, {1, 3, 5, false, true, true});
    const std::string at = root + "/mtp";
    all["glm53_model"] = {[=] {
      const auto w = Glm53Weights::shape_only(ragon::Glm53Config::from_file(at + "/config.json"), {1, 3, 5, false, true, true});
      ragon::Glm53Model m(w, 16, 64, 4);
      auto s = m.open_session();
      m.close_session(s);
    }};
    // Rule: a loaded stage has the memory of every conversation it plans for. An OPEN that allocates asks a full box
    // for 0.7 GB while it serves; the kernel can then hold back 3 GiB for a while (a raised low watermark).
    all["glm53_stage"] = {[=] {
      ragon::advisor::Glm53StageModel m(at, 3, 4, 16, 64, ragon::Glm53WeightFormat::kBf16, -1, {}, 3, false, 2);
      const int loaded = mallocs;
      m.open(1);
      m.close(1);
      m.open(2);
      m.open(3);
      bool refused_third = false;
      try {
        m.open(4);
      } catch (const std::bad_alloc&) {
        refused_third = !m.knows(4) && m.knows(2) && m.knows(3);
      }
      if (!refused_third) fail("a third conversation on a stage with the memory of two is not refused as memory");
      if (mallocs != loaded) fail("an OPEN allocated device memory " + std::to_string(mallocs - loaded) + " times");
    }};
  }
  return all;
}

int failures = 0;
void fail(const std::string& what) {
  if (++failures <= 12) std::printf("FAIL: %s\n", what.c_str());
}

// One load; "" when it loaded, else the exception's kind. `text` gets its what().
std::string run(const Subject& s, std::string* text) {
  try {
    s.load();
    return "";
  } catch (const std::bad_alloc& x) {
    *text = x.what();
    return "std::bad_alloc";
  } catch (const std::runtime_error& x) {
    *text = x.what();
    return "std::runtime_error";
  } catch (const std::exception& x) {
    *text = x.what();
    return "another exception";
  }
}

// After a load: what it left behind, against the memory the process keeps from the first load on.
void nothing_left(const std::string& when, const std::map<void*, const char*>& kept) {
  std::map<std::string, int> left;
  for (const auto& [p, kind] : live)
    if (!kept.contains(p)) ++left[kind];
  for (const auto& [kind, n] : left) fail(when + ": " + std::to_string(n) + " x " + kind + " still held");
  for (const std::string& w : wrong) fail(when + ": " + w);
  if (pending != cudaSuccess) fail(when + ": the runtime still holds the error of " + holder);
  std::erase_if(live, [&](const auto& l) {
    if (kept.contains(l.first)) return false;
    if (!std::strstr(l.second, "reader")) std::free(l.first);  // a reader is libpng's, or stood on the stack
    return true;
  });
  wrong.clear(), pending = cudaSuccess;
}
// An image whose vision pass is refused one call, device or host: the request throws, both timing events are gone, and
// the next image is served with one embedding held, its own. Each image is larger than the embedding cache, so it evicts
// the one before it: those calls are refused too, and a block lost by a failed image is one too many after the next.
// Counted while the engine lives, since the pool takes its memory with it.
int image_sweep(const std::string& root) {
  ragon::Engine e(root + "/images", image_options());
  ragon::PromptImage im;
  im.token = ragon::kImageTokenBase, im.grid_h = 16, im.grid_w = 32;  // 128 tokens, 1.25 MiB
  im.patches = std::make_shared<const std::vector<uint16_t>>(size_t(16) * 32 * 1536);
  std::string text;
  // A new image as a prompt of its own; the calls are counted, and refused, from its first chunk on.
  const auto serve = [&](int device, bool rest, bool memory, int host) {
    ++im.token;
    std::vector<int> prompt(im.tokens(), im.token);
    prompt.push_back(1);
    const std::vector<ragon::PromptImage> images{im};
    ragon::Engine::PrefillCursor cur = e.begin_prefill(prompt, true, &images);
    const Subject pass{[&] {
      host_count = 0, host_at_drop = -1, host_at = host;
      while (!e.prefill_chunk(cur)) {}
    }};
    if (naming) names.clear();
    count = 0, refuse_at = device, after_too = rest, no_memory = memory, refused.clear();
    const std::string got = run(pass, &text);
    host_at = refuse_at = -1;
    return got;
  };
  const auto held = [](const char* kind) {
    return std::count_if(live.begin(), live.end(), [&](const auto& l) { return !std::strcmp(l.second, kind); });
  };
  if (const std::string got = serve(-1, false, true, -1); !got.empty())
    return std::printf("FAIL: no image: %s %s\n", got.c_str(), text.c_str()), 1;
  auto events = held("event");
  naming = true;
  if (!serve(-1, false, true, INT_MAX).empty()) fail("the second image threw: " + text);
  naming = false;
  // The function's calls end with the reading of its time; its host allocations with its events.
  const int n = int(std::find(names.begin(), names.end(), "cudaEventElapsedTime") - names.begin()) + 1;
  const int hosts = host_at_drop;
  names.resize(std::min(size_t(n), names.size()));
  for (const char* call : {"cudaFreeAsync", "cudaMallocFromPoolAsync", "cudaEventCreate", "cudaEventRecord", "launch",
                           "cudaMemcpyAsync", "cudaEventSynchronize", "cudaEventElapsedTime"})
    if (std::find(names.begin(), names.end(), call) == names.end()) fail(std::string("no such call to refuse: ") + call);
  if (hosts <= 0) fail("no host allocation to refuse");
  std::printf("image: %d calls, %d host allocations\n", n, hosts);
  if (failures) return 1;
  int stranded = 0;  // blocks given back to a device that refused to take them
  const auto one = [&](int device, bool rest, bool memory, int host) {
    frees_refused = 0;
    const std::string got = serve(device, rest, memory, host);
    const std::string when = host >= 0 ? "image, host allocation " + std::to_string(host)
                                       : std::string("image, ") + (memory ? "no memory" : "invalid value") + " at call " +
                                             std::to_string(device) + (rest ? " and after" : "") + " (" + refused + ")";
    const std::string want = memory ? "std::bad_alloc" : "std::runtime_error";
    if (got != want) fail(when + ": " + (got.empty() ? "it was served" : got + " (" + text + ")") + ", want " + want);
    if (const auto left = held("event") - events; left) {
      fail(when + ": " + std::to_string(left) + " x event still held");
      events += left;
    }
    if (pending != cudaSuccess) fail(when + ": the runtime still holds the error of " + holder);
    pending = cudaSuccess;
    // An eviction that is refused keeps its entry, so its block is not lost.
    stranded += frees_refused - (device >= 0 && names[device] == "cudaFreeAsync");
    if (!serve(-1, false, true, -1).empty()) fail(when + ": the next image threw: " + text);
    if (const auto lost = held("pool memory") - 1 - stranded; lost) {
      fail(when + ": " + std::to_string(lost) + " x pool memory lost");
      stranded += int(lost);
    }
    for (const std::string& w : wrong) fail(when + ": " + w);
    wrong.clear();
  };
  for (int i = 0; i < n; ++i)
    for (const bool rest : {false, true})
      for (const bool memory : {true, false}) one(i, rest, memory, -1);
  for (int i = 0; i < hosts; ++i) one(-1, false, true, i);
  std::printf(failures ? "FAILED\n" : "all passed\n");
  return failures != 0;
}

std::string picture_jpeg() {  // progressive: libjpeg holds the whole image while it reads one
  jpeg_compress_struct c;
  jpeg_error_mgr err;
  c.err = jpeg_std_error(&err);
  jpeg_create_compress(&c);
  unsigned char* buf = nullptr;
  unsigned long size = 0;
  jpeg_mem_dest(&c, &buf, &size);
  c.image_width = kPictureW, c.image_height = kPictureH, c.input_components = 3, c.in_color_space = JCS_RGB;
  jpeg_set_defaults(&c);
  jpeg_simple_progression(&c);
  jpeg_start_compress(&c, TRUE);
  std::vector<uint8_t> line(size_t(kPictureW) * 3, 90);
  JSAMPROW row = line.data();
  while (c.next_scanline < c.image_height) jpeg_write_scanlines(&c, &row, 1);
  jpeg_finish_compress(&c);
  std::string out(reinterpret_cast<char*>(buf), size);
  jpeg_destroy_compress(&c);
  std::free(buf);
  return out;
}
std::string picture_png() {
  png_image im{};
  im.version = PNG_IMAGE_VERSION, im.width = kPictureW, im.height = kPictureH, im.format = PNG_FORMAT_RGB;
  const std::vector<uint8_t> px(size_t(kPictureW) * kPictureH * 3, 90);
  png_alloc_size_t size = 0;
  if (!png_image_write_to_memory(&im, nullptr, &size, 0, px.data(), 0, nullptr)) return "";
  std::string out(size, 0);
  if (!png_image_write_to_memory(&im, out.data(), &size, 0, px.data(), 0, nullptr)) return "";
  out.resize(size);
  return out;
}
// A picture whose decoding is refused one call. By the device or by nvJPEG: the CPU's decoder answers with its own
// pixels. By the host's memory: std::bad_alloc. Either way nothing the decoder took is held, on the device or in libpng
// or libjpeg, its device memory went after the stream was waited for, and the runtime keeps no error.
int decode_sweep() {
  using ragon::serve::JpegDecoder;
  const std::string jpeg = picture_jpeg(), png = picture_png();
  const std::vector<uint8_t> by_cpu = ragon::serve::decode_jpeg_cpu(jpeg).rgb;
  std::vector<uint8_t> by_gpu;
  for (int i = 0; i < kPictureW * kPictureH * 3; ++i) by_gpu.push_back(uint8_t(7 + i % 3));
  const std::vector<uint8_t> grey(by_gpu.size(), 90);
  std::string text;
  std::vector<uint8_t> got_px;
  const auto decode = [&](const std::string& bytes, int device, bool rest, bool memory, int host) {
    got_px.clear();
    const Subject one{[&] {
      host_at = host;
      got_px = ragon::serve::decode_image(bytes).rgb;
    }};
    count = 0, refuse_at = device, after_too = rest, no_memory = memory, refused.clear();
    host_count = 0;
    const std::string got = run(one, &text);
    host_at = refuse_at = -1, decoding = false;
    return got;
  };
  ragon::serve::set_jpeg_decoder(JpegDecoder::Gpu);
  // The first one also makes the stream, which the process keeps.
  if (!decode(jpeg, -1, false, true, -1).empty() || got_px != by_gpu) return std::printf("FAIL: no picture: %s\n", text.c_str()), 1;
  const auto kept = live;
  naming = true;
  (void)decode(jpeg, -1, false, true, -1);
  naming = false;
  nothing_left("decode, a whole picture", kept);
  const std::vector<std::string> calls = names;
  if (calls != std::vector<std::string>{"cudaMalloc", "nvjpegDecode", "cudaMemcpyAsync", "cudaStreamSynchronize"})
    fail("decode: not the calls this test refuses");
  for (int i = 0; i < int(calls.size()); ++i)
    for (const bool rest : {false, true})
      for (const bool memory : {true, false}) {
        const std::string got = decode(jpeg, i, rest, memory, -1);
        const std::string when = std::string("decode, ") + (memory ? "no memory" : "invalid value") + " at " + calls[i] +
                                 (rest ? " and after" : "");
        if (refused != calls[i]) fail(when + ": it was not refused");
        if (!got.empty()) fail(when + ": " + got + " (" + text + ")");
        else if (got_px != by_cpu) fail(when + ": not the CPU decoder's picture");
        nothing_left(when, kept);
      }
  free_reports = true;
  if (!decode(jpeg, -1, false, true, -1).empty() || got_px != by_gpu) fail("decode, an error from cudaFree: no picture");
  free_reports = false;
  nothing_left("decode, an error from cudaFree", kept);
  struct Host {
    const char* what;
    JpegDecoder decoder;
    const std::string& bytes;
    const std::vector<uint8_t>& want;
  };
  for (const Host& h : {Host{"JPEG by nvJPEG", JpegDecoder::Gpu, jpeg, by_gpu}, Host{"JPEG by the CPU", JpegDecoder::Cpu, jpeg, by_cpu},
                        Host{"PNG", JpegDecoder::Gpu, png, grey}}) {
    ragon::serve::set_jpeg_decoder(h.decoder);
    for (int i = 0;; ++i) {
      const std::string got = decode(h.bytes, -1, false, true, i);
      const bool reached = host_count > i;
      const std::string when = std::string("decode, ") + h.what + ", host allocation " + std::to_string(i);
      if (reached ? got != "std::bad_alloc" : !got.empty() || got_px != h.want)
        fail(when + ": " + (got.empty() ? "a picture" : got + " (" + text + ")"));
      nothing_left(when, kept);
      if (reached) continue;
      if (i == 0) fail(when + ": no host allocation to refuse");
      std::printf("decode: %s, %d host allocations\n", h.what, i);
      break;
    }
  }
  std::printf(failures ? "FAILED\n" : "all passed\n");
  return failures != 0;
}
// An OPEN hands out session_bytes() of memory, every byte set to zero, at position 0, also after another conversation
// used it: what is left over would go into the next answer. Counted, because the memory of this test is always zero. A
// restored prefix moves the position; no layer of this checkpoint can run, so it is restored on a stage whose state alone
// is the prefix: layer 4 without the draft layer.
void conversations(const std::string& at) {
  for (const int first : {3, 4}) {
    ragon::advisor::Glm53StageModel m(at, first, 4, 16, 64, ragon::Glm53WeightFormat::kBf16, -1, {}, first == 3 ? 3 : 0, true);
    const std::vector<uint8_t> state(m.reuse_state_bytes());
    for (const uint32_t id : {1, 2, 2}) {  // the first one; after one that was closed; in the place of itself
      zeroed.clear();
      m.open(id);
      size_t bytes = 0;
      for (const auto& [p, n] : zeroed) bytes += n;
      const std::string when = "layers " + std::to_string(first) + "-4, conversation " + std::to_string(id);
      if (bytes != m.session_bytes())
        fail(when + ": " + std::to_string(bytes) + " of its " + std::to_string(m.session_bytes()) + " bytes were set to zero");
      if (m.position(id) != 0) return fail(when + ": it starts at position " + std::to_string(m.position(id)));
      if (first == 4) {
        m.reuse_restore(id, {}, int(m.reuse_align()), state.data(), std::vector<uint32_t>(m.reuse_align() + 1));
        if (m.position(id) != m.reuse_align()) fail(when + ": no prefix was restored");
      }
      if (id == 1) m.close(id);
    }
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const std::string name = argv[1], root = argv[2];
  if (name == "engine") {  // the parts of the constructor that only a setting asks for
    ::setenv("RAGON_GDN_FORK", "1", 1);
    ::setenv("RAGON_KV_CALIB", (root + "/calib.json").c_str(), 1);
  }
  if (name == "image") return image_sweep(root);
  if (name == "decode") return decode_sweep();
  const auto all = subjects(root);
  if (!all.contains(name)) return std::printf("no subject %s\n", name.c_str()), 2;
  Subject s = all.at(name);
  std::string text;
  std::filesystem::remove(root + "/calib.json");
  // The first load also makes what the process keeps (static scratch); the second one's calls are the sweep's.
  if (const std::string got = run(s, &text); !got.empty()) return std::printf("FAIL: no load: %s %s\n", got.c_str(), text.c_str()), 1;
  const auto kept = live;
  if (!wrong.empty() || pending != cudaSuccess) fail("the first load: a wrong free, or an error left behind");
  std::filesystem::remove(root + "/calib.json");
  if (name == "glm53_stage") {
    conversations(root + "/mtp");
    nothing_left("the conversations", kept);
  }
  count = 0, naming = true;
  if (!run(s, &text).empty()) fail("the second load threw: " + text);
  naming = false;
  nothing_left("a whole load", kept);
  if (!s.calib.empty() && !std::filesystem::exists(s.calib)) fail("a whole load wrote no calibration");
  std::filesystem::remove(root + "/calib.json");
  const int n = count;
  const int begin = s.from.empty() ? 0 : int(std::find(names.begin(), names.end(), s.from) - names.begin());
  if (begin >= n) fail("no call to refuse");
  const int whole = built < 0 ? n : built;
  // A destructor reports nothing. Its waits: those of a whole object, and the uploader's, which follows the wait that
  // ended the load (that one is refused at its own turn, and must throw) with nothing queued between them.
  const auto destructor = [&](int i) {
    if (i >= whole || names[i] != "cudaStreamSynchronize") return i >= whole;
    int before = i - 1;
    while (before >= 0 && names[before] == "cudaMemcpy") --before;
    return before >= 0 && names[before] == names[i];
  };
  // A load may go on without one device allocation (a weight block is asked for again in halves), never without more.
  const auto one = [&](int i, bool rest, bool memory) {
    count = 0, refuse_at = i, after_too = rest, no_memory = memory, refused.clear();
    const std::string got = run(s, &text);
    refuse_at = -1;
    const std::string when = name + ", " + (memory ? "no memory" : "invalid value") + " at call " + std::to_string(i) +
                             (rest ? " and after" : "") + " (" + refused + ")";
    const std::string want = memory ? "std::bad_alloc" : "std::runtime_error";
    const bool block = text.starts_with("cudaMalloc load block: ") && text.ends_with(" bytes not free");
    if (got.empty() ? !destructor(i) && (rest || refused != "cudaMalloc") : got != want && !(got == "std::bad_alloc" && block))
      fail(when + ": " + (got.empty() ? "it loaded" : got + " (" + text + ")") + ", want " + want);
    if (!got.empty() && !block && text.find(memory ? "out of memory" : "invalid argument") == std::string::npos)
      fail(when + ": the text does not say so: " + text);
    if (!s.calib.empty() && std::filesystem::remove(s.calib) && !got.empty())
      fail(when + ": a refused load wrote its calibration");
    nothing_left(when, kept);
  };
  // The sweep, shared out between processes: the engine's has thousands of loads.
  const int shares = std::clamp(int(std::thread::hardware_concurrency()), 1, 6);
  std::printf("%s: %d calls\n", name.c_str(), n - begin);
  std::fflush(stdout);
  if (std::freopen("/dev/null", "w", stderr) == nullptr) return 2;  // each load's own report
  std::vector<pid_t> children;
  for (int k = 0; k < shares; ++k) {
    const pid_t pid = ::fork();
    if (pid) {
      children.push_back(pid);
      continue;
    }
    if (!s.calib.empty()) ::setenv("RAGON_KV_CALIB", (s.calib += "." + std::to_string(k)).c_str(), 1);
    std::filesystem::remove(s.calib);
    for (int i = begin + k; i < n; i += shares)
      for (const bool rest : {false, true})
        for (const bool memory : {true, false}) one(i, rest, memory);
    if (name == "uploader" && k == 0)  // host memory too: a load holds what it has when `new` throws
      for (int i = 0;; ++i) {
        count = 0, host_count = 0, host_at = i;
        const std::string got = run(s, &text);
        const bool reached = host_count > i;
        host_at = -1;
        const std::string when = "uploader, host allocation " + std::to_string(i);
        if (reached && got != "std::bad_alloc") fail(when + ": " + (got.empty() ? "it loaded" : got));
        nothing_left(when, kept);
        if (!reached) {
          std::printf("uploader: %d host allocations\n", i);
          break;
        }
      }
    std::fflush(stdout);
    ::_exit(failures != 0);
  }
  for (const pid_t pid : children) {
    int status = 0;
    ::waitpid(pid, &status, 0);
    if (WIFSIGNALED(status)) fail("a process of the sweep ended by signal " + std::to_string(WTERMSIG(status)));
    else if (WEXITSTATUS(status)) ++failures;
  }
  std::printf(failures ? "FAILED\n" : "all passed\n");
  return failures != 0;
}
