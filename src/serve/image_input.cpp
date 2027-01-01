// Images from a request to the tower's input (image_input.hpp).
#include "serve/image_input.hpp"

#include <jpeglib.h>
#include <png.h>
#include <webp/decode.h>

#include "serve/api.hpp"
#include "serve/webp_codes.hpp"
#if !defined(RAGON_BACKEND_HIP) && !defined(RAGON_API_HOST_ONLY)
#define RAGON_NVJPEG  // the CUDA build; every other one decodes JPEGs on the CPU
#include <dlfcn.h>
#include <nvjpeg.h>

#include "backend/device_blocks.hpp"
#include "backend/runtime.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <csetjmp>
#include <cstdio>
#include <cstring>
#include <thread>
#include <utility>

namespace ragon::serve {
namespace {

std::atomic<JpegDecoder> g_jpeg{JpegDecoder::Gpu};

int b64v(unsigned char c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  if (c == '+' || c == '-') return 62;
  if (c == '/' || c == '_') return 63;
  return -1;
}

std::string b64decode(const std::string& s, size_t from, size_t max_bytes) {
  std::string out;
  out.reserve(std::min((s.size() - from) * 3 / 4, max_bytes));  // never grows: a Mac's plan counts max_bytes for the file
  uint32_t acc = 0;
  int bits = 0;
  for (size_t i = from; i < s.size(); ++i) {
    const unsigned char c = s[i];
    if (c == '=') break;
    if (c == '\n' || c == '\r' || c == ' ' || c == '\t') continue;
    const int v = b64v(c);
    if (v < 0) throw ImageError("the image's base64 payload is malformed", "invalid_image");
    acc = (acc << 6) | uint32_t(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      if (out.size() == max_bytes)
        throw ImageError("the image is larger than " + std::to_string(max_bytes >> 20) + " MB", "image_too_large");
      out.push_back(static_cast<char>((acc >> bits) & 0xff));
    }
  }
  return out;
}

bool starts(const std::string& s, const char* p) { return s.rfind(p, 0) == 0; }

// The size a file's header claims, checked before anything is allocated for its pixels: 65 bytes can claim 65,536 x
// 65,536, which decoded is 12.9 GB. Every decoder below calls this right after it has read the header.
bool size_ok(uint64_t w, uint64_t h) {
  return w <= kMaxImageSide && h <= kMaxImageSide && w * h <= kMaxImagePixels;  // both below 2^17: no overflow
}
[[noreturn]] void refuse_size(uint64_t w, uint64_t h) {
  throw ImageError("the image is " + std::to_string(w) + " x " + std::to_string(h) + " pixels; at most " +
                       std::to_string(kMaxImagePixels / 1000000) + " megapixels and " + std::to_string(kMaxImageSide) +
                       " pixels a side are accepted, so send a smaller copy",
                   "invalid_image");
}

// RGBA in img.rgb becomes RGB on white: straight alpha, in the file's own sample space, to the nearest level, so a pixel
// of alpha 255 keeps its bytes. In place: a 120-megapixel picture takes 480 MB, not that and 360 MB of RGB beside it.
void blend_on_white(DecodedImage& img) {
  const size_t n = size_t(img.width) * img.height;
  const uint8_t* in = img.rgb.data();
  uint8_t* out = img.rgb.data();  // never ahead of `in`
  for (size_t i = 0; i < n; ++i, in += 4, out += 3) {
    const int a = in[3];
    for (int c = 0; c < 3; ++c) out[c] = static_cast<uint8_t>((in[c] * a + 255 * (255 - a) + 127) / 255);
  }
  img.rgb.resize(n * 3);
}

// ---- PNG (libpng, low-level: palette and low bit depths expanded, 16 bits to their high byte, grey to RGB,
// transparency of any kind blended onto white; no gamma, and the file's own background colour is not used). ----
struct PngSrc {
  const uint8_t* p;
  size_t n, off;
};
void png_read_mem(png_structp png, png_bytep out, png_size_t len) {
  auto* s = static_cast<PngSrc*>(png_get_io_ptr(png));
  if (s->off + len > s->n) png_error(png, "truncated");
  std::memcpy(out, s->p + s->off, len);
  s->off += len;
}
// What libpng holds for one picture; it goes on every way out, a vector below that finds no memory included.
struct PngReader {
  // Warnings (an sRGB profile on a grey image, ...) are not errors and not worth a line in the server's log.
  png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, [](png_structp, png_const_charp) {});
  png_infop info = png ? png_create_info_struct(png) : nullptr;
  PngReader() = default;
  PngReader(const PngReader&) = delete;
  PngReader& operator=(const PngReader&) = delete;
  ~PngReader() { png_destroy_read_struct(&png, &info, nullptr); }
};
DecodedImage decode_png(const std::string& bytes, bool pixels) {
  const PngReader reader;
  const png_structp png = reader.png;
  const png_infop info = reader.info;
  if (!png || !info) throw std::runtime_error("libpng: out of memory");
  DecodedImage img;
  std::vector<png_bytep> rows;
  if (setjmp(png_jmpbuf(png))) throw ImageError("the PNG image could not be decoded", "invalid_image");
  PngSrc src{reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(), 0};
  png_set_read_fn(png, &src, png_read_mem);
  png_set_user_limits(png, PNG_UINT_31_MAX, PNG_UINT_31_MAX);  // libpng's own limit off: size_ok is the limit
  // Texts are skipped unread: libpng would keep up to a thousand of them, each compressed one opened to up to 8 MB.
  png_set_keep_unknown_chunks(png, PNG_HANDLE_CHUNK_NEVER, reinterpret_cast<png_const_bytep>("tEXt\0zTXt\0iTXt"), 3);
  png_read_info(png, info);
  const uint32_t w = png_get_image_width(png, info), h = png_get_image_height(png, info);
  if (!size_ok(w, h)) refuse_size(w, h);
  img.width = static_cast<int>(w);
  img.height = static_cast<int>(h);
  if (!pixels) return img;
  png_set_expand(png);
  png_set_strip_16(png);
  png_set_gray_to_rgb(png);
  png_set_interlace_handling(png);
  png_read_update_info(png, info);
  const size_t channels = png_get_channels(png, info);  // 4 only where the file has an alpha channel or a tRNS chunk
  const size_t stride = size_t(img.width) * channels;
  if ((channels != 3 && channels != 4) || png_get_rowbytes(png, info) != stride) png_error(png, "unexpected row size");
  img.rgb.resize(stride * img.height);
  rows.resize(img.height);
  for (int y = 0; y < img.height; ++y) rows[y] = img.rgb.data() + y * stride;
  png_read_image(png, rows.data());
  png_read_end(png, nullptr);
  if (channels == 4) blend_on_white(img);  // after every pass of an interlaced file
  return img;
}

// ---- WebP (libwebp: its default decoder, fancy upsampling; transparency blended onto white). ----
static_assert(WEBP_DECODER_ABI_VERSION >= 0x0209,
              "libwebp 1.1 or later: before 1.0.1 a file of one block could ask for the code tables of 65,536");
DecodedImage decode_webp(const std::string& bytes, bool pixels) {
  WebPBitstreamFeatures f;
  const auto* p = reinterpret_cast<const uint8_t*>(bytes.data());
  if (WebPGetFeatures(p, bytes.size(), &f) != VP8_STATUS_OK)
    throw ImageError("the WebP image could not be decoded", "invalid_image");
  if (f.has_animation) throw ImageError("animated WebP images are not supported", "unsupported_image_format");
  if (!size_ok(f.width, f.height)) refuse_size(f.width, f.height);
  DecodedImage img;
  img.width = f.width;
  img.height = f.height;
  if (!pixels) return img;
  const int64_t blocks = WebpCodes::blocks(p, bytes.size(), f.width, f.height);
  if (blocks < 0) throw ImageError("the WebP image could not be decoded", "invalid_image");
  if (blocks > int64_t(kMaxWebpCodeBlocks))
    throw ImageError("the WebP image is cut into more than " + std::to_string(kMaxWebpCodeBlocks) +
                         " blocks with code tables of their own, which take too much memory to decode: save it again as PNG, "
                         "JPEG or a plain WebP",
                     "invalid_image");
  // A lossless file (format 2) can hold alpha while its header says it has none: that bit is only a hint.
  const bool rgba = f.format == 2 || f.has_alpha;
  const int stride = f.width * (rgba ? 4 : 3);
  img.rgb.resize(size_t(stride) * f.height);
  const auto decode = rgba ? WebPDecodeRGBAInto : WebPDecodeRGBInto;
  if (!decode(p, bytes.size(), img.rgb.data(), img.rgb.size(), stride))
    throw ImageError("the WebP image could not be decoded", "invalid_image");
  if (rgba) blend_on_white(img);
  return img;
}

// ---- JPEG on the CPU (libjpeg-turbo with Pillow's settings: ISLOW DCT, fancy upsampling, RGB out). ----
struct JpegErr {
  jpeg_error_mgr mgr;
  jmp_buf jb;
};
void jpeg_fail(j_common_ptr c) { longjmp(reinterpret_cast<JpegErr*>(c->err)->jb, 1); }
// What libjpeg holds for one picture, a progressive file's whole image included; it goes on every way out.
struct JpegReader {
  jpeg_decompress_struct cinfo{};
  JpegReader() = default;
  JpegReader(const JpegReader&) = delete;
  JpegReader& operator=(const JpegReader&) = delete;
  ~JpegReader() { jpeg_destroy_decompress(&cinfo); }
};

#ifdef RAGON_NVJPEG
// ---- JPEG on the GPU (nvJPEG, as torchvision.io.decode_jpeg(device="cuda") in production). ----
// nvJPEG is opened at run time (libnvjpeg.so.13), so a deployment without it (the CUDA base image has none) decodes
// JPEGs on the CPU instead of failing to start; the first failure to open it says so once.
struct Nvjpeg {
  nvjpegHandle_t h = nullptr;
  nvjpegJpegState_t st = nullptr;
  gpu::Stream stream = nullptr;
  bool ok = false;
  decltype(&nvjpegCreateSimple) create = nullptr;
  decltype(&nvjpegJpegStateCreate) state_create = nullptr;
  decltype(&nvjpegGetImageInfo) info = nullptr;
  decltype(&nvjpegDecode) decode = nullptr;
  Nvjpeg() {
    void* lib = dlopen("libnvjpeg.so.13", RTLD_NOW | RTLD_LOCAL);
    if (!lib) lib = dlopen("libnvjpeg.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
      std::fprintf(stderr, "images: nvJPEG not found, JPEGs are decoded on the CPU (libjpeg-turbo)\n");
      return;
    }
    create = reinterpret_cast<decltype(create)>(dlsym(lib, "nvjpegCreateSimple"));
    state_create = reinterpret_cast<decltype(state_create)>(dlsym(lib, "nvjpegJpegStateCreate"));
    info = reinterpret_cast<decltype(info)>(dlsym(lib, "nvjpegGetImageInfo"));
    decode = reinterpret_cast<decltype(decode)>(dlsym(lib, "nvjpegDecode"));
    if (!create || !state_create || !info || !decode) return;
    if (create(&h) != NVJPEG_STATUS_SUCCESS) return;
    if (state_create(h, &st) != NVJPEG_STATUS_SUCCESS) return;
    if (gpu::stream_create(&stream, gpu::kStreamNonBlocking) != gpu::kSuccess) {
      (void)gpu::last_error();  // the CPU decodes; the next check of launches must not see this
      return;
    }
    ok = true;
  }
};
std::mutex g_nvjpeg_mu;

bool decode_jpeg_gpu(const std::string& bytes, DecodedImage& img, bool pixels) {
  std::lock_guard<std::mutex> lock(g_nvjpeg_mu);
  static Nvjpeg nv;
  if (!nv.ok) return false;
  const auto* p = reinterpret_cast<const unsigned char*>(bytes.data());
  int nc = 0;
  nvjpegChromaSubsampling_t sub;
  int w[NVJPEG_MAX_COMPONENT], h[NVJPEG_MAX_COMPONENT];
  if (nv.info(nv.h, p, bytes.size(), &nc, &sub, w, h) != NVJPEG_STATUS_SUCCESS) return false;
  if (!nvjpeg_takes(nc, w, h)) return false;
  if (!size_ok(w[0], h[0])) refuse_size(w[0], h[0]);
  img.width = w[0];
  img.height = h[0];
  if (!pixels) return true;
  const size_t plane = size_t(w[0]) * h[0];
  // Up to 360 MB each, and both free themselves. The host's comes first: it may throw, and nothing is on the stream yet.
  std::vector<uint8_t> planar(plane * 3);
  gpu::DeviceBlocks block;
  void* d = nullptr;
  bool good = block.add(&d, plane * 3) == gpu::kSuccess;
  if (good) {
    nvjpegImage_t out{};
    for (int c = 0; c < 3; ++c) {
      out.channel[c] = static_cast<uint8_t*>(d) + plane * c;
      out.pitch[c] = static_cast<unsigned>(w[0]);
    }
    good = nv.decode(nv.h, nv.st, p, bytes.size(), NVJPEG_OUTPUT_RGB, &out, nv.stream) == NVJPEG_STATUS_SUCCESS &&
           gpu::memcpy_async(planar.data(), d, plane * 3, gpu::kD2H, nv.stream) == gpu::kSuccess;
    // Also after a failure: a part of the work may be queued, and it uses the block.
    good = gpu::stream_sync(nv.stream) == gpu::kSuccess && good;
    block.free_all();
  }
  if (!good) {
    (void)gpu::last_error();  // the CPU decodes; the next check of launches must not see this
    return false;
  }
  img.rgb.resize(plane * 3);
  for (size_t i = 0; i < plane; ++i)
    for (int c = 0; c < 3; ++c) img.rgb[i * 3 + c] = planar[plane * c + i];
  return true;
}
#else
// No nvJPEG on HIP (BACKEND §5.2) nor in a build without the engine (Metal): every JPEG takes the CPU decoder below
// (libjpeg), as a CUDA deployment without libnvjpeg does.
bool decode_jpeg_gpu(const std::string&, DecodedImage&, bool) { return false; }
#endif

uint16_t bf16_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x7fffffu)) return static_cast<uint16_t>((u >> 16) | 0x40);
  u += 0x7fffu + ((u >> 16) & 1u);  // round to nearest even
  return static_cast<uint16_t>(u >> 16);
}

// PyTorch's BicubicFilterFunctor (a = -0.5), with the multiply-adds nvcc contracts.
float bicubic(float x) {
  const float a = -0.5f;
  if (x < 0) x = -x;
  if (x < 1) return std::fmaf(((a + 2) * x - (a + 3)) * x, x, 1.f);
  if (x < 2) return std::fmaf(std::fmaf(x - 5, x, 8.f), x, -4.f) * a;
  return 0.f;
}

// One dimension's spans and normalised weights, as _compute_weights_span and _compute_weights compute them.
struct Taps {
  std::vector<int> min, size;
  std::vector<float> w;  // [out][interp]
  int interp = 0;
};
Taps taps(int in, int out) {
  Taps t;
  const float scale = static_cast<float>(in) / static_cast<float>(out);
  const float support = scale >= 1.f ? (4 * 0.5f) * scale : 4 * 0.5f;
  t.interp = static_cast<int>(std::ceil(support)) * 2 + 1;
  t.min.resize(out);
  t.size.resize(out);
  t.w.assign(size_t(out) * t.interp, 0.f);
  const float invscale = scale >= 1.f ? static_cast<float>(1.0 / scale) : 1.f;
  for (int i = 0; i < out; ++i) {
    const float center = static_cast<float>(scale * (i + 0.5));
    const int xmin = std::max(static_cast<int>(center - support + 0.5), 0);
    const int xsize = std::min(static_cast<int>(center + support + 0.5), in) - xmin;
    t.min[i] = xmin;
    t.size[i] = xsize;
    const float xmin_m_center = static_cast<float>(xmin) - center;
    float total = 0.f;
    float* w = t.w.data() + size_t(i) * t.interp;
    for (int j = 0; j < xsize; ++j) {
      const float v = bicubic((static_cast<float>(j) + xmin_m_center + 0.5f) * invscale);
      w[j] = v;
      total += v;
    }
    if (total != 0.f)
      for (int j = 0; j < xsize; ++j) w[j] /= total;
  }
  return t;
}

template <typename F>
void parallel_rows(int rows, int threads, F f) {
  threads = std::max(1, std::min(threads, rows));
  std::vector<std::thread> pool;
  for (int k = 0; k < threads; ++k)
    pool.emplace_back([&, k] {
      for (int r = k; r < rows; r += threads) f(r);
    });
  for (auto& th : pool) th.join();
}

}  // namespace

std::string image_bytes_from_url(const std::string& url, size_t max_bytes) {
  if (starts(url, "http://") || starts(url, "https://") || starts(url, "file:") || starts(url, "/"))
    throw ImageError("only data: URLs are accepted for images (this server does not fetch URLs or read files)",
                     "image_url_not_supported");
  if (starts(url, "data:")) {
    const size_t comma = url.find(',');
    if (comma == std::string::npos) throw ImageError("the image's data: URL has no payload", "invalid_image");
    const std::string meta = url.substr(5, comma - 5);
    if (meta.find(";base64") == std::string::npos)
      throw ImageError("the image's data: URL is not base64", "invalid_image");
    return b64decode(url, comma + 1, max_bytes);
  }
  return b64decode(url, 0, max_bytes);
}

ImageFormat sniff_image_format(const std::string& b) {
  auto at = [&](size_t i, const char* s) { return b.size() >= i + std::strlen(s) && b.compare(i, std::strlen(s), s) == 0; };
  if (at(0, "\x89PNG\r\n\x1a\n")) return ImageFormat::Png;
  if (b.size() >= 3 && uint8_t(b[0]) == 0xff && uint8_t(b[1]) == 0xd8 && uint8_t(b[2]) == 0xff) return ImageFormat::Jpeg;
  if (at(0, "RIFF") && at(8, "WEBP")) return ImageFormat::Webp;
  if (at(0, "GIF87a") || at(0, "GIF89a")) return ImageFormat::Gif;
  if (at(0, "BM")) return ImageFormat::Bmp;
  if (at(0, "II*") || at(0, "MM\0*")) return ImageFormat::Tiff;
  if (at(4, "ftyp")) return ImageFormat::Heif;
  return ImageFormat::Unknown;
}

const char* image_format_name(ImageFormat f) {
  switch (f) {
    case ImageFormat::Png: return "PNG";
    case ImageFormat::Jpeg: return "JPEG";
    case ImageFormat::Webp: return "WebP";
    case ImageFormat::Gif: return "GIF";
    case ImageFormat::Bmp: return "BMP";
    case ImageFormat::Tiff: return "TIFF";
    case ImageFormat::Heif: return "HEIF/AVIF";
    default: return "unknown";
  }
}

bool nvjpeg_takes(int planes, const int* w, const int* h) {
  if (w[0] <= 0 || h[0] <= 0) return false;
  for (int c = 1; c < planes; ++c)
    if (w[c] > w[0] || h[c] > h[0]) return false;
  return true;
}

void set_jpeg_decoder(JpegDecoder d) { g_jpeg = d; }

DecodedImage decode_jpeg_cpu(const std::string& bytes, bool pixels) {
  JpegErr err;
  JpegReader reader;
  jpeg_decompress_struct& cinfo = reader.cinfo;
  cinfo.err = jpeg_std_error(&err.mgr);
  err.mgr.error_exit = jpeg_fail;
  DecodedImage img;
  if (setjmp(err.jb)) throw ImageError("the JPEG image could not be decoded", "invalid_image");
  jpeg_create_decompress(&cinfo);
  jpeg_mem_src(&cinfo, reinterpret_cast<const unsigned char*>(bytes.data()), bytes.size());
  jpeg_read_header(&cinfo, TRUE);
  // Before jpeg_start_decompress, which allocates a progressive file whole.
  if (const uint32_t w = cinfo.image_width, h = cinfo.image_height; !size_ok(w, h)) refuse_size(w, h);
  if (!pixels) {
    img.width = static_cast<int>(cinfo.image_width);
    img.height = static_cast<int>(cinfo.image_height);
    return img;
  }
  cinfo.out_color_space = JCS_RGB;
  cinfo.dct_method = JDCT_ISLOW;
  cinfo.do_fancy_upsampling = TRUE;
  jpeg_start_decompress(&cinfo);
  img.width = static_cast<int>(cinfo.output_width);
  img.height = static_cast<int>(cinfo.output_height);
  img.rgb.resize(size_t(img.width) * img.height * 3);
  while (cinfo.output_scanline < cinfo.output_height) {
    JSAMPROW row = img.rgb.data() + size_t(cinfo.output_scanline) * img.width * 3;
    jpeg_read_scanlines(&cinfo, &row, 1);
  }
  jpeg_finish_decompress(&cinfo);
  return img;
}

DecodedImage decode_image(const std::string& bytes, bool pixels) {
  const ImageFormat f = sniff_image_format(bytes);
  switch (f) {
    case ImageFormat::Png: return decode_png(bytes, pixels);
    case ImageFormat::Webp: return decode_webp(bytes, pixels);
    case ImageFormat::Jpeg: {
      DecodedImage img;
      // Production sends a JPEG to nvJPEG only when it also ends with EOI (is_jpeg_with_cuda).
      const bool eoi = bytes.size() >= 2 && uint8_t(bytes[bytes.size() - 2]) == 0xff && uint8_t(bytes.back()) == 0xd9;
      if (g_jpeg == JpegDecoder::Gpu && eoi && decode_jpeg_gpu(bytes, img, pixels)) return img;
      return decode_jpeg_cpu(bytes, pixels);
    }
    case ImageFormat::Unknown:
      throw ImageError("the image's format is not recognised (PNG, JPEG and WebP are accepted)", "unsupported_image_format");
    default:
      throw ImageError(std::string(image_format_name(f)) + " images are not accepted (PNG, JPEG and WebP are)",
                       "unsupported_image_format");
  }
}

void smart_resize(int height, int width, int factor, long min_pixels, long max_pixels, int& out_h, int& out_w) {
  if (height < 1 || width < 1) throw ImageError("the image is empty", "invalid_image");
  if (double(std::max(height, width)) / std::min(height, width) > 200)
    throw ImageError("the image's aspect ratio must be smaller than 200", "invalid_image");
  // Python's round(): halves to even (std::nearbyint in the default rounding mode).
  long h_bar = static_cast<long>(std::nearbyint(double(height) / factor)) * factor;
  long w_bar = static_cast<long>(std::nearbyint(double(width) / factor)) * factor;
  if (h_bar * w_bar > max_pixels) {
    const double beta = std::sqrt(double(height) * width / max_pixels);
    h_bar = std::max<long>(factor, static_cast<long>(std::floor(height / beta / factor)) * factor);
    w_bar = std::max<long>(factor, static_cast<long>(std::floor(width / beta / factor)) * factor);
  } else if (h_bar * w_bar < min_pixels) {
    const double beta = std::sqrt(double(min_pixels) / (double(height) * width));
    h_bar = static_cast<long>(std::ceil(height * beta / factor)) * factor;
    w_bar = static_cast<long>(std::ceil(width * beta / factor)) * factor;
  }
  out_h = static_cast<int>(h_bar);
  out_w = static_cast<int>(w_bar);
}

std::vector<uint8_t> resize_bicubic_aa(const uint8_t* rgb, int h, int w, int nh, int nw, int threads) {
  std::vector<uint8_t> out(size_t(3) * nh * nw);
  if (nh == h && nw == w) {
    for (size_t i = 0; i < size_t(h) * w; ++i)
      for (int c = 0; c < 3; ++c) out[size_t(c) * h * w + i] = rgb[i * 3 + c];
    return out;
  }
  const Taps tx = taps(w, nw), ty = taps(h, nh);
  // Horizontal pass: [3][h][nw] in FP32 (the kernel's buffer2 values, which depend only on the row and the output
  // column, so computing them once per row is the kernel's arithmetic).
  std::vector<float> mid(size_t(3) * h * nw);
  parallel_rows(h, threads, [&](int y) {
    for (int ox = 0; ox < nw; ++ox) {
      const int xmin = tx.min[ox], xs = tx.size[ox];
      const float* wx = tx.w.data() + size_t(ox) * tx.interp;
      for (int c = 0; c < 3; ++c) {
        const uint8_t* src = rgb + (size_t(y) * w + xmin) * 3 + c;
        float acc = float(src[0]) * wx[0];
        for (int j = 1; j < xs; ++j) acc = std::fmaf(float(src[size_t(j) * 3]), wx[j], acc);
        mid[(size_t(c) * h + y) * nw + ox] = acc;
      }
    }
  });
  parallel_rows(nh, threads, [&](int oy) {
    const int ymin = ty.min[oy], ys = ty.size[oy];
    const float* wy = ty.w.data() + size_t(oy) * ty.interp;
    for (int c = 0; c < 3; ++c)
      for (int ox = 0; ox < nw; ++ox) {
        const float* col = mid.data() + (size_t(c) * h + ymin) * nw + ox;
        float acc = col[0] * wy[0];
        for (int j = 1; j < ys; ++j) acc = std::fmaf(col[size_t(j) * nw], wy[j], acc);
        acc = std::min(std::max(acc, 0.f), 255.f);
        out[(size_t(c) * nh + oy) * nw + ox] = static_cast<uint8_t>(std::nearbyint(acc));
      }
  });
  return out;
}

uint64_t hash_pixels(const DecodedImage& img) {
  uint64_t h = 1469598103934665603ull;
  auto mix = [&](uint8_t b) {
    h ^= b;
    h *= 1099511628211ull;
  };
  for (int v : {img.width, img.height})
    for (int i = 0; i < 4; ++i) mix(static_cast<uint8_t>(v >> (8 * i)));
  // 8 bytes at a time with a second multiply round, then the tail.
  const uint8_t* p = img.rgb.data();
  const size_t n = img.rgb.size(), words = n / 8;
  for (size_t i = 0; i < words; ++i) {
    uint64_t v;
    std::memcpy(&v, p + 8 * i, 8);
    h = (h ^ v) * 0x9E3779B97F4A7C15ull;
    h ^= h >> 29;
  }
  for (size_t i = words * 8; i < n; ++i) mix(p[i]);
  return h;
}

PreparedImage prepare_image(const DecodedImage& img, const ProcessorConfig& cfg, bool pixels) {
  PreparedImage out;
  int nh = 0, nw = 0;
  smart_resize(img.height, img.width, cfg.factor(), cfg.min_pixels, cfg.max_pixels, nh, nw);
  const int P = cfg.patch, M = cfg.merge, T = cfg.temporal;
  out.grid_h = nh / P;
  out.grid_w = nw / P;
  out.hash = hash_pixels(img);
  if (!pixels) return out;
  const std::vector<uint8_t> chw = resize_bicubic_aa(img.rgb.data(), img.height, img.width, nh, nw);
  const int dim = 3 * T * P * P;
  out.patches.resize(size_t(out.grid_h) * out.grid_w * dim);
  // The normalised value of each uint8 level, once: (x - 127.5) / 127.5 in FP32, then BF16.
  uint16_t lut[256];
  for (int v = 0; v < 256; ++v) lut[v] = bf16_bits((static_cast<float>(v) - 127.5f) / 127.5f);
  const int wh = out.grid_h / M, ww = out.grid_w / M;
  parallel_rows(wh, 8, [&](int bh) {
    for (int bw = 0; bw < ww; ++bw)
      for (int mh = 0; mh < M; ++mh)
        for (int mw = 0; mw < M; ++mw) {
          const size_t p = ((size_t(bh) * ww + bw) * M + mh) * M + mw;
          uint16_t* dst = out.patches.data() + p * dim;
          const int y0 = (bh * M + mh) * P, x0 = (bw * M + mw) * P;
          for (int c = 0; c < 3; ++c)
            for (int t = 0; t < T; ++t)
              for (int py = 0; py < P; ++py)
                for (int px = 0; px < P; ++px)
                  dst[((c * T + t) * P + py) * P + px] = lut[chw[(size_t(c) * nh + y0 + py) * nw + x0 + px]];
        }
  });
  return out;
}

struct ImageRoom::State {
  explicit State(size_t tokens) : free(tokens) {}
  std::mutex mu;
  size_t free;
  std::list<Hold*> line;

  // Grants from the front while it fits. on_grant runs outside the lock: it may end another request's hold.
  void admit() {
    while (true) {
      std::function<void()> call;
      {
        std::lock_guard<std::mutex> l(mu);
        if (line.empty() || line.front()->tokens_ > free) return;
        Hold& h = *line.front();
        line.pop_front();
        free -= h.tokens_;
        h.granted_ = true;
        call = std::move(h.on_grant_);
      }
      call();
    }
  }
};

ImageRoom::ImageRoom(size_t tokens) : s_(std::make_shared<State>(tokens)) {}

ImageRoom::Hold::Hold(std::shared_ptr<State> s, size_t tokens) : s_(std::move(s)), tokens_(tokens) {}

ImageRoom::Hold::~Hold() {
  {
    std::lock_guard<std::mutex> l(s_->mu);
    if (granted_) s_->free += tokens_;
    else s_->line.remove(this);
  }
  s_->admit();
}

bool ImageRoom::enter(size_t tokens, std::function<void()> on_grant, std::shared_ptr<Hold>& hold) {
  std::shared_ptr<Hold> h(new Hold(s_, tokens));  // ends after the lock, also when the line cannot grow
  std::lock_guard<std::mutex> l(s_->mu);
  const bool now = s_->line.empty() && tokens <= s_->free;
  if (now) {
    s_->free -= tokens;
    h->granted_ = true;
  } else {
    s_->line.push_back(h.get());
    h->on_grant_ = std::move(on_grant);
  }
  hold.swap(h);
  return now;
}

namespace {

// One placeholder in the prompt for each picture, and not too many of them.
void check_images(const std::vector<int>& prompt, int image_pad, const std::vector<std::string>& urls) {
  const auto pads = std::count(prompt.begin(), prompt.end(), image_pad);
  if (pads != static_cast<long>(urls.size()))
    throw ImageError("the prompt holds " + std::to_string(pads) + " image placeholders for " + std::to_string(urls.size()) +
                         " images (is <|image_pad|> in the text?)",
                     "invalid_image");
  if (urls.size() > kMaxRequestImages)
    throw ImageError("at most " + std::to_string(kMaxRequestImages) + " images per request", "too_many_images");
}

// The tokens a picture of this size takes: prepare_image's grid.
size_t image_tokens(const DecodedImage& img, const ProcessorConfig& cfg) {
  int nh = 0, nw = 0;
  smart_resize(img.height, img.width, cfg.factor(), cfg.min_pixels, cfg.max_pixels, nh, nw);
  return size_t(nh / cfg.factor()) * (nw / cfg.factor());
}

// Patches and the room they take, given back after them.
struct HeldPatches {
  std::shared_ptr<ImageRoom::Hold> hold;
  std::vector<uint16_t> patches;
};

}  // namespace

void attach_images(std::vector<int>& prompt, int image_pad, const std::vector<std::string>& urls, ImageRegistry& registry,
                   const ProcessorConfig& cfg, std::vector<PromptImage>& images, bool pixels,
                   std::shared_ptr<ImageRoom::Hold> hold) {
  check_images(prompt, image_pad, urls);
  size_t taken = 0;
  std::vector<int> ids;
  std::vector<PromptImage> kept = images;  // so that a refusal keeps none of them, nor the room
  for (const std::string& url : urls) {
    const DecodedImage img = decode_image(image_bytes_from_url(url));
    // The room was measured by the headers. nvJPEG may refuse a file whose header it read, and libjpeg read another size.
    if (hold && (taken += image_tokens(img, cfg)) > hold->tokens())
      throw ImageError("the image is not of the size its header gives", "invalid_image");
    PreparedImage prep = prepare_image(img, cfg, pixels);
    const int id = registry.id_for(prep.hash);
    ids.push_back(id);
    bool known = false;
    for (const PromptImage& p : kept) known = known || p.token == id;
    if (!known) {
      PromptImage pi;
      pi.token = id;
      pi.grid_h = prep.grid_h;
      pi.grid_w = prep.grid_w;
      if (pixels) {
        auto held = std::make_shared<const HeldPatches>(HeldPatches{hold, std::move(prep.patches)});
        pi.patches = {held, &held->patches};
      }
      kept.push_back(std::move(pi));
    }
  }
  std::vector<int> out;
  out.reserve(prompt.size());
  size_t k = 0;
  for (int t : prompt) {
    if (t != image_pad) {
      out.push_back(t);
      continue;
    }
    const int id = ids[k++];
    for (const PromptImage& p : kept)
      if (p.token == id) {
        out.insert(out.end(), p.tokens(), id);
        break;
      }
  }
  prompt.swap(out);
  images.swap(kept);
}

bool admit_images(std::vector<int>& prompt, int image_pad, const std::vector<std::string>& urls, ImageRegistry& registry,
                  const ProcessorConfig& cfg, int max_context, ImageRoom& room, std::shared_ptr<ImageRoom::Hold>& hold,
                  std::function<void()> on_grant, std::vector<PromptImage>& images) {
  if (!hold) {  // else it was called: measured before, and the room is its own
    check_images(prompt, image_pad, urls);
    size_t tokens = 0;
    for (const std::string& url : urls) tokens += image_tokens(decode_image(image_bytes_from_url(url), false), cfg);
    if (const size_t total = prompt.size() - urls.size() + tokens; exceeds_context(total, max_context)) {
      prompt.resize(total, image_pad);
      return true;
    }
    if (!room.enter(tokens, std::move(on_grant), hold)) return false;
  }
  attach_images(prompt, image_pad, urls, registry, cfg, images, true, std::exchange(hold, nullptr));
  return true;
}

int ImageRegistry::id_for(uint64_t hash) {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = ids_.find(hash);
  if (it != ids_.end()) return it->second;
  if (next_ == 0x7fffffff) throw std::runtime_error("image registry exhausted");
  const int id = next_++;
  ids_.emplace(hash, id);
  return id;
}

}  // namespace ragon::serve
