// The CPU half of images (specs/DREAMFERENCE_RAGON_ENGINE_VISION.md §20.8): smart_resize against transformers'
// values, data: URLs and format sniffing, the decoders on images encoded here, the resampler's identity and an
// independent reference, the patch order and normalisation, the registry, the expansion of the placeholders, the
// template's placeholders and URL order on both routes, the room for the pictures of all requests, and the M-RoPE table
// against get_rope_index's rule. No GPU and no model; the comparisons with production's own pixels need its image
// (ragon-run --vision-check).
// A server without a vision tower (Metal today) follows the no-image rule: an image in the current user turn is a 400 (a
// dropped image is a made-up answer); one in an earlier turn or a tool output becomes the placeholder text, so a session
// that once held an image goes on. A build without the engine (RAGON_API_HOST_ONLY: Metal, or no CUDA compiler) has the
// pictures' tests where the decoders' libraries are (RAGON_IMAGE_HOST), and never the M-RoPE table, which is the engine's.
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#if !defined(RAGON_API_HOST_ONLY) || defined(RAGON_IMAGE_HOST)
#define RAGON_TEST_PICTURES
#endif
#ifdef RAGON_TEST_PICTURES
#include <jpeglib.h>
#include <png.h>
#include <webp/decode.h>
#include <webp/encode.h>
#if !defined(_WIN32)
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#endif
#ifdef __APPLE__
#include <libproc.h>
#endif
#endif

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "serve/api.hpp"
#include "core/picture_rope.hpp"
#ifdef RAGON_TEST_PICTURES
#include "serve/host_memory.hpp"
#include "serve/image_input.hpp"
#endif

using json = nlohmann::ordered_json;
using namespace ragon::serve;

namespace {

int failures = 0;
void expect(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAIL: %s\n", what.c_str());
  }
}

// Every form the HIP and Metal probes send (rel10-metal-image-refuse, rel10-win-hip-image-refuse; `stream` changes
// nothing in the parse), as a session replays them: the request must be refused, or parse to exactly the prompt of
// the same request with each image part written as the placeholder text by hand.
void test_backend_without_vision(const char* backend) {
  const std::string placeholder = "[image omitted: this build has no image input]";
  const std::string url = "data:image/png;base64,AA==";
  const json chat_part = {{"type", "image_url"}, {"image_url", {{"url", url}}}};
  const json chat_part_str = {{"type", "image_url"}, {"image_url", url}};
  const json response_part = {{"type", "input_image"}, {"image_url", url}, {"detail", "high"}};
  const json ask = {{"type", "text"}, {"text", "Describe this image."}};
  const json rask = {{"type", "input_text"}, {"text", "Describe this image."}};
  const json user = {{"role", "user"}, {"content", "continue"}};
  const json assistant = {{"role", "assistant"}, {"content", "ok"}};
  auto parse = [&backend](const json& items, bool responses, bool stream) {
    json body = {{"model", "m"}, {"stream", stream}};
    body[responses ? "input" : "messages"] = items;
    return responses ? parse_responses_request(body, false, false, backend) : parse_request(body, true, false, backend);
  };
  auto refused = [&](const json& items, bool responses) {
    for (bool stream : {false, true}) {
      try {
        parse(items, responses, stream);
        return false;
      } catch (const std::invalid_argument& e) {
        if (std::string(e.what()) != std::string("images are not supported on the ") + backend + " backend") return false;
      }
    }
    return true;
  };
  // The hand-made twin: every image part becomes a text part holding the placeholder.
  auto by_hand = [&](json items, bool responses) {
    for (json& item : items)
      for (const char* field : {"content", "output"})
        if (item.is_object() && item.contains(field) && item[field].is_array())
          for (json& part : item[field])
            if (part.contains("image_url"))
              part = json{{"type", responses ? "input_text" : "text"}, {"text", placeholder}};
    return items;
  };
  auto omitted = [&](const json& items, bool responses) {
    try {
      const std::string twin = parse(by_hand(items, responses), responses, false).prompt_text;
      for (bool stream : {false, true}) {
        const std::string prompt = parse(items, responses, stream).prompt_text;
        if (prompt != twin || prompt.find(placeholder) == std::string::npos || prompt.find("[image]") != std::string::npos)
          return false;
      }
      return true;
    } catch (const std::invalid_argument&) {  // refused: the session would end here
      return false;
    }
  };
  // A new image in the current user turn: refused, in every part form.
  for (const json& part : {chat_part, chat_part_str})
    expect(refused(json::array({{{"role", "user"}, {"content", json::array({ask, part})}}}), false),
           "no-image build refuses the current chat image");
  expect(refused(json::array({{{"role", "user"}, {"content", json::array({rask, response_part})}}}), true),
         "no-image build refuses the current Responses image");
  expect(refused(json::array({{{"type", "message"}, {"content", json::array({response_part})}}}), true),
         "no-image build refuses a current Responses image without a role (the user's)");
  // Images earlier in the conversation: the placeholder, the turn goes on.
  for (bool responses : {false, true}) {
    const json image = {{"role", "user"}, {"content", json::array({responses ? rask : ask, responses ? response_part : chat_part})}};
    expect(omitted(json::array({image, assistant, user}), responses), "no-image build omits a historical image");
    // A refused paste stays in the agent's history: the next turn must not be refused again.
    expect(omitted(json::array({image, user}), responses), "no-image build omits a refused earlier paste");
    expect(refused(json::array({image, assistant, image}), responses), "a new image after a historical one is refused");
  }
  // Tool outputs, also as the last item (the request right after the tool call).
  const json call = {{"role", "assistant"},
                     {"content", nullptr},
                     {"tool_calls", json::array({{{"id", "t1"}, {"type", "function"}, {"function", {{"name", "shot"}, {"arguments", "{}"}}}}})}};
  const json tool_message = {{"role", "tool"}, {"tool_call_id", "t1"}, {"content", json::array({chat_part})}};
  expect(omitted(json::array({user, call, tool_message}), false), "no-image build omits a chat tool-message image");
  expect(omitted(json::array({user, call, tool_message, user}), false), "no-image build omits an earlier tool-message image");
  const json calls[] = {{{"type", "function_call"}, {"call_id", "c1"}, {"name", "shot"}, {"arguments", "{}"}},
                        {{"type", "custom_tool_call"}, {"call_id", "c1"}, {"name", "shot"}, {"input", ""}}};
  for (const json& tool_call : calls) {
    const std::string kind = tool_call["type"].get<std::string>() + "_output";
    const json output = {{"type", kind}, {"call_id", "c1"}, {"output", json::array({response_part})}};
    expect(omitted(json::array({user, tool_call, output}), true), "no-image build omits a " + kind + " image");
    expect(omitted(json::array({user, tool_call, output, user}), true), "no-image build omits an earlier " + kind + " image");
  }
  // A request without images parses exactly as on a build with no backend named: image-looking text stays text, and
  // an agent turn (tools, a call, a text output) is unchanged.
  const std::string text = "explain image_url and <|image_pad|>";
  const json chat = {{"messages", json::array({{{"role", "user"}, {"content", text}}})}};
  const json response = {{"input", text}};
  expect(parse_request(chat, true, false, backend).prompt_text == parse_request(chat, true).prompt_text,
         "no-image build keeps the text-only chat prompt");
  expect(parse_responses_request(response, false, false, backend).prompt_text == parse_responses_request(response).prompt_text,
         "no-image build keeps the text-only Responses prompt");
  const json agent = {
      {"instructions", "You are a coding agent."},
      {"tools", json::array({{{"type", "function"}, {"name", "exec_command"}, {"description", "run a command"},
                              {"parameters", {{"type", "object"}, {"properties", {{"cmd", {{"type", "string"}}}}}}}}})},
      {"input", json::array({{{"role", "user"}, {"content", json::array({{{"type", "input_text"}, {"text", "size of red.png?"}}})}},
                             {{"type", "function_call"}, {"call_id", "c1"}, {"name", "exec_command"}, {"arguments", "{\"cmd\":\"stat red.png\"}"}},
                             {{"type", "function_call_output"}, {"call_id", "c1"}, {"output", json::array({{{"type", "input_text"}, {"text", "168"}}})}}})}};
  expect(parse_responses_request(agent, false, false, backend).prompt_text == parse_responses_request(agent).prompt_text,
         "no-image build keeps a text-only agent turn's prompt");
}

#ifdef RAGON_TEST_PICTURES
std::string b64(const std::string& bytes) {
  static const char* t = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  size_t i = 0;
  for (; i + 2 < bytes.size(); i += 3) {
    const uint32_t v = (uint8_t(bytes[i]) << 16) | (uint8_t(bytes[i + 1]) << 8) | uint8_t(bytes[i + 2]);
    for (int k = 18; k >= 0; k -= 6) out += t[(v >> k) & 63];
  }
  if (i < bytes.size()) {
    uint32_t v = uint8_t(bytes[i]) << 16;
    if (i + 1 < bytes.size()) v |= uint8_t(bytes[i + 1]) << 8;
    out += t[(v >> 18) & 63];
    out += t[(v >> 12) & 63];
    out += i + 1 < bytes.size() ? t[(v >> 6) & 63] : '=';
    out += '=';
  }
  return out;
}

void png_write_mem(png_structp png, png_bytep data, png_size_t len) {
  static_cast<std::string*>(png_get_io_ptr(png))->append(reinterpret_cast<const char*>(data), len);
}
void png_flush_mem(png_structp) {}
struct PngEncoding {
  int depth = 8;
  int interlace = PNG_INTERLACE_NONE;
  std::vector<png_color> palette;
  std::vector<png_byte> palette_alpha;
  png_color_16* transparent = nullptr;
};

std::string encode_png(const std::vector<uint8_t>& px, int w, int h, int color_type, int channels, PngEncoding enc = {}) {
  std::string out;
  png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  png_infop info = png_create_info_struct(png);
  png_set_write_fn(png, &out, png_write_mem, png_flush_mem);
  png_set_IHDR(png, info, w, h, enc.depth, color_type, enc.interlace, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
  if (!enc.palette.empty()) png_set_PLTE(png, info, enc.palette.data(), static_cast<int>(enc.palette.size()));
  if (!enc.palette_alpha.empty() || enc.transparent)
    png_set_tRNS(png, info, enc.palette_alpha.data(), static_cast<int>(enc.palette_alpha.size()), enc.transparent);
  png_write_info(png, info);
  const size_t stride = (size_t(w) * channels * enc.depth + 7) / 8;
  std::vector<png_bytep> rows(h);
  for (int y = 0; y < h; ++y) rows[y] = const_cast<png_bytep>(px.data() + y * stride);
  png_write_image(png, rows.data());
  png_write_end(png, nullptr);
  png_destroy_write_struct(&png, &info);
  return out;
}

std::string encode_jpeg(const std::vector<uint8_t>& rgb, int w, int h, bool progressive = false) {
  jpeg_compress_struct c;
  jpeg_error_mgr err;
  c.err = jpeg_std_error(&err);
  jpeg_create_compress(&c);
  unsigned char* buf = nullptr;
  unsigned long size = 0;
  jpeg_mem_dest(&c, &buf, &size);
  c.image_width = w;
  c.image_height = h;
  c.input_components = 3;
  c.in_color_space = JCS_RGB;
  jpeg_set_defaults(&c);
  jpeg_set_quality(&c, 90, TRUE);
  if (progressive) jpeg_simple_progression(&c);
  jpeg_start_compress(&c, TRUE);
  while (c.next_scanline < c.image_height) {
    JSAMPROW row = const_cast<JSAMPROW>(rgb.data() + size_t(c.next_scanline) * w * 3);
    jpeg_write_scanlines(&c, &row, 1);
  }
  jpeg_finish_compress(&c);
  std::string out(reinterpret_cast<char*>(buf), size);
  jpeg_destroy_compress(&c);
  free(buf);
  return out;
}

void test_smart_resize() {
  // transformers 5.12.1's smart_resize(h, w, factor=32, min_pixels=65536, max_pixels=16777216), computed in Python.
  const int cases[][4] = {{1080, 1920, 1088, 1920}, {1088, 1920, 1088, 1920}, {768, 1024, 768, 1024}, {48, 48, 256, 256},
                          {80, 80, 256, 256},       {16, 16, 256, 256},       {1, 200, 32, 3648},     {300, 2, 3136, 32},
                          {5000, 5000, 4096, 4096}, {4096, 4096, 4096, 4096}, {4097, 4096, 4096, 4096},
                          {2048, 1250, 2048, 1248}, {1250, 2048, 1248, 2048}, {10000, 300, 9984, 288},
                          {256, 256, 256, 256},     {240, 240, 256, 256},     {272, 272, 256, 256},
                          {208, 2000, 192, 1984},   {1440, 2560, 1440, 2560}, {2160, 3840, 2176, 3840},
                          {6000, 4000, 4992, 3328}, {100, 20000, 96, 20000},  {33, 33, 256, 256},
                          {96, 112, 256, 288},      {1200, 1600, 1216, 1600}, {4032, 3024, 4032, 3008},
                          {255, 255, 256, 256},
                          // halves round to even: 34.5 -> 34, 35.5 -> 36
                          {1104, 1920, 1088, 1920}, {1136, 1920, 1152, 1920}};
  for (const auto& c : cases) {
    int h = 0, w = 0;
    smart_resize(c[0], c[1], 32, 65536, 16777216, h, w);
    expect(h == c[2] && w == c[3], "smart_resize(" + std::to_string(c[0]) + ", " + std::to_string(c[1]) + ") = " +
                                       std::to_string(h) + "x" + std::to_string(w));
  }
  bool threw = false;
  try {
    int h, w;
    smart_resize(17, 4000, 32, 65536, 16777216, h, w);
  } catch (const ImageError&) {
    threw = true;
  }
  expect(threw, "an aspect ratio above 200 is refused");
}

void test_urls_and_formats() {
  expect(image_bytes_from_url("data:image/png;base64," + b64("hello")) == "hello", "data: URL");
  expect(image_bytes_from_url(b64("abc")) == "abc", "bare base64");
  // What a decoded file holds stays within the limit whatever the text around it; 32 bytes are for a string's rounding.
  const std::string blank(4096, ' ');
  const std::string spaced = image_bytes_from_url("data:image/png;base64," + blank + b64("abc") + blank, 64);
  expect(spaced == "abc" && spaced.capacity() <= 64 + 32,
         "base64 with white space: room for the file's limit, not for the text (got " + std::to_string(spaced.capacity()) + ")");
  const std::string full(64, 'x');
  expect(image_bytes_from_url(blank + b64(full), 64) == full, "a file of exactly the limit");
  for (const auto& [text, want] : {std::pair<std::string, std::string>{b64(full + "x"), "image_too_large"},
                                   {b64(full + "xyz") + "!", "image_too_large"},
                                   {"!" + b64(full + "xyz"), "invalid_image"}}) {
    std::string code;
    try {
      image_bytes_from_url(text, 64);
    } catch (const ImageError& e) {
      code = e.code;
    }
    expect(code == want, "a limit of 64 bytes: " + want + " (got " + code + ")");
  }
  for (const char* u : {"https://x/y.png", "http://x", "file:///etc/passwd", "/tmp/a.png"}) {
    std::string code;
    try {
      image_bytes_from_url(u);
    } catch (const ImageError& e) {
      code = e.code;
    }
    expect(code == "image_url_not_supported", std::string("refused: ") + u);
  }
  expect(sniff_image_format("\x89PNG\r\n\x1a\nxxxx") == ImageFormat::Png, "sniff PNG");
  expect(sniff_image_format("\xff\xd8\xff\xe0") == ImageFormat::Jpeg, "sniff JPEG");
  expect(sniff_image_format(std::string("RIFF\0\0\0\0WEBPVP8 ", 16)) == ImageFormat::Webp, "sniff WebP");
  expect(sniff_image_format("GIF89a....") == ImageFormat::Gif, "sniff GIF");
  std::string code;
  try {
    decode_image("GIF89a....");
  } catch (const ImageError& e) {
    code = e.code;
  }
  expect(code == "unsupported_image_format", "GIF refused");
}

constexpr int kAlphaW = 7, kAlphaH = 5;
using Rgb = std::array<uint8_t, 3>;
using Rgba = std::array<uint8_t, 4>;
constexpr std::array<Rgba, 3> kAlphaPixels = {{{13, 61, 94, 0}, {20, 80, 140, 128}, {27, 149, 211, 255}}};
constexpr std::array<png_color, 3> kPalette = {{{13, 61, 94}, {20, 80, 140}, {27, 149, 211}}};

size_t alpha_sample(size_t pixel) {
  // Adjacent rows start at different samples, so a misplaced Adam7 row changes the expected pixels.
  return pixel % kAlphaPixels.size();
}

std::vector<uint8_t> alpha_raster(int channels, int depth = 8) {
  std::vector<uint8_t> px;
  for (size_t i = 0; i < kAlphaW * kAlphaH; ++i) {
    const auto& sample = kAlphaPixels[alpha_sample(i)];
    for (int c = 0; c < channels; ++c) {
      const uint8_t value = channels == 2 && c == 1 ? sample[3] : sample[c];
      px.push_back(value);
      if (depth == 16) px.push_back(value);  // v * 257 has the same normalized value at either depth.
    }
  }
  return px;
}

std::string rgb_text(const Rgb& rgb) {
  return std::to_string(rgb[0]) + "," + std::to_string(rgb[1]) + "," + std::to_string(rgb[2]);
}

void check_pixels(const std::string& name, const std::string& bytes, const std::vector<Rgb>& want,
                  const std::array<int, 3>& tolerance = {}) {
  const DecodedImage decoded = decode_image(bytes);
  const bool shape = decoded.width == kAlphaW && decoded.height == kAlphaH && decoded.rgb.size() == kAlphaW * kAlphaH * 3;
  expect(shape, name + " dimensions and RGB size");
  if (!shape) return;
  const int before = failures;
  for (size_t sample = 0; sample < kAlphaPixels.size(); ++sample) {
    for (size_t i = sample; i < kAlphaW * kAlphaH; i += kAlphaPixels.size()) {
      const Rgb got = {decoded.rgb[i * 3], decoded.rgb[i * 3 + 1], decoded.rgb[i * 3 + 2]};
      const Rgb& expected = want[i % want.size()];
      int worst = 0;
      for (size_t c = 0; c < got.size(); ++c) worst = std::max(worst, std::abs(int(got[c]) - int(expected[c])));
      if (worst <= tolerance[sample]) continue;
      expect(false, name + " RGB sample " + std::to_string(sample) + " at pixel " + std::to_string(i) +
                        " got " + rgb_text(got) + ", want " + rgb_text(expected) +
                        " (tolerance " + std::to_string(tolerance[sample]) + ")");
      break;
    }
  }
  if (failures == before) std::printf("PASS: %s pixels match\n", name.c_str());
}

std::string encode_alpha_webp(bool lossless) {
  const std::vector<uint8_t> rgba = alpha_raster(4);
  WebPConfig cfg;
  WebPPicture pic;
  if (!WebPConfigInit(&cfg) || !WebPPictureInit(&pic)) return {};
  cfg.lossless = lossless;
  cfg.exact = 1;  // Preserve the deliberately nonwhite RGB under alpha zero in VP8L.
  pic.use_argb = lossless;
  pic.width = kAlphaW;
  pic.height = kAlphaH;
  WebPMemoryWriter writer;
  WebPMemoryWriterInit(&writer);
  pic.writer = WebPMemoryWrite;
  pic.custom_ptr = &writer;
  std::string bytes;
  if (WebPPictureImportRGBA(&pic, rgba.data(), kAlphaW * 4) && WebPEncode(&cfg, &pic))
    bytes.assign(reinterpret_cast<const char*>(writer.mem), writer.size);
  WebPPictureFree(&pic);
  WebPMemoryWriterClear(&writer);
  return bytes;
}

uint8_t on_white(uint8_t value, uint8_t alpha) {
  // Straight alpha on white, in sample space, rounded to the nearest 8-bit level.
  return uint8_t((value * alpha + 255 * (255 - alpha) + 127) / 255);
}

void test_alpha_decoders() {
  const std::vector<Rgb> white = {{255, 255, 255}, {137, 167, 197}, {27, 149, 211}};
  const std::vector<Rgb> white_gray = {{255, 255, 255}, {137, 137, 137}, {27, 27, 27}};
  // At alpha 128, round (128 * sample + 127 * 255) / 255 to the nearest integer, allowing one level.
  const std::array<int, 3> rounded = {0, 1, 0};
  const auto rgba = alpha_raster(4);
  check_pixels("PNG RGBA", encode_png(rgba, kAlphaW, kAlphaH, PNG_COLOR_TYPE_RGB_ALPHA, 4), white, rounded);
  check_pixels("PNG gray+alpha", encode_png(alpha_raster(2), kAlphaW, kAlphaH, PNG_COLOR_TYPE_GRAY_ALPHA, 2), white_gray, rounded);
  check_pixels("PNG 16-bit RGBA", encode_png(alpha_raster(4, 16), kAlphaW, kAlphaH, PNG_COLOR_TYPE_RGB_ALPHA, 4, {.depth = 16}),
               white, rounded);
  check_pixels("PNG Adam7 RGBA", encode_png(rgba, kAlphaW, kAlphaH, PNG_COLOR_TYPE_RGB_ALPHA, 4, {.interlace = PNG_INTERLACE_ADAM7}),
               white, rounded);

  std::vector<uint8_t> indices;
  for (size_t i = 0; i < kAlphaW * kAlphaH; ++i) indices.push_back(uint8_t(alpha_sample(i)));
  check_pixels("PNG palette tRNS", encode_png(indices, kAlphaW, kAlphaH, PNG_COLOR_TYPE_PALETTE, 1,
                                             {.palette = {kPalette.begin(), kPalette.end()}, .palette_alpha = {0, 128}}),
               white, rounded);
  png_color_16 key{.red = 13, .green = 61, .blue = 94, .gray = 13};
  check_pixels("PNG RGB tRNS", encode_png(alpha_raster(3), kAlphaW, kAlphaH, PNG_COLOR_TYPE_RGB, 3, {.transparent = &key}),
               {{255, 255, 255}, {20, 80, 140}, {27, 149, 211}});
  check_pixels("PNG gray tRNS", encode_png(alpha_raster(1), kAlphaW, kAlphaH, PNG_COLOR_TYPE_GRAY, 1, {.transparent = &key}),
               {{255, 255, 255}, {20, 20, 20}, {27, 27, 27}});

  // Two-bit samples, four to a byte, the first in the high bits; each row starts on a byte.
  constexpr int kPackedStride = (kAlphaW * 2 + 7) / 8;
  std::vector<uint8_t> packed(kPackedStride * kAlphaH);
  for (int i = 0; i < kAlphaW * kAlphaH; ++i) {
    const int x = i % kAlphaW;
    packed[i / kAlphaW * kPackedStride + x / 4] |= uint8_t(alpha_sample(i) << (6 - x % 4 * 2));
  }
  check_pixels("PNG 2-bit palette tRNS",
               encode_png(packed, kAlphaW, kAlphaH, PNG_COLOR_TYPE_PALETTE, 1,
                          {.depth = 2, .palette = {kPalette.begin(), kPalette.end()}, .palette_alpha = {0, 128}}),
               white, rounded);
  png_color_16 black{};
  check_pixels("PNG 2-bit gray tRNS",
               encode_png(packed, kAlphaW, kAlphaH, PNG_COLOR_TYPE_GRAY, 1, {.depth = 2, .transparent = &black}),
               {{255, 255, 255}, {85, 85, 85}, {170, 170, 170}});

  // The VP8L header's alpha bit (bit 28 after the signature byte) is only a hint: cleared, the samples keep their alpha.
  std::string unmarked = encode_alpha_webp(true);
  const bool simple = unmarked.size() > 24 && unmarked.compare(12, 4, "VP8L") == 0;
  expect(simple, "WebP lossless fixture is a simple VP8L file");
  if (simple) {
    unmarked[24] = char(uint8_t(unmarked[24]) & ~0x10);
    const auto* data = reinterpret_cast<const uint8_t*>(unmarked.data());
    WebPBitstreamFeatures features{};
    std::vector<uint8_t> raw(rgba.size());
    const bool fixture = WebPGetFeatures(data, unmarked.size(), &features) == VP8_STATUS_OK && features.format == 2 &&
                         !features.has_alpha && WebPDecodeRGBAInto(data, unmarked.size(), raw.data(), raw.size(), kAlphaW * 4) &&
                         raw == rgba;
    expect(fixture, "WebP lossless fixture keeps its alpha samples with the hint clear");
    if (fixture) check_pixels("WebP lossless alpha, hint clear", unmarked, white, rounded);
  }

  for (bool lossless : {true, false}) {
    const std::string name = lossless ? "WebP lossless alpha" : "WebP lossy alpha";
    const std::string bytes = encode_alpha_webp(lossless);
    std::array<uint8_t, kAlphaW * kAlphaH * 4> raw{};
    const auto* data = reinterpret_cast<const uint8_t*>(bytes.data());
    WebPBitstreamFeatures features{};
    const bool encoded = WebPGetFeatures(data, bytes.size(), &features) == VP8_STATUS_OK &&
                         features.has_alpha && features.format == (lossless ? 2 : 1) &&
                         WebPDecodeRGBAInto(data, bytes.size(), raw.data(), raw.size(), kAlphaW * 4);
    expect(encoded, name + " fixture has the expected format and decodes as RGBA");
    if (!encoded) continue;
    bool correct = true;
    for (size_t i = 0; i < kAlphaW * kAlphaH; ++i) {
      const Rgba& sample = kAlphaPixels[alpha_sample(i)];
      correct = correct && raw[i * 4 + 3] == sample[3];
      if (lossless)
        for (size_t c = 0; c < 3; ++c) correct = correct && raw[i * 4 + c] == sample[c];
    }
    expect(correct, name + " fixture keeps alpha and lossless hidden RGB");
    if (!correct) continue;
    if (lossless) {
      check_pixels(name, bytes, white, rounded);
      continue;
    }
    // VP8 has spatially varying RGB loss. Compare every position with its straight RGB after compression.
    std::vector<Rgb> want(kAlphaW * kAlphaH);
    for (size_t i = 0; i < want.size(); ++i)
      for (size_t c = 0; c < want[i].size(); ++c) want[i][c] = on_white(raw[i * 4 + c], raw[i * 4 + 3]);
    check_pixels(name, bytes, want, rounded);
  }

  // PNG bKGD and gAMA metadata are ignored: blending stays in sample space on white.
  {
    std::string meta_png;
    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    png_infop info = png_create_info_struct(png);
    png_set_write_fn(png, &meta_png, png_write_mem, png_flush_mem);
    png_set_IHDR(png, info, kAlphaW, kAlphaH, 8, PNG_COLOR_TYPE_RGB_ALPHA, PNG_INTERLACE_NONE,
                 PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_color_16 bg{};
    bg.green = 255;
    png_set_bKGD(png, info, &bg);
    png_set_gAMA(png, info, 1.0);
    png_write_info(png, info);
    std::vector<png_bytep> rows(kAlphaH);
    for (int y = 0; y < kAlphaH; ++y) rows[y] = const_cast<png_bytep>(rgba.data() + size_t(y) * kAlphaW * 4);
    png_write_image(png, rows.data());
    png_write_end(png, nullptr);
    png_destroy_write_struct(&png, &info);
    check_pixels("PNG RGBA ignores bKGD and gAMA", meta_png, white, rounded);
  }

  // Hidden RGB under alpha 0 does not enter hash_pixels or ImageRegistry.
  {
    std::vector<uint8_t> alt = rgba;
    for (size_t i = 0; i < kAlphaW * kAlphaH; ++i)
      if (alt[i * 4 + 3] == 0) {
        alt[i * 4 + 0] = 240;
        alt[i * 4 + 1] = 10;
        alt[i * 4 + 2] = 5;
      }
    const DecodedImage d1 = decode_image(encode_png(rgba, kAlphaW, kAlphaH, PNG_COLOR_TYPE_RGB_ALPHA, 4));
    const DecodedImage d2 = decode_image(encode_png(alt, kAlphaW, kAlphaH, PNG_COLOR_TYPE_RGB_ALPHA, 4));
    ImageRegistry reg;
    const bool same = hash_pixels(d1) == hash_pixels(d2) && reg.id_for(hash_pixels(d1)) == reg.id_for(hash_pixels(d2));
    expect(same, "transparent pixels with different hidden colours share one pixel hash and registry id");
    if (same) std::printf("PASS: transparent hidden colours share hash and registry id\n");
  }
}

// A transparent PNG that ends halfway, after rows were read: the usual error, and no picture.
void test_cut_alpha_png() {
  const int side = 256;
  std::vector<uint8_t> px(size_t(side) * side * 4);
  uint32_t x = 1;
  for (uint8_t& v : px) v = uint8_t((x = x * 1664525u + 1013904223u) >> 24);  // does not compress: many IDAT chunks
  for (const int interlace : {PNG_INTERLACE_NONE, PNG_INTERLACE_ADAM7}) {
    const std::string whole = encode_png(px, side, side, PNG_COLOR_TYPE_RGB_ALPHA, 4, {.interlace = interlace});
    std::string code = "none";
    try {
      decode_image(whole.substr(0, whole.size() / 2));
    } catch (const ImageError& e) {
      code = e.code;
    }
    expect(code == "invalid_image", "cut PNG RGBA, interlace " + std::to_string(interlace) + ": got " + code);
    if (code == "invalid_image") std::printf("PASS: cut PNG RGBA, interlace %d, is refused\n", interlace);
  }
}

void test_opaque_decoders() {
  const auto rgb = alpha_raster(3);
  const std::vector<Rgb> colours = {{13, 61, 94}, {20, 80, 140}, {27, 149, 211}};
  check_pixels("opaque PNG RGB", encode_png(rgb, kAlphaW, kAlphaH, PNG_COLOR_TYPE_RGB, 3), colours);
  check_pixels("opaque PNG gray", encode_png(alpha_raster(1), kAlphaW, kAlphaH, PNG_COLOR_TYPE_GRAY, 1),
               {{13, 13, 13}, {20, 20, 20}, {27, 27, 27}});
  check_pixels("opaque PNG 16-bit RGB", encode_png(alpha_raster(3, 16), kAlphaW, kAlphaH, PNG_COLOR_TYPE_RGB, 3, {.depth = 16}),
               colours);
  check_pixels("opaque PNG Adam7 RGB", encode_png(rgb, kAlphaW, kAlphaH, PNG_COLOR_TYPE_RGB, 3, {.interlace = PNG_INTERLACE_ADAM7}),
               colours);
  std::vector<uint8_t> indices;
  for (size_t i = 0; i < kAlphaW * kAlphaH; ++i) indices.push_back(uint8_t(alpha_sample(i)));
  check_pixels("opaque PNG palette", encode_png(indices, kAlphaW, kAlphaH, PNG_COLOR_TYPE_PALETTE, 1,
                                               {.palette = {kPalette.begin(), kPalette.end()}}), colours);

  uint8_t* out = nullptr;
  const size_t n = WebPEncodeLosslessRGB(rgb.data(), kAlphaW, kAlphaH, kAlphaW * 3, &out);
  expect(n != 0, "opaque WebP fixture encodes");
  if (n != 0) check_pixels("opaque WebP lossless", std::string(reinterpret_cast<char*>(out), n), colours);
  WebPFree(out);

  uint8_t* lossy_out = nullptr;
  const size_t lossy_n = WebPEncodeRGB(rgb.data(), kAlphaW, kAlphaH, kAlphaW * 3, 90.0f, &lossy_out);
  expect(lossy_n != 0, "opaque lossy WebP fixture encodes");
  if (lossy_n != 0) {
    const std::string lossy_bytes(reinterpret_cast<char*>(lossy_out), lossy_n);
    WebPBitstreamFeatures features{};
    std::vector<uint8_t> want_rgb(rgb.size());
    const bool ok = WebPGetFeatures(lossy_out, lossy_n, &features) == VP8_STATUS_OK && features.format == 1 &&
                    !features.has_alpha &&
                    WebPDecodeRGBInto(lossy_out, lossy_n, want_rgb.data(), want_rgb.size(), kAlphaW * 3) != nullptr;
    expect(ok, "opaque lossy WebP fixture has format 1 without alpha");
    if (ok) {
      const DecodedImage got = decode_image(lossy_bytes);
      const bool match = got.width == kAlphaW && got.height == kAlphaH && got.rgb == want_rgb;
      expect(match, "opaque WebP lossy pixels match WebPDecodeRGBInto");
      if (match) std::printf("PASS: opaque WebP lossy pixels match\n");
    }
  }
  WebPFree(lossy_out);

  // The existing CPU JPEG control keeps its bound for the lossy grayscale gradient.
  std::vector<uint8_t> big(size_t(64) * 48 * 3);
  for (size_t i = 0; i < big.size(); ++i) big[i] = uint8_t((i / 3) % 64 * 4);
  const DecodedImage j = decode_image(encode_jpeg(big, 64, 48));
  const bool shape = j.width == 64 && j.height == 48 && j.rgb.size() == big.size();
  expect(shape, "JPEG dimensions and RGB size");
  if (!shape) return;
  int worst = 0;
  for (size_t i = 0; i < big.size(); ++i) worst = std::max(worst, std::abs(int(j.rgb[i]) - int(big[i])));
  expect(worst < 40, "JPEG decodes (worst " + std::to_string(worst) + ")");
  if (worst < 40) std::printf("PASS: opaque JPEG (worst %d)\n", worst);
}

// ---- A picture's size as its header claims it. The files below are small and valid but for the size fields. ----

uint32_t png_crc(const std::string& s, size_t from, size_t n) {
  uint32_t crc = 0xffffffffu;
  for (size_t i = from; i < from + n; ++i) {
    crc ^= uint8_t(s[i]);
    for (int k = 0; k < 8; ++k) crc = (crc >> 1) ^ (crc & 1 ? 0xedb88320u : 0u);
  }
  return ~crc;
}
void put_be(std::string& s, size_t at, uint32_t v, int bytes) {
  for (int k = 0; k < bytes; ++k) s[at + k] = static_cast<char>(v >> (8 * (bytes - 1 - k)));
}

std::string png_claiming(uint32_t w, uint32_t h) {
  std::string s = encode_png(std::vector<uint8_t>(16 * 16 * 3, 90), 16, 16, PNG_COLOR_TYPE_RGB, 3);
  put_be(s, 16, w, 4);  // IHDR: signature 8, length 4, type 4, then the width and the height
  put_be(s, 20, h, 4);
  put_be(s, 29, png_crc(s, 12, 17), 4);
  return s;
}

std::string jpeg_claiming(uint32_t w, uint32_t h, bool progressive) {
  std::string s = encode_jpeg(std::vector<uint8_t>(16 * 16 * 3, 90), 16, 16, progressive);
  size_t at = 2;  // after SOI; each segment is FF, its marker, a 2-byte length
  while (uint8_t(s[at + 1]) != (progressive ? 0xc2 : 0xc0)) at += 2 + (uint8_t(s[at + 2]) << 8 | uint8_t(s[at + 3]));
  put_be(s, at + 5, h, 2);
  put_be(s, at + 7, w, 2);
  return s;
}

std::string webp_claiming(uint32_t w, uint32_t h, bool lossless) {
  const std::vector<uint8_t> px(16 * 16 * 3, 90);
  uint8_t* out = nullptr;
  const size_t n = lossless ? WebPEncodeLosslessRGB(px.data(), 16, 16, 48, &out) : WebPEncodeRGB(px.data(), 16, 16, 48, 80, &out);
  std::string s(reinterpret_cast<char*>(out), n);
  WebPFree(out);
  if (lossless) {  // VP8L: the byte 0x2f at 20, then 14 bits of width - 1 and 14 of height - 1, low bits first
    const uint32_t v = (uint32_t(uint8_t(s[24])) >> 4 << 28) | (h - 1) << 14 | (w - 1);
    for (int k = 0; k < 4; ++k) s[21 + k] = static_cast<char>(v >> (8 * k));
  } else {  // VP8: a 3-byte frame tag at 20 and a 3-byte start code, then both sides in 2 bytes, low byte first
    for (int k = 0; k < 2; ++k) s[26 + k] = static_cast<char>(w >> (8 * k)), s[28 + k] = static_cast<char>(h >> (8 * k));
  }
  return s;
}

// The bits of a lossless WebP, low bits first.
struct Bits {
  std::string s;
  int used = 8;  // of the last byte
  void put(uint32_t v, int n) {
    for (; n > 0; --n, v >>= 1, ++used) {
      if (used == 8) s += '\0', used = 0;
      s.back() = static_cast<char>(uint8_t(s.back()) | (v & 1) << used);
    }
  }
  void zeros() {  // a code for each of green, red, blue, alpha and distance that holds the one symbol 0: no bits a pixel
    for (int k = 0; k < 5; ++k) put(1, 4);
  }
  void high_first(uint32_t v, int n) {  // a symbol's code
    while (n-- > 0) put(v >> n & 1, 1);
  }
  // A code whose first counts[0] symbols have 1 bit, the next counts[1] 2 bits, and so on.
  void code(const std::array<int, 15>& counts) {
    put(15 << 1, 5);  // all 19 lengths of the code for lengths: 1 bit for "repeat", the ninth of the format's order, 5 for 0 to 15
    for (int i = 0; i < 19; ++i) put(i < 2 ? 0 : i == 8 ? 1 : 5, 3);
    put(0, 1);
    for (int len = 1; len <= 15; ++len) {
      int n = counts[len - 1];
      if (n) high_first(16 | len, 5), --n;
      for (; n >= 3; n -= std::min(n, 6)) put(0, 1), put(std::min(n, 6) - 3, 2);
      for (; n > 0; --n) high_first(16 | len, 5);
    }
  }
  // Codes for all symbols of green (with a colour cache of 2^11), red, blue, alpha and distance, whose tables are the
  // largest a complete code can have: 2,704, three of 630 and 410 entries.
  void largest_codes() {
    code({0, 0, 0, 0, 0, 0, 0, 0, 477, 5, 1, 17, 33, 1, 1794});
    for (int k = 0; k < 3; ++k) code({1, 1, 0, 0, 0, 0, 0, 0, 119, 1, 1, 33, 33, 65, 2});
    code({1, 1, 1, 1, 1, 1, 0, 0, 3, 1, 9, 17, 1, 1, 2});
  }
};

// A black lossless WebP whose decoder holds all that a picture of its size can make it hold: two transforms with a value
// for every 4 x 4 pixels, and a group of codes, with the largest colour cache, for every block of 2^`bits` x 2^`bits` pixels,
// 65,536 groups at most. `alpha`: as the alpha of a lossy picture instead, which takes another alpha plane or two, and with the
// largest codes in every group: the last one's table reaches the end of the decoder's room for tables, and it takes as much again.
std::string webp_of_many_codes(uint32_t w, uint32_t h, int bits, bool alpha = false) {
  const uint32_t side = 1u << bits, blocks = (w + side - 1) / side * ((h + side - 1) / side);
  Bits b;
  if (!alpha) b.put(0x2f, 8), b.put(w - 1, 14), b.put(h - 1, 14), b.put(0, 4);
  for (uint32_t transform : {0, 1}) b.put(1 | transform << 1, 7), b.zeros();
  b.put(0, 1);           // no more transforms
  b.put(1 | 11 << 1, 5);  // a colour cache of 2^11
  b.put(1 | uint32_t(bits - 2) << 1, 4);  // the blocks' side; then the number of each one's group, in red and green:
  b.put(0, 1);
  for (int k = 0; k < 2; ++k) {  // 256 symbols of 8 bits each
    b.put(8 << 1, 5);
    for (int i = 0; i < 12; ++i) b.put(i == 11, 3);  // the one length in use is 8, the twelfth of the format's order
    b.put(1 | 3 << 1 | 254 << 4, 12);
  }
  for (int k = 0; k < 3; ++k) b.put(1, 4);
  for (uint32_t i = 0; i < blocks; ++i) b.high_first(i & 0xff, 8), b.high_first(i >> 8 & 0xff, 8);
  for (uint32_t k = 0; k < std::min(blocks, 65536u); ++k) alpha ? b.largest_codes() : b.zeros();
  if (alpha) {
    const auto black = [&] { b.put(0, 9 + 3); };  // symbol 0 of green, red, blue and alpha
    black();
    uint64_t left = uint64_t(w) * h - 1;
    for (; left >= 4096; left -= 4096) b.high_first(279, 9), b.put(1023, 10), b.high_first(2, 2);  // 4,096 times the last pixel
    for (; left > 0; --left) black();
  }
  b.s.append(64, '\0');
  const auto little = [](size_t n, int bytes) {
    std::string s;
    for (int k = 0; k < bytes; ++k) s += static_cast<char>(n >> (8 * k));
    return s;
  };
  const auto chunk = [&](const char* type, const std::string& s) { return type + little(s.size(), 4) + s + std::string(s.size() % 2, '\0'); };
  std::string body = "WEBP";
  if (!alpha) {
    body += chunk("VP8L", b.s);
  } else {
    WebPConfig config;
    WebPPicture pic;
    WebPMemoryWriter out;
    WebPMemoryWriterInit(&out);
    expect(WebPConfigInit(&config) && WebPPictureInit(&pic), "libwebp's encoder");
    config.method = 0;
    pic.width = int(w), pic.height = int(h), pic.writer = WebPMemoryWrite, pic.custom_ptr = &out;
    expect(WebPPictureAlloc(&pic), "room for a picture to encode");
    for (uint32_t y = 0; y < h; ++y) std::memset(pic.y + size_t(y) * pic.y_stride, 90, w);
    for (uint32_t y = 0; y < (h + 1) / 2; ++y)
      for (uint8_t* plane : {pic.u, pic.v}) std::memset(plane + size_t(y) * pic.uv_stride, 128, (w + 1) / 2);
    expect(WebPEncode(&config, &pic), "a lossy WebP is encoded");
    body += chunk("VP8X", little(0x10, 4) + little(w - 1, 3) + little(h - 1, 3)) + chunk("ALPH", '\1' + b.s);
    body.append(reinterpret_cast<const char*>(out.mem) + 12, out.size - 12);  // its chunk, without the file's header
    WebPPictureFree(&pic);
    WebPMemoryWriterClear(&out);
  }
  return "RIFF" + little(body.size(), 4) + body;
}

struct Answer {
  std::string code, text;  // of the ImageError; both empty when the image was taken, code "other" for another exception
  long rise_mb = 0;        // how far the process's peak memory rose
};

#if defined(__APPLE__)
// What macOS charges this process, in MiB, blocks it freed and macOS has not taken back included: now, or the most so far.
long charged_mb(bool most) {
  rusage_info_v4 r{};
  if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t*>(&r)) != 0) return -1;
  return long((most ? r.ri_lifetime_max_phys_footprint : r.ri_phys_footprint) >> 20);
}
#elif !defined(_WIN32)
long charged_mb(bool) {
  rusage r{};
  getrusage(RUSAGE_SELF, &r);
  return r.ru_maxrss >> 10;  // KiB, the most so far
}
#endif

// One image through the server's path (attach_images), in a process of its own that may take `room` more bytes than it has.
Answer send_image(const std::string& bytes, bool pixels = true, size_t room = size_t(256) << 20) {
  const std::vector<std::string> urls = {"data:image/png;base64," + b64(bytes)};  // the request's text is not in `room`
  auto attempt = [&] {
    Answer a;
    try {
      std::vector<int> prompt = {7};
      std::vector<ragon::PromptImage> images;
      ImageRegistry reg;
      attach_images(prompt, 7, urls, reg, ProcessorConfig{}, images, pixels);
    } catch (const ImageError& e) {
      a.code = e.code;
      a.text = e.what();
    } catch (const std::exception& e) {
      a.code = "other";
      a.text = e.what();
    }
    return a;
  };
#if defined(_WIN32)
  return attempt();
#else
  int fd[2];
  if (pipe(fd) != 0) return {"other", "pipe", 0};
  const pid_t pid = fork();
  if (pid == 0) {
    long pages = 0;
    if (FILE* f = std::fopen("/proc/self/statm", "r")) {
      if (std::fscanf(f, "%ld", &pages) != 1) pages = 0;
      std::fclose(f);
    }
    if (pages > 0) {
      const rlim_t most = rlim_t(pages) * sysconf(_SC_PAGESIZE) + rlim_t(room);
      const rlimit lim{most, most};
      setrlimit(RLIMIT_AS, &lim);
    }
    // The request's text is the parent's; its pages count for this process once it reads them, so it does before the count.
    volatile char read = 0;
    for (size_t i = 0; i < urls[0].size(); i += 1024) read = urls[0][i];
    const long before = charged_mb(false);
    const Answer a = attempt();
    const long after = charged_mb(true);
    const std::string line = std::to_string(before < 0 || after < 0 ? 1L << 30 : after - before) + "\n" + a.code + "\n" + a.text;
    _exit(write(fd[1], line.data(), line.size()) == ssize_t(line.size()) ? 0 : 1);
  }
  close(fd[1]);
  std::string line;
  char buf[512];
  for (ssize_t n; (n = read(fd[0], buf, sizeof buf)) > 0;) line.append(buf, n);
  close(fd[0]);
  int status = 0;
  waitpid(pid, &status, 0);
  const size_t one = line.find('\n'), two = one == std::string::npos ? one : line.find('\n', one + 1);
  if (status != 0 || two == std::string::npos) return {"other", "the process ended with status " + std::to_string(status), 0};
  return {line.substr(one + 1, two - one - 1), line.substr(two + 1), std::stol(line.substr(0, one))};
#endif
}

void test_claimed_sizes() {
  struct Case {
    const char* what;
    std::string bytes;
  };
  const Case refused[] = {
      {"PNG 16384 x 16384", png_claiming(16384, 16384)},
      {"PNG 65536 x 65536", png_claiming(65536, 65536)},
      {"PNG 2147483647 x 2147483647", png_claiming(0x7fffffff, 0x7fffffff)},
      {"PNG one row of 100,000,000", png_claiming(100000000, 1)},
      {"PNG one row over the limit", png_claiming(12000, 10001)},
      {"JPEG 16384 x 16383", jpeg_claiming(16384, 16383, false)},
      {"JPEG 65500 x 65500", jpeg_claiming(65500, 65500, false)},
      {"progressive JPEG 16384 x 16383", jpeg_claiming(16384, 16383, true)},
      {"progressive JPEG 65500 x 65500", jpeg_claiming(65500, 65500, true)},
      {"WebP 16383 x 16383", webp_claiming(16383, 16383, false)},
      {"lossless WebP 16383 x 16383", webp_claiming(16383, 16383, true)},
  };
  for (JpegDecoder d : {JpegDecoder::Gpu, JpegDecoder::Cpu}) {  // Gpu: nvJPEG where there is one
    set_jpeg_decoder(d);
    for (const Case& c : refused)
      for (bool pixels : {true, false}) {
        const Answer a = send_image(c.bytes, pixels);
        expect(a.code == "invalid_image" && a.text.find("at most 120 megapixels") != std::string::npos && a.rise_mb < 32,
               std::string(c.what) + " in " + std::to_string(c.bytes.size()) + " bytes" +
                   (pixels ? "" : ", only counted") + ": refused by its size, taking no memory (got " + a.code + ": " +
                   a.text + "; " + std::to_string(a.rise_mb) + " MB)");
      }
  }
  // 12000 x 10000 is the limit itself: read, and refused for its missing rows, not for its size.
  std::string text;
  try {
    decode_image(png_claiming(12000, 10000));
  } catch (const ImageError& e) {
    text = e.what();
  }
  expect(text == "the PNG image could not be decoded", "120 megapixels are within the limit (got " + text + ")");
  // A phone's 48-megapixel photo.
  const DecodedImage photo = decode_image(encode_jpeg(std::vector<uint8_t>(size_t(8064) * 6048 * 3, 90), 8064, 6048));
  const PreparedImage prep = prepare_image(photo);
  expect(photo.width == 8064 && photo.height == 6048 && prep.tokens() > 16000 && prep.tokens() <= 16384,
         "a 48-megapixel photo is read and scaled to the model's largest image");
}

// A Mac's plan has room for one picture's decoding (kPictureDecodeBytes). The JPEG that takes the most and the two kinds of
// WebP, in a process that may not take more than that room: on Linux every allocation counts against it, touched or not.
// macOS sets no such limit; there the most it charged the process counts, which must also show the JPEG's RGB and coefficients
// (1,032 MiB, all written), or the count sees nothing.
void test_decoding_fits_its_room() {
  std::string jpeg = jpeg_claiming(59970, 2001, true);  // its missing rows are grey; neither side is a whole number of blocks
  size_t at = 2;
  while (uint8_t(jpeg[at + 1]) != 0xc2) at += 2 + (uint8_t(jpeg[at + 2]) << 8 | uint8_t(jpeg[at + 3]));
  for (int c = 0; c < 3; ++c) jpeg[at + 11 + 3 * c] = 0x11;  // no chroma subsampling
  // A WebP made as large as a file may be, which the decoder holds too, by a last chunk that libwebp passes over.
  const auto filled = [](std::string webp) {
    const uint32_t rest = uint32_t(ragon::kMaxImageFile - webp.size() - 8), riff = uint32_t(ragon::kMaxImageFile - 8);
    webp += "EXIF    ";
    webp.resize(ragon::kMaxImageFile);
    for (int k = 0; k < 4; ++k) webp[4 + k] = char(riff >> 8 * k), webp[webp.size() - rest - 4 + k] = char(rest >> 8 * k);
    return webp;
  };
  for (const auto& [what, bytes] : {std::pair<const char*, std::string>{"a progressive JPEG of 59970 x 2001", jpeg},
                                    {"a lossless WebP of 16383 x 7324 with 1,856 groups of codes", webp_of_many_codes(16383, 7324, 8)},
                                    {"a lossy WebP of that size in a file of 20 MiB, its alpha with the largest codes",
                                     filled(webp_of_many_codes(16383, 7324, 8, true))},
                                    {"a lossy WebP of 8192 x 8192, its alpha with the largest codes in 4,096 groups",
                                     webp_of_many_codes(8192, 8192, 7, true)}}) {
    expect(bytes.size() <= ragon::kMaxImageFile, std::string(what) + " is within the file limit: " + std::to_string(bytes.size()));
    const Answer a = send_image(bytes, true, kPictureDecodeBytes);
    expect(a.code.empty() && a.rise_mb <= long(kPictureDecodeBytes >> 20),
           std::string(what) + " decodes in the room the plan has for it (got " + a.code + ": " + a.text + "; " +
               std::to_string(a.rise_mb) + " MB)");
#ifndef _WIN32
    if (bytes == jpeg) expect(a.rise_mb >= 1000, "the count sees what the JPEG's decoder holds (got " + std::to_string(a.rise_mb) + " MB)");
#endif
  }
}

// What decode_image answers, as text: the refusal, or "" with the pixels in `rgb`.
std::string decoded(const std::string& bytes, std::vector<uint8_t>& rgb) {
  rgb.clear();
  try {
    rgb = decode_image(bytes).rgb;
  } catch (const ImageError& e) {
    return e.code + ": " + e.what();
  }
  return "";
}

// RGBA on white, worked out apart from the decoders' integer arithmetic: what is left of white once alpha has taken its share.
// The nearest level is never in doubt: no value lies closer than 1/510 to the middle between two.
std::vector<uint8_t> rgba_on_white(const uint8_t* px, size_t pixels) {
  std::vector<uint8_t> rgb(pixels * 3);
  for (size_t i = 0; i < pixels; ++i)
    for (size_t c = 0; c < 3; ++c) rgb[3 * i + c] = uint8_t(std::lround(255.0 - px[4 * i + 3] / 255.0 * (255 - px[4 * i + c])));
  return rgb;
}

// libwebp's own answer, which a WebP with few code tables must get: its pixels on white, or none for a damaged file.
std::vector<uint8_t> libwebp_rgb(const std::string& bytes) {
  int w = 0, h = 0;
  uint8_t* px = WebPDecodeRGBA(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(), &w, &h);
  const std::vector<uint8_t> rgb = px ? rgba_on_white(px, size_t(w) * h) : std::vector<uint8_t>();
  WebPFree(px);
  return rgb;
}

// A picture whose 4 x 4 blocks differ in kind, so that the encoder gives them codes of their own. `colours`: 0 for any.
std::vector<uint8_t> blocky_rgba(int w, int h, int colours, bool alpha) {
  std::vector<uint8_t> px(size_t(w) * h * 4);
  uint32_t x = 2463534242u;
  for (int i = 0; i < w * h; ++i) {
    x ^= x << 13, x ^= x >> 17, x ^= x << 5;
    const uint32_t kind = uint32_t(i / w / 4 * 7 + i % w / 4 * 3) % 5, range = kind * kind * 16 + 1;
    const uint32_t v = colours ? x % range % colours * 37 : x % range;
    for (int c = 0; c < 3; ++c) px[4 * i + c] = uint8_t(v * (c + 1) + kind * 40);
    px[4 * i + 3] = alpha ? uint8_t(255 - (x >> 16) % range) : 255;
  }
  return px;
}

std::string encode_webp(const std::vector<uint8_t>& rgba, int w, int h, bool lossless, int method, int quality, int near_lossless, int& block_bits) {
  WebPConfig config;
  WebPPicture pic;
  WebPAuxStats stats{};
  WebPMemoryWriter out;
  WebPMemoryWriterInit(&out);
  expect(WebPConfigInit(&config) && WebPPictureInit(&pic), "libwebp's encoder");
  config.lossless = lossless, config.method = method, config.quality = float(quality), config.alpha_quality = 100, config.exact = 1;
  config.near_lossless = near_lossless;
  pic.use_argb = lossless, pic.width = w, pic.height = h;
  pic.writer = WebPMemoryWrite, pic.custom_ptr = &out, pic.stats = &stats;
  expect(WebPPictureImportRGBA(&pic, rgba.data(), w * 4) && WebPEncode(&config, &pic), "a WebP is encoded");
  const std::string s(reinterpret_cast<const char*>(out.mem), out.size);
  block_bits = stats.histogram_bits;
  WebPPictureFree(&pic);
  WebPMemoryWriterClear(&out);
  return s;
}

// A WebP may cut its picture, or its alpha, into at most 4,096 blocks with code tables of their own. libwebp allocates some
// 40 KB for each block's before it has read one: 300 KB of file could make it take 2.6 GB.
void test_webp_code_tables() {
  const std::string refusal =
      "invalid_image: the WebP image is cut into more than 4096 blocks with code tables of their own, which take too much "
      "memory to decode: save it again as PNG, JPEG or a plain WebP";
  std::vector<uint8_t> rgb;
  for (bool alpha : {false, true}) {
    const std::string kind = alpha ? "a lossy WebP's alpha" : "a lossless WebP";
    // 16,383 x 7,324 in blocks of 32 pixels: the files that took the most.
    const std::string worst = webp_of_many_codes(16383, 7324, 5, alpha);
    const Answer a = send_image(worst, true);
    expect(a.code + ": " + a.text == refusal && a.rise_mb < 32, kind + " with 65,536 groups of codes: refused, taking no memory (got " +
                                                                    a.code + ": " + a.text + "; " + std::to_string(a.rise_mb) + " MB)");
    struct Case {
      const char* what;
      int w, h, bits;
      bool taken;
    };
    for (const Case& c : {Case{"63 x 65 blocks", 252, 260, 2, true}, Case{"64 x 64 blocks", 256, 256, 2, true},
                          Case{"17 x 241 blocks", 68, 964, 2, false}, Case{"64 x 64 blocks and a column", 257, 256, 2, false},
                          Case{"64 x 64 blocks of 128 pixels", 8192, 8192, 7, true},
                          Case{"64 x 64 blocks of 128 pixels and a row", 8192, 8193, 7, false}}) {
      const std::string file = webp_of_many_codes(c.w, c.h, c.bits, alpha), got = decoded(file, rgb);
      expect(c.taken ? got.empty() && rgb.size() == size_t(c.w) * c.h * 3 && rgb == libwebp_rgb(file) : got == refusal,
             kind + " of " + c.what + ": " + (c.taken ? "taken, libwebp's pixels" : "refused") + " (got " + got + ")");
    }
  }
  // The same lossless stream in the containers libwebp takes: cut short by its chunk's size, which libwebp does not heed;
  // without a chunk's header; after VP8X; and two alphas, of which the last one counts.
  const auto little = [](size_t n) {
    std::string s;
    for (int k = 0; k < 4; ++k) s += static_cast<char>(n >> (8 * k));
    return s;
  };
  const auto riff = [&](const std::string& body) { return "RIFF" + little(4 + body.size()) + "WEBP" + body; };
  const auto vp8x = [&](int w, int h) {
    return "VP8X" + little(10) + little(0x10) + little(size_t(w - 1)).substr(0, 3) + little(size_t(h - 1)).substr(0, 3);
  };
  const std::string many = webp_of_many_codes(260, 256, 2), stream = many.substr(20);
  const std::string lossy_many = webp_of_many_codes(260, 256, 2, true), lossy_few = webp_of_many_codes(260, 256, 3, true);
  const auto alpha_of = [](const std::string& s) { return s.substr(30, 8 + ((uint8_t(s[34]) | uint8_t(s[35]) << 8 | uint8_t(s[36]) << 16) + 1) / 2 * 2); };
  const std::string am = alpha_of(lossy_many), af = alpha_of(lossy_few), vp8 = lossy_many.substr(30 + am.size());
  struct File {
    const char* what;
    std::string bytes;
    bool refused;
  };
  for (const File& f : {File{"a chunk that claims 8 bytes", riff("VP8L" + little(8) + stream), true},
                        File{"a stream without a chunk's header", riff(stream), true},
                        File{"a stream after VP8X and another chunk", riff(vp8x(260, 256) + "ICCP" + little(3) + "abc" + '\0' + many.substr(12)), true},
                        File{"the last of two alphas with many tables", riff(vp8x(260, 256) + af + am + vp8), true},
                        File{"the first of two alphas with many tables", riff(vp8x(260, 256) + am + af + vp8), false}}) {
    expect(!libwebp_rgb(f.bytes).empty(), std::string("libwebp takes ") + f.what);
    const std::string got = decoded(f.bytes, rgb);
    expect(f.refused ? got == refusal : got.empty() && rgb == libwebp_rgb(f.bytes),
           std::string(f.what) + (f.refused ? ": refused" : ": taken") + " (got " + got + ")");
  }

  // Every file of libwebp's encoder is taken. It makes the blocks larger until there are at most 2,600: 50 x 52 of 4 pixels here.
  int most = 0;
  std::vector<std::string> small;
  for (const auto& [w, h] : {std::pair<int, int>{200, 208}, {1021, 767}, {37, 5}})
    for (int colours : {0, 2, 4, 16, 200})
      for (int method = 0; method <= 6; ++method)
        for (int kind = 0; kind < 3; ++kind) {  // lossless, near-lossless, lossy with an alpha
          if (w > 1000 && (colours != 16 || method % 3 != 0)) continue;
          int bits = 0;
          // The strongest settings take 5 to 13 s on the middle picture, so it has them once.
          const int quality = w == 37 || (w == 200 && colours == 2 && method == 6 && kind == 0) ? 100 : 90;
          const std::vector<uint8_t> rgba = blocky_rgba(w, h, colours, kind != 1);
          const std::string file = encode_webp(rgba, w, h, kind != 2, method, quality, kind == 1 ? 40 : 100, bits), got = decoded(file, rgb);
          bool same = got.empty() && rgb == libwebp_rgb(file);
          if (kind == 0) same = same && rgb == rgba_on_white(rgba.data(), size_t(w) * h);
          expect(same, "libwebp's encoder, " + std::to_string(w) + " x " + std::to_string(h) + ", " + std::to_string(colours) +
                           " colours, method " + std::to_string(method) + ", kind " + std::to_string(kind) + ": taken (got " + got + ")");
          if (kind == 0 && bits > 0) most = std::max(most, ((w - 1) / (1 << bits) + 1) * ((h - 1) / (1 << bits) + 1));
          if (w == 37 && colours % 4 == 0 && colours < 5 && method % 6 == 0) small.push_back(file);
        }
  expect(most == 2600, "the encoder's files reach its own limit of 2,600 blocks (got " + std::to_string(most) + ")");

  // Cut off or with one bit wrong, a file gets libwebp's answer.
  const auto as_libwebp = [&](const std::string& s, const std::string& what) {
    const std::vector<uint8_t> want = libwebp_rgb(s);
    const std::string got = decoded(s, rgb);
    expect(want.empty() ? got == "invalid_image: the WebP image could not be decoded" : got.empty() && rgb == want,
           what + ": libwebp's answer (got " + got + ")");
  };
  small.push_back(webp_of_many_codes(64, 64, 2));
  small.push_back(webp_of_many_codes(64, 64, 2, true));
  for (size_t f = 0; f < small.size(); ++f) {
    const std::string& s = small[f];
    const std::string name = "small WebP " + std::to_string(f);
    const size_t step = s.size() / 200 + 1;
    for (size_t n = 12; n < s.size(); n += step) {
      as_libwebp(s.substr(0, n), name + " cut to " + std::to_string(n));
      if (n < 20) continue;
      std::string whole = s.substr(0, n);  // and with sizes that agree, as a file whose stream ends early
      if (s.compare(12, 4, "VP8L") == 0) {
        whole.replace(4, 4, little(n - 8)), whole.replace(16, 4, little(n - 20));
        as_libwebp(whole, name + " ending at " + std::to_string(n));
      }
    }
    // Not the size: a larger picture may have more blocks than are taken.
    const size_t from = s.compare(12, 4, "VP8L") == 0 ? 25 : 30;
    for (size_t n = from; n < s.size(); n += step) {
      std::string bad = s;
      bad[n] = static_cast<char>(bad[n] ^ 1 << (n % 8));
      as_libwebp(bad, name + " with a wrong bit in byte " + std::to_string(n));
    }
  }
}

// Which decoder gets a JPEG, from its planes' sizes alone (no nvJPEG needed).
void test_nvjpeg_takes() {
  struct Case {
    const char* what;
    int planes, w[4], h[4];
    bool gpu;
  };
  const Case cases[] = {
      {"4:4:4", 3, {640, 640, 640}, {480, 480, 480}, true},
      {"4:2:0", 3, {640, 320, 320}, {480, 240, 240}, true},
      {"4:2:0 with odd sides", 3, {641, 321, 321}, {481, 241, 241}, true},
      {"4:2:2", 3, {640, 320, 320}, {480, 480, 480}, true},
      {"grey", 1, {640}, {480}, true},
      {"a first plane of half the width and height", 3, {10000, 20000, 20000}, {10000, 20000, 20000}, false},
      {"a wider second plane", 3, {320, 640, 320}, {480, 480, 480}, false},
      {"a higher second plane", 3, {640, 640, 640}, {240, 480, 240}, false},
      {"a larger third plane", 3, {320, 320, 640}, {240, 240, 480}, false},
      {"no size", 3, {0, 0, 0}, {0, 0, 0}, false},
  };
  for (const Case& c : cases)
    expect(nvjpeg_takes(c.planes, c.w, c.h) == c.gpu,
           std::string("JPEG planes, ") + c.what + ": " + (c.gpu ? "nvJPEG" : "the CPU's decoder"));
}

// Compressed text in a PNG opens to 8 MB a chunk (libpng's own limit), a thousand chunks a file; nothing here reads it.
void test_png_text() {
  const std::vector<uint8_t> px(16 * 16 * 3, 90);
  std::string text(7900000, 'a'), out;
  png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  png_infop info = png_create_info_struct(png);
  png_set_write_fn(png, &out, png_write_mem, png_flush_mem);
  png_set_IHDR(png, info, 16, 16, 8, PNG_COLOR_TYPE_RGB, PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
  png_text t{};
  char key[] = "k";
  t.compression = PNG_TEXT_COMPRESSION_zTXt;
  t.key = key;
  t.text = text.data();
  t.text_length = text.size();
  png_set_text(png, info, &t, 1);
  png_write_info(png, info);
  for (int y = 0; y < 16; ++y) png_write_row(png, const_cast<png_bytep>(px.data() + y * 48));
  png_write_end(png, nullptr);
  png_destroy_write_struct(&png, &info);
  const size_t at = out.find("zTXt") - 4;
  const size_t len = 12 + (size_t(uint8_t(out[at + 1])) << 16 | uint8_t(out[at + 2]) << 8 | uint8_t(out[at + 3]));
  const std::string chunk = out.substr(at, len);
  std::string many;
  for (int i = 0; i < 25; ++i) many += chunk;
  out.insert(at, many);
  const Answer a = send_image(out);
  expect(a.code.empty() && a.rise_mb < 32, "a PNG with 26 compressed texts of 7.9 MB is read without opening them (got " +
                                               a.code + ": " + a.text + "; " + std::to_string(a.rise_mb) + " MB)");
}

// An independent antialiased bicubic in double (PIL's algorithm, which PyTorch's _aa kernels follow).
std::vector<double> ref_resize_1d(const std::vector<double>& in, int out) {
  const int n = static_cast<int>(in.size());
  const double scale = double(n) / out, support = scale >= 1 ? 2 * scale : 2;
  std::vector<double> o(out);
  for (int i = 0; i < out; ++i) {
    const double center = scale * (i + 0.5);
    const int xmin = std::max(int(center - support + 0.5), 0), xmax = std::min(int(center + support + 0.5), n);
    double tot = 0, acc = 0;
    for (int x = xmin; x < xmax; ++x) {
      double t = std::abs((x - center + 0.5) / (scale >= 1 ? scale : 1));
      const double a = -0.5;
      const double wgt = t < 1 ? ((a + 2) * t - (a + 3)) * t * t + 1 : t < 2 ? (((t - 5) * t + 8) * t - 4) * a : 0;
      tot += wgt;
      acc += wgt * in[x];
    }
    o[i] = acc / tot;
  }
  return o;
}

void test_resize() {
  const int h = 9, w = 13;
  std::vector<uint8_t> rgb(size_t(h) * w * 3);
  for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = uint8_t((i * 53 + 17) & 0xff);
  std::vector<uint8_t> same = resize_bicubic_aa(rgb.data(), h, w, h, w);
  bool ok = true;
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x)
      for (int c = 0; c < 3; ++c) ok = ok && same[(size_t(c) * h + y) * w + x] == rgb[(size_t(y) * w + x) * 3 + c];
  expect(ok, "resize to the same size is a copy, HWC to CHW");
  for (auto [nh, nw] : {std::pair{32, 32}, std::pair{4, 6}, std::pair{9, 40}, std::pair{20, 13}}) {
    std::vector<uint8_t> got = resize_bicubic_aa(rgb.data(), h, w, nh, nw);
    int worst = 0;
    for (int c = 0; c < 3; ++c) {
      std::vector<std::vector<double>> rows(h);
      for (int y = 0; y < h; ++y) {
        std::vector<double> line(w);
        for (int x = 0; x < w; ++x) line[x] = rgb[(size_t(y) * w + x) * 3 + c];
        rows[y] = ref_resize_1d(line, nw);
      }
      for (int x = 0; x < nw; ++x) {
        std::vector<double> col(h);
        for (int y = 0; y < h; ++y) col[y] = rows[y][x];
        const std::vector<double> o = ref_resize_1d(col, nh);
        for (int y = 0; y < nh; ++y) {
          const int ref = int(std::nearbyint(std::min(255.0, std::max(0.0, o[y]))));
          worst = std::max(worst, std::abs(ref - int(got[(size_t(c) * nh + y) * nw + x])));
        }
      }
    }
    expect(worst <= 1, "resize to " + std::to_string(nh) + "x" + std::to_string(nw) + " within 1 level of the reference (" +
                           std::to_string(worst) + ")");
  }
}

float bf16f(uint16_t b) {
  uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

void test_patches() {
  // A 256 x 320 image (already a multiple of 32, above the minimum): no resampling; a pixel's value encodes its place.
  DecodedImage img;
  img.width = 320;
  img.height = 256;
  img.rgb.resize(size_t(320) * 256 * 3);
  for (int y = 0; y < 256; ++y)
    for (int x = 0; x < 320; ++x)
      for (int c = 0; c < 3; ++c) img.rgb[(size_t(y) * 320 + x) * 3 + c] = uint8_t((y * 3 + x * 5 + c * 11) & 0xff);
  PreparedImage p = prepare_image(img);
  const PreparedImage bare = prepare_image(img, {}, false);  // for a count: the grid and hash alone, no patch tensor built
  expect(bare.patches.empty() && !p.patches.empty() && bare.grid_h == p.grid_h && bare.grid_w == p.grid_w && bare.hash == p.hash,
         "an image prepared for a count has no patches");
  expect(p.grid_h == 16 && p.grid_w == 20 && p.tokens() == 80, "grid of a 256 x 320 image");
  auto norm = [](int v) { return (float(v) - 127.5f) / 127.5f; };
  // Patch k: window (k / 4) in the 8 x 10 merged grid, then (mh, mw) inside it.
  bool ok = true;
  for (int k : {0, 1, 2, 3, 4, 77, 319}) {
    const int win = k / 4, in = k % 4, bh = win / 10, bw = win % 10;
    const int y0 = (bh * 2 + in / 2) * 16, x0 = (bw * 2 + in % 2) * 16;
    for (int c = 0; c < 3; ++c)
      for (int t = 0; t < 2; ++t)
        for (int py : {0, 7, 15})
          for (int px : {0, 9, 15}) {
            const float want = norm(img.rgb[(size_t(y0 + py) * 320 + x0 + px) * 3 + c]);
            const float got = bf16f(p.patches[size_t(k) * 1536 + ((c * 2 + t) * 16 + py) * 16 + px]);
            ok = ok && std::abs(got - want) <= std::abs(want) * 0.004f + 1e-6f;
          }
  }
  expect(ok, "patches in merge-window order, (c, t, row, col) inside, normalised");
  DecodedImage img2 = img;
  expect(hash_pixels(img) == hash_pixels(img2), "the same pixels hash the same");
  img2.rgb[12345] ^= 1;
  expect(hash_pixels(img) != hash_pixels(img2), "one changed value changes the hash");
  ImageRegistry reg;
  const int a = reg.id_for(hash_pixels(img)), b = reg.id_for(hash_pixels(img2)), c = reg.id_for(hash_pixels(img));
  expect(a == ragon::kImageTokenBase && b == a + 1 && c == a, "registry: one id per image, from 1,000,000");
}

// The smallest picture that is not resized, in the values every backend's tower reads first.
void test_square() {
  const int pad = 7;
  for (const auto& [level, bits] : {std::pair<int, uint16_t>{0, 0xbf80}, {255, 0x3f80}}) {  // black is -1, white 1
    const std::string png = encode_png(std::vector<uint8_t>(256 * 256 * 3, uint8_t(level)), 256, 256, PNG_COLOR_TYPE_RGB, 3);
    std::vector<int> prompt = {pad};
    std::vector<ragon::PromptImage> images;
    ImageRegistry reg;
    attach_images(prompt, pad, {"data:image/png;base64," + b64(png)}, reg, ProcessorConfig{}, images);
    expect(prompt == std::vector<int>(64, ragon::kImageTokenBase) && images.size() == 1 && images[0].grid_h == 16 &&
               images[0].grid_w == 16,
           "a 256 x 256 picture: 16 x 16 patches, 64 ids");
    expect(images.size() == 1 && *images[0].patches == std::vector<uint16_t>(256 * 1536, bits),
           "every value of a picture of one level " + std::to_string(level));
  }
}

void test_template_and_expansion() {
  const std::string png = "data:image/png;base64," + b64(encode_png(std::vector<uint8_t>(64 * 64 * 3, 128), 64, 64,
                                                                    PNG_COLOR_TYPE_RGB, 3));
  // Chat completions: images in user and tool messages, in order; vision off renders [image].
  json body = json::parse(R"({"messages":[{"role":"user","content":[{"type":"text","text":"A"},
      {"type":"image_url","image_url":{"url":"U1"}},{"type":"text","text":"B"}]},
      {"role":"assistant","content":"","tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{}"}}]},
      {"role":"tool","tool_call_id":"c","content":[{"type":"text","text":"T"},{"type":"image_url","image_url":"U2"}]}]})");
  Request r = parse_request(body, true, true);
  expect(r.image_urls == std::vector<std::string>{"U1", "U2"}, "chat: image URLs in order");
  expect(r.prompt_text.find("A<|vision_start|><|image_pad|><|vision_end|>B") != std::string::npos, "chat: user placeholder");
  expect(r.prompt_text.find("<tool_response>\nT<|vision_start|><|image_pad|><|vision_end|>\n</tool_response>") !=
             std::string::npos,
         "chat: tool placeholder");
  // A prompt that quotes the placeholder is ordinary text, not an image.
  json quoted = json::parse(R"({"messages":[{"role":"user","content":"what is <|image_pad|>?"}]})");
  Request q = parse_request(quoted, true, true);
  expect(q.image_urls.empty() && q.prompt_text.find("<|image_pad|>") == std::string::npos, "chat: quoted placeholder stays text");
  Request off = parse_request(body, true, false);
  expect(off.image_urls.empty() && off.prompt_text.find("A[image]B") != std::string::npos, "vision off: [image]");
  json sys = json::parse(R"({"messages":[{"role":"system","content":[{"type":"image_url","image_url":{"url":"U"}}]},
      {"role":"user","content":"hi"}]})");
  bool threw = false;
  try {
    parse_request(sys, true, true);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  expect(threw, "a system message with an image is refused");
  // Responses: input_image in a message and in a function_call_output list (rendered, VISION §20.6).
  json resp = json::parse(R"({"input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"look"},
      {"type":"input_image","image_url":"U1","detail":"high"}]},
      {"type":"function_call","call_id":"c1","name":"view_image","arguments":"{\"path\":\"a.png\"}"},
      {"type":"function_call_output","call_id":"c1","output":[{"type":"input_image","image_url":"U2"}]},
      {"type":"function_call","call_id":"c2","name":"sh","arguments":"{}"},
      {"type":"function_call_output","call_id":"c2","output":[{"type":"input_text","text":"x"},{"type":"input_text","text":"y"}]}]})");
  Request rr = parse_responses_request(resp, true);
  expect(rr.image_urls == std::vector<std::string>{"U1", "U2"}, "responses: input_image and the tool result's image");
  expect(rr.prompt_text.find("<tool_response>\n<|vision_start|><|image_pad|><|vision_end|>\n</tool_response>") !=
             std::string::npos,
         "responses: the tool result's image renders");
  expect(rr.prompt_text.find("<tool_response>\nxy\n</tool_response>") != std::string::npos,
         "responses: a text-only output list stays its text");
  Request rr_off = parse_responses_request(resp, false);
  expect(rr_off.image_urls.empty(), "responses without vision: no images");
  // Expansion: two placeholders, the same image twice, one id.
  const int PAD = 248056;
  std::vector<int> prompt = {1, 2, PAD, 3, PAD, 4};
  std::vector<ragon::PromptImage> images;
  ImageRegistry reg;
  attach_images(prompt, PAD, {png, png}, reg, ProcessorConfig{}, images);
  // 64 x 64 is below the minimum: resized to 256 x 256, a 16 x 16 patch grid, 64 tokens.
  expect(images.size() == 1 && images[0].grid_h == 16 && images[0].tokens() == 64, "one image, 64 tokens");
  expect(prompt.size() == 4 + 128 && prompt[2] == ragon::kImageTokenBase && prompt[66] == 3 &&
             prompt[67] == ragon::kImageTokenBase,
         "each placeholder expanded into the image's tokens");
  // To count a prompt: the same ids, whichever comes first, and no pixels kept.
  std::vector<int> counted = {1, 2, PAD, 3, PAD, 4}, fresh = counted, again = {PAD};
  std::vector<ragon::PromptImage> bare, bare_fresh, after;
  ImageRegistry other;
  attach_images(counted, PAD, {png, png}, reg, ProcessorConfig{}, bare, false);
  attach_images(fresh, PAD, {png, png}, other, ProcessorConfig{}, bare_fresh, false);
  attach_images(again, PAD, {png}, other, ProcessorConfig{}, after);
  expect(counted == prompt && fresh == prompt, "a counted prompt has the ids of a generated one");
  expect(bare.size() == 1 && bare[0].tokens() == 64 && !bare[0].patches, "a counted image keeps no patches");
  expect(after.size() == 1 && again[0] == prompt[2] && after[0].patches && *after[0].patches == *images[0].patches,
         "an image counted first is prepared in full for generation");
  std::string code;
  try {
    std::vector<int> p2 = {PAD};
    attach_images(p2, PAD, {}, reg, ProcessorConfig{}, images);
  } catch (const ImageError& e) {
    code = e.code;
  }
  expect(code == "invalid_image", "placeholders and images must match");
}

// The pictures of one request against the context, and of all requests against the server's room (ImageRoom).
const int kPad = 7;
struct Asked {  // one request as ragon-serve's handler keeps it
  std::vector<std::string> urls;
  std::vector<int> prompt;
  std::vector<ragon::PromptImage> images;
  std::shared_ptr<ImageRoom::Hold> hold;
  int calls = 0;     // of on_grant
  std::string code;  // of the ImageError
  Asked(std::vector<std::string> u) : urls(std::move(u)), prompt(urls.size(), kPad) { prompt.push_back(1); }
  // Whether it can go on: attached, refused or over the context.
  bool admit(ImageRoom& room, int max_context) {
    static ImageRegistry reg;
    try {
      return admit_images(prompt, kPad, urls, reg, ProcessorConfig{}, max_context, room, hold, [this] { ++calls; }, images);
    } catch (const ImageError& e) {
      code = e.code;
    } catch (const std::exception& e) {
      code = std::string("other: ") + e.what();
    }
    return true;
  }
};
std::string url_of(const std::string& bytes) { return "data:image;base64," + b64(bytes); }
// A PNG of one grey: 256 x 256 is 64 tokens, 512 x 256 is 128.
std::string grey(int w, int h, int level) {
  std::vector<uint8_t> px(size_t(w) * h * 3, uint8_t(level));
  return url_of(encode_png(px, w, h, PNG_COLOR_TYPE_RGB, 3));
}

void test_pictures_against_the_context() {
  set_jpeg_decoder(JpegDecoder::Cpu);
  // Headers with nothing behind them: decoding any of these is an error, so the count shows that none was decoded.
  struct Case {
    const char* what;
    std::string bytes;
  };
  for (const Case& c : {Case{"PNG", png_claiming(4096, 4096)}, Case{"JPEG", jpeg_claiming(4096, 4096, false)},
                        Case{"progressive JPEG", jpeg_claiming(4096, 4096, true)}, Case{"WebP", webp_claiming(4096, 4096, false)},
                        Case{"lossless WebP", webp_claiming(4096, 4096, true)}}) {
    ImageRoom room(262144);
    Asked r(std::vector<std::string>(16, url_of(c.bytes)));
    const bool goes_on = r.admit(room, 262144);
    expect(goes_on && r.code.empty() && r.prompt.size() == 262145 && r.images.empty(),
           std::string("16 pictures of 4096 x 4096, ") + c.what + ": 262145 tokens, counted from the headers, none decoded (got " +
               std::to_string(r.prompt.size()) + ", " + r.code + ")");
  }
  // The count is the prompt's length with the pictures in it: one token of context decides.
  const std::vector<uint8_t> rgb(size_t(700) * 500 * 3, 120);
  const std::vector<std::string> urls = {url_of(encode_png(rgb, 700, 500, PNG_COLOR_TYPE_RGB, 3)), url_of(encode_jpeg(rgb, 700, 500)),
                                         url_of(encode_png(rgb, 500, 700, PNG_COLOR_TYPE_RGB, 3)), grey(64, 64, 9)};
  ImageRegistry reg;
  Asked plain(urls);
  attach_images(plain.prompt, kPad, urls, reg, ProcessorConfig{}, plain.images);
  const int n = static_cast<int>(plain.prompt.size());
  ImageRoom room(n + 1);
  Asked over(urls), fits(urls);
  over.admit(room, n);
  expect(over.code.empty() && over.images.empty() && int(over.prompt.size()) == n, "a prompt as long as the context: counted, no picture kept");
  expect(fits.admit(room, n + 1) && fits.code.empty() && fits.prompt.size() == plain.prompt.size() && fits.images.size() == plain.images.size(),
         "a context one token longer takes it");
  bool same = fits.images.size() == plain.images.size();
  for (size_t i = 0; same && i < fits.images.size(); ++i)
    same = fits.images[i].patches && *fits.images[i].patches == *plain.images[i].patches &&
           fits.images[i].patches->size() * sizeof(uint16_t) == size_t(fits.images[i].tokens()) * kImageTokenBytes;
  expect(same, "the same patches as without a room, 12,288 bytes a token");
}

void test_pictures_of_all_requests() {
  const int ctx = 1000;
  ImageRoom room(128);
  Asked a({grey(256, 256, 1)}), b({grey(256, 256, 2)}), large({grey(512, 256, 3)}), small({grey(256, 256, 4)});
  expect(a.admit(room, ctx) && b.admit(room, ctx) && a.images.size() == 1 && b.images.size() == 1, "two requests fill the room");
  expect(!large.admit(room, ctx) && large.images.empty() && !small.admit(room, ctx) && small.images.empty(),
         "what does not fit waits, with no picture prepared");
  // The engine's cursor and a request's other choices hold copies: the last one counts.
  std::vector<ragon::PromptImage> cursor = a.images;
  a.images.clear();
  expect(large.calls == 0 && small.calls == 0, "a picture that is still held somewhere keeps its room");
  cursor.clear();
  expect(large.calls == 0 && small.calls == 0, "a small request does not pass the large one before it");
  Asked late({grey(256, 256, 12)});
  expect(!late.admit(room, ctx) && late.images.empty(), "nor does one that comes while there is room for it");
  b.images.clear();
  expect(large.calls == 1 && small.calls == 0, "the large one is called once the whole room is free");
  expect(large.admit(room, ctx) && large.images.size() == 1 && large.images[0].tokens() == 128, "and is served");
  expect(small.calls == 0 && small.images.empty(), "the small one waits for it");
  large.images.clear();
  expect(small.calls == 1 && small.admit(room, ctx) && small.images.size() == 1, "and is served after it");
  expect(late.calls == 1 && late.admit(room, ctx) && late.images.size() == 1, "the late one with it: both fit");
  small.images.clear();
  late.images.clear();
  // Every other end gives the room back: a request as large as the room goes at once after it.
  auto whole = [&](const char* what) {
    Asked r({grey(512, 256, 5)});
    expect(r.admit(room, ctx) && r.images.size() == 1, std::string("the whole room is free after ") + what);
  };
  whole("requests that were served");
  {
    Asked bad({grey(256, 256, 6), url_of(png_claiming(256, 256))});
    expect(bad.admit(room, ctx) && bad.code == "invalid_image", "a picture that breaks off is refused");
  }
  whole("a refused request");
  {
    Asked full({grey(512, 256, 7)}), left({grey(512, 256, 8)}), next({grey(256, 256, 9)});
    expect(full.admit(room, ctx) && !left.admit(room, ctx) && !next.admit(room, ctx), "two wait");
    left.hold.reset();  // its client is gone
    full.images.clear();
    expect(left.calls == 0 && next.calls == 1, "a client that left loses its place, the next one is called");
    next.hold.reset();  // gone between the call and its answer
  }
  whole("a client that left, waiting or just called");
  // More pictures than the headers promised (two readers of one JPEG may differ): refused, not kept.
  Asked lies({grey(256, 256, 10), grey(256, 256, 11)});
  std::string code;
  try {
    ImageRegistry reg;
    expect(room.enter(64, [] {}, lies.hold), "there is room for one picture");
    attach_images(lies.prompt, kPad, lies.urls, reg, ProcessorConfig{}, lies.images, true, std::exchange(lies.hold, nullptr));
  } catch (const ImageError& e) {
    code = e.code;
  }
  expect(code == "invalid_image" && lies.images.empty(), "pictures larger than their room are refused, and none is kept");
  whole("pictures larger than their room, with the request still there");
  // From many threads at once: never more than the room, and everyone is served.
  std::atomic<int> held{0}, most{0}, served{0};
  std::vector<std::thread> threads;
  ImageRoom shared(100);
  for (int t = 0; t < 8; ++t)
    threads.emplace_back([&, t] {
      for (int i = 0; i < 200; ++i) {
        const int size = t == 0 ? 100 : 10 + 7 * t;
        auto called = std::make_shared<std::promise<void>>();
        std::shared_ptr<ImageRoom::Hold> hold;
        if (!shared.enter(size_t(size), [called] { called->set_value(); }, hold) &&
            called->get_future().wait_for(std::chrono::seconds(20)) != std::future_status::ready)
          return;
        const int now = held += size;
        for (int m = most; now > m && !most.compare_exchange_weak(m, now);) {
        }
        held -= size;
        ++served;
      }
    });
  for (std::thread& t : threads) t.join();
  expect(served == 1600 && most <= 100, "8 threads: all served within the room (" + std::to_string(served) + ", most " + std::to_string(most) + ")");
}

// Room is made at the moment a request finds none: it goes on by itself and is never called, or it waits and is called
// once. Never both, which would answer it twice.
struct Turn {
  std::shared_ptr<std::atomic<int>> calls = std::make_shared<std::atomic<int>>(0);
  std::shared_ptr<ImageRoom::Hold> hold;
  std::vector<ragon::PromptImage> images;
  // `url`: a picture of 32 x 32 for each token it takes, so that the turns are short.
  bool admit(ImageRoom& room, const std::string& url) {
    static ImageRegistry reg;
    ProcessorConfig cfg;
    cfg.min_pixels = 32 * 32;
    std::vector<int> prompt = {kPad, 1};
    return admit_images(prompt, kPad, {url}, reg, cfg, 1000, room, hold, [calls = calls] { ++*calls; }, images);
  }
  // Called, and served then.
  bool served_later(ImageRoom& room, const std::string& url) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (*calls == 0 && std::chrono::steady_clock::now() < end) std::this_thread::yield();
    return *calls == 1 && admit(room, url) && images.size() == 1;
  }
};

// Exactly the whole room (2 tokens) is free: every request gave back what it had, once.
bool whole_room_is_free(ImageRoom& room) {
  Turn whole, more;
  return whole.admit(room, grey(64, 32, 1)) && !more.admit(room, grey(32, 32, 1));
}

// One request has the whole room and ends while another enters. When it ends follows the turn before: later after a
// request that found room, sooner after one that waited, so the end stays at the moment of entering. That takes two free
// processors: with fewer nearly every request waits, and only that part is tested. A slow machine stops after 5 s.
void test_room_made_as_a_request_enters() {
  constexpr int kPairs = 4, kTurns = 10000;
  const auto over = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  std::atomic<int> both{0}, wrong{0}, waited{0}, at_once{0};
  std::vector<std::thread> threads;
  for (int p = 0; p < kPairs; ++p)
    threads.emplace_back([&, p] {
      const std::string whole = grey(64, 32, p + 1), small = grey(32, 32, p + 1);
      ImageRoom room(2);
      Turn first;
      std::atomic<int> enters{0}, ended{0};
      std::atomic<long> delay{0};
      std::thread ends([&] {
        for (int i = 1;; ++i) {
          while (enters < i) std::this_thread::yield();
          if (enters > kTurns) return;
          const auto at = std::chrono::steady_clock::now() + std::chrono::nanoseconds(delay);
          while (std::chrono::steady_clock::now() < at) {
          }
          first.images.clear();
          ended = i;
        }
      });
      for (int i = 1; i <= kTurns && std::chrono::steady_clock::now() < over; ++i) {
        first = Turn();
        wrong += !first.admit(room, whole);
        Turn t;
        enters = i;
        const bool now = t.admit(room, small);
        delay += now ? 50 : -50;
        ++(now ? at_once : waited);
        if (!now) wrong += !t.served_later(room, small);
        while (ended < i) std::this_thread::yield();
        both += now && *t.calls != 0;
        wrong += !now && *t.calls != 1;
      }
      enters = kTurns + 1;  // no more turns
      ends.join();
      wrong += !whole_room_is_free(room);
    });
  for (std::thread& t : threads) t.join();
  expect(both == 0, std::to_string(both) + " of " + std::to_string(waited + at_once) + " requests went on by themselves and were called too");
  expect(wrong == 0, std::to_string(wrong) + " requests that waited were not called once and served, or did not give their room back");
  expect(waited > 0, "some requests had to wait");
  std::printf("room made as a request enters: %d found it, %d waited\n", at_once.load(), waited.load());
}

// Many requests at once in one room; some leave while they wait, also at the moment they are called.
void test_a_crowd_enters_and_leaves() {
  constexpr int kThreads = 8, kTurns = 1000;
  const auto over = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  ImageRoom room(2);
  std::atomic<int> wrong{0};
  std::vector<std::vector<std::pair<std::shared_ptr<std::atomic<int>>, int>>> most(kThreads);  // calls, and how many there may be
  std::vector<std::thread> threads;
  for (int k = 0; k < kThreads; ++k)
    threads.emplace_back([&, k] {
      const std::string url = grey(32, 32, k + 1);
      for (int i = 0; i < kTurns && std::chrono::steady_clock::now() < over; ++i) {
        Turn t;
        const bool now = t.admit(room, url), leaves = i % 4 == 0;
        most[size_t(k)].push_back({t.calls, now ? 0 : 1});
        if (!now && !leaves) wrong += !t.served_later(room, url);
      }
    });
  for (std::thread& t : threads) t.join();
  for (const auto& turns : most)
    for (const auto& [calls, limit] : turns) wrong += *calls > limit;
  expect(wrong == 0, std::to_string(wrong) + " of the crowd were called when they should not be, or not served");
  expect(whole_room_is_free(room), "the crowd gave the whole room back, once");
}

#endif  // RAGON_TEST_PICTURES

void test_rope_rows() {
  // [a, b, <vs>, image 2 x 3 merged (6), <ve>, c, <vs>, image 4 x 1 (4), <ve>, d]: transformers' get_rope_index gives
  // text at its running position, an image's (t, h, w) = (P, P + r, P + c), then P + max(rows, cols).
  ragon::PromptImage i1, i2;
  i1.token = ragon::kImageTokenBase;
  i1.grid_h = 4;
  i1.grid_w = 6;
  i2.token = ragon::kImageTokenBase + 1;
  i2.grid_h = 8;
  i2.grid_w = 2;
  const int A = i1.token, B = i2.token;
  const std::vector<int> prompt = {1, 2, 3, A, A, A, A, A, A, 4, 5, 3, B, B, B, B, 4, 6};
  const std::vector<ragon::PictureSpan> spans = ragon::picture_spans(prompt, 384, {i1, i2});
  // a0 b1 vs2 | image base 3 | ve 6 c 7 vs 8 (3 + max(2, 3) = 6) | image base 9 | ve 13 d 14 (9 + max(4, 1) = 13)
  expect(spans.size() == 2 && spans[0].start == 3 && spans[0].len == 6 && spans[0].base == 3 && spans[1].start == 12 &&
             spans[1].len == 4 && spans[1].image == 1 && spans[1].rows == 4 && spans[1].cols == 1 && spans[1].base == 9,
         "the two images' places in the prompt");
  std::vector<int> t;
  ragon::rope_rows(spans, 0, 18, t);
  const int want[18][3] = {{0, 0, 0}, {1, 1, 1}, {2, 2, 2}, {3, 3, 3}, {3, 3, 4}, {3, 3, 5}, {3, 4, 3}, {3, 4, 4}, {3, 4, 5},
                           {6, 6, 6}, {7, 7, 7}, {8, 8, 8}, {9, 9, 9}, {9, 10, 9}, {9, 11, 9}, {9, 12, 9}, {13, 13, 13},
                           {14, 14, 14}};
  bool ok = true;
  for (int i = 0; i < 18; ++i)
    for (int k = 0; k < 3; ++k) ok = ok && t[size_t(i) * 3 + k] == want[i][k];
  expect(ok, "M-RoPE table across two images");
  std::vector<int> part;
  ragon::rope_rows(spans, 5, 14, part);
  ok = true;
  for (int i = 5; i < 14; ++i)
    for (int k = 0; k < 3; ++k) ok = ok && part[size_t(i - 5) * 3 + k] == want[i][k];
  expect(ok, "a chunk that starts inside an image");
  // After the prompt (18 tokens, last position 14): delta = 15 - 18 = -3.
  expect(ragon::rope_delta(spans, 18) == -3 && ragon::rope_delta(spans, 9) == -3 && ragon::rope_delta(spans, 8) == 0,
         "the delta after the prompt, after the first image and inside it");
  const auto refused = [&](std::vector<int> ids, const char* why) {
    try {
      ragon::picture_spans(ids, 384, {i1, i2});
    } catch (const std::runtime_error& e) {
      return std::string(e.what()).find(why) != std::string::npos;
    }
    return false;
  };
  expect(refused({1, A, A}, "2 tokens, its grid needs 6") && refused({B + 1}, "no image") && refused({384}, "vocabulary"),
         "a short run, an unknown image and an id outside the vocabulary are refused");
  int axes[3] = {};
  for (int i = 0; i < 32; ++i) ++axes[ragon::rope_axis(i)];
  expect(axes[0] == 11 && axes[1] == 11 && axes[2] == 10 && ragon::rope_axis(1) == 1 && ragon::rope_axis(2) == 2,
         "the frequencies of the three positions, interleaved 11, 11 and 10");
}

}  // namespace

int main([[maybe_unused]] int argc, [[maybe_unused]] char** argv) {
#ifdef RAGON_TEST_PICTURES
  // May start the program again with the same arguments, so it comes before they are read.
  expect(mac_returns_freed_blocks(argv), "macOS takes back what this program frees");
  if (argc == 2 && (std::strcmp(argv[1], "--decoder-controls") == 0 || std::strcmp(argv[1], "--decoders") == 0)) {
    set_jpeg_decoder(JpegDecoder::Cpu);
    test_opaque_decoders();
    if (std::strcmp(argv[1], "--decoders") == 0) {
      test_alpha_decoders();
      test_cut_alpha_png();
    }
    return failures ? 1 : 0;
  }
#endif
  if (argc != 1) {
    std::fprintf(stderr, "vision_input: unknown test selection\n");
    return 1;
  }
#ifdef RAGON_VISION_DECODERS_ONLY
  std::fprintf(stderr, "vision_input: select --decoders or --decoder-controls\n");
  return 1;
#else
  for (const char* backend : {"HIP", "Metal"}) test_backend_without_vision(backend);
#ifdef RAGON_TEST_PICTURES
  test_nvjpeg_takes();
  test_claimed_sizes();
  test_png_text();
  set_jpeg_decoder(JpegDecoder::Cpu);
  test_smart_resize();
  test_urls_and_formats();
  test_opaque_decoders();
  test_alpha_decoders();
  test_cut_alpha_png();
  test_decoding_fits_its_room();
  test_webp_code_tables();
  test_resize();
  test_patches();
  test_square();
  test_template_and_expansion();
  test_pictures_against_the_context();
  test_pictures_of_all_requests();
  test_room_made_as_a_request_enters();
  test_a_crowd_enters_and_leaves();
#endif
  test_rope_rows();
  std::printf(failures ? "VISION INPUT TESTS FAILED (%d)\n" : "all vision input tests passed\n", failures);
  return failures ? 1 : 0;
#endif
}
