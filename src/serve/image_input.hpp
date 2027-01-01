// Images from a request to the vision tower's input (specs/DREAMFERENCE_RAGON_ENGINE_VISION.md §20.1, §20.3 (c), §20.6):
// the data: URL, the decoders (format sniffed from the bytes), production's preprocessing (smart_resize, PyTorch's
// antialiased bicubic as its kernel computes it, the normalisation, the merge-window patch order), the image's hash
// and its id in the prompt (§20.7). Runs on the HTTP handler's thread, never the engine's.
#pragma once

#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/prompt_image.hpp"

namespace ragon::serve {

// A request error about an image: the handler answers 400 with this message and code.
struct ImageError : std::invalid_argument {
  std::string code;
  ImageError(const std::string& msg, std::string c) : std::invalid_argument(msg), code(std::move(c)) {}
};

struct DecodedImage {
  int width = 0, height = 0;
  std::vector<uint8_t> rgb;  // [height][width][3]
};

// The bytes of a `data:<mime>;base64,<payload>` URL or of bare base64. http(s), file:// and paths: ImageError
// (image_url_not_supported). Payloads above max_bytes decoded: ImageError (image_too_large).
std::string image_bytes_from_url(const std::string& url, size_t max_bytes = 20u << 20);

enum class ImageFormat { Unknown, Png, Jpeg, Webp, Gif, Bmp, Tiff, Heif };
ImageFormat sniff_image_format(const std::string& bytes);
const char* image_format_name(ImageFormat f);

// How JPEGs are decoded: nvJPEG on the GPU as production does (§20.2 item 2), falling back to libjpeg-turbo when
// nvJPEG refuses a file; or libjpeg-turbo only.
enum class JpegDecoder { Gpu, Cpu };
void set_jpeg_decoder(JpegDecoder d);
// Whether nvJPEG gets a JPEG whose planes have these widths and heights. The size check reads the first plane, which is
// the picture's size unless another plane is larger; such a file goes to the CPU's decoder, which reads the true size (a
// 20,000 x 20,000 one took 1.8 GB on nvJPEG).
bool nvjpeg_takes(int planes, const int* w, const int* h);

// The largest picture that is decoded, whatever its format. The model sees at most 16.8 megapixels of any picture (a
// larger one is scaled down), so the limit is about memory: 120 megapixels are 360 MB of RGB. It is above what people
// send: a phone's photo has 12 to 50 megapixels, its largest mode and a medium-format camera 100 to 108; a
// 200-megapixel one is refused.
constexpr uint64_t kMaxImagePixels = 120000000, kMaxImageSide = 65536;

// Decodes PNG, JPEG or WebP to 8-bit RGB as production's loader leaves it (alpha dropped, not composited; no EXIF
// rotation). Anything else: ImageError (unsupported_image_format); a corrupt file, or one whose header claims more than
// the limits above: ImageError (invalid_image). `pixels` off: only the size, from the header.
DecodedImage decode_image(const std::string& bytes, bool pixels = true);
DecodedImage decode_jpeg_cpu(const std::string& bytes, bool pixels = true);

// The processor's settings (preprocessor_config.json).
struct ProcessorConfig {
  int patch = 16, merge = 2, temporal = 2;
  long min_pixels = 65536, max_pixels = 16777216;
  int factor() const { return patch * merge; }
};

// transformers 5.12.1's smart_resize (Python's round: halves to even). Aspect ratio above 200: ImageError.
void smart_resize(int height, int width, int factor, long min_pixels, long max_pixels, int& out_h, int& out_w);

// torchvision's resize(antialias=True, BICUBIC) of a uint8 image on the GPU: FP32, PyTorch's separable antialiased
// bicubic (a = -0.5) as upsample_gen2d_aa computes it, clamp to [0, 255], round half to even. In: [h][w][3]; out:
// [3][nh][nw]. Same size: a copy.
std::vector<uint8_t> resize_bicubic_aa(const uint8_t* rgb, int h, int w, int nh, int nw, int threads = 8);

struct PreparedImage {
  int grid_h = 0, grid_w = 0;      // the patch grid (both even)
  int tokens() const { return grid_h * grid_w / 4; }
  std::vector<uint16_t> patches;   // BF16 bits [grid_h * grid_w][3 * 2 * 16 * 16], merge-window order
  uint64_t hash = 0;               // of the decoded pixels and their size
};

// The whole path for one decoded image: resize, normalise ((x - 127.5) / 127.5 in FP32), patchify, BF16.
// `pixels` off: only the grid and the hash, all that a prompt's ids need; nothing is resized.
PreparedImage prepare_image(const DecodedImage& img, const ProcessorConfig& cfg = {}, bool pixels = true);
uint64_t hash_pixels(const DecodedImage& img);

// Each distinct image's id in the prompt, 1,000,000 + k: one id per hash for the process's lifetime, never two
// images on one id (§20.7). Thread-safe.
class ImageRegistry {
 public:
  static constexpr int kFirstId = kImageTokenBase;
  int id_for(uint64_t hash);
  static bool is_image_id(int token) { return token >= kFirstId; }

 private:
  std::mutex mu_;
  std::unordered_map<uint64_t, int> ids_;
  int next_ = kFirstId;
};

// Host memory for prepared pictures, shared by every request that waits or runs. Counted in picture tokens, each 4 patches
// of 1536 BF16 values. A server's room is its context length: a request whose pictures alone reach that is refused, so the
// largest one that is served just fits (262,144 tokens: 3 GiB), and requests with more between them take turns.
constexpr size_t kImageTokenBytes = 4 * 1536 * sizeof(uint16_t);  // 12,288
class ImageRoom {
  struct State;

 public:
  // One request's share, or its place in the line for it. Its end gives back either, whatever ended the request.
  class Hold {
   public:
    ~Hold();
    Hold(const Hold&) = delete;
    Hold& operator=(const Hold&) = delete;
    size_t tokens() const { return tokens_; }

   private:
    friend class ImageRoom;
    Hold(std::shared_ptr<State> s, size_t tokens);
    std::shared_ptr<State> s_;
    const size_t tokens_;
    bool granted_ = false;             // under the state's lock, as on_grant_
    std::function<void()> on_grant_;   // while it waits
  };

  explicit ImageRoom(size_t tokens);
  // Room for `tokens` (at most the whole room), in the order of asking: a small request never passes a large one, so each
  // is served in the end. True: `hold` has it, and `on_grant` is never called. False: `hold` waits, and `on_grant` is
  // called once when it has the room, on the thread that made it, which may be before this returns. The answer is given
  // once, under the room's lock: asked for again it could be both, and the request would be answered twice.
  [[nodiscard]] bool enter(size_t tokens, std::function<void()> on_grant, std::shared_ptr<Hold>& hold);

 private:
  std::shared_ptr<State> s_;
};

// The server's image path for one tokenized prompt (§20.3 (c)): each URL decoded and prepared, each distinct image given
// its id and appended to `images` (once per id), each `image_pad` token of `prompt` expanded into its image's tokens.
// The number of image_pad tokens must equal the number of URLs. Throws ImageError. `pixels` off, to count
// the prompt: the same ids, and images without patches. `hold`: the room taken for the patches, which keep it until the
// last copy of them is gone.
void attach_images(std::vector<int>& prompt, int image_pad, const std::vector<std::string>& urls, ImageRegistry& registry,
                   const ProcessorConfig& cfg, std::vector<PromptImage>& images, bool pixels = true,
                   std::shared_ptr<ImageRoom::Hold> hold = nullptr);

// attach_images for a request that is to run. The pictures are measured by their headers first: a prompt that exceeds
// `max_context` with them is left at that length, with no picture decoded, for the caller to refuse. True: go on; `on_grant`
// is never called. False: the request waits in `hold` for room; call again with the same arguments once `on_grant` was
// called, and not before.
[[nodiscard]] bool admit_images(std::vector<int>& prompt, int image_pad, const std::vector<std::string>& urls, ImageRegistry& registry,
                  const ProcessorConfig& cfg, int max_context, ImageRoom& room, std::shared_ptr<ImageRoom::Hold>& hold,
                  std::function<void()> on_grant, std::vector<PromptImage>& images);

}  // namespace ragon::serve
