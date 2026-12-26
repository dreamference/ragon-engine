// The limits of a streaming stage 0 (stage_output.hpp). Alone in this file, so that a test program can link its own.
#include "advisor/stage_output.hpp"

namespace ragon::advisor {
StreamLimits stream_limits() { return {size_t{8} << 20, std::chrono::minutes(5)}; }
}  // namespace ragon::advisor
