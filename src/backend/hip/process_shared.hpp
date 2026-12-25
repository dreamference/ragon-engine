#pragma once
#include <cstddef>
#include <limits>

namespace ragon::gpu {
// A sum of memory readings: -1 when there is none or one of them is invalid. A missing part is different from a valid
// reading of 0 bytes, and a partial sum is too small.
struct UsageSum {
  long long total = 0;
  bool found = false, valid = true;
  void add(long long bytes, bool readable) {
    found = true;
    if (!readable || bytes < 0 || bytes > std::numeric_limits<long long>::max() - total)
      valid = false;
    else
      total += bytes;
  }
  long long value() const { return found && valid ? total : -1; }
};

// The sum over an adapter's segments of one kind, shared memory (`shared`: an aperture) or its own. `read` visits each
// segment with whether it is an aperture, its bytes and whether they could be read. -1 unless every segment was read: a
// part left out would count as free memory. The other kind adds 0, so an adapter without a segment of this kind holds
// 0 bytes there.
template <class Read>
long long segment_usage(bool shared, Read read) {
  UsageSum sum;
  const bool collected = read([&](bool aperture, long long bytes, bool readable) {
    sum.add(aperture == shared ? bytes : 0, readable);
  });
  return collected ? sum.value() : -1;
}

// What this process holds in shared memory: `read` visits the segments with the process's own bytes.
template <class Read>
long long process_shared_usage(Read read) { return segment_usage(true, read); }

// What every process together holds in an adapter's dedicated memory: `read` visits the segments with all their bytes.
template <class Read>
long long adapter_dedicated_usage(Read read) { return segment_usage(false, read); }

// What gpu::own_memory returns of its two readings, the memory's size (`total`, below 0: unread) and what is in use
// (`usage`, asked only when there is such memory): *total_b is the size whenever that was read, so that a caller can
// tell a small own memory, which decides nothing, from a large one whose use is unknown. True when both are known.
template <class Usage>
bool own_memory_readings(long long total, Usage usage, size_t* free_b, size_t* total_b) {
  *free_b = *total_b = 0;
  if (total < 0) return false;
  *total_b = static_cast<size_t>(total);
  if (total == 0) return true;
  const long long used = usage();
  if (used < 0) return false;
  *free_b = total > used ? static_cast<size_t>(total - used) : 0;
  return true;
}
}  // namespace ragon::gpu
