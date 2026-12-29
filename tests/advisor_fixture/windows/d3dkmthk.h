// The graphics kernel's counters as gpu::own_memory reads them (dxgi1_4.h beside this file): one dedicated segment that
// holds nothing, whose use cannot be read where the test says so.
#pragma once
#include <cstdint>

#include "dxgi1_4.h"
#include "winternl.h"

using ULONG = uint32_t;
using ULONGLONG = uint64_t;
using HANDLE = void*;
inline HANDLE GetCurrentProcess() { return nullptr; }

enum D3DKMT_QUERYSTATISTICS_TYPE {
  D3DKMT_QUERYSTATISTICS_ADAPTER,
  D3DKMT_QUERYSTATISTICS_SEGMENT,
  D3DKMT_QUERYSTATISTICS_PROCESS_SEGMENT
};
struct D3DKMT_QUERYSTATISTICS {
  D3DKMT_QUERYSTATISTICS_TYPE Type;
  LUID AdapterLuid;
  HANDLE hProcess;
  struct {
    struct {
      ULONG NbSegments;
    } AdapterInformation;
    struct {
      ULONGLONG BytesResident;
      bool Aperture;
    } SegmentInformation;
    struct {
      ULONGLONG BytesCommitted;
    } ProcessSegmentInformation;
  } QueryResult;
  struct {
    ULONG SegmentId;
  } QuerySegment, QueryProcessSegment;
};
inline NTSTATUS D3DKMTQueryStatistics(D3DKMT_QUERYSTATISTICS* query) {
  query->QueryResult = {};
  query->QueryResult.AdapterInformation.NbSegments = 1;
  return query->Type != D3DKMT_QUERYSTATISTICS_ADAPTER && fixture_adapter_fails("usage") ? -1 : 0;
}
