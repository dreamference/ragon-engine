// The Windows half of src/backend/hip/mem_info.cpp itself, over the stand-ins of the DXGI and graphics-kernel headers in
// this folder: what a stage says and does when the adapter cannot be read is the product's code, only the system's
// answers are the test's. The standard headers come first, as this system's.
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <limits>

#define _WIN32 1
#include "../../../src/backend/hip/mem_info.cpp"
#undef _WIN32
