#pragma once

#include <cstddef>
#include <string>

namespace undercrank {

struct DeviceInfo {
    std::string name;
    int major;
    int minor;
    int multiprocessors;
    int max_optin_shared_bytes_per_block;
    std::size_t total_bytes;
};

// CUDA-visible ordinal. Throws std::runtime_error on a driver error.
// Does not create a GPU context or allocate device memory.
[[nodiscard]] DeviceInfo device_info(int ordinal = 0);

}  // namespace undercrank
