#include <undercrank/device.hpp>

#include <iostream>
#include <stdexcept>

int main() try {
    const auto gpu = undercrank::device_info();
    std::cout << gpu.name << " | sm_" << gpu.major << gpu.minor
              << " | " << gpu.multiprocessors << " SMs | "
              << gpu.max_optin_shared_bytes_per_block << " B shared/block (opt-in) | "
              << (gpu.total_bytes >> 20) << " MiB VRAM\n";
    if (gpu.major != 12 || gpu.minor != 0 || gpu.multiprocessors <= 0 ||
        gpu.max_optin_shared_bytes_per_block <= 0 || gpu.total_bytes == 0) {
        std::cerr << "Expected a usable SM 12.0 device at ordinal 0\n";
        return 1;
    }
    try {
        (void)undercrank::device_info(-1);
    } catch (const std::runtime_error&) {
        return 0;
    }
    std::cerr << "Invalid device ordinal was accepted\n";
    return 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
