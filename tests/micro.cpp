#include <undercrank/gpu.hpp>
#include <undercrank/schedule.hpp>
#include <algorithm>
#include <array>
#include <iostream>
using namespace undercrank;

int main() try {
    constexpr std::size_t n = 1 << 20;
    constexpr int batch = 32;
    Buffer<float> x(n), velocity(n);
    Stream stream;
    Event begin(true), end(true);
    check_cuda(cudaMemsetAsync(x.data(), 0, x.bytes(), stream), "clear");
    check_cuda(cudaMemsetAsync(velocity.data(), 0x3a, velocity.bytes(), stream), "velocity");
    const auto step = schedule(36,12).at(12);
    auto launch = [&] { euler(x.data(), velocity.data(), n, step, stream); };
    for (int i = 0; i < 10; ++i) launch();
    std::array<float, 11> ms{};
    for (auto& sample : ms) {
        begin.record(stream);
        for (int j = 0; j < batch; ++j) launch();
        end.record(stream);
        end.sync();
        sample = end.since(begin) / batch;
    }
    std::sort(ms.begin(), ms.end());
    std::cout << "op=euler_f32 elements=" << n << " batch=" << batch
              << " n=" << ms.size() << " median_ms=" << ms[ms.size()/2]
              << " min_ms=" << ms.front() << " max_ms=" << ms.back() << '\n';
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
