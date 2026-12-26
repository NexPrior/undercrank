#include <undercrank/gpu.hpp>
#include <undercrank/memory.hpp>
#include <undercrank/schedule.hpp>
#include <array>
#include <cmath>
#include <iostream>
#include <vector>

using namespace undercrank;

int main() try {
    // A small two-slot transfer pipeline. Each velocity buffer is reused many
    // times. CPU overwrite waits for the DMA, GPU overwrite for the consumer.
    Stream compute, copy;
    constexpr std::size_t n = 5376 * 17 + 3;
    const auto plan = plan_residency({n*12,0,0,n*4,n*4,36}, true);
    if (plan.slots != 2 || plan.resident != 0) throw std::runtime_error("wrong test plan");
    for (int repeat = 0; repeat < 2; ++repeat) {
        std::array<Buffer<float, true>,2> host{Buffer<float,true>(n), Buffer<float,true>(n)};
        std::array<Buffer<float>,2> v{Buffer<float>(n), Buffer<float>(n)};
        std::array<Event,2> ready, used;
        Buffer<float> x(n);
        std::vector<float> ref(n), actual(n);
        check_cuda(cudaMemsetAsync(x.data(), 0, x.bytes(), compute), "clear");
        auto steps = schedule(36, repeat ? 3.f : 12.f);
        for (std::size_t i = 0; i < steps.size(); ++i) {
            const auto s = i % plan.slots;
            if (i >= plan.slots) {
                ready[s].sync();
                used[s].wait(copy);
            }
            const auto step = steps[i];
            const float ratio = step.next / step.sigma;
            for (std::size_t j = 0; j < n; ++j) {
                const float value = (int((j + 37*i) % 997) - 498) / 333.f;
                host[s].data()[j] = value;
                ref[j] = ratio * ref[j] + (1.f-ratio) * (ref[j] + (1.f - step.time()) * value);
            }
            check_cuda(cudaMemcpyAsync(v[s].data(), host[s].data(), x.bytes(),
                                       cudaMemcpyHostToDevice, copy), "prefetch");
            ready[s].record(copy);
            ready[s].wait(compute);
            euler(x.data(), v[s].data(), n, step, compute);
            used[s].record(compute);
        }
        check_cuda(cudaMemcpyAsync(actual.data(), x.data(), x.bytes(),
                                   cudaMemcpyDeviceToHost, compute), "readback");
        compute.sync();
        if (ref != actual) throw std::runtime_error("Euler CPU/GPU mismatch");
        std::cout << n << " float32 values matched after 36 steps, shift=" << (repeat ? 3 : 12) << '\n';
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
