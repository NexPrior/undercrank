#include <undercrank/gpu.hpp>
#include <undercrank/schedule.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace undercrank {
std::vector<Step> schedule(std::size_t evaluations, float shift) {
    if (!evaluations || evaluations > 16777216 || !(shift > 0) || !std::isfinite(shift))
        throw std::invalid_argument("invalid Euler grid");
    std::vector<Step> steps;
    steps.reserve(evaluations);
    float current = 1.0f;
    const float interval = 1.0f / static_cast<float>(evaluations);
    for (std::size_t i = 1; i <= evaluations; ++i) {
        float x = i < (evaluations + 1) / 2 ? std::fma(-interval, float(i), 1.f)
                                           : interval * float(evaluations - i);
        float next = shift * x / (1.f + (shift - 1.f) * x);
        if (!(next < current && next >= 0) || (i < evaluations && next == 0))
            throw std::invalid_argument("Euler grid collapses at float32 precision");
        steps.push_back({current, next});
        current = next;
    }
    return steps;
}

namespace {
__global__ void advance(float* x, const float* velocity, std::size_t n, float sigma, float ratio) {
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += std::size_t(blockDim.x) * gridDim.x) {
        const float noisy = x[i];
        const float clean = noisy + sigma * velocity[i];
        x[i] = ratio * noisy + (1.f - ratio) * clean;
    }
}
}  // namespace

void euler(float* sample, const float* velocity, std::size_t elements, Step step, cudaStream_t stream) {
    if (!elements || !sample || !velocity || elements > SIZE_MAX / sizeof(float) ||
        !(step.sigma <= 1.f && step.next >= 0.f && step.next < step.sigma))
        throw std::invalid_argument("invalid Euler update");
    const auto grid = std::min<std::size_t>((elements + 255) / 256, 4096);
    advance<<<grid,256,0,stream>>>(sample, velocity, elements, 1.f - step.time(), step.next / step.sigma);
    check_cuda(cudaGetLastError(), "Euler update");
}
}  // namespace undercrank
