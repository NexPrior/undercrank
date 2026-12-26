#pragma once
#include <cuda_runtime_api.h>
#include <cstddef>
#include <vector>

namespace undercrank {
struct Step {
    float sigma;
    float next;
    float time() const { return 1.f - sigma; }
};
std::vector<Step> schedule(std::size_t evaluations, float shift);
void euler(float* sample, const float* velocity, std::size_t elements, Step step, cudaStream_t stream);
}  // namespace undercrank
