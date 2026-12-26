#pragma once
#include "block.cuh"
#include <undercrank/denoise.hpp>

namespace undercrank::detail {
Buffer<BF> refine(const Checkpoint&,BlockWorkspace&,std::span<const float>,int,float*,const Trace& = {});
struct Resident {
    std::vector<BlockWeights> layers;
};
DenoiseStats run_denoise(const Checkpoint&,const PackedLayout&,std::span<const float>,
    std::span<float>,std::span<float>,DenoiseOptions,const Observer&,Resident*,
    std::span<const std::unique_ptr<Checkpoint>> prepared={});
}
