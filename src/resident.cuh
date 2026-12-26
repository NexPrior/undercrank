#pragma once
#include "block.cuh"
#include "allocate.hpp"
#include <undercrank/denoise.hpp>

namespace undercrank::detail {
Buffer<BF> refine(const Checkpoint&,BlockWorkspace&,std::span<const float>,int,float*,const Trace& = {});
struct Resident {
    std::vector<BlockWeights> layers;
    bool automatic=true;
    void prepare(std::size_t bytes) {
        if (!automatic || layers.empty()) return;
        std::size_t available,total;
        check_cuda(cudaMemGetInfo(&available,&total),"phase cache budget");
        make_room(layers,available,bytes);
    }
};
DenoiseStats run_denoise(const Checkpoint&,const PackedLayout&,std::span<const float>,
    std::span<float>,std::span<float>,DenoiseOptions,const Observer&,Resident*,
    std::span<const std::unique_ptr<Checkpoint>> prepared={});
}
