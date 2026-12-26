#pragma once
#include "linear.cuh"

namespace undercrank::detail {
// Bound to a single fixed shape, input, output, stream and device.
class DensePlan {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    enum class Layout { interleaved_h3, planar_video };
    DensePlan(int rows,BF* qkv,BF* output,cudaStream_t stream,Layout layout=Layout::interleaved_h3);
    DensePlan(const DensePlan&)=delete;
    DensePlan& operator=(const DensePlan&)=delete;
    ~DensePlan();
    void run();
};
}
