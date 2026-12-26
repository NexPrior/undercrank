#pragma once
#include <undercrank/adapter.hpp>
#include "linear.cuh"
#include <array>

namespace undercrank::detail {
void remove_disabled(std::vector<Adapter>& adapters);
void validate_adapter(const Adapter& a,const Checkpoint& file);
struct Delta {
    Buffer<BF> down,up;
    int offset,width,input,rank;
    float scale;
};
bool turbo_swiglu(const Matmul& m,const Delta& delta,const BF* reduced,const BF* wide,BF* out,int rows);
using Updates=std::array<std::vector<Delta>,4>;
struct Adapters {
    std::array<Updates,52> layers;
    Buffer<BF> scratch;
    Adapters(std::span<const Adapter> adapters,bool baked,int rows,cudaStream_t stream,
             std::span<const std::unique_ptr<Checkpoint>> prepared={});
    void prepare_fc1(Matmul& m,int layer,const BF* x,int rows) const;
    void add_fc1(Matmul& m,int layer,BF* y,int rows,int first,int count,int stride) const;
    void apply(Matmul& m,int layer,int matrix,const BF* x,BF* y,int rows,int stride) const;
};
} // namespace undercrank::detail
