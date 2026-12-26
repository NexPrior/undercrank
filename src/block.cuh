#pragma once
#include <undercrank/layout.hpp>
#include "adapter.cuh"
#include "sdpa.cuh"
#include "sage.cuh"
#include <functional>
#include <vector>

namespace undercrank::detail {

constexpr bool fused_projections(Quant qkv, Quant fc1) {
    return (qkv==Quant::fp8 && fc1==Quant::fp8) || (is_int8(qkv) && is_int8(fc1));
}

struct BlockWeights {
    std::vector<Buffer<std::byte>> storage;
    int number;
    Matrix qkv, out, fc1, fc2;
    const BF *norm1, *norm2, *qn, *kn;
    const float *mod_weight = nullptr, *mod_bias = nullptr;
    std::size_t bytes() const;
    void load(const Checkpoint& ck, int index, cudaStream_t stream, bool refiner=false,
              Buffer<std::byte,true>* staging=nullptr, bool allocate_only=false);
    BlockWeights(const Checkpoint& ck, int index, cudaStream_t stream, bool refiner=false,
                 bool allocate_only=false);
};

struct BlockInputs {
    const Position* positions;
    const int* modulation_rows;
    const float* time_vectors; // [time_count, 8] interpolated from adaln_t_table
    const float* frequencies;
    int time_count;
    // Full H3 evaluates its time MLP and all AdaLN projections once per schedule.
    BF* full_mod = nullptr;
    std::size_t layer_stride = 0;
    const BF* full_final = nullptr;
};

using Trace = std::function<void(const char*, const BF*, std::size_t)>;

struct BlockWorkspace {
    Matmul mm;
    const Adapters* adapters=nullptr;
    bool fp8_fc2=false, fuse=false;
    Buffer<BF> mod, norm, wide, angles;
private:
    Buffer<BF> separate_temp;
    int fc1_rows=0;
public:
    std::span<BF> temp;
    std::unique_ptr<DensePlan> dense;
    std::unique_ptr<SagePlan> sage;
    int capacity, max_times;
    BlockWorkspace(int rows, int times, cudaStream_t stream, bool compact=false);
    void enable_sage();
    bool prepare_qk(int rows,const BF* qn,const BF* kn,BlockInputs inputs,bool main,bool tracing,bool reuse_angles=false);
    void output_norm(BF* x, int rows, const BF* norm_weight, BlockInputs inputs = {},
                     const float* w = nullptr, const float* b = nullptr);
    void forward(const BlockWeights& weights, BF* hidden, int rows,
                 BlockInputs inputs, const Trace& trace = {});
    void forward_stack(std::span<const BlockWeights> layers,BF* x,int rows,BlockInputs inputs,
                       const std::function<void(std::size_t)>& before={});
private:
    void forward_impl(const BlockWeights&,BF*,int,BlockInputs,const Trace&,
                      BF* mods,const BF* previous,bool defer_gate);
};
std::vector<float> as_float(const TensorView& t);
std::vector<float> time_vectors(const Checkpoint& ck, std::span<const float> times);

} // namespace undercrank::detail
