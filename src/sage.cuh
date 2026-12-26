#pragma once
#include "linear.cuh"
#include <span>
#include <memory>
#include <cuda.h>

namespace undercrank::detail {
namespace sm120 { struct SparsePlan; }
struct SagePlan {
    int rows;
    // Borrowed storage must outlive this plan and all queued launches.
    Buffer<std::int8_t> owned;
    std::span<std::int8_t> q,k,v;
    Buffer<float> qs,ks,vs,partial;
    Buffer<BF> mean;
    CUtensorMap key_map{},value_map{};
    bool use_tma=false, fuse_peak=true;
    std::shared_ptr<sm120::SparsePlan> sparse;
    bool sparse_active=false;
    void enable_sparse(int prefix,int keep,bool summaries,float tau=0,cudaStream_t stream=nullptr);
    void set_sparse_tau(float tau);
    double retained_percent(int layers,cudaStream_t stream) const;
    explicit SagePlan(int n,std::span<std::int8_t> qk_storage={},
                      std::span<std::int8_t> v_storage={});
    void run(BF* qkv,BF* out,cudaStream_t stream,bool prepared=false,float* maximum=nullptr);
};
} // namespace undercrank::detail
