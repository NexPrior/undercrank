#pragma once
#include <undercrank/gpu.hpp>
#include <undercrank/weights.hpp>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>

namespace undercrank::detail {

using BF = __nv_bfloat16;
constexpr int D = 5376, H = 56, K = 128, A = H*K, F = 14336;
constexpr int max_int8_tile=8192;
inline void blas(cublasStatus_t status, const char* name) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(name) + ": " + cublasGetStatusString(status));
}

struct Matmul {
    cudaStream_t stream;
    cublasHandle_t handle{};
    cublasLtHandle_t lt{};
    cublasLtMatmulAlgo_t qkv_algo{}, fc1_algo{};
    bool qkv_checked=false, qkv_selected=false;
    bool fc1_checked=false, fc1_selected=false;
    bool int8_fusion=false;
    void enable_int8_fusion();
    // Keep algorithm selection stable for small FP8 and biased BF16 projections.
    Buffer<std::byte> workspace{1ull << 20};
    Buffer<std::byte> scratch;
    Buffer<float> scales;
    Buffer<BF> rotation;
    Buffer<std::int8_t> quantized;
    explicit Matmul(cudaStream_t s);
    Matmul(const Matmul&) = delete;
    ~Matmul();
    void reserve(int rows, int max_input, int max_output, std::size_t unpack_elements);
};

struct Matrix {
    const void* weight;
    const float* scale;
    int out, in;
    Quant quant;
};

struct VideoFC1 {
    cublasLtMatmulAlgo_t algo{};
    bool checked=false, selected=false;
};
void biased_bf16(Matmul& m,const BF* w,const BF* bias,const BF* x,BF* y,int rows,int in,int out,
                 VideoFC1* plan=nullptr);
void biased_fp32(Matmul& m,const float* w,const float* bias,const float* x,float* y,int rows,int in,int out);
void project(Matmul& m, Matrix w, const BF* input, BF* output, int rows, bool have_max=false);
}  // namespace undercrank::detail
