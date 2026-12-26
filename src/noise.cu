#include "noise.cuh"
#include <undercrank/gpu.hpp>
#include <curand_kernel.h>
#include <algorithm>

namespace undercrank::detail {
namespace {
__global__ void normal(float* out,std::size_t n,std::uint64_t seed,std::uint64_t offset) {
    const unsigned lane=blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned stride=gridDim.x*blockDim.x;
    curandStatePhilox4_32_10_t state;
    curand_init(seed,lane,offset,&state);
    for (std::size_t i=lane;i<n;i+=stride*4) {
        float4 v=curand_normal4(&state);
        out[i]=v.x;
        if (i+stride<n) out[i+stride]=v.y;
        if (i+stride*2<n) out[i+stride*2]=v.z;
        if (i+stride*3<n) out[i+stride*3]=v.w;
    }
}
}
std::vector<float> Noise::draw(std::size_t n) {
    if (!n || n>2147483647) throw std::invalid_argument("invalid noise tensor size");
    int id;
    cudaDeviceProp props;
    check_cuda(cudaGetDevice(&id),"noise device");
    check_cuda(cudaGetDeviceProperties(&props,id),"noise geometry");
    int limit=props.multiProcessorCount*(props.maxThreadsPerMultiProcessor/256);
    int blocks=std::min(limit,int((n+255)/256));
    Stream stream;
    Buffer<float> storage(n);
    normal<<<blocks,256,0,stream>>>(storage.data(),n,seed,offset);
    check_cuda(cudaGetLastError(),"Philox noise");
    std::vector<float> result(n);
    check_cuda(cudaMemcpyAsync(result.data(),storage.data(),storage.bytes(),cudaMemcpyDeviceToHost,stream),"noise");
    stream.sync();
    offset+=4*((n-1)/(1024*blocks)+1);
    return result;
}
}
