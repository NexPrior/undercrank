#include "sage.cuh"
#ifdef UC_SAGE
#include <cuda_fp8.h>
#include <cuda_pipeline_primitives.h>
#ifdef UC_SM120
#include "sparse.cuh"
#endif
#include <qattn/qk_int_sv_f8_cuda_sm89.cuh>

namespace undercrank::detail {
namespace {
// Per-channel K means and V peaks, reduced over time in two passes.
// Interleave 32 partial sums within each time window. Consecutive
// groups of 128 highly correlated keys lose precision near BF16 ties.
constexpr int lanes=32, window=lanes*128;
int partitions(int n) { return ((n+window-1)/window)*lanes; }
__global__ void partials(const BF* x,float* partial,int n) {
    int col=blockIdx.x*blockDim.x+threadIdx.x;
    float sum=0,peak=0;
    const int start=(blockIdx.y/lanes)*window;
    for (int t=start+blockIdx.y%lanes;t<min(n,start+window);t+=lanes) {
        auto row=x+std::size_t(t)*3*A+col;
        sum+=float(row[A]);
        peak=fmaxf(peak,fabsf(float(row[2*A])));
    }
    partial[blockIdx.y*2*A+col]=sum;
    partial[blockIdx.y*2*A+A+col]=peak;
}
__global__ void finish(float* partial,BF* mean,float* vs,int n) {
    int col=blockIdx.x*blockDim.x+threadIdx.x;
    float sum=0,peak=1.e-7f;
    for (int b=0;b<(n+window-1)/window;++b) {
        float group[lanes];
        #pragma unroll
        for (int j=0;j<lanes;++j) {
            int i=(b*lanes+j)*2*A+col;
            group[j]=partial[i];
            peak=fmaxf(peak,partial[i+A]);
        }
        #pragma unroll
        for (int d=lanes/2;d;d/=2) {
            #pragma unroll
            for (int j=0;j<d;++j) group[j]+=group[j+d];
        }
        sum+=group[0];
    }
    mean[col]=BF(sum*(1.f/n));
    vs[col]=peak/2.25f;
    // The FP8 rounding boundary depends on the order of these divisions.
    // Reuse the consumed partial sum to avoid inverting a rounded scale.
    partial[col]=2.25f/peak;
}
// Each CTA quantizes a 32-query or 64-key region of one head.
template<int height>
__global__ void quant(const BF* x,const BF* mean,int8_t* y,float* scales,int n,int pitch) {
    constexpr int threads=256,items=height*K/threads;
    int head=blockIdx.y;
    int col=head*K+threadIdx.x%K;
    int first=blockIdx.x*height+threadIdx.x/K;
    float bias=mean?float(mean[col]):0.f;
    float values[items],peak=1.e-7f;
    #pragma unroll
    for (int i=0;i<items;++i) {
        int t=first+i*2;
        float val=t<n ? float(x[std::size_t(t)*3*A+col])-bias : 0.f;
        values[i]=val;
        peak=fmaxf(peak,fabsf(val));
    }
    __shared__ float shared[8];
    for (int d=16;d;d/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
    if (!(threadIdx.x%32)) shared[threadIdx.x/32]=peak;
    __syncthreads();
    peak=shared[threadIdx.x%8];
    for (int d=4;d;d/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
    if (!threadIdx.x) scales[head*pitch+blockIdx.x]=peak/127.f;
    float mult=127.f/peak;
    #pragma unroll
    for (int i=0;i<items;++i) {
        int t=first+i*2;
        if (t<n) y[std::size_t(t)*A+col]=int8_t(__float2int_rn(values[i]*mult));
    }
}
__global__ void transpose_v(const BF* x,const float* multiplier,int8_t* v,int n,int padded) {
    __shared__ unsigned char tile[32][36];
    int t=blockIdx.y*32, c=blockIdx.x*32;
    int col=c+threadIdx.x;
    float mult=multiplier[col];
    #pragma unroll
    for (int i=threadIdx.y;i<32;i+=8) {
        int dst=(i&16)+(i%2)+((i>>3)&1)*2+((i>>1)&3)*4;
        float value=t+i<n ? float(x[std::size_t(t+i)*3*A+col])*mult : 0.f;
        tile[threadIdx.x][dst]=__nv_fp8_e4m3(value).__x;
    }
    __syncthreads();
    #pragma unroll
    for (int j=threadIdx.y;j<32;j+=8)
        v[std::size_t(c+j)*padded+t+threadIdx.x]=tile[j][threadIdx.x];
}
struct alignas(8) Group { BF x[4]; };

// Four consecutive FP8 bytes come from rows r, r+1, r+8, r+9 in
// the Sage V permutation. Convert them together before transposing.
__global__ void pack_values(const BF* x,const float* multiplier,int8_t* v,int n,int padded) {
    __shared__ unsigned tile[4][16][33];
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    int col=blockIdx.x*K+lane*4;
    int base=blockIdx.y*64;
    float gains[4];
    #pragma unroll
    for(int j=0;j<4;++j) gains[j]=multiplier[col+j];
    #pragma unroll
    for(int slot=warp;slot<16;slot+=8) {
        int start=base+16*(slot/4)+2*(slot%4);
        float data[4][4];
        #pragma unroll
        for(int i=0;i<4;++i) {
            int row=start+8*(i/2)+i%2;
            Group values{};
            if(row<n) values=*reinterpret_cast<const Group*>(x+std::size_t(row)*3*A+col);
            #pragma unroll
            for(int j=0;j<4;++j) data[j][i]=row<n ? float(values.x[j])*gains[j] : 0.f;
        }
        #pragma unroll
        for(int j=0;j<4;++j)
            tile[j][slot][lane]=__nv_fp8x4_e4m3(make_float4(data[j][0],data[j][1],data[j][2],data[j][3])).__x;
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<4;++j) {
        #pragma unroll
        for(int i=threadIdx.x/16;i<32;i+=16) {
            auto dst=v+std::size_t(blockIdx.x*K+4*i+j)*padded+base;
            reinterpret_cast<unsigned*>(dst)[lane%16]=tile[j][lane%16][i];
        }
    }
}
constexpr auto gran=QuantGranularity::kPerWarp;
auto kernel() {
    return qk_int_sv_f8_attn_kernel<128,64,32,64,128,DataType::kInt8,gran,gran,
           float,true,BF,ComputeUnit::kCudaCore,MaskMode::kNone,false,true,false,true>;
}
}
SagePlan::SagePlan(int n,std::span<int8_t> qk,std::span<int8_t> values):rows(n) {
    if (n<1 || n>196608) throw std::invalid_argument("invalid SageAttention row count");
    int blocks=(n+127)/128;
    const std::size_t count=std::size_t(n)*A, padded=std::size_t((n+63)/64)*64*A;
    const std::size_t extra_qk=qk.size()<2*count ? 2*count : 0;
    const std::size_t extra_v=values.size()<padded ? padded : 0;
    if (extra_qk || extra_v) {
        owned=Buffer<int8_t>(extra_qk+extra_v);
        if (extra_qk) qk={owned.data(),extra_qk};
        if (extra_v) values={owned.data()+extra_qk,extra_v};
    }
    q=qk.first(count);
    k=qk.subspan(count,count);
    v=values.first(padded);
    qs=Buffer<float>(H*blocks*4);
    ks=Buffer<float>(H*((n+63)/64));
    vs=Buffer<float>(A);
    partial=Buffer<float>(std::size_t(partitions(n))*2*A);
    mean=Buffer<BF>(A);
    check_cuda(cudaFuncSetAttribute(kernel(),cudaFuncAttributeMaxDynamicSharedMemorySize,32768),"Sage shared memory");
#ifdef UC_SM120
    // Same bounds as SparsePlan, including partial final tiles.
    if (n>=1024 && n<=128*1024) {
        int device;
        cudaDeviceProp prop{};
        check_cuda(cudaGetDevice(&device),"current device");
        check_cuda(cudaGetDeviceProperties(&prop,device),"device properties");
        use_tma=prop.major==12 && prop.minor==0 && prop.sharedMemPerBlockOptin>=sm120::shared_bytes;
        if (use_tma) {
            if (!sm120::encode(key_map,k.data(),A,n,128) ||
                !sm120::encode(value_map,v.data(),(n+63)/64*64,A,64))
                throw std::runtime_error("cannot encode Sage attention tensor maps");
            check_cuda(cudaFuncSetAttribute(sm120::attend<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,
                       sm120::shared_bytes),"SM120 attention with peak shared memory");
            check_cuda(cudaFuncSetAttribute(sm120::attend<false>,cudaFuncAttributeMaxDynamicSharedMemorySize,
                       sm120::shared_bytes),"SM120 attention shared memory");
        }
    }
#endif
}
void SagePlan::set_sparse_tau(float tau) {
#ifdef UC_SM120
    if (sparse && sparse->tau>0 && tau>0 && std::isfinite(tau)) {
        sparse->tau=tau;
        return;
    }
#endif
    throw std::logic_error("expected dynamic sparse plan");
}
double SagePlan::retained_percent(int layers,cudaStream_t s) const {
#ifdef UC_SM120
    if(sparse && layers>0) {
        const auto& p=*sparse;
        int eligible=p.tiles-p.first_k-2;
        if(!eligible) return 0;
        if(!p.selected.size()) return 100.*(p.count-p.first_k-2)/eligible;
        unsigned long long total=0;
        check_cuda(cudaMemcpyAsync(&total,p.selected.data(),sizeof(total),cudaMemcpyDeviceToHost,s),"selected tiles");
        check_cuda(cudaStreamSynchronize(s),"selected tile count");
        return 100.*total/(double(layers)*H*(rows/128-p.first_q)*eligible);
    }
#endif
    return 0;
}
void SagePlan::enable_sparse(int prefix,int keep,bool summaries,float tau,cudaStream_t stream) {
#ifdef UC_SM120
    if (use_tma) {
        sparse=std::make_shared<sm120::SparsePlan>(rows,prefix,keep,0,tau,stream);
        sparse->summaries=summaries;
        return;
    }
#endif
    throw std::invalid_argument("sparse attention requires a supported SM120 TMA shape");
}
void SagePlan::run(BF* x,BF* out,cudaStream_t s,bool prepared,float* maximum) {
    if (maximum && !(prepared && use_tma)) throw std::logic_error("peak requires prepared TMA attention");
    if (sparse_active && !(prepared && use_tma))
        throw std::logic_error("sparse attention requires prepared TMA inputs");
    int n=rows,padded=(n+63)/64*64;
    int blocks=(n+127)/128;
    if (!prepared) partials<<<dim3(A/128,partitions(n)),128,0,s>>>(x,partial.data(),n);
    finish<<<A/128,128,0,s>>>(partial.data(),mean.data(),vs.data(),n);
    if (!prepared) quant<32><<<dim3(blocks*4,H),256,0,s>>>(x,nullptr,q.data(),qs.data(),n,blocks*4);
    quant<64><<<dim3(padded/64,H),256,0,s>>>(x+A,mean.data(),k.data(),ks.data(),n,padded/64);
    if (prepared) pack_values<<<dim3(H,padded/64),256,0,s>>>(x+2*A,partial.data(),v.data(),n,padded);
    else transpose_v<<<dim3(A/32,padded/32),dim3(32,8),0,s>>>(x+2*A,partial.data(),v.data(),n,padded);
    check_cuda(cudaGetLastError(),"Sage input preparation");
    auto fn=kernel();
#ifdef UC_SM120
    if (prepared && use_tma) {
        sm120::Input args{q.data(),qs.data(),ks.data(),vs.data(),n};
        if (sparse_active) {
            if (!sparse || maximum) throw std::logic_error("unsupported sparse attention path");
            sparse->prepare(args,k.data(),v.data(),s);
            sparse->run(args,key_map,value_map,out,s);
            return;
        }
        if (maximum) {
            check_cuda(cudaMemsetAsync(maximum,0,sizeof(float),s),"reset attention peak");
            sm120::attend<true><<<dim3(blocks,H),128,sm120::shared_bytes,s>>>(args,key_map,value_map,out,maximum);
        } else {
            sm120::attend<false><<<dim3(blocks,H),128,sm120::shared_bytes,s>>>(args,key_map,value_map,out,nullptr);
        }
        check_cuda(cudaGetLastError(),"SM120 attention");
        return;
    }
#endif
    fn<<<dim3(blocks,H),dim3(32,4),32768,s>>>(q.data(),k.data(),v.data(),out,nullptr,
          qs.data(),ks.data(),vs.data(),nullptr,n,n,1,n*A,A,K,n*A,A,K,padded*A,padded*K,padded,
          n*A,A,K,0.08838834764831845f);
    check_cuda(cudaGetLastError(),"SageAttention");
}
}
#else
namespace undercrank::detail {
SagePlan::SagePlan(int,std::span<int8_t>,std::span<int8_t>){throw std::runtime_error("SageAttention requires UC_SAGE_ROOT");}
void SagePlan::enable_sparse(int,int,bool,float,cudaStream_t){throw std::runtime_error("sparse attention requires UC_SAGE_ROOT");}
void SagePlan::set_sparse_tau(float){throw std::logic_error("SageAttention unavailable");}
double SagePlan::retained_percent(int,cudaStream_t) const{return 0;}
void SagePlan::run(BF*,BF*,cudaStream_t,bool,float*){throw std::logic_error("SageAttention unavailable");}
}
#endif
