#include "video_ffn.cuh"
#include "linear.cuh"
#include "qkv.cuh"
#ifdef UC_SM120
#include "int8_sm120.cuh"
#endif
#include <cuda_fp8.h>
#include <algorithm>
#include <type_traits>

namespace undercrank::detail {
Matmul::Matmul(cudaStream_t s) : stream(s) {
    blas(cublasCreate(&handle), "cublasCreate");
    try {
        blas(cublasSetStream(handle,s), "set GEMM stream");
        blas(cublasLtCreate(&lt), "cublasLtCreate");
    } catch (...) {
        cublasDestroy(handle);
        throw;
    }
}
Matmul::~Matmul() {
    cublasLtDestroy(lt);
    cublasDestroy(handle);
}

void Matmul::enable_int8_fusion() {
#ifdef UC_SM120
    int device;
    cudaDeviceProp prop{};
    check_cuda(cudaGetDevice(&device),"device for INT8 fusion");
    check_cuda(cudaGetDeviceProperties(&prop,device),"INT8 fusion properties");
    if (prop.major!=12 || prop.minor!=0 || prop.multiProcessorCount!=170 ||
        prop.sharedMemPerBlockOptin<sm120::projection_bytes) return;
    check_cuda(cudaFuncSetAttribute(sm120::project_tile,cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    sm120::projection_bytes),"INT8 projection shared memory");
    int8_fusion=true;
#endif
}

static int padded(int rows) {
    if (rows <= 0 || rows > 1000000) throw std::invalid_argument("invalid GEMM row count");
    return std::max(32, (rows + 15) / 16 * 16);
}
// Orthogonal ConvRot basis. Each counter-diagonal H4 digit flips the sign.
__global__ void basis(BF* rotation) {
    int digits=blockIdx.x^threadIdx.x;
    int flips=__popc(digits & (digits>>1) & 0x55);
    rotation[blockIdx.x*256+threadIdx.x]=BF((flips&1) ? -.0625f : .0625f);
}
constexpr int int_tile = 1024;
void Matmul::reserve(int rows, int max_input, int max_output, std::size_t unpack_elements) {
    if (!rotation.size()) {
        rotation=Buffer<BF>(256*256);
        basis<<<256,256,0,stream>>>(rotation.data());
        check_cuda(cudaGetLastError(),"ConvRot basis");
    }
    const std::size_t n = padded(rows);
    const auto tile_bytes=std::max(max_input*sizeof(BF),max_output*sizeof(int));
    const auto bytes=std::max(unpack_elements*sizeof(BF),std::min<std::size_t>(n,int_tile)*tile_bytes);
    if (bytes > scratch.size()) scratch = Buffer<std::byte>(bytes);
    if (n > scales.size()) scales = Buffer<float>(n);
    if (n * max_input > quantized.size()) quantized = Buffer<std::int8_t>(n * max_input);
}

namespace {
constexpr int T = 256;
int grid(std::size_t n) { return int(std::min<std::size_t>(65535, (n+T-1)/T)); }

__device__ float max_abs(float v) {
    __shared__ float warp[8];
    for (int d=16; d; d/=2) v = fmaxf(v,__shfl_down_sync(0xffffffff,v,d));
    if (threadIdx.x%32 == 0) warp[threadIdx.x/32] = v;
    __syncthreads();
    v = threadIdx.x < 8 ? warp[threadIdx.x] : 0.f;
    for (int d=4; d; d/=2) v = fmaxf(v,__shfl_down_sync(0xffffffff,v,d));
    return v;
}

__global__ void amax(const BF* x, std::size_t n, float* result) {
    // FP8 input widths are multiples of eight. Load 16 bytes at once,
    // keeping the reduction in BF16 until the final pair.
    struct alignas(16) Pack { __nv_bfloat162 v[4]; };
    const auto* input=reinterpret_cast<const Pack*>(x);
    auto peak=__float2bfloat162_rn(0.f);
    for (std::size_t i=blockIdx.x*T+threadIdx.x;i<n/8;i+=gridDim.x*T) {
        auto pack=input[i];
        auto a=__hmax2(__habs2(pack.v[0]),__habs2(pack.v[1]));
        auto b=__hmax2(__habs2(pack.v[2]),__habs2(pack.v[3]));
        peak=__hmax2(peak,__hmax2(a,b));
    }
    auto pair=__bfloat1622float2(peak);
    float v=max_abs(fmaxf(pair.x,pair.y));
    if (threadIdx.x == 0) atomicMax(reinterpret_cast<int*>(result), __float_as_int(v));
}

__global__ void convert_fp8(const BF* x, __nv_fp8_e4m3* out, std::size_t n,
                            std::size_t total, const float* maximum, float* scale) {
    float s = fmaxf(1.e-12f, *maximum)*(1.f/448.f);
    if (!blockIdx.x && !threadIdx.x) *scale = s;
    const float inv=1.f/s;
    struct alignas(16) Pack { __nv_bfloat162 v[4]; };
    auto input=reinterpret_cast<const Pack*>(x);
    auto output=reinterpret_cast<uint2*>(out);
    for (std::size_t i = blockIdx.x*T + threadIdx.x; i<total/8; i+=gridDim.x*T) {
        if (i>=n/8) {
            output[i]=make_uint2(0,0);
            continue;
        }
        auto pack=input[i];
        unsigned values[2];
        #pragma unroll
        for (int j=0;j<2;++j) {
            float2 a=__bfloat1622float2(pack.v[2*j]);
            float2 b=__bfloat1622float2(pack.v[2*j+1]);
            values[j]=__nv_fp8x4_e4m3(make_float4(a.x*inv,a.y*inv,b.x*inv,b.y*inv)).__x;
        }
        output[i]=make_uint2(values[0],values[1]);
    }
}

__global__ void unpack(const __nv_fp8_e4m3* w, const float* scale, BF* out, std::size_t n) {
    const float s = float(BF(*scale));
    for (std::size_t i = blockIdx.x*T + threadIdx.x; i<n; i+=gridDim.x*T)
        out[i] = BF(float(w[i])*s);
}

struct alignas(8) Bf4 { BF v[4]; };

__global__ void quant_rows(const BF* x, std::int8_t* out, float* scales, int cols, int rows) {
    __shared__ float s;
    const std::size_t offset = std::size_t(blockIdx.x)*cols;
    auto dst=reinterpret_cast<char4*>(out+offset);
    if (blockIdx.x>=rows) {
        if (!threadIdx.x) scales[blockIdx.x]=0;
        for (int i=threadIdx.x;i<cols/4;i+=T) dst[i]=make_char4(0,0,0,0);
        return;
    }
    auto src=reinterpret_cast<const Bf4*>(x+offset);
    float v = 0;
    for (int i=threadIdx.x;i<cols/4;i+=T) {
        auto a=src[i];
        #pragma unroll
        for (int j=0;j<4;++j) v=fmaxf(v,fabsf(float(a.v[j])));
    }
    v = max_abs(v);
    if (!threadIdx.x) scales[blockIdx.x] = s = fmaxf(v,1.e-12f)*(1.f/127.f);
    __syncthreads();
    // Use the approximate quotient before rounding ConvRot ties to even.
    for (int i=threadIdx.x;i<cols/4;i+=T) {
        auto a=src[i];
        dst[i]=make_char4(__float2int_rn(__fdividef(float(a.v[0]),s)),
                          __float2int_rn(__fdividef(float(a.v[1]),s)),
                          __float2int_rn(__fdividef(float(a.v[2]),s)),
                          __float2int_rn(__fdividef(float(a.v[3]),s)));
    }
}

__global__ void dequant4(const int4* values,const float* row,const float* col,
                         Bf4* y,int width,bool scalar) {
    int c=blockIdx.x*T+threadIdx.x;
    if (c>=width) return;
    int i=blockIdx.y*width+c;
    int4 a=values[i];
    float r=row[blockIdx.y];
    float4 w=scalar ? make_float4(col[0],col[0],col[0],col[0]) : reinterpret_cast<const float4*>(col)[c];
    y[i]=Bf4{{BF(float(a.x)*r*w.x),BF(float(a.y)*r*w.y),BF(float(a.z)*r*w.z),BF(float(a.w)*r*w.w)}};
}

__global__ void dequant(const int* values, const float* row, const float* col,
                        BF* y, int cols, int count, bool scalar) {
    for (int i=blockIdx.x*T+threadIdx.x; i<count; i+=gridDim.x*T)
        y[i] = BF(float(values[i])*row[i/cols]*col[scalar ? 0 : i%cols]);
}

struct Layout {
    cublasLtMatrixLayout_t d{};
    Layout(cudaDataType_t t, int rows, int columns) {
        blas(cublasLtMatrixLayoutCreate(&d,t,rows,columns,rows), "matrix layout");
    }
    ~Layout() { cublasLtMatrixLayoutDestroy(d); }
};
struct Op {
    cublasLtMatmulDesc_t d{};
    Op() { blas(cublasLtMatmulDescCreate(&d,CUBLAS_COMPUTE_32F,CUDA_R_32F), "matmul descriptor"); }
    ~Op() { cublasLtMatmulDescDestroy(d); }
    template<class V> void set(cublasLtMatmulDescAttributes_t k, V value) {
        blas(cublasLtMatmulDescSetAttribute(d,k,&value,sizeof(value)), "matmul attribute");
    }
};

void fp8(Matmul& m, Matrix w, const BF* x, BF* y, int rows, int count,bool have_max) {
    const std::size_t n = std::size_t(rows)*w.in;
    float* maximum = m.scales.data()+1;
    if (!have_max) {
        check_cuda(cudaMemsetAsync(maximum,0,4,m.stream), "zero maximum");
        amax<<<std::min(8192,grid(n/8)),T,0,m.stream>>>(x,n,maximum);
    }
    convert_fp8<<<grid(n/8),T,0,m.stream>>>(x,reinterpret_cast<__nv_fp8_e4m3*>(m.quantized.data()),
        n,std::size_t(count)*w.in,maximum,m.scales.data());
    check_cuda(cudaGetLastError(), "activation FP8");
    Op op;
    op.set(CUBLASLT_MATMUL_DESC_TRANSA,CUBLAS_OP_T);
    op.set(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,w.scale);
    op.set(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,m.scales.data());
    Layout a(CUDA_R_8F_E4M3,w.in,w.out), b(CUDA_R_8F_E4M3,w.in,count), d(CUDA_R_16BF,w.out,count);
    float alpha=1.f, beta=0.f;
    const cublasLtMatmulAlgo_t* algorithm=nullptr;
    // Separate cached choices for the two measured H3 projection layouts.
    if (have_max && count==32224 && w.in==D && w.out==3*A) {
        if (!m.qkv_checked) {
            m.qkv_selected=select_projection(m.lt,op.d,a.d,b.d,d.d,m.qkv_algo);
            m.qkv_checked=true;
        }
        if (m.qkv_selected) algorithm=&m.qkv_algo;
    } else if (have_max && count==32224 && w.in==D && w.out==2*F) {
        if (!m.fc1_checked) {
            m.fc1_selected=select_projection(m.lt,op.d,a.d,b.d,d.d,m.fc1_algo);
            m.fc1_checked=true;
        }
        if (m.fc1_selected) algorithm=&m.fc1_algo;
    }
    blas(cublasLtMatmul(m.lt,op.d,&alpha,w.weight,a.d,m.quantized.data(),b.d,&beta,
                        y,d.d,y,d.d,algorithm,m.workspace.data(),m.workspace.bytes(),m.stream), "FP8 GEMM");
}

void int8(Matmul& m, Matrix w, const BF* x, BF* y, int rows, int count) {
    const bool rotate=w.quant==Quant::int8_convrot;
    if (!w.scale || w.in%(rotate ? T : 4) || w.out>65536 || w.in>65536)
        throw std::invalid_argument("invalid INT8 matrix");
    // The tail of the activation buffer is idle during INT8 projections.
    // Use it for larger tiles without increasing the allocation. Rotation
    // and INT32 accumulation have disjoint lifetimes on the same stream.
    // A 1024-row H3 QKV tile keeps the INT32 result down to 84 MiB.
    const bool long_qkv=rows>=96*1024 && rows<=128*1024 && w.in==D && w.out==3*A;
    int preferred=long_qkv ? int_tile : w.out<=D ? 2048 : max_int8_tile;
#ifdef UC_SM120
    // Tensor maps are passed by value into each graph node. Rebuild them
    // per projection because the current layer may be in a streaming slot.
    CUtensorMap inputs{},weights{};
    const bool fused=m.int8_fusion && rotate && w.in==D && (w.out==3*A || w.out==2*F) &&
        rows>=sm120::projection_rows && m.quantized.bytes()>=
            std::size_t(sm120::projection_rows)*(D+sizeof(int)*w.out) &&
        sm120::encode(inputs,m.quantized.data(),D,sm120::projection_rows,64) &&
        sm120::encode(weights,static_cast<const std::int8_t*>(w.weight),D,w.out,64);
    if (fused) preferred=sm120::projection_rows;
#endif
    const std::size_t prefix=std::size_t(preferred)*w.in;
    const auto required=preferred*std::max(w.in*sizeof(BF),w.out*sizeof(int));
    const bool shared=count>=preferred && prefix+required<=m.quantized.bytes();
    const int tile=shared ? preferred : int_tile;
    auto raw=shared ? reinterpret_cast<int*>(m.quantized.data()+prefix)
                    : reinterpret_cast<int*>(m.scratch.data());
    auto rotated = reinterpret_cast<BF*>(raw);
    const int one=1, zero=0;
    for (int start=0; start<count; start+=tile) {
        const int height = std::min(count-start,tile);
        const int used = std::min(rows-start,height);
        const auto elements=std::size_t(used)*w.in;
        if (!shared && (m.scratch.bytes()<std::size_t(height)*w.out*sizeof(int) ||
                        (rotate && m.scratch.bytes()<elements*sizeof(BF))))
            throw std::length_error("insufficient INT8 scratch");
        auto input=x+std::size_t(start)*w.in;
        if (rotate) {
            const float alpha=1.f,beta=0.f;
            blas(cublasGemmEx(m.handle,CUBLAS_OP_N,CUBLAS_OP_N,T,int(elements/T),T,&alpha,
                 m.rotation.data(),CUDA_R_16BF,T,input,CUDA_R_16BF,T,&beta,
                 rotated,CUDA_R_16BF,T,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT), "ConvRot rotation");
            input=rotated;
        }
        quant_rows<<<height,T,0,m.stream>>>(input,m.quantized.data(),m.scales.data(),w.in,used);
        check_cuda(cudaGetLastError(), "INT8 input");
#ifdef UC_SM120
        if (fused && used==sm120::projection_rows) {
            sm120::project_tile<<<32*(w.out/128),128,sm120::projection_bytes,m.stream>>>(
                inputs,weights,m.scales.data(),w.scale,y+std::size_t(start)*w.out,w.out);
            check_cuda(cudaGetLastError(),"fused INT8 projection");
            continue;
        }
#endif
        blas(cublasGemmEx(m.handle,CUBLAS_OP_T,CUBLAS_OP_N,w.out,height,w.in,&one,
             w.weight,CUDA_R_8I,w.in,m.quantized.data(),CUDA_R_8I,w.in,&zero,
             raw,CUDA_R_32I,w.out,CUBLAS_COMPUTE_32I,CUBLAS_GEMM_DEFAULT), "INT8 GEMM");
        auto output=y+std::size_t(start)*w.out;
        if (w.out%4==0) {
            dim3 blocks((w.out/4+T-1)/T,used);
            dequant4<<<blocks,T,0,m.stream>>>(reinterpret_cast<const int4*>(raw),m.scales.data(),
                w.scale,reinterpret_cast<Bf4*>(output),w.out/4,w.quant==Quant::int8_tensor);
        } else {
            dequant<<<grid(used*w.out),T,0,m.stream>>>(raw,m.scales.data(),w.scale,
                output,w.out,used*w.out,w.quant==Quant::int8_tensor);
        }
        check_cuda(cudaGetLastError(), "INT8 output");
    }
}

// Compute the maximum after BF16 rounding in the same pass as SwiGLU.
template<bool First>
__global__ void video_gate(const BF* wide,BF* temp,int n,float* peak) {
    float max_value=0;
    for(int i=blockIdx.x*T+threadIdx.x;i<n;i+=gridDim.x*T) {
        const int j=i+(i/8192)*8192;
        const float v=wide[j+(First?0:8192)];
        BF y=BF(v/(1.f+expf(-v)))*wide[j+(First?8192:0)];
        temp[i]=y;
        max_value=fmaxf(max_value,fabsf(float(y)));
    }
    max_value=max_abs(max_value);
    if(!threadIdx.x) atomicMax(reinterpret_cast<int*>(peak),__float_as_int(max_value));
}
} // namespace

VideoFFN::VideoFFN(int rows):activation(std::size_t(padded(rows))*8192),capacity(rows) {}

void VideoFFN::gate(const BF* wide,BF* temp,int rows,bool first,cudaStream_t s) {
    check_cuda(cudaMemsetAsync(peak.data(),0,sizeof(float),s),"reset gate peak");
    int n=rows*8192;
    auto fn=first ? video_gate<true> : video_gate<false>;
    fn<<<std::min(8192,grid(n)),T,0,s>>>(wide,temp,n,peak.data());
    check_cuda(cudaGetLastError(),"video FFN gate");
}

void VideoFFN::quantize(const BF* x,std::byte* dst,float* factor,int n,int count,bool have_peak,cudaStream_t s) {
    if(!have_peak) {
        check_cuda(cudaMemsetAsync(peak.data(),0,sizeof(float),s),"reset FFN peak");
        amax<<<std::min(8192,grid(n/8)),T,0,s>>>(x,n,peak.data());
    }
    convert_fp8<<<grid(count/8),T,0,s>>>(x,reinterpret_cast<__nv_fp8_e4m3*>(dst),
                                       n,count,peak.data(),factor);
    check_cuda(cudaGetLastError(),"video FFN quantization");
}

void VideoFFN::project(Matmul& m,const Packed& w,const BF* bias,const BF* x,BF* y,
                       int rows,int in,int out,bool have_peak) {
    int count=padded(rows);
    quantize(x,activation.data(),scale.data(),rows*in,count*in,have_peak,m.stream);
    Op op;
    op.set(CUBLASLT_MATMUL_DESC_TRANSA,CUBLAS_OP_T);
    op.set(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,w.scale.data());
    op.set(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,scale.data());
    op.set(CUBLASLT_MATMUL_DESC_EPILOGUE,CUBLASLT_EPILOGUE_BIAS);
    op.set(CUBLASLT_MATMUL_DESC_BIAS_POINTER,bias);
    op.set(CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,CUDA_R_16BF);
    Layout a(CUDA_R_8F_E4M3,in,out),b(CUDA_R_8F_E4M3,in,count),d(CUDA_R_16BF,out,count);
    const float alpha=1,beta=0;
    blas(cublasLtMatmul(m.lt,op.d,&alpha,w.data.data(),a.d,activation.data(),b.d,&beta,
                        y,d.d,y,d.d,nullptr,m.workspace.data(),m.workspace.bytes(),m.stream),"FP8 video FFN");
}

template<class Scalar>
static void biased(Matmul& m,const Scalar* w,const Scalar* bias,const Scalar* x,Scalar* y,int rows,int in,int out,
                   VideoFC1* plan=nullptr) {
    constexpr auto type=std::is_same_v<Scalar,BF> ? CUDA_R_16BF : CUDA_R_32F;
    Op op;
    op.set(CUBLASLT_MATMUL_DESC_TRANSA,CUBLAS_OP_T);
    op.set(CUBLASLT_MATMUL_DESC_EPILOGUE,CUBLASLT_EPILOGUE_BIAS);
    op.set(CUBLASLT_MATMUL_DESC_BIAS_POINTER,bias);
    Layout a(type,in,out),b(type,in,rows),d(type,out,rows);
    const float alpha=1,beta=0;
    if (plan && type==CUDA_R_16BF && rows==1797 && in==2048 && out==16384) {
        if (!plan->checked) {
            plan->selected=select_projection(m.lt,op.d,a.d,b.d,d.d,plan->algo,Projection::video_fc1);
            plan->checked=true;
        }
        if (plan->selected) {
            blas(cublasLtMatmul(m.lt,op.d,&alpha,w,a.d,x,b.d,&beta,y,d.d,y,d.d,&plan->algo,
                                m.workspace.data(),m.workspace.bytes(),m.stream),"video FC1");
            return;
        }
    }
    // The workspace bound affects split-K selection and the reduction order.
    const std::size_t bytes=m.workspace.bytes();
    cublasLtMatmulPreference_t pref{};
    blas(cublasLtMatmulPreferenceCreate(&pref),"addmm preference");
    struct Release {
        cublasLtMatmulPreference_t p;
        ~Release() { cublasLtMatmulPreferenceDestroy(p); }
    } release{pref};
    blas(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
         &bytes,sizeof(bytes)),"addmm workspace");
    cublasLtMatmulHeuristicResult_t result{};
    int count=0;
    blas(cublasLtMatmulAlgoGetHeuristic(m.lt,op.d,a.d,b.d,d.d,d.d,pref,1,&result,&count),"addmm algorithm");
    blas(cublasLtMatmul(m.lt,op.d,&alpha,w,a.d,x,b.d,&beta,y,d.d,y,d.d,count ? &result.algo : nullptr,
                        m.workspace.data(),bytes,m.stream),"biased projection");
}

void biased_bf16(Matmul& m,const BF* w,const BF* bias,const BF* x,BF* y,int rows,int in,int out,
                 VideoFC1* plan) {
    biased(m,w,bias,x,y,rows,in,out,plan);
}
void biased_fp32(Matmul& m,const float* w,const float* bias,const float* x,float* y,int rows,int in,int out) {
    biased(m,w,bias,x,y,rows,in,out);
}

// y must hold padded(rows) rows for tensor-core alignment.
void project(Matmul& m, Matrix w, const BF* input, BF* output, int rows,bool have_max) {
    auto count = padded(rows);
    if (w.in <= 0 || (w.in%8 && w.quant==Quant::fp8) || w.out <= 0 || std::size_t(count)*w.in > m.quantized.size() ||
        std::size_t(count) > m.scales.size()) throw std::length_error("unreserved projection");
    if (w.quant == Quant::fp8) return fp8(m,w,input,output,rows,count,have_max);
    if (is_int8(w.quant)) return int8(m,w,input,output,rows,count);
    auto weights = w.weight;
    if (w.quant == Quant::fp8_weight_only) {
        std::size_t n = std::size_t(w.out)*w.in;
        if (m.scratch.bytes() < n*sizeof(BF)) throw std::length_error("insufficient unpack scratch");
        unpack<<<grid(n),T,0,m.stream>>>(static_cast<const __nv_fp8_e4m3*>(weights),
                                        w.scale,reinterpret_cast<BF*>(m.scratch.data()),n);
        check_cuda(cudaGetLastError(), "unpack FP8");
        weights = m.scratch.data();
    }
    const float one=1, zero=0;
    blas(cublasGemmEx(m.handle,CUBLAS_OP_T,CUBLAS_OP_N,w.out,rows,w.in,&one,
            weights,CUDA_R_16BF,w.in,input,CUDA_R_16BF,w.in,&zero,output,CUDA_R_16BF,w.out,
            CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT), "BF16 GEMM");
}
}  // namespace undercrank::detail
