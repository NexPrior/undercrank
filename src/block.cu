#include "block.cuh"
#include "attention.cuh"
#include <math_constants.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace undercrank::detail {

std::vector<float> as_float(const TensorView& t) {
    const bool fp32 = t.dtype == "F32";
    if (!fp32 && t.dtype != "BF16" && t.dtype != "F16")
        throw std::invalid_argument("expected floating point tensor");
    std::vector<float> result(t.data.size() / (fp32 ? 4 : 2));
    if (fp32) std::memcpy(result.data(), t.data.data(), t.data.size());
    else {
        const bool half_type = t.dtype == "F16";
        for (std::size_t i=0; i<result.size(); ++i) {
            unsigned short bits;
            std::memcpy(&bits,t.data.data()+2*i,2);
            result[i] = half_type ? float(__half(__half_raw{bits})) : float(BF(__nv_bfloat16_raw{bits}));
        }
    }
    return result;
}

std::vector<float> time_vectors(const Checkpoint& ck, std::span<const float> times) {
    auto table = as_float(ck.at("adaln_t_table"));
    if (table.size() != 1025*8) throw std::invalid_argument("bad time curve");
    std::vector<float> result;
    for (float t : times) {
        if (!(t >= 0.f && t <= 1.f)) throw std::invalid_argument("time outside [0,1]");
        float x = 1024*t;
        int k = std::min(int(x),1023);
        for (int j=0; j<8; ++j) {
            float a = table[8*k+j], b = table[8*(k+1)+j], f = x-k;
            result.push_back(f < .5f ? std::fma(f,b-a,a) : std::fma(f-1.f,b-a,b));
        }
    }
    return result;
}

BlockWeights::BlockWeights(const Checkpoint& ck, int index, cudaStream_t stream, bool refiner,bool allocate_only) {
    load(ck,index,stream,refiner,nullptr,allocate_only);
}

std::size_t BlockWeights::bytes() const {
    std::size_t size = 0;
    for (const auto& data : storage) size += (data.bytes()+255)/256*256;
    return size;
}

void BlockWeights::load(const Checkpoint& ck, int index, cudaStream_t stream, bool refiner,
                        Buffer<std::byte,true>* staging,bool allocate_only) {
    std::size_t offset=0;
    number=index+(refiner?50:0);
    std::size_t slot = 0;
    mod_weight = mod_bias = nullptr;
    const auto prefix = (refiner ? "token_refiner.blocks." : "blocks.") + std::to_string(index) + ".";
    using Slice = std::span<const std::byte>;
    auto pack = [&](std::initializer_list<Slice> parts) -> const void* {
        std::size_t bytes=0;
        for (auto part : parts) bytes+=part.size();
        if (slot == storage.size()) storage.emplace_back(bytes);
        auto& dst = storage[slot++];
        if (dst.bytes() != bytes) throw std::invalid_argument("incompatible streamed block storage");
        if (allocate_only) return dst.data();
        if (staging) {
            if (offset>staging->bytes() || bytes>staging->bytes()-offset)
                throw std::length_error("insufficient pinned block staging");
            auto host=staging->data()+offset;
            for (auto part : parts) {
                std::memcpy(staging->data()+offset,part.data(),part.size());
                offset+=part.size();
            }
            check_cuda(cudaMemcpyAsync(dst.data(),host,bytes,cudaMemcpyHostToDevice,stream),"staged block upload");
        } else {
            auto ptr=dst.data();
            for (auto part : parts) {
                check_cuda(cudaMemcpyAsync(ptr,part.data(),part.size(),cudaMemcpyHostToDevice,stream),"block upload");
                ptr+=part.size();
            }
        }
        return dst.data();
    };
    auto send = [&](const void* src,std::size_t bytes) {
        return pack({Slice(static_cast<const std::byte*>(src),bytes)});
    };
    auto matrix = [&](std::string name, int out, int in) {
        const auto& w = ck.at(prefix+name+".weight");
        if (w.shape != std::vector<std::size_t>{std::size_t(out),std::size_t(in)} ||
            (w.quant == Quant::none && w.dtype != "BF16")) throw std::invalid_argument("invalid projection: "+name);
        if (ck.original_dit() && name=="mlp.fc1") {
            // Diffusers stores [value, gate]. The fused activation consumes [gate, value].
            auto half=w.data.size()/2;
            return Matrix{pack({w.data.subspan(half),w.data.first(half)}),nullptr,out,in,Quant::none};
        }
        const float* scale = nullptr;
        if (w.quant != Quant::none) {
            const auto& s = ck.at(prefix+name+".weight_scale");
            scale = static_cast<const float*>(send(s.data.data(),s.data.size()));
        }
        return Matrix{send(w.data.data(),w.data.size()), scale, out, in, w.quant};
    };
    auto norm = [&](std::string key, int width) {
        const auto& t = ck.at(prefix+key+".weight");
        if (t.dtype != "BF16" || t.data.size() != width*sizeof(BF)) throw std::invalid_argument("invalid norm "+key);
        return static_cast<const BF*>(send(t.data.data(),t.data.size()));
    };
    // Host staging arrays must stay alive until the upload stream completes.
    std::vector<float> w,b;
    if (!refiner && !ck.original_dit()) {
        w = as_float(ck.at(prefix+"adaln_proj.linear.weight"));
        b = as_float(ck.at(prefix+"adaln_proj.linear.bias"));
        if (w.size() != D*18*8 || b.size() != D*18) throw std::invalid_argument("invalid modulation");
        mod_weight = static_cast<const float*>(send(w.data(),w.size()*sizeof(float)));
        mod_bias = static_cast<const float*>(send(b.data(),b.size()*sizeof(float)));
    }
    norm1 = norm("norm1",D);
    norm2 = norm("norm2",D);
    qn = norm("attn.q_norm",K);
    kn = norm("attn.k_norm",K);
    if (ck.original_dit()) {
        auto part = [&](const std::string& name) {
            const auto& t=ck.at(prefix+"attn.to_"+name+".weight");
            if (t.dtype!="BF16" || t.shape!=std::vector<std::size_t>{A,D})
                throw std::invalid_argument("invalid split attention projection");
            return t.data;
        };
        qkv=Matrix{pack({part("q"),part("k"),part("v")}),nullptr,3*A,D,Quant::none};
    } else qkv = matrix("attn.qkv_proj",3*A,D);
    out = matrix("attn.out_proj",D,A);
    fc1 = matrix("mlp.fc1",2*F,D);
    fc2 = matrix("mlp.fc2",D,F);
    if (!allocate_only && !staging) check_cuda(cudaStreamSynchronize(stream),"block upload completion");
}

namespace {
constexpr int T = 256;
constexpr int norm_threads=128;
__device__ float sum_warp(float v) {
    for (int s=16;s;s/=2) v += __shfl_xor_sync(0xffffffff,v,s);
    return v;
}
__device__ float sum_block(float v) {
    __shared__ float sums[8];
    v = sum_warp(v);
    if (threadIdx.x%32 == 0) sums[threadIdx.x/32] = v;
    __syncthreads();
    return sum_warp(threadIdx.x%32 < blockDim.x/32 ? sums[threadIdx.x%32] : 0.f);
}

__global__ void modulation(const float* w, const float* b, const float* times, BF* y, int width) {
    int i = blockIdx.x*T+threadIdx.x;
    if (i >= width) return;
    float acc = 0.f;
    // A single time uses two independent four-term dot products. For
    // multiple times, round each product before accumulating the row.
    if (gridDim.y==1) {
        float high=0.f;
        #pragma unroll
        for (int j=0;j<4;++j) {
            acc=fmaf(w[i*8+j],times[j],acc);
            high=fmaf(w[i*8+4+j],times[4+j],high);
        }
        acc+=high;
    } else {
        #pragma unroll
        for (int j=0;j<8;++j) acc+=__fmul_rn(w[i*8+j],times[blockIdx.y*8+j]);
    }
    y[blockIdx.y*width+i] = BF(acc+b[i]);
}

// Keep four adjacent samples in each lane for the FP32 sum of squares.
// Dense, residual and output paths use the same reduction tree.
struct alignas(8) Quad { BF v[4]; };
__device__ Quad four(const BF* ptr) { return *reinterpret_cast<const Quad*>(ptr); }
__device__ void put(BF* ptr,Quad value) { *reinterpret_cast<Quad*>(ptr)=value; }
__device__ float squares(float sum,Quad x) {
    #pragma unroll
    for (int j=0;j<4;++j) sum+=float(x.v[j])*float(x.v[j]);
    return sum;
}
__global__ void normalize(const BF* x, const BF* norm, const BF* mod,
                          const int* indices, int part, BF* y) {
    const std::size_t row = blockIdx.x;
    x += row*D;
    y += row*D;
    float sum=0;
    for (int j=4*threadIdx.x;j<D;j+=4*norm_threads) sum=squares(sum,four(x+j));
    float inv = rsqrtf(sum_block(sum)/D + 1.e-5f);
    if (mod) mod += (part < 0 ? (indices[row]/3)*2 : indices[row]*6+part)*D;
    for (int j=4*threadIdx.x;j<D;j+=4*norm_threads) {
        auto val=four(x+j),weight=four(norm+j);
        #pragma unroll
        for (int k=0;k<4;++k) {
            BF v = BF(float(val.v[k])*inv*float(weight.v[k]));
            if (mod) v = v * (BF(1.f) + mod[D+j+k]) + mod[j+k];
            val.v[k]=v;
        }
        put(y+j,val);
    }
}

__global__ void gate(BF* x, const BF* y, const BF* mod, const int* indices, int part) {
    const std::size_t row = blockIdx.x;
    if (mod) mod += (indices[row]*6+part)*D;
    for (int j=4*threadIdx.x;j<D;j+=4*T) {
        auto i = row*D+j;
        auto state=four(x+i),delta=four(y+i);
        if (mod) {
            auto scale=four(mod+j);
            #pragma unroll
            for (int k=0;k<4;++k) delta.v[k]=scale.v[k]*delta.v[k];
        }
        #pragma unroll
        for (int k=0;k<4;++k) state.v[k]=state.v[k]+delta.v[k];
        put(x+i,state);
    }
}

__device__ void publish(float value,float* maximum) {
    __shared__ float peaks[8];
    for (int d=16;d;d/=2) value=fmaxf(value,__shfl_xor_sync(0xffffffff,value,d));
    if (!(threadIdx.x%32)) peaks[threadIdx.x/32]=value;
    __syncthreads();
    if (threadIdx.x>=32) return;
    value=threadIdx.x<blockDim.x/32 ? peaks[threadIdx.x] : 0.f;
    for (int d=4;d;d/=2) value=fmaxf(value,__shfl_xor_sync(0xffffffff,value,d));
    if (!threadIdx.x) atomicMax(reinterpret_cast<int*>(maximum),__float_as_int(value));
}
template<bool residual,bool cross_layer=false,bool track_peak=true>
__global__ void adaptive(BF* state,const BF* gamma,const BF* mod,const int* ids,BF* y,float* maximum,
                         const BF* previous=nullptr) {
    int row=blockIdx.x;
    state+=std::size_t(row)*D;
    y+=std::size_t(row)*D;
    mod+=ids[row]*6*D;
    constexpr int groups=(D+4*norm_threads-1)/(4*norm_threads);
    Quad values[groups];
    float sum=0,peak=0;
    #pragma unroll
    for (int i=0;i<groups;++i) {
        int j=4*(i*norm_threads+threadIdx.x);
        if (j>=D) continue;
        auto a=four(state+j);
        if constexpr (residual) {
            const BF* gains=cross_layer ? previous+(ids[row]*6+5)*D : mod+2*D;
            auto u=four(y+j),gate=four(gains+j);
            #pragma unroll
            for (int k=0;k<4;++k) a.v[k]=a.v[k]+u.v[k]*gate.v[k];
            put(state+j,a);
        }
        values[i]=a;
        sum=squares(sum,a);
    }
    float inv=rsqrtf(sum_block(sum)/D+1.e-5f);
    if constexpr (residual && !cross_layer) mod+=3*D;
    #pragma unroll
    for (int i=0;i<groups;++i) {
        int j=4*(i*norm_threads+threadIdx.x);
        if (j>=D) continue;
        auto weight=four(gamma+j),shift=four(mod+j),scale=four(mod+D+j);
        Quad out;
        #pragma unroll
        for (int k=0;k<4;++k) {
            BF v=BF(float(values[i].v[k])*inv*float(weight.v[k]));
            v=v*(BF(1.f)+scale.v[k])+shift.v[k];
            out.v[k]=v;
            if constexpr (track_peak) peak=fmaxf(peak,fabsf(float(v)));
        }
        put(y+j,out);
    }
    if constexpr (track_peak) publish(peak,maximum);
}
template<bool track_peak=false>
__global__ void swiglu(const BF* wide,BF* out,float* maximum=nullptr) {
    std::size_t row=blockIdx.x;
    wide+=row*2*F;
    float peak=0.f;
    for (int i=4*threadIdx.x;i<F;i+=4*T) {
        auto a=four(wide+i),b=four(wide+F+i);
        #pragma unroll
        for (int k=0;k<4;++k) {
            float x=float(a.v[k]);
            a.v[k]=BF(x/(1.f+expf(-x)))*b.v[k];
            if constexpr (track_peak) peak=fmaxf(peak,fabsf(float(a.v[k])));
        }
        put(out+row*F+i,a);
    }
    if constexpr (track_peak) publish(peak,maximum);
}

__global__ void prepare_angles(BF* angles,const Position* positions,const float* freq,int n) {
    int i=blockIdx.x*T+threadIdx.x;
    if (i>=n*48) return;
    auto p=positions[i/48];
    int axis=i%48/16;
    float phase=(axis==0?p.t:axis==1?p.h:p.w)*freq[i%16];
    angles[i*2]=BF(cosf(phase));
    angles[i*2+1]=BF(sinf(phase));
}
// A warp owns one head. Two 48-channel halves rotate across lanes 0..23.
__device__ __forceinline__ Quad rotate_head(const BF* base,const BF* weight,const BF* angles,
                                             const Position* positions,const float* freq,int row) {
    int lane=threadIdx.x%32;
    Quad z=four(base),gamma=four(weight+4*lane);
    float inv=rsqrtf(sum_warp(squares(0,z))/K+1.e-5f);
    #pragma unroll
    for (int j=0;j<4;++j) z.v[j]=BF(float(z.v[j])*inv*float(gamma.v[j]));
    if (angles || positions) {
        int partner=lane<12 ? lane+12 : lane-12;
        #pragma unroll
        for (int j=0;j<4;++j) {
            BF other=__ushort_as_bfloat16(__shfl_sync(0xffffffff,unsigned(__bfloat16_as_ushort(z.v[j])),partner));
            if (lane<24) {
                int col=(lane%12)*4+j;
                BF c,s;
                if (angles) {
                    auto a=angles+(std::size_t(row)*48+col)*2;
                    c=a[0];s=a[1];
                } else {
                    auto p=positions[row];
                    float phase=(col<16?p.t:col<32?p.h:p.w)*freq[col%16];
                    c=BF(cosf(phase));s=BF(sinf(phase));
                }
                z.v[j]=z.v[j]*c+(lane<12 ? -other : other)*s;
            }
        }
    }
    return z;
}

__global__ void warp_rope(BF* wide,const BF* qn,const BF* kn,const BF* angles,
                          const Position* positions,const float* freq) {
    constexpr int heads=2*H;
    int i=blockIdx.x*4+threadIdx.x/32;
    int row=i/heads,head=i%heads;
    auto base=wide+std::size_t(row)*3*A+head*K+4*(threadIdx.x%32);
    put(base,rotate_head(base,head<H?qn:kn,angles,positions,freq,row));
}

// Each warp handles every 32nd key within one 4096-row window. Keeping
// the original summation order avoids changing INT8 rounding thresholds.
__global__ void rotate_keys(BF* wide,const BF* kn,const BF* angles,float* partial,int n) {
    const int col=blockIdx.x*512+threadIdx.x*4;
    const int start=blockIdx.y/32*4096;
    float sum[4]={},peak[4]={};
    #pragma unroll 4
    for(int row=start+blockIdx.y%32;row<min(n,start+4096);row+=32) {
        auto base=wide+std::size_t(row)*3*A+A+col;
        auto v=four(base+A);
        auto k=rotate_head(base,kn,angles,nullptr,nullptr,row);
        put(base,k);
        #pragma unroll
        for(int c=0;c<4;++c) {
            sum[c]+=float(k.v[c]);
            peak[c]=fmaxf(peak[c],fabsf(float(v.v[c])));
        }
    }
    auto ptr=partial+blockIdx.y*2*A+col;
    *reinterpret_cast<float4*>(ptr)=make_float4(sum[0],sum[1],sum[2],sum[3]);
    *reinterpret_cast<float4*>(ptr+A)=make_float4(peak[0],peak[1],peak[2],peak[3]);
}

// Keep each 32-row Sage query group in registers until its INT8 scale
// is known. A partial group uses only its live rows for the reduction.
__global__ void packed_query(const BF* wide,const BF* qn,const BF* angles,
                             int8_t* q,float* qs,int n) {
    constexpr int warps=8;
    const int lane=threadIdx.x%32,warp=threadIdx.x/32;
    const int first=blockIdx.x*32+warp,col=blockIdx.y*K+4*lane;
    Quad data[32/warps];
    float peak=1.e-7f;
    #pragma unroll
    for (int j=0;j<32/warps;++j) {
        int row=first+warps*j;
        if (row>=n) continue;
        data[j]=rotate_head(wide+std::size_t(row)*3*A+col,qn,angles,nullptr,nullptr,row);
        #pragma unroll
        for(int k=0;k<4;++k) peak=fmaxf(peak,fabsf(float(data[j].v[k])));
    }
    __shared__ float maxima[warps];
    for(int d=16;d;d/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
    if (!lane) maxima[warp]=peak;
    __syncthreads();
    peak=maxima[lane%warps];
    for(int d=warps/2;d;d/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
    if (!threadIdx.x) qs[blockIdx.y*gridDim.x+blockIdx.x]=__fdividef(peak,127.f);
    float mult=__fdividef(127.f,peak);
    #pragma unroll
    for (int j=0;j<32/warps;++j) {
        int row=first+warps*j;
        if (row>=n) continue;
        auto a=data[j];
        *reinterpret_cast<char4*>(q+std::size_t(row)*A+col)=make_char4(
            __float2int_rn(float(a.v[0])*mult),__float2int_rn(float(a.v[1])*mult),
            __float2int_rn(float(a.v[2])*mult),__float2int_rn(float(a.v[3])*mult));
    }
}

} // namespace

BlockWorkspace::BlockWorkspace(int rows, int times, cudaStream_t stream, bool compact)
    : mm(stream), capacity(rows), max_times(times) {
    if (rows <= 0 || rows > 1000000 || times <= 0 || times > 1024)
        throw std::invalid_argument("invalid block capacity");
    std::size_t n = std::max(32,(rows+15)/16*16);
    mod = Buffer<BF>(2*times*18*D);
    angles = Buffer<BF>(n*96);
    norm = Buffer<BF>(n*D);
    if (compact) {
        // Sage reads BF16 QKV only during packing, before it writes attention
        // output. Reuse the same allocation later as [FC1 tile | all SwiGLU].
        static_assert(3*A==F+F/2);
        fc1_rows=std::max(32,((rows+63)/64)*16);
        const std::size_t tile=std::size_t(fc1_rows)*2*F;
        wide=Buffer<BF>(tile+n*F);
        temp={wide.data()+tile,n*F};
    } else {
        wide=Buffer<BF>(n*2*F);
        separate_temp=Buffer<BF>(n*F);
        temp={separate_temp.data(),separate_temp.size()};
    }
    mm.reserve(rows,F,2*F,std::size_t(D)*F);
}

void BlockWorkspace::enable_sage() {
    // QKV projection and its adapters finish on mm.stream before attention.
    // The output projection is the next user of both scratch buffers.
    sage=std::make_unique<SagePlan>(capacity,
        std::span(mm.quantized.data(),mm.quantized.size()),
        std::span(reinterpret_cast<std::int8_t*>(norm.data()),norm.bytes()));
    if (fuse && sage->use_tma) mm.enable_int8_fusion();
}

bool BlockWorkspace::prepare_qk(int rows,const BF* qn,const BF* kn,BlockInputs inputs,
                                bool main,bool tracing,bool reuse_angles) {
    auto stream=mm.stream;
    if (main && fuse && !reuse_angles)
        prepare_angles<<<(rows*48+T-1)/T,T,0,stream>>>(angles.data(),inputs.positions,inputs.frequencies,rows);
    const bool prepared=sage && rows==capacity && main && fuse && !tracing;
    if (prepared) {
        packed_query<<<dim3((rows+127)/128*4,H),256,0,stream>>>(wide.data(),qn,angles.data(),
                                                               sage->q.data(),sage->qs.data(),rows);
        rotate_keys<<<dim3(A/512,(rows+4095)/4096*32),128,0,stream>>>(wide.data(),kn,angles.data(),
                                                                       sage->partial.data(),rows);
    } else warp_rope<<<rows*2*H/4,128,0,stream>>>(wide.data(),qn,kn,main && fuse ? angles.data() : nullptr,
                                        main ? inputs.positions : nullptr,inputs.frequencies);
    check_cuda(cudaGetLastError(),"QK rotation");
    return prepared;
}

void BlockWorkspace::output_norm(BF* x, int rows, const BF* weight, BlockInputs inputs,
                                 const float* w, const float* b) {
    if (rows <= 0 || rows > capacity || !x || !weight ||
        (w && (!b || !inputs.modulation_rows || !inputs.time_vectors ||
               inputs.time_count < 1 || inputs.time_count > max_times)))
        throw std::invalid_argument("invalid output norm");
    if (w) modulation<<<dim3((2*D+T-1)/T,inputs.time_count),T,0,mm.stream>>>(
        w,b,inputs.time_vectors,mod.data(),2*D);
    normalize<<<rows,norm_threads,0,mm.stream>>>(x,weight,w ? mod.data() : inputs.full_final,inputs.modulation_rows,-1,x);
    check_cuda(cudaGetLastError(),"output norm");
}

void BlockWorkspace::forward(const BlockWeights& w, BF* x, int rows,
                             BlockInputs inputs, const Trace& trace) {
    forward_impl(w,x,rows,inputs,trace,w.mod_weight ? mod.data() : nullptr,nullptr,false);
}

void BlockWorkspace::forward_stack(std::span<const BlockWeights> layers,BF* x,int rows,BlockInputs inputs,
                                   const std::function<void(std::size_t)>& before) {
    const bool chain=fuse && std::all_of(layers.begin(),layers.end(),[](const BlockWeights& w) {
        return w.mod_weight && fused_projections(w.qkv.quant,w.fc1.quant);
    });
    if (!chain) {
        for (std::size_t i=0;i<layers.size();++i) {
            if (before) before(i);
            forward(layers[i],x,rows,inputs);
        }
        return;
    }
    // Keep the previous layer's FFN gate while preparing the next modulation.
    // The pending FC2 result stays in norm until the next adaptive norm reads it.
    const BF* previous=nullptr;
    for (std::size_t i=0;i<layers.size();++i) {
        if (before) before(i);
        auto current=mod.data()+(i%2)*(mod.size()/2);
        forward_impl(layers[i],x,rows,inputs,{},current,previous,i+1<layers.size());
        previous=current;
    }
}

void BlockWorkspace::forward_impl(const BlockWeights& w,BF* x,int rows,BlockInputs inputs,
                                  const Trace& trace,BF* mods,const BF* previous,bool defer_gate) {
    bool main = w.mod_weight || inputs.full_mod;
    if (rows < 1 || rows > capacity || !x ||
        (main && (!inputs.time_vectors || !inputs.modulation_rows || !inputs.positions ||
                  !inputs.frequencies || inputs.time_count < 1 || inputs.time_count > max_times)))
        throw std::invalid_argument("invalid block inputs");
    if (main && (sage || dense) && rows!=capacity)
        throw std::invalid_argument("main block row count differs from the attention plan");
    if (fc1_rows) {
        // The short text refiner uses only the prefix for QKV and FC1.
        if ((!main && rows>fc1_rows) || (main && (rows!=capacity || !sage || !fuse ||
            trace || !fused_projections(w.qkv.quant,w.fc1.quant) || (adapters && !is_int8(w.qkv.quant)))))
            throw std::invalid_argument("incompatible compact workspace");
    }
    auto stream = mm.stream;
    const auto n = std::size_t(rows);
    auto ids = inputs.modulation_rows;
    if (main) {
        if (inputs.full_mod) mods=inputs.full_mod+w.number*inputs.layer_stride;
        else modulation<<<dim3((D*18+T-1)/T,inputs.time_count),T,0,stream>>>(
            w.mod_weight,w.mod_bias,inputs.time_vectors,mods,18*D);
        if (trace) trace("mod",mods,inputs.time_count*18*D);
    }
    auto maximum=mm.scales.data()+1;
    const bool adaptive_norm=fuse && main && fused_projections(w.qkv.quant,w.fc1.quant);
    // INT8 derives its scale per row after optional rotation, never from a global peak.
    const bool merge=adaptive_norm && w.qkv.quant==Quant::fp8;
    if (merge) {
        check_cuda(cudaMemsetAsync(maximum,0,4,stream),"reset norm peak");
        if (previous)
            adaptive<true,true><<<rows,norm_threads,0,stream>>>(x,w.norm1,mods,ids,norm.data(),maximum,previous);
        else adaptive<false><<<rows,norm_threads,0,stream>>>(x,w.norm1,mods,ids,norm.data(),maximum);
    } else if (adaptive_norm) {
        if (previous)
            adaptive<true,true,false><<<rows,norm_threads,0,stream>>>(x,w.norm1,mods,ids,norm.data(),nullptr,previous);
        else adaptive<false,false,false><<<rows,norm_threads,0,stream>>>(x,w.norm1,mods,ids,norm.data(),nullptr);
    } else normalize<<<rows,norm_threads,0,stream>>>(x,w.norm1,mods,ids,0,norm.data());
    if (trace) trace("norm1",norm.data(),n*D);
    project(mm,w.qkv,norm.data(),wide.data(),rows,merge);
    if (adapters) adapters->apply(mm,w.number,0,norm.data(),wide.data(),rows,w.qkv.out);
    if (trace) trace("qkv",wide.data(),n*3*A);
    const bool prepared=prepare_qk(rows,w.qn,w.kn,inputs,main,bool(trace),previous!=nullptr);
    if (trace) {
        for (int j=0;j<2;++j) {
            check_cuda(cudaMemcpy2DAsync(temp.data(),A*sizeof(BF),wide.data()+j*A,3*A*sizeof(BF),
                       A*sizeof(BF),rows,cudaMemcpyDeviceToDevice,stream),"QK trace");
            trace(j ? "k" : "q",temp.data(),n*A);
        }
    }
    // Sparse kernels emit no activation maximum. Let the FP8 projection
    // measure its own input, as it does for non-TMA attention.
    const bool peak=prepared && !sage->sparse_active && sage->use_tma && sage->fuse_peak && w.out.quant==Quant::fp8;
    if (sage && main) sage->run(wide.data(),temp.data(),stream,prepared,peak ? maximum : nullptr);
    else if (dense && main) dense->run();
    else attention(wide.data(),temp.data(),rows,H,stream);
    if (trace) trace("attention",temp.data(),n*A);
    project(mm,w.out,temp.data(),norm.data(),rows,peak);
    if (adapters) adapters->apply(mm,w.number,1,temp.data(),norm.data(),rows,w.out.out);
    if (merge) {
        check_cuda(cudaMemsetAsync(maximum,0,4,stream),"reset residual peak");
        adaptive<true><<<rows,norm_threads,0,stream>>>(x,w.norm2,mods,ids,norm.data(),maximum);
    } else if (adaptive_norm) {
        adaptive<true,false,false><<<rows,norm_threads,0,stream>>>(x,w.norm2,mods,ids,norm.data(),nullptr);
    } else {
        gate<<<rows,T,0,stream>>>(x,norm.data(),mods,ids,2);
        normalize<<<rows,norm_threads,0,stream>>>(x,w.norm2,mods,ids,3,norm.data());
    }
    if (trace) trace("residual",x,n*D);
    if (trace) trace("norm2",norm.data(),n*D);
    bool down=merge && fp8_fc2 && w.fc2.quant==Quant::fp8_weight_only;
    if (fc1_rows && main) {
        // Each FP8 tile consumes the same global norm peak in scales[1]. Keep the
        // next global peak separate until all FC1 projections have finished.
        float* next_peak=mm.scales.data()+2;
        if (down) check_cuda(cudaMemsetAsync(next_peak,0,sizeof(float),stream),"reset tiled peak");
        if (adapters) adapters->prepare_fc1(mm,w.number,norm.data(),rows);
        for (int first=0;first<rows;first+=fc1_rows) {
            const int count=std::min(fc1_rows,rows-first);
            auto input=norm.data()+std::size_t(first)*D;
            auto output=temp.data()+std::size_t(first)*F;
            project(mm,w.fc1,input,wide.data(),count,merge);
            if (adapters && !down) {
                const auto& updates=adapters->layers.at(w.number)[2];
                if (updates.size()==1 && turbo_swiglu(mm,updates.front(),
                        adapters->scratch.data()+std::size_t(first)*updates.front().rank,
                        wide.data(),output,count)) {
                    continue;
                }
            }
            if (adapters) adapters->add_fc1(mm,w.number,wide.data(),rows,first,count,w.fc1.out);
            if (down) swiglu<true><<<count,T,0,stream>>>(wide.data(),output,next_peak);
            else swiglu<<<count,T,0,stream>>>(wide.data(),output);
        }
        if (down) check_cuda(cudaMemcpyAsync(maximum,next_peak,sizeof(float),
                                             cudaMemcpyDeviceToDevice,stream),"publish tiled peak");
    } else {
        project(mm,w.fc1,norm.data(),wide.data(),rows,merge);
        if (adapters) adapters->apply(mm,w.number,2,norm.data(),wide.data(),rows,w.fc1.out);
        if (down) {
            check_cuda(cudaMemsetAsync(maximum,0,4,stream),"reset SwiGLU peak");
            swiglu<true><<<rows,T,0,stream>>>(wide.data(),temp.data(),maximum);
        } else swiglu<<<rows,T,0,stream>>>(wide.data(),temp.data());
    }
    if (trace) trace("swiglu",temp.data(),n*F);
    auto fc2=w.fc2;
    if (fp8_fc2 && main && fc2.quant==Quant::fp8_weight_only) fc2.quant=Quant::fp8;
    project(mm,fc2,temp.data(),norm.data(),rows,down);
    if (adapters) adapters->apply(mm,w.number,3,temp.data(),norm.data(),rows,w.fc2.out);
    if (!defer_gate) gate<<<rows,T,0,stream>>>(x,norm.data(),mods,ids,5);
    if (trace) trace("output",x,n*D);
    check_cuda(cudaGetLastError(),"H3 block");
}
} // namespace undercrank::detail
