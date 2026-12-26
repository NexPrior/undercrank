#pragma once
#include "sage.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

// H3, one sample, unmasked, head width 128. Inputs are the existing
// per-32-row Q, per-64-row K and per-channel transposed FP8 V buffers.
namespace undercrank::detail::sm120 {
using u32=unsigned;
using i8=std::int8_t;
using bf=__nv_bfloat16;
constexpr int pitch=56*128;
static_assert(A==pitch && K==128);
constexpr int shared_bytes=49168;
struct Input {
    const i8 *__restrict__ q;
    const float *__restrict__ qs,*__restrict__ ks,*__restrict__ vs;
    int n;
};
struct Fragment { u32 x[4]; };
struct Scores { int x[4]; };
struct Pair { u32 x[2]; };
#define UC_DEVICE __device__ __forceinline__
UC_DEVICE void stage(u32 address,const i8* p,int live=16) {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;"
                 :: "r"(address),"l"(p),"r"(live) : "memory");
}
UC_DEVICE void commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
UC_DEVICE void ready() {
    asm volatile("cp.async.wait_group %0;" :: "n"(0) : "memory");
    __syncthreads();
}
UC_DEVICE Fragment read4(u32 address) {
    Fragment r;
    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r.x[0]),"=r"(r.x[1]),"=r"(r.x[2]),"=r"(r.x[3]) : "r"(address) : "memory");
    return r;
}
UC_DEVICE void dot(Scores& c,const Fragment& a,const u32* b) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+r"(c.x[0]),"+r"(c.x[1]),"+r"(c.x[2]),"+r"(c.x[3])
        : "r"(a.x[0]),"r"(a.x[1]),"r"(a.x[2]),"r"(a.x[3]),"r"(b[0]),"r"(b[1]));
}
UC_DEVICE void mix(Pair& c,const Fragment& a,const u32* b) {
    asm("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
        : "+r"(c.x[0]),"+r"(c.x[1])
        : "r"(a.x[0]),"r"(a.x[1]),"r"(a.x[2]),"r"(a.x[3]),"r"(b[0]),"r"(b[1]));
}
UC_DEVICE float exponent(float a) {
    float b;
    asm("ex2.approx.ftz.f32 %0,%1;":"=f"(b):"f"(a));
    return b;
}
UC_DEVICE float inverse(float a) {
    float b;
    asm("rcp.approx.ftz.f32 %0,%1;":"=f"(b):"f"(a));
    return b;
}
UC_DEVICE u32 qk_addr(u32 base,int row,int segment) {
    return base+row*128+16*(segment^(row&7));
}
UC_DEVICE u32 v_addr(u32 base,int row,int segment) {
    return base+row*64+16*(segment^((row/2)&3));
}
UC_DEVICE void load_q(u32 dest,const i8* src,int count) {
    int tx=threadIdx.x;
    #pragma unroll
    for (int i=0;i<8;++i) {
        int r=tx/8+16*i;
        bool live=r<count;
        stage(qk_addr(dest,r,tx%8),src+(live?r:0)*pitch+16*(tx%8),live?16:0);
    }
}
template<bool KeepQuery>
struct State {
    // Reuse one 32-channel slice across K/V tiles. Keeping the entire query
    // live increases register spills on SM120. Leave the peak path unchanged.
    Fragment cached[2];
    UC_DEVICE void preload(u32 q) {
        if constexpr (KeepQuery) {
            int l=threadIdx.x%32,arow=(threadIdx.x/32)*32+l%16;
            #pragma unroll
            for(int i=0;i<2;++i) cached[i]=read4(qk_addr(q,arow+16*i,2+l/16));
        }
    }

    float high[2][2],den[2][2],out[2][16][4];
    UC_DEVICE void clear() {
        #pragma unroll
        for(int i=0;i<2;++i) {
            high[i][0]=high[i][1]=-5000000.f;
            den[i][0]=den[i][1]=1.f;
            #pragma unroll
            for(int k=0;k<16;++k)
                #pragma unroll
                for(int j=0;j<4;++j) out[i][k][j]=0;
        }
    }
    // The current reference rounds the last two tiles' dequantization
    // separately. Preserve this even if the last tile is completely full.
    template<bool tail,bool compressed=false>
    UC_DEVICE void step(u32 q,u32 k,u32 v,float gain,int remaining,
                        const float2* params=nullptr,const unsigned* mask=nullptr) {
        int l=threadIdx.x%32,w=threadIdx.x/32;
        int arow=w*32+l%16, brow=l%8+(l/16)*8;
        Scores scores[2][8]={};
        // Finish the last K slice of each 16-row group immediately
        // before softmax to keep fewer intermediate scores live.
        constexpr int first_pass=tail ? 4 : 3;
        #pragma unroll
        for(int d=0;d<first_pass;++d) {
            Fragment x[2];
            #pragma unroll
            for(int i=0;i<2;++i) x[i]=KeepQuery && d==1 ? cached[i] : read4(qk_addr(q,arow+16*i,2*d+l/16));
            #pragma unroll
            for(int j=0;j<4;++j) {
                auto y=read4(qk_addr(k,brow+16*j,2*d+(l/8)%2));
                #pragma unroll
                for(int i=0;i<2;++i) {
                    dot(scores[i][2*j],x[i],y.x);
                    dot(scores[i][2*j+1],x[i],y.x+2);
                }
            }
        }
        constexpr float coeff=0.08838834764831845f*1.4426950408889634f;
        const float alpha=compressed ? 1.f : (tail?coeff:coeff*gain);
        // Schedule two fragments of the last K slice ahead of both Q groups.
        // Keep the other two close to their MMA to limit register pressure.
        Fragment last_k[2];
        if constexpr (KeepQuery && !tail) {
            #pragma unroll
            for(int j=0;j<2;++j)
                last_k[j]=read4(qk_addr(k,brow+16*j,2*first_pass+(l/8)%2));
        }
        Fragment p[2][2];
        float weight[2][2];
        #pragma unroll
        for(int i=0;i<2;++i) {
            #pragma unroll
            for(int d=first_pass;d<4;++d) {
                auto x=read4(qk_addr(q,arow+16*i,2*d+l/16));
                #pragma unroll
                for(int j=0;j<4;++j) {
                    auto y=KeepQuery && j<2 ? last_k[j] : read4(qk_addr(k,brow+16*j,2*d+(l/8)%2));
                    dot(scores[i][2*j],x,y.x);
                    dot(scores[i][2*j+1],x,y.x+2);
                }
            }
            #pragma unroll
            for(int r=0;r<2;++r) {
                float t[4][4];
                float best=-5000000.f;
                #pragma unroll
                for(int g=0;g<4;++g) {
                    #pragma unroll
                    for(int a=0;a<4;++a) {
                        float z=__int2float_rz(scores[i][g*2+a/2].x[2*r+a%2]);
                        if constexpr(tail) {
                            int index=g*16+a/2*8+(l%4)*2+a%2;
                            z=index<remaining ? __fmul_rn(z,gain) : -5000000.f;
                        }
                        if constexpr(compressed) {
                            int index=g*16+a/2*8+(l%4)*2+a%2;
                            float2 param=params[index];
                            bool omit=(mask[index/32]>>(index%32))&1u;
                            z=omit ? -5000000.f : fmaf(z,gain*coeff*param.x,param.y);
                        }
                        t[g][a]=z;
                        best=fmaxf(best,z);
                    }
                }
                best=fmaf(best,alpha,-8.807f);
                best=fmaxf(best,__shfl_xor_sync(0xffffffff,best,1));
                best=fmaxf(best,__shfl_xor_sync(0xffffffff,best,2));
                float prev=high[i][r],now=fmaxf(prev,best);
                float factor=exponent(prev-now);
                high[i][r]=now;
                weight[i][r]=factor;
                float sum=den[i][r];
                #pragma unroll
                for(int g=0;g<4;++g) {
                    float z[4];
                    #pragma unroll
                    for(int a=0;a<4;++a) z[a]=exponent(fmaf(t[g][a],alpha,-now));
                    float part=((z[0]+z[1])+z[2])+z[3];
                    sum=g ? sum+part : fmaf(sum,factor,part);
                    p[i][g/2].x[(g%2)*2+r]=__nv_fp8x4_e4m3(make_float4(z[0],z[1],z[2],z[3])).__x;
                }
                den[i][r]=sum;
            }
        }
        #pragma unroll
        for(int j=0;j<8;++j) {
            int row=brow+16*j,sub=(l/8)%2;
            auto lo=read4(v_addr(v,row,sub));
            auto hi=read4(v_addr(v,row,sub+2));
            #pragma unroll
            for(int i=0;i<2;++i) {
                #pragma unroll
                for(int b=0;b<2;++b) {
                    Pair acc{};
                    mix(acc,p[i][0],lo.x+2*b);
                    mix(acc,p[i][1],hi.x+2*b);
                    #pragma unroll
                    for(int r=0;r<2;++r) {
                        __half2_raw pair{static_cast<unsigned short>(acc.x[r]),
                                         static_cast<unsigned short>(acc.x[r]>>16)};
                        float2 xy=__half22float2(__half2(pair));
                        float* dst=out[i][2*j+b]+2*r;
                        dst[0]=fmaf(dst[0],weight[i][r],xy.x);
                        dst[1]=fmaf(dst[1],weight[i][r],xy.y);
                    }
                }
            }
        }
    }
    template<bool Peak>
    UC_DEVICE void write(bf* output,const float* gains,int n,int first,bf* buffer,float* maximum) {
        auto pair=__float2bfloat162_rn(0.f);
        int l=threadIdx.x%32;
        #pragma unroll
        for(int i=0;i<2;++i) {
            #pragma unroll
            for(int r=0;r<2;++r) {
                int row=first+(threadIdx.x/32)*32+i*16+r*8+l/4;
                float d=den[i][r];
                d+=__shfl_xor_sync(0xffffffff,d,1);
                d+=__shfl_xor_sync(0xffffffff,d,2);
                float scale=inverse(d);
                #pragma unroll
                for(int j=0;j<16;++j) {
                    int c=j*8+(l%4)*2;
                    auto x=out[i][j]+2*r;
                    int slot=(row-first)*128+8*(j^(row%8))+(l%4)*2;
                    auto ptr=buffer+slot;
                    *reinterpret_cast<__nv_bfloat162*>(ptr)=
                        __floats2bfloat162_rn((x[0]*scale)*gains[c],(x[1]*scale)*gains[c+1]);
                }
            }
        }
        __syncwarp();
        #pragma unroll
        for(int j=0;j<16;++j) {
            int row=(threadIdx.x/32)*32+2*j+l/16;
            int segment=l%16;
            if(first+row<n) {
                uint4 word=*reinterpret_cast<uint4*>(buffer+row*128+(segment^(row%8))*8);
                auto ptr=reinterpret_cast<uint4*>(output+(first+row)*pitch+segment*8);
                if constexpr (Peak) {
                    __stcs(ptr,word);
                    // Reduce the rounded BF16 output, exactly as in the separate amax pass.
                    auto abs2=[](unsigned x) { return __habs2(__halves2bfloat162(
                        __ushort_as_bfloat16(x),__ushort_as_bfloat16(x>>16))); };
                    auto a=__hmax2(abs2(word.x),abs2(word.y));
                    auto b=__hmax2(abs2(word.z),abs2(word.w));
                    pair=__hmax2(pair,__hmax2(a,b));
                } else *ptr=word;
            }
        }
        if constexpr (Peak) {
            unsigned bits=__float_as_uint(float(__hmax(pair.x,pair.y)));
            unsigned peak=__reduce_max_sync(0xffffffff,bits);
            if(!l) atomicMax(reinterpret_cast<unsigned*>(maximum),peak);
        }
    }
};
#undef UC_DEVICE

// Descriptors belong to one SagePlan. K is token-major, V is transposed
// and padded to 64 tokens. Both transfers fill 8192 bytes per tile.
inline bool encode(CUtensorMap& map,const i8* ptr,int stride,int height,int width) {
    cuuint64_t dims[]={cuuint64_t(stride),cuuint64_t(height)},step=stride;
    cuuint32_t tile[]={unsigned(width),8192u/width},delta[]={1,1};
    auto sw=width==128?CU_TENSOR_MAP_SWIZZLE_128B:CU_TENSOR_MAP_SWIZZLE_64B;
    // Resolve on the GPU path only. CPU-only clients of the library can
    // still load it on systems without the CUDA driver.
    void* address=nullptr;
    check_cuda(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&address,12000,
               cudaEnableDefault),"resolve tensor map encoder");
    if (!address) return false;
    auto encode_map=reinterpret_cast<decltype(&cuTensorMapEncodeTiled)>(address);
    return encode_map(&map,CU_TENSOR_MAP_DATA_TYPE_UINT8,2,
        const_cast<i8*>(ptr),dims,&step,tile,delta,CU_TENSOR_MAP_INTERLEAVE_NONE,
        sw,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)==CUDA_SUCCESS;
}
__device__ __forceinline__ void fetch(u32 dst,const CUtensorMap* src,int x,int y,u32 barrier) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                 "[%0],[%1,{%2,%3}],[%4];" :: "r"(dst),"l"(src),"r"(x),"r"(y),"r"(barrier):"memory");
}
__device__ __forceinline__ void wait_tile(u32 bar,int parity) {
    unsigned done;
    do {
        asm volatile("{.reg .pred ok; mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 "
                     "ok,[%1],%2; selp.b32 %0,1,0,ok;}" : "=r"(done):"r"(bar),"r"(parity):"memory");
    } while(!done);
}
// A compact list of original tile IDs per CTA. The last two tiles are
// always retained, including when the input ends on a tile boundary.
struct Selection {
    const unsigned short* list;
    const unsigned* mask;
    const float2* params;
    int count, groups, first_query;
    bool summaries;
    CUtensorMap keys,values;
    const int* lengths;
};
struct Full {};

template<bool Peak,class Plan=Full>
__global__ void attend(const __grid_constant__ Input in,const __grid_constant__ CUtensorMap km,
                     const __grid_constant__ CUtensorMap vm,bf* __restrict__ output,float* maximum,
                     const __grid_constant__ Plan plan={}) {
    constexpr bool sparse=std::is_same_v<Plan,Selection>;
    extern __shared__ __align__(1024) unsigned char tiles_mem[];
    u32 q=__cvta_generic_to_shared(tiles_mem);
    u32 bar=q+49152;
    int first=blockIdx.x*128,h=blockIdx.y,tiles=(in.n+63)/64;
    float sq=in.qs[(h*gridDim.x+blockIdx.x)*4+threadIdx.x/32];
    auto sk=in.ks+h*tiles;
    load_q(q,in.q+first*pitch+h*128,in.n-first);
    commit();
    auto prefetch=[&](int b,u32 dest) {
        if(!threadIdx.x) {
            unsigned long long token;
            asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 %0,[%1],16384;"
                         :"=l"(token):"r"(bar):"memory");
            fetch(dest,&km,h*128,b*64,bar);
            fetch(dest+8192,&vm,b*64,h*128,bar);
        }
    };
    if(!threadIdx.x) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0],1; fence.proxy.async.shared::cta;"::"r"(bar):"memory");
    }
    u32 kv=q+16384;
    ready();
    int count=tiles;
    const unsigned short* list=nullptr;
    if constexpr(sparse) {
        if (blockIdx.x>=plan.first_query && first+128<=in.n) {
            int slot=h*gridDim.x+blockIdx.x;
            // Dynamic rows have a fixed allocation stride but variable work.
            count=plan.lengths ? plan.lengths[slot] : plan.count;
            list=plan.list+slot*plan.count;
        }
    }
    // Tile zero contains conditioning rows.
    prefetch(0,kv);
    State<!Peak> state;
    state.clear();
    state.preload(q);
    int b=0;
    // The CTA rendezvous after a wait protects both the previous tile and
    // its completion phase from being reused until all warps are done.
    #pragma unroll 1
    for(;b<count-2;++b) {
        auto parity=unsigned(b)&1;
        auto curr=kv+(parity<<14);
        wait_tile(bar,parity);
        __syncthreads();
        int index=list ? list[b] : b;
        prefetch(list ? list[b+1] : b+1,kv+((1-parity)<<14));
        state.template step<false>(q,curr,curr+8192,sq*sk[index],0);
    }
    #pragma unroll 1
    for(;b<count;++b) {
        auto parity=unsigned(b)&1;
        auto curr=kv+(parity<<14);
        wait_tile(bar,parity);
        __syncthreads();
        int index=tiles-count+b;
        if(b+1<count) prefetch(index+1,kv+((1-parity)<<14));
        state.template step<true>(q,curr,curr+8192,sq*sk[index],in.n-index*64);
    }
    __syncthreads();
    if constexpr(sparse) {
        if (list && plan.summaries) {
            auto mask=plan.mask+(h*gridDim.x+blockIdx.x)*plan.groups*2;
            auto params=plan.params+h*plan.groups*64;
            #pragma unroll 1
            for (int g=0;g<plan.groups;++g) {
                if(!threadIdx.x) {
                    unsigned long long token;
                    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 %0,[%1],16384;"
                                 :"=l"(token):"r"(bar):"memory");
                    fetch(kv,&plan.keys,h*128,g*64,bar);
                    fetch(kv+8192,&plan.values,g*64,h*128,bar);
                }
                wait_tile(bar,(count+g)&1);
                __syncthreads();
                state.template step<false,true>(q,kv,kv+8192,sq,0,params+g*64,mask+g*2);
                __syncthreads();
            }
        }
    }
    state.template write<Peak>(output+h*128,in.vs+h*128,in.n,first,reinterpret_cast<bf*>(tiles_mem),maximum);
}
} // namespace undercrank::detail::sm120
