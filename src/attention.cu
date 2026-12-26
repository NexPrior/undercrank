#include "attention.cuh"
#include <math_constants.h>

namespace undercrank::detail {
namespace {
using U=unsigned;
__device__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ U pair(const BF* src) { return *reinterpret_cast<const U*>(src); }
__device__ U pack2(float lo,float hi) {
    return __bfloat16_as_ushort(BF(lo)) | (U(__bfloat16_as_ushort(BF(hi)))<<16);
}
__device__ void mma(float* x,const U* a,U b0,U b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(x[0]),"+f"(x[1]),"+f"(x[2]),"+f"(x[3])
        : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}
__device__ float quad_sum(float v) {
    v+=__shfl_xor_sync(0xffffffff,v,2);
    return v+__shfl_xor_sync(0xffffffff,v,1);
}
__device__ float quad_max(float v) {
    v=fmaxf(v,__shfl_xor_sync(0xffffffff,v,2));
    return fmaxf(v,__shfl_xor_sync(0xffffffff,v,1));
}

// Each warp owns 16 queries. Stream a tile of keys at a time, from the last
// (possibly partial) tile. Only the numerator uses BF16 probabilities.
template<bool causal,int depth=128,bool short_sequence=false>
__global__ void tiled(const BF* qkv,const BF* keys,const BF* values,BF* y,int n,int heads) {
    constexpr bool can_split=depth==72 || short_sequence;
    constexpr int tile=can_split ? 128 : 64;
    const int lane=threadIdx.x%32, g=lane/4, c=lane%4*2;
    const int start=(blockIdx.x*(blockDim.x/32)+threadIdx.x/32)*16;
    if (start>=n) return;
    const int width=heads*depth;
    const std::size_t stride=causal || depth==64 ? width : 3*width;
    const std::size_t kv_stride=causal ? 8*depth : stride;
    const int kv_head=causal ? blockIdx.y/8 : blockIdx.y;
    keys+=kv_head*depth;
    values+=kv_head*depth;
    qkv+=blockIdx.y*depth;
    y+=blockIdx.y*depth;
    float out[depth/8][4]={},maximum[2]={-CUDART_INF_F,-CUDART_INF_F},sum[2]={};
    float partial[can_split ? depth/8 : 1][4];
    constexpr float scale=depth==128 ? 0.12751743082459868f : depth==64 ? 0.1803368801111204f : 0.1700232410994649f;
    const int end=causal ? min(n,start+16) : n;
    // Independent split-KV maxima for short sequences. Long sequences
    // keep the running maximum across tiles to avoid a partial-output buffer.
    const bool split=can_split && n<=2*tile;
    for (int base=(end-1)/tile*tile;base>=0;base-=tile) {
        float score[tile/8][4]={};
        #pragma unroll
        for (int d=0;d<depth;d+=16) {
            U a[4];
            #pragma unroll
            for (int i=0;i<4;++i) {
                int row=start+g+(i%2)*8;
                a[i]=row<n && d+c+(i/2)*8<depth ? pair(qkv+row*stride+d+c+(i/2)*8) : 0;
            }
            #pragma unroll
            for (int j=0;j<tile/8;++j) {
                const int row=base+j*8+g;
                U lo=0,hi=0;
                if (row<n) {
                    auto key=keys+row*kv_stride+d+c;
                    lo=pair(key);
                    if (d+c+8<depth) hi=pair(key+8);
                }
                mma(score[j],a,lo,hi);
            }
        }
        float adjust[2];
        #pragma unroll
        for (int r=0;r<2;++r) {
            float m=split ? -CUDART_INF_F : maximum[r];
            #pragma unroll
            for (int j=0;j<tile/8;++j) {
                #pragma unroll
                for (int k=0;k<2;++k) {
                    auto& v=score[j][r*2+k];
                    if (base+j*8+c+k>=n || (causal && base+j*8+c+k>start+g+r*8)) v=-CUDART_INF_F;
                    m=fmaxf(m,v);
                }
            }
            m=quad_max(m);
            float next=fmaxf(maximum[r],m);
            float rescale=ex2((maximum[r]-next)*scale);
            maximum[r]=next;
            #pragma unroll
            for (int j=0;j<depth/8;++j) {
                out[j][2*r]*=rescale;
                out[j][2*r+1]*=rescale;
            }
            if constexpr (can_split) {
                if (split) for (int j=0;j<depth/8;++j) for (int k=2*r;k<2*r+2;++k) {
                    partial[j][k]=out[j][k];
                    out[j][k]=0;
                }
            }
            float acc=split ? 0.f : sum[r]*rescale;
            float correction=split ? ex2((m-next)*scale) : 1.f;
            #pragma unroll
            for (int j=0;j<tile/8;++j) {
                #pragma unroll
                for (int k=0;k<2;++k) {
                    auto& v=score[j][r*2+k];
                    if constexpr (!causal && depth==128) v=ex2(v*scale-m*scale);
                    else v=ex2(fmaf(v,scale,-m*scale));
                    // Fold the first probability into the rescaling of the
                    // previous tile's denominator without a second rounding.
                    if constexpr (!causal && depth==128 && !short_sequence) {
                        acc=(j==0 && k==0) ? fmaf(sum[r],rescale,v) : acc+v;
                    } else acc+=v;
                }
            }
            adjust[r]=correction;
            sum[r]=split ? sum[r]*rescale+acc*correction : acc;
        }
        #pragma unroll
        for (int j=0;j<tile/16;++j) {
            U a[4];
            #pragma unroll
            for (int i=0;i<4;++i) {
                auto p=score[j*2+i/2]+2*(i%2);
                a[i]=pack2(p[0],p[1]);
            }
            #pragma unroll
            for (int d=0;d<depth/8;++d) {
                U b[2];
                #pragma unroll
                for (int i=0;i<2;++i) {
                    int row=base+j*16+c+i*8;
                    auto v=values+d*8+g;
                    U lo=row<n ? __bfloat16_as_ushort(v[row*kv_stride]) : 0;
                    U hi=row+1<n ? __bfloat16_as_ushort(v[(row+1)*kv_stride]) : 0;
                    b[i]=lo|(hi<<16);
                }
                mma(out[d],a,b[0],b[1]);
            }
        }
        if constexpr (can_split) {
            if (split) for (int d=0;d<depth/8;++d) for (int k=0;k<4;++k)
                out[d][k]=partial[d][k]+out[d][k]*adjust[k/2];
        }
    }
    #pragma unroll
    for (int r=0;r<2;++r) {
        const int row=start+g+8*r;
        float inv=1.f/quad_sum(sum[r]);
        if (row<n) {
            #pragma unroll
            for (int j=0;j<depth/8;++j) {
                auto dst=y+std::size_t(row)*width+j*8+c;
                *reinterpret_cast<U*>(dst)=pack2(out[j][2*r]*inv,out[j][2*r+1]*inv);
            }
        }
    }
}
} // namespace
void attention(const BF* qkv,BF* y,int rows,int heads,cudaStream_t stream) {
    const dim3 grid((rows+63)/64,heads);
    const BF *k=qkv+heads*K, *v=k+heads*K;
    // Match the two independent softmax ranges on SM120 for short H3 sequences.
    if (heads==H && rows>128 && rows<=192)
        tiled<false,128,true><<<grid,128,0,stream>>>(qkv,k,v,y,rows,heads);
    else
        tiled<false><<<grid,128,0,stream>>>(qkv,k,v,y,rows,heads);
    check_cuda(cudaGetLastError(),"tiled attention");
}
void decoder_attention(const BF* qkv,BF* y,int n,cudaStream_t stream,int queries) {
    if (!queries) queries=n;
    constexpr int width=32*64;
    tiled<false,64><<<dim3((queries+63)/64,32),128,0,stream>>>(qkv,qkv+n*width,qkv+2*n*width,y,n,32);
    check_cuda(cudaGetLastError(),"decoder attention");
}
void vision_attention(const BF* qkv,BF* y,int rows,cudaStream_t stream) {
    tiled<false,72><<<dim3((rows+63)/64,16),128,0,stream>>>(qkv,qkv+1152,qkv+2304,y,rows,16);
    check_cuda(cudaGetLastError(),"vision attention");
}
void causal_gqa(const BF* q,const BF* k,const BF* v,BF* y,int rows,cudaStream_t stream) {
    tiled<true><<<dim3((rows+63)/64,64),128,0,stream>>>(q,k,v,y,rows,64);
    check_cuda(cudaGetLastError(),"causal grouped attention");
}
} // namespace undercrank::detail
