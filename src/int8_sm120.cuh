#pragma once
#include "sm120.cuh"

namespace undercrank::detail::sm120 {
constexpr int projection_rows=4096;
constexpr int projection_bytes=3*(16384+8);
static_assert(D==5376 && D%192==0 && (3*A)%128==0 && (2*F)%128==0);

__device__ __forceinline__ void issue_projection(unsigned bar,unsigned dest,const CUtensorMap* x,const CUtensorMap* w,
                                       int row,int col,int k) {
    if(!threadIdx.x) {
        asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],16384;"
                     ::"r"(bar):"memory");
        fetch(dest,x,k,row,bar);
        fetch(dest+8192,w,k,col,bar);
    }
}

// CTA computes 128 rows x 128 outputs. Three 64-channel stages.
// Each warp keeps a 64x64 tile of INT32 accumulators until the BF16 store.
__global__ void project_tile(const __grid_constant__ CUtensorMap xm,const __grid_constant__ CUtensorMap wm,
                     const float* rows,const float* cols,BF* y,int width) {
    extern __shared__ __align__(1024) unsigned char storage[];
    unsigned tile=__cvta_generic_to_shared(storage),bar=tile+49152;
    // Traverse the 32 input blocks for each weight block before advancing.
    int row=128*(blockIdx.x%32);
    int col=128*(blockIdx.x/32);
    int w=threadIdx.x/32,l=threadIdx.x%32,m=(w/2)*64,n=(w%2)*64;
    if(threadIdx.x<3) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0],1; fence.proxy.async.shared::cta;"::"r"(bar+8*threadIdx.x):"memory");
    }
    __syncthreads();
    issue_projection(bar,tile,&xm,&wm,row,col,0);
    issue_projection(bar+8,tile+16384,&xm,&wm,row,col,64);
    Scores acc[4][8]={};
    int slot=0,parity=0;
    // The first two stages are already in flight. Before stage k+2
    // reuses the previous slot, every warp must have consumed it.
    #pragma unroll 3
    for (int k=0;k<D;k+=64) {
        int next=(slot==0?2:slot-1);
        wait_tile(bar+slot*8,parity);
        __syncthreads();
        if(k+128<D) issue_projection(bar+8*next,tile+next*16384,&xm,&wm,row,col,k+128);
        unsigned base=tile+slot*16384;
        #pragma unroll
        for(int d=0;d<2;++d) {
            Fragment a[4];
            #pragma unroll
            for(int i=0;i<4;++i) a[i]=read4(v_addr(base,m+l%16+i*16,d*2+l/16));
            #pragma unroll
            for(int j=0;j<4;++j) {
                auto rhs=read4(v_addr(base+8192,n+l%8+l/16*8+j*16,d*2+l/8%2));
                #pragma unroll
                for(int i=0;i<4;++i) {
                    dot(acc[i][j*2],a[i],rhs.x);
                    dot(acc[i][j*2+1],a[i],rhs.x+2);
                }
            }
        }
        if(++slot==3) {slot=0;parity^=1;}
    }
    // Preserve the two FP32 multiplies in the order used by dequant4.
    #pragma unroll
    for(int i=0;i<4;++i) {
        #pragma unroll
        for(int r=0;r<2;++r) {
            int t=row+m+i*16+l/4+r*8;
            float scale=rows[t];
            #pragma unroll
            for(int j=0;j<8;++j) {
                int c=col+n+j*8+l%4*2;
                auto a=acc[i][j];
                *reinterpret_cast<__nv_bfloat162*>(y+std::size_t(t)*width+c)=__floats2bfloat162_rn(
                         float(a.x[r*2])*scale*cols[c],float(a.x[r*2+1])*scale*cols[c+1]);
            }
        }
    }
}
} // namespace undercrank::detail::sm120
