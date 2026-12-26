#pragma once
#include "sm120.cuh"
namespace undercrank::detail::sm120 {
struct Sum4 { float a[4]; };
__device__ __forceinline__ void bf_dot(Sum4& c,const sm120::Fragment& a,const unsigned* b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c.a[0]),"+f"(c.a[1]),"+f"(c.a[2]),"+f"(c.a[3])
        : "r"(a.x[0]),"r"(a.x[1]),"r"(a.x[2]),"r"(a.x[3]),"r"(b[0]),"r"(b[1]));
}
// Fuse the rank-128 FC1 expansion and SwiGLU. Each CTA reads 64 down
// vectors and both halves of 32 up vectors. The four warps each own
// 32 rows by 16 channels, with independent gate and value accumulators.
__global__ void turbo_swiglu(const BF* x,const BF* up,const BF* wide,BF* out,int rows,float scale) {
    constexpr int M=64,N=32;
    static_assert(F%N==0);
    __shared__ __align__(128) unsigned char storage[(M+2*N)*256];
    unsigned base=__cvta_generic_to_shared(storage);
    int t=threadIdx.x,w=t/32,l=t%32;
    int r0=blockIdx.y*M,c0=blockIdx.x*N;
    // XOR the 16-byte segments within each half of a 256-byte row.
    auto addr=[&](int r,int j) {return base+256*r+16*(j^(r%8));};
    #pragma unroll
    for(int i=0;i<M;i+=8) {
        int r=i+t/16,j=t%16;
        bool ok=r0+r<rows;
        stage(addr(r,j),reinterpret_cast<const i8*>(x+(ok?r0+r:0)*128+j*8),ok?16:0);
    }
    #pragma unroll
    for(int i=0;i<2*N;i+=8) {
        int r=i+t/16,j=t%16;
        stage(addr(M+r,j),reinterpret_cast<const i8*>(up+((r/N)*F+c0+r%N)*128+j*8));
    }
    commit(); ready();
    constexpr int I=M/32,J=N/16;
    int m=w/2*M/2,n=w%2*N/2;
    Sum4 acc[2][I][J]={};
    #pragma unroll
    for(int k=0;k<8;++k) {
        Fragment a[I];
        #pragma unroll
        for(int i=0;i<I;++i) a[i]=read4(addr(m+i*16+l%16,2*k+l/16));
        #pragma unroll
        for(int b=0;b<2;++b)
        #pragma unroll
        for(int j=0;j<J;j+=2) {
            auto v=read4(addr(M+b*N+n+j*8+l%8+l/16*8,2*k+l/8%2));
            #pragma unroll
            for(int i=0;i<I;++i) {
                bf_dot(acc[b][i][j],a[i],v.x);
                bf_dot(acc[b][i][j+1],a[i],v.x+2);
            }
        }
    }
    #pragma unroll
    for(int i=0;i<I;++i)
    #pragma unroll
    for(int r=0;r<2;++r) {
        int row=r0+m+i*16+r*8+l/4;
        if(row<rows) {
            #pragma unroll
            for(int j=0;j<J;++j) {
                int c=c0+n+j*8+l%4*2;
                // Reproduce the BF16 add output, then round SiLU before multiplying.
                auto load=[&](int b) {
                    auto val=*reinterpret_cast<const __nv_bfloat162*>(wide+std::size_t(row)*2*F+b*F+c);
                    auto z=acc[b][i][j].a+2*r;
                    return __floats2bfloat162_rn(fmaf(z[0],scale,float(val.x)),fmaf(z[1],scale,float(val.y)));
                };
                auto gate=load(0),v=load(1);
                float u=float(gate.x),h=float(gate.y);
                auto result=__floats2bfloat162_rn(u/(1.f+expf(-u)),h/(1.f+expf(-h)))*v;
                *reinterpret_cast<__nv_bfloat162*>(out+std::size_t(row)*F+c)=result;
            }
        }
    }
}
} // namespace undercrank::detail::sm120
