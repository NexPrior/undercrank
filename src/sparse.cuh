#pragma once
#include "sm120.cuh"
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cmath>

namespace undercrank::detail::sm120 {
namespace sparse {
constexpr float scale=1.4426950408889634f/11.31370849898476f;
__global__ void pool_query(Input in,float* query) {
    int b=blockIdx.x,h=blockIdx.y,c=threadIdx.x;
    float sum=0;
    for(int w=0;w<4;++w) {
        int total=0;
        for(int r=0;r<32;++r) {
            int t=128*b+w*32+r;
            if(t<in.n) total+=in.q[t*A+h*K+c];
        }
        sum+=total*in.qs[(h*gridDim.x+b)*4+w];
    }
    query[(h*gridDim.x+b)*K+c]=sum/128;
}
__global__ void anchor(const float* query,int first,int end,int blocks,float* avg) {
    int col=blockIdx.x*K+threadIdx.x;
    float sum=0;
    for(int i=first;i<end;++i) sum+=query[(blockIdx.x*blocks+i)*K+threadIdx.x];
    avg[col]=sum/(end-first);
}
__device__ __forceinline__ int permute(int t) {
    return (t&48)+(t&1)+(t&8)/4+(t&6)*2;
}
// One summary per complete video tile. For the mean query, the entropy
// bias recovers log2(sum(exp(score))) minus the weighted mean score.
__global__ void pool_kv(const i8* keys,const i8* values,const float* sk,
                        const float* avg,int tiles,int padded,int first,
                        float* proxy,i8* key,i8* value,float2* params) {
    int b=blockIdx.x,h=blockIdx.y,c=threadIdx.x,l=c%32;
    if(b<first || b>=tiles-2) return;
    int col=h*K+c;
    __shared__ float weights[64],bias,peak[4];
    __shared__ i8 vt[128][68];
    float key_scale=sk[h*tiles+b];
    if(avg) {
        for(int t=c/32;t<64;t+=4) {
            float sum=0;
            for(int j=l;j<K;j+=32)
                sum+=float(keys[(b*64+t)*A+h*K+j])*avg[h*K+j];
            for(int d=16;d;d/=2) sum+=__shfl_xor_sync(0xffffffff,sum,d);
            if(l==0) weights[t]=sum*key_scale*scale;
        }
        __syncthreads();
        if(!c) {
            float m=-INFINITY;
            for(float z:weights) m=fmaxf(z,m);
            float sum=0,first_moment=0;
            for(float& z:weights) {
                float d=z-m;
                z=exp2f(d);
                sum+=z;
                first_moment+=d*z;
            }
            bias=log2f(sum)-first_moment/sum;
            for(float& z:weights) z/=sum;
        }
    } else if(c<64) {
        weights[c]=1.f/64;
        if(!c) bias=6;
    }
    for(int i=0;i<64;++i) {
        int t=c%64,j=c/64+i*2;
        vt[j][t]=values[(h*K+j)*tiles*64+b*64+t];
    }
    __syncthreads();
    float k=0,v=0;
    for(int i=0;i<64;++i) {
        k+=weights[i]*float(keys[(b*64+i)*A+col]);
        __nv_fp8_e4m3 x;
        x.__x=vt[c][permute(i)];
        v+=weights[i]*float(x);
    }
    k*=key_scale;
    proxy[col*padded+b]=k;
    value[col*padded+(b/64)*64+permute(b%64)]=__nv_fp8_e4m3(v).__x;
    float m=fmaxf(fabsf(k),1.e-7f);
    for(int d=16;d;d/=2) m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,d));
    if(!l) peak[c/32]=m;
    __syncthreads();
    float gain=fmaxf(fmaxf(peak[0],peak[1]),fmaxf(peak[2],peak[3]))/127;
    if(!c) params[h*padded+b]=make_float2(gain,bias);
    key[b*A+col]=i8(__float2int_rn(k/gain));
}

constexpr int threads=256, items=8;
// Population moments over candidates only. Prefix, local, final and
// padding tiles use sentinels and must not affect the threshold.
struct Moments {
    int n;
    float mean,m2;
};
struct Merge {
    __device__ Moments operator()(Moments a,Moments b) const {
        if(!b.n) return a;
        if(!a.n) return b;
        int n=a.n+b.n;
        float d=b.mean-a.mean,f=float(b.n)/n;
        return {n,a.mean+d*f,a.m2+b.m2+d*d*(a.n*f)};
    }
};
template<bool Dynamic>
__global__ void route(const float* query,const float* proxy,const float2* params,
                      int first_q,int first_k,int rows,int count,int padded,
                      unsigned short* list,unsigned* mask,int stripe,
                      int* lengths,float tau,unsigned long long* selected) {
    int h=blockIdx.y,b=blockIdx.x,t=threadIdx.x,tiles=(rows+63)/64;
    if(b<first_q || b>=rows/128) return;
    int slot=h*gridDim.x+b;
    using Sort=cub::BlockRadixSort<float,threads,items,int>;
    using Scan=cub::BlockScan<int,threads>;
    using Reduce=cub::BlockReduce<Moments,threads>;
    using Selector=std::conditional_t<Dynamic,Reduce,Sort>;
    __shared__ union { typename Selector::TempStorage selector; typename Scan::TempStorage scan; } temp;
    __shared__ int kept[threads*items];
    __shared__ float q[K];
    if(t<K) q[t]=query[slot*K+t];
    float score[items];
    int id[items];
    __syncthreads();
    for(int i=0;i<items;++i) {
        int j=i*threads+t;
        id[i]=j;
        kept[j]=j>=tiles;
        bool local=j>=2*b-1 && j<=2*b+2;
        if(stripe>0) {
            int delta=abs(j*64+32-b*128-64)%stripe;
            local|=min(delta,stripe-delta)<96;
        }
        if(j>=tiles) score[i]=-INFINITY;
        else if(j<first_k || j>=tiles-2 || local) score[i]=INFINITY;
        else {
            float sum=0;
            for(int c=0;c<K;++c) sum+=q[c]*proxy[(h*K+c)*padded+j];
            score[i]=sum*scale+params[h*padded+j].y;
        }
    }
    if constexpr(Dynamic) {
        Moments local{};
        for(float z:score)
            if(isfinite(z)) local=Merge{}(local,{1,z,0.f});
        Moments all=Reduce(temp.selector).Reduce(local,Merge{});
        __shared__ float cutoff;
        if(!t) cutoff=all.n && all.m2>0 ? all.mean+tau*sqrtf(all.m2/all.n) : -INFINITY;
        __syncthreads();
        for(int i=0;i<items;++i)
            kept[id[i]]=!isfinite(score[i]) || score[i]>=cutoff;
    } else {
        Sort(temp.selector).SortDescending(score,id);
        __syncthreads();
        for(int i=0;i<items;++i) if(t*items+i<count) kept[id[i]]=1;
    }
    __syncthreads();
    int size=0;
    for(int i=0;i<items;++i) {
        int j=i*threads+t;
        unsigned bits=__ballot_sync(0xffffffff,kept[j]);
        if(!(t%32) && j<padded) mask[(slot*padded+j)/32]=bits;
        if(t*items+i<tiles) size+=kept[t*items+i];
    }
    int offset;
    Scan(temp.scan).ExclusiveSum(size,offset);
    if constexpr(Dynamic) {
        if(t==threads-1) {
            lengths[slot]=offset+size;
            atomicAdd(selected,static_cast<unsigned long long>(offset+size-first_k-2));
        }
    }
    for(int i=0;i<items;++i) {
        int j=t*items+i;
        if(j<tiles && kept[j]) list[slot*count+offset++]=j;
    }
}
} // namespace sparse

struct SparsePlan {
    int n,first_q,first_k,blocks,tiles,padded,count,stripe;
    Buffer<float> query,avg,proxy;
    Buffer<i8> key,value;
    Buffer<float2> params;
    Buffer<unsigned short> list;
    Buffer<unsigned> mask;
    Buffer<int> lengths;
    Buffer<unsigned long long> selected;
    float tau;
    CUtensorMap km{},vm{};
    bool weighted=true,summaries=true;
    SparsePlan(int rows,int prefix,int percent,int stripe_area=0,float threshold=0,cudaStream_t stream=nullptr):
        n(rows),first_q((prefix+127)/128),first_k((prefix+63)/64),
        blocks((n+127)/128),tiles((n+63)/64),padded((tiles+63)/64*64),stripe(stripe_area),tau(threshold) {
        if(n<1024 || n>131072 || prefix<1 || first_q>=n/128 || !std::isfinite(tau) || tau<0 ||
           (tau>0 ? percent!=0 : percent<1 || percent>100))
            throw std::invalid_argument("unsupported sparse geometry");
        int eligible=tiles-first_k-2;
        count=tau>0 ? tiles : tiles-eligible+std::min(eligible,std::max(4,(eligible*percent+99)/100));
        if(tau>0) {
            lengths=Buffer<int>(H*blocks);
            selected=Buffer<unsigned long long>(1);
            check_cuda(cudaMemsetAsync(selected.data(),0,selected.bytes(),stream),"reset selected count");
        }
        query=Buffer<float>(blocks*A);
        avg=Buffer<float>(A);
        proxy=Buffer<float>(padded*A);
        key=Buffer<i8>(padded*A);
        value=Buffer<i8>(padded*A);
        params=Buffer<float2>(H*padded);
        list=Buffer<unsigned short>(H*blocks*count);
        mask=Buffer<unsigned>(H*blocks*(padded/32));
        if(!encode(km,key.data(),A,padded,128) || !encode(vm,value.data(),padded,A,64))
            throw std::runtime_error("cannot encode summary maps");
        check_cuda(cudaFuncSetAttribute(attend<false,Selection>,cudaFuncAttributeMaxDynamicSharedMemorySize,
                   shared_bytes),"sparse attention shared memory");
    }
    void prepare(Input in,const i8* k,const i8* v,cudaStream_t s) {
        check_cuda(cudaMemsetAsync(value.data(),0,value.bytes(),s),"clear padded summaries");
        check_cuda(cudaMemsetAsync(key.data(),0,key.bytes(),s),"clear padded keys");
        check_cuda(cudaMemsetAsync(params.data(),0,params.bytes(),s),"clear padded scales");
        sparse::pool_query<<<dim3(blocks,H),K,0,s>>>(in,query.data());
        if(weighted) sparse::anchor<<<H,K,0,s>>>(query.data(),first_q,n/128,blocks,avg.data());
        sparse::pool_kv<<<dim3(tiles,H),K,0,s>>>(k,v,in.ks,weighted?avg.data():nullptr,
            tiles,padded,first_k,proxy.data(),key.data(),value.data(),params.data());
        auto select=tau>0 ? sparse::route<true> : sparse::route<false>;
        select<<<dim3(blocks,H),sparse::threads,0,s>>>(query.data(),proxy.data(),params.data(),
            first_q,first_k,n,count,padded,list.data(),mask.data(),stripe,lengths.data(),tau,selected.data());
        check_cuda(cudaGetLastError(),"sparse tile selection");
    }
    void run(Input in,CUtensorMap keys,CUtensorMap values,bf* output,cudaStream_t s) {
        Selection sel{list.data(),mask.data(),params.data(),count,padded/64,first_q,summaries,km,vm,lengths.data()};
        attend<false,Selection><<<dim3(blocks,H),128,shared_bytes,s>>>(in,keys,values,output,nullptr,sel);
        check_cuda(cudaGetLastError(),"sparse attention");
    }
};
} // namespace undercrank::detail::sm120
