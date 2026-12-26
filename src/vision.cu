#include <undercrank/vision.hpp>
#include "attention.cuh"
#include <cmath>
#include <cstring>
#include <algorithm>

namespace undercrank {
namespace {
using namespace detail;
constexpr int width=1152,hidden=4304,group=4608,threads=256;
constexpr float one=1,zero=0;

__device__ float sum(float v) {
    __shared__ float slots[8];
    for (int d=16;d;d/=2) v+=__shfl_xor_sync(0xffffffff,v,d);
    if (!(threadIdx.x%32)) slots[threadIdx.x/32]=v;
    __syncthreads();
    float x=threadIdx.x%32<8 ? slots[threadIdx.x%32] : 0.f;
    __syncthreads();
    for (int d=16;d;d/=2) x+=__shfl_xor_sync(0xffffffff,x,d);
    return x;
}
__global__ void norm(const BF* x,BF* y,const BF* weight,const BF* bias,int cols) {
    x+=blockIdx.x*cols;
    y+=blockIdx.x*cols;
    float acc=0;
    for (int i=threadIdx.x;i<cols;i+=threads) acc+=float(x[i]);
    float mean=sum(acc)/cols;
    acc=0;
    for (int i=threadIdx.x;i<cols;i+=threads) {
        float d=float(x[i])-mean;
        acc=fmaf(d,d,acc);
    }
    float inv=rsqrtf(sum(acc)/cols+1.e-6f);
    for (int i=threadIdx.x;i<cols;i+=threads)
        y[i]=BF((float(x[i])-mean)*inv*float(weight[i])+float(bias[i]));
}

__global__ void post(const BF* x,BF* y,const BF* bias,int cols,int activation,bool residual) {
    for (int j=threadIdx.x;j<cols;j+=threads) {
        int i=blockIdx.x*cols+j;
        BF v=bias ? x[i]+bias[j] : x[i];
        float u=float(v);
        if (activation==1) v=BF(.5f*u*(1.f+tanhf(.7978845608f*(u+.044715f*u*u*u))));
        if (activation==2) v=BF(.5f*u*(1.f+erff(u*.7071067812f)));
        y[i]=residual ? y[i]+v : v;
    }
}

__device__ int2 coord(int p,int cols) {
    int index=p/4;
    return make_int2(index/(cols/2)*2+p/2%2,index%(cols/2)*2+p%2);
}
__global__ void position(BF* x,const BF* grid,int rows,int cols) {
    auto p=coord(blockIdx.x,cols);
    float a=p.x*47.f/(rows-1),b=p.y*47.f/(cols-1);
    int r=int(a),c=int(b);
    a-=r;
    b-=c;
    for (int j=threadIdx.x;j<width;j+=threads) {
        float v=0;
        for (int i=0;i<2;++i) for (int k=0;k<2;++k) {
            int idx=(min(r+i,47)*48+min(c+k,47))*width+j;
            v+=float(grid[idx])*((i?a:1-a)*(k?b:1-b));
        }
        int idx=blockIdx.x*width+j;
        x[idx]=x[idx]+BF(v);
    }
}
__global__ void rotate(BF* qkv,int cols) {
    int row=blockIdx.x/32;
    auto pos=coord(row,cols);
    int i=threadIdx.x;
    float phase=(i<18?pos.x:pos.y)/powf(10000.f,float(i%18)/18.f);
    float a=cosf(phase),b=sinf(phase);
    auto src=qkv+row*3*width+blockIdx.x%32*72;
    float x=float(src[i]),y=float(src[i+36]);
    src[i]=BF(x*a-y*b);
    src[i+36]=BF(y*a+x*b);
}

struct Vision {
    const Checkpoint& ck;
    Stream s;
    Matmul mm{s};
    int n;
    Buffer<BF> x,work,wide;
    Buffer<BF> tmp;
    std::vector<Buffer<BF>> params;
    Vision(const Checkpoint& ck,int n):ck(ck),n(n),x(n*width),work(n*width),wide(n*hidden),tmp(n*hidden) {}
    const BF* get(const std::string& key,std::vector<std::size_t> shape) {
        const auto& t=ck.at("visual."+key);
        if (t.dtype!="BF16" || t.shape!=shape) throw std::invalid_argument("bad vision tensor: "+key);
        auto& data=params.emplace_back(t.data.size()/2);
        if (key=="patch_embed.proj.weight") {
            // Pack both sides in temporal/spatial/channel order, as for a
            // channels-last convolution with stride equal to the kernel.
            std::vector<BF> reordered(width*1536);
            for (int i=0;i<width;++i) for (int j=0;j<512;++j) for (int c=0;c<3;++c)
                std::memcpy(&reordered[i*1536+j*3+c],t.data.data()+2*(i*1536+c*512+j),2);
            check_cuda(cudaMemcpyAsync(data.data(),reordered.data(),t.data.size(),cudaMemcpyHostToDevice,s),
                       "vision patch weights");
            s.sync();
        } else {
            check_cuda(cudaMemcpyAsync(data.data(),t.data.data(),t.data.size(),cudaMemcpyHostToDevice,s),"vision weights");
        }
        return data.data();
    }
    void linear(const std::string& key,const BF* src,BF* dst,int rows,int in,int out,int act=0,bool skip=false) {
        std::vector<std::size_t> shape{std::size_t(out),std::size_t(in)};
        if (key=="patch_embed.proj") shape={width,3,2,16,16};
        auto data=get(key+".weight",shape);
        auto bias=get(key+".bias",{std::size_t(out)});
        if (act==-1) {
            // The patch convolution rounds before the separate bias addition.
            blas(cublasGemmEx(mm.handle,CUBLAS_OP_T,CUBLAS_OP_N,out,rows,in,&one,data,CUDA_R_16BF,in,
                src,CUDA_R_16BF,in,&zero,tmp.data(),CUDA_R_16BF,out,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT),
                "vision patch projection");
        } else {
            biased_bf16(mm,data,bias,src,tmp.data(),rows,in,out);
        }
        post<<<rows,threads,0,s>>>(tmp.data(),dst,act==-1 ? bias : nullptr,out,act,skip);
    }
    void normalize(const std::string& key,int rows,int cols) {
        auto weight=get(key+".weight",{std::size_t(cols)});
        auto bias=get(key+".bias",{std::size_t(cols)});
        norm<<<rows,threads,0,s>>>(x.data(),work.data(),weight,bias,cols);
    }
    void trace(const VisionObserver& fn,const char* key,const BF* ptr,int count) {
        if (!fn) return;
        std::vector<BF> data(count);
        check_cuda(cudaMemcpyAsync(data.data(),ptr,data.size()*2,cudaMemcpyDeviceToHost,s),"vision trace");
        s.sync();
        fn(key,std::vector<float>(data.begin(),data.end()));
    }
    void block(int i,int cols,const VisionObserver& observer) {
        auto base="blocks."+std::to_string(i)+".";
        normalize(base+"norm1",n,width);
        if (!i) trace(observer,"norm",work.data(),n*width);
        linear(base+"attn.qkv",work.data(),wide.data(),n,width,3*width);
        if (!i) trace(observer,"qkv",wide.data(),n*3*width);
        rotate<<<n*32,36,0,s>>>(wide.data(),cols);
        vision_attention(wide.data(),work.data(),n,s);
        if (!i) trace(observer,"attention",work.data(),n*width);
        linear(base+"attn.proj",work.data(),x.data(),n,width,width,0,true);
        normalize(base+"norm2",n,width);
        linear(base+"mlp.linear_fc1",work.data(),wide.data(),n,width,hidden,1);
        linear(base+"mlp.linear_fc2",wide.data(),x.data(),n,hidden,width,0,true);
        if (!i) trace(observer,"block",x.data(),n*width);
        check_cuda(cudaGetLastError(),"vision block");
    }
    std::vector<float> merge(int i) {
        std::string base=i==3 ? "merger." : "deepstack_merger_list."+std::to_string(i)+".";
        normalize(base+"norm",i==3?n:n/4,i==3?width:group);
        linear(base+"linear_fc1",work.data(),wide.data(),n/4,group,group,2);
        linear(base+"linear_fc2",wide.data(),wide.data(),n/4,group,5120);
        std::vector<BF> host(n/4*5120);
        check_cuda(cudaMemcpyAsync(host.data(),wide.data(),host.size()*2,cudaMemcpyDeviceToHost,s),"vision output");
        s.sync();
        return {host.begin(),host.end()};
    }
};
} // namespace

VisionFeatures encode_vision(const Checkpoint& ck,int height,int width_px,std::span<const std::uint8_t> pixels,
                             const VisionObserver& observe) {
    if (height<32 || width_px<32 || height>8192 || width_px>8192 || height%32 || width_px%32 ||
        std::size_t(height)*width_px>8192*1024 || (pixels.size()!=std::size_t(height)*width_px*3 &&
        pixels.size()!=std::size_t(height)*width_px*6))
        throw std::invalid_argument("expected one or two aligned RGB frames");
    int rows=height/16,cols=width_px/16,n=rows*cols;
    Vision model(ck,n);
    std::vector<BF> host(n*1536);
    // Pack THWC directly into the projection layout. Stills use the same
    // normalized frame twice. Only observers need the channel-major layout.
    std::size_t index=0;
    bool still=pixels.size()==std::size_t(height)*width_px*3;
    for (int r=0;r<rows;r+=2) for (int c=0;c<cols;c+=2)
        for (int patch=0;patch<4;++patch) {
            for (int t=0;t<(still ? 1 : 2);++t) for (int y=0;y<16;++y) {
                int py=(r+patch/2)*16+y,px=(c+patch%2)*16;
                int offset=((t*height+py)*width_px+px)*3;
                for (int k=0;k<48;++k) host[index++]=BF(pixels[offset+k]/127.5f-1.f);
            }
            if (still) {
                std::copy_n(host.data()+index-768,768,host.data()+index);
                index+=768;
            }
        }
    auto s=static_cast<cudaStream_t>(model.s);
    if (observe) {
        std::vector<float> planar(host.size());
        for (int i=0;i<n;++i) for (int j=0;j<512;++j) for (int c=0;c<3;++c)
            planar[i*1536+c*512+j]=host[i*1536+j*3+c];
        observe("pixels",planar);
    }
    check_cuda(cudaMemcpyAsync(model.wide.data(),host.data(),host.size()*2,cudaMemcpyHostToDevice,s),"packed patches");
    model.linear("patch_embed.proj",model.wide.data(),model.x.data(),n,1536,width,-1);
    model.trace(observe,"patch",model.x.data(),n*width);
    position<<<n,threads,0,s>>>(model.x.data(),model.get("pos_embed.weight",{2304,width}),rows,cols);
    model.trace(observe,"pos",model.x.data(),n*width);
    VisionFeatures result{rows/2,cols/2};
    for (int i=0;i<27;++i) {
        model.block(i,cols,observe);
        if (i==8 || i==16 || i==24) result.deep[i/8-1]=model.merge(i/8-1);
    }
    result.pooled=model.merge(3);
    return result;
}
} // namespace undercrank
