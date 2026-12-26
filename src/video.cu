#include "video_rgb.hpp"
#include "video_ffn.cuh"
#include "condition.hpp"
#include "prefetch.hpp"
#include "staging.hpp"
#include "attention.cuh"
#include "sdpa.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <cstring>
#include <random>
#include <cuda_fp16.h>
#include "stats.hpp"

namespace undercrank {
namespace {
using namespace detail;
constexpr int W=2048, Ff=8192, heads=32, dim=64, patch=3072, threads=256;
constexpr float one=1.f, zero=0.f;
using Shape=std::vector<std::size_t>;

struct Shards {
    std::vector<std::unique_ptr<Checkpoint>> files;
    std::map<std::string,const TensorView*> index;
    explicit Shards(const std::filesystem::path& directory) {
        for (auto& entry:std::filesystem::directory_iterator(directory)) {
            auto path=entry.path();
            if (path.extension()!=".safetensors" || !path.filename().string().starts_with("diffusion_pytorch_model")) continue;
            auto& ck=files.emplace_back(std::make_unique<Checkpoint>(path));
            for (auto& [key,t]:ck->tensors())
                if (!index.emplace(key,&t).second) throw std::invalid_argument("duplicate VAE key: "+key);
        }
    }
    const TensorView& get(const std::string& name,const Shape& shape) const {
        auto it=index.find(name);
        if (it==index.end() || it->second->shape!=shape || it->second->dtype!="F32")
            throw std::invalid_argument("missing or unsupported FP32 VAE tensor: "+name);
        return *it->second;
    }
};

__device__ float reduce(float x,bool maximum=false) {
    __shared__ float warp[8];
    for (int d=16;d;d/=2) {
        float y=__shfl_xor_sync(0xffffffff,x,d);
        x=maximum ? fmaxf(x,y) : x+y;
    }
    if (!(threadIdx.x%32)) warp[threadIdx.x/32]=x;
    __syncthreads();
    x=threadIdx.x%32<blockDim.x/32 ? warp[threadIdx.x%32] : (maximum ? -INFINITY : 0.f);
    __syncthreads();
    for (int d=16;d;d/=2) {
        float y=__shfl_xor_sync(0xffffffff,x,d);
        x=maximum ? fmaxf(x,y) : x+y;
    }
    return x;
}

__global__ void bias_add(float* y,const float* b,int width) {
    for (int i=threadIdx.x;i<width;i+=threads) y[blockIdx.x*width+i]+=b[i];
}
template<class T> __global__ void norm(const T* x,T* y,const float* weight,const float* bias) {
    x+=blockIdx.x*W;
    y+=blockIdx.x*W;
    float mean=0.f;
    if (bias) {
        for (int i=threadIdx.x;i<W;i+=threads) mean+=float(x[i]);
        mean=reduce(mean)/W;
    }
    float acc=0;
    for (int i=threadIdx.x;i<W;i+=threads) {
        float d=float(x[i])-mean;
        acc=fmaf(d,d,acc);
    }
    float inv=rsqrtf(reduce(acc)/W+1.e-5f);
    for (int i=threadIdx.x;i<W;i+=threads)
        y[i]=(float(x[i])-mean)*inv*weight[i]+(bias ? bias[i] : 0.f);
}
template<class T> __global__ void residual(T* x,const T* y,const float* scale) {
    for (int c=threadIdx.x;c<W;c+=threads) {
        int i=blockIdx.x*W+c;
        x[i]+=y[i]*T(scale[c]);
    }
}
template<class T> __global__ void activate(const T* x,T* y) {
    x+=blockIdx.x*2*Ff;
    for (int j=threadIdx.x;j<Ff;j+=threads) {
        float v=x[Ff+j];
        y[blockIdx.x*Ff+j]=x[j]*T(v/(1.f+expf(-v)));
    }
}
template<class T> __global__ void rotary(T* qk,int h,int w,int rows) {
    __shared__ float tmp[dim];
    int idx=blockIdx.x/heads%rows, i=threadIdx.x;
    T* x=qk+blockIdx.x*dim;
    float v=x[i];
    float inv=rsqrtf(reduce(v*v)/dim+1.e-5f);
    tmp[i]=v*inv;
    __syncthreads();
    if (idx>=rows-5 || i>=48) {
        x[i]=tmp[i];
        return;
    }
    int axis=(i%24)/8;
    int size=axis==0 ? 7 : axis==1 ? h : w;
    int off=axis==0 ? idx/(h*w) : axis==1 ? idx/w%h : idx%w;
    float angle=(2.f*3.14159265358979323846f)*(2.f*((off+.5f)/size)-1.f)*
                (1.f/powf(100.f,float(i%8)/8.f));
    x[i]=tmp[i]*cosf(angle)+(i<24 ? -tmp[i+24] : tmp[i-24])*sinf(angle);
}
// One table entry for each rotated pair. The spatial and temporal grid
// is fixed across all decoder blocks and all tiles in a request.
__global__ void video_angles(float2* table,int h,int w) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if (p>=7*h*w*24) return;
    int idx=p/24,i=p%24,axis=i/8;
    int size=axis==0 ? 7 : axis==1 ? h : w;
    int off=axis==0 ? idx/(h*w) : axis==1 ? idx/w%h : idx%w;
    float angle=(2.f*3.14159265358979323846f)*(2.f*((off+.5f)/size)-1.f)*
                (1.f/powf(100.f,float(i%8)/8.f));
    table[p]=make_float2(cosf(angle),sinf(angle));
}

__global__ void paired_rotary(BF* qk,const float2* table,int rows) {
    // One warp handles both halves of a head. Preserve the two separate
    // XOR trees and add the two lane-zero sums in the same order as reduce.
    int head=blockIdx.x*8+threadIdx.x/32,i=threadIdx.x%32;
    int idx=head/heads%rows;
    BF* x=qk+head*dim;
    float a=x[i],b=x[i+32],u=a*a,v=b*b;
    constexpr unsigned all=0xffffffff;
    for (int d=16;d;d/=2) {
        u+=__shfl_xor_sync(all,u,d);
        v+=__shfl_xor_sync(all,v,d);
    }
    float inv=rsqrtf(__shfl_sync(all,u+v,0)/dim+1.e-5f);
    a*=inv;
    b*=inv;
    if (idx<rows-5) {
        // Channels [0,24) rotate with [24,48). The final 16 only normalize.
        float lo=__shfl_sync(all,a,(i+24)%32);
        float hi=__shfl_sync(all,b,(i+24)%32);
        float back=__shfl_sync(all,a,(i+8)%32);
        const float2* row=table+idx*24;
        float2 c=row[i%24];
        a=a*c.x+(i<8 ? -lo : i<24 ? -hi : back)*c.y;
        if (i<16) {
            float2 d=row[i+8];
            b=b*d.x+back*d.y;
        }
    }
    x[i]=a;
    x[i+32]=b;
}

__global__ void softmax(float* scores,int n) {
    float* x=scores+blockIdx.x*n;
    float m=-INFINITY;
    for (int i=threadIdx.x;i<n;i+=threads) m=fmaxf(m,x[i]);
    m=reduce(m,true);
    float acc=0.f;
    for (int i=threadIdx.x;i<n;i+=threads) {
        x[i]=expf(x[i]-m);
        acc+=x[i];
    }
    float inv=1.f/reduce(acc);
    for (int i=threadIdx.x;i<n;i+=threads) x[i]*=inv;
}

struct Parameters {
    Shards ck;
    Stream stream;
    Matmul mm{stream};
    std::map<std::string,Buffer<float>> weights;
    explicit Parameters(const std::filesystem::path& directory):ck(directory) {}
    const float* weight(const std::string& name,Shape shape) {
        auto it=weights.find(name);
        if (it==weights.end()) {
            const auto& t=ck.get(name,shape);
            it=weights.try_emplace(name,t.data.size()/4).first;
            check_cuda(cudaMemcpyAsync(it->second.data(),t.data.data(),t.data.size(),cudaMemcpyHostToDevice,stream),
                       "video decoder upload");
        }
        return it->second.data();
    }
};
template<class From,class To>
__global__ void convert(const From* source,To* target,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) target[i]=To(source[i]);
}
// Reserve the upper 64 MiB of the existing staging area during the first
// tile. The compute stream waits before conversion and owns all of scratch
// again when stitching begins. The lower half still serves small parameters.
struct WeightPipeline {
    static constexpr std::size_t chunk=(16u<<20)/sizeof(float);
    ParallelCopy workers;
    Buffer<float,true> pinned{2*chunk};
    Stream copy;
    ~WeightPipeline() {
        // A failure during the first tile can unwind before compute has
        // waited for the last DMA. The host slots must still outlive it.
        cudaStreamSynchronize(copy);
    }
    Event ready[2],consumed[2];
    static constexpr std::size_t offset=(64u<<20)/sizeof(float);
    int next=0;
    void upload(float* scratch,const std::byte* src,BF* dst,std::size_t n,cudaStream_t compute) {
        auto finish=[&](int slot,std::size_t off) {
            auto size=std::min(chunk,n-off);
            auto* tmp=scratch+offset+slot*chunk;
            ready[slot].wait(compute);
            convert<<<(size+255)/256,256,0,compute>>>(tmp,dst+off,int(size));
            check_cuda(cudaGetLastError(),"decoder BF16 conversion");
            consumed[slot].record(compute);
        };
        for (std::size_t off=0;off<n;off+=chunk) {
            int slot=next++%2;
            auto size=std::min(chunk,n-off);
            auto* tmp=scratch+offset+slot*chunk;
            auto* host=pinned.data()+slot*chunk;
            if (next>2) {
                ready[slot].sync();
                consumed[slot].wait(copy);
            }
            workers.run(host,src+off*sizeof(float),size*sizeof(float));
            check_cuda(cudaMemcpyAsync(tmp,host,size*sizeof(float),cudaMemcpyHostToDevice,copy),
                       "decoder weight chunk");
            ready[slot].record(copy);
            // Enqueue the current DMA before consuming the previous chunk.
            if (off) finish(1-slot,off-chunk);
            if (off+size==n) finish(slot,off);
        }
    }
};

int decoder_depth(const std::filesystem::path& directory) {
    if (!std::filesystem::exists(directory/"config.json")) return 36;
    auto config=nlohmann::json::parse(std::ifstream(directory/"config.json"));
    int depth=config.value("decoder_num_layers",36);
    if (depth!=36 && !(depth==12 && config.value("_class_name","")=="AutoencoderKLMiniMaxH3LightVAE"))
        throw std::invalid_argument("unsupported H3 video decoder depth");
    return depth;
}

template<class T> struct Decoder : Parameters {
    std::unique_ptr<WeightPipeline> pipeline;
    int h,w,n;
    Buffer<T> hidden,normal,wide,temp;
    Buffer<float> scores,scratch;
    std::map<std::string,Buffer<BF>> reduced;
    std::unique_ptr<DensePlan> sdpa;
    Buffer<float2> angles;
    VideoFC1 fc1;
    std::unique_ptr<VideoFFN> ffn;
    int depth=36;
    static constexpr std::size_t scratch_bytes=std::size_t(W)*2*Ff*sizeof(float);
    static_assert(WeightPipeline::offset+2*WeightPipeline::chunk<=scratch_bytes/sizeof(float));
    static constexpr bool low=std::is_same_v<T,BF>;
    void upload_bf(const TensorView& src,BF* ptr) {
        const auto count=src.data.size()/4;
        if (count>scratch.size()) throw std::length_error("decoder staging overflow");
        if (pipeline && count>=262144) {
            pipeline->upload(scratch.data(),src.data.data(),ptr,count,stream);
        } else {
            check_cuda(cudaMemcpyAsync(scratch.data(),src.data.data(),src.data.size(),cudaMemcpyHostToDevice,stream),"decoder BF16 staging");
            convert<<<(count+255)/256,256,0,stream>>>(scratch.data(),ptr,int(count));
            check_cuda(cudaGetLastError(),"decoder BF16 conversion");
        }
    }
    const T* param(const std::string& key,Shape shape) {
        if constexpr (!low) return weight(key,shape);
        else {
            if (auto it=reduced.find(key);it!=reduced.end()) return it->second.data();
            auto& src=ck.get(key,shape);
            auto n=src.data.size()/4;
            auto ptr=reduced.try_emplace(key,n).first->second.data();
            upload_bf(src,ptr);
            return ptr;
        }
    }
    Decoder(const std::filesystem::path& directory,int height,int width,std::size_t workspace=scratch_bytes,int capacity=1,bool fp8=false)
        : Parameters(directory),h(height),w(width),n(7*h*w+5),hidden(capacity*n*W),normal((fp8?VideoFFN::padded(capacity*n):capacity*n)*W),
          wide((fp8?VideoFFN::padded(capacity*n):capacity*n)*2*Ff),
          temp(capacity*n*Ff),scores(low?0:heads*n*n),scratch(low?(workspace+sizeof(float)-1)/sizeof(float):0) {
        if (fp8) ffn=std::make_unique<VideoFFN>(capacity*n);
        depth=decoder_depth(directory);
    }
    void linear(const std::string& key,const T* x,T* y,int rows,int in,int out) {
        Shape shape{std::size_t(out),std::size_t(in)};
        if (key=="post_quant_conv") shape.insert(shape.end(),3,1);
        auto data=param(key+".weight",shape);
        auto bias=param(key+".bias",{std::size_t(out)});
        if constexpr (low) {
            biased_bf16(mm,data,bias,x,y,rows,in,out,sdpa ? &fc1 : nullptr);
        } else {
        blas(cublasSgemm(mm.handle,CUBLAS_OP_T,CUBLAS_OP_N,out,rows,in,&one,data,in,x,in,&zero,y,out),
             "video decoder projection");
        bias_add<<<rows,threads,0,stream>>>(y,bias,out);
        }
    }
    void attention(int index,T* x,T* z) {
        std::string base="decoder.transformer_blocks."+std::to_string(index)+".";
        T *q=wide.data(),*k=q+n*W,*v=k+n*W,*y=temp.data();
        norm<<<n,threads,0,stream>>>(x,z,weight(base+"norm1.weight",{W}),nullptr);
        linear(base+"attn.to_q",z,q,n,W,W);
        linear(base+"attn.to_k",z,k,n,W,W);
        linear(base+"attn.to_v",z,v,n,W,W);
        if constexpr (low) {
            if (angles.size()) paired_rotary<<<n*2*heads/8,256,0,stream>>>(q,angles.data(),n);
            else rotary<<<n*2*heads,dim,0,stream>>>(q,h,w,n);
        } else rotary<<<n*2*heads,dim,0,stream>>>(q,h,w,n);
        if constexpr (low) {
            if (sdpa) sdpa->run();
            else decoder_attention(q,y,n,stream);
        }
        else {
        const float scale=.125f;
        blas(cublasSgemmStridedBatched(mm.handle,CUBLAS_OP_T,CUBLAS_OP_N,n,n,dim,&scale,
            k,W,dim,q,W,dim,&zero,scores.data(),n,n*n,heads),"video QK");
        softmax<<<n*heads,threads,0,stream>>>(scores.data(),n);
        blas(cublasSgemmStridedBatched(mm.handle,CUBLAS_OP_N,CUBLAS_OP_N,dim,n,n,&one,
            v,W,dim,scores.data(),n,n*n,&zero,y,W,dim,heads),"video AV");
        }
        linear(base+"attn.to_out.0",y,z,n,W,W);
        residual<<<n,threads,0,stream>>>(x,z,weight(base+"scale1",{W}));
        norm<<<n,threads,0,stream>>>(x,z,weight(base+"norm2.weight",{W}),nullptr);
    }
    void block(int index,int batch) {
        // Keep attention and its plan tile-local. The pointwise FFN can
        // share a weight traversal across two independent sets of rows.
        T *x=hidden.data(),*z=normal.data(),*q=wide.data(),*y=temp.data();
        for (int t=0;t<batch;++t) attention(index,x+t*n*W,z+t*n*W);
        std::string base="decoder.transformer_blocks."+std::to_string(index)+".";
        int rows=batch*n;
        if constexpr (low) {
            if (ffn) {
                auto load=[&](const std::string& key,BF* dst,int in,int out) {
                    upload_bf(ck.get(key+".weight",{std::size_t(out),std::size_t(in)}),dst);
                };
                auto up=base+"ff.net.0.proj",down=base+"ff.net.2";
                ffn->run(mm,up,down,load,param(up+".bias",{2*Ff}),param(down+".bias",{W}),
                         z,q,y,z,rows,false);
            }
        }
        if (!ffn) {
            linear(base+"ff.net.0.proj",z,q,rows,W,2*Ff);
            activate<<<rows,threads,0,stream>>>(q,y);
            linear(base+"ff.net.2",y,z,rows,Ff,W);
        }
        residual<<<rows,threads,0,stream>>>(x,z,weight(base+"scale2",{W}));
        check_cuda(cudaGetLastError(),"video transformer block");
    }
    void compute(std::span<const float> input,int batch=1) {
        int count=n-5;
        for (int t=0;t<batch;++t) {
            auto z=input.subspan(t*count*24,count*24);
            auto x=hidden.data()+t*n*W;
            if constexpr (low) {
                check_cuda(cudaMemcpyAsync(scratch.data(),z.data(),z.size_bytes(),cudaMemcpyHostToDevice,stream),"tile input");
                convert<<<(z.size()+255)/256,256,0,stream>>>(scratch.data(),temp.data(),int(z.size()));
            } else check_cuda(cudaMemcpyAsync(temp.data(),z.data(),z.size_bytes(),cudaMemcpyHostToDevice,stream),"tile input");
            linear("post_quant_conv",temp.data(),wide.data(),count,24,24);
            linear("decoder.proj_in",wide.data(),x,count,24,W);
            auto reg=param("decoder.register_tokens",{1,4,W});
            check_cuda(cudaMemcpyAsync(x+count*W,reg,4*W*sizeof(T),cudaMemcpyDeviceToDevice,stream),
                       "decoder registers");
            check_cuda(cudaMemsetAsync(x+(n-1)*W,0,W*sizeof(T),stream),"decoder cls");
        }
        for (int i=0;i<depth;++i) block(i,batch);
        for (int t=0;t<batch;++t) {
            norm<<<count,threads,0,stream>>>(hidden.data()+t*n*W,normal.data(),weight("decoder.norm_out.weight",{W}),
                                              weight("decoder.norm_out.bias",{W}));
            linear("decoder.proj_out",normal.data(),wide.data()+t*count*patch,count,W,patch);
        }
    }
    std::vector<float> tile(std::span<const float> z) {
        compute(z);
        std::vector<float> result((n-5)*patch);
        const void* output=wide.data();
        if constexpr (low) {
            convert<<<(result.size()+255)/256,256,0,stream>>>(wide.data(),scratch.data(),int(result.size()));
            output=scratch.data();
        }
        check_cuda(cudaMemcpyAsync(result.data(),output,result.size()*4,cudaMemcpyDeviceToHost,stream),
                   "tile output");
        stream.sync();
        return result;
    }
};

std::vector<int> starts(int size,Tiles tiles) {
    if (size<=tiles.size) return {0};
    int stride=tiles.size-tiles.overlap;
    int gaps=(size-tiles.size+stride-1)/stride;
    int extra=tiles.size+gaps*stride-size;
    std::vector<int> out{0};
    for (int i=0;i<gaps;++i)
        out.push_back(out.back()+stride-extra/gaps-int(i<extra%gaps));
    return out;
}
__host__ __device__ float blend(float a,float b,int offset,int extent) {
    float w=float(offset)/extent;
    return (1.f-w)*a+w*b;
}
} // namespace

int decoded_frames(int tokens) {
    if (tokens<1 || tokens>1000000) throw std::invalid_argument("invalid video length");
    return (tokens/5)*17+std::max(0,(tokens%5)*4-3);
}

namespace {
struct TileGrid {
    int h,w,frames,chunks;
    std::vector<int> ys,xs;
    TileGrid(VideoGrid g,Tiles tiles,std::size_t elements)
        : h(std::min(tiles.size,g.height)),w(std::min(tiles.size,g.width)),
          frames(decoded_frames(g.frames)),chunks(std::max(1,(g.frames+2)/5)) {
        if (g.height<1 || g.width<1 || g.height>4096 || g.width>4096 ||
            tiles.size<1 || tiles.size>16 || tiles.overlap<1 || tiles.overlap>=tiles.size ||
            elements!=std::size_t(g.frames)*g.height*g.width*24)
            throw std::invalid_argument("invalid video shape or tile geometry");
        ys=starts(g.height,tiles);
        xs=starts(g.width,tiles);
    }
    void gather(float* dst,std::span<const float> z,VideoGrid g,int chunk,int i,int j) const {
        for (int f=0;f<7;++f) for (int y=0;y<h;++y) {
            auto frame=std::size_t(std::min(chunk*5+f,g.frames-1));
            auto start=((frame*g.height+ys[i]+y)*g.width+xs[j])*24;
            std::copy_n(z.data()+start,w*24,dst+(f*h+y)*w*24);
        }
    }
};

struct Region {
    int h,w,height,width,y,x,rows,cols,top,side,count;
    bool first,last;
};

// Keep the two original neighbouring edges until the current tile has
// been blended. The five trailing frames stay in model-space FP32.
__global__ void stitch(Region r,const BF* tile,const BF* above,const BF* left,
                       float* history,unsigned char* rgb,int* invalid) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if (x>=r.cols || y>=r.rows) return;
    const std::size_t pixel=(std::size_t(r.y+y)*r.width+r.x+x)*3;
    const std::size_t stride=std::size_t(r.height)*r.width*3;
    // One thread reads the preceding chunk's frame t before writing the
    // current chunk's frame t+17 to that same location.
    for (int t=blockIdx.z;t<r.count;t+=17) {
        int f=t+(t<17 ? 3 : 6);
        #pragma unroll
        for (int c=0;c<3;++c) {
            auto read=[&](const BF* buf,int row,int col) {
                int index=(f/4*r.h+row/16)*r.w+col/16;
                return float(buf[index*patch+((c*4+f%4)*16+row%16)*16+col%16]);
            };
            float v=read(tile,y,x);
            if (y<r.top) v=blend(read(above,r.h*16-r.top+y,x),v,y,r.top);
            if (x<r.side) v=blend(read(left,y,r.w*16-r.side+x),v,x,r.side);
            auto offset=pixel+c;
            if (t<5 && !r.first) v=blend(history[t*stride+offset],v,t,5);
            if (t>=17 && !r.last) {
                history[(t-17)*stride+offset]=v;
            } else {
                if (!isfinite(v)) atomicExch(invalid,1);
                constexpr float mean[]={.485f,.456f,.406f},sd[]={.229f,.224f,.225f};
                float value=fminf(1.f,fmaxf(0.f,v*sd[c]+mean[c]));
                rgb[t*stride+offset]=static_cast<unsigned char>(__float2int_rn(value*255.f));
            }
        }
    }
}
} // namespace

namespace {
struct RgbWorkspace {
    std::size_t pixels,elements,raw,history_bytes,saved,bytes;
    RgbWorkspace(VideoGrid g,const TileGrid& grid)
        : pixels(std::size_t(g.height)*g.width*16*16),
          elements(7*grid.h*grid.w*24),raw(7*grid.h*grid.w*patch),
          history_bytes(grid.chunks>1 ? 5*pixels*3*sizeof(float) : 0),
          saved(grid.ys.size()>1 ? grid.xs.size() : grid.xs.size()>1 ? 1 : 0),
          bytes(std::max(Decoder<BF>::scratch_bytes,elements*sizeof(float)+history_bytes+
                         saved*raw*sizeof(BF)+std::min(22,grid.frames)*pixels*3)) {}
};
}

std::size_t detail::prefetch_decoder(const std::filesystem::path& directory) {
    Shards shards(directory);
    std::size_t bytes=0;
    for (const auto& [name,tensor]:shards.index)
        if (name.starts_with("decoder.") || name.starts_with("post_quant_conv."))
            bytes+=advise_pages(*tensor);
    return bytes;
}

// Estimate the decoder live set for session cache eviction only. Count
// the selected FFN precision, paired tiles, and the SDPA workspace limit.
std::size_t detail::video_decode_bytes(const std::filesystem::path& dir,VideoGrid g,
                                       bool reduced,bool gpu_rgb,bool cudnn,bool fp8) {
    TileGrid grid(g,{},std::size_t(g.frames)*g.height*g.width*24);
    const auto depth=std::size_t(decoder_depth(dir));
    const auto scalar=reduced ? sizeof(BF) : sizeof(float);
    const std::size_t n=7*grid.h*grid.w+5;
    const auto rows=n*(cudnn && grid.xs.size()>1 ? 2 : 1);
    const auto padded=fp8 ? std::size_t(VideoFFN::padded(int(rows))) : rows;
    const auto weights=depth*(4*W*W*scalar+3*W*Ff*(fp8?1:scalar)+
                              (8*W+3*Ff)*sizeof(float))+(patch+24)*W*scalar;
    const auto activations=(rows*(W+Ff)+padded*(W+2*Ff))*scalar;
    const auto attention=cudnn ? (512ull<<20) : reduced ? 0 : heads*n*n*sizeof(float);
    const auto staging=fp8 ? W*2*Ff*sizeof(BF)+padded*Ff : 0;
    const auto workspace=gpu_rgb ? RgbWorkspace(g,grid).bytes : reduced ? Decoder<BF>::scratch_bytes : 0;
    return weights+activations+attention+staging+workspace;
}

std::size_t detail::rgb_workspace_bytes(VideoGrid g,Tiles tiles) {
    return RgbWorkspace(g,TileGrid(g,tiles,std::size_t(g.frames)*g.height*g.width*24)).bytes;
}

bool detail::decode_rgb(const std::filesystem::path& directory,VideoGrid g,std::span<const float> z,
                        Tiles tiles,std::vector<std::uint8_t>& result,bool dense,VideoDecodeStats* stats,
                        bool parallel_weights,bool fp8_ffn) {
    TileGrid grid(g,tiles,z.size());
    const auto& xs=grid.xs;
    const auto& ys=grid.ys;
    const int h=grid.h,w=grid.w;
    const auto [pixels,elements,raw,history_bytes,saved,bytes]=RgbWorkspace(g,grid);
    const int capacity=dense && xs.size()>=2 ? 2 : 1;
    Decoder<BF> decoder(directory,h,w,bytes,capacity,fp8_ffn);
    if (parallel_weights) decoder.pipeline=std::make_unique<WeightPipeline>();
    if (dense)
        decoder.sdpa=std::make_unique<DensePlan>(decoder.n,decoder.wide.data(),decoder.temp.data(),
                                                 decoder.stream,DensePlan::Layout::planar_video);
    if (decoder.sdpa) {
        decoder.angles=Buffer<float2>(elements);
        video_angles<<<(elements+255)/256,256,0,decoder.stream>>>(decoder.angles.data(),h,w);
        check_cuda(cudaGetLastError(),"video rotary table");
    }
    // The first tile initializes every weight. Later tiles only overwrite
    // the prefix used to stage the latent input. Reuse the rest in-stream.
    auto history=decoder.scratch.data()+elements;
    auto above=reinterpret_cast<BF*>(history+history_bytes/sizeof(float));
    auto rgb=reinterpret_cast<unsigned char*>(above+saved*raw);
    Buffer<int> invalid(1);
    auto& s=decoder.stream;
    check_cuda(cudaMemsetAsync(invalid.data(),0,sizeof(int),s),"video status");
    std::vector<float> input(capacity*elements);
    result.resize(std::size_t(grid.frames)*pixels*3);
    for (int chunk=0;chunk<grid.chunks;++chunk) {
        bool last=chunk+1==grid.chunks;
        int count=std::min(22,grid.frames-chunk*17);
        for (int i=0;i<int(ys.size());++i) for (int j=0;j<int(xs.size());++j) {
            // Preserve left/above stitching order even for an odd final column.
            int local=j%capacity;
            if (!local) {
                int batch=std::min(capacity,int(xs.size())-j);
                for (int t=0;t<batch;++t) grid.gather(input.data()+t*elements,z,g,chunk,i,j+t);
                decoder.compute(input,batch);
            }
            if (decoder.pipeline) {
                // Every parameter is now resident. Release pinned memory
                // and CPU workers before processing the remaining tiles.
                decoder.pipeline->copy.sync();
                decoder.pipeline.reset();
            }
            Region r{h,w,g.height*16,g.width*16,ys[i]*16,xs[j]*16,
                     (i+1<int(ys.size()) ? ys[i+1]-ys[i] : h)*16,
                     (j+1<int(xs.size()) ? xs[j+1]-xs[j] : w)*16,
                     i ? (ys[i-1]+h-ys[i])*16 : 0,j ? (xs[j-1]+w-xs[j])*16 : 0,
                     count,chunk==0,last};
            auto slot=above+(saved>1 ? j*raw : 0);
            auto left=saved>1 && j ? slot-raw : above;
            auto tile=decoder.wide.data()+local*raw;
            stitch<<<dim3((r.cols+31)/32,(r.rows+7)/8,17),dim3(32,8),0,s>>>
                (r,tile,slot,left,history,rgb,invalid.data());
            check_cuda(cudaGetLastError(),"video tile blending");
            if (i+1<int(ys.size()) || j+1<int(xs.size()))
                check_cuda(cudaMemcpyAsync(slot,tile,raw*sizeof(BF),cudaMemcpyDeviceToDevice,s),"save video edge");
        }
        check_cuda(cudaMemcpyAsync(result.data()+std::size_t(chunk)*17*pixels*3,rgb,
                    (last ? count : 17)*pixels*3,cudaMemcpyDeviceToHost,s),"video RGB");
    }
    int failed=0;
    check_cuda(cudaMemcpyAsync(&failed,invalid.data(),sizeof(int),cudaMemcpyDeviceToHost,s),"video status");
    s.sync();
    if (failed) throw std::runtime_error("nonfinite video");
    if (stats) *stats={"gpu_rgb",fp8_ffn?"fp8_ffn":"bf16_fusion",decoder.scratch.bytes(),bool(decoder.sdpa),parallel_weights,capacity};
    return true;
}

std::vector<float> decode_video(const std::filesystem::path& directory,VideoGrid g,
                                std::span<const float> z,Tiles tiles,bool bf16) {
    TileGrid grid(g,tiles,z.size());
    const int h=grid.h,w=grid.w,frames=grid.frames;
    const auto& xs=grid.xs;
    const auto& ys=grid.ys;
    int H=g.height*16, Wout=g.width*16;
    std::vector<float> result(std::size_t(frames)*H*Wout*3);
    std::unique_ptr<Decoder<float>> full;
    std::unique_ptr<Decoder<BF>> low;
    if (bf16) low=std::make_unique<Decoder<BF>>(directory,h,w);
    else full=std::make_unique<Decoder<float>>(directory,h,w);
    std::vector<float> tile(7*h*w*24);
    std::vector<std::vector<float>> last(xs.size());
    int chunks=std::max(1,(g.frames+2)/5);
    for (int chunk=0;chunk<chunks;++chunk) {
        for (int i=0;i<int(ys.size());++i) {
            std::vector<float> left;
            for (int j=0;j<int(xs.size());++j) {
                grid.gather(tile.data(),z,g,chunk,i,j);
                auto raw=bf16 ? low->tile(tile) : full->tile(tile);
                int rows=(i+1<int(ys.size()) ? ys[i+1]-ys[i] : h)*16;
                int cols=(j+1<int(xs.size()) ? xs[j+1]-xs[j] : w)*16;
                int top=i ? (ys[i-1]+h-ys[i])*16 : 0;
                int side=j ? (xs[j-1]+w-xs[j])*16 : 0;
                for (int t=0;t<22 && chunk*17+t<frames;++t) {
                    int f=t+(t<17 ? 3 : 6);
                    int frame=chunk*17+t;
                    for (int y=0;y<rows;++y) for (int x=0;x<cols;++x) {
                        auto pixel=[&](const std::vector<float>& buf,int r,int s,int c) {
                            int patch_id=(f/4*h+r/16)*w+s/16;
                            return buf[patch_id*patch+((c*4+f%4)*16+r%16)*16+s%16];
                        };
                        auto offset=((std::size_t(frame)*H+ys[i]*16+y)*Wout+xs[j]*16+x)*3;
                        for (int c=0;c<3;++c) {
                            float v=pixel(raw,y,x,c);
                            // Each preceding neighbour contributes its original unblended edge.
                            if (y<top) v=blend(pixel(last[j],h*16-top+y,x,c),v,y,top);
                            if (x<side) v=blend(pixel(left,y,w*16-side+x,c),v,x,side);
                            if (chunk>0 && t<5) v=blend(result[offset+c],v,t,5);
                            result[offset+c]=v;
                        }
                    }
                }
                if (j>0) last[j-1]=std::move(left);
                left=std::move(raw);
            }
            last.back()=std::move(left);
        }
    }
    return result;
}
} // namespace undercrank

namespace undercrank {
namespace {
__global__ void group_silu(const float* x,float* out,const float* gamma,const float* beta,int pixels,int channels) {
    const int per=channels/32, start=(blockIdx.x/32)*pixels*channels+(blockIdx.x%32)*per;
    const int count=pixels*per;
    float sum=0.f;
    for (int j=threadIdx.x;j<count;j+=threads)
        sum+=x[start+(j/per)*channels+j%per];
    float mean=reduce(sum)/count;
    sum=0.f;
    for (int j=threadIdx.x;j<count;j+=threads) {
        float v=x[start+(j/per)*channels+j%per]-mean;
        sum=fmaf(v,v,sum);
    }
    float inv=rsqrtf(reduce(sum)/count+1.e-6f);
    for (int j=threadIdx.x;j<count;j+=threads) {
        int idx=start+(j/per)*channels+j%per,c=(blockIdx.x%32)*per+j%per;
        float v=(x[idx]-mean)*inv*gamma[c]+beta[c];
        out[idx]=v/(1.f+expf(-v));
    }
}

__device__ int mirror(int x,int n) { return x<0 ? -x : (x>=n ? 2*n-x-2 : x); }
__global__ void patches3d(const float* x,float* y,int start,int h,int w,int channels,int spatial,int temporal) {
    int idx=start+blockIdx.x;
    int cols=w/spatial,rows=h/spatial;
    int t=idx/(cols*rows)*temporal;
    int r=idx/cols%rows*spatial-(spatial==1);
    int c=idx%cols*spatial-(spatial==1);
    for (int j=threadIdx.x;j<channels*27;j+=threads) {
        int f=t-2+(j%27)/9;
        int row=mirror(r+(j%9)/3,h),col=mirror(c+j%3,w);
        y[blockIdx.x*channels*27+j]=f>=0 ? x[((f*h+row)*w+col)*channels+j/27] : 0.f;
    }
}
__global__ void skip_add(float* y,const float* x,int width) {
    for (int c=threadIdx.x;c<width;c+=threads) y[blockIdx.x*width+c]+=x[blockIdx.x*width+c];
}

struct Encoder : Parameters {
    Buffer<float> x,a,b,c,columns;
    explicit Encoder(const std::filesystem::path& directory,int pixels):Parameters(directory),
        x(pixels*128),a(pixels*128),b(pixels*128),c(pixels*128),columns(16*1024*1024) {}
    void conv(const std::string& key,const float* src,float* dst,VideoGrid g,int in,int out,
              int kernel=3,int spatial=1,int temporal=1) {
        auto k=std::size_t(kernel);
        auto w=weight(key+".weight",{std::size_t(out),std::size_t(in),k,k,k});
        auto bias=weight(key+".bias",{std::size_t(out)});
        int rows=((g.frames+temporal-1)/temporal)*(g.height/spatial)*(g.width/spatial);
        int cols=in*kernel*kernel*kernel;
        int chunk=int(columns.size()/cols);
        for (int start=0;start<rows;start+=chunk) {
            int n=std::min(rows-start,chunk);
            if (kernel>1) patches3d<<<n,threads,0,stream>>>(src,columns.data(),start,g.height,g.width,in,spatial,temporal);
            auto block=kernel>1 ? columns.data() : src+start*in;
            blas(cublasSgemm(mm.handle,CUBLAS_OP_T,CUBLAS_OP_N,out,n,cols,&one,
                             w,cols,block,cols,&zero,dst+start*out,out),"video conv3d");
        }
        bias_add<<<rows,threads,0,stream>>>(dst,bias,out);
        check_cuda(cudaGetLastError(),"encoder convolution");
    }
    void gn(const std::string& key,const float* src,float* dst,VideoGrid g,int width) {
        group_silu<<<g.frames*32,threads,0,stream>>>(src,dst,weight(key+".weight",{std::size_t(width)}),
            weight(key+".bias",{std::size_t(width)}),g.height*g.width,width);
    }
    std::vector<float> encode(VideoGrid g,std::span<const float> tile) {
        check_cuda(cudaMemcpyAsync(a.data(),tile.data(),tile.size_bytes(),cudaMemcpyHostToDevice,stream),"encoder tile");
        conv("encoder.conv_in",a.data(),x.data(),g,3,128);
        int in=128;
        constexpr int dims[]={128,256,256,512,512,1024};
        for (int i=0;i<6;++i) {
            std::string base="encoder.down_blocks."+std::to_string(i)+".";
            int out=dims[i];
            for (int j=0;j<2;++j) {
                auto r=base+"resnets."+std::to_string(j)+".";
                gn(r+"norm1",x.data(),a.data(),g,in);
                conv(r+"conv1",a.data(),b.data(),g,in,out);
                gn(r+"norm2",b.data(),a.data(),g,out);
                conv(r+"conv2",a.data(),b.data(),g,out,out);
                if (in!=out) conv(r+"conv_shortcut",x.data(),c.data(),g,in,out,1);
                skip_add<<<g.frames*g.height*g.width,threads,0,stream>>>(b.data(),in==out ? x.data() : c.data(),out);
                std::swap(x,b);
                in=out;
            }
            if (i<4) {
                int temporal=(i==1 || i==2) ? 2 : 1;
                conv(base+"downsamplers.0.conv",x.data(),a.data(),g,in,in,3,2,temporal);
                std::swap(x,a);
                g={(g.frames+temporal-1)/temporal,g.height/2,g.width/2};
            }
        }
        gn("encoder.norm_out",x.data(),a.data(),g,in);
        conv("encoder.conv_out",a.data(),b.data(),g,in,48);
        conv("quant_conv",b.data(),x.data(),g,48,48,1);
        std::vector<float> out(g.frames*g.height*g.width*48);
        check_cuda(cudaMemcpyAsync(out.data(),x.data(),out.size()*4,cudaMemcpyDeviceToHost,stream),"moments");
        stream.sync();
        return out;
    }
};

// The conditioning posterior uses a fresh CPU generator per reference.
std::vector<float> posterior_noise(std::size_t n) {
    if (n%16) throw std::invalid_argument("unaligned conditioning latent");
    std::mt19937 rng(42);
    std::vector<float> noise(n);
    for (std::size_t i=0;i<n;i+=16) {
        float u[16];
        for (auto& v:u) v=(rng() & 0xffffffu)/16777216.f;
        for (int j=0;j<8;++j) {
            float r=std::sqrt(-2.f*std::log(1.f-u[j]));
            float a=6.283185307179586f*u[j+8];
            noise[i+j]=r*std::cos(a);
            noise[i+j+8]=r*std::sin(a);
        }
    }
    return noise;
}
} // namespace

std::vector<float> encode_video(const std::filesystem::path& directory,VideoGrid g,
                                std::span<const std::uint8_t> rgb,Tiles tiles) {
    return detail::encode_tiles(directory,g,rgb,tiles,nullptr);
}

std::vector<float> detail::encode_tiles(const std::filesystem::path& directory,VideoGrid g,
                                         std::span<const std::uint8_t> rgb,Tiles tiles,
                                         std::future<void>* after_first) {
    if (g.frames<1 || g.frames>2450 || g.height<32 || g.width<32 || g.height>8192 || g.width>8192 ||
        g.height%32 || g.width%32 || tiles.size<2 || tiles.size>16 || tiles.overlap<1 ||
        tiles.overlap>=tiles.size || rgb.size()!=std::size_t(g.frames)*g.height*g.width*3)
        throw std::invalid_argument("invalid conditioning geometry");
    int H=g.height/16,Wout=g.width/16;
    int h=std::min(tiles.size,H),w=std::min(tiles.size,Wout);
    auto ys=starts(H,tiles),xs=starts(Wout,tiles);
    int chunks=(g.frames+16)/17,frames=g.frames==1 ? 1 : 17;
    int total=g.frames==1 ? 1 : chunks*5-3;
    std::size_t pixels=std::size_t(total)*H*Wout;
    if (pixels>4000000) throw std::length_error("conditioning sequence too large");
    Encoder encoder(directory,frames*h*w*256);
    Standardization stats(directory,24);
    auto noise=posterior_noise(pixels*24);
    std::vector<float> result(pixels*24);
    std::vector<float> tile(frames*h*w*256*3);
    constexpr float mean[]={.485f,.456f,.406f},sd[]={.229f,.224f,.225f};
    for (int chunk=0;chunk<chunks;++chunk) {
        std::vector<std::vector<float>> last(xs.size());
        for (int i=0;i<int(ys.size());++i) {
            std::vector<float> left;
            for (int j=0;j<int(xs.size());++j) {
                int index=0;
                for (int f=0;f<frames;++f) for (int r=0;r<h*16;++r) for (int s=0;s<w*16;++s) {
                    auto t=std::size_t(std::min(chunk*17+f,g.frames-1));
                    auto src=((t*g.height+ys[i]*16+r)*g.width+xs[j]*16+s)*3;
                    for (int c=0;c<3;++c) tile[index++]=(rgb[src+c]/255.f-mean[c])/sd[c];
                }
                auto raw=encoder.encode({frames,h*16,w*16},tile);
                // encode() has synchronized its stream. Hold no CUDA work at the gate.
                if (after_first && !chunk && !i && !j) after_first->get();
                int rows=i+1<int(ys.size()) ? ys[i+1]-ys[i] : h;
                int cols=j+1<int(xs.size()) ? xs[j+1]-xs[j] : w;
                int top=i ? ys[i-1]+h-ys[i] : 0,side=j ? xs[j-1]+w-xs[j] : 0;
                for (int f=0;f<5 && chunk*5+f<total;++f)
                    for (int r=0;r<rows;++r) for (int s=0;s<cols;++s) {
                        auto moment=[&](int c) {
                            int idx=((f*h+r)*w+s)*48+c;
                            float v=raw[idx];
                            if (r<top) v=blend(last[j][idx+(h-top)*w*48],v,r,top);
                            if (s<side) v=blend(left[idx+(w-side)*48],v,s,side);
                            return v;
                        };
                        auto p=((chunk*5+f)*H+ys[i]+r)*Wout+xs[j]+s;
                        for (int c=0;c<24;++c) {
                            float sigma=std::exp(.5f*std::clamp(moment(c+24),-30.f,20.f));
                            float value=float(__half(moment(c)+sigma*noise[c*pixels+p]));
                            result[p*24+c]=(value-stats.mean[c])/stats.stdev[c];
                        }
                    }
                if (j>0) last[j-1]=std::move(left);
                left=std::move(raw);
            }
            last.back()=std::move(left);
        }
    }
    return result;
}
} // namespace undercrank
