#include "condition.hpp"
#include "attention.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace undercrank {
namespace {
using namespace detail;
constexpr int width=5120, intermediate=25600, q_dim=8192, kv_dim=1024;
constexpr int threads=256;
const TensorView& tensor(const Checkpoint& ck,const std::string& key,int out,int in=0) {
    const auto& w=ck.at(key+".weight");
    auto shape=std::vector<std::size_t>{std::size_t(out)};
    if (in) shape.push_back(in);
    if (w.shape!=shape || (in && !ck.original_text() ? !is_int8(w.quant) : w.dtype!="BF16"))
        throw std::invalid_argument("unexpected text encoder layer: "+key);
    return w;
}

struct Layer {
    Matrix q,k,v,out,gate,up,down;
    const BF *norm,*post,*qn,*kn;
    Buffer<std::byte> arena;
    void load(const Checkpoint& ck,int index,cudaStream_t stream) {
        std::string base="model.layers."+std::to_string(index)+".";
        std::size_t cursor=0;
        auto stage=[&](const TensorView& t) {
            std::size_t offset=cursor;
            cursor+=(t.data.size()+255)/256*256;
            if (cursor>arena.bytes()) throw std::length_error("text weight slot too small");
            auto* dst=arena.data()+offset;
            check_cuda(cudaMemcpyAsync(dst,t.data.data(),t.data.size(),cudaMemcpyHostToDevice,stream),"text weights");
            return dst;
        };
        auto linear=[&](std::string key,int out,int in) {
            const auto& w=tensor(ck,base+key,out,in);
            auto data=stage(w);
            auto scale=w.quant==Quant::none ? nullptr : stage(ck.at(base+key+".weight_scale"));
            return Matrix{data,reinterpret_cast<const float*>(scale),out,in,w.quant};
        };
        auto weight=[&](std::string key,int size) {
            return reinterpret_cast<const BF*>(stage(tensor(ck,base+key,size)));
        };
        q=linear("self_attn.q_proj",q_dim,width);
        k=linear("self_attn.k_proj",kv_dim,width);
        v=linear("self_attn.v_proj",kv_dim,width);
        out=linear("self_attn.o_proj",width,q_dim);
        gate=linear("mlp.gate_proj",intermediate,width);
        up=linear("mlp.up_proj",intermediate,width);
        down=linear("mlp.down_proj",width,intermediate);
        norm=weight("input_layernorm",width);
        post=weight("post_attention_layernorm",width);
        qn=weight("self_attn.q_norm",K);
        kn=weight("self_attn.k_norm",K);
    }
};

__device__ float sum(float x) {
    __shared__ float partial[8];
    for (int delta=16;delta;delta/=2) x+=__shfl_xor_sync(0xffffffff,x,delta);
    if (threadIdx.x%32==0) partial[threadIdx.x/32]=x;
    __syncthreads();
    x=(threadIdx.x%32<blockDim.x/32) ? partial[threadIdx.x%32] : 0.f;
    for (int delta=16;delta;delta/=2) x+=__shfl_xor_sync(0xffffffff,x,delta);
    return x;
}

__global__ void rms(const BF* x,const BF* scale,BF* y) {
    x+=blockIdx.x*width;
    y+=blockIdx.x*width;
    float squares=0;
    for (int i=threadIdx.x;i<width;i+=threads) squares+=float(x[i])*float(x[i]);
    float inv=rsqrtf(sum(squares)/width+1.e-6f);
    for (int i=threadIdx.x;i<width;i+=threads) y[i]=BF(float(x[i])*inv)*scale[i];
}

__global__ void rotate(BF* x,const BF* norm,int heads,const int3* positions) {
    __shared__ BF tmp[K];
    int i=threadIdx.x;
    auto row=blockIdx.x/heads;
    x+=blockIdx.x*K;
    float v=float(x[i]);
    float inv=rsqrtf(sum(v*v)/K+1.e-6f);
    tmp[i]=BF(v*inv)*norm[i];
    __syncthreads();
    int axis=i%64<60 ? i%64%3 : 0;
    int3 p=positions[row];
    float phase=float(axis==0?p.x:axis==1?p.y:p.z)/powf(5000000.f,float(i%64)/64.f);
    auto cross=i<64 ? -tmp[i+64] : tmp[i-64];
    x[i]=tmp[i]*BF(cosf(phase))+cross*BF(sinf(phase));
}

__global__ void combine(BF* x,const BF* add) {
    for (int j=threadIdx.x;j<width;j+=threads) {
        int i=blockIdx.x*width+j;
        x[i]=x[i]+add[i];
    }
}
__global__ void activate(BF* gate,const BF* up) {
    for (int j=threadIdx.x;j<intermediate;j+=threads) {
        int i=blockIdx.x*intermediate+j;
        float x=float(gate[i]);
        gate[i]=BF(x/(1.f+expf(-x)))*up[i];
    }
}
} // namespace

std::vector<float> encode_text(const Checkpoint& ck,std::span<const int> tokens,const TextObserver& observe) {
    return encode_condition(ck,tokens,{},observe);
}

std::vector<float> encode_condition(const Checkpoint& ck,std::span<const int> tokens,
                                    std::span<const VisionFeatures> vision,const TextObserver& observe) {
    return detail::language(ck,tokens,vision,observe,false);
}

static std::size_t arena_bytes(const Checkpoint& ck) {
    return std::size_t(width)*(ck.original_text()?2:1)*(2*q_dim+2*kv_dim+3*intermediate)+(1<<20);
}

std::size_t detail::language_bytes(const Checkpoint& ck,std::size_t tokens,bool prefetch) {
    if (!tokens || tokens>8192) throw std::invalid_argument("expected 1..8192 text tokens");
    const auto rows=std::max<std::size_t>(32,(tokens+15)/16*16);
    const auto activations=rows*(2*width+q_dim+2*kv_dim+2*intermediate)*sizeof(BF);
    const auto scratch=rows*intermediate+std::min<std::size_t>(rows,1024)*intermediate*sizeof(int);
    return arena_bytes(ck)*(prefetch?2:1)+activations+scratch;
}

std::vector<float> detail::language(const Checkpoint& ck,std::span<const int> tokens,
                                    std::span<const VisionFeatures> vision,const TextObserver& observe,
                                    bool prefetch) {
    if (tokens.empty() || tokens.size()>8192) throw std::invalid_argument("expected 1..8192 text tokens");
    const auto& table=ck.at("model.embed_tokens.weight");
    if (table.dtype!="BF16" || table.shape!=std::vector<std::size_t>{151936,width})
        throw std::invalid_argument("invalid token embedding table");
    std::vector<BF> host(tokens.size()*width);
    std::vector<int3> positions(tokens.size());
    std::vector<std::size_t> offsets;
    int time=0;
    for (std::size_t i=0;i<tokens.size();) {
        int id=tokens[i];
        if (id<0 || id>=151936) throw std::invalid_argument("bad token ID");
        if (id==151655 || id==151656) {
            if (offsets.size()>=vision.size()) throw std::invalid_argument("missing visual features");
            const auto& image=vision[offsets.size()];
            if (image.rows<=0 || image.cols<=0 || std::size_t(image.rows)*image.cols>tokens.size()-i)
                throw std::invalid_argument("invalid feature grid");
            int count=image.rows*image.cols;
            if (image.pooled.size()!=std::size_t(count)*width)
                throw std::invalid_argument("invalid visual embedding size");
            for (const auto& group:image.deep) if (group.size()!=image.pooled.size())
                throw std::invalid_argument("invalid deep vision features");
            offsets.push_back(i*width);
            for (int j=0;j<count;++j) {
                if (tokens[i+j]!=id) throw std::invalid_argument("non-contiguous vision sequence");
                positions[i+j]=make_int3(time,time+j/image.cols,time+j%image.cols);
            }
            std::copy(image.pooled.begin(),image.pooled.end(),host.begin()+i*width);
            time+=std::max(image.rows,image.cols);
            i+=count;
        } else {
            positions[i]=make_int3(time,time,time);
            ++time;
            std::memcpy(host.data()+i*width,table.data.data()+std::size_t(id)*width*sizeof(BF),width*sizeof(BF));
            ++i;
        }
    }
    if (offsets.size()!=vision.size()) throw std::invalid_argument("unused visual features");
    int n=int(tokens.size());
    std::size_t padded=std::max(32,(n+15)/16*16);
    Stream s;
    Buffer<int3> coords(n);
    check_cuda(cudaMemcpyAsync(coords.data(),positions.data(),coords.bytes(),cudaMemcpyHostToDevice,s),"positions");
    Matmul mm(s);
    mm.reserve(n,intermediate,intermediate,0);
    Layer layers[2];
    layers[0].arena=Buffer<std::byte>(arena_bytes(ck));
    Buffer<BF> x(n*width),work(padded*width),q(padded*q_dim),k(padded*kv_dim),v(padded*kv_dim);
    Buffer<BF> gate(padded*intermediate),up(padded*intermediate);
    check_cuda(cudaMemcpyAsync(x.data(),host.data(),x.bytes(),cudaMemcpyHostToDevice,s),"embeddings");
    auto download=[&] {
        check_cuda(cudaMemcpyAsync(host.data(),x.data(),x.bytes(),cudaMemcpyDeviceToHost,s),"text download");
        s.sync();
        return std::vector<float>(host.begin(),host.end());
    };
    // The next layer can upload while the current layer reads the other slot.
    // ready protects reads, done protects overwrites two iterations later.
    Stream copy;
    std::array<Event,2> ready,done;
    if (prefetch) layers[1].arena=Buffer<std::byte>(layers[0].arena.bytes());
    if (observe) observe(0,download());
    for (int i=0;i<50;++i) {
        int slot=prefetch ? i%2 : 0;
        auto& layer=layers[slot];
        if (prefetch) {
            if (i>=2) done[slot].wait(copy);
            layer.load(ck,i,copy);
            ready[slot].record(copy);
            ready[slot].wait(s);
        } else layer.load(ck,i,s);
        rms<<<n,threads,0,s>>>(x.data(),layer.norm,work.data());
        project(mm,layer.q,work.data(),q.data(),n);
        project(mm,layer.k,work.data(),k.data(),n);
        project(mm,layer.v,work.data(),v.data(),n);
        rotate<<<n*64,K,0,s>>>(q.data(),layer.qn,64,coords.data());
        rotate<<<n*8,K,0,s>>>(k.data(),layer.kn,8,coords.data());
        causal_gqa(q.data(),k.data(),v.data(),gate.data(),n,s);
        project(mm,layer.out,gate.data(),work.data(),n);
        combine<<<n,threads,0,s>>>(x.data(),work.data());
        rms<<<n,threads,0,s>>>(x.data(),layer.post,work.data());
        project(mm,layer.gate,work.data(),gate.data(),n);
        project(mm,layer.up,work.data(),up.data(),n);
        activate<<<n,threads,0,s>>>(gate.data(),up.data());
        project(mm,layer.down,gate.data(),work.data(),n);
        combine<<<n,threads,0,s>>>(x.data(),work.data());
        if (i<3) for (std::size_t j=0;j<vision.size();++j) {
            const auto& src=vision[j].deep[i];
            std::vector<BF> converted(src.begin(),src.end());
            check_cuda(cudaMemcpyAsync(work.data(),converted.data(),src.size()*2,cudaMemcpyHostToDevice,s),
                       "deep vision features");
            combine<<<src.size()/width,threads,0,s>>>(x.data()+offsets[j],work.data());
            s.sync();
        }
        if (prefetch) done[slot].record(s);
        check_cuda(cudaGetLastError(),"text layer");
        if (observe && (i==0 || i==24)) observe(i+1,download());
    }
    auto result=download();
    if (observe) observe(50,result);
    return result;
}
} // namespace undercrank
