#include <undercrank/audio.hpp>
#include "linear.cuh"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>

namespace undercrank {
namespace {
using namespace detail;
constexpr int threads=256;
constexpr float one=1.f,zero=0.f;
int grid(int n) { return (n+threads-1)/threads; }

__global__ void normalize_weight(float* w,const float* g,int cols) {
    __shared__ float sums[threads];
    int t=threadIdx.x;
    w+=blockIdx.x*cols;
    float local=0;
    for (int i=t;i<cols;i+=threads) local=fmaf(w[i],w[i],local);
    sums[t]=local;
    __syncthreads();
    for (int step=threads/2;step;step/=2) {
        if (t<step) sums[t]+=sums[t+step];
        __syncthreads();
    }
    float s=g[blockIdx.x]/sqrtf(sums[0]);
    for (int i=t;i<cols;i+=threads) w[i]*=s;
}

__global__ void columns(const float* x,float* out,int n,int channels,int taps,int dilation,int stride,int pad,int rows,int start) {
    int r=start+blockIdx.x;
    const float* src=x+(r/rows)*n*channels;
    for (int j=threadIdx.x;j<channels*taps;j+=threads) {
        int t=(r%rows)*stride-pad+(j%taps)*dilation;
        out[blockIdx.x*channels*taps+j]=t>=0 && t<n ? src[t*channels+j/taps] : 0.f;
    }
}
__global__ void add(float* x,const float* b,const float* skip,int width,int count) {
    int i=blockIdx.x*threads+threadIdx.x;
    if (i<count) x[i]=(x[i]+(b ? b[i%width] : 0.f))+(skip ? skip[i] : 0.f);
}

__global__ void fold(const float* x,float* out,const float* bias,int n,int width,int taps,int rate) {
    int i=blockIdx.x*threads+threadIdx.x;
    if (i>=2*n*rate*width) return;
    int batch=i/(n*rate*width), t=i/width%(n*rate)+(taps-rate)/2, c=i%width;
    float y=0;
    for (int j=t%rate;j<taps;j+=rate) {
        int pos=(t-j)/rate;
        if (pos>=0 && pos<n) y+=x[((batch*n+pos)*width+c)*taps+j];
    }
    out[i]=y+bias[c];
}
__global__ void up_snake(const float* x,float* y,const float* filter,const float* a,const float* b,int n,int width) {
    int i=blockIdx.x*threads+threadIdx.x;
    if (i>=4*n*width) return;
    int batch=i/(2*n*width),t=i/width%(2*n),c=i%width;
    float v=0;
    // The 12-tap transpose filter sees replicated samples at both edges.
    for (int j=(t+5)%2;j<12;j+=2) {
        int pos=min(n-1,max(0,(t+5-j)/2));
        v=fmaf(x[(batch*n+pos)*width+c],filter[j],v);
    }
    v*=2.f;
    float s=sinf(expf(a[c])*v);
    y[i]=v+(s*s)/(expf(b[c])+1.e-9f);
}
__global__ void downsample(const float* x,float* y,const float* filter,int n,int width) {
    int i=blockIdx.x*threads+threadIdx.x;
    if (i>=2*n*width) return;
    int batch=i/(n*width),t=i/width%n,c=i%width;
    float v=0;
    for (int j=0;j<12;++j) {
        int pos=min(2*n-1,max(0,t*2+j-5));
        v=fmaf(x[(batch*2*n+pos)*width+c],filter[j],v);
    }
    y[i]=v;
}
__global__ void accumulate(float* sum,const float* x,int branch,int count) {
    int i=blockIdx.x*threads+threadIdx.x;
    if (i<count) {
        float v=branch ? sum[i]+x[i] : x[i];
        sum[i]=branch==2 ? v/3.f : v;
    }
}

struct Audio {
    const Checkpoint& ck;
    Stream stream;
    Matmul mm{stream};
    Buffer<float> data,scratch;
    std::unordered_map<std::string,std::size_t> offsets;
    Audio(const Checkpoint& weights,bool encoder,int frames):ck(weights) {
        std::size_t size=0;
        for (auto& [key,t]:ck.tensors()) {
            bool decoder=key.starts_with("decoder.") || key.starts_with("dec_in_proj.");
            if (encoder==decoder) continue;
            if (t.dtype!="F32" || t.data.size()>(1ull<<30) || size>(1ull<<29))
                throw std::invalid_argument("unsupported audio tensor: "+key);
            offsets.emplace(key,size);
            size+=(t.data.size()/4+3)/4*4;
        }
        data=Buffer<float>(size);
        // One reusable im2col buffer. Largest intermediate has 6400 elements
        // per latent frame and channel, with a maximum convolution width of 11.
        scratch=Buffer<float>(encoder ? (16ull<<20) : std::size_t(frames)*2*6400*11);
        std::vector<float> staging(size);
        for (auto& [key,off]:offsets) {
            const auto& t=ck.at(key);
            std::memcpy(staging.data()+off,t.data.data(),t.data.size());
        }
        check_cuda(cudaMemcpyAsync(data.data(),staging.data(),data.bytes(),cudaMemcpyHostToDevice,stream),
                   "audio weights");
        stream.sync();
    }
    float* get(const std::string& name,std::initializer_list<int> dims) {
        auto& shape=ck.at(name).shape;
        if (!std::equal(shape.begin(),shape.end(),dims.begin(),dims.end()))
            throw std::invalid_argument("bad audio shape: "+name);
        return data.data()+offsets.at(name);
    }
    float* normalized(const std::string& name,int out,int in,int taps) {
        float* w=get(name+".weight_v",{out,in,taps});
        normalize_weight<<<out,threads,0,stream>>>(w,get(name+".weight_g",{out,1,1}),in*taps);
        return w;
    }
    void conv(const std::string& name,const float* x,float* y,int n,int in,int out,int taps,
              int dilation=1,const float* skip=nullptr,bool raw=false,bool bias=true,int stride=1,int pad=-1) {
        if (pad<0) pad=dilation*(taps-1)/2;
        int rows=(n+2*pad-dilation*(taps-1)-1)/stride+1;
        auto w=raw ? get(name+".weight",{out,in,taps}) : normalized(name,out,in,taps);
        auto b=bias ? get(name+".bias",{out}) : nullptr;
        int chunk=int(std::min<std::size_t>(32768,scratch.size()/(in*taps)));
        if (!chunk) throw std::length_error("audio columns");
        for (int start=0;start<2*rows;start+=chunk) {
            int count=std::min(chunk,2*rows-start);
            if (taps>1)
                columns<<<count,threads,0,stream>>>(x,scratch.data(),n,in,taps,dilation,stride,pad,rows,start);
            const float* columns_data=taps>1 ? scratch.data() : x+start*in;
            blas(cublasSgemm(mm.handle,CUBLAS_OP_T,CUBLAS_OP_N,out,count,in*taps,&one,w,in*taps,
                 columns_data,in*taps,&zero,y+start*out,out),"audio convolution");
        }
        add<<<grid(2*rows*out),threads,0,stream>>>(y,b,skip,out,2*rows*out);
        check_cuda(cudaGetLastError(),"audio conv");
    }
    void transpose(const std::string& name,const float* x,float* y,int n,int in,int out,int taps,int rate) {
        auto w=normalized(name,in,out,taps);
        if (std::size_t(n)*2*out*taps>scratch.size()) throw std::length_error("audio transpose");
        blas(cublasSgemm(mm.handle,CUBLAS_OP_N,CUBLAS_OP_N,out*taps,2*n,in,&one,w,out*taps,
            x,in,&zero,scratch.data(),out*taps),"audio transpose");
        fold<<<grid(2*n*rate*out),threads,0,stream>>>(scratch.data(),y,get(name+".bias",{out}),n,out,taps,rate);
        check_cuda(cudaGetLastError(),"audio transpose");
    }
    void activate(const std::string& key,const float* x,float* y,int n,int width) {
        auto up=get(key+".upsample.filter",{1,1,12});
        auto down=get(key+".downsample.lowpass.filter",{1,1,12});
        auto a=get(key+".act.alpha",{width}),b=get(key+".act.beta",{width});
        up_snake<<<grid(4*n*width),threads,0,stream>>>(x,scratch.data(),up,a,b,n,width);
        downsample<<<grid(2*n*width),threads,0,stream>>>(scratch.data(),y,down,n,width);
        check_cuda(cudaGetLastError(),"SnakeBeta");
    }
};
} // namespace

std::vector<float> decode_audio(const Checkpoint& ck,std::span<const float> latents) {
    if (latents.empty() || latents.size()%64 || latents.size()/64>4096)
        throw std::invalid_argument("expected stereo audio with 1..4096 latent frames");
    int n=int(latents.size()/64);
    Audio model(ck,false,n);
    auto& s=model.stream;
    std::size_t capacity=2*n*6400;
    Buffer<float> state(capacity),up(capacity),branch(capacity),tmp(capacity),act(capacity);
    check_cuda(cudaMemcpyAsync(state.data(),latents.data(),latents.size_bytes(),cudaMemcpyHostToDevice,s),
               "audio input");
    model.conv("dec_in_proj",state.data(),tmp.data(),n,32,2048,1,1,nullptr,true);
    model.conv("decoder.conv_pre",tmp.data(),state.data(),n,2048,1024,7);
    int width=1024;
    for (int i=0;i<7;++i) {
        int rate=i<2 ? 5 : 2;
        model.transpose("decoder.ups."+std::to_string(i)+".0",state.data(),up.data(),n,width,width/2,i<2?9:4,rate);
        n*=rate;
        width/=2;
        for (int j=0;j<3;++j) {
            auto base="decoder.resblocks."+std::to_string(i*3+j)+".";
            int taps=3+4*j;
            const float* x=up.data();
            for (int k=0;k<3;++k) {
                model.activate(base+"activations."+std::to_string(2*k),x,act.data(),n,width);
                model.conv(base+"convs1."+std::to_string(k),act.data(),tmp.data(),n,width,width,taps,1+2*k);
                model.activate(base+"activations."+std::to_string(2*k+1),tmp.data(),act.data(),n,width);
                // The GEMM must not overwrite its own residual input.
                model.conv(base+"convs2."+std::to_string(k),act.data(),tmp.data(),n,width,width,taps,1,x);
                std::swap(tmp,branch);
                x=branch.data();
            }
            accumulate<<<grid(2*n*width),threads,0,s>>>(state.data(),x,j,2*n*width);
        }
    }
    model.activate("decoder.activation_post",state.data(),act.data(),n,width);
    model.conv("decoder.conv_post",act.data(),tmp.data(),n,width,1,7,1,nullptr,false,false);
    std::vector<float> samples(2*n);
    check_cuda(cudaMemcpyAsync(samples.data(),tmp.data(),samples.size()*4,cudaMemcpyDeviceToHost,s),"audio result");
    s.sync();
    for (float& v:samples) v=std::clamp(v,-1.f,1.f);
    return samples;
}
} // namespace undercrank

namespace undercrank {
namespace {
__global__ void snake(const float* x,float* y,const float* alpha,int width,int count) {
    int i=blockIdx.x*threads+threadIdx.x;
    if (i<count) {
        float a=alpha[i%width],v=x[i],s=sinf(a*v);
        y[i]=v+s*s/(a+1.e-9f);
    }
}
__global__ void layer_norm(const float* x,float* y,const float* gamma,const float* beta,int width) {
    __shared__ float tmp[threads];
    int t=threadIdx.x;
    x+=blockIdx.x*width;
    y+=blockIdx.x*width;
    float mean=0,inv=0;
    for (int pass=0;pass<2;++pass) {
        float sum=0;
        for (int i=t;i<width;i+=threads) {
            float v=x[i]-mean;
            sum+=pass ? v*v : v;
        }
        tmp[t]=sum;
        __syncthreads();
        for (int stride=threads/2;stride;stride/=2) {
            if (t<stride) tmp[t]+=tmp[t+stride];
            __syncthreads();
        }
        if (!pass) mean=tmp[0]/width;
        else inv=rsqrtf(tmp[0]/width+1.e-5f);
        __syncthreads();
    }
    for (int i=t;i<width;i+=threads) y[i]=(x[i]-mean)*inv*gamma[i]+beta[i];
}
__global__ void qkv_bias(float* x,const float* q,const float* k,const float* v) {
    x+=blockIdx.x*6144;
    for (int i=threadIdx.x;i<2048;i+=threads) {
        x[i]+=q[i];
        x[2048+i]+=k[i];
        x[4096+i]+=v[i];
    }
}
__global__ void causal_pool(const float* qkv,float* out,int frames) {
    // One warp per head. Average each group of eight value dimensions,
    // then reduce the eight heads to the same 32 latent channels.
    __shared__ float pooled[8][32];
    int head=threadIdx.x/32,c=threadIdx.x%32;
    int pos=blockIdx.x%frames;
    auto base=qkv+blockIdx.x*6144+head*256;
    float query[8];
    for (int i=0;i<8;++i) query[i]=base[c*8+i];
    float m=-INFINITY,sum=0,value=0;
    for (int i=0;i<=pos;++i) {
        auto key=base+(i-pos)*6144+2048+c*8;
        float dot=0,v=0;
        for (int j=0;j<8;++j) {
            dot=fmaf(query[j],key[j],dot);
            v+=key[2048+j];
        }
        for (int d=16;d;d/=2) dot+=__shfl_xor_sync(0xffffffff,dot,d);
        float score=dot/16.f,next=fmaxf(score,m);
        float p=expf(score-next),old=expf(m-next);
        value=old*value+p*v;
        sum=old*sum+p;
        m=next;
    }
    pooled[head][c]=value/sum;
    __syncthreads();
    if (!head) {
        float y=0;
        for (int i=0;i<8;++i) y+=pooled[i][c];
        out[blockIdx.x*32+c]=y/64.f;
    }
}
__global__ void geglu(float* x,const float* y,int count) {
    int i=blockIdx.x*threads+threadIdx.x;
    if (i<count) {
        float v=x[i];
        x[i]=.5f*v*(1.f+tanhf(.7978845608f*(v+.044715f*v*v*v)))*y[i];
    }
}
} // namespace

std::vector<float> encode_audio(const Checkpoint& ck,std::span<const float> pcm) {
    if (pcm.size()%2 || pcm.empty() || pcm.size()>2ull*4096*800)
        throw std::invalid_argument("expected stereo audio");
    int samples=int(pcm.size()/2),frames=(samples+799)/800,n=frames*800;
    Audio model(ck,true,frames);
    auto& s=model.stream;
    std::size_t capacity=std::size_t(n)*2*64;
    Buffer<float> x(capacity),a(capacity),b(capacity);
    check_cuda(cudaMemsetAsync(a.data(),0,2*n*4,s),"pad audio");
    check_cuda(cudaMemcpy2DAsync(a.data(),n*4,pcm.data(),samples*4,samples*4,2,cudaMemcpyHostToDevice,s),
               "audio condition");
    model.conv("encoder.block.0",a.data(),x.data(),n,1,64,7);
    int width=64;
    auto activation=[&](const std::string& key,const float* src,float* dst) {
        int count=2*n*width;
        snake<<<grid(count),threads,0,s>>>(src,dst,model.get(key+".alpha",{1,width,1}),width,count);
    };
    constexpr int rates[]={2,4,4,5,5};
    for (int i=0;i<5;++i) {
        std::string base="encoder.block."+std::to_string(i+1)+".block.";
        for (int j=0,d=1;j<3;++j,d*=3) {
            std::string res=base+std::to_string(j)+".block.";
            activation(res+"0",x.data(),a.data());
            model.conv(res+"1",a.data(),b.data(),n,width,width,7,d);
            activation(res+"2",b.data(),a.data());
            model.conv(res+"3",a.data(),b.data(),n,width,width,1,1,x.data());
            std::swap(x,b);
        }
        activation(base+"3",x.data(),a.data());
        int rate=rates[i];
        model.conv(base+"4",a.data(),x.data(),n,width,width*2,2*rate,1,nullptr,false,true,rate,(rate+1)/2);
        width*=2;
        n/=rate;
    }
    activation("encoder.block.6",x.data(),a.data());
    model.conv("encoder.block.7",a.data(),x.data(),n,width,width,3);
    auto norm=[&](std::string name,const float* src,float* dst,int dim) {
        std::string key="pre_block."+name;
        layer_norm<<<2*n,threads,0,s>>>(src,dst,model.get(key+".weight",{dim}),model.get(key+".bias",{dim}),dim);
    };
    auto linear=[&](std::string name,const float* src,float* dst,int in,int out,const float* skip=nullptr) {
        std::string key="pre_block."+name;
        const float* w=model.get(key+".weight",{out,in});
        blas(cublasSgemm(model.mm.handle,CUBLAS_OP_T,CUBLAS_OP_N,out,2*n,in,&one,w,in,src,in,&zero,dst,out),
             "audio projection");
        if (name!="attn.qkv") add<<<grid(2*n*out),threads,0,s>>>(dst,model.get(key+".bias",{out}),skip,out,2*n*out);
    };
    norm("norm1",x.data(),a.data(),2048);
    linear("attn.qkv",a.data(),b.data(),2048,6144);
    qkv_bias<<<2*n,threads,0,s>>>(b.data(),model.get("pre_block.attn.q_bias",{2048}),
        model.get("pre_block.attn.zero_k_bias",{2048}),model.get("pre_block.attn.v_bias",{2048}));
    causal_pool<<<2*n,threads,0,s>>>(b.data(),a.data(),n);
    linear("attn.proj",a.data(),b.data(),32,32);
    norm("norm3",x.data(),a.data(),2048);
    linear("proj",a.data(),x.data(),2048,32,b.data());
    norm("norm2",x.data(),a.data(),32);
    norm("mlp.norm",a.data(),b.data(),32);
    linear("mlp.w0",b.data(),a.data(),32,64);
    float* gate=b.data()+2*n*32;
    linear("mlp.w1",b.data(),gate,32,64);
    geglu<<<grid(2*n*64),threads,0,s>>>(a.data(),gate,2*n*64);
    linear("mlp.w2",a.data(),b.data(),64,32,x.data());
    model.conv("mean_proj",b.data(),x.data(),n,32,32,1,1,nullptr,true);
    std::vector<float> result(2*n*32);
    check_cuda(cudaMemcpyAsync(result.data(),x.data(),result.size()*4,cudaMemcpyDeviceToHost,s),"audio features");
    s.sync();
    return result;
}

} // namespace undercrank
