#include "block.cuh"
#include "video_ffn.cuh"
#include "video_rgb.hpp"
#include "attention.cuh"
#include "stats.hpp"
#include <undercrank/video.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

namespace undercrank {
namespace {
using namespace detail;
constexpr int width=2048, group=512, threads=256;
// Row IDs and per-frame kernels fit in int. Full-clip feature offsets
// (especially the three interleaved QKV projections) require 64 bits.
static_assert(sizeof(std::size_t)>=8);
struct CrispGrid {
    int area,tokens,rows;
    explicit CrispGrid(VideoGrid grid) {
        auto [t,h,w]=grid;
        if (t<2 || t>1024 || h<1 || w<1 || h>512 || w>512 || h*w>8192)
            throw std::invalid_argument("CrispVAE latent grid "+std::to_string(t)+"x"+
                std::to_string(h)+"x"+std::to_string(w)+
                " requires T=2..1024, H and W=1..512, H*W<=8192 (output up to 2097152 pixels per frame)");
        area=h*w;
        tokens=t*area;
        rows=tokens+5*((t+4)/5);
    }
};
__host__ __device__ constexpr std::size_t features(int rows) {
    return std::size_t(rows)*width;
}
using Device=Buffer<BF>;
using Shape=std::vector<std::size_t>;
int blocks(int count) {return (count+threads-1)/threads;}
void copy(BF* dst,const BF* src,std::size_t count,cudaStream_t stream) {
    check_cuda(cudaMemcpyAsync(dst,src,count*sizeof(BF),cudaMemcpyDeviceToDevice,stream),"CrispVAE copy");
}

__device__ float sum(float a) {
    __shared__ float temp[8];
    for (int d=16;d;d/=2) a+=__shfl_xor_sync(0xffffffff,a,d);
    if (threadIdx.x%32==0) temp[threadIdx.x/32]=a;
    __syncthreads();
    a=threadIdx.x%32<blockDim.x/32 ? temp[threadIdx.x%32] : 0;
    __syncthreads();
    for (int d=16;d;d/=2) a+=__shfl_xor_sync(0xffffffff,a,d);
    return a;
}
__device__ BF silu(BF a) {return BF(float(a)/(1+expf(-float(a))));}

__global__ void normalize_tokens(const BF* x,BF* y,const BF* gamma,const BF* beta) {
    x+=blockIdx.x*width;
    y+=blockIdx.x*width;
    float u=0,v=0;
    if (beta) {
        for (int j=threadIdx.x;j<width;j+=threads) u+=float(x[j]);
        u=sum(u)/width;
    }
    for (int j=threadIdx.x;j<width;j+=threads) {
        float a=float(x[j])-u;
        v=fmaf(a,a,v);
    }
    float inv=rsqrtf(sum(v)/width+1.e-5f);
    for (int j=threadIdx.x;j<width;j+=threads)
        y[j]=BF((float(x[j])-u)*inv*float(gamma[j])+(beta?float(beta[j]):0.f));
}
__global__ void add(BF* x,const BF* y,int n,const BF* scale=nullptr) {
    int i=blockIdx.x*threads+threadIdx.x;
    if (i<n) x[i]+=scale ? y[i]*scale[i%width] : y[i];
}
__global__ void gated(BF* wide,BF* y,int n) {
    int i=blockIdx.x*threads+threadIdx.x;
    if (i<n) {
        int j=i+i/8192*8192;
        y[i]=silu(wide[j])*wide[j+8192];
    }
}
__global__ void prepare_heads(BF* x,int base,int tokens,int h,int w,int shift) {
    int row=base+blockIdx.x/64;
    int j=threadIdx.x;
    auto p=x+(blockIdx.x/2)*192+(blockIdx.x%2)*64;
    float a=float(p[j]);
    __shared__ BF z[64];
    z[j]=BF(a*rsqrtf(sum(a*a)/64+1.e-5f));
    __syncthreads();
    BF b=z[j];
    if (row<tokens && j<48) {
        int axis=(j%24)/8;
        int coord=axis==0 ? row/(h*w) : axis==1 ? row/w%h : row%w;
        int extent=axis==0 ? 5 : 16;
        int offset=shift*(axis==0?2:8);
        float pos=((coord+offset)%extent+.5f)/extent*2-1;
        float theta=6.28318530718f*pos*(1.f/powf(100.f,(j%8)*.125f));
        b=b*BF(cosf(theta))+(j<24 ? -z[j+24] : z[j-24])*BF(sinf(theta));
    }
    p[j]=b;
}
__global__ void select_rows(const BF* x,BF* y,const int* order,int n) {
    int i=blockIdx.x;
    for (int j=threadIdx.x;j<width;j+=threads) {
        auto from=std::size_t(order[i])*3*width+j/64*192+j%64;
        for (int p=0;p<3;++p) y[(p*n+i)*width+j]=x[from+p*64];
    }
}
__global__ void store_rows(const BF* x,BF* y,const int* order) {
    int i=blockIdx.x;
    for (int j=threadIdx.x;j<width;j+=threads)
        y[features(order[i])+j]=x[i*width+j];
}
struct Window {int begin,queries,keys;};
struct Layout {
    std::vector<Window> windows;
    std::vector<int> ids;
    Buffer<int> device;
    int longest=0;
    void prepare(VideoGrid g,int parity,cudaStream_t stream) {
        auto [t,h,w]=g;
        int area=h*w,globals=t*area;
        auto finish=[&](int start,int count) {
            int length=int(ids.size())-start;
            longest=std::max(longest,length);
            windows.push_back({start,count,length});
        };
        for (int f=-2*parity;f<t;f+=5) {
            int lo=std::max(0,f),hi=std::min(f+5,t);
            for (int y=-8*parity;y<h;y+=16) for (int x=-8*parity;x<w;x+=16) {
                int start=int(ids.size());
                for (int a=lo;a<hi;++a)
                    for (int b=std::max(0,y);b<std::min(h,y+16);++b)
                        for (int c=std::max(0,x);c<std::min(w,x+16);++c)
                            ids.push_back((a*h+b)*w+c);
                int count=int(ids.size())-start;
                for (int i=lo/5*5;i<=(hi-1)/5*5+4;++i) ids.push_back(globals+i);
                finish(start,count);
            }
        }
        for (int f=0;f<t;f+=5) {
            int start=int(ids.size());
            for (int i=0;i<5;++i) ids.push_back(globals+f+i);
            for (int i=f*area;i<std::min(f+5,t)*area;++i) ids.push_back(i);
            finish(start,5);
        }
        device=Buffer<int>(ids.size());
        check_cuda(cudaMemcpyAsync(device.data(),ids.data(),device.bytes(),cudaMemcpyHostToDevice,stream),"Crisp window indices");
    }
};

// Four learned pooling queries select temporally relevant features per pixel.
__global__ void logits(const BF* keys,const BF* query,float* scores) {
    int i=blockIdx.x,d=threadIdx.x;
    float x=float(keys[std::size_t(i)*64+d]*query[(i%4)*64+d]);
    float value=sum(x);
    if (!d) scores[i]=float(BF(value))*.125f;
}
__global__ void temporal_pool(const BF* x,BF* y,const float* scores,int area,int frames) {
    int pixel=blockIdx.x,head=blockIdx.y;
    int c=head*512+threadIdx.x;
    float peak=-INFINITY,total=0,mu=0,sq=0,pool=0;
    for (int t=0;t<frames;++t) peak=fmaxf(peak,scores[(t*area+pixel)*4+head]);
    for (int t=0;t<frames;++t) {
        int idx=t*area+pixel;
        float a=float(x[features(idx)+c]);
        float weight=expf(scores[idx*4+head]-peak);
        mu+=a;sq+=a*a;pool+=a*weight;total+=weight;
    }
    mu/=frames;
    y+=pixel*3*width+c;
    y[0]=BF(mu);
    y[width]=BF(sqrtf(fmaxf(0,sq/frames-mu*mu)+1.e-6f));
    y[2*width]=BF(pool/total);
}
__global__ void concat(const BF* x,const BF* pooled,BF* output,int start,int area) {
    int i=blockIdx.x;
    for (int c=threadIdx.x;c<2560;c+=threads)
        output[i*2560+c]=c<width ? x[i*width+c] : pooled[((start+i)%area)*512+c-width];
}
__global__ void modulate(BF* gate,const BF* pooled,int start,int area) {
    int row=blockIdx.x;
    for (int c=threadIdx.x;c<512;c+=threads) {
        auto& a=gate[row*512+c];
        a=BF(1.f/(1.f+expf(-float(a))))*pooled[((start+row)%area)*512+c];
    }
}

__global__ void patches(const BF* x,BF* cols,int h,int w,int channels,int dilation) {
    int i=blockIdx.x*threads+threadIdx.x;
    if (i>=h*w*9*channels) return;
    int p=i/(9*channels);
    int r=p/w+(i/3%3-1)*dilation,c=p%w+(i%3-1)*dilation;
    cols[i]=(r<0 || c<0 || r>=h || c>=w) ? BF(0.f) : x[(r*w+c)*channels+i/9%channels];
}
__global__ void group_residual(BF* x,const BF* y,const BF* gamma,const BF* beta,int size,int channels,int groups) {
    int per=channels/groups,base=blockIdx.x*per;
    float u=0,v=0;
    for (int i=threadIdx.x;i<size*per;i+=threads)
        u+=float(y[(i/per)*channels+base+i%per]);
    u=sum(u)/(size*per);
    for (int i=threadIdx.x;i<size*per;i+=threads) {
        float a=float(y[(i/per)*channels+base+i%per])-u;
        v=fmaf(a,a,v);
    }
    float inv=rsqrtf(sum(v)/(size*per)+1.e-5f);
    for (int i=threadIdx.x;i<size*per;i+=threads) {
        int c=base+i%per,j=i/per*channels+c;
        x[j]+=silu(BF((float(y[j])-u)*inv*float(gamma[c])+float(beta[c])));
    }
}
__global__ void frame_patch(const BF* in,BF* pixels,int f,int w,int size,int channels,int count) {
    int i=blockIdx.x*threads+threadIdx.x;
    if (i>=count) return;
    int p=i/channels,c=i%channels;
    int y=p/(w*size),x=p%(w*size);
    int patch=(y/size)*w+x/size;
    pixels[i]=in[(((patch*channels+c)*4+f)*size+y%size)*size+x%size];
}
__global__ void rgb_down(const BF* rgb,BF* dst,int w,int stride,int total) {
    int i=blockIdx.x*threads+threadIdx.x;
    if (i>=total) return;
    int y=i/3/w,x=i/3%w,c=i%3;
    float s=0;
    for (int j=0;j<stride;++j) for (int k=0;k<stride;++k)
        s+=float(rgb[((y*stride+j)*w*stride+x*stride+k)*3+c]);
    dst[i]=BF(s/(stride*stride));
}
__global__ void shuffle_add(const BF* sub,BF* x,int w,int channels,int total) {
    int i=blockIdx.x*threads+threadIdx.x;
    if (i>=total) return;
    int p=i/channels,y=p/w,c=p%w;
    x[i]+=sub[(((y/2)*(w/2)+c/2)*channels+i%channels)*4+(y%2)*2+c%2];
}
__global__ void history(const BF* a,const BF* b,const BF* c,BF* mix,int channels,int size) {
    int i=blockIdx.x*threads+threadIdx.x;
    if (i>=size) return;
    int target=(i/channels)*3*channels+i%channels;
    mix[target]=a[i];
    mix[target+channels]=b[i];
    mix[target+2*channels]=c[i];
}
__global__ void depthwise(const BF* x,BF* y,const BF* weight,const BF* bias,int h,int w) {
    int i=blockIdx.x*threads+threadIdx.x;
    if (i>=h*w*16) return;
    int c=i%16,p=i/16;
    float s=float(bias[c]);
    for (int j=0;j<9;++j) {
        int r=p/w+j/3-1,k=p%w+j%3-1;
        if (r>=0 && k>=0 && r<h && k<w)
            s=fmaf(float(x[(r*w+k)*16+c]),float(weight[c*9+j]),s);
    }
    y[i]=BF(s);
}
__global__ void depth_time(const BF* a,const BF* b,const BF* c,BF* dst,const BF* weight,int n) {
    int i=blockIdx.x*threads+threadIdx.x;
    if (i>=n) return;
    int d=i%16;
    BF t=c[i]*weight[32+d];
    t=BF(fmaf(float(b[i]),float(weight[16+d]),float(t)));
    dst[i]=BF(fmaf(float(a[i]),float(weight[d]),float(t)));
}
__global__ void nonlinear(BF* x,int n) {
    int i=blockIdx.x*threads+threadIdx.x;
    if (i<n) x[i]=silu(x[i]);
}
__global__ void finish_rgb(const BF* rgb,const BF* detail,float* result,int n) {
    int i=blockIdx.x*threads+threadIdx.x;
    if (i>=n) return;
    constexpr float mean[]={.485f,.456f,.406f},deviation[]={.229f,.224f,.225f};
    BF v=(rgb[i]+detail[i])*BF(deviation[i%3])+BF(mean[i%3]);
    result[i]=isfinite(float(v)) ? fminf(1.f,fmaxf(0.f,float(v))) : NAN;
}

struct Decoder {
    const Checkpoint& file;
    Stream s;
    Matmul mm{s};
    std::map<std::string,Device> params;
    int t,h,w,area,tokens,n;
    static constexpr int batch=6144;
    int tile;
    Device x,tmp,wide,work,anchor;
    std::unique_ptr<VideoFFN> ffn;
    Decoder(const Checkpoint& weights,VideoGrid g,CrispGrid shape,bool fp8)
        : file(weights),t(g.frames),h(g.height),w(g.width),area(shape.area),tokens(shape.tokens),
          n(shape.rows),tile(std::min(n,batch)),x(features(n)),tmp((fp8?VideoFFN::padded(tile):tile)*width),
          wide((fp8?VideoFFN::padded(tile):tile)*16384),work(tile*8192),anchor(area*group) {
        if (fp8) ffn=std::make_unique<VideoFFN>(tile);
    }
    const BF* get(const std::string& name,Shape shape,BF* staging=nullptr) {
        auto it=params.find(name);
        if (it!=params.end()) return it->second.data();
        const auto& value=file.at(name);
        if (value.shape!=shape || (value.dtype!="BF16" && value.dtype!="F32"))
            throw std::invalid_argument("unsupported CrispVAE tensor: "+name);
        auto size=value.data.size()/(value.dtype=="F32"?4:2);
        auto ptr=staging ? staging : params.try_emplace(name,size).first->second.data();
        if (value.dtype=="BF16")
            check_cuda(cudaMemcpyAsync(ptr,value.data.data(),size*2,cudaMemcpyHostToDevice,s),"CrispVAE upload");
        else {
            auto values=as_float(value);
            std::vector<BF> host(values.begin(),values.end());
            check_cuda(cudaMemcpyAsync(ptr,host.data(),size*2,cudaMemcpyHostToDevice,s),"CrispVAE cast");
            s.sync();
        }
        return ptr;
    }
    void linear(std::string key,const BF* src,BF* dst,int rows,int in,int out,int k=0,bool bias=true) {
        Shape shape{std::size_t(out),std::size_t(in)};
        if (k) shape.insert(shape.end(),2,std::size_t(k));
        auto weight=get(key+".weight",shape);
        int cols=k ? in*k*k : in;
        if (bias) {
            auto b=get(key+".bias",{std::size_t(out)});
            biased_bf16(mm,weight,b,src,dst,rows,cols,out);
        } else {
            float one=1,zero=0;
            blas(cublasGemmEx(mm.handle,CUBLAS_OP_T,CUBLAS_OP_N,out,rows,cols,&one,weight,CUDA_R_16BF,cols,
                 src,CUDA_R_16BF,cols,&zero,dst,CUDA_R_16BF,out,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT),"CrispVAE GEMM");
        }
    }
    void group_update(const std::string& key,BF* dst,const BF* values,int size,int ch,int groups) {
        auto g=get(key+".weight",{std::size_t(ch)});
        auto b=get(key+".bias",{std::size_t(ch)});
        group_residual<<<groups,threads,0,s>>>(dst,values,g,b,size,ch,groups);
    }
    void initialize(std::span<const float> z,const detail::Standardization& stats) {
        std::vector<BF> latent(z.size());
        for (std::size_t i=0;i<latent.size();++i)
            latent[i]=BF(z[i])*BF(stats.stdev[i%24])+BF(stats.mean[i%24]);
        Device original(z.size()),input(z.size());
        check_cuda(cudaMemcpyAsync(original.data(),latent.data(),original.bytes(),cudaMemcpyHostToDevice,s),"CrispVAE input");
        linear("post_quant_conv",original.data(),input.data(),tokens,24,24);
        linear("x_embedder",input.data(),x.data(),tokens,24,width);
        auto reg=get("register_tokens",{1,4,width});
        for (int i=tokens;i<n;i+=5) {
            copy(x.data()+features(i),reg,4*width,s);
            check_cuda(cudaMemsetAsync(x.data()+features(i+4),0,width*2,s),"global padding");
        }
        Device keys(std::size_t(tokens)*256),pooled(area*3*width),expanded(area*9*group),value(area*group);
        Buffer<float> scores(tokens*4);
        linear("anchor.k_proj",x.data(),keys.data(),tokens,width,256,0,false);
        logits<<<tokens*4,64,0,s>>>(keys.data(),get("anchor.query",{4,64}),scores.data());
        temporal_pool<<<dim3(area,4),512,0,s>>>(x.data(),pooled.data(),scores.data(),area,t);
        linear("anchor.proj",pooled.data(),anchor.data(),area,3*width,group);
        for (int i=0;i<3;++i) {
            patches<<<blocks(area*9*group),threads,0,s>>>(anchor.data(),expanded.data(),h,w,group,1);
            linear("anchor.convs."+std::to_string(i),expanded.data(),value.data(),area,group,group,3);
            group_update("anchor.norms."+std::to_string(i),anchor.data(),value.data(),area,group,32);
        }
        s.sync();
    }
    void inject(int id) {
        for (int start=0;start<tokens;start+=tile) {
            auto rows=std::min(tile,tokens-start);
            auto dst=x.data()+features(start);
            concat<<<rows,threads,0,s>>>(dst,anchor.data(),work.data(),start,area);
            linear("tap_gate."+std::to_string(id),work.data(),wide.data(),rows,2560,512);
            modulate<<<rows,threads,0,s>>>(wide.data(),anchor.data(),start,area);
            linear("tap_up."+std::to_string(id),wide.data(),tmp.data(),rows,512,width);
            add<<<blocks(rows*width),threads,0,s>>>(dst,tmp.data(),rows*width);
        }
    }
    void backbone() {
        Layout table[2];
        for (int i=0;i<2;++i) table[i].prepare({t,h,w},i,s);
        int longest=std::max(table[0].longest,table[1].longest);
        Device qkv(3*features(n)),out(features(n)),region(longest*3*width),response(longest*width);
        for (int i=0;i<24;++i) {
            if (i==20) inject(0);
            auto& windows=table[i%2];
            std::string name="blocks."+std::to_string(i)+".";
            auto gamma=get(name+"norm1.weight",{width});
            for (int start=0;start<n;start+=tile) {
                int rows=std::min(tile,n-start);
                auto dst=qkv.data()+3*features(start);
                normalize_tokens<<<rows,threads,0,s>>>(x.data()+features(start),tmp.data(),gamma,nullptr);
                linear(name+"attn.to_qkv",tmp.data(),dst,rows,width,3*width);
                prepare_heads<<<rows*64,64,0,s>>>(dst,start,tokens,h,w,i%2);
            }
            for (auto [start,count,length]:windows.windows) {
                auto ids=windows.device.data()+start;
                select_rows<<<length,threads,0,s>>>(qkv.data(),region.data(),ids,length);
                decoder_attention(region.data(),response.data(),length,s,count);
                store_rows<<<count,threads,0,s>>>(response.data(),out.data(),ids);
            }
            auto first=get(name+"scale1",{width}),second=get(name+"scale2",{width});
            auto mid=get(name+"norm2.weight",{width});
            for (int start=0;start<n;start+=tile) {
                int rows=std::min(tile,n-start);
                auto dst=x.data()+features(start);
                linear(name+"attn.to_out",out.data()+features(start),tmp.data(),rows,width,width);
                add<<<blocks(rows*width),threads,0,s>>>(dst,tmp.data(),rows*width,first);
                normalize_tokens<<<rows,threads,0,s>>>(dst,tmp.data(),mid,nullptr);
                if (ffn) {
                    auto load=[&](const std::string& key,BF* dst,int in,int out) {
                        get(key+".weight",{std::size_t(out),std::size_t(in)},dst);
                    };
                    auto up=name+"ff.w1",down=name+"ff.w2";
                    ffn->run(mm,up,down,load,get(up+".bias",{16384}),get(down+".bias",{width}),
                             tmp.data(),wide.data(),work.data(),tmp.data(),rows,true);
                } else {
                    linear(name+"ff.w1",tmp.data(),wide.data(),rows,width,16384);
                    gated<<<blocks(rows*8192),threads,0,s>>>(wide.data(),work.data(),rows*8192);
                    linear(name+"ff.w2",work.data(),tmp.data(),rows,8192,width);
                }
                add<<<blocks(rows*width),threads,0,s>>>(dst,tmp.data(),rows*width,second);
            }
            check_cuda(cudaGetLastError(),"window transformer");
        }
        inject(1);
        s.sync();
    }
    std::vector<float> frames() {
        const int full=area*256;
        std::vector<float> result(std::size_t(decoded_frames(t))*full*3);
        Device base(area*3072),latent(area*3072),rgb(full*3),small(full*3),feat(full*16),
               mid(full*32),expanded(full*144),next(full*16);
        Buffer<float> pixels(full*3);
        std::array<Device,7> past;
        auto gamma=get("norm_out.weight",{width}),beta=get("norm_out.bias",{width});
        int frame=0;
        for (int f=0;f<t;++f) {
            for (int start=0;start<area;start+=tile) {
                int rows=std::min(tile,area-start);
                normalize_tokens<<<rows,threads,0,s>>>(x.data()+features(f*area+start),tmp.data(),gamma,beta);
                linear("proj_out",tmp.data(),base.data()+start*3072,rows,width,3072);
                linear("detail.detail_in",tmp.data(),latent.data()+start*3072,rows,width,3072);
            }
            for (int j=f%5==0?3:0;j<4;++j,++frame) {
                frame_patch<<<blocks(full*3),threads,0,s>>>(base.data(),rgb.data(),j,w,16,3,full*3);
                frame_patch<<<blocks(area*16*48),threads,0,s>>>(latent.data(),feat.data(),j,w,4,48,area*16*48);
                int level=0;
                for (int scale:{4,2,1}) {
                    int ch=scale==4?48:scale==2?24:16;
                    int height=h*16/scale,cols=w*16/scale,rows=height*cols;
                    int elems=rows*ch;
                    std::string tag=scale==4?"q":scale==2?"h":"f";
                    if (scale!=4) linear("detail.up_"+tag,feat.data(),mid.data(),rows/4,scale==2?48:24,4*ch,1);
                    rgb_down<<<blocks(rows*3),threads,0,s>>>(rgb.data(),small.data(),cols,scale,rows*3);
                    linear("detail.rgb_"+tag+"_proj",small.data(),next.data(),rows,3,ch,1);
                    if (scale==4) add<<<blocks(elems),threads,0,s>>>(feat.data(),next.data(),elems);
                    else {
                        shuffle_add<<<blocks(elems),threads,0,s>>>(mid.data(),next.data(),cols,ch,elems);
                        std::swap(next,feat);
                    }
                    for (int i=0;i<scale;++i,++level) {
                        std::string key="detail."+tag+"_blocks."+std::to_string(i)+".";
                        auto& ring=past[level];
                        if (!ring.size()) ring=Device(3*elems);
                        auto entry=[&](int ago){return ring.data()+(std::max(0,frame-ago)%3)*elems;};
                        if (scale>1) {
                            int rate=scale==4 && i>=2 ? 1<<(i-1) : 1;
                            patches<<<blocks(elems*9),threads,0,s>>>(feat.data(),expanded.data(),height,cols,ch,rate);
                            linear(key+"conv",expanded.data(),entry(0),rows,ch,ch,3);
                            history<<<blocks(elems),threads,0,s>>>(entry(2),entry(1),entry(0),expanded.data(),ch,elems);
                            linear(key+"tconv.mix",expanded.data(),mid.data(),rows,ch*3,ch,1);
                            group_update(key+"norm",feat.data(),mid.data(),rows,ch,ch/3);
                        } else {
                            auto dw=get(key+"dw.weight",{16,1,3,3}),b=get(key+"dw.bias",{16});
                            depthwise<<<blocks(elems),threads,0,s>>>(feat.data(),entry(0),dw,b,height,cols);
                            auto tw=get(key+"tdw.w",{3,16,1,1});
                            depth_time<<<blocks(elems),threads,0,s>>>(entry(2),entry(1),entry(0),next.data(),tw,elems);
                            linear(key+"pw1",next.data(),mid.data(),rows,16,32,1);
                            nonlinear<<<blocks(elems*2),threads,0,s>>>(mid.data(),elems*2);
                            linear(key+"pw2",mid.data(),next.data(),rows,32,16,1);
                            add<<<blocks(elems),threads,0,s>>>(feat.data(),next.data(),elems);
                        }
                    }
                }
                patches<<<blocks(full*144),threads,0,s>>>(feat.data(),expanded.data(),h*16,w*16,16,1);
                linear("detail.out_conv",expanded.data(),next.data(),full,16,3,3);
                finish_rgb<<<blocks(full*3),threads,0,s>>>(rgb.data(),next.data(),pixels.data(),full*3);
                check_cuda(cudaGetLastError(),"detail head");
                check_cuda(cudaMemcpyAsync(result.data()+std::size_t(frame)*full*3,pixels.data(),pixels.bytes(),
                                            cudaMemcpyDeviceToHost,s),"CrispVAE frame output");
            }
        }
        s.sync();
        return result;
    }
};
} // namespace

std::size_t detail::crisp_backbone_bytes(VideoGrid g) {
    return 5*features(CrispGrid(g).rows)*sizeof(BF); // x, QKV, out
}

// The file bounds resident BF16 parameters. Window attention and the
// full-resolution detail pass have disjoint temporary lifetimes.
std::size_t detail::crisp_decode_bytes(const std::filesystem::path& path,VideoGrid g) {
    const CrispGrid shape(g);
    const std::size_t area=shape.area,n=shape.rows;
    const auto tile=std::min<std::size_t>(n,Decoder::batch);
    const auto live=n*width+tile*(width+16384+8192)+area*group;
    const auto windows=4*width*(n+5*area+10);
    const auto frames=area*(2*3072+256*(3+3+16+32+144+16+6+3*(4*3+2*6+16)));
    return std::filesystem::file_size(path)+(live+std::max(windows,frames))*sizeof(BF);
}

std::vector<float> decode_crisp(const std::filesystem::path& path,const std::filesystem::path& directory,
                                VideoGrid g,std::span<const float> latent,bool fp8_ffn) {
    const CrispGrid shape(g);
    const auto expected=std::size_t(shape.tokens)*24;
    if (latent.size()!=expected)
        throw std::invalid_argument("CrispVAE expected "+std::to_string(expected)+
                                    " latent values, got "+std::to_string(latent.size()));
    Checkpoint ck(path);
    for (auto [key,value]:std::array<std::pair<const char*,const char*>,7>{{
        {"tela.arch","h3_perceiver_fast_vae"},{"tela.num_layers","24"},{"tela.tap_at","20"},
        {"tela.q_dil","1,1,2,4"},{"tela.f_depth","1"},{"tela.use_detail","1"},{"tela.use_anchor","1"}}})
        if (!ck.metadata().contains(key) || ck.metadata().at(key)!=value)
            throw std::invalid_argument(std::string("unsupported CrispVAE metadata: ")+key);
    Decoder decoder(ck,g,shape,fp8_ffn);
    decoder.initialize(latent,detail::Standardization(directory,24));
    decoder.backbone();
    return decoder.frames();
}
} // namespace undercrank
