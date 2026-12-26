#include <undercrank/denoise.hpp>
#include <undercrank/schedule.hpp>
#include "resident.cuh"
#include "step_inputs.cuh"
#include "graph.cuh"
#include "allocate.hpp"
#include "routing.hpp"
#include <algorithm>
#include <array>
#include <cmath>

namespace undercrank {
namespace {
using namespace detail;
constexpr int threads=256;
constexpr std::size_t tile=1024;
constexpr float one=1,zero=0;
void require(bool ok, const char* why) {
    if (!ok) throw std::invalid_argument(why);
}
void validate_layout(const PackedLayout& p) {
    require(p.positions.size()<=1000000 && p.text_rows>0 && p.tags.size()==p.positions.size() &&
        p.fixed_video>=0 && p.fixed_audio>=0 && p.video.size()>std::size_t(p.fixed_video) &&
        p.audio.size()>std::size_t(p.fixed_audio) &&
        p.video.size()+p.audio.size()+p.text_rows==p.positions.size(),"bad row counts");
    std::vector<bool> used(p.rows());
    for (int i=0;i<p.rows();++i) {
        auto r=p.positions[i];
        require(std::isfinite(r.t) && std::isfinite(r.h) && std::isfinite(r.w),"nonfinite rotary input");
        if (i<p.text_rows) {
            require(p.tags[i]==0 || p.tags[i]==1,"bad text tag");
            used[i]=true;
        }
    }
    auto check=[&](const auto& ids,int tag) {
        int last=-1;
        for (int i:ids) {
            require(i>last && i<p.rows() && !used[i] && p.tags[i]==tag,"bad packed indices");
            used[i]=true;
            last=i;
        }
    };
    check(p.video,0);
    check(p.audio,2);
}

template<typename T> void send(Buffer<T>& dst,std::span<const T> src,cudaStream_t s) {
    require(src.size()<=dst.size(),"upload exceeds buffer");
    check_cuda(cudaMemcpyAsync(dst.data(),src.data(),src.size_bytes(),cudaMemcpyHostToDevice,s),"upload");
}
template<typename T> Buffer<T> upload(std::span<const T> src,cudaStream_t s) {
    Buffer<T> result(src.size());
    send(result,src,s);
    return result;
}
Buffer<float> fp(const Checkpoint& ck,const std::string& key,cudaStream_t s) {
    auto host=as_float(ck.at(key));
    auto result=upload<float>(host,s);
    check_cuda(cudaStreamSynchronize(s),"float weight staging");
    return result;
}
Buffer<BF> bf(const Checkpoint& ck,const std::string& key,cudaStream_t s) {
    const auto& t=ck.at(key);
    require(t.dtype=="BF16","expected BF16 weight");
    Buffer<BF> result(t.data.size()/2);
    check_cuda(cudaMemcpyAsync(result.data(),t.data.data(),result.bytes(),cudaMemcpyHostToDevice,s),"BF16 weight");
    return result;
}
template<typename T> std::vector<float> read(const T* src,std::size_t n,cudaStream_t s) {
    std::vector<T> host(n);
    check_cuda(cudaMemcpyAsync(host.data(),src,n*sizeof(T),cudaMemcpyDeviceToHost,s),"trace download");
    check_cuda(cudaStreamSynchronize(s),"trace completion");
    return std::vector<float>(host.begin(),host.end());
}

__global__ void scatter(const float* src,const float* bias,BF* x,const int* idx) {
    int i=blockIdx.x;
    std::size_t row = idx ? idx[i] : i;
    for (int c=threadIdx.x;c<D;c+=threads)
        x[row*D+c]=BF(src[std::size_t(i)*D+c]+bias[c]);
}
__global__ void expand(const BF* x,float* dst) {
    const auto row=std::size_t(blockIdx.x)*D;
    for (int c=threadIdx.x;c<D;c+=threads) dst[row+c]=float(x[row+c]);
}
__global__ void select_rows(const float* src,const int* ids,float* dst,int width) {
    const int row=blockIdx.x;
    dst[row*width+threadIdx.x]=src[ids[row]*width+threadIdx.x];
}

// Original H3 keeps the time MLP in FP32 up to and including the second SiLU.
// The BF16 projections are independent of the evolving latents. Batch the
// schedule so the 50 large AdaLN weights cross the bus only once per request.
template<typename T>
__global__ void time_silu(const float* x,T* y,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) y[i]=T(x[i]/(1.f+expf(-x[i])));
}

struct FullTime {
    std::vector<std::size_t> offsets;
    Buffer<BF> blocks,final;
    std::size_t stride=0;

    void prepare(const Checkpoint& ck,Matmul& mm,const PackedLayout& layout,
                 std::span<const Step> video,std::span<const Step> audio,float condition) {
        constexpr int width=D/2;
        auto s=mm.stream;
        std::vector<float> features;
        for (std::size_t i=0;i<video.size();++i) {
            offsets.push_back(features.size()/256);
            auto levels=step_levels(layout,video[i].time(),audio[i].time(),condition);
            for (float t : levels) {
                const auto start=features.size();
                features.resize(start+256);
                for (int j=0;j<128;++j) {
                    float phase=t*std::exp(-std::log(10000.f)*j/128.f);
                    features[start+j]=std::cos(phase);
                    features[start+128+j]=std::sin(phase);
                }
            }
        }
        const int rows=int(features.size()/256);
        stride=std::size_t(rows)*18*D;
        blocks=Buffer<BF>(50*stride);
        final=Buffer<BF>(std::size_t(rows)*2*D);
        Buffer<BF> active(rows*width);
        {
            auto x=upload<float>(features,s);
            Buffer<float> hidden(rows*D),embedding(rows*width);
            auto w1=fp(ck,"time_embedder.linear_1.weight",s);
            auto b1=fp(ck,"time_embedder.linear_1.bias",s);
            auto w2=fp(ck,"time_embedder.linear_2.weight",s);
            auto b2=fp(ck,"time_embedder.linear_2.bias",s);
            biased_fp32(mm,w1.data(),b1.data(),x.data(),hidden.data(),rows,256,D);
            time_silu<<<(rows*D+255)/256,256,0,s>>>(hidden.data(),hidden.data(),rows*D);
            biased_fp32(mm,w2.data(),b2.data(),hidden.data(),embedding.data(),rows,D,width);
            time_silu<<<(rows*width+255)/256,256,0,s>>>(embedding.data(),active.data(),rows*width);
            check_cuda(cudaGetLastError(),"time activation");
            check_cuda(cudaStreamSynchronize(s),"time embedding");
        }
        Buffer<BF> w(std::size_t(18)*D*width),b(18*D);
        auto project_time=[&](std::string prefix,BF* dst,int out) {
            auto key=prefix+".adaln_proj.linear.";
            auto stage=[&](Buffer<BF>& dst,const TensorView& t) {
                require(t.data.size()<=dst.bytes(),"AdaLN projection exceeds slot");
                check_cuda(cudaMemcpyAsync(dst.data(),t.data.data(),t.data.size(),cudaMemcpyHostToDevice,s),
                           "AdaLN upload");
            };
            stage(w,ck.at(key+"weight"));
            stage(b,ck.at(key+"bias"));
            biased_bf16(mm,w.data(),b.data(),active.data(),dst,rows,width,out);
        };
        for (int i=0;i<50;++i)
            project_time("blocks."+std::to_string(i),blocks.data()+i*stride,18*D);
        project_time("final_layer",final.data(),2*D);
        check_cuda(cudaStreamSynchronize(s),"AdaLN schedule");
    }
    void select(BlockInputs& in,int step) {
        in.full_mod=blocks.data()+offsets.at(step)*18*D;
        in.layer_stride=stride;
        in.full_final=final.data()+offsets.at(step)*2*D;
    }
};

struct Media {
    int width,rows,fixed;
    Buffer<int> indices;
    Buffer<float> sample,velocity,proj,bias,out,out_bias;
    Media(const Checkpoint& ck,const std::string& name,int width,int fixed,
          const std::vector<int>& ids,std::span<float> host,cudaStream_t s)
        : width(width),rows(int(ids.size())),fixed(fixed),indices(upload<int>(ids,s)),
          sample(upload<float>(host,s)),velocity(host.size()),
          proj(fp(ck,name+"_patch_proj.weight",s)),bias(fp(ck,name+"_patch_proj.bias",s)),
          out(fp(ck,"final_layer."+name+"_out.weight",s)),out_bias(fp(ck,"final_layer."+name+"_out.bias",s)) {}

    void output(Matmul& mm,const float* hidden,float* tmp,int n) {
        biased_fp32(mm,out.data(),out_bias.data(),hidden,tmp,n,D,width);
        select_rows<<<rows,width,0,mm.stream>>>(tmp,indices.data(),velocity.data(),width);
        check_cuda(cudaGetLastError(),"media output");
    }
    void input(Matmul& mm,BF* hidden,float* tmp) {
        for (int start=0;start<rows;start+=tile) {
            const int count=std::min<int>(tile,rows-start);
            auto offset=std::size_t(start)*width;
            blas(cublasSgemm(mm.handle,CUBLAS_OP_T,CUBLAS_OP_N,D,count,width,&one,
                proj.data(),width,sample.data()+offset,width,&zero,tmp,D),"patch projection");
            scatter<<<count,threads,0,mm.stream>>>(tmp,bias.data(),hidden,indices.data()+start);
            check_cuda(cudaGetLastError(),"media projection");
        }
    }
    void update(Step step,cudaStream_t s) {
        auto offset=std::size_t(fixed)*width;
        euler(sample.data()+offset,velocity.data()+offset,sample.size()-offset,step,s);
    }
};

} // namespace
Buffer<detail::BF> detail::refine(const Checkpoint& ck,BlockWorkspace& ws,std::span<const float> text,
                                 int rows,float* tmp,const Trace& trace) {
    auto s=ws.mm.stream;
    Buffer<BF> result(std::size_t(rows)*D);
    {
        std::vector<BF> cast(text.begin(),text.end());
        auto inputs=upload<BF>(cast,s);
        auto weight=bf(ck,"condition_proj.weight",s);
        auto bias=fp(ck,"condition_proj.bias",s);
        for (int start=0;start<rows;start+=tile) {
            int count=std::min<int>(rows-start,tile);
            blas(cublasGemmEx(ws.mm.handle,CUBLAS_OP_T,CUBLAS_OP_N,D,count,5120,&one,
                weight.data(),CUDA_R_16BF,5120,inputs.data()+std::size_t(start)*5120,CUDA_R_16BF,5120,
                &zero,tmp,CUDA_R_32F,D,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT),"condition projection");
            scatter<<<count,threads,0,s>>>(tmp,bias.data(),result.data()+std::size_t(start)*D,nullptr);
        }
        check_cuda(cudaStreamSynchronize(s),"condition projection completion");
    }
    if (trace) trace("projection",result.data(),result.size());
    auto layer_trace=[&](int i) -> Trace {
        if (!trace) return {};
        return [&,i](const char* key,const BF* data,std::size_t size) {
            trace((std::to_string(i)+"-"+key).c_str(),data,size);
        };
    };
    BlockWeights weights(ck,0,s,true);
    ws.forward(weights,result.data(),rows,{},layer_trace(0));
    weights.load(ck,1,s,true);
    ws.forward(weights,result.data(),rows,{},layer_trace(1));
    auto norm=bf(ck,"token_refiner.final_norm.weight",s);
    ws.output_norm(result.data(),rows,norm.data());
    check_cuda(cudaStreamSynchronize(s),"text refinement completion");
    if (trace) trace("final",result.data(),result.size());
    return result;
}

void detail::require_backends(Attention denoiser,bool video_cudnn) {
#ifndef UC_HAS_CUDNN
    if (denoiser==Attention::cudnn)
        throw std::invalid_argument("cuDNN required: build with UC_CUDNN=ON or set attention=native");
    if (video_cudnn)
        throw std::invalid_argument("cuDNN required: build with UC_CUDNN=ON or set video_attention=native");
#endif
#ifndef UC_HAS_SAGE
    if (denoiser==Attention::sage)
        throw std::invalid_argument("SageAttention required: build with UC_SAGE_ROOT");
#endif
}

DenoiseStats denoise(const Checkpoint& ck,const PackedLayout& p,std::span<const float> text,
                     std::span<float> video,std::span<float> audio,DenoiseOptions opt,const Observer& observe) {
    return detail::run_denoise(ck,p,text,video,audio,std::move(opt),observe,nullptr);
}
DenoiseStats detail::run_denoise(const Checkpoint& ck,const PackedLayout& p,std::span<const float> text,
                     std::span<float> video,std::span<float> audio,DenoiseOptions opt,const Observer& observe,
                     Resident* retained,std::span<const std::unique_ptr<Checkpoint>> prepared) {
    const auto backend=denoiser_attention(opt);
    require_backends(backend,false);
    validate_layout(p);
    require(video.size()==p.video.size()*96 && audio.size()==p.audio.size()*32 &&
            text.size()==std::size_t(p.text_rows)*5120,"latent shape mismatch");
    require(opt.steps>0 && opt.steps<=4096 && opt.condition_time>=0 && opt.condition_time<=1,"bad denoise options");
    validate_placement(opt);
    if (prepared.empty()) remove_disabled(opt.adapters);
    auto vs=schedule(opt.steps,opt.video_shift), as=schedule(opt.steps,opt.audio_shift);
    ck.validate_h3();
    const bool original=ck.original_dit();
    Stream s;
    int n=p.rows();
    bool external_turbo=std::any_of(opt.adapters.begin(),opt.adapters.end(),[](const Adapter& a) {
        return a.kind==AdapterKind::ref_turbo_v11;
    });
    Adapters deltas(opt.adapters,opt.integrated_turbo || (external_turbo && has_baked_turbo(ck)),n,s,prepared);
    const bool sage=backend==Attention::sage;
    const bool fusion=active(opt.fusion,true);
    // Restrict the aliasing layout to long, fused Sage requests. The short
    // refiner must fit in the FC1 tile without touching the output region.
    bool compact=!original && n>=65536 && sage && fusion && !observe && p.text_rows<=n/4;
    bool int8_stack=!original;
    bool eligible=false;
    for (int i=0; !original && i<50; ++i) {
        const auto prefix="blocks."+std::to_string(i)+".";
        eligible|=ck.at(prefix+"mlp.fc2.weight").quant==Quant::fp8_weight_only;
        auto qkv=ck.at(prefix+"attn.qkv_proj.weight").quant;
        auto fc1=ck.at(prefix+"mlp.fc1.weight").quant;
        compact=compact && fused_projections(qkv,fc1) && (opt.adapters.empty() || is_int8(qkv));
        int8_stack=int8_stack && is_int8(qkv) && is_int8(fc1) &&
                   is_int8(ck.at(prefix+"attn.out_proj.weight").quant) &&
                   is_int8(ck.at(prefix+"mlp.fc2.weight").quant);
    }
    // Reclaim cache space before allocating a larger workspace on a warm
    // session. Count the live activation buffers plus the transient refiner.
    if (retained && !retained->layers.empty()) {
        const auto rows=std::max<std::size_t>(32,(n+15)/16*16);
        const auto chunk=compact ? std::max<std::size_t>(32,(n+63)/64*16) : rows;
        const auto activations=(rows*(2*D+96+F)+2*chunk*F)*sizeof(BF)+rows*F;
        const auto refiner=(original ? 736ull : 390ull)<<20;
        const auto scratch=std::size_t(D)*F*sizeof(BF);
        retained->prepare(activations+refiner+scratch+std::size_t(p.text_rows)*D*sizeof(BF));
    }
    BlockWorkspace ws(n,4,s,compact);
    if (!opt.adapters.empty()) ws.adapters=&deltas;
    ws.fuse=fusion;
    ws.fp8_fc2=active(opt.fp8_fc2,false);
    require(!ws.fp8_fc2 || eligible,"FP8 FC2 requires at least one weight-only FP8 layer");
    Buffer<float> tmp(std::min(tile,std::size_t(n))*D);
    auto context=refine(ck,ws,text,p.text_rows,tmp.data());
    // Refinement has synchronized. For an all-INT8 stack even the smallest
    // FC1 chunk must hold a full tile. Bound input and output independently
    // so every projection can borrow the activation buffer during replay.
    constexpr auto tile_bytes=max_int8_tile*(F+2*F*sizeof(int));
    if (int8_stack && n/4>=max_int8_tile+48 && ws.mm.quantized.bytes()>=tile_bytes)
        ws.mm.scratch=Buffer<std::byte>();
    if (sage) ws.enable_sage();
    // validate_layout checks strict ordering. A suffix of this length cannot
    // contain gaps. At least one complete 128-query group must fit.
    const int first=p.video[p.fixed_video];
    const bool suffix=n-first==int(p.video.size())-p.fixed_video && (first+127)/128<n/128;
    auto route=routing(opt,sage && ws.sage->use_tma,fusion,bool(observe),suffix);
    const bool sparse=route.active();
    if (sparse) {
        ws.sage->enable_sparse(first,route.keep,opt.sparse_summaries,route.tau,s);
    }
    if (backend==Attention::cudnn) ws.dense=std::make_unique<DensePlan>(n,ws.wide.data(),ws.temp.data(),s);
    Media v(ck,"video",96,p.fixed_video,p.video,video,s);
    Media a(ck,"audio",32,p.fixed_audio,p.audio,audio,s);
    Buffer<BF> x(std::size_t(n)*D);
    auto norm=bf(ck,"final_layer.norm.weight",s);
    FullTime full;
    Buffer<float> w,b,freq;
    if (original) {
        full.prepare(ck,ws.mm,p,vs,as,opt.condition_time);
        std::array<float,16> inv{};
        for (int j=0;j<16;++j) inv[j]=1.f/std::pow(10000.f,j/16.f);
        freq=upload<float>(inv,s);
        s.sync();
    } else {
        w=fp(ck,"final_layer.adaln_proj.linear.weight",s);
        b=fp(ck,"final_layer.adaln_proj.linear.bias",s);
        freq=fp(ck,"rope.inv_freq",s);
    }
    auto pos=upload<Position>(p.positions,s);
    Buffer<int> ids(n);
    Buffer<float> times(4*8);
    Buffer<unsigned char> kinds;
    Buffer<StepInputs> controls;
    std::vector<int> level_counts;
    if (compact) {
        auto tags=row_kinds(p);
        std::vector<StepInputs> steps(opt.steps);
        for (int i=0;i<opt.steps;++i) {
            float tv=vs[i].time(),ta=as[i].time();
            auto levels=step_levels(p,tv,ta,opt.condition_time);
            level_counts.push_back(int(levels.size()));
            step_ids(steps[i],p,levels,tv,ta,opt.condition_time);
            auto curves=time_vectors(ck,levels);
            std::copy(curves.begin(),curves.end(),steps[i].curves);
        }
        kinds=upload<unsigned char>(tags,s);
        controls=upload<StepInputs>(steps,s);
        s.sync();
    } else s.sync();

    // Query after allocating live activations. The refiner has already released its weights.
    std::size_t available,total;
    check_cuda(cudaMemGetInfo(&available,&total),"block budget");
    // Four INT8 matrices, per-output scales, norms and FP32 AdaLN need
    // at most 389101056 bytes with the validated pruned H3 dimensions.
    const std::size_t block_bound=(original ? 736ull : int8_stack ? 372ull : 390ull)<<20;
    std::array<std::size_t,main_blocks> sizes{};
    const auto previous=retained ? retained->layers.size() : 0;
    for (std::size_t i=0;i<previous;++i) sizes.at(i)=retained->layers[i].bytes();
    const auto plan=plan_stack(opt,available,block_bound,std::span(sizes).first(previous),original,bool(observe));
    const auto cached=plan.cached;
    const bool use_graphs=plan.graphs;
    if (previous>cached) retained->layers.erase(retained->layers.begin()+cached,retained->layers.end());
    DenoiseStats stats{};
    stats.sparse_reason=route.reason;
    stats.sparse_tau=route.tau;
    stats.sparse_middle_tau=route.middle_tau;
    stats.fp8_fc2=ws.fp8_fc2;
    stats.attention=backend;
    std::vector<BlockWeights> layers;
    if (cached) layers.swap(retained->layers);
    stats.reused_layers=cached>0;
    layers.reserve(50);
    using HostBuffer=Buffer<std::byte,true>;
    std::array<HostBuffer,2> staging{HostBuffer{},HostBuffer{}};
    const bool defer=plan.pipeline;
    stats.layers=plan.layers;
    stats.pipelined_upload=defer;
    auto pin=[&] {
        staging={HostBuffer(block_bound),HostBuffer(block_bound)};
        stats.pinned_bytes=2*block_bound;
    };
    allocate_stack(plan,
        [&](std::size_t i) {
            layers.emplace_back(ck,int(i),s,false,defer);
            require(layers.back().bytes()<=block_bound,"block exceeds memory estimate");
            if (!defer) stats.uploaded_bytes+=layers.back().bytes();
        },pin);
    auto capacity=layers.size();
    check_cuda(cudaMemGetInfo(&stats.free_after_load,&total),"memory after main stack upload");
    // Streamed blocks rotate through two DMA slots. The CPU waits only for
    // the previous DMA, while the copy stream waits for the GPU consumer.
    Stream copy;
    std::array<Event,2> ready,consumed;
    const bool overlap=stats.layers.slots==2;
    const auto resident=stats.layers.resident;
    std::array<Graph,12> graphs;
    std::vector<int> lookup(compact ? 0 : n);
    std::vector<float> row_times(lookup.size());
    for (int step=0;step<opt.steps;++step) {
        auto trace=[&](std::string name,const auto& data) {
            if (observe) observe(step,name,read(data.data(),data.size(),s));
        };
        // Captures contain either dense or sparse kernels. Never replay a
        // warm-up graph for a routed step with the same modulation shape.
        bool routed=sparse && step+1>=opt.first_sparse_step();
        if (sparse) ws.sage->sparse_active=routed;
        const bool middle=routed && route.middle_step(step+1);
        if (routed && route.middle_tau)
            ws.sage->set_sparse_tau(middle ? route.middle_tau : route.tau);
        if (routed) ++stats.sparse_updates;
        trace("text",context);
        int level_count;
        if (compact) {
            level_count=level_counts[step];
            select_step<<<(n+255)/256,256,0,s>>>(kinds.data(),n,controls.data()+step,ids.data(),times.data());
            check_cuda(cudaGetLastError(),"select step controls");
        } else {
            float tv=vs[step].time(),ta=as[step].time();
            std::fill(row_times.begin(),row_times.end(),tv);
            for (int i=0;i<p.fixed_video;++i) row_times[p.video[i]]=std::max(tv,opt.condition_time);
            for (int i=0;i<a.rows;++i) row_times[p.audio[i]]=i<a.fixed ? 1.f : ta;
            if (observe) observe(step,"times",row_times);
            auto levels=step_levels(p,tv,ta,opt.condition_time);
            level_count=int(levels.size());
            for (int i=0;i<n;++i) {
                int level=int(std::find(levels.begin(),levels.end(),row_times[i])-levels.begin());
                lookup[i]=level*3+p.tags[i];
            }
            send<int>(ids,lookup,s);
            if (!original) {
                auto curves=time_vectors(ck,levels);
                send<float>(times,curves,s);
            }
        }
        BlockInputs in{pos.data(),ids.data(),times.data(),freq.data(),level_count};
        if (original) full.select(in,step);
        check_cuda(cudaMemcpyAsync(x.data(),context.data(),context.bytes(),cudaMemcpyDeviceToDevice,s),"text rows");
        v.input(ws.mm,x.data(),tmp.data());
        a.input(ws.mm,x.data(),tmp.data());
        if (!step && stats.pipelined_upload) {
            // Only the host slots are reused. Each device layer stays put.
            // The first pass runs the same fused chain without capturing DMA
            // or event waits into graphs that will replay on subsequent steps.
            ws.forward_stack(layers,x.data(),n,in,[&](std::size_t i) {
                if (i<cached) return;
                const auto slot=i%2;
                if (i>=cached+2) ready[slot].sync();
                layers[i].load(ck,int(i),copy,false,&staging[slot]);
                ready[slot].record(copy);
                ready[slot].wait(s);
                stats.uploaded_bytes+=layers[i].bytes();
            });
            ws.output_norm(x.data(),n,norm.data(),in,w.data(),b.data());
        } else if (use_graphs) {
            // Modulation has a distinct reduction order for a single time.
            // Capture each active grid shape once, retaining the same buffers.
            // Thresholds are kernel arguments baked into each graph.
            graphs.at((middle ? 8 : routed ? 4 : 0)+level_count-1).run(s,[&] {
                ws.forward_stack(layers,x.data(),n,in);
                ws.output_norm(x.data(),n,norm.data(),in,w.data(),b.data());
            });
            ++stats.graph_launches;
        } else {
            for (std::size_t i=0;i<50;++i) {
                bool streamed=i>=resident;
                std::size_t slot=streamed ? (i-resident)%stats.layers.slots : 0;
                auto& layer=layers[streamed ? resident+slot : i];
                if (streamed && (step || i>=capacity)) {
                    if (overlap) {
                        ready[slot].sync();
                        consumed[slot].wait(copy);
                        layer.load(ck,int(i),copy,false,&staging[slot]);
                        ready[slot].record(copy);
                        ready[slot].wait(s);
                    } else layer.load(ck,int(i),s);
                    stats.uploaded_bytes+=layer.bytes();
                }
                ws.forward(layer,x.data(),n,in);
                if (streamed && overlap) consumed[slot].record(s);
                if (observe && (i==0 || i==24 || i==49)) trace("block"+std::to_string(i),x);
            }
            ws.output_norm(x.data(),n,norm.data(),in,w.data(),b.data());
        }
        // Project the packed sequence before selecting each modality. Changing
        // GEMM row counts also changes the reduction order for short sequences.
        // The last block has released the wide MLP activation at this point.
        static_assert((D+96)*sizeof(float)<=2*F*sizeof(BF));
        auto packed=reinterpret_cast<float*>(ws.wide.data());
        auto projected=packed+std::size_t(n)*D;
        expand<<<n,threads,0,s>>>(x.data(),packed);
        check_cuda(cudaGetLastError(),"expand media input");
        v.output(ws.mm,packed,projected,n);
        a.output(ws.mm,packed,projected,n);
        v.update(vs[step],s);
        a.update(as[step],s);
        trace("dv",v.velocity);
        trace("da",a.velocity);
        trace("video",v.sample);
        trace("audio",a.sample);
        s.sync();
        if (!step && stats.pipelined_upload) {
            // The compute stream has waited on every copy. No later step
            // needs pinned staging for these persistent device buffers.
            staging={HostBuffer{},HostBuffer{}};
            check_cuda(cudaMemGetInfo(&stats.free_after_load,&total),"memory after first resident update");
        }
        if (opt.on_step) opt.on_step(step+1);
    }
    check_cuda(cudaMemcpyAsync(video.data(),v.sample.data(),video.size_bytes(),cudaMemcpyDeviceToHost,s),"video");
    check_cuda(cudaMemcpyAsync(audio.data(),a.sample.data(),audio.size_bytes(),cudaMemcpyDeviceToHost,s),"audio");
    s.sync();
    if (sparse) stats.sparse_retained_percent=ws.sage->retained_percent(stats.sparse_updates*50,s);
    if (retained) {
        layers.erase(layers.begin()+resident,layers.end());
        layers.swap(retained->layers);
    }
    return stats;
}
} // namespace undercrank
