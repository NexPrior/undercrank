#include <undercrank/generate.hpp>
#include <undercrank/tokenizer.hpp>
#include "condition.hpp"
#include "prefetch.hpp"
#include <undercrank/gpu.hpp>
#include <undercrank/audio.hpp>
#include <undercrank/video.hpp>
#include "noise.cuh"
#include "video_rgb.hpp"
#include "resident.cuh"
#include <atomic>
#include "stats.hpp"
#include <algorithm>
#include <cmath>
#include <charconv>

namespace undercrank {
namespace {
using detail::Standardization;
// Patch coordinates precede the 24 channels and their 2x2 spatial offsets.
template<class F> void patches(Geometry g,F visit) {
    std::size_t row=0;
    for (int t=0;t<g.frames;++t)
        for (int y=0;y<g.height;y+=2)
            for (int x=0;x<g.width;x+=2)
                for (int c=0;c<24;++c)
                    for (int i=0;i<4;++i) {
                        auto pixel=(std::size_t(t)*g.height+y+i/2)*g.width+x+i%2;
                        visit(row++,pixel,c);
                    }
}
} // namespace

Geometry geometry(int frames,int height,int width) {
    if (frames<22 || frames>2450 || frames%17!=5 || height<32 || width<32 ||
        height>8192 || width>8192 || height%32 || width%32)
        throw std::invalid_argument("expected 17*k+5 frames (k>=1), sizes divisible by 32");
    Geometry g{frames/17*5+2,height/16,width/16,(5*frames+1)/3};
    if (std::size_t(g.frames)*g.height*g.width/4+2*g.audio>1000000)
        throw std::invalid_argument("request exceeds sequence limit");
    return g;
}

namespace {
struct Encoded {
    ReferenceKind kind;
    int frames,height,width;
    std::vector<std::uint8_t> rgb;
    std::vector<float> pcm,visual,sound;
    std::unique_ptr<VisionFeatures> vision;
    explicit Encoded(const MediaReference& r,bool save):kind(r.kind),frames(r.frames),height(r.height),width(r.width) {
        if (save) {
            rgb.assign(r.rgb.begin(),r.rgb.end());
            pcm.assign(r.pcm.begin(),r.pcm.end());
        }
    }
    bool matches(const MediaReference& r) const {
        return kind==r.kind && frames==r.frames && height==r.height && width==r.width &&
            std::ranges::equal(rgb,r.rgb) && std::ranges::equal(pcm,r.pcm);
    }
};
struct Condition {
    std::string prompt;
    std::vector<Encoded> media;
    std::vector<int> tags;
    std::vector<float> text;
    bool matches(const Request& r,std::span<const MediaReference> refs) const {
        return !text.empty() && prompt==r.prompt && std::ranges::equal(media,refs,
            [](const Encoded& entry,const MediaReference& ref){return entry.matches(ref);});
    }
};
std::unique_ptr<detail::PreparedStack> prepare_stack(const Models& models,const DenoiseOptions& options) {
    auto stack=std::make_unique<detail::PreparedStack>(models.transformer);
    stack->model.validate_h3();
    for (const auto& a:options.adapters) {
        auto& file=*stack->adapters.emplace_back(std::make_unique<Checkpoint>(a.path));
        detail::validate_adapter(a,file);
        for (const auto& [key,t]:file.tensors()) stack->advised+=detail::advise_pages(t);
    }
    // Only the refiner and other setup tensors are needed before step one.
    for (const auto& [key,t]:stack->model.tensors())
        if (!key.starts_with("blocks.")) stack->advised+=detail::advise_pages(t);
    return stack;
}
struct Guard {
    std::atomic_flag& busy;
    explicit Guard(std::atomic_flag& flag):busy(flag) {
        if (busy.test_and_set()) throw std::logic_error("session already running");
    }
    ~Guard(){busy.clear();}
};
bool active(Toggle flag,bool preferred) {
    if (flag==Toggle::automatic) return preferred;
    if (flag==Toggle::on || flag==Toggle::off) return flag==Toggle::on;
    throw std::invalid_argument("invalid cache setting");
}
}
struct Session::Impl {
    Models models;
    Condition condition;
    detail::Resident resident;
    std::atomic_flag busy{};
    explicit Impl(Models m):models(std::move(m)) {}
};
Session::Session(Models m):impl_(std::make_unique<Impl>(std::move(m))) {}
Session::~Session()=default;
void Session::clear() {
    Guard guard(impl_->busy);
    impl_->condition={};
    impl_->resident.layers.clear();
}
Result generate(const Models& m,const Request& request,const Progress& progress) {
    auto once=request;
    once.reuse_conditions=once.keep_layers=Toggle::off;
    return Session(m).run(once,progress);
}
Result Session::run(const Request& request,const Progress& progress) {
    Guard guard(impl_->busy);
    const auto& m=impl_->models;
    auto report=[&](Stage stage,int step=0) {
        if (progress && !progress(stage,step,request.denoise.steps)) throw Cancelled();
    };
    auto g=geometry(request.frames,request.height,request.width);
    auto options=request.denoise;
    if (options.steps<1 || options.steps>4096) throw std::invalid_argument("invalid step count");
    if (m.task!=Task::ref2va) for (const auto& a:options.adapters)
        if (a.kind==AdapterKind::ref_turbo_v11) throw std::invalid_argument("Ref Turbo requires Ref2VA");
    bool reduced=options.mode==Mode::fast || options.mode==Mode::experimental;
    if (request.bf16_video==Toggle::off) reduced=false;
    else if (request.bf16_video!=Toggle::automatic && !(reduced && request.bf16_video==Toggle::on))
        throw std::invalid_argument("BF16 decoder requires fast or experimental");
    bool crisp=!m.crisp_vae.empty();
    if (crisp && (!reduced || request.bf16_video!=Toggle::automatic))
        throw std::invalid_argument("CrispVAE requires fast or experimental and automatic BF16 setting");
    if (request.fp8_video_ffn && (!reduced || (!crisp && options.fusion==Toggle::off)))
        throw std::invalid_argument("FP8 video FFN needs a BF16 GPU decoder");
    Standardization vstats(m.video_vae_dir,24), astats(m.audio_vae_dir,32);
    report(Stage::text);
    bool optimize=options.mode!=Mode::reference;
    bool cache=active(request.reuse_conditions,optimize);
    bool keep=active(request.keep_layers,optimize) && options.max_device_blocks==50;
    std::vector<Reference> refs;
    std::vector<MediaReference> media;
    if (m.task==Task::fl2va) {
        if (!request.references.empty()) throw std::invalid_argument("references require Ref2VA weights");
        if (!request.first.empty()) media.push_back({ReferenceKind::first,1,request.height,request.width,request.first});
        if (!request.last.empty()) media.push_back({ReferenceKind::last,1,request.height,request.width,request.last});
    } else if (m.task==Task::ref2va) {
        if (!request.first.empty() || !request.last.empty())
            throw std::invalid_argument("keyframe anchors require FL2VA weights");
        if (request.references.empty()) throw std::invalid_argument("missing Ref2VA references");
        media.assign(request.references.begin(),request.references.end());
    } else throw std::invalid_argument("unknown H3 task");
    for (auto& item:media) {
        using enum ReferenceKind;
        bool video_clip=item.kind==video;
        bool sound=item.kind==audio;
        if (m.task==Task::ref2va && !sound && !video_clip && item.kind!=image)
            throw std::invalid_argument("invalid reference type");
        if (sound) {
            if (item.frames || item.width || item.height || !item.rgb.empty() || item.pcm.empty())
                throw std::invalid_argument("invalid audio reference");
        } else {
            auto [frames,h,w]=VideoGrid{item.frames,item.height,item.width};
            if (h<32 || w<32 || h>8192 || w>8192 || h%32 || w%32 ||
                (video_clip ? frames<22 || frames>request.frames || frames%17!=5 : frames!=1) ||
                item.rgb.size()!=std::size_t(frames)*h*w*3 ||
                h*w<(video_clip ? 4096 : 65536) || (!video_clip && !item.pcm.empty()))
                throw std::invalid_argument("invalid or unaligned RGB reference");
        }
        if (item.pcm.size()%2 || item.pcm.size()>2ull*4096*800)
            throw std::invalid_argument("bad stereo reference length");
        for (float f:item.pcm) if (!std::isfinite(f)) throw std::invalid_argument("nonfinite PCM");
        int count=int((item.pcm.size()/2+799)/800);
        int frames=video_clip ? std::min(item.frames,std::max(1,(item.frames-5)/17)*17+5) : item.frames;
        int tokens=video_clip ? ((frames+16)/17)*5-3 : frames;
        refs.push_back({item.kind,{tokens,item.height/16,item.width/16,count}});
    }
    bool hit=cache && impl_->condition.matches(request,media);
    if (!hit || !keep) impl_->resident.layers.clear();
    Result result;
    Condition fresh;
    // Keep only one generation of features. Always compare the original RGB
    // bytes, dimensions and kind. The prompt and fresh noise are independent.
    if (!hit) {
        for (std::size_t i=0;i<media.size();++i) {
            auto& old=impl_->condition.media;
            if (cache && i<old.size() && old[i].vision && old[i].matches(media[i])) {
                fresh.media.push_back(std::move(old[i]));
                ++result.pipeline.reused_images;
            } else fresh.media.emplace_back(media[i],cache);
        }
        impl_->condition={};
    }
    auto& state=hit ? impl_->condition : fresh;
    auto& text=state.text;
    auto& tags=state.tags;
    auto& paths=result.conditioning;
    const bool prefetch=active(options.prefetch,optimize);
    std::future<std::unique_ptr<detail::PreparedStack>> preparation;
    std::future<std::size_t> pages;
    // Destroy the promise before joining the worker on early exits. A broken
    // promise aborts the tile loop if the tokenizer or vision encoder fails.
    std::future<std::vector<float>> image;
    std::promise<void> language_ready;
    if (!hit) {
        bool pipeline=prefetch;
        if (pipeline && options.prefetch==Toggle::automatic) {
            std::size_t free,total;
            check_cuda(cudaMemGetInfo(&free,&total),"conditioning headroom");
            pipeline=free>=(16ull<<30);
        }
        if (pipeline && media.size()==1 && !fresh.media[0].vision && media[0].kind==ReferenceKind::image &&
            media[0].height*media[0].width>=1024*1024) {
            int device;
            check_cuda(cudaGetDevice(&device),"conditioning device");
            image=std::async(std::launch::async,[device,dir=m.video_vae_dir,ref=media[0],
                                                gate=language_ready.get_future()]() mutable {
                check_cuda(cudaSetDevice(device),"reference device");
                return detail::encode_tiles(dir,{1,ref.height,ref.width},ref.rgb,{},&gate);
            });
            paths.parallel_reference=true;
        }
        fresh.prompt=request.prompt;
        Tokenizer tokenizer(m.tokenizer_json);
        std::vector<int> ids;
        Checkpoint encoder(m.text_checkpoint);
        std::vector<VisionFeatures> features;
        auto append=[&](const std::string& str) {
            auto added=tokenizer.encode(str);
            ids.insert(ids.end(),added.begin(),added.end());
            tags.insert(tags.end(),added.size(),1);
        };
        std::vector<std::pair<std::size_t,std::size_t>> stills;
        auto picture=[&](std::size_t index,std::span<const std::uint8_t> data,int id) {
            const auto& item=media[index];
            auto& cached=fresh.media[index].vision;
            if (cached) features.push_back(std::move(*cached));
            else features.push_back(encode_vision(encoder,item.height,item.width,data));
            auto count=features.back().pooled.size()/5120;
            ids.push_back(151652);
            ids.insert(ids.end(),count,id);
            ids.push_back(151653);
            tags.insert(tags.end(),count+2,0);
        };
        int images=0,clips=0,sounds=0;
        for (std::size_t i=0;i<media.size();++i) {
            const auto& item=media[i];
            if (!item.pcm.empty()) append("<Audio "+std::to_string(++sounds)+">: ");
            if (item.kind==ReferenceKind::audio) continue;
            if (item.kind!=ReferenceKind::video) {
                append("<Picture "+std::to_string(++images)+">: ");
                stills.emplace_back(i,features.size());
                picture(i,item.rgb,151655);
                continue;
            }
            append("<Video "+std::to_string(++clips)+">: ");
            auto bytes=std::size_t(item.height)*item.width*3;
            std::vector<std::uint8_t> pair(2*bytes);
            for (int f=0;f<item.frames;f+=24) {
                int next=f+12<item.frames ? f+12 : f;
                std::copy_n(item.rgb.data()+bytes*f,bytes,pair.data());
                std::copy_n(item.rgb.data()+bytes*next,bytes,pair.data()+bytes);
                char stamp[32];
                auto result=std::to_chars(stamp,stamp+32,(f+next)/48.,std::chars_format::fixed,1);
                if (result.ec!=std::errc{}) throw std::runtime_error("invalid reference time");
                append("<"+std::string(stamp,result.ptr)+" seconds>");
                picture(i,pair,151656);
            }
        }
        append(request.prompt);
        // Let the first VAE tile initialize concurrently with tokenization
        // and vision. Run the rest alongside the bandwidth-bound Qwen stack.
        if (prefetch) {
            preparation=std::async(std::launch::async,prepare_stack,std::cref(m),std::cref(options));
            result.pipeline.parallel_model=true;
        }
        if (image.valid()) language_ready.set_value();
        paths.text_prefetch=pipeline && !encoder.original_text() && ids.size()>=1024;
        text=detail::language(encoder,ids,features,{},paths.text_prefetch);
        if (cache) for (auto [index,pos]:stills)
            fresh.media[index].vision=std::make_unique<VisionFeatures>(std::move(features[pos]));
    }
    auto layout=pack(g,tags,refs);
    report(Stage::noise);
    detail::Noise rng{request.seed};
    std::size_t pixels=std::size_t(g.frames)*g.height*g.width;
    std::vector<float> video(layout.video.size()*96);
    std::size_t start=0;
    std::vector<float> audio(layout.audio.size()*32);
    std::size_t audio_start=0;
    for (std::size_t idx=0;idx<media.size();++idx) {
        auto& item=media[idx];
        auto shape=refs[idx].size;
        auto& encoded=state.media[idx];
        if (!item.rgb.empty()) {
            int frames=std::min(item.frames,std::max(1,(item.frames-5)/17)*17+5);
            auto& latent=encoded.visual;
            if (image.valid()) latent=image.get();
            else if (!hit && latent.empty()) latent=encode_video(m.video_vae_dir,{frames,item.height,item.width},
                                     item.rgb.first(std::size_t(frames)*item.height*item.width*3));
            if (latent.size()!=std::size_t(shape.frames)*shape.height*shape.width*24)
                throw std::runtime_error("visual reference length mismatch");
            auto noise=rng.draw(latent.size());
            patches(shape,[&](auto i,auto p,int c){
                float t=options.condition_time;
                video[start+i]=t*latent[p*24+c]+(1.f-t)*noise[c*latent.size()/24+p];
            });
            start+=latent.size();
        }
        if (!item.pcm.empty()) {
            auto& mean=encoded.sound;
            if (!hit) mean=encode_audio(Checkpoint(m.audio_vae_dir/"diffusion_pytorch_model.safetensors"),item.pcm);
            if (mean.size()!=std::size_t(shape.audio)*64) throw std::runtime_error("audio reference length mismatch");
            for (std::size_t i=0;i<mean.size();++i)
                audio[audio_start++]=(mean[i]-astats.mean[i%32])/astats.stdev[i%32];
        }
    }
    if (start!=std::size_t(layout.fixed_video)*96 || audio_start!=std::size_t(layout.fixed_audio)*32)
        throw std::runtime_error("reference layout mismatch");
    auto z=rng.draw(pixels*24);
    auto noise=rng.draw(audio.size()-audio_start);
    std::copy(noise.begin(),noise.end(),audio.begin()+audio_start);
    patches(g,[&](auto i,auto p,int c){ video[start+i]=z[c*pixels+p]; });
    report(Stage::denoise);
    auto prepared=preparation.valid() ? preparation.get() : nullptr;
    if (prepared) result.pipeline.model_advised_bytes=prepared->advised;
    auto prior=options.on_step;
    options.on_step=[&](int step) {
        if (prior) prior(step);
        report(Stage::denoise,step);
        if (prefetch && !crisp && step+1==options.steps)
            pages=std::async(std::launch::async,detail::prefetch_decoder,m.video_vae_dir);
    };
    std::vector<float> pinned_video(video.begin(),video.begin()+start);
    std::vector<float> pinned_audio(audio.begin(),audio.begin()+audio_start);
    auto run_stack=[&] {
        if (prepared)
            return detail::run_denoise(prepared->model,layout,text,video,audio,options,{},
                                       keep ? &impl_->resident : nullptr,prepared->adapters);
        return detail::run_denoise(Checkpoint(m.transformer),layout,text,video,audio,options,{},
                                   keep ? &impl_->resident : nullptr);
    };
    try { result.stats=run_stack(); }
    catch (const AllocationFailure&) {
        // The old stack is moved out before step 1. If it is still here
        // we can reclaim it and retry setup without repeating any callback.
        if (impl_->resident.layers.empty()) throw;
        impl_->resident.layers.clear();
        result.stats=run_stack();
    }
    prepared.reset();
    result.stats.reused_conditions=hit;
    if (!hit && cache) impl_->condition=std::move(fresh);
    // Keep a safety margin for the official decoder, activations and handles.
    if (result.stats.free_after_load < ((reduced ? 6ull : 10ull)<<30))
        impl_->resident.layers.clear();
    if (!std::equal(pinned_video.begin(),pinned_video.end(),video.begin()) ||
        !std::equal(pinned_audio.begin(),pinned_audio.end(),audio.begin()))
        throw std::runtime_error("conditioning rows changed during denoising");
    report(Stage::video,options.steps);
    if (pages.valid()) result.pipeline.decoder_advised_bytes=pages.get();
    patches(g,[&](auto i,auto p,int c){ z[p*24+c]=crisp ? video[start+i] : vstats.restore(c,video[start+i]); });
    bool video_sdpa=false;
#ifdef UC_HAS_CUDNN
    video_sdpa=(options.mode==Mode::experimental || result.stats.sparse_updates>0) &&
               options.attention==Attention::automatic;
#endif
    if (reduced && !crisp && options.fusion!=Toggle::off) {
        if (!detail::decode_rgb(m.video_vae_dir,{g.frames,g.height,g.width},z,{},result.rgb,
                                video_sdpa,&result.video_decode,prefetch,request.fp8_video_ffn))
            throw std::runtime_error("GPU RGB decoding unavailable, disable fusion for host blending");
    } else {
        if (crisp) result.video_decode={"crisp",request.fp8_video_ffn?"fp8_ffn":"decoder_override"};
        else if (reduced) result.video_decode={"host_rgb_bf16","fusion_disabled"};
        else result.video_decode={"host_rgb_fp32",request.bf16_video==Toggle::off ?
                                                    "bf16_disabled":"mode_precision"};
        auto raw=crisp ? decode_crisp(m.crisp_vae,m.video_vae_dir,{g.frames,g.height,g.width},z,request.fp8_video_ffn)
                       : decode_video(m.video_vae_dir,{g.frames,g.height,g.width},z,{},reduced);
        if (raw.size()!=std::size_t(request.frames)*request.height*request.width*3)
            throw std::runtime_error("unexpected reconstructed video length");
        constexpr float mean[]={.485f,.456f,.406f},stddev[]={.229f,.224f,.225f};
        result.rgb.resize(raw.size());
        for (std::size_t i=0;i<raw.size();++i) {
            if (!std::isfinite(raw[i])) throw std::runtime_error("nonfinite video");
            float pixel=crisp ? raw[i] : std::clamp(raw[i]*stddev[i%3]+mean[i%3],0.f,1.f);
            result.rgb[i]=static_cast<std::uint8_t>(std::nearbyint(pixel*255.f));
        }
    }
    if (request.decode_audio) {
        report(Stage::audio,options.steps);
        audio.erase(audio.begin(),audio.begin()+audio_start);
        for (std::size_t i=0;i<audio.size();++i) audio[i]=astats.restore(i%32,audio[i]);
        result.pcm=decode_audio(Checkpoint(m.audio_vae_dir/"diffusion_pytorch_model.safetensors"),audio);
        for (auto f:result.pcm) if (!std::isfinite(f)) throw std::runtime_error("nonfinite audio");
    }
    report(Stage::complete,options.steps);
    return result;
}
} // namespace undercrank
