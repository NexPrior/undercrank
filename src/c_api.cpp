#include <undercrank/undercrank.h>
#include <undercrank/generate.hpp>
#include <cstdio>
#include <cmath>

using namespace undercrank;
struct uc_session {
    Session engine;
    explicit uc_session(Models m):engine(std::move(m)) {}
};
struct uc_result {Result data;};

namespace {
thread_local char message[1024];
void require(bool condition,const char* msg) {
    if (!condition) throw std::invalid_argument(msg);
}
template<class F> uc_status boundary(F body) noexcept {
    message[0]=0;
    auto error=[](uc_status status,const char* msg) {
        std::snprintf(message,sizeof message,"%s",msg);
        return status;
    };
    try {body();return UC_OK;}
    catch (const Cancelled& e){return error(UC_CANCELLED,e.what());}
    catch (const std::invalid_argument& e){return error(UC_INVALID,e.what());}
    catch (const std::exception& e){return error(UC_FAILED,e.what());}
    catch (...){return error(UC_FAILED,"unknown failure");}
}
Toggle toggle(uc_toggle value) {
    require(value>=UC_AUTO && value<=UC_ON,"invalid feature switch");
    return Toggle(value);
}
const char* path(const char* str) {
    require(str && *str,"empty model path");
    return str;
}
}

extern "C" {
const char* uc_last_error(void) {return message;}
uc_request uc_default_request(void) {
    uc_request r{};
    r.abi_version=UC_ABI_VERSION;
    r.steps=36;
    r.sparse_middle_tau=UC_AUTO_MIDDLE_TAU;
    r.decode_audio=r.fast_sparse=r.sparse_summaries=1;
    r.video_shift=12;
    r.audio_shift=3;
    r.condition_time=.999f;
    r.reserve_bytes=1ull<<30;
    return r;
}
uc_status uc_create(const uc_models* m,uc_session** session) {
    if (session) *session=nullptr;
    return boundary([&] {
        require(m && session && m->abi_version==UC_ABI_VERSION,"invalid session arguments or ABI");
        require(m->task==UC_FL2VA || m->task==UC_REF2VA,"invalid task");
        *session=new uc_session({path(m->tokenizer),path(m->text_encoder),path(m->transformer),
                                 path(m->video_vae),m->audio_vae ? m->audio_vae : "",Task(m->task),m->crisp_vae ? path(m->crisp_vae) : ""});
    });
}
void uc_destroy(uc_session* session){delete session;}
uc_status uc_clear(uc_session* session) {
    return boundary([&] {
        require(session,"null session");
        session->engine.clear();
    });
}
float uc_sparse_tau(const uc_result* r) {return r ? r->data.stats.sparse_tau : 0;}
const char* uc_sparse_reason(const uc_result* r) {return r ? r->data.stats.sparse_reason : nullptr;}
int uc_sparse_updates(const uc_result* r) {return r ? r->data.stats.sparse_updates : 0;}
double uc_sparse_retained_percent(const uc_result* r) {return r ? r->data.stats.sparse_retained_percent : 0;}
uc_status uc_generate(uc_session* session,const uc_request* r,uc_progress progress,void* user,uc_result** out) {
    if (out) *out=nullptr;
    return boundary([&] {
        require(session && r && out && r->abi_version==UC_ABI_VERSION,"invalid generation arguments or ABI");
        require(r->prompt && (r->media || !r->media_count) && (r->adapters || !r->adapter_count),"missing input");
        require(r->mode==UC_QUALITY || r->mode==UC_FAST,"mode is required and must be UC_QUALITY or UC_FAST");
        require(r->attention>=UC_DEFAULT_ATTENTION && r->attention<=UC_SAGE,"invalid attention");
        Request request{r->prompt,r->frames,r->height,r->width,r->seed,{}};
        request.bf16_video=toggle(r->bf16_video);
        for (int flag:{r->decode_audio,r->sparse_summaries,r->fast_sparse,r->integrated_turbo})
            require(flag==0 || flag==1,"invalid boolean setting");
        request.video_fusion=toggle(r->video_fusion);
        request.video_attention=Attention(r->video_attention);
        request.decode_audio=r->decode_audio;
        request.fp8_video_ffn=toggle(r->fp8_video_ffn);
        if (r->sparse_middle_tau!=UC_AUTO_MIDDLE_TAU)
            request.denoise.sparse_middle_tau=r->sparse_middle_tau;
        request.reuse_conditions=toggle(r->reuse_conditions);
        request.keep_layers=toggle(r->keep_layers);
        auto& options=request.denoise;
        options.sparse_keep_percent=r->sparse_keep_percent;
        options.sparse_tau=r->sparse_tau;
        options.sparse_summaries=r->sparse_summaries;
        options.sparse_start_step=r->sparse_start_step;
        options.fast_sparse=r->fast_sparse;
        options.mode=Mode(r->mode);
        options.steps=r->steps;
        options.video_shift=r->video_shift;
        options.audio_shift=r->audio_shift;
        options.condition_time=r->condition_time;
        options.attention=Attention(r->attention);
        options.prefetch=toggle(r->prefetch);
        options.fusion=toggle(r->fusion);
        options.graphs=toggle(r->graphs);
        options.fp8_fc2=toggle(r->fp8_fc2);
        options.reserve_bytes=r->reserve_bytes;
        options.max_device_blocks=r->max_device_blocks;
        options.integrated_turbo=r->integrated_turbo!=0;
        for (size_t i=0;i<r->adapter_count;++i) {
            auto& a=r->adapters[i];
            require(a.kind==UC_ORDINARY || a.kind==UC_REF_TURBO_V11 || a.kind==UC_CONFIRMED_ORDINARY,"invalid adapter type");
            options.adapters.push_back({path(a.path),AdapterKind(a.kind),a.strength,a.alpha});
        }
        std::vector<MediaReference> refs;
        for (size_t i=0;i<r->media_count;++i) {
            const auto& a=r->media[i];
            require(a.kind>=UC_FIRST && a.kind<=UC_AUDIO && (a.rgb || !a.rgb_bytes) &&
                    (a.pcm || !a.pcm_values),"invalid media kind or null input");
            if (a.kind==UC_FIRST || a.kind==UC_LAST) {
                auto& anchor=a.kind==UC_FIRST ? request.first : request.last;
                require(anchor.empty() && a.frames==1 && a.width==r->width && a.height==r->height &&
                        a.rgb_bytes && !a.pcm_values,"invalid or duplicate anchor");
                anchor={a.rgb,a.rgb_bytes};
            } else refs.push_back({ReferenceKind(a.kind),a.frames,a.height,a.width,
                                     {a.rgb,a.rgb_bytes},{a.pcm,a.pcm_values}});
        }
        request.references=refs;
        auto result=std::make_unique<uc_result>();
        result->data=session->engine.run(request,[&](Stage stage,int step,int count){
            return !progress || progress(user,uc_stage(stage),step,count)!=0;
        });
        *out=result.release();
    });
}
float uc_sparse_middle_tau(const uc_result* r) {return r ? r->data.stats.sparse_middle_tau : 0;}
const uint8_t* uc_rgb(const uc_result* r,size_t* bytes) {
    if (bytes) *bytes=r ? r->data.rgb.size() : 0;
    return r ? r->data.rgb.data() : nullptr;
}
const float* uc_pcm(const uc_result* r,size_t* values) {
    if (values) *values=r ? r->data.pcm.size() : 0;
    return r && !r->data.pcm.empty() ? r->data.pcm.data() : nullptr;
}
uc_stats uc_statistics(const uc_result* r) {
    if (!r) return {};
    auto& s=r->data.stats;
    return {s.layers.resident,s.layers.streamed,s.layers.slots,s.retained_blocks,s.uploaded_bytes,s.pinned_bytes,s.free_after_load,
            s.graph_launches,s.fp8_fc2,s.reused_conditions,s.reused_layers,uc_attention(s.attention)};
}
uc_execution_info uc_execution(const uc_result* r) {
    if (!r) return {};
    const auto& v=r->data.video_decode;
    return {v.path,v.reason,v.workspace_bytes,v.cudnn_attention,r->data.stats.pipelined_upload};
}
uc_condition_info uc_conditioning(const uc_result* r) {
    if (!r) return {};
    const auto& c=r->data.conditioning;
    return {c.text_prefetch,c.parallel_reference};
}
uc_pipeline_info uc_pipeline(const uc_result* r) {
    if (!r) return {};
    const auto& p=r->data.pipeline;
    return {p.reused_images,p.model_advised_bytes,p.decoder_advised_bytes,
            p.parallel_model,r->data.video_decode.parallel_weights};
}
void uc_release(uc_result* r){delete r;}
}
