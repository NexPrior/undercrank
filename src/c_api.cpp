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
    r.video_shift=12;
    r.audio_shift=3;
    r.condition_time=.999f;
    r.reserve_bytes=1ull<<30;
    r.max_device_blocks=50;
    return r;
}
uc_status uc_create(const uc_models* m,uc_session** session) {
    if (session) *session=nullptr;
    return boundary([&] {
        require(m && session && m->abi_version==UC_ABI_VERSION,"invalid session arguments or ABI");
        require(m->task==UC_FL2VA || m->task==UC_REF2VA,"invalid task");
        *session=new uc_session({path(m->tokenizer),path(m->text_encoder),path(m->transformer),
                                 path(m->video_vae),path(m->audio_vae),Task(m->task),m->crisp_vae ? path(m->crisp_vae) : ""});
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
static uc_status generate_impl(uc_session* session,const uc_request* r,int keep,float tau,int summaries,
                               int start_step,bool fast_sparse,
                               uc_progress progress,void* user,uc_result** out,
                               float middle_tau=0,bool fp8_video_ffn=false) {
    if (out) *out=nullptr;
    return boundary([&] {
        require(session && r && out && r->abi_version==UC_ABI_VERSION,"invalid generation arguments or ABI");
        require(r->prompt && (r->media || !r->media_count) && (r->adapters || !r->adapter_count),"missing input");
        require(r->mode>=UC_REFERENCE && r->mode<=UC_EXPERIMENTAL && r->attention>=UC_DEFAULT_ATTENTION &&
                r->attention<=UC_SAGE,"invalid mode or attention");
        Request request{r->prompt,r->frames,r->height,r->width,r->seed,{}};
        request.bf16_video=toggle(r->bf16_video);
        request.fp8_video_ffn=fp8_video_ffn;
        request.denoise.sparse_middle_tau=middle_tau;
        request.reuse_conditions=toggle(r->reuse_conditions);
        request.keep_layers=toggle(r->keep_layers);
        auto& options=request.denoise;
        require(keep>=0 && keep<=100 && (summaries==0 || summaries==1),"invalid sparse settings");
        options.sparse_keep_percent=keep;
        options.sparse_tau=tau;
        options.sparse_summaries=summaries;
        options.sparse_start_step=start_step;
        options.fast_sparse=fast_sparse;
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
            require(a.kind==UC_ORDINARY || a.kind==UC_REF_TURBO_V11,"invalid adapter type");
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
uc_status uc_generate_tuned(uc_session* session,const uc_request* r,int keep,float tau,int summaries,
                            int first,int automatic,float middle,int fp8,uc_progress progress,void* user,uc_result** out) {
    if (!r || (fp8!=0 && fp8!=1) || (automatic!=0 && automatic!=1) ||
        (first!=0 && first!=2 && first!=3) || !std::isfinite(tau) || tau<0 ||
        ((keep || tau) && r->mode!=UC_EXPERIMENTAL) || (keep && tau) ||
        !std::isfinite(middle) || middle<0 ||
        (middle && (r->steps!=8 || !(tau>0 || (r->mode==UC_FAST && automatic))))) {
        if(out) *out=nullptr;
        return boundary([]{throw std::invalid_argument("invalid tuned generation options");});
    }
    return generate_impl(session,r,keep,tau,summaries,first,automatic,progress,user,out,middle,fp8);
}
uc_status uc_generate(uc_session* session,const uc_request* r,uc_progress progress,void* user,uc_result** out) {
    return generate_impl(session,r,0,0,1,0,true,progress,user,out);
}
uc_status uc_generate_fast_from(uc_session* session,const uc_request* r,int start_step,
                                uc_progress progress,void* user,uc_result** out) {
    if (!r || r->mode!=UC_FAST || (start_step!=2 && start_step!=3)) {
        if (out) *out=nullptr;
        return boundary([]{throw std::invalid_argument("expected fast mode and start step 2 or 3");});
    }
    return generate_impl(session,r,0,0,1,start_step,true,progress,user,out);
}
uc_status uc_generate_sparse(uc_session* session,const uc_request* r,int keep,int summaries,
                             uc_progress progress,void* user,uc_result** out) {
    return generate_impl(session,r,keep,0,summaries,3,false,progress,user,out);
}
uc_status uc_generate_sparse_dynamic(uc_session* session,const uc_request* r,float tau,int summaries,
                                     uc_progress progress,void* user,uc_result** out) {
    return uc_generate_sparse_dynamic_from(session,r,tau,summaries,3,progress,user,out);
}
uc_status uc_generate_sparse_dynamic_from(uc_session* session,const uc_request* r,float tau,int summaries,
                                          int start_step,uc_progress progress,void* user,uc_result** out) {
    if (!std::isfinite(tau) || tau<=0 || (start_step!=2 && start_step!=3)) {
        if(out) *out=nullptr;
        return boundary([]{throw std::invalid_argument("expected positive finite tau and start step 2 or 3");});
    }
    return generate_impl(session,r,0,tau,summaries,start_step,false,progress,user,out);
}
const uint8_t* uc_rgb(const uc_result* r,size_t* bytes) {
    if (bytes) *bytes=r ? r->data.rgb.size() : 0;
    return r ? r->data.rgb.data() : nullptr;
}
const float* uc_pcm(const uc_result* r,size_t* values) {
    if (values) *values=r ? r->data.pcm.size() : 0;
    return r ? r->data.pcm.data() : nullptr;
}
uc_stats uc_statistics(const uc_result* r) {
    if (!r) return {};
    auto& s=r->data.stats;
    return {s.layers.resident,s.layers.streamed,s.layers.slots,s.uploaded_bytes,s.pinned_bytes,s.free_after_load,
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
