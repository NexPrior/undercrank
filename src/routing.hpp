#pragma once
#include <undercrank/generate.hpp>
#include <cmath>
#include <stdexcept>
#include <string>

namespace undercrank::detail {
inline bool active(Toggle flag,bool preferred) {
    if (flag==Toggle::automatic) return preferred;
    if (flag==Toggle::on || flag==Toggle::off) return flag==Toggle::on;
    throw std::invalid_argument("invalid feature switch");
}

inline void validate_mode(Mode mode) {
    if (mode!=Mode::quality && mode!=Mode::fast)
        throw std::invalid_argument("mode is required and must be quality or fast");
}

struct DecoderOptions {
    bool reduced, gpu_rgb, fp8_ffn, cudnn;
};
inline DecoderOptions decoder_options(const Request& r,bool crisp) {
    const bool cudnn=r.video_attention==Attention::cudnn;
    if (!cudnn && r.video_attention!=Attention::automatic && r.video_attention!=Attention::native)
        throw std::invalid_argument("video attention must be automatic, native or cuDNN");
    const auto mode=r.denoise.mode;
    const bool reduced=active(r.bf16_video,crisp || cudnn || r.fp8_video_ffn==Toggle::on ||
                              r.video_fusion==Toggle::on || mode==Mode::fast);
    const bool blend=active(r.video_fusion,true);
    const bool gpu_rgb=reduced && !crisp && blend;
    if (crisp && !reduced) throw std::invalid_argument("CrispVAE requires BF16 decoding");
    if (!gpu_rgb && (cudnn || r.video_fusion==Toggle::on))
        throw std::invalid_argument("cuDNN video attention and GPU blending need the standard BF16 GPU decoder");
    const bool fp8=active(r.fp8_video_ffn,mode==Mode::fast);
    if (fp8 && !crisp && !gpu_rgb)
        throw std::invalid_argument("FP8 video FFN needs BF16 GPU decoding, or set fp8_video_ffn=false");
    return {reduced,gpu_rgb,fp8,cudnn || (r.video_attention==Attention::automatic && gpu_rgb && mode==Mode::fast)};
}

struct Routing {
    float tau;
    int keep;
    const char* reason;
    float middle_tau=0;
    bool middle_step(int update) const {
        return middle_tau>0 && update>=4 && update<=7;
    }
    bool active() const { return tau>0 || keep>0; }
};

inline bool explicit_sparse(const DenoiseOptions& o) {
    return o.sparse_tau!=0 || o.sparse_keep_percent!=0;
}
inline void validate_sparse(const DenoiseOptions& o) {
    if (!std::isfinite(o.sparse_tau) || o.sparse_tau<0 || o.sparse_keep_percent<0 ||
        o.sparse_keep_percent>100 || (o.sparse_tau && o.sparse_keep_percent))
        throw std::invalid_argument("choose a positive sparse_tau or sparse_keep_percent in 1..100");
    if (o.sparse_start_step<0 || o.sparse_start_step>o.steps)
        throw std::invalid_argument("sparse start is outside the schedule");
    bool preset=o.mode==Mode::fast && o.fast_sparse;
    if (o.sparse_start_step && !explicit_sparse(o) && !preset)
        throw std::invalid_argument("sparse_start_step requires sparse attention");
    const float middle=o.sparse_middle_tau.value_or(0);
    if (middle!=0 && (!std::isfinite(middle) || middle<0 ||
        o.sparse_keep_percent || (!o.sparse_tau && !preset) || o.steps<4 || o.first_sparse_step()>7))
        throw std::invalid_argument("sparse_middle_tau needs dynamic routing during updates 4 through 7");
    if (explicit_sparse(o) && o.first_sparse_step()>o.steps)
        throw std::invalid_argument("set sparse_start_step=1 for a single sparse update");
    if ((explicit_sparse(o) || (preset && o.first_sparse_step()<=o.steps)) && (o.fusion==Toggle::off ||
        (o.attention!=Attention::automatic && o.attention!=Attention::sage)))
        throw std::invalid_argument("sparse attention requires fused Sage, disable sparse routing to use another backend");
}

inline Attention denoiser_attention(const DenoiseOptions& opt) {
    validate_mode(opt.mode);
    validate_sparse(opt);
    if (opt.attention==Attention::automatic)
        return opt.mode==Mode::fast || explicit_sparse(opt) ? Attention::sage : Attention::cudnn;
    if (opt.attention!=Attention::sage && opt.attention!=Attention::cudnn && opt.attention!=Attention::native)
        throw std::invalid_argument("unknown attention backend");
    return opt.attention;
}
void require_backends(Attention denoiser,bool video_cudnn);

// Weight format, adapters and sampling shifts do not select a routing policy.
inline Routing routing(const DenoiseOptions& opt,bool tma,bool fusion,bool observing,bool video_suffix) {
    validate_sparse(opt);
    const bool manual=explicit_sparse(opt);
    if (!manual && (opt.mode!=Mode::fast || !opt.fast_sparse)) return {0,0,"disabled"};
    if (opt.first_sparse_step()>opt.steps) {
        return {0,0,"no_steps_after_warmup"};
    }
    if (observing) throw std::invalid_argument("sparse attention cannot run with a layer observer");
    if (!fusion) throw std::invalid_argument("sparse attention requires fusion");
    if (!tma) throw std::invalid_argument("sparse attention needs SM120 Sage TMA and 1024..131072 rows, disable sparse routing to use dense attention");
    if (!video_suffix) throw std::invalid_argument("sparse attention requires a complete 128-row query group in the generated video suffix");
    if (manual) return {opt.sparse_tau,opt.sparse_keep_percent,opt.sparse_tau?"dynamic":"fixed",
                        opt.sparse_middle_tau.value_or(0)};
    const bool middle=opt.steps>=4 && opt.first_sparse_step()<=7;
    return {1.3f,0,"fast",middle ? opt.sparse_middle_tau.value_or(1.5f) : 0.f};
}
} // namespace undercrank::detail
