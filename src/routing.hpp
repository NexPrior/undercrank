#pragma once
#include <undercrank/denoise.hpp>
#include <cmath>
#include <stdexcept>

namespace undercrank::detail {
struct Routing {
    float tau;
    int keep;
    const char* reason;
    bool active() const { return tau>0 || keep>0; }
};

// The automatic preset only covers the tested eight-update Ref2VA adapter.
// Explicit experimental settings must run as requested or fail.
inline Routing base_routing(const DenoiseOptions& opt,bool int8_stack,bool tma,bool fusion,
                       bool observing,bool video_suffix) {
    const bool explicit_route=opt.sparse_tau!=0 || opt.sparse_keep_percent!=0;
    const int first=opt.first_sparse_step();
    const bool preset=opt.mode==Mode::fast && opt.fast_sparse;
    if (first!=3 && first!=2)
        throw std::invalid_argument("first sparse step must be 2 or 3");
    if (opt.sparse_start_step==2 && !preset && !(opt.sparse_tau>0))
        throw std::invalid_argument("step two requires dynamic attention");
    if (explicit_route) {
        if (!std::isfinite(opt.sparse_tau) || opt.sparse_tau<0 || opt.sparse_keep_percent<0 ||
            opt.sparse_keep_percent>100 || (opt.sparse_tau && opt.sparse_keep_percent))
            throw std::invalid_argument("choose a positive sparse_tau or sparse_keep_percent in 1..100");
        if (opt.mode!=Mode::experimental || opt.steps<3 || !int8_stack || !tma ||
            !fusion || observing || !video_suffix)
            throw std::invalid_argument("sparse attention needs experimental, fused INT8 Sage TMA, "
                                        "a generated video suffix and >=3 steps");
        return {opt.sparse_tau,opt.sparse_keep_percent,opt.sparse_tau?"dynamic":"fixed"};
    }
    if (!preset) return {0,0,"disabled"};
    if (!opt.sparse_summaries) throw std::invalid_argument("fast sparse attention requires summaries");
    if (opt.attention!=Attention::automatic) return {0,0,"explicit_attention"};
    if (observing) return {0,0,"observer"};
    if (!fusion) return {0,0,"fusion_off"};
    if (!int8_stack) return {0,0,"not_int8"};
    if (opt.steps!=8 || opt.video_shift!=6 || opt.audio_shift!=3 || opt.condition_time!=.999f ||
        opt.integrated_turbo || opt.adapters.size()!=1 ||
        opt.adapters.front().kind!=AdapterKind::ref_turbo_v11 || opt.adapters.front().strength!=1)
        return {0,0,"other_schedule_or_adapter"};
    if (!tma) return {0,0,"tma_unavailable"};
    if (!video_suffix) return {0,0,"unsupported_video_layout"};
    return {1.3f,0,"fast_ref_turbo"};
}
inline Routing routing(const DenoiseOptions& opt,bool int8_stack,bool tma,bool fusion,
                       bool observing,bool video_suffix) {
    auto route=base_routing(opt,int8_stack,tma,fusion,observing,video_suffix);
    float middle=opt.sparse_middle_tau;
    if (middle!=0 && (!std::isfinite(middle) || middle<0 || opt.steps!=8 || !route.tau))
        throw std::invalid_argument("sparse_middle_tau requires positive finite tau and active dynamic routing for 8 steps");
    return route;
}
} // namespace undercrank::detail
