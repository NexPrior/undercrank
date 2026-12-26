#pragma once
#include <undercrank/layout.hpp>
#include <algorithm>
#include <array>

namespace undercrank::detail {
// Indices 0..2 are the existing video, text and audio tags. A fixed
// reference uses its own time but retains its original modulation tag.
inline std::vector<unsigned char> row_kinds(const PackedLayout& p) {
    std::vector<unsigned char> kinds(p.tags.begin(),p.tags.end());
    for (int i=0;i<p.fixed_video;++i) kinds[p.video[i]]=3;
    for (int i=0;i<p.fixed_audio;++i) kinds[p.audio[i]]=4;
    return kinds;
}

struct StepInputs {
    int id[5]{};
    float curves[32]{};
};

inline std::vector<float> step_levels(const PackedLayout& p,float tv,float ta,float condition) {
    std::vector<float> levels{tv,ta};
    if (p.fixed_video) levels.push_back(std::max(tv,condition));
    if (p.fixed_audio) levels.push_back(1.f);
    std::sort(levels.begin(),levels.end());
    levels.erase(std::unique(levels.begin(),levels.end()),levels.end());
    return levels;
}

inline void step_ids(StepInputs& out,const PackedLayout& p,const std::vector<float>& levels,
                     float tv,float ta,float condition) {
    auto base=[&](float t) { return int(std::find(levels.begin(),levels.end(),t)-levels.begin())*3; };
    out.id[0]=base(tv);
    out.id[1]=base(tv)+1;
    out.id[2]=base(ta)+2;
    if (p.fixed_video) out.id[3]=base(std::max(tv,condition));
    if (p.fixed_audio) out.id[4]=base(1.f)+2;
}

// Graph captures keep the same destination pointers across updates.
static __global__ void select_step(const unsigned char* kinds,int n,const StepInputs* step,
                                   int* ids,float* times) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) ids[i]=step->id[kinds[i]];
    if (i<32) times[i]=step->curves[i];
}
} // namespace undercrank::detail
