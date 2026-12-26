#pragma once

#include "routing.hpp"
#include <undercrank/gpu.hpp>
#include <algorithm>
#include <limits>
#include <span>

namespace undercrank::detail {

constexpr std::size_t main_blocks=50;

// Release only a suffix before a new phase. This is an estimate for cache
// retention, never permission to retry a failed allocation.
template<class Layers>
void make_room(Layers& layers,std::size_t available,std::size_t needed) {
    if (available>=needed) return;
    auto deficit=needed-available;
    while (deficit && !layers.empty()) {
        deficit-=std::min(deficit,layers.back().bytes());
        layers.pop_back();
    }
}

inline void validate_placement(const DenoiseOptions& o) {
    if (o.max_device_blocks<0 || o.max_device_blocks>int(main_blocks))
        throw std::invalid_argument("max_device_blocks must be 0 (automatic) or 1..50");
    if (o.graphs==Toggle::on && o.max_device_blocks && o.max_device_blocks<int(main_blocks))
        throw std::invalid_argument("forced graph capture requires all blocks resident");
    if (o.prefetch==Toggle::on && o.max_device_blocks==1)
        throw std::invalid_argument("forced prefetch requires two transfer slots");
}

struct StackPlan {
    Residency layers;
    std::size_t cached;
    bool graphs, pipeline;
};

// Called after live workspaces and adapters have been allocated. Free memory
// excludes the cached prefix. Each retained block already owns its device
// storage, so only new allocations need the conservative per-block bound.
inline StackPlan plan_stack(const DenoiseOptions& o, std::size_t available, std::size_t block,
                            std::span<const std::size_t> prefix, bool original, bool observing) {
    validate_placement(o);
    if (!block || block>std::numeric_limits<std::size_t>::max()/main_blocks || prefix.size()>main_blocks)
        throw std::invalid_argument("invalid stack memory geometry");
    auto cached=prefix.size();
    while (cached && available<o.reserve_bytes) {
        const auto bytes=prefix[--cached];
        if (bytes>std::numeric_limits<std::size_t>::max()-available)
            throw std::length_error("cached block size overflow");
        available+=bytes;
    }
    if (available<o.reserve_bytes)
        throw std::length_error("insufficient VRAM for the requested reserve");
    const auto fits=cached+std::min(main_blocks-cached,(available-o.reserve_bytes)/block);
    const auto capacity=o.max_device_blocks ? std::size_t(o.max_device_blocks) : fits;
    if (!capacity || capacity>fits)
        throw std::length_error("insufficient VRAM for "+std::to_string(std::max<std::size_t>(1,capacity))+
                                " device blocks, "+std::to_string(fits)+" fit after reserve");
    const bool full=capacity==main_blocks;
    const bool prefetch=active(o.prefetch,capacity>=2);
    const bool graphs=active(o.graphs,full && !original && !observing && o.steps>=3);
    if (graphs && !full) throw std::invalid_argument("forced graph capture requires all blocks resident");
    if (graphs && original) throw std::invalid_argument("original H3 uses step-specific AdaLN pointers, disable CUDA graphs");
    if (graphs && observing) throw std::invalid_argument("layer traces require disabling CUDA graphs");
    auto layers=plan_residency({capacity*block,0,0,0,block,main_blocks},prefetch);
    // A forced graph captures the first update too, so its weights must be ready.
    const bool pipeline=full && prefetch && !observing && o.graphs!=Toggle::on && cached<main_blocks;
    return {layers,std::min(cached,capacity),graphs,pipeline};
}

// Commit once. A failed pin or device allocation must reach the caller.
template<class Load, class Pin>
void allocate_stack(const StackPlan& plan, Load load, Pin pin) {
    if (plan.layers.slots==2 || plan.pipeline) pin();
    for (auto i=plan.cached;i<plan.layers.resident+plan.layers.slots;++i) load(i);
}
} // namespace undercrank::detail
