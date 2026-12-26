#pragma once
#include "text.hpp"
#include <array>
#include <cstdint>

namespace undercrank {
struct VisionFeatures {
    int rows,cols;
    std::array<std::vector<float>,3> deep;
    std::vector<float> pooled;
};

// One RGB image or two consecutive RGB frames for a video token group.
using VisionObserver=std::function<void(const char*,std::span<const float>)>;
VisionFeatures encode_vision(const Checkpoint& ck,int height,int width,std::span<const std::uint8_t> pixels,
                             const VisionObserver& observe={});
std::vector<float> encode_condition(const Checkpoint& ck,std::span<const int> tokens,
                                    std::span<const VisionFeatures> vision,const TextObserver& observer={});
} // namespace undercrank
