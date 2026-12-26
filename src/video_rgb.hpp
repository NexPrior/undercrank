#pragma once
#include <undercrank/video.hpp>

namespace undercrank::detail {
std::size_t rgb_workspace_bytes(VideoGrid,Tiles={});
// GPU blending is required on this path. Allocation errors propagate.
bool decode_rgb(const std::filesystem::path&,VideoGrid,std::span<const float>,Tiles,
                std::vector<std::uint8_t>&,bool use_sdpa=false,VideoDecodeStats* stats=nullptr,
                bool parallel_weights=false,bool fp8_ffn=false);
}
