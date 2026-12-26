#pragma once
#include <undercrank/video.hpp>

namespace undercrank::detail {
std::size_t video_decode_bytes(const std::filesystem::path&,VideoGrid,bool reduced,bool gpu_rgb,bool cudnn,bool fp8);
// Validates the latent grid and counts the simultaneously live backbone tensors.
std::size_t crisp_backbone_bytes(VideoGrid);
std::size_t crisp_decode_bytes(const std::filesystem::path&,VideoGrid);
std::size_t rgb_workspace_bytes(VideoGrid,Tiles={});
// GPU blending is required on this path. Allocation errors propagate.
bool decode_rgb(const std::filesystem::path&,VideoGrid,std::span<const float>,Tiles,
                std::vector<std::uint8_t>&,bool sdpa=false,VideoDecodeStats* stats=nullptr,
                bool parallel_weights=false,bool fp8_ffn=false);
}
