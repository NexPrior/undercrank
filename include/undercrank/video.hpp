#pragma once
#include <filesystem>
#include <cstddef>
#include <span>
#include <cstdint>
#include <vector>

namespace undercrank {
struct VideoGrid {
    int frames, height, width;
};
struct Tiles {
    int size=16;
    int overlap=4;
};
struct VideoDecodeStats {
    const char* path="none";
    const char* reason="not_decoded";
    std::size_t workspace_bytes=0; // shared weight staging and GPU RGB blending
    bool cudnn_attention=false;
    bool parallel_weights=false;
    int ffn_tiles=1; // maximum tiles grouped for the pointwise FFN
};

// Grid, tile size and overlap are in latent units. Input is THWC, C=24,
// already unstandardized. Returns model-space THWC floats, C=3.
std::vector<float> decode_video(const std::filesystem::path& directory, VideoGrid grid,
                                std::span<const float> latent,Tiles tiles={},bool bf16=false);
// Pixel grid in THWC RGB8. Result is standardized conditioning THWC, C=24.
std::vector<float> encode_video(const std::filesystem::path& directory,VideoGrid pixels,
                                std::span<const std::uint8_t> rgb,Tiles tiles={});
// Standardized THWC latent to float RGB THWC, clipped to [0,1].
std::vector<float> decode_crisp(const std::filesystem::path& weights,const std::filesystem::path& video_vae_dir,
                                VideoGrid grid,std::span<const float> latent,bool fp8_ffn=false);
int decoded_frames(int tokens);
} // namespace undercrank
