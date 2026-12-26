#pragma once
#include "denoise.hpp"
#include "video.hpp"
#include <cstdint>
#include <stdexcept>

namespace undercrank {

enum class Task { fl2va, ref2va };

struct Models {
    std::filesystem::path tokenizer_json, text_checkpoint, transformer, video_vae_dir, audio_vae_dir;
    Task task=Task::fl2va;
    std::filesystem::path crisp_vae{};
};

struct Cancelled : std::runtime_error {
    Cancelled() : std::runtime_error("generation cancelled") {}
};

enum class Stage { text, noise, denoise, video, audio, complete };
using Progress = std::function<bool(Stage,int,int)>;

struct MediaReference {
    ReferenceKind kind;
    int frames=0,height=0,width=0;
    std::span<const std::uint8_t> rgb{}; // THWC, 24 fps
    std::span<const float> pcm{};        // planar stereo, 32000 Hz
};

struct Request {
    std::string prompt;
    int frames, height, width;
    std::uint64_t seed;
    DenoiseOptions denoise;
    // Optional RGB8 HWC keyframes, already cropped to the requested canvas.
    std::span<const std::uint8_t> first{},last{};
    std::span<const MediaReference> references{};
    Toggle bf16_video=Toggle::automatic;
    Toggle reuse_conditions=Toggle::automatic, keep_layers=Toggle::automatic;
    // Video-only output still uses joint denoising. Skip PCM decoding and Stage::audio.
    bool decode_audio=true;
    Toggle video_fusion=Toggle::automatic;
    Attention video_attention=Attention::automatic;
    Toggle fp8_video_ffn=Toggle::automatic; // Video decoder FFNs only.
};

struct ConditionStats {
    bool text_prefetch=false, parallel_reference=false;
};

struct PipelineStats {
    std::size_t reused_images=0;
    std::size_t model_advised_bytes=0,decoder_advised_bytes=0;
    bool parallel_model=false;
};

struct Result {
    // RGB uint8 [frames, height, width, 3] at 24 fps, planar stereo float32
    // [2, samples] at 32000 Hz. Audio length is rounded on the 40 Hz grid.
    std::vector<std::uint8_t> rgb;
    std::vector<float> pcm;
    DenoiseStats stats;
    VideoDecodeStats video_decode;
    ConditionStats conditioning;
    PipelineStats pipeline;
};

// Use one session per worker on a fixed CUDA device. Model files are immutable
// for its lifetime. The last condition and resident main layers can be cached.
class Session {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    explicit Session(Models models);
    Session(const Session&)=delete;
    Session& operator=(const Session&)=delete;
    ~Session();
    Result run(const Request& request,const Progress& progress={});
    void clear();
};

Geometry geometry(int frames,int height,int width);
Result generate(const Models& models,const Request& request,const Progress& progress={});

} // namespace undercrank
