#pragma once
#include "layout.hpp"
#include "adapter.hpp"
#include "memory.hpp"
#include "weights.hpp"
#include <functional>
#include <optional>

namespace undercrank {
enum class Mode { quality=1, fast };
enum class Attention { automatic, native, cudnn, sage };
enum class Toggle { automatic, off, on };
struct DenoiseOptions {
    int steps = 36;
    float video_shift = 12, audio_shift = 3;
    float condition_time = .999f;
    std::size_t reserve_bytes = 1ull<<30;
    // Zero plans placement from free VRAM. 1..50 fixes device capacity including transfer slots.
    int max_device_blocks = 0;
    std::function<void(int)> on_step;
    std::vector<Adapter> adapters;
    bool integrated_turbo=false;
    Mode mode{}; // Required. Zero is invalid.
    Attention attention=Attention::automatic;
    Toggle fusion=Toggle::automatic;
    // Fixed fraction of eligible 64-key video tiles, in percent.
    int sparse_keep_percent=0;
    bool sparse_summaries=true;
    Toggle graphs=Toggle::automatic, prefetch=Toggle::automatic, fp8_fc2=Toggle::automatic;
    // Positive values select by mean + tau * standard deviation.
    // At most one of sparse_tau and sparse_keep_percent may be nonzero.
    float sparse_tau=0;
    // Fast uses dynamic sparse attention from step 2, regardless of checkpoint or sampler.
    bool fast_sparse=true;
    // One-based override. Zero starts at step 2.
    int sparse_start_step=0;
    // Unset follows the preset. Zero disables the override on updates 4-7.
    std::optional<float> sparse_middle_tau;
    int first_sparse_step() const {
        return sparse_start_step ? sparse_start_step : 2;
    }
};

struct DenoiseStats {
    Residency layers;
    std::size_t uploaded_bytes;
    Attention attention=Attention::native;
    int graph_launches=0, sparse_updates=0;
    bool fp8_fc2=false;
    std::size_t pinned_bytes=0;
    bool reused_conditions=false, reused_layers=false;
    std::size_t free_after_load=0;
    std::size_t retained_blocks=0; // Session cache after planning for decode.
    // First update uploads each resident layer once while earlier layers run.
    bool pipelined_upload=false;
    double sparse_retained_percent=0;
    float sparse_tau=0;
    const char* sparse_reason="disabled";
    float sparse_middle_tau=0;
};

// Synchronous single-sample inference. Embeddings and latents are contiguous
// host floats, in modality order, including any leading conditioning rows.
// The observer sees temporary host data and may throw to cancel.
using Observer = std::function<void(int, const std::string&, std::span<const float>)>;
DenoiseStats denoise(const Checkpoint& weights, const PackedLayout& layout,
                     std::span<const float> text, std::span<float> video, std::span<float> audio,
                     DenoiseOptions options, const Observer& observer = {});
} // namespace undercrank
