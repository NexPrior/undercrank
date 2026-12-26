#pragma once
#include "weights.hpp"

namespace undercrank {
// Planar stereo PCM to the posterior mean [2, ceil(samples/800), 32].
std::vector<float> encode_audio(const Checkpoint& weights,std::span<const float> pcm);

// Unstandardized stereo latents [2, frames, 32] to planar [2, frames*800].
// Left precedes right. Each channel has 32,000 samples per second.
std::vector<float> decode_audio(const Checkpoint& weights,std::span<const float> latents);
}
