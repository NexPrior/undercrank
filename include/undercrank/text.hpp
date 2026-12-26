#pragma once
#include "weights.hpp"
#include <functional>

namespace undercrank {
using TextObserver = std::function<void(int,std::span<const float>)>;
// Text-only conditioning. Result is [tokens, 5120] after 50 decoder blocks,
// before final normalization. No language-model output head is needed.
std::vector<float> encode_text(const Checkpoint& ck,std::span<const int> tokens,
                               const TextObserver& observer = {});
}
