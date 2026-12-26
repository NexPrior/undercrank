#pragma once
#include <cstdint>
#include <vector>

namespace undercrank::detail {
// Each request owns one subsequence counter, advanced once per draw.
struct Noise {
    std::uint64_t seed,offset=0;
    std::vector<float> draw(std::size_t n);
};
}
