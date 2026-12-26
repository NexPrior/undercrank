#pragma once
#include <undercrank/vision.hpp>
#include <undercrank/video.hpp>
#include <future>

namespace undercrank::detail {
std::size_t language_bytes(const Checkpoint&,std::size_t tokens,bool prefetch);
std::vector<float> language(const Checkpoint&,std::span<const int>,std::span<const VisionFeatures>,
                            const TextObserver&,bool prefetch);
std::vector<float> encode_tiles(const std::filesystem::path&,VideoGrid,std::span<const std::uint8_t>,
                                Tiles,std::future<void>* after_first);
} // namespace undercrank::detail
