#pragma once
#include <span>
#include <vector>

namespace undercrank {

// Spatial sizes refer to the latent grid before 2x2 patchification.
// Audio length is per channel. The two channels are consecutive.
struct Geometry { int frames, height, width, audio; };
struct Position { float t, h, w; };
enum class ReferenceKind { first, last, image, video, audio };
struct Reference { ReferenceKind kind; Geometry size; };
struct PackedLayout {
    std::vector<Position> positions;
    std::vector<int> tags, video, audio;
    int text_rows, fixed_video, fixed_audio;
    int rows() const { return static_cast<int>(positions.size()); }
};

// Tags of text encoder rows may be 0 (vision) or 1 (text).
PackedLayout pack(Geometry target, std::span<const int> text_tags,
                  std::span<const Reference> references = {});
} // namespace undercrank
