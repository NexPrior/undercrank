#pragma once

#include <cstddef>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace undercrank {

enum class Quant { none, fp8, fp8_weight_only, int8_convrot, int8_row, int8_tensor };

constexpr bool is_int8(Quant q) {
    return q==Quant::int8_convrot || q==Quant::int8_row || q==Quant::int8_tensor;
}

struct TensorView {
    std::string dtype;
    std::vector<std::size_t> shape;
    std::span<const std::byte> data;
    Quant quant = Quant::none;
};

// Views refer to a read-only mapping and must not outlive the checkpoint.
class Checkpoint {
    struct Mapping;
    std::unique_ptr<Mapping> file_;
    std::vector<std::unique_ptr<Checkpoint>> shards_;
    bool original_dit_ = false;
    void validate_h3_layout(bool full) const;
    std::map<std::string, TensorView, std::less<>> tensors_;
    std::map<std::string, std::string> metadata_;
public:
    explicit Checkpoint(const std::filesystem::path& path);
    ~Checkpoint();
    const auto& tensors() const { return tensors_; }
    const auto& metadata() const { return metadata_; }
    const TensorView& at(const std::string& name) const;
    bool original_dit() const { return original_dit_; }
    bool original_text() const { return !shards_.empty() && !original_dit_; }
    void validate_pruned_h3() const;
    void validate_h3() const { validate_h3_layout(original_dit_); }
};

}  // namespace undercrank
