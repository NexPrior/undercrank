#pragma once
#include <filesystem>
#include <memory>
#include <string_view>
#include <vector>

namespace undercrank {
class Tokenizer {
    struct Impl;
    std::shared_ptr<const Impl> impl_;
public:
    explicit Tokenizer(const std::filesystem::path& tokenizer_json);
    // Raw Qwen3-VL text, with no chat template, padding, BOS or EOS.
    std::vector<int> encode(std::string_view utf8) const;
};
}
