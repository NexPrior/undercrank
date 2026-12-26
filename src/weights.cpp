#include <undercrank/weights.hpp>

#include <nlohmann/json.hpp>
#include <algorithm>
#include <bit>
#include <cstring>
#include <cstdint>
#include <limits>
#include <set>
#include <stdexcept>
#include <system_error>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace undercrank {
namespace {
using Json = nlohmann::json;
using Shape = std::vector<std::size_t>;
static_assert(std::endian::native == std::endian::little && sizeof(std::size_t) == 8);

void require(bool ok, const std::string& reason) {
    if (!ok) throw std::invalid_argument(reason);
}

Json parse(std::string_view raw) {
    require(!raw.empty() && raw.front() == '{' && raw.find('\0') == raw.npos, "invalid JSON object");
    std::vector<std::set<std::string>> keys;
    return Json::parse(raw, [&](int depth, Json::parse_event_t event, Json& value) {
        using Event = Json::parse_event_t;
        require(depth < 32, "JSON nesting limit");
        if (event == Event::object_start) keys.emplace_back();
        if (event == Event::object_end) keys.pop_back();
        if (event == Event::key)
            require(keys.back().insert(value.get<std::string>()).second, "duplicate JSON key");
        return true;
    });
}

std::size_t number(const Json& v) {
    require(v.is_number_unsigned(), "expected unsigned integer");
    return v.get<std::size_t>();
}

std::string canonical(std::string name) {
    constexpr std::string_view prefix = "model.diffusion_model.";
    if (name.starts_with(prefix)) name.erase(0, prefix.size());
    require(!name.empty(), "empty tensor name");
    return name;
}

// Translate the Diffusers and Transformers names without copying the payloads.
// Unfused Q/K/V and the reversed SwiGLU pair are packed at upload time.
std::string original_name(std::string key, bool dit) {
    if (!dit) {
        if (key.starts_with("model.language_model.")) key.erase(6, 15);
        else if (key.starts_with("model.visual.")) key.erase(0, 6);
        return key;
    }
    static constexpr std::pair<std::string_view, std::string_view> prefixes[] = {
        {"transformer_blocks.", "blocks."}, {"token_refiner.refiner_blocks.", "token_refiner.blocks."},
        {"proj_in.", "video_patch_proj."}, {"audio_proj_in.", "audio_patch_proj."},
        {"context_embedder.", "condition_proj."}, {"norm_out.norm.", "final_layer.norm."},
        {"norm_out.linear.", "final_layer.adaln_proj.linear."},
        {"proj_out.", "final_layer.video_out."}, {"audio_proj_out.", "final_layer.audio_out."}
    };
    for (auto [from, to] : prefixes) if (key.starts_with(from)) {
        key.replace(0, from.size(), to);
        break;
    }
    static constexpr std::pair<std::string_view, std::string_view> suffixes[] = {
        {".attn.norm_q.weight", ".attn.q_norm.weight"}, {".attn.norm_k.weight", ".attn.k_norm.weight"},
        {".attn.to_out.0.weight", ".attn.out_proj.weight"},
        {".ff.net.0.proj.weight", ".mlp.fc1.weight"}, {".ff.net.2.weight", ".mlp.fc2.weight"}
    };
    for (auto [from, to] : suffixes) if (key.ends_with(from)) {
        key.replace(key.size()-from.size(), from.size(), to);
        break;
    }
    return key;
}

Quant encoding(Json j) {
    if (j.value("format", "") == "float8_e4m3fn") {
        const bool full = j.value("full_precision_matrix_mult", false);
        j.erase("full_precision_matrix_mult");
        require(j.size() == 1, "unsupported FP8 settings");
        return full ? Quant::fp8_weight_only : Quant::fp8;
    }
    if (j.value("orig_dtype", "") == "torch.bfloat16") j.erase("orig_dtype");
    if (!j.value("convrot",false)) {
        const bool per_row=j.value("per_row",false);
        j.erase("convrot");
        j.erase("per_row");
        require(j == Json{{"format","int8_tensorwise"}}, "unsupported INT8 settings");
        return per_row ? Quant::int8_row : Quant::int8_tensor;
    }
    if (!j.contains("per_row")) j["per_row"] = true;
    require(j == Json{{"format", "int8_tensorwise"}, {"convrot", true},
                      {"convrot_groupsize", 256}, {"per_row", true}}, "unsupported quantization");
    return Quant::int8_convrot;
}
}  // namespace

struct Checkpoint::Mapping {
    const char* base;
    std::size_t size;
    explicit Mapping(const std::filesystem::path& path) {
        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
        if (fd < 0) throw std::system_error(errno, std::generic_category(), path.string());
        struct stat st{};
        if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 10) {
            close(fd);
            throw std::invalid_argument("invalid checkpoint file");
        }
        size = st.st_size;
        void* ptr = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        const int error = errno;
        close(fd);
        if (ptr == MAP_FAILED) throw std::system_error(error, std::generic_category(), "mmap");
        base = static_cast<const char*>(ptr);
    }
    ~Mapping() { munmap(const_cast<char*>(base), size); }
};

Checkpoint::~Checkpoint() = default;

Checkpoint::Checkpoint(const std::filesystem::path& path) {
    if (std::filesystem::is_directory(path)) {
        const auto dit = path / "diffusion_pytorch_model.safetensors.index.json";
        const auto text = path / "model.safetensors.index.json";
        original_dit_ = std::filesystem::is_regular_file(dit);
        require(original_dit_ != std::filesystem::is_regular_file(text), "expected one H3 shard index");
        Mapping index(original_dit_ ? dit : text);
        require(index.size <= 16000000, "shard index too large");
        auto doc = parse({index.base, index.size});
        const auto& names = doc.at("weight_map");
        require(names.is_object() && !names.empty(), "empty shard index");
        std::set<std::string> files;
        for (const auto& entry : names) {
            auto name = entry.get<std::string>();
            require(name.ends_with(".safetensors") && name.find_first_of("/\\") == name.npos &&
                    name.find(char(0)) == name.npos, "invalid shard filename");
            files.insert(name);
        }
        for (const auto& file : files) {
            require(std::filesystem::is_regular_file(path/file), "missing shard: " + file);
            auto& shard = shards_.emplace_back(std::make_unique<Checkpoint>(path/file));
            for (const auto& [key, view] : shard->tensors()) {
                require(names.contains(key) && names.at(key) == file, "unindexed or misplaced tensor: " + key);
                require(tensors_.emplace(original_name(key, original_dit_), view).second,
                        "duplicate normalized tensor: " + key);
            }
        }
        require(tensors_.size() == names.size(), "missing indexed tensor");
        return;
    }
    file_ = std::make_unique<Mapping>(path);
    std::uint64_t size;
    std::memcpy(&size, file_->base, sizeof(size));
    require(size <= 100000000 && size <= file_->size - 8, "bad header size");
    auto doc = parse({file_->base + 8, size});
    const std::size_t payload = file_->size - 8 - size;
    const auto data = reinterpret_cast<const std::byte*>(file_->base + 8 + size);
    std::vector<std::pair<std::size_t, std::size_t>> ranges;
    const std::map<std::string, std::size_t> widths = {
        {"BF16",2},{"F16",2},{"F32",4},{"F64",8},{"F8_E4M3",1},
        {"U8",1},{"I8",1},{"I16",2},{"I32",4},{"I64",8},{"BOOL",1}};
    for (const auto& [key, entry] : doc.items()) {
        if (key == "__metadata__") {
            require(entry.is_object(), "bad metadata");
            metadata_ = entry.get<decltype(metadata_)>();
            continue;
        }
        const auto name = canonical(key);
        const auto dtype = entry.at("dtype").get<std::string>();
        require(widths.contains(dtype), "unsupported dtype: " + dtype);
        auto expected = widths.at(dtype);
        Shape shape;
        const auto& dims = entry.at("shape");
        require(dims.is_array() && dims.size() <= 32, "invalid rank");
        for (const auto& dim : dims) {
            auto d = number(dim);
            require(!d || expected <= SIZE_MAX / d, "tensor size overflow");
            shape.push_back(d);
            expected *= d;
        }
        const auto& offsets = entry.at("data_offsets");
        require(offsets.is_array() && offsets.size() == 2, "invalid offsets");
        auto begin = number(offsets.at(0)), end = number(offsets.at(1));
        require(begin <= end && end <= payload && end - begin == expected, "bad extent: " + name);
        ranges.emplace_back(begin, end);
        require(tensors_.emplace(name, TensorView{dtype, shape, {data + begin, expected}}).second,
                "duplicate canonical key: " + name);
    }
    std::sort(ranges.begin(), ranges.end());
    std::size_t cursor = 0;
    for (auto [start, end] : ranges) {
        require(start == cursor, "checkpoint gap or overlap");
        cursor = end;
    }
    require(cursor == payload && !tensors_.empty(), "missing or extra tensor data");

    std::map<std::string, Quant> declared, embedded;
    if (auto it = metadata_.find("_quantization_metadata"); it != metadata_.end()) {
        auto info = parse(it->second);
        require(info.at("format_version") == "1.0" && info.at("layers").is_object(),
                "unsupported quantization version");
        for (const auto& [key, cfg] : info.at("layers").items())
            require(declared.emplace(canonical(key), encoding(cfg)).second, "duplicate quantization key");
    }
    constexpr std::string_view suffix = ".comfy_quant";
    for (const auto& [key, tensor] : tensors_) {
        if (!key.ends_with(suffix)) continue;
        require(tensor.dtype == "U8" && tensor.data.size() <= 65536, "bad layer descriptor");
        auto cfg = parse({reinterpret_cast<const char*>(tensor.data.data()), tensor.data.size()});
        embedded.emplace(key.substr(0, key.size() - suffix.size()), encoding(cfg));
    }
    if (!declared.empty() && !embedded.empty())
        require(declared == embedded, "conflicting quantization metadata");
    for (const auto& [key, q] : declared.empty() ? embedded : declared) {
        auto& weight = tensors_.at(key + ".weight");
        const auto& scale = at(key + ".weight_scale");
        require(weight.shape.size() == 2 && scale.dtype == "F32", "bad quantized layer: " + key);
        if (is_int8(q)) {
            const auto rows=weight.shape[0];
            const bool scalar=scale.shape.empty() || scale.shape==Shape{1};
            const bool by_row=scale.shape==Shape{rows,1} || scale.shape==Shape{rows};
            require(weight.dtype=="I8" && rows && weight.shape[1] &&
                    (q!=Quant::int8_convrot || weight.shape[1]%256==0) &&
                    (q==Quant::int8_tensor ? scalar : by_row), "bad INT8 shape: " + key);
        } else
            require(weight.dtype == "F8_E4M3" && scale.shape.empty(), "bad FP8 shape: " + key);
        weight.quant = q;
    }
    for (const auto& [key, tensor] : tensors_) {
        if (key.ends_with(".weight") && (tensor.dtype == "F8_E4M3" || tensor.dtype == "I8"))
            require(tensor.quant != Quant::none, "missing quantization metadata: " + key);
        if (key.ends_with(".weight_scale"))
            require(at(key.substr(0, key.size() - 6)).quant != Quant::none, "orphan scale: " + key);
    }
}

const TensorView& Checkpoint::at(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::invalid_argument("missing tensor: " + name);
    return it->second;
}

void Checkpoint::validate_pruned_h3() const { validate_h3_layout(false); }

void Checkpoint::validate_h3_layout(bool full) const {
    auto check = [&](const std::string& key, Shape dims, bool quantized = false) {
        const auto& t = at(key);
        require(t.shape == dims, "incorrect H3 shape: " + key);
        if (full) {
            bool fp32 = key.starts_with("time_embedder.") || key.find("_patch_proj.") != key.npos ||
                        key.find("_out.") != key.npos;
            require(t.dtype == (fp32 ? "F32" : "BF16"), "incorrect original dtype: " + key);
        } else if (quantized) require(t.quant != Quant::none, "missing H3 encoding: " + key);
        else require(t.dtype == "BF16" || t.dtype == "F16" || t.dtype == "F32", "bad dtype: " + key);
    };
    const std::size_t channels = full ? 2688 : 8;
    if (full) {
        check("time_embedder.linear_1.weight", {5376,256});
        check("time_embedder.linear_1.bias", {5376});
        check("time_embedder.linear_2.weight", {2688,5376});
        check("time_embedder.linear_2.bias", {2688});
    } else {
        check("adaln_t_table", {1025, 8});
        check("rope.inv_freq", {16});
    }
    check("condition_proj.weight", {5376, 5120});
    check("condition_proj.bias", {5376});
    for (int i = 0; i < 52; ++i) {
        bool main = i < 50;
        auto p = (main ? "blocks." : "token_refiner.blocks.") + std::to_string(main ? i : i - 50) + ".";
        if (full) {
            for (auto proj : {"q","k","v"}) check(p + "attn.to_" + proj + ".weight", {7168,5376});
        } else check(p + "attn.qkv_proj.weight", {21504,5376}, main);
        check(p + "attn.out_proj.weight", {5376,7168}, main);
        check(p + "mlp.fc1.weight", {28672,5376}, main);
        check(p + "mlp.fc2.weight", {5376,14336}, main);
        for (auto suffix : {"norm1.weight","norm2.weight"}) check(p + suffix, {5376});
        for (auto suffix : {"attn.q_norm.weight","attn.k_norm.weight"}) check(p + suffix, {128});
        if (main) {
            check(p + "adaln_proj.linear.weight", {96768,channels});
            check(p + "adaln_proj.linear.bias", {96768});
        }
    }
    check("token_refiner.final_norm.weight", {5376});
    check("final_layer.norm.weight", {5376});
    check("final_layer.adaln_proj.linear.weight", {10752,channels});
    check("final_layer.adaln_proj.linear.bias", {10752});
    for (auto width : {96u, 32u}) {
        const std::string modality = width == 96 ? "video" : "audio";
        check(modality + "_patch_proj.weight", {5376,width});
        check(modality + "_patch_proj.bias", {5376});
        check("final_layer." + modality + "_out.weight", {width,5376});
        check("final_layer." + modality + "_out.bias", {width});
    }
}

}  // namespace undercrank
