#pragma once
#include "weights.hpp"

namespace undercrank {
enum class AdapterKind { ordinary, ref_turbo_v11, confirmed_ordinary };
struct Adapter {
    std::filesystem::path path;
    AdapterKind kind=AdapterKind::ordinary;
    float strength=1;
    // Zero selects the file alpha, or rank for ordinary files without alpha.
    float alpha=0;
};
struct AdapterInfo {
    int projections;
    std::size_t device_bytes;
};
AdapterInfo inspect_adapter(const Adapter& adapter);
bool has_baked_turbo(const Checkpoint& model);
} // namespace undercrank
