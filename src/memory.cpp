#include <undercrank/memory.hpp>
#include <algorithm>
#include <stdexcept>

namespace undercrank {

Residency plan_residency(MemoryBudget b, bool prefetch) {
    if (!b.block || !b.blocks) throw std::invalid_argument("empty block stack");
    auto free = b.available;
    for (auto cost : {b.reserve, b.fixed, b.workspace}) {
        if (cost > free) throw std::length_error("fixed memory exceeds GPU budget");
        free -= cost;
    }
    const auto capacity = std::min(b.blocks, free / b.block);
    if (!capacity) throw std::length_error("no space for one GPU block");
    if (capacity < b.blocks && prefetch && capacity < 2)
        throw std::invalid_argument("prefetch requires two transfer slots, increase max_device_blocks or disable prefetch");
    const auto slots = capacity == b.blocks ? 0u : (prefetch ? 2u : 1u);
    const auto resident = capacity - slots;
    return {resident, b.blocks - resident, slots,
            b.available - b.reserve - free + capacity * b.block};
}

}  // namespace undercrank
