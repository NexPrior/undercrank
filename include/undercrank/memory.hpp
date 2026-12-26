#pragma once

#include <cstddef>

namespace undercrank {

// All sizes in bytes. available includes any reusable arena owned by the caller.
// block is the maximum aligned footprint over all blocks in the stack.
struct MemoryBudget {
    std::size_t available;
    std::size_t reserve;
    std::size_t fixed;
    std::size_t workspace;
    std::size_t block;
    std::size_t blocks;
};

struct Residency {
    std::size_t resident;
    std::size_t streamed;
    std::size_t slots;
    std::size_t peak;
};

[[nodiscard]] Residency plan_residency(MemoryBudget budget, bool prefetch);

}  // namespace undercrank
