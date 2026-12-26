#pragma once

#include <undercrank/denoise.hpp>
#include <undercrank/gpu.hpp>

namespace undercrank::detail {

// Only handle allocator failures before the first step. Shape, file and
// execution errors must not be mistaken for a request to use less memory.
template<class Load, class Pin>
Residency allocate_stack(MemoryBudget budget, bool prefetch, Toggle graphs,
                         Toggle pinned, Load load, Pin pin) {
    auto plan=plan_residency(budget,prefetch);
    if (plan.slots && graphs==Toggle::on)
        throw std::invalid_argument("forced graph capture requires all blocks resident");
    for (std::size_t i=0;i<plan.resident+plan.slots;++i) {
        try { load(i); }
        catch (const AllocationFailure&) {
            if (!i || graphs==Toggle::on) throw;
            // Retain each complete layer, including the initial contents of
            // the streaming slots. An incomplete layer was destroyed by load.
            budget.available=budget.reserve+budget.fixed+budget.workspace+i*budget.block;
            plan=plan_residency(budget,prefetch);
            break;
        }
    }
    if (plan.slots==2) {
        try { pin(); }
        catch (const AllocationFailure&) {
            if (pinned==Toggle::on) throw;
            plan=plan_residency(budget,false);
        }
    }
    return plan;
}
} // namespace undercrank::detail
