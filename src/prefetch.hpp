#pragma once
#include <undercrank/weights.hpp>
#include <algorithm>
#include <cstdint>
#include <cerrno>
#include <system_error>
#include <sys/mman.h>
#include <unistd.h>

namespace undercrank::detail {
// Advisory only. Count requested tensor bytes accepted by the OS, not disk I/O.
// Split large views to avoid the per-call readahead limit on Linux.
inline std::size_t advise_pages(const TensorView& tensor) {
    const auto page=sysconf(_SC_PAGESIZE);
    if (tensor.data.empty()) return 0;
    if (page<=0) throw std::runtime_error("cannot determine page size for prefetch");
    const auto begin=reinterpret_cast<std::uintptr_t>(tensor.data.data());
    const auto end=begin+tensor.data.size();
    std::size_t accepted=0;
    for (auto addr=begin-begin%page;addr<end;) {
        auto next=addr+std::min<std::size_t>(end-addr,2u<<20);
        if (madvise(reinterpret_cast<void*>(addr),next-addr,MADV_WILLNEED)!=0)
            throw std::system_error(errno,std::generic_category(),"model page prefetch");
        accepted+=next-std::max(addr,begin);
        addr=next;
    }
    return accepted;
}

struct PreparedStack {
    Checkpoint model;
    std::vector<std::unique_ptr<Checkpoint>> adapters;
    std::size_t advised=0;
    explicit PreparedStack(const std::filesystem::path& path):model(path) {}
};
std::size_t prefetch_decoder(const std::filesystem::path& directory);
} // namespace undercrank::detail
