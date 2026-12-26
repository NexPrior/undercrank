#pragma once
#include <barrier>
#include <cstddef>
#include <cstring>
#include <thread>
#include <vector>

namespace undercrank::detail {
// Split the CPU copy into disjoint ranges. The caller participates and waits
// for every range to finish before submitting a DMA from the pinned slot.
class ParallelCopy {
    static constexpr int workers=4;
    std::barrier<> sync{workers};
    std::vector<std::thread> threads;
    const std::byte* src=nullptr;
    std::byte* dst=nullptr;
    std::size_t bytes=0;
    void part(int index) {
        auto begin=bytes*index/workers;
        auto end=bytes*(index+1)/workers;
        std::memcpy(dst+begin,src+begin,end-begin);
    }
    void stop() {
        src=nullptr;
        for (int i=int(threads.size());i<workers-1;++i) sync.arrive_and_drop();
        sync.arrive_and_wait();
        for (auto& thread:threads) thread.join();
    }
public:
    ParallelCopy() {
        try {
            for (int i=1;i<workers;++i) threads.emplace_back([this,i] {
                for (;;) {
                    sync.arrive_and_wait();
                    if (!src) return;
                    part(i);
                    sync.arrive_and_wait();
                }
            });
        } catch (...) { stop(); throw; }
    }
    ~ParallelCopy() { stop(); }
    void run(void* to,const std::byte* from,std::size_t n) {
        src=from;
        dst=static_cast<std::byte*>(to);
        bytes=n;
        sync.arrive_and_wait();
        part(0);
        sync.arrive_and_wait();
    }
};
}
