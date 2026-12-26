#pragma once

#include <cuda_runtime_api.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace undercrank {

class AllocationFailure : public std::runtime_error {
public:
    AllocationFailure(bool pinned, std::size_t bytes) :
        std::runtime_error(std::string(pinned ? "pinned host" : "GPU")+
                           " allocation failed for "+std::to_string(bytes)+" bytes") {}
};

inline void check_cuda(cudaError_t result, const char* operation) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
}

class Stream {
    cudaStream_t handle_{};
public:
    Stream() {
        check_cuda(cudaStreamCreateWithFlags(&handle_, cudaStreamNonBlocking), "create stream");
    }
    ~Stream() { cudaStreamDestroy(handle_); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    operator cudaStream_t() const { return handle_; }
    void sync() const { check_cuda(cudaStreamSynchronize(handle_), "stream completion"); }
};

class Event {
    cudaEvent_t handle_{};
public:
    explicit Event(bool timed = false) {
        check_cuda(cudaEventCreateWithFlags(&handle_, timed ? cudaEventDefault : cudaEventDisableTiming),
                   "create event");
    }
    ~Event() { cudaEventDestroy(handle_); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    void record(cudaStream_t stream) const { check_cuda(cudaEventRecord(handle_, stream), "record event"); }
    void wait(cudaStream_t stream) const { check_cuda(cudaStreamWaitEvent(stream, handle_, 0), "wait event"); }
    void sync() const { check_cuda(cudaEventSynchronize(handle_), "event completion"); }
    float since(const Event& earlier) const {
        float ms;
        check_cuda(cudaEventElapsedTime(&ms, earlier.handle_, handle_), "elapsed time");
        return ms;
    }
};

template<class T, bool Pinned = false>
class Buffer {
    T* ptr_ = nullptr;
    std::size_t size_ = 0;
public:
    explicit Buffer(std::size_t count = 0) : size_(count) {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::length_error("allocation overflow");
        if (!count) return;
        void* p = nullptr;
        auto status = Pinned ? cudaMallocHost(&p, bytes()) : cudaMalloc(&p, bytes());
        if (status == cudaErrorMemoryAllocation) {
            if (cudaPeekAtLastError() == status) (void)cudaGetLastError();
            throw AllocationFailure(Pinned,bytes());
        }
        check_cuda(status, Pinned ? "allocate pinned buffer" : "allocate GPU buffer");
        ptr_ = static_cast<T*>(p);
    }
    ~Buffer() {
        if (!ptr_) return;
        if constexpr (Pinned) cudaFreeHost(ptr_);
        else cudaFree(ptr_);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept :
        ptr_(std::exchange(other.ptr_, nullptr)), size_(std::exchange(other.size_, 0)) {}
    Buffer& operator=(Buffer&& other) noexcept {
        std::swap(ptr_, other.ptr_);
        std::swap(size_, other.size_);
        return *this;
    }
    T* data() const { return ptr_; }
    std::size_t size() const { return size_; }
    std::size_t bytes() const { return size_ * sizeof(T); }
};

}  // namespace undercrank
