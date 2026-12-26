#include <undercrank/device.hpp>

#include <cuda.h>
#include <stdexcept>

namespace undercrank {
namespace {

void check(CUresult result, const char* operation) {
    if (result == CUDA_SUCCESS) {
        return;
    }
    const char* message = nullptr;
    cuGetErrorString(result, &message);
    throw std::runtime_error(std::string(operation) + ": " +
                             (message ? message : std::to_string(result)));
}

}  // namespace

DeviceInfo device_info(int ordinal) {
    check(cuInit(0), "cuInit");
    CUdevice device;
    check(cuDeviceGet(&device, ordinal), "cuDeviceGet");
    char name[256]{};
    check(cuDeviceGetName(name, sizeof(name), device), "cuDeviceGetName");
    std::size_t bytes;
    check(cuDeviceTotalMem(&bytes, device), "cuDeviceTotalMem");
    auto attribute = [device](CUdevice_attribute key) {
        int value;
        check(cuDeviceGetAttribute(&value, key, device), "cuDeviceGetAttribute");
        return value;
    };
    return {name,
            attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR),
            attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR),
            attribute(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT),
            attribute(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN),
            bytes};
}

}  // namespace undercrank
