# Building and installing

Use a Linux x86-64 environment with an NVIDIA driver compatible with your
CUDA toolkit. Our tuning system runs Linux under WSL2 with CUDA 13.2,
GCC 13, CMake 3.28, Ninja and a GeForce RTX 5090 (32 GB). GPU tests use
device 0. CMake targets compute capability 12.0 by default. For a different
architecture, see [other CUDA GPUs](#other-cuda-gpus) before configuring.

## Docker

The Dockerfile installs the toolchain and development headers inside the
image. The host needs a working GPU-enabled Docker runtime. The build
context excludes the source and local data. From the repository root run

```sh
docker build -t undercrank-dev .
docker run --rm -it --gpus all --network none --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -v "$PWD:/work" -w /work undercrank-dev bash
```

Run the commands below inside this shell or in an equivalent development
environment. Mount any external model directories read-only before starting
the container. The default image excludes cuDNN, SageAttention and FFmpeg.

## Build and test

```sh
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
cmake --build build-release --parallel 4
ctest --test-dir build-release -L cpu --output-on-failure
ctest --test-dir build-release -L gpu --output-on-failure
cmake --install build-release --prefix "$PWD/install"
install/bin/undercrank --version
```

Set `BUILD_SHARED_LIBS=OFF` for a static archive (the default).
Set `BUILD_TESTING=OFF` to skip building tests and microbenchmarks.
The Makefile wraps the same configuration with `make test` and `make gpu`.
Keep separate build directories when switching toolchains or backends.

## Other CUDA GPUs

Undercrank has no global GPU model check. The default build targets SM 120.
On a different architecture, set `CMAKE_CUDA_ARCHITECTURES` to match the
device. For example, this builds the library and CLI for SM 89.

```sh
cmake -S . -B build-sm89 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DBUILD_TESTING=OFF
cmake --build build-sm89 --parallel 4
```

| Configuration | Validation |
| --- | --- |
| RTX 5090, SM 120 | Build, GPU tests and end-to-end generation |
| SM 89, standard build | Compiled the library and CLI with CUDA 13.2. No inference test on SM 89 hardware. |
| Other configurations | Untested |

Start with `balanced` and native attention. The GPU must support the operations
used by the checkpoint and backend, including BF16 tensor operations and, for
some paths, FP8 matrix multiplication. Layer streaming helps with model size.
It cannot eliminate the memory needed for activations and decoder workspaces.

The specialized attention and INT8 projection kernels require a SageAttention
build targeting only `120`. At runtime those paths also check for compute
capability 12.0, 170 streaming multiprocessors, sufficient shared memory and
compatible shapes. Other configurations use alternative paths where available.
Automatic sparse selection stays off when the specialized attention path is
unavailable. Explicit unsupported sparse requests fail.

The GPU test suite includes a `device` check for the tuning system's compute
capability. It will fail on a different architecture even if the standard
library builds there. This test is separate from the inference code.

## Optional accelerated build

Supply cuDNN 9.13+ under a prefix with `include` and `lib` directories
and a local [SageAttention checkout](https://github.com/thu-ml/SageAttention/tree/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5)
with its `csrc` directory. In Docker, mount these read-only. Set
`CUDNN_ROOT` and `SAGE_ROOT` to their locations inside the build environment.

```sh
export LD_LIBRARY_PATH="$CUDNN_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cmake -S . -B build-fast -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DUC_CUDNN=ON -DCMAKE_PREFIX_PATH="$CUDNN_ROOT" -DUC_SAGE_ROOT="$SAGE_ROOT"
cmake --build build-fast --parallel 4
ctest --test-dir build-fast --output-on-failure
cmake --install build-fast --prefix "$PWD/install-fast"
```

The backends can be enabled independently. SageAttention headers are adapted
in the build tree. cuDNN must also be discoverable at runtime. A default
build supports `reference` and `balanced`. Automatic `fast` and `experimental`
attention require SageAttention. See [dependency terms](../THIRD_PARTY.md).

## Use the installed package

The [examples](../examples/CMakeLists.txt) are a separate CMake project.
They find the installed package without referring to the library source tree.
Keep the CUDA toolkit on the build path. For a static build also supply ICU,
nlohmann/json and, if enabled, the cuDNN prefix.

```sh
cmake -S examples -B build-examples -G Ninja -DCMAKE_PREFIX_PATH="$PWD/install"
cmake --build build-examples
ctest --test-dir build-examples --output-on-failure
```

For the accelerated archive use a fresh build directory and
`-DCMAKE_PREFIX_PATH="$PWD/install-fast;$CUDNN_ROOT"`. In your own CMake project
with C++ enabled, link an existing executable as follows.

```cmake
find_package(undercrank 0.1 CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE undercrank::undercrank)
```

For a C source file, also enable the C language and set
`set_property(TARGET my_app PROPERTY LINKER_LANGUAGE CXX)` for the static library.
The installed CLI resolves its adjacent shared library with a relative runtime
path for the default directory layout. Make the installed libraries visible
to the runtime loader when deploying your own executable.

Run `build-examples/uc-c --defaults` or `build-examples/uc-cpp --device`
without weights. For a complete FL2VA request, pass five paths in order to
either executable. Both examples print the result sizes and release the data.

```sh
build-examples/uc-cpp models/tokenizer/tokenizer.json models/qwen-int8.safetensors \
  models/fl2va.safetensors models/vae models/audio_vae
```

Use matching headers and libraries. The preview version and `UC_ABI_VERSION`
identify this build and request layout. Cross-release ABI stability is not guaranteed.
