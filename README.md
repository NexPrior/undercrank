# ![Undercrank](docs/undercrank.svg)

[Build](docs/build.md) · [Generate](#generate-from-an-image) · [C++](examples/generate.cpp) · [C](examples/generate.c) · [Inference guide](docs/guide.md) · [MIT](LICENSE)

**Undercrank is a C++20 and CUDA library for generating video and stereo audio
with MiniMax H3.** Give it a prompt, a pair of keyframes, or a sequence of
visual and audio references. A single call returns RGB frames and PCM samples
in memory, ready for your editor, renderer, or application.

The engine runs locally, from tokenization through decoding. Keep a session
open to explore seeds with the same inputs, or use the CLI to render a single
request. Neither path needs Python or a network connection.

## Tuning target

At NexPrior, we built Undercrank to minimize the time from a prompt to
the last decoded frame on a single GeForce RTX 5090 with 32 GB of VRAM.

- **Keep weights close.** When the transformer fits, its layers stay on the
  GPU across denoising steps. For larger models the engine can stream layers
  from host memory and overlap transfers with computation.
- **Reuse the work between takes.** A session can reuse encoded references
  and text when you change the seed. Changing the prompt can still reuse
  matching reference images.
- **See what ran.** Each result reports layer residency, uploads, attention
  backend, sparse updates, and the decoder path.

**Hardware scope.** We tune and test on an RTX 5090 running CUDA 13.2
under WSL2. Other CUDA GPUs may work with a [build for their architecture](docs/build.md#other-cuda-gpus).
The sparse attention kernels require compute capability 12.0. Broad
hardware compatibility is outside the scope of this project.

## Use the library

With a [configured FL2VA session](examples/generate.cpp), changing the seed
takes one field update. Each result owns its video and audio buffers.

```cpp
#include <undercrank/generate.hpp>

void render(undercrank::Session& session) {
    undercrank::Request shot{};
    shot.prompt = "A red sailboat tacks into the wind. Waves slap the hull.";
    shot.width = 768;
    shot.height = 448;
    shot.frames = 124;
    shot.denoise.mode = undercrank::Mode::quality;
    shot.denoise.attention = undercrank::Attention::native;

    shot.seed = 42;
    auto first = session.run(shot);
    shot.seed = 43;
    auto second = session.run(shot);
}
```

Link the installed CMake target `undercrank::undercrank`. For FFI, the
[C API](include/undercrank/undercrank.h) exposes opaque sessions, progress
callbacks, cancellation and result buffers. See the [standalone examples](examples/)
for complete programs.

## Build and test

Start with the [Docker or Linux build guide](docs/build.md). The default
build needs a C++20 compiler, CUDA Toolkit 12.8+, CMake 3.25+, Ninja, ICU
and nlohmann/json 3.10+. These checks run without model files.

```sh
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
cmake --build build-release --parallel 4
ctest --test-dir build-release -L cpu --output-on-failure
ctest --test-dir build-release -L gpu --output-on-failure
cmake --install build-release --prefix "$PWD/install"
```

## Generate from an image

The [Ref2VA example](examples/ref2va-int8.json) takes one reference image.
Supply your own model files and review the [model terms](THIRD_PARTY.md).
Paths resolve from the working directory. The sample uses a pruned INT8
ConvRot transformer, INT8 Qwen3-VL, the original video and audio VAE
directories, and a separate Ref Turbo v1.1 adapter. It selects `quality`
with native attention and requests 124 frames (768 × 448, 24 fps).

```sh
cp examples/ref2va-int8.json build-release/request.json
# Use your own reference.png. FFmpeg is only needed for format conversion.
ffmpeg -i reference.png -vf "scale=768:448:force_original_aspect_ratio=increase,crop=768:448" \
  -frames:v 1 -pix_fmt rgb24 -f rawvideo build-release/reference.rgb
# Set the model and adapter paths in build-release/request.json first.
build-release/undercrank generate build-release/request.json out
```

Use a new output directory each time. The CLI writes RGB24 frames at 24 fps,
planar stereo float32 at 32 kHz and a JSON report. See
[playback and diagnostics](docs/output.md) for an FFmpeg command and how to
check memory residency and the actual execution path.

## Models and conditioning

| Input | Supported paths and limits |
| --- | --- |
| FL2VA | Text alone or first and/or last RGB frames. Pruned FP8 or original sharded H3-Base. The original stack requires host streaming on 32 GB. |
| Ref2VA | Text with one or more ordered image, clip and audio references. Pruned FP8 or INT8 ConvRot. A reference image does not lock the first frame. |
| Adapters | Supported BF16 Diffusers LoRA projections and Ref Turbo v1.1. For a merged Turbo model omit the distillation adapter and set `integrated_turbo` when needed. Use the checkpoint's own schedule. |
| Decoders | Original FP32 VAEs with optional BF16 video execution. A separate CrispVAE override changes the decoder. |

A safetensors extension alone does not ensure compatible shapes or quantization.
Inspect a file or a sharded directory with `undercrank inspect PATH`.
The CLI also accepts `undercrank tokenize tokenizer.json "A blue cube"`.

## Execution modes

Choose a mode for every request. The CLI accepts `"mode": "quality"` or
`"mode": "fast"`. The C and C++ APIs also require an explicit choice.

| Mode | Denoiser | Standard video decoder |
| --- | --- | --- |
| `quality` | Dense cuDNN attention, checkpoint precision | FP32 |
| `fast` | SageAttention with dynamic sparsity from step 2 | BF16 with cuDNN attention, FP8 feed-forward layers and GPU blending |

To try Fast with the [accelerated build](docs/build.md#optional-accelerated-build),
change `"mode"` to `"fast"` and remove `"attention": "native"` from the example.
This lets Fast select SageAttention. Use a new output directory for the second run.

Fast uses τ = 1.3 on sparse steps and τ = 1.5 on steps 4–7 for any
schedule. Both modes use the supplied weights, adapters and sampler.
The [inference guide](docs/guide.md#fast-schedule) covers overrides and hardware requirements.

The standard build can run `quality` with an explicit `"attention": "native"`,
as in the examples. Build with cuDNN for the default Quality backend and
add SageAttention for Fast. Missing backends, unsupported sparse layouts
and incompatible settings produce errors. Leave `max_device_blocks` unset
to let the engine place as many layers as fit and schedule transfers for
the rest. Set it to 50 to require full residency. See the
[placement rules](docs/guide.md#memory-planning) for explicit limits.

## Performance on the tuning system

These earlier measurements cover a 345-frame Ref2VA render at 768 × 1344
and 24 fps (14.375 seconds) on an RTX 5090. All 50 main transformer layers
stayed on the GPU during denoising. The current revision has not been timed.

| Earlier configuration | Denoising | Video decode | Total |
| --- | ---: | ---: | ---: |
| Sparse from step 2, constant τ = 1.3, BF16 video FFN | 159.3 s | 31.5 s | 205.7 s |
| Same with τ = 1.5 on steps 4–7 and FP8 video FFN | 155.6 s | 24.6 s | 195.8 s |

Both runs used eight steps, two reference images, the same seed, pruned
Ref2VA INT8 ConvRot, INT8 Qwen3-VL, Ref Turbo v1.1, the original VAEs,
SageAttention and cuDNN. The second configuration informed the Fast preset.

Each figure is a single observation. Timing starts with session creation
after the model files are cached in host RAM and ends when RGB and PCM are
available. Totals include initial GPU transfers, conditioning and audio
decoding. Input conversion, file writes and MP4 encoding are excluded.
See [timing and diagnostics](docs/output.md) to interpret CLI measurements.

## Project

Upgrading from 0.1? Read the [migration notes](docs/build.md#upgrading-from-01)
before rebuilding your application. Undercrank is in development. The API
and ABI may change before the first stable release. See [contributing](CONTRIBUTING.md) and [security](SECURITY.md).

## License

Copyright (c) 2026 NexPrior, Inc.

Undercrank is distributed under the [MIT License](LICENSE). Model weights
are supplied separately. The [MiniMax H3 Community License Agreement](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)
governs the upstream model. Check the [separate terms](THIRD_PARTY.md) for
third-party software, checkpoints, and adapters.
