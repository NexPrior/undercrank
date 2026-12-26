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
Some optimized kernels require the 5090's hardware configuration. Broad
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
    shot.denoise.mode = undercrank::Mode::balanced;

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
directories, and a separate Ref Turbo v1.1 adapter. It starts in `balanced`
mode and requests 124 frames (768 × 448, 24 fps).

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

| Mode | Default behavior |
| --- | --- |
| `reference` | Native dense attention and FP32 video decoding. Keeps the checkpoint's quantization. |
| `balanced` | Dense attention with graph replay when the layers fit in VRAM and prefetch when streaming. Optional cuDNN. |
| `fast` | SageAttention and BF16 video decoding. Eligible Ref Turbo requests use sparse video attention from step 2. |
| `experimental` | Additional precision options and explicit sparse routing controls. |

Build with SageAttention for automatic attention in the last two modes.
Approximate paths can change motion, composition and audio even with the same
seed. For a dense comparison, keep the inputs and sampler settings fixed.
See the [inference guide](docs/guide.md) for eligibility and overrides.

## Performance on the tuning system

One eight-step Ref2VA render produced **345 frames of 768 × 1344 video
and stereo audio in 205.7 seconds** on a single RTX 5090. The clip runs
for 14.375 seconds at 24 fps. All 50 main transformer layers stayed on the
GPU throughout denoising.

| Configuration | Denoising | Video decode | Total |
| --- | ---: | ---: | ---: |
| `fast` | 159.3 s | 31.5 s | 205.7 s |
| `fast` with [two optional approximations](docs/guide.md#fast-ref2va-turbo-preset) | 155.6 s | 24.6 s | 195.8 s |

Both runs used two reference images, the same seed, pruned Ref2VA INT8 ConvRot,
INT8 Qwen3-VL, Ref Turbo v1.1, and the original VAEs. Both used SageAttention and cuDNN. The second run set
`sparse_middle_tau` to `1.5` and `fp8_video_ffn` to `true`. These options can
change the output.

Each figure is a single observation. Timing starts with session creation
after the model files are cached in host RAM and ends when RGB and PCM are
available. Totals include initial GPU transfers, conditioning and audio
decoding. Input conversion, file writes and MP4 encoding are excluded.
See [timing and diagnostics](docs/output.md) to interpret CLI measurements.

## Project

Undercrank is in development. The API and ABI may change before the first
stable release. See [contributing](CONTRIBUTING.md) and [security](SECURITY.md).

## License

Copyright (c) 2026 NexPrior, Inc.

Undercrank is distributed under the [MIT License](LICENSE). Model weights
are supplied separately. The [MiniMax H3 Community License Agreement](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)
governs the upstream model. Check the [separate terms](THIRD_PARTY.md) for
third-party software, checkpoints, and adapters.
