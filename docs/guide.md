# Inference guide

Start with the [build instructions](build.md) and [CLI example](../README.md).
For complete programs see the [C](../examples/generate.c) and
[C++](../examples/generate.cpp) examples.

## Checkpoints and low-level APIs

The inspector maps files read-only and checks the index and quantization
descriptors. For recognized H3 transformers it also checks tensor shapes. It does not validate each weight value.
Keep the file unchanged for the lifetime of the mapping.

Use C++ `pack` to build the token layout from latent geometry, text tags
and references. Pass that layout, text embeddings, patchified video and
stereo audio latents to `denoise`. Set `DenoiseOptions::mode` explicitly.
The denoiser supports both the original time MLP and the pruned H3 layout
with a 1025-entry time curve. It updates the latent arrays in place and
returns execution statistics. The caller handles encoding and decoding.
Numerical validation is in progress, especially for very short sequences.

## Generation

Supply the individual tokenizer and model files plus the two VAE directories
containing their JSON configurations and original safetensors files.

For the original H3-Base model, pass the `text_encoder/` and `transformer/`
directories as `text_encoder` and `transformer` in JSON. Each must contain the matching
safetensors index and all of its shards. The loader maps them read-only.
The model retains BF16 projections and FP32 time and patch projections.
Time-dependent modulation is evaluated once for the schedule, before the
first step. The original stack exceeds 32 GiB even after this preparation,
so automatic placement streams layers from host memory on a 32 GiB GPU. Allow extra
host RAM and disk bandwidth. Leave CUDA graphs on automatic or off because
the original model uses different modulation pointers at each step.
Set `decode_audio` to false to skip waveform decoding. Denoising still uses
both latent streams. With no audio references, you can omit `audio_vae`
in JSON, pass NULL in C or leave the C++ path empty. The result has no
PCM samples and no audio progress stage.

```cpp
#include <undercrank/generate.hpp>

undercrank::Result smoke_test(const undercrank::Models& fl2va) {
    undercrank::Request request{"A blue cube on a white table.", 22, 128, 128, 151215, {}};
    request.denoise.mode = undercrank::Mode::quality;
    request.denoise.attention = undercrank::Attention::native;
    request.denoise.steps = 3;
    return undercrank::generate(fl2va, request);
}
```

Frame counts follow 17k + 5 for positive integers k, up to 2,450 frames.
Both spatial dimensions must be multiples of 32 between 32 and 8,192.
The packed sequence must also fit the selected attention backend. RGB is frame-major uint8 at 24 fps. PCM is planar stereo
float32 at 32 kHz, rounded to the closest 800-sample boundary. The optional
progress callback can return false to cancel at stage or step boundaries.
Large inputs and perceptual quality are still under evaluation.

For FL2VA, set `request.first` or `request.last` (or both) to RGB8 frames
matching the output canvas. For Ref2VA, select `models.task = undercrank::Task::ref2va`
and pass one or more ordered `MediaReference` entries in `request.references`. Supply
pre-aligned RGB8 images or clips at 24 fps and planar float32 stereo at
32 kHz. Keep input buffers alive through the call. Use multiples of 32 for
spatial dimensions with at most 8,388,608 pixels per frame. Use 17k + 5
frames per clip (k ≥ 1, at most 2,450 frames). A clip may exceed the output
duration. The entire clip is encoded and counts toward sequence limits.

Pass BF16 Diffusers LoRA files in `request.denoise.adapters`. Supported
targets are split Q/K/V, attention output and both feed-forward projections
on transformer and refiner blocks. The adapter strength multiplies alpha/rank.
For a Ref2VA v1.1 distillation file, select `AdapterKind::ref_turbo_v11`.
Mark premerged checkpoints with `request.denoise.integrated_turbo = true`
if the file lacks identifying metadata. Select the step count and both shifts
explicitly for the model. Distillation files have strict shape and metadata
checks. Strength zero validates the file and excludes it from inference.
A complete 312-projection, rank-128, alpha-8 adapter can share the Turbo
layout. Select `confirmed_ordinary` only when you know it is a regular LoRA.
A baked Turbo marker or an integrated model blocks a second Turbo adapter.
Contradictory or unknown baked metadata raises an error when checking
an external Turbo adapter. The 8-step v1.1 path has been exercised with pruned Ref2VA INT8.

## Execution options

Every request must select a mode. Use `quality` or `fast` in JSON,
`Mode::quality` or `Mode::fast` in C++, and `UC_QUALITY` or `UC_FAST` in C.
`uc_default_request()` leaves the mode unset. Missing and unknown modes fail.

| Mode | Denoiser attention | Standard video decoder | Sparse routing |
| --- | --- | --- | --- |
| `quality` | Dense cuDNN | FP32, native attention | Off |
| `fast` | SageAttention | BF16, cuDNN attention, FP8 FFN | Dynamic from step 2 |

Both preserve the supplied checkpoint, adapters and sampler schedule.
Approximation in Fast can change both motion and audio. Explicit overrides
take precedence. Unavailable backends and conflicting settings fail.

Set `attention` for the denoiser and `video_attention` for the decoder.
Both accept `auto`, `native` or `cudnn`. Only the denoiser accepts `sage`.
Use `quality` with `"attention": "native"` for a build without optional
backends. Set `fp8_fc2` to `on` to quantize activations in every main layer
with weight-only FP8 FC2. This is off in both modes and fails when enabled
without eligible layers.

Automatic CUDA Graph replay requires a fully resident pruned stack,
at least three steps and no layer observer. Forced capture fails for a
streamed stack, original stack or layer observer.

With fusion enabled, a resident FP8 stack can combine the feed-forward
residual with the next layer's input normalization during CUDA Graph execution.
The standard BF16 video decoder with fusion enabled blends tiles on the GPU.
It sizes shared scratch storage for both weight staging and the requested
grid. Insufficient memory fails the request without switching to CPU blending.
The standard BF16 GPU decoder uses cuDNN attention in Fast and native
attention in Quality, independent of the canvas size. With cuDNN it can
group adjacent columns in pairs for feed-forward layers. Attention and
blending remain tile-local. `Result::video_decode.ffn_tiles` reports
the maximum group size.

Use `bf16_video` to override precision and `video_fusion` for GPU blending.
Both accept `auto`, `on` and `off`. Blending is independent of denoiser
`fusion`. Explicit GPU blending, cuDNN video attention or FP8 video FFNs
select BF16 when precision is automatic. To request FP32 video in Fast,
set `bf16_video` to `off` and `fp8_video_ffn` to `false`. CrispVAE uses its
own BF16 decoder with native attention. It rejects FP32, explicit GPU
blending and cuDNN video attention.

Inspect `Result::video_decode` in C++ or `uc_execution(result)` in C.
The CLI records `video_path`, `video_reason`, `video_workspace_bytes`,
`video_cudnn_attention` and `pipelined_upload` in result.json. The path is
`gpu_rgb`, `host_rgb_bf16`, `host_rgb_fp32` or `crisp`. The byte count
covers the shared GPU RGB workspace only. It is zero on other paths.

### Mixed precision for video decoding

`fp8_video_ffn` controls both feed-forward projections in the selected
video decoder. Fast enables it and Quality disables it. To override use a
JSON boolean, C++ `Toggle::on` or `Toggle::off`, or C `UC_ON` or `UC_OFF`.
FP8 FFNs require the standard BF16 GPU decoder or CrispVAE.
Encoding and audio are unaffected.
Each weight matrix is packed into E4M3 once per decode. Input scales
are computed per projection and tile batch. Outputs and biases stay BF16.
The reported `video_reason` is `fp8_ffn` when enabled. Compare fine texture
and temporal stability with the same decoder and seed.

### Sessions and reuse

For repeated calls, construct `undercrank::Session session(models)` and
call `session.run(request, progress)`. Both modes can cache the last
encoded input and a prefix of the main stack. Set `reuse_conditions` and
`keep_layers` independently in C or C++. A new prompt
can reuse weights. Streaming slots are never cached. `reused_layers` is
true when at least one layer was reused. Changing a seed
regenerates the noise. Call `session.clear()` to release the caches. Use
one session per worker on a fixed CUDA device. Keep model files unchanged.
Single-use `generate` calls reject forced caching.

### Building the attention backends

Optional CMake flags are `-DUC_CUDNN=ON` with cuDNN headers and libraries
on the CMake search path and `-DUC_SAGE_ROOT="$SAGE_ROOT"` with a
local [SageAttention](https://github.com/thu-ml/SageAttention) 2.2 checkout
(tested with revision `eed55afe8c3213a2e32a7d6aec150fd79d6e49f5`).
The latter builds its CUDA template kernel using local copies of the
headers with framework includes removed. The original source tree is left
unchanged. With fusion enabled, SageAttention packs four V values at a time.
In a single-architecture SM 120 build on compatible hardware, fused
SageAttention uses a dedicated kernel for 1,024 through 131,072 packed
rows. It prefetches K and V through the Tensor Memory Accelerator (TMA)
and preserves the INT8 Q/K and FP8 V formats. When no peak
reduction is requested, one 32-channel Q slice stays in registers across
K/V tiles. Dense SageAttention supports other lengths using its template
kernel. Tensor map setup errors propagate to the caller.

### Fast schedule

Fast uses one schedule across tasks, checkpoint formats, LoRA strengths,
sampler shifts and step counts. Only steps present in the request run.

| Step (one-based) | Attention |
| --- | --- |
| 1 | Dense SageAttention |
| 2–3 | Dynamic sparse, τ = 1.3 |
| 4–7 | Dynamic sparse, τ = 1.5 |
| 8 onward | Dynamic sparse, τ = 1.3 |

A single-step request ends after the dense first step. Otherwise sparse
execution requires fused SageAttention, SM 120 TMA, 1,024–131,072 packed
rows, a contiguous generated-video suffix with a complete aligned 128-query
group, and no layer observer. These requirements apply to automatic and
explicit routing. Unsupported requests fail. For dense SageAttention set
`fast_sparse` to false (0 in C) and omit explicit sparse options. Do the
same before choosing a different denoiser backend or disabling fusion in Fast.

In the CLI output, `sparse_reason` is `fast` for this schedule, `disabled`
when routing is off, and `no_steps_after_warmup` for the single dense step.
Explicit routing reports `fixed` or `dynamic`.

### Explicit sparse video attention

In either mode, choose at most one of the following overrides. Each
selects fused SageAttention when the corresponding switches are automatic.
A manual threshold is constant unless you also supply `sparse_middle_tau`.

* `sparse_keep_percent` (integer 1–100) sets a fixed fraction per group.
  Use 100 to test routing with all tiles selected.
* `sparse_tau` (positive finite number) varies the count per head and
  query group, layer and step. For example, set `"sparse_tau": 1.0` and
  omit `sparse_keep_percent`. A tile is selected when its pooled score
  reaches the candidate mean plus tau times the population standard
  deviation. Increasing tau generally retains fewer tiles. A uniform
  distribution retains all tiles. Dynamic selection reserves space for
  a full list even when few tiles are selected.

Set `sparse_start_step` to any one-based step. Zero starts at step 2.
For an explicit one-step sparse run, set `sparse_start_step` to 1.
Omit `sparse_middle_tau` for the preset (C++ `std::nullopt`, C
`UC_AUTO_MIDDLE_TAU`). Zero disables the middle override.
A nonzero middle threshold requires dynamic routing with at least one
active update during steps 4–7. Explicit overrides fail if routing is
unavailable. Only generated-video tiles are eligible.
Every 128-query group retains local 64-key tiles, all conditioning
and audio keys, and both final tiles. Non-video and mixed query groups
use all keys. These protections cannot guarantee identical motion or
audio as later layers consume changed activations.

By default, one weighted key and value per remaining tile contributes
to the same softmax. Set `sparse_summaries` to false to omit those
contributions. The C API uses the same field names in `uc_request`.

Check `sparse_updates` and `sparse_retained_percent` in the CLI output
or C++ statistics (`uc_sparse_updates`, `uc_sparse_retained_percent`
in C). The percentage measures eligible tiles computed in full across
all routed steps, including local tiles and excluding prefix and final
tiles. It is zero when routing is disabled. Compare outputs before
adopting a setting.

### Projection and decoder fusion

Fused dense SageAttention can reduce BF16 activation peaks while storing
the attention output. Sparse updates use a separate peak reduction for FP8
output projections. cuBLASLt selects projection algorithms for the actual
shapes. The cuDNN video path reuses a rotary table across blocks and tiles.

At 65,536 or more packed rows, fused Sage requests can reuse the BF16 QKV
storage for attention output and four row tiles of the first feed-forward
projection. Each main block needs FP8 QKV and FC1 with a shared FC1
activation scale across tiles, or INT8 QKV and FC1 with per-row activation
scales. External adapters are supported in this layout when all these
projections use INT8. The low-rank FC1 projection runs over the full
sequence before the expansion runs per tile. Layer tracing must be off
and text must occupy at most a quarter of the packed sequence.

On SM 120, fused SageAttention can also enable an INT8 ConvRot kernel
for H3 QKV and FC1. It processes complete 4,096-row tiles when the
activation buffer fits. Partial tiles use cuBLAS and a separate conversion.
Tensor map errors stop the request.

For tiled FC1 with one full-width rank-128 adapter update, the SM 120
path can combine expansion, residual addition and SwiGLU. The kernel
applies the adapter's actual scale and preserves BF16 rounding points.

An all-INT8 main stack can release the unpack buffer after text refinement
when all projections fit the activation buffer. Row tags and timestep controls
are uploaded during setup. Full residency still depends on available memory
and the configured reserve. When all 50 blocks fit, prefetch can overlap the first update with uploads
of the missing layers. This works across checkpoint formats and with a
partially warm cache. Two pinned host buffers each hold one block. Once
that update finishes, the engine releases the buffers. A layer observer,
forced graph capture or `prefetch=off` schedules all loads before sampling.
`pipelined_upload` reports whether the first update overlapped uploads.

On a condition cache miss, prefetch overlaps text weight transfers with
computation. A single new Ref2VA still can run its VAE encoder alongside
vision and language processing. The worker uses the caller's CUDA device.
Progress callbacks stay on the calling thread. Use `"prefetch": "off"`
to serialize both paths and disable DiT prefetch. The CLI reports `text_prefetch` and `parallel_reference` in
`result.json`. These flags are also available through `Result::conditioning`
and `uc_conditioning(result)`. Both are false on a condition cache hit.

With prefetch enabled, a worker opens and checks transformer and adapter
files during language processing. It requests read-ahead for setup tensors
and adapter weights. Requests with at least two steps also ask the OS to
read ahead standard video decoder weights during the final step. The two
advisory byte counts in `uc_pipeline(result)` describe accepted OS hints.
Actual storage traffic depends on the page cache.

The fused BF16 video decoder stages weight chunks in two 16 MiB pinned
host buffers. Three worker threads help the caller fill each slot. A copy
stream uploads the next chunk while the compute stream converts the previous
one. The slots share the existing device workspace and the host buffers
are released after the first tile. Disable `prefetch` for the serial path.
The CLI reports `parallel_model`, `model_advised_bytes`, `decoder_advised_bytes`,
`parallel_decoder_weights` and `reused_images`. C++ callers can inspect
`Result::pipeline` and `Result::video_decode.parallel_weights`.

When `reuse_conditions` is enabled, changing the prompt can still reuse
individual stills at the same positions in the last request. A match checks
the kind, dimensions and actual bytes. The session retains vision features
(about 158 MiB of host RAM for a 1440 × 1440 still) and the reference VAE
latent. The language model runs again and noise is drawn from the request's
seed. `reused_images` counts these partial hits. A full condition cache hit
is reported separately in `reused_conditions`.

See [third-party terms](../THIRD_PARTY.md) when building with SageAttention.

## CLI and C API

Build a shared library with `-DBUILD_SHARED_LIBS=ON`. Install the binaries and
headers with `cmake --install build-release --prefix "$PWD/install"`.
See the [linking example](build.md#use-the-installed-package) for external applications.

Run `undercrank generate request.json new-output-directory`. A tiny three-step FL2VA smoke test uses the following JSON. Replace all example paths
with local files and directories. Relative paths use the working directory.

```json
{
  "models": {
    "task": "fl2va",
    "tokenizer": "tokenizer/tokenizer.json",
    "text_encoder": "text.safetensors",
    "transformer": "fl2va.safetensors",
    "video_vae": "vae",
    "audio_vae": "audio_vae"
  },
  "prompt": "A blue cube on a white table.",
  "frames": 22, "width": 128, "height": 128,
  "seed": 151215, "steps": 3, "mode": "quality", "attention": "native"
}
```

The CLI rejects unknown keys. Set `mode` on every request. Use `models.task`
to select `fl2va` (default) or `ref2va`. The following overrides are optional.

| Fields | Values |
| --- | --- |
| `steps`, `video_shift`, `audio_shift`, `condition_time` | Defaults are 36, 12, 3 and 0.999. Select the schedule for your checkpoint. |
| `attention` | `auto`, `native`, `cudnn` or `sage` |
| `video_attention` | `auto`, `native` or `cudnn` |
| `fusion`, `graphs`, `prefetch`, `fp8_fc2`, `video_fusion`, `bf16_video` | `auto`, `off` or `on` |
| `integrated_turbo`, `decode_audio`, `fp8_video_ffn`, `fast_sparse`, `sparse_summaries` | JSON booleans |
| `sparse_tau`, `sparse_middle_tau`, `sparse_keep_percent`, `sparse_start_step` | See [sparse routing](#explicit-sparse-video-attention). |
| `max_device_blocks`, `reserve_bytes` | See [memory planning](#memory-planning). |

An optional `media` array contains objects with a `kind` of `first` or
`last` for FL2VA and `image`, `video` or `audio` for Ref2VA. Use `rgb`
and `pcm` paths to raw data in the same formats as the output. Set
`frames`, `height` and `width` for a video. An optional `adapters` array
takes objects with `path`, `kind` (`ordinary`, `confirmed_ordinary` or `ref_turbo_v11`),
`strength` and `alpha`. Ctrl-C cancels at the next callback.

The CLI creates a new directory with `video.rgb` (uint8 THWC),
`audio.f32le` (float32 little-endian, left channel then right) and
`result.json` (dimensions, timing and memory statistics). An existing
output directory is rejected. With `decode_audio` disabled, the audio file is omitted.

Include `undercrank/undercrank.h` and link with `-lundercrank`. Initialize
`uc_models` with `UC_ABI_VERSION` and the local model paths. Call
`uc_create`, fill a request from `uc_default_request()`, set `mode` and pass it
to `uc_generate`. Calls are synchronous. Read `uc_rgb`, `uc_pcm` and
`uc_statistics` before `uc_release`. A result is independent of the
session. Call `uc_clear` between requests to drop cached state or
`uc_destroy` to release the session. Check each status and inspect
`uc_last_error()` on failure. Do not destroy or reuse the session
inside a callback or while a call is in progress.

C returns `UC_INVALID` for invalid arguments, `UC_CANCELLED` for cooperative
cancellation and `UC_FAILED` for other failures. Read `uc_last_error()` on
the calling thread before the next operation. C++ reports failures through
exceptions. The CLI prints errors to standard error and exits with a nonzero
status. See [diagnostics](output.md#common-failures) for remedies.

An optional `models.crisp_vae` file selects the 24-layer BF16 CrispVAE
decoder in any mode. Set `bf16_video` to `auto` or `on`. The
original VAE directory is still required for normalization and conditioning.
This changes the decoder and should be evaluated separately from attention.

CrispVAE keeps the full clip's transformer features on the GPU. For
example, 345 frames at 768 × 1344 produce a 102 × 84 × 48 latent grid.
The decoder supports this grid in both modes. Each frame can contain up
to 8,192 latent positions (2,097,152 output pixels). Before denoising,
Undercrank checks the grid dimensions and rejects clips whose backbone
activations alone exceed the GPU's total memory. Weights, workspaces and
other GPU users also affect whether a clip fits. Reduce the frame count
or resolution if memory is tight. The engine keeps the selected decoder.

### Memory planning

A mode fixes the inference policy. The runtime plans placement, transfer
slots, graph replay and cache retention for the current request. Changing
the memory budget never changes the sampler, attention backend, numerical
precision or sparsity schedule.

Omit `max_device_blocks` or pass 0 in JSON, C or C++ for automatic placement.
After allocating activations, adapter weights and workspaces, the engine
reads free VRAM, subtracts `reserve_bytes` (1 GiB by default) and accounts
for any cached layers already on the device. It uses a conservative size
bound for new blocks.

| Device capacity | Default plan |
| --- | --- |
| 50 | Keep all blocks on the device throughout denoising. |
| 2–49 | Reserve two slots for overlapping transfers and keep the rest resident. |
| 1 | Use one synchronous transfer slot. |
| 0 usable slots | Return an error. |

A nonzero `max_device_blocks` fixes the device capacity including transfer
slots. Set 50 to require full residency. For example, 8 with automatic
prefetch keeps six blocks resident and streams 44 through two slots.
With `prefetch=off` it keeps seven and uses one synchronous slot.
Forced prefetch needs at least two slots when streaming, and forced CUDA
Graphs require full residency. An infeasible explicit request fails.

For a persistent session, `keep_layers=auto` can release a suffix of the
cached layers before the text, denoising and decoding phases based on their
estimated working sets. `on` retains the resident prefix for reuse and
`off` releases it. `retained_blocks` counts cached layers after planning
for decode. It can differ from `resident` during denoising.

The plan is fixed before uploading main blocks. Estimates cannot prevent
other processes from allocating VRAM. Device or pinned host allocation
failures stop the request.
