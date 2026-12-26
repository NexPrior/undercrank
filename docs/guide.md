# Inference guide

Start with the [build instructions](build.md) and [CLI example](../README.md).
For complete programs see the [C](../examples/generate.c) and
[C++](../examples/generate.cpp) examples.

## Checkpoints and low-level APIs

The inspector maps the file read-only and checks the index, quantization
descriptors and packed H3 shapes. It does not validate each weight value.
Keep the file unchanged for the lifetime of the mapping.

The C++ `pack` and `denoise` functions accept projected-grid geometry, text
embeddings and patchified video and stereo audio latents. They support both the original time MLP and
the pruned H3 layout with a 1025-entry time curve. Numerical validation is in
progress, especially for very short sequences. The output is a pair of
updated latent arrays. No automatic encoding or decoding is performed.


## Generation

Supply the individual tokenizer and model files plus the two VAE directories
containing their JSON configurations and original safetensors files.

For the original H3-Base model, pass the `text_encoder/` and `transformer/`
directories as `text_weights` and `dit_weights`. Each must contain the matching
safetensors index and all of its shards. The loader maps them read-only.
The model retains BF16 projections and FP32 time and patch projections.
Time-dependent modulation is evaluated once for the schedule, before the
first step. The original stack exceeds 32 GiB even after this preparation,
so the engine streams the remaining blocks from host memory. Allow extra
host RAM and disk bandwidth. Leave CUDA graphs on automatic or off because
the original model uses different modulation pointers at each step.
For silent video, set `request.decode_audio = false` in C++. The model still
denoises both latent streams and requires the audio VAE configuration.
The result then contains RGB and an empty PCM array.

```cpp
#include <undercrank/generate.hpp>

undercrank::Models models{tokenizer_json, text_weights, dit_weights, video_dir, audio_dir};
undercrank::Request request{"A blue cube on a white table.", 22, 128, 128, 151215, {}};
request.denoise.steps = 3; // small integration test only
auto output = undercrank::generate(models, request);
```

Frame counts follow 17k + 5 for k >= 1. Both spatial dimensions must be
multiples of 32. RGB is frame-major uint8 at 24 fps. PCM is planar stereo
float32 at 32 kHz, rounded to the closest 800-sample boundary. The optional
progress callback can return false to cancel at stage or step boundaries.
Large inputs and perceptual quality are still under evaluation.

For FL2VA, set `request.first` or `request.last` (or both) to RGB8 frames
matching the output canvas. For Ref2VA, select `models.task = undercrank::Task::ref2va`
and pass one or more ordered `MediaReference` entries in `request.references`. Supply
pre-aligned RGB8 images or clips at 24 fps and planar float32 stereo at
32 kHz. Keep input buffers alive through the call. Use multiples of 32 for
spatial dimensions, at least 65,536 pixels per image or 4,096 per video
frame. Use 17k + 5 frames per clip and keep clips within the target duration.

Pass BF16 Diffusers LoRA files in `request.denoise.adapters`. Supported
targets are split Q/K/V, attention output and both feed-forward projections
on transformer and refiner blocks. The adapter strength multiplies alpha/rank.
For a Ref2VA v1.1 distillation file, select `AdapterKind::ref_turbo_v11`.
Mark premerged checkpoints with `request.denoise.integrated_turbo = true`
if the file lacks identifying metadata. Select the step count and both shifts
explicitly for the model. Distillation files have strict shape and metadata
checks. The 8-step v1.1 path has been exercised with pruned Ref2VA INT8.

## Execution options

The default `Mode::reference` uses native dense attention and FP32 video
decoding. `balanced` enables CUDA Graphs for a resident stack and pinned
prefetch when streaming. The optional cuDNN backend uses fused dense
attention on sequences of at least 1,024 rows in balanced mode. Set
`request.denoise.attention` explicitly to select a backend. `fast` enables
SageAttention and BF16 video decoding. It also enables automatic sparse
video attention for the Ref Turbo profile below. `experimental` quantizes
FC2 activations where the checkpoint requests weight-only FP8. These
approximations can materially change results. Validation is ongoing.

With fusion enabled, a resident FP8 stack can combine the feed-forward
residual with the next layer's input normalization during CUDA Graph execution.
The standard BF16 video decoder with fusion enabled blends tiles on the GPU.
It sizes shared scratch storage for both weight staging and the requested
grid. Insufficient memory fails the request without switching to CPU blending.
In a cuDNN build, experimental mode with automatic attention and the
automatically routed fast profile can also use cuDNN for video attention
on grids with at least 64 full 16×16 latent tiles
across space and time. The decoder groups adjacent columns in pairs for
the feed-forward layers only, adding about 98 MiB of GPU activation storage
when the grid has multiple columns. Attention and blending remain tile-local.
`Result::video_decode.ffn_tiles` reports the maximum group size.
That path may change rounding. Select `sage` explicitly
to retain the native video attention while using SageAttention in the denoiser.
Set `fusion` to `off` to use host blending and separate residuals.

Inspect `Result::video_decode` in C++ or `uc_execution(result)` in C.
The CLI records `video_path`, `video_reason`, `video_workspace_bytes`,
`video_cudnn_attention` and `pipelined_upload` in result.json. The path is
`gpu_rgb`, `host_rgb_bf16`, `host_rgb_fp32` or `crisp`. The byte count
covers the shared GPU RGB workspace only. It is zero on other paths.

### Opt-in mixed precision for video decoding

Set `fp8_video_ffn` to `true` in the CLI request or C++ `Request` to
quantize the two feed-forward projections in each video decoder block.
The default is `false`. This requires a BF16 decoder in fast or experimental
mode. The standard decoder also requires GPU blending. The option applies
to the current weights, including the optional BF16 CrispVAE decoder.
It does not select another model or modify encoding or audio.
Each weight matrix is packed into E4M3 once per decode. Input scales
are computed per projection and tile batch. Outputs and biases stay BF16.
The reported `video_reason` is `fp8_ffn` when enabled. Compare fine texture
and temporal stability with the same decoder and seed.

For repeated calls, construct `undercrank::Session session(models)` and
call `session.run(request, progress)`. Optimized modes retain the last
encoded input and, when space permits, the main stack. Changing a seed
regenerates the noise. Call `session.clear()` to release the caches. Use
one session per worker on a fixed CUDA device. Keep model files unchanged.
Single-use `generate` calls retain no state.

Optional CMake flags are `-DUC_CUDNN=ON` with cuDNN headers and libraries
on the CMake search path and `-DUC_SAGE_ROOT="$SAGE_ROOT"` with a
local [SageAttention](https://github.com/thu-ml/SageAttention) 2.2 checkout
(tested with revision `eed55afe8c3213a2e32a7d6aec150fd79d6e49f5`).
The latter builds its CUDA template kernel using local copies of the
headers with framework includes removed. The original source tree is left
unchanged. With fusion enabled, SageAttention packs four V values at a time.
For a single-architecture SM 120 build on the RTX 5090, fused SageAttention
at 32,209 tokens and from 98,304 through 131,072 tokens uses a dedicated
kernel. It prefetches K and V through
TMA and preserves the existing INT8 Q/K and FP8 V formats. When no peak
reduction is requested, one 32-channel Q slice stays in registers across
K/V tiles. Other lengths
and unavailable tensor maps use the SageAttention template.

### Fast Ref2VA Turbo preset

Use these fields with a Ref2VA request and the pruned INT8 model.

```json
{
  "mode": "fast", "steps": 8, "video_shift": 6, "audio_shift": 3,
  "adapters": [{"kind": "ref_turbo_v11", "path": "turbo.safetensors"}]
}
```

With the default condition time, automatic attention, enabled fusion and
one full-strength Ref Turbo v1.1 adapter, the RTX 5090 TMA path uses
dynamic selection at tau 1.3 with weighted summaries on steps 2–8.
The first step uses all keys. To keep the previous steps 3–8 schedule,
set `"sparse_start_step": 3` in CLI JSON or `request.denoise.sparse_start_step = 3`
in C++. In C use `uc_generate_fast_from` with start step 3. An explicit
start step in fast mode still requires the preset's eligibility conditions.
This is an approximation and may change motion, details and audio.
The preset requires INT8 main projections, a supported token count above
and at least one complete generated-video query group. Other schedules,
custom adapter combinations, layer observers and unavailable TMA paths
keep the previous attention behavior. To opt out, use `"fast_sparse": false`
in CLI JSON or set `request.denoise.fast_sparse = false` in C++.
In C, `uc_generate` applies the preset and
`uc_generate_sparse` with a zero keep percentage disables it.

Check `sparse_reason` and the effective `sparse_tau` in the CLI result or
C++ statistics (`uc_sparse_reason` and `uc_sparse_tau` in C). The active
preset reports `fast_ref_turbo`, seven sparse updates by default and tau 1.3. A request
that uses all tiles without routing reports zero sparse updates. The CLI
also reports the actual one-based `sparse_start_step`, or zero when off.

For an eight-step dynamic schedule, set the optional `sparse_middle_tau`
in CLI JSON or C++ `DenoiseOptions`. Zero keeps the usual threshold.
A positive value overrides it only for steps 4 through 7 inclusive.
For example, the eligible fast profile with `"sparse_middle_tau": 1.5`
uses all keys on step 1, tau 1.3 on steps 2 and 3, tau 1.5 on steps
4 through 7 and tau 1.3 on step 8. A nonzero override fails if dynamic
routing is unavailable. The CLI and C++ statistics report both thresholds.

In C, call `uc_generate_tuned` to combine these independent options.
For the eligible fast profile, the following call enables both. Use
`uc_sparse_middle_tau(result)` to read the override.

```c
uc_status status = uc_generate_tuned(session, &request, 0, 0.0f, 1, 0, 1,
                                     1.5f, 1, progress, user, &result);
```

For seed comparisons, keep the prompt, ordered references, model, adapter,
seed, canvas, frame count, steps and shifts unchanged. Switching off
`fast_sparse` retains SageAttention and BF16 video decoding. To compare
against dense higher-precision attention, use `balanced` or `reference`.
The quantization of the weights and the Turbo adapter are independent of
these switches. Re-run from the original seed when changing the sampler path.

### Experimental sparse video attention

For pruned INT8 models with fused SageAttention on the RTX 5090, choose
one of the following options in an `experimental` CLI request or C++
`DenoiseOptions`. Both default to zero, leaving routing disabled.

* `sparse_keep_percent` (integer 1–100) sets a fixed fraction per group.
  Use 100 to test routing with all tiles selected.
* `sparse_tau` (positive finite number) varies the count per head and
  query group, layer and step. For example, set `"sparse_tau": 1.0` and
  omit `sparse_keep_percent`. A tile is selected when its pooled score
  reaches the candidate mean plus tau times the population standard
  deviation. Increasing tau generally retains fewer tiles. A uniform
  distribution retains all tiles. Dynamic selection reserves space for
  a full list even when few tiles are selected.

Routing requires one of the TMA lengths above, at least three
steps and a contiguous generated-video suffix with a full query tile.
Unsupported explicit configurations fail. The first two steps normally use
all keys. With dynamic routing only, use `"sparse_start_step": 2` to try
starting one step earlier, or 3 for the usual schedule. The C equivalent
is `uc_generate_sparse_dynamic_from`. For example, combine
`"mode": "experimental"`, `"sparse_tau": 1.3` and `"sparse_start_step": 2`
to route seven out of eight updates. Only generated-video tiles are eligible.
Every 128-query group retains local 64-key tiles, all conditioning
and audio keys, and both final tiles. Non-video and mixed query groups
use all keys. These protections cannot guarantee identical motion or
audio as later layers consume changed activations.

By default, one weighted key and value per remaining tile contributes
to the same softmax. Set `sparse_summaries` to false to omit those
contributions. Use `uc_generate_sparse` for a fixed percentage or
`uc_generate_sparse_dynamic` for a positive tau in the C API.

Check `sparse_updates` and `sparse_retained_percent` in the CLI output
or C++ statistics (`uc_sparse_updates`, `uc_sparse_retained_percent`
in C). The percentage measures eligible tiles computed in full across
all routed steps, including local tiles and excluding prefix and final
tiles. It is zero when routing is disabled. Compare outputs before
adopting a setting.

### Projection and decoder fusion

For FP8 output projection, the fused kernel also reduces the rounded BF16
values as it stores them. This saves a separate pass over the attention
output. Fusion can select measured cuBLASLt algorithms for FP8 QKV and
FC1 at 32,224 padded rows. The cuDNN video path reuses a rotary table
across decoder blocks and tiles and can select a BF16 FC1 algorithm at
1,797 rows. These algorithm overrides require the tested GPU configuration,
cuBLASLt 130400, and a validated non-split algorithm with zero workspace.
Other configurations keep the standard selection. Set `fusion` to `off`
to use the scalar V conversion, SageAttention template, separate reductions,
standard projection selection and host video blending.

At 65,536 or more packed rows, fused Sage requests can reuse the BF16 QKV
storage for attention output and four row tiles of the first feed-forward
projection. Each main block needs FP8 QKV and FC1 with a shared FC1
activation scale across tiles, or INT8 QKV and FC1 with per-row activation
scales. External adapters are supported in this layout when all these
projections use INT8. The low-rank FC1 projection runs over the full
sequence before the expansion runs per tile. Layer tracing must be off
and text must occupy at most a quarter of the packed sequence.

For 98,304 through 131,072 packed rows, fused Sage on the RTX 5090 also
enables a dedicated INT8 ConvRot kernel for H3 QKV and FC1. It keeps INT32
sums in registers and applies the activation and weight scales before
writing BF16. It processes complete groups of 4,096 rows. The remainder
uses cuBLAS and a separate output conversion. If tensor maps are unavailable
or fusion is off, the separate path handles the whole projection.

For a single Ref Turbo v1.1 adapter at unit strength, the compact INT8
ConvRot FC1 path on this device also combines rank-128 LoRA expansion,
residual addition and SwiGLU. It preserves the BF16 rounding points and
uses the existing output buffer. Multiple adapters, other scales or ranks,
and unfused execution keep the separate operations.

An all-INT8 main stack can release the unpack buffer after text refinement
when all projections fit the activation buffer. Row tags and timestep controls
are uploaded during setup. Full residency still depends on available memory
and the configured reserve. On a cold, fully resident long INT8 request
with fused SageAttention and automatic graphs, the first update can upload
each layer on a copy stream while earlier layers run. Two pinned host buffers
hold up to 744 MiB in total. Subsequent updates use graphs and reuse all
resident weights. Check `result.stats.pipelined_upload` in C++. Set
`prefetch` to `off` or force graphs on to finish loading before step one.
A session can release the layers before decoding to preserve decoder headroom.

On a condition cache miss, automatic prefetch can also overlap Qwen INT8
weight transfers with computation for sequences of at least 1,024 tokens.
A single Ref2VA still of at least 1,048,576 pixels can run its VAE encoder
alongside tokenization, vision and language processing. The worker uses
the caller's CUDA device. Progress callbacks stay on the calling thread.
Automatic scheduling requires a non-reference mode and at least 16 GiB
of free device memory at the start of conditioning. Explicit `on` bypasses
these two checks. Use `"prefetch": "off"` to serialize both paths and disable
DiT prefetch. The CLI reports `text_prefetch` and `parallel_reference` in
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
  "seed": 151215, "steps": 3, "mode": "balanced"
}
```

The CLI accepts optional `video_shift`, `audio_shift`, `condition_time`,
`max_device_blocks`, `reserve_bytes`, `integrated_turbo` and `attention`
(`auto`, `native`, `cudnn`, `sage`). Feature settings `fusion`, `graphs`, `prefetch`,
`fp8_fc2` and `bf16_video` take `auto`, `off` or `on`.
An optional `media` array contains objects with a `kind` of `first` or
`last` for FL2VA and `image`, `video` or `audio` for Ref2VA. Use `rgb`
and `pcm` paths to raw data in the same formats as the output. Set
`frames`, `height` and `width` for a video. An optional `adapters` array
takes objects with `path`, `kind` (`ordinary` or `ref_turbo_v11`),
`strength` and `alpha`. Ctrl-C cancels at the next callback.

The CLI creates a new directory with `video.rgb` (uint8 THWC),
`audio.f32le` (float32 little-endian, left channel then right) and
`result.json` (dimensions, timing and memory statistics). An existing
output directory is rejected. No media codecs are required.

Include `undercrank/undercrank.h` and link with `-lundercrank`. Initialize
`uc_models` with `UC_ABI_VERSION` and the local model paths. Call
`uc_create`, fill a request from `uc_default_request()` and pass it
to `uc_generate`. Calls are synchronous. Read `uc_rgb`, `uc_pcm` and
`uc_statistics` before `uc_release`. A result is independent of the
session. Call `uc_clear` between requests to drop cached state or
`uc_destroy` to release the session. Check each status and inspect
`uc_last_error()` on failure. Do not destroy or reuse the session
inside a callback or while a call is in progress.

An optional `models.crisp_vae` file selects the 24-layer BF16 CrispVAE
decoder in fast or experimental mode. Leave `bf16_video` on auto. The
original VAE directory is still required for normalization and conditioning.
This changes the decoder and should be evaluated separately from attention.

To limit device memory, use `max_device_blocks` (1–50, including transfer
slots) and `reserve_bytes` (free space to set aside when loading the main
stack). If the initial stack allocation fails partway through, the runtime
uses the fully loaded blocks to plan streaming. Automatic prefetch falls
back to a single synchronous slot if it cannot pin both host buffers.
A forced graph requires full residency. Allocation errors during sampling
stop the request.
