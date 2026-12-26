# Playback and diagnostics

By default the CLI writes three files to a new directory. For the example in the README,
the raw byte counts are `124 × 448 × 768 × 3` for video and `165600 × 2 × 4`
for audio. The audio duration is rounded to a 40 Hz grid.

| File | Layout |
| --- | --- |
| `video.rgb` | Packed RGB8 in frame, row, column, channel order, 24 fps |
| `audio.f32le` | All left samples followed by all right samples, float32 little-endian, 32 kHz |
| `result.json` | Dimensions, rates, seed, execution paths, memory statistics and timing |

With `"decode_audio": false`, the CLI omits `audio.f32le` and reports
zero samples. The muxing example below assumes audio decoding is enabled.

## Make a playable file

Run in the directory containing `out/` with FFmpeg (libx264 and AAC) and jq
installed. Read the planar audio as one long mono stream, split it at the
channel boundary and join the two channels. Reading the input directly as
interleaved stereo will scramble the audio.

```sh
size=$(jq -r '"\(.width)x\(.height)"' out/result.json)
n=$(jq -r '.samples_per_channel' out/result.json)
ffmpeg -n -f rawvideo -pixel_format rgb24 -video_size "$size" -framerate 24 -i out/video.rgb \
  -f f32le -ar 32000 -ac 1 -i out/audio.f32le \
  -filter_complex "[1:a]asplit=2[l][r];[l]atrim=end_sample=$n,asetpts=PTS-STARTPTS[L];[r]atrim=start_sample=$n,asetpts=PTS-STARTPTS[R];[L][R]join=inputs=2:channel_layout=stereo:map=0.0-FL|1.0-FR[a]" \
  -map 0:v -map '[a]' -c:v libx264 -pix_fmt yuv420p -crf 18 -c:a aac out/clip.mp4
```

The example encodes a lossy viewing copy. Keep the raw buffers for numeric checks.

## What happened during generation?

- `generation_seconds` starts before the CLI reads the request and ends after
  inference returns. `with_raw_io_seconds` also covers writing the raw buffers.
  Neither measures MP4 encoding. OS page caching can affect both numbers.
- `max_device_blocks` records the request (0 for automatic planning).
  `device_blocks` is the planned capacity, equal to `resident` plus
  `slots`. `slots` is 0 for full residency, 1 for synchronous streaming
  and 2 for overlapped streaming. `retained_blocks` counts cached blocks
  after planning for decode. The single-use CLI retains none.
- `resident` and `streamed` count main transformer blocks. Zero streamed
  blocks still allows initial uploads, conditioning and decoder transfers.
  `free_after_load` is a snapshot in bytes, not peak free memory.
- `attention` is the effective C API backend number (1 native, 2 cuDNN,
  3 SageAttention). `sparse_updates` of zero means no sparse updates ran.
  Inspect `sparse_reason` before attributing a speed difference to sparsity.
- `video_path` and `video_reason` identify the decoder path and why it was
  selected. `gpu_rgb` blends on the GPU. Host paths can increase transfers.

## Common failures

- **Missing backend** — Build the requested backend. For the standard
  build select `"mode": "quality"` and `"attention": "native"` explicitly.
- **Sparse attention unavailable** — Check the [requirements](guide.md#fast-schedule).
  To run dense SageAttention, set `fast_sparse` to false and remove explicit
  sparse settings.
- **Missing reference** — Ref2VA needs an image, clip or audio input. For
  text alone, use FL2VA with the corresponding transformer.
- **Out of memory** — Omit `max_device_blocks` for automatic placement.
  When forcing graph replay all layers must fit. Activation and decoder
  storage also depend on input size. A failed pinned host allocation stops
  the request. Explicitly disabling prefetch avoids these staging buffers.
- **Raw input size mismatch** — Check the byte counts, image dimensions and
  sample layout. PNG, JPEG, WAV and MP4 containers require conversion first.
- **Cancelled** — The CLI exits with code 130 on cooperative cancellation.
- **Write failed** — Check available disk space and permissions. Use a new
  directory for the next run.
