#ifndef UNDERCRANK_C_H
#define UNDERCRANK_C_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define UC_ABI_VERSION 2
#define UC_AUTO_MIDDLE_TAU (-1.0f)
typedef struct uc_session uc_session;
typedef struct uc_result uc_result;
typedef enum { UC_OK, UC_INVALID, UC_CANCELLED, UC_FAILED } uc_status;
typedef enum { UC_FL2VA, UC_REF2VA } uc_task;
typedef enum { UC_QUALITY=1, UC_FAST } uc_mode;
typedef enum { UC_AUTO, UC_OFF, UC_ON } uc_toggle;
typedef enum { UC_DEFAULT_ATTENTION, UC_NATIVE, UC_CUDNN, UC_SAGE } uc_attention;
typedef enum { UC_FIRST, UC_LAST, UC_IMAGE, UC_VIDEO, UC_AUDIO } uc_kind;
typedef enum { UC_ORDINARY, UC_REF_TURBO_V11, UC_CONFIRMED_ORDINARY } uc_adapter_kind;
typedef enum { UC_TEXT_STAGE, UC_NOISE_STAGE, UC_DENOISE_STAGE, UC_VIDEO_STAGE,
               UC_AUDIO_STAGE, UC_COMPLETE_STAGE } uc_stage;

typedef struct {
    uint32_t abi_version;
    const char *tokenizer, *text_encoder, *transformer, *video_vae, *audio_vae;
    uc_task task;
    const char *crisp_vae; // Optional BF16 decoder override, NULL for the official decoder.
} uc_models;

typedef struct {
    uc_kind kind;
    int frames, height, width;
    const uint8_t *rgb;
    size_t rgb_bytes;
    const float *pcm;
    size_t pcm_values;
} uc_media;

typedef struct {
    const char *path;
    uc_adapter_kind kind;
    float strength, alpha;
} uc_adapter;

typedef struct {
    uint32_t abi_version;
    const char *prompt;
    int frames, height, width;
    uint64_t seed;
    int steps;
    float video_shift, audio_shift, condition_time;
    uc_mode mode; // Required. Zero is invalid.
    uc_attention attention;
    uc_toggle fusion, graphs, prefetch, fp8_fc2, bf16_video, reuse_conditions, keep_layers;
    size_t reserve_bytes;
    int max_device_blocks; // 0 plans from free VRAM, 1..50 fixes capacity including transfer slots.
    const uc_media *media;
    size_t media_count;
    const uc_adapter *adapters;
    size_t adapter_count;
    int integrated_turbo;
    // Video decoder options are independent of denoiser attention.
    uc_attention video_attention; // UC_DEFAULT_ATTENTION, UC_NATIVE or UC_CUDNN
    uc_toggle video_fusion;
    int decode_audio;
    uc_toggle fp8_video_ffn;
    // fast_sparse permits the automatic preset. Set either a percentage
    // or a positive tau to request sparse routing explicitly in any mode.
    int fast_sparse, sparse_keep_percent, sparse_summaries, sparse_start_step;
    float sparse_tau, sparse_middle_tau; // UC_AUTO_MIDDLE_TAU follows the preset. Zero disables it.
} uc_request;

typedef struct {
    size_t resident, streamed, slots, retained_blocks;
    size_t uploaded_bytes, pinned_bytes, free_after_load;
    int graph_launches, fp8_fc2, reused_conditions, reused_layers;
    uc_attention attention;
} uc_stats;

typedef struct {
    const char *video_path, *video_reason;
    size_t video_workspace_bytes;
    int video_cudnn_attention, pipelined_upload;
} uc_execution_info;

typedef struct {
    int text_prefetch, parallel_reference;
} uc_condition_info;

typedef struct {
    size_t reused_images, model_advised_bytes, decoder_advised_bytes;
    int parallel_model, parallel_decoder_weights;
} uc_pipeline_info;

// Return zero to cancel. The callback runs on the calling thread.
typedef int (*uc_progress)(void *user,uc_stage stage,int step,int steps);

// The error message is thread-local and valid until the next operation.
const char *uc_last_error(void);
// Initialize with this function, then set mode to UC_QUALITY or UC_FAST.
uc_request uc_default_request(void);
uc_status uc_create(const uc_models *models,uc_session **session);
void uc_destroy(uc_session *session);
uc_status uc_clear(uc_session *session);
uc_status uc_generate(uc_session *session,const uc_request *request,
                      uc_progress progress,void *user,uc_result **result);
float uc_sparse_middle_tau(const uc_result *result);
int uc_sparse_updates(const uc_result *result);
float uc_sparse_tau(const uc_result *result);
const char *uc_sparse_reason(const uc_result *result);
// Percentage of eligible video tiles computed in full over routed steps.
double uc_sparse_retained_percent(const uc_result *result);
// Pointers stay valid until uc_release. RGB8 is THWC at 24 fps.
// PCM is planar stereo at 32 kHz. The count includes both channels.
const uint8_t *uc_rgb(const uc_result *result,size_t *bytes);
const float *uc_pcm(const uc_result *result,size_t *values);
uc_stats uc_statistics(const uc_result *result);
uc_execution_info uc_execution(const uc_result *result);
uc_condition_info uc_conditioning(const uc_result *result);
uc_pipeline_info uc_pipeline(const uc_result *result);
void uc_release(uc_result *result);

#ifdef __cplusplus
}
#endif
#endif
