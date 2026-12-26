#ifndef UNDERCRANK_C_H
#define UNDERCRANK_C_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define UC_ABI_VERSION 1
typedef struct uc_session uc_session;
typedef struct uc_result uc_result;
typedef enum { UC_OK, UC_INVALID, UC_CANCELLED, UC_FAILED } uc_status;
typedef enum { UC_FL2VA, UC_REF2VA } uc_task;
typedef enum { UC_REFERENCE, UC_BALANCED, UC_FAST, UC_EXPERIMENTAL } uc_mode;
typedef enum { UC_AUTO, UC_OFF, UC_ON } uc_toggle;
typedef enum { UC_DEFAULT_ATTENTION, UC_NATIVE, UC_CUDNN, UC_SAGE } uc_attention;
typedef enum { UC_FIRST, UC_LAST, UC_IMAGE, UC_VIDEO, UC_AUDIO } uc_kind;
typedef enum { UC_ORDINARY, UC_REF_TURBO_V11 } uc_adapter_kind;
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
    uc_mode mode;
    uc_attention attention;
    uc_toggle fusion, graphs, prefetch, fp8_fc2, bf16_video, reuse_conditions, keep_layers;
    size_t reserve_bytes;
    int max_device_blocks;
    const uc_media *media;
    size_t media_count;
    const uc_adapter *adapters;
    size_t adapter_count;
    int integrated_turbo;
} uc_request;

typedef struct {
    size_t resident, streamed, slots;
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
uc_request uc_default_request(void);
uc_status uc_create(const uc_models *models,uc_session **session);
void uc_destroy(uc_session *session);
uc_status uc_clear(uc_session *session);
uc_status uc_generate(uc_session *session,const uc_request *request,
                      uc_progress progress,void *user,uc_result **result);
// UC_FAST only. Override the preset start (2 or 3) without changing eligibility.
uc_status uc_generate_fast_from(uc_session *session,const uc_request *request,int start_step,
                               uc_progress progress,void *user,uc_result **result);
// Explicit experimental routing. keep_percent=0 also opts out of automatic fast routing.
uc_status uc_generate_sparse(uc_session *session,const uc_request *request,
                             int keep_percent,int summaries,
                             uc_progress progress,void *user,uc_result **result);
// Select per head and query tile. tau must be finite and positive.
uc_status uc_generate_sparse_dynamic(uc_session *session,const uc_request *request,
                                     float tau,int summaries,
                                     uc_progress progress,void *user,uc_result **result);
// Experimental one-based first routed step, either 2 or 3.
uc_status uc_generate_sparse_dynamic_from(uc_session *session,const uc_request *request,
                                          float tau,int summaries,int start_step,
                                          uc_progress progress,void *user,uc_result **result);
// Independent opt-ins. Zero middle_tau preserves the base threshold.
// Set start_step=0 for the mode default. Existing entry points disable both.
uc_status uc_generate_tuned(uc_session *session,const uc_request *request,
                            int keep_percent,float tau,int summaries,int start_step,int fast_sparse,
                            float middle_tau,int fp8_video_ffn,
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
