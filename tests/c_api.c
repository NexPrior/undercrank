#include <undercrank/undercrank.h>
#include <stdio.h>
#include <math.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"C API failure at %d\n",__LINE__); return 1; } } while (0)
static int cancel_before_io(void *user,uc_stage stage,int step,int count) {
    (void)user; (void)step; (void)count;
    return stage!=UC_TEXT_STAGE;
}
int main(void) {
    uc_models models={UC_ABI_VERSION,"tokenizer","text","transformer","video","audio",UC_FL2VA};
    uc_request request=uc_default_request();
    uc_session* session=NULL;
    uc_result* result=NULL;
    CHECK(uc_execution(NULL).video_path==NULL);
    CHECK(!uc_pipeline(NULL).parallel_model && !uc_pipeline(NULL).reused_images);
    CHECK(!uc_conditioning(NULL).text_prefetch && !uc_conditioning(NULL).parallel_reference);
    CHECK(uc_create(NULL,&session)==UC_INVALID && !session);
    CHECK(uc_create(&models,&session)==UC_OK && session);
    CHECK(request.steps==36 && request.video_shift==12 && request.audio_shift==3);
    CHECK(uc_generate(session,&request,NULL,NULL,&result)==UC_INVALID && !result);
    CHECK(uc_last_error()[0]);
    request.prompt="Test";
    request.width=request.height=128;
    request.frames=22;
    CHECK(request.mode==0 && request.fp8_video_ffn==UC_AUTO && request.sparse_middle_tau==UC_AUTO_MIDDLE_TAU);
    CHECK(uc_generate(session,&request,cancel_before_io,NULL,&result)==UC_INVALID && !result);
    CHECK(strstr(uc_last_error(),"mode"));
    request.mode=(uc_mode)3;
    CHECK(uc_generate(session,&request,cancel_before_io,NULL,&result)==UC_INVALID && !result);
    request.mode=UC_QUALITY;
    request.attention=UC_NATIVE;
    request.fast_sparse=0;
    request.media_count=1;
    CHECK(uc_generate(session,&request,NULL,NULL,&result)==UC_INVALID && !result);
    request.media_count=0;
    CHECK(uc_sparse_updates(NULL)==0 && uc_sparse_middle_tau(NULL)==0);
    CHECK(request.decode_audio && request.sparse_summaries);
    CHECK(uc_sparse_tau(NULL)==0 && !uc_sparse_reason(NULL) && uc_sparse_retained_percent(NULL)==0);
#define INVALID() CHECK(uc_generate(session,&request,NULL,NULL,&result)==UC_INVALID && !result)
    CHECK(request.max_device_blocks==0);
    request.max_device_blocks=-1; INVALID();
    request.max_device_blocks=51; INVALID();
    request.max_device_blocks=8; request.graphs=UC_ON; INVALID();
    request.max_device_blocks=1; request.graphs=UC_AUTO; request.prefetch=UC_ON; INVALID();
    request.max_device_blocks=0; request.prefetch=UC_AUTO;
    request.sparse_middle_tau=1.5f; INVALID();
    request.sparse_middle_tau=NAN; INVALID();
    request.sparse_middle_tau=0;
    request.fp8_video_ffn=(uc_toggle)3; INVALID();
    request.fp8_video_ffn=UC_ON; request.bf16_video=UC_OFF; INVALID();
    request.fp8_video_ffn=UC_AUTO; request.bf16_video=UC_AUTO;
    request.decode_audio=2; INVALID(); request.decode_audio=1;
    request.video_attention=UC_SAGE; INVALID(); request.video_attention=UC_DEFAULT_ATTENTION;
    request.sparse_tau=-1; INVALID();
    request.sparse_tau=NAN; INVALID();
    request.sparse_tau=INFINITY; INVALID();
    request.sparse_tau=1.3f; request.sparse_start_step=37; INVALID();
    request.sparse_start_step=1; request.sparse_keep_percent=20; INVALID();
    request.sparse_tau=0; request.sparse_keep_percent=101; INVALID();
    request.sparse_keep_percent=20; request.sparse_summaries=-1; INVALID();
    uc_destroy(session);
    models.audio_vae=NULL;
    models.crisp_vae="decoder";
    CHECK(uc_create(&models,&session)==UC_OK);
    request.sparse_keep_percent=request.sparse_start_step=0;
    request.sparse_summaries=1;
    INVALID();
    request.decode_audio=0;
    for (int mode=UC_QUALITY;mode<=UC_FAST;++mode) {
        request.mode=(uc_mode)mode;
        request.bf16_video=UC_OFF; INVALID();
        request.bf16_video=UC_ON;
        CHECK(uc_generate(session,&request,cancel_before_io,NULL,&result)==UC_CANCELLED && !result);
    }
    request.abi_version=0;
    CHECK(uc_generate(session,&request,NULL,NULL,&result)==UC_INVALID && !result);
    size_t n=7;
    CHECK(!uc_pcm(result,&n) && n==0 && !uc_rgb(result,NULL));
    CHECK(uc_clear(session)==UC_OK);
    uc_release(result);
    uc_destroy(session);
    return 0;
}
