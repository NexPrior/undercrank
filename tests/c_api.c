#include <undercrank/undercrank.h>
#include <stdio.h>
#include <math.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"C API failure at %d\n",__LINE__); return 1; } } while (0)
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
    request.media_count=1;
    CHECK(uc_generate(session,&request,NULL,NULL,&result)==UC_INVALID && !result);
    request.media_count=0;
    CHECK(uc_sparse_updates(NULL)==0 && uc_sparse_middle_tau(NULL)==0);
    CHECK(uc_generate_tuned(session,&request,0,0,1,0,1,1.5f,0,NULL,NULL,&result)==UC_INVALID && !result);
    CHECK(uc_generate_tuned(session,&request,0,0,1,0,1,0,1,NULL,NULL,&result)==UC_INVALID && !result);
    CHECK(uc_generate_tuned(session,&request,0,0,1,0,1,NAN,0,NULL,NULL,&result)==UC_INVALID && !result);
    CHECK(uc_generate_tuned(session,&request,0,0,1,0,1,0,2,NULL,NULL,&result)==UC_INVALID && !result);
    CHECK(uc_generate_fast_from(session,&request,3,NULL,NULL,&result)==UC_INVALID && !result);
    request.mode=UC_FAST;
    CHECK(uc_generate_fast_from(session,&request,1,NULL,NULL,&result)==UC_INVALID && !result);
    CHECK(uc_generate_fast_from(session,&request,4,NULL,NULL,&result)==UC_INVALID && !result);
    request.mode=UC_REFERENCE;
    CHECK(uc_sparse_tau(NULL)==0 && !uc_sparse_reason(NULL));
    CHECK(uc_generate_sparse_dynamic_from(session,&request,1.3f,1,1,NULL,NULL,&result)==UC_INVALID && !result);
    CHECK(uc_generate_sparse_dynamic_from(session,&request,1.3f,1,4,NULL,NULL,&result)==UC_INVALID && !result);
    CHECK(uc_sparse_retained_percent(NULL)==0);
    CHECK(uc_generate_sparse_dynamic(session,&request,0,1,NULL,NULL,&result)==UC_INVALID && !result);
    CHECK(uc_generate_sparse_dynamic(session,&request,-1,1,NULL,NULL,&result)==UC_INVALID && !result);
    CHECK(uc_generate_sparse_dynamic(session,&request,NAN,1,NULL,NULL,&result)==UC_INVALID && !result);
    CHECK(uc_generate_sparse_dynamic(session,&request,INFINITY,1,NULL,NULL,&result)==UC_INVALID && !result);
    CHECK(uc_generate_sparse_dynamic(session,&request,.9f,2,NULL,NULL,&result)==UC_INVALID && !result);
    CHECK(uc_generate_sparse(session,&request,101,1,NULL,NULL,&result)==UC_INVALID && !result);
    CHECK(uc_generate_sparse(session,&request,20,-1,NULL,NULL,&result)==UC_INVALID && !result);
    request.abi_version=0;
    CHECK(uc_generate(session,&request,NULL,NULL,&result)==UC_INVALID && !result);
    size_t n=7;
    CHECK(!uc_pcm(result,&n) && n==0 && !uc_rgb(result,NULL));
    CHECK(uc_clear(session)==UC_OK);
    uc_release(result);
    uc_destroy(session);
    return 0;
}
