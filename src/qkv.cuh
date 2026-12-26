#pragma once
#include "linear.cuh"

namespace undercrank::detail {

// The returned order of heuristic candidates is not stable. Match the
// measured non-split algorithm on the tested device and library only.
enum class Projection { fp8, video_fc1 };
inline bool select_projection(cublasLtHandle_t lt, cublasLtMatmulDesc_t op,
                       cublasLtMatrixLayout_t a, cublasLtMatrixLayout_t b,
                       cublasLtMatrixLayout_t d, cublasLtMatmulAlgo_t& choice,
                       Projection projection=Projection::fp8) {
    const bool video=projection==Projection::video_fc1;
    if (cublasLtGetVersion()!=130400) return false;
    int device;
    cudaDeviceProp prop{};
    check_cuda(cudaGetDevice(&device),"current device");
    check_cuda(cudaGetDeviceProperties(&prop,device),"device properties");
    if (prop.major!=12 || prop.minor!=0 || prop.multiProcessorCount!=170) return false;

    cublasLtMatmulPreference_t pref{};
    if (cublasLtMatmulPreferenceCreate(&pref)!=CUBLAS_STATUS_SUCCESS) return false;
    cublasLtMatmulHeuristicResult_t options[8]{};
    int found=0;
    auto status=cublasLtMatmulAlgoGetHeuristic(lt,op,a,b,d,d,pref,8,options,&found);
    cublasLtMatmulPreferenceDestroy(pref);
    if (status!=CUBLAS_STATUS_SUCCESS) return false;
    for (int i=0;i<found;++i) {
        const auto& item=options[i];
        if (item.state!=CUBLAS_STATUS_SUCCESS || item.workspaceSize!=0) continue;
        auto matches=[&](cublasLtMatmulAlgoConfigAttributes_t attr,int expected) {
            int value=0;
            std::size_t used=0;
            return cublasLtMatmulAlgoConfigGetAttribute(&item.algo,attr,&value,sizeof(value),&used)
                ==CUBLAS_STATUS_SUCCESS && used==sizeof(value) && value==expected;
        };
        if (matches(CUBLASLT_ALGO_CONFIG_ID,video ? 21 : 67) && matches(CUBLASLT_ALGO_CONFIG_TILE_ID,video ? 18 : 24) &&
            matches(CUBLASLT_ALGO_CONFIG_STAGES_ID,video ? 15 : 36) && matches(CUBLASLT_ALGO_CONFIG_SPLITK_NUM,1) &&
            matches(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,0)) {
            auto algo=item.algo;
            const int custom=video ? 0 : 31;
            if (cublasLtMatmulAlgoConfigSetAttribute(&algo,CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,
                    &custom,sizeof(custom))!=CUBLAS_STATUS_SUCCESS) continue;
            cublasLtMatmulHeuristicResult_t result{};
            if (cublasLtMatmulAlgoCheck(lt,op,a,b,d,d,&algo,&result)!=CUBLAS_STATUS_SUCCESS ||
                result.state!=CUBLAS_STATUS_SUCCESS || result.workspaceSize!=0) continue;
            choice=algo;
            return true;
        }
    }
    return false;
}
} // namespace undercrank::detail
