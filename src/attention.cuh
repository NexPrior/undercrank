#pragma once
#include "linear.cuh"

namespace undercrank::detail {
// Unmasked self attention on [rows, 3, heads, 128] with FP32 accumulators.
void decoder_attention(const BF* qkv,BF* output,int rows,cudaStream_t stream,int queries=0);
void vision_attention(const BF* qkv,BF* output,int rows,cudaStream_t stream);
void causal_gqa(const BF* q,const BF* k,const BF* v,BF* output,int rows,cudaStream_t stream);
void attention(const BF* qkv,BF* y,int rows,int heads,cudaStream_t stream);
}
