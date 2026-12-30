// MIT License
// Clean-room Maxwell sm_52 2-Stage Exact Cauchy-Schwarz Bit-Plane Vocabulary Output Head (FAST_VHEAD).
// Accelerates large-vocabulary LM_HEAD (ne01 >= 65536, Q6_K / Q8_0) when downstream graph consumers
// only require exact top-K (K <= 64) or argmax (K = 1) logits, guaranteeing 0% false negatives and
// 0-ULP bit-identical winning logits via per-group Cauchy-Schwarz residual L2 upper bounds.

#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

// Inspects cgraph downstream of cgraph->nodes[node_idx] (a MUL_MAT node).
// Returns required exact top-K depth in [1..64] (1 for ARGMAX-only, K for TOP_K(K <= 64))
// if and only if NO other op reads the full logit vector; returns 0 otherwise.
int ggml_cuda_sm52_vhead_inspect_cgraph(const ggml_cgraph * cgraph, int node_idx);

// Scoped thread-local hint set by ggml_cuda_graph_evaluate_and_capture around MUL_MAT dispatch.
void ggml_cuda_sm52_vhead_set_hint(const ggml_tensor * dst, int req_top_k);
int  ggml_cuda_sm52_vhead_get_hint(const ggml_tensor * dst);

// Buffer lifecycle invalidation hooks (called when weight buffers are freed or modified).
void ggml_cuda_sm52_vhead_invalidate_buffer(ggml_backend_buffer_t buffer);
void ggml_cuda_sm52_vhead_invalidate_range(ggml_backend_buffer_t buffer, const void * ptr, size_t size);

// Attempts 2-stage exact Cauchy-Schwarz screened LM_HEAD evaluation on pre-Volta NVIDIA GPUs (sm_52).
// Returns true if launched, false to fall back to standard MMVQ.
bool ggml_cuda_sm52_vhead_try_launch(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const void * src1_q8_1_ptr,
        ggml_tensor * dst,
        float * dst_d,
        int64_t ncols_dst,
        int64_t nchannels_dst,
        int64_t ne3,
        int64_t stride_col_y,
        int64_t stride_col_dst,
        cudaStream_t stream);
