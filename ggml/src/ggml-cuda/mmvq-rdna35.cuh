#pragma once

#include "common-context.cuh"
#include "mm.cuh"

// whether a gate/up pair can take the fused kernel, whose output must then not be allocated over src1
bool ggml_cuda_mmvq_rdna35_gate_up(const ggml_tensor * up, const ggml_tensor * gate);

// Drops the packed copies of weights in [data, data + size). Call it before that memory is written or freed.
void ggml_cuda_mmvq_rdna35_forget(const void * data, size_t size);

// Runs the MUL_MAT (or the fused gate/up/SWIGLU) on the RDNA3.5 decode kernels when the device, types and shape fit them.
// Returns false without launching anything otherwise. GGML_HIP_RDNA35_MMVQ=0 disables it.
bool ggml_cuda_mmvq_rdna35(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
    const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion);

// The same for a batch of columns (Q4_K and Q6_K, one matrix on each side). GGML_HIP_RDNA35_MMQ=0 disables it.
bool ggml_cuda_mmq_rdna35(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
    const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion);
