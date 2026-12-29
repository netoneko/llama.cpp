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

// whether the kernels take this MUL_MAT when nothing is fused into it: they have no fused bias, and a separate ADD costs less than
// the generic kernel
bool ggml_cuda_mmvq_rdna35_plain(const ggml_tensor * mm);

// The same for a batch of columns (Q4_K and Q6_K, one matrix on each side). GGML_HIP_RDNA35_MMQ=0 disables it.
bool ggml_cuda_mmq_rdna35(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
    const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion);

// columns from which that beats ggml's few-column paths (GGML_HIP_RDNA35_MMQ_MIN_COLS overrides it)
int64_t ggml_cuda_mmq_rdna35_min_cols();

// gate/up/SWIGLU for a batch of columns, the products in between never written. False if it does not fit.
bool ggml_cuda_mmq_rdna35_gate_up(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * glu);

// Q2_0 weights are packed in place on first use by the kernels above. Everything else that reads the memory of a tensor calls this first and
// gets the native blocks back. Cheap when nothing in [data, data + size) is packed.
void ggml_cuda_rdna35_native(const void * data, size_t size);

// Forgets all of a buffer that is about to be freed.
void ggml_cuda_rdna35_free_buffer(const void * data, size_t size);

// The FP16 activation shared between the consumers of a tensor: call at the start of each graph and when the context goes.
void ggml_cuda_rdna35_graph_begin(const ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph);
void ggml_cuda_rdna35_free(const ggml_backend_cuda_context * ctx);
