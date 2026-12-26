// A HIP runtime without hipBLAS (GGML_HIP_NO_HIPBLAS): the hipBLAS entry points ggml-cuda names,
// each refusing. supports_op keeps every op that would need BLAS off this backend
// (ggml_cuda_mul_mat_needs_blas and friends), so none of these is meant to run; if one does,
// hipblasCreate's refusal stops the program at the first BLAS call with the op's backtrace
// instead of a silent wrong answer.
#ifdef GGML_HIP_NO_HIPBLAS

#include "common.cuh"

static hipblasStatus_t ggml_hip_noblas(const char * fn) {
    GGML_LOG_ERROR("%s: refused, this build has no hipBLAS (GGML_HIP_NO_HIPBLAS); an op needing BLAS reached the GPU\n", fn);
    return HIPBLAS_STATUS_NOT_SUPPORTED;
}

#define NOBLAS(name, ...) extern "C" hipblasStatus_t name(__VA_ARGS__) { return ggml_hip_noblas(#name); }

NOBLAS(hipblasCreate, hipblasHandle_t *)
NOBLAS(hipblasDestroy, hipblasHandle_t)
NOBLAS(hipblasSetStream, hipblasHandle_t, hipStream_t)
NOBLAS(hipblasSetWorkspace, hipblasHandle_t, void *, size_t)
NOBLAS(hipblasSgemm, hipblasHandle_t, hipblasOperation_t, hipblasOperation_t, int, int, int, const float *, const float *, int,
       const float *, int, const float *, float *, int)
NOBLAS(hipblasSgemmBatched, hipblasHandle_t, hipblasOperation_t, hipblasOperation_t, int, int, int, const float *,
       const float * const[], int, const float * const[], int, const float *, float * const[], int, int)
NOBLAS(hipblasSgemmStridedBatched, hipblasHandle_t, hipblasOperation_t, hipblasOperation_t, int, int, int, const float *,
       const float *, int, long long, const float *, int, long long, const float *, float *, int, long long, int)
NOBLAS(hipblasStrsmBatched, hipblasHandle_t, hipblasSideMode_t, hipblasFillMode_t, hipblasOperation_t, hipblasDiagType_t,
       int, int, const float *, const float * const[], int, float * const[], int, int)
NOBLAS(hipblasGemmEx, hipblasHandle_t, hipblasOperation_t, hipblasOperation_t, int, int, int, const void *, const void *,
       hipDataType, int, const void *, hipDataType, int, const void *, void *, hipDataType, int, hipblasComputeType_t,
       hipblasGemmAlgo_t)
NOBLAS(hipblasGemmBatchedEx, hipblasHandle_t, hipblasOperation_t, hipblasOperation_t, int, int, int, const void *,
       const void * [], hipDataType, int, const void * [], hipDataType, int, const void *, void * [], hipDataType, int, int,
       hipblasComputeType_t, hipblasGemmAlgo_t)
NOBLAS(hipblasGemmStridedBatchedEx, hipblasHandle_t, hipblasOperation_t, hipblasOperation_t, int, int, int, const void *,
       const void *, hipDataType, int, hipblasStride, const void *, hipDataType, int, hipblasStride, const void *, void *,
       hipDataType, int, hipblasStride, int, hipblasComputeType_t, hipblasGemmAlgo_t)

#endif // GGML_HIP_NO_HIPBLAS
