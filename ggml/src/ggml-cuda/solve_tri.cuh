#include "common-context.cuh"

void ggml_cuda_op_solve_tri(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Does this solve go to BLAS (beyond the fast kernel's sizes)?
bool ggml_cuda_solve_tri_needs_blas(const ggml_tensor * dst);
