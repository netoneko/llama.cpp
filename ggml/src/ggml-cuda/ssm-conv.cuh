#include "common-context.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);

// ssm_conv + silu on [window | x] without the concat: the d_conv - 1 window columns are read from the recurrent
// state, x in place, and the last n_dst columns of [window | x] are stored back. strides in elements
// T: the type of x and the result, the window is read rounded to T
template <typename T>
struct ggml_cuda_ssm_conv_state {
    const float *   state;    // element (channel, column, seq) is at channel*state_sc + column*state_sj + seq*state_ss
    int64_t         state_sc;
    int64_t         state_sj;
    int64_t         state_ss;
    const int32_t * cols;     // [d_conv - 1] window columns per seq, null: the first d_conv - 1 columns
    int64_t         cols_ss;
    const T *       x;        // [channels, n_t] per seq
    int64_t         x_st;
    int64_t         x_ss;
    float *         store;    // as state
    int64_t         store_sc;
    int64_t         store_sj;
    int64_t         store_ss;
    int64_t         n_dst;
};

template <typename T>
void ggml_cuda_op_ssm_conv_state(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_state<T> & args, const ggml_tensor * conv_w, ggml_tensor * silu_dst);

// One token of LFM's gated short convolution, a thread per channel:
//   v = b*x;  y = c*(sum of w[h]*state[h] over the history + w[n_hist]*v);  the history moves up by one and takes v.
struct ggml_cuda_gated_conv_step {
    const float * b;
    const float * x;
    const float * c;
    const float * w;     // [n_hist + 1, channels]
    float       * state; // [n_hist, channels], read and written in place
    float       * y;
    int           n_hist;
    int           channels;
    int64_t       stride; // floats between two tokens of b, x and c (batch only)
};
void ggml_cuda_op_gated_conv_step(ggml_backend_cuda_context & ctx, const ggml_cuda_gated_conv_step & args);

// The same for n_tokens of one sequence, b, x, c and y being [channels, n_tokens]. The rows stay as they are: a thread
// takes four channels down the tokens. y may be c but must not overlap b or x; the history comes from `state` and goes to
// args.state in a second launch.
void ggml_cuda_op_gated_conv_batch(ggml_backend_cuda_context & ctx, const ggml_cuda_gated_conv_step & args, const float * state, int n_tokens);
