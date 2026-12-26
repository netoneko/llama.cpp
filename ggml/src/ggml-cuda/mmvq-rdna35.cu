// Decode (single-column) matrix-vector kernels for RDNA3.5 (gfx115x), F32 activation in, F32 out.
//
// The activation is rounded to FP16 in LDS and the unpacked weights go through dot2acc with FP32
// accumulation, so there is no separate Q8_1 quantization of src1. Only the shapes in
// ggml_cuda_mmvq_rdna35 are specialized, everything else stays in mmvq.cu.
#include "mmvq-rdna35.cuh"

#ifdef GGML_USE_HIP

#include "common-launch.cuh"

#include <cstdlib>
#include <map>
#include <mutex>
#include <type_traits>

#if defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
#    define MV_HAVE_FDOT2
#endif

namespace {

constexpr int block_k = 256;
constexpr int tile_rows = 4;
constexpr int wave_size = 32;
constexpr int threads = 128;

// Native GGUF byte offsets. All multi-byte fields are little-endian.
constexpr int q4_bytes = 144;
constexpr int q4_decoded_bytes = 148;
constexpr int q4_qs = 16;
constexpr int q6_bytes = 210;
constexpr int q6_qh = 128;
constexpr int q6_scales = 192;
constexpr int q6_d = 208;

enum class Variant { native4, packed4, packed2, decoded4 };


static __host__ __device__ inline size_t tiled_block(int row, int block, int blocks) {
    return (size_t(row / tile_rows) * blocks + block) * tile_rows + row % tile_rows;
}

static __host__ __device__ inline size_t padded_blocks(int rows, int blocks) {
    return (size_t(rows) + tile_rows - 1) / tile_rows * tile_rows * blocks;
}

static __host__ __device__ inline size_t block_index(bool packed, int row, int block, int blocks) {
    return packed ? tiled_block(row, block, blocks) : size_t(row) * blocks + block;
}

using H2 = _Float16 __attribute__((ext_vector_type(2)));
using F4 = float __attribute__((ext_vector_type(4)));
using U2 = uint32_t __attribute__((ext_vector_type(2)));
using U4 = uint32_t __attribute__((ext_vector_type(4)));

template<class T, int Alignment = 1>
__device__ __forceinline__ T read(const void *src) {
    T value;
    __builtin_memcpy(&value, __builtin_assume_aligned(src, Alignment), sizeof(value));
    return value;
}

__device__ __forceinline__ float fp16_bits(uint16_t bits) {
    return float(__builtin_bit_cast(_Float16, bits));
}

// IEEE binary16 encodes consecutive integers beginning at 1024 in consecutive
// bit patterns. A packed half add removes the bias exactly before the dot.
template<int Offset, int First>
__device__ __forceinline__ H2 unpack_pair(uint32_t four_bytes) {
#ifdef MV_HAVE_FDOT2
    constexpr uint32_t select = 0x04000400u | ((First + 1) << 16) | First;
    const uint32_t bits = __builtin_amdgcn_perm(0x64u, four_bytes, select);
#else
    const uint32_t two_bytes = four_bytes >> (8 * First);
    const uint32_t bits = 0x64006400u | ((two_bytes & 0xff00u) << 8) | (two_bytes & 0xffu);
#endif
    const H2 bias = { _Float16(-1024 - Offset), _Float16(-1024 - Offset) };
    return __builtin_bit_cast(H2, bits) + bias;
}

__device__ __forceinline__ float dot_pair(H2 q, H2 x, float acc) {
#ifdef MV_HAVE_FDOT2
    return __builtin_amdgcn_fdot2(q, x, acc, false);
#else
    return acc + float(q[0]) * float(x[0]) + float(q[1]) * float(x[1]);
#endif
}

template<int Offset>
__device__ __forceinline__ float dot_word(uint32_t four_bytes, const H2 *x, float sum) {
    sum = dot_pair(unpack_pair<Offset, 0>(four_bytes), x[0], sum);
    return dot_pair(unpack_pair<Offset, 2>(four_bytes), x[1], sum);
}

// The barrier only orders LDS. __syncthreads() also fences global memory, which on WGP-mode gfx11 is a
// buffer_gl0_inv: every workgroup would throw away the L0 its neighbours just filled with the same activation.
__device__ __forceinline__ void lds_barrier() {
    __barrier(__CLK_LOCAL_MEM_FENCE);
}

// How many of the activation's loads to have in flight at once: a divisor of their number, at most 5. One at a
// time, a K = 7680 group waited out 15 round trips to memory before its first weight.
constexpr int stage_loads(int total) {
    int n = 5;
    while (total % n) {
        --n;
    }
    return n;
}

template<int K, bool GroupSums>
__device__ __forceinline__ void stage_x(const float *x, H2 *pairs, float *sums) {
    static_assert(K % (4 * threads) == 0);
    constexpr int loads = stage_loads(K / (4 * threads));
    #pragma unroll 1
    for (int base = 0; base < K / 4; base += loads * threads) {
        F4 fs[loads];
        #pragma unroll
        for (int i = 0; i < loads; ++i) {
            fs[i] = read<F4, 16>(x + 4 * (base + i * threads + int(threadIdx.x)));
        }
        #pragma unroll
        for (int i = 0; i < loads; ++i) {
            const int j = base + i * threads + int(threadIdx.x);
            const F4 f = fs[i];
            const H2 a = { _Float16(f[0]), _Float16(f[1]) };
            const H2 b = { _Float16(f[2]), _Float16(f[3]) };
            pairs[2 * j] = a;
            pairs[2 * j + 1] = b;
            if constexpr (GroupSums) {
                float sum = (float(a[0]) + float(a[1])) + (float(b[0]) + float(b[1]));
                sum += __shfl_xor(sum, 1);
                sum += __shfl_xor(sum, 2);
                sum += __shfl_xor(sum, 4);
                if ((j & 7) == 0) {
                    sums[j / 8] = sum;
                }
            }
        }
    }
    lds_barrier();
}

template<int Lanes>
__device__ __forceinline__ float reduce_row(float sum) {
    #pragma unroll
    for (int step = Lanes / 2; step >= 1; step /= 2) {
        sum += __shfl_xor(sum, step);
    }
    return sum;
}

template<int Lanes>
inline int grid_size(int rows) {
    constexpr int rows_per_group = threads / Lanes;
    return (rows - 1) / rows_per_group + 1;
}

constexpr int q4_lanes = 8;

template<Variant Layout>
struct Q4Slice {
    using Header = std::conditional_t<Layout == Variant::decoded4, U2, U4>;
    U4 nibble_words;
    Header header;
};

template<Variant Layout>
__device__ __forceinline__ Q4Slice<Layout> load_q4(const uint8_t *weights, int row, int block,
                                                  int blocks, size_t count, int lane) {
    constexpr bool packed = Layout != Variant::native4;
    const size_t index = block_index(packed, row, block, blocks);
    const uint8_t *header = packed ? weights + 128 * count + 16 * index
                                   : weights + q4_bytes * index;
    const uint8_t *qs = packed ? weights + 128 * index : header + q4_qs;
    if constexpr (Layout == Variant::decoded4) {
        const uint32_t dm = read<uint32_t, 4>(weights + 144 * count + 4 * index);
        const uint32_t pair = read<uint32_t, 4>(header + 4 * (lane / 2));
        return {read<U4, 16>(qs + lane * 16), {dm, pair}};
    } else {
        return {read<U4, 16>(qs + lane * 16), read<U4, 16>(header)};
    }
}

template<Variant Layout>
__device__ __forceinline__ float sum_q4(const Q4Slice<Layout> &tile, const H2 *x,
                                       const float *sums, int lane, float acc) {
    const int group = 2 * (lane / 2);
    const int pos = 16 * (lane % 2);
    const H2 *xlo = x + (32 * group + pos) / 2;
    const H2 *xhi = xlo + 16;
    float lo = 0;
    float hi = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t q = tile.nibble_words[i];
        lo = dot_word<0>(q & 0x0f0f0f0fu, xlo + 2 * i, lo);
        hi = dot_word<0>((q >> 4) & 0x0f0f0f0fu, xhi + 2 * i, hi);
    }
    const uint32_t dm = tile.header[0];
    uint32_t scale;
    uint32_t min;
    if constexpr (Layout == Variant::decoded4) {
        scale = tile.header[1];
        min = tile.header[1] >> 16;
    } else {
        const int shift = 8 * (group & 2);
        const uint32_t first_scale = tile.header[1] >> shift;
        const uint32_t first_min = tile.header[2] >> shift;
        const uint32_t last = tile.header[3] >> shift;
        const uint32_t upper = 0u - uint32_t(group >> 2);
        const uint32_t low_mask = ~upper & 0x3f3fu;
        const uint32_t high_mask = upper & 0xc0c0u;
        const uint32_t nibble_mask = upper & 0x0f0fu;
        scale = (first_scale & low_mask) | ((first_scale & high_mask) >> 2)
              | (last & nibble_mask);
        min = (first_min & low_mask) | ((first_min & high_mask) >> 2)
            | ((last >> 4) & nibble_mask);
    }
    // Each of the two lanes per group pair applies half the correction.
    const float min_term = float(uint8_t(min)) * sums[group]
                         + float(uint8_t(min >> 8)) * sums[group + 1];
    const float quant_term = float(uint8_t(scale)) * lo + float(uint8_t(scale >> 8)) * hi;
    const float correction = -0.5f * fp16_bits(uint16_t(dm >> 16));
    return __builtin_fmaf(fp16_bits(uint16_t(dm)), quant_term,
                          __builtin_fmaf(correction, min_term, acc));
}

// Two output rows per lane group from one activation: the loop of q4_gate_up on the two halves of a 32-row
// tile. Against one row per lane group it is 28-36% faster on packed weights; Q6_K and the gate/up pair do not gain.
template<int K, Variant Layout>
__global__ __launch_bounds__(threads) void q4_matvec_pair(const uint8_t *__restrict__ weights,
                                                          int rows, const float *__restrict__ x,
                                                          float *__restrict__ y) {
#ifdef MV_HAVE_FDOT2
    constexpr int blocks = K / block_k;
    constexpr int half = threads / q4_lanes;
    __shared__ H2 pairs[K / 2];
    __shared__ float sums[K / 32];
    stage_x<K, true>(x, pairs, sums);

    const int row0 = int(blockIdx.x) * 2 * half + int(threadIdx.x) / q4_lanes;
    const int row1 = row0 + half;
    const int lane = int(threadIdx.x) % q4_lanes;
    if (row0 >= rows) {
        return;
    }
    // A short last tile reads its own row twice rather than past the matrix.
    const int src1 = row1 < rows ? row1 : row0;
    const size_t count = padded_blocks(rows, blocks);
    float acc0 = 0;
    float acc1 = 0;
    #pragma unroll 1
    for (int b = 0; b < blocks; ++b) {
        const auto w0 = load_q4<Layout>(weights, row0, b, blocks, count, lane);
        const auto w1 = load_q4<Layout>(weights, src1, b, blocks, count, lane);
        acc0 = sum_q4(w0, pairs + 128 * b, sums + 8 * b, lane, acc0);
        acc1 = sum_q4(w1, pairs + 128 * b, sums + 8 * b, lane, acc1);
    }
    acc0 = reduce_row<q4_lanes>(acc0);
    acc1 = reduce_row<q4_lanes>(acc1);
    if (lane == 0) {
        y[row0] = acc0;
        if (row1 < rows) {
            y[row1] = acc1;
        }
    }
#endif // MV_HAVE_FDOT2
}

template<Variant Layout>
__global__ __launch_bounds__(threads) void q4_gate_up(const uint8_t *__restrict__ gate,
                                                     const uint8_t *__restrict__ up,
                                                     int rows, const float *__restrict__ x,
                                                     float *__restrict__ y) {
#ifdef MV_HAVE_FDOT2
    constexpr int k = 2048;
    constexpr int blocks = k / block_k;
    __shared__ H2 pairs[k / 2];
    __shared__ float sums[k / 32];
    stage_x<k, true>(x, pairs, sums);

    const int row = int(blockIdx.x) * (threads / q4_lanes) + int(threadIdx.x) / q4_lanes;
    const int lane = int(threadIdx.x) % q4_lanes;
    if (row >= rows) {
        return;
    }
    const size_t count = padded_blocks(rows, blocks);
    float gate_sum = 0;
    float up_sum = 0;
    #pragma unroll 1
    for (int b = 0; b < blocks; ++b) {
        const auto g = load_q4<Layout>(gate, row, b, blocks, count, lane);
        const auto u = load_q4<Layout>(up, row, b, blocks, count, lane);
        gate_sum = sum_q4(g, pairs + 128 * b, sums + 8 * b, lane, gate_sum);
        up_sum = sum_q4(u, pairs + 128 * b, sums + 8 * b, lane, up_sum);
    }
    gate_sum = reduce_row<q4_lanes>(gate_sum);
    up_sum = reduce_row<q4_lanes>(up_sum);
    if (lane == 0) {
        const float silu = gate_sum / (1.0f + __builtin_expf(-gate_sum));
        y[row] = silu * up_sum;
    }
#endif // MV_HAVE_FDOT2
}

template<int Lanes>
struct Q6Slice {
    using Words = std::conditional_t<Lanes == 8, U2, uint32_t>;
    Words ql0, ql1, qh;
    U2 scales;
    uint16_t d;
};

template<int Lanes, bool Packed>
__device__ __forceinline__ Q6Slice<Lanes> load_q6(const uint8_t *weights, int row, int block,
                                                 int blocks, size_t count, int lane) {
    constexpr int bytes = 64 / Lanes;
    using Words = typename Q6Slice<Lanes>::Words;
    const size_t index = block_index(Packed, row, block, blocks);
    const int half = lane / (Lanes / 2);
    const int pos = (lane % (Lanes / 2)) * bytes;
    Q6Slice<Lanes> tile;

    if constexpr (Packed) {
        const uint8_t *ql = weights + 128 * index + 64 * half + 16 * (pos / 8);
        if constexpr (Lanes == 8) {
            const U4 low = read<U4, 16>(ql);
            tile.ql0 = {low[0], low[1]};
            tile.ql1 = {low[2], low[3]};
        } else {
            tile.ql0 = read<uint32_t, 4>(ql + pos % 8);
            tile.ql1 = read<uint32_t, 4>(ql + pos % 8 + 8);
        }
        tile.qh = read<Words, bytes>(weights + 128 * count + 64 * index + 32 * half + pos);
        tile.scales = read<U2, 8>(weights + 192 * count + 16 * index + 8 * half);
        tile.d = read<uint16_t, 2>(weights + 208 * count + 2 * index);
    } else {
        const uint8_t *block_ptr = weights + q6_bytes * index;
        tile.ql0 = read<Words, 2>(block_ptr + 64 * half + pos);
        tile.ql1 = read<Words, 2>(block_ptr + 64 * half + pos + 32);
        tile.qh = read<Words, 2>(block_ptr + q6_qh + 32 * half + pos);
        tile.scales = read<U2, 2>(block_ptr + q6_scales + 8 * half);
        tile.d = read<uint16_t, 2>(block_ptr + q6_d);
    }
    return tile;
}

template<int I>
__device__ __forceinline__ uint32_t word(uint32_t x) {
    static_assert(I == 0);
    return x;
}

template<int I>
__device__ __forceinline__ uint32_t word(U2 x) {
    return x[I];
}

template<int I, int Group, int Lanes>
__device__ __forceinline__ float q6_dot(const Q6Slice<Lanes> &tile, const H2 *x, float acc) {
    const uint32_t lo = word<I>(Group % 2 == 0 ? tile.ql0 : tile.ql1);
    const uint32_t hi = word<I>(tile.qh);
    const uint32_t u = ((lo >> (4 * (Group / 2))) & 0x0f0f0f0fu)
                     | (((hi >> (2 * Group)) & 0x03030303u) << 4);
    return dot_word<32>(u, x + 16 * Group + 2 * I, acc);
}

template<int Group, int Lanes>
__device__ __forceinline__ float q6_group(const Q6Slice<Lanes> &tile, const H2 *x, int pos) {
    const uint32_t scales = tile.scales[Group / 2];
    const int shift = 8 * (2 * (Group % 2) + pos / 16);
    const int signed_scale = static_cast<int8_t>(uint8_t(scales >> shift));
    float acc = q6_dot<0, Group>(tile, x, 0);
    if constexpr (Lanes == 8) {
        acc = q6_dot<1, Group>(tile, x, acc);
    }
    return float(signed_scale) * acc;
}

template<int Lanes>
__device__ __forceinline__ float sum_q6(const Q6Slice<Lanes> &tile, const H2 *x, int lane, float acc) {
    const int half = lane / (Lanes / 2);
    const int pos = (lane % (Lanes / 2)) * (64 / Lanes);
    x += 64 * half + pos / 2;
    const float dot01 = q6_group<0>(tile, x, pos) + q6_group<1>(tile, x, pos);
    const float dot23 = q6_group<2>(tile, x, pos) + q6_group<3>(tile, x, pos);
    return __builtin_fmaf(fp16_bits(tile.d), dot01 + dot23, acc);
}

template<int K, int Lanes, bool Packed>
__global__ __launch_bounds__(threads) void q6_matvec(const uint8_t *__restrict__ weights,
                                                     int rows, const float *__restrict__ x,
                                                     float *__restrict__ y) {
#ifdef MV_HAVE_FDOT2
    constexpr int blocks = K / block_k;
    __shared__ H2 pairs[K / 2];
    stage_x<K, false>(x, pairs, nullptr);

    const int row = int(blockIdx.x) * (threads / Lanes) + int(threadIdx.x) / Lanes;
    const int lane = int(threadIdx.x) % Lanes;
    if (row >= rows) {
        return;
    }
    const size_t count = padded_blocks(rows, blocks);
    float acc0 = 0;
    float acc1 = 0;
    #pragma unroll 1
    for (int b = 0; b < blocks; b += 2) {
        const auto w0 = load_q6<Lanes, Packed>(weights, row, b, blocks, count, lane);
        const auto w1 = load_q6<Lanes, Packed>(weights, row, b + 1, blocks, count, lane);
        acc0 = sum_q6(w0, pairs + 128 * b, lane, acc0);
        acc1 = sum_q6(w1, pairs + 128 * (b + 1), lane, acc1);
    }
    const float sum = reduce_row<Lanes>(acc0 + acc1);
    if (lane == 0) {
        y[row] = sum;
    }
#endif // MV_HAVE_FDOT2
}

// Native block order to the four-row tiled planes of block_index(true, ..), one thread per block.
template<bool Q6>
__global__ void repack_blocks(const uint8_t *__restrict__ src, uint8_t *__restrict__ dst, int rows, int blocks) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(rows) * blocks) {
        return;
    }
    const size_t count = padded_blocks(rows, blocks);
    const size_t index = tiled_block(int(i / blocks), int(i % blocks), blocks);
    if constexpr (Q6) {
        const uint8_t *in = src + i * q6_bytes;
        // each 16-byte segment holds eight bytes of each low plane
        for (int half = 0; half < 2; ++half) {
            for (int segment = 0; segment < 4; ++segment) {
                uint8_t *out = dst + 128 * index + 64 * half + 16 * segment;
                __builtin_memcpy(out,     in + 64 * half + 8 * segment,      8);
                __builtin_memcpy(out + 8, in + 64 * half + 8 * segment + 32, 8);
            }
        }
        __builtin_memcpy(dst + 128 * count + 64 * index, in + q6_qh,     64);
        __builtin_memcpy(dst + 192 * count + 16 * index, in + q6_scales, 16);
        __builtin_memcpy(dst + 208 * count +  2 * index, in + q6_d,       2);
    } else {
        const uint8_t *in = src + i * q4_bytes;
        __builtin_memcpy(dst + 128 * index,              in + q4_qs, 128);
        __builtin_memcpy(dst + 128 * count + 16 * index, in,          16);
    }
}

} // namespace

// Packed copies of weights by address. The native tensor stays: MMQ, GET_ROWS and the CPU read it.
struct packed_copy {
    void * data; // null: the allocation failed, keep using the native layout
    size_t native_bytes;
};
static std::mutex                          packed_mutex;
static std::map<uintptr_t, packed_copy>    packed_copies;

// 0: never, 1: tensors in weight buffers (default), 2: any tensor, packed again for each launch (for tests)
static int repack_mode() {
    static const int mode = [] {
        const char * env = getenv("GGML_HIP_RDNA35_REPACK");
        return env ? atoi(env) : 1;
    }();
    return mode;
}

void ggml_cuda_mmvq_rdna35_forget(const void * data, size_t size) {
    std::lock_guard<std::mutex> lock(packed_mutex);
    if (packed_copies.empty()) {
        return;
    }
    const uintptr_t lo = reinterpret_cast<uintptr_t>(data);
    // the copies' sources do not overlap, so only the last one starting before the range can reach into it
    auto it = packed_copies.lower_bound(lo);
    if (it != packed_copies.begin()) {
        auto prev = std::prev(it);
        if (prev->first + prev->second.native_bytes > lo) {
            it = prev;
        }
    }
    while (it != packed_copies.end() && it->first < lo + size) {
        if (it->second.data) {
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaFree(it->second.data));
        }
        it = packed_copies.erase(it);
    }
}

// The packed copy of w, made on first use. Null if w has to be read in its native layout.
static const uint8_t * packed_weights(const ggml_tensor * w, cudaStream_t stream) {
    const int mode = repack_mode();
    if (mode == 0 || (mode == 1 && (!w->buffer || ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS))) {
        return nullptr;
    }
    const uintptr_t key    = reinterpret_cast<uintptr_t>(w->data);
    const size_t    native = ggml_nbytes(w);
    if (mode == 2) {
        ggml_cuda_mmvq_rdna35_forget(w->data, native);
    }

    std::lock_guard<std::mutex> lock(packed_mutex);
    const auto found = packed_copies.find(key);
    if (found != packed_copies.end() && found->second.native_bytes == native) {
        return static_cast<const uint8_t *>(found->second.data);
    }
    GGML_ASSERT(found == packed_copies.end());

    const bool   q6     = w->type == GGML_TYPE_Q6_K;
    const int    rows   = w->ne[1];
    const int    blocks = w->ne[0] / block_k;
    void       * data   = nullptr;
    if (cudaMalloc(&data, padded_blocks(rows, blocks) * (q6 ? q6_bytes : q4_bytes)) != cudaSuccess) {
        GGML_LOG_WARN("%s: no memory for a packed copy of %s, decoding it from the native layout\n", __func__, w->name);
        data = nullptr;
    } else {
        const ggml_cuda_kernel_launch_params params(dim3((int64_t(rows) * blocks + threads - 1) / threads), dim3(threads), 0, stream);
        const auto * src = static_cast<const uint8_t *>(w->data);
        auto       * dst = static_cast<uint8_t *>(data);
        if (q6) {
            ggml_cuda_kernel_launch(repack_blocks<true>,  params, src, dst, rows, blocks);
        } else {
            ggml_cuda_kernel_launch(repack_blocks<false>, params, src, dst, rows, blocks);
        }
    }
    packed_copies[key] = { data, native };
    return static_cast<const uint8_t *>(data);
}

template <int K>
static void launch_rdna35(const ggml_tensor * w, const ggml_tensor * gate, const float * x, float * y, cudaStream_t stream) {
    const int    rows   = w->ne[1];
    const auto * native = static_cast<const uint8_t *>(w->data);
    const ggml_cuda_kernel_launch_params params(dim3(grid_size<q4_lanes>(rows)), dim3(threads), 0, stream);
    if (gate) {
        const uint8_t * pu = packed_weights(w, stream);
        const uint8_t * pg = pu && gate->data != w->data ? packed_weights(gate, stream) : pu;
        if (pg) {
            ggml_cuda_kernel_launch(q4_gate_up<Variant::packed4>, params, pg, pu, rows, x, y);
        } else {
            ggml_cuda_kernel_launch(q4_gate_up<Variant::native4>, params, static_cast<const uint8_t *>(gate->data), native, rows, x, y);
        }
    } else if (w->type == GGML_TYPE_Q4_K) {
        const ggml_cuda_kernel_launch_params pair_params(dim3((int64_t(rows) + 31) / 32), dim3(threads), 0, stream);
        if (const uint8_t * packed = packed_weights(w, stream)) {
            ggml_cuda_kernel_launch(q4_matvec_pair<K, Variant::packed4>, pair_params, packed, rows, x, y);
        } else {
            ggml_cuda_kernel_launch(q4_matvec_pair<K, Variant::native4>, pair_params, native, rows, x, y);
        }
    } else if (const uint8_t * packed = K == 7680 ? packed_weights(w, stream) : nullptr) {
        // K = 2048 is the head: packing it gains 3% for another 215 MB
        ggml_cuda_kernel_launch(q6_matvec<K, 8, true>, params, packed, rows, x, y);
    } else {
        ggml_cuda_kernel_launch(q6_matvec<K, 8, false>, params, native, rows, x, y);
    }
}

static bool rdna35_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_HIP_RDNA35_MMVQ");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[ggml_cuda_get_device()].cc);
}

bool ggml_cuda_mmvq_rdna35_gate_up(const ggml_tensor * up, const ggml_tensor * gate) {
    return rdna35_enabled() && up->op == GGML_OP_MUL_MAT && gate->op == GGML_OP_MUL_MAT &&
        up->src[0]->type == GGML_TYPE_Q4_K && gate->src[0]->type == GGML_TYPE_Q4_K && up->src[0]->ne[0] == 2048;
}

bool ggml_cuda_mmvq_rdna35(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                           const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
    if (!rdna35_enabled()) {
        return false;
    }

    const auto aligned = [](const void * p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; };
    const int64_t k    = src0->ne[0];
    const int64_t rows = src0->ne[1];
    if (ids || (src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q6_K) || (k != 2048 && k != 7680) ||
        !ggml_is_matrix(src0) || !ggml_is_contiguous(src0) || rows > INT32_MAX - threads ||
        src1->type != GGML_TYPE_F32 || ggml_nelements(src1) != k ||
        dst->type != GGML_TYPE_F32 || ggml_nelements(dst) != rows ||
        !aligned(src0->data) || !aligned(src1->data)) {
        return false;
    }

    // the kernels read src1 while they write dst
    const auto * x0 = static_cast<const char *>(src1->data);
    const auto * y0 = static_cast<const char *>(dst->data);
    if (x0 < y0 + rows*sizeof(float) && y0 < x0 + k*sizeof(float)) {
        return false;
    }

    const ggml_tensor * gate = nullptr;
    if (fusion) {
        if (!fusion->gate || fusion->x_bias || fusion->gate_bias || fusion->x_scale || fusion->gate_scale || fusion->shared_up ||
            fusion->glu_op != GGML_GLU_OP_SWIGLU || src0->type != GGML_TYPE_Q4_K || k != 2048 ||
            fusion->gate->type != GGML_TYPE_Q4_K || !ggml_are_same_shape(fusion->gate, src0) ||
            !ggml_is_contiguous(fusion->gate) || !aligned(fusion->gate->data)) {
            return false;
        }
        gate = fusion->gate;
    }

    const auto * x = static_cast<const float *>(src1->data);
    auto       * y = static_cast<float *>(dst->data);
    if (k == 2048) {
        launch_rdna35<2048>(src0, gate, x, y, ctx.stream());
    } else {
        launch_rdna35<7680>(src0, gate, x, y, ctx.stream());
    }
    return true;
}

#else

void ggml_cuda_mmvq_rdna35_forget(const void *, size_t) {}

bool ggml_cuda_mmvq_rdna35_gate_up(const ggml_tensor *, const ggml_tensor *) {
    return false;
}

bool ggml_cuda_mmvq_rdna35(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
                           ggml_tensor *, const ggml_cuda_mm_fusion_args_host *) {
    return false;
}

#endif // GGML_USE_HIP
