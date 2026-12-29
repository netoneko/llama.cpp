// Decode (single-column) matrix-vector kernels for RDNA3.5 (gfx115x), F32 activation in, F32 out.
//
// The activation is rounded to FP16 in LDS and the unpacked weights go through dot2acc with FP32
// accumulation, so there is no separate Q8_1 quantization of src1. Q2_0 is the exception, its activation is int8. Only the shapes in
// ggml_cuda_mmvq_rdna35 are specialized, everything else stays in mmvq.cu.
#include "mmvq-rdna35.cuh"

#ifdef GGML_USE_HIP

#include "common-launch.cuh"

#include <algorithm>
#include <cstdlib>
#include <map>
#include <mutex>
#include <set>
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
constexpr int q4_qs = 16;
constexpr int q6_bytes = 210;
constexpr int q6_qh = 128;
constexpr int q6_scales = 192;
constexpr int q6_d = 208;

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

// Where q4_stream_matvec keeps pair j of the activation, within its block of 128. Eight lanes read four pairs each at a time,
// 16 or 32 pairs apart in natural order, which puts them on a quarter of the LDS banks. Here they are consecutive.
static __host__ __device__ constexpr int bank_order(int j) {
    return (j & ~0x7c) | ((j & 0x60) >> 2) | ((j & 8) >> 1) | ((j & 4) << 3) | ((j & 16) << 2);
}

static __host__ __device__ constexpr int natural_order(int j) {
    return j;
}

// The activation as FP16 pairs in LDS, pair j of each block at Order(j), and the sums of each 32 weights
template<int K, bool GroupSums, int (*Order)(int) = natural_order>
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
            const int p = Order(2 * j);
            pairs[p] = a;
            pairs[p + 1] = b;
            if constexpr (GroupSums) {
                float sum = (float(a[0]) + float(a[1])) + (float(b[0]) + float(b[1]));
                sum += __shfl_xor(sum, 1);
                sum += __shfl_xor(sum, 2);
                sum += __shfl_xor(sum, 4);
                if (j % 8 == 0) {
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

struct Q4Slice {
    U4 nibble_words;
    U4 header;
};

__device__ __forceinline__ Q4Slice load_q4(const uint8_t *weights, int row, int block, int blocks, int lane) {
    const uint8_t *header = weights + q4_bytes * (size_t(row) * blocks + block);
    return {read<U4, 16>(header + q4_qs + lane * 16), read<U4, 16>(header)};
}

__device__ __forceinline__ float sum_q4(const Q4Slice &tile, const H2 *x,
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
    const int shift = 8 * (group & 2);
    const uint32_t first_scale = tile.header[1] >> shift;
    const uint32_t first_min = tile.header[2] >> shift;
    const uint32_t last = tile.header[3] >> shift;
    const uint32_t upper = 0u - uint32_t(group >> 2);
    const uint32_t low_mask = ~upper & 0x3f3fu;
    const uint32_t high_mask = upper & 0xc0c0u;
    const uint32_t nibble_mask = upper & 0x0f0fu;
    const uint32_t scale = (first_scale & low_mask) | ((first_scale & high_mask) >> 2) | (last & nibble_mask);
    const uint32_t min = (first_min & low_mask) | ((first_min & high_mask) >> 2) | ((last >> 4) & nibble_mask);
    // Each of the two lanes per group pair applies half the correction.
    const float min_term = float(uint8_t(min)) * sums[group]
                         + float(uint8_t(min >> 8)) * sums[group + 1];
    const float quant_term = float(uint8_t(scale)) * lo + float(uint8_t(scale >> 8)) * hi;
    const float correction = -0.5f * fp16_bits(uint16_t(dm >> 16));
    return __builtin_fmaf(fp16_bits(uint16_t(dm)), quant_term,
                          __builtin_fmaf(correction, min_term, acc));
}

// The Q4_K kernels for native blocks, for when there is no packed copy: q4_matvec_pair and q4_gate_up. Two output rows per lane group
// share each read of the activation here.
template<int K>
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
    float acc0 = 0;
    float acc1 = 0;
    #pragma unroll 1
    for (int b = 0; b < blocks; ++b) {
        const auto w0 = load_q4(weights, row0, b, blocks, lane);
        const auto w1 = load_q4(weights, src1, b, blocks, lane);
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

// Three output rows per lane group share each read of the activation, which is half of this kernel's time without the memory
// reads. Two or five rows are slower than one.
constexpr int gate_up_rows = 3;

template<int k>
__global__ __launch_bounds__(threads) void q4_gate_up(const uint8_t *__restrict__ gate,
                                                     const uint8_t *__restrict__ up,
                                                     int rows, const float *__restrict__ x,
                                                     float *__restrict__ y) {
#ifdef MV_HAVE_FDOT2
    constexpr int R = gate_up_rows;
    constexpr int blocks = k / block_k;
    constexpr int part = threads / q4_lanes;
    __shared__ H2 pairs[k / 2];
    __shared__ float sums[k / 32];
    stage_x<k, true>(x, pairs, sums);

    const int row = int(blockIdx.x) * R * part + int(threadIdx.x) / q4_lanes;
    const int lane = int(threadIdx.x) % q4_lanes;
    if (row >= rows) {
        return;
    }
    float gate_sum[R] = {};
    float up_sum[R] = {};
    #pragma unroll 1
    for (int b = 0; b < blocks; ++b) {
        Q4Slice g[R];
        Q4Slice u[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            // A short last tile reads its first row again rather than past the matrix.
            const int src = row + r * part < rows ? row + r * part : row;
            u[r] = load_q4(up,   src, b, blocks, lane);
            g[r] = load_q4(gate, src, b, blocks, lane);
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            up_sum[r]   = sum_q4(u[r], pairs + 128 * b, sums + 8 * b, lane, up_sum[r]);
            gate_sum[r] = sum_q4(g[r], pairs + 128 * b, sums + 8 * b, lane, gate_sum[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const float g = reduce_row<q4_lanes>(gate_sum[r]);
        const float u = reduce_row<q4_lanes>(up_sum[r]);
        if (lane == 0 && row + r * part < rows) {
            y[row + r * part] = g / (1.0f + __builtin_expf(-g)) * u;
        }
    }
#endif // MV_HAVE_FDOT2
}

// The layout of the packed Q4_K copies: everything a wave reads is one run of memory. For each block of K come two tiles of four
// rows, 4 x 128 bytes of nibbles and then their 4 x 16 bytes of headers. The tiles are two of one matrix, or one of up and the same
// of gate. Reading alone, the weights of a gate/up pair arrive at 113 GB/s this way and at 70-90 from three or one row per lane
// group of separately tiled matrices (Radeon 840M).
constexpr int stream_tile  = tile_rows * q4_bytes;
constexpr int stream_tiles = 2;

static __host__ __device__ constexpr int stream_rows(bool gated) {
    return gated ? tile_rows : stream_tiles * tile_rows; // per wave
}

static inline int64_t stream_waves(int rows, bool gated) {
    return (int64_t(rows) + stream_rows(gated) - 1) / stream_rows(gated);
}

// Nibbles are stored so that a shift and a mask make an operand of the dot: weights 0 2 4 .. of a word in its low half and 1 3 5 ..
// in its high half, first the two pairs of the lower group, then those of the upper.
__device__ __forceinline__ uint32_t pair_planar(uint32_t q) {
    return (q & 0xf000000fu)
         | ((q >> 12) & 0x000000f0u) | ((q <<  4) & 0x00000f00u)
         | ((q >>  8) & 0x0000f000u) | ((q <<  8) & 0x000f0000u)
         | ((q >>  4) & 0x00f00000u) | ((q << 12) & 0x0f000000u);
}

// Two weights as FP16 16 + q: the nibbles go right below an exponent of 4. The 16 is taken off once a group, with the sum of x.
constexpr float pair_bias = 16.0f;

template<int Slot>
__device__ __forceinline__ H2 biased_pair(uint32_t q) {
    constexpr int shift = 6 - 4 * Slot;
    if constexpr (shift >= 0) {
        q <<= shift;
    } else {
        q >>= -shift;
    }
    return __builtin_bit_cast(H2, (q & 0x03c003c0u) | 0x4c004c00u);
}

// Two 6-bit scales (x) and mins (y) in the low bytes: those of groups `group` and group + 1 of a Q4_K header
__device__ __forceinline__ uint2 q4_scale_min(U4 header, int group) {
    const int shift = 8 * (group & 2);
    const uint32_t first_scale = header[1] >> shift;
    const uint32_t first_min   = header[2] >> shift;
    const uint32_t last        = header[3] >> shift;
    const uint32_t upper       = 0u - uint32_t(group >> 2);
    const uint32_t low_mask    = ~upper & 0x3f3fu;
    const uint32_t high_mask   = upper & 0xc0c0u;
    const uint32_t nibble_mask = upper & 0x0f0fu;
    return {(first_scale & low_mask) | ((first_scale & high_mask) >> 2) | (last & nibble_mask),
            (first_min   & low_mask) | ((first_min   & high_mask) >> 2) | ((last >> 4) & nibble_mask)};
}

// sum_q4 on that layout, x being the block's activation in bank_order
__device__ __forceinline__ float sum_q4_stream(U4 nibble_words, U4 header, const H2 *x, const float *sums, int lane, float acc) {
    const int group = lane & 6;
    float lo = 0;
    float hi = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t q = nibble_words[i];
        const H2 *xlo = x + 4 * lane + 32 * (i / 2) + 2 * (i % 2);
        const H2 *xhi = xlo + 64;
        lo = dot_pair(biased_pair<0>(q), xlo[0], lo);
        hi = dot_pair(biased_pair<2>(q), xhi[0], hi);
        lo = dot_pair(biased_pair<1>(q), xlo[1], lo);
        hi = dot_pair(biased_pair<3>(q), xhi[1], hi);
    }
    const uint2    sm    = q4_scale_min(header, group);
    const uint32_t scale = sm.x;
    const uint32_t min   = sm.y;

    // Each of the two lanes per group pair applies half the corrections.
    lo = __builtin_fmaf(-0.5f * pair_bias, sums[group],     lo);
    hi = __builtin_fmaf(-0.5f * pair_bias, sums[group + 1], hi);
    const float min_term   = float(uint8_t(min)) * sums[group] + float(uint8_t(min >> 8)) * sums[group + 1];
    const float quant_term = float(uint8_t(scale)) * lo + float(uint8_t(scale >> 8)) * hi;
    const float correction = -0.5f * fp16_bits(uint16_t(header[0] >> 16));
    return __builtin_fmaf(fp16_bits(uint16_t(header[0])), quant_term, __builtin_fmaf(correction, min_term, acc));
}

// y = W x, or silu(G x) * (U x) with both matrices in the one stream
template<int K, bool Gated>
__global__ __launch_bounds__(threads) void q4_stream_matvec(const uint8_t *__restrict__ weights,
                                                            int rows, const float *__restrict__ x,
                                                            float *__restrict__ y) {
#ifdef MV_HAVE_FDOT2
    constexpr int blocks = K / block_k;
    __align__(16) __shared__ H2 pairs[K / 2];
    __shared__ float sums[K / 32];
    stage_x<K, true, bank_order>(x, pairs, sums);

    const int wave = int(blockIdx.x) * (threads / wave_size) + int(threadIdx.x) / wave_size;
    const int in   = int(threadIdx.x) % wave_size / q4_lanes;
    const int lane = int(threadIdx.x) % q4_lanes;
    const int row  = wave * stream_rows(Gated) + in;
    if (row >= rows) {
        return;
    }
    const uint8_t *stream = weights + size_t(wave) * blocks * stream_tiles * stream_tile;
    float acc[stream_tiles] = {};
    #pragma unroll 1
    for (int b = 0; b < blocks; ++b) {
        U4 nibbles[stream_tiles];
        U4 headers[stream_tiles];
        #pragma unroll
        for (int t = 0; t < stream_tiles; ++t) {
            const uint8_t *tile = stream + (b * stream_tiles + t) * stream_tile;
            nibbles[t] = read<U4, 16>(tile + 128 * in + 16 * lane);
            headers[t] = read<U4, 16>(tile + 128 * tile_rows + 16 * in);
        }
        #pragma unroll
        for (int t = 0; t < stream_tiles; ++t) {
            acc[t] = sum_q4_stream(nibbles[t], headers[t], pairs + 128 * b, sums + 8 * b, lane, acc[t]);
        }
    }
    const float sum0 = reduce_row<q4_lanes>(acc[0]);
    const float sum1 = reduce_row<q4_lanes>(acc[1]);
    if (lane == 0) {
        if constexpr (Gated) {
            y[row] = sum1 / (1.0f + __builtin_expf(-sum1)) * sum0;
        } else {
            y[row] = sum0;
            if (row + tile_rows < rows) {
                y[row + tile_rows] = sum1;
            }
        }
    }
#endif // MV_HAVE_FDOT2
}

// Native block order to that layout, one thread per block. gate is null for a single matrix. Rows past the end stay unwritten:
// their sums are computed and dropped.
__global__ void stream_blocks(const uint8_t *__restrict__ w, const uint8_t *__restrict__ gate, uint8_t *__restrict__ dst,
                              int rows, int blocks) {
    const size_t i     = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tile  = i / tile_rows;
    const int    in    = i % tile_rows;
    const int    t     = tile % stream_tiles;
    const int    b     = tile / stream_tiles % blocks;
    const size_t wave  = tile / stream_tiles / blocks;
    const size_t row   = wave * stream_rows(gate != nullptr) + (gate ? 0 : t * tile_rows) + in;
    if (row >= size_t(rows)) {
        return;
    }
    const uint8_t *src = (gate && t ? gate : w) + (row * blocks + b) * q4_bytes;
    uint8_t *out = dst + tile * stream_tile;
    __builtin_memcpy(out + 128 * tile_rows + 16 * in, src, q4_qs);
    for (int j = 0; j < 32; ++j) {
        uint32_t q;
        __builtin_memcpy(&q, src + q4_qs + 4 * j, 4);
        q = pair_planar(q);
        __builtin_memcpy(out + 128 * in + 4 * j, &q, 4);
    }
}

template<int Lanes>
struct Q6Slice {
    using Words = std::conditional_t<Lanes == 8, U2, uint32_t>;
    Words ql0, ql1, qh;
    U2 scales;
    uint16_t d;
};

template<int Lanes>
__device__ __forceinline__ Q6Slice<Lanes> load_q6(const uint8_t *weights, int row, int block,
                                                 int blocks, int lane) {
    constexpr int bytes = 64 / Lanes;
    using Words = typename Q6Slice<Lanes>::Words;
    const int half = lane / (Lanes / 2);
    const int pos = (lane % (Lanes / 2)) * bytes;
    Q6Slice<Lanes> tile;

    const uint8_t *block_ptr = weights + q6_bytes * (size_t(row) * blocks + block);
    tile.ql0 = read<Words, 2>(block_ptr + 64 * half + pos);
    tile.ql1 = read<Words, 2>(block_ptr + 64 * half + pos + 32);
    tile.qh = read<Words, 2>(block_ptr + q6_qh + 32 * half + pos);
    tile.scales = read<U2, 2>(block_ptr + q6_scales + 8 * half);
    tile.d = read<uint16_t, 2>(block_ptr + q6_d);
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

template<int K, int Lanes>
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
    float acc0 = 0;
    float acc1 = 0;
    #pragma unroll 1
    for (int b = 0; b < blocks; b += 2) {
        const auto w0 = load_q6<Lanes>(weights, row, b, blocks, lane);
        const auto w1 = load_q6<Lanes>(weights, row, b + 1, blocks, lane);
        acc0 = sum_q6(w0, pairs + 128 * b, lane, acc0);
        acc1 = sum_q6(w1, pairs + 128 * (b + 1), lane, acc1);
    }
    const float sum = reduce_row<Lanes>(acc0 + acc1);
    if (lane == 0) {
        y[row] = sum;
    }
#endif // MV_HAVE_FDOT2
}

// The packed Q6_K layout, again one run of memory per wave: eight rows, first the factors d of all their blocks, then for each block
// 1536 bytes of weights and 128 of scales.
constexpr int q6_stream_rows  = 8;
constexpr int q6_stream_block = q6_stream_rows * (192 + 16);

static __host__ __device__ constexpr size_t q6_stream_factors(int blocks) {
    return (size_t(blocks) * q6_stream_rows * 2 + 127) / 128 * 128;
}

static __host__ __device__ constexpr size_t q6_stream_bytes(int blocks) { // per wave
    return q6_stream_factors(blocks) + size_t(blocks) * q6_stream_block;
}

// Eight weights of two rows are three words. As FP16 64 + u (u = q + 32) a pair needs its six bits at 4 and at 20. Each word has two pairs, at
// 0 and 6 of its halves; the four bits left at 12 are the upper bits of pair 6 (word 0) and pair 7 (word 1), and the lower bits
// of both (word 2).
constexpr float q6_bias = 96.0f;

template<int Pair>
__device__ __forceinline__ H2 q6_pair(uint32_t w0, uint32_t w1, uint32_t w2) {
    uint32_t bits;
    if constexpr (Pair < 6) {
        const uint32_t w = Pair < 2 ? w0 : Pair < 4 ? w1 : w2;
        bits = (Pair % 2 ? w >> 2 : w << 4) & 0x03f003f0u;
    } else {
        bits = (((Pair == 6 ? w0 : w1) >> 6) & 0x03c003c0u) | ((w2 >> (Pair == 6 ? 8 : 10)) & 0x00300030u);
    }
    return __builtin_bit_cast(H2, bits | 0x54005400u);
}

// Q2_0 (ternary weights, one FP16 factor per 64). Everything a wave reads is one run of memory. For each 1024 of K: two steps of
// q2_tiles x 512 bytes of codes, then q2_tiles x 128 bytes of factors. A tile is four rows; byte j of a word holds the codes
// (weight + 1) of those four rows for the same j of K, row r at bits 2r.
//
// The activation is int8 with a factor per 32, as in Q8_1. A dot with the whole byte gives S0 + 4 S1 + 16 S2 + 64 S3, S_r being the sums
// of the four rows, and the same with 6, 4 and 2 bits of it leaves out one row each: three masks a word and no shift. The rows
// come apart by subtraction, once per 32 of K.
constexpr int q2_chunk_k = 1024;
constexpr int q2_tiles   = 2;
constexpr int q2_chunk   = q2_tiles * (1024 + 128);
constexpr int q2_block   = 18;

// The stream of a wave. The packed form is exactly as large as the native one and takes its place, so a gate/up pair is in two parts:
// `rest` (null if there is one part) has the second half of the waves.
static __device__ __forceinline__ const uint8_t *q2_wave(const uint8_t *weights, const uint8_t *rest, int rows, size_t wave, int k) {
    const size_t half  = size_t(rows) / 8; // a pair has four rows to a wave
    const bool   upper = rest && wave >= half;
    return (upper ? rest : weights) + (upper ? wave - half : wave) * (k / q2_chunk_k) * q2_chunk;
}

// bytes of the staged activation: K codes and {factor, -factor * sum} for each 32
static __host__ __device__ constexpr int q2_x_bytes(int k) {
    return k + k / 32 * 8;
}

// Lane 4 n + q of a wave has the 32 of K at 256 (n / 2) + 64 q + 32 (n % 2) of a chunk: 64 consecutive bytes then hold something for each
// of four consecutive 64s of K, which is how mm_wmma reads them.
static __host__ __device__ constexpr int q2_lane(int b32) {
    return 4 * (2 * (b32 / 8) + b32 % 2) + b32 / 2 % 4;
}

// Word i of a lane's eight goes to i * 32 + lane of the chunk, so that the lanes of a wave read consecutive words of LDS.
__global__ __launch_bounds__(threads) void q2_quantize(const float *__restrict__ x, uint32_t *__restrict__ out, int k) {
    const int j = int(blockIdx.x) * threads + int(threadIdx.x);
    if (j >= k / 4) {
        return;
    }
    const F4 f = read<F4, 16>(x + 4 * j);
    float amax = fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3])));
    amax = fmaxf(amax, __shfl_xor(amax, 1));
    amax = fmaxf(amax, __shfl_xor(amax, 2));
    amax = fmaxf(amax, __shfl_xor(amax, 4));
    const float d  = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    uint32_t word = 0;
    int      sum  = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q = int(__builtin_rintf(f[i] * id));
        word |= uint32_t(q & 0xff) << (8 * i);
        sum  += q;
    }
    sum += __shfl_xor(sum, 1);
    sum += __shfl_xor(sum, 2);
    sum += __shfl_xor(sum, 4);
    const int lane = q2_lane(j % 256 / 8);
    out[(j & ~255) + 32 * (j % 8) + lane] = word;
    if (j % 8 == 0) {
        float *factors = reinterpret_cast<float *>(out + k / 4) + 2 * (j / 256 * 32 + lane);
        factors[0] = d;
        factors[1] = -d * float(sum);
    }
}

__device__ __forceinline__ int q2_dot(uint32_t x, uint32_t codes, int acc) {
    return __builtin_amdgcn_sudot4(true, x, false, codes, acc, false);
}

// y = W x, or silu(G x) * (U x) with up as the first tile and gate as the second
template<int K, int Threads, bool Gated>
__global__ __launch_bounds__(Threads) void q2_stream(const uint8_t *__restrict__ weights, const uint8_t *__restrict__ rest, int rows, const U4 *__restrict__ x,
                                                     float *__restrict__ y) {
#ifdef MV_HAVE_FDOT2
    __align__(16) __shared__ uint32_t lds[q2_x_bytes(K) / 4];
    constexpr int stage = q2_x_bytes(K) / 16;
    #pragma unroll
    for (int i = int(threadIdx.x); i < stage; i += Threads) {
        reinterpret_cast<U4 *>(lds)[i] = x[i];
    }
    lds_barrier();

    constexpr int rows_per_wave = Gated ? 4 : 8;
    const int wave = int(blockIdx.x) * (Threads / wave_size) + int(threadIdx.x) / wave_size;
    const int lane = int(threadIdx.x) % wave_size;
    if (wave * rows_per_wave >= rows) {
        return;
    }
    const float   *factors = reinterpret_cast<const float *>(lds + K / 4);
    // one choice of the part for the workgroup keeps the base of the loads in scalar registers, which is 6 % of the kernel
    const uint8_t *stream  = q2_wave(weights, rest, rows, size_t(blockIdx.x) * (Threads / wave_size), K)
                           + size_t(threadIdx.x / wave_size) * (K / q2_chunk_k) * q2_chunk;
    float acc[4 * q2_tiles] = {};
    #pragma unroll 1
    for (int c = 0; c < K / q2_chunk_k; ++c) {
        const uint8_t *chunk = stream + c * q2_chunk;
        U4 codes[2][q2_tiles];
        U2 scale[q2_tiles];
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            #pragma unroll
            for (int t = 0; t < q2_tiles; ++t) {
                codes[s][t] = read<U4, 16>(chunk + 512 * (s * q2_tiles + t) + 16 * lane);
            }
        }
        #pragma unroll
        for (int t = 0; t < q2_tiles; ++t) {
            scale[t] = read<U2, 8>(chunk + 1024 * q2_tiles + 128 * t + 8 * (lane / 8 * 4 + lane % 4));
        }
        int d[q2_tiles][4] = {};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t xs = lds[256 * c + 32 * i + lane];
            #pragma unroll
            for (int t = 0; t < q2_tiles; ++t) {
                const uint32_t w = codes[i / 4][t][i % 4];
                d[t][0] = q2_dot(xs, w & 0x03030303u, d[t][0]);
                d[t][1] = q2_dot(xs, w & 0x0f0f0f0fu, d[t][1]);
                d[t][2] = q2_dot(xs, w & 0x3f3f3f3fu, d[t][2]);
                d[t][3] = q2_dot(xs, w,               d[t][3]);
            }
        }
        const float dx  = factors[2 * (32 * c + lane)];
        const float off = factors[2 * (32 * c + lane) + 1];
        const float dxs[4] = { dx, dx * 0.25f, dx * 0.0625f, dx * 0.015625f };
        #pragma unroll
        for (int t = 0; t < q2_tiles; ++t) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int   s   = r ? d[t][r] - d[t][r - 1] : d[t][0];
                const float dot = __builtin_fmaf(float(s), dxs[r], off);
                acc[4 * t + r]  = __builtin_fmaf(dot, fp16_bits(uint16_t(scale[t][r / 2] >> (16 * (r % 2)))), acc[4 * t + r]);
            }
        }
    }
    // sums over the lanes; lane % 8 ends up with row lane % 8
    #pragma unroll
    for (int n = 4; n >= 1; n /= 2) {
        const bool upper = lane & n;
        #pragma unroll
        for (int i = 0; i < n; ++i) {
            const float keep = upper ? acc[i + n] : acc[i];
            const float give = upper ? acc[i] : acc[i + n];
            acc[i] = keep + __shfl_xor(give, n);
        }
    }
    float sum = acc[0];
    sum += __shfl_xor(sum, 8);
    sum += __shfl_xor(sum, 16);
    const int row = wave * rows_per_wave + lane;
    if constexpr (Gated) {
        const float gate = __shfl_xor(sum, 4);
        if (lane < 4 && row < rows) {
            y[row] = gate / (1.0f + __builtin_expf(-gate)) * sum;
        }
    } else if (lane < 8 && row < rows) {
        y[row] = sum;
    }
#endif // MV_HAVE_FDOT2
}

// Native blocks to that layout (Pack) or back, one thread for a tile's 64 of K. For a pair `gate` is set and `rest` may be. The packed side
// has whole waves: rows past the end are zero in it.
template<bool Pack>
__global__ void q2_stream_blocks(uint8_t *__restrict__ w, uint8_t *__restrict__ gate, uint8_t *__restrict__ stream, uint8_t *__restrict__ rest,
                                 int rows, int k) {
    const size_t i      = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int    blocks = k / 64;
    const int    b      = i % blocks;
    const size_t tile   = i / blocks;
    const size_t wave   = tile / q2_tiles;
    const int    t      = tile % q2_tiles;
    const size_t first  = gate ? wave * 4 : tile * 4;
    if (first >= size_t(rows)) {
        return;
    }
    uint8_t *native = (gate && t ? gate : w) + (first * blocks + b) * q2_block;
    uint8_t *chunk  = const_cast<uint8_t *>(q2_wave(stream, rest, rows, wave, k)) + b / 16 * q2_chunk;
    const auto factor = [&](int r) { return chunk + 1024 * q2_tiles + 128 * t + 8 * (b % 16) + 2 * r; };
    const auto code   = [&](int n) { // two lanes of two steps of four words
        return chunk + 512 * (n / 4 % 2 * q2_tiles + t) + 16 * q2_lane(b % 16 * 2 + n / 8) + 4 * (n % 4);
    };
    uint32_t codes[16] = {}; // four of K each
    if constexpr (!Pack) {
        for (int n = 0; n < 16; ++n) {
            __builtin_memcpy(&codes[n], code(n), 4);
        }
    }
    for (int r = 0; r < 4 && first + r < size_t(rows); ++r) {
        uint8_t *row = native + size_t(r) * blocks * q2_block;
        if constexpr (Pack) {
            __builtin_memcpy(factor(r), row, 2);
        } else {
            __builtin_memcpy(row, factor(r), 2);
        }
        for (int n = 0; n < 16; ++n) {
            if constexpr (Pack) {
                const uint32_t q = row[2 + n];
                codes[n] |= ((q & 3) | (q >> 2 & 3) << 8 | (q >> 4 & 3) << 16 | (q >> 6 & 3) << 24) << (2 * r);
            } else {
                const uint32_t q = codes[n] >> (2 * r);
                row[2 + n] = uint8_t((q & 3) | (q >> 8 & 3) << 2 | (q >> 16 & 3) << 4 | (q >> 24 & 3) << 6);
            }
        }
    }
    if constexpr (Pack) {
        for (int n = 0; n < 16; ++n) {
            __builtin_memcpy(code(n), &codes[n], 4);
        }
    }
}

// Batched mat-mul: weights and activations as FP16 in LDS, V_WMMA_F32_16X16X16_F16 between them.
//
// ggml's MMQ multiplies in int8 and has to convert, scale and offset every 32 weights, which costs as much as the
// matrix instructions. Here the scales go into the weights when a tile is unpacked, and nothing is left but WMMA. A
// tile is 256 rows x 64 columns x 64 of K: every tile reads all of its activations and weights again, and at 512
// columns the activations are most of the traffic, so tiles are tall and the activations FP16 from the start.
using H8  = _Float16 __attribute__((ext_vector_type(8)));
using H16 = _Float16 __attribute__((ext_vector_type(16)));
using F8  = float    __attribute__((ext_vector_type(8)));

constexpr int mm_rows    = 256;
constexpr int mm_cols    = 64;
constexpr int mm_k       = 64;
constexpr int mm_threads = 256;

// A side of the product in LDS: 16 lines (rows or columns) x 16 of K a WMMA operand, in two halves of 8. The 16
// lanes that read a half touch 256 consecutive bytes, so the LDS banks do not collide.
__device__ __forceinline__ int mm_slot(int line, int chunk, int half) {
    return ((line / 16) * (mm_k / 16) + chunk) * 32 + 16 * half + line % 16;
}

__device__ __forceinline__ H8 mm_scaled(uint32_t w0, uint32_t w1, H2 scale, H2 offset, bool q6) {
    const H2 v0 = q6 ? unpack_pair<32, 0>(w0) : unpack_pair<0, 0>(w0);
    const H2 v1 = q6 ? unpack_pair<32, 2>(w0) : unpack_pair<0, 2>(w0);
    const H2 v2 = q6 ? unpack_pair<32, 0>(w1) : unpack_pair<0, 0>(w1);
    const H2 v3 = q6 ? unpack_pair<32, 2>(w1) : unpack_pair<0, 2>(w1);
    const H2 r0 = v0 * scale + offset;
    const H2 r1 = v1 * scale + offset;
    const H2 r2 = v2 * scale + offset;
    const H2 r3 = v3 * scale + offset;
    return {r0[0], r0[1], r1[0], r1[1], r2[0], r2[1], r3[0], r3[1]};
}

// One superblock of one row, held by one thread for the four steps that unpack it. Loading a quarter at a time would
// fetch each of its lines, and the header, from memory again.
template<bool Q6>
struct MmRaw {
    U4       q[8];
    U4       hi[Q6 ? 4 : 1]; // Q6_K: the upper bits, Q4_K: the header
    U4       scales;
    uint16_t d;
};

template<bool Q6>
__device__ __forceinline__ void mm_load(const uint8_t *block, MmRaw<Q6> &raw) {
    constexpr int align = Q6 ? 2 : 16;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        raw.q[c] = read<U4, align>(block + (Q6 ? 0 : q4_qs) + 16 * c);
    }
    if constexpr (Q6) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            raw.hi[c] = read<U4, 2>(block + q6_qh + 16 * c);
        }
        raw.scales = read<U4, 2>(block + q6_scales);
        raw.d      = read<uint16_t, 2>(block + q6_d);
    } else {
        raw.hi[0] = read<U4, 16>(block);
    }
}

template<int quarter>
__device__ __forceinline__ void mm_unpack(const MmRaw<false> &raw, int row, H8 *lds) {
    const U4    h    = raw.hi[0];
    const float d    = fp16_bits(uint16_t(h[0]));
    const float dmin = fp16_bits(uint16_t(h[0] >> 16));
    uint32_t sc = h[1] & 0x3f3f3f3fu;
    uint32_t mn = h[2] & 0x3f3f3f3fu;
    if (quarter / 2) {
        sc = ((h[1] >> 2) & 0x30303030u) | (h[3] & 0x0f0f0f0fu);
        mn = ((h[2] >> 2) & 0x30303030u) | ((h[3] >> 4) & 0x0f0f0f0fu);
    }
    sc >>= 16 * (quarter % 2);
    mn >>= 16 * (quarter % 2);
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        const _Float16 s = _Float16(d * float(uint8_t(sc >> (8 * g))));
        const _Float16 m = _Float16(-dmin * float(uint8_t(mn >> (8 * g))));
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                lds[mm_slot(row, 2 * g + c, e)] = mm_scaled((raw.q[2 * quarter + c][2 * e] >> (4 * g)) & 0x0f0f0f0fu,
                    (raw.q[2 * quarter + c][2 * e + 1] >> (4 * g)) & 0x0f0f0f0fu, H2{s, s}, H2{m, m}, false);
            }
        }
    }
}

template<int quarter>
__device__ __forceinline__ void mm_unpack(const MmRaw<true> &raw, int row, H8 *lds) {
    constexpr int p = quarter % 2, half = quarter / 2;
    const float d = fp16_bits(raw.d);
    #pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int g = 2 * p + e;
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const _Float16 s = _Float16(d * float(static_cast<int8_t>(uint8_t(raw.scales[quarter] >> (8 * (2 * e + c))))));
            const auto join = [&](int i) {
                return ((raw.q[4 * half + 2 * e + c][i] >> (4 * p)) & 0x0f0f0f0fu) | (((raw.hi[2 * half + c][i] >> (2 * g)) & 0x03030303u) << 4);
            };
            #pragma unroll
            for (int o = 0; o < 2; ++o) {
                lds[mm_slot(row, 2 * e + c, o)] = mm_scaled(join(2 * o), join(2 * o + 1), H2{s, s}, H2{_Float16(0), _Float16(0)}, true);
            }
        }
    }
}

// v, or as much of it as is left of the column
__device__ __forceinline__ void mm_store(float *dst, F4 v, int left) {
    if (left >= 4) {
        __builtin_memcpy(dst, &v, sizeof(v));
        return;
    }
    #pragma unroll
    for (int e = 0; e < 3; ++e) {
        if (e < left) {
            dst[e] = v[e];
        }
    }
}

__global__ void mm_half(const float *__restrict__ x, H8 *__restrict__ xh, size_t n8) {
#ifdef MV_HAVE_FDOT2
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    #pragma unroll 1
    for (; i < n8; i += size_t(gridDim.x) * blockDim.x) {
        const F4 u = read<F4, 16>(x + 8 * i), v = read<F4, 16>(x + 8 * i + 4);
        xh[i] = {_Float16(u[0]), _Float16(u[1]), _Float16(u[2]), _Float16(u[3]),
                 _Float16(v[0]), _Float16(v[1]), _Float16(v[2]), _Float16(v[3])};
    }
#endif // MV_HAVE_FDOT2
}

// Native Q4_K and Q6_K weights for mm_wmma: a thread has a row of the tile.
template<bool Q6>
struct MmK {
    using Raw = MmRaw<Q6>;
    const uint8_t *blocks;
    bool           live;

    __device__ __forceinline__ MmK(const uint8_t *weights, const uint8_t *gate, int k, int rows, int row0, int t, bool gated) {
        const int row = row0 + (gated ? t % (mm_rows / 2) : t);
        blocks = (gated && t < mm_rows / 2 ? gate : weights) + size_t(row) * (k / block_k) * bytes;
        live   = row < rows;
    }
    __device__ __forceinline__ void load(int k0, Raw &raw) const {
        if (live) {
            mm_load(blocks + k0 / block_k * bytes, raw);
        }
    }
    __device__ __forceinline__ void unpack(const Raw &raw, int quarter, int t, H8 *lds) const {
        if (!live) {
            return;
        }
        switch (quarter) {
            case 0:  mm_unpack<0>(raw, t, lds); break;
            case 1:  mm_unpack<1>(raw, t, lds); break;
            case 2:  mm_unpack<2>(raw, t, lds); break;
            default: mm_unpack<3>(raw, t, lds); break;
        }
    }
    static __device__ __forceinline__ H8 order(H8 x) {
        return x;
    }

  private:
    static constexpr int bytes = Q6 ? q6_bytes : q4_bytes;
};

// The packed Q2_0 weights as mm_wmma wants them. Four threads share a tile of four rows, each with 16 of the 64 of K of a step.
struct MmQ2 {
    struct Raw {
        U4 codes[4]; // of a step each
        U4 factors[2];
    };
    const uint8_t *tile;    // where the thread's codes start, in the first chunk
    const uint8_t *factors;
    int            k_bytes;
    bool           live;

    __device__ __forceinline__ MmQ2(const uint8_t *stream, const uint8_t *rest, int k, int rows, int row0, int t, bool gated) {
        const int four  = t / 4;
        const int first_wave = row0 / (gated ? 4 : 8); // of the workgroup, whose waves are all in one part
        const int wave  = first_wave + (gated ? four % 32 : four / 2);
        const int which = gated ? four < 32 : four % 2;
        const uint8_t *first = q2_wave(stream, rest, rows, first_wave, k) + size_t(wave - first_wave) * (k / q2_chunk_k) * q2_chunk;
        tile    = first + 512 * (t / 2 % 2 * q2_tiles + which) + 64 * (t % 2);
        factors = first + 1024 * q2_tiles + 128 * which;
        live    = (gated ? wave * 4 : wave * 8 + 4 * which) < rows;
    }
    __device__ __forceinline__ void load(int k0, Raw &raw) const {
        if (!live) {
            return;
        }
        const int chunk = k0 / q2_chunk_k * q2_chunk;
        const int part  = k0 % q2_chunk_k / 256;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            raw.codes[q] = read<U4, 16>(tile + chunk + 128 * part + 16 * q);
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            raw.factors[i] = read<U4, 16>(factors + chunk + 32 * part + 16 * i);
        }
    }
    template<int q>
    __device__ __forceinline__ void step(const Raw &raw, int t, H8 *lds) const {
        const U4       codes = raw.codes[q];
        const uint32_t f0 = raw.factors[q / 2][q % 2 * 2], f1 = raw.factors[q / 2][q % 2 * 2 + 1];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            // another row first in each of the tile's threads, so that they write to different banks
            const int      row = (r + t) % 4;
            const uint32_t two = (row & 2 ? f1 : f0) >> (16 * (row & 1));
            const _Float16 d   = __builtin_bit_cast(_Float16, uint16_t(two));
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const H2 a = pair(codes[2 * e] << 8 >> (2 * row), d), b = pair(codes[2 * e] >> (2 * row), d);
                const H2 c = pair(codes[2 * e + 1] << 8 >> (2 * row), d), g = pair(codes[2 * e + 1] >> (2 * row), d);
                lds[mm_slot(t / 4 * 4 + row, t % 2 * 2 + t / 2 % 2, e)] = H8{a[0], a[1], b[0], b[1], c[0], c[1], g[0], g[1]};
            }
        }
    }
    __device__ __forceinline__ void unpack(const Raw &raw, int q, int t, H8 *lds) const {
        if (!live) {
            return;
        }
        switch (q) {
            case 0:  step<0>(raw, t, lds); break;
            case 1:  step<1>(raw, t, lds); break;
            case 2:  step<2>(raw, t, lds); break;
            default: step<3>(raw, t, lds); break;
        }
    }
    // Weights whose codes are in the low bits of the upper bytes. The FP16 of -1, 0, 1 and 2 end in a zero byte, and the code picks the
    // other one from a table.
    static __device__ __forceinline__ H2 pair(uint32_t q, _Float16 d) {
        const uint32_t bits = __builtin_amdgcn_perm(0u, 0x403c00bcu, (q & 0x03000300u) | 0x000c000cu);
        return __builtin_bit_cast(H2, bits) * H2{d, d};
    }
    static __device__ __forceinline__ H8 order(H8 x) {
        return __builtin_shufflevector(x, x, 0, 2, 1, 3, 4, 6, 5, 7);
    }
};

// Gated: lines 0-127 of a tile are rows of the gate, 128-255 the same rows of `weights` (up), and y gets
// SiLU(gate x) * (up x). The two products are never written: at 512 columns they are 31 MB of an LFM3 FFN.
template<class Weights, bool Gated>
__global__ __launch_bounds__(mm_threads) void mm_wmma(const uint8_t *__restrict__ weights, const uint8_t *__restrict__ gate,
                                                      const H8 *__restrict__ x, float *__restrict__ y, int k, int rows, int cols) {
#ifdef MV_HAVE_FDOT2
    __shared__ H8 a_lds[mm_rows * mm_k / 8];
    __shared__ H8 b_lds[mm_cols * mm_k / 8];

    const int t      = threadIdx.x;
    const int lane   = t % 32;
    constexpr int tile_rows_out = Gated ? mm_rows / 2 : mm_rows;
    const int row0   = int(blockIdx.x) * tile_rows_out;
    const int col0   = int(blockIdx.y) * mm_cols;
    const int wrow0  = 32 * (t / 32); // in lines of the tile
    const Weights w(weights, gate, k, rows, row0, t, Gated);

    H8                    f[2];
    typename Weights::Raw raw;
    // 128 consecutive bytes a column an instruction
    const int fcol = col0 + t / 8;
    const auto load_x = [&](int k0) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (fcol + 32 * i < cols) {
                f[i] = x[size_t(fcol + 32 * i) * (k / 8) + k0 / 8 + t % 8];
            }
        }
    };

    F8 acc[2][mm_cols / 16] = {};
    load_x(0);
    w.load(0, raw);
    #pragma unroll 1
    for (int k0 = 0; k0 < k; k0 += mm_k) {
        w.unpack(raw, k0 / mm_k % 4, t, a_lds);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (fcol + 32 * i < cols) {
                b_lds[mm_slot(t / 8 + 32 * i, (t % 8) / 2, t % 2)] = Weights::order(f[i]);
            }
        }
        // the next step's loads run under this step's matrix instructions
        if (k0 + mm_k < k) {
            load_x(k0 + mm_k);
            if ((k0 + mm_k) % block_k == 0) {
                w.load(k0 + mm_k, raw);
            }
        }
        lds_barrier();

        if (row0 + wrow0 % tile_rows_out < rows) {
            #pragma unroll 1
            for (int c = 0; c < mm_k / 16; ++c) {
                H16 a[2];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    a[i].lo = a_lds[mm_slot(wrow0 + 16 * i + lane % 16, c, 0)];
                    a[i].hi = a_lds[mm_slot(wrow0 + 16 * i + lane % 16, c, 1)];
                }
                #pragma unroll
                for (int j = 0; j < mm_cols / 16; ++j) {
                    if (col0 + 16 * j >= cols) {
                        break;
                    }
                    H16 b;
                    b.lo = b_lds[mm_slot(16 * j + lane % 16, c, 0)];
                    b.hi = b_lds[mm_slot(16 * j + lane % 16, c, 1)];
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[i], b, acc[i][j]);
                    }
                }
            }
        }
        lds_barrier();
    }

    // A lane holds every other row of one column. Written like that, each result is its own masked write to memory and
    // the write-back took as long as the product, so 16 columns at a time go through LDS and out as whole lines.
    float *out = reinterpret_cast<float *>(a_lds);
    static_assert(sizeof(a_lds) >= 16 * mm_rows * sizeof(float));
    // unrolled: a run-time index into acc would put all of it in private memory
    #pragma unroll
    for (int j = 0; j < mm_cols / 16; ++j) {
        if (col0 + 16 * j >= cols) {
            break;
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                out[(lane % 16) * mm_rows + wrow0 + 16 * i + 2 * l + lane / 16] = acc[i][j][l];
            }
        }
        lds_barrier();
        if constexpr (Gated) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int c = 8 * i + t / 32;
                const int r = 4 * (t % 32);
                if (col0 + 16 * j + c >= cols) {
                    continue;
                }
                const F4 g = *reinterpret_cast<const F4 *>(out + c * mm_rows + r);
                const F4 u = *reinterpret_cast<const F4 *>(out + c * mm_rows + mm_rows / 2 + r);
                F4 v;
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    v[e] = g[e] / (1.0f + __builtin_expf(-g[e])) * u[e];
                }
                mm_store(y + size_t(col0 + 16 * j + c) * rows + row0 + r, v, rows - row0 - r);
            }
            lds_barrier();
            continue;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            // 1024 consecutive bytes a column an instruction
            const int c = 4 * i + t / 64;
            const int r = 4 * (t % 64);
            if (col0 + 16 * j + c >= cols) {
                continue;
            }
            const F4 v = *reinterpret_cast<const F4 *>(out + c * mm_rows + r);
            mm_store(y + size_t(col0 + 16 * j + c) * rows + row0 + r, v, rows - row0 - r);
        }
        lds_barrier();
    }
#endif // MV_HAVE_FDOT2
}

// A few columns at once, the pass that checks a short guess: the packed weights are read and decoded once and every column has its own
// dots. Two columns cost little more than one, four less than mm_wmma, which multiplies by sixteen whether they are there or not. At
// eight it is the other way round, 750 us to 490 for LFM3's gate/up pair. Activations come in FP16 and stay in LDS for 2048 of K at
// a time.
constexpr int cols_max     = 4;
constexpr int cols_threads = 256;
constexpr int cols_blocks  = 8; // of K in LDS

// By value: __builtin_bit_cast of a vector's element reads element 0 whatever the index (clang 23).
__device__ __forceinline__ H2 pair_bits(uint32_t bits) {
    return __builtin_bit_cast(H2, bits);
}

template<int N>
struct ColStage {
    static constexpr int pairs = cols_blocks * block_k / 2; // a column
    static constexpr int sums  = cols_blocks * block_k / 32;

    U4 next[N];

    // 4096 consecutive bytes a column an instruction
    __device__ __forceinline__ void load(const H8 *x, int k, int b0) {
        const int i = b0 * (block_k / 8) + int(threadIdx.x);
        if (i < k / 8) {
            #pragma unroll
            for (int c = 0; c < N; ++c) {
                next[c] = read<U4, 16>(x + size_t(c) * (k / 8) + i);
            }
        }
    }

    __device__ __forceinline__ void store(H2 *x_lds, float *sums_lds) const {
        const int t = threadIdx.x;
        #pragma unroll
        for (int c = 0; c < N; ++c) {
            *reinterpret_cast<U4 *>(x_lds + c * pairs + bank_order(4 * t)) = next[c];
            const H8 v = __builtin_bit_cast(H8, next[c]);
            float sum = ((float(v[0]) + float(v[1])) + (float(v[2]) + float(v[3]))) + ((float(v[4]) + float(v[5])) + (float(v[6]) + float(v[7])));
            sum += __shfl_xor(sum, 1);
            sum += __shfl_xor(sum, 2);
            if (t % 4 == 0) {
                sums_lds[c * sums + t / 4] = sum;
            }
        }
    }
};

template<int N, bool Gated>
__device__ __forceinline__ void cols_store(float (&acc)[stream_tiles][N], float *y, int row, int rows, int lane) {
    #pragma unroll
    for (int c = 0; c < N; ++c) {
        const float sum0 = reduce_row<8>(acc[0][c]);
        const float sum1 = reduce_row<8>(acc[1][c]);
        if (lane == 0) {
            float *out = y + size_t(c) * rows + row;
            if constexpr (Gated) {
                out[0] = sum1 / (1.0f + __builtin_expf(-sum1)) * sum0;
            } else {
                out[0] = sum0;
                if (row + tile_rows < rows) {
                    out[tile_rows] = sum1;
                }
            }
        }
    }
}

template<int N, bool Gated>
__global__ __launch_bounds__(cols_threads) void q4_stream_cols(const uint8_t *__restrict__ weights, const H8 *__restrict__ x,
                                                               float *__restrict__ y, int k, int rows) {
#ifdef MV_HAVE_FDOT2
    using Stage = ColStage<N>;
    __align__(16) __shared__ H2 pairs[N * Stage::pairs];
    __shared__ float sums[N * Stage::sums];

    const int blocks = k / block_k;
    const int wave   = int(blockIdx.x) * (cols_threads / wave_size) + int(threadIdx.x) / wave_size;
    const int in     = int(threadIdx.x) % wave_size / q4_lanes;
    const int lane   = int(threadIdx.x) % q4_lanes;
    const int group  = lane & 6;
    const int row    = wave * stream_rows(Gated) + in;
    const uint8_t *stream = weights + size_t(wave) * blocks * stream_tiles * stream_tile;

    Stage stage;
    stage.load(x, k, 0);
    float acc[stream_tiles][N] = {};
    #pragma unroll 1
    for (int b0 = 0; b0 < blocks; b0 += cols_blocks) {
        stage.store(pairs, sums);
        stage.load(x, k, b0 + cols_blocks);
        lds_barrier();
        #pragma unroll 1
        for (int b = b0; b < blocks && b < b0 + cols_blocks && row < rows; ++b) {
            U4 nibbles[stream_tiles];
            U4 headers[stream_tiles];
            #pragma unroll
            for (int t = 0; t < stream_tiles; ++t) {
                const uint8_t *tile = stream + (b * stream_tiles + t) * stream_tile;
                nibbles[t] = read<U4, 16>(tile + 128 * in + 16 * lane);
                headers[t] = read<U4, 16>(tile + 128 * tile_rows + 16 * in);
            }
            H2    q[stream_tiles][16];
            float factor[stream_tiles][2]; // of the dots
            float offset[stream_tiles][2]; // of the sums of x; each of the two lanes per group pair applies half
            #pragma unroll
            for (int t = 0; t < stream_tiles; ++t) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    q[t][2 * i]     = biased_pair<0>(nibbles[t][i]);
                    q[t][2 * i + 1] = biased_pair<1>(nibbles[t][i]);
                    q[t][2 * i + 8] = biased_pair<2>(nibbles[t][i]);
                    q[t][2 * i + 9] = biased_pair<3>(nibbles[t][i]);
                }
                const uint2 sm = q4_scale_min(headers[t], group);
                const float d    = fp16_bits(uint16_t(headers[t][0]));
                const float dmin = fp16_bits(uint16_t(headers[t][0] >> 16));
                #pragma unroll
                for (int g = 0; g < 2; ++g) {
                    factor[t][g] = d * float(uint8_t(sm.x >> (8 * g)));
                    offset[t][g] = -0.5f * (pair_bias * factor[t][g] + dmin * float(uint8_t(sm.y >> (8 * g))));
                }
            }
            #pragma unroll
            for (int c = 0; c < N; ++c) {
                const H2    *xc = pairs + c * Stage::pairs + 128 * (b - b0) + 4 * lane;
                const float *sc = sums + c * Stage::sums + 8 * (b - b0) + group;
                #pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const U4 x0 = read<U4, 16>(xc + 64 * g);
                    const U4 x1 = read<U4, 16>(xc + 64 * g + 32);
                    #pragma unroll
                    for (int t = 0; t < stream_tiles; ++t) {
                        float dot = 0;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            dot = dot_pair(q[t][8 * g + i],     pair_bits(x0[i]), dot);
                        }
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            dot = dot_pair(q[t][8 * g + 4 + i], pair_bits(x1[i]), dot);
                        }
                        acc[t][c] = __builtin_fmaf(offset[t][g], sc[g], __builtin_fmaf(factor[t][g], dot, acc[t][c]));
                    }
                }
            }
        }
        lds_barrier();
    }
    if (row < rows) {
        cols_store<N, Gated>(acc, y, row, rows, lane);
    }
#endif // MV_HAVE_FDOT2
}

// Q6_K in the lane layout: a lane has weights 8 i .. 8 i + 7 of a block for all eight rows of the wave, so that one load of the
// activation, twelve clocks for 16 bytes a lane where a dot takes one, serves eight rows.
//
// The activation in LDS, cols_blocks of K at a time, and the sums of each eight. X: FP16 (H8), or the float the graph has
template<int N, class X>
struct Q6Stage {
    static constexpr int size = cols_blocks * block_k / 8; // of a column: one thread each

    U4 next[N];

    __device__ __forceinline__ void load(const float *x, int k, int b0) {
        const int i = b0 * (block_k / 8) + int(threadIdx.x);
        if (i < k / 8) {
            #pragma unroll
            for (int c = 0; c < N; ++c) {
                const float *from = x + size_t(c) * k + 8 * i;
                const F4 u = read<F4, 16>(from), v = read<F4, 16>(from + 4);
                next[c] = __builtin_bit_cast(U4, H8{_Float16(u[0]), _Float16(u[1]), _Float16(u[2]), _Float16(u[3]),
                                                    _Float16(v[0]), _Float16(v[1]), _Float16(v[2]), _Float16(v[3])});
            }
        }
    }

    __device__ __forceinline__ void load(const H8 *x, int k, int b0) {
        const int i = b0 * (block_k / 8) + int(threadIdx.x);
        if (i < k / 8) {
            #pragma unroll
            for (int c = 0; c < N; ++c) {
                next[c] = read<U4, 16>(x + size_t(c) * (k / 8) + i);
            }
        }
    }

    __device__ __forceinline__ void store(U4 *x_lds, float *sums) const {
        #pragma unroll
        for (int c = 0; c < N; ++c) {
            const U4 bits = next[c];
            const H8 v    = __builtin_bit_cast(H8, bits);
            x_lds[c * size + threadIdx.x] = bits;
            sums[c * size + threadIdx.x]  = ((float(v[0]) + float(v[1])) + (float(v[2]) + float(v[3]))) +
                                            ((float(v[4]) + float(v[5])) + (float(v[6]) + float(v[7])));
        }
    }
};

// Sums of eight rows over the wave: lane i gets row i % 8
__device__ __forceinline__ float reduce_rows(float (&v)[8], int lane) {
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        const bool odd = (lane >> s) & 1;
        #pragma unroll
        for (int r = 0; r < (4 >> s); ++r) {
            const float keep = odd ? v[2 * r + 1] : v[2 * r];
            const float send = odd ? v[2 * r] : v[2 * r + 1];
            v[r] = keep + __shfl_xor(send, 1 << s);
        }
    }
    v[0] += __shfl_xor(v[0], 8);
    v[0] += __shfl_xor(v[0], 16);
    return v[0];
}

template<int N, class X>
__global__ __launch_bounds__(cols_threads) void q6_stream(const uint8_t *__restrict__ weights, const X *__restrict__ x,
                                                          float *__restrict__ y, int k, int rows) {
#ifdef MV_HAVE_FDOT2
    using Stage = Q6Stage<N, X>;
    static_assert(Stage::size == cols_threads);
    __shared__ U4 x_lds[N * Stage::size];
    __shared__ float sums[N * Stage::size];

    const int  blocks = k / block_k;
    const int  wave   = int(blockIdx.x) * (cols_threads / wave_size) + int(threadIdx.x) / wave_size;
    const int  lane   = int(threadIdx.x) % wave_size;
    const bool live   = wave * q6_stream_rows < rows;
    const uint8_t *stream = weights + wave * q6_stream_bytes(blocks);

    Stage stage;
    stage.load(x, k, 0);
    float acc[N][8] = {};
    #pragma unroll 1
    for (int b0 = 0; b0 < blocks; b0 += cols_blocks) {
        stage.store(x_lds, sums);
        stage.load(x, k, b0 + cols_blocks);
        lds_barrier();
        #pragma unroll 1
        for (int b = b0; b < blocks && b < b0 + cols_blocks && live; ++b) {
            const uint8_t *block = stream + q6_stream_factors(blocks) + b * q6_stream_block;
            const U4 w0 = read<U4, 16>(block + 16 * lane);
            const U4 w1 = read<U4, 16>(block + 512 + 16 * lane);
            const U4 w2 = read<U4, 16>(block + 1024 + 16 * lane);
            const U2 s  = read<U2, 8>(block + 1536 + 8 * (lane / 2));
            const U4 ds = read<U4, 16>(stream + 16 * b);
            const uint32_t w[4][3]   = { { w0[0], w0[1], w0[2] }, { w0[3], w1[0], w1[1] }, { w1[2], w1[3], w2[0] }, { w2[1], w2[2], w2[3] } };
            const uint32_t d[4]      = { ds[0], ds[1], ds[2], ds[3] };
            const uint32_t scales[2] = { s[0], s[1] };
            U4    xs[N];
            float bias[N];
            #pragma unroll
            for (int c = 0; c < N; ++c) {
                const int at = c * Stage::size + 32 * (b - b0) + lane;
                xs[c]   = x_lds[at];
                bias[c] = -q6_bias * sums[at];
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float factor = fp16_bits(uint16_t(d[r / 2] >> (16 * (r % 2)))) * float(int8_t(scales[r / 4] >> (8 * (r % 4))));
                const auto &p = w[r / 2];
                const H2 q[4] = {
                    r % 2 ? q6_pair<4>(p[0], p[1], p[2]) : q6_pair<0>(p[0], p[1], p[2]),
                    r % 2 ? q6_pair<5>(p[0], p[1], p[2]) : q6_pair<1>(p[0], p[1], p[2]),
                    r % 2 ? q6_pair<6>(p[0], p[1], p[2]) : q6_pair<2>(p[0], p[1], p[2]),
                    r % 2 ? q6_pair<7>(p[0], p[1], p[2]) : q6_pair<3>(p[0], p[1], p[2]),
                };
                #pragma unroll
                for (int c = 0; c < N; ++c) {
                    float dot = bias[c];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        dot = dot_pair(q[i], pair_bits(xs[c][i]), dot);
                    }
                    acc[c][r] = __builtin_fmaf(factor, dot, acc[c][r]);
                }
            }
        }
        lds_barrier();
    }
    if (live) {
        const int row = wave * q6_stream_rows + lane;
        #pragma unroll
        for (int c = 0; c < N; ++c) {
            const float sum = reduce_rows(acc[c], lane);
            if (lane < q6_stream_rows && row < rows) {
                y[size_t(c) * rows + row] = sum;
            }
        }
    }
#endif // MV_HAVE_FDOT2
}

// Native Q6_K blocks to that layout, one thread for a block of two rows, which share words. Rows past the end stay unwritten or zero.
__global__ void q6_stream_blocks(const uint8_t *__restrict__ src, uint8_t *__restrict__ dst, int rows, int blocks) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (2 * (i / blocks) >= size_t(rows)) {
        return;
    }
    const int    b    = i % blocks;
    const int    pair = i / blocks % 4;
    uint8_t *stream = dst + i / blocks / 4 * q6_stream_bytes(blocks);
    uint8_t *block  = stream + q6_stream_factors(blocks) + b * q6_stream_block;
    const uint8_t *from[2];
    for (int e = 0; e < 2; ++e) {
        const size_t row = 2 * (i / blocks) + e;
        from[e] = row < size_t(rows) ? src + (row * blocks + b) * q6_bytes : nullptr;
        if (from[e]) {
            __builtin_memcpy(stream + 16 * b + 2 * (2 * pair + e), from[e] + q6_d, 2);
            for (int g = 0; g < 16; ++g) {
                block[1536 + 8 * g + 2 * pair + e] = from[e][q6_scales + g];
            }
        }
    }
    for (int lane = 0; lane < 32; ++lane) {
        uint32_t p[8] = {}; // two weights each, in the low six bits of the halves
        for (int j = 0; j < 16; ++j) {
            const uint8_t *block_in = from[j / 8];
            const int n    = 8 * lane + j % 8;
            const int part = n % 128;
            if (block_in) {
                const uint32_t lo = block_in[64 * (n / 128) + part % 64] >> (4 * (part / 64)) & 15;
                const uint32_t hi = block_in[q6_qh + 32 * (n / 128) + part % 32] >> (2 * (part / 32)) & 3;
                p[j / 2] |= (lo | hi << 4) << (16 * (j % 2));
            }
        }
        const uint32_t w[3] = {
            p[0] | p[1] << 6 | (p[6] >> 2 & 0x000f000fu) << 12,
            p[2] | p[3] << 6 | (p[7] >> 2 & 0x000f000fu) << 12,
            p[4] | p[5] << 6 | (p[6] & 0x00030003u) << 12 | (p[7] & 0x00030003u) << 14,
        };
        for (int j = 0; j < 3; ++j) {
            const int n = 3 * pair + j; // of the lane's twelve words
            __builtin_memcpy(block + 512 * (n / 4) + 16 * lane + 4 * (n % 4), &w[j], 4);
        }
    }
}

} // namespace

// Packed copies of weights by the addresses of the matrix and of the gate it shares its stream with (0 without). The native tensors
// stay: MMQ, GET_ROWS and the CPU read them.
struct packed_copy {
    void * data; // null: the allocation failed, keep using the native layout
    size_t native_bytes;
};
static std::mutex                          packed_mutex;
static std::map<std::pair<uintptr_t, uintptr_t>, packed_copy> packed_copies;

// 0: never, 1: tensors in weight buffers (default), 2: any tensor, packed again for each launch (for tests)
static int repack_mode() {
    static const int mode = [] {
        const char * env = getenv("GGML_HIP_RDNA35_REPACK");
        return env ? atoi(env) : 1;
    }();
    return mode;
}

// Q2_0 weights that are packed in their own memory, by address. The two of a gate/up pair point at each other.
struct q2_packed {
    uint8_t * up;
    uint8_t * gate; // null for a single matrix
    int       rows;
    int       k;

    size_t bytes() const { return size_t(rows) * (k / 64) * q2_block; }
};
static std::map<uintptr_t, q2_packed> q2_in_place; // under packed_mutex
static std::set<uintptr_t>            q2_pinned;   // read by something else than a product: stay native

// Packs p where it is, or puts the native blocks back. The caller has seen to it that nothing queued uses them.
template <bool Pack>
static bool q2_convert(const q2_packed & p, cudaStream_t stream) {
    const auto launch = [&](uint8_t * w, uint8_t * gate, uint8_t * packed, uint8_t * rest, const int rows) {
        const size_t tiles = size_t(stream_waves(rows, gate)) * q2_tiles;
        const ggml_cuda_kernel_launch_params params(dim3((tiles * (p.k / 64) + threads - 1) / threads), dim3(threads), 0, stream);
        ggml_cuda_kernel_launch(q2_stream_blocks<Pack>, params, w, gate, packed, rest, rows, p.k);
    };
    const size_t row_bytes = p.bytes() / p.rows;
    // a pair at once, a single matrix (the output head has 286 MB) in slices
    const int    slice     = p.gate ? p.rows : std::max<int>(8, std::min<size_t>(p.rows, (size_t(32) << 20) / row_bytes / 8 * 8));
    const size_t part      = slice * row_bytes;
    void * tmp = nullptr;
    if (cudaMalloc(&tmp, p.gate ? 2 * part : part) != cudaSuccess) {
        return false;
    }
    auto * from = static_cast<uint8_t *>(tmp);
    if (p.gate) {
        CUDA_CHECK(cudaMemcpyAsync(from,        p.up,   part, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(from + part, p.gate, part, cudaMemcpyDeviceToDevice, stream));
        if (Pack) {
            launch(from, from + part, p.up, p.gate, p.rows);
        } else {
            launch(p.up, p.gate, from, nullptr, p.rows);
        }
    } else {
        for (int row = 0; row < p.rows; row += slice) {
            const int n = std::min(slice, p.rows - row);
            uint8_t * at = p.up + row * row_bytes;
            CUDA_CHECK(cudaMemcpyAsync(from, at, n * row_bytes, cudaMemcpyDeviceToDevice, stream));
            if (Pack) {
                launch(from, nullptr, at, nullptr, n);
            } else {
                launch(at, nullptr, from, nullptr, n);
            }
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(tmp));
    return true;
}

// Native blocks again for every tensor packed in place that has memory in [data, data + size), under packed_mutex
static void q2_restore(const void * data, const size_t size) {
    const uintptr_t lo = reinterpret_cast<uintptr_t>(data);
    const uintptr_t hi = lo + size;
    for (auto it = q2_in_place.begin(); it != q2_in_place.end();) {
        const q2_packed p = it->second;
        if (it->first >= hi || it->first + p.bytes() <= lo) {
            ++it;
            continue;
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        if (!q2_convert<false>(p, cudaStreamPerThread)) {
            GGML_ABORT("no memory to restore packed Q2_0 weights");
        }
        q2_in_place.erase(reinterpret_cast<uintptr_t>(p.up));
        q2_in_place.erase(reinterpret_cast<uintptr_t>(p.gate));
        it = q2_in_place.begin();
    }
}

// Sees to it that w (with gate) is packed in place. False if it has to be read in its native layout.
static bool q2_pack(const ggml_tensor * w, const ggml_tensor * gate, cudaStream_t stream) {
    const int mode = repack_mode();
    // a packed tensor has whole waves, and a pair's are split where a workgroup of either kernel starts (32 waves of four rows)
    if (mode == 0 || w->ne[1] % (gate ? 256 : 8) != 0) {
        return false;
    }
    for (const ggml_tensor * t : { w, gate }) {
        if (mode == 1 && t && (!t->buffer || ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS)) {
            return false;
        }
    }
    const q2_packed p = { static_cast<uint8_t *>(w->data), gate ? static_cast<uint8_t *>(gate->data) : nullptr, int(w->ne[1]), int(w->ne[0]) };

    std::lock_guard<std::mutex> lock(packed_mutex);
    const auto found = q2_in_place.find(reinterpret_cast<uintptr_t>(p.up));
    if (found != q2_in_place.end() && found->second.up == p.up && found->second.gate == p.gate && found->second.rows == p.rows && found->second.k == p.k) {
        return true;
    }
    if (p.up == p.gate || q2_pinned.count(reinterpret_cast<uintptr_t>(p.up)) || q2_pinned.count(reinterpret_cast<uintptr_t>(p.gate))) {
        return false;
    }
    q2_restore(p.up, p.bytes());
    if (p.gate) {
        q2_restore(p.gate, p.bytes());
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    if (!q2_convert<true>(p, stream)) {
        GGML_LOG_WARN("%s: no memory to pack %s, decoding it from the native layout\n", __func__, w->name);
        return false;
    }
    q2_in_place[reinterpret_cast<uintptr_t>(p.up)] = p;
    if (p.gate) {
        q2_in_place[reinterpret_cast<uintptr_t>(p.gate)] = p;
    }
    return true;
}

void ggml_cuda_rdna35_native(const void * data, size_t size) {
    std::lock_guard<std::mutex> lock(packed_mutex);
    if (!q2_in_place.empty()) {
        q2_restore(data, size);
    }
}

void ggml_cuda_rdna35_free_buffer(const void * data, size_t size) {
    {
        std::lock_guard<std::mutex> lock(packed_mutex);
        const uintptr_t lo = reinterpret_cast<uintptr_t>(data);
        q2_in_place.erase(q2_in_place.lower_bound(lo), q2_in_place.lower_bound(lo + size));
        q2_pinned.erase(q2_pinned.lower_bound(lo), q2_pinned.lower_bound(lo + size));
    }
    ggml_cuda_mmvq_rdna35_forget(data, size);
}

// Anything but a product (GET_ROWS on tied embeddings, a copy) reads the native blocks: such a tensor is never packed, or
// it would change its form twice a graph.
static void q2_pin_other_uses(const ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * src = node->src[j];
            if (!src || src->type != GGML_TYPE_Q2_0 || !src->data || ggml_is_empty(src) || (node->op == GGML_OP_MUL_MAT && j == 0) ||
                node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE) {
                continue;
            }
            const ggml_tensor * base = src->view_src ? src->view_src : src;
            std::lock_guard<std::mutex> lock(packed_mutex);
            if (q2_pinned.insert(reinterpret_cast<uintptr_t>(base->data)).second) {
                q2_restore(base->data, ggml_nbytes(base));
            }
        }
    }
}

void ggml_cuda_mmvq_rdna35_forget(const void * data, size_t size) {
    std::lock_guard<std::mutex> lock(packed_mutex);
    if (!q2_in_place.empty()) {
        q2_restore(data, size);
    }
    if (packed_copies.empty()) {
        return;
    }
    const uintptr_t lo = reinterpret_cast<uintptr_t>(data);
    const uintptr_t hi = lo + size;
    for (auto it = packed_copies.begin(); it != packed_copies.end();) {
        // a gate has the size of its up matrix
        const auto     [w, gate] = it->first;
        const uintptr_t bytes    = it->second.native_bytes;
        if ((w < hi && w + bytes > lo) || (gate && gate < hi && gate + bytes > lo)) {
            if (it->second.data) {
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaFree(it->second.data));
            }
            it = packed_copies.erase(it);
        } else {
            ++it;
        }
    }
}

// The packed copy of w (and gate), made on first use. Null if they have to be read in their native layout.
static const uint8_t * packed_weights(const ggml_tensor * w, const ggml_tensor * gate, cudaStream_t stream) {
    const int mode = repack_mode();
    if (mode == 0) {
        return nullptr;
    }
    for (const ggml_tensor * t : { w, gate }) {
        if (mode == 1 && t && (!t->buffer || ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS)) {
            return nullptr;
        }
    }
    const auto      key    = std::make_pair(reinterpret_cast<uintptr_t>(w->data), gate ? reinterpret_cast<uintptr_t>(gate->data) : 0);
    const size_t    native = ggml_nbytes(w);
    if (mode == 2) {
        ggml_cuda_mmvq_rdna35_forget(w->data, native);
        if (gate) {
            ggml_cuda_mmvq_rdna35_forget(gate->data, native);
        }
    }

    std::lock_guard<std::mutex> lock(packed_mutex);
    const auto found = packed_copies.find(key);
    if (found != packed_copies.end()) {
        GGML_ASSERT(found->second.native_bytes == native);
        return static_cast<const uint8_t *>(found->second.data);
    }

    const bool   q6     = w->type == GGML_TYPE_Q6_K;
    const int    rows   = w->ne[1];
    const int    blocks = w->ne[0] / block_k;
    void       * data   = nullptr;
    const size_t n_blocks = size_t(stream_waves(rows, gate)) * blocks * stream_tiles * tile_rows; // eight rows to a wave
    const size_t bytes    = q6 ? stream_waves(rows, false) * q6_stream_bytes(blocks) : n_blocks * q4_bytes;
    if (cudaMalloc(&data, bytes) != cudaSuccess) {
        GGML_LOG_WARN("%s: no memory for a packed copy of %s, decoding it from the native layout\n", __func__, w->name);
        data = nullptr;
    } else {
        const ggml_cuda_kernel_launch_params params(dim3((n_blocks + threads - 1) / threads), dim3(threads), 0, stream);
        const auto * src = static_cast<const uint8_t *>(w->data);
        auto       * dst = static_cast<uint8_t *>(data);
        if (q6) {
            ggml_cuda_kernel_launch(q6_stream_blocks, params, src, dst, rows, blocks);
        } else {
            ggml_cuda_kernel_launch(stream_blocks, params, src, gate ? static_cast<const uint8_t *>(gate->data) : nullptr, dst, rows, blocks);
        }
    }
    packed_copies[key] = { data, native };
    return static_cast<const uint8_t *>(data);
}

template <int K>
static void launch_rdna35(const ggml_tensor * w, const ggml_tensor * gate, const float * x, float * y, cudaStream_t stream) {
    const int    rows   = w->ne[1];
    const auto * native = static_cast<const uint8_t *>(w->data);
    if (const uint8_t * packed = packed_weights(w, gate, stream)) {
        constexpr int waves = threads / wave_size;
        const ggml_cuda_kernel_launch_params stream_params(dim3((stream_waves(rows, gate) + waves - 1) / waves), dim3(threads), 0, stream);
        if (w->type == GGML_TYPE_Q6_K) {
            constexpr int cols_waves = cols_threads / wave_size;
            const ggml_cuda_kernel_launch_params q6_params(dim3((stream_waves(rows, false) + cols_waves - 1) / cols_waves), dim3(cols_threads), 0, stream);
            ggml_cuda_kernel_launch(q6_stream<1, float>, q6_params, packed, x, y, K, rows);
        } else if (gate) {
            ggml_cuda_kernel_launch(q4_stream_matvec<K, true>,  stream_params, packed, rows, x, y);
        } else {
            ggml_cuda_kernel_launch(q4_stream_matvec<K, false>, stream_params, packed, rows, x, y);
        }
    } else if (w->type == GGML_TYPE_Q6_K) {
        const ggml_cuda_kernel_launch_params params(dim3(grid_size<8>(rows)), dim3(threads), 0, stream);
        ggml_cuda_kernel_launch(q6_matvec<K, 8>, params, native, rows, x, y);
    } else if (gate) {
        constexpr int per_group = gate_up_rows * threads / q4_lanes;
        const ggml_cuda_kernel_launch_params gate_params(dim3((int64_t(rows) + per_group - 1) / per_group), dim3(threads), 0, stream);
        ggml_cuda_kernel_launch(q4_gate_up<K>, gate_params, static_cast<const uint8_t *>(gate->data), native, rows, x, y);
    } else {
        const ggml_cuda_kernel_launch_params pair_params(dim3((int64_t(rows) + 31) / 32), dim3(threads), 0, stream);
        ggml_cuda_kernel_launch(q4_matvec_pair<K>, pair_params, native, rows, x, y);
    }
}

// The row lengths the single-column kernels are built for: LFM3-1.7B (2048, 7680) and Ministral 3 3B (3072, 4096, 9216).
static bool rdna35_k(const int64_t k) {
    return k == 2048 || k == 3072 || k == 4096 || k == 7680 || k == 9216;
}

// ... and those a gate/up pair can have
static bool rdna35_embd(const int64_t k) {
    return k <= 4096 && rdna35_k(k);
}

// ... and those of the Q2_0 kernel: Ternary-Bonsai 9B (4096, 12288) and 27B (5120, 6144, 17408)
static bool rdna35_q2_k(const int64_t k) {
    return k == 4096 || k == 5120 || k == 6144 || k == 12288 || k == 17408;
}

static bool rdna35_q2_embd(const int64_t k) {
    return k == 4096 || k == 5120;
}

static bool rdna35_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_HIP_RDNA35_MMVQ");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[ggml_cuda_get_device()].cc);
}

bool ggml_cuda_mmvq_rdna35_gate_up(const ggml_tensor * up, const ggml_tensor * gate) {
    if (!rdna35_enabled() || up->op != GGML_OP_MUL_MAT || gate->op != GGML_OP_MUL_MAT || up->src[0]->type != gate->src[0]->type) {
        return false;
    }
    const int64_t k = up->src[0]->ne[0];
    return up->src[0]->type == GGML_TYPE_Q4_K ? rdna35_embd(k) : up->src[0]->type == GGML_TYPE_Q2_0 && rdna35_q2_embd(k);
}

// whether type, shape and placement of a product fit the kernels, fusion aside
static bool rdna35_fits(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst) {
    if (!rdna35_enabled()) {
        return false;
    }

    const auto aligned = [](const void * p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; };
    const int64_t k    = src0->ne[0];
    const int64_t rows = src0->ne[1];
    const bool    type_fits = src0->type == GGML_TYPE_Q2_0 ? rdna35_q2_k(k) :
                              (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K) && rdna35_k(k);
    if (ids || !type_fits ||
        !ggml_is_matrix(src0) || !ggml_is_contiguous(src0) || rows > INT32_MAX - threads ||
        src1->type != GGML_TYPE_F32 || ggml_nelements(src1) != k ||
        dst->type != GGML_TYPE_F32 || ggml_nelements(dst) != rows ||
        !aligned(src0->data) || !aligned(src1->data)) {
        return false;
    }

    // the kernels read src1 while they write dst
    const auto * x0 = static_cast<const char *>(src1->data);
    const auto * y0 = static_cast<const char *>(dst->data);
    return x0 >= y0 + rows*sizeof(float) || y0 >= x0 + k*sizeof(float);
}

bool ggml_cuda_mmvq_rdna35_plain(const ggml_tensor * mm) {
    return mm->op == GGML_OP_MUL_MAT && rdna35_fits(mm->src[0], mm->src[1], nullptr, mm);
}

// The converted form of the last activation of a context, FP16 for the batched kernels and int8 for Q2_0. Q, K, V and the attention
// gate read one tensor, and a tensor does not change between its consumers in one graph, so it is converted once. A new graph
// starts empty.
struct half_slot {
    const ggml_tensor * src  = nullptr;
    H8                * data = nullptr;
    size_t              n8   = 0;
};
static std::mutex                                             half_mutex;
static std::map<const ggml_backend_cuda_context *, half_slot> half_slots;
static std::map<const ggml_backend_cuda_context *, half_slot> q2_slots; // under half_mutex too

void ggml_cuda_rdna35_graph_begin(const ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph) {
    q2_pin_other_uses(cgraph);
    std::lock_guard<std::mutex> lock(half_mutex);
    for (auto * slots : { &half_slots, &q2_slots }) {
        const auto it = slots->find(ctx);
        if (it != slots->end()) {
            it->second.src = nullptr;
        }
    }
}

void ggml_cuda_rdna35_free(const ggml_backend_cuda_context * ctx) {
    std::lock_guard<std::mutex> lock(half_mutex);
    for (auto * slots : { &half_slots, &q2_slots }) {
        const auto it = slots->find(ctx);
        if (it != slots->end()) {
            CUDA_CHECK(cudaFree(it->second.data));
            slots->erase(it);
        }
    }
}

// makes room for n8 x 16 bytes in a slot whose activation changes
static void half_slot_reserve(half_slot & slot, const size_t n8) {
    if (slot.n8 < n8) {
        if (slot.data) {
            CUDA_CHECK(cudaFree(slot.data)); // waits for the queue
        }
        slot = {};
        CUDA_CHECK(cudaMalloc((void **) &slot.data, n8 * sizeof(H8)));
        slot.n8 = n8;
    }
}

static const H8 * half_activation(ggml_backend_cuda_context & ctx, const ggml_tensor * src1) {
    std::lock_guard<std::mutex> lock(half_mutex);
    half_slot & slot = half_slots[&ctx];
    if (slot.src == src1) {
        return slot.data;
    }
    const size_t n8 = size_t(ggml_nelements(src1)) / 8;
    half_slot_reserve(slot, n8);
    const ggml_cuda_kernel_launch_params params(dim3(std::min<size_t>((n8 + 255) / 256, 1024)), dim3(256), 0, ctx.stream());
    ggml_cuda_kernel_launch(mm_half, params, static_cast<const float *>(src1->data), slot.data, n8);
    slot.src = src1;
    return slot.data;
}

// int8 columns, q2_x_bytes apart
static const uint8_t * q2_activation(ggml_backend_cuda_context & ctx, const ggml_tensor * src1) {
    std::lock_guard<std::mutex> lock(half_mutex);
    half_slot & slot = q2_slots[&ctx];
    if (slot.src != src1) {
        const int    k     = src1->ne[0];
        const size_t cols  = ggml_nelements(src1) / k;
        const size_t bytes = q2_x_bytes(k);
        half_slot_reserve(slot, cols * bytes / sizeof(H8));
        const ggml_cuda_kernel_launch_params params(dim3((k / 4 + threads - 1) / threads), dim3(threads), 0, ctx.stream());
        for (size_t c = 0; c < cols; ++c) {
            ggml_cuda_kernel_launch(q2_quantize, params, static_cast<const float *>(src1->data) + c * k,
                reinterpret_cast<uint32_t *>(reinterpret_cast<uint8_t *>(slot.data) + c * bytes), k);
        }
        slot.src = src1;
    }
    return reinterpret_cast<const uint8_t *>(slot.data);
}

// Long rows go in groups of 256 lanes: they share one copy of the activation in LDS.
template <int K>
static void launch_q2_k(const ggml_tensor * w, const ggml_tensor * gate, const uint8_t * x, float * y, const int cols, cudaStream_t stream) {
    constexpr int group = K > 8192 ? 256 : 128;
    constexpr int waves = group / wave_size;
    const int    rows   = w->ne[1];
    const auto * packed = static_cast<const uint8_t *>(w->data);
    const auto * rest   = gate ? static_cast<const uint8_t *>(gate->data) : nullptr;
    const ggml_cuda_kernel_launch_params params(dim3((stream_waves(rows, gate) + waves - 1) / waves), dim3(group), 0, stream);
    for (int c = 0; c < cols; ++c) {
        const auto * xc = reinterpret_cast<const U4 *>(x + size_t(c) * q2_x_bytes(K));
        float      * yc = y + size_t(c) * rows;
        if constexpr (K == 4096 || K == 5120) {
            if (gate) {
                ggml_cuda_kernel_launch(q2_stream<K, group, true>, params, packed, rest, rows, xc, yc);
                continue;
            }
        }
        GGML_ASSERT(!gate);
        ggml_cuda_kernel_launch(q2_stream<K, group, false>, params, packed, rest, rows, xc, yc);
    }
}

// One column at a time. False if the weights are not packed, ggml's kernel reads the native blocks.
static bool launch_q2(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * gate, const ggml_tensor * src1, float * y) {
    cudaStream_t stream = ctx.stream();
    if (!q2_pack(w, gate, stream)) {
        return false;
    }
    const uint8_t * x    = q2_activation(ctx, src1);
    const int       cols = ggml_nelements(src1) / src1->ne[0];
    switch (w->ne[0]) {
        case  4096: launch_q2_k< 4096>(w, gate, x, y, cols, stream); break;
        case  5120: launch_q2_k< 5120>(w, gate, x, y, cols, stream); break;
        case  6144: launch_q2_k< 6144>(w, gate, x, y, cols, stream); break;
        case 12288: launch_q2_k<12288>(w, gate, x, y, cols, stream); break;
        case 17408: launch_q2_k<17408>(w, gate, x, y, cols, stream); break;
        default: GGML_ABORT("rdna35_q2_k and this switch disagree");
    }
    return true;
}

bool ggml_cuda_mmvq_rdna35(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                           const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
    if (!rdna35_fits(src0, src1, ids, dst)) {
        return false;
    }

    const int64_t k = src0->ne[0];

    const ggml_tensor * gate = nullptr;
    const bool q2 = src0->type == GGML_TYPE_Q2_0;
    if (fusion) {
        if (!fusion->gate || fusion->x_bias || fusion->gate_bias || fusion->x_scale || fusion->gate_scale || fusion->shared_up ||
            fusion->glu_op != GGML_GLU_OP_SWIGLU || (q2 ? !rdna35_q2_embd(k) : src0->type != GGML_TYPE_Q4_K || !rdna35_embd(k)) ||
            fusion->gate->type != src0->type || !ggml_are_same_shape(fusion->gate, src0) ||
            !ggml_is_contiguous(fusion->gate) || reinterpret_cast<uintptr_t>(fusion->gate->data) % 16 != 0) {
            return false;
        }
        gate = fusion->gate;
    }

    if (q2) {
        return launch_q2(ctx, src0, gate, src1, static_cast<float *>(dst->data));
    }

    const auto * x = static_cast<const float *>(src1->data);
    auto       * y = static_cast<float *>(dst->data);
    switch (k) {
        case 2048: launch_rdna35<2048>(src0, gate, x, y, ctx.stream()); break;
        case 3072: launch_rdna35<3072>(src0, gate, x, y, ctx.stream()); break;
        case 4096: launch_rdna35<4096>(src0, gate, x, y, ctx.stream()); break;
        case 7680: launch_rdna35<7680>(src0, gate, x, y, ctx.stream()); break;
        case 9216: launch_rdna35<9216>(src0, gate, x, y, ctx.stream()); break;
        default: GGML_ABORT("rdna35_k and this switch disagree");
    }
    return true;
}

static bool mmq_rdna35_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_HIP_RDNA35_MMQ");
        return env == nullptr || atoi(env) != 0;
    }();
    const auto aligned = [](const void * p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; };
    if (!enabled || !rdna35_enabled() || (src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q6_K &&
            !(src0->type == GGML_TYPE_Q2_0 && rdna35_q2_k(src0->ne[0]))) ||
        !ggml_is_matrix(src0) || !ggml_is_contiguous(src0) || src1->type != GGML_TYPE_F32 || !ggml_is_matrix(src1) ||
        !ggml_is_contiguous(src1) || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || src1->ne[0] != src0->ne[0] ||
        src0->ne[1] > INT32_MAX - mm_rows || src1->ne[1] > INT32_MAX - mm_cols || !aligned(src0->data) || !aligned(src1->data)) {
        return false;
    }
    const auto * x0 = static_cast<const char *>(src1->data);
    const auto * y0 = static_cast<const char *>(dst->data);
    return !(x0 < y0 + ggml_nbytes(dst) && y0 < x0 + ggml_nbytes(src1));
}

// The few columns of a pass that checks guessed tokens, from the packed weights. False if mm_wmma is the better way.
static bool launch_stream_cols(const ggml_tensor * w, const ggml_tensor * gate, const H8 * x, float * y, int cols, cudaStream_t stream) {
    const bool q6 = w->type == GGML_TYPE_Q6_K;
    if (w->type == GGML_TYPE_Q2_0 || cols < 2 || cols > cols_max || (q6 && gate) || !rdna35_k(w->ne[0])) {
        return false;
    }
    const uint8_t * packed = packed_weights(w, gate, stream);
    if (!packed) {
        return false;
    }
    const int k = w->ne[0], rows = w->ne[1];
    constexpr int waves = cols_threads / wave_size;
    const ggml_cuda_kernel_launch_params params(dim3((stream_waves(rows, gate) + waves - 1) / waves), dim3(cols_threads), 0, stream);
    const auto launch = [&](auto n) {
        constexpr int N = decltype(n)::value;
        if (q6) {
            ggml_cuda_kernel_launch(q6_stream<N, H8>, params, packed, x, y, k, rows);
        } else if (gate) {
            ggml_cuda_kernel_launch(q4_stream_cols<N, true>, params, packed, x, y, k, rows);
        } else {
            ggml_cuda_kernel_launch(q4_stream_cols<N, false>, params, packed, x, y, k, rows);
        }
    };
    switch (cols) {
        case 2:  launch(std::integral_constant<int, 2>{}); break;
        case 3:  launch(std::integral_constant<int, 3>{}); break;
        case 4:  launch(std::integral_constant<int, 4>{}); break;
        default: GGML_ABORT("cols_max and this switch disagree");
    }
    return true;
}

// Up to so many columns of Q2_0 the decode kernel is faster, a column at a time: 247 us each for the 9B's gate/up pair, where mm_wmma
// takes 1430 to 1510 for 2 to 16.
constexpr int q2_cols_max = 5;

// False if the weights have to be read in their native layout
static bool launch_mmq_rdna35(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * gate,
                              const ggml_tensor * src1, ggml_tensor * dst) {
    const int  k = src0->ne[0], rows = src0->ne[1], cols = src1->ne[1];
    const bool q2 = src0->type == GGML_TYPE_Q2_0;
    if (q2 && cols <= q2_cols_max && (!gate || rdna35_q2_embd(k))) {
        return launch_q2(ctx, src0, gate, src1, static_cast<float *>(dst->data));
    }
    if (q2 && !q2_pack(src0, gate, ctx.stream())) {
        return false;
    }
    const H8 * x = half_activation(ctx, src1);
    if (launch_stream_cols(src0, gate, x, static_cast<float *>(dst->data), cols, ctx.stream())) {
        return true;
    }
    const int  tile = gate ? mm_rows / 2 : mm_rows;
    const ggml_cuda_kernel_launch_params params(dim3((rows + tile - 1) / tile, (cols + mm_cols - 1) / mm_cols),
        dim3(mm_threads), 0, ctx.stream());
    const auto * w = static_cast<const uint8_t *>(src0->data);
    const auto * g = gate ? static_cast<const uint8_t *>(gate->data) : nullptr;
    auto       * y = static_cast<float *>(dst->data);
    const bool  q6 = src0->type == GGML_TYPE_Q6_K;
    if (q2) {
        if (gate) {
            ggml_cuda_kernel_launch(mm_wmma<MmQ2, true>,  params, w, g, x, y, k, rows, cols);
        } else {
            ggml_cuda_kernel_launch(mm_wmma<MmQ2, false>, params, w, g, x, y, k, rows, cols);
        }
    } else if (gate) {
        if (q6) {
            ggml_cuda_kernel_launch(mm_wmma<MmK<true>,  true>, params, w, g, x, y, k, rows, cols);
        } else {
            ggml_cuda_kernel_launch(mm_wmma<MmK<false>, true>, params, w, g, x, y, k, rows, cols);
        }
    } else if (q6) {
        ggml_cuda_kernel_launch(mm_wmma<MmK<true>,  false>, params, w, g, x, y, k, rows, cols);
    } else {
        ggml_cuda_kernel_launch(mm_wmma<MmK<false>, false>, params, w, g, x, y, k, rows, cols);
    }
    return true;
}

bool ggml_cuda_mmq_rdna35(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                          const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
    if (ids || fusion || !mmq_rdna35_supported(src0, src1, dst)) {
        return false;
    }
    return launch_mmq_rdna35(ctx, src0, nullptr, src1, dst);
}

int64_t ggml_cuda_mmq_rdna35_min_cols() {
    static const int64_t min_cols = [] {
        const char * env = getenv("GGML_HIP_RDNA35_MMQ_MIN_COLS");
        return env ? std::max<int64_t>(atoi(env), 2) : int64_t(2);
    }();
    return min_cols;
}

bool ggml_cuda_mmq_rdna35_gate_up(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * glu) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_HIP_RDNA35_MMQ_GATE");
        return env == nullptr || atoi(env) != 0;
    }();
    const ggml_tensor * src0 = up->src[0];
    const ggml_tensor * src1 = up->src[1];
    if (!enabled || up->op != GGML_OP_MUL_MAT || gate->op != GGML_OP_MUL_MAT || gate->src[1] != src1 || src1->ne[1] < ggml_cuda_mmq_rdna35_min_cols() ||
        ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0 || ggml_get_src_scale(up, 0) || ggml_get_src_scale(gate, 0) ||
        gate->src[0]->type != src0->type || !ggml_are_same_shape(gate->src[0], src0) || !ggml_is_contiguous(gate->src[0]) ||
        reinterpret_cast<uintptr_t>(gate->src[0]->data) % 16 != 0 || !ggml_are_same_shape(glu, up) || !mmq_rdna35_supported(src0, src1, glu)) {
        return false;
    }
    return launch_mmq_rdna35(ctx, src0, gate->src[0], src1, glu);
}

#else

int64_t ggml_cuda_mmq_rdna35_min_cols() {
    return INT64_MAX;
}

void ggml_cuda_rdna35_graph_begin(const ggml_backend_cuda_context *, const ggml_cgraph *) {}
void ggml_cuda_rdna35_native(const void *, size_t) {}
void ggml_cuda_rdna35_free_buffer(const void *, size_t) {}
void ggml_cuda_rdna35_free(const ggml_backend_cuda_context *) {}

bool ggml_cuda_mmq_rdna35_gate_up(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    return false;
}

bool ggml_cuda_mmq_rdna35(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
                          ggml_tensor *, const ggml_cuda_mm_fusion_args_host *) {
    return false;
}

void ggml_cuda_mmvq_rdna35_forget(const void *, size_t) {}

bool ggml_cuda_mmvq_rdna35_gate_up(const ggml_tensor *, const ggml_tensor *) {
    return false;
}

bool ggml_cuda_mmvq_rdna35_plain(const ggml_tensor *) {
    return false;
}

bool ggml_cuda_mmvq_rdna35(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
                           ggml_tensor *, const ggml_cuda_mm_fusion_args_host *) {
    return false;
}

#endif // GGML_USE_HIP
