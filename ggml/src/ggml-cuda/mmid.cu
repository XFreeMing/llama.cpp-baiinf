#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "convert.cuh"
#include "mmid.cuh"

#include <cstring>

static const bool baiinf_parity_ids = []() {
    const char * value = getenv("BAIINF_PARITY_IDS");
#if defined(__linux__) && defined(GGML_USE_HIP)
    if (!value) { return true; }
#endif
    if (!value || strcmp(value, "0") == 0) { return false; }
    if (strcmp(value, "1") == 0) { return true; }
    GGML_ABORT("BAIINF_PARITY_IDS must be 0 or 1, got '%s'", value);
}();

// To reduce shared memory use, store "it" and "iex_used" with 22/10 bits each.
struct mm_ids_helper_store {
    uint32_t data;

    __device__ mm_ids_helper_store(const uint32_t it, const uint32_t iex_used) {
        data = (it & 0x003FFFFF) | (iex_used << 22);
    }

    __device__ uint32_t it() const {
        return data & 0x003FFFFF;
    }

    __device__ uint32_t iex_used() const {
        return data >> 22;
    }
};
static_assert(sizeof(mm_ids_helper_store) == 4, "unexpected size for mm_ids_helper_store");

static __device__ void write_tile_spec(ggml_cuda_mm_id_tile_spec * tile_spec, int expert,
        int nex_prev, int n_dumped, uint3 tile_width) {
    int col_low  = nex_prev;
    int col_high = nex_prev + min(int(tile_width.z), n_dumped);

    // The while loop covers all tiles at the seams containing the column with % tile_width == 0.
    // The tiles of the skipped slots are empty, no matrix multiplication is done for them.
    while (col_high > fastdiv(col_low + tile_width.z - 1, tile_width) * tile_width.z) {
        tile_spec[fastdiv(col_low + tile_width.z - 1, tile_width) + max(expert, 0)]
            = {expert, col_low, expert < 0 ? col_low : col_high, /*padding =*/ 0};

        col_low  = col_high;
        col_high = min(col_high + int(tile_width.z), nex_prev + n_dumped);
    }

    if (expert < 0) {
        return;
    }

    // Finally, at most one extra tile_spec between the seams per expert.
    tile_spec[fastdiv(nex_prev + n_dumped + tile_width.z - 1, tile_width) + expert]
        = {expert, col_low, col_high, /*padding =*/ 0};
}

#if defined(GGML_USE_HIP)
__launch_bounds__(4*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mm_ids_helper_4warp(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        ggml_cuda_mm_id_tile_spec * spec, uint3 width, const int n_tokens, const int nchannels_y, const int si1, const int sis1, const bool write_inverse) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int n_expert_used = 8;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const int expert = blockIdx.x;
    const int n_tokens_warp = (n_tokens + 3) / 4;
    const int token_begin = warp*n_tokens_warp;
    const int token_end = min(token_begin + n_tokens_warp, n_tokens);

    extern __shared__ char data_mm_ids_helper_4warp[];
    mm_ids_helper_store * store = (mm_ids_helper_store *) data_mm_ids_helper_4warp;
    __shared__ int counts[4];
    __shared__ int lower[4];

    int nex_prev = 0;
    int it_compact = 0;
    for (int it0 = token_begin; it0 < token_end; it0 += warp_size/n_expert_used) {
        const int it = it0 + lane/n_expert_used;
        const int iex = lane % n_expert_used;
        const int expert_used = it < token_end ? ids[it*si1 + iex] : INT_MAX;
        const int iex_used = expert_used == expert ? iex : -1;
        nex_prev += expert_used < expert;

        const int add_self = warp_reduce_any<n_expert_used>(iex_used != -1);
        int add_lower = 0;
#pragma unroll
        for (int offset = n_expert_used; offset < warp_size; offset += n_expert_used) {
            const int tmp = __shfl_up_sync(0xFFFFFFFFULL, add_self, offset, warp_size);
            if (lane >= offset) {
                add_lower += tmp;
            }
        }
        if (iex_used != -1) {
            store[token_begin + it_compact + add_lower] = mm_ids_helper_store(it, iex_used);
        }
        it_compact += __shfl_sync(0xFFFFFFFFULL, add_lower + add_self, warp_size - 1, warp_size);
    }
    nex_prev = warp_reduce_sum<warp_size>(nex_prev);
    if (lane == 0) {
        counts[warp] = it_compact;
        lower[warp] = nex_prev;
    }
    __syncthreads();

    int compact_begin = 0;
    int compact_total = 0;
    nex_prev = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        nex_prev += lower[i];
        compact_total += counts[i];
        if (i < warp) {
            compact_begin += counts[i];
        }
    }
    for (int itc = lane; itc < it_compact; itc += warp_size) {
        const mm_ids_helper_store store_it = store[token_begin + itc];
        const int it = store_it.it();
        const int iex_used = store_it.iex_used();
        const int row = nex_prev + compact_begin + itc;
        ids_dst[row] = it*n_expert_used + iex_used;
        if (write_inverse) {
            ids_src1[it*n_expert_used + iex_used] = row;
        } else {
            ids_src1[row] = it*sis1 + iex_used % nchannels_y;
        }
    }
    if (threadIdx.x == 0) {
        write_tile_spec(spec, expert, nex_prev, compact_total, width);
        expert_bounds[expert] = nex_prev;
        if (expert == static_cast<int>(gridDim.x) - 1) {
            expert_bounds[gridDim.x] = nex_prev + compact_total;
        }
    }
}
#endif

#if defined(GGML_USE_HIP) && defined(__linux__)
namespace {
// A tile contains 32 tokens (256 slots). One bit per lane records a slot's
// position, so simultaneous inserts preserve the original slot order.
__global__ void top8_tile_histogram(const int * ids, int * ranks, int * hist, int tokens, int si1) {
    __shared__ unsigned masks[8][256];
    const int t = threadIdx.x;
    const int wave = t / 32;
    const int lane = t % 32;
    const int slot = blockIdx.x*256 + t;
#pragma unroll
    for (int w = 0; w < 8; ++w) masks[w][t] = 0;
    __syncthreads();
    const int expert = slot < tokens*8 ? ids[(slot/8)*si1 + slot%8] : 0;
    if (slot < tokens*8) atomicOr(&masks[wave][expert], 1u << lane);
    __syncthreads();
    unsigned rank = __popc(masks[wave][expert] & ((1u << lane) - 1));
    unsigned count = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < wave) rank += __popc(masks[w][expert]);
        count += __popc(masks[w][t]);
    }
    if (slot < tokens*8) ranks[slot] = rank;
    hist[blockIdx.x*256 + t] = count;
}

// A single block scans the 256 expert totals and converts tile counts to offsets.
__global__ void top8_offsets(int * hist, int * bounds, int tiles, int slots, ggml_cuda_mm_id_tile_spec * spec, uint3 width) {
    __shared__ int totals[256];
    const int e = threadIdx.x;
    int total = 0;
    for (int tile = 0; tile < tiles; ++tile) total += hist[tile*256 + e];
    totals[e] = total;
    __syncthreads();
    for (int step = 1; step < 256; step *= 2) {
        const int add = e >= step ? totals[e-step] : 0;
        __syncthreads();
        totals[e] += add;
        __syncthreads();
    }
    int base = totals[e] - total;
    write_tile_spec(spec, e, base, total, width);
    bounds[e] = base;
    if (e == 255) bounds[256] = slots;
    for (int tile = 0; tile < tiles; ++tile) {
        const int count = hist[tile*256 + e];
        hist[tile*256 + e] = base;
        base += count;
    }
}

__global__ void top8_scatter(const int * ids, const int * ranks, const int * hist, int * src, int * dst,
                             int tokens, int channels, int si1, int sis1, bool inverse) {
    const int slot = blockIdx.x*256 + threadIdx.x;
    if (slot >= tokens*8) return;
    const int token = slot/8, selected = slot%8;
    const int row = hist[blockIdx.x*256 + ids[token*si1 + selected]] + ranks[slot];
    dst[row] = slot;
    if (inverse) src[slot] = row;
    else src[row] = token*sis1 + selected%channels;
}
}
#endif

// the generic path passes 0, which needs no padding since it never groups lanes by token
template <int n> struct mm_ids_pow2 { static constexpr int value = 2*mm_ids_pow2<(n + 1)/2>::value; };
template <>      struct mm_ids_pow2<1> { static constexpr int value = 1; };
template <>      struct mm_ids_pow2<0> { static constexpr int value = 1; };

template <bool increment_nex_prev, bool write_to_store>
static __device__ __forceinline__ void check_experts(
        mm_ids_helper_store * store, int & nex_prev, int & it_compact,
        const int expert, const int it, const int iex, const int expert_found) {
    if (increment_nex_prev) {
        nex_prev += expert_found < expert;
    }

    if (write_to_store) {
        const ggml_cuda_thread_mask_t iex_used = ggml_cuda_ballot(expert_found == expert);
        const ggml_cuda_thread_mask_t mask = (ggml_cuda_thread_mask_t(1) << threadIdx.x) - 1;
        const int it_compact_offset = ggml_cuda_popc(iex_used & mask);

        if (expert_found == expert) {
            store[it_compact + it_compact_offset] = mm_ids_helper_store(it, iex);
        }

        it_compact += ggml_cuda_popc(iex_used);
    }
}

static __device__ __forceinline__ void dump_store(
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst,
        const int n_expert_used, const int nchannels_y, const int sis1, const bool write_inverse,
        const mm_ids_helper_store * __restrict__ store, const int nex_prev, int & n_dumped, const int it_compact) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    for (int itc = threadIdx.x; itc < it_compact; itc += warp_size) {
        const mm_ids_helper_store store_it = store[itc];
        const int it       = store_it.it();
        const int iex_used = store_it.iex_used();
        ids_dst[nex_prev + n_dumped + itc] = it*n_expert_used + iex_used;
        // ids_src1 holds the forward map, or the inverse map (token slot -> compact row) for quant dedup
        if (write_inverse) {
            ids_src1[it*n_expert_used + iex_used] = nex_prev + n_dumped + itc;
        } else {
            ids_src1[nex_prev + n_dumped + itc] = it*sis1 + iex_used % nchannels_y;
        }
    }
    n_dumped += it_compact;
    ggml_cuda_syncwarp(); // the caller refills the store after this
}

constexpr int n_unroll = 4; // Manually unroll this many loop iterations for better performance.

// Helper function for mul_mat_id, converts ids to a more convenient format and zeroes the dst rows of the skipped slots.
// ids_src1 describes how to permute the flattened column indices of src1 in order to get a compact src1 tensor sorted by expert.
// ids_dst describes the same mapping but for the dst tensor.
// tile_spec has (n_tokens*n_expert_used + tile_width - 1) / tile_width + n_experts matrix multiplication tiles in column order,
//   so the tiles of each expert are next to each other. The tiles of the skipped slots (id -1) are empty and come first.
// With tiles_by_col tile_spec instead has n_tokens*n_expert_used elements, element i is the tile that starts at column i or an empty tile.
template <int n_expert_used_template, ggml_type type_dst>
__launch_bounds__(ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mm_ids_helper(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_tokens, const int n_expert_used_var, const int nchannels_y, const uint3 tile_width,
        const int si1, const int sis1, const bool write_inverse, const int ne_store, const bool tiles_by_col,
        ggml_cuda_float_type_t<type_dst> * __restrict__ dst, const int n_experts, const int nrows, const int64_t stride_channel_dst,
        const int64_t stride_col_dst) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int n_expert_used = n_expert_used_template == 0 ? n_expert_used_var : n_expert_used_template;

    // The blocks after the expert blocks zero the dst rows of the skipped slots (id -1), the tokens are dealt out to them in turn.
    if (int(blockIdx.x) > n_experts) {
        const int nblocks = gridDim.x - n_experts - 1;
        for (int it = blockIdx.x - n_experts - 1; it < n_tokens; it += nblocks) {
            for (int iex = 0; iex < n_expert_used; ++iex) {
                if (ids[it*si1 + iex] >= 0) {
                    continue;
                }
                dst_t * dst_row = dst + it*stride_col_dst + iex*stride_channel_dst;
                for (int i = threadIdx.x; i < nrows; i += blockDim.x) {
                    dst_row[i] = ggml_cuda_cast<dst_t>(0.0f);
                }
            }
        }
        return;
    }

    // The expert this CUDA block handles, the block after the last expert takes the skipped slots so that they have valid indices.
    const int expert = int(blockIdx.x) == n_experts ? -1 : int(blockIdx.x);

    extern __shared__ char data_mm_ids_helper[];
    mm_ids_helper_store * store = (mm_ids_helper_store *) data_mm_ids_helper;

    int nex_prev   = 0; // Number of columns for experts with a lower index.
    int n_dumped   = 0; // Number of data values that have been dumped to output buffers.
    int it_compact = 0; // Running index for the compact slice of this expert.

    // Step 1:   Iterate over n_tokens, increment nex_prev to determine the output indices, fill up store.
    // Step 1.5: If the store does not have enough space to hold all values, iterate over the rest of the tokens just to increment nex_prev.
    // Step 2:   Dump the stored values using nex_prev to get the correct output indices.
    // Step 3:   If we were not able to process all values, resume at the index up to which we were able to dump the output and re-do.

    if constexpr (n_expert_used_template == 0) {
        // Generic implementation:
        int it = 0;
        for (; it < n_tokens && it_compact + max(warp_size, n_expert_used) <= ne_store; ++it) {
            for (int iex0 = 0; iex0 < n_expert_used; iex0 += warp_size) {
                const int iex = iex0 + threadIdx.x;
                const int expert_found = iex < n_expert_used ? ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = true;
                constexpr bool write_to_store     = true;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }
        int it_dumped = it;
        for (; it < n_tokens; ++it) {
            for (int iex0 = 0; iex0 < n_expert_used; iex0 += warp_size) {
                const int iex = iex0 + threadIdx.x;
                const int expert_found = iex < n_expert_used ? ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = true;
                constexpr bool write_to_store     = false;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }

        nex_prev = warp_reduce_sum<warp_size>(nex_prev);
        ggml_cuda_syncwarp();
        dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        it_compact = 0;

        for (int it = it_dumped; it < n_tokens; ++it) {
            for (int iex0 = 0; iex0 < n_expert_used; iex0 += warp_size) {
                const int iex = iex0 + threadIdx.x;
                const int expert_found = iex < n_expert_used ? ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = false;
                constexpr bool write_to_store     = true;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
                if (it_compact + max(warp_size, n_expert_used) >= ne_store) {
                    ggml_cuda_syncwarp();
                    dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
                    it_compact = 0;
                }
            }
        }
        if (it_compact > 0) {
            ggml_cuda_syncwarp();
            dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        }
    } else {
        // Implementation optimized for specific numbers of experts used:
        // a warp holds a whole number of token slots, so the slot count is padded to a power of 2
        constexpr int neu_padded = mm_ids_pow2<n_expert_used_template>::value;
        static_assert(neu_padded <= warp_size && warp_size % neu_padded == 0, "bad n_expert_used");
        const int iex = threadIdx.x % neu_padded; // The index at which the expert is used, if any.

        int it0 = 0;
        for (; it0 < n_tokens && it_compact + n_unroll*warp_size <= ne_store; it0 += n_unroll*warp_size/neu_padded) {
#pragma unroll
            for (int it1 = 0; it1 < n_unroll*warp_size/neu_padded; it1 += warp_size/neu_padded) {
                const int it = it0 + it1 + threadIdx.x / neu_padded;
                const int expert_found = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                    ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = true;
                constexpr bool write_to_store     = true;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }
        int it0_dumped = it0;
        for (; it0 < n_tokens; it0 += n_unroll*warp_size/neu_padded) {
#pragma unroll
            for (int it1 = 0; it1 < n_unroll*warp_size/neu_padded; it1 += warp_size/neu_padded) {
                const int it = it0 + it1 + threadIdx.x / neu_padded;
                const int expert_found = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                    ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = true;
                constexpr bool write_to_store     = false;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }

        nex_prev = warp_reduce_sum<warp_size>(nex_prev);
        ggml_cuda_syncwarp();
        dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        it_compact = 0;

        for (it0 = it0_dumped; it0 < n_tokens; it0 += n_unroll*warp_size/neu_padded) {
#pragma unroll
            for (int it1 = 0; it1 < n_unroll*warp_size/neu_padded; it1 += warp_size/neu_padded) {
                const int it = it0 + it1 + threadIdx.x / neu_padded;
                const int expert_found = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                    ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = false;
                constexpr bool write_to_store     = true;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
                if (it_compact + warp_size >= ne_store) {
                    ggml_cuda_syncwarp();
                    dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
                    it_compact = 0;
                }
            }
        }
        if (it_compact > 0) {
            ggml_cuda_syncwarp();
            dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        }
    }

    if (tiles_by_col) {
        // Every tile_width-th column of an expert starts a tile, counted from its first column. The other columns and the skipped slots get empty tiles.
        for (int i = threadIdx.x; i < n_dumped; i += warp_size) {
            const int col      = nex_prev + i;
            const int col_high = expert >= 0 && fastmodulo(i, tile_width) == 0 ? min(col + int(tile_width.z), nex_prev + n_dumped) : col;
            tile_spec[col] = {expert, col, col_high, /*padding =*/ 0};
        }
        return;
    }

    if (threadIdx.x != 0) {
        return;
    }

    write_tile_spec(tile_spec, expert, nex_prev, n_dumped, tile_width);
}

template <int n_expert_used_template, ggml_type type_dst>
static void launch_mm_ids_helper(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts, const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse,
        ggml_cuda_float_type_t<type_dst> * __restrict__ dst, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst,
        cudaStream_t stream) {
    GGML_ASSERT(n_tokens          < (1 << 22) && "too few bits in mm_ids_helper_store");
    GGML_ASSERT(n_expert_used_var < (1 << 10) && "too few bits in mm_ids_helper_store");

    const int id = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[id].warp_size;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
    CUDA_SET_SHARED_MEMORY_LIMIT((mm_ids_helper<n_expert_used_template, type_dst>), smpbo);

    const uint3 tile_width_fd = init_fastdiv_values(tile_width);

    // at most one zeroing block per SM, beyond that a block takes several tokens
    const int nblocks_zero = std::min(n_tokens, ggml_cuda_info().devices[id].nsm);
    const dim3 num_blocks(n_experts + 1 + nblocks_zero, 1, 1);
    const dim3 block_size(warp_size, 1, 1);
    const size_t ne_shared_pad = n_expert_used_template == 0 ? std::max(n_expert_used_var, warp_size) : n_unroll*warp_size;
    const size_t nbytes_store_core = std::min(smpbo - ne_shared_pad * sizeof(mm_ids_helper_store), n_tokens * sizeof(mm_ids_helper_store));
    const size_t nbytes_shared = nbytes_store_core + ne_shared_pad * sizeof(mm_ids_helper_store);
    const size_t ne_store = nbytes_shared / sizeof(mm_ids_helper_store);
    const bool tiles_by_col = ggml_cuda_mm_ids_tiles_by_col(n_experts, int64_t(n_tokens)*n_expert_used_var, tile_width);
    mm_ids_helper<n_expert_used_template, type_dst><<<num_blocks, block_size, nbytes_shared, stream>>>
        (ids, ids_src1, ids_dst, tile_spec, n_tokens, n_expert_used_var, nchannels_y, tile_width_fd, si1, sis1, write_inverse, ne_store, tiles_by_col,
         dst, n_experts, nrows, stride_channel_dst, stride_col_dst);
}

template <ggml_type type_dst>
static void launch_mm_ids_helper_switch_n_expert_used(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse,
        ggml_cuda_float_type_t<type_dst> * __restrict__ dst, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst,
        cudaStream_t stream) {
    switch (n_expert_used) {
        case  1:
            launch_mm_ids_helper< 1, type_dst>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case  2:
            launch_mm_ids_helper< 2, type_dst>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case  4:
            launch_mm_ids_helper< 4, type_dst>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case  6:
            launch_mm_ids_helper< 6, type_dst>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case  8:
            launch_mm_ids_helper< 8, type_dst>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case 10:
            launch_mm_ids_helper<10, type_dst>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case 16:
            launch_mm_ids_helper<16, type_dst>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case 32:
            launch_mm_ids_helper<32, type_dst>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        default:
            launch_mm_ids_helper< 0, type_dst>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
    }
}

void ggml_cuda_launch_mm_ids_helper(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse,
        void * __restrict__ dst, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst, const ggml_type type_dst,
        cudaStream_t stream) {
    switch (type_dst) {
        case GGML_TYPE_F32:
            launch_mm_ids_helper_switch_n_expert_used<GGML_TYPE_F32>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                (float *) dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case GGML_TYPE_BF16:
            launch_mm_ids_helper_switch_n_expert_used<GGML_TYPE_BF16>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                (nv_bfloat16 *) dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

#if defined(GGML_USE_HIP) && defined(__linux__)
void ggml_cuda_group_mmq_ids(ggml_backend_cuda_context & ctx, const int * ids, int * src, int * dst,
                             ggml_cuda_mm_id_tile_spec * spec, int * bounds, int width, int experts,
                             int tokens, int channels, int si1, int sis1, bool inverse, cudaStream_t stream) {
    if (tokens <= 1024) {
        const int wave = ggml_cuda_info().devices[ctx.device].warp_size;
        mm_ids_helper_4warp<<<experts, 4*wave, tokens*sizeof(mm_ids_helper_store), stream>>>(
            ids, src, dst, bounds, spec, init_fastdiv_values(width), tokens, channels, si1, sis1, inverse);
    } else {
        const int tiles = (tokens + 31) / 32;
        ggml_cuda_pool_alloc<int> scratch(ctx.pool(), tokens * 8 + tiles * 256);
        int * ranks = scratch.get();
        int * hist = ranks + tokens * 8;
        top8_tile_histogram<<<tiles, 256, 0, stream>>>(ids, ranks, hist, tokens, si1);
        top8_offsets<<<1, 256, 0, stream>>>(hist, bounds, tiles, tokens * 8, spec, init_fastdiv_values(width));
        top8_scatter<<<tiles, 256, 0, stream>>>(ids, ranks, hist, src, dst, tokens, channels, si1, sis1, inverse);
    }
}
#endif

bool ggml_cuda_parity_ids_enabled() { return baiinf_parity_ids; }
