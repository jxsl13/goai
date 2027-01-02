// Specialization values are supplied by the NVRTC launcher. A block shares
// one K/V tile between the query heads in its GQA group.
__device__ __forceinline__ float paged_half_to_float(unsigned short x) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(x));
    return out;
}

template <bool Half>
struct PagedIO;

template <>
struct PagedIO<false> {
    using Element = float;
    __device__ static float load(Element x) { return x; }
    __device__ static Element store(float x) { return x; }
};

template <>
struct PagedIO<true> {
    using Element = unsigned short;
    __device__ static float load(Element x) { return paged_half_to_float(x); }
    __device__ static Element store(float x) {
        Element out;
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(x));
        return out;
    }
};

enum { FloatKV, HalfKV, Int8KV };

template <int Format>
struct PagedCache;

template <>
struct PagedCache<FloatKV> {
    using Element = float;
    enum { Pack = 4, Padding = 1 };
    __device__ static float load(Element x) { return x; }
    __device__ static void stage(Element* dst, const Element* src) {
        float4 v = *reinterpret_cast<const float4*>(src);
        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
    }
};

template <>
struct PagedCache<HalfKV> {
    using Element = unsigned short;
    enum { Pack = 4, Padding = 2 };
    __device__ static float load(Element x) { return paged_half_to_float(x); }
    __device__ static void stage(Element* dst, const Element* src) {
        uint2 v = *reinterpret_cast<const uint2*>(src);
        dst[0] = static_cast<Element>(v.x);
        dst[1] = static_cast<Element>(v.x >> 16);
        dst[2] = static_cast<Element>(v.y);
        dst[3] = static_cast<Element>(v.y >> 16);
    }
};

template <>
struct PagedCache<Int8KV> {
    using Element = signed char;
    enum { Pack = 16, Padding = 4 };
    __device__ static float load(Element x) { return static_cast<float>(x); }
    __device__ static void stage(Element* dst, const Element* src) {
        uint4 v = *reinterpret_cast<const uint4*>(src);
        unsigned* packed = reinterpret_cast<unsigned*>(dst);
        packed[0] = v.x; packed[1] = v.y; packed[2] = v.z; packed[3] = v.w;
    }
};

template <int Width, int Format, bool HalfIO>
__device__ __forceinline__ void decode_wide(const void* query, const void* poolK, const void* poolV,
    const float* scaleK, const float* scaleV, const int* tables, const int* lengths, void* output,
    int qHeads, int kvHeads, int blockSize, int maxBlocks, float scale) {
    using IO = PagedIO<HalfIO>;
    using Cache = PagedCache<Format>;
    using Element = typename Cache::Element;
    using Query = typename IO::Element;

    constexpr int Tile = Format != Int8KV && Width > 128 ? 16 : 32;
    constexpr int Pitch = Width + Cache::Padding;
    constexpr int Pack = Cache::Pack;
    constexpr int Items = (Width + 31) / 32;
    const int kv = blockIdx.x, seq = blockIdx.y, group = qHeads / kvHeads;
    const int thread = threadIdx.x, lane = thread & 31, warp = thread >> 5;
    const int length = lengths[seq];
    const int* table = tables + (size_t)seq * maxBlocks;
    const Query* q = static_cast<const Query*>(query) + ((size_t)seq*qHeads + kv*group)*Width;
    const Element* keys = static_cast<const Element*>(poolK);
    const Element* values = static_cast<const Element*>(poolV);

    extern __shared__ float shared[];
    float* stagedQ = shared;
    Element* stagedK = reinterpret_cast<Element*>(stagedQ + group*Width);
    Element* stagedV = stagedK + Tile*Pitch;
    float* stagedKS = Format == Int8KV ? reinterpret_cast<float*>(stagedV + Tile*Pitch) : nullptr;
    float* stagedVS = Format == Int8KV ? stagedKS + Tile : nullptr;
    for (int i = thread; i < group*Width; i += blockDim.x)
        stagedQ[i] = IO::load(q[i]);

    const float minusInfinity = __int_as_float(0xff800000);
    float largest = minusInfinity, mass = 0.f;
    float sums[Items] = {};
    for (int base = 0; base < length; base += Tile) {
        const int rows = length - base < Tile ? length - base : Tile;
        __syncthreads();
        for (int i = thread*Pack; i < rows*Width; i += blockDim.x*Pack) {
            const int row = i / Width, col = i % Width, pos = base + row;
            const size_t physical = (size_t)table[pos / blockSize]*blockSize + pos % blockSize;
            const size_t src = (physical*kvHeads + kv)*Width + col;
            Cache::stage(stagedK + row*Pitch + col, keys + src);
            Cache::stage(stagedV + row*Pitch + col, values + src);
            if (Format == Int8KV && col == 0) {
                stagedKS[row] = scaleK[physical*kvHeads + kv];
                stagedVS[row] = scaleV[physical*kvHeads + kv];
            }
        }
        __syncthreads();

        if (warp < group) {
            float score = minusInfinity;
            if (lane < rows) {
                float dot = 0.f;
                const Element* k = stagedK + lane*Pitch;
                const float* queryHead = stagedQ + warp*Width;
                #pragma unroll 8
                for (int col = 0; col < Width; ++col)
                    dot += queryHead[col]*Cache::load(k[col]);
                score = (Format == Int8KV ? dot*stagedKS[lane] : dot)*scale;
            }
            float maximum = score;
            for (int offset = 16; offset > 0; offset >>= 1) {
                float other = __shfl_down_sync(0xffffffffu, maximum, offset);
                if (other > maximum) maximum = other;
            }
            maximum = __shfl_sync(0xffffffffu, maximum, 0);
            float next = largest > maximum ? largest : maximum;
            float correction = __expf(largest-next);
            float weight = lane < rows ? __expf(score-next) : 0.f;
            float total = weight;
            for (int offset = 16; offset > 0; offset >>= 1)
                total += __shfl_down_sync(0xffffffffu, total, offset);
            total = __shfl_sync(0xffffffffu, total, 0);
            mass = mass*correction + total;
            largest = next;
            #pragma unroll
            for (int i = 0; i < Items; ++i) sums[i] *= correction;
            for (int row = 0; row < rows; ++row) {
                float valueWeight = __shfl_sync(0xffffffffu, weight, row);
                if (Format == Int8KV) valueWeight *= stagedVS[row];
                const Element* value = stagedV + row*Pitch;
                #pragma unroll
                for (int i = 0; i < Items; ++i) {
                    const int col = lane + 32*i;
                    if (col < Width) sums[i] += valueWeight*Cache::load(value[col]);
                }
            }
        }
    }
    if (warp < group) {
        Query* dst = static_cast<Query*>(output) + ((size_t)seq*qHeads + kv*group + warp)*Width;
        float inverse = mass > 0.f ? 1.f/mass : 0.f;
        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            const int col = lane + 32*i;
            if (col < Width) dst[col] = IO::store(sums[i]*inverse);
        }
    }
}

extern "C" __global__ void paged_decode_wide(const void* query, const void* keys, const void* values,
    const float* scaleK, const float* scaleV, const int* tables, const int* lengths, void* output,
    int qHeads, int kvHeads, int blockSize, int maxBlocks, float scale) {
    decode_wide<GOAI_HEAD_DIM, GOAI_CACHE_FORMAT, GOAI_HALF_IO>(query, keys, values,
        scaleK, scaleV, tables, lengths, output, qHeads, kvHeads, blockSize, maxBlocks, scale);
}
