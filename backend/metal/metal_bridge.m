//go:build darwin && cgo

// Objective-C side of the metal backend (§T20). ARC-compiled (see cgo CFLAGS).
// One shared device+queue; shared-storage buffers come from a process-wide
// size-classed pool (§T336, Apple Silicon UMA makes them host-visible;
// newBufferWithBytesNoCopy zero-copy is a later opt).
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <os/lock.h>
#include <stdatomic.h>
#include <limits.h>
#include <math.h>
#include <sys/sysctl.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif


// gCoopMaxM is the largest batch that takes the SIMD-group-cooperative quantized kernels. It was
// effectively 1 (the gate read `M == 1`), on the reasoning that these kernels dispatch one
// simdgroup per output row so a batch has nothing for the extra rows to do. Measured, that is
// wrong: the dispatch already carries M in its grid, and cooperative beats expand-then-GEMM up to
// M=64 on TinyLlama-1.1B Q4_K_M prefill —
//
//	  M=2  1.12x   M=4  1.50x   M=8  1.41x   M=16 1.40x
//	  M=24 1.36x   M=32 1.37x   M=48 1.29x   M=64 1.29x
//	  M=128 1.00x  M=256 0.99x   <- crossover
//
// The reason is traffic: cooperative reads the QUANTIZED weight (0.626 GiB here) while
// expand-then-GEMM reads its f16 expansion (2.228 GiB, 3.56x), and small batches are
// bandwidth-bound. Above ~128 the GEMM turns compute-bound and the expansion amortizes, which is
// where the two cross.
static int gCoopMaxM = 64;
void mtl_set_coop_max_m(int m) { gCoopMaxM = m; }
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <pthread.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h> // mincore (zero-copy operand wrapping)
#include <unistd.h>   // getpagesize

#include "metal_bridge.h"

static id<MTLDevice> gDevice = nil;
static id<MTLCommandQueue> gQueue = nil;

static int ensure_init(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev != nil && MPSSupportsMTLDevice(dev)) {
            gDevice = dev;
            gQueue = [dev newCommandQueue];
        }
    });
    return (gDevice != nil && gQueue != nil) ? 0 : -1;
}

int mtl_available(void) { return ensure_init() == 0 ? 1 : 0; }

char* mtl_copy_device_name(void) {
    if (ensure_init() != 0) return NULL;
    const char* name = gDevice.name.UTF8String;
    return name != NULL ? strdup(name) : NULL;
}

int mtl_available_memory(unsigned long long* bytes) {
    if (ensure_init() != 0) return 0;
    uint64_t limit = (uint64_t)gDevice.recommendedMaxWorkingSetSize;
    if (limit == 0) return 0;
    uint64_t used = (uint64_t)gDevice.currentAllocatedSize;
    *bytes = limit > used ? (unsigned long long)(limit - used) : 0;
    return 1;
}

// Tagged recorder wrappers leave the default recorder as the exact retained raw MTLCommandBuffer
// fast path. NSObject allocations are at least four-byte aligned.
@interface GOAIMetalProfilingRecorder : NSObject {
@public
    NSUInteger _inlineValidEventIndex;
    mtl_recorder_profile_event_snapshot _inlineEventSnapshot;
}
@property(nonatomic, strong) id<MTLCommandBuffer> commandBuffer;
@property(nonatomic, strong) id<MTLCounterSampleBuffer> sampleBuffer;
@property(nonatomic, strong) NSMutableArray<NSString*>* labels;
@property(nonatomic, strong) NSData* resolvedData;
@property(nonatomic, strong) NSData* validEventIndices;
@property(nonatomic) NSUInteger validEventCount;
@property(nonatomic, strong) NSData* eventSnapshot;
@property(nonatomic) NSUInteger maxEvents;
@property(nonatomic) NSUInteger nextEvent;
@property(nonatomic) NSUInteger omittedMPS;
@property(nonatomic) NSUInteger omittedOverflow;
@property(nonatomic) NSUInteger omittedUnsupported;
@property(nonatomic) uint64_t cpuTimestampStart;
@property(nonatomic) uint64_t gpuTimestampStart;
@property(nonatomic) uint64_t cpuTimestampSpan;
@property(nonatomic) uint64_t gpuTimestampSpan;
@property(nonatomic) BOOL completed;
@property(nonatomic) BOOL resolved;
@property(nonatomic) BOOL eventSnapshotReady;
@end

@implementation GOAIMetalProfilingRecorder
@end

@interface GOAIMetalConcurrentRecorder : NSObject
@property(nonatomic, strong) id<MTLCommandBuffer> commandBuffer;
@property(nonatomic, strong) id<MTLComputeCommandEncoder> computeEncoder;
@end

@implementation GOAIMetalConcurrentRecorder
@end

static const uintptr_t kProfilingRecorderTag = 1;
static const uintptr_t kConcurrentRecorderTag = 2;
static const uintptr_t kRecorderTagMask = 3;

static inline __attribute__((always_inline)) BOOL recorder_is_profiled(void* rec) {
    return rec != NULL && (((uintptr_t)rec & kProfilingRecorderTag) != 0);
}

static inline __attribute__((always_inline)) GOAIMetalProfilingRecorder* recorder_profile(void* rec) {
    uintptr_t raw = (uintptr_t)rec & ~kRecorderTagMask;
    return (__bridge GOAIMetalProfilingRecorder*)((void*)raw);
}

static inline __attribute__((always_inline)) BOOL recorder_is_concurrent(void* rec) {
    return rec != NULL && (((uintptr_t)rec & kConcurrentRecorderTag) != 0);
}

static inline __attribute__((always_inline)) GOAIMetalConcurrentRecorder* recorder_concurrent(void* rec) {
    uintptr_t raw = (uintptr_t)rec & ~kRecorderTagMask;
    return (__bridge GOAIMetalConcurrentRecorder*)((void*)raw);
}

static inline __attribute__((always_inline)) id<MTLCommandBuffer> recorder_command_buffer(void* rec) {
    if (__builtin_expect((((uintptr_t)rec & kRecorderTagMask) == 0), 1)) {
        return (__bridge id<MTLCommandBuffer>)rec;
    }
    if (recorder_is_concurrent(rec)) return recorder_concurrent(rec).commandBuffer;
    return recorder_profile(rec).commandBuffer;
}

static id<MTLCounterSet> timestamp_counter_set(void) {
    for (id<MTLCounterSet> set in gDevice.counterSets) {
        if ([set.name isEqualToString:MTLCommonCounterSetTimestamp]) return set;
    }
    return nil;
}

// Support codes distinguish absence of a GPU/queue (-1), stage-boundary sampling (-2), and a
// timestamp counter set (-3). Tick-to-nanosecond calibration is captured per recorder with the
// CPU/GPU clock-pair procedure Apple specifies for MTLCounterResultTimestamp.
int mtl_recorder_profile_support(void) {
    if (ensure_init() != 0) return -1;
    if (![gDevice supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) return -2;
    if (timestamp_counter_set() == nil) return -3;
    return 0;
}

static id<MTLComputeCommandEncoder>
recorder_profiled_compute_encoder(GOAIMetalProfilingRecorder* p, NSString* label) {
    id<MTLCommandBuffer> cmd = p.commandBuffer;
    if (p.nextEvent >= p.maxEvents) {
        p.omittedOverflow++;
        return [cmd computeCommandEncoder];
    }
    NSUInteger sample = p.nextEvent * 2;
    MTLComputePassDescriptor* pass = [MTLComputePassDescriptor computePassDescriptor];
    MTLComputePassSampleBufferAttachmentDescriptor* attachment = pass.sampleBufferAttachments[0];
    attachment.sampleBuffer = p.sampleBuffer;
    attachment.startOfEncoderSampleIndex = sample;
    attachment.endOfEncoderSampleIndex = sample + 1;
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDescriptor:pass];
    if (enc == nil) {
        p.omittedUnsupported++;
        return [cmd computeCommandEncoder];
    }
    [p.labels addObject:label];
    p.nextEvent++;
    return enc;
}

static inline __attribute__((always_inline)) id<MTLComputeCommandEncoder>
recorder_compute_encoder(void* rec, NSString* label) {
    if (__builtin_expect((((uintptr_t)rec & kRecorderTagMask) == 0), 1)) {
        return [(__bridge id<MTLCommandBuffer>)rec computeCommandEncoder];
    }
    if (recorder_is_concurrent(rec)) {
        GOAIMetalConcurrentRecorder* c = recorder_concurrent(rec);
        if (c.computeEncoder == nil) {
            c.computeEncoder = [c.commandBuffer computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        }
        return c.computeEncoder;
    }
    return recorder_profiled_compute_encoder(recorder_profile(rec), label);
}

static inline __attribute__((always_inline)) void
recorder_end_compute_encoder(void* rec, id<MTLComputeCommandEncoder> enc) {
    if (!recorder_is_concurrent(rec)) [enc endEncoding];
}

static inline __attribute__((always_inline)) void recorder_end_active_compute_encoder(void* rec) {
    if (!recorder_is_concurrent(rec)) return;
    GOAIMetalConcurrentRecorder* c = recorder_concurrent(rec);
    if (c.computeEncoder != nil) {
        [c.computeEncoder endEncoding];
        c.computeEncoder = nil;
    }
}

static inline __attribute__((always_inline)) void recorder_memory_barrier(void* rec) {
    if (!recorder_is_concurrent(rec)) return;
    id<MTLComputeCommandEncoder> enc = recorder_concurrent(rec).computeEncoder;
    if (enc != nil) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static inline __attribute__((always_inline)) id<MTLComputeCommandEncoder>
recorder_unary_encoder(void* rec, int op) {
    if (__builtin_expect((((uintptr_t)rec & kRecorderTagMask) == 0), 1)) {
        return [(__bridge id<MTLCommandBuffer>)rec computeCommandEncoder];
    }
    NSString* label = @"unary.unknown";
    switch (op) {
        case 0: label = @"unary.neg"; break;
        case 1: label = @"unary.exp"; break;
        case 2: label = @"unary.log"; break;
        case 3: label = @"unary.tanh"; break;
        case 4: label = @"unary.relu"; break;
        case 5: label = @"unary.sigmoid"; break;
        case 6: label = @"unary.silu"; break;
        case 7: label = @"unary.sqrt"; break;
        case 8: label = @"unary.abs"; break;
        case 9: label = @"unary.gelu"; break;
    }
    return recorder_compute_encoder(rec, label);
}

static inline __attribute__((always_inline)) id<MTLComputeCommandEncoder>
recorder_binary_encoder(void* rec, int op) {
    if (__builtin_expect((((uintptr_t)rec & kRecorderTagMask) == 0), 1)) {
        return [(__bridge id<MTLCommandBuffer>)rec computeCommandEncoder];
    }
    NSString* label = @"binary.unknown";
    switch (op) {
        case 0: label = @"binary.add"; break;
        case 1: label = @"binary.sub"; break;
        case 2: label = @"binary.mul"; break;
        case 3: label = @"binary.div"; break;
        case 4: label = @"binary.max"; break;
        case 5: label = @"binary.min"; break;
        case 6: label = @"binary.swiglu"; break;
    }
    return recorder_compute_encoder(rec, label);
}

static inline __attribute__((always_inline)) id<MTLBlitCommandEncoder>
recorder_blit_encoder(void* rec, NSString* label) {
    recorder_end_active_compute_encoder(rec);
    if (__builtin_expect(!recorder_is_profiled(rec), 1)) {
        return [recorder_command_buffer(rec) blitCommandEncoder];
    }
    GOAIMetalProfilingRecorder* p = recorder_profile(rec);
    id<MTLCommandBuffer> cmd = p.commandBuffer;
    if (p.nextEvent >= p.maxEvents) {
        p.omittedOverflow++;
        return [cmd blitCommandEncoder];
    }
    NSUInteger sample = p.nextEvent * 2;
    MTLBlitPassDescriptor* pass = [MTLBlitPassDescriptor blitPassDescriptor];
    MTLBlitPassSampleBufferAttachmentDescriptor* attachment = pass.sampleBufferAttachments[0];
    attachment.sampleBuffer = p.sampleBuffer;
    attachment.startOfEncoderSampleIndex = sample;
    attachment.endOfEncoderSampleIndex = sample + 1;
    id<MTLBlitCommandEncoder> enc = [cmd blitCommandEncoderWithDescriptor:pass];
    if (enc == nil) {
        p.omittedUnsupported++;
        return [cmd blitCommandEncoder];
    }
    [p.labels addObject:label];
    p.nextEvent++;
    return enc;
}

static void recorder_note_mps_omission(void* rec) {
    if (recorder_is_profiled(rec)) recorder_profile(rec).omittedMPS++;
}

static void recorder_complete_profile(void* rec, BOOL completed) {
    if (!recorder_is_profiled(rec)) return;
    GOAIMetalProfilingRecorder* p = recorder_profile(rec);
    p.completed = completed;
    if (!completed) return;
    MTLTimestamp cpuEnd = 0;
    MTLTimestamp gpuEnd = 0;
    [gDevice sampleTimestamps:&cpuEnd gpuTimestamp:&gpuEnd];
    if ((uint64_t)cpuEnd > p.cpuTimestampStart && (uint64_t)gpuEnd > p.gpuTimestampStart) {
        p.cpuTimestampSpan = (uint64_t)cpuEnd - p.cpuTimestampStart;
        p.gpuTimestampSpan = (uint64_t)gpuEnd - p.gpuTimestampStart;
    }
}

static int recorder_resolve_profile(GOAIMetalProfilingRecorder* p) {
    if (!p.completed) return -9;
    if (p.resolved) return 0;
    if (p.cpuTimestampSpan == 0 || p.gpuTimestampSpan == 0) return -10;
    p.resolved = YES;
    if (p.nextEvent == 0) {
        p.resolvedData = [NSData data];
        p.validEventCount = 0;
        return 0;
    }
    NSData* data = [p.sampleBuffer resolveCounterRange:NSMakeRange(0, p.nextEvent * 2)];
    if (data == nil || data.length < p.nextEvent * 2 * sizeof(MTLCounterResultTimestamp)) {
        p.omittedUnsupported += p.nextEvent;
        p.resolvedData = [NSData data];
        p.validEventCount = 0;
        return 0;
    }
    const MTLCounterResultTimestamp* samples = data.bytes;
    NSMutableData* valid = p.nextEvent > 1 ? [[NSMutableData alloc]
        initWithLength:p.nextEvent * sizeof(NSUInteger)] : nil;
    NSUInteger* indices = p.nextEvent == 1 ? &p->_inlineValidEventIndex : valid.mutableBytes;
    NSUInteger validCount = 0;
    for (NSUInteger i = 0; i < p.nextEvent; i++) {
        uint64_t start = samples[2*i].timestamp;
        uint64_t end = samples[2*i+1].timestamp;
        if (start == MTLCounterErrorValue || end == MTLCounterErrorValue || end < start) {
            p.omittedUnsupported++;
        } else {
            indices[validCount++] = i;
        }
    }
    if (validCount <= 1) {
        if (validCount == 1 && valid != nil) p->_inlineValidEventIndex = indices[0];
        valid = nil;
    } else {
        valid.length = validCount * sizeof(NSUInteger);
    }
    p.resolvedData = data;
    p.validEventIndices = valid;
    p.validEventCount = validCount;
    return 0;
}

static inline __attribute__((always_inline)) NSUInteger recorder_profile_event_count(
    GOAIMetalProfilingRecorder* p) {
    return p.validEventCount;
}

static inline __attribute__((always_inline)) const NSUInteger* recorder_profile_event_indices(
    GOAIMetalProfilingRecorder* p) {
    return p.validEventCount <= 1 ? &p->_inlineValidEventIndex : p.validEventIndices.bytes;
}

// ---- process-wide buffer pool (§T336, twin of the Vulkan pool §T335) --------
// Every op previously created (and ARC-released) a fresh MTLBuffer per operand
// per call — a device allocation each time. Buffers are now pooled: capacities
// round up to a power of two and are reused best-fit across calls (training/
// inference loops repeat the same shapes, so the pool converges after the first
// step). Pooled reuse is safe with stale contents because no kernel relies on
// newBufferWithLength's zero-fill: atomic accumulators are either uploaded
// pre-zeroed via pool_in or explicitly memset before dispatch, and every other
// output element is written before the memcpy back (MPS matmul runs beta:0.0).
// gLock serializes ops (OP_BEGIN below); the __attribute__((cleanup)) guard
// releases the call's pooled buffers and unlocks on EVERY function exit path.
static pthread_mutex_t gLock = PTHREAD_MUTEX_INITIALIZER;

#define MTL_POOL_MAX 128
static id<MTLBuffer> gPool[MTL_POOL_MAX];
static int    gPoolUsed[MTL_POOL_MAX];
static int    gNPool = 0;
static size_t gPoolBytes = 0;
// Beyond this the pool stops growing and oversize requests fall back to a
// transient per-call buffer (old behavior) — bounds device memory held idle.
static const size_t kPoolByteCap = (size_t)512 << 20;

static size_t pool_round(size_t n) {
    size_t c = 256;
    while (c < n) c <<= 1;
    return c;
}

// pool_buf hands out an idle pooled buffer with length >= len (best fit),
// growing the pool on miss; beyond the table/byte cap it falls back to a
// transient buffer that ARC releases at the op's autoreleasepool exit.
static id<MTLBuffer> pool_buf(size_t len) {
    int best = -1;
    for (int i = 0; i < gNPool; ++i) {
        if (gPoolUsed[i] || gPool[i].length < len) continue;
        if (best < 0 || gPool[i].length < gPool[best].length) best = i;
    }
    if (best >= 0) {
        gPoolUsed[best] = 1;
        return gPool[best];
    }
    size_t cap = pool_round(len);
    if (gNPool < MTL_POOL_MAX && gPoolBytes + cap <= kPoolByteCap) {
        id<MTLBuffer> b = [gDevice newBufferWithLength:cap options:MTLResourceStorageModeShared];
        if (b == nil) return nil;
        gPool[gNPool] = b;
        gPoolUsed[gNPool] = 1;
        gNPool++;
        gPoolBytes += cap;
        return b;
    }
    return [gDevice newBufferWithLength:len options:MTLResourceStorageModeShared];
}

// pool_in is pool_buf plus the host→buffer upload copy (replaces newBufferWithBytes).
// NOTE (perf grind 2026-07-15, banked negative): a GCD-parallel chunked memcpy here
// measured only 1.05-1.45× on the 4-12MB copies (dispatch/wake overhead + poor
// fan-out) — no op-level win (matmul unchanged within noise), reverted; the real
// large-operand lever is the zero-copy wrap (wrap_nocopy below).
static id<MTLBuffer> pool_in(const void* src, size_t len) {
    id<MTLBuffer> b = pool_buf(len);
    if (b != nil) memcpy(b.contents, src, len);
    return b;
}

static void op_end(char* unused) {
    (void)unused;
    for (int i = 0; i < gNPool; ++i) gPoolUsed[i] = 0;
    pthread_mutex_unlock(&gLock);
}

// OP_BEGIN serializes the op and arms the scope guard: on ANY exit (early error
// return or success) the call's pooled buffers become reusable and gLock drops.
// The op is synchronous (waitUntilCompleted before returning), so nothing in
// flight references pool buffers once the guard runs.
#define OP_BEGIN \
    pthread_mutex_lock(&gLock); \
    __attribute__((cleanup(op_end))) char _opGuard = 0; \
    (void)_opGuard

// Q8_0 quantized matmul: one thread per output (mi,ni) streams the ni-th weight row's
// K/32 blocks, dequantizing each in-kernel (f16 scale · int8) — no materialized f32 weight.
// The f16 scale is reassembled from two little-endian bytes and bitcast to half, so the read
// is alignment-safe regardless of the 34-byte block stride.
// RMSNorm over the last axis (§R29): y = x/√(mean(x²)+eps)·γ, no mean-sub, no bias.
// COOPERATIVE (§T345): ONE threadgroup of 256 threads per row. The lanes stride the
// row with coalesced loads (lane t reads t, t+256, … — consecutive lanes hit
// consecutive addresses, unlike the old one-thread-per-row kernel whose neighbours
// were `dim` floats apart), accumulate a partial mean-of-squares, then a tree
// reduction in threadgroup memory combines them; all lanes re-read the total and
// write their strided output slice (coalesced). Reduction order differs from the
// f64 reference → §V11 dim-scaled f32 tolerance (unchanged). P = {rows, dim}, E = {eps}.
static NSString* const kRMSNormSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "inline void rmsnorm_row(device const float* X, device const float* G, device float* O,\n"
     "                        int base, int dim, float eps, uint lane, uint tgsize, threadgroup float* red) {\n"
     "  float part=0.0f;\n"
     "  for (int j=(int)lane;j<dim;j+=(int)tgsize){ float v=X[base+j]; part+=v*v; }\n"
     "  // The tree reduction this replaces ran a threadgroup_barrier on EVERY level — eight of them\n"
     "  // for a 256-thread group. At decode (one row, 2048 wide) that barrier latency was the whole\n"
     "  // kernel: 14.96us to move 8 KB, ~0.5 GB/s. simd_sum reduces inside a simdgroup with no\n"
     "  // barrier at all, leaving ONE barrier to publish the per-simdgroup partials; every thread\n"
     "  // then sums those few values itself, which is cheaper than a second barrier to broadcast.\n"
     "  part = simd_sum(part);\n"
     "  uint nsg = (tgsize + 31u) / 32u;\n"
     "  if ((lane & 31u) == 0u) red[lane >> 5] = part;\n"
     "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  float tot = 0.0f;\n"
     "  for (uint i = 0u; i < nsg; i++) tot += red[i];\n"
     "  float inv=rsqrt(tot/float(dim)+eps);\n"
     "  for (int j=(int)lane;j<dim;j+=(int)tgsize){ O[base+j]=X[base+j]*inv*G[j]; }\n"
     "}\n"
     "kernel void rmsnorm(device const float* X [[buffer(0)]], device const float* G [[buffer(1)]],\n"
     "                    device float* O [[buffer(2)]], constant int* P [[buffer(3)]],\n"
     "                    constant float* E [[buffer(4)]], uint row [[threadgroup_position_in_grid]],\n"
     "                    uint lane [[thread_position_in_threadgroup]], uint tgsize [[threads_per_threadgroup]]) {\n"
     "  if ((int)row >= P[0]) return;\n"
     "  threadgroup float red[32];\n"
     "  rmsnorm_row(X,G,O,(int)row*P[1],P[1],E[0],lane,tgsize,red);\n"
     "}\n"
     "kernel void rmsnorm_qk(device float* query [[buffer(0)]], device float* keys [[buffer(1)]],\n"
     "                       device const float* qGain [[buffer(2)]], device const float* kGain [[buffer(3)]],\n"
     "                       constant int* shape [[buffer(4)]], constant float* eps [[buffer(5)]],\n"
     "                       uint2 group [[threadgroup_position_in_grid]], uint2 lane [[thread_position_in_threadgroup]],\n"
     "                       uint2 tgsize [[threads_per_threadgroup]]) {\n"
     "  threadgroup float red[32];\n"
     "  bool key=group.x >= uint(shape[3]);\n"
     "  int head=int(group.x)-(key?shape[3]:0);\n"
     "  int base=int(group.y)*(key?shape[1]:shape[0])+(key?shape[2]:0)+head*shape[4];\n"
     "  device float* data=key?keys:query;\n"
     "  rmsnorm_row(data,key?kGain:qGain,data,base,shape[4],eps[key?1:0],lane.x,tgsize.x,red);\n"
     "}\n";

static id<MTLComputePipelineState> gRMSNorm = nil, gRMSNormQK = nil;

static int ensure_rmsnorm(void) {
    if (gRMSNorm != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kRMSNormSource options:nil error:&err];
    if (lib == nil) return -6;
    id<MTLFunction> fn = [lib newFunctionWithName:@"rmsnorm"];
    if (fn == nil) return -6;
    id<MTLFunction> qk = [lib newFunctionWithName:@"rmsnorm_qk"];
    if (qk) gRMSNormQK = [gDevice newComputePipelineStateWithFunction:qk error:NULL];
    gRMSNorm = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    return gRMSNorm != nil ? 0 : -6;
}

int mtl_rmsnorm_f32(const float* X, const float* G, float* O, int rows, int dim, float eps) {
    if (ensure_init() != 0) return -1;
    if (ensure_rmsnorm() != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        size_t xLen = (size_t)rows * dim * sizeof(float);
        size_t gLen = (size_t)dim * sizeof(float);

        id<MTLBuffer> xb = pool_in(X, xLen);
        id<MTLBuffer> gb = pool_in(G, gLen);
        id<MTLBuffer> ob = pool_buf(xLen);
        int P[2] = {rows, dim};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        float E[1] = {eps};
        id<MTLBuffer> eb = pool_in(E, sizeof(E));
        if (xb == nil || gb == nil || ob == nil || pb == nil || eb == nil) return -2;

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:gRMSNorm];
        [enc setBuffer:xb offset:0 atIndex:0];
        [enc setBuffer:gb offset:0 atIndex:1];
        [enc setBuffer:ob offset:0 atIndex:2];
        [enc setBuffer:pb offset:0 atIndex:3];
        [enc setBuffer:eb offset:0 atIndex:4];
        // Cooperative (§T345): one 256-thread threadgroup per row (red[256] fixes the size).
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(O, ob.contents, xLen);
        return 0;
    }
}

// RoPE (§R28/§R92; split-half rotate_half) on Q[seq,width], width=heads·hd. One thread
// per rotated pair (seq·heads·(hd/2) threads): pair i of head h at row p rotates
// (Q[base+i], Q[base+i+half]) by pos·inv[i], pos=(posOffset+p)/posDiv. inv[] and posDiv
// are host-precomputed (PI/YaRN folded in). P={seq,width,heads,hd,half,posOffset}, F={posDiv}.
static NSString* const kRoPESource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void rope(device const float* Q [[buffer(0)]],\n"
     "                 device const float* INV [[buffer(1)]],\n"
     "                 device float* O [[buffer(2)]],\n"
     "                 constant int* P [[buffer(3)]],\n"
     "                 constant float* F [[buffer(4)]],\n"
     "                 uint gid [[thread_position_in_grid]]) {\n"
     "  int seq=P[0], width=P[1], heads=P[2], hd=P[3], halfd=P[4], posOffset=P[5];\n"
     "  int hh=heads*halfd; int total=seq*hh;\n"
     "  if ((int)gid >= total) return;\n"
     "  int p=(int)gid/hh; int rem=(int)gid%hh; int h=rem/halfd; int i=rem%halfd;\n"
     "  int base=p*width + h*hd + i;\n"
     "  float pos=float(p+posOffset)/F[0];\n"
     "  float theta=INV[i];\n"
     "  float c=cos(pos*theta), s=sin(pos*theta);\n"
     "  float qi=Q[base], qih=Q[base+halfd];\n"
     "  O[base]=qi*c-qih*s;\n"
     "  O[base+halfd]=qih*c+qi*s;\n"
     "}\n";

static id<MTLComputePipelineState> gRoPE = nil;

static int ensure_rope(void) {
    if (gRoPE != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kRoPESource options:nil error:&err];
    if (lib == nil) return -6;
    id<MTLFunction> fn = [lib newFunctionWithName:@"rope"];
    if (fn == nil) return -6;
    gRoPE = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    return gRoPE != nil ? 0 : -6;
}

static int compact_kv_config(int dk) {
    switch (dk) {
    case 64: return 0;
    case 96: return 1;
    case 128: return 2;
    case 256: return 3;
    default: return -1;
    }
}

// One decode-only dispatch rotates Q/K and appends K/V into the binary16 cache row. K is also
// written back as f32 so the complete buffer state remains identical to rope(K) followed by the
// paired conversion kernel. The control toggle delegates to those exact three established calls.
static NSString* const kRoPEF16KVAppendSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "constant bool interleaved [[function_constant(0)]];\n"
     "kernel void rope_f16kv_append(device float* Q [[buffer(0)]],\n"
     "                                device float* K [[buffer(1)]],\n"
     "                                device const float* V [[buffer(2)]],\n"
     "                                device const float* INV [[buffer(3)]],\n"
     "                                device half* KCache [[buffer(4)]],\n"
     "                                device half* VCache [[buffer(5)]],\n"
     "                                constant int* P [[buffer(6)]],\n"
     "                                constant float* F [[buffer(7)]],\n"
     "                                uint gid [[thread_position_in_grid]]) {\n"
     "  int headsQ=P[0], headsK=P[1], hd=P[2], halfd=P[3], posOffset=P[4], cacheOff=P[5];\n"
     "  int pairWork=(headsQ+headsK)*halfd, kvDim=headsK*hd;\n"
     "  int vPairs=(kvDim+1)/2, total=pairWork+vPairs; if ((int)gid>=total) return;\n"
     "  if ((int)gid<pairWork) {\n"
     "    int h=(int)gid/halfd, i=(int)gid-h*halfd; bool isQ=h<headsQ;\n"
     "    int localH=isQ?h:(h-headsQ), base=localH*hd+(interleaved?2*i:i), tail=interleaved?1:halfd;\n"
     "    float pos=float(posOffset)/F[0];\n"
     "    float theta=INV[i];\n"
     "    float c=cos(pos*theta), s=sin(pos*theta);\n"
     "    float x=isQ?Q[base]:K[base], xh=isQ?Q[base+tail]:K[base+tail];\n"
     "    float y=interleaved?fma(-xh,s,x*c):x*c-xh*s, yh=interleaved?fma(x,s,xh*c):xh*c+x*s;\n"
     "    if (isQ) { Q[base]=y; Q[base+tail]=yh; }\n"
     "    else { K[base]=y; K[base+tail]=yh; KCache[cacheOff+base]=half(y); KCache[cacheOff+base+tail]=half(yh); }\n"
     "    return;\n"
     "  }\n"
     "  int col=((int)gid-pairWork)*2, dst=cacheOff+col;\n"
     "  if (col+1<kvDim && (dst&1)==0) *((device half2*)(VCache+dst))=half2(V[col],V[col+1]);\n"
     "  else if (col+1<kvDim) { VCache[dst]=half(V[col]); VCache[dst+1]=half(V[col+1]); }\n"
     "  else VCache[dst]=half(V[col]);\n"
     "}\n"
     "kernel void rope_pair_f16kv_append(device float* QKV [[buffer(0)]],\n"
     "                                     device const float* INV [[buffer(1)]],\n"
     "                                     device half* KCache [[buffer(2)]],\n"
     "                                     device half* VCache [[buffer(3)]],\n"
     "                                     constant int* P [[buffer(4)]],\n"
     "                                     constant float* F [[buffer(5)]],\n"
     "                                     uint gid [[thread_position_in_grid]]) {\n"
     "  int stride=P[0], headsQ=P[1], offQ=P[2], headsK=P[3], offK=P[4];\n"
     "  int hd=P[5], halfd=P[6], vOff=P[7], vDim=P[8], posOffset=P[9], cacheOff=P[10];\n"
     "  int pairWork=(headsQ+headsK)*halfd, vPairs=(vDim+1)/2;\n"
     "  int total=pairWork+vPairs; if ((int)gid>=total) return;\n"
     "  if ((int)gid<pairWork) {\n"
     "    int h=(int)gid/halfd, i=(int)gid-h*halfd; bool isQ=h<headsQ;\n"
     "    int localH=isQ?h:(h-headsQ);\n"
     "    int base=(isQ?offQ:offK)+localH*hd+i;\n"
     "    float pos=float(posOffset)/F[0];\n"
     "    float theta=INV[i];\n"
     "    float c=cos(pos*theta), s=sin(pos*theta);\n"
     "    float x=QKV[base], xh=QKV[base+halfd];\n"
     "    float y=x*c-xh*s, yh=xh*c+x*s;\n"
     "    QKV[base]=y; QKV[base+halfd]=yh;\n"
     "    if (!isQ) { int dst=cacheOff+localH*hd+i; KCache[dst]=half(y); KCache[dst+halfd]=half(yh); }\n"
     "    return;\n"
     "  }\n"
     "  int col=((int)gid-pairWork)*2, src=vOff+col, dst=cacheOff+col;\n"
     "  if (col+1<vDim && (dst&1)==0) *((device half2*)(VCache+dst))=half2(QKV[src],QKV[src+1]);\n"
     "  else if (col+1<vDim) { VCache[dst]=half(QKV[src]); VCache[dst+1]=half(QKV[src+1]); }\n"
     "  else VCache[dst]=half(QKV[src]);\n"
     "  (void)stride;\n"
     "}\n";

static id<MTLComputePipelineState> gRoPEF16KVAppend[2];
static id<MTLComputePipelineState> gRoPEPairF16KVAppend = nil;
static int gRoPEF16KVAppendEnabled = 1;

int mtl_rope_f16kv_append_set(int on) {
    int old = gRoPEF16KVAppendEnabled;
    gRoPEF16KVAppendEnabled = on ? 1 : 0;
    return old;
}

static int ensure_rope_f16kv_append(void) {
    static dispatch_once_t init;
    dispatch_once(&init, ^{
        id<MTLLibrary> lib = [gDevice newLibraryWithSource:kRoPEF16KVAppendSource options:nil error:NULL];
        if (!lib) return;
        for (int layout = 0; layout < 2; ++layout) {
            bool interleaved = layout != 0;
            MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
            [values setConstantValue:&interleaved type:MTLDataTypeBool atIndex:0];
            id<MTLFunction> fn = [lib newFunctionWithName:@"rope_f16kv_append" constantValues:values error:NULL];
            if (fn) gRoPEF16KVAppend[layout] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
        }
        id<MTLFunction> pair = [lib newFunctionWithName:@"rope_pair_f16kv_append"];
        if (pair) gRoPEPairF16KVAppend = [gDevice newComputePipelineStateWithFunction:pair error:NULL];
    });
    return gRoPEF16KVAppend[0] && gRoPEF16KVAppend[1] && gRoPEPairF16KVAppend ? 0 : -6;
}

int mtl_recorder_rope_f16kv_append(void* rec,
                                   void* qh, void* kh, void* vh, void* invh,
                                   void* kCacheH, void* vCacheH,
                                   int headsQ, int headsK, int hd, int half,
                                   int pos, int cacheOff, float posDiv, int interleaved, int barrierBefore) {
    if (rec == NULL || qh == NULL || kh == NULL || vh == NULL || invh == NULL ||
        kCacheH == NULL || vCacheH == NULL || headsQ < 1 || headsK < 1 || compact_kv_config(hd) < 0 ||
        half != hd/2 || pos < 0 || cacheOff < 0 || posDiv == 0.0f) return -2;
    if (barrierBefore) recorder_memory_barrier(rec);
    int qDim = headsQ*hd, kvDim = headsK*hd;
    if (!gRoPEF16KVAppendEnabled) {
        int rc = 0;
        if (interleaved) {
            rc = mtl_recorder_rope_interleaved_qk(rec, qh, kh, invh, 1, headsQ, headsK, hd, pos, 0, 0, posDiv, 0);
        } else {
            rc = mtl_recorder_rope(rec, qh, invh, qh, 1, qDim, headsQ, hd, half, pos, posDiv, 0, 0);
            if (rc == 0) rc = mtl_recorder_rope(rec, kh, invh, kh, 1, kvDim, headsK, hd, half, pos, posDiv, 0, 0);
        }
        if (rc != 0) return rc;
        recorder_memory_barrier(rec);
        return mtl_recorder_f32_to_f16_kv_2d(
            rec, kh, 0, kvDim, vh, 0, kvDim,
            kCacheH, cacheOff, kvDim, vCacheH, cacheOff, kvDim, 1, kvDim, 0);
    }
    if (ensure_rope_f16kv_append() != 0) return -6;
    int P[6] = {headsQ, headsK, hd, half, pos, cacheOff};
    id<MTLComputePipelineState> pipe = gRoPEF16KVAppend[interleaved != 0];
    float F[1] = {posDiv};
    NSUInteger total = (NSUInteger)(headsQ+headsK)*half + ((NSUInteger)kvDim+1)/2;
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"rope.f16kv.append");
    [enc setComputePipelineState:pipe];
    [enc setBuffer:(__bridge id<MTLBuffer>)qh offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)kh offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)vh offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)invh offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)kCacheH offset:0 atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)vCacheH offset:0 atIndex:5];
    [enc setBytes:P length:sizeof(P) atIndex:6];
    [enc setBytes:F length:sizeof(F) atIndex:7];
    NSUInteger tg = MIN((NSUInteger)128, pipe.maxTotalThreadsPerThreadgroup);
    if (total < tg) tg = total;
    [enc dispatchThreads:MTLSizeMake(total,1,1) threadsPerThreadgroup:MTLSizeMake(tg,1,1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

int mtl_recorder_rope_pair_f16kv_append(void* rec,
                                        void* qkvh, void* invh, void* kCacheH, void* vCacheH,
                                        int stride, int headsQ, int offQ, int headsK, int offK,
                                        int hd, int half, int vOff, int vDim,
                                        int pos, int cacheOff, float posDiv, int barrierBefore) {
    if (rec == NULL || qkvh == NULL || invh == NULL || kCacheH == NULL || vCacheH == NULL ||
        stride < 1 || headsQ < 1 || headsK < 1 || compact_kv_config(hd) < 0 || half != hd/2 ||
        vDim != headsK*hd || offQ < 0 || offK < 0 || vOff < 0 ||
        pos < 0 || cacheOff < 0 || posDiv == 0.0f) return -2;
    if (barrierBefore) recorder_memory_barrier(rec);
    if (!gRoPEF16KVAppendEnabled) {
        int rc = mtl_recorder_rope2(
            rec, qkvh, invh, 1, stride, headsQ, offQ, headsK, offK, hd, half, pos, posDiv, 0);
        if (rc != 0) return rc;
        recorder_memory_barrier(rec);
        return mtl_recorder_f32_to_f16_kv_2d(
            rec, qkvh, offK, stride, qkvh, vOff, stride,
            kCacheH, cacheOff, vDim, vCacheH, cacheOff, vDim, 1, vDim, 0);
    }
    if (ensure_rope_f16kv_append() != 0) return -6;
    int P[11] = {stride, headsQ, offQ, headsK, offK, hd, half, vOff, vDim, pos, cacheOff};
    float F[1] = {posDiv};
    NSUInteger total = (NSUInteger)(headsQ+headsK)*half + ((NSUInteger)vDim+1)/2;
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"rope_pair.f16kv.append");
    [enc setComputePipelineState:gRoPEPairF16KVAppend];
    [enc setBuffer:(__bridge id<MTLBuffer>)qkvh offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)invh offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)kCacheH offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)vCacheH offset:0 atIndex:3];
    [enc setBytes:P length:sizeof(P) atIndex:4];
    [enc setBytes:F length:sizeof(F) atIndex:5];
    NSUInteger tg = gRoPEPairF16KVAppend.maxTotalThreadsPerThreadgroup;
    if (total < tg) tg = total;
    [enc dispatchThreads:MTLSizeMake(total,1,1) threadsPerThreadgroup:MTLSizeMake(tg,1,1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

// rope2 (SPEC T613): ONE dispatch rotates BOTH bands of a fused QKV row in place — the q band
// (headsQ heads at element offset offQ) and the k band (headsK heads at offset offK), each row
// `stride` floats wide. Thread t covers pair i of virtual head h over seq rows: h < headsQ is a
// q-band head, the rest map to the k band. Replaces two back-to-back rope dispatches per layer.
// P={seq,stride,headsQ,offQ,headsK,offK,hd,half,posOffset}, F={posDiv}.
static NSString* const kRoPE2Source =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void rope2(device float* Q [[buffer(0)]],\n"
     "                  device const float* INV [[buffer(1)]],\n"
     "                  constant int* P [[buffer(2)]],\n"
     "                  constant float* F [[buffer(3)]],\n"
     "                  uint gid [[thread_position_in_grid]]) {\n"
     "  int seq=P[0], stride=P[1], headsQ=P[2], offQ=P[3], headsK=P[4], offK=P[5];\n"
     "  int hd=P[6], halfd=P[7], posOffset=P[8];\n"
     "  int hh=(headsQ+headsK)*halfd; int total=seq*hh;\n"
     "  if ((int)gid >= total) return;\n"
     "  int p=(int)gid/hh; int rem=(int)gid%hh; int h=rem/halfd; int i=rem%halfd;\n"
     "  int base = (h < headsQ) ? (offQ + p*stride + h*hd + i)\n"
     "                          : (offK + p*stride + (h-headsQ)*hd + i);\n"
     "  float pos=float(p+posOffset)/F[0];\n"
     "  float theta=INV[i];\n"
     "  float c=cos(pos*theta), s=sin(pos*theta);\n"
     "  float qi=Q[base], qih=Q[base+halfd];\n"
     "  Q[base]=qi*c-qih*s;\n"
     "  Q[base+halfd]=qih*c+qi*s;\n"
     "}\n"
     "kernel void rope2_split(device const float* QKV [[buffer(0)]],\n"
     "                        device const float* INV [[buffer(1)]],\n"
     "                        device float* QOut [[buffer(2)]],\n"
     "                        device float* KOut [[buffer(3)]],\n"
     "                        device float* VOut [[buffer(4)]],\n"
     "                        constant int* P [[buffer(5)]],\n"
     "                        constant float* F [[buffer(6)]],\n"
     "                        uint gid [[thread_position_in_grid]]) {\n"
     "  int seq=P[0], stride=P[1], headsQ=P[2], offQ=P[3], headsK=P[4], offK=P[5];\n"
     "  int hd=P[6], halfd=P[7], vOff=P[8], vDim=P[9], posOffset=P[10];\n"
     "  int pairCols=(headsQ+headsK)*halfd, rowWork=pairCols+vDim;\n"
     "  int total=seq*rowWork; if ((int)gid >= total) return;\n"
     "  int p=(int)gid/rowWork, rem=(int)gid%rowWork;\n"
     "  if (rem >= pairCols) { int j=rem-pairCols; VOut[p*vDim+j]=QKV[p*stride+vOff+j]; return; }\n"
     "  int h=rem/halfd, i=rem%halfd; bool isQ=h<headsQ;\n"
     "  int localH=isQ?h:(h-headsQ);\n"
     "  int src=(isQ?offQ:offK)+p*stride+localH*hd+i;\n"
     "  int dst=p*(isQ?headsQ*hd:headsK*hd)+localH*hd+i;\n"
     "  float pos=float(p+posOffset)/F[0], theta=INV[i];\n"
     "  float c=cos(pos*theta), s=sin(pos*theta);\n"
     "  float x=QKV[src], xh=QKV[src+halfd];\n"
     "  if (isQ) { QOut[dst]=x*c-xh*s; QOut[dst+halfd]=xh*c+x*s; }\n"
     "  else { KOut[dst]=x*c-xh*s; KOut[dst+halfd]=xh*c+x*s; }\n"
     "}\n"
     "// Reuse a rotary factor for two heads. One lane rotates a pair of features,\n"
     "// splitting the float rows and storing the rounded cache values together.\n"
     "constant int ropeCacheHead [[function_constant(0)]];\n"
     "kernel void rope2_split_cache(device const float* qkv [[buffer(0)]],\n"
     "                                device const float* inv [[buffer(1)]],\n"
     "                                device float* q [[buffer(2)]],\n"
     "                                device float* k [[buffer(3)]],\n"
     "                                device float* v [[buffer(4)]],\n"
     "                                constant int* shape [[buffer(5)]],\n"
     "                                constant float* div [[buffer(6)]],\n"
     "                                device half* kCache [[buffer(7)]],\n"
     "                                device half* vCache [[buffer(8)]],\n"
     "                                uint2 gid [[thread_position_in_grid]]) {\n"
     "    int halfd = ropeCacheHead / 2;\n"
     "    int row = gid.y, pair = gid.x % halfd, firstHead = (gid.x / halfd) * 2;\n"
     "    int stride = shape[1], headsQ = shape[2], headsK = shape[4];\n"
     "    float pos = float(row + shape[10]) / div[0];\n"
     "    float angle = pos * inv[pair], co = cos(angle), si = sin(angle);\n"
     "    #pragma clang loop unroll(full)\n"
     "    for (ushort a = 0; a < 2; a++) {\n"
     "        int h = firstHead + a;\n"
     "        if (h >= headsQ + headsK) break;\n"
     "        bool query = h < headsQ;\n"
     "        int local = query ? h : h - headsQ;\n"
     "        int src = row * stride + (query ? shape[3] : shape[5]) + local * ropeCacheHead + pair;\n"
     "        float x = qkv[src], y = qkv[src + halfd];\n"
     "        float lo = x * co - y * si, hi = y * co + x * si;\n"
     "        if (query) {\n"
     "            int dst = (row * headsQ + local) * ropeCacheHead + pair;\n"
     "            q[dst] = lo;\n"
     "            q[dst + halfd] = hi;\n"
     "        } else {\n"
     "            int dst = (row * headsK + local) * ropeCacheHead + pair;\n"
     "            int value = row * stride + shape[8] + local * ropeCacheHead + pair;\n"
     "            float v0 = qkv[value], v1 = qkv[value + halfd];\n"
     "            k[dst] = lo;\n"
     "            k[dst + halfd] = hi;\n"
     "            v[dst] = v0;\n"
     "            v[dst + halfd] = v1;\n"
     "            int offset = shape[11] + dst;\n"
     "            kCache[offset] = half(lo);\n"
     "            kCache[offset + halfd] = half(hi);\n"
     "            vCache[offset] = half(v0);\n"
     "            vCache[offset + halfd] = half(v1);\n"
     "        }\n"
     "    }\n"
     "}\n";

typedef enum { RoPE2InPlace, RoPE2Split, RoPE2SplitCache, RoPE2PipelineCount = RoPE2SplitCache + 4 } RoPE2Pipeline;

static id<MTLComputePipelineState> rope2_pipeline(int index, int headDim) {
    static dispatch_once_t libOnce, pipeOnce[RoPE2PipelineCount];
    static id<MTLLibrary> lib;
    static id<MTLComputePipelineState> pipes[RoPE2PipelineCount];
    static NSString *const names[] = {@"rope2", @"rope2_split"};
    dispatch_once(&libOnce, ^{
        lib = [gDevice newLibraryWithSource:kRoPE2Source options:nil error:NULL];
    });
    dispatch_once(&pipeOnce[index], ^{
        id<MTLFunction> fn;
        if (index >= RoPE2SplitCache) {
            MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
            [values setConstantValue:&headDim type:MTLDataTypeInt atIndex:0];
            fn = [lib newFunctionWithName:@"rope2_split_cache" constantValues:values error:NULL];
        } else {
            fn = [lib newFunctionWithName:names[index]];
        }
        if (fn) pipes[index] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    return pipes[index];
}

// mtl_recorder_rope2 encodes the fused two-band in-place rotation (see kRoPE2Source) into the
// recorder's command buffer. No commit.
int mtl_recorder_rope2(void* rec, void* qh, void* invh,
                       int seq, int stride, int headsQ, int offQ, int headsK, int offK,
                       int hd, int half, int posOffset, float posDiv, int barrierBefore) {
    if (rec == NULL || qh == NULL || invh == NULL) return -2;
    id<MTLComputePipelineState> pipe = rope2_pipeline(RoPE2InPlace, 0);
    if (!pipe) return -6;
    if (barrierBefore) recorder_memory_barrier(rec);
    id<MTLBuffer> qb = (__bridge id<MTLBuffer>)qh;
    id<MTLBuffer> ib = (__bridge id<MTLBuffer>)invh;
    int P[9] = {seq, stride, headsQ, offQ, headsK, offK, hd, half, posOffset};
    float F[1] = {posDiv};
    int total = seq * (headsQ + headsK) * half;
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"rope_pair");
    [enc setComputePipelineState:pipe];
    [enc setBuffer:qb offset:0 atIndex:0];
    [enc setBuffer:ib offset:0 atIndex:1];
    [enc setBytes:P length:sizeof(P) atIndex:2];
    [enc setBytes:F length:sizeof(F) atIndex:3];
    NSUInteger tg = pipe.maxTotalThreadsPerThreadgroup;
    if ((NSUInteger)total < tg) tg = (NSUInteger)total;
    [enc dispatchThreads:MTLSizeMake(total,1,1) threadsPerThreadgroup:MTLSizeMake(tg,1,1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

int mtl_recorder_rope2_split(void* rec, void* qkvh, void* invh,
                             void* qh, void* kh, void* vh,
                             int seq, int stride, int headsQ, int offQ, int headsK, int offK,
                             int hd, int half, int vOff, int vDim, int posOffset, float posDiv, void *kc, void *vc, int cacheOff, int barrierBefore) {
    if (rec == NULL || qkvh == NULL || invh == NULL || qh == NULL || kh == NULL || vh == NULL) return -2;
    bool cache = kc != NULL && vc != NULL;
    int config = compact_kv_config(hd);
    bool fused = cache && config >= 0 && half == hd/2 && vDim == headsK * hd;
    id<MTLComputePipelineState> pipe = rope2_pipeline(fused ? RoPE2SplitCache + config : RoPE2Split, hd);
    if (!pipe && fused) {
        fused = false;
        pipe = rope2_pipeline(RoPE2Split, 0);
    }
    if (!pipe) return -6;
    if (barrierBefore) recorder_memory_barrier(rec);
    int P[12] = {seq, stride, headsQ, offQ, headsK, offK, hd, half, vOff, vDim, posOffset, cacheOff};
    float F[1] = {posDiv};
    int total = seq * ((headsQ + headsK) * half + vDim);
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, fused ? @"rope_pair_split.f16kv" : @"rope_pair_split");
    [enc setComputePipelineState:pipe];
    [enc setBuffer:(__bridge id<MTLBuffer>)qkvh offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)invh offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)qh offset:0 atIndex:2];
    NSUInteger dstOff = cache ? 0 : (NSUInteger)cacheOff * sizeof(float);
    [enc setBuffer:(__bridge id<MTLBuffer>)kh offset:dstOff atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)vh offset:dstOff atIndex:4];
    if (fused) {
        [enc setBuffer:(__bridge id<MTLBuffer>)kc offset:0 atIndex:7];
        [enc setBuffer:(__bridge id<MTLBuffer>)vc offset:0 atIndex:8];
    }
    [enc setBytes:P length:sizeof(P) atIndex:5];
    [enc setBytes:F length:sizeof(F) atIndex:6];
    if (fused) {
        NSUInteger width = ((NSUInteger)headsQ + headsK + 1) / 2 * half;
        NSUInteger tg = MIN(width, MIN((NSUInteger)128, pipe.maxTotalThreadsPerThreadgroup));
        [enc dispatchThreads:MTLSizeMake(width, seq, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    } else {
        NSUInteger tg = MIN((NSUInteger)total, pipe.maxTotalThreadsPerThreadgroup);
        [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
    recorder_end_compute_encoder(rec, enc);
    if (cache && !fused) {
        recorder_memory_barrier(rec);
        return mtl_recorder_f32_to_f16_kv_2d(rec, kh, 0, vDim, vh, 0, vDim,
            kc, cacheOff, vDim, vc, cacheOff, vDim, seq, vDim, 0);
    }
    return 0;
}

int mtl_rope_f32(const float* Q, const float* inv, float* O,
                 int seq, int width, int heads, int hd, int half, int posOffset, float posDiv) {
    if (ensure_init() != 0) return -1;
    if (ensure_rope() != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        size_t qLen = (size_t)seq * width * sizeof(float);
        size_t iLen = (size_t)half * sizeof(float);

        id<MTLBuffer> qb = pool_in(Q, qLen);
        id<MTLBuffer> ib = pool_in(inv, iLen);
        id<MTLBuffer> ob = pool_buf(qLen);
        int P[6] = {seq, width, heads, hd, half, posOffset};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        float F[1] = {posDiv};
        id<MTLBuffer> fb = pool_in(F, sizeof(F));
        if (qb == nil || ib == nil || ob == nil || pb == nil || fb == nil) return -2;

        int total = seq * heads * half;
        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:gRoPE];
        [enc setBuffer:qb offset:0 atIndex:0];
        [enc setBuffer:ib offset:0 atIndex:1];
        [enc setBuffer:ob offset:0 atIndex:2];
        [enc setBytes:P length:sizeof(P) atIndex:3];
        [enc setBytes:F length:sizeof(F) atIndex:4];
        NSUInteger tg = gRoPE.maxTotalThreadsPerThreadgroup;
        if ((NSUInteger)total < tg) tg = (NSUInteger)total;
        [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(O, ob.contents, qLen);
        return 0;
    }
}

// Numerically-stable softmax over the last axis (§V12): y = exp(x−max)/Σexp(x−max).
// COOPERATIVE (§T345/§T346): ONE 256-thread threadgroup per row, coalesced strided
// access. Two tree reductions (row max, then Σexp) share the red[256] scratch with a
// barrier between phases. P = {rows, dim}.
static NSString* const kSoftmaxSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void softmax(device const float* X [[buffer(0)]],\n"
     "                    device float* O [[buffer(1)]],\n"
     "                    constant int* P [[buffer(2)]],\n"
     "                    uint row [[threadgroup_position_in_grid]],\n"
     "                    uint lane [[thread_position_in_threadgroup]],\n"
     "                    uint tgsize [[threads_per_threadgroup]]) {\n"
     "  int rows=P[0], dim=P[1];\n"
     "  if ((int)row >= rows) return;\n"
     "  int base=(int)row*dim;\n"
     "  threadgroup float red[256];\n"
     "  float pm=-INFINITY;\n"
     "  for (int j=(int)lane;j<dim;j+=(int)tgsize){ pm=max(pm,X[base+j]); }\n"
     "  red[lane]=pm;\n"
     "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  for (uint s=tgsize/2; s>0; s>>=1){ if(lane<s) red[lane]=max(red[lane],red[lane+s]); threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
     "  float m=red[0];\n"
     "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  float ps=0.0f;\n"
     "  for (int j=(int)lane;j<dim;j+=(int)tgsize){ ps+=exp(X[base+j]-m); }\n"
     "  red[lane]=ps;\n"
     "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  for (uint s=tgsize/2; s>0; s>>=1){ if(lane<s) red[lane]+=red[lane+s]; threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
     "  float inv=1.0f/red[0];\n"
     "  for (int j=(int)lane;j<dim;j+=(int)tgsize){ O[base+j]=exp(X[base+j]-m)*inv; }\n"
     "}\n";

static id<MTLComputePipelineState> gSoftmax = nil;

static int ensure_softmax(void) {
    if (gSoftmax != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kSoftmaxSource options:nil error:&err];
    if (lib == nil) return -6;
    id<MTLFunction> fn = [lib newFunctionWithName:@"softmax"];
    if (fn == nil) return -6;
    gSoftmax = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    return gSoftmax != nil ? 0 : -6;
}

int mtl_softmax_f32(const float* X, float* O, int rows, int dim) {
    if (ensure_init() != 0) return -1;
    if (ensure_softmax() != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        size_t len = (size_t)rows * dim * sizeof(float);
        id<MTLBuffer> xb = pool_in(X, len);
        id<MTLBuffer> ob = pool_buf(len);
        int P[2] = {rows, dim};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        if (xb == nil || ob == nil) return -2;

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:gSoftmax];
        [enc setBuffer:xb offset:0 atIndex:0];
        [enc setBuffer:ob offset:0 atIndex:1];
        [enc setBuffer:pb offset:0 atIndex:2];
        // Cooperative (§T346): one 256-thread threadgroup per row (red[256] fixes the size).
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(O, ob.contents, len);
        return 0;
    }
}

// crossentropy forward (§T401): per row b, lseᵢ = max + log Σ exp(z−max); Lᵢ = lseᵢ − z[targetᵢ].
// One 256-thread threadgroup per row (cooperative, §T346). §T401 measured the CPU-fallback forward
// at 20ms — ~2/3 of the GPT forward — a silent ref-fallback (metal had the backward but not this).
// Basic case only (label_smoothing=0, z_loss=0); the Go wrapper falls back to ref otherwise.
static NSString* const kCrossEntropySource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void crossentropy(device const float* Z [[buffer(0)]],\n"
     "                         device const float* T [[buffer(1)]],\n"
     "                         device float* L [[buffer(2)]],\n"
     "                         constant int* P [[buffer(3)]],\n"
     "                         uint row [[threadgroup_position_in_grid]],\n"
     "                         uint lane [[thread_position_in_threadgroup]],\n"
     "                         uint tgsize [[threads_per_threadgroup]]) {\n"
     "  int b=P[0], c=P[1];\n"
     "  if ((int)row >= b) return;\n"
     "  int base=(int)row*c;\n"
     "  threadgroup float red[256];\n"
     "  float m=-INFINITY;\n"
     "  for (int j=(int)lane;j<c;j+=(int)tgsize) m=max(m,Z[base+j]);\n"
     "  red[lane]=m; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  for (uint s=tgsize/2;s>0;s>>=1){ if(lane<s) red[lane]=max(red[lane],red[lane+s]); threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
     "  m=red[0];\n"
     "  float sum=0.0f;\n"
     "  for (int j=(int)lane;j<c;j+=(int)tgsize) sum+=exp(Z[base+j]-m);\n"
     "  red[lane]=sum; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  for (uint s=tgsize/2;s>0;s>>=1){ if(lane<s) red[lane]+=red[lane+s]; threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
     "  if (lane==0){ float lse=m+log(red[0]); int ti=(int)T[row]; L[row]=lse - Z[base+ti]; }\n"
     "}\n";

static id<MTLComputePipelineState> gCrossEntropy = nil;
static int ensure_crossentropy(void) {
    if (gCrossEntropy != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kCrossEntropySource options:nil error:&err];
    if (lib == nil) return -10;
    id<MTLFunction> fn = [lib newFunctionWithName:@"crossentropy"];
    if (fn == nil) return -11;
    gCrossEntropy = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    return gCrossEntropy != nil ? 0 : -12;
}

// mtl_crossentropy_f32 writes the per-row loss L[b] = lse − z[target]; the caller means over b.
int mtl_crossentropy_f32(const float* Z, const float* T, float* L, int b, int c) {
    if (ensure_init() != 0) return -1;
    if (ensure_crossentropy() != 0) return -6;
    @autoreleasepool {
        id<MTLBuffer> zb = [gDevice newBufferWithBytes:Z length:(size_t)b*c*sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> tb = [gDevice newBufferWithBytes:T length:(size_t)b*sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> lb = [gDevice newBufferWithLength:(size_t)b*sizeof(float) options:MTLResourceStorageModeShared];
        int P[2] = {b, c};
        if (zb == nil || tb == nil || lb == nil) return -2;
        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:gCrossEntropy];
        [enc setBuffer:zb offset:0 atIndex:0];
        [enc setBuffer:tb offset:0 atIndex:1];
        [enc setBuffer:lb offset:0 atIndex:2];
        [enc setBytes:P length:sizeof(P) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(b,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        memcpy(L, lb.contents, (size_t)b*sizeof(float));
        return 0;
    }
}

// embed forward (§T402): out[i,:] = table[idx[i],:] — a row gather. One thread per output element.
// The last silent CPU fallback in the metal GPT training step (§T401 audit); small (~1ms) but this
// makes the metal training fully fallback-free.
static NSString* const kEmbedSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void embed(device const float* T [[buffer(0)]],\n"
     "                  device const float* IDX [[buffer(1)]],\n"
     "                  device float* O [[buffer(2)]],\n"
     "                  constant int* P [[buffer(3)]],\n"
     "                  uint gid [[thread_position_in_grid]]) {\n"
     "  int m=P[0], d=P[1];\n"
     "  int total=m*d;\n"
     "  if ((int)gid >= total) return;\n"
     "  int i=(int)gid/d, j=(int)gid%d;\n"
     "  int row=(int)IDX[i];\n"
     "  O[gid]=T[row*d+j];\n"
     "}\n";

static id<MTLComputePipelineState> gEmbed = nil;
static int ensure_embed(void) {
    if (gEmbed != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kEmbedSource options:nil error:&err];
    if (lib == nil) return -10;
    id<MTLFunction> fn = [lib newFunctionWithName:@"embed"];
    if (fn == nil) return -11;
    gEmbed = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    return gEmbed != nil ? 0 : -12;
}

int mtl_embed_f32(const float* Table, const float* Idx, float* O, int n, int m, int d) {
    if (ensure_init() != 0) return -1;
    if (ensure_embed() != 0) return -6;
    @autoreleasepool {
        id<MTLBuffer> tb = [gDevice newBufferWithBytes:Table length:(size_t)n*d*sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> ib = [gDevice newBufferWithBytes:Idx length:(size_t)m*sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> ob = [gDevice newBufferWithLength:(size_t)m*d*sizeof(float) options:MTLResourceStorageModeShared];
        int P[2] = {m, d};
        if (tb == nil || ib == nil || ob == nil) return -2;
        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:gEmbed];
        [enc setBuffer:tb offset:0 atIndex:0];
        [enc setBuffer:ib offset:0 atIndex:1];
        [enc setBuffer:ob offset:0 atIndex:2];
        [enc setBytes:P length:sizeof(P) atIndex:3];
        int total = m*d;
        NSUInteger tg = gEmbed.maxTotalThreadsPerThreadgroup;
        if ((NSUInteger)total < tg) tg = (NSUInteger)total;
        [enc dispatchThreads:MTLSizeMake(total,1,1) threadsPerThreadgroup:MTLSizeMake(tg,1,1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        memcpy(O, ob.contents, (size_t)m*d*sizeof(float));
        return 0;
    }
}

// LayerNorm over the last axis (torch semantics): y = (x−mean)/√(var+eps)·γ + β.
// COOPERATIVE (§T345/§T346): ONE 256-thread threadgroup per row, coalesced strided
// access. Two tree reductions (row mean, then variance) share red[256] with a
// barrier between phases. P = {rows, dim}, E = {eps}.
static NSString* const kLayerNormSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void layernorm(device const float* X [[buffer(0)]],\n"
     "                      device const float* G [[buffer(1)]],\n"
     "                      device const float* B [[buffer(2)]],\n"
     "                      device float* O [[buffer(3)]],\n"
     "                      constant int* P [[buffer(4)]],\n"
     "                      constant float* E [[buffer(5)]],\n"
     "                      uint row [[threadgroup_position_in_grid]],\n"
     "                      uint lane [[thread_position_in_threadgroup]],\n"
     "                      uint tgsize [[threads_per_threadgroup]]) {\n"
     "  int rows=P[0], dim=P[1];\n"
     "  if ((int)row >= rows) return;\n"
     "  int base=(int)row*dim;\n"
     "  threadgroup float red[256];\n"
     "  float psum=0.0f;\n"
     "  for (int j=(int)lane;j<dim;j+=(int)tgsize){ psum+=X[base+j]; }\n"
     "  red[lane]=psum;\n"
     "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  for (uint s=tgsize/2; s>0; s>>=1){ if(lane<s) red[lane]+=red[lane+s]; threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
     "  float mean=red[0]/float(dim);\n"
     "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  float pv=0.0f;\n"
     "  for (int j=(int)lane;j<dim;j+=(int)tgsize){ float dv=X[base+j]-mean; pv+=dv*dv; }\n"
     "  red[lane]=pv;\n"
     "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  for (uint s=tgsize/2; s>0; s>>=1){ if(lane<s) red[lane]+=red[lane+s]; threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
     "  float inv=rsqrt(red[0]/float(dim)+E[0]);\n"
     "  for (int j=(int)lane;j<dim;j+=(int)tgsize){ O[base+j]=(X[base+j]-mean)*inv*G[j]+B[j]; }\n"
     "}\n";

static id<MTLComputePipelineState> gLayerNorm = nil;

static int ensure_layernorm(void) {
    if (gLayerNorm != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kLayerNormSource options:nil error:&err];
    if (lib == nil) return -6;
    id<MTLFunction> fn = [lib newFunctionWithName:@"layernorm"];
    if (fn == nil) return -6;
    gLayerNorm = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    return gLayerNorm != nil ? 0 : -6;
}

int mtl_layernorm_f32(const float* X, const float* G, const float* B, float* O,
                      int rows, int dim, float eps) {
    if (ensure_init() != 0) return -1;
    if (ensure_layernorm() != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        size_t xLen = (size_t)rows * dim * sizeof(float);
        size_t gLen = (size_t)dim * sizeof(float);

        id<MTLBuffer> xb = pool_in(X, xLen);
        id<MTLBuffer> gb = pool_in(G, gLen);
        id<MTLBuffer> bb = pool_in(B, gLen);
        id<MTLBuffer> ob = pool_buf(xLen);
        int P[2] = {rows, dim};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        float E[1] = {eps};
        id<MTLBuffer> eb = pool_in(E, sizeof(E));
        if (xb == nil || gb == nil || bb == nil || ob == nil || pb == nil || eb == nil) return -2;

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:gLayerNorm];
        [enc setBuffer:xb offset:0 atIndex:0];
        [enc setBuffer:gb offset:0 atIndex:1];
        [enc setBuffer:bb offset:0 atIndex:2];
        [enc setBuffer:ob offset:0 atIndex:3];
        [enc setBuffer:pb offset:0 atIndex:4];
        [enc setBuffer:eb offset:0 atIndex:5];
        // Cooperative (§T346): one 256-thread threadgroup per row (red[256] fixes the size).
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(O, ob.contents, xLen);
        return 0;
    }
}

// Generic unary elementwise op, one thread per element: O[i]=f(op,X[i]). Op codes match
// backend/metal/metal.go and the Vulkan kernel: 0 Neg,1 Exp,2 Log,3 Tanh,4 ReLU,5 Sigmoid,
// 6 SiLU,7 Sqrt,8 Abs,9 GELU. GELU = exact erf form 0.5·x·(1+erf(x/√2)) (§T352: was a
// ref/CPU fallback dominating the FFN — 11ms/op — now on-GPU; Metal's erf matches the
// reference's within §V11 f32 tolerance).
static NSString* const kUnarySource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     // erf via Abramowitz & Stegun 7.1.26 (max abs err ~1.5e-7 ≤ f32 tol); Metal lacks erf.
     "static inline float aserf(float x){ float ax=fabs(x);\n"
     "  float t=1.0f/(1.0f+0.3275911f*ax);\n"
     "  float y=1.0f-((((( 1.061405429f*t-1.453152027f)*t)+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t*exp(-ax*ax);\n"
     "  return x>=0.0f? y : -y; }\n"
     "kernel void unary(device const float* X [[buffer(0)]],\n"
     "                  device float* O [[buffer(1)]],\n"
     "                  constant int* P [[buffer(2)]],\n"
     "                  uint gid [[thread_position_in_grid]]) {\n"
     "  int n=P[0], op=P[1];\n"
     "  if ((int)gid >= n) return;\n"
     "  float v=X[gid], r;\n"
     "  switch (op) {\n"
     "    case 0: r=-v; break;\n"
     "    case 1: r=exp(v); break;\n"
     "    case 2: r=log(v); break;\n"
     "    case 3: r=tanh(v); break;\n"
     "    case 4: r=max(v,0.0f); break;\n"
     "    case 5: r=1.0f/(1.0f+exp(-v)); break;\n"
     "    case 6: r=v/(1.0f+exp(-v)); break;\n"
     "    case 7: r=sqrt(v); break;\n"
     "    case 8: r=fabs(v); break;\n"
     "    case 9: r=0.5f*v*(1.0f+aserf(v*0.70710678118654752f)); break;\n"
     "    default: r=v; break;\n"
     "  }\n"
     "  O[gid]=r;\n"
     "}\n";

static id<MTLComputePipelineState> gUnary = nil;

static int ensure_unary(void) {
    if (gUnary != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kUnarySource options:nil error:&err];
    if (lib == nil) return -6;
    id<MTLFunction> fn = [lib newFunctionWithName:@"unary"];
    if (fn == nil) return -6;
    gUnary = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    return gUnary != nil ? 0 : -6;
}

// Bias add O[i,j] = X[i,j] + B[j] (bias broadcast over rows), one thread per element
// (§T352: was a ref/CPU fallback — ~4ms/op in the FFN — now on-GPU). P = {rows, n}.
static NSString* const kAddBiasSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     // Keep this polynomial instruction-for-instruction identical to unary GELU above.
     "static inline float aserf(float x){ float ax=fabs(x);\n"
     "  float t=1.0f/(1.0f+0.3275911f*ax);\n"
     "  float y=1.0f-((((( 1.061405429f*t-1.453152027f)*t)+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t*exp(-ax*ax);\n"
     "  return x>=0.0f? y : -y; }\n"
     "kernel void addbias(device const float* X [[buffer(0)]],\n"
     "                    device const float* B [[buffer(1)]],\n"
     "                    device float* O [[buffer(2)]],\n"
     "                    constant int* P [[buffer(3)]],\n"
     "                    uint gid [[thread_position_in_grid]]) {\n"
     "  int rows=P[0], n=P[1];\n"
     "  if ((int)gid >= rows*n) return;\n"
     "  O[gid]=X[gid]+B[(int)gid%n];\n"
     "}\n"
     "kernel void bias_gelu(device const float* X [[buffer(0)]],\n"
     "                      device const float* B [[buffer(1)]],\n"
     "                      device float* O [[buffer(2)]],\n"
     "                      constant int* P [[buffer(3)]],\n"
     "                      uint gid [[thread_position_in_grid]]) {\n"
     "  int rows=P[0], n=P[1];\n"
     "  if ((int)gid >= rows*n) return;\n"
     "  float v=X[gid]+B[(int)gid%n];\n"
     "  O[gid]=0.5f*v*(1.0f+aserf(v*0.70710678118654752f));\n"
     "}\n";

static id<MTLLibrary> gAddBiasLibrary = nil;
static id<MTLComputePipelineState> gAddBias = nil;
static id<MTLComputePipelineState> gBiasGELU = nil;

static int ensure_addbias_library(void) {
    if (gAddBiasLibrary != nil) return 0;
    NSError* err = nil;
    gAddBiasLibrary = [gDevice newLibraryWithSource:kAddBiasSource options:nil error:&err];
    return gAddBiasLibrary != nil ? 0 : -6;
}

static int ensure_addbias(void) {
    if (gAddBias != nil) return 0;
    if (ensure_addbias_library() != 0) return -6;
    NSError* err = nil;
    id<MTLFunction> addBias = [gAddBiasLibrary newFunctionWithName:@"addbias"];
    if (addBias == nil) return -6;
    gAddBias = [gDevice newComputePipelineStateWithFunction:addBias error:&err];
    return gAddBias != nil ? 0 : -6;
}

static int ensure_bias_gelu(void) {
    if (gBiasGELU != nil) return 0;
    if (ensure_addbias_library() != 0) return -6;
    NSError* err = nil;
    id<MTLFunction> biasGELU = [gAddBiasLibrary newFunctionWithName:@"bias_gelu"];
    if (biasGELU == nil) return -6;
    gBiasGELU = [gDevice newComputePipelineStateWithFunction:biasGELU error:&err];
    return gBiasGELU != nil ? 0 : -6;
}

int mtl_addbias_f32(const float* X, const float* B, float* O, int rows, int n) {
    if (ensure_init() != 0) return -1;
    if (ensure_addbias() != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        size_t xLen = (size_t)rows * n * sizeof(float);
        size_t bLen = (size_t)n * sizeof(float);
        id<MTLBuffer> xb = pool_in(X, xLen);
        id<MTLBuffer> bb = pool_in(B, bLen);
        id<MTLBuffer> ob = pool_buf(xLen);
        int P[2] = {rows, n};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        if (xb == nil || bb == nil || ob == nil || pb == nil) return -2;

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:gAddBias];
        [enc setBuffer:xb offset:0 atIndex:0];
        [enc setBuffer:bb offset:0 atIndex:1];
        [enc setBuffer:ob offset:0 atIndex:2];
        [enc setBuffer:pb offset:0 atIndex:3];
        int total = rows * n;
        NSUInteger tg = gAddBias.maxTotalThreadsPerThreadgroup;
        if ((NSUInteger)total < tg) tg = (NSUInteger)total;
        [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(O, ob.contents, xLen);
        return 0;
    }
}

// Bias-add backward db[j] = Σ_i G[rows,n][i,j] (column sum), one thread per column
// (§T354: the VJP's bias-grad was a CPU scalar row-sum). P = {rows, n}.
static NSString* const kAddBiasBwdSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void addbias_bwd(device const float* G [[buffer(0)]],\n"
     "                        device float* DB [[buffer(1)]],\n"
     "                        constant int* P [[buffer(2)]],\n"
     "                        uint gid [[thread_position_in_grid]]) {\n"
     "  int rows=P[0], n=P[1];\n"
     "  if ((int)gid >= n) return;\n"
     "  float s=0.0f; for (int i=0;i<rows;i++) s+=G[i*n+(int)gid]; DB[gid]=s;\n"
     "}\n";

static id<MTLComputePipelineState> gAddBiasBwd = nil;

static int ensure_addbias_bwd(void) {
    if (gAddBiasBwd != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kAddBiasBwdSource options:nil error:&err];
    if (lib == nil) return -6;
    id<MTLFunction> fn = [lib newFunctionWithName:@"addbias_bwd"];
    if (fn == nil) return -6;
    gAddBiasBwd = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    return gAddBiasBwd != nil ? 0 : -6;
}

int mtl_addbias_backward_f32(const float* G, float* DB, int rows, int n) {
    if (ensure_init() != 0) return -1;
    if (ensure_addbias_bwd() != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        size_t gLen = (size_t)rows * n * sizeof(float);
        size_t bLen = (size_t)n * sizeof(float);
        id<MTLBuffer> gb = pool_in(G, gLen);
        id<MTLBuffer> db = pool_buf(bLen);
        int P[2] = {rows, n};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        if (gb == nil || db == nil || pb == nil) return -2;

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:gAddBiasBwd];
        [enc setBuffer:gb offset:0 atIndex:0];
        [enc setBuffer:db offset:0 atIndex:1];
        [enc setBuffer:pb offset:0 atIndex:2];
        NSUInteger tg = gAddBiasBwd.maxTotalThreadsPerThreadgroup;
        if ((NSUInteger)n < tg) tg = (NSUInteger)n;
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(DB, db.contents, bLen);
        return 0;
    }
}

// GELU backward dx = g·(Φ(x)+x·φ(x)), Φ=0.5(1+erf(x/√2)), φ=(1/√2π)exp(−x²/2) — one thread
// per element (§T353: the VJP was a ~30ms CPU scalar loop at the FFN's 256×2048). erf via the
// A&S 7.1.26 approx (Metal has none), matching the reference within §V11 f32 tol. P = {n}.
static NSString* const kGELUBwdSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "static inline float aserf(float x){ float ax=fabs(x);\n"
     "  float t=1.0f/(1.0f+0.3275911f*ax);\n"
     "  float y=1.0f-((((( 1.061405429f*t-1.453152027f)*t)+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t*exp(-ax*ax);\n"
     "  return x>=0.0f? y : -y; }\n"
     "kernel void gelu_bwd(device const float* X [[buffer(0)]],\n"
     "                     device const float* G [[buffer(1)]],\n"
     "                     device float* DX [[buffer(2)]],\n"
     "                     constant int* P [[buffer(3)]],\n"
     "                     uint gid [[thread_position_in_grid]]) {\n"
     "  int n=P[0]; if ((int)gid >= n) return;\n"
     "  float x=X[gid];\n"
     "  float phi=0.5f*(1.0f+aserf(x*0.70710678118654752f));\n"
     "  float pdf=0.39894228040143270f*exp(-0.5f*x*x);\n"
     "  DX[gid]=G[gid]*(phi+x*pdf);\n"
     "}\n";

static id<MTLComputePipelineState> gGELUBwd = nil;

static int ensure_gelu_bwd(void) {
    if (gGELUBwd != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kGELUBwdSource options:nil error:&err];
    if (lib == nil) return -6;
    id<MTLFunction> fn = [lib newFunctionWithName:@"gelu_bwd"];
    if (fn == nil) return -6;
    gGELUBwd = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    return gGELUBwd != nil ? 0 : -6;
}

// SiLU backward dx = g·σ(x)·(1+x·(1−σ(x))), σ=1/(1+e^−x) — one thread per element
// (§T362: SwiGLU's activation; the VJP was a ~29ms CPU scalar loop at the FFN's 256×2048).
static NSString* const kSiLUBwdSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void silu_bwd(device const float* X [[buffer(0)]],\n"
     "                     device const float* G [[buffer(1)]],\n"
     "                     device float* DX [[buffer(2)]],\n"
     "                     constant int* P [[buffer(3)]],\n"
     "                     uint gid [[thread_position_in_grid]]) {\n"
     "  int n=P[0]; if ((int)gid >= n) return;\n"
     "  float x=X[gid]; float s=1.0f/(1.0f+exp(-x));\n"
     "  DX[gid]=G[gid]*s*(1.0f+x*(1.0f-s));\n"
     "}\n";

static id<MTLComputePipelineState> gSiLUBwd = nil;

static int ensure_silu_bwd(void) {
    if (gSiLUBwd != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kSiLUBwdSource options:nil error:&err];
    if (lib == nil) return -6;
    id<MTLFunction> fn = [lib newFunctionWithName:@"silu_bwd"];
    if (fn == nil) return -6;
    gSiLUBwd = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    return gSiLUBwd != nil ? 0 : -6;
}

int mtl_silu_backward_f32(const float* X, const float* G, float* DX, int n) {
    if (ensure_init() != 0) return -1;
    if (ensure_silu_bwd() != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        size_t len = (size_t)n * sizeof(float);
        id<MTLBuffer> xb = pool_in(X, len);
        id<MTLBuffer> gb = pool_in(G, len);
        id<MTLBuffer> ob = pool_buf(len);
        int P[1] = {n};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        if (xb == nil || gb == nil || ob == nil || pb == nil) return -2;

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:gSiLUBwd];
        [enc setBuffer:xb offset:0 atIndex:0];
        [enc setBuffer:gb offset:0 atIndex:1];
        [enc setBuffer:ob offset:0 atIndex:2];
        [enc setBuffer:pb offset:0 atIndex:3];
        NSUInteger tg = gSiLUBwd.maxTotalThreadsPerThreadgroup;
        if ((NSUInteger)n < tg) tg = (NSUInteger)n;
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(DX, ob.contents, len);
        return 0;
    }
}

int mtl_gelu_backward_f32(const float* X, const float* G, float* DX, int n) {
    if (ensure_init() != 0) return -1;
    if (ensure_gelu_bwd() != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        size_t len = (size_t)n * sizeof(float);
        id<MTLBuffer> xb = pool_in(X, len);
        id<MTLBuffer> gb = pool_in(G, len);
        id<MTLBuffer> ob = pool_buf(len);
        int P[1] = {n};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        if (xb == nil || gb == nil || ob == nil || pb == nil) return -2;

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:gGELUBwd];
        [enc setBuffer:xb offset:0 atIndex:0];
        [enc setBuffer:gb offset:0 atIndex:1];
        [enc setBuffer:ob offset:0 atIndex:2];
        [enc setBuffer:pb offset:0 atIndex:3];
        NSUInteger tg = gGELUBwd.maxTotalThreadsPerThreadgroup;
        if ((NSUInteger)n < tg) tg = (NSUInteger)n;
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(DX, ob.contents, len);
        return 0;
    }
}

int mtl_unary_f32(const float* X, float* O, int n, int op) {
    if (ensure_init() != 0) return -1;
    if (ensure_unary() != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        size_t len = (size_t)n * sizeof(float);
        id<MTLBuffer> xb = pool_in(X, len);
        id<MTLBuffer> ob = pool_buf(len);
        int P[2] = {n, op};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        if (xb == nil || ob == nil) return -2;

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:gUnary];
        [enc setBuffer:xb offset:0 atIndex:0];
        [enc setBuffer:ob offset:0 atIndex:1];
        [enc setBuffer:pb offset:0 atIndex:2];
        NSUInteger tg = gUnary.maxTotalThreadsPerThreadgroup;
        if ((NSUInteger)n < tg) tg = (NSUInteger)n;
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(O, ob.contents, len);
        return 0;
    }
}

// Generic same-shape binary elementwise op, one thread per element: O[i]=f(op,A[i],B[i]).
// Op codes match backend/metal/metal.go and the Vulkan kernel: 0 Add,1 Sub,2 Mul,3 Div,
// 4 Maximum,5 Minimum. Broadcasting falls back to the reference (handled in Go).
static NSString* const kBinarySource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void binaryop(device const float* A [[buffer(0)]],\n"
     "                     device const float* B [[buffer(1)]],\n"
     "                     device float* O [[buffer(2)]],\n"
     "                     constant int* P [[buffer(3)]],\n"
     "                     uint gid [[thread_position_in_grid]]) {\n"
     "  int n=P[0], op=P[1];\n"
     "  if ((int)gid >= n) return;\n"
     "  float x=A[gid], y=B[gid], r;\n"
     "  switch (op) {\n"
     "    case 0: r=x+y; break;\n"
     "    case 1: r=x-y; break;\n"
     "    case 2: r=x*y; break;\n"
     "    case 3: r=x/y; break;\n"
     "    case 4: r=max(x,y); break;\n"
     "    case 5: r=min(x,y); break;\n"
     "    case 6: r=(x/(1.0f+exp(-x)))*y; break;\n" // fused SwiGLU: silu(gate)*up (SPEC T613)
     "    default: r=x; break;\n"
     "  }\n"
     "  O[gid]=r;\n"
     "}\n";

static id<MTLComputePipelineState> gBinary = nil;

static int ensure_binary(void) {
    if (gBinary != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kBinarySource options:nil error:&err];
    if (lib == nil) return -6;
    id<MTLFunction> fn = [lib newFunctionWithName:@"binaryop"];
    if (fn == nil) return -6;
    gBinary = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    return gBinary != nil ? 0 : -6;
}

int mtl_binary_f32(const float* A, const float* B, float* O, int n, int op) {
    if (ensure_init() != 0) return -1;
    if (ensure_binary() != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        size_t len = (size_t)n * sizeof(float);
        id<MTLBuffer> ab = pool_in(A, len);
        id<MTLBuffer> bb = pool_in(B, len);
        id<MTLBuffer> ob = pool_buf(len);
        int P[2] = {n, op};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        if (ab == nil || bb == nil || ob == nil || pb == nil) return -2;

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:gBinary];
        [enc setBuffer:ab offset:0 atIndex:0];
        [enc setBuffer:bb offset:0 atIndex:1];
        [enc setBuffer:ob offset:0 atIndex:2];
        [enc setBuffer:pb offset:0 atIndex:3];
        NSUInteger tg = gBinary.maxTotalThreadsPerThreadgroup;
        if ((NSUInteger)n < tg) tg = (NSUInteger)n;
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(O, ob.contents, len);
        return 0;
    }
}

// RoPE BACKWARD (inverse rotation, angle→−angle) on the upstream gradient G[seq,width].
// Mirrors kRoPESource with the transposed rotation: dq[i]=g[i]c+g[i+half]s,
// dq[i+half]=g[i+half]c−g[i]s. Same host-precomputed inv/posDiv.
static NSString* const kRoPEBackwardSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void rope_bwd(device const float* G [[buffer(0)]],\n"
     "                     device const float* INV [[buffer(1)]],\n"
     "                     device float* O [[buffer(2)]],\n"
     "                     constant int* P [[buffer(3)]],\n"
     "                     constant float* F [[buffer(4)]],\n"
     "                     uint gid [[thread_position_in_grid]]) {\n"
     "  int seq=P[0], width=P[1], heads=P[2], hd=P[3], halfd=P[4], posOffset=P[5];\n"
     "  int hh=heads*halfd; int total=seq*hh;\n"
     "  if ((int)gid >= total) return;\n"
     "  int p=(int)gid/hh; int rem=(int)gid%hh; int h=rem/halfd; int i=rem%halfd;\n"
     "  int base=p*width + h*hd + i;\n"
     "  float pos=float(p+posOffset)/F[0];\n"
     "  float theta=INV[i];\n"
     "  float c=cos(pos*theta), s=sin(pos*theta);\n"
     "  float gi=G[base], gih=G[base+halfd];\n"
     "  O[base]=gi*c+gih*s;\n"
     "  O[base+halfd]=gih*c-gi*s;\n"
     "}\n";

static id<MTLComputePipelineState> gRoPEBwd = nil;

static int ensure_rope_bwd(void) {
    if (gRoPEBwd != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kRoPEBackwardSource options:nil error:&err];
    if (lib == nil) return -6;
    id<MTLFunction> fn = [lib newFunctionWithName:@"rope_bwd"];
    if (fn == nil) return -6;
    gRoPEBwd = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    return gRoPEBwd != nil ? 0 : -6;
}

int mtl_rope_backward_f32(const float* G, const float* inv, float* O,
                          int seq, int width, int heads, int hd, int half, int posOffset, float posDiv) {
    if (ensure_init() != 0) return -1;
    if (ensure_rope_bwd() != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        size_t gLen = (size_t)seq * width * sizeof(float);
        size_t iLen = (size_t)half * sizeof(float);

        id<MTLBuffer> gb = pool_in(G, gLen);
        id<MTLBuffer> ib = pool_in(inv, iLen);
        id<MTLBuffer> ob = pool_buf(gLen);
        int P[6] = {seq, width, heads, hd, half, posOffset};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        float F[1] = {posDiv};
        id<MTLBuffer> fb = pool_in(F, sizeof(F));
        if (gb == nil || ib == nil || ob == nil || pb == nil || fb == nil) return -2;

        int total = seq * heads * half;
        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:gRoPEBwd];
        [enc setBuffer:gb offset:0 atIndex:0];
        [enc setBuffer:ib offset:0 atIndex:1];
        [enc setBuffer:ob offset:0 atIndex:2];
        [enc setBuffer:pb offset:0 atIndex:3];
        [enc setBuffer:fb offset:0 atIndex:4];
        NSUInteger tg = gRoPEBwd.maxTotalThreadsPerThreadgroup;
        if ((NSUInteger)total < tg) tg = (NSUInteger)total;
        [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(O, ob.contents, gLen);
        return 0;
    }
}

// RMSNorm backward (§R29/§R35). COOPERATIVE (§T347): ONE 256-thread threadgroup per
// row, coalesced strided access. A single strided pass accumulates both per-row sums
// (ms=Σx², s=Σg·γ·x) into two threadgroup scratch arrays, one tree reduction combines
// them, then each lane writes its strided dx_j=r·a_j−x_j·r³·s/d and atomically adds its
// dγ_j=g_j·x_j·r into DGamma (cross-row accumulator, uploaded zero). P={rows,dim}, E={eps}.
static NSString* const kRMSNormBwdSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void rmsnorm_bwd(device const float* X [[buffer(0)]],\n"
     "                        device const float* Gam [[buffer(1)]],\n"
     "                        device const float* G [[buffer(2)]],\n"
     "                        device float* DX [[buffer(3)]],\n"
     "                        device atomic_float* DGamma [[buffer(4)]],\n"
     "                        constant int* P [[buffer(5)]],\n"
     "                        constant float* E [[buffer(6)]],\n"
     "                        uint row [[threadgroup_position_in_grid]],\n"
     "                        uint lane [[thread_position_in_threadgroup]],\n"
     "                        uint tgsize [[threads_per_threadgroup]]) {\n"
     "  int rows=P[0], dim=P[1];\n"
     "  if ((int)row >= rows) return;\n"
     "  int base=(int)row*dim;\n"
     "  threadgroup float redA[256]; threadgroup float redB[256];\n"
     "  float pms=0.0f, ps=0.0f;\n"
     "  for (int j=(int)lane;j<dim;j+=(int)tgsize){ float v=X[base+j]; pms+=v*v; ps+=G[base+j]*Gam[j]*v; }\n"
     "  redA[lane]=pms; redB[lane]=ps;\n"
     "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  for (uint s=tgsize/2; s>0; s>>=1){ if(lane<s){ redA[lane]+=redA[lane+s]; redB[lane]+=redB[lane+s]; } threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
     "  float r=rsqrt(redA[0]/float(dim)+E[0]);\n"
     "  float coef=r*r*r*redB[0]/float(dim);\n"
     "  for (int j=(int)lane;j<dim;j+=(int)tgsize){\n"
     "    float aj=G[base+j]*Gam[j];\n"
     "    DX[base+j]=r*aj - X[base+j]*coef;\n"
     "    atomic_fetch_add_explicit(&DGamma[j], G[base+j]*X[base+j]*r, memory_order_relaxed);\n"
     "  }\n"
     "}\n";

static id<MTLComputePipelineState> gRMSNormBwd = nil;

static int ensure_rmsnorm_bwd(void) {
    if (gRMSNormBwd != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kRMSNormBwdSource options:nil error:&err];
    if (lib == nil) return -6;
    id<MTLFunction> fn = [lib newFunctionWithName:@"rmsnorm_bwd"];
    if (fn == nil) return -6;
    gRMSNormBwd = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    return gRMSNormBwd != nil ? 0 : -6;
}

int mtl_rmsnorm_backward_f32(const float* X, const float* Gamma, const float* G,
                             float* DX, float* DGamma, int rows, int dim, float eps) {
    if (ensure_init() != 0) return -1;
    if (ensure_rmsnorm_bwd() != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        size_t xLen = (size_t)rows * dim * sizeof(float);
        size_t gLen = (size_t)dim * sizeof(float);

        id<MTLBuffer> xb = pool_in(X, xLen);
        id<MTLBuffer> gamb = pool_in(Gamma, gLen);
        id<MTLBuffer> gb = pool_in(G, xLen);
        id<MTLBuffer> dxb = pool_buf(xLen);
        id<MTLBuffer> dgb = pool_in(DGamma, gLen); // zero-init from host
        int P[2] = {rows, dim};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        float E[1] = {eps};
        id<MTLBuffer> eb = pool_in(E, sizeof(E));
        if (xb == nil || gamb == nil || gb == nil || dxb == nil || dgb == nil || pb == nil || eb == nil) return -2;

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:gRMSNormBwd];
        [enc setBuffer:xb offset:0 atIndex:0];
        [enc setBuffer:gamb offset:0 atIndex:1];
        [enc setBuffer:gb offset:0 atIndex:2];
        [enc setBuffer:dxb offset:0 atIndex:3];
        [enc setBuffer:dgb offset:0 atIndex:4];
        [enc setBuffer:pb offset:0 atIndex:5];
        [enc setBuffer:eb offset:0 atIndex:6];
        // Cooperative (§T347): one 256-thread threadgroup per row (redA/redB[256] fix the size).
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(DX, dxb.contents, xLen);
        memcpy(DGamma, dgb.contents, gLen);
        return 0;
    }
}

// LayerNorm backward (§R35). COOPERATIVE (§T347): ONE 256-thread threadgroup per row,
// coalesced strided access. Reductions in threadgroup scratch: (1) row mean, (2) row
// variance, (3) meanA=Σa_j & meanAX=Σa_j·x̂_j (combined pass that also atomically adds
// dγ_j=g_j·x̂_j and dβ_j=g_j into the cross-row accumulators). Then each lane writes its
// strided dx_j=inv·(a_j−meanA−x̂_j·meanAX). P={rows,dim}, E={eps}.
static NSString* const kLayerNormBwdSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void layernorm_bwd(device const float* X [[buffer(0)]],\n"
     "                          device const float* Gam [[buffer(1)]],\n"
     "                          device const float* G [[buffer(2)]],\n"
     "                          device float* DX [[buffer(3)]],\n"
     "                          device atomic_float* DGamma [[buffer(4)]],\n"
     "                          device atomic_float* DBeta [[buffer(5)]],\n"
     "                          constant int* P [[buffer(6)]],\n"
     "                          constant float* E [[buffer(7)]],\n"
     "                          uint row [[threadgroup_position_in_grid]],\n"
     "                          uint lane [[thread_position_in_threadgroup]],\n"
     "                          uint tgsize [[threads_per_threadgroup]]) {\n"
     "  int rows=P[0], dim=P[1];\n"
     "  if ((int)row >= rows) return;\n"
     "  int base=(int)row*dim; float fd=float(dim);\n"
     "  threadgroup float redA[256]; threadgroup float redB[256];\n"
     "  float psum=0.0f;\n"
     "  for (int j=(int)lane;j<dim;j+=(int)tgsize){ psum+=X[base+j]; }\n"
     "  redA[lane]=psum;\n"
     "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  for (uint s=tgsize/2; s>0; s>>=1){ if(lane<s) redA[lane]+=redA[lane+s]; threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
     "  float mean=redA[0]/fd;\n"
     "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  float pv=0.0f;\n"
     "  for (int j=(int)lane;j<dim;j+=(int)tgsize){ float dv=X[base+j]-mean; pv+=dv*dv; }\n"
     "  redA[lane]=pv;\n"
     "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  for (uint s=tgsize/2; s>0; s>>=1){ if(lane<s) redA[lane]+=redA[lane+s]; threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
     "  float inv=rsqrt(redA[0]/fd+E[0]);\n"
     "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  float pa=0.0f, pax=0.0f;\n"
     "  for (int j=(int)lane;j<dim;j+=(int)tgsize){\n"
     "    float xhat=(X[base+j]-mean)*inv; float gj=G[base+j]; float aj=gj*Gam[j];\n"
     "    pa+=aj; pax+=aj*xhat;\n"
     "    atomic_fetch_add_explicit(&DGamma[j], gj*xhat, memory_order_relaxed);\n"
     "    atomic_fetch_add_explicit(&DBeta[j], gj, memory_order_relaxed);\n"
     "  }\n"
     "  redA[lane]=pa; redB[lane]=pax;\n"
     "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  for (uint s=tgsize/2; s>0; s>>=1){ if(lane<s){ redA[lane]+=redA[lane+s]; redB[lane]+=redB[lane+s]; } threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
     "  float meanA=redA[0]/fd, meanAX=redB[0]/fd;\n"
     "  for (int j=(int)lane;j<dim;j+=(int)tgsize){\n"
     "    float xhat=(X[base+j]-mean)*inv; float aj=G[base+j]*Gam[j];\n"
     "    DX[base+j]=inv*(aj-meanA-xhat*meanAX);\n"
     "  }\n"
     "}\n";

static id<MTLComputePipelineState> gLayerNormBwd = nil;

static int ensure_layernorm_bwd(void) {
    if (gLayerNormBwd != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kLayerNormBwdSource options:nil error:&err];
    if (lib == nil) return -6;
    id<MTLFunction> fn = [lib newFunctionWithName:@"layernorm_bwd"];
    if (fn == nil) return -6;
    gLayerNormBwd = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    return gLayerNormBwd != nil ? 0 : -6;
}

int mtl_layernorm_backward_f32(const float* X, const float* Gamma, const float* G,
                               float* DX, float* DGamma, float* DBeta, int rows, int dim, float eps) {
    if (ensure_init() != 0) return -1;
    if (ensure_layernorm_bwd() != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        size_t xLen = (size_t)rows * dim * sizeof(float);
        size_t gLen = (size_t)dim * sizeof(float);

        id<MTLBuffer> xb = pool_in(X, xLen);
        id<MTLBuffer> gamb = pool_in(Gamma, gLen);
        id<MTLBuffer> gb = pool_in(G, xLen);
        id<MTLBuffer> dxb = pool_buf(xLen);
        id<MTLBuffer> dgb = pool_in(DGamma, gLen); // zero-init
        id<MTLBuffer> dbb = pool_in(DBeta, gLen);  // zero-init
        int P[2] = {rows, dim};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        float E[1] = {eps};
        id<MTLBuffer> eb = pool_in(E, sizeof(E));
        if (xb == nil || gamb == nil || gb == nil || dxb == nil || dgb == nil || dbb == nil || pb == nil || eb == nil) return -2;

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:gLayerNormBwd];
        [enc setBuffer:xb offset:0 atIndex:0];
        [enc setBuffer:gamb offset:0 atIndex:1];
        [enc setBuffer:gb offset:0 atIndex:2];
        [enc setBuffer:dxb offset:0 atIndex:3];
        [enc setBuffer:dgb offset:0 atIndex:4];
        [enc setBuffer:dbb offset:0 atIndex:5];
        [enc setBuffer:pb offset:0 atIndex:6];
        [enc setBuffer:eb offset:0 atIndex:7];
        // Cooperative (§T347): one 256-thread threadgroup per row (redA/redB[256] fix the size).
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(DX, dxb.contents, xLen);
        memcpy(DGamma, dgb.contents, gLen);
        memcpy(DBeta, dbb.contents, gLen);
        return 0;
    }
}

// Cross-entropy backward (ADR-0007, §R52/§R113), one thread per row of Z[b,c]:
// dz[i,k]=gv·(p_k − q'_k + 2·zl·lse·p_k)/b, stable softmax p, q'(k)=(1−ε)δ(k,tᵢ)+ε/c.
// P={b,c}, F={gv,eps,zl}; targets T as floats.
static NSString* const kCEBwdSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void ce_bwd(device const float* Z [[buffer(0)]],\n"
     "                   device const float* T [[buffer(1)]],\n"
     "                   device float* DZ [[buffer(2)]],\n"
     "                   constant int* P [[buffer(3)]],\n"
     "                   constant float* F [[buffer(4)]],\n"
     "                   uint gid [[thread_position_in_grid]]) {\n"
     "  int b=P[0], c=P[1];\n"
     "  if ((int)gid >= b) return;\n"
     "  float gv=F[0], eps=F[1], zl=F[2];\n"
     "  int base=(int)gid*c;\n"
     "  float m=Z[base];\n"
     "  for (int j=1;j<c;j++){ m=max(m,Z[base+j]); }\n"
     "  float sum=0.0f;\n"
     "  for (int j=0;j<c;j++){ sum+=exp(Z[base+j]-m); }\n"
     "  int ti=(int)T[gid];\n"
     "  float lseTerm = (zl!=0.0f) ? 2.0f*zl*(m+log(sum)) : 0.0f;\n"
     "  float invb=1.0f/float(b);\n"
     "  for (int j=0;j<c;j++){\n"
     "    float p=exp(Z[base+j]-m)/sum;\n"
     "    float q=eps/float(c); if (j==ti) q+=1.0f-eps;\n"
     "    DZ[base+j]=gv*(p-q+lseTerm*p)*invb;\n"
     "  }\n"
     "}\n";

static id<MTLComputePipelineState> gCEBwd = nil;

static int ensure_ce_bwd(void) {
    if (gCEBwd != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kCEBwdSource options:nil error:&err];
    if (lib == nil) return -6;
    id<MTLFunction> fn = [lib newFunctionWithName:@"ce_bwd"];
    if (fn == nil) return -6;
    gCEBwd = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    return gCEBwd != nil ? 0 : -6;
}

int mtl_crossentropy_backward_f32(const float* Z, const float* T, float* DZ,
                                  int b, int c, float gv, float eps, float zl) {
    if (ensure_init() != 0) return -1;
    if (ensure_ce_bwd() != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        size_t zLen = (size_t)b * c * sizeof(float);
        size_t tLen = (size_t)b * sizeof(float);

        id<MTLBuffer> zb = pool_in(Z, zLen);
        id<MTLBuffer> tb = pool_in(T, tLen);
        id<MTLBuffer> db = pool_buf(zLen);
        int P[2] = {b, c};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        float F[3] = {gv, eps, zl};
        id<MTLBuffer> fb = pool_in(F, sizeof(F));
        if (zb == nil || tb == nil || db == nil || pb == nil || fb == nil) return -2;

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:gCEBwd];
        [enc setBuffer:zb offset:0 atIndex:0];
        [enc setBuffer:tb offset:0 atIndex:1];
        [enc setBuffer:db offset:0 atIndex:2];
        [enc setBuffer:pb offset:0 atIndex:3];
        [enc setBuffer:fb offset:0 atIndex:4];
        NSUInteger tg = 64; // row-parallel kernel: 64 rows/threadgroup like the vulkan twin — maxTotal (~1024) yields too few threadgroups to occupy all GPU cores (§T339)
        if ((NSUInteger)b < tg) tg = (NSUInteger)b;
        [enc dispatchThreads:MTLSizeMake(b, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(DZ, db.contents, zLen);
        return 0;
    }
}

// Embedding backward (§T34), one thread per (token i, dim j): scatter-add G[i,j] into
// DTable[Idx[i],j] with a float atomic (tokens sharing an index collide). DTable uploaded
// zero. P={n,d,m}; Idx as floats.
static NSString* const kEmbedBwdSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void embed_bwd(device const float* Idx [[buffer(0)]],\n"
     "                      device const float* G [[buffer(1)]],\n"
     "                      device atomic_float* DTable [[buffer(2)]],\n"
     "                      constant int* P [[buffer(3)]],\n"
     "                      uint gid [[thread_position_in_grid]]) {\n"
     "  int n=P[0], d=P[1], m=P[2];\n"
     "  if ((int)gid >= m*d) return;\n"
     "  int i=(int)gid/d, j=(int)gid%d;\n"
     "  int t=(int)Idx[i];\n"
     "  if (t<0 || t>=n) return;\n"
     "  atomic_fetch_add_explicit(&DTable[t*d+j], G[gid], memory_order_relaxed);\n"
     "}\n";

static id<MTLComputePipelineState> gEmbedBwd = nil;

static int ensure_embed_bwd(void) {
    if (gEmbedBwd != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kEmbedBwdSource options:nil error:&err];
    if (lib == nil) return -6;
    id<MTLFunction> fn = [lib newFunctionWithName:@"embed_bwd"];
    if (fn == nil) return -6;
    gEmbedBwd = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    return gEmbedBwd != nil ? 0 : -6;
}

int mtl_embed_backward_f32(const float* Idx, const float* G, float* DTable, int n, int d, int m) {
    if (ensure_init() != 0) return -1;
    if (ensure_embed_bwd() != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        size_t iLen = (size_t)m * sizeof(float);
        size_t gLen = (size_t)m * d * sizeof(float);
        size_t tLen = (size_t)n * d * sizeof(float);

        id<MTLBuffer> ib = pool_in(Idx, iLen);
        id<MTLBuffer> gb = pool_in(G, gLen);
        id<MTLBuffer> tb = pool_in(DTable, tLen); // zero-init
        int P[3] = {n, d, m};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        if (ib == nil || gb == nil || tb == nil || pb == nil) return -2;

        int total = m * d;
        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:gEmbedBwd];
        [enc setBuffer:ib offset:0 atIndex:0];
        [enc setBuffer:gb offset:0 atIndex:1];
        [enc setBuffer:tb offset:0 atIndex:2];
        [enc setBuffer:pb offset:0 atIndex:3];
        NSUInteger tgs = gEmbedBwd.maxTotalThreadsPerThreadgroup;
        if ((NSUInteger)total < tgs) tgs = (NSUInteger)total;
        [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(DTable, tb.contents, tLen);
        return 0;
    }
}

static NSString* const kQMatMulQ8Source =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void qmatmul_q8_0(device const float* X [[buffer(0)]],\n"
     "                         device const uchar* W [[buffer(1)]],\n"
     "                         device float* O [[buffer(2)]],\n"
     "                         constant int* P [[buffer(3)]],\n"
     "                         uint gid [[thread_position_in_grid]]) {\n"
     "  int M=P[0], K=P[1], N=P[2];\n"
     "  if ((int)gid >= M*N) return;\n"
     "  int mi=gid/N, ni=gid%N;\n"
     "  int nb=K/32; int rowBytes=nb*34; int woffRow=ni*rowBytes;\n"
     "  float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){\n"
     "    int woff=woffRow+b*34;\n"
     "    ushort raw=(ushort)W[woff] | ((ushort)W[woff+1]<<8);\n"
     "    float scale=float(as_type<half>(raw));\n"
     "    int xoff=mi*K+b*32;\n"
     "    for (int i=0;i<32;i++){ char q=(char)W[woff+2+i]; acc += X[xoff+i]*scale*float(q); }\n"
     "  }\n"
     "  O[mi*N+ni]=acc;\n"
     "}\n"
     // Cooperative M=1 probe. The five K-quant types gained 2.21x-6.01x from giving a
     // whole SIMD group to one output row instead of one thread, because at M=1 only
     // N threads have work. Q8_0 uses the SAME one-thread-per-row dispatch, so the
     // occupancy argument applies to it too — but its dequant is nearly free (one
     // int8 multiply, no bit unpacking), so it may already be memory-bound where the
     // K-quants were not. This kernel exists to settle that by measurement.
     //
     // Split is the simplest possible: lane L takes element L of every 32-weight
     // block, so each lane walks nb blocks and the arithmetic per element is
     // byte-for-byte the scalar kernel's. Only the summation order differs.
     "kernel void qmatmul_q8_0_cooperative(device const float* X [[buffer(0)]],\n"
     "                                     device const uchar* W [[buffer(1)]],\n"
     "                                     device float* O [[buffer(2)]],\n"
     "                                     constant int* P [[buffer(3)]],\n"
     "                                     uint3 group [[threadgroup_position_in_grid]],\n"
     "                                     ushort lane [[thread_index_in_simdgroup]],\n"
     "                                     ushort simdgroup [[simdgroup_index_in_threadgroup]]) {\n"
     "  constexpr short simdgroupsPerThreadgroup=2;\n"
     "  int M=P[0], K=P[1], N=P[2], mi=(int)group.y, nb=K/32;\n"
     "  int ni=(int)group.x*simdgroupsPerThreadgroup+(int)simdgroup;\n"
     "  if (mi>=M || ni>=N) return;\n"
     "  int rowBytes=nb*34; int woffRow=ni*rowBytes;\n"
     "  float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){\n"
     "    int woff=woffRow+b*34;\n"
     "    ushort raw=(ushort)W[woff] | ((ushort)W[woff+1]<<8);\n"
     "    float scale=float(as_type<half>(raw));\n"
     "    int xoff=mi*K+b*32;\n"
     "    char q=(char)W[woff+2+lane]; acc += X[xoff+lane]*scale*float(q);\n"
     "  }\n"
     "  float total=simd_sum(acc);\n"
     "  if (lane==0) O[mi*N+ni]=total;\n"
     "}\n"
     // Each eight-lane team reads a Q8_0 block once for all input rows.
     // Both the block header and signed payload have two-byte alignment.
     "constant ushort q8Rows [[function_constant(0)]];\n"
     "kernel void qmatmul_q8_0_rows(device const float4* X [[buffer(0)]],\n"
     "                              device const uchar* W [[buffer(1)]],\n"
     "                              device float* O [[buffer(2)]],\n"
     "                              constant int* P [[buffer(3)]],\n"
     "                              uint3 group [[threadgroup_position_in_grid]],\n"
     "                              ushort lane [[thread_index_in_simdgroup]],\n"
     "                              ushort simdgroup [[simdgroup_index_in_threadgroup]]) {\n"
     "  uint row = group.x * 2 + simdgroup;\n"
     "  uint k = P[1], n = P[2], blocks = k / 32;\n"
     "  if (row >= n) return;\n"
     "  device const uchar* weights = W + size_t(row) * blocks * 34;\n"
     "  uint chunk = lane % 8;\n"
     "  float sums[16] = {};\n"
     "  for (uint block = lane / 8; block < blocks; block += 4) {\n"
     "    device const uchar* w = weights + block * 34;\n"
     "    float scale = float(*reinterpret_cast<device const half*>(w));\n"
     "    device const char2* q = reinterpret_cast<device const char2*>(w + 2 + 4 * chunk);\n"
     "    float4 values = float4(float2(q[0]), float2(q[1]));\n"
     "    uint col = block * 8 + chunk;\n"
     "    #pragma clang loop unroll(full)\n"
     "    for (ushort m = 0; m < q8Rows; m++) sums[m] += dot(X[m * (k / 4) + col], values) * scale;\n"
     "  }\n"
     "  #pragma clang loop unroll(full)\n"
     "  for (ushort m = 0; m < q8Rows; m++) {\n"
     "    float sum = simd_sum(sums[m]);\n"
     "    if (lane == 0) O[m * n + row] = sum;\n"
     "  }\n"
     "}\n";

static id<MTLComputePipelineState> gQMatMulQ8 = nil;
static id<MTLComputePipelineState> gQMatMulQ8Cooperative = nil;
static id<MTLLibrary> gQMatMulQ8RowsLibrary;
static int gQMatMulQ8UseCooperative = 1;
static int gQMatMulQ8CooperativeSupported = 0;

static int ensure_qmatmul_q8(void) {
    if (gQMatMulQ8 != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kQMatMulQ8Source options:nil error:&err];
    if (lib == nil) return -6;
    id<MTLFunction> fn = [lib newFunctionWithName:@"qmatmul_q8_0"];
    if (fn == nil) return -6;
    gQMatMulQ8 = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    id<MTLFunction> coop = [lib newFunctionWithName:@"qmatmul_q8_0_cooperative"];
    if (coop != nil) {
        gQMatMulQ8Cooperative = [gDevice newComputePipelineStateWithFunction:coop error:&err];
        gQMatMulQ8CooperativeSupported = gQMatMulQ8Cooperative != nil &&
            gQMatMulQ8Cooperative.threadExecutionWidth == 32 &&
            gQMatMulQ8Cooperative.maxTotalThreadsPerThreadgroup >= 64;
    }
    if (gQMatMulQ8CooperativeSupported && [gDevice.name isEqualToString:@"Apple M2 Pro"])
        gQMatMulQ8RowsLibrary = lib;
    return gQMatMulQ8 != nil ? 0 : -6;
}

int mtl_q8_0_cooperative_set(int on) {
    int prev = gQMatMulQ8UseCooperative;
    gQMatMulQ8UseCooperative = on ? 1 : 0;
    return prev;
}

static int q8_0_cooperative_enabled(void) {
    return gQMatMulQ8UseCooperative && gQMatMulQ8CooperativeSupported;
}

static id<MTLComputePipelineState> q8_rows_pipeline(uint16_t rows) {
    static dispatch_once_t init[15];
    static id<MTLComputePipelineState> pipelines[15];
    unsigned index = rows - 1;
    dispatch_once(&init[index], ^{
        MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
        [values setConstantValue:&rows type:MTLDataTypeUShort atIndex:0];
        id<MTLFunction> fn = [gQMatMulQ8RowsLibrary newFunctionWithName:@"qmatmul_q8_0_rows"
                                                       constantValues:values error:NULL];
        if (fn) pipelines[index] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    id<MTLComputePipelineState> pipe = pipelines[index];
    return pipe.threadExecutionWidth == 32 && pipe.maxTotalThreadsPerThreadgroup >= 64 ? pipe : nil;
}

static id<MTLComputePipelineState> q8_cooperative_pipeline(int M, int K, int N, int* gridRows) {
    if (gQMatMulQ8RowsLibrary && M >= 1 && M <= 15 && K >= (M == 1 ? 2048 : 1024) && N >= 256) {
        id<MTLComputePipelineState> pipe = q8_rows_pipeline(M);
        if (pipe) {
            *gridRows = 1;
            return pipe;
        }
    }
    return gQMatMulQ8Cooperative;
}

static bool encode_short_quant_matrix(void *rec, id<MTLCommandBuffer> cmd, id<MTLBuffer> x, id<MTLBuffer> weights,
    NSUInteger weightOffset, id<MTLBuffer> out, int m, int k, int n, int qt);

int mtl_qmatmul_q8_0(const float* X, const unsigned char* W, float* O, int M, int K, int N) {
    if (ensure_init() != 0) return -1;
    if (ensure_qmatmul_q8() != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        int nb = K / 32;
        size_t xLen = (size_t)M * K * sizeof(float);
        size_t wLen = (size_t)N * nb * 34;
        size_t oLen = (size_t)M * N * sizeof(float);

        id<MTLBuffer> xb = pool_in(X, xLen);
        id<MTLBuffer> wb = pool_in(W, wLen);
        id<MTLBuffer> ob = pool_buf(oLen);
        int P[3] = {M, K, N};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        if (xb == nil || wb == nil || ob == nil || pb == nil) return -2;

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        const int cooperative = M <= gCoopMaxM && q8_0_cooperative_enabled();
        if (!cooperative || !encode_short_quant_matrix(NULL, cmd, xb, wb, 0, ob, M, K, N, 8)) {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            int gridRows = M;
            id<MTLComputePipelineState> pipe = cooperative ? q8_cooperative_pipeline(M, K, N, &gridRows) : gQMatMulQ8;
            [enc setComputePipelineState:pipe];
            [enc setBuffer:xb offset:0 atIndex:0];
            [enc setBuffer:wb offset:0 atIndex:1];
            [enc setBuffer:ob offset:0 atIndex:2];
            [enc setBuffer:pb offset:0 atIndex:3];
            if (cooperative) {
                [enc dispatchThreadgroups:MTLSizeMake((N + 1)/2, gridRows, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                int total = M * N;
                NSUInteger tg = pipe.maxTotalThreadsPerThreadgroup;
                if ((NSUInteger)total < tg) tg = (NSUInteger)total;
                [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            }
            [enc endEncoding];
        }
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(O, ob.contents, oLen);
        return 0;
    }
}

// Q4_0 quantized matmul (§T166): mirrors qmatmul_q8_0 with 18-byte blocks (f16 scale + 16 bytes of
// 32 packed 4-bit nibbles). Per block: low nibble of byte i → element i, high nibble → element i+16,
// value = d·(nibble−8) (exactly matching gguf dequantQ4_0). One thread per output (mi,ni).
static NSString* const kQMatMulQ4_0Source =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void qmatmul_q4_0(device const float* X [[buffer(0)]],\n"
     "                         device const uchar* W [[buffer(1)]],\n"
     "                         device float* O [[buffer(2)]],\n"
     "                         constant int* P [[buffer(3)]],\n"
     "                         uint gid [[thread_position_in_grid]]) {\n"
     "  int M=P[0], K=P[1], N=P[2];\n"
     "  if ((int)gid >= M*N) return;\n"
     "  int mi=gid/N, ni=gid%N;\n"
     "  int nb=K/32; int rowBytes=nb*18; int woffRow=ni*rowBytes;\n"
     "  float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){\n"
     "    int woff=woffRow+b*18;\n"
     "    ushort raw=(ushort)W[woff] | ((ushort)W[woff+1]<<8);\n"
     "    float d=float(as_type<half>(raw));\n"
     "    int xoff=mi*K+b*32;\n"
     "    for (int i=0;i<16;i++){ uchar q=W[woff+2+i];\n"
     "      float lo=float((int)(q & 0x0F) - 8); float hi=float((int)(q >> 4) - 8);\n"
     "      acc += X[xoff+i]*d*lo + X[xoff+i+16]*d*hi; }\n"
     "  }\n"
     "  O[mi*N+ni]=acc;\n"
     "}\n"
     // Cooperative M=1 variant, the last format to get one. Same occupancy fix as the
     // five K-quants and Q8_0: one SIMD group owns an output row instead of one
     // thread, so N threads at M=1 becomes N*32.
     //
     // Four lanes decode a block and reuse its input segment across two channels.
     "kernel void qmatmul_q4_0_cooperative(device const float *X [[buffer(0)]],\n"
     "    device const uchar *W [[buffer(1)]], device float *O [[buffer(2)]],\n"
     "    constant int *P [[buffer(3)]], uint3 group [[threadgroup_position_in_grid]],\n"
     "    ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {\n"
     "    int K=P[1], N=P[2], row=group.y, col=4*group.x+2*simd;\n"
     "    if (row>=P[0] || col>=N) return;\n"
     "    int blocks=K/32, offset=4*(lane%4);\n"
     "    device const uchar *weights=W+ulong(col)*blocks*18;\n"
     "    device const float *input=X+ulong(row)*K+offset;\n"
     "    // An odd output count reuses the first row for the unused second channel.\n"
     "    int nextChannel=(col+1<N) ? blocks : 0;\n"
     "    float2 sum=0.0f;\n"
     "    for (int block=lane/4; block<blocks; block+=8) {\n"
     "        device const float4 *x=(device const float4*)(input+block*32);\n"
     "        float4 lowX=x[0], highX=x[4];\n"
     "        #pragma clang loop unroll(full)\n"
     "        for (int channel=0; channel<2; channel++) {\n"
     "            device const uchar *w=weights+(channel*nextChannel+block)*18;\n"
     "            float scale=*(device const half*)w;\n"
     "            uchar4 packed=*(device const packed_uchar4*)(w+2+offset);\n"
     "            float4 low=float4(packed&15)-8.0f, high=float4(packed>>4)-8.0f;\n"
     "            sum[channel]=fma(scale,dot(lowX,low)+dot(highX,high),sum[channel]);\n"
     "        }\n"
     "    }\n"
     "    float2 total=float2(simd_sum(sum.x),simd_sum(sum.y));\n"
     "    if (lane==0) {\n"
     "        O[ulong(row)*N+col]=total.x;\n"
     "        if (col+1<N) O[ulong(row)*N+col+1]=total.y;\n"
     "    }\n"
     "}\n";

static id<MTLComputePipelineState> gQMatMulQ4_0 = nil;
static id<MTLComputePipelineState> gQMatMulQ4_0Cooperative = nil;
static int gQMatMulQ4_0UseCooperative = 1;
static int gQMatMulQ4_0CooperativeSupported = 0;

static int ensure_qmatmul_q4_0(void) {
    if (gQMatMulQ4_0 != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kQMatMulQ4_0Source options:nil error:&err];
    if (lib == nil) return -6;
    id<MTLFunction> fn = [lib newFunctionWithName:@"qmatmul_q4_0"];
    if (fn == nil) return -6;
    gQMatMulQ4_0 = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    id<MTLFunction> coop = [lib newFunctionWithName:@"qmatmul_q4_0_cooperative"];
    if (coop != nil) {
        gQMatMulQ4_0Cooperative = [gDevice newComputePipelineStateWithFunction:coop error:&err];
        gQMatMulQ4_0CooperativeSupported = gQMatMulQ4_0Cooperative != nil &&
            gQMatMulQ4_0Cooperative.threadExecutionWidth == 32 &&
            gQMatMulQ4_0Cooperative.maxTotalThreadsPerThreadgroup >= 64;
    }
    return gQMatMulQ4_0 != nil ? 0 : -6;
}

int mtl_q4_0_cooperative_set(int on) {
    int prev = gQMatMulQ4_0UseCooperative;
    gQMatMulQ4_0UseCooperative = on ? 1 : 0;
    return prev;
}

static int q4_0_cooperative_enabled(void) {
    return gQMatMulQ4_0UseCooperative && gQMatMulQ4_0CooperativeSupported;
}

int mtl_qmatmul_q4_0(const float* X, const unsigned char* W, float* O, int M, int K, int N) {
    if (ensure_init() != 0) return -1;
    if (ensure_qmatmul_q4_0() != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        int nb = K / 32;
        size_t xLen = (size_t)M * K * sizeof(float);
        size_t wLen = (size_t)N * nb * 18;
        size_t oLen = (size_t)M * N * sizeof(float);

        id<MTLBuffer> xb = pool_in(X, xLen);
        id<MTLBuffer> wb = pool_in(W, wLen);
        id<MTLBuffer> ob = pool_buf(oLen);
        int P[3] = {M, K, N};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        if (xb == nil || wb == nil || ob == nil || pb == nil) return -2;

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        const int cooperative = M <= gCoopMaxM && q4_0_cooperative_enabled();
        id<MTLComputePipelineState> pipe = cooperative ? gQMatMulQ4_0Cooperative : gQMatMulQ4_0;
        [enc setComputePipelineState:pipe];
        [enc setBuffer:xb offset:0 atIndex:0];
        [enc setBuffer:wb offset:0 atIndex:1];
        [enc setBuffer:ob offset:0 atIndex:2];
        [enc setBuffer:pb offset:0 atIndex:3];
        if (cooperative) {
            [enc dispatchThreadgroups:MTLSizeMake((N + 3)/4, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            int total = M * N;
            NSUInteger tg = pipe.maxTotalThreadsPerThreadgroup;
            if ((NSUInteger)total < tg) tg = (NSUInteger)total;
            [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(O, ob.contents, oLen);
        return 0;
    }
}

// Q4_1 quantized matmul: the affine sibling of Q4_0. Every 20-byte block stores f16 d, f16 m,
// then 16 bytes whose low/high nibbles encode elements i/i+16. Values reconstruct as d*q+m.
static NSString* const kQMatMulQ4_1Source =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void qmatmul_q4_1(device const float* X [[buffer(0)]],\n"
     "                         device const uchar* W [[buffer(1)]],\n"
     "                         device float* O [[buffer(2)]],\n"
     "                         constant int* P [[buffer(3)]],\n"
     "                         uint gid [[thread_position_in_grid]]) {\n"
     "  int M=P[0], K=P[1], N=P[2];\n"
     "  if ((int)gid >= M*N) return;\n"
     "  int mi=gid/N, ni=gid%N, nb=K/32, rowBytes=(K/32)*20;\n"
     "  int woffRow=ni*rowBytes; float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){\n"
     "    int woff=woffRow+b*20;\n"
     "    ushort rawD=(ushort)W[woff] | ((ushort)W[woff+1]<<8);\n"
     "    ushort rawM=(ushort)W[woff+2] | ((ushort)W[woff+3]<<8);\n"
     "    float d=float(as_type<half>(rawD)), m=float(as_type<half>(rawM));\n"
     "    int xoff=mi*K+b*32;\n"
     "    for (int i=0;i<16;i++){ uchar q=W[woff+4+i];\n"
     "      float lo=d*float(q & 0x0F)+m, hi=d*float(q >> 4)+m;\n"
     "      acc += X[xoff+i]*lo + X[xoff+i+16]*hi; }\n"
     "  }\n"
     "  O[mi*N+ni]=acc;\n"
     "}\n"
     // Two SIMD groups own two output rows. The 32 lanes map directly to the split-half nibble
     // layout, preserving one compressed-byte load per pair of lanes and fixing M=1 occupancy.
     "kernel void qmatmul_q4_1_cooperative(device const float* X [[buffer(0)]],\n"
     "                                     device const uchar* W [[buffer(1)]],\n"
     "                                     device float* O [[buffer(2)]],\n"
     "                                     constant int* P [[buffer(3)]],\n"
     "                                     uint3 group [[threadgroup_position_in_grid]],\n"
     "                                     ushort lane [[thread_index_in_simdgroup]],\n"
     "                                     ushort simdgroup [[simdgroup_index_in_threadgroup]]) {\n"
     "  constexpr short simdgroupsPerThreadgroup=2;\n"
     "  int M=P[0], K=P[1], N=P[2], mi=(int)group.y, nb=K/32;\n"
     "  int ni=(int)group.x*simdgroupsPerThreadgroup+(int)simdgroup;\n"
     "  if (mi>=M || ni>=N) return;\n"
     "  int rowBytes=nb*20, woffRow=ni*rowBytes;\n"
     "  short byteIdx=lane%16, hiNib=lane/16; float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){\n"
     "    int woff=woffRow+b*20;\n"
     "    ushort rawD=(ushort)W[woff] | ((ushort)W[woff+1]<<8);\n"
     "    ushort rawM=(ushort)W[woff+2] | ((ushort)W[woff+3]<<8);\n"
     "    float d=float(as_type<half>(rawD)), m=float(as_type<half>(rawM));\n"
     "    uchar packed=W[woff+4+byteIdx];\n"
     "    float q=(hiNib==0)?float(packed & 0x0F):float(packed >> 4);\n"
     "    acc += X[mi*K+b*32+byteIdx+hiNib*16]*(d*q+m);\n"
     "  }\n"
     "  float total=simd_sum(acc);\n"
     "  if (lane==0) O[mi*N+ni]=total;\n"
     "}\n";

static id<MTLComputePipelineState> gQMatMulQ4_1 = nil;
static id<MTLComputePipelineState> gQMatMulQ4_1Cooperative = nil;
static int gQMatMulQ4_1UseCooperative = 1;
static int gQMatMulQ4_1CooperativeSupported = 0;

static int ensure_qmatmul_q4_1(void) {
    if (gQMatMulQ4_1 != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kQMatMulQ4_1Source options:nil error:&err];
    if (lib == nil) return -6;
    id<MTLFunction> fn = [lib newFunctionWithName:@"qmatmul_q4_1"];
    if (fn == nil) return -6;
    gQMatMulQ4_1 = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    id<MTLFunction> coop = [lib newFunctionWithName:@"qmatmul_q4_1_cooperative"];
    if (coop != nil) {
        gQMatMulQ4_1Cooperative = [gDevice newComputePipelineStateWithFunction:coop error:&err];
        gQMatMulQ4_1CooperativeSupported = gQMatMulQ4_1Cooperative != nil &&
            gQMatMulQ4_1Cooperative.threadExecutionWidth == 32 &&
            gQMatMulQ4_1Cooperative.maxTotalThreadsPerThreadgroup >= 64;
    }
    return gQMatMulQ4_1 != nil ? 0 : -6;
}

int mtl_q4_1_cooperative_set(int on) {
    int prev = gQMatMulQ4_1UseCooperative;
    gQMatMulQ4_1UseCooperative = on ? 1 : 0;
    return prev;
}

static int q4_1_cooperative_enabled(void) {
    return gQMatMulQ4_1UseCooperative && gQMatMulQ4_1CooperativeSupported;
}

int mtl_qmatmul_q4_1(const float* X, const unsigned char* W, float* O, int M, int K, int N) {
    if (ensure_init() != 0) return -1;
    if (ensure_qmatmul_q4_1() != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        int nb = K / 32;
        size_t xLen = (size_t)M * K * sizeof(float);
        size_t wLen = (size_t)N * nb * 20;
        size_t oLen = (size_t)M * N * sizeof(float);

        id<MTLBuffer> xb = pool_in(X, xLen);
        id<MTLBuffer> wb = pool_in(W, wLen);
        id<MTLBuffer> ob = pool_buf(oLen);
        int P[3] = {M, K, N};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        if (xb == nil || wb == nil || ob == nil || pb == nil) return -2;

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        const int cooperative = M <= gCoopMaxM && q4_1_cooperative_enabled();
        id<MTLComputePipelineState> pipe = cooperative ? gQMatMulQ4_1Cooperative : gQMatMulQ4_1;
        [enc setComputePipelineState:pipe];
        [enc setBuffer:xb offset:0 atIndex:0];
        [enc setBuffer:wb offset:0 atIndex:1];
        [enc setBuffer:ob offset:0 atIndex:2];
        [enc setBuffer:pb offset:0 atIndex:3];
        if (cooperative) {
            [enc dispatchThreadgroups:MTLSizeMake((N + 1)/2, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            int total = M * N;
            NSUInteger tg = pipe.maxTotalThreadsPerThreadgroup;
            if ((NSUInteger)total < tg) tg = (NSUInteger)total;
            [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(O, ob.contents, oLen);
        return 0;
    }
}

// IQ4_NL quantized matmul. Every 18-byte block stores f16 d followed by 16 split-half nibble
// bytes. Nibbles select ggml's nonlinear kvalues_iq4nl codebook rather than an affine grid.
static NSString* const kQMatMulIQ4NLSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "constant float iq4nl_values[16] = {-127.0f,-104.0f,-83.0f,-65.0f,-49.0f,-35.0f,-22.0f,-10.0f,1.0f,13.0f,25.0f,38.0f,53.0f,69.0f,89.0f,113.0f};\n"
     "kernel void qmatmul_iq4_nl(device const float* X [[buffer(0)]],\n"
     "                            device const uchar* W [[buffer(1)]],\n"
     "                            device float* O [[buffer(2)]],\n"
     "                            constant int* P [[buffer(3)]],\n"
     "                            uint gid [[thread_position_in_grid]]) {\n"
     "  int M=P[0], K=P[1], N=P[2];\n"
     "  if ((int)gid >= M*N) return;\n"
     "  int mi=gid/N, ni=gid%N, nb=K/32, rowBytes=nb*18;\n"
     "  int woffRow=ni*rowBytes; float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){\n"
     "    int woff=woffRow+b*18;\n"
     "    ushort rawD=(ushort)W[woff] | ((ushort)W[woff+1]<<8);\n"
     "    float d=float(as_type<half>(rawD)); int xoff=mi*K+b*32;\n"
     "    for (int i=0;i<16;i++){ uchar q=W[woff+2+i];\n"
     "      float lo=d*iq4nl_values[q & 0x0F], hi=d*iq4nl_values[q >> 4];\n"
     "      acc += X[xoff+i]*lo + X[xoff+i+16]*hi; }\n"
     "  }\n"
     "  O[mi*N+ni]=acc;\n"
     "}\n"
     // Two SIMD groups own two output rows; each lane decodes one codebook value per block.
     "kernel void qmatmul_iq4_nl_cooperative(device const float* X [[buffer(0)]],\n"
     "                                        device const uchar* W [[buffer(1)]],\n"
     "                                        device float* O [[buffer(2)]],\n"
     "                                        constant int* P [[buffer(3)]],\n"
     "                                        uint3 group [[threadgroup_position_in_grid]],\n"
     "                                        ushort lane [[thread_index_in_simdgroup]],\n"
     "                                        ushort simdgroup [[simdgroup_index_in_threadgroup]]) {\n"
     "  constexpr short simdgroupsPerThreadgroup=2;\n"
     "  int M=P[0], K=P[1], N=P[2], mi=(int)group.y, nb=K/32;\n"
     "  int ni=(int)group.x*simdgroupsPerThreadgroup+(int)simdgroup;\n"
     "  if (mi>=M || ni>=N) return;\n"
     "  int rowBytes=nb*18, woffRow=ni*rowBytes;\n"
     "  short byteIdx=lane%16, hiNib=lane/16; float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){\n"
     "    int woff=woffRow+b*18;\n"
     "    ushort rawD=(ushort)W[woff] | ((ushort)W[woff+1]<<8);\n"
     "    float d=float(as_type<half>(rawD)); uchar packed=W[woff+2+byteIdx];\n"
     "    ushort code=(hiNib==0)?(ushort)(packed & 0x0F):(ushort)(packed >> 4);\n"
     "    acc += X[mi*K+b*32+byteIdx+hiNib*16]*(d*iq4nl_values[code]);\n"
     "  }\n"
     "  float total=simd_sum(acc);\n"
     "  if (lane==0) O[mi*N+ni]=total;\n"
     "}\n";

static id<MTLComputePipelineState> gQMatMulIQ4NL = nil;
static id<MTLComputePipelineState> gQMatMulIQ4NLCooperative = nil;
static int gQMatMulIQ4NLUseCooperative = 1;
static int gQMatMulIQ4NLCooperativeSupported = 0;

static int ensure_qmatmul_iq4_nl(void) {
    if (gQMatMulIQ4NL != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kQMatMulIQ4NLSource options:nil error:&err];
    if (lib == nil) return -6;
    id<MTLFunction> fn = [lib newFunctionWithName:@"qmatmul_iq4_nl"];
    if (fn == nil) return -6;
    gQMatMulIQ4NL = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    id<MTLFunction> coop = [lib newFunctionWithName:@"qmatmul_iq4_nl_cooperative"];
    if (coop != nil) {
        gQMatMulIQ4NLCooperative = [gDevice newComputePipelineStateWithFunction:coop error:&err];
        gQMatMulIQ4NLCooperativeSupported = gQMatMulIQ4NLCooperative != nil &&
            gQMatMulIQ4NLCooperative.threadExecutionWidth == 32 &&
            gQMatMulIQ4NLCooperative.maxTotalThreadsPerThreadgroup >= 64;
    }
    return gQMatMulIQ4NL != nil ? 0 : -6;
}

int mtl_iq4_nl_cooperative_set(int on) {
    int prev = gQMatMulIQ4NLUseCooperative;
    gQMatMulIQ4NLUseCooperative = on ? 1 : 0;
    return prev;
}

static int iq4_nl_cooperative_enabled(void) {
    return gQMatMulIQ4NLUseCooperative && gQMatMulIQ4NLCooperativeSupported;
}

int mtl_qmatmul_iq4_nl(const float* X, const unsigned char* W, float* O, int M, int K, int N) {
    if (ensure_init() != 0) return -1;
    if (ensure_qmatmul_iq4_nl() != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        int nb = K / 32;
        size_t xLen = (size_t)M * K * sizeof(float);
        size_t wLen = (size_t)N * nb * 18;
        size_t oLen = (size_t)M * N * sizeof(float);
        id<MTLBuffer> xb = pool_in(X, xLen);
        id<MTLBuffer> wb = pool_in(W, wLen);
        id<MTLBuffer> ob = pool_buf(oLen);
        int P[3] = {M, K, N};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        if (xb == nil || wb == nil || ob == nil || pb == nil) return -2;
        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        const int cooperative = M <= gCoopMaxM && iq4_nl_cooperative_enabled();
        id<MTLComputePipelineState> pipe = cooperative ? gQMatMulIQ4NLCooperative : gQMatMulIQ4NL;
        [enc setComputePipelineState:pipe];
        [enc setBuffer:xb offset:0 atIndex:0];
        [enc setBuffer:wb offset:0 atIndex:1];
        [enc setBuffer:ob offset:0 atIndex:2];
        [enc setBuffer:pb offset:0 atIndex:3];
        if (cooperative) {
            [enc dispatchThreadgroups:MTLSizeMake((N + 1)/2, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            int total = M * N;
            NSUInteger tg = pipe.maxTotalThreadsPerThreadgroup;
            if ((NSUInteger)total < tg) tg = (NSUInteger)total;
            [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        memcpy(O, ob.contents, oLen);
        return 0;
    }
}

// IQ4_XS quantized matmul. Every 136-byte super-block stores f16 d, eight signed
// 6-bit sub-scales, and eight 32-value groups indexing the IQ4 nonlinear codebook.
static NSString* const kQMatMulIQ4XSSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "constant float iq4xs_values[16] = {-127.0f,-104.0f,-83.0f,-65.0f,-49.0f,-35.0f,-22.0f,-10.0f,1.0f,13.0f,25.0f,38.0f,53.0f,69.0f,89.0f,113.0f};\n"
     "kernel void qmatmul_iq4_xs(device const float* X [[buffer(0)]],\n"
     "                            device const uchar* W [[buffer(1)]],\n"
     "                            device float* O [[buffer(2)]],\n"
     "                            constant int* P [[buffer(3)]],\n"
     "                            uint gid [[thread_position_in_grid]]) {\n"
     "  int M=P[0], K=P[1], N=P[2];\n"
     "  if ((int)gid >= M*N) return;\n"
     "  int mi=(int)gid/N, ni=(int)gid%N, nb=K/256, rowBytes=nb*136;\n"
     "  int woffRow=ni*rowBytes; float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){\n"
     "    int woff=woffRow+b*136;\n"
     "    ushort rawD=(ushort)W[woff] | ((ushort)W[woff+1]<<8);\n"
     "    float d=float(as_type<half>(rawD));\n"
     "    ushort scalesH=(ushort)W[woff+2] | ((ushort)W[woff+3]<<8);\n"
     "    for (int sb=0;sb<8;sb++){\n"
     "      ushort scalesL=(ushort)W[woff+4+sb/2];\n"
     "      ushort sl=(scalesL >> ((sb & 1)*4)) & 0x0F;\n"
     "      ushort sh=(scalesH >> (sb*2)) & 0x03;\n"
     "      float scale=d*float((int)(sl | (sh<<4))-32);\n"
     "      int qoff=woff+8+sb*16, xoff=mi*K+b*256+sb*32;\n"
     "      for (int i=0;i<16;i++){ uchar q=W[qoff+i];\n"
     "        acc += X[xoff+i]*(scale*iq4xs_values[q & 0x0F]);\n"
     "        acc += X[xoff+i+16]*(scale*iq4xs_values[q >> 4]); }\n"
     "    }\n"
     "  }\n"
     "  O[mi*N+ni]=acc;\n"
     "}\n"
     // Two SIMD groups own two output rows. Each lane decodes one weight from each sub-block.
     "kernel void qmatmul_iq4_xs_cooperative(device const float* X [[buffer(0)]],\n"
     "                                        device const uchar* W [[buffer(1)]],\n"
     "                                        device float* O [[buffer(2)]],\n"
     "                                        constant int* P [[buffer(3)]],\n"
     "                                        uint3 group [[threadgroup_position_in_grid]],\n"
     "                                        ushort lane [[thread_index_in_simdgroup]],\n"
     "                                        ushort simdgroup [[simdgroup_index_in_threadgroup]]) {\n"
     "  constexpr short simdgroupsPerThreadgroup=2;\n"
     "  int M=P[0], K=P[1], N=P[2], mi=(int)group.y, nb=K/256;\n"
     "  int ni=(int)group.x*simdgroupsPerThreadgroup+(int)simdgroup;\n"
     "  if (mi>=M || ni>=N) return;\n"
     "  int rowBytes=nb*136, woffRow=ni*rowBytes;\n"
     "  short byteIdx=lane%16, hiNib=lane/16; float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){\n"
     "    int woff=woffRow+b*136;\n"
     "    ushort rawD=(ushort)W[woff] | ((ushort)W[woff+1]<<8);\n"
     "    float d=float(as_type<half>(rawD));\n"
     "    ushort scalesH=(ushort)W[woff+2] | ((ushort)W[woff+3]<<8);\n"
     "    for (int sb=0;sb<8;sb++){\n"
     "      ushort scalesL=(ushort)W[woff+4+sb/2];\n"
     "      ushort sl=(scalesL >> ((sb & 1)*4)) & 0x0F;\n"
     "      ushort sh=(scalesH >> (sb*2)) & 0x03;\n"
     "      float scale=d*float((int)(sl | (sh<<4))-32);\n"
     "      uchar packed=W[woff+8+sb*16+byteIdx];\n"
     "      ushort code=(hiNib==0)?(ushort)(packed & 0x0F):(ushort)(packed >> 4);\n"
     "      int xi=mi*K+b*256+sb*32+byteIdx+hiNib*16;\n"
     "      acc += X[xi]*(scale*iq4xs_values[code]);\n"
     "    }\n"
     "  }\n"
     "  float total=simd_sum(acc);\n"
     "  if (lane==0) O[mi*N+ni]=total;\n"
     "}\n";

static id<MTLComputePipelineState> gQMatMulIQ4XS = nil;
static id<MTLComputePipelineState> gQMatMulIQ4XSCooperative = nil;
static int gQMatMulIQ4XSUseCooperative = 1;
static int gQMatMulIQ4XSCooperativeSupported = 0;

static int ensure_qmatmul_iq4_xs(void) {
    if (gQMatMulIQ4XS != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kQMatMulIQ4XSSource options:nil error:&err];
    if (lib == nil) return -6;
    id<MTLFunction> fn = [lib newFunctionWithName:@"qmatmul_iq4_xs"];
    if (fn == nil) return -6;
    gQMatMulIQ4XS = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    id<MTLFunction> coop = [lib newFunctionWithName:@"qmatmul_iq4_xs_cooperative"];
    if (coop != nil) {
        gQMatMulIQ4XSCooperative = [gDevice newComputePipelineStateWithFunction:coop error:&err];
        gQMatMulIQ4XSCooperativeSupported = gQMatMulIQ4XSCooperative != nil &&
            gQMatMulIQ4XSCooperative.threadExecutionWidth == 32 &&
            gQMatMulIQ4XSCooperative.maxTotalThreadsPerThreadgroup >= 64;
    }
    return gQMatMulIQ4XS != nil ? 0 : -6;
}

int mtl_iq4_xs_cooperative_set(int on) {
    int prev = gQMatMulIQ4XSUseCooperative;
    gQMatMulIQ4XSUseCooperative = on ? 1 : 0;
    return prev;
}

static int iq4_xs_cooperative_enabled(void) {
    return gQMatMulIQ4XSUseCooperative && gQMatMulIQ4XSCooperativeSupported;
}

int mtl_qmatmul_iq4_xs(const float* X, const unsigned char* W, float* O, int M, int K, int N) {
    if (ensure_init() != 0) return -1;
    if (ensure_qmatmul_iq4_xs() != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        int nb = K / 256;
        size_t xLen = (size_t)M * K * sizeof(float);
        size_t wLen = (size_t)N * nb * 136;
        size_t oLen = (size_t)M * N * sizeof(float);
        id<MTLBuffer> xb = pool_in(X, xLen);
        id<MTLBuffer> wb = pool_in(W, wLen);
        id<MTLBuffer> ob = pool_buf(oLen);
        int P[3] = {M, K, N};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        if (xb == nil || wb == nil || ob == nil || pb == nil) return -2;
        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        const int cooperative = M <= gCoopMaxM && iq4_xs_cooperative_enabled();
        id<MTLComputePipelineState> pipe = cooperative ? gQMatMulIQ4XSCooperative : gQMatMulIQ4XS;
        [enc setComputePipelineState:pipe];
        [enc setBuffer:xb offset:0 atIndex:0];
        [enc setBuffer:wb offset:0 atIndex:1];
        [enc setBuffer:ob offset:0 atIndex:2];
        [enc setBuffer:pb offset:0 atIndex:3];
        if (cooperative) {
            [enc dispatchThreadgroups:MTLSizeMake((N + 1)/2, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            int total = M * N;
            NSUInteger tg = gQMatMulIQ4XS.maxTotalThreadsPerThreadgroup;
            if ((NSUInteger)total < tg) tg = (NSUInteger)total;
            [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        memcpy(O, ob.contents, oLen);
        return 0;
    }
}

static id<MTLBuffer> gIQDecodeGrids[7], gIQPrefillGrids[7];
static NSString *iqGridSource;

void mtl_set_iq_grid_source(const char *source, size_t length) {
    if ([gDevice supportsFamily:MTLGPUFamilyApple7])
        iqGridSource = [[NSString alloc] initWithBytes:source length:length encoding:NSUTF8StringEncoding];
}

static id<MTLLibrary> iq_grid_library(void) {
    static dispatch_once_t init;
    static id<MTLLibrary> library;
    if (!iqGridSource) return nil;
    dispatch_once(&init, ^{
        library = [gDevice newLibraryWithSource:iqGridSource options:nil error:NULL];
    });
    return library;
}

static int iq_grid_format(int type) {
    switch (type) {
        case 16: return 0;
        case 17: return 1;
        case 18: return 2;
        case 19: return 3;
        case 21: return 4;
        case 22: return 5;
        case 29: return 6;
        default: return -1;
    }
}

static void upload_iq_grid_layouts(int type, const uint8_t *grid, int count) {
    if (!iqGridSource || count <= 0 || count % 4) return;
    const int index = iq_grid_format(type);
    // Prefill reads the compact bytes directly. Decode stages the half
    // values in threadgroup memory and shares the input permutation.
    gIQPrefillGrids[index] = [gDevice newBufferWithBytes:grid length:(NSUInteger)count
                                               options:MTLResourceStorageModeShared];
    id<MTLBuffer> buffer = [gDevice newBufferWithLength:(NSUInteger)count * sizeof(__fp16)
                                             options:MTLResourceStorageModeShared];
    if (!buffer) return;
    __fp16 *out = buffer.contents;
    const int lanes[] = {0, 2, 1, 3};
    for (int i = 0; i < count; i += 4)
        for (int j = 0; j < 4; ++j)
            out[i + j] = (__fp16)grid[i + lanes[j]];
    gIQDecodeGrids[index] = buffer;
}

static void upload_iq_grid_bytes(int type, const float *grid, int count) {
    if (!iqGridSource || count <= 0 || count > 4096) return;
    uint8_t bytes[4096];
    for (int i = 0; i < count; ++i) {
        float integral = roundf(grid[i]);
        if (!(integral >= 0 && integral <= 255 && fabsf(grid[i] - integral) <= 1e-4f)) return;
        bytes[i] = (uint8_t)integral;
    }
    upload_iq_grid_layouts(type, bytes, count);
}

// Shared exact-grid IQ1 family. IQ1_S and IQ1_M use the same 2048x8 ternary
// codebook, retained as one packed ushort per row in a 4 KiB immutable buffer.
// Their wire parsers and cooperative selectors stay independent.
static NSString* const kQMatMulIQ1Source =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "inline uint iq1_u16(device const uchar* W, int off) { return (uint)W[off] | ((uint)W[off+1]<<8); }\n"
     "inline float iq1_dot8(device const float* x, ushort packed, float delta) {\n"
     "  float sum=0.0f; for (uint i=0;i<8;i++){ uint code=((uint)packed>>(2*i))&3u; sum += x[i]*(float(code)-1.0f+delta); } return sum;\n"
     "}\n"
     "kernel void qmatmul_iq1_s(device const float* X [[buffer(0)]],\n"
     "                            device const uchar* W [[buffer(1)]],\n"
     "                            device float* O [[buffer(2)]],\n"
     "                            constant int* P [[buffer(3)]],\n"
     "                            device const ushort* G [[buffer(4)]],\n"
     "                            uint gid [[thread_position_in_grid]]) {\n"
     "  int M=P[0],K=P[1],N=P[2]; if ((int)gid>=M*N) return;\n"
     "  int mi=(int)gid/N,ni=(int)gid%N,nb=K/256,row=ni*nb*50; float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){ int base=row+b*50; float d=float(as_type<half>((ushort)iq1_u16(W,base)));\n"
     "    for (int group=0;group<8;group++){ uint qh=iq1_u16(W,base+34+group*2);\n"
     "      float dl=d*float(2u*((qh>>12)&7u)+1u),delta=(qh&0x8000u)?-0.125f:0.125f;\n"
     "      for (int j=0;j<4;j++){ uint idx=(uint)W[base+2+group*4+j] | (((qh>>(3*j))&7u)<<8);\n"
     "        int xoff=mi*K+b*256+group*32+j*8; acc += dl*iq1_dot8(X+xoff,G[idx],delta);\n"
     "      }\n"
     "    }\n"
     "  } O[mi*N+ni]=acc;\n"
     "}\n"
     "kernel void qmatmul_iq1_s_cooperative(device const float* X [[buffer(0)]],\n"
     "                                        device const uchar* W [[buffer(1)]],\n"
     "                                        device float* O [[buffer(2)]],\n"
     "                                        constant int* P [[buffer(3)]],\n"
     "                                        device const ushort* G [[buffer(4)]],\n"
     "                                        uint3 tg [[threadgroup_position_in_grid]],\n"
     "                                        ushort lane [[thread_index_in_simdgroup]],\n"
     "                                        ushort simdgroup [[simdgroup_index_in_threadgroup]]) {\n"
     "  constexpr short groupsPerTG=2; int M=P[0],K=P[1],N=P[2],mi=(int)tg.y,nb=K/256;\n"
     "  int ni=(int)tg.x*groupsPerTG+(int)simdgroup; if (mi>=M || ni>=N) return;\n"
     "  int group=(int)lane>>2,j=(int)lane&3,row=ni*nb*50; float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){ int base=row+b*50; float d=float(as_type<half>((ushort)iq1_u16(W,base)));\n"
     "    uint qh=iq1_u16(W,base+34+group*2),idx=(uint)W[base+2+group*4+j] | (((qh>>(3*j))&7u)<<8);\n"
     "    float dl=d*float(2u*((qh>>12)&7u)+1u),delta=(qh&0x8000u)?-0.125f:0.125f;\n"
     "    int xoff=mi*K+b*256+group*32+j*8; acc += dl*iq1_dot8(X+xoff,G[idx],delta);\n"
     "  } float total=simd_sum(acc); if (lane==0) O[mi*N+ni]=total;\n"
     "}\n"
     "kernel void qmatmul_iq1_m(device const float* X [[buffer(0)]],\n"
     "                            device const uchar* W [[buffer(1)]],\n"
     "                            device float* O [[buffer(2)]],\n"
     "                            constant int* P [[buffer(3)]],\n"
     "                            device const ushort* G [[buffer(4)]],\n"
     "                            uint gid [[thread_position_in_grid]]) {\n"
     "  int M=P[0],K=P[1],N=P[2]; if ((int)gid>=M*N) return;\n"
     "  int mi=(int)gid/N,ni=(int)gid%N,nb=K/256,row=ni*nb*56; float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){ int base=row+b*56; uint sw0=iq1_u16(W,base+48),sw1=iq1_u16(W,base+50);\n"
     "    uint sw2=iq1_u16(W,base+52),sw3=iq1_u16(W,base+54);\n"
     "    uint dbits=(sw0>>12)|((sw1>>12)<<4)|((sw2>>12)<<8)|((sw3>>12)<<12); float d=float(as_type<half>((ushort)dbits));\n"
     "    for (int i=0;i<32;i++){ uint sw=i<8?sw0:(i<16?sw1:(i<24?sw2:sw3)); uint sc=(sw>>(3*((i>>1)&3)))&7u;\n"
     "      uint nib=((uint)W[base+32+(i>>1)]>>(4*(i&1)))&0xfu,idx=(uint)W[base+i]|((nib&7u)<<8);\n"
     "      float dl=d*float(2u*sc+1u),delta=(nib&8u)?-0.125f:0.125f; int xoff=mi*K+b*256+i*8;\n"
     "      acc += dl*iq1_dot8(X+xoff,G[idx],delta);\n"
     "    }\n"
     "  } O[mi*N+ni]=acc;\n"
     "}\n"
     "kernel void qmatmul_iq1_m_cooperative(device const float* X [[buffer(0)]],\n"
     "                                        device const uchar* W [[buffer(1)]],\n"
     "                                        device float* O [[buffer(2)]],\n"
     "                                        constant int* P [[buffer(3)]],\n"
     "                                        device const ushort* G [[buffer(4)]],\n"
     "                                        uint3 tg [[threadgroup_position_in_grid]],\n"
     "                                        ushort lane [[thread_index_in_simdgroup]],\n"
     "                                        ushort simdgroup [[simdgroup_index_in_threadgroup]]) {\n"
     "  constexpr short groupsPerTG=2; int M=P[0],K=P[1],N=P[2],mi=(int)tg.y,nb=K/256;\n"
     "  int ni=(int)tg.x*groupsPerTG+(int)simdgroup; if (mi>=M || ni>=N) return;\n"
     "  int i=(int)lane,row=ni*nb*56; float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){ int base=row+b*56; uint sw0=iq1_u16(W,base+48),sw1=iq1_u16(W,base+50);\n"
     "    uint sw2=iq1_u16(W,base+52),sw3=iq1_u16(W,base+54);\n"
     "    uint dbits=(sw0>>12)|((sw1>>12)<<4)|((sw2>>12)<<8)|((sw3>>12)<<12); float d=float(as_type<half>((ushort)dbits));\n"
     "    uint sw=i<8?sw0:(i<16?sw1:(i<24?sw2:sw3)),sc=(sw>>(3*((i>>1)&3)))&7u;\n"
     "    uint nib=((uint)W[base+32+(i>>1)]>>(4*(i&1)))&0xfu,idx=(uint)W[base+i]|((nib&7u)<<8);\n"
     "    float dl=d*float(2u*sc+1u),delta=(nib&8u)?-0.125f:0.125f; int xoff=mi*K+b*256+i*8;\n"
     "    acc += dl*iq1_dot8(X+xoff,G[idx],delta);\n"
     "  } float total=simd_sum(acc); if (lane==0) O[mi*N+ni]=total;\n"
     "}\n";

static id<MTLComputePipelineState> gQMatMulIQ1S = nil;
static id<MTLComputePipelineState> gQMatMulIQ1SCooperative = nil;
static id<MTLComputePipelineState> gQMatMulIQ1M = nil;
static id<MTLComputePipelineState> gQMatMulIQ1MCooperative = nil;
static id<MTLBuffer> gIQ1Grid = nil;
static int gQMatMulIQ1SUseCooperative = 1;
static int gQMatMulIQ1MUseCooperative = 1;
static int gQMatMulIQ1SCooperativeSupported = 0;
static int gQMatMulIQ1MCooperativeSupported = 0;

int mtl_iq1_grid_upload(const unsigned short* grid, int count) {
    if (ensure_init() != 0) return -1;
    if (grid == NULL || count != 2048) return -2;
    if (gIQ1Grid != nil) return 0;
    @autoreleasepool {
        gIQ1Grid = [gDevice newBufferWithBytes:grid length:(size_t)count*sizeof(unsigned short)
                                           options:MTLResourceStorageModeShared];
        if (gIQ1Grid == nil) return -3;
    }
    if (iqGridSource) {
        id<MTLBuffer> buffer = [gDevice newBufferWithLength:(NSUInteger)count * 8
                                                 options:MTLResourceStorageModeShared];
        if (buffer) {
            uint8_t *out = buffer.contents;
            for (int i = 0; i < count; ++i)
                for (int lane = 0; lane < 8; ++lane)
                    out[8 * i + lane] = ((grid[i] >> (2 * lane)) & 3) << 3;
            gIQDecodeGrids[iq_grid_format(19)] = buffer;
            gIQDecodeGrids[iq_grid_format(29)] = buffer;
        }
    }
    return 0;
}

static int ensure_qmatmul_iq1(void) {
    if (gQMatMulIQ1S != nil && gQMatMulIQ1M != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kQMatMulIQ1Source options:nil error:&err];
    if (lib == nil) {
        fprintf(stderr, "metal: IQ1 shader failed to build: %s\n", err ? [[err localizedDescription] UTF8String] : "?");
        return -6;
    }
    id<MTLFunction> s = [lib newFunctionWithName:@"qmatmul_iq1_s"];
    id<MTLFunction> sCoop = [lib newFunctionWithName:@"qmatmul_iq1_s_cooperative"];
    id<MTLFunction> m = [lib newFunctionWithName:@"qmatmul_iq1_m"];
    id<MTLFunction> mCoop = [lib newFunctionWithName:@"qmatmul_iq1_m_cooperative"];
    if (s == nil || m == nil) return -6;
    gQMatMulIQ1S = [gDevice newComputePipelineStateWithFunction:s error:&err];
    gQMatMulIQ1M = [gDevice newComputePipelineStateWithFunction:m error:&err];
    if (sCoop != nil) gQMatMulIQ1SCooperative = [gDevice newComputePipelineStateWithFunction:sCoop error:&err];
    if (mCoop != nil) gQMatMulIQ1MCooperative = [gDevice newComputePipelineStateWithFunction:mCoop error:&err];
    gQMatMulIQ1SCooperativeSupported = gQMatMulIQ1SCooperative != nil &&
        gQMatMulIQ1SCooperative.threadExecutionWidth == 32 &&
        gQMatMulIQ1SCooperative.maxTotalThreadsPerThreadgroup >= 64;
    gQMatMulIQ1MCooperativeSupported = gQMatMulIQ1MCooperative != nil &&
        gQMatMulIQ1MCooperative.threadExecutionWidth == 32 &&
        gQMatMulIQ1MCooperative.maxTotalThreadsPerThreadgroup >= 64;
    return gQMatMulIQ1S != nil && gQMatMulIQ1M != nil ? 0 : -6;
}

int mtl_iq1_s_cooperative_set(int on) {
    int previous = gQMatMulIQ1SUseCooperative;
    gQMatMulIQ1SUseCooperative = on ? 1 : 0;
    return previous;
}

int mtl_iq1_m_cooperative_set(int on) {
    int previous = gQMatMulIQ1MUseCooperative;
    gQMatMulIQ1MUseCooperative = on ? 1 : 0;
    return previous;
}

static int iq1_s_cooperative_enabled(void) {
    return gQMatMulIQ1SUseCooperative && gQMatMulIQ1SCooperativeSupported;
}

static int iq1_m_cooperative_enabled(void) {
    return gQMatMulIQ1MUseCooperative && gQMatMulIQ1MCooperativeSupported;
}

static int mtl_qmatmul_iq1(const float* X, const unsigned char* W, float* O,
                           int M, int K, int N, int qtype) {
    if (ensure_init() != 0) return -1;
    if (ensure_qmatmul_iq1() != 0) return -6;
    if (gIQ1Grid == nil) return -8;
    OP_BEGIN;
    @autoreleasepool {
        int blocks = K/256, blockBytes = qtype == 19 ? 50 : 56;
        size_t xLen = (size_t)M*K*sizeof(float), wLen = (size_t)N*blocks*blockBytes;
        size_t oLen = (size_t)M*N*sizeof(float);
        id<MTLBuffer> xb = pool_in(X, xLen), wb = pool_in(W, wLen), ob = pool_buf(oLen);
        int P[3] = {M,K,N}; id<MTLBuffer> pb = pool_in(P, sizeof(P));
        if (xb == nil || wb == nil || ob == nil || pb == nil) return -2;
        int cooperative = M <= gCoopMaxM && (qtype == 19 ? iq1_s_cooperative_enabled() : iq1_m_cooperative_enabled());
        id<MTLComputePipelineState> pipe = qtype == 19
            ? (cooperative ? gQMatMulIQ1SCooperative : gQMatMulIQ1S)
            : (cooperative ? gQMatMulIQ1MCooperative : gQMatMulIQ1M);
        id<MTLCommandBuffer> cmd = [gQueue commandBuffer]; if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pipe]; [enc setBuffer:xb offset:0 atIndex:0];
        [enc setBuffer:wb offset:0 atIndex:1]; [enc setBuffer:ob offset:0 atIndex:2];
        [enc setBuffer:pb offset:0 atIndex:3]; [enc setBuffer:gIQ1Grid offset:0 atIndex:4];
        if (cooperative) {
            [enc dispatchThreadgroups:MTLSizeMake((N+1)/2,M,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        } else {
            int total=M*N; NSUInteger tg=pipe.maxTotalThreadsPerThreadgroup;
            if ((NSUInteger)total<tg) tg=(NSUInteger)total;
            [enc dispatchThreads:MTLSizeMake(total,1,1) threadsPerThreadgroup:MTLSizeMake(tg,1,1)];
        }
        [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        memcpy(O, ob.contents, oLen); return 0;
    }
}

int mtl_qmatmul_iq1_s(const float* X, const unsigned char* W, float* O, int M, int K, int N) {
    return mtl_qmatmul_iq1(X, W, O, M, K, N, 19);
}

int mtl_qmatmul_iq1_m(const float* X, const unsigned char* W, float* O, int M, int K, int N) {
    return mtl_qmatmul_iq1(X, W, O, M, K, N, 29);
}

// Shared exact-grid IQ2 family. The IQ2_XXS, IQ2_XS, and IQ2_S codebooks are
// reconstructed once through format/gguf and retained in immutable Metal buffers.
// IQ2_S packs its 1024x8 three-value grid into 2 KiB; every scalar control and
// cooperative production kernel binds its matching grid at buffer(4).
static NSString* const kQMatMulIQ2Source =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "inline uint iq2_signs(uint index) { return index | ((popcount(index)&1u)<<7); }\n"
     "inline float iq2_signed(float value, uint signs, uint bit) { return ((signs>>bit)&1u) ? -value : value; }\n"
     "kernel void qmatmul_iq2_xxs(device const float* X [[buffer(0)]],\n"
     "                             device const uchar* W [[buffer(1)]],\n"
     "                             device float* O [[buffer(2)]],\n"
     "                             constant int* P [[buffer(3)]],\n"
     "                             device const float* G [[buffer(4)]],\n"
     "                             uint gid [[thread_position_in_grid]]) {\n"
     "  int M=P[0],K=P[1],N=P[2]; if ((int)gid>=M*N) return;\n"
     "  int mi=(int)gid/N,ni=(int)gid%N,nb=K/256,row=ni*nb*66; float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){ int base=row+b*66;\n"
     "    ushort rd=(ushort)W[base] | ((ushort)W[base+1]<<8); float d=float(as_type<half>(rd));\n"
     "    for (int pair=0;pair<8;pair++){ int po=base+2+pair*8,so=po+4;\n"
     "      uint sg=(uint)W[so] | ((uint)W[so+1]<<8) | ((uint)W[so+2]<<16) | ((uint)W[so+3]<<24);\n"
     "      float db=d*(0.5f+(float)(sg>>28))*0.25f;\n"
     "      for (int group=0;group<4;group++){ uint idx=(uint)W[po+group];\n"
     "        uint signs=iq2_signs((sg>>(7*group))&0x7fu); int xoff=mi*K+b*256+pair*32+group*8;\n"
     "        for (uint lane=0;lane<8;lane++) acc += X[xoff+(int)lane]*iq2_signed(db*G[idx*8+lane],signs,lane);\n"
     "      }\n"
     "    }\n"
     "  } O[mi*N+ni]=acc;\n"
     "}\n"
     "kernel void qmatmul_iq2_xxs_cooperative(device const float* X [[buffer(0)]],\n"
     "                                         device const uchar* W [[buffer(1)]],\n"
     "                                         device float* O [[buffer(2)]],\n"
     "                                         constant int* P [[buffer(3)]],\n"
     "                                         device const float* G [[buffer(4)]],\n"
     "                                         uint3 tg [[threadgroup_position_in_grid]],\n"
     "                                         ushort lane [[thread_index_in_simdgroup]],\n"
     "                                         ushort simdgroup [[simdgroup_index_in_threadgroup]]) {\n"
     "  constexpr short groupsPerTG=2; int M=P[0],K=P[1],N=P[2],mi=(int)tg.y,nb=K/256;\n"
     "  int ni=(int)tg.x*groupsPerTG+(int)simdgroup; if (mi>=M || ni>=N) return;\n"
     "  int pair=(int)lane/4,group=(int)lane&3,row=ni*nb*66; float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){ int base=row+b*66,po=base+2+pair*8,so=po+4;\n"
     "    ushort rd=(ushort)W[base] | ((ushort)W[base+1]<<8); float d=float(as_type<half>(rd));\n"
     "    uint sg=(uint)W[so] | ((uint)W[so+1]<<8) | ((uint)W[so+2]<<16) | ((uint)W[so+3]<<24);\n"
     "    float db=d*(0.5f+(float)(sg>>28))*0.25f; uint idx=(uint)W[po+group];\n"
     "    uint signs=iq2_signs((sg>>(7*group))&0x7fu); int xoff=mi*K+b*256+pair*32+group*8;\n"
     "    for (uint i=0;i<8;i++) acc += X[xoff+(int)i]*iq2_signed(db*G[idx*8+i],signs,i);\n"
     "  } float total=simd_sum(acc); if (lane==0) O[mi*N+ni]=total;\n"
     "}\n"
     "kernel void qmatmul_iq2_xs(device const float* X [[buffer(0)]],\n"
     "                            device const uchar* W [[buffer(1)]],\n"
     "                            device float* O [[buffer(2)]],\n"
     "                            constant int* P [[buffer(3)]],\n"
     "                            device const float* G [[buffer(4)]],\n"
     "                            uint gid [[thread_position_in_grid]]) {\n"
     "  int M=P[0],K=P[1],N=P[2]; if ((int)gid>=M*N) return;\n"
     "  int mi=(int)gid/N,ni=(int)gid%N,nb=K/256,row=ni*nb*74; float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){ int base=row+b*74;\n"
     "    ushort rd=(ushort)W[base] | ((ushort)W[base+1]<<8); float d=float(as_type<half>(rd));\n"
     "    for (int group=0;group<32;group++){ int qo=base+2+group*2;\n"
     "      uint code=(uint)W[qo] | ((uint)W[qo+1]<<8),scaleIndex=(uint)group/2;\n"
     "      uint packed=(uint)W[base+66+scaleIndex/2],scale=(packed>>((scaleIndex&1u)*4))&0x0fu;\n"
     "      float db=d*(0.5f+(float)scale)*0.25f; uint idx=code&0x1ffu,signs=iq2_signs(code>>9);\n"
     "      int xoff=mi*K+b*256+group*8;\n"
     "      for (uint lane=0;lane<8;lane++) acc += X[xoff+(int)lane]*iq2_signed(db*G[idx*8+lane],signs,lane);\n"
     "    }\n"
     "  } O[mi*N+ni]=acc;\n"
     "}\n"
     "kernel void qmatmul_iq2_xs_cooperative(device const float* X [[buffer(0)]],\n"
     "                                        device const uchar* W [[buffer(1)]],\n"
     "                                        device float* O [[buffer(2)]],\n"
     "                                        constant int* P [[buffer(3)]],\n"
     "                                        device const float* G [[buffer(4)]],\n"
     "                                        uint3 tg [[threadgroup_position_in_grid]],\n"
     "                                        ushort lane [[thread_index_in_simdgroup]],\n"
     "                                        ushort simdgroup [[simdgroup_index_in_threadgroup]]) {\n"
     "  constexpr short groupsPerTG=2; int M=P[0],K=P[1],N=P[2],mi=(int)tg.y,nb=K/256;\n"
     "  int ni=(int)tg.x*groupsPerTG+(int)simdgroup; if (mi>=M || ni>=N) return;\n"
     "  int group=(int)lane,row=ni*nb*74; float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){ int base=row+b*74,qo=base+2+group*2;\n"
     "    ushort rd=(ushort)W[base] | ((ushort)W[base+1]<<8); float d=float(as_type<half>(rd));\n"
     "    uint code=(uint)W[qo] | ((uint)W[qo+1]<<8),scaleIndex=(uint)group/2;\n"
     "    uint packed=(uint)W[base+66+scaleIndex/2],scale=(packed>>((scaleIndex&1u)*4))&0x0fu;\n"
     "    float db=d*(0.5f+(float)scale)*0.25f; uint idx=code&0x1ffu,signs=iq2_signs(code>>9);\n"
     "    int xoff=mi*K+b*256+group*8;\n"
     "    for (uint i=0;i<8;i++) acc += X[xoff+(int)i]*iq2_signed(db*G[idx*8+i],signs,i);\n"
     "  } float total=simd_sum(acc); if (lane==0) O[mi*N+ni]=total;\n"
     "}\n"
     "inline float iq2s_grid_value(ushort packed, uint lane) {\n"
     "  uint code=((uint)packed>>(2*lane))&3u; return float(8u+17u*code+(code>>1));\n"
     "}\n"
     "kernel void qmatmul_iq2_s(device const float* X [[buffer(0)]],\n"
     "                           device const uchar* W [[buffer(1)]],\n"
     "                           device float* O [[buffer(2)]],\n"
     "                           constant int* P [[buffer(3)]],\n"
     "                           device const ushort* G [[buffer(4)]],\n"
     "                           uint gid [[thread_position_in_grid]]) {\n"
     "  int M=P[0],K=P[1],N=P[2]; if ((int)gid>=M*N) return;\n"
     "  int mi=(int)gid/N,ni=(int)gid%N,nb=K/256,row=ni*nb*82; float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){ int base=row+b*82;\n"
     "    ushort rd=(ushort)W[base] | ((ushort)W[base+1]<<8); float d=float(as_type<half>(rd));\n"
     "    for (int group=0;group<32;group++){ uint high=((uint)W[base+66+group/4]>>(2*(group&3)))&3u;\n"
     "      uint idx=(uint)W[base+2+group] | (high<<8),signs=(uint)W[base+34+group];\n"
     "      uint packedScale=(uint)W[base+74+group/4],scale=(packedScale>>((group&2)*2))&0x0fu;\n"
     "      float db=d*(0.5f+(float)scale)*0.25f; ushort grid=G[idx]; int xoff=mi*K+b*256+group*8;\n"
     "      for (uint lane=0;lane<8;lane++) acc += X[xoff+(int)lane]*iq2_signed(db*iq2s_grid_value(grid,lane),signs,lane);\n"
     "    }\n"
     "  } O[mi*N+ni]=acc;\n"
     "}\n"
     "kernel void qmatmul_iq2_s_cooperative(device const float* X [[buffer(0)]],\n"
     "                                       device const uchar* W [[buffer(1)]],\n"
     "                                       device float* O [[buffer(2)]],\n"
     "                                       constant int* P [[buffer(3)]],\n"
     "                                       device const ushort* G [[buffer(4)]],\n"
     "                                       uint3 tg [[threadgroup_position_in_grid]],\n"
     "                                       ushort lane [[thread_index_in_simdgroup]],\n"
     "                                       ushort simdgroup [[simdgroup_index_in_threadgroup]]) {\n"
     "  constexpr short groupsPerTG=2; int M=P[0],K=P[1],N=P[2],mi=(int)tg.y,nb=K/256;\n"
     "  int ni=(int)tg.x*groupsPerTG+(int)simdgroup; if (mi>=M || ni>=N) return;\n"
     "  int group=(int)lane,row=ni*nb*82; float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){ int base=row+b*82;\n"
     "    ushort rd=(ushort)W[base] | ((ushort)W[base+1]<<8); float d=float(as_type<half>(rd));\n"
     "    uint high=((uint)W[base+66+group/4]>>(2*(group&3)))&3u;\n"
     "    uint idx=(uint)W[base+2+group] | (high<<8),signs=(uint)W[base+34+group];\n"
     "    uint packedScale=(uint)W[base+74+group/4],scale=(packedScale>>((group&2)*2))&0x0fu;\n"
     "    float db=d*(0.5f+(float)scale)*0.25f; ushort grid=G[idx]; int xoff=mi*K+b*256+group*8;\n"
     "    for (uint i=0;i<8;i++) acc += X[xoff+(int)i]*iq2_signed(db*iq2s_grid_value(grid,i),signs,i);\n"
     "  } float total=simd_sum(acc); if (lane==0) O[mi*N+ni]=total;\n"
     "}\n";

static id<MTLComputePipelineState> gQMatMulIQ2XXS = nil;
static id<MTLComputePipelineState> gQMatMulIQ2XXSCooperative = nil;
static id<MTLComputePipelineState> gQMatMulIQ2XS = nil;
static id<MTLComputePipelineState> gQMatMulIQ2XSCooperative = nil;
static id<MTLComputePipelineState> gQMatMulIQ2S = nil;
static id<MTLComputePipelineState> gQMatMulIQ2SCooperative = nil;
static id<MTLBuffer> gIQ2XXSGrid = nil;
static id<MTLBuffer> gIQ2XSGrid = nil;
static id<MTLBuffer> gIQ2SGrid = nil;
static int gQMatMulIQ2XXSUseCooperative = 1;
static int gQMatMulIQ2XSUseCooperative = 1;
static int gQMatMulIQ2SUseCooperative = 1;
static int gQMatMulIQ2XXSCooperativeSupported = 0;
static int gQMatMulIQ2XSCooperativeSupported = 0;
static int gQMatMulIQ2SCooperativeSupported = 0;

int mtl_iq2_grid_upload(int qtype, const float* grid, int count) {
    if (ensure_init() != 0) return -1;
    const int expected = qtype == 16 ? 256*8 : (qtype == 17 ? 512*8 : 0);
    if (grid == NULL || count != expected) return -2;
    if ((qtype == 16 && gIQ2XXSGrid != nil) || (qtype == 17 && gIQ2XSGrid != nil)) return 0;
    @autoreleasepool {
        id<MTLBuffer> buf = [gDevice newBufferWithBytes:grid length:(size_t)count*sizeof(float)
                                                 options:MTLResourceStorageModeShared];
        if (buf == nil) return -3;
        if (qtype == 16) gIQ2XXSGrid = buf;
        else gIQ2XSGrid = buf;
    }
    upload_iq_grid_bytes(qtype, grid, count);
    return 0;
}

int mtl_iq2_s_grid_upload(const unsigned short* grid, int count) {
    if (ensure_init() != 0) return -1;
    if (grid == NULL || count != 1024) return -2;
    if (gIQ2SGrid != nil) return 0;
    @autoreleasepool {
        gIQ2SGrid = [gDevice newBufferWithBytes:grid length:(size_t)count*sizeof(unsigned short)
                                           options:MTLResourceStorageModeShared];
        if (gIQ2SGrid == nil) return -3;
    }
    if (!iqGridSource) return 0;
    uint8_t expanded[8192];
    for (int i = 0; i < count; ++i)
        for (int j = 0; j < 8; ++j) {
            uint16_t code = (grid[i] >> (2 * j)) & 3;
            expanded[8 * i + j] = 8 + 17 * code + (code >> 1);
        }
    upload_iq_grid_layouts(22, expanded, sizeof(expanded));
    return 0;
}

static int ensure_qmatmul_iq2(void) {
    if (gQMatMulIQ2XXS != nil && gQMatMulIQ2XS != nil && gQMatMulIQ2S != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kQMatMulIQ2Source options:nil error:&err];
    if (lib == nil) {
        fprintf(stderr, "metal: IQ2 shader failed to build: %s\n", err ? [[err localizedDescription] UTF8String] : "?");
        return -6;
    }
    id<MTLFunction> xxs = [lib newFunctionWithName:@"qmatmul_iq2_xxs"];
    id<MTLFunction> xxsCoop = [lib newFunctionWithName:@"qmatmul_iq2_xxs_cooperative"];
    id<MTLFunction> xs = [lib newFunctionWithName:@"qmatmul_iq2_xs"];
    id<MTLFunction> xsCoop = [lib newFunctionWithName:@"qmatmul_iq2_xs_cooperative"];
    id<MTLFunction> s = [lib newFunctionWithName:@"qmatmul_iq2_s"];
    id<MTLFunction> sCoop = [lib newFunctionWithName:@"qmatmul_iq2_s_cooperative"];
    if (xxs == nil || xs == nil || s == nil) return -6;
    gQMatMulIQ2XXS = [gDevice newComputePipelineStateWithFunction:xxs error:&err];
    gQMatMulIQ2XS = [gDevice newComputePipelineStateWithFunction:xs error:&err];
    gQMatMulIQ2S = [gDevice newComputePipelineStateWithFunction:s error:&err];
    if (xxsCoop != nil) gQMatMulIQ2XXSCooperative = [gDevice newComputePipelineStateWithFunction:xxsCoop error:&err];
    if (xsCoop != nil) gQMatMulIQ2XSCooperative = [gDevice newComputePipelineStateWithFunction:xsCoop error:&err];
    if (sCoop != nil) gQMatMulIQ2SCooperative = [gDevice newComputePipelineStateWithFunction:sCoop error:&err];
    gQMatMulIQ2XXSCooperativeSupported = gQMatMulIQ2XXSCooperative != nil &&
        gQMatMulIQ2XXSCooperative.threadExecutionWidth == 32 &&
        gQMatMulIQ2XXSCooperative.maxTotalThreadsPerThreadgroup >= 64;
    gQMatMulIQ2XSCooperativeSupported = gQMatMulIQ2XSCooperative != nil &&
        gQMatMulIQ2XSCooperative.threadExecutionWidth == 32 &&
        gQMatMulIQ2XSCooperative.maxTotalThreadsPerThreadgroup >= 64;
    gQMatMulIQ2SCooperativeSupported = gQMatMulIQ2SCooperative != nil &&
        gQMatMulIQ2SCooperative.threadExecutionWidth == 32 &&
        gQMatMulIQ2SCooperative.maxTotalThreadsPerThreadgroup >= 64;
    return gQMatMulIQ2XXS != nil && gQMatMulIQ2XS != nil && gQMatMulIQ2S != nil ? 0 : -6;
}

int mtl_iq2_xxs_cooperative_set(int on) {
    int previous = gQMatMulIQ2XXSUseCooperative;
    gQMatMulIQ2XXSUseCooperative = on ? 1 : 0;
    return previous;
}

int mtl_iq2_xs_cooperative_set(int on) {
    int previous = gQMatMulIQ2XSUseCooperative;
    gQMatMulIQ2XSUseCooperative = on ? 1 : 0;
    return previous;
}

int mtl_iq2_s_cooperative_set(int on) {
    int previous = gQMatMulIQ2SUseCooperative;
    gQMatMulIQ2SUseCooperative = on ? 1 : 0;
    return previous;
}

static int iq2_xxs_cooperative_enabled(void) {
    return gQMatMulIQ2XXSUseCooperative && gQMatMulIQ2XXSCooperativeSupported;
}

static int iq2_xs_cooperative_enabled(void) {
    return gQMatMulIQ2XSUseCooperative && gQMatMulIQ2XSCooperativeSupported;
}

static int iq2_s_cooperative_enabled(void) {
    return gQMatMulIQ2SUseCooperative && gQMatMulIQ2SCooperativeSupported;
}

static int mtl_qmatmul_iq2(const float* X, const unsigned char* W, float* O,
                           int M, int K, int N, int qtype) {
    if (ensure_init() != 0) return -1;
    if (ensure_qmatmul_iq2() != 0) return -6;
    id<MTLBuffer> grid = qtype == 16 ? gIQ2XXSGrid : (qtype == 17 ? gIQ2XSGrid : (qtype == 22 ? gIQ2SGrid : nil));
    if (grid == nil) return -8;
    OP_BEGIN;
    @autoreleasepool {
        int blocks = K/256, blockBytes = qtype == 16 ? 66 : (qtype == 17 ? 74 : 82);
        size_t xLen = (size_t)M*K*sizeof(float), wLen = (size_t)N*blocks*blockBytes;
        size_t oLen = (size_t)M*N*sizeof(float);
        id<MTLBuffer> xb = pool_in(X, xLen), wb = pool_in(W, wLen), ob = pool_buf(oLen);
        int P[3] = {M,K,N}; id<MTLBuffer> pb = pool_in(P, sizeof(P));
        if (xb == nil || wb == nil || ob == nil || pb == nil) return -2;
        int cooperative = M <= gCoopMaxM && (qtype == 16 ? iq2_xxs_cooperative_enabled() :
            (qtype == 17 ? iq2_xs_cooperative_enabled() : iq2_s_cooperative_enabled()));
        id<MTLComputePipelineState> pipe = qtype == 16
            ? (cooperative ? gQMatMulIQ2XXSCooperative : gQMatMulIQ2XXS)
            : (qtype == 17 ? (cooperative ? gQMatMulIQ2XSCooperative : gQMatMulIQ2XS)
                           : (cooperative ? gQMatMulIQ2SCooperative : gQMatMulIQ2S));
        id<MTLCommandBuffer> cmd = [gQueue commandBuffer]; if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pipe]; [enc setBuffer:xb offset:0 atIndex:0];
        [enc setBuffer:wb offset:0 atIndex:1]; [enc setBuffer:ob offset:0 atIndex:2];
        [enc setBuffer:pb offset:0 atIndex:3]; [enc setBuffer:grid offset:0 atIndex:4];
        if (cooperative) {
            [enc dispatchThreadgroups:MTLSizeMake((N+1)/2,M,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        } else {
            int total=M*N; NSUInteger tg=pipe.maxTotalThreadsPerThreadgroup;
            if ((NSUInteger)total<tg) tg=(NSUInteger)total;
            [enc dispatchThreads:MTLSizeMake(total,1,1) threadsPerThreadgroup:MTLSizeMake(tg,1,1)];
        }
        [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        memcpy(O, ob.contents, oLen); return 0;
    }
}

int mtl_qmatmul_iq2_xxs(const float* X, const unsigned char* W, float* O, int M, int K, int N) {
    return mtl_qmatmul_iq2(X, W, O, M, K, N, 16);
}

int mtl_qmatmul_iq2_xs(const float* X, const unsigned char* W, float* O, int M, int K, int N) {
    return mtl_qmatmul_iq2(X, W, O, M, K, N, 17);
}

int mtl_qmatmul_iq2_s(const float* X, const unsigned char* W, float* O, int M, int K, int N) {
    return mtl_qmatmul_iq2(X, W, O, M, K, N, 22);
}

// Native ternary family. TQ1_0 expands base-243 five-trit groups plus its four
// tail groups; TQ2_0 reads the 32-lane bit-plane layout directly. Scalar kernels
// are correctness controls. Cooperative kernels give one output row to each of
// two simdgroups and balance exactly eight weights per lane per 256-value block.
static NSString* const kQMatMulTQSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "inline int tq1_trit(uchar packed, uint trit) {\n"
     "  uint mul=trit==0u?1u:(trit==1u?3u:(trit==2u?9u:(trit==3u?27u:81u)));\n"
     "  uchar q=uchar(uint(packed)*mul); return int((uint(q)*3u)>>8)-1;\n"
     "}\n"
     "inline int tq1_value(device const uchar* B, int p) {\n"
     "  if (p<160) return tq1_trit(B[p%32],uint(p/32));\n"
     "  if (p<240) { int q=p-160; return tq1_trit(B[32+q%16],uint(q/16)); }\n"
     "  int q=p-240; return tq1_trit(B[48+q%4],uint(q/4));\n"
     "}\n"
     "inline int tq2_value(device const uchar* B, int p) {\n"
     "  int inside=p%128,group=p/128,plane=inside/32,lane=inside%32;\n"
     "  return int((uint(B[group*32+lane])>>(2*plane))&3u)-1;\n"
     "}\n"
     "kernel void qmatmul_tq1_0(device const float* X [[buffer(0)]],\n"
     "                            device const uchar* W [[buffer(1)]],\n"
     "                            device float* O [[buffer(2)]],\n"
     "                            constant int* P [[buffer(3)]],\n"
     "                            uint gid [[thread_position_in_grid]]) {\n"
     "  int M=P[0],K=P[1],N=P[2]; if ((int)gid>=M*N) return;\n"
     "  int mi=(int)gid/N,ni=(int)gid%N,nb=K/256,row=ni*nb*54; float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){ int base=row+b*54; device const uchar* B=W+base;\n"
     "    ushort rd=(ushort)B[52]|((ushort)B[53]<<8); float d=float(as_type<half>(rd));\n"
     "    int xoff=mi*K+b*256; for (int p=0;p<256;p++) acc+=X[xoff+p]*(d*float(tq1_value(B,p)));\n"
     "  } O[mi*N+ni]=acc;\n"
     "}\n"
     "kernel void qmatmul_tq1_0_cooperative(device const float* X [[buffer(0)]],\n"
     "                                        device const uchar* W [[buffer(1)]],\n"
     "                                        device float* O [[buffer(2)]],\n"
     "                                        constant int* P [[buffer(3)]],\n"
     "                                        uint3 tg [[threadgroup_position_in_grid]],\n"
     "                                        ushort lane [[thread_index_in_simdgroup]],\n"
     "                                        ushort simdgroup [[simdgroup_index_in_threadgroup]]) {\n"
     "  constexpr short groupsPerTG=2; int M=P[0],K=P[1],N=P[2],mi=(int)tg.y,nb=K/256;\n"
     "  int ni=(int)tg.x*groupsPerTG+(int)simdgroup; if (mi>=M||ni>=N) return;\n"
     "  int row=ni*nb*54; float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){ int base=row+b*54; device const uchar* B=W+base;\n"
     "    ushort rd=(ushort)B[52]|((ushort)B[53]<<8); float d=float(as_type<half>(rd)); int xoff=mi*K+b*256;\n"
     "    for (int j=0;j<8;j++){ int p=(int)lane+32*j; acc+=X[xoff+p]*(d*float(tq1_value(B,p))); }\n"
     "  } float total=simd_sum(acc); if (lane==0) O[mi*N+ni]=total;\n"
     "}\n"
     "kernel void qmatmul_tq2_0(device const float* X [[buffer(0)]],\n"
     "                            device const uchar* W [[buffer(1)]],\n"
     "                            device float* O [[buffer(2)]],\n"
     "                            constant int* P [[buffer(3)]],\n"
     "                            uint gid [[thread_position_in_grid]]) {\n"
     "  int M=P[0],K=P[1],N=P[2]; if ((int)gid>=M*N) return;\n"
     "  int mi=(int)gid/N,ni=(int)gid%N,nb=K/256,row=ni*nb*66; float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){ int base=row+b*66; device const uchar* B=W+base;\n"
     "    ushort rd=(ushort)B[64]|((ushort)B[65]<<8); float d=float(as_type<half>(rd));\n"
     "    int xoff=mi*K+b*256; for (int p=0;p<256;p++) acc+=X[xoff+p]*(d*float(tq2_value(B,p)));\n"
     "  } O[mi*N+ni]=acc;\n"
     "}\n"
     "kernel void qmatmul_tq2_0_cooperative(device const float* X [[buffer(0)]],\n"
     "                                        device const uchar* W [[buffer(1)]],\n"
     "                                        device float* O [[buffer(2)]],\n"
     "                                        constant int* P [[buffer(3)]],\n"
     "                                        uint3 tg [[threadgroup_position_in_grid]],\n"
     "                                        ushort lane [[thread_index_in_simdgroup]],\n"
     "                                        ushort simdgroup [[simdgroup_index_in_threadgroup]]) {\n"
     "  constexpr short groupsPerTG=2; int M=P[0],K=P[1],N=P[2],mi=(int)tg.y,nb=K/256;\n"
     "  int ni=(int)tg.x*groupsPerTG+(int)simdgroup; if (mi>=M||ni>=N) return;\n"
     "  int row=ni*nb*66; float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){ int base=row+b*66; device const uchar* B=W+base;\n"
     "    ushort rd=(ushort)B[64]|((ushort)B[65]<<8); float d=float(as_type<half>(rd)); int xoff=mi*K+b*256;\n"
     "    for (int j=0;j<8;j++){ int p=(int)lane+32*j; acc+=X[xoff+p]*(d*float(tq2_value(B,p))); }\n"
     "  } float total=simd_sum(acc); if (lane==0) O[mi*N+ni]=total;\n"
     "}\n";

static id<MTLComputePipelineState> gQMatMulTQ1 = nil;
static id<MTLComputePipelineState> gQMatMulTQ1Cooperative = nil;
static id<MTLComputePipelineState> gQMatMulTQ2 = nil;
static id<MTLComputePipelineState> gQMatMulTQ2Cooperative = nil;
static int gQMatMulTQ1UseCooperative = 1;
static int gQMatMulTQ2UseCooperative = 1;
static int gQMatMulTQ1CooperativeSupported = 0;
static int gQMatMulTQ2CooperativeSupported = 0;

static int ensure_qmatmul_tq(void) {
    if (gQMatMulTQ1 != nil && gQMatMulTQ2 != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kQMatMulTQSource options:nil error:&err];
    if (lib == nil) {
        fprintf(stderr, "metal: TQ shader failed to build: %s\n", err ? [[err localizedDescription] UTF8String] : "?");
        return -6;
    }
    id<MTLFunction> tq1 = [lib newFunctionWithName:@"qmatmul_tq1_0"];
    id<MTLFunction> tq1Coop = [lib newFunctionWithName:@"qmatmul_tq1_0_cooperative"];
    id<MTLFunction> tq2 = [lib newFunctionWithName:@"qmatmul_tq2_0"];
    id<MTLFunction> tq2Coop = [lib newFunctionWithName:@"qmatmul_tq2_0_cooperative"];
    if (tq1 == nil || tq2 == nil) return -6;
    gQMatMulTQ1 = [gDevice newComputePipelineStateWithFunction:tq1 error:&err];
    gQMatMulTQ2 = [gDevice newComputePipelineStateWithFunction:tq2 error:&err];
    if (tq1Coop != nil) gQMatMulTQ1Cooperative = [gDevice newComputePipelineStateWithFunction:tq1Coop error:&err];
    if (tq2Coop != nil) gQMatMulTQ2Cooperative = [gDevice newComputePipelineStateWithFunction:tq2Coop error:&err];
    gQMatMulTQ1CooperativeSupported = gQMatMulTQ1Cooperative != nil &&
        gQMatMulTQ1Cooperative.threadExecutionWidth == 32 &&
        gQMatMulTQ1Cooperative.maxTotalThreadsPerThreadgroup >= 64;
    gQMatMulTQ2CooperativeSupported = gQMatMulTQ2Cooperative != nil &&
        gQMatMulTQ2Cooperative.threadExecutionWidth == 32 &&
        gQMatMulTQ2Cooperative.maxTotalThreadsPerThreadgroup >= 64;
    return gQMatMulTQ1 != nil && gQMatMulTQ2 != nil ? 0 : -6;
}

int mtl_tq1_cooperative_set(int on) {
    int previous = gQMatMulTQ1UseCooperative;
    gQMatMulTQ1UseCooperative = on ? 1 : 0;
    return previous;
}

int mtl_tq2_cooperative_set(int on) {
    int previous = gQMatMulTQ2UseCooperative;
    gQMatMulTQ2UseCooperative = on ? 1 : 0;
    return previous;
}

static int tq1_cooperative_enabled(void) {
    return gQMatMulTQ1UseCooperative && gQMatMulTQ1CooperativeSupported;
}

static int tq2_cooperative_enabled(void) {
    return gQMatMulTQ2UseCooperative && gQMatMulTQ2CooperativeSupported;
}

static int mtl_qmatmul_tq(const float* X, const unsigned char* W, float* O,
                          int M, int K, int N, int qtype) {
    if (ensure_init() != 0) return -1;
    if (ensure_qmatmul_tq() != 0) return -6;
    if (qtype != 34 && qtype != 35) return -7;
    OP_BEGIN;
    @autoreleasepool {
        int blocks = K/256, blockBytes = qtype == 34 ? 54 : 66;
        size_t xLen = (size_t)M*K*sizeof(float), wLen = (size_t)N*blocks*blockBytes;
        size_t oLen = (size_t)M*N*sizeof(float);
        id<MTLBuffer> xb = pool_in(X, xLen), wb = pool_in(W, wLen), ob = pool_buf(oLen);
        int P[3] = {M,K,N}; id<MTLBuffer> pb = pool_in(P, sizeof(P));
        if (xb == nil || wb == nil || ob == nil || pb == nil) return -2;
        int cooperative = M <= gCoopMaxM && (qtype == 34 ? tq1_cooperative_enabled() : tq2_cooperative_enabled());
        id<MTLComputePipelineState> pipe = qtype == 34
            ? (cooperative ? gQMatMulTQ1Cooperative : gQMatMulTQ1)
            : (cooperative ? gQMatMulTQ2Cooperative : gQMatMulTQ2);
        id<MTLCommandBuffer> cmd = [gQueue commandBuffer]; if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pipe]; [enc setBuffer:xb offset:0 atIndex:0];
        [enc setBuffer:wb offset:0 atIndex:1]; [enc setBuffer:ob offset:0 atIndex:2];
        [enc setBuffer:pb offset:0 atIndex:3];
        if (cooperative) {
            [enc dispatchThreadgroups:MTLSizeMake((N+1)/2,M,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        } else {
            int total=M*N; NSUInteger tg=pipe.maxTotalThreadsPerThreadgroup;
            if ((NSUInteger)total<tg) tg=(NSUInteger)total;
            [enc dispatchThreads:MTLSizeMake(total,1,1) threadsPerThreadgroup:MTLSizeMake(tg,1,1)];
        }
        [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        memcpy(O, ob.contents, oLen); return 0;
    }
}

int mtl_qmatmul_tq1_0(const float* X, const unsigned char* W, float* O, int M, int K, int N) {
    return mtl_qmatmul_tq(X, W, O, M, K, N, 34);
}

int mtl_qmatmul_tq2_0(const float* X, const unsigned char* W, float* O, int M, int K, int N) {
    return mtl_qmatmul_tq(X, W, O, M, K, N, 35);
}

// Exact GGUF Q1_0. This format receives its own compiled source and selector:
// the 128-value binary layout is unrelated to MXFP4 and has no qtype branch in
// either decode loop.
static NSString* const kQMatMulQ1Source =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void qmatmul_q1_0(device const float* X [[buffer(0)]],\n"
     "                           device const uchar* W [[buffer(1)]],\n"
     "                           device float* O [[buffer(2)]],\n"
     "                           constant int* P [[buffer(3)]],\n"
     "                           uint gid [[thread_position_in_grid]]) {\n"
     "  int M=P[0],K=P[1],N=P[2]; if ((int)gid>=M*N) return;\n"
     "  int mi=(int)gid/N,ni=(int)gid%N,nb=K/128,row=ni*nb*18; float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){ device const uchar* B=W+row+b*18;\n"
     "    ushort rd=(ushort)B[0]|((ushort)B[1]<<8); float d=float(as_type<half>(rd));\n"
     "    int xoff=mi*K+b*128; for (int p=0;p<128;p++){\n"
     "      float q=((uint(B[2+p/8])>>uint(p&7))&1u)?d:-d; acc+=X[xoff+p]*q;\n"
     "    }\n"
     "  } O[mi*N+ni]=acc;\n"
     "}\n"
     "kernel void qmatmul_q1_0_cooperative(device const float* X [[buffer(0)]],\n"
     "                                       device const uchar* W [[buffer(1)]],\n"
     "                                       device float* O [[buffer(2)]],\n"
     "                                       constant int* P [[buffer(3)]],\n"
     "                                       uint3 tg [[threadgroup_position_in_grid]],\n"
     "                                       ushort lane [[thread_index_in_simdgroup]],\n"
     "                                       ushort simdgroup [[simdgroup_index_in_threadgroup]]) {\n"
     "  constexpr short groupsPerTG=2; int M=P[0],K=P[1],N=P[2],mi=(int)tg.y,nb=K/128;\n"
     "  int ni=(int)tg.x*groupsPerTG+(int)simdgroup; if (mi>=M||ni>=N) return;\n"
     "  int row=ni*nb*18; float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){ device const uchar* B=W+row+b*18;\n"
     "    ushort rd=(ushort)B[0]|((ushort)B[1]<<8); float d=float(as_type<half>(rd)); int xoff=mi*K+b*128;\n"
     "    for (int j=0;j<4;j++){ int p=(int)lane+32*j;\n"
     "      float q=((uint(B[2+p/8])>>uint(p&7))&1u)?d:-d; acc+=X[xoff+p]*q;\n"
     "    }\n"
     "  } float total=simd_sum(acc); if (lane==0) O[mi*N+ni]=total;\n"
     "}\n";

static id<MTLComputePipelineState> gQMatMulQ1 = nil;
static id<MTLComputePipelineState> gQMatMulQ1Cooperative = nil;
static int gQMatMulQ1UseCooperative = 1;
static int gQMatMulQ1CooperativeSupported = 0;

static int ensure_qmatmul_q1(void) {
    if (gQMatMulQ1 != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kQMatMulQ1Source options:nil error:&err];
    if (lib == nil) {
        fprintf(stderr, "metal: Q1_0 shader failed to build: %s\n", err ? [[err localizedDescription] UTF8String] : "?");
        return -6;
    }
    id<MTLFunction> scalar = [lib newFunctionWithName:@"qmatmul_q1_0"];
    id<MTLFunction> cooperative = [lib newFunctionWithName:@"qmatmul_q1_0_cooperative"];
    if (scalar == nil) return -6;
    gQMatMulQ1 = [gDevice newComputePipelineStateWithFunction:scalar error:&err];
    if (cooperative != nil) gQMatMulQ1Cooperative = [gDevice newComputePipelineStateWithFunction:cooperative error:&err];
    gQMatMulQ1CooperativeSupported = gQMatMulQ1Cooperative != nil &&
        gQMatMulQ1Cooperative.threadExecutionWidth == 32 &&
        gQMatMulQ1Cooperative.maxTotalThreadsPerThreadgroup >= 64;
    return gQMatMulQ1 != nil ? 0 : -6;
}

int mtl_q1_cooperative_set(int on) {
    int previous = gQMatMulQ1UseCooperative;
    gQMatMulQ1UseCooperative = on ? 1 : 0;
    return previous;
}

static int q1_cooperative_enabled(void) {
    return gQMatMulQ1UseCooperative && gQMatMulQ1CooperativeSupported;
}

// Exact OCP MXFP4. The E8M0 conversion and split-half nibble codebook are
// compiled separately from Q1_0 so the decode loop remains branch-free by type.
static NSString* const kQMatMulMXFP4Source =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "constant float kMXFP4Values[16]={0.0f,1.0f,2.0f,3.0f,4.0f,6.0f,8.0f,12.0f,0.0f,-1.0f,-2.0f,-3.0f,-4.0f,-6.0f,-8.0f,-12.0f};\n"
     "inline float mxfp4_scale(uchar e){ uint bits=e<2?(0x00200000u<<uint(e)):((uint(e)-1u)<<23); return as_type<float>(bits); }\n"
     "inline float mxfp4_value(device const uchar* B,int p){ uchar packed=B[1+(p&15)]; uint code=p<16?(uint(packed)&15u):(uint(packed)>>4); return kMXFP4Values[code]; }\n"
     "kernel void qmatmul_mxfp4(device const float* X [[buffer(0)]],\n"
     "                            device const uchar* W [[buffer(1)]],\n"
     "                            device float* O [[buffer(2)]],\n"
     "                            constant int* P [[buffer(3)]],\n"
     "                            uint gid [[thread_position_in_grid]]) {\n"
     "  int M=P[0],K=P[1],N=P[2]; if ((int)gid>=M*N) return;\n"
     "  int mi=(int)gid/N,ni=(int)gid%N,nb=K/32,row=ni*nb*17; float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){ device const uchar* B=W+row+b*17; float d=mxfp4_scale(B[0]);\n"
     "    int xoff=mi*K+b*32; for (int p=0;p<32;p++) acc+=X[xoff+p]*(d*mxfp4_value(B,p));\n"
     "  } O[mi*N+ni]=acc;\n"
     "}\n"
     "kernel void qmatmul_mxfp4_cooperative(device const float* X [[buffer(0)]],\n"
     "                                        device const uchar* W [[buffer(1)]],\n"
     "                                        device float* O [[buffer(2)]],\n"
     "                                        constant int* P [[buffer(3)]],\n"
     "                                        uint3 tg [[threadgroup_position_in_grid]],\n"
     "                                        ushort lane [[thread_index_in_simdgroup]],\n"
     "                                        ushort simdgroup [[simdgroup_index_in_threadgroup]]) {\n"
     "  constexpr short groupsPerTG=2; int M=P[0],K=P[1],N=P[2],mi=(int)tg.y,nb=K/32;\n"
     "  int ni=(int)tg.x*groupsPerTG+(int)simdgroup; if (mi>=M||ni>=N) return;\n"
     "  int row=ni*nb*17; float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){ device const uchar* B=W+row+b*17; float d=mxfp4_scale(B[0]);\n"
     "    int p=(int)lane; acc+=X[mi*K+b*32+p]*(d*mxfp4_value(B,p));\n"
     "  } float total=simd_sum(acc); if (lane==0) O[mi*N+ni]=total;\n"
     "}\n";

static id<MTLComputePipelineState> gQMatMulMXFP4 = nil;
static id<MTLComputePipelineState> gQMatMulMXFP4Cooperative = nil;
static int gQMatMulMXFP4UseCooperative = 1;
static int gQMatMulMXFP4CooperativeSupported = 0;

static int ensure_qmatmul_mxfp4(void) {
    if (gQMatMulMXFP4 != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kQMatMulMXFP4Source options:nil error:&err];
    if (lib == nil) {
        fprintf(stderr, "metal: MXFP4 shader failed to build: %s\n", err ? [[err localizedDescription] UTF8String] : "?");
        return -6;
    }
    id<MTLFunction> scalar = [lib newFunctionWithName:@"qmatmul_mxfp4"];
    id<MTLFunction> cooperative = [lib newFunctionWithName:@"qmatmul_mxfp4_cooperative"];
    if (scalar == nil) return -6;
    gQMatMulMXFP4 = [gDevice newComputePipelineStateWithFunction:scalar error:&err];
    if (cooperative != nil) gQMatMulMXFP4Cooperative = [gDevice newComputePipelineStateWithFunction:cooperative error:&err];
    gQMatMulMXFP4CooperativeSupported = gQMatMulMXFP4Cooperative != nil &&
        gQMatMulMXFP4Cooperative.threadExecutionWidth == 32 &&
        gQMatMulMXFP4Cooperative.maxTotalThreadsPerThreadgroup >= 64;
    return gQMatMulMXFP4 != nil ? 0 : -6;
}

int mtl_mxfp4_cooperative_set(int on) {
    int previous = gQMatMulMXFP4UseCooperative;
    gQMatMulMXFP4UseCooperative = on ? 1 : 0;
    return previous;
}

static int mxfp4_cooperative_enabled(void) {
    return gQMatMulMXFP4UseCooperative && gQMatMulMXFP4CooperativeSupported;
}

// Shared submission lifecycle only; each caller supplies one already-selected,
// format-specialized pipeline and its exact block geometry.
static int mtl_qmatmul_compact(const float* X, const unsigned char* W, float* O,
                               int M, int K, int N, int blockElems, int blockBytes,
                               int cooperative, id<MTLComputePipelineState> pipe) {
    OP_BEGIN;
    @autoreleasepool {
        int blocks = K/blockElems;
        size_t xLen = (size_t)M*K*sizeof(float), wLen = (size_t)N*blocks*blockBytes;
        size_t oLen = (size_t)M*N*sizeof(float);
        id<MTLBuffer> xb = pool_in(X, xLen), wb = pool_in(W, wLen), ob = pool_buf(oLen);
        int P[3] = {M,K,N}; id<MTLBuffer> pb = pool_in(P, sizeof(P));
        if (xb == nil || wb == nil || ob == nil || pb == nil) return -2;
        id<MTLCommandBuffer> cmd = [gQueue commandBuffer]; if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pipe]; [enc setBuffer:xb offset:0 atIndex:0];
        [enc setBuffer:wb offset:0 atIndex:1]; [enc setBuffer:ob offset:0 atIndex:2];
        [enc setBuffer:pb offset:0 atIndex:3];
        if (cooperative) {
            [enc dispatchThreadgroups:MTLSizeMake((N+1)/2,M,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        } else {
            int total=M*N; NSUInteger tg=pipe.maxTotalThreadsPerThreadgroup;
            if ((NSUInteger)total<tg) tg=(NSUInteger)total;
            [enc dispatchThreads:MTLSizeMake(total,1,1) threadsPerThreadgroup:MTLSizeMake(tg,1,1)];
        }
        [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        memcpy(O, ob.contents, oLen); return 0;
    }
}

int mtl_qmatmul_q1_0(const float* X, const unsigned char* W, float* O, int M, int K, int N) {
    if (ensure_init() != 0) return -1;
    if (ensure_qmatmul_q1() != 0) return -6;
    int cooperative = M <= gCoopMaxM && q1_cooperative_enabled();
    id<MTLComputePipelineState> pipe = cooperative ? gQMatMulQ1Cooperative : gQMatMulQ1;
    return mtl_qmatmul_compact(X, W, O, M, K, N, 128, 18, cooperative, pipe);
}

int mtl_qmatmul_mxfp4(const float* X, const unsigned char* W, float* O, int M, int K, int N) {
    if (ensure_init() != 0) return -1;
    if (ensure_qmatmul_mxfp4() != 0) return -6;
    int cooperative = M <= gCoopMaxM && mxfp4_cooperative_enabled();
    id<MTLComputePipelineState> pipe = cooperative ? gQMatMulMXFP4Cooperative : gQMatMulMXFP4;
    return mtl_qmatmul_compact(X, W, O, M, K, N, 32, 17, cooperative, pipe);
}

static NSString *nvfp4Source;

void mtl_set_nvfp4_source(const char *source, size_t length) {
    nvfp4Source = [[NSString alloc] initWithBytes:source length:length encoding:NSUTF8StringEncoding];
}

static id<MTLLibrary> nvfp4_library(void) {
    static dispatch_once_t init;
    static id<MTLLibrary> lib;
    dispatch_once(&init, ^{
        NSError *err = nil;
        lib = [gDevice newLibraryWithSource:nvfp4Source options:nil error:&err];
        if (!lib) fprintf(stderr, "metal: NVFP4 shaders unavailable: %s\n", err.localizedDescription.UTF8String ?: "missing kernel library");
    });
    return lib;
}

static id<MTLComputePipelineState> nvfp4_pipeline(void) {
    static dispatch_once_t init;
    static id<MTLComputePipelineState> pipe;
    dispatch_once(&init, ^{
        id<MTLFunction> fn = [nvfp4_library() newFunctionWithName:@"qmatmul_nvfp4"];
        if (fn) pipe = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    return pipe.threadExecutionWidth == 32 && pipe.maxTotalThreadsPerThreadgroup >= 64 ? pipe : nil;
}

int mtl_qmatmul_nvfp4(const float* X, const unsigned char* W, float* O, int M, int K, int N) {
    if (ensure_init() != 0) return -1;
    id<MTLComputePipelineState> pipe = nvfp4_pipeline();
    if (!pipe) return -6;
    return mtl_qmatmul_compact(X, W, O, M, K, N, 64, 36, 1, pipe);
}

// Shared exact-grid IQ3 family. The 256x4 IQ3_XXS and 512x4 IQ3_S codebooks are
// reconstructed once through format/gguf and retained in immutable Metal buffers.
// Both scalar controls and cooperative production kernels bind the matching grid
// at buffer(4), so direct, resident, and recorder paths cannot drift.
static NSString* const kQMatMulIQ3Source =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "inline uint iq3_signs(uint index) { return index | ((popcount(index)&1u)<<7); }\n"
     "inline float iq3_signed(float value, uint signs, uint bit) { return ((signs>>bit)&1u) ? -value : value; }\n"
     "kernel void qmatmul_iq3_xxs(device const float* X [[buffer(0)]],\n"
     "                             device const uchar* W [[buffer(1)]],\n"
     "                             device float* O [[buffer(2)]],\n"
     "                             constant int* P [[buffer(3)]],\n"
     "                             device const float* G [[buffer(4)]],\n"
     "                             uint gid [[thread_position_in_grid]]) {\n"
     "  int M=P[0], K=P[1], N=P[2]; if ((int)gid>=M*N) return;\n"
     "  int mi=(int)gid/N, ni=(int)gid%N, nb=K/256, row=ni*nb*98; float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){ int base=row+b*98;\n"
     "    ushort rd=(ushort)W[base] | ((ushort)W[base+1]<<8); float d=float(as_type<half>(rd));\n"
     "    for (int g=0;g<8;g++){ int so=base+66+g*4;\n"
     "      uint sg=(uint)W[so] | ((uint)W[so+1]<<8) | ((uint)W[so+2]<<16) | ((uint)W[so+3]<<24);\n"
     "      float db=d*(0.5f+(float)(sg>>28))*0.5f;\n"
     "      for (int j=0;j<4;j++){ uint signs=iq3_signs((sg>>(7*j))&0x7fu);\n"
     "        uint i0=(uint)W[base+2+g*8+j*2], i1=(uint)W[base+3+g*8+j*2];\n"
     "        int xoff=mi*K+b*256+g*32+j*8;\n"
     "        for (uint k=0;k<4;k++){ acc += X[xoff+(int)k]*iq3_signed(db*G[i0*4+k],signs,k);\n"
     "          acc += X[xoff+4+(int)k]*iq3_signed(db*G[i1*4+k],signs,k+4); }\n"
     "      }\n"
     "    }\n"
     "  } O[mi*N+ni]=acc;\n"
     "}\n"
     "kernel void qmatmul_iq3_xxs_cooperative(device const float* X [[buffer(0)]],\n"
     "                                         device const uchar* W [[buffer(1)]],\n"
     "                                         device float* O [[buffer(2)]],\n"
     "                                         constant int* P [[buffer(3)]],\n"
     "                                         device const float* G [[buffer(4)]],\n"
     "                                         uint3 group [[threadgroup_position_in_grid]],\n"
     "                                         ushort lane [[thread_index_in_simdgroup]],\n"
     "                                         ushort simdgroup [[simdgroup_index_in_threadgroup]]) {\n"
     "  constexpr short groupsPerTG=2; int M=P[0],K=P[1],N=P[2],mi=(int)group.y,nb=K/256;\n"
     "  int ni=(int)group.x*groupsPerTG+(int)simdgroup; if (mi>=M || ni>=N) return;\n"
     "  int g=(int)lane/4, j=(int)lane&3, row=ni*nb*98; float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){ int base=row+b*98, so=base+66+g*4;\n"
     "    ushort rd=(ushort)W[base] | ((ushort)W[base+1]<<8); float d=float(as_type<half>(rd));\n"
     "    uint sg=(uint)W[so] | ((uint)W[so+1]<<8) | ((uint)W[so+2]<<16) | ((uint)W[so+3]<<24);\n"
     "    float db=d*(0.5f+(float)(sg>>28))*0.5f; uint signs=iq3_signs((sg>>(7*j))&0x7fu);\n"
     "    uint i0=(uint)W[base+2+g*8+j*2], i1=(uint)W[base+3+g*8+j*2];\n"
     "    int xoff=mi*K+b*256+g*32+j*8;\n"
     "    for (uint k=0;k<4;k++){ acc += X[xoff+(int)k]*iq3_signed(db*G[i0*4+k],signs,k);\n"
     "      acc += X[xoff+4+(int)k]*iq3_signed(db*G[i1*4+k],signs,k+4); }\n"
     "  } float total=simd_sum(acc); if (lane==0) O[mi*N+ni]=total;\n"
     "}\n"
     "kernel void qmatmul_iq3_s(device const float* X [[buffer(0)]],\n"
     "                           device const uchar* W [[buffer(1)]],\n"
     "                           device float* O [[buffer(2)]],\n"
     "                           constant int* P [[buffer(3)]],\n"
     "                           device const float* G [[buffer(4)]],\n"
     "                           uint gid [[thread_position_in_grid]]) {\n"
     "  int M=P[0],K=P[1],N=P[2]; if ((int)gid>=M*N) return;\n"
     "  int mi=(int)gid/N,ni=(int)gid%N,nb=K/256,row=ni*nb*110; float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){ int base=row+b*110;\n"
     "    ushort rd=(ushort)W[base] | ((ushort)W[base+1]<<8); float d=float(as_type<half>(rd));\n"
     "    for (int g=0;g<8;g++){ uint packedScale=(uint)W[base+106+g/2];\n"
     "      uint scale=(packedScale>>((g&1)*4))&0x0fu; float db=d*(1.0f+2.0f*(float)scale);\n"
     "      uint qh=(uint)W[base+66+g];\n"
     "      for (int j=0;j<4;j++){ uint i0=(uint)W[base+2+g*8+j*2] | (((qh>>(2*j))&1u)<<8);\n"
     "        uint i1=(uint)W[base+3+g*8+j*2] | (((qh>>(2*j+1))&1u)<<8);\n"
     "        uint signs=(uint)W[base+74+g*4+j]; int xoff=mi*K+b*256+g*32+j*8;\n"
     "        for (uint k=0;k<4;k++){ acc += X[xoff+(int)k]*iq3_signed(db*G[i0*4+k],signs,k);\n"
     "          acc += X[xoff+4+(int)k]*iq3_signed(db*G[i1*4+k],signs,k+4); }\n"
     "      }\n"
     "    }\n"
     "  } O[mi*N+ni]=acc;\n"
     "}\n"
     "kernel void qmatmul_iq3_s_cooperative(device const float* X [[buffer(0)]],\n"
     "                                       device const uchar* W [[buffer(1)]],\n"
     "                                       device float* O [[buffer(2)]],\n"
     "                                       constant int* P [[buffer(3)]],\n"
     "                                       device const float* G [[buffer(4)]],\n"
     "                                       uint3 group [[threadgroup_position_in_grid]],\n"
     "                                       ushort lane [[thread_index_in_simdgroup]],\n"
     "                                       ushort simdgroup [[simdgroup_index_in_threadgroup]]) {\n"
     "  constexpr short groupsPerTG=2; int M=P[0],K=P[1],N=P[2],mi=(int)group.y,nb=K/256;\n"
     "  int ni=(int)group.x*groupsPerTG+(int)simdgroup; if (mi>=M || ni>=N) return;\n"
     "  int g=(int)lane/4,j=(int)lane&3,row=ni*nb*110; float acc=0.0f;\n"
     "  for (int b=0;b<nb;b++){ int base=row+b*110;\n"
     "    ushort rd=(ushort)W[base] | ((ushort)W[base+1]<<8); float d=float(as_type<half>(rd));\n"
     "    uint packedScale=(uint)W[base+106+g/2], scale=(packedScale>>((g&1)*4))&0x0fu;\n"
     "    float db=d*(1.0f+2.0f*(float)scale); uint qh=(uint)W[base+66+g];\n"
     "    uint i0=(uint)W[base+2+g*8+j*2] | (((qh>>(2*j))&1u)<<8);\n"
     "    uint i1=(uint)W[base+3+g*8+j*2] | (((qh>>(2*j+1))&1u)<<8);\n"
     "    uint signs=(uint)W[base+74+g*4+j]; int xoff=mi*K+b*256+g*32+j*8;\n"
     "    for (uint k=0;k<4;k++){ acc += X[xoff+(int)k]*iq3_signed(db*G[i0*4+k],signs,k);\n"
     "      acc += X[xoff+4+(int)k]*iq3_signed(db*G[i1*4+k],signs,k+4); }\n"
     "  } float total=simd_sum(acc); if (lane==0) O[mi*N+ni]=total;\n"
     "}\n";

static id<MTLComputePipelineState> gQMatMulIQ3XXS = nil;
static id<MTLComputePipelineState> gQMatMulIQ3XXSCooperative = nil;
static id<MTLComputePipelineState> gQMatMulIQ3S = nil;
static id<MTLComputePipelineState> gQMatMulIQ3SCooperative = nil;
static id<MTLBuffer> gIQ3XXSGrid = nil;
static id<MTLBuffer> gIQ3SGrid = nil;
static int gQMatMulIQ3XXSUseCooperative = 1;
static int gQMatMulIQ3SUseCooperative = 1;
static int gQMatMulIQ3XXSCooperativeSupported = 0;
static int gQMatMulIQ3SCooperativeSupported = 0;

int mtl_iq3_grid_upload(int qtype, const float* grid, int count) {
    if (ensure_init() != 0) return -1;
    const int expected = qtype == 18 ? 256*4 : (qtype == 21 ? 512*4 : 0);
    if (grid == NULL || count != expected) return -2;
    if ((qtype == 18 && gIQ3XXSGrid != nil) || (qtype == 21 && gIQ3SGrid != nil)) return 0;
    @autoreleasepool {
        id<MTLBuffer> buf = [gDevice newBufferWithBytes:grid length:(size_t)count*sizeof(float)
                                                 options:MTLResourceStorageModeShared];
        if (buf == nil) return -3;
        if (qtype == 18) gIQ3XXSGrid = buf;
        else gIQ3SGrid = buf;
    }
    upload_iq_grid_bytes(qtype, grid, count);
    return 0;
}

static int ensure_qmatmul_iq3(void) {
    if (gQMatMulIQ3XXS != nil && gQMatMulIQ3S != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kQMatMulIQ3Source options:nil error:&err];
    if (lib == nil) {
        fprintf(stderr, "metal: IQ3 shader failed to build: %s\n", err ? [[err localizedDescription] UTF8String] : "?");
        return -6;
    }
    id<MTLFunction> xxs = [lib newFunctionWithName:@"qmatmul_iq3_xxs"];
    id<MTLFunction> xxsCoop = [lib newFunctionWithName:@"qmatmul_iq3_xxs_cooperative"];
    id<MTLFunction> s = [lib newFunctionWithName:@"qmatmul_iq3_s"];
    id<MTLFunction> sCoop = [lib newFunctionWithName:@"qmatmul_iq3_s_cooperative"];
    if (xxs == nil || s == nil) return -6;
    gQMatMulIQ3XXS = [gDevice newComputePipelineStateWithFunction:xxs error:&err];
    gQMatMulIQ3S = [gDevice newComputePipelineStateWithFunction:s error:&err];
    if (xxsCoop != nil) gQMatMulIQ3XXSCooperative = [gDevice newComputePipelineStateWithFunction:xxsCoop error:&err];
    if (sCoop != nil) gQMatMulIQ3SCooperative = [gDevice newComputePipelineStateWithFunction:sCoop error:&err];
    gQMatMulIQ3XXSCooperativeSupported = gQMatMulIQ3XXSCooperative != nil &&
        gQMatMulIQ3XXSCooperative.threadExecutionWidth == 32 &&
        gQMatMulIQ3XXSCooperative.maxTotalThreadsPerThreadgroup >= 64;
    gQMatMulIQ3SCooperativeSupported = gQMatMulIQ3SCooperative != nil &&
        gQMatMulIQ3SCooperative.threadExecutionWidth == 32 &&
        gQMatMulIQ3SCooperative.maxTotalThreadsPerThreadgroup >= 64;
    return gQMatMulIQ3XXS != nil && gQMatMulIQ3S != nil ? 0 : -6;
}

int mtl_iq3_xxs_cooperative_set(int on) {
    int previous = gQMatMulIQ3XXSUseCooperative;
    gQMatMulIQ3XXSUseCooperative = on ? 1 : 0;
    return previous;
}

int mtl_iq3_s_cooperative_set(int on) {
    int previous = gQMatMulIQ3SUseCooperative;
    gQMatMulIQ3SUseCooperative = on ? 1 : 0;
    return previous;
}

static int iq3_xxs_cooperative_enabled(void) {
    return gQMatMulIQ3XXSUseCooperative && gQMatMulIQ3XXSCooperativeSupported;
}

static int iq3_s_cooperative_enabled(void) {
    return gQMatMulIQ3SUseCooperative && gQMatMulIQ3SCooperativeSupported;
}

static int mtl_qmatmul_iq3(const float* X, const unsigned char* W, float* O,
                           int M, int K, int N, int qtype) {
    if (ensure_init() != 0) return -1;
    if (ensure_qmatmul_iq3() != 0) return -6;
    id<MTLBuffer> grid = qtype == 18 ? gIQ3XXSGrid : (qtype == 21 ? gIQ3SGrid : nil);
    if (grid == nil) return -8;
    OP_BEGIN;
    @autoreleasepool {
        int blocks = K/256, blockBytes = qtype == 18 ? 98 : 110;
        size_t xLen = (size_t)M*K*sizeof(float), wLen = (size_t)N*blocks*blockBytes;
        size_t oLen = (size_t)M*N*sizeof(float);
        id<MTLBuffer> xb = pool_in(X, xLen), wb = pool_in(W, wLen), ob = pool_buf(oLen);
        int P[3] = {M,K,N}; id<MTLBuffer> pb = pool_in(P, sizeof(P));
        if (xb == nil || wb == nil || ob == nil || pb == nil) return -2;
        int cooperative = M <= gCoopMaxM && (qtype == 18 ? iq3_xxs_cooperative_enabled() : iq3_s_cooperative_enabled());
        id<MTLComputePipelineState> pipe = qtype == 18
            ? (cooperative ? gQMatMulIQ3XXSCooperative : gQMatMulIQ3XXS)
            : (cooperative ? gQMatMulIQ3SCooperative : gQMatMulIQ3S);
        id<MTLCommandBuffer> cmd = [gQueue commandBuffer]; if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pipe]; [enc setBuffer:xb offset:0 atIndex:0];
        [enc setBuffer:wb offset:0 atIndex:1]; [enc setBuffer:ob offset:0 atIndex:2];
        [enc setBuffer:pb offset:0 atIndex:3]; [enc setBuffer:grid offset:0 atIndex:4];
        if (cooperative) {
            [enc dispatchThreadgroups:MTLSizeMake((N+1)/2,M,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        } else {
            int total=M*N; NSUInteger tg=pipe.maxTotalThreadsPerThreadgroup;
            if ((NSUInteger)total<tg) tg=(NSUInteger)total;
            [enc dispatchThreads:MTLSizeMake(total,1,1) threadsPerThreadgroup:MTLSizeMake(tg,1,1)];
        }
        [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        memcpy(O, ob.contents, oLen); return 0;
    }
}

int mtl_qmatmul_iq3_xxs(const float* X, const unsigned char* W, float* O, int M, int K, int N) {
    return mtl_qmatmul_iq3(X, W, O, M, K, N, 18);
}

int mtl_qmatmul_iq3_s(const float* X, const unsigned char* W, float* O, int M, int K, int N) {
    return mtl_qmatmul_iq3(X, W, O, M, K, N, 21);
}

// Forward declarations so mtl_qmatmul_resident (below) can select any k-quant pipeline, whose
// ensure_*/g* definitions appear later in this file (§T155). Tentative static definitions.
static int ensure_qmatmul_q2k(void);
static int ensure_qmatmul_q3k(void);
static int ensure_qmatmul_q4k(void);
static int ensure_qmatmul_q5k(void);
static int ensure_qmatmul_q6k(void);
static id<MTLComputePipelineState> quant_legacy_q5_pipeline(int qt);
static bool dense_quant_prefill_eligible(int m, int k, int n, int qt);
static bool recorder_dense_prefill(void *rec, void *x, void *weights, size_t offset,
                                   void *out, int m, int k, int n, int type);

static bool dense_prefill_eligible(int rows, int k, int n, int type);
static bool encode_expanded_quant_f16(void *rec, id<MTLBuffer> x, id<MTLBuffer> weights, NSUInteger offset,
    id<MTLBuffer> out, int m, int k, int n, int qt, bool cacheWeights);
static int q4_0_cooperative_enabled(void);
static int q8_0_cooperative_enabled(void);
static int q2k_cooperative_enabled(void);
static int q2k_word_load_enabled(void);
static int q2k_word_load_active(int m, int k, int n);
static id<MTLComputePipelineState> q2k_cooperative_pipeline(int m, int k, int n);
static int q3k_cooperative_enabled(void);
static int q4k_cooperative_enabled(void);
static int q5k_cooperative_enabled(void);
static int q5k_wide_load_enabled(void);
static int q5k_wide_load_active(int m, int k, int n);
static id<MTLComputePipelineState> q5k_cooperative_pipeline(int m, int k, int n);
static int q6k_cooperative_enabled(void);
static id<MTLComputePipelineState> gQMatMulQ5KCooperativeWideAcc;
static id<MTLComputePipelineState> gQMatMulQ2K, gQMatMulQ2KCooperative, gQMatMulQ2KCooperativeWord,
    gQMatMulQ3K, gQMatMulQ3KCooperative,
    gQMatMulQ4K, gQMatMulQ4KCooperative,
    gQMatMulQ5K, gQMatMulQ5KCooperative, gQMatMulQ5KCooperativeWide,
    gQMatMulQ6K, gQMatMulQ6KCooperative;

// Device-resident quantized weights: upload a weight blob into a retained MTLBuffer once and
// reuse it across many matmuls (§T153). ARC bridging keeps the buffer alive past the call.
void* mtl_qweight_upload(const unsigned char* W, int len) {
    if (ensure_init() != 0) return NULL;
    // Deliberately NOT pooled: the weight buffer outlives this call (resident until
    // mtl_qweight_free), while pool buffers become reusable after each op returns.
    id<MTLBuffer> buf = [gDevice newBufferWithBytes:W length:(size_t)len options:MTLResourceStorageModeShared];
    if (buf == nil) return NULL;
    return (__bridge_retained void*)buf; // +1 retain transferred to the handle
}

static void wcache_forget(id<MTLBuffer> src);

void mtl_qweight_free(void* handle) {
    if (handle == NULL) return;
    id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)handle; // ARC releases at scope end
    @autoreleasepool { wcache_forget(buf); }
}

// ---- batch-dispatch validation bench (§T368, validates ADR-0019's premise) --
// Dispatches the (cached) unary kernel `iters` times over a tiny buffer, either as
// `iters` separate command buffers each committed+waited (oneBuffer=0, the current
// per-op model) or ONE command buffer with all dispatches recorded + a single
// commit+wait (oneBuffer=1, the batched model). Measures whether batching recovers
// the per-op round-trip overhead — the whole point of ADR-0019 Phase 2. Returns 0.
int mtl_batch_dispatch_bench(int iters, int oneBuffer) {
    if (ensure_init() != 0) return -1;
    if (ensure_unary() != 0) return -6;
    @autoreleasepool {
        const int n = 256;
        id<MTLBuffer> xb = [gDevice newBufferWithLength:n*sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> ob = [gDevice newBufferWithLength:n*sizeof(float) options:MTLResourceStorageModeShared];
        int P[2] = {n, 4}; // op 4 = ReLU (trivial)
        if (xb == nil || ob == nil) return -2;
        if (oneBuffer) {
            id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
            for (int i = 0; i < iters; ++i) {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:gUnary];
                [enc setBuffer:xb offset:0 atIndex:0];
                [enc setBuffer:ob offset:0 atIndex:1];
                [enc setBytes:P length:sizeof(P) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(n,1,1)];
                [enc endEncoding];
            }
            [cmd commit];
            [cmd waitUntilCompleted];
        } else {
            for (int i = 0; i < iters; ++i) {
                id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:gUnary];
                [enc setBuffer:xb offset:0 atIndex:0];
                [enc setBuffer:ob offset:0 atIndex:1];
                [enc setBytes:P length:sizeof(P) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(n,1,1)];
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
            }
        }
        return 0;
    }
}

// ---- batch recorder (§T370, ADR-0019 Phase 2) ------------------------------
// A recorder holds ONE open command buffer; record-mode ops encode into it over
// device-resident buffers (§T367) without per-op commit/wait, and finish submits it
// once. Intermediates stay on the GPU between ops (Metal's default hazard tracking
// orders dependent buffer accesses, §T369). This is the reusable primitive the batched
// decode path (Phase 2) is built from; this fire wires the elementwise ops, later fires
// add matmul/norm/attention record-mode variants.
void* mtl_recorder_begin(void) {
    if (ensure_init() != 0) return NULL;
    id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
    if (cmd == nil) return NULL;
    return (__bridge_retained void*)cmd; // retained until finish/free
}

void* mtl_recorder_begin_concurrent(void) {
    if (ensure_init() != 0) return NULL;
    id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
    if (cmd == nil) return NULL;
    GOAIMetalConcurrentRecorder* c = [[GOAIMetalConcurrentRecorder alloc] init];
    c.commandBuffer = cmd;
    void* raw = (__bridge_retained void*)c;
    if (((uintptr_t)raw & kRecorderTagMask) != 0) {
        GOAIMetalConcurrentRecorder* release = (__bridge_transfer GOAIMetalConcurrentRecorder*)raw;
        (void)release;
        return NULL;
    }
    return (void*)((uintptr_t)raw | kConcurrentRecorderTag);
}

void* mtl_recorder_begin_profile(int maxEvents) {
    if (maxEvents < 1 || maxEvents > 2048 || mtl_recorder_profile_support() != 0) return NULL;
    id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
    if (cmd == nil) return NULL;
    MTLCounterSampleBufferDescriptor* desc = [[MTLCounterSampleBufferDescriptor alloc] init];
    desc.counterSet = timestamp_counter_set();
    desc.label = @"goai.recorder.encoder-timestamps";
    desc.storageMode = MTLStorageModeShared;
    desc.sampleCount = (NSUInteger)maxEvents * 2;
    NSError* error = nil;
    id<MTLCounterSampleBuffer> samples = [gDevice newCounterSampleBufferWithDescriptor:desc error:&error];
    if (samples == nil) return NULL;

    GOAIMetalProfilingRecorder* p = [[GOAIMetalProfilingRecorder alloc] init];
    p.commandBuffer = cmd;
    p.sampleBuffer = samples;
    p.labels = [NSMutableArray arrayWithCapacity:(NSUInteger)maxEvents];
    p.maxEvents = (NSUInteger)maxEvents;
    MTLTimestamp cpuStart = 0;
    MTLTimestamp gpuStart = 0;
    [gDevice sampleTimestamps:&cpuStart gpuTimestamp:&gpuStart];
    p.cpuTimestampStart = (uint64_t)cpuStart;
    p.gpuTimestampStart = (uint64_t)gpuStart;
    void* raw = (__bridge_retained void*)p;
    if (((uintptr_t)raw & kProfilingRecorderTag) != 0) {
        GOAIMetalProfilingRecorder* release = (__bridge_transfer GOAIMetalProfilingRecorder*)raw;
        (void)release;
        return NULL;
    }
    return (void*)((uintptr_t)raw | kProfilingRecorderTag);
}

int mtl_recorder_profile_summary(void* rec, int* eventCount, int* omittedMPS,
                                 int* omittedOverflow, int* omittedUnsupported,
                                 unsigned long long* timestampFrequency,
                                 unsigned long long* commandDurationNS) {
    if (!recorder_is_profiled(rec)) return -8;
    if (eventCount == NULL || omittedMPS == NULL || omittedOverflow == NULL ||
        omittedUnsupported == NULL || timestampFrequency == NULL || commandDurationNS == NULL) return -2;
    GOAIMetalProfilingRecorder* p = recorder_profile(rec);
    int rc = recorder_resolve_profile(p);
    if (rc != 0) return rc;
    *eventCount = (int)recorder_profile_event_count(p);
    *omittedMPS = (int)p.omittedMPS;
    *omittedOverflow = (int)p.omittedOverflow;
    *omittedUnsupported = (int)p.omittedUnsupported;
    *timestampFrequency = (unsigned long long)(((__uint128_t)p.gpuTimestampSpan * 1000000000ULL) /
                                                p.cpuTimestampSpan);
    CFTimeInterval commandSeconds = p.commandBuffer.GPUEndTime - p.commandBuffer.GPUStartTime;
    *commandDurationNS = commandSeconds > 0 ? (unsigned long long)(commandSeconds * 1000000000.0) : 0;
    return 0;
}

int mtl_recorder_profile_event(void* rec, int index, char* label, int labelCapacity,
                               unsigned long long* startOffsetNS,
                               unsigned long long* ticks, unsigned long long* durationNS) {
    if (!recorder_is_profiled(rec)) return -8;
    if (index < 0 || label == NULL || labelCapacity < 1 || startOffsetNS == NULL ||
        ticks == NULL || durationNS == NULL) return -2;
    GOAIMetalProfilingRecorder* p = recorder_profile(rec);
    int rc = recorder_resolve_profile(p);
    if (rc != 0) return rc;
    NSUInteger count = recorder_profile_event_count(p);
    if ((NSUInteger)index >= count) return -2;
    const NSUInteger* indices = recorder_profile_event_indices(p);
    NSUInteger physical = indices[(NSUInteger)index];
    NSUInteger firstPhysical = indices[0];
    const MTLCounterResultTimestamp* samples = p.resolvedData.bytes;
    uint64_t origin = samples[2*firstPhysical].timestamp;
    uint64_t start = samples[2*physical].timestamp;
    uint64_t end = samples[2*physical+1].timestamp;
    uint64_t delta = end - start;
    NSString* eventLabel = p.labels[physical];
    const char* utf8 = eventLabel.UTF8String;
    if (utf8 == NULL) utf8 = "";
    strncpy(label, utf8, (size_t)labelCapacity - 1);
    label[labelCapacity - 1] = '\0';
    *startOffsetNS = (unsigned long long)(((__uint128_t)(start - origin) * p.cpuTimestampSpan) /
                                           p.gpuTimestampSpan);
    *ticks = (unsigned long long)delta;
    *durationNS = (unsigned long long)(((__uint128_t)delta * p.cpuTimestampSpan) /
                                       p.gpuTimestampSpan);
    return 0;
}

int mtl_recorder_profile_snapshot(void* rec,
                                  mtl_recorder_profile_event_snapshot** events,
                                  int* eventCount, int* omittedMPS,
                                  int* omittedOverflow, int* omittedUnsupported,
                                  unsigned long long* timestampFrequency,
                                  unsigned long long* commandDurationNS) {
    if (!recorder_is_profiled(rec)) return -8;
    if (events == NULL || eventCount == NULL || omittedMPS == NULL || omittedOverflow == NULL ||
        omittedUnsupported == NULL || timestampFrequency == NULL || commandDurationNS == NULL) return -2;
    GOAIMetalProfilingRecorder* p = recorder_profile(rec);
    int rc = recorder_resolve_profile(p);
    if (rc != 0) return rc;
    NSUInteger count = recorder_profile_event_count(p);
    const NSUInteger* indices = recorder_profile_event_indices(p);
    if (!p.eventSnapshotReady) {
        size_t eventBytes = count * sizeof(mtl_recorder_profile_event_snapshot);
        NSMutableData* data = count > 1 ? [[NSMutableData alloc]
            initWithLength:eventBytes + count * sizeof(uintptr_t)] : nil;
        mtl_recorder_profile_event_snapshot* snapshot = count == 1 ?
            &p->_inlineEventSnapshot : data.mutableBytes;
        uintptr_t* labelTokens = count > 1 ? (uintptr_t*)((unsigned char*)data.mutableBytes + eventBytes) : NULL;
        if (count > 0 && snapshot == NULL) return -3;
        if (count > 1 && labelTokens == NULL) return -3;
        const MTLCounterResultTimestamp* samples = p.resolvedData.bytes;
        NSUInteger firstPhysical = count > 0 ? indices[0] : 0;
        uint64_t origin = count > 0 ? samples[2*firstPhysical].timestamp : 0;
        uintptr_t inlineLabelTokens[16];
        NSUInteger inlineLabelIndices[16];
        NSUInteger inlineLabelCount = 0;
        for (NSUInteger i = 0; i < count; i++) {
            NSUInteger physical = indices[i];
            uint64_t start = samples[2*physical].timestamp;
            uint64_t end = samples[2*physical+1].timestamp;
            uint64_t delta = end - start;
            NSString* eventLabel = p.labels[physical];
            if (count == 1) {
                const char* utf8 = [eventLabel UTF8String];
                if (utf8 == NULL) utf8 = "";
                strncpy(snapshot[i].label, utf8, MTL_RECORDER_PROFILE_LABEL_CAPACITY - 1);
                snapshot[i].label[MTL_RECORDER_PROFILE_LABEL_CAPACITY - 1] = '\0';
            } else {
                uintptr_t labelToken = (uintptr_t)(__bridge const void*)eventLabel;
                labelTokens[i] = labelToken;
                NSUInteger cachedLabelIndex = NSNotFound;
                for (NSUInteger j = 0; j < inlineLabelCount; j++) {
                    if (inlineLabelTokens[j] == labelToken) {
                        cachedLabelIndex = inlineLabelIndices[j];
                        break;
                    }
                }
                if (cachedLabelIndex != NSNotFound) {
                    memcpy(snapshot[i].label, snapshot[cachedLabelIndex].label,
                           MTL_RECORDER_PROFILE_LABEL_CAPACITY);
                } else {
                    const char* utf8 = [eventLabel UTF8String];
                    if (utf8 == NULL) utf8 = "";
                    strncpy(snapshot[i].label, utf8, MTL_RECORDER_PROFILE_LABEL_CAPACITY - 1);
                    snapshot[i].label[MTL_RECORDER_PROFILE_LABEL_CAPACITY - 1] = '\0';
                    if (inlineLabelCount < 16) {
                        inlineLabelTokens[inlineLabelCount] = labelToken;
                        inlineLabelIndices[inlineLabelCount] = i;
                        inlineLabelCount++;
                    }
                }
            }
            snapshot[i].startOffsetNS = (unsigned long long)
                (((__uint128_t)(start - origin) * p.cpuTimestampSpan) / p.gpuTimestampSpan);
            snapshot[i].ticks = (unsigned long long)delta;
            snapshot[i].durationNS = (unsigned long long)
                (((__uint128_t)delta * p.cpuTimestampSpan) / p.gpuTimestampSpan);
        }
        p.eventSnapshot = data;
        p.eventSnapshotReady = YES;
    }
    *events = count == 1 ? &p->_inlineEventSnapshot :
        (mtl_recorder_profile_event_snapshot*)p.eventSnapshot.bytes;
    *eventCount = (int)count;
    *omittedMPS = (int)p.omittedMPS;
    *omittedOverflow = (int)p.omittedOverflow;
    *omittedUnsupported = (int)p.omittedUnsupported;
    *timestampFrequency = (unsigned long long)
        (((__uint128_t)p.gpuTimestampSpan * 1000000000ULL) / p.cpuTimestampSpan);
    CFTimeInterval commandSeconds = p.commandBuffer.GPUEndTime - p.commandBuffer.GPUStartTime;
    *commandDurationNS = commandSeconds > 0 ?
        (unsigned long long)(commandSeconds * 1000000000.0) : 0;
    return 0;
}

int mtl_recorder_profile_label_tokens(void* rec, uintptr_t** tokens) {
    if (!recorder_is_profiled(rec)) return -8;
    if (tokens == NULL) return -2;
    GOAIMetalProfilingRecorder* p = recorder_profile(rec);
    NSUInteger count = recorder_profile_event_count(p);
    if (!p.eventSnapshotReady || count < 2 || p.eventSnapshot == nil) return -9;
    *tokens = (uintptr_t*)((const unsigned char*)p.eventSnapshot.bytes +
                          count * sizeof(mtl_recorder_profile_event_snapshot));
    return *tokens == NULL ? -3 : 0;
}

mtl_recorder_profile_snapshot_view mtl_recorder_profile_view(void* rec) {
    mtl_recorder_profile_snapshot_view view = {0};
    view.status = mtl_recorder_profile_snapshot(
        rec, &view.events, &view.eventCount, &view.omittedMPS, &view.omittedOverflow,
        &view.omittedUnsupported, &view.timestampFrequency, &view.commandDurationNS);
    if (view.status == 0 && view.eventCount > 1) {
        view.status = mtl_recorder_profile_label_tokens(rec, &view.labelTokens);
    }
    return view;
}

// mtl_recorder_unary encodes O = f(op, X) over n f32 elements of the device buffers
// xh, oh (may alias) into the recorder's command buffer. No commit.
int mtl_recorder_unary(void* rec, void* xh, void* oh, int n, int op, int barrierBefore) {
    if (rec == NULL || xh == NULL || oh == NULL) return -2;
    if (ensure_unary() != 0) return -6;
    if (barrierBefore) recorder_memory_barrier(rec);
    id<MTLBuffer> xb = (__bridge id<MTLBuffer>)xh;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)oh;
    int P[2] = {n, op};
    id<MTLComputeCommandEncoder> enc = recorder_unary_encoder(rec, op);
    [enc setComputePipelineState:gUnary];
    [enc setBuffer:xb offset:0 atIndex:0];
    [enc setBuffer:ob offset:0 atIndex:1];
    [enc setBytes:P length:sizeof(P) atIndex:2];
    NSUInteger tg = gUnary.maxTotalThreadsPerThreadgroup;
    if ((NSUInteger)n < tg) tg = (NSUInteger)n;
    [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(tg,1,1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

// Fuses broadcast bias and the established exact erf-form GELU over the active rows*n prefix.
// Capacity-sized scratch beyond that prefix is deliberately untouched.
int mtl_recorder_bias_gelu(void* rec, void* xh, void* bh, void* oh,
                           int rows, int n, int barrierBefore) {
    if (rec == NULL || xh == NULL || bh == NULL || oh == NULL || rows <= 0 || n <= 0) return -2;
    if (ensure_bias_gelu() != 0) return -6;
    if (barrierBefore) recorder_memory_barrier(rec);
    id<MTLBuffer> xb = (__bridge id<MTLBuffer>)xh;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)bh;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)oh;
    int P[2] = {rows, n};
    int total = rows * n;
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"bias_gelu");
    [enc setComputePipelineState:gBiasGELU];
    [enc setBuffer:xb offset:0 atIndex:0];
    [enc setBuffer:bb offset:0 atIndex:1];
    [enc setBuffer:ob offset:0 atIndex:2];
    [enc setBytes:P length:sizeof(P) atIndex:3];
    NSUInteger tg = gBiasGELU.maxTotalThreadsPerThreadgroup;
    if ((NSUInteger)total < tg) tg = (NSUInteger)total;
    [enc dispatchThreads:MTLSizeMake(total,1,1) threadsPerThreadgroup:MTLSizeMake(tg,1,1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

// mtl_recorder_blit encodes a buffer→buffer copy of nbytes from src[srcOff] to dst[dstOff]
// into the recorder's command buffer (a blit-encoder). This is the KV-cache APPEND primitive:
// copy the freshly-computed k/v row [1,dkv] into cache[cacheLen] each decode step. Metal's
// default hazard tracking orders a preceding compute write before this copy. No commit.
int mtl_recorder_blit(void* rec, void* srcH, size_t srcOff, void* dstH, size_t dstOff, size_t nbytes) {
    if (rec == NULL || srcH == NULL || dstH == NULL || nbytes <= 0) return -2;
    id<MTLBuffer> sb = (__bridge id<MTLBuffer>)srcH;
    id<MTLBuffer> db = (__bridge id<MTLBuffer>)dstH;
    if (srcOff > sb.length || dstOff > db.length || nbytes > sb.length - srcOff || nbytes > db.length - dstOff) return -2;
    id<MTLBlitCommandEncoder> enc = recorder_blit_encoder(rec, @"blit");
    [enc copyFromBuffer:sb sourceOffset:(NSUInteger)srcOff toBuffer:db destinationOffset:(NSUInteger)dstOff size:(NSUInteger)nbytes];
    [enc endEncoding];
    return 0;
}

// mtl_recorder_copy2d encodes a strided rows×rowFloats sub-matrix copy src→dst into the
// recorder's command buffer: row r copies rowFloats f32 from src[srcOff + r·srcStride] to
// dst[dstOff + r·dstStride] (offsets/strides in ELEMENTS). One blit encoder, `rows` copy
// commands. This extracts/deposits the q/k/v sub-columns of a fused QKV buffer at prefill
// (SPEC T613); at rows=1 it degenerates to mtl_recorder_blit.
int mtl_recorder_copy2d(void* rec, void* srcH, int srcOff, int srcStride,
                        void* dstH, int dstOff, int dstStride, int rows, int rowFloats) {
    if (rec == NULL || srcH == NULL || dstH == NULL || rows < 1 || rowFloats < 1 ||
        srcOff < 0 || dstOff < 0 || srcStride < rowFloats || dstStride < rowFloats) return -2;
    id<MTLBuffer> sb = (__bridge id<MTLBuffer>)srcH;
    id<MTLBuffer> db = (__bridge id<MTLBuffer>)dstH;
    NSUInteger sEnd = ((NSUInteger)srcOff + (NSUInteger)(rows-1)*srcStride + rowFloats) * 4;
    NSUInteger dEnd = ((NSUInteger)dstOff + (NSUInteger)(rows-1)*dstStride + rowFloats) * 4;
    if (sEnd > sb.length || dEnd > db.length) return -2;
    id<MTLBlitCommandEncoder> enc = recorder_blit_encoder(rec, @"copy2d");
    for (int r = 0; r < rows; r++) {
        [enc copyFromBuffer:sb sourceOffset:((NSUInteger)srcOff + (NSUInteger)r*srcStride)*4
                   toBuffer:db destinationOffset:((NSUInteger)dstOff + (NSUInteger)r*dstStride)*4
                       size:(NSUInteger)rowFloats*4];
    }
    [enc endEncoding];
    return 0;
}

static id<MTLComputePipelineState> gF32ToF16Copy = nil;
static id<MTLComputePipelineState> gF32ToF16KVCopy = nil;
static int ensure_f32_to_f16_copy(void) {
    if (gF32ToF16Copy != nil && gF32ToF16KVCopy != nil) return 0;
    NSError* err = nil;
    NSString* src = @"#include <metal_stdlib>\n"
                    "using namespace metal;\n"
                    "kernel void f32_to_f16_2d(device const float* src [[buffer(0)]],\n"
                    "                              device half* dst [[buffer(1)]],\n"
                    "                              constant int* p [[buffer(2)]],\n"
                    "                              uint gid [[thread_position_in_grid]]) {\n"
                    "  int cols=p[6], total=p[5]*cols; if ((int)gid>=total) return;\n"
                    "  int row=(int)gid/cols, col=(int)gid-row*cols;\n"
                    "  dst[p[3]+row*p[4]+col]=half(src[p[0]+row*p[1]+col]);\n"
                    "}\n"
                    "kernel void f32_to_f16_kv_2d(device const float* ks [[buffer(0)]],\n"
                    "                                 device const float* vs [[buffer(1)]],\n"
                    "                                 device half* kd [[buffer(2)]],\n"
                    "                                 device half* vd [[buffer(3)]],\n"
                    "                                 constant int* p [[buffer(4)]],\n"
                    "                                 uint gid [[thread_position_in_grid]]) {\n"
                    "  int cols=p[9], pairs=(cols+1)/2, total=p[8]*pairs; if ((int)gid>=total) return;\n"
                    "  int row=(int)gid/pairs, col=((int)gid-row*pairs)*2;\n"
                    "  int ki=p[0]+row*p[1]+col, vi=p[2]+row*p[3]+col;\n"
                    "  int ko=p[4]+row*p[5]+col, vo=p[6]+row*p[7]+col;\n"
                    "  if (col+1<cols) {\n"
                    "    if (((ko|vo)&1)==0) {\n"
                    "      *((device half2*)(kd+ko))=half2(ks[ki],ks[ki+1]);\n"
                    "      *((device half2*)(vd+vo))=half2(vs[vi],vs[vi+1]);\n"
                    "    } else {\n"
                    "      kd[ko]=half(ks[ki]); kd[ko+1]=half(ks[ki+1]);\n"
                    "      vd[vo]=half(vs[vi]); vd[vo+1]=half(vs[vi+1]);\n"
                    "    }\n"
                    "  } else { kd[ko]=half(ks[ki]); vd[vo]=half(vs[vi]); }\n"
                    "}\n";
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:src options:nil error:&err];
    if (lib == nil) return -10;
    id<MTLFunction> fn = [lib newFunctionWithName:@"f32_to_f16_2d"];
    if (fn == nil) return -11;
    gF32ToF16Copy = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    id<MTLFunction> kvfn = [lib newFunctionWithName:@"f32_to_f16_kv_2d"];
    if (kvfn == nil) return -11;
    gF32ToF16KVCopy = [gDevice newComputePipelineStateWithFunction:kvfn error:&err];
    return (gF32ToF16Copy == nil || gF32ToF16KVCopy == nil) ? -12 : 0;
}

int mtl_recorder_f32_to_f16_2d(void* rec, void* srcH, int srcOff, int srcStride,
                               void* dstH, int dstOff, int dstStride, int rows, int rowFloats) {
    if (rec == NULL || srcH == NULL || dstH == NULL || srcOff < 0 || dstOff < 0 ||
        rows < 1 || rowFloats < 1 || srcStride < rowFloats || dstStride < rowFloats) return -2;
    if (ensure_f32_to_f16_copy() != 0) return -5;
    id<MTLBuffer> sb = (__bridge id<MTLBuffer>)srcH;
    id<MTLBuffer> db = (__bridge id<MTLBuffer>)dstH;
    NSUInteger sEnd = ((NSUInteger)srcOff + (NSUInteger)(rows-1)*srcStride + rowFloats) * 4;
    NSUInteger dEnd = ((NSUInteger)dstOff + (NSUInteger)(rows-1)*dstStride + rowFloats) * 2;
    if (sEnd > sb.length || dEnd > db.length) return -3;
    int p[7] = {srcOff, srcStride, 0, dstOff, dstStride, rows, rowFloats};
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"kv.f32_to_f16");
    [enc setComputePipelineState:gF32ToF16Copy];
    [enc setBuffer:sb offset:0 atIndex:0];
    [enc setBuffer:db offset:0 atIndex:1];
    [enc setBytes:p length:sizeof(p) atIndex:2];
    NSUInteger total = (NSUInteger)rows * (NSUInteger)rowFloats;
    NSUInteger tg = gF32ToF16Copy.maxTotalThreadsPerThreadgroup;
    if (total < tg) tg = total;
    [enc dispatchThreads:MTLSizeMake(total,1,1) threadsPerThreadgroup:MTLSizeMake(tg,1,1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

int mtl_recorder_f32_to_f16_kv_2d(void* rec,
                                  void* kSrcH, int kSrcOff, int kSrcStride,
                                  void* vSrcH, int vSrcOff, int vSrcStride,
                                  void* kDstH, int kDstOff, int kDstStride,
                                  void* vDstH, int vDstOff, int vDstStride,
                                  int rows, int rowFloats, int barrierBefore) {
    if (rec == NULL || kSrcH == NULL || vSrcH == NULL || kDstH == NULL || vDstH == NULL ||
        kSrcOff < 0 || vSrcOff < 0 || kDstOff < 0 || vDstOff < 0 || rows < 1 || rowFloats < 1 ||
        kSrcStride < rowFloats || vSrcStride < rowFloats ||
        kDstStride < rowFloats || vDstStride < rowFloats) return -2;
    if (ensure_f32_to_f16_copy() != 0) return -5;
    id<MTLBuffer> ksb = (__bridge id<MTLBuffer>)kSrcH;
    id<MTLBuffer> vsb = (__bridge id<MTLBuffer>)vSrcH;
    id<MTLBuffer> kdb = (__bridge id<MTLBuffer>)kDstH;
    id<MTLBuffer> vdb = (__bridge id<MTLBuffer>)vDstH;
    NSUInteger ksEnd = ((NSUInteger)kSrcOff + (NSUInteger)(rows-1)*kSrcStride + rowFloats) * 4;
    NSUInteger vsEnd = ((NSUInteger)vSrcOff + (NSUInteger)(rows-1)*vSrcStride + rowFloats) * 4;
    NSUInteger kdEnd = ((NSUInteger)kDstOff + (NSUInteger)(rows-1)*kDstStride + rowFloats) * 2;
    NSUInteger vdEnd = ((NSUInteger)vDstOff + (NSUInteger)(rows-1)*vDstStride + rowFloats) * 2;
    if (ksEnd > ksb.length || vsEnd > vsb.length || kdEnd > kdb.length || vdEnd > vdb.length) return -3;
    if (barrierBefore) recorder_memory_barrier(rec);
    int p[10] = {kSrcOff, kSrcStride, vSrcOff, vSrcStride,
                 kDstOff, kDstStride, vDstOff, vDstStride, rows, rowFloats};
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"kv.f32_to_f16_pair");
    [enc setComputePipelineState:gF32ToF16KVCopy];
    [enc setBuffer:ksb offset:0 atIndex:0];
    [enc setBuffer:vsb offset:0 atIndex:1];
    [enc setBuffer:kdb offset:0 atIndex:2];
    [enc setBuffer:vdb offset:0 atIndex:3];
    [enc setBytes:p length:sizeof(p) atIndex:4];
    NSUInteger total = (NSUInteger)rows * ((NSUInteger)rowFloats + 1) / 2;
    NSUInteger tg = gF32ToF16KVCopy.maxTotalThreadsPerThreadgroup;
    if (total < tg) tg = total;
    [enc dispatchThreads:MTLSizeMake(total,1,1) threadsPerThreadgroup:MTLSizeMake(tg,1,1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

// mtl_recorder_binary encodes O = A (op) B over n f32 elements of device buffers into the
// recorder's command buffer (op 0=add,1=sub,2=mul,3=div,4=max,5=min). No commit.
int mtl_recorder_binary(void* rec, void* ah, void* bh, void* oh, int n, int op, int barrierBefore) {
    if (rec == NULL || ah == NULL || bh == NULL || oh == NULL) return -2;
    if (ensure_binary() != 0) return -6;
    if (barrierBefore) recorder_memory_barrier(rec);
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)ah;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)bh;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)oh;
    int P[2] = {n, op};
    id<MTLComputeCommandEncoder> enc = recorder_binary_encoder(rec, op);
    [enc setComputePipelineState:gBinary];
    [enc setBuffer:ab offset:0 atIndex:0];
    [enc setBuffer:bb offset:0 atIndex:1];
    [enc setBuffer:ob offset:0 atIndex:2];
    // setBytes inlines small constants into the command buffer. newBufferWithBytes allocated a
    // fresh MTLBuffer per dispatch just to carry two ints — a driver allocation on the HOST
    // encode path, paid ~330x per decoded token.
    [enc setBytes:P length:sizeof(P) atIndex:3];
    NSUInteger tg = gBinary.maxTotalThreadsPerThreadgroup;
    if ((NSUInteger)n < tg) tg = (NSUInteger)n;
    [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(tg,1,1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

static BOOL encode_m2_matmul(void *rec, id<MTLBuffer> a, size_t aOff, id<MTLBuffer> b, size_t bOff,
                             id<MTLBuffer> out, size_t outOff, int m, int k, int n, int bStride, bool accumulate);

// mtl_recorder_matmul encodes C = A·B (MPS, f32) over the device buffers ah, bh, ch into the
// recorder's command buffer. C must be a distinct device buffer (MPS forbids aliasing result).
// M×K · K×N → M×N, all row-major. No commit — intermediates stay device-resident (§T369).
int mtl_recorder_matmul(void* rec, void* ah, void* bh, void* ch, int M, int K, int N,
                        int accumulate) {
    if (rec == NULL || ah == NULL || bh == NULL || ch == NULL) return -2;
    if (ensure_init() != 0) return -1;
    recorder_end_active_compute_encoder(rec);
    id<MTLCommandBuffer> cmd = recorder_command_buffer(rec);
    id<MTLBuffer> aBuf = (__bridge id<MTLBuffer>)ah;
    id<MTLBuffer> bBuf = (__bridge id<MTLBuffer>)bh;
    id<MTLBuffer> cBuf = (__bridge id<MTLBuffer>)ch;
    if (encode_m2_matmul(rec, aBuf, 0, bBuf, 0, cBuf, 0, M, K, N, N, accumulate != 0)) return 0;
    MPSMatrixDescriptor* aDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:K rowBytes:(size_t)K*sizeof(float) dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor* bDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:K columns:N rowBytes:(size_t)N*sizeof(float) dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor* cDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:(size_t)N*sizeof(float) dataType:MPSDataTypeFloat32];
    MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:aBuf descriptor:aDesc];
    MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:bBuf descriptor:bDesc];
    MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:cBuf descriptor:cDesc];
    // accumulate!=0: beta=1 turns the multiply into C += A·B — the residual-add
    // epilogue (SPEC T613), one dispatch instead of matmul-then-elementwise-add.
    MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
        initWithDevice:gDevice transposeLeft:NO transposeRight:NO
        resultRows:M resultColumns:N interiorColumns:K alpha:1.0 beta:(accumulate != 0 ? 1.0 : 0.0)];
    [mm encodeToCommandBuffer:cmd leftMatrix:mA rightMatrix:mB resultMatrix:mC];
    recorder_note_mps_omission(rec);
    return 0;
}

// mtl_recorder_matmul_strided_b encodes C=A*B where B is a column band inside a wider
// row-major matrix. bStride is the full B row width and bOffset selects the first column.
// MPSMatrix views the band without copying or retaining a duplicate device weight.
int mtl_recorder_matmul_strided_b(void* rec, void* ah, void* bh, void* ch,
                                  int M, int K, int N, int bStride, int bOffset) {
    if (rec == NULL || ah == NULL || bh == NULL || ch == NULL) return -2;
    if (ensure_init() != 0) return -1;
    recorder_end_active_compute_encoder(rec);
    id<MTLCommandBuffer> cmd = recorder_command_buffer(rec);
    id<MTLBuffer> aBuf = (__bridge id<MTLBuffer>)ah;
    id<MTLBuffer> bBuf = (__bridge id<MTLBuffer>)bh;
    id<MTLBuffer> cBuf = (__bridge id<MTLBuffer>)ch;
    if (encode_m2_matmul(rec, aBuf, 0, bBuf, (size_t)bOffset * sizeof(float), cBuf, 0, M, K, N, bStride, false)) return 0;
    MPSMatrixDescriptor* aDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:K rowBytes:(size_t)K*sizeof(float) dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor* bDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:K columns:N rowBytes:(size_t)bStride*sizeof(float) dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor* cDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:(size_t)N*sizeof(float) dataType:MPSDataTypeFloat32];
    MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:aBuf descriptor:aDesc];
    MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:bBuf offset:(NSUInteger)bOffset*sizeof(float) descriptor:bDesc];
    MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:cBuf descriptor:cDesc];
    MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
        initWithDevice:gDevice transposeLeft:NO transposeRight:NO
        resultRows:M resultColumns:N interiorColumns:K alpha:1.0 beta:0.0];
    [mm encodeToCommandBuffer:cmd leftMatrix:mA rightMatrix:mB resultMatrix:mC];
    recorder_note_mps_omission(rec);
    return 0;
}

// mtl_probe_gemm_cold times an MPS GEMM with ROTATING weight buffers, so no weight stays
// cache-resident between iterations — the regime a real forward pass runs in, where 154 distinct
// weights stream past. The single-buffer probe above is warm and reports substantially higher
// rates; comparing dtypes there can invert the answer, since the format that reads fewer bytes only
// shows its advantage once the reads actually reach memory.
double mtl_probe_gemm_cold(int M, int K, int N, int f16, int nbuf) {
    if (ensure_init() != 0) return -1.0;
    if (nbuf < 2) nbuf = 2;
    if (nbuf > 16) nbuf = 16;
    @autoreleasepool {
        size_t es = f16 ? sizeof(uint16_t) : sizeof(float);
        MPSDataType dt = f16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
        id<MTLBuffer> aBuf = [gDevice newBufferWithLength:(size_t)M*K*es options:MTLResourceStorageModePrivate];
        id<MTLBuffer> cBuf = [gDevice newBufferWithLength:(size_t)M*N*es options:MTLResourceStorageModePrivate];
        NSMutableArray* ws = [NSMutableArray array];
        for (int i = 0; i < nbuf; i++) {
            id<MTLBuffer> b = [gDevice newBufferWithLength:(size_t)K*N*es options:MTLResourceStorageModePrivate];
            if (b == nil) return -2.0;
            [ws addObject:b];
        }
        if (aBuf == nil || cBuf == nil) return -2.0;
        MPSMatrixDescriptor* aDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:K rowBytes:(size_t)K*es dataType:dt];
        MPSMatrixDescriptor* bDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:K columns:N rowBytes:(size_t)N*es dataType:dt];
        MPSMatrixDescriptor* cDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:(size_t)N*es dataType:dt];
        MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:aBuf descriptor:aDesc];
        MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:cBuf descriptor:cDesc];
        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:gDevice transposeLeft:NO transposeRight:NO
            resultRows:M resultColumns:N interiorColumns:K alpha:1.0 beta:0.0];
        double best = 1e18;
        for (int t = 0; t < 7; t++) {
            id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
            if (cmd == nil) return -3.0;
            for (int i = 0; i < nbuf; i++) {
                MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:ws[i] descriptor:bDesc];
                [mm encodeToCommandBuffer:cmd leftMatrix:mA rightMatrix:mB resultMatrix:mC];
            }
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return -4.0;
            double d = (double)(cmd.GPUEndTime - cmd.GPUStartTime) / (double)nbuf;
            if (d < best) best = d;
        }
        return best;
    }
}

// A straightforward tiled simdgroup GEMM, written to PRICE the "hand-write a GEMM to beat MPS"
// question rather than to ship. 64x64 output tile per threadgroup, 8 simdgroups of 32 threads, K
// walked in 16-wide chunks staged through threadgroup memory. f16 in, f32 accumulate.
//
// This is the textbook shape — if it lands far below MPS the direction is closed cheaply; if it
// lands close, tuning it further is worth a real attempt.
static NSString* const kSGGemmSource =
    @"#include <metal_stdlib>\n"
     "#include <metal_simdgroup_matrix>\n"
     "using namespace metal;\n"
     "kernel void sg_gemm_f16(device const half* A [[buffer(0)]],\n"
     "                        device const half* B [[buffer(1)]],\n"
     "                        device float* C [[buffer(2)]],\n"
     "                        constant int* P [[buffer(3)]],\n"
     "                        uint2 tg [[threadgroup_position_in_grid]],\n"
     "                        ushort tid [[thread_index_in_threadgroup]],\n"
     "                        ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
     "  const int BM=64, BN=32, BK=16;\n"
     "  int M=P[0], K=P[1], N=P[2];\n"
     "  int n0=(int)tg.x*BN, m0=(int)tg.y*BM;\n"
     "  threadgroup half sA[BM*BK];\n"
     "  threadgroup half sB[BK*BN];\n"
     "  simdgroup_float8x8 acc[4];\n"
     "  for (short j=0;j<4;j++) acc[j]=make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
     "  for (int k0=0; k0<K; k0+=BK){\n"
     "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "    for (int idx=(int)tid; idx<BM*BK; idx+=256){\n"
     "      int m=idx/BK, kk=idx%BK;\n"
     "      sA[idx] = (m0+m<M && k0+kk<K) ? A[(m0+m)*K + k0+kk] : (half)0.0h;\n"
     "    }\n"
     "    for (int idx=(int)tid; idx<BK*BN; idx+=256){\n"
     "      int kk=idx/BN, n=idx%BN;\n"
     "      sB[idx] = (k0+kk<K && n0+n<N) ? B[(k0+kk)*N + n0+n] : (half)0.0h;\n"
     "    }\n"
     "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "    for (int kk=0; kk<BK; kk+=8){\n"
     "      simdgroup_half8x8 a;\n"
     "      simdgroup_load(a, sA + (int)sg*8*BK + kk, BK);\n"
     "      for (short j=0;j<4;j++){\n"
     "        simdgroup_half8x8 b;\n"
     "        simdgroup_load(b, sB + kk*BN + j*8, BN);\n"
     "        simdgroup_multiply_accumulate(acc[j], a, b, acc[j]);\n"
     "      }\n"
     "    }\n"
     "  }\n"
     "  threadgroup float sC[BM*BN];\n"
     "  for (short j=0;j<4;j++) simdgroup_store(acc[j], sC + (int)sg*8*BN + j*8, BN);\n"
     "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  for (int idx=(int)tid; idx<BM*BN; idx+=256){\n"
     "    int m=idx/BN, n=idx%BN;\n"
     "    if (m0+m<M && n0+n<N) C[(m0+m)*N + n0+n] = sC[idx];\n"
     "  }\n"
     "}\n";

static id<MTLComputePipelineState> gSGGemm = nil;

// mtl_probe_sg_gemm times the hand-written GEMM at [M,K]x[K,N] and returns best GPU seconds.
double mtl_probe_sg_gemm(int M, int K, int N, int reps) {
    if (ensure_init() != 0) return -1.0;
    if (gSGGemm == nil) {
        NSError* err = nil;
        id<MTLLibrary> lib = [gDevice newLibraryWithSource:kSGGemmSource options:nil error:&err];
        if (lib == nil) { fprintf(stderr, "metal: sg_gemm build failed: %s\n", err?[[err localizedDescription] UTF8String]:"?"); return -2.0; }
        id<MTLFunction> fn = [lib newFunctionWithName:@"sg_gemm_f16"];
        if (fn == nil) return -3.0;
        gSGGemm = [gDevice newComputePipelineStateWithFunction:fn error:&err];
        if (gSGGemm == nil) return -4.0;
    }
    if (reps < 1) reps = 1;
    @autoreleasepool {
        id<MTLBuffer> a = [gDevice newBufferWithLength:(size_t)M*K*2 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b = [gDevice newBufferWithLength:(size_t)K*N*2 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> c = [gDevice newBufferWithLength:(size_t)M*N*4 options:MTLResourceStorageModePrivate];
        if (a == nil || b == nil || c == nil) return -5.0;
        int P[3] = {M, K, N};
        double best = 1e18;
        for (int t = 0; t < 9; t++) {
            id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
            for (int i = 0; i < reps; i++) {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:gSGGemm];
                [e setBuffer:a offset:0 atIndex:0];
                [e setBuffer:b offset:0 atIndex:1];
                [e setBuffer:c offset:0 atIndex:2];
                [e setBytes:P length:sizeof(P) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((N+31)/32, (M+63)/64, 1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                [e endEncoding];
            }
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return -6.0;
            double d = (double)(cmd.GPUEndTime - cmd.GPUStartTime) / (double)reps;
            if (d < best) best = d;
        }
        return best;
    }
}

// mtl_check_sg_gemm runs the hand-written GEMM on caller-supplied f32 data (converted to f16 on the
// way in) and returns the f32 result, so its correctness can be checked against a reference. The
// timing probe uses uninitialised private buffers and would happily report a fast wrong kernel.
int mtl_check_sg_gemm(const float* A, const float* B, float* C, int M, int K, int N) {
    if (ensure_init() != 0) return -1;
    if (mtl_probe_sg_gemm(8, 8, 8, 1) < 0) return -2;   // forces pipeline build
    @autoreleasepool {
        uint16_t* ah = (uint16_t*)malloc((size_t)M*K*2);
        uint16_t* bh = (uint16_t*)malloc((size_t)K*N*2);
        if (ah == NULL || bh == NULL) { free(ah); free(bh); return -3; }
        for (int i = 0; i < M*K; i++) { __fp16 v = (__fp16)A[i]; memcpy(&ah[i], &v, 2); }
        for (int i = 0; i < K*N; i++) { __fp16 v = (__fp16)B[i]; memcpy(&bh[i], &v, 2); }
        id<MTLBuffer> a = [gDevice newBufferWithBytes:ah length:(size_t)M*K*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b = [gDevice newBufferWithBytes:bh length:(size_t)K*N*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> c = [gDevice newBufferWithLength:(size_t)M*N*4 options:MTLResourceStorageModeShared];
        free(ah); free(bh);
        if (a == nil || b == nil || c == nil) return -4;
        int P[3] = {M, K, N};
        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
        [e setComputePipelineState:gSGGemm];
        [e setBuffer:a offset:0 atIndex:0];
        [e setBuffer:b offset:0 atIndex:1];
        [e setBuffer:c offset:0 atIndex:2];
        [e setBytes:P length:sizeof(P) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((N+31)/32, (M+63)/64, 1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [e endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -5;
        memcpy(C, [c contents], (size_t)M*N*4);
        return 0;
    }
}

// mtl_probe_read_bw times a pure streaming read over `bytes` of device memory with the same
// threadgroup shape the cooperative quantized matmul uses, and returns the best GPU seconds. It does
// no dequantization, so comparing it against the real kernel separates "we are at the memory
// ceiling" from "we are limited by the dequant ALU". Returns <0 on failure.
static NSString* const kReadBWSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void read_bw(device const uint4* W [[buffer(0)]],\n"
     "                    device uint* O [[buffer(1)]],\n"
     "                    constant int* P [[buffer(2)]],\n"
     "                    uint tg [[threadgroup_position_in_grid]],\n"
     "                    ushort t [[thread_index_in_threadgroup]]) {\n"
     "  int n4=P[0], per=P[1];\n"
     "  uint4 acc=uint4(0);\n"
     "  int base=(int)tg*per;\n"
     "  for (int i=(int)t; i<per; i+=64){ int j=base+i; if (j<n4) acc^=W[j]; }\n"
     "  if ((acc.x|acc.y|acc.z|acc.w)==0xFFFFFFFFu) O[tg]=1;\n"
     "}\n";
static id<MTLComputePipelineState> gReadBW = nil;
double mtl_probe_read_bw(double bytes, int reps) {
    if (ensure_init() != 0) return -1.0;
    if (reps < 1) reps = 1;
    @autoreleasepool {
        if (gReadBW == nil) {
            NSError* err = nil;
            id<MTLLibrary> lib = [gDevice newLibraryWithSource:kReadBWSource options:nil error:&err];
            if (lib == nil) { fprintf(stderr, "metal: read_bw build failed: %s\n", err?[[err localizedDescription] UTF8String]:"?"); return -2.0; }
            id<MTLFunction> fn = [lib newFunctionWithName:@"read_bw"];
            if (fn == nil) return -3.0;
            gReadBW = [gDevice newComputePipelineStateWithFunction:fn error:&err];
            if (gReadBW == nil) return -4.0;
        }
        size_t nb = (size_t)bytes;
        id<MTLBuffer> wBuf = [gDevice newBufferWithLength:nb options:MTLResourceStorageModePrivate];
        id<MTLBuffer> oBuf = [gDevice newBufferWithLength:65536 options:MTLResourceStorageModePrivate];
        if (wBuf == nil || oBuf == nil) return -5.0;
        int n4 = (int)(nb / 16);
        int groups = 1408;                 // same threadgroup count the N=5632 coop dispatch uses
        int per = (n4 + groups - 1) / groups;
        int P[2] = {n4, per};
        double best = 1e18;
        for (int t = 0; t < 9; t++) {
            id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
            for (int i = 0; i < reps; i++) {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:gReadBW];
                [enc setBuffer:wBuf offset:0 atIndex:0];
                [enc setBuffer:oBuf offset:0 atIndex:1];
                [enc setBytes:P length:sizeof(P) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
                [enc endEncoding];
            }
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return -6.0;
            double d = (double)(cmd.GPUEndTime - cmd.GPUStartTime) / (double)reps;
            if (d < best) best = d;
        }
        return best;
    }
}

// mtl_probe_gemm_dtype times an MPS GEMM [M,K]x[K,N] in f16 or f32 and returns the best
// per-GEMM GPU seconds. Self-contained (allocates its own private buffers, contents irrelevant to
// timing) so the f16 question can be answered before any of the f16 dequant/convert plumbing is
// built. Returns <0 on failure.
double mtl_probe_gemm_dtype(int M, int K, int N, int f16, int reps) {
    if (ensure_init() != 0) return -1.0;
    if (reps < 1) reps = 1;
    @autoreleasepool {
        size_t es = f16 ? sizeof(uint16_t) : sizeof(float);
        MPSDataType dt = f16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
        id<MTLBuffer> aBuf = [gDevice newBufferWithLength:(size_t)M*K*es options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bBuf = [gDevice newBufferWithLength:(size_t)K*N*es options:MTLResourceStorageModePrivate];
        id<MTLBuffer> cBuf = [gDevice newBufferWithLength:(size_t)M*N*es options:MTLResourceStorageModePrivate];
        if (aBuf == nil || bBuf == nil || cBuf == nil) return -2.0;
        MPSMatrixDescriptor* aDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:K rowBytes:(size_t)K*es dataType:dt];
        MPSMatrixDescriptor* bDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:K columns:N rowBytes:(size_t)N*es dataType:dt];
        MPSMatrixDescriptor* cDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:(size_t)N*es dataType:dt];
        MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:aBuf descriptor:aDesc];
        MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:bBuf descriptor:bDesc];
        MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:cBuf descriptor:cDesc];
        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:gDevice transposeLeft:NO transposeRight:NO
            resultRows:M resultColumns:N interiorColumns:K alpha:1.0 beta:0.0];
        double best = 1e18;
        for (int t = 0; t < 9; t++) {
            id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
            if (cmd == nil) return -3.0;
            for (int i = 0; i < reps; i++) {
                [mm encodeToCommandBuffer:cmd leftMatrix:mA rightMatrix:mB resultMatrix:mC];
            }
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return -4.0;
            double d = (double)(cmd.GPUEndTime - cmd.GPUStartTime) / (double)reps;
            if (d < best) best = d;
        }
        return best;
    }
}

static id<MTLLibrary> gated_delta_library(const char *source, size_t sourceLen) {
    static dispatch_once_t once;
    static id<MTLLibrary> library;
    dispatch_once(&once, ^{
        NSString *text = [[NSString alloc] initWithBytes:source length:sourceLen encoding:NSUTF8StringEncoding];
        library = [gDevice newLibraryWithSource:text options:nil error:NULL];
    });
    return library;
}

static id<MTLComputePipelineState> gated_delta_pipeline(const char *source, size_t sourceLen, bool saveFirst, bool independent) {
    static dispatch_once_t pipelineOnce[3];
    static id<MTLComputePipelineState> pipelines[3];
    unsigned slot = independent ? 2 : saveFirst;
    dispatch_once(&pipelineOnce[slot], ^{
        MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
        [values setConstantValue:&saveFirst type:MTLDataTypeBool atIndex:0];
        [values setConstantValue:&independent type:MTLDataTypeBool atIndex:1];
        id<MTLFunction> fn = [gated_delta_library(source, sourceLen) newFunctionWithName:@"gated_delta128" constantValues:values error:NULL];
        if (fn) pipelines[slot] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    return pipelines[slot];
}

// A host step uses the same four lanes and eight float4 accumulations per
// lane as gated_delta128. memcpy also accepts word-aligned Go subslices.
typedef float DeltaVector __attribute__((ext_vector_type(4)));

static inline DeltaVector delta_load(const float *p) {
    DeltaVector x;
    memcpy(&x, p, sizeof x);
    return x;
}

static inline float delta_reduce(const DeltaVector lanes[4]) {
    float sums[4];
    for (int i = 0; i < 4; ++i) {
        DeltaVector x = lanes[i];
        sums[i] = ((x[0] + x[1]) + x[2]) + x[3];
    }
    return (sums[0] + sums[1]) + (sums[2] + sums[3]);
}

static inline void delta_step_range(const float *previous, float *memory,
                                    const float *q, const float *k, const float *v,
                                    const float *decay, const float *beta, float *out,
                                    int key_heads, int begin, int end) {
    for (int h = begin; h < end; ++h) {
        const float *key = k + (h % key_heads) * 128;
        const float *query = q + (h % key_heads) * 128;
        const float retention = decay[h], beta_h = beta[h];
        for (int feature = 0; feature < 128; ++feature) {
            int row = h * 128 + feature;
            const float *input = previous + row * 128;
            float *s = memory + row * 128;
            DeltaVector prediction[4] = {0}, projection[4] = {0};
            for (int j = 0; j < 128; j += 16) {
#pragma clang loop unroll(full)
                for (int lane = 0; lane < 4; ++lane) {
                    int i = j + 4*lane;
                    DeltaVector x = delta_load(input + i) * retention;
                    memcpy(s + i, &x, sizeof x);
                    prediction[lane] = __builtin_elementwise_fma(x, delta_load(key + i), prediction[lane]);
                }
            }
            DeltaVector delta = (v[row] - delta_reduce(prediction)) * beta_h;
            for (int j = 0; j < 128; j += 16) {
#pragma clang loop unroll(full)
                for (int lane = 0; lane < 4; ++lane) {
                    int i = j + 4*lane;
                    DeltaVector x = __builtin_elementwise_fma(delta_load(key + i), delta, delta_load(s + i));
                    memcpy(s + i, &x, sizeof x);
                    projection[lane] = __builtin_elementwise_fma(x, delta_load(query + i), projection[lane]);
                }
            }
            out[row] = delta_reduce(projection);
        }
    }
}

typedef struct {
    const float *state;
    float *next;
    const float *query;
    const float *key;
    const float *value;
    const float *decay;
    const float *beta;
    float *out;
    int key_heads;
    int value_heads;
    int groups;
} DeltaStepJob;

static void delta_step_heads(void *arg, size_t group) {
    const DeltaStepJob *p = arg;
    int begin = (int)((size_t)p->value_heads * group / p->groups);
    int end = (int)((size_t)p->value_heads * (group + 1) / p->groups);
    delta_step_range(p->state, p->next, p->query, p->key, p->value, p->decay, p->beta,
                     p->out, p->key_heads, begin, end);
}

void mtl_host_gated_delta_step(void *state, void *next, const float *q, const float *k,
                               const float *v, const float *decay, const float *beta,
                               float *out, int key_heads, int value_heads, int groups) {
    id<MTLBuffer> first = (__bridge id<MTLBuffer>)state;
    id<MTLBuffer> second = (__bridge id<MTLBuffer>)next;
    const float *previous = first.contents;
    float *memory = second.contents;
    if (groups == 1) {
        delta_step_range(previous, memory, q, k, v, decay, beta, out, key_heads, 0, value_heads);
        return;
    }
    DeltaStepJob job = {previous, memory, q, k, v, decay, beta, out, key_heads, value_heads, groups};
    dispatch_apply_f(groups, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &job, delta_step_heads);
}

typedef struct {
    float *first;
    float *second;
    const float *query;
    const float *key;
    const float *value;
    const float *decay;
    const float *beta;
    float *out;
    int key_heads;
    int value_heads;
    int groups;
} DeltaPairJob;

static void delta_pair_heads(void *arg, size_t group) {
    const DeltaPairJob *p = arg;
    int begin = (int)((size_t)p->value_heads * group / p->groups);
    int end = (int)((size_t)p->value_heads * (group + 1) / p->groups);
    for (int h = begin; h < end; ++h) {
        int base = (h % p->key_heads) * 128;
        const float *k0 = p->key + base;
        const float *k1 = k0 + p->key_heads * 128;
        const float *q0 = p->query + base;
        const float *q1 = q0 + p->key_heads * 128;
        const float decay0 = p->decay[h], decay1 = p->decay[p->value_heads + h];
        const float beta0 = p->beta[h], beta1 = p->beta[p->value_heads + h];

        for (int row = h * 128; row < (h + 1) * 128; ++row) {
            float *first = p->first + row * 128;
            float *second = p->second + row * 128;
            DeltaVector prediction0[4] = {0}, projection0[4] = {0};
            DeltaVector prediction1[4] = {0}, projection1[4] = {0};

            for (int j = 0; j < 128; j += 16) {
#pragma clang loop unroll(full)
                for (int lane = 0; lane < 4; ++lane) {
                    int i = j + 4 * lane;
                    DeltaVector scaled = delta_load(first + i) * decay0;
                    prediction0[lane] = __builtin_elementwise_fma(scaled, delta_load(k0 + i), prediction0[lane]);
                }
            }

            // Keep the first state for a rejected second token, and form its
            // readout and the second prediction during this same row pass.
            DeltaVector correction0 = (p->value[row] - delta_reduce(prediction0)) * beta0;
            for (int j = 0; j < 128; j += 16) {
#pragma clang loop unroll(full)
                for (int lane = 0; lane < 4; ++lane) {
                    int i = j + 4 * lane;
                    DeltaVector updated = __builtin_elementwise_fma(delta_load(k0 + i), correction0,
                                                                    delta_load(first + i) * decay0);
                    memcpy(first + i, &updated, sizeof updated);
                    projection0[lane] = __builtin_elementwise_fma(updated, delta_load(q0 + i), projection0[lane]);
                    prediction1[lane] = __builtin_elementwise_fma(updated * decay1, delta_load(k1 + i), prediction1[lane]);
                }
            }
            p->out[row] = delta_reduce(projection0);

            int row1 = p->value_heads * 128 + row;
            DeltaVector correction1 = (p->value[row1] - delta_reduce(prediction1)) * beta1;
            for (int j = 0; j < 128; j += 16) {
#pragma clang loop unroll(full)
                for (int lane = 0; lane < 4; ++lane) {
                    int i = j + 4 * lane;
                    DeltaVector updated = __builtin_elementwise_fma(delta_load(k1 + i), correction1,
                                                                    delta_load(first + i) * decay1);
                    memcpy(second + i, &updated, sizeof updated);
                    projection1[lane] = __builtin_elementwise_fma(updated, delta_load(q1 + i), projection1[lane]);
                }
            }
            p->out[row1] = delta_reduce(projection1);
        }
    }
}

void mtl_host_gated_delta_pair(void *first, void *second, const float *query, const float *key,
                               const float *value, const float *decay, const float *beta,
                               float *out, int key_heads, int value_heads, int groups) {
    id<MTLBuffer> first_buffer = (__bridge id<MTLBuffer>)first;
    id<MTLBuffer> second_buffer = (__bridge id<MTLBuffer>)second;
    DeltaPairJob job = {first_buffer.contents, second_buffer.contents, query, key, value, decay, beta,
                        out, key_heads, value_heads, groups};
    if (groups == 1) {
        delta_pair_heads(&job, 0);
    } else {
        dispatch_apply_f(groups, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &job, delta_pair_heads);
    }
}

int mtl_gated_delta_available(const char *source, size_t sourceLen) {
    id<MTLComputePipelineState> p = gated_delta_pipeline(source, sourceLen, false, false);
    return p && p.threadExecutionWidth >= 4 && p.maxTotalThreadsPerThreadgroup >= 64;
}

int mtl_recorder_gated_delta_prepare(void *rec, const char *source, size_t sourceLen, void **buffers,
                                    int start, int tokens, int keyHeads, int valueHeads, int taps, int qkvStride, size_t historyOffset, const uint32_t *states, int barrierBefore) {
    bool independent = states != NULL;
    static dispatch_once_t once[2];
    static id<MTLComputePipelineState> pipelines[2];
    dispatch_once(&once[independent], ^{
        MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
        [values setConstantValue:&independent type:MTLDataTypeBool atIndex:1];
        id<MTLFunction> fn = [gated_delta_library(source, sourceLen) newFunctionWithName:@"gated_delta_prepare128"
                                                                     constantValues:values error:NULL];
        if (fn) pipelines[independent] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    id<MTLComputePipelineState> prepare = pipelines[independent];
    if (prepare.threadExecutionWidth != 32 || prepare.maxTotalThreadsPerThreadgroup < 32) return -6;
    if (barrierBefore) recorder_memory_barrier(rec);
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"gated_delta128.prepare");
    if (!enc) return -3;
    [enc setComputePipelineState:prepare];
    size_t keyOffset = (size_t)start * keyHeads * 128 * sizeof(float);
    size_t gateOffset = (size_t)start * valueHeads * sizeof(float);
    size_t offsets[11] = {(size_t)start * qkvStride * sizeof(float), 2 * gateOffset, 0,
        historyOffset, 0, 0, keyOffset, keyOffset, 128 * gateOffset, gateOffset, gateOffset};
    for (NSUInteger i = 0; i < 11; i++) {
        [enc setBuffer:(__bridge id<MTLBuffer>)buffers[i] offset:offsets[i] atIndex:i];
    }
    uint32_t shape[] = {(uint32_t)keyHeads, (uint32_t)valueHeads, (uint32_t)taps, (uint32_t)qkvStride};
    [enc setBytes:shape length:sizeof(shape) atIndex:11];
    if (states) [enc setBytes:states length:2 * (size_t)tokens * sizeof(uint32_t) atIndex:12];
    [enc dispatchThreadgroups:MTLSizeMake(2 * keyHeads + valueHeads + 1, tokens, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

static id<MTLComputePipelineState> gated_delta_output_pipeline(const char *source, size_t sourceLen, int silu) {
    static dispatch_once_t once[2];
    static id<MTLComputePipelineState> pipelines[2];
    silu = silu != 0;
    dispatch_once(&once[silu], ^{
        NSString *name = silu ? @"gated_delta_output128_silu" : @"gated_delta_output128";
        id<MTLFunction> fn = [gated_delta_library(source, sourceLen) newFunctionWithName:name];
        if (fn) pipelines[silu] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    return pipelines[silu];
}

int mtl_recorder_gated_delta_output(void *rec, const char *source, size_t sourceLen,
                                   void *input, void *gate, void *gain, void *out,
                                   int tokens, int heads, int gateStride, int gateOffset, float eps, int silu, int barrierBefore) {
    id<MTLComputePipelineState> output = gated_delta_output_pipeline(source, sourceLen, silu);
    if (output.threadExecutionWidth != 32 || output.maxTotalThreadsPerThreadgroup < 32) return -6;
    if (barrierBefore) recorder_memory_barrier(rec);
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"gated_delta128.output");
    if (!enc) return -3;
    [enc setComputePipelineState:output];
    [enc setBuffer:(__bridge id<MTLBuffer>)input offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)gate offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)gain offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:3];
    struct { uint32_t heads, gateStride, gateOffset; float epsilon; } shape = {heads, gateStride, gateOffset, eps};
    [enc setBytes:&shape length:sizeof(shape) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(heads, tokens, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

int mtl_recorder_gated_delta(void *rec, const char *source, size_t sourceLen,
                             void *q, void *k, void *v, void *decay, void *beta,
                             void *parent, void *first, void *next, void *out,
                             int start, int tokens, int keyHeads, int valueHeads, size_t stateOffset, const uint32_t *states, int barrierBefore) {
    id<MTLComputePipelineState> pipeline = gated_delta_pipeline(source, sourceLen, first != NULL, states != NULL);
    if (!pipeline || pipeline.threadExecutionWidth < 4 || pipeline.maxTotalThreadsPerThreadgroup < 64) return -6;
    if (barrierBefore) recorder_memory_barrier(rec);
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, first ? @"gated_delta128.pair" : @"gated_delta128");
    if (!enc) return -3;
    NSUInteger keyOff = (NSUInteger)start * keyHeads * 128 * sizeof(float);
    NSUInteger gateOff = (NSUInteger)start * valueHeads * sizeof(float);
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:(__bridge id<MTLBuffer>)q offset:keyOff atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)k offset:keyOff atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)v offset:gateOff * 128 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)decay offset:gateOff atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)beta offset:gateOff atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)parent offset:stateOffset atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:gateOff * 128 atIndex:6];
    uint32_t shape[] = {(uint32_t)tokens, (uint32_t)keyHeads, (uint32_t)valueHeads};
    [enc setBytes:shape length:sizeof(shape) atIndex:7];
    [enc setBuffer:(__bridge id<MTLBuffer>)next offset:stateOffset atIndex:8];
    [enc setBuffer:(__bridge id<MTLBuffer>)(first ?: next) offset:stateOffset atIndex:9];
    if (states) [enc setBytes:states length:2 * (size_t)tokens * sizeof(uint32_t) atIndex:10];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)valueHeads * 128 * 4, states ? tokens : 1, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

static NSString* const kDecodeRMSNormSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "constant ushort width [[function_constant(0)]];\n"
     "constant bool addResidual [[function_constant(1)]];\n"
     "kernel void decode_rmsnorm(device float4 *x [[buffer(0)]], device const float4 *gamma [[buffer(1)]],\n"
     "    device float4 *out [[buffer(2)]], constant float &eps [[buffer(3)]],\n"
     "    device const float4 *update [[buffer(4),function_constant(addResidual)]],\n"
     "    ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],\n"
     "    ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
     "  constexpr ushort threads=256;\n"
     "  ushort items=width/(threads*4);\n"
     "  float4 data[4], sum=0.f;\n"
     "  for (ushort i=0;i<items;++i) {\n"
     "    ushort j=i*threads+tid;\n"
     "    float4 v=x[j];\n"
     "    if(addResidual) { v+=update[j]; x[j]=v; }\n"
     "    data[i]=v;sum=fma(v,v,sum);\n"
     "  }\n"
     "  float total=simd_sum(dot(sum,float4(1.f)));\n"
     "  if(threads>32) {\n"
     "    threadgroup float partials[threads/32];\n"
     "    if(lane==0) partials[sg]=total;\n"
     "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "    total=0.f;\n"
     "    for(ushort i=0;i<threads/32;++i) total+=partials[i];\n"
     "  }\n"
     "  float norm=rsqrt(total/float(width)+eps);\n"
     "  for (ushort i=0;i<items;++i) { ushort j=i*threads+tid;out[j]=data[i]*norm*gamma[j]; }\n"
     "}\n"
     "constant ushort q8InputWidth [[function_constant(2)]];\n"
     "kernel void rmsnorm_q8_project(device const float4 *input [[buffer(0)]], device const float4 *gain [[buffer(1)]],\n"
     "    device const uchar *weight [[buffer(2)]], device float4 *normalized [[buffer(3)]], device float *out [[buffer(4)]],\n"
     "    constant float &eps [[buffer(5)]], uint row [[threadgroup_position_in_grid]],\n"
     "    ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],\n"
     "    ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
     "    constexpr ushort threads=256;\n"
     "    const ushort inputs=q8InputWidth, blocks=inputs/32;\n"
     "    const ushort chunk=tid%8;\n"
     "    device const uchar *rowWeights=weight+row*blocks*34;\n"
     "    float sum=0;\n"
     "    float4 squares=0;\n"
     "    for(ushort block=tid/8;block<blocks;block+=threads/8) {\n"
     "        uint i=block*8+chunk;\n"
     "        float4 raw=input[i];\n"
     "        float4 weighted=raw*gain[i];\n"
     "        squares=fma(raw,raw,squares);\n"
     "        device const uchar *w=rowWeights+block*34;\n"
     "        float scale=float(*(device const half*)w);\n"
     "        device const char2 *q=(device const char2*)(w+2+4*chunk);\n"
     "        float4 values=float4(float2(q[0]),float2(q[1]));\n"
     "        sum+=dot(weighted,values)*scale;\n"
     "    }\n"
     "    threadgroup float2 partials[threads/32];\n"
     "    float2 pair=float2(simd_sum(dot(squares,float4(1))),simd_sum(sum));\n"
     "    if(lane==0) partials[sg]=pair;\n"
     "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "    if(row!=0 && tid!=0) return;\n"
     "    float2 total=0;\n"
     "    for(ushort i=0;i<threads/32;++i) total+=partials[i];\n"
     "    float norm=rsqrt(total.x/float(inputs)+eps);\n"
     "    // One group also materializes the normalized row for sibling projections.\n"
     "    if(row==0) {\n"
     "        for(ushort i=tid;i<inputs/4;i+=threads)\n"
     "            normalized[i]=input[i]*norm*gain[i];\n"
     "    }\n"
     "    if(tid==0)out[row]=total.y*norm;\n"
     "}\n";

static id<MTLLibrary> decode_rmsnorm_library(void) {
    static dispatch_once_t init;
    static id<MTLLibrary> library;
    dispatch_once(&init, ^{
        if ([gDevice.name hasPrefix:@"Apple M2"])
            library = [gDevice newLibraryWithSource:kDecodeRMSNormSource options:nil error:NULL];
    });
    return library;
}

int mtl_recorder_rmsnorm_q8_project(void *rec, void *x, void *gain, void *weights, size_t offset,
                                    void *normalized, void *out, int inputs, int outputs, float eps, int barrierBefore) {
    if (![gDevice.name isEqualToString:@"Apple M2 Pro"]) return 1;
    const unsigned slot = inputs == 5120 ? 1 : 0;
    static dispatch_once_t init[2];
    static id<MTLComputePipelineState> pipelines[2];
    dispatch_once(&init[slot], ^{
        uint16_t width = inputs;
        MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
        [values setConstantValue:&width type:MTLDataTypeUShort atIndex:2];
        id<MTLFunction> fn = [decode_rmsnorm_library() newFunctionWithName:@"rmsnorm_q8_project"
                                                             constantValues:values error:NULL];
        if (fn) pipelines[slot] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    id<MTLComputePipelineState> pipe = pipelines[slot];
    if (pipe.threadExecutionWidth != 32 || pipe.maxTotalThreadsPerThreadgroup < 256) return 1;
    if (barrierBefore) recorder_memory_barrier(rec);
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"rmsnorm.q8_0");
    if (!enc) return -3;
    [enc setComputePipelineState:pipe];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)gain offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)weights offset:offset atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)normalized offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:4];
    [enc setBytes:&eps length:sizeof eps atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(outputs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

static bool encode_decode_rmsnorm(void *rec, void *x, void *g, void *out, void *update, int dim, float eps, int barrierBefore) {
    if (dim < 2048 || dim > 4096 || dim % 1024) return false;
    bool add = update != NULL;
    unsigned config = dim / 1024 - 2;
    static dispatch_once_t init[3][2];
    static id<MTLComputePipelineState> pipelines[3][2];
    dispatch_once(&init[config][add], ^{
        uint16_t width = dim;
        MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
        [values setConstantValue:&width type:MTLDataTypeUShort atIndex:0];
        [values setConstantValue:&add type:MTLDataTypeBool atIndex:1];
        id<MTLFunction> fn = [decode_rmsnorm_library() newFunctionWithName:@"decode_rmsnorm" constantValues:values error:NULL];
        if (fn) pipelines[config][add] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    id<MTLComputePipelineState> pipe = pipelines[config][add];
    if (pipe.threadExecutionWidth != 32 || pipe.maxTotalThreadsPerThreadgroup < 256) return false;
    if (barrierBefore) recorder_memory_barrier(rec);
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, add ? @"rmsnorm.residual" : @"rmsnorm.decode");
    [enc setComputePipelineState:pipe];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)g offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:2];
    [enc setBytes:&eps length:sizeof(eps) atIndex:3];
    if (add) [enc setBuffer:(__bridge id<MTLBuffer>)update offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    recorder_end_compute_encoder(rec, enc);
    return true;
}

int mtl_recorder_residual_rmsnorm(void *rec, void *residual, void *update, void *gain, void *out,
                                   int dim, float eps, int barrierBefore) {
    return encode_decode_rmsnorm(rec, residual, gain, out, update, dim, eps, barrierBefore) ? 0 : 1;
}

// mtl_recorder_rmsnorm encodes O = rmsnorm(X)·gamma over device buffers xh (rows×dim),
// gh (dim gamma weights), oh (rows×dim) into the recorder's command buffer. Cooperative
// kernel: one 256-thread threadgroup per row (§T345). No commit.
int mtl_recorder_rmsnorm(void* rec, void* xh, void* gh, void* oh, int rows, int dim, float eps, int barrierBefore) {
    if (rec == NULL || xh == NULL || gh == NULL || oh == NULL) return -2;
    if (rows == 1 && encode_decode_rmsnorm(rec, xh, gh, oh, NULL, dim, eps, barrierBefore)) return 0;
    if (ensure_rmsnorm() != 0) return -6;
    if (barrierBefore) recorder_memory_barrier(rec);
    id<MTLBuffer> xb = (__bridge id<MTLBuffer>)xh;
    id<MTLBuffer> gb = (__bridge id<MTLBuffer>)gh;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)oh;
    int P[2] = {rows, dim};
    float E[1] = {eps};
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"rmsnorm");
    [enc setComputePipelineState:gRMSNorm];
    [enc setBuffer:xb offset:0 atIndex:0];
    [enc setBuffer:gb offset:0 atIndex:1];
    [enc setBuffer:ob offset:0 atIndex:2];
    [enc setBytes:P length:sizeof(P) atIndex:3];
    [enc setBytes:E length:sizeof(E) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

int mtl_recorder_qk_head_norm(void *rec, void *q, void *k, void *qGain, void *kGain, int seq,
                              int strideQ, int strideK, int offsetK, int headsQ, int headsK, int dim, float qEps, float kEps,
                              int barrierBefore) {
    if (ensure_rmsnorm() != 0 || !gRMSNormQK) return -6;
    if (barrierBefore) recorder_memory_barrier(rec);
    int shape[] = {strideQ, strideK, offsetK, headsQ, dim};
    float eps[] = {qEps, kEps};
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"rmsnorm.qk");
    [enc setComputePipelineState:gRMSNormQK];
    [enc setBuffer:(__bridge id<MTLBuffer>)q offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)k offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)qGain offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)kGain offset:0 atIndex:3];
    [enc setBytes:shape length:sizeof(shape) atIndex:4];
    [enc setBytes:eps length:sizeof(eps) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(headsQ + headsK, seq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

// mtl_recorder_layernorm encodes O = layernorm(X)·gamma + beta over device buffers xh (rows×dim),
// gh/bh (dim gamma/beta), oh (rows×dim) into the recorder's command buffer. Cooperative kernel:
// one 256-thread threadgroup per row (§T346). GPT-2-style norm (RMSNorm is the Llama variant). No commit.
int mtl_recorder_layernorm(void* rec, void* xh, void* gh, void* bh, void* oh, int rows, int dim, float eps) {
    if (rec == NULL || xh == NULL || gh == NULL || bh == NULL || oh == NULL) return -2;
    if (ensure_layernorm() != 0) return -6;
    id<MTLBuffer> xb = (__bridge id<MTLBuffer>)xh;
    id<MTLBuffer> gb = (__bridge id<MTLBuffer>)gh;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)bh;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)oh;
    int P[2] = {rows, dim};
    float E[1] = {eps};
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"layernorm");
    [enc setComputePipelineState:gLayerNorm];
    [enc setBuffer:xb offset:0 atIndex:0];
    [enc setBuffer:gb offset:0 atIndex:1];
    [enc setBuffer:bb offset:0 atIndex:2];
    [enc setBuffer:ob offset:0 atIndex:3];
    [enc setBytes:P length:sizeof(P) atIndex:4];
    [enc setBytes:E length:sizeof(E) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

// mtl_recorder_addbias encodes O[i,j] = X[i,j] + B[j] over device buffers (X,O [rows,n]; B [n])
// into the recorder's command buffer — the broadcast bias-add GPT's multi-token StepN needs
// (§T423; at rows=1 Binary add sufficed). No commit.
int mtl_recorder_addbias(void* rec, void* xh, void* bh, void* oh, int rows, int n, int barrierBefore) {
    if (rec == NULL || xh == NULL || bh == NULL || oh == NULL) return -2;
    if (ensure_addbias() != 0) return -6;
    if (barrierBefore) recorder_memory_barrier(rec);
    id<MTLBuffer> xb = (__bridge id<MTLBuffer>)xh;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)bh;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)oh;
    int P[2] = {rows, n};
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"addbias");
    [enc setComputePipelineState:gAddBias];
    [enc setBuffer:xb offset:0 atIndex:0];
    [enc setBuffer:bb offset:0 atIndex:1];
    [enc setBuffer:ob offset:0 atIndex:2];
    [enc setBytes:P length:sizeof(P) atIndex:3];
    int total = rows * n;
    NSUInteger tg = gAddBias.maxTotalThreadsPerThreadgroup;
    if ((NSUInteger)total < tg) tg = (NSUInteger)total;
    [enc dispatchThreads:MTLSizeMake(total,1,1) threadsPerThreadgroup:MTLSizeMake(tg,1,1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

// mtl_recorder_rope encodes O = RoPE(Q) over device buffers into the recorder's command
// buffer. Q,O are [seq,width]; invh holds `half` inverse frequencies. posOffset is the
// query's absolute start position (= KV-cache length at a decode step). No commit.
int mtl_recorder_rope(void* rec, void* qh, void* invh, void* oh,
                      int seq, int width, int heads, int hd, int half, int posOffset, float posDiv,
                      int elemOff, int barrierBefore) {
    if (rec == NULL || qh == NULL || invh == NULL || oh == NULL || elemOff < 0) return -2;
    if (ensure_rope() != 0) return -6;
    if (barrierBefore) recorder_memory_barrier(rec);
    id<MTLBuffer> qb = (__bridge id<MTLBuffer>)qh;
    id<MTLBuffer> ib = (__bridge id<MTLBuffer>)invh;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)oh;
    int P[6] = {seq, width, heads, hd, half, posOffset};
    float F[1] = {posDiv};
    int total = seq * heads * half;
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"rope");
    [enc setComputePipelineState:gRoPE];
    // elemOff is a float-element offset into Q AND O (the fused-QKV sub-row view, §T613);
    // Metal buffer-bind offsets are bytes with 4-byte alignment for float — no shader change.
    [enc setBuffer:qb offset:(NSUInteger)elemOff*4 atIndex:0];
    [enc setBuffer:ib offset:0 atIndex:1];
    [enc setBuffer:ob offset:(NSUInteger)elemOff*4 atIndex:2];
    [enc setBytes:P length:sizeof(P) atIndex:3];
    [enc setBytes:F length:sizeof(F) atIndex:4];
    NSUInteger tg = gRoPE.maxTotalThreadsPerThreadgroup;
    if ((NSUInteger)total < tg) tg = (NSUInteger)total;
    [enc dispatchThreads:MTLSizeMake(total,1,1) threadsPerThreadgroup:MTLSizeMake(tg,1,1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

// Rotate the query tails and assemble the replicated key tail and value cache together.
static NSString *const kMLACacheSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "\n"
     "kernel void prepare_mla_cache(device float *q [[buffer(0)]],\n"
     "    device const float *compressed [[buffer(1)]], device const float *kv [[buffer(2)]],\n"
     "    device const float *inv [[buffer(3)]], device float *keys [[buffer(4)]],\n"
     "    device float *values [[buffer(5)]], constant uint *p [[buffer(6)]],\n"
     "    constant float &posDiv [[buffer(7)]], uint3 id [[thread_position_in_grid]]) {\n"
     "    uint heads=p[0], nope=p[1], rope=p[2], value=p[3], rank=p[4], pos=p[5];\n"
     "    uint component=id.x, head=id.y, row=id.z;\n"
     "    uint qkWidth=nope+rope, kvWidth=nope+value, halfRope=rope/2;\n"
     "    ulong cacheHead=(ulong(pos)+row)*heads+head;\n"
     "    ulong projectionHead=ulong(row)*heads+head;\n"
     "    device float *key=keys+cacheHead*qkWidth;\n"
     "    device const float *expanded=kv+projectionHead*kvWidth;\n"
     "    if (component<nope) key[component]=expanded[component];\n"
     "    if (component<value) values[cacheHead*value+component]=expanded[nope+component];\n"
     "\n"
     "    if (component<halfRope) {\n"
     "        float angle=(float(pos+row)/posDiv)*inv[component];\n"
     "        float c=cos(angle), s=sin(angle);\n"
     "        device float *query=q+projectionHead*qkWidth+nope+component;\n"
     "        float qi=query[0], qih=query[halfRope];\n"
     "        query[0]=qi*c-qih*s;\n"
     "        query[halfRope]=qih*c+qi*s;\n"
     "\n"
     "        device const float *shared=compressed+ulong(row)*(rank+rope)+rank+component;\n"
     "        float ki=shared[0], kih=shared[halfRope];\n"
     "        key[nope+component]=ki*c-kih*s;\n"
     "        key[nope+component+halfRope]=kih*c+ki*s;\n"
     "    }\n"
     "}\n"
     "\n"
     "constant bool mlaHalfCache [[function_constant(0)]];\n"
     "inline void mla_store(device uchar *cache, ulong index, float value) {\n"
     "    if (mlaHalfCache) ((device half *)cache)[index]=half(value);\n"
     "    else ((device float *)cache)[index]=value;\n"
     "}\n"
     "// Project the non-positional query into the latent space and write one shared\n"
     "// cache row. The key weights are [heads, nope, rank], contiguous across lanes.\n"
     "kernel void prepare_mla_latents(device const float *q [[buffer(0)]],\n"
     "    device const float *compressed [[buffer(1)]], device const float *latent [[buffer(2)]],\n"
     "    device const float *keyWeights [[buffer(3)]], device const float *inv [[buffer(4)]],\n"
     "    device float *queries [[buffer(5)]], device uchar *cache [[buffer(6)]],\n"
     "    constant uint *p [[buffer(7)]], constant float &posDiv [[buffer(8)]],\n"
     "    uint3 id [[thread_position_in_grid]]) {\n"
     "    uint heads=p[0], nope=p[1], rope=p[2], rank=p[3], pos=p[4];\n"
     "    uint component=id.x, head=id.y, row=id.z;\n"
     "    uint stride=rank+rope, halfRope=rope/2;\n"
     "    ulong qHead=ulong(row)*heads+head;\n"
     "    device const float *source=q+qHead*(nope+rope);\n"
     "    device float *dest=queries+qHead*stride;\n"
     "    ulong entry=(ulong(pos)+row)*stride;\n"
     "    if (component<rank) {\n"
     "        device const float *weight=keyWeights+ulong(head)*nope*rank+component;\n"
     "        float sum=0.f;\n"
     "        for (uint i=0; i<nope; ++i) sum=fma(source[i],weight[ulong(i)*rank],sum);\n"
     "        dest[component]=sum;\n"
     "        if (head==0) mla_store(cache,entry+component,latent[ulong(row)*rank+component]);\n"
     "    } else if (component-rank<halfRope) {\n"
     "        uint pair=component-rank;\n"
     "        float angle=(float(pos+row)/posDiv)*inv[pair];\n"
     "        float c=cos(angle), s=sin(angle);\n"
     "        float qi=source[nope+pair], qih=source[nope+pair+halfRope];\n"
     "        dest[component]=qi*c-qih*s;\n"
     "        dest[component+halfRope]=qih*c+qi*s;\n"
     "        if (head==0) {\n"
     "            device const float *shared=compressed+ulong(row)*stride+component;\n"
     "            float ki=shared[0], kih=shared[halfRope];\n"
     "            mla_store(cache,entry+component,ki*c-kih*s);\n"
     "            mla_store(cache,entry+component+halfRope,kih*c+ki*s);\n"
     "        }\n"
     "    }\n"
     "}\n"
     "\n"
     "kernel void project_mla_latents(device const float *latent [[buffer(0)]],\n"
     "    device const float *weights [[buffer(1)]], device float *out [[buffer(2)]],\n"
     "    constant uint *p [[buffer(3)]], uint3 id [[thread_position_in_grid]]) {\n"
     "    uint heads=p[0], rank=p[1], width=p[2];\n"
     "    uint component=id.x, head=id.y, row=id.z;\n"
     "    ulong query=ulong(row)*heads+head;\n"
     "    device const float *source=latent+query*rank;\n"
     "    device const float *weight=weights+ulong(head)*rank*width+component;\n"
     "    float sum=0.f;\n"
     "    for (uint i=0; i<rank; ++i) sum=fma(source[i],weight[ulong(i)*width],sum);\n"
     "    out[query*width+component]=sum;\n"
     "}\n"
     "// Four SIMD groups reduce independent rank segments for each 32-value strip.\n"
     "kernel void project_mla_latents_split(device const float *latent [[buffer(0)]],\n"
     "    device const float *weights [[buffer(1)]], device float *out [[buffer(2)]],\n"
     "    constant uint *p [[buffer(3)]], uint3 group [[threadgroup_position_in_grid]],\n"
     "    ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {\n"
     "    uint heads=p[0], rank=p[1], width=p[2];\n"
     "    uint col=32*group.x+lane, head=group.y;\n"
     "    ulong query=ulong(group.z)*heads+head;\n"
     "    device const float *source=latent+query*rank;\n"
     "    device const float *weight=weights+ulong(head)*rank*width+col;\n"
     "    uint span=(rank+3)/4, first=span*simd, end=min(first+span,rank);\n"
     "    float sum=0.f;\n"
     "    for (uint i=first; i<end; ++i) sum=fma(source[i],weight[ulong(i)*width],sum);\n"
     "    threadgroup float partials[4][32];\n"
     "    partials[simd][lane]=sum;\n"
     "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "    if (simd==0) out[query*width+col]=(partials[0][lane]+partials[1][lane])+(partials[2][lane]+partials[3][lane]);\n"
     "}\n";

static id<MTLLibrary> mla_cache_library(void) {
    static dispatch_once_t init;
    static id<MTLLibrary> library;
    dispatch_once(&init, ^{
        library = [gDevice newLibraryWithSource:kMLACacheSource options:nil error:NULL];
    });
    return library;
}

typedef enum {
    MLAPrepareCache, MLAPrepareLatents, MLAProjectLatents, MLAPrepareLatentsF16, MLAProjectLatentsSplit, MLAPipelineCount
} MLAPipeline;

static id<MTLComputePipelineState> mla_cache_pipeline(MLAPipeline index) {
    static dispatch_once_t init[MLAPipelineCount];
    static id<MTLComputePipelineState> pipelines[MLAPipelineCount];
    dispatch_once(&init[index], ^{
        NSString *name = index == MLAPrepareCache ? @"prepare_mla_cache" :
                         index == MLAProjectLatents ? @"project_mla_latents" :
                         index == MLAProjectLatentsSplit ? @"project_mla_latents_split" : @"prepare_mla_latents";
        id<MTLFunction> fn;
        if (index == MLAPrepareLatents || index == MLAPrepareLatentsF16) {
            bool halfCache = index == MLAPrepareLatentsF16;
            MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
            [constants setConstantValue:&halfCache type:MTLDataTypeBool atIndex:0];
            fn = [mla_cache_library() newFunctionWithName:name constantValues:constants error:NULL];
        } else {
            fn = [mla_cache_library() newFunctionWithName:name];
        }
        if (fn) pipelines[index] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    return pipelines[index];
}

int mtl_recorder_prepare_mla_cache(void *rec, void *q, void *compressed, void *kv, void *inv, void *kCache, void *vCache,
    int rows, int heads, int nope, int rope, int value, int rank, int pos, float posDiv, int barrierBefore) {
    id<MTLComputePipelineState> pipeline = mla_cache_pipeline(MLAPrepareCache);
    if (!pipeline) return -5;
    if (barrierBefore) recorder_memory_barrier(rec);

    uint32_t shape[] = {heads, nope, rope, value, rank, pos};
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"mla.cache.prepare");
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:(__bridge id<MTLBuffer>)q offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)compressed offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)kv offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)inv offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)kCache offset:0 atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)vCache offset:0 atIndex:5];
    [enc setBytes:shape length:sizeof(shape) atIndex:6];
    [enc setBytes:&posDiv length:sizeof(posDiv) atIndex:7];
    NSUInteger width = MAX(MAX(nope, value), rope / 2);
    [enc dispatchThreads:MTLSizeMake(width, heads, rows)
        threadsPerThreadgroup:MTLSizeMake(MIN(width, pipeline.maxTotalThreadsPerThreadgroup), 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

int mtl_recorder_prepare_mla_latents(void *rec, void *q, void *compressed, void *latent, void *weights, void *inv,
    void *queries, void *cache, int rows, int heads, int nope, int rope, int rank, int pos, float posDiv, int halfCache, int barrierBefore) {
    id<MTLComputePipelineState> pipeline = mla_cache_pipeline(halfCache ? MLAPrepareLatentsF16 : MLAPrepareLatents);
    if (!pipeline) return -5;
    if (barrierBefore) recorder_memory_barrier(rec);

    uint32_t shape[] = {heads, nope, rope, rank, pos};
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"mla.latent.prepare");
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:(__bridge id<MTLBuffer>)q offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)compressed offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)latent offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)weights offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)inv offset:0 atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)queries offset:0 atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)cache offset:0 atIndex:6];
    [enc setBytes:shape length:sizeof(shape) atIndex:7];
    [enc setBytes:&posDiv length:sizeof(posDiv) atIndex:8];
    NSUInteger width = (NSUInteger)rank + rope / 2;
    [enc dispatchThreads:MTLSizeMake(width, heads, rows)
        threadsPerThreadgroup:MTLSizeMake(MIN(MIN(width, 128), pipeline.maxTotalThreadsPerThreadgroup), 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

int mtl_recorder_project_mla_latents(void *rec, void *latent, void *weights, void *out,
    int rows, int heads, int rank, int width, int barrierBefore) {
    id<MTLComputePipelineState> split = (rows <= 8 && rank >= 256 && width % 32 == 0) ? mla_cache_pipeline(MLAProjectLatentsSplit) : nil;
    if (split.threadExecutionWidth != 32 || split.maxTotalThreadsPerThreadgroup < 128) split = nil;
    id<MTLComputePipelineState> pipeline = split ?: mla_cache_pipeline(MLAProjectLatents);
    if (!pipeline) return -5;
    if (barrierBefore) recorder_memory_barrier(rec);

    uint32_t shape[] = {heads, rank, width};
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, split ? @"mla.latent.project.split" : @"mla.latent.project");
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:(__bridge id<MTLBuffer>)latent offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)weights offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:2];
    [enc setBytes:shape length:sizeof(shape) atIndex:3];
    if (split) {
        [enc dispatchThreadgroups:MTLSizeMake(width / 32, heads, rows) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc dispatchThreads:MTLSizeMake(width, heads, rows)
            threadsPerThreadgroup:MTLSizeMake(MIN(MIN((NSUInteger)width, 128), pipeline.maxTotalThreadsPerThreadgroup), 1, 1)];
    }
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

static double gLastGPUSeconds = 0.0;

int mtl_recorder_finish(void* rec) {
    if (rec == NULL) return -2;
    recorder_end_active_compute_encoder(rec);
    id<MTLCommandBuffer> cmd = recorder_command_buffer(rec);
    [cmd commit];
    [cmd waitUntilCompleted];
    // Same GPU-time capture as mtl_recorder_wait. Prefill submits through THIS entry point, not
    // commit+wait, so without this LastGPUSeconds silently reports 0 for every prefill.
    gLastGPUSeconds = (double)(cmd.GPUEndTime - cmd.GPUStartTime);
    BOOL completed = cmd.status == MTLCommandBufferStatusCompleted;
    recorder_complete_profile(rec, completed);
    return completed ? 0 : -4;
}

// mtl_recorder_commit submits without waiting — the SPEC T614 encode-overlap split: the host
// encodes the NEXT step's command buffer while this one executes. Pair with mtl_recorder_wait.
int mtl_recorder_commit(void* rec) {
    if (rec == NULL) return -2;
    recorder_end_active_compute_encoder(rec);
    id<MTLCommandBuffer> cmd = recorder_command_buffer(rec);
    [cmd commit];
    return 0;
}

// mtl_recorder_wait blocks until a mtl_recorder_commit'ed buffer completes.
double mtl_last_gpu_seconds(void) { return gLastGPUSeconds; }

int mtl_recorder_wait(void* rec) {
    if (rec == NULL) return -2;
    id<MTLCommandBuffer> cmd = recorder_command_buffer(rec);
    [cmd waitUntilCompleted];
    gLastGPUSeconds = (double)(cmd.GPUEndTime - cmd.GPUStartTime);
    BOOL completed = cmd.status == MTLCommandBufferStatusCompleted;
    recorder_complete_profile(rec, completed);
    return completed ? 0 : -4;
}

void mtl_recorder_free(void* rec) {
    if (rec == NULL) return;
    recorder_end_active_compute_encoder(rec);
    if (recorder_is_profiled(rec)) {
        void* raw = (void*)((uintptr_t)rec & ~kRecorderTagMask);
        GOAIMetalProfilingRecorder* p = (__bridge_transfer GOAIMetalProfilingRecorder*)raw;
        (void)p;
        return;
    }
    if (recorder_is_concurrent(rec)) {
        void* raw = (void*)((uintptr_t)rec & ~kRecorderTagMask);
        GOAIMetalConcurrentRecorder* c = (__bridge_transfer GOAIMetalConcurrentRecorder*)raw;
        (void)c;
        return;
    }
    id<MTLCommandBuffer> cmd = (__bridge_transfer id<MTLCommandBuffer>)rec;
    (void)cmd;
}

// ---- chained-op feasibility proof (§T369, ADR-0019 Phase 2) -----------------
// Records an MPS matmul C=A·B THEN a ReLU on C into ONE command buffer, with C a
// DEVICE-RESIDENT intermediate that never round-trips to the host between the two ops
// (only Out downloads at the end). Proves the record-mode chaining Phase 2 needs: MPS +
// a custom kernel in one command buffer over a device buffer, relying on Metal's default
// hazard tracking to order the MPS write before the ReLU read. Returns 0 on success.
int mtl_chain_matmul_relu(const float* A, const float* B, float* Out, int M, int K, int N) {
    if (ensure_init() != 0) return -1;
    if (ensure_unary() != 0) return -6;
    @autoreleasepool {
        id<MTLBuffer> aBuf = [gDevice newBufferWithBytes:A length:(size_t)M*K*sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bBuf = [gDevice newBufferWithBytes:B length:(size_t)K*N*sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> cBuf = [gDevice newBufferWithLength:(size_t)M*N*sizeof(float) options:MTLResourceStorageModeShared]; // device-resident intermediate
        if (aBuf == nil || bBuf == nil || cBuf == nil) return -2;

        MPSMatrixDescriptor* aDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:K rowBytes:(size_t)K*sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* bDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:K columns:N rowBytes:(size_t)N*sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* cDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:(size_t)N*sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:aBuf descriptor:aDesc];
        MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:bBuf descriptor:bDesc];
        MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:cBuf descriptor:cDesc];
        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:gDevice transposeLeft:NO transposeRight:NO
            resultRows:M resultColumns:N interiorColumns:K alpha:1.0 beta:0.0];

        int total = M*N;
        int P[2] = {total, 4}; // op 4 = ReLU

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        // op 1: MPS matmul → cBuf (device-resident)
        [mm encodeToCommandBuffer:cmd leftMatrix:mA rightMatrix:mB resultMatrix:mC];
        // op 2: ReLU on cBuf in place (reads cBuf, writes cBuf) — same command buffer.
        // Metal's default hazard tracking orders the MPS write before this read.
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:gUnary];
        [enc setBuffer:cBuf offset:0 atIndex:0];
        [enc setBuffer:cBuf offset:0 atIndex:1];
        [enc setBytes:P length:sizeof(P) atIndex:2];
        NSUInteger tg = gUnary.maxTotalThreadsPerThreadgroup;
        if ((NSUInteger)total < tg) tg = (NSUInteger)total;
        [enc dispatchThreads:MTLSizeMake(total,1,1) threadsPerThreadgroup:MTLSizeMake(tg,1,1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(Out, cBuf.contents, (size_t)M*N*sizeof(float));
        return 0;
    }
}

// ---- device-resident tensor primitive (§T367, ADR-0019 Phase 1) -------------
// A general device-resident buffer: upload nbytes into a retained Shared MTLBuffer
// (host-visible on UMA), read it back with download, free with devbuf_free. This is
// the storage primitive that the batched-decode path (Phase 2) will chain ops over
// without per-op host round-trips. Nothing uses it yet — Phase 1 is the primitive +
// its round-trip test only.
void* mtl_devbuf_upload(const void* data, int nbytes) {
    if (ensure_init() != 0) return NULL;
    id<MTLBuffer> buf = [gDevice newBufferWithBytes:data length:(size_t)nbytes options:MTLResourceStorageModeShared];
    if (buf == nil) return NULL;
    return (__bridge_retained void*)buf; // +1 retain transferred to the handle
}

// Allocate a retained zeroed Shared buffer without first materializing an equal-size
// Go slice. Metal does not promise newBufferWithLength contents, so zero explicitly.
void* mtl_devbuf_alloc_zero(int nbytes) {
    if (ensure_init() != 0 || nbytes <= 0) return NULL;
    id<MTLBuffer> buf = [gDevice newBufferWithLength:(size_t)nbytes options:MTLResourceStorageModeShared];
    if (buf == nil) return NULL;
    memset(buf.contents, 0, (size_t)nbytes);
    return (__bridge_retained void*)buf;
}

int mtl_devbuf_download(void* handle, void* dst, int nbytes) {
    if (handle == NULL) return -2;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)handle; // not owned here
    if ((int)buf.length < nbytes) return -3;
    memcpy(dst, buf.contents, (size_t)nbytes);
    return 0;
}

// topk_better defines the total ordering used by resident TopK: larger values win, then smaller
// vocab indices. NaNs sort below every number (and by index among themselves), making the bridge
// deterministic even though model logits are required to be finite at the generation boundary.
static inline int topk_better(double av, int ai, double bv, int bi) {
    int an = av != av;
    int bn = bv != bv;
    if (an != bn) return !an;
    if (an) return ai < bi;
    return av > bv || (av == bv && ai < bi);
}

// Select the earliest maximum, matching the host greedy scan including its
// first-logit NaN behavior. The caller has already waited for the buffer.
#if defined(__aarch64__)
static inline float32x4_t greedy_max(float32x4_t current, float32x4_t candidate) {
    // Ordered comparison ignores NaNs of either payload in later positions.
    return vbslq_f32(vcgtq_f32(candidate, current), candidate, current);
}
#endif

static int greedy_index(const float* input, int n) {
    float best = input[0];
#if defined(__aarch64__)
    if (isnan(best)) return 0;
    if (n >= 16) {
        float32x4_t a = vdupq_n_f32(best), b = a, c = a, d = a;
        int i = 0;
        for (; i <= n - 16; i += 16) {
            a = greedy_max(a, vld1q_f32(input + i));
            b = greedy_max(b, vld1q_f32(input + i + 4));
            c = greedy_max(c, vld1q_f32(input + i + 8));
            d = greedy_max(d, vld1q_f32(input + i + 12));
        }
        best = vmaxvq_f32(vmaxq_f32(vmaxq_f32(a, b), vmaxq_f32(c, d)));
        for (; i < n; ++i) if (input[i] > best) best = input[i];
        const float32x4_t peak = vdupq_n_f32(best);
        for (i = 0; i <= n - 4; i += 4) {
            if (vmaxvq_u32(vceqq_f32(peak, vld1q_f32(input + i)))) break;
        }
        for (; i < n; ++i) if (input[i] == best) return i;
        return -5;
    }
#endif
    int index = 0;
    for (int i = 1; i < n; ++i) {
        if (input[i] > best) {
            best = input[i];
            index = i;
        }
    }
    return index;
}

int mtl_devbuf_greedy_index(void* handle, int n) {
    if (handle == NULL || n < 1) return -2;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)handle;
    if ((NSUInteger)n > buf.length / sizeof(float)) return -3;
    const float* input = (const float*)buf.contents;
    if (input == NULL) return -4;
    return greedy_index(input, n);
}

int mtl_devbuf_greedy_rows(void* handle, int width, int rows, int* indices) {
    if (handle == NULL || width < 1 || rows < 1 || indices == NULL) return -2;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)handle;
    if ((NSUInteger)rows > buf.length / sizeof(float) / (NSUInteger)width) return -3;
    const float* input = (const float*)buf.contents;
    if (input == NULL) return -4;
    for (int row = 0; row < rows; ++row) {
        int index = greedy_index(input + (size_t)row * width, width);
        if (index < 0) return index;
        indices[row] = index;
    }
    return 0;
}

static NSString* const kMaskedGreedySource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void masked_greedy(device const float *logits [[buffer(0)]],\n"
     "    device const uint *mask [[buffer(1)]], device int *out [[buffer(2)]],\n"
     "    constant uint &width [[buffer(3)]], uint row [[threadgroup_position_in_grid]],\n"
     "    uint lane [[thread_index_in_threadgroup]]) {\n"
     "    uint stride = (width + 31) / 32;\n"
     "    float best = -INFINITY; uint id = width;\n"
     "    for (uint i = lane; i < width; i += 256) {\n"
     "        if (!(mask[row * stride + i / 32] & (1u << (i % 32)))) continue;\n"
     "        float v = logits[row * width + i];\n"
     "        if (v > best || (v == best && i < id)) { best = v; id = i; }\n"
     "    }\n"
     "    threadgroup float values[256]; threadgroup uint ids[256];\n"
     "    values[lane] = best; ids[lane] = id;\n"
     "    for (uint step = 128; step > 0; step /= 2) {\n"
     "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "        if (lane < step) {\n"
     "            float other = values[lane + step]; uint j = ids[lane + step];\n"
     "            if (other > values[lane] || (other == values[lane] && j < ids[lane])) {\n"
     "                values[lane] = other; ids[lane] = j;\n"
     "            }\n"
     "        }\n"
     "    }\n"
     "    if (lane == 0) out[row] = ids[0] == width ? -1 : int(ids[0]);\n"
     "}\n";

int mtl_devbuf_masked_greedy_rows(void* handle, const uint32_t* masks, int width, int rows, int* indices) {
    if (ensure_init() != 0) return -1;
    if (!handle || !masks || !indices || width <= 0 || rows <= 0) return -2;

    static dispatch_once_t init;
    static id<MTLComputePipelineState> pipeline;
    dispatch_once(&init, ^{
        id<MTLLibrary> lib = [gDevice newLibraryWithSource:kMaskedGreedySource options:nil error:NULL];
        id<MTLFunction> fn = [lib newFunctionWithName:@"masked_greedy"];
        if (fn) pipeline = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    if (pipeline.maxTotalThreadsPerThreadgroup < 256) return -6;

    OP_BEGIN;
    @autoreleasepool {
        id<MTLBuffer> logits = (__bridge id<MTLBuffer>)handle;
        if ((size_t)rows > logits.length / sizeof(float) / (size_t)width) return -2;
        uint32_t n = (uint32_t)width;
        size_t maskBytes = (size_t)rows * ((n + 31) / 32) * sizeof(uint32_t);
        id<MTLBuffer> mask = pool_in(masks, maskBytes);
        id<MTLBuffer> out = pool_buf((size_t)rows * sizeof(int));
        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (!mask || !out || !cmd) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:logits offset:0 atIndex:0];
        [enc setBuffer:mask offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        [enc setBytes:&n length:sizeof(n) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        memcpy(indices, out.contents, (size_t)rows * sizeof(int));
        return 0;
    }
}

// The per-thread lists reduce to one ranked list in lane zero. The normalizer
// sees every permitted logit, including the ones outside those lists.
static NSString* const kMaskedLogprobsSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void masked_logprobs(device const float *logits [[buffer(0)]],\n"
     "    device const uint *mask [[buffer(1)]], device const int *counts [[buffer(2)]],\n"
     "    device int *indices [[buffer(3)]], device float *scores [[buffer(4)]],\n"
     "    constant uint2 &shape [[buffer(5)]], uint row [[threadgroup_position_in_grid]],\n"
     "    uint lane [[thread_index_in_threadgroup]]) {\n"
     "    const uint lanes = 128, maxTop = 20;\n"
     "    uint width = shape.x, capacity = shape.y, words = (width + 31) / 32;\n"
     "    int want = counts[row];\n"
     "    uint keep = uint(max(1, want));\n"
     "    float valuesLocal[20]; uint idsLocal[20];\n"
     "    for (uint k = 0; k < keep; k++) { valuesLocal[k] = -INFINITY; idsLocal[k] = width; }\n"
     "    for (uint i = lane; i < width; i += lanes) {\n"
     "        if (!(mask[row * words + i / 32] & (1u << (i % 32)))) continue;\n"
     "        float value = logits[row * width + i];\n"
     "        uint j = keep - 1;\n"
     "        if (!(value > valuesLocal[j] || (value == valuesLocal[j] && i < idsLocal[j]))) continue;\n"
     "        for (; j > 0 && (value > valuesLocal[j-1] || (value == valuesLocal[j-1] && i < idsLocal[j-1])); j--) {\n"
     "            valuesLocal[j] = valuesLocal[j-1]; idsLocal[j] = idsLocal[j-1];\n"
     "        }\n"
     "        valuesLocal[j] = value; idsLocal[j] = i;\n"
     "    }\n"
     "    threadgroup float values[128 * 20]; threadgroup uint ids[128 * 20];\n"
     "    threadgroup float reduce[128];\n"
     "    for (uint k = 0; k < keep; k++) {\n"
     "        values[lane * maxTop + k] = valuesLocal[k]; ids[lane * maxTop + k] = idsLocal[k];\n"
     "    }\n"
     "    reduce[lane] = valuesLocal[0];\n"
     "    for (uint step = lanes / 2; step; step /= 2) {\n"
     "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "        if (lane < step) reduce[lane] = max(reduce[lane], reduce[lane + step]);\n"
     "    }\n"
     "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "    float highest = reduce[0];\n"
     "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "    if (want >= 0 && isfinite(highest)) {\n"
     "        float mass = 0.0f;\n"
     "        for (uint i = lane; i < width; i += lanes) {\n"
     "            if (mask[row * words + i / 32] & (1u << (i % 32))) {\n"
     "                float v = logits[row * width + i];\n"
     "                if (!isnan(v)) mass += exp(v - highest);\n"
     "            }\n"
     "        }\n"
     "        reduce[lane] = mass;\n"
     "        for (uint step = lanes / 2; step; step /= 2) {\n"
     "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "            if (lane < step) reduce[lane] += reduce[lane + step];\n"
     "        }\n"
     "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "    }\n"
     "    if (lane != 0) return;\n"
     "    uint heads[128] = {};\n"
     "    float logMass = want >= 0 && isfinite(highest) ? log(reduce[0]) : 0.0f;\n"
     "    for (uint k = 0; k < keep; k++) {\n"
     "        uint id = width, source = 0; float best = -INFINITY;\n"
     "        for (uint t = 0; t < lanes; t++) {\n"
     "            if (heads[t] >= keep) continue;\n"
     "            uint cell = t * maxTop + heads[t];\n"
     "            float v = values[cell]; uint candidate = ids[cell];\n"
     "            if (v > best || (v == best && candidate < id)) { best = v; id = candidate; source = t; }\n"
     "        }\n"
     "        if (id < width) heads[source]++;\n"
     "        float lp = isfinite(highest) ? (best - highest) - logMass : -INFINITY;\n"
     "        uint dst = row * (capacity + 1);\n"
     "        if (k == 0) { indices[dst] = id == width ? -1 : int(id); scores[dst] = lp; }\n"
     "        if (want > 0) { indices[dst+k+1] = id == width ? -1 : int(id); scores[dst+k+1] = lp; }\n"
     "    }\n"
     "}\n";

int mtl_devbuf_masked_logprobs(void* handle, const uint32_t* masks, const int32_t* counts,
                              int width, int rows, int capacity, int32_t* indices, float* scores) {
    if (ensure_init() != 0) return -1;
    if (!handle || !masks || !counts || !indices || !scores || width <= 0 ||
        rows <= 0 || capacity < 0 || capacity > 20) return -2;

    static dispatch_once_t init;
    static id<MTLComputePipelineState> pipeline;
    dispatch_once(&init, ^{
        id<MTLLibrary> lib = [gDevice newLibraryWithSource:kMaskedLogprobsSource options:nil error:NULL];
        id<MTLFunction> fn = [lib newFunctionWithName:@"masked_logprobs"];
        if (fn) pipeline = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    if (pipeline.maxTotalThreadsPerThreadgroup < 128) return -6;

    OP_BEGIN;
    @autoreleasepool {
        id<MTLBuffer> logits = (__bridge id<MTLBuffer>)handle;
        if ((size_t)rows > logits.length / sizeof(float) / (size_t)width) return -2;
        uint32_t shape[2] = {(uint32_t)width, (uint32_t)capacity};
        size_t maskBytes = (size_t)rows * ((shape[0] + 31) / 32) * sizeof(uint32_t);
        size_t n = (size_t)rows * (capacity + 1);
        id<MTLBuffer> mask = pool_in(masks, maskBytes);
        id<MTLBuffer> wanted = pool_in(counts, (size_t)rows * sizeof(int32_t));
        id<MTLBuffer> ids = pool_buf(n * sizeof(int32_t));
        id<MTLBuffer> values = pool_buf(n * sizeof(float));
        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (!mask || !wanted || !ids || !values || !cmd) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:logits offset:0 atIndex:0];
        [enc setBuffer:mask offset:0 atIndex:1];
        [enc setBuffer:wanted offset:0 atIndex:2];
        [enc setBuffer:ids offset:0 atIndex:3];
        [enc setBuffer:values offset:0 atIndex:4];
        [enc setBytes:shape length:sizeof(shape) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        memcpy(indices, ids.contents, n * sizeof(int32_t));
        memcpy(scores, values.contents, n * sizeof(float));
        return 0;
    }
}

static id<MTLLibrary> masked_sampling_library(const char *source, size_t length) {
    static dispatch_once_t init;
    static id<MTLLibrary> library;
    dispatch_once(&init, ^{
        if (@available(macOS 15.0, *)) {
            NSString *text = [[NSString alloc] initWithBytes:source length:length encoding:NSUTF8StringEncoding];
            MTLCompileOptions *options = [MTLCompileOptions new];
            options.mathMode = MTLMathModeSafe;
            library = [gDevice newLibraryWithSource:text options:options error:NULL];
        }
    });
    return library;
}

int mtl_devbuf_gather_f32(void *handle, const char *source, size_t source_length,
                          const uint32_t *positions, int count, float *scores) {
    if (ensure_init() != 0) return -1;
    if (!handle || !source || !positions || !scores || count < 1) return -2;
    static dispatch_once_t init;
    static id<MTLComputePipelineState> pipeline;
    dispatch_once(&init, ^{
        id<MTLLibrary> lib = masked_sampling_library(source, source_length);
        id<MTLFunction> fn = [lib newFunctionWithName:@"gather_sample_logits"];
        if (fn) pipeline = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    OP_BEGIN;
    @autoreleasepool {
        id<MTLBuffer> logits = (__bridge id<MTLBuffer>)handle;
        // The host can read the same sparse positions on older Metal releases.
        if (pipeline.maxTotalThreadsPerThreadgroup < 128) {
            const float *source_scores = (const float *)logits.contents;
            if (!source_scores) return -3;
            for (int i = 0; i < count; i++) scores[i] = source_scores[positions[i]];
            return 0;
        }
        id<MTLBuffer> indices = pool_in(positions, (size_t)count * sizeof(uint32_t));
        id<MTLBuffer> dst = pool_buf((size_t)count * sizeof(float));
        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (!indices || !dst || !cmd) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:logits offset:0 atIndex:0];
        [enc setBuffer:indices offset:0 atIndex:1];
        [enc setBuffer:dst offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        memcpy(scores, dst.contents, (size_t)count * sizeof(float));
        return 0;
    }
}

int mtl_devbuf_sample_masked_rows(void *handle, const char *source, size_t source_length,
                              const uint32_t *masks, int width, int rows,
                              const mtl_sample_draw *params, int draws, mtl_sample_result *output,
                                 const uint32_t *positions, const float *patches, int patch_count) {
    if (ensure_init() != 0) return -1;
    if (!handle || !source || !masks || !params || !output || width <= 0 ||
        rows <= 0 || draws <= 0 || draws > rows || patch_count < 0 ||
        (patch_count && (!positions || !patches))) return -2;

    static dispatch_once_t init;
    static id<MTLComputePipelineState> pipeline, patch_pipe;
    dispatch_once(&init, ^{
        id<MTLLibrary> lib = masked_sampling_library(source, source_length);
        id<MTLFunction> fn = [lib newFunctionWithName:@"sample_masked_rows"];
        if (fn) pipeline = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
        id<MTLFunction> patch = [lib newFunctionWithName:@"patch_sample_logits"];
        if (patch) patch_pipe = [gDevice newComputePipelineStateWithFunction:patch error:NULL];
    });
    if (pipeline.threadExecutionWidth != 32 || pipeline.maxTotalThreadsPerThreadgroup < 256 ||
        (patch_count && patch_pipe.maxTotalThreadsPerThreadgroup < 128)) return -6;

    OP_BEGIN;
    @autoreleasepool {
        id<MTLBuffer> logits = (__bridge id<MTLBuffer>)handle;
        if ((size_t)rows > logits.length / sizeof(float) / (size_t)width) return -2;
        uint32_t cols = (uint32_t)width;
        size_t mask_bytes = (size_t)rows * ((cols + 31) / 32) * sizeof(uint32_t);
        size_t result_bytes = (size_t)draws * sizeof(mtl_sample_result);
        id<MTLBuffer> mask = pool_in(masks, mask_bytes);
        id<MTLBuffer> inputs = pool_in(params, (size_t)draws * sizeof(mtl_sample_draw));
        id<MTLBuffer> scratch = pool_buf((size_t)draws * cols * sizeof(uint64_t));
        id<MTLBuffer> results = pool_buf(result_bytes);
        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (!mask || !inputs || !scratch || !results || !cmd) return -3;
        id<MTLBuffer> adjusted = logits;
        if (patch_count) {
            size_t row_bytes = (size_t)cols * sizeof(float);
            size_t adjusted_rows = 0;
            for (int i = 0; i < draws; i++) {
                if (params[i].adjusted > adjusted_rows) adjusted_rows = params[i].adjusted;
            }
            adjusted = pool_buf(adjusted_rows * row_bytes);
            id<MTLBuffer> offsets = pool_in(positions, (size_t)patch_count * sizeof(uint32_t));
            id<MTLBuffer> replacements = pool_in(patches, (size_t)patch_count * sizeof(float));
            if (!adjusted || !offsets || !replacements) return -3;
            id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
            for (int i = 0; i < draws; i++) {
                if (params[i].adjusted) {
                    [blit copyFromBuffer:logits sourceOffset:params[i].row * row_bytes
                                toBuffer:adjusted destinationOffset:(params[i].adjusted - 1) * row_bytes size:row_bytes];
                }
            }
            [blit endEncoding];
            id<MTLComputeCommandEncoder> patch = [cmd computeCommandEncoder];
            [patch setComputePipelineState:patch_pipe];
            [patch setBuffer:adjusted offset:0 atIndex:0];
            [patch setBuffer:offsets offset:0 atIndex:1];
            [patch setBuffer:replacements offset:0 atIndex:2];
            [patch dispatchThreads:MTLSizeMake(patch_count, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [patch endEncoding];
        }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:logits offset:0 atIndex:0];
        [enc setBuffer:mask offset:0 atIndex:1];
        [enc setBuffer:inputs offset:0 atIndex:2];
        [enc setBuffer:scratch offset:0 atIndex:3];
        [enc setBuffer:results offset:0 atIndex:4];
        [enc setBytes:&cols length:sizeof(cols) atIndex:5];
        [enc setBuffer:adjusted offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(draws, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        memcpy(output, results.contents, result_bytes);
        return 0;
    }
}

int mtl_devbuf_download_range(void *handle, void *dst, size_t offset, size_t length) {
    if (!handle || !dst) return -2;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)handle;
    if (offset > buf.length || length > buf.length - offset) return -3;
    const char *data = (const char *)buf.contents;
    if (!data) return -4;
    memcpy(dst, data + offset, length);
    return 0;
}

static inline int topk_worse(double av, int ai, double bv, int bi) {
    return topk_better(bv, bi, av, ai);
}

static inline void topk_swap(double* values, int* indices, int a, int b) {
    double v = values[a];
    values[a] = values[b];
    values[b] = v;
    int i = indices[a];
    indices[a] = indices[b];
    indices[b] = i;
}

static inline void topk_sift_down(double* values, int* indices, int size, int pos) {
    for (;;) {
        int left = 2 * pos + 1;
        if (left >= size) return;
        int child = left;
        int right = left + 1;
        if (right < size && topk_worse(values[right], indices[right], values[left], indices[left])) {
            child = right;
        }
        if (!topk_worse(values[child], indices[child], values[pos], indices[pos])) return;
        topk_swap(values, indices, pos, child);
        pos = child;
    }
}

enum { residentTopKMax = 1024 };

const float *mtl_devbuf_sampling_data(void *handle, int n) {
    if (!handle || n <= 0) return NULL;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)handle;
    if ((NSUInteger)n > buf.length / sizeof(float)) return NULL;
    return (const float *)buf.contents;
}

// The coherent Metal buffer can be read after the decoder's command-buffer
// wait. Selection returns only the shortlisted tokens across the bridge.
static int resident_topk(const float *input, int n, int k, int *out_idx, double *out_val,
                         const int *counts, double repetition, double frequency, double presence) {
#pragma clang fp contract(off)
    if (!input || !out_idx || !out_val || k < 1 || k > residentTopKMax || k > n) return -2;

    double heap_values[residentTopKMax];
    int heap_indices[residentTopKMax];
    int size = 0;
    for (int i = 0; i < n; ++i) {
        double v = input[i];
        if (counts) {
            if (isnan(v)) return 1; // preserve the reference behavior via the host sampler
            if (counts[i] > 0) {
                if (repetition > 0 && repetition != 1) v = v > 0 ? v / repetition : v * repetition;
                v -= frequency * (double)counts[i] + presence;
                if (isnan(v)) return 1;
            }
        }
        if (size < k) {
            int pos = size++;
            heap_values[pos] = v;
            heap_indices[pos] = i;
            while (pos > 0) {
                int parent = (pos - 1) / 2;
                if (!topk_worse(heap_values[pos], heap_indices[pos], heap_values[parent], heap_indices[parent])) break;
                topk_swap(heap_values, heap_indices, pos, parent);
                pos = parent;
            }
        } else if (topk_better(v, i, heap_values[0], heap_indices[0])) {
            heap_values[0] = v;
            heap_indices[0] = i;
            topk_sift_down(heap_values, heap_indices, size, 0);
        }
    }

    // Pop the worst retained entry into the output from back to front, yielding descending order.
    for (int out = k - 1; out >= 0; --out) {
        out_idx[out] = heap_indices[0];
        out_val[out] = heap_values[0];
        --size;
        if (size > 0) {
            heap_values[0] = heap_values[size];
            heap_indices[0] = heap_indices[size];
            topk_sift_down(heap_values, heap_indices, size, 0);
        }
    }
    return 0;
}

int mtl_devbuf_topk(void *handle, int n, int k, int *out_idx, float *out_val) {
    if (!out_val) return -2;
    double values[residentTopKMax];
    int rc = resident_topk(mtl_devbuf_sampling_data(handle, n), n, k, out_idx, values, NULL, 0, 0, 0);
    if (rc) return rc;
    for (int i = 0; i < k; ++i) out_val[i] = (float)values[i];
    return 0;
}

int mtl_devbuf_adjusted_topk(void *handle, int n, int k, const int *counts, double repetition,
                            double frequency, double presence, int *out_idx, double *out_val) {
    if (!counts) return -2;
    return resident_topk(mtl_devbuf_sampling_data(handle, n), n, k, out_idx, out_val, counts,
                         repetition, frequency, presence);
}

int mtl_devbuf_minp(void *handle, int n, int capacity, double inv_temperature, double min_p,
                    int *indices, float *values) {
    const float *input = mtl_devbuf_sampling_data(handle, n);
    if (!input || capacity < 1 || !indices || !values) return -2;
    double peak = (double)input[greedy_index(input, n)] * inv_temperature;
    if (!isfinite(peak)) return 0;
    double floor = log(min_p);
    double tolerance = 1e-12 * (1.0 + fabs(peak) + fabs(floor));
    int count = 0;
    for (int i = 0; i < n; ++i) {
        double shifted = (double)input[i] * inv_temperature - peak;
        if (isnan(shifted) || fabs(shifted - floor) <= tolerance) return 0;
        if (shifted < floor) continue;
        if (count == capacity) return 0;
        indices[count] = i;
        values[count++] = input[i];
    }
    return count;
}

// Compact the hot logits and count the colder scores in 1/16-logit bins.
// The caller bounds the normalization mass from those bin endpoints before
// deciding if the exact exponentiation pass can be skipped.
int mtl_devbuf_nucleus_prefix(void *handle, int n, int capacity, double inv_temperature, double peak,
                             int *indices, float *values, int *tail, int tail_bins) {
#pragma clang fp contract(off)
    const float *input = mtl_devbuf_sampling_data(handle, n);
    if (!input || capacity < 1 || !indices || !values || !tail || tail_bins != MTL_NUCLEUS_TAIL_BINS) return -2;
    int count = 0;
    for (int i = 0; i < n; ++i) {
        double delta = peak - (double)input[i] * inv_temperature;
        if (isnan(delta)) return 0;
        if (delta <= MTL_NUCLEUS_HEAD_DEPTH) {
            if (count == capacity) return 0;
            indices[count] = i;
            values[count++] = input[i];
        } else {
            int bin = delta < MTL_NUCLEUS_TAIL_DEPTH ?
                (int)((delta - MTL_NUCLEUS_HEAD_DEPTH) * MTL_NUCLEUS_BINS_PER_LOGIT) : tail_bins - 1;
            tail[bin]++;
        }
    }
    return count;
}

// mtl_devbuf_upload_into overwrites an existing device buffer's contents (host→buffer memcpy).
// Reuses a buffer across decode steps (e.g. the new token's hidden) without realloc. Shared
// storage on UMA → the write is visible to the next command buffer.
int mtl_devbuf_upload_into(void* handle, const void* src, int nbytes) {
    if (handle == NULL) return -2;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)handle; // not owned here
    if ((int)buf.length < nbytes) return -3;
    memcpy(buf.contents, src, (size_t)nbytes);
    return 0;
}

void mtl_devbuf_free(void* handle) {
    if (handle == NULL) return;
    id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)handle; // ARC releases
    (void)buf;
}

int mtl_qmatmul_resident(const float* X, void* wbuf, size_t weightOffset, float* O, int M, int K, int N, int qtype, int mapped) {
    if (ensure_init() != 0) return -1;
    if (wbuf == NULL) return -2;
    id<MTLComputePipelineState> pipe = nil;
    id<MTLBuffer> iqGrid = nil;
    int cooperative = 0;
    // Rows an enabled cooperative threadgroup covers: Q4_K/Q6_K put 2 rows on each of
    // 2 simdgroups; the Q5_K kernel gives a whole simdgroup to one row, so 2.
    int gridRows = M;
    int coopRows = 4;
    switch (qtype) {
        case 2:  if (ensure_qmatmul_q4_0() != 0) return -6; cooperative = M <= gCoopMaxM && q4_0_cooperative_enabled(); coopRows = 4; pipe = cooperative ? gQMatMulQ4_0Cooperative : gQMatMulQ4_0; break;
        case 3:  if (ensure_qmatmul_q4_1() != 0) return -6; cooperative = M <= gCoopMaxM && q4_1_cooperative_enabled(); coopRows = 2; pipe = cooperative ? gQMatMulQ4_1Cooperative : gQMatMulQ4_1; break;
        case 6:
        case 7:  pipe = quant_legacy_q5_pipeline(qtype); if (!pipe) return -6; cooperative = 1; break;
        case 8:  if (ensure_qmatmul_q8()  != 0) return -6; cooperative = M <= gCoopMaxM && q8_0_cooperative_enabled(); coopRows = 2; pipe = gQMatMulQ8;  break;
        case 10: if (ensure_qmatmul_q2k() != 0) return -6; cooperative = M <= gCoopMaxM && q2k_cooperative_enabled(); coopRows = 2; pipe = cooperative ? q2k_cooperative_pipeline(M, K, N) : gQMatMulQ2K; break;
        case 11: if (ensure_qmatmul_q3k() != 0) return -6; cooperative = M <= gCoopMaxM && q3k_cooperative_enabled(); coopRows = 2; pipe = cooperative ? gQMatMulQ3KCooperative : gQMatMulQ3K; break;
        case 12: if (ensure_qmatmul_q4k() != 0) return -6; cooperative = M <= gCoopMaxM && q4k_cooperative_enabled(); pipe = cooperative ? gQMatMulQ4KCooperative : gQMatMulQ4K; break;
        case 13: if (ensure_qmatmul_q5k() != 0) return -6; cooperative = M <= gCoopMaxM && q5k_cooperative_enabled(); coopRows = 2; pipe = cooperative ? q5k_cooperative_pipeline(M, K, N) : gQMatMulQ5K; break;
        case 14: if (ensure_qmatmul_q6k() != 0) return -6; cooperative = M <= gCoopMaxM && q6k_cooperative_enabled(); pipe = cooperative ? gQMatMulQ6KCooperative : gQMatMulQ6K; break;
        case 16: if (ensure_qmatmul_iq2() != 0 || gIQ2XXSGrid == nil) return -6; cooperative = M <= gCoopMaxM && iq2_xxs_cooperative_enabled(); coopRows = 2; pipe = cooperative ? gQMatMulIQ2XXSCooperative : gQMatMulIQ2XXS; iqGrid = gIQ2XXSGrid; break;
        case 17: if (ensure_qmatmul_iq2() != 0 || gIQ2XSGrid == nil) return -6; cooperative = M <= gCoopMaxM && iq2_xs_cooperative_enabled(); coopRows = 2; pipe = cooperative ? gQMatMulIQ2XSCooperative : gQMatMulIQ2XS; iqGrid = gIQ2XSGrid; break;
        case 18: if (ensure_qmatmul_iq3() != 0 || gIQ3XXSGrid == nil) return -6; cooperative = M <= gCoopMaxM && iq3_xxs_cooperative_enabled(); coopRows = 2; pipe = cooperative ? gQMatMulIQ3XXSCooperative : gQMatMulIQ3XXS; iqGrid = gIQ3XXSGrid; break;
        case 19: if (ensure_qmatmul_iq1() != 0 || gIQ1Grid == nil) return -6; cooperative = M <= gCoopMaxM && iq1_s_cooperative_enabled(); coopRows = 2; pipe = cooperative ? gQMatMulIQ1SCooperative : gQMatMulIQ1S; iqGrid = gIQ1Grid; break;
        case 20: if (ensure_qmatmul_iq4_nl() != 0) return -6; cooperative = M <= gCoopMaxM && iq4_nl_cooperative_enabled(); coopRows = 2; pipe = cooperative ? gQMatMulIQ4NLCooperative : gQMatMulIQ4NL; break;
        case 21: if (ensure_qmatmul_iq3() != 0 || gIQ3SGrid == nil) return -6; cooperative = M <= gCoopMaxM && iq3_s_cooperative_enabled(); coopRows = 2; pipe = cooperative ? gQMatMulIQ3SCooperative : gQMatMulIQ3S; iqGrid = gIQ3SGrid; break;
        case 22: if (ensure_qmatmul_iq2() != 0 || gIQ2SGrid == nil) return -6; cooperative = M <= gCoopMaxM && iq2_s_cooperative_enabled(); coopRows = 2; pipe = cooperative ? gQMatMulIQ2SCooperative : gQMatMulIQ2S; iqGrid = gIQ2SGrid; break;
        case 23: if (ensure_qmatmul_iq4_xs() != 0) return -6; cooperative = M <= gCoopMaxM && iq4_xs_cooperative_enabled(); coopRows = 2; pipe = cooperative ? gQMatMulIQ4XSCooperative : gQMatMulIQ4XS; break;
        case 29: if (ensure_qmatmul_iq1() != 0 || gIQ1Grid == nil) return -6; cooperative = M <= gCoopMaxM && iq1_m_cooperative_enabled(); coopRows = 2; pipe = cooperative ? gQMatMulIQ1MCooperative : gQMatMulIQ1M; iqGrid = gIQ1Grid; break;
        case 34: if (ensure_qmatmul_tq() != 0) return -6; cooperative = M <= gCoopMaxM && tq1_cooperative_enabled(); coopRows = 2; pipe = cooperative ? gQMatMulTQ1Cooperative : gQMatMulTQ1; break;
        case 35: if (ensure_qmatmul_tq() != 0) return -6; cooperative = M <= gCoopMaxM && tq2_cooperative_enabled(); coopRows = 2; pipe = cooperative ? gQMatMulTQ2Cooperative : gQMatMulTQ2; break;
        case 39: if (ensure_qmatmul_mxfp4() != 0) return -6; cooperative = M <= gCoopMaxM && mxfp4_cooperative_enabled(); coopRows = 2; pipe = cooperative ? gQMatMulMXFP4Cooperative : gQMatMulMXFP4; break;
        case 40: pipe = nvfp4_pipeline(); if (!pipe) return -6; cooperative = 1; coopRows = 2; break;
        case 41: if (ensure_qmatmul_q1() != 0) return -6; cooperative = M <= gCoopMaxM && q1_cooperative_enabled(); coopRows = 2; pipe = cooperative ? gQMatMulQ1Cooperative : gQMatMulQ1; break;
        default: return -7;
    }
    OP_BEGIN;
    @autoreleasepool {
        size_t xLen = (size_t)M * K * sizeof(float);
        size_t oLen = (size_t)M * N * sizeof(float);
        id<MTLBuffer> xb = pool_in(X, xLen);
        id<MTLBuffer> ob = pool_buf(oLen);
        id<MTLBuffer> wb = (__bridge id<MTLBuffer>)wbuf; // resident, not owned here
        int P[3] = {M, K, N};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        if (xb == nil || ob == nil) return -2;

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        bool encoded = false;
        if (mapped && M >= 2 && (qtype == 12 || qtype == 14)) {
            void* rec = (__bridge void*)cmd;
            int rc = mtl_recorder_qmatmul(rec, (__bridge void*)xb, wbuf, weightOffset,
                (__bridge void*)ob, M, K, N, qtype, 0, MTLProjectionScratch);
            if (rc != 0) return rc;
            recorder_end_active_compute_encoder(rec);
            encoded = true;
        }
        if (!encoded && (qtype == 6 || qtype == 7) && dense_quant_prefill_eligible(M, K, N, qtype)) {
            encoded = encode_expanded_quant_f16((__bridge void *)cmd, xb, wb, weightOffset, ob, M, K, N, qtype, true);
        }
        if (!encoded && (qtype != 8 || !cooperative || !encode_short_quant_matrix(NULL, cmd, xb, wb, weightOffset, ob, M, K, N, 8))) {
            if (qtype == 8 && cooperative) pipe = q8_cooperative_pipeline(M, K, N, &gridRows);
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pipe];
            [enc setBuffer:xb offset:0 atIndex:0];
            [enc setBuffer:wb offset:weightOffset atIndex:1];
            [enc setBuffer:ob offset:0 atIndex:2];
            [enc setBuffer:pb offset:0 atIndex:3];
            if (iqGrid != nil) [enc setBuffer:iqGrid offset:0 atIndex:4];
            if (cooperative) {
                [enc dispatchThreadgroups:MTLSizeMake((N + coopRows - 1)/coopRows, gridRows, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                int total = M * N;
                NSUInteger tg = pipe.maxTotalThreadsPerThreadgroup;
                if ((NSUInteger)total < tg) tg = (NSUInteger)total;
                [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            }
            [enc endEncoding];
        }
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(O, ob.contents, oLen);
        return 0;
    }
}

// Host-bound groups upload the shared activation once and finish one submission.
int mtl_qmatmul_resident_group(const float *x, float *out, int m, int k, const mtl_projection *projections, int count) {
    if (ensure_init() != 0) return -1;
    if (count < 2 || count > 3) return -2;
    OP_BEGIN;
    @autoreleasepool {
        id<MTLBuffer> xb = pool_in(x, (size_t)m * k * sizeof(float));
        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (!xb || !cmd) return -3;
        void *rec = (__bridge void *)cmd;
        id<MTLBuffer> buffers[3] = {nil, nil, nil};
        for (int i = 0; i < count; ++i) {
            const mtl_projection *p = &projections[i];
            buffers[i] = pool_buf((size_t)m * p->rows * sizeof(float));
            if (!buffers[i]) return -2;
            int rc = mtl_recorder_qmatmul(rec, (__bridge void *)xb, p->weight, p->offset,
                (__bridge void *)buffers[i], m, k, p->rows, p->qtype, 0, MTLProjectionScratch);
            if (rc) return rc;
        }
        recorder_end_active_compute_encoder(rec);
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        for (int i = 0; i < count; ++i) {
            size_t n = (size_t)m * projections[i].rows;
            memcpy(out, buffers[i].contents, n * sizeof(float));
            out += n;
        }
        return 0;
    }
}

// mtl_recorder_qmatmul (§T413): the record-mode QUANTIZED matmul — O = X·dequant(W)ᵀ encoded into
// the recorder's open command buffer over a DeviceBuffer X/O and a RESIDENT quantized weight
// (mtl_qweight_upload). Marries the §T156 resident qweights with the ADR-0019 batched decode so a
// quantized model's decode step can run as ONE command buffer. Same qtype codes as
// mtl_qmatmul_resident. No commit.
static NSString* const kDequantQ4KSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "// Dequantize a resident Q4_K weight [N][K] into a dense f32 [K][N] buffer — the operand order MPS\n"
     "// GEMM wants for C[M,N] = A[M,K] * B[K,N].\n"
     "//\n"
     "// The transpose is staged through threadgroup memory. Writing Out[(k0+l)*N+n] directly from the\n"
     "// thread that owns sub-block (n, s) strides by N between consecutive stores and does not coalesce:\n"
     "// that form measured 57 GB/s, about a third of what this machine sustains. Here each of 32 threads\n"
     "// dequantizes one row's 32-element sub-block into sT[n_local][k_local], and after a barrier the\n"
     "// same 32 threads walk k and write 32 CONSECUTIVE n per step.\n"
     "kernel void dequant_q4k_t(device const uchar* W [[buffer(0)]],\n"
     "                          device float* Out [[buffer(1)]],\n"
     "                          constant int* P [[buffer(2)]],\n"
     "                          uint2 tg [[threadgroup_position_in_grid]],\n"
     "                          ushort t [[thread_index_in_threadgroup]]) {\n"
     "  int K=P[0], N=P[1];\n"
     "  int n0=(int)tg.x*32, s=(int)tg.y;\n"
     "  int rowBytes=(K/256)*144;\n"
     "  int sb=s>>3, pr=(s>>1)&3, hf=s&1;\n"
     "  int k0=sb*256 + pr*64 + hf*32;\n"
     "  threadgroup float sT[32*32];\n"
     "  int n=n0+(int)t;\n"
     "  if (n<N){\n"
     "    int base=n*rowBytes + sb*144;\n"
     "    ushort dr=(ushort)W[base] | ((ushort)W[base+1]<<8);\n"
     "    ushort dmr=(ushort)W[base+2] | ((ushort)W[base+3]<<8);\n"
     "    float d=float(as_type<half>(dr)), dmin=float(as_type<half>(dmr));\n"
     "    int sbase=base+4, qbase=base+16;\n"
     "    int is=pr*2+hf, sc, mn;\n"
     "    if (is<4){ sc=W[sbase+is]&63; mn=W[sbase+is+4]&63; }\n"
     "    else { sc=(W[sbase+is+4]&0xF)|((W[sbase+is-4]>>6)<<4); mn=(W[sbase+is+4]>>4)|((W[sbase+is]>>6)<<4); }\n"
     "    float dl=d*(float)sc, ml=dmin*(float)mn;\n"
     "    int qb=qbase+pr*32;\n"
     "    for (int l=0;l<32;l++){\n"
     "      uchar qbyte=W[qb+l];\n"
     "      int nib=(hf==0)?(qbyte&0xF):(qbyte>>4);\n"
     "      sT[(int)t*32+l] = dl*(float)nib - ml;\n"
     "    }\n"
     "  } else {\n"
     "    for (int l=0;l<32;l++) sT[(int)t*32+l]=0.0f;\n"
     "  }\n"
     "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  for (int l=0;l<32;l++){\n"
     "    int nn=n0+(int)t;\n"
     "    if (nn<N) Out[(k0+l)*N + nn] = sT[(int)t*32+l];\n"
     "  }\n"
     "}\n"
     "// Dequantize a resident Q6_K weight [N][K] into a dense f32 [K][N] buffer, same role as\n"
     "// dequant_q4k_t. TinyLlama Q4_K_M is a MIXED file: 135 tensors are Q4_K but 21 are Q6_K, and those\n"
     "// 21 include ffn_down on 10 of the 22 layers — the largest projection in the layer. Without this\n"
     "// they fall back to the cooperative kernel at prefill batch sizes, which is ~2.4x slower than\n"
     "// expand-then-GEMM at that shape.\n"
     "//\n"
     "// Q6_K block = 210 bytes per 256 weights: ql[128] low nibbles, qh[64] upper 2 bits, scales[16]\n"
     "// int8 (one per 16 weights), then d. Element k splits as chunk=k/128, g=(k%128)/32, l=k%32:\n"
     "// group g takes its low/high nibble from ql[(g&1)*32+l] and its high bits from qh[l] shifted by\n"
     "// 2g, scaled by scales[l/16 + 2g].\n"
     "kernel void dequant_q6k_t(device const uchar* W [[buffer(0)]],\n"
     "                          device float* Out [[buffer(1)]],\n"
     "                          constant int* P [[buffer(2)]],\n"
     "                          uint2 tg [[threadgroup_position_in_grid]],\n"
     "                          ushort t [[thread_index_in_threadgroup]]) {\n"
     "  int K=P[0], N=P[1];\n"
     "  int n0=(int)tg.x*32, s=(int)tg.y;\n"
     "  int rowBytes=(K/256)*210;\n"
     "  int sb=s>>3, sub=s&7;\n"
     "  int k0=sb*256 + sub*32;\n"
     "  threadgroup float sT[32*32];\n"
     "  int n=n0+(int)t;\n"
     "  if (n<N){\n"
     "    int base=n*rowBytes + sb*210;\n"
     "    ushort dr=(ushort)W[base+208] | ((ushort)W[base+209]<<8);\n"
     "    float d=float(as_type<half>(dr));\n"
     "    device const char* sc=(device const char*)(W+base+192);\n"
     "    for (int i=0;i<32;i++){\n"
     "      int k=sub*32+i;\n"
     "      int chunk=k>>7, r=k&127, g=r>>5, l=r&31;\n"
     "      uchar qlb=W[base + chunk*64 + (g&1)*32 + l];\n"
     "      uchar qhb=W[base + 128 + chunk*32 + l];\n"
     "      int nib=(g<2)?(qlb&0xF):(qlb>>4);\n"
     "      int hi=(qhb>>(g*2))&3;\n"
     "      int q=(nib|(hi<<4))-32;\n"
     "      sT[(int)t*32+i] = d*(float)sc[chunk*8 + (l>>4) + g*2]*(float)q;\n"
     "    }\n"
     "  } else {\n"
     "    for (int i=0;i<32;i++) sT[(int)t*32+i]=0.0f;\n"
     "  }\n"
     "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  for (int i=0;i<32;i++){\n"
     "    int nn=n0+(int)t;\n"
     "    if (nn<N) Out[(k0+i)*N + nn] = sT[(int)t*32+i];\n"
     "  }\n"
     "}\n";


static id<MTLComputePipelineState> gDequantQ4K = nil;
static id<MTLComputePipelineState> gDequantQ6K = nil;
static int ensure_dequant_q4k(void) {
    if (gDequantQ4K != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kDequantQ4KSource options:nil error:&err];
    if (lib == nil) { fprintf(stderr, "metal: dequant_q4k_t build failed: %s\n", err?[[err localizedDescription] UTF8String]:"?"); return -10; }
    id<MTLFunction> fn = [lib newFunctionWithName:@"dequant_q4k_t"];
    if (fn == nil) return -11;
    gDequantQ4K = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    if (gDequantQ4K == nil) return -12;
    id<MTLFunction> fn6 = [lib newFunctionWithName:@"dequant_q6k_t"];
    if (fn6 != nil) gDequantQ6K = [gDevice newComputePipelineStateWithFunction:fn6 error:&err];
    return gDequantQ6K != nil ? 0 : -13;
}

static NSString* const kFlashMMSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "// FlashAttention on the SIMD matrix units, for PREFILL (sq>1). dk==64 only.\n"
     "//\n"
     "// The existing causal path routes to mha_decode_f32, which streams keys per QUERY ROW: right for\n"
     "// sq=1, wrong here. Measured, it runs at 282-295 GFLOP/s (~4% of peak) and becomes 58% of a\n"
     "// 1024-token prefill. This computes S = Q*K^T and O += P*V with simdgroup_multiply_accumulate, so\n"
     "// the K/V tile in threadgroup memory is reused across all 8 query rows of the tile.\n"
     "//\n"
     "// One threadgroup = one simdgroup = 8 query rows of one head. K/V are walked in tiles of 32.\n"
     "// Online softmax runs in threads over the score tile staged in threadgroup memory, which is the\n"
     "// standard arrangement: the matrix units produce S, scalar code rescales, the matrix units consume P.\n"
     "kernel void flash_mm_f32(device const float* Q [[buffer(0)]],\n"
     "                         device const float* K [[buffer(1)]],\n"
     "                         device const float* V [[buffer(2)]],\n"
     "                         device float* O [[buffer(3)]],\n"
     "                         constant int* P [[buffer(4)]],\n"
     "                         constant float* FP [[buffer(5)]],\n"
     "                         uint2 tg [[threadgroup_position_in_grid]],\n"
     "                         ushort tid [[thread_index_in_threadgroup]],\n"
     "                         ushort sg [[simdgroup_index_in_threadgroup]],\n"
     "                         ushort lane [[thread_index_in_simdgroup]]) {\n"
     "  int sq=P[0], sk=P[1], dm=P[2], heads=P[3], kvHeads=P[4], causal=P[6];\n"
     "  float scale=FP[0];\n"
     "  const int DK=64, BK=32, BQ=64;   // 8 simdgroups; one K/V tile serves 64 query rows\n"
     "  int h=(int)tg.x, qb=(int)tg.y*BQ;\n"
     "  if (h>=heads || qb>=sq) return;\n"
     "  int rep=heads/kvHeads, dkv=kvHeads*DK, qOff=h*DK, kvOff=(h/rep)*DK;\n"
     "  int q0=qb+(int)sg*8;\n"
     "\n"
     "  // sKV holds K then V during the loop and is REUSED as the output tile at the end:\n"
     "  // 2*BK*DK == BQ*DK exactly, and O is only written after the last K/V tile is consumed.\n"
     "  threadgroup float sKV[2*BK*DK], sS[BQ*BK], sM[BQ], sL[BQ], sC[BQ];\n"
     "  threadgroup float* sK = sKV; threadgroup float* sV = sKV + BK*DK;\n"
     "  simdgroup_float8x8 qm[8], om[8];\n"
     "  if (q0 + 8 <= sq) {\n"
     "    for (short d=0; d<8; d++)\n"
     "      simdgroup_load(qm[d], Q + (ulong)q0*dm + qOff + d*8, dm);\n"
     "  } else if (q0 < sq) {\n"
     "    // A matrix load reads eight complete rows. Stage the partial tile in\n"
     "    // the K/V scratch before the key loop starts.\n"
     "    for (int e=lane; e<8*DK; e+=32) {\n"
     "      int row=q0+e/DK;\n"
     "      sKV[e]=(row<sq) ? Q[(ulong)row*dm+qOff+e%DK] : 0.0f;\n"
     "    }\n"
     "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
     "    for (short d=0; d<8; d++) simdgroup_load(qm[d], sKV + d*8, DK);\n"
     "  } else {\n"
     "    for (short d=0; d<8; d++) qm[d]=make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
     "  }\n"
     "  for (short d=0; d<8; d++) om[d]=make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
     "  if (tid < BQ){ sM[tid] = -INFINITY; sL[tid] = 0.0f; }\n"
     "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "\n"
     "  int prefix = sk - sq;\n"
     "  int jmax = causal ? prefix + min(sq, qb + BQ) : sk;\n"
     "  for (int j0=0; j0<jmax; j0+=BK){\n"
     "    // stage K/V once for all BQ query rows — 128 threads instead of 32\n"
     "    // Vectorized staging: DK=64 is a multiple of 4, so one float4 move replaces four\n"
     "    // scalar ones. The staging is INSTRUCTION-bound, not byte-bound — halving the\n"
     "    // element size would not have helped, since the store count is what dominates.\n"
     "    for (int e4=(int)tid; e4<BK*DK/4; e4+=256){\n"
     "      int t=e4/(DK/4), d4=e4%(DK/4), j=j0+t;\n"
     "      float4 kv = 0.0f, vv = 0.0f;\n"
     "      if (j<sk){\n"
     "        device const float4* kp=(device const float4*)(K + (ulong)j*dkv + kvOff);\n"
     "        device const float4* vp=(device const float4*)(V + (ulong)j*dkv + kvOff);\n"
     "        kv = kp[d4]; vv = vp[d4];\n"
     "      }\n"
     "      ((threadgroup float4*)sK)[e4] = kv;\n"
     "      ((threadgroup float4*)sV)[e4] = vv;\n"
     "    }\n"
     "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "    for (short b=0; b<BK/8; b++){\n"
     "      simdgroup_float8x8 s = make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
     "      for (short d=0; d<8; d++){\n"
     "        simdgroup_float8x8 kt;\n"
     "        simdgroup_load(kt, sK + (ulong)b*8*DK + d*8, DK, ulong2(0,0), true);\n"
     "        simdgroup_multiply_accumulate(s, qm[d], kt, s);\n"
     "      }\n"
     "      simdgroup_store(s, sS + (ulong)sg*8*BK + b*8, BK);\n"
     "    }\n"
     "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "    // online softmax, FOUR threads per row: each covers 8 of the BK columns and the four\n"
     "    // reduce with simd_shuffle_xor. One thread per row left 192 of 256 threads idle and\n"
     "    // each survivor walking all 32 columns twice; this is 4x fewer iterations at full\n"
     "    // occupancy. The four threads of a row are tid 4r..4r+3, always inside one simdgroup\n"
     "    // (32 lanes = 8 rows), so they run in lockstep and the shuffles are well defined.\n"
     "    {\n"
     "      int r=(int)tid>>2, c0=((int)tid&3)*(BK/4);\n"
     "      int i = qb + r;\n"
     "      float mOld = sM[r];            // read by all four BEFORE any of them writes\n"
     "      float mxl = -INFINITY;\n"
     "      for (int t=c0; t<c0+BK/4; t++){\n"
     "        int j=j0+t;\n"
     "        float v = (j<sk && i<sq && (!causal || j<=prefix+i)) ? sS[r*BK+t]*scale : -INFINITY;\n"
     "        sS[r*BK+t] = v;\n"
     "        if (v>mxl) mxl = v;\n"
     "      }\n"
     "      mxl = max(mxl, simd_shuffle_xor(mxl, 1));\n"
     "      mxl = max(mxl, simd_shuffle_xor(mxl, 2));\n"
     "      float mx = max(mOld, mxl);\n"
     "      float ls = 0.0f;\n"
     "      for (int t=c0; t<c0+BK/4; t++){\n"
     "        float p = (sS[r*BK+t]==-INFINITY) ? 0.0f : exp(sS[r*BK+t]-mx);\n"
     "        sS[r*BK+t]=p; ls += p;\n"
     "      }\n"
     "      ls += simd_shuffle_xor(ls, 1);\n"
     "      ls += simd_shuffle_xor(ls, 2);\n"
     "      if (((int)tid&3)==0){\n"
     "        float c = (mx==-INFINITY) ? 1.0f : exp(mOld-mx);\n"
     "        sM[r]=mx; sL[r]=sL[r]*c+ls; sC[r]=c;\n"
     "      }\n"
     "    }\n"
     "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "    // O = diag(corr)*O + P*V, the diagonal built from this simdgroup's 8 rows\n"
     "    threadgroup float sD[8*64];\n"
     "    for (int e=(int)lane; e<64; e+=32) sD[sg*64+e] = 0.0f;\n"
     "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
     "    if (lane<8) sD[sg*64 + lane*8 + lane] = sC[sg*8+lane];\n"
     "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
     "    simdgroup_float8x8 dmx; simdgroup_load(dmx, sD + sg*64, 8);\n"
     "    for (short d=0; d<8; d++){\n"
     "      simdgroup_float8x8 sc2 = make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
     "      simdgroup_multiply_accumulate(sc2, dmx, om[d], sc2);\n"
     "      om[d] = sc2;\n"
     "    }\n"
     "    for (short b=0; b<BK/8; b++){\n"
     "      simdgroup_float8x8 pm; simdgroup_load(pm, sS + (ulong)sg*8*BK + b*8, BK);\n"
     "      for (short d=0; d<8; d++){\n"
     "        simdgroup_float8x8 vm; simdgroup_load(vm, sV + (ulong)b*8*DK + d*8, DK);\n"
     "        simdgroup_multiply_accumulate(om[d], pm, vm, om[d]);\n"
     "      }\n"
     "    }\n"
     "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  }\n"
     "  threadgroup float* sO = sKV;\n"
     "  for (short d=0; d<8; d++) simdgroup_store(om[d], sO + (ulong)sg*8*DK + d*8, DK);\n"
     "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  for (int e=(int)tid; e<BQ*DK; e+=256){\n"
     "    int r=e/DK, d=e%DK;\n"
     "    if (qb+r < sq){\n"
     "      float ll = sL[r];\n"
     "      O[(ulong)(qb+r)*dm + qOff + d] = (ll>0.0f) ? sO[e]/ll : 0.0f;\n"
     "    }\n"
     "  }\n"
     "}\n";

static id<MTLComputePipelineState> gFlashMM = nil;
static int gFlashMMEnabled = 1;
void mtl_set_flash_mm(int on) { gFlashMMEnabled = on ? 1 : 0; }
static int ensure_flash_mm(void) {
    if (gFlashMM != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kFlashMMSource options:nil error:&err];
    if (lib == nil) { fprintf(stderr, "metal: flash_mm_f32 build failed: %s\n", err?[[err localizedDescription] UTF8String]:"?"); return -10; }
    id<MTLFunction> fn = [lib newFunctionWithName:@"flash_mm_f32"];
    if (fn == nil) return -11;
    gFlashMM = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    return gFlashMM != nil ? 0 : -12;
}



static BOOL encode_m2_flash_mm(void *rec, void *q, void *k, void *v, void *out,
                               int sq, int sk, int heads, int kvHeads, int causal, float scale, bool ordered, bool halfKV, int dk, uint32_t quantizedValues, NSUInteger qOffset, NSUInteger kvOffset, NSUInteger outOffset);

// Record matrix-unit attention for 64 features per head. The default square
// MHA route preserves the order of its established softmax reduction.
static int record_flash_mm(void* rec, void* qh, void* kh, void* vh, void* oh,
                           int sq, int sk, int dm, int heads, int kvHeads, int causal, float scale, bool ordered,
                           NSUInteger qOffset, NSUInteger kvOffset, NSUInteger outOffset) {
    if (rec == NULL || qh == NULL || kh == NULL || vh == NULL || oh == NULL) return -2;
    if (dm > 0 && dm % 64 == 0 && heads == dm / 64 && kvHeads > 0 && heads % kvHeads == 0 &&
        encode_m2_flash_mm(rec, qh, kh, vh, oh, sq, sk, heads, kvHeads, causal, scale, ordered, false, 64, 0, qOffset, kvOffset, outOffset)) return 0;
    if (ensure_flash_mm() != 0) return -6;
    int P[7] = {sq, sk, dm, heads, kvHeads, 64, causal};
    float FP[1] = {scale};
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"mha.flash_mm");
    [enc setComputePipelineState:gFlashMM];
    [enc setBuffer:(__bridge id<MTLBuffer>)qh offset:qOffset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)kh offset:kvOffset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)vh offset:kvOffset atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)oh offset:outOffset atIndex:3];
    [enc setBytes:P length:sizeof(P) atIndex:4];
    [enc setBytes:FP length:sizeof(FP) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(heads, (sq+63)/64, 1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}


int mtl_recorder_flash_mm(void *rec, void *q, void *k, void *v, void *out,
                          int sq, int sk, int dm, int heads, int kvHeads, int causal, float scale) {
    return record_flash_mm(rec, q, k, v, out, sq, sk, dm, heads, kvHeads, causal, scale, false, 0, 0, 0);
}

// Feasibility probe: does this device's MSL accept half-input MMA into a float accumulator?
static NSString* const kMixedProbeSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void mixed_probe(device const half* A [[buffer(0)]],\n"
     "                        device const half* B [[buffer(1)]],\n"
     "                        device float* C [[buffer(2)]]) {\n"
     "  simdgroup_half8x8 a, b;\n"
     "  simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
     "  simdgroup_load(a, A, 8);\n"
     "  simdgroup_load(b, B, 8);\n"
     "  simdgroup_multiply_accumulate(acc, a, b, acc);\n"
     "  simdgroup_store(acc, C, 8);\n"
     "}\n";

int mtl_probe_mixed_mma(void) {
    if (ensure_init() != 0) return -1;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kMixedProbeSource options:nil error:&err];
    if (lib == nil) { fprintf(stderr, "mixed MMA unsupported: %s\n", err?[[err localizedDescription] UTF8String]:"?"); return -10; }
    return [lib newFunctionWithName:@"mixed_probe"] != nil ? 0 : -11;
}

// Scratch for the dequantized weight, grown on demand and reused. One buffer is enough: compute
// encoders in a command buffer execute in submission order, so dequant(A) -> gemm(A) -> dequant(B)
// -> gemm(B) never races. It is sized by the largest projection the model uses (for TinyLlama the
// column-fused gate|up at K=2048 N=11264, ~92 MB) and every layer reuses it.
static id<MTLBuffer> gDQScratch = nil;
static size_t gDQScratchLen = 0;
static id<MTLBuffer> dq_scratch(size_t bytes) {
    if (gDQScratch != nil && gDQScratchLen >= bytes) return gDQScratch;
    gDQScratch = [gDevice newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    gDQScratchLen = (gDQScratch != nil) ? bytes : 0;
    return gDQScratch;
}

// The cooperative kernels serve ANY M: each takes its row index from group.y and the dispatch
// passes M as the grid's y extent. An earlier M<=512 cap here was arbitrary and cost a cliff —
// past it a projection fell to the non-cooperative kernel, whose per-row cost is ~2.5x worse:
//
//   K=2048 N=256   M=512  714.0us (1.4us/row)   M=640 2225.6us (3.5us/row)  M=1024 3461.8us
//   cap removed            M=512  713.7us (1.4)  M=640  893.6us (1.4)        M=1024 1426.5us
//
// End to end on prompts past the cap: 959.7 -> 1128.4 tok/s at n=640, 814.8 -> 930.9 at n=1024,
// with n=256 unchanged as the control.
//
// q4k_dq_gemm_eligible: expanding the weight once and running a dense GEMM beats re-deriving it per
// query row above a batch size AND above an output width. Both thresholds are measured.
//
// Batch: crossover at M~18 on an M2 Pro (M=16 0.90x, M=24 1.34x, M=32 1.81x, M=64 2.56x,
// M=256 5.37x); 24 keeps a margin.
//
// Width: that batch crossover was measured at ONE shape, K=2048 N=5632, and applying it to every
// shape was wrong. A narrow projection has a tiny weight for the cooperative kernel to re-read
// while the dense GEMM stays launch-bound, so the balance inverts. At M=64, K=2048:
//
//   N= 256  coop 130.9us  dq+gemm 170.0us  -> COOPERATIVE WINS
//   N= 512  coop 194.6us  dq+gemm 165.9us
//   N=1024  coop 358.3us  dq+gemm 199.0us
//   N=2048  coop 714.2us  dq+gemm 260.2us
//   N=5632  coop 1954.5us dq+gemm 737.5us
//
// This matters for GQA models generally, not just this one: k and v project to kvHeads*headDim,
// which is 256 here and small in every grouped-query model.
static int gDQGemmEnabled = 1;
void mtl_set_q4k_dq_gemm(int on) { gDQGemmEnabled = on ? 1 : 0; }
static int q4k_dq_gemm_eligible(int M, int K, int N, int qt) {
    return gDQGemmEnabled && (qt == 12 || qt == 14) && M >= 24 && N >= 512 && K % 256 == 0 && ensure_dequant_q4k() == 0;
}

// mtl_recorder_dequant_q4k records the dequantization of a resident Q4_K weight into a dense f32
// [K][N] buffer.
// ---- persistent expanded-weight cache --------------------------------------
// The expansion is the ENTIRE fixed cost of a prefill pass, and it is redone every pass over
// weights that never change. Fitting whole-model prefill at n=64..512 (TinyLlama-1.1B Q4_K_M):
//
//   expand-then-GEMM   fixed 37.03 ms/pass   marginal 0.4691 ms/token
//   cooperative        fixed  0.00 ms/pass   marginal 2.7109 ms/token
//
// The cooperative arm's fixed term is exactly zero, which is what identifies the 37 ms as the
// expansion and nothing else. At n=64 that is 54-60% of the pass.
//
// Caching the expanded weight removes it entirely, at the cost of holding the model a second time
// in f16: about 1.94 GB for the 636 MB TinyLlama Q4_K weights. The default budget below caps that cost.
//
// Keep cache entries tied to the lifetime of the uploaded weight. A cold
// expansion can be reused without a fill in its recording command buffer.
// Other recorders must encode a fill until one completes successfully.
@interface GOAIWeightExpansion : NSObject
@property(nonatomic, strong) id<MTLBuffer> buffer;
@property(atomic) BOOL ready;
@property(nonatomic) BOOL rowMajor;
@property(nonatomic) NSUInteger sourceOffset;
@end
@implementation GOAIWeightExpansion
@end

static NSMapTable<id<MTLBuffer>, GOAIWeightExpansion*> *gWCache;
static os_unfair_lock gWCacheLock = OS_UNFAIR_LOCK_INIT;
static char gWCachePendingKey;
static size_t gWCacheBytes, gWGroupBytes;
static _Atomic size_t gWCacheMax = SIZE_MAX;
static int gWCacheHits, gWCacheMisses;

// Default budget: an eighth of physical RAM, capped at 4 GB. The cache holds each quantized weight's
// f16 expansion — ~3x the model file — and removes the expansion that is otherwise redone every
// prefill pass (37 ms/pass for TinyLlama, over half of a short-prompt token). Weights past the
// budget silently fall back to per-pass expansion, so a model too large for the budget is slower
// rather than broken, and an eighth of RAM cannot displace the model itself.
static double default_cache_bytes(void) {
    uint64_t mem = 0; size_t len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, NULL, 0) != 0 || mem == 0) return 0.0;
    double budget = (double)mem / 8.0;
    if (budget > 4e9) budget = 4e9;
    return budget;
}

static size_t wcache_limit(void) {
    size_t limit = atomic_load_explicit(&gWCacheMax, memory_order_relaxed);
    if (limit == SIZE_MAX) {
        size_t initial = (size_t)default_cache_bytes();
        atomic_compare_exchange_strong(&gWCacheMax, &limit, initial);
        limit = atomic_load_explicit(&gWCacheMax, memory_order_relaxed);
    }
    return limit;
}

double mtl_set_weight_cache(double max_gb) {
    os_unfair_lock_lock(&gWCacheLock);
    size_t previous = wcache_limit();
    size_t limit = max_gb <= 0.0 ? 0 : (size_t)(max_gb * 1e9);
    atomic_store(&gWCacheMax, limit);
    if (!limit) { gWCache = nil; gWCacheBytes = 0; }
    gWCacheHits = 0; gWCacheMisses = 0;
    os_unfair_lock_unlock(&gWCacheLock);
    return (double)previous / 1e9;
}

void mtl_weight_cache_stats(int* hits, int* misses, double* bytes) {
    os_unfair_lock_lock(&gWCacheLock);
    if (hits) *hits = gWCacheHits;
    if (misses) *misses = gWCacheMisses;
    if (bytes) *bytes = (double)(gWCacheBytes + gWGroupBytes);
    os_unfair_lock_unlock(&gWCacheLock);
}

static void wcache_forget(id<MTLBuffer> src) {
    os_unfair_lock_lock(&gWCacheLock);
    GOAIWeightExpansion *entry = [gWCache objectForKey:src];
    if (entry) {
        gWCacheBytes -= entry.buffer.length;
        [gWCache removeObjectForKey:src];
    }
    os_unfair_lock_unlock(&gWCacheLock);
}

static GOAIWeightExpansion *wcache_lookup(id<MTLCommandBuffer> cmd, id<MTLBuffer> src, size_t bytes,
                                          NSUInteger offset, bool rowMajor, int *needsFill) {
    *needsFill = 1;
    os_unfair_lock_lock(&gWCacheLock);
    size_t limit = wcache_limit();
    GOAIWeightExpansion *entry = [gWCache objectForKey:src];
    if (entry && (entry.rowMajor != rowMajor || entry.sourceOffset != offset || entry.buffer.length != bytes)) {
        os_unfair_lock_unlock(&gWCacheLock);
        return nil;
    }
    if (entry) {
        bool ready = entry.ready;
        if (!ready) {
            NSSet *pending = objc_getAssociatedObject(cmd, &gWCachePendingKey);
            ready = [pending containsObject:entry];
        }
        *needsFill = !ready;
        if (*needsFill) gWCacheMisses++; else gWCacheHits++;
    } else if (limit && gWCacheBytes + gWGroupBytes + bytes <= limit) {
        id<MTLBuffer> buffer = [gDevice newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (buffer) {
            if (!gWCache) gWCache = [NSMapTable mapTableWithKeyOptions:NSPointerFunctionsObjectPointerPersonality
                                                          valueOptions:NSPointerFunctionsStrongMemory];
            entry = [GOAIWeightExpansion new];
            entry.buffer = buffer;
            entry.rowMajor = rowMajor;
            entry.sourceOffset = offset;
            [gWCache setObject:entry forKey:src];
            gWCacheBytes += buffer.length;
            gWCacheMisses++;
        }
    }
    os_unfair_lock_unlock(&gWCacheLock);
    return entry;
}

static void wcache_recorded_fill(id<MTLCommandBuffer> cmd, GOAIWeightExpansion *entry) {
    NSMutableSet *pending = objc_getAssociatedObject(cmd, &gWCachePendingKey);
    if (!pending) {
        pending = [NSMutableSet new];
        objc_setAssociatedObject(cmd, &gWCachePendingKey, pending, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        [cmd addCompletedHandler:^(id<MTLCommandBuffer> completed) {
            if (completed.status == MTLCommandBufferStatusCompleted)
                for (GOAIWeightExpansion *filled in pending) filled.ready = YES;
        }];
    }
    [pending addObject:entry];
}

// A heterogeneous QKV group cannot use gWCache's source-buffer pointer key: it has three sources
// and one interleaved destination. Reserve its combined f16 expansion against the SAME byte budget
// instead. The Go owner retains all three sources and this buffer, so no duplicate per-segment
// expansions are added to gWCache and the reservation is returned exactly once at Close.
void* mtl_qgroup_alloc(int nbytes) {
    if (ensure_init() != 0 || nbytes <= 0) return NULL;
    os_unfair_lock_lock(&gWCacheLock);
    size_t limit = wcache_limit();
    id<MTLBuffer> buf = nil;
    if (limit && gWCacheBytes + gWGroupBytes + (size_t)nbytes <= limit) {
        buf = [gDevice newBufferWithLength:(size_t)nbytes options:MTLResourceStorageModePrivate];
        if (buf) { gWGroupBytes += buf.length; gWCacheMisses++; }
    }
    os_unfair_lock_unlock(&gWCacheLock);
    return (__bridge_retained void*)buf;
}

void mtl_qgroup_free(void* handle) {
    if (handle == NULL) return;
    id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)handle;
    os_unfair_lock_lock(&gWCacheLock);
    gWGroupBytes = buf.length <= gWGroupBytes ? gWGroupBytes - buf.length : 0;
    os_unfair_lock_unlock(&gWCacheLock);
}

int mtl_qgroup_download(void* handle, void* dst, int nbytes) {
    if (handle == NULL || dst == NULL || nbytes < 0) return -2;
    id<MTLBuffer> src = (__bridge id<MTLBuffer>)handle;
    if ((size_t)nbytes > src.length) return -3;
    id<MTLBuffer> staging = [gDevice newBufferWithLength:(size_t)nbytes options:MTLResourceStorageModeShared];
    if (staging == nil) return -4;
    id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    [blit copyFromBuffer:src sourceOffset:0 toBuffer:staging destinationOffset:0 size:(size_t)nbytes];
    [blit endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return -5;
    memcpy(dst, staging.contents, (size_t)nbytes);
    return 0;
}

// ---- f16 prefill weight path (small-M only) --------------------------------
// TestGEMMF16OnlyWinsWhenBandwidthBound measured an f16 MPS GEMM at 1.28x of f32 at M=64 and 0.97x
// from M=256 up: halving the weight bytes only helps while the GEMM is throttled on the weight read,
// and this GPU's matrix units give f16 no arithmetic advantage once it is compute-bound. So this
// path exists for short prompts only and is gated on M.
static NSString* const kQ4KF16Source =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "// Same traversal and staging as dequant_q4k_t (see there for the transpose rationale), writing\n"
     "// half instead of float: 23 MB instead of 46 MB for a K=2048 N=5632 weight, halving both this\n"
     "// kernel's write and the GEMM's subsequent read.\n"
     "kernel void dequant_q4k_t_h(device const uchar* W [[buffer(0)]],\n"
     "                            device half* Out [[buffer(1)]],\n"
     "                            constant int* P [[buffer(2)]],\n"
     "                            uint2 tg [[threadgroup_position_in_grid]],\n"
     "                            ushort t [[thread_index_in_threadgroup]]) {\n"
     "  int K=P[0], N=P[1], DN=P[2], DO=P[3];\n"
     "  int n0=(int)tg.x*32, s=(int)tg.y;\n"
     "  int rowBytes=(K/256)*144;\n"
     "  int sb=s>>3, pr=(s>>1)&3, hf=s&1;\n"
     "  int k0=sb*256 + pr*64 + hf*32;\n"
     "  threadgroup float sT[32*32];\n"
     "  int n=n0+(int)t;\n"
     "  if (n<N){\n"
     "    int base=n*rowBytes + sb*144;\n"
     "    ushort dr=(ushort)W[base] | ((ushort)W[base+1]<<8);\n"
     "    ushort dmr=(ushort)W[base+2] | ((ushort)W[base+3]<<8);\n"
     "    float d=float(as_type<half>(dr)), dmin=float(as_type<half>(dmr));\n"
     "    int sbase=base+4, qbase=base+16;\n"
     "    int is=pr*2+hf, sc, mn;\n"
     "    if (is<4){ sc=W[sbase+is]&63; mn=W[sbase+is+4]&63; }\n"
     "    else { sc=(W[sbase+is+4]&0xF)|((W[sbase+is-4]>>6)<<4); mn=(W[sbase+is+4]>>4)|((W[sbase+is]>>6)<<4); }\n"
     "    float dl=d*(float)sc, ml=dmin*(float)mn;\n"
     "    int qb=qbase+pr*32;\n"
     "    for (int l=0;l<32;l++){\n"
     "      uchar qbyte=W[qb+l];\n"
     "      int nib=(hf==0)?(qbyte&0xF):(qbyte>>4);\n"
     "      sT[(int)t*32+l] = dl*(float)nib - ml;\n"
     "    }\n"
     "  } else {\n"
     "    for (int l=0;l<32;l++) sT[(int)t*32+l]=0.0f;\n"
     "  }\n"
     "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  for (int l=0;l<32;l++){\n"
     "    int nn=n0+(int)t;\n"
     "    if (nn<N) Out[(k0+l)*DN + DO + nn] = (half)sT[(int)t*32+l];\n"
     "  }\n"
     "}\n"
     "kernel void dequant_q6k_t_h(device const uchar* W [[buffer(0)]],\n"
     "                            device half* Out [[buffer(1)]],\n"
     "                            constant int* P [[buffer(2)]],\n"
     "                            uint2 tg [[threadgroup_position_in_grid]],\n"
     "                            ushort t [[thread_index_in_threadgroup]]) {\n"
     "  int K=P[0], N=P[1], DN=P[2], DO=P[3];\n"
     "  int n0=(int)tg.x*32, s=(int)tg.y;\n"
     "  int rowBytes=(K/256)*210;\n"
     "  int sb=s>>3, sub=s&7;\n"
     "  int k0=sb*256 + sub*32;\n"
     "  threadgroup float sT[32*32];\n"
     "  int n=n0+(int)t;\n"
     "  if (n<N){\n"
     "    int base=n*rowBytes + sb*210;\n"
     "    ushort dr=(ushort)W[base+208] | ((ushort)W[base+209]<<8);\n"
     "    float d=float(as_type<half>(dr));\n"
     "    device const char* sc=(device const char*)(W+base+192);\n"
     "    for (int i=0;i<32;i++){\n"
     "      int k=sub*32+i;\n"
     "      int chunk=k>>7, r=k&127, g=r>>5, l=r&31;\n"
     "      uchar qlb=W[base + chunk*64 + (g&1)*32 + l];\n"
     "      uchar qhb=W[base + 128 + chunk*32 + l];\n"
     "      int nib=(g<2)?(qlb&0xF):(qlb>>4);\n"
     "      int hi=(qhb>>(g*2))&3;\n"
     "      int q=(nib|(hi<<4))-32;\n"
     "      sT[(int)t*32+i] = d*(float)sc[chunk*8 + (l>>4) + g*2]*(float)q;\n"
     "    }\n"
     "  } else {\n"
     "    for (int i=0;i<32;i++) sT[(int)t*32+i]=0.0f;\n"
     "  }\n"
     "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  for (int i=0;i<32;i++){\n"
     "    int nn=n0+(int)t;\n"
     "    if (nn<N) Out[(k0+i)*DN + DO + nn] = (half)sT[(int)t*32+i];\n"
     "  }\n"
     "}\n"
     "kernel void cvt_f32_to_h(device const float* In [[buffer(0)]],\n"
     "                         device half* Out [[buffer(1)]],\n"
     "                         constant int* P [[buffer(2)]],\n"
     "                         uint i [[thread_position_in_grid]]) {\n"
     "  if ((int)i < P[0]) Out[i] = (half)In[i];\n"
     "}\n"
     "kernel void cvt_h_to_f32(device const half* In [[buffer(0)]],\n"
     "                         device float* Out [[buffer(1)]],\n"
     "                         constant int* P [[buffer(2)]],\n"
     "                         uint i [[thread_position_in_grid]]) {\n"
     "  if ((int)i < P[0]) Out[i] = (float)In[i];\n"
     "}\n";

static id<MTLComputePipelineState> gDequantQ4KH = nil;
static id<MTLComputePipelineState> gDequantQ6KH = nil;
static id<MTLComputePipelineState> gCvtF32ToH = nil;
static id<MTLComputePipelineState> gCvtHToF32 = nil;
static int ensure_q4k_f16(void) {
    if (gDequantQ4KH != nil && gDequantQ6KH != nil && gCvtF32ToH != nil && gCvtHToF32 != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kQ4KF16Source options:nil error:&err];
    if (lib == nil) { fprintf(stderr, "metal: q4k f16 path build failed: %s\n", err?[[err localizedDescription] UTF8String]:"?"); return -10; }
    id<MTLFunction> f1 = [lib newFunctionWithName:@"dequant_q4k_t_h"];
    id<MTLFunction> f4 = [lib newFunctionWithName:@"dequant_q6k_t_h"];
    id<MTLFunction> f2 = [lib newFunctionWithName:@"cvt_f32_to_h"];
    id<MTLFunction> f3 = [lib newFunctionWithName:@"cvt_h_to_f32"];
    if (f1 == nil || f2 == nil || f3 == nil || f4 == nil) return -11;
    gDequantQ4KH = [gDevice newComputePipelineStateWithFunction:f1 error:&err];
    gDequantQ6KH = [gDevice newComputePipelineStateWithFunction:f4 error:&err];
    gCvtF32ToH   = [gDevice newComputePipelineStateWithFunction:f2 error:&err];
    gCvtHToF32   = [gDevice newComputePipelineStateWithFunction:f3 error:&err];
    return (gDequantQ4KH != nil && gDequantQ6KH != nil && gCvtF32ToH != nil && gCvtHToF32 != nil) ? 0 : -12;
}

// Grouped projections use separate scratch for input and output.
static id<MTLBuffer> gF16X = nil;  static size_t gF16XLen = 0;
static id<MTLBuffer> gF16O = nil;  static size_t gF16OLen = 0;
static id<MTLBuffer> f16_scratch(__strong id<MTLBuffer>* slot, size_t* len, size_t bytes) {
    if (*slot != nil && *len >= bytes) return *slot;
    *slot = [gDevice newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    *len = (*slot != nil) ? bytes : 0;
    return *slot;
}

static void recorder_encode_cvt(void* rec, id<MTLComputePipelineState> pipe,
                                id<MTLBuffer> in, id<MTLBuffer> out, int n,
                                NSString* profileLabel) {
    int P[1] = {n};
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, profileLabel);
    [enc setComputePipelineState:pipe];
    [enc setBuffer:in offset:0 atIndex:0];
    [enc setBuffer:out offset:0 atIndex:1];
    [enc setBytes:P length:sizeof(P) atIndex:2];
    NSUInteger tg = pipe.maxTotalThreadsPerThreadgroup;
    if (tg > 256) tg = 256;
    [enc dispatchThreads:MTLSizeMake((NSUInteger)n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
}

static NSString *quantExpandSource;

void mtl_set_quant_expand_source(const char *source, size_t length) {
    quantExpandSource = [[NSString alloc] initWithBytes:source length:length encoding:NSUTF8StringEncoding];
}

static id<MTLLibrary> quant_expand_library(void) {
    static dispatch_once_t init;
    static id<MTLLibrary> library;
    dispatch_once(&init, ^{
        library = [gDevice newLibraryWithSource:quantExpandSource options:nil error:NULL];
    });
    return library;
}

static id<MTLComputePipelineState> quant_legacy_q5_pipeline(int qt) {
    static dispatch_once_t init[2];
    static id<MTLComputePipelineState> pipelines[2];
    int index = qt - 6;
    dispatch_once(&init[index], ^{
        uint16_t format = qt;
        MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
        [values setConstantValue:&format type:MTLDataTypeUShort atIndex:0];
        id<MTLFunction> fn = [quant_expand_library() newFunctionWithName:@"quant_legacy_q5_matvec" constantValues:values error:NULL];
        id<MTLComputePipelineState> pipe = fn ? [gDevice newComputePipelineStateWithFunction:fn error:NULL] : nil;
        if (pipe.threadExecutionWidth == 32 && pipe.maxTotalThreadsPerThreadgroup >= 64) pipelines[index] = pipe;
    });
    return pipelines[index];
}

static id<MTLBuffer> iq_grid_prefill_buffer(int qt, int index) {
    return qt == 19 || qt == 29 ? gIQ1Grid : gIQPrefillGrids[index];
}

static id<MTLComputePipelineState> iq_grid_expand_pipeline(int qt, int index) {
    static dispatch_once_t init[7];
    static id<MTLComputePipelineState> pipelines[7];
    dispatch_once(&init[index], ^{
        uint16_t format = qt;
        MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
        [values setConstantValue:&format type:MTLDataTypeUShort atIndex:0];
        id<MTLFunction> fn = [iq_grid_library() newFunctionWithName:@"iq_grid_expand_f16" constantValues:values error:NULL];
        if (fn) pipelines[index] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    return pipelines[index];
}

static bool quant_expand_row_major(int qt) {
    return qt == 3 || qt == 10 || qt == 11 || qt == 20 || qt == 23 || iq_grid_format(qt) >= 0;
}

static id<MTLComputePipelineState> quant_expand_f16_pipeline(int qt) {
    if (qt == 12 || qt == 14) {
        if (ensure_q4k_f16() != 0) return nil;
        return qt == 12 ? gDequantQ4KH : gDequantQ6KH;
    }
    int index;
    switch (qt) {
        case 2: index = 0; break;
        case 6: index = 1; break;
        case 7: index = 2; break;
        case 8: index = 3; break;
        case 13: index = 4; break;
        case 3: index = 5; break;
        case 10: index = 6; break;
        case 11: index = 7; break;
        case 23: index = 8; break;
        case 20: index = 9; break;
        default: return nil;
    }
    static dispatch_once_t initPipeline[10];
    static id<MTLComputePipelineState> pipelines[10];
    dispatch_once(&initPipeline[index], ^{
        uint16_t format = qt;
        MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
        [values setConstantValue:&format type:MTLDataTypeUShort atIndex:0];
        id<MTLFunction> fn = [quant_expand_library() newFunctionWithName:@"quant_expand_f16" constantValues:values error:NULL];
        if (fn) pipelines[index] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    return pipelines[index];
}

static void recorder_dequant_f16_weight(void *rec, id<MTLComputePipelineState> pipe,
    id<MTLBuffer> weight, NSUInteger offset, id<MTLBuffer> expanded, int K, int N,
    int destinationN, int destinationOffset, bool rowMajor, id<MTLBuffer> codebook, NSString *profileLabel) {
    int P[4] = {K, N, destinationN, destinationOffset};
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, profileLabel);
    [enc setComputePipelineState:pipe];
    [enc setBuffer:weight offset:offset atIndex:0];
    [enc setBuffer:expanded offset:0 atIndex:1];
    [enc setBytes:P length:codebook ? 2 * sizeof(int) : sizeof(P) atIndex:2];
    if (codebook) [enc setBuffer:codebook offset:0 atIndex:3];
    MTLSize grid = rowMajor ? MTLSizeMake((K / 32 + 31) / 32, N, 1) : MTLSizeMake((N + 31) / 32, K / 32, 1);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
}

static int recorder_dequant_f16_segment(void* rec, id<MTLBuffer> weight,
                                        id<MTLBuffer> expanded, int K, int N,
                                        int destinationN, int destinationOffset,
                                        int qtype, NSString* profileLabel) {
    id<MTLComputePipelineState> pipe = quant_expand_f16_pipeline(qtype);
    if (!pipe) return -6;
    recorder_dequant_f16_weight(rec, pipe, weight, 0, expanded, K, N, destinationN, destinationOffset, false, nil, profileLabel);
    return 0;
}

// Installed once during package initialization. Metal compilation remains lazy.
static NSString *m2PrefillSource;
void mtl_set_m2_prefill_source(const char *source, size_t length) {
    if ([gDevice.name hasPrefix:@"Apple M2"]) {
        m2PrefillSource = [[NSString alloc] initWithBytes:source length:length
                                                   encoding:NSUTF8StringEncoding];
    }
}

static id<MTLLibrary> m2_prefill_library(void) {
    static dispatch_once_t once;
    static id<MTLLibrary> library;
    dispatch_once(&once, ^{
        library = [gDevice newLibraryWithSource:m2PrefillSource options:nil error:NULL];
    });
    return library;
}

typedef enum {
    M2PackedProjection, M2CachedScores, M2FlashPartials, M2GateInput, M2GateProduct, M2PadA, M2PadB, M2MoE,
    M2ExpandWeight, M2ExpandInput, M2ExpandOutput, M2CompactKVPartials, M2ScratchCount
} M2ScratchKind;

// A five-way split of 512 queries, 16 heads and 256 features takes about 40 MiB.
static const NSUInteger m2FlashPartialsLimit = 44u << 20;

// Each command buffer owns its writable scratch until completion. Keep one
// completed private buffer per purpose for later recorders.
static id<MTLBuffer> recorder_prefill_scratch(void *rec, M2ScratchKind kind, NSUInteger bytes) {
    static char keys[M2ScratchCount];
    static os_unfair_lock lock = OS_UNFAIR_LOCK_INIT;
    static id<MTLBuffer> spare[M2ScratchCount];
    id<MTLCommandBuffer> cmd = recorder_command_buffer(rec);
    id<MTLBuffer> buffer = objc_getAssociatedObject(cmd, &keys[kind]);
    if (buffer.length >= bytes) return buffer;
    bool cacheable = bytes <= (kind == M2FlashPartials ? m2FlashPartialsLimit : 16u << 20);
    if (cacheable) {
        os_unfair_lock_lock(&lock);
        if (spare[kind].length >= bytes) {
            buffer = spare[kind];
            spare[kind] = nil;
        }
        os_unfair_lock_unlock(&lock);
    }
    if (buffer.length < bytes)
        buffer = [gDevice newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    if (!buffer) return nil;
    objc_setAssociatedObject(cmd, &keys[kind], buffer, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    if (cacheable) {
        [cmd addCompletedHandler:^(id<MTLCommandBuffer> completed) {
            os_unfair_lock_lock(&lock);
            if (buffer.length > spare[kind].length) spare[kind] = buffer;
            os_unfair_lock_unlock(&lock);
        }];
    }
    return buffer;
}

int mtl_recorder_rmsnorm_f32_matvec(void *rec, void *x, void *gain, void *weights,
                                    void *normalized, void *out, int k, int n, float eps, int barrierBefore) {
    if (!m2PrefillSource) return 1;
    static dispatch_once_t init;
    static id<MTLComputePipelineState> pipe;
    dispatch_once(&init, ^{
        id<MTLFunction> fn = [m2_prefill_library() newFunctionWithName:@"rmsnorm_f32_matvec"];
        if (fn) pipe = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    if (pipe.threadExecutionWidth != 32 || pipe.maxTotalThreadsPerThreadgroup < 512) return 1;
    if (barrierBefore) recorder_memory_barrier(rec);
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"rmsnorm.f32.matvec");
    if (!enc) return -3;
    struct { uint32_t width, outputs; float eps; } shape = {k, n, eps};
    [enc setComputePipelineState:pipe];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)gain offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)weights offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)normalized offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:4];
    [enc setBytes:&shape length:sizeof shape atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(n/4, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

static BOOL encode_m2_matmul(void *rec, id<MTLBuffer> a, size_t aOff, id<MTLBuffer> b, size_t bOff,
                             id<MTLBuffer> out, size_t outOff, int m, int k, int n, int bStride, bool accumulate) {
    if (!m2PrefillSource || m <= 0 || n <= 0 || k < 32 || bStride < n) return NO;
    size_t cells = (size_t)m * n;
    size_t aCells = (size_t)m * k, bCells = (size_t)(k - 1) * bStride + n;
    if (cells > UINT32_MAX || aCells > UINT32_MAX || bCells > UINT32_MAX) return NO;
    if (aOff > a.length || bOff > b.length || outOff > out.length ||
        (a.length - aOff) / sizeof(float) < aCells ||
        (b.length - bOff) / sizeof(float) < bCells ||
        (out.length - outOff) / sizeof(float) < cells) return NO;

    // A few router columns fit a narrow matvec group for each input row.
    bool smallBatch = m <= 8 && n <= 32;
    if ((m == 1 || smallBatch) && !accumulate && k >= 512 && n <= 256 && n % 4 == 0) {
        static dispatch_once_t init;
        static id<MTLComputePipelineState> narrow;
        dispatch_once(&init, ^{
            id<MTLFunction> fn = [m2_prefill_library() newFunctionWithName:@"dense_matvec_narrow"];
            if (fn) narrow = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
        });
        if (narrow.threadExecutionWidth == 32 && narrow.maxTotalThreadsPerThreadgroup >= 512) {
            uint32_t shape[] = {m, k, n, bStride};
            id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"matvec.f32.narrow");
            [enc setComputePipelineState:narrow];
            [enc setBuffer:a offset:aOff atIndex:0];
            [enc setBuffer:b offset:bOff atIndex:1];
            [enc setBuffer:out offset:outOff atIndex:2];
            [enc setBytes:shape length:sizeof(shape) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(n / 4, m, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            recorder_end_compute_encoder(rec, enc);
            return YES;
        }
    }
    if (cells * (size_t)k < (1u << 16)) return NO;

    // Wider fragments reuse each input tile across more products. For a
    // short column dimension, small fragments expose more independent rows.
    uint16_t tile = 2;
    if (n <= 32 || (k < 128 && n <= 64)) tile = 0;
    else if (m <= 8 || n <= 64) tile = 1;
    else if (m >= 24 && k >= 512 && n >= 512) tile = 3;
    if (m >= 1024 && n >= 1024 && k >= 1536) tile = 4;
    static const unsigned rows[] = {8, 8, 16, 32, 32}, cols[] = {8, 16, 16, 32, 64};
    unsigned bands = ((unsigned)n + cols[tile] - 1) / cols[tile];
    unsigned blocks = ((unsigned)m + rows[tile] - 1) / rows[tile];
    bool packed = k % 8 == 0 && n % 8 == 0 && bStride % 2 == 0 && ((aOff | bOff | outOff) & 7) == 0;
    // With few output fragments, let several SIMD groups share a tile.
    // Keep at least 64 inner elements per group to amortize the reduction.
    unsigned paddedRows = blocks * rows[tile], paddedInner = ((unsigned)k + 7) / 8 * 8;
    unsigned paddedCols = bands * cols[tile];
    size_t aPacked = (size_t)paddedRows * paddedInner, bPacked = (size_t)paddedInner * paddedCols;
    id<MTLBuffer> aa = nil, bb = nil;
    static dispatch_once_t initPad;
    static id<MTLComputePipelineState> pad;
    // Large ragged products amortize the copy into complete input tiles.
    // Repack on each call since the caller can modify either source.
    if (!packed && m >= 128 && n >= 128 && k >= 128 && MAX(aPacked, bPacked) <= (4u << 20)) {
        dispatch_once(&initPad, ^{
            id<MTLFunction> fn = [m2_prefill_library() newFunctionWithName:@"dense_pack"];
            if (fn) pad = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
        });
        if (pad) {
            aa = recorder_prefill_scratch(rec, M2PadA, aPacked * sizeof(float));
            bb = recorder_prefill_scratch(rec, M2PadB, bPacked * sizeof(float));
        }
    }
    uint16_t layout = 0;
    if (aa && bb) layout = 3;
    else if (packed) layout = m % rows[tile] == 0 && n % cols[tile] == 0 ? 2 : 1;
    unsigned parts = 1, limit = MIN(m, n) >= 256 ? 1 : (packed ? 4 : 8);
    while (parts < limit && (size_t)bands * blocks * parts < 512 && (unsigned)k >= parts * 128) parts *= 2;

    unsigned slot = __builtin_ctz(parts);
    NSUInteger shared = parts > 1 ? parts * rows[tile] * cols[tile] * sizeof(float) : 16;
    if (shared > gDevice.maxThreadgroupMemoryLength) return NO;
    static dispatch_once_t init[5][4][2][4];
    static id<MTLComputePipelineState> pipelines[5][4][2][4];
    dispatch_once(&init[tile][layout][accumulate][slot], ^{
        MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
        [values setConstantValue:&tile type:MTLDataTypeUShort atIndex:6];
        [values setConstantValue:&layout type:MTLDataTypeUShort atIndex:7];
        [values setConstantValue:&accumulate type:MTLDataTypeBool atIndex:8];
        uint16_t partitions = parts;
        [values setConstantValue:&partitions type:MTLDataTypeUShort atIndex:9];
        id<MTLFunction> fn = [m2_prefill_library() newFunctionWithName:@"dense_matmul" constantValues:values error:NULL];
        if (fn) pipelines[tile][layout][accumulate][slot] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    id<MTLComputePipelineState> pipe = pipelines[tile][layout][accumulate][slot];
    if (pipe.threadExecutionWidth != 32 || pipe.maxTotalThreadsPerThreadgroup < MAX(64u, parts * 32)) return NO;
    struct { uint32_t m, k, n, bStride; } shape = {m, k, n, bStride};
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"matmul.f32");
    if (layout == 3) {
        struct { uint32_t m, k, n, stride, rows, inner, cols; } sizes = {
            m, k, n, bStride, paddedRows, paddedInner, paddedCols
        };
        [enc setComputePipelineState:pad];
        [enc setBuffer:a offset:aOff atIndex:0];
        [enc setBuffer:b offset:bOff atIndex:1];
        [enc setBuffer:aa offset:0 atIndex:2];
        [enc setBuffer:bb offset:0 atIndex:3];
        [enc setBytes:&sizes length:sizeof(sizes) atIndex:4];
        [enc dispatchThreads:MTLSizeMake((aPacked + bPacked) / 4, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)256, pad.maxTotalThreadsPerThreadgroup), 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        a = aa; b = bb; aOff = 0; bOff = 0;
        shape.k = paddedInner; shape.bStride = paddedCols;
    }
    [enc setComputePipelineState:pipe];
    [enc setBuffer:a offset:aOff atIndex:0];
    [enc setBuffer:b offset:bOff atIndex:1];
    [enc setBuffer:out offset:outOff atIndex:2];
    [enc setThreadgroupMemoryLength:shared atIndex:0];
    [enc setBytes:&shape length:sizeof(shape) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(parts > 1 ? bands : (bands + 1) / 2, blocks, 1)
        threadsPerThreadgroup:MTLSizeMake(parts > 1 ? 32 * parts : 64, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    recorder_end_active_compute_encoder(rec);
    return YES;
}

struct PagedFlashKV {
    __unsafe_unretained id<MTLBuffer> addresses, table;
    const uintptr_t *slabs;
    int slabCount;
    NSUInteger tableOffset;
};

static BOOL encode_m2_flash_mm_variant(void *rec, void *qh, void *kh, void *vh, void *oh,
                                       int sq, int sk, int heads, int kvHeads, int causal, float scale,
                                       bool ordered, bool halfKV, int dk, uint32_t quantizedValues, uint16_t cachedGroup, NSUInteger qOffset, NSUInteger kvOffset, NSUInteger outOffset,
                                       int queryStride, const struct PagedFlashKV *paged) {
    int config = compact_kv_config(dk);
    if (!m2PrefillSource || sq < 32 || sk < sq || config < 0 || (ordered && dk != 64)) return NO;
    bool large = sq >= 64;
    unsigned tile = large ? 64 : 32;
    unsigned keyTile = dk == 64 && !ordered ? tile : 32;
    if (dk == 256) keyTile = 16;
    if (cachedGroup) keyTile = 64;
    unsigned reuse = MAX(1, cachedGroup), rowsPerHead = tile / reuse;
    bool aligned = sq % rowsPerHead == 0 && sk % keyTile == 0;
    unsigned blocks = ((unsigned)sq + rowsPerHead - 1) / rowsPerHead;
    size_t groups = (size_t)(heads / reuse) * blocks, rows = (size_t)heads * sq;
    unsigned parts = 1;
    // A long prefix with few query/head tiles leaves key blocks on the
    // critical path. Split those blocks when a second dispatch pays off.
    if (dk == 64 && !ordered && sk >= 1536 && sk - sq >= 1024 && groups < 512) {
        parts = (unsigned)MIN((size_t)8, (512 + groups - 1) / groups);
        if (rows > (16u << 20) / (parts * 66 * sizeof(float))) parts = 1;
    }

    if (cachedGroup && sk - sq >= 4096 && groups < 640) {
        size_t limit = m2FlashPartialsLimit / ((dk + 2) * sizeof(float)) / rows;
        size_t target = MAX((size_t)2, MIN((size_t)5, (640 + groups - 1) / groups));
        parts = (unsigned)MAX((size_t)1, MIN(limit, target));
    }

    bool q8KV = quantizedValues != 0;
    unsigned cacheKind = paged ? 3 : (q8KV ? 2 : (unsigned)halfKV);
    unsigned groupConfig = cachedGroup ? 1 + __builtin_ctz(cachedGroup) : 0;
    static dispatch_once_t init[2][2][2][4][4][4], mergeInit[4];
    static id<MTLComputePipelineState> pipelines[2][2][2][4][4][4], merges[4];
    dispatch_once(&init[large][aligned][ordered][cacheKind][config][groupConfig], ^{
        MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
        [constants setConstantValue:&halfKV type:MTLDataTypeBool atIndex:2];
        [constants setConstantValue:&large type:MTLDataTypeBool atIndex:3];
        [constants setConstantValue:&aligned type:MTLDataTypeBool atIndex:4];
        [constants setConstantValue:&ordered type:MTLDataTypeBool atIndex:5];
        uint16_t width = dk;
        [constants setConstantValue:&width type:MTLDataTypeUShort atIndex:11];
        [constants setConstantValue:&q8KV type:MTLDataTypeBool atIndex:13];
        [constants setConstantValue:&cachedGroup type:MTLDataTypeUShort atIndex:18];
        NSString *name = paged ? @"m2_flash_paged_attention" : @"m2_flash_attention";
        id<MTLFunction> fn = [m2_prefill_library() newFunctionWithName:name
                                                       constantValues:constants error:NULL];
        if (fn) pipelines[large][aligned][ordered][cacheKind][config][groupConfig] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    id<MTLComputePipelineState> pipe = pipelines[large][aligned][ordered][cacheKind][config][groupConfig];
    NSUInteger scratch = dk * (cachedGroup ? keyTile * sizeof(uint16_t) : (keyTile + 4) * sizeof(float));
    if (pipe.threadExecutionWidth != 32 || pipe.maxTotalThreadsPerThreadgroup < tile * 4 ||
        scratch > gDevice.maxThreadgroupMemoryLength) return NO;
    id<MTLBuffer> dst = (__bridge id<MTLBuffer>)oh, tmp = dst;
    id<MTLComputePipelineState> merge = nil;
    if (parts > 1) {
        dispatch_once(&mergeInit[config], ^{
            uint16_t width = dk;
            MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
            [constants setConstantValue:&width type:MTLDataTypeUShort atIndex:11];
            id<MTLFunction> fn = [m2_prefill_library() newFunctionWithName:@"m2_flash_merge" constantValues:constants error:NULL];
            if (fn) merges[config] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
        });
        merge = merges[config];
        if (merge.threadExecutionWidth == 32)
            tmp = recorder_prefill_scratch(rec, M2FlashPartials, rows * parts * (dk + 2) * sizeof(float));
        if (merge.threadExecutionWidth != 32 || !tmp) {
            parts = 1;
            tmp = dst;
        }
    }

    struct { uint32_t queries, keys, heads, kvHeads, parts; int32_t causal; float scale; uint32_t quantizedValues, queryStride; }
        shape = {sq, sk, heads, kvHeads, parts, causal, scale, quantizedValues, queryStride};
    if (parts > 1) recorder_memory_barrier(rec);
    NSString *label = paged ? @"mha.paged.f16.flash_mm" : cachedGroup ? @"mha.f16kv.cached_wide" : q8KV ? @"mha.q8kv.flash_mm" : (halfKV ? @"mha.f16kv.flash_mm" :
        (dk == 128 ? @"mha.flash_mm128" : @"mha.flash_mm"));
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, label);
    [enc setComputePipelineState:pipe];
    [enc setBuffer:(__bridge id<MTLBuffer>)qh offset:qOffset atIndex:0];
    if (paged) {
        for (int i = 0; i < paged->slabCount*2; i++)
            [enc useResource:(__bridge id<MTLBuffer>)((void *)paged->slabs[i]) usage:MTLResourceUsageRead];
        [enc setBuffer:paged->addresses offset:0 atIndex:1];
        [enc setBuffer:paged->table offset:paged->tableOffset atIndex:2];
    } else {
        [enc setBuffer:(__bridge id<MTLBuffer>)kh offset:kvOffset atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)vh offset:kvOffset atIndex:2];
    }
    [enc setBuffer:tmp offset:(parts == 1 ? outOffset : 0) atIndex:3];
    [enc setBytes:&shape length:sizeof(shape) atIndex:4];
    [enc setThreadgroupMemoryLength:scratch atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(heads / reuse, blocks, parts)
        threadsPerThreadgroup:MTLSizeMake(tile * 4, 1, 1)];
    if (parts > 1) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:merge];
        [enc setBuffer:tmp offset:0 atIndex:0];
        [enc setBuffer:dst offset:outOffset atIndex:1];
        [enc setBytes:&shape length:sizeof(shape) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(heads, sq, 1) threadsPerThreadgroup:MTLSizeMake(dk / 4, 1, 1)];
    }
    recorder_end_compute_encoder(rec, enc);
    return YES;
}

static BOOL encode_m2_flash_mm(void *rec, void *qh, void *kh, void *vh, void *oh,
                               int sq, int sk, int heads, int kvHeads, int causal, float scale,
                               bool ordered, bool halfKV, int dk, uint32_t quantizedValues, NSUInteger qOffset, NSUInteger kvOffset, NSUInteger outOffset) {
    if (halfKV && causal && (dk == 128 || dk == 256) && sq >= 64 && sk - sq >= 256) {
        int group = heads / kvHeads;
        uint16_t reuse = group % 4 == 0 ? 4 : group % 2 == 0 ? 2 : 1;
        if (encode_m2_flash_mm_variant(rec, qh, kh, vh, oh, sq, sk, heads, kvHeads, causal,
                                       scale, ordered, halfKV, dk, quantizedValues, reuse, qOffset, kvOffset, outOffset, heads*dk, NULL)) return YES;
    }
    return encode_m2_flash_mm_variant(rec, qh, kh, vh, oh, sq, sk, heads, kvHeads, causal,
                                      scale, ordered, halfKV, dk, quantizedValues, 0, qOffset, kvOffset, outOffset, heads*dk, NULL);
}

// Segment boundaries are eight-row aligned so every SIMD group reads one weight format.
struct MixedPrefill {
    __unsafe_unretained id<MTLBuffer> k, v;
    uint32_t segments[3]; // first end, second end, Q6_K bitmask
};

static id<MTLComputePipelineState> short_prefill_pack(void) {
    static dispatch_once_t init;
    static id<MTLComputePipelineState> pack;
    dispatch_once(&init, ^{
        id<MTLFunction> fn = [m2_prefill_library() newFunctionWithName:@"pack_prefill"];
        if (fn) pack = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    return pack.maxTotalThreadsPerThreadgroup >= 128 ? pack : nil;
}

static id<MTLComputePipelineState> short_prefill_project(uint16_t tiles, bool q6, bool grouped, bool ragged) {
    static dispatch_once_t init[3][4][2];
    static id<MTLComputePipelineState> project[3][4][2];
    int kind = grouped ? 2 : q6;
    dispatch_once(&init[kind][tiles - 1][ragged], ^{
        MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
        [values setConstantValue:&tiles type:MTLDataTypeUShort atIndex:0];
        if (!grouped) {
            [values setConstantValue:&q6 type:MTLDataTypeBool atIndex:1];
            [values setConstantValue:&ragged type:MTLDataTypeBool atIndex:14];
        }
        id<MTLFunction> fn = [m2_prefill_library() newFunctionWithName:(grouped ? @"mixed_prefill" : @"quant_prefill")
                                           constantValues:values error:NULL];
        if (fn) project[kind][tiles - 1][ragged] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    id<MTLComputePipelineState> pipe = project[kind][tiles - 1][ragged];
    return pipe.threadExecutionWidth == 32 && pipe.maxTotalThreadsPerThreadgroup >= 64 ? pipe : nil;
}

int mtl_prepare_short_mixed_qkv(void) {
    if (!m2PrefillSource || ![gDevice.name hasPrefix:@"Apple M2"] || !short_prefill_pack()) return 0;
    for (uint16_t tiles = 1; tiles <= 3; tiles++) {
        if (!short_prefill_project(tiles, false, true, false)) return 0;
    }
    return 1;
}

static BOOL encode_short_prefill_at(void *rec, id<MTLBuffer> x, NSUInteger xOffset, id<MTLBuffer> weight, NSUInteger offset,
                                    id<MTLBuffer> out, NSUInteger outOffset, int m, int k, int n, int qt,
                                    const struct MixedPrefill *mixed);

static BOOL encode_short_prefill(void *rec, id<MTLBuffer> x, id<MTLBuffer> weight, NSUInteger offset,
                                 id<MTLBuffer> out, int m, int k, int n, int qt, const struct MixedPrefill *mixed) {
    return encode_short_prefill_at(rec, x, 0, weight, offset, out, 0, m, k, n, qt, mixed);
}

static BOOL encode_short_prefill_at(void *rec, id<MTLBuffer> x, NSUInteger xOffset, id<MTLBuffer> weight, NSUInteger offset,
                                    id<MTLBuffer> out, NSUInteger outOffset, int m, int k, int n, int qt,
                                    const struct MixedPrefill *mixed) {
    // The final activation tile is zero-padded when the batch has fewer than eight rows.
    bool ragged = n % 8 != 0;
    if (!m2PrefillSource || m < 2 || m > 32 || (mixed && ragged)) return NO;
    id<MTLComputePipelineState> pack = short_prefill_pack();
    if (!pack) return NO;
    uint16_t tiles = (m + 7) / 8;
    bool q6 = qt == 14;
    bool grouped = mixed != NULL;
    id<MTLComputePipelineState> pipeline = short_prefill_project(tiles, q6, grouped, ragged);
    if (!pipeline) return NO;

    // Reuse storage within a command buffer. Independent recorders can encode
    // concurrently and a pending command keeps its own activation storage alive.
    size_t bytes = (size_t)tiles * 8 * k * sizeof(uint16_t);
    id<MTLBuffer> packed = recorder_prefill_scratch(rec, M2PackedProjection, bytes);
    if (!packed) return NO;

    uint32_t shape[] = {(uint32_t)m, (uint32_t)k, (uint32_t)n};
    recorder_memory_barrier(rec); // a previous projection can still be reading packed
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"qmatmul.short.pack");
    [enc setComputePipelineState:pack];
    [enc setBuffer:x offset:xOffset atIndex:0];
    [enc setBuffer:packed offset:0 atIndex:1];
    [enc setBytes:shape length:sizeof(shape) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(bytes / (2 * sizeof(uint16_t)), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    recorder_end_compute_encoder(rec, enc);

    recorder_memory_barrier(rec);
    NSString *label = q6 ? @"qmatmul.short.q6_k" : @"qmatmul.short.q4_k";
    enc = recorder_compute_encoder(rec, grouped ? @"qmatmul.short.qkv" : label);
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:packed offset:0 atIndex:0];
    [enc setBuffer:weight offset:offset atIndex:1];
    [enc setBuffer:out offset:outOffset atIndex:2];
    [enc setBytes:shape length:sizeof(shape) atIndex:3];
    if (mixed) {
        [enc setBuffer:mixed->k offset:0 atIndex:4];
        [enc setBuffer:mixed->v offset:0 atIndex:5];
        [enc setBytes:mixed->segments length:sizeof(mixed->segments) atIndex:6];
    }
    [enc dispatchThreadgroups:MTLSizeMake(((size_t)n + 15) / 16, !mixed && tiles == 4 ? 2 : 1, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return YES;
}

static id<MTLComputePipelineState> q4_short_batch_pipeline(int m, int k, int n) {
    if (n < 1024 || (m != 2 && !(m == 3 && (size_t)k * n >= (8u << 20))) ||
        ![gDevice.name isEqualToString:@"Apple M2 Pro"]) return nil;
    static dispatch_once_t init[2];
    static id<MTLComputePipelineState> pipelines[2];
    unsigned index = m - 2;
    dispatch_once(&init[index], ^{
        uint16_t rows = m;
        MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
        [values setConstantValue:&rows type:MTLDataTypeUShort atIndex:17];
        id<MTLFunction> fn = [m2_prefill_library() newFunctionWithName:@"q4_0_projection_batch" constantValues:values error:NULL];
        if (fn) pipelines[index] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    id<MTLComputePipelineState> pipeline = pipelines[index];
    return pipeline.threadExecutionWidth == 32 && pipeline.maxTotalThreadsPerThreadgroup >= 64 ? pipeline : nil;
}

static bool encode_short_quant_matrix(void *rec, id<MTLCommandBuffer> cmd, id<MTLBuffer> x, id<MTLBuffer> weights,
    NSUInteger weightOffset, id<MTLBuffer> out, int m, int k, int n, int qt) {
    enum { legacyQ4MatrixBase = 18, legacyQ4MatrixTiles = 16 };
    bool legacyQ4 = qt == 2;
    bool q4 = qt == 12;
    bool q5 = qt == 13;
    bool q6 = qt == 14;
    if (q4 || q5 || q6) {
        if (![gDevice.name isEqualToString:@"Apple M2 Pro"] || m < 2 || m > (q5 ? 64 : 8))
            return false;
        // The small expert down projection benefits with two inputs.
        // Three rows amortize packing for wide output and FFN projections.
        if (q4 && !(k == 512 && n >= 2048) &&
            !(m >= 3 && ((k >= 2048 && n >= 4096) || (k >= 5632 && n >= 2048))) &&
            !(m >= 4 && k >= 2048 && n >= 1024))
            return false;
        if (q5 && n < 256) return false;
        if (q6) {
            // At M=2 only the vocabulary projection amortizes packing.
            int minRows = 4;
            if (k == 2048 && n >= 131072) minRows = 2;
            else if ((k == 768 && n >= 2048) || (k >= 2048 && n >= 4096) || (k >= 5632 && n >= 2048)) minRows = 3;
            else if (!(k == 512 && n >= 2048) && !(k >= 2048 && n >= 1024)) return false;
            if (m < minRows) return false;
        }
    } else if (legacyQ4) {
        if (![gDevice.name isEqualToString:@"Apple M2 Pro"] || m < 3 || m > 8 * legacyQ4MatrixTiles ||
            n < (m < 8 ? 1024 : 256) || (m == 3 && k < 1024)) return false;
        // The expanded-weight cache pays off above 120 rows on M2 Pro.
        if (m > 120 && wcache_limit() != 0) return false;
    } else {
        if (!gQMatMulQ8RowsLibrary || m < 3 || m > 64 || k < 1024 || n < 2048)
            return false;
        size_t minElements = m == 3 ? 16u << 20 : (k >= 2048 ? 4u << 20 : 8u << 20);
        if ((m == 3 && k < 2048) || (size_t)k * n < minElements)
            return false;
    }

    uint16_t tiles = (m + 7) / 8;
    bool half = legacyQ4 ? m >= 8 : q5 ? tiles > 1 : tiles > 2;
    if (half && (!rec || !dense_quant_prefill_eligible(m, k, n, qt))) return false;
    unsigned kind = q4 ? 8 : q6 ? 9 : (q5 ? 10 : 0) + tiles - 1;
    if (legacyQ4) kind = legacyQ4MatrixBase + (half ? tiles : 0);
    static dispatch_once_t packInit, projectInit[legacyQ4MatrixBase + legacyQ4MatrixTiles + 1];
    static id<MTLComputePipelineState> pack, projects[legacyQ4MatrixBase + legacyQ4MatrixTiles + 1];
    dispatch_once(&packInit, ^{
        id<MTLFunction> fn = [m2_prefill_library() newFunctionWithName:@"pack_quant_projection"];
        if (fn) pack = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    dispatch_once(&projectInit[kind], ^{
        id<MTLLibrary> lib = m2_prefill_library();
        id<MTLFunction> fn;
        if (q4 || q5 || q6) {
            uint16_t quant = qt;
            MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
            [values setConstantValue:&quant type:MTLDataTypeUShort atIndex:15];
            [values setConstantValue:&tiles type:MTLDataTypeUShort atIndex:0];
            fn = [lib newFunctionWithName:(half ? @"qk_projection_half_matrix" : @"qk_projection_matrix") constantValues:values error:NULL];
        } else {
            MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
            [values setConstantValue:&tiles type:MTLDataTypeUShort atIndex:0];
            [values setConstantValue:&legacyQ4 type:MTLDataTypeBool atIndex:16];
            fn = [lib newFunctionWithName:(half ? @"legacy_projection_half_matrix" : @"legacy_projection_matrix") constantValues:values error:NULL];
        }
        if (fn) projects[kind] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    id<MTLComputePipelineState> project = projects[kind];
    id<MTLComputePipelineState> packer = half ? short_prefill_pack() : pack;
    if (packer.maxTotalThreadsPerThreadgroup < 128 || project.threadExecutionWidth != 32 ||
        project.maxTotalThreadsPerThreadgroup < 64) return false;

    size_t bytes = (size_t)tiles * 8 * k * (half ? sizeof(uint16_t) : sizeof(float));
    id<MTLBuffer> packed = rec ? recorder_prefill_scratch(rec, M2PackedProjection, bytes) : pool_buf(bytes);
    if (!packed) return false;

    uint32_t shape[3] = {m, k, n};
    if (rec) recorder_memory_barrier(rec);
    id<MTLComputeCommandEncoder> enc = rec ? recorder_compute_encoder(rec, q6 ? @"qmatmul.q6_k.matrix.pack" : q4 ? @"qmatmul.q4_k.matrix.pack" : q5 ? @"qmatmul.q5_k.matrix.pack" : legacyQ4 ? @"qmatmul.q4_0.matrix.pack" : @"qmatmul.q8_0.matrix.pack")
                                           : [cmd computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:packer];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:packed offset:0 atIndex:1];
    [enc setBytes:shape length:sizeof(shape) atIndex:2];
    [enc dispatchThreads:MTLSizeMake((size_t)4 * k * (half ? tiles : 1), half ? 1 : tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    if (rec) {
        recorder_end_compute_encoder(rec, enc);
        recorder_memory_barrier(rec);
    } else {
        [enc endEncoding];
    }

    enc = rec ? recorder_compute_encoder(rec, q6 ? @"qmatmul.q6_k.matrix" : q4 ? @"qmatmul.q4_k.matrix" : q5 ? @"qmatmul.q5_k.matrix" : legacyQ4 ? @"qmatmul.q4_0.matrix" : @"qmatmul.q8_0.matrix") : [cmd computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:project];
    [enc setBuffer:packed offset:0 atIndex:0];
    [enc setBuffer:weights offset:weightOffset atIndex:1];
    [enc setBuffer:out offset:0 atIndex:2];
    [enc setBytes:shape length:sizeof(shape) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n + 15) / 16, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    if (rec) recorder_end_compute_encoder(rec, enc);
    else [enc endEncoding];
    return true;
}

// mtl_recorder_matmul_f16 encodes C = A*B with all three matrices f16. MPSMatrixMultiplication
// requires a single data type across the operands, so the activations are converted in and the
// result converted out by the caller.
static void recorder_matmul_f16_columns(void* rec, id<MTLBuffer> aBuf, id<MTLBuffer> bBuf,
                               id<MTLBuffer> cBuf, int M, int K, int N, int columns) {
    recorder_end_active_compute_encoder(rec);
    id<MTLCommandBuffer> cmd = recorder_command_buffer(rec);
    size_t es = sizeof(uint16_t);
    MPSMatrixDescriptor* aDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:K rowBytes:(size_t)K*es dataType:MPSDataTypeFloat16];
    MPSMatrixDescriptor* bDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:K columns:N rowBytes:(size_t)N*es dataType:MPSDataTypeFloat16];
    MPSMatrixDescriptor* cDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:(size_t)N*es dataType:MPSDataTypeFloat16];
    MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:aBuf descriptor:aDesc];
    MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:bBuf descriptor:bDesc];
    MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:cBuf descriptor:cDesc];
    MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
        initWithDevice:gDevice transposeLeft:NO transposeRight:NO
        resultRows:M resultColumns:columns interiorColumns:K alpha:1.0 beta:0.0];
    for (int first = 0; first < N; first += columns) {
        MTLOrigin origin = MTLOriginMake(0, first, 0);
        mm.rightMatrixOrigin = origin;
        mm.resultMatrixOrigin = origin;
        [mm encodeToCommandBuffer:cmd leftMatrix:mA rightMatrix:mB resultMatrix:mC];
        recorder_note_mps_omission(rec);
    }
}


static void recorder_matmul_f16(void *rec, id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> c,
                                int m, int k, int n) {
    recorder_matmul_f16_columns(rec, a, b, c, m, k, n, n);
}

static bool encode_expanded_quant_f16(void *rec, id<MTLBuffer> x, id<MTLBuffer> weights, NSUInteger offset,
    id<MTLBuffer> out, int m, int k, int n, int qt, bool cacheWeights) {
    bool rowMajor = quant_expand_row_major(qt);
    if (m > INT_MAX / MAX(k, n) || (rowMajor ? !dense_prefill_eligible(m, k, n, 1) : ensure_q4k_f16() != 0)) return false;
    int iq = iq_grid_format(qt);
    id<MTLBuffer> codebook = iq >= 0 ? iq_grid_prefill_buffer(qt, iq) : nil;
    if (iq >= 0 && !codebook) return false;
    id<MTLComputePipelineState> expand = codebook ? iq_grid_expand_pipeline(qt, iq) : quant_expand_f16_pipeline(qt);
    if (!expand || expand.maxTotalThreadsPerThreadgroup < 32) return false;
    id<MTLBuffer> packedX, packedOut;
    if (!rowMajor) {
        packedX = recorder_prefill_scratch(rec, M2ExpandInput, (size_t)m * k * sizeof(uint16_t));
        packedOut = recorder_prefill_scratch(rec, M2ExpandOutput, (size_t)m * n * sizeof(uint16_t));
        if (!packedX || !packedOut) return false;
    }

    size_t weightBytes = (size_t)k * n * sizeof(uint16_t);
    int needsFill = 1;
    id<MTLCommandBuffer> cmd = recorder_command_buffer(rec);
    GOAIWeightExpansion *entry = cacheWeights ? wcache_lookup(cmd, weights, weightBytes, offset, rowMajor, &needsFill) : nil;
    id<MTLBuffer> dense = entry.buffer;
    if (!dense) dense = recorder_prefill_scratch(rec, M2ExpandWeight, weightBytes);
    if (!dense) return false;

    recorder_memory_barrier(rec);
    if (needsFill) {
        NSString *label = codebook ? @"dequant.iq.grid.f16" : qt == 2 ? @"dequant.q4_0.f16" : qt == 3 ? @"dequant.q4_1.f16" :
            qt == 6 ? @"dequant.q5_0.f16" : qt == 7 ? @"dequant.q5_1.f16" : qt == 8 ? @"dequant.q8_0.f16" :
            qt == 10 ? @"dequant.q2_k.f16" : qt == 11 ? @"dequant.q3_k.f16" : qt == 13 ? @"dequant.q5_k.f16" :
            qt == 14 ? @"dequant.q6_k.f16" : qt == 20 ? @"dequant.iq4_nl.f16" : qt == 23 ? @"dequant.iq4_xs.f16" : @"dequant.q4_k.f16";
        recorder_dequant_f16_weight(rec, expand, weights, offset, dense, k, n, n, 0, rowMajor, codebook, label);
        if (entry) wcache_recorded_fill(cmd, entry);
    }
    if (rowMajor)
        return recorder_dense_prefill(rec, (__bridge void*)x, (__bridge void*)dense, 0,
            (__bridge void*)out, m, k, n, 1);
    recorder_encode_cvt(rec, gCvtF32ToH, x, packedX, m * k, @"convert.f32_to_f16");
    recorder_matmul_f16(rec, packedX, dense, packedOut, m, k, n);
    recorder_encode_cvt(rec, gCvtHToF32, packedOut, out, m * n, @"convert.f16_to_f32");
    return true;
}

static bool encode_mixed_qkv_decode(void *rec, id<MTLBuffer> x, id<MTLBuffer> w0, id<MTLBuffer> w1, id<MTLBuffer> w2,
                                    id<MTLBuffer> out, int k, int n0, int n1, int n2, int qt0, int qt1, int qt2);

int mtl_recorder_qmatmul_mixed3(void* rec, void* xh,
                                void* w0h, int n0, int qt0,
                                void* w1h, int n1, int qt1,
                                void* w2h, int n2, int qt2,
                                void* expandedh, void* oh, int M, int K, int needsFill, int allowDirect, int barrierBefore) {
    if (rec == NULL || xh == NULL || w0h == NULL || w1h == NULL || w2h == NULL ||
        expandedh == NULL || oh == NULL) return -2;
    if (M < 1 || K <= 0 || K % 256 != 0 || n0 <= 0 || n1 <= 0 || n2 <= 0) return -3;
    if ((qt0 != 12 && qt0 != 14) || (qt1 != 12 && qt1 != 14) ||
        (qt2 != 12 && qt2 != 14)) return -7;

    int N = n0 + n1 + n2;
    id<MTLBuffer> xb = (__bridge id<MTLBuffer>)xh;
    id<MTLBuffer> w0 = (__bridge id<MTLBuffer>)w0h;
    id<MTLBuffer> w1 = (__bridge id<MTLBuffer>)w1h;
    id<MTLBuffer> w2 = (__bridge id<MTLBuffer>)w2h;
    id<MTLBuffer> expanded = (__bridge id<MTLBuffer>)expandedh;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)oh;
    if (xb.length < (size_t)M*(size_t)K*sizeof(float) ||
        expanded.length < (size_t)K*(size_t)N*sizeof(uint16_t) ||
        ob.length < (size_t)M*(size_t)N*sizeof(float)) return -4;

    if (barrierBefore) recorder_memory_barrier(rec);
    if (M == 1) {
        return encode_mixed_qkv_decode(rec, xb, w0, w1, w2, ob, K, n0, n1, n2, qt0, qt1, qt2) ? 0 : -7;
    }

    if (allowDirect && M <= 32 && N >= 512 && n0 % 8 == 0 && n1 % 8 == 0 && n2 % 8 == 0) {
        uint32_t mask = (qt0 == 14) | ((qt1 == 14) << 1) | ((qt2 == 14) << 2);
        struct MixedPrefill mixed = {w1, w2, {n0, n0 + n1, mask}};
        if (encode_short_prefill(rec, xb, w0, 0, ob, M, K, N, qt0, &mixed)) return 0;
    }

    if (M < 24) return -7;
    if (ensure_q4k_f16() != 0) return -6;
    if (needsFill) {
        int rc = recorder_dequant_f16_segment(rec, w0, expanded, K, n0, N, 0, qt0,
            qt0 == 14 ? @"dequant.qkv_mixed.q6_k.f16" : @"dequant.qkv_mixed.q4_k.f16");
        if (rc != 0) return rc;
        rc = recorder_dequant_f16_segment(rec, w1, expanded, K, n1, N, n0, qt1,
            qt1 == 14 ? @"dequant.qkv_mixed.q6_k.f16" : @"dequant.qkv_mixed.q4_k.f16");
        if (rc != 0) return rc;
        rc = recorder_dequant_f16_segment(rec, w2, expanded, K, n2, N, n0+n1, qt2,
            qt2 == 14 ? @"dequant.qkv_mixed.q6_k.f16" : @"dequant.qkv_mixed.q4_k.f16");
        if (rc != 0) return rc;
    } else {
        os_unfair_lock_lock(&gWCacheLock);
        gWCacheHits++;
        os_unfair_lock_unlock(&gWCacheLock);
    }

    id<MTLBuffer> xS = f16_scratch(&gF16X, &gF16XLen,
                                    (size_t)M*(size_t)K*sizeof(uint16_t));
    id<MTLBuffer> oS = f16_scratch(&gF16O, &gF16OLen,
                                    (size_t)M*(size_t)N*sizeof(uint16_t));
    if (xS == nil || oS == nil) return -5;
    recorder_encode_cvt(rec, gCvtF32ToH, xb, xS, M*K, @"qmatmul.qkv_mixed.f32_to_f16");
    recorder_matmul_f16(rec, xS, expanded, oS, M, K, N);
    recorder_encode_cvt(rec, gCvtHToF32, oS, ob, M*N, @"qmatmul.qkv_mixed.f16_to_f32");
    return 0;
}

static int gF16MinN = 128;
void mtl_set_f16_min_n(int n) { gF16MinN = n < 1 ? 1 : n; }
static int gDQGemmF16Enabled = 1;
// 64, not 128, and chosen end-to-end rather than from the leaf benchmark. The leaf shows 1.39x at
// M=64, 1.22x at M=32 and still 1.09x at M=128 — but that 1.09x does not survive into whole-model
// prefill: n=128 measured 1.023x then 0.999x, and n=96 measured 1.003x then 0.985x. Only n=64 wins
// repeatably (1.180x, 1.175x). Widening this to chase the leaf number buys nothing and risks a
// regression on prompts that are already fine.
static int gDQGemmF16MaxM = 64;
void mtl_set_q4k_dq_gemm_f16(int on) { gDQGemmF16Enabled = on ? 1 : 0; }
void mtl_set_q4k_dq_gemm_f16_max_m(int m) { gDQGemmF16MaxM = m; }

static bool dense_quant_prefill_eligible(int m, int k, int n, int qt) {
    if (quant_expand_row_major(qt))
        return gDQGemmF16Enabled && (size_t)k * n >= (1u << 16) && dense_prefill_eligible(m, k, n, 1);
    bool prompt = qt == 8 ? m >= 16 : (qt == 2 || qt == 6 || qt == 7 || qt == 13) && m >= 8;
    return prompt && (size_t)k * n >= (1u << 16) && gDQGemmF16Enabled;
}

// q4k_dq_gemm_f16_eligible: Q4_K only (Q6_K keeps the f32 expansion), and only while the GEMM is
// bandwidth-bound. Above gDQGemmF16MaxM the f32 path is faster, so this must NOT widen.
static int q4k_dq_gemm_f16_eligible(int M, int K, int N, int qt, size_t cacheLimit) {
    if (!gDQGemmF16Enabled) return 0;
    // Q6_K joins only when the cache is on. Q6_K is 16.9% of TinyLlama's weights but 16.5 of the
    // 22.9 ms of remaining fixed cost — its dequant runs ~3.6x slower per element than Q4_K's — so
    // what pays is removing the per-pass expansion, not making it f16.
    if (qt != 12 && !(qt == 14 && cacheLimit > 0)) return 0;
    // The M cap exists because f16 only pays for itself while the GEMM is bandwidth-bound. With the
    // expansion cache on, the trade changes completely: the expansion is gone in this path and paid
    // every pass in the f32 one, so the ~3% the f16 GEMM costs at large M is worth taking to save
    // 37 ms/pass. Cap applies only when the cache is off.
    // M >= 24 ONLY WHEN THE EXPANSION IS PAID PER PASS. This crossover was measured against the
    // COOPERATIVE kernel as the fallback (M=16 0.90x, M=24 1.34x, M=32 1.81x), and that fallback
    // no longer exists below M=24: the cooperative kernels are M==1 only, since they dispatch one
    // simdgroup per output row and a batch has nothing for the extra rows to do. So M in [2,23]
    // stopped landing on a 0.90x alternative and started landing on the SCALAR quantized kernel,
    // which re-reads the whole weight per output row. Measured on TinyLlama-1.1B Q4_K_M prefill,
    // the cliff sits exactly on this line: n=23 took 257.0 ms and n=24 took 47.1 ms, 5.45x for one
    // more token, and inside the hole the cost still GREW with the batch (n=2 72.7 ms, n=8 106.2,
    // n=16 184.3, n=23 257.0).
    //
    // With the cache on the expansion is already paid, so there is nothing left for a batch
    // threshold to protect: this path is then strictly better than the scalar kernel at every M.
    // The threshold stays only for the uncached case, where the expansion is charged per pass.
    if (M < (cacheLimit > 0 ? 2 : 24)) return 0;
    // Without the cache, f16 must beat the f32 GEMM on its own and only does so while bandwidth-
    // bound (M<=64). WITH the cache there is no upper cap at all, which took two attempts to get
    // right.
    //
    // An earlier sweep put the cache-mode cap at 512, reading 1.026x/0.980x/1.000x at n=768/1024/
    // 1536 as "inside the noise floor". That sweep ran short prompts first, so the cache was already
    // populated when the long ones ran. Measured on a long-prompt-only workload the cap is much
    // worse than neutral, because it means the f16 path is never taken and THE CACHE NEVER FILLS —
    // every pass re-expands to f32 uncached:
    //
    //	          cap=512 (cache 0.00 GB)   uncapped (cache 1.94 GB)
    //	pp1024      1950.6 / 1870.9           1967.5 / 2021.6   +4.4%
    //	pp1536      1935.1 / 1937.7           2003.5 / 2005.1   +3.5%
    //
    // So above 512 the choice is not "f16 GEMM vs f32 GEMM" (where f32 wins by ~3%) but "cached f16
    // vs uncached f32", and removing a per-pass expansion beats a 3% GEMM edge. Costs no extra
    // memory: those weights are already in the cache for the M<=512 path.
    if (M > (cacheLimit == 0 ? gDQGemmF16MaxM : 1u<<20)) return 0;
    // The narrow projections (k/v at N=256) are worth pulling onto this path only once the batch is
    // deep enough. Below that the cooperative kernel is still better for them, and forcing them
    // through expand-then-GEMM measured 0.982x/0.990x at n=64 against 1.040x-1.045x at n=256 and
    // n=512 — a consistent sign flip across four readings, not noise.
    int minN = (M >= 128) ? gF16MinN : 512;
    if (N < minN || K % 256 != 0) return 0;
    return ensure_q4k_f16() == 0;
}

static bool dense_prefill_eligible(int rows, int k, int n, int type) {
    return rows >= 32 && k > 0 && n > 0 && k % 8 == 0 && n % 8 == 0 && rows <= INT_MAX / MAX(k, n) &&
        (type == 0 || (type == 1 && [gDevice supportsFamily:MTLGPUFamilyApple7]));
}

// Keep both batch sizes in the same half-precision projection family. Cache
// budgets and routing controls can change after the resident weights are built.
int mtl_can_reduce_prefill_rows(int rows, int tile, int k, int n, int qt) {
    if (qt == 0 || qt == 1)
        return dense_prefill_eligible(rows, k, n, qt) && dense_prefill_eligible(tile, k, n, qt);
    if (!m2PrefillSource || n % 8 != 0) return 0;
    if (q4k_dq_gemm_f16_eligible(rows, k, n, qt, wcache_limit()) && q4k_dq_gemm_f16_eligible(tile, k, n, qt, wcache_limit())) return 1;
    // At 128 rows, legacy formats use the same expanded-weight GEMM
    // as the full batch. Uncached Q4_0 still uses its direct matrix kernel.
    return tile == 128 && (qt != 2 || wcache_limit() != 0) &&
        dense_quant_prefill_eligible(rows, k, n, qt) && dense_quant_prefill_eligible(tile, k, n, qt);
}

int mtl_recorder_dequant_qk(void* rec, void* wbuf, size_t weightOffset, void* oh, int K, int N, int qt) {
    if (rec == NULL || wbuf == NULL || oh == NULL) return -2;
    if (ensure_dequant_q4k() != 0) return -6;
    id<MTLBuffer> wb = (__bridge id<MTLBuffer>)wbuf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)oh;
    int P[2] = {K, N};
    NSString* profileLabel = (qt == 14) ? @"dequant.q6_k" : @"dequant.q4_k";
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, profileLabel);
    [enc setComputePipelineState:(qt == 14) ? gDequantQ6K : gDequantQ4K];
    [enc setBuffer:wb offset:weightOffset atIndex:0];
    [enc setBuffer:ob offset:0 atIndex:1];
    [enc setBytes:P length:sizeof(P) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((N+31)/32, K/32, 1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

static NSString *kQ4KMMSource;
void mtl_set_q4k_mm_source(const char *source, size_t length) {
    kQ4KMMSource = [[NSString alloc] initWithBytes:source length:length encoding:NSUTF8StringEncoding];
}

static id<MTLComputePipelineState> gQ4KMM = nil;
static int ensure_q4k_mm(void) {
    if (gQ4KMM != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kQ4KMMSource options:nil error:&err];
    if (lib == nil) { fprintf(stderr, "metal: qmatmul_q4k_mm failed to build: %s\n", err?[[err localizedDescription] UTF8String]:"?"); return -10; }
    id<MTLFunction> fn = [lib newFunctionWithName:@"qmatmul_q4k_mm"];
    if (fn == nil) return -11;
    gQ4KMM = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    return gQ4KMM != nil ? 0 : -12;
}

// The routed variant shares Q4_K scale decoding with the dense kernel.
static id<MTLLibrary> gExpertLibrary;
static id<MTLComputePipelineState> gExpertMM, gExpertReduce;

static id<MTLComputePipelineState> make_expert_projection(uint16_t quant, bool compact) {
    MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
    [values setConstantValue:&quant type:MTLDataTypeUShort atIndex:0];
    [values setConstantValue:&compact type:MTLDataTypeBool atIndex:1];
    id<MTLFunction> fn = [gExpertLibrary newFunctionWithName:@"moe_expert_mm" constantValues:values error:NULL];
    return fn ? [gDevice newComputePipelineStateWithFunction:fn error:NULL] : nil;
}

static bool expert_pipelines(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.preprocessorMacros = @{@"ROUTED": @1};
        gExpertLibrary = [gDevice newLibraryWithSource:kQ4KMMSource options:opts error:NULL];
        if (!gExpertLibrary) return;
        gExpertMM = make_expert_projection(12, false);
        id<MTLFunction> reduce = [gExpertLibrary newFunctionWithName:@"expert_combine"];
        if (reduce) gExpertReduce = [gDevice newComputePipelineStateWithFunction:reduce error:NULL];
    });
    return gExpertMM.threadExecutionWidth == 32 && gExpertMM.maxTotalThreadsPerThreadgroup >= 128 &&
           gExpertReduce.maxTotalThreadsPerThreadgroup >= 256;
}

static id<MTLComputePipelineState> expert_projection_pipeline(int qt, bool compact) {
    unsigned kind;
    switch (qt) {
        case 6: kind = 0; break;
        case 8: kind = 1; break;
        case 12: kind = 2; break;
        case 14: kind = 3; break;
        case 13: kind = 4; break;
        default: return nil;
    }
    if (!expert_pipelines()) return nil;
    if (qt == 12 && !compact) return gExpertMM;
    static dispatch_once_t init[5][2];
    static id<MTLComputePipelineState> pipelines[5][2];
    dispatch_once(&init[kind][compact], ^{
        pipelines[kind][compact] = make_expert_projection((uint16_t)qt, compact);
    });
    id<MTLComputePipelineState> pipe = pipelines[kind][compact];
    return pipe.threadExecutionWidth == 32 && pipe.maxTotalThreadsPerThreadgroup >= 128 ? pipe : nil;
}

int mtl_expert_weights_supported(size_t maxBuffer, size_t workingSet) {
    return ensure_init() == 0 && maxBuffer <= gDevice.maxBufferLength &&
        workingSet <= gDevice.recommendedMaxWorkingSetSize && expert_pipelines();
}

void *mtl_map_weight_pages(void *pages, size_t length) {
    return (__bridge_retained void *)[gDevice newBufferWithBytesNoCopy:pages length:length
        options:MTLResourceStorageModeShared deallocator:nil];
}

void *mtl_expert_weights_new(size_t bytes, size_t maxBuffer, size_t workingSet) {
    if (!mtl_expert_weights_supported(maxBuffer, workingSet)) return NULL;
    return (__bridge_retained void *)[gDevice newBufferWithLength:bytes options:MTLResourceStorageModeShared];
}

void mtl_expert_weights_set(void *handle, size_t offset, const void *bytes, size_t length) {
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)handle;
    memcpy((char *)buf.contents + offset, bytes, length);
}

typedef enum { ExpertDown, ExpertGate, ExpertUp } ExpertPass;

static bool encode_expert_mm(id<MTLCommandBuffer> cmd, id<MTLBuffer> x, id<MTLBuffer> w,
                             NSUInteger off, id<MTLBuffer> out, id<MTLBuffer> ids, id<MTLBuffer> tiles,
                             int tilesCount, int k, int n, ExpertPass pass) {
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) return false;
    int p[] = {k,n,pass};
    [enc setComputePipelineState:gExpertMM];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:w offset:off atIndex:1];
    [enc setBuffer:out offset:0 atIndex:2];
    [enc setBytes:p length:sizeof(p) atIndex:3];
    [enc setBuffer:ids offset:0 atIndex:4];
    [enc setBuffer:tiles offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(n/64,tilesCount,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    [enc endEncoding];
    return true;
}

// A checked-out pair belongs exclusively to this dispatch until the GPU
// completes. Keep at most one pair idle; Metal can reclaim its contents.
static os_unfair_lock expertScratchLock = OS_UNFAIR_LOCK_INIT;
static id<MTLBuffer> spareExpertGate, spareExpertDown;

static id<MTLBuffer> resize_expert_buffer(id<MTLBuffer> buffer, NSUInteger length, NSUInteger slack) {
    if (buffer.length >= length && buffer.length-length <= MIN(length/4, slack)) {
        [buffer setPurgeableState:MTLPurgeableStateNonVolatile];
        return buffer;
    }
    return [gDevice newBufferWithLength:length options:MTLResourceStorageModePrivate];
}

static void take_expert_buffers(id<MTLBuffer> __strong *gate, NSUInteger gateBytes,
                                id<MTLBuffer> __strong *down, NSUInteger downBytes, NSUInteger slack) {
    os_unfair_lock_lock(&expertScratchLock);
    *gate = spareExpertGate;
    *down = spareExpertDown;
    spareExpertGate = nil;
    spareExpertDown = nil;
    os_unfair_lock_unlock(&expertScratchLock);
    *gate = resize_expert_buffer(*gate, gateBytes, slack);
    if (*gate) slack -= (*gate).length - gateBytes;
    *down = resize_expert_buffer(*down, downBytes, slack);
}

static void recycle_expert_buffers(id<MTLBuffer> gate, id<MTLBuffer> down) {
    // Includes the 2,430-token, 256-expert Qwen4 prefill on M2 Pro.
    if (gate.length + down.length > MIN((NSUInteger)256 << 20, gDevice.recommendedMaxWorkingSetSize/16)) return;
    [gate setPurgeableState:MTLPurgeableStateVolatile];
    [down setPurgeableState:MTLPurgeableStateVolatile];
    os_unfair_lock_lock(&expertScratchLock);
    if (!spareExpertGate && !spareExpertDown) {
        spareExpertGate = gate;
        spareExpertDown = down;
    }
    os_unfair_lock_unlock(&expertScratchLock);
}

int mtl_experts_q4k(void *gateW, size_t gateOffset, void *upW, size_t upOffset, void *downW, size_t downOffset, const float *x, const int32_t *tokens, const int32_t *tileInfo,
                    const int32_t *mapping, const float *coeff, float *y, int rows, int tilesCount, int dim, int hidden, int topK, size_t workingSet) {
    @autoreleasepool {
        NSUInteger selected = (NSUInteger)rows*topK;
        NSUInteger xyBytes = (NSUInteger)rows*dim*sizeof(float);
        NSUInteger routeBytes = (NSUInteger)rows*topK*sizeof(int32_t);
        NSUInteger hiddenBytes = selected*hidden*sizeof(float);
        id<MTLBuffer> input = [gDevice newBufferWithBytes:x length:xyBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> ids = [gDevice newBufferWithBytes:tokens length:selected*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> tiles = [gDevice newBufferWithBytes:tileInfo length:(NSUInteger)tilesCount*3*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> map = [gDevice newBufferWithBytes:mapping length:routeBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> scales = [gDevice newBufferWithBytes:coeff length:routeBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> gate, down;
        NSUInteger limit = gDevice.recommendedMaxWorkingSetSize;
        take_expert_buffers(&gate, hiddenBytes, &down, selected*dim*4, limit > workingSet ? limit-workingSet : 0);
        if (!input || !ids || !tiles || !map || !scales || !gate || !down) return 1;
        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (!cmd) return -3;
        if (!encode_expert_mm(cmd,input,(__bridge id<MTLBuffer>)gateW,gateOffset,gate,ids,tiles,tilesCount,dim,hidden,ExpertGate)) return -3;
        if (!encode_expert_mm(cmd,input,(__bridge id<MTLBuffer>)upW,upOffset,gate,ids,tiles,tilesCount,dim,hidden,ExpertUp)) return -3;
        if (!encode_expert_mm(cmd,gate,(__bridge id<MTLBuffer>)downW,downOffset,down,ids,tiles,tilesCount,hidden,dim,ExpertDown)) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return -3;
        uint32_t shape[] = {(uint32_t)dim,(uint32_t)topK};
        [enc setComputePipelineState:gExpertReduce];
        [enc setBuffer:down offset:0 atIndex:0];
        [enc setBuffer:map offset:0 atIndex:1];
        [enc setBuffer:scales offset:0 atIndex:2];
        // The two input projections precede this reduction. Reuse their
        // tracked input buffer for the equally sized token-ordered result.
        [enc setBuffer:input offset:0 atIndex:3];
        [enc setBytes:shape length:sizeof(shape) atIndex:4];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)rows*dim,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        recycle_expert_buffers(gate,down);
        memcpy(y,input.contents,xyBytes);
        return 0;
    }
}

// q4k_mm_eligible: the matrix-unit path pays off only once the batch is deep enough to amortize
// dequantizing a whole 8x256 weight tile. Below that the cooperative kernel wins.
// DISABLED by default — not because the approach fails, but because dequantize-once + dense GEMM
// is better still. Keeping the honest ranking, K=2048 N=5632:
//
//   M= 32  coop  979.7us  matrixUnit  719.5us  dq+gemm  526.3us
//   M= 64  coop 1955.1us  matrixUnit 1198.1us  dq+gemm  743.0us
//   M=256  coop 7807.8us  matrixUnit 4288.4us  dq+gemm 1558.5us
//
// This kernel now BEATS the scalar cooperative path (1.36x-1.82x) after hoisting the per-sub-block
// constants out of the staging loop: 585 -> 1377 GFLOP/s, 2.35x. The earlier reading — that a
// 240:1 scalar-to-matrix instruction ratio closed the approach — was too strong. Twelve of those
// ~15 operations per weight were the base address, d, dmin and the 6-bit scale/min unpack, all
// identical across the 32 elements of a sub-block; computing them once per (n, 16-element run)
// removed most of the ratio. The tiling was never the main cost, and neither were the matrix units.
//
// It still loses to dq+gemm by ~2.75x, so it stays off. What remains here is the staging itself:
//
// Attempted and REVERTED: reading the A tile straight from device memory instead of staging it in
// sX, to free 16 KB of threadgroup memory and one barrier per K-chunk. The staging is not
// redundant — it ZERO-PADS partial M tiles. Loading A directly needs the row index clamped to stay
// in bounds, and a clamp silently misattributes rows: at M=9 the second simdgroup reads rows 1..8
// but stores to output rows 8..15, so row 8 receives row 1's result. TestQ4KMatrixUnitMatchesCooperative
// caught it at exactly that shape (max relative 1.374e+01). A dual path — direct load when
// mi0+BM<=M, staged otherwise — would work, but the whole change is worth at most ~1.5x, which
// only reaches parity with dq+gemm.
// every weight is written to threadgroup memory and read back, with two barriers per K-chunk,
// where dq+gemm writes once to device memory and hands the multiply to a tuned MPS kernel.
static int gQ4KMMEnabled = 0;
void mtl_set_q4k_mm(int on) { gQ4KMMEnabled = on ? 1 : 0; }

static int q4k_mm_eligible(int M, int K, int qt) {
    if (!gQ4KMMEnabled) return 0;
    return qt == 12 && M >= 8 && K % 256 == 0 && ensure_q4k_mm() == 0;
}


// mtl_probe_encoder_cost times `n` trivial dispatches, either each in its own compute encoder or
// packed `per` to an encoder with a buffer memory barrier between them. The kernel touches one
// element, so what is measured is the per-dispatch and per-ENCODER overhead rather than any work.
// A Llama decode step issues a few hundred dispatches, so the difference between these two shapes is
// a direct read of how much of a token is encoder switching. Returns best GPU seconds, <0 on error.
double mtl_probe_encoder_cost(int n, int per, int reps) {
    if (ensure_init() != 0) return -1.0;
    if (ensure_q4k_f16() != 0) return -2.0;   // reuse cvt_f32_to_h as the trivial kernel
    if (n < 1) n = 1;
    if (per < 1) per = 1;
    if (reps < 1) reps = 1;
    @autoreleasepool {
        id<MTLBuffer> a = [gDevice newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b = [gDevice newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
        if (a == nil || b == nil) return -3.0;
        int P[1] = {64};
        double best = 1e18;
        for (int t = 0; t < 9; t++) {
            id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
            if (cmd == nil) return -4.0;
            for (int r = 0; r < reps; r++) {
                id<MTLComputeCommandEncoder> enc = nil;
                for (int i = 0; i < n; i++) {
                    if (i % per == 0) {
                        if (enc != nil) [enc endEncoding];
                        enc = [cmd computeCommandEncoder];
                        [enc setComputePipelineState:gCvtF32ToH];
                        [enc setBuffer:a offset:0 atIndex:0];
                        [enc setBuffer:b offset:0 atIndex:1];
                        [enc setBytes:P length:sizeof(P) atIndex:2];
                    } else {
                        // ordering within one encoder is explicit; between encoders Metal's hazard
                        // tracking does it, which is part of what an encoder switch costs.
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                    [enc dispatchThreads:MTLSizeMake(64,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
                }
                if (enc != nil) [enc endEncoding];
            }
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return -5.0;
            double d = (double)(cmd.GPUEndTime - cmd.GPUStartTime) / (double)reps;
            if (d < best) best = d;
        }
        return best;
    }
}

static id<MTLComputePipelineState> gated_pipeline(NSString *name) {
    id<MTLFunction> fn = [m2_prefill_library() newFunctionWithName:name];
    return fn ? [gDevice newComputePipelineStateWithFunction:fn error:NULL] : nil;
}

static id<MTLComputePipelineState> gGateF32, gGateF16, gResidualF16;

int mtl_supports_packed_swiglu(void) {
    if (!m2PrefillSource) return 0;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        gGateF32 = gated_pipeline(@"swiglu_packed_f32");
        gGateF16 = gated_pipeline(@"swiglu_packed_f16");
        gResidualF16 = gated_pipeline(@"add_half_residual");
    });
    return gGateF32 != nil;
}

static void record_gate_activation(void *rec, id<MTLComputePipelineState> pipe,
                                   id<MTLBuffer> gu, id<MTLBuffer> out, int rows, int hidden) {
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"ffn.swiglu");
    [enc setComputePipelineState:pipe];
    [enc setBuffer:gu offset:0 atIndex:0];
    [enc setBuffer:out offset:0 atIndex:1];
    [enc setBytes:&hidden length:sizeof(hidden) atIndex:2];
    NSUInteger threads = MIN((NSUInteger)hidden, MIN((NSUInteger)256, pipe.maxTotalThreadsPerThreadgroup));
    [enc dispatchThreads:MTLSizeMake(hidden, rows, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
}

static void record_half_residual(void *rec, id<MTLBuffer> product, id<MTLBuffer> residual, NSUInteger count) {
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"ffn.residual");
    [enc setComputePipelineState:gResidualF16];
    [enc setBuffer:product offset:0 atIndex:0];
    [enc setBuffer:residual offset:0 atIndex:1];
    NSUInteger threads = MIN(count, MIN((NSUInteger)256, gResidualF16.maxTotalThreadsPerThreadgroup));
    [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
}

int mtl_recorder_swiglu_halves(void *rec, void *gu, void *out, int rows, int hidden, int barrierBefore) {
    if (!mtl_supports_packed_swiglu()) return -6;
    if (barrierBefore) recorder_memory_barrier(rec);
    record_gate_activation(rec, gGateF32, (__bridge id<MTLBuffer>)gu, (__bridge id<MTLBuffer>)out, rows, hidden);
    return 0;
}

static id<MTLComputePipelineState> prefill_half_matmul_pipeline(int m, int k, int n) {
    if (m < 512 || m > 2048 || m % 32 || k < 2048 || n < 2048 || k % 16 || n % 128 ||
        ![gDevice.name isEqualToString:@"Apple M2 Pro"]) return nil;
    static dispatch_once_t init;
    static id<MTLComputePipelineState> pipe;
    dispatch_once(&init, ^{
        id<MTLFunction> fn = [m2_prefill_library() newFunctionWithName:@"prefill_half_matmul"];
        if (fn) pipe = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    return pipe.threadExecutionWidth == 32 && pipe.maxTotalThreadsPerThreadgroup >= 64 ? pipe : nil;
}

static void record_prefill_half_matmul(void *rec, id<MTLComputePipelineState> pipe,
    id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> out, int m, int k, int n) {
    recorder_memory_barrier(rec);
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"ffn.matmul.f16");
    [enc setComputePipelineState:pipe];
    [enc setBuffer:a offset:0 atIndex:0];
    [enc setBuffer:b offset:0 atIndex:1];
    [enc setBuffer:out offset:0 atIndex:2];
    uint32_t shape[] = {k, n};
    [enc setBytes:shape length:sizeof(shape) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(n/128, m/32, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    recorder_end_active_compute_encoder(rec);
}

// Keep gate/up, SwiGLU and down in the same precision as two independent
// cached projections. A cold or disabled cache uses the ordinary fill path.
int mtl_recorder_gated_ffn(void *rec, void *xh, void *guh, void *dh, void *rh,
                           int rows, int width, int hidden, int gateType, int downType, int barrierBefore) {
    if (rows <= 32 || !mtl_supports_packed_swiglu() || !gGateF16 || !gResidualF16) return 1;
    bool gateEligible = q4k_dq_gemm_f16_eligible(rows, width, hidden, gateType, wcache_limit()) ||
        (rows >= 256 && dense_quant_prefill_eligible(rows, width, hidden, gateType));
    bool downEligible = q4k_dq_gemm_f16_eligible(rows, hidden, width, downType, wcache_limit()) ||
        (rows >= 256 && dense_quant_prefill_eligible(rows, hidden, width, downType));
    if (!gateEligible || !downEligible) return 1;

    os_unfair_lock_lock(&gWCacheLock);
    GOAIWeightExpansion *gate = [gWCache objectForKey:(__bridge id<MTLBuffer>)guh];
    GOAIWeightExpansion *down = [gWCache objectForKey:(__bridge id<MTLBuffer>)dh];
    bool ready = gate.ready && down.ready && !gate.rowMajor && !down.rowMajor;
    if (ready) gWCacheHits += 2;
    os_unfair_lock_unlock(&gWCacheLock);
    if (!ready) return 1;

    size_t rowBytes = (size_t)rows * sizeof(uint16_t);
    id<MTLBuffer> input = recorder_prefill_scratch(rec, M2GateInput, rowBytes * MAX(width, hidden));
    id<MTLBuffer> product = recorder_prefill_scratch(rec, M2GateProduct, rowBytes * MAX(width, 2 * hidden));
    if (!input || !product) return 1;

    if (barrierBefore) recorder_memory_barrier(rec);
    recorder_encode_cvt(rec, gCvtF32ToH, (__bridge id<MTLBuffer>)xh, input, rows * width, @"ffn.input.f16");
    int columns = rows == 64 ? hidden : 2 * hidden;
    bool nativeHalf = gateType == 2 || gateType == 8;
    id<MTLComputePipelineState> gateMatmul = nativeHalf ? prefill_half_matmul_pipeline(rows, width, 2 * hidden) : nil;
    id<MTLComputePipelineState> downMatmul = nativeHalf ? prefill_half_matmul_pipeline(rows, hidden, width) : nil;
    if (gateMatmul)
        record_prefill_half_matmul(rec, gateMatmul, input, gate.buffer, product, rows, width, 2 * hidden);
    else
        recorder_matmul_f16_columns(rec, input, gate.buffer, product, rows, width, 2 * hidden, columns);
    record_gate_activation(rec, gGateF16, product, input, rows, hidden);
    if (downMatmul)
        record_prefill_half_matmul(rec, downMatmul, input, down.buffer, product, rows, hidden, width);
    else
        recorder_matmul_f16(rec, input, down.buffer, product, rows, hidden, width);

    record_half_residual(rec, product, (__bridge id<MTLBuffer>)rh, (NSUInteger)rows * width);
    return 0;
}

static id<MTLComputePipelineState> mapped_gated_ffn_expansion(int qt) {
    switch (qt) {
        case 8: case 12: case 13: case 14: return quant_expand_f16_pipeline(qt);
        default: return nil;
    }
}

int mtl_recorder_mapped_gated_ffn(void *rec, void *xh, void *gh, size_t gateOffset, void *uh, size_t upOffset,
                                 void *dh, size_t downOffset, void *rh, int rows, int width, int hidden,
                                 int gateType, int upType, int downType, int batchCache) {
    // Wide batched requests reuse their regular projection expansions.
    if (batchCache && wcache_limit()) return 1;
    if (width < 2048 || hidden < 2048 || width % 256 || hidden % 256 ||
        ![gDevice.name isEqualToString:@"Apple M2 Pro"] ||
        !gDQGemmF16Enabled || !mtl_supports_packed_swiglu() || !gGateF16 || !gResidualF16 ||
        ensure_q4k_f16() != 0) return 1;
    id<MTLComputePipelineState> matmul = prefill_half_matmul_pipeline(rows, width, 2 * hidden);
    if (!matmul) return 1;
    id<MTLComputePipelineState> gate = mapped_gated_ffn_expansion(gateType);
    id<MTLComputePipelineState> up = mapped_gated_ffn_expansion(upType);
    id<MTLComputePipelineState> down = mapped_gated_ffn_expansion(downType);
    if (gate.maxTotalThreadsPerThreadgroup < 32 || up.maxTotalThreadsPerThreadgroup < 32 ||
        down.maxTotalThreadsPerThreadgroup < 32) return 1;

    size_t rowBytes = (size_t)rows * sizeof(uint16_t);
    id<MTLBuffer> input = recorder_prefill_scratch(rec, M2ExpandInput, rowBytes * MAX(width, hidden));
    id<MTLBuffer> product = recorder_prefill_scratch(rec, M2ExpandOutput, rowBytes * MAX(width, 2 * hidden));
    id<MTLBuffer> expanded = recorder_prefill_scratch(rec, M2ExpandWeight, (size_t)width * 2 * hidden * sizeof(uint16_t));
    if (!input || !product || !expanded) return 1;

    // Fence both the caller's activation writes and previous uses of scratch.
    recorder_memory_barrier(rec);
    recorder_encode_cvt(rec, gCvtF32ToH, (__bridge id<MTLBuffer>)xh, input, rows * width, @"ffn.input.f16");
    // Expand gate and up into adjacent column bands of one GEMM operand.
    // The down projection reuses the same scratch after the first GEMM.
    recorder_dequant_f16_weight(rec, gate, (__bridge id<MTLBuffer>)gh, gateOffset, expanded,
                                width, hidden, 2 * hidden, 0, false, nil, @"ffn.expand.gate.f16");
    recorder_dequant_f16_weight(rec, up, (__bridge id<MTLBuffer>)uh, upOffset, expanded,
                                width, hidden, 2 * hidden, hidden, false, nil, @"ffn.expand.up.f16");
    record_prefill_half_matmul(rec, matmul, input, expanded, product, rows, width, 2 * hidden);
    record_gate_activation(rec, gGateF16, product, input, rows, hidden);
    recorder_dequant_f16_weight(rec, down, (__bridge id<MTLBuffer>)dh, downOffset, expanded,
                                hidden, width, width, 0, false, nil, @"ffn.expand.down.f16");
    record_prefill_half_matmul(rec, matmul, input, expanded, product, rows, hidden, width);
    record_half_residual(rec, product, (__bridge id<MTLBuffer>)rh, (NSUInteger)rows * width);
    return 0;
}

static NSString *denseProjectionSource;

void mtl_set_dense_projection_source(const char *source, size_t length) {
    denseProjectionSource = [[NSString alloc] initWithBytes:source length:length encoding:NSUTF8StringEncoding];
}

static id<MTLComputePipelineState> dense_projection_pipeline(uint16_t type, bool narrow) {
    static dispatch_once_t libraryOnce, pipelineOnce[3][2];
    static id<MTLLibrary> library;
    static id<MTLComputePipelineState> pipelines[3][2];
    dispatch_once(&libraryOnce, ^{
        library = [gDevice newLibraryWithSource:denseProjectionSource options:nil error:NULL];
    });
    unsigned format = type == 30 ? 2 : type;
    dispatch_once(&pipelineOnce[format][narrow], ^{
        uint16_t parts = narrow ? 4 : 1;
        MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
        [values setConstantValue:&parts type:MTLDataTypeUShort atIndex:0];
        [values setConstantValue:&type type:MTLDataTypeUShort atIndex:1];
        id<MTLFunction> fn = [library newFunctionWithName:@"dense_projection" constantValues:values error:NULL];
        id<MTLComputePipelineState> pipeline = fn ? [gDevice newComputePipelineStateWithFunction:fn error:NULL] : nil;
        if (pipeline.threadExecutionWidth == 32 && pipeline.maxTotalThreadsPerThreadgroup >= (narrow ? 128 : 64))
            pipelines[format][narrow] = pipeline;
    });
    return pipelines[format][narrow];
}

static int recorder_dense_projection(void *rec, void *x, void *weights, size_t offset,
                                   void *out, int rows, int inputs, int outputs, uint16_t type) {
    bool narrow = rows <= 4 && inputs >= 1024 && outputs <= 128;
    id<MTLComputePipelineState> projection = dense_projection_pipeline(type, narrow);
    if (!projection && narrow) {
        narrow = false;
        projection = dense_projection_pipeline(type, false);
    }
    if (!projection) return -6;
    NSUInteger threads = narrow ? 128 : 64;
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, type == 0 ? @"qmatmul.f32" : type == 1 ? @"qmatmul.f16" : @"qmatmul.bf16");
    if (!enc) return -3;
    uint32_t shape[] = {rows, inputs, outputs};
    [enc setComputePipelineState:projection];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)weights offset:offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:2];
    [enc setBytes:shape length:sizeof(shape) atIndex:3];
    NSUInteger columns = narrow ? (NSUInteger)outputs : ((NSUInteger)outputs + 1) / 2;
    [enc dispatchThreadgroups:MTLSizeMake(columns, ((NSUInteger)rows + 1) / 2, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

static bool recorder_dense_prefill(void *rec, void *x, void *weights, size_t offset,
                                   void *out, int m, int k, int n, int type) {
    if (!dense_prefill_eligible(m, k, n, type)) return false;
    size_t weightElement = type == 1 ? sizeof(uint16_t) : sizeof(float);
    MPSDataType weightType = type == 1 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
    recorder_end_active_compute_encoder(rec);
    MPSMatrixDescriptor *a = [MPSMatrixDescriptor matrixDescriptorWithRows:m columns:k
        rowBytes:(size_t)k * sizeof(float) dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor *b = [MPSMatrixDescriptor matrixDescriptorWithRows:n columns:k
        rowBytes:(size_t)k * weightElement dataType:weightType];
    MPSMatrixDescriptor *c = [MPSMatrixDescriptor matrixDescriptorWithRows:m columns:n
        rowBytes:(size_t)n * sizeof(float) dataType:MPSDataTypeFloat32];
    MPSMatrix *left = [[MPSMatrix alloc] initWithBuffer:(__bridge id<MTLBuffer>)x descriptor:a];
    MPSMatrix *right = [[MPSMatrix alloc] initWithBuffer:(__bridge id<MTLBuffer>)weights offset:offset descriptor:b];
    MPSMatrix *dst = [[MPSMatrix alloc] initWithBuffer:(__bridge id<MTLBuffer>)out descriptor:c];
    MPSMatrixMultiplication *product = [[MPSMatrixMultiplication alloc]
        initWithDevice:gDevice transposeLeft:NO transposeRight:YES
        resultRows:m resultColumns:n interiorColumns:k alpha:1.0 beta:0.0];
    [product encodeToCommandBuffer:recorder_command_buffer(rec) leftMatrix:left rightMatrix:right resultMatrix:dst];
    recorder_note_mps_omission(rec);
    return true;
}


static bool encode_quant_row_major(void *rec, void *x, void *weights, size_t offset,
                                          void *out, int m, int k, int n, uint16_t type, bool retain) {
    // The mixed-type MPS product can return non-finite values on an incomplete
    // 64-row tile on M2. Use the transposed expansion for ragged prompt rows.
    if (m % 64 != 0) return false;
    if (!m2PrefillSource || m < (retain && wcache_limit() ? 64 : 96) || n < 512 || !dense_prefill_eligible(m, k, n, 1) || k % 256 || !expert_pipelines()) return false;
    unsigned q6 = type == 14;
    static dispatch_once_t init[2];
    static id<MTLComputePipelineState> pipelines[2];
    dispatch_once(&init[q6], ^{
        MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
        [values setConstantValue:&type type:MTLDataTypeUShort atIndex:0];
        id<MTLFunction> fn = [gExpertLibrary newFunctionWithName:@"expand_quant_rows_f16" constantValues:values error:NULL];
        if (fn) pipelines[q6] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    id<MTLComputePipelineState> pipe = pipelines[q6];
    if (pipe.threadExecutionWidth != 32 || pipe.maxTotalThreadsPerThreadgroup < 128) return false;
    id<MTLBuffer> source = (__bridge id<MTLBuffer>)weights;
    NSUInteger bytes = (NSUInteger)n * k * sizeof(uint16_t);
    id<MTLCommandBuffer> cmd = recorder_command_buffer(rec);
    int needsFill = 1;
    GOAIWeightExpansion *entry = retain ? wcache_lookup(cmd, source, bytes, offset, true, &needsFill) : nil;
    if (!entry && (m < 96 || bytes > (64u << 20))) return false;
    id<MTLBuffer> expanded = entry.buffer ?: recorder_prefill_scratch(rec, M2ExpandWeight, bytes);
    if (!expanded) return false;
    if (needsFill) {
        recorder_memory_barrier(rec);
        id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"qmatmul.wide.expand");
        uint32_t shape[] = {k, n};
        [enc setComputePipelineState:pipe];
        [enc setBuffer:source offset:offset atIndex:0];
        [enc setBuffer:expanded offset:0 atIndex:1];
        [enc setBytes:shape length:sizeof(shape) atIndex:2];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)n * k / 16, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        recorder_end_compute_encoder(rec, enc);
        if (entry) wcache_recorded_fill(cmd, entry);
    }
    return recorder_dense_prefill(rec, x, (__bridge void*)expanded, 0, out, m, k, n, 1);
}

static bool encode_packed_iq_decode(void *rec, void *x, void *weights, size_t offset,
                                   void *out, int k, int n, uint16_t type) {
    int format = iq_grid_format(type);
    if (format < 0 || !m2PrefillSource || k <= 0 || k % 256 || n < 128) return false;
    id<MTLBuffer> grid = gIQDecodeGrids[format];
    if (!grid) return false;
    const bool ternary = type == 19 || type == 29;
    const uint16_t rows = ternary || type == 22 ? 4 : 2;
    // Wider IQ1 groups amortize codebook staging on large projections.
    const NSUInteger groups = ternary && n >= 4096 ? 8 : type == 16 || type == 18 || type == 21 ? 2 : 4;
    const NSUInteger rowsPerGroup = rows * groups * 4; // Four eight-lane teams per SIMD group
    const bool fullGroups = (NSUInteger)n % rowsPerGroup == 0;
    const unsigned slot = 2 * format + fullGroups;
    static dispatch_once_t init[14];
    static id<MTLComputePipelineState> pipelines[14];
    dispatch_once(&init[slot], ^{
        MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
        [values setConstantValue:&type type:MTLDataTypeUShort atIndex:0];
        [values setConstantValue:&rows type:MTLDataTypeUShort atIndex:1];
        [values setConstantValue:&fullGroups type:MTLDataTypeBool atIndex:2];
        id<MTLFunction> fn = [iq_grid_library() newFunctionWithName:@"iq_grid_decode" constantValues:values error:NULL];
        if (fn) pipelines[slot] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    id<MTLComputePipelineState> pipe = pipelines[slot];
    if (pipe.threadExecutionWidth != 32 || pipe.maxTotalThreadsPerThreadgroup < groups * 32) return false;
    uint32_t shape[] = {k, n};
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"qmatmul.iq.grid");
    [enc setComputePipelineState:pipe];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)weights offset:offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:2];
    [enc setBytes:shape length:sizeof(shape) atIndex:3];
    [enc setBuffer:grid offset:0 atIndex:4];
    [enc setThreadgroupMemoryLength:grid.length atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n + rowsPerGroup - 1) / rowsPerGroup, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * groups, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return true;
}

static NSString *lowKDecodeSource;

void mtl_set_low_k_decode_source(const char *source, size_t length) {
    if ([gDevice.name hasPrefix:@"Apple M2"])
        lowKDecodeSource = [[NSString alloc] initWithBytes:source length:length encoding:NSUTF8StringEncoding];
}

static bool encode_packed_low_k_decode(void *rec, void *x, void *weights, size_t offset,
                                       void *out, int k, int n, bool q3) {
    if (!lowKDecodeSource || k <= 0 || k % 256 || n < 128) return false;
    const NSUInteger groups = 2;
    const NSUInteger rowsPerGroup = q3 ? 16 : 32;
    const bool fullGroups = !q3 && (NSUInteger)n % rowsPerGroup == 0;
    const unsigned slot = q3 ? 2 : fullGroups ? 1 : 0;
    static dispatch_once_t libInit, init[3];
    static id<MTLLibrary> lib;
    static id<MTLComputePipelineState> pipelines[3];
    dispatch_once(&libInit, ^{
        lib = [gDevice newLibraryWithSource:lowKDecodeSource options:nil error:NULL];
    });
    dispatch_once(&init[slot], ^{
        MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
        [values setConstantValue:&q3 type:MTLDataTypeBool atIndex:0];
        [values setConstantValue:&fullGroups type:MTLDataTypeBool atIndex:1];
        id<MTLFunction> fn = [lib newFunctionWithName:@"low_k_decode" constantValues:values error:NULL];
        if (fn) pipelines[slot] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    id<MTLComputePipelineState> pipe = pipelines[slot];
    if (pipe.threadExecutionWidth != 32 || pipe.maxTotalThreadsPerThreadgroup < groups * 32) return false;
    uint32_t shape[] = {k, n};
    NSString *label = q3 ? @"qmatmul.q3_k.packed" : fullGroups ? @"qmatmul.q2_k.packed.aligned" : @"qmatmul.q2_k.packed";
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, label);
    [enc setComputePipelineState:pipe];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)weights offset:offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:2];
    [enc setBytes:shape length:sizeof(shape) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n + rowsPerGroup - 1) / rowsPerGroup, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * groups, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return true;
}

static bool encode_packed_four_decode(void *rec, void *x, void *weights, size_t offset,
                                      void *out, int k, int n, uint16_t type) {
    const bool scaledBlocks = type == 23;
    if (!m2PrefillSource || k <= 0 || k % (scaledBlocks ? 256 : 32) || n < 128) return false;
    const unsigned slot = type == 3 ? 0 : scaledBlocks ? 2 : 1;
    static dispatch_once_t init[3];
    static id<MTLComputePipelineState> pipelines[3];
    dispatch_once(&init[slot], ^{
        MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
        [values setConstantValue:&type type:MTLDataTypeUShort atIndex:0];
        id<MTLFunction> fn = [quant_expand_library() newFunctionWithName:@"quant_packed_four_decode"
                                                         constantValues:values error:NULL];
        if (fn) pipelines[slot] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    const NSUInteger threads = 64, rowsPerGroup = 8;
    id<MTLComputePipelineState> pipe = pipelines[slot];
    if (pipe.threadExecutionWidth != 32 || pipe.maxTotalThreadsPerThreadgroup < threads) return false;
    NSString *label = type == 3 ? @"qmatmul.q4_1.packed" : scaledBlocks ? @"qmatmul.iq4_xs.packed" : @"qmatmul.iq4_nl.packed";
    uint32_t shape[] = {k, n};
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, label);
    [enc setComputePipelineState:pipe];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)weights offset:offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:2];
    [enc setBytes:shape length:sizeof(shape) atIndex:3];
    [enc setThreadgroupMemoryLength:type == 3 ? 16 : 256 * 2 * sizeof(uint16_t) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n + rowsPerGroup - 1) / rowsPerGroup, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return true;
}

static bool encode_narrow_q5k_decode(void *rec, void *x, void *weights, size_t offset,
                                   void *out, int k, int n) {
    // State and QKV projection sizes measured on the M2 Pro.
    if (k != 4096 || (n != 4096 && n != 8192) || ![gDevice.name isEqualToString:@"Apple M2 Pro"]) return false;
    static dispatch_once_t init;
    static id<MTLComputePipelineState> pipe;
    dispatch_once(&init, ^{
        id<MTLFunction> fn = [quant_expand_library() newFunctionWithName:@"quant_narrow_q5k_decode"];
        if (fn) pipe = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    if (pipe.threadExecutionWidth != 32 || pipe.maxTotalThreadsPerThreadgroup < 64) return false;
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"qmatmul.q5_k.narrow");
    [enc setComputePipelineState:pipe];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)weights offset:offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(n / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return true;
}

int mtl_recorder_qmatmul(void* rec, void* xh, void* wbuf, size_t weightOffset, void* oh, int M, int K, int N, int qtype, int barrierBefore, int cacheWeights) {
    if (rec == NULL || xh == NULL || wbuf == NULL || oh == NULL) return -2;
    if (barrierBefore) recorder_memory_barrier(rec);
    bool ordinaryCache = cacheWeights == MTLProjectionCache;
    if (M == 1 && encode_packed_iq_decode(rec, xh, wbuf, weightOffset, oh, K, N, (uint16_t)qtype)) return 0;
    if (!ordinaryCache && (qtype == 12 || qtype == 14) &&
        encode_quant_row_major(rec, xh, wbuf, weightOffset, oh, M, K, N, (uint16_t)qtype,
            cacheWeights == MTLProjectionBatchCache)) return 0;
    if (qtype == 0 || qtype == 1 || qtype == 30) {
        if (qtype != 30 && recorder_dense_prefill(rec, xh, wbuf, weightOffset, oh, M, K, N, qtype)) return 0;
        return recorder_dense_projection(rec, xh, wbuf, weightOffset, oh, M, K, N, qtype);
    }
    id<MTLComputePipelineState> pipe = nil;
    id<MTLBuffer> iqGrid = nil;
    NSString* profileLabel = nil;
    int cooperative = 0;
    // Rows an enabled cooperative threadgroup covers: Q4_K/Q6_K put 2 rows on each of
    // 2 simdgroups; the Q5_K kernel gives a whole simdgroup to one row, so 2.
    int gridRows = M;
    int coopRows = 4;
    switch (qtype) {
        case 2:  if (ensure_qmatmul_q4_0() != 0) return -6; profileLabel = @"qmatmul.q4_0"; cooperative = M <= gCoopMaxM && q4_0_cooperative_enabled(); coopRows = 4; pipe = cooperative ? gQMatMulQ4_0Cooperative : gQMatMulQ4_0; break;
        case 3:
            if (ensure_qmatmul_q4_1() != 0) return -6;
            profileLabel = @"qmatmul.q4_1";
            cooperative = M <= gCoopMaxM && q4_1_cooperative_enabled();
            if (M == 1 && cooperative &&
                encode_packed_four_decode(rec, xh, wbuf, weightOffset, oh, K, N, 3)) return 0;
            coopRows = 2;
            pipe = cooperative ? gQMatMulQ4_1Cooperative : gQMatMulQ4_1;
            break;
        case 6:
        case 7:  pipe = quant_legacy_q5_pipeline(qtype); if (!pipe) return -6; cooperative = 1; profileLabel = qtype == 6 ? @"qmatmul.q5_0" : @"qmatmul.q5_1"; break;
        case 8:  if (ensure_qmatmul_q8()  != 0) return -6; profileLabel = @"qmatmul.q8_0"; cooperative = M <= gCoopMaxM && q8_0_cooperative_enabled(); coopRows = 2; pipe = gQMatMulQ8; break;
        case 10:
            if (ensure_qmatmul_q2k() != 0) return -6;
            profileLabel = @"qmatmul.q2_k";
            cooperative = M <= gCoopMaxM && q2k_cooperative_enabled();
            if (M == 1 && cooperative && q2k_word_load_enabled() &&
                encode_packed_low_k_decode(rec, xh, wbuf, weightOffset, oh, K, N, false)) return 0;
            coopRows = 2;
            pipe = cooperative ? q2k_cooperative_pipeline(M, K, N) : gQMatMulQ2K;
            break;
        case 11:
            if (ensure_qmatmul_q3k() != 0) return -6;
            profileLabel = @"qmatmul.q3_k";
            cooperative = M <= gCoopMaxM && q3k_cooperative_enabled();
            if (M == 1 && cooperative &&
                encode_packed_low_k_decode(rec, xh, wbuf, weightOffset, oh, K, N, true)) return 0;
            coopRows = 2;
            pipe = cooperative ? gQMatMulQ3KCooperative : gQMatMulQ3K;
            break;
        case 12: if (ensure_qmatmul_q4k() != 0) return -6; profileLabel = @"qmatmul.q4_k"; cooperative = M <= gCoopMaxM && q4k_cooperative_enabled(); pipe = cooperative ? gQMatMulQ4KCooperative : gQMatMulQ4K; break;
        case 13:
            if (ensure_qmatmul_q5k() != 0) return -6;
            profileLabel = @"qmatmul.q5_k";
            cooperative = M <= gCoopMaxM && q5k_cooperative_enabled();
            if (M == 1 && cooperative && q5k_wide_load_enabled() &&
                encode_narrow_q5k_decode(rec, xh, wbuf, weightOffset, oh, K, N)) return 0;
            coopRows = 2;
            pipe = cooperative ? q5k_cooperative_pipeline(M, K, N) : gQMatMulQ5K;
            break;
        case 14: if (ensure_qmatmul_q6k() != 0) return -6; profileLabel = @"qmatmul.q6_k"; cooperative = M <= gCoopMaxM && q6k_cooperative_enabled(); pipe = cooperative ? gQMatMulQ6KCooperative : gQMatMulQ6K; break;
        case 16: if (ensure_qmatmul_iq2() != 0 || gIQ2XXSGrid == nil) return -6; profileLabel = @"qmatmul.iq2_xxs"; cooperative = M <= gCoopMaxM && iq2_xxs_cooperative_enabled(); coopRows = 2; pipe = cooperative ? gQMatMulIQ2XXSCooperative : gQMatMulIQ2XXS; iqGrid = gIQ2XXSGrid; break;
        case 17: if (ensure_qmatmul_iq2() != 0 || gIQ2XSGrid == nil) return -6; profileLabel = @"qmatmul.iq2_xs"; cooperative = M <= gCoopMaxM && iq2_xs_cooperative_enabled(); coopRows = 2; pipe = cooperative ? gQMatMulIQ2XSCooperative : gQMatMulIQ2XS; iqGrid = gIQ2XSGrid; break;
        case 18: if (ensure_qmatmul_iq3() != 0 || gIQ3XXSGrid == nil) return -6; profileLabel = @"qmatmul.iq3_xxs"; cooperative = M <= gCoopMaxM && iq3_xxs_cooperative_enabled(); coopRows = 2; pipe = cooperative ? gQMatMulIQ3XXSCooperative : gQMatMulIQ3XXS; iqGrid = gIQ3XXSGrid; break;
        case 19: if (ensure_qmatmul_iq1() != 0 || gIQ1Grid == nil) return -6; profileLabel = @"qmatmul.iq1_s"; cooperative = M <= gCoopMaxM && iq1_s_cooperative_enabled(); coopRows = 2; pipe = cooperative ? gQMatMulIQ1SCooperative : gQMatMulIQ1S; iqGrid = gIQ1Grid; break;
        case 20:
            if (ensure_qmatmul_iq4_nl() != 0) return -6;
            profileLabel = @"qmatmul.iq4_nl";
            cooperative = M <= gCoopMaxM && iq4_nl_cooperative_enabled();
            if (M == 1 && cooperative &&
                encode_packed_four_decode(rec, xh, wbuf, weightOffset, oh, K, N, 20)) return 0;
            coopRows = 2;
            pipe = cooperative ? gQMatMulIQ4NLCooperative : gQMatMulIQ4NL;
            break;
        case 21: if (ensure_qmatmul_iq3() != 0 || gIQ3SGrid == nil) return -6; profileLabel = @"qmatmul.iq3_s"; cooperative = M <= gCoopMaxM && iq3_s_cooperative_enabled(); coopRows = 2; pipe = cooperative ? gQMatMulIQ3SCooperative : gQMatMulIQ3S; iqGrid = gIQ3SGrid; break;
        case 22: if (ensure_qmatmul_iq2() != 0 || gIQ2SGrid == nil) return -6; profileLabel = @"qmatmul.iq2_s"; cooperative = M <= gCoopMaxM && iq2_s_cooperative_enabled(); coopRows = 2; pipe = cooperative ? gQMatMulIQ2SCooperative : gQMatMulIQ2S; iqGrid = gIQ2SGrid; break;
        case 23:
            if (ensure_qmatmul_iq4_xs() != 0) return -6;
            profileLabel = @"qmatmul.iq4_xs";
            cooperative = M <= gCoopMaxM && iq4_xs_cooperative_enabled();
            if (M == 1 && cooperative &&
                encode_packed_four_decode(rec, xh, wbuf, weightOffset, oh, K, N, 23)) return 0;
            coopRows = 2;
            pipe = cooperative ? gQMatMulIQ4XSCooperative : gQMatMulIQ4XS;
            break;
        case 29: if (ensure_qmatmul_iq1() != 0 || gIQ1Grid == nil) return -6; profileLabel = @"qmatmul.iq1_m"; cooperative = M <= gCoopMaxM && iq1_m_cooperative_enabled(); coopRows = 2; pipe = cooperative ? gQMatMulIQ1MCooperative : gQMatMulIQ1M; iqGrid = gIQ1Grid; break;
        case 34: if (ensure_qmatmul_tq() != 0) return -6; profileLabel = @"qmatmul.tq1_0"; cooperative = M <= gCoopMaxM && tq1_cooperative_enabled(); coopRows = 2; pipe = cooperative ? gQMatMulTQ1Cooperative : gQMatMulTQ1; break;
        case 35: if (ensure_qmatmul_tq() != 0) return -6; profileLabel = @"qmatmul.tq2_0"; cooperative = M <= gCoopMaxM && tq2_cooperative_enabled(); coopRows = 2; pipe = cooperative ? gQMatMulTQ2Cooperative : gQMatMulTQ2; break;
        case 39: if (ensure_qmatmul_mxfp4() != 0) return -6; profileLabel = @"qmatmul.mxfp4"; cooperative = M <= gCoopMaxM && mxfp4_cooperative_enabled(); coopRows = 2; pipe = cooperative ? gQMatMulMXFP4Cooperative : gQMatMulMXFP4; break;
        case 40: pipe = nvfp4_pipeline(); if (!pipe) return -6; profileLabel = @"qmatmul.nvfp4"; cooperative = 1; coopRows = 2; break;
        case 41: if (ensure_qmatmul_q1() != 0) return -6; profileLabel = @"qmatmul.q1_0"; cooperative = M <= gCoopMaxM && q1_cooperative_enabled(); coopRows = 2; pipe = cooperative ? gQMatMulQ1Cooperative : gQMatMulQ1; break;
        default: return -7;
    }
    id<MTLBuffer> xb = (__bridge id<MTLBuffer>)xh;
    id<MTLBuffer> wb = (__bridge id<MTLBuffer>)wbuf; // resident, not owned here
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)oh;
    id<MTLComputePipelineState> q4Batch = qtype == 2 && cooperative ? q4_short_batch_pipeline(M, K, N) : nil;
    // Q4_0 matrix projections can reuse weights above the cooperative matvec cutoff.
    bool q4Matrix = qtype == 2 && M > 64 && q4_0_cooperative_enabled();
    bool shortMatrix = q4Matrix || (cooperative && (qtype == 2 || qtype == 8 || qtype == 13));
    if (q4Batch) {
        pipe = q4Batch;
        gridRows = 1;
        profileLabel = @"qmatmul.q4_0.batch";
    } else if (shortMatrix &&
               encode_short_quant_matrix(rec, nil, xb, wb, weightOffset, ob, M, K, N, qtype)) {
        return 0;
    }
    if (qtype == 8 && cooperative) pipe = q8_cooperative_pipeline(M, K, N, &gridRows);
    int P[3] = {M, K, N};
    if (!ordinaryCache && M >= 2 && M < 256 && N >= 512 && (qtype == 12 || qtype == 14) && K % 256 == 0) {
        // Mapped weights have no expanded cache. The fused tiles read each
        // weight once per 32 rows, so split wider batches into balanced
        // chunks instead of re-reading the weight per row (9-23 rows) or
        // expanding it every pass (24+ rows). Expansion wins from 256 rows.
        int chunks = (M + 31) / 32;
        bool encoded = true;
        for (int c = 0, row = 0; c < chunks && encoded; c++) {
            int rows = (M - row) / (chunks - c);
            encoded = encode_short_prefill_at(rec, xb, (NSUInteger)row * K * sizeof(float), wb, weightOffset,
                                              ob, (NSUInteger)row * N * sizeof(float), rows, K, N, qtype, NULL);
            row += rows;
        }
        if (encoded) return 0;
    }
    bool mappedF16Prefill = !ordinaryCache && M >= 128 && N >= 128 && K % 256 == 0 &&
        gDQGemmF16Enabled && (qtype == 12 || qtype == 14);
    if (mappedF16Prefill || q4k_dq_gemm_f16_eligible(M, K, N, qtype, ordinaryCache ? wcache_limit() : 0)) {
        if (encode_short_prefill(rec, xb, wb, weightOffset, ob, M, K, N, qtype, NULL)) return 0;
        if (encode_expanded_quant_f16(rec, xb, wb, weightOffset, ob, M, K, N, qtype, ordinaryCache)) return 0;
    }
    // Larger windows and shapes that miss the short matrix kernel can use expansion.
    if (dense_quant_prefill_eligible(M, K, N, qtype) &&
        encode_expanded_quant_f16(rec, xb, wb, weightOffset, ob, M, K, N, qtype, ordinaryCache)) return 0;
    if ((qtype == 12 || qtype == 14) && cooperative && encode_short_quant_matrix(rec, nil, xb, wb, weightOffset, ob, M, K, N, qtype)) return 0;
    // Prompt-processing path: expand the weight once into scratch, then a dense GEMM.
    if (q4k_dq_gemm_eligible(M, K, N, qtype)) {
        size_t need = (size_t)K * (size_t)N * sizeof(float);
        id<MTLBuffer> scratch = dq_scratch(need);
        if (scratch != nil) {
            if (mtl_recorder_dequant_qk(rec, wbuf, weightOffset, (__bridge void*)scratch, K, N, qtype) == 0 &&
                mtl_recorder_matmul(rec, xh, (__bridge void*)scratch, oh, M, K, N, 0) == 0) {
                return 0;
            }
        }
        // fall through to the quant kernel if either step could not be recorded
    }
    // Matrix-unit prototype (disabled by default; see the note on gQ4KMMEnabled).
    if (q4k_mm_eligible(M, K, qtype)) {
        id<MTLComputeCommandEncoder> me = recorder_compute_encoder(rec, @"qmatmul.q4_k.matrix_unit");
        [me setComputePipelineState:gQ4KMM];
        [me setBuffer:xb offset:0 atIndex:0];
        [me setBuffer:wb offset:weightOffset atIndex:1];
        [me setBuffer:ob offset:0 atIndex:2];
        [me setBytes:P length:sizeof(P) atIndex:3];
        [me dispatchThreadgroups:MTLSizeMake((N + 31)/32, (M + 31)/32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        recorder_end_compute_encoder(rec, me);
        return 0;
    }
    if (qtype == 8 && M > 1 && gridRows == 1) profileLabel = @"qmatmul.q8_0.rows";
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, profileLabel);
    [enc setComputePipelineState:pipe];
    [enc setBuffer:xb offset:0 atIndex:0];
    [enc setBuffer:wb offset:weightOffset atIndex:1];
    [enc setBuffer:ob offset:0 atIndex:2];
    [enc setBytes:P length:sizeof(P) atIndex:3];
    if (iqGrid != nil) [enc setBuffer:iqGrid offset:0 atIndex:4];
    if (cooperative) {
        [enc dispatchThreadgroups:MTLSizeMake((N + coopRows - 1)/coopRows, gridRows, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else {
        int total = M * N;
        NSUInteger tg = pipe.maxTotalThreadsPerThreadgroup;
        if ((NSUInteger)total < tg) tg = (NSUInteger)total;
        [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

// Q4_K quantized matmul: one thread per output (mi,ni) streams the ni-th weight row's K/256
// Q4_K super-blocks (144 B: f16 d, f16 dmin, scales[12], qs[128]), dequantizing in-kernel.
// Asymmetric affine y = d·sc6·nibble − dmin·min6; the 6-bit scale/min per 32-element sub-block
// come from the get_scale_min_k4 bit splice. Traversal mirrors dequantize_row_q4_K exactly:
// for each of 4 pairs, the low nibbles of 32 qs bytes give sub-block is+0, the high nibbles is+1.
static NSString* const kQMatMulQ4KSource =
    @"#include <metal_stdlib>\n"
     "#include <metal_simdgroup>\n"
     "using namespace metal;\n"
     "struct block_q4_K { half d; half dmin; uchar scales[12]; uchar qs[128]; };\n"
     "kernel void qmatmul_q4k(device const float* X [[buffer(0)]],\n"
     "                        device const uchar* W [[buffer(1)]],\n"
     "                        device float* O [[buffer(2)]],\n"
     "                        constant int* P [[buffer(3)]],\n"
     "                        uint gid [[thread_position_in_grid]]) {\n"
     "  int M=P[0], K=P[1], N=P[2];\n"
     "  if ((int)gid >= M*N) return;\n"
     "  int mi=gid/N, ni=gid%N;\n"
     "  int nsb=K/256; int rowBytes=nsb*144; int rowOff=ni*rowBytes;\n"
     "  float acc=0.0f;\n"
     "  for (int sb=0; sb<nsb; sb++){\n"
     "    int base=rowOff+sb*144;\n"
     "    ushort dr=(ushort)W[base] | ((ushort)W[base+1]<<8);\n"
     "    ushort dmr=(ushort)W[base+2] | ((ushort)W[base+3]<<8);\n"
     "    float d=float(as_type<half>(dr)); float dmin=float(as_type<half>(dmr));\n"
     "    int sbase=base+4; int qbase=base+16;\n"
     "    for (int pr=0; pr<4; pr++){\n"
     "      for (int hf=0; hf<2; hf++){\n"
     "        int is=pr*2+hf; int sc, mn;\n"
     "        if (is<4){ sc=W[sbase+is]&63; mn=W[sbase+is+4]&63; }\n"
     "        else { sc=(W[sbase+is+4]&0xF)|((W[sbase+is-4]>>6)<<4); mn=(W[sbase+is+4]>>4)|((W[sbase+is]>>6)<<4); }\n"
     "        float dl=d*(float)sc, ml=dmin*(float)mn;\n"
     "        int qb=qbase+pr*32; int xk=mi*K + sb*256 + pr*64 + hf*32;\n"
     "        for (int l=0; l<32; l++){ uchar qbyte=W[qb+l]; int nib=(hf==0)?(qbyte&0xF):(qbyte>>4); acc += X[xk+l]*(dl*(float)nib - ml); }\n"
     "      }\n"
     "    }\n"
     "  }\n"
     "  O[mi*N+ni]=acc;\n"
     "}\n"
     "template<bool packed512=false>\n"
     "inline float2 q4k_dot_rows(device const float* y, device const uchar* W,\n"
     "                            int K, int N, int firstRow, ushort lane) {\n"
     "  constexpr short rowsPerSimd=2;\n"
     "  constexpr ushort mask1=0x3f3f, mask2=0x0f0f, mask3=0xc0c0;\n"
     "  if (firstRow>=N) return float2(0);\n"
     "  int nb=packed512 ? 2 : K/256, rowBytes=nb*144;\n"
     "  short ix=(packed512 ? lane%16 : lane)/8, it=lane%8, iq=it/4, ir=it%4;\n"
     "  device const block_q4_K* weights=(device const block_q4_K*)(W+firstRow*rowBytes);\n"
     "  device const float* y4=y+ix*256+64*iq+8*ir;\n"
     "  float yl[16], yh[16], sums[rowsPerSimd]={0.0f,0.0f}; ushort sc16[4];\n"
     "  thread const uchar* sc8=(thread const uchar*)sc16;\n"
     "  for(int ib=ix;ib<nb;ib+=4){ float4 sumy=float4(0.0f);\n"
     "    #pragma clang loop unroll(full)\n"
     "    for(short i=0;i<8;i++){ yl[i]=y4[i]; sumy[0]+=yl[i]; yl[i+8]=y4[i+32]; sumy[1]+=yl[i+8];\n"
     "      yh[i]=y4[i+128]; sumy[2]+=yh[i]; yh[i+8]=y4[i+160]; sumy[3]+=yh[i+8]; }\n"
     "    device const ushort* sc=(device const ushort*)weights[ib].scales+iq;\n"
     "    device const ushort* q1=(device const ushort*)weights[ib].qs+16*iq+4*ir;\n"
     "    device const half* dh=&weights[ib].d;\n"
     "    #pragma clang loop unroll(full)\n"
     "    for(short row=0;row<rowsPerSimd;row++){\n"
     "      if(firstRow+row>=N) break;\n"
     "      sc16[0]=sc[0]&mask1; sc16[1]=sc[2]&mask1;\n"
     "      sc16[2]=((sc[4]>>0)&mask2)|((sc[0]&mask3)>>2);\n"
     "      sc16[3]=((sc[4]>>4)&mask2)|((sc[2]&mask3)>>2);\n"
     "      device const ushort* q2=q1+32; float4 acc1=float4(0.0f), acc2=float4(0.0f);\n"
     "      #pragma clang loop unroll(full)\n"
     "      for(short i=0;i<4;i++){\n"
     "        acc1[0]+=yl[2*i+0]*(q1[i]&0x000f); acc1[1]+=yl[2*i+1]*(q1[i]&0x0f00);\n"
     "        acc1[2]+=yl[2*i+8]*(q1[i]&0x00f0); acc1[3]+=yl[2*i+9]*(q1[i]&0xf000);\n"
     "        acc2[0]+=yh[2*i+0]*(q2[i]&0x000f); acc2[1]+=yh[2*i+1]*(q2[i]&0x0f00);\n"
     "        acc2[2]+=yh[2*i+8]*(q2[i]&0x00f0); acc2[3]+=yh[2*i+9]*(q2[i]&0xf000); }\n"
     "      sums[row]+=dh[0]*((acc1[0]+acc1[1]/256.0f)*sc8[0]+(acc1[2]+acc1[3]/256.0f)*sc8[1]/16.0f+\n"
     "        (acc2[0]+acc2[1]/256.0f)*sc8[4]+(acc2[2]+acc2[3]/256.0f)*sc8[5]/16.0f)-\n"
     "        dh[1]*(sumy[0]*sc8[2]+sumy[1]*sc8[3]+sumy[2]*sc8[6]+sumy[3]*sc8[7]);\n"
     "      q1+=rowBytes/2; sc+=rowBytes/2; dh+=rowBytes/2;\n"
     "    }\n"
     "    y4+=4*256;\n"
     "  }\n"
     // Each half uses the same ascending shuffle tree as simd_sum on M2.
     "  if(packed512) {\n"
     "    float2 sum=float2(sums[0],sums[1]);\n"
     "    for(ushort mask=1;mask<16;mask*=2) sum+=simd_shuffle_xor(sum,mask);\n"
     "    return sum;\n"
     "  }\n"
     "  return float2(simd_sum(sums[0]),simd_sum(sums[1]));\n"
     "}\n"
     // Two Q4_K superblocks need sixteen lanes. Each half computes two
     // output channels, so a group of two SIMD groups writes eight channels.
     "kernel void qmatmul_q4k_down512(device const float* X [[buffer(0)]],\n"
     "    device const uchar* W [[buffer(1)]], device float* O [[buffer(3)]],\n"
     "    device const uint* expert [[buffer(4)]], constant uint* P [[buffer(5)]],\n"
     "    uint2 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],\n"
     "    ushort simd [[simdgroup_index_in_threadgroup]]) {\n"
     "  uint N=P[1], slot=group.y, col=8*group.x+4*simd+2*(lane/16);\n"
     "  constexpr uint K=512;\n"
     "  ulong stride=ulong(N)*2*144;\n"
     "  float2 sum=q4k_dot_rows<true>(X+ulong(slot)*K,W+stride*expert[slot],K,N,col,lane);\n"
     "  if(lane%16==0) { O[ulong(slot)*N+col]=sum.x; O[ulong(slot)*N+col+1]=sum.y; }\n"
     "}\n"
     "kernel void qmatmul_q4k_cooperative(device const float* X [[buffer(0)]],\n"
     "    device const uchar* W [[buffer(1)]], device float* O [[buffer(2)]],\n"
     "    constant int* P [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],\n"
     "    ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {\n"
     "  int M=P[0], K=P[1], N=P[2], row=(int)group.y;\n"
     "  if (row>=M) return;\n"
     "  int col=4*(int)group.x+2*simd;\n"
     "  float2 sum=q4k_dot_rows(X+row*K,W,K,N,col,lane);\n"
     "  if(lane==0){ if(col<N) O[row*N+col]=sum.x; if(col+1<N) O[row*N+col+1]=sum.y; }\n"
     "}\n"
     "kernel void qmatmul_q4k_indexed(device const float* X [[buffer(0)]],\n"
     "    device const uchar* W [[buffer(1)]], device const uchar* up [[buffer(2)]],\n"
     "    device float* O [[buffer(3)]], device const uint* expert [[buffer(4)]],\n"
     "    constant uint* P [[buffer(5)]], uint2 group [[threadgroup_position_in_grid]],\n"
     "    ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {\n"
     "  threadgroup float2 projectedUp;\n"
     "  uint K=P[0], N=P[1], topK=P[2], pair=P[3], slot=group.y;\n"
     "  uint col=pair ? 2*group.x : 4*group.x+2*simd;\n"
     "  device const uchar* bank=pair && simd==1 ? up : W;\n"
     "  ulong stride=ulong(K/256)*N*144;\n"
     "  float2 sum=q4k_dot_rows(X+ulong(pair?slot/topK:slot)*K,bank+stride*expert[slot],K,N,col,lane);\n"
     "  // One SIMD group computes gate, the other computes up for the same two features.\n"
     "  if(pair) {\n"
     "    if(simd==1 && lane==0) projectedUp=sum;\n"
     "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "    if(simd==0 && lane==0) {\n"
     "      sum=(sum/(1.0f+exp(-sum)))*projectedUp;\n"
     "      O[ulong(slot)*N+col]=sum.x; O[ulong(slot)*N+col+1]=sum.y;\n"
     "    }\n"
     "  } else if(lane==0) { O[ulong(slot)*N+col]=sum.x; O[ulong(slot)*N+col+1]=sum.y; }\n"
     "}\n";

static id<MTLComputePipelineState> gQMatMulQ4K = nil;
static id<MTLComputePipelineState> gQMatMulQ4KCooperative = nil;
static id<MTLLibrary> gQMatMulQ4KLibrary;
static int gQMatMulQ2KUseCooperative = 1;
static int gQMatMulQ2KCooperativeSupported = 0;
static int gQMatMulQ3KUseCooperative = 1;
static int gQMatMulQ3KCooperativeSupported = 0;
static int gQMatMulQ4KUseCooperative = 1;
static int gQMatMulQ4KCooperativeSupported = 0;
static int gQMatMulQ5KUseCooperative = 1;
static int gQMatMulQ5KCooperativeSupported = 0;
static int gQMatMulQ5KUseWideLoad = 1;
static int gQMatMulQ5KWideLoadSupported = 0;
static int64_t gQ5KWideMinElements = 2048LL * 3072;

// Add the epilogue only to the per-format libraries. The mixed QKV
// library combines the two base sources.
static NSString *kquant_residual_source(NSString *base, NSString *dot) {
    return [NSString stringWithFormat:
        @"%@\n"
         "kernel void qmatmul_residual(device const float *x [[buffer(0)]],\n"
         "    device const uchar *w [[buffer(1)]], device float *residual [[buffer(2)]],\n"
         "    constant int *shape [[buffer(3)]], uint group [[threadgroup_position_in_grid]],\n"
         "    ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {\n"
         "  int k=shape[0], n=shape[1], col=4*(int)group+2*simd;\n"
         "  float2 sum=%@(x,w,k,n,col,lane);\n"
         "  if(lane==0) {\n"
         "    if(col<n) residual[col]+=sum.x;\n"
         "    if(col+1<n) residual[col+1]+=sum.y;\n"
         "  }\n"
         "}\n", base, dot];
}

static int ensure_qmatmul_q4k(void) {
    if (gQMatMulQ4K != nil) return 0;
    NSError* err = nil;
    NSString *source = kquant_residual_source(kQMatMulQ4KSource, @"q4k_dot_rows");
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:source options:nil error:&err];
    if (lib == nil) return -6;
    gQMatMulQ4KLibrary = lib;
    id<MTLFunction> fn = [lib newFunctionWithName:@"qmatmul_q4k"];
    if (fn == nil) return -6;
    gQMatMulQ4K = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    id<MTLFunction> coop = [lib newFunctionWithName:@"qmatmul_q4k_cooperative"];
    if (coop != nil) {
        gQMatMulQ4KCooperative = [gDevice newComputePipelineStateWithFunction:coop error:&err];
        gQMatMulQ4KCooperativeSupported = gQMatMulQ4KCooperative != nil &&
            gQMatMulQ4KCooperative.threadExecutionWidth == 32 &&
            gQMatMulQ4KCooperative.maxTotalThreadsPerThreadgroup >= 64;
    }
    return gQMatMulQ4K != nil ? 0 : -6;
}

int mtl_q4k_cooperative_set(int on) {
    int prev = gQMatMulQ4KUseCooperative;
    gQMatMulQ4KUseCooperative = on ? 1 : 0;
    return prev;
}

static int q4k_cooperative_enabled(void) {
    return gQMatMulQ4KUseCooperative && gQMatMulQ4KCooperativeSupported;
}

int mtl_qmatmul_q4k(const float* X, const unsigned char* W, float* O, int M, int K, int N) {
    if (ensure_init() != 0) return -1;
    if (ensure_qmatmul_q4k() != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        int nsb = K / 256;
        size_t xLen = (size_t)M * K * sizeof(float);
        size_t wLen = (size_t)N * nsb * 144;
        size_t oLen = (size_t)M * N * sizeof(float);

        id<MTLBuffer> xb = pool_in(X, xLen);
        id<MTLBuffer> wb = pool_in(W, wLen);
        id<MTLBuffer> ob = pool_buf(oLen);
        int P[3] = {M, K, N};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        if (xb == nil || wb == nil || ob == nil || pb == nil) return -2;

        const int cooperative = M <= gCoopMaxM && q4k_cooperative_enabled();
        id<MTLComputePipelineState> pipe = cooperative ? gQMatMulQ4KCooperative : gQMatMulQ4K;
        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pipe];
        [enc setBuffer:xb offset:0 atIndex:0];
        [enc setBuffer:wb offset:0 atIndex:1];
        [enc setBuffer:ob offset:0 atIndex:2];
        [enc setBuffer:pb offset:0 atIndex:3];
        if (cooperative) {
            [enc dispatchThreadgroups:MTLSizeMake((N + 3)/4, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            int total = M * N;
            NSUInteger tg = pipe.maxTotalThreadsPerThreadgroup;
            if ((NSUInteger)total < tg) tg = (NSUInteger)total;
            [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(O, ob.contents, oLen);
        return 0;
    }
}

// Q6_K quantized matmul: one thread per output (mi,ni) streams the ni-th weight row's K/256
// Q6_K super-blocks (210 B: ql[128], qh[64], scales[16] int8, f16 d), dequantizing in-kernel.
// SYMMETRIC y = d·scale·(q6−32); the 6-bit quant is assembled from a ql nibble + 2 qh high
// bits, the scale is a signed int8 per 16-element sub-block. Traversal mirrors
// dequantize_row_q6_K exactly (two 128-groups, four quants per l with scale indices +0/2/4/6).
static NSString* const kQMatMulQ6KSource =
    @"#include <metal_stdlib>\n"
     "#include <metal_simdgroup>\n"
     "using namespace metal;\n"
     "struct block_q6_K { uchar ql[128]; uchar qh[64]; char scales[16]; half d; };\n"
     "kernel void qmatmul_q6k(device const float* X [[buffer(0)]],\n"
     "                        device const uchar* W [[buffer(1)]],\n"
     "                        device float* O [[buffer(2)]],\n"
     "                        constant int* P [[buffer(3)]],\n"
     "                        uint gid [[thread_position_in_grid]]) {\n"
     "  int M=P[0], K=P[1], N=P[2];\n"
     "  if ((int)gid >= M*N) return;\n"
     "  int mi=gid/N, ni=gid%N;\n"
     "  int nsb=K/256; int rowBytes=nsb*210; int rowOff=ni*rowBytes;\n"
     "  float acc=0.0f;\n"
     "  for (int sb=0; sb<nsb; sb++){\n"
     "    int base=rowOff+sb*210;\n"
     "    int qlB=base; int qhB=base+128; int scB=base+192;\n"
     "    ushort dr=(ushort)W[base+208] | ((ushort)W[base+209]<<8);\n"
     "    float d=float(as_type<half>(dr));\n"
     "    for (int grp=0; grp<2; grp++){\n"
     "      int qlo=grp*64, qho=grp*32, sco=grp*8; int xk=mi*K + sb*256 + grp*128;\n"
     "      for (int l=0; l<32; l++){\n"
     "        int is=l/16;\n"
     "        int q1=(W[qlB+qlo+l]&0xF) | ((W[qhB+qho+l]&3)<<4);\n"
     "        int q2=(W[qlB+qlo+l+32]&0xF) | (((W[qhB+qho+l]>>2)&3)<<4);\n"
     "        int q3=(W[qlB+qlo+l]>>4) | (((W[qhB+qho+l]>>4)&3)<<4);\n"
     "        int q4=(W[qlB+qlo+l+32]>>4) | (((W[qhB+qho+l]>>6)&3)<<4);\n"
     "        float s0=(float)((char)W[scB+sco+is+0]), s2=(float)((char)W[scB+sco+is+2]);\n"
     "        float s4=(float)((char)W[scB+sco+is+4]), s6=(float)((char)W[scB+sco+is+6]);\n"
     "        acc += X[xk+l]    * d*s0*(float)(q1-32);\n"
     "        acc += X[xk+l+32] * d*s2*(float)(q2-32);\n"
     "        acc += X[xk+l+64] * d*s4*(float)(q3-32);\n"
     "        acc += X[xk+l+96] * d*s6*(float)(q4-32);\n"
     "      }\n"
     "    }\n"
     "  }\n"
     "  O[mi*N+ni]=acc;\n"
     "}\n"
     "template<int fixedBlocks>\n"
     "inline float2 q6k_dot_rows(device const float* yBase, device const uchar* W,\n"
     "                            int K, int N, int firstRow, ushort lane) {\n"
     "  constexpr short rowsPerSimd=2;\n"
     "  constexpr uchar mask1=0x03, mask2=0x0c, mask3=0x30, mask4=0xc0;\n"
     "  if (firstRow>=N) return float2(0);\n"
     "  int nb=fixedBlocks ? fixedBlocks : K/256, rowBytes=nb*210;\n"
     "  short tid=lane/2, ix=lane%2, ip=tid/8, il=tid%8, l0=4*il;\n"
     "  short scaleOffset=8*ip+l0/16, yOffset=128*ip+l0;\n"
     "  short qLowOffset=64*ip+l0, qHighOffset=32*ip+l0;\n"
     "  device const block_q6_K* weights=(device const block_q6_K*)(W+firstRow*rowBytes);\n"
     "  device const float* input=yBase; float sums[rowsPerSimd]={0.0f,0.0f};\n"
     "  for(int ib=ix;ib<nb;ib+=2){\n"
     "    device const uchar* q1=weights[ib].ql+qLowOffset; device const uchar* q2=q1+32;\n"
     "    device const uchar* qh=weights[ib].qh+qHighOffset;\n"
     "    device const char* sc=weights[ib].scales+scaleOffset; device const half* dh=&weights[ib].d;\n"
     "    device const float* y=input+ib*256+yOffset; float yl[16];\n"
     "    for(short l=0;l<4;l++){ yl[4*l+0]=y[l]; yl[4*l+1]=y[l+32];\n"
     "      yl[4*l+2]=y[l+64]; yl[4*l+3]=y[l+96]; }\n"
     "    for(short row=0;row<rowsPerSimd&&firstRow+row<N;row++){ float4 partial=float4(0.0f);\n"
     "      for(short l=0;l<4;l++){\n"
     "        partial[0]+=yl[4*l+0]*((int)((q1[l]&0x0f)|((qh[l]&mask1)<<4))-32);\n"
     "        partial[1]+=yl[4*l+1]*((int)((q2[l]&0x0f)|((qh[l]&mask2)<<2))-32);\n"
     "        partial[2]+=yl[4*l+2]*((int)((q1[l]>>4)|((qh[l]&mask3)<<0))-32);\n"
     "        partial[3]+=yl[4*l+3]*((int)((q2[l]>>4)|((qh[l]&mask4)>>2))-32); }\n"
     "      sums[row]+=float(dh[0])*(partial[0]*float(sc[0])+partial[1]*float(sc[2])+\n"
     "        partial[2]*float(sc[4])+partial[3]*float(sc[6]));\n"
     "      q1+=rowBytes; q2+=rowBytes; qh+=rowBytes; sc+=rowBytes; dh+=rowBytes/2;\n"
     "    }\n"
     "  }\n"
     "  return float2(simd_sum(sums[0]),simd_sum(sums[1]));\n"
     "}\n"
     "kernel void qmatmul_q6k_cooperative(device const float* X [[buffer(0)]],\n"
     "    device const uchar* W [[buffer(1)]], device float* O [[buffer(2)]],\n"
     "    constant int* P [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],\n"
     "    ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {\n"
     "  int M=P[0], K=P[1], N=P[2], row=(int)group.y;\n"
     "  if (row>=M) return;\n"
     "  int col=4*(int)group.x+2*simd;\n"
     "  float2 sum=q6k_dot_rows<0>(X+row*K,W,K,N,col,lane);\n"
     "  if(lane==0){ if(col<N) O[row*N+col]=sum.x; if(col+1<N) O[row*N+col+1]=sum.y; }\n"
     "}\n"
     "kernel void qmatmul_q6k_indexed(device const float* X [[buffer(0)]],\n"
     "    device const uchar* W [[buffer(1)]], device const uchar* up [[buffer(2)]],\n"
     "    device float* O [[buffer(3)]], device const uint* expert [[buffer(4)]],\n"
     "    constant uint* P [[buffer(5)]], uint2 group [[threadgroup_position_in_grid]],\n"
     "    ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {\n"
     "  threadgroup float2 projectedUp;\n"
     "  uint K=P[0], N=P[1], topK=P[2], pair=P[3], slot=group.y;\n"
     "  uint col=pair ? 2*group.x : 4*group.x+2*simd;\n"
     "  device const uchar* bank=pair && simd==1 ? up : W;\n"
     "  ulong stride=ulong(K/256)*N*210;\n"
     "  float2 sum=q6k_dot_rows<0>(X+ulong(pair?slot/topK:slot)*K,bank+stride*expert[slot],K,N,col,lane);\n"
     "  // One SIMD group computes gate, the other computes up for the same two features.\n"
     "  if(pair) {\n"
     "    if(simd==1 && lane==0) projectedUp=sum;\n"
     "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "    if(simd==0 && lane==0) {\n"
     "      sum=(sum/(1.0f+exp(-sum)))*projectedUp;\n"
     "      O[ulong(slot)*N+col]=sum.x; O[ulong(slot)*N+col+1]=sum.y;\n"
     "    }\n"
     "  } else if(lane==0) { O[ulong(slot)*N+col]=sum.x; O[ulong(slot)*N+col+1]=sum.y; }\n"
     "}\n"
     "kernel void qmatmul_q6k_down768(device const float* X [[buffer(0)]],\n"
     "    device const uchar* W [[buffer(1)]], device float* O [[buffer(3)]],\n"
     "    device const uint* expert [[buffer(4)]], constant uint* P [[buffer(5)]],\n"
     "    uint2 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],\n"
     "    ushort simd [[simdgroup_index_in_threadgroup]]) {\n"
     "  uint N=P[1], slot=group.y, col=4*group.x+2*simd;\n"
     "  constexpr uint K=768;\n"
     "  ulong stride=ulong(N)*(K/256)*210;\n"
     "  float2 sum=q6k_dot_rows<3>(X+ulong(slot)*K,W+stride*expert[slot],K,N,col,lane);\n"
     "  if(lane==0) { O[ulong(slot)*N+col]=sum.x; O[ulong(slot)*N+col+1]=sum.y; }\n"
     "}\n";

static NSString* const kMixedQKVDecodeSource =
    @"\nkernel void mixed_qkv_decode(device const float *x [[buffer(0)]],\n"
     "    device const uchar *w0 [[buffer(1)]], device const uchar *w1 [[buffer(2)]],\n"
     "    device const uchar *w2 [[buffer(3)]], device float *out [[buffer(4)]],\n"
     "    constant uint *p [[buffer(5)]], uint group [[threadgroup_position_in_grid]],\n"
     "    ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {\n"
     "  uint col=4*group+2*simd, start=0, end=p[1], kind=0;\n"
     "  device const uchar *w=w0;\n"
     "  if(col>=p[2]) { start=p[2]; end=p[3]; kind=2; w=w2; }\n"
     "  else if(col>=p[1]) { start=p[1]; end=p[2]; kind=1; w=w1; }\n"
     "  uint local=col-start, n=end-start;\n"
     "  float2 sum=(p[4]&(1u<<kind)) ? q6k_dot_rows<0>(x,w,p[0],n,local,lane) : q4k_dot_rows(x,w,p[0],n,local,lane);\n"
     "  if(lane==0) { out[col]=sum.x; out[col+1]=sum.y; }\n"
     "}\n";

static NSString *const kMappedQKVAppendSource =
    @"\nkernel void mapped_qkv_append(device const float *x [[buffer(0)]],\n"
     "    device const uchar *w0 [[buffer(1)]], device const uchar *w1 [[buffer(2)]],\n"
     "    device const uchar *w2 [[buffer(3)]], device float *query [[buffer(4)]],\n"
     "    device const float *inv [[buffer(5)]], device half *keys [[buffer(6)]],\n"
     "    device half *values [[buffer(7)]], constant uint *p [[buffer(8)]],\n"
     "    constant float &posDiv [[buffer(9)]], uint group [[threadgroup_position_in_grid]],\n"
     "    ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {\n"
     "  uint col=4*group+2*simd, start=0, end=p[1], kind=0;\n"
     "  device const uchar *w=w0;\n"
     "  if(col>=p[2]) { start=p[2]; end=p[3]; kind=2; w=w2; }\n"
     "  else if(col>=p[1]) { start=p[1]; end=p[2]; kind=1; w=w1; }\n"
     "  uint local=col-start, n=end-start;\n"
     "  float2 sum=(p[4]&(1u<<kind)) ? q6k_dot_rows<0>(x,w,p[0],n,local,lane) : q4k_dot_rows(x,w,p[0],n,local,lane);\n"
     "  if(lane!=0) return;\n"
     "  if(kind==2) { *((device half2 *)(values+p[7]+local))=half2(sum); return; }\n"
     "  float angle=(float(p[6])/posDiv)*inv[(local%p[5])/2];\n"
     "  float c=cos(angle), s=sin(angle);\n"
     "  float2 rotated(fma(-sum.y,s,sum.x*c),fma(sum.x,s,sum.y*c));\n"
     "  if(kind==0) *((device float2 *)(query+local))=rotated;\n"
     "  else *((device half2 *)(keys+p[7]+local))=half2(rotated);\n"
     "}\n";

static id<MTLComputePipelineState> mixed_qkv_decode_pipeline(bool append) {
    static dispatch_once_t libInit, init[2];
    static id<MTLLibrary> lib;
    static id<MTLComputePipelineState> pipes[2];
    dispatch_once(&libInit, ^{
        if (![gDevice.name hasPrefix:@"Apple M2"]) return;
        NSString *source = [NSString stringWithFormat:@"%@\n%@%@%@", kQMatMulQ4KSource,
                            kQMatMulQ6KSource, kMixedQKVDecodeSource, kMappedQKVAppendSource];
        lib = [gDevice newLibraryWithSource:source options:nil error:NULL];
    });
    dispatch_once(&init[append], ^{
        NSString *name = append ? @"mapped_qkv_append" : @"mixed_qkv_decode";
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        if (fn) pipes[append] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    id<MTLComputePipelineState> pipe = pipes[append];
    return pipe.threadExecutionWidth == 32 && pipe.maxTotalThreadsPerThreadgroup >= 64 ? pipe : nil;
}

int mtl_prepare_mixed_qkv_decode(void) {
    return mixed_qkv_decode_pipeline(false) != nil;
}

static bool encode_mixed_qkv_decode(void *rec, id<MTLBuffer> x, id<MTLBuffer> w0, id<MTLBuffer> w1, id<MTLBuffer> w2,
                                    id<MTLBuffer> out, int k, int n0, int n1, int n2, int qt0, int qt1, int qt2) {
    if (n0 % 4 || n1 % 4 || n2 % 4) return false;
    id<MTLComputePipelineState> pipe = mixed_qkv_decode_pipeline(false);
    if (!pipe) return false;
    uint32_t mask = (qt0 == 14) | ((qt1 == 14) << 1) | ((qt2 == 14) << 2);
    uint32_t shape[] = {k, n0, n0+n1, n0+n1+n2, mask};
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"qmatmul.decode.qkv_mixed");
    [enc setComputePipelineState:pipe];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:w0 offset:0 atIndex:1];
    [enc setBuffer:w1 offset:0 atIndex:2];
    [enc setBuffer:w2 offset:0 atIndex:3];
    [enc setBuffer:out offset:0 atIndex:4];
    [enc setBytes:shape length:sizeof(shape) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(shape[3]/4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return true;
}

int mtl_recorder_mapped_qkv_append(void *rec, void *x,
    void *wq, size_t offQ, void *wk, size_t offK, void *wv, size_t offV,
    void *query, void *inv, void *keys, void *values, int k, int qw, int kvw, int dk,
    int qt, int kt, int vt, int pos, int cacheOff, float posDiv, int barrierBefore) {
    if (!gRoPEF16KVAppendEnabled || k % 256 || qw % 4 || kvw % 4 || (cacheOff & 1)) return 1;
    id<MTLComputePipelineState> pipe = mixed_qkv_decode_pipeline(true);
    if (!pipe) return 1;
    if (barrierBefore) recorder_memory_barrier(rec);
    uint32_t mask = (qt == 14) | ((kt == 14) << 1) | ((vt == 14) << 2);
    uint32_t shape[] = {k, qw, qw+kvw, qw+2*kvw, mask, dk, pos, cacheOff};
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"qmatmul.decode.qkv_append");
    [enc setComputePipelineState:pipe];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)wq offset:offQ atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)wk offset:offK atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)wv offset:offV atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)query offset:0 atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)inv offset:0 atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)keys offset:0 atIndex:6];
    [enc setBuffer:(__bridge id<MTLBuffer>)values offset:0 atIndex:7];
    [enc setBytes:shape length:sizeof(shape) atIndex:8];
    [enc setBytes:&posDiv length:sizeof(posDiv) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(shape[3]/4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

static id<MTLComputePipelineState> gQMatMulQ6K = nil;
static id<MTLComputePipelineState> gQMatMulQ6KCooperative = nil;
static id<MTLLibrary> gQMatMulQ6KLibrary;
static int gQMatMulQ6KUseCooperative = 1;
static int gQMatMulQ6KCooperativeSupported = 0;

static int ensure_qmatmul_q6k(void) {
    if (gQMatMulQ6K != nil) return 0;
    NSError* err = nil;
    NSString *source = kquant_residual_source(kQMatMulQ6KSource, @"q6k_dot_rows<0>");
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:source options:nil error:&err];
    if (lib == nil) return -6;
    gQMatMulQ6KLibrary = lib;
    id<MTLFunction> fn = [lib newFunctionWithName:@"qmatmul_q6k"];
    if (fn == nil) return -6;
    gQMatMulQ6K = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    id<MTLFunction> coop = [lib newFunctionWithName:@"qmatmul_q6k_cooperative"];
    if (coop != nil) {
        gQMatMulQ6KCooperative = [gDevice newComputePipelineStateWithFunction:coop error:&err];
        gQMatMulQ6KCooperativeSupported = gQMatMulQ6KCooperative != nil &&
            gQMatMulQ6KCooperative.threadExecutionWidth == 32 &&
            gQMatMulQ6KCooperative.maxTotalThreadsPerThreadgroup >= 64;
    }
    return gQMatMulQ6K != nil ? 0 : -6;
}

int mtl_q6k_cooperative_set(int on) {
    int prev = gQMatMulQ6KUseCooperative;
    gQMatMulQ6KUseCooperative = on ? 1 : 0;
    return prev;
}

static int q6k_cooperative_enabled(void) {
    return gQMatMulQ6KUseCooperative && gQMatMulQ6KCooperativeSupported;
}

static id<MTLComputePipelineState> kquant_residual_pipeline(bool q6) {
    static dispatch_once_t init[2];
    static id<MTLComputePipelineState> pipelines[2];
    dispatch_once(&init[q6], ^{
        id<MTLLibrary> lib = q6 ? gQMatMulQ6KLibrary : gQMatMulQ4KLibrary;
        id<MTLFunction> fn = [lib newFunctionWithName:@"qmatmul_residual"];
        id<MTLComputePipelineState> pipe = fn ? [gDevice newComputePipelineStateWithFunction:fn error:NULL] : nil;
        if (pipe.threadExecutionWidth == 32 && pipe.maxTotalThreadsPerThreadgroup >= 64)
            pipelines[q6] = pipe;
    });
    return pipelines[q6];
}

int mtl_recorder_qmatmul_acc(void* rec, void* xh, void* wbuf, size_t weightOffset, void* oh,
                           int K, int N, int qtype, int barrierBefore) {
    if (rec == NULL || xh == NULL || wbuf == NULL || oh == NULL) return -2;
    if (barrierBefore) recorder_memory_barrier(rec);
    bool q5 = qtype == 13, q6 = qtype == 14;
    if (q5) {
        if (K != 4096 || N != 4096 || ensure_qmatmul_q5k() != 0 ||
            !q5k_wide_load_active(1, K, N)) return 1;
    } else if (qtype == 12) {
        if (ensure_qmatmul_q4k() != 0 || !q4k_cooperative_enabled()) return 1;
    } else if (qtype == 14) {
        if (ensure_qmatmul_q6k() != 0 || !q6k_cooperative_enabled()) return 1;
    } else {
        return 1;
    }
    id<MTLComputePipelineState> pipe = q5 ? gQMatMulQ5KCooperativeWideAcc : kquant_residual_pipeline(q6);
    if (!pipe) return 1;
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec,
        q5 ? @"qmatmul.q5_k.acc" : q6 ? @"qmatmul.q6_k.acc" : @"qmatmul.q4_k.acc");
    int shape[] = {K, N}, q5Shape[] = {1, K, N};
    [enc setComputePipelineState:pipe];
    [enc setBuffer:(__bridge id<MTLBuffer>)xh offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)wbuf offset:weightOffset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)oh offset:0 atIndex:2];
    [enc setBytes:q5 ? q5Shape : shape length:q5 ? sizeof(q5Shape) : sizeof(shape) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(q5 ? (N + 1) / 2 : (N + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

int mtl_qmatmul_q6k(const float* X, const unsigned char* W, float* O, int M, int K, int N) {
    if (ensure_init() != 0) return -1;
    if (ensure_qmatmul_q6k() != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        int nsb = K / 256;
        size_t xLen = (size_t)M * K * sizeof(float);
        size_t wLen = (size_t)N * nsb * 210;
        size_t oLen = (size_t)M * N * sizeof(float);

        id<MTLBuffer> xb = pool_in(X, xLen);
        id<MTLBuffer> wb = pool_in(W, wLen);
        id<MTLBuffer> ob = pool_buf(oLen);
        int P[3] = {M, K, N};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        if (xb == nil || wb == nil || ob == nil || pb == nil) return -2;

        const int cooperative = M <= gCoopMaxM && q6k_cooperative_enabled();
        id<MTLComputePipelineState> pipe = cooperative ? gQMatMulQ6KCooperative : gQMatMulQ6K;
        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pipe];
        [enc setBuffer:xb offset:0 atIndex:0];
        [enc setBuffer:wb offset:0 atIndex:1];
        [enc setBuffer:ob offset:0 atIndex:2];
        [enc setBuffer:pb offset:0 atIndex:3];
        if (cooperative) {
            [enc dispatchThreadgroups:MTLSizeMake((N + 3)/4, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            int total = M * N;
            NSUInteger tg = pipe.maxTotalThreadsPerThreadgroup;
            if ((NSUInteger)total < tg) tg = (NSUInteger)total;
            [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(O, ob.contents, oLen);
        return 0;
    }
}

static NSString *residentMoESource;
static id<MTLLibrary> residentMoELibrary;
static id<MTLComputePipelineState> gMoERoute, gMoEAdd, gMoEGroupInit, gMoEGroup;
static id<MTLComputePipelineState> gQMatMulQ5KIndexed;
static bool gMoEAppleM2;

void mtl_set_resident_moe_source(const char *source, size_t length) {
    residentMoESource = [[NSString alloc] initWithBytes:source length:length encoding:NSUTF8StringEncoding];
}

static bool ensure_resident_moe(void) {
    if (!residentMoESource || ensure_init() != 0) return false;
    static dispatch_once_t init;
    dispatch_once(&init, ^{
        NSError *err = nil;
        id<MTLLibrary> lib = [gDevice newLibraryWithSource:residentMoESource options:nil error:&err];
        residentMoELibrary = lib;
        gMoEAppleM2 = [gDevice.name hasPrefix:@"Apple M2"];
        id<MTLFunction> route = [lib newFunctionWithName:@"route_experts"];
        id<MTLFunction> add = [lib newFunctionWithName:@"accumulate_experts"];
        if (route) gMoERoute = [gDevice newComputePipelineStateWithFunction:route error:&err];
        if (add) gMoEAdd = [gDevice newComputePipelineStateWithFunction:add error:&err];
        id<MTLFunction> groupInit = [lib newFunctionWithName:@"init_expert_groups"];
        id<MTLFunction> group = [lib newFunctionWithName:@"group_experts"];
        if (groupInit) gMoEGroupInit = [gDevice newComputePipelineStateWithFunction:groupInit error:NULL];
        if (group) gMoEGroup = [gDevice newComputePipelineStateWithFunction:group error:NULL];
        if (!gMoERoute || !gMoEAdd)
            fprintf(stderr, "metal: resident MoE unavailable: %s\n", err.localizedDescription.UTF8String ?: "missing kernel");
    });
    return gMoERoute.threadExecutionWidth == 32 && gMoEAdd;
}

static id<MTLComputePipelineState> moe_indexed_pipeline(int qt) {
    if (qt == 13) {
        return ensure_qmatmul_q5k() == 0 ? gQMatMulQ5KIndexed : nil;
    }
    if (qt == 6 || qt == 8) {
        static dispatch_once_t initLegacy[2];
        static id<MTLComputePipelineState> legacy[2];
        bool indexedQ5 = qt == 6;
        dispatch_once(&initLegacy[indexedQ5], ^{
            MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
            [values setConstantValue:&indexedQ5 type:MTLDataTypeBool atIndex:0];
            id<MTLFunction> fn = [residentMoELibrary newFunctionWithName:@"qmatmul_legacy_indexed" constantValues:values error:NULL];
            if (fn) legacy[indexedQ5] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
        });
        return legacy[indexedQ5];
    }
    static dispatch_once_t init[2];
    static id<MTLComputePipelineState> pipelines[2];
    int kind = qt == 12 ? 0 : 1;
    id<MTLLibrary> lib = nil;
    if (qt == 12 && ensure_qmatmul_q4k() == 0) lib = gQMatMulQ4KLibrary;
    if (qt == 14 && ensure_qmatmul_q6k() == 0) lib = gQMatMulQ6KLibrary;
    if (!lib) return nil;
    dispatch_once(&init[kind], ^{
        id<MTLFunction> fn = [lib newFunctionWithName:kind == 0 ? @"qmatmul_q4k_indexed" : @"qmatmul_q6k_indexed"];
        if (fn) pipelines[kind] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    return pipelines[kind];
}

static id<MTLComputePipelineState> moe_down_pipeline(int qt, int hidden, uint32_t *columns) {
    id<MTLComputePipelineState> indexed = moe_indexed_pipeline(qt);
    *columns = 4;
    if (qt == 12 && hidden == 512 && indexed && [gDevice.name hasPrefix:@"Apple M2"]) {
        static dispatch_once_t init512;
        static id<MTLComputePipelineState> down512;
        dispatch_once(&init512, ^{
            id<MTLFunction> fn = [gQMatMulQ4KLibrary newFunctionWithName:@"qmatmul_q4k_down512"];
            if (fn) down512 = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
        });
        if (down512.threadExecutionWidth == 32 && down512.maxTotalThreadsPerThreadgroup >= 64) {
            *columns = 8;
            return down512;
        }
    }
    if (qt != 14 || hidden != 768) return indexed;
    static dispatch_once_t init;
    static id<MTLComputePipelineState> pipe;
    dispatch_once(&init, ^{
        if (![gDevice.name hasPrefix:@"Apple M2"]) return;
        id<MTLFunction> fn = [gQMatMulQ6KLibrary newFunctionWithName:@"qmatmul_q6k_down768"];
        if (fn) pipe = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    return pipe.threadExecutionWidth == 32 && pipe.maxTotalThreadsPerThreadgroup >= 64 ? pipe : indexed;
}

int mtl_resident_moe_available(int gateType, int downType, int hidden) {
    if (!ensure_resident_moe()) return 0;
    id<MTLComputePipelineState> gate = moe_indexed_pipeline(gateType);
    uint32_t columns;
    id<MTLComputePipelineState> down = moe_down_pipeline(downType, hidden, &columns);
    return gate.threadExecutionWidth == 32 && gate.maxTotalThreadsPerThreadgroup >= 64 &&
           down.threadExecutionWidth == 32 && down.maxTotalThreadsPerThreadgroup >= 64;
}

int mtl_recorder_moe_row_axpy(void *rec, void *dst, void *src, void *weights, int rows, int cols, int barrierBefore) {
    if (!ensure_resident_moe()) return -5;
    if (barrierBefore) recorder_memory_barrier(rec);
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"moe.shared.add");
    [enc setComputePipelineState:gMoEAdd];
    [enc setBuffer:(__bridge id<MTLBuffer>)src offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)weights offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)dst offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)weights offset:0 atIndex:3]; // mapping unused
    uint32_t shape[] = {cols, 1, 0};
    [enc setBytes:shape length:sizeof(shape) atIndex:4];
    NSUInteger count = (NSUInteger)rows * cols;
    [enc dispatchThreads:MTLSizeMake(count, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(MIN(count, MIN(256u, gMoEAdd.maxTotalThreadsPerThreadgroup)), 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

static NSUInteger moe_align(NSUInteger bytes) { return (bytes + 255) & ~(NSUInteger)255; }

int mtl_recorder_nvfp4_situ(void *rec, void *xh, void *logitsH, void *dstH,
    void *gateUpH, size_t gateUpOffset, void *downH, size_t downOffset, void *expertsH,
    int rows, int width, int hidden, int experts, int topK, float scale, float beta, float linearBeta,
    int barrierBefore) {
    static dispatch_once_t init;
    static id<MTLComputePipelineState> route, gateUp, down;
    dispatch_once(&init, ^{
        id<MTLLibrary> lib = nvfp4_library();
        id<MTLFunction> r = [lib newFunctionWithName:@"nvfp4_situ_route"];
        id<MTLFunction> g = [lib newFunctionWithName:@"nvfp4_situ_gate_up"];
        id<MTLFunction> d = [lib newFunctionWithName:@"nvfp4_situ_down"];
        if (r) route = [gDevice newComputePipelineStateWithFunction:r error:NULL];
        if (g) gateUp = [gDevice newComputePipelineStateWithFunction:g error:NULL];
        if (d) down = [gDevice newComputePipelineStateWithFunction:d error:NULL];
    });
    if (route.threadExecutionWidth != 32 || gateUp.threadExecutionWidth != 32 || down.threadExecutionWidth != 32 ||
        route.maxTotalThreadsPerThreadgroup < 32 || gateUp.maxTotalThreadsPerThreadgroup < 64 || down.maxTotalThreadsPerThreadgroup < 64) return -5;

    NSUInteger slots = (NSUInteger)rows * topK;
    NSUInteger routeBytes = moe_align(slots * 2 * sizeof(uint32_t));
    id<MTLBuffer> scratch = recorder_prefill_scratch(rec, M2MoE, routeBytes + slots * hidden * sizeof(float));
    if (!scratch) return -6;
    struct { uint32_t width, hidden, experts, topK; float scale, beta, linearBeta; } params = {
        width, hidden, experts, topK, scale, beta, linearBeta
    };
    id<MTLBuffer> parameters = (__bridge id<MTLBuffer>)expertsH;
    if (barrierBefore) recorder_memory_barrier(rec);
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"moe.nvfp4.situ.route");
    [enc setComputePipelineState:route];
    [enc setBuffer:(__bridge id<MTLBuffer>)logitsH offset:0 atIndex:0];
    [enc setBuffer:parameters offset:0 atIndex:1];
    [enc setBuffer:scratch offset:0 atIndex:2];
    [enc setBytes:&params length:sizeof(params) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    recorder_end_compute_encoder(rec, enc);

    recorder_memory_barrier(rec);
    enc = recorder_compute_encoder(rec, @"moe.nvfp4.situ.gate_up");
    [enc setComputePipelineState:gateUp];
    [enc setBuffer:(__bridge id<MTLBuffer>)xh offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)gateUpH offset:gateUpOffset atIndex:1];
    [enc setBuffer:parameters offset:0 atIndex:2];
    [enc setBuffer:scratch offset:0 atIndex:3];
    [enc setBuffer:scratch offset:routeBytes atIndex:4];
    [enc setBytes:&params length:sizeof(params) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((hidden+1)/2, slots, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    recorder_end_compute_encoder(rec, enc);

    recorder_memory_barrier(rec);
    enc = recorder_compute_encoder(rec, @"moe.nvfp4.situ.down");
    [enc setComputePipelineState:down];
    [enc setBuffer:scratch offset:routeBytes atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)downH offset:downOffset atIndex:1];
    [enc setBuffer:scratch offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)dstH offset:0 atIndex:3];
    [enc setBytes:&params length:sizeof(params) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((width+1)/2, rows, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

static void encode_indexed_experts(void *rec, id<MTLComputePipelineState> pipe,
                                   id<MTLBuffer> src, NSUInteger srcOff,
                                   id<MTLBuffer> weight, NSUInteger weightOff,
                                   id<MTLBuffer> up, NSUInteger upOff,
                                   id<MTLBuffer> dst, NSUInteger dstOff,
                                   id<MTLBuffer> scratch, NSUInteger slots,
                                   uint32_t k, uint32_t n, uint32_t topK, uint32_t columns) {
    uint32_t pair = up != nil;
    uint32_t shape[] = {k, n, topK, pair};
    recorder_memory_barrier(rec);
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, pair ? @"moe.gate_up" : @"moe.down");
    [enc setComputePipelineState:pipe];
    [enc setBuffer:src offset:srcOff atIndex:0];
    [enc setBuffer:weight offset:weightOff atIndex:1];
    [enc setBuffer:up ?: weight offset:pair ? upOff : weightOff atIndex:2];
    [enc setBuffer:dst offset:dstOff atIndex:3];
    [enc setBuffer:scratch offset:0 atIndex:4];
    [enc setBytes:shape length:sizeof(shape) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(n/columns, slots, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
}

static void encode_grouped_experts(void *rec, id<MTLBuffer> input, NSUInteger inputOffset,
                                   id<MTLBuffer> weight, NSUInteger weightOff, id<MTLBuffer> scratch,
                                   NSUInteger dstOffset, NSUInteger tokens, NSUInteger tiles,
                                   NSUInteger grid, int k, int n, ExpertPass pass, id<MTLComputePipelineState> pipe) {
    recorder_memory_barrier(rec);
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"moe.grouped_mm");
    int shape[] = {k, n, pass};
    [enc setComputePipelineState:pipe];
    [enc setBuffer:input offset:inputOffset atIndex:0];
    [enc setBuffer:weight offset:weightOff atIndex:1];
    [enc setBuffer:scratch offset:dstOffset atIndex:2];
    [enc setBytes:shape length:sizeof(shape) atIndex:3];
    [enc setBuffer:scratch offset:tokens atIndex:4];
    [enc setBuffer:scratch offset:tiles atIndex:5];
    [enc dispatchThreadgroupsWithIndirectBuffer:scratch indirectBufferOffset:grid
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
}

int mtl_recorder_moe_add(void *rec, void *xh, void *logitsH, void *dstH,
                        void *gateH, size_t gateOffset, void *upH, size_t upOffset, void *downH, size_t downOffset,
                        int rows, int dim, int hidden, int experts, int topK, int gateType, int downType,
                        int raw, float scale, int barrierBefore) {
    if (!mtl_resident_moe_available(gateType, downType, hidden)) return -5;
    NSUInteger slots = (NSUInteger)rows * topK, hiddenCount = slots * hidden;
    // These expert geometries benefit from grouping even
    // when only a few rows select each expert.
    bool qwen30 = gMoEAppleM2 && topK == 8 && dim == 2048 && experts == 128 && hidden == 768;
    bool qwen35 = gMoEAppleM2 && topK == 8 && dim == 2048 && experts == 256 && hidden == 512 && downType == 13;
    bool deepseek = gMoEAppleM2 && topK == 6 && experts == 64 && dim == 2048 && hidden == 1408;
    NSUInteger minimum = qwen30 ? 2 : qwen35 ? 4 : deepseek ? 3 : 8;
    bool canGroup = rows >= 32 && slots >= minimum * experts && gateType == 12 && dim % 64 == 0 && hidden % 64 == 0 &&
                    gMoEGroupInit && gMoEGroup.threadExecutionWidth == 32;
    bool compact = (qwen30 || qwen35 || deepseek) && rows < 256;
    id<MTLComputePipelineState> downPipe = canGroup ? expert_projection_pipeline(downType, compact) : nil;
    id<MTLComputePipelineState> gatePipe = downPipe ? expert_projection_pipeline(gateType, compact) : nil;
    bool grouped = gatePipe != nil;
    NSUInteger factors = moe_align(slots * sizeof(float));
    NSUInteger active = 2 * factors;
    NSUInteger result = active + moe_align(hiddenCount * sizeof(float));
    NSUInteger tokens = result + moe_align(slots * dim * sizeof(float));
    NSUInteger mapping = grouped ? tokens + factors : 0;
    NSUInteger tiles = mapping + factors;
    NSUInteger tileCapacity = (slots + 31)/32 + experts;
    NSUInteger groupState = tiles + moe_align(tileCapacity * 3 * sizeof(uint32_t));
    id<MTLBuffer> scratch = recorder_prefill_scratch(rec, M2MoE,
        grouped ? groupState + 7 * sizeof(uint32_t) : tokens);
    if (!scratch) return -6;
    if (barrierBefore) recorder_memory_barrier(rec);
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"moe.route");
    [enc setComputePipelineState:gMoERoute];
    [enc setBuffer:(__bridge id<MTLBuffer>)logitsH offset:0 atIndex:0];
    [enc setBuffer:scratch offset:0 atIndex:1];
    [enc setBuffer:scratch offset:factors atIndex:2];
    struct { uint32_t experts, topK, raw; float scale; uint32_t preload; } routing = {
        experts, topK, raw, scale, gMoEAppleM2 && (experts == 128 || experts == 256) ? experts / 32 : 0
    };
    [enc setBytes:&routing length:sizeof(routing) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    recorder_end_compute_encoder(rec, enc);

    if (grouped) {
        recorder_memory_barrier(rec);
        enc = recorder_compute_encoder(rec, @"moe.group_init");
        [enc setComputePipelineState:gMoEGroupInit];
        [enc setBuffer:scratch offset:groupState atIndex:0];
        uint32_t gridWidths[] = {hidden/64, dim/64};
        [enc setBytes:gridWidths length:sizeof(gridWidths) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        recorder_end_compute_encoder(rec, enc);
        recorder_memory_barrier(rec);
        enc = recorder_compute_encoder(rec, @"moe.group");
        [enc setComputePipelineState:gMoEGroup];
        [enc setBuffer:scratch offset:0 atIndex:0];
        [enc setBuffer:scratch offset:tokens atIndex:1];
        [enc setBuffer:scratch offset:mapping atIndex:2];
        [enc setBuffer:scratch offset:tiles atIndex:3];
        [enc setBuffer:scratch offset:groupState atIndex:4];
        uint32_t groupParams[] = {(uint32_t)slots, topK};
        [enc setBytes:groupParams length:sizeof(groupParams) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(experts,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        recorder_end_compute_encoder(rec, enc);
        NSUInteger gateGrid = groupState + sizeof(uint32_t), downGrid = groupState + 4*sizeof(uint32_t);
        encode_grouped_experts(rec, (__bridge id<MTLBuffer>)xh, 0, (__bridge id<MTLBuffer>)gateH,
            gateOffset, scratch, active, tokens, tiles, gateGrid, dim, hidden, ExpertGate, gatePipe);
        encode_grouped_experts(rec, (__bridge id<MTLBuffer>)xh, 0, (__bridge id<MTLBuffer>)upH,
            upOffset, scratch, active, tokens, tiles, gateGrid, dim, hidden, ExpertUp, gatePipe);
        encode_grouped_experts(rec, scratch, active, (__bridge id<MTLBuffer>)downH,
            downOffset, scratch, result, tokens, tiles, downGrid, hidden, dim, ExpertDown, downPipe);
    } else {
        encode_indexed_experts(rec, moe_indexed_pipeline(gateType), (__bridge id<MTLBuffer>)xh, 0,
            (__bridge id<MTLBuffer>)gateH, gateOffset, (__bridge id<MTLBuffer>)upH, upOffset,
            scratch, active, scratch, slots, dim, hidden, topK, 2);
        uint32_t columns;
        id<MTLComputePipelineState> indexedDown = moe_down_pipeline(downType, hidden, &columns);
        encode_indexed_experts(rec, indexedDown, scratch, active,
            (__bridge id<MTLBuffer>)downH, downOffset, nil, 0, scratch, result, scratch, slots, hidden, dim, topK, columns);
    }
    recorder_memory_barrier(rec);
    enc = recorder_compute_encoder(rec, @"moe.combine");
    [enc setComputePipelineState:gMoEAdd];
    [enc setBuffer:scratch offset:result atIndex:0];
    [enc setBuffer:scratch offset:factors atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)dstH offset:0 atIndex:2];
    [enc setBuffer:scratch offset:mapping atIndex:3];
    uint32_t dims[] = {dim, topK, grouped};
    [enc setBytes:dims length:sizeof(dims) atIndex:4];
    NSUInteger count = (NSUInteger)rows * dim;
    [enc dispatchThreads:MTLSizeMake(count, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(MIN(count, MIN(256u, gMoEAdd.maxTotalThreadsPerThreadgroup)), 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

// Q5_K quantized matmul: Q4_K's asymmetric-affine kernel plus the qh high-bit plane. Block is
// 176 B (f16 d, f16 dmin, scales[12], qh[32], qs[128]); q5 = nibble | (qh bit)<<4 ∈ [0,31], and
// per pair pr the low-nibble sub-block uses qh bit u1=1<<2pr, the high-nibble uses u2=2<<2pr.
static NSString* const kQMatMulQ5KSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void qmatmul_q5k(device const float* X [[buffer(0)]],\n"
     "                        device const uchar* W [[buffer(1)]],\n"
     "                        device float* O [[buffer(2)]],\n"
     "                        constant int* P [[buffer(3)]],\n"
     "                        uint gid [[thread_position_in_grid]]) {\n"
     "  int M=P[0], K=P[1], N=P[2];\n"
     "  if ((int)gid >= M*N) return;\n"
     "  int mi=gid/N, ni=gid%N;\n"
     "  int nsb=K/256; int rowBytes=nsb*176; int rowOff=ni*rowBytes;\n"
     "  float acc=0.0f;\n"
     "  for (int sb=0; sb<nsb; sb++){\n"
     "    int base=rowOff+sb*176;\n"
     "    ushort dr=(ushort)W[base] | ((ushort)W[base+1]<<8);\n"
     "    ushort dmr=(ushort)W[base+2] | ((ushort)W[base+3]<<8);\n"
     "    float d=float(as_type<half>(dr)); float dmin=float(as_type<half>(dmr));\n"
     "    int sbase=base+4; int qhB=base+16; int qsB=base+48;\n"
     "    for (int pr=0; pr<4; pr++){\n"
     "      int u1=1<<(2*pr), u2=2<<(2*pr);\n"
     "      for (int hf=0; hf<2; hf++){\n"
     "        int is=pr*2+hf; int sc, mn;\n"
     "        if (is<4){ sc=W[sbase+is]&63; mn=W[sbase+is+4]&63; }\n"
     "        else { sc=(W[sbase+is+4]&0xF)|((W[sbase+is-4]>>6)<<4); mn=(W[sbase+is+4]>>4)|((W[sbase+is]>>6)<<4); }\n"
     "        float dl=d*(float)sc, ml=dmin*(float)mn; int um=(hf==0)?u1:u2;\n"
     "        int qb=qsB+pr*32; int xk=mi*K + sb*256 + pr*64 + hf*32;\n"
     "        for (int l=0; l<32; l++){ uchar qbyte=W[qb+l]; int nib=(hf==0)?(qbyte&0xF):(qbyte>>4); int hb=(W[qhB+l]&um)?16:0; acc += X[xk+l]*(dl*(float)(nib+hb) - ml); }\n"
     "      }\n"
     "    }\n"
     "  }\n"
     "  O[mi*N+ni]=acc;\n"
     "}\n"
     // Cooperative M=1 variant. The scalar kernel above gives one thread per output
     // row, so at M=1 only N threads have work and each walks all of K — the same
     // occupancy shape the Q4_K/Q6_K cooperative kernels were built to fix (measured
     // 3.41x and 2.69-11.79x there). Here one SIMD group owns one output row and its
     // 32 lanes split the row's K, reducing with simd_sum.
     //
     // The lane split is chosen to line up with Q5_K's scale groups rather than cut
     // across them: element e of a 256-superblock belongs to group (pr,hf) with
     // pr=e/64, hf=(e%64)/32. Giving lane L the eight elements at pr=L/8, hf=(L%8)/4,
     // l in [(L%4)*8, +8) means every lane sits inside ONE (sc,mn) pair, so the
     // per-element arithmetic is byte-for-byte the scalar kernel's — including the
     // qh high-bit plane and its 1<<(2*pr) / 2<<(2*pr) masks. Only the summation
     // order differs (per-lane partials then simd_sum), which is why this is held to
     // the 2e-5 relative bar the Q4_K/Q6_K cooperative kernels use, not bit-identity.
     "kernel void qmatmul_q5k_cooperative(device const float* X [[buffer(0)]],\n"
     "                                    device const uchar* W [[buffer(1)]],\n"
     "                                    device float* O [[buffer(2)]],\n"
     "                                    constant int* P [[buffer(3)]],\n"
     "                                    uint3 group [[threadgroup_position_in_grid]],\n"
     "                                    ushort lane [[thread_index_in_simdgroup]],\n"
     "                                    ushort simdgroup [[simdgroup_index_in_threadgroup]]) {\n"
     "  constexpr short simdgroupsPerThreadgroup=2;\n"
     "  int M=P[0], K=P[1], N=P[2], mi=(int)group.y, nsb=K/256;\n"
     "  int ni=(int)group.x*simdgroupsPerThreadgroup+(int)simdgroup;\n"
     "  if (mi>=M || ni>=N) return;\n"
     "  int rowBytes=nsb*176; int rowOff=ni*rowBytes;\n"
     "  short pr=lane/8, hf=(lane%8)/4, lbase=(lane%4)*8;\n"
     "  int is=pr*2+hf; int um=(hf==0)?(1<<(2*pr)):(2<<(2*pr));\n"
     "  float acc=0.0f;\n"
     "  for (int sb=0; sb<nsb; sb++){\n"
     "    int base=rowOff+sb*176;\n"
     "    ushort dr=(ushort)W[base] | ((ushort)W[base+1]<<8);\n"
     "    ushort dmr=(ushort)W[base+2] | ((ushort)W[base+3]<<8);\n"
     "    float d=float(as_type<half>(dr)); float dmin=float(as_type<half>(dmr));\n"
     "    int sbase=base+4; int qhB=base+16; int qsB=base+48;\n"
     "    int sc, mn;\n"
     "    if (is<4){ sc=W[sbase+is]&63; mn=W[sbase+is+4]&63; }\n"
     "    else { sc=(W[sbase+is+4]&0xF)|((W[sbase+is-4]>>6)<<4); mn=(W[sbase+is+4]>>4)|((W[sbase+is]>>6)<<4); }\n"
     "    float dl=d*(float)sc, ml=dmin*(float)mn;\n"
     "    int qb=qsB+pr*32; int xk=mi*K + sb*256 + pr*64 + hf*32;\n"
     "    for (short l=lbase; l<lbase+8; l++){ uchar qbyte=W[qb+l]; int nib=(hf==0)?(qbyte&0xF):(qbyte>>4);\n"
     "      int hb=(W[qhB+l]&um)?16:0; acc += X[xk+l]*(dl*(float)(nib+hb) - ml); }\n"
     "  }\n"
     "  float total=simd_sum(acc);\n"
     "  if (lane==0) O[mi*N+ni]=total;\n"
     "}\n"
     // Eight lanes decode each superblock. The header occupies one aligned
     // 16-byte load, and each lane reuses its high-bit word across all pairs.
     "constant bool q5Accumulate [[function_constant(0)]];\n"
     "kernel void qmatmul_q5k_cooperative_wide(device const float *X [[buffer(0)]],\n"
     "    device const uchar *W [[buffer(1)]], device float *O [[buffer(2)]],\n"
     "    constant int *P [[buffer(3)]], uint3 group [[threadgroup_position_in_grid]],\n"
     "    ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {\n"
     "    int K=P[1], N=P[2], row=group.y, col=2*group.x+simd;\n"
     "    if (row>=P[0] || col>=N) return;\n"
     "    int blocks=K/256;\n"
     "    int offset=4*(lane%8);\n"
     "    device const uchar *weights=W+ulong(col)*blocks*176;\n"
     "    device const float *input=X+ulong(row)*K+offset;\n"
     "    float4 lowSum=0.0f, highSum=0.0f;\n"
     "    for (int block=lane/8; block<blocks; block+=4) {\n"
     "        device const uchar *w=weights+block*176;\n"
     "        uint4 header=*(device const uint4*)w;\n"
     "        float2 d=float2(as_type<half2>(header.x));\n"
     "        uchar4 scales=as_type<uchar4>(header.y), minima=as_type<uchar4>(header.z);\n"
     "        uchar4 upper=as_type<uchar4>(header.w);\n"
     "        uchar4 highScale=(upper&15)|((scales>>6)<<4);\n"
     "        uchar4 highMin=(upper>>4)|((minima>>6)<<4);\n"
     "        uchar4 lowScale=scales&63, lowMin=minima&63;\n"
     "        device const float4 *x=(device const float4*)(input+block*256);\n"
     "        uint highBits=*(device const uint*)(w+16+offset);\n"
     "        #pragma clang loop unroll(full)\n"
     "        for (ushort pair=0;pair<4;pair++) {\n"
     "            ushort band=2*(pair%2);\n"
     "            uchar4 scale=pair<2 ? lowScale : highScale;\n"
     "            uchar4 minimum=pair<2 ? lowMin : highMin;\n"
     "            float2 low=d*float2(scale[band],minimum[band]);\n"
     "            float2 high=d*float2(scale[band+1],minimum[band+1]);\n"
     "            uint packed=*(device const uint*)(w+48+32*pair+offset);\n"
     "            uint lowNibbles=packed&0x0f0f0f0fu;\n"
     "            uint highNibbles=(packed>>4)&0x0f0f0f0fu;\n"
     "            uint lowPlane=((highBits>>(2*pair))&0x01010101u)<<4;\n"
     "            uint highPlane=((highBits>>(2*pair+1))&0x01010101u)<<4;\n"
     "            float4 lowQuants=float4(as_type<uchar4>(lowNibbles|lowPlane));\n"
     "            float4 highQuants=float4(as_type<uchar4>(highNibbles|highPlane));\n"
     "            lowSum=fma(x[16*pair],low.x*lowQuants-low.y,lowSum);\n"
     "            highSum=fma(x[16*pair+8],high.x*highQuants-high.y,highSum);\n"
     "        }\n"
     "    }\n"
     "    float total=simd_sum(dot(lowSum+highSum,float4(1.0f)));\n"
     "    if (lane==0) {\n"
     "        ulong index=ulong(row)*N+col;\n"
     "        if (q5Accumulate) total += O[index];\n"
     "        O[index]=total;\n"
     "    }\n"
     "}\n"
     // Indexed experts reuse short input rows across each selected weight bank.
     "inline float2 q5k_affine(device const uchar *sc, ushort band, float d, float dmin) {\n"
     "    ushort scale=band<4 ? sc[band]&63 : (sc[band+4]&15)|((sc[band-4]>>6)<<4);\n"
     "    ushort mn=band<4 ? sc[band+4]&63 : (sc[band+4]>>4)|((sc[band]>>6)<<4);\n"
     "    return float2(d*scale,dmin*mn);\n"
     "}\n"
     "inline float q5k_indexed_dot(device const float *xrow, device const uchar *weights, int blocks, ushort lane) {\n"
     "    int offset=4*(lane%8);\n"
     "    device const float *input=xrow+offset;\n"
     "    float sum=0.0f;\n"
     "    for (int block=lane/8; block<blocks; block+=4) {\n"
     "        device const uchar *w=weights+block*176;\n"
     "        device const half *d=(device const half*)w;\n"
     "        device const float4 *x=(device const float4*)(input+block*256);\n"
     "        uint highBits=*(device const uint*)(w+16+offset);\n"
     "        #pragma clang loop unroll(full)\n"
     "        for (ushort pair=0;pair<4;pair++) {\n"
     "            float2 low=q5k_affine(w+4,2*pair,d[0],d[1]);\n"
     "            float2 high=q5k_affine(w+4,2*pair+1,d[0],d[1]);\n"
     "            uint packed=*(device const uint*)(w+48+32*pair+offset);\n"
     "            uint lowNibbles=packed&0x0f0f0f0fu;\n"
     "            uint highNibbles=(packed>>4)&0x0f0f0f0fu;\n"
     "            uint lowPlane=((highBits>>(2*pair))&0x01010101u)<<4;\n"
     "            uint highPlane=((highBits>>(2*pair+1))&0x01010101u)<<4;\n"
     "            float4 lowQuants=float4(as_type<uchar4>(lowNibbles|lowPlane));\n"
     "            float4 highQuants=float4(as_type<uchar4>(highNibbles|highPlane));\n"
     "            sum+=dot(x[16*pair],low.x*lowQuants-low.y);\n"
     "            sum+=dot(x[16*pair+8],high.x*highQuants-high.y);\n"
     "        }\n"
     "    }\n"
     "    return simd_sum(sum);\n"
     "}\n"
     "kernel void qmatmul_q5k_indexed(device const float *X [[buffer(0)]],\n"
     "    device const uchar *W [[buffer(1)]], device const uchar *up [[buffer(2)]],\n"
     "    device float *O [[buffer(3)]], device const uint *expert [[buffer(4)]],\n"
     "    constant uint *P [[buffer(5)]], uint2 group [[threadgroup_position_in_grid]],\n"
     "    ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {\n"
     "    threadgroup float2 projectedUp;\n"
     "    uint K=P[0], N=P[1], topK=P[2], slot=group.y;\n"
     "    bool pair=P[3]!=0;\n"
     "    uint col=pair ? 2*group.x : 4*group.x+2*simd;\n"
     "    int blocks=K/256, rowBytes=blocks*176;\n"
     "    device const float *x=X+ulong(pair ? slot/topK : slot)*K;\n"
     "    device const uchar *bank=pair && simd==1 ? up : W;\n"
     "    device const uchar *row=bank+(ulong(expert[slot])*N+col)*rowBytes;\n"
     "    float2 totals;\n"
     "    totals.x=q5k_indexed_dot(x,row,blocks,lane);\n"
     "    totals.y=q5k_indexed_dot(x,row+rowBytes,blocks,lane);\n"
     "    if (pair) {\n"
     "        if (simd==1 && lane==0) projectedUp=totals;\n"
     "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "        if (simd!=0) return;\n"
     "        totals=(totals/(1.0f+exp(-totals)))*projectedUp;\n"
     "    }\n"
     "    if (lane==0) { O[ulong(slot)*N+col]=totals.x; O[ulong(slot)*N+col+1]=totals.y; }\n"
     "}\n";

static id<MTLComputePipelineState> gQMatMulQ5K = nil;
static id<MTLComputePipelineState> gQMatMulQ5KCooperativeWide = nil;

static int ensure_qmatmul_q5k(void) {
    static dispatch_once_t init;
    dispatch_once(&init, ^{
        NSError* err = nil;
        id<MTLLibrary> lib = [gDevice newLibraryWithSource:kQMatMulQ5KSource options:nil error:&err];
        if (lib == nil) {
            fprintf(stderr, "metal: qmatmul_q5k library build failed: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "?");
            return;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"qmatmul_q5k"];
        if (fn == nil) return;
        gQMatMulQ5K = [gDevice newComputePipelineStateWithFunction:fn error:&err];
        id<MTLFunction> coop = [lib newFunctionWithName:@"qmatmul_q5k_cooperative"];
        if (coop != nil) {
            gQMatMulQ5KCooperative = [gDevice newComputePipelineStateWithFunction:coop error:&err];
            // Same capability gate as Q4_K/Q6_K: the kernel assumes a 32-lane SIMD group
            // (the lane split maps 32 lanes onto one 256-element superblock) and needs the
            // two simdgroups the dispatch requests.
            gQMatMulQ5KCooperativeSupported = gQMatMulQ5KCooperative != nil &&
                gQMatMulQ5KCooperative.threadExecutionWidth == 32 &&
                gQMatMulQ5KCooperative.maxTotalThreadsPerThreadgroup >= 64;
        }
        if ([gDevice.name isEqualToString:@"Apple M2 Pro"])
            gQ5KWideMinElements = 2048LL * 2048;
        MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
        bool accumulate = false;
        [values setConstantValue:&accumulate type:MTLDataTypeBool atIndex:0];
        id<MTLFunction> wide = [lib newFunctionWithName:@"qmatmul_q5k_cooperative_wide" constantValues:values error:&err];
        if (wide != nil) {
            gQMatMulQ5KCooperativeWide = [gDevice newComputePipelineStateWithFunction:wide error:&err];
            gQMatMulQ5KWideLoadSupported = gQMatMulQ5KCooperativeWide != nil &&
                gQMatMulQ5KCooperativeWide.threadExecutionWidth == 32 &&
                gQMatMulQ5KCooperativeWide.maxTotalThreadsPerThreadgroup >= 64;
        }
        if (gQMatMulQ5KWideLoadSupported && [gDevice.name isEqualToString:@"Apple M2 Pro"]) {
            accumulate = true;
            [values setConstantValue:&accumulate type:MTLDataTypeBool atIndex:0];
            id<MTLFunction> fused = [lib newFunctionWithName:@"qmatmul_q5k_cooperative_wide" constantValues:values error:&err];
            if (fused) {
                id<MTLComputePipelineState> pipe = [gDevice newComputePipelineStateWithFunction:fused error:&err];
                if (pipe.threadExecutionWidth == 32 && pipe.maxTotalThreadsPerThreadgroup >= 64)
                    gQMatMulQ5KCooperativeWideAcc = pipe;
            }
        }
        id<MTLFunction> indexed = [lib newFunctionWithName:@"qmatmul_q5k_indexed"];
        if (indexed) gQMatMulQ5KIndexed = [gDevice newComputePipelineStateWithFunction:indexed error:&err];
    });
    return gQMatMulQ5K != nil ? 0 : -6;
}

int mtl_q5k_cooperative_set(int on) {
    int prev = gQMatMulQ5KUseCooperative;
    gQMatMulQ5KUseCooperative = on ? 1 : 0;
    return prev;
}

int mtl_q5k_wide_load_set(int on) {
    int prev = gQMatMulQ5KUseWideLoad;
    gQMatMulQ5KUseWideLoad = on ? 1 : 0;
    return prev;
}

static int q5k_cooperative_enabled(void) {
    return gQMatMulQ5KUseCooperative && gQMatMulQ5KCooperativeSupported;
}

static int q5k_wide_load_enabled(void) {
    return gQMatMulQ5KUseWideLoad && gQMatMulQ5KWideLoadSupported;
}

static int q5k_wide_load_active(int m, int k, int n) {
    // Apply the measured weight-size crossover to both orientations.
    return m == 1 && (int64_t)k * n >= gQ5KWideMinElements &&
        q5k_cooperative_enabled() && q5k_wide_load_enabled();
}

int mtl_q5k_wide_load_active(int m, int k, int n) {
    if (ensure_init() != 0 || ensure_qmatmul_q5k() != 0) return 0;
    return q5k_wide_load_active(m, k, n);
}

static id<MTLComputePipelineState> q5k_cooperative_pipeline(int m, int k, int n) {
    return q5k_wide_load_active(m, k, n) ? gQMatMulQ5KCooperativeWide : gQMatMulQ5KCooperative;
}

int mtl_qmatmul_q5k(const float* X, const unsigned char* W, float* O, int M, int K, int N) {
    if (ensure_init() != 0) return -1;
    if (ensure_qmatmul_q5k() != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        int nsb = K / 256;
        size_t xLen = (size_t)M * K * sizeof(float);
        size_t wLen = (size_t)N * nsb * 176;
        size_t oLen = (size_t)M * N * sizeof(float);

        id<MTLBuffer> xb = pool_in(X, xLen);
        id<MTLBuffer> wb = pool_in(W, wLen);
        id<MTLBuffer> ob = pool_buf(oLen);
        int P[3] = {M, K, N};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        if (xb == nil || wb == nil || ob == nil || pb == nil) return -2;

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        const int cooperative = M <= gCoopMaxM && q5k_cooperative_enabled();
        id<MTLComputePipelineState> pipe = cooperative ? q5k_cooperative_pipeline(M, K, N) : gQMatMulQ5K;
        [enc setComputePipelineState:pipe];
        [enc setBuffer:xb offset:0 atIndex:0];
        [enc setBuffer:wb offset:0 atIndex:1];
        [enc setBuffer:ob offset:0 atIndex:2];
        [enc setBuffer:pb offset:0 atIndex:3];
        if (cooperative) {
            // One simdgroup per output row, two simdgroups per threadgroup.
            [enc dispatchThreadgroups:MTLSizeMake((N + 1)/2, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            int total = M * N;
            NSUInteger tg = pipe.maxTotalThreadsPerThreadgroup;
            if ((NSUInteger)total < tg) tg = (NSUInteger)total;
            [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(O, ob.contents, oLen);
        return 0;
    }
}

// Q2_K quantized matmul: the simplest k-quant matmul. Block is 84 B (scales[16], qs[64],
// f16 d, f16 dmin); each sub-block's scale/min are the low/high nibbles of scales[is],
// y = d·(sc&0xF)·q2 − dmin·(sc>>4), q2 = (qs[l]>>shift)&3 ∈ [0,3]. Traversal mirrors
// dequantize_row_q2_K: two 128-groups, shift=2j (j=0..3), two 16-groups per j.
static NSString* const kQMatMulQ2KSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void qmatmul_q2k(device const float* X [[buffer(0)]],\n"
     "                        device const uchar* W [[buffer(1)]],\n"
     "                        device float* O [[buffer(2)]],\n"
     "                        constant int* P [[buffer(3)]],\n"
     "                        uint gid [[thread_position_in_grid]]) {\n"
     "  int M=P[0], K=P[1], N=P[2];\n"
     "  if ((int)gid >= M*N) return;\n"
     "  int mi=gid/N, ni=gid%N;\n"
     "  int nsb=K/256; int rowBytes=nsb*84; int rowOff=ni*rowBytes;\n"
     "  float acc=0.0f;\n"
     "  for (int sb=0; sb<nsb; sb++){\n"
     "    int base=rowOff+sb*84; int scB=base; int qsB=base+16;\n"
     "    ushort dr=(ushort)W[base+80] | ((ushort)W[base+81]<<8);\n"
     "    ushort dmr=(ushort)W[base+82] | ((ushort)W[base+83]<<8);\n"
     "    float d=float(as_type<half>(dr)); float dmin=float(as_type<half>(dmr));\n"
     "    for (int nb=0; nb<2; nb++){\n"
     "      int q0=qsB+nb*32;\n"
     "      for (int j=0; j<4; j++){\n"
     "        int shift=2*j;\n"
     "        for (int grp=0; grp<2; grp++){\n"
     "          int is=nb*8+j*2+grp; uchar sc=W[scB+is];\n"
     "          float dl=d*(float)(sc&0xF), ml=dmin*(float)(sc>>4);\n"
     "          int gOff=grp*16; int xk=mi*K + sb*256 + nb*128 + j*32 + grp*16;\n"
     "          for (int l=0; l<16; l++){ int q2=(W[q0+gOff+l]>>shift)&3; acc += X[xk+l]*(dl*(float)q2 - ml); }\n"
     "        }\n"
     "      }\n"
     "    }\n"
     "  }\n"
     "  O[mi*N+ni]=acc;\n"
     "}\n"
     // Cooperative M=1 variant, completing the K-quant set (Q3_K/Q4_K/Q5_K/Q6_K
     // already have one). One SIMD group owns an output row; its 32 lanes split that
     // row's K and reduce with simd_sum.
     //
     // Q2_K shares Q3_K's group layout: a 256-superblock is 16 scale groups of 16
     // elements indexed is = nb*8 + j*2 + grp, so the same split applies — lane L
     // takes group g=L/2 and the eight elements at l in [(L%2)*8, +8), two lanes per
     // group, every lane inside ONE scale. Q2_K is the simpler format of the two: one
     // scales[] byte carries both the 4-bit scale and the 4-bit min, and there is no
     // high-bit plane. The per-element arithmetic is byte-for-byte the scalar
     // kernel's; only the summation order differs, so this is held to the 2e-5
     // relative bar the siblings use, not bit-identity.
     "kernel void qmatmul_q2k_cooperative(device const float* X [[buffer(0)]],\n"
     "                                    device const uchar* W [[buffer(1)]],\n"
     "                                    device float* O [[buffer(2)]],\n"
     "                                    constant int* P [[buffer(3)]],\n"
     "                                    uint3 group [[threadgroup_position_in_grid]],\n"
     "                                    ushort lane [[thread_index_in_simdgroup]],\n"
     "                                    ushort simdgroup [[simdgroup_index_in_threadgroup]]) {\n"
     "  constexpr short simdgroupsPerThreadgroup=2;\n"
     "  int M=P[0], K=P[1], N=P[2], mi=(int)group.y, nsb=K/256;\n"
     "  int ni=(int)group.x*simdgroupsPerThreadgroup+(int)simdgroup;\n"
     "  if (mi>=M || ni>=N) return;\n"
     "  int rowBytes=nsb*84; int rowOff=ni*rowBytes;\n"
     "  short g=lane/2, hh=lane%2;\n"
     "  short nb=g/8, j=(g%8)/2, grp=g%2;\n"
     "  short shift=2*j, gOff=grp*16, lbase=hh*8; int is=(int)g;\n"
     "  float acc=0.0f;\n"
     "  for (int sb=0; sb<nsb; sb++){\n"
     "    int base=rowOff+sb*84; int scB=base; int qsB=base+16;\n"
     "    ushort dr=(ushort)W[base+80] | ((ushort)W[base+81]<<8);\n"
     "    ushort dmr=(ushort)W[base+82] | ((ushort)W[base+83]<<8);\n"
     "    float d=float(as_type<half>(dr)); float dmin=float(as_type<half>(dmr));\n"
     "    uchar sc=W[scB+is];\n"
     "    float dl=d*(float)(sc&0xF), ml=dmin*(float)(sc>>4);\n"
     "    int q0=qsB+nb*32; int xk=mi*K + sb*256 + nb*128 + j*32 + grp*16;\n"
     "    for (short l=lbase; l<lbase+8; l++){ int q2=(W[q0+gOff+l]>>shift)&3;\n"
     "      acc += X[xk+l]*(dl*(float)q2 - ml); }\n"
     "  }\n"
     "  float total=simd_sum(acc);\n"
     "  if (lane==0) O[mi*N+ni]=total;\n"
     "}\n"
     // Alignment-safe packed-load experiment for the same cooperative route.
     // The 84-byte block/row stride and every quant-plane/lane offset preserve
     // four-byte alignment, but alternating blocks do not preserve eight-byte
     // alignment. Use two scalar uint loads, never a uint2 or ulong load.
     "kernel void qmatmul_q2k_cooperative_word(device const float* X [[buffer(0)]],\n"
     "                                         device const uchar* W [[buffer(1)]],\n"
     "                                         device float* O [[buffer(2)]],\n"
     "                                         constant int* P [[buffer(3)]],\n"
     "                                         uint3 group [[threadgroup_position_in_grid]],\n"
     "                                         ushort lane [[thread_index_in_simdgroup]],\n"
     "                                         ushort simdgroup [[simdgroup_index_in_threadgroup]]) {\n"
     "  constexpr short simdgroupsPerThreadgroup=2;\n"
     "  int M=P[0], K=P[1], N=P[2], mi=(int)group.y, nsb=K/256;\n"
     "  int ni=(int)group.x*simdgroupsPerThreadgroup+(int)simdgroup;\n"
     "  if (mi>=M || ni>=N) return;\n"
     "  int rowBytes=nsb*84; int rowOff=ni*rowBytes;\n"
     "  short g=lane/2, hh=lane%2;\n"
     "  short nb=g/8, j=(g%8)/2, grp=g%2;\n"
     "  short shift=2*j, gOff=grp*16, lbase=hh*8; int is=(int)g;\n"
     "  float acc=0.0f;\n"
     "  for (int sb=0; sb<nsb; sb++){\n"
     "    int base=rowOff+sb*84; int scB=base; int qsB=base+16;\n"
     "    ushort dr=(ushort)W[base+80] | ((ushort)W[base+81]<<8);\n"
     "    ushort dmr=(ushort)W[base+82] | ((ushort)W[base+83]<<8);\n"
     "    float d=float(as_type<half>(dr)); float dmin=float(as_type<half>(dmr));\n"
     "    uchar sc=W[scB+is];\n"
     "    float dl=d*(float)(sc&0xF), ml=dmin*(float)(sc>>4);\n"
     "    int q0=qsB+nb*32; int xk=mi*K + sb*256 + nb*128 + j*32 + grp*16;\n"
     "    device const uint* qpack=(device const uint*)(W+q0+gOff+lbase);\n"
     "    uint qword0=qpack[0], qword1=qpack[1];\n"
     "    for (short l=0; l<8; l++){ uint qword=(l<4)?qword0:qword1;\n"
     "      int q2=(qword>>(8*(l&3)+shift))&3; acc += X[xk+lbase+l]*(dl*(float)q2 - ml); }\n"
     "  }\n"
     "  float total=simd_sum(acc);\n"
     "  if (lane==0) O[mi*N+ni]=total;\n"
     "}\n";

static id<MTLComputePipelineState> gQMatMulQ2K = nil;
static id<MTLComputePipelineState> gQMatMulQ2KCooperativeWord = nil;
static int gQMatMulQ2KUseWordLoad = 1;
static int gQMatMulQ2KWordLoadSupported = 0;

static int ensure_qmatmul_q2k(void) {
    if (gQMatMulQ2K != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kQMatMulQ2KSource options:nil error:&err];
    if (lib == nil) return -6;
    id<MTLFunction> fn = [lib newFunctionWithName:@"qmatmul_q2k"];
    if (fn == nil) return -6;
    gQMatMulQ2K = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    id<MTLFunction> coop = [lib newFunctionWithName:@"qmatmul_q2k_cooperative"];
    if (coop != nil) {
        gQMatMulQ2KCooperative = [gDevice newComputePipelineStateWithFunction:coop error:&err];
        gQMatMulQ2KCooperativeSupported = gQMatMulQ2KCooperative != nil &&
            gQMatMulQ2KCooperative.threadExecutionWidth == 32 &&
            gQMatMulQ2KCooperative.maxTotalThreadsPerThreadgroup >= 64;
    }
    id<MTLFunction> word = [lib newFunctionWithName:@"qmatmul_q2k_cooperative_word"];
    if (word != nil) {
        gQMatMulQ2KCooperativeWord = [gDevice newComputePipelineStateWithFunction:word error:&err];
        gQMatMulQ2KWordLoadSupported = gQMatMulQ2KCooperativeWord != nil &&
            gQMatMulQ2KCooperativeWord.threadExecutionWidth == 32 &&
            gQMatMulQ2KCooperativeWord.maxTotalThreadsPerThreadgroup >= 64;
    }
    return gQMatMulQ2K != nil ? 0 : -6;
}

int mtl_q2k_cooperative_set(int on) {
    int prev = gQMatMulQ2KUseCooperative;
    gQMatMulQ2KUseCooperative = on ? 1 : 0;
    return prev;
}

int mtl_q2k_word_load_set(int on) {
    int prev = gQMatMulQ2KUseWordLoad;
    gQMatMulQ2KUseWordLoad = on ? 1 : 0;
    return prev;
}

static int q2k_cooperative_enabled(void) {
    return gQMatMulQ2KUseCooperative && gQMatMulQ2KCooperativeSupported;
}

static int q2k_word_load_enabled(void) {
    return gQMatMulQ2KUseWordLoad && gQMatMulQ2KWordLoadSupported;
}

static int q2k_word_load_active(int m, int k, int n) {
    // The first shape that cleared the three-campaign 1.10x gate was
    // 2048x3072. K*N keeps the same byte-work boundary for down projections.
    return m == 1 && (int64_t)k*(int64_t)n >= 2048LL*3072LL &&
        q2k_cooperative_enabled() && q2k_word_load_enabled();
}

int mtl_q2k_word_load_active(int m, int k, int n) {
    if (ensure_init() != 0 || ensure_qmatmul_q2k() != 0) return 0;
    return q2k_word_load_active(m, k, n);
}

static id<MTLComputePipelineState> q2k_cooperative_pipeline(int m, int k, int n) {
    return q2k_word_load_active(m, k, n) ? gQMatMulQ2KCooperativeWord : gQMatMulQ2KCooperative;
}

int mtl_qmatmul_q2k(const float* X, const unsigned char* W, float* O, int M, int K, int N) {
    if (ensure_init() != 0) return -1;
    if (ensure_qmatmul_q2k() != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        int nsb = K / 256;
        size_t xLen = (size_t)M * K * sizeof(float);
        size_t wLen = (size_t)N * nsb * 84;
        size_t oLen = (size_t)M * N * sizeof(float);

        id<MTLBuffer> xb = pool_in(X, xLen);
        id<MTLBuffer> wb = pool_in(W, wLen);
        id<MTLBuffer> ob = pool_buf(oLen);
        int P[3] = {M, K, N};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        if (xb == nil || wb == nil || ob == nil || pb == nil) return -2;

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        const int cooperative = M <= gCoopMaxM && q2k_cooperative_enabled();
        id<MTLComputePipelineState> pipe = cooperative ? q2k_cooperative_pipeline(M, K, N) : gQMatMulQ2K;
        [enc setComputePipelineState:pipe];
        [enc setBuffer:xb offset:0 atIndex:0];
        [enc setBuffer:wb offset:0 atIndex:1];
        [enc setBuffer:ob offset:0 atIndex:2];
        [enc setBuffer:pb offset:0 atIndex:3];
        if (cooperative) {
            [enc dispatchThreadgroups:MTLSizeMake((N + 1)/2, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            int total = M * N;
            NSUInteger tg = pipe.maxTotalThreadsPerThreadgroup;
            if ((NSUInteger)total < tg) tg = (NSUInteger)total;
            [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(O, ob.contents, oLen);
        return 0;
    }
}

// Q3_K quantized matmul — the most intricate k-quant matmul. Block is 110 B (hmask[32],
// qs[64], scales[12], f16 d LAST). The 16 signed 6-bit sub-block scales are unpacked from the
// 12 packed bytes with the ggml aux/kmask splice (once per super-block); then y =
// d·(sc6−32)·(q3−4), q3 = 2 low bits (qs) | 1 high bit (hmask)<<2, the hmask arithmetic
// INVERTED (bit clear → subtract 4). m doubles per inner j (hmask bits 0..7 over the block).
static NSString* const kQMatMulQ3KSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void qmatmul_q3k(device const float* X [[buffer(0)]],\n"
     "                        device const uchar* W [[buffer(1)]],\n"
     "                        device float* O [[buffer(2)]],\n"
     "                        constant int* P [[buffer(3)]],\n"
     "                        uint gid [[thread_position_in_grid]]) {\n"
     "  int M=P[0], K=P[1], N=P[2];\n"
     "  if ((int)gid >= M*N) return;\n"
     "  int mi=gid/N, ni=gid%N;\n"
     "  int nsb=K/256; int rowBytes=nsb*110; int rowOff=ni*rowBytes;\n"
     "  float acc=0.0f;\n"
     "  for (int sb=0; sb<nsb; sb++){\n"
     "    int base=rowOff+sb*110; int hmB=base; int qsB=base+32; int scB=base+96;\n"
     "    ushort dr=(ushort)W[base+108] | ((ushort)W[base+109]<<8);\n"
     "    float dAll=float(as_type<half>(dr));\n"
     "    uint aux0=(uint)W[scB]|((uint)W[scB+1]<<8)|((uint)W[scB+2]<<16)|((uint)W[scB+3]<<24);\n"
     "    uint aux1=(uint)W[scB+4]|((uint)W[scB+5]<<8)|((uint)W[scB+6]<<16)|((uint)W[scB+7]<<24);\n"
     "    uint aux2=(uint)W[scB+8]|((uint)W[scB+9]<<8)|((uint)W[scB+10]<<16)|((uint)W[scB+11]<<24);\n"
     "    uint tmp=aux2;\n"
     "    uint a2=((aux0>>4)&0x0f0f0f0fu)|(((tmp>>4)&0x03030303u)<<4);\n"
     "    uint a3=((aux1>>4)&0x0f0f0f0fu)|(((tmp>>6)&0x03030303u)<<4);\n"
     "    uint a0=(aux0&0x0f0f0f0fu)|(((tmp>>0)&0x03030303u)<<4);\n"
     "    uint a1=(aux1&0x0f0f0f0fu)|(((tmp>>2)&0x03030303u)<<4);\n"
     "    int sc[16];\n"
     "    sc[0]=(int)(a0&0xFFu); sc[1]=(int)((a0>>8)&0xFFu); sc[2]=(int)((a0>>16)&0xFFu); sc[3]=(int)((a0>>24)&0xFFu);\n"
     "    sc[4]=(int)(a1&0xFFu); sc[5]=(int)((a1>>8)&0xFFu); sc[6]=(int)((a1>>16)&0xFFu); sc[7]=(int)((a1>>24)&0xFFu);\n"
     "    sc[8]=(int)(a2&0xFFu); sc[9]=(int)((a2>>8)&0xFFu); sc[10]=(int)((a2>>16)&0xFFu); sc[11]=(int)((a2>>24)&0xFFu);\n"
     "    sc[12]=(int)(a3&0xFFu); sc[13]=(int)((a3>>8)&0xFFu); sc[14]=(int)((a3>>16)&0xFFu); sc[15]=(int)((a3>>24)&0xFFu);\n"
     "    int is=0;\n"
     "    for (int nb=0; nb<2; nb++){\n"
     "      int qb=qsB+nb*32;\n"
     "      for (int j=0; j<4; j++){\n"
     "        int shift=2*j; int mbit=1<<(nb*4+j);\n"
     "        for (int grp=0; grp<2; grp++){\n"
     "          float dl=dAll*(float)(sc[is]-32); is++;\n"
     "          int gOff=grp*16; int xk=mi*K + sb*256 + nb*128 + j*32 + grp*16;\n"
     "          for (int l=0; l<16; l++){ int q3=(W[qb+gOff+l]>>shift)&3; int h=(W[hmB+gOff+l]&mbit)?0:4; acc += X[xk+l]*dl*(float)(q3-h); }\n"
     "        }\n"
     "      }\n"
     "    }\n"
     "  }\n"
     "  O[mi*N+ni]=acc;\n"
     "}\n"
     // Cooperative M=1 variant, same shape as the Q4_K/Q5_K/Q6_K ones: one SIMD group
     // owns an output row and its 32 lanes split that row's K, reduced by simd_sum.
     //
     // Q3_K divides a 256-superblock into 16 scale groups of 16 elements, indexed
     // is = nb*8 + j*2 + grp in the scalar kernel's nesting order. 32 lanes over 16
     // groups is exactly two lanes per group, so lane L takes group g=L/2 and the
     // eight elements at l in [(L%2)*8, +8). Every lane therefore sits inside ONE
     // scale, and the per-element arithmetic — the 2-bit qs field at shift 2*j, the
     // inverted hmask bit contributing (q3-4), and dAll*(sc-32) — is byte-for-byte
     // the scalar kernel's. Only the summation order differs, so this is held to the
     // 2e-5 relative bar the sibling cooperative kernels use, not bit-identity.
     //
     // Only the one scale this lane needs is unpacked, rather than all 16.
     "kernel void qmatmul_q3k_cooperative(device const float* X [[buffer(0)]],\n"
     "                                    device const uchar* W [[buffer(1)]],\n"
     "                                    device float* O [[buffer(2)]],\n"
     "                                    constant int* P [[buffer(3)]],\n"
     "                                    uint3 group [[threadgroup_position_in_grid]],\n"
     "                                    ushort lane [[thread_index_in_simdgroup]],\n"
     "                                    ushort simdgroup [[simdgroup_index_in_threadgroup]]) {\n"
     "  constexpr short simdgroupsPerThreadgroup=2;\n"
     "  int M=P[0], K=P[1], N=P[2], mi=(int)group.y, nsb=K/256;\n"
     "  int ni=(int)group.x*simdgroupsPerThreadgroup+(int)simdgroup;\n"
     "  if (mi>=M || ni>=N) return;\n"
     "  int rowBytes=nsb*110; int rowOff=ni*rowBytes;\n"
     "  short g=lane/2, hh=lane%2;\n"
     "  short nb=g/8, j=(g%8)/2, grp=g%2;\n"
     "  short shift=2*j; int mbit=1<<(nb*4+j);\n"
     "  short gOff=grp*16, lbase=hh*8; int is=(int)g;\n"
     "  float acc=0.0f;\n"
     "  for (int sb=0; sb<nsb; sb++){\n"
     "    int base=rowOff+sb*110; int hmB=base; int qsB=base+32; int scB=base+96;\n"
     "    ushort dr=(ushort)W[base+108] | ((ushort)W[base+109]<<8);\n"
     "    float dAll=float(as_type<half>(dr));\n"
     "    uint aux0=(uint)W[scB]|((uint)W[scB+1]<<8)|((uint)W[scB+2]<<16)|((uint)W[scB+3]<<24);\n"
     "    uint aux1=(uint)W[scB+4]|((uint)W[scB+5]<<8)|((uint)W[scB+6]<<16)|((uint)W[scB+7]<<24);\n"
     "    uint aux2=(uint)W[scB+8]|((uint)W[scB+9]<<8)|((uint)W[scB+10]<<16)|((uint)W[scB+11]<<24);\n"
     "    uint tmp=aux2;\n"
     "    uint a0=(aux0&0x0f0f0f0fu)|(((tmp>>0)&0x03030303u)<<4);\n"
     "    uint a1=(aux1&0x0f0f0f0fu)|(((tmp>>2)&0x03030303u)<<4);\n"
     "    uint a2=((aux0>>4)&0x0f0f0f0fu)|(((tmp>>4)&0x03030303u)<<4);\n"
     "    uint a3=((aux1>>4)&0x0f0f0f0fu)|(((tmp>>6)&0x03030303u)<<4);\n"
     "    uint av=(is<4)?a0:((is<8)?a1:((is<12)?a2:a3));\n"
     "    int scv=(int)((av>>(8*(is&3)))&0xFFu);\n"
     "    float dl=dAll*(float)(scv-32);\n"
     "    int qb=qsB+nb*32; int xk=mi*K + sb*256 + nb*128 + j*32 + grp*16;\n"
     "    for (short l=lbase; l<lbase+8; l++){ int q3=(W[qb+gOff+l]>>shift)&3;\n"
     "      int h=(W[hmB+gOff+l]&mbit)?0:4; acc += X[xk+l]*dl*(float)(q3-h); }\n"
     "  }\n"
     "  float total=simd_sum(acc);\n"
     "  if (lane==0) O[mi*N+ni]=total;\n"
     "}\n";

static id<MTLComputePipelineState> gQMatMulQ3K = nil;

static int ensure_qmatmul_q3k(void) {
    if (gQMatMulQ3K != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kQMatMulQ3KSource options:nil error:&err];
    if (lib == nil) return -6;
    id<MTLFunction> fn = [lib newFunctionWithName:@"qmatmul_q3k"];
    if (fn == nil) return -6;
    gQMatMulQ3K = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    id<MTLFunction> coop = [lib newFunctionWithName:@"qmatmul_q3k_cooperative"];
    if (coop != nil) {
        gQMatMulQ3KCooperative = [gDevice newComputePipelineStateWithFunction:coop error:&err];
        gQMatMulQ3KCooperativeSupported = gQMatMulQ3KCooperative != nil &&
            gQMatMulQ3KCooperative.threadExecutionWidth == 32 &&
            gQMatMulQ3KCooperative.maxTotalThreadsPerThreadgroup >= 64;
    }
    return gQMatMulQ3K != nil ? 0 : -6;
}

int mtl_q3k_cooperative_set(int on) {
    int prev = gQMatMulQ3KUseCooperative;
    gQMatMulQ3KUseCooperative = on ? 1 : 0;
    return prev;
}

static int q3k_cooperative_enabled(void) {
    return gQMatMulQ3KUseCooperative && gQMatMulQ3KCooperativeSupported;
}

int mtl_qmatmul_q3k(const float* X, const unsigned char* W, float* O, int M, int K, int N) {
    if (ensure_init() != 0) return -1;
    if (ensure_qmatmul_q3k() != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        int nsb = K / 256;
        size_t xLen = (size_t)M * K * sizeof(float);
        size_t wLen = (size_t)N * nsb * 110;
        size_t oLen = (size_t)M * N * sizeof(float);

        id<MTLBuffer> xb = pool_in(X, xLen);
        id<MTLBuffer> wb = pool_in(W, wLen);
        id<MTLBuffer> ob = pool_buf(oLen);
        int P[3] = {M, K, N};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        if (xb == nil || wb == nil || ob == nil || pb == nil) return -2;

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        const int cooperative = M <= gCoopMaxM && q3k_cooperative_enabled();
        id<MTLComputePipelineState> pipe = cooperative ? gQMatMulQ3KCooperative : gQMatMulQ3K;
        [enc setComputePipelineState:pipe];
        [enc setBuffer:xb offset:0 atIndex:0];
        [enc setBuffer:wb offset:0 atIndex:1];
        [enc setBuffer:ob offset:0 atIndex:2];
        [enc setBuffer:pb offset:0 atIndex:3];
        if (cooperative) {
            [enc dispatchThreadgroups:MTLSizeMake((N + 1)/2, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            int total = M * N;
            NSUInteger tg = pipe.maxTotalThreadsPerThreadgroup;
            if ((NSUInteger)total < tg) tg = (NSUInteger)total;
            [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(O, ob.contents, oLen);
        return 0;
    }
}

// Fused SDPA compute kernel, compiled once. One thread per (head, query row);
// two passes (max, then sum+weighted-accumulate) for a numerically stable softmax
// that mirrors the reference kernel. dk is bounded at 128 so the per-thread output
// accumulator is a fixed-size register array.

static NSString* const kMHASource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void mha_f32(device const float* Q [[buffer(0)]],\n"
     "                    device const float* K [[buffer(1)]],\n"
     "                    device const float* V [[buffer(2)]],\n"
     "                    device float* O [[buffer(3)]],\n"
     "                    constant int* P [[buffer(4)]],\n"
     "                    constant float* FP [[buffer(5)]],\n"
     "                    uint gid [[thread_position_in_grid]]) {\n"
     "  int sq=P[0], sk=P[1], dm=P[2], heads=P[3], kvHeads=P[4], dk=P[5], causal=P[6], window=P[7];\n"
     "  float scale=FP[0];\n"
     "  int total=heads*sq;\n"
     "  if ((int)gid>=total) return;\n"
     "  int h=gid/sq, i=gid%sq;\n"
     "  int rep=heads/kvHeads, dkv=kvHeads*dk;\n"
     "  int qOff=h*dk, kvOff=(h/rep)*dk, off=sk-sq;\n"
     "  int jmax = causal ? (off+i+1) : sk;\n"
     "  int jmin = (window>0 && off+i-window+1>0) ? (off+i-window+1) : 0;\n"
     "  float m=-INFINITY;\n"
     "  for (int j=jmin;j<jmax;j++){ float s=0.0f; for(int d=0;d<dk;d++) s+=Q[i*dm+qOff+d]*K[j*dkv+kvOff+d]; s*=scale; if(s>m) m=s; }\n"
     "  float sum=0.0f; float acc[128]; for(int d=0;d<dk;d++) acc[d]=0.0f;\n"
     "  for (int j=jmin;j<jmax;j++){ float s=0.0f; for(int d=0;d<dk;d++) s+=Q[i*dm+qOff+d]*K[j*dkv+kvOff+d]; s*=scale; float e=exp(s-m); sum+=e; for(int d=0;d<dk;d++) acc[d]+=e*V[j*dkv+kvOff+d]; }\n"
     "  for(int d=0;d<dk;d++) O[i*dm+qOff+d]=acc[d]/sum;\n"
     "}\n"
     "kernel void mha64_f32(device const float* Q [[buffer(0)]],\n"
     "                    device const float* K [[buffer(1)]],\n"
     "                    device const float* V [[buffer(2)]],\n"
     "                    device float* O [[buffer(3)]],\n"
     "                    constant int* P [[buffer(4)]],\n"
     "                    constant float* FP [[buffer(5)]],\n"
     "                    uint gid [[thread_position_in_grid]]) {\n"
     "  int sq=P[0], sk=P[1], dm=P[2], heads=P[3], kvHeads=P[4], dk=P[5], causal=P[6], window=P[7];\n"
     "  float scale=FP[0];\n"
     "  int total=heads*sq;\n"
     "  if ((int)gid>=total) return;\n"
     "  int h=gid/sq, i=gid%sq;\n"
     "  int rep=heads/kvHeads, dkv=kvHeads*dk;\n"
     "  int qOff=h*dk, kvOff=(h/rep)*dk, off=sk-sq;\n"
     "  int jmax = causal ? (off+i+1) : sk;\n"
     "  int jmin = (window>0 && off+i-window+1>0) ? (off+i-window+1) : 0;\n"
     "  float m=-INFINITY;\n"
     "  for (int j=jmin;j<jmax;j++){ float s=0.0f; for(int d=0;d<64;d++) s+=Q[i*dm+qOff+d]*K[j*dkv+kvOff+d]; s*=scale; if(s>m) m=s; }\n"
     "  float sum=0.0f; float acc[64]; for(int d=0;d<64;d++) acc[d]=0.0f;\n"
     "  for (int j=jmin;j<jmax;j++){ float s=0.0f; for(int d=0;d<64;d++) s+=Q[i*dm+qOff+d]*K[j*dkv+kvOff+d]; s*=scale; float e=exp(s-m); sum+=e; for(int d=0;d<64;d++) acc[d]+=e*V[j*dkv+kvOff+d]; }\n"
     "  for(int d=0;d<64;d++) O[i*dm+qOff+d]=acc[d]/sum;\n"
     "}\n";

static id<MTLComputePipelineState> gMHA = nil;
// dk==64 specialization of the two-pass kernel, same reason as mha_decode64_f32: a runtime
// trip count makes acc[] dynamically indexed, so it spills out of registers.
static id<MTLComputePipelineState> gMHA64 = nil;

static int ensure_mha(void) {
    if (gMHA != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kMHASource options:nil error:&err];
    if (lib == nil) return -10;
    id<MTLFunction> fn = [lib newFunctionWithName:@"mha_f32"];
    if (fn == nil) return -11;
    gMHA = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    if (gMHA == nil) return -12;
    id<MTLFunction> fn64 = [lib newFunctionWithName:@"mha64_f32"];
    if (fn64 != nil) gMHA64 = [gDevice newComputePipelineStateWithFunction:fn64 error:&err];
    return 0;
}

int mtl_mha_f32(const float* Q, const float* K, const float* V, float* O,
                int sq, int sk, int dm, int heads, int kvHeads, int dk,
                int causal, int window, float scale) {
    if (ensure_init() != 0) return -1;
    if (ensure_mha() != 0) return -5;
    OP_BEGIN;
    @autoreleasepool {
        int dkv = kvHeads * dk;
        size_t qLen = (size_t)sq * dm * sizeof(float);
        size_t kvLen = (size_t)sk * dkv * sizeof(float);

        id<MTLBuffer> qb = pool_in(Q, qLen);
        id<MTLBuffer> kb = pool_in(K, kvLen);
        id<MTLBuffer> vb = pool_in(V, kvLen);
        id<MTLBuffer> ob = pool_buf(qLen);
        int P[8] = {sq, sk, dm, heads, kvHeads, dk, causal, window};
        float FP[1] = {scale};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        id<MTLBuffer> fpb = pool_in(FP, sizeof(FP));
        if (qb == nil || kb == nil || vb == nil || ob == nil || pb == nil || fpb == nil) return -2;

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:(dk == 64 && gMHA64 != nil) ? gMHA64 : gMHA];
        [enc setBuffer:qb offset:0 atIndex:0];
        [enc setBuffer:kb offset:0 atIndex:1];
        [enc setBuffer:vb offset:0 atIndex:2];
        [enc setBuffer:ob offset:0 atIndex:3];
        [enc setBuffer:pb offset:0 atIndex:4];
        [enc setBuffer:fpb offset:0 atIndex:5];
        int total = heads * sq;
        // 64 threads/threadgroup, NOT maxTotalThreadsPerThreadgroup: this kernel keeps a
        // float acc[128] register array per thread, and large threadgroups collapse
        // occupancy (measured 2.2× slower than the identical 64-wide Vulkan kernel). §T337
        NSUInteger tg = 64;
        if ((NSUInteger)total < tg) tg = (NSUInteger)total;
        [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(O, ob.contents, qLen);
        return 0;
    }
}

// mtl_recorder_mha encodes O = attention(Q,K,V) over device buffers into the recorder's
// command buffer, with SEPARATE query/key lengths (sq queries against sk cached keys) — the
// decode-against-KV-cache shape (sq=1, sk=cacheLen). Q,O are [sq,dm]; K,V are [sk,kvHeads*dk].
// One thread per (head, query-row); causal aligns via off=sk-sq. No commit.
// mha_decode_f32 (§T428): COOPERATIVE single-query attention for the batched decoder. The two-pass
// mha_f32 kernel runs ONE thread per (head, query row) — at decode (sq=1) that is `heads` threads on
// the whole GPU, each streaming all sk cached keys serially, so step time exploded linearly with
// context (242ms @L=1920 vs a <1ms floor). Here ONE SIMDGROUP (32 lanes) works per head: lanes
// partition the keys, each keeps an online-softmax partial (m, l, acc[dk]) in registers, and the
// combine uses simd_max/simd_shuffle_down (the standard (m,l,acc) merge) — no threadgroup memory,
// no atomics. dk ≤ 128.
static NSString* const kMHADecodeSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void mha_decode_f32(device const float* Q [[buffer(0)]],\n"
     "                           device const float* K [[buffer(1)]],\n"
     "                           device const float* V [[buffer(2)]],\n"
     "                           device float* O [[buffer(3)]],\n"
     "                           constant int* P [[buffer(4)]],\n"
     "                           constant float* FP [[buffer(5)]],\n"
     "                           uint2 tg [[threadgroup_position_in_grid]],\n"
     "                           uint lane [[thread_index_in_simdgroup]]) {\n"
     "  int sq=P[0], sk=P[1], dm=P[2], heads=P[3], kvHeads=P[4], dk=P[5], causal=P[6];\n"
     "  float scale=FP[0];\n"
     "  int h=(int)tg.x, i=(int)tg.y;\n"
     "  if (h >= heads || i >= sq) return;\n"
     "  int rep=heads/kvHeads, dkv=kvHeads*dk;\n"
     "  int qOff=h*dk, kvOff=(h/rep)*dk;\n"
     "  int jmax = causal ? (sk - sq + i + 1) : sk;\n"
     "  float q[128]; for (int d=0; d<dk; d++) q[d]=Q[i*dm+qOff+d];\n"
     "  float m=-INFINITY, l=0.0f; float acc[128]; for (int d=0; d<dk; d++) acc[d]=0.0f;\n"
     "  for (int j=(int)lane; j<jmax; j+=32) {\n"
     "    float s=0.0f; for (int d=0; d<dk; d++) s+=q[d]*K[j*dkv+kvOff+d]; s*=scale;\n"
     "    float mNew=max(m,s); float corr=exp(m-mNew); float p=exp(s-mNew);\n"
     "    l=corr*l+p; for (int d=0; d<dk; d++) acc[d]=corr*acc[d]+p*V[j*dkv+kvOff+d]; m=mNew;\n"
     "  }\n"
     "  // simdgroup merge of the (m, l, acc) online-softmax partials (tree over 32 lanes).\n"
     "  for (uint off=16; off>0; off>>=1) {\n"
     "    float mo=simd_shuffle_down(m,off); float lo=simd_shuffle_down(l,off);\n"
     "    float M=max(m,mo);\n"
     "    // guard the both-empty case: (-inf)-(-inf) = NaN would poison the merge (sk<32 lanes).\n"
     "    float c1=(M==-INFINITY)?0.0f:exp(m-M), c2=(M==-INFINITY)?0.0f:exp(mo-M);\n"
     "    for (int d=0; d<dk; d++) { float ao=simd_shuffle_down(acc[d],off); acc[d]=c1*acc[d]+c2*ao; }\n"
     "    l=c1*l+c2*lo; m=M;\n"
     "  }\n"
     "  if (lane==0) { for (int d=0; d<dk; d++) O[i*dm+qOff+d]=acc[d]/l; }\n"
     "}\n"
     "// Split-K (flash-decoding) attention for sq==1, dk==64.\n"
     "//\n"
     "// The per-head kernel dispatches heads threadgroups of 32 threads — ~1024 threads for the whole\n"
     "// GPU — so decode attention runs at a few percent occupancy and cannot hide its own memory\n"
     "// latency. Here each (head, key-chunk) pair gets its own threadgroup, multiplying parallelism by\n"
     "// the chunk count, and a second pass merges the per-chunk online-softmax partials.\n"
     "//\n"
     "// Pass 1 writes, per (head, chunk): m, l, then dk accumulators. The merge is the same (m,l,acc)\n"
     "// combination the single-pass kernel does across lanes, just across chunks instead.\n"
     "kernel void mha_dec_splitk_p1(device const float* Q [[buffer(0)]],\n"
     "                              device const float* K [[buffer(1)]],\n"
     "                              device const float* V [[buffer(2)]],\n"
     "                              device float* PART [[buffer(3)]],\n"
     "                              constant int* P [[buffer(4)]],\n"
     "                              constant float* FP [[buffer(5)]],\n"
     "                              uint2 tg [[threadgroup_position_in_grid]],\n"
     "                              uint lane [[thread_index_in_simdgroup]]) {\n"
     "  const int DK=64;\n"
     "  int sk=P[1], dm=P[2], heads=P[3], kvHeads=P[4], nchunk=P[7];\n"
     "  float scale=FP[0];\n"
     "  int h=(int)tg.x, c=(int)tg.y;\n"
     "  if (h>=heads || c>=nchunk) return;\n"
     "  int rep=heads/kvHeads, dkv=kvHeads*DK;\n"
     "  int kvOff=(h/rep)*DK;\n"
     "  int per=(sk+nchunk-1)/nchunk;\n"
     "  int j0=c*per, j1=min(sk, j0+per);\n"
     "  float q[DK]; for (int d=0; d<DK; d++) q[d]=Q[h*DK+d];\n"
     "  float m=-INFINITY, l=0.0f, acc[DK];\n"
     "  for (int d=0; d<DK; d++) acc[d]=0.0f;\n"
     "  for (int j=j0+(int)lane; j<j1; j+=32){\n"
     "    float sdot=0.0f; for (int d=0; d<DK; d++) sdot+=q[d]*K[j*dkv+kvOff+d]; sdot*=scale;\n"
     "    float mNew=max(m,sdot); float corr=exp(m-mNew); float pw=exp(sdot-mNew);\n"
     "    l=corr*l+pw; for (int d=0; d<DK; d++) acc[d]=corr*acc[d]+pw*V[j*dkv+kvOff+d]; m=mNew;\n"
     "  }\n"
     "  for (uint off=16; off>0; off>>=1){\n"
     "    float mo=simd_shuffle_down(m,off), lo=simd_shuffle_down(l,off);\n"
     "    float M=max(m,mo);\n"
     "    float c1=(M==-INFINITY)?0.0f:exp(m-M), c2=(M==-INFINITY)?0.0f:exp(mo-M);\n"
     "    for (int d=0; d<DK; d++){ float ao=simd_shuffle_down(acc[d],off); acc[d]=c1*acc[d]+c2*ao; }\n"
     "    l=c1*l+c2*lo; m=M;\n"
     "  }\n"
     "  if (lane==0){\n"
     "    int base=(h*nchunk+c)*(DK+2);\n"
     "    PART[base]=m; PART[base+1]=l;\n"
     "    for (int d=0; d<DK; d++) PART[base+2+d]=acc[d];\n"
     "  }\n"
     "}\n"
     "// Split-K pass 1, dk split across LANE PAIRS.\n"
     "//\n"
     "// The variant above holds q[64] and acc[64] per thread — 128 registers of arrays — which caps its\n"
     "// pipeline at 384 threads/threadgroup and limits how many simdgroups a core can host. Attention is\n"
     "// latency-bound (8-14%% of bandwidth, ~1%% of FLOP peak), so occupancy is the lever that is left.\n"
     "//\n"
     "// Here lanes 2i and 2i+1 cooperate on key i: lane 2i owns dims 0..31, lane 2i+1 owns dims 32..63.\n"
     "// Per-thread arrays halve to q[32]+acc[32]. Sixteen keys are in flight per iteration instead of\n"
     "// 32, so the loop runs twice as many iterations, and each key costs one extra simd_shuffle_xor to\n"
     "// complete its dot product across the pair.\n"
     "//\n"
     "// Both lanes of a pair see the SAME s after that reduction, so m and l evolve identically on both\n"
     "// and the online-softmax state stays consistent. The final merge therefore runs over lanes of\n"
     "// matching parity — widths 2,4,8,16 rather than 1,2,4,8,16 — leaving lane 0 holding the merged\n"
     "// low half and lane 1 the high half.\n"
     "kernel void mha_dec_splitk_p1h(device const float* Q [[buffer(0)]],\n"
     "                               device const float* K [[buffer(1)]],\n"
     "                               device const float* V [[buffer(2)]],\n"
     "                               device float* PART [[buffer(3)]],\n"
     "                               constant int* P [[buffer(4)]],\n"
     "                               constant float* FP [[buffer(5)]],\n"
     "                               uint2 tg [[threadgroup_position_in_grid]],\n"
     "                               uint lane [[thread_index_in_simdgroup]]) {\n"
     "  const int DK=64, H=32;\n"
     "  int sk=P[1], heads=P[3], kvHeads=P[4], nchunk=P[7];\n"
     "  float scale=FP[0];\n"
     "  int h=(int)tg.x, c=(int)tg.y;\n"
     "  if (h>=heads || c>=nchunk) return;\n"
     "  int rep=heads/kvHeads, dkv=kvHeads*DK;\n"
     "  int kvOff=(h/rep)*DK;\n"
     "  int per=(sk+nchunk-1)/nchunk;\n"
     "  int j0=c*per, j1=min(sk, j0+per);\n"
     "  int slot=(int)(lane>>1), hlf=(int)(lane&1), off=hlf*H;\n"
     "  float q[H]; for (int d=0; d<H; d++) q[d]=Q[h*DK+off+d];\n"
     "  float m=-INFINITY, l=0.0f, acc[H];\n"
     "  for (int d=0; d<H; d++) acc[d]=0.0f;\n"
     "  for (int j=j0+slot; j<j1; j+=16){\n"
     "    float sp=0.0f; for (int d=0; d<H; d++) sp+=q[d]*K[j*dkv+kvOff+off+d];\n"
     "    sp += simd_shuffle_xor(sp, 1);\n"
     "    float sdot=sp*scale;\n"
     "    float mNew=max(m,sdot); float corr=exp(m-mNew); float pw=exp(sdot-mNew);\n"
     "    l=corr*l+pw; for (int d=0; d<H; d++) acc[d]=corr*acc[d]+pw*V[j*dkv+kvOff+off+d]; m=mNew;\n"
     "  }\n"
     "  for (uint w=2; w<32; w<<=1){\n"
     "    float mo=simd_shuffle_xor(m,w), lo=simd_shuffle_xor(l,w);\n"
     "    float M=max(m,mo);\n"
     "    float c1=(M==-INFINITY)?0.0f:exp(m-M), c2=(M==-INFINITY)?0.0f:exp(mo-M);\n"
     "    for (int d=0; d<H; d++){ float ao=simd_shuffle_xor(acc[d],w); acc[d]=c1*acc[d]+c2*ao; }\n"
     "    l=c1*l+c2*lo; m=M;\n"
     "  }\n"
     "  if (lane<2){\n"
     "    int base=(h*nchunk+c)*(DK+2);\n"
     "    if (lane==0){ PART[base]=m; PART[base+1]=l; }\n"
     "    for (int d=0; d<H; d++) PART[base+2+off+d]=acc[d];\n"
     "  }\n"
     "}\n"
     "// Split-K pass 1, dk split across LANE QUADS — the default. Lanes 4i..4i+3 own 16 dims each of\n"
     "// key i, so 8 keys are in flight and each key's 64 floats are covered by four adjacent lanes.\n"
     "//\n"
     "// This was a prediction from the pair variant's post-mortem: that win was mostly coalescing\n"
     "// rather than the register relief it was designed for, so fewer and wider read streams should\n"
     "// help again. It does — 1.17x/1.05x/1.18x over the pair variant at sk=512/1024/2048 — which is\n"
     "// the first time in this campaign a mechanism predicted the NEXT step correctly rather than\n"
     "// being reconstructed after the fact.\n"
     "//\n"
     "// End to end it is only ~1.0-1.5%% at long context, inside the noise floor, because attention is\n"
     "// a much smaller share of a token after the pair variant's 2.9x. Kept because the kernel gain is\n"
     "// reproducible and the accuracy is unchanged, not on an end-to-end claim.\n"
     "kernel void mha_dec_splitk_p1q(device const float* Q [[buffer(0)]],\n"
     "                               device const float* K [[buffer(1)]],\n"
     "                               device const float* V [[buffer(2)]],\n"
     "                               device float* PART [[buffer(3)]],\n"
     "                               constant int* P [[buffer(4)]],\n"
     "                               constant float* FP [[buffer(5)]],\n"
     "                               uint2 tg [[threadgroup_position_in_grid]],\n"
     "                               uint lane [[thread_index_in_simdgroup]]) {\n"
     "  const int DK=64, H=16;\n"
     "  int sk=P[1], heads=P[3], kvHeads=P[4], nchunk=P[7];\n"
     "  float scale=FP[0];\n"
     "  int h=(int)tg.x, c=(int)tg.y;\n"
     "  if (h>=heads || c>=nchunk) return;\n"
     "  int rep=heads/kvHeads, dkv=kvHeads*DK;\n"
     "  int kvOff=(h/rep)*DK;\n"
     "  int per=(sk+nchunk-1)/nchunk;\n"
     "  int j0=c*per, j1=min(sk, j0+per);\n"
     "  int slot=(int)(lane>>2), qrt=(int)(lane&3), off=qrt*H;\n"
     "  float q[H]; for (int d=0; d<H; d++) q[d]=Q[h*DK+off+d];\n"
     "  float m=-INFINITY, l=0.0f, acc[H];\n"
     "  for (int d=0; d<H; d++) acc[d]=0.0f;\n"
     "  for (int j=j0+slot; j<j1; j+=8){\n"
     "    float sp=0.0f; for (int d=0; d<H; d++) sp+=q[d]*K[j*dkv+kvOff+off+d];\n"
     "    sp += simd_shuffle_xor(sp, 1);\n"
     "    sp += simd_shuffle_xor(sp, 2);\n"
     "    float sdot=sp*scale;\n"
     "    float mNew=max(m,sdot); float corr=exp(m-mNew); float pw=exp(sdot-mNew);\n"
     "    l=corr*l+pw; for (int d=0; d<H; d++) acc[d]=corr*acc[d]+pw*V[j*dkv+kvOff+off+d]; m=mNew;\n"
     "  }\n"
     "  for (uint w=4; w<32; w<<=1){\n"
     "    float mo=simd_shuffle_xor(m,w), lo=simd_shuffle_xor(l,w);\n"
     "    float M=max(m,mo);\n"
     "    float c1=(M==-INFINITY)?0.0f:exp(m-M), c2=(M==-INFINITY)?0.0f:exp(mo-M);\n"
     "    for (int d=0; d<H; d++){ float ao=simd_shuffle_xor(acc[d],w); acc[d]=c1*acc[d]+c2*ao; }\n"
     "    l=c1*l+c2*lo; m=M;\n"
     "  }\n"
     "  if (lane<4){\n"
     "    int base=(h*nchunk+c)*(DK+2);\n"
     "    if (lane==0){ PART[base]=m; PART[base+1]=l; }\n"
     "    for (int d=0; d<H; d++) PART[base+2+off+d]=acc[d];\n"
     "  }\n"
     "}\n"
     "kernel void mha_dec_splitk_p1q_f16kv(device const float* Q [[buffer(0)]],\n"
     "                                     device const half* K [[buffer(1)]],\n"
     "                                     device const half* V [[buffer(2)]],\n"
     "                                     device float* PART [[buffer(3)]],\n"
     "                                     constant int* P [[buffer(4)]],\n"
     "                                     constant float* FP [[buffer(5)]],\n"
     "                                     uint2 tg [[threadgroup_position_in_grid]],\n"
     "                                     uint lane [[thread_index_in_simdgroup]]) {\n"
     "  const int DK=64, H=16;\n"
     "  int sk=P[1], heads=P[3], kvHeads=P[4], nchunk=P[7];\n"
     "  float scale=FP[0];\n"
     "  int h=(int)tg.x, c=(int)tg.y;\n"
     "  if (h>=heads || c>=nchunk) return;\n"
     "  int rep=heads/kvHeads, dkv=kvHeads*DK;\n"
     "  int kvOff=(h/rep)*DK;\n"
     "  int per=(sk+nchunk-1)/nchunk;\n"
     "  int j0=c*per, j1=min(sk, j0+per);\n"
     "  int slot=(int)(lane>>2), qrt=(int)(lane&3), off=qrt*H;\n"
     "  float q[H]; for (int d=0; d<H; d++) q[d]=Q[h*DK+off+d];\n"
     "  float m=-INFINITY, l=0.0f, acc[H];\n"
     "  for (int d=0; d<H; d++) acc[d]=0.0f;\n"
     "  for (int j=j0+slot; j<j1; j+=8){\n"
     "    float sp=0.0f; for (int d=0; d<H; d++) sp+=q[d]*float(K[j*dkv+kvOff+off+d]);\n"
     "    sp += simd_shuffle_xor(sp, 1);\n"
     "    sp += simd_shuffle_xor(sp, 2);\n"
     "    float sdot=sp*scale;\n"
     "    float mNew=max(m,sdot); float corr=exp(m-mNew); float pw=exp(sdot-mNew);\n"
     "    l=corr*l+pw; for (int d=0; d<H; d++) acc[d]=corr*acc[d]+pw*float(V[j*dkv+kvOff+off+d]); m=mNew;\n"
     "  }\n"
     "  for (uint w=4; w<32; w<<=1){\n"
     "    float mo=simd_shuffle_xor(m,w), lo=simd_shuffle_xor(l,w);\n"
     "    float M=max(m,mo);\n"
     "    float c1=(M==-INFINITY)?0.0f:exp(m-M), c2=(M==-INFINITY)?0.0f:exp(mo-M);\n"
     "    for (int d=0; d<H; d++){ float ao=simd_shuffle_xor(acc[d],w); acc[d]=c1*acc[d]+c2*ao; }\n"
     "    l=c1*l+c2*lo; m=M;\n"
     "  }\n"
     "  if (lane<4){\n"
     "    int base=(h*nchunk+c)*(DK+2);\n"
     "    if (lane==0){ PART[base]=m; PART[base+1]=l; }\n"
     "    for (int d=0; d<H; d++) PART[base+2+off+d]=acc[d];\n"
     "  }\n"
     "}\n"
     "// One threadgroup owns one head: SIMD groups produce chunk partials, then SIMD group 0\n"
     "// merges them from threadgroup memory. This removes the global partial buffer and pass 2.\n"
     "kernel void mha_dec_splitk_fused_q_f16kv(device const float* Q [[buffer(0)]],\n"
     "                                            device const half* K [[buffer(1)]],\n"
     "                                            device const half* V [[buffer(2)]],\n"
     "                                            device float* O [[buffer(3)]],\n"
     "                                            constant int* P [[buffer(4)]],\n"
     "                                            constant float* FP [[buffer(5)]],\n"
     "                                            threadgroup float* PART [[threadgroup(0)]],\n"
     "                                            uint h [[threadgroup_position_in_grid]],\n"
     "                                            ushort lane [[thread_index_in_simdgroup]],\n"
     "                                            ushort chunk [[simdgroup_index_in_threadgroup]]) {\n"
     "  const int DK=64, H=16;\n"
     "  int sk=P[1], heads=P[3], kvHeads=P[4], nchunk=P[7], c=(int)chunk;\n"
     "  if ((int)h>=heads || c>=nchunk) return;\n"
     "  int rep=heads/kvHeads, dkv=kvHeads*DK, kvOff=((int)h/rep)*DK;\n"
     "  int per=(sk+nchunk-1)/nchunk, j0=c*per, j1=min(sk,j0+per);\n"
     "  int slot=(int)(lane>>2), qrt=(int)(lane&3), off=qrt*H;\n"
     "  float q[H]; for (int d=0; d<H; d++) q[d]=Q[(int)h*DK+off+d];\n"
     "  float m=-INFINITY, l=0.0f, acc[H];\n"
     "  for (int d=0; d<H; d++) acc[d]=0.0f;\n"
     "  for (int j=j0+slot; j<j1; j+=8){\n"
     "    float sp=0.0f; for (int d=0; d<H; d++) sp+=q[d]*float(K[j*dkv+kvOff+off+d]);\n"
     "    sp+=simd_shuffle_xor(sp,1); sp+=simd_shuffle_xor(sp,2);\n"
     "    float sdot=sp*FP[0], mNew=max(m,sdot), corr=exp(m-mNew), pw=exp(sdot-mNew);\n"
     "    l=corr*l+pw; for (int d=0; d<H; d++) acc[d]=corr*acc[d]+pw*float(V[j*dkv+kvOff+off+d]); m=mNew;\n"
     "  }\n"
     "  for (uint w=4; w<32; w<<=1){\n"
     "    float mo=simd_shuffle_xor(m,w), lo=simd_shuffle_xor(l,w), M=max(m,mo);\n"
     "    float c1=(M==-INFINITY)?0.0f:exp(m-M), c2=(M==-INFINITY)?0.0f:exp(mo-M);\n"
     "    for (int d=0; d<H; d++){ float ao=simd_shuffle_xor(acc[d],w); acc[d]=c1*acc[d]+c2*ao; }\n"
     "    l=c1*l+c2*lo; m=M;\n"
     "  }\n"
     "  if (lane<4){\n"
     "    int base=c*(DK+2);\n"
     "    if (lane==0){ PART[base]=m; PART[base+1]=l; }\n"
     "    for (int d=0; d<H; d++) PART[base+2+off+d]=acc[d];\n"
     "  }\n"
     "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  if (c!=0) return;\n"
     "  int d0=(int)lane*2, d1=d0+1; float a0=0.0f, a1=0.0f; m=-INFINITY; l=0.0f;\n"
     "  for (int k=0; k<nchunk; k++){\n"
     "    int base=k*(DK+2); float c1=0.0f, c2=0.0f; int valid=0;\n"
     "    if (lane==0){\n"
     "      float mc=PART[base], lc=PART[base+1], M=max(m,mc);\n"
     "      if (M!=-INFINITY){ c1=exp(m-M); c2=exp(mc-M); l=c1*l+c2*lc; m=M; valid=1; }\n"
     "    }\n"
     "    valid=simd_broadcast_first(valid); c1=simd_broadcast_first(c1); c2=simd_broadcast_first(c2);\n"
     "    if (valid){ a0=c1*a0+c2*PART[base+2+d0]; a1=c1*a1+c2*PART[base+2+d1]; }\n"
     "  }\n"
     "  float mergedL=simd_broadcast_first(l);\n"
     "  O[(int)h*DK+d0]=a0/mergedL; O[(int)h*DK+d1]=a1/mergedL;\n"
     "}\n"
     "kernel void mha_dec_splitk_p2(device const float* PART [[buffer(0)]],\n"
     "                              device float* O [[buffer(1)]],\n"
     "                              constant int* P [[buffer(2)]],\n"
     "                              uint tg [[threadgroup_position_in_grid]],\n"
     "                              uint lane [[thread_index_in_simdgroup]]) {\n"
     "  const int DK=64;\n"
     "  int heads=P[3], nchunk=P[7];\n"
     "  int h=(int)tg;\n"
     "  if (h>=heads) return;\n"
     "  // Each lane owns two consecutive values. Merge chunks in their original order.\n"
     "  float2 acc=0.0f;\n"
     "  float m=-INFINITY, l=0.0f;\n"
     "  for (int c=0; c<nchunk; c++){\n"
     "    int base=(h*nchunk+c)*(DK+2);\n"
     "    float previousWeight=0.0f, chunkWeight=0.0f;\n"
     "    bool valid=false;\n"
     "    if (lane==0){\n"
     "      float mc=PART[base], mergedMax=max(m,mc);\n"
     "      if (mergedMax!=-INFINITY){\n"
     "        previousWeight=exp(m-mergedMax);\n"
     "        chunkWeight=exp(mc-mergedMax);\n"
     "        l=previousWeight*l+chunkWeight*PART[base+1];\n"
     "        m=mergedMax;\n"
     "        valid=true;\n"
     "      }\n"
     "    }\n"
     "    previousWeight=simd_broadcast_first(previousWeight);\n"
     "    chunkWeight=simd_broadcast_first(chunkWeight);\n"
     "    if (simd_broadcast_first(uint(valid))){\n"
     "      // Each partial has a two-float header and an even value count.\n"
     "      device const float2* values=(device const float2*)(PART+base+2);\n"
     "      acc=previousWeight*acc+chunkWeight*values[lane];\n"
     "    }\n"
     "  }\n"
     "  float mergedL=simd_broadcast_first(l);\n"
     "  device float2* out=(device float2*)(O+h*DK);\n"
     "  out[lane]=acc/mergedL;\n"
     "}\n"
     "template<int DK>\n"
     "inline void mha_decode_fixed_f32(device const float* Q,\n"
     "                           device const float* K,\n"
     "                           device const float* V,\n"
     "                           device float* O,\n"
     "                           constant int* P,\n"
     "                           constant float* FP,\n"
     "                           uint2 tg,\n"
     "                           uint lane) {\n"
     "  int sq=P[0], sk=P[1], dm=P[2], heads=P[3], kvHeads=P[4], dk=P[5], causal=P[6];\n"
     "  float scale=FP[0];\n"
     "  int h=(int)tg.x, i=(int)tg.y;\n"
     "  if (h >= heads || i >= sq) return;\n"
     "  int rep=heads/kvHeads, dkv=kvHeads*dk;\n"
     "  int qOff=h*dk, kvOff=(h/rep)*dk;\n"
     "  int jmax = causal ? (sk - sq + i + 1) : sk;\n"
     "  float q[DK]; for (int d=0; d<DK; d++) q[d]=Q[i*dm+qOff+d];\n"
     "  float m=-INFINITY, l=0.0f; float acc[DK]; for (int d=0; d<DK; d++) acc[d]=0.0f;\n"
     "  for (int j=(int)lane; j<jmax; j+=32) {\n"
     "    float s=0.0f; for (int d=0; d<DK; d++) s+=q[d]*K[j*dkv+kvOff+d]; s*=scale;\n"
     "    float mNew=max(m,s); float corr=exp(m-mNew); float p=exp(s-mNew);\n"
     "    l=corr*l+p; for (int d=0; d<DK; d++) acc[d]=corr*acc[d]+p*V[j*dkv+kvOff+d]; m=mNew;\n"
     "  }\n"
     "  // simdgroup merge of the (m, l, acc) online-softmax partials (tree over 32 lanes).\n"
     "  for (uint off=16; off>0; off>>=1) {\n"
     "    float mo=simd_shuffle_down(m,off); float lo=simd_shuffle_down(l,off);\n"
     "    float M=max(m,mo);\n"
     "    // guard the both-empty case: (-inf)-(-inf) = NaN would poison the merge (sk<32 lanes).\n"
     "    float c1=(M==-INFINITY)?0.0f:exp(m-M), c2=(M==-INFINITY)?0.0f:exp(mo-M);\n"
     "    for (int d=0; d<DK; d++) { float ao=simd_shuffle_down(acc[d],off); acc[d]=c1*acc[d]+c2*ao; }\n"
     "    l=c1*l+c2*lo; m=M;\n"
     "  }\n"
     "  if (lane==0) { for (int d=0; d<DK; d++) O[i*dm+qOff+d]=acc[d]/l; }\n"
     "}\n"
     "kernel void mha_decode32_f32(device const float* Q [[buffer(0)]],\n"
     "                           device const float* K [[buffer(1)]],\n"
     "                           device const float* V [[buffer(2)]],\n"
     "                           device float* O [[buffer(3)]],\n"
     "                           constant int* P [[buffer(4)]],\n"
     "                           constant float* FP [[buffer(5)]],\n"
     "                           uint2 tg [[threadgroup_position_in_grid]],\n"
     "                           uint lane [[thread_index_in_simdgroup]]) {\n"
     "  mha_decode_fixed_f32<32>(Q,K,V,O,P,FP,tg,lane);\n"
     "}\n"
     "kernel void mha_decode64_f32(device const float* Q [[buffer(0)]],\n"
     "                           device const float* K [[buffer(1)]],\n"
     "                           device const float* V [[buffer(2)]],\n"
     "                           device float* O [[buffer(3)]],\n"
     "                           constant int* P [[buffer(4)]],\n"
     "                           constant float* FP [[buffer(5)]],\n"
     "                           uint2 tg [[threadgroup_position_in_grid]],\n"
     "                           uint lane [[thread_index_in_simdgroup]]) {\n"
     "  mha_decode_fixed_f32<64>(Q,K,V,O,P,FP,tg,lane);\n"
     "}\n"
     "kernel void mha_decode128_f32(device const float* Q [[buffer(0)]],\n"
     "                           device const float* K [[buffer(1)]],\n"
     "                           device const float* V [[buffer(2)]],\n"
     "                           device float* O [[buffer(3)]],\n"
     "                           constant int* P [[buffer(4)]],\n"
     "                           constant float* FP [[buffer(5)]],\n"
     "                           uint2 tg [[threadgroup_position_in_grid]],\n"
     "                           uint lane [[thread_index_in_simdgroup]]) {\n"
     "  mha_decode_fixed_f32<128>(Q,K,V,O,P,FP,tg,lane);\n"
     "}\n"
     "kernel void mha_decode64_f16kv(device const float* Q [[buffer(0)]],\n"
     "                               device const half* K [[buffer(1)]],\n"
     "                               device const half* V [[buffer(2)]],\n"
     "                               device float* O [[buffer(3)]],\n"
     "                               constant int* P [[buffer(4)]],\n"
     "                               constant float* FP [[buffer(5)]],\n"
     "                               uint2 tg [[threadgroup_position_in_grid]],\n"
     "                               uint lane [[thread_index_in_simdgroup]]) {\n"
     "  int sq=P[0], sk=P[1], dm=P[2], heads=P[3], kvHeads=P[4], causal=P[6];\n"
     "  float scale=FP[0];\n"
     "  int h=(int)tg.x, i=(int)tg.y;\n"
     "  if (h >= heads || i >= sq) return;\n"
     "  int rep=heads/kvHeads, dkv=kvHeads*64;\n"
     "  int qOff=h*64, kvOff=(h/rep)*64;\n"
     "  int jmax = causal ? (sk - sq + i + 1) : sk;\n"
     "  float q[64]; for (int d=0; d<64; d++) q[d]=Q[i*dm+qOff+d];\n"
     "  float m=-INFINITY, l=0.0f; float acc[64]; for (int d=0; d<64; d++) acc[d]=0.0f;\n"
     "  for (int j=(int)lane; j<jmax; j+=32) {\n"
     "    float s=0.0f; for (int d=0; d<64; d++) s+=q[d]*float(K[j*dkv+kvOff+d]); s*=scale;\n"
     "    float mNew=max(m,s); float corr=exp(m-mNew); float p=exp(s-mNew);\n"
     "    l=corr*l+p; for (int d=0; d<64; d++) acc[d]=corr*acc[d]+p*float(V[j*dkv+kvOff+d]); m=mNew;\n"
     "  }\n"
     "  for (uint off=16; off>0; off>>=1) {\n"
     "    float mo=simd_shuffle_down(m,off); float lo=simd_shuffle_down(l,off);\n"
     "    float M=max(m,mo);\n"
     "    float c1=(M==-INFINITY)?0.0f:exp(m-M), c2=(M==-INFINITY)?0.0f:exp(mo-M);\n"
     "    for (int d=0; d<64; d++) { float ao=simd_shuffle_down(acc[d],off); acc[d]=c1*acc[d]+c2*ao; }\n"
     "    l=c1*l+c2*lo; m=M;\n"
     "  }\n"
     "  if (lane==0) { for (int d=0; d<64; d++) O[i*dm+qOff+d]=acc[d]/l; }\n"
     "}\n"
     "// Each SIMD group computes scores for 32 keys, then accumulates its\n"
     "// value columns. Wide values split across independent column groups.\n"
     "constant bool reuseRectScores [[function_constant(0)]];\n"
     "constant bool rectHalfKV [[function_constant(1)]];\n"
     "kernel void mha_rect_f32(device const float *q [[buffer(0)]],\n"
     "    device const uchar *k [[buffer(1)]], device const uchar *v [[buffer(2)]],\n"
     "    device float *out [[buffer(3)]], constant int *p [[buffer(4)]],\n"
     "    constant float &scale [[buffer(5)]], uint3 group [[threadgroup_position_in_grid]],\n"
     "    ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]],\n"
     "    ushort groups [[simdgroups_per_threadgroup]],\n"
     "    device const float *scores [[buffer(6), function_constant(reuseRectScores)]]) {\n"
     "    int sq=p[0], sk=p[1], heads=p[2], kvHeads=p[3], dqk=p[4], dv=p[5];\n"
     "    uint head=group.x, query=group.y, kvHead=head/(heads/kvHeads);\n"
     "    int queryEnd=sk-sq+int(query)+1;\n"
     "    int end=p[6] ? queryEnd : sk;\n"
     "    uint start=p[7] > 0 ? uint(max(0,queryEnd-p[7])) : 0;\n"
     "    uint col=128*group.z+lane;\n"
     "    device const float *queryRow=q+(ulong(query)*heads+head)*dqk;\n"
     "    float peak=-INFINITY, mass=0.0f;\n"
     "    float acc[4]={};\n"
     "\n"
     "    for (uint first=start+32*simd; first<uint(end); first+=32*groups) {\n"
     "        uint key=first+lane;\n"
     "        float score=-INFINITY;\n"
     "        if (key<uint(end) && reuseRectScores) {\n"
     "            score=scores[(ulong(query)*heads+head)*sk+key];\n"
     "        } else if (key<uint(end)) {\n"
     "            ulong keyOffset=(ulong(key)*kvHeads+kvHead)*dqk;\n"
     "            float dotProduct=0.0f;\n"
     "            if (dqk % 4 == 0) {\n"
     "                device const float4 *q4=(device const float4*)queryRow;\n"
     "                device const float4 *k4=(device const float4*)(((device const float*)k)+keyOffset);\n"
     "                device const half4 *kh4=(device const half4*)(((device const half*)k)+keyOffset);\n"
     "                for (int d=0; d<dqk/4; ++d) dotProduct+=dot(q4[d],rectHalfKV ? float4(kh4[d]) : k4[d]);\n"
     "            } else {\n"
     "                for (int d=0; d<dqk; ++d) dotProduct+=queryRow[d]*(rectHalfKV ? float(((device const half*)k)[keyOffset+d]) : ((device const float*)k)[keyOffset+d]);\n"
     "            }\n"
     "            score=dotProduct*scale;\n"
     "        }\n"
     "        float nextPeak=max(peak,simd_max(score));\n"
     "        float retain=exp(peak-nextPeak);\n"
     "        float probability=exp(score-nextPeak);\n"
     "        mass=retain*mass+simd_sum(probability);\n"
     "        peak=nextPeak;\n"
     "        #pragma clang loop unroll(full)\n"
     "        for (uint j=0; j<4; ++j) acc[j]*=retain;\n"
     "        for (uint j=0; j<min(32u,uint(end)-first); ++j) {\n"
     "            float weight=simd_broadcast(probability,j);\n"
     "            ulong valueOffset=ulong(first+j)*p[8]+ulong(kvHead)*dv;\n"
     "            #pragma clang loop unroll(full)\n"
     "            for (uint t=0; t<4; ++t) {\n"
     "                uint d=col+32*t;\n"
     "                if (d<uint(dv)) {\n"
     "                    float value=rectHalfKV ? float(((device const half*)v)[valueOffset+d]) : ((device const float*)v)[valueOffset+d];\n"
     "                    acc[t]=fma(weight,value,acc[t]);\n"
     "                }\n"
     "            }\n"
     "        }\n"
     "    }\n"
     "\n"
     "    device float *dst=out+(ulong(query)*heads+head)*dv;\n"
     "    if (groups==1) {\n"
     "        #pragma clang loop unroll(full)\n"
     "        for (uint t=0; t<4; ++t) {\n"
     "            uint d=col+32*t;\n"
     "            if (d<uint(dv)) dst[d]=acc[t]/mass;\n"
     "        }\n"
     "        return;\n"
     "    }\n"
     "    threadgroup float partials[8][128];\n"
     "    threadgroup float peaks[8], masses[8];\n"
     "    if (lane==0) { peaks[simd]=peak; masses[simd]=mass; }\n"
     "    #pragma clang loop unroll(full)\n"
     "    for (uint t=0; t<4; ++t) partials[simd][lane+32*t]=acc[t];\n"
     "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "    if (simd!=0) return;\n"
     "    float finalPeak=-INFINITY, finalMass=0.0f;\n"
     "    for (ushort part=0; part<groups; ++part) finalPeak=max(finalPeak,peaks[part]);\n"
     "    float values[4]={};\n"
     "    for (ushort part=0; part<groups; ++part) {\n"
     "        float weight=exp(peaks[part]-finalPeak);\n"
     "        finalMass+=weight*masses[part];\n"
     "        #pragma clang loop unroll(full)\n"
     "        for (uint t=0; t<4; ++t) values[t]=fma(weight,partials[part][lane+32*t],values[t]);\n"
     "    }\n"
     "    #pragma clang loop unroll(full)\n"
     "    for (uint t=0; t<4; ++t) {\n"
     "        uint d=col+32*t;\n"
     "        if (d<uint(dv)) dst[d]=values[t]/finalMass;\n"
     "    }\n"
     "}\n";

static id<MTLComputePipelineState> gMHADecode = nil;
// Specialize fixed widths so the compiler can unroll the per-lane arrays
// and keep narrow attention heads in registers.
static id<MTLComputePipelineState> gMHARect[2];
static id<MTLComputePipelineState> gMHARectValues[2];
static id<MTLComputePipelineState> gMHADecode32 = nil;
static id<MTLComputePipelineState> gMHADecode64 = nil;
static id<MTLComputePipelineState> gMHADecode128 = nil;
static id<MTLComputePipelineState> gMHADecode64F16KV = nil;
static id<MTLComputePipelineState> gSplitKP1 = nil;
static id<MTLComputePipelineState> gSplitKP1H = nil;
static id<MTLComputePipelineState> gSplitKP1Q = nil;
static id<MTLComputePipelineState> gSplitKP1QF16KV = nil;
static int gSplitKQuad = 1;  // quad supersedes the pair variant: 1.05-1.18x on the kernel
void mtl_set_splitk_quad(int on) { gSplitKQuad = on ? 1 : 0; }
static int gSplitKFused = 1;
void mtl_set_splitk_fused(int on) { gSplitKFused = on ? 1 : 0; }
static int gSplitKHalf = 1;  // measured 2.9x on the kernel, 1.31x on long-context decode
void mtl_set_splitk_half(int on) { gSplitKHalf = on ? 1 : 0; }
static id<MTLComputePipelineState> gSplitKP2 = nil;
static id<MTLComputePipelineState> gSplitKFusedQF16KV = nil;
static id<MTLBuffer> gSplitKPart = nil; static size_t gSplitKPartLen = 0;
static int gSplitKEnabled = 1;
static int gSplitKMaxChunks = 16;
static int gSplitKPerChunk = 128;  // keys per chunk; smaller = more threadgroups
void mtl_set_splitk_chunks(int n) { gSplitKMaxChunks = (n < 2) ? 2 : (n > 512 ? 512 : n); }
void mtl_set_splitk_perchunk(int n) { gSplitKPerChunk = (n < 16) ? 16 : n; }
void mtl_set_splitk_decode(int on) { gSplitKEnabled = on ? 1 : 0; }
static int ensure_mha_decode(void) {
    if (gMHADecode != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kMHADecodeSource options:nil error:&err];
    if (lib == nil) { fprintf(stderr, "metal: mha_decode library build failed: %s\n", err?[[err localizedDescription] UTF8String]:"?"); return -10; }
    id<MTLFunction> fn = [lib newFunctionWithName:@"mha_decode_f32"];
    if (fn == nil) return -11;
    gMHADecode = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    if (gMHADecode == nil) return -12;
    for (unsigned precision = 0; precision < 2; precision++) {
        MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
        bool halfKV = precision == 1, reuseScores = false;
        [constants setConstantValue:&halfKV type:MTLDataTypeBool atIndex:1];
        [constants setConstantValue:&reuseScores type:MTLDataTypeBool atIndex:0];
        id<MTLFunction> rect = [lib newFunctionWithName:@"mha_rect_f32" constantValues:constants error:&err];
        if (rect) gMHARect[precision] = [gDevice newComputePipelineStateWithFunction:rect error:&err];
        if (m2PrefillSource) {
            reuseScores = true;
            [constants setConstantValue:&reuseScores type:MTLDataTypeBool atIndex:0];
            rect = [lib newFunctionWithName:@"mha_rect_f32" constantValues:constants error:&err];
            if (rect) gMHARectValues[precision] = [gDevice newComputePipelineStateWithFunction:rect error:&err];
        }
    }
    id<MTLFunction> fn32 = [lib newFunctionWithName:@"mha_decode32_f32"];
    if (fn32 != nil) gMHADecode32 = [gDevice newComputePipelineStateWithFunction:fn32 error:&err];
    id<MTLFunction> fn64 = [lib newFunctionWithName:@"mha_decode64_f32"];
    if (fn64 != nil) gMHADecode64 = [gDevice newComputePipelineStateWithFunction:fn64 error:&err];
    id<MTLFunction> fn64f16kv = [lib newFunctionWithName:@"mha_decode64_f16kv"];
    if (fn64f16kv != nil) gMHADecode64F16KV = [gDevice newComputePipelineStateWithFunction:fn64f16kv error:&err];
    id<MTLFunction> fn128 = [lib newFunctionWithName:@"mha_decode128_f32"];
    if (fn128 != nil) gMHADecode128 = [gDevice newComputePipelineStateWithFunction:fn128 error:&err];
    id<MTLFunction> sp1 = [lib newFunctionWithName:@"mha_dec_splitk_p1"];
    id<MTLFunction> sp2 = [lib newFunctionWithName:@"mha_dec_splitk_p2"];
    if (sp1 != nil) gSplitKP1 = [gDevice newComputePipelineStateWithFunction:sp1 error:&err];
    id<MTLFunction> sp1q = [lib newFunctionWithName:@"mha_dec_splitk_p1q"];
    if (sp1q != nil) gSplitKP1Q = [gDevice newComputePipelineStateWithFunction:sp1q error:&err];
    id<MTLFunction> sp1qf16kv = [lib newFunctionWithName:@"mha_dec_splitk_p1q_f16kv"];
    if (sp1qf16kv != nil) gSplitKP1QF16KV = [gDevice newComputePipelineStateWithFunction:sp1qf16kv error:&err];
    id<MTLFunction> sfqf16kv = [lib newFunctionWithName:@"mha_dec_splitk_fused_q_f16kv"];
    if (sfqf16kv != nil) gSplitKFusedQF16KV = [gDevice newComputePipelineStateWithFunction:sfqf16kv error:&err];
    id<MTLFunction> sp1h = [lib newFunctionWithName:@"mha_dec_splitk_p1h"];
    if (sp1h != nil) gSplitKP1H = [gDevice newComputePipelineStateWithFunction:sp1h error:&err];
    else fprintf(stderr, "metal: mha_dec_splitk_p1h unavailable: %s\n", err?[[err localizedDescription] UTF8String]:"?");
    if (sp2 != nil) gSplitKP2 = [gDevice newComputePipelineStateWithFunction:sp2 error:&err];
    if (gSplitKP1 == nil || gSplitKP2 == nil)
        fprintf(stderr, "metal: split-k decode attention unavailable: %s\n", err?[[err localizedDescription] UTF8String]:"?");
    return 0;
}

// mtl_probe_pipeline_occupancy reports maxTotalThreadsPerThreadgroup for the decode attention
// pipelines. That number is set by register pressure: a kernel holding large per-thread arrays gets
// a low ceiling, which caps how many simdgroups a core can host and therefore how much memory
// latency can be hidden. 1024 means the compiler found room; a few hundred means it did not.
// Writes into out[0..2] = {generic, dk64, dk128}. Returns 0 on success.
int mtl_probe_pipeline_occupancy(int* out) {
    if (ensure_init() != 0) return -1;
    if (ensure_mha_decode() != 0) return -2;
    if (out == NULL) return -3;
    out[0] = gMHADecode   ? (int)gMHADecode.maxTotalThreadsPerThreadgroup   : -1;
    out[1] = gMHADecode64 ? (int)gMHADecode64.maxTotalThreadsPerThreadgroup : -1;
    out[2] = gMHADecode128? (int)gMHADecode128.maxTotalThreadsPerThreadgroup: -1;
    out[3] = gSplitKP1 ? (int)gSplitKP1.maxTotalThreadsPerThreadgroup : -1;
    out[4] = gSplitKP2 ? (int)gSplitKP2.maxTotalThreadsPerThreadgroup : -1;
    out[5] = gSplitKP1H ? (int)gSplitKP1H.maxTotalThreadsPerThreadgroup : -1;
    return 0;
}

static const NSUInteger sharedRectScoreLimit = 16u << 20;

static id<MTLComputePipelineState> shared_rect_score_pipeline(bool halfKV) {
    static dispatch_once_t init[2];
    static id<MTLComputePipelineState> pipelines[2];
    dispatch_once(&init[halfKV], ^{
        MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
        [constants setConstantValue:&halfKV type:MTLDataTypeBool atIndex:2];
        id<MTLFunction> fn = [m2_prefill_library() newFunctionWithName:@"shared_cache_scores"
            constantValues:constants error:NULL];
        if (fn) pipelines[halfKV] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    id<MTLComputePipelineState> pipeline = pipelines[halfKV];
    return pipeline.threadExecutionWidth == 32 && pipeline.maxTotalThreadsPerThreadgroup >= 128 ? pipeline : nil;
}

static void record_shared_rect_scores(void *rec, void *q, NSUInteger queryOffset, void *k,
                                       const int *params, float scale, id<MTLBuffer> scores,
                                       id<MTLComputePipelineState> pipeline) {
    NSUInteger rows = (NSUInteger)params[0] * params[2], keys = params[1];
    recorder_memory_barrier(rec);
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"mha.rect.scores");
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:(__bridge id<MTLBuffer>)q offset:queryOffset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)k offset:0 atIndex:1];
    [enc setBuffer:scores offset:0 atIndex:2];
    [enc setBytes:params length:5 * sizeof(int) atIndex:3];
    [enc setBytes:&scale length:sizeof(scale) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((keys + 31) / 32, (rows + 7) / 8, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
}

// Compute one score matrix for all value groups of a shared latent cache.
static id<MTLBuffer> encode_shared_rect_scores(void *rec, void *q, void *k, const int *params, float scale, bool halfKV) {
    NSUInteger rows = (NSUInteger)params[0] * params[2], keys = params[1];
    if (rows > sharedRectScoreLimit / sizeof(float) / keys) return nil;
    id<MTLComputePipelineState> pipeline = shared_rect_score_pipeline(halfKV);
    if (!pipeline) return nil;
    id<MTLBuffer> scores = recorder_prefill_scratch(rec, M2CachedScores, rows * keys * sizeof(float));
    if (scores) record_shared_rect_scores(rec, q, 0, k, params, scale, scores, pipeline);
    return scores;
}

static bool encode_shared_rect_prefill(void *rec, void *q, void *cache, void *out,
                                          const int *params, float scale, bool halfKV) {
    int sq = params[0], sk = params[1], heads = params[2], width = params[4], rank = params[5];
    // Bound the score workspace even when a large append reaches a long prefix.
    NSUInteger tile = MIN((NSUInteger)sq, sharedRectScoreLimit / sizeof(float) / sk / heads);
    if (tile < 16 || rank % 8 != 0 || !m2PrefillSource) return false;

    id<MTLComputePipelineState> scorePipe = shared_rect_score_pipeline(halfKV);
    if (!scorePipe) return false;
    static dispatch_once_t init;
    static id<MTLComputePipelineState> softmax;
    dispatch_once(&init, ^{
        id<MTLFunction> fn = [m2_prefill_library() newFunctionWithName:@"shared_cache_softmax"];
        if (fn) softmax = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    if (softmax.threadExecutionWidth != 32 || softmax.maxTotalThreadsPerThreadgroup < 128) return false;
    id<MTLBuffer> scores = recorder_prefill_scratch(rec, M2CachedScores, tile * heads * sk * sizeof(float));
    if (!scores) return false;

    MPSDataType cacheType = halfKV ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
    NSUInteger cacheStride = (NSUInteger)width * (halfKV ? sizeof(uint16_t) : sizeof(float));
    for (NSUInteger first = 0; first < (NSUInteger)sq; first += tile) {
        int count = (int)MIN(tile, (NSUInteger)sq - first);
        int keys = sk - sq + (int)first + count;
        NSUInteger rows = (NSUInteger)count * heads;
        int shape[] = {count, keys, heads, 1, width};
        record_shared_rect_scores(rec, q, first * heads * width * sizeof(float), cache, shape, scale, scores, scorePipe);

        recorder_memory_barrier(rec);
        id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"mha.rect.softmax");
        [enc setComputePipelineState:softmax];
        [enc setBuffer:scores offset:0 atIndex:0];
        [enc setBytes:shape length:3 * sizeof(int) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake((rows + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        recorder_end_compute_encoder(rec, enc);
        recorder_end_active_compute_encoder(rec);

        MPSMatrixDescriptor *a = [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:keys
            rowBytes:(NSUInteger)keys * sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *b = [MPSMatrixDescriptor matrixDescriptorWithRows:keys columns:rank
            rowBytes:cacheStride dataType:cacheType];
        MPSMatrixDescriptor *c = [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:rank
            rowBytes:(NSUInteger)rank * sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrix *prob = [[MPSMatrix alloc] initWithBuffer:scores descriptor:a];
        MPSMatrix *values = [[MPSMatrix alloc] initWithBuffer:(__bridge id<MTLBuffer>)cache descriptor:b];
        MPSMatrix *dst = [[MPSMatrix alloc] initWithBuffer:(__bridge id<MTLBuffer>)out
            offset:first * heads * rank * sizeof(float) descriptor:c];
        MPSMatrixMultiplication *product = [[MPSMatrixMultiplication alloc]
            initWithDevice:gDevice transposeLeft:NO transposeRight:NO
            resultRows:rows resultColumns:rank interiorColumns:keys alpha:1.0 beta:0.0];
        [product encodeToCommandBuffer:recorder_command_buffer(rec) leftMatrix:prob rightMatrix:values resultMatrix:dst];
        recorder_note_mps_omission(rec);
    }
    return true;
}

int mtl_recorder_mha_rect(void *rec, void *q, void *k, void *v, void *out,
    int sq, int sk, int heads, int kvHeads, int dqk, int dv, int valueStride, int causal, int window, float scale, int halfKV, int barrierBefore) {
    if (ensure_mha_decode() != 0 || !gMHARect[halfKV] || gMHARect[halfKV].threadExecutionWidth != 32) return -5;
    int params[] = {sq, sk, heads, kvHeads, dqk, dv, causal, window, valueStride};
    id<MTLBuffer> scores = nil;
    bool shared = k == v && kvHeads == 1 && valueStride == dqk && dqk % 8 == 0 && dv > 128 && causal && !window;
    if (shared && sq >= 32 && encode_shared_rect_prefill(rec, q, k, out, params, scale, halfKV)) return 0;
    if (shared && sq <= 8 && sk >= 64 && gMHARectValues[halfKV].threadExecutionWidth == 32)
        scores = encode_shared_rect_scores(rec, q, k, params, scale, halfKV);
    id<MTLComputePipelineState> valuesPipeline = scores ? gMHARectValues[halfKV] : gMHARect[halfKV];
    NSUInteger keyTiles = ((NSUInteger)sk + 31) / 32;
    NSUInteger groups = MIN(keyTiles, MIN(valuesPipeline.maxTotalThreadsPerThreadgroup / 32, sq < 8 ? 8 : 4));
    if (groups == 0) return -5;
    if (barrierBefore || scores) recorder_memory_barrier(rec);
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"mha.rect");
    [enc setComputePipelineState:valuesPipeline];
    [enc setBuffer:(__bridge id<MTLBuffer>)q offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)k offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)v offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:3];
    [enc setBytes:params length:sizeof(params) atIndex:4];
    [enc setBytes:&scale length:sizeof(scale) atIndex:5];
    if (scores) [enc setBuffer:scores offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(heads, sq, ((NSUInteger)dv + 127) / 128)
        threadsPerThreadgroup:MTLSizeMake(groups * 32, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

// mtl_mha_decode_host (§T432): the cooperative decode/prefill attention (§T428/431 kernel) over
// HOST slices — upload, one dispatch, download — so the PER-OP backend path (nlp DecodeStep etc.)
// gets the same fix as the recorder: the two-pass kernel is ~serial in the context length at small
// sq. Q,O are [sq,dm]; K,V are [sk,kvHeads·dk]; causal row bound jmax=sk-sq+i+1.
int mtl_mha_decode_host(const float* Q, const float* K, const float* V, float* O,
                        int sq, int sk, int dm, int heads, int kvHeads, int dk,
                        int causal, float scale) {
    if (ensure_init() != 0) return -1;
    if (ensure_mha_decode() != 0) return -5;
    OP_BEGIN;
    @autoreleasepool {
        int dkv = kvHeads * dk;
        size_t qLen = (size_t)sq * dm * sizeof(float);
        size_t kvLen = (size_t)sk * dkv * sizeof(float);
        id<MTLBuffer> qb = pool_in(Q, qLen);
        id<MTLBuffer> kb = pool_in(K, kvLen);
        id<MTLBuffer> vb = pool_in(V, kvLen);
        id<MTLBuffer> ob = pool_buf(qLen);
        int P[7] = {sq, sk, dm, heads, kvHeads, dk, causal};
        float FP[1] = {scale};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        id<MTLBuffer> fpb = pool_in(FP, sizeof(FP));
        if (qb == nil || kb == nil || vb == nil || ob == nil || pb == nil || fpb == nil) return -2;
        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:dk == 32 && gMHADecode32 != nil ? gMHADecode32 : gMHADecode];
        [enc setBuffer:qb offset:0 atIndex:0];
        [enc setBuffer:kb offset:0 atIndex:1];
        [enc setBuffer:vb offset:0 atIndex:2];
        [enc setBuffer:ob offset:0 atIndex:3];
        [enc setBuffer:pb offset:0 atIndex:4];
        [enc setBuffer:fpb offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(heads,sq,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        memcpy(O, ob.contents, qLen);
        return 0;
    }
}

// Cache extension uses fp32 matrix-unit QK scores and the decode kernel's
// lane-wise online softmax. Slice the query dimension to bound transient
// storage even when the retained prefix is long.
static BOOL encode_cached_attention(void *rec, id<MTLBuffer> q, id<MTLBuffer> k,
                                    id<MTLBuffer> v, id<MTLBuffer> out,
                                    int sq, int sk, int heads, int kvHeads, float scale, bool halfKV) {
    if (!gFlashMMEnabled || !m2PrefillSource || sk <= sq || sk - sq < 128) return NO;
    const size_t maxBytes = 16 * 1024 * 1024;
    size_t rowBytes = (size_t)heads * sk * sizeof(float);
    if (!rowBytes || rowBytes > maxBytes / 8) return NO;
    size_t capacity = MIN((size_t)sq, (maxBytes / rowBytes) / 8 * 8);

    static dispatch_once_t initPipeline[2];
    static id<MTLComputePipelineState> scorePipeline[2], valuePipeline[2];
    dispatch_once(&initPipeline[halfKV], ^{
        id<MTLLibrary> library = m2_prefill_library();
        MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
        [constants setConstantValue:&halfKV type:MTLDataTypeBool atIndex:2];
        id<MTLFunction> score = [library newFunctionWithName:@"cached_scores"
                                            constantValues:constants error:NULL];
        id<MTLFunction> value = [library newFunctionWithName:@"cached_values"
                                            constantValues:constants error:NULL];
        if (score) scorePipeline[halfKV] = [gDevice newComputePipelineStateWithFunction:score error:NULL];
        if (value) valuePipeline[halfKV] = [gDevice newComputePipelineStateWithFunction:value error:NULL];
    });
    id<MTLComputePipelineState> score = scorePipeline[halfKV], value = valuePipeline[halfKV];
    if (score.threadExecutionWidth != 32 || value.threadExecutionWidth != 32 ||
        MIN(score.maxTotalThreadsPerThreadgroup, value.maxTotalThreadsPerThreadgroup) < 128) return NO;

    id<MTLBuffer> scratch = recorder_prefill_scratch(rec, M2CachedScores, capacity * rowBytes);
    if (!scratch) return NO;
    struct {
        uint32_t queries, keys, heads, kvHeads, firstQuery, tileRows;
        float scale;
    } shape = {sq, sk, heads, kvHeads, 0, 0, scale};
    for (size_t first = 0; first < (size_t)sq; first += capacity) {
        shape.firstQuery = (uint32_t)first;
        shape.tileRows = (uint32_t)MIN(capacity, sq - first);
        recorder_memory_barrier(rec);
        id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"mha.cached.scores");
        [enc setComputePipelineState:score];
        [enc setBuffer:q offset:0 atIndex:0];
        [enc setBuffer:k offset:0 atIndex:1];
        [enc setBuffer:scratch offset:0 atIndex:2];
        [enc setBytes:&shape length:sizeof(shape) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(((size_t)sk + 31) / 32, (shape.tileRows + 7) / 8, heads)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        recorder_end_compute_encoder(rec, enc);

        recorder_memory_barrier(rec);
        enc = recorder_compute_encoder(rec, halfKV ? @"mha.f16kv.cached.values" : @"mha.cached.values");
        [enc setComputePipelineState:value];
        [enc setBuffer:scratch offset:0 atIndex:0];
        [enc setBuffer:v offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        [enc setBytes:&shape length:sizeof(shape) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(heads, (shape.tileRows + 1) / 2, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        recorder_end_compute_encoder(rec, enc);
    }
    return YES;
}

static BOOL encode_m2_attention(void *rec, void *qh, void *kh, void *vh, void *oh, int qOff,
                                int queries, int keys, int heads, int kvHeads, int dk, float scale, bool halfKV) {
    bool singleWide = dk == 128 && queries == 1;
    bool cachedBatch64 = dk == 64 && halfKV && queries > 1;
    int maxBatchKeys = cachedBatch64 ? 4096 : (dk == 128 ? 1024 : 127);
    if (!m2PrefillSource || queries < 1 || keys < queries || (!singleWide && keys > maxBatchKeys) ||
        heads < 1 || kvHeads < 1 || heads % kvHeads) return NO;
    id<MTLBuffer> q = (__bridge id<MTLBuffer>)qh, k = (__bridge id<MTLBuffer>)kh;
    id<MTLBuffer> v = (__bridge id<MTLBuffer>)vh, out = (__bridge id<MTLBuffer>)oh;
    size_t queryBytes = (size_t)queries * heads * dk * sizeof(float);
    size_t cacheBytes = (size_t)keys * kvHeads * dk * (halfKV ? sizeof(uint16_t) : sizeof(float));
    size_t offset = (size_t)qOff * sizeof(float);
    if (offset + queryBytes > q.length || queryBytes > out.length || cacheBytes > k.length || cacheBytes > v.length) return NO;

    bool wide = dk == 128;
    bool longCache = keys >= 128;
    bool streamed = keys > 4096;
    int index = longCache && !wide ? 5 : (streamed ? 4 : (longCache ? 3 : (wide ? 2 : (int)halfKV)));
    static dispatch_once_t init[6];
    static id<MTLComputePipelineState> pipelines[6];
    dispatch_once(&init[index], ^{
        MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
        [constants setConstantValue:&halfKV type:MTLDataTypeBool atIndex:2];
        if (longCache) [constants setConstantValue:&streamed type:MTLDataTypeBool atIndex:12];
        [constants setConstantValue:&wide type:MTLDataTypeBool atIndex:10];
        NSString *name = longCache ? @"decode_tiled" : @"short_decode";
        id<MTLFunction> fn = [m2_prefill_library() newFunctionWithName:name constantValues:constants error:NULL];
        if (fn) pipelines[index] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    id<MTLComputePipelineState> pipe = pipelines[index];
    if (pipe.threadExecutionWidth != 32 || pipe.maxTotalThreadsPerThreadgroup < 256) return NO;
    struct { uint32_t keys, heads, kvHeads, queries; float scale; } shape = {keys, heads, kvHeads, queries, scale};
    NSString *label = halfKV ? @"mha.f16kv.short" : @"mha.short";
    if (streamed) label = @"mha.decode128.streamed";
    else if (longCache && !wide) label = @"mha.f16kv.batch.tiled";
    else if (longCache) label = queries > 1 ? @"mha.prefill128.tiled" : @"mha.decode128.tiled";
    else if (wide) label = queries > 1 ? @"mha.short128.batch" : @"mha.short128";
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, label);
    [enc setComputePipelineState:pipe];
    [enc setBuffer:q offset:offset atIndex:0];
    [enc setBuffer:k offset:0 atIndex:1];
    [enc setBuffer:v offset:0 atIndex:2];
    [enc setBuffer:out offset:0 atIndex:3];
    [enc setBytes:&shape length:sizeof(shape) atIndex:4];
    if (longCache) {
        size_t scoreBytes = ((size_t)MIN(keys, 4096) * sizeof(float) + 15) & ~(size_t)15;
        [enc setThreadgroupMemoryLength:scoreBytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(heads, queries, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return YES;
}

int mtl_recorder_mha(void* rec, void* qh, void* kh, void* vh, void* oh,
                     int sq, int sk, int dm, int heads, int kvHeads, int dk,
                     int causal, int window, float scale, int qElemOff, int kvElemOff, int outElemOff, int barrierBefore) {
    if (rec == NULL || qh == NULL || kh == NULL || vh == NULL || oh == NULL || qElemOff < 0 || kvElemOff < 0 || outElemOff < 0) return -2;
    NSUInteger qOffset = (NSUInteger)qElemOff * sizeof(float);
    NSUInteger kvOffset = (NSUInteger)kvElemOff * sizeof(float);
    NSUInteger outOffset = (NSUInteger)outElemOff * sizeof(float);
    if (barrierBefore) recorder_memory_barrier(rec);
    if (sq >= 32 && window == 0 && dk == 64 && qOffset == 0 && kvOffset == 0 && outOffset == 0 && causal && heads > 0 && kvHeads > 0 &&
        heads % kvHeads == 0 && dm / 64 == heads && dm % 64 == 0 &&
        encode_cached_attention(rec, (__bridge id<MTLBuffer>)qh, (__bridge id<MTLBuffer>)kh,
                                (__bridge id<MTLBuffer>)vh, (__bridge id<MTLBuffer>)oh,
                                sq, sk, heads, kvHeads, scale, false)) return 0;
    // Cooperative fast path (§T428 decode, §T431 generalized to sq>1 for prefill windows): one
    // 32-lane simdgroup per (query row, head) — sq·heads simdgroups vs the two-pass kernel's
    // sq·heads single THREADS, whose serial key streaming made long-context prefill windows
    // ~12× slower (§T431: 291ms @pos1792). causal row bound jmax = sk-sq+i+1; window stays on
    // the two-pass kernel. At sq==1 causal is irrelevant, so non-causal decode also routes here.
    // Square prefill also uses matrix units for the value product. The cached-prompt
    // route above accumulates values in the decode kernel's order.
    // Measured against the decode kernel: seq=64 2.35x, 128 2.35x, 256 3.36x, 512 3.97x.
    if (gFlashMMEnabled && window == 0 && dk == 64 && sq >= 32 && sq == sk &&
        (qOffset == 0 || (!causal && qOffset == kvOffset && kvOffset == outOffset)) &&
        record_flash_mm(rec, qh, kh, vh, oh, sq, sk, dm, heads, kvHeads, causal, scale, true, qOffset, kvOffset, outOffset) == 0) {
        return 0;
    }
    // Long 128-wide causal batches on M2 keep scores and values in
    // matrix-unit tiles, accumulating in float with the tiled reduction order.
    if (gFlashMMEnabled && window == 0 && dk == 128 && sq >= 128 && qOffset == 0 && kvOffset == 0 && outOffset == 0 &&
        causal && heads > 0 && kvHeads > 0 && heads % kvHeads == 0 && dm / 128 == heads && dm % 128 == 0 &&
        encode_m2_flash_mm(rec, qh, kh, vh, oh, sq, sk, heads, kvHeads, causal, scale, false, false, 128, 0, qOffset, kvOffset, outOffset)) return 0;
    bool decode = window == 0 && dk <= 128 && (causal != 0 || sq == 1);
    if (decode && ensure_mha_decode() != 0) return -5;
    // Split-K decode attention: the single-pass kernel launches only `heads` threadgroups of 32
    // threads, so a decode step runs attention at a few percent occupancy. Splitting the key range
    // multiplies parallelism by the chunk count; pass 2 merges the per-chunk (m,l,acc) partials.
    if (decode && gSplitKEnabled && gSplitKP1 != nil && gSplitKP2 != nil && sq == 1 &&
        dk == 64 && causal != 0 && kvOffset == 0 && outOffset == 0 && kvHeads > 0 && heads % kvHeads == 0 && sk >= 128) {
        int nchunk = (sk + gSplitKPerChunk - 1) / gSplitKPerChunk;
        if (nchunk > gSplitKMaxChunks) nchunk = gSplitKMaxChunks;
        if (nchunk < 2) nchunk = 2;
        size_t need = (size_t)heads * (size_t)nchunk * (size_t)(dk + 2) * sizeof(float);
        if (gSplitKPart == nil || gSplitKPartLen < need) {
            gSplitKPart = [gDevice newBufferWithLength:need options:MTLResourceStorageModePrivate];
            gSplitKPartLen = (gSplitKPart != nil) ? need : 0;
        }
        if (gSplitKPart != nil) {
            int SP[8] = {sq, sk, dm, heads, kvHeads, dk, causal, nchunk};
            float SFP[1] = {scale};
            id<MTLComputeCommandEncoder> e1 = recorder_compute_encoder(rec, @"mha.decode.splitk.pass1");
            [e1 setComputePipelineState:(gSplitKQuad && gSplitKP1Q != nil) ? gSplitKP1Q : ((gSplitKHalf && gSplitKP1H != nil) ? gSplitKP1H : gSplitKP1)];
            [e1 setBuffer:(__bridge id<MTLBuffer>)qh offset:qOffset atIndex:0];
            [e1 setBuffer:(__bridge id<MTLBuffer>)kh offset:0 atIndex:1];
            [e1 setBuffer:(__bridge id<MTLBuffer>)vh offset:0 atIndex:2];
            [e1 setBuffer:gSplitKPart offset:0 atIndex:3];
            [e1 setBytes:SP length:sizeof(SP) atIndex:4];
            [e1 setBytes:SFP length:sizeof(SFP) atIndex:5];
            [e1 dispatchThreadgroups:MTLSizeMake(heads,nchunk,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            recorder_end_compute_encoder(rec, e1);
            id<MTLComputeCommandEncoder> e2 = recorder_compute_encoder(rec, @"mha.decode.splitk.pass2");
            [e2 setComputePipelineState:gSplitKP2];
            [e2 setBuffer:gSplitKPart offset:0 atIndex:0];
            [e2 setBuffer:(__bridge id<MTLBuffer>)oh offset:0 atIndex:1];
            [e2 setBytes:SP length:sizeof(SP) atIndex:2];
            [e2 dispatchThreadgroups:MTLSizeMake(heads,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            recorder_end_compute_encoder(rec, e2);
            return 0;
        }
    }
    if (decode) {
        if (((sk < 128 && sq == 1 && dk == 64) || dk == 128) && dm % dk == 0 && heads == dm / dk && causal && kvOffset == 0 && outOffset == 0 &&
            encode_m2_attention(rec, qh, kh, vh, oh, qElemOff, sq, sk, heads, kvHeads, dk, scale, false)) return 0;
        id<MTLBuffer> dqb = (__bridge id<MTLBuffer>)qh;
        id<MTLBuffer> dkb = (__bridge id<MTLBuffer>)kh;
        id<MTLBuffer> dvb = (__bridge id<MTLBuffer>)vh;
        id<MTLBuffer> dob = (__bridge id<MTLBuffer>)oh;
        int DP[7] = {sq, sk, dm, heads, kvHeads, dk, causal};
        float DFP[1] = {scale};
        id<MTLComputePipelineState> dpipe = gMHADecode;
        if (dk == 32 && gMHADecode32 != nil) dpipe = gMHADecode32;
        else if (dk == 64 && gMHADecode64 != nil) dpipe = gMHADecode64;
        else if (dk == 128 && gMHADecode128 != nil) dpipe = gMHADecode128;
        NSString *label = dpipe == gMHADecode32 ? @"mha.decode32" : @"mha.decode";
        id<MTLComputeCommandEncoder> denc = recorder_compute_encoder(rec, label);
        [denc setComputePipelineState:dpipe];
        // qElemOff: float-element offset into Q (the fused-QKV sub-row view, §T613).
        [denc setBuffer:dqb offset:qOffset atIndex:0];
        [denc setBuffer:dkb offset:kvOffset atIndex:1];
        [denc setBuffer:dvb offset:kvOffset atIndex:2];
        [denc setBuffer:dob offset:outOffset atIndex:3];
        [denc setBytes:DP length:sizeof(DP) atIndex:4];
        [denc setBytes:DFP length:sizeof(DFP) atIndex:5];
        [denc dispatchThreadgroups:MTLSizeMake(heads,sq,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        recorder_end_compute_encoder(rec, denc);
        return 0;
    }
    if (ensure_mha() != 0) return -5;
    id<MTLBuffer> qb = (__bridge id<MTLBuffer>)qh;
    id<MTLBuffer> kb = (__bridge id<MTLBuffer>)kh;
    id<MTLBuffer> vb = (__bridge id<MTLBuffer>)vh;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)oh;
    int P[8] = {sq, sk, dm, heads, kvHeads, dk, causal, window};
    float FP[1] = {scale};
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"mha");
    [enc setComputePipelineState:(dk == 64 && gMHA64 != nil) ? gMHA64 : gMHA];
    [enc setBuffer:qb offset:qOffset atIndex:0];
    [enc setBuffer:kb offset:kvOffset atIndex:1];
    [enc setBuffer:vb offset:kvOffset atIndex:2];
    [enc setBuffer:ob offset:outOffset atIndex:3];
    [enc setBytes:P length:sizeof(P) atIndex:4];
    [enc setBytes:FP length:sizeof(FP) atIndex:5];
    int total = heads * sq;
    NSUInteger tg = 64; // §T337: acc[128] register array — large threadgroups collapse occupancy
    if ((NSUInteger)total < tg) tg = (NSUInteger)total;
    [enc dispatchThreads:MTLSizeMake(total,1,1) threadsPerThreadgroup:MTLSizeMake(tg,1,1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

static NSString *compactKVSource;
static id<MTLLibrary> compactKVLibrary;
static id<MTLComputePipelineState> q8KVPack, batchedHalfAppend, interleavedRoPE;

struct CompactKVShape {
    uint32_t sq, sk, heads, kvHeads, chunks, values, causal;
    float scale;
};

void mtl_set_compact_kv_source(const char *source, size_t length) {
    compactKVSource = [[NSString alloc] initWithBytes:source length:length encoding:NSUTF8StringEncoding];
}

static bool ensure_compact_kv_library(void) {
    if (!compactKVSource || ensure_init() != 0) return false;
    static dispatch_once_t init;
    dispatch_once(&init, ^{
        NSError *err = nil;
        compactKVLibrary = [gDevice newLibraryWithSource:compactKVSource options:nil error:&err];
        id<MTLFunction> pack = [compactKVLibrary newFunctionWithName:@"pack_q8_kv"];
        if (pack) q8KVPack = [gDevice newComputePipelineStateWithFunction:pack error:&err];
        id<MTLFunction> append = [compactKVLibrary newFunctionWithName:@"rope_append_half_batch"];
        if (append) batchedHalfAppend = [gDevice newComputePipelineStateWithFunction:append error:&err];
        id<MTLFunction> rope = [compactKVLibrary newFunctionWithName:@"rope_interleaved_qk"];
        if (rope) interleavedRoPE = [gDevice newComputePipelineStateWithFunction:rope error:&err];
        if (!compactKVLibrary)
            fprintf(stderr, "metal: compact KV unavailable: %s\n", err.localizedDescription.UTF8String ?: "missing kernel");
    });
    return compactKVLibrary != nil;
}

static id<MTLComputePipelineState> compact_kv_pipeline(int dk, bool byteCache) {
    int config = compact_kv_config(dk);
    if (config < 0 || !ensure_compact_kv_library()) return nil;
    static dispatch_once_t init[4][2];
    static id<MTLComputePipelineState> pipelines[4][2];
    dispatch_once(&init[config][byteCache], ^{
        uint16_t width = dk;
        MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
        [values setConstantValue:&width type:MTLDataTypeUShort atIndex:0];
        [values setConstantValue:&byteCache type:MTLDataTypeBool atIndex:1];
        NSError *err = nil;
        id<MTLFunction> attention = [compactKVLibrary newFunctionWithName:@"mha_compact_kv"
                                                            constantValues:values error:&err];
        if (attention) pipelines[config][byteCache] = [gDevice newComputePipelineStateWithFunction:attention error:&err];
        if (!pipelines[config][byteCache])
            fprintf(stderr, "metal: compact KV head %d unavailable: %s\n", dk,
                    err.localizedDescription.UTF8String ?: "missing kernel");
    });
    id<MTLComputePipelineState> pipe = pipelines[config][byteCache];
    return pipe.threadExecutionWidth == 32 ? pipe : nil;
}

int mtl_q8_kv_available(void) {
    return ensure_compact_kv_library() && q8KVPack.threadExecutionWidth == 32 &&
        q8KVPack.maxTotalThreadsPerThreadgroup >= 128;
}

static id<MTLComputePipelineState> batched_half_attention_pipeline(int dk) {
    int config = compact_kv_config(dk);
    if (config < 0 || !ensure_compact_kv_library()) return nil;
    static dispatch_once_t init[4];
    static id<MTLComputePipelineState> pipelines[4];
    dispatch_once(&init[config], ^{
        uint16_t width = dk;
        bool byteCache = false;
        MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
        [values setConstantValue:&width type:MTLDataTypeUShort atIndex:0];
        [values setConstantValue:&byteCache type:MTLDataTypeBool atIndex:1];
        id<MTLFunction> fn = [compactKVLibrary newFunctionWithName:@"mha_compact_half_batch"
                                                    constantValues:values error:NULL];
        if (fn) pipelines[config] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    id<MTLComputePipelineState> pipe = pipelines[config];
    return pipe.threadExecutionWidth == 32 ? pipe : nil;
}

static void encode_half_batch_compact(void *rec, id<MTLComputePipelineState> pipe,
    void *q, void *k, void *v, void *out, const struct PagedFlashKV *paged,
    const uint32_t *states, id<MTLBuffer> stateBuffer, int first, int rows, int maxKeys, int heads, int kvHeads, int dk,
    int qStride, int tableStride, float scale) {
    size_t chunks = MIN((size_t)(dk == 128 ? 16 : 8), pipe.maxTotalThreadsPerThreadgroup/32);
    chunks = MIN(chunks, 1 + (size_t)(maxKeys-1)/gSplitKPerChunk);
    struct CompactKVShape shape = {rows, maxKeys, heads, kvHeads, (uint32_t)chunks, 0, 0, scale};
    uint32_t strides[2] = {qStride, tableStride};
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec,
        paged ? @"mha.paged.f16.attention" : @"mha.batch.f16.attention");
    [enc setComputePipelineState:pipe];
    [enc setBuffer:(__bridge id<MTLBuffer>)q offset:(NSUInteger)first*qStride*sizeof(float) atIndex:0];
    if (paged) {
        for (int i = 0; i < paged->slabCount*2; i++)
            [enc useResource:(__bridge id<MTLBuffer>)((void *)paged->slabs[i]) usage:MTLResourceUsageRead];
        [enc setBuffer:paged->addresses offset:0 atIndex:1];
        [enc setBuffer:paged->table offset:0 atIndex:2];
    } else {
        [enc setBuffer:(__bridge id<MTLBuffer>)k offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)v offset:0 atIndex:2];
    }
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:(NSUInteger)first*heads*dk*sizeof(float) atIndex:3];
    [enc setBytes:&shape length:sizeof(shape) atIndex:4];
    if (stateBuffer) [enc setBuffer:stateBuffer offset:2*(size_t)first*sizeof(uint32_t) atIndex:5];
    else [enc setBytes:states + 2*first length:2*(size_t)rows*sizeof(uint32_t) atIndex:5];
    [enc setBytes:strides length:paged ? sizeof(strides) : sizeof(strides[0]) atIndex:6];
    [enc setThreadgroupMemoryLength:chunks * (dk + 2) * sizeof(float) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(heads, rows, 1)
        threadsPerThreadgroup:MTLSizeMake(32*chunks, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
}

static void encode_half_batch_attention(void *rec, id<MTLComputePipelineState> compact,
    void *q, void *k, void *v, void *out, struct PagedFlashKV *paged, const uint32_t *states, id<MTLBuffer> stateBuffer,
    int rows, int maxKeys, int heads, int kvHeads, int dk, int qStride, int tableStride,
    float scale, bool tiledPrefill) {
    int compactStart = 0;
    if (tiledPrefill && gFlashMMEnabled && rows >= 32) {
        for (int first = 0; first < rows;) {
            uint32_t base = states[2*first], position = states[2*first+1];
            int end = first + 1;
            while (end < rows && states[2*end] == base && states[2*end+1] == position + (uint32_t)(end-first)) end++;
            int queries = end-first, keys = (int)position+queries;
            if (queries >= 32) {
                NSUInteger cacheOffset = (NSUInteger)base * sizeof(uint16_t);
                if (paged) paged->tableOffset = (NSUInteger)base * tableStride * sizeof(uint32_t);
                NSUInteger qOffset = (NSUInteger)first * qStride * sizeof(float);
                NSUInteger outOffset = (NSUInteger)first * heads * dk * sizeof(float);
                int group = heads / kvHeads;
                uint16_t reuse = (dk == 128 || dk == 256) && queries >= 64 && position >= 256
                    ? (group % 4 == 0 ? 4 : group % 2 == 0 ? 2 : 1) : 0;
                BOOL tiled = encode_m2_flash_mm_variant(rec, q, k, v, out, queries, keys, heads, kvHeads, 1,
                    scale, false, true, dk, 0, reuse, qOffset, cacheOffset, outOffset, qStride, paged);
                if (!tiled && reuse)
                    tiled = encode_m2_flash_mm_variant(rec, q, k, v, out, queries, keys, heads, kvHeads, 1,
                        scale, false, true, dk, 0, 0, qOffset, cacheOffset, outOffset, qStride, paged);
                if (tiled) {
                    if (first > compactStart)
                        encode_half_batch_compact(rec, compact, q, k, v, out, paged, states, stateBuffer, compactStart,
                            first-compactStart, maxKeys, heads, kvHeads, dk, qStride, tableStride, scale);
                    compactStart = end;
                }
            }
            first = end;
        }
    }
    if (rows > compactStart)
        encode_half_batch_compact(rec, compact, q, k, v, out, paged, states, stateBuffer, compactStart,
            rows-compactStart, maxKeys, heads, kvHeads, dk, qStride, tableStride, scale);
}

int mtl_recorder_dense_batch_attn(void *rec, void *q, void *k, void *v, void *inv, void *kc, void *vc, void *out,
    const uint32_t *states, int rows, int maxKeys, int heads, int kvHeads, int dk, int rotaryDim,
    int qStride, int kStride, int vStride, int kOffset, int vOffset, float posDiv, float scale, int interleaved, int tiledPrefill, int barrierBefore) {
    id<MTLComputePipelineState> attention = batched_half_attention_pipeline(dk);
    if (!attention || !batchedHalfAppend || batchedHalfAppend.maxTotalThreadsPerThreadgroup < 128) return -5;
    if (barrierBefore) recorder_memory_barrier(rec);
    const size_t stateBytes = 2 * (size_t)rows * sizeof(uint32_t);
    struct { uint32_t qStride, kStride, vStride, kOffset, vOffset, heads, kvHeads, dk, rotaryDim; float posDiv; uint32_t interleaved; }
        rotary = {qStride, kStride, vStride, kOffset, vOffset, heads, kvHeads, dk, rotaryDim, posDiv, interleaved};
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"mha.batch.f16.rope_append");
    [enc setComputePipelineState:batchedHalfAppend];
    [enc setBuffer:(__bridge id<MTLBuffer>)q offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)k offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)v offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)inv offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)kc offset:0 atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)vc offset:0 atIndex:5];
    [enc setBytes:&rotary length:sizeof(rotary) atIndex:6];
    [enc setBytes:states length:stateBytes atIndex:7];
    [enc dispatchThreads:MTLSizeMake((size_t)(heads + kvHeads)*dk/2, rows, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    recorder_memory_barrier(rec);

    encode_half_batch_attention(rec, attention, q, kc, vc, out, NULL, states, nil,
        rows, maxKeys, heads, kvHeads, dk, qStride, 0, scale, tiledPrefill);
    return 0;
}

int mtl_paged_f16kv_available(void) {
    if (@available(macOS 13.0, *)) {
        return ensure_init() == 0 && gDevice.argumentBuffersSupport == MTLArgumentBuffersTier2;
    }
    return 0;
}

static id<MTLComputePipelineState> paged_half_attention_pipeline(int dk) {
    int config = compact_kv_config(dk);
    if (config < 0 || !ensure_compact_kv_library()) return nil;
    static dispatch_once_t init[4];
    static id<MTLComputePipelineState> pipelines[4];
    dispatch_once(&init[config], ^{
        uint16_t width = dk;
        bool byteCache = false;
        MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
        [values setConstantValue:&width type:MTLDataTypeUShort atIndex:0];
        [values setConstantValue:&byteCache type:MTLDataTypeBool atIndex:1];
        id<MTLFunction> fn = [compactKVLibrary newFunctionWithName:@"mha_paged_half_batch"
                                                    constantValues:values error:NULL];
        if (fn) pipelines[config] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    id<MTLComputePipelineState> pipe = pipelines[config];
    return pipe.threadExecutionWidth == 32 ? pipe : nil;
}

int mtl_recorder_paged_batch_attn(void *rec, void *q, void *k, void *v, void *inv, void *out, void *table,
    const uintptr_t *slabs, int slabCount, const uint32_t *states, int rows, int maxKeys, int heads, int kvHeads,
    int dk, int rotaryDim, int qStride, int kvStride, int kOffset, int vOffset, int tableStride,
    float posDiv, float scale, int interleaved, int tiledPrefill, int barrierBefore) {
    if (!mtl_paged_f16kv_available() || !ensure_compact_kv_library()) return -5;
    id<MTLComputePipelineState> attention = paged_half_attention_pipeline(dk);
    static dispatch_once_t init;
    static id<MTLComputePipelineState> append;
    dispatch_once(&init, ^{
        id<MTLFunction> fn = [compactKVLibrary newFunctionWithName:@"rope_append_paged_half_batch"];
        if (fn) append = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    if (!attention || append.maxTotalThreadsPerThreadgroup < 128) return -5;
    id<MTLBuffer> addresses = [gDevice newBufferWithLength:2*(size_t)slabCount*sizeof(uint64_t) options:MTLResourceStorageModeShared];
    if (!addresses) return -3;
    uint64_t *address = addresses.contents;
    if (@available(macOS 13.0, *)) {
        for (int i = 0; i < slabCount*2; i++) address[i] = ((__bridge id<MTLBuffer>)((void *)slabs[i])).gpuAddress;
    } else {
        return -5;
    }

    const size_t stateBytes = 2 * (size_t)rows * sizeof(uint32_t);
    id<MTLBuffer> stateBuffer = nil;
    if (stateBytes > 4096) {
        stateBuffer = [gDevice newBufferWithBytes:states length:stateBytes options:MTLResourceStorageModeShared];
        if (!stateBuffer) return -3;
    }
    if (barrierBefore) recorder_memory_barrier(rec);
    struct { uint32_t qStride, kStride, vStride, kOffset, vOffset, heads, kvHeads, dk, rotaryDim; float posDiv; uint32_t interleaved; }
        rotary = {qStride, kvStride, kvStride, kOffset, vOffset, heads, kvHeads, dk, rotaryDim, posDiv, interleaved};
    uint32_t stride = tableStride;
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"mha.paged.f16.rope_append");
    [enc setComputePipelineState:append];
    for (int i = 0; i < slabCount*2; i++) [enc useResource:(__bridge id<MTLBuffer>)((void *)slabs[i]) usage:MTLResourceUsageWrite];
    [enc setBuffer:(__bridge id<MTLBuffer>)q offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)k offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)v offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)inv offset:0 atIndex:3];
    [enc setBuffer:addresses offset:0 atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)table offset:0 atIndex:5];
    [enc setBytes:&rotary length:sizeof(rotary) atIndex:6];
    if (stateBuffer) [enc setBuffer:stateBuffer offset:0 atIndex:7];
    else [enc setBytes:states length:stateBytes atIndex:7];
    [enc setBytes:&stride length:sizeof(stride) atIndex:8];
    [enc dispatchThreads:MTLSizeMake((size_t)(heads + kvHeads)*dk/2, rows, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    recorder_memory_barrier(rec);

    struct PagedFlashKV paged = {addresses, (__bridge id<MTLBuffer>)table, slabs, slabCount, 0};
    encode_half_batch_attention(rec, attention, q, NULL, NULL, out, &paged, states, stateBuffer,
        rows, maxKeys, heads, kvHeads, dk, qStride, tableStride, scale, tiledPrefill);
    return 0;
}

int mtl_recorder_rope_interleaved_qk(void *rec, void *q, void *k, void *inv, int rows, int heads,
    int kvHeads, int dk, int position, int qElemOff, int kElemOff, float posDiv, int barrierBefore) {
    if (!ensure_compact_kv_library() || !interleavedRoPE) return -5;
    if (barrierBefore) recorder_memory_barrier(rec);
    struct { uint32_t heads, kvHeads, dk, position; float posDiv; }
        shape = {heads, kvHeads, dk, position, posDiv};
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"rope.interleaved.qk");
    [enc setComputePipelineState:interleavedRoPE];
    [enc setBuffer:(__bridge id<MTLBuffer>)q offset:(NSUInteger)qElemOff * sizeof(float) atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)k offset:(NSUInteger)kElemOff * sizeof(float) atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)inv offset:0 atIndex:2];
    [enc setBytes:&shape length:sizeof(shape) atIndex:3];
    [enc dispatchThreads:MTLSizeMake((size_t)(heads + kvHeads)*dk/2, rows, 1)
        threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)128,interleavedRoPE.maxTotalThreadsPerThreadgroup), 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

int mtl_recorder_pack_q8_kv(void *rec, void *kSrc, void *vSrc, void *kDst, void *vDst,
                           int kOffset, int kStride, int vOffset, int vStride,
                           int dst, int dstStride, int rows, int width, int values, int barrierBefore) {
    if (!mtl_q8_kv_available()) return -5;
    if (barrierBefore) recorder_memory_barrier(rec);
    uint32_t shape[] = {kOffset, kStride, vOffset, vStride, dst, dstStride, rows, width, values};
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"kv.pack.q8");
    [enc setComputePipelineState:q8KVPack];
    [enc setBuffer:(__bridge id<MTLBuffer>)kSrc offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)vSrc offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)kDst offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)vDst offset:0 atIndex:3];
    [enc setBytes:shape length:sizeof(shape) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((width + 127) / 128, rows, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

static id<MTLComputePipelineState> compact_half_pair_pipeline(uint16_t dk) {
    if (!ensure_compact_kv_library()) return nil;
    static dispatch_once_t init[2];
    static id<MTLComputePipelineState> pipes[2];
    int config = dk == 128 ? 0 : 1;
    dispatch_once(&init[config], ^{
        NSString *device = gDevice.name;
        if (dk == 128 ? ![device hasPrefix:@"Apple M2"] : ![device isEqualToString:@"Apple M2 Pro"]) return;
        MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
        [values setConstantValue:&dk type:MTLDataTypeUShort atIndex:0];
        id<MTLFunction> fn = [compactKVLibrary newFunctionWithName:@"mha_compact_half_pair"
                                                     constantValues:values error:NULL];
        if (fn) pipes[config] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
    });
    id<MTLComputePipelineState> pipe = pipes[config];
    NSUInteger minThreads = dk == 128 ? 512 : 256;
    return pipe.threadExecutionWidth == 32 && pipe.maxTotalThreadsPerThreadgroup >= minThreads ? pipe : nil;
}

static int record_compact_kv_attention(void *rec, void *query, void *keys, void *vals, void *out,
                            int sq, int sk, int heads, int kvHeads, int dk, int values, int causal,
                            float scale, NSUInteger qOffset, NSUInteger kvOffset, NSUInteger outOffset) {
    bool byteCache = values != 0;
    if (sq >= 32 && sk >= sq && (qOffset == 0 || outOffset != 0) && gFlashMMEnabled &&
        encode_m2_flash_mm(rec, query, keys, vals, out, sq, sk, heads, kvHeads, causal, scale,
                           false, !byteCache, dk, (uint32_t)values, qOffset, kvOffset, outOffset)) return 0;
    id<MTLComputePipelineState> pipe = nil;
    bool pair128 = dk == 128 && heads >= 32;
    // Wide pairs need enough query groups to keep the M2 Pro GPU occupied.
    bool pair256 = dk == 256 && heads >= 16 && sq >= 2 && (heads >= 32 || sq >= 4);
    if (sq <= 16 && (pair128 || pair256) && !byteCache && (heads / kvHeads)%2 == 0 && sk >= 512) {
        pipe = compact_half_pair_pipeline(dk);
    }
    size_t reuse = pipe ? 2 : 1;
    if (!pipe) pipe = compact_kv_pipeline(dk, byteCache);
    if (!pipe) return -5;
    size_t maxChunks = pipe.maxTotalThreadsPerThreadgroup / 32;
    // On M2, the 128-wide half cache benefits from more concurrent key ranges.
    size_t chunkLimit = dk == 128 && !byteCache ? 16 : 8;
    size_t chunks = MIN(chunkLimit, maxChunks);
    chunks = MIN(chunks, 1 + (size_t)(sk-1)/gSplitKPerChunk);
    struct CompactKVShape shape = {sq, sk, heads, kvHeads, (uint32_t)chunks, values, causal, scale};
    NSString *label = @"mha.f16kv.wide";
    if (byteCache) label = @"mha.q8kv";
    else if (dk == 64) label = @"mha.f16kv.batch.compact";
    else if (reuse == 2) label = @"mha.f16kv.gqa";
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, label);
    [enc setComputePipelineState:pipe];
    [enc setBuffer:(__bridge id<MTLBuffer>)query offset:qOffset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)keys offset:kvOffset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)vals offset:kvOffset atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:outOffset atIndex:3];
    [enc setBytes:&shape length:sizeof(shape) atIndex:4];
    [enc setThreadgroupMemoryLength:chunks * reuse * (dk + 2) * sizeof(float) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(heads/reuse, sq, 1)
        threadsPerThreadgroup:MTLSizeMake(32*chunks, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

static bool encode_q8_decode256(void *rec, void *query, void *keys, void *vals, void *out,
                               int sk, int heads, int kvHeads, int values, float scale) {
    if (sk < 4096 || ![gDevice.name isEqualToString:@"Apple M2 Pro"] || !ensure_compact_kv_library()) return false;
    // Keep enough key ranges in flight for small GQA head counts.
    uint32_t partitions = sk >= 16384 ? 32 : sk >= 8192 ? 16 : 8;
    const uint32_t chunks = 4;
    static dispatch_once_t init;
    static id<MTLComputePipelineState> partials, merge;
    dispatch_once(&init, ^{
        bool q8 = true;
        MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
        [constants setConstantValue:&q8 type:MTLDataTypeBool atIndex:1];
        id<MTLFunction> first = [compactKVLibrary newFunctionWithName:@"mha_q8_decode_partials256"
                                                     constantValues:constants error:NULL];
        id<MTLFunction> last = [compactKVLibrary newFunctionWithName:@"mha_q8_decode_merge256"];
        if (first) partials = [gDevice newComputePipelineStateWithFunction:first error:NULL];
        if (last) merge = [gDevice newComputePipelineStateWithFunction:last error:NULL];
    });
    if (partials.threadExecutionWidth != 32 || partials.maxTotalThreadsPerThreadgroup < 32*chunks ||
        merge.threadExecutionWidth != 32) return false;
    const size_t partialBytes = (256 + 2) * sizeof(float);
    id<MTLBuffer> scratch = recorder_prefill_scratch(rec, M2CompactKVPartials,
        (size_t)heads * partitions * partialBytes);
    if (!scratch) return false;

    struct CompactKVShape shape = {1, sk, heads, kvHeads, chunks, values, 1, scale};
    recorder_memory_barrier(rec);
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"mha.q8kv.split");
    [enc setComputePipelineState:partials];
    [enc setBuffer:(__bridge id<MTLBuffer>)query offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)keys offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)vals offset:0 atIndex:2];
    [enc setBuffer:scratch offset:0 atIndex:3];
    [enc setBytes:&shape length:sizeof(shape) atIndex:4];
    [enc setBytes:&partitions length:sizeof(partitions) atIndex:5];
    [enc setThreadgroupMemoryLength:chunks * partialBytes atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(heads, partitions, 1) threadsPerThreadgroup:MTLSizeMake(32*chunks, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:merge];
    [enc setBuffer:scratch offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:1];
    [enc setBytes:&partitions length:sizeof(partitions) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return true;
}

int mtl_recorder_mha_q8_kv(void *rec, void *query, void *keys, void *vals, void *out,
                           int sq, int sk, int heads, int kvHeads, int dk, int values, float scale, int barrierBefore) {
    if (sq == 1 && dk == 256 && encode_q8_decode256(rec, query, keys, vals, out, sk, heads, kvHeads, values, scale)) return 0;
    if (barrierBefore) recorder_memory_barrier(rec);
    return record_compact_kv_attention(rec, query, keys, vals, out, sq, sk, heads, kvHeads, dk, values, 1, scale, 0, 0, 0);
}

// f16-KV attention retains keys and values in binary16 and accumulates in float32.
int mtl_recorder_mha_f16kv(void* rec, void* qh, void* kh, void* vh, void* oh,
                           int sq, int sk, int dm, int heads, int kvHeads, int dk,
                           int causal, int window, float scale, int qElemOff, int kvElemOff, int oElemOff, int barrierBefore, int fastCached) {
    if (rec == NULL || qh == NULL || kh == NULL || vh == NULL || oh == NULL ||
        qElemOff < 0 || kvElemOff < 0 || oElemOff < 0 || sq < 1 || sk < 1 || dm < 1 || heads < 1 || kvHeads < 1 ||
        heads % kvHeads != 0 || compact_kv_config(dk) < 0 || dm != heads*dk || window != 0) return -2;
    if (barrierBefore) recorder_memory_barrier(rec);

    id<MTLBuffer> qb = (__bridge id<MTLBuffer>)qh;
    id<MTLBuffer> kb = (__bridge id<MTLBuffer>)kh;
    id<MTLBuffer> vb = (__bridge id<MTLBuffer>)vh;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)oh;
    NSUInteger qNeed = ((NSUInteger)qElemOff + (NSUInteger)sq*dm) * sizeof(float);
    NSUInteger kvOffset = (NSUInteger)kvElemOff * sizeof(uint16_t);
    NSUInteger kvNeed = kvOffset + (NSUInteger)sk * kvHeads * dk * sizeof(uint16_t);
    NSUInteger outOffset = (NSUInteger)oElemOff * sizeof(float);
    NSUInteger oNeed = outOffset + (NSUInteger)sq * dm * sizeof(float);
    if (qNeed > qb.length || kvNeed > kb.length || kvNeed > vb.length || oNeed > ob.length) return -3;
    if (dk != 64 || kvElemOff != 0 || oElemOff != 0) {
        return record_compact_kv_attention(rec, qh, kh, vh, oh, sq, sk, heads, kvHeads, dk, 0,
                                            causal, scale, (NSUInteger)qElemOff * sizeof(float), kvOffset, outOffset);
    }
    if (sq >= 2 && sq <= 16 && sk >= 128 && sk <= 4096 && causal &&
        [gDevice.name isEqualToString:@"Apple M2 Pro"]) {
        if (fastCached && record_compact_kv_attention(rec, qh, kh, vh, oh, sq, sk, heads, kvHeads, 64, 0,
            causal, scale, (NSUInteger)qElemOff * sizeof(float), 0, 0) == 0) return 0;
        if (encode_m2_attention(rec, qh, kh, vh, oh, qElemOff, sq, sk, heads, kvHeads, 64, scale, true)) return 0;
    }
    if (ensure_mha_decode() != 0 || gMHADecode64F16KV == nil) return -5;
    if (fastCached && gFlashMMEnabled && sq % 32 == 0 && sk % 32 == 0 && sk - sq >= 128 &&
        qElemOff == 0 && causal &&
        encode_m2_flash_mm(rec, qh, kh, vh, oh, sq, sk, heads, kvHeads, causal, scale, false, true, 64, 0, 0, 0, 0)) return 0;
    if (sq >= 32 && qElemOff == 0 && causal &&
        encode_cached_attention(rec, qb, kb, vb, ob, sq, sk, heads, kvHeads, scale, true)) return 0;

    if (sq == 1 && sk < 128 && causal &&
        encode_m2_attention(rec, qh, kh, vh, oh, qElemOff, 1, sk, heads, kvHeads, 64, scale, true)) return 0;

    if (gSplitKEnabled && gSplitKP1QF16KV != nil && gSplitKP2 != nil &&
        sq == 1 && causal != 0 && sk >= 128) {
        int nchunk = (sk + gSplitKPerChunk - 1) / gSplitKPerChunk;
        if (nchunk > gSplitKMaxChunks) nchunk = gSplitKMaxChunks;
        if (nchunk < 2) nchunk = 2;
        NSUInteger fusedThreads = (NSUInteger)nchunk * 32;
        NSUInteger fusedMemory = (NSUInteger)nchunk * (NSUInteger)(dk + 2) * sizeof(float);
        if (gSplitKFused && gSplitKFusedQF16KV != nil &&
            fusedThreads <= gSplitKFusedQF16KV.maxTotalThreadsPerThreadgroup &&
            fusedMemory <= gDevice.maxThreadgroupMemoryLength) {
            int SP[8] = {sq, sk, dm, heads, kvHeads, dk, causal, nchunk};
            float SFP[1] = {scale};
            id<MTLComputeCommandEncoder> fused = recorder_compute_encoder(rec, @"mha.f16kv.decode.splitk.fused");
            [fused setComputePipelineState:gSplitKFusedQF16KV];
            [fused setBuffer:qb offset:(NSUInteger)qElemOff*4 atIndex:0];
            [fused setBuffer:kb offset:0 atIndex:1];
            [fused setBuffer:vb offset:0 atIndex:2];
            [fused setBuffer:ob offset:0 atIndex:3];
            [fused setBytes:SP length:sizeof(SP) atIndex:4];
            [fused setBytes:SFP length:sizeof(SFP) atIndex:5];
            [fused setThreadgroupMemoryLength:fusedMemory atIndex:0];
            [fused dispatchThreadgroups:MTLSizeMake(heads,1,1) threadsPerThreadgroup:MTLSizeMake(fusedThreads,1,1)];
            recorder_end_compute_encoder(rec, fused);
            return 0;
        }
        size_t need = (size_t)heads * (size_t)nchunk * (size_t)(dk + 2) * sizeof(float);
        if (gSplitKPart == nil || gSplitKPartLen < need) {
            gSplitKPart = [gDevice newBufferWithLength:need options:MTLResourceStorageModePrivate];
            gSplitKPartLen = (gSplitKPart != nil) ? need : 0;
        }
        if (gSplitKPart != nil) {
            int SP[8] = {sq, sk, dm, heads, kvHeads, dk, causal, nchunk};
            float SFP[1] = {scale};
            id<MTLComputeCommandEncoder> e1 = recorder_compute_encoder(rec, @"mha.f16kv.decode.splitk.pass1");
            [e1 setComputePipelineState:gSplitKP1QF16KV];
            [e1 setBuffer:qb offset:(NSUInteger)qElemOff*4 atIndex:0];
            [e1 setBuffer:kb offset:0 atIndex:1];
            [e1 setBuffer:vb offset:0 atIndex:2];
            [e1 setBuffer:gSplitKPart offset:0 atIndex:3];
            [e1 setBytes:SP length:sizeof(SP) atIndex:4];
            [e1 setBytes:SFP length:sizeof(SFP) atIndex:5];
            [e1 dispatchThreadgroups:MTLSizeMake(heads,nchunk,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            recorder_end_compute_encoder(rec, e1);
            recorder_memory_barrier(rec);

            id<MTLComputeCommandEncoder> e2 = recorder_compute_encoder(rec, @"mha.f16kv.decode.splitk.pass2");
            [e2 setComputePipelineState:gSplitKP2];
            [e2 setBuffer:gSplitKPart offset:0 atIndex:0];
            [e2 setBuffer:ob offset:0 atIndex:1];
            [e2 setBytes:SP length:sizeof(SP) atIndex:2];
            [e2 dispatchThreadgroups:MTLSizeMake(heads,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            recorder_end_compute_encoder(rec, e2);
            return 0;
        }
    }

    int P[7] = {sq, sk, dm, heads, kvHeads, dk, causal};
    float FP[1] = {scale};
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"mha.f16kv.decode");
    [enc setComputePipelineState:gMHADecode64F16KV];
    [enc setBuffer:qb offset:(NSUInteger)qElemOff*4 atIndex:0];
    [enc setBuffer:kb offset:0 atIndex:1];
    [enc setBuffer:vb offset:0 atIndex:2];
    [enc setBuffer:ob offset:0 atIndex:3];
    [enc setBytes:P length:sizeof(P) atIndex:4];
    [enc setBytes:FP length:sizeof(FP) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(heads,sq,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

// FlashAttention-2 forward kernel (Dao 2023, §T109). TILED (§T349): a threadgroup of
// FTG query rows of ONE head cooperatively streams K/V in tiles of FTILE keys through
// threadgroup memory (sK/sV), so each K/V element is read from GLOBAL memory once per
// threadgroup instead of once per query row — the flash kernel ran at ~5% of peak,
// bandwidth-bound on those re-reads (§V22-measured). The PER-QUERY online-softmax
// recurrence (running max m, normalizer l, register acc[dk]) is UNCHANGED from the
// one-thread-per-row kernel, so the result is identical up to FP reassociation
// (V-CROSS §V3/§V11). Grid: threadgroups (ceil(seq/FTG), heads), FTG threads each.
// Threads whose query row ≥ seq stay active for the cooperative loads/barriers (uniform
// control flow) but write no output. dk bounded at 128; threadgroup tile is 16 KiB.
// corr=exp(m_old−m_new) rescales acc when the max grows; first key m=−INF → corr=0.
static NSString* const kFlashAttnSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "#define FTILE 16\n"
     "kernel void flashattn_f32(device const float* Q [[buffer(0)]],\n"
     "                          device const float* K [[buffer(1)]],\n"
     "                          device const float* V [[buffer(2)]],\n"
     "                          device float* O [[buffer(3)]],\n"
     "                          constant int* P [[buffer(4)]],\n"
     "                          constant float* FP [[buffer(5)]],\n"
     "                          uint3 tgpos [[threadgroup_position_in_grid]],\n"
     "                          uint3 tid3 [[thread_position_in_threadgroup]],\n"
     "                          uint3 ntg3 [[threads_per_threadgroup]]) {\n"
     "  int seq=P[0], dm=P[1], heads=P[2], dk=P[3], causal=P[4], kvHeads=P[5];\n"
     "  float scale=FP[0];\n"
     "  uint tid=tid3.x, ntg=ntg3.x;\n"
     "  int h=(int)tgpos.y; int i=(int)(tgpos.x*ntg + tid);\n"
     "  int rep=heads/kvHeads, dkv=kvHeads*dk, qOff=h*dk, kvOff=(h/rep)*dk;\n"
     "  bool active = i < seq;\n"
     "  int jmax = (active ? (causal ? (i+1) : seq) : 0);\n"
     "  threadgroup float sK[FTILE*128]; threadgroup float sV[FTILE*128];\n"
     "  float q[128]; if (active) for(int d=0;d<dk;d++) q[d]=Q[i*dm+qOff+d];\n"
     "  float m=-INFINITY, l=0.0f; float acc[128]; for(int d=0;d<dk;d++) acc[d]=0.0f;\n"
     "  int blockMaxJ = causal ? min(seq, (int)(tgpos.x*ntg + ntg)) : seq;\n"
     "  for (int t0=0; t0<blockMaxJ; t0+=FTILE){\n"
     "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "    for (int e=(int)tid; e<FTILE*dk; e+=(int)ntg){ int t=e/dk, d=e%dk; int j=t0+t;\n"
     "      float kv0=0.0f, vv0=0.0f; if (j<seq){ kv0=K[j*dkv+kvOff+d]; vv0=V[j*dkv+kvOff+d]; }\n"
     "      sK[e]=kv0; sV[e]=vv0; }\n"
     "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "    int thi = min(FTILE, jmax-t0);\n"
     "    for (int t=0;t<thi;t++){ int j=t0+t; if(j>=jmax) break;\n"
     "      float s=0.0f; for(int d=0;d<dk;d++) s+=q[d]*sK[t*dk+d]; s*=scale;\n"
     "      float mNew=max(m,s); float corr=exp(m-mNew); float p=exp(s-mNew);\n"
     "      l=corr*l+p; for(int d=0;d<dk;d++) acc[d]=corr*acc[d]+p*sV[t*dk+d]; m=mNew;\n"
     "    }\n"
     "  }\n"
     "  if (active) for(int d=0;d<dk;d++) O[i*dm+qOff+d]=acc[d]/l;\n"
     "}\n"
     "kernel void flashattn64_f32(device const float* Q [[buffer(0)]],\n"
     "                          device const float* K [[buffer(1)]],\n"
     "                          device const float* V [[buffer(2)]],\n"
     "                          device float* O [[buffer(3)]],\n"
     "                          constant int* P [[buffer(4)]],\n"
     "                          constant float* FP [[buffer(5)]],\n"
     "                          uint3 tgpos [[threadgroup_position_in_grid]],\n"
     "                          uint3 tid3 [[thread_position_in_threadgroup]],\n"
     "                          uint3 ntg3 [[threads_per_threadgroup]]) {\n"
     "  int seq=P[0], dm=P[1], heads=P[2], dk=P[3], causal=P[4], kvHeads=P[5];\n"
     "  float scale=FP[0];\n"
     "  uint tid=tid3.x, ntg=ntg3.x;\n"
     "  int h=(int)tgpos.y; int i=(int)(tgpos.x*ntg + tid);\n"
     "  int rep=heads/kvHeads, dkv=kvHeads*dk, qOff=h*dk, kvOff=(h/rep)*dk;\n"
     "  bool active = i < seq;\n"
     "  int jmax = (active ? (causal ? (i+1) : seq) : 0);\n"
     "  threadgroup float sK[FTILE*128]; threadgroup float sV[FTILE*128];\n"
     "  float q[64]; if (active) for(int d=0;d<64;d++) q[d]=Q[i*dm+qOff+d];\n"
     "  float m=-INFINITY, l=0.0f; float acc[64]; for(int d=0;d<64;d++) acc[d]=0.0f;\n"
     "  int blockMaxJ = causal ? min(seq, (int)(tgpos.x*ntg + ntg)) : seq;\n"
     "  for (int t0=0; t0<blockMaxJ; t0+=FTILE){\n"
     "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "    for (int e=(int)tid; e<FTILE*dk; e+=(int)ntg){ int t=e/dk, d=e%dk; int j=t0+t;\n"
     "      float kv0=0.0f, vv0=0.0f; if (j<seq){ kv0=K[j*dkv+kvOff+d]; vv0=V[j*dkv+kvOff+d]; }\n"
     "      sK[e]=kv0; sV[e]=vv0; }\n"
     "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "    int thi = min(FTILE, jmax-t0);\n"
     "    for (int t=0;t<thi;t++){ int j=t0+t; if(j>=jmax) break;\n"
     "      float s=0.0f; for(int d=0;d<64;d++) s+=q[d]*sK[t*dk+d]; s*=scale;\n"
     "      float mNew=max(m,s); float corr=exp(m-mNew); float p=exp(s-mNew);\n"
     "      l=corr*l+p; for(int d=0;d<64;d++) acc[d]=corr*acc[d]+p*sV[t*dk+d]; m=mNew;\n"
     "    }\n"
     "  }\n"
     "  if (active) for(int d=0;d<64;d++) O[i*dm+qOff+d]=acc[d]/l;\n"
     "}\n";

static id<MTLComputePipelineState> gFlashAttn = nil;
// dk==64 specialization, same defect as mha_decode64_f32: a runtime trip count makes the
// per-thread q[]/acc[] arrays dynamically indexed, so they spill out of registers.
static id<MTLComputePipelineState> gFlashAttn64 = nil;

static int ensure_flashattn(void) {
    if (gFlashAttn != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kFlashAttnSource options:nil error:&err];
    if (lib == nil) return -10;
    id<MTLFunction> fn = [lib newFunctionWithName:@"flashattn_f32"];
    if (fn == nil) return -11;
    gFlashAttn = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    if (gFlashAttn == nil) return -12;
    id<MTLFunction> fn64 = [lib newFunctionWithName:@"flashattn64_f32"];
    if (fn64 != nil) gFlashAttn64 = [gDevice newComputePipelineStateWithFunction:fn64 error:&err];
    return 0;
}

int mtl_flashattn_f32(const float* Q, const float* K, const float* V, float* O,
                      int seq, int dm, int heads, int dk, int causal, int kvHeads, float scale) {
    if (ensure_init() != 0) return -1;
    if (ensure_flashattn() != 0) return -5;
    OP_BEGIN;
    @autoreleasepool {
        size_t len = (size_t)seq * dm * sizeof(float);
        size_t kvLen = (size_t)seq * kvHeads * dk * sizeof(float); // K,V are [seq,kvHeads*dk]
        id<MTLBuffer> qb = pool_in(Q, len);
        id<MTLBuffer> kb = pool_in(K, kvLen);
        id<MTLBuffer> vb = pool_in(V, kvLen);
        id<MTLBuffer> ob = pool_buf(len);
        int P[6] = {seq, dm, heads, dk, causal, kvHeads};
        float FP[1] = {scale};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        id<MTLBuffer> fpb = pool_in(FP, sizeof(FP));
        if (qb == nil || kb == nil || vb == nil || ob == nil || pb == nil || fpb == nil) return -2;

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:(dk == 64 && gFlashAttn64 != nil) ? gFlashAttn64 : gFlashAttn];
        [enc setBuffer:qb offset:0 atIndex:0];
        [enc setBuffer:kb offset:0 atIndex:1];
        [enc setBuffer:vb offset:0 atIndex:2];
        [enc setBuffer:ob offset:0 atIndex:3];
        [enc setBuffer:pb offset:0 atIndex:4];
        [enc setBuffer:fpb offset:0 atIndex:5];
        // Tiled (§T349): threadgroup = FTG query rows of one head; grid (ceil(seq/FTG), heads).
        // FTG=64 matches the register-heavy §T337 guidance (acc[dk] + q[dk] per thread).
        NSUInteger ftg = 64;
        NSUInteger gx = ((NSUInteger)seq + ftg - 1) / ftg;
        [enc dispatchThreadgroups:MTLSizeMake(gx, (NSUInteger)heads, 1) threadsPerThreadgroup:MTLSizeMake(ftg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(O, ob.contents, len);
        return 0;
    }
}

// mtl_recorder_flashattn encodes O = flash-attention(Q,K,V) over device buffers into the
// recorder's command buffer. Q,O are [seq,dm]; K,V are [seq,kvHeads*dk]. Tiled kernel (§T349):
// threadgroups (ceil(seq/64), heads), 64 threads. No commit.
int mtl_recorder_flashattn(void* rec, void* qh, void* kh, void* vh, void* oh,
                           int seq, int dm, int heads, int dk, int causal, int kvHeads, float scale) {
    if (rec == NULL || qh == NULL || kh == NULL || vh == NULL || oh == NULL) return -2;
    if (ensure_flashattn() != 0) return -5;
    id<MTLBuffer> qb = (__bridge id<MTLBuffer>)qh;
    id<MTLBuffer> kb = (__bridge id<MTLBuffer>)kh;
    id<MTLBuffer> vb = (__bridge id<MTLBuffer>)vh;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)oh;
    int P[6] = {seq, dm, heads, dk, causal, kvHeads};
    float FP[1] = {scale};
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"flashattn");
    [enc setComputePipelineState:(dk == 64 && gFlashAttn64 != nil) ? gFlashAttn64 : gFlashAttn];
    [enc setBuffer:qb offset:0 atIndex:0];
    [enc setBuffer:kb offset:0 atIndex:1];
    [enc setBuffer:vb offset:0 atIndex:2];
    [enc setBuffer:ob offset:0 atIndex:3];
    [enc setBytes:P length:sizeof(P) atIndex:4];
    [enc setBytes:FP length:sizeof(FP) atIndex:5];
    NSUInteger ftg = 64;
    NSUInteger gx = ((NSUInteger)seq + ftg - 1) / ftg;
    [enc dispatchThreadgroups:MTLSizeMake(gx, (NSUInteger)heads, 1) threadsPerThreadgroup:MTLSizeMake(ftg, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

// softmax_causal (§T394): row softmax of the [rows,cols] score matrix S IN PLACE, with an optional
// causal mask (col j > row i → excluded). One 256-thread threadgroup per row (cooperative, §T346).
// Masked-out entries are zeroed so the subsequent S·V ignores them. Scale is pre-folded into S.
static NSString* const kSoftmaxCausalSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void softmax_causal(device float* S [[buffer(0)]],\n"
     "                           constant int* P [[buffer(1)]],\n"
     "                           uint row [[threadgroup_position_in_grid]],\n"
     "                           uint lane [[thread_position_in_threadgroup]],\n"
     "                           uint tgsize [[threads_per_threadgroup]]) {\n"
     "  int rows=P[0], cols=P[1], causal=P[2];\n"
     "  if ((int)row >= rows) return;\n"
     "  int base=(int)row*cols;\n"
     "  int jmax = causal ? ((int)row + 1) : cols;\n"
     "  threadgroup float red[256];\n"
     "  float m=-INFINITY;\n"
     "  for (int j=(int)lane;j<jmax;j+=(int)tgsize) m=max(m,S[base+j]);\n"
     "  red[lane]=m; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  for (uint s=tgsize/2;s>0;s>>=1){ if(lane<s) red[lane]=max(red[lane],red[lane+s]); threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
     "  m=red[0];\n"
     "  float sum=0.0f;\n"
     "  for (int j=(int)lane;j<jmax;j+=(int)tgsize){ float e=exp(S[base+j]-m); S[base+j]=e; sum+=e; }\n"
     "  red[lane]=sum; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  for (uint s=tgsize/2;s>0;s>>=1){ if(lane<s) red[lane]+=red[lane+s]; threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
     "  float inv=1.0f/red[0];\n"
     "  for (int j=(int)lane;j<cols;j+=(int)tgsize){ S[base+j] = (j<jmax) ? S[base+j]*inv : 0.0f; }\n"
     "}\n";

static id<MTLComputePipelineState> gSoftmaxCausal = nil;
static int ensure_softmax_causal(void) {
    if (gSoftmaxCausal != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kSoftmaxCausalSource options:nil error:&err];
    if (lib == nil) return -10;
    id<MTLFunction> fn = [lib newFunctionWithName:@"softmax_causal"];
    if (fn == nil) return -11;
    gSoftmaxCausal = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    return gSoftmaxCausal != nil ? 0 : -12;
}

// mtl_mha_mps (§T394): attention forward as MPS(Q·Kᵀ)→softmax(causal)→MPS(P·V), the reformulation
// §T393 showed is ~15× faster than the hand-written flash kernel (the two matmuls alone are 0.71ms
// vs flash's 11ms). Per head h: S = (Q_h·K_hᵀ)·scale via strided MPSMatrix views (column offset
// h·dk, rowBytes = full row) → causal softmax in place → O_h = S·V_h. One [seq,seq] scratch S is
// reused across heads; Metal hazard tracking orders each head's P·V read before the next Q·Kᵀ write.
// Q,O are [seq,dm]; K,V are [seq,kvHeads·dk]. GQA: kv head = h/(heads/kvHeads).
// §B56 (2026-07-14): this per-head strided two-matmul path returns NON-DETERMINISTIC WRONG
// outputs at seq≥≈512 (measured maxAbs 5e-3…7e-2, varies per run; seq≤256 stable). Extensive
// isolation proved it is NOT the cross-head scratch reuse the comment above assumed: per-head
// scratch (disjoint offsets AND separate MTLBuffers), per-head kernel objects, and even splitting
// the three stages into SEPARATE serialized command buffers ALL still reproduced it — so it is
// neither a scratch-aliasing nor an encoder-ordering hazard, but the strided MPSMatrix matmul path
// itself misbehaving at scale (the contiguous MPSGraph & flash paths are exact at identical shapes).
// The production OpMHA prefill route therefore uses mtl_mha_mpsgraph (see metal.go); this function
// is retained ONLY for the §T394 A/B benchmark (small-seq correctness + 512×8×64 timing).
int mtl_mha_mps(const float* Q, const float* K, const float* V, float* O,
                int seq, int dm, int heads, int dk, int causal, int kvHeads, float scale) {
    if (ensure_init() != 0) return -1;
    if (ensure_softmax_causal() != 0) return -5;
    @autoreleasepool {
        int kvDim = kvHeads * dk;
        int rep = heads / kvHeads;
        size_t qLen = (size_t)seq * dm * sizeof(float);
        size_t kvLen = (size_t)seq * kvDim * sizeof(float);
        size_t sLen = (size_t)seq * seq * sizeof(float);
        id<MTLBuffer> qb = [gDevice newBufferWithBytes:Q length:qLen options:MTLResourceStorageModeShared];
        id<MTLBuffer> kb = [gDevice newBufferWithBytes:K length:kvLen options:MTLResourceStorageModeShared];
        id<MTLBuffer> vb = [gDevice newBufferWithBytes:V length:kvLen options:MTLResourceStorageModeShared];
        id<MTLBuffer> ob = [gDevice newBufferWithLength:qLen options:MTLResourceStorageModeShared];
        id<MTLBuffer> sb = [gDevice newBufferWithLength:sLen options:MTLResourceStorageModeShared];
        if (qb == nil || kb == nil || vb == nil || ob == nil || sb == nil) return -2;

        int P[3] = {seq, seq, causal};

        // strided descriptors: a head is a dk-column window of the full [seq,·] row.
        MPSMatrixDescriptor* qDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:seq columns:dk rowBytes:(size_t)dm*sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* kvDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:seq columns:dk rowBytes:(size_t)kvDim*sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* sDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:seq columns:seq rowBytes:(size_t)seq*sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrixMultiplication* mmQK = [[MPSMatrixMultiplication alloc] initWithDevice:gDevice
            transposeLeft:NO transposeRight:YES resultRows:seq resultColumns:seq interiorColumns:dk alpha:scale beta:0.0];
        MPSMatrixMultiplication* mmPV = [[MPSMatrixMultiplication alloc] initWithDevice:gDevice
            transposeLeft:NO transposeRight:NO resultRows:seq resultColumns:dk interiorColumns:seq alpha:1.0 beta:0.0];

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        for (int h = 0; h < heads; h++) {
            int kvh = h / rep;
            MPSMatrix* mQ = [[MPSMatrix alloc] initWithBuffer:qb offset:(size_t)h*dk*sizeof(float) descriptor:qDesc];
            MPSMatrix* mK = [[MPSMatrix alloc] initWithBuffer:kb offset:(size_t)kvh*dk*sizeof(float) descriptor:kvDesc];
            MPSMatrix* mV = [[MPSMatrix alloc] initWithBuffer:vb offset:(size_t)kvh*dk*sizeof(float) descriptor:kvDesc];
            MPSMatrix* mO = [[MPSMatrix alloc] initWithBuffer:ob offset:(size_t)h*dk*sizeof(float) descriptor:qDesc];
            MPSMatrix* mS = [[MPSMatrix alloc] initWithBuffer:sb offset:0 descriptor:sDesc];
            // S = scale · Q_h · K_hᵀ
            [mmQK encodeToCommandBuffer:cmd leftMatrix:mQ rightMatrix:mK resultMatrix:mS];
            // softmax(S) row-wise with causal mask, in place
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:gSoftmaxCausal];
            [enc setBuffer:sb offset:0 atIndex:0];
            [enc setBytes:P length:sizeof(P) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(seq, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            // O_h = S · V_h
            [mmPV encodeToCommandBuffer:cmd leftMatrix:mS rightMatrix:mV resultMatrix:mO];
        }
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        memcpy(O, ob.contents, qLen);
        return 0;
    }
}

// ---- MPSGraph attention forward (§T621; the DEFAULT prefill path since §B56) --
// mtl_mha_mpsgraph builds ONE MPSGraph that batches all heads (unlike mtl_mha_mps's per-head
// serialized MPSMatrixMultiplication loop) and runs Apple's native graph compiler:
//   Q[seq,dm] -> [kvHeads,rep,seq,dk];  K,V[seq,kvDim] -> [kvHeads,rep,seq,dk] (rep broadcast)
//   S = scale·Q·Kᵀ  (+ baked causal −∞ mask)  ->  P = softmax_lastaxis(S)  ->  O = P·V  -> [seq,dm]
// The scale rides in as a [1] graph INPUT (broadcast multiply on Q), so the cached graph stays
// scale-independent with no per-call host-side fold. The graph + its placeholders are cached by
// (seq,kvHeads,rep,dk,causal); the causal mask is baked in as a graph constant. §T622: SHAPE-KEYED
// bounded cache (FIFO evict at ATTN_CACHE_CAP) so variable-length prefill (each prompt length is
// a distinct seq) keeps recently-seen lengths resident instead of recompiling ≈15-30ms per length
// (the prior cache held the LAST shape only). Manual matmul/softmax graph (macOS 12.3+) — NOT the
// macOS-15 scaledDotProductAttention primitive — so it runs on this OS.
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#define ATTN_CACHE_CAP 16
static MPSGraph*       gAttnGraphs[ATTN_CACHE_CAP] = {nil};
static MPSGraphTensor* gAttnQs[ATTN_CACHE_CAP] = {nil};
static MPSGraphTensor* gAttnKs[ATTN_CACHE_CAP] = {nil};
static MPSGraphTensor* gAttnVs[ATTN_CACHE_CAP] = {nil};
static MPSGraphTensor* gAttnScs[ATTN_CACHE_CAP] = {nil}; // [1] scale input (fed per call)
static MPSGraphTensor* gAttnOs[ATTN_CACHE_CAP] = {nil};
static int gAttnSigs[ATTN_CACHE_CAP][5]; // seq, kvHeads, rep, dk, causal
static int gAttnValid[ATTN_CACHE_CAP] = {0};
static int gAttnNext = 0; // FIFO insertion cursor
static int gAttnCacheCap = ATTN_CACHE_CAP; // effective cap (§T622 A/B: 1 == old last-shape cache)

// Batch-axis attention keeps a separate shape-keyed cache so batch=1 retains its established graph,
// compilation behavior, and numerical route without an added branch inside it.
static MPSGraph*       gBatchAttnGraphs[ATTN_CACHE_CAP] = {nil};
static MPSGraphTensor* gBatchAttnQs[ATTN_CACHE_CAP] = {nil};
static MPSGraphTensor* gBatchAttnKs[ATTN_CACHE_CAP] = {nil};
static MPSGraphTensor* gBatchAttnVs[ATTN_CACHE_CAP] = {nil};
static MPSGraphTensor* gBatchAttnScs[ATTN_CACHE_CAP] = {nil};
static MPSGraphTensor* gBatchAttnOs[ATTN_CACHE_CAP] = {nil};
static int gBatchAttnSigs[ATTN_CACHE_CAP][6]; // batch, seq, kvHeads, rep, dk, causal
static int gBatchAttnValid[ATTN_CACHE_CAP] = {0};
static int gBatchAttnNext = 0;

// Batched attention backward uses a separate cache so forward compilation and the established
// batch=1 MPSMatrix route keep their current residency and execution behavior.
static MPSGraph*       gBatchAttnBwdGraphs[ATTN_CACHE_CAP] = {nil};
static MPSGraphTensor* gBatchAttnBwdQs[ATTN_CACHE_CAP] = {nil};
static MPSGraphTensor* gBatchAttnBwdKs[ATTN_CACHE_CAP] = {nil};
static MPSGraphTensor* gBatchAttnBwdVs[ATTN_CACHE_CAP] = {nil};
static MPSGraphTensor* gBatchAttnBwdDOs[ATTN_CACHE_CAP] = {nil};
static MPSGraphTensor* gBatchAttnBwdScs[ATTN_CACHE_CAP] = {nil};
static MPSGraphTensor* gBatchAttnBwdDQs[ATTN_CACHE_CAP] = {nil};
static MPSGraphTensor* gBatchAttnBwdDKs[ATTN_CACHE_CAP] = {nil};
static MPSGraphTensor* gBatchAttnBwdDVs[ATTN_CACHE_CAP] = {nil};
static int gBatchAttnBwdSigs[ATTN_CACHE_CAP][6]; // batch, seq, kvHeads, rep, dk, causal
static int gBatchAttnBwdValid[ATTN_CACHE_CAP] = {0};
static int gBatchAttnBwdNext = 0;

// mtl_attn_cache_cap_set clamps the effective attention-graph cache cap to [1,ATTN_CACHE_CAP],
// clears all resident graphs (ARC releases them), resets the FIFO cursor, and returns the previous
// cap. cap==1 reproduces the pre-§T622 single last-shape cache for variable-length prefill A/B.
int mtl_attn_cache_cap_set(int cap) {
    int prev = gAttnCacheCap;
    if (cap < 1) cap = 1;
    if (cap > ATTN_CACHE_CAP) cap = ATTN_CACHE_CAP;
    for (int i = 0; i < ATTN_CACHE_CAP; i++) {
        gAttnGraphs[i] = nil; gAttnQs[i] = nil; gAttnKs[i] = nil;
        gAttnVs[i] = nil; gAttnScs[i] = nil; gAttnOs[i] = nil; gAttnValid[i] = 0;
        gBatchAttnGraphs[i] = nil; gBatchAttnQs[i] = nil; gBatchAttnKs[i] = nil;
        gBatchAttnVs[i] = nil; gBatchAttnScs[i] = nil; gBatchAttnOs[i] = nil;
        gBatchAttnValid[i] = 0;
        gBatchAttnBwdGraphs[i] = nil; gBatchAttnBwdQs[i] = nil; gBatchAttnBwdKs[i] = nil;
        gBatchAttnBwdVs[i] = nil; gBatchAttnBwdDOs[i] = nil; gBatchAttnBwdScs[i] = nil;
        gBatchAttnBwdDQs[i] = nil; gBatchAttnBwdDKs[i] = nil; gBatchAttnBwdDVs[i] = nil;
        gBatchAttnBwdValid[i] = 0;
    }
    gAttnNext = 0; gBatchAttnNext = 0; gBatchAttnBwdNext = 0;
    gAttnCacheCap = cap;
    return prev;
}

// ensure_attn_graph returns the cache slot index for the given signature (building
// & storing on miss), or -20 on failure. Object-pointer statics are __strong under
// ARC: slot assignment retains the new graph/tensors and releases evicted ones.
static int ensure_attn_graph(int seq, int kvHeads, int rep, int dk, int causal) {
    int sig[5] = {seq, kvHeads, rep, dk, causal};
    for (int i = 0; i < gAttnCacheCap; i++)
        if (gAttnValid[i] && memcmp(sig, gAttnSigs[i], sizeof(sig)) == 0) return i;
    @autoreleasepool {
        int heads = kvHeads * rep;
        int dm = heads * dk;
        int kvDim = kvHeads * dk;
        MPSGraph* g = [MPSGraph new];
        MPSGraphTensor* Q = [g placeholderWithShape:@[@(seq), @(dm)]    dataType:MPSDataTypeFloat32 name:@"Q"];
        MPSGraphTensor* K = [g placeholderWithShape:@[@(seq), @(kvDim)] dataType:MPSDataTypeFloat32 name:@"K"];
        MPSGraphTensor* V = [g placeholderWithShape:@[@(seq), @(kvDim)] dataType:MPSDataTypeFloat32 name:@"V"];
        // The 1/√dk·attn-temp scale as a [1] INPUT (broadcast multiply) — fed per call, so
        // the cached graph stays scale-independent WITHOUT the old per-call host-side
        // Q'=scale·Q fold (a 1MB malloc + single-threaded loop that cost ≈100µs a call).
        MPSGraphTensor* Sc = [g placeholderWithShape:@[@1] dataType:MPSDataTypeFloat32 name:@"scale"];
        MPSGraphTensor* Qsc = [g multiplicationWithPrimaryTensor:Q secondaryTensor:Sc name:nil];

        // Q[seq, kvHeads, rep, dk] -> [kvHeads, rep, seq, dk]. Head h = kvh*rep + r (matches
        // ref: kvOff=(h/rep)*dk, so heads rep-grouped by kv head — contiguous in the reshape).
        MPSGraphTensor* Qr = [g reshapeTensor:Qsc withShape:@[@(seq), @(kvHeads), @(rep), @(dk)] name:nil];
        MPSGraphTensor* Qt = [g transposeTensor:Qr permutation:@[@1,@2,@0,@3] name:nil]; // [kvHeads,rep,seq,dk]
        // K,V[seq, kvHeads, 1, dk] -> [kvHeads, 1, seq, dk] -> broadcast rep -> [kvHeads,rep,seq,dk].
        MPSGraphTensor* Kr = [g reshapeTensor:K withShape:@[@(seq), @(kvHeads), @1, @(dk)] name:nil];
        MPSGraphTensor* Kt = [g transposeTensor:Kr permutation:@[@1,@2,@0,@3] name:nil]; // [kvHeads,1,seq,dk]
        MPSGraphTensor* Kb = [g broadcastTensor:Kt toShape:@[@(kvHeads), @(rep), @(seq), @(dk)] name:nil];
        MPSGraphTensor* Vr = [g reshapeTensor:V withShape:@[@(seq), @(kvHeads), @1, @(dk)] name:nil];
        MPSGraphTensor* Vt = [g transposeTensor:Vr permutation:@[@1,@2,@0,@3] name:nil];
        MPSGraphTensor* Vb = [g broadcastTensor:Vt toShape:@[@(kvHeads), @(rep), @(seq), @(dk)] name:nil];
        // Kᵀ over the last two axes: [kvHeads,rep,dk,seq].
        MPSGraphTensor* KbT = [g transposeTensor:Kb dimension:2 withDimension:3 name:nil];

        // S = Q'·Kᵀ  ->  [kvHeads,rep,seq,seq]. Q' = Sc·Q was applied above via the [1]
        // scale input, so the cached graph stays scale-independent.
        MPSGraphTensor* S = [g matrixMultiplicationWithPrimaryTensor:Qt secondaryTensor:KbT name:nil];

        // Causal additive mask baked as a graph constant: 0 for j<=i, -1e30 for j>i.
        MPSGraphTensor* Sm = S;
        if (causal) {
            size_t n = (size_t)seq * seq;
            float* mask = (float*)malloc(n * sizeof(float));
            for (int i = 0; i < seq; i++)
                for (int j = 0; j < seq; j++)
                    mask[(size_t)i*seq + j] = (j <= i) ? 0.0f : -1.0e30f;
            NSData* md = [NSData dataWithBytes:mask length:n*sizeof(float)];
            free(mask);
            MPSGraphTensor* M = [g constantWithData:md shape:@[@(seq), @(seq)] dataType:MPSDataTypeFloat32];
            Sm = [g additionWithPrimaryTensor:S secondaryTensor:M name:nil];
        }
        MPSGraphTensor* P = [g softMaxWithTensor:Sm axis:3 name:nil];
        MPSGraphTensor* O4 = [g matrixMultiplicationWithPrimaryTensor:P secondaryTensor:Vb name:nil]; // [kvHeads,rep,seq,dk]
        MPSGraphTensor* Ot = [g transposeTensor:O4 permutation:@[@2,@0,@1,@3] name:nil]; // [seq,kvHeads,rep,dk]
        MPSGraphTensor* O  = [g reshapeTensor:Ot withShape:@[@(seq), @(dm)] name:nil];

        int slot = gAttnNext;                 // FIFO: overwrite oldest at cap.
        gAttnGraphs[slot] = g;                 // ARC __strong: retains g, releases
        gAttnQs[slot] = Q; gAttnKs[slot] = K;  // any prior occupant of the slot.
        gAttnVs[slot] = V; gAttnOs[slot] = O;
        gAttnScs[slot] = Sc;
        memcpy(gAttnSigs[slot], sig, sizeof(sig));
        gAttnValid[slot] = 1;
        gAttnNext = (slot + 1) % gAttnCacheCap;
        return g != nil ? slot : -20;
    }
}

static int ensure_batch_attn_graph(int batch, int seq, int kvHeads, int rep, int dk, int causal) {
    int sig[6] = {batch, seq, kvHeads, rep, dk, causal};
    for (int i = 0; i < gAttnCacheCap; i++)
        if (gBatchAttnValid[i] && memcmp(sig, gBatchAttnSigs[i], sizeof(sig)) == 0) return i;
    @autoreleasepool {
        int heads = kvHeads * rep;
        int dm = heads * dk;
        int kvDim = kvHeads * dk;
        MPSGraph* g = [MPSGraph new];
        MPSGraphTensor* Q = [g placeholderWithShape:@[@(batch), @(seq), @(dm)]
                                               dataType:MPSDataTypeFloat32 name:@"Q_batch"];
        MPSGraphTensor* K = [g placeholderWithShape:@[@(batch), @(seq), @(kvDim)]
                                               dataType:MPSDataTypeFloat32 name:@"K_batch"];
        MPSGraphTensor* V = [g placeholderWithShape:@[@(batch), @(seq), @(kvDim)]
                                               dataType:MPSDataTypeFloat32 name:@"V_batch"];
        MPSGraphTensor* Sc = [g placeholderWithShape:@[@1]
                                                dataType:MPSDataTypeFloat32 name:@"scale_batch"];
        MPSGraphTensor* Qsc = [g multiplicationWithPrimaryTensor:Q secondaryTensor:Sc name:nil];

        MPSGraphTensor* Qr = [g reshapeTensor:Qsc
                                    withShape:@[@(batch), @(seq), @(kvHeads), @(rep), @(dk)] name:nil];
        MPSGraphTensor* Qt = [g transposeTensor:Qr permutation:@[@0,@2,@3,@1,@4] name:nil];
        MPSGraphTensor* Kr = [g reshapeTensor:K
                                    withShape:@[@(batch), @(seq), @(kvHeads), @1, @(dk)] name:nil];
        MPSGraphTensor* Kt = [g transposeTensor:Kr permutation:@[@0,@2,@3,@1,@4] name:nil];
        MPSGraphTensor* Kb = [g broadcastTensor:Kt
                                       toShape:@[@(batch), @(kvHeads), @(rep), @(seq), @(dk)] name:nil];
        MPSGraphTensor* Vr = [g reshapeTensor:V
                                    withShape:@[@(batch), @(seq), @(kvHeads), @1, @(dk)] name:nil];
        MPSGraphTensor* Vt = [g transposeTensor:Vr permutation:@[@0,@2,@3,@1,@4] name:nil];
        MPSGraphTensor* Vb = [g broadcastTensor:Vt
                                       toShape:@[@(batch), @(kvHeads), @(rep), @(seq), @(dk)] name:nil];
        MPSGraphTensor* KbT = [g transposeTensor:Kb dimension:3 withDimension:4 name:nil];
        MPSGraphTensor* S = [g matrixMultiplicationWithPrimaryTensor:Qt secondaryTensor:KbT name:nil];
        MPSGraphTensor* Sm = S;
        if (causal) {
            size_t n = (size_t)seq * seq;
            float* mask = (float*)malloc(n * sizeof(float));
            for (int i = 0; i < seq; i++)
                for (int j = 0; j < seq; j++)
                    mask[(size_t)i*seq + j] = (j <= i) ? 0.0f : -1.0e30f;
            NSData* md = [NSData dataWithBytes:mask length:n*sizeof(float)];
            free(mask);
            MPSGraphTensor* M = [g constantWithData:md shape:@[@(seq), @(seq)]
                                             dataType:MPSDataTypeFloat32];
            Sm = [g additionWithPrimaryTensor:S secondaryTensor:M name:nil];
        }
        MPSGraphTensor* P = [g softMaxWithTensor:Sm axis:4 name:nil];
        MPSGraphTensor* O5 = [g matrixMultiplicationWithPrimaryTensor:P secondaryTensor:Vb name:nil];
        MPSGraphTensor* Ot = [g transposeTensor:O5 permutation:@[@0,@3,@1,@2,@4] name:nil];
        MPSGraphTensor* O = [g reshapeTensor:Ot withShape:@[@(batch), @(seq), @(dm)] name:nil];

        int slot = gBatchAttnNext;
        gBatchAttnGraphs[slot] = g;
        gBatchAttnQs[slot] = Q; gBatchAttnKs[slot] = K; gBatchAttnVs[slot] = V;
        gBatchAttnScs[slot] = Sc; gBatchAttnOs[slot] = O;
        memcpy(gBatchAttnSigs[slot], sig, sizeof(sig));
        gBatchAttnValid[slot] = 1;
        gBatchAttnNext = (slot + 1) % gAttnCacheCap;
        return g != nil ? slot : -20;
    }
}

static int ensure_batch_attn_backward_graph(int batch, int seq, int kvHeads, int rep, int dk, int causal) {
    int sig[6] = {batch, seq, kvHeads, rep, dk, causal};
    for (int i = 0; i < gAttnCacheCap; i++)
        if (gBatchAttnBwdValid[i] && memcmp(sig, gBatchAttnBwdSigs[i], sizeof(sig)) == 0) return i;
    @autoreleasepool {
        int heads = kvHeads * rep;
        int dm = heads * dk;
        int kvDim = kvHeads * dk;
        MPSGraph* g = [MPSGraph new];
        MPSGraphTensor* Q = [g placeholderWithShape:@[@(batch), @(seq), @(dm)]
                                               dataType:MPSDataTypeFloat32 name:@"Q_batch_bwd"];
        MPSGraphTensor* K = [g placeholderWithShape:@[@(batch), @(seq), @(kvDim)]
                                               dataType:MPSDataTypeFloat32 name:@"K_batch_bwd"];
        MPSGraphTensor* V = [g placeholderWithShape:@[@(batch), @(seq), @(kvDim)]
                                               dataType:MPSDataTypeFloat32 name:@"V_batch_bwd"];
        MPSGraphTensor* dO = [g placeholderWithShape:@[@(batch), @(seq), @(dm)]
                                                dataType:MPSDataTypeFloat32 name:@"dO_batch_bwd"];
        MPSGraphTensor* Sc = [g placeholderWithShape:@[@1]
                                                dataType:MPSDataTypeFloat32 name:@"scale_batch_bwd"];
        MPSGraphTensor* Qsc = [g multiplicationWithPrimaryTensor:Q secondaryTensor:Sc name:nil];

        MPSGraphTensor* Qr = [g reshapeTensor:Qsc
                                    withShape:@[@(batch), @(seq), @(kvHeads), @(rep), @(dk)] name:nil];
        MPSGraphTensor* Qt = [g transposeTensor:Qr permutation:@[@0,@2,@3,@1,@4] name:nil];
        MPSGraphTensor* Kr = [g reshapeTensor:K
                                    withShape:@[@(batch), @(seq), @(kvHeads), @1, @(dk)] name:nil];
        MPSGraphTensor* Kt = [g transposeTensor:Kr permutation:@[@0,@2,@3,@1,@4] name:nil];
        MPSGraphTensor* Kb = [g broadcastTensor:Kt
                                       toShape:@[@(batch), @(kvHeads), @(rep), @(seq), @(dk)] name:nil];
        MPSGraphTensor* Vr = [g reshapeTensor:V
                                    withShape:@[@(batch), @(seq), @(kvHeads), @1, @(dk)] name:nil];
        MPSGraphTensor* Vt = [g transposeTensor:Vr permutation:@[@0,@2,@3,@1,@4] name:nil];
        MPSGraphTensor* Vb = [g broadcastTensor:Vt
                                       toShape:@[@(batch), @(kvHeads), @(rep), @(seq), @(dk)] name:nil];
        MPSGraphTensor* KbT = [g transposeTensor:Kb dimension:3 withDimension:4 name:nil];
        MPSGraphTensor* S = [g matrixMultiplicationWithPrimaryTensor:Qt secondaryTensor:KbT name:nil];
        MPSGraphTensor* Sm = S;
        if (causal) {
            size_t n = (size_t)seq * seq;
            float* mask = (float*)malloc(n * sizeof(float));
            for (int i = 0; i < seq; i++)
                for (int j = 0; j < seq; j++)
                    mask[(size_t)i*seq + j] = (j <= i) ? 0.0f : -1.0e30f;
            NSData* md = [NSData dataWithBytes:mask length:n*sizeof(float)];
            free(mask);
            MPSGraphTensor* M = [g constantWithData:md shape:@[@(seq), @(seq)]
                                             dataType:MPSDataTypeFloat32];
            Sm = [g additionWithPrimaryTensor:S secondaryTensor:M name:nil];
        }
        MPSGraphTensor* P = [g softMaxWithTensor:Sm axis:4 name:nil];
        MPSGraphTensor* dOr = [g reshapeTensor:dO
                                     withShape:@[@(batch), @(seq), @(kvHeads), @(rep), @(dk)] name:nil];
        MPSGraphTensor* dOt = [g transposeTensor:dOr permutation:@[@0,@2,@3,@1,@4] name:nil];
        MPSGraphTensor* Pt = [g transposeTensor:P dimension:3 withDimension:4 name:nil];
        MPSGraphTensor* VbT = [g transposeTensor:Vb dimension:3 withDimension:4 name:nil];
        MPSGraphTensor* dVrep = [g matrixMultiplicationWithPrimaryTensor:Pt secondaryTensor:dOt name:nil];
        MPSGraphTensor* dP = [g matrixMultiplicationWithPrimaryTensor:dOt secondaryTensor:VbT name:nil];
        MPSGraphTensor* pdP = [g multiplicationWithPrimaryTensor:P secondaryTensor:dP name:nil];
        MPSGraphTensor* delta4 = [g reductionSumWithTensor:pdP axis:4 name:nil];
        MPSGraphTensor* delta5 = [g reshapeTensor:delta4
                                      withShape:@[@(batch), @(kvHeads), @(rep), @(seq), @1] name:nil];
        MPSGraphTensor* centered = [g subtractionWithPrimaryTensor:dP secondaryTensor:delta5 name:nil];
        MPSGraphTensor* dS = [g multiplicationWithPrimaryTensor:P secondaryTensor:centered name:nil];
        MPSGraphTensor* dQsc = [g matrixMultiplicationWithPrimaryTensor:dS secondaryTensor:Kb name:nil];
        MPSGraphTensor* dQt = [g multiplicationWithPrimaryTensor:dQsc secondaryTensor:Sc name:nil];
        MPSGraphTensor* dSt = [g transposeTensor:dS dimension:3 withDimension:4 name:nil];
        MPSGraphTensor* dKrep = [g matrixMultiplicationWithPrimaryTensor:dSt secondaryTensor:Qt name:nil];
        MPSGraphTensor* dK4 = [g reductionSumWithTensor:dKrep axis:2 name:nil];
        MPSGraphTensor* dV4 = [g reductionSumWithTensor:dVrep axis:2 name:nil];
        MPSGraphTensor* dQtr = [g transposeTensor:dQt permutation:@[@0,@3,@1,@2,@4] name:nil];
        MPSGraphTensor* dKtr = [g transposeTensor:dK4 permutation:@[@0,@3,@1,@2,@4] name:nil];
        MPSGraphTensor* dVtr = [g transposeTensor:dV4 permutation:@[@0,@3,@1,@2,@4] name:nil];
        MPSGraphTensor* dQ = [g reshapeTensor:dQtr withShape:@[@(batch), @(seq), @(dm)] name:nil];
        MPSGraphTensor* dK = [g reshapeTensor:dKtr withShape:@[@(batch), @(seq), @(kvDim)] name:nil];
        MPSGraphTensor* dV = [g reshapeTensor:dVtr withShape:@[@(batch), @(seq), @(kvDim)] name:nil];
        if (g == nil || dQ == nil || dK == nil || dV == nil) return -20;

        int slot = gBatchAttnBwdNext;
        gBatchAttnBwdGraphs[slot] = g;
        gBatchAttnBwdQs[slot] = Q; gBatchAttnBwdKs[slot] = K; gBatchAttnBwdVs[slot] = V;
        gBatchAttnBwdDOs[slot] = dO; gBatchAttnBwdScs[slot] = Sc;
        gBatchAttnBwdDQs[slot] = dQ; gBatchAttnBwdDKs[slot] = dK; gBatchAttnBwdDVs[slot] = dV;
        memcpy(gBatchAttnBwdSigs[slot], sig, sizeof(sig));
        gBatchAttnBwdValid[slot] = 1;
        gBatchAttnBwdNext = (slot + 1) % gAttnCacheCap;
        return slot;
    }
}

int mtl_mha_mpsgraph(const float* Q, const float* K, const float* V, float* O,
                     int seq, int dm, int heads, int dk, int causal, int kvHeads, float scale) {
    if (ensure_init() != 0) return -1;
    int rep = heads / kvHeads;
    int kvDim = kvHeads * dk;
    OP_BEGIN;
    @autoreleasepool {
        int slot = ensure_attn_graph(seq, kvHeads, rep, dk, causal);
        if (slot < 0) return -20;

        // The scale varies with dk and the YaRN attn temperature; it is fed as the [1]
        // scale INPUT of the cached graph (broadcast multiply on the GPU) — no per-call
        // host-side Q'=scale·Q fold (was a 1MB malloc + single-threaded loop) and the
        // graph stays scale-independent. Buffers come from the op pool (§T336) instead
        // of fresh per-call device allocations, and the graph is ENCODED into one
        // MPSCommandBuffer rather than runWithMTLCommandQueue's heavier run path.
        size_t qN = (size_t)seq * dm, kvN = (size_t)seq * kvDim;
        id<MTLBuffer> qb = pool_in(Q, qN*sizeof(float));
        id<MTLBuffer> kb = pool_in(K, kvN*sizeof(float));
        id<MTLBuffer> vb = pool_in(V, kvN*sizeof(float));
        id<MTLBuffer> sb = pool_in(&scale, sizeof(float));
        id<MTLBuffer> ob = pool_buf(qN*sizeof(float));
        if (qb == nil || kb == nil || vb == nil || sb == nil || ob == nil) return -2;

        MPSGraphTensorData* qd = [[MPSGraphTensorData alloc] initWithMTLBuffer:qb shape:@[@(seq), @(dm)]    dataType:MPSDataTypeFloat32];
        MPSGraphTensorData* kd = [[MPSGraphTensorData alloc] initWithMTLBuffer:kb shape:@[@(seq), @(kvDim)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData* vd = [[MPSGraphTensorData alloc] initWithMTLBuffer:vb shape:@[@(seq), @(kvDim)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData* sd = [[MPSGraphTensorData alloc] initWithMTLBuffer:sb shape:@[@1]               dataType:MPSDataTypeFloat32];
        MPSGraphTensorData* od = [[MPSGraphTensorData alloc] initWithMTLBuffer:ob shape:@[@(seq), @(dm)]    dataType:MPSDataTypeFloat32];
        if (qd == nil || kd == nil || vd == nil || sd == nil || od == nil) return -2;

        NSDictionary* feeds = @{gAttnQs[slot]:qd, gAttnKs[slot]:kd, gAttnVs[slot]:vd, gAttnScs[slot]:sd};
        MPSCommandBuffer* cmd = [MPSCommandBuffer commandBufferFromCommandQueue:gQueue];
        if (cmd == nil) return -3;
        [gAttnGraphs[slot] encodeToCommandBuffer:cmd
                                    feeds:feeds
                         targetOperations:nil
                        resultsDictionary:@{gAttnOs[slot]:od}
                      executionDescriptor:nil];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(O, ob.contents, qN*sizeof(float));
        return 0;
    }
}

int mtl_mha_mpsgraph_batched(const float* Q, const float* K, const float* V, float* O,
                             int batch, int seq, int dm, int heads, int dk,
                             int causal, int kvHeads, float scale) {
    if (ensure_init() != 0) return -1;
    int rep = heads / kvHeads;
    int kvDim = kvHeads * dk;
    OP_BEGIN;
    @autoreleasepool {
        int slot = ensure_batch_attn_graph(batch, seq, kvHeads, rep, dk, causal);
        if (slot < 0) return slot;

        size_t qN = (size_t)batch * seq * dm;
        size_t kvN = (size_t)batch * seq * kvDim;
        id<MTLBuffer> qb = pool_in(Q, qN*sizeof(float));
        id<MTLBuffer> kb = pool_in(K, kvN*sizeof(float));
        id<MTLBuffer> vb = pool_in(V, kvN*sizeof(float));
        id<MTLBuffer> sb = pool_in(&scale, sizeof(float));
        id<MTLBuffer> ob = pool_buf(qN*sizeof(float));
        if (qb == nil || kb == nil || vb == nil || sb == nil || ob == nil) return -2;

        NSArray<NSNumber*>* qShape = @[@(batch), @(seq), @(dm)];
        NSArray<NSNumber*>* kvShape = @[@(batch), @(seq), @(kvDim)];
        MPSGraphTensorData* qd = [[MPSGraphTensorData alloc] initWithMTLBuffer:qb shape:qShape
                                                                      dataType:MPSDataTypeFloat32];
        MPSGraphTensorData* kd = [[MPSGraphTensorData alloc] initWithMTLBuffer:kb shape:kvShape
                                                                      dataType:MPSDataTypeFloat32];
        MPSGraphTensorData* vd = [[MPSGraphTensorData alloc] initWithMTLBuffer:vb shape:kvShape
                                                                      dataType:MPSDataTypeFloat32];
        MPSGraphTensorData* sd = [[MPSGraphTensorData alloc] initWithMTLBuffer:sb shape:@[@1]
                                                                      dataType:MPSDataTypeFloat32];
        MPSGraphTensorData* od = [[MPSGraphTensorData alloc] initWithMTLBuffer:ob shape:qShape
                                                                      dataType:MPSDataTypeFloat32];
        if (qd == nil || kd == nil || vd == nil || sd == nil || od == nil) return -2;

        NSDictionary* feeds = @{gBatchAttnQs[slot]:qd, gBatchAttnKs[slot]:kd,
                                gBatchAttnVs[slot]:vd, gBatchAttnScs[slot]:sd};
        MPSCommandBuffer* cmd = [MPSCommandBuffer commandBufferFromCommandQueue:gQueue];
        if (cmd == nil) return -3;
        [gBatchAttnGraphs[slot] encodeToCommandBuffer:cmd
                                         feeds:feeds
                              targetOperations:nil
                             resultsDictionary:@{gBatchAttnOs[slot]:od}
                           executionDescriptor:nil];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        memcpy(O, ob.contents, qN*sizeof(float));
        return 0;
    }
}

int mtl_mha_backward_mpsgraph_batched(const float* Q, const float* K, const float* V, const float* dO,
                                      float* dQ, float* dK, float* dV,
                                      int batch, int seq, int dm, int heads, int dk,
                                      int causal, int kvHeads, float scale) {
    if (ensure_init() != 0) return -1;
    int rep = heads / kvHeads;
    int kvDim = kvHeads * dk;
    OP_BEGIN;
    @autoreleasepool {
        int slot = ensure_batch_attn_backward_graph(batch, seq, kvHeads, rep, dk, causal);
        if (slot < 0) return slot;

        size_t qN = (size_t)batch * seq * dm;
        size_t kvN = (size_t)batch * seq * kvDim;
        id<MTLBuffer> qb = pool_in(Q, qN*sizeof(float));
        id<MTLBuffer> kb = pool_in(K, kvN*sizeof(float));
        id<MTLBuffer> vb = pool_in(V, kvN*sizeof(float));
        id<MTLBuffer> dob = pool_in(dO, qN*sizeof(float));
        id<MTLBuffer> sb = pool_in(&scale, sizeof(float));
        id<MTLBuffer> dqb = pool_buf(qN*sizeof(float));
        id<MTLBuffer> dkb = pool_buf(kvN*sizeof(float));
        id<MTLBuffer> dvb = pool_buf(kvN*sizeof(float));
        if (!qb || !kb || !vb || !dob || !sb || !dqb || !dkb || !dvb) return -2;

        NSArray<NSNumber*>* qShape = @[@(batch), @(seq), @(dm)];
        NSArray<NSNumber*>* kvShape = @[@(batch), @(seq), @(kvDim)];
        MPSGraphTensorData* qd = [[MPSGraphTensorData alloc] initWithMTLBuffer:qb shape:qShape
                                                                      dataType:MPSDataTypeFloat32];
        MPSGraphTensorData* kd = [[MPSGraphTensorData alloc] initWithMTLBuffer:kb shape:kvShape
                                                                      dataType:MPSDataTypeFloat32];
        MPSGraphTensorData* vd = [[MPSGraphTensorData alloc] initWithMTLBuffer:vb shape:kvShape
                                                                      dataType:MPSDataTypeFloat32];
        MPSGraphTensorData* dod = [[MPSGraphTensorData alloc] initWithMTLBuffer:dob shape:qShape
                                                                       dataType:MPSDataTypeFloat32];
        MPSGraphTensorData* sd = [[MPSGraphTensorData alloc] initWithMTLBuffer:sb shape:@[@1]
                                                                      dataType:MPSDataTypeFloat32];
        MPSGraphTensorData* dqd = [[MPSGraphTensorData alloc] initWithMTLBuffer:dqb shape:qShape
                                                                       dataType:MPSDataTypeFloat32];
        MPSGraphTensorData* dkd = [[MPSGraphTensorData alloc] initWithMTLBuffer:dkb shape:kvShape
                                                                       dataType:MPSDataTypeFloat32];
        MPSGraphTensorData* dvd = [[MPSGraphTensorData alloc] initWithMTLBuffer:dvb shape:kvShape
                                                                       dataType:MPSDataTypeFloat32];
        if (!qd || !kd || !vd || !dod || !sd || !dqd || !dkd || !dvd) return -2;

        NSDictionary* feeds = @{gBatchAttnBwdQs[slot]:qd, gBatchAttnBwdKs[slot]:kd,
                                gBatchAttnBwdVs[slot]:vd, gBatchAttnBwdDOs[slot]:dod,
                                gBatchAttnBwdScs[slot]:sd};
        NSDictionary* results = @{gBatchAttnBwdDQs[slot]:dqd, gBatchAttnBwdDKs[slot]:dkd,
                                  gBatchAttnBwdDVs[slot]:dvd};
        MPSCommandBuffer* cmd = [MPSCommandBuffer commandBufferFromCommandQueue:gQueue];
        if (cmd == nil) return -3;
        [gBatchAttnBwdGraphs[slot] encodeToCommandBuffer:cmd
                                            feeds:feeds
                                 targetOperations:nil
                                resultsDictionary:results
                              executionDescriptor:nil];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(dQ, dqb.contents, qN*sizeof(float));
        memcpy(dK, dkb.contents, kvN*sizeof(float));
        memcpy(dV, dvb.contents, kvN*sizeof(float));
        return 0;
    }
}

// ---- Cached pre-norm exact-GELU FFN graphs ----------------------------------
// The forward and explicit VJP are separate graph submissions because the
// upstream gradient is unavailable during the tape's forward pass. Each cache is
// bounded and keyed by rows/dim/hidden; epsilon is a scalar input so changing it
// does not trigger compilation.
#define FFN_CACHE_CAP 16

typedef struct {
    __unsafe_unretained MPSGraphTensor* xhat;
    __unsafe_unretained MPSGraphTensor* norm;
    __unsafe_unretained MPSGraphTensor* z;
    __unsafe_unretained MPSGraphTensor* cdf;
    __unsafe_unretained MPSGraphTensor* act;
    __unsafe_unretained MPSGraphTensor* inv;
    __unsafe_unretained MPSGraphTensor* y;
} prenorm_ffn_nodes;

static prenorm_ffn_nodes build_prenorm_ffn_nodes(
    MPSGraph* g, MPSGraphTensor* X, MPSGraphTensor* Gamma, MPSGraphTensor* Beta,
    MPSGraphTensor* W1, MPSGraphTensor* B1, MPSGraphTensor* W2, MPSGraphTensor* B2,
    MPSGraphTensor* Eps) {
    MPSGraphTensor* mean = [g meanOfTensor:X axes:@[@1] name:nil];
    MPSGraphTensor* centered = [g subtractionWithPrimaryTensor:X secondaryTensor:mean name:nil];
    MPSGraphTensor* variance = [g meanOfTensor:[g squareWithTensor:centered name:nil]
                                         axes:@[@1] name:nil];
    MPSGraphTensor* std = [g squareRootWithTensor:
                             [g additionWithPrimaryTensor:variance secondaryTensor:Eps name:nil]
                                               name:nil];
    MPSGraphTensor* one = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor* inv = [g divisionWithPrimaryTensor:one secondaryTensor:std name:nil];
    MPSGraphTensor* xhat = [g multiplicationWithPrimaryTensor:centered secondaryTensor:inv name:nil];
    MPSGraphTensor* norm = [g additionWithPrimaryTensor:
                              [g multiplicationWithPrimaryTensor:xhat secondaryTensor:Gamma name:nil]
                                          secondaryTensor:Beta name:nil];
    MPSGraphTensor* z = [g additionWithPrimaryTensor:
                           [g matrixMultiplicationWithPrimaryTensor:norm secondaryTensor:W1 name:nil]
                                       secondaryTensor:B1 name:nil];
    MPSGraphTensor* half = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor* invSqrt2 = [g constantWithScalar:0.7071067811865475244
                                           dataType:MPSDataTypeFloat32];
    MPSGraphTensor* erfZ = [g erfWithTensor:
                              [g multiplicationWithPrimaryTensor:z secondaryTensor:invSqrt2 name:nil]
                                       name:nil];
    MPSGraphTensor* cdf = [g multiplicationWithPrimaryTensor:half
                                             secondaryTensor:
                              [g additionWithPrimaryTensor:one secondaryTensor:erfZ name:nil]
                                                        name:nil];
    MPSGraphTensor* act = [g multiplicationWithPrimaryTensor:z secondaryTensor:cdf name:nil];
    MPSGraphTensor* ff = [g additionWithPrimaryTensor:
                            [g matrixMultiplicationWithPrimaryTensor:act secondaryTensor:W2 name:nil]
                                        secondaryTensor:B2 name:nil];
    prenorm_ffn_nodes n = {
        .xhat = xhat, .norm = norm, .z = z, .cdf = cdf,
        .act = act, .inv = inv,
        .y = [g additionWithPrimaryTensor:X secondaryTensor:ff name:nil],
    };
    return n;
}

typedef struct {
    __unsafe_unretained MPSGraphTensor* dX;
    __unsafe_unretained MPSGraphTensor* dGamma;
    __unsafe_unretained MPSGraphTensor* dBeta;
    __unsafe_unretained MPSGraphTensor* dW1;
    __unsafe_unretained MPSGraphTensor* dB1;
    __unsafe_unretained MPSGraphTensor* dW2;
    __unsafe_unretained MPSGraphTensor* dB2;
} prenorm_ffn_backward_nodes;

static prenorm_ffn_backward_nodes build_prenorm_ffn_backward_nodes(
    MPSGraph* g, prenorm_ffn_nodes n, MPSGraphTensor* Gamma,
    MPSGraphTensor* W1, MPSGraphTensor* W2, MPSGraphTensor* dO,
    int dim, int hidden) {
    MPSGraphTensor* actT = [g transposeTensor:n.act dimension:0 withDimension:1 name:nil];
    MPSGraphTensor* dW2 = [g matrixMultiplicationWithPrimaryTensor:actT secondaryTensor:dO name:nil];
    MPSGraphTensor* dB2 = [g reshapeTensor:[g reductionSumWithTensor:dO axis:0 name:nil]
                                withShape:@[@(dim)] name:nil];
    MPSGraphTensor* W2T = [g transposeTensor:W2 dimension:0 withDimension:1 name:nil];
    MPSGraphTensor* dAct = [g matrixMultiplicationWithPrimaryTensor:dO secondaryTensor:W2T name:nil];
    MPSGraphTensor* negHalf = [g constantWithScalar:-0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor* invSqrt2Pi = [g constantWithScalar:0.39894228040143267794
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensor* pdf = [g multiplicationWithPrimaryTensor:
                             [g exponentWithTensor:
                                [g multiplicationWithPrimaryTensor:
                                   [g squareWithTensor:n.z name:nil] secondaryTensor:negHalf name:nil]
                                                  name:nil]
                                         secondaryTensor:invSqrt2Pi name:nil];
    MPSGraphTensor* geluGrad = [g additionWithPrimaryTensor:n.cdf secondaryTensor:
                                  [g multiplicationWithPrimaryTensor:n.z secondaryTensor:pdf name:nil]
                                                       name:nil];
    MPSGraphTensor* dZ = [g multiplicationWithPrimaryTensor:dAct secondaryTensor:geluGrad name:nil];
    MPSGraphTensor* normT = [g transposeTensor:n.norm dimension:0 withDimension:1 name:nil];
    MPSGraphTensor* dW1 = [g matrixMultiplicationWithPrimaryTensor:normT secondaryTensor:dZ name:nil];
    MPSGraphTensor* dB1 = [g reshapeTensor:[g reductionSumWithTensor:dZ axis:0 name:nil]
                                withShape:@[@(hidden)] name:nil];
    MPSGraphTensor* W1T = [g transposeTensor:W1 dimension:0 withDimension:1 name:nil];
    MPSGraphTensor* dNorm = [g matrixMultiplicationWithPrimaryTensor:dZ secondaryTensor:W1T name:nil];
    MPSGraphTensor* dGamma = [g reshapeTensor:
                                [g reductionSumWithTensor:
                                   [g multiplicationWithPrimaryTensor:dNorm secondaryTensor:n.xhat name:nil]
                                                         axis:0 name:nil]
                                           withShape:@[@(dim)] name:nil];
    MPSGraphTensor* dBeta = [g reshapeTensor:[g reductionSumWithTensor:dNorm axis:0 name:nil]
                                  withShape:@[@(dim)] name:nil];
    MPSGraphTensor* dXhat = [g multiplicationWithPrimaryTensor:dNorm secondaryTensor:Gamma name:nil];
    MPSGraphTensor* meanDXhat = [g meanOfTensor:dXhat axes:@[@1] name:nil];
    MPSGraphTensor* meanDXhatXhat = [g meanOfTensor:
                                      [g multiplicationWithPrimaryTensor:dXhat secondaryTensor:n.xhat name:nil]
                                                           axes:@[@1] name:nil];
    MPSGraphTensor* dXNorm = [g multiplicationWithPrimaryTensor:n.inv secondaryTensor:
                                [g subtractionWithPrimaryTensor:
                                   [g subtractionWithPrimaryTensor:dXhat secondaryTensor:meanDXhat name:nil]
                                               secondaryTensor:
                                   [g multiplicationWithPrimaryTensor:n.xhat secondaryTensor:meanDXhatXhat name:nil]
                                                          name:nil]
                                                           name:nil];
    prenorm_ffn_backward_nodes result = {
        .dX = [g additionWithPrimaryTensor:dO secondaryTensor:dXNorm name:nil],
        .dGamma = dGamma, .dBeta = dBeta, .dW1 = dW1, .dB1 = dB1,
        .dW2 = dW2, .dB2 = dB2,
    };
    return result;
}

static MPSGraph* gFFNFwdGraphs[FFN_CACHE_CAP] = {nil};
static MPSGraphTensor* gFFNFwdInputs[FFN_CACHE_CAP][8] = {{nil}};
static MPSGraphTensor* gFFNFwdOutputs[FFN_CACHE_CAP] = {nil};
static int gFFNFwdSigs[FFN_CACHE_CAP][3] = {{0}};
static int gFFNFwdValid[FFN_CACHE_CAP] = {0};
static int gFFNFwdNext = 0;

static MPSGraph* gFFNBwdGraphs[FFN_CACHE_CAP] = {nil};
static MPSGraphTensor* gFFNBwdInputs[FFN_CACHE_CAP][9] = {{nil}};
static MPSGraphTensor* gFFNBwdOutputs[FFN_CACHE_CAP][7] = {{nil}};
static int gFFNBwdSigs[FFN_CACHE_CAP][3] = {{0}};
static int gFFNBwdValid[FFN_CACHE_CAP] = {0};
static int gFFNBwdNext = 0;

static int ensure_prenorm_ffn_forward_graph(int rows, int dim, int hidden) {
    int sig[3] = {rows, dim, hidden};
    for (int i = 0; i < FFN_CACHE_CAP; i++)
        if (gFFNFwdValid[i] && memcmp(sig, gFFNFwdSigs[i], sizeof(sig)) == 0) return i;
    @autoreleasepool {
        MPSGraph* g = [MPSGraph new];
        MPSGraphTensor* X = [g placeholderWithShape:@[@(rows), @(dim)]
                                            dataType:MPSDataTypeFloat32 name:@"prenorm_ffn_x"];
        MPSGraphTensor* Gamma = [g placeholderWithShape:@[@(dim)]
                                                dataType:MPSDataTypeFloat32 name:@"prenorm_ffn_gamma"];
        MPSGraphTensor* Beta = [g placeholderWithShape:@[@(dim)]
                                               dataType:MPSDataTypeFloat32 name:@"prenorm_ffn_beta"];
        MPSGraphTensor* W1 = [g placeholderWithShape:@[@(dim), @(hidden)]
                                             dataType:MPSDataTypeFloat32 name:@"prenorm_ffn_w1"];
        MPSGraphTensor* B1 = [g placeholderWithShape:@[@(hidden)]
                                             dataType:MPSDataTypeFloat32 name:@"prenorm_ffn_b1"];
        MPSGraphTensor* W2 = [g placeholderWithShape:@[@(hidden), @(dim)]
                                             dataType:MPSDataTypeFloat32 name:@"prenorm_ffn_w2"];
        MPSGraphTensor* B2 = [g placeholderWithShape:@[@(dim)]
                                             dataType:MPSDataTypeFloat32 name:@"prenorm_ffn_b2"];
        MPSGraphTensor* Eps = [g placeholderWithShape:@[@1]
                                              dataType:MPSDataTypeFloat32 name:@"prenorm_ffn_eps"];
        prenorm_ffn_nodes n = build_prenorm_ffn_nodes(g, X, Gamma, Beta, W1, B1, W2, B2, Eps);
        if (!g || !n.y) return -20;
        int slot = gFFNFwdNext;
        gFFNFwdGraphs[slot] = g;
        gFFNFwdInputs[slot][0] = X; gFFNFwdInputs[slot][1] = Gamma;
        gFFNFwdInputs[slot][2] = Beta; gFFNFwdInputs[slot][3] = W1;
        gFFNFwdInputs[slot][4] = B1; gFFNFwdInputs[slot][5] = W2;
        gFFNFwdInputs[slot][6] = B2; gFFNFwdInputs[slot][7] = Eps;
        gFFNFwdOutputs[slot] = n.y;
        memcpy(gFFNFwdSigs[slot], sig, sizeof(sig));
        gFFNFwdValid[slot] = 1;
        gFFNFwdNext = (slot + 1) % FFN_CACHE_CAP;
        return slot;
    }
}

static int ensure_prenorm_ffn_backward_graph(int rows, int dim, int hidden) {
    int sig[3] = {rows, dim, hidden};
    for (int i = 0; i < FFN_CACHE_CAP; i++)
        if (gFFNBwdValid[i] && memcmp(sig, gFFNBwdSigs[i], sizeof(sig)) == 0) return i;
    @autoreleasepool {
        MPSGraph* g = [MPSGraph new];
        MPSGraphTensor* X = [g placeholderWithShape:@[@(rows), @(dim)]
                                            dataType:MPSDataTypeFloat32 name:@"prenorm_ffn_bwd_x"];
        MPSGraphTensor* Gamma = [g placeholderWithShape:@[@(dim)]
                                                dataType:MPSDataTypeFloat32 name:@"prenorm_ffn_bwd_gamma"];
        MPSGraphTensor* Beta = [g placeholderWithShape:@[@(dim)]
                                               dataType:MPSDataTypeFloat32 name:@"prenorm_ffn_bwd_beta"];
        MPSGraphTensor* W1 = [g placeholderWithShape:@[@(dim), @(hidden)]
                                             dataType:MPSDataTypeFloat32 name:@"prenorm_ffn_bwd_w1"];
        MPSGraphTensor* B1 = [g placeholderWithShape:@[@(hidden)]
                                             dataType:MPSDataTypeFloat32 name:@"prenorm_ffn_bwd_b1"];
        MPSGraphTensor* W2 = [g placeholderWithShape:@[@(hidden), @(dim)]
                                             dataType:MPSDataTypeFloat32 name:@"prenorm_ffn_bwd_w2"];
        MPSGraphTensor* B2 = [g placeholderWithShape:@[@(dim)]
                                             dataType:MPSDataTypeFloat32 name:@"prenorm_ffn_bwd_b2"];
        MPSGraphTensor* dO = [g placeholderWithShape:@[@(rows), @(dim)]
                                             dataType:MPSDataTypeFloat32 name:@"prenorm_ffn_bwd_do"];
        MPSGraphTensor* Eps = [g placeholderWithShape:@[@1]
                                              dataType:MPSDataTypeFloat32 name:@"prenorm_ffn_bwd_eps"];
        prenorm_ffn_nodes n = build_prenorm_ffn_nodes(g, X, Gamma, Beta, W1, B1, W2, B2, Eps);

        MPSGraphTensor* actT = [g transposeTensor:n.act dimension:0 withDimension:1 name:nil];
        MPSGraphTensor* dW2 = [g matrixMultiplicationWithPrimaryTensor:actT secondaryTensor:dO name:nil];
        MPSGraphTensor* dB2 = [g reshapeTensor:[g reductionSumWithTensor:dO axis:0 name:nil]
                                    withShape:@[@(dim)] name:nil];
        MPSGraphTensor* W2T = [g transposeTensor:W2 dimension:0 withDimension:1 name:nil];
        MPSGraphTensor* dAct = [g matrixMultiplicationWithPrimaryTensor:dO secondaryTensor:W2T name:nil];
        MPSGraphTensor* negHalf = [g constantWithScalar:-0.5 dataType:MPSDataTypeFloat32];
        MPSGraphTensor* invSqrt2Pi = [g constantWithScalar:0.39894228040143267794
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensor* pdf = [g multiplicationWithPrimaryTensor:
                                 [g exponentWithTensor:
                                    [g multiplicationWithPrimaryTensor:
                                       [g squareWithTensor:n.z name:nil] secondaryTensor:negHalf name:nil]
                                                      name:nil]
                                             secondaryTensor:invSqrt2Pi name:nil];
        MPSGraphTensor* geluGrad = [g additionWithPrimaryTensor:n.cdf secondaryTensor:
                                      [g multiplicationWithPrimaryTensor:n.z secondaryTensor:pdf name:nil]
                                                           name:nil];
        MPSGraphTensor* dZ = [g multiplicationWithPrimaryTensor:dAct secondaryTensor:geluGrad name:nil];
        MPSGraphTensor* normT = [g transposeTensor:n.norm dimension:0 withDimension:1 name:nil];
        MPSGraphTensor* dW1 = [g matrixMultiplicationWithPrimaryTensor:normT secondaryTensor:dZ name:nil];
        MPSGraphTensor* dB1 = [g reshapeTensor:[g reductionSumWithTensor:dZ axis:0 name:nil]
                                    withShape:@[@(hidden)] name:nil];
        MPSGraphTensor* W1T = [g transposeTensor:W1 dimension:0 withDimension:1 name:nil];
        MPSGraphTensor* dNorm = [g matrixMultiplicationWithPrimaryTensor:dZ secondaryTensor:W1T name:nil];
        MPSGraphTensor* dGamma = [g reshapeTensor:
                                    [g reductionSumWithTensor:
                                       [g multiplicationWithPrimaryTensor:dNorm secondaryTensor:n.xhat name:nil]
                                                             axis:0 name:nil]
                                               withShape:@[@(dim)] name:nil];
        MPSGraphTensor* dBeta = [g reshapeTensor:[g reductionSumWithTensor:dNorm axis:0 name:nil]
                                      withShape:@[@(dim)] name:nil];
        MPSGraphTensor* dXhat = [g multiplicationWithPrimaryTensor:dNorm secondaryTensor:Gamma name:nil];
        MPSGraphTensor* meanDXhat = [g meanOfTensor:dXhat axes:@[@1] name:nil];
        MPSGraphTensor* meanDXhatXhat = [g meanOfTensor:
                                          [g multiplicationWithPrimaryTensor:dXhat secondaryTensor:n.xhat name:nil]
                                                               axes:@[@1] name:nil];
        MPSGraphTensor* dXNorm = [g multiplicationWithPrimaryTensor:n.inv secondaryTensor:
                                    [g subtractionWithPrimaryTensor:
                                       [g subtractionWithPrimaryTensor:dXhat secondaryTensor:meanDXhat name:nil]
                                                   secondaryTensor:
                                       [g multiplicationWithPrimaryTensor:n.xhat secondaryTensor:meanDXhatXhat name:nil]
                                                              name:nil]
                                                               name:nil];
        MPSGraphTensor* dX = [g additionWithPrimaryTensor:dO secondaryTensor:dXNorm name:nil];
        if (!g || !dX || !dGamma || !dBeta || !dW1 || !dB1 || !dW2 || !dB2) return -20;

        int slot = gFFNBwdNext;
        gFFNBwdGraphs[slot] = g;
        gFFNBwdInputs[slot][0] = X; gFFNBwdInputs[slot][1] = Gamma;
        gFFNBwdInputs[slot][2] = Beta; gFFNBwdInputs[slot][3] = W1;
        gFFNBwdInputs[slot][4] = B1; gFFNBwdInputs[slot][5] = W2;
        gFFNBwdInputs[slot][6] = B2; gFFNBwdInputs[slot][7] = dO;
        gFFNBwdInputs[slot][8] = Eps;
        gFFNBwdOutputs[slot][0] = dX; gFFNBwdOutputs[slot][1] = dGamma;
        gFFNBwdOutputs[slot][2] = dBeta; gFFNBwdOutputs[slot][3] = dW1;
        gFFNBwdOutputs[slot][4] = dB1; gFFNBwdOutputs[slot][5] = dW2;
        gFFNBwdOutputs[slot][6] = dB2;
        memcpy(gFFNBwdSigs[slot], sig, sizeof(sig));
        gFFNBwdValid[slot] = 1;
        gFFNBwdNext = (slot + 1) % FFN_CACHE_CAP;
        return slot;
    }
}

int mtl_prenorm_ffn_f32(const float* X, const float* Gamma, const float* Beta,
                        const float* W1, const float* B1, const float* W2, const float* B2,
                        float* Y, int rows, int dim, int hidden, float eps) {
    if (ensure_init() != 0) return -1;
    OP_BEGIN;
    @autoreleasepool {
        int slot = ensure_prenorm_ffn_forward_graph(rows, dim, hidden);
        if (slot < 0) return slot;
        size_t xLen = (size_t)rows * dim * sizeof(float);
        size_t wLen = (size_t)dim * hidden * sizeof(float);
        size_t dLen = (size_t)dim * sizeof(float);
        size_t hLen = (size_t)hidden * sizeof(float);
        id<MTLBuffer> in[8] = {
            pool_in(X, xLen), pool_in(Gamma, dLen), pool_in(Beta, dLen),
            pool_in(W1, wLen), pool_in(B1, hLen), pool_in(W2, wLen),
            pool_in(B2, dLen), pool_in(&eps, sizeof(float)),
        };
        id<MTLBuffer> out = pool_buf(xLen);
        for (int i = 0; i < 8; i++) if (!in[i]) return -2;
        if (!out) return -2;
        NSArray<NSNumber*>* shapes[8] = {
            @[@(rows), @(dim)], @[@(dim)], @[@(dim)], @[@(dim), @(hidden)],
            @[@(hidden)], @[@(hidden), @(dim)], @[@(dim)], @[@1],
        };
        MPSGraphTensorData* data[8];
        for (int i = 0; i < 8; i++) {
            data[i] = [[MPSGraphTensorData alloc] initWithMTLBuffer:in[i]
                                                             shape:shapes[i]
                                                          dataType:MPSDataTypeFloat32];
            if (!data[i]) return -2;
        }
        MPSGraphTensorData* yd = [[MPSGraphTensorData alloc] initWithMTLBuffer:out
                                                                        shape:@[@(rows), @(dim)]
                                                                     dataType:MPSDataTypeFloat32];
        if (!yd) return -2;
        NSDictionary* feeds = @{
            gFFNFwdInputs[slot][0]:data[0], gFFNFwdInputs[slot][1]:data[1],
            gFFNFwdInputs[slot][2]:data[2], gFFNFwdInputs[slot][3]:data[3],
            gFFNFwdInputs[slot][4]:data[4], gFFNFwdInputs[slot][5]:data[5],
            gFFNFwdInputs[slot][6]:data[6], gFFNFwdInputs[slot][7]:data[7],
        };
        MPSCommandBuffer* cmd = [MPSCommandBuffer commandBufferFromCommandQueue:gQueue];
        if (!cmd) return -3;
        [gFFNFwdGraphs[slot] encodeToCommandBuffer:cmd feeds:feeds targetOperations:nil
                                  resultsDictionary:@{gFFNFwdOutputs[slot]:yd}
                                executionDescriptor:nil];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        memcpy(Y, out.contents, xLen);
        return 0;
    }
}

int mtl_prenorm_ffn_backward_f32(const float* X, const float* Gamma, const float* Beta,
                                 const float* W1, const float* B1, const float* W2, const float* B2,
                                 const float* dO, float* dX, float* dGamma, float* dBeta,
                                 float* dW1, float* dB1, float* dW2, float* dB2,
                                 int rows, int dim, int hidden, float eps) {
    if (ensure_init() != 0) return -1;
    OP_BEGIN;
    @autoreleasepool {
        int slot = ensure_prenorm_ffn_backward_graph(rows, dim, hidden);
        if (slot < 0) return slot;
        size_t xLen = (size_t)rows * dim * sizeof(float);
        size_t wLen = (size_t)dim * hidden * sizeof(float);
        size_t dLen = (size_t)dim * sizeof(float);
        size_t hLen = (size_t)hidden * sizeof(float);
        id<MTLBuffer> in[9] = {
            pool_in(X, xLen), pool_in(Gamma, dLen), pool_in(Beta, dLen),
            pool_in(W1, wLen), pool_in(B1, hLen), pool_in(W2, wLen),
            pool_in(B2, dLen), pool_in(dO, xLen), pool_in(&eps, sizeof(float)),
        };
        size_t lengths[7] = {xLen, dLen, dLen, wLen, hLen, wLen, dLen};
        id<MTLBuffer> out[7];
        for (int i = 0; i < 9; i++) if (!in[i]) return -2;
        for (int i = 0; i < 7; i++) {
            out[i] = pool_buf(lengths[i]);
            if (!out[i]) return -2;
        }
        NSArray<NSNumber*>* inputShapes[9] = {
            @[@(rows), @(dim)], @[@(dim)], @[@(dim)], @[@(dim), @(hidden)],
            @[@(hidden)], @[@(hidden), @(dim)], @[@(dim)], @[@(rows), @(dim)], @[@1],
        };
        NSArray<NSNumber*>* outputShapes[7] = {
            @[@(rows), @(dim)], @[@(dim)], @[@(dim)], @[@(dim), @(hidden)],
            @[@(hidden)], @[@(hidden), @(dim)], @[@(dim)],
        };
        MPSGraphTensorData* inputData[9];
        MPSGraphTensorData* outputData[7];
        for (int i = 0; i < 9; i++) {
            inputData[i] = [[MPSGraphTensorData alloc] initWithMTLBuffer:in[i]
                                                                  shape:inputShapes[i]
                                                               dataType:MPSDataTypeFloat32];
            if (!inputData[i]) return -2;
        }
        for (int i = 0; i < 7; i++) {
            outputData[i] = [[MPSGraphTensorData alloc] initWithMTLBuffer:out[i]
                                                                   shape:outputShapes[i]
                                                                dataType:MPSDataTypeFloat32];
            if (!outputData[i]) return -2;
        }
        NSDictionary* feeds = @{
            gFFNBwdInputs[slot][0]:inputData[0], gFFNBwdInputs[slot][1]:inputData[1],
            gFFNBwdInputs[slot][2]:inputData[2], gFFNBwdInputs[slot][3]:inputData[3],
            gFFNBwdInputs[slot][4]:inputData[4], gFFNBwdInputs[slot][5]:inputData[5],
            gFFNBwdInputs[slot][6]:inputData[6], gFFNBwdInputs[slot][7]:inputData[7],
            gFFNBwdInputs[slot][8]:inputData[8],
        };
        NSDictionary* results = @{
            gFFNBwdOutputs[slot][0]:outputData[0], gFFNBwdOutputs[slot][1]:outputData[1],
            gFFNBwdOutputs[slot][2]:outputData[2], gFFNBwdOutputs[slot][3]:outputData[3],
            gFFNBwdOutputs[slot][4]:outputData[4], gFFNBwdOutputs[slot][5]:outputData[5],
            gFFNBwdOutputs[slot][6]:outputData[6],
        };
        MPSCommandBuffer* cmd = [MPSCommandBuffer commandBufferFromCommandQueue:gQueue];
        if (!cmd) return -3;
        [gFFNBwdGraphs[slot] encodeToCommandBuffer:cmd feeds:feeds targetOperations:nil
                                   resultsDictionary:results executionDescriptor:nil];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        float* hostOut[7] = {dX, dGamma, dBeta, dW1, dB1, dW2, dB2};
        for (int i = 0; i < 7; i++) memcpy(hostOut[i], out[i].contents, lengths[i]);
        return 0;
    }
}

// ---- Cached pre-norm batched-attention training graphs ---------------------
#define PRENORM_ATTN_CACHE_CAP 16

typedef struct {
    __unsafe_unretained MPSGraphTensor* xhat;
    __unsafe_unretained MPSGraphTensor* norm;
    __unsafe_unretained MPSGraphTensor* q4;
    __unsafe_unretained MPSGraphTensor* qsc;
    __unsafe_unretained MPSGraphTensor* k4;
    __unsafe_unretained MPSGraphTensor* v4;
    __unsafe_unretained MPSGraphTensor* p;
    __unsafe_unretained MPSGraphTensor* attn2;
    __unsafe_unretained MPSGraphTensor* inv;
    __unsafe_unretained MPSGraphTensor* y;
} prenorm_attention_nodes;

static MPSGraphTensor* vit_class_rows(
    MPSGraph* g, MPSGraphTensor* input, int batch, int seq, int dim) {
    MPSGraphTensor* grouped = [g reshapeTensor:input withShape:@[@(batch), @(seq), @(dim)] name:nil];
    MPSGraphTensor* first = [g sliceTensor:grouped dimension:1 start:0 length:1 name:nil];
    return [g reshapeTensor:first withShape:@[@(batch), @(dim)] name:nil];
}

static prenorm_attention_nodes build_prenorm_attention_nodes_mode(
    MPSGraph* g, MPSGraphTensor* X, MPSGraphTensor* Gamma, MPSGraphTensor* Beta,
    MPSGraphTensor* Wq, MPSGraphTensor* Wk, MPSGraphTensor* Wv, MPSGraphTensor* Wo,
    MPSGraphTensor* Eps, int rows, int dim, int batch, int seq, int heads,
    MPSGraphTensor* scoreBias, bool packedQKV, bool classOnly) {
    int dk = dim / heads;
    MPSGraphTensor* mean = [g meanOfTensor:X axes:@[@1] name:nil];
    MPSGraphTensor* centered = [g subtractionWithPrimaryTensor:X secondaryTensor:mean name:nil];
    MPSGraphTensor* variance = [g meanOfTensor:[g squareWithTensor:centered name:nil]
                                         axes:@[@1] name:nil];
    MPSGraphTensor* one = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor* inv = [g divisionWithPrimaryTensor:one secondaryTensor:
                             [g squareRootWithTensor:
                                [g additionWithPrimaryTensor:variance secondaryTensor:Eps name:nil]
                                                  name:nil]
                                                name:nil];
    MPSGraphTensor* xhat = [g multiplicationWithPrimaryTensor:centered secondaryTensor:inv name:nil];
    MPSGraphTensor* norm = [g additionWithPrimaryTensor:
                              [g multiplicationWithPrimaryTensor:xhat secondaryTensor:Gamma name:nil]
                                          secondaryTensor:Beta name:nil];
    MPSGraphTensor* residual = classOnly ? vit_class_rows(g, X, batch, seq, dim) : X;
    MPSGraphTensor* q2, *k2, *v2;
    if (packedQKV) {
        MPSGraphTensor* qkv = [g matrixMultiplicationWithPrimaryTensor:norm secondaryTensor:Wq name:nil];
        q2 = [g sliceTensor:qkv dimension:1 start:0 length:dim name:nil];
        if (classOnly) q2 = vit_class_rows(g, q2, batch, seq, dim);
        k2 = [g sliceTensor:qkv dimension:1 start:dim length:dim name:nil];
        v2 = [g sliceTensor:qkv dimension:1 start:2*dim length:dim name:nil];
    } else {
        MPSGraphTensor* queryInput = classOnly ? vit_class_rows(g, norm, batch, seq, dim) : norm;
        q2 = [g matrixMultiplicationWithPrimaryTensor:queryInput secondaryTensor:Wq name:nil];
        k2 = [g matrixMultiplicationWithPrimaryTensor:norm secondaryTensor:Wk name:nil];
        v2 = [g matrixMultiplicationWithPrimaryTensor:norm secondaryTensor:Wv name:nil];
    }
    NSArray<NSNumber*>* packedShape = @[@(batch), @(seq), @(heads), @(dk)];
    NSArray<NSNumber*>* queryShape = classOnly ? @[@(batch), @1, @(heads), @(dk)] : packedShape;
    MPSGraphTensor* qr = [g reshapeTensor:q2 withShape:queryShape name:nil];
    MPSGraphTensor* kr = [g reshapeTensor:k2 withShape:packedShape name:nil];
    MPSGraphTensor* vr = [g reshapeTensor:v2 withShape:packedShape name:nil];
    MPSGraphTensor* q4 = [g transposeTensor:qr permutation:@[@0,@2,@1,@3] name:nil];
    MPSGraphTensor* k4 = [g transposeTensor:kr permutation:@[@0,@2,@1,@3] name:nil];
    MPSGraphTensor* v4 = [g transposeTensor:vr permutation:@[@0,@2,@1,@3] name:nil];
    MPSGraphTensor* scale = [g constantWithScalar:1.0 / sqrt((double)dk)
                                         dataType:MPSDataTypeFloat32];
    MPSGraphTensor* qsc = [g multiplicationWithPrimaryTensor:q4 secondaryTensor:scale name:nil];
    MPSGraphTensor* kt = [g transposeTensor:k4 dimension:2 withDimension:3 name:nil];
    MPSGraphTensor* scores = [g matrixMultiplicationWithPrimaryTensor:qsc secondaryTensor:kt name:nil];
    if (scoreBias)
        scores = [g additionWithPrimaryTensor:scores secondaryTensor:scoreBias name:nil];
    MPSGraphTensor* p = [g softMaxWithTensor:scores axis:3 name:nil];
    MPSGraphTensor* attn4 = nil;
#if defined(__arm64__) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    // These longer GPT shapes benefit on M2 Pro. The backward pass still consumes p.
    if (scoreBias && batch == 1 && seq >= 512 && seq <= 1024 && dk == 64 &&
        (heads == 2 || heads == 4 || heads == 8)) {
        if (@available(macOS 15.0, *)) {
            attn4 = [g scaledDotProductAttentionWithQueryTensor:qsc keyTensor:k4 valueTensor:v4
                                                     maskTensor:scoreBias scale:1.0f name:nil];
        }
    }
#endif
    if (!attn4)
        attn4 = [g matrixMultiplicationWithPrimaryTensor:p secondaryTensor:v4 name:nil];
    MPSGraphTensor* attnPacked = [g transposeTensor:attn4 permutation:@[@0,@2,@1,@3] name:nil];
    MPSGraphTensor* attn2 = [g reshapeTensor:attnPacked withShape:@[@(classOnly ? batch : rows), @(dim)] name:nil];
    MPSGraphTensor* projected = [g matrixMultiplicationWithPrimaryTensor:attn2 secondaryTensor:Wo name:nil];
    prenorm_attention_nodes n = {
        .xhat = xhat, .norm = norm, .q4 = q4, .qsc = qsc, .k4 = k4,
        .v4 = v4, .p = p, .attn2 = attn2, .inv = inv,
        .y = [g additionWithPrimaryTensor:residual secondaryTensor:projected name:nil],
    };
    return n;
}

static prenorm_attention_nodes build_prenorm_attention_nodes(
    MPSGraph* g, MPSGraphTensor* X, MPSGraphTensor* Gamma, MPSGraphTensor* Beta,
    MPSGraphTensor* Wq, MPSGraphTensor* Wk, MPSGraphTensor* Wv, MPSGraphTensor* Wo,
    MPSGraphTensor* Eps, int rows, int dim, int batch, int seq, int heads,
    MPSGraphTensor* scoreBias) {
    return build_prenorm_attention_nodes_mode(g, X, Gamma, Beta, Wq, Wk, Wv, Wo,
                                             Eps, rows, dim, batch, seq, heads, scoreBias, false, false);
}

typedef struct {
    __unsafe_unretained MPSGraphTensor* dX;
    __unsafe_unretained MPSGraphTensor* dGamma;
    __unsafe_unretained MPSGraphTensor* dBeta;
    __unsafe_unretained MPSGraphTensor* dWq;
    __unsafe_unretained MPSGraphTensor* dWk;
    __unsafe_unretained MPSGraphTensor* dWv;
    __unsafe_unretained MPSGraphTensor* dWo;
} prenorm_attention_backward_nodes;

static prenorm_attention_backward_nodes build_prenorm_attention_backward_nodes(
    MPSGraph* g, prenorm_attention_nodes n, MPSGraphTensor* Gamma,
    MPSGraphTensor* Wq, MPSGraphTensor* Wk, MPSGraphTensor* Wv, MPSGraphTensor* Wo,
    MPSGraphTensor* dO, int rows, int dim, int batch, int seq, int heads) {
    int dk = dim / heads;
    MPSGraphTensor* attnT = [g transposeTensor:n.attn2 dimension:0 withDimension:1 name:nil];
    MPSGraphTensor* dWo = [g matrixMultiplicationWithPrimaryTensor:attnT secondaryTensor:dO name:nil];
    MPSGraphTensor* woT = [g transposeTensor:Wo dimension:0 withDimension:1 name:nil];
    MPSGraphTensor* dAttn2 = [g matrixMultiplicationWithPrimaryTensor:dO secondaryTensor:woT name:nil];
    MPSGraphTensor* dAttnR = [g reshapeTensor:dAttn2
                                     withShape:@[@(batch), @(seq), @(heads), @(dk)] name:nil];
    MPSGraphTensor* dAttn4 = [g transposeTensor:dAttnR permutation:@[@0,@2,@1,@3] name:nil];
    MPSGraphTensor* pt = [g transposeTensor:n.p dimension:2 withDimension:3 name:nil];
    MPSGraphTensor* vT = [g transposeTensor:n.v4 dimension:2 withDimension:3 name:nil];
    MPSGraphTensor* dV4 = [g matrixMultiplicationWithPrimaryTensor:pt secondaryTensor:dAttn4 name:nil];
    MPSGraphTensor* dP = [g matrixMultiplicationWithPrimaryTensor:dAttn4 secondaryTensor:vT name:nil];
    MPSGraphTensor* pdP = [g multiplicationWithPrimaryTensor:n.p secondaryTensor:dP name:nil];
    MPSGraphTensor* delta3 = [g reductionSumWithTensor:pdP axis:3 name:nil];
    MPSGraphTensor* delta4 = [g reshapeTensor:delta3
                                    withShape:@[@(batch), @(heads), @(seq), @1] name:nil];
    MPSGraphTensor* dS = [g multiplicationWithPrimaryTensor:n.p secondaryTensor:
                            [g subtractionWithPrimaryTensor:dP secondaryTensor:delta4 name:nil]
                                                 name:nil];
    MPSGraphTensor* dQsc = [g matrixMultiplicationWithPrimaryTensor:dS secondaryTensor:n.k4 name:nil];
    MPSGraphTensor* scale = [g constantWithScalar:1.0 / sqrt((double)dk)
                                         dataType:MPSDataTypeFloat32];
    MPSGraphTensor* dQ4 = [g multiplicationWithPrimaryTensor:dQsc secondaryTensor:scale name:nil];
    MPSGraphTensor* dSt = [g transposeTensor:dS dimension:2 withDimension:3 name:nil];
    MPSGraphTensor* dK4 = [g matrixMultiplicationWithPrimaryTensor:dSt secondaryTensor:n.qsc name:nil];
    NSArray<NSNumber*>* matrixShape = @[@(rows), @(dim)];
    MPSGraphTensor* dQ2 = [g reshapeTensor:
                             [g transposeTensor:dQ4 permutation:@[@0,@2,@1,@3] name:nil]
                                       withShape:matrixShape name:nil];
    MPSGraphTensor* dK2 = [g reshapeTensor:
                             [g transposeTensor:dK4 permutation:@[@0,@2,@1,@3] name:nil]
                                       withShape:matrixShape name:nil];
    MPSGraphTensor* dV2 = [g reshapeTensor:
                             [g transposeTensor:dV4 permutation:@[@0,@2,@1,@3] name:nil]
                                       withShape:matrixShape name:nil];
    MPSGraphTensor* normT = [g transposeTensor:n.norm dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *dWq, *dWk = nil, *dWv = nil;
    if (Wk == nil && Wv == nil) {
        // Wq and its gradient use the packed layout throughout an AdamW session.
        MPSGraphTensor* gradients = [g concatTensors:@[dQ2, dK2, dV2] dimension:1 name:nil];
        dWq = [g matrixMultiplicationWithPrimaryTensor:normT secondaryTensor:gradients name:nil];
        // Preserve the three dot products and their addition order for dNorm.
        Wk = [g sliceTensor:Wq dimension:1 start:dim length:dim name:nil];
        Wv = [g sliceTensor:Wq dimension:1 start:2*dim length:dim name:nil];
        Wq = [g sliceTensor:Wq dimension:1 start:0 length:dim name:nil];
    } else {
        dWq = [g matrixMultiplicationWithPrimaryTensor:normT secondaryTensor:dQ2 name:nil];
        dWk = [g matrixMultiplicationWithPrimaryTensor:normT secondaryTensor:dK2 name:nil];
        dWv = [g matrixMultiplicationWithPrimaryTensor:normT secondaryTensor:dV2 name:nil];
    }
    MPSGraphTensor* wqT = [g transposeTensor:Wq dimension:0 withDimension:1 name:nil];
    MPSGraphTensor* wkT = [g transposeTensor:Wk dimension:0 withDimension:1 name:nil];
    MPSGraphTensor* wvT = [g transposeTensor:Wv dimension:0 withDimension:1 name:nil];
    MPSGraphTensor* dNorm = [g additionWithPrimaryTensor:
                               [g additionWithPrimaryTensor:
                                  [g matrixMultiplicationWithPrimaryTensor:dQ2 secondaryTensor:wqT name:nil]
                                              secondaryTensor:
                                  [g matrixMultiplicationWithPrimaryTensor:dK2 secondaryTensor:wkT name:nil]
                                                         name:nil]
                                           secondaryTensor:
                               [g matrixMultiplicationWithPrimaryTensor:dV2 secondaryTensor:wvT name:nil]
                                                      name:nil];
    MPSGraphTensor* dGamma = [g reshapeTensor:
                                [g reductionSumWithTensor:
                                   [g multiplicationWithPrimaryTensor:dNorm secondaryTensor:n.xhat name:nil]
                                                         axis:0 name:nil]
                                           withShape:@[@(dim)] name:nil];
    MPSGraphTensor* dBeta = [g reshapeTensor:[g reductionSumWithTensor:dNorm axis:0 name:nil]
                                  withShape:@[@(dim)] name:nil];
    MPSGraphTensor* dXhat = [g multiplicationWithPrimaryTensor:dNorm secondaryTensor:Gamma name:nil];
    MPSGraphTensor* meanDXhat = [g meanOfTensor:dXhat axes:@[@1] name:nil];
    MPSGraphTensor* meanDXhatXhat = [g meanOfTensor:
                                      [g multiplicationWithPrimaryTensor:dXhat secondaryTensor:n.xhat name:nil]
                                                           axes:@[@1] name:nil];
    MPSGraphTensor* dXNorm = [g multiplicationWithPrimaryTensor:n.inv secondaryTensor:
                                [g subtractionWithPrimaryTensor:
                                   [g subtractionWithPrimaryTensor:dXhat secondaryTensor:meanDXhat name:nil]
                                               secondaryTensor:
                                   [g multiplicationWithPrimaryTensor:n.xhat secondaryTensor:meanDXhatXhat name:nil]
                                                          name:nil]
                                                           name:nil];
    prenorm_attention_backward_nodes result = {
        .dX = [g additionWithPrimaryTensor:dO secondaryTensor:dXNorm name:nil],
        .dGamma = dGamma, .dBeta = dBeta,
        .dWq = dWq, .dWk = dWk, .dWv = dWv, .dWo = dWo,
    };
    return result;
}

static MPSGraph* gPreAttnFwdGraphs[PRENORM_ATTN_CACHE_CAP] = {nil};
static MPSGraphTensor* gPreAttnFwdInputs[PRENORM_ATTN_CACHE_CAP][8] = {{nil}};
static MPSGraphTensor* gPreAttnFwdOutputs[PRENORM_ATTN_CACHE_CAP] = {nil};
static int gPreAttnFwdSigs[PRENORM_ATTN_CACHE_CAP][4] = {{0}};
static int gPreAttnFwdValid[PRENORM_ATTN_CACHE_CAP] = {0};
static int gPreAttnFwdNext = 0;

static MPSGraph* gPreAttnBwdGraphs[PRENORM_ATTN_CACHE_CAP] = {nil};
static MPSGraphTensor* gPreAttnBwdInputs[PRENORM_ATTN_CACHE_CAP][9] = {{nil}};
static MPSGraphTensor* gPreAttnBwdOutputs[PRENORM_ATTN_CACHE_CAP][7] = {{nil}};
static int gPreAttnBwdSigs[PRENORM_ATTN_CACHE_CAP][4] = {{0}};
static int gPreAttnBwdValid[PRENORM_ATTN_CACHE_CAP] = {0};
static int gPreAttnBwdNext = 0;

static int ensure_prenorm_attention_forward_graph(int rows, int dim, int batch, int seq, int heads) {
    int sig[4] = {batch, seq, dim, heads};
    for (int i = 0; i < PRENORM_ATTN_CACHE_CAP; i++)
        if (gPreAttnFwdValid[i] && memcmp(sig, gPreAttnFwdSigs[i], sizeof(sig)) == 0) return i;
    @autoreleasepool {
        MPSGraph* g = [MPSGraph new];
        MPSGraphTensor* X = [g placeholderWithShape:@[@(rows), @(dim)] dataType:MPSDataTypeFloat32 name:@"pre_attn_x"];
        MPSGraphTensor* Gamma = [g placeholderWithShape:@[@(dim)] dataType:MPSDataTypeFloat32 name:@"pre_attn_gamma"];
        MPSGraphTensor* Beta = [g placeholderWithShape:@[@(dim)] dataType:MPSDataTypeFloat32 name:@"pre_attn_beta"];
        MPSGraphTensor* Wq = [g placeholderWithShape:@[@(dim), @(dim)] dataType:MPSDataTypeFloat32 name:@"pre_attn_wq"];
        MPSGraphTensor* Wk = [g placeholderWithShape:@[@(dim), @(dim)] dataType:MPSDataTypeFloat32 name:@"pre_attn_wk"];
        MPSGraphTensor* Wv = [g placeholderWithShape:@[@(dim), @(dim)] dataType:MPSDataTypeFloat32 name:@"pre_attn_wv"];
        MPSGraphTensor* Wo = [g placeholderWithShape:@[@(dim), @(dim)] dataType:MPSDataTypeFloat32 name:@"pre_attn_wo"];
        MPSGraphTensor* Eps = [g placeholderWithShape:@[@1] dataType:MPSDataTypeFloat32 name:@"pre_attn_eps"];
        prenorm_attention_nodes n = build_prenorm_attention_nodes(g, X, Gamma, Beta, Wq, Wk, Wv, Wo,
                                                                   Eps, rows, dim, batch, seq, heads, nil);
        if (!g || !n.y) return -20;
        int slot = gPreAttnFwdNext;
        gPreAttnFwdGraphs[slot] = g;
        MPSGraphTensor* inputs[8] = {X, Gamma, Beta, Wq, Wk, Wv, Wo, Eps};
        for (int i = 0; i < 8; i++) gPreAttnFwdInputs[slot][i] = inputs[i];
        gPreAttnFwdOutputs[slot] = n.y;
        memcpy(gPreAttnFwdSigs[slot], sig, sizeof(sig));
        gPreAttnFwdValid[slot] = 1;
        gPreAttnFwdNext = (slot + 1) % PRENORM_ATTN_CACHE_CAP;
        return slot;
    }
}

static int ensure_prenorm_attention_backward_graph(int rows, int dim, int batch, int seq, int heads) {
    int sig[4] = {batch, seq, dim, heads};
    for (int i = 0; i < PRENORM_ATTN_CACHE_CAP; i++)
        if (gPreAttnBwdValid[i] && memcmp(sig, gPreAttnBwdSigs[i], sizeof(sig)) == 0) return i;
    @autoreleasepool {
        int dk = dim / heads;
        MPSGraph* g = [MPSGraph new];
        MPSGraphTensor* X = [g placeholderWithShape:@[@(rows), @(dim)] dataType:MPSDataTypeFloat32 name:@"pre_attn_bwd_x"];
        MPSGraphTensor* Gamma = [g placeholderWithShape:@[@(dim)] dataType:MPSDataTypeFloat32 name:@"pre_attn_bwd_gamma"];
        MPSGraphTensor* Beta = [g placeholderWithShape:@[@(dim)] dataType:MPSDataTypeFloat32 name:@"pre_attn_bwd_beta"];
        MPSGraphTensor* Wq = [g placeholderWithShape:@[@(dim), @(dim)] dataType:MPSDataTypeFloat32 name:@"pre_attn_bwd_wq"];
        MPSGraphTensor* Wk = [g placeholderWithShape:@[@(dim), @(dim)] dataType:MPSDataTypeFloat32 name:@"pre_attn_bwd_wk"];
        MPSGraphTensor* Wv = [g placeholderWithShape:@[@(dim), @(dim)] dataType:MPSDataTypeFloat32 name:@"pre_attn_bwd_wv"];
        MPSGraphTensor* Wo = [g placeholderWithShape:@[@(dim), @(dim)] dataType:MPSDataTypeFloat32 name:@"pre_attn_bwd_wo"];
        MPSGraphTensor* dO = [g placeholderWithShape:@[@(rows), @(dim)] dataType:MPSDataTypeFloat32 name:@"pre_attn_bwd_do"];
        MPSGraphTensor* Eps = [g placeholderWithShape:@[@1] dataType:MPSDataTypeFloat32 name:@"pre_attn_bwd_eps"];
        prenorm_attention_nodes n = build_prenorm_attention_nodes(g, X, Gamma, Beta, Wq, Wk, Wv, Wo,
                                                                   Eps, rows, dim, batch, seq, heads, nil);

        MPSGraphTensor* attnT = [g transposeTensor:n.attn2 dimension:0 withDimension:1 name:nil];
        MPSGraphTensor* dWo = [g matrixMultiplicationWithPrimaryTensor:attnT secondaryTensor:dO name:nil];
        MPSGraphTensor* woT = [g transposeTensor:Wo dimension:0 withDimension:1 name:nil];
        MPSGraphTensor* dAttn2 = [g matrixMultiplicationWithPrimaryTensor:dO secondaryTensor:woT name:nil];
        MPSGraphTensor* dAttnR = [g reshapeTensor:dAttn2
                                         withShape:@[@(batch), @(seq), @(heads), @(dk)] name:nil];
        MPSGraphTensor* dAttn4 = [g transposeTensor:dAttnR permutation:@[@0,@2,@1,@3] name:nil];
        MPSGraphTensor* pt = [g transposeTensor:n.p dimension:2 withDimension:3 name:nil];
        MPSGraphTensor* vT = [g transposeTensor:n.v4 dimension:2 withDimension:3 name:nil];
        MPSGraphTensor* dV4 = [g matrixMultiplicationWithPrimaryTensor:pt secondaryTensor:dAttn4 name:nil];
        MPSGraphTensor* dP = [g matrixMultiplicationWithPrimaryTensor:dAttn4 secondaryTensor:vT name:nil];
        MPSGraphTensor* pdP = [g multiplicationWithPrimaryTensor:n.p secondaryTensor:dP name:nil];
        MPSGraphTensor* delta3 = [g reductionSumWithTensor:pdP axis:3 name:nil];
        MPSGraphTensor* delta4 = [g reshapeTensor:delta3
                                        withShape:@[@(batch), @(heads), @(seq), @1] name:nil];
        MPSGraphTensor* dS = [g multiplicationWithPrimaryTensor:n.p secondaryTensor:
                                [g subtractionWithPrimaryTensor:dP secondaryTensor:delta4 name:nil]
                                                     name:nil];
        MPSGraphTensor* dQsc = [g matrixMultiplicationWithPrimaryTensor:dS secondaryTensor:n.k4 name:nil];
        MPSGraphTensor* scale = [g constantWithScalar:1.0 / sqrt((double)dk)
                                             dataType:MPSDataTypeFloat32];
        MPSGraphTensor* dQ4 = [g multiplicationWithPrimaryTensor:dQsc secondaryTensor:scale name:nil];
        MPSGraphTensor* dSt = [g transposeTensor:dS dimension:2 withDimension:3 name:nil];
        MPSGraphTensor* dK4 = [g matrixMultiplicationWithPrimaryTensor:dSt secondaryTensor:n.qsc name:nil];
        NSArray<NSNumber*>* matrixShape = @[@(rows), @(dim)];
        MPSGraphTensor* dQ2 = [g reshapeTensor:
                                 [g transposeTensor:dQ4 permutation:@[@0,@2,@1,@3] name:nil]
                                           withShape:matrixShape name:nil];
        MPSGraphTensor* dK2 = [g reshapeTensor:
                                 [g transposeTensor:dK4 permutation:@[@0,@2,@1,@3] name:nil]
                                           withShape:matrixShape name:nil];
        MPSGraphTensor* dV2 = [g reshapeTensor:
                                 [g transposeTensor:dV4 permutation:@[@0,@2,@1,@3] name:nil]
                                           withShape:matrixShape name:nil];
        MPSGraphTensor* normT = [g transposeTensor:n.norm dimension:0 withDimension:1 name:nil];
        MPSGraphTensor* dWq = [g matrixMultiplicationWithPrimaryTensor:normT secondaryTensor:dQ2 name:nil];
        MPSGraphTensor* dWk = [g matrixMultiplicationWithPrimaryTensor:normT secondaryTensor:dK2 name:nil];
        MPSGraphTensor* dWv = [g matrixMultiplicationWithPrimaryTensor:normT secondaryTensor:dV2 name:nil];
        MPSGraphTensor* wqT = [g transposeTensor:Wq dimension:0 withDimension:1 name:nil];
        MPSGraphTensor* wkT = [g transposeTensor:Wk dimension:0 withDimension:1 name:nil];
        MPSGraphTensor* wvT = [g transposeTensor:Wv dimension:0 withDimension:1 name:nil];
        MPSGraphTensor* dNorm = [g additionWithPrimaryTensor:
                                   [g additionWithPrimaryTensor:
                                      [g matrixMultiplicationWithPrimaryTensor:dQ2 secondaryTensor:wqT name:nil]
                                                  secondaryTensor:
                                      [g matrixMultiplicationWithPrimaryTensor:dK2 secondaryTensor:wkT name:nil]
                                                             name:nil]
                                               secondaryTensor:
                                   [g matrixMultiplicationWithPrimaryTensor:dV2 secondaryTensor:wvT name:nil]
                                                          name:nil];
        MPSGraphTensor* dGamma = [g reshapeTensor:
                                    [g reductionSumWithTensor:
                                       [g multiplicationWithPrimaryTensor:dNorm secondaryTensor:n.xhat name:nil]
                                                             axis:0 name:nil]
                                               withShape:@[@(dim)] name:nil];
        MPSGraphTensor* dBeta = [g reshapeTensor:[g reductionSumWithTensor:dNorm axis:0 name:nil]
                                      withShape:@[@(dim)] name:nil];
        MPSGraphTensor* dXhat = [g multiplicationWithPrimaryTensor:dNorm secondaryTensor:Gamma name:nil];
        MPSGraphTensor* meanDXhat = [g meanOfTensor:dXhat axes:@[@1] name:nil];
        MPSGraphTensor* meanDXhatXhat = [g meanOfTensor:
                                          [g multiplicationWithPrimaryTensor:dXhat secondaryTensor:n.xhat name:nil]
                                                               axes:@[@1] name:nil];
        MPSGraphTensor* dXNorm = [g multiplicationWithPrimaryTensor:n.inv secondaryTensor:
                                    [g subtractionWithPrimaryTensor:
                                       [g subtractionWithPrimaryTensor:dXhat secondaryTensor:meanDXhat name:nil]
                                                   secondaryTensor:
                                       [g multiplicationWithPrimaryTensor:n.xhat secondaryTensor:meanDXhatXhat name:nil]
                                                              name:nil]
                                                               name:nil];
        MPSGraphTensor* dX = [g additionWithPrimaryTensor:dO secondaryTensor:dXNorm name:nil];
        if (!g || !dX || !dGamma || !dBeta || !dWq || !dWk || !dWv || !dWo) return -20;
        int slot = gPreAttnBwdNext;
        gPreAttnBwdGraphs[slot] = g;
        MPSGraphTensor* inputs[9] = {X, Gamma, Beta, Wq, Wk, Wv, Wo, dO, Eps};
        MPSGraphTensor* outputs[7] = {dX, dGamma, dBeta, dWq, dWk, dWv, dWo};
        for (int i = 0; i < 9; i++) gPreAttnBwdInputs[slot][i] = inputs[i];
        for (int i = 0; i < 7; i++) gPreAttnBwdOutputs[slot][i] = outputs[i];
        memcpy(gPreAttnBwdSigs[slot], sig, sizeof(sig));
        gPreAttnBwdValid[slot] = 1;
        gPreAttnBwdNext = (slot + 1) % PRENORM_ATTN_CACHE_CAP;
        return slot;
    }
}

int mtl_prenorm_attention_f32(const float* X, const float* Gamma, const float* Beta,
                              const float* Wq, const float* Wk, const float* Wv, const float* Wo,
                              float* Y, int rows, int dim, int batch, int seq, int heads, float eps) {
    if (ensure_init() != 0) return -1;
    if (rows != batch * seq || heads <= 0 || dim % heads != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        int slot = ensure_prenorm_attention_forward_graph(rows, dim, batch, seq, heads);
        if (slot < 0) return slot;
        size_t xLen = (size_t)rows * dim * sizeof(float);
        size_t dLen = (size_t)dim * sizeof(float);
        size_t wLen = (size_t)dim * dim * sizeof(float);
        const float* hostIn[8] = {X, Gamma, Beta, Wq, Wk, Wv, Wo, &eps};
        size_t lengths[8] = {xLen, dLen, dLen, wLen, wLen, wLen, wLen, sizeof(float)};
        id<MTLBuffer> in[8];
        for (int i = 0; i < 8; i++) {
            in[i] = pool_in(hostIn[i], lengths[i]);
            if (!in[i]) return -2;
        }
        id<MTLBuffer> out = pool_buf(xLen);
        if (!out) return -2;
        NSArray<NSNumber*>* shapes[8] = {
            @[@(rows), @(dim)], @[@(dim)], @[@(dim)],
            @[@(dim), @(dim)], @[@(dim), @(dim)], @[@(dim), @(dim)], @[@(dim), @(dim)], @[@1],
        };
        MPSGraphTensorData* data[8];
        for (int i = 0; i < 8; i++) {
            data[i] = [[MPSGraphTensorData alloc] initWithMTLBuffer:in[i] shape:shapes[i]
                                                          dataType:MPSDataTypeFloat32];
            if (!data[i]) return -2;
        }
        MPSGraphTensorData* yd = [[MPSGraphTensorData alloc] initWithMTLBuffer:out
                                                                        shape:@[@(rows), @(dim)]
                                                                     dataType:MPSDataTypeFloat32];
        if (!yd) return -2;
        NSMutableDictionary* feeds = [NSMutableDictionary dictionaryWithCapacity:8];
        for (int i = 0; i < 8; i++) feeds[gPreAttnFwdInputs[slot][i]] = data[i];
        MPSCommandBuffer* cmd = [MPSCommandBuffer commandBufferFromCommandQueue:gQueue];
        if (!cmd) return -3;
        [gPreAttnFwdGraphs[slot] encodeToCommandBuffer:cmd feeds:feeds targetOperations:nil
                                    resultsDictionary:@{gPreAttnFwdOutputs[slot]:yd}
                                  executionDescriptor:nil];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        memcpy(Y, out.contents, xLen);
        return 0;
    }
}

int mtl_prenorm_attention_backward_f32(
    const float* X, const float* Gamma, const float* Beta,
    const float* Wq, const float* Wk, const float* Wv, const float* Wo, const float* dO,
    float* dX, float* dGamma, float* dBeta, float* dWq, float* dWk, float* dWv, float* dWo,
    int rows, int dim, int batch, int seq, int heads, float eps) {
    if (ensure_init() != 0) return -1;
    if (rows != batch * seq || heads <= 0 || dim % heads != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        int slot = ensure_prenorm_attention_backward_graph(rows, dim, batch, seq, heads);
        if (slot < 0) return slot;
        size_t xLen = (size_t)rows * dim * sizeof(float);
        size_t dLen = (size_t)dim * sizeof(float);
        size_t wLen = (size_t)dim * dim * sizeof(float);
        const float* hostIn[9] = {X, Gamma, Beta, Wq, Wk, Wv, Wo, dO, &eps};
        size_t inputLengths[9] = {xLen, dLen, dLen, wLen, wLen, wLen, wLen, xLen, sizeof(float)};
        id<MTLBuffer> in[9];
        for (int i = 0; i < 9; i++) {
            in[i] = pool_in(hostIn[i], inputLengths[i]);
            if (!in[i]) return -2;
        }
        size_t outputLengths[7] = {xLen, dLen, dLen, wLen, wLen, wLen, wLen};
        id<MTLBuffer> out[7];
        for (int i = 0; i < 7; i++) {
            out[i] = pool_buf(outputLengths[i]);
            if (!out[i]) return -2;
        }
        NSArray<NSNumber*>* inputShapes[9] = {
            @[@(rows), @(dim)], @[@(dim)], @[@(dim)],
            @[@(dim), @(dim)], @[@(dim), @(dim)], @[@(dim), @(dim)], @[@(dim), @(dim)],
            @[@(rows), @(dim)], @[@1],
        };
        NSArray<NSNumber*>* outputShapes[7] = {
            @[@(rows), @(dim)], @[@(dim)], @[@(dim)],
            @[@(dim), @(dim)], @[@(dim), @(dim)], @[@(dim), @(dim)], @[@(dim), @(dim)],
        };
        MPSGraphTensorData* inputData[9];
        MPSGraphTensorData* outputData[7];
        for (int i = 0; i < 9; i++) {
            inputData[i] = [[MPSGraphTensorData alloc] initWithMTLBuffer:in[i]
                                                                  shape:inputShapes[i]
                                                               dataType:MPSDataTypeFloat32];
            if (!inputData[i]) return -2;
        }
        for (int i = 0; i < 7; i++) {
            outputData[i] = [[MPSGraphTensorData alloc] initWithMTLBuffer:out[i]
                                                                   shape:outputShapes[i]
                                                                dataType:MPSDataTypeFloat32];
            if (!outputData[i]) return -2;
        }
        NSMutableDictionary* feeds = [NSMutableDictionary dictionaryWithCapacity:9];
        NSMutableDictionary* results = [NSMutableDictionary dictionaryWithCapacity:7];
        for (int i = 0; i < 9; i++) feeds[gPreAttnBwdInputs[slot][i]] = inputData[i];
        for (int i = 0; i < 7; i++) results[gPreAttnBwdOutputs[slot][i]] = outputData[i];
        MPSCommandBuffer* cmd = [MPSCommandBuffer commandBufferFromCommandQueue:gQueue];
        if (!cmd) return -3;
        [gPreAttnBwdGraphs[slot] encodeToCommandBuffer:cmd feeds:feeds targetOperations:nil
                                     resultsDictionary:results executionDescriptor:nil];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        float* hostOut[7] = {dX, dGamma, dBeta, dWq, dWk, dWv, dWo};
        for (int i = 0; i < 7; i++) memcpy(hostOut[i], out[i].contents, outputLengths[i]);
        return 0;
    }
}

// ---- Cached complete pre-norm transformer-block graphs ---------------------
// This composes the independently promoted attention and FFN graph builders so
// the intermediate residual never returns to Go. Epsilon values remain runtime
// feeds and both direction caches are bounded by the complete shape signature.
#define PRENORM_BLOCK_CACHE_CAP 16

static MPSGraph* gPreBlockFwdGraphs[PRENORM_BLOCK_CACHE_CAP] = {nil};
static MPSGraphTensor* gPreBlockFwdInputs[PRENORM_BLOCK_CACHE_CAP][15] = {{nil}};
static MPSGraphTensor* gPreBlockFwdOutputs[PRENORM_BLOCK_CACHE_CAP] = {nil};
static int gPreBlockFwdSigs[PRENORM_BLOCK_CACHE_CAP][5] = {{0}};
static int gPreBlockFwdValid[PRENORM_BLOCK_CACHE_CAP] = {0};
static int gPreBlockFwdNext = 0;

static MPSGraph* gPreBlockBwdGraphs[PRENORM_BLOCK_CACHE_CAP] = {nil};
static MPSGraphTensor* gPreBlockBwdInputs[PRENORM_BLOCK_CACHE_CAP][16] = {{nil}};
static MPSGraphTensor* gPreBlockBwdOutputs[PRENORM_BLOCK_CACHE_CAP][13] = {{nil}};
static int gPreBlockBwdSigs[PRENORM_BLOCK_CACHE_CAP][5] = {{0}};
static int gPreBlockBwdValid[PRENORM_BLOCK_CACHE_CAP] = {0};
static int gPreBlockBwdNext = 0;

static int ensure_prenorm_transformer_block_forward_graph(
    int rows, int dim, int hidden, int batch, int seq, int heads) {
    int sig[5] = {batch, seq, dim, heads, hidden};
    for (int i = 0; i < PRENORM_BLOCK_CACHE_CAP; i++)
        if (gPreBlockFwdValid[i] && memcmp(sig, gPreBlockFwdSigs[i], sizeof(sig)) == 0) return i;
    @autoreleasepool {
        MPSGraph* g = [MPSGraph new];
        MPSGraphTensor* X = [g placeholderWithShape:@[@(rows), @(dim)] dataType:MPSDataTypeFloat32 name:@"pre_block_x"];
        MPSGraphTensor* Gamma1 = [g placeholderWithShape:@[@(dim)] dataType:MPSDataTypeFloat32 name:@"pre_block_gamma1"];
        MPSGraphTensor* Beta1 = [g placeholderWithShape:@[@(dim)] dataType:MPSDataTypeFloat32 name:@"pre_block_beta1"];
        MPSGraphTensor* Wq = [g placeholderWithShape:@[@(dim), @(dim)] dataType:MPSDataTypeFloat32 name:@"pre_block_wq"];
        MPSGraphTensor* Wk = [g placeholderWithShape:@[@(dim), @(dim)] dataType:MPSDataTypeFloat32 name:@"pre_block_wk"];
        MPSGraphTensor* Wv = [g placeholderWithShape:@[@(dim), @(dim)] dataType:MPSDataTypeFloat32 name:@"pre_block_wv"];
        MPSGraphTensor* Wo = [g placeholderWithShape:@[@(dim), @(dim)] dataType:MPSDataTypeFloat32 name:@"pre_block_wo"];
        MPSGraphTensor* Gamma2 = [g placeholderWithShape:@[@(dim)] dataType:MPSDataTypeFloat32 name:@"pre_block_gamma2"];
        MPSGraphTensor* Beta2 = [g placeholderWithShape:@[@(dim)] dataType:MPSDataTypeFloat32 name:@"pre_block_beta2"];
        MPSGraphTensor* W1 = [g placeholderWithShape:@[@(dim), @(hidden)] dataType:MPSDataTypeFloat32 name:@"pre_block_w1"];
        MPSGraphTensor* B1 = [g placeholderWithShape:@[@(hidden)] dataType:MPSDataTypeFloat32 name:@"pre_block_b1"];
        MPSGraphTensor* W2 = [g placeholderWithShape:@[@(hidden), @(dim)] dataType:MPSDataTypeFloat32 name:@"pre_block_w2"];
        MPSGraphTensor* B2 = [g placeholderWithShape:@[@(dim)] dataType:MPSDataTypeFloat32 name:@"pre_block_b2"];
        MPSGraphTensor* Eps1 = [g placeholderWithShape:@[@1] dataType:MPSDataTypeFloat32 name:@"pre_block_eps1"];
        MPSGraphTensor* Eps2 = [g placeholderWithShape:@[@1] dataType:MPSDataTypeFloat32 name:@"pre_block_eps2"];
        prenorm_attention_nodes attention = build_prenorm_attention_nodes(
            g, X, Gamma1, Beta1, Wq, Wk, Wv, Wo, Eps1, rows, dim, batch, seq, heads, nil);
        prenorm_ffn_nodes ffn = build_prenorm_ffn_nodes(
            g, attention.y, Gamma2, Beta2, W1, B1, W2, B2, Eps2);
        if (!g || !attention.y || !ffn.y) return -20;
        int slot = gPreBlockFwdNext;
        gPreBlockFwdGraphs[slot] = g;
        MPSGraphTensor* inputs[15] = {
            X, Gamma1, Beta1, Wq, Wk, Wv, Wo,
            Gamma2, Beta2, W1, B1, W2, B2, Eps1, Eps2,
        };
        for (int i = 0; i < 15; i++) gPreBlockFwdInputs[slot][i] = inputs[i];
        gPreBlockFwdOutputs[slot] = ffn.y;
        memcpy(gPreBlockFwdSigs[slot], sig, sizeof(sig));
        gPreBlockFwdValid[slot] = 1;
        gPreBlockFwdNext = (slot + 1) % PRENORM_BLOCK_CACHE_CAP;
        return slot;
    }
}

static int ensure_prenorm_transformer_block_backward_graph(
    int rows, int dim, int hidden, int batch, int seq, int heads) {
    int sig[5] = {batch, seq, dim, heads, hidden};
    for (int i = 0; i < PRENORM_BLOCK_CACHE_CAP; i++)
        if (gPreBlockBwdValid[i] && memcmp(sig, gPreBlockBwdSigs[i], sizeof(sig)) == 0) return i;
    @autoreleasepool {
        MPSGraph* g = [MPSGraph new];
        MPSGraphTensor* X = [g placeholderWithShape:@[@(rows), @(dim)] dataType:MPSDataTypeFloat32 name:@"pre_block_bwd_x"];
        MPSGraphTensor* Gamma1 = [g placeholderWithShape:@[@(dim)] dataType:MPSDataTypeFloat32 name:@"pre_block_bwd_gamma1"];
        MPSGraphTensor* Beta1 = [g placeholderWithShape:@[@(dim)] dataType:MPSDataTypeFloat32 name:@"pre_block_bwd_beta1"];
        MPSGraphTensor* Wq = [g placeholderWithShape:@[@(dim), @(dim)] dataType:MPSDataTypeFloat32 name:@"pre_block_bwd_wq"];
        MPSGraphTensor* Wk = [g placeholderWithShape:@[@(dim), @(dim)] dataType:MPSDataTypeFloat32 name:@"pre_block_bwd_wk"];
        MPSGraphTensor* Wv = [g placeholderWithShape:@[@(dim), @(dim)] dataType:MPSDataTypeFloat32 name:@"pre_block_bwd_wv"];
        MPSGraphTensor* Wo = [g placeholderWithShape:@[@(dim), @(dim)] dataType:MPSDataTypeFloat32 name:@"pre_block_bwd_wo"];
        MPSGraphTensor* Gamma2 = [g placeholderWithShape:@[@(dim)] dataType:MPSDataTypeFloat32 name:@"pre_block_bwd_gamma2"];
        MPSGraphTensor* Beta2 = [g placeholderWithShape:@[@(dim)] dataType:MPSDataTypeFloat32 name:@"pre_block_bwd_beta2"];
        MPSGraphTensor* W1 = [g placeholderWithShape:@[@(dim), @(hidden)] dataType:MPSDataTypeFloat32 name:@"pre_block_bwd_w1"];
        MPSGraphTensor* B1 = [g placeholderWithShape:@[@(hidden)] dataType:MPSDataTypeFloat32 name:@"pre_block_bwd_b1"];
        MPSGraphTensor* W2 = [g placeholderWithShape:@[@(hidden), @(dim)] dataType:MPSDataTypeFloat32 name:@"pre_block_bwd_w2"];
        MPSGraphTensor* B2 = [g placeholderWithShape:@[@(dim)] dataType:MPSDataTypeFloat32 name:@"pre_block_bwd_b2"];
        MPSGraphTensor* dO = [g placeholderWithShape:@[@(rows), @(dim)] dataType:MPSDataTypeFloat32 name:@"pre_block_bwd_do"];
        MPSGraphTensor* Eps1 = [g placeholderWithShape:@[@1] dataType:MPSDataTypeFloat32 name:@"pre_block_bwd_eps1"];
        MPSGraphTensor* Eps2 = [g placeholderWithShape:@[@1] dataType:MPSDataTypeFloat32 name:@"pre_block_bwd_eps2"];
        prenorm_attention_nodes attention = build_prenorm_attention_nodes(
            g, X, Gamma1, Beta1, Wq, Wk, Wv, Wo, Eps1, rows, dim, batch, seq, heads, nil);
        prenorm_ffn_nodes ffn = build_prenorm_ffn_nodes(
            g, attention.y, Gamma2, Beta2, W1, B1, W2, B2, Eps2);
        prenorm_ffn_backward_nodes ffnBackward = build_prenorm_ffn_backward_nodes(
            g, ffn, Gamma2, W1, W2, dO, dim, hidden);
        prenorm_attention_backward_nodes attentionBackward = build_prenorm_attention_backward_nodes(
            g, attention, Gamma1, Wq, Wk, Wv, Wo, ffnBackward.dX,
            rows, dim, batch, seq, heads);
        MPSGraphTensor* outputs[13] = {
            attentionBackward.dX, attentionBackward.dGamma, attentionBackward.dBeta,
            attentionBackward.dWq, attentionBackward.dWk, attentionBackward.dWv, attentionBackward.dWo,
            ffnBackward.dGamma, ffnBackward.dBeta,
            ffnBackward.dW1, ffnBackward.dB1, ffnBackward.dW2, ffnBackward.dB2,
        };
        if (!g || !attention.y || !ffn.y) return -20;
        for (int i = 0; i < 13; i++) if (!outputs[i]) return -20;
        int slot = gPreBlockBwdNext;
        gPreBlockBwdGraphs[slot] = g;
        MPSGraphTensor* inputs[16] = {
            X, Gamma1, Beta1, Wq, Wk, Wv, Wo,
            Gamma2, Beta2, W1, B1, W2, B2, dO, Eps1, Eps2,
        };
        for (int i = 0; i < 16; i++) gPreBlockBwdInputs[slot][i] = inputs[i];
        for (int i = 0; i < 13; i++) gPreBlockBwdOutputs[slot][i] = outputs[i];
        memcpy(gPreBlockBwdSigs[slot], sig, sizeof(sig));
        gPreBlockBwdValid[slot] = 1;
        gPreBlockBwdNext = (slot + 1) % PRENORM_BLOCK_CACHE_CAP;
        return slot;
    }
}

int mtl_prenorm_transformer_block_f32(
    const float* X, const float* Gamma1, const float* Beta1,
    const float* Wq, const float* Wk, const float* Wv, const float* Wo,
    const float* Gamma2, const float* Beta2,
    const float* W1, const float* B1, const float* W2, const float* B2,
    float* Y, int rows, int dim, int hidden, int batch, int seq, int heads,
    float eps1, float eps2) {
    if (ensure_init() != 0) return -1;
    if (rows != batch * seq || heads <= 0 || dim % heads != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        int slot = ensure_prenorm_transformer_block_forward_graph(rows, dim, hidden, batch, seq, heads);
        if (slot < 0) return slot;
        size_t xLen = (size_t)rows * dim * sizeof(float);
        size_t dLen = (size_t)dim * sizeof(float);
        size_t hLen = (size_t)hidden * sizeof(float);
        size_t aWLen = (size_t)dim * dim * sizeof(float);
        size_t fWLen = (size_t)dim * hidden * sizeof(float);
        const float* hostIn[15] = {
            X, Gamma1, Beta1, Wq, Wk, Wv, Wo,
            Gamma2, Beta2, W1, B1, W2, B2, &eps1, &eps2,
        };
        size_t lengths[15] = {
            xLen, dLen, dLen, aWLen, aWLen, aWLen, aWLen,
            dLen, dLen, fWLen, hLen, fWLen, dLen, sizeof(float), sizeof(float),
        };
        NSArray<NSNumber*>* shapes[15] = {
            @[@(rows), @(dim)], @[@(dim)], @[@(dim)],
            @[@(dim), @(dim)], @[@(dim), @(dim)], @[@(dim), @(dim)], @[@(dim), @(dim)],
            @[@(dim)], @[@(dim)], @[@(dim), @(hidden)], @[@(hidden)],
            @[@(hidden), @(dim)], @[@(dim)], @[@1], @[@1],
        };
        id<MTLBuffer> in[15];
        MPSGraphTensorData* data[15];
        for (int i = 0; i < 15; i++) {
            in[i] = pool_in(hostIn[i], lengths[i]);
            if (!in[i]) return -2;
            data[i] = [[MPSGraphTensorData alloc] initWithMTLBuffer:in[i]
                                                             shape:shapes[i]
                                                          dataType:MPSDataTypeFloat32];
            if (!data[i]) return -2;
        }
        id<MTLBuffer> out = pool_buf(xLen);
        if (!out) return -2;
        MPSGraphTensorData* yd = [[MPSGraphTensorData alloc] initWithMTLBuffer:out
                                                                        shape:@[@(rows), @(dim)]
                                                                     dataType:MPSDataTypeFloat32];
        if (!yd) return -2;
        NSMutableDictionary* feeds = [NSMutableDictionary dictionaryWithCapacity:15];
        for (int i = 0; i < 15; i++) feeds[gPreBlockFwdInputs[slot][i]] = data[i];
        MPSCommandBuffer* cmd = [MPSCommandBuffer commandBufferFromCommandQueue:gQueue];
        if (!cmd) return -3;
        [gPreBlockFwdGraphs[slot] encodeToCommandBuffer:cmd feeds:feeds targetOperations:nil
                                    resultsDictionary:@{gPreBlockFwdOutputs[slot]:yd}
                                  executionDescriptor:nil];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        memcpy(Y, out.contents, xLen);
        return 0;
    }
}

int mtl_prenorm_transformer_block_backward_f32(
    const float* X, const float* Gamma1, const float* Beta1,
    const float* Wq, const float* Wk, const float* Wv, const float* Wo,
    const float* Gamma2, const float* Beta2,
    const float* W1, const float* B1, const float* W2, const float* B2,
    const float* dO,
    float* dX, float* dGamma1, float* dBeta1,
    float* dWq, float* dWk, float* dWv, float* dWo,
    float* dGamma2, float* dBeta2,
    float* dW1, float* dB1, float* dW2, float* dB2,
    int rows, int dim, int hidden, int batch, int seq, int heads,
    float eps1, float eps2) {
    if (ensure_init() != 0) return -1;
    if (rows != batch * seq || heads <= 0 || dim % heads != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        int slot = ensure_prenorm_transformer_block_backward_graph(rows, dim, hidden, batch, seq, heads);
        if (slot < 0) return slot;
        size_t xLen = (size_t)rows * dim * sizeof(float);
        size_t dLen = (size_t)dim * sizeof(float);
        size_t hLen = (size_t)hidden * sizeof(float);
        size_t aWLen = (size_t)dim * dim * sizeof(float);
        size_t fWLen = (size_t)dim * hidden * sizeof(float);
        const float* hostIn[16] = {
            X, Gamma1, Beta1, Wq, Wk, Wv, Wo,
            Gamma2, Beta2, W1, B1, W2, B2, dO, &eps1, &eps2,
        };
        size_t inputLengths[16] = {
            xLen, dLen, dLen, aWLen, aWLen, aWLen, aWLen,
            dLen, dLen, fWLen, hLen, fWLen, dLen, xLen, sizeof(float), sizeof(float),
        };
        NSArray<NSNumber*>* inputShapes[16] = {
            @[@(rows), @(dim)], @[@(dim)], @[@(dim)],
            @[@(dim), @(dim)], @[@(dim), @(dim)], @[@(dim), @(dim)], @[@(dim), @(dim)],
            @[@(dim)], @[@(dim)], @[@(dim), @(hidden)], @[@(hidden)],
            @[@(hidden), @(dim)], @[@(dim)], @[@(rows), @(dim)], @[@1], @[@1],
        };
        id<MTLBuffer> in[16];
        MPSGraphTensorData* inputData[16];
        for (int i = 0; i < 16; i++) {
            in[i] = pool_in(hostIn[i], inputLengths[i]);
            if (!in[i]) return -2;
            inputData[i] = [[MPSGraphTensorData alloc] initWithMTLBuffer:in[i]
                                                                  shape:inputShapes[i]
                                                               dataType:MPSDataTypeFloat32];
            if (!inputData[i]) return -2;
        }
        size_t outputLengths[13] = {
            xLen, dLen, dLen, aWLen, aWLen, aWLen, aWLen,
            dLen, dLen, fWLen, hLen, fWLen, dLen,
        };
        NSArray<NSNumber*>* outputShapes[13] = {
            @[@(rows), @(dim)], @[@(dim)], @[@(dim)],
            @[@(dim), @(dim)], @[@(dim), @(dim)], @[@(dim), @(dim)], @[@(dim), @(dim)],
            @[@(dim)], @[@(dim)], @[@(dim), @(hidden)], @[@(hidden)],
            @[@(hidden), @(dim)], @[@(dim)],
        };
        id<MTLBuffer> out[13];
        MPSGraphTensorData* outputData[13];
        for (int i = 0; i < 13; i++) {
            out[i] = pool_buf(outputLengths[i]);
            if (!out[i]) return -2;
            outputData[i] = [[MPSGraphTensorData alloc] initWithMTLBuffer:out[i]
                                                                   shape:outputShapes[i]
                                                                dataType:MPSDataTypeFloat32];
            if (!outputData[i]) return -2;
        }
        NSMutableDictionary* feeds = [NSMutableDictionary dictionaryWithCapacity:16];
        NSMutableDictionary* results = [NSMutableDictionary dictionaryWithCapacity:13];
        for (int i = 0; i < 16; i++) feeds[gPreBlockBwdInputs[slot][i]] = inputData[i];
        for (int i = 0; i < 13; i++) results[gPreBlockBwdOutputs[slot][i]] = outputData[i];
        MPSCommandBuffer* cmd = [MPSCommandBuffer commandBufferFromCommandQueue:gQueue];
        if (!cmd) return -3;
        [gPreBlockBwdGraphs[slot] encodeToCommandBuffer:cmd feeds:feeds targetOperations:nil
                                     resultsDictionary:results executionDescriptor:nil];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        float* hostOut[13] = {
            dX, dGamma1, dBeta1, dWq, dWk, dWv, dWo,
            dGamma2, dBeta2, dW1, dB1, dW2, dB2,
        };
        for (int i = 0; i < 13; i++) memcpy(hostOut[i], out[i].contents, outputLengths[i]);
        return 0;
    }
}

// ---- Cached depth-composed pre-norm transformer-stack graphs --------------
// The dynamic uintptr_t ABI is consumed synchronously: host addresses are
// copied into shared Metal buffers before this call returns and are never kept.
#define PRENORM_STACK_MAX_DEPTH 8
#define PRENORM_STACK_CACHE_CAP 8
#define PRENORM_STACK_MAX_INPUTS (1 + 12 * PRENORM_STACK_MAX_DEPTH + 3)
#define PRENORM_STACK_MAX_OUTPUTS (1 + 12 * PRENORM_STACK_MAX_DEPTH)

static MPSGraph* gPreStackFwdGraphs[PRENORM_STACK_CACHE_CAP] = {nil};
static MPSGraphTensor* gPreStackFwdInputs[PRENORM_STACK_CACHE_CAP][PRENORM_STACK_MAX_INPUTS] = {{nil}};
static MPSGraphTensor* gPreStackFwdOutputs[PRENORM_STACK_CACHE_CAP] = {nil};
static int gPreStackFwdSigs[PRENORM_STACK_CACHE_CAP][6] = {{0}};
static int gPreStackFwdValid[PRENORM_STACK_CACHE_CAP] = {0};
static int gPreStackFwdNext = 0;

static MPSGraph* gPreStackBwdGraphs[PRENORM_STACK_CACHE_CAP] = {nil};
static MPSGraphTensor* gPreStackBwdInputs[PRENORM_STACK_CACHE_CAP][PRENORM_STACK_MAX_INPUTS] = {{nil}};
static MPSGraphTensor* gPreStackBwdOutputs[PRENORM_STACK_CACHE_CAP][PRENORM_STACK_MAX_OUTPUTS] = {{nil}};
static int gPreStackBwdSigs[PRENORM_STACK_CACHE_CAP][6] = {{0}};
static int gPreStackBwdValid[PRENORM_STACK_CACHE_CAP] = {0};
static int gPreStackBwdNext = 0;

static MPSGraphTensor* pre_stack_placeholder(MPSGraph* g, int local, int dim, int hidden) {
    if (local == 0 || local == 1 || local == 6 || local == 7 || local == 11)
        return [g placeholderWithShape:@[@(dim)] dataType:MPSDataTypeFloat32 name:nil];
    if (local >= 2 && local <= 5)
        return [g placeholderWithShape:@[@(dim), @(dim)] dataType:MPSDataTypeFloat32 name:nil];
    if (local == 8)
        return [g placeholderWithShape:@[@(dim), @(hidden)] dataType:MPSDataTypeFloat32 name:nil];
    if (local == 9)
        return [g placeholderWithShape:@[@(hidden)] dataType:MPSDataTypeFloat32 name:nil];
    if (local == 10)
        return [g placeholderWithShape:@[@(hidden), @(dim)] dataType:MPSDataTypeFloat32 name:nil];
    return nil;
}

static int ensure_prenorm_transformer_stack_forward_graph(
    int depth, int rows, int dim, int hidden, int batch, int seq, int heads) {
    int sig[6] = {depth, batch, seq, dim, heads, hidden};
    for (int i = 0; i < PRENORM_STACK_CACHE_CAP; i++)
        if (gPreStackFwdValid[i] && memcmp(sig, gPreStackFwdSigs[i], sizeof(sig)) == 0) return i;
    @autoreleasepool {
        MPSGraph* g = [MPSGraph new];
        MPSGraphTensor* inputs[PRENORM_STACK_MAX_INPUTS] = {nil};
        inputs[0] = [g placeholderWithShape:@[@(rows), @(dim)] dataType:MPSDataTypeFloat32 name:nil];
        int epsIndex = 1 + 12 * depth;
        inputs[epsIndex] = [g placeholderWithShape:@[@1] dataType:MPSDataTypeFloat32 name:nil];
        inputs[epsIndex + 1] = [g placeholderWithShape:@[@1] dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor* h = inputs[0];
        for (int block = 0; block < depth; block++) {
            int p = 1 + 12 * block;
            for (int local = 0; local < 12; local++)
                inputs[p + local] = pre_stack_placeholder(g, local, dim, hidden);
            prenorm_attention_nodes attention = build_prenorm_attention_nodes(
                g, h, inputs[p], inputs[p + 1], inputs[p + 2], inputs[p + 3],
                inputs[p + 4], inputs[p + 5], inputs[epsIndex], rows, dim, batch, seq, heads, nil);
            prenorm_ffn_nodes ffn = build_prenorm_ffn_nodes(
                g, attention.y, inputs[p + 6], inputs[p + 7], inputs[p + 8],
                inputs[p + 9], inputs[p + 10], inputs[p + 11], inputs[epsIndex + 1]);
            if (!attention.y || !ffn.y) return -20;
            h = ffn.y;
        }
        if (!g || !h) return -20;
        int slot = gPreStackFwdNext;
        gPreStackFwdGraphs[slot] = g;
        for (int i = 0; i < epsIndex + 2; i++) gPreStackFwdInputs[slot][i] = inputs[i];
        gPreStackFwdOutputs[slot] = h;
        memcpy(gPreStackFwdSigs[slot], sig, sizeof(sig));
        gPreStackFwdValid[slot] = 1;
        gPreStackFwdNext = (slot + 1) % PRENORM_STACK_CACHE_CAP;
        return slot;
    }
}

static int ensure_prenorm_transformer_stack_backward_graph(
    int depth, int rows, int dim, int hidden, int batch, int seq, int heads) {
    int sig[6] = {depth, batch, seq, dim, heads, hidden};
    for (int i = 0; i < PRENORM_STACK_CACHE_CAP; i++)
        if (gPreStackBwdValid[i] && memcmp(sig, gPreStackBwdSigs[i], sizeof(sig)) == 0) return i;
    @autoreleasepool {
        MPSGraph* g = [MPSGraph new];
        MPSGraphTensor* inputs[PRENORM_STACK_MAX_INPUTS] = {nil};
        MPSGraphTensor* outputs[PRENORM_STACK_MAX_OUTPUTS] = {nil};
        prenorm_attention_nodes attention[PRENORM_STACK_MAX_DEPTH];
        prenorm_ffn_nodes ffn[PRENORM_STACK_MAX_DEPTH];
        inputs[0] = [g placeholderWithShape:@[@(rows), @(dim)] dataType:MPSDataTypeFloat32 name:nil];
        int dOIndex = 1 + 12 * depth;
        int epsIndex = dOIndex + 1;
        inputs[dOIndex] = [g placeholderWithShape:@[@(rows), @(dim)] dataType:MPSDataTypeFloat32 name:nil];
        inputs[epsIndex] = [g placeholderWithShape:@[@1] dataType:MPSDataTypeFloat32 name:nil];
        inputs[epsIndex + 1] = [g placeholderWithShape:@[@1] dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor* h = inputs[0];
        for (int block = 0; block < depth; block++) {
            int p = 1 + 12 * block;
            for (int local = 0; local < 12; local++)
                inputs[p + local] = pre_stack_placeholder(g, local, dim, hidden);
            attention[block] = build_prenorm_attention_nodes(
                g, h, inputs[p], inputs[p + 1], inputs[p + 2], inputs[p + 3],
                inputs[p + 4], inputs[p + 5], inputs[epsIndex], rows, dim, batch, seq, heads, nil);
            ffn[block] = build_prenorm_ffn_nodes(
                g, attention[block].y, inputs[p + 6], inputs[p + 7], inputs[p + 8],
                inputs[p + 9], inputs[p + 10], inputs[p + 11], inputs[epsIndex + 1]);
            if (!attention[block].y || !ffn[block].y) return -20;
            h = ffn[block].y;
        }
        MPSGraphTensor* upstream = inputs[dOIndex];
        for (int block = depth - 1; block >= 0; block--) {
            int p = 1 + 12 * block;
            prenorm_ffn_backward_nodes ffnBackward = build_prenorm_ffn_backward_nodes(
                g, ffn[block], inputs[p + 6], inputs[p + 8], inputs[p + 10], upstream, dim, hidden);
            prenorm_attention_backward_nodes attentionBackward = build_prenorm_attention_backward_nodes(
                g, attention[block], inputs[p], inputs[p + 2], inputs[p + 3],
                inputs[p + 4], inputs[p + 5], ffnBackward.dX, rows, dim, batch, seq, heads);
            outputs[p] = attentionBackward.dGamma;
            outputs[p + 1] = attentionBackward.dBeta;
            outputs[p + 2] = attentionBackward.dWq;
            outputs[p + 3] = attentionBackward.dWk;
            outputs[p + 4] = attentionBackward.dWv;
            outputs[p + 5] = attentionBackward.dWo;
            outputs[p + 6] = ffnBackward.dGamma;
            outputs[p + 7] = ffnBackward.dBeta;
            outputs[p + 8] = ffnBackward.dW1;
            outputs[p + 9] = ffnBackward.dB1;
            outputs[p + 10] = ffnBackward.dW2;
            outputs[p + 11] = ffnBackward.dB2;
            upstream = attentionBackward.dX;
        }
        outputs[0] = upstream;
        for (int i = 0; i < 1 + 12 * depth; i++) if (!outputs[i]) return -20;
        int slot = gPreStackBwdNext;
        gPreStackBwdGraphs[slot] = g;
        for (int i = 0; i < epsIndex + 2; i++) gPreStackBwdInputs[slot][i] = inputs[i];
        for (int i = 0; i < 1 + 12 * depth; i++) gPreStackBwdOutputs[slot][i] = outputs[i];
        memcpy(gPreStackBwdSigs[slot], sig, sizeof(sig));
        gPreStackBwdValid[slot] = 1;
        gPreStackBwdNext = (slot + 1) % PRENORM_STACK_CACHE_CAP;
        return slot;
    }
}

static size_t pre_stack_length(int local, size_t dLen, size_t hLen, size_t aWLen, size_t fWLen) {
    if (local == 0 || local == 1 || local == 6 || local == 7 || local == 11) return dLen;
    if (local >= 2 && local <= 5) return aWLen;
    if (local == 9) return hLen;
    return fWLen;
}

static NSArray<NSNumber*>* pre_stack_shape(int local, int dim, int hidden) {
    if (local == 0 || local == 1 || local == 6 || local == 7 || local == 11) return @[@(dim)];
    if (local >= 2 && local <= 5) return @[@(dim), @(dim)];
    if (local == 8) return @[@(dim), @(hidden)];
    if (local == 9) return @[@(hidden)];
    return @[@(hidden), @(dim)];
}

int mtl_prenorm_transformer_stack_f32(
    const uintptr_t* inputs, uintptr_t output, int depth,
    int rows, int dim, int hidden, int batch, int seq, int heads,
    float eps1, float eps2) {
    if (ensure_init() != 0) return -1;
    if (!inputs || !output || depth < 2 || depth > PRENORM_STACK_MAX_DEPTH ||
        rows != batch * seq || heads <= 0 || dim % heads != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        int slot = ensure_prenorm_transformer_stack_forward_graph(depth, rows, dim, hidden, batch, seq, heads);
        if (slot < 0) return slot;
        size_t xLen = (size_t)rows * dim * sizeof(float);
        size_t dLen = (size_t)dim * sizeof(float);
        size_t hLen = (size_t)hidden * sizeof(float);
        size_t aWLen = (size_t)dim * dim * sizeof(float);
        size_t fWLen = (size_t)dim * hidden * sizeof(float);
        int epsIndex = 1 + 12 * depth;
        int inputCount = epsIndex + 2;
        const float* hostIn[PRENORM_STACK_MAX_INPUTS] = {nil};
        size_t lengths[PRENORM_STACK_MAX_INPUTS] = {0};
        NSArray<NSNumber*>* shapes[PRENORM_STACK_MAX_INPUTS] = {nil};
        hostIn[0] = (const float*)(uintptr_t)inputs[0];
        lengths[0] = xLen;
        shapes[0] = @[@(rows), @(dim)];
        for (int block = 0; block < depth; block++) {
            int p = 1 + 12 * block;
            for (int local = 0; local < 12; local++) {
                hostIn[p + local] = (const float*)(uintptr_t)inputs[p + local];
                lengths[p + local] = pre_stack_length(local, dLen, hLen, aWLen, fWLen);
                shapes[p + local] = pre_stack_shape(local, dim, hidden);
            }
        }
        hostIn[epsIndex] = &eps1;
        hostIn[epsIndex + 1] = &eps2;
        lengths[epsIndex] = lengths[epsIndex + 1] = sizeof(float);
        shapes[epsIndex] = shapes[epsIndex + 1] = @[@1];
        id<MTLBuffer> in[PRENORM_STACK_MAX_INPUTS] = {nil};
        MPSGraphTensorData* data[PRENORM_STACK_MAX_INPUTS] = {nil};
        for (int i = 0; i < inputCount; i++) {
            in[i] = pool_in(hostIn[i], lengths[i]);
            if (!in[i]) return -2;
            data[i] = [[MPSGraphTensorData alloc] initWithMTLBuffer:in[i] shape:shapes[i]
                                                               dataType:MPSDataTypeFloat32];
            if (!data[i]) return -2;
        }
        id<MTLBuffer> out = pool_buf(xLen);
        if (!out) return -2;
        MPSGraphTensorData* yd = [[MPSGraphTensorData alloc] initWithMTLBuffer:out
                                                                        shape:@[@(rows), @(dim)]
                                                                     dataType:MPSDataTypeFloat32];
        if (!yd) return -2;
        NSMutableDictionary* feeds = [NSMutableDictionary dictionaryWithCapacity:inputCount];
        for (int i = 0; i < inputCount; i++) feeds[gPreStackFwdInputs[slot][i]] = data[i];
        MPSCommandBuffer* cmd = [MPSCommandBuffer commandBufferFromCommandQueue:gQueue];
        if (!cmd) return -3;
        [gPreStackFwdGraphs[slot] encodeToCommandBuffer:cmd feeds:feeds targetOperations:nil
                                     resultsDictionary:@{gPreStackFwdOutputs[slot]:yd}
                                   executionDescriptor:nil];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        memcpy((float*)(uintptr_t)output, out.contents, xLen);
        return 0;
    }
}

int mtl_prenorm_transformer_stack_backward_f32(
    const uintptr_t* inputs, const uintptr_t* outputs, int depth,
    int rows, int dim, int hidden, int batch, int seq, int heads,
    float eps1, float eps2) {
    if (ensure_init() != 0) return -1;
    if (!inputs || !outputs || depth < 2 || depth > PRENORM_STACK_MAX_DEPTH ||
        rows != batch * seq || heads <= 0 || dim % heads != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        int slot = ensure_prenorm_transformer_stack_backward_graph(depth, rows, dim, hidden, batch, seq, heads);
        if (slot < 0) return slot;
        size_t xLen = (size_t)rows * dim * sizeof(float);
        size_t dLen = (size_t)dim * sizeof(float);
        size_t hLen = (size_t)hidden * sizeof(float);
        size_t aWLen = (size_t)dim * dim * sizeof(float);
        size_t fWLen = (size_t)dim * hidden * sizeof(float);
        int outputCount = 1 + 12 * depth;
        int dOIndex = outputCount;
        int epsIndex = dOIndex + 1;
        int inputCount = epsIndex + 2;
        const float* hostIn[PRENORM_STACK_MAX_INPUTS] = {nil};
        size_t inputLengths[PRENORM_STACK_MAX_INPUTS] = {0};
        NSArray<NSNumber*>* inputShapes[PRENORM_STACK_MAX_INPUTS] = {nil};
        hostIn[0] = (const float*)(uintptr_t)inputs[0];
        inputLengths[0] = xLen;
        inputShapes[0] = @[@(rows), @(dim)];
        for (int block = 0; block < depth; block++) {
            int p = 1 + 12 * block;
            for (int local = 0; local < 12; local++) {
                hostIn[p + local] = (const float*)(uintptr_t)inputs[p + local];
                inputLengths[p + local] = pre_stack_length(local, dLen, hLen, aWLen, fWLen);
                inputShapes[p + local] = pre_stack_shape(local, dim, hidden);
            }
        }
        hostIn[dOIndex] = (const float*)(uintptr_t)inputs[dOIndex];
        inputLengths[dOIndex] = xLen;
        inputShapes[dOIndex] = @[@(rows), @(dim)];
        hostIn[epsIndex] = &eps1;
        hostIn[epsIndex + 1] = &eps2;
        inputLengths[epsIndex] = inputLengths[epsIndex + 1] = sizeof(float);
        inputShapes[epsIndex] = inputShapes[epsIndex + 1] = @[@1];
        id<MTLBuffer> in[PRENORM_STACK_MAX_INPUTS] = {nil};
        MPSGraphTensorData* inputData[PRENORM_STACK_MAX_INPUTS] = {nil};
        for (int i = 0; i < inputCount; i++) {
            in[i] = pool_in(hostIn[i], inputLengths[i]);
            if (!in[i]) return -2;
            inputData[i] = [[MPSGraphTensorData alloc] initWithMTLBuffer:in[i] shape:inputShapes[i]
                                                                    dataType:MPSDataTypeFloat32];
            if (!inputData[i]) return -2;
        }
        size_t outputLengths[PRENORM_STACK_MAX_OUTPUTS] = {0};
        NSArray<NSNumber*>* outputShapes[PRENORM_STACK_MAX_OUTPUTS] = {nil};
        outputLengths[0] = xLen;
        outputShapes[0] = @[@(rows), @(dim)];
        for (int block = 0; block < depth; block++) {
            int p = 1 + 12 * block;
            for (int local = 0; local < 12; local++) {
                outputLengths[p + local] = pre_stack_length(local, dLen, hLen, aWLen, fWLen);
                outputShapes[p + local] = pre_stack_shape(local, dim, hidden);
            }
        }
        id<MTLBuffer> out[PRENORM_STACK_MAX_OUTPUTS] = {nil};
        MPSGraphTensorData* outputData[PRENORM_STACK_MAX_OUTPUTS] = {nil};
        for (int i = 0; i < outputCount; i++) {
            out[i] = pool_buf(outputLengths[i]);
            if (!out[i]) return -2;
            outputData[i] = [[MPSGraphTensorData alloc] initWithMTLBuffer:out[i] shape:outputShapes[i]
                                                                     dataType:MPSDataTypeFloat32];
            if (!outputData[i]) return -2;
        }
        NSMutableDictionary* feeds = [NSMutableDictionary dictionaryWithCapacity:inputCount];
        NSMutableDictionary* results = [NSMutableDictionary dictionaryWithCapacity:outputCount];
        for (int i = 0; i < inputCount; i++) feeds[gPreStackBwdInputs[slot][i]] = inputData[i];
        for (int i = 0; i < outputCount; i++) results[gPreStackBwdOutputs[slot][i]] = outputData[i];
        MPSCommandBuffer* cmd = [MPSCommandBuffer commandBufferFromCommandQueue:gQueue];
        if (!cmd) return -3;
        [gPreStackBwdGraphs[slot] encodeToCommandBuffer:cmd feeds:feeds targetOperations:nil
                                      resultsDictionary:results executionDescriptor:nil];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        for (int i = 0; i < outputCount; i++)
            memcpy((float*)(uintptr_t)outputs[i], out[i].contents, outputLengths[i]);
        return 0;
    }
}

// ---- Cached layernorm + packed-sequence classifier graphs -----------------
// Only the first row of each packed sequence reaches the public logits. Moving
// the gather before LayerNorm is exact because the normalization is row-local;
// it removes all unobserved patch-row work and lets the slice VJP produce the
// sparse packed-input gradient inside one graph submission.
#define SEQUENCE_CLASSIFIER_CACHE_CAP 16

typedef struct {
    __unsafe_unretained MPSGraphTensor* xhat;
    __unsafe_unretained MPSGraphTensor* norm;
    __unsafe_unretained MPSGraphTensor* y;
} sequence_classifier_nodes;

static sequence_classifier_nodes build_sequence_classifier_nodes(
    MPSGraph* g, MPSGraphTensor* X, MPSGraphTensor* Gamma, MPSGraphTensor* Beta,
    MPSGraphTensor* W, MPSGraphTensor* Bias, MPSGraphTensor* Eps,
    int rows, int dim, int classes, int batch, int seq) {
    MPSGraphTensor* packed = [g reshapeTensor:X withShape:@[@(batch), @(seq), @(dim)] name:nil];
    MPSGraphTensor* first3 = [g sliceTensor:packed dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor* first = [g reshapeTensor:first3 withShape:@[@(batch), @(dim)] name:nil];
    MPSGraphTensor* mean = [g meanOfTensor:first axes:@[@1] name:nil];
    MPSGraphTensor* centered = [g subtractionWithPrimaryTensor:first secondaryTensor:mean name:nil];
    MPSGraphTensor* variance = [g meanOfTensor:[g squareWithTensor:centered name:nil]
                                         axes:@[@1] name:nil];
    MPSGraphTensor* one = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor* inv = [g divisionWithPrimaryTensor:one secondaryTensor:
                             [g squareRootWithTensor:
                                [g additionWithPrimaryTensor:variance secondaryTensor:Eps name:nil]
                                                  name:nil]
                                                name:nil];
    MPSGraphTensor* xhat = [g multiplicationWithPrimaryTensor:centered secondaryTensor:inv name:nil];
    MPSGraphTensor* norm = [g additionWithPrimaryTensor:
                              [g multiplicationWithPrimaryTensor:xhat secondaryTensor:Gamma name:nil]
                                          secondaryTensor:Beta name:nil];
    sequence_classifier_nodes n = {
        .xhat = xhat,
        .norm = norm,
        .y = [g additionWithPrimaryTensor:
                [g matrixMultiplicationWithPrimaryTensor:norm secondaryTensor:W name:nil]
                            secondaryTensor:Bias name:nil],
    };
    return n;
}

static MPSGraph* gSequenceClassifierFwdGraphs[SEQUENCE_CLASSIFIER_CACHE_CAP] = {nil};
static MPSGraphTensor* gSequenceClassifierFwdInputs[SEQUENCE_CLASSIFIER_CACHE_CAP][6] = {{nil}};
static MPSGraphTensor* gSequenceClassifierFwdOutputs[SEQUENCE_CLASSIFIER_CACHE_CAP] = {nil};
static int gSequenceClassifierFwdSigs[SEQUENCE_CLASSIFIER_CACHE_CAP][4] = {{0}};
static int gSequenceClassifierFwdValid[SEQUENCE_CLASSIFIER_CACHE_CAP] = {0};
static int gSequenceClassifierFwdNext = 0;

static MPSGraph* gSequenceClassifierBwdGraphs[SEQUENCE_CLASSIFIER_CACHE_CAP] = {nil};
static MPSGraphTensor* gSequenceClassifierBwdInputs[SEQUENCE_CLASSIFIER_CACHE_CAP][7] = {{nil}};
static MPSGraphTensor* gSequenceClassifierBwdOutputs[SEQUENCE_CLASSIFIER_CACHE_CAP][5] = {{nil}};
static int gSequenceClassifierBwdSigs[SEQUENCE_CLASSIFIER_CACHE_CAP][4] = {{0}};
static int gSequenceClassifierBwdValid[SEQUENCE_CLASSIFIER_CACHE_CAP] = {0};
static int gSequenceClassifierBwdNext = 0;

static int ensure_sequence_classifier_forward_graph(
    int rows, int dim, int classes, int batch, int seq) {
    int sig[4] = {batch, seq, dim, classes};
    for (int i = 0; i < SEQUENCE_CLASSIFIER_CACHE_CAP; i++)
        if (gSequenceClassifierFwdValid[i] &&
            memcmp(sig, gSequenceClassifierFwdSigs[i], sizeof(sig)) == 0) return i;
    @autoreleasepool {
        MPSGraph* g = [MPSGraph new];
        MPSGraphTensor* X = [g placeholderWithShape:@[@(rows), @(dim)] dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor* Gamma = [g placeholderWithShape:@[@(dim)] dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor* Beta = [g placeholderWithShape:@[@(dim)] dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor* W = [g placeholderWithShape:@[@(dim), @(classes)] dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor* Bias = [g placeholderWithShape:@[@(classes)] dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor* Eps = [g placeholderWithShape:@[@1] dataType:MPSDataTypeFloat32 name:nil];
        sequence_classifier_nodes n = build_sequence_classifier_nodes(
            g, X, Gamma, Beta, W, Bias, Eps, rows, dim, classes, batch, seq);
        if (!n.y) return -20;
        int slot = gSequenceClassifierFwdNext;
        gSequenceClassifierFwdGraphs[slot] = g;
        MPSGraphTensor* inputs[6] = {X, Gamma, Beta, W, Bias, Eps};
        for (int i = 0; i < 6; i++) gSequenceClassifierFwdInputs[slot][i] = inputs[i];
        gSequenceClassifierFwdOutputs[slot] = n.y;
        memcpy(gSequenceClassifierFwdSigs[slot], sig, sizeof(sig));
        gSequenceClassifierFwdValid[slot] = 1;
        gSequenceClassifierFwdNext = (slot + 1) % SEQUENCE_CLASSIFIER_CACHE_CAP;
        return slot;
    }
}

static int ensure_sequence_classifier_backward_graph(
    int rows, int dim, int classes, int batch, int seq) {
    int sig[4] = {batch, seq, dim, classes};
    for (int i = 0; i < SEQUENCE_CLASSIFIER_CACHE_CAP; i++)
        if (gSequenceClassifierBwdValid[i] &&
            memcmp(sig, gSequenceClassifierBwdSigs[i], sizeof(sig)) == 0) return i;
    @autoreleasepool {
        MPSGraph* g = [MPSGraph new];
        MPSGraphTensor* X = [g placeholderWithShape:@[@(rows), @(dim)] dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor* Gamma = [g placeholderWithShape:@[@(dim)] dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor* Beta = [g placeholderWithShape:@[@(dim)] dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor* W = [g placeholderWithShape:@[@(dim), @(classes)] dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor* Bias = [g placeholderWithShape:@[@(classes)] dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor* dY = [g placeholderWithShape:@[@(batch), @(classes)] dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor* Eps = [g placeholderWithShape:@[@1] dataType:MPSDataTypeFloat32 name:nil];
        sequence_classifier_nodes n = build_sequence_classifier_nodes(
            g, X, Gamma, Beta, W, Bias, Eps, rows, dim, classes, batch, seq);
        MPSGraphTensor* objective = [g reductionSumWithTensor:
                                       [g multiplicationWithPrimaryTensor:n.y secondaryTensor:dY name:nil]
                                                             axes:@[@0, @1] name:nil];
        NSArray<MPSGraphTensor*>* wrt = @[X, Gamma, Beta, W, Bias];
        NSDictionary<MPSGraphTensor*, MPSGraphTensor*>* gradients =
            [g gradientForPrimaryTensor:objective withTensors:wrt name:nil];
        MPSGraphTensor* outputs[5] = {
            gradients[X], gradients[Gamma], gradients[Beta], gradients[W], gradients[Bias],
        };
        for (int i = 0; i < 5; i++) if (!outputs[i]) return -20;
        int slot = gSequenceClassifierBwdNext;
        gSequenceClassifierBwdGraphs[slot] = g;
        MPSGraphTensor* inputs[7] = {X, Gamma, Beta, W, Bias, dY, Eps};
        for (int i = 0; i < 7; i++) gSequenceClassifierBwdInputs[slot][i] = inputs[i];
        for (int i = 0; i < 5; i++) gSequenceClassifierBwdOutputs[slot][i] = outputs[i];
        memcpy(gSequenceClassifierBwdSigs[slot], sig, sizeof(sig));
        gSequenceClassifierBwdValid[slot] = 1;
        gSequenceClassifierBwdNext = (slot + 1) % SEQUENCE_CLASSIFIER_CACHE_CAP;
        return slot;
    }
}

int mtl_layernorm_sequence_classifier_f32(
    const float* X, const float* Gamma, const float* Beta,
    const float* W, const float* Bias, float* Y,
    int rows, int dim, int classes, int batch, int seq, float eps) {
    if (ensure_init() != 0) return -1;
    if (!X || !Gamma || !Beta || !W || !Bias || !Y || rows != batch * seq ||
        rows <= 0 || dim <= 0 || classes <= 0 || batch <= 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        int slot = ensure_sequence_classifier_forward_graph(rows, dim, classes, batch, seq);
        if (slot < 0) return slot;
        size_t xLen = (size_t)rows * dim * sizeof(float);
        size_t dLen = (size_t)dim * sizeof(float);
        size_t wLen = (size_t)dim * classes * sizeof(float);
        size_t cLen = (size_t)classes * sizeof(float);
        size_t yLen = (size_t)batch * classes * sizeof(float);
        const float* hostIn[6] = {X, Gamma, Beta, W, Bias, &eps};
        size_t lengths[6] = {xLen, dLen, dLen, wLen, cLen, sizeof(float)};
        NSArray<NSNumber*>* shapes[6] = {
            @[@(rows), @(dim)], @[@(dim)], @[@(dim)],
            @[@(dim), @(classes)], @[@(classes)], @[@1],
        };
        id<MTLBuffer> in[6];
        MPSGraphTensorData* data[6];
        for (int i = 0; i < 6; i++) {
            in[i] = pool_in(hostIn[i], lengths[i]);
            if (!in[i]) return -2;
            data[i] = [[MPSGraphTensorData alloc] initWithMTLBuffer:in[i]
                                                             shape:shapes[i]
                                                          dataType:MPSDataTypeFloat32];
            if (!data[i]) return -2;
        }
        id<MTLBuffer> out = pool_buf(yLen);
        if (!out) return -2;
        MPSGraphTensorData* outputData = [[MPSGraphTensorData alloc] initWithMTLBuffer:out
                                                                                shape:@[@(batch), @(classes)]
                                                                             dataType:MPSDataTypeFloat32];
        if (!outputData) return -2;
        NSMutableDictionary* feeds = [NSMutableDictionary dictionaryWithCapacity:6];
        for (int i = 0; i < 6; i++) feeds[gSequenceClassifierFwdInputs[slot][i]] = data[i];
        MPSCommandBuffer* cmd = [MPSCommandBuffer commandBufferFromCommandQueue:gQueue];
        if (!cmd) return -3;
        [gSequenceClassifierFwdGraphs[slot] encodeToCommandBuffer:cmd feeds:feeds targetOperations:nil
                                                resultsDictionary:@{gSequenceClassifierFwdOutputs[slot]:outputData}
                                              executionDescriptor:nil];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        memcpy(Y, out.contents, yLen);
        return 0;
    }
}

int mtl_layernorm_sequence_classifier_backward_f32(
    const float* X, const float* Gamma, const float* Beta,
    const float* W, const float* Bias, const float* dY,
    float* dX, float* dGamma, float* dBeta, float* dW, float* dBias,
    int rows, int dim, int classes, int batch, int seq, float eps) {
    if (ensure_init() != 0) return -1;
    if (!X || !Gamma || !Beta || !W || !Bias || !dY || !dX || !dGamma ||
        !dBeta || !dW || !dBias || rows != batch * seq || rows <= 0 ||
        dim <= 0 || classes <= 0 || batch <= 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        int slot = ensure_sequence_classifier_backward_graph(rows, dim, classes, batch, seq);
        if (slot < 0) return slot;
        size_t xLen = (size_t)rows * dim * sizeof(float);
        size_t dLen = (size_t)dim * sizeof(float);
        size_t wLen = (size_t)dim * classes * sizeof(float);
        size_t cLen = (size_t)classes * sizeof(float);
        size_t yLen = (size_t)batch * classes * sizeof(float);
        const float* hostIn[7] = {X, Gamma, Beta, W, Bias, dY, &eps};
        size_t inputLengths[7] = {xLen, dLen, dLen, wLen, cLen, yLen, sizeof(float)};
        NSArray<NSNumber*>* inputShapes[7] = {
            @[@(rows), @(dim)], @[@(dim)], @[@(dim)], @[@(dim), @(classes)],
            @[@(classes)], @[@(batch), @(classes)], @[@1],
        };
        id<MTLBuffer> in[7];
        MPSGraphTensorData* inputData[7];
        for (int i = 0; i < 7; i++) {
            in[i] = pool_in(hostIn[i], inputLengths[i]);
            if (!in[i]) return -2;
            inputData[i] = [[MPSGraphTensorData alloc] initWithMTLBuffer:in[i]
                                                                  shape:inputShapes[i]
                                                               dataType:MPSDataTypeFloat32];
            if (!inputData[i]) return -2;
        }
        size_t outputLengths[5] = {xLen, dLen, dLen, wLen, cLen};
        NSArray<NSNumber*>* outputShapes[5] = {
            @[@(rows), @(dim)], @[@(dim)], @[@(dim)], @[@(dim), @(classes)], @[@(classes)],
        };
        id<MTLBuffer> out[5];
        MPSGraphTensorData* outputData[5];
        for (int i = 0; i < 5; i++) {
            out[i] = pool_buf(outputLengths[i]);
            if (!out[i]) return -2;
            outputData[i] = [[MPSGraphTensorData alloc] initWithMTLBuffer:out[i]
                                                                   shape:outputShapes[i]
                                                                dataType:MPSDataTypeFloat32];
            if (!outputData[i]) return -2;
        }
        NSMutableDictionary* feeds = [NSMutableDictionary dictionaryWithCapacity:7];
        NSMutableDictionary* results = [NSMutableDictionary dictionaryWithCapacity:5];
        for (int i = 0; i < 7; i++) feeds[gSequenceClassifierBwdInputs[slot][i]] = inputData[i];
        for (int i = 0; i < 5; i++) results[gSequenceClassifierBwdOutputs[slot][i]] = outputData[i];
        MPSCommandBuffer* cmd = [MPSCommandBuffer commandBufferFromCommandQueue:gQueue];
        if (!cmd) return -3;
        [gSequenceClassifierBwdGraphs[slot] encodeToCommandBuffer:cmd feeds:feeds targetOperations:nil
                                                resultsDictionary:results executionDescriptor:nil];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        float* hostOut[5] = {dX, dGamma, dBeta, dW, dBias};
        for (int i = 0; i < 5; i++) memcpy(hostOut[i], out[i].contents, outputLengths[i]);
        return 0;
    }
}

// ---- Cached patch-projection + class/position sequence graphs ------------
// The graph replaces one projection, B slice/concat/add chains, and their VJP
// with one synchronous submission per direction. Cache keys contain every
// shape component; host addresses are copied into pooled shared buffers.
#define PATCH_SEQUENCE_CACHE_CAP 16

typedef struct {
    __unsafe_unretained MPSGraphTensor* y;
} patch_sequence_nodes;

static patch_sequence_nodes build_patch_sequence_nodes(
    MPSGraph* g, MPSGraphTensor* Patches, MPSGraphTensor* Class,
    MPSGraphTensor* Pos, MPSGraphTensor* W, MPSGraphTensor* Bias,
    int rows, int patchDim, int dim, int batch, int patches, int seq) {
    MPSGraphTensor* projected = [g additionWithPrimaryTensor:
        [g matrixMultiplicationWithPrimaryTensor:Patches secondaryTensor:W name:nil]
                                            secondaryTensor:Bias name:nil];
    MPSGraphTensor* projected3 = [g reshapeTensor:projected
                                              withShape:@[@(batch), @(patches), @(dim)] name:nil];
    MPSGraphTensor* class3 = [g reshapeTensor:Class withShape:@[@1, @1, @(dim)] name:nil];
    MPSGraphTensor* classBatch = [g broadcastTensor:class3
                                               toShape:@[@(batch), @1, @(dim)] name:nil];
    MPSGraphTensor* packed = [g concatTensors:@[classBatch, projected3] dimension:1 name:nil];
    MPSGraphTensor* pos3 = [g reshapeTensor:Pos withShape:@[@1, @(seq), @(dim)] name:nil];
    MPSGraphTensor* posBatch = [g broadcastTensor:pos3
                                             toShape:@[@(batch), @(seq), @(dim)] name:nil];
    MPSGraphTensor* y3 = [g additionWithPrimaryTensor:packed secondaryTensor:posBatch name:nil];
    patch_sequence_nodes n = {
        .y = [g reshapeTensor:y3 withShape:@[@(batch * seq), @(dim)] name:nil],
    };
    return n;
}

static MPSGraph* gPatchSequenceFwdGraphs[PATCH_SEQUENCE_CACHE_CAP] = {nil};
static MPSGraphTensor* gPatchSequenceFwdInputs[PATCH_SEQUENCE_CACHE_CAP][5] = {{nil}};
static MPSGraphTensor* gPatchSequenceFwdOutputs[PATCH_SEQUENCE_CACHE_CAP] = {nil};
static int gPatchSequenceFwdSigs[PATCH_SEQUENCE_CACHE_CAP][4] = {{0}};
static int gPatchSequenceFwdValid[PATCH_SEQUENCE_CACHE_CAP] = {0};
static int gPatchSequenceFwdNext = 0;

static MPSGraph* gPatchSequenceBwdGraphs[PATCH_SEQUENCE_CACHE_CAP] = {nil};
static MPSGraphTensor* gPatchSequenceBwdInputs[PATCH_SEQUENCE_CACHE_CAP][3] = {{nil}};
static MPSGraphTensor* gPatchSequenceBwdOutputs[PATCH_SEQUENCE_CACHE_CAP][5] = {{nil}};
static int gPatchSequenceBwdSigs[PATCH_SEQUENCE_CACHE_CAP][4] = {{0}};
static int gPatchSequenceBwdValid[PATCH_SEQUENCE_CACHE_CAP] = {0};
static int gPatchSequenceBwdNext = 0;

static int ensure_patch_sequence_forward_graph(
    int rows, int patchDim, int dim, int batch, int patches, int seq) {
    int sig[4] = {batch, patches, patchDim, dim};
    for (int i = 0; i < PATCH_SEQUENCE_CACHE_CAP; i++)
        if (gPatchSequenceFwdValid[i] &&
            memcmp(sig, gPatchSequenceFwdSigs[i], sizeof(sig)) == 0) return i;
    @autoreleasepool {
        MPSGraph* g = [MPSGraph new];
        MPSGraphTensor* Patches = [g placeholderWithShape:@[@(rows), @(patchDim)] dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor* Class = [g placeholderWithShape:@[@1, @(dim)] dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor* Pos = [g placeholderWithShape:@[@(seq), @(dim)] dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor* W = [g placeholderWithShape:@[@(patchDim), @(dim)] dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor* Bias = [g placeholderWithShape:@[@(dim)] dataType:MPSDataTypeFloat32 name:nil];
        patch_sequence_nodes n = build_patch_sequence_nodes(
            g, Patches, Class, Pos, W, Bias, rows, patchDim, dim, batch, patches, seq);
        if (!n.y) return -20;
        int slot = gPatchSequenceFwdNext;
        gPatchSequenceFwdGraphs[slot] = g;
        MPSGraphTensor* inputs[5] = {Patches, Class, Pos, W, Bias};
        for (int i = 0; i < 5; i++) gPatchSequenceFwdInputs[slot][i] = inputs[i];
        gPatchSequenceFwdOutputs[slot] = n.y;
        memcpy(gPatchSequenceFwdSigs[slot], sig, sizeof(sig));
        gPatchSequenceFwdValid[slot] = 1;
        gPatchSequenceFwdNext = (slot + 1) % PATCH_SEQUENCE_CACHE_CAP;
        return slot;
    }
}

static int ensure_patch_sequence_backward_graph(
    int rows, int patchDim, int dim, int batch, int patches, int seq) {
    int sig[4] = {batch, patches, patchDim, dim};
    for (int i = 0; i < PATCH_SEQUENCE_CACHE_CAP; i++)
        if (gPatchSequenceBwdValid[i] &&
            memcmp(sig, gPatchSequenceBwdSigs[i], sizeof(sig)) == 0) return i;
    @autoreleasepool {
        MPSGraph* g = [MPSGraph new];
        MPSGraphTensor* Patches = [g placeholderWithShape:@[@(rows), @(patchDim)] dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor* W = [g placeholderWithShape:@[@(patchDim), @(dim)] dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor* dY = [g placeholderWithShape:@[@(batch * seq), @(dim)] dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor* dY3 = [g reshapeTensor:dY withShape:@[@(batch), @(seq), @(dim)] name:nil];
        MPSGraphTensor* dClass3 = [g sliceTensor:dY3 dimension:1 start:0 length:1 name:nil];
        MPSGraphTensor* dClass = [g reshapeTensor:
            [g reductionSumWithTensor:dClass3 axis:0 name:nil] withShape:@[@1, @(dim)] name:nil];
        MPSGraphTensor* dPos = [g reshapeTensor:
            [g reductionSumWithTensor:dY3 axis:0 name:nil] withShape:@[@(seq), @(dim)] name:nil];
        MPSGraphTensor* dProjected3 = [g sliceTensor:dY3 dimension:1 start:1 length:patches name:nil];
        MPSGraphTensor* dProjected = [g reshapeTensor:dProjected3
                                                  withShape:@[@(rows), @(dim)] name:nil];
        MPSGraphTensor* WT = [g transposeTensor:W dimension:0 withDimension:1 name:nil];
        MPSGraphTensor* dPatches = [g matrixMultiplicationWithPrimaryTensor:dProjected
                                                            secondaryTensor:WT name:nil];
        MPSGraphTensor* patchesT = [g transposeTensor:Patches dimension:0 withDimension:1 name:nil];
        MPSGraphTensor* dW = [g matrixMultiplicationWithPrimaryTensor:patchesT
                                                      secondaryTensor:dProjected name:nil];
        MPSGraphTensor* dBias = [g reshapeTensor:
            [g reductionSumWithTensor:dProjected axis:0 name:nil] withShape:@[@(dim)] name:nil];
        MPSGraphTensor* outputs[5] = {
            dPatches, dClass, dPos, dW, dBias,
        };
        for (int i = 0; i < 5; i++) if (!outputs[i]) return -20;
        int slot = gPatchSequenceBwdNext;
        gPatchSequenceBwdGraphs[slot] = g;
        MPSGraphTensor* inputs[3] = {Patches, W, dY};
        for (int i = 0; i < 3; i++) gPatchSequenceBwdInputs[slot][i] = inputs[i];
        for (int i = 0; i < 5; i++) gPatchSequenceBwdOutputs[slot][i] = outputs[i];
        memcpy(gPatchSequenceBwdSigs[slot], sig, sizeof(sig));
        gPatchSequenceBwdValid[slot] = 1;
        gPatchSequenceBwdNext = (slot + 1) % PATCH_SEQUENCE_CACHE_CAP;
        return slot;
    }
}

int mtl_patch_embed_sequence_f32(
    const float* Patches, const float* Class, const float* Pos,
    const float* W, const float* Bias, float* Y,
    int rows, int patchDim, int dim, int batch, int patches, int seq) {
    if (ensure_init() != 0) return -1;
    if (!Patches || !Class || !Pos || !W || !Bias || !Y || rows != batch * patches ||
        seq != patches + 1 || rows <= 0 || patchDim <= 0 || dim <= 0 || batch <= 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        int slot = ensure_patch_sequence_forward_graph(rows, patchDim, dim, batch, patches, seq);
        if (slot < 0) return slot;
        size_t patchLen = (size_t)rows * patchDim * sizeof(float);
        size_t classLen = (size_t)dim * sizeof(float);
        size_t posLen = (size_t)seq * dim * sizeof(float);
        size_t weightLen = (size_t)patchDim * dim * sizeof(float);
        size_t outputLen = (size_t)batch * seq * dim * sizeof(float);
        const float* hostIn[5] = {Patches, Class, Pos, W, Bias};
        size_t lengths[5] = {patchLen, classLen, posLen, weightLen, classLen};
        NSArray<NSNumber*>* shapes[5] = {
            @[@(rows), @(patchDim)], @[@1, @(dim)], @[@(seq), @(dim)],
            @[@(patchDim), @(dim)], @[@(dim)],
        };
        id<MTLBuffer> in[5] = {nil};
        MPSGraphTensorData* data[5] = {nil};
        for (int i = 0; i < 5; i++) {
            in[i] = pool_in(hostIn[i], lengths[i]);
            if (!in[i]) return -2;
            data[i] = [[MPSGraphTensorData alloc] initWithMTLBuffer:in[i]
                                                             shape:shapes[i]
                                                          dataType:MPSDataTypeFloat32];
            if (!data[i]) return -2;
        }
        id<MTLBuffer> out = pool_buf(outputLen);
        if (!out) return -2;
        MPSGraphTensorData* outputData = [[MPSGraphTensorData alloc] initWithMTLBuffer:out
                                                                                shape:@[@(batch * seq), @(dim)]
                                                                             dataType:MPSDataTypeFloat32];
        if (!outputData) return -2;
        NSMutableDictionary* feeds = [NSMutableDictionary dictionaryWithCapacity:5];
        for (int i = 0; i < 5; i++) feeds[gPatchSequenceFwdInputs[slot][i]] = data[i];
        MPSCommandBuffer* cmd = [MPSCommandBuffer commandBufferFromCommandQueue:gQueue];
        if (!cmd) return -3;
        [gPatchSequenceFwdGraphs[slot] encodeToCommandBuffer:cmd feeds:feeds targetOperations:nil
                                           resultsDictionary:@{gPatchSequenceFwdOutputs[slot]:outputData}
                                         executionDescriptor:nil];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        memcpy(Y, out.contents, outputLen);
        return 0;
    }
}

int mtl_patch_embed_sequence_backward_f32(
    const float* Patches, const float* Class, const float* Pos,
    const float* W, const float* Bias, const float* dY,
    float* dPatches, float* dClass, float* dPos, float* dW, float* dBias,
    int rows, int patchDim, int dim, int batch, int patches, int seq) {
    if (ensure_init() != 0) return -1;
    if (!Patches || !Class || !Pos || !W || !Bias || !dY || !dPatches || !dClass ||
        !dPos || !dW || !dBias || rows != batch * patches || seq != patches + 1 ||
        rows <= 0 || patchDim <= 0 || dim <= 0 || batch <= 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        int slot = ensure_patch_sequence_backward_graph(rows, patchDim, dim, batch, patches, seq);
        if (slot < 0) return slot;
        size_t patchLen = (size_t)rows * patchDim * sizeof(float);
        size_t classLen = (size_t)dim * sizeof(float);
        size_t posLen = (size_t)seq * dim * sizeof(float);
        size_t weightLen = (size_t)patchDim * dim * sizeof(float);
        size_t outputLen = (size_t)batch * seq * dim * sizeof(float);
        const float* hostIn[3] = {Patches, W, dY};
        size_t inputLengths[3] = {patchLen, weightLen, outputLen};
        NSArray<NSNumber*>* inputShapes[3] = {
            @[@(rows), @(patchDim)], @[@(patchDim), @(dim)], @[@(batch * seq), @(dim)],
        };
        id<MTLBuffer> in[3] = {nil};
        MPSGraphTensorData* inputData[3] = {nil};
        for (int i = 0; i < 3; i++) {
            in[i] = pool_in(hostIn[i], inputLengths[i]);
            if (!in[i]) return -2;
            inputData[i] = [[MPSGraphTensorData alloc] initWithMTLBuffer:in[i]
                                                                  shape:inputShapes[i]
                                                               dataType:MPSDataTypeFloat32];
            if (!inputData[i]) return -2;
        }
        size_t outputLengths[5] = {patchLen, classLen, posLen, weightLen, classLen};
        NSArray<NSNumber*>* outputShapes[5] = {
            @[@(rows), @(patchDim)], @[@1, @(dim)], @[@(seq), @(dim)],
            @[@(patchDim), @(dim)], @[@(dim)],
        };
        id<MTLBuffer> out[5] = {nil};
        MPSGraphTensorData* outputData[5] = {nil};
        for (int i = 0; i < 5; i++) {
            out[i] = pool_buf(outputLengths[i]);
            if (!out[i]) return -2;
            outputData[i] = [[MPSGraphTensorData alloc] initWithMTLBuffer:out[i]
                                                                   shape:outputShapes[i]
                                                                dataType:MPSDataTypeFloat32];
            if (!outputData[i]) return -2;
        }
        NSMutableDictionary* feeds = [NSMutableDictionary dictionaryWithCapacity:3];
        NSMutableDictionary* results = [NSMutableDictionary dictionaryWithCapacity:5];
        for (int i = 0; i < 3; i++) feeds[gPatchSequenceBwdInputs[slot][i]] = inputData[i];
        for (int i = 0; i < 5; i++) results[gPatchSequenceBwdOutputs[slot][i]] = outputData[i];
        MPSCommandBuffer* cmd = [MPSCommandBuffer commandBufferFromCommandQueue:gQueue];
        if (!cmd) return -3;
        [gPatchSequenceBwdGraphs[slot] encodeToCommandBuffer:cmd feeds:feeds targetOperations:nil
                                           resultsDictionary:results executionDescriptor:nil];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        float* hostOut[5] = {dPatches, dClass, dPos, dW, dBias};
        for (int i = 0; i < 5; i++) memcpy(hostOut[i], out[i].contents, outputLengths[i]);
        return 0;
    }
}

// ---- Cached complete ViT objective and parameter-gradient graphs ---------
// This boundary keeps patch projection, all encoder activations, classification
// loss, and reverse-mode differentiation inside one MPSGraph submission.
#define VIT_OBJECTIVE_MAX_DEPTH 8
#define VIT_FORWARD_MAX_DEPTH 12
#define VIT_OBJECTIVE_MAX_PARAMS (8 + 12 * VIT_FORWARD_MAX_DEPTH)
#define VIT_OBJECTIVE_MAX_INPUTS (2 + VIT_OBJECTIVE_MAX_PARAMS + 3)
#define VIT_OBJECTIVE_MAX_OUTPUTS (1 + VIT_OBJECTIVE_MAX_PARAMS)
#define VIT_OBJECTIVE_CACHE_CAP 4

// Inference and training keep independent geometry slots. The inference
// graph builds just the classifier and its forward dependencies.
#define VIT_GRAPH_CACHE_SLOTS (3 * VIT_OBJECTIVE_CACHE_CAP)
static MPSGraph* gViTObjectiveGraphs[VIT_GRAPH_CACHE_SLOTS] = {nil};
static MPSGraphTensor* gViTObjectiveInputs[VIT_GRAPH_CACHE_SLOTS][VIT_OBJECTIVE_MAX_INPUTS] = {{nil}};
static MPSGraphTensor* gViTObjectiveOutputs[VIT_GRAPH_CACHE_SLOTS][VIT_OBJECTIVE_MAX_OUTPUTS] = {{nil}};
static int gViTObjectiveSigs[VIT_GRAPH_CACHE_SLOTS][9] = {{0}};
static int gViTObjectiveValid[VIT_GRAPH_CACHE_SLOTS] = {0};
static int gViTObjectiveNext[3] = {0, 0, 0};

static size_t vit_objective_param_length(
    int param, int depth, size_t dLen, size_t posLen, size_t patchWLen,
    size_t hLen, size_t aWLen, size_t fWLen, size_t headWLen, size_t classLen) {
    if (param == 0) return dLen;
    if (param == 1) return posLen;
    if (param == 2) return patchWLen;
    if (param == 3) return dLen;
    int final = 4 + 12 * depth;
    if (param < final)
        return pre_stack_length((param - 4) % 12, dLen, hLen, aWLen, fWLen);
    if (param == final || param == final + 1) return dLen;
    if (param == final + 2) return headWLen;
    return classLen;
}

static NSArray<NSNumber*>* vit_objective_param_shape(
    int param, int depth, int seq, int patchDim, int dim, int hidden, int classes) {
    if (param == 0) return @[@1, @(dim)];
    if (param == 1) return @[@(seq), @(dim)];
    if (param == 2) return @[@(patchDim), @(dim)];
    if (param == 3) return @[@(dim)];
    int final = 4 + 12 * depth;
    if (param < final) return pre_stack_shape((param - 4) % 12, dim, hidden);
    if (param == final || param == final + 1) return @[@(dim)];
    if (param == final + 2) return @[@(dim), @(classes)];
    return @[@(classes)];
}

static MPSGraphTensor* vit_objective_param_placeholder(
    MPSGraph* g, int param, int depth, int seq, int patchDim,
    int dim, int hidden, int classes) {
    return [g placeholderWithShape:
        vit_objective_param_shape(param, depth, seq, patchDim, dim, hidden, classes)
                         dataType:MPSDataTypeFloat32 name:nil];
}

static int ensure_vit_objective_graph(
    int depth, int batch, int patches, int patchDim,
    int dim, int hidden, int heads, int classes, bool training, bool packedQKV, bool classTail) {
    int sig[9] = {depth, batch, patches, patchDim, dim, hidden, heads, classes, classTail};
    int mode = training ? 0 : (packedQKV ? 2 : 1);
    int firstSlot = mode * VIT_OBJECTIVE_CACHE_CAP;
    for (int i = firstSlot; i < firstSlot + VIT_OBJECTIVE_CACHE_CAP; i++)
        if (gViTObjectiveValid[i] &&
            memcmp(sig, gViTObjectiveSigs[i], sizeof(sig)) == 0) return i;
    @autoreleasepool {
        int seq = patches + 1;
        int patchRows = batch * patches;
        int rows = batch * seq;
        int paramCount = 8 + 12 * depth;
        int epsIndex = 2 + paramCount;
        MPSGraph* g = [MPSGraph new];
        MPSGraphTensor* inputs[VIT_OBJECTIVE_MAX_INPUTS] = {nil};
        MPSGraphTensor* outputs[VIT_OBJECTIVE_MAX_OUTPUTS] = {nil};
        inputs[0] = [g placeholderWithShape:@[@(patchRows), @(patchDim)]
                                   dataType:MPSDataTypeFloat32 name:nil];
        if (training) {
            inputs[1] = [g placeholderWithShape:@[@(batch)]
                                       dataType:MPSDataTypeFloat32 name:nil];
        }
        for (int param = 0; param < paramCount; param++) {
            int local = param >= 4 && param < 4+12*depth ? (param-4)%12 : -1;
            if (packedQKV && (local == 3 || local == 4)) continue;
            if (packedQKV && local == 2) {
                inputs[2 + param] = [g placeholderWithShape:@[@(dim), @(3*dim)]
                                                    dataType:MPSDataTypeFloat32 name:nil];
            } else {
                inputs[2 + param] = vit_objective_param_placeholder(
                    g, param, depth, seq, patchDim, dim, hidden, classes);
            }
        }
        inputs[epsIndex] = [g placeholderWithShape:@[@1]
                                         dataType:MPSDataTypeFloat32 name:nil];
        inputs[epsIndex + 1] = [g placeholderWithShape:@[@1]
                                             dataType:MPSDataTypeFloat32 name:nil];
        inputs[epsIndex + 2] = [g placeholderWithShape:@[@1]
                                             dataType:MPSDataTypeFloat32 name:nil];

        patch_sequence_nodes patch = build_patch_sequence_nodes(
            g, inputs[0], inputs[2], inputs[3], inputs[4], inputs[5],
            patchRows, patchDim, dim, batch, patches, seq);
        prenorm_attention_nodes attention[VIT_FORWARD_MAX_DEPTH];
        prenorm_ffn_nodes ffn[VIT_FORWARD_MAX_DEPTH];
        MPSGraphTensor* h = patch.y;
        for (int block = 0; block < depth; block++) {
            int p = 2 + 4 + 12 * block;
            // The classifier consumes only the class token. The last inference
            // block still reads every key and value, but needs one query per image.
            bool classOnly = classTail && block == depth - 1;
            attention[block] = build_prenorm_attention_nodes_mode(
                g, h, inputs[p], inputs[p + 1], inputs[p + 2], inputs[p + 3],
                inputs[p + 4], inputs[p + 5], inputs[epsIndex],
                rows, dim, batch, seq, heads, nil, packedQKV, classOnly);
            ffn[block] = build_prenorm_ffn_nodes(
                g, attention[block].y, inputs[p + 6], inputs[p + 7], inputs[p + 8],
                inputs[p + 9], inputs[p + 10], inputs[p + 11], inputs[epsIndex + 1]);
            if (!attention[block].y || !ffn[block].y) return -20;
            h = ffn[block].y;
        }
        int final = 2 + 4 + 12 * depth;
        sequence_classifier_nodes classifier = build_sequence_classifier_nodes(
            g, h, inputs[final], inputs[final + 1], inputs[final + 2],
            inputs[final + 3], inputs[epsIndex + 2],
            classTail ? batch : rows, dim, classes, batch, classTail ? 1 : seq);
        if (training) {
            MPSGraphTensor* targetIndices = [g castTensor:inputs[1]
                                                    toType:MPSDataTypeInt32 name:nil];
            MPSGraphTensor* labels = [g oneHotWithIndicesTensor:targetIndices
                                                         depth:(NSUInteger)classes axis:1
                                                      dataType:MPSDataTypeFloat32
                                                       onValue:1.0 offValue:0.0 name:nil];
            MPSGraphTensor* loss = [g softMaxCrossEntropyWithSourceTensor:classifier.y
                                                             labelsTensor:labels axis:1
                                                            reductionType:MPSGraphLossReductionTypeMean
                                                                     name:nil];
            outputs[0] = [g reshapeTensor:loss withShape:@[@1] name:nil];

            // MPSGraph automatic differentiation supports the compact classifier
            // subgraph, but not the class-token broadcast/concat path. Stop at the
            // encoder output, then apply the already exact explicit block and
            // patch VJPs while staying inside this same graph and submission.
            NSArray<MPSGraphTensor*>* classifierWrt = @[
                h, inputs[final], inputs[final + 1], inputs[final + 2], inputs[final + 3],
            ];
            NSDictionary<MPSGraphTensor*, MPSGraphTensor*>* classifierGradients =
                [g gradientForPrimaryTensor:loss withTensors:classifierWrt name:nil];
            int finalParam = 4 + 12 * depth;
            MPSGraphTensor* upstream = classifierGradients[h];
            for (int local = 0; local < 4; local++)
                outputs[1 + finalParam + local] = classifierGradients[inputs[final + local]];

            for (int block = depth - 1; block >= 0; block--) {
                int p = 2 + 4 + 12 * block;
                int out = 1 + 4 + 12 * block;
                prenorm_ffn_backward_nodes ffnBackward = build_prenorm_ffn_backward_nodes(
                    g, ffn[block], inputs[p + 6], inputs[p + 8], inputs[p + 10],
                    upstream, dim, hidden);
                prenorm_attention_backward_nodes attentionBackward = build_prenorm_attention_backward_nodes(
                    g, attention[block], inputs[p], inputs[p + 2], inputs[p + 3],
                    inputs[p + 4], inputs[p + 5], ffnBackward.dX,
                    rows, dim, batch, seq, heads);
                outputs[out] = attentionBackward.dGamma;
                outputs[out + 1] = attentionBackward.dBeta;
                outputs[out + 2] = attentionBackward.dWq;
                outputs[out + 3] = attentionBackward.dWk;
                outputs[out + 4] = attentionBackward.dWv;
                outputs[out + 5] = attentionBackward.dWo;
                outputs[out + 6] = ffnBackward.dGamma;
                outputs[out + 7] = ffnBackward.dBeta;
                outputs[out + 8] = ffnBackward.dW1;
                outputs[out + 9] = ffnBackward.dB1;
                outputs[out + 10] = ffnBackward.dW2;
                outputs[out + 11] = ffnBackward.dB2;
                upstream = attentionBackward.dX;
            }

            MPSGraphTensor* dY3 = [g reshapeTensor:upstream
                                               withShape:@[@(batch), @(seq), @(dim)] name:nil];
            MPSGraphTensor* dClass3 = [g sliceTensor:dY3 dimension:1 start:0 length:1 name:nil];
            outputs[1] = [g reshapeTensor:[g reductionSumWithTensor:dClass3 axis:0 name:nil]
                                withShape:@[@1, @(dim)] name:nil];
            outputs[2] = [g reshapeTensor:[g reductionSumWithTensor:dY3 axis:0 name:nil]
                                withShape:@[@(seq), @(dim)] name:nil];
            MPSGraphTensor* dProjected3 = [g sliceTensor:dY3
                                                dimension:1 start:1 length:patches name:nil];
            MPSGraphTensor* dProjected = [g reshapeTensor:dProjected3
                                                   withShape:@[@(patchRows), @(dim)] name:nil];
            MPSGraphTensor* patchesT = [g transposeTensor:inputs[0]
                                                  dimension:0 withDimension:1 name:nil];
            outputs[3] = [g matrixMultiplicationWithPrimaryTensor:patchesT
                                                   secondaryTensor:dProjected name:nil];
            outputs[4] = [g reshapeTensor:[g reductionSumWithTensor:dProjected axis:0 name:nil]
                                withShape:@[@(dim)] name:nil];
        } else {
            outputs[0] = classifier.y;
        }
        if (!g || !patch.y || !classifier.y || !outputs[0]) return -20;
        int outputCount = training ? 1 + paramCount : 1;
        for (int i = 0; i < outputCount; i++) if (!outputs[i]) return -20;

        int slot = firstSlot + gViTObjectiveNext[mode];
        for (int i = 0; i < VIT_OBJECTIVE_MAX_INPUTS; i++)
            gViTObjectiveInputs[slot][i] = nil;
        for (int i = 0; i < VIT_OBJECTIVE_MAX_OUTPUTS; i++)
            gViTObjectiveOutputs[slot][i] = nil;
        gViTObjectiveGraphs[slot] = g;
        for (int i = 0; i < epsIndex + 3; i++) gViTObjectiveInputs[slot][i] = inputs[i];
        for (int i = 0; i < outputCount; i++) gViTObjectiveOutputs[slot][i] = outputs[i];
        memcpy(gViTObjectiveSigs[slot], sig, sizeof(sig));
        gViTObjectiveValid[slot] = 1;
        gViTObjectiveNext[mode] = (gViTObjectiveNext[mode] + 1) % VIT_OBJECTIVE_CACHE_CAP;
        return slot;
    }
}

static const size_t kObjectiveParallelCopyBytes = (size_t)16 << 20;
static void copy_objective_tensors(void* const* dst, const void* const* src,
                                   const size_t* lengths, int count);

static int mtl_vit_graph_f32(
    const uintptr_t* inputs, const uintptr_t* outputs,
    int depth, int batch, int patches, int patchDim,
    int dim, int hidden, int heads, int classes,
    float eps1, float eps2, float finalEps, bool training) {
    if (ensure_init() != 0) return -1;
    if (!inputs || !outputs || depth < 1 || depth > (training ? VIT_OBJECTIVE_MAX_DEPTH : VIT_FORWARD_MAX_DEPTH) ||
        batch <= 0 || patches <= 0 || patchDim <= 0 || dim <= 0 || hidden <= 0 ||
        heads <= 0 || dim % heads != 0 || classes <= 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        int slot = ensure_vit_objective_graph(
            depth, batch, patches, patchDim, dim, hidden, heads, classes, training, false, false);
        if (slot < 0) return slot;
        int seq = patches + 1;
        int paramCount = 8 + 12 * depth;
        int hostInputCount = 2 + paramCount;
        int epsIndex = hostInputCount;
        int graphInputCount = epsIndex + 3;
        int outputCount = training ? 1 + paramCount : 1;
        size_t dLen = (size_t)dim * sizeof(float);
        size_t posLen = (size_t)seq * dim * sizeof(float);
        size_t patchWLen = (size_t)patchDim * dim * sizeof(float);
        size_t hLen = (size_t)hidden * sizeof(float);
        size_t aWLen = (size_t)dim * dim * sizeof(float);
        size_t fWLen = (size_t)dim * hidden * sizeof(float);
        size_t headWLen = (size_t)dim * classes * sizeof(float);
        size_t classLen = (size_t)classes * sizeof(float);

        const float* hostIn[VIT_OBJECTIVE_MAX_INPUTS] = {nil};
        size_t inputLengths[VIT_OBJECTIVE_MAX_INPUTS] = {0};
        NSArray<NSNumber*>* inputShapes[VIT_OBJECTIVE_MAX_INPUTS] = {nil};
        hostIn[0] = (const float*)(uintptr_t)inputs[0];
        inputLengths[0] = (size_t)batch * patches * patchDim * sizeof(float);
        inputShapes[0] = @[@(batch * patches), @(patchDim)];
        hostIn[1] = (const float*)(uintptr_t)inputs[1];
        inputLengths[1] = (size_t)batch * sizeof(float);
        inputShapes[1] = @[@(batch)];
        for (int param = 0; param < paramCount; param++) {
            int i = 2 + param;
            hostIn[i] = (const float*)(uintptr_t)inputs[i];
            inputLengths[i] = vit_objective_param_length(
                param, depth, dLen, posLen, patchWLen, hLen,
                aWLen, fWLen, headWLen, classLen);
            inputShapes[i] = vit_objective_param_shape(
                param, depth, seq, patchDim, dim, hidden, classes);
        }
        hostIn[epsIndex] = &eps1;
        hostIn[epsIndex + 1] = &eps2;
        hostIn[epsIndex + 2] = &finalEps;
        for (int i = epsIndex; i < graphInputCount; i++) {
            inputLengths[i] = sizeof(float);
            inputShapes[i] = @[@1];
        }

        size_t uploadBytes = 0;
        if (!training) {
            for (int i = 0; i < graphInputCount; i++) {
                if (hostIn[i]) uploadBytes += inputLengths[i];
            }
        }
        bool parallelUpload = uploadBytes >= kObjectiveParallelCopyBytes;
        void* uploadDst[VIT_OBJECTIVE_MAX_INPUTS];
        const void* uploadSrc[VIT_OBJECTIVE_MAX_INPUTS];
        size_t uploadLengths[VIT_OBJECTIVE_MAX_INPUTS];
        int uploadCount = 0;

        id<MTLBuffer> in[VIT_OBJECTIVE_MAX_INPUTS] = {nil};
        MPSGraphTensorData* inputData[VIT_OBJECTIVE_MAX_INPUTS] = {nil};
        for (int i = 0; i < graphInputCount; i++) {
            if (i == 1 && !training) continue;
            if (!hostIn[i]) return -6;
            in[i] = parallelUpload ? pool_buf(inputLengths[i]) : pool_in(hostIn[i], inputLengths[i]);
            if (!in[i]) return -2;
            if (parallelUpload) {
                uploadDst[uploadCount] = in[i].contents;
                uploadSrc[uploadCount] = hostIn[i];
                uploadLengths[uploadCount++] = inputLengths[i];
            }
            inputData[i] = [[MPSGraphTensorData alloc] initWithMTLBuffer:in[i]
                                                                  shape:inputShapes[i]
                                                               dataType:MPSDataTypeFloat32];
            if (!inputData[i]) return -2;
        }

        if (parallelUpload) {
            // The Go forward call pins these buffers until submission completes.
            copy_objective_tensors(uploadDst, uploadSrc, uploadLengths, uploadCount);
        }

        size_t outputLengths[VIT_OBJECTIVE_MAX_OUTPUTS] = {0};
        NSArray<NSNumber*>* outputShapes[VIT_OBJECTIVE_MAX_OUTPUTS] = {nil};
        if (training) {
            outputLengths[0] = sizeof(float);
            outputShapes[0] = @[@1];
            for (int param = 0; param < paramCount; param++) {
                outputLengths[1 + param] = vit_objective_param_length(
                    param, depth, dLen, posLen, patchWLen, hLen,
                    aWLen, fWLen, headWLen, classLen);
                outputShapes[1 + param] = vit_objective_param_shape(
                    param, depth, seq, patchDim, dim, hidden, classes);
            }
        } else {
            outputLengths[0] = (size_t)batch * classes * sizeof(float);
            outputShapes[0] = @[@(batch), @(classes)];
        }
        id<MTLBuffer> out[VIT_OBJECTIVE_MAX_OUTPUTS] = {nil};
        MPSGraphTensorData* outputData[VIT_OBJECTIVE_MAX_OUTPUTS] = {nil};
        for (int i = 0; i < outputCount; i++) {
            if (!outputs[i]) return -6;
            out[i] = pool_buf(outputLengths[i]);
            if (!out[i]) return -2;
            outputData[i] = [[MPSGraphTensorData alloc] initWithMTLBuffer:out[i]
                                                                   shape:outputShapes[i]
                                                                dataType:MPSDataTypeFloat32];
            if (!outputData[i]) return -2;
        }
        NSMutableDictionary* feeds = [NSMutableDictionary dictionaryWithCapacity:graphInputCount];
        NSMutableDictionary* results = [NSMutableDictionary dictionaryWithCapacity:outputCount];
        for (int i = 0; i < graphInputCount; i++) {
            if (inputData[i]) feeds[gViTObjectiveInputs[slot][i]] = inputData[i];
        }
        for (int i = 0; i < outputCount; i++)
            results[gViTObjectiveOutputs[slot][i]] = outputData[i];
        MPSCommandBuffer* cmd = [MPSCommandBuffer commandBufferFromCommandQueue:gQueue];
        if (!cmd) return -3;
        [gViTObjectiveGraphs[slot] encodeToCommandBuffer:cmd feeds:feeds targetOperations:nil
                                       resultsDictionary:results executionDescriptor:nil];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        for (int i = 0; i < outputCount; i++)
            memcpy((float*)(uintptr_t)outputs[i], out[i].contents, outputLengths[i]);
        return 0;
    }
}

int mtl_vit_loss_and_grad_f32(
    const uintptr_t* inputs, const uintptr_t* outputs,
    int depth, int batch, int patches, int patchDim,
    int dim, int hidden, int heads, int classes,
    float eps1, float eps2, float finalEps) {
    return mtl_vit_graph_f32(inputs, outputs, depth, batch, patches, patchDim,
                            dim, hidden, heads, classes, eps1, eps2, finalEps, true);
}

int mtl_vit_forward_f32(
    const uintptr_t* inputs, uintptr_t output,
    int depth, int batch, int patches, int patchDim,
    int dim, int hidden, int heads, int classes,
    float eps1, float eps2, float finalEps) {
    return mtl_vit_graph_f32(inputs, &output, depth, batch, patches, patchDim,
                            dim, hidden, heads, classes, eps1, eps2, finalEps, false);
}

@interface GOAIViTInferenceSession : NSObject
@property(nonatomic, strong) MPSGraph* graph;
@property(nonatomic, strong) NSDictionary* feeds;
@property(nonatomic, strong) NSDictionary* results;
@property(nonatomic, strong) id<MTLBuffer> patches;
@property(nonatomic, strong) id<MTLBuffer> logits;
@property(nonatomic) size_t patchBytes;
@property(nonatomic) size_t logitBytes;
@end

@implementation GOAIViTInferenceSession
@end

static bool vit_inference_packs_qkv(int batch, int dim) {
#if defined(__arm64__)
    // Measured Apple Silicon range for the packed resident projection.
    return (dim == 128 || dim == 192) && batch <= 512 / dim;
#else
    return false;
#endif
}

// A single [dim, 3*dim] projection holds the three host matrices side by side.
static id<MTLBuffer> new_packed_qkv_buffer(const uintptr_t* matrices, int dim) {
    size_t rowBytes = (size_t)dim * sizeof(float);
    id<MTLBuffer> buffer = [gDevice newBufferWithLength:3 * rowBytes * dim options:MTLResourceStorageModeShared];
    if (!buffer) return nil;
    float* packed = buffer.contents;
    for (int row = 0; row < dim; row++) {
        for (int part = 0; part < 3; part++) {
            const float* src = (const float*)matrices[part];
            memcpy(packed + ((size_t)row * 3 + part) * dim, src + (size_t)row * dim, rowBytes);
        }
    }
    return buffer;
}

uintptr_t mtl_vit_inference_session_new(
    const uintptr_t* inputs, int depth, int batch, int patches, int patchDim,
    int dim, int hidden, int heads, int classes, float eps1, float eps2, float finalEps, int* status) {
    if (!status) return 0;
    *status = ensure_init();
    if (*status != 0) return 0;
    if (!inputs || depth < 1 || depth > VIT_FORWARD_MAX_DEPTH ||
        batch <= 0 || patches <= 0 || patchDim <= 0 || dim <= 0 || hidden <= 0 ||
        heads <= 0 || dim % heads != 0 || classes <= 0) {
        *status = -6;
        return 0;
    }
    OP_BEGIN;
    @autoreleasepool {
        bool packedQKV = vit_inference_packs_qkv(batch, dim);
        bool classTail = false;
#if defined(__arm64__)
        // The small class-only matmul pays for its extra slices on this shape.
        classTail = batch >= 2 && batch <= 4 && patches == 196 && dim == 192 && hidden == 4*dim;
#endif
        int slot = ensure_vit_objective_graph(
            depth, batch, patches, patchDim, dim, hidden, heads, classes, false, packedQKV, classTail);
        if (slot < 0) {
            *status = slot;
            return 0;
        }
        GOAIViTInferenceSession* session = [GOAIViTInferenceSession new];
        session.graph = gViTObjectiveGraphs[slot];
        session.patchBytes = (size_t)batch * patches * patchDim * sizeof(float);
        session.logitBytes = (size_t)batch * classes * sizeof(float);
        session.patches = [gDevice newBufferWithLength:session.patchBytes options:MTLResourceStorageModeShared];
        session.logits = [gDevice newBufferWithLength:session.logitBytes options:MTLResourceStorageModeShared];
        *status = -2;
        if (!session.patches || !session.logits) return 0;

        int epsIndex = 2 + 8 + 12 * depth;
        float eps[3] = {eps1, eps2, finalEps};
        NSMutableDictionary* feeds = [NSMutableDictionary dictionaryWithCapacity:epsIndex+3];
        for (int i = 0; i < epsIndex+3; ++i) {
            MPSGraphTensor* node = gViTObjectiveInputs[slot][i];
            if (!node) continue;
            NSArray<NSNumber*>* shape = node.shape;
            id<MTLBuffer> buffer = session.patches;
            if (i != 0) {
                size_t length = sizeof(float);
                for (NSNumber* axis in shape) length *= axis.unsignedLongLongValue;
                const void* src = i < epsIndex ? (const void*)inputs[i] : &eps[i-epsIndex];
                if (!src) {
                    *status = -6;
                    return 0;
                }
                bool projection = i >= 6 && i < 6+12*depth && (i-6)%12 == 2;
                if (packedQKV && projection) {
                    if (!inputs[i+1] || !inputs[i+2]) return 0;
                    buffer = new_packed_qkv_buffer(inputs+i, dim);
                } else {
                    buffer = [gDevice newBufferWithBytes:src length:length options:MTLResourceStorageModeShared];
                }
            }
            if (!buffer) return 0;
            MPSGraphTensorData* data = [[MPSGraphTensorData alloc] initWithMTLBuffer:buffer
                shape:shape dataType:MPSDataTypeFloat32];
            if (!data) return 0;
            feeds[node] = data;
        }
        MPSGraphTensor* logits = gViTObjectiveOutputs[slot][0];
        MPSGraphTensorData* result = [[MPSGraphTensorData alloc] initWithMTLBuffer:session.logits
            shape:logits.shape dataType:MPSDataTypeFloat32];
        if (!result) return 0;
        session.feeds = feeds;
        session.results = @{logits:result};
        *status = 0;
        return (uintptr_t)CFBridgingRetain(session);
    }
}

int mtl_vit_inference_session_forward(uintptr_t handle, const float* patches, float* output) {
    if (!handle || !patches || !output) return -6;
    OP_BEGIN;
    @autoreleasepool {
        GOAIViTInferenceSession* session = (__bridge GOAIViTInferenceSession*)(void*)handle;
        memcpy(session.patches.contents, patches, session.patchBytes);
        MPSCommandBuffer* cmd = [MPSCommandBuffer commandBufferFromCommandQueue:gQueue];
        if (!cmd) return -3;
        [session.graph encodeToCommandBuffer:cmd feeds:session.feeds targetOperations:nil
                           resultsDictionary:session.results executionDescriptor:nil];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        memcpy(output, session.logits.contents, session.logitBytes);
        return 0;
    }
}

void mtl_vit_inference_session_close(uintptr_t handle) {
    if (handle) CFRelease((CFTypeRef)(void*)handle);
}

// ---- Cached complete causal GPT objective and parameter-gradient graphs ---
#define GPT_OBJECTIVE_MAX_DEPTH 8
#define GPT_OBJECTIVE_MAX_PARAMS (5 + 12 * GPT_OBJECTIVE_MAX_DEPTH)
#define GPT_OBJECTIVE_MAX_INPUTS (2 + GPT_OBJECTIVE_MAX_PARAMS + 3)
// After loss and the dense gradients, two optional outputs expose the compact token gradient.
#define GPT_OBJECTIVE_MAX_OUTPUTS (3 + GPT_OBJECTIVE_MAX_PARAMS)
#define GPT_OBJECTIVE_CACHE_CAP 2

static MPSGraph* gGPTObjectiveGraphs[GPT_OBJECTIVE_CACHE_CAP] = {nil};
static MPSGraphTensor* gGPTObjectiveInputs[GPT_OBJECTIVE_CACHE_CAP][GPT_OBJECTIVE_MAX_INPUTS] = {{nil}};
static MPSGraphTensor* gGPTObjectiveOutputs[GPT_OBJECTIVE_CACHE_CAP][GPT_OBJECTIVE_MAX_OUTPUTS] = {{nil}};
static int gGPTObjectiveSigs[GPT_OBJECTIVE_CACHE_CAP][9] = {{0}};
static int gGPTObjectiveValid[GPT_OBJECTIVE_CACHE_CAP] = {0};
static int gGPTObjectiveNext = 0;

static size_t gpt_objective_param_length(
    int param, int depth, size_t tokLen, size_t posLen, size_t dLen,
    size_t hLen, size_t aWLen, size_t fWLen, size_t headLen) {
    if (param == 0) return tokLen;
    if (param == 1) return posLen;
    int final = 2 + 12 * depth;
    if (param < final)
        return pre_stack_length((param - 2) % 12, dLen, hLen, aWLen, fWLen);
    if (param == final || param == final + 1) return dLen;
    if (param == final + 2) return headLen;
    return 0;
}

static NSArray<NSNumber*>* gpt_objective_param_shape(
    int param, int depth, int ctx, int vocab, int dim, int hidden) {
    if (param == 0) return @[@(vocab), @(dim)];
    if (param == 1) return @[@(ctx), @(dim)];
    int final = 2 + 12 * depth;
    if (param < final) return pre_stack_shape((param - 2) % 12, dim, hidden);
    if (param == final || param == final + 1) return @[@(dim)];
    if (param == final + 2) return @[@(dim), @(vocab)];
    return nil;
}

static MPSGraphTensor* gpt_causal_score_bias(MPSGraph* g, int seq) {
    size_t n = (size_t)seq * seq;
    float* mask = (float*)malloc(n * sizeof(float));
    if (!mask) return nil;
    for (int i = 0; i < seq; i++)
        for (int j = 0; j < seq; j++)
            mask[(size_t)i * seq + j] = (j <= i) ? 0.0f : -1.0e30f;
    NSData* data = [NSData dataWithBytes:mask length:n * sizeof(float)];
    free(mask);
    if (!data) return nil;
    return [g constantWithData:data shape:@[@1, @1, @(seq), @(seq)]
                     dataType:MPSDataTypeFloat32];
}

// Logical GPT parameter order is token/position, then twelve entries per block.
// Q, K, V occupy local positions 2, 3, 4.
static int gpt_qkv_part(int param, int depth) {
    if (param < 2 || param >= 2 + 12*depth) return -1;
    int part = (param-2)%12 - 2;
    return part >= 0 && part < 3 ? part : -1;
}

static int ensure_gpt_objective_graph(
    int depth, int seq, int ctx, int vocab, int dim, int hidden, int heads, bool packedQKV, bool shortTokenGradient) {
    int sig[9] = {depth, seq, ctx, vocab, dim, hidden, heads, packedQKV, shortTokenGradient};
    for (int i = 0; i < GPT_OBJECTIVE_CACHE_CAP; i++)
        if (gGPTObjectiveValid[i] && memcmp(sig, gGPTObjectiveSigs[i], sizeof(sig)) == 0)
            return i;
    @autoreleasepool {
        MPSGraph* g = [MPSGraph new];
        MPSGraphTensor* inputs[GPT_OBJECTIVE_MAX_INPUTS] = {nil};
        MPSGraphTensor* outputs[GPT_OBJECTIVE_MAX_OUTPUTS] = {nil};
        int paramCount = 5 + 12 * depth;
        int epsIndex = 2 + paramCount;
        inputs[0] = [g placeholderWithShape:@[@(seq)] dataType:MPSDataTypeFloat32 name:@"gpt_tokens"];
        inputs[1] = [g placeholderWithShape:@[@(seq)] dataType:MPSDataTypeFloat32 name:@"gpt_targets"];
        for (int param = 0; param < paramCount; param++) {
            int part = gpt_qkv_part(param, depth);
            if (packedQKV && part > 0) continue;
            NSArray<NSNumber*>* shape = packedQKV && part == 0 ? @[@(dim), @(3*dim)] :
                gpt_objective_param_shape(param, depth, ctx, vocab, dim, hidden);
            inputs[2 + param] = [g placeholderWithShape:shape dataType:MPSDataTypeFloat32 name:nil];
        }
        inputs[epsIndex] = [g placeholderWithShape:@[@1] dataType:MPSDataTypeFloat32 name:@"gpt_eps1"];
        inputs[epsIndex + 1] = [g placeholderWithShape:@[@1] dataType:MPSDataTypeFloat32 name:@"gpt_eps2"];
        inputs[epsIndex + 2] = [g placeholderWithShape:@[@1] dataType:MPSDataTypeFloat32 name:@"gpt_final_eps"];

        MPSGraphTensor* tokenIndices = [g castTensor:inputs[0] toType:MPSDataTypeInt32 name:nil];
        MPSGraphTensor* tokenRows = [g gatherWithUpdatesTensor:inputs[2]
                                                     indicesTensor:tokenIndices
                                                              axis:0 batchDimensions:0 name:nil];
        MPSGraphTensor* positionRows = [g sliceTensor:inputs[3] dimension:0 start:0 length:seq name:nil];
        MPSGraphTensor* h = [g additionWithPrimaryTensor:tokenRows secondaryTensor:positionRows name:nil];
        MPSGraphTensor* causalBias = gpt_causal_score_bias(g, seq);
        if (!g || !tokenRows || !positionRows || !h || !causalBias) return -20;

        prenorm_attention_nodes attention[GPT_OBJECTIVE_MAX_DEPTH];
        prenorm_ffn_nodes ffn[GPT_OBJECTIVE_MAX_DEPTH];
        for (int block = 0; block < depth; block++) {
            int p = 4 + 12 * block;
            attention[block] = build_prenorm_attention_nodes_mode(
                g, h, inputs[p], inputs[p + 1], inputs[p + 2], inputs[p + 3],
                inputs[p + 4], inputs[p + 5], inputs[epsIndex],
                seq, dim, 1, seq, heads, causalBias, packedQKV, false);
            ffn[block] = build_prenorm_ffn_nodes(
                g, attention[block].y, inputs[p + 6], inputs[p + 7], inputs[p + 8],
                inputs[p + 9], inputs[p + 10], inputs[p + 11], inputs[epsIndex + 1]);
            if (!attention[block].y || !ffn[block].y) return -20;
            h = ffn[block].y;
        }

        int finalParam = 2 + 12 * depth;
        int final = 2 + finalParam;
        MPSGraphTensor* mean = [g meanOfTensor:h axes:@[@1] name:nil];
        MPSGraphTensor* centered = [g subtractionWithPrimaryTensor:h secondaryTensor:mean name:nil];
        MPSGraphTensor* variance = [g meanOfTensor:[g squareWithTensor:centered name:nil]
                                             axes:@[@1] name:nil];
        MPSGraphTensor* one = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor* inv = [g divisionWithPrimaryTensor:one secondaryTensor:
                                 [g squareRootWithTensor:
                                    [g additionWithPrimaryTensor:variance
                                                  secondaryTensor:inputs[epsIndex + 2] name:nil]
                                                      name:nil]
                                                    name:nil];
        MPSGraphTensor* xhat = [g multiplicationWithPrimaryTensor:centered secondaryTensor:inv name:nil];
        MPSGraphTensor* norm = [g additionWithPrimaryTensor:
                                  [g multiplicationWithPrimaryTensor:xhat
                                                       secondaryTensor:inputs[final] name:nil]
                                              secondaryTensor:inputs[final + 1] name:nil];
        MPSGraphTensor* logits = [g matrixMultiplicationWithPrimaryTensor:norm
                                                          secondaryTensor:inputs[final + 2] name:nil];
        MPSGraphTensor* targetIndices = [g castTensor:inputs[1] toType:MPSDataTypeInt32 name:nil];
        MPSGraphTensor *labels, *probabilities, *loss;
        // The large-vocabulary loss shares shifted exponentials with the softmax gradient.
        if (seq >= 64 && vocab >= 8192 && (uint64_t)seq * vocab >= (1u << 21)) {
            MPSGraphTensor* targets = [g reshapeTensor:targetIndices withShape:@[@(seq), @1] name:nil];
            MPSGraphTensor* classes = [g coordinateAlongAxis:1 withShape:@[@1, @(vocab)] name:nil];
            labels = [g castTensor:[g equalWithPrimaryTensor:targets secondaryTensor:classes name:nil]
                            toType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor* peak = [g reductionMaximumWithTensor:logits axis:1 name:nil];
            MPSGraphTensor* shifted = [g subtractionWithPrimaryTensor:logits secondaryTensor:peak name:nil];
            MPSGraphTensor* exp = [g exponentWithTensor:shifted name:nil];
            MPSGraphTensor* sum = [g reductionSumWithTensor:exp axis:1 name:nil];
            probabilities = [g divisionWithPrimaryTensor:exp secondaryTensor:sum name:nil];
            MPSGraphTensor* chosen = [g gatherAlongAxis:1 withUpdatesTensor:logits
                                          indicesTensor:targets name:nil];
            // Subtract first so a large common logit offset cancels before adding log(sum).
            MPSGraphTensor* gap = [g subtractionWithPrimaryTensor:peak secondaryTensor:chosen name:nil];
            MPSGraphTensor* losses = [g additionWithPrimaryTensor:gap
                                                   secondaryTensor:[g logarithmWithTensor:sum name:nil] name:nil];
            loss = [g meanOfTensor:losses axes:@[@0] name:nil];
        } else {
            labels = [g oneHotWithIndicesTensor:targetIndices
                                                     depth:(NSUInteger)vocab axis:1
                                                  dataType:MPSDataTypeFloat32
                                                   onValue:1.0 offValue:0.0 name:nil];
            loss = [g softMaxCrossEntropyWithSourceTensor:logits
                                                             labelsTensor:labels axis:1
                                                            reductionType:MPSGraphLossReductionTypeMean
                                                                     name:nil];
            probabilities = [g softMaxWithTensor:logits axis:1 name:nil];
        }
        outputs[0] = [g reshapeTensor:loss withShape:@[@1] name:nil];
        MPSGraphTensor* invSeq = [g constantWithScalar:1.0 / (double)seq
                                              dataType:MPSDataTypeFloat32];
        MPSGraphTensor* dLogits = [g multiplicationWithPrimaryTensor:
                                     [g subtractionWithPrimaryTensor:probabilities
                                                      secondaryTensor:labels name:nil]
                                                 secondaryTensor:invSeq name:nil];
        MPSGraphTensor* normT = [g transposeTensor:norm dimension:0 withDimension:1 name:nil];
        outputs[1 + finalParam + 2] = [g matrixMultiplicationWithPrimaryTensor:normT
                                                                   secondaryTensor:dLogits name:nil];
        MPSGraphTensor* headT = [g transposeTensor:inputs[final + 2]
                                          dimension:0 withDimension:1 name:nil];
        MPSGraphTensor* dNorm = [g matrixMultiplicationWithPrimaryTensor:dLogits
                                                         secondaryTensor:headT name:nil];
        outputs[1 + finalParam] = [g reshapeTensor:
            [g reductionSumWithTensor:
                [g multiplicationWithPrimaryTensor:dNorm secondaryTensor:xhat name:nil]
                                      axis:0 name:nil]
                                           withShape:@[@(dim)] name:nil];
        outputs[1 + finalParam + 1] = [g reshapeTensor:
            [g reductionSumWithTensor:dNorm axis:0 name:nil]
                                           withShape:@[@(dim)] name:nil];
        MPSGraphTensor* dXhat = [g multiplicationWithPrimaryTensor:dNorm
                                                     secondaryTensor:inputs[final] name:nil];
        MPSGraphTensor* meanDXhat = [g meanOfTensor:dXhat axes:@[@1] name:nil];
        MPSGraphTensor* meanDXhatXhat = [g meanOfTensor:
            [g multiplicationWithPrimaryTensor:dXhat secondaryTensor:xhat name:nil]
                                                    axes:@[@1] name:nil];
        MPSGraphTensor* upstream = [g multiplicationWithPrimaryTensor:inv secondaryTensor:
            [g subtractionWithPrimaryTensor:
                [g subtractionWithPrimaryTensor:dXhat secondaryTensor:meanDXhat name:nil]
                              secondaryTensor:
                [g multiplicationWithPrimaryTensor:xhat secondaryTensor:meanDXhatXhat name:nil]
                                         name:nil]
                                                    name:nil];

        for (int block = depth - 1; block >= 0; block--) {
            int p = 4 + 12 * block;
            int out = 1 + 2 + 12 * block;
            prenorm_ffn_backward_nodes ffnBackward = build_prenorm_ffn_backward_nodes(
                g, ffn[block], inputs[p + 6], inputs[p + 8], inputs[p + 10],
                upstream, dim, hidden);
            prenorm_attention_backward_nodes attentionBackward = build_prenorm_attention_backward_nodes(
                g, attention[block], inputs[p], inputs[p + 2], inputs[p + 3],
                inputs[p + 4], inputs[p + 5], ffnBackward.dX,
                seq, dim, 1, seq, heads);
            outputs[out] = attentionBackward.dGamma;
            outputs[out + 1] = attentionBackward.dBeta;
            outputs[out + 2] = attentionBackward.dWq;
            outputs[out + 3] = attentionBackward.dWk;
            outputs[out + 4] = attentionBackward.dWv;
            outputs[out + 5] = attentionBackward.dWo;
            outputs[out + 6] = ffnBackward.dGamma;
            outputs[out + 7] = ffnBackward.dBeta;
            outputs[out + 8] = ffnBackward.dW1;
            outputs[out + 9] = ffnBackward.dB1;
            outputs[out + 10] = ffnBackward.dW2;
            outputs[out + 11] = ffnBackward.dB2;
            upstream = attentionBackward.dX;
        }

        // Short resident training sessions can also consume the compact gradient directly.
        // The [seq, seq] mask stays within 4 MiB and one eighth of [seq, vocab].
        if ((seq >= 256 || shortTokenGradient) && seq <= 1024 && vocab >= 8192) {
            // Each token position sums the upstream rows with the same ID in a fixed order.
            MPSGraphTensor* column = [g reshapeTensor:tokenIndices withShape:@[@(seq), @1] name:nil];
            MPSGraphTensor* matches = [g equalWithPrimaryTensor:column secondaryTensor:tokenIndices name:nil];
            MPSGraphTensor* sums = [g matrixMultiplicationWithPrimaryTensor:
                                      [g castTensor:matches toType:MPSDataTypeFloat32 name:nil]
                                                           secondaryTensor:upstream name:nil];
            // One-based positions reserve row zero for vocabulary entries absent from the sequence.
            MPSGraphTensor* positions = [g coordinateAlongAxis:0 withShape:@[@(seq)] name:nil];
            MPSGraphTensor* oneBased = [g additionWithPrimaryTensor:positions secondaryTensor:
                                         [g constantWithScalar:1 dataType:MPSDataTypeInt32] name:nil];
            MPSGraphTensor* zeros = [g constantWithScalar:0 shape:@[@(vocab)] dataType:MPSDataTypeInt32];
            MPSGraphTensor* representatives = [g scatterWithDataTensor:zeros updatesTensor:oneBased
                                                         indicesTensor:tokenIndices axis:0
                                                                  mode:MPSGraphScatterModeMax name:nil];
            outputs[1 + paramCount] = sums;
            outputs[2 + paramCount] = representatives;
            MPSGraphTensor* padded = [g padTensor:sums withPaddingMode:MPSGraphPaddingModeConstant
                                    leftPadding:@[@1, @0] rightPadding:@[@0, @0] constantValue:0.0 name:nil];
            outputs[1] = [g gatherWithUpdatesTensor:padded indicesTensor:representatives
                                              axis:0 batchDimensions:0 name:nil];
        } else {
            MPSGraphTensor* tokenHot = [g oneHotWithIndicesTensor:tokenIndices
                                                    depth:(NSUInteger)vocab axis:1
                                                 dataType:MPSDataTypeFloat32
                                                  onValue:1.0 offValue:0.0 name:nil];
            MPSGraphTensor* tokenHotT = [g transposeTensor:tokenHot dimension:0 withDimension:1 name:nil];
            outputs[1] = [g matrixMultiplicationWithPrimaryTensor:tokenHotT
                                                  secondaryTensor:upstream name:nil];
        }
        // The forward position slice covers the first seq rows. Unused rows have zero gradient.
        outputs[2] = upstream;
        if (seq < ctx) {
            outputs[2] = [g padTensor:upstream withPaddingMode:MPSGraphPaddingModeConstant
                         leftPadding:@[@0, @0] rightPadding:@[@(ctx - seq), @0]
                       constantValue:0.0 name:nil];
        }

        for (int i = 0; i < 1 + paramCount; i++) {
            if (!outputs[i] && !(packedQKV && gpt_qkv_part(i-1, depth) > 0)) return -20;
        }
        int slot = gGPTObjectiveNext;
        for (int i = 0; i < GPT_OBJECTIVE_MAX_INPUTS; i++)
            gGPTObjectiveInputs[slot][i] = nil;
        for (int i = 0; i < GPT_OBJECTIVE_MAX_OUTPUTS; i++)
            gGPTObjectiveOutputs[slot][i] = nil;
        gGPTObjectiveGraphs[slot] = g;
        for (int i = 0; i < epsIndex + 3; i++) gGPTObjectiveInputs[slot][i] = inputs[i];
        for (int i = 0; i < 3 + paramCount; i++) gGPTObjectiveOutputs[slot][i] = outputs[i];
        memcpy(gGPTObjectiveSigs[slot], sig, sizeof(sig));
        gGPTObjectiveValid[slot] = 1;
        gGPTObjectiveNext = (slot + 1) % GPT_OBJECTIVE_CACHE_CAP;
        return slot;
    }
}

// All buffers belong to the synchronous objective call. Distribute whole tensors
// across workers so each copy has one writer, including when sizes differ.
static void copy_objective_tensors(void* const* dst, const void* const* src,
                                       const size_t* lengths, int count) {
    size_t bytes = 0;
    for (int i = 0; i < count; i++) bytes += lengths[i];
    if (bytes < kObjectiveParallelCopyBytes) {
        for (int i = 0; i < count; i++) memcpy(dst[i], src[i], lengths[i]);
        return;
    }
    NSUInteger active = NSProcessInfo.processInfo.activeProcessorCount;
    size_t workers = MIN(MIN(active, (NSUInteger)count), 8);
    dispatch_apply(workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t worker) {
        for (size_t i = worker; i < (size_t)count; i += workers)
            memcpy(dst[i], src[i], lengths[i]);
    });
}

int mtl_gpt_loss_and_grad_f32(
    const uintptr_t* inputs, const uintptr_t* outputs,
    int depth, int seq, int ctx, int vocab,
    int dim, int hidden, int heads,
    float eps1, float eps2, float finalEps) {
    if (ensure_init() != 0) return -1;
    if (!inputs || !outputs || depth < 1 || depth > GPT_OBJECTIVE_MAX_DEPTH ||
        seq <= 0 || ctx < seq || vocab <= 0 || dim <= 0 || hidden <= 0 ||
        heads <= 0 || dim % heads != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        int slot = ensure_gpt_objective_graph(depth, seq, ctx, vocab, dim, hidden, heads, false, false);
        if (slot < 0) return slot;
        int paramCount = 5 + 12 * depth;
        int hostInputCount = 2 + paramCount;
        int epsIndex = hostInputCount;
        int graphInputCount = epsIndex + 3;
        int outputCount = 1 + paramCount;
        size_t dLen = (size_t)dim * sizeof(float);
        size_t hLen = (size_t)hidden * sizeof(float);
        size_t tokLen = (size_t)vocab * dim * sizeof(float);
        size_t posLen = (size_t)ctx * dim * sizeof(float);
        size_t aWLen = (size_t)dim * dim * sizeof(float);
        size_t fWLen = (size_t)dim * hidden * sizeof(float);
        size_t headLen = (size_t)dim * vocab * sizeof(float);

        const void* hostIn[GPT_OBJECTIVE_MAX_INPUTS] = {nil};
        size_t inputLengths[GPT_OBJECTIVE_MAX_INPUTS] = {0};
        NSArray<NSNumber*>* inputShapes[GPT_OBJECTIVE_MAX_INPUTS] = {nil};
        hostIn[0] = (const float*)(uintptr_t)inputs[0];
        inputLengths[0] = (size_t)seq * sizeof(float);
        inputShapes[0] = @[@(seq)];
        hostIn[1] = (const float*)(uintptr_t)inputs[1];
        inputLengths[1] = (size_t)seq * sizeof(float);
        inputShapes[1] = @[@(seq)];
        for (int param = 0; param < paramCount; param++) {
            int i = 2 + param;
            hostIn[i] = (const float*)(uintptr_t)inputs[i];
            inputLengths[i] = gpt_objective_param_length(
                param, depth, tokLen, posLen, dLen, hLen, aWLen, fWLen, headLen);
            inputShapes[i] = gpt_objective_param_shape(param, depth, ctx, vocab, dim, hidden);
        }
        hostIn[epsIndex] = &eps1;
        hostIn[epsIndex + 1] = &eps2;
        hostIn[epsIndex + 2] = &finalEps;
        for (int i = epsIndex; i < graphInputCount; i++) {
            inputLengths[i] = sizeof(float);
            inputShapes[i] = @[@1];
        }

        void* inputDst[GPT_OBJECTIVE_MAX_INPUTS] = {NULL};
        id<MTLBuffer> in[GPT_OBJECTIVE_MAX_INPUTS] = {nil};
        MPSGraphTensorData* inputData[GPT_OBJECTIVE_MAX_INPUTS] = {nil};
        for (int i = 0; i < graphInputCount; i++) {
            if (!hostIn[i] || inputLengths[i] == 0 || !inputShapes[i]) return -6;
            in[i] = pool_buf(inputLengths[i]);
            if (!in[i]) return -2;
            inputDst[i] = in[i].contents;
            inputData[i] = [[MPSGraphTensorData alloc] initWithMTLBuffer:in[i]
                                                                  shape:inputShapes[i]
                                                               dataType:MPSDataTypeFloat32];
            if (!inputData[i]) return -2;
        }

        copy_objective_tensors(inputDst, hostIn, inputLengths, graphInputCount);

        size_t outputLengths[GPT_OBJECTIVE_MAX_OUTPUTS] = {0};
        NSArray<NSNumber*>* outputShapes[GPT_OBJECTIVE_MAX_OUTPUTS] = {nil};
        outputLengths[0] = sizeof(float);
        outputShapes[0] = @[@1];
        for (int param = 0; param < paramCount; param++) {
            outputLengths[1 + param] = gpt_objective_param_length(
                param, depth, tokLen, posLen, dLen, hLen, aWLen, fWLen, headLen);
            outputShapes[1 + param] = gpt_objective_param_shape(
                param, depth, ctx, vocab, dim, hidden);
        }
        id<MTLBuffer> out[GPT_OBJECTIVE_MAX_OUTPUTS] = {nil};
        MPSGraphTensorData* outputData[GPT_OBJECTIVE_MAX_OUTPUTS] = {nil};
        for (int i = 0; i < outputCount; i++) {
            if (!outputs[i] || outputLengths[i] == 0 || !outputShapes[i]) return -6;
            out[i] = pool_buf(outputLengths[i]);
            if (!out[i]) return -2;
            outputData[i] = [[MPSGraphTensorData alloc] initWithMTLBuffer:out[i]
                                                                   shape:outputShapes[i]
                                                                dataType:MPSDataTypeFloat32];
            if (!outputData[i]) return -2;
        }
        NSMutableDictionary* feeds = [NSMutableDictionary dictionaryWithCapacity:graphInputCount];
        NSMutableDictionary* results = [NSMutableDictionary dictionaryWithCapacity:outputCount];
        for (int i = 0; i < graphInputCount; i++)
            feeds[gGPTObjectiveInputs[slot][i]] = inputData[i];
        for (int i = 0; i < outputCount; i++)
            results[gGPTObjectiveOutputs[slot][i]] = outputData[i];
        MPSCommandBuffer* cmd = [MPSCommandBuffer commandBufferFromCommandQueue:gQueue];
        if (!cmd) return -3;
        [gGPTObjectiveGraphs[slot] encodeToCommandBuffer:cmd feeds:feeds targetOperations:nil
                                       resultsDictionary:results executionDescriptor:nil];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        void* hostOut[GPT_OBJECTIVE_MAX_OUTPUTS] = {NULL};
        const void* outputSrc[GPT_OBJECTIVE_MAX_OUTPUTS] = {NULL};
        for (int i = 0; i < outputCount; i++) {
            hostOut[i] = (void*)(uintptr_t)outputs[i];
            outputSrc[i] = out[i].contents;
        }
        copy_objective_tensors(hostOut, outputSrc, outputLengths, outputCount);
        return 0;
    }
}

// A fixed-geometry GPT session keeps all large training state inside Metal.
// Shared storage is intentional on Apple Silicon: MPSGraph and the custom
// optimizer consume the same UMA allocations, while host access occurs only at
// the scalar-loss and explicit synchronization boundaries.
@interface GOAIAdamWTokenReplay : NSObject
@property(nonatomic, strong) id<MTLBuffer> rows;
@property(nonatomic, strong) id<MTLBuffer> updatedSteps;
@property(nonatomic, strong) id<MTLBuffer> stamps;
@property(nonatomic, strong) id<MTLBuffer> corrections;
@property(nonatomic) NSUInteger vocab;
@property(nonatomic) NSUInteger sweepOffset;
@property(nonatomic) uint32_t epoch;
@end

@implementation GOAIAdamWTokenReplay
@end

@interface GOAIGPTAdamWSession : NSObject
@property(nonatomic, strong) MPSGraph* graph;
@property(nonatomic, strong) NSArray* paramBuffers;
@property(nonatomic, strong) NSArray* gradBuffers;
@property(nonatomic, strong) NSArray* moment1Buffers;
@property(nonatomic, strong) NSArray* moment2Buffers;
@property(nonatomic, strong) NSArray* paramLengths;
@property(nonatomic, strong) id<MTLBuffer> tokenBuffer;
@property(nonatomic, strong) id<MTLBuffer> targetBuffer;
@property(nonatomic, strong) id<MTLBuffer> lossBuffer;
@property(nonatomic, strong) NSDictionary* feeds;
@property(nonatomic, strong) NSDictionary* results;
@property(nonatomic, strong) id<MTLBuffer> tokenGradientIndex;
@property(nonatomic, strong) GOAIAdamWTokenReplay* tokenReplay;
@property(nonatomic, strong) id<MTLBuffer> touchedTokenRows;
// Zero for separate projections. Sync uses the packed depth to recover host order.
@property(nonatomic) int packedDepth;
@property(nonatomic) int dim;
@property(nonatomic) int seq;
@property(nonatomic) int step;
@property(nonatomic) float lr;
@property(nonatomic) float beta1;
@property(nonatomic) float beta2;
@property(nonatomic) float epsilon;
@property(nonatomic) float weightDecay;
@end

@implementation GOAIGPTAdamWSession
@end

typedef struct {
    uint32_t n;
    float lr;
    float beta1;
    float beta2;
    float epsilon;
    float decay;
    float invCorrection1;
    float invCorrection2;
    uint32_t skipUntouchedDecay;
} adamw_args;

static id<MTLComputePipelineState> gAdamWPipeline = nil;
static id<MTLFunction> gIndexedAdamWFunction = nil;
static id<MTLComputePipelineState> gIndexedAdamWPipeline = nil;

static NSString* const kAdamWSource =
     @"#include <metal_stdlib>\n"
      "using namespace metal;\n"
      "struct AdamArgs { uint n; float lr; float b1; float b2; float eps; float decay; float ic1; float ic2; uint skipUntouchedDecay; };\n"
      "inline void adam_update(device float* p, device float* m, device float* v,\n"
      "                        constant AdamArgs& a, uint i, float gv) {\n"
      "  float mi = a.b1*m[i] + (1.0f-a.b1)*gv;\n"
      "  float vi = a.b2*v[i] + (1.0f-a.b2)*gv*gv;\n"
      "  m[i] = mi; v[i] = vi;\n"
      "  p[i] = p[i]*a.decay - a.lr*(mi*a.ic1)/(sqrt(vi*a.ic2)+a.eps);\n"
      "}\n"
      "kernel void adamw_f32(device float* p [[buffer(0)]], device const float* g [[buffer(1)]],\n"
      "                      device float* m [[buffer(2)]], device float* v [[buffer(3)]],\n"
      "                      constant AdamArgs& a [[buffer(4)]], uint i [[thread_position_in_grid]]) {\n"
      "  if (i < a.n) adam_update(p, m, v, a, i, g[i]);\n"
      "}\n"
      "kernel void adamw_token_f32(device float* p [[buffer(0)]], device const float* sums [[buffer(1)]],\n"
      "                            device float* m [[buffer(2)]], device float* v [[buffer(3)]],\n"
      "                            constant AdamArgs& a [[buffer(4)]], device const int* rows [[buffer(5)]],\n"
      "                            device uchar* seen [[buffer(6)]], uint2 pos [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]) {\n"
      "  uint i = pos.y * grid.x + pos.x;\n"
      "  int row = rows[pos.y];\n"
      // An absent row keeps zero moments until its first gradient. Apply
      // decay alone there. Previously touched rows still advance both moments.
      // Keep the full recurrence for subnormal epsilons.
      "  if (row == 0) {\n"
      "    if (seen[pos.y] == 0 && a.eps >= 0x1p-126f) {\n"
      "      if (!a.skipUntouchedDecay) p[i] *= a.decay;\n"
      "      return;\n"
      "    }\n"
      "  } else if (pos.x == 0) { seen[pos.y] = 1; }\n"
      "  float gv = row == 0 ? 0.0f : sums[uint(row - 1) * grid.x + pos.x];\n"
      "  adam_update(p, m, v, a, i, gv);\n"
      "}\n";

static NSString* const kDeferredAdamWSource =
    @"struct DeferredArgs { uint dim; uint to; uint allRows; uint history; float lr; float b1; float b2; float eps; float decay; };\n"
    "kernel void materialize_tokens(device float* p [[buffer(0)]], device float* m [[buffer(1)]],\n"
    "                               device float* v [[buffer(2)]], device const uint* active [[buffer(3)]],\n"
    "                               device uint* last [[buffer(4)]], device const float2* correction [[buffer(5)]],\n"
    "                               constant DeferredArgs& a [[buffer(6)]], uint rowIndex [[threadgroup_position_in_grid]],\n"
    "                               uint lane [[thread_index_in_threadgroup]]) {\n"
    "  const uint row = a.allRows ? rowIndex : active[rowIndex];\n"
    "  threadgroup uint snapshot;\n"
    "  if (lane == 0) snapshot = last[row];\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  const uint from = snapshot & 0x7fffffffu;\n"
    "  if (from >= a.to) return;\n"
    "  const uint i = row * a.dim + lane;\n"
    "  float pv = p[i];\n"
    "  if (from == 0 || (snapshot >> 31) != 0) {\n"
    "    if (a.decay == 1.0f) {\n"
    "      if (from == 0) pv *= a.decay;\n"
    "    } else {\n"
    "      for (uint t = from; t < a.to; ++t) pv *= a.decay;\n"
    "    }\n"
    "  } else {\n"
    "    float mi = m[i], vi = v[i];\n"
    "    for (uint t = from + 1; t <= a.to; ++t) {\n"
    "      mi = a.b1*mi + (1.0f-a.b1)*0.0f;\n"
    "      vi = a.b2*vi + (1.0f-a.b2)*0.0f*0.0f;\n"
    "      float2 c = correction[t % a.history];\n"
    "      pv = pv*a.decay - a.lr*(mi*c.x)/(sqrt(vi*c.y)+a.eps);\n"
    "    }\n"
    "    m[i] = mi; v[i] = vi;\n"
    "  }\n"
    "  p[i] = pv;\n"
    // Keep the zero-moment flag across sweeps and explicit exports. The
    // first active update clears it when the row receives its gradient.
    "  if (lane == 0) last[row] = a.to | ((from == 0 || (snapshot >> 31) != 0) ? 0x80000000u : 0u);\n"
    "}\n"
    "kernel void update_active_tokens(device float* p [[buffer(0)]], device const float* sums [[buffer(1)]],\n"
    "                                device float* m [[buffer(2)]], device float* v [[buffer(3)]],\n"
    "                                constant AdamArgs& a [[buffer(4)]], device const int* rows [[buffer(5)]],\n"
    "                                device const uint* active [[buffer(6)]], device uint* last [[buffer(7)]],\n"
    "                                constant uint2& geometry [[buffer(8)]], uint2 pos [[thread_position_in_grid]]) {\n"
    "  uint row = active[pos.y];\n"
    "  int representative = rows[row];\n"
    "  if (representative <= 0) return;\n"
    "  float gv = sums[uint(representative - 1) * geometry.x + pos.x];\n"
    "  adam_update(p, m, v, a, row * geometry.x + pos.x, gv);\n"
    "  if (pos.x == 0) last[row] = geometry.y;\n"
    "}\n";

static int ensure_adamw_pipeline(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError* error = nil;
        id<MTLLibrary> library = [gDevice newLibraryWithSource:kAdamWSource options:nil error:&error];
        id<MTLFunction> function = [library newFunctionWithName:@"adamw_f32"];
        if (function) gAdamWPipeline = [gDevice newComputePipelineStateWithFunction:function error:&error];
        gIndexedAdamWFunction = [library newFunctionWithName:@"adamw_token_f32"];
    });
    return gAdamWPipeline ? 0 : -2;
}

// Building this variant is optional. Other sessions use the ordinary dense pipeline.
static bool use_indexed_adamw_pipeline(int dim) {
#if defined(__arm64__)
    if (dim != 128 && dim != 256 && dim != 512) return false;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        if (gIndexedAdamWFunction) {
            gIndexedAdamWPipeline = [gDevice newComputePipelineStateWithFunction:gIndexedAdamWFunction error:NULL];
        }
    });
    return gIndexedAdamWPipeline != nil;
#else
    return false;
#endif
}

static id<MTLComputePipelineState> gAdamWReplayTokens = nil;
static id<MTLComputePipelineState> gAdamWUpdateActiveTokens = nil;

// Bounds the age of an unused row. Each step visits a different slice of the
// vocabulary; recently updated rows need no work during the sweep.
enum {
    kAdamWTokenSweepPeriod = 256,
    kAdamWTokenMinReplayAge = 64,
    kAdamWTokenHistory = 512,
};
_Static_assert(kAdamWTokenSweepPeriod + kAdamWTokenMinReplayAge + 1 < kAdamWTokenHistory,
               "AdamW token correction history must cover all deferred steps");

static GOAIAdamWTokenReplay* new_adamw_token_replay(int vocab, int seq, int dim) {
    if (@available(macOS 15.0, *)) {
        static dispatch_once_t once;
        dispatch_once(&once, ^{
            MTLCompileOptions* options = [MTLCompileOptions new];
            // Immediate and replayed steps must evaluate the scalar recurrence
            // in the same order, even when the previous state stays in registers.
            options.mathMode = MTLMathModeSafe;
            options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            NSString* source = [kAdamWSource stringByAppendingString:kDeferredAdamWSource];
            id<MTLLibrary> library = [gDevice newLibraryWithSource:source options:options error:NULL];
            id<MTLFunction> replay = [library newFunctionWithName:@"materialize_tokens"];
            id<MTLFunction> update = [library newFunctionWithName:@"update_active_tokens"];
            if (replay) gAdamWReplayTokens = [gDevice newComputePipelineStateWithFunction:replay error:NULL];
            if (update) gAdamWUpdateActiveTokens = [gDevice newComputePipelineStateWithFunction:update error:NULL];
        });
    }
    if (!gAdamWReplayTokens || !gAdamWUpdateActiveTokens ||
        (NSUInteger)dim > gAdamWReplayTokens.maxTotalThreadsPerThreadgroup ||
        (NSUInteger)dim > gAdamWUpdateActiveTokens.maxTotalThreadsPerThreadgroup) return nil;

    GOAIAdamWTokenReplay* replay = [GOAIAdamWTokenReplay new];
    replay.vocab = (NSUInteger)vocab;
    NSUInteger slice = (replay.vocab + kAdamWTokenSweepPeriod - 1) / kAdamWTokenSweepPeriod;
    replay.rows = [gDevice newBufferWithLength:((NSUInteger)seq + slice) * sizeof(uint32_t)
                                       options:MTLResourceStorageModeShared];
    replay.updatedSteps = [gDevice newBufferWithLength:replay.vocab * sizeof(uint32_t)
                                               options:MTLResourceStorageModeShared];
    replay.stamps = [gDevice newBufferWithLength:replay.vocab * sizeof(uint32_t)
                                         options:MTLResourceStorageModeShared];
    replay.corrections = [gDevice newBufferWithLength:kAdamWTokenHistory * 2 * sizeof(float)
                                               options:MTLResourceStorageModeShared];
    if (!replay.rows || !replay.updatedSteps || !replay.stamps || !replay.corrections) return nil;
    memset(replay.updatedSteps.contents, 0, replay.updatedSteps.length);
    memset(replay.stamps.contents, 0, replay.stamps.length);
    return replay;
}

typedef struct {
    NSUInteger active, materialize, nextSweepOffset;
} adamw_token_batch;

static int prepare_adamw_token_batch(GOAIGPTAdamWSession* session, const float* indices,
                                    int nextStep, adamw_token_batch* batch) {
    GOAIAdamWTokenReplay* replay = session.tokenReplay;
    float* coefficients = replay.corrections.contents;
    size_t offset = 2 * ((size_t)nextStep % kAdamWTokenHistory);
    coefficients[offset] = 1.0f / (1.0f - powf(session.beta1, (float)nextStep));
    coefficients[offset + 1] = 1.0f / (1.0f - powf(session.beta2, (float)nextStep));
    uint32_t* stamps = replay.stamps.contents;
    uint32_t* rows = replay.rows.contents;
    uint32_t epoch = ++replay.epoch;
    if (epoch == 0) {
        memset(stamps, 0, replay.stamps.length);
        replay.epoch = epoch = 1;
    }
    NSUInteger active = 0;
    for (int i = 0; i < session.seq; ++i) {
        float token = indices[i];
        if (!isfinite(token) || token < 0 || token >= replay.vocab || truncf(token) != token) return -6;
        uint32_t row = (uint32_t)token;
        if (stamps[row] != epoch) {
            stamps[row] = epoch;
            rows[active++] = row;
        }
    }

    NSUInteger slice = (replay.vocab + kAdamWTokenSweepPeriod - 1) / kAdamWTokenSweepPeriod;
    NSUInteger end = MIN(replay.sweepOffset + slice, replay.vocab);
    const uint32_t* updated = replay.updatedSteps.contents;
    NSUInteger count = active;
    for (NSUInteger row = replay.sweepOffset; row < end; ++row) {
        // The high bit records a row with zero moments. The lower bits are
        // the most recent materialized update for either kind of row.
        uint32_t last = updated[row] & 0x7fffffffu;
        if (stamps[row] != epoch && (uint32_t)session.step - last > kAdamWTokenMinReplayAge) {
            rows[count++] = (uint32_t)row;
        }
    }
    *batch = (adamw_token_batch){active, count, end == replay.vocab ? 0 : end};
    return 0;
}

typedef struct {
    uint32_t dim, to, allRows, history;
    float lr, beta1, beta2, epsilon, decay;
} adamw_replay_args;

static int encode_adamw_token_replay(MPSCommandBuffer* commandBuffer, GOAIGPTAdamWSession* session,
                                    NSUInteger rows, bool allRows) {
    if (session.step == 0) return 0;
    GOAIAdamWTokenReplay* replay = session.tokenReplay;
    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    if (!encoder) return -3;
    adamw_replay_args args = {
        .dim = (uint32_t)session.dim,
        .to = (uint32_t)session.step,
        .allRows = allRows,
        .history = kAdamWTokenHistory,
        .lr = session.lr,
        .beta1 = session.beta1,
        .beta2 = session.beta2,
        .epsilon = session.epsilon,
        .decay = 1.0f - session.lr * session.weightDecay,
    };
    [encoder setComputePipelineState:gAdamWReplayTokens];
    [encoder setBuffer:session.paramBuffers[0] offset:0 atIndex:0];
    [encoder setBuffer:session.moment1Buffers[0] offset:0 atIndex:1];
    [encoder setBuffer:session.moment2Buffers[0] offset:0 atIndex:2];
    [encoder setBuffer:replay.rows offset:0 atIndex:3];
    [encoder setBuffer:replay.updatedSteps offset:0 atIndex:4];
    [encoder setBuffer:replay.corrections offset:0 atIndex:5];
    [encoder setBytes:&args length:sizeof(args) atIndex:6];
    [encoder dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(session.dim, 1, 1)];
    [encoder endEncoding];
    return 0;
}

static int encode_adamw_active_tokens(MPSCommandBuffer* commandBuffer, GOAIGPTAdamWSession* session,
                                      NSUInteger rows, int nextStep) {
    GOAIAdamWTokenReplay* replay = session.tokenReplay;
    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    if (!encoder) return -3;
    const float* coefficients = replay.corrections.contents;
    size_t offset = 2 * ((size_t)nextStep % kAdamWTokenHistory);
    adamw_args args = {
        .lr = session.lr,
        .beta1 = session.beta1,
        .beta2 = session.beta2,
        .epsilon = session.epsilon,
        .decay = 1.0f - session.lr * session.weightDecay,
        .invCorrection1 = coefficients[offset],
        .invCorrection2 = coefficients[offset + 1],
    };
    uint32_t geometry[2] = {(uint32_t)session.dim, (uint32_t)nextStep};
    [encoder setComputePipelineState:gAdamWUpdateActiveTokens];
    [encoder setBuffer:session.paramBuffers[0] offset:0 atIndex:0];
    [encoder setBuffer:session.gradBuffers[0] offset:0 atIndex:1];
    [encoder setBuffer:session.moment1Buffers[0] offset:0 atIndex:2];
    [encoder setBuffer:session.moment2Buffers[0] offset:0 atIndex:3];
    [encoder setBytes:&args length:sizeof(args) atIndex:4];
    [encoder setBuffer:session.tokenGradientIndex offset:0 atIndex:5];
    [encoder setBuffer:replay.rows offset:0 atIndex:6];
    [encoder setBuffer:replay.updatedSteps offset:0 atIndex:7];
    [encoder setBytes:geometry length:sizeof(geometry) atIndex:8];
    [encoder dispatchThreads:MTLSizeMake(session.dim, rows, 1)
        threadsPerThreadgroup:MTLSizeMake(session.dim, 1, 1)];
    [encoder endEncoding];
    return 0;
}

static int encode_adamw_updates(
    MPSCommandBuffer* commandBuffer,
    NSArray* paramBuffers, NSArray* gradBuffers,
    NSArray* moment1Buffers, NSArray* moment2Buffers, NSArray* paramLengths,
    id<MTLBuffer> tokenGradientIndex, id<MTLBuffer> touchedTokenRows, NSUInteger firstParam, NSUInteger dim, int nextStep, float lr, float beta1, float beta2, float epsilon, float weightDecay) {
    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    if (!encoder || !gAdamWPipeline) return -3;
    [encoder setComputePipelineState:gAdamWPipeline];
    float invCorrection1 = 1.0f / (1.0f - powf(beta1, (float)nextStep));
    float invCorrection2 = 1.0f / (1.0f - powf(beta2, (float)nextStep));
    float decay = 1.0f - lr * weightDecay;
    NSUInteger threads = MIN((NSUInteger)256, gAdamWPipeline.maxTotalThreadsPerThreadgroup);
    NSUInteger width = gAdamWPipeline.threadExecutionWidth;
    threads = MAX(width, (threads / width) * width);
    for (NSUInteger param = firstParam; param < paramBuffers.count; param++) {
        size_t length = [paramLengths[param] unsignedLongLongValue];
        adamw_args args = {
            .n = (uint32_t)(length / sizeof(float)),
            .lr = lr,
            .beta1 = beta1,
            .beta2 = beta2,
            .epsilon = epsilon,
            .decay = decay,
            .invCorrection1 = invCorrection1,
            .invCorrection2 = invCorrection2,
            // The first step already multiplied every unseen weight by this fixed
            // factor. Repeating an identity decay leaves that stored result intact.
            .skipUntouchedDecay = nextStep > 1 && decay == 1.0f,
        };
        [encoder setBuffer:paramBuffers[param] offset:0 atIndex:0];
        [encoder setBuffer:gradBuffers[param] offset:0 atIndex:1];
        [encoder setBuffer:moment1Buffers[param] offset:0 atIndex:2];
        [encoder setBuffer:moment2Buffers[param] offset:0 atIndex:3];
        [encoder setBytes:&args length:sizeof(args) atIndex:4];
        if (param == 0 && tokenGradientIndex) {
            // Every vocabulary row still receives its AdamW update, including rows with zero gradient.
            [encoder setComputePipelineState:gIndexedAdamWPipeline];
            [encoder setBuffer:tokenGradientIndex offset:0 atIndex:5];
            [encoder setBuffer:touchedTokenRows offset:0 atIndex:6];
            NSUInteger group = MIN(dim, MIN(threads, gIndexedAdamWPipeline.maxTotalThreadsPerThreadgroup));
            [encoder dispatchThreads:MTLSizeMake(dim, args.n / dim, 1)
                threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
            [encoder setComputePipelineState:gAdamWPipeline];
        } else {
            [encoder dispatchThreads:MTLSizeMake(args.n, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        }
    }
    [encoder endEncoding];
    return 0;
}

// The ViT session specializes the graph/input geometry but shares the exact
// optimizer pipeline and recurrence with the GPT session below.
@interface GOAIViTAdamWSession : NSObject
@property(nonatomic, strong) MPSGraph* graph;
@property(nonatomic, strong) NSArray* paramBuffers;
@property(nonatomic, strong) NSArray* gradBuffers;
@property(nonatomic, strong) NSArray* moment1Buffers;
@property(nonatomic, strong) NSArray* moment2Buffers;
@property(nonatomic, strong) NSArray* paramLengths;
@property(nonatomic, strong) id<MTLBuffer> patchBuffer;
@property(nonatomic, strong) id<MTLBuffer> targetBuffer;
@property(nonatomic, strong) id<MTLBuffer> lossBuffer;
@property(nonatomic, strong) NSDictionary* feeds;
@property(nonatomic, strong) NSDictionary* results;
@property(nonatomic) int batch;
@property(nonatomic) int patches;
@property(nonatomic) int patchDim;
@property(nonatomic) int step;
@property(nonatomic) float lr;
@property(nonatomic) float beta1;
@property(nonatomic) float beta2;
@property(nonatomic) float epsilon;
@property(nonatomic) float weightDecay;
@end

@implementation GOAIViTAdamWSession
@end

uintptr_t mtl_vit_adamw_session_new(
    const uintptr_t* params,
    int depth, int batch, int patches, int patchDim,
    int dim, int hidden, int heads, int classes,
    float eps1, float eps2, float finalEps,
    float lr, float beta1, float beta2, float adamEps, float weightDecay,
    int* status) {
    if (status) *status = -1;
    if (ensure_init() != 0 || ensure_adamw_pipeline() != 0) {
        if (status) *status = -2;
        return 0;
    }
    if (!params || !status || depth < 1 || depth > VIT_OBJECTIVE_MAX_DEPTH ||
        batch <= 0 || patches <= 0 || patchDim <= 0 || dim <= 0 || hidden <= 0 ||
        heads <= 0 || dim % heads != 0 || classes <= 0 ||
        !isfinite(lr) || lr <= 0 || !isfinite(beta1) || beta1 < 0 || beta1 >= 1 ||
        !isfinite(beta2) || beta2 < 0 || beta2 >= 1 || !isfinite(adamEps) || adamEps <= 0 ||
        !isfinite(weightDecay) || weightDecay < 0) {
        *status = -6;
        return 0;
    }
    @autoreleasepool {
        int slot = ensure_vit_objective_graph(
            depth, batch, patches, patchDim, dim, hidden, heads, classes, true, false, false);
        if (slot < 0) {
            *status = slot;
            return 0;
        }
        int seq = patches + 1;
        int paramCount = 8 + 12 * depth;
        int epsIndex = 2 + paramCount;
        int patchRows = batch * patches;
        size_t dLen = (size_t)dim * sizeof(float);
        size_t posLen = (size_t)seq * dim * sizeof(float);
        size_t patchWLen = (size_t)patchDim * dim * sizeof(float);
        size_t hLen = (size_t)hidden * sizeof(float);
        size_t aWLen = (size_t)dim * dim * sizeof(float);
        size_t fWLen = (size_t)dim * hidden * sizeof(float);
        size_t headWLen = (size_t)dim * classes * sizeof(float);
        size_t classLen = (size_t)classes * sizeof(float);

        GOAIViTAdamWSession* session = [GOAIViTAdamWSession new];
        session.graph = gViTObjectiveGraphs[slot];
        session.batch = batch;
        session.patches = patches;
        session.patchDim = patchDim;
        session.lr = lr;
        session.beta1 = beta1;
        session.beta2 = beta2;
        session.epsilon = adamEps;
        session.weightDecay = weightDecay;
        session.patchBuffer = [gDevice newBufferWithLength:(size_t)patchRows * patchDim * sizeof(float)
                                                    options:MTLResourceStorageModeShared];
        session.targetBuffer = [gDevice newBufferWithLength:(size_t)batch * sizeof(float)
                                                     options:MTLResourceStorageModeShared];
        session.lossBuffer = [gDevice newBufferWithLength:sizeof(float)
                                                   options:MTLResourceStorageModeShared];
        if (!session.graph || !session.patchBuffer || !session.targetBuffer || !session.lossBuffer) {
            *status = -2;
            return 0;
        }

        NSMutableArray* paramBuffers = [NSMutableArray arrayWithCapacity:paramCount];
        NSMutableArray* gradBuffers = [NSMutableArray arrayWithCapacity:paramCount];
        NSMutableArray* moment1Buffers = [NSMutableArray arrayWithCapacity:paramCount];
        NSMutableArray* moment2Buffers = [NSMutableArray arrayWithCapacity:paramCount];
        NSMutableArray* paramLengths = [NSMutableArray arrayWithCapacity:paramCount];
        for (int param = 0; param < paramCount; param++) {
            size_t length = vit_objective_param_length(
                param, depth, dLen, posLen, patchWLen, hLen,
                aWLen, fWLen, headWLen, classLen);
            const void* host = (const void*)(uintptr_t)params[param];
            if (!host || length == 0) {
                *status = -6;
                return 0;
            }
            id<MTLBuffer> parameter = [gDevice newBufferWithBytes:host length:length
                                                           options:MTLResourceStorageModeShared];
            id<MTLBuffer> gradient = [gDevice newBufferWithLength:length options:MTLResourceStorageModeShared];
            id<MTLBuffer> moment1 = [gDevice newBufferWithLength:length options:MTLResourceStorageModeShared];
            id<MTLBuffer> moment2 = [gDevice newBufferWithLength:length options:MTLResourceStorageModeShared];
            if (!parameter || !gradient || !moment1 || !moment2) {
                *status = -2;
                return 0;
            }
            memset(moment1.contents, 0, length);
            memset(moment2.contents, 0, length);
            [paramBuffers addObject:parameter];
            [gradBuffers addObject:gradient];
            [moment1Buffers addObject:moment1];
            [moment2Buffers addObject:moment2];
            [paramLengths addObject:@(length)];
        }
        session.paramBuffers = paramBuffers;
        session.gradBuffers = gradBuffers;
        session.moment1Buffers = moment1Buffers;
        session.moment2Buffers = moment2Buffers;
        session.paramLengths = paramLengths;

        NSMutableDictionary* feeds = [NSMutableDictionary dictionaryWithCapacity:epsIndex + 3];
        MPSGraphTensorData* patchData = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:session.patchBuffer shape:@[@(patchRows), @(patchDim)]
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData* targetData = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:session.targetBuffer shape:@[@(batch)] dataType:MPSDataTypeFloat32];
        if (!patchData || !targetData) {
            *status = -2;
            return 0;
        }
        feeds[gViTObjectiveInputs[slot][0]] = patchData;
        feeds[gViTObjectiveInputs[slot][1]] = targetData;
        for (int param = 0; param < paramCount; param++) {
            MPSGraphTensorData* data = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:paramBuffers[param]
                             shape:vit_objective_param_shape(
                                 param, depth, seq, patchDim, dim, hidden, classes)
                          dataType:MPSDataTypeFloat32];
            if (!data) {
                *status = -2;
                return 0;
            }
            feeds[gViTObjectiveInputs[slot][2 + param]] = data;
        }
        float epsilonValues[3] = {eps1, eps2, finalEps};
        for (int i = 0; i < 3; i++) {
            id<MTLBuffer> buffer = [gDevice newBufferWithBytes:&epsilonValues[i] length:sizeof(float)
                                                       options:MTLResourceStorageModeShared];
            MPSGraphTensorData* data = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:buffer shape:@[@1] dataType:MPSDataTypeFloat32];
            if (!buffer || !data) {
                *status = -2;
                return 0;
            }
            feeds[gViTObjectiveInputs[slot][epsIndex + i]] = data;
        }
        session.feeds = feeds;

        NSMutableDictionary* results = [NSMutableDictionary dictionaryWithCapacity:1 + paramCount];
        MPSGraphTensorData* lossData = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:session.lossBuffer shape:@[@1] dataType:MPSDataTypeFloat32];
        if (!lossData) {
            *status = -2;
            return 0;
        }
        results[gViTObjectiveOutputs[slot][0]] = lossData;
        for (int param = 0; param < paramCount; param++) {
            MPSGraphTensorData* data = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:gradBuffers[param]
                             shape:vit_objective_param_shape(
                                 param, depth, seq, patchDim, dim, hidden, classes)
                          dataType:MPSDataTypeFloat32];
            if (!data) {
                *status = -2;
                return 0;
            }
            results[gViTObjectiveOutputs[slot][1 + param]] = data;
        }
        session.results = results;
        *status = 0;
        return (uintptr_t)CFBridgingRetain(session);
    }
}

int mtl_vit_adamw_session_step(
    uintptr_t handle, const float* patches, const float* targets, float* loss) {
    if (ensure_init() != 0) return -1;
    if (!handle || !patches || !targets || !loss) return -6;
    OP_BEGIN;
    @autoreleasepool {
        GOAIViTAdamWSession* session = (__bridge GOAIViTAdamWSession*)(void*)handle;
        memcpy(session.patchBuffer.contents, patches,
               (size_t)session.batch * session.patches * session.patchDim * sizeof(float));
        memcpy(session.targetBuffer.contents, targets, (size_t)session.batch * sizeof(float));
        MPSCommandBuffer* commandBuffer = [MPSCommandBuffer commandBufferFromCommandQueue:gQueue];
        if (!commandBuffer) return -3;
        [session.graph encodeToCommandBuffer:commandBuffer feeds:session.feeds targetOperations:nil
                           resultsDictionary:session.results executionDescriptor:nil];
        int nextStep = session.step + 1;
        int updateStatus = encode_adamw_updates(
            commandBuffer, session.paramBuffers, session.gradBuffers,
            session.moment1Buffers, session.moment2Buffers, session.paramLengths,
            nil, nil, 0, 0, nextStep, session.lr, session.beta1, session.beta2,
            session.epsilon, session.weightDecay);
        if (updateStatus != 0) return updateStatus;
        [commandBuffer commit];
        [commandBuffer waitUntilCompleted];
        if (commandBuffer.status != MTLCommandBufferStatusCompleted) return -4;
        session.step = nextStep;
        memcpy(loss, session.lossBuffer.contents, sizeof(float));
        return 0;
    }
}

int mtl_vit_adamw_session_sync(uintptr_t handle, const uintptr_t* params) {
    if (!handle || !params) return -6;
    @autoreleasepool {
        GOAIViTAdamWSession* session = (__bridge GOAIViTAdamWSession*)(void*)handle;
        for (NSUInteger param = 0; param < session.paramBuffers.count; param++) {
            void* host = (void*)(uintptr_t)params[param];
            size_t length = [session.paramLengths[param] unsignedLongLongValue];
            if (!host || length == 0) return -6;
            memcpy(host, [session.paramBuffers[param] contents], length);
        }
        return 0;
    }
}

int mtl_vit_adamw_session_close(uintptr_t handle) {
    if (!handle) return 0;
    CFRelease((CFTypeRef)(void*)handle);
    return 0;
}

uintptr_t mtl_gpt_adamw_session_new(
    const uintptr_t* params,
    int depth, int seq, int ctx, int vocab,
    int dim, int hidden, int heads,
    float eps1, float eps2, float finalEps,
    float lr, float beta1, float beta2, float adamEps, float weightDecay,
    int* status) {
    if (status) *status = -1;
    if (ensure_init() != 0 || ensure_adamw_pipeline() != 0) {
        if (status) *status = -2;
        return 0;
    }
    if (!params || !status || depth < 1 || depth > GPT_OBJECTIVE_MAX_DEPTH || seq <= 0 ||
        ctx < seq || vocab <= 0 || dim <= 0 || hidden <= 0 || heads <= 0 || dim % heads != 0 ||
        !isfinite(lr) || lr <= 0 || !isfinite(beta1) || beta1 < 0 || beta1 >= 1 ||
        !isfinite(beta2) || beta2 < 0 || beta2 >= 1 || !isfinite(adamEps) || adamEps <= 0 ||
        !isfinite(weightDecay) || weightDecay < 0) {
        *status = -6;
        return 0;
    }
    @autoreleasepool {
        bool m2Training = seq >= 32 && seq <= 256 && dim == 256 && heads == 4 &&
                          hidden >= dim && hidden <= 8 * dim && vocab >= 8192 && vocab <= 32768 &&
                          [gDevice.name isEqualToString:@"Apple M2 Pro"];
        bool packedQKV = m2Training && (depth >= 6 || (seq == 256 && hidden == 1024));
        bool shortTokenGradient = m2Training && seq < 256;
        int slot = ensure_gpt_objective_graph(depth, seq, ctx, vocab, dim, hidden, heads,
                                              packedQKV, shortTokenGradient);
        if (slot < 0) {
            *status = slot;
            return 0;
        }
        int paramCount = 5 + 12 * depth;
        int epsIndex = 2 + paramCount;
        size_t dLen = (size_t)dim * sizeof(float);
        size_t hLen = (size_t)hidden * sizeof(float);
        size_t tokLen = (size_t)vocab * dim * sizeof(float);
        size_t posLen = (size_t)ctx * dim * sizeof(float);
        size_t aWLen = (size_t)dim * dim * sizeof(float);
        size_t fWLen = (size_t)dim * hidden * sizeof(float);
        size_t headLen = (size_t)dim * vocab * sizeof(float);

        GOAIGPTAdamWSession* session = [GOAIGPTAdamWSession new];
        session.graph = gGPTObjectiveGraphs[slot];
        session.seq = seq;
        session.dim = dim;
        session.packedDepth = packedQKV ? depth : 0;
        MPSGraphTensor* compactRows = gGPTObjectiveOutputs[slot][1 + paramCount];
        MPSGraphTensor* rowIndex = gGPTObjectiveOutputs[slot][2 + paramCount];
        MPSGraphTensorData* indexData = nil;
        if (compactRows && rowIndex && (uint64_t)vocab * dim <= UINT32_MAX && use_indexed_adamw_pipeline(dim)) {
            id<MTLBuffer> index = [gDevice newBufferWithLength:(size_t)vocab * sizeof(int32_t)
                                                       options:MTLResourceStorageModeShared];
            if (index && m2Training && seq >= 128 && adamEps >= 0x1p-126f) {
                session.tokenReplay = new_adamw_token_replay(vocab, seq, dim);
            }
            id<MTLBuffer> seen = session.tokenReplay ? nil :
                [gDevice newBufferWithLength:(size_t)vocab options:MTLResourceStorageModeShared];
            if (index && (session.tokenReplay || seen)) {
                if (seen) memset(seen.contents, 0, (size_t)vocab);
                indexData = [[MPSGraphTensorData alloc] initWithMTLBuffer:index shape:@[@(vocab)] dataType:MPSDataTypeInt32];
                if (indexData) {
                    session.tokenGradientIndex = index;
                    session.touchedTokenRows = seen;
                } else {
                    session.tokenReplay = nil;
                }
            }
        }
        session.lr = lr;
        session.beta1 = beta1;
        session.beta2 = beta2;
        session.epsilon = adamEps;
        session.weightDecay = weightDecay;
        session.tokenBuffer = [gDevice newBufferWithLength:(size_t)seq * sizeof(float)
                                                   options:MTLResourceStorageModeShared];
        session.targetBuffer = [gDevice newBufferWithLength:(size_t)seq * sizeof(float)
                                                    options:MTLResourceStorageModeShared];
        session.lossBuffer = [gDevice newBufferWithLength:sizeof(float)
                                                  options:MTLResourceStorageModeShared];
        if (!session.graph || !session.tokenBuffer || !session.targetBuffer || !session.lossBuffer) {
            *status = -2;
            return 0;
        }

        NSMutableDictionary* feeds = [NSMutableDictionary dictionaryWithCapacity:epsIndex + 3];
        NSMutableDictionary* results = [NSMutableDictionary dictionaryWithCapacity:1 + paramCount];
        NSMutableArray* paramBuffers = [NSMutableArray arrayWithCapacity:paramCount];
        NSMutableArray* gradBuffers = [NSMutableArray arrayWithCapacity:paramCount];
        NSMutableArray* moment1Buffers = [NSMutableArray arrayWithCapacity:paramCount];
        NSMutableArray* moment2Buffers = [NSMutableArray arrayWithCapacity:paramCount];
        NSMutableArray* paramLengths = [NSMutableArray arrayWithCapacity:paramCount];
        for (int param = 0; param < paramCount; param++) {
            size_t length = gpt_objective_param_length(
                param, depth, tokLen, posLen, dLen, hLen, aWLen, fWLen, headLen);
            const void* host = (const void*)(uintptr_t)params[param];
            if (!host || length == 0) {
                *status = -6;
                return 0;
            }
            bool projection = packedQKV && gpt_qkv_part(param, depth) == 0;
            id<MTLBuffer> parameter;
            if (projection) {
                if (!params[param + 1] || !params[param + 2]) {
                    *status = -6;
                    return 0;
                }
                parameter = new_packed_qkv_buffer(params + param, dim);
                length *= 3;
            } else {
                parameter = [gDevice newBufferWithBytes:host length:length options:MTLResourceStorageModeShared];
            }
            size_t gradLength = param == 0 && session.tokenGradientIndex ? (size_t)seq * dim * sizeof(float) : length;
            id<MTLBuffer> gradient = [gDevice newBufferWithLength:gradLength options:MTLResourceStorageModeShared];
            id<MTLBuffer> moment1 = [gDevice newBufferWithLength:length options:MTLResourceStorageModeShared];
            id<MTLBuffer> moment2 = [gDevice newBufferWithLength:length options:MTLResourceStorageModeShared];
            if (!parameter || !gradient || !moment1 || !moment2) {
                *status = -2;
                return 0;
            }
            memset(moment1.contents, 0, length);
            memset(moment2.contents, 0, length);
            [paramBuffers addObject:parameter];
            [gradBuffers addObject:gradient];
            [moment1Buffers addObject:moment1];
            [moment2Buffers addObject:moment2];
            [paramLengths addObject:@(length)];
            MPSGraphTensor* input = gGPTObjectiveInputs[slot][2 + param];
            MPSGraphTensor* output = param == 0 && indexData ? compactRows : gGPTObjectiveOutputs[slot][1 + param];
            MPSGraphTensorData* feed = [[MPSGraphTensorData alloc] initWithMTLBuffer:parameter
                shape:input.shape dataType:MPSDataTypeFloat32];
            MPSGraphTensorData* result = [[MPSGraphTensorData alloc] initWithMTLBuffer:gradient
                shape:output.shape dataType:MPSDataTypeFloat32];
            if (!feed || !result) {
                *status = -2;
                return 0;
            }
            feeds[input] = feed;
            results[output] = result;
            if (projection) param += 2;
        }
        session.paramBuffers = paramBuffers;
        session.gradBuffers = gradBuffers;
        session.moment1Buffers = moment1Buffers;
        session.moment2Buffers = moment2Buffers;
        session.paramLengths = paramLengths;

        MPSGraphTensorData* tokenData = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:session.tokenBuffer shape:@[@(seq)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData* targetData = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:session.targetBuffer shape:@[@(seq)] dataType:MPSDataTypeFloat32];
        if (!tokenData || !targetData) {
            *status = -2;
            return 0;
        }
        feeds[gGPTObjectiveInputs[slot][0]] = tokenData;
        feeds[gGPTObjectiveInputs[slot][1]] = targetData;
        float epsilonValues[3] = {eps1, eps2, finalEps};
        for (int i = 0; i < 3; i++) {
            id<MTLBuffer> buffer = [gDevice newBufferWithBytes:&epsilonValues[i] length:sizeof(float)
                                                       options:MTLResourceStorageModeShared];
            MPSGraphTensorData* data = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:buffer shape:@[@1] dataType:MPSDataTypeFloat32];
            if (!buffer || !data) {
                *status = -2;
                return 0;
            }
            feeds[gGPTObjectiveInputs[slot][epsIndex + i]] = data;
        }
        session.feeds = feeds;

        MPSGraphTensorData* lossData = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:session.lossBuffer shape:@[@1] dataType:MPSDataTypeFloat32];
        if (!lossData) {
            *status = -2;
            return 0;
        }
        results[gGPTObjectiveOutputs[slot][0]] = lossData;
        if (indexData) results[rowIndex] = indexData;
        session.results = results;
        *status = 0;
        return (uintptr_t)CFBridgingRetain(session);
    }
}

int mtl_gpt_adamw_session_step(
    uintptr_t handle, const float* tokenIndices, const float* targets, float* loss) {
    if (ensure_init() != 0) return -1;
    if (!handle || !tokenIndices || !targets || !loss) return -6;
    OP_BEGIN;
    @autoreleasepool {
        GOAIGPTAdamWSession* session = (__bridge GOAIGPTAdamWSession*)(void*)handle;
        memcpy(session.tokenBuffer.contents, tokenIndices, (size_t)session.seq * sizeof(float));
        memcpy(session.targetBuffer.contents, targets, (size_t)session.seq * sizeof(float));
        MPSCommandBuffer* commandBuffer = [MPSCommandBuffer commandBufferFromCommandQueue:gQueue];
        if (!commandBuffer) return -3;
        if (session.step == INT_MAX) return -6;
        int nextStep = session.step + 1;
        adamw_token_batch batch = {0};
        if (session.tokenReplay) {
            int rc = prepare_adamw_token_batch(session, tokenIndices, nextStep, &batch);
            if (rc != 0) return rc;
            rc = encode_adamw_token_replay(commandBuffer, session, batch.materialize, false);
            if (rc != 0) return rc;
        }
        [session.graph encodeToCommandBuffer:commandBuffer feeds:session.feeds targetOperations:nil
                           resultsDictionary:session.results executionDescriptor:nil];
        int updateStatus = encode_adamw_updates(
            commandBuffer, session.paramBuffers, session.gradBuffers,
            session.moment1Buffers, session.moment2Buffers, session.paramLengths,
            session.tokenGradientIndex, session.touchedTokenRows, session.tokenReplay ? 1 : 0,
            session.dim, nextStep, session.lr, session.beta1, session.beta2,
            session.epsilon, session.weightDecay);
        if (updateStatus != 0) return updateStatus;
        if (session.tokenReplay) {
            int rc = encode_adamw_active_tokens(commandBuffer, session, batch.active, nextStep);
            if (rc != 0) return rc;
        }
        [commandBuffer commit];
        [commandBuffer waitUntilCompleted];
        if (commandBuffer.status != MTLCommandBufferStatusCompleted) return -4;
        session.step = nextStep;
        if (session.tokenReplay) session.tokenReplay.sweepOffset = batch.nextSweepOffset;
        memcpy(loss, session.lossBuffer.contents, sizeof(float));
        return 0;
    }
}

int mtl_gpt_adamw_session_sync(uintptr_t handle, const uintptr_t* params) {
    if (!handle || !params) return -6;
    @autoreleasepool {
        GOAIGPTAdamWSession* session = (__bridge GOAIGPTAdamWSession*)(void*)handle;
        if (session.tokenReplay && session.step > 0) {
            MPSCommandBuffer* commandBuffer = [MPSCommandBuffer commandBufferFromCommandQueue:gQueue];
            if (!commandBuffer) return -3;
            int rc = encode_adamw_token_replay(commandBuffer, session, session.tokenReplay.vocab, true);
            if (rc != 0) return rc;
            [commandBuffer commit];
            [commandBuffer waitUntilCompleted];
            if (commandBuffer.status != MTLCommandBufferStatusCompleted) return -4;
        }
        NSUInteger hostIndex = 0;
        for (NSUInteger param = 0; param < session.paramBuffers.count; param++, hostIndex++) {
            void* host = (void*)(uintptr_t)params[hostIndex];
            size_t length = [session.paramLengths[param] unsignedLongLongValue];
            if (!host || length == 0) return -6;
            const float* src = [session.paramBuffers[param] contents];
            if (gpt_qkv_part((int)hostIndex, session.packedDepth) == 0) {
                if (!params[hostIndex + 1] || !params[hostIndex + 2]) return -6;
                size_t dim = (size_t)session.dim;
                for (size_t row = 0; row < dim; row++) {
                    for (int part = 0; part < 3; part++) {
                        float* dst = (float*)params[hostIndex + part];
                        memcpy(dst + row * dim, src + (row * 3 + part) * dim, dim * sizeof(float));
                    }
                }
                hostIndex += 2;
            } else {
                memcpy(host, src, length);
            }
        }
        return 0;
    }
}

int mtl_gpt_adamw_session_close(uintptr_t handle) {
    if (!handle) return 0;
    CFRelease((CFTypeRef)(void*)handle);
    return 0;
}

// softmax_jacobian (§T399): given P=softmax(S) and dP (both [rows,cols]), compute the softmax VJP
// dS[i,j] = P[i,j]·(dP[i,j] − Σ_k P[i,k]·dP[i,k]) IN PLACE on dP (dS overwrites dP). Causal: only
// j≤i valid (P is already 0 for j>i, so masked terms drop out; the tail is set to 0). One
// 256-thread threadgroup per row (cooperative Σ). §T399 attention-backward via MPS matmuls.
static NSString* const kSoftmaxJacobianSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void softmax_jacobian(device const float* P [[buffer(0)]],\n"
     "                             device float* dP [[buffer(1)]],\n"
     "                             constant int* PP [[buffer(2)]],\n"
     "                             uint row [[threadgroup_position_in_grid]],\n"
     "                             uint lane [[thread_position_in_threadgroup]],\n"
     "                             uint tgsize [[threads_per_threadgroup]]) {\n"
     "  int rows=PP[0], cols=PP[1], causal=PP[2];\n"
     "  if ((int)row >= rows) return;\n"
     "  int base=(int)row*cols;\n"
     "  int jmax = causal ? ((int)row + 1) : cols;\n"
     "  threadgroup float red[256];\n"
     "  float part=0.0f;\n"
     "  for (int j=(int)lane;j<jmax;j+=(int)tgsize) part += P[base+j]*dP[base+j];\n"
     "  red[lane]=part; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  for (uint s=tgsize/2;s>0;s>>=1){ if(lane<s) red[lane]+=red[lane+s]; threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
     "  float delta=red[0];\n"
     "  for (int j=(int)lane;j<cols;j+=(int)tgsize){ dP[base+j] = (j<jmax) ? P[base+j]*(dP[base+j]-delta) : 0.0f; }\n"
     "}\n";

static id<MTLComputePipelineState> gSoftmaxJacobian = nil;
static int ensure_softmax_jacobian(void) {
    if (gSoftmaxJacobian != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kSoftmaxJacobianSource options:nil error:&err];
    if (lib == nil) return -10;
    id<MTLFunction> fn = [lib newFunctionWithName:@"softmax_jacobian"];
    if (fn == nil) return -11;
    gSoftmaxJacobian = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    return gSoftmaxJacobian != nil ? 0 : -12;
}

// mtl_mha_backward_mps (§T399): the attention backward as MPS matmuls — the backward analog of
// §T394's forward. §T399 measured the hand flash-backward at 70ms (54× the 1.3ms forward), the
// training-step bottleneck. Per head: recompute S=scale·Q·Kᵀ → P=softmax(S) → dV=Pᵀ·dO ,
// dP=dO·Vᵀ → dS=softmax_jacobian(P,dP) → dQ=scale·dS·K , dK=scale·dSᵀ·Q — all MPS over strided
// head views + one softmax + one jacobian, in one command buffer (S,dP scratch reused, hazard
// tracking orders). MHA only (kvHeads==heads, window==0); GQA/window fall back to the flash-backward.
int mtl_mha_backward_mps(const float* Q, const float* K, const float* V, const float* dO,
                         float* dQ, float* dK, float* dV,
                         int seq, int dm, int heads, int dk, int causal, int kvHeads, float scale) {
    if (ensure_init() != 0) return -1;
    if (ensure_softmax_causal() != 0) return -5;
    if (ensure_softmax_jacobian() != 0) return -6;
    @autoreleasepool {
        int kvDim = kvHeads * dk;
        int rep = heads / kvHeads; // query heads per kv head (GQA); 1 for standard MHA
        size_t qLen = (size_t)seq * dm * sizeof(float);
        size_t kvLen = (size_t)seq * kvDim * sizeof(float);
        size_t sLen = (size_t)seq * seq * sizeof(float);
        id<MTLBuffer> qb  = [gDevice newBufferWithBytes:Q  length:qLen  options:MTLResourceStorageModeShared];
        id<MTLBuffer> kb  = [gDevice newBufferWithBytes:K  length:kvLen options:MTLResourceStorageModeShared];
        id<MTLBuffer> vb  = [gDevice newBufferWithBytes:V  length:kvLen options:MTLResourceStorageModeShared];
        id<MTLBuffer> dob = [gDevice newBufferWithBytes:dO length:qLen  options:MTLResourceStorageModeShared];
        id<MTLBuffer> dqb = [gDevice newBufferWithLength:qLen  options:MTLResourceStorageModeShared];
        id<MTLBuffer> dkb = [gDevice newBufferWithLength:kvLen options:MTLResourceStorageModeShared];
        id<MTLBuffer> dvb = [gDevice newBufferWithLength:kvLen options:MTLResourceStorageModeShared];
        id<MTLBuffer> sb  = [gDevice newBufferWithLength:sLen options:MTLResourceStorageModeShared];
        id<MTLBuffer> dpb = [gDevice newBufferWithLength:sLen options:MTLResourceStorageModeShared];
        if (!qb||!kb||!vb||!dob||!dqb||!dkb||!dvb||!sb||!dpb) return -2;

        int P3[3] = {seq, seq, causal};

        MPSMatrixDescriptor* hDesc  = [MPSMatrixDescriptor matrixDescriptorWithRows:seq columns:dk rowBytes:(size_t)dm*sizeof(float) dataType:MPSDataTypeFloat32];    // [seq,dk] window of [seq,dm]
        MPSMatrixDescriptor* kvDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:seq columns:dk rowBytes:(size_t)kvDim*sizeof(float) dataType:MPSDataTypeFloat32]; // [seq,dk] window of [seq,kvDim]
        MPSMatrixDescriptor* sDesc  = [MPSMatrixDescriptor matrixDescriptorWithRows:seq columns:seq rowBytes:(size_t)seq*sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrixMultiplication* mmQK  = [[MPSMatrixMultiplication alloc] initWithDevice:gDevice transposeLeft:NO  transposeRight:YES resultRows:seq resultColumns:seq interiorColumns:dk  alpha:scale beta:0.0]; // S=scale·Q·Kᵀ
        MPSMatrixMultiplication* mmdP  = [[MPSMatrixMultiplication alloc] initWithDevice:gDevice transposeLeft:NO  transposeRight:YES resultRows:seq resultColumns:seq interiorColumns:dk  alpha:1.0   beta:0.0]; // dP=dO·Vᵀ
        MPSMatrixMultiplication* mmdQ  = [[MPSMatrixMultiplication alloc] initWithDevice:gDevice transposeLeft:NO  transposeRight:NO  resultRows:seq resultColumns:dk  interiorColumns:seq alpha:scale beta:0.0]; // dQ=scale·dS·K
        // dV/dK accumulate across the rep query heads sharing a kv head (GQA): beta=0 for the first
        // query head of each group (h%rep==0), beta=1 for the rest. For MHA rep=1 → always beta=0.
        MPSMatrixMultiplication* mmdV0 = [[MPSMatrixMultiplication alloc] initWithDevice:gDevice transposeLeft:YES transposeRight:NO  resultRows:seq resultColumns:dk  interiorColumns:seq alpha:1.0   beta:0.0]; // dV=Pᵀ·dO
        MPSMatrixMultiplication* mmdV1 = [[MPSMatrixMultiplication alloc] initWithDevice:gDevice transposeLeft:YES transposeRight:NO  resultRows:seq resultColumns:dk  interiorColumns:seq alpha:1.0   beta:1.0];
        MPSMatrixMultiplication* mmdK0 = [[MPSMatrixMultiplication alloc] initWithDevice:gDevice transposeLeft:YES transposeRight:NO  resultRows:seq resultColumns:dk  interiorColumns:seq alpha:scale beta:0.0]; // dK=scale·dSᵀ·Q
        MPSMatrixMultiplication* mmdK1 = [[MPSMatrixMultiplication alloc] initWithDevice:gDevice transposeLeft:YES transposeRight:NO  resultRows:seq resultColumns:dk  interiorColumns:seq alpha:scale beta:1.0];

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        for (int h = 0; h < heads; h++) {
            int kvh = h / rep;
            size_t hoff  = (size_t)h*dk*sizeof(float);   // query-head window stride dm
            size_t kvoff = (size_t)kvh*dk*sizeof(float);  // kv-head window stride kvDim
            MPSMatrix* mQ  = [[MPSMatrix alloc] initWithBuffer:qb  offset:hoff  descriptor:hDesc];
            MPSMatrix* mK  = [[MPSMatrix alloc] initWithBuffer:kb  offset:kvoff descriptor:kvDesc];
            MPSMatrix* mV  = [[MPSMatrix alloc] initWithBuffer:vb  offset:kvoff descriptor:kvDesc];
            MPSMatrix* mdO = [[MPSMatrix alloc] initWithBuffer:dob offset:hoff  descriptor:hDesc];
            MPSMatrix* mdQ = [[MPSMatrix alloc] initWithBuffer:dqb offset:hoff  descriptor:hDesc];
            MPSMatrix* mdK = [[MPSMatrix alloc] initWithBuffer:dkb offset:kvoff descriptor:kvDesc];
            MPSMatrix* mdV = [[MPSMatrix alloc] initWithBuffer:dvb offset:kvoff descriptor:kvDesc];
            MPSMatrix* mS  = [[MPSMatrix alloc] initWithBuffer:sb  offset:0 descriptor:sDesc];
            MPSMatrix* mdP = [[MPSMatrix alloc] initWithBuffer:dpb offset:0 descriptor:sDesc];
            int firstInGroup = (h % rep) == 0;
            // S = scale·Q·Kᵀ ; P = softmax(S)
            [mmQK encodeToCommandBuffer:cmd leftMatrix:mQ rightMatrix:mK resultMatrix:mS];
            id<MTLComputeCommandEncoder> e1 = [cmd computeCommandEncoder];
            [e1 setComputePipelineState:gSoftmaxCausal];
            [e1 setBuffer:sb offset:0 atIndex:0]; [e1 setBytes:P3 length:sizeof(P3) atIndex:1];
            [e1 dispatchThreadgroups:MTLSizeMake(seq,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [e1 endEncoding];
            // dV += Pᵀ·dO (accumulate per kv head) ; dP = dO·Vᵀ
            [(firstInGroup ? mmdV0 : mmdV1) encodeToCommandBuffer:cmd leftMatrix:mS rightMatrix:mdO resultMatrix:mdV];
            [mmdP encodeToCommandBuffer:cmd leftMatrix:mdO rightMatrix:mV resultMatrix:mdP];
            // dS = P ⊙ (dP − rowsum(P⊙dP))  (in place on dpb)
            id<MTLComputeCommandEncoder> e2 = [cmd computeCommandEncoder];
            [e2 setComputePipelineState:gSoftmaxJacobian];
            [e2 setBuffer:sb offset:0 atIndex:0]; [e2 setBuffer:dpb offset:0 atIndex:1]; [e2 setBytes:P3 length:sizeof(P3) atIndex:2];
            [e2 dispatchThreadgroups:MTLSizeMake(seq,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [e2 endEncoding];
            // dQ = scale·dS·K (per query head) ; dK += scale·dSᵀ·Q (accumulate per kv head)
            [mmdQ encodeToCommandBuffer:cmd leftMatrix:mdP rightMatrix:mK resultMatrix:mdQ];
            [(firstInGroup ? mmdK0 : mmdK1) encodeToCommandBuffer:cmd leftMatrix:mdP rightMatrix:mQ resultMatrix:mdK];
        }
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        memcpy(dQ, dqb.contents, qLen);
        memcpy(dK, dkb.contents, kvLen);
        memcpy(dV, dvb.contents, kvLen);
        return 0;
    }
}

// RetNet retention forward (§T172). One thread per query-row n streams keys m=n..0 with an
// incremental γ-decay (decay=1 at m=n, ×γ each step down) → acc[j] += (Σ_i Q[n,i]K[m,i])·decay·V[m,j],
// a register acc[d] (d≤128) and NO [L,L] score matrix — the parallel form O=(QKᵀ⊙D)V, D_nm=γ^(n−m).
static NSString* const kRetentionSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void retention_f32(device const float* Q [[buffer(0)]],\n"
     "                          device const float* K [[buffer(1)]],\n"
     "                          device const float* V [[buffer(2)]],\n"
     "                          device float* O [[buffer(3)]],\n"
     "                          constant int* P [[buffer(4)]],\n"
     "                          constant float* FP [[buffer(5)]],\n"
     "                          uint gid [[thread_position_in_grid]]) {\n"
     "  int L=P[0], dk=P[1], dv=P[2]; float gamma=FP[0];\n"
     "  if ((int)gid >= L) return;\n"
     "  int n=gid; float acc[128]; for(int j=0;j<dv;j++) acc[j]=0.0f;\n"
     "  float decay=1.0f;\n"
     "  for (int m=n;m>=0;m--){\n"
     "    float dot=0.0f; for(int i=0;i<dk;i++) dot+=Q[n*dk+i]*K[m*dk+i];\n"
     "    float pm=dot*decay;\n"
     "    for(int j=0;j<dv;j++) acc[j]+=pm*V[m*dv+j];\n"
     "    decay*=gamma;\n"
     "  }\n"
     "  for(int j=0;j<dv;j++) O[n*dv+j]=acc[j];\n"
     "}\n";

static id<MTLComputePipelineState> gRetention = nil;

static int ensure_retention(void) {
    if (gRetention != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kRetentionSource options:nil error:&err];
    if (lib == nil) return -10;
    id<MTLFunction> fn = [lib newFunctionWithName:@"retention_f32"];
    if (fn == nil) return -11;
    gRetention = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    return gRetention != nil ? 0 : -12;
}

int mtl_retention_f32(const float* Q, const float* K, const float* V, float* O,
                      int L, int dk, int dv, float gamma) {
    if (ensure_init() != 0) return -1;
    if (ensure_retention() != 0) return -5;
    OP_BEGIN;
    @autoreleasepool {
        size_t lenqk = (size_t)L * dk * sizeof(float); // Q,K are [L,dk]
        size_t lenvo = (size_t)L * dv * sizeof(float);  // V,O are [L,dv]
        id<MTLBuffer> qb = pool_in(Q, lenqk);
        id<MTLBuffer> kb = pool_in(K, lenqk);
        id<MTLBuffer> vb = pool_in(V, lenvo);
        id<MTLBuffer> ob = pool_buf(lenvo);
        int P[3] = {L, dk, dv};
        float FP[1] = {gamma};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        id<MTLBuffer> fpb = pool_in(FP, sizeof(FP));
        if (qb == nil || kb == nil || vb == nil || ob == nil || pb == nil || fpb == nil) return -2;

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:gRetention];
        [enc setBuffer:qb offset:0 atIndex:0];
        [enc setBuffer:kb offset:0 atIndex:1];
        [enc setBuffer:vb offset:0 atIndex:2];
        [enc setBuffer:ob offset:0 atIndex:3];
        [enc setBuffer:pb offset:0 atIndex:4];
        [enc setBuffer:fpb offset:0 atIndex:5];
        NSUInteger tg = 64; // register-heavy kernel (acc[128]); see §T337 note at mha_f32
        if ((NSUInteger)L < tg) tg = (NSUInteger)L;
        [enc dispatchThreads:MTLSizeMake(L, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(O, ob.contents, lenvo);
        return 0;
    }
}

// RetNet retention backward (§T174). One thread per query-row n: writes its own dQ row (register)
// and ATOMICALLY accumulates into the shared dK/dV (row m gets contributions from every n≥m), exactly
// like mha_bwd. dK/dV buffers start pre-zeroed. Forward O=(A⊙D)V, P=A⊙D; dQ_n=Σ_{m≤n}dA_nm·K_m,
// dK_m+=dA_nm·Q_n, dV_m+=P_nm·dO_n, dA_nm=(Σ_j dO_nj V_mj)·γ^(n−m). d≤128.
static NSString* const kRetentionBwdSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void retention_bwd_f32(device const float* Q [[buffer(0)]],\n"
     "                              device const float* K [[buffer(1)]],\n"
     "                              device const float* V [[buffer(2)]],\n"
     "                              device const float* dO [[buffer(3)]],\n"
     "                              device float* dQ [[buffer(4)]],\n"
     "                              device atomic_float* dK [[buffer(5)]],\n"
     "                              device atomic_float* dV [[buffer(6)]],\n"
     "                              constant int* P [[buffer(7)]],\n"
     "                              constant float* FP [[buffer(8)]],\n"
     "                              uint gid [[thread_position_in_grid]]) {\n"
     "  int L=P[0], dk=P[1], dv=P[2]; float gamma=FP[0];\n"
     "  if ((int)gid >= L) return;\n"
     "  int n=gid; float dqloc[128]; for(int i=0;i<dk;i++) dqloc[i]=0.0f;\n"
     "  float decay=1.0f;\n"
     "  for (int m=n;m>=0;m--){\n"
     "    float a=0.0f; for(int i=0;i<dk;i++) a+=Q[n*dk+i]*K[m*dk+i];\n"
     "    float pnm=a*decay;\n"
     "    float dp=0.0f;\n"
     "    for(int j=0;j<dv;j++){ float gnj=dO[n*dv+j]; dp+=gnj*V[m*dv+j];\n"
     "      atomic_fetch_add_explicit(&dV[m*dv+j], pnm*gnj, memory_order_relaxed); }\n"
     "    float dA=dp*decay;\n"
     "    for(int i=0;i<dk;i++){ dqloc[i]+=dA*K[m*dk+i];\n"
     "      atomic_fetch_add_explicit(&dK[m*dk+i], dA*Q[n*dk+i], memory_order_relaxed); }\n"
     "    decay*=gamma;\n"
     "  }\n"
     "  for(int i=0;i<dk;i++) dQ[n*dk+i]=dqloc[i];\n"
     "}\n";

static id<MTLComputePipelineState> gRetentionBwd = nil;

static int ensure_retention_bwd(void) {
    if (gRetentionBwd != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kRetentionBwdSource options:nil error:&err];
    if (lib == nil) return -10;
    id<MTLFunction> fn = [lib newFunctionWithName:@"retention_bwd_f32"];
    if (fn == nil) return -11;
    gRetentionBwd = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    return gRetentionBwd != nil ? 0 : -12;
}

int mtl_retention_backward_f32(const float* Q, const float* K, const float* V, const float* dO,
                               float* dQ, float* dK, float* dV, int L, int dk, int dv, float gamma) {
    if (ensure_init() != 0) return -1;
    if (ensure_retention_bwd() != 0) return -5;
    OP_BEGIN;
    @autoreleasepool {
        size_t lenqk = (size_t)L * dk * sizeof(float); // Q,K,dQ,dK are [L,dk]
        size_t lenvo = (size_t)L * dv * sizeof(float);  // V,dO,dV are [L,dv]
        id<MTLBuffer> qb = pool_in(Q, lenqk);
        id<MTLBuffer> kb = pool_in(K, lenqk);
        id<MTLBuffer> vb = pool_in(V, lenvo);
        id<MTLBuffer> dob = pool_in(dO, lenvo);
        id<MTLBuffer> dqb = pool_buf(lenqk);
        id<MTLBuffer> dkb = pool_buf(lenqk);
        id<MTLBuffer> dvb = pool_buf(lenvo);
        if (!qb || !kb || !vb || !dob || !dqb || !dkb || !dvb) return -2;
        memset(dkb.contents, 0, lenqk); // atomic accumulators must start at zero
        memset(dvb.contents, 0, lenvo);

        int P[3] = {L, dk, dv};
        float FP[1] = {gamma};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        id<MTLBuffer> fpb = pool_in(FP, sizeof(FP));
        if (!pb || !fpb) return -2;

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:gRetentionBwd];
        [enc setBuffer:qb offset:0 atIndex:0];
        [enc setBuffer:kb offset:0 atIndex:1];
        [enc setBuffer:vb offset:0 atIndex:2];
        [enc setBuffer:dob offset:0 atIndex:3];
        [enc setBuffer:dqb offset:0 atIndex:4];
        [enc setBuffer:dkb offset:0 atIndex:5];
        [enc setBuffer:dvb offset:0 atIndex:6];
        [enc setBuffer:pb offset:0 atIndex:7];
        [enc setBuffer:fpb offset:0 atIndex:8];
        NSUInteger tg = 64; // register-heavy kernel (dqloc[128]); see §T337 note at mha_f32
        if ((NSUInteger)L < tg) tg = (NSUInteger)L;
        [enc dispatchThreads:MTLSizeMake(L, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(dQ, dqb.contents, lenqk);
        memcpy(dK, dkb.contents, lenqk);
        memcpy(dV, dvb.contents, lenvo);
        return 0;
    }
}

// SDPA backward kernel. One thread per (head, query row) recomputes the softmax
// (max/sum/dot passes mirroring the reference), writes its own dQ row directly,
// and atomically accumulates into the shared dK/dV. dQloc is a fixed-size register
// array so dk is bounded at 128.
static NSString* const kMHABwdSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void mha_bwd_f32(device const float* Q [[buffer(0)]],\n"
     "                        device const float* K [[buffer(1)]],\n"
     "                        device const float* V [[buffer(2)]],\n"
     "                        device const float* dO [[buffer(3)]],\n"
     "                        device float* dQ [[buffer(4)]],\n"
     "                        device atomic_float* dK [[buffer(5)]],\n"
     "                        device atomic_float* dV [[buffer(6)]],\n"
     "                        constant int* P [[buffer(7)]],\n"
     "                        constant float* FP [[buffer(8)]],\n"
     "                        uint gid [[thread_position_in_grid]]) {\n"
     "  int sq=P[0], sk=P[1], dm=P[2], heads=P[3], kvHeads=P[4], dk=P[5], causal=P[6], window=P[7];\n"
     "  float scale=FP[0];\n"
     "  if ((int)gid >= heads*sq) return;\n"
     "  int h=gid/sq, i=gid%sq;\n"
     "  int rep=heads/kvHeads, dkv=kvHeads*dk;\n"
     "  int qOff=h*dk, kvOff=(h/rep)*dk, off=sk-sq;\n"
     "  int jmax = causal ? (off+i+1) : sk;\n"
     "  int jmin = (window>0 && off+i-window+1>0) ? (off+i-window+1) : 0;\n"
     "  float m=-INFINITY;\n"
     "  for (int j=jmin;j<jmax;j++){ float s=0; for(int d=0;d<dk;d++) s+=Q[i*dm+qOff+d]*K[j*dkv+kvOff+d]; s*=scale; if(s>m) m=s; }\n"
     "  float sum=0;\n"
     "  for (int j=jmin;j<jmax;j++){ float s=0; for(int d=0;d<dk;d++) s+=Q[i*dm+qOff+d]*K[j*dkv+kvOff+d]; sum+=exp(s*scale-m); }\n"
     "  float dot=0;\n"
     "  for (int j=jmin;j<jmax;j++){ float s=0; for(int d=0;d<dk;d++) s+=Q[i*dm+qOff+d]*K[j*dkv+kvOff+d]; float a=exp(s*scale-m)/sum; float da=0; for(int d=0;d<dk;d++) da+=dO[i*dm+qOff+d]*V[j*dkv+kvOff+d]; dot+=a*da; }\n"
     "  float dQloc[128]; for(int d=0;d<dk;d++) dQloc[d]=0;\n"
     "  for (int j=jmin;j<jmax;j++){ float s=0; for(int d=0;d<dk;d++) s+=Q[i*dm+qOff+d]*K[j*dkv+kvOff+d]; float a=exp(s*scale-m)/sum; float da=0; for(int d=0;d<dk;d++) da+=dO[i*dm+qOff+d]*V[j*dkv+kvOff+d]; float dS=scale*a*(da-dot);\n"
     "    for(int d=0;d<dk;d++){ atomic_fetch_add_explicit(&dV[j*dkv+kvOff+d], a*dO[i*dm+qOff+d], memory_order_relaxed); atomic_fetch_add_explicit(&dK[j*dkv+kvOff+d], dS*Q[i*dm+qOff+d], memory_order_relaxed); dQloc[d]+=dS*K[j*dkv+kvOff+d]; } }\n"
     "  for(int d=0;d<dk;d++) dQ[i*dm+qOff+d]=dQloc[d];\n"
     "}\n";

static id<MTLComputePipelineState> gMHABwd = nil;

static int ensure_mha_bwd(void) {
    if (gMHABwd != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kMHABwdSource options:nil error:&err];
    if (lib == nil) return -5;
    id<MTLFunction> fn = [lib newFunctionWithName:@"mha_bwd_f32"];
    if (fn == nil) return -5;
    gMHABwd = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    return gMHABwd != nil ? 0 : -5;
}

int mtl_mha_backward_f32(const float* Q, const float* K, const float* V, const float* dO,
                         float* dQ, float* dK, float* dV,
                         int sq, int sk, int dm, int heads, int kvHeads, int dk,
                         int causal, int window, float scale) {
    if (ensure_init() != 0) return -1;
    if (ensure_mha_bwd() != 0) return -5;
    OP_BEGIN;
    @autoreleasepool {
        int dkv = kvHeads * dk;
        size_t qLen = (size_t)sq * dm * sizeof(float);
        size_t kvLen = (size_t)sk * dkv * sizeof(float);

        id<MTLBuffer> qb = pool_in(Q, qLen);
        id<MTLBuffer> kb = pool_in(K, kvLen);
        id<MTLBuffer> vb = pool_in(V, kvLen);
        id<MTLBuffer> dob = pool_in(dO, qLen);
        id<MTLBuffer> dqb = pool_buf(qLen);
        id<MTLBuffer> dkb = pool_buf(kvLen);
        id<MTLBuffer> dvb = pool_buf(kvLen);
        if (!qb || !kb || !vb || !dob || !dqb || !dkb || !dvb) return -2;
        memset(dkb.contents, 0, kvLen); // atomic accumulators must start at zero
        memset(dvb.contents, 0, kvLen);

        int P[8] = {sq, sk, dm, heads, kvHeads, dk, causal, window};
        float FP[1] = {scale};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        id<MTLBuffer> fpb = pool_in(FP, sizeof(FP));
        if (!pb || !fpb) return -2;

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:gMHABwd];
        [enc setBuffer:qb offset:0 atIndex:0];
        [enc setBuffer:kb offset:0 atIndex:1];
        [enc setBuffer:vb offset:0 atIndex:2];
        [enc setBuffer:dob offset:0 atIndex:3];
        [enc setBuffer:dqb offset:0 atIndex:4];
        [enc setBuffer:dkb offset:0 atIndex:5];
        [enc setBuffer:dvb offset:0 atIndex:6];
        [enc setBuffer:pb offset:0 atIndex:7];
        [enc setBuffer:fpb offset:0 atIndex:8];
        int total = heads * sq;
        NSUInteger tg = 64; // register-heavy kernel (dQloc[128]); see §T337 note at mha_f32
        if ((NSUInteger)total < tg) tg = (NSUInteger)total;
        [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(dQ, dqb.contents, qLen);
        memcpy(dK, dkb.contents, kvLen);
        memcpy(dV, dvb.contents, kvLen);
        return 0;
    }
}

// 2-D convolution (cross-correlation) forward as im2col + MPS GEMM (§T341). The
// naive one-thread-per-output kernel peaked at ~105 GFLOP/s while the MPS matmul
// sustains ~1200 — so the convolution is lowered to a matrix multiply:
//   col[c·KH·KW + ky·KW + kx, (n·ho+oy)·wo + ox] = X[n,c,oy·stride+ky−pad,ox·stride+kx−pad] (0 when padded)
//   gemm = W[F, C·KH·KW] · col                     (weights are already row-major [F, C·KH·KW])
//   Out[n,f,oy,ox] = gemm[f, (n·ho+oy)·wo + ox] + B[f]
// im2col writes every col element (padding writes 0), MPS runs beta:0.0, and the
// scatter kernel writes every output element — pooled buffers stay stale-safe.
static NSString* const kIm2ColSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void im2col_f32(device const float* X [[buffer(0)]],\n"
     "                       device float* COL [[buffer(1)]],\n"
     "                       constant int* P [[buffer(2)]],\n"
     "                       uint gid [[thread_position_in_grid]]) {\n"
     "  int N=P[0],C=P[1],H=P[2],Wd=P[3],KH=P[5],KW=P[6],stride=P[7],pad=P[8],ho=P[9],wo=P[10];\n"
     "  int cols=N*ho*wo; int rows=C*KH*KW;\n"
     "  if ((int)gid >= rows*cols) return;\n"
     "  int row=(int)gid/cols, col=(int)gid%cols;\n"
     "  int kx=row%KW; int ky=(row/KW)%KH; int c=row/(KW*KH);\n"
     "  int ox=col%wo; int oy=(col/wo)%ho; int n=col/(wo*ho);\n"
     "  int iy=oy*stride+ky-pad, ix=ox*stride+kx-pad;\n"
     "  float v = (iy<0||iy>=H||ix<0||ix>=Wd) ? 0.0f : X[((n*C+c)*H+iy)*Wd+ix];\n"
     "  COL[gid]=v;\n"
     "}\n";

// colout_f32 scatters the GEMM result [F, N·ho·wo] into the NCHW output layout and
// adds the bias. One thread per output element.
static NSString* const kColOutSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void colout_f32(device const float* G [[buffer(0)]],\n"
     "                       device const float* B [[buffer(1)]],\n"
     "                       device float* O [[buffer(2)]],\n"
     "                       constant int* P [[buffer(3)]],\n"
     "                       uint gid [[thread_position_in_grid]]) {\n"
     "  int N=P[0],F=P[4],ho=P[9],wo=P[10];\n"
     "  if ((int)gid >= N*F*ho*wo) return;\n"
     "  int idx=gid; int ox=idx%wo; idx/=wo; int oy=idx%ho; idx/=ho; int f=idx%F; int n=idx/F;\n"
     "  int cols=N*ho*wo;\n"
     "  O[gid] = G[f*cols + (n*ho+oy)*wo + ox] + B[f];\n"
     "}\n";

static id<MTLComputePipelineState> gIm2Col = nil;
static id<MTLComputePipelineState> gColOut = nil;

static int ensure_conv2d(void) {
    if (gIm2Col != nil && gColOut != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib1 = [gDevice newLibraryWithSource:kIm2ColSource options:nil error:&err];
    if (lib1 == nil) return -6;
    id<MTLFunction> fn1 = [lib1 newFunctionWithName:@"im2col_f32"];
    if (fn1 == nil) return -6;
    gIm2Col = [gDevice newComputePipelineStateWithFunction:fn1 error:&err];
    if (gIm2Col == nil) return -6;
    id<MTLLibrary> lib2 = [gDevice newLibraryWithSource:kColOutSource options:nil error:&err];
    if (lib2 == nil) return -6;
    id<MTLFunction> fn2 = [lib2 newFunctionWithName:@"colout_f32"];
    if (fn2 == nil) return -6;
    gColOut = [gDevice newComputePipelineStateWithFunction:fn2 error:&err];
    return gColOut != nil ? 0 : -6;
}

int mtl_conv2d_f32(const float* X, const float* W, const float* B, float* Out,
                   int N, int C, int H, int Wd, int F, int KH, int KW,
                   int stride, int pad, int ho, int wo) {
    if (ensure_init() != 0) return -1;
    if (ensure_conv2d() != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        int rows = C * KH * KW;   // GEMM interior dim
        int cols = N * ho * wo;   // GEMM result columns
        size_t xLen = (size_t)N * C * H * Wd * sizeof(float);
        size_t wLen = (size_t)F * rows * sizeof(float);
        size_t bLen = (size_t)F * sizeof(float);
        size_t colLen = (size_t)rows * cols * sizeof(float);
        size_t gemmLen = (size_t)F * cols * sizeof(float);
        size_t oLen = (size_t)N * F * ho * wo * sizeof(float);

        id<MTLBuffer> xb = pool_in(X, xLen);
        id<MTLBuffer> wb = pool_in(W, wLen);
        id<MTLBuffer> bb = pool_in(B, bLen);
        id<MTLBuffer> colb = pool_buf(colLen);
        id<MTLBuffer> gb = pool_buf(gemmLen);
        id<MTLBuffer> ob = pool_buf(oLen);
        int P[11] = {N, C, H, Wd, F, KH, KW, stride, pad, ho, wo};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        if (xb == nil || wb == nil || bb == nil || colb == nil || gb == nil || ob == nil || pb == nil) return -2;

        MPSMatrixDescriptor* wDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:F columns:rows rowBytes:(size_t)rows * sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* colDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols rowBytes:(size_t)cols * sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* gDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:F columns:cols rowBytes:(size_t)cols * sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrix* mW = [[MPSMatrix alloc] initWithBuffer:wb descriptor:wDesc];
        MPSMatrix* mCol = [[MPSMatrix alloc] initWithBuffer:colb descriptor:colDesc];
        MPSMatrix* mG = [[MPSMatrix alloc] initWithBuffer:gb descriptor:gDesc];
        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:gDevice transposeLeft:NO transposeRight:NO
            resultRows:F resultColumns:cols interiorColumns:rows alpha:1.0 beta:0.0];

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;

        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:gIm2Col];
        [enc setBuffer:xb offset:0 atIndex:0];
        [enc setBuffer:colb offset:0 atIndex:1];
        [enc setBuffer:pb offset:0 atIndex:2];
        int colTotal = rows * cols;
        NSUInteger tg1 = 256; // elementwise, huge thread count (§T339 rule)
        if ((NSUInteger)colTotal < tg1) tg1 = (NSUInteger)colTotal;
        [enc dispatchThreads:MTLSizeMake(colTotal, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg1, 1, 1)];
        [enc endEncoding];

        [mm encodeToCommandBuffer:cmd leftMatrix:mW rightMatrix:mCol resultMatrix:mG];

        id<MTLComputeCommandEncoder> enc2 = [cmd computeCommandEncoder];
        [enc2 setComputePipelineState:gColOut];
        [enc2 setBuffer:gb offset:0 atIndex:0];
        [enc2 setBuffer:bb offset:0 atIndex:1];
        [enc2 setBuffer:ob offset:0 atIndex:2];
        [enc2 setBuffer:pb offset:0 atIndex:3];
        int outTotal = N * F * ho * wo;
        NSUInteger tg2 = 256;
        if ((NSUInteger)outTotal < tg2) tg2 = (NSUInteger)outTotal;
        [enc2 dispatchThreads:MTLSizeMake(outTotal, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg2, 1, 1)];
        [enc2 endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(Out, ob.contents, oLen);
        return 0;
    }
}

// ---- native MPS convolution via MPSGraph (§T620) ----------------------------
// Apple's tuned convolution primitive. Instead of the im2col→MPS-GEMM→scatter
// lowering above (which materializes the O(N·C·K²·HW) column buffer), this hands
// the whole conv to MPSGraph's convolution2D op — implicit-GEMM / Winograd chosen
// internally by MPS, matching what torch-mps calls. NCHW source, OIHW weights
// ([F,C,KH,KW], exactly our W layout), cross-correlation (like every DL conv),
// explicit padding so ho/wo match the im2col path. Per-filter bias is folded in
// as a [1,F,1,1] broadcast add. §T622: the graph (placeholders + compiled kernel)
// is cached in a SHAPE-KEYED bounded cache (FIFO evict at CONV_CACHE_CAP), so a
// multi-layer CNN cycling several conv shapes keeps every layer's graph resident
// and pays build+compile once per distinct shape — not once per call. (The prior
// single last-shape cache missed on every layer of such a workload → per-call
// recompile ≈15-30ms.) Object-pointer statics are __strong under ARC, so slot
// assignment retains the new graph/tensors and releases the evicted ones.
#define CONV_CACHE_CAP 16
static MPSGraph*       gConvGraphs[CONV_CACHE_CAP] = {nil};
static MPSGraphTensor* gConvSrcs[CONV_CACHE_CAP]   = {nil};
static MPSGraphTensor* gConvWts[CONV_CACHE_CAP]    = {nil};
static MPSGraphTensor* gConvBiases[CONV_CACHE_CAP] = {nil};
static MPSGraphTensor* gConvOuts[CONV_CACHE_CAP]   = {nil};
// NOTE (perf grind 2026-07-15, banked negative): pre-compiling an MPSGraphExecutable
// per shape and encoding it instead of the per-call graph encode measured a WASH
// (0.97-1.03× interleaved A/B at n8c16hw32/n8c64hw56) — MPSGraph already caches its
// compiled executable internally, so the per-call encode overhead is small. Reverted.
static int gConvKeys[CONV_CACHE_CAP][11];
static int gConvValid[CONV_CACHE_CAP] = {0}; // slot occupied?
static int gConvNext = 0;                    // FIFO insertion cursor
static int gConvCacheCap = CONV_CACHE_CAP;   // effective cap (§T622 A/B: 1 == old last-shape cache)

// mtl_conv_cache_cap_set clamps the effective conv-graph cache cap to [1,CONV_CACHE_CAP],
// clears all resident graphs (ARC releases them), resets the FIFO cursor, and returns the
// previous cap. cap==1 reproduces the pre-§T622 single last-shape cache for A/B measurement.
int mtl_conv_cache_cap_set(int cap) {
    int prev = gConvCacheCap;
    if (cap < 1) cap = 1;
    if (cap > CONV_CACHE_CAP) cap = CONV_CACHE_CAP;
    for (int i = 0; i < CONV_CACHE_CAP; i++) {
        gConvGraphs[i] = nil; gConvSrcs[i] = nil; gConvWts[i] = nil;
        gConvBiases[i] = nil; gConvOuts[i] = nil; gConvValid[i] = 0;
    }
    gConvNext = 0;
    gConvCacheCap = cap;
    return prev;
}

// conv_build_graph returns the cache slot index for the given shape (building &
// storing on miss), or -6 on failure.
static int conv_build_graph(int N, int C, int H, int Wd, int F, int KH, int KW,
                            int stride, int pad, int ho, int wo) {
    int key[11] = {N, C, H, Wd, F, KH, KW, stride, pad, ho, wo};
    for (int i = 0; i < gConvCacheCap; i++)
        if (gConvValid[i] && memcmp(key, gConvKeys[i], sizeof(key)) == 0) return i;
    @autoreleasepool {
        MPSGraph* g = [MPSGraph new];
        MPSGraphTensor* src = [g placeholderWithShape:@[@(N), @(C), @(H), @(Wd)]
                                             dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor* wt  = [g placeholderWithShape:@[@(F), @(C), @(KH), @(KW)]
                                             dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor* bias = [g placeholderWithShape:@[@1, @(F), @1, @1]
                                              dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphConvolution2DOpDescriptor* d = [MPSGraphConvolution2DOpDescriptor
            descriptorWithStrideInX:stride strideInY:stride
                    dilationRateInX:1 dilationRateInY:1
                             groups:1
                        paddingLeft:pad paddingRight:pad paddingTop:pad paddingBottom:pad
                       paddingStyle:MPSGraphPaddingStyleExplicit
                         dataLayout:MPSGraphTensorNamedDataLayoutNCHW
                      weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
        if (d == nil) return -6;
        MPSGraphTensor* conv = [g convolution2DWithSourceTensor:src weightsTensor:wt
                                                     descriptor:d name:nil];
        if (conv == nil) return -6;
        MPSGraphTensor* out = [g additionWithPrimaryTensor:conv secondaryTensor:bias name:nil];
        int slot = gConvNext;                       // FIFO: overwrite oldest at cap.
        gConvGraphs[slot] = g;                       // ARC __strong: retains g,
        gConvSrcs[slot]  = src; gConvWts[slot] = wt; // releases any prior occupant.
        gConvBiases[slot] = bias; gConvOuts[slot] = out;
        memcpy(gConvKeys[slot], key, sizeof(key));
        gConvValid[slot] = 1;
        gConvNext = (slot + 1) % gConvCacheCap;
        return slot;
    }
}

// mtl_conv2d_mps_f32: same contract as mtl_conv2d_f32 but through MPSGraph's
// native convolution2D instead of im2col+GEMM. B is a length-F bias (zeros when
// the layer has none). Returns 0 on success, nonzero on failure.
int mtl_conv2d_mps_f32(const float* X, const float* W, const float* B, float* Out,
                       int N, int C, int H, int Wd, int F, int KH, int KW,
                       int stride, int pad, int ho, int wo) {
    if (ensure_init() != 0) return -1;
    OP_BEGIN;
    @autoreleasepool {
        int slot = conv_build_graph(N, C, H, Wd, F, KH, KW, stride, pad, ho, wo);
        if (slot < 0) return -6;
        size_t xLen = (size_t)N * C * H * Wd * sizeof(float);
        size_t wLen = (size_t)F * C * KH * KW * sizeof(float);
        size_t bLen = (size_t)F * sizeof(float);

        size_t oLen = (size_t)N * F * ho * wo * sizeof(float);
        id<MTLBuffer> xb = pool_in(X, xLen);
        id<MTLBuffer> wb = pool_in(W, wLen);
        id<MTLBuffer> bb = pool_in(B, bLen);
        id<MTLBuffer> ob = pool_buf(oLen);
        if (xb == nil || wb == nil || bb == nil || ob == nil) return -2;

        MPSGraphTensorData* xd = [[MPSGraphTensorData alloc] initWithMTLBuffer:xb
            shape:@[@(N), @(C), @(H), @(Wd)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData* wd = [[MPSGraphTensorData alloc] initWithMTLBuffer:wb
            shape:@[@(F), @(C), @(KH), @(KW)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData* bd = [[MPSGraphTensorData alloc] initWithMTLBuffer:bb
            shape:@[@1, @(F), @1, @1] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData* od = [[MPSGraphTensorData alloc] initWithMTLBuffer:ob
            shape:@[@(N), @(F), @(ho), @(wo)] dataType:MPSDataTypeFloat32];
        if (xd == nil || wd == nil || bd == nil || od == nil) return -2;

        // Encode into our pooled output buffer (single shared-memory memcpy back,
        // like the im2col path) rather than runWithMTLCommandQueue's own alloc+copy
        // — cuts per-call overhead that dominated small shapes.
        NSDictionary* feeds = @{gConvSrcs[slot]: xd, gConvWts[slot]: wd, gConvBiases[slot]: bd};
        MPSCommandBuffer* cmd = [MPSCommandBuffer commandBufferFromCommandQueue:gQueue];
        if (cmd == nil) return -3;
        [gConvGraphs[slot] encodeToCommandBuffer:cmd
                                    feeds:feeds
                         targetOperations:nil
                        resultsDictionary:@{gConvOuts[slot]: od}
                      executionDescriptor:nil];
        [cmd commit];
        [cmd waitUntilCompleted];
        memcpy(Out, ob.contents, oLen);
        return 0;
    }
}

// Conv2d backward kernel. One thread per output-gradient element (n,f,oy,ox)
// scatters into the shared dX/dW/dBias with atomic float adds (dX/dW/dBias passed
// in pre-zeroed).
static NSString* const kConv2DBwdSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void conv2d_bwd_f32(device const float* X [[buffer(0)]],\n"
     "                           device const float* W [[buffer(1)]],\n"
     "                           device const float* dO [[buffer(2)]],\n"
     "                           device atomic_float* dX [[buffer(3)]],\n"
     "                           device atomic_float* dW [[buffer(4)]],\n"
     "                           device atomic_float* dB [[buffer(5)]],\n"
     "                           constant int* P [[buffer(6)]],\n"
     "                           uint gid [[thread_position_in_grid]]) {\n"
     "  int N=P[0],C=P[1],H=P[2],Wd=P[3],F=P[4],KH=P[5],KW=P[6],stride=P[7],pad=P[8],ho=P[9],wo=P[10];\n"
     "  if ((int)gid >= N*F*ho*wo) return;\n"
     "  int idx=gid; int ox=idx%wo; idx/=wo; int oy=idx%ho; idx/=ho; int f=idx%F; int n=idx/F;\n"
     "  float g = dO[((n*F+f)*ho+oy)*wo+ox];\n"
     "  atomic_fetch_add_explicit(&dB[f], g, memory_order_relaxed);\n"
     "  for (int c=0;c<C;c++){\n"
     "    for (int ky=0;ky<KH;ky++){ int iy=oy*stride+ky-pad; if(iy<0||iy>=H) continue;\n"
     "      for (int kx=0;kx<KW;kx++){ int ix=ox*stride+kx-pad; if(ix<0||ix>=Wd) continue;\n"
     "        int xi=((n*C+c)*H+iy)*Wd+ix; int wi=((f*C+c)*KH+ky)*KW+kx;\n"
     "        atomic_fetch_add_explicit(&dX[xi], g*W[wi], memory_order_relaxed);\n"
     "        atomic_fetch_add_explicit(&dW[wi], g*X[xi], memory_order_relaxed); } } }\n"
     "}\n";

static id<MTLComputePipelineState> gConv2DBwd = nil;

static int ensure_conv2d_bwd(void) {
    if (gConv2DBwd != nil) return 0;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDevice newLibraryWithSource:kConv2DBwdSource options:nil error:&err];
    if (lib == nil) return -6;
    id<MTLFunction> fn = [lib newFunctionWithName:@"conv2d_bwd_f32"];
    if (fn == nil) return -6;
    gConv2DBwd = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    return gConv2DBwd != nil ? 0 : -6;
}

int mtl_conv2d_backward_f32(const float* X, const float* W, const float* dO,
                            float* dX, float* dW, float* dBias,
                            int N, int C, int H, int Wd, int F, int KH, int KW,
                            int stride, int pad, int ho, int wo) {
    if (ensure_init() != 0) return -1;
    if (ensure_conv2d_bwd() != 0) return -6;
    OP_BEGIN;
    @autoreleasepool {
        size_t xLen = (size_t)N * C * H * Wd * sizeof(float);
        size_t wLen = (size_t)F * C * KH * KW * sizeof(float);
        size_t oLen = (size_t)N * F * ho * wo * sizeof(float);
        size_t bLen = (size_t)F * sizeof(float);

        id<MTLBuffer> xb = pool_in(X, xLen);
        id<MTLBuffer> wb = pool_in(W, wLen);
        id<MTLBuffer> ob = pool_in(dO, oLen);
        id<MTLBuffer> dxb = pool_buf(xLen);
        id<MTLBuffer> dwb = pool_buf(wLen);
        id<MTLBuffer> dbb = pool_buf(bLen);
        int P[11] = {N, C, H, Wd, F, KH, KW, stride, pad, ho, wo};
        id<MTLBuffer> pb = pool_in(P, sizeof(P));
        if (xb == nil || wb == nil || ob == nil || dxb == nil || dwb == nil || dbb == nil || pb == nil) return -2;
        memset(dxb.contents, 0, xLen); // atomic accumulators start at zero
        memset(dwb.contents, 0, wLen);
        memset(dbb.contents, 0, bLen);

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:gConv2DBwd];
        [enc setBuffer:xb offset:0 atIndex:0];
        [enc setBuffer:wb offset:0 atIndex:1];
        [enc setBuffer:ob offset:0 atIndex:2];
        [enc setBuffer:dxb offset:0 atIndex:3];
        [enc setBuffer:dwb offset:0 atIndex:4];
        [enc setBuffer:dbb offset:0 atIndex:5];
        [enc setBuffer:pb offset:0 atIndex:6];
        int total = N * F * ho * wo;
        NSUInteger tg = gConv2DBwd.maxTotalThreadsPerThreadgroup;
        if ((NSUInteger)total < tg) tg = (NSUInteger)total;
        [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(dX, dxb.contents, xLen);
        memcpy(dW, dwb.contents, wLen);
        memcpy(dBias, dbb.contents, bLen);
        return 0;
    }
}

// ---- opportunistic zero-copy operand wrapping (UMA) --------------------------
// Apple Silicon unified memory means the GPU can read/write HOST memory directly —
// the per-call operand memcpys (≈330µs of a 1024³ matmul's ≈980µs) exist only
// because MTLBuffers normally require their own allocation. newBufferWithBytesNoCopy
// wraps an existing PAGE-ALIGNED, page-multiple range zero-copy; tensor data is
// interior heap memory, so we wrap the page-TRUNCATED enclosing range and address
// the data by byte offset (MPSMatrix initWithBuffer:offset:). The rounded-up tail
// page can exceed the Go allocation, so mincore() first verifies every page of the
// wrapped range is actually mapped — if not (or the wrap fails), the caller falls
// back to the pooled-copy path. Synchronous op ⇒ the Go caller keeps the memory
// alive and unmoved (non-moving GC, cgo-pinned args) until completion.
// Wrap cache: creating a no-copy buffer costs ≈150µs of VM work per call — more
// than the memcpy it saves (measured 0.8× uncached, 1.4× cached at 1024³) — but the
// SAME host ranges recur across calls (weights always, activations usually), so
// wraps are cached by (base,total) and reused. Safe: the buffer references the
// MAPPING, not the allocation — Go's heap is never unmapped (non-moving GC, arenas
// persist), and zero-copy semantics re-read the range's CURRENT bytes each call,
// which is exactly what passing that pointer means. Caveat: a pointer into a
// caller-mmap'd region (e.g. a GGUF file) that is munmap'd and later re-passed at
// the same address would hit a stale cache entry — the GPU access then faults
// LOUDLY into cmd.status != Completed (op returns an error), never silent data
// corruption; f32 model weights live for the model's lifetime in practice.
#define WRAP_CACHE_CAP 64
static id<MTLBuffer> gWrapBufs[WRAP_CACHE_CAP] = {nil};
static uintptr_t     gWrapBases[WRAP_CACHE_CAP];
static size_t        gWrapLens[WRAP_CACHE_CAP];
static int           gWrapValid[WRAP_CACHE_CAP] = {0};
static int           gWrapNext = 0; // FIFO insertion cursor

static id<MTLBuffer> wrap_nocopy(const void* p, size_t len, size_t* off) {
    size_t page = (size_t)getpagesize();
    uintptr_t addr = (uintptr_t)p;
    uintptr_t base = addr & ~(uintptr_t)(page - 1);
    size_t total = (size_t)(((addr + len + page - 1) & ~(uintptr_t)(page - 1)) - base);
    *off = (size_t)(addr - base);
    for (int i = 0; i < WRAP_CACHE_CAP; i++) {
        if (gWrapValid[i] && gWrapBases[i] == base && gWrapLens[i] == total)
            return gWrapBufs[i];
    }
    char vec[4096]; // 4096 16K-pages = 64MB — beyond that let the pool handle it
    if (total / page > sizeof(vec)) return nil;
    if (mincore((void*)base, total, vec) != 0) return nil; // tail page unmapped etc.
    id<MTLBuffer> b = [gDevice newBufferWithBytesNoCopy:(void*)base
                                                 length:total
                                                options:MTLResourceStorageModeShared
                                            deallocator:nil];
    if (b == nil) return nil;
    int slot = gWrapNext; // FIFO: overwrite oldest at cap (ARC releases the evictee).
    gWrapBufs[slot] = b;
    gWrapBases[slot] = base;
    gWrapLens[slot] = total;
    gWrapValid[slot] = 1;
    gWrapNext = (slot + 1) % WRAP_CACHE_CAP;
    return b;
}

// gMatMulNoCopy selects zero-copy operand wrapping (1, default) or the pooled-copy
// path (0) for mtl_matmul_f32 — interleaved A/B measurement hook.
static int gMatMulNoCopy = 1;
int mtl_matmul_nocopy_set(int on) { int prev = gMatMulNoCopy; gMatMulNoCopy = on ? 1 : 0; return prev; }

// mtl_matmul_f32 computes C[M,N] = opA(A)·opB(B). When transA, A is STORED as [K,M] and
// MPS transposes it (opA = Aᵀ); else A is [M,K]. Likewise transB: B stored [N,K] → opB=Bᵀ,
// else [K,N]. This lets the matmul backward pass a weight/input transpose as an MPS flag
// instead of materializing it with a CPU strided-gather copy (§T356, was ~8ms/operand).
int mtl_matmul_f32(const float* A, const float* B, float* C, int M, int K, int N,
                   int transA, int transB) {
    if (ensure_init() != 0) return -1;
    OP_BEGIN;
    @autoreleasepool {
        size_t aLen = (size_t)M * K * sizeof(float); // A holds M·K elements in either layout
        size_t bLen = (size_t)K * N * sizeof(float);
        size_t cLen = (size_t)M * N * sizeof(float);

        // Zero-copy wrap of all three operands (UMA), falling back per operand to the
        // pooled copy. C is wrapped too: MPS writes exactly the M×N result region, and
        // the synchronous wait means the host sees the result with no copy-back.
        size_t aOff = 0, bOff = 0, cOff = 0;
        id<MTLBuffer> aBuf = nil, bBuf = nil, cBuf = nil;
        int cWrapped = 0;
        if (gMatMulNoCopy) {
            aBuf = wrap_nocopy(A, aLen, &aOff);
            bBuf = wrap_nocopy(B, bLen, &bOff);
            cBuf = wrap_nocopy(C, cLen, &cOff);
            cWrapped = (cBuf != nil);
        }
        if (aBuf == nil) { aOff = 0; aBuf = pool_in(A, aLen); }
        if (bBuf == nil) { bOff = 0; bBuf = pool_in(B, bLen); }
        if (cBuf == nil) { cOff = 0; cBuf = pool_buf(cLen); }
        if (aBuf == nil || bBuf == nil || cBuf == nil) return -2;

        id<MTLCommandBuffer> cmd = [gQueue commandBuffer];
        if (cmd == nil) return -3;
        if (transA || transB || !encode_m2_matmul((__bridge void *)cmd, aBuf, aOff, bBuf, bOff,
                                                  cBuf, cOff, M, K, N, N, false)) {
            // Descriptor dims describe the STORED matrix; the transpose flag reinterprets it.
            int aRows = transA ? K : M, aCols = transA ? M : K;
            int bRows = transB ? N : K, bCols = transB ? K : N;
            MPSMatrixDescriptor* aDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:aRows columns:aCols rowBytes:(size_t)aCols * sizeof(float) dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor* bDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:bRows columns:bCols rowBytes:(size_t)bCols * sizeof(float) dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor* cDesc = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:(size_t)N * sizeof(float) dataType:MPSDataTypeFloat32];

            MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:aBuf offset:aOff descriptor:aDesc];
            MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:bBuf offset:bOff descriptor:bDesc];
            MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:cBuf offset:cOff descriptor:cDesc];

            MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
                initWithDevice:gDevice transposeLeft:(transA?YES:NO) transposeRight:(transB?YES:NO)
                resultRows:M resultColumns:N interiorColumns:K alpha:1.0 beta:0.0];

            [mm encodeToCommandBuffer:cmd leftMatrix:mA rightMatrix:mB resultMatrix:mC];
        }
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        if (!cWrapped) memcpy(C, cBuf.contents, cLen);
        return 0;
    }
}

#define CNN_GRAPH_MAX_DEPTH 8
#define CNN_GRAPH_MAX_INPUTS (4 + 2 * CNN_GRAPH_MAX_DEPTH)

#define CNN_GRAPH_CACHE_CAPACITY 4

typedef struct {
    MPSGraph* graph;
    MPSGraphTensor* inputs[CNN_GRAPH_MAX_INPUTS];
    MPSGraphTensor* outputs[CNN_GRAPH_MAX_INPUTS];
    int key[5 + 2 * CNN_GRAPH_MAX_DEPTH];
} CNNGraphPlan;

// Keep inference and training plans independent. The Metal op lock guards
// the cache and every use of its graphs.
static CNNGraphPlan cnnGraphPlans[2][CNN_GRAPH_CACHE_CAPACITY];
static unsigned cnnGraphNext[2];

static CNNGraphPlan* cnn_graph_plan(const int* channels, const int* kernels, int depth, int batch, int side, int classes, int train) {
    int key[5 + 2 * CNN_GRAPH_MAX_DEPTH] = {depth, batch, side, classes};
    for (int i = 0; i <= depth; ++i) key[4+i] = channels[i];
    for (int i = 0; i < depth; ++i) key[5+CNN_GRAPH_MAX_DEPTH+i] = kernels[i];
    for (unsigned i = 0; i < CNN_GRAPH_CACHE_CAPACITY; ++i) {
        CNNGraphPlan* plan = &cnnGraphPlans[train][i];
        if (plan->graph && memcmp(key, plan->key, sizeof(key)) == 0) return plan;
    }

    MPSGraph* graph = [MPSGraph new];
    MPSGraphTensor* inputs[CNN_GRAPH_MAX_INPUTS] = {nil};
    MPSGraphTensor* outputs[CNN_GRAPH_MAX_INPUTS] = {nil};
    inputs[0] = [graph placeholderWithShape:@[@(batch), @(channels[0]), @(side), @(side)]
                                  dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor* current = inputs[0];
    MPSGraphPooling2DOpDescriptor* pool = [MPSGraphPooling2DOpDescriptor
        descriptorWithKernelWidth:2 kernelHeight:2 strideInX:2 strideInY:2
        paddingStyle:MPSGraphPaddingStyleTF_VALID dataLayout:MPSGraphTensorNamedDataLayoutNCHW];
    if (!pool) return NULL;
    for (int stage = 0; stage < depth; ++stage) {
        int i = 2 + 2*stage;
        int in = channels[stage], out = channels[stage+1];
        int k = kernels[stage], pad = k / 2;
        inputs[i] = [graph placeholderWithShape:@[@(out), @(in), @(k), @(k)] dataType:MPSDataTypeFloat32 name:nil];
        inputs[i+1] = [graph placeholderWithShape:@[@(out)] dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphConvolution2DOpDescriptor* conv = [MPSGraphConvolution2DOpDescriptor
            descriptorWithStrideInX:1 strideInY:1 dilationRateInX:1 dilationRateInY:1 groups:1
            paddingLeft:pad paddingRight:pad paddingTop:pad paddingBottom:pad paddingStyle:MPSGraphPaddingStyleExplicit
            dataLayout:MPSGraphTensorNamedDataLayoutNCHW weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
        if (!conv) return NULL;
        MPSGraphTensor* convOut = [graph convolution2DWithSourceTensor:current weightsTensor:inputs[i] descriptor:conv name:nil];
        MPSGraphTensor* bias = [graph reshapeTensor:inputs[i+1] withShape:@[@1,@(out),@1,@1] name:nil];
        MPSGraphTensor* biased = [graph additionWithPrimaryTensor:convOut secondaryTensor:bias name:nil];
        // Moving ReLU after max pooling reduces the training activation and
        // its derivative to the pooled shape. A positive maximum keeps its
        // original index and a nonpositive maximum has zero derivative.
        if (train) {
            MPSGraphTensor* pooled = [graph maxPooling2DWithSourceTensor:biased descriptor:pool name:nil];
            current = [graph reLUWithTensor:pooled name:nil];
        } else {
            current = [graph maxPooling2DWithSourceTensor:[graph reLUWithTensor:biased name:nil] descriptor:pool name:nil];
        }
        if (!current) return NULL;
    }
    int head = 2 + 2*depth;
    inputs[head] = [graph placeholderWithShape:@[@(channels[depth]), @(classes)] dataType:MPSDataTypeFloat32 name:nil];
    inputs[head+1] = [graph placeholderWithShape:@[@(classes)] dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor* average = [graph meanOfTensor:current axes:@[@2,@3] name:nil];
    MPSGraphTensor* flat = [graph reshapeTensor:average withShape:@[@(batch),@(channels[depth])] name:nil];
    MPSGraphTensor* linear = [graph matrixMultiplicationWithPrimaryTensor:flat secondaryTensor:inputs[head] name:nil];
    MPSGraphTensor* logits = [graph additionWithPrimaryTensor:linear secondaryTensor:inputs[head+1] name:nil];

    if (train) {
        inputs[1] = [graph placeholderWithShape:@[@(batch)] dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor* indices = [graph castTensor:inputs[1] toType:MPSDataTypeInt32 name:nil];
        MPSGraphTensor* labels = [graph oneHotWithIndicesTensor:indices depth:classes axis:1 dataType:MPSDataTypeFloat32
                                                       onValue:1.0 offValue:0.0 name:nil];
        MPSGraphTensor* loss = [graph softMaxCrossEntropyWithSourceTensor:logits labelsTensor:labels axis:1
                                                            reductionType:MPSGraphLossReductionTypeMean name:nil];
        outputs[0] = [graph reshapeTensor:loss withShape:@[@1] name:nil];
        NSArray<MPSGraphTensor*>* params = [NSArray arrayWithObjects:&inputs[2] count:(head)];
        NSDictionary<MPSGraphTensor*,MPSGraphTensor*>* grads = [graph gradientForPrimaryTensor:loss withTensors:params name:nil];
        for (int i = 2; i < head+2; ++i) {
            outputs[i-1] = grads[inputs[i]];
            if (!outputs[i-1]) return NULL;
        }
    } else {
        outputs[0] = logits;
    }
    unsigned slot = cnnGraphNext[train];
    CNNGraphPlan* plan = &cnnGraphPlans[train][slot];
    for (int i = 0; i < CNN_GRAPH_MAX_INPUTS; ++i) {
        plan->inputs[i] = inputs[i];
        plan->outputs[i] = outputs[i];
    }
    memcpy(plan->key, key, sizeof(key));
    plan->graph = graph;
    cnnGraphNext[train] = (slot + 1) % CNN_GRAPH_CACHE_CAPACITY;
    return plan;
}

static size_t cnn_tensor_bytes(NSArray<NSNumber*>* shape) {
    size_t bytes = sizeof(float);
    for (NSNumber* dim in shape) bytes *= dim.unsignedLongLongValue;
    return bytes;
}

int mtl_cnn_graph_f32(const uintptr_t* in, const uintptr_t* out, const size_t* outBytes,
                      const int* channels, const int* kernels, int depth, int batch, int side, int classes, int train) {
    if (ensure_init() != 0) return -1;
    OP_BEGIN;
    @autoreleasepool {
        CNNGraphPlan* plan = cnn_graph_plan(channels, kernels, depth, batch, side, classes, train);
        if (!plan) return -6;
        int nInputs = 4 + 2 * depth, nOutputs = train ? nInputs-1 : 1;
        NSMutableDictionary* feeds = [NSMutableDictionary dictionaryWithCapacity:nInputs];
        NSMutableDictionary* results = [NSMutableDictionary dictionaryWithCapacity:nOutputs];
        id<MTLBuffer> outputBuffers[CNN_GRAPH_MAX_INPUTS] = {nil};
        size_t outputSizes[CNN_GRAPH_MAX_INPUTS] = {0};
        for (int i = 0; i < nInputs; ++i) {
            MPSGraphTensor* node = plan->inputs[i];
            if (!node) continue;
            NSArray<NSNumber*>* shape = node.shape;
            id<MTLBuffer> buf = pool_in((const void*)in[i], cnn_tensor_bytes(shape));
            if (!buf) return -2;
            feeds[node] = [[MPSGraphTensorData alloc] initWithMTLBuffer:buf shape:shape dataType:MPSDataTypeFloat32];
        }
        for (int i = 0; i < nOutputs; ++i) {
            MPSGraphTensor* node = plan->outputs[i];
            NSArray<NSNumber*>* shape = node.shape;
            outputSizes[i] = cnn_tensor_bytes(shape);
            if (!shape || outputSizes[i] != outBytes[i]) return -6;
            outputBuffers[i] = pool_buf(outputSizes[i]);
            if (!outputBuffers[i]) return -2;
            results[node] = [[MPSGraphTensorData alloc] initWithMTLBuffer:outputBuffers[i] shape:shape dataType:MPSDataTypeFloat32];
        }
        MPSCommandBuffer* cmd = [MPSCommandBuffer commandBufferFromCommandQueue:gQueue];
        [plan->graph encodeToCommandBuffer:cmd feeds:feeds targetOperations:nil
                                  resultsDictionary:results executionDescriptor:nil];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;
        for (int i = 0; i < nOutputs; ++i) memcpy((void*)out[i], outputBuffers[i].contents, outputSizes[i]);
        return 0;
    }
}

// Integer comparison preserves the ordering of all finite magnitudes and
// detects infinities and NaNs without converting a floating-point operand.
uint32_t mtl_cnn_abs_bits(const float* data, size_t count) {
    uint32_t highest = 0;
    for (size_t i = 0; i < count; ++i) {
        uint32_t bits;
        memcpy(&bits, &data[i], sizeof(bits));
        bits &= UINT32_C(0x7fffffff);
        highest = highest > bits ? highest : bits;
    }
    return highest;
}

static NSString *relativeAttentionSource;

void mtl_set_relative_attention_source(const char *source, size_t length) {
    relativeAttentionSource = [[NSString alloc] initWithBytes:source length:length encoding:NSUTF8StringEncoding];
}

int mtl_recorder_mha_relative128(void *rec, void *q, void *r, void *k, void *v, void *bias, void *sink, void *out,
    int heads, int kvHeads, int relativeDim, int relativeRows, int firstPos, int rows, int capacity, int window,
    float scale, int barrierBefore) {
    static dispatch_once_t init;
    static id<MTLComputePipelineState> pipe;
    dispatch_once(&init, ^{
        NSError *err = nil;
        id<MTLLibrary> lib = [gDevice newLibraryWithSource:relativeAttentionSource options:nil error:&err];
        id<MTLFunction> fn = [lib newFunctionWithName:@"mha_relative128"];
        if (fn) pipe = [gDevice newComputePipelineStateWithFunction:fn error:&err];
        if (!pipe) fprintf(stderr, "metal: relative attention unavailable: %s\n", err.localizedDescription.UTF8String ?: "missing kernel");
    });
    if (pipe.threadExecutionWidth != 32 || pipe.maxTotalThreadsPerThreadgroup < 32) return -5;
    int visible = window == 0 ? firstPos + rows : MIN(window, firstPos + rows);
    NSUInteger chunks = MIN(MIN((NSUInteger)16, pipe.maxTotalThreadsPerThreadgroup / 32), (NSUInteger)(1+(visible-1)/64));
    struct { uint32_t heads, kvHeads, relativeDim, relativeRows, firstPos, capacity, window, chunks; float scale; } p = {
        heads, kvHeads, relativeDim, relativeRows, firstPos, capacity, window, (uint32_t)chunks, scale
    };
    void *args[] = {q, r, k, v, bias, sink, out};
    if (barrierBefore) recorder_memory_barrier(rec);
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"mha.relative128");
    [enc setComputePipelineState:pipe];
    for (NSUInteger i = 0; i < sizeof(args)/sizeof(args[0]); i++) {
        [enc setBuffer:(__bridge id<MTLBuffer>)args[i] offset:0 atIndex:i];
    }
    [enc setBytes:&p length:sizeof(p) atIndex:7];
    [enc setThreadgroupMemoryLength:chunks * 132 * sizeof(float) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(heads, rows, 1) threadsPerThreadgroup:MTLSizeMake(32*chunks, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

static NSString *inklingStagesSource;
static NSString * const inklingStageNames[] = { @"inkling_depth_mix", @"inkling_head_transform", @"inkling_convolution", @"inkling_control", @"inkling_logit_cap" };

void mtl_set_inkling_stages_source(const char *source, size_t length) {
    inklingStagesSource = [[NSString alloc] initWithBytes:source length:length encoding:NSUTF8StringEncoding];
}

int mtl_recorder_inkling_stage(void *rec, int kind, void *a, void *b, void *c, void *d, void *e,
    int width, int count, int rows, int position, int heads,
    float clip, float epsilon, float scale, int barrierBefore) {
    static dispatch_once_t init;
    enum { stageCount = sizeof(inklingStageNames) / sizeof(inklingStageNames[0]) };
    static id<MTLComputePipelineState> pipelines[stageCount];
    dispatch_once(&init, ^{
        NSError *err = nil;
        id<MTLLibrary> lib = [gDevice newLibraryWithSource:inklingStagesSource options:nil error:&err];
        if (!lib) {
            fprintf(stderr, "metal: Inkling stages unavailable: %s\n", err.localizedDescription.UTF8String ?: "missing kernel library");
            return;
        }
        for (int i = 0; i < stageCount; i++) {
            id<MTLFunction> fn = [lib newFunctionWithName:inklingStageNames[i]];
            if (fn) pipelines[i] = [gDevice newComputePipelineStateWithFunction:fn error:NULL];
        }
    });
    if (kind < 0 || kind >= stageCount || !pipelines[kind]) return -5;
    id<MTLComputePipelineState> pipe = pipelines[kind];
    uint32_t groupBound = kind < 2;
    if (groupBound && pipe.threadExecutionWidth != 32) return -5;
    struct { uint32_t width, count, rows, position, heads; float clip, epsilon, scale; } p = {
        width, count, rows, position, heads, clip, epsilon, scale
    };
    if (barrierBefore) recorder_memory_barrier(rec);
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, inklingStageNames[kind]);
    [enc setComputePipelineState:pipe];
    if (kind == 0 && !b) b = a;
    if (kind == 1 && !b) b = a;
    if (kind == 2 && !c) c = a;
    void *args[] = {a,b,c,d,e};
    for (NSUInteger i = 0; i < sizeof(args)/sizeof(args[0]); i++) {
        if (args[i]) [enc setBuffer:(__bridge id<MTLBuffer>)args[i] offset:0 atIndex:i];
    }
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    if (kind == 0) [enc setThreadgroupMemoryLength:(count+1)*sizeof(float) atIndex:0];
    if (groupBound) [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    else [enc dispatchThreads:MTLSizeMake(width, 1, 1) threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)128,pipe.maxTotalThreadsPerThreadgroup), 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}

static NSString *short_convolution_source;
static id<MTLComputePipelineState> short_convolution_pipeline;

void mtl_set_short_convolution_source(const char *source, size_t length) {
    short_convolution_source = [[NSString alloc] initWithBytes:source length:length encoding:NSUTF8StringEncoding];
}

int mtl_record_gated_short_convolution(void *rec, void *projected, void *filter, void *history, void *next_history,
    void *out, int width, int rows, int taps, int reset, int barrier_before) {
    if (!rec || !projected || !filter || !history || !next_history || !out || width < 1 || rows < 1 || taps < 2) {
        return -2;
    }
    @synchronized(gDevice) {
        if (short_convolution_pipeline == nil) {
            NSError *error = nil;
            id<MTLLibrary> library = [gDevice newLibraryWithSource:short_convolution_source options:nil error:&error];
            if (library == nil) {
                fprintf(stderr, "metal: gated short convolution: %s\n", error.localizedDescription.UTF8String);
                return -5;
            }
            id<MTLFunction> function = [library newFunctionWithName:@"gated_short_convolution"];
            if (function == nil) return -5;
            short_convolution_pipeline = [gDevice newComputePipelineStateWithFunction:function error:&error];
            if (short_convolution_pipeline == nil) return -5;
        }
    }
    if (barrier_before) recorder_memory_barrier(rec);
    id<MTLComputeCommandEncoder> enc = recorder_compute_encoder(rec, @"short_convolution.gated");
    [enc setComputePipelineState:short_convolution_pipeline];
    [enc setBuffer:(__bridge id<MTLBuffer>)projected offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)filter offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)history offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)next_history offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:4];
    uint32_t args[4] = {width, rows, taps, reset};
    [enc setBytes:args length:sizeof(args) atIndex:5];
    NSUInteger lanes = ((NSUInteger)rows + taps - 1) * width;
    NSUInteger threads = MIN(lanes, MIN((NSUInteger)256, short_convolution_pipeline.maxTotalThreadsPerThreadgroup));
    [enc dispatchThreads:MTLSizeMake(lanes, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    recorder_end_compute_encoder(rec, enc);
    return 0;
}
