//go:build darwin && cgo

#import <Metal/Metal.h>
#include <math.h>
#include <stdlib.h>

enum { kReps = 31, kMaxForms = 16 };

static int by_value(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static double median(double *t) {
    qsort(t, kReps, sizeof *t, by_value);
    return t[kReps / 2];
}

static uint64_t next_random(uint64_t *state) {
    uint64_t r = *state;
    r ^= r << 13;
    r ^= r >> 7;
    r ^= r << 17;
    return *state = r;
}

static id<MTLLibrary> compile(id<MTLDevice> device, const char *source, bool metal4) {
    MTLCompileOptions *options = [MTLCompileOptions new];
    if (metal4) {
        if (@available(macOS 26.0, *)) options.languageVersion = MTLLanguageVersion4_0;
        else {
            fprintf(stderr, "matmul2d needs macOS 26\n");
            return nil;
        }
    }
    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:@(source) options:options error:&error];
    if (!library) fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
    return library;
}

static double run(id<MTLCommandQueue> queue, void (^encode)(id<MTLComputeCommandEncoder>)) {
    id<MTLCommandBuffer> command = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    encode(encoder);
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];
    return command.status == MTLCommandBufferStatusCompleted ? command.GPUEndTime - command.GPUStartTime : NAN;
}

typedef struct {
    const char *name;
    ushort rows, simdgroups, lanes;
    bool fixed, half_values, broken;
} Q8Form;

int search_q8(const char *source) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLLibrary> library = compile(device, source, false);
        if (!library) return 1;
        // Blocks cannot capture arrays, so those they use are static.
        static const Q8Form forms[] = {
            {"32 lanes per block", 0, 2, 32},
            {"8 lanes", 1, 2, 8},
            {"8 lanes, fixed count", 1, 2, 8, true},
            {"8 lanes, 1 group", 1, 1, 8},
            {"8 lanes, 4 groups", 1, 4, 8},
            {"8 lanes, half values", 1, 2, 8, false, true},
            {"8 lanes, 2 rows", 2, 2, 8},
            {"4 lanes", 1, 2, 4},
            {"4 lanes, fixed count", 1, 2, 4, true},
            {"4 lanes, 4 groups", 1, 4, 4},
            {"4 lanes, 2 rows", 2, 2, 4},
            {"4 lanes, 4 rows", 4, 2, 4},
            {"last block missing", 1, 2, 4, false, false, true},
        };
        const int count = sizeof forms / sizeof *forms;
        // Weights cycle through more memory than the caches hold.
        const size_t pool = 1536ull << 20;
        id<MTLBuffer> weights = [device newBufferWithLength:pool options:MTLResourceStorageModeShared];
        uint8_t *w = weights.contents;
        uint64_t seed = 88172645463325252ull;
        for (size_t b = 0; b + 34 <= pool; b += 34) {
            for (int i = 0; i < 4; i++) {
                uint64_t r = next_random(&seed);
                memcpy(w + b + 2 + 8 * i, &r, 8);
            }
            __fp16 scale = 0.001f + (seed % 1000) * 1e-6f;
            memcpy(w + b, &scale, 2);
        }
        // Inputs, outputs and matrices per command buffer. No form was
        // chosen on the last shape.
        const int shapes[][3] = {{256, 1024, 100}, {512, 512, 100}, {512, 2048, 40}, {1024, 1024, 100},
                                 {1024, 3584, 60}, {2048, 512, 100}, {2048, 4096, 30}, {2048, 8192, 40},
                                 {4096, 512, 60}, {4096, 1024, 60}, {4096, 2048, 40}, {544, 1031, 40}};
        bool caught = true;
        for (size_t shape = 0; shape < sizeof shapes / sizeof *shapes; shape++) @autoreleasepool {
            const uint32_t k = shapes[shape][0], n = shapes[shape][1], matrices = shapes[shape][2], blocks = k / 32;
            const struct { uint32_t k, n; } dims = {k, n};
            const size_t bytes = (size_t)n * blocks * 34, slots = pool / bytes / matrices;
            static id<MTLComputePipelineState> pipelines[kMaxForms];
            for (int f = 0; f < count; f++) {
                Q8Form form = forms[f];
                NSError *error = nil;
                id<MTLFunction> function;
                if (form.rows == 0) function = [library newFunctionWithName:@"q8_row_lanes"];
                else {
                    MTLFunctionConstantValues *c = [MTLFunctionConstantValues new];
                    uint32_t fixed = form.fixed ? blocks : 0;
                    ushort skipped = form.broken;
                    [c setConstantValue:&form.rows type:MTLDataTypeUShort atIndex:0];
                    [c setConstantValue:&form.simdgroups type:MTLDataTypeUShort atIndex:1];
                    [c setConstantValue:&form.lanes type:MTLDataTypeUShort atIndex:2];
                    [c setConstantValue:&fixed type:MTLDataTypeUInt atIndex:3];
                    [c setConstantValue:&form.half_values type:MTLDataTypeBool atIndex:4];
                    [c setConstantValue:&skipped type:MTLDataTypeUShort atIndex:5];
                    function = [library newFunctionWithName:@"q8_row" constantValues:c error:&error];
                }
                pipelines[f] = function ? [device newComputePipelineStateWithFunction:function error:&error] : nil;
                if (!pipelines[f]) {
                    fprintf(stderr, "%s: %s\n", form.name, error.localizedDescription.UTF8String);
                    return 1;
                }
            }
            id<MTLBuffer> input = [device newBufferWithLength:k * 4 options:0];
            id<MTLBuffer> output = [device newBufferWithLength:n * 4 options:0];
            float *x = input.contents, *out = output.contents;
            for (uint32_t i = 0; i < k; i++) x[i] = ((int)(next_random(&seed) % 2001) - 1000) / 700.f;

            double (^time)(int, size_t, uint32_t) = ^(int f, size_t start, uint32_t repeat) {
                Q8Form form = forms[f];
                uint32_t rows = MAX(1, form.rows) * form.simdgroups;
                return run(queue, ^(id<MTLComputeCommandEncoder> encoder) {
                    [encoder setComputePipelineState:pipelines[f]];
                    [encoder setBuffer:input offset:0 atIndex:0];
                    [encoder setBuffer:output offset:0 atIndex:2];
                    [encoder setBytes:&dims length:sizeof dims atIndex:3];
                    for (uint32_t i = 0; i < repeat; i++) {
                        [encoder setBuffer:weights offset:start + i * bytes atIndex:1];
                        [encoder dispatchThreadgroups:MTLSizeMake((n + rows - 1) / rows, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(32 * form.simdgroups, 1, 1)];
                    }
                });
            };
            // The largest error relative to the sum of absolute products.
            double errors[kMaxForms] = {0};
            for (int f = 0; f < count; f++) {
                for (uint32_t i = 0; i < n; i++) out[i] = NAN;
                time(f, 0, 1);
                for (uint32_t row = 0; row < n; row++) {
                    double sum = 0, magnitude = 0;
                    for (uint32_t b = 0; b < blocks; b++) {
                        const uint8_t *block = w + ((size_t)row * blocks + b) * 34;
                        __fp16 scale;
                        memcpy(&scale, block, 2);
                        for (int i = 0; i < 32; i++) {
                            double v = (double)x[b * 32 + i] * (double)scale * (int8_t)block[2 + i];
                            sum += v;
                            magnitude += fabs(v);
                        }
                    }
                    double e = fabs(out[row] - sum) / magnitude;
                    if (!(e <= errors[f])) errors[f] = e;
                }
            }
            double times[kMaxForms][kReps];
            for (int rep = 0; rep < kReps; rep++)
                for (int i = 0; i < count; i++) {
                    int f = (i + rep * 5) % count;
                    times[f][rep] = time(f, ((size_t)rep * count + i) % slots * matrices * bytes, matrices);
                }
            printf("%u inputs, %u outputs, %u matrices, %.1f MB%s\n", k, n, matrices, matrices * bytes / 1e6,
                   shape == sizeof shapes / sizeof *shapes - 1 ? " (held back)" : "");
            for (int f = 0; f < count; f++) {
                bool ok = errors[f] < 1e-6;
                double t = median(times[f]);
                printf("  %-22s %7.3f ms %6.1f GB/s  error %.1e%s\n", forms[f].name, t * 1e3,
                       matrices * bytes / t / 1e9, errors[f], ok ? "" : "  rejected");
                if (ok && forms[f].broken) caught = false;
            }
        }
        if (!caught) fprintf(stderr, "the check accepted a form that skips weights\n");
        return !caught;
    }
}

int search_matmul(const char *source) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLLibrary> library = compile(device, source, true);
        if (!library) return 1;
        static const struct {
            const char *name;
            int columns, simdgroups; // columns per threadgroup
        } forms[] = {{"matrix_32x32", 64, 2}, {"matrix_32x32_split", 32, 4},
                     {"tensor_32x64", 64, 1},   {"tensor_32x32", 32, 1}, {"tensor_32x64_split", 64, 4},
                     {"tensor_32x32_split", 32, 4}};
        const int count = sizeof forms / sizeof *forms, matrices = 32;
        static id<MTLComputePipelineState> pipelines[kMaxForms];
        for (int f = 0; f < count; f++) {
            NSError *error = nil;
            pipelines[f] = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@(forms[f].name)]
                                                                 error:&error];
            if (!pipelines[f]) {
                fprintf(stderr, "%s: %s\n", forms[f].name, error.localizedDescription.UTF8String);
                return 1;
            }
        }
        const uint32_t k = 2048, n = 512;
        const size_t bytes = (size_t)k * n * 2;
        id<MTLBuffer> right = [device newBufferWithLength:bytes * matrices options:0];
        uint64_t seed = 88172645463325252ull;
        __fp16 *b = right.contents;
        for (size_t i = 0; i < bytes / 2 * matrices; i++) b[i] = ((int)(next_random(&seed) % 2001) - 1000) / 1000.f;
        bool ok = true;
        for (uint32_t m = 32; m <= 512; m *= 2) @autoreleasepool {
            const struct { uint32_t m, k, n; } shape = {m, k, n};
            id<MTLBuffer> left = [device newBufferWithLength:(size_t)m * k * 2 options:0];
            id<MTLBuffer> output = [device newBufferWithLength:(size_t)m * n * 4 options:0];
            __fp16 *a = left.contents;
            float *out = output.contents;
            for (size_t i = 0; i < (size_t)m * k; i++) a[i] = ((int)(next_random(&seed) % 2001) - 1000) / 1000.f;
            double (^time)(int, int) = ^(int f, int repeat) {
                return run(queue, ^(id<MTLComputeCommandEncoder> encoder) {
                    [encoder setComputePipelineState:pipelines[f]];
                    [encoder setBuffer:left offset:0 atIndex:0];
                    [encoder setBuffer:output offset:0 atIndex:2];
                    [encoder setBytes:&shape length:sizeof shape atIndex:3];
                    [encoder setThreadgroupMemoryLength:4 * 16 * 32 * 8 atIndex:0];
                    for (int i = 0; i < repeat; i++) {
                        [encoder setBuffer:right offset:i * bytes atIndex:1];
                        [encoder dispatchThreadgroups:MTLSizeMake(n / forms[f].columns, m / 32, 1)
                                threadsPerThreadgroup:MTLSizeMake(32 * forms[f].simdgroups, 1, 1)];
                    }
                });
            };
            printf("%u rows, %u inputs, %u outputs, %d matrices\n", m, k, n, matrices);
            double errors[kMaxForms] = {0}, times[kMaxForms][kReps];
            for (int f = 0; f < count; f++) {
                for (size_t i = 0; i < (size_t)m * n; i++) out[i] = NAN;
                time(f, 1);
                for (uint32_t row = 0; row < m; row += 7)
                    for (uint32_t col = 0; col < n; col += 13) {
                        double sum = 0;
                        for (uint32_t i = 0; i < k; i++) sum += (double)a[(size_t)row * k + i] * b[(size_t)i * n + col];
                        double e = fabs(out[(size_t)row * n + col] - sum);
                        if (!(e <= errors[f])) errors[f] = e;
                    }
            }
            for (int rep = 0; rep < kReps; rep++)
                for (int i = 0; i < count; i++) {
                    int f = (i + rep * 3) % count;
                    times[f][rep] = time(f, matrices);
                }
            for (int f = 0; f < count; f++) {
                double t = median(times[f]);
                bool exact = errors[f] < 1e-3;
                ok &= exact;
                printf("  %-20s %7.3f ms  error %.1e%s\n", forms[f].name, t * 1e3, errors[f], exact ? "" : "  rejected");
            }
        }
        return !ok;
    }
}

int search_offsets(const char *source) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLLibrary> library = compile(device, source, false);
        if (!library) return 1;
        id<MTLComputePipelineState> pipeline =
            [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"read_experts"] error:nil];
        if (!pipeline) return 1;
        const uint32_t expert = 512 * 1152;
        static const uint32_t staggers[] = {0, 2048, 4096, 8192, 16384, 24576};
        const int count = 2 * sizeof staggers / sizeof *staggers, layers = 80, stored = 13;
        const size_t layer = 256ull * expert + (1 << 20);
        id<MTLBuffer> weights = [device newBufferWithLength:layer * stored options:0];
        memset(weights.contents, 37, weights.length); // back the pages with memory
        id<MTLBuffer> output = [device newBufferWithLength:4096 * 4 options:0];
        double times[kMaxForms][kReps];
        for (int rep = 0; rep < kReps; rep++)
            for (int i = 0; i < count; i++) {
                int f = (i + rep * 5) % count;
                uint32_t interleave = f % 2;
                times[f][rep] = run(queue, ^(id<MTLComputeCommandEncoder> encoder) {
                    [encoder setComputePipelineState:pipeline];
                    [encoder setBuffer:output offset:0 atIndex:1];
                    [encoder setBytes:&interleave length:4 atIndex:3];
                    for (int l = 0; l < layers; l++) {
                        uint32_t starts[8], first = arc4random_uniform(32);
                        for (int e = 0; e < 8; e++) starts[e] = (first + e * 28) * expert + e * staggers[f / 2];
                        [encoder setBuffer:weights offset:l % stored * layer atIndex:0];
                        [encoder setBytes:starts length:sizeof starts atIndex:2];
                        [encoder dispatchThreadgroups:MTLSizeMake(2048, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }
                });
            }
        for (int f = 0; f < count; f++) {
            double t = median(times[f]);
            printf("stagger %5u bytes, %-22s %.3f ms (%.3f to %.3f) %.1f GB/s\n", staggers[f / 2],
                   f % 2 ? "rows of all in turn" : "one after the other", t * 1e3, times[f][kReps / 4] * 1e3,
                   times[f][3 * kReps / 4] * 1e3, 8.0 * expert * layers / t / 1e9);
        }
        return 0;
    }
}
