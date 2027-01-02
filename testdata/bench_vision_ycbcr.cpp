// Fixed 1280x720 planar 4:2:0 fixture from bench_vision_preprocess.py.
// Time only conversion into a reusable float32 CHW destination.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

constexpr int width = 1280, height = 720, pixels = width * height;

static void convert(const uint8_t* src, float* dst) {
    const auto cb = src + pixels, cr = cb + pixels / 4;
    for (int y = 0; y < height; ++y) {
        const int base = (y / 2) * (width / 2);
        for (int x = 0; x < width / 2; ++x) {
            const int u = cb[base + x] - 128, v = cr[base + x] - 128;
            for (int j = 0; j < 2; ++j) {
                const int i = y * width + 2 * x + j;
                const int luma = src[i] * 65793;
                dst[i] = std::clamp((luma + 91881 * v) >> 16, 0, 255) / 255.0f;
                dst[i + pixels] = std::clamp((luma - 22554 * u - 46802 * v) >> 16, 0, 255) / 255.0f;
                dst[i + 2 * pixels] = std::clamp((luma + 116130 * u) >> 16, 0, 255) / 255.0f;
            }
        }
    }
}

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    const int rounds = std::atoi(argv[1]);
    if (rounds < 1) return 1;
    std::vector<uint8_t> src(pixels * 3 / 2);
    std::vector<float> out(pixels * 3);
    if (std::fread(src.data(), 1, src.size(), stdin) != src.size()) return 2;
    using clock = std::chrono::steady_clock;
    for (int i = 0; i <= rounds; ++i) {
        auto start = clock::now();
        convert(src.data(), out.data());
        asm volatile("" : : "r"(out.data()) : "memory");
        const double ns = std::chrono::duration<double, std::nano>(clock::now() - start).count();
        if (i) std::fwrite(&ns, sizeof(ns), 1, stdout);
    }
    std::fwrite(out.data(), sizeof(float), out.size(), stdout);
    return std::ferror(stdout) ? 3 : 0;
}
